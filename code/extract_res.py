"""Motion-compensated persistence feature extraction (NEW_DIRECTION_PROTOCOL.md).

Extends the frozen fusion-v2 feature set with belt-vs-camera coordinate
persistence: for each candidate box, the belt displacement is estimated as
the per-box median of the Farneback flow field (lags 1, 2, direct fields),
the box is shifted back by that displacement, and IoU>=0.5 matches to the
lag-frame candidates are computed in the compensated (belt) frame.
Camera-frame persistence is the original unmatched statistic. No training;
same detector predictions as the frozen pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

CONF_MIN = 0.001
WARP_IOU_MATCH = 0.30
PERSIST_IOU = 0.50
import os as _os
FLOW_MAX_SIDE = int(_os.environ.get("FLOW_SIDE", "960"))


def list_frames(images_dir: Path) -> dict[str, dict[int, tuple[Path, Path]]]:
    seqs: dict[str, dict[int, tuple[Path, Path]]] = {}
    for img in sorted(images_dir.glob("*.jpg")):
        if img.name.startswith("._"):
            continue
        seq, fid = img.stem.rsplit("_", 1)
        lbl = images_dir.parent.parent / "labels" / "train" / (img.stem + ".txt")
        seqs.setdefault(seq, {})[int(fid)] = (img, lbl)
    return seqs


def load_gt(label_path: Path, width: int, height: int) -> np.ndarray:
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            _, cx, cy, w, h = (float(p) for p in parts)
            boxes.append(
                [
                    (cx - w / 2) * width,
                    (cy - h / 2) * height,
                    (cx + w / 2) * width,
                    (cy + h / 2) * height,
                ]
            )
    return np.array(boxes, dtype=np.float64).reshape(-1, 4)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]))
    iw = np.clip(
        np.minimum(a[:, 2:3], b[None, :, 2]) - np.maximum(a[:, 0:1], b[None, :, 0]),
        0,
        None,
    )
    ih = np.clip(
        np.minimum(a[:, 3:4], b[None, :, 3]) - np.maximum(a[:, 1:2], b[None, :, 1]),
        0,
        None,
    )
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-12)


def warp_boxes(boxes: np.ndarray, flow: np.ndarray, scale: float) -> np.ndarray:
    if boxes.shape[0] == 0:
        return boxes
    xy = boxes[:, :4]
    centers = (xy[:, :2] + xy[:, 2:]) / 2.0
    xs = np.clip((centers[:, 0] * scale).astype(int), 0, flow.shape[1] - 1)
    ys = np.clip((centers[:, 1] * scale).astype(int), 0, flow.shape[0] - 1)
    disp = flow[ys, xs] / scale
    out = boxes.copy()
    out[:, :4] = xy + np.concatenate([disp, disp], axis=1)
    return out


def box_flow_stats(
    flow: np.ndarray, box_scaled: np.ndarray, scale: float
) -> tuple[float, float, float, float]:
    """Median flow vector and dispersion over the box region (scaled coords)."""
    x1, y1, x2, y2 = [int(v) for v in np.clip(box_scaled, 0, None)]
    x2 = min(max(x2, x1 + 1), flow.shape[1])
    y2 = min(max(y2, y1 + 1), flow.shape[0])
    fx = flow[y1:y2, x1:x2, 0].ravel()
    fy = flow[y1:y2, x1:x2, 1].ravel()
    if fx.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    mx, my = float(np.median(fx)), float(np.median(fy))
    disp = np.sqrt((fx - mx) ** 2 + (fy - my) ** 2)
    return mx, my, float(np.median(disp)), float(np.sqrt(fx.var() + fy.var()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--lags", default="1,2,3")
    args = parser.parse_args()

    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    images_dir = Path(args.images_dir)
    LAGS = tuple(int(x) for x in args.lags.split(","))
    seqs = list_frames(images_dir)
    model = YOLO(args.weights)

    preds: dict[str, np.ndarray] = {}
    for frames in seqs.values():
        for img, _ in frames.values():
            if img.name in preds:
                continue
            result = model.predict(
                source=str(img),
                conf=CONF_MIN,
                iou=0.7,
                max_det=300,
                imgsz=640,
                verbose=False,
            )[0]
            b = result.boxes
            boxes = (
                b.xyxy.cpu().numpy().astype(np.float64)
                if b is not None
                else np.empty((0, 4))
            )
            scores = (
                b.conf.cpu().numpy().astype(np.float64)
                if b is not None
                else np.empty((0,))
            )
            preds[img.name] = (
                np.concatenate([boxes, scores[:, None]], axis=1)
                if boxes.size
                else np.zeros((0, 5))
            )

    def flow_between(gray_p, gray_k):
        return cv2.calcOpticalFlowFarneback(
            gray_p,
            gray_k,
            np.zeros_like(gray_p, dtype=np.float32),
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0,
        )

    n_rows = 0
    gt_out = out.with_name(out.stem + "_gt.csv")
    gt_labels: dict[str, list[list[float]]] = {}
    with out.open("w") as fh:
        for seq, frames in seqs.items():
            ids = sorted(frames)
            prev_stats = None
            for fid in ids:
                if fid < 2:
                    continue
                img, lbl = frames[fid]
                key = cv2.imread(str(img), cv2.IMREAD_COLOR)
                if key is None:
                    raise SystemExit(f"cannot read {img}")
                height, width = key.shape[:2]
                gt = load_gt(lbl, width, height)
                if gt.shape[0]:
                    gt_labels.setdefault(img.stem, []).extend(gt.tolist())
                pred = preds[img.name]
                if pred.shape[0] == 0:
                    prev_stats = {
                        "n": 0, "boxes": np.zeros((0, 4)),
                        "tl_belt": np.zeros(0), "tl_cam": np.zeros(0),
                        "tsum": np.zeros(0), "disp": np.zeros((0, 2)),
                        "tcons": np.zeros(0),
                    }
                    continue
                scale = FLOW_MAX_SIDE / max(width, height)
                small = cv2.resize(
                    key, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
                gray_key = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                pred_scaled = pred[:, :4] * scale

                lag_stats: dict[int, dict] = {}
                for d in LAGS:
                    if fid - d not in frames:
                        lag_stats[d] = None
                        continue
                    pimg, _ = frames[fid - d]
                    pim = cv2.imread(str(pimg), cv2.IMREAD_COLOR)
                    if pim is None:
                        raise SystemExit(f"cannot read {pimg}")
                    psmall = cv2.resize(
                        pim, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                    )
                    gray_p = cv2.cvtColor(psmall, cv2.COLOR_BGR2GRAY)
                    fwd = flow_between(gray_p, gray_key)
                    # camera-frame warped match (original semantics)
                    warped = warp_boxes(preds[pimg.name], fwd, scale)
                    m_cam = iou_matrix(pred[:, :4], warped[:, :4])
                    # per-box median displacement (scaled px) of t-d -> t flow
                    med, flow_var = [], []
                    for i in range(pred.shape[0]):
                        mx, my, _, fv = box_flow_stats(fwd, pred_scaled[i], scale)
                        med.append((mx, my))
                        flow_var.append(fv)
                    med = np.array(med)  # displacement in scaled px at time t
                    cx = (pred[:, 0] + pred[:, 2]) / 2 * scale
                    cy = (pred[:, 1] + pred[:, 3]) / 2 * scale
                    xs = np.clip(cx.astype(int), 0, fwd.shape[1] - 1)
                    ys = np.clip(cy.astype(int), 0, fwd.shape[0] - 1)
                    flow_mag_cen = np.linalg.norm(fwd[ys, xs], axis=1) / scale
                    # belt-frame compensation: content of box i at t was at
                    # (position - displacement) at t-d
                    comp = pred[:, :4] - np.concatenate([med / scale, med / scale], axis=1)
                    m_belt = iou_matrix(comp, preds[pimg.name][:, :4])
                    rows = []
                    for i in range(pred.shape[0]):
                        hit_cam = np.where(m_cam[i] >= WARP_IOU_MATCH)[0]
                        cam_score = (
                            float(warped[hit_cam, 4].max()) if hit_cam.size else 0.0
                        )
                        cam_pers = bool(
                            hit_cam.size and m_cam[i, hit_cam].max() >= PERSIST_IOU
                        )
                        hit_belt = np.where(m_belt[i] >= PERSIST_IOU)[0]
                        belt_score = (
                            float(preds[pimg.name][hit_belt, 4].max())
                            if hit_belt.size
                            else 0.0
                        )
                        rows.append(
                            (cam_score, cam_pers, belt_score, bool(hit_belt.size))
                        )
                    lag_stats[d] = {
                        "rows": rows,
                        "med": med.tolist(),
                        "flow_var": flow_var,
                        "flow_mag_cen": flow_mag_cen.tolist(),
                    }
                    del pim, psmall, gray_p, fwd, warped

                area = ((pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])) / (
                    width * height
                )
                ceny = ((pred[:, 1] + pred[:, 3]) / 2) / height
                gt_iou = (
                    iou_matrix(pred[:, :4], gt)
                    if gt.shape[0]
                    else np.zeros((pred.shape[0], 0))
                )
                zero = {
                    "rows": [(0.0, False, 0.0, False)] * pred.shape[0],
                    "med": [[0.0, 0.0]] * pred.shape[0],
                    "flow_var": [0.0] * pred.shape[0],
                    "flow_mag_cen": [0.0] * pred.shape[0],
                    "disp": [0.0, 0.0],
                }
                l1 = lag_stats.get(LAGS[0]) or zero
                l2 = (lag_stats.get(LAGS[1]) if len(LAGS) > 1 else None) or zero
                l3 = (lag_stats.get(LAGS[2]) if len(LAGS) > 2 else None) or zero
                # H7 track evidence: greedy matching to the previous frame
                n = pred.shape[0]
                disp1_full = np.asarray(l1["med"], dtype=np.float64) / scale if n else np.zeros((0, 2))
                tl_belt = np.ones(n)
                tl_cam = np.ones(n)
                tsum = pred[:, 4].copy()
                tcons = np.ones(n)
                if prev_stats is not None and n and prev_stats["n"]:
                    order = np.argsort(-pred[:, 4], kind="stable")
                    comp = pred[:, :4] - np.concatenate([disp1_full, disp1_full], axis=1)
                    mb = iou_matrix(comp, prev_stats["boxes"])
                    mc = iou_matrix(pred[:, :4], prev_stats["boxes"])
                    used_b = np.zeros(prev_stats["n"], dtype=bool)
                    used_c = np.zeros(prev_stats["n"], dtype=bool)
                    match_b = -np.ones(n, dtype=int)
                    match_c = -np.ones(n, dtype=int)
                    for i in order:
                        cand = np.where(mb[i] >= 0.3)[0]
                        cand = cand[~used_b[cand]]
                        if cand.size:
                            j = int(cand[np.argmax(mb[i, cand])])
                            used_b[j] = True
                            match_b[i] = j
                        cand = np.where(mc[i] >= 0.3)[0]
                        cand = cand[~used_c[cand]]
                        if cand.size:
                            j = int(cand[np.argmax(mc[i, cand])])
                            used_c[j] = True
                            match_c[i] = j
                    for i in range(n):
                        if match_b[i] >= 0:
                            j = match_b[i]
                            tl_belt[i] = prev_stats["tl_belt"][j] + 1
                            tsum[i] = prev_stats["tsum"][j] + pred[i, 4]
                            dv = disp1_full[i]
                            pv = prev_stats["disp"][j]
                            nv = float(np.linalg.norm(dv) * np.linalg.norm(pv))
                            c = float(np.dot(dv, pv) / nv) if nv > 1e-9 else 0.0
                            tcons[i] = prev_stats["tcons"][j] + (c - prev_stats["tcons"][j]) / tl_belt[i]
                        if match_c[i] >= 0:
                            tl_cam[i] = prev_stats["tl_cam"][match_c[i]] + 1
                prev_stats = {
                    "n": n,
                    "boxes": pred[:, :4].copy(),
                    "tl_belt": tl_belt,
                    "tl_cam": tl_cam,
                    "tsum": tsum,
                    "disp": disp1_full.copy(),
                    "tcons": tcons,
                }
                for i in range(pred.shape[0]):
                    cs1, cp1, bs1, bp1 = l1["rows"][i]
                    cs2, cp2, bs2, bp2 = l2["rows"][i]
                    v1 = np.array(l1["med"][i])
                    v2 = np.array(l2["med"][i])
                    v3 = np.array(l3["med"][i])
                    mag1 = float(np.hypot(*v1)) / scale
                    mag2 = float(np.hypot(*v2)) / scale
                    denom = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9
                    cons = float(np.dot(v1, v2) / denom)
                    feat = {
                        "own_score": float(pred[i, 4]),
                        "match1": cs1,
                        "match2": cs2,
                        "persist": int(cp1) + int(cp2),
                        "flow_mag": float(l1["flow_mag_cen"][i]),
                        "area": float(area[i]),
                        "ceny": float(ceny[i]),
                        "mean_match": float(np.mean([cs1, cs2])),
                        # motion-compensated additions
                        "belt_match1": bs1,
                        "belt_match2": bs2,
                        "belt_persist": int(bp1) + int(bp2),
                        "cam_persist2": int(cp1) + int(cp2),
                        "belt_disp_mag1": mag1,
                        "belt_disp_mag2": mag2,
                        "flow_var1": float(l1["flow_var"][i]),
                        "flow_consistency": cons,
                        # displacement vectors (full-res px per unit lag)
                        "disp1": [float(v1[0]) / scale, float(v1[1]) / scale],
                        "disp2": [float(v2[0]) / scale, float(v2[1]) / scale],
                        "disp3": [float(v3[0]) / scale, float(v3[1]) / scale],
                        "track_len_belt": float(tl_belt[i]),
                        "track_len_cam": float(tl_cam[i]),
                        "track_score_mean": float(tsum[i] / tl_belt[i]),
                        "track_disp_cons": float(tcons[i]),
                    }
                    label = int(gt_iou.shape[1] and gt_iou[i].max() >= 0.5)
                    fh.write(
                        json.dumps(
                            {
                                "seq": seq,
                                "fid": fid,
                                "name": img.stem,
                                "box": [float(v) for v in pred[i, :4]],
                                "label": label,
                                **feat,
                            }
                        )
                        + "\n"
                    )
                    n_rows += 1
    with gt_out.open("w") as fh:
        fh.write("name,x1,y1,x2,y2\n")
        for name, boxes in sorted(gt_labels.items()):
            for b in boxes:
                fh.write(f"{name},{b[0]:.3f},{b[1]:.3f},{b[2]:.3f},{b[3]:.3f}\n")
    print(
        json.dumps(
            {"rows": n_rows, "sequences": sorted(seqs), "gt_frames": len(gt_labels)}
        )
    )


if __name__ == "__main__":
    main()
