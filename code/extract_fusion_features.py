"""Fusion-v2 feature extraction: frozen features per candidate (FUSION_V2_PROTOCOL.md).

Predicts every frame once with the frozen checkpoint, computes flow for d=1,2,
and writes one JSONL row per key-frame candidate with features and the match
label. Train and val frames are processed identically; split logic lives in
the training script.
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
FLOW_MAX_SIDE = 960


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    images_dir = Path(args.images_dir)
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

    n_rows = 0
    gt_out = out.with_name(out.stem + "_gt.csv")
    gt_labels: dict[str, list[list[float]]] = {}
    with out.open("w") as fh:
        for seq, frames in seqs.items():
            ids = sorted(frames)
            pos = {fid: i for i, fid in enumerate(ids)}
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
                    continue
                scale = FLOW_MAX_SIDE / max(width, height)
                small = cv2.resize(
                    key, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
                gray_key = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                match_stats = []
                for d in (1, 2):
                    if fid - d not in frames:
                        match_stats.append(None)
                        continue
                    pimg, _ = frames[fid - d]
                    pim = cv2.imread(str(pimg), cv2.IMREAD_COLOR)
                    if pim is None:
                        raise SystemExit(f"cannot read {pimg}")
                    psmall = cv2.resize(
                        pim, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                    )
                    gray_p = cv2.cvtColor(psmall, cv2.COLOR_BGR2GRAY)
                    fwd = cv2.calcOpticalFlowFarneback(
                        gray_p,
                        gray_key,
                        np.zeros_like(gray_p, dtype=np.float32),
                        0.5,
                        3,
                        15,
                        3,
                        5,
                        1.2,
                        0,
                    )
                    warped = warp_boxes(preds[pimg.name], fwd, scale)
                    m = iou_matrix(pred[:, :4], warped[:, :4])
                    row = []
                    for i in range(pred.shape[0]):
                        hit = np.where(m[i] >= WARP_IOU_MATCH)[0]
                        best_score = float(warped[hit, 4].max()) if hit.size else 0.0
                        persist = bool(hit.size and (m[i, hit].max() >= PERSIST_IOU))
                        row.append((best_score, persist))
                    cx = (pred[:, 0] + pred[:, 2]) / 2 * scale
                    cy = (pred[:, 1] + pred[:, 3]) / 2 * scale
                    xs = np.clip(cx.astype(int), 0, fwd.shape[1] - 1)
                    ys = np.clip(cy.astype(int), 0, fwd.shape[0] - 1)
                    flow_mag = np.linalg.norm(fwd[ys, xs], axis=1) / scale
                    match_stats.append({"row": row, "flow_mag": flow_mag.tolist()})
                    del pim, psmall, gray_p, fwd, warped, m
                area = ((pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])) / (
                    width * height
                )
                ceny = ((pred[:, 1] + pred[:, 3]) / 2) / height
                m01 = match_stats[0] or {
                    "row": [(0.0, False)] * pred.shape[0],
                    "flow_mag": [0.0] * pred.shape[0],
                }
                m02 = match_stats[1] or {
                    "row": [(0.0, False)] * pred.shape[0],
                    "flow_mag": [0.0] * pred.shape[0],
                }
                gt_iou = (
                    iou_matrix(pred[:, :4], gt)
                    if gt.shape[0]
                    else np.zeros((pred.shape[0], 0))
                )
                for i in range(pred.shape[0]):
                    s1, p1 = m01["row"][i]
                    s2, p2 = m02["row"][i]
                    feat = {
                        "own_score": float(pred[i, 4]),
                        "match1": s1,
                        "match2": s2,
                        "persist": int(p1) + int(p2),
                        "flow_mag": float(m01["flow_mag"][i]),
                        "area": float(area[i]),
                        "ceny": float(ceny[i]),
                        "mean_match": float(np.mean([s1, s2])),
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
