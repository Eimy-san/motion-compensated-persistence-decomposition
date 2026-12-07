"""Route-A pilot: single vs fixed temporal fusion vs causal gate (FROZEN spec).

Implements research_belt_train_v1_20261128/ROUTE_A_PILOT_DRAFT.md exactly:
the frozen fusion rule, matcher, signals, calibration and reporting. No
training; read-only over validated val frames; writes one JSON report.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

CONF_MIN = 0.001
CONF_UTIL = 0.25
IOU_MATCH = 0.50
WARP_IOU = 0.30
FLOW_MAX_SIDE = 960
CALIB_SEQS = ("data5", "data11")
TEST_SEQ = "data18"


def list_val_frames(images_dir: Path) -> dict[str, list[tuple[int, Path, Path]]]:
    seqs: dict[str, list[tuple[int, Path, Path]]] = {}
    for img in sorted(images_dir.glob("*.jpg")):
        if img.name.startswith("._"):
            continue
        seq, fid = img.stem.rsplit("_", 1)
        lbl = images_dir.parent.parent / "labels" / "train" / (img.stem + ".txt")
        seqs.setdefault(seq, []).append((int(fid), img, lbl))
    for v in seqs.values():
        v.sort(key=lambda x: x[0])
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


def run_detector(model, path: Path) -> tuple[np.ndarray, np.ndarray]:
    result = model.predict(
        source=str(path), conf=CONF_MIN, iou=0.7, max_det=300, imgsz=640, verbose=False
    )[0]
    b = result.boxes
    boxes = (
        b.xyxy.cpu().numpy().astype(np.float64) if b is not None else np.empty((0, 4))
    )
    scores = (
        b.conf.cpu().numpy().astype(np.float64) if b is not None else np.empty((0,))
    )
    return boxes, scores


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


def ap101(scores: np.ndarray, matched: np.ndarray, n_gt: int) -> float:
    if n_gt == 0 or scores.size == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    matched = matched[order]
    tp = np.cumsum(matched).astype(np.float64)
    fp = np.cumsum(~matched).astype(np.float64)
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)
    return float(
        np.mean(
            [
                precision[recall >= t].max() if (recall >= t).any() else 0.0
                for t in np.arange(101) / 100.0
            ]
        )
    )


def greedy_match(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Return (per-pred matched flags, TP count, FP count) at conf>=CONF_UTIL."""
    keep = pred[:, 4] >= CONF_UTIL
    pred = pred[keep]
    if pred.shape[0] == 0:
        return np.zeros(0, dtype=bool), 0, 0
    m = iou_matrix(pred[:, :4], gt) if gt.shape[0] else np.zeros((pred.shape[0], 0))
    taken = np.zeros(gt.shape[0], dtype=bool)
    hit = np.zeros(pred.shape[0], dtype=bool)
    for i in range(pred.shape[0]):
        cand = np.where(m[i] >= IOU_MATCH)[0]
        cand = cand[~taken[cand]]
        if cand.size:
            taken[cand[np.argmax(m[i, cand])]] = True
            hit[i] = True
    tp = int(hit.sum())
    return hit, tp, int((~hit).sum())


def warp_boxes(boxes: np.ndarray, flow: np.ndarray, scale: float) -> np.ndarray:
    """Displace xyxy columns by center flow; flow is in small pixels.

    Accepts (n,4) or (n,5) arrays; extra columns (e.g. score) pass through.
    """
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


def fuse(key_pred: np.ndarray, warped_list: list[np.ndarray]) -> np.ndarray:
    """Rescore key-frame detections by mean with warped IoU>=0.3 matches."""
    out = key_pred.copy()
    if out.shape[0] == 0:
        return out
    for warped in warped_list:
        if warped.shape[0] == 0:
            continue
        m = iou_matrix(key_pred[:, :4], warped[:, :4])
        for i in range(key_pred.shape[0]):
            hit = np.where(m[i] >= WARP_IOU)[0]
            if hit.size:
                out[i, 4] = float(np.mean([key_pred[i, 4], *warped[hit, 4]]))
    return out


def fb_fraction(flow_fwd: np.ndarray, flow_bwd: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return float("nan")
    h, w = flow_fwd.shape[:2]
    ys, xs = np.where(mask)
    ys2 = np.clip(ys + flow_fwd[ys, xs, 1], 0, h - 1).astype(int)
    xs2 = np.clip(xs + flow_fwd[ys, xs, 0], 0, w - 1).astype(int)
    err = np.linalg.norm(flow_fwd[ys, xs] + flow_bwd[ys2, xs2], axis=1)
    return float((err < 1.0).mean())


def rank_auc(values: np.ndarray, labels: np.ndarray) -> float:
    """AUC of signal separating helpful (1) from harmful (0) frames; NaN skipped."""
    ok = ~np.isnan(values)
    v, l = values[ok], labels[ok]
    if l.sum() == 0 or (1 - l).sum() == 0:
        return float("nan")
    order = np.argsort(v, kind="stable")
    ranks = np.empty(len(v), dtype=np.float64)
    sorted_v = v[order]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos, n_neg = l.sum(), (1 - l).sum()
    return float((ranks[l == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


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
    model = YOLO(args.weights)
    seqs = list_val_frames(images_dir)

    preds: dict[str, np.ndarray] = {}
    for frames in seqs.values():
        for _, img, _ in frames:
            if img.name not in preds:
                boxes, scores = run_detector(model, img)
                preds[img.name] = (
                    np.concatenate([boxes, scores[:, None]], axis=1)
                    if boxes.size
                    else np.zeros((0, 5))
                )

    per_seq_frames: dict[str, list[dict]] = {s: [] for s in seqs}
    for seq, frames in seqs.items():
        by_id = {fid: img for fid, img, _ in frames}
        for fid, img, lbl in frames:
            if fid < 2 or (fid - 1) not in by_id or (fid - 2) not in by_id:
                continue
            key = cv2.imread(str(img), cv2.IMREAD_COLOR)
            if key is None:
                raise SystemExit(f"cannot read {img}")
            height, width = key.shape[:2]
            gt = load_gt(
                images_dir.parent.parent / "labels" / "train" / (img.stem + ".txt"),
                width,
                height,
            )
            if gt.shape[0] == 0:
                continue
            scale = FLOW_MAX_SIDE / max(width, height)
            small = cv2.resize(
                key, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            gray_key = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            single = preds[img.name]
            warped_list, prev_imgs, fb_pair = [], [], None
            for d in (1, 2):
                pimg = by_id[fid - d]
                pim = cv2.imread(str(pimg), cv2.IMREAD_COLOR)
                if pim is None:
                    raise SystemExit(f"cannot read {pimg}")
                prev_imgs.append(pim)
                psmall = cv2.resize(
                    pim, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
                gray_p = cv2.cvtColor(psmall, cv2.COLOR_BGR2GRAY)
                fwd, bwd = compute_flow_pair(gray_p, gray_key)
                warped_list.append(warp_boxes(preds[pimg.name], fwd, scale))
                if d == 1:
                    fb_pair = (fwd, bwd)
                del psmall, gray_p, fwd, bwd
            if fb_pair is None:
                raise SystemExit("flow pair missing")
            fused = fuse(single, warped_list)
            _, tp_s, fp_s = greedy_match(single, gt)
            _, tp_t, fp_t = greedy_match(fused, gt)
            util_s, util_t = tp_s - fp_s, tp_t - fp_t
            mask = np.zeros(gray_key.shape, dtype=bool)
            hi = single[single[:, 4] >= CONF_UTIL]
            for b in hi:
                x1, y1 = max(int(b[0] * scale), 0), max(int(b[1] * scale), 0)
                x2 = min(int(b[2] * scale), gray_key.shape[1] - 1)
                y2 = min(int(b[3] * scale), gray_key.shape[0] - 1)
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = True
            fb_val = fb_fraction(fb_pair[0], fb_pair[1], mask)
            sharp = float(cv2.Laplacian(gray_key, cv2.CV_64F).var())
            per_seq_frames[seq].append(
                {
                    "name": img.name,
                    "single": single,
                    "temporal": fused,
                    "gt": gt,
                    "util_single": util_s,
                    "util_temporal": util_t,
                    "sig_maxconf": float(single[:, 4].max())
                    if single.shape[0]
                    else 0.0,
                    "sig_fb": fb_val,
                    "sig_sharp": sharp,
                }
            )
            del key, prev_imgs

    def pooled(seq_names: list[str], arm: str) -> float:
        frames = [fr for s in seq_names for fr in per_seq_frames[s]]
        return evaluate(frames, arm)

    def evaluate(frames: list[dict], arm: str) -> float:
        scores, matched, n_gt = [], [], 0
        for fr in frames:
            pred = fr[arm]
            n_gt += fr["gt"].shape[0]
            if pred.shape[0] == 0:
                continue
            if fr["gt"].shape[0] == 0:
                scores.extend(pred[:, 4].tolist())
                matched.extend([False] * pred.shape[0])
                continue
            m = iou_matrix(pred[:, :4], fr["gt"])
            order = np.argsort(-pred[:, 4], kind="stable")
            taken = np.zeros(fr["gt"].shape[0], dtype=bool)
            hit = np.zeros(pred.shape[0], dtype=bool)
            for i in order:
                cand = np.where(m[i] >= IOU_MATCH)[0]
                cand = cand[~taken[cand]]
                if cand.size:
                    taken[cand[np.argmax(m[i, cand])]] = True
                    hit[i] = True
            scores.extend(pred[order, 4].tolist())
            matched.extend(hit[order].tolist())
        return ap101(np.array(scores), np.array(matched, dtype=bool), n_gt)

    all_seqs = list(seqs)
    report = {"ap": {}, "oracle": {}, "gate": {}}
    report["ap"]["overall_single"] = pooled(all_seqs, "single")
    report["ap"]["overall_temporal"] = pooled(all_seqs, "temporal")
    report["ap"]["per_sequence"] = {
        s: {
            "single": pooled([s], "single"),
            "temporal": pooled([s], "temporal"),
            "n_key_frames": len(per_seq_frames[s]),
        }
        for s in all_seqs
    }

    calib_frames = [
        fr for s in CALIB_SEQS if s in per_seq_frames for fr in per_seq_frames[s]
    ]
    test_frames = per_seq_frames.get(TEST_SEQ, [])
    diff = np.array([fr["util_temporal"] - fr["util_single"] for fr in calib_frames])
    report["oracle"]["calib_frames"] = int(len(diff))
    report["oracle"]["calib_temporal_better"] = int((diff > 0).sum())
    report["oracle"]["calib_temporal_worse"] = int((diff < 0).sum())

    all_key = calib_frames + test_frames
    oracle_preds = []
    o_better = o_worse = 0
    for fr in all_key:
        if fr["util_temporal"] > fr["util_single"]:
            oracle_preds.append(fr["temporal"])
            o_better += 1
        elif fr["util_temporal"] < fr["util_single"]:
            oracle_preds.append(fr["single"])
            o_worse += 1
        else:
            oracle_preds.append(fr["single"])
    report["oracle"]["all_key_temporal_better"] = o_better
    report["oracle"]["all_key_temporal_worse"] = o_worse
    oracle_frames = [dict(fr, routed=p) for fr, p in zip(all_key, oracle_preds)]
    report["oracle"]["ap_routed_all_key"] = evaluate(
        [dict(f, routed=f["routed"]) for f in oracle_frames], "routed"
    )

    labels = (diff > 0).astype(int)
    sig_arrays = {
        k: np.array([fr[k] for fr in calib_frames])
        for k in ("sig_maxconf", "sig_fb", "sig_sharp")
    }
    aucs = {k: rank_auc(v, labels) for k, v in sig_arrays.items()}
    report["gate"]["calib_auc"] = aucs
    best = max(aucs, key=lambda k: abs(aucs[k]) if not np.isnan(aucs[k]) else -1)
    report["gate"]["chosen_signal"] = best
    v = sig_arrays[best]
    ok = ~np.isnan(v)
    thr_best, bal_best = None, -1.0
    for thr in np.unique(v[ok]):
        side_hi = v >= thr
        for orient, route_temporal in (("hi", side_hi), ("lo", ~side_hi)):
            pred_help = route_temporal[ok]
            tpr = pred_help[labels == 1].mean() if labels.sum() else 0.0
            tnr = (~pred_help[labels == 0]).mean() if (1 - labels).sum() else 0.0
            bal = (tpr + tnr) / 2
            if bal > bal_best:
                bal_best, thr_best = bal, (float(thr), orient)
    report["gate"]["calib_balanced_acc"] = float(bal_best)
    report["gate"]["threshold"] = thr_best

    routed_test = []
    if test_frames and thr_best is not None:
        thr, orient = thr_best
        tv = np.array([fr[best] for fr in test_frames])
        for fr, val in zip(test_frames, tv):
            if np.isnan(val):
                routed_test.append(fr["single"])
            else:
                go_temporal = (val >= thr) if orient == "hi" else (val < thr)
                routed_test.append(fr["temporal"] if go_temporal else fr["single"])
    report["gate"]["routed_test_ap"] = (
        evaluate(
            [dict(f, routed=p) for f, p in zip(test_frames, routed_test)], "routed"
        )
        if test_frames
        else None
    )
    report["gate"]["routed_temporal_fraction_test"] = (
        float(np.mean([p is f["temporal"] for f, p in zip(test_frames, routed_test)]))
        if test_frames and routed_test
        else None
    )

    stop1 = report["oracle"]["all_key_temporal_better"] / max(len(all_key), 1) < 0.02
    auc_val = abs(aucs.get(best, float("nan")))
    stop2 = (not np.isnan(auc_val)) and auc_val < 0.6
    report["stop_rules"] = {
        "oracle_opportunity_lt2pct": bool(stop1),
        "gate_separation_lt060": bool(stop2),
        "decision": "STOP" if (stop1 or stop2) else "CONTINUE",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def compute_flow_pair(gray_a: np.ndarray, gray_b: np.ndarray):
    fwd = cv2.calcOpticalFlowFarneback(gray_a, gray_b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    bwd = cv2.calcOpticalFlowFarneback(gray_b, gray_a, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    return fwd, bwd


if __name__ == "__main__":
    main()
