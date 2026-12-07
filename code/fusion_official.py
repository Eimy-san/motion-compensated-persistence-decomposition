#!/usr/bin/env python3
"""E-O.3 zero-shot official evaluation (EXPANSION_PROTOCOL.md E-O).

Applies the FROZEN pilot correctors (no refitting) to sequences from the
official BeltCrack9kd val/test streams and reports, per sequence and
pooled: single AP50, fused AP50, frame recall at FP budgets 1/2/5
(per-frame rule, conf 0.25), plus the persistence-precision diagnostic
(Wilson CIs) per stream. All inputs archived; nothing is tuned.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

EPS = 1e-6
TRACK_FEATS = ["track_len_belt", "track_len_cam", "track_score_mean", "track_disp_cons"]
FEAT_NAMES = [
    "cam_persist2",
    "disp_ratio_raw",
    "flow_consistency",
    "persist_lowdisp",
] + TRACK_FEATS


def iou_matrix(a, b):
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]))
    ax1, ay1, ax2, ay2 = (
        a[:, 0][:, None],
        a[:, 1][:, None],
        a[:, 2][:, None],
        a[:, 3][:, None],
    )
    bx1, by1, bx2, by2 = (
        b[:, 0][None, :],
        b[:, 1][None, :],
        b[:, 2][None, :],
        b[:, 3][None, :],
    )
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / np.maximum(ua, EPS)


def ap50_voc(scores, boxes, labels, gt_boxes, n_gt):
    """VOC-style AP50; greedy one-to-one IoU>=0.5 matching in score order."""
    gt = np.array(gt_boxes, dtype=float).reshape(-1, 4)
    order = np.argsort(-scores, kind="stable")
    matched = np.zeros(max(n_gt, 1), dtype=bool)
    tps, fps = [], []
    for i in order:
        hit = 0
        if labels[i] and n_gt:
            ious = iou_matrix(boxes[i:i + 1], gt)[0]
            cand = np.where(ious >= 0.5)[0]
            cand = np.array([j for j in cand if not matched[j]])
            if cand.size:
                matched[cand[np.argmax(ious[cand])]] = True
                hit = 1
        tps.append(hit)
        fps.append(1 - hit)
    tp = np.cumsum(tps).astype(float)
    fp = np.cumsum(fps).astype(float)
    rec = tp / max(n_gt, 1)
    prec = tp / np.maximum(tp + fp, EPS)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def recall_at_fp(frames, key, max_fp, conf=0.25):
    recalls = []
    for fr in frames:
        keep = [c for c in fr["cands"] if c[key] >= conf]
        keep.sort(key=lambda c: -c[key])
        fp = tp = 0
        if keep and fr["n_gt"]:
            taken = [False] * fr["n_gt"]
            for c in keep:
                ious = [max(0.0, iou_box(c["box"], g)) for g in fr["gt"]]
                order = np.argsort(-np.array(ious))
                hit = False
                for gi in order:
                    if ious[gi] >= 0.5 and not taken[gi]:
                        taken[gi] = True
                        tp += 1
                        hit = True
                        break
                if not hit:
                    fp += 1
                    if fp > max_fp:
                        break
        elif keep:
            fp = len(keep)
        if fr["n_gt"] == 0:
            recalls.append(1.0 if fp <= max_fp else 0.0)
        else:
            recalls.append(1.0 if (fp <= max_fp and tp > 0) else 0.0)
    return float(np.mean(recalls)) if recalls else 0.0


def iou_box(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, EPS)


def vec(r):
    x1, y1, x2, y2 = r["box"]
    diag = max(float(np.hypot(x2 - x1, y2 - y1)), EPS)
    dr = min(r["belt_disp_mag1"] / diag, 1.0)
    return [
        float(r["cam_persist2"]),
        min(r["belt_disp_mag1"] / diag, 5.0),
        float(r["flow_consistency"]),
        float(r["persist"]) * (1.0 - dr),
    ] + [float(r[f]) for f in TRACK_FEATS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--weights", required=True, help="frozen pilot fusion json (h7)")
    ap.add_argument("--eval-seqs", required=True, help="comma list of sequence names")
    ap.add_argument("--images", default=None, help="flat images dir for frame sizes")
    ap.add_argument("--labels", required=True, help="YOLO label txt dir")
    ap.add_argument("--sizes-json", default=None,
                    help="optional name->W,H json; else inferred from box areas")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.features).read_text().splitlines()]
    wj = json.load(open(args.weights))
    w = np.array(wj["h7"]["weights"])
    b = float(wj["h7"]["intercept"])
    assert wj["h7"]["feature_names"] == FEAT_NAMES

    eval_seqs = args.eval_seqs.split(",")
    result = {
        "tag": args.tag,
        "weights_source": args.weights,
        "eval_seqs": eval_seqs,
        "per_seq": {},
        "pooled": {},
    }
    pooled_frames = []
    for seq in eval_seqs:
        srows = [r for r in rows if r["seq"] == seq]
        if not srows:
            continue
        # ground truth from YOLO label txts (denormalised per-frame)
        sizes = {}
        if args.sizes_json:
            sizes = json.load(open(args.sizes_json))
        gts = {}
        CAND = [(3840, 2160), (1920, 1080), (2160, 3840), (1080, 1920)]
        for r in srows:
            name = r["name"]
            if name in sizes:
                pass
            elif args.images:
                img = cv2.imread(str(Path(args.images) / (name + ".jpg")))
                assert img is not None, name
                H, W = img.shape[:2]
                sizes[name] = (W, H)
            else:
                x1, y1, x2, y2 = r["box"]
                ba = max((x2 - x1) * (y2 - y1), EPS)
                wh = ba / max(float(r["area"]), EPS) if r.get("area") else 0.0
                W, H = min(CAND, key=lambda c: abs(c[0] * c[1] - wh)) if wh else (3840, 2160)
                sizes[name] = (W, H)
                g = []
                lt = Path(args.labels) / (name + ".txt")
                if lt.exists():
                    for line in lt.read_text().splitlines():
                        p = line.split()
                        if len(p) != 5:
                            continue
                        cx, cy, bw, bh = (float(v) for v in p[1:])
                        g.append([(cx - bw / 2) * W, (cy - bh / 2) * H,
                                  (cx + bw / 2) * W, (cy + bh / 2) * H])
                gts[name] = g
        by_name = {}
        for r in srows:
            base = min(max(r["own_score"], EPS), 1 - EPS)
            z = float(np.log(base / (1 - base)) + np.array(vec(r)) @ w + b)
            r["corr"] = 1.0 / (1.0 + np.exp(-z))
            by_name.setdefault(r["name"], []).append(r)
        frames = []
        for name, cands in sorted(by_name.items()):
            cands.sort(key=lambda c: (c["fid"], c["box"][1], c["box"][0]))
            frames.append({"name": name, "gt": gts.get(name, []),
                           "n_gt": len(gts.get(name, [])), "cands": cands})
        n_gt = sum(f["n_gt"] for f in frames)
        s_boxes = np.array([c["box"] for f in frames for c in f["cands"]])
        s_lab = np.array([c["label"] for f in frames for c in f["cands"]])
        s_sc = np.array([c["own_score"] for f in frames for c in f["cands"]])
        f_sc = np.array([c["corr"] for f in frames for c in f["cands"]])
        gt_all = [g for f in frames for g in f["gt"]]
        per = {
            "n_frames": len(frames),
            "n_gt": n_gt,
            "n_cand": len(s_lab),
            "ap_single": ap50_voc(s_sc, s_boxes, s_lab, gt_all, n_gt),
            "ap_fused": ap50_voc(f_sc, s_boxes, s_lab, gt_all, n_gt),
            "recall_fp1_single": recall_at_fp(frames, "own_score", 1),
            "recall_fp1_fused": recall_at_fp(frames, "corr", 1),
            "recall_fp2_single": recall_at_fp(frames, "own_score", 2),
            "recall_fp2_fused": recall_at_fp(frames, "corr", 2),
            "recall_fp5_single": recall_at_fp(frames, "own_score", 5),
            "recall_fp5_fused": recall_at_fp(frames, "corr", 5),
        }
        # persistence-precision diagnostic (conf>=0.25 candidates)
        hi = [c for f in frames for c in f["cands"] if c["own_score"] >= 0.25]
        for k in ("p2", "np"):
            sel = [
                c
                for c in hi
                if (c["cam_persist2"] == 2 if k == "p2" else c["cam_persist2"] < 2)
            ]
            n = len(sel)
            t = sum(c["label"] for c in sel)
            p = t / n if n else float("nan")
            lo = hi_ = None
            if n:
                z = 1.959963984540054
                den = 1 + z * z / n
                ctr = (t + z * z / 2) / den
                half = (
                    z * np.sqrt((t / n) * (1 - t / n) / n + z * z / (4 * n * n)) / den
                )
                lo, hi_ = ctr - half, ctr + half
            per[f"prec_{k}"] = {"n": n, "tp": t, "p": p, "lo": lo, "hi": hi_}
        result["per_seq"][seq] = per
        pooled_frames.extend(frames)

    # pooled
    all_c = [c for f in pooled_frames for c in f["cands"]]
    for c in all_c:
        base = min(max(c["own_score"], EPS), 1 - EPS)
        z = float(np.log(base / (1 - base)) + np.array(vec(c)) @ w + b)
        c["corr"] = 1.0 / (1.0 + np.exp(-z))
    s_sc = np.array([c["own_score"] for c in all_c])
    f_sc = np.array([c["corr"] for c in all_c])
    s_b = np.array([c["box"] for c in all_c])
    s_l = np.array([c["label"] for c in all_c])
    n_gt = sum(f["n_gt"] for f in pooled_frames)
    gt_all = [g for f in pooled_frames for g in f["gt"]]
    result["pooled"] = {
        "n_frames": len(pooled_frames),
        "n_gt": n_gt,
        "n_cand": len(all_c),
        "ap_single": ap50_voc(s_sc, s_b, s_l, gt_all, n_gt),
        "ap_fused": ap50_voc(f_sc, s_b, s_l, gt_all, n_gt),
        "recall_fp1_single": recall_at_fp(pooled_frames, "own_score", 1),
        "recall_fp1_fused": recall_at_fp(pooled_frames, "corr", 1),
        "recall_fp2_single": recall_at_fp(pooled_frames, "own_score", 2),
        "recall_fp2_fused": recall_at_fp(pooled_frames, "corr", 2),
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result["pooled"], indent=1))


if __name__ == "__main__":
    main()
