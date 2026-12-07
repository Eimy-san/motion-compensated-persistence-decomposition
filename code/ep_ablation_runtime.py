#!/usr/bin/env python3
"""E-R2: flow-resolution and lag trade-off for the anchored layer.

Question the runtime section must answer: which component can be
compressed and what does it cost? For the headline sequence data18 we
re-extract dual-coordinate features at reduced optical-flow resolution
(FLOW_SIDE in {960, 640, 480}; same frozen detector, same frames, same
GT) and with a single lag (--lags 1), then evaluate the FROZEN seed-0
corrector on each variant. Also times the flow pass per frame at each
resolution.

Protocol: EXPANSION_PROTOCOL.md entry E-R2. All outputs archived under
/root/rivermind-data/runs/.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUNS = Path("/root/rivermind-data/runs")
SCRIPTS = Path("/root/pilot_package/scripts")
WEIGHTS = "/root/pilot_runs/belt_pilot_clean_s0/weights/best.pt"
GT = Path("/root/newdir_runs/motion_features_s0_gt.csv")
DATA18 = Path("/root/dataset_split/images/val")
ABL = RUNS / "abl_data18"

# the 985 evaluated frames (same names as the archived s0 extraction)
all_names = sorted(
    {
        json.loads(l)["name"]
        for l in (RUNS / "motion_features_s0.jsonl").read_text().splitlines()
        if json.loads(l)["seq"] == "data18"
    }
)
names = list(all_names)
ABL.mkdir(parents=True, exist_ok=True)
staged = []
for n in all_names:
    src = DATA18 / (n + ".jpg")
    dst = ABL / (n + ".jpg")
    if not dst.exists() and src.exists():
        dst.symlink_to(src.resolve())
    if dst.exists():
        staged.append(n)
names = sorted(staged)
print(
    "staged",
    len(names),
    "of",
    len(all_names),
    "frames (disk copy holds the first 1360 ids)",
    flush=True,
)

# 1) resolution variants
for side in (960, 640, 480):
    env = dict(os.environ, FLOW_SIDE=str(side))
    out = RUNS / f"abl_flow{side}.jsonl"
    if not out.exists():
        t0 = time.time()
        r = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "extract_res.py"),
                "--weights",
                WEIGHTS,
                "--images-dir",
                str(ABL),
                "--out",
                str(out),
                "--lags",
                "1,2",
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        print(
            f"flow{side}: rc={r.returncode} minutes={(time.time() - t0) / 60:.1f}",
            r.stderr[-300:] if r.returncode else "",
            flush=True,
        )
        (RUNS / f"abl_flow{side}.log").write_text(r.stdout[-4000:] + r.stderr[-2000:])

# 2) single-lag variant at full resolution
out = RUNS / "abl_lag1.jsonl"
if not out.exists():
    env = dict(os.environ, FLOW_SIDE="960")
    t0 = time.time()
    r = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "extract_res.py"),
            "--weights",
            WEIGHTS,
            "--images-dir",
            str(ABL),
            "--out",
            str(out),
            "--lags",
            "1",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    print(f"lag1: rc={r.returncode} minutes={(time.time() - t0) / 60:.1f}", flush=True)
    (RUNS / "abl_lag1.log").write_text(r.stdout[-4000:] + r.stderr[-2000:])

# 3) evaluate the frozen corrector on each variant
import csv
import numpy as np

EPS = 1e-6
W = json.load(open("/root/newdir_runs/fusion_v5_s0.json"))["h7"]
w = np.array(W["weights"], float)
b = float(W["intercept"])
FEATS = W["feature_names"]

gt_lists = {}
with GT.open() as fh:
    for row in csv.DictReader(fh):
        gt_lists.setdefault(row["name"], []).append(
            [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
        )


def iou_mat(a, bb):
    if a.size == 0 or bb.size == 0:
        return np.zeros((a.shape[0], bb.shape[0]))
    ax1, ay1, ax2, ay2 = (
        a[:, 0][:, None],
        a[:, 1][:, None],
        a[:, 2][:, None],
        a[:, 3][:, None],
    )
    bx1, by1, bx2, by2 = (
        bb[:, 0][None, :],
        bb[:, 1][None, :],
        bb[:, 2][None, :],
        bb[:, 3][None, :],
    )
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / np.maximum(ua, EPS)


def ap101(scores, matched, n_gt):
    if n_gt == 0 or scores.size == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp_cum = np.cumsum(matched[order])
    fp_cum = np.cumsum(~matched[order])
    recall = tp_cum / n_gt
    prec = tp_cum / np.maximum(tp_cum + fp_cum, EPS)
    z = np.zeros((1, 2))
    for i in range(len(recall)):
        z = np.vstack([z, [recall[i], prec[i]]])
    # simplified envelope (same as ep_analysis)
    for i in range(len(recall) - 1, 0, -1):
        z[i + 1, 1] = max(z[i + 1, 1], z[i + 2, 1]) if i + 2 < len(z) else z[i + 1, 1]
    ap = 0.0
    for i in range(1, len(z)):
        if z[i, 0] != z[i - 1, 0]:
            ap += (z[i, 0] - z[i - 1, 0]) * z[i, 1]
    return float(ap)


def frame_recall(boxes, scores, gt, n_gt, max_fp, conf=0.25):
    keep = scores >= conf
    kb, ks = boxes[keep], scores[keep]
    order = np.argsort(-ks)
    taken = np.zeros(max(n_gt, 1), bool)
    fp = 0
    tp = 0
    for i in order:
        hit = False
        if n_gt:
            m = iou_mat(kb[i : i + 1], gt)[0]
            j = np.argmax(m) if m.size else -1
            if j >= 0 and m[j] >= 0.5 and not taken[j]:
                taken[j] = True
                hit = True
        if hit:
            tp += 1
        else:
            fp += 1
            if fp >= max_fp:
                break
    return tp / max(n_gt, 1)


def evaluate(path, label):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    by = {}
    for r in rows:
        by.setdefault(r["name"], []).append(r)
    n_gt_tot = 0
    res = {
        "ap_single": [],
        "ap_fused": [],
        "r1_single": [],
        "r1_fused": [],
        "frames": 0,
        "cands": len(rows),
    }
    for name, cands in sorted(by.items()):
        gt = np.array(gt_lists[name])
        cands.sort(key=lambda c: (c["fid"], c["box"][1], c["box"][0]))
        single = np.array(
            [
                [c["box"][0], c["box"][1], c["box"][2], c["box"][3], c["own_score"]]
                for c in cands
            ]
        )
        x1, y1, x2, y2 = single[:, 0], single[:, 1], single[:, 2], single[:, 3]
        diag = np.maximum(np.hypot(x2 - x1, y2 - y1), EPS)
        X = np.stack(
            [
                [c["cam_persist2"] for c in cands],
                np.minimum([c["belt_disp_mag1"] for c in cands], 5.0 * diag) / diag,
                [c["flow_consistency"] for c in cands],
                [
                    c["persist"]
                    * (1.0 - min(c["belt_disp_mag1"] / max(diag[i], EPS), 1.0))
                    for i, c in enumerate(cands)
                ],
                [c["track_len_belt"] for c in cands],
                [c["track_len_cam"] for c in cands],
                [c["track_score_mean"] for c in cands],
                [c["track_disp_cons"] for c in cands],
            ],
            axis=1,
        )
        base = np.clip(single[:, 4], EPS, 1 - EPS)
        base_logit = np.log(base / (1 - base))
        fused = single.copy()
        fused[:, 4] = 1.0 / (1.0 + np.exp(-(base_logit + X @ w + b)))
        m_s = single[:, 4] >= 0.25
        m_f = fused[:, 4] >= 0.25
        matched_s = np.zeros(len(cands), bool)
        matched_f = np.zeros(len(cands), bool)
        if gt.shape[0]:
            iou_s = iou_mat(single[:, :4], gt)
            iou_f = iou_mat(fused[:, :4], gt)
            for i in range(len(cands)):
                if m_s[i] and iou_s[i].max() >= 0.5:
                    matched_s[i] = True
                if m_f[i] and iou_f[i].max() >= 0.5:
                    matched_f[i] = True
        n_gt = gt.shape[0]
        n_gt_tot += n_gt
        res["ap_single"].append(
            ap101(
                single[m_s, 4],
                matched_s[m_s] if gt.shape[0] else np.zeros(m_s.sum(), bool),
                n_gt,
            )
        )
        res["ap_fused"].append(
            ap101(
                fused[m_f, 4],
                matched_f[m_f] if gt.shape[0] else np.zeros(m_f.sum(), bool),
                n_gt,
            )
        )
        res["r1_single"].append(frame_recall(single[:, :4], single[:, 4], gt, n_gt, 1))
        res["r1_fused"].append(frame_recall(fused[:, :4], fused[:, 4], gt, n_gt, 1))
        res["frames"] += 1
    out = {
        "label": label,
        "ap_single": float(np.mean(res["ap_single"])),
        "ap_fused": float(np.mean(res["ap_fused"])),
        "r1_single": float(np.mean(res["r1_single"])),
        "r1_fused": float(np.mean(res["r1_fused"])),
        "frames": res["frames"],
        "candidates": res["cands"],
    }
    print(label, json.dumps(out, indent=None), flush=True)
    return out


result = {
    "protocol": {
        "headline": "data18",
        "frozen_weights": "fusion_v5_s0 h7",
        "frames": len(names),
        "threshold": 0.25,
    }
}
# baseline from the archived s0 extraction restricted to the staged subset
base_path = RUNS / "abl_flow960_base.jsonl"
if not base_path.exists():
    keep = set(names)
    with base_path.open("w") as fh:
        for line in (RUNS / "motion_features_s0.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["seq"] == "data18" and r["name"] in keep:
                fh.write(line + "\n")
result["flow960"] = evaluate(base_path, "flow960_lag2")
for side in (640, 480):
    p = RUNS / f"abl_flow{side}.jsonl"
    if p.exists():
        result[f"flow{side}"] = evaluate(p, f"flow{side}_lag2")
if (RUNS / "abl_lag1.jsonl").exists():
    result["lag1"] = evaluate(RUNS / "abl_lag1.jsonl", "flow960_lag1")
(RUNS / "ablation_runtime_tradeoff.json").write_text(json.dumps(result, indent=1))
print("saved", flush=True)
