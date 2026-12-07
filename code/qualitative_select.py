#!/usr/bin/env python3
"""E-D qualitative frame selection (EXPANSION_PROTOCOL.md). Frozen rule.

Selects, from seed-0 headline rows (data18):
  two frames whose largest unmatched cam_persist2==2 candidate has the
  biggest corrected-score drop (suppressed false positives), and one frame
  where a true positive is retained/boosted with the largest margin.
Writes /root/newdir_runs/qualitative_selection.json and copies the three
frames into /root/newdir_runs/qual_frames/.
"""

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

FEAT = Path("/root/newdir_runs/motion_features_s0.jsonl")
GT = Path("/root/newdir_runs/motion_features_s0_gt.csv")
V5 = Path("/root/newdir_runs/fusion_v5_s0.json")
IMGDIR = Path("/root/yolo_train_v1/images/train")
OUT = Path("/root/newdir_runs/qualitative_selection.json")
FRAMEDIR = Path("/root/newdir_runs/qual_frames")
EPS = 1e-6
TRACK_FEATS = ["track_len_belt", "track_len_cam", "track_score_mean", "track_disp_cons"]

rows = [json.loads(l) for l in FEAT.read_text().splitlines()]
rows = [r for r in rows if r["seq"] == "data18"]
w = np.array(json.load(open(V5))["h7"]["weights"])
b = float(json.load(open(V5))["h7"]["intercept"])
names = json.load(open(V5))["h7"]["feature_names"]
assert (
    names
    == ["cam_persist2", "disp_ratio_raw", "flow_consistency", "persist_lowdisp"]
    + TRACK_FEATS
)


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


by_name = {}
for r in rows:
    X = np.array(vec(r))
    z = float(X @ w + b)
    r["corr"] = 1.0 / (1.0 + np.exp(-z))
    by_name.setdefault(r["name"], []).append(r)

# per-frame: max drop among unmatched cam_persist2==2; max TP margin
frame_stats = []
for name, cands in by_name.items():
    drops = [
        (c["own_score"] - c["corr"], c)
        for c in cands
        if c["label"] == 0 and c["cam_persist2"] == 2
    ]
    margins = [(c["corr"] - c["own_score"], c) for c in cands if c["label"] == 1]
    frame_stats.append(
        {
            "name": name,
            "fid": cands[0]["fid"],
            "n_cand": len(cands),
            "max_fp_drop": max(drops)[0] if drops else None,
            "best_fp": max(drops)[1] if drops else None,
            "max_tp_margin": max(margins)[0] if margins else None,
            "best_tp": max(margins)[1] if margins else None,
        }
    )

fp_frames = [f for f in frame_stats if f["max_fp_drop"] is not None]
fp_frames.sort(key=lambda f: -f["max_fp_drop"])
tp_frames = [f for f in frame_stats if f["max_tp_margin"] is not None]
tp_frames.sort(key=lambda f: -f["max_tp_margin"])

selected = [fp_frames[0], fp_frames[1], tp_frames[0]]
out = {
    "protocol": "EXPANSION_PROTOCOL.md E-D",
    "rule": "two frames with largest suppressed unmatched cam_persist2==2 FP "
    "(own_score - corrected), one frame with largest corrected-own margin on a TP",
    "weights": w.tolist(),
    "intercept": b,
    "feature_names": names,
    "candidates_fp_top5": [
        {
            "name": f["name"],
            "max_fp_drop": f["max_fp_drop"],
            "box": f["best_fp"]["box"],
            "own": f["best_fp"]["own_score"],
            "corr": f["best_fp"]["corr"],
            "cam_persist2": f["best_fp"]["cam_persist2"],
        }
        for f in fp_frames[:5]
    ],
    "candidates_tp_top5": [
        {
            "name": f["name"],
            "max_tp_margin": f["max_tp_margin"],
            "box": f["best_tp"]["box"],
            "own": f["best_tp"]["own_score"],
            "corr": f["best_tp"]["corr"],
        }
        for f in tp_frames[:5]
    ],
    "selected": [],
}
FRAMEDIR.mkdir(exist_ok=True)
for f in selected:
    cands = by_name[f["name"]]
    img = IMGDIR / (f["name"] + ".jpg")
    assert img.exists(), img
    shutil.copy(img, FRAMEDIR / img.name)
    out["selected"].append(
        {
            "name": f["name"],
            "file": img.name,
            "cands": [
                {
                    "box": c["box"],
                    "label": c["label"],
                    "own": c["own_score"],
                    "corr": c["corr"],
                    "cam_persist2": c["cam_persist2"],
                }
                for c in cands
            ],
        }
    )
OUT.write_text(json.dumps(out, indent=2))
print("selected:", [s["name"] for s in out["selected"]])
print("fp drops:", [round(f["max_fp_drop"], 3) for f in fp_frames[:5]])
print("tp margins:", [round(f["max_tp_margin"], 3) for f in tp_frames[:5]])
