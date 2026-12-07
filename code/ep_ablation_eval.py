#!/usr/bin/env python3
"""E-R2 canonical evaluation: all runtime/resolution variants scored with
the SAME evaluator (ep_analysis.eval_seq) and the FROZEN s0 corrector.

Variants (each re-extracted over the identical 985 data18 frames from
dataset_split/images/val, same detector weights, conf floor, lags):
  archived  : the archived s0 extraction (pipeline control)
  flow960   : fresh re-extraction at FLOW_SIDE=960  (re-extraction control)
  flow640   : FLOW_SIDE=640
  flow480   : FLOW_SIDE=480
  flow960_l1: FLOW_SIDE=960 with --lags 1 (no second-lag evidence)

Frozen weights: fusion_v5_s0.json h7 (fitted on the archived 15-stream
pool; the variants never touch the fitting pool).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/root/pilot_package/scripts")
from ep_analysis import eval_seq  # noqa: E402

import csv  # noqa: E402
import numpy as np  # noqa: E402

RUNS = Path("/root/rivermind-data/runs")
GT = Path("/root/newdir_runs/motion_features_s0_gt.csv")
REF = json.load(open("/root/newdir_runs/fusion_v5_s0.json"))
W = REF["h7"]["weights"]
B = float(REF["h7"]["intercept"])

gt = defaultdict(list)
with open(GT) as f:
    for row in csv.DictReader(f):
        gt[row["name"]].append(
            [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
        )


def data18_frames(path):
    by_name = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["seq"] == "data18":
            by_name[r["name"]].append(r)
    return {
        name: (
            cands,
            np.array(gt.get(name, []), dtype=float).reshape(-1, 4),
            len(gt.get(name, [])),
        )
        for name, cands in by_name.items()
    }


variants = {
    "archived": RUNS / "motion_features_s0.jsonl",
    "flow960": RUNS / "abl_flow960.jsonl",
    "flow640": RUNS / "abl_flow640.jsonl",
    "flow480": RUNS / "abl_flow480.jsonl",
    "flow960_lag1": RUNS / "abl_lag1.jsonl",
}
out = {
    "protocol": {
        "evaluator": "ep_analysis.eval_seq",
        "weights": "frozen fusion_v5_s0 h7",
        "frames": "data18 985",
    }
}
for label, path in variants.items():
    frames = data18_frames(path)
    h = eval_seq(frames, W, B)
    out[label] = {
        "ap_single": h["ap_single"],
        "ap_fused": h["ap_fused"],
        "recall_fp2_single": h["recall_fp2_single"],
        "recall_fp2_fused": h["recall_fp2_fused"],
        "frames": len(frames),
    }
    print(label, json.dumps(out[label]), flush=True)

(RUNS / "ablation_runtime_tradeoff.json").write_text(json.dumps(out, indent=1))
print("saved canonical trade-off", flush=True)
