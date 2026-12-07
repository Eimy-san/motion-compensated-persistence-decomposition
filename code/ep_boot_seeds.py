#!/usr/bin/env python3
"""Per-seed moving-block bootstrap of the paired recall deltas (round 6)."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/pilot_package/scripts")
import ep_analysis as ep
from ep_round6_analysis import frame_deltas, mbb_mean, load_gt, frames_from, load_jsonl

RUNS = Path("/root/rivermind-data/runs")


def main():
    gt = load_gt(RUNS / "motion_features_s0_gt.csv")
    out = {}
    for s in ("s0", "s8", "s9", "s10", "s11", "s12"):
        fn = RUNS / (
            "motion_features_s0.jsonl" if s == "s0" else f"motion_features_{s}.jsonl"
        )
        wj = json.load(open(f"/root/newdir_runs/fusion_v5_{s}.json"))
        w = np.array(wj["h7"]["weights"])
        b = float(wj["h7"]["intercept"])
        fr = frames_from(load_jsonl(fn), gt)["data18"]
        d = frame_deltas(fr, w, b)
        res = {}
        for k, col in (("fp1", 1), ("fp2", 3)):
            # frame_deltas columns are [s@1, s@2, f@1, f@2]:
            # dR@1 = f@1 - s@1 (col2-col0); dR@2 = f@2 - s@2 (col3-col1).
            delta = d[:, 2] - d[:, 0] if col == 1 else d[:, 3] - d[:, 1]
            lo, hi, mean = mbb_mean(delta, 20, B=2000, seed=hash(s) % 1000)
            res[f"dR@{k}_L20"] = {"lo": lo, "hi": hi, "mean": mean}
        out[s] = res
        print(s, json.dumps(res), flush=True)
    json.dump(out, open(RUNS / "round6_boot_seeds.json", "w"), indent=1)
    print("BOOT_SEEDS_DONE", flush=True)


if __name__ == "__main__":
    main()
