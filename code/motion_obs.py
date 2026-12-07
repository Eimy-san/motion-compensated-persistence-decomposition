#!/usr/bin/env python3
"""Label-free per-stream motion observables as transfer-gain predictors.

rho_bar: median belt displacement / box diagonal (units of the paper).
track_yield: fraction of candidates (conf>=0.25) with belt-track length >= 2.
mean_track: mean belt-track length.
Output merged with the eval deltas for correlation analysis.
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

CONF = 0.25

def obs(rows, gt_csv):
    gt = defaultdict(list)
    with open(gt_csv) as f:
        for row in csv.DictReader(f):
            gt[row["name"]].append([float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])])
    lab = defaultdict(list)
    for r in rows:
        lab[r["name"]].append(r)
    ratios, tlens, hits = [], [], []
    for name, cands in lab.items():
        g = gt.get(name, [])
        for c in cands:
            if c["own_score"] < CONF:
                continue
            x1, y1, x2, y2 = c["box"]
            diag = max(float(np.hypot(x2 - x1, y2 - y1)), 1e-6)
            ratios.append(min(c["belt_disp_mag1"] / diag, 5.0))
            tlens.append(float(c["track_len_belt"]))
            hit = 0
            for gbox in g:
                ix = max(0.0, min(x2, gbox[2]) - max(x1, gbox[0]))
                iy = max(0.0, min(y2, gbox[3]) - max(y1, gbox[1]))
                inter = ix * iy
                ua = (x2 - x1) * (y2 - y1) + (gbox[2] - gbox[0]) * (gbox[3] - gbox[1]) - inter
                if ua > 0 and inter / ua >= 0.5:
                    hit = 1
                    break
            hits.append(hit)
    hits = np.array(hits)
    return {
        "n_cand25": len(ratios),
        "rho_bar": float(np.median(ratios)),
        "track_yield": float(np.mean([t >= 2 for t in tlens])),
        "mean_track": float(np.mean(tlens)),
        "ap_pool_single": float(hits.mean()),
    }

def main():
    out = {}
    rows = [json.loads(l) for l in Path("/root/rivermind-data/runs/motion_features_s0.jsonl").read_text().splitlines()]
    by = defaultdict(list)
    for r in rows:
        by[r["seq"]].append(r)
    for seq, srows in sorted(by.items()):
        out[seq] = obs(srows, "/root/newdir_runs/motion_features_s0_gt.csv")
    orows = [json.loads(l) for l in Path("/root/rivermind-data/runs/motion_features_official_s0.jsonl").read_text().splitlines()]
    oby = defaultdict(list)
    for r in orows:
        oby[r["seq"]].append(r)
    for seq, srows in sorted(oby.items()):
        out[seq] = obs(srows, "/root/newdir_runs/motion_features_official_s0_gt.csv")
    srows = [json.loads(l) for l in Path("/root/steelds_runs/motion_features_a1te.jsonl").read_text().splitlines()]
    out["a1te"] = obs(srows, "/root/steelds_runs/motion_features_a1te_gt.csv")
    json.dump(out, open("/root/rivermind-data/runs/motion_observables.json", "w"), indent=1)
    for s, d in out.items():
        print(f"{s}: rho {d['rho_bar']:.3f} yield {d['track_yield']:.3f} mtrack {d['mean_track']:.2f} n {d['n_cand25']}")

if __name__ == "__main__":
    main()
