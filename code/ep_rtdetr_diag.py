#!/usr/bin/env python3
"""E-V diagnostic readout for the RT-DETR cross-architecture check.

Recomputes the canonical stream diagnostic (diag_gap.stream_diag: Wilson
precision of camera-persistent vs belt-persistent candidates above conf
0.25) on the RT-DETR feature extraction of data18, using the same
definitions and thresholds as the main text.
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

CONF = 0.25
ROWS = Path("/root/rivermind-data/runs/motion_features_rtdetr_s0.jsonl")
GT = Path("/root/rivermind-data/runs/motion_features_rtdetr_s0_gt.csv")


def wilson(k, n, z=1.96):
    if n == 0:
        return {"k": 0, "n": 0, "p": None, "lo": None, "hi": None}
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"k": k, "n": n, "p": p, "lo": c - hw, "hi": c + hw}


gt = defaultdict(list)
for row in csv.DictReader(open(GT)):
    gt[row["name"]].append([float(row[k]) for k in ("x1", "y1", "x2", "y2")])

cam2, belt2 = [], []
n_cand = 0
by_name = defaultdict(list)
for line in ROWS.read_text().splitlines():
    r = json.loads(line)
    if r["seq"] == "data18":
        by_name[r["name"]].append(r)
for name, cands in by_name.items():
    g = gt.get(name, [])
    for c in cands:
        n_cand += 1
        if c["own_score"] < CONF:
            continue
        hit = 0
        x1, y1, x2, y2 = c["box"]
        for gbox in g:
            ix = max(0.0, min(x2, gbox[2]) - max(x1, gbox[0]))
            iy = max(0.0, min(y2, gbox[3]) - max(y1, gbox[1]))
            inter = ix * iy
            ua = (
                (x2 - x1) * (y2 - y1)
                + (gbox[2] - gbox[0]) * (gbox[3] - gbox[1])
                - inter
            )
            if ua > 0 and inter / ua >= 0.5:
                hit = 1
                break
        if c["cam_persist2"] == 2:
            cam2.append(hit)
        if c["belt_persist"] == 2:
            belt2.append(hit)

out = {
    "protocol": {
        "stream": "data18",
        "detector": "rtdetr-l (train_s0)",
        "conf": CONF,
        "definitions": "diag_gap.stream_diag (Wilson 95%)",
    },
    "n_candidates": n_cand,
    "prec_cam2": wilson(sum(cam2), len(cam2)),
    "prec_belt2": wilson(sum(belt2), len(belt2)),
}
pc, pb = out["prec_cam2"], out["prec_belt2"]
out["ghat"] = (
    (pb["p"] - pc["p"]) if (pc["p"] is not None and pb["p"] is not None) else None
)
print(json.dumps(out, indent=1))
Path("/root/rivermind-data/runs/rtdetr_diag_data18.json").write_text(
    json.dumps(out, indent=1)
)
