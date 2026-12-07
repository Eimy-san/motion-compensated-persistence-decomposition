#!/usr/bin/env python3
"""Select failure-case frames in data26 (largest AP cost stream).

Rebuilds data26 GT from the archive test JSONs (polygon -> box), then
scans the archived official candidate rows for threshold flips at conf
0.25: demoted true positives (single kept >= 0.25, fused dropped below)
and promoted true positives. Prints per-frame case counts and the top
candidate frames for the qualitative failure figure.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

EPS = 1e-6
gt = {}
src = Path("/root/json_test/BeltCrack9kd/json/test/data26")
for jf in src.glob("*.json"):
    try:
        j = json.load(open(jf))
    except Exception:
        continue
    boxes = []
    for sh in j.get("shapes", []):
        pts = [p for p in sh.get("points", []) if len(p) == 2]
        if len(pts) < 3:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        boxes.append([min(xs), min(ys), max(xs), max(ys)])
    m = re.search(r"(\d+)$", jf.stem)
    if m:
        gt[int(m.group(1))] = boxes
print("gt frames", len(gt), "boxes", sum(len(v) for v in gt.values()))

W = json.load(open("/root/newdir_runs/fusion_v5_s0.json"))["h7"]
w = np.array(W["weights"], float)
b = float(W["intercept"])


def iou(a, g):
    ix = max(0.0, min(a[2], g[2]) - max(a[0], g[0]))
    iy = max(0.0, min(a[3], g[3]) - max(a[1], g[1]))
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix * iy
    return ix * iy / ua if ua > 0 else 0.0


by = defaultdict(list)
for l in open("/root/rivermind-data/runs/motion_features_official_s0.jsonl"):
    r = json.loads(l)
    if r["seq"] == "data26":
        by[r["fid"]].append(r)

cases = []
for fid, cands in by.items():
    g = gt.get(fid, [])
    cands.sort(key=lambda c: (c["fid"], c["box"][1], c["box"][0]))
    for c in cands:
        d = np.hypot(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1])
        X = np.array(
            [
                c["cam_persist2"],
                min(c["belt_disp_mag1"], 5.0 * d) / max(d, EPS),
                c["flow_consistency"],
                c["persist"] * (1 - min(c["belt_disp_mag1"] / max(d, EPS), 1.0)),
                c["track_len_belt"],
                c["track_len_cam"],
                c["track_score_mean"],
                c["track_disp_cons"],
            ],
            float,
        )
        p = float(np.clip(c["own_score"], EPS, 1 - EPS))
        fused = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + float(X @ w) + b)))
        single = p >= 0.25
        fs = fused >= 0.25
        hit = max((iou(c["box"], gbox) for gbox in g), default=0.0)
        if single and not fs and hit >= 0.5:
            cases.append((fid, p, fused, hit))
        if fs and not single and hit >= 0.5:
            cases.append((fid, p, fused, -hit))
print("total flipped-TP cases", len(cases))
print("per-frame", Counter(abs(c[0]) for c in cases).most_common(8))
for c in cases[:12]:
    print(c)
