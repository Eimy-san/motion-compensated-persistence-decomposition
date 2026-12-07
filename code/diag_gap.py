#!/usr/bin/env python3
"""Per-stream deployment-time diagnostic ghat = prec(belt-persistent) - prec(camera-persistent).

Matches sec:boundary's definition: both groups among candidates at or above
the 0.25 working threshold; belt-persistent = belt_persist == 2,
camera-persistent = cam_persist2 == 2. Wilson 95% intervals.
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

CONF = 0.25
Z = 1.959963984540054

def wilson(t, n):
    if not n:
        return {"n": 0, "tp": 0, "p": None, "lo": None, "hi": None}
    den = 1 + Z * Z / n
    ctr = (t + Z * Z / 2) / den
    half = Z * np.sqrt((t / n) * (1 - t / n) / n + Z * Z / (4 * n * n)) / den
    return {"n": int(n), "tp": int(t), "p": t / n, "lo": ctr - half, "hi": ctr + half}

def stream_diag(rows, gt_csv_path):
    gt = defaultdict(list)
    with open(gt_csv_path) as f:
        for row in csv.DictReader(f):
            gt[row["name"]].append([float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])])
    lab_by_name = defaultdict(list)
    for r in rows:
        lab_by_name[r["name"]].append(r)
    cam2, belt2 = [], []
    n_cand = 0
    for name, cands in lab_by_name.items():
        g = gt.get(name, [])
        for c in cands:
            n_cand += 1
            if c["own_score"] < CONF:
                continue
            # label: IoU>=0.5 match to GT (recomputed for official streams where
            # the jsonl label field is the detector-side pseudo-label)
            hit = 0
            x1, y1, x2, y2 = c["box"]
            for gbox in g:
                ix = max(0.0, min(x2, gbox[2]) - max(x1, gbox[0]))
                iy = max(0.0, min(y2, gbox[3]) - max(y1, gbox[1]))
                inter = ix * iy
                ua = (x2 - x1) * (y2 - y1) + (gbox[2] - gbox[0]) * (gbox[3] - gbox[1]) - inter
                if ua > 0 and inter / ua >= 0.5:
                    hit = 1
                    break
            if c["cam_persist2"] == 2:
                cam2.append(hit)
            if c["belt_persist"] == 2:
                belt2.append(hit)
    pc = wilson(sum(cam2), len(cam2))
    pb = wilson(sum(belt2), len(belt2))
    g = None
    if pc["p"] is not None and pb["p"] is not None:
        g = pb["p"] - pc["p"]
    return {"n_cand": n_cand, "prec_cam2": pc, "prec_belt2": pb, "ghat": g}

def main():
    out = {}
    # pilot sequences
    rows = [json.loads(l) for l in Path("/root/rivermind-data/runs/motion_features_s0.jsonl").read_text().splitlines()]
    by_seq = defaultdict(list)
    for r in rows:
        by_seq[r["seq"]].append(r)
    for seq, srows in sorted(by_seq.items()):
        out[seq] = stream_diag(srows, "/root/newdir_runs/motion_features_s0_gt.csv")
    # official val/test (labels recomputed against YOLO txt via the same GT csv? 
    # official streams use motion_features_official_s0_gt.csv)
    orows = [json.loads(l) for l in Path("/root/rivermind-data/runs/motion_features_official_s0.jsonl").read_text().splitlines()]
    oby = defaultdict(list)
    for r in orows:
        oby[r["seq"]].append(r)
    for seq, srows in sorted(oby.items()):
        out[seq] = stream_diag(srows, "/root/newdir_runs/motion_features_official_s0_gt.csv")
    # steel a1te
    srows = [json.loads(l) for l in Path("/root/steelds_runs/motion_features_a1te.jsonl").read_text().splitlines()]
    out["a1te"] = stream_diag(srows, "/root/steelds_runs/motion_features_a1te_gt.csv")
    json.dump(out, open("/root/rivermind-data/runs/diag_ghat_streams.json", "w"), indent=1)
    for s, d in out.items():
        pc, pb = d["prec_cam2"], d["prec_belt2"]
        print(f"{s}: ghat {d['ghat'] if d['ghat'] is None else round(d['ghat'],3)} "
              f"cam2 {pc['p'] if pc['p'] is None else round(pc['p'],3)}(n={pc['n']}) "
              f"belt2 {pb['p'] if pb['p'] is None else round(pb['p'],3)}(n={pb['n']})")

if __name__ == "__main__":
    main()
