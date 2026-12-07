#!/usr/bin/env python3
"""Classic Seq-NMS (Han et al., 2016) baseline on the headline sequence.

Linkage graph over consecutive frames (camera frame, IoU >= 0.3, no motion
model), per-component maximum-sum path by dynamic programming, selected
boxes receive the path mean score, unselected boxes are suppressed.
Evaluated with the paper's canonical evaluator (ep_analysis) on data18.
CPU only; EXPANSION_PROTOCOL entry E-SN (pre-registered round 6).
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/pilot_package/scripts")
import ep_analysis as ep

RUNS = Path("/root/rivermind-data/runs")
HEAD = "data18"


def main():
    wj = json.load(open("/root/newdir_runs/fusion_v5_s0.json"))
    w = np.array(wj["h7"]["weights"])
    b = float(wj["h7"]["intercept"])
    rows = [json.loads(l) for l in open(RUNS / "motion_features_s0.jsonl")]
    gt = defaultdict(list)
    with open(RUNS / "motion_features_s0_gt.csv") as f:
        for row in csv.DictReader(f):
            gt[row["name"]].append(
                [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
            )
    frames = defaultdict(list)
    for r in rows:
        if r["seq"] == HEAD:
            frames[r["fid"]].append(r)
    fids = sorted(frames)
    nfr = len(fids)
    total_gt = sum(len(gt.get(f"data18_{fid:05d}", [])) for fid in fids)

    # --- linkage graph ---
    boxes_by = []
    scores_by = []
    for fid in fids:
        cs = sorted(frames[fid], key=lambda c: -c["own_score"])
        boxes_by.append(np.array([c["box"] for c in cs], float).reshape(-1, 4))
        scores_by.append(np.array([c["own_score"] for c in cs], float))
    links = defaultdict(list)  # (i,j) -> list of (i+1,j')
    back = defaultdict(list)
    for i in range(len(fids) - 1):
        if boxes_by[i].shape[0] == 0 or boxes_by[i + 1].shape[0] == 0:
            continue
        m = ep.iou_matrix(boxes_by[i], boxes_by[i + 1])
        for a in range(m.shape[0]):
            for c in np.where(m[a] >= 0.3)[0]:
                links[(i, a)].append((i + 1, int(c)))
                back[(i + 1, int(c))].append((i, a))
    # connected components via BFS over undirected links
    adj = defaultdict(list)
    for (i, a), outs in links.items():
        for j, c in outs:
            adj[(i, a)].append((j, c))
            adj[(j, c)].append((i, a))
    seen = set()
    comps = []
    for i in range(len(fids)):
        for a in range(boxes_by[i].shape[0]):
            if (i, a) in seen:
                continue
            stack = [(i, a)]
            comp = []
            seen.add((i, a))
            while stack:
                nd = stack.pop()
                comp.append(nd)
                for nb in adj[nd]:
                    if nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            comps.append(comp)
    # DP max-sum path per component (DAG by frame index)
    per_frame_counts = [len(s) for s in scores_by]
    offsets = np.concatenate([[0], np.cumsum(per_frame_counts)])
    all_scores = np.concatenate(scores_by) if len(scores_by) else np.array([])
    sel_mask = np.zeros(len(all_scores), dtype=bool)
    path_score = np.zeros(len(all_scores))
    for comp in comps:
        by_frame = defaultdict(list)
        for i, a in comp:
            by_frame[i].append(a)
        fidx = sorted(by_frame)
        best = {}
        for i in fidx:
            for a in by_frame[i]:
                if i == fidx[0]:
                    best[(i, a)] = (scores_by[i][a], None)
                else:
                    cands = [
                        (best[(i - 1, p)][0], (i - 1, p))
                        for p in by_frame.get(i - 1, [])
                        if (i - 1, p) in best and (i, a) in links.get((i - 1, p), [])
                    ]
                    if cands:
                        bs, bp = max(cands)
                        best[(i, a)] = (scores_by[i][a] + bs, bp)
                    else:
                        best[(i, a)] = (scores_by[i][a], None)
        end = max(((v[0], k) for k, v in best.items()), key=lambda t: t[0])[1]
        chain = []
        nd = end
        while nd is not None:
            chain.append(nd)
            nd = best[nd][1]
        chain = chain[::-1]
        cs = [scores_by[i][a] for (i, a) in chain]
        mean_sc = float(np.mean(cs))
        for i, a in chain:
            gidx = offsets[i] + a
            sel_mask[gidx] = True
            path_score[gidx] = mean_sc
    final = np.where(sel_mask, path_score, 0.0)

    # --- canonical evaluation ---
    s_s, h_s, s_n, h_n = [], [], [], []
    r1 = {"single": 0.0, "seqnms": 0.0}
    r2 = {"single": 0.0, "seqnms": 0.0}
    for fi, fid in enumerate(fids):
        cs = frames[fid]
        if not cs:
            continue
        gtarr = np.array(gt.get(f"data18_{fid:05d}", []), float).reshape(-1, 4)
        n_gt = len(gt.get(f"data18_{fid:05d}", []))
        boxes = np.array([c["box"] for c in cs], float).reshape(-1, 4)
        raw = np.array([c["own_score"] for c in cs], float)
        seqn = final[offsets[fi] : offsets[fi] + len(cs)]
        for tag, scores in (("single", raw), ("seqnms", seqn)):
            order = np.argsort(-scores, kind="stable")
            hit = np.zeros(len(cs), dtype=bool)
            if n_gt:
                hit = _match(boxes[order], gtarr, n_gt)
            if tag == "single":
                s_s.extend(scores[order].tolist())
                h_s.extend(hit.tolist())
            else:
                s_n.extend(scores[order].tolist())
                h_n.extend(hit.tolist())
            for k in (1, 2):
                v = ep.frame_recall(np.column_stack([boxes, scores]), gtarr, n_gt, k)
                r1[tag] += v if k == 1 else 0
                r2[tag] += v if k == 2 else 0
    out = {
        "n_frames": nfr,
        "n_gt": int(total_gt),
        "ap_single": ep.ap101(np.array(s_s), np.array(h_s), total_gt),
        "ap_seqnms": ep.ap101(np.array(s_n), np.array(h_n), total_gt),
        "r1_single": r1["single"] / nfr,
        "r1_seqnms": r1["seqnms"] / nfr,
        "r2_single": r2["single"] / nfr,
        "r2_seqnms": r2["seqnms"] / nfr,
        "n_components": len(comps),
        "n_selected": int(sel_mask.sum()),
        "n_total_cand": int(len(all_scores)),
        "iou_link": 0.3,
    }
    json.dump(out, open(RUNS / "round6_seqnms.json", "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)
    print("SEQNMS_DONE", flush=True)


def _match(boxes, gt, n_gt):
    hit = np.zeros(boxes.shape[0], dtype=bool)
    if boxes.shape[0] and n_gt:
        m = ep.iou_matrix(boxes, gt)
        taken = np.zeros(n_gt, dtype=bool)
        for i in range(boxes.shape[0]):
            cand = np.where(m[i] >= 0.5)[0]
            cand = cand[~taken[cand]]
            if cand.size:
                taken[cand[np.argmax(m[i, cand])]] = True
                hit[i] = True
    return hit


if __name__ == "__main__":
    main()
