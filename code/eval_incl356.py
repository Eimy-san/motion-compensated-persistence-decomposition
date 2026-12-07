#!/usr/bin/env python3
"""E-R3 check: re-evaluate the official val/test protocol with every
annotated frame whose two-lag history exists (fid >= 2) included.

Frames missing from the extraction because they emit no candidate above
the 0.001 floor enter as zero-candidate frames carrying their ground
truth; per the Rec@b rule a GT-bearing zero-candidate frame fails and a
GT-free one succeeds.  The script first REPRODUCES the archived
zero-shot/refit JSONs without the extra frame (assert, 1e-9) and only
then reports the deltas.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/pilot_package/scripts")
import fusion_official as fo  # noqa: E402
import ep_round6_analysis as ra  # noqa: E402

RUNS = Path("/root/rivermind-data/runs")
NEW = Path("/root/newdir_runs")
FLAT = Path("/root/official_flat")
CAND = [(3840, 2160), (1920, 1080), (2160, 3840), (1080, 1920)]
EPS = 1e-9
VAL = ["data19", "data20", "data21", "data22", "data23"]
TEST = ["data24", "data25", "data26", "data27", "data28", "data29"]
FEATS = fo.FEAT_NAMES


def stream_size(rows):
    for r in rows:
        x1, y1, x2, y2 = r["box"]
        ba = max((x2 - x1) * (y2 - y1), EPS)
        wh = ba / max(float(r.get("area", 0.0)) or 0.0, EPS)
        if wh:
            return min(CAND, key=lambda c: abs(c[0] * c[1] - wh))
    return (3840, 2160)


def load_gt_flat(seq, W, H):
    gt = {}
    d = FLAT / seq / "labels_tmp"
    for p in sorted(d.glob("*.txt")):
        g = []
        for line in p.read_text().splitlines():
            t = line.split()
            if len(t) != 5:
                continue
            cx, cy, bw, bh = (float(v) for v in t[1:])
            g.append(
                [
                    (cx - bw / 2) * W,
                    (cy - bh / 2) * H,
                    (cx + bw / 2) * W,
                    (cy + bh / 2) * H,
                ]
            )
        gt[p.stem] = g
    return gt


def build_frames(rows, seqs, include_missing):
    by_seq = defaultdict(list)
    for r in rows:
        if r["seq"] in seqs:
            by_seq[r["seq"]].append(r)
    fr = {}
    for seq in seqs:
        srows = by_seq[seq]
        W, H = stream_size(srows)
        gt_all = load_gt_flat(seq, W, H)
        by_name = defaultdict(list)
        for r in srows:
            base = min(max(r["own_score"], EPS), 1 - EPS)
            z = float(
                np.log(base / (1 - base)) + np.array(fo.vec(r)) @ W_CUR[0] + W_CUR[1]
            )
            r = dict(r)
            r["corr"] = 1.0 / (1.0 + np.exp(-z))
            by_name[r["name"]].append(r)
        frames = []
        for name, cands in sorted(by_name.items()):
            cands.sort(key=lambda c: (c["fid"], c["box"][1], c["box"][0]))
            frames.append(
                {
                    "name": name,
                    "gt": gt_all.get(name, []),
                    "n_gt": len(gt_all.get(name, [])),
                    "cands": cands,
                }
            )
        if include_missing:
            have = {f["name"] for f in frames}
            for name in sorted(gt_all):
                fid = int(name.split("_")[1])
                if fid < 2 or name in have:
                    continue
                g = gt_all[name]
                frames.append({"name": name, "gt": g, "n_gt": len(g), "cands": []})
            frames.sort(key=lambda f: f["name"])
        fr[seq] = frames
    return fr


def seq_metrics(frames):
    s_boxes = np.array([c["box"] for f in frames for c in f["cands"]]).reshape(-1, 4)
    s_lab = np.array([c["label"] for f in frames for c in f["cands"]], int)
    s_sc = np.array([c["own_score"] for f in frames for c in f["cands"]])
    f_sc = np.array([c["corr"] for f in frames for c in f["cands"]])
    n_gt = sum(f["n_gt"] for f in frames)
    gt_all = [g for f in frames for g in f["gt"]]
    return {
        "n_frames": len(frames),
        "n_gt": int(n_gt),
        "n_cand": int(len(s_lab)),
        "ap_single": float(fo.ap50_voc(s_sc, s_boxes, s_lab, gt_all, n_gt)),
        "ap_fused": float(fo.ap50_voc(f_sc, s_boxes, s_lab, gt_all, n_gt)),
        "recall_fp1_single": float(fo.recall_at_fp(frames, "own_score", 1)),
        "recall_fp1_fused": float(fo.recall_at_fp(frames, "corr", 1)),
        "recall_fp2_single": float(fo.recall_at_fp(frames, "own_score", 2)),
        "recall_fp2_fused": float(fo.recall_at_fp(frames, "corr", 2)),
        "recall_fp5_single": float(fo.recall_at_fp(frames, "own_score", 5)),
        "recall_fp5_fused": float(fo.recall_at_fp(frames, "corr", 5)),
    }


def ra_frames(seq_frames):
    """convert to the ep_round6_analysis frame dict shape"""
    out = {}
    for f in seq_frames:
        out[f["name"]] = (
            f["cands"],
            np.array(f["gt"], float).reshape(-1, 4),
            f["n_gt"],
        )
    return out


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def main():
    global W_CUR
    rows = [
        json.loads(l)
        for l in (RUNS / "motion_features_official_s0.jsonl").read_text().splitlines()
    ]
    out = {"repro": {}, "incl": {}, "froc": {}}
    arms = {
        "zs": json.load(open(NEW / "fusion_v5_s0.json")),
        "refit": json.load(open(NEW / "fusion_fulltrain_s0.json")),
    }
    for split, seqs in (("val", VAL), ("test", TEST)):
        for arm, wj in arms.items():
            W_CUR = (np.array(wj["h7"]["weights"]), float(wj["h7"]["intercept"]))
            fr_excl = build_frames(rows, seqs, include_missing=False)
            fr_incl = build_frames(rows, seqs, include_missing=True)
            # ---- reproduce archived numbers ----
            suffix = "_s0" if arm == "zs" else ""
            ref = json.load(
                open(
                    RUNS
                    / f"official_{'zeroshot' if arm == 'zs' else 'refit'}_{split}{suffix}.json"
                )
            )
            for seq in seqs:
                m = seq_metrics(fr_excl[seq])
                r = ref["per_seq"][seq]
                for k in (
                    "n_frames",
                    "n_gt",
                    "n_cand",
                    "ap_single",
                    "ap_fused",
                    "recall_fp1_single",
                    "recall_fp1_fused",
                    "recall_fp2_single",
                    "recall_fp2_fused",
                    "recall_fp5_single",
                    "recall_fp5_fused",
                ):
                    if not close(m[k], r[k]):
                        raise SystemExit(
                            f"REPRO MISMATCH {arm}/{split}/{seq}/{k}: {m[k]} vs {r[k]}"
                        )
            pooled_frames = [f for seq in seqs for f in fr_excl[seq]]
            m = seq_metrics(pooled_frames)
            for k in (
                "n_frames",
                "n_gt",
                "n_cand",
                "ap_single",
                "ap_fused",
                "recall_fp1_single",
                "recall_fp1_fused",
                "recall_fp2_single",
                "recall_fp2_fused",
                "recall_fp5_single",
                "recall_fp5_fused",
            ):
                if k in ref["pooled"] and not close(m[k], ref["pooled"][k]):
                    raise SystemExit(
                        f"REPRO MISMATCH {arm}/{split}/pooled/{k}: {m[k]} vs {ref['pooled'][k]}"
                    )
            out["repro"][f"{arm}:{split}"] = "ok"
            # ---- with missing frames included ----
            for seq in seqs:
                out["incl"][f"{arm}:{split}:{seq}"] = seq_metrics(fr_incl[seq])
            out["incl"][f"{arm}:{split}:pooled"] = seq_metrics(
                [f for seq in seqs for f in fr_incl[seq]]
            )
            # ---- FROC / frozen for the affected pool (test only; val unchanged) ----
            if split == "test":
                ra_fr = {}
                for seq in seqs:
                    ra_fr.update(ra_frames(fr_incl[seq]))
                w, b = W_CUR
                for armn, key in (("single", "own_score"), ("fused", "corr")):
                    taus, fpf, rec, nfr, tgt = ra.pooled_froc(ra_fr, w, b, armn)
                    keep = fpf <= 2.0
                    grid = np.linspace(0.0, 2.0, 201)
                    ri = (
                        np.interp(grid, fpf[keep], rec[keep])
                        if keep.any()
                        else np.zeros_like(grid)
                    )
                    auc = float(
                        np.sum((grid[1:] - grid[:-1]) * (ri[1:] + ri[:-1]) / 2.0) / 2.0
                    )
                    out["froc"][f"{arm}:test:{armn}"] = {
                        "n_frames": nfr,
                        "n_gt": int(tgt),
                        "lowfp_auc": auc,
                        "recall_at": {
                            f"{t}": float(np.interp(t, fpf, rec))
                            for t in (0.5, 1.0, 2.0)
                        },
                    }
                # frozen thresholds: taus recomputed from the unchanged calib pool

                def eval_frozen_safe(fr, tau, arm, w, b):
                    tp_tot = fp_tot = 0
                    nfr = 0
                    total_gt = 0
                    for name in sorted(fr):
                        cands, gt, n_gt = fr[name]
                        nfr += 1
                        total_gt += n_gt
                        if not cands:
                            continue
                        if arm == "single":
                            sel = [
                                (c["box"], c["own_score"])
                                for c in cands
                                if c["own_score"] >= tau
                            ]
                        else:
                            sc, fu = ra.ep.fused_scores(cands, w, b)
                            sel = [(c["box"], s) for c, s in zip(cands, fu) if s >= tau]
                        if not sel:
                            continue
                        boxes = np.array([s[0] for s in sel], float).reshape(-1, 4)
                        sdesc = np.argsort(
                            -np.array([s[1] for s in sel]), kind="stable"
                        )
                        hit = ra.frame_match(boxes[sdesc], gt, n_gt, 0.5)
                        tp_tot += int(hit.sum())
                        fp_tot += int((~hit).sum())
                    return {
                        "tau": tau,
                        "fp_per_frame": fp_tot / max(nfr, 1),
                        "recall": tp_tot / max(total_gt, 1),
                        "n_frames": nfr,
                        "total_gt": total_gt,
                    }

                old = json.load(open(RUNS / "round6_froc.json"))
                gt_train = ra.load_gt(RUNS / "motion_features_s0_gt.csv")
                train_rows = [
                    json.loads(l)
                    for l in (RUNS / "motion_features_s0.jsonl")
                    .read_text()
                    .splitlines()
                ]
                cal_fr = {
                    k: v
                    for k, v in ra.frames_from(train_rows, gt_train).items()
                    if k in ("data5", "data11")
                }
                cal = {**cal_fr["data5"], **cal_fr["data11"]}
                w, b = W_CUR
                frozen = {}
                for armn in ("single", "fused"):
                    taus, fpf, rec, _, _ = ra.pooled_froc(cal, w, b, armn)
                    for target in (0.5, 1.0, 2.0):
                        t = ra.tau_for_target(taus, fpf, target)
                        if t is None:
                            continue
                        frozen[f"{armn}@{target}"] = {
                            "calib": eval_frozen_safe(cal, t, armn, w, b),
                            "test": eval_frozen_safe(ra_fr, t, armn, w, b),
                        }
                out["froc"][f"frozen_incl:{arm}"] = frozen
                out["froc"]["frozen_old_test"] = {
                    k: v["test"] for k, v in old["frozen"].items()
                }
    json.dump(out, open(RUNS / "patch356_summary.json", "w"), indent=1)
    print("PATCH356_DONE")


if __name__ == "__main__":
    main()
