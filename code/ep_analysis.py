#!/usr/bin/env python3
"""E-P LOSO + E-Q calibration-size + FROC (EXPANSION_PROTOCOL.md, pre-registered).

Replicates fusion_v5x.py's evaluation exactly (ap101, frame_recall_at_fp
including empty-GT frames, H7 feature vector) on archived seed-0 candidate
features. No retraining of any detector; CPU only.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

EPS = 1e-12
IOU_MATCH = 0.5
CONF = 0.25
CALIB = {"data5", "data11"}
HEAD = "data18"
OUT = Path("/root/rivermind-data/runs")


def feats(r):
    x1, y1, x2, y2 = r["box"]
    diag = max(float(np.hypot(x2 - x1, y2 - y1)), EPS)
    dr = min(r["belt_disp_mag1"] / diag, 1.0)
    return [
        float(r["cam_persist2"]),
        min(r["belt_disp_mag1"] / diag, 5.0),
        float(r["flow_consistency"]),
        float(r["persist"]) * (1.0 - dr),
        float(r["track_len_belt"]),
        float(r["track_len_cam"]),
        float(r["track_score_mean"]),
        float(r["track_disp_cons"]),
    ]


def iou_matrix(a, b):
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]))
    iw = np.clip(
        np.minimum(a[:, 2:3], b[None, :, 2]) - np.maximum(a[:, 0:1], b[None, :, 0]),
        0,
        None,
    )
    ih = np.clip(
        np.minimum(a[:, 3:4], b[None, :, 3]) - np.maximum(a[:, 1:2], b[None, :, 1]),
        0,
        None,
    )
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None] - inter + EPS)


def ap101(scores, matched, n_gt):
    if n_gt == 0 or scores.size == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    matched = matched[order]
    tp = np.cumsum(matched).astype(float)
    fp = np.cumsum(~matched).astype(float)
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, EPS)
    return float(
        np.mean(
            [
                precision[recall >= t].max() if (recall >= t).any() else 0.0
                for t in np.arange(101) / 100.0
            ]
        )
    )


def frame_recall(pred, gt, n_gt, max_fp, conf=CONF):
    """fusion_v5x.frame_recall_at_fp for ONE frame; returns the per-frame value."""
    keep = pred[pred[:, 4] >= conf]
    keep = keep[np.argsort(-keep[:, 4], kind="stable")] if keep.shape[0] else keep
    fp = tp = 0
    if keep.shape[0] and n_gt:
        m = iou_matrix(keep[:, :4], gt)
        taken = np.zeros(n_gt, dtype=bool)
        for i in range(keep.shape[0]):
            cand = np.where(m[i] >= IOU_MATCH)[0]
            cand = cand[~taken[cand]]
            if cand.size:
                taken[cand[np.argmax(m[i, cand])]] = True
                tp += 1
            else:
                fp += 1
                if fp > max_fp:
                    break
    elif keep.shape[0]:
        fp = keep.shape[0]
    if n_gt == 0:
        return 1.0 if fp <= max_fp else 0.0
    return 1.0 if (fp <= max_fp and tp > 0) else 0.0


def wilson(t, n):
    z = 1.959963984540054
    if not n:
        return {"n": 0, "tp": 0, "p": float("nan"), "lo": None, "hi": None}
    den = 1 + z * z / n
    ctr = (t + z * z / 2) / den
    half = z * np.sqrt((t / n) * (1 - t / n) / n + z * z / (4 * n * n)) / den
    return {"n": n, "tp": int(t), "p": t / n, "lo": ctr - half, "hi": ctr + half}


def fused_scores(cands, w, b):
    """Anchored form exactly as fusion_v5x: sigma(logit(clip(s)) + w^T x + b)."""
    sc = np.array([c["own_score"] for c in cands])
    base = np.clip(sc, 1e-6, 1 - 1e-6)
    base_logit = np.log(base / (1 - base))
    X = np.array([feats(c) for c in cands])
    return sc, 1.0 / (1.0 + np.exp(-(base_logit + X @ w + b)))


def eval_seq(fr, w, b):
    """fr: {name: (cands, gt, n_gt)} -> single/fused metrics (fusion_v5x protocol)."""
    scores_s, matched_s, scores_f, matched_f = [], [], [], []
    n_gt_tot = 0
    nfr = 0
    sum_r = {("s", 1): 0.0, ("f", 1): 0.0, ("s", 2): 0.0, ("f", 2): 0.0}
    diag_hi = []
    for name in sorted(fr):
        cands, gt, n_gt = fr[name]
        n_gt_tot += n_gt
        nfr += 1
        if not cands:
            continue
        sc, fu = fused_scores(cands, w, b)
        boxes = np.array([c["box"] for c in cands])
        for arm, scores, s_list, m_list in (
            ("s", sc, scores_s, matched_s),
            ("f", fu, scores_f, matched_f),
        ):
            order = np.argsort(-scores, kind="stable")
            hit = np.zeros(len(cands), dtype=bool)
            if n_gt:
                m = iou_matrix(boxes[order], gt)
                taken = np.zeros(n_gt, dtype=bool)
                for i in range(len(cands)):
                    cand = np.where(m[i] >= IOU_MATCH)[0]
                    cand = cand[~taken[cand]]
                    if cand.size:
                        taken[cand[np.argmax(m[i, cand])]] = True
                        hit[order[i]] = True
            s_list.extend(scores[order].tolist())
            m_list.extend(hit[order].tolist())
        for bgt in (1, 2):
            sum_r[("s", bgt)] += frame_recall(
                np.column_stack([boxes, sc]), gt, n_gt, bgt
            )
            sum_r[("f", bgt)] += frame_recall(
                np.column_stack([boxes, fu]), gt, n_gt, bgt
            )
        for c in cands:
            if c["own_score"] >= CONF:
                diag_hi.append(c)
    out = {
        "n_frames": nfr,
        "n_gt": n_gt_tot,
        "n_cand": sum(len(fr[n][0]) for n in fr),
        "ap_single": ap101(np.array(scores_s), np.array(matched_s), n_gt_tot),
        "ap_fused": ap101(np.array(scores_f), np.array(matched_f), n_gt_tot),
        "recall_fp1_single": sum_r[("s", 1)] / max(nfr, 1),
        "recall_fp1_fused": sum_r[("f", 1)] / max(nfr, 1),
        "recall_fp2_single": sum_r[("s", 2)] / max(nfr, 1),
        "recall_fp2_fused": sum_r[("f", 2)] / max(nfr, 1),
    }
    out["prec_p2"] = wilson(
        sum(c["label"] for c in diag_hi if c["cam_persist2"] == 2),
        sum(1 for c in diag_hi if c["cam_persist2"] == 2),
    )
    out["prec_np"] = wilson(
        sum(c["label"] for c in diag_hi if c["cam_persist2"] < 2),
        sum(1 for c in diag_hi if c["cam_persist2"] < 2),
    )
    p2 = out["prec_p2"]["p"] if out["prec_p2"]["n"] else float("nan")
    np_ = out["prec_np"]["p"] if out["prec_np"]["n"] else float("nan")
    out["gap"] = np_ - p2
    out["ratio"] = (p2 / np_) if (np_ and np_ == np_) else float("nan")
    return out


def fit(rows):
    X = np.array([feats(r) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=0).fit(X, y)
    return clf.coef_.ravel(), float(clf.intercept_[0])


def froc_curve(fr, w, b, arm):
    """Vectorised exact FROC: (FP/frame, recall) at every distinct threshold."""
    per_frame = []  # (s_asc, cumfp, cumtp)
    nfr = 0
    total_gt = 0
    for name in sorted(fr):
        cands, gt, n_gt = fr[name]
        nfr += 1
        total_gt += n_gt
        if not cands:
            per_frame.append((np.array([]), np.array([0]), np.array([0])))
            continue
        sc, fu = fused_scores(cands, w, b)
        scores = sc if arm == "single" else fu
        boxes = np.array([c["box"] for c in cands])
        order = np.argsort(-scores, kind="stable")
        hit = np.zeros(len(cands), dtype=bool)
        if n_gt:
            m = iou_matrix(boxes[order], gt)
            taken = np.zeros(n_gt, dtype=bool)
            for i in range(len(cands)):
                cand = np.where(m[i] >= IOU_MATCH)[0]
                cand = cand[~taken[cand]]
                if cand.size:
                    taken[cand[np.argmax(m[i, cand])]] = True
                    hit[order[i]] = True
        s_asc = np.sort(scores)
        cumfp = np.concatenate([[0], np.cumsum(~hit[order])])
        cumtp = np.concatenate([[0], np.cumsum(hit[order])])
        per_frame.append((s_asc, cumfp, cumtp))
    all_scores = np.concatenate([p[0] for p in per_frame if p[0].size])
    thresholds = np.unique(all_scores)[::-1]
    fp_tot = np.zeros(len(thresholds))
    tp_tot = np.zeros(len(thresholds))
    for s_asc, cumfp, cumtp in per_frame:
        if s_asc.size == 0:
            continue
        cnt = s_asc.size - np.searchsorted(s_asc, thresholds, side="left")
        idx = np.maximum(cnt - 1, 0)
        fp_tot += np.where(cnt > 0, cumfp[idx], 0)
        tp_tot += np.where(cnt > 0, cumtp[idx], 0)
    fpf = fp_tot / max(nfr, 1)
    rec = tp_tot / max(total_gt, 1)
    keep = fpf <= 2.0
    grid = np.linspace(0.0, 2.0, 201)
    rec_i = np.interp(grid, fpf[keep], rec[keep]) if keep.any() else np.zeros_like(grid)
    auc = float(np.sum((grid[1:] - grid[:-1]) * (rec_i[1:] + rec_i[:-1]) / 2.0) / 2.0)
    r_at = {f"{b_}": float(np.interp(b_, fpf, rec)) for b_ in (0.5, 1.0, 2.0)}
    step = max(1, len(fpf) // 600)
    return {
        "n_points": int(len(fpf)),
        "lowfp_auc": auc,
        "recall_at": r_at,
        "fpf": [round(float(x), 4) for x in fpf[::step]],
        "rec": [round(float(x), 4) for x in rec[::step]],
    }


def main():
    rows = [
        json.loads(l)
        for l in Path("/root/rivermind-data/runs/motion_features_s0.jsonl")
        .read_text()
        .splitlines()
    ]
    gt = defaultdict(list)
    with open("/root/newdir_runs/motion_features_s0_gt.csv") as f:
        for row in csv.DictReader(f):
            gt[row["name"]].append(
                [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
            )
    names = {r["name"] for r in rows}
    missing = names - set(gt)
    assert not missing, f"{len(missing)} frames lack GT csv entries"

    by_seq = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_seq[r["seq"]][r["name"]].append(r)
    frames = {}
    for seq in by_seq:
        frames[seq] = {
            name: (
                cands,
                np.array(gt.get(name, []), dtype=float).reshape(-1, 4),
                len(gt.get(name, [])),
            )
            for name, cands in by_seq[seq].items()
        }
    pool = sorted(s for s in frames if s not in CALIB and s != HEAD)
    assert len(pool) == 15, pool

    w_full, b_full = fit([r for s in pool for cs in by_seq[s].values() for r in cs])
    ref = json.load(open("/root/newdir_runs/fusion_v5_s0.json"))
    dw = float(np.abs(np.array(w_full) - np.array(ref["h7"]["weights"])).max())
    db = abs(b_full - float(ref["h7"]["intercept"]))
    assert dw < 1e-6 and db < 1e-6, f"sanity fail dw={dw} db={db}"
    h = eval_seq(frames[HEAD], w_full, b_full)
    assert abs(h["ap_fused"] - ref["ap"]["headline"]["fused"]) < 1e-3, h["ap_fused"]
    assert abs(h["ap_single"] - ref["ap"]["headline"]["single"]) < 1e-3, h["ap_single"]
    assert abs(h["recall_fp2_fused"] - ref["recall_fp2_headline"]["fused"]) < 1e-3
    print(
        f"sanity ok dw={dw:.2e} db={db:.2e} "
        f"ap {h['ap_single']:.4f}->{h['ap_fused']:.4f} "
        f"R@2 {h['recall_fp2_single']:.4f}->{h['recall_fp2_fused']:.4f}",
        flush=True,
    )

    loso = {}
    for s in pool:
        sub = [r for t in pool if t != s for cs in by_seq[t].values() for r in cs]
        w, b = fit(sub)
        loso[s] = eval_seq(frames[s], w, b)
        loso[s]["fit_rows"] = len(sub)
        print(
            f"LOSO {s}: dAP {loso[s]['ap_fused'] - loso[s]['ap_single']:+.4f} "
            f"R@1 {loso[s]['recall_fp1_single']:.3f}->{loso[s]['recall_fp1_fused']:.3f} "
            f"gap {loso[s]['gap']:+.3f}",
            flush=True,
        )
    base = {}
    for s in (HEAD, "data5", "data11"):
        base[s] = eval_seq(frames[s], w_full, b_full)
        print(
            f"BASE {s}: dAP {base[s]['ap_fused'] - base[s]['ap_single']:+.4f} "
            f"R@1 {base[s]['recall_fp1_single']:.3f}->{base[s]['recall_fp1_fused']:.3f} "
            f"gap {base[s]['gap']:+.3f}",
            flush=True,
        )
    json.dump(
        {
            "protocol": "E-P",
            "sanity": {"dw": dw, "db": db},
            "fit_pool": pool,
            "loso": loso,
            "full_pool_eval": base,
        },
        open(OUT / "ep_loso_s0.json", "w"),
        indent=1,
    )
    print("EP_SAVED", flush=True)

    froc = {
        arm: froc_curve(frames[HEAD], w_full, b_full, arm)
        for arm in ("single", "fused")
    }
    for arm in ("single", "fused"):
        print(
            f"FROC {arm}: lowFP-AUC {froc[arm]['lowfp_auc']:.4f} "
            f"R@1 {froc[arm]['recall_at']['1.0']:.4f}",
            flush=True,
        )
    # budget-response curve under the paper-native per-frame rule (b = 1..10)
    budgets = list(range(1, 11))
    budget_curve = {}
    for arm, key in (("single", "s"), ("fused", "f")):
        vals = []
        for bgt in budgets:
            acc = 0.0
            for name in sorted(frames[HEAD]):
                cands, gt, n_gt = frames[HEAD][name]
                if not cands:
                    continue
                if key == "s":
                    sc = np.array([c["own_score"] for c in cands])
                else:
                    _, fu = fused_scores(cands, w_full, b_full)
                    sc = fu
                boxes = np.array([c["box"] for c in cands])
                acc += frame_recall(np.column_stack([boxes, sc]), gt, n_gt, bgt)
            vals.append(acc / max(len(frames[HEAD]), 1))
        budget_curve[arm] = {"budgets": budgets, "recall": [round(v, 4) for v in vals]}
        print(f"BUDGET {arm}: " + " ".join(f"{v:.3f}" for v in vals), flush=True)

    json.dump(
        {
            "protocol": "FROC",
            "seq": HEAD,
            "n_frames": len(frames[HEAD]),
            "froc": froc,
            "budget_curve": budget_curve,
        },
        open(OUT / "froc_headline_s0.json", "w"),
        indent=1,
    )
    print("FROC_SAVED", flush=True)

    # --- SteelDS a1te diagnostic point (archived s2 protocol weights) ---
    try:
        srows = [
            json.loads(l)
            for l in Path("/root/steelds_runs/motion_features_a1te.jsonl")
            .read_text()
            .splitlines()
        ]
        sgt = defaultdict(list)
        with open("/root/steelds_runs/motion_features_a1te_gt.csv") as f:
            for row in csv.DictReader(f):
                sgt[row["name"]].append(
                    [
                        float(row["x1"]),
                        float(row["y1"]),
                        float(row["x2"]),
                        float(row["y2"]),
                    ]
                )
        sby = defaultdict(lambda: defaultdict(list))
        for r in srows:
            sby["a1te"][r["name"]].append(r)
        sfr = {
            name: (
                cands,
                np.array(sgt.get(name, []), dtype=float).reshape(-1, 4),
                len(sgt.get(name, [])),
            )
            for name, cands in sby["a1te"].items()
        }
        wj = json.load(open("/root/steelds_runs/s2_fusion.json"))
        w2 = np.array(wj["s2"]["weights"])
        b2 = float(wj["s2"]["intercept"])
        st = eval_seq(sfr, w2, b2)
        json.dump(
            {"protocol": "STEELDS-DIAG", "stream": "a1te", "metrics": st},
            open(OUT / "steelds_diag_a1te.json", "w"),
            indent=1,
        )
        print(
            f"STEEL a1te: dAP {st['ap_fused'] - st['ap_single']:+.4f} "
            f"R@1 {st['recall_fp1_single']:.3f}->{st['recall_fp1_fused']:.3f} "
            f"gap {st['gap']:+.3f}",
            flush=True,
        )
    except FileNotFoundError as e:
        print("STEEL skip:", e, flush=True)

    eq = {}
    for k in (1, 2, 4, 8, 15):
        eq[k] = []
        reps = range(15) if k == 1 else range(4)
        for rep in reps:
            if k == 1:
                sub_seqs = [pool[rep]]
            else:
                rng = np.random.default_rng(100 + rep)
                sub_seqs = sorted(rng.choice(pool, size=k, replace=False).tolist())
            sub = [r for s in sub_seqs for cs in by_seq[s].values() for r in cs]
            w, b = fit(sub)
            m = eval_seq(frames[HEAD], w, b)
            eq[k].append(
                {
                    "subsets": sub_seqs,
                    "n_rows": len(sub),
                    "ap_single": m["ap_single"],
                    "ap_fused": m["ap_fused"],
                    "r1_single": m["recall_fp1_single"],
                    "r1_fused": m["recall_fp1_fused"],
                }
            )
            print(
                f"EQ k={k} rep={rep}: dAP {m['ap_fused'] - m['ap_single']:+.4f} "
                f"dR1 {m['recall_fp1_fused'] - m['recall_fp1_single']:+.3f}",
                flush=True,
            )
    json.dump(
        {
            "protocol": "E-Q",
            "headline": HEAD,
            "results": {str(k): v for k, v in eq.items()},
        },
        open(OUT / "eq_calsize_s0.json", "w"),
        indent=1,
    )
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
