#!/usr/bin/env python3
"""Round-6 scientific-audit computations (GPT_Review_3 P0/P1). CPU only.

Sections (each writes /root/rivermind-data/runs/round6_<name>.json):
  froc        global-threshold FROC curves + frozen-threshold deployment protocol
  boot        circular moving-block bootstrap (frame level) + sequence/track resampling
  attribution feature-subset / anchored-vs-plain attribution arms on the headline
  probe       temporal probe->gain diagnostic validation (front 30% vs rest 70%)
  scatter     exact Spearman recomputation for fig:scatter (raw values)
  table2      diagnostic table regeneration + duplicate-FP audit
  seedpools   per-seed fitting-pool candidate counts
  ap5095      AP@[.5:.95] single/fused for the six seeds on the headline
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, "/root/pilot_package/scripts")
import ep_analysis as ep

RUNS = Path("/root/rivermind-data/runs")
NEW = Path("/root/newdir_runs")
CALIB = ("data5", "data11")
HEAD = "data18"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_gt(path):
    gt = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            gt[row["name"]].append(
                [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
            )
    return gt


def frames_from(rows, gt):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["seq"]][r["name"]].append(r)
    fr = {}
    for seq in by:
        fr[seq] = {
            name: (
                cands,
                np.array(gt.get(name, []), float).reshape(-1, 4),
                len(gt.get(name, [])),
            )
            for name, cands in by[seq].items()
        }
    return fr


def frame_match(boxes, gt, n_gt, iou_thresh):
    """Greedy one-to-one matching in given order; returns hit flags."""
    n = boxes.shape[0]
    hit = np.zeros(n, dtype=bool)
    if n and n_gt:
        m = ep.iou_matrix(boxes, gt)
        taken = np.zeros(n_gt, dtype=bool)
        for i in range(n):
            cand = np.where(m[i] >= iou_thresh)[0]
            cand = cand[~taken[cand]]
            if cand.size:
                taken[cand[np.argmax(m[i, cand])]] = True
                hit[i] = True
    return hit


def arm_scores(cands, w, b, arm):
    sc, fu = ep.fused_scores(cands, w, b)
    return sc if arm == "single" else fu


def frame_cum(fp_boxes, fp_scores, gt, n_gt, arm, w, b):
    """Per-frame score-sorted cumulative TP/FP arrays for global-threshold sweeps."""
    if not fp_scores:
        return np.array([]), np.array([0]), np.array([0])
    order = np.argsort(-np.asarray(fp_scores), kind="stable")
    boxes = np.asarray(fp_boxes, float).reshape(len(fp_scores), 4)
    hit = frame_match(boxes[order], gt, n_gt, 0.5)
    cumfp = np.concatenate([[0], np.cumsum(~hit)])
    cumtp = np.concatenate([[0], np.cumsum(hit)])
    return np.sort(np.asarray(fp_scores))[::-1], cumfp, cumtp


def pooled_froc(fr, w, b, arm):
    """(tau grid desc, fpf grid, recall grid) for a pooled frame dict."""
    per_frame = []
    nfr = 0
    total_gt = 0
    for name in sorted(fr):
        cands, gt, n_gt = fr[name]
        nfr += 1
        total_gt += n_gt
        if not cands:
            per_frame.append((np.array([]), np.array([0]), np.array([0])))
            continue
        scores = [c["own_score"] for c in cands]
        boxes = [c["box"] for c in cands]
        if arm != "single":
            scores = list(arm_scores(cands, w, b, arm))
        s_desc, cumfp, cumtp = frame_cum(boxes, scores, gt, n_gt, arm, w, b)
        per_frame.append((s_desc, cumfp, cumtp))
    allsc = np.concatenate([p[0] for p in per_frame if p[0].size])
    taus = np.unique(allsc)[::-1] if allsc.size else np.array([1.0])
    fp_tot = np.zeros(len(taus))
    tp_tot = np.zeros(len(taus))
    for s_desc, cumfp, cumtp in per_frame:
        if s_desc.size == 0:
            continue
        cnt = s_desc.size - np.searchsorted(s_desc[::-1], taus, side="left")
        idx = np.clip(cnt, 0, s_desc.size)
        fp_tot += cumfp[idx]
        tp_tot += cumtp[idx]
    fpf = fp_tot / max(nfr, 1)
    rec = tp_tot / max(total_gt, 1)
    return taus, fpf, rec, nfr, total_gt


def tau_for_target(taus, fpf, target):
    ok = np.where(fpf <= target)[0]
    return float(taus[ok[-1]]) if ok.size else None


def eval_frozen(fr, tau, arm, w, b):
    tp_tot = fp_tot = 0
    nfr = 0
    total_gt = 0
    for name in sorted(fr):
        cands, gt, n_gt = fr[name]
        nfr += 1
        total_gt += n_gt
        keep = [c for c in cands if c["own_score"] >= 0.25 and False]
        if arm == "single":
            sel = [(c["box"], c["own_score"]) for c in cands if c["own_score"] >= tau]
        else:
            sc, fu = ep.fused_scores(cands, w, b)
            sel = [(c["box"], s) for c, s in zip(cands, fu) if s >= tau]
        if not sel:
            continue
        boxes = np.array([s[0] for s in sel], float).reshape(-1, 4)
        sdesc = np.argsort(-np.array([s[1] for s in sel]), kind="stable")
        hit = frame_match(boxes[sdesc], gt, n_gt, 0.5)
        tp_tot += int(hit.sum())
        fp_tot += int((~hit).sum())
    return {
        "tau": tau,
        "fp_per_frame": fp_tot / max(nfr, 1),
        "recall": tp_tot / max(total_gt, 1),
        "n_frames": nfr,
        "n_gt": total_gt,
    }


def sec_froc(fr_all, w, b, pools):
    out = {}
    curves = {}
    for tag, fr in pools.items():
        for arm in ("single", "fused"):
            taus, fpf, rec, nfr, tgt = pooled_froc(fr, w, b, arm)
            curves[(tag, arm)] = (taus, fpf, rec)
            keep = fpf <= 2.0
            grid = np.linspace(0.0, 2.0, 201)
            ri = (
                np.interp(grid, fpf[keep], rec[keep])
                if keep.any()
                else np.zeros_like(grid)
            )
            auc = float(np.sum((grid[1:] - grid[:-1]) * (ri[1:] + ri[:-1]) / 2.0) / 2.0)
            out[f"{tag}:{arm}"] = {
                "n_frames": nfr,
                "n_gt": int(tgt),
                "lowfp_auc": auc,
                "recall_at": {
                    f"{t}": float(np.interp(t, fpf, rec)) for t in (0.5, 1.0, 2.0)
                },
            }
    cal = {**fr_all["data5"], **fr_all["data11"]}
    frozen = {}
    for arm in ("single", "fused"):
        taus, fpf, rec, _, _ = pooled_froc(cal, w, b, arm)
        for target in (0.5, 1.0, 2.0):
            t = tau_for_target(taus, fpf, target)
            if t is None:
                continue
            res = {"calib": eval_frozen(cal, t, arm, w, b)}
            for tag in ("data18", "val", "test"):
                if tag in fr_all:
                    res[tag] = eval_frozen(fr_all[tag], t, arm, w, b)
            frozen[f"{arm}@{target}"] = res
    json.dump(
        {"froc": out, "frozen": frozen}, open(RUNS / "round6_froc.json", "w"), indent=1
    )
    print("FROC_DONE", flush=True)


def frame_deltas(fr, w, b):
    """Per-frame recall indicators (single/fused at k=1,2) in frame order."""
    out = []
    for name in sorted(fr):
        cands, gt, n_gt = fr[name]
        if not cands:
            v = 1 if n_gt == 0 else 0
            out.append((v, v, v, v))
            continue
        sc, fu = ep.fused_scores(cands, w, b)
        boxes = np.array([c["box"] for c in cands])
        row = []
        for scores in (sc, fu):
            for k in (1, 2):
                row.append(
                    int(ep.frame_recall(np.column_stack([boxes, scores]), gt, n_gt, k))
                )
        out.append(tuple(row))
    return np.array(out, dtype=float)


def mbb_mean(x, L, B=2000, seed=0):
    """Circular moving-block bootstrap of the mean; returns (lo, hi, mean)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, n, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % n
    means = x[idx.reshape(B, -1)[:, :n]].mean(axis=1)
    return (
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
        float(x.mean()),
    )


def ap_cluster_boot(fr, w, b, L, B=1000, seed=1):
    """Cluster (frame-block) bootstrap of pooled AP50 single/fused delta."""
    rng = np.random.default_rng(seed)
    packs = []
    for name in sorted(fr):
        cands, gt, n_gt = fr[name]
        if not cands:
            packs.append(None)
            continue
        sc, fu = ep.fused_scores(cands, w, b)
        boxes = np.array([c["box"] for c in cands])
        so = np.argsort(-sc, kind="stable")
        fo = np.argsort(-fu, kind="stable")
        hs = frame_match(boxes[so], gt, n_gt, 0.5)
        hf = frame_match(boxes[fo], gt, n_gt, 0.5)
        packs.append((sc[so], hs, fu[fo], hf, n_gt))
    n = len(packs)
    nb = int(np.ceil(n / L))
    deltas = []
    for _ in range(B):
        starts = rng.integers(0, n, size=nb)
        idx = ((starts[:, None] + np.arange(L)[None, :]) % n).reshape(-1)[:n]
        s_s, h_s, s_f, h_f = [], [], [], []
        g = 0
        for i in idx:
            p = packs[i]
            if p is None:
                continue
            s_s.append(p[0])
            h_s.append(p[1])
            s_f.append(p[2])
            h_f.append(p[3])
            g += p[4]
        if not s_s or g == 0:
            continue
        a_s = ep.ap101(np.concatenate(s_s), np.concatenate(h_s), g)
        a_f = ep.ap101(np.concatenate(s_f), np.concatenate(h_f), g)
        deltas.append(a_f - a_s)
    d = np.array(deltas)
    return (
        float(np.quantile(d, 0.025)),
        float(np.quantile(d, 0.975)),
        float(d.mean()),
        len(d),
    )


def sec_boot(train_fr, w, b):
    fr = train_fr[HEAD]
    d = frame_deltas(fr, w, b)
    out = {"n_frames": int(len(d))}
    for k, col in (("fp1", 1), ("fp2", 3)):
        # frame_deltas columns are [s@1, s@2, f@1, f@2]:
        # dR@1 = f@1 - s@1 (col2-col0); dR@2 = f@2 - s@2 (col3-col1).
        delta = d[:, 2] - d[:, 0] if col == 1 else d[:, 3] - d[:, 1]
        for L in (5, 10, 20, 41, 60):
            lo, hi, mean = mbb_mean(delta, L)
            out[f"dR@{k}_L{L}"] = {"lo": lo, "hi": hi, "mean": mean}
    for L in (10, 20, 41, 60):
        lo, hi, mean, nused = ap_cluster_boot(fr, w, b, L)
        out[f"dAP_L{L}"] = {"lo": lo, "hi": hi, "mean": mean, "reps": nused}
    rows = []
    for name in sorted(fr):
        cands, _, _ = fr[name]
        for c in cands:
            if c["own_score"] >= 0.25:
                rows.append((c["label"], c["cam_persist2"] == 2))
    lab = np.array([r[0] for r in rows], float)
    per2 = np.array([r[1] for r in rows], bool)
    rng = np.random.default_rng(7)
    n = len(lab)
    gaps = []
    for _ in range(2000):
        starts = rng.integers(0, n, size=int(np.ceil(n / 60)))
        idx = ((starts[:, None] + np.arange(60)[None, :]) % n).reshape(-1)[:n]
        a = lab[idx][per2[idx]]
        c = lab[idx][~per2[idx]]
        if a.size and c.size:
            gaps.append(c.mean() - a.mean())
    g = np.array(gaps)
    out["polarity_gap_L60"] = {
        "point": float(
            (lab[~per2].mean() if (~per2).any() else np.nan)
            - (lab[per2].mean() if per2.any() else np.nan)
        ),
        "lo": float(np.quantile(g, 0.025)),
        "hi": float(np.quantile(g, 0.975)),
    }
    out["prec_p2_n"] = int(per2.sum())
    out["prec_np_n"] = int((~per2).sum())
    json.dump(out, open(RUNS / "round6_boot.json", "w"), indent=1)
    print("BOOT_DONE", flush=True)


def fitX(rows, idx):
    X = np.array([ep.feats(r) for r in rows])[:, idx]
    y = np.array([int(r["label"]) for r in rows])
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=0).fit(X, y)
    return clf.coef_.ravel(), float(clf.intercept_[0])


def ece15(scores, labels, lo=0.25):
    s = np.asarray(scores, float)
    y = np.asarray(labels, float)
    edges = np.linspace(lo, 1.0, 16)
    ece = 0.0
    n = len(s)
    for i in range(15):
        if i == 0:
            m = (s >= edges[0]) & (s <= edges[1])
        else:
            m = (s > edges[i]) & (s <= edges[i + 1])
        if m.sum():
            ece += m.sum() / n * abs(y[m].mean() - s[m].mean())
    brier = float(np.mean((s - y) ** 2))
    pc = np.clip(s, 1e-12, 1 - 1e-12)
    nll = float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc))))
    return {"ECE15": float(ece), "Brier": brier, "NLL": nll, "n": int(n)}


def eval_arm(fr, w, b, idx=None, anchored=True):
    scores_s, matched_s, scores_f, matched_f = [], [], [], []
    n_gt_tot = nfr = 0
    sum_r = {(a, k): 0.0 for a in "sf" for k in (1, 2)}
    hi = []
    for name in sorted(fr):
        cands, gt, n_gt = fr[name]
        n_gt_tot += n_gt
        nfr += 1
        if not cands:
            continue
        sc = np.array([c["own_score"] for c in cands])
        if idx is None:
            _, fu = ep.fused_scores(cands, w, b)
        else:
            X = np.array([ep.feats(c) for c in cands])[:, idx]
            if anchored:
                base = np.clip(sc, 1e-6, 1 - 1e-6)
                fu = 1.0 / (1.0 + np.exp(-(np.log(base / (1 - base)) + X @ w + b)))
            else:
                fu = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        boxes = np.array([c["box"] for c in cands])
        for arm, scores, s_list, m_list in (
            ("s", sc, scores_s, matched_s),
            ("f", fu, scores_f, matched_f),
        ):
            order = np.argsort(-np.asarray(scores), kind="stable")
            hit = np.zeros(len(cands), dtype=bool)
            if n_gt:
                hit = frame_match(boxes[order], gt, n_gt, 0.5)
            s_list.extend(np.asarray(scores)[order].tolist())
            m_list.extend(hit.tolist())
        for k in (1, 2):
            sum_r[("s", k)] += ep.frame_recall(
                np.column_stack([boxes, sc]), gt, n_gt, k
            )
            sum_r[("f", k)] += ep.frame_recall(
                np.column_stack([boxes, fu]), gt, n_gt, k
            )
        for c, f in zip(cands, fu):
            if c["own_score"] >= 0.25:
                hi.append((c["label"], float(f), c["own_score"]))
    out = {
        "ap_single": ep.ap101(np.array(scores_s), np.array(matched_s), n_gt_tot),
        "ap_fused": ep.ap101(np.array(scores_f), np.array(matched_f), n_gt_tot),
        "r1_single": sum_r[("s", 1)] / nfr,
        "r1_fused": sum_r[("f", 1)] / nfr,
        "r2_single": sum_r[("s", 2)] / nfr,
        "r2_fused": sum_r[("f", 2)] / nfr,
    }
    lab = np.array([h[0] for h in hi], float)
    fus = np.array([h[1] for h in hi], float)
    raw = np.array([h[2] for h in hi], float)
    out["ece_fused"] = ece15(fus, lab)
    out["ece_single"] = ece15(raw, lab)
    return out


def sec_attribution(train_fr):
    pool = [s for s in train_fr if s not in CALIB and s != HEAD]
    rows = [x for s in pool for cands, _, _ in train_fr[s].values() for x in cands]
    arms = {
        "track_mean_only": ([6], True),
        "camera_only": ([0, 3], True),
        "belt_only": ([1, 2], True),
        "motion_only": ([0, 1, 2, 3], True),
        "track_only": ([4, 5, 6, 7], True),
        "full8_anchored": ([0, 1, 2, 3, 4, 5, 6, 7], True),
        "plain_rescore_full8": ([0, 1, 2, 3, 4, 5, 6, 7], False),
        "plain_rescore_trackonly": ([4, 5, 6, 7], False),
    }
    out = {}
    for name, (idx, anchored) in arms.items():
        wi, bi = fitX(rows, idx)
        m = eval_arm(train_fr[HEAD], wi, bi, idx=idx, anchored=anchored)
        m["weights"] = [float(v) for v in wi]
        m["intercept"] = bi
        out[name] = m
        print(
            f"ARM {name}: AP {m['ap_single']:.4f}->{m['ap_fused']:.4f} "
            f"R1 {m['r1_single']:.3f}->{m['r1_fused']:.3f} "
            f"R2 {m['r2_single']:.3f}->{m['r2_fused']:.3f} "
            f"ECE {m['ece_fused']['ECE15']:.4f}",
            flush=True,
        )
    json.dump(out, open(RUNS / "round6_attribution.json", "w"), indent=1)
    print("ATTR_DONE", flush=True)


def sec_probe(off_fr, w, b):
    out = {}
    for seq in sorted(off_fr):
        fr = off_fr[seq]
        names = sorted(fr, key=lambda nm: int(nm.rsplit("_", 1)[1]))
        n = len(names)
        cut = int(np.ceil(0.3 * n))
        probe = {k: fr[k] for k in names[:cut]}
        rest = {k: fr[k] for k in names[cut:]}
        pc = [
            c
            for k in probe
            for c in probe[k][0]
            if c["own_score"] >= 0.25 and c["cam_persist2"] == 2
        ]
        prec_probe = float(np.mean([c["label"] for c in pc])) if pc else None
        m = eval_arm(rest, w, b)
        out[seq] = {
            "n_frames": n,
            "cut": cut,
            "probe_prec_cam2": prec_probe,
            "probe_n_cam2": len(pc),
            "gain_rest_r1": m["r1_fused"] - m["r1_single"],
            "gain_rest_r2": m["r2_fused"] - m["r2_single"],
            "gain_rest_ap": m["ap_fused"] - m["ap_single"],
        }
        print(
            f"PROBE {seq}: prec={prec_probe} gain_r1={out[seq]['gain_rest_r1']:+.3f}",
            flush=True,
        )
    defined = {s: v for s, v in out.items() if v["probe_prec_cam2"] is not None}
    xs = [defined[s]["probe_prec_cam2"] for s in defined]
    ys = [defined[s]["gain_rest_r1"] for s in defined]
    rho, p = stats.spearmanr(xs, ys) if len(xs) > 2 else (np.nan, np.nan)
    json.dump(
        {
            "per_stream": out,
            "spearman_probe_vs_gain_r1": {
                "rho": float(rho),
                "p": float(p),
                "n": len(xs),
            },
        },
        open(RUNS / "round6_probe.json", "w"),
        indent=1,
    )
    print(f"PROBE_DONE n={len(xs)} rho={rho:.3f} p={p:.4f}", flush=True)


def sec_scatter():
    loso = json.load(open(RUNS / "ep_loso_s0.json"))
    pts = []
    for s, m in loso["loso"].items():
        if m["prec_p2"]["n"]:
            pts.append(
                {
                    "tag": f"loso:{s}",
                    "x": m["prec_p2"]["p"],
                    "y": m["recall_fp1_fused"] - m["recall_fp1_single"],
                }
            )
    for s, m in loso["full_pool_eval"].items():
        if m["prec_p2"]["n"]:
            pts.append(
                {
                    "tag": f"pool:{s}",
                    "x": m["prec_p2"]["p"],
                    "y": m["recall_fp1_fused"] - m["recall_fp1_single"],
                }
            )
    for tag, fn in (
        ("val", "official_zeroshot_val_s0.json"),
        ("test", "official_zeroshot_test_s0.json"),
    ):
        d = json.load(open(RUNS / fn))
        for s, m in d["per_seq"].items():
            pp = m.get("prec_p2") or {}
            if pp.get("n"):
                pts.append(
                    {
                        "tag": f"{tag}:{s}",
                        "x": pp["p"],
                        "y": m["recall_fp1_fused"] - m["recall_fp1_single"],
                    }
                )
    st = json.load(open(RUNS / "steelds_diag_a1te.json"))["metrics"]
    if st["prec_p2"]["n"]:
        pts.append(
            {
                "tag": "steelds:a1te",
                "x": st["prec_p2"]["p"],
                "y": st["recall_fp1_fused"] - st["recall_fp1_single"],
            }
        )
    rho, p = stats.spearmanr([q["x"] for q in pts], [q["y"] for q in pts])
    trans = [q for q in pts if q["tag"].startswith(("val:", "test:"))]
    rt, pt = stats.spearmanr([q["x"] for q in trans], [q["y"] for q in trans])
    json.dump(
        {
            "points": pts,
            "all": {"rho": float(rho), "p": float(p), "n": len(pts)},
            "transplanted": {"rho": float(rt), "p": float(pt), "n": len(trans)},
        },
        open(RUNS / "round6_scatter.json", "w"),
        indent=1,
    )
    print(
        f"SCATTER_DONE all n={len(pts)} rho={rho:.3f} p={p:.4g}; "
        f"transplanted n={len(trans)} rho={rt:.3f} p={pt:.4g}",
        flush=True,
    )


def sec_table2(train_fr):
    rows = []
    for s in train_fr:
        if s in CALIB or s == HEAD:
            continue
        for name in sorted(train_fr[s]):
            rows.extend(train_fr[s][name][0])
    disp = np.array([c["belt_disp_mag1"] for c in rows])
    med = float(np.median(disp))
    groups = {}
    for cp in (0, 1, 2):
        for fl in ("low", "high"):
            sub = [c for c in rows if c["cam_persist2"] == cp and
                   ((c["belt_disp_mag1"] <= med) if fl == "low" else (c["belt_disp_mag1"] > med))]
            tp = int(sum(c["label"] for c in sub))
            groups[f"cp{cp}_{fl}"] = {"n": len(sub), "tp": tp, "prec": tp / len(sub) if sub else None}
        sub = [c for c in rows if c["cam_persist2"] == cp]
        tp = int(sum(c["label"] for c in sub))
        groups[f"cp{cp}_all"] = {"n": len(sub), "tp": tp, "prec": tp / len(sub) if sub else None}
    sub = [c for c in rows if c["cam_persist2"] < 2]
    tp = int(sum(c["label"] for c in sub))
    groups["cp_lt2_all"] = {"n": len(sub), "tp": tp, "prec": tp / len(sub)}
    byframe = defaultdict(list)
    for c in rows:
        byframe[c["name"]].append(c)
    gt_all = {name: train_fr[s][name][1] for s in train_fr for name in train_fr[s]
              if s not in CALIB and s != HEAD}

    def classify(sel_pred):
        first_tp = dup_tp = junk = mid = n = 0
        for name, cs in byframe.items():
            sel = [c for c in cs if sel_pred(c)]
            if not sel:
                continue
            gt = gt_all.get(name)
            n += len(sel)
            claimed = set()
            order = sorted(cs, key=lambda c: -c["own_score"])
            if gt is not None and gt.size:
                taken = np.zeros(gt.shape[0], dtype=bool)
                firstof = {}
                for c in order:
                    mrow = ep.iou_matrix(np.array([c["box"]], float), gt)[0]
                    cand = np.where(mrow >= 0.5)[0]
                    cand = cand[~taken[cand]]
                    if cand.size:
                        j = int(cand[np.argmax(mrow[cand])])
                        taken[j] = True
                        claimed.add(j)
                        firstof.setdefault(j, id(c))
            for c in sel:
                if gt is None or not gt.size:
                    junk += 1
                    continue
                ious = ep.iou_matrix(np.array([c["box"]], float), gt)[0]
                if ious.max() >= 0.5:
                    j = int(np.argmax(ious))
                    if j in claimed and firstof.get(j) != id(c):
                        dup_tp += 1
                    else:
                        first_tp += 1
                elif ious.max() < 0.3:
                    junk += 1
                else:
                    mid += 1
        return {"n": n, "first_tp": first_tp, "duplicate_tp": dup_tp,
                "junk_iou_lt0.3": junk, "other_fp": mid}

    audit = {
        "cp2_low": classify(lambda c: c["cam_persist2"] == 2 and c["belt_disp_mag1"] <= med),
        "cp2_high": classify(lambda c: c["cam_persist2"] == 2 and c["belt_disp_mag1"] > med),
        "cp0_all": classify(lambda c: c["cam_persist2"] == 0),
    }
    lab = np.array([c["label"] for c in rows], float)
    per2 = np.array([c["cam_persist2"] == 2 for c in rows], bool)
    key = [(c["seq"], c["fid"]) for c in rows]
    order = sorted(range(len(rows)), key=lambda i: key[i])
    lab_o = lab[order]
    per2_o = per2[order]
    rng = np.random.default_rng(11)
    n = len(lab_o)
    gaps = []
    for _ in range(2000):
        starts = rng.integers(0, n, size=int(np.ceil(n / 60)))
        idx = ((starts[:, None] + np.arange(60)[None, :]) % n).reshape(-1)[:n]
        a = lab_o[idx][per2_o[idx]]
        c = lab_o[idx][~per2_o[idx]]
        if a.size and c.size:
            gaps.append(c.mean() - a.mean())
    g = np.array(gaps)
    polarity = {
        "point": float(lab_o[~per2_o].mean() - lab_o[per2_o].mean()),
        "lo": float(np.quantile(g, 0.025)),
        "hi": float(np.quantile(g, 0.975)),
        "n_p2": int(per2_o.sum()),
        "n_np": int((~per2_o).sum()),
    }
    json.dump({"median_disp_fullres_px": med, "n_total": len(rows),
               "groups": groups, "audit": audit, "polarity_gap_pool_L60": polarity},
              open(RUNS / "round6_table2.json", "w"), indent=1)
    print(f"TABLE2_DONE total={len(rows)} med={med:.2f}", flush=True)
    print(json.dumps(groups, indent=1), flush=True)
    print(json.dumps(audit, indent=1), flush=True)
    print("polarity", json.dumps(polarity), flush=True)


def sec_seedpools():
    pool = {f"data{i}" for i in range(1, 19)} - {"data5", "data11", "data18"}
    out = {}
    for s in ("s0", "s8", "s9", "s10", "s11", "s12"):
        fn = RUNS / (
            "motion_features_s0.jsonl" if s == "s0" else f"motion_features_{s}.jsonl"
        )
        cnt = sum(
            1 for r in load_jsonl(fn) if r["seq"] in pool and r["own_score"] >= 0.25
        )
        out[s] = cnt
        print(f"POOL {s}: {cnt}", flush=True)
    json.dump(out, open(RUNS / "round6_seedpools.json", "w"), indent=1)
    print("POOLS_DONE", flush=True)


def ap_at_iou(fr, w, b, t):
    s_s, h_s, s_f, h_f = [], [], [], []
    g = 0
    for name in sorted(fr):
        cands, gt, n_gt = fr[name]
        g += n_gt
        if not cands:
            continue
        sc, fu = ep.fused_scores(cands, w, b)
        boxes = np.array([c["box"] for c in cands])
        for scores, hl, fl in ((sc, s_s, h_s), (fu, s_f, h_f)):
            order = np.argsort(-np.asarray(scores), kind="stable")
            hit = (
                frame_match(boxes[order], gt, n_gt, t)
                if n_gt
                else np.zeros(len(cands), bool)
            )
            hl.extend(np.asarray(scores)[order].tolist())
            fl.extend(hit.tolist())
    return (
        ep.ap101(np.array(s_s), np.array(h_s), g),
        ep.ap101(np.array(s_f), np.array(h_f), g),
    )


def sec_ap5095(train_fr, w, b):
    fr = train_fr[HEAD]
    per = {}
    for t in np.arange(0.50, 0.96, 0.05):
        a_s, a_f = ap_at_iou(fr, w, b, round(float(t), 2))
        per[f"{t:.2f}"] = [a_s, a_f]
    vals = np.array(list(per.values()))
    out = {
        "per_iou": per,
        "ap5095_single": float(vals[:, 0].mean()),
        "ap5095_fused": float(vals[:, 1].mean()),
    }
    json.dump(out, open(RUNS / "round6_ap5095.json", "w"), indent=1)
    print(f"AP5095 s0: {vals[:, 0].mean():.4f} -> {vals[:, 1].mean():.4f}", flush=True)
    print("AP5095_DONE", flush=True)


def main():
    wj = json.load(open(NEW / "fusion_v5_s0.json"))
    w = np.array(wj["h7"]["weights"])
    b = float(wj["h7"]["intercept"])
    gt_train = load_gt(RUNS / "motion_features_s0_gt.csv")
    train_fr = frames_from(load_jsonl(RUNS / "motion_features_s0.jsonl"), gt_train)
    gt_off = load_gt(NEW / "motion_features_official_s0_gt.csv")
    off_fr = frames_from(load_jsonl(RUNS / "motion_features_official_s0.jsonl"), gt_off)
    val = {
        k: v
        for k, v in off_fr.items()
        if k not in ("data24", "data25", "data26", "data27", "data28", "data29")
    }
    test = {
        k: v
        for k, v in off_fr.items()
        if k in ("data24", "data25", "data26", "data27", "data28", "data29")
    }
    fr_all = {
        **train_fr,
        "val": {k: v for s in val for k, v in val[s].items()},
        "test": {k: v for s in test for k, v in test[s].items()},
    }
    pools = {
        "calib": {**fr_all["data5"], **fr_all["data11"]},
        "data18": fr_all["data18"],
        "val": fr_all["val"],
        "test": fr_all["test"],
    }
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "froc"):
        sec_froc(fr_all, w, b, pools)
    if which in ("all", "boot"):
        sec_boot(train_fr, w, b)
    if which in ("all", "attr"):
        sec_attribution(train_fr)
    if which in ("all", "probe"):
        sec_probe(off_fr, w, b)
    if which in ("all", "scatter"):
        sec_scatter()
    if which in ("all", "table2"):
        sec_table2(train_fr)
    if which in ("all", "pools"):
        sec_seedpools()
    if which in ("all", "ap5095"):
        sec_ap5095(train_fr, w, b)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
