#!/usr/bin/env python3
"""E-S: reliability-oriented evaluation of the anchored correction.

Compares four score arms on identical candidate sets:
  single   - raw detector score s
  platt    - logistic recalibration fitted on the train pool (score only)
  isotonic - isotonic recalibration fitted on the train pool (score only)
  fused    - anchored correction s' = sigma(logit s + w^T x + b), h7 frozen

Metrics per pool (data18 headline, pooled val, pooled test, per stream):
ECE-15 (equal-width), MCE, Brier, NLL, mean precision, and the 15-bin
reliability curve. Fit rows are exactly the paper's protocol pool:
conf >= 0.25, sequences other than data5/data11/data18.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6
TRACK_FEATS = ["track_len_belt", "track_len_cam", "track_score_mean", "track_disp_cons"]
TRAIN_POOL = Path("/root/rivermind-data/runs/motion_features_s0.jsonl")
EVAL_POOL = Path("/root/rivermind-data/runs/motion_features_official_s0.jsonl")
WEIGHTS = json.load(open("/root/newdir_runs/fusion_v5_s0.json"))["h7"]
OUT = Path("/root/rivermind-data/runs/calibration_s0.json")

VAL = [f"data{i}" for i in range(19, 24)]
TEST = [f"data{i}" for i in range(24, 30)]
DROP = {"data5", "data11", "data18"}
NBINS = 15


def feats(r: dict) -> list[float]:
    x1, y1, x2, y2 = r["box"]
    diag = max(float(np.hypot(x2 - x1, y2 - y1)), EPS)
    dr = min(r["belt_disp_mag1"] / diag, 1.0)
    motion = [
        float(r["cam_persist2"]),
        min(r["belt_disp_mag1"] / diag, 5.0),
        float(r["flow_consistency"]),
        float(r["persist"]) * (1.0 - dr),
    ]
    return motion + [float(r[f]) for f in TRACK_FEATS]


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ece_bins(conf, corr, n=NBINS):
    edges = np.linspace(0, 1, n + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n - 1)
    curve, ece, mce = [], 0.0, 0.0
    for b in range(n):
        m = idx == b
        if not m.any():
            continue
        c, p = float(conf[m].mean()), float(corr[m].mean())
        gap = abs(p - c)
        ece += m.mean() * gap
        mce = max(mce, gap)
        curve.append({"conf": c, "prec": p, "n": int(m.sum())})
    return ece, mce, curve


def metrics(conf, corr):
    conf = np.asarray(conf, float)
    corr = np.asarray(corr, float)
    ece, mce, curve = ece_bins(conf, corr)
    brier = float(np.mean((conf - corr) ** 2))
    p = np.clip(conf, EPS, 1 - EPS)
    nll = float(-np.mean(corr * np.log(p) + (1 - corr) * np.log(1 - p)))
    return {
        "ECE15": ece,
        "MCE": mce,
        "Brier": brier,
        "NLL": nll,
        "n": int(len(conf)),
        "curve": curve,
    }


def main():
    w = np.array(WEIGHTS["weights"], float)
    b = float(WEIGHTS["intercept"])

    tr_rows = [json.loads(l) for l in TRAIN_POOL.read_text().splitlines()]
    # fit pool = all extracted candidates of the 15 training sequences
    # (data5/data11 are held-out calibration streams, data18 the headline)
    tr_rows = [r for r in tr_rows if r["seq"] not in DROP]
    assert len(tr_rows) == 21211, len(tr_rows)
    Xtr = np.array([feats(r) for r in tr_rows])
    ytr = np.array([r["label"] for r in tr_rows], float)
    str_ = np.array([r["own_score"] for r in tr_rows], float)
    ytr_ = ytr

    platt = LogisticRegression(C=1e6, max_iter=1000).fit(
        logit(str_).reshape(-1, 1), ytr_
    )
    iso = IsotonicRegression(out_of_bounds="clip").fit(str_, ytr_)

    ev_rows = [json.loads(l) for l in EVAL_POOL.read_text().splitlines()]
    ev_rows = [r for r in ev_rows if r["own_score"] >= 0.25]

    pools = {"data18": None, "val": VAL, "test": TEST}
    result = {
        "protocol": {
            "fit_rows": len(tr_rows),
            "threshold": 0.25,
            "bins": NBINS,
            "weights_source": "fusion_v5_s0 h7",
        },
        "pools": {},
    }

    def run_pool(name, rows):
        s = np.array([r["own_score"] for r in rows], float)
        X = np.array([feats(r) for r in rows])
        y = np.array([r["label"] for r in rows], float)
        fused = 1.0 / (1.0 + np.exp(-(logit(s) + X @ w + b)))
        splatt = platt.predict_proba(logit(s).reshape(-1, 1))[:, 1]
        siso = iso.predict(s)
        arms = {"single": s, "platt": splatt, "isotonic": siso, "fused": fused}
        out = {}
        for an, av in arms.items():
            m = metrics(av, y)
            band = (s >= 0.25) & (s < 0.35)
            m["prec_band"] = float(y[band].mean()) if band.any() else None
            m["n_band"] = int(band.sum())
            out[an] = m
        out["n_pos"] = int(y.sum())
        return out

    # data18 comes from the TRAIN pool file (headline stream)
    d18 = [
        r
        for r in (json.loads(l) for l in TRAIN_POOL.read_text().splitlines())
        if r["seq"] == "data18" and r["own_score"] >= 0.25
    ]
    result["pools"]["data18"] = run_pool("data18", d18)
    result["pools"]["val"] = run_pool("val", [r for r in ev_rows if r["seq"] in VAL])
    result["pools"]["test"] = run_pool("test", [r for r in ev_rows if r["seq"] in TEST])
    for seq in VAL + TEST:
        result["pools"][seq] = run_pool(seq, [r for r in ev_rows if r["seq"] == seq])

    # train-pool self-check (in-sample, diagnostic only)
    s = str_
    fused_tr = 1.0 / (1.0 + np.exp(-(logit(s) + Xtr @ w + b)))
    result["train_self"] = {
        "single": metrics(s, ytr_),
        "fused": metrics(fused_tr, ytr_),
        "platt": metrics(platt.predict_proba(logit(s).reshape(-1, 1))[:, 1], ytr_),
    }

    OUT.write_text(json.dumps(result, indent=1))
    for pool in ("data18", "val", "test"):
        row = result["pools"][pool]
        print(
            pool,
            {
                a: round(row[a]["ECE15"], 4)
                for a in ("single", "platt", "isotonic", "fused")
            },
            {
                a: round(row[a]["Brier"], 4)
                for a in ("single", "platt", "isotonic", "fused")
            },
        )
    print("saved", OUT)


if __name__ == "__main__":
    main()
