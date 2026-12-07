#!/usr/bin/env python3
"""E-T: ground-truth-free diagnostic proxy validation.

The deployment-time diagnostic must work before labels exist. We test the
label-free coordinate-disagreement proxy

    ghat_lf(stream) = mean(belt_persist - cam_persist2) / 2

(candidate-level, no annotations) against (a) the label-based
camera-persistent precision (preccam2) and (b) the realised budget-metric
gain, across all stream-level instances of the paper's protocols.
"""

import json
from pathlib import Path

import numpy as np

RUNS = Path("/root/rivermind-data/runs")
STEEL = Path("/root/steelds_runs")


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    out = {}
    for r in rows:
        out.setdefault(r["seq"], []).append(r)
    return out


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan"), float("nan")
    rho = float(np.corrcoef(rx, ry)[0, 1])
    # permutation p (10000 draws, fixed seed)
    rng = np.random.default_rng(7)
    obs = rho
    cnt = 0
    for _ in range(10000):
        ry2 = rng.permutation(ry)
        if abs(np.corrcoef(rx, ry2)[0, 1]) >= abs(obs):
            cnt += 1
    return rho, cnt / 10000.0


def main():
    gains = json.load(open(RUNS / "diag_ghat_streams.json"))
    loso = json.load(open(RUNS / "ep_loso_s0.json"))["loso"]
    off = {
        k: v
        for k, v in {
            "val": json.load(open(RUNS / "official_zeroshot_val_s0.json")),
            "test": json.load(open(RUNS / "official_zeroshot_test_s0.json")),
        }.items()
    }

    # gain per stream: loso (pilot regime, 15 streams) + official (11 streams)
    gain = {}
    for seq, e in loso.items():
        gain[seq] = e["recall_fp1_fused"] - e["recall_fp1_single"]
    for split in ("val", "test"):
        for seq, e in off[split]["per_seq"].items():
            gain[seq] = e["recall_fp1_fused"] - e["recall_fp1_single"]

    # label-free proxy from the archived feature rows
    proxy = {}
    mass = {}
    for path in (
        RUNS / "motion_features_s0.jsonl",
        RUNS / "motion_features_official_s0.jsonl",
    ):
        for seq, rows in load(path).items():
            if rows:
                proxy[seq] = float(
                    np.mean([r["belt_persist"] - r["cam_persist2"] for r in rows]) / 2.0
                )
                mass[seq] = float(
                    np.mean([1.0 if r["cam_persist2"] == 2 else 0.0 for r in rows])
                )
    for name, path in (
        ("a1te", STEEL / "motion_features_a1te.jsonl"),
        ("a1va", STEEL / "motion_features_a1va.jsonl"),
    ):
        if path.exists():
            for seq, rows in load(path).items():
                if rows:
                    proxy[seq] = float(
                        np.mean([r["belt_persist"] - r["cam_persist2"] for r in rows])
                        / 2.0
                    )

    # label-based preccam2
    preccam2 = {
        s: v["prec_cam2"]["p"]
        for s, v in gains.items()
        if v.get("prec_cam2", {}).get("n")
    }
    preccam2.update({"a1te": gains["a1te"]["prec_cam2"]["p"]})

    common = [s for s in gain if s in proxy and s in preccam2]
    inst = sorted(common)
    print("instances:", len(inst), inst)
    r_gp, p_gp = spearman([proxy[s] for s in inst], [gain[s] for s in inst])
    r_pp, p_pp = spearman([proxy[s] for s in inst], [preccam2[s] for s in inst])
    r_pg, p_pg = spearman([preccam2[s] for s in inst], [gain[s] for s in inst])
    r_mg, p_mg = spearman([mass[s] for s in inst], [gain[s] for s in inst])
    print(f"ghat_lf vs gain : rho={r_gp:+.3f} p={p_gp:.4f}")
    print(f"ghat_lf vs preccam2: rho={r_pp:+.3f} p={p_pp:.4f}")
    print(f"preccam2 vs gain: rho={r_pg:+.3f} p={p_pg:.4f}")
    print(f"massfrac vs gain: rho={r_mg:+.3f} p={p_mg:.4f}")

    out = {
        "instances": inst,
        "ghat_lf": {s: proxy[s] for s in inst},
        "massfrac": {s: mass[s] for s in inst},
        "gain_r1": {s: gain[s] for s in inst},
        "preccam2": {s: preccam2[s] for s in inst},
        "spearman_ghatlf_gain": [r_gp, p_gp],
        "spearman_ghatlf_preccam2": [r_pp, p_pp],
        "spearman_preccam2_gain": [r_pg, p_pg],
        "spearman_massfrac_gain": [r_mg, p_mg],
    }
    (RUNS / "diag_labelfree_proxy.json").write_text(json.dumps(out, indent=1))
    print("saved", RUNS / "diag_labelfree_proxy.json")


if __name__ == "__main__":
    main()
