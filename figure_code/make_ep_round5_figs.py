#!/usr/bin/env python3
"""Round-5 evidence figures.

fig11_weights.pdf   - six-seed learned-coefficient stability (point range)
fig10_calibration.pdf - reliability diagrams: raw vs anchored correction
Outputs table row fragments for the LOSO and held-out-stream appendix
tables into tables_round5.tex.
"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # project root
EP = ROOT / "research_belt_train_v1_20261128/pilot_runs_local/ep_v1"
W6 = ROOT / "research_belt_train_v1_20261128/pilot_runs_local/weights_sixseeds.json"
OUT = HERE / "figs"

C_OURS, C_NEG, C_TERT, C_REF, C_GOLD = (
    "#1B9E77",
    "#D95F02",
    "#7570B3",
    "#4D4D4D",
    "#E6AB02",
)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
    }
)


def fig_weights():
    d = json.load(open(W6))
    seeds = ["s0", "s8", "s9", "s10", "s11", "s12"]
    names = d["s0"]["feature_names"]
    means, los, his, stable = [], [], [], []
    for i, n in enumerate(names):
        vals = [d[s]["weights"][i] for s in seeds]
        means.append(float(np.mean(vals)))
        los.append(float(np.min(vals)))
        his.append(float(np.max(vals)))
        stable.append(all(v > 0 for v in vals) or all(v < 0 for v in vals))
    order = np.argsort([abs(m) for m in means])
    labels = {
        "cam_persist2": r"$c^{\mathrm{cam}}_2$ (camera-frame persistence)",
        "disp_ratio_raw": r"displacement-to-size ratio $\rho$",
        "flow_consistency": "flow consistency",
        "persist_lowdisp": r"persistence $\times$ low-dispersion gate",
        "track_len_belt": "track length (belt frame)",
        "track_len_cam": "track length (camera frame)",
        "track_score_mean": "track mean score",
        "track_disp_cons": "track displacement coherence",
    }
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    y = np.arange(len(order))
    for yi, i in zip(y, order):
        c = C_OURS if stable[i] else "#BBBBBB"
        ax.plot(
            [los[i], his[i]],
            [yi, yi],
            color=c,
            lw=1.6,
            alpha=0.85,
            solid_capstyle="round",
            zorder=2,
        )
        ax.plot(means[i], yi, "o", ms=4.2, color=c, zorder=3)
        if not stable[i]:
            ax.plot(
                [los[i], his[i]],
                [yi, yi],
                color="#999999",
                lw=1.0,
                ls=(0, (2, 2)),
                zorder=2,
            )
    ax.axvline(0, color="#999999", lw=0.6, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[names[i]] for i in order], fontsize=6.4)
    ax.set_xlabel("logistic coefficient (six detector seeds)", fontsize=6.8)
    ax.tick_params(axis="x", labelsize=6.2)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    # stability legend
    ax.plot([], [], color=C_OURS, lw=1.6, label="sign-stable (6/6 seeds)")
    ax.plot([], [], color="#999999", lw=1.2, ls=(0, (2, 2)), label="unstable")
    ax.legend(fontsize=5.8, loc="lower right", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig11_weights.pdf")
    plt.close(fig)
    print("fig11 ok", {names[i]: round(means[i], 2) for i in range(len(names))})


def fig_calibration():
    d = json.load(open(EP / "calibration_s0.json"))
    pools = [
        ("data18", "(a) headline stream (data18)"),
        ("val", "(b) pooled val streams"),
        ("test", "(c) pooled test streams"),
    ]
    arms = [
        ("single", "raw detector", C_REF, "-"),
        ("fused", "anchored correction", C_OURS, "-"),
        ("isotonic", "score-only isotonic", C_TERT, (0, (3, 2))),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.3), sharey=True)
    for ax, (pool, title) in zip(axes, pools):
        p = d["pools"][pool]
        for arm, lab, c, ls in arms:
            cur = p[arm]["curve"]
            x = [e["conf"] for e in cur]
            yv = [e["prec"] for e in cur]
            ns = [e["n"] for e in cur]
            ax.plot(
                x,
                yv,
                linestyle=ls,
                color=c,
                lw=1.3,
                marker="o",
                ms=2.6,
                label=f"{lab} (ECE {p[arm]['ECE15']:.3f})",
                zorder=3,
            )
            ax.scatter(
                x,
                yv,
                s=[max(6.0, 26.0 * n / max(ns)) for n in ns],
                color=c,
                alpha=0.35,
                linewidths=0,
                zorder=2,
            )
        ax.plot([0, 1], [0, 1], color="#CCCCCC", lw=0.7, zorder=1)
        ax.set_title(title, fontsize=7.2, pad=3)
        ax.set_xlabel("mean predicted confidence", fontsize=6.8)
        ax.set_xlim(0.2, 0.95)
        ax.tick_params(labelsize=6.2)
    axes[0].set_ylabel("empirical precision", fontsize=6.8)
    axes[0].legend(fontsize=5.9, frameon=False, loc="upper left")
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "fig10_calibration.pdf")
    plt.close(fig)
    print("fig10 ok")


def tables():
    loso = json.load(open(EP / "ep_loso_s0.json"))["loso"]
    diag = json.load(open(EP / "diag_ghat_streams.json"))
    off = {
        "val": json.load(open(EP / "official_zeroshot_val_s0.json")),
        "test": json.load(open(EP / "official_zeroshot_test_s0.json")),
    }
    rows = []
    for seq in sorted(loso, key=lambda s: int(s.replace("data", ""))):
        e = loso[seq]
        pc = diag.get(seq, {}).get("prec_cam2") or {}
        p2 = pc.get("p")
        p2s = f"{p2:.3f}" if p2 is not None else "---"
        rows.append(
            f"{seq} & {e['n_gt']} & {e['ap_single']:.3f} & {e['ap_fused']:.3f} & "
            f"{e['recall_fp1_single']:.3f} & {e['recall_fp1_fused']:.3f} & "
            f"{100 * (e['recall_fp1_fused'] - e['recall_fp1_single']):+.1f} & {p2s} \\\\"
        )
    loso_rows = "\n".join(rows)
    rows = []
    for split in ("val", "test"):
        for seq in off[split]["eval_seqs"]:
            e = off[split]["per_seq"][seq]
            p2 = diag[seq]["prec_cam2"]["p"]
            rows.append(
                f"{split} & {seq} & {e['n_gt']} & {e['ap_single']:.3f} & {e['ap_fused']:.3f} & "
                f"{e['recall_fp1_single']:.3f} & {e['recall_fp1_fused']:.3f} & "
                f"{100 * (e['recall_fp1_fused'] - e['recall_fp1_single']):+.1f} & {p2:.3f} \\\\"
            )
    off_rows = "\n".join(rows)
    tex_loso = """% auto-generated by make_ep_round5_figs.py -- do not edit by hand
% LOSO per-stream (pilot regime, seed-0 frozen corrector)
\\begin{tabular}{@{}lrrrrrrr@{}}
\\toprule
sequence & $n_{\\mathrm{gt}}$ & AP$_{\\mathrm{s}}$ & AP$_{\\mathrm{f}}$ &
Rec@1$_{\\mathrm{s}}$ & Rec@1$_{\\mathrm{f}}$ & $\\Delta$Rec@1 & $\\mathrm{prec}^{\\mathrm{cam}}_2$ \\\\
\\midrule
""" + loso_rows + """
\\bottomrule
\\end{tabular}
"""
    tex_off = """% auto-generated by make_ep_round5_figs.py -- do not edit by hand
% held-out streams (zero-shot transfer, seed-0 pilot corrector)
\\begin{tabular}{@{}llrrrrrrr@{}}
\\toprule
split & sequence & $n_{\\mathrm{gt}}$ & AP$_{\\mathrm{s}}$ & AP$_{\\mathrm{f}}$ &
Rec@1$_{\\mathrm{s}}$ & Rec@1$_{\\mathrm{f}}$ & $\\Delta$Rec@1 & $\\mathrm{prec}^{\\mathrm{cam}}_2$ \\\\
\\midrule
""" + off_rows + """
\\bottomrule
\\end{tabular}
"""
    (HERE / "tables_loso.tex").write_text(tex_loso)
    (HERE / "tables_official.tex").write_text(tex_off)
    print(
        "tables ok:",
        len(loso_rows.splitlines()),
        "+",
        len(off_rows.splitlines()),
        "rows",
    )


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_weights()
    fig_calibration()
    tables()
