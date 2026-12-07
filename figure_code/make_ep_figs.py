#!/usr/bin/env python3
"""Figures for the E-P/E-Q/FROC expansion round (review round 4).

Reads only the frozen archives in pilot_runs_local/ep_v1 (+ official JSONs);
asserts expected values before plotting. Style matches make_paper_figs.py.
"""

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/Documents/ScienceGuru Edu/智能制造-1")
EP = os.path.join(ROOT, "research_belt_train_v1_20261128/pilot_runs_local/ep_v1")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)

C_OURS = "#1B9E77"
C_NEG = "#D95F02"
C_TERT = "#7570B3"
C_REF = "#4D4D4D"
C_GOLD = "#E6AB02"
C_TEXT = "#333333"
C_GRID = "#CCCCCC"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": C_GRID,
        "grid.linewidth": 0.4,
        "pdf.fonttype": 42,
    }
)


def load(name):
    with open(os.path.join(EP, name)) as f:
        return json.load(f)


def spearman(x, y):
    n = len(x)
    rx = sorted(range(n), key=lambda i: x[i])
    ry = sorted(range(n), key=lambda i: y[i])
    rank_x = [0] * n
    rank_y = [0] * n
    for r, i in enumerate(rx):
        rank_x[i] = r + 1
    for r, i in enumerate(ry):
        rank_y[i] = r + 1
    mx = sum(rank_x) / n
    my = sum(rank_y) / n
    num = sum((rank_x[i] - mx) * (rank_y[i] - my) for i in range(n))
    den = math.sqrt(
        sum((rank_x[i] - mx) ** 2 for i in range(n))
        * sum((rank_y[i] - my) ** 2 for i in range(n))
    )
    rho = num / den
    z = rho * math.sqrt((n - 3) / 1.06)  # normal approx for p
    p = 2 * (0.5 * math.erfc(abs(z) / math.sqrt(2)))
    return rho, p


def fig_budget():
    d = load("froc_headline_s0.json")
    bc = d["budget_curve"]
    assert (
        bc["single"]["recall"][0] == 0.8761
        or abs(bc["single"]["recall"][0] - 0.876) < 5e-3
    )
    assert bc["fused"]["recall"][0] > bc["single"]["recall"][0]
    b = bc["single"]["budgets"]
    s = bc["single"]["recall"]
    f = bc["fused"]["recall"]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(b, s, "--o", color=C_REF, lw=1.1, ms=3.5, markerfacecolor="white", label="single-frame")
    ax.plot(b, f, "-o", color=C_OURS, lw=1.4, ms=3.5, label="anchored correction")
    ax.axvspan(0.5, 2.5, color=C_OURS, alpha=0.07, zorder=0)
    ax.text(1.5, 0.852, "strict budgets", fontsize=6.2, color=C_OURS, ha="center")
    for bb, dval in ((1, "$+7.8$ pt"), (2, "$+2.0$ pt")):
        i = b.index(bb)
        ax.annotate(
            dval,
            xy=(bb + 0.12, (s[i] + f[i]) / 2),
            fontsize=6.8,
            color=C_OURS,
            ha="left",
            va="center",
        )
    ax.set_xlabel("false-alarm budget $b$ (per frame)")
    ax.set_ylabel("frame recall")
    ax.set_xticks(b)
    ax.set_ylim(0.84, 1.005)
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig7_budget.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("fig7_budget ok")


def fig_scatter():
    loso = load("ep_loso_s0.json")
    zv = load("official_zeroshot_val_s0.json")
    zt = load("official_zeroshot_test_s0.json")
    st = load("steelds_diag_a1te.json")
    gh = load("diag_ghat_streams.json")
    assert abs(loso["full_pool_eval"]["data18"]["ap_fused"] - 0.8922) < 1e-3

    pts = []  # (preccam2, dR1, group, label)
    for seq, m in loso["loso"].items():
        pc = gh[seq]["prec_cam2"]["p"]
        if pc is None or not m["prec_p2"]["n"]:
            continue
        pts.append((pc, m["recall_fp1_fused"] - m["recall_fp1_single"], "loso", seq))
    for seq, m in loso["full_pool_eval"].items():
        pts.append(
            (
                gh[seq]["prec_cam2"]["p"],
                m["recall_fp1_fused"] - m["recall_fp1_single"],
                "pilot",
                seq,
            )
        )
    for src in (zv, zt):
        for seq, m in src["per_seq"].items():
            pc = gh[seq]["prec_cam2"]["p"]
            if pc is None:
                continue
            pts.append(
                (pc, m["recall_fp1_fused"] - m["recall_fp1_single"], "heldout", seq)
            )
    sm = st["metrics"]
    pts.append(
        (
            gh["a1te"]["prec_cam2"]["p"],
            sm["recall_fp1_fused"] - sm["recall_fp1_single"],
            "steel",
            "a1te",
        )
    )
    xs = [p[0] for p in pts]
    dys = [p[1] for p in pts]
    rho_all, p_all = spearman(xs, dys)
    tr = [p for p in pts if p[2] in ("heldout", "steel")]
    rho_tr, p_tr = spearman([p[0] for p in tr], [p[1] for p in tr])
    dm = [p for p in pts if p[2] in ("loso", "pilot")]
    rho_dm, p_dm = spearman([p[0] for p in dm], [p[1] for p in dm])
    print(
        f"scatter n={len(pts)} rho_all={rho_all:.3f} (p={p_all:.2e}) "
        f"rho_transplanted={rho_tr:.3f} (p={p_tr:.3g}) "
        f"rho_domain={rho_dm:.3f} (p={p_dm:.3g})"
    )

    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    styles = {
        "loso": (C_OURS, "o", "LOSO held-out sequence (domain-matched fit)"),
        "pilot": (C_GOLD, "D", "pilot headline / secondary streams"),
        "heldout": (C_TERT, "s", "held-out val/test (transplanted, zero-shot)"),
        "steel": (C_REF, "^", "SteelDS natural stream (degenerate geometry)"),
    }
    seen = set()
    for x0, dR1, grp, lab in pts:
        c, mk, labname = styles[grp]
        ax.scatter(
            x0,
            dR1,
            s=22 if grp != "steel" else 34,
            marker=mk,
            facecolor=c if grp != "steel" else "none",
            edgecolor=c,
            linewidth=1.0,
            zorder=3,
            label=labname if grp not in seen else None,
        )
        seen.add(grp)
    ax.axhline(0, color=C_REF, lw=0.6, zorder=1)
    ax.set_xlabel(
        "camera-persistent precision on the stream\n(the deployment-time diagnostic readout)"
    )
    ax.set_ylabel(r"$\Delta$ recall at FP budget 1")
    ax.grid(True, alpha=0.4)
    legend = ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        frameon=False,
        fontsize=5.8,
        handlelength=1.1,
        columnspacing=0.9,
        labelspacing=0.25,
        ncol=2,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig8_scatter.pdf"), bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, "fig8_scatter_points.json"), "w") as fh:
        json.dump(
            {
                "points": pts,
                "spearman_all": [rho_all, p_all],
                "spearman_transplanted": [rho_tr, p_tr],
                "spearman_domain": [rho_dm, p_dm],
            },
            fh,
            indent=1,
        )
    print("fig8_scatter ok")


def fig_calib():
    d = load("eq_calsize_s0.json")
    res = d["results"]
    ks = [1, 2, 4, 8, 15]
    means_r1 = []
    means_ap = []
    spread_r1 = []
    spread_ap = []
    for k in ks:
        rows = res[str(k)]
        r1 = [r["r1_fused"] - r["r1_single"] for r in rows]
        ap = [r["ap_fused"] - r["ap_single"] for r in rows]
        means_r1.append(sum(r1) / len(r1))
        means_ap.append(sum(ap) / len(ap))
        spread_r1.append((min(r1), max(r1)))
        spread_ap.append((min(ap), max(ap)))
    full_ap = res["15"][0]["ap_fused"] - res["15"][0]["ap_single"]
    assert abs(full_ap - 0.0137) < 2e-3

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for k, mr, sp in zip(ks, means_r1, spread_r1):
        ax.plot([k, k], sp, color=C_OURS, lw=0.8, alpha=0.5, zorder=2)
    ax.plot(
        ks,
        means_r1,
        "-o",
        color=C_OURS,
        lw=1.4,
        ms=4,
        label=r"$\Delta$ recall @ FP 1",
        zorder=3,
    )
    for k, ma, sp in zip(ks, means_ap, spread_ap):
        ax.plot([k, k], sp, color=C_NEG, lw=0.8, alpha=0.5, zorder=2)
    ax.plot(
        ks,
        means_ap,
        "-s",
        color=C_NEG,
        lw=1.4,
        ms=3.5,
        label=r"$\Delta$ AP@0.5",
        zorder=3,
    )
    ax.axhline(0, color=C_REF, lw=0.6, zorder=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("fitting-pool size $k$ (sequences)")
    ax.set_ylabel("gain on data18 (points)")
    ax.set_ylim(-0.45, 0.14)
    ax.grid(True, axis="y", alpha=0.5)
    ax.legend(loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig9_calib.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("fig9_calib ok")


if __name__ == "__main__":
    fig_budget()
    fig_scatter()
    fig_calib()
