#!/usr/bin/env python3
"""Round-8 Fig. 10 rebuild: two-panel diagnostic figure (figure*).

Reviewer round-8 changes:
- statistics move into the panel subtitles (p/n live in the caption);
- both panels widened to use the double-column spread;
- data27/data19/a1te labels placed clear of points;
- larger tick/axis/legend type.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = os.path.expanduser("~/Documents/ScienceGuru Edu/智能制造-1")
EP = os.path.join(ROOT, "research_belt_train_v1_20261128/pilot_runs_local/ep_v1")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")

C_OURS = "#1B9E77"
C_TERT = "#7570B3"
C_REF = "#4D4D4D"
C_GOLD = "#E6AB02"
C_TEXT = "#222222"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "axes.edgecolor": C_TEXT,
        "text.color": C_TEXT,
        "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT,
        "ytick.color": C_TEXT,
    }
)

d = json.load(open(os.path.join(EP, "round6_scatter.json")))
rho_all = d["all"]["rho"]
p_all = d["all"]["p"]
rho_tr = d["transplanted"]["rho"]
assert abs(rho_all + 0.5782) < 5e-4 and d["all"]["n"] == 28
assert abs(rho_tr + 0.7909) < 5e-4 and d["transplanted"]["n"] == 11

pts = []
for p in d["points"]:
    tag = p["tag"]
    if tag.startswith("loso:"):
        grp, seq = "loso", tag[5:]
    elif tag.startswith("pool:"):
        grp, seq = "pilot", tag[5:]
    elif tag.startswith(("val:", "test:")):
        grp, seq = "heldout", tag.split(":", 1)[1]
    elif tag.startswith("steelds:"):
        grp, seq = "steel", tag[8:]
    else:
        raise AssertionError(tag)
    pts.append((p["x"], p["y"], grp, seq))
assert len(pts) == 28

probe = json.load(open(os.path.join(EP, "round6_probe.json")))
prho = probe["spearman_probe_vs_gain_r1"]
assert (
    abs(prho["rho"] + 0.60) < 5e-3 and abs(prho["p"] - 0.051) < 5e-3 and prho["n"] == 11
)
ppts = sorted(
    (v["probe_prec_cam2"], v["gain_rest_r1"], k) for k, v in probe["per_stream"].items()
)
assert len(ppts) == 11 and abs(ppts[0][0] - 0.448) < 5e-3

fig = plt.figure(figsize=(7.05, 2.9))
axA = fig.add_axes([0.075, 0.235, 0.395, 0.66])
axB = fig.add_axes([0.565, 0.235, 0.38, 0.66])

styles = {
    "loso": (C_OURS, "o"),
    "pilot": (C_GOLD, "D"),
    "heldout": (C_TERT, "s"),
    "steel": (C_REF, "^"),
}
for x0, dR1, grp, lab in pts:
    c, mk = styles[grp]
    filled = grp != "steel"
    axA.scatter(
        x0,
        dR1,
        s=34 if filled else 50,
        marker=mk,
        facecolor=c if filled else "none",
        edgecolor=c,
        linewidth=1.2,
        zorder=3,
    )
marks = {
    "data27": (-14, 2),
    "a1te": (2, -17),
    "data18": (7, 6),
    "data1": (-32, 7),
}
for x0, dR1, grp, lab in pts:
    if lab in marks:
        axA.annotate(
            lab,
            (x0, dR1),
            xytext=marks[lab],
            textcoords="offset points",
            fontsize=7.5,
            color=C_TEXT,
            zorder=5,
            ha="right" if lab == "data27" else ("center" if lab == "a1te" else "left"),
        )
axA.axhline(0, color=C_REF, lw=0.9, ls="--", zorder=2)
axA.set_xlabel("camera-persistent precision of the stream")
axA.set_ylabel(r"$\Delta$ recall at FP budget 1")
axA.set_xlim(-0.04, 1.06)
axA.set_ylim(-0.10, 0.30)
axA.set_yticks([0, 0.10, 0.20, 0.30])
axA.grid(True, alpha=0.35)
axA.set_title(
    "(a) Retrospective association \u2014 $\\rho = -0.58$",
    fontsize=9,
    pad=6,
)

for x0, y0, lab in ppts:
    axB.scatter(
        x0,
        y0,
        s=34,
        marker="o",
        facecolor=C_TERT,
        edgecolor=C_TERT,
        linewidth=1.0,
        zorder=3,
    )
axB.axhline(0, color=C_REF, lw=0.9, ls="--", zorder=2)
axB.set_xlabel("camera-persistent precision in the probe slice")
axB.set_ylabel(r"$\Delta$ recall at FP budget 1")
axB.set_xlim(0.38, 1.04)
axB.set_ylim(-0.06, 0.28)
axB.annotate(
    "data27",
    (0.448, 0.2349),
    xytext=(9, -3),
    textcoords="offset points",
    fontsize=7.5,
    color=C_TEXT,
)
axB.annotate(
    "data19",
    (0.965, 0.0099),
    xytext=(-3, -15),
    textcoords="offset points",
    fontsize=7.5,
    color=C_TEXT,
    ha="right",
)
axB.grid(True, alpha=0.35)
axB.set_title(
    "(b) Temporally held-out probe \u2014 $\\rho = -0.60$",
    fontsize=9,
    pad=6,
)

handles = [
    Line2D([], [], color=C_OURS, marker="o", ls="", ms=6.5, label="LOSO (domain fit)"),
    Line2D([], [], color=C_GOLD, marker="D", ls="", ms=6.5, label="pilot streams"),
    Line2D(
        [], [], color=C_TERT, marker="s", ls="", ms=6.5, label="val/test (zero-shot)"
    ),
    Line2D(
        [],
        [],
        color=C_REF,
        marker="^",
        ls="",
        ms=7.5,
        mfc="none",
        mew=1.2,
        label="SteelDS (degenerate)",
    ),
    Line2D(
        [], [], color=C_TERT, marker="o", ls="", ms=6.5, label="probe slice (panel b)"
    ),
]
fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.005),
    ncol=5,
    frameon=False,
    fontsize=7.8,
    handlelength=1.0,
    columnspacing=1.1,
    labelspacing=0.3,
)

fig.savefig(os.path.join(OUT, "fig_scatter2.pdf"))
fig.savefig(os.path.join(OUT, "fig_scatter2.png"), dpi=220)
print("fig_scatter2 ok")
