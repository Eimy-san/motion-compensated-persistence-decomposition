#!/usr/bin/env python3
"""Round-8 Fig. 3 rebuild: three-panel operating-point figure (figure*).

Reviewer round-8 changes:
- taller canvas so panels (b)/(c) breathe;
- +7.8/+2.0 labels as "pp" with white bbox, clear of arrows and curves;
- panel (c): full Headline/Val/Test labels on the arrows, thicker arrows;
- shared legend split into two groups (methods by colour, splits by
  linestyle), two rows, larger type.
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
C_REF = "#4D4D4D"
C_TEXT = "#222222"
C_GRID = "#CCCCCC"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.8,
        "axes.edgecolor": C_TEXT,
        "text.color": C_TEXT,
        "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT,
        "ytick.color": C_TEXT,
    }
)

bc = json.load(open(os.path.join(EP, "froc_headline_s0.json")))["budget_curve"]
froc = json.load(open(os.path.join(EP, "round6_froc_curves.json")))
frozen = json.load(open(os.path.join(EP, "round6_froc.json")))["frozen"]

b = bc["single"]["budgets"]
s = bc["single"]["recall"]
f = bc["fused"]["recall"]
assert abs(s[0] - 0.876) < 5e-3 and abs(f[0] - 0.954) < 5e-3

d18s = froc["data18:single"]
d18f = froc["data18:fused"]
vs = froc["val:single"]
vf = froc["val:fused"]
ts = froc["test:single"]
tf = froc["test:fused"]
for c, pts in ((d18s, 0.8802), (d18f, 0.9008)):
    i = int(np.searchsorted(c["fpf"], 1.0))
    assert abs(c["rec"][i] - pts) < 5e-3

fs = frozen["single@1.0"]
ff = frozen["fused@1.0"]
assert abs(fs["data18"]["fp_per_frame"] - 0.932) < 5e-3
assert abs(ff["data18"]["fp_per_frame"] - 0.456) < 5e-3

fig = plt.figure(figsize=(7.05, 3.05))
axA = fig.add_axes([0.065, 0.34, 0.255, 0.575])
axB = fig.add_axes([0.405, 0.34, 0.245, 0.575])
axC = fig.add_axes([0.735, 0.34, 0.245, 0.575])

# ---- (a) budget sweep ----
axA.plot(b, s, "-", color=C_REF, lw=1.8)
axA.plot(b, f, "-", color=C_OURS, lw=1.8)
axA.set_xlabel("false-alarm budget $b$ (per frame)")
axA.set_ylabel("frame-level recall")
axA.set_xlim(0.4, 10.6)
axA.set_ylim(0.80, 1.005)
axA.set_xticks([1, 2, 3, 4, 5, 7, 10])
axA.grid(True, color=C_GRID, lw=0.5, alpha=0.6)
axA.set_title("(a) budget sweep (data18)", fontsize=9)
for k, lab in ((0, "+7.8 pp"), (1, "+2.0 pp")):
    y0, y1 = s[k] + 0.003, f[k] - 0.003
    axA.annotate(
        "",
        xy=(k + 1, y1),
        xytext=(k + 1, y0),
        arrowprops=dict(arrowstyle="<->", lw=1.1, color=C_TEXT, shrinkA=0, shrinkB=0),
    )
    if k == 0:
        tx, ty, ha, va = 1.45, s[k] - 0.016, "center", "top"
    else:
        tx, ty, ha, va = k + 1, f[k] + 0.014, "center", "bottom"
    axA.text(
        tx,
        ty,
        lab,
        fontsize=7.2,
        color=C_TEXT,
        va=va,
        ha=ha,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        zorder=5,
    )

# ---- (b) FROC ----
STYLES = {"data18": "-", "val": "--", "test": ":"}
for tag, cur, col in (
    ("data18", d18s, C_REF),
    ("data18", d18f, C_OURS),
    ("val", vs, C_REF),
    ("val", vf, C_OURS),
    ("test", ts, C_REF),
    ("test", tf, C_OURS),
):
    fpf = np.asarray(cur["fpf"])
    rec = np.asarray(cur["rec"])
    m = fpf <= 2.0
    axB.plot(
        fpf[m],
        rec[m],
        STYLES[tag],
        color=col,
        lw=1.8 if tag == "data18" else 1.3,
        alpha=1.0 if tag == "data18" else 0.85,
    )
axB.set_xlabel("false alarms per frame")
axB.set_ylabel("recall")
axB.set_xlim(0, 2)
axB.set_ylim(0.60, 0.96)
axB.grid(True, color=C_GRID, lw=0.5, alpha=0.6)
axB.set_title("(b) FROC sweep", fontsize=9)

# ---- (c) frozen threshold ----
pools = [
    ("headline", "data18", "Headline"),
    ("val", "val", "Val"),
    ("test", "test", "Test"),
]
MARK = {"headline": "o", "val": "s", "test": "^"}
LAB_OFF = {"headline": 0.016, "val": 0.016, "test": 0.020}
for label, key, name in pools:
    x1, y1 = fs[key]["fp_per_frame"], fs[key]["recall"]
    x2, y2 = ff[key]["fp_per_frame"], ff[key]["recall"]
    axC.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", lw=1.6, color="#777777", shrinkA=5, shrinkB=5),
        zorder=3,
    )
    axC.plot(x1, y1, MARK[label], color=C_REF, ms=6.5, mew=0.7, mec="white", zorder=4)
    axC.plot(x2, y2, MARK[label], color=C_OURS, ms=6.5, mew=0.7, mec="white", zorder=4)
    mx, my = (x1 + x2) / 2, max(y1, y2)
    axC.text(
        mx,
        my + LAB_OFF[label],
        name,
        fontsize=7.5,
        color="#444444",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
        zorder=5,
    )
axC.set_xlabel("realised false alarms per frame")
axC.set_ylabel("recall")
axC.set_xlim(0.3, 1.3)
axC.set_ylim(0.63, 0.94)
axC.grid(True, color=C_GRID, lw=0.5, alpha=0.6)
axC.set_title("(c) frozen threshold ($\\tau^*$ on data5+11)", fontsize=9)

# ---- shared legend: two groups, two rows, larger type ----
handles_methods = [
    Line2D([], [], color=C_OURS, lw=1.8, label="anchored correction"),
    Line2D([], [], color=C_REF, lw=1.8, label="single frame"),
]
handles_splits = [
    Line2D([], [], color="#888888", lw=1.2, ls="-", label="headline (data18)"),
    Line2D([], [], color="#888888", lw=1.2, ls="--", label="val"),
    Line2D([], [], color="#888888", lw=1.2, ls=":", label="test"),
    Line2D(
        [],
        [],
        color=C_OURS,
        marker="o",
        ls="",
        ms=5.5,
        mew=0.6,
        mec="white",
        label="frozen operating point",
    ),
    Line2D([], [], color="#777777", lw=1.6, ls="-", label="single $\\to$ anchored"),
]
fig.legend(
    handles=handles_methods,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.115),
    ncol=2,
    frameon=False,
    fontsize=7.6,
    handlelength=1.6,
    columnspacing=1.6,
)
fig.legend(
    handles=handles_splits,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.012),
    ncol=5,
    frameon=False,
    fontsize=7.2,
    handlelength=1.6,
    columnspacing=1.0,
)

fig.savefig(os.path.join(OUT, "fig_operating.pdf"))
fig.savefig(os.path.join(OUT, "fig_operating.png"), dpi=220)
print("fig_operating ok")
