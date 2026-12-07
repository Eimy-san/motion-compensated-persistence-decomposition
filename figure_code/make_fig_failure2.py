#!/usr/bin/env python3
"""Round-8 Fig. 12 rebuild (reviewer redesign).

Two cases x three columns: full frame | single-frame crop | corrected
crop. Unified with Fig. 9's semantics: one candidate = one geometry in
both arms (only score and threshold status change); orange = single arm,
teal = corrected arm, solid = kept at 0.25, dashed = dropped; ground
truth blue dashed; zoom region magenta corner brackets; every status-flip
candidate labelled A/B; each crop column shows that arm's own score
# only (single frame: raw score; corrected: corrected score). Both crop
# rows share the same
1.5:1 aspect so the columns align across rows.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle, Polygon
from PIL import Image

HERE = Path(__file__).resolve().parent
FRAMES = (
    HERE.parent
    / "research_belt_train_v1_20261128"
    / "pilot_runs_local"
    / "failure_frames"
)
BOXES = json.load(open(FRAMES / "failure_boxes.json"))
OUT = HERE / "figs" / "fig12_failure.pdf"

C_SINGLE = "#D95F02"  # orange: single-frame arm (matches Fig. 9)
C_CORR = "#1B9E77"  # teal: corrected arm
C_GT = "#2171B5"  # blue dashed: ground truth (matches Fig. 9)
C_ROI = "#C51B8A"  # magenta: zoom region

GT = {
    27: [
        [(1727, 46), (1737, 8), (1748, 206), (1758, 356), (1730, 356), (1727, 208)],
        [(1951, 51), (1986, 46), (1975, 0), (1939, 0)],
    ],
    36: [
        [
            (2210, 1458),
            (2267, 1439),
            (2341, 1873),
            (2315, 2077),
            (2265, 2077),
            (2292, 1894),
        ],
    ],
}

# (frame id, crop window (x0, y0, x1, y1)) — both crops 1200x800 (1.5:1)
CASES = [
    {"fid": 27, "crop": (1580, 0, 2940, 907)},
    {"fid": 36, "crop": (1900, 1253, 3260, 2160)},
]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "pdf.fonttype": 42,
    }
)

fig = plt.figure(figsize=(7.05, 4.35), dpi=300)
gs = gridspec.GridSpec(
    2,
    3,
    figure=fig,
    height_ratios=[1.0, 1.0],
    wspace=0.04,
    hspace=0.16,
)
axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)])


def draw_roi(ax, bx, color=C_ROI, lw=2.0, frac=0.22):
    x1_, y1_, x2_, y2_ = bx
    L = frac * min(x2_ - x1_, y2_ - y1_)
    for px, py, dx, dy in (
        (x1_, y1_, +1, +1),
        (x2_, y1_, -1, +1),
        (x1_, y2_, +1, -1),
        (x2_, y2_, -1, -1),
    ):
        ax.plot(
            [px, px + dx * L],
            [py, py],
            color=color,
            lw=lw,
            ls=(0, (1.5, 1.2)),
            solid_capstyle="round",
        )
        ax.plot(
            [px, px],
            [py, py + dy * L],
            color=color,
            lw=lw,
            ls=(0, (1.5, 1.2)),
            solid_capstyle="round",
        )


def draw_status(ax, bx, color, kept, lw):
    w_, h_ = bx[2] - bx[0], bx[3] - bx[1]
    style = (0, (5, 3)) if kept is False else "-"
    ax.add_patch(
        Rectangle(bx[:2], w_, h_, fill=False, ec=color, lw=lw, ls=style, zorder=6)
    )


def label_pos(flips, crop, slot):
    """Score labels to the right of the pair, stacked vertically."""
    xr = max(c["box"][2] for c in flips) - crop[0]
    yt = min(c["box"][1] for c in flips) - crop[1]
    return xr + 16, yt + 8 + slot * 74, "top"


for row, case in enumerate(CASES):
    fid = case["fid"]
    im_full = Image.open(FRAMES / f"data26_{fid:05d}.jpg")
    cands = BOXES[str(fid)]
    x0, y0, x1_, y1_ = case["crop"]

    # the two candidates of interest: the largest-score-shift candidate and
    # its nearest overlapping neighbour (the duplicate pair the case is about)
    anchor = max(cands, key=lambda c: abs(c["fused"] - c["single"]))
    ax0, ay0, ax1_, ay1_ = anchor["box"]

    def overlaps(c):
        bx = c["box"]
        ix = max(0, min(ax1_, bx[2]) - max(ax0, bx[0]))
        iy = max(0, min(ay1_, bx[3]) - max(ay0, bx[1]))
        return ix > 0 and iy > 0

    flips = [anchor] + [c for c in cands if c is not anchor and overlaps(c)]
    flips.sort(key=lambda c: abs(c["fused"] - c["single"]), reverse=True)
    flips = flips[:2]
    letters = "ABCDEFGH"

    # ---- column 1: full frame ----
    ax = axes[row, 0]
    ax.imshow(im_full)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    for poly in GT[fid]:
        ax.add_patch(Polygon(poly, closed=True, fill=False, ec=C_GT, ls="--", lw=1.2))
    draw_roi(ax, (x0, y0, x1_, y1_))
    ax.set_title(f"full frame (frame {fid})", fontsize=9.5, pad=4)

    # ---- columns 2/3: crops ----
    im_crop = im_full.crop((x0, y0, x1_, y1_))
    for col, arm in ((1, "single"), (2, "fused")):
        ax = axes[row, col]
        ax.imshow(im_crop)
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        for poly in GT[fid]:
            poly_c = [(px - x0, py - y0) for px, py in poly]
            ax.add_patch(Polygon(poly_c, closed=True, fill=False, ec="white", lw=1.4))
            ax.add_patch(
                Polygon(poly_c, closed=True, fill=False, ec=C_GT, ls="--", lw=1.5)
            )
        for slot, c in enumerate(flips):
            bx = [
                c["box"][0] - x0,
                c["box"][1] - y0,
                c["box"][2] - x0,
                c["box"][3] - y0,
            ]
            single_kept = c["single"] >= 0.25
            corr_kept = c["fused"] >= 0.25
            if arm == "single":
                kept = single_kept
                colr = C_SINGLE
            else:
                kept = corr_kept
                colr = C_CORR
            ax.add_patch(
                Rectangle(
                    bx[:2],
                    bx[2] - bx[0],
                    bx[3] - bx[1],
                    fill=False,
                    ec="white",
                    lw=1.4,
                    zorder=5,
                )
            )
            draw_status(ax, bx, colr, kept, 2.6 if kept else 2.0)
            lx, ly, va = label_pos(flips, (x0, y0, x1_, y1_), slot)
            score = c["single"] if arm == "single" else c["fused"]
            lbl = f"{letters[slot]}  {score:.3f}"
            ax.text(
                lx,
                ly,
                lbl,
                ha="left",
                va=va,
                fontsize=9,
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#999999", lw=0.5),
                zorder=9,
            )
        ax.set_title(
            "single frame" if arm == "single" else "corrected", fontsize=9.5, pad=4
        )

handles = [
    plt.Line2D([], [], color=C_GT, lw=1.6, ls="--", label="ground truth"),
    plt.Line2D([], [], color=C_SINGLE, lw=2.6, label="single arm, kept"),
    plt.Line2D(
        [], [], color=C_SINGLE, lw=2.0, ls=(0, (5, 3)), label="single arm, dropped"
    ),
    plt.Line2D([], [], color=C_CORR, lw=2.6, label="corrected arm, kept"),
    plt.Line2D(
        [], [], color=C_CORR, lw=2.0, ls=(0, (5, 3)), label="corrected arm, dropped"
    ),
]
fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.005),
    ncol=3,
    frameon=False,
    fontsize=9,
    handlelength=1.9,
    columnspacing=1.2,
)

gs.update(left=0.01, right=0.99, top=0.93, bottom=0.125, wspace=0.04, hspace=0.16)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(HERE / "figs" / "fig12_failure.png", dpi=200, bbox_inches="tight")
print("wrote", OUT)
