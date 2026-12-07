#!/usr/bin/env python3
"""Render fig6_qualitative.pdf — round-8 reviewer redesign.

Three columns (two suppressed FPs, one recovered TP), full frame on top,
zoom below. Annotation semantics (unified with Fig. 12):
- one candidate = one geometry: its box is drawn at identical coordinates
  in both arms; only stroke style changes with the arm's threshold status;
- ground truth: blue dashed;
- single arm: orange, solid when kept (score >= 0.25), dashed when dropped;
- corrected arm: teal, solid when kept, dashed when dropped;
- candidates whose threshold status changed between the arms are drawn
  and labelled Candidate A / B with both scores; the ROI is magenta dotted.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.image as mpimg

ROOT = Path(__file__).resolve().parent
SEL = Path(
    "/Users/jingzeli/Documents/ScienceGuru Edu/智能制造-1/"
    "research_belt_train_v1_20261128/pilot_runs_local/expansion_v1/"
    "qualitative_selection.json"
)
FRAMES = SEL.parent / "qual_frames"
OUT = ROOT / "figs" / "fig6_qualitative.pdf"

GT_C = "#2171B5"  # blue dashed: ground truth (matches Fig. 12)
SINGLE_C = "#D95F02"  # orange: single-frame arm
CORR_C = "#1B9E77"  # teal: corrected arm
ROI_C = "#C51B8A"  # magenta dotted: zoom region

sel = json.loads(SEL.read_text())
assert sel["protocol"].startswith("EXPANSION_PROTOCOL.md E-D")
cols = sel["selected"]
assert len(cols) == 3

plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8,
    }
)

fig, axes = plt.subplots(
    2, 3, figsize=(7.05, 4.5), gridspec_kw={"height_ratios": [1.0, 1.15]}
)
W, H = 1920, 1080

gt_cache = {}


def gt_boxes(name):
    if name not in gt_cache:
        p = FRAMES / (name + ".txt")
        boxes = []
        if p.exists():
            for line in p.read_text().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cx, cy, w_, h_ = (float(v) for v in parts[1:])
                boxes.append([(cx - w_ / 2) * W, (cy - h_ / 2) * H, w_ * W, h_ * H])
        gt_cache[name] = boxes
    return gt_cache[name]


def draw_roi(ax, bx, color=ROI_C, lw=2.2, frac=0.22):
    """Corner-bracket zoom marker: stays visible when a side hits the frame edge."""
    x1_, y1_, x2_, y2_ = bx
    x2_ = min(x2_, W - 14)
    y2_ = min(y2_, H - 14)
    x1_ = max(x1_, 14)
    y1_ = max(y1_, 14)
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


for j, col in enumerate(cols):
    im = mpimg.imread(FRAMES / col["file"])
    cands = col["cands"]
    if j < 2:
        key = max(
            cands,
            key=lambda c: (
                (c["label"] == 0 and c["cam_persist2"] == 2) * (c["own"] - c["corr"])
            ),
        )
        sub = "FP suppressed"
    else:
        key = max(cands, key=lambda c: (c["label"] == 1) * (c["corr"] - c["own"]))
        sub = "TP recovered"
    crop = key["box"]
    x1, y1, x2, y2 = crop

    # candidates whose threshold status flips between the arms, in the crop
    flips = [
        c
        for c in cands
        if ((c["own"] >= 0.25) != (c["corr"] >= 0.25))
        and not (
            c["box"][2] < x1 - 260
            or c["box"][0] > x2 + 260
            or c["box"][3] < y1 - 260
            or c["box"][1] > y2 + 260
        )
    ]
    # order: key candidate first, then by |own-corr| descending
    flips.sort(key=lambda c: c is not key, reverse=False)
    flips = [key] + [c for c in flips if c is not key][:2]
    id_of = {id(c): letter for letter, c in zip("ABC", flips)}

    # ---- top: full frame ----
    ax = axes[0, j]
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    for gx, gy, gw, gh in gt_boxes(col["name"]):
        ax.add_patch(Rectangle((gx, gy), gw, gh, fill=False, ec=GT_C, ls="--", lw=1.4))
    draw_roi(ax, crop)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_title(f"{col['name'].replace('_', ' ')}  ({sub})", fontsize=10, pad=4)

    # ---- bottom: zoom ----
    ax = axes[1, j]
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    # adaptive pad; expand asymmetrically so EVERY labelled box fits inside
    bw = max((c["box"][2] - c["box"][0]) for c in flips)
    bh = max((c["box"][3] - c["box"][1]) for c in flips)
    pad = max(320, int(0.85 * bw) + 90, int(0.85 * bh) + 90)
    cxm, cym = (x1 + x2) / 2, (y1 + y2) / 2
    fx1 = min(c["box"][0] for c in flips)
    fx2 = max(c["box"][2] for c in flips)
    fy1 = min(c["box"][1] for c in flips)
    fy2 = max(c["box"][3] for c in flips)
    cx1 = max(0, min(cxm - pad, x1 - 140, fx1 - 150))
    cx2 = min(W, max(cxm + pad, x2 + 140, fx2 + 150))
    cy1 = max(0, min(cym - pad, y1 - 140, fy1 - 150))
    cy2 = min(H, max(cym + pad, y2 + 140, fy2 + 150))
    ax.set_xlim(cx1, cx2)
    ax.set_ylim(cy2, cy1)
    for gx, gy, gw, gh in gt_boxes(col["name"]):
        ax.add_patch(Rectangle((gx, gy), gw, gh, fill=False, ec=GT_C, ls="--", lw=1.5))
    for c in flips:
        bx = c["box"]
        single_kept = c["own"] >= 0.25
        corr_kept = c["corr"] >= 0.25
        # dropped arm first (dashed, under), kept arm second (solid, over)
        if single_kept:
            draw_status(ax, bx, CORR_C, corr_kept, 2.0)
            draw_status(ax, bx, SINGLE_C, single_kept, 3.0)
        else:
            draw_status(ax, bx, SINGLE_C, single_kept, 2.0)
            draw_status(ax, bx, CORR_C, corr_kept, 3.0)
        letter = id_of[id(c)]
        lbl = f"{letter}  {c['own']:.3f} $\\to$ {c['corr']:.3f}"
        tx, ty = bx[0], bx[1]
        ax.text(
            tx,
            ty - 24,
            lbl,
            ha="left",
            va="bottom",
            fontsize=9,
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#999999", lw=0.5),
            zorder=8,
        )

fig.tight_layout(w_pad=0.6, h_pad=-0.2, rect=(0, 0.075, 1, 1))
from matplotlib.lines import Line2D

handles = [
    Line2D([], [], color=GT_C, ls="--", lw=1.6, label="ground truth"),
    Line2D([], [], color=SINGLE_C, ls="-", lw=2.2, label="single arm, kept"),
    Line2D([], [], color=SINGLE_C, ls=(0, (5, 3)), lw=2.2, label="single arm, dropped"),
    Line2D([], [], color=CORR_C, ls="-", lw=2.8, label="corrected arm, kept"),
    Line2D(
        [], [], color=CORR_C, ls=(0, (5, 3)), lw=2.8, label="corrected arm, dropped"
    ),
    Line2D([], [], color=ROI_C, ls=(0, (1.5, 1.5)), lw=2.0, label="zoom region"),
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
fig.savefig(OUT, bbox_inches="tight", dpi=300)
fig.savefig(
    ROOT / "figs" / "fig6_qualitative.png",
    bbox_inches="tight",
    dpi=200,
)
print("wrote", OUT)
