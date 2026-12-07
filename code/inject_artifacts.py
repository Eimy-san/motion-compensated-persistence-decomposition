"""Artifact-injection for SteelDS a2 pilot (INJECTION_PROTOCOL, frozen spec).

Overlays static burned-in-style patches at fixed locations, deterministic.
Frames 0-249: artifact locations set A (calibration half).
Frames 250-499: artifact locations set B (headline half).
Same artifact style in both halves; different locations so calibration
cannot memorize position. Original frames are NOT modified.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# locations as (cx, cy, w, h) fractions of frame
LOCS_A = [
    (0.12, 0.20, 0.055, 0.10),
    (0.62, 0.72, 0.05, 0.09),
    (0.85, 0.30, 0.045, 0.08),
]
LOCS_B = [
    (0.30, 0.25, 0.055, 0.10),
    (0.50, 0.60, 0.05, 0.09),
    (0.75, 0.80, 0.045, 0.08),
]


def draw_patch(
    im: Image.Image, cx: float, cy: float, w: float, h: float, rng: np.ndarray
) -> None:
    W, H = im.size
    pw, ph = int(w * W), int(h * H)
    x0, y0 = int(cx * W - pw / 2), int(cy * H - ph / 2)
    d = ImageDraw.Draw(im)
    base = tuple(int(v) for v in rng[0])
    d.rectangle([x0, y0, x0 + pw, y0 + ph], fill=base, outline=(255, 255, 255), width=6)
    # text-like bars inside (burned-in HUD look)
    for r in range(6):
        by = y0 + int(ph * (0.12 + 0.14 * r))
        bw = int(pw * (0.3 + 0.6 * float(rng[r + 1][0])))
        d.rectangle(
            [x0 + int(pw * 0.1), by, x0 + int(pw * 0.1) + bw, by + max(4, ph // 24)],
            fill=tuple(int(v) for v in rng[r + 1]),
        )
    d.ellipse(
        [x0 + pw // 2 - 8, y0 + ph // 2 - 8, x0 + pw // 2 + 8, y0 + ph // 2 + 8],
        fill=(255, 255, 255),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rng = np.random.RandomState(20261204)
    src = Path(args.frames_dir)
    dst = Path(args.out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for img_path in sorted(src.glob("*.jpg")):
        fid = int(img_path.stem.split("_")[1])
        im = Image.open(img_path).convert("RGB")
        locs = LOCS_A if fid < 250 else LOCS_B
        for cx, cy, w, h in locs:
            draw_patch(im, cx, cy, w, h, rng.randint(0, 255, (8, 3)))
        im.save(dst / img_path.name, quality=90)
        n += 1
    print(f"injected {n} frames")


if __name__ == "__main__":
    main()
