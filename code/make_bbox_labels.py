"""Convert SteelDS polygon labels to bbox labels with class remap (protocol S1.1)."""

from __future__ import annotations

import json
from pathlib import Path

root = Path("/root/steelds_frames")
src = root / "labels" / "all"
dst = root / "labels_bbox" / "all"
dst.mkdir(parents=True, exist_ok=True)

remap = {1: 0, 2: 1}
n_obj = 0
n_files = 0
for f in src.glob("*.txt"):
    out_lines = []
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        cls = remap[int(parts[0])]
        pts = [float(v) for v in parts[1:]]
        xs = pts[0::2]
        ys = pts[1::2]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = x1 - x0, y1 - y0
        out_lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        n_obj += 1
    (dst / f.name).write_text("\n".join(out_lines) + ("\n" if out_lines else ""))
    n_files += 1

print(json.dumps({"files": n_files, "objects": n_obj}))
