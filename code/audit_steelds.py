"""SteelDS a1 data audit (read-only, pre-protocol)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

root = Path("/root/steelds_frames")
lbl_dir = root / "labels" / "all"
img_dir = root / "images" / "all"

names = sorted(p.stem for p in img_dir.glob("*.jpg"))
n_total = len(names)
# split boundaries follow dataset order: train (3831), val (907), test (956)
splits = {"train": names[:3831], "val": names[3831:4738], "test": names[4738:]}

stats = {}
for split, seq in splits.items():
    n_lbl = 0
    n_obj = 0
    n_cls = Counter()
    areas = []
    wh = []
    for nm in seq:
        f = lbl_dir / f"{nm}.txt"
        if not f.exists():
            continue
        lines = [l for l in f.read_text().splitlines() if l.strip()]
        if not lines:
            continue
        n_lbl += 1
        for line in lines:
            parts = line.split()
            cls = int(parts[0])
            pts = np.array(parts[1:], dtype=float).reshape(-1, 2)
            n_cls[cls] += 1
            n_obj += 1
            w = pts[:, 0].max() - pts[:, 0].min()
            h = pts[:, 1].max() - pts[:, 1].min()
            areas.append(w * h)
            wh.append((w, h))
    areas = np.array(areas)
    wh = np.array(wh)
    stats[split] = {
        "frames": len(seq),
        "labelled_frames": n_lbl,
        "objects": n_obj,
        "classes": dict(n_cls),
        "area_frac_median": float(np.median(areas)) if len(areas) else None,
        "area_frac_q10": float(np.quantile(areas, 0.10)) if len(areas) else None,
        "w_median_px": float(np.median(wh[:, 0]) * 3840) if len(wh) else None,
        "h_median_px": float(np.median(wh[:, 1]) * 2160) if len(wh) else None,
    }

# consecutive-frame sample gap check on test split (first 12 labelled gaps)
gaps = []
test_seq = splits["test"]
for i in range(1, min(len(test_seq), 12)):
    a = (img_dir / f"{test_seq[i - 1]}.jpg").stat().st_mtime
    gaps.append(test_seq[i - 1])

out = {"stats": stats, "n_total": n_total, "first_test": test_seq[:3]}
Path("/root/steelds_audit.json").write_text(json.dumps(out, indent=2))
print(json.dumps(stats, indent=2))
