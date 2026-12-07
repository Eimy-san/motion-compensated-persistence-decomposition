"""One-shot automatic label checks; flags issues, removes nothing."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "yolo_train_v1" / "labels" / "train"
OUT = ROOT / "pilot_package" / "label_audit.csv"

rows = []
total_boxes = 0
for label_path in sorted(LABELS.glob("*.txt")):
    boxes = []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            rows.append([label_path.name, "malformed_line", " ".join(parts[:5])])
            continue
        cls, cx, cy, w, h = parts[0], *(float(p) for p in parts[1:])
        total_boxes += 1
        stem = label_path.stem
        # native resolution from inventory: 1080p vs 4k affects pixel size only
        if w <= 0 or h <= 0 or cx < 0 or cx > 1 or cy < 0 or cy > 1:
            rows.append([stem, "invalid_coords", line])
            continue
        boxes.append((cx, cy, w, h))
    for i, (cx, cy, w, h) in enumerate(boxes):
        if w * 3840 <= 4 or h * 2160 <= 4:  # conservative small-box flag
            rows.append([label_path.stem, "tiny_box_le4px", f"box{i}:{w:.6f},{h:.6f}"])
        if w * h > 0.40:
            rows.append(
                [label_path.stem, "extreme_area_gt40pct", f"box{i}:{w * h:.3f}"]
            )
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ax1, ay1, ax2, ay2 = (
                boxes[i][0] - boxes[i][2] / 2,
                boxes[i][1] - boxes[i][3] / 2,
                boxes[i][0] + boxes[i][2] / 2,
                boxes[i][1] + boxes[i][3] / 2,
            )
            bx1, by1, bx2, by2 = (
                boxes[j][0] - boxes[j][2] / 2,
                boxes[j][1] - boxes[j][3] / 2,
                boxes[j][0] + boxes[j][2] / 2,
                boxes[j][1] + boxes[j][3] / 2,
            )
            iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            ih = max(0.0, min(ay2, by2) - max(ay1, by1))
            inter = iw * ih
            union = boxes[i][2] * boxes[i][3] + boxes[j][2] * boxes[j][3] - inter
            if union > 0 and inter / union > 0.9:
                rows.append([label_path.stem, "duplicate_box_iou_gt09", f"{i},{j}"])

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["file", "issue", "detail"])
    writer.writerows(rows)
print(f"boxes={total_boxes} flags={len(rows)} -> {OUT}")
