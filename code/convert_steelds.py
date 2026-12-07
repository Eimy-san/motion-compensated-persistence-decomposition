"""SteelDS a1 parquet -> YOLO-format frames and labels (NEW DIRECTION protocol).

Reads the mirrored parquet shards, writes PNG frames and YOLO detection
labels (bbox = polygon envelope), skipping unlabelled frames for training
but keeping all frames for temporal sequences. Frame naming keeps the
original order so temporal adjacency is preserved.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="a1")
    ap.add_argument("--delete-shard", action="store_true")
    ap.add_argument("--jpeg", type=int, default=90)
    args = ap.parse_args()

    root = Path(args.parquet_dir) / args.config
    out = Path(args.out)
    img_dir = out / "images" / "all"
    lbl_dir = out / "labels" / "all"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"frames": 0, "labelled": 0, "objects": 0}
    idx = 0
    for split in ("train", "val", "test"):
        shard_dir = root / split
        if not shard_dir.exists():
            continue
        for shard in sorted(shard_dir.glob("*.parquet")):
            table = pq.read_table(shard)
            cols = table.column_names
            img_col = "image" if "image" in cols else cols[0]
            lbl_col = "yolo_label" if "yolo_label" in cols else None
            images = table.column(img_col).to_pylist()
            labels = (
                table.column(lbl_col).to_pylist() if lbl_col else [None] * len(images)
            )
            print(f"shard {shard.name}: {len(images)} rows", flush=True)
            processed_rows = len(images)
            for i, (img, lbl) in enumerate(zip(images, labels)):
                data = img["bytes"] if isinstance(img, dict) else img
                name = f"{args.config}_{idx:06d}"
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im.save(img_dir / f"{name}.jpg", quality=args.jpeg)
                n_obj = 0
                if lbl:
                    (lbl_dir / f"{name}.txt").write_text(lbl)
                    n_obj = len([l for l in lbl.splitlines() if l.strip()])
                    manifest["labelled"] += 1
                    manifest["objects"] += n_obj
                manifest["frames"] += 1
                idx += 1
            if args.delete_shard:
                shard.unlink()
    (out / "convert_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
