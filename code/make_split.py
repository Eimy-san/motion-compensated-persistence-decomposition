"""Build the predeclared group-disjoint train/val split by sequence prefix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

VAL_SEQUENCES = ("data18", "data5", "data11")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="yolo_train_v1 dir")
    parser.add_argument("--out", required=True, help="output dir for split files")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    images = sorted((dataset / "images" / "train").glob("*.jpg"))
    if not images:
        raise SystemExit(f"no images under {dataset}/images/train")

    split: dict[str, list[str]] = {"train": [], "val": []}
    per_seq: dict[str, int] = {}
    for img in images:
        stem = img.stem
        seq = stem.rsplit("_", 1)[0]
        if seq not in VAL_SEQUENCES:
            split["train"].append(img.name)
        else:
            split["val"].append(img.name)
        per_seq[seq] = per_seq.get(seq, 0) + 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, files in split.items():
        (out / f"{name}.txt").write_text("\n".join(files) + "\n")
    meta = {
        "val_sequences": list(VAL_SEQUENCES),
        "counts": {k: len(v) for k, v in split.items()},
        "per_sequence": per_seq,
        "rule": "sequence-prefix group-disjoint split, predeclared in PROTOCOL.md",
    }
    (out / "split_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
