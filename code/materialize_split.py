"""Materialize the predeclared train/val split as symlinked YOLO dirs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def link_all(src_dir: Path, dst_dir: Path, names: list[str]) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in names:
        src = src_dir / name
        dst = dst_dir / name
        if not src.is_file():
            raise SystemExit(f"missing source {src}")
        if dst.exists() or dst.is_symlink():
            raise SystemExit(f"refusing to overwrite existing {dst}")
        dst.symlink_to(src.resolve())
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="yolo_train_v1 dir")
    parser.add_argument("--split", required=True, help="dir with train.txt/val.txt")
    parser.add_argument("--out", required=True, help="output dataset dir")
    args = parser.parse_args()

    dataset = Path(args.dataset).resolve()
    split = Path(args.split)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing {out}")

    manifest = {}
    for kind in ("images", "labels"):
        for part in ("train", "val"):
            names = (split / f"{part}.txt").read_text().split()
            if kind == "labels":
                names = [n.rsplit(".", 1)[0] + ".txt" for n in names]
            manifest[f"{kind}/{part}"] = link_all(
                dataset / kind / "train", out / kind / part, names
            )

    yaml_text = (
        "# BeltCrack9kd volume-1 pilot split (NON-OFFICIAL, predeclared)\n"
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: crack\n"
    )
    (out / "data.yaml").write_text(yaml_text)
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
