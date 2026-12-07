"""Frozen robustness evaluation: perturb val images deterministically, then val.

Writes perturbed JPEG copies (channel-shared Gaussian noise, seeded by image
name + repeat) into per-condition dataset dirs and runs Ultralytics validation
of a given checkpoint on each. No tuning; results are final numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def perturb(src: Path, dst: Path, sigma: float, repeat: int) -> None:
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {src}")
    noise = np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(f"{src.name}|{repeat}".encode()).digest()[:8], "little"
        )
    ).standard_normal(img.shape[:2])
    noise = noise[..., None] * sigma  # shared across channels via broadcast
    out = np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 95])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--val-list", required=True, help="val.txt image names")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--out", required=True, help="results json path")
    args = parser.parse_args()

    names = Path(args.val_list).read_text().split()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")

    conditions = [("clean", 0, 0.0)] + [
        (f"sigma{sigma}_r{r}", r, sigma) for sigma in (5, 10) for r in (1, 2)
    ]

    env_base = os.environ.get("PERTURB_BASE")
    shared = Path(env_base) if env_base else Path("/root/perturbed_val_shared")
    base = shared if shared.exists() else out.parent / "perturbed_val"
    results = {}
    for cond, repeat, sigma in conditions:
        cond_dir = base / cond
        img_dir = cond_dir / "images" / "val"
        lbl_dir = cond_dir / "labels" / "val"
        if not cond_dir.exists():
            img_dir.mkdir(parents=True)
            lbl_dir.mkdir(parents=True)
            for name in names:
                src = images_dir / name
                dst = img_dir / name
                if dst.exists():
                    continue
                perturb(src, dst, sigma, repeat)
                lbl = lbl_dir / (name.rsplit(".", 1)[0] + ".txt")
                if not lbl.exists():
                    src_lbl = labels_dir / (name.rsplit(".", 1)[0] + ".txt")
                    if src_lbl.exists():
                        lbl.write_text(src_lbl.read_text())
            (cond_dir / "data.yaml").write_text(
                f"path: {cond_dir.resolve()}\n"
                "train: images/val\nval: images/val\nnames:\n  0: crack\n"
            )
        model = YOLO(args.weights)
        metrics = model.val(
            data=str(cond_dir / "data.yaml"),
            split="val",
            imgsz=640,
            verbose=False,
            plots=False,
        )
        results[cond] = {
            "AP50": float(metrics.box.map50),
            "AP50_95": float(metrics.box.map),
            "per_class_ap50": {
                name: float(v)
                for name, v in zip(metrics.names.values(), metrics.box.ap50.tolist())
            },
        }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "weights": str(args.weights),
                "conditions": results,
                "note": "frozen evaluation; shared-channel noise; no tuning",
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
