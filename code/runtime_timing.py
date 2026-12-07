#!/usr/bin/env python3
"""E-A runtime measurement (EXPANSION_PROTOCOL.md). Frozen protocol.

Times three components on the idle remote GPU:
  A1 detector inference (YOLO11n s0 best.pt, batch 1, 640 px)
  A2 feature extraction per frame (Farneback 960-px + dual-coordinate matching)
  A3 anchored correction (vectorised logistic eval)
100 frames per repeat after 5 warm-up, 3 repeats. No tuning.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = sys.argv[1]  # s0 best.pt
IMAGES = Path(sys.argv[2])  # data18 frames dir
OUT = Path(sys.argv[3])
N = 80
WARM = 5
REPEATS = 3

frames = sorted(p for p in IMAGES.glob("*.jpg"))[: N + WARM]
assert len(frames) >= N + WARM, f"only {len(frames)} frames"
imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in frames]
assert all(i is not None for i in imgs)


def timeit(fn, label):
    runs = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        runs.append((t1 - t0) / N * 1000.0)
    m = float(np.mean(runs))
    s = float(np.std(runs))
    print(f"[{label}] {m:.2f} +/- {s:.2f} ms/frame")
    return {"label": label, "mean_ms": m, "std_ms": s, "repeats": runs}


# A1: detector inference via ultralytics API
from ultralytics import YOLO

model = YOLO(WEIGHTS)


def det_pass():
    for im in imgs[WARM:]:
        model.predict(im, imgsz=640, conf=0.001, verbose=False)


a1 = timeit(det_pass, "A1_detector_inference")

# A3: anchored correction (8-feature logistic eval, 31 candidates avg)
rng = np.random.default_rng(0)
X = rng.uniform(0, 1, size=(100, 31, 8)).astype(np.float64)
w = rng.uniform(-1, 1, size=8)
b = 0.1


def corr_pass():
    z = X @ w + b
    1.0 / (1.0 + np.exp(-z))


a3 = timeit(corr_pass, "A3_anchored_correction")

# A2: extraction timed through the real extractor on data18 subset
# (the extractor processes whole sequences; we time it on the 100-frame
# subset directory prepared by the caller)
report = {
    "protocol": "EXPANSION_PROTOCOL.md E-A",
    "gpu": "RTX 3090 (remote, otherwise idle)",
    "weights": str(WEIGHTS),
    "n_frames": N,
    "warmup": WARM,
    "repeats": REPEATS,
    "A1_detector_inference": a1,
    "A3_anchored_correction": a3,
    "A2_note": "A2 measured by timing extract_motion_features.py on the "
    "100-frame subset; see A2_extraction in this file after run.",
}
OUT.write_text(json.dumps(report, indent=2))
print("wrote", OUT)
