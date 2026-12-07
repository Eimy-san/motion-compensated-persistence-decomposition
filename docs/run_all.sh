#!/usr/bin/env bash
# BeltCrack9kd pilot: full predeclared pipeline for a CUDA machine.
# Usage: bash run_all.sh  (from the extracted package root)
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
DATA_DIR=${DATA_DIR:-yolo_train_v1}
RUNS=${RUNS:-pilot_runs}
WEIGHTS=${WEIGHTS:-yolo11n.pt}

echo "== 1. materialize split =="
$PY scripts/materialize_split.py --dataset "$DATA_DIR" --split split --out dataset_split

echo "== 2. train clean arm =="
$PY scripts/train_paired.py --condition clean --data dataset_split/data.yaml \
  --weights "$WEIGHTS" --runs "$RUNS" --seed 0 --epochs 50 --batch 16

echo "== 3. train noise arm =="
$PY scripts/train_paired.py --condition noise --data dataset_split/data.yaml \
  --weights "$WEIGHTS" --runs "$RUNS" --seed 0 --epochs 50 --batch 16

echo "== 4. frozen evaluation, clean arm =="
$PY scripts/eval_frozen.py --weights "$RUNS/belt_pilot_clean_s0/weights/last.pt" \
  --val-list split/val.txt --images-dir "$DATA_DIR/images/train" \
  --labels-dir "$DATA_DIR/labels/train" --out "$RUNS/eval_clean_s0/results.json"

echo "== 5. frozen evaluation, noise arm =="
$PY scripts/eval_frozen.py --weights "$RUNS/belt_pilot_noise_s0/weights/last.pt" \
  --val-list split/val.txt --images-dir "$DATA_DIR/images/train" \
  --labels-dir "$DATA_DIR/labels/train" --out "$RUNS/eval_noise_s0/results.json"

echo "== 6. summary =="
$PY scripts/summarize.py --clean "$RUNS/eval_clean_s0/results.json" \
  --noise "$RUNS/eval_noise_s0/results.json" --out "$RUNS/SCREEN_DECISION.json"

echo "done; see $RUNS/SCREEN_DECISION.json"
