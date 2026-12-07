#!/usr/bin/env bash
# REVIEW-REVISION runs (REVIEW_REVISION_PROTOCOL.md, frozen 2026-11-30).
# Usage: bash run_revision.sh   (from /root, with pilot_package/ present)
set -euo pipefail
cd /root
PY=python
PKG=pilot_package
RUNS=revision_runs
mkdir -p "$RUNS"

echo "== R2: native Ultralytics anchor (seed-0 clean weights) =="
$PY - <<'EOF'
import json, os
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
from ultralytics import YOLO
m = YOLO("/root/pilot_runs/belt_pilot_clean_s0/weights/last.pt")
r = m.val(data="/root/dataset_split/data.yaml", imgsz=640, verbose=False)
out = {
  "weights": "/root/pilot_runs/belt_pilot_clean_s0/weights/last.pt",
  "native_map50": float(r.box.map50),
  "native_map50_95": float(r.box.map),
  "ultralytics_version": __import__("ultralytics").__version__,
}
json.dump(out, open("/root/revision_runs/native_anchor.json", "w"), indent=2)
print(out)
EOF

echo "== R1: val-only pooled AP via frozen matcher =="
$PY "$PKG/scripts/eval_val_pool.py" \
  --weights /root/pilot_runs/belt_pilot_clean_s0/weights/last.pt \
  --images-dir /root/yolo_train_v1/images/train \
  --out "$RUNS/eval_val_pool_s0.json"

echo "== R4: H1 Wilson intervals =="
$PY "$PKG/scripts/h1_wilson.py" \
  --features /root/fusion_features.jsonl \
  --out "$RUNS/h1_wilson.json"

for S in 8 9 10; do
  echo "== R3 seed $S: train clean arm =="
  $PY "$PKG/scripts/train_paired.py" --condition clean \
    --data /root/dataset_split/data.yaml --weights "$PKG/yolo11n.pt" \
    --runs "$RUNS" --seed $S --epochs 50 --batch 16

  echo "== R3 seed $S: route A =="
  $PY "$PKG/scripts/route_a_eval.py" \
    --weights "$RUNS/belt_pilot_clean_s$S/weights/last.pt" \
    --images-dir /root/yolo_train_v1/images/train \
    --out "$RUNS/route_a_s$S.json"

  echo "== R3 seed $S: fusion v2 =="
  $PY "$PKG/scripts/extract_fusion_features.py" \
    --weights "$RUNS/belt_pilot_clean_s$S/weights/last.pt" \
    --images-dir /root/yolo_train_v1/images/train \
    --out "$RUNS/fusion_features_s$S.jsonl"
  $PY "$PKG/scripts/fusion_v2_eval.py" \
    --features "$RUNS/fusion_features_s$S.jsonl" \
    --out "$RUNS/fusion_v2_s$S.json"
  rm -f "$RUNS/fusion_features_s$S.jsonl_gt.csv"
done

echo "== aggregate =="
$PY "$PKG/scripts/aggregate_revision.py" --runs "$RUNS" --out "$RUNS/REVISION_AGGREGATE.json"
echo "ALL DONE"
