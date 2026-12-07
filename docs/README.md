# BeltCrack9kd pilot package

Predeclared paired noise-training screen on the volume-1 training subset.
Read `PROTOCOL.md` first; the decision rule there is frozen before any run.

## Contents

- `yolo_train_v1/` — 2,697 validated frames + labels (NON-OFFICIAL subset)
- `split/` — predeclared sequence-disjoint train/val lists (val: data18, data5, data11)
- `scripts/` — make_split, materialize_split, train_paired, eval_frozen, summarize, label_check
- `label_audit.csv` — automatic label checks (0 flags over 6,470 boxes; visual
  concerns remain documented in LABEL_AUDIT.md)
- `yolo11n.pt` — shared initial weights for both arms

## Remote run (3090)

```sh
tar xzf belt_pilot_v1.tar.gz && cd belt_pilot_v1
python -m pip install ultralytics   # CUDA torch per the machine's guide
nohup bash run_all.sh > run.log 2>&1 &
tail -f run.log
```

Run dirs are exclusive; resume is unsupported (noise generator state is not
checkpointed). If a run is interrupted, archive it and start a fresh one under
a new seed or directory; do not fake continuation.

All training and evaluation happen on the remote GPU; the local Mac only
packages and uploads.
