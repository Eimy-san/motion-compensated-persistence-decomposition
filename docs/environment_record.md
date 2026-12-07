# Environment record

Recorded at the time of the paper's final revision.

## Software stack (current)

- Python: CPython 3 (system interpreter on the experiment server)
- PyTorch: 2.12.1+cu130
- ultralytics: 8.4.220
- Extraction configuration: 640 px inference, 0.001 score floor, IoU 0.5
  matching, two-frame displacement history (see docs/PROTOCOL.md for the
  full constant list)

The archived extractions that back the paper's main results predate this
stack; their package versions were not captured at the time (see the
"version events" section of README.md).

## Detector checkpoint hashes (SHA-256)

| Role | Checkpoint | SHA-256 |
| --- | --- | --- |
| YOLO11n seed 0 (headline + zero-shot) | pilot_runs/belt_pilot_clean_s0/weights/best.pt | 9efd7adaacccc371bd8f578b729b29e345e2bec084c73bec3a8427851d3118f7 |
| YOLO11n seed 8 | revision_runs/belt_pilot_clean_s8/weights/best.pt | a690bf1caf947f2222d18b10c9c31aabe8c9a779c15e9123cabaf6515c7af3b8 |
| YOLO11n seed 9 | revision_runs/belt_pilot_clean_s9/weights/best.pt | ae3296a1d659bee5453a84d194a46ea327fd4bd3f181454978d3cdf925b2a964 |
| YOLO11n seed 10 | revision_runs/belt_pilot_clean_s10/weights/best.pt | ac388402ce438ee66ef7726d68db5152b79db64458d09dd8e2f9941abdfa8f80 |
| YOLO11n seed 11 | revision_runs/belt_pilot_clean_s11/weights/best.pt | 1f5ae04c9d8588fb3e7bb53f4032902115b8e8107df86b038ca017ef149a42bc |
| YOLO11n seed 12 | revision_runs/belt_pilot_clean_s12/weights/best.pt | 9555a930e3125c4dfe3fc208a3365b3f740555891df6b584f0f77bbf8df0fdee |
| YOLOv8n seed 0 (family check) | v8n_runs/belt_pilot_clean_s0/weights/best.pt | 71cf920787e6bbe4588479c78c74788723661eac3ad95a43f28241e219006d26 |
| RT-DETR-L seed 0 (family check) | rtdetr_runs/train_s0/weights/best.pt | 8cc819b4d4c49d22b3e512a4c6ac6cdefe9786feee78708885a42aae653ef3d6 |

Checkpoints are trained with the recipe documented in docs/PROTOCOL.md
(YOLO family: 50 epochs at 640 px on the split in configs/split_manifest.json;
RT-DETR-L: identical budget). Frozen corrector weights are in weights/.
