# Motion-Compensated Persistence Decomposition for Object Detection over Fixed Cameras and Moving Belts

Code, configuration, frozen weights, and archived result files for the paper
*"Persistence is not reliability: motion-compensated persistence decomposition
for object detection over fixed cameras and moving belts"*.

A detector trained on a fixed camera viewing a moving belt learns that
candidates persisting across frames are usually false positives (static
camera artifacts), while candidates that hold a fixed position in the
**belt frame** are the true defects. This repository implements the
dual-coordinate persistence decomposition and the **anchored correction**:
a bounded logistic evidence term, added to the frozen detector's logit,
fitted once on the detector's own pseudo-labelled training pool.

Headline results (see the paper for full details): frame-level recall at a
one-false-alarm-per-frame budget improves by 4.7-23.1 points across six
detector seeds; the correction transfers zero-shot to eleven held-out
val/test streams (pooled +5.8/+10.2 points); and the camera-persistent
precision of a target stream ranks the expected gain (Spearman rho = -0.58
across 28 stream-level instances), giving a pre-deployment diagnostic.

## Datasets

- **BeltCrack14ks** (paper's primary benchmark; distributed under the volume
  label `BeltCrack9kd`): Science Data Bank, DOI
  [10.57760/sciencedb.31181](https://doi.org/10.57760/sciencedb.31181)
- **SteelDS** (steel-scrap sorting benchmark used for the boundary analysis):
  Zenodo, record [20271102](https://zenodo.org/records/20271102)

Both benchmarks are used under their published licenses; this repository
contains no image data.

## Repository layout

```
code/           experiment scripts (extraction, fitting, evaluation, ablations)
figure_code/    scripts that generate the paper's figures from results/*.json
configs/        split manifests (train/val/test sequence assignment)
docs/           frozen protocol documents, environment/audit notes, run drivers
weights/        frozen corrector weights (JSON; one file per fitted arm)
results/        archived result files backing every number in the paper
```

## Environment record

- Current stack: PyTorch 2.12.1, ultralytics 8.4.220 (Python 3).
- Detection: YOLO11n (six seeds) and YOLOv8n / RT-DETR-L cross-family checks,
  trained at 640 px, 50 epochs, on the split in `configs/split_manifest.json`.
- Extraction: 640 px inference, 0.001 score floor, IoU 0.5 matching,
  two-frame displacement history (constants in `docs/PROTOCOL.md`).
- All re-analyses (bootstrap, calibration, LOSO, ablations, FROC) are
  CPU-only and read only `results/*.json` plus the archived candidate
  feature files.

### Version events (transparency)

1. A preliminary zero-shot transfer evaluation applied the fitted correction
   in its non-anchored form, sigma(w^T x + b), instead of the anchored form
   of Eq. (5) in the paper. Aligning the transfer script with the
   authoritative anchored implementation moved the held-out outcome to the
   11/11 improvement reported in the paper; all reported numbers come from
   the anchored evaluation only.
2. Re-extracting the headline sequence with the current library stack
   (ultralytics 8.4.220) shifted candidate confidences slightly relative to
   the archived extraction (candidate rows for the headline sequence
   11,093 -> 16,073 at the extraction floor). The archived pipeline remains
   the paper's evidence base; every comparison inside the runtime table is
   internal to one extraction pipeline.

## Paper-to-artifact map

| Paper artifact | Code | Result files |
| --- | --- | --- |
| Table 2 (candidate precision diagnostic) | `code/ep_analysis.py` | `results/round6_table2.json` |
| Table 3 (splits), Table 4 (six seeds) | `code/train_paired.py`, `code/ep_boot_seeds.py` | `results/round6_seedpools.json`, `results/round6_boot_seeds.json` |
| Table 5 (calibration, ECE-15) | `code/ep_calibration.py` | `results/calibration_s0.json` |
| Table 7 (LOSO) | `code/ep_ablation_eval.py` | `results/ep_loso_s0.json` |
| Table 8 (ablation) | `code/belt_ablation.py`, `code/ep_ablation_eval.py` | `results/belt_ablation_s0.json` |
| Table 9 (injection + baselines) | `code/inject_artifacts.py`, `code/inj_eval.py`, `code/ep_seqnms.py` | `results/round6_seqnms.json` |
| Table 10 (runtime) | `code/runtime_timing.py`, `code/ep_ablation_runtime.py` | `results/ablation_runtime_tradeoff.json` |
| Table 11 (zero-shot transfer) | `code/fusion_official.py` | `results/official_zeroshot_{val,test}_s0.json`, `results/official_refit_{val,test}.json` |
| Fig. 2 (score band) | `code/score_band.py` | `results/score_band_s0.json` |
| Fig. 4 (operating point / FROC) | `code/ep_round6_analysis.py` | `results/round6_froc.json`, `results/froc_headline_s0.json` |
| Fig. 6 (budget sweep) | `code/op_sweep.py` | `results/op_sweep_s*.json` |
| Fig. 8 (calibration size) | `code/ep_calibration.py` | `results/eq_calsize_s0.json` |
| Fig. 9 (weights) | `code/ep_analysis.py` | `results/weights_sixseeds.json` |
| Fig. 10 (scatter diagnostic) | `code/ep_round6_analysis.py` | `results/round6_scatter.json` |
| Diagnostics (Sec. 4.13) | `code/diag_gap.py`, `code/ep_labelfree_proxy.py` | `results/diag_ghat_streams.json`, `results/diag_labelfree_proxy.json` |
| Cross-family (YOLOv8n / RT-DETR) | `code/ep_rtdetr_diag.py` | `results/rtdetr_diag_data18.json`, `results/h1_wilson_v8n_s0.json`, `results/fusion_v8n_s0.json`, `results/fusion_v5_rtdetr_s0.json` |
| Evaluation-denominator audit | `code/eval_incl356.py` | `results/patch356_summary.json` |

Figure scripts in `figure_code/` read the `results/*.json` files and write
the PDF figures used in the paper.

## Reproducing

1. Download the two benchmarks from the links above and lay them out as
   described in `docs/PROTOCOL.md`.
2. Train the seed detectors (`code/train_paired.py`) or plug in your own
   frozen detector.
3. Extract two-frame candidate features (`code/extract_motion_features.py`,
   `code/extract_fusion_features.py`).
4. Fit the anchored corrector (`code/fusion_v4_anchored.py` /
   `code/fusion_v5_track.py`) and evaluate with the canonical path
   (`code/fusion_official.py`).
5. CPU-only re-analyses reproduce every table/figure from `results/`.

The frozen corrector weights used for the paper's deployed readings are in
`weights/` (seed-0 zero-shot, refit full-pool, score-only arm, YOLOv8n and
RT-DETR variants, per-seed fits).

## License

Code is released under the MIT License (see `LICENSE`). The benchmarks
remain under their publishers' licenses.
