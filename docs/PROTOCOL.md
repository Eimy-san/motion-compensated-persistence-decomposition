# BeltCrack9kd volume-1 pilot: predeclared paired noise-training screen

Status: preregistered BEFORE any training run on this dataset. No result has been
observed for any arm. This is an exploratory screen on a NON-OFFICIAL partial
training subset (volume 1 only); it is not a benchmark reproduction and cannot
support a publication claim by itself.

## Data

- Source: `yolo_train_v1/` (2,697 validated frames, 6,470 crack boxes, 18
  sequences, from `research_belt_train_v1_20261128`).
- Group-disjoint split by sequence prefix, chosen by dataset structure before
  training, not by results:
  - **val sequences: data18, data5, data11** (the largest 1080p sequence for a
    stable val estimate, plus two mid-size 4K sequences; both resolutions are
    represented on both sides).
  - **train sequences: all others** (1,596 frames).
- data13, data17, data18 labels include uncertain annotations (some polygons on
  shadows/texture; 33 OOB-polygon records already quarantined at extraction).
  Labels are used as-is for this screen; the label-audit protocol in
  `LABEL_AUDIT.md` documents this uncertainty. Known label noise applies
  equally to both arms of any paired comparison.

## Training arms (identical except the intervention)

- Base weights: `yolo11n.pt` (same file for both arms).
- Epochs 50, patience 20, imgsz 640, batch 16, seed 0, optimizer auto, default
  Ultralytics augmentations, deterministic seeds set before model construction.
- Clean arm: standard pipeline, no extra noise.
- Noise arm: identical pipeline plus per-image intervention applied AFTER
  normalization: each training image selected with probability 0.5; sigma ~
  Uniform(0, 5) on the 8-bit scale; Gaussian noise sampled once per image at
  shape (1, H, W) and broadcast to all 3 channels (channel-SHARED, approximating
  grayscale-correlated noise, addressing the independent-channel artifact found
  in earlier single-image work). Clip to [0, 1]. Separate CPU generator seeded
  from the same seed; global streams untouched.
- Checkpoint: **last.pt (final epoch)** for both arms, predeclared; no
  best-epoch selection on validation.

## Evaluation (frozen before runs)

- Evaluator: Ultralytics validation on the val split (data_val.yaml), COCO-style
  AP from Ultralytics' own implementation, for all arms equally.
- Conditions on val images, written once to deterministic perturbed copies:
  1. clean val images;
  2. channel-shared Gaussian noise, sigma 5, two fixed repeats (seeded by
     image name + repeat index);
  3. channel-shared Gaussian noise, sigma 10, two fixed repeats.
- Noise is applied to the saved JPEG copies before the val loader, i.e. before
  resize/letterbox, for both arms identically.
- Report: AP50 and AP50-95 per condition per arm, paired deltas (noise arm minus
  clean arm), training wall-clock, and per-sequence AP50 breakdown for val.

## Predeclared screen decision (decided now, before any run)

- PASS: mean paired AP50 advantage of the noise arm across the four noisy
  repeats (sigma 5 x2, sigma 10 x2) is >= +0.01, AND the clean-condition AP50
  drop of the noise arm vs the clean arm is <= 0.01.
- FAIL: either condition violated. A FAIL is a real result: it screens out
  naive shared-noise augmentation on this data and redirects effort toward the
  acquisition-calibrated/consistency or temporal routes.
- PASS is only a reason to extend (more seeds, full dataset, real acquisition
  shifts); it is NOT evidence of a publishable method.
- No threshold or distribution may be retuned after seeing these results. Any
  protocol change requires a new preregistered protocol file.

## Compute assumptions

- Single 3090-class GPU; ~1,596 train images; expected ~30-60 min per arm for
  50 epochs (estimate, not a measurement). Everything is CPU-light; the local
  Mac only packages and uploads.
