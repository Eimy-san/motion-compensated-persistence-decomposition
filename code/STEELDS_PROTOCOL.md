# STEELDS_PROTOCOL — SteelDS a1 cross-dataset validation (frozen before any fused eval)

Status: FROZEN 2026-12-04, before running any S-series step.
Scope: test whether the motion-compensated persistence evidence method (H7
line: belt-coordinate track evidence + anchored logit correction) transfers
to an independent industrial dataset with a fixed camera and moving material.

## Data

- Source: SteelDS (Zenodo record 20271102; HF mirror vivekkol/steelds), subset a1.
- Frames: 5,694 JPEG (3840x2160), official splits train 3,831 / val 907 / test 956
  (contiguous frame order preserved from parquet row order; frames within a split
  are consecutive samples of one recording, sampled at 20 fps per dataset card).
- Labels: YOLO-seg polygons, class 1 = steel, class 2 = copper (per dataset card).
  Training uses bbox labels derived from polygon envelopes with remap 1->0, 2->1.
  Labelled frames: train 3,812 / val 900 / test 945. Total polygon objects 110,723.
- Note: SteelDS has no burned-in graphics; the persistence-mixing mechanism here is
  static-scene misdetections vs moving true objects (background fragments, clutter).

## S1 — detector training and single-model baseline (mechanism-free reference)

- S1.1 Convert polygon labels to bbox labels (labels_bbox/), remap classes.
- S1.2 Train YOLO11n.pt, detection task, imgsz=1280, epochs=50, batch=8,
  seed=0, otherwise default Ultralytics settings, on train split.
- S1.3 Evaluate single-model AP50 on test split (bbox matching, IoU>=0.5,
  same custom matcher semantics as fusion_v5_track.py), and recall@FP<=2 at
  conf 0.25 on the candidate pool. Also report val AP50 (sanity only).
- Verdict is NOT pass/fail here; single baseline is the reference arm.

## S2 — motion-evidence fusion (the mechanism test)

- S2.1 Run the S1 detector over the FULL test stream in frame order (conf 0.25,
  iou 0.7 NMS, max_det 300) and extract motion features with
  extract_motion_features.py logic: camera-coordinate matching (WARP_IOU 0.30
  score / 0.5 persist), belt compensation via optical flow displacement
  (K=3 lags, greedy forward track matching IoU>=0.3), track features
  (len_belt, len_cam, score_mean, disp_cons). Feature set identical to
  fusion_v5_track.py; no thresholds may be tuned on test.
- S2.2 Fit the anchored correction (LogisticRegression C=1.0,
  max_iter=1000, class_weight=None) on the VAL split stream with the same
  procedure: pseudo-label candidates by val GT, features = [cam_persist2,
  disp_ratio, flow_consistency, persist*(1-disp_ratio), track_len_belt,
  track_len_cam, track_score_mean, track_disp_cons].
- S2.3 Headline (predeclared): fused AP50 on test vs single AP50 on test.
  Transfer claim supported if fused - single >= +0.01 AP50 AND
  recall@FP<=2 fused >= recall@FP<=2 single on test.
- S2.4 Secondary (reported, not gated): per-class breakdown, precision of
  camera-persistent vs belt-persistent candidates on test (mechanism check:
  expects camera-persistent precision < belt-persistent precision).
- S2.5 If S2.3 fails: archive as-is with both arms' JSON; no threshold
  re-tuning on test; a follow-up hypothesis needs a new frozen addendum.

## Cost control

- One training run (S1.2). No augmentation screens, no architecture sweeps.
- All artefacts under /root/steelds_runs/ and mirrored to local
  research_steelds_20261130/results/ afterwards.
