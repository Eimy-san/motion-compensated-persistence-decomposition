# EXPANSION PROTOCOL (frozen before any run)

Date frozen: 2026-12-04 (local). This addendum extends NEW_DIRECTION_PROTOCOL.md
and PROTOCOL_SEEDS_EXT.md with four pre-declared experiments. Nothing below may
be tuned after seeing a headline number; failures are archived as failures.

## E-A. Runtime measurement (ms/frame)

Question: what does the anchored layer cost on top of the frozen detector?

Setup: seed-0 detector (belt_pilot_clean_s0/weights/best.pt, YOLO11n 640 px),
data18 frames on the remote GPU (RTX 3090, otherwise idle). Three measurements,
100 frames each after 5 warm-up frames, 3 repeats, mean +/- std reported:

  A1. detector inference, batch 1, conf 0.001, 640 px (Ultralytics predict)
  A2. feature extraction per frame: Farneback flow at 960-px long side +
      dual-coordinate IoU matching + greedy tracks (extract_motion_features.py
      --lags 1,2 on data18), timed around the per-frame loop
  A3. anchored correction: one logistic evaluation per candidate (vectorised,
      reported per candidate and per frame at ~31 candidates/frame)

Gate: none (measurement). Archive: /root/newdir_runs/runtime_timing.json.

## E-B. Score-only calibration control

Question: does the headline gain come from the temporal features, or from
recalibrating the score alone?

Arms (all anchored, all fitted by LogisticRegression(C=1.0) on the SAME
train-sequence candidate rows of the SAME per-seed feature jsonl):
  B-full: the existing 8-feature arm (archived fusion_v5_s*.json; re-used, not
          re-run)
  B-score: single covariate = own_score (no temporal information). This is a
          pure recalibration control: any AP/recall movement can only come
          from re-fitting the score, not from temporal evidence.

Protocol: for each seed s in {0,8,9,10,11,12}, fit B-score on train rows,
evaluate headline AP50 and recall@FP<=1,FP<=2 exactly as fusion_v5_track.py
does (same matcher, same thresholds). Gate: none (control experiment).
Interpretation pre-declaration: if B-score moves headline AP by less than
+0.005 and does not recover recall at FP<=1, the gain is attributable to the
temporal features rather than to recalibration. Archive:
/root/newdir_runs/fusion_scoreonly_s*.json.

## E-C. Second detector family (YOLOv8n)

Question: does the layer transfer across detector families, or is it tuned to
YOLO11n's error structure?

Setup: YOLOv8n (COCO init), IDENTICAL protocol to seed 0: dataset_split/data.yaml
(the frozen volume-1 pilot split), 50 epochs, batch 16, seed 0, augmentation
exactly as train_paired.py --condition clean. One training run, one attempt.

Then: extract_motion_features.py --lags 1,2 --weights <v8n best.pt> over the
same image tree (all 18 sequences), then fusion_v5x.py --feature-set full.
Gate (pre-declared): the family replicates if (i) headline recall@FP<=1
improves (delta > 0, bootstrap CI excluding zero not required for this
exploratory family arm) AND (ii) recall@FP<=2 does not drop by more than
0.01. Failure is archived. The family arm is reported in the paper as a
robustness check, NOT pooled with the YOLO11n six-seed table.

Archive: /root/revision_runs/belt_pilot_v8n_s0/ (training),
/root/newdir_runs/motion_features_v8n_s0.jsonl, /root/newdir_runs/fusion_v8n_s0.json.

## E-D. Qualitative frames

Selection rule (pre-declared, no cherry-picking): from the seed-0 headline
rows (data18), select the two frames with the largest single-frame
false-positive suppressed by the anchored correction at the FP<=1 operating
point (highest corrected-score drop among unmatched candidates with
cam_persist2 == 2), plus one frame where a true positive is retained with
margin. Frames are rendered with: ground truth (green), single-frame
detections at conf >= 0.25 (grey = FP, orange = TP kept), corrected
detections (teal). Crops are zoomed around the relevant candidates.
Archive: local figs/fig6_qualitative.pdf + selection log
/root/newdir_runs/qualitative_selection.json.

## Honest correction recorded in this addendum

The main manuscript previously described the corrector as "fitted on two
short calibration sequences (204 frames)". The frozen H7 protocol and
fusion_v5_track.py both fit the corrector on candidates from the FIFTEEN
TRAINING SEQUENCES (pseudo-labelled by ground-truth matching); data5/data11
are held-out secondary evaluation streams. The manuscript must be corrected
to say this. No experiment is affected (all archived numbers were produced
under the train-sequence fitting regime); only the description changes.

## E-O. Official-split replication on full BeltCrack9kd (added 2026-12-05)

Motivation. The main manuscript evaluates a volume-1 subset under a
pre-registered non-official split. The benchmark's official 9kd test split
(9 sequences, 1,948 frames) is much harder: the dataset paper reports
mAP50 between 4.2 and 30.8 for all thirteen methods including its own
BeltCrackDet (30.79). Our numbers are therefore NOT comparable with the
official leaderboard, and this experiment measures transfer of the
persistence/reliability phenomenon and of the anchored correction to the
official split.

Frozen protocol (no tuning during or after):
1. Download all 13 BeltCrack9kd RAR volumes from the saved public ScienceDB
   file list (scidb_allurls.txt); record byte sizes and SHA-256 per volume.
2. Extract with 7z using the author-published password "cv205" (public in
   the authors' README; not a private credential). Record archive test
   result. If extraction fails irrecoverably, the experiment is archived
   as failed and the manuscript keeps the volume-1 description.
3. Locate official COCO annotations; derive the official 33/9 sequence
   split from the annotation file structure (train/ vs val/ or test/
   paths). Record the derived split verbatim. No re-splitting.
4. Build YOLO-format images/labels for the official split. NO resizing,
   no augmentation changes: YOLO11n, 640 px, 50 epochs, batch 16,
   augmentation disabled, seed 0 (frozen recipe identical to the pilot).
   Extend to seeds 8, 9 only if time permits.
5. Extract motion features (lags 1,2; 960-px working scale) on ALL 9kd
   sequences with the frozen extractor.
6. Fit the anchored corrector on pseudo-labelled candidates from the
   official 33 TRAIN sequences only; never touch the 9 test sequences
   during fitting.
7. Evaluate on the official 9-sequence test set: AP50, AP50-95, and
   frame recall at FP budgets 1/2/5 per frame-rule, single vs fused.
   Also pooled per-sequence table. Report results verbatim, whatever
   they are; the gate is descriptive, not a pass/fail for the paper.
8. Archive: /root/official_runs/ (training), /root/newdir_runs/
   official_*.json; local copy under pilot_runs_local/official_v1/.

Risk pre-declaration: the phenomenon may not transfer to the official
split (different cameras/conditions; harder scenes). A null result is a
valid, reportable outcome and would strengthen the applicability-boundary
discussion; it must NOT be hidden or tuned away.

## E-O amendment (2026-12-05, after forensic listing of the volumes)

Discovery: the 13-volume RAR distributed under the ScienceDB BeltCrack9kd
record contains a 29-sequence package (train data1-data18, val data19-23,
test data24-29). Header-level entry counts in volume 1 (train 5,282 /
val 1,368 / test 1,496 jsons) and completed decode counts per split
(8,773 / 2,596 / 2,718 frames) match the dataset paper's BeltCrack14ks
Table-1 statistics exactly, not the published 9kd description (42
sequences, 33/9 split). The published 9kd package could not be verified
from this archive; the split directories inside the archive (train/val/
test) are treated as the authoritative distributed benchmark.

Consequences (pre-declared before any evaluation):
- The pilot (volume-1 subset, data1-18, 2,697 frames) drew exclusively
  from the package's TRAIN partition. data5/data11 (secondary streams)
  and data18 (headline) are all train-partition sequences; nothing from
  val/ or test/ was ever used for fitting or tuning.
- E-O therefore becomes a ZERO-SHOT transfer evaluation: frozen seed-0
  detector + frozen anchored corrector applied unchanged to the package's
  official val (data19-23, 2,596 frames) and test (data24-29, 2,717 of
  2,718 frames; one truncated json excluded) partitions. No refitting,
  no threshold changes. Retraining on the full 8,773-frame train split
  is deferred (disk ceiling); it is recorded as future work.
- Expected reading: a domain-transfer setting (same factory campaign,
  unseen sequences, 4K source frames vs the pilot's volume-1 frames).
  Numbers are compared against the detector's own single-frame baseline
  on the same streams, NOT against the dataset paper's leaderboard.
