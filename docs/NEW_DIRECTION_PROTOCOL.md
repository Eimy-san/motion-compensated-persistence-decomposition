# NEW_DIRECTION_PROTOCOL (frozen 2026-11-30, before any new run)

Target: PR-level method paper. Motivating exploratory result (H3, disclosed
as exploratory read-only analysis of archived seed-0 candidates, no training
or evaluation change): among persistent candidates, precision splits by flow
magnitude into camera-static artifacts (0.090, n=978) vs belt-moving
candidates (0.399, n=213). The mixed H1 signal (0.189 vs 0.264) is a
superposition of a strong suppressive signal and a strong confirmatory
signal.

## Core hypothesis

In a camera-fixed view of a moving belt, true cracks are attached to the
belt (they translate with the belt motion) while burned-in graphics and
camera-stationary artifacts persist in image coordinates. Compensation of
the belt-motion field therefore separates the two persistence channels:
belt-coordinate persistence = defect evidence; camera-coordinate persistence
= artifact evidence.

## H4 (method, predeclared)

Extend the frozen candidate feature set with motion-compensated persistence
features: for each candidate, belt displacement estimated as the
flow-median vector over its box (lags 1, 2, cumulative); belt_persist_d =
IoU>=0.5 match to a t-d candidate after compensating BOTH boxes by their
local belt displacement; camera_persist2 = the original unmatched
persistence; belt_match_score_d; flow_var (box flow dispersion). A
gradient-boosted rescorer (same frozen hyperparameters as fusion-v2) trained
on train-sequence candidates only.
Decision: H4 PASSES iff headline (data18) AP50 >= single + 0.01 AND
recall@FP<=2 does not drop by more than 0.01, evaluated on the seed-0
checkpoint. Archive on failure; the replication seeds 8-10 are then run
without any retuning.

## H5 (feature separation, predeclared)

The belt-vs-camera persistence features separate helpful from harmful
frames/candidates better than the original persistence feature: AUC of
belt_persistence-derived signal for per-frame utility improvement > AUC of
the original persistence signal (0.609 baseline is for the gate; here the
comparison is candidate-level rank AUC on train sequences, reported
descriptively).

## Method-upgrade path (only if H4 passes)

If the rescorer passes, the paper's method becomes a temporal evidence
module: motion-compensated multi-frame evidence accumulation for detection,
trained end-to-end (or as a lightweight temporal head), with ablations vs
(a) uniform fusion, (b) camera-coordinate persistence suppression,
(c) belt-coordinate evidence without suppression, on the seed-0/8/9/10
checkpoints. A second dataset and SOTA comparison are then added for
PR-level experimental strength.

## Non-negotiables

- No hyperparameter search: the rescorer inherits fusion-v2 frozen
  hyperparameters exactly.
- H3 numbers are labeled exploratory wherever used.
- All new scripts and outputs archived under /root/newdir_runs/ and pulled
  to research_belt_train_v1_20261128/pilot_runs_local/.
- The single-val-sequence limitation (headline = data18) is disclosed in any
  reporting.
