# REVIEW-REVISION PROTOCOL (frozen 2026-11-30, before any run)

Purpose: implement the paper self-review's SHOULD-FIX items. This is a
descriptive variance-quantification addendum; no acceptance thresholds are
introduced, no tuning is permitted, and all predeclared rules from
PROTOCOL.md / ROUTE_A_PILOT_DRAFT.md / FUSION_V2_PROTOCOL.md remain in force
for their respective outputs.

## R1 — val-only pooled AP (re-evaluation, no training)

Re-run the frozen route-A matcher on the EXISTING seed-0 clean-arm weights
(/root/pilot_runs/belt_pilot_clean_s0/weights/last.pt), restricted to the
three validation sequences {data18, data5, data11}, for both the single arm
and the fixed temporal arm. Output: `eval_val_pool.json` with pooled AP50
over 1,145 key frames (953+96+96). Pure re-evaluation; no threshold changes.

## R2 — native Ultralytics anchor (re-evaluation, no training)

Run Ultralytics' native `val` (mAP50) on the same seed-0 clean-arm weights
against the same data.yaml val split. Output: `native_anchor.json`.
Purpose: sanity anchor between the custom matcher and the library metric.

## R3 — temporal-mainline seed replication (new training, 3 seeds)

Train the clean arm (identical budget: YOLO11n, 50 epochs, batch 16, imgsz
640, no validation-based checkpoint choice) with seeds 8, 9, 10 on the frozen
train split. For each seed, run the frozen pipeline:
route_a_eval.py → extract_fusion_features.py → fusion_v2_eval.py.
Report, per seed and as mean±range:
  (a) route-A single AP50, pooled over 18 sequences;
  (b) route-A temporal AP50, pooled over 18 sequences;
  (c) H1 persistent vs non-persistent candidate precision;
  (d) H2 headline (data18) fused − single AP50 delta.
No decision is gated on these numbers; they quantify run-to-run variance of
the temporal mainline, exactly as Table 1 did for augmentation arms.

## R4 — H1 Wilson intervals (re-computation, no training)

From the archived /root/fusion_features.jsonl (seed-0 candidates), compute
TP/FP counts per persistence group and Wilson 95% score intervals for the
two precisions. Output: `h1_wilson.json`.

## Non-negotiables

- All scripts, weights, and result JSONs are archived under
  /root/revision_runs/ and pulled back to pilot_runs_local/.
- No hyperparameter, threshold, or split change of any kind.
- Any anomaly is reported as an observation, never patched silently.
