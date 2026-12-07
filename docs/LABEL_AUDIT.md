# BeltCrack9kd label audit protocol (pilot)

Label quality findings so far (all from actual checks, no speculation):

1. 33 of 2,730 extracted records (1.2%) had out-of-bounds polygon vertices.
   They were quarantined in `research_belt_train_v1_20261128/quarantine_discarded/`
   and excluded from the YOLO subset. This is a publisher data-quality issue;
   the rate is recorded, not repaired silently.
2. Visual spot-check of 3 audit overlays found: one annotation placed on the
   dark area beneath the belt (not the belt surface); several annotations close
   to belt edges/ribbed texture whose crack status is unclear; one long
   annotation following the chevron pattern that may be a belt feature. Screen
   graphics (HD14/HD15, timestamps) are burned into frames and are NOT annotated
   (good), but they exist in every frame.

## Standing rules for this pilot

- Labels are used as-is for the paired screen; both arms see identical labels,
  so systematic label noise attenuates arm differences rather than fabricating
  them. This limitation is disclosed in every report of the screen.
- Automatic checks run once over the YOLO subset and saved to
  `label_audit.csv`: degenerate boxes (w or h <= 2 px at native resolution),
  duplicate boxes (IoU > 0.9 between boxes of the same image), extreme boxes
  (area > 40% of the image), and zero-box labels. Flagged entries are listed,
  NOT silently removed.
- A manual review round (human or a documented annotation protocol) is REQUIRED
  before any headline claim that depends on absolute AP values. The screen's
  paired deltas are the only quantities interpretable under current labels.
- Screen graphics and the burned-in timestamp are documented as known image
  content; any future method that claims robustness must state whether its
  perturbations interact with them.
