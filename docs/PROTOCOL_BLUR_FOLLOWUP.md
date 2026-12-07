# Predeclared blur follow-up (frozen 2026-11-30, before any seed 5-7 run)

Motivation: in the noise screen the blur arm improved clean-condition AP50 by
+0.041 (seed 3) and +0.043 (seed 4) over the same-seed clean arm, with n=2.
Before treating this as a lead, replicate it.

## Design (nothing else changes from PROTOCOL.md)

- Seeds 5, 6, 7; arms {clean, blur}; 50 epochs, batch 16, imgsz 640, same
  split, last.pt checkpoints; frozen shared perturbed evaluation including the
  noise conditions (for completeness, not for judgment).

## Frozen judgment (decided now)

- The blur-on-clean direction survives ONLY IF the blur arm beats the clean
  arm's clean-condition AP50 by >= +0.01 in at least 2 of the 3 new seeds AND
  the 5-seed (s3-s7) mean clean delta is >= +0.01.
- Otherwise the observation is archived as seed noise and the augmentation
  family is closed.
- Noise-condition deltas of the blur arm are reported but do not affect this
  judgment.
- No threshold retuning; a PASS still only authorizes a real experimental
  design phase, not a paper claim.
