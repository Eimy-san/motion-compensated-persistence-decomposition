"""R4 of REVIEW_REVISION_PROTOCOL.md: Wilson 95% intervals for H1 precisions.

Reads the archived fusion_features.jsonl (seed-0 candidates) and computes
TP/FP counts per persistence group over the TRAIN sequences only — the same
row filter fusion_v2_eval.py uses (calibration + headline excluded) — then
Wilson score intervals. Read-only re-computation; no thresholds change.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CALIB = ("data5", "data11")
HEADLINE = "data18"


def wilson(k: int, n: int, z: float = 1.959963985) -> dict:
    if n == 0:
        return {"n": 0}
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"n": n, "tp": k, "precision": p, "lo": centre - half, "hi": centre + half}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    counts = {"persistent2": [0, 0], "nonpersistent": [0, 0]}
    with open(args.features) as fh:
        for line in fh:
            r = json.loads(line)
            if r["seq"] in CALIB or r["seq"] == HEADLINE:
                continue
            label = int(r["label"]) == 1
            key = "persistent2" if int(r["persist"]) == 2 else "nonpersistent"
            counts[key][0 if label else 1] += 1
    report = {
        "filter": "train sequences only (excl. data5/data11/data18)",
        "persistent2": wilson(counts["persistent2"][0], sum(counts["persistent2"])),
        "nonpersistent": wilson(
            counts["nonpersistent"][0], sum(counts["nonpersistent"])
        ),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
