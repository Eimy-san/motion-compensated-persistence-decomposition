"""Score-band analysis (frozen analysis addendum): at matched own-score bands,
compare precision of camera-persistent vs non-persistent candidates.
Read-only on archived s0 jsonl (BeltCrack H7 line, headline data18)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = [json.loads(l) for l in Path(args.features).read_text().splitlines()]
    head_rows = [r for r in rows if r["seq"] == "data18" and r["own_score"] >= 0.25]
    gt_lists: dict[str, list[list[float]]] = {}
    with Path(args.features).with_name(Path(args.features).stem + "_gt.csv").open() as fh:
        for row in csv.DictReader(fh):
            gt_lists.setdefault(row["name"], []).append(
                [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
            )
    import fusion_v5_track as fv

    def is_tp(r: dict) -> bool:
        gt = np.array(gt_lists[r["name"]])
        if gt.shape[0] == 0:
            return False
        return bool(fv.iou_matrix(np.array(r["box"])[None, :4], gt).max() >= 0.5)

    bands = [(0.25, 0.35), (0.35, 0.5), (0.5, 0.7), (0.7, 1.01)]
    report = {"bands": []}
    for lo, hi in bands:
        sub = [r for r in head_rows if lo <= r["own_score"] < hi]
        groups = {
            "cam_persist2": [r for r in sub if r["cam_persist2"] == 2],
            "cam_nonpersist": [r for r in sub if r["cam_persist2"] == 0],
        }
        entry = {"band": [lo, hi], "n_total": len(sub)}
        for g, rs in groups.items():
            tp = sum(1 for r in rs if is_tp(r))
            entry[g] = {"precision": tp / len(rs) if rs else None, "n": len(rs), "tp": tp}
        report["bands"].append(entry)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()