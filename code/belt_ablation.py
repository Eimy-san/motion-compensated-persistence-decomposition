"""BeltCrack feature-group ablation (post-hoc analysis, frozen addendum).

Refits the anchored correction with feature subsets on the SAME archived s0
motion features; evaluates headline data18 AP50 + recall@FP<=2 per arm.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from fusion_v5_track import (
    EPS,
    HEADLINE,
    CALIB,
    TRACK_FEATS,
    MOTION_FEATS,
    evaluate,
    frame_recall_at_fp,
)

ARMS = {
    "A1_motion": MOTION_FEATS,
    "A2_track": TRACK_FEATS,
    "A3_full": MOTION_FEATS + TRACK_FEATS,
    "A4_no_flowcons": [
        f for f in MOTION_FEATS + TRACK_FEATS if f != "flow_consistency"
    ],
    "A5_no_dispratio": [f for f in MOTION_FEATS + TRACK_FEATS if f != "disp_ratio_raw"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = [json.loads(l) for l in Path(args.features).read_text().splitlines()]
    seqs = sorted({r["seq"] for r in rows})
    train_seqs = [s for s in seqs if s not in CALIB and s != HEADLINE]
    tr_rows = [r for r in rows if r["seq"] in train_seqs]

    CANON = MOTION_FEATS + TRACK_FEATS

    def vec(r: dict) -> list[float]:
        x1, y1, x2, y2 = r["box"]
        diag = max(float(np.hypot(x2 - x1, y2 - y1)), EPS)
        dr = min(r["belt_disp_mag1"] / diag, 1.0)
        return [
            float(r["cam_persist2"]),
            min(r["belt_disp_mag1"] / diag, 5.0),
            float(r["flow_consistency"]),
            float(r["persist"]) * (1.0 - dr),
        ] + [float(r[f]) for f in TRACK_FEATS]

    def feats(r: dict, names: list[str]) -> list[float]:
        v = vec(r)
        return [v[CANON.index(n)] for n in names]

    gt_path = Path(args.features).with_name(Path(args.features).stem + "_gt.csv")
    gt_lists: dict[str, list[list[float]]] = {}
    with gt_path.open() as fh:
        for row in csv.DictReader(fh):
            gt_lists.setdefault(row["name"], []).append(
                [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
            )

    by_name: dict[str, list[dict]] = {}
    for r in rows:
        by_name.setdefault(r["name"], []).append(r)

    report = {"arms": {}}
    for arm, names in ARMS.items():
        X = np.array([feats(r, names) for r in tr_rows])
        y = np.array([r["label"] for r in tr_rows])
        clf = LogisticRegression(
            C=1.0, class_weight=None, random_state=0, max_iter=1000
        )
        clf.fit(X, y)
        head_frames = []
        for name, cands in by_name.items():
            seq = cands[0]["seq"]
            if seq != HEADLINE:
                continue
            cands.sort(key=lambda c: (c["fid"], c["box"][1], c["box"][0]))
            single = np.array(
                [
                    [c["box"][0], c["box"][1], c["box"][2], c["box"][3], c["own_score"]]
                    for c in cands
                ]
            )
            base = np.clip(single[:, 4], EPS, 1 - EPS)
            base_logit = np.log(base / (1 - base))
            corr = (
                np.array([feats(c, names) for c in cands]) @ clf.coef_.ravel()
                + clf.intercept_[0]
            )
            fused = single.copy()
            fused[:, 4] = 1.0 / (1.0 + np.exp(-(base_logit + corr)))
            gt = np.array(gt_lists[name])
            head_frames.append(
                {"name": name, "gt": gt, "n_gt": gt.shape[0], "fused": fused}
            )
        report["arms"][arm] = {
            "ap_headline": evaluate(head_frames, "fused"),
            "recall_fp2_headline": frame_recall_at_fp(head_frames, "fused"),
        }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
