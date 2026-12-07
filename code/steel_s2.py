"""SteelDS S2 fusion (protocol-frozen): calibrate on val stream, headline on test.

Reuses the frozen fusion_v5_track machinery (AP matcher, anchored correction
form, feature set). No thresholds may be tuned here; see STEELDS_PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fusion_v5_track import (
    EPS,
    TRACK_FEATS,
    MOTION_FEATS,
    evaluate,
    frame_recall_at_fp,
    iou_matrix,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-val", required=True)
    parser.add_argument("--features-test", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--calib-seq", default="a1va")
    parser.add_argument("--test-seq", default="a1te")
    args = parser.parse_args()

    rows = []
    for p in (args.features_val, args.features_test):
        rows.extend(json.loads(l) for l in Path(p).read_text().splitlines())

    def feats(r: dict) -> list[float]:
        x1, y1, x2, y2 = r["box"]
        diag = max(float(np.hypot(x2 - x1, y2 - y1)), EPS)
        dr = min(r["belt_disp_mag1"] / diag, 1.0)
        motion = [
            float(r["cam_persist2"]),
            min(r["belt_disp_mag1"] / diag, 5.0),
            float(r["flow_consistency"]),
            float(r["persist"]) * (1.0 - dr),
        ]
        track = [float(r[f]) for f in TRACK_FEATS]
        return motion + track

    calib_rows = [r for r in rows if r["seq"] == args.calib_seq]
    test_rows = [r for r in rows if r["seq"] == args.test_seq]
    X = np.array([feats(r) for r in calib_rows])
    y = np.array([r["label"] for r in calib_rows])

    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=1.0, class_weight=None, random_state=0, max_iter=1000)
    clf.fit(X, y)

    gt_lists: dict[str, list[list[float]]] = {}
    for p in (args.features_val, args.features_test):
        gp = Path(p).with_name(Path(p).stem + "_gt.csv")
        with gp.open() as fh:
            for row in csv.DictReader(fh):
                gt_lists.setdefault(row["name"], []).append(
                    [
                        float(row["x1"]),
                        float(row["y1"]),
                        float(row["x2"]),
                        float(row["y2"]),
                    ]
                )

    by_name: dict[str, list[dict]] = {}
    for r in rows:
        by_name.setdefault(r["name"], []).append(r)

    frames_test = []
    for name, cands in by_name.items():
        if name not in gt_lists:
            gt = np.zeros((0, 4))
        else:
            gt = np.array(gt_lists[name])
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
            np.array([feats(c) for c in cands]) @ clf.coef_.ravel() + clf.intercept_[0]
        )
        fused = single.copy()
        fused[:, 4] = 1.0 / (1.0 + np.exp(-(base_logit + corr)))
        if cands[0]["seq"] == args.test_seq:
            frames_test.append(
                {
                    "name": name,
                    "gt": gt,
                    "n_gt": gt.shape[0],
                    "single": single,
                    "fused": fused,
                }
            )

    ap = {a: evaluate(frames_test, a) for a in ("single", "fused")}
    rec = {a: frame_recall_at_fp(frames_test, a) for a in ("single", "fused")}

    # mechanism check on test candidates at conf >= 0.25:
    # precision of camera-persistent vs belt-persistent candidates
    def cand_prec(key: str, value: float) -> tuple[float, int]:
        tp = n = 0
        for fr in frames_test:
            for c in by_name[fr["name"]]:
                if c["own_score"] < 0.25 or float(c[key]) != value:
                    continue
                n += 1
                box = np.array(c["box"])
                if (
                    fr["gt"].shape[0]
                    and iou_matrix(box[None, :4], fr["gt"]).max() >= 0.5
                ):
                    tp += 1
        return (tp / n if n else 0.0, n)

    report = {
        "s2": {
            "calib_rows": len(calib_rows),
            "test_rows": len(test_rows),
            "weights": clf.coef_.ravel().tolist(),
            "intercept": float(clf.intercept_[0]),
            "feature_names": MOTION_FEATS + TRACK_FEATS,
        },
        "ap_test": ap,
        "recall_fp2_test": rec,
        "mechanism_test": {
            "cam_persistent_precision": cand_prec("cam_persist2", 1.0),
            "belt_persistent_precision": cand_prec("belt_persist", 1.0),
        },
        "delta_ap": ap["fused"] - ap["single"],
        "delta_recall": rec["fused"] - rec["single"],
        "s2_pass": bool(
            (ap["fused"] - ap["single"]) >= 0.01 and rec["fused"] >= rec["single"]
        ),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
