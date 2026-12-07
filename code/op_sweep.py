"""Operating-point sweep (frozen analysis addendum): recall@FP{1,2,5,10} on
archived H7-line jsonl candidate sets, single vs fused, per seed."""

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
    iou_matrix,
)


def recall_at_fp(
    frames: list[dict], arm: str, max_fp: int, conf: float = 0.25
) -> float:
    recalls = []
    for fr in frames:
        pred = fr[arm]
        keep = pred[pred[:, 4] >= conf]
        keep = keep[np.argsort(-keep[:, 4], kind="stable")] if keep.shape[0] else keep
        fp = tp = 0
        if keep.shape[0] and fr["n_gt"]:
            m = iou_matrix(keep[:, :4], fr["gt"])
            taken = np.zeros(fr["n_gt"], dtype=bool)
            for i in range(keep.shape[0]):
                cand = np.where(m[i] >= 0.5)[0]
                cand = cand[~taken[cand]]
                if cand.size:
                    taken[cand[np.argmax(m[i, cand])]] = True
                    tp += 1
                else:
                    fp += 1
                    if fp > max_fp:
                        break
        elif keep.shape[0]:
            fp = keep.shape[0]
        if fr["n_gt"] == 0:
            recalls.append(1.0 if fp <= max_fp else 0.0)
        else:
            recalls.append(1.0 if (fp <= max_fp and tp > 0) else 0.0)
    return float(np.mean(recalls)) if recalls else 0.0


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

    X = np.array([vec(r) for r in tr_rows])
    y = np.array([r["label"] for r in tr_rows])
    clf = LogisticRegression(C=1.0, class_weight=None, random_state=0, max_iter=1000)
    clf.fit(X, y)

    head_frames = []
    for name, cands in by_name.items():
        if cands[0]["seq"] != HEADLINE:
            continue
        cands.sort(key=lambda c: (c["fid"], c["box"][1], c["box"][0]))
        single = np.array(
            [
                [c["box"][0], c["box"][1], c["box"][2], c["box"][3], c["own_score"]]
                for c in cands
            ]
        )
        base = np.clip(single[:, 4], EPS, 1 - EPS)
        corr = np.array([vec(c) for c in cands]) @ clf.coef_.ravel() + clf.intercept_[0]
        fused = single.copy()
        fused[:, 4] = 1.0 / (1.0 + np.exp(-(np.log(base / (1 - base)) + corr)))
        gt = np.array(gt_lists[name])
        head_frames.append(
            {
                "name": name,
                "gt": gt,
                "n_gt": gt.shape[0],
                "single": single,
                "fused": fused,
            }
        )

    report = {
        "ap_single": evaluate(head_frames, "single"),
        "ap_fused": evaluate(head_frames, "fused"),
    }
    for fp_budget in (1, 2, 5, 10):
        report[f"recall_fp{fp_budget}"] = {
            a: recall_at_fp(head_frames, a, fp_budget) for a in ("single", "fused")
        }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
