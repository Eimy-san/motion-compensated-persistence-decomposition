"""Fusion-v5: anchored correction with belt-track evidence (H7).

H6 anchored correction plus four track features (track_len_belt,
track_len_cam, track_score_mean, track_disp_cons). Same frozen fitting
specification (LogisticRegression C=1.0, class_weight=None, random_state=0).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

IOU_MATCH = 0.50
CALIB = ("data5", "data11")
HEADLINE = "data18"
EPS = 1e-6

MOTION_FEATS = ["cam_persist2", "disp_ratio_raw", "flow_consistency", "persist_lowdisp"]
TRACK_FEATS = ["track_len_belt", "track_len_cam", "track_score_mean", "track_disp_cons"]


def ap101(scores: np.ndarray, matched: np.ndarray, n_gt: int) -> float:
    if n_gt == 0 or scores.size == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    matched = matched[order]
    tp = np.cumsum(matched).astype(float)
    fp = np.cumsum(~matched).astype(float)
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)
    return float(
        np.mean(
            [
                precision[recall >= t].max() if (recall >= t).any() else 0.0
                for t in np.arange(101) / 100.0
            ]
        )
    )


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]))
    iw = np.clip(
        np.minimum(a[:, 2:3], b[None, :, 2]) - np.maximum(a[:, 0:1], b[None, :, 0]),
        0,
        None,
    )
    ih = np.clip(
        np.minimum(a[:, 3:4], b[None, :, 3]) - np.maximum(a[:, 1:2], b[None, :, 1]),
        0,
        None,
    )
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-12)


def evaluate(frames: list[dict], arm: str) -> float:
    scores, matched, n_gt = [], [], 0
    for fr in frames:
        pred = fr[arm]
        n_gt += fr["n_gt"]
        if pred.shape[0] == 0:
            continue
        if fr["n_gt"] == 0:
            scores.extend(pred[:, 4].tolist())
            matched.extend([False] * pred.shape[0])
            continue
        m = iou_matrix(pred[:, :4], fr["gt"])
        order = np.argsort(-pred[:, 4], kind="stable")
        taken = np.zeros(fr["n_gt"], dtype=bool)
        hit = np.zeros(pred.shape[0], dtype=bool)
        for i in order:
            cand = np.where(m[i] >= IOU_MATCH)[0]
            cand = cand[~taken[cand]]
            if cand.size:
                taken[cand[np.argmax(m[i, cand])]] = True
                hit[i] = True
        scores.extend(pred[order, 4].tolist())
        matched.extend(hit[order].tolist())
    return ap101(np.array(scores), np.array(matched, dtype=bool), n_gt)


def frame_recall_at_fp(
    frames: list[dict], arm: str, max_fp: int = 2, conf: float = 0.25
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
                cand = np.where(m[i] >= IOU_MATCH)[0]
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
    global FEATURE_SET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--feature-set", default="full",
                        choices=["full", "motion", "track", "score", "pruned"])
    args = parser.parse_args()
    FEATURE_SET = args.feature_set

    rows = [json.loads(l) for l in Path(args.features).read_text().splitlines()]
    seqs = sorted({r["seq"] for r in rows})
    calib = [s for s in CALIB if s in seqs]
    headline = HEADLINE if HEADLINE in seqs else None
    train_seqs = [s for s in seqs if s not in calib and s != headline]
    tr_rows = [r for r in rows if r["seq"] in train_seqs]

    def feats(r: dict) -> list[float]:
        if FEATURE_SET == "score":
            return [float(r["own_score"])]
        if FEATURE_SET == "motion":
            x1, y1, x2, y2 = r["box"]
            diag = max(float(np.hypot(x2 - x1, y2 - y1)), EPS)
            dr = min(r["belt_disp_mag1"] / diag, 1.0)
            return [
                float(r["cam_persist2"]),
                min(r["belt_disp_mag1"] / diag, 5.0),
                float(r["flow_consistency"]),
                float(r["persist"]) * (1.0 - dr),
            ]
        if FEATURE_SET == "track":
            return [float(r[f]) for f in TRACK_FEATS]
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

    Xfull_names = MOTION_FEATS + TRACK_FEATS
    X = np.array([feats(r) for r in tr_rows])
    PRUNED = [f for f in MOTION_FEATS + TRACK_FEATS
              if f not in ("flow_consistency", "track_len_cam")]
    names = {"full": MOTION_FEATS + TRACK_FEATS, "score": ["own_score"],
             "motion": MOTION_FEATS, "track": TRACK_FEATS,
             "pruned": PRUNED}[FEATURE_SET]
    if FEATURE_SET == "pruned":
        keep_idx = [Xfull_names.index(f) for f in PRUNED]
        X = X[:, keep_idx]
    y = np.array([r["label"] for r in tr_rows])

    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=1.0, class_weight=None, random_state=0, max_iter=1000)
    clf.fit(X, y)
    report = {
        "h7": {
            "train_rows": len(tr_rows),
            "weights": clf.coef_.ravel().tolist(),
            "intercept": float(clf.intercept_[0]),
            "feature_names": names,
            "feature_set": FEATURE_SET,
        }
    }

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
    frames_by_seq: dict[str, list[dict]] = {}
    for name, cands in by_name.items():
        if name not in gt_lists:
            raise SystemExit(f"no GT exported for {name}")
        gt = np.array(gt_lists[name])
        cands.sort(key=lambda c: (c["fid"], c["box"][1], c["box"][0]))
        seq = cands[0]["seq"]
        single = np.array(
            [
                [c["box"][0], c["box"][1], c["box"][2], c["box"][3], c["own_score"]]
                for c in cands
            ]
        )
        cam_v = np.array([c["cam_persist2"] for c in cands])
        rule = single.copy()
        rule[:, 4] = single[:, 4] * (1 - 0.3 * cam_v / 2)
        Xm = np.array([feats(c) for c in cands])
        if FEATURE_SET == "pruned":
            Xm = Xm[:, [Xfull_names.index(f) for f in PRUNED]]
        base = np.clip(single[:, 4], EPS, 1 - EPS)
        base_logit = np.log(base / (1 - base))
        corr = Xm @ clf.coef_.ravel() + clf.intercept_[0]
        fused = single.copy()
        fused[:, 4] = 1.0 / (1.0 + np.exp(-(base_logit + corr)))
        frames_by_seq.setdefault(seq, []).append(
            {
                "name": name,
                "gt": gt,
                "n_gt": gt.shape[0],
                "single": single,
                "rule": rule,
                "fused": fused,
            }
        )

    def pooled(seq_names: list[str], arm: str) -> float:
        return evaluate([f for s in seq_names for f in frames_by_seq[s]], arm)

    arms = ("single", "rule", "fused")
    report["ap"] = {
        "train_pool": {a: pooled(train_seqs, a) for a in arms},
        "calib": {s: {a: pooled([s], a) for a in arms} for s in calib},
        "headline": {a: pooled([headline], a) for a in arms},
    }
    head_frames = frames_by_seq[headline]
    report["recall_fp2_headline"] = {
        a: frame_recall_at_fp(head_frames, a) for a in arms
    }
    adv = report["ap"]["headline"]["fused"] - report["ap"]["headline"]["single"]
    rec_drop = (
        report["recall_fp2_headline"]["single"] - report["recall_fp2_headline"]["fused"]
    )
    report["decision"] = {
        "headline_fused_minus_single": adv,
        "recall_drop_fused_vs_single": rec_drop,
        "h7_pass": bool(adv >= 0.01 and rec_drop <= 0.01),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
