"""Statistical rigor analysis (STAT-RIGOR addendum, frozen definitions).

Per seed: AP50, AP50:95, paired frame-level bootstrap 95% CIs for
fused-minus-single (AP50, AP50:95, recall@FP<=1, recall@FP<=2).
Per-frame matching is precomputed once; bootstrap draws only pool arrays.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from fusion_v5_track import EPS, TRACK_FEATS, MOTION_FEATS, iou_matrix

THRESHOLDS = tuple(np.arange(0.5, 0.951, 0.05))


def ap_at(scores: np.ndarray, matched: np.ndarray, n_gt: int) -> float:
    order = np.argsort(-scores, kind="stable")
    m = matched[order]
    tp_cum = np.cumsum(m)
    precision = tp_cum / (np.arange(len(m)) + 1)
    recall = tp_cum / max(n_gt, 1)
    pts = []
    for t in np.linspace(0.0, 1.0, 101):
        i = np.searchsorted(recall, t, side="left")
        pts.append(precision[i:].max() if i < len(precision) else 0.0)
    return float(np.mean(pts))


def precompute_ap(frames: list[dict], arms: tuple[str, ...]) -> list[dict]:
    out = []
    for fr in frames:
        rec = {"n_gt": fr["n_gt"]}
        for arm in arms:
            pred = fr[arm]
            if pred.shape[0]:
                order = np.argsort(-pred[:, 4], kind="stable")
                sc = pred[order, 4]
            else:
                order = np.zeros(0, dtype=int)
                sc = np.zeros(0)
            hits = {}
            if pred.shape[0] == 0 or fr["n_gt"] == 0:
                for t in THRESHOLDS:
                    hits[t] = np.zeros(pred.shape[0], dtype=bool)
            else:
                mraw = iou_matrix(pred[:, :4], fr["gt"])
                for t in THRESHOLDS:
                    m = mraw >= t
                    taken = np.zeros(fr["n_gt"], dtype=bool)
                    hit = np.zeros(pred.shape[0], dtype=bool)
                    for i in order:
                        cand = np.where(m[i])[0]
                        cand = cand[~taken[cand]]
                        if cand.size:
                            taken[cand[np.argmax(m[i, cand])]] = True
                            hit[i] = True
                    hits[t] = hit[order]
            rec[arm] = {"scores": sc, "hits": hits}
        out.append(rec)
    return out


def precompute_recall(
    frames: list[dict], arms: tuple[str, ...], max_fp: int
) -> list[dict]:
    out = []
    for fr in frames:
        rec = {}
        for arm in arms:
            pred = fr[arm]
            keep = pred[pred[:, 4] >= 0.25]
            keep = (
                keep[np.argsort(-keep[:, 4], kind="stable")] if keep.shape[0] else keep
            )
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
                rec[arm] = 1.0 if fp <= max_fp else 0.0
            else:
                rec[arm] = 1.0 if (fp <= max_fp and tp > 0) else 0.0
        out.append(rec)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()

    rows = [json.loads(l) for l in Path(args.features).read_text().splitlines()]
    seqs = sorted({r["seq"] for r in rows})
    CALIB = ("data5", "data11")
    HEAD = "data18"
    train_seqs = [s for s in seqs if s not in CALIB and s != HEAD]
    tr_rows = [r for r in rows if r["seq"] in train_seqs]
    CANON = MOTION_FEATS + TRACK_FEATS

    def vec(r: dict) -> list[float]:
        x1, y1, x2, y2 = r["box"]
        diag = max(float(np.hypot(x2 - x1, y2 - y1)), EPS)
        dr = min(r["belt_disp_mag1"] / diag, 1.0)
        return [
            float(r["cam_persist2"]),
            min(r["belt_disp_mag1"] / diag, 1.0),
            float(r["flow_consistency"]),
            float(r["persist"]) * (1.0 - dr),
        ] + [float(r[f]) for f in TRACK_FEATS]

    gt_lists: dict[str, list[list[float]]] = {}
    with (
        Path(args.features).with_name(Path(args.features).stem + "_gt.csv").open() as fh
    ):
        for row in csv.DictReader(fh):
            gt_lists.setdefault(row["name"], []).append(
                [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
            )
    by_name: dict[str, list[dict]] = {}
    for r in rows:
        by_name.setdefault(r["name"], []).append(r)

    clf = LogisticRegression(C=1.0, class_weight=None, random_state=0, max_iter=1000)
    clf.fit(
        np.array([vec(r) for r in tr_rows]), np.array([r["label"] for r in tr_rows])
    )

    head_frames = []
    for name, cands in by_name.items():
        if cands[0]["seq"] != HEAD:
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

    arms = ("single", "fused")
    pre_ap = precompute_ap(head_frames, arms)
    pre_r1 = precompute_recall(head_frames, arms, 1)
    pre_r2 = precompute_recall(head_frames, arms, 2)
    n = len(head_frames)
    idx = np.arange(n)
    rng = np.random.RandomState(0)

    def stats(sample: np.ndarray) -> dict:
        return {
            "ap50_f": ap_at(
                np.concatenate([pre_ap[i]["fused"]["scores"] for i in sample]),
                np.concatenate([pre_ap[i]["fused"]["hits"][0.5] for i in sample]),
                sum(pre_ap[i]["n_gt"] for i in sample),
            )
            - ap_at(
                np.concatenate([pre_ap[i]["single"]["scores"] for i in sample]),
                np.concatenate([pre_ap[i]["single"]["hits"][0.5] for i in sample]),
                sum(pre_ap[i]["n_gt"] for i in sample),
            ),
            "ap5095_f": float(
                np.mean(
                    [
                        ap_at(
                            np.concatenate(
                                [pre_ap[i]["fused"]["scores"] for i in sample]
                            ),
                            np.concatenate(
                                [pre_ap[i]["fused"]["hits"][t] for i in sample]
                            ),
                            sum(pre_ap[i]["n_gt"] for i in sample),
                        )
                        - ap_at(
                            np.concatenate(
                                [pre_ap[i]["single"]["scores"] for i in sample]
                            ),
                            np.concatenate(
                                [pre_ap[i]["single"]["hits"][t] for i in sample]
                            ),
                            sum(pre_ap[i]["n_gt"] for i in sample),
                        )
                        for t in THRESHOLDS
                    ]
                )
            ),
            "rec1_f": float(np.mean([pre_r1[i]["fused"] for i in sample]))
            - float(np.mean([pre_r1[i]["single"] for i in sample])),
            "rec2_f": float(np.mean([pre_r2[i]["fused"] for i in sample]))
            - float(np.mean([pre_r2[i]["single"] for i in sample])),
        }

    point = stats(idx)
    draws = {k: [] for k in point}
    for _ in range(args.draws):
        s = stats(rng.choice(idx, size=n, replace=True))
        for k in draws:
            draws[k].append(s[k])
    ci = {}
    for k, v in draws.items():
        lo, hi = np.quantile(v, [0.025, 0.975])
        ci[k] = {"point": point[k], "lo": float(lo), "hi": float(hi)}

    def pooled_ap(arm: str, lo: float) -> float:
        scores, matched_all, n_gt = [], [], 0
        for i in idx:
            rec = pre_ap[i][arm]
            n_gt += pre_ap[i]["n_gt"]
            scores.extend(rec["scores"].tolist())
            matched_all.extend(rec["hits"][lo].tolist())
        return ap_at(np.array(scores), np.array(matched_all, dtype=bool), n_gt)

    report = {
        "n_frames": n,
        "ap50_single": pooled_ap("single", 0.5),
        "ap50_fused": pooled_ap("fused", 0.5),
        "ap5095_single": float(np.mean([pooled_ap("single", t) for t in THRESHOLDS])),
        "ap5095_fused": float(np.mean([pooled_ap("fused", t) for t in THRESHOLDS])),
        "bootstrap_ci95_fused_minus_single": ci,
        "draws": args.draws,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
