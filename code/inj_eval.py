"""Injection-protocol evaluation (INJECTION_PROTOCOL, frozen).

Calibration half: fid<250 (artifact set A); headline half: fid>=250 (set B).
Arms: single, fused (frozen anchored form), B1 track-EMA smoothing,
B2 track-length threshold filter, B3 static-region suppression.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression

from fusion_v5_track import EPS, TRACK_FEATS, MOTION_FEATS, evaluate, iou_matrix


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


def build_tracks(rows: list[dict]) -> dict[tuple[str, int, tuple], dict]:
    """Greedy belt-frame forward tracking over the whole stream (frame order).

    A candidate's box shifted by disp1 is its predicted position at t-1;
    match to active tracks at IoU >= 0.3 (greedy best-first). Returns per-row
    EMA score (B1) and track length (B2) keyed by (name, fid, box tuple).
    """
    by_frame: dict[int, list[dict]] = {}
    for r in rows:
        by_frame.setdefault(r["fid"], []).append(r)
    active: list[dict] = []
    out: dict[tuple[str, int, tuple], dict] = {}
    for fid in sorted(by_frame):
        cands = sorted(by_frame[fid], key=lambda r: (r["box"][1], r["box"][0]))
        used = set()
        matches = []
        for i, c in enumerate(cands):
            box = np.array(c["box"])
            disp = np.array(c.get("disp1", [0.0, 0.0]))
            comp = np.array(
                [box[0] - disp[0], box[1] - disp[1], box[2] - disp[0], box[3] - disp[1]]
            )
            best_j, best_iou = -1, 0.3
            for j, tr in enumerate(active):
                if j in used:
                    continue
                m = iou_matrix(comp[None, :], np.array(tr["box"])[None, :])[0, 0]
                if m > best_iou:
                    best_iou, best_j = m, j
            if best_j >= 0:
                used.add(best_j)
                matches.append((i, best_j))
            else:
                matches.append((i, None))
        new_active = []
        for i, j in matches:
            c = cands[i]
            if j is None:
                tr = {"box": list(c["box"]), "scores": [], "len": 1}
            else:
                tr = active[j]
                tr["box"] = list(c["box"])
                tr["len"] += 1
            tr["scores"].append(float(c["own_score"]))
            out[(c["name"], c["fid"], tuple(c["box"]))] = {
                "ema": float(np.mean(tr["scores"][-5:])),
                "len": tr["len"],
            }
            new_active.append(tr)
        active = new_active
    return out


def static_mask_suppress(
    rows: list[dict], frames_dir: Path, k: int = 5
) -> dict[tuple[str, int, tuple], float]:
    """B3: suppress detections whose centre lies in a low-difference (static) region."""
    imgs = sorted(frames_dir.glob("*.jpg"))
    by_fid = {int(p.stem.split("_")[1]): p for p in imgs}
    out: dict[tuple[str, int, tuple], float] = {}
    history: list[np.ndarray] = []
    for fid in sorted(by_fid):
        im = cv2.imread(str(by_fid[fid]))
        if im is None:
            raise SystemExit(f"cannot read {by_fid[fid]}")
        small = cv2.resize(im, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if len(history) >= k:
            med = np.median(np.stack(history[-k:]), axis=0)
            diff = np.abs(gray - med)
            static = diff < 6.0
            for r in [x for x in rows if x["fid"] == fid]:
                x1, y1, x2, y2 = r["box"]
                cx, cy = int((x1 + x2) / 2 * 0.25), int((y1 + y2) / 2 * 0.25)
                cy = min(cy, static.shape[0] - 1)
                cx = min(cx, static.shape[1] - 1)
                out[(r["name"], r["fid"], tuple(r["box"]))] = (
                    0.0 if static[cy, cx] else 1.0
                )
        history.append(gray)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = [json.loads(l) for l in Path(args.features).read_text().splitlines()]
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

    tracks = build_tracks(rows)
    static = static_mask_suppress(rows, Path(args.frames_dir))

    calib_rows = [r for r in rows if r["fid"] < 250]
    test_rows = [r for r in rows if r["fid"] >= 250]
    X = np.array([vec(r) for r in calib_rows])
    y = np.array([r["label"] for r in calib_rows])
    clf = LogisticRegression(C=1.0, class_weight=None, random_state=0, max_iter=1000)
    clf.fit(X, y)

    frames = []
    by_name: dict[str, list[dict]] = {}
    for r in rows:
        by_name.setdefault(r["name"], []).append(r)

    head_frames = []
    patch_fp = {a: 0 for a in ("single", "fused", "B1", "B2", "B3")}
    patch_tot = {a: 0 for a in patch_fp}
    for name, cands in by_name.items():
        if cands[0]["fid"] < 250:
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

        b1 = single.copy()
        b2 = single.copy()
        for i, c in enumerate(cands):
            tr = tracks.get(
                (c["name"], c["fid"], tuple(c["box"])),
                {"ema": float(c["own_score"]), "len": 1},
            )
            b1[i, 4] = 0.5 * c["own_score"] + 0.5 * tr["ema"]
            if tr["len"] >= 3:
                b2[i, 4] = 0.0
        b3 = single.copy()
        for i, c in enumerate(cands):
            s = static.get((c["name"], c["fid"], tuple(c["box"])), 1.0)
            b3[i, 4] = single[i, 4] * s

        gt = np.array(gt_lists[name])
        fr = {
            "name": name,
            "gt": gt,
            "n_gt": gt.shape[0],
            "single": single,
            "fused": fused,
            "B1": b1,
            "B2": b2,
            "B3": b3,
        }
        head_frames.append(fr)

        # patch-FP accounting: candidates overlapping any headline-half patch location
        W, H = 3840, 2160
        locs = [
            (0.30, 0.25, 0.055, 0.10),
            (0.50, 0.60, 0.05, 0.09),
            (0.75, 0.80, 0.045, 0.08),
        ]
        pboxes = []
        for cx, cy, w, h in locs:
            pboxes.append(
                [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
            )
        pb = np.array(pboxes)
        for arm in patch_fp:
            keep = fr[arm][fr[arm][:, 4] >= 0.25]
            if keep.shape[0]:
                m = iou_matrix(keep[:, :4], pb)
                hit = (m >= 0.5).any(axis=1)
                patch_tot[arm] += int(hit.sum())
                unmatched = 0
                taken = np.zeros(len(pboxes), dtype=bool)
                order = np.argsort(-keep[:, 4], kind="stable")
                for i in order:
                    cand = np.where(m[i] >= 0.5)[0]
                    cand = cand[~taken[cand]]
                    if cand.size:
                        taken[cand[np.argmax(m[i, cand])]] = True
                    else:
                        unmatched += 1
                patch_fp[arm] += unmatched

    arms = ("single", "fused", "B1", "B2", "B3")
    report = {
        "calib_rows": len(calib_rows),
        "test_rows": len(test_rows),
        "weights": clf.coef_.ravel().tolist(),
        "intercept": float(clf.intercept_[0]),
    }
    report["ap_headline"] = {a: evaluate(head_frames, a) for a in arms}
    report["recall_fp"] = {
        f"fp{b}": {a: recall_at_fp(head_frames, a, b) for a in arms}
        for b in (1, 2, 5, 10)
    }
    report["patch_fp_unmatched_conf25"] = {a: [patch_fp[a], patch_tot[a]] for a in arms}

    def prec(key: str, value: float) -> tuple[float, int]:
        tp = n = 0
        for fr in head_frames:
            for c in by_name[fr["name"]]:
                if c["fid"] < 250 or c["own_score"] < 0.25 or float(c[key]) != value:
                    continue
                n += 1
                box = np.array(c["box"])
                if (
                    fr["gt"].shape[0]
                    and iou_matrix(box[None, :4], fr["gt"]).max() >= 0.5
                ):
                    tp += 1
        return (tp / n if n else 0.0, n)

    report["mechanism"] = {
        "cam_persistent_precision": prec("cam_persist2", 2.0),
        "belt_persistent_precision": prec("belt_persist", 2.0),
    }
    d = report["ap_headline"]["fused"] - report["ap_headline"]["single"]
    rec2 = report["recall_fp"]["fp2"]
    report["gates"] = {
        "I1_separation": report["mechanism"]["belt_persistent_precision"][0]
        - report["mechanism"]["cam_persistent_precision"][0],
        "I2_delta_ap": d,
        "I2_recall_ok": rec2["fused"] >= rec2["single"],
        "injection_pass": bool(
            (
                report["mechanism"]["belt_persistent_precision"][0]
                - report["mechanism"]["cam_persistent_precision"][0]
            )
            >= 0.05
            and d >= 0.01
            and rec2["fused"] >= rec2["single"]
        ),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
