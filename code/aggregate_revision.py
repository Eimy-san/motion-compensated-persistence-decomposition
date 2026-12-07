"""Aggregate R3 seed-replication outputs into mean±range (descriptive only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def agg(vals):
    return {
        "values": vals,
        "mean": sum(vals) / len(vals),
        "min": min(vals),
        "max": max(vals),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.runs)

    report = {"protocol": "REVIEW_REVISION_PROTOCOL.md (frozen 2026-11-30)"}
    for extra in (
        "native_anchor.json",
        "eval_val_pool_s0.summary.json",
        "h1_wilson.json",
    ):
        p = root / extra
        if p.exists():
            report[extra.replace(".json", "").replace(".summary", "")] = json.loads(
                p.read_text()
            )

    singles, temporals, h1p, h1n, deltas, fuseds, rules = {}, {}, {}, {}, {}, {}, {}
    for s in (8, 9, 10):
        ra_p = root / f"route_a_s{s}.json"
        fv_p = root / f"fusion_v2_s{s}.json"
        if ra_p.exists():
            ra = json.loads(ra_p.read_text())
            singles[s] = ra["ap"]["overall_single"]
            temporals[s] = ra["ap"]["overall_temporal"]
        if fv_p.exists():
            fv = json.loads(fv_p.read_text())
            h1p[s] = fv["h1"]["precision_persistent2"]
            h1n[s] = fv["h1"]["precision_nonpersistent"]
            deltas[s] = fv["decision"]["headline_fused_minus_single"]
            fuseds[s] = fv["ap"]["headline"]["fused"]
            rules[s] = fv["ap"]["headline"]["rule"]
    if singles:
        report["route_a_single_pooled18"] = agg(list(singles.values()))
        report["route_a_temporal_pooled18"] = agg(list(temporals.values()))
    if h1p:
        report["h1_precision_persistent2"] = agg(list(h1p.values()))
        report["h1_precision_nonpersistent"] = agg(list(h1n.values()))
        report["h2_headline_fused_minus_single"] = agg(list(deltas.values()))
        report["h2_headline_fused"] = agg(list(fuseds.values()))
        report["h2_headline_rule"] = agg(list(rules.values()))
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
