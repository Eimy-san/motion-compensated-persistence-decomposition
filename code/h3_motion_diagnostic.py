"""H3 diagnostic (REVIEW... no - NEW_DIRECTION protocol): does flow magnitude
decompose the persistence-precision confounder? Train-sequence candidates
from the archived seed-0 fusion_features.jsonl. Pure read-only analysis."""
import json
from pathlib import Path
from collections import defaultdict

CALIB = ("data5", "data11")
HEADLINE = "data18"

rows = []
with open("/root/fusion_features.jsonl") as fh:
    for line in fh:
        r = json.loads(line)
        if r["seq"] in CALIB or r["seq"] == HEADLINE:
            continue
        rows.append(r)

flows = sorted(r["flow_mag"] for r in rows)
med = flows[len(flows)//2]
q1, q3 = flows[len(flows)//4], flows[3*len(flows)//4]

def prec(sub):
    n = len(sub)
    tp = sum(1 for r in sub if int(r["label"]) == 1)
    return tp, n, (tp / n if n else float("nan"))

buckets = defaultdict(list)
for r in rows:
    f = r["flow_mag"]
    fb = "low" if f <= q1 else ("mid" if f <= q3 else "high")
    buckets[(r["persist"], fb)].append(r)

print(f"n={len(rows)} flow_mag median={med:.2f} q1={q1:.2f} q3={q3:.2f}")
print(f"{'persist':>7} {'flowbucket':>10} {'tp':>6} {'n':>7} {'precision':>9}")
for k in sorted(buckets):
    tp, n, p = prec(buckets[k])
    print(f"{k[0]:>7} {k[1]:>10} {tp:>6} {n:>7} {p:>9.4f}")

# key contrasts
p2low = prec(buckets.get((2, "low"), []))
p2high = prec(buckets.get((2, "high"), []))
p0high = prec(buckets.get((0, "high"), []))
print("\nKEY: persistent+low-flow (camera-static artifact):", p2low)
print("KEY: persistent+high-flow (belt-moving):", p2high)
print("KEY: nonpersistent+high-flow:", p0high)
# how much of persistent FP mass is low-flow?
pers = [r for r in rows if r["persist"] == 2]
low = [r for r in pers if r["flow_mag"] <= q1]
tp_p, n_p, _ = prec(pers)
tp_l, n_l, _ = prec(low)
print(f"\npersistent candidates: n={n_p} tp={tp_p}; low-flow share n={n_l} ({n_l/max(n_p,1):.1%})")
Path("/root/h3_motion_diagnostic.json").write_text(json.dumps({
    "median_flow": med, "q1": q1, "q3": q3,
    "buckets": {f"{k[0]}_{k[1]}": prec(v) for k, v in buckets.items()},
}, indent=2))
