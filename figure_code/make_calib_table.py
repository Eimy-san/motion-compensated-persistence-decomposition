#!/usr/bin/env python3
"""Generate the appendix calibration table (tables_calib.tex) from
calibration_s0.json (NLL-corrected rerun). Local, deterministic."""

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
d = json.load(open(Path("/Users/jingzeli/Documents/ScienceGuru Edu/智能制造-1/research_belt_train_v1_20261128/pilot_runs_local/ep_v1/calibration_s0.json")))
pools = d["pools"]

rows = []


def fmt(x):
    return f"{x:.3f}"


order = [
    "data18",
    "val",
    "test",
    "data19",
    "data20",
    "data21",
    "data22",
    "data23",
    "data24",
    "data25",
    "data26",
    "data27",
    "data28",
    "data29",
]
name = {"data18": "data18 (headline)", "val": "val (pooled)", "test": "test (pooled)"}
lines = [
    "\\begin{tabular}{l" + "r" * 12 + "}",
    "\\toprule",
    " & \\multicolumn{3}{c}{Single frame} & \\multicolumn{3}{c}{Platt} & \\multicolumn{3}{c}{Isotonic} & \\multicolumn{3}{c}{Anchored} \\\\",
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}",
    "Pool & ECE & Brier & NLL & ECE & Brier & NLL & ECE & Brier & NLL & ECE & Brier & NLL \\\\",
    "\\midrule",
]
for p in order:
    if p not in pools:
        continue
    po = pools[p]
    cells = [name.get(p, p)]
    for arm in ("single", "platt", "isotonic", "fused"):
        a = po[arm]
        cells += [fmt(a["ECE15"]), fmt(a["Brier"]), fmt(a["NLL"])]
    lines.append(" & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
out = BASE / "tables_calib.tex"
out.write_text("\n".join(lines) + "\n")
print("wrote", out, len(lines), "lines")
print("\n".join(lines[:8]))
