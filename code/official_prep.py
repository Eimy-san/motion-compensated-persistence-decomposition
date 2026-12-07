#!/usr/bin/env python3
"""E-O official-split preparation (frozen protocol, no re-splitting).

1. Rename decoded frames (literal-backslash LabelMe imagePaths) to
   canonical <seq>_<frame:05d>.jpg inside /root/official_flat/<seq>/.
2. Re-extract per-frame LabelMe JSONs from the on-disk RAR prefix and
   convert polygon shapes to YOLO-format label txts (class 0 = crack,
   boxes normalised by the json's own imageWidth/imageHeight).
Writes /root/official_prep_report.json.
"""

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

SEV = "/root/7zz"
RAR = "/root/eo_rar/BeltCrack9kd.part01.rar"
SRC = Path("/root/official_seqs")
FLAT = Path("/root/official_flat")
JSON_TMP = Path("/root/eo_json_tmp")
OUT = Path("/root/official_prep_report.json")
SPLITS = ("train", "val", "test")

# 1. rename decoded frames
report = {"frames": {}, "labels": {}, "json_fail": {}}
if SRC.exists():
    for seqdir in sorted(SRC.iterdir()):
        seq = seqdir.name
        dst = FLAT / seq
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(seqdir.iterdir()):
            m = re.search(r"(\d+)\.jpg$", f.name)
            if not m:
                continue
            target = dst / f"{seq}_{int(m.group(1)):05d}.jpg"
            if not target.exists():
                shutil.move(str(f), target)
            n += 1
        report["frames"][seq] = n
    shutil.rmtree(SRC)

# 2. extract jsons and convert to YOLO labels
for part in ["part01", "part02"]:
    subprocess.run(
        [
            SEV,
            "x",
            "-y",
            "-pcv205",
            "-o" + str(JSON_TMP),
            f"{RAR.replace('part01', part)}",
            "-ir!BeltCrack9kd/json/*",
        ],
        capture_output=True,
    )
for split in SPLITS:
    for seqdir in sorted((JSON_TMP / "BeltCrack9kd" / "json" / split).iterdir()):
        seq = seqdir.name
        lab = FLAT / seq / "labels_tmp"
        lab.mkdir(parents=True, exist_ok=True)
        ok = bad = 0
        for jf in sorted(seqdir.glob("*.json")):
            try:
                j = json.load(open(jf))
            except Exception:
                bad += 1
                continue
            W, H = j["imageWidth"], j["imageHeight"]
            lines = []
            for s in j.get("shapes", []):
                pts = s.get("points", [])
                if not pts:
                    continue
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                x1, x2 = max(0.0, min(xs)), min(float(W), max(xs))
                y1, y2 = max(0.0, min(ys)), min(float(H), max(ys))
                if x2 <= x1 or y2 <= y1:
                    continue
                cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            stem = Path(j.get("imagePath", "")).stem or jf.stem
            m = re.search(r"(\d+)$", stem)
            fid = int(m.group(1)) if m else None
            if fid is None:
                bad += 1
                continue
            (lab / f"{seq}_{fid:05d}.txt").write_text("\n".join(lines))
            ok += 1
        report["labels"][f"{split}/{seq}"] = {"ok": ok, "bad": bad}
shutil.rmtree(JSON_TMP, ignore_errors=True)
OUT.write_text(json.dumps(report, indent=2))
print(json.dumps(report["labels"], indent=1))
