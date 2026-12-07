#!/usr/bin/env python3
"""Decode selected data26 failure-case frames (27, 36) from the archive
JSONs to JPEGs for the qualitative figure."""

import base64
import json
from pathlib import Path

SRC = Path("/root/json_test/BeltCrack9kd/json/test/data26")
OUT = Path("/root/rivermind-data/runs/failure_frames")
OUT.mkdir(exist_ok=True)
for fid in (27, 36, 8):
    j = json.load(open(SRC / f"{fid}.json"))
    img = base64.b64decode(j["imageData"])
    (OUT / f"data26_{fid:05d}.jpg").write_bytes(img)
    print(
        fid,
        len(img),
        j.get("imageWidth"),
        j.get("imageHeight"),
        len(j.get("shapes", [])),
    )
