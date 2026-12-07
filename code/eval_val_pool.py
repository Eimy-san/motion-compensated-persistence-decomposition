"""R1 of REVIEW_REVISION_PROTOCOL.md: val-only pooled AP via the frozen code.

Runs route_a_eval.main() unmodified except that the sequence listing is
restricted to the three validation sequences, so the matcher, fusion rule,
and reporting are byte-identical to the frozen pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import route_a_eval as rae

VAL_SEQS = {"data18", "data5", "data11"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    orig = rae.list_val_frames

    def restricted(images_dir):
        full = orig(images_dir)
        return {k: v for k, v in full.items() if k in VAL_SEQS}

    rae.list_val_frames = restricted
    rae.main()
    out = Path(args.out)
    data = json.loads(out.read_text())
    summary = {
        "weights": args.weights,
        "val_only": True,
        "overall_single": data["ap"]["overall_single"],
        "overall_temporal": data["ap"]["overall_temporal"],
        "key_frames": {
            s: data["ap"]["per_sequence"][s]["n_key_frames"]
            for s in data["ap"]["per_sequence"]
        },
    }
    Path(args.out + ".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
