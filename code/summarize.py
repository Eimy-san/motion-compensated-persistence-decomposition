"""Apply the predeclared screen decision to the two frozen evaluations."""

from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", required=True)
    parser.add_argument("--noise", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    clean = json.loads(open(args.clean).read())["conditions"]
    noise = json.loads(open(args.noise).read())["conditions"]

    noisy_conds = [c for c in noise if c.startswith("sigma")]
    paired = [noise[c]["AP50"] - clean[c]["AP50"] for c in noisy_conds]
    mean_adv = sum(paired) / len(paired)
    clean_drop = clean["clean"]["AP50"] - noise["clean"]["AP50"]

    passed = mean_adv >= 0.01 and clean_drop <= 0.01
    out = {
        "decision": "PASS" if passed else "FAIL",
        "mean_paired_noisy_AP50_advantage": mean_adv,
        "clean_AP50_drop": clean_drop,
        "rule": "PASS iff mean_adv >= +0.01 and clean_drop <= 0.01 (PROTOCOL.md)",
        "clean_arm": clean,
        "noise_arm": noise,
        "paired_noisy_deltas": {c: d for c, d in zip(noisy_conds, paired)},
        "note": "screen only; PASS is not evidence of a publishable method",
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
