"""Compare paired generations, resampling transcripts rather than treating seeds as independent."""

import argparse
import json
import random
import sys
from pathlib import Path
from statistics import fmean

from scoring import summary


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def paired(base, trained):
    if not base or len(base) != len(trained):
        raise ValueError("Expected the same number of runs on both sides")
    ids = [r["id"] for r in base[0]]
    if not ids or len(set(ids)) != len(ids) or any([r["id"] for r in run] != ids for run in base + trained):
        raise ValueError("Each run must contain the same ordered, unique examples")
    scores = [[fmean(r["exact"] for r in group) for group in zip(*runs, strict=True)] for runs in (base, trained)]
    diffs = [y - x for x, y in zip(*scores, strict=True)]
    rng = random.Random(277)
    samples = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(5000))
    return {
        "n": len(ids),
        "baseline": fmean(scores[0]),
        "trained": fmean(scores[1]),
        "change": fmean(diffs),
        "change_ci95": [samples[125], samples[4874]],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    data = {model: [read(args.path / f"{model}-{seed}.jsonl") for seed in args.seeds] for model in ("base", "trained")}
    report = {"seeds": args.seeds, "joint": paired(data["base"], data["trained"])}
    for name, runs in data.items():
        report[name] = [summary(r) for r in runs]
        report[name + "_all"] = summary([r for run in runs for r in run])
    if any(args.path.glob("*-retention.jsonl")):
        report["retention"] = paired(
            [read(args.path / "base-retention.jsonl")], [read(args.path / "trained-retention.jsonl")]
        )
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
