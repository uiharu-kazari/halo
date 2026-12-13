"""Run secondary paired probes without changing the primary score or its decoding algorithm."""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

from evaluate import generate, load, merge
from report import group_outcomes, paired, read, responses, summarize
from routing import prompt


def corrupted(row, index, mode):
    """Shuffle one input channel. Always evaluate against the original underlying problem."""
    times, due = row["times"], row["due"]
    order = list(range(1, len(due) + 1))
    rng = random.Random(1367 + index)
    while any(i == j for i, j in enumerate(order, 1)):
        rng.shuffle(order)
    if mode == "misaligned_costs":
        ids = [0, *order]
        messages = prompt([[times[i][j] for j in ids] for i in ids], due)
    elif mode == "misaligned_deadlines":
        messages = prompt(times, [due[i - 1] for i in order])
    else:
        raise ValueError(mode)
    return {**row, "messages": messages}


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--adapter", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["plain", "two_shot", "hybrid", "free", "misaligned_costs", "misaligned_deadlines"],
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    original = read(args.directory / f"{args.split}.jsonl")
    demos = [msg for ex in read(args.directory / "expert.jsonl")[:2] for msg in ex["messages"][1:]]
    model, tokenizer = load()
    result = {"seeds": args.seeds}
    baselines = {}
    for name in ("base", "trained"):
        if name == "trained":
            model = merge(model, args.adapter)
        for mode in args.modes:
            if mode in ("misaligned_deadlines", "misaligned_costs"):
                queries = [corrupted(r, i, mode) for i, r in enumerate(original)]
            elif mode in ("plain", "free", "hybrid", "two_shot"):
                queries = original
            else:
                raise ValueError(mode)
            series = []
            for seed in args.seeds:
                out = args.output / f"{mode}-{name}-{seed}.jsonl"
                generate(
                    model,
                    tokenizer,
                    queries,
                    96,
                    seed,
                    out,
                    constrained=mode != "free",
                    reachability=mode == "hybrid",
                    demos=demos if mode == "two_shot" else (),
                )
                series.append(group_outcomes(original, responses(original, out)))
            result.setdefault(mode, {})[name] = summarize(series)
            if name == "base":
                baselines[mode] = series
            else:
                result[mode]["paired"] = paired(baselines[mode], series)
            sys.stdout.write(f"{mode} {name} {result[mode][name]['overall']}\n")
            (args.output / "controls.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
