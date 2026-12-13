"""Recompute development rankings from saved generations. No test path is accepted."""

import argparse
import json
import logging
import re
from pathlib import Path

from report import group_outcomes, read, responses, summarize

SEEDS = (42, 43, 44)
STARTS = {"expert": 576, "scale": 4608, "repeat": 18432, "distinct": 18432}
CONTROLS = ("grpo", "rejection", "dpo", "oracle", "augmented", "fresh", "power", "bonus")
POOLS = ("stale", "refreshed")


def plan():
    """Only endpoints trained at seed 42 enter the selection rule."""
    arms = {}

    def add(name, recipe, steps, parent=None, seed=42, endpoint=True):
        key = name if seed == 42 else f"{name}.{seed}"
        arms[key] = {
            "recipe": recipe,
            "steps": steps,
            "parent": parent,
            "seed": seed,
            "eligible": endpoint and seed == 42,
            "total_steps": steps + STARTS.get(parent, 0),
        }

    for start, steps in STARTS.items():
        add(start, start, steps)
        if start != "expert":
            for step in range(steps // 4, steps, steps // 4):
                add(f"{start}.{step}", start, step, endpoint=False)
    for recipe in CONTROLS:
        for seed in SEEDS if recipe in ("grpo", "rejection") else (42,):
            add(recipe, recipe, 1024, "expert", seed)
    for start in STARTS:
        for pool in (*POOLS, "collapse", "uniform") if start == "scale" else POOLS:
            for seed in SEEDS if start in ("expert", "scale") else (42,):
                add(f"{start}-{pool}", pool, 1024, start, seed)
    return arms


def choose(table):
    expected = plan()
    if set(table) != set(expected):
        raise ValueError("Need the complete development matrix before ranking")

    def key(name):
        entry = expected[name]
        return -table[name]["overall"]["reward"], bool(entry["parent"]), entry["total_steps"], name

    ranked = sorted((k for k, a in expected.items() if a["eligible"]), key=key)
    best_supervised = next(k for k in ranked if k in STARTS)
    return {
        "selected": ranked[0],
        "supervised": best_supervised,
        "ranking": ranked,
        "confirmatory": sorted(
            {ranked[0], best_supervised, "scale", "scale-stale", "scale-refreshed", "scale-collapse", "scale-uniform"}
        ),
    }


def rank(directory):
    data = read(directory / "dev.jsonl")
    if len(data) != 432 or any(not r["map"].startswith("dev-") for r in data):
        raise ValueError("Expected 144 development triplets")
    table = {}
    for name, entry in plan().items():
        path = directory / "development" / name
        fingerprint = (path / "adapter.sha256").read_text().strip()
        if not re.fullmatch("[a-f0-9]{64}", fingerprint):
            raise ValueError(f"Bad checkpoint digest for {name}")
        runs = [group_outcomes(data, responses(data, path / f"trained-{seed}.jsonl")) for seed in SEEDS]
        summary = summarize(runs)
        if summary["overall"]["strict"] != 1.0:
            raise ValueError(f"Non-permutation at {name}")
        table[name] = {**entry, "sha256": fingerprint, **summary}
    return {**choose(table), "runs": table}


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = rank(args.directory)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logging.info("Selected %s. Confirmatory runs %s.", result["selected"], result["confirmatory"])


if __name__ == "__main__":
    main()
