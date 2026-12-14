"""Exploratory replays that motivated the study. None of these maps enter the fresh estimates."""

import argparse
import json
from pathlib import Path

import numpy as np
from handoff import handoff
from handoff_score import SEEDS, draws, evaluate, stats
from report import read, responses
from routing import read_route

TEST = {
    "base": "test/base",
    "sft": "confirm/scale/trained",
    "grpo": "test/trained",
    "repeat": "confirm/repeat/trained",
    "direct_grpo": "controls/hybrid-trained",
    "stale": "confirm/scale-stale/trained",
    "refreshed": "confirm/scale-refreshed/trained",
    "uniform": "confirm/scale-uniform/trained",
}
STREET = {"base": "street/base", "grpo": "street/trained"}


def explore(folder, split, files, variants):
    rows = read(folder / f"{split}.jsonl")
    n = len(rows) // variants
    arrays = {}
    for name, source in files.items():
        groups = [responses(rows, folder / "evaluation" / f"{source}-{s}.jsonl") for s in SEEDS]
        modes = ("plain", "handoff1", "handoff2") if name in {"base", "grpo", "sft", "direct_grpo"} else ("handoff2",)
        for mode in modes:
            outcomes = []
            for row, proposals in zip(rows, zip(*groups, strict=True), strict=True):
                for text in proposals:
                    path = read_route(text)
                    if mode != "plain":
                        path, _ = handoff(row["times"], row["due"], path, pairs=mode == "handoff2")
                    outcomes.append(evaluate(row, path))
            arrays[f"{name}.{mode}"] = np.array(outcomes).reshape(n, variants, 3, 3)
    for rule in ("direct", "pair"):
        outcomes = [evaluate(r, handoff(r["times"], r["due"], pairs=rule == "pair")[0]) for r in rows]
        arrays[f"rule.{rule}"] = np.array(outcomes).reshape(n, variants, 1, 3)
    systems = {k: stats(v) for k, v in arrays.items()}
    estimate = {}
    rng = draws(n)
    for k in ("rule.pair", "base.handoff2", "sft.handoff2", "repeat.handoff2", "grpo.plain"):
        if k not in arrays:
            continue
        diff = (arrays["grpo.handoff2"] - arrays[k]).mean(axis=(1, 2))
        ci = np.percentile(rng @ diff / n, [2.5, 97.5], axis=0)
        estimate[k] = np.vstack([diff.mean(axis=0), ci]).tolist()
    return {"maps": n, "systems": systems, "grpo_handoff2_minus_reference": estimate}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    info = {
        "scope": "Exploratory replay of old answers. Hypothesis generation only. No fresh decoding.",
        "source": "Iona401/RouteShift@c8efc4d71a94fee734c36305a8a97dba1950c05b",
        "rates": "Rows are mean, p2.5 and p97.5. Columns are on-time fraction, optimal fraction and reward.",
        "intervals": "Whole-map bootstrap recomputed with the follow-up estimator. Pilot intervals can differ slightly.",
        "test": explore(args.archive, "test", TEST, 3),
        "street": explore(args.archive, "street", STREET, 1),
    }
    args.output.write_bytes((json.dumps(info, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
