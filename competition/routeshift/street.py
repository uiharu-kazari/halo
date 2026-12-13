"""Transfer probe on weighted directed streets, independent of the paired-map generator."""

import argparse
import json
import logging
import random
from pathlib import Path
from statistics import fmean

from generate import fingerprint
from prepare import dump
from report import RULES, heuristic, metrics, paired, read, responses
from routing import optimum, prompt, score, verify

SIDE = 6


def streets(rng, side=SIDE):
    """Independent costs by direction on adjacent grid nodes. Save every direct edge for replay."""
    edges = []
    for u in range(side * side):
        for offset, allowed in [(1, u % side < side - 1), (side, u // side < side - 1)]:
            if allowed:
                edges.append((u, u + offset, rng.randint(1, 6)))
                edges.append((u + offset, u, rng.randint(1, 6)))
    return edges


def distances(edges, stops, side=SIDE):
    """Floyd-Warshall travel times. Crossing a node in transit does not complete a delivery."""
    n = side * side
    matrix = [[0 if a == b else 10_000 for a in range(n)] for b in range(n)]
    for u, v, w in edges:
        matrix[u][v] = w
    for k, via in enumerate(matrix):
        for row in matrix:
            leg = row[k]
            for j, rest in enumerate(via):
                if leg + rest < row[j]:
                    row[j] = leg + rest
    return [[matrix[i][j] for j in stops] for i in stops]


def make_case(rng, size, idx):
    edges = streets(rng)
    stops = rng.sample(range(SIDE**2), size + 1)
    times = distances(edges, stops)
    # A uniformly random witness guarantees feasibility without rejection or a uniqueness filter.
    witness = rng.sample(range(1, size + 1), size)
    arrivals = verify(times, [10_000] * size, witness)["arrivals"]
    due = [0] * size
    for j, minute in zip(witness, arrivals, strict=True):
        due[j - 1] = 20 * ((minute + 19) // 20)
    best, target, count = optimum(times, due)
    return {
        "map": f"street-{idx:05}",
        "variant": "original",
        "kind": "street",
        "edges": edges,
        "points": stops,
        "times": times,
        "due": due,
        "best": best,
        "target": list(target),
        "optima": count,
        "messages": prompt(times, due),
    }


def summarize(data, folder):
    runs = {}
    out = {"maps": len(data), "nonunique": sum(r["optima"] > 1 for r in data)}
    for name in ("base", "trained", *RULES):
        trials = (
            [[heuristic(r, name) for r in data]]
            if name in RULES
            else [responses(data, folder / f"{name}-{seed}.jsonl") for seed in (42, 43, 44)]
        )
        groups = [
            [{"map": r["map"], "scores": [score(r, s)]} for r, s in zip(data, texts, strict=True)] for texts in trials
        ]
        runs[name] = groups
        outcomes = [item["scores"][0] for run in groups for item in run]
        out[name] = {
            **metrics(outcomes),
            "seed_rewards": [fmean(item["scores"][0]["reward"] for item in run) for run in groups],
        }
    out["paired"] = paired(runs["base"], runs["trained"])
    return out


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--seed", type=int, default=19771)
    parser.add_argument("--count", type=int, default=384)
    args = parser.parse_args()
    if args.predictions:
        result = summarize(read(args.data), args.predictions)
        (args.predictions / "street.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        logging.info("Street transfer %s", result)
    else:
        rng = random.Random(args.seed)
        rows = [make_case(rng, i % 6 + 5, i) for i in range(args.count)]
        if len({fingerprint(r["times"]) for r in rows}) != len(rows):
            raise ValueError("Street generator produced duplicate maps")
        dump(args.data, rows)
        logging.info("Wrote %d directed maps to %s", args.count, args.data)


if __name__ == "__main__":
    main()
