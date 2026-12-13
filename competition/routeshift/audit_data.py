"""Audit route splits after all demonstration, rollout and control files have been materialized."""

import argparse
import hashlib
import itertools
import json
import logging
from collections import Counter
from pathlib import Path

from generate import fingerprint
from routing import answer, optimum, prompt, read_route, verify


def stream(file):
    with file.open(encoding="utf-8") as data:
        for line in data:
            yield json.loads(line)


def parse_input(messages):
    lines = messages[1]["content"].splitlines()
    times = [list(map(int, row.split()[1:])) for row in lines[3:]]
    due = [int(entry.split("=")[-1]) for entry in lines[0].split()[1:]]
    if messages[:2] != prompt(times, due):
        raise ValueError("Noncanonical prompt")
    return times, due


def near_keys(matrix):
    """One changed directed or undirected edge affects at most two outgoing rows.

    Removing the affected rows and sorting the remaining rows and their values gives
    at least one shared key, independent of stop names. This can also flag unrelated
    maps and does not detect arbitrary semantic similarity.
    """
    rows = sorted(tuple(sorted(row)) for row in matrix)
    yield from itertools.combinations(rows, len(rows) - 2)


def evaluation_keys(directory, split):
    by_map = {}
    for row in stream(directory / f"{split}.jsonl"):
        times, due = parse_input(row["messages"])
        if (times, due) != (row["times"], row["due"]):
            raise ValueError("Prompt does not match the scored problem")
        if optimum(times, due) != (row["best"], tuple(row["target"]), row.get("optima", 1)):
            raise ValueError("Wrong stored optimum")
        key = fingerprint(times)
        if by_map.setdefault(row["map"], key) != key:
            raise ValueError("Invalid variant")
        if row["variant"] == "original":
            yield row
    if len(set(by_map.values())) != len(by_map):
        raise ValueError("Duplicate evaluation maps")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(directory, splits):
    index, exact, near = {}, set(), set()
    counts = {}
    for split in splits:
        rows = list(evaluation_keys(directory, split))
        for row in rows:
            key = fingerprint(row["times"])
            if key in exact:
                raise ValueError("Overlap across eval splits")
            exact.add(key)
            for candidate in near_keys(row["times"]):
                index.setdefault(candidate, set()).add(row["map"])
        counts[split] = len(rows)
    training, per_file, unique = set(), {}, {}
    for name in ("distinct", "scale", "repeat", "expert", "rollout", "fresh", "augmented", "rejection", "oracle"):
        names = Counter()
        for row in stream(directory / f"{name}.jsonl"):
            messages = row["messages"]
            times, due = parse_input(messages)
            if len(messages) == 3:
                text = messages[-1]["content"]
                route = read_route(text)
                if answer(route) != text or not verify(times, due, route)["feasible"]:
                    raise ValueError("Invalid supervised route")
            key = fingerprint(times)
            if key in exact:
                raise ValueError(f"Overlap between {name} and evaluation")
            if key not in training:
                for candidate in near_keys(times):
                    near.update((key, k) for k in index.get(candidate, ()))
            training.add(key)
            names[key] += 1
        per_file[name] = len(names)
        unique[name] = set(names)
        if name in ("distinct", "scale", "repeat", "expert") and set(names.values()) != {8 if name == "repeat" else 2}:
            raise ValueError(f"Unexpected map counts in {name}")
    if not unique["expert"] < unique["scale"] == unique["repeat"] < unique["distinct"]:
        raise ValueError("Incorrect expert subsets")
    if unique["distinct"] & unique["rollout"]:
        raise ValueError("Experts and candidate prompts overlap")
    for name in (
        "candidates",
        "large_candidates",
        "groups",
        "stale",
        "refreshed",
        "power",
        "bonus",
        "dpo",
        "collapse",
        "uniform",
    ):
        keys = {fingerprint(parse_input(group["prompt"])[0]) for group in stream(directory / f"{name}.jsonl")}
        per_file[name] = len(keys)
        if not keys <= unique["rollout"]:
            raise ValueError(f"Unexpected prompt in {name}")
    return {
        "splits": counts,
        "distinct_training_matrices": len(training),
        "unique_matrices_per_file": per_file,
        "overlap": len(training & exact),
        "potential_near_matches": sorted(near),
        "sha256": {p.name: sha256(p) for p in sorted(directory.glob("*.jsonl"))},
    }


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--splits", nargs="+", default=["dev", "test", "street"])
    args = parser.parse_args()
    result = audit(args.directory, args.splits)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logging.info(
        "Matrices=%d potential near matches=%d",
        result["distinct_training_matrices"],
        len(result["potential_near_matches"]),
    )


if __name__ == "__main__":
    main()
