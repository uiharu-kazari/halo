"""Certify exact route labels using branch and bound, independently of the dynamic program.

Each unfinished tour still has to leave its current node and every unvisited node exactly
once. The sum of their cheapest outgoing edges is a lower bound. Prune only on strict
excess to count ties. The check needs no triangle inequality, cached DP states or GPU.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from audit_data import parse_input, stream

EXPERTS = ("distinct", "scale", "repeat", "expert", "fresh", "augmented", "oracle")
CHECKS = ("rollout", "dev", "test", "street")


def certify(times, due, order, multiplicity=1):
    """Verify the witness and count all equally fast tours. Fail at the first improvement."""
    n = len(due)
    nodes = tuple(range(1, n + 1))
    if sorted(order) != list(nodes):
        raise ValueError("Label is not a permutation")
    previous, clock = 0, 0
    for stop in order:
        clock += times[previous][stop]
        if clock > due[stop - 1]:
            raise ValueError("Label misses a deadline")
        previous = stop
    budget = clock + times[previous][0]
    cheapest = [min(v for j, v in enumerate(row) if j != i) for i, row in enumerate(times)]
    incoming = [min(row[j] for i, row in enumerate(times) if i != j) for j in nodes]
    latest = [limit - leg for limit, leg in zip(due, incoming, strict=True)]
    ties = 0

    def search(pos, time, left, bound):
        nonlocal ties
        if time + bound > budget:
            return
        if not left:
            total = time + times[pos][0]
            if total < budget:
                raise ValueError(f"Faster feasible tour found ({total} < {budget})")
            if total == budget:
                ties += 1
            return
        for j in left:
            if time > latest[j - 1]:
                return
        remaining = bound - cheapest[pos]
        for i, j in enumerate(left):
            arrival = time + times[pos][j]
            if arrival <= due[j - 1] and arrival + remaining <= budget:
                search(j, arrival, left[:i] + left[i + 1 :], remaining)

    search(0, 0, nodes, sum(cheapest))
    if ties != multiplicity:
        raise ValueError(f"Expected {multiplicity} optimal tours, found {ties}")
    return budget


def validate(directory, splits):
    seen = {}
    report = {}
    for split in splits:
        source = directory / f"{split}.jsonl"
        digest = hashlib.sha256()
        rows, distinct, ties = 0, 0, 0
        for row in stream(source):
            messages = row["messages"]
            target = messages[2]["content"] if split in EXPERTS else " ".join(chr(i + 64) for i in row["target"])
            identity = hashlib.sha256(messages[1]["content"].encode()).digest()
            count = row.get("optima", 1)
            if identity not in seen:
                times, due = parse_input(messages)
                sequence = [ord(c) - 64 for c in target.split(" ")]
                best = certify(times, due, sequence, count)
                seen[identity] = (target, best, count)
                distinct += 1
            label, total, actual = seen[identity]
            if target != label or count != actual or row.get("best", total) != total:
                raise ValueError(f"Inconsistent label in {split} at row {rows}")
            rows += 1
            ties += int(count > 1)
            digest.update(identity)
            digest.update(f"/{total}/{count}\n".encode())
        report[split] = {"rows": rows, "new_prompts": distinct, "tied_rows": ties, "cost_digest": digest.hexdigest()}
        logging.info("%s %s", split, report[split])
    return {"unique_prompts": len(seen), "rows": sum(v["rows"] for v in report.values()), "files": report}


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--splits", nargs="+", choices=EXPERTS + CHECKS, default=EXPERTS + CHECKS)
    args = parser.parse_args()
    result = validate(args.directory, args.splits)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
