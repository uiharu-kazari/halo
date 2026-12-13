"""Expand the expert stream or control for the update budget by recycling its first block."""

import argparse
import logging
import random
from pathlib import Path

from expand import matrix_key
from generate import examples, fingerprint
from prepare import dump
from report import read

BLOCK = 36_864


def schedule(mode, seen, block=BLOCK):
    """Match stop count, geometry family and deadline variant at every position.

    Each block ends on a full cycle of the six size x geometry combinations.
    The repeat and distinct arms receive the same permutation of row indices.
    """
    if block % 6:
        raise ValueError("Expected full cycles of the training strata")
    count = block * (4 if mode == "distinct" else 1)
    records = list(examples("expert", count, seen))
    if mode == "repeat":
        records *= 4
    random.Random(107).shuffle(records)
    return records


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=["scale", "repeat", "distinct"], default="scale")
    args = parser.parse_args()
    path = args.directory
    seen = set()
    records = schedule(args.mode, seen)
    if not {matrix_key(r) for r in read(path / "expert.jsonl")} <= seen:
        raise ValueError("The small run must be a subset of the large run")
    for split in ("rollout", "dev", "test"):
        if (path / f"{split}.jsonl").is_file():
            keys = {fingerprint(row["times"]) for row in read(path / f"{split}.jsonl")}
            if seen & keys:
                raise ValueError(f"Scaling run overlaps {split}")
    dump(path / f"{args.mode}.jsonl", records)
    logging.info("%d maps, %d demonstrations", len(seen), len(records))


if __name__ == "__main__":
    main()
