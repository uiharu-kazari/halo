"""Compare repeated expert demonstrations with label augmentation and fresh maps."""

import argparse
import logging
import random
from pathlib import Path

from generate import build_map, fingerprint, rename
from prepare import dump
from report import read
from routing import answer


def supervised(row):
    return {"messages": [*row["messages"], {"role": "assistant", "content": answer(row["target"])}]}


def matrix_key(example):
    lines = example["messages"][1]["content"].splitlines()[3:]
    return fingerprint([list(map(int, line.split()[1:])) for line in lines])


def expand(selected, seen):
    """Keep the original block. Change only IDs or redraw maps with matching n, kind and variant."""
    renamer, sampler = random.Random(766), random.Random(767)
    augmented = [supervised(row) for row in selected]
    fresh = augmented.copy()
    permutations = [set() for _ in selected]
    for block in range(1, 8):
        for j, row in enumerate(selected):
            new = rename(renamer, row)
            while tuple(new["old_ids"]) in permutations[j]:
                new = rename(renamer, row)
            permutations[j].add(tuple(new["old_ids"]))
            augmented.append(supervised(new))
            cases = build_map(sampler, len(row["due"]), row["kind"], f"fresh-{block}-{j}", seen)
            fresh.append(supervised(cases[int(row["variant"] == "tight")]))
    return augmented, fresh


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    maps = {row["map"]: row for row in read(path / "rollout.jsonl")}
    selected = [maps[item["map"]] for item in read(path / "ledger.jsonl")]
    seen = {matrix_key(ex) for ex in read(path / "expert.jsonl")}
    seen.update(fingerprint(row["times"]) for row in maps.values())
    augmented, fresh = expand(selected, seen)
    for split in ("dev", "test"):
        if (path / f"{split}.jsonl").exists():
            other = {fingerprint(row["times"]) for row in read(path / f"{split}.jsonl")}
            if seen & other:
                raise ValueError(f"Training map overlaps {split}")
    for name, records in (("augmented", augmented), ("fresh", fresh)):
        if len({r["messages"][1]["content"] for r in records}) != len(records):
            raise ValueError(f"Repeated problem in {name}")
        dump(path / f"{name}.jsonl", records)
        logging.info("%s %d rows, %d original maps", name, len(records), len({matrix_key(r) for r in records}))


if __name__ == "__main__":
    main()
