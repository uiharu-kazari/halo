"""Eightfold expansion of the expert stream, including every initial expert map."""

import argparse
import logging
import random
from pathlib import Path

from expand import matrix_key
from generate import examples, fingerprint
from prepare import dump
from report import read


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    seen = set()
    records = list(examples("expert", 36864, seen))
    random.Random(107).shuffle(records)
    if not {matrix_key(r) for r in read(path / "expert.jsonl")} <= seen:
        raise ValueError("The small run must be a subset of the large run")
    for split in ("rollout", "dev", "test"):
        if (path / f"{split}.jsonl").is_file():
            keys = {fingerprint(row["times"]) for row in read(path / f"{split}.jsonl")}
            if seen & keys:
                raise ValueError(f"Scaling run overlaps {split}")
    dump(path / "scale.jsonl", records)
    logging.info("%d maps, %d demonstrations", len(seen), len(records))


if __name__ == "__main__":
    main()
