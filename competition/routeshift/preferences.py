"""Create four strict winner/loser pairs per eight-way group for the DPO control."""

import argparse
import itertools
import json
import logging
import random
from pathlib import Path
from statistics import fmean

from prepare import dump
from report import read


def pair_indices(rewards, rng):
    """Make four cross-half pairs. Replace ties with a strict within-prompt preference."""
    if len(rewards) != 8 or max(rewards) == min(rewards):
        raise ValueError("Expected eight rewards with at least two different values")
    indices = list(range(8))
    rng.shuffle(indices)
    indices.sort(key=lambda i: rewards[i])
    strict = [(i, j) for i, j in itertools.permutations(indices, 2) if rewards[i] > rewards[j]]
    pairs = []
    replaced = 0
    for i, j in zip(indices[4:], indices[:4], strict=True):
        if rewards[i] > rewards[j]:
            pairs.append((i, j))
        else:
            pairs.append(rng.choice(strict))
            replaced += 1
    return pairs, replaced


def convert(groups):
    rng = random.Random(1560)
    output, ledger, gaps = [], [], []
    for g in groups:
        pairs, count = pair_indices(g["rewards"], rng)
        ledger.append({"pairs": pairs, "replaced": count})
        for winner, loser in pairs:
            chosen = g["completions"][winner]
            rejected = g["completions"][loser]
            if len(chosen[0]["content"]) != len(rejected[0]["content"]):
                raise ValueError("Unexpected candidate lengths")
            output.append({"prompt": g["prompt"], "chosen": chosen, "rejected": rejected})
            gaps.append(g["rewards"][winner] - g["rewards"][loser])
    stats = {
        "groups": len(groups),
        "pairs": len(output),
        "replaced": sum(x["replaced"] for x in ledger),
        "mean_gap": fmean(gaps),
        "route_letters": sum(len(a[side][0]["content"].split()) for a in output for side in ("chosen", "rejected")),
    }
    return output, ledger, stats


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    rows, ledger, stats = convert(read(path / "groups.jsonl"))
    dump(path / "dpo.jsonl", rows)
    dump(path / "pair_ids.jsonl", ledger)
    (path / "preference.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    logging.info("DPO preferences %s", stats)


if __name__ == "__main__":
    main()
