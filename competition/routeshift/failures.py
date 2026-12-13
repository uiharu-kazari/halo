"""Counterfactual training controls that hold every within-prompt reward fixed."""

import argparse
import json
import logging
import random
from pathlib import Path

from prepare import dump
from report import read
from routing import answer, score


def alternate_failures(row, group, mode, rng):
    """Keep all nonzero answers and all rewards. Change only the letters of late routes."""
    if row["messages"] != group["prompt"]:
        raise ValueError("Wrong prompt")
    texts = [c[0]["content"] for c in group["completions"]]
    bad = [text for text, value in zip(texts, group["rewards"], strict=True) if value == 0]
    if not bad:
        return group
    identities = list(dict.fromkeys(bad))
    if mode == "collapse":
        representative = rng.choice(bad)
        mapping = dict.fromkeys(identities, representative)
    elif mode == "uniform":
        # Each distinct mistake maps to a distinct uniformly sampled infeasible permutation.
        # Overlap with the source is allowed. This preserves the observed repetition pattern.
        stops = range(1, len(row["due"]) + 1)
        mapping = {}
        for text in identities:
            for _ in range(100_000):
                replacement = answer(rng.sample(stops, len(stops)))
                if replacement not in mapping.values() and score(row, replacement)["reward"] == 0:
                    mapping[text] = replacement
                    break
            else:
                raise ValueError("Could not draw an infeasible replacement")
    else:
        raise ValueError(mode)
    changed = [mapping.get(text, text) for text in texts]
    replays = [score(row, text) for text in changed]
    if [x["reward"] for x in replays] != group["rewards"] or not all(x["strict"] for x in replays):
        raise ValueError("Replacement changed the reward or the grammar")
    return {**group, "completions": [[{"role": "assistant", "content": text}] for text in changed]}


def describe(rows, original, groups):
    stats = {"changed_groups": 0, "changed_answers": 0, "unique_failures": 0, "failures": 0, "late_stops": 0}
    for row, source, result in zip(rows, original, groups, strict=True):
        if source["rewards"] != result["rewards"]:
            raise ValueError("Within-group rewards must remain fixed")
        stats["changed_groups"] += source != result
        unique = set()
        for before, after, reward in zip(source["completions"], result["completions"], result["rewards"], strict=True):
            if reward > 0 and before != after:
                raise ValueError("An on-time route changed")
            stats["changed_answers"] += before != after
            if reward == 0:
                text = after[0]["content"]
                unique.add(text)
                stats["failures"] += 1
                stats["late_stops"] += len(score(row, text)["late"])
        stats["unique_failures"] += len(unique)
    return stats


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    pool = {r["map"]: r for r in read(path / "rollout.jsonl")}
    rows = [pool[r["map"]] for r in read(path / "matched_ids.jsonl")]
    source = read(path / "stale.jsonl")
    stats = {"stale": describe(rows, source, source)}
    for mode in ("collapse", "uniform"):
        rng = random.Random(811)
        groups = [alternate_failures(r, g, mode, rng) for r, g in zip(rows, source, strict=True)]
        stats[mode] = describe(rows, source, groups)
        dump(path / f"{mode}.jsonl", groups)
    (path / "failures.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    logging.info("Failure controls %s", stats)


if __name__ == "__main__":
    main()
