"""Pair the small- and large-expert rollouts on a common informative set."""

import argparse
import json
import logging
import random
from pathlib import Path
from statistics import fmean

from prepare import dump, eligible
from report import read


def match(prompts, old, new):
    pools = []
    for records in (old, new):
        kept, _ = eligible(prompts, records)
        pools.append({row["map"]: group for row, group in kept})
    ids = [row["map"] for row in prompts if all(row["map"] in pool for pool in pools)]
    random.Random(940).shuffle(ids)
    count = min(2048, (len(ids) // 32) * 32)
    if count < 1024:
        raise ValueError("Too few common groups for the matched comparison")
    return ids[:count], [[pool[k] for k in ids[:count]] for pool in pools], len(ids)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    path = parser.parse_args().directory
    prompts = read(path / "rollout.jsonl")
    ids, pools, intersection = match(prompts, read(path / "candidates.jsonl"), read(path / "large_candidates.jsonl"))
    dump(path / "matched_ids.jsonl", [{"map": k} for k in ids])
    summary = {"intersection": intersection, "used": len(ids), "updates": len(ids) // 2}
    for name, pool in zip(("stale", "refreshed"), pools, strict=True):
        dump(path / f"{name}.jsonl", pool)
        summary[name] = {
            "mean_candidate_reward": fmean(r for g in pool for r in g["rewards"]),
            "winner_reward": fmean(max(g["rewards"]) for g in pool),
            "distinct_per_group": fmean(len({c[0]["content"] for c in g["completions"]}) for g in pool),
        }
    (path / "refresh.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logging.info("Matched groups %s", summary)


if __name__ == "__main__":
    main()
