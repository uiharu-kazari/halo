"""Turn one frozen pool into paired rejection-SFT and offline-GRPO training data."""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

from report import read
from routing import answer, score


def dump(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def eligible(prompts, candidates):
    stats = Counter()
    kept = []
    for row, group in zip(prompts, candidates, strict=True):
        if group["prompt"] != row["messages"]:
            raise ValueError("Mismatched rollout prompt")
        completions = group["completions"]
        if len(completions) != 8 or any(len(c) != 1 or c[0]["role"] != "assistant" for c in completions):
            raise ValueError("Expected eight one-turn answers")
        scored = [score(row, c[0]["content"]) for c in completions]
        rewards = [s["reward"] for s in scored]
        if rewards != group["rewards"]:
            raise ValueError("Reward does not match independent replay")
        stats["total_groups"] += 1
        if max(rewards) == min(rewards):
            stats["tied"] += 1
            continue
        # Every retained candidate is a full canonical permutation. Route token budgets then match exactly.
        if any(
            c[0]["content"] != answer(s["route"]) or not s["valid"] for c, s in zip(completions, scored, strict=True)
        ):
            stats["noncanonical_nonconstant"] += 1
            continue
        kept.append((row, group))
    stats["eligible"] = len(kept)
    return kept, stats


def select(prompts, candidates, count):
    kept, stats = eligible(prompts, candidates)
    if len(kept) < count or count < 1:
        raise ValueError(f"Requested {count} from {len(kept)} eligible groups")
    random.Random(390).shuffle(kept)
    groups, chosen, experts, ledger = [], [], [], []
    for row, group in kept[:count]:
        rewards = group["rewards"]
        best = rewards.index(max(rewards))
        top = group["completions"][best][0]
        groups.append(group)
        chosen.append({"messages": [*row["messages"], top]})
        experts.append({"messages": [*row["messages"], {"role": "assistant", "content": answer(row["target"])}]})
        ledger.append({"map": row["map"], "variant": row["variant"], "winner": best})
        stats["used"] += 1
        stats["winner_optimal"] += int(rewards[best] == 1)
        stats["feasible_candidates"] += sum(r > 0 for r in rewards)
        stats["optimal_candidates"] += sum(r == 1 for r in rewards)
        stats["route_tokens_per_arm"] += len(row["due"]) * 8
    return groups, chosen, experts, ledger, dict(stats)


def reweight(groups, *, exponent, bonus):
    """Keep all samples and group assignments, alter only the positive score scale."""
    return [
        {
            **g,
            "rewards": [(1 - bonus) * (r**exponent) + bonus * int(r == 1) for r in g["rewards"]],
        }
        for g in groups
    ]


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=2048)
    args = parser.parse_args()
    path = args.directory
    groups, chosen, experts, ledger, stats = select(
        read(path / "rollout.jsonl"), read(path / "candidates.jsonl"), args.count
    )
    dump(path / "groups.jsonl", groups)
    dump(path / "power.jsonl", reweight(groups, exponent=8, bonus=0))
    dump(path / "bonus.jsonl", reweight(groups, exponent=1, bonus=0.8))
    dump(path / "winners.jsonl", chosen)
    dump(path / "rejection.jsonl", chosen * 8)
    dump(path / "oracle.jsonl", experts * 8)
    dump(path / "ledger.jsonl", ledger)
    (path / "selection.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    logging.info("Selection %s", stats)


if __name__ == "__main__":
    main()
