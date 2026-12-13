"""Create reproducible deadline-routing maps, rename controls and one-deadline interventions."""

import argparse
import hashlib
import json
import logging
import math
import random
from pathlib import Path

from routing import answer, optimum, prompt, verify

# Separate streams for supervised maps, rollout maps, development and blind testing.
SEEDS = {"expert": 15210, "rollout": 15211, "dev": 15212, "test": 15213}
KINDS = ("grid", "radial", "oneway")


def matrix(points, kind):
    """Compute times from the saved grid indices. These coordinates are for visualization only."""

    def cost(a, b):
        dx, dy = (b % 20 - a % 20), (b // 20 - a // 20)
        if kind == "radial":
            return math.ceil(math.hypot(dx, dy))
        if kind == "oneway":
            return abs(dx) + abs(dy) + max(0, dx) + max(0, -dy)
        return abs(dx) + abs(dy)

    return [[cost(a, b) for b in points] for a in points]


def fingerprint(times):
    """A conservative vertex-label-independent duplicate check over all oriented edge weights."""
    rows = sorted(sorted(row) for row in times)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def deadlines_for(rng, times):
    """Construct a witness, then relax deadlines. The witness is never passed to the policy."""
    remaining = list(range(1, len(times)))
    due = [0] * len(remaining)
    elapsed, prev = 0, 0
    while remaining:
        rng.shuffle(remaining)
        remaining.sort(key=lambda j: times[prev][j])
        pick = 0 if len(remaining) == 1 or rng.random() < 0.64 else rng.randrange(1, min(4, len(remaining)))
        node = remaining.pop(pick)
        elapsed += times[prev][node]
        due[node - 1] = elapsed + rng.randrange(3, 21)
        prev = node
    return due


def build_case(times, due, solution, kind, group, variant):
    cost, path, count = solution
    checked = verify(times, due, path)
    if not checked["feasible"] or checked["cost"] != cost or count != 1:
        raise ValueError("Expected a verified unique optimum")
    return {
        "map": group,
        "kind": kind,
        "variant": variant,
        "times": times,
        "due": due,
        "best": cost,
        "target": list(path),
        "messages": prompt(times, due),
    }


def rename(rng, original):
    n = len(original["due"])
    order = list(range(1, n + 1))
    while any(i == j for i, j in enumerate(order, 1)):
        rng.shuffle(order)
    old_ids = [0, *order]
    times = [[original["times"][i][j] for j in old_ids] for i in old_ids]
    due = [original["due"][k - 1] for k in order]
    result = build_case(times, due, optimum(times, due), original["kind"], original["map"], "rename")
    if [old_ids[i] for i in result["target"]] != original["target"] or result["best"] != original["best"]:
        raise ValueError("Relabeling changed the problem")
    result["old_ids"] = old_ids
    if "points" in original:
        result["points"] = [original["points"][i] for i in old_ids]
    return result


def build_map(rng, n, kind, group, seen):
    """Find a single deadline whose tightening rules out the initial optimum but permits a unique alternative."""
    for _ in range(2000):
        points = rng.sample(range(20 * 20), n + 1)
        times = matrix(points, kind)
        due = deadlines_for(rng, times)
        original = optimum(times, due)
        if original is None or original[2] != 1:
            continue
        key = fingerprint(times)
        if key in seen:
            continue
        path = original[1]
        arrivals = verify(times, due, path)["arrivals"]
        candidates = list(zip(path, arrivals, strict=True))[1:]
        rng.shuffle(candidates)
        for node, time in candidates:
            if time <= times[0][node]:
                continue
            changed = due.copy()
            changed[node - 1] = time - 1
            other = optimum(times, changed)
            if other is None or other[2] != 1 or other[0] <= original[0]:
                continue
            base = build_case(times, due, original, kind, group, "original")
            tight = build_case(times, changed, other, kind, group, "tight")
            tight["changed"] = node
            base["points"] = points
            tight["points"] = points
            seen.add(key)
            return base, tight
    raise RuntimeError(f"No suitable map for {n} stops, {kind}")


def examples(split, maps, seen):
    rng = random.Random(SEEDS[split])
    training = split in ("expert", "rollout")
    lengths = [5, 6, 7] if training else [5, 6, 7, 8, 9, 10]
    kinds = KINDS[:2] if training else KINDS
    for i in range(maps):
        n = lengths[i % len(lengths)]
        kind = kinds[(i // len(lengths)) % len(kinds)]
        base, tight = build_map(rng, n, kind, f"{split}-{i:05}", seen)
        if split == "expert":
            for ex in (base, tight):
                yield {"messages": [*ex["messages"], {"role": "assistant", "content": answer(ex["target"])}]}
        elif split == "rollout":
            yield rng.choice((base, tight))
        else:
            yield base
            yield rename(rng, base)
            yield tight


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--expert", type=int, default=4608)
    parser.add_argument("--rollout", type=int, default=3072)
    parser.add_argument("--dev", type=int, default=144)
    parser.add_argument("--test", type=int, default=288)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seen = set()
    for split in SEEDS:
        count = getattr(args, split)
        if not count:
            continue
        rows = list(examples(split, count, seen))
        if split == "expert":
            random.Random(107).shuffle(rows)
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for ex in rows:
                f.write(json.dumps(ex, separators=(",", ":")) + "\n")
        logging.info("%s %d maps, %d rows", split, count, len(rows))
    logging.info("Distinct maps: %d", len(seen))


if __name__ == "__main__":
    main()
