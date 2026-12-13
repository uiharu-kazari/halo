"""Re-score decoded routes and compare paired, whole-map outcomes across all seeds."""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from routing import answer, score, verify

METRICS = ("reward", "feasible", "optimal", "valid", "strict")
VARIANTS = ("original", "rename", "tight")
RULES = ("nearest", "earliest", "lookahead")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def heuristic(row, rule):
    """Simple deterministic baselines with no access to the stored solution."""
    times, due = row["times"], row["due"]
    remaining = set(range(1, len(due) + 1))
    tour = []
    minute, pos = 0, 0
    while remaining:

        def rank(j, pos=pos, minute=minute):
            travel = times[pos][j]
            if rule == "nearest":
                return travel, j
            if rule == "earliest":
                return due[j - 1], j
            if rule != "lookahead":
                raise ValueError(rule)
            # Count immediately doomed deliveries if j is chosen, then take the nearest safe stop.
            doomed = sum(minute + travel + times[j][k] > due[k - 1] for k in remaining)
            return doomed, travel, due[j - 1], j

        node = min(remaining, key=rank)
        minute += times[pos][node]
        pos = node
        remaining.remove(pos)
        tour.append(pos)
    return answer(tour)


def responses(data, path):
    """Check identities and read only response text. Recompute every score from scratch."""
    records = read(path)
    answers = []
    for row, response in zip(data, records, strict=True):
        if response["map"] != row["map"] or response["variant"] != row["variant"]:
            raise ValueError(f"Misaligned route in {path}")
        answers.append(response["text"])
    return answers


def group_outcomes(data, answers):
    by_map = defaultdict(dict)
    for row, text in zip(data, answers, strict=True):
        group = by_map[row["map"]]
        if row["variant"] in group:
            raise ValueError("Duplicate variant")
        group[row["variant"]] = row, score(row, text)
    results = []
    for group in by_map.values():
        if set(group) != set(VARIANTS):
            raise ValueError("Expected one complete triplet per map")
        (row, a), (renamed, b), (tight, c) = (group[k] for k in VARIANTS)
        decoded = [renamed["old_ids"][i] for i in b["route"]] if b["valid"] else []
        forced = a["feasible"] and not verify(tight["times"], tight["due"], a["route"])["feasible"]
        stats = {
            "map": row["map"],
            "kind": row["kind"],
            "n": len(row["due"]),
            "scores": [a, b, c],
            "rename_same": a["valid"] and b["valid"] and decoded == a["route"],
            "rename_same_feasible": a["feasible"] and b["feasible"] and decoded == a["route"],
            "both_feasible": a["feasible"] and c["feasible"],
            "both_optimal": a["optimal"] and c["optimal"],
            "all_optimal": a["optimal"] and b["optimal"] and c["optimal"],
            "forced": forced,
            "repaired": forced and c["feasible"],
        }
        results.append(stats)
    return results


def metrics(items):
    return {"n": len(items), **{k: fmean(row[k] for row in items) for k in METRICS}}


def summarize(runs):
    maps = [group for groups in runs for group in groups]
    rows = [out for group in maps for out in group["scores"]]
    buckets = defaultdict(list)
    for group in maps:
        n = group["n"]
        for name in (str(n), group["kind"], "short" if n < 8 else "long"):
            buckets[name].extend(group["scores"])
        for variant, out in zip(VARIANTS, group["scores"], strict=True):
            buckets[variant].append(out)
    pairs = (
        "rename_same",
        "rename_same_feasible",
        "both_feasible",
        "both_optimal",
        "all_optimal",
        "forced",
        "repaired",
    )
    pair_counts = {k: sum(group[k] for group in maps) for k in pairs}
    forced = pair_counts["forced"]
    feasible = [row for row in rows if row["feasible"]]
    return {
        "overall": metrics(rows),
        "by_seed": [metrics([out for group in run for out in group["scores"]]) for run in runs],
        "slices": {k: metrics(v) for k, v in sorted(buckets.items())},
        "pair_counts": {"n": len(maps), **pair_counts},
        "repair_when_forced": pair_counts["repaired"] / forced if forced else None,
        "excess_time_when_feasible": fmean((1 / x["reward"] - 1) for x in feasible) if feasible else None,
    }


def paired(before, after, repeats=5000):
    """Percentile interval over maps. Preserve the triplet and all stochastic draws for each map."""
    samples = defaultdict(list)
    counts = defaultdict(int)
    common_feasible = []
    for x, y in zip(before, after, strict=True):
        for first, second in zip(x, y, strict=True):
            if first["map"] != second["map"]:
                raise ValueError("Expected matched maps")
            for a, b in zip(first["scores"], second["scores"], strict=True):
                samples[first["map"]].append(b["reward"] - a["reward"])
                if a["feasible"] and b["feasible"]:
                    common_feasible.append((a["cost"], b["cost"]))
                counts[
                    "both"
                    if a["feasible"] and b["feasible"]
                    else "gain"
                    if b["feasible"]
                    else "loss"
                    if a["feasible"]
                    else "neither"
                ] += 1
    differences = [fmean(values) for values in samples.values()]
    rng = random.Random(2718)
    boot = sorted(fmean(rng.choices(differences, k=len(differences))) for _ in range(repeats))
    return {
        "maps": len(differences),
        "mean_delta": fmean(differences),
        "ci95": [boot[int(0.025 * repeats)], boot[int(0.975 * repeats) - 1]],
        "paired_feasibility": dict(counts),
        "common_feasible": {
            "n": len(common_feasible),
            "before_minutes": fmean(a for a, _ in common_feasible) if common_feasible else None,
            "after_minutes": fmean(b for _, b in common_feasible) if common_feasible else None,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--labels", nargs="+", default=["base", "trained"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.labels)) != len(args.labels):
        parser.error("Use distinct seeds and condition names")
    data = read(args.data)
    result = {"seeds": args.seeds, "conditions": {}, "paired": {}, "heuristics": {}, "retention": {}, "options": {}}
    runs = {}
    for label in args.labels:
        series = [group_outcomes(data, responses(data, args.outputs / f"{label}-{seed}.jsonl")) for seed in args.seeds]
        runs[label] = series
        result["conditions"][label] = summarize(series)
        if label != args.labels[0]:
            result["paired"][label] = paired(runs[args.labels[0]], series)
        retain = args.outputs / f"{label}-retention.jsonl"
        if retain.is_file():
            records = read(retain)
            result["retention"][label] = {"n": len(records), "correct": sum(r["exact"] for r in records)}
        options = args.outputs / f"{label}-options.jsonl"
        if options.is_file():
            records = read(options)
            if len({r["id"] for r in records}) != 1024 or len(records) != 1024:
                raise ValueError("Missing or duplicated retention items")
            result["options"][label] = {"n": len(records), "correct": sum(r["exact"] for r in records)}
    for rule in RULES:
        result["heuristics"][rule] = summarize([group_outcomes(data, [heuristic(row, rule) for row in data])])
    (args.outputs / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, row in {**result["conditions"], **result["heuristics"]}.items():
        sys.stdout.write(f"{name} {row['overall']}\n")
    sys.stdout.write(
        json.dumps({"paired": result["paired"], "retention": result["retention"], "options": result["options"]}) + "\n"
    )


if __name__ == "__main__":
    main()
