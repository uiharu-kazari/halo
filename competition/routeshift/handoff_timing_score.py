"""Audit the real request subsets, time records and plans. Compare against the saved full-grid simulation."""

import argparse
import hashlib
import json
import logging
import statistics
from pathlib import Path

import numpy as np
from handoff import check_mask
from handoff_score import SEEDS, draws, evaluate, read_inputs, rules, stats
from routing import answer, read_route, verify

SYSTEMS = ("cpu.rule", "cpu.retry", "cpu.exact", "base.full", "base.selective", "grpo.full", "grpo.selective")
PLAN = "56f111132758db2ff6d5e068471665e1e9d26a57"


def read_run(folder, record, rows, expected):
    raw = (folder / (record["name"] + ".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Timed answer hash mismatch")
    obj = json.loads(raw)
    if obj["model_request_indices"] != expected or record["requests"] != len(expected):
        raise ValueError("Unexpected request set")
    if record["prompts"] != len(rows) or len(obj["routes"]) != len(rows):
        raise ValueError("Incomplete timed workload")
    paths = [read_route(text) for text in obj["routes"]]
    if [answer(p) for p in paths] != obj["routes"]:
        raise ValueError("Noncanonical answer")
    for index in expected:
        r = rows[index]
        check_mask(r["times"], r["due"], paths[index], pairs=True)
    v = np.array([evaluate(r, p) for r, p in zip(rows, paths, strict=True)])
    if int(v[:, 0].sum()) != record["on_time"]:
        raise ValueError("Feasibility changed in replay")
    return paths, v


def analyze(folder, records, split, rows, replies, offset, variants):
    reference = [rules(row) for row in rows]
    first = [r["rule.pair"] for r in reference]
    retry = [r["rule.retry"] for r in reference]
    failed = [
        i for i, (r, p) in enumerate(zip(rows, first, strict=True)) if not verify(r["times"], r["due"], p)["feasible"]
    ]
    missed = set(failed)
    if not failed or len(failed) == len(rows):
        raise ValueError("Degenerate workload")
    systems, scores = {}, {}
    for key in SYSTEMS:
        policy, method = key.split(".")
        counts, elapsed, by_seed, simulated = [], [], {}, []
        changes = 0
        required = {"selective": failed, "full": list(range(len(rows)))}.get(method, [])
        for seed in SEEDS:
            name = f"{split}-{policy}-{method}-{seed}"
            record = records[name]
            if (record["split"], record["policy"], record["method"], record["seed"]) != (split, policy, method, seed):
                raise ValueError("Index mismatch")
            paths, v = read_run(folder, record, rows, required)
            if method == "rule" and paths != first:
                raise ValueError("Rule differs")
            if method == "retry" and paths != retry:
                raise ValueError("Second rule differs")
            if method == "exact" and not np.all(v[:, 1] == 1):
                raise ValueError("Exact planner missed the optimum")
            if method == "selective":
                if any(p != first[i] for i, p in enumerate(paths) if i not in missed):
                    raise ValueError("Changed an accepted route")
                simulated_paths = [
                    read_route(replies[policy, "pair", seed][offset + i]) if i in missed else first[i]
                    for i in range(len(rows))
                ]
                changes += sum(p != q for p, q in zip(paths, simulated_paths, strict=True))
                simulated.append([evaluate(r, p) for r, p in zip(rows, simulated_paths, strict=True)])
            counts.append(v)
            elapsed.append(record["seconds"])
            by_seed[str(seed)] = stats(v)
        a = np.stack(counts, axis=1)
        scores[key] = a
        summary = {
            "requests_per_run": len(required),
            "seconds": elapsed,
            "median_seconds": statistics.median(elapsed),
            "by_seed": by_seed,
            **stats(a[:, :1] if policy == "cpu" else a),
        }
        if method == "selective":
            sim = np.array(simulated)
            summary["full_grid_simulation"] = stats(sim)
            summary["different_from_simulated_routes"] = changes
            summary["on_time_change_vs_simulation_pp"] = 100 * float(a[:, :, 0].mean() - sim[:, :, 0].mean())
        systems[key] = summary
    raw = scores["grpo.selective"][:, :, 0] - scores["cpu.retry"][:, :, 0]
    by_map = raw.reshape(-1, variants * 3).mean(axis=1) * 100
    boot = draws(len(by_map)) @ by_map / len(by_map)
    return {
        "workload": len(rows),
        "maps": len(by_map),
        "systems": systems,
        "actual_grpo_minus_retry_pp": [float(by_map.mean()), *np.percentile(boot, [2.5, 97.5]).tolist()],
        "newly_on_time": int((raw > 0).sum()),
        "newly_late": int((raw < 0).sum()),
    }


def calculate(data):
    rows, replies = read_inputs(data)
    folder = data / "timing"
    run = json.loads((folder / "timing.json").read_bytes())
    original = json.loads((data / "predictions/generation.json").read_bytes())
    if run["plan"] != PLAN or run["input_sha256"] != original["input_sha256"]:
        raise ValueError("Timing plan or inputs differ")
    records = {r["name"]: r for r in run["records"]}
    if len(records) != 42 or len(run["records"]) != 42:
        raise ValueError("Missing or duplicate timing cells")
    return {
        "plan": PLAN,
        "units": "Seconds per workload, three repeats. Differences are [estimate, p2.5, p97.5] in percentage points.",
        "paired": analyze(folder, records, "paired", rows[:3456], replies, 0, 3),
        "street": analyze(folder, records, "street", rows[3456:], replies, 3456, 1),
    }


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = calculate(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    for part in ("paired", "street"):
        logging.info("%s GRPO vs retry in percentage points %s", part, result[part]["actual_grpo_minus_retry_pp"])


if __name__ == "__main__":
    main()
