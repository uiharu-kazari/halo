"""Reproduce all estimates from saved routes. No GPU, credentials or model weights required."""

import argparse
import hashlib
import json
import logging
import math
from itertools import product
from pathlib import Path

import numpy as np
from handoff import check_mask, handoff
from routing import answer, read_route, verify

POLICIES = ("base", "sft", "grpo", "repeat")
MODES = ("plain", "direct", "pair")
SEEDS = (42, 43, 44)
RULES = ("rule.direct", "rule.pair", "rule.urgent", "rule.retry")
ACTIONS = (*MODES, "handoff1", "handoff2", "selective")
SYSTEMS = (*RULES, *(f"{p}.{m}" for p, m in product(POLICIES, ACTIONS)))
METRICS = ("on_time", "optimal", "reward")
PRIMARY = ("grpo.pair", "rule.pair")
BOOT_SEED = 62011
RESAMPLES = 5000
logger = logging.getLogger(__name__)


def read_inputs(folder):
    data = (folder / "cases.jsonl").read_bytes()
    audit = json.loads((folder / "audit.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != audit["cases_sha256"]:
        raise ValueError("Cases do not match their audit")
    rows = list(map(json.loads, data.splitlines()))
    expected = [
        (f"new-{split}-{i:05}", variant)
        for split, n, variants in [("paired", 1152, ("original", "rename", "tight")), ("street", 768, ("original",))]
        for i in range(n)
        for variant in variants
    ]
    if [(r["map"], r["variant"]) for r in rows] != expected:
        raise ValueError("Unexpected ordering")
    replies = {}
    root = folder / "predictions"
    run = json.loads((root / "generation.json").read_bytes())
    stripped = b"".join(
        (json.dumps({"times": r["times"], "due": r["due"]}, separators=(",", ":")) + "\n").encode() for r in rows
    )
    if run["input_sha256"] != hashlib.sha256(stripped).hexdigest():
        raise ValueError("The inference input did not match these matrices and deadlines")
    hashes = {item["cell"]: item["sha256"] for item in run["cells"]}
    if len(hashes) != len(run["cells"]) or len(hashes) != 36:
        raise ValueError("Missing or duplicate cells")
    for policy, mode, seed in product(POLICIES, MODES, SEEDS):
        key = f"{policy}-{mode}-{seed}"
        raw = (root / f"{key}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[key]:
            raise ValueError(f"Hash mismatch {key}")
        texts = json.loads(raw)
        if len(texts) != len(rows):
            raise ValueError(f"Missing replies in {key}")
        replies[policy, mode, seed] = texts
    return rows, replies


def evaluate(row, route):
    trip = verify(row["times"], row["due"], route)
    if not trip["valid"] or (trip["feasible"] and trip["cost"] < row["best"]):
        raise ValueError("Invalid route or optimum")
    reward = row["best"] / trip["cost"] if trip["feasible"] else 0.0
    return int(trip["feasible"]), int(reward == 1), reward


def rules(row):
    t, d = row["times"], row["due"]
    r1 = handoff(t, d, pairs=False)[0]
    r2 = handoff(t, d)[0]
    alt = handoff(t, d, deadline_first=True)[0]
    chosen = r2 if verify(t, d, r2)["feasible"] else alt
    return dict(zip(RULES, (r1, r2, alt, chosen), strict=True))


def replay(row, proposals, first):
    """Check the GPU decisions against scalar masks and evaluate both directions of handoff."""
    t, d = row["times"], row["due"]
    paths = {k: read_route(v) for k, v in proposals.items()}
    if any(answer(paths[k]) != v for k, v in proposals.items()):
        raise ValueError("Noncanonical answer")
    check_mask(t, d, paths["direct"], pairs=False)
    check_mask(t, d, paths["pair"], pairs=True)
    plain = paths["plain"]
    old = verify(t, d, plain)
    if not old["valid"]:
        raise ValueError("Invalid permutation")
    switches = {}
    for k, pairs in (("handoff1", False), ("handoff2", True)):
        fixed, step = handoff(t, d, plain, pairs=pairs)
        if (step is None) != old["feasible"] or (old["feasible"] and fixed != plain):
            raise ValueError("Unexpected handoff")
        paths[k] = fixed
        switches[k] = step
    paths["selective"] = first if first is not None else paths["pair"]
    return paths, switches


def observations(rows, replies, start):
    # Keep [system, prompt, generation seed, metric]. Rules are aligned to each
    # draw for comparisons only. Descriptive rule counts use a single copy.
    totals = {k: np.empty((len(rows), 3, 3), dtype=np.float64) for k in SYSTEMS}
    switches = {f"{p}.handoff{i}": [0] * 11 for p in POLICIES for i in (1, 2)}
    for i, row in enumerate(rows):
        baseline = rules(row)
        for label, route in baseline.items():
            totals[label][i, :, :] = evaluate(row, route)
        first = baseline["rule.pair"] if totals["rule.pair"][i, 0, 0] else None
        for policy in POLICIES:
            for j, seed in enumerate(SEEDS):
                original = {k: replies[policy, k, seed][i + start] for k in MODES}
                paths, turns = replay(row, original, first)
                for label in ACTIONS:
                    totals[f"{policy}.{label}"][i, j, :] = evaluate(row, paths[label])
                for k, pos in turns.items():
                    switches[f"{policy}.{k}"][pos or 0] += 1
    return totals, switches


def stats(values):
    flat = values.reshape(-1, 3)
    return {
        "attempts": len(flat),
        "on_time": int(flat[:, 0].sum()),
        "optimal": int(flat[:, 1].sum()),
        "reward": math.fsum(flat[:, 2]) / len(flat),
    }


def draws(n):
    rng = np.random.default_rng(BOOT_SEED)
    counts = np.empty((RESAMPLES, n), dtype=np.float64)
    for draw in counts:
        draw[:] = np.bincount(rng.integers(0, n, n), minlength=n)
    return counts


def comparisons():
    yield PRIMARY
    for policy in POLICIES:
        for a, b in [
            ("plain", "rule.pair"),
            ("pair", "rule.pair"),
            ("direct", "plain"),
            ("pair", "direct"),
            ("pair", "plain"),
            ("handoff1", "plain"),
            ("handoff2", "plain"),
            ("handoff2", "rule.pair"),
            ("pair", "handoff2"),
            ("selective", "rule.pair"),
            ("selective", "rule.retry"),
        ]:
            yield f"{policy}.{a}", b if b.startswith("rule.") else f"{policy}.{b}"
    for mode in ACTIONS:
        for reference in ("base", "sft", "repeat"):
            yield f"grpo.{mode}", f"{reference}.{mode}"
    yield "rule.pair", "rule.direct"
    yield "rule.retry", "rule.pair"


def summarize(rows, arrays, switches, variants):
    n = len(rows) // variants
    sizes = np.array([len(row["due"]) for row in rows])
    flags = arrays["rule.pair"][:, 0, 0] == 0
    groups = {}
    for name, a in arrays.items():
        used = a[:, :1, :] if name in RULES else a
        groups[name] = {
            **stats(used),
            "by_seed": {} if name in RULES else {str(s): stats(a[:, j, :]) for j, s in enumerate(SEEDS)},
            "by_size": {str(k): stats(used[sizes == k]) for k in range(5, 11)},
            "on_rule_misses": stats(used[flags]),
        }
    keys = list(dict.fromkeys(comparisons()))
    by_map = {k: a.reshape(n, variants * len(SEEDS), 3).mean(axis=1) for k, a in arrays.items()}
    deltas = np.column_stack([by_map[a] - by_map[b] for a, b in keys])
    # A 1.0 difference in a binary outcome is 100 percentage points.
    scales = np.tile([100, 100, 1], len(keys))
    boot = (draws(n) @ deltas) * (scales / n)
    intervals = np.vstack([deltas.mean(axis=0) * scales, np.percentile(boot, [2.5, 97.5], axis=0)])
    estimates = {}
    for i, (a, b) in enumerate(keys):
        changes = arrays[a][:, :, 0] - arrays[b][:, :, 0]
        if a in RULES and b in RULES:
            changes = changes[:, :1]
        estimates[f"{a} - {b}"] = {
            "newly_on_time": int((changes > 0).sum()),
            "newly_late": int((changes < 0).sum()),
            **{k: intervals[:, 3 * i + j].tolist() for j, k in enumerate(METRICS)},
        }
    return {
        "maps": n,
        "prompts": len(rows),
        "rule_misses": int(flags.sum()),
        "systems": groups,
        "switch_steps_zero_means_no_switch": switches,
        "differences": estimates,
    }


def calculate(folder):
    rows, replies = read_inputs(folder)
    results = {
        "primary": "paired / grpo.pair - rule.pair / on_time",
        "units": "Differences are [estimate, p2.5, p97.5] in percentage points for on_time and optimal, raw reward otherwise.",
        "resamples": RESAMPLES,
        "bootstrap_seed": BOOT_SEED,
        "draws": len(SEEDS),
        "seeds": list(SEEDS),
    }
    for split, start, end, variants in (("paired", 0, 3456, 3), ("street", 3456, 4224, 1)):
        logger.info("Checking %s", split)
        problems = rows[start:end]
        arrays, switches = observations(problems, replies, start)
        results[split] = summarize(problems, arrays, switches, variants)
    return results


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study = calculate(args.data)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes((json.dumps(study, indent=2) + "\n").encode())
    for split in ("paired", "street"):
        logger.info("%s %s", split, study[split]["differences"][" - ".join(PRIMARY)])


if __name__ == "__main__":
    main()
