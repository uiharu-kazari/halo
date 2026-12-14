"""Measure real full and selective inference in a loaded process on one Modal H200."""

import argparse
import hashlib
import json
import logging
import platform
import time
from pathlib import Path

import torch
from evaluate import load, merge
from handoff_infer import BATCH, SEEDS, fetch, sample, write
from handoff_mask import PairScreen
from handoff_workload import plan
from routing import answer, read_route

logger = logging.getLogger(__name__)
WORKLOADS = (("paired", 0, 3456), ("street", 3456, 4224))
PLAN = "56f111132758db2ff6d5e068471665e1e9d26a57"


def measure(problems, split, method, seed, policy, model, tokenizer):
    def predict(items):
        return [read_route(text) for text in sample(model, tokenizer, items, PairScreen, seed)]

    if model is not None:
        torch.cuda.synchronize()
    start = time.perf_counter()
    paths, assigned, feasible = plan(problems, method, predict)
    if model is not None:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    name = f"{split}-{policy}-{method}-{seed}"
    logger.info("Timed %s in %.4f seconds", name, elapsed)
    record = {
        "name": name,
        "split": split,
        "policy": policy,
        "method": method,
        "seed": seed,
        "seconds": elapsed,
        "prompts": len(problems),
        "requests": len(assigned),
        "on_time": feasible,
    }
    data = {"routes": [answer(p) for p in paths], "model_request_indices": assigned}
    return record, data


def run(data, output):
    raw = data.read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    if len(rows) != 4224 or any(set(r) != {"times", "due"} for r in rows):
        raise ValueError("Only matrices and deadlines are expected")
    problems = [(r["times"], r["due"]) for r in rows]
    if "H200" not in torch.cuda.get_device_name() or torch.cuda.device_count() != 1:
        raise ValueError("Expected one H200")
    if output.exists() and any(output.glob("*.json")):
        raise FileExistsError("Use a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report = {
        "plan": PLAN,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "records": [],
    }

    def save(item):
        record, replies = item
        path = output / (record["name"] + ".json")
        write(path, replies)
        record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["records"].append(record)

    for split, low, high in WORKLOADS:
        for seed in SEEDS:
            for method in ("rule", "retry", "exact"):
                save(measure(problems[low:high], split, method, seed, "cpu", None, None))
    paths = fetch()
    model, tokenizer = load()
    for policy in ("base", "grpo"):
        if policy == "grpo":
            model = merge(model, [str(paths["sft"]), str(paths["grpo"])])
        sample(model, tokenizer, problems[:BATCH], PairScreen, 42)
        torch.cuda.synchronize()
        for split, low, high in WORKLOADS:
            for seed in SEEDS:
                order = ("selective", "full") if seed == 43 else ("full", "selective")
                for method in order:
                    save(measure(problems[low:high], split, method, seed, policy, model, tokenizer))
    report["total_seconds"] = time.perf_counter() - started
    write(output / "timing.json", report)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.inputs, args.output)


if __name__ == "__main__":
    main()
