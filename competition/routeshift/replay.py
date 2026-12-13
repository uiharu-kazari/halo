"""Recompute primary and secondary route metrics from the public dataset with Python only."""

import argparse
import json
import logging
from pathlib import Path

from audit_data import sha256
from choose import SEEDS, rank
from report import RULES, group_outcomes, heuristic, paired, read, responses, summarize
from routing import score
from street import summarize as streets

MODES = ("plain", "two_shot", "hybrid", "free", "misaligned_costs", "misaligned_deadlines")


def series(rows, folder, label):
    groups = []
    for seed in SEEDS:
        path = folder / f"{label}-{seed}.jsonl"
        texts = responses(rows, path)
        for row, reply in zip(rows, read(path), strict=True):
            expected = score(row, reply["text"])
            if any(reply[key] != value for key, value in expected.items()):
                raise ValueError(f"Score differs from text at {path.name} / {row['map']}")
        groups.append(group_outcomes(rows, texts))
    return groups


def options(folder):
    """Summarize saved forced-choice decisions. Re-evaluate with --options for fresh labels."""
    data = {name: read(folder / f"{name}-options.jsonl") for name in ("base", "trained")}
    ids = [r["id"] for r in data["base"]]
    if len(set(ids)) != 1024 or len(ids) != 1024 or ids != [r["id"] for r in data["trained"]]:
        raise ValueError("Missing or misaligned retention entries")
    transition = {"both": 0, "gain": 0, "loss": 0, "neither": 0}
    for base, trained in zip(data["base"], data["trained"], strict=True):
        if base["category"] != trained["category"]:
            raise ValueError("Changed retention category")
        transition[
            "both"
            if base["exact"] and trained["exact"]
            else "gain"
            if trained["exact"]
            else "loss"
            if base["exact"]
            else "neither"
        ] += 1
    return {
        **{k: {"n": len(v), "correct": sum(r["exact"] for r in v)} for k, v in data.items()},
        "paired": transition,
    }


def recompute(directory):
    meta = json.loads((directory / "freeze.json").read_text(encoding="utf-8"))
    scores = rank(directory)
    if not all(meta[k] == scores[k] for k in ("ranking", "selected", "supervised", "confirmatory")):
        raise ValueError("Selection differs from the pre-test record")
    if (
        sha256(directory / "dev.jsonl") != meta["development_sha256"]
        or sha256(directory / "development.json") != meta["scores_sha256"]
    ):
        raise ValueError("Changed development inputs")
    if scores != json.loads((directory / "development.json").read_text(encoding="utf-8")):
        raise ValueError("Saved ranking differs from raw development outputs")
    root = directory / "evaluation"
    rows = read(directory / "test.jsonl")
    if len(rows) != 864 or any(not r["map"].startswith("test-") for r in rows):
        raise ValueError("Expected the fixed 288-map test")
    primary = {k: series(rows, root / "test", k) for k in ("base", "trained")}
    checks = {
        name: primary["trained"] if name == meta["selected"] else series(rows, root / "confirm" / name, "trained")
        for name in meta["confirmatory"]
    }
    contrasts = {
        "early_minus_later": ("scale-refreshed", "scale-stale"),
        "observed_minus_uniform": ("scale-uniform", "scale-stale"),
        "observed_minus_collapse": ("scale-collapse", "scale-stale"),
        "selected_minus_sft": (meta["supervised"], meta["selected"]),
    }
    controls = {}
    for mode in MODES:
        pair = {k: series(rows, root / "controls", f"{mode}-{k}") for k in primary}
        controls[mode] = {
            **{k: summarize(v) for k, v in pair.items()},
            "paired": paired(pair["base"], pair["trained"]),
        }
    out = {
        "selected": meta["selected"],
        "supervised": meta["supervised"],
        "summary": {k: summarize(v) for k, v in primary.items()},
        "heuristics": {k: summarize([group_outcomes(rows, [heuristic(r, k) for r in rows])]) for k in RULES},
        "paired": paired(primary["base"], primary["trained"]),
        "confirm": {name: summarize(v) for name, v in checks.items()},
        "comparisons": {key: paired(checks[before], checks[after]) for key, (before, after) in contrasts.items()},
        "controls": controls,
        "street": streets(read(directory / "street.jsonl"), root / "street"),
        "retention": options(root / "test"),
    }
    return out


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = recompute(args.directory)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for group in ("summary", "heuristics", "confirm"):
        for label, scores in result[group].items():
            logging.info("%s %s %s", group, label, scores["overall"])
    logging.info("Paired map comparison %s", result["paired"])


if __name__ == "__main__":
    main()
