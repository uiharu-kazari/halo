"""Examine how the shared frozen policy scores the wrong letters in four offline pools.

This post-hoc diagnostic uses the real offline tokenization, padding and log probabilities.
It holds the policy fixed and reports local derivatives before any group or batch reduction.
It does not estimate the optimizer update or change training or endpoint selection.
"""

import argparse
import copy
import json
import logging
import math
from pathlib import Path
from statistics import fmean

import torch
from evaluate import load, merge
from report import read
from trl.trainer.utils import selective_log_softmax

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.data.turn_markers import resolve_eos_token_ids
from halo.trainers.grpo.objective.offline_loss import clamp_negative_advantage_logps, offline_token_objective
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from scripts.training.grpo.offline import render_offline_grpo_row

POOLS = ("stale", "refreshed", "collapse", "uniform")
FLOORS = (-0.5, -1.5, -3.0, None)


def zero_rows(rows, model, tokenizer):
    """Retain only zero-reward completions after computing the full group advantages."""
    rendered = [render_offline_grpo_row(copy.deepcopy(row), tokenizer, None, None) for row in rows]
    expanded = tokenize_offline_grpo_rows(
        {key: [row[key] for row in rendered] for key in ("prompt", "completions", "rewards")},
        list(range(len(rows))),
        processing_class=tokenizer,
        max_prompt_length=768,
        max_completion_length=64,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=resolve_eos_token_ids(tokenizer, model.config, model.generation_config),
        drop_degenerate_groups=False,
    )
    for j, idx in enumerate(expanded["group_id"]):
        if idx != j // 8:
            raise ValueError("Expected eight candidates per map in original order")
        candidate = j % 8
        if rows[idx]["rewards"][candidate] != 0:
            continue
        feature = {k: column[j] for k, column in expanded.items()}
        text = rows[idx]["completions"][candidate][0]["content"]
        ids = feature["completion_input_ids"]
        letters = tokenizer.encode(text, add_special_tokens=False)
        width = len(letters)
        offsets = [t for t in range(len(ids) - width + 1) if ids[t : t + width] == letters]
        if len(offsets) != 1 or width != len(text.split()) or feature["advantage"] >= 0:
            raise ValueError(f"Unexpected failure tokens at row {idx}, candidate {candidate}")
        yield {**feature, "candidate": candidate, "offset": offsets[0], "width": width}


@torch.no_grad()
def letters_logp(features, model, tokenizer):
    batch = OfflineGRPODataCollatorWithPadding(tokenizer.pad_token_id)(features)
    ids = torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1).to(model.device)
    mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1).to(model.device)
    width = batch["completion_input_ids"].size(1)
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=width + 1, use_cache=False).logits
    return selective_log_softmax(logits[:, :-1, :], ids[:, -width:]).float().cpu()


def check_derivative(values, advantages):
    """Check the pre-reduction log-probability derivative against the actual Halo loss."""
    for floor in FLOORS:
        x = values.detach().requires_grad_()
        clamped = clamp_negative_advantage_logps(x, advantages, floor)
        loss, _ = offline_token_objective(clamped, x, advantages, policy_gradient_formulation="prob_weighted")
        actual = torch.autograd.grad(loss.sum(), x)[0]
        formula = -advantages[:, None] * torch.exp(x)
        if floor is not None:
            formula = torch.where(x >= floor, formula, 0.0)
        torch.testing.assert_close(formula, actual)


def analyze(items):
    tokens = [(x, abs(row["advantage"])) for row in items for x in row["logp"]]
    if not all(math.isfinite(x) and x <= 0 for x, _ in tokens):
        raise ValueError("Invalid token log probability")
    moments = {}
    for floor in FLOORS:
        valid = [(math.exp(x), a) for x, a in tokens if floor is None or x >= floor]
        moments["none" if floor is None else str(floor)] = {
            "active": len(valid) / len(tokens),
            "abs_d_logp": sum(a * p for p, a in valid) / len(tokens),
            "abs_d_selected_logit": sum(a * p * (1 - p) for p, a in valid) / len(tokens),
        }
    return {
        "failures": len(items),
        "letters": len(tokens),
        "mean_logp": fmean(x for x, _ in tokens),
        "mean_probability": fmean(math.exp(x) for x, _ in tokens),
        "floors": moments,
    }


def probe(pool, args, model, tokenizer):
    rows = list(zero_rows(read(args.directory / f"{pool}.jsonl"), model, tokenizer))
    items = []
    for start in range(0, len(rows), args.batch):
        features = rows[start : start + args.batch]
        logps = letters_logp(features, model, tokenizer)
        if start == 0:
            check_derivative(logps, torch.tensor([f["advantage"] for f in features]))
        for f, x in zip(features, logps, strict=True):
            offset = f["offset"]
            items.append(
                {
                    "group": f["group_id"],
                    "candidate": f["candidate"],
                    "advantage": f["advantage"],
                    "logp": x[offset : offset + f["width"]].tolist(),
                }
            )
    with (args.output / f"{pool}-tokens.jsonl").open("w", encoding="utf-8", newline="\n") as target:
        for item in items:
            target.write(json.dumps(item, separators=(",", ":")) + "\n")
    return analyze(items)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=96)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load()
    model = merge(model, [args.adapter])
    measures = {}
    for name in POOLS:
        measures[name] = probe(name, args, model, tokenizer)
        logging.info("%s %s", name, measures[name])
    (args.output / "token_probe.json").write_text(json.dumps(measures, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
