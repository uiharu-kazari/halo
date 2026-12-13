"""Reconstruct the official batches and verify their contents before counting padding."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.data.turn_markers import resolve_eos_token_ids
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from halo.trainers.grpo.offline.group_sampler import MultiGroupSampler
from scripts.benchmarks.reference.recording import batch_digest, layout_digest
from scripts.training.grpo.offline import render_offline_grpo_row

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
DATA_SHA256 = "41fa6a12783ba30cac5276b7bb7eaa9315932d2f5ab6157a51f372f50841f5b5"


def groups_in_order(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DATA_SHA256
    groups = [json.loads(line) for line in path.read_text().splitlines()]
    group_ids = [i for i, group in enumerate(groups) for _ in group["completions"]]
    order = list(MultiGroupSampler(group_ids, rank=0, world_size=1, seed=42))
    needed = order[:800]
    indices = sorted({group_ids[i] for i in needed})
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    rendered = [render_offline_grpo_row(groups[i], tokenizer, None, None) for i in indices]
    grouped = {key: [group[key] for group in rendered] for key in ("prompt", "completions", "rewards")}
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    generation = GenerationConfig.from_pretrained(MODEL, revision=REVISION)
    expanded = tokenize_offline_grpo_rows(
        grouped,
        indices,
        processing_class=tokenizer,
        max_prompt_length=512,
        max_completion_length=6144,
        advantage_method="quantile_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=resolve_eos_token_ids(tokenizer, config, generation),
    )
    offsets = {gid: group_ids.index(gid) for gid in indices}
    rows = {}
    for j, gid in enumerate(expanded["group_id"]):
        rows[offsets[gid]] = {key: values[j] for key, values in expanded.items()}
        offsets[gid] += 1
    collate = OfflineGRPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id)
    return [rows[i] for i in needed], collate


def profile(rows, collate, batch_size, recording):
    result = []
    for step in range(100):
        examples = rows[step * batch_size : (step + 1) * batch_size]
        batch = collate(examples)
        assert batch_digest(batch) == recording["batch_digests"]["0"][step], (step, batch_digest(batch))
        assert layout_digest(batch) == recording["layout_digests"]["0"][step], step
        prompts = batch["prompt_attention_mask"].sum(1).tolist()
        completions = batch["completion_attention_mask"].sum(1).tolist()
        real = sum(prompts) + sum(completions)
        slots = batch_size * (max(prompts) + max(completions))
        assert real == recording["tokens_per_step_list"][step]
        result.append({"step": step + 1, "prompts": prompts, "completions": completions, "real": real, "slots": slots})
    timed = result[recording["measured_from_step"] - 1 :]
    real = sum(step["real"] for step in timed)
    slots = sum(step["slots"] for step in timed)
    assert real == recording["steady_tokens"]
    return {"batch_size": batch_size, "timed_tokens": real, "timed_slots": slots, "steps": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("batch1_recording", type=Path)
    parser.add_argument("batch8_recording", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, collate = groups_in_order(args.canonical)
    profiles = [
        profile(rows, collate, size, json.loads(path.read_text()))
        for size, path in [(1, args.batch1_recording), (8, args.batch8_recording)]
    ]
    args.output.write_text(json.dumps(profiles, indent=1) + "\n")


if __name__ == "__main__":
    main()
