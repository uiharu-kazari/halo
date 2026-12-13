"""Evaluate base or sequential LoRA adapters and sample frozen-policy rollout groups."""

import argparse
import json
import logging
from pathlib import Path
from statistics import fmean

import torch
from grammar import Permutation
from peft import PeftModel
from retention import check_retention, score_options
from routing import score
from screen import Reachability
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
logger = logging.getLogger(__name__)


def load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    return model, tokenizer


def merge(model, adapters):
    for path in adapters:
        logger.info("Merging %s", path)
        model = PeftModel.from_pretrained(model, path).merge_and_unload(safe_merge=True).eval()
    return model


@torch.inference_mode()
def generate(
    model,
    tokenizer,
    rows,
    batch_size,
    seed,
    filename,
    *,
    group_size=1,
    temperature=0.25,
    constrained=False,
    demos=(),
    reachability=False,
):
    set_seed(seed)
    collected = []
    group_batch = max(1, batch_size // group_size)
    with filename.open("w", encoding="utf-8") as output:
        for start in range(0, len(rows), group_batch):
            chunk = rows[start : start + group_batch]
            prompts = [
                tokenizer.apply_chat_template(
                    [row["messages"][0], *demos, *row["messages"][1:]], tokenize=False, add_generation_prompt=True
                )
                for row in chunk
            ]
            tokens = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            if tokens.input_ids.size(1) > (1600 if demos else 768):
                raise ValueError("Prompt would exceed the offline training budget")
            processors = []
            if constrained:
                lengths = [len(row["due"]) for row in chunk for _ in range(group_size)]
                screen = None
                if reachability:
                    problems = [(row["times"], row["due"]) for row in chunk for _ in range(group_size)]
                    screen = Reachability(problems, model.device)
                processors.append(
                    Permutation(tokenizer, lengths, tokens.input_ids.size(1), model.device, screen=screen)
                )
            generated = model.generate(
                logits_processor=processors,
                **tokens,
                pad_token_id=tokenizer.pad_token_id,
                max_new_tokens=max(lengths) + 1 if constrained else 32,
                do_sample=True,
                temperature=temperature,
                top_p=0.98,
                top_k=0,
                num_return_sequences=group_size,
            )
            texts = tokenizer.batch_decode(generated[:, tokens.input_ids.size(1) :], skip_special_tokens=True)
            for j, row in enumerate(chunk):
                candidates = texts[j * group_size : (j + 1) * group_size]
                if len(candidates) != group_size:
                    raise ValueError("Expected a whole group for each prompt")
                if group_size == 1:
                    item = {
                        "map": row["map"],
                        "variant": row["variant"],
                        "text": candidates[0],
                        **score(row, candidates[0]),
                    }
                    if constrained and not item["strict"]:
                        raise ValueError(f"Constrained decoding failed: {item}")
                    collected.append(item["reward"])
                else:
                    rewards = [score(row, text)["reward"] for text in candidates]
                    item = {
                        "prompt": row["messages"],
                        "completions": [[{"role": "assistant", "content": text}] for text in candidates],
                        "rewards": rewards,
                    }
                    collected.append(float(max(rewards) > min(rewards)))
                output.write(json.dumps(item) + "\n")
            if start % (group_batch * 10) == 0 or start + group_batch >= len(rows):
                logger.info(
                    "%s %d/%d %s=%.6f",
                    filename.name,
                    len(collected),
                    len(rows),
                    "mean reward" if group_size == 1 else "nonconstant groups",
                    fmean(collected),
                )


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", nargs="+", default=[])
    parser.add_argument("--also-base", action="store_true")
    parser.add_argument("--permutation", action="store_true")
    parser.add_argument(
        "--reachability",
        action="store_true",
        help="Additional one-step public-input screen. Optional hybrid diagnostic only.",
    )
    parser.add_argument("--demos", type=Path, help="Use the first two training examples for both conditions")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--rollouts", type=Path)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--export-base", type=Path)
    parser.add_argument("--retention", action="store_true")
    parser.add_argument("--options", action="store_true", help="Fresh 1,024-question forced-choice diagnostic")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in args.data.read_text(encoding="utf-8").splitlines()]
    model, tokenizer = load()
    demos = []
    if args.demos:
        demos = [
            msg
            for row in args.demos.read_text(encoding="utf-8").splitlines()[:2]
            for msg in json.loads(row)["messages"][1:]
        ]

    def evaluate(model, name):
        for seed in args.seeds:
            generate(
                model,
                tokenizer,
                rows,
                args.batch_size,
                seed,
                args.output / f"{name}-{seed}.jsonl",
                constrained=args.permutation or args.reachability,
                reachability=args.reachability,
                demos=demos,
            )
        if args.retention:
            check_retention(model, tokenizer, args.output / f"{name}-retention.jsonl", 32)
        if args.options:
            score_options(model, tokenizer, args.output / f"{name}-options.jsonl", 32)

    if args.also_base or not args.adapter:
        evaluate(model, "base")
    if args.adapter:
        model = merge(model, args.adapter)
        evaluate(model, "trained")
    if args.export_base:
        model.save_pretrained(args.export_base)
        tokenizer.save_pretrained(args.export_base)
    if args.rollouts:
        if args.samples < 2:
            parser.error("Use at least two candidates per prompt")
        candidates = [json.loads(s) for s in args.rollouts.read_text(encoding="utf-8").splitlines()][: args.limit]
        generate(
            model,
            tokenizer,
            candidates,
            args.batch_size,
            177,
            args.output / "candidates.jsonl",
            group_size=args.samples,
            temperature=0.95,
        )


if __name__ == "__main__":
    main()
