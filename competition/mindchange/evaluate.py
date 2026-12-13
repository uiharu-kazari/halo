"""Evaluate a base model or its LoRA adapter on complete booking states."""

import argparse
import json
import logging
from pathlib import Path

import torch
from peft import PeftModel
from retention import check_retention
from scoring import score, summary
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed

logger = logging.getLogger(__name__)

BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"


@torch.inference_mode()
def evaluate(model, tokenizer, rows, batch_size, output, seed):
    set_seed(seed)
    results = []
    with output.open("w", encoding="utf-8") as f:
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            prompts = [
                tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in batch
            ]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            ids = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=80,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                top_k=0,
                pad_token_id=tokenizer.pad_token_id,
            )
            texts = tokenizer.batch_decode(ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            for j, (row, text) in enumerate(zip(batch, texts, strict=True)):
                record = {
                    "id": i + j,
                    "turns": row["turns"],
                    "domain": row["domain"],
                    "text": text,
                    **score(text, row["answer"]),
                }
                results.append(record)
                f.write(json.dumps(record) + "\n")
            logger.info("%s %d", output.name, len(results))
    logger.info("%s %s", output.name, json.dumps(summary(results)))


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter")
    parser.add_argument("--also-base", action="store_true")
    parser.add_argument("--retention", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        BASE, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    if not args.adapter or args.also_base:
        for seed in args.seeds:
            evaluate(model, tokenizer, rows, args.batch_size, args.output / f"base-{seed}.jsonl", seed)
        if args.retention:
            check_retention(model, tokenizer, args.output / "base-retention.jsonl", args.batch_size)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
        for seed in args.seeds:
            evaluate(model, tokenizer, rows, args.batch_size, args.output / f"trained-{seed}.jsonl", seed)
        if args.retention:
            check_retention(model, tokenizer, args.output / "trained-retention.jsonl", args.batch_size)


if __name__ == "__main__":
    main()
