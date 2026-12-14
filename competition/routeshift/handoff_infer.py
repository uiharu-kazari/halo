"""Decode the full policy-by-mask grid with one H200. No reference answers enter this script."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import logging
import platform
import time
from pathlib import Path

import torch
from evaluate import MODEL, REVISION, load, merge
from grammar import Permutation
from handoff_mask import PairScreen
from huggingface_hub import snapshot_download
from routing import answer, prompt, read_route
from screen import Reachability
from transformers import set_seed

logger = logging.getLogger(__name__)
ROUTE = ("Iona401/RouteShift-Qwen3-4B", "ac04344bac8baf1b63ad1751dbfcef6876369274")
REPEAT = ("Iona401/RouteShift-Repeat-SFT", "3c805b9a21c6ad23a4a561fcd2fdd0e3b8b3cf80")
CHECKSUM = {
    "sft": "5c8cc9e3eba46c279a8eda288ba22be834085aad70154a3b46cdd6cc72917363",
    "grpo": "a1bf39728fd25598836c4ba0bcb89a8248c34d94c08d0ed34ddcdba2dee7fb64",
    "repeat": "fbd831c84f8f994a6a725a5d3c713224689653812381b3852190b22f41f46b46",
}
SEEDS = (42, 43, 44)
MASKS = {"plain": None, "direct": Reachability, "pair": PairScreen}
BATCH = 96


def fetch():
    recipe = Path(snapshot_download(ROUTE[0], revision=ROUTE[1], allow_patterns=["adapters/*"], token=False))
    repeat = Path(
        snapshot_download(
            REPEAT[0],
            revision=REPEAT[1],
            allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
            token=False,
        )
    )
    locations = {"sft": recipe / "adapters/stage1", "grpo": recipe / "adapters/stage2", "repeat": repeat}
    for policy, folder in locations.items():
        with (folder / "adapter_model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CHECKSUM[policy]:
                raise ValueError(f"Wrong adapter for {policy}")
    return locations


@torch.inference_mode()
def sample(model, tokenizer, problems, screen, seed):
    set_seed(seed)
    replies = []
    for offset in range(0, len(problems), BATCH):
        chunk = problems[offset : offset + BATCH]
        messages = [
            tokenizer.apply_chat_template(prompt(t, d), add_generation_prompt=True, tokenize=False) for t, d in chunk
        ]
        tokens = tokenizer(messages, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        width = tokens.input_ids.size(1)
        lengths = [len(d) for _, d in chunk]
        if width > 768:
            raise ValueError("Prompt length exceeded")
        mask = screen(chunk, model.device) if screen else None
        grammar = Permutation(tokenizer, lengths, width, model.device, screen=mask)
        generated = model.generate(
            logits_processor=[grammar],
            **tokens,
            pad_token_id=tokenizer.pad_token_id,
            max_new_tokens=max(lengths) + 1,
            do_sample=True,
            temperature=0.25,
            top_p=0.98,
            top_k=0,
            num_return_sequences=1,
        )
        texts = tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
        for text, size in zip(texts, lengths, strict=True):
            path = read_route(text)
            if text != answer(path) or sorted(path) != list(range(1, size + 1)):
                raise ValueError(f"Unexpected permutation at prompt {len(replies)}")
            replies.append(text)
    return replies


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_bytes((json.dumps(data, indent=2) + "\n").encode())
    temp.replace(path)


def run(data, output):
    raw = data.read_bytes()
    problems = [(r["times"], r["due"]) for r in map(json.loads, raw.splitlines())]
    if len(problems) != 4224 or any(set(r) != {"times", "due"} for r in map(json.loads, raw.splitlines())):
        raise ValueError("Expected only the frozen travel matrices and deadlines")
    if "H200" not in torch.cuda.get_device_name():
        raise ValueError("This grid requires the specified GPU")
    if output.exists() and any(output.glob("*.json")):
        raise FileExistsError("Use a fresh output directory for each run")
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    meta = {
        "gpu": torch.cuda.get_device_name(),
        "gpu_count": torch.cuda.device_count(),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "packages": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "peft", "huggingface_hub")},
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "base": [MODEL, REVISION],
        "adapters": [ROUTE, REPEAT],
        "weight_sha256": CHECKSUM,
        "batch": BATCH,
        "temperature": 0.25,
        "top_p": 0.98,
        "top_k": 0,
        "seeds": SEEDS,
        "prompts": len(problems),
        "cells": [],
    }
    logger.info("Loading pinned public weights")
    paths = fetch()
    model, tokenizer = load()
    for policy in ("base", "sft", "grpo", "repeat"):
        if policy == "repeat":
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model, tokenizer = load()
        if policy != "base":
            model = merge(model, [str(paths[policy])])
        for mode, mask in MASKS.items():
            for seed in SEEDS:
                key = f"{policy}-{mode}-{seed}"
                torch.cuda.synchronize()
                began = time.perf_counter()
                texts = sample(model, tokenizer, problems, mask, seed)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - began
                path = output / f"{key}.json"
                write(path, texts)
                stats = {
                    "cell": key,
                    "replies": len(texts),
                    "seconds": elapsed,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                meta["cells"].append(stats)
                logger.info("Completed %s, %d replies, %.3f seconds", key, len(texts), elapsed)
    meta["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    meta["including_load_seconds"] = time.perf_counter() - start
    write(output / "generation.json", meta)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("problems", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.problems, args.output)


if __name__ == "__main__":
    main()
