"""Merge the expert before stage two or export and verify a final ordered adapter stack."""

import argparse
import logging
from pathlib import Path

import torch
from evaluate import load, merge
from transformers import AutoModelForCausalLM, AutoTokenizer


def verify_export(source, tokenizer, folder):
    """Require identical tensors after a local BF16 reload, including tied weights."""
    restored = AutoModelForCausalLM.from_pretrained(
        folder, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", local_files_only=True
    ).eval()
    saved = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if tokenizer.get_vocab() != saved.get_vocab() or tokenizer.chat_template != saved.chat_template:
        raise ValueError("Tokenizer changed on export")
    before, after = source.state_dict(), restored.state_dict()
    if before.keys() != after.keys():
        raise ValueError("Parameter names changed on export")
    for key, tensor in before.items():
        if tensor.dtype != after[key].dtype or not torch.equal(tensor, after[key]):
            raise ValueError(f"Tensor mismatch at {key}")
    logging.info("Verified tokenizer and %d tensors with a local BF16 reload", len(before))


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--then", type=Path, help="Apply this second adapter after merging the first")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    model, tok = load()
    merged = merge(model, [args.adapter, args.then] if args.then else [args.adapter])
    if args.verify:
        merged.save_pretrained(args.output, max_shard_size="2GB")
    else:
        merged.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    if args.verify:
        verify_export(merged, tok, args.output)


if __name__ == "__main__":
    main()
