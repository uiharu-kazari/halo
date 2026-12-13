"""Check direct-answer accuracy on a fixed sample of MMLU-Pro, without training on it."""

import json
import random
import re
from string import ascii_uppercase

import torch
from datasets import load_dataset

REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"


def render_options(row, tokenizer):
    options = "\n".join(f"{ascii_uppercase[i]}. {s}" for i, s in enumerate(row["options"]))
    messages = [
        {"role": "system", "content": "Choose the best answer. Respond with the option letter only."},
        {"role": "user", "content": row["question"] + "\n" + options},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def check_retention(model, tokenizer, output, batch_size):
    data = load_dataset("TIGER-Lab/MMLU-Pro", revision=REVISION, split="test")
    indices = random.Random(713).sample(range(len(data)), 256)
    with output.open("w", encoding="utf-8") as f:
        for start in range(0, len(indices), batch_size):
            batch = [data[i] for i in indices[start : start + batch_size]]
            prompts = [render_options(row, tokenizer) for row in batch]
            tokens = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            ids = model.generate(
                input_ids=tokens.input_ids,
                attention_mask=tokens.attention_mask,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            texts = tokenizer.batch_decode(ids[:, tokens.input_ids.shape[1] :], skip_special_tokens=True)
            for row, text in zip(batch, texts, strict=True):
                match = re.match(r"[\s(*]*([A-J])\b", text)
                record = {"id": row["question_id"], "text": text, "exact": bool(match and match[1] == row["answer"])}
                f.write(json.dumps(record) + "\n")


@torch.inference_mode()
def score_options(model, tokenizer, output, batch_size):
    """Evaluate letter logits directly on a disjoint sample, avoiding a formatting confound."""
    data = load_dataset("TIGER-Lab/MMLU-Pro", revision=REVISION, split="test")
    # Reproduce the development probe exactly before removing its questions.
    excluded = set(random.Random(713).sample(range(len(data)), 256))
    indices = random.Random(4078).sample([i for i in range(len(data)) if i not in excluded], 1024)
    letters = [tokenizer.encode(c, add_special_tokens=False) for c in ascii_uppercase[:10]]
    if any(len(ids) != 1 for ids in letters):
        raise ValueError("Option labels must each be one token")
    ids = torch.tensor([tokens[0] for tokens in letters], device=model.device)
    with output.open("w", encoding="utf-8") as f:
        for start in range(0, len(indices), batch_size):
            batch = [data[i] for i in indices[start : start + batch_size]]
            prompts = [render_options(row, tokenizer) for row in batch]
            toks = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
            logits = model(**toks, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            scores = logits.index_select(1, ids).float().cpu()
            for row, values in zip(batch, scores, strict=True):
                choices = len(row["options"])
                if not 2 <= choices <= len(letters):
                    raise ValueError("Unexpected number of choices")
                picked = ascii_uppercase[int(values[:choices].argmax())]
                record = {
                    "id": row["question_id"],
                    "category": row["category"],
                    "prediction": picked,
                    "exact": picked == row["answer"],
                }
                f.write(json.dumps(record) + "\n")
