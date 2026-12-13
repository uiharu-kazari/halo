"""Check direct-answer accuracy on a fixed sample of MMLU-Pro, without training on it."""

import json
import random
import re
from string import ascii_uppercase

import torch
from datasets import load_dataset

REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"


@torch.inference_mode()
def check_retention(model, tokenizer, output, batch_size):
    data = load_dataset("TIGER-Lab/MMLU-Pro", revision=REVISION, split="test")
    indices = random.Random(713).sample(range(len(data)), 256)
    with output.open("w", encoding="utf-8") as f:
        for start in range(0, len(indices), batch_size):
            batch = [data[i] for i in indices[start : start + batch_size]]
            prompts = []
            for row in batch:
                options = "\n".join(f"{ascii_uppercase[i]}. {s}" for i, s in enumerate(row["options"]))
                messages = [
                    {"role": "system", "content": "Choose the best answer. Respond with the option letter only."},
                    {"role": "user", "content": row["question"] + "\n" + options},
                ]
                prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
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
