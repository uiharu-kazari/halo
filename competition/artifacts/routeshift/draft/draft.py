"""Exploratory draft-budget check on locked policies. No fitting or checkpoint choice.

Run inside the same Halo 1.3.1 Hopper image after the primary downloads.
Use python draft.py /tmp/rs-data /tmp/rs-weights /tmp/draft-run
Use python draft.py /tmp/rs-data /tmp/rs-weights /tmp/draft-run --replay
to recalculate the final-route scores on CPU from the six saved JSONL files.
The first reply has no grammar and is never selected or scored for the final metric.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import fmean

SEEDS = (42, 43, 44)
BATCH = 96
LIMIT = 1024
FINAL = (
    "Now give one final delivery order. Output only the letters separated by spaces. "
    "Use every stop once. Omit the depot."
)


def length(ids, eos):
    stop = next((i for i, t in enumerate(ids) if t in eos), None)
    return (stop, True) if stop is not None else (len(ids), False)


def draft_pairs(rows, model, tok, output, side, seed):
    from grammar import Permutation
    from transformers import set_seed

    def sample(messages, lengths=None):
        prompts = [tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in messages]
        if lengths is not None:
            for msg, text in zip(messages, prompts, strict=True):
                assert msg[-2]["content"] in text and msg[-1]["content"] in text
        inputs = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        width = inputs.input_ids.shape[1]
        filters = [] if lengths is None else [Permutation(tok, lengths, width, model.device)]
        ids = model.generate(
            **inputs,
            logits_processor=filters,
            max_new_tokens=LIMIT if lengths is None else max(lengths) + 1,
            pad_token_id=tok.pad_token_id,
            do_sample=True,
            temperature=0.25,
            top_p=0.98,
            top_k=0,
        )[:, width:]
        return tok.batch_decode(ids, skip_special_tokens=True), ids.tolist()

    eos = model.generation_config.eos_token_id
    ends = {eos} if isinstance(eos, int) else set(eos or [tok.eos_token_id])
    drafts = []
    set_seed(seed)
    for offset in range(0, len(rows), BATCH):
        chunk = rows[offset : offset + BATCH]
        texts, ids = sample([row["messages"] for row in chunk])
        for text, generated in zip(texts, ids, strict=True):
            tokens, ended = length(generated, ends)
            drafts.append((text, tokens, ended))
        print(side, seed, "first reply", len(drafts), "of", len(rows), flush=True)
    # Keep the first-turn draws separate from the second-turn RNG stream.
    set_seed(seed)
    with (output / f"{side}-{seed}.jsonl").open("w", encoding="utf-8") as f:
        for offset in range(0, len(rows), BATCH):
            chunk = rows[offset : offset + BATCH]
            samples = drafts[offset : offset + BATCH]
            followups = [
                [*row["messages"], {"role": "assistant", "content": draft[0]}, {"role": "user", "content": FINAL}]
                for row, draft in zip(chunk, samples, strict=True)
            ]
            final, _ = sample(followups, [len(row["due"]) for row in chunk])
            for row, text, (draft, tokens, ended) in zip(chunk, final, samples, strict=True):
                item = {
                    "map": row["map"],
                    "variant": row["variant"],
                    "text": text,
                    "first_tokens_excluding_eos": tokens,
                    "ended": ended,
                    "draft_sha256": hashlib.sha256(draft.encode("utf-8")).hexdigest(),
                }
                f.write(json.dumps(item) + "\n")
    print(side, seed, "final replies", len(rows), "first-turn mean tokens", fmean(s[1] for s in drafts), flush=True)


def recompute(rows, out):
    from report import group_outcomes, paired, read, responses, summarize

    runs = {}
    result = {
        "description": "Exploratory two-turn generation. One unscored draft, one scored permutation. No reranking.",
        "first_limit": LIMIT,
        "batch": BATCH,
        "seeds": list(SEEDS),
        "follow_up": FINAL,
        "temperature": 0.25,
        "top_p": 0.98,
        "top_k": 0,
        "first_turn": {},
        "conditions": {},
    }
    for side in ("base", "trained"):
        meta = []
        runs[side] = []
        for seed in SEEDS:
            path = out / f"{side}-{seed}.jsonl"
            series = group_outcomes(rows, responses(rows, path))
            runs[side].append(series)
            meta += read(path)
        summary = summarize(runs[side])
        if summary["overall"]["strict"] != 1 or len(meta) != len(SEEDS) * len(rows):
            raise ValueError("Invalid or incomplete final set")
        lengths = sorted(x["first_tokens_excluding_eos"] for x in meta)
        if any(x["ended"] != (x["first_tokens_excluding_eos"] < LIMIT) for x in meta):
            raise ValueError("Unexpected stop length")
        result["first_turn"][side] = {
            "n": len(meta),
            "mean_tokens": fmean(lengths),
            "limit_without_eos": sum(not x["ended"] for x in meta),
            "total_tokens": sum(lengths),
        }
        result["conditions"][side] = summary
    result["paired"] = paired(runs["base"], runs["trained"])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    sys.path.insert(0, str(args.data / "reproduce"))
    from report import read

    rows = read(args.data / "test.jsonl")
    if len(rows) != 864:
        raise ValueError("Expected the full frozen evaluation")
    if not args.replay:
        import torch
        from evaluate import load, merge

        args.output.mkdir(parents=True, exist_ok=True)
        model, tok = load()
        for side in ("base", "trained"):
            if side == "trained":
                model = merge(model, [args.weights / "adapters" / k for k in ("stage1", "stage2")])
            with torch.inference_mode():
                for seed in SEEDS:
                    draft_pairs(rows, model, tok, args.output, side, seed)
    stats = recompute(rows, args.output)
    path = args.output / "report.json"
    if args.replay:
        if json.loads(path.read_text(encoding="utf-8")) != stats:
            raise ValueError("Replay differs from stored results")
    else:
        path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    for side in ("base", "trained"):
        print(side, stats["conditions"][side]["overall"], stats["first_turn"][side])
    print("Paired change", stats["paired"])


if __name__ == "__main__":
    main()
