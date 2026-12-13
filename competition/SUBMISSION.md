# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Team lead: @uiharu-kazari
- Public branch: ft-mistral
- [Interactive report and prediction replay](https://huggingface.co/spaces/Iona401/MindChange)
- [Competition post on X](https://x.com/auracanvas/status/2132088692886085763)

## What changed and why

MindChange tracks the day, time, headcount and location after a customer changes a booking. A Python simulator records each accepted edit on a stack. The model learns to return the final state after revisions, resets, ignored proposals and undo requests. Halo trained a text LoRA on 6,144 histories of 3 to 8 messages.

## Result

On one H200, complete state accuracy rose from 0.1015625 to 0.7298177083333334 on 512 held-out transcripts, averaged over seeds 42, 43 and 44. We required exact keys, types and values after extracting one JSON object. The test balances four lengths and four domains. The manifest reports every slice, including the conference room schema absent from training. See competition/mindchange/results for predictions, paired estimates and training metrics.

## How to reproduce

Run in the Halo hopper-1.3.0 image on one H200. The command downloads the pinned scripts, data and adapter, then scores both models. It ran without a token in 158 seconds on the base checkout and 163 seconds on the submission.

```bash
bash -c 'hf download Iona401/MindChange --repo-type dataset --revision 26992bd458a099067dc07d8fef50f3c89a5ace6f --local-dir /tmp/mc-data && hf download Iona401/MindChange-Ministral-3-8B --revision d9274dbe2af72789b309b4e709a9844bef61b4d7 --local-dir /tmp/mc-adapter && python /tmp/mc-data/reproduce/evaluate.py /tmp/mc-data/test.jsonl /tmp/mc-out --adapter /tmp/mc-adapter --also-base && python /tmp/mc-data/reproduce/report.py /tmp/mc-out'
```

## What it builds on

We adapted [Halo's SFT recipes](https://github.com/whitecircle/halo/tree/70cd62be9e925056afac9b8fa005bb72573079f8/examples/sft/ministral3) for [Ministral 3 8B Instruct 2512 BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2). The simulator generates all training examples. [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be) appears only in the separate retention check.

## Limits

The input is one numbered English transcript. Train and test use different wording but the same transition rules. Longer sequences still cause errors. On 24 additional conversational examples the model got 15 right versus 8 before. Direct-answer accuracy on 256 MMLU-Pro questions fell from 0.4375 to 0.4296875.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @uiharu-kazari, 2026-12-06
