# Variable-length offline GRPO for Qwen3

On one H200, we measured a **1.5772×** geometric mean speedup with the official offline GRPO benchmark.
At batch 8, throughput went from 11.4 to 28.4 samples per second.
At batch 1 it went from 4.63 to 4.7. This fell within the noise margin and counted as 1.0×.

- Track `opt-hf`, category `other`, public fork branch `opt-hf`
- Model `Qwen/Qwen3-4B-Instruct-2507`
- Reference row `qwen3-4b-offline-grpo-1gpu`, seed 42, 3 interleaved repeats per side
- [Interactive writeup](https://huggingface.co/spaces/Iona401/Unpad-GRPO)
- Team lead: @uiharu-kazari

## What changed

The collator pads prompts on the left and completions on the right. The timed steps at batch 8 held
368,300 real tokens in 840,624 slots. With `HALO_GRPO_UNPAD=1`, the decoder gathers the attended
tokens before the first layer. Each row keeps its own FlashAttention segment and its original rotary positions.
The decoder scatters hidden states back before the LM head. The trainer uses the original rows, masks and loss function.

The measured change includes switching padded SDPA to variable-length FlashAttention 3.
Batch 1 keeps SDPA because there is no padding between rows. Every repeat passed the official data and loss checks.
The [report](artifacts/qwen3-4b-offline-grpo-1gpu/report.txt) includes both points. At batch 8, two steps ran slower.
Separate [diagnostics](artifacts/qwen3-4b-offline-grpo-1gpu/diagnostics/summary.json) found garbage collection pauses at those steps.

## Reproduce

Use the public `public.ecr.aws/whitecircle/halo:hopper-1.3.1` image. Run the command on the base and on this
branch in separate clean checkouts with separate scratch directories.

```bash
HALO_GRPO_UNPAD=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

## Reuse and limits

The change uses Halo, Transformers, FlashAttention, Qwen3 and the official UltraFeedback groups. The LM head
still reads a padded slice. The scope is a full fine-tune of dense Qwen3 text on one GPU without KL regularization,
PEFT or chunked scoring. Nearly uniform lengths can erase the gain.

## Acknowledgment

- Rules read and accepted by: @uiharu-kazari, 2026-12-06
