# RouteShift

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Team lead: @uiharu-kazari
- Public branch: ft-hf
- [Competition post](https://x.com/auracanvas/status/2132190593837305968)
- [Dispatch Lab](https://routeshift-lab.lovable.app/) on Lovable · [Handoff Lab](https://iona401-routeshift.static.hf.space/handoff.html) with Modal

## What changed

We compared supervised scaling, preference learning and offline GRPO on synthetic delivery problems with exact solutions. The best development score came from 36,864-map SFT followed by offline GRPO with one repeated mistake per prompt. We tested Qwen3-4B on new maps, changed deadlines, renamed stops and a separate street generator.

In Dispatch Lab, choose a checkpoint before revealing test results. In Handoff Lab, try the next stop and check the consequences. We tested a two-stop decoding check on 1,920 new maps using Modal. On the paired maps, GRPO completed 96.40% of tours on time versus 92.53% for a greedy rule with the same check. Exact search was faster than selective model calls and found a shortest tour for every case. [Follow-up results and replay](routeshift/handoff.md)

## Result and reproduction

Mean verified tour reward improved from **0.02560 to 0.73143**. We compared the same 288 synthetic maps with original, relabeled and tightened variants. Both policies used the same unused-letter grammar. Generation seeds 42, 43 and 44 give 2,592 replies per policy.

The share of on-time tours rose from 2.9% to 77.0%. A deterministic lookahead rule reached 79.3%. When each model could write a draft before giving its final answer, the base model reached 34.4% and the tuned model 77.3%. We reproduced the fixed-weight evaluation exactly. Training from scratch at the same seed produced different weights and a lower development score. The [interactive report](https://huggingface.co/spaces/Iona401/RouteShift) covers these checks and the full results.

Run from a clean checkout in `public.ecr.aws/whitecircle/halo:hopper-1.3.1` on one H200.

```bash
bash -c 'hf download Iona401/RouteShift --repo-type dataset --revision c8efc4d71a94fee734c36305a8a97dba1950c05b --include "test.jsonl" --include "reproduce/*.py" --local-dir /tmp/rs-data && hf download Iona401/RouteShift-Qwen3-4B --revision ac04344bac8baf1b63ad1751dbfcef6876369274 --include "adapters/*" --local-dir /tmp/rs-weights && python /tmp/rs-data/reproduce/evaluate.py /tmp/rs-data/test.jsonl /tmp/rs-out --also-base --adapter /tmp/rs-weights/adapters/stage1 /tmp/rs-weights/adapters/stage2 --permutation && python /tmp/rs-data/reproduce/report.py /tmp/rs-data/test.jsonl /tmp/rs-out'
```

## Scope and reuse

Halo supplies the trainers, Qwen the initial model, and Transformers and PEFT the inference stack. MMLU-Pro is a separate diagnostic. The routing generators, interventions, controlled experiments and evaluation code are new. These small synthetic tasks admit exact solutions. The result does not establish real-world dispatch capability.

## Acknowledgment

- Rules read and accepted by: @uiharu-kazari, 2026-12-06
