# RouteShift handoff study

[Handoff Lab](https://iona401-routeshift.static.hf.space/handoff.html) · [All replies](https://huggingface.co/datasets/Iona401/RouteShift-Handoff/tree/baffdd9974d17b3fd035c54c5002976f095347ac) · [Pilot](../artifacts/routeshift/handoff/pilot.json) · [Timed workloads](../artifacts/routeshift/handoff/performance.json)

On 1,152 fresh paired maps, GRPO with a two-stop check met every deadline on 96.40% of tours. A greedy rule with the same check reached 92.53%. The gap was +3.87 percentage points (95% map bootstrap interval +2.72 to +5.05). Compared with its SFT parent, GRPO gained 5.64 points on time with letters alone. With the two-stop check the gap shrank to +0.14 points (95% interval -0.20 to +0.48) and the share of shortest feasible tours fell by 7.00 points.

In a separate timed run, sending only the 258 rule misses out of 3,456 prompts to GRPO took 3.75 s for the whole workload versus 46.56 s for all prompts. The selective policy finished 97.89% on time. Against a second rule on the same misses, GRPO changed the on-time rate by +0.67 percentage points on paired maps and -0.65 points on directed streets. Exact search solved all 3,456 paired prompts optimally on CPU in 2.07 s. Times are medians of three runs after warm-up. These supplemental checks leave the original result intact.

The [comparison plan](https://github.com/uiharu-kazari/halo/blob/c65166674e8dcd1040c8ef8bc661f751b54bacec/competition/routeshift/handoff-plan.md) came before the new map draws. A separate [timing plan](https://github.com/uiharu-kazari/halo/blob/56f111132758db2ff6d5e068471665e1e9d26a57/competition/routeshift/handoff-timing-plan.md) came before the timed experiment and before opening any new model responses. The old answers suggested the checks. The original headline measure and selected weights are unchanged.

## Does the model help under the same check?

The prespecified difference is +3.87 percentage points on time for the selected model with a pair mask versus the pair rule on the paired family. The 95% map bootstrap interval is [+2.72, +5.05]. The second distribution, other weights and other outcomes are descriptive.

| Policy | Paired on time | Optimal | Mean reward | Street on time | Optimal | Mean reward |
|---|---:|---:|---:|---:|---:|---:|
| Direct rule | 81.13% | 38.45% | 0.77700 | 80.08% | 24.35% | 0.73938 |
| Pair rule | 92.53% | 44.16% | 0.88575 | 92.84% | 29.69% | 0.85717 |
| Pair rule, deadline first | 89.81% | 12.27% | 0.75666 | 97.66% | 5.60% | 0.72208 |
| Two-rule retry | 97.22% | 44.99% | 0.92557 | 99.61% | 30.47% | 0.91010 |
| Base, letters only | 3.40% | 0.68% | 0.02994 | 6.77% | 0.78% | 0.05546 |
| SFT, letters only | 72.73% | 41.29% | 0.70120 | 64.50% | 22.57% | 0.59747 |
| GRPO, letters only | 78.38% | 37.16% | 0.74548 | 75.35% | 19.23% | 0.67774 |
| Repeat SFT, letters only | 73.14% | 50.62% | 0.71357 | 65.97% | 24.83% | 0.61795 |
| Base, pair mask | 82.20% | 16.56% | 0.72375 | 90.89% | 7.34% | 0.71159 |
| SFT, pair mask | 96.26% | 51.45% | 0.92159 | 95.92% | 27.86% | 0.87093 |
| GRPO, pair mask | 96.40% | 44.44% | 0.91248 | 97.14% | 21.57% | 0.85899 |
| Repeat SFT, pair mask | 96.83% | 61.23% | 0.93664 | 95.88% | 29.64% | 0.87751 |
| GRPO with a switch to the rule | 96.51% | 45.50% | 0.91529 | 97.05% | 24.35% | 0.86658 |
| Rule first, GRPO on misses, simulated | 97.93% | 46.82% | 0.93667 | 99.00% | 31.42% | 0.91176 |

## How much did the GRPO stage add?

Compare the same SFT weights before and after GRPO. Each row keeps the same decoding constraint on both models. Entries are changes in percentage points with 95% whole-map bootstrap intervals. These secondary comparisons describe the fitted checkpoints.

| Family | Allowed moves | Change in on-time rate | Change in optimal rate |
|---|---|---:|---:|
| paired | Unused letters | +5.64 [+4.51, +6.69] | -4.13 [-5.30, -2.97] |
| paired | One-stop check | +1.06 [+0.48, +1.64] | -6.53 [-7.69, -5.35] |
| paired | Two-stop check | +0.14 [-0.20, +0.48] | -7.00 [-8.18, -5.82] |
| street | Unused letters | +10.85 [+8.51, +13.28] | -3.34 [-5.30, -1.39] |
| street | One-stop check | +2.99 [+1.61, +4.47] | -6.08 [-8.07, -4.12] |
| street | Two-stop check | +1.22 [+0.26, +2.21] | -6.29 [-8.38, -4.21] |

On paired maps the two-stop check leaves little room to distinguish the two models on deadlines. In the matched draws GRPO rescued 81 late answers and lost 66 on-time answers. The interval for their net difference includes zero. Both checkpoints still have room to shorten tours. Repeating SFT for four times as many supervised steps reached 96.83% on time and 61.23% optimal with the same check. This is a separate control with a different training budget.

The [full results](../artifacts/routeshift/handoff/results.json) include all 28 conditions on each family. The pilot used the earlier test after model selection. We also screened those old paths and explored alternative training controls. Those exploratory numbers stay in their own file.

The paired family has 1,152 maps, each with an original, relabeled and tightened variant. The street family has 768 additional maps with one prompt each and allows tied optima. Three generation seeds give 10,368 and 2,304 answers per model condition. Count a deterministic rule once per prompt. Repeat its answer for paired differences. We resample whole maps with all seeds and variants attached, 5,000 times. These draws describe variation across maps with fixed weights. They cannot estimate variability from fitting new models.

## How the checks work

At minute u after a candidate move, a remaining stop must be reachable by its own deadline. For every remaining pair a and b, at least one ordering must work. For a first, take the earlier of a's deadline and b's deadline minus the trip from a to b. Subtract the time from the candidate to a. This gives the latest possible u for that order. Take the larger bound across the two orders. The diagonal tests one stop. These bounds use only the prompt and generated prefix.

Every matrix passed the directed triangle inequality. A direct leg lower-bounds any detour, so a failed test proves this move cannot finish on time. Passing all tests can still miss a larger conflict. For example, with unit legs and three deliveries due in two minutes, every pair fits, yet all three cannot.

- The [mask](handoff_mask.py) removes failing logits before the next sample. When all choices fail it restores the unused letters. Independent CPU checks replay the resulting actions.
- The [rule](handoff.py) minimizes direct misses, the pair failure flag when relevant, travel, deadline and letter, in that order. The urgent variant switches travel and deadline.
- A model-first handoff accepts the letters-only prefix up to the first rejected move. The rule replaces that move and everything after it. The suffix never informs the handoff decision. The replay asserts that every originally feasible tour stays identical.
- A rule-first handoff simulates the entire route before departure. Only a missed deadline justifies a new plan. One can retry with the urgent rule or ask the pair-masked model. The grid estimates this policy using the full set of saved responses. The separate experiment below runs the reduced batch for real.

The [audit](../artifacts/routeshift/handoff/audit.json) found no exact or possible one-edge overlap with 164,864 training matrices or 816 previous evaluation matrices. The same checks ran between new maps. This cannot exclude arbitrary similarity. The [independent solver](check_labels.py) verified all 4,224 reference costs and multiplicities by branch and bound. A correctly timed shortest tour scores one even when it differs from the stored text.

## What does selective inference cost?

The [timing records](../artifacts/routeshift/handoff/timing.json) cover two complete workloads, three repeats per path. A model request is one prompt. A batch can contain up to 96 prompts. Times below are medians in seconds for each workload inside the same job. Each measurement includes planning, generation where needed and final feasibility checks. Initialization, network transfer, the warm-up batch, storage and scoring against labels are excluded.

| Family | Planner | Model requests per run | Seconds | On time | Optimal | Mean reward |
|---|---|---:|---:|---:|---:|---:|
| paired | cpu.rule | 0 | 0.1414 | 92.53% | 44.16% | 0.88575 |
| paired | cpu.retry | 0 | 0.1659 | 97.22% | 44.99% | 0.92557 |
| paired | cpu.exact | 0 | 2.0695 | 100.00% | 100.00% | 1.00000 |
| paired | base.full | 3456 | 46.2563 | 82.20% | 16.56% | 0.72375 |
| paired | base.selective | 258 | 3.7526 | 95.49% | 44.96% | 0.91210 |
| paired | grpo.full | 3456 | 46.5630 | 96.40% | 44.44% | 0.91248 |
| paired | grpo.selective | 258 | 3.7453 | 97.89% | 46.88% | 0.93643 |
| street | cpu.rule | 0 | 0.0346 | 92.84% | 29.69% | 0.85717 |
| street | cpu.retry | 0 | 0.0386 | 99.61% | 30.47% | 0.91010 |
| street | cpu.exact | 0 | 0.7721 | 100.00% | 100.00% | 1.00000 |
| street | base.full | 768 | 10.4817 | 90.58% | 7.03% | 0.70779 |
| street | base.selective | 55 | 1.0413 | 97.22% | 30.16% | 0.89301 |
| street | grpo.full | 768 | 10.0991 | 97.05% | 21.14% | 0.85792 |
| street | grpo.selective | 55 | 0.8638 | 98.96% | 31.34% | 0.91151 |

On paired maps the actual selective GRPO path differed from two rules by +0.67 percentage points on time, with a descriptive 95% interval [+0.02, +1.31]. It changed 75 routes relative to the simulation and differed by -0.039 points on time.

On street maps the actual selective GRPO path differed from two rules by -0.65 percentage points on time, with a descriptive 95% interval [-1.30, -0.04]. It changed 31 routes relative to the simulation and differed by -0.043 points on time.

Changing batch composition changes random draws and can affect numerical rounding. The fallback comparison changes sign across families. On directed streets the second rule is both faster and more reliable on deadlines. For these small problems we would use exact search on CPU. It solved every prompt optimally in less time than selective model inference. The experiment measures how a model uses constraints on synthetic problems. It establishes no need for an LLM in real dispatch.

## Replay with no GPU

Run from the public `ft-hf` checkout with Python 3.12, NumPy and the Hub CLI. The scripts use the prediction texts and verify the input and output hashes. Their summaries go outside the checkout.

```bash
hf download Iona401/RouteShift-Handoff --repo-type dataset --revision baffdd9974d17b3fd035c54c5002976f095347ac --local-dir /tmp/rs-handoff && python competition/routeshift/handoff_score.py /tmp/rs-handoff /tmp/rs-replay.json && python competition/routeshift/handoff_timing_score.py /tmp/rs-handoff /tmp/rs-timing.json
```

For the pilot only, download `Iona401/RouteShift` at `c8efc4d71a94fee734c36305a8a97dba1950c05b` as a dataset into `/tmp/old`. Run `python competition/routeshift/handoff_pilot.py /tmp/old /tmp/pilot.json`.

## Regenerate the new answers

The optional commands below use Modal resources. They require a configured Modal profile. The drivers mount the routing scripts and use the public Halo Hopper 1.3.1 image. They download public model repositories anonymously. No credentials are sent to inference code. Use a new output directory. Each GPU command uses a single H200.

```bash
cd competition/routeshift
export MODAL_IMAGE_BUILDER_VERSION=2025.06
uvx --from modal==1.7.0 modal run handoff_draw.py --output /tmp/fresh-routes
uvx --from modal==1.7.0 modal run handoff_modal.py --data /tmp/fresh-routes
uvx --from modal==1.7.0 modal run handoff_clock.py --data /tmp/fresh-routes
python handoff_score.py /tmp/fresh-routes /tmp/fresh-scores.json
python handoff_timing_score.py /tmp/fresh-routes /tmp/fresh-time.json
```

The two CPU build runs matched byte for byte on cases, shard hashes and audit. The generation job uses only matrices and deadlines. It loads the pinned base, then merges stage one and stage two in order. Repeat SFT starts from a freshly reloaded base and uses the [archived control](https://huggingface.co/Iona401/RouteShift-Repeat-SFT/tree/3c805b9a21c6ad23a4a561fcd2fdd0e3b8b3cf80). Three sampling seeds are repeated across each checkpoint and decoder. The timings and stochastic answers can vary across software and hardware.

## Platforms used

Modal CPU workers built 32 shards, checked overlap with earlier maps, repeated the build, certified route labels by branch and bound and scored the replies. One Modal H200 generated 152,064 tours with four checkpoints, three decoders and three seeds. The GPU function ran for 36.64 minutes, including 35.58 minutes inside the generation loops. A separate timed service check used another single H200 function for 7.49 minutes. These are elapsed times for the experiment. They exclude separate environment checks.

The original training and evaluation used Hugging Face Jobs. The Hub hosts the checkpoints, datasets and report. We used 4.40 free Lovable credits in two builds for [Dispatch Lab](https://routeshift-lab.lovable.app/).

## Test status

The routing tests passed. A separate Halo CPU conventions run passed 804 of 805 tests. The GPT-OSS gradient comparison in `test_ep_grad_scoring.py` failed at its cosine threshold. The same assertion failed in isolation on the untouched Halo base and in our checkout. No trainer code or threshold changed.
