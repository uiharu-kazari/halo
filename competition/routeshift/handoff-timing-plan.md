# A separate timing check for the rule-first simulation

This addendum was written while the first H200 run was generating replies.
I had the cases, the archive audit, the old exploratory results and generation
times. I had no new model replies or fresh scores. The original question,
weights, primary comparison and scoring plan stay fixed.

Can routing the unresolved prompts to the GPU reduce elapsed time in an
actual batch run? The earlier plan simulates this from a full grid. Here
only the failed requests enter a separate model call. We also time two
pure CPU alternatives. These measurements are descriptive.

## Fixed procedure

- Use the same 4,224 requests, in the same order, stripped to the matrix
  and deadlines. Process the 3,456 paired prompts as one workload and the
  768 street prompts as another. No weights, thresholds or rules change.
- Start a separate Modal job on one H200 with six requested CPU cores and
  the same Halo Hopper 1.3.1 image. Use the untuned base and selected GRPO
  checkpoint. Reset the generator for each model workload with seeds 42,
  43 and 44. One seed is one timing repeat. Use the same pair mask, BF16,
  chat template, batch 96, temperature 0.25, top-p 0.98 and top-k 0.
- Before timing a model, warm up with one full batch. Synchronize CUDA on
  either side of every model measurement. Run full then selective for
  seeds 42 and 44, selective then full for 43. Record every time and
  report the median of three for each workload and policy.
- **Full** sends every prompt to the model. **Selective** computes the
  nearest pair rule for every prompt, checks its deadlines before departure
  and sends only the misses to the model in their original order. It uses
  the returned model plans for those rows and retains the rest. Include
  rule calculation, tokenization, generation, decoding, merging and final
  deadline checks. Exclude loading, warm-up, I/O, scoring against gold
  solutions, network transit and Modal startup. Save all returned plans.
- **Rule only** computes the pair rule once. **Retry** uses the pair rule
  and retries only misses using deadline before distance. **Exact** runs
  the existing Held–Karp solver independently for each request with no
  cached solutions. These are single-process CPU paths with the same
  final deadline checks. Run each three times inside the same job.
- For each path report elapsed seconds and number of model requests.
  Verify feasibility, optimality and reward on all replies. Different
  batch composition changes random draws and can affect rounding. Do
  not claim equality of the sparse answers with those simulated from the
  full batch. Report their difference. Keep all variants and sampling
  seeds together for map bootstrap intervals on the on-time difference
  between the actual selective GRPO path and the two-rule retry.
  Treat the runs as bulk service with a loaded model. Per-request
  latency, cost and speedups on larger tasks remain unmeasured.
