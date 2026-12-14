# When should a rule ask a trained planner for help?

## Plan fixed before drawing the new maps

The original RouteShift evaluation and checkpoint choice stand. I used those
earlier responses to explore why routes fail and to design this follow-up.
For instance, two stops can each be in reach, yet neither ordering can
deliver both on time. Those observations are exploratory. This study tests
fixed policies on new draws. No new training or checkpoint selection.

## Primary question

On the new paired maps, does the selected offline GRPO policy deliver more
on-time tours than a deterministic greedy rule when both can check every
remaining pair? Compare fresh pair-masked generation against the pair rule
starting at the depot. The primary estimate is the difference in on-time
rates in percentage points. Report a paired 95% map bootstrap interval.
An interval spanning zero leaves the direction open. Also report optimal
rate and mean reward so that a longer trip counts against a policy.

## Inputs and controls

- Freeze the generators and grammar from RouteShift commit
  `90369a4317c9361b42f17d34debbda3b48fc147e`. Use 16 shards in order,
  indexed from 0. Each has two independent Python Random streams.
- Seed `60102026 + shard` supplies 72 paired maps. For index i within the
  shard, use `build_map` with 5 + (i mod 6) stops and `KINDS[(i // 6) % 3]`.
  Use a fresh seen set per shard. Emit original, `rename` and tight, in order.
  This gives 1,152 maps with 64 of each size and kind combination.
- Seed `70102026 + shard` supplies 48 directed street maps via `make_case`
  with 5 + (i mod 6) stops. Analyze these 768 maps separately. Place all
  paired prompts before all street prompts. Total 4,224 prompts.
- Before sampling, check directed triangle inequalities, prompt round trips,
  optima and matrix fingerprints against training, development, prior tests
  and the new maps. Flag possible one-edge matches by dropping two sorted
  rows as in `audit_data.py`. If a fingerprint or near key collides across
  map IDs, replace the affected new stream by adding 1,000,000 to its seed
  and record the change. For two new streams retain the earlier stream.
  Each variant and each seed stays with its original map throughout.
- Use Qwen3-4B-Instruct-2507 at `cdbee75f17c01a7cc42f958dc650907174af0554`,
  its SFT parent adapter, the parent plus the selected GRPO adapter
  (both at `Iona401/RouteShift-Qwen3-4B@ac04344bac8baf1b63ad1751dbfcef6876369274`),
  and the independent 18,432-step repeat SFT adapter on the same base
  (`fbd831c84f8f994a6a725a5d3c713224689653812381b3852190b22f41f46b46`).
  Repeat SFT used four times as many supervised steps as the parent.
- One H200, Halo Hopper 1.3.1, BF16, SDPA. Merge the adapters in order.
  For each policy and each decoder start with seeds 42, 43, 44 in turn,
  batch 96, temperature 0.25, top-p 0.98, top-k 0, one sample per prompt.
  Use the same unused-letter grammar in all cells. Generate fresh sequences
  for grammar alone, direct mask and pair mask. Save every reply.

## What each policy sees

At each step consider an unused candidate. Count how many unserved stops
(including the candidate) would be late even if reached directly from it
after this move. The direct check requires zero misses. The pair check also
requires each pair of other remaining stops to admit at least one on-time
order from the candidate. A direct leg lower-bounds any detour on these
maps. These checks can prove a move hopeless but can miss larger conflicts.
If all moves fail a mask, restore all unused choices. No policy sees a
witness, optimum, score or future model decisions.

1. Rank rule moves by direct miss count, then a pair failure bit (zero
   for the direct rule or when direct misses exist), then travel, deadline,
   letter. The rule uses the smallest tuple. Also try a second rule that
   swaps deadline and travel in this tuple.
2. For each grammar-only output, replay from the start. At the first
   rejected move discard that move and the entire suffix. Use the matching
   rule from this point. Test direct and pair handoffs separately. Verify
   that every previously feasible route survives unchanged.
3. For the reverse handoff run the pair rule first. If that route is late,
   replace it with one pair-masked model answer from the depot. Compare
   against giving the same failed cases to the deadline-first pair rule.
   This simulates selective calls using the full recorded grid. The call
   fraction is not a throughput measurement.

## Reporting

Reward is zero for a miss and otherwise optimum round-trip time divided by
actual time. The exact dynamic program is an attainable ceiling on these
small inputs. Record generation wall time separately from model loading
and offline replay. Score every condition and report the rule-only
baselines once per prompt, aligning them to each seed for differences.
For each distribution use 5,000 whole-map resamples with replacement
(NumPy default_rng, seed 62011, equal weight per map, percentile endpoints).
Keep all seeds and variants together. All comparisons except the primary
one are descriptive, including results by size, distribution and training
stage. No correction for multiple comparisons. Uncertainty describes maps
for these fixed checkpoints and draws. It excludes training variability.
