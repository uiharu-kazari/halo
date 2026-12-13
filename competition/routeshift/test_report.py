"""Check the map as sampling unit, data selection and counterfactual measures."""

import copy
import itertools
import random

import pytest
from audit_data import near_keys, parse_input
from choose import choose, plan
from failures import alternate_failures, describe
from generate import examples
from prepare import dump, reweight, select
from replay import options, series
from report import RULES, group_outcomes, heuristic, paired, summarize
from routing import answer, score


def test_paired_unit_and_counterfactual():
    cases = list(examples("dev", 6, set()))
    oracle = group_outcomes(cases, [answer(row["target"]) for row in cases])
    invalid = group_outcomes(cases, [""] * len(cases))
    summary = summarize([oracle, oracle])
    assert summary["pair_counts"] == dict.fromkeys(summary["pair_counts"], 12)
    assert summary["repair_when_forced"] == 1.0
    assert summary["overall"]["optimal"] == 1.0
    result = paired([invalid, invalid], [oracle, oracle], 200)
    assert result["ci95"] == [1.0, 1.0]
    assert result["maps"] == 6
    assert result["paired_feasibility"] == {"gain": 36}
    assert not summarize([invalid])["pair_counts"]["rename_same"]
    replay = [answer(cases[i - 2]["target"] if i % 3 == 2 else row["target"]) for i, row in enumerate(cases)]
    stuck = summarize([group_outcomes(cases, replay)])
    assert stuck["repair_when_forced"] == 0.0
    with pytest.raises(ValueError, match="triplet"):
        group_outcomes(cases[:-1], replay[:-1])


def test_baselines_do_not_use_solutions():
    for row in examples("dev", 6, set()):
        for rule in RULES:
            text = heuristic({"times": row["times"], "due": row["due"]}, rule)
            assert score(row, text)["strict"]


def test_selection_checks_trajectory_and_filters_ties():
    prompts = list(examples("rollout", 4, set()))
    groups = []
    for i, row in enumerate(prompts):
        right = answer(row["target"])
        wrong = answer(reversed(row["target"]))
        responses = [right] * 8 if i == 0 else [wrong] * 7 + [right]
        groups.append(
            {
                "prompt": row["messages"],
                "completions": [[{"role": "assistant", "content": text}] for text in responses],
                "rewards": [score(row, text)["reward"] for text in responses],
            }
        )
    kept, winners, oracle, ledger, stats = select(prompts, groups, count=3)
    assert len(kept) == 3 and winners == oracle and stats["tied"] == 1
    assert stats["route_tokens_per_arm"] == sum(len(r["due"]) * 8 for r in prompts[1:])
    assert all(item["winner"] == 7 for item in ledger)
    for transformed in (reweight(kept, exponent=8, bonus=0), reweight(kept, exponent=1, bonus=0.8)):
        for old, new in zip(kept, transformed, strict=True):
            assert old["prompt"] == new["prompt"] and old["completions"] == new["completions"]
            assert max(new["rewards"]) == 1
            assert min(new["rewards"]) <= min(old["rewards"])
    with pytest.raises(ValueError, match="Mismatched"):
        select(prompts, list(reversed(groups)), count=2)
    corrupted = copy.deepcopy(groups)
    corrupted[1]["rewards"][0] = -1
    with pytest.raises(ValueError, match="Reward"):
        select(prompts, corrupted, count=3)


def test_constant_advantage_controls_only_change_failed_answers():
    row = next(examples("rollout", 1, set()))
    stops = range(1, len(row["due"]) + 1)
    candidates = (answer(order) for order in itertools.permutations(stops))
    errors = [s for s in candidates if score(row, s)["reward"] == 0][:3]
    texts = [*errors, *errors, answer(row["target"]), answer(row["target"])]
    group = {
        "prompt": row["messages"],
        "completions": [[{"role": "assistant", "content": s}] for s in texts],
        "rewards": [score(row, s)["reward"] for s in texts],
    }
    assert len(texts) == 8
    for mode, count in [("collapse", 1), ("uniform", 3)]:
        result = alternate_failures(row, group, mode, random.Random(34))
        stats = describe([row], [group], [result])
        assert stats["unique_failures"] == count and stats["failures"] == 6
        assert result["rewards"] == group["rewards"]
        assert result["completions"][-2:] == group["completions"][-2:]
        assert result["completions"][:3] == result["completions"][3:6]


def test_near_duplicate_check_survives_a_permutation_and_one_edge_edit():
    row, renamed, _ = list(examples("dev", 1, set()))
    assert parse_input(row["messages"]) == (row["times"], row["due"])
    other = copy.deepcopy(renamed["times"])
    other[1][3] += 1
    other[3][1] += 1
    assert set(near_keys(row["times"])) & set(near_keys(other))


def test_selection_ignores_intermediates_and_replica_seeds():
    table = {k: {"overall": {"reward": 0.2}} for k in plan()}
    with pytest.raises(ValueError, match="complete"):
        choose({"grpo": table["grpo"]})
    table["scale.1152"]["overall"]["reward"] = 0.98
    table["scale-stale.44"]["overall"]["reward"] = 0.99
    assert choose(table)["selected"] == "expert"
    table["scale-stale"]["overall"]["reward"] = 0.7
    result = choose(table)
    assert result["selected"] == "scale-stale"
    assert result["supervised"] == "expert"
    assert "scale.1152" not in result["ranking"] and "scale-stale.44" not in result["ranking"]


def test_replay_rejects_edited_labels_and_missing_rows(tmp_path):
    rows = list(examples("dev", 3, set()))
    outputs = []
    for r in rows:
        text = answer(r["target"])
        outputs.append({"map": r["map"], "variant": r["variant"], "text": text, **score(r, text)})
    for seed in (42, 43, 44):
        dump(tmp_path / f"model-{seed}.jsonl", outputs)
    assert summarize(series(rows, tmp_path, "model"))["overall"]["reward"] == 1
    path = tmp_path / "model-44.jsonl"
    dump(path, outputs[:-1])
    with pytest.raises(ValueError):
        series(rows, tmp_path, "model")
    outputs[1]["reward"] = 0
    dump(path, outputs)
    with pytest.raises(ValueError, match="Score differs"):
        series(rows, tmp_path, "model")


def test_retention_pairs_ids_and_counts_direction(tmp_path):
    choices = [{"id": j, "category": "test", "exact": j % 2 == 0} for j in range(1024)]
    dump(tmp_path / "base-options.jsonl", choices)
    choices[1]["exact"] = True
    path = tmp_path / "trained-options.jsonl"
    dump(path, choices)
    result = options(tmp_path)
    assert result["paired"] == {"both": 512, "gain": 1, "loss": 0, "neither": 511}
    dump(path, list(reversed(choices)))
    with pytest.raises(ValueError, match="misaligned"):
        options(tmp_path)
