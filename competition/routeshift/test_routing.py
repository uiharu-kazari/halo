"""Independent exhaustive checks of the solver, intervention and scoring."""

import itertools
import random

import pytest
from check_labels import certify, validate
from generate import build_map, examples, fingerprint, matrix
from preferences import pair_indices
from prepare import dump
from routing import answer, optimum, read_route, score, verify
from scale import schedule
from street import distances, make_case


def brute(times, limits):
    results = []
    nodes = range(1, len(times))
    for order in itertools.permutations(nodes):
        path = (0, *order, 0)
        minutes = [times[a][b] for a, b in itertools.pairwise(path)]
        if all(sum(minutes[:i]) <= limits[k - 1] for i, k in enumerate(order, 1)):
            results.append((sum(minutes), order))
    if not results:
        return None
    cost, best = min(results)
    return cost, best, sum(c == cost for c, _ in results)


def test_solver_handles_ties_and_infeasible_maps():
    t = [[0, 3, 3], [3, 0, 4], [3, 4, 0]]
    assert optimum(t, [3, 3]) is None
    assert optimum(t, [7, 7]) == (10, (1, 2), 2)
    assert optimum(t, [3, 7]) == (10, (1, 2), 1)
    assert verify(t, [3, 7], [1, 2])["cost"] == 10


def test_dp_matches_permutation_enumeration():
    rng = random.Random(888)
    for n in range(3, 8):
        for _ in range(7):
            times = [[rng.randrange(1, 8) if i != j else 0 for i in range(n + 1)] for j in range(n + 1)]
            due = [rng.randint(3, n * 7) for _ in range(n)]
            result = optimum(times, due)
            exact = brute(times, due)
            if exact is None:
                assert result is None
            else:
                assert result[0] == exact[0] and result[2] == exact[2]
                assert verify(times, due, result[1])["feasible"]
                assert certify(times, due, result[1], result[2]) == result[0]


def test_parser_and_negative_examples():
    row = {"times": [[0, 3, 3], [3, 0, 4], [3, 4, 0]], "due": [3, 7], "best": 10}
    for text in ["A B", "0 -> A -> B -> 0", '["A","B"]', "Route: A,B"]:
        assert score(row, text)["reward"] == 1
    for bad in ["A A", "B A", "A", "A B C", "A B\nB A", "A B 0 0", "A B cost=0", "A B A", "A C", '["A", 5]', ""]:
        assert score(row, bad)["reward"] == 0
    assert not verify(row["times"], row["due"], [True, 2])["valid"]
    assert read_route("0 A B 0") == (1, 2)


def test_held_out_counterfactuals():
    seen = set()
    records = list(examples("dev", 18, seen))
    assert len(records) == 54 and len(seen) == 18
    for i in range(0, len(records), 3):
        base, renamed, changed = records[i : i + 3]
        assert {fingerprint(r["times"]) for r in [base, renamed, changed]} == {fingerprint(base["times"])}
        assert base["best"] == renamed["best"] < changed["best"]
        assert base["times"] == changed["times"]
        assert sum(a != b for a, b in zip(base["due"], changed["due"], strict=True)) == 1
        assert [renamed["old_ids"][v] for v in renamed["target"]] == base["target"]
        assert not score(changed, answer(base["target"]))["feasible"]
        for r in (base, renamed, changed):
            assert score(r, answer(r["target"]))["optimal"]
            assert matrix(r["points"], r["kind"]) == r["times"]


def test_random_interventions_match_brute():
    rng = random.Random(307)
    for n in (5, 6, 7):
        for k in ("radial", "grid", "oneway"):
            for r in build_map(rng, n, k, "check", set()):
                assert brute(r["times"], r["due"]) == (r["best"], tuple(r["target"]), 1)


def test_matched_diversity_schedule():
    block, distinct, repeat = set(), set(), set()
    one = schedule("scale", block, 12)
    unique = schedule("distinct", distinct, 12)
    recycled = schedule("repeat", repeat, 12)
    assert len(one) * 4 == len(unique) == len(recycled) == 96
    assert block == repeat < distinct and len(distinct) == 48
    assert all(recycled.count(x) == 4 for x in one)
    assert sum(x == y for x, y in zip(unique, recycled, strict=True)) == len(one)
    for x, y in zip(unique, recycled, strict=True):
        assert len(x["messages"][-1]["content"]) == len(y["messages"][-1]["content"])


def test_preference_pairs_stay_strict_when_scores_tie():
    for rewards, expected in [([1, *([0] * 7)], 3), ([0, 0, 0, 1, 2, 2, 2, 2], 0), (list(range(8)), 0)]:
        pairs, changes = pair_indices(rewards, random.Random(11))
        assert len(pairs) == 4 and changes == expected
        assert all(rewards[i] > rewards[j] for i, j in pairs)
        if not changes:
            assert sorted(itertools.chain.from_iterable(pairs)) == list(range(8))


def test_separate_street_probe_uses_shortest_paths_and_keeps_ties():
    edges = [(0, 1, 4), (1, 0, 3), (1, 3, 1), (3, 1, 2), (0, 2, 1), (2, 0, 6), (2, 3, 2), (3, 2, 2)]
    assert distances(edges, [0, 3], side=2) == [[0, 3], [5, 0]]
    rng = random.Random(909)
    ties = 0
    for j in range(32):
        row = make_case(rng, 5, j)
        assert all(d > 0 and d % 20 == 0 for d in row["due"])
        assert distances(row["edges"], row["points"]) == row["times"]
        assert (row["best"], tuple(row["target"]), row["optima"]) == brute(row["times"], row["due"])
        ties += row["optima"] > 1
    assert ties


def test_independent_certificate_rejects_late_suboptimal_and_wrong_multiplicity():
    t = [[0, 1, 1], [2, 0, 1], [1, 3, 0]]
    with pytest.raises(ValueError, match="Faster"):
        certify(t, [10, 10], (2, 1))
    with pytest.raises(ValueError, match="deadline"):
        certify(t, [2, 10], (2, 1))
    t = [[0, 3, 3], [3, 0, 4], [3, 4, 0]]
    with pytest.raises(ValueError, match="found 2"):
        certify(t, [7, 7], (2, 1))
    assert certify(t, [7, 7], (1, 2), 2) == 10


def test_label_scan_reuses_prompts_and_checks_repeated_labels(tmp_path):
    rows = list(examples("expert", 4, set()))
    dump(tmp_path / "expert.jsonl", rows)
    dump(tmp_path / "repeat.jsonl", rows * 3)
    result = validate(tmp_path, ["expert", "repeat"])
    assert result["unique_prompts"] == 8 and result["rows"] == 32
    rows[0]["messages"][-1]["content"] = "A A"
    dump(tmp_path / "repeat.jsonl", rows)
    with pytest.raises(ValueError, match="Inconsistent"):
        validate(tmp_path, ["expert", "repeat"])
