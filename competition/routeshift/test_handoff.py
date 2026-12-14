"""Exercise both decoders using old development maps and arbitrary prefixes."""

import random
from itertools import permutations

import torch
from generate import examples
from grammar import Permutation
from handoff import check_mask, handoff, risks
from handoff_mask import PairScreen
from report import heuristic
from routing import answer, verify
from screen import Reachability
from street import make_case
from test_grammar import Symbols


def possible(times, due, at, start, order):
    for node in order:
        start += times[at][node]
        if start > due[node - 1]:
            return False
        at = node
    return True


def reference(row, prefix, pairs):
    times, due = row["times"], row["due"]
    minute = at = 0
    for stop in prefix:
        minute += times[at][stop]
        at = stop
    left = sorted(set(range(1, len(due) + 1)) - set(prefix))
    keep = set()
    for j in left:
        valid = all(possible(times, due, at, minute, [j, k]) for k in left)
        if valid and pairs:
            valid = all(
                possible(times, due, at, minute, [j, a, b]) or possible(times, due, at, minute, [j, b, a])
                for a in left
                for b in left
                if a < b and a != j and b != j
            )
        assert valid == (not any(risks(times, due, left, at, minute, j, pairs=pairs)))
        if valid:
            keep.add(j)
    return keep or set(left)


def test_batched_masks_match_exhaustive_two_stop_reference():
    rng = random.Random(85273)
    rows = list(examples("dev", 18, set())) + [make_case(rng, 5 + i, i) for i in range(6)]
    lengths = [len(row["due"]) for row in rows]
    for pairs, cls in [(True, PairScreen), (False, Reachability)]:
        screen = cls([(r["times"], r["due"]) for r in rows], "cpu")
        grammar = Permutation(Symbols(), lengths, 0, "cpu", screen=screen)
        for repeat in range(5):
            paths = [
                r["target"] if not repeat else rng.sample(r["target"], n) for r, n in zip(rows, lengths, strict=True)
            ]
            packed = [[v + (26 if i else 0) for i, v in enumerate(path)] + [0] * (10 - len(path)) for path in paths]
            for step in range(11):
                logits = grammar(torch.tensor(packed)[:, :step], torch.zeros(len(rows), 53))
                for r, (row, path) in enumerate(zip(rows, paths, strict=True)):
                    allowed = torch.isfinite(logits[r]).nonzero().flatten().tolist()
                    if step >= len(path):
                        assert allowed == [0]
                        continue
                    keep = reference(row, path[:step], pairs)
                    assert {t - (26 if step else 0) for t in allowed} == keep
                    if not repeat:
                        assert path[step] in keep


def test_direct_rule_matches_original_and_optima_survive():
    for row in examples("dev", 24, set()):
        times, due, target = row["times"], row["due"], tuple(row["target"])
        assert answer(handoff(times, due, pairs=False)[0]) == heuristic(row, "lookahead")
        for pairs in (True, False):
            check_mask(times, due, target, pairs=pairs)
            assert handoff(times, due, target, pairs=pairs) == (target, None)


def test_pair_check_catches_conflict_and_stops_reading():
    # A is closest. From A, B or C is individually possible, but visiting both is too late.
    times = [[0, 1, 2, 2], [1, 0, 3, 3], [2, 3, 0, 2], [2, 3, 2, 0]]
    due = [10, 4, 4]
    assert risks(times, due, [1, 2, 3], 0, 0, 1, pairs=False) == (0, False)
    assert risks(times, due, [1, 2, 3], 0, 0, 1, pairs=True) == (0, True)

    def proposal():
        yield 1
        raise AssertionError("Suffix consumed")

    assert handoff(times, due, proposal()) == ((2, 3, 1), 1)
    assert handoff(times, due, deadline_first=True) == ((2, 3, 1), None)


def test_every_feasible_small_route_survives_and_every_late_one_triggers():
    for row in examples("dev", 1, set()):
        times, due = row["times"], row["due"]
        for route in permutations(row["target"]):
            was_feasible = verify(times, due, route)["feasible"]
            for pairs in (True, False):
                result, switch = handoff(times, due, route, pairs=pairs)
                assert (switch is None) == was_feasible
                if was_feasible:
                    assert result == route
                assert sorted(result) == sorted(route)


def test_a_larger_conflict_can_escape_the_pair_check():
    # After A there is room for two more stops by minute three, but never three.
    times = [[int(i != j) for i in range(5)] for j in range(5)]
    due = [8, 3, 3, 3]
    assert risks(times, due, [1, 2, 3, 4], 0, 0, 1, pairs=True) == (0, False)
    assert verify(times, due, [2, 3, 4, 1])["feasible"]
    assert not any(verify(times, due, [1, *suffix])["feasible"] for suffix in permutations([2, 3, 4]))
