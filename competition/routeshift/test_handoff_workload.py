"""Verify that only unresolved rows enter a sparse model call."""

import pytest
from generate import examples
from handoff import handoff
from handoff_workload import plan
from routing import verify


def test_sparse_call_preserves_order_and_skips_successes():
    examples_ = list(examples("dev", 24, set()))
    problems = [(r["times"], r["due"]) for r in examples_]
    first = [handoff(t, d)[0] for t, d in problems]
    misses = [
        i for i, ((t, d), path) in enumerate(zip(problems, first, strict=True)) if not verify(t, d, path)["feasible"]
    ]
    assert 0 < len(misses) < len(problems)
    calls = []

    def mock(batch):
        calls.append(batch)
        return [tuple(range(1, len(d) + 1)) for _, d in batch]

    paths, assigned, _ = plan(problems, "selective", mock)
    assert assigned == misses
    assert calls == [[problems[i] for i in misses]]
    for i, p in enumerate(paths):
        assert p == (tuple(range(1, len(problems[i][1]) + 1)) if i in misses else first[i])
    solves = [item for i, item in enumerate(problems) if i not in misses]
    assert plan(solves, "selective", mock)[1:] == ([], len(solves))
    assert len(calls) == 1
    assert plan(problems, "exact")[1:] == ([], len(problems))
    assert plan(problems, "rule")[2] == len(solves)
    assert plan(problems, "retry")[2] >= len(solves)
    assert plan(problems, "full", mock)[1] == list(range(len(problems)))
    assert calls[-1] == problems
    with pytest.raises(ValueError, match="shorter"):
        plan(problems, "selective", lambda batch: [])
    with pytest.raises(ValueError, match="Invalid plan"):
        plan(problems, "full", lambda batch: [()] * len(batch))
