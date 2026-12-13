"""Token-level checks for the shared grammar and the separate optional routing filter."""

import math

import torch
from generate import examples
from grammar import Permutation
from screen import Reachability
from token_probe import analyze, check_derivative


class Symbols:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(text[-1]) - 64 + (26 if text.startswith(" ") else 0)]


def test_permutation_uses_only_the_prefix_and_sizes():
    grammar = Permutation(Symbols(), [2, 4], 2, "cpu")
    scores = torch.arange(53, dtype=torch.float32).repeat(2, 1)
    prefix = torch.tensor([[9, 7], [2, 3]])
    for tokens, expected in [
        ([[], []], [[1, 2], [1, 2, 3, 4]]),
        ([[1], [4]], [[28], [27, 28, 29]]),
        ([[1, 28], [4, 27]], [[0], [28, 29]]),
        ([[1, 28, 0], [4, 27, 29]], [[0], [28]]),
    ]:
        ids = torch.cat([prefix, torch.tensor(tokens, dtype=torch.long)], dim=1)
        filtered = grammar(ids, scores)
        for row, keep in enumerate(expected):
            assert torch.isfinite(filtered[row]).nonzero().flatten().tolist() == keep
            assert filtered[row, keep].tolist() == scores[row, keep].tolist()


def test_screen_agrees_with_independent_reachability_and_preserves_optimal_route():
    rows = list(examples("dev", 18, set()))
    screen = Reachability([(row["times"], row["due"]) for row in rows], "cpu")
    grammar = Permutation(Symbols(), [len(row["due"]) for row in rows], 0, "cpu", screen=screen)
    padded = [r["target"] + [0] * (10 - len(r["target"])) for r in rows]
    tokens = torch.tensor([[x + (26 if i and x else 0) for i, x in enumerate(order)] for order in padded])
    for step in range(11):
        logits = grammar(tokens[:, :step], torch.zeros(len(rows), 53))
        for r, row in enumerate(rows):
            path, due, times = row["target"], row["due"], row["times"]
            if step >= len(path):
                assert torch.isfinite(logits[r]).nonzero().flatten().tolist() == [0]
                continue
            prefix = [0, *path[:step]]
            curr = prefix[-1]
            elapsed = sum(times[i][j] for i, j in zip(prefix[:-1], prefix[1:], strict=True))
            rest = path[step:]
            safe = {j for j in rest if all(elapsed + times[curr][j] + times[j][k] <= due[k - 1] for k in rest)}
            assert path[step] in safe
            valid = torch.isfinite(logits[r]).nonzero().flatten().tolist()
            assert {v - (26 if step else 0) for v in valid} == safe


def test_hybrid_does_not_hide_an_impossible_deadline():
    screen = Reachability([([[0, 4, 5], [4, 0, 1], [5, 1, 0]], [1, 1])], "cpu")
    grammar = Permutation(Symbols(), [2], 0, "cpu", screen=screen)
    filtered = grammar(torch.zeros(1, 0, dtype=torch.long), torch.zeros(1, 53))
    assert torch.isfinite(filtered[0]).nonzero().flatten().tolist() == [1, 2]


def test_token_probe_matches_autograd_including_the_floor():
    logp = torch.tensor([[-0.02, -0.5, -1.4, -1.5], [-3.0, -2.0, -0.05, -9.0]])
    check_derivative(logp, torch.tensor([-1.0, -0.8]))
    result = analyze([{"advantage": -1.0, "logp": [math.log(0.25), math.log(0.75)]}])
    first = result["floors"]["-0.5"]
    assert first["active"] == 0.5
    assert math.isclose(first["abs_d_logp"], 0.75 / 2)
    assert math.isclose(first["abs_d_selected_logit"], 0.75 * 0.25 / 2)
    assert math.isclose(result["floors"]["none"]["abs_d_logp"], 0.5)
