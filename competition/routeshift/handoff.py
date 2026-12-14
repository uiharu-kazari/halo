"""Scalar routing rules. Decisions receive only travel times, deadlines and the past."""

from itertools import combinations


def risks(times, due, remaining, at, minute, candidate, *, pairs):
    """Return direct miss count and whether two otherwise reachable stops conflict."""
    arrival = minute + times[at][candidate]
    hops = times[candidate]
    missed = sum(arrival + hops[j] > due[j - 1] for j in remaining)
    if missed or not pairs:
        return missed, False
    for a, b in combinations((v for v in remaining if v != candidate), 2):
        if arrival + hops[a] + times[a][b] > due[b - 1] and arrival + hops[b] + times[b][a] > due[a - 1]:
            return 0, True
    return 0, False


def handoff(times, due, proposals=None, *, pairs=True, deadline_first=False):
    """Read through the first rejected symbol only. Return route and one-based switch step."""
    remaining = list(range(1, len(due) + 1))
    path = []
    at = minute = 0
    switch = None
    proposals = iter(proposals) if proposals is not None else None
    while remaining:

        def rank(node, minute=minute, at=at):
            bad, conflict = risks(times, due, remaining, at, minute, node, pairs=pairs)
            travel, deadline = times[at][node], due[node - 1]
            if deadline_first:
                return bad, conflict, deadline, travel, node
            return bad, conflict, travel, deadline, node

        if proposals is not None:
            chosen = next(proposals)
            if chosen not in remaining:
                raise ValueError("Proposal is not an unused letter")
            if any(rank(chosen)[:2]):
                proposals = None
                switch = len(path) + 1
        if proposals is None:
            chosen = min(remaining, key=rank)
        remaining.remove(chosen)
        path.append(chosen)
        minute += times[at][chosen]
        at = chosen
    return tuple(path), switch


def check_mask(times, due, path, *, pairs):
    """Independent CPU replay. Only a complete dead end permits an unsafe choice."""
    remaining = list(range(1, len(due) + 1))
    at = minute = 0
    for chosen in path:
        if chosen not in remaining:
            raise ValueError("Invalid permutation")
        if any(risks(times, due, remaining, at, minute, chosen, pairs=pairs)) and any(
            not any(risks(times, due, remaining, at, minute, v, pairs=pairs)) for v in remaining
        ):
            raise ValueError("Masked decoder selected a forbidden action")
        remaining.remove(chosen)
        minute += times[at][chosen]
        at = chosen
    if remaining:
        raise ValueError("Incomplete route")
