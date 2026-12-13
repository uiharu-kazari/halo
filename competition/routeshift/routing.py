"""Exact routing with nonnegative travel times, zero service times and upper time windows."""

from __future__ import annotations

import json
import re
from string import ascii_uppercase

SYSTEM = (
    "Plan a minimum-time delivery tour. Start at depot 0 at minute 0. Visit every letter exactly once "
    "by its deadline (arrival <= deadline), then return to 0. Travel times are row to column, in minutes. "
    "No waiting or service time. Reply only with the letters in order separated by spaces. Omit the depot."
)


def optimum(times, deadlines):
    """Held-Karp. For each visited set and endpoint only the earliest feasible arrival can win.

    Every continuation from a later arrival also works from the earlier one and finishes strictly
    earlier. Count equal arrivals so we can require a unique best route for counterfactual tests.
    """
    n = len(deadlines)
    states = {(0, 0): (0, (), 1)}
    full = (1 << n) - 1
    for _ in range(n):
        nxt = {}
        for (mask, last), (minute, path, count) in states.items():
            unvisited = full ^ mask
            while unvisited:
                bit = unvisited & -unvisited
                unvisited ^= bit
                node = bit.bit_length()
                arrival = minute + times[last][node]
                if arrival > deadlines[node - 1]:
                    continue
                key = (mask | bit, node)
                old = nxt.get(key)
                if old is None or arrival < old[0]:
                    nxt[key] = (arrival, (*path, node), count)
                elif arrival == old[0]:
                    nxt[key] = (arrival, old[1], count + old[2])
        states = nxt
    if not states:
        return None
    finals = [(minute + times[last][0], path, count) for (_, last), (minute, path, count) in states.items()]
    best = min(row[0] for row in finals)
    return best, min(path for cost, path, _ in finals if cost == best), sum(c for cost, _, c in finals if cost == best)


def verify(times, deadlines, path):
    """Independently replay a permutation. Reject missing, repeated and spurious visits before scoring."""
    n = len(deadlines)
    if len(path) != n or any(type(i) is not int for i in path) or set(path) != set(range(1, n + 1)):
        return {"valid": False, "feasible": False, "arrivals": [], "late": [], "cost": None}
    arrivals, late = [], []
    clock = 0
    prev = 0
    for i in path:
        clock += times[prev][i]
        arrivals.append(clock)
        if clock > deadlines[i - 1]:
            late.append(i)
        prev = i
    return {"valid": True, "feasible": not late, "arrivals": arrivals, "late": late, "cost": clock + times[prev][0]}


def answer(path):
    return " ".join(ascii_uppercase[i - 1] for i in path)


def prompt(times, deadlines):
    labels = "0" + ascii_uppercase[: len(deadlines)]
    matrix = [" ".join([label, *map(str, row)]) for label, row in zip(labels, times, strict=True)]
    due = " ".join(f"{k}={v}" for k, v in zip(labels[1:], deadlines, strict=True))
    text = f"Deadlines: {due}\nTravel minutes:\n  {' '.join(labels)}\n" + "\n".join(matrix)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def read_route(text):
    """Allow common delimiters, an optional pair of depots and a JSON list. Never choose among multiple routes."""
    s = text.strip()
    if s.startswith("```") and s.endswith("```"):
        s = re.sub(r"^```(?:text|json)?\s*", "", s[:-3]).strip()
    if s.startswith("["):
        try:
            parts = json.loads(s)
        except ValueError:
            return ()
        if not isinstance(parts, list) or any(type(p) is not str or len(p) != 1 for p in parts):
            return ()
        s = " ".join(parts)
    s = re.sub(r"^(?:route|tour|answer)\s*:\s*", "", s, flags=re.I).strip().upper()
    s = re.sub(r"\s*(?:->|→|,|-)\s*", " ", s)
    s = s.strip()
    if s.startswith("0 ") and s.endswith(" 0"):
        s = s[2:-2].strip()
    if not re.fullmatch(r"[A-Z](?:\s+[A-Z])*", s):
        return ()
    return tuple(ord(c) - 64 for c in s.split())


def score(row, text):
    path = read_route(text)
    replay = verify(row["times"], row["due"], path)
    reward = row["best"] / replay["cost"] if replay["feasible"] else 0.0
    if reward > 1:
        raise ValueError("Found a route shorter than the stored optimum")
    return {
        "route": list(path),
        "valid": replay["valid"],
        "feasible": replay["feasible"],
        "strict": replay["valid"] and text.strip() == answer(path),
        "cost": replay["cost"],
        "late": replay["late"],
        "optimal": reward == 1,
        "reward": reward,
    }
