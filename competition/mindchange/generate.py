"""Generate state-tracking transcripts and exact targets from reversible booking edits."""

import argparse
import json
import random
from pathlib import Path

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DOMAINS = {
    "dinner": ("restaurant table", "guests", "area", ["terrace", "garden", "lounge", "atrium"]),
    "class": ("dance class", "students", "studio", ["red", "blue", "green", "gold"]),
    "tour": ("walking tour", "visitors", "route", ["river", "old town", "harbor", "market"]),
    "meeting": ("conference room", "attendees", "building", ["north", "south", "east", "west"]),
}
# Each tuple has two training variants, a development variant and a blind test variant.
WORDING = {
    "start": (
        "Book a {item} on {day} at {time} for {n} {who}, {where} {place}.",
        "For {n} {who}, I'd like a {item}. {day}, {time}, {where} {place}.",
        "Can I reserve a {item}? {where} {place} for {n} {who} at {time} on {day}.",
        "We're {n} {who} looking for a {item} this {day}. Pick {place} for the {where} and start at {time}.",
    ),
    "set": (
        "Change the {key} to {value}.",
        "Actually, make it {value} for the {key}.",
        "For the {key} I'd prefer {value} instead.",
        "Replace our current {key} with {value}, please.",
    ),
    "count": (
        "Make that {n} {who} in total.",
        "New headcount: {n}.",
        "Update the total to {n} {who}.",
        "There will be {n} of us altogether.",
    ),
    "plus": (
        "Add {k} more {who}.",
        "Another {k} just joined us.",
        "Our group grew by {k}.",
        "We've got {k} extra people coming along.",
    ),
    "minus": (
        "Remove {k} {who}.",
        "{k} of us dropped out.",
        "Reduce the group size by {k}.",
        "Looks like {k} people can't come after all.",
    ),
    "shift": (
        "Move it {k} minutes {direction}.",
        "Start {k} minutes {direction}.",
        "Shift the start {k} minutes {direction}.",
        "We need to begin {k} minutes {direction} than planned.",
    ),
    "reset": (
        "Restore the original {key}.",
        "Use the first {key} I gave you.",
        "Go back to my initial {key}.",
        "For the {key} alone, use what I said at the very beginning.",
    ),
    "undo": (
        "Undo my last change.",
        "Cancel the most recent edit.",
        "Take back the last change I made.",
        "Revert the latest edit that's still in effect.",
    ),
    "ignore": (
        "I considered {day}, but keep things as they are.",
        "No change, just checking.",
        "We discussed {day} but decided against changing anything.",
        "Someone suggested {day}. Don't change the booking though.",
    ),
}


def clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def prompt(messages, keys):
    day, time, who, where = keys
    return [
        {
            "role": "system",
            "content": (
                "Track the current booking after all user messages in order. Undo pops the latest active edit. "
                "A non-change adds no edit. Original means the first request. Return only a JSON object with keys "
                f'"{day}" (full English weekday), "{time}" (24-hour HH:MM), "{who}" (integer), '
                f'and "{where}" (lowercase).'
            ),
        },
        {"role": "user", "content": "\n".join(f"{i}. {line}" for i, line in enumerate(messages, 1))},
    ]


def generate(rng, domain, turns, split):
    item, who, where, places = DOMAINS[domain]
    first = {
        "day": rng.choice(DAYS),
        "time": clock(rng.randrange(18, 41) * 30),
        who: rng.randint(3, 14),
        where: rng.choice(places),
    }
    history = [first]
    lines, operations = [], []

    def say(op, **values):
        variant = rng.randrange(2) if split == "train" else (2 if split == "dev" else 3)
        lines.append(WORDING[op][variant].format(item=item, who=who, where=where, **values))
        operations.append(op)

    say("start", day=first["day"], time=first["time"], n=first[who], place=first[where])
    for _ in range(turns - 1):
        state = history[-1]
        changed = [key for key in first if first[key] != state[key]]
        choices = ["day", "time", where, "count", "shift", "shift", "plus", "minus"]
        if len(history) > 1:
            choices.extend(["undo", "undo", "ignore"])
        if changed:
            choices.append("reset")
        op = rng.choice(choices)
        new = state.copy()
        if op == "undo":
            history.pop()
            say(op)
            continue
        if op == "ignore":
            say(op, day=rng.choice([d for d in DAYS if d != state["day"]]))
            continue
        if op == "reset":
            key = rng.choice(changed)
            new[key] = first[key]
            say(op, key=key)
        elif op == "shift":
            h, m = map(int, state["time"].split(":"))
            start = 60 * h + m
            delta = rng.choice([d for d in (-90, -60, -30, 30, 60, 90) if 360 <= start + d <= 1380])
            new["time"] = clock(start + delta)
            say(op, k=abs(delta), direction="later" if delta > 0 else "earlier")
        elif op in ("plus", "minus"):
            sign = 1 if op == "plus" or state[who] <= 2 else -1
            k = rng.randint(2, min(4, state[who] - 1) if sign < 0 else 4)
            new[who] += k * sign
            say("plus" if sign > 0 else "minus", k=k)
        elif op == "count":
            new[who] = rng.choice([v for v in range(2, 17) if v != state[who]])
            say(op, n=new[who])
        else:
            options = {"day": DAYS, "time": [clock(i * 30) for i in range(18, 43)], where: places}
            new[op] = rng.choice([v for v in options[op] if v != state[op]])
            say("set", key=op, value=new[op])
        history.append(new)
    return {
        "messages": prompt(lines, first),
        "answer": history[-1],
        "ops": operations,
        "domain": domain,
        "turns": turns,
    }


def rows(split, size, seed):
    rng = random.Random(seed)
    seen = set()
    for i in range(size):
        while True:
            if split == "train":
                domain, turns = rng.choice(list(DOMAINS)[:3]), rng.randint(3, 8)
            else:
                domain, turns = list(DOMAINS)[(i // 4 + i % 4) % 4], (6, 10, 15, 20)[i % 4]
            row = generate(rng, domain, turns, split)
            transcript = row["messages"][1]["content"]
            if transcript not in seen:
                seen.add(transcript)
                break
        if split == "train":
            row = {"messages": [*row["messages"], {"role": "assistant", "content": json.dumps(row["answer"])}]}
        yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-size", type=int, default=6144)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for split, size, seed in (("train", args.train_size, 408), ("dev", 128, 409), ("test", 512, 410)):
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows(split, size, seed):
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
