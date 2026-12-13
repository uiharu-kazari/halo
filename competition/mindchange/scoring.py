"""Parse a single proposed state, then score its fields and joint accuracy."""

import contextlib
import json


def unique_keys(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate field")
    return dict(pairs)


def score(text, answer):
    prediction = {}
    strict = False
    try:
        prediction = json.loads(text, object_pairs_hook=unique_keys)
        strict = isinstance(prediction, dict)
    except ValueError:
        with contextlib.suppress(ValueError):
            prediction = json.loads(text[text.index("{") : text.rindex("}") + 1], object_pairs_hook=unique_keys)
    if not isinstance(prediction, dict):
        prediction = {}
    fields = [type(prediction.get(k)) is type(v) and prediction.get(k) == v for k, v in answer.items()]
    exact = all(fields) and prediction.keys() == answer.keys()
    return {"exact": exact, "strict": exact and strict, "json": strict, "fields": fields}


def summary(results):
    def accuracy(items):
        return sum(r["exact"] for r in items) / len(items)

    return {
        "n": len(results),
        "jga": accuracy(results),
        "strict": sum(r["strict"] for r in results) / len(results),
        "json": sum(r["json"] for r in results) / len(results),
        "slots": [sum(r["fields"][i] for r in results) / len(results) for i in range(4)],
        **{
            key: {v: accuracy([r for r in results if r[key] == v]) for v in sorted({r[key] for r in results})}
            for key in ("turns", "domain")
        },
    }
