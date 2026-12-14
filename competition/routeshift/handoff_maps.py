"""Draw frozen shards, validate each problem and check the earlier data before decoding."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from audit_data import near_keys, parse_input, sha256, stream
from generate import KINDS, build_map, fingerprint, rename
from routing import optimum
from street import make_case

try:
    from huggingface_hub import snapshot_download
except ImportError:
    # The Modal driver can assemble shards without a local Hub installation.
    snapshot_download = None

SHARDS = 16
SIZES = {"paired": 72, "street": 48}
SEEDS = {"paired": 60102026, "street": 70102026}
EARLIER = "c8efc4d71a94fee734c36305a8a97dba1950c05b"
PLAN = "c65166674e8dcd1040c8ef8bc661f751b54bacec"


def jsonl(rows):
    return b"".join((json.dumps(row, separators=(",", ":")) + "\n").encode() for row in rows)


def draw(which, shard, retry=0):
    seed = SEEDS[which] + shard + 1_000_000 * retry
    rng = random.Random(seed)
    seen = set()
    for i in range(SIZES[which]):
        n = 5 + i % 6
        index = shard * SIZES[which] + i
        group = f"new-{which}-{index:05}"
        if which == "street":
            row = make_case(rng, n, index)
            row["map"] = group
            yield row
        else:
            base, tight = build_map(rng, n, KINDS[(i // 6) % 3], group, seen)
            yield base
            yield rename(rng, base)
            yield tight


def verify_row(row):
    times, due = parse_input(row["messages"])
    if times != row["times"] or due != row["due"]:
        raise ValueError("Mismatch between problem and prompt")
    if optimum(times, due) != (row["best"], tuple(row["target"]), row.get("optima", 1)):
        raise ValueError("Optimum mismatch")
    for i, outgoing in enumerate(times):
        if outgoing[i] != 0 or min(outgoing) < 0:
            raise ValueError("Invalid edge")
        for via, rest in enumerate(times):
            if any(a > outgoing[via] + b for a, b in zip(outgoing, rest, strict=True)):
                raise ValueError("Triangle inequality failed")
    return fingerprint(times)


def make_shard(which, shard, retry=0):
    rows = list(draw(which, shard, retry))
    matrices = {}
    for row in rows:
        key = verify_row(row)
        if matrices.setdefault(row["map"], key) != key:
            raise ValueError("Relabeling changed edge weights")
    if len(matrices) != SIZES[which]:
        raise ValueError("Wrong count")
    return jsonl(rows)


def assemble(parts):
    body, records = bytearray(), []
    for (which, shard, retry), block in zip(jobs(), parts, strict=True):
        rows = [json.loads(line) for line in block.splitlines()]
        expected = ["original", "rename", "tight"] if which == "paired" else ["original"]
        if [r["variant"] for r in rows] != expected * SIZES[which]:
            raise ValueError("Unexpected shard layout")
        for i, row in enumerate(rows):
            index = shard * SIZES[which] + i // len(expected)
            if row["map"] != f"new-{which}-{index:05}" or len(row["due"]) != 5 + index % 6:
                raise ValueError("Unexpected map order")
        records.append(
            {
                "distribution": which,
                "shard": shard,
                "seed": SEEDS[which] + shard + 1_000_000 * retry,
                "rows": len(rows),
                "sha256": hashlib.sha256(block).hexdigest(),
            }
        )
        body.extend(block)
    return bytes(body), records


def jobs():
    return [(which, shard, 0) for which in SIZES for shard in range(SHARDS)]


def audit(raw, earlier):
    """Look up the small fresh index while streaming the much larger archived split."""
    new, near, hits = {}, {}, set()
    for line in raw.splitlines():
        row = json.loads(line)
        key = fingerprint(row["times"])
        name = row["map"]
        if row["variant"] != "original":
            if new.get(key) != name:
                raise ValueError("Missing original")
            continue
        if key in new:
            raise ValueError(f"Duplicate new map {name} and {new[key]}")
        for candidate in near_keys(row["times"]):
            other = near.setdefault(candidate, name)
            if name != other:
                hits.add((name, other))
        new[key] = name
    if len(new) != 1920 or len(set(new.values())) != 1920:
        raise ValueError("Incomplete map collection")
    archive = json.loads((earlier / "audit.json").read_bytes())
    # The full audit proves containment for replays, SFT subsets and other rollout-derived files.
    train = ("distinct", "rollout", "fresh", "augmented")
    evaluation = ("dev", "test", "street")
    checked, digests = Counter(), {}
    previous = set()
    for split in (*train, *evaluation):
        path = earlier / f"{split}.jsonl"
        digests[path.name] = sha256(path)
        if digests[path.name] != archive["sha256"][path.name]:
            raise ValueError("Archived file mismatch")
        for row in stream(path):
            if split in evaluation and row["variant"] != "original":
                continue
            times, _ = parse_input(row["messages"])
            key = fingerprint(times)
            if key in new:
                raise ValueError(f"Exact overlap with {split} at {new[key]}")
            if key not in previous:
                checked[split] += 1
                for candidate in near_keys(times):
                    if candidate in near:
                        hits.add((near[candidate], f"{split}-{key}"))
                previous.add(key)
    if sum(checked[k] for k in train) != archive["distinct_training_matrices"]:
        raise ValueError("Incomplete training union")
    if any(checked[k] != archive["splits"][k] for k in evaluation):
        raise ValueError("Incomplete prior evaluation")
    if hits:
        raise ValueError(f"Investigate before inference: {sorted(hits)}")
    return {
        "plan": PLAN,
        "archive": EARLIER,
        "archive_sha256": digests,
        "old_unique_matrices_in_scan_order": dict(checked),
        "training_matrices": sum(checked[k] for k in train),
        "prior_evaluation_matrices": sum(checked[k] for k in evaluation),
        "new_matrices": len(new),
        "prompts": len(raw.splitlines()),
        "cases_sha256": hashlib.sha256(raw).hexdigest(),
        "exact_matches": 0,
        "possible_one_edge_matches": 0,
    }


def fetch_archive():
    if snapshot_download is None:
        raise RuntimeError("Use the Halo image or pass --earlier with the archived data")
    files = [
        "audit.json",
        *[f"{s}.jsonl" for s in ("distinct", "rollout", "fresh", "augmented", "dev", "test", "street")],
    ]
    return Path(snapshot_download("Iona401/RouteShift", revision=EARLIER, repo_type="dataset", allow_patterns=files))


def save(directory, raw, shards, checks):
    if hashlib.sha256(raw).hexdigest() != checks["cases_sha256"]:
        raise ValueError("Cases differ from audit")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cases.jsonl").write_bytes(raw)
    for name, doc in (("shards", shards), ("audit", checks)):
        (directory / f"{name}.json").write_bytes((json.dumps(doc, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--earlier", type=Path)
    args = parser.parse_args()
    raw, shards = assemble(make_shard(*job) for job in jobs())
    save(args.output, raw, shards, audit(raw, args.earlier or fetch_archive()))


if __name__ == "__main__":
    main()
