"""Modal CPU fan-out for map construction and one independent archive audit."""

import hashlib
import json
import logging
import time
import zlib
from pathlib import Path

import modal
from handoff_maps import assemble, audit, fetch_archive, jobs, make_shard, save

app = modal.App("routeshift-map-audit")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/study:/workspace",
            "HALO_IN_CONTAINER": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HOME": "/tmp/hf",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DOWNLOAD_TIMEOUT": "90",
        }
    )
)
HERE = Path(__file__).resolve().parent
for module in ("handoff_maps", "generate", "routing", "audit_data", "street", "prepare", "report"):
    image = image.add_local_file(HERE / f"{module}.py", f"/study/{module}.py")


@app.function(image=image, cpu=1, memory=2048, timeout=240, max_containers=12, scaledown_window=3)
def draw(job):
    start = time.perf_counter()
    data = make_shard(*job)
    return zlib.compress(data), time.perf_counter() - start


@app.function(image=image, cpu=2, memory=4096, timeout=600, scaledown_window=3)
def check(packed):
    start = time.perf_counter()
    report = audit(zlib.decompress(packed), fetch_archive())
    return report, time.perf_counter() - start


@app.local_entrypoint()
def main(output: str):
    start = time.perf_counter()
    blocks, durations = zip(*draw.map(jobs()), strict=True)
    body, records = assemble(zlib.decompress(part) for part in blocks)
    checks, elapsed = check.remote(zlib.compress(body))
    logging.basicConfig(level=logging.INFO)
    logging.info("Verified %d prompts, SHA256 %s", len(body.splitlines()), hashlib.sha256(body).hexdigest())
    save(Path(output), body, records, checks)
    timing = {
        "platform": "Modal",
        "shard_calls": len(records),
        "shard_wall_seconds": list(durations),
        "audit_wall_seconds": elapsed,
        "client_elapsed_seconds": time.perf_counter() - start,
    }
    (Path(output) / "construction.json").write_bytes((json.dumps(timing, indent=2) + "\n").encode())
