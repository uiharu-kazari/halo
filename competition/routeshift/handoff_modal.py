"""Run the fresh RouteShift decoding study on one Modal H200 with anonymous public inputs."""

import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import modal

app = modal.App("routeshift-handoff")
logger = logging.getLogger(__name__)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HOME": "/tmp/hf",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DOWNLOAD_TIMEOUT": "120",
            "OMP_NUM_THREADS": "2",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(Path(__file__).resolve().parent, "/study", ignore=lambda p: p.suffix != ".py")
)


@app.function(image=image, cpu=4, memory=12288, timeout=540, scaledown_window=3)
def tests():
    os.chdir("/workspace")
    start = time.perf_counter()
    subprocess.run([sys.executable, "-m", "pytest", "-q", "/study"], check=True)
    return time.perf_counter() - start


@app.function(image=image, gpu="H200", cpu=6, memory=32768, max_containers=1, timeout=3300, scaledown_window=3)
def generate(payload):
    start = time.perf_counter()
    path = Path("/tmp/problems.jsonl")
    path.write_bytes(zlib.decompress(payload))
    output = Path("/tmp/new-routes")
    subprocess.run([sys.executable, "/study/handoff_infer.py", str(path), str(output)], cwd="/workspace", check=True)
    files = {p.name: zlib.compress(p.read_bytes()) for p in output.glob("*.json")}
    if len(files) != 37:
        raise ValueError("Incomplete output")
    return files, time.perf_counter() - start


def inputs(data):
    """Strip reference answers, group names, map drawings, optimal costs and all other metadata."""
    raw = (data / "cases.jsonl").read_bytes()
    expected = json.loads((data / "audit.json").read_bytes())
    if expected["cases_sha256"] != "fd43855b5e3c401f4a4a8879c3ae1fb09ba0fd2868d7ac123947d095783e62cb":
        raise ValueError("Expected the original audited collection")
    if hashlib.sha256(raw).hexdigest() != expected["cases_sha256"]:
        raise ValueError("Archive audit mismatch")
    if expected["exact_matches"] or expected["possible_one_edge_matches"]:
        raise ValueError("Unresolved overlap")
    cleaned = [{"times": r["times"], "due": r["due"]} for r in map(json.loads, raw.splitlines())]
    return b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in cleaned)


@app.local_entrypoint()
def main(data: str, test_only: bool = False):
    logging.basicConfig(level=logging.INFO)
    duration = tests.remote()
    logger.info("CPU checks in %.2f seconds", duration)
    if test_only:
        return
    folder = Path(data)
    payload = inputs(folder)
    predictions = folder / "predictions"
    if predictions.exists() and any(predictions.iterdir()):
        raise FileExistsError("Choose a fresh folder for model outputs")
    start = time.perf_counter()
    files, wall = generate.remote(zlib.compress(payload))
    predictions.mkdir(parents=True, exist_ok=True)
    for name, block in files.items():
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError("Unexpected prediction filename")
        (predictions / name).write_bytes(zlib.decompress(block))
    record = {
        "platform": "Modal",
        "cpu_test_seconds": duration,
        "gpu_function_seconds": wall,
        "client_elapsed_seconds": time.perf_counter() - start,
    }
    (folder / "modal.json").write_bytes((json.dumps(record, indent=2) + "\n").encode())
    logger.info("Received %d files in %.2f seconds", len(files), record["client_elapsed_seconds"])
