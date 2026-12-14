"""Launch the separate timed run. Only one H200 is allocated for the whole job."""

import json
import logging
import subprocess
import sys
import time
import zlib
from pathlib import Path

import modal
from handoff_modal import image as inference_image
from handoff_modal import inputs

image = inference_image.add_local_python_source("handoff_modal")
app = modal.App("routeshift-selective-inference")


@app.function(image=image, cpu=2, memory=4096, timeout=180, scaledown_window=3)
def route_checks():
    subprocess.run([sys.executable, "-m", "pytest", "-q", "/study/test_handoff_workload.py"], check=True)


@app.function(image=image, gpu="H200", cpu=6, memory=32768, max_containers=1, timeout=1800, scaledown_window=3)
def timed(payload):
    start = time.perf_counter()
    path = Path("/tmp/timing-input.jsonl")
    path.write_bytes(zlib.decompress(payload))
    out = Path("/tmp/time-answers")
    subprocess.run([sys.executable, "/study/handoff_time.py", str(path), str(out)], cwd="/workspace", check=True)
    files = {p.name: zlib.compress(p.read_bytes()) for p in out.glob("*.json")}
    if len(files) != 43:
        raise ValueError("Expected 42 timing repeats and one index")
    return files, time.perf_counter() - start


@app.local_entrypoint()
def main(data: str):
    logging.basicConfig(level=logging.INFO)
    folder = Path(data)
    output = folder / "timing"
    packed = zlib.compress(inputs(folder))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh directory for timing")
    route_checks.remote()
    start = time.perf_counter()
    replies, elapsed = timed.remote(packed)
    output.mkdir(parents=True, exist_ok=True)
    for name, body in replies.items():
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError("Invalid filename")
        (output / name).write_bytes(zlib.decompress(body))
    meta = {
        "platform": "Modal",
        "gpu_function_seconds": elapsed,
        "client_elapsed_seconds": time.perf_counter() - start,
    }
    (folder / "modal-timing.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())
    logging.info("Received all timed plans in %.3f GPU function seconds", elapsed)
