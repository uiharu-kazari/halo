#!/usr/bin/env bash
# Reproduce the additional diagnostics from the repository root, outside the official measurement.
# Pass an optional path to a separate base checkout for the final SDPA control.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
row=qwen3-4b-offline-grpo-1gpu
base=b9da225f323f6deb8153d9db6b7fc401abca8b73
revision=cdbee75f17c01a7cc42f958dc650907174af0554
root="$(mktemp -d "${TMPDIR:-/tmp}/unpad-check.XXXXXXXX")"
echo "Diagnostic results in $root"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" HALO_DATA_ROOT="$root" REF_ROOT="$root/reference"
export TRITON_CACHE_DIR="$root/triton" TORCHINDUCTOR_CACHE_DIR="$root/inductor"
export CUDA_CACHE_PATH="$root/cuda" TORCH_EXTENSIONS_DIR="$root/extensions"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
python scripts/benchmarks/reference/compare.py data "$row"
export REF_SEQ=6144 REF_BATCH=8 REF_STEPS=100 REF_DATA="$REF_ROOT/data/$row/s6144/canonical.jsonl"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HALO_GRPO_UNPAD=1

probe() {
    local stage="$1"
    local out="$root/$stage"
    mkdir -p "$out"
    export REF_OUTPUT_DIR="$out/output" REF_OUT="$out/recording.json" HF_DATASETS_CACHE="$out/datasets-cache"
    python - "$row" "$out" <<'PY'
import os
import string
import sys
from pathlib import Path

row, out = sys.argv[1:]
template = Path("scripts/benchmarks/reference/configs", row + ".yaml").read_text()
Path(out, "config.yaml").write_text(string.Template(template).substitute(os.environ))
PY
    python "$here/timing_probe.py" "$stage" "$out/trace.json" scripts/training/grpo/offline.py "$out/config.yaml" \
        --model_revision="$revision"
}

probe cold
probe compact
probe compact_again
if [[ $# -eq 1 ]]; then
    (
        cd "$1"
        [[ "$(git rev-parse HEAD)" == "$base" ]] || { echo "Expected the base checkout at $base" >&2; exit 1; }
        export PYTHONPATH="$PWD"
        probe original
    )
fi
unset HALO_GRPO_UNPAD
python "$here/layout.py" "$REF_DATA" "$here/../6144x1/base-1/recording.json" \
    "$here/../6144x8/base-1/recording.json" "$root/layout.json"
python "$here/compare_gradients.py" "$REF_DATA" "$root/gradient.json"
