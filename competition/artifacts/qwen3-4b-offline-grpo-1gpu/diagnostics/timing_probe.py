"""Read-only timing probe for Python GC and JIT compiler activity in a separate training replay."""

import gc
import json
import os
import sys
import time
from pathlib import Path

from scripts.benchmarks.reference import recording

stage, output = sys.argv[1], Path(sys.argv[2])
trace = {
    "stage": stage,
    "pid": os.getpid(),
    "gc_thresholds": gc.get_threshold(),
    "gc": [],
    "captured_kernels": [],
    "step_ends": [],
    "compiler_calls": [],
    "subprocesses": [],
    "monitored": [],
}
pid = os.getpid()
mono = time.perf_counter
zero = time.time() - mono()
generation2 = None
active = False
marker = sys.monitoring.PROFILER_ID
events = sys.monitoring.events
begin = recording.RecordingCallback.on_train_begin.__code__
step = recording.RecordingCallback.on_step_end.__code__


def gc_event(phase, info):
    global generation2
    if not active or info["generation"] != 2 or os.getpid() != pid:
        return
    if phase == "start":
        generation2 = mono()
    elif generation2 is not None:
        end = mono()
        trace["gc"].append(
            {
                "step": len(trace["step_ends"]) + 1,
                "start": generation2,
                "end": end,
                "collected": info.get("collected", 0),
                "ms": (end - generation2) * 1000,
            }
        )
        generation2 = None


def audit(event, args):
    if not active or os.getpid() != pid:
        return
    if event == "subprocess.Popen":
        trace["subprocesses"].append((len(trace["step_ends"]) + 1, mono(), str(args[0]).rsplit("/", 1)[-1]))
    elif (
        event == "open"
        and isinstance(args[0], str)
        and args[0].endswith((".cubin", ".ptx", ".ttgir", ".ttir", ".fatbin"))
    ):
        trace["captured_kernels"].append(
            (len(trace["step_ends"]) + 1, mono(), args[0].rsplit("/", 1)[-1], str(args[1]))
        )


def compile_call(code, offset):
    if active and os.getpid() == pid:
        trace["compiler_calls"].append((len(trace["step_ends"]) + 1, mono(), code.co_qualname))


def watch_compilers():
    for module, name in (
        ("triton.compiler.compiler", "compile"),
        ("triton.runtime.jit", "JITFunction._do_compile"),
        ("triton.runtime.jit", "JITFunction._compile"),
        ("torch._inductor.compile_fx", "compile_fx"),
        ("torch._dynamo.convert_frame", "_compile"),
        ("torch.utils.cpp_extension", "load"),
        ("torch.utils.cpp_extension", "_jit_compile"),
    ):
        obj = sys.modules.get(module)
        if obj is None:
            continue
        for part in name.split("."):
            obj = getattr(obj, part, None)
        code = getattr(obj, "__code__", None)
        if code is not None:
            sys.monitoring.set_local_events(marker, code, events.PY_START)
            trace["monitored"].append(module + "." + name)


def mark(code, offset, value):
    global active
    if os.getpid() != pid:
        return
    if code is begin:
        watch_compilers()
        trace["start"] = mono()
        active = True
    elif active:
        trace["step_ends"].append(mono())
        if len(trace["step_ends"]) == 100:
            active = False


gc.callbacks.append(gc_event)
sys.addaudithook(audit)
sys.monitoring.use_tool_id(marker, "halo_opt_b_probe")
sys.monitoring.register_callback(marker, events.PY_RETURN, mark)
sys.monitoring.register_callback(marker, events.PY_START, compile_call)
sys.monitoring.set_local_events(marker, begin, events.PY_RETURN)
sys.monitoring.set_local_events(marker, step, events.PY_RETURN)
sys.argv = [recording.__file__, *sys.argv[3:]]
try:
    recording.main()
finally:
    active = False
    if os.getpid() == pid:
        trace["cache_writes"] = []
        ends = trace["step_ends"]
        for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR"):
            for file in Path(os.environ[key]).rglob("*"):
                if not file.is_file():
                    continue
                changed = file.stat().st_mtime - zero
                if changed < trace.get("start", float("inf")) or not ends or changed > ends[-1]:
                    continue
                ix = next((i + 1 for i, t in enumerate(ends) if t >= changed), None)
                trace["cache_writes"].append([ix, changed, key, file.name])
        source = Path(os.environ["REF_OUT"])
        if source.is_file():
            record = json.loads(source.read_text())
            trace["step_ms"] = [1000 * v for v in record["step_times_s"]]
            for sample in trace["gc"]:
                i = sample["step"]
                sample["step_ms"] = trace["step_ms"][i - 1]
        output.write_text(json.dumps(trace, indent=1) + "\n")
