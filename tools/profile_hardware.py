"""Sample a warm native stage repeatedly on an otherwise idle inference host."""

import argparse
import json
import re
import subprocess
import threading
import time
from pathlib import Path

import mlx.core as mx
from bench_stages import CASES
from memory_probe import MemoryProbe, limit_bytes, wait_for_idle_memory
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_stages import Stage, Weights
from pin_check import verify_gate_bundle
from profile_sparse import ProfileDevice
from stage_replay import load_boundary


def sample_gpu(start, stop, samples):
    # IORegistry reports system-wide AGX activity. Sampling runs separately from
    # the timed gate because starting ioreg and holding Python's GIL cost time.
    while not stop.is_set():
        output = subprocess.check_output(
            ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-l", "-w", "0"],
            text=True,
        )
        match = re.search(r'"Device Utilization %"=(\d+)', output)
        if match:
            samples.append([time.monotonic() - start, int(match[1])])
        stop.wait(0.2)


def window(device, seconds):
    stop = threading.Event()
    samples = []
    start = time.monotonic()
    sampler = threading.Thread(target=sample_gpu, args=(start, stop, samples))
    sampler.start()
    cpu = time.process_time()
    submitter = time.thread_time()
    calls = 0
    gpu = 0.0
    try:
        if device is None:
            time.sleep(seconds)
        else:
            while time.monotonic() - start < seconds:
                device.run()
                gpu += device.api.stage_gpu_seconds()
                calls += 1
    finally:
        elapsed = time.monotonic() - start
        cpu = time.process_time() - cpu
        submitter = time.thread_time() - submitter
        stop.set()
        sampler.join()
    if not samples:
        raise RuntimeError("No AGX utilization samples")
    return {
        "seconds": elapsed,
        "calls": calls,
        "gpu_seconds": gpu,
        "process_cpu_seconds": cpu,
        "submitter_cpu_seconds": submitter,
        "system_gpu_percent_by_second": samples,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "bundle", "host", "metallib", "report"):
        p.add_argument(key, type=Path)
    p.add_argument("--offset", type=int, default=32768)
    p.add_argument("--seconds", type=float, default=3)
    args = p.parse_args()
    if args.seconds < 1:
        p.error("--seconds must allow at least one second per stage")
    verify_gate_bundle(args.checkpoint, args.bundle)
    mx.set_memory_limit(limit_bytes())
    mx.set_wired_limit(8 << 30)
    mx.set_cache_limit(512 << 20)
    chunks = args.bundle / "chunks"
    hashes = json.loads((chunks / "hashes.json").read_bytes())
    weights = Weights(args.checkpoint)
    wait_for_idle_memory()
    report = {"offset": args.offset, "idle": window(None, args.seconds), "stages": {}}
    for index, name in CASES:
        print("Profiling", name, flush=True)
        fields = load_boundary(
            chunks / f"{args.offset}-layers.{index}.{name}-in.safetensors", hashes
        )
        d = ProfileDevice(args.host, args.metallib)
        try:
            Stage(d, weights, index, name, fields, args.offset)
            with MemoryProbe(d.api.stage_footprint):
                d.run()
                print("Sustained graph", name, flush=True)
                result = window(d, args.seconds)
                # Per-dispatch timing has separate command submissions. It can
                # rank costly operations, independently of the whole-stage gate.
                print("Individual dispatches", name, flush=True)
                isolated = [{"kernel": kernel, "gpu_seconds": []} for kernel in d.names]
                # Replay the graph in order. Routing atomics and in-place
                # activations must see a fresh producer on every pass.
                for _ in range(5):
                    for ordinal, measurement in enumerate(isolated):
                        if d.api.stage_run_range(ordinal, ordinal + 1) <= 0:
                            raise RuntimeError(measurement["kernel"])
                        measurement["gpu_seconds"].append(d.api.stage_gpu_seconds())
                result["per_dispatch"] = isolated
                result["graph_buffer_bytes"] = sum(d.sizes.values())
                report["stages"][name] = result
                with (args.report.parent / "hardware-stages.jsonl").open(
                    "a"
                ) as journal:
                    print(
                        json.dumps({"stage": name, "measurements": result}),
                        file=journal,
                    )
        finally:
            d.close()
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
