"""Replay the same captured MoE rows at each chunk width and expert tile size."""

import argparse
import json
import subprocess
import time
from pathlib import Path
from statistics import median

import mlx.core as mx
from bench_stages import compare, routing_check
from burst_stages import cool
from memory_probe import MemoryProbe, limit_bytes, wait_for_idle_memory
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_stages import Device, Stage, Weights
from pin_check import digest, verify_gate_bundle
from stage_replay import check_outputs, load_boundary, model_for_replay


def measure(args, device, layer, weights, tensors, policy):
    total_rows = tensors[0].shape[1]
    samples, checks, windows, chunks = {}, {}, {}, {}
    for width in args.widths:
        if total_rows % width:
            raise ValueError(f"{total_rows} captured rows do not split evenly at {width}")
        pieces = []
        for start in range(0, total_rows, width):
            pieces.append(tuple(t[:, start:start + width] for t in tensors))
        mx.eval([t for piece in pieces for t in piece])
        chunks[width] = pieces
        layouts = [(32, False), (16, True)]
        if args.grid_control:
            layouts.append((32, True))
        for tile, compact in layouts:
            name = f"metal-{width}-tile{tile}" + ("-compact" if tile == 32 and compact else "")
            windows[name], checks[name] = [], []
            for part, (x, target, router) in enumerate(pieces):
                begin, before_bytes = device.count(), sum(device.sizes.values())
                stage = Stage(device, weights, args.layer, "mlp", {"input": x},
                              args.offset + part * width, expert_tile=tile, compact_expert_grid=compact)
                end = device.count()
                window = begin, end, device.plan(begin, end)
                windows[name].append(window)
                device.run_range(*window)
                outputs = compare(device, stage, {"output": target}, policy)
                routes = routing_check(device, stage, router)
                counts = device.read(stage.expert_counts, (256,), "uint32")
                checks[name].append({
                    "passed": (outputs["output"]["outside"] == 0
                               and routes["outside_exact_cutoff_tie"] == 0),
                    "output": outputs["output"], "routing": routes,
                    "assigned_rows": int(counts.sum()),
                    "padded_rows": int((((counts + tile - 1) // tile) * tile).sum()),
                    "dispatched_run_bound": stage.expert_run_bound,
                    "metal_buffer_bytes": sum(device.sizes.values()) - before_bytes,
                })
            samples[name] = []
        name = f"omlx-{width}"
        checks[name] = []
        for x, target, _ in pieces:
            outputs = check_outputs({"output": target}, {"output": layer(x)}, {})
            checks[name].append({"passed": outputs["output"]["equal"], **outputs})
        samples[name] = []

    wait_for_idle_memory()
    with MemoryProbe(device.api.stage_footprint) as monitor:
        for r in range(args.rounds):
            order = list(samples)
            if r % 2:
                order.reverse()
            for name in order:
                monitor.check()
                before = cool(device.api, args.cooldown)
                wall, gpu = [], []
                for i in range(args.burst + 1):
                    elapsed_gpu = 0.0
                    start = time.perf_counter()
                    if name in windows:
                        for window in windows[name]:
                            device.run_range(*window)
                            elapsed_gpu += device.api.stage_gpu_seconds()
                    else:
                        for x, _, _ in chunks[int(name.split("-")[1])]:
                            mx.eval(layer(x))
                            mx.synchronize()
                    elapsed = time.perf_counter() - start
                    if i:  # Drop the first call after switching arms.
                        wall.append(elapsed)
                        if name in windows:
                            gpu.append(elapsed_gpu)
                samples[name].append({
                    "round": r, "thermal_before": before, "thermal_after": device.api.stage_thermal(),
                    "wall_s": wall, "gpu_s": gpu,
                })
    window = monitor.report()
    paired_rounds = [r for r in range(args.rounds) if window["memory_window_valid"] and all(
        arm[r]["thermal_before"] == arm[r]["thermal_after"] == 0 for arm in samples.values()
    )]
    summary = {}
    for name, blocks in samples.items():
        times = [median(blocks[r]["wall_s"]) for r in paired_rounds]
        summary[name] = {"paired_wall_s": times, "median_wall_s": median(times) if times else None}
    return {
        "rows": total_rows, "checks": checks, "samples": samples, "summary": summary,
        "passed": all(c["passed"] for arm in checks.values() for c in arm),
        "nominal_paired_rounds": paired_rounds,
        "combined_replay_peak_process_bytes": monitor.peak, **window,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "bundle", "host", "metallib", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--widths", type=int, nargs="+", choices=(2043, 2048, 4096), default=[2048])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--burst", type=int, default=5)
    parser.add_argument("--cooldown", type=int, default=120)
    parser.add_argument("--grid-control", action="store_true",
                        help="also time 32-row padding with the compact 64-row run count bound")
    args = parser.parse_args()
    if args.report.exists() or args.rounds < 5 or args.burst < 1 or len(set(args.widths)) != len(args.widths):
        parser.error("provide a new report, unique widths, at least five rounds and a positive burst")
    identity = verify_gate_bundle(args.checkpoint, args.bundle)
    root = args.fixtures or args.bundle / "chunks"
    hashes = json.loads((root / "hashes.json").read_bytes())
    case = f"{args.offset}-layers.{args.layer}.mlp"
    tensors = [
        load_boundary(root / (case + suffix + ".safetensors"), hashes)[key]
        for suffix, key in (("-in", "input"), ("-out", "output"), (".gate-out", "output"))
    ]
    mx.set_memory_limit(limit_bytes())
    mx.set_wired_limit(8 << 30)
    mx.set_cache_limit(512 << 20)
    model = model_for_replay(args.checkpoint)
    layer = model.model.layers[args.layer].mlp
    mx.eval(layer.parameters())
    device = Device(args.host, args.metallib)
    try:
        result = measure(args, device, layer, Weights(args.checkpoint), tensors, identity["native_tolerances"])
    finally:
        device.close()
    result.update({
        "kind": "expert_chunk_replay", "case": case,
        "reference_commit": identity["reference_commit"], "fixture_hashes_sha256": digest(root / "hashes.json"),
        "metallib_sha256": digest(args.metallib), "host_sha256": digest(args.host),
        "power": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0],
    })
    with args.report.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["summary"]), flush=True)
    return 0 if result["passed"] and len(result["nominal_paired_rounds"]) >= 5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
