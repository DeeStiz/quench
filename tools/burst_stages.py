"""Time consecutive oMLX and native dispatches of one stage, without idle gaps.

The gate alternates single dispatches, so each is timed after the GPU has
idled. This diagnostic runs each engine in blocks of consecutive dispatches.
It does not change the gate status.
"""

import argparse
import ctypes as ct
import json
import os
import subprocess
import time
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

import mlx.core as mx
from bench_stages import CASES, compare, routing_check
from memory_probe import MemoryProbe, limit_bytes, wait_for_idle_memory
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_stages import Device, Stage, Weights
from pin_check import digest, verify_gate_bundle
from prefill_hooks import flatten
from stage_replay import check_outputs, load_boundary, model_for_replay, unpack


def prepare(model, index, name, fields, state):
    """Build one call's arguments. Cache objects share the input arrays."""
    args = {
        k: fields[k] for k in ("mask", "position_ids", "target_verify") if k in fields
    }
    if "write" in fields or "write.0" in fields:
        args["write"] = unpack(fields, "write")
    if "cache_meta" in fields:
        cache = model.make_cache()[index]
        if any(v is not None for v in state):
            cache.state = list(state)
        if fields["cache_meta"]:
            cache.meta_state = fields["cache_meta"]
        args["cache"] = cache
    return args


def reference_block(layer, fields, calls):
    samples, last, end = [], None, None
    mx.synchronize()
    for args in calls:
        start = time.perf_counter()
        output = layer(fields["input"], **args)
        arrays, meta = {}, {}
        flatten(arrays, meta, "output", output)
        if "cache" in args:
            flatten(arrays, meta, "cache_state", args["cache"].state)
            flatten(arrays, meta, "cache_meta", args["cache"].meta_state)
        mx.eval(list(arrays.values()))
        mx.synchronize()
        stop = time.perf_counter()
        samples.append(
            {"wall_s": stop - start, "gap_s": None if end is None else start - end}
        )
        end, last = stop, (arrays, meta)
    return samples, last


def native_block(device, count, window):
    samples, end = [], None
    for _ in range(count):
        start = time.perf_counter()
        wall = device.run_range(*window)
        stop = time.perf_counter()
        samples.append(
            {
                "wall_s": wall,
                "gpu_s": device.api.stage_gpu_seconds(),
                "gap_s": None if end is None else start - end,
            }
        )
        end = stop
    return samples


def profile_dispatches(device, window, repeats=5):
    """Isolated GPU timings for diagnosis after the stage-level samples."""
    start, end, _ = window
    samples = [[] for _ in range(start, end)]
    for _ in range(repeats):
        for i, times in zip(range(start, end), samples):
            device.run_range(i, i + 1)
            times.append(device.api.stage_gpu_seconds())
    return [
        {"kernel": device.graph[i][0], "samples_gpu_s": times, "median_gpu_s": median(times)}
        for i, times in zip(range(start, end), samples)
    ]


def cool(api, limit):
    deadline = time.monotonic() + limit
    while api.stage_thermal() and time.monotonic() < deadline:
        time.sleep(5)
    return api.stage_thermal()


def summarize(blocks, skip):
    out = {}
    for engine in dict.fromkeys(b["engine"] for b in blocks):
        fields = ("wall_s",) if engine == "reference" else ("wall_s", "gpu_s")
        chosen = [b for b in blocks if b["engine"] == engine]
        nominal = [b for b in chosen if not (b["thermal_before"] or b["thermal_after"])]
        kept = [s for b in nominal for s in b["samples"][skip:]]
        out[engine] = {
            "nominal_blocks": len(nominal),
            "blocks": len(chosen),
            "kept_samples": len(kept),
            "max_gap_s": max((s["gap_s"] for s in kept), default=None),
        }
        for field in fields:
            out[engine]["median_" + field] = (
                median(s[field] for s in kept) if kept else None
            )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "bundle", "host", "metallib", "report"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--offsets", type=int, nargs="+", default=[0, 32768, 63488, 65531])
    parser.add_argument(
        "--stages", nargs="+", default=[n for _, n in CASES], choices=[n for _, n in CASES]
    )
    parser.add_argument("--burst", type=int, default=12)
    parser.add_argument("--skip", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--cooldown", type=float, default=120)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--tune-native", action="store_true", default=None, help="evaluate the experimental kernels")
    variants.add_argument("--compare-tuning", action="store_true", help="alternate both native variants and oMLX")
    variants.add_argument("--pair-qkv-z", action="store_true",
                          help="compare separate and shared-input DeltaNet QKV/Z projections")
    args = parser.parse_args()
    if args.report.exists() or not 0 <= args.skip < args.burst:
        parser.error("output exists or skip is not below burst")
    identity = verify_gate_bundle(args.checkpoint, args.bundle)
    policy = identity["native_tolerances"]
    mx.set_memory_limit(limit_bytes())
    mx.set_wired_limit(8 << 30)
    mx.set_cache_limit(512 << 20)
    model = model_for_replay(args.checkpoint)
    weights = Weights(args.checkpoint)
    root = args.bundle / "chunks"
    hashes = json.loads((root / "hashes.json").read_bytes())
    report = {
        "kind": "back_to_back_diagnostic",
        "power": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0],
        "host_sha256": digest(args.host),
        "metallib_sha256": digest(args.metallib),
        "reference_commit": identity["reference_commit"],
        "burst": args.burst,
        "skip": args.skip,
        "rounds": args.rounds,
        "tune_native": args.tune_native,
        "compare_tuning": args.compare_tuning,
        "pair_qkv_z": args.pair_qkv_z,
        "burst_cases": {},
    }
    matched = True
    api = ct.CDLL(str(args.host.resolve()))
    api.stage_footprint.restype = ct.c_uint64
    wait_for_idle_memory()
    for offset in args.offsets:
        for index, name in CASES:
            if name not in args.stages:
                continue
            case = f"{offset}-layers.{index}.{name}"
            inputs = load_boundary(root / (case + "-in.safetensors"), hashes)
            expected = load_boundary(root / (case + "-out.safetensors"), hashes)
            layer = model.model.layers[index][name]
            state = unpack(inputs, "cache_state") if "cache_meta" in inputs else []
            mx.eval([v for v in inputs.values() if isinstance(v, mx.array)])
            mx.eval([v for v in state if v is not None])
            mx.eval(layer.parameters())
            device = Device(args.host, args.metallib)
            try:
                stages = {}
                use_tuned = False if args.compare_tuning else args.tune_native
                native_options = {"tune": use_tuned}
                if args.pair_qkv_z:
                    native_options["pair_qkv_z"] = False
                candidates = [("native", native_options)]
                if args.compare_tuning and name in ("linear_attn", "mlp"):
                    candidates.append(("tuned", {"tune": True}))
                    if name == "linear_attn" and inputs["input"].shape[1] >= 256:
                        candidates.append(("wide_delta", {"tune": False, "wide_delta": True}))
                if args.pair_qkv_z and name == "linear_attn" and inputs["input"].shape[1] >= 64:
                    candidates = [("native", {"pair_qkv_z": False})]
                    candidates.append(("paired_qkv_z", {"pair_qkv_z": True}))
                for variant, options in candidates:
                    begin = device.count()
                    stage = Stage(
                        device, weights, index, name, inputs, offset, **options,
                    )
                    end = device.count()
                    stages[variant] = (stage, (begin, end, device.plan(begin, end)))
                start_thermal = cool(device.api, args.cooldown)
                with MemoryProbe(device.api.stage_footprint) as monitor:
                    for _, window in stages.values():
                        device.run_range(*window)
                    reference_block(layer, inputs, [prepare(model, index, name, inputs, state)])
                    blocks = []
                    for r in range(args.rounds):
                        calls = [
                            prepare(model, index, name, inputs, state)
                            for _ in range(args.burst)
                        ]
                        for engine in (*stages, "reference")[:: 1 if r % 2 == 0 else -1]:
                            monitor.check()
                            before = device.api.stage_thermal()
                            if engine in stages:
                                samples = native_block(device, args.burst, stages[engine][1])
                            else:
                                samples, last = reference_block(layer, inputs, calls)
                            blocks.append(
                                {
                                    "round": r,
                                    "engine": engine,
                                    "thermal_before": before,
                                    "thermal_after": device.api.stage_thermal(),
                                    "samples": samples,
                                }
                            )
                        del calls
                    # Untimed checks of each engine's last call of the last round.
                    checks = check_outputs(expected, *last)
                    checks_by_variant = {}
                    ok = all(c["equal"] for c in checks.values())
                    logits = (
                        load_boundary(root / (case + ".gate-out.safetensors"), hashes)
                        if name == "mlp" else None
                    )
                    for variant, (stage, window) in stages.items():
                        native = compare(device, stage, expected, policy)
                        passed = all(c["outside"] == 0 for c in native.values())
                        details = {"outputs": native}
                        if logits is not None:
                            routing = routing_check(device, stage, logits["output"])
                            counts = device.read(stage.expert_counts, (256,), "uint32")
                            details["routing"] = routing
                            details["expert_counts"] = counts.tolist()
                            tile = stage.expert_tile
                            details["expert_tile"] = tile
                            details["padded_expert_rows"] = int((((counts + tile - 1) // tile) * tile).sum())
                            passed &= routing["outside_exact_cutoff_tie"] == 0
                        details["passed"] = passed
                        if args.compare_tuning or args.pair_qkv_z:
                            details["dispatch_profile"] = profile_dispatches(device, window)
                        checks_by_variant[variant] = details
                        ok &= passed
                    del last
                matched &= ok
                summary = summarize(blocks, args.skip)
                report["burst_cases"][case] = {
                    "outputs_matched": ok,
                    "thermal_at_start": start_thermal,
                    "peak_process_footprint_bytes": monitor.peak,
                    **monitor.report(),
                    "summary": summary,
                    "native_checks": checks_by_variant,
                    "blocks": blocks,
                }
                print(case, json.dumps(summary), flush=True)
            finally:
                device.close()
            del inputs, expected, state
            mx.clear_cache()
    report["outputs_matched"] = matched
    with NamedTemporaryFile(mode="w", dir=args.report.parent, delete=False) as pending:
        print(json.dumps(report, indent=2, allow_nan=False), file=pending)
    try:
        os.link(pending.name, args.report)
    finally:
        Path(pending.name).unlink()
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
