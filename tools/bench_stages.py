"""Alternate synchronized oMLX and native dispatches at the captured stage boundaries."""

import argparse
import ctypes as ct
import json
import math
import os
import subprocess
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import mlx.core as mx
import numpy as np
from memory_probe import MemoryProbe, wait_for_idle_memory
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_stages import Device, Stage, Weights
from pin_check import digest, verify_gate_bundle
from prefill_hooks import flatten
from stage_replay import check_outputs, load_boundary, model_for_replay, unpack

CASES = [
    (0, "mlp"),
    (0, "linear_attn"),
    (3, "self_attn"),
    (0, "attn_hyper_connection"),
    (0, "mlp_hyper_connection"),
]


def compare(_device, stage, expected, policy):
    if stage.outputs.keys() | stage.scalars.keys() != expected.keys():
        raise ValueError("different output layout")
    if any(expected[k] != v for k, v in stage.scalars.items()):
        raise ValueError("different scalar state")
    result = {}
    for key, (_, shape, dtype) in stage.outputs.items():
        target = expected[key]
        if (
            tuple(target.shape) != shape
            or target.dtype
            != {"uint16": mx.bfloat16, "int32": mx.int32, "float32": mx.float32}[dtype]
        ):
            raise ValueError(f"shape or dtype mismatch: {key} {shape} {target.shape}")
        raw = np.asarray(
            target.view(mx.uint16) if dtype == "uint16" else target
        ).reshape(-1)
        actual = stage.view_output(key).reshape(-1)
        outside = unequal = 0
        peak = 0.0
        square = energy = 0.0
        for i in range(0, raw.size, 65536):
            a, b = actual[i : i + 65536], raw[i : i + 65536]
            unsigned = np.uint16 if a.itemsize == 2 else np.uint32
            unequal += int(np.count_nonzero(a.view(unsigned) != b.view(unsigned)))
            if dtype == "uint16":
                a = (a.astype(np.uint32) << 16).view(np.float32)
                b = (b.astype(np.uint32) << 16).view(np.float32)
            a, b = a.astype(np.float64), b.astype(np.float64)
            diff = np.abs(a - b)
            if not np.isfinite(diff).all():
                raise ValueError(f"nonfinite output {key}")
            bound = (
                0 if dtype == "int32" else policy["atol"] + policy["rtol"] * np.abs(b)
            )
            outside += int(np.count_nonzero(diff > bound))
            peak = max(peak, float(diff.max()))
            square += float(np.sum(diff**2))
            energy += float(np.sum(b**2))
        result[key] = {
            "values": int(raw.size),
            "different_bits": unequal,
            "outside": outside,
            "max_abs": peak,
            "relative_l2": math.sqrt(square / max(energy, 1e-30)),
        }
    return result


def routing_check(device, stage, reference_logits):
    """Validate selection independently from the routed projection and scatter."""
    probs = mx.softmax(reference_logits, axis=-1, precise=True)
    picks = mx.argpartition(probs, kth=-8, axis=-1)[0, :, -8:]
    scores = np.asarray(probs.astype(mx.float32))[0]
    expected = np.asarray(picks)
    ids = device.read(stage.routing[0], (stage.rows, 8), "uint32")
    if np.any(ids >= 256) or np.any(
        np.diff(np.sort(ids, axis=-1).astype(np.int32), axis=-1) == 0
    ):
        raise ValueError("invalid native route IDs")
    differs = np.any(np.sort(expected, axis=-1) != np.sort(ids, axis=-1), axis=-1)
    rank = np.sort(scores, axis=-1)
    chosen = np.take_along_axis(scores, ids, axis=-1)
    rest = scores.copy()
    np.put_along_axis(rest, ids, -np.inf, axis=-1)
    return {
        "different_sets": int(differs.sum()),
        "outside_exact_cutoff_tie": int(
            np.sum(differs & (rest.max(axis=-1) > chosen.min(axis=-1)))
        ),
        "min_eighth_ninth_margin": float(np.min(rank[:, -8] - rank[:, -9])),
        "tied_cutoff_rows": int(np.sum(rank[:, -8] == rank[:, -9])),
    }


def reference(model, index, name, fields):
    layer = model.model.layers[index][name]
    args = {
        k: fields[k] for k in ("mask", "position_ids", "target_verify") if k in fields
    }
    if "write" in fields or "write.0" in fields:
        args["write"] = unpack(fields, "write")
    if "cache_meta" in fields:
        cache = model.make_cache()[index]
        state = unpack(fields, "cache_state")
        if any(v is not None for v in state):
            cache.state = [mx.array(v) if v is not None else None for v in state]
        if fields["cache_meta"]:
            cache.meta_state = fields["cache_meta"]
        args["cache"] = cache
        ready = {}
        flatten(ready, {}, "state", cache.state)
        mx.eval(list(ready.values()))
    mx.synchronize()
    start = time.perf_counter()
    output = layer(fields["input"], **args)
    arrays, meta = {}, {}
    flatten(arrays, meta, "output", output)
    if "cache" in args:
        flatten(arrays, meta, "cache_state", cache.state)
        flatten(arrays, meta, "cache_meta", cache.meta_state)
    mx.eval(list(arrays.values()))
    mx.synchronize()
    return time.perf_counter() - start, arrays, meta


def timed_submission(device):
    start = time.thread_time()
    wall = device.run()
    cpu = time.thread_time() - start
    return wall, cpu, device.api.stage_gpu_seconds()


def run_cases(args, model, weights, report, case_dir):
    root = args.bundle / "chunks"
    hashes = json.loads((root / "hashes.json").read_bytes())
    policy = report["tolerances"]
    passed = True
    for offset in args.offsets:
        for index, name in CASES:
            if name not in args.stages:
                continue
            case = f"{offset}-layers.{index}.{name}"
            print("Starting", case, flush=True)
            inputs = load_boundary(root / (case + "-in.safetensors"), hashes)
            expected = load_boundary(root / (case + "-out.safetensors"), hashes)
            mx.eval([v for v in inputs.values() if isinstance(v, mx.array)])
            mx.eval(model.model.layers[index][name].parameters())
            device = Device(args.host, args.metallib)
            try:
                stage = Stage(device, weights, index, name, inputs, offset, tune=args.tune_native)
                router_logits = None
                if name == "mlp":
                    router_logits = load_boundary(
                        root / (case + ".gate-out.safetensors"), hashes
                    )["output"]
                with MemoryProbe(device.api.stage_footprint) as monitor:
                    runs = []
                    for trial in range(args.trials + 1):
                        monitor.check()
                        thermal = device.api.stage_thermal()
                        if trial % 2:
                            ns, cpu, gpu = timed_submission(stage.d)
                        ref, arrays, meta = reference(model, index, name, inputs)
                        if not trial % 2:
                            ns, cpu, gpu = timed_submission(stage.d)
                        checks = check_outputs(expected, arrays, meta)
                        if not all(c["equal"] for c in checks.values()):
                            raise ValueError(f"reference replay disagreed in {case}")
                        native = compare(device, stage, expected, policy)
                        passed &= all(c["outside"] == 0 for c in native.values())
                        route_stats = {}
                        if router_logits is not None:
                            route_stats = routing_check(device, stage, router_logits)
                            passed &= route_stats["outside_exact_cutoff_tie"] == 0
                        if trial:
                            runs.append(
                                {
                                    "native_s": ns,
                                    "native_gpu_s": gpu,
                                    "native_submitter_cpu_s": cpu,
                                    "reference_s": ref,
                                    "thermal_before": thermal,
                                    "thermal_after": device.api.stage_thermal(),
                                    "outputs": native,
                                    "routing": route_stats,
                                }
                            )
                            # Keep completed pairs even when a later trial invalidates the window.
                            # A case enters the comparative report only after MemoryProbe exits.
                            with (case_dir / "pairs.jsonl").open("a") as journal:
                                print(
                                    json.dumps(
                                        {
                                            "case": case,
                                            "trial": trial,
                                            "pair": runs[-1],
                                        },
                                        allow_nan=False,
                                    ),
                                    file=journal,
                                )
                        del arrays
                report["cases"][case] = {
                    "pairs": runs,
                    "process_metal_allocated_bytes": device.api.stage_bytes(),
                    "peak_process_footprint_bytes": monitor.peak,
                    "pressure_samples": monitor.count,
                    "normal_pressure": True,
                    "host_swapout_delta": 0,
                }
                receipt = {k: v for k, v in report.items() if k != "cases"}
                receipt["case"] = case
                receipt["measurement"] = report["cases"][case]
                with (case_dir / (case + ".json")).open("x") as f:
                    print(json.dumps(receipt, indent=2, allow_nan=False), file=f)
                print(
                    case,
                    "reference",
                    ref,
                    "native",
                    ns,
                    "outside",
                    {k: v["outside"] for k, v in native.items()},
                    flush=True,
                )
            finally:
                device.close()
            del inputs, expected
            mx.clear_cache()
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "bundle", "host", "metallib", "report"):
        parser.add_argument(k, type=Path)
    parser.add_argument(
        "--offsets",
        type=int,
        nargs="+",
        default=[0, 32768, 63488, 65531],
        choices=[0, 32768, 63488, 65531],
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=[name for _, name in CASES],
        default=[name for _, name in CASES],
    )
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--tune-native", action="store_true", default=None, help="try paired DeltaNet gates and fused routed SwiGLU")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("expected positive trial count")
    if args.report.exists():
        parser.error("output exists")
    print("Verifying checkpoint, fixture inventory and wheel", flush=True)
    identity = verify_gate_bundle(args.checkpoint, args.bundle)
    policy = identity["native_tolerances"]
    mx.set_memory_limit(28 << 30)
    mx.set_wired_limit(8 << 30)
    mx.set_cache_limit(512 << 20)
    print("Loading pinned lazy reference", flush=True)
    model = model_for_replay(args.checkpoint)
    weights = Weights(args.checkpoint)
    if len(set(args.offsets)) != len(args.offsets):
        parser.error("duplicate fixture offset")
    power = subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]
    report = {
        "power": power,
        "host_sha256": digest(args.host),
        "metallib_sha256": digest(args.metallib),
        "reference_commit": identity["reference_commit"],
        "tolerances": policy,
        "tune_native": args.tune_native,
        "cases": {},
    }
    case_dir = args.report.with_suffix(".cases")
    case_dir.mkdir(exist_ok=False)
    api = ct.CDLL(str(args.host.resolve()))
    api.stage_footprint.restype = ct.c_uint64
    wait_for_idle_memory()
    with MemoryProbe(api.stage_footprint) as monitor:
        passed = run_cases(args, model, weights, report, case_dir)
    report["run_memory"] = {
        "normal_pressure": True,
        "host_swapout_delta": 0,
        "peak_process_footprint_bytes": monitor.peak,
        "samples": monitor.count,
    }
    report["parity_passed"] = passed
    report["full_fixture_coverage"] = (
        set(args.offsets) == {0, 32768, 63488, 65531}
        and len(report["cases"]) == 20
        and args.trials >= 5
    )
    report["gate_status"] = (
        "missing qualifying paired route"
        if passed
        else "hold: native fixture parity failed"
    )
    with NamedTemporaryFile(mode="w", dir=args.report.parent, delete=False) as pending:
        print(json.dumps(report, indent=2, allow_nan=False), file=pending)
    try:
        os.link(pending.name, args.report)
    finally:
        Path(pending.name).unlink()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
