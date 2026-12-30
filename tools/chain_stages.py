"""Time one decoder layer's four stages as a chain, per engine.

The gate and the back-to-back diagnostic synchronize after every stage. A
normal prefill does not. This diagnostic times each engine two ways on the
same captured boundaries:

- chain: all four stages in one native command buffer, or one oMLX evaluation;
- split: one native submission, or one oMLX evaluation, per stage.

A third native arm, probe, is the chain with the dispatch barriers removed
inside the hyper-connection and DeltaNet stages. Those stages index buffers by
fixed geometry only, so the race cannot address memory out of bounds, but
their outputs are wrong. The probe bounds what dependency-aware barriers could
save. It is timed only; parity is checked on a barriered chain afterwards.

Each stage keeps its own captured input, so the chain has the same dispatches
and barriers as a layer but does not pass outputs between stages. It does not
change the gate status.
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
from bench_stages import compare, routing_check
from burst_stages import cool, prepare
from memory_probe import MemoryProbe, limit_bytes, wait_for_idle_memory
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_stages import Device, Stage, Weights
from pin_check import digest, verify_gate_bundle
from prefill_hooks import flatten
from stage_replay import check_outputs, load_boundary, model_for_replay, unpack

# A DeltaNet layer and a sparse-attention layer. Only layer 3's attention
# stage was captured, so the attention chain borrows layer 0's other stages;
# their shapes are the same in every layer.
CHAINS = {
    "delta": [
        (0, "attn_hyper_connection"),
        (0, "linear_attn"),
        (0, "mlp_hyper_connection"),
        (0, "mlp"),
    ],
    "attention": [
        (0, "attn_hyper_connection"),
        (3, "self_attn"),
        (0, "mlp_hyper_connection"),
        (0, "mlp"),
    ],
}
# Qwen4 has 30 Gated DeltaNet layers and 10 sparse-attention layers.
LAYERS = {"delta": 30, "attention": 10}
# Stages whose kernels never index memory by computed values.
UNBARRIERED = {"attn_hyper_connection", "mlp_hyper_connection", "linear_attn"}
ARMS = ("native_chain", "native_split", "native_probe", "reference_chain", "reference_split")


def native_arm(device, ranges, total, mode, mask, count):
    samples, end = [], None
    for _ in range(count):
        start = time.perf_counter()
        if mode == "split":
            wall = gpu = 0.0
            for begin, stop in ranges:
                wall += device.run_range(begin, stop)
                gpu += device.api.stage_gpu_seconds()
        else:
            wall = device.run_range(0, total, mask if mode == "probe" else None)
            gpu = device.api.stage_gpu_seconds()
        stop = time.perf_counter()
        samples.append(
            {
                "wall_s": wall,
                "gpu_s": gpu,
                "gap_s": None if end is None else start - end,
            }
        )
        end = stop
    return samples


def reference_arm(stages, calls, mode):
    """calls holds one argument dict per stage for each timed sample."""
    samples, last, end = [], None, None
    mx.synchronize()
    for per_stage in calls:
        start = time.perf_counter()
        wall, results = 0.0, []
        pending = []
        for s, args in zip(stages, per_stage):
            begin = time.perf_counter()
            output = s["layer"](s["inputs"]["input"], **args)
            arrays, meta = {}, {}
            flatten(arrays, meta, "output", output)
            if "cache" in args:
                flatten(arrays, meta, "cache_state", args["cache"].state)
                flatten(arrays, meta, "cache_meta", args["cache"].meta_state)
            results.append((arrays, meta))
            if mode == "split":
                mx.eval(list(arrays.values()))
                mx.synchronize()
                wall += time.perf_counter() - begin
            else:
                pending.extend(arrays.values())
        if mode == "chain":
            mx.eval(pending)
            mx.synchronize()
        stop = time.perf_counter()
        samples.append(
            {
                "wall_s": stop - start if mode == "chain" else wall,
                "gap_s": None if end is None else start - end,
            }
        )
        end, last = stop, results
    return samples, last


def summarize(blocks, skip):
    out = {}
    for arm in ARMS:
        chosen = [b for b in blocks if b["arm"] == arm]
        nominal = [b for b in chosen if not (b["thermal_before"] or b["thermal_after"])]
        kept = [s for b in nominal for s in b["samples"][skip:]]
        out[arm] = {"nominal_blocks": len(nominal), "blocks": len(chosen), "kept_samples": len(kept)}
        for field in ("wall_s", "gpu_s"):
            if kept and field in kept[0]:
                out[arm]["median_" + field] = median(s[field] for s in kept)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "bundle", "host", "metallib", "report"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--offsets", type=int, nargs="+", default=[0, 32768, 63488, 65531])
    parser.add_argument("--chains", nargs="+", default=list(CHAINS), choices=list(CHAINS))
    parser.add_argument("--burst", type=int, default=12)
    parser.add_argument("--skip", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--cooldown", type=float, default=120)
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
        "kind": "chained_layer_diagnostic",
        "power": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0],
        "host_sha256": digest(args.host),
        "metallib_sha256": digest(args.metallib),
        "reference_commit": identity["reference_commit"],
        "burst": args.burst,
        "skip": args.skip,
        "rounds": args.rounds,
        "chains": {k: CHAINS[k] for k in args.chains},
        "chain_cases": {},
    }
    matched = True
    wait_for_idle_memory()
    for offset in args.offsets:
        for chain in args.chains:
            case = f"{offset}-{chain}"
            stages = []
            for index, name in CHAINS[chain]:
                stem = f"{offset}-layers.{index}.{name}"
                inputs = load_boundary(root / (stem + "-in.safetensors"), hashes)
                expected = load_boundary(root / (stem + "-out.safetensors"), hashes)
                layer = model.model.layers[index][name]
                state = unpack(inputs, "cache_state") if "cache_meta" in inputs else []
                mx.eval([v for v in inputs.values() if isinstance(v, mx.array)])
                mx.eval([v for v in state if v is not None])
                mx.eval(layer.parameters())
                stages.append(
                    {"stem": stem, "index": index, "name": name, "inputs": inputs,
                     "expected": expected, "layer": layer, "state": state}
                )
            device = Device(args.host, args.metallib)
            try:
                ranges, mask = [], []
                for s in stages:
                    begin = device.count()
                    s["stage"] = Stage(device, weights, s["index"], s["name"], s["inputs"], offset)
                    end = device.count()
                    ranges.append((begin, end))
                    # Keep the barrier into each stage and every barrier
                    # inside stages that index memory by computed values.
                    mask += [True] + [s["name"] not in UNBARRIERED] * (end - begin - 1)
                total = device.count()

                def calls():
                    return [
                        [prepare(model, s["index"], s["name"], s["inputs"], s["state"]) for s in stages]
                        for _ in range(args.burst)
                    ]

                start_thermal = cool(device.api, args.cooldown)
                with MemoryProbe(device.api.stage_footprint) as monitor:
                    device.run_range(0, total)
                    reference_arm(stages, calls()[:1], "chain")
                    blocks = []
                    for r in range(args.rounds):
                        for arm in ARMS[:: 1 if r % 2 == 0 else -1]:
                            prepared = calls() if arm.startswith("reference") else None
                            monitor.check()
                            before = device.api.stage_thermal()
                            engine, mode = arm.split("_")
                            if engine == "native":
                                samples = native_arm(device, ranges, total, mode, mask, args.burst)
                            else:
                                samples, last = reference_arm(stages, prepared, mode)
                            blocks.append(
                                {
                                    "round": r,
                                    "arm": arm,
                                    "thermal_before": before,
                                    "thermal_after": device.api.stage_thermal(),
                                    "samples": samples,
                                }
                            )
                            del prepared
                    # Untimed parity: a barriered native chain and the last
                    # oMLX evaluation, stage by stage.
                    device.run_range(0, total)
                    ok, parity = True, {}
                    for s, (arrays, meta) in zip(stages, last):
                        checks = check_outputs(s["expected"], arrays, meta)
                        native = compare(device, s["stage"], s["expected"], policy)
                        good = all(c["equal"] for c in checks.values()) and all(
                            c["outside"] == 0 for c in native.values()
                        )
                        if s["name"] == "mlp":
                            logits = load_boundary(root / (s["stem"] + ".gate-out.safetensors"), hashes)
                            good &= not routing_check(device, s["stage"], logits["output"])[
                                "outside_exact_cutoff_tie"
                            ]
                        parity[s["stem"]] = good
                        ok &= good
                    del last
                matched &= ok
                summary = summarize(blocks, args.skip)
                report["chain_cases"][case] = {
                    "outputs_matched": ok,
                    "stage_parity": parity,
                    "ops": total,
                    "ops_per_stage": [e - b for b, e in ranges],
                    "barriers_dropped_in_probe": mask.count(False),
                    "thermal_at_start": start_thermal,
                    "peak_process_footprint_bytes": monitor.peak,
                    **monitor.report(),
                    "summary": summary,
                    "blocks": blocks,
                }
                print(case, json.dumps(summary), flush=True)
            finally:
                device.close()
            del stages
            mx.clear_cache()
    # Per-chunk estimate: 30 DeltaNet layers and 10 attention layers, each
    # repeating its captured layer. Weights and inputs stay cached here as
    # they would not across 40 real layers.
    estimate = {}
    for offset in args.offsets:
        cases = [report["chain_cases"].get(f"{offset}-{c}") for c in CHAINS]
        if None in cases:
            continue
        estimate[str(offset)] = {
            arm: sum(
                LAYERS[c] * case["summary"][arm].get("median_wall_s", float("nan"))
                for c, case in zip(CHAINS, cases)
            )
            for arm in ARMS
        }
    report["chunk_wall_estimate_s"] = estimate
    report["outputs_matched"] = matched
    with NamedTemporaryFile(mode="w", dir=args.report.parent, delete=False) as pending:
        print(json.dumps(report, indent=2, allow_nan=True), file=pending)
    try:
        os.link(pending.name, args.report)
    finally:
        Path(pending.name).unlink()
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
