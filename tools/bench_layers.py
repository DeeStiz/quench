"""Compare dependent Qwen4 layer stages with real weights from selected layers."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx

from bench_stages import compare, routing_check
from burst_stages import cool, prepare
from memory_probe import MemoryProbe, wait_for_idle_memory
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_stages import Device, Stage, Weights
from pin_check import digest, verify_gate_bundle
from prefill_hooks import flatten
from stage_replay import check_outputs, load_boundary, model_for_replay, unpack


def connected_inputs(stage_index, previous):
    if stage_index in (1, 3):
        return previous[-1][0], None
    if stage_index == 2:
        return previous[0][1], (previous[1], previous[0][2])
    return None, None


def native_layer(device, weights, layer, stages, offset, tune):
    begin = device.count()
    built, prior = [], []
    for i, (name, inputs, _) in enumerate(stages):
        x, write = connected_inputs(i, prior)
        stage = Stage(
            device, weights, layer, name, inputs, offset,
            input_handle=x, incoming_write=write, tune=tune,
        )
        built.append(stage)
        prior.append(
            tuple(stage.outputs[f"output.{j}"][0] for j in range(3))
            if i in (0, 2) else stage.outputs["output"][0]
        )
    end = device.count()
    return built, (begin, end, device.plan(begin, end))


def reference_layer(model, layer, stages):
    blocks = []
    for name, inputs, _ in stages:
        state = unpack(inputs, "cache_state") if "cache_meta" in inputs else []
        blocks.append(prepare(model, layer, name, inputs, state))

    begin = perf_counter()
    outputs, prior = [], []
    for i, ((name, inputs, _), args) in enumerate(zip(stages, blocks)):
        x, write = connected_inputs(i, prior)
        if write is not None:
            args["write"] = write
        output = model.model.layers[layer][name](inputs["input"] if x is None else x, **args)
        prior.append(output)
        arrays, scalars = {}, {}
        flatten(arrays, scalars, "output", output)
        if "cache" in args:
            flatten(arrays, scalars, "cache_state", args["cache"].state)
            flatten(arrays, scalars, "cache_meta", args["cache"].meta_state)
        outputs.append((arrays, scalars))
    mx.eval([v for arrays, _ in outputs for v in arrays.values()])
    mx.synchronize()
    return perf_counter() - begin, outputs


def layer_data(model, layer, directory, hashes, offset):
    block = model.model.layers[layer]
    attn = "linear_attn" if block.is_linear else "self_attn"
    stages = []
    for name in ("attn_hyper_connection", attn, "mlp_hyper_connection", "mlp"):
        stem = f"{offset}-layers.{layer}.{name}"
        inputs, expected = (
            load_boundary(directory / f"{stem}-{side}.safetensors", hashes)
            for side in ("in", "out")
        )
        mx.eval(block[name].parameters(), [v for v in inputs.values() if isinstance(v, mx.array)])
        stages.append((name, inputs, expected))
    logits = load_boundary(directory / f"{offset}-layers.{layer}.mlp.gate-out.safetensors", hashes)
    return stages, logits["output"]


def measure_offset(args, model, weights, root, hashes, offset, policy):
    d = Device(args.host, args.metallib)
    try:
        layers = {}
        for layer in args.layers:
            stages, logits = layer_data(model, layer, root, hashes, offset)
            built, window = native_layer(d, weights, layer, stages, offset, args.tune_native)
            layers[layer] = (stages, logits, built, window)
        if cool(d.api, args.cooldown):
            raise RuntimeError("GPU did not reach nominal thermal state")

        parity, pairs = {}, {layer: [] for layer in layers}
        with MemoryProbe(d.api.stage_footprint) as monitor:
            for layer, (stages, logits, built, window) in layers.items():
                _, ref_outputs = reference_layer(model, layer, stages)
                d.run_range(*window)
                parity[layer] = {}
                for (name, _, expected), ref, native in zip(stages, ref_outputs, built):
                    if not all(v["equal"] for v in check_outputs(expected, *ref).values()):
                        raise ValueError(f"reference chain differs from layer {layer} fixture: {name}")
                    parity[layer][name] = compare(d, native, expected, policy)
                parity[layer]["routing"] = routing_check(d, built[-1], logits)

            for trial in range(args.pairs):
                order = list(layers)
                order = order[trial % len(order):] + order[:trial % len(order)]
                for layer in order:
                    monitor.check()
                    stages, _, _, window = layers[layer]
                    before = d.api.stage_thermal()
                    if trial % 2:
                        native = d.run_range(*window)
                        gpu = d.api.stage_gpu_seconds()
                    reference, _ = reference_layer(model, layer, stages)
                    if not trial % 2:
                        native = d.run_range(*window)
                        gpu = d.api.stage_gpu_seconds()
                    after = d.api.stage_thermal()
                    if before or after:
                        raise RuntimeError("thermal state changed during a paired trial")
                    pairs[layer].append({
                        "native_wall_s": native, "native_gpu_s": gpu, "reference_wall_s": reference,
                    })
            peak = monitor.peak
        passed = all(
            result["routing"]["outside_exact_cutoff_tie"] == 0
            and all(field["outside"] == 0 for name, fields in result.items()
                    if name != "routing" for field in fields.values())
            for result in parity.values()
        )
        return {
            "parity_passed": passed,
            "parity": parity,
            "peak_process_footprint_bytes": peak,
            "host_swapout_delta": 0,
            "layers": {
                layer: {"pairs": runs, "median": {
                    field: median(r[field] for r in runs) for field in runs[0]
                }}
                for layer, runs in pairs.items()
            },
        }
    finally:
        d.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "bundle", "host", "metallib", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fixtures", type=Path, help="a separate --activations capture with --layers")
    parser.add_argument("--layers", nargs="+", type=int, default=[0])
    parser.add_argument("--offsets", nargs="+", type=int, default=[0, 32768, 63488, 65531])
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--cooldown", type=float, default=120)
    parser.add_argument("--tune-native", action="store_true", default=None)
    args = parser.parse_args()
    if args.report.exists() or args.pairs < 5 or len(set(args.layers)) != len(args.layers):
        parser.error("choose a new report, at least five pairs, and distinct layers")
    identity = verify_gate_bundle(args.checkpoint, args.bundle)
    root = args.fixtures or args.bundle / "chunks"
    hashes = json.loads((root / "hashes.json").read_bytes())
    mx.set_memory_limit(28 << 30)
    mx.set_wired_limit(8 << 30)
    mx.set_cache_limit(512 << 20)
    model = model_for_replay(args.checkpoint)
    if any(not 0 <= i < len(model.model.layers) for i in args.layers):
        parser.error("layer out of range")
    weights = Weights(args.checkpoint)
    report = {
        "kind": "dependent_layer_diagnostic",
        "power": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0],
        "reference_commit": identity["reference_commit"],
        "fixture_hashes_sha256": digest(root / "hashes.json"),
        "host_sha256": digest(args.host),
        "metallib_sha256": digest(args.metallib),
        "tune_native": args.tune_native,
        "offsets": {},
    }
    wait_for_idle_memory()
    with args.report.open("x") as stream:
        for offset in args.offsets:
            result = measure_offset(args, model, weights, root, hashes, offset, identity["native_tolerances"])
            report["offsets"][offset] = result
            print(offset, {layer: case["median"] for layer, case in result["layers"].items()}, flush=True)
            mx.clear_cache()
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return 0 if all(v["parity_passed"] for v in report["offsets"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
