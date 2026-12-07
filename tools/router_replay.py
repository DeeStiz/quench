"""Replay oQ4 router projections against captured BF16 scores on CPU and Metal 4."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from capture_inputs import PINS
from pin_check import PIN, digest
from safetensors import safe_open

# One BF16 relative spacing plus an absolute allowance for near-zero sums.
ATOL = 2**-10
RTOL = 2**-7


def floats(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def bf16(values):
    bits = values.astype(np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def tensor(path, key, dtype, shape):
    # The safetensors MLX adapter passes BF16 through NumPy, which lacks
    # that dtype in this environment. Read the validated, exact byte slice.
    expected = {mx.bfloat16: ("BF16", "<u2"), mx.uint32: ("U32", "<u4")}[dtype]
    with safe_open(path, framework="numpy") as file:
        entry = file.get_slice(key)
        if entry.get_dtype() != expected[0] or tuple(entry.get_shape()) != shape:
            raise ValueError(f"unexpected dtype or shape for {key}")
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if length > 100_000_000:
            raise ValueError("oversized safetensors header")
        header = json.loads(stream.read(length))
        begin, end = header[key]["data_offsets"]
        size = int(np.prod(shape)) * np.dtype(expected[1]).itemsize
        if end - begin != size:
            raise ValueError(f"invalid byte span for {key}")
        stream.seek(8 + length + begin)
        return np.frombuffer(stream.read(size), dtype=expected[1]).reshape(shape)


def compare(candidate, reference):
    diff = np.abs(candidate - reference)
    passed = np.isfinite(diff) & (diff <= ATOL + RTOL * np.abs(reference))
    return {
        "outside_tolerance": int(np.count_nonzero(~passed)),
        "max_abs": float(diff.max()),
        "exact_fraction": float(np.mean(diff == 0)),
    }


def route_check(scores, recorded):
    # Match Qwen's precise softmax with a BF16 result before top-eight selection.
    probs = mx.softmax(mx.array(scores).astype(mx.bfloat16), axis=-1, precise=True)
    top = mx.argpartition(probs, kth=-8, axis=-1)[..., -8:]
    chosen = np.array(top)
    actual = np.sort(chosen, axis=-1)
    expected = np.sort(recorded, axis=-1)
    mismatch = np.any(actual != expected, axis=-1)
    probabilities = np.array(probs.astype(mx.float32))
    # A tied cutoff never excuses dropping a clearly higher-ranked expert.
    selected = np.take_along_axis(probabilities, expected, axis=-1)
    excluded = probabilities.copy()
    np.put_along_axis(excluded, expected, -np.inf, axis=-1)
    gap = excluded.max(axis=-1) - selected.min(axis=-1)
    ranks = np.partition(probabilities, -9, axis=-1)
    margin = ranks[..., -8:].min(axis=-1) - ranks[..., -9]
    return {
        "different_sets": int(mismatch.sum()),
        "min_eighth_ninth_probability_margin": float(margin.min()),
        "tied_cutoff_rows": int(np.count_nonzero(margin == 0)),
        "non_tie_mismatches": int(np.count_nonzero(mismatch & (gap > 0))),
    }


def run_case(ref_input, ref_output, routes, weight, executable, library, tmp):
    rows = ref_input.shape[-2]
    x = ref_input.reshape(rows, 2048)
    truth = floats(ref_output.reshape(rows, 256))
    cpu = floats(bf16(floats(x) @ floats(weight).T))
    x.tofile(tmp / "input")
    weight.tofile(tmp / "weight")
    cpu_stats = compare(cpu, truth)
    a, b = mx.array(x).view(mx.bfloat16), mx.array(weight).view(mx.bfloat16)
    mx.eval(a, b)

    def mlx_dispatch():
        start = time.perf_counter()
        projected = a @ b.T
        mx.eval(projected)
        mx.synchronize()
        return projected, time.perf_counter() - start

    args = [executable, library, tmp / "input", tmp / "weight", tmp / "out"]
    mlx_s, metal_s, gpu_s = [], [], []
    with subprocess.Popen(
        args, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:

        def native_dispatch():
            proc.stdin.write("\n")
            proc.stdin.flush()
            times = list(map(float, proc.stdout.readline().split()))
            if len(times) != 2 or not all(np.isfinite(times)) or min(times) <= 0:
                raise ValueError(f"invalid native dispatch times: {times}")
            return times

        try:
            for trial in range(6):
                if trial % 2:
                    gpu, wall = native_dispatch()
                    projected, mlx_wall = mlx_dispatch()
                else:
                    projected, mlx_wall = mlx_dispatch()
                    gpu, wall = native_dispatch()
                if trial:
                    mlx_s.append(mlx_wall)
                    metal_s.append(wall)
                    gpu_s.append(gpu)
            if proc.wait(timeout=20):
                raise RuntimeError("native projection failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    reference_stats = compare(np.array(projected.astype(mx.float32)), truth)
    native = floats(np.fromfile(tmp / "out", dtype=np.uint16).reshape(rows, 256))
    metal_stats = compare(native, truth)
    native_cpu_stats = compare(native, cpu)
    stats = {
        "rows": rows,
        "cpu": cpu_stats,
        "mlx": reference_stats,
        "metal": metal_stats,
        "metal_vs_cpu": native_cpu_stats,
        "mlx_dispatch_sync_s": mlx_s,
        "metal_gpu_s": gpu_s,
        "metal_dispatch_sync_s": metal_s,
    }
    passed = all(
        item["outside_tolerance"] == 0
        for item in (cpu_stats, reference_stats, metal_stats, native_cpu_stats)
    )
    if routes is not None:
        for name, values in (("reference_routes", truth), ("metal_routes", native)):
            check = route_check(values, routes.reshape(rows, 8))
            stats[name] = check
            passed = passed and check["non_tie_mismatches"] == 0
    stats["passed"] = bool(passed)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "inputs", "fixtures", "executable", "library", "report"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--chunks",
        type=Path,
        help="optional server capture containing layer-zero router boundaries",
    )
    args = parser.parse_args()
    inputs = json.loads(args.inputs.read_bytes())
    reference = json.loads((args.fixtures / "reference.json").read_bytes())
    if (
        reference["reference_commit"] != PIN
        or digest(args.inputs) != reference["inputs_sha256"]
    ):
        parser.error("reference identity mismatch")
    if inputs["metadata_sha256"] != PINS or inputs["reference_target"]["commit"] != PIN:
        parser.error("input manifest differs from the pinned checkpoint")
    if not set(reference["cases"]) <= set(inputs["fixtures"]):
        parser.error("unknown short reference case")
    index_path = args.checkpoint / "model.safetensors.index.json"
    if digest(index_path) != inputs["metadata_sha256"][index_path.name]:
        parser.error("checkpoint index mismatch")
    index = json.loads(index_path.read_bytes())["weight_map"]
    result = {
        "scope": "router projection only",
        "reference_commit": PIN,
        "atol": ATOL,
        "rtol": RTOL,
        "library_sha256": digest(args.library),
        "reference_sha256": digest(args.fixtures / "reference.json"),
        "runs": {},
    }
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        weights = {}
        verified = set()
        for i in range(40):
            key = f"language_model.model.layers.{i}.mlp.gate.weight"
            shard = index[key]
            if shard not in verified:
                if digest(args.checkpoint / shard) != inputs["shards"][shard]["sha256"]:
                    raise ValueError(f"checkpoint shard mismatch: {shard}")
                verified.add(shard)
            weights[i] = tensor(args.checkpoint / shard, key, mx.bfloat16, (256, 2048))
        for case, item in reference["cases"].items():
            path = args.fixtures / f"{case}.safetensors"
            if digest(path) != item["fixture_sha256"]:
                raise ValueError(f"fixture digest mismatch: {case}")
            rows = item["tokens"]
            if rows != len(inputs["fixtures"][case]["token_ids"]):
                raise ValueError(f"token length mismatch: {case}")
            for i, weight in weights.items():
                prefix = f"layers.{i}.mlp."
                x = tensor(path, prefix + "gate.input", mx.bfloat16, (1, rows, 2048))
                y = tensor(path, prefix + "gate.output", mx.bfloat16, (1, rows, 256))
                routes = tensor(
                    path, prefix + "switch_mlp.routes", mx.uint32, (1, rows, 8)
                )
                result["runs"][f"{case}/{i}"] = run_case(
                    x, y, routes, weight, args.executable, args.library, tmp
                )
        if args.chunks:
            hashes = json.loads((args.chunks / "hashes.json").read_bytes())
            log = args.chunks / "chunks.jsonl"
            if digest(log) != hashes[log.name]:
                raise ValueError("chunk log digest mismatch")
            chunks = list(map(json.loads, log.read_text().splitlines()))
            offsets = {0, 32768, 63488, 65531}
            seen, history = set(), 0
            for chunk in chunks:
                if chunk["start"] != history or chunk["rows"] <= 0:
                    raise ValueError("discontinuous chunk history")
                history += chunk["rows"]
                if chunk["start"] not in offsets:
                    continue
                seen.add(chunk["start"])
                name = f"{chunk['start']}-layers.0.mlp.gate"
                path = args.chunks / (name + "-in.safetensors")
                rows = chunk["rows"]
                out = args.chunks / (name + "-out.safetensors")
                if digest(path) != hashes[path.name] or digest(out) != hashes[out.name]:
                    raise ValueError(f"chunk fixture digest mismatch: {name}")
                x = tensor(path, "input", mx.bfloat16, (1, rows, 2048))
                y = tensor(out, "output", mx.bfloat16, (1, rows, 256))
                run = run_case(
                    x, y, None, weights[0], args.executable, args.library, tmp
                )
                run.update({"input_sha256": digest(path), "output_sha256": digest(out)})
                result["runs"][f"64k/{chunk['start']}"] = run
            if seen != offsets or history != 65536:
                raise ValueError("missing required 64K router coverage")
    if not result["runs"]:
        raise ValueError("no router fixtures")
    result["passed"] = all(r["passed"] for r in result["runs"].values())
    with args.report.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
