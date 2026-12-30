"""Measure a fresh process from the first backbone read to a completed GPU touch."""

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import time
from contextlib import ExitStack
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

import mlx.core as mx
import numpy as np

from memory_probe import MemoryProbe, host_state, limit_bytes
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_stages import Device, SOURCES

WIDTH = 32


def groups_for(size):
    return max(1, min(1024, (size + 511) // 512))


def native_touch(device, handle, size):
    groups = groups_for(size)
    result = device.alloc(groups * 4)
    device.op("weight_touch", [handle, result], [size, groups * WIDTH], (groups, 1, 1))
    return result


def reference_touch():
    kernel = mx.fast.metal_kernel(
        name="quench_weight_touch",
        input_names=["bytes", "params"],
        output_names=["partial"],
        header=(SOURCES / "weight_touch.h").read_text(),
        source="""
          uint sum = simd_sum(weight_sum(bytes, params[0], thread_position_in_grid.x, params[1]));
          if (thread_index_in_simdgroup == 0)
            partial[threadgroup_position_in_grid.x] = sum;
        """,
    )

    def touch(tensor, size):
        byte_view = tensor.reshape(-1).view(mx.uint8)
        if byte_view.size != size:
            raise ValueError("reference tensor has a different byte count")
        groups = groups_for(size)
        return kernel(
            inputs=[byte_view, mx.array([size, groups * WIDTH], dtype=mx.uint32)],
            output_shapes=[(groups,)],
            output_dtypes=[mx.uint32],
            grid=(groups * WIDTH, 1, 1),
            threadgroup=(WIDTH, 1, 1),
        )[0]

    return touch


def mapped_spans(tensors):
    """Group adjacent backbone payloads in file order, keeping other tensors out."""
    page = os.sysconf("SC_PAGESIZE")
    span = []
    start = end = 0
    for name, extent in tensors:
        off, size = extent["offset"], extent["bytes"]
        if span and (off != end or off + size - (start // page * page) > 1 << 30):
            yield start, end, span
            span = []
        if not span:
            start = off
        end = off + size
        span.append((name, off, size))
    if span:
        yield start, end, span


def read_native(device, checkpoint, extents, mode="pread"):
    if mode == "forward":
        # Use the live token path's bindings, including aligned private copies
        # for tensor types that require them. Time all materialization here.
        handles = device.bind_extents(checkpoint, dict(extents))
        results = {name: native_touch(device, handles[name], extent["bytes"]) for name, extent in extents}
        device.run()
        return results
    if mode not in ("pread", "mmap"):
        raise ValueError("unknown native loader " + mode)
    results = {}
    for shard, tensors in groupby(extents, key=lambda entry: entry[1]["shard"]):
        fd = os.open(checkpoint / shard, os.O_RDONLY | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"{shard}: expected a regular file")
            if mode == "mmap":
                for start, end, span in mapped_spans(tensors):
                    backing = device.map_file(fd, start, end - start)
                    for name, offset, size in span:
                        handle = device.mapped_slice(backing, offset - start, size)
                        results[name] = native_touch(device, handle, size)
            else:
                for name, extent in tensors:
                    size = extent["bytes"]
                    handle = device.load_file(fd, extent["offset"], size)
                    results[name] = native_touch(device, handle, size)
        finally:
            os.close(fd)
    device.run()
    return results


def read_reference(touch, checkpoint, extents):
    results, resident = {}, []
    for shard, tensors in groupby(extents, key=lambda entry: entry[1]["shard"]):
        weights = mx.load(str(checkpoint / shard), format="safetensors")
        for name, extent in tensors:
            tensor = weights[name]
            resident.append(tensor)
            results[name] = touch(tensor, extent["bytes"])
    mx.eval(resident, list(results.values()))
    mx.synchronize()
    return results, resident


def warm_files(checkpoint, extents):
    before = host_state()
    if before[0] != 1:
        raise RuntimeError("cannot prepare the warm file cache under memory pressure")
    for shard, tensors in groupby(extents, key=lambda entry: entry[1]["shard"]):
        with (checkpoint / shard).open("rb", buffering=0) as stream:
            for _, extent in tensors:
                stream.seek(extent["offset"])
                remaining = extent["bytes"]
                while remaining:
                    data = stream.read(min(remaining, 8 << 20))
                    if not data:
                        raise OSError(f"{shard}: truncated shard while warming the cache")
                    remaining -= len(data)
    if host_state() != before:
        raise RuntimeError("pressure or swap changed while warming the file cache")


def compare_loaders(args, extents):
    trials = []
    for trial in range(args.pairs):
        order = ("native", "reference") if trial % 2 == 0 else ("reference", "native")
        pair = {}
        for arm in order:
            warm_files(args.checkpoint, extents)
            output = subprocess.check_output([
                sys.executable, __file__, arm, args.checkpoint,
                args.inspector, args.host, args.metallib,
                "--native-loader", args.native_loader,
            ], text=True)
            pair[arm] = json.loads(output)
        native, reference = pair["native"], pair["reference"]
        for key in ("manifest_sha256", "gpu_touch_sha256", "bytes", "tensors"):
            if native[key] != reference[key]:
                raise ValueError(f"loader arms disagree on {key}")
        if any(v["thermal_before"] or v["thermal_after"] for v in pair.values()):
            raise RuntimeError("thermal state changed during a loader pair")
        pair["order"] = order
        pair["native_reference_ratio"] = native["gpu_ready_s"] / reference["gpu_ready_s"]
        trials.append(pair)
        print(f"pair {trial + 1}: {pair['native_reference_ratio']:.3f}", file=sys.stderr, flush=True)
    return {
        "reference": "MLX raw safetensors loader",
        "native_loader": args.native_loader,
        "file_cache_preparation": "read all resident backbone extents before each fresh process",
        "pairs": trials,
        "loader_threshold_met": all(p["native_reference_ratio"] <= .8 for p in trials),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("native", "reference", "pair"))
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--native-loader", choices=("pread", "mmap", "forward"), default="pread",
                        help="read into shared buffers or map read-only shard ranges")
    for name in ("checkpoint", "inspector", "host", "metallib"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    manifest = subprocess.check_output(
        [args.inspector, "backbone-manifest", args.checkpoint]
    )
    extents = sorted(json.loads(manifest).items(), key=lambda v: (v[1]["shard"], v[1]["offset"]))
    if not extents or any(e["bytes"] >= 2**32 for _, e in extents):
        parser.error("the loader needs nonempty backbone tensors smaller than 4 GiB")

    if args.arm == "pair":
        if args.pairs < 5:
            parser.error("paired loading requires at least five trials")
        print(json.dumps(compare_loaders(args, extents), sort_keys=True))
        return

    mx.set_memory_limit(limit_bytes())
    mx.set_wired_limit(8 << 30)
    mx.set_cache_limit(512 << 20)
    with ExitStack() as cleanup:
        if args.arm == "native" and args.native_loader == "forward":
            from native_forward import ForwardDevice
            device = ForwardDevice(args.host, args.metallib)
        else:
            device = Device(args.host, args.metallib)
        cleanup.callback(device.close)
        if args.arm == "native":
            # Warm pipeline creation with a synthetic input. No model bytes load here.
            begin = device.count()
            native_touch(device, device.dummy, 4)
            device.run()
            device.api.stage_truncate_ops(begin)
            del device.graph[begin:]
        else:
            touch = reference_touch()
            mx.eval(touch(mx.zeros((4,), mx.uint8), 4))
            mx.synchronize()

        thermal_before = device.api.stage_thermal()
        with MemoryProbe(device.api.stage_footprint) as memory:
            start = time.perf_counter()
            if args.arm == "native":
                results = read_native(device, args.checkpoint, extents, args.native_loader)
            else:
                results, resident_weights = read_reference(touch, args.checkpoint, extents)
            elapsed = time.perf_counter() - start
        thermal_after = device.api.stage_thermal()

        checksums = hashlib.sha256()
        for name, extent in extents:
            value = results[name]
            if args.arm == "native":
                value = device.view(value, (groups_for(extent["bytes"]),), "uint32")
            checksums.update(np.asarray(value, dtype="<u4").tobytes())
        print(json.dumps({
            "arm": args.arm,
            "load_method": args.native_loader if args.arm == "native" else "MLX raw safetensors",
            "mlx_version": version("mlx"),
            "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            "gpu_touch_sha256": checksums.hexdigest(),
            "bytes": sum(e["bytes"] for _, e in extents),
            "tensors": len(extents) if args.arm == "native" else len(resident_weights),
            "gpu_ready_s": elapsed,
            "peak_process_footprint_bytes": memory.peak,
            **memory.report(),
            "thermal_before": thermal_before,
            "thermal_after": thermal_after,
            **({"file_backed_bytes": device.file_bytes, "aligned_copy_bytes": device.copied_bytes}
               if args.arm == "native" and args.native_loader == "forward" else {}),
        }, sort_keys=True))


if __name__ == "__main__":
    main()
