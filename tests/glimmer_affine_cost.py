"""Price Glimmer's affine projections in Quench's actual dispatch shapes.

Dry-run checks the C selectors without opening Metal. To measure, use
quench-build benchmark --consumers-paused -- PYTHON tests/glimmer_affine_cost.py --output costs.csv
"""
import argparse
import csv
import ctypes as ct
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from affine_kernels_gpu_test import Affine, Bench, BF16, F16, GUARD, Op, ROOT, from_bf16, to_bf16
from competitive_bench import isolated, thermal
from memory_probe import host_state

HOST = ROOT / "build/stage_device.dylib"
LIB = ROOT / "build/stages.metallib"
# Each KV projection is small. Cycle through distinct matrices within a submission.
# Use the same loop for Q and attention gate, which have the same shape.
SHAPES = {
    "kv": (6656, 256, 24),
    "query": (6656, 4096, 4),
    "out": (4096, 6656, 4),
    "gate_up": (6656, 19968, 1),
    "separate": (6656, 19968, 1),
    "down": (19968, 6656, 1),
    "head": (6656, 202048, 1),
}
FORMATS = [(bits, table) for table in (BF16, F16) for bits in (4, 5, 6, 8)]


def widths(role):
    if role == "separate":
        return (512,)
    return (1, 3, 5, 8, 16) + (() if role == "head" else (512,))


def rotation(i):
    """Every format goes first twice in the measured rounds, once each way."""
    n = len(FORMATS)
    order = FORMATS[i % n:] + FORMATS[:i % n]
    return order[::-1] if i >= n else order


def check():
    if not LIB.is_file():
        raise FileNotFoundError(LIB)
    api = ct.CDLL(str(HOST))
    for fn in (api.qd_affine_project, api.qd_affine_swiglu):
        fn.argtypes = [Affine, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.POINTER(Op)]
    count = 0
    for role, (k, n, _) in SHAPES.items():
        for m in widths(role):
            fused = role == "gate_up" and m == 512
            fn = api.qd_affine_swiglu if fused else api.qd_affine_project
            for bits, table in FORMATS:
                op = Op()
                if fn(Affine(bits, table, 64), k, n, m, ct.byref(op)) or op.count != (8 if fused else 5):
                    raise ValueError(f"no kernel for {role}, {bits}, {table}, {m}")
                count += 1
    print(f"{count} supported shapes, {2 * len(FORMATS)} timed rounds each", flush=True)


def weights(d, rng, k, n, bits, table):
    # Fill in place. The head alone can exceed 1 GiB.
    count = k * n * bits // 32
    code = d.alloc(count * 4)
    words = d.view(code, (count,), np.uint32)
    for start in range(0, count, 1 << 22):
        part = words[start:start + (1 << 22)]
        part[:] = rng.integers(1 << 32, size=len(part), dtype=np.uint32)
    d.seal(code)
    handles = [code]
    for value in (1 / (1 << (bits + 3)), -1 / 16):
        raw = to_bf16([value]) if table == BF16 else np.array([value], np.float16).view(np.uint16)
        h = d.alloc(2 * n * k // 64)
        d.view(h, (n * k // 64,), np.uint16).fill(raw[0])
        d.seal(h)
        handles.append(h)
    return handles


def graphs(bench, role):
    d = bench.d
    k, n, copies = SHAPES[role]
    rng = np.random.default_rng(314159)
    maximum = max(widths(role))
    x = d.upload(to_bf16(rng.standard_normal((maximum, k), dtype=np.float32)))
    outputs = {m: bench.output(n * m) for m in widths(role)}
    aux = bench.output(n * maximum) if role == "separate" else None
    plans = {}
    for bits, table in FORMATS:
        w = SimpleNamespace(format=Affine(bits, table, 64), k=k, n=n)
        count = 2 if role in ("gate_up", "separate") else copies
        mats = [weights(d, rng, k, n, bits, table) for _ in range(count)]
        for m, out in outputs.items():
            begin = d.count()
            if role == "gate_up" and m == 512:
                handles = [x, *mats[0], out, *mats[1]]
                kernel = bench.affine(bench.api.qd_affine_swiglu, w, m, handles)
            elif role == "separate":
                # Control for fusion. Use the same widths on both projections.
                for mat, dst in zip(mats, (out, aux), strict=True):
                    bench.affine(bench.api.qd_affine_project, w, m, [x, *mat, dst])
                kernel = "mg15_swiglu"
                bench.dispatch(kernel.encode(), [out, aux, out], [m * n], [m * n // 256, 1, 1], 256, {2})
            else:
                for mat in mats[:copies]:
                    kernel = bench.affine(bench.api.qd_affine_project, w, m, [x, *mat, out])
            plans[m, bits, table] = begin, d.count(), kernel, out
    d.api.stage_pin_buffers.restype = None
    d.api.stage_pin_buffers()
    return plans


def measure(bench, role):
    plans = graphs(bench, role)
    d = bench.d
    k, n, copies = SHAPES[role]
    rng = np.random.default_rng(1841)
    for i in range(-1, 2 * len(FORMATS)):
        isolated()
        for m in rng.permutation(widths(role)).tolist():
            before, start = host_state()
            samples = []
            for slot, (bits, table) in enumerate(rotation(i)):
                lo, hi, kernel, out = plans[m, bits, table]
                if i < 0:
                    d.view(out, (m * n + 64,), np.uint16).fill(GUARD)
                first = thermal()
                wall = d.run_range(lo, hi, [True] * (hi - lo))
                gpu = d.api.stage_gpu_seconds()
                last = thermal()
                if not (gpu > 0 and math.isfinite(gpu)):
                    raise ValueError("invalid GPU interval")
                if i < 0:
                    y = bench.result(out, m, n, kernel)
                    if not np.isfinite(from_bf16(y)).all() or np.any(y == GUARD) or not np.any(y):
                        raise ValueError(f"invalid output for {kernel}")
                    continue
                samples.append(dict(role=role, k=k, n=n, rows=m, bits=bits,
                                    table="bf16" if table == BF16 else "f16",
                                    kernel=kernel, copies=copies, round=i, slot=slot,
                                    gpu_us=round(gpu * 1e6 / copies, 5),
                                    wall_us=round(wall * 1e6 / copies, 5),
                                    start=first, end=last))
            after, stop = host_state()
            for sample in samples:
                yield dict(**sample, pressure_start=before, pressure_end=after, swapouts=stop - start)


def run(path):
    isolated()
    with path.open("x", newline="") as out:
        writer = None
        for role in SHAPES:
            isolated()
            bench = Bench(HOST, LIB)
            try:
                for sample in measure(bench, role):
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=sample, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(sample)
            finally:
                bench.close()
            out.flush()
            print(role, "done", thermal(), host_state(), flush=True)
    isolated()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="check selector coverage on the CPU")
    mode.add_argument("--output", type=Path, help="record isolated GPU measurements in a new CSV")
    args = parser.parse_args()
    check()
    print("Metal library", hashlib.sha256(LIB.read_bytes()).hexdigest())
    if args.output:
        run(args.output)
