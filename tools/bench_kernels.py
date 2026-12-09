"""Time one-row decode kernels in isolation and report their memory bandwidth.

Each case encodes REPEATS dispatches of one kernel into a single submission, cycling through
LAYERS separate sets of random weights (and, for the experts, random distinct expert IDs) so
that the weights come from memory, not cache. A dispatch's time is the submission's GPU time
divided by REPEATS; the bandwidth counts the weight bytes the dispatch must read. Values are
random: only timing is meaningful. Consecutive dispatches write the same output, so a barrier
separates them; each time includes that barrier's drain and ramp, which in the decode graph
overlaps more with independent work.

Usage: python tools/bench_kernels.py [--case NAME ...] [--repeats N] [--rounds N]
"""
import argparse
from pathlib import Path
from statistics import median

import numpy as np

import reference_path  # noqa: F401  (puts tests/reference on sys.path)
from native_stages import Device

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)


def words(dev, count):
    return dev.upload(rng.integers(0, 2**32, size=count, dtype=np.uint32))


def bf16(dev, count, scale=0.02):
    values = (rng.standard_normal(count).astype(np.float32) * scale).view(np.uint32) >> 16
    return dev.upload(values.astype(np.uint16))


def affine(dev, n, k, bits, group):
    """Packed codes, scales and biases of an [n, k] affine matrix, and its bytes."""
    code = words(dev, n * k * bits // 32)
    scales, biases = bf16(dev, n * k // group), bf16(dev, n * k // group)
    return (code, scales, biases), n * k * bits // 8 + 2 * (n * k // group) * 2


def experts(dev, n, k, bits, group, count=256):
    code = words(dev, count * n * k * bits // 32)
    scales, biases = bf16(dev, count * n * k // group), bf16(dev, count * n * k // group)
    return (code, scales, biases), n * k * bits // 8 + 2 * (n * k // group) * 2


def case_moe_glu(dev, layers):
    x, out = bf16(dev, 2048, 1.0), dev.alloc(9 * 512 * 2)
    sets, per_expert = [], 0
    for _ in range(layers):
        gate, per_expert = experts(dev, 512, 2048, 4, 64)
        up, _ = experts(dev, 512, 2048, 4, 64)
        shared_gate, shared = affine(dev, 512, 2048, 8, 128)
        shared_up, _ = affine(dev, 512, 2048, 8, 128)
        ids = dev.upload(rng.choice(256, 8, replace=False).astype(np.uint32))
        sets.append([x, *gate, *up, *shared_gate, *shared_up, ids, out])
    total = 2 * (8 * per_expert + shared)
    return [("moe_one_glu", b, (), (512 // 4, 9, 1), 128) for b in sets], total


def case_moe_down(dev, layers):
    x, out = bf16(dev, 9 * 512, 1.0), dev.alloc(9 * 2048 * 2)
    sets, per_expert = [], 0
    for _ in range(layers):
        routed, per_expert = experts(dev, 2048, 512, 4, 64)
        shared_w, shared = affine(dev, 2048, 512, 8, 128)
        ids = dev.upload(rng.choice(256, 8, replace=False).astype(np.uint32))
        sets.append([x, *routed, *shared_w, ids, out])
    return [("moe_one_down", b, (), (2048 // 4, 9, 1), 128) for b in sets], 8 * per_expert + shared


def case_rows(kernel, n, k, per):
    def build(dev, layers):
        x, out = bf16(dev, k, 1.0), dev.alloc(n * 2)
        sets, size = [], 0
        for _ in range(layers):
            w, size = affine(dev, n, k, 8, 64)
            sets.append([x, *w, out])
        return [(kernel, b, (k, n, 8, 64), (n // (2 * per), 1, 1), 64) for b in sets], size
    return build


CASES = {
    "moe_one_glu": case_moe_glu,
    "moe_one_down": case_moe_down,
}
# Decode's 8-bit projections (k, n): DeltaNet qkv and z, attention q, the output projections.
for label, k, n in (("qkv", 2048, 8192), ("z", 2048, 4096), ("out", 4096, 2048), ("kv", 2048, 512)):
    for per in (1, 2, 4):
        CASES[f"rows_q8_r{per} {label} {k}x{n}"] = case_rows(f"affine_vector_rows_q8_r{per}", n, k, per)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--repeats", type=int, default=80)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--host", type=Path, default=ROOT / "build/stage_device.dylib")
    p.add_argument("--metallib", type=Path, default=ROOT / "build/stages.metallib")
    a = p.parse_args()
    for name in a.case:
        dev = Device(a.host, a.metallib)
        try:
            ops, size = CASES[name](dev, a.layers)
            for i in range(a.repeats):
                kernel, buffers, params, groups, width = ops[i % len(ops)]
                dev.op(kernel, buffers, params, groups, width)
            dev.run()  # warm pipelines and residency
            times = [dev.run() / a.repeats for _ in range(a.rounds)]
            t = median(times)
            print(f"{name:28s} {t * 1e6:7.2f} us  {size / 1e6:6.2f} MB  {size / t / 1e9:6.1f} GB/s")
        finally:
            dev.close()


if __name__ == "__main__":
    main()
