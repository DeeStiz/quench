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


def case_rows(kernel, n, k, per, bits=8):
    def build(dev, layers):
        x, out = bf16(dev, k, 1.0), dev.alloc(n * 2)
        sets, size = [], 0
        for _ in range(layers):
            w, size = affine(dev, n, k, bits, 64)
            sets.append([x, *w, out])
        return [(kernel, b, (k, n, bits, 64), (n // (2 * per), 1, 1), 64) for b in sets], size
    return build


def case_three(n, k, bits):
    """affine_vector_three, the depth-2 verification's projection: three rows, one simdgroup an output."""
    def build(dev, layers):
        x, out = bf16(dev, 3 * k, 1.0), dev.alloc(3 * n * 2)
        sets, size = [], 0
        for _ in range(layers):
            w, size = affine(dev, n, k, bits, 64)
            sets.append([x, *w, out])
        return [("affine_vector_three", b, (k, n, bits, 64), (n, 1, 1), 32) for b in sets], size
    return build


def case_three_rows(n, k, bits, per):
    """affine_vector_three_q{bits}_r{per}: the same three rows, per output rows a simdgroup sharing the activation loads."""
    def build(dev, layers):
        x, out = bf16(dev, 3 * k, 1.0), dev.alloc(3 * n * 2)
        sets, size = [], 0
        for _ in range(layers):
            w, size = affine(dev, n, k, bits, 64)
            sets.append([x, *w, out])
        return [(f"affine_vector_three_q{bits}_r{per}", b, (k, n, bits, 64), (n // (2 * per), 1, 1), 64) for b in sets], size
    return build


def case_n(kernel, n, k, bits, rows, per=0):
    """Verification projections of 4 to 8 rows: the old kernels (per=0, one simdgroup an output) or the shared-load ones."""
    def build(dev, layers):
        x, out = bf16(dev, rows * k, 1.0), dev.alloc(rows * n * 2)
        sets, size = [], 0
        for _ in range(layers):
            w, size = affine(dev, n, k, bits, 64)
            sets.append([x, *w, out])
        grid, width = ((n, 1, 1), 32) if not per else ((n // (2 * per), 1, 1), 64)
        return [(kernel, b, (k, n, bits, 64), grid, width) for b in sets], size
    return build


def case_hc(kind, rows, fused):
    """Hyper-connection down (8,192 -> 256, with its activation) or up (256 -> 8,192, with the stream mix) for rows rows:
    the per-row kernels (grid y = rows) or the _r{rows} kernels that read each code byte once."""
    def build(dev, layers):
        k, n = (8192, 256) if kind == "down" else (256, 8192)
        x, out = bf16(dev, rows * k, 1.0), dev.alloc(rows * 8192 * 2)
        normed = bf16(dev, rows * 8192, 1.0)
        sets, size = [], 0
        for _ in range(layers):
            w, size = affine(dev, n, k, 8, 64)
            sets.append([x, *w, out] if kind == "down" else [x, *w, normed, out])
        base = "hc_window_down8_low" if kind == "down" else "hc_window_up8_mix"
        name = f"{base}_r{rows}" if fused else base
        cols, width = (n // 4, 512) if kind == "down" else (2048, 128)
        return [(name, b, (k, n, 64), (cols, 1 if fused else rows, 1), width) for b in sets], size
    return build


def case_moe_rows(kind, rows, same):
    """moe_one_glu or moe_one_down for rows rows (grid z = rows), each row choosing the same 8 experts or different ones."""
    def build(dev, layers):
        k_in, n_out = (2048, 512) if kind == "glu" else (512, 2048)
        x = bf16(dev, rows * (2048 if kind == "glu" else 9 * 512), 1.0)
        out = dev.alloc(rows * 9 * max(512, 2048) * 2)
        sets, per_expert = [], 0
        for _ in range(layers):
            if kind == "glu":
                gate, per_expert = experts(dev, 512, 2048, 4, 64)
                up, _ = experts(dev, 512, 2048, 4, 64)
                sg, shared = affine(dev, 512, 2048, 8, 128)
                su, _ = affine(dev, 512, 2048, 8, 128)
                weights = [*gate, *up, *sg, *su]
            else:
                routed, per_expert = experts(dev, 2048, 512, 4, 64)
                sw, shared = affine(dev, 2048, 512, 8, 128)
                weights = [*routed, *sw]
            chosen = rng.choice(256, 8 * rows, replace=False).astype(np.uint32)
            if same:
                chosen = np.tile(chosen[:8], rows)
            ids = dev.upload(chosen)
            sets.append([x, *weights, ids, out])
        unique = 8 if same else 8 * rows
        total = (2 if kind == "glu" else 1) * (unique * per_expert + shared)
        grid = (512 // 4, 9, rows) if kind == "glu" else (2048 // 4, 9, rows)
        return [(f"moe_one_{kind}", b, (), grid, 128) for b in sets], total
    return build


def case_sparse(kernel, total, splits=8):  # attention_partial: 8 splits
    """One decode row's sparse attention step at TOTAL keys (one attention layer per set)."""
    def build(dev, layers):
        start, width = total - 1, (total // 4 + 31) // 32 * 32
        sets, size = [], 0
        for _ in range(layers):
            if kernel == "index_scores_reduced_32x128":
                q, bank, out = bf16(dev, 32 * 128, 1.0), bf16(dev, width * 128, 1.0), dev.alloc(width * 4)
                sets.append((kernel, [q, bank, out], (32, width, 1), ((width + 127) // 128, 1, 1), 128))
                size = width * 128 * 2
            elif kernel == "select_blocks":
                scores = dev.upload(np.abs(rng.standard_normal(width)).astype(np.float32))
                sets.append((kernel, [scores, dev.alloc(512 * 4)], (start, width), (1, 1, 1), 256))
                size = width * 4
            elif kernel == "attention_partial":
                q, kv = bf16(dev, 16 * 256, 1.0), [bf16(dev, 2 * total * 256, 1.0) for _ in range(2)]
                picks = dev.upload(np.sort(rng.choice(total // 4, 512, replace=False)).astype(np.uint32))
                sets.append((kernel, [q, *kv, picks, dev.alloc(16 * splits * 258 * 4)],
                             (start, 1, 0), (16, 1, splits), 32))
                size = 2 * 2 * min(total, 2052) * 256 * 2
            else:  # attention_gate
                partial = dev.upload(rng.standard_normal(16 * splits * 258).astype(np.float32))
                sets.append((kernel, [partial, bf16(dev, 16 * 512, 1.0), dev.alloc(4096 * 2)], (1, splits),
                             (4096 // 128, 1, 1), 128))
                size = 16 * 8 * 258 * 4
        return sets, size
    return build
CASES = {
    "moe_one_glu": case_moe_glu,
    "moe_one_down": case_moe_down,
}
# Decode's 8-bit projections (k, n): DeltaNet qkv and z, attention q, the output projections.
for label, k, n in (("qkv", 2048, 8192), ("z", 2048, 4096), ("out", 4096, 2048), ("kv", 2048, 512)):
    for per in (1, 2, 4):
        CASES[f"rows_q8_r{per} {label} {k}x{n}"] = case_rows(f"affine_vector_rows_q8_r{per}", n, k, per)
        # The same shapes at 4 bits: whether time follows bytes (a lower-bit
        # dense checkpoint's speed bound).
        CASES[f"rows_q4_r{per} {label} {k}x{n}"] = case_rows(f"affine_vector_rows_q4_r{per}", n, k, per, 4)


# The same shapes through the verification kernel, at 8 and 4 bits.
for label, k, n in (("qkv", 2048, 8192), ("z", 2048, 4096), ("out", 4096, 2048), ("kv", 2048, 512)):
    for bits in (8, 4):
        CASES[f"three_q{bits} {label} {k}x{n}"] = case_three(n, k, bits)
        for per in (1, 2, 4):
            CASES[f"three_q{bits}_r{per} {label} {k}x{n}"] = case_three_rows(n, k, bits, per)


# Verification projections of 4 and 8 rows (copied drafts), old and shared-load kernels, 8 bits.
for label, k, n in (("qkv", 2048, 8192), ("out", 4096, 2048)):
    for rows in (4, 8):
        old = "affine_vector_four" if rows == 4 else f"affine_vector_n_{rows}"
        CASES[f"n{rows}_old {label} {k}x{n}"] = case_n(old, n, k, 8, rows)
        for per in (1, 2):
            CASES[f"n{rows}_r{per} {label} {k}x{n}"] = case_n(f"affine_vector_n{rows}_q8_r{per}", n, k, 8, rows, per)


for kind in ("down", "up"):
    for rows in (1, 3, 8):
        CASES[f"hc_{kind} rows{rows} old"] = case_hc(kind, rows, False)
        CASES[f"hc_{kind} rows{rows} new"] = case_hc(kind, rows, True)


for kind in ("glu", "down"):
    for rows in (1, 3):
        for same in (True, False):
            if rows == 1 and not same:
                continue
            CASES[f"moe_{kind} rows{rows} {'same' if same else 'distinct'}"] = case_moe_rows(kind, rows, same)


for total in (2100, 8300, 65000):
    for kernel in ("index_scores_reduced_32x128", "select_blocks", "attention_partial", "attention_gate"):
        CASES[f"{kernel} {total}"] = case_sparse(kernel, total)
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
