"""Check Qwen4 batched verification against single rows and fallback kernels.

Usage: python tests/verify_rows_test.py [--host build/stage_device.dylib] [--metallib build/stages.metallib]

Reference verification of more than four rows uses affine_vector_n_5 to _8 and
vocab_project_q6_n_5 to _8. Each row must get the bytes affine_vector_four and
vocab_project_q6_four give it, so a row's verified ID does not depend on how
many rows the block verifies. This test runs both on the same random inputs:
the N-row kernel over all rows, the four-row kernel over the first four rows
and over the last four. Separately check the fast Q4 and Q8 projections
and the shared-sum Q6 target against every single row. Drafts may use a
different arithmetic order. The matrix-unit projections of seven and eight
rows only have to stay within rounding.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))
from native_stages import Device  # noqa: E402

rng = np.random.default_rng(84)


def bf16(shape, scale=1.0):
    values = (rng.standard_normal(shape).astype(np.float32) * scale).view(np.uint32)
    return ((values + 0x7FFF + ((values >> 16) & 1)) >> 16).astype(np.uint16)


def compare(d, name, rows, whole, parts, n):
    got = d.read(whole, (rows, n), np.uint16)
    if not np.count_nonzero(got[-1]):
        raise AssertionError(f"{name}: the last row was not written")
    for first, handle in parts:
        want = d.read(handle, (4, n), np.uint16)
        if not np.array_equal(got[first:first + 4], want):
            bad = int((got[first:first + 4] != want).sum())
            raise AssertionError(f"{name}, rows {first}-{first + 3}: {bad} values differ")


def affine(d, rows, bits, k, group):
    n = 1024
    x = bf16((rows, k))
    codes = d.upload(rng.integers(0, 2**32, size=(n, k * bits // 32), dtype=np.uint32))
    scales, biases = d.upload(bf16((n, k // group), 0.01)), d.upload(bf16((n, k // group), 0.01))
    buffers = [d.upload(x), codes, scales, biases]
    one = d.alloc(rows * n * 2)
    dummy = d.alloc(4)
    name = {3: "three", 4: "four"}.get(rows, f"n_{rows}")
    kernels = [(f"affine_vector_{name}_q{bits}_r2", 64)]
    if rows >= 5 and (bits == 4 or group == 64):
        kernels.append((f"affine_vector_fast_q{bits}_r{rows}", 128))
    outputs = {}
    for kernel, width in kernels:
        outputs[kernel] = d.alloc(rows * n * 2)
        d.op(kernel, [*buffers, outputs[kernel]], [k, n, bits, group], (n // 4, 1, 1), width)
    d.op("affine_vector", [*buffers, one, dummy, dummy], [k, n, bits, group, 0], (n, rows, 1))
    if rows >= 5:
        whole = d.alloc(rows * n * 2)
        d.op(f"affine_vector_n_{rows}", [*buffers, whole], [k, n, bits, group], (n, 1, 1))
        parts = []
        for first in (0, rows - 4):
            out = d.alloc(4 * n * 2)
            part = d.upload(np.ascontiguousarray(x[first:first + 4]))
            d.op("affine_vector_four", [part, codes, scales, biases, out], [k, n, bits, group], (n, 1, 1))
            parts.append((first, out))
    d.run()
    reference = d.read(one, (rows, n), np.uint16)
    for kernel, handle in outputs.items():
        np.testing.assert_array_equal(d.read(handle, (rows, n), np.uint16), reference,
                                      err_msg=f"{kernel} K={k} group={group}")
    if rows >= 5:
        compare(d, f"affine_vector_n_{rows} q{bits}", rows, whole, parts, n)
    return len(outputs) + (rows >= 5)


def vocabulary(d, rows):
    size = 4100  # not a multiple of eight, so the last group is partial
    hidden = bf16((rows, 2048))
    weight = d.upload(rng.integers(0, 256, size=(size, 1536), dtype=np.uint8))
    scales, biases = d.upload(bf16((size, 32), 0.01)), d.upload(bf16((size, 32), 0.01))
    whole = d.alloc(rows * size * 2)
    d.op(f"vocab_project_q6_n_{rows}", [d.upload(hidden), weight, scales, biases, whole], [size],
         ((size + 7) // 8, 1, 1), 64)
    parts = []
    for first in (0, rows - 4):
        out = d.alloc(4 * size * 2)
        d.op("vocab_project_q6_four", [d.upload(np.ascontiguousarray(hidden[first:first + 4])), weight, scales,
                                       biases, out], [size], ((size + 7) // 8, 1, 1), 64)
        parts.append((first, out))
    d.run()
    compare(d, f"vocab_project_q6_n_{rows}", rows, whole, parts, size)


def matrix(d, rows):
    """The matrix-unit projections of wide verification, within rounding of the single-row kernels."""
    def near(name, want, got, n):
        x, y = ((d.read(h, (rows, n), np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                for h in (want, got))
        error = np.sqrt(((x - y) ** 2).mean(1) / (x**2).mean(1)).max()
        assert error < 0.004, f"{name}, {rows} rows: relative error {error:.5f}"

    def weights(n, k, bits, group):
        return [d.upload(rng.integers(0, 2**32, size=(n, k * bits // 32), dtype=np.uint32)),
                *(d.upload(bf16((n, k // group), 0.01)) for _ in range(2))]

    for bits, k in ((8, 2048), (8, 4096), (4, 2048)):
        x, w, n = d.upload(bf16((rows, k))), weights(1024, k, bits, 64), 1024
        one, tile = d.alloc(rows * n * 2), d.alloc(rows * n * 2)
        d.op(f"affine_vector_fast_q{bits}_r{rows}", [x, *w, one], [k, n, bits, 64], (n // 4, 1, 1), 128)
        d.op(f"affine_short_nax_fast_q{bits}", [x, *w, tile], [k, n, bits, 64, rows], (n // 32, 1, 1), 256)
        d.run()
        near(f"affine_short_nax_fast_q{bits} K={k}", one, tile, n)
    x, w, gate = d.upload(bf16((rows, 512))), weights(2048, 512, 8, 128), d.upload(bf16((rows,)))
    one, tile = d.alloc(rows * 4096), d.alloc(rows * 4096)
    d.op(f"moe_shared_down_r{rows}", [x, *w, gate, one], [], (512, 1, 1), 64)
    d.op("qt_shared_down", [x, *w, gate, tile], [rows], (64, 1, 1), 128)
    d.run()
    near("qt_shared_down", one, tile, 2048)


def fast_vocabulary(d, rows):
    size = 4100  # final partial SIMD group
    hidden = bf16((rows + 1, 2048))
    x = d.upload(hidden)
    weight = d.upload(rng.integers(0, 256, size=(size, 1536), dtype=np.uint8))
    scales, biases = d.upload(bf16((size, 32), 0.01)), d.upload(bf16((size, 32), 0.01))

    def head(start, count):
        out, sums = d.alloc(count * size * 2), d.alloc(count * 32 * 4)
        d.op("vocab_group_sums", [x, sums], [start], (count, 1, 1))
        d.op(f"vocab_project_q6_fast_r{count}", [x, weight, scales, biases, out, sums],
             [size, start], ((size + 7) // 8, 1, 1), 64)
        return out, sums

    whole, sums = head(1, rows)
    refs = [head(i + 1, 1)[0] for i in range(rows)]
    d.run()
    # Sum the four 16-element chunks in exactly the one-row projection's order.
    x32 = (hidden[1:].astype(np.uint32) << 16).view(np.float32).reshape(rows, 32, 4, 4, 4)
    partial = (x32[..., 0] + x32[..., 1]) + (x32[..., 2] + x32[..., 3])
    expected = np.zeros((rows, 32), dtype=np.float32)
    for chunk in range(4):
        a = partial[:, :, chunk]
        expected += ((a[..., 0] + a[..., 1]) + a[..., 2]) + a[..., 3]
    np.testing.assert_array_equal(d.read(sums, (rows, 32), np.float32), expected)
    got = d.read(whole, (rows, size), np.uint16)
    assert np.count_nonzero(got[-1])
    for i, ref in enumerate(refs):
        np.testing.assert_array_equal(got[i], d.read(ref, (size,), np.uint16),
                                      err_msg=f"fast Q6 row {i} of {rows}")


def shared_q4(d, rows):
    """Fused Q4 g64 shared-expert GLU and down kernels match affine_vector bit for bit."""
    x_glu = d.upload(bf16((rows, 2048)))
    dummy = d.alloc(4)
    gw = [d.upload(rng.integers(0, 2**32, size=(512, 2048 // 8), dtype=np.uint32)),
          *(d.upload(bf16((512, 2048 // 64), 0.01)) for _ in range(2))]
    uw = [d.upload(rng.integers(0, 2**32, size=(512, 2048 // 8), dtype=np.uint32)),
          *(d.upload(bf16((512, 2048 // 64), 0.01)) for _ in range(2))]
    fused_glu = d.alloc(rows * 512 * 2)
    ref_g, ref_u, ref_glu = d.alloc(rows * 512 * 2), d.alloc(rows * 512 * 2), d.alloc(rows * 512 * 2)
    d.op(f"moe_shared_glu_q4_r{rows}", [x_glu, *gw, *uw, fused_glu], [], (512 // 2, 1, 1), 64)
    d.op("affine_vector", [x_glu, *gw, ref_g, dummy, dummy], [2048, 512, 4, 64, 0], (512, rows, 1))
    d.op("affine_vector", [x_glu, *uw, ref_u, dummy, dummy], [2048, 512, 4, 64, 0], (512, rows, 1))
    d.op("swiglu", [ref_g, ref_u, ref_glu], [rows * 512], ((rows * 512 + 255) // 256, 1, 1), 256)

    x_down = d.upload(bf16((rows, 512)))
    dw = [d.upload(rng.integers(0, 2**32, size=(2048, 512 // 8), dtype=np.uint32)),
          *(d.upload(bf16((2048, 512 // 64), 0.01)) for _ in range(2))]
    gate_raw = bf16((rows,))
    gate = d.upload(gate_raw)
    fused_down, ref_down = d.alloc(rows * 2048 * 2), d.alloc(rows * 2048 * 2)
    d.op(f"moe_shared_down_q4_r{rows}", [x_down, *dw, gate, fused_down], [], (2048 // 4, 1, 1), 64)
    d.op("affine_vector", [x_down, *dw, ref_down, dummy, dummy], [512, 2048, 4, 64, 0], (2048, rows, 1))
    d.run()

    np.testing.assert_array_equal(
        d.read(fused_glu, (rows, 512), np.uint16),
        d.read(ref_glu, (rows, 512), np.uint16),
        err_msg=f"moe_shared_glu_q4_r{rows}",
    )
    # Match bf16_gate.h gate_probability(shared_gate[r]) in exact BF16 arithmetic.
    def f32_to_bf16(v):
        u = np.asarray(v, dtype=np.float32).view(np.uint32)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

    def bf16_to_f32(u):
        return (u.astype(np.uint32) << 16).view(np.float32)

    g_f = bf16_to_f32(gate_raw)
    exp_bf = f32_to_bf16(np.exp(np.abs(g_f)))
    one_plus = f32_to_bf16(1.0 + bf16_to_f32(exp_bf))
    lower = f32_to_bf16(1.0 / bf16_to_f32(one_plus))
    upper = f32_to_bf16(1.0 - bf16_to_f32(lower))
    prob = np.where(g_f < 0.0, lower, upper)
    ref_v = bf16_to_f32(d.read(ref_down, (rows, 2048), np.uint16))
    want_down = f32_to_bf16(ref_v * bf16_to_f32(prob)[:, None])
    np.testing.assert_array_equal(
        d.read(fused_down, (rows, 2048), np.uint16),
        want_down,
        err_msg=f"moe_shared_down_q4_r{rows}",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", type=Path, default=ROOT / "build/stage_device.dylib")
    p.add_argument("--metallib", type=Path, default=ROOT / "build/stages.metallib")
    a = p.parse_args()
    cases = 0
    d1 = Device(a.host, a.metallib)
    try:
        shared_q4(d1, 1)
        cases += 2
    finally:
        d1.close()
    for rows in range(2, 9):
        d = Device(a.host, a.metallib)
        try:
            for bits, k, group in ((4, 512, 32), (4, 2048, 64), (4, 4096, 128),
                                   (8, 512, 32), (8, 2048, 64), (8, 4096, 64), (8, 2048, 128)):
                cases += affine(d, rows, bits, k, group)
            shared_q4(d, rows)
            cases += 2
            fast_vocabulary(d, rows)
            cases += 1
            if rows >= 5:
                vocabulary(d, rows)
                cases += 1
            if rows >= 7:
                matrix(d, rows)
                cases += 4
        finally:
            d.close()
    print(f"Qwen4 verification kernels matched single-row and fallback references: {cases} cases")


if __name__ == "__main__":
    main()
