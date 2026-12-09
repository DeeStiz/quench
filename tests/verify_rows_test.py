"""The five- to eight-row verification kernels against the four-row kernels.

Usage: python tests/verify_rows_test.py [--host build/stage_device.dylib] [--metallib build/stages.metallib]

Batched verification of more than four rows uses affine_vector_n_5 to _8 and
vocab_project_q6_n_5 to _8. Each row must get the bytes affine_vector_four and
vocab_project_q6_four give it, so a row's verified ID does not depend on how
many rows the block verifies. This test runs both on the same random inputs:
the N-row kernel over all rows, the four-row kernel over the first four rows
and over the last four.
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


def affine(d, rows, bits):
    k, n, group = 2048, 1024, 64
    x = bf16((rows, k))
    codes = d.upload(rng.integers(0, 2**32, size=(n, k * bits // 32), dtype=np.uint32))
    scales, biases = d.upload(bf16((n, k // group), 0.01)), d.upload(bf16((n, k // group), 0.01))
    whole = d.alloc(rows * n * 2)
    d.op(f"affine_vector_n_{rows}", [d.upload(x), codes, scales, biases, whole], [k, n, bits, group], (n, 1, 1))
    parts = []
    for first in (0, rows - 4):
        out = d.alloc(4 * n * 2)
        d.op("affine_vector_four", [d.upload(np.ascontiguousarray(x[first:first + 4])), codes, scales, biases, out],
             [k, n, bits, group], (n, 1, 1))
        parts.append((first, out))
    d.run()
    compare(d, f"affine_vector_n_{rows} q{bits}", rows, whole, parts, n)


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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", type=Path, default=ROOT / "build/stage_device.dylib")
    p.add_argument("--metallib", type=Path, default=ROOT / "build/stages.metallib")
    a = p.parse_args()
    cases = 0
    for rows in range(5, 9):
        d = Device(a.host, a.metallib)
        try:
            for bits in (4, 8):
                affine(d, rows, bits)
            vocabulary(d, rows)
            cases += 3
        finally:
            d.close()
    print(f"five- to eight-row verification kernels matched the four-row kernels: {cases} cases")


if __name__ == "__main__":
    main()
