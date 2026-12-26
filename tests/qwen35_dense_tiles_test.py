"""Bitwise comparisons of Qwen3.5 dense prompt kernels in an exclusive GPU window.

    sh tests/qwen35_gpu_guard.sh python3.15 tests/qwen35_dense_tiles_test.py \
        build/stage_device.dylib build/stages.metallib
"""
import argparse
from pathlib import Path

import numpy as np

from matrix_kernels_test import GUARD, NAN_BF16, Shape, from_bf16, make_bank, open_library, to_bf16


def output(d, shape, guard_rows):
    # NaNs expose missing writes even if both kernels skip the same elements.
    bits = np.full((shape[0] + guard_rows, *shape[1:]), NAN_BF16, np.uint16)
    bits[shape[0]:] = GUARD
    return d.upload(bits)


def read_output(d, handle, shape, guard_rows, label):
    words = d.read(handle, (shape[0] + guard_rows, *shape[1:]), np.uint16)
    np.testing.assert_array_equal(words[shape[0]:], GUARD, err_msg=label + " overrun")
    bits = words[:shape[0]]
    if not np.isfinite(from_bf16(bits)).all():
        raise AssertionError(label + " incomplete or nonfinite output")
    return bits


def check_projection(d):
    old, new = "affine_staged_rows_q4_glu", "affine_staged_q4_glu_dense32"
    rows = (128, 384, 512)
    rng = np.random.default_rng(351)
    for k, n in ((2560, 512), (9216, 256)):
        shape = Shape(old, 4, k, n, 64, 1, rows, {})

        def weights():
            return [d.upload(part) for part in make_bank(rng, shape)]

        x = d.upload(to_bf16(rng.standard_normal((max(rows), k), dtype=np.float32)))
        gate = weights()
        up = weights()
        # The dual tile does not gather dense rows but retains the source slot.
        extra = [x, x, *up, x]
        for m in rows:
            dims = (m, n)
            a, b = (output(d, dims, 128) for _ in range(2))
            # The old tiles take output stride and column. The new ones take
            # grouping and partitions, with owner and run tables unused.
            d.initialize([
                (old, [x, *gate, a, *up], [k, n, m, 64, n, 0], (n // 64, m // 64, 1), 128),
                (new, [x, *gate, b, *extra], [k, n, m, 64, 0, 1],
                 (n // 32, m // 64, 1), 128),
            ])
            case = f"{new} M={m} K={k} N={n}"
            expected = read_output(d, a, dims, 128, old)
            actual = read_output(d, b, dims, 128, case)
            np.testing.assert_array_equal(actual, expected, err_msg=case)
            print(case, "exact", flush=True)


def main():
    build = Path(__file__).resolve().parents[1] / "build"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", nargs="?", type=Path, default=build / "stage_device.dylib")
    parser.add_argument("metallib", nargs="?", type=Path, default=build / "stages.metallib")
    args = parser.parse_args()
    d, _ = open_library(args.host, args.metallib)
    try:
        check_projection(d)
    finally:
        d.close()


if __name__ == "__main__":
    main()
