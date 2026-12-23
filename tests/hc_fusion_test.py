"""The fused hyper-connection kernels against the kernel chains they replace.

Usage: python tests/hc_fusion_test.py [--host build/stage_device.dylib] [--metallib build/stages.metallib]

The graph parity tests compare the C graph with the Python reference, and
both use the fused kernels, so they cannot show that a fusion computes what
the unfused chain did. This test runs each fused kernel and its unfused chain
on the same random inputs and requires identical bytes:

- one to eight rows: hc_window_merge_norm (residual_write, hc_window_norm),
  hc_window_down8_low (hc_window_down8_grouped, hc_window_low) and
  hc_window_up8_mix (hc_window_up8, hc_window_mix);
- one to eight rows: the decode kernels hc_window_down8_inject_r* and
  hc_window_up8_mix_fast_r* against the same chains (the up kernel within one
  BF16 step, and exactly against its one-row form), with the
  injection against hc_window_down8_grouped and hc_window_inject;
- seven and eight rows: the matrix-unit kernels qt_hc_down and qt_hc_up, within
  rounding of the decode kernels;
- more rows: hc_merge_norm (residual_write, hc_norm) and hc_up_combine
  (affine_staged_q8, hc_combine).
"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))
from native_stages import Device  # noqa: E402

rng = np.random.default_rng(80)


def bf16(shape, scale=1.0):
    values = (rng.standard_normal(shape).astype(np.float32) * scale).view(np.uint32)
    # Round to nearest even, as BF16 conversion does.
    return ((values + 0x7FFF + ((values >> 16) & 1)) >> 16).astype(np.uint16)


def affine8(d, n, k, group):
    codes = d.upload(rng.integers(0, 2**32, size=(n, k // 4), dtype=np.uint32))
    return codes, d.upload(bf16((n, k // group), 0.01)), d.upload(bf16((n, k // group), 0.01))


def same(d, name, a, b, count):
    x, y = d.read(a, (count,), np.uint16), d.read(b, (count,), np.uint16)
    if not np.array_equal(x, y):
        bad = int(np.argmax(x != y))
        raise AssertionError(f"{name}: {int((x != y).sum())} of {count} values differ, first at {bad}")


def near(d, name, a, b, count, limit=0.004):
    """RMS difference relative to the RMS value."""
    x, y = ((d.read(h, (count,), np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            for h in (a, b))
    error = np.sqrt(((x - y) ** 2).mean() / (x**2).mean())
    if not error < limit:
        raise AssertionError(f"{name}: relative error {error:.5f}")


def window(d, rows):
    padded = 32
    x, branch = d.upload(bf16((padded, 8192))), d.upload(bf16((padded, 2048)))
    gate, weight = d.upload(bf16((padded, 4), 0.5)), d.upload(bf16(8192, 0.1))
    down, up = affine8(d, 256, 8192, 64), affine8(d, 8192, 256, 64)
    merged = [d.alloc(padded * 8192 * 2) for _ in range(2)]
    norm = [d.alloc(padded * 8192 * 2) for _ in range(2)]
    low, active = d.alloc(padded * 256 * 4), [d.alloc(padded * 256 * 2) for _ in range(2)]
    mix, mixed = d.alloc(padded * 8192 * 4), [d.alloc(padded * 2048 * 2) for _ in range(2)]
    # Unfused chains.
    d.flat("residual_write", [x, branch, gate, merged[0]], rows * 8192, rows)
    d.op("hc_window_norm", [merged[0], weight, norm[0]], [], (rows * 4, 1, 1), 256)
    d.op("hc_window_down8_grouped", [norm[0], *down, low], [8192, 256, 64], (64, rows, 1), 512)
    d.flat("hc_window_low", [low, active[0]], rows * 256, rows * 256)
    d.op("hc_window_up8", [active[0], *up, mix], [256, 8192, 64], (2048, rows, 1), 128)
    d.op("hc_window_mix", [mix, norm[0], mixed[0]], [], (rows * 8192 // 128, 1, 1), 128)
    # Fused kernels, from the unfused chain's inputs at each step.
    d.op("hc_window_merge_norm", [x, branch, gate, weight, merged[1], norm[1]], [], (rows * 4, 1, 1), 256)
    d.op("hc_window_down8_low", [norm[0], *down, active[1]], [8192, 256, 64], (64, rows, 1), 512)
    d.op("hc_window_up8_mix", [active[0], *up, norm[0], mixed[1]], [256, 8192, 64], (2048, rows, 1), 128)
    d.run()
    same(d, f"hc_window_merge_norm residual, {rows} rows", merged[0], merged[1], rows * 8192)
    same(d, f"hc_window_merge_norm, {rows} rows", norm[0], norm[1], rows * 8192)
    same(d, f"hc_window_down8_low, {rows} rows", active[0], active[1], rows * 256)
    same(d, f"hc_window_up8_mix, {rows} rows", mixed[0], mixed[1], rows * 2048)
    if 2 <= rows <= 8:
        # The multi-row kernels: each code byte read once for every row, same arithmetic.
        active_r, mixed_r = d.alloc(padded * 256 * 2), d.alloc(padded * 2048 * 2)
        d.op(f"hc_window_down8_low_r{rows}", [norm[0], *down, active_r], [8192, 256, 64], (64, 1, 1), 512)
        d.op(f"hc_window_up8_mix_r{rows}", [active[0], *up, norm[0], mixed_r], [256, 8192, 64], (2048, 1, 1), 128)
        d.run()
        same(d, f"hc_window_down8_low_r{rows}", active[1], active_r, rows * 256)
        same(d, f"hc_window_up8_mix_r{rows}", mixed[1], mixed_r, rows * 2048)

    # The decode kernels. The down projection also computes the block injection.
    inject = affine8(d, 4, 8192, 64)
    wide, injected = d.alloc(padded * 4 * 4), [d.alloc(padded * 4 * 2) for _ in range(2)]
    active_f, mixed_f = d.alloc(padded * 256 * 2), d.alloc(padded * 2048 * 2)
    d.op("hc_window_down8_grouped", [norm[0], *inject, wide], [8192, 4, 64], (1, rows, 1), 512)
    d.flat("hc_window_inject", [wide, injected[0]], rows * 4, rows * 4)
    d.op(f"hc_window_down8_inject_r{rows}", [norm[0], *down, *inject, active_f, injected[1]],
         [8192, 256, 64, 64], (65, 1, 1), 512)
    d.op(f"hc_window_up8_mix_fast_r{rows}", [active[0], *up, norm[0], mixed_f], [256, 8192, 64],
         (2048 // (2 if rows <= 4 else 1), 1, 1), 128)
    d.run()
    same(d, f"hc_window_down8_inject_r{rows}", active[0], active_f, rows * 256)
    same(d, f"hc_window_down8_inject_r{rows} injection", injected[0], injected[1], rows * 4)
    if rows >= 7:
        # The matrix-unit kernels round differently from the single-row ones.
        tiles = d.alloc(padded * 256 * 2), d.alloc(padded * 4 * 2), d.alloc(padded * 2048 * 2)
        d.op("qt_hc_down", [norm[0], *down, *inject, *tiles[:2]], [rows, 64, 64], (9, 1, 1), 256)
        d.op("qt_hc_up", [active[0], *up, norm[0], tiles[2]], [rows, 64], (64, 1, 1), 128)
        d.run()
        near(d, f"qt_hc_down, {rows} rows", active_f, tiles[0], rows * 256)
        near(d, f"qt_hc_down injection, {rows} rows", injected[1], tiles[1], rows * 4)
        near(d, f"qt_hc_up, {rows} rows", mixed_f, tiles[2], rows * 2048)
    # The up kernel sums in another order than the chain, so a value can land
    # one BF16 step away. Every row count must still match the one-row kernel.
    got = d.read(mixed_f, (rows, 2048), np.uint16)
    steps = np.abs(got.astype(np.int32) - d.read(mixed[0], (rows, 2048), np.uint16).astype(np.int32))
    if steps.max() > 1 or np.count_nonzero(steps) > rows * 4:
        raise AssertionError(f"hc_window_up8_mix_fast_r{rows}: {np.count_nonzero(steps)} values differ, "
                             f"up to {steps.max()} steps")
    source, normed = (d.read(h, (rows, n), np.uint16) for h, n in ((active[0], 256), (norm[0], 8192)))
    ones = [d.alloc(2048 * 2) for _ in range(rows)]
    for row, one in enumerate(ones):
        d.op("hc_window_up8_mix_fast_r1", [d.upload(np.ascontiguousarray(source[row])), *up,
                                           d.upload(np.ascontiguousarray(normed[row])), one],
             [256, 8192, 64], (1024, 1, 1), 128)
    d.run()
    for row, one in enumerate(ones):
        if not np.array_equal(got[row], d.read(one, (2048,), np.uint16)):
            raise AssertionError(f"hc_window_up8_mix_fast_r{rows}: row {row} differs from the one-row kernel")


def large(d, rows):
    padded = (rows + 31) // 32 * 32
    x, branch = d.upload(bf16((padded, 8192))), d.upload(bf16((padded, 2048)))
    gate, weight = d.upload(bf16((padded, 4), 0.5)), d.upload(bf16(8192, 0.1))
    low = d.upload(bf16((padded, 256)))
    up = affine8(d, 8192, 256, 64)
    merged = [d.alloc(padded * 8192 * 2) for _ in range(2)]
    norm = [d.alloc(padded * 8192 * 2) for _ in range(2)]
    mix, mixed = d.alloc(padded * 8192 * 2), [d.alloc(padded * 2048 * 2) for _ in range(2)]
    dummy = d.alloc(4)
    d.flat("residual_write", [x, branch, gate, merged[0]], rows * 8192, rows)
    d.op("hc_norm", [merged[0], weight, norm[0]], [], (rows * 4, 1, 1), 256)
    d.op("affine_staged_q8", [low, *up, mix, dummy, dummy], [256, 8192, padded, 64, 0, 1],
         (8192 // 64, (padded + 63) // 64, 1), 128)
    d.flat("hc_combine", [mix, norm[0], mixed[0]], rows * 2048, rows)
    d.op("hc_merge_norm", [x, branch, gate, weight, merged[1], norm[1]], [], (rows * 4, 1, 1), 256)
    d.op("hc_up_combine", [low, *up, norm[0], mixed[1]], [256, padded, 64, rows],
         (2048 // 16, (padded + 63) // 64, 1), 128)
    d.run()
    same(d, f"hc_merge_norm residual, {rows} rows", merged[0], merged[1], rows * 8192)
    same(d, f"hc_merge_norm, {rows} rows", norm[0], norm[1], rows * 8192)
    same(d, f"hc_up_combine, {rows} rows", mixed[0], mixed[1], rows * 2048)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", type=Path, default=ROOT / "build/stage_device.dylib")
    p.add_argument("--metallib", type=Path, default=ROOT / "build/stages.metallib")
    a = p.parse_args()
    cases = [("window", r) for r in range(1, 9)] + [("large", r) for r in (9, 100, 2048)]
    for kind, rows in cases:
        d = Device(a.host, a.metallib)
        try:
            (window if kind == "window" else large)(d, rows)
        finally:
            d.close()
    print(f"fused hyper-connection kernels matched their chains: {len(cases)} cases")


if __name__ == "__main__":
    main()
