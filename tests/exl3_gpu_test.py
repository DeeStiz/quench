"""Compare packed EXL3 Metal projections with the independent scalar oracle."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from qwen35_ops_test import Device, bf16_float


def dispatch(device, commands):
    def emit(_):
        for name, buffers, params, groups in commands:
            op = device.ops[device.graph.count]
            op.kernel = name.encode()
            op.count = len(buffers)
            op.buffers[:op.count] = buffers
            op.params[:len(params)] = params
            op.groups[:] = (*groups, 1)
            op.width = 128
            device.graph.count += 1
    device.run(emit)


def packed(device, path, book, bits2):
    rows, k, n = 3, 256, 384
    with path.open("rb") as f:
        x, su, sv, words = [np.fromfile(f, np.uint16, count)
                            for count in (rows * k, k, n, k * n * bits2 // 32)]
        expected = np.fromfile(f, np.float32)
    assert expected.size == rows * n and np.all(np.isfinite(expected))
    if not device:
        return
    buf = device.buffer
    rot = buf(nbytes=rows * k * 4)
    product = buf(nbytes=rows * n * 4)
    out = buf(np.full(rows * n + 16, 0x5A5A, np.uint16))
    dispatch(device, [
        ("exl3_input", [buf(x), buf(su), rot], [k], (k // 128, rows)),
        ("exl3_product", [rot, buf(words), product], [k, n, bits2, book], (n // 16, rows)),
        ("exl3_output", [product, buf(sv), out], [n], (n // 128, rows)),
    ])
    raw = device.read(out, np.uint16)
    np.testing.assert_array_equal(raw[rows * n:], 0x5A5A)
    # Allow BF16 rounding and a small FP32 reduction error near zero.
    np.testing.assert_allclose(bf16_float(raw[:rows * n]), expected, rtol=.004, atol=1e-5)
    print(f"EXL3 book {book}, {bits2 / 2:g} bpw matched {expected.size} values")


def plain(device):
    # A tied half-precision embedding and head, including the last partial group.
    n, k = 259, 192
    ids = np.array([n - 1, 0, 128], np.uint32)
    w = (np.random.default_rng(28).integers(-32, 33, (n, k)) / 32).astype(np.float16)
    weights = device.buffer(w)
    embed = device.buffer(nbytes=ids.size * k * 2)
    out = device.buffer(nbytes=ids.size * n * 2)
    dispatch(device, [
        ("decoder_f16_embed", [device.buffer(ids), weights, embed], [k], (2, ids.size)),
        ("decoder_f16_linear", [embed, weights, out], [k, n], ((n + 3) // 4, ids.size)),
    ])
    np.testing.assert_array_equal(bf16_float(device.read(embed, np.uint16)), w[ids].ravel())
    expected = w[ids].astype(np.float32) @ w.astype(np.float32).T
    np.testing.assert_allclose(bf16_float(device.read(out, np.uint16)), expected.ravel(), rtol=.004)
    print("F16 embedding and head matched")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    host, lib = "build/stage_device.dylib", "build/stages.metallib"
    assert Path(host).is_file() and Path(lib).is_file()
    device = None if args.dry_run else Device(host, lib)
    try:
        if device:
            assert device.lib.qd_decoder_register() == 0
            plain(device)
        with tempfile.TemporaryDirectory(dir="build") as tmp:
            subprocess.run(["build/exl3_decode_test", tmp], check=True)
            for book, bits2 in ((0, 8), (1, 6), (2, 5), (2, 16), (0, 12)):
                packed(device, Path(tmp) / f"exl3-{book}-{bits2}.bin", book, bits2)
    finally:
        if device:
            device.lib.stage_close()


if __name__ == "__main__":
    main()
