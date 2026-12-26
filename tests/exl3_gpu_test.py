"""Compare packed EXL3 Metal projections with the independent scalar oracle."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from qwen35_ops_test import Device, bf16_float, to_bf16_bits
from trellis_test import hadamard


def dispatch(device, commands):
    def emit(_):
        for name, buffers, params, groups in commands:
            op = device.ops[device.graph.count]
            op.kernel = name.encode()
            op.count = len(buffers)
            op.buffers[:op.count] = buffers
            op.params[:len(params)] = params
            op.groups[:] = (*groups, 1)
            op.width = 256 if name in ("exl3_embed_tokens", "ink_moe_combine_slots") else 128
            device.graph.count += 1
    device.run(emit)


def fixture(path, bits2):
    rows, k, n = 3, 256, 384
    with path.open("rb") as f:
        x, su, sv, words = [np.fromfile(f, np.uint16, count)
                            for count in (rows * k, k, n, k * n * bits2 // 32)]
        expected = np.fromfile(f, np.float32)
    assert expected.size == rows * n and np.all(np.isfinite(expected))
    return x, su, sv, words, expected


def packed(device, book, bits2, data):
    x, su, sv, words, expected = data
    k, n = su.size, sv.size
    rows = x.size // k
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


def rings(rng, count, width, bits):
    # ExLlamaV3 ngram_codec.py rings place the newest symbol in the low
    # bits. The stream here runs LSB first, unlike a linear's 16x16 tiles.
    symbols = rng.integers(1 << bits, size=(count, width), dtype=np.uint32)
    stream = (symbols[..., None] >> np.arange(bits, dtype=np.uint32)) & 1
    words = np.packbits(stream.reshape(count, -1), axis=1, bitorder="little").view("<u2")
    scales = np.exp2(-rng.integers(1, 6, size=(count, 1))).astype(np.float16)
    packed = np.concatenate((scales.view(np.uint16), words), axis=1)
    states = np.zeros_like(symbols)
    for shift in range(0, 16, bits):
        states |= np.roll(symbols, shift // bits, axis=1) << shift
    product = (states & 65535) * np.uint32(0x83DCD12D)
    byte_sum = product.view(np.uint8).reshape(count, width, 4).sum(axis=2, dtype=np.float32)
    mul, bias = np.array([0x1EEE, 0xC931], np.uint16).view(np.float16).astype(np.float32)
    decoded = ((1024 + byte_sum) * mul + bias).astype(np.float16)
    return packed, decoded.astype(np.float32) * scales


def embeddings(device):
    rng = np.random.default_rng(941)
    rows, heads, groups = 3, 16, 8
    ids = np.array([4, 0, 2, 4], np.uint32)
    bias = (rng.integers(-64, 65, (heads, 128)) / 256).astype(np.float16)
    signs = (rng.integers(2, size=(groups, 256)) * 2 - 1).astype(np.float16)
    for bits in range(1, 9):
        ple, x = rings(rng, rows * heads, 128, bits)
        expected = x.reshape(rows, heads, 128) + bias
        table, z = rings(rng, 5 * groups, 256, bits)
        tokens = hadamard(z, 256).reshape(5, groups, 256)[ids] * signs
        if not device:
            continue
        buf = device.buffer
        out = buf(nbytes=expected.size * 2)
        dispatch(device, [
            ("exl3_ple", [buf(ple), buf(bias), out], [bits, rows], (rows * heads, 1)),
        ])
        np.testing.assert_array_equal(device.read(out, np.uint16), to_bf16_bits(expected.ravel()))
        for copies in (1, 4):
            want = np.repeat(tokens, copies, axis=0).ravel()
            out = buf(np.full(want.size + 16, 0x5A5A, np.uint16))
            dispatch(device, [
                ("exl3_embed_tokens", [buf(ids), buf(table), buf(signs), out],
                 [groups * 256, bits, copies], (groups, ids.size)),
            ])
            raw = device.read(out, np.uint16)
            np.testing.assert_array_equal(raw[want.size:], 0x5A5A)
            np.testing.assert_allclose(bf16_float(raw[:want.size]), want, rtol=.004, atol=1e-6)
    if device:
        print("EXL3 PLE and token embeddings matched for 1 through 8 bits")


def experts(device, cases):
    # Build a mixed-width expert bank from the scalar fixtures. Scales and
    # output signs vary by expert, including experts sharing the same tiles.
    x, su, sv, _, _ = cases[0][2]
    k, n = su.size, sv.size
    inputs = x.reshape(-1, k)
    rng = np.random.default_rng(386)
    offsets, words, factors, outputs, expected = [], [], [], [], []
    offset = 0
    for i in range(9):
        book, bits2, (row, left, right, tiles, y) = cases[i % len(cases)]
        np.testing.assert_array_equal(row, x)
        scale = np.float16((-1 if i % 2 else 1) * 2 ** -(i % 3))
        signs = (rng.integers(2, size=n) * 2 - 1).astype(np.float16)
        offsets.append((offset, bits2, book))
        words.append(tiles.view(np.uint32))
        offset += words[-1].size
        factors.append(left.view(np.float16) * scale)
        outputs.append(right.view(np.float16) * signs)
        expected.append(y.reshape(-1, n) * scale * signs)
    ids = np.array([rng.permutation(len(words))[:8] for _ in inputs], np.uint32).ravel()
    if not device:
        return
    buf = device.buffer
    chosen, bank = buf(ids), buf(np.concatenate(words))
    left, right, index = buf(np.stack(factors)), buf(np.stack(outputs)), buf(np.array(offsets, np.uint32))
    slots = ids.size
    for expand in (1, 0):
        src = np.arange(slots) // 8 if expand else np.arange(slots) % len(inputs)
        rot = buf(nbytes=slots * k * 4)
        dots = buf(nbytes=slots * n * 4)
        out = buf(np.full(slots * n + 16, 0x5A5A, np.uint16))
        dispatch(device, [
            ("exl3_expert_input", [buf(inputs if expand else inputs[src]), left, chosen, rot],
             [k, expand], (k // 128, slots)),
            ("exl3_expert_product", [rot, bank, chosen, index, dots], [k, n], (n // 16, slots)),
            ("exl3_expert_output", [dots, right, chosen, out], [n], (n // 128, slots)),
        ])
        raw = device.read(out, np.uint16)
        np.testing.assert_array_equal(raw[slots * n:], 0x5A5A)
        want = np.stack(expected)[ids, src].ravel()
        np.testing.assert_allclose(bf16_float(raw[:slots * n]), want, rtol=.004, atol=1e-5)
        rows = slots // 8
        weights = np.roll(np.arange(1, 9, dtype=np.float32), 3) / 64
        mixed = buf(nbytes=rows * n * 2)
        dispatch(device, [
            ("ink_moe_combine_slots", [out, buf(np.tile(weights, rows)), mixed],
             [n, rows, 8], ((rows * n + 1023) // 1024, 1)),
        ])
        values = bf16_float(raw[:slots * n]).reshape(rows, 8, n)
        total = np.zeros((rows, n), np.float32)
        for i in range(8):
            total += values[:, i] * weights[i]
        np.testing.assert_array_equal(device.read(mixed, np.uint16), to_bf16_bits(total).ravel())
        print(f"EXL3 mixed experts matched {slots} slots, expand={expand}")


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
        embeddings(device)
        with tempfile.TemporaryDirectory(dir="build") as tmp:
            subprocess.run(["build/exl3_decode_test", tmp], check=True)
            cases = []
            for book, bits2 in ((0, 8), (1, 6), (2, 5), (2, 16), (0, 12)):
                data = fixture(Path(tmp) / f"exl3-{book}-{bits2}.bin", bits2)
                cases.append((book, bits2, data))
                if device:
                    packed(device, book, bits2, data)
            experts(device, cases)
    finally:
        if device:
            device.lib.stage_close()


if __name__ == "__main__":
    main()
