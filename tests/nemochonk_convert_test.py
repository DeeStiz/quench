"""Acceptance tests for tools/nemochonk_convert.py (written before the code).

The converter turns the NemoChonk checkpoint into the format the requantisation
study recommends (docs/nemochonk.md#recommendation). These tests pin the parts
that need no checkpoint, so a cloud session can build them against check.sh:

- quantize/dequantize reproduce the study's affine rules (MLX rule '', and the
  free-range searches 'c' and 'a'), with BF16 scales and biases;
- codes pack into little-endian uint32 words as one LSB-first bit stream per row;
- MXFP4 experts decode as E2M1 codes, low nibble first, with UE8M0 scales;
- the knapsack gives each (layer, expert) a rung by mean-smoothed router usage;
- the safetensors writer puts every tensor at a 16-byte-aligned file offset.

Expected interface (numpy only, no torch):
    mxfp4_dequant(words uint8 (..., n/2), scales uint8 (..., n/32)) -> float32 (..., n)
    quantize(w float32 (rows, cols), bits, group, mode) -> Quant(codes, scales, biases)
        codes uint32 (rows, cols*bits/32); scales, biases uint16 BF16 bits (rows, cols/group)
    dequantize(q: Quant, bits, group) -> float32 (rows, cols)
    pack_codes(codes uint8|uint32 (rows, cols), bits) -> uint32 (rows, cols*bits/32)
    unpack_codes(words, bits, cols) -> uint32 (rows, cols)
    LADDER = [("q2g128a", 2.25, 0.122), ("q3g128c", 3.25, 0.036), ("q4g128c", 4.25, 0.0097)]
    allocate(usage {layer: [weight per expert]}, budget_bpw, ladder=LADDER, smooth="mean")
        -> {(layer, expert): fmt}
    write_safetensors(path, tensors {name: (dtype, shape, bytes)}, metadata {str: str})
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nemochonk_convert as nc  # noqa: E402

F32 = np.float32


def bf16_round(x):
    """float32 -> nearest BF16 (ties to even), returned as float32."""
    b = np.asarray(x, F32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) >> 16
    return (b.astype(np.uint32) << 16).view(F32)


def ref_mlx(w, bits, group):
    """The study's affine() without clip: the larger-magnitude edge is exact."""
    x = w.reshape(-1, group).astype(F32)
    n = F32((1 << bits) - 1)
    lo = x.min(-1, keepdims=True)
    hi = x.max(-1, keepdims=True)
    mask = np.abs(lo) > np.abs(hi)
    scale = np.maximum((hi - lo) / n, F32(1e-7)).astype(F32)
    scale = np.where(mask, scale, -scale).astype(F32)
    edge = np.where(mask, lo, hi).astype(F32)
    q0 = np.round(edge / scale).astype(F32)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(q0 != 0, edge / q0, scale).astype(F32)
    bias = np.where(q0 == 0, F32(0), edge).astype(F32)
    q = np.clip(np.round((x - bias) / scale), 0, n).astype(F32)
    return (q * bf16_round(scale) + bf16_round(bias)).reshape(w.shape)


def ref_free(w, bits, group, mode):
    """The study's affine_free(): min-max range, searched per group."""
    x = w.reshape(-1, group).astype(F32)
    n = F32((1 << bits) - 1)
    lo0 = x.min(-1, keepdims=True)
    hi0 = x.max(-1, keepdims=True)
    if mode == "c":
        pairs = [(r, r) for r in (1.0, 0.9, 0.8, 0.7, 0.6)]
    else:
        ends = (1.0, 0.85, 0.7, 0.55)
        pairs = [(a, b) for a in ends for b in ends]
    best = err_best = None
    for a, b in pairs:
        lo, hi = lo0 * F32(a), hi0 * F32(b)
        scale = bf16_round(np.maximum((hi - lo) / n, F32(1e-8)))
        bias = bf16_round(lo)
        y = (np.clip(np.round((x - bias) / scale), 0, n) * scale + bias).astype(F32)
        err = ((y - x) ** 2).sum(-1, keepdims=True, dtype=F32)
        if best is None:
            best, err_best = y, err
        else:
            better = err < err_best
            best = np.where(better, y, best)
            err_best = np.where(better, err, err_best)
    return best.reshape(w.shape), err_best.ravel()


def weights(rows, cols, seed):
    """BF16-representable weights with a few outliers, like real expert rows."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((rows, cols)).astype(F32) * F32(0.02)
    w[rng.random((rows, cols)) < 0.01] *= F32(8)
    return bf16_round(w)


class Packing(unittest.TestCase):
    def test_lsb_first_stream_in_little_endian_words(self):
        for bits in (2, 3, 4, 6, 8):
            cols = 128
            codes = (np.arange(2 * cols) % (1 << bits)).reshape(2, cols).astype(np.uint32)
            words = nc.pack_codes(codes, bits)
            self.assertEqual(words.dtype, np.uint32)
            self.assertEqual(words.shape, (2, cols * bits // 32))
            for r in range(2):
                stream = sum(int(c) << (i * bits) for i, c in enumerate(codes[r]))
                expect = [(stream >> (32 * k)) & 0xFFFFFFFF for k in range(cols * bits // 32)]
                self.assertEqual(words[r].tolist(), expect, f"{bits}-bit row {r}")
            self.assertTrue(np.array_equal(nc.unpack_codes(words, bits, cols), codes))

    def test_rejects_codes_that_do_not_fit(self):
        with self.assertRaises(ValueError):
            nc.pack_codes(np.full((1, 32), 4, np.uint32), 2)


class Affine(unittest.TestCase):
    def check(self, bits, group, mode):
        w = weights(8, 512, seed=bits * 1000 + group)
        q = nc.quantize(w, bits, group, mode)
        self.assertEqual(q.codes.dtype, np.uint32)
        self.assertEqual(q.codes.shape, (8, 512 * bits // 32))
        self.assertEqual(q.scales.dtype, np.uint16)
        self.assertEqual(q.biases.dtype, np.uint16)
        self.assertEqual(q.scales.shape, (8, 512 // group))
        self.assertEqual(q.biases.shape, (8, 512 // group))
        y = nc.dequantize(q, bits, group)
        self.assertEqual(y.dtype, F32)
        if mode == "":
            self.assertTrue(np.array_equal(y, ref_mlx(w, bits, group)), f"q{bits}g{group}")
        else:
            # The search must find a range at least as good as the study's in
            # every group; summation order may break near-ties differently.
            _, ref_err = ref_free(w, bits, group, mode)
            got = ((y.reshape(-1, group) - w.reshape(-1, group)) ** 2).sum(-1, dtype=F32)
            self.assertTrue(np.all(got <= ref_err * F32(1 + 1e-5) + F32(1e-12)),
                            f"q{bits}g{group}{mode}")
        return w, y

    def test_rest_of_model_mlx_rule(self):
        for bits, group in ((4, 64), (6, 64), (8, 64)):
            self.check(bits, group, "")

    def test_expert_rungs(self):
        for bits, mode in ((2, "a"), (3, "c"), (4, "c")):
            self.check(bits, 128, mode)

    def test_mlx_rule_keeps_the_edge_and_zero(self):
        w = np.zeros((1, 64), F32)
        w[0, :8] = bf16_round(np.array([-0.5, 0.25, 0.1, -0.2, 0.3, 0.0, 0.05, -0.05], F32))
        y = nc.dequantize(nc.quantize(w, 4, 64, ""), 4, 64)
        self.assertEqual(y[0, 0], F32(-0.5))
        self.assertTrue(np.all(np.abs(y[0, 8:]) < 1e-3))

    def test_constant_group(self):
        w = np.full((2, 128), F32(0.125))
        for mode in ("", "c", "a"):
            y = nc.dequantize(nc.quantize(w, 2, 128, mode), 2, 128)
            self.assertTrue(np.allclose(y, 0.125, atol=1e-3), mode)

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            nc.quantize(np.zeros((1, 100), F32), 4, 64, "")
        with self.assertRaises(ValueError):
            nc.quantize(np.zeros((1, 128), F32), 4, 128, "z")


class Mxfp4(unittest.TestCase):
    def test_e2m1_low_nibble_first_with_ue8m0_scale(self):
        words = np.zeros((1, 32), np.uint8)
        words[0, 0] = 0x21          # 0.5, then 1.0
        words[0, 1] = 0x9F          # -6.0, then -0.5
        words[0, 16] = 0x7E         # -4.0, then 6.0 (second block)
        scales = np.array([[127, 129]], np.uint8)   # x1 and x4
        y = nc.mxfp4_dequant(words, scales)
        self.assertEqual(y.dtype, F32)
        self.assertEqual(y.shape, (1, 64))
        self.assertEqual(y[0, :4].tolist(), [0.5, 1.0, -6.0, -0.5])
        self.assertEqual(y[0, 32:34].tolist(), [-16.0, 24.0])
        self.assertTrue(np.all(y[0, 4:32] == 0) and np.all(y[0, 34:] == 0))

    def test_every_code(self):
        values = [0, .5, 1, 1.5, 2, 3, 4, 6]
        words = np.array([[c | (c << 4) for c in range(16)]], np.uint8)
        y = nc.mxfp4_dequant(words, np.array([[127]], np.uint8))
        expect = [v for c in range(16) for v in [(-1) ** (c >> 3) * values[c & 7]] * 2]
        self.assertEqual(y[0].tolist(), expect)


class Allocate(unittest.TestCase):
    def test_extremes(self):
        usage = {0: [5.0, 1.0, 0.0, 2.0], 3: [0.5, 0.5, 9.0, 0.1]}
        low = nc.allocate(usage, 2.25)
        high = nc.allocate(usage, 4.25)
        self.assertEqual(set(low), {(l, e) for l in usage for e in range(4)})
        self.assertTrue(all(f == "q2g128a" for f in low.values()))
        self.assertTrue(all(f == "q4g128c" for f in high.values()))

    def test_hot_expert_takes_both_upgrades(self):
        # mean smoothing: usage 10,0,0,0 -> 12.5,2.5,2.5,2.5. Two spare bits go
        # to expert 0 twice: 12.5*0.0263 beats 2.5*0.086 for the second step.
        got = nc.allocate({0: [10.0, 0.0, 0.0, 0.0]}, 2.75)
        self.assertEqual(got, {(0, 0): "q4g128c", (0, 1): "q2g128a",
                               (0, 2): "q2g128a", (0, 3): "q2g128a"})

    def test_ties_go_to_the_lowest_layer_and_expert(self):
        got = nc.allocate({1: [1.0, 1.0], 0: [1.0, 1.0]}, 2.5)
        self.assertEqual(got[(0, 0)], "q3g128c")
        self.assertEqual(sum(f == "q3g128c" for f in got.values()), 1)

    def test_budget_and_order_within_a_layer(self):
        rng = np.random.default_rng(7)
        usage = {l: rng.gamma(0.5, 1.0, 64).tolist() for l in range(6)}
        bpw = dict((f, b) for f, b, _ in nc.LADDER)
        rank = {f: i for i, (f, _, _) in enumerate(nc.LADDER)}
        for budget in (2.6, 2.87, 3.4):
            got = nc.allocate(usage, budget)
            mean = sum(bpw[f] for f in got.values()) / len(got)
            self.assertLessEqual(mean, budget + 1e-9)
            self.assertGreater(mean, budget - 0.02)
            for l, ws in usage.items():
                order = sorted(range(64), key=lambda e: ws[e])
                levels = [rank[got[(l, e)]] for e in order]
                self.assertEqual(levels, sorted(levels), f"layer {l} at {budget}")


class Safetensors(unittest.TestCase):
    def test_every_tensor_is_16_byte_aligned(self):
        tensors = {
            "a": ("U8", [3], bytes([1, 2, 3])),
            "b.weight": ("U32", [2, 2], struct.pack("<4I", 1, 2, 3, 4)),
            "c.scales": ("BF16", [1, 7], bytes(range(14))),
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.safetensors"
            nc.write_safetensors(path, tensors, {"format": "quench-nemochonk"})
            raw = path.read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + n])
        self.assertEqual(header.pop("__metadata__"), {"format": "quench-nemochonk"})
        self.assertEqual({k for k in header if not k.startswith("__pad__.")}, set(tensors))
        # The ranges, padding tensors included, tile the byte buffer with no holes.
        pos = 0
        for begin, end in sorted(h["data_offsets"] for h in header.values()):
            self.assertEqual(begin, pos)
            pos = end
        self.assertEqual(8 + n + pos, len(raw))
        for name, (dtype, shape, data) in tensors.items():
            h = header[name]
            self.assertEqual((h["dtype"], h["shape"]), (dtype, shape))
            begin, end = h["data_offsets"]
            self.assertEqual((8 + n + begin) % 16, 0, name)
            self.assertEqual(raw[8 + n + begin:8 + n + end], data, name)

    def test_size_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                nc.write_safetensors(Path(d) / "x.safetensors", {"a": ("U32", [2], b"abc")}, {})


if __name__ == "__main__":
    unittest.main()
