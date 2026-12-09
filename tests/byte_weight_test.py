"""Large-row prefill kernels read checkpoint weights in place.

Each kernel runs twice on the same random packed weights: once from file
extents that start on odd bytes, once from aligned device copies. Outputs must
match bit for bit.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import reference_path  # noqa: E402,F401  (tests/reference on sys.path)
from native_forward import ForwardDevice

RNG = np.random.default_rng(7)


def bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def affine(n, k, bits, group, experts=1):
    shape = (experts, n) if experts > 1 else (n,)
    codes = RNG.integers(0, 2**32, (*shape, k * bits // 32), dtype=np.uint32)
    scales = bf16(RNG.normal(0, 0.02, (*shape, k // group)))
    biases = bf16(RNG.normal(0, 0.02, (*shape, k // group)))
    return codes, scales, biases


class ByteWeightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.d = ForwardDevice(ROOT / "build/stage_device.dylib", ROOT / "build/stages.metallib")
        cls.addClassCleanup(cls.d.close)
        cls.serial = 0

    def mapped(self, arrays, skew):
        """Bind weight, scale and bias triples from a file at odd offsets."""
        type(self).serial += 1
        path = Path(self.tmp.name) / f"shard{self.serial}"
        names = [f"s{self.serial}.p{i // 3}.{('weight', 'scales', 'biases')[i % 3]}"
                 for i in range(len(arrays))]
        manifest = {}
        with path.open("wb") as file:
            for name, array in zip(names, arrays):
                file.write(b"x" * skew)
                manifest[name] = dict(shard=path.name, offset=file.tell(), bytes=array.nbytes)
                file.write(np.ascontiguousarray(array).tobytes())
                skew = skew % 3 + 1
        handles = self.d.bind_extents(Path(self.tmp.name), manifest)
        result = [handles[name] for name in names]
        for handle in result:
            self.assertIn(handle, self.d.byte_aligned)
        return result

    def run_both(self, kernel, inputs, weights, outputs, params, groups, width, layout):
        """layout(inputs, weights, outputs) orders a kernel's buffers."""
        d = self.d
        results = []
        for weight_handles in (self.mapped(weights, 1), [d.upload(w) for w in weights]):
            ins = [d.upload(a) for a in inputs]
            outs = [d.upload(np.zeros(size, np.uint8)) for size in outputs]
            d.op(kernel, layout(ins, weight_handles, outs, d), params, groups, width)
            d.flush()
            results.append([d.read(h, (size,), np.uint8).copy() for h, size in zip(outs, outputs)])
        for mapped, aligned in zip(*results):
            np.testing.assert_array_equal(mapped, aligned, kernel)
        self.assertTrue(any(r.any() for r in results[0]), kernel)

    def test_staged(self):
        for bits, rows, wide in ((8, 96, False), (4, 96, False), (8, 200, True), (4, 200, True)):
            k, n, group = 512, 128, 64
            x = bf16(RNG.normal(0, 1, (rows, k)))
            kernel = f"affine_staged_q{bits}" + ("_rows128" if wide else "")
            tile = 128 if wide else 64
            with self.subTest(kernel=kernel):
                self.run_both(kernel, [x], affine(n, k, bits, group), [rows * n * 2],
                              [k, n, rows, group, 0, 1], (n // 64, (rows + tile - 1) // tile, 1),
                              256 if wide else 128,
                              lambda i, w, o, d: [i[0], *w, o[0], d.dummy, d.dummy])

    def test_staged_partitions(self):
        k, n, rows, group = 512, 128, 64, 64
        x = bf16(RNG.normal(0, 1, (rows, k)))
        self.run_both("affine_staged_q8", [x], affine(n, k, 8, group), [2 * rows * n * 4],
                      [k, n, rows, group, 0, 2], (n // 64, 1, 2), 128,
                      lambda i, w, o, d: [i[0], *w, o[0], d.dummy, d.dummy])

    def test_glu(self):
        experts, k, n, group, rows = 2, 256, 128, 64, 64
        x = bf16(RNG.normal(0, 1, (rows, k)))
        owner = np.array([0, 1], np.uint32)  # 32-row tiles
        runs = np.array([2, (1 << 24) | 0, (1 << 24) | 1], np.uint32)
        gate, up = affine(n, k, 4, group, experts), affine(n, k, 4, group, experts)
        self.run_both("affine_staged_q4_glu", [x, owner, runs], [*gate, *up], [rows * n * 2],
                      [k, n, rows, group, 1, 1], (n // 64, 2, 1), 128,
                      lambda i, w, o, d: [i[0], *w[:3], o[0], i[1], i[2], *w[3:]])

    def test_projection(self):
        k, n, rows, group = 256, 64, 64, 64
        x = bf16(RNG.normal(0, 1, (rows, k)))
        for bits in (8, 4):
            with self.subTest(bits=bits):
                self.run_both("affine_projection", [x], affine(n, k, bits, group), [rows * n * 2],
                              [k, n, rows, 0, bits, group, 1], (n // 32, rows // 32, 1), 128,
                              lambda i, w, o, d: [i[0], *w, o[0], d.dummy, d.dummy])

    def test_delta_qkv_z(self):
        k, nq, nz, rows, group = 512, 192, 64, 64, 64
        x = bf16(RNG.normal(0, 1, (rows, k)))
        self.run_both("delta_qkv_z", [x], [*affine(nq, k, 8, group), *affine(nz, k, 8, group)],
                      [rows * nq * 2, rows * nz * 2], [k, nq, nz, rows, group],
                      ((nq + nz) // 64, 1, 1), 128,
                      lambda i, w, o, d: [i[0], *w, *o])

    def test_delta_gate_partials(self):
        k, n, rows, group, parts = 512, 32, 64, 64, 2
        x = bf16(RNG.normal(0, 1, (rows, k)))
        self.run_both("delta_gate_partials", [x], affine(n, k, 8, group), [parts * rows * n * 4],
                      [k, n, rows, group, parts], (n // 16, rows // 16, parts), 32,
                      lambda i, w, o, d: [i[0], *w, o[0]])

    def test_dequantize(self):
        for bits in (8, 4):
            codes, scales, biases = affine(64, 256, bits, 64)
            with self.subTest(bits=bits):
                self.run_both("affine", [], [codes, scales, biases], [64 * 256 * 2],
                              [codes.size, bits, 64], ((codes.size + 127) // 128, 1, 1), 128,
                              lambda i, w, o, d: [*w, o[0]])

    def test_inject(self):
        rows = 3
        x = bf16(RNG.normal(0, 1, (rows, 8192)))
        codes = RNG.integers(0, 256, (4, 8192), dtype=np.uint8)
        scales, biases = (bf16(RNG.normal(0, 0.02, (4, 128))) for _ in range(2))
        self.run_both("hc_prefill_inject_q8", [x], [codes, scales, biases], [rows * 4 * 2],
                      [], (4, rows, 1), 256, lambda i, w, o, d: [i[0], *w, o[0]])


if __name__ == "__main__":
    unittest.main()
