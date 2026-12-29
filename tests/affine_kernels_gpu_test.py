"""Check the shared kernels for MLX affine and GGUF matrices on the GPU.

Usage: python tests/affine_kernels_gpu_test.py [--host build/stage_device.dylib]
       [--metallib build/stages.metallib] [--verbose]

Every dispatch comes from src/affine_format.c, as in an engine graph. For
scales and biases in BF16 and in F16 the test compares

- each projection with the double-precision product, against the error of
  rounding the exact product to BF16;
- every row of a batch of up to 5 rows, or 8 from qd_affine_rows, with the row
  computed alone, byte for byte;
- 5, 6 and 8-bit codes below 16 with the same codes at 4 bits, and F16 tables
  with the same values in BF16, byte for byte;
- tensors at odd file offsets with aligned ones, byte for byte;
- the one-pass SwiGLU with two projections and mg15_swiglu, byte for byte;
- the embedding with the exact weights and with their RMSNorm.

For every packed type of GGUF it makes the first two comparisons, that of the
SwiGLU and that of the plain embedding, with weights that src/ggml_unpack.c
decodes. It also compares the 8-SIMD-group 16-row and 64-row tiles against the
double-precision product and against each other on short verification blocks.

A pattern after every output catches writes past the last row.
"""
import argparse
import ctypes as ct
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "reference"))
sys.path.insert(0, str(ROOT / "tests"))
from ggml_experts_gpu_test import blocks_of, types  # noqa: E402
from native_stages import Device  # noqa: E402

BF16, F16, GGML = 1, 7, 64  # QD_TYPE_BF16, QD_TYPE_F16 and QD_TYPE_GGML
ROWS_EXACT = 5  # QD_AFFINE_ROWS
TILE16, TILE64 = 2, 3  # QD_PROJECT_TILE16 and QD_PROJECT_TILE64
PACKED_WIDTHS = (6, 7, 8, 9, 12, 15, 16)
GUARD = 0x5A5A
rng = np.random.default_rng(1222)


class Affine(ct.Structure):
    _fields_ = [("bits", ct.c_uint8), ("table", ct.c_uint8), ("group", ct.c_uint16),
                ("lut", ct.c_uint8)]


class Op(ct.Structure):
    _fields_ = [("kernel", ct.c_char_p), ("buffers", ct.c_uint32 * 15), ("params", ct.c_uint32 * 8),
                ("groups", ct.c_uint32 * 3), ("width", ct.c_uint32), ("count", ct.c_uint8)]


def to_bf16(values):
    """Round to the nearest BF16, ties to even."""
    raw = np.asarray(values, np.float32).view(np.uint32)
    return ((raw + 0x7FFF + ((raw >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


def pack(codes, bits):
    """MLX's code layout: a little-endian bit stream along each row, in words."""
    stream = ((codes[..., None] >> np.arange(bits, dtype=np.uint32)) & 1).astype(np.uint8)
    flat = np.packbits(stream.reshape(codes.shape[0], -1), axis=1, bitorder="little")
    return np.ascontiguousarray(flat).view(np.uint32)


class Matrix:
    """Random weights quantized to n rows of k codes in groups."""

    def __init__(self, n, k, bits, table, group=64, limit=None):
        self.n, self.k, self.format = n, k, Affine(bits, table, group, 0)
        levels = (limit or 1 << bits) - 1
        weights = rng.normal(0, 0.02, (n, k // group, group)).astype(np.float32)
        low, high = weights.min(-1), weights.max(-1)
        self.set((high - low) / levels, low)
        scales, biases = self.values()
        codes = np.clip(np.rint((weights - biases[..., None]) / scales[..., None]), 0, levels)
        self.codes = codes.reshape(n, k).astype(np.uint32)

    def set(self, scales, biases):
        table = self.format.table
        self.tables = [to_bf16(t) if table == BF16 else t.astype(np.float16).view(np.uint16)
                       for t in (scales, biases)]

    def values(self):
        return [from_bf16(t) if self.format.table == BF16 else t.view(np.float16).astype(np.float32)
                for t in self.tables]

    def dense(self):
        scales, biases = (np.repeat(v.astype(np.float64), self.format.group, axis=1)
                          for v in self.values())
        return self.codes * scales + biases

    def like(self, bits, table):
        """The same codes and table values in another format."""
        other = object.__new__(Matrix)
        other.n, other.k, other.codes = self.n, self.k, self.codes
        other.format = Affine(bits, table, self.format.group, 0)
        other.set(*self.values())
        for mine, theirs in zip(self.values(), other.values()):
            np.testing.assert_array_equal(mine, theirs)
        return other


class MatrixLut4:
    """Random weights quantized to 4-bit non-uniform LUT4 codes."""

    def __init__(self, n, k, table, group=64):
        self.n, self.k, self.format = n, k, Affine(4, table, group, 1)
        raw_lut = np.array(
            [0.0, 0.14, 0.23, 0.30, 0.36, 0.41, 0.46, 0.50,
             0.54, 0.59, 0.64, 0.70, 0.77, 0.86, 0.93, 1.0], np.float32)
        self.lut_raw = to_bf16(raw_lut) if table == BF16 else raw_lut.astype(np.float16).view(np.uint16)
        self.lut_val = (from_bf16(self.lut_raw) if table == BF16
                        else self.lut_raw.view(np.float16).astype(np.float32))
        scales = rng.uniform(0.02, 0.08, (n, k // group)).astype(np.float32)
        biases = rng.normal(0.0, 0.03, (n, k // group)).astype(np.float32)
        self.tables = [to_bf16(t) if table == BF16 else t.astype(np.float16).view(np.uint16)
                       for t in (scales, biases)]
        self.codes = rng.integers(0, 16, (n, k), dtype=np.uint32)

    def values(self):
        return [from_bf16(t) if self.format.table == BF16 else t.view(np.float16).astype(np.float32)
                for t in self.tables]

    def dense(self):
        scales, biases = (np.repeat(v.astype(np.float64), self.format.group, axis=1)
                          for v in self.values())
        return self.lut_val.astype(np.float64)[self.codes] * scales + biases


class Packed:
    """Random blocks of a packed type: n rows of k weights."""

    def __init__(self, host, n, k, number):
        self.n, self.k, self.format = n, k, Affine(GGML + number, BF16, 64, 0)
        self.blocks, weights = blocks_of(rng, host, number, n * k)
        self.weights = weights.reshape(n, k).astype(np.float64)

    def dense(self):
        return self.weights


class Bench:
    def __init__(self, host, metallib):
        self.d = Device(host, metallib)
        api = self.api = self.d.api
        for call in (api.qd_affine_project, api.qd_affine_rows, api.qd_affine_swiglu):
            call.argtypes = [Affine, ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.POINTER(Op)]
        api.qd_affine_select.argtypes = [Affine, ct.c_uint32, ct.c_uint32, ct.c_uint32,
                                         ct.c_int, ct.POINTER(Op)]
        api.qd_affine_embed.argtypes = [Affine, ct.c_uint32, ct.c_uint32, ct.c_float, ct.POINTER(Op)]
        self.d._mapping_api()
        api.stage_op_with_read_mask.argtypes = [*api.stage_op.argtypes, ct.c_uint32]

    def close(self):
        self.d.close()

    def tensor(self, data, offset=0):
        """A read-only tensor, offset bytes into a mapped file."""
        data = np.ascontiguousarray(data)
        blob = np.full(data.nbytes + offset + 16, 0xA5, np.uint8)
        blob[offset:offset + data.nbytes] = data.reshape(-1).view(np.uint8)
        handle = self.d.upload(blob)
        self.d.seal(handle)
        return self.d.mapped_slice(handle, offset, data.nbytes)

    def matrix(self, w, offset=0):
        if isinstance(w, Packed):  # at any even byte
            return [self.tensor(w.blocks, 2 * offset)] * 3
        if isinstance(w, MatrixLut4):
            step = (0, 0, 0, 0) if not offset else (offset, offset + 2, offset + 5, 0)
            return [self.tensor(t, o)
                    for t, o in zip((pack(w.codes, 4), *w.tables, w.lut_raw), step)]
        step = (0, 0, 0) if not offset else (offset, offset + 2, offset + 5)
        return [self.tensor(t, o) for t, o in zip((pack(w.codes, w.format.bits), *w.tables), step)]

    def output(self, count):
        return self.d.upload(np.full(count + 64, GUARD, np.uint16))

    def dispatch(self, kernel, buffers, params, groups, width, writes):
        u = ct.c_uint32
        mask = sum(1 << i for i in range(len(buffers)) if i not in writes)
        if self.api.stage_op_with_read_mask(
                kernel, (u * len(buffers))(*buffers), len(buffers), (u * 8)(*params), *groups, width, mask):
            raise RuntimeError(f"failed to encode {kernel.decode()}")
        self.d.graph.append((kernel.decode(), tuple(buffers)))

    def affine(self, call, w, m, buffers, group=None):
        op = Op()
        f = Affine(w.format.bits, w.format.table, group or w.format.group, w.format.lut)
        if call(f, w.k, w.n, m, ct.byref(op)):
            raise AssertionError(f"no kernel for {w.format.bits} bits, {w.k} x {w.n}, {m} rows")
        writes = {5} if w.format.lut else {4}
        self.dispatch(op.kernel, buffers, list(op.params), op.groups, op.width, writes)
        return op.kernel.decode()

    def project(self, x, w, handles, m, group=None, rows=False):
        out = self.output(m * w.n)
        call = self.api.qd_affine_rows if rows else self.api.qd_affine_project
        return out, self.affine(call, w, m, [x, *handles, out], group)

    def packed_tile(self, x, w, handles, m, route):
        op = Op()
        if self.api.qd_affine_select(w.format, w.k, w.n, m, route, ct.byref(op)):
            raise AssertionError(f"{label(w)}: no route {route} for {m} rows")
        assert op.count == 5, f"{op.kernel} expected {op.count} buffers"
        out = self.output(64 * w.n)  # guard the whole unused tail of either tile
        self.dispatch(op.kernel, [x, *handles, out], op.params, op.groups, op.width, {4})
        return out, op.kernel.decode()

    def embed(self, ids, w, handles, eps):
        op, out = Op(), self.output(ids.size * w.k)
        assert not self.api.qd_affine_embed(w.format, w.k, ids.size, eps, ct.byref(op))
        self.dispatch(op.kernel, [self.d.upload(ids), *handles, out], op.params, op.groups, op.width, {4})
        return out

    def swiglu(self, x, gate, up, handles, m):
        out = self.output(m * gate.n)
        name = self.affine(self.api.qd_affine_swiglu, gate, m, [x, *handles[0], out, *handles[1]])
        return out, name

    def run(self):
        self.d.api.stage_run_mask.argtypes = [ct.c_uint32, ct.c_uint32, ct.POINTER(ct.c_uint8)]
        self.d.run_range(0, len(self.d.graph))

    def result(self, handle, m, n, name):
        raw = self.d.read(handle, (m * n + 64,), np.uint16)
        assert (raw[m * n:] == GUARD).all(), f"{name} wrote past row {m}"
        return raw[:m * n].reshape(m, n)


def relative(got, exact):
    return float(np.sqrt(((got - exact) ** 2).sum() / (exact ** 2).sum()))


def activations(m, k):
    x = rng.standard_normal((m, k)).astype(np.float32)
    x[:, rng.integers(0, k, 4)] *= 24  # hidden states have a few large channels
    return to_bf16(x)


def label(w):
    if isinstance(w, Packed):
        return dict(types())[w.format.bits - GGML]
    if isinstance(w, MatrixLut4):
        return f"lut4{'_f16' if w.format.table == F16 else ''}"
    return f"q{w.format.bits}{'_f16' if w.format.table == F16 else ''}"


def check_product(got, exact, w, name, family, report):
    error = relative(from_bf16(got).astype(np.float64), exact)
    ideal = relative(from_bf16(to_bf16(exact)).astype(np.float64), exact)
    key = (label(w), family)
    report[key] = max(report.get(key, 0), error / ideal)
    # Staged kernels round every weight to BF16 before the product. For packed types
    # the reference has rounded weights, and the row kernels don't round them.
    limit = 1.05 if family not in ("staged", "tile") and not isinstance(w, Packed) else 2.2
    # A block's offset rounds with each of its weights. An FP32 product with the weights
    # as they are is then up to 2.45 times the rounding error from the reference.
    if label(w) in ("q4_1", "q5_1"):
        limit = 3
    assert error < limit * ideal, f"{name}, {len(got)} rows: {error:.3e}, rounding {ideal:.3e}"


def check_projection(bench, w, report, offset=0, group=None):
    """Accuracy of each row count, and single-row bytes on the row kernels."""
    x = activations(130, w.k)
    exact = from_bf16(x).astype(np.float64) @ w.dense().T
    handles = bench.matrix(w, offset)
    counts = [*range(1, ROWS_EXACT + 1), 6, 9, 15, 16, 17, 64, 65, 130]
    batches = [(m, *bench.project(bench.d.upload(x[:m]), w, handles, m, group)) for m in counts]
    more = [(m, *bench.project(bench.d.upload(x[:m]), w, handles, m, group, rows=True)) for m in (6, 7, 8)]
    alone = [bench.project(bench.d.upload(x[i:i + 1]), w, handles, 1, group)[0] for i in range(8)]
    pairs = []
    if isinstance(w, Packed):
        # Exercise both routes explicitly, independently of the shipping default.
        for m in PACKED_WIDTHS:
            h = bench.d.upload(x[:m])
            pairs.append((m, bench.packed_tile(h, w, handles, m, TILE16),
                          bench.packed_tile(h, w, handles, m, TILE64)))
    bench.run()
    for m, short, wide in pairs:
        assert short[1] != wide[1], f"{short[1]} selected for both tiles"
        outputs = []
        for (handle, name), family in ((short, "tile16"), (wide, "tile64")):
            raw = bench.result(handle, 64, w.n, name)
            assert (raw[m:] == GUARD).all(), f"{name} wrote past row {m}"
            check_product(raw[:m], exact[:m], w, name, family, report)
            outputs.append(raw[:m])
        # 8-SG K-split in tile16 reduces in 8 partial sums vs 1 in tile64; both stay near BF16 ULP.
        ideal = relative(from_bf16(to_bf16(exact[:m])).astype(np.float64), exact[:m])
        diff = relative(from_bf16(outputs[0]).astype(np.float64),
                        from_bf16(outputs[1]).astype(np.float64))
        assert diff < 2.2 * ideal, f"{short[1]} vs {wide[1]}, {m} rows: diff {diff:.3e}"
    single = np.concatenate([bench.result(h, 1, w.n, "one row") for h in alone])
    for m, handle, name in more:
        np.testing.assert_array_equal(bench.result(handle, m, w.n, name), single[:m],
                                      err_msg=f"{name} and single rows")
    for m, handle, name in batches:
        got = bench.result(handle, m, w.n, name)
        family = "rows" if m <= ROWS_EXACT else "tile" if m <= 16 else "staged"
        if isinstance(w, Packed) and m > ROWS_EXACT:
            family = "tile16" if name.startswith("affine_short_rows_") else "tile64"
        check_product(got, exact[:m], w, name, family, report)
        if m <= ROWS_EXACT:
            np.testing.assert_array_equal(got, single[:m], err_msg=f"{name} and single rows")
    return x, {m: bench.result(h, m, w.n, n) for m, h, n in batches}


def check_same_bytes(bench, bits, table):
    """Formats that hold the same values give the same bytes."""
    a = Matrix(128, 1024, 4, F16, limit=8 if bits == 3 else None)
    a.set(*(np.round(v * 2**14) / 2**14 for v in a.values()))  # exact in either type
    a.set(*(from_bf16(to_bf16(v)) for v in a.values()))
    base, other = a.like(4, BF16), a.like(bits, table)
    x = activations(65, a.k)
    left, right = bench.matrix(base), bench.matrix(other, offset=3)
    pairs = []
    # The 8-bit row kernels with BF16 tables, in stages.metal, add in another
    # order than the 4-bit ones.
    first = ROWS_EXACT if bits == 8 and table == BF16 else 0
    for m in (1, 2, 3, 4, 5, 6, 16, 17, 65)[first:]:
        h = bench.d.upload(x[:m])
        pairs.append((m, bench.project(h, base, left, m), bench.project(h, other, right, m)))
    bench.run()
    for m, (one, name), (two, other_name) in pairs:
        np.testing.assert_array_equal(bench.result(one, m, a.n, name),
                                      bench.result(two, m, a.n, other_name),
                                      err_msg=f"{name} and {other_name}, {m} rows")
    return len(pairs)


def check_swiglu(bench, gate, up):
    x = activations(130, gate.k)
    handles = [bench.matrix(gate, 1), bench.matrix(up, 7)]
    cases = []
    for m in (17, 64, 130):
        h = bench.d.upload(x[:m])
        fused, name = bench.swiglu(h, gate, up, handles, m)
        a, _ = bench.project(h, gate, handles[0], m)
        b, _ = bench.project(h, up, handles[1], m)
        out = bench.output(m * gate.n)
        bench.dispatch(b"mg15_swiglu", [a, b, out], [m * gate.n], ((m * gate.n + 255) // 256, 1, 1),
                       256, {2})
        cases.append((m, fused, out, name))
    bench.run()
    for m, fused, out, name in cases:
        np.testing.assert_array_equal(bench.result(fused, m, gate.n, name),
                                      bench.result(out, m, gate.n, "mg15_swiglu"),
                                      err_msg=f"{name} and its three steps, {m} rows")
    return len(cases)


def check_embedding(bench, bits, table):
    w = Matrix(256, 1536, bits, table)
    ids = np.array([0, 255, 7, 7, 128], np.uint32)
    scales, biases = (np.repeat(v.astype(np.float64), 64, axis=1)[ids] for v in w.values())
    exact = (w.codes[ids] * scales + biases)
    eps = float(np.float32(1e-5))
    norm = exact / np.sqrt((exact**2).mean(-1, keepdims=True) + eps)
    cases = []
    for offset in (0, 1):
        handles = bench.matrix(w, offset)
        cases += [(value, bench.embed(ids, w, handles, value)) for value in (0, eps)]
    bench.run()
    for value, out in cases:
        got = bench.result(out, ids.size, w.k, "affine_embed")
        if not value:
            # fma rounds once to FP32, then the store rounds to BF16.
            np.testing.assert_array_equal(got, to_bf16(exact.astype(np.float32)))
            continue
        error = relative(from_bf16(got).astype(np.float64), norm)
        ideal = relative(from_bf16(to_bf16(norm)).astype(np.float64), norm)
        assert error < 1.01 * ideal, f"affine_embed {label(w)}: {error:.3e}, rounding {ideal:.3e}"
    return len(cases)


def check_packed_embedding(bench, w):
    ids = np.array([0, w.n - 1, 7, 7, 128], np.uint32)
    outs = [bench.embed(ids, w, bench.matrix(w, offset), 0) for offset in (0, 1)]
    bench.run()
    for out in outs:
        np.testing.assert_array_equal(bench.result(out, ids.size, w.k, "affine_embed"),
                                      to_bf16(w.weights[ids].astype(np.float32)),
                                      err_msg=f"affine_embed {label(w)}")
    return len(outs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", type=Path, default=ROOT / "build/stage_device.dylib")
    p.add_argument("--metallib", type=Path, default=ROOT / "build/stages.metallib")
    p.add_argument("--verbose", action="store_true", help="print the largest error of each format")
    a = p.parse_args()
    report, cases = {}, 0
    for table in (BF16, F16):
        for bits in (3, 4, 5, 6, 8):
            bench = Bench(a.host, a.metallib)
            try:
                # Glimmer's widths, then Gemma 4's, which are odd multiples
                # of 64 in places.
                for n, k in ((128, 512), (256, 6656), (640, 4096), (64, 19968),
                             (192, 704), (128, 2112), (64, 2816), (128, 3840), (64, 5376)):
                    w = Matrix(n, k, bits, table)
                    x, aligned = check_projection(bench, w, report)
                    del bench.d.graph[:]
                    bench.api.stage_truncate_ops(0)
                    cases += len(aligned)
                # Published shards place tensors at any byte.
                w = Matrix(128, 1024, bits, table)
                for offset in (1, 6):
                    check_projection(bench, w, report, offset)
                    cases += 1
                # Group sizes 32 and 128.
                for grp in (32, 128):
                    check_projection(bench, Matrix(128, 1024, bits, table, group=grp),
                                     report, group=grp)
                    cases += 1
                cases += check_same_bytes(bench, bits, table)
                gate, up = (Matrix(192, 1536, bits, table) for _ in range(2))
                gate.set(*(40 * v for v in gate.values()))  # drive the sigmoid through its range
                cases += check_swiglu(bench, gate, up) + check_embedding(bench, bits, table)
            finally:
                bench.close()
        # Non-uniform 4-bit LUT4 across group sizes 32, 64, 128.
        bench = Bench(a.host, a.metallib)
        try:
            for grp in (32, 64, 128):
                check_projection(bench, MatrixLut4(128, 1024, table, group=grp),
                                 report, offset=3 if grp == 64 else 0, group=grp)
                bench.d.graph.clear()
                bench.api.stage_truncate_ops(0)
                cases += 1
        finally:
            bench.close()
    for number, name in types():
        bench = Bench(a.host, a.metallib)
        try:
            for n, k, offset in ((128, 512, 0), (256, 6656, 1), (192, 5120, 0), (64, 19968, 3)):
                _, batches = check_projection(bench, Packed(bench.api, n, k, number), report, offset)
                cases += len(batches) + len(PACKED_WIDTHS)
                bench.d.graph.clear()
                bench.api.stage_truncate_ops(0)
            cases += check_swiglu(bench, *(Packed(bench.api, 192, 1536, number) for _ in range(2)))
            cases += check_packed_embedding(bench, Packed(bench.api, 256, 5120, number))
        finally:
            bench.close()
    if a.verbose:
        for (name, family), ratio in sorted(report.items()):
            print(f"{name:7} {family:6} at most {ratio:.3f} x the BF16 rounding error")
    print(f"affine kernels: {cases} cases at 3, 4, 5, 6, 8 bits and LUT4 with BF16 and F16 tables, "
          f"and {len(types())} packed types")


if __name__ == "__main__":
    main()
