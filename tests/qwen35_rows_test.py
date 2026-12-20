"""Bit-identity of the many-row Qwen3.5 projection kernels (GPU).

    python tests/qwen35_rows_test.py build/stage_device.dylib build/stages.metallib [--bench OUT]

q35_matrix_rows (q35_affine_rows_q4/q8, q35_linear_rows) and
q35_matrix_project against the row kernels they replace in prefill
(q35_affine_linear through q35_matrix_range; quant_bf16_linear_small through
q35_op_linear; q35_linear_range for weight-row offsets and strided outputs):
every output bit-equal at M in {1, 2, 7, 8, 9, 15, 16, 17, 64, 1024} on
Qwen3.5 0.8B/4B, Sabi-Noema, Dust and NemoChonk shapes, for several group
sizes and ragged K, N and M, and a 1,024-row product equal to the same rows
projected in uneven chunks. With --bench, GPU times of both kernels go to OUT
(JSON lines). Run inside the GPU guard (or an exclusive GPU window).
"""
import ctypes as ct
import json
import sys

import numpy as np

U32 = ct.c_uint32


class Op(ct.Structure):
    _fields_ = [("kernel", ct.c_char_p), ("buffers", U32 * 15), ("params", U32 * 8),
                ("groups", U32 * 3), ("width", U32), ("count", ct.c_uint8)]


class Graph(ct.Structure):
    _fields_ = [("ops", ct.POINTER(Op)), ("count", U32), ("max", U32), ("failed", ct.c_int),
                ("error", ct.c_char_p), ("error_size", ct.c_size_t)]


class Signature(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("count", ct.c_uint8), ("writes", ct.c_uint16),
                ("byte_reads", ct.c_uint16)]


class Matrix(ct.Structure):
    _fields_ = [("weight", U32), ("scales", U32), ("biases", U32), ("bits", U32), ("group", U32)]


class Device:
    def __init__(self, dylib, metallib):
        lib = self.lib = ct.CDLL(dylib)
        lib.stage_open.argtypes = [ct.c_char_p]
        lib.stage_buffer.argtypes = [ct.c_size_t]
        lib.stage_data.argtypes = [ct.c_uint]
        lib.stage_data.restype = ct.c_void_p
        lib.stage_op_with_read_mask.argtypes = [ct.c_char_p, ct.POINTER(U32), U32, ct.POINTER(U32),
                                                U32, U32, U32, U32, U32]
        lib.stage_run_range.argtypes = [U32, U32]
        lib.stage_run_range.restype = ct.c_double
        lib.stage_truncate_ops.argtypes = [U32]
        lib.qd_lookup.argtypes = [ct.c_char_p]
        lib.qd_lookup.restype = ct.POINTER(Signature)
        lib.q35_matrix_range.argtypes = [ct.c_void_p, U32, Matrix, U32, U32, U32, U32, U32, U32, U32]
        lib.q35_matrix_project.argtypes = [ct.c_void_p, U32, Matrix, U32, U32, U32, U32, U32, U32,
                                           U32]
        lib.q35_op_linear.argtypes = [ct.c_void_p, U32, U32, U32, U32, U32, U32]
        lib.q35_matrix_rows.argtypes = [ct.c_void_p, U32, Matrix, U32, U32, U32, U32, U32, U32, U32]
        lib.q35_matrix_rows.restype = ct.c_int
        assert lib.q35_ops_register() == 0
        assert lib.stage_open(metallib.encode()) == 0, "cannot open Metal"
        self.ops = (Op * 64)()
        self.error = ct.create_string_buffer(256)
        self.graph = Graph(ct.cast(self.ops, ct.POINTER(Op)), 0, 64, 0,
                           ct.cast(self.error, ct.c_char_p), 256)
        self.sizes = {}

    def buffer(self, data=None, nbytes=None):
        data = None if data is None else np.ascontiguousarray(data)
        size = data.nbytes if data is not None else nbytes
        h = self.lib.stage_buffer(max(size, 16))
        assert h >= 0
        ct.memset(self.lib.stage_data(h), 0, max(size, 16))
        if data is not None:
            ct.memmove(self.lib.stage_data(h), data.ctypes.data, size)
        self.sizes[h] = size
        return h

    def fill(self, h, value=0):
        ct.memset(self.lib.stage_data(h), value, self.sizes[h])

    def read(self, h, dtype):
        n = self.sizes[h] // np.dtype(dtype).itemsize
        return np.ctypeslib.as_array(ct.cast(self.lib.stage_data(h), ct.POINTER(
            np.ctypeslib.as_ctypes_type(dtype))), shape=(n,)).copy()

    def run(self, emit, repeat=1):
        self.graph.count = 0
        self.graph.failed = 0
        emit(ct.byref(self.graph))
        assert not self.graph.failed, self.error.value
        kernels = [self.ops[i].kernel.decode() for i in range(self.graph.count)]
        best = None
        for _ in range(repeat):
            for i in range(self.graph.count):
                o = self.ops[i]
                sig = self.lib.qd_lookup(o.kernel)
                assert sig, o.kernel
                mask = ((1 << o.count) - 1) & ~sig.contents.writes
                assert self.lib.stage_op_with_read_mask(o.kernel, o.buffers, o.count, o.params,
                                                        o.groups[0], o.groups[1], o.groups[2],
                                                        o.width, mask) == 0, o.kernel
            seconds = self.lib.stage_run_range(0, self.graph.count)
            self.lib.stage_truncate_ops(0)
            assert seconds >= 0, "Metal dispatch failed"
            best = seconds if best is None else min(best, seconds)
        return kernels, best


def bf16(rng, shape, scale=1.0):
    x = (rng.standard_normal(shape) * scale).astype(np.float32)
    u = x.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_float(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


class Weights:
    def __init__(self, dev, rng, N, K, bits, group, extra_rows=0):
        rows = N + extra_rows
        self.rows, self.bits, self.group = rows, bits, group
        if bits:
            words = rng.integers(0, 2 ** 32, size=rows * K * bits // 32, dtype=np.uint64)
            self.w = dev.buffer(words.astype(np.uint32))
            self.s = dev.buffer(bf16(rng, rows * K // group, 0.02))
            self.b = dev.buffer(bf16(rng, rows * K // group, 0.02))
        else:
            self.w = dev.buffer(bf16(rng, rows * K, 0.05))
            self.s = self.b = self.w

    def matrix(self):
        return Matrix(self.w, self.s, self.b, self.bits, self.group)


MS = (1, 2, 7, 8, 9, 15, 16, 17, 64, 1024)
# (name, K, N, bits, group): Qwen3.5 projections (q/k/v/o, GatedDeltaNet
# qkv/z/a/b/out, MLP) and NemoChonk GDP/attention ones.
SHAPES = [("0.8b.gate", 1024, 3584, 4, 64), ("0.8b.down", 3584, 1024, 4, 64),
          ("4b.qkv", 2560, 8192, 4, 64), ("4b.a", 2560, 32, 4, 64), ("4b.k", 2560, 1024, 4, 64),
          ("4b.o", 4096, 2560, 4, 64), ("4b.gate", 2560, 9216, 4, 64), ("4b.down", 9216, 2560, 4, 64),
          ("sabi.q", 5120, 12288, 4, 64), ("sabi.b", 5120, 48, 4, 64),
          ("sabi.down", 17408, 5120, 4, 64), ("dust.gate", 4096, 12288, 0, 0),
          ("dust.down", 12288, 4096, 0, 0), ("dust.a", 4096, 32, 0, 0),
          ("nemochonk.q", 3072, 4096, 4, 64), ("nemochonk.beta", 3072, 72, 8, 64),
          ("nemochonk.wo", 4096, 3072, 8, 64)]


def reference(dev, x, W, y, K, N, M, w_row=0, y_row=0, y_col=0):
    L = dev.lib
    y_row = y_row or N
    if not W.bits and not w_row and y_row == N and not y_col:
        return dev.run(lambda g: L.q35_op_linear(g, x, W.w, y, K, N, M))
    return dev.run(lambda g: L.q35_matrix_range(g, x, W.matrix(), y, K, N, M, w_row, y_row, y_col))


def rows(dev, x, W, y, K, N, M, w_row=0, y_row=0, y_col=0):
    L = dev.lib
    y_row = y_row or N

    def emit(g):
        assert L.q35_matrix_rows(g, x, W.matrix(), y, K, N, M, w_row, y_row, y_col) == 0
    return dev.run(emit)


def check(results, failures, name, a, b, kernels):
    ok = bool((a == b).all())
    results.append({"case": name, "kernels": kernels, "equal": float((a == b).mean()), "pass": ok})
    if not ok:
        failures.append(name)


def projections(dev, rng, results, failures):
    L = dev.lib
    for name, K, N, bits, group in SHAPES:
        W = Weights(dev, rng, N, K, bits, group)
        xs = bf16(rng, 1024 * K)
        for M in MS:
            x = dev.buffer(xs[:M * K])
            ya, yb, yc = (dev.buffer(nbytes=M * N * 2) for _ in range(3))
            ka, _ = reference(dev, x, W, ya, K, N, M)
            kb, _ = rows(dev, x, W, yb, K, N, M)
            kc, _ = dev.run(lambda g: L.q35_matrix_project(g, x, W.matrix(), yc, K, N, M, 0, N, 0))
            a = dev.read(ya, np.uint16)
            check(results, failures, f"{name} M={M} rows", a, dev.read(yb, np.uint16), ka + kb)
            check(results, failures, f"{name} M={M} project", a, dev.read(yc, np.uint16), kc)
    # Group sizes, ragged K (a partial last 256-wide lane pass), N and M, a
    # weight-row offset and strided outputs.
    for bits, group, K, N, M, w_row, y_row, y_col in (
            (4, 32, 1088, 200, 37, 0, 0, 0), (4, 128, 1088, 200, 37, 0, 0, 0),
            (8, 32, 1088, 200, 37, 0, 0, 0), (8, 128, 2560, 1000, 100, 0, 0, 0),
            (0, 0, 1096, 200, 37, 0, 0, 0), (4, 64, 1024, 300, 21, 64, 1500, 100),
            (8, 64, 1024, 300, 64, 64, 1500, 1100), (0, 0, 1024, 300, 21, 64, 1500, 100)):
        y_row = y_row or N
        W = Weights(dev, rng, N, K, bits, group, extra_rows=w_row)
        x = dev.buffer(bf16(rng, M * K))
        ya, yb = dev.buffer(nbytes=M * y_row * 2), dev.buffer(nbytes=M * y_row * 2)
        ka, _ = reference(dev, x, W, ya, K, N, M, w_row, y_row, y_col)
        kb, _ = rows(dev, x, W, yb, K, N, M, w_row, y_row, y_col)
        check(results, failures, f"bits={bits} g={group} K={K} N={N} M={M} w_row={w_row} "
              f"y_row={y_row} y_col={y_col}", dev.read(ya, np.uint16), dev.read(yb, np.uint16),
              ka + kb)
    # Whole versus split: 1,024 rows at once and in uneven chunks.
    for name, K, N, bits, group in (SHAPES[6], SHAPES[11], SHAPES[15]):
        W = Weights(dev, rng, N, K, bits, group)
        xs = bf16(rng, 1024 * K)
        x, y = dev.buffer(xs), dev.buffer(nbytes=1024 * N * 2)
        dev.run(lambda g: L.q35_matrix_project(g, x, W.matrix(), y, K, N, 1024, 0, N, 0))
        whole = dev.read(y, np.uint16)
        parts, at = [], 0
        for n in (1, 7, 8, 9, 15, 16, 17, 64, 887):
            xc, yc = dev.buffer(xs[at * K:(at + n) * K]), dev.buffer(nbytes=n * N * 2)
            dev.run(lambda g: L.q35_matrix_project(g, xc, W.matrix(), yc, K, N, n, 0, N, 0))
            parts.append(dev.read(yc, np.uint16))
            at += n
        check(results, failures, f"{name} whole vs split", whole, np.concatenate(parts), [])


def bench(dev, rng, out):
    L = dev.lib
    log = open(out, "a")
    for name, K, N, bits, group in SHAPES:
        W = Weights(dev, rng, N, K, bits, group)
        for M in (8, 16, 1024):
            x, y = dev.buffer(bf16(rng, M * K)), dev.buffer(nbytes=M * N * 2)
            if not bits:
                _, base = dev.run(lambda g: L.q35_op_linear(g, x, W.w, y, K, N, M), repeat=5)
            else:
                _, base = dev.run(lambda g: L.q35_matrix_range(g, x, W.matrix(), y, K, N, M, 0, N,
                                                               0), repeat=5)

            def emit(g):
                L.q35_matrix_rows(g, x, W.matrix(), y, K, N, M, 0, N, 0)
            _, t = dev.run(emit, repeat=5)
            row = {"bench": "project", "shape": name, "bits": bits, "K": K, "N": N, "M": M,
                   "row_kernel_ms": round(base * 1e3, 4), "rows_kernel_ms": round(t * 1e3, 4)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)


def main():
    dev = Device(sys.argv[1], sys.argv[2])
    rng = np.random.default_rng(20261219)
    results, failures = [], []
    projections(dev, rng, results, failures)
    for r in results:
        print(json.dumps(r))
    print(json.dumps({"cases": len(results), "failures": failures}), flush=True)
    if "--bench" in sys.argv:
        bench(dev, rng, sys.argv[sys.argv.index("--bench") + 1])
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
