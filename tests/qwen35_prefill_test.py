"""Matrix-unit prefill kernels of Qwen3.5 against float64 (GPU, synthetic).

    python tests/qwen35_prefill_test.py build/stage_device.dylib build/stages.metallib

affine_staged_rows_q4/q8, their GLU forms and q35_attention_prefill round
differently from the row kernels, so each is held to the float64 result with
the row kernel's own error as the yardstick: at most RATIO times it plus one
BF16 step. Rows past the chunk and columns outside the output range must stay
untouched, and unwritten cache rows (filled with NaN) must never be used.
Shapes that do not fit must emit nothing. Run inside the GPU guard.
"""
import ctypes as ct
import json
import sys

import numpy as np

from qwen35_rows_test import U32, Device, Matrix, Weights, bf16, bf16_float

RATIO, STEP = 1.5, 2.0 ** -8
CANARY = 0x4E4E


def dense(dev, W, N, K):
    words = dev.read(W.w, np.uint8)
    codes = words if W.bits == 8 else np.stack([words & 15, words >> 4], -1)
    codes = codes.reshape(N, K).astype(np.float64)
    s, b = (np.repeat(bf16_float(dev.read(h, np.uint16)).reshape(N, -1), W.group, 1)
            for h in (W.s, W.b))
    return codes * s + b


def errors(got, want):
    got, want = bf16_float(got).astype(np.float64).reshape(want.shape), want
    return float(np.abs(got - want).max() / np.abs(want).max())


def main():
    dev = Device(sys.argv[1], sys.argv[2])
    L, rng, failed = dev.lib, np.random.default_rng(7), 0
    L.q35_matrix_staged.argtypes = [ct.c_void_p, U32, Matrix] + [U32] * 6
    L.q35_glu_staged.argtypes = [ct.c_void_p, U32, Matrix, Matrix] + [U32] * 4
    L.q35_op_swiglu.argtypes = [ct.c_void_p] + [U32] * 4
    L.q35_op_attention.argtypes = [ct.c_void_p] + [U32] * 10 + [ct.c_float, U32]
    L.q35_op_attention_prefill.argtypes = [ct.c_void_p] + [U32] * 10 + [ct.c_float]
    L.q35_op_attention.restype = L.q35_op_swiglu.restype = None

    def report(case, ours, rows, ok=True):
        nonlocal failed
        ok = bool(ok and ours <= RATIO * rows + STEP)
        failed += not ok
        print(json.dumps({"case": case, "error": ours, "row_kernel_error": rows, "pass": ok}))

    def emit(f, *a):
        def run(g):
            assert f(g, *a) == 0
        return run

    for bits, group, K, N in ((4, 64, 1024, 3584), (4, 64, 2560, 1024), (4, 32, 1088, 192),
                              (8, 64, 1024, 320), (8, 128, 2560, 256)):
        W, U = Weights(dev, rng, N, K, bits, group), Weights(dev, rng, N, K, bits, group)
        w, u = dense(dev, W, N, K), dense(dev, U, N, K)
        for M in (16, 17, 31, 64, 65, 121):
            xs = bf16(rng, M * K, 0.05)
            fx = bf16_float(xs).astype(np.float64).reshape(M, K)
            x = dev.buffer(xs)
            stride, col = N + 96, 32
            y = dev.buffer(np.full((M + 2) * stride, CANARY, np.uint16))
            dev.run(emit(L.q35_matrix_staged, x, W.matrix(), y, K, N, M, stride, col))
            grid = dev.read(y, np.uint16).reshape(M + 2, stride)
            clean = grid.copy()
            clean[:M, col:col + N] = CANARY
            r = dev.buffer(nbytes=M * N * 2)
            dev.run(lambda g: L.q35_matrix_range(g, x, W.matrix(), r, K, N, M, 0, N, 0))
            want = fx @ w.T
            report(f"q{bits} g{group} {K}x{N} M={M}", errors(grid[:M, col:col + N], want),
                   errors(dev.read(r, np.uint16), want), (clean == CANARY).all())
            # GLU against the two row projections and q35_swiglu.
            y = dev.buffer(np.full((M + 2) * N, CANARY, np.uint16))
            dev.run(emit(L.q35_glu_staged, x, W.matrix(), U.matrix(), y, K, N, M))
            got = dev.read(y, np.uint16)
            r2, act = dev.buffer(nbytes=M * N * 2), dev.buffer(nbytes=M * N * 2)
            dev.run(lambda g: L.q35_matrix_range(g, x, U.matrix(), r2, K, N, M, 0, N, 0))
            dev.run(lambda g: L.q35_op_swiglu(g, r, r2, act, M * N))
            want = want / (1 + np.exp(-want)) * (fx @ u.T)
            report(f"q{bits} g{group} {K}x{N} M={M} glu", errors(got[:M * N], want),
                   errors(dev.read(act, np.uint16), want), (got[M * N:] == CANARY).all())

    D = 256
    for heads, kvh, pos0, rows, spare in ((8, 2, 0, 16, 0), (8, 2, 0, 65, 7), (16, 4, 37, 40, 3),
                                          (24, 4, 129, 200, 50), (16, 4, 1000, 17, 1)):
        total, scale = pos0 + rows, D ** -0.5
        cap = total + spare
        q = bf16(rng, rows * heads * D)
        kv = [bf16(rng, kvh * cap * D) for _ in range(2)]
        for c in kv:
            c.reshape(kvh, cap, D)[:, total:] = 0x7FC0  # NaN past the written rows
        Q = bf16_float(q).astype(np.float64).reshape(rows, heads, D)
        K, V = (bf16_float(c).astype(np.float64).reshape(kvh, cap, D)[:, :total] for c in kv)
        rep = heads // kvh
        s = np.einsum("rhd,hkd->rhk", Q, np.repeat(K, rep, 0)) * scale
        s[np.arange(total)[None, None, :] > (pos0 + np.arange(rows))[:, None, None]
          .repeat(heads, 1)] = -np.inf
        p = np.exp(s - s.max(-1, keepdims=True))
        want = np.einsum("rhk,hkd->rhd", p / p.sum(-1, keepdims=True), np.repeat(V, rep, 0))
        qb, kb, vb = (dev.buffer(a) for a in (q, *kv))
        n = rows * heads * D
        a, b = dev.buffer(np.full(n + 4096, CANARY, np.uint16)), dev.buffer(nbytes=n * 2)
        args = (pos0, rows, cap, heads, kvh, D, scale)
        dev.run(emit(L.q35_op_attention_prefill, qb, kb, vb, a, *args))
        dev.run(lambda g: L.q35_op_attention(g, qb, kb, vb, b, *args, 0))
        got = dev.read(a, np.uint16)
        report(f"attention heads={heads}/{kvh} pos0={pos0} rows={rows}", errors(got[:n], want),
               errors(dev.read(b, np.uint16), want), (got[n:] == CANARY).all())

    # Nothing is emitted for shapes the kernels do not take.
    g = ct.byref(dev.graph)
    dev.graph.count = 0
    for M, K, N, bits in ((15, 1024, 64, 4), (64, 1056, 64, 4), (64, 1024, 48, 4), (64, 1024, 64, 0)):
        m = Matrix(1, 1, 1, bits, 64)
        assert L.q35_matrix_staged(g, 1, m, 1, K, N, M, N, 0) == -1
        assert L.q35_glu_staged(g, 1, m, m, 1, K, N, M) == -1
    assert L.q35_op_attention_prefill(g, 1, 1, 1, 1, 0, 15, 64, 8, 2, 256, 1.0) == -1
    assert L.q35_op_attention_prefill(g, 1, 1, 1, 1, 0, 64, 64, 8, 2, 128, 1.0) == -1
    assert dev.graph.count == 0
    print("failed", failed)
    return failed != 0


if __name__ == "__main__":
    raise SystemExit(main())
