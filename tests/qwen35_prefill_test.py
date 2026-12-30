"""Qwen3.5 prefill kernels against float64 and the row kernels (GPU, synthetic).

    python tests/qwen35_prefill_test.py build/stage_device.dylib build/stages.metallib

affine_staged_rows_q4/q8, their GLU forms and q35_attention_prefill round
differently from the row kernels, so each is held to the float64 result with
the row kernel's own error as the yardstick: at most RATIO times it plus one
BF16 step. Rows past the chunk and columns outside the output range must stay
untouched, and unwritten cache rows (filled with NaN) must never be used.
GatedDeltaNet must match the original convolution and recurrence bit for bit,
including the state that the next chunk reads.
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


def gdn_prefill(dev):
    L, rng = dev.lib, np.random.default_rng(35)
    L.qd_op_conv_silu.argtypes = [ct.c_void_p] + [U32] * 8
    L.qd_op_gdn_recur.argtypes = [ct.c_void_p] + [U32] * 13 + [ct.c_float]
    L.qd_op_conv_silu.restype = L.qd_op_gdn_recur.restype = None
    L.qd_op_gdn_prefill.argtypes = [ct.c_void_p] + [U32] * 16 + [ct.c_float]
    L.qd_op_gdn_prefill.restype = ct.c_int
    D, eps, failed = 128, 1e-6, 0
    # With 33 value heads one SIMD lane must prepare a second pair of gates.
    # Hv >= 24 exercises q35_gdn_prefill_4 (8 rows/SG, 4 lanes/row); rows=8 tests the lowered floor.
    for rows, Hk, Hv, tiled in ((8, 3, 9, False), (8, 16, 32, True), (64, 3, 9, False),
                                (65, 3, 9, True), (95, 1, 1, False), (257, 2, 6, True),
                                (2048, 16, 32, False), (97, 3, 33, False), (65, 16, 48, False),
                                (257, 16, 48, True)):
        case = f"GatedDeltaNet heads={Hk}/{Hv} rows={rows} tiled={tiled}"
        heads = Hk | (1 << 31 if tiled else 0)
        C = (2 * Hk + Hv) * D
        qkv = bf16(rng, rows * C)
        taps = dev.buffer(bf16(rng, C * 4, 0.5))
        a, b = (dev.buffer(bf16(rng, rows * Hv)) for _ in range(2))
        a_log = dev.buffer(rng.uniform(-3, 1, Hv).astype(np.float32))
        bias = dev.buffer(bf16(rng, Hv))
        window = bf16(rng, 3 * C)
        state = rng.normal(0, 0.3, Hv * D * D).astype(np.float32)

        # Guard the entire unused part of a 32-row convolution tile, including
        # on the QKV input that becomes scratch for the two FP32 gates.
        guard = C * max(1, -rows % 32)

        def guarded(data):
            return dev.buffer(np.pad(data.view(np.uint16), (0, guard), constant_values=CANARY))

        def run(fast):
            x, w, s = guarded(qkv), guarded(window), guarded(state)
            conv = guarded(np.zeros(rows * C, np.uint16))
            y = guarded(np.full(rows * Hv * D, 0x7FC0 if fast else 0, np.uint16))

            def emit(g):
                if fast:
                    assert L.qd_op_gdn_prefill(g, x, taps, w, conv, a, b, a_log, bias, s, y,
                                               rows, heads, Hv, D, D, 4, eps) == 0
                else:
                    L.qd_op_conv_silu(g, x, taps, w, conv, rows, C, 4, C)
                    L.qd_op_gdn_recur(g, conv, a, b, a_log, bias, s, y, rows, heads, Hv, D, D, C, eps)

            dev.run(emit)
            out = {}
            for name, handle in (("qkv", x), ("conv", conv), ("window", w), ("state", s), ("y", y)):
                bits = dev.read(handle, np.uint16)
                assert (bits[-guard:] == CANARY).all(), (case, fast, name, "overrun")
                if name in ("window", "state", "y"):
                    out[name] = bits[:-guard].view(np.uint32 if name == "state" else np.uint16)
            return out

        ref, got = run(False), run(True)
        mismatches = {name: int(np.count_nonzero(got[name] != ref[name])) for name in ref}
        ok = not any(mismatches.values())
        failed += not ok
        print(json.dumps({"case": case, "mismatches": mismatches, "pass": ok}))
    return failed


def main():
    dev = Device(sys.argv[1], sys.argv[2])
    L, rng, failed = dev.lib, np.random.default_rng(7), 0
    L.qd_matrix_staged.argtypes = [ct.c_void_p, U32, Matrix] + [U32] * 6
    L.qd_glu_staged.argtypes = [ct.c_void_p, U32, Matrix, Matrix] + [U32] * 4
    L.qd_op_swiglu.argtypes = [ct.c_void_p] + [U32] * 4
    L.qd_op_attention.argtypes = [ct.c_void_p] + [U32] * 10 + [ct.c_float, U32]
    L.qd_op_attention_prefill.argtypes = [ct.c_void_p] + [U32] * 10 + [ct.c_float]
    L.qd_op_attention.restype = L.qd_op_swiglu.restype = None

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
            dev.run(emit(L.qd_matrix_staged, x, W.matrix(), y, K, N, M, stride, col))
            grid = dev.read(y, np.uint16).reshape(M + 2, stride)
            clean = grid.copy()
            clean[:M, col:col + N] = CANARY
            r = dev.buffer(nbytes=M * N * 2)
            dev.run(lambda g: L.qd_matrix_range(g, x, W.matrix(), r, K, N, M, 0, N, 0))
            want = fx @ w.T
            report(f"q{bits} g{group} {K}x{N} M={M}", errors(grid[:M, col:col + N], want),
                   errors(dev.read(r, np.uint16), want), (clean == CANARY).all())
            # GLU against the two row projections and q35_swiglu.
            y = dev.buffer(np.full((M + 2) * N, CANARY, np.uint16))
            dev.run(emit(L.qd_glu_staged, x, W.matrix(), U.matrix(), y, K, N, M))
            got = dev.read(y, np.uint16)
            r2, act = dev.buffer(nbytes=M * N * 2), dev.buffer(nbytes=M * N * 2)
            dev.run(lambda g: L.qd_matrix_range(g, x, U.matrix(), r2, K, N, M, 0, N, 0))
            dev.run(lambda g: L.qd_op_swiglu(g, r, r2, act, M * N))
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
        dev.run(emit(L.qd_op_attention_prefill, qb, kb, vb, a, *args))
        dev.run(lambda g: L.qd_op_attention(g, qb, kb, vb, b, *args, 0))
        got = dev.read(a, np.uint16)
        report(f"attention heads={heads}/{kvh} pos0={pos0} rows={rows}", errors(got[:n], want),
               errors(dev.read(b, np.uint16), want), (got[n:] == CANARY).all())

    # Nothing is emitted for shapes the kernels do not take.
    g = ct.byref(dev.graph)
    dev.graph.count = 0
    for M, K, N, bits in ((15, 1024, 64, 4), (64, 1056, 64, 4), (64, 1024, 48, 4), (64, 1024, 64, 0)):
        m = Matrix(1, 1, 1, bits, 64)
        assert L.qd_matrix_staged(g, 1, m, 1, K, N, M, N, 0) == -1
        assert L.qd_glu_staged(g, 1, m, m, 1, K, N, M) == -1
    assert L.qd_op_attention_prefill(g, 1, 1, 1, 1, 0, 15, 64, 8, 2, 256, 1.0) == -1
    assert L.qd_op_attention_prefill(g, 1, 1, 1, 1, 0, 64, 64, 8, 2, 128, 1.0) == -1
    assert dev.graph.count == 0
    failed += gdn_prefill(dev)
    print("failed", failed)
    return failed != 0


if __name__ == "__main__":
    raise SystemExit(main())
