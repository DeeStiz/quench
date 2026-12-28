"""The Gemma 4 decode kernels (src/gemma4_step.metal) on synthetic buffers (GPU).

    python tests/gemma4_step_test.py build/stage_device.dylib build/stages.metallib

Every kernel, for 4-bit and 8-bit weights at the shapes of the 12B and 31B, and
what E2B and E4B add in src/gemma4.metal: the inputs of each layer, queries that
read another layer's cache and a window of 512 positions:
  - against float64, with the error of the kernels it replaces as the yardstick;
  - verify blocks of 1 to 8 rows against one-row steps, bit for bit, including
    the residual and the caches they leave behind.
Run inside the GPU guard.
"""
import ctypes as ct
import sys

import numpy as np

from qwen35_rows_test import Device, Matrix, Signature, Weights, bf16, bf16_float
from qwen35_step_test import EPS, ROWS, Step, Test as Base, declare, dense, error, to_bf16

U32, F32 = ct.c_uint32, ct.c_float
# (name, H, FF, query heads, sliding and full key/value heads, window)
MODELS = [("12b", 3840, 15360, 16, 8, 1, 1024), ("31b", 5376, 21504, 32, 16, 4, 1024),
          ("e2b", 1536, 12288, 8, 1, 1, 512), ("e4b", 2560, 10240, 8, 2, 2, 512)]


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def bits(x):
    return int(np.float32(x).view(np.uint32))


class Test(Base):
    def __init__(self, dev):
        super().__init__(dev)
        self.names, self.failures = {}, []
        P, S, L = ct.c_void_p, ct.POINTER(Step), self.lib
        for name, args in {
                "gemma4_step_out": [P, U32, Matrix] + [U32] * 5 + [ct.c_int],
                "gemma4_step_join": [P, S] + [U32] * 5,
                "gemma4_step_geglu": [P, S, Matrix, Matrix, U32, U32],
                "gemma4_step_heads": [P] + [U32] * 10 + [ct.c_int, U32, U32, U32, F32],
                "gemma4_step_attention": [P] + [U32] * 7 + [ct.c_int, U32, U32, U32, U32],
                "qd_emit": [P, ct.c_char_p, ct.POINTER(U32), U32, ct.POINTER(U32), U32, U32, U32,
                            U32, U32]}.items():
            fn = getattr(L, name)
            fn.argtypes, fn.restype = args, None
        # src/gemma4.c registers these when it opens a model.
        self.table = (Signature * 12)(
            Signature(b"gemma_residual", 3, 1, 0), Signature(b"gemma_geglu", 2, 1, 0),
            Signature(b"gemma_norm", 3, 4, 0), Signature(b"gemma_global_gqa_parts", 4, 8, 0),
            Signature(b"gemma_global_merge", 2, 2, 0), Signature(b"gemma_local_gqa_parts", 4, 8, 0),
            Signature(b"gemma_local_merge", 2, 2, 0), Signature(b"gemma_layer_inputs", 3, 1, 0),
            Signature(b"gemma_input_glu", 2, 1, 0), Signature(b"gemma_attention_w512", 5, 8, 0),
            Signature(b"gemma_local_gqa_parts_w512", 4, 8, 0),
            Signature(b"gemma_local_prefill_w512", 5, 8, 0))
        L.qd_register_signatures.argtypes = [ct.POINTER(Signature), U32]
        assert L.gemma4_step_register() == 0
        assert L.qd_register_signatures(self.table, len(self.table)) == 0

    # Every failure is reported, not only the first.
    def check(self, ok, what):
        self.checks += 1
        if not ok:
            self.failures.append(what)
            print(f"FAILED {what}", flush=True)

    def same(self, what, a, b):
        self.check(np.array_equal(a, b), f"{what}: {np.mean(a != b):.4%} of the values differ")

    def judge(self, what, new, old, limit):
        """old: the error of the replaced kernels, None where none is measured."""
        print(f"{what}: {new:.6f}" + ("" if old is None else f" (before {old:.6f})"), flush=True)
        self.check(new <= max(limit, 1.05 * (old or 0)), f"{what}: error {new:.6f}, limit {limit}")
        # A yardstick that is far off would let anything pass.
        self.check(old is None or old <= 4 * limit, f"{what}: the replaced kernels are off by {old}")

    def emit(self, g, kernel, buffers, params, x, y, width=256):
        # The graph keeps the pointer, so the name must outlive this call.
        kernel = self.names.setdefault(kernel, kernel.encode())
        b, p = (U32 * len(buffers))(*buffers), (U32 * len(params))(*params)
        self.lib.qd_emit(g, kernel, b, len(b), p, len(p), x, y, 1, width)

    def vector(self, H):
        w = to_bf16(np.abs(self.rng.standard_normal(H)).astype(np.float32) + 0.2)
        return self.dev.buffer(w), bf16_float(w).astype(np.float64)

    # ---- Projections -----------------------------------------------------------
    def out(self, K, H, width, group):
        d, L = self.dev, self.lib
        tag = f"out {K}x{H} q{width}"
        w = Weights(d, self.rng, H, K, width, group)
        x = d.buffer(bf16(self.rng, (ROWS, K)))
        single = [d.buffer(row) for row in d.read(x, np.uint16).reshape(ROWS, K)]
        outputs = [(H, np.uint16), (H // 16, np.float32)]
        whole = Step(H=H, rows=ROWS, verify=1)
        ones = [Step(H=H, rows=1, verify=0) for _ in range(ROWS)]
        y, squares = self.blocks(tag, whole, ones, outputs, lambda g, s, o, r: L.gemma4_step_out(
            g, x if r is None else single[r], w.matrix(), o[0], o[1], K, H, s.rows, s.verify))
        want = self.f(x, ROWS, K) @ dense(d, w, H, K).T
        old = self.half(ROWS, H)
        d.run(lambda g: L.qd_matrix_range(g, x, w.matrix(), old, K, H, ROWS, 0, H, 0))
        self.judge(tag, error(bf16_float(y), want), error(self.f(old, ROWS, H), want), 0.0025)
        exact = np.sum(bf16_float(y).astype(np.float64).reshape(ROWS, -1, 16) ** 2, 2)
        self.check(np.max(np.abs(squares / exact - 1)) < 1e-6, f"{tag}: squares")

    def geglu(self, H, FF, width, group):
        d, L = self.dev, self.lib
        tag = f"geglu {H}x{FF} q{width}"
        whole, ones, N, old_in, _ = self.normed(H)
        gate, up = (Weights(d, self.rng, FF, H, width, group) for _ in range(2))
        y, = self.blocks(tag, whole, ones, [(FF, np.uint16)],
                         lambda g, s, o, r: L.gemma4_step_geglu(
                             g, ct.byref(s), gate.matrix(), up.matrix(), o[0], FF))
        want = gelu(N @ dense(d, gate, FF, H).T) * (N @ dense(d, up, FF, H).T)
        a, b = self.half(ROWS, FF), self.half(ROWS, FF)

        def old(g):
            L.qd_matrix_range(g, old_in, gate.matrix(), a, H, FF, ROWS, 0, FF, 0)
            L.qd_matrix_range(g, old_in, up.matrix(), b, H, FF, ROWS, 0, FF, 0)
            self.emit(g, "gemma_geglu", [a, b], [ROWS * FF], ROWS * FF // 256, 1)
        d.run(old)
        self.judge(tag, error(bf16_float(y), want), error(self.f(a, ROWS, FF), want), 0.004)

    def tails(self):
        """Gate values far outside tanh's range stay finite."""
        d, L, H = self.dev, self.lib, 64
        x = np.full((1, H), 200, np.float32)
        x[0, ::2] = -200
        s = Step(d.buffer(to_bf16(x)), d.buffer(to_bf16(x)),
                 d.buffer(np.full(H // 16, 16, np.float32)), H, 1, 0, EPS, 0)
        w = Weights(d, self.rng, 16, H, 8, 64)
        y = self.half(16)
        d.run(lambda g: L.gemma4_step_geglu(g, ct.byref(s), w.matrix(), w.matrix(), y, 16))
        got = self.f(y, 16)
        self.check(np.isfinite(got).all(), f"geglu tails: {got}")

    # ---- Norm, residual add, next norm --------------------------------------------
    def join(self, H):
        d, L = self.dev, self.lib
        X = bf16(self.rng, (ROWS, H), 3.0)
        U = bf16(self.rng, (ROWS, H), 40.0)
        u, single = d.buffer(U), [d.buffer(row) for row in U]
        squares = np.sum(bf16_float(U).reshape(ROWS, -1, 16) ** 2, 2, dtype=np.float32)
        sq, sq_single = d.buffer(squares), [d.buffer(row) for row in squares]
        (post, wp), (following, wn) = self.vector(H), self.vector(H)
        factor = to_bf16(np.array([0.37] * 8, np.float32))
        scale, k = d.buffer(factor), float(bf16_float(factor)[0])
        types = (np.uint16, np.uint16, np.float32)
        for use in (0, scale):
            tag = f"join {H}" + (" scaled" if use else "")

            def run(x, r, rows):
                o = [d.buffer(x), self.half(rows, H), d.buffer(nbytes=rows * H // 16 * 4)]
                s = Step(*o, H, rows, 0, EPS, rows > 1)
                d.run(lambda g: L.gemma4_step_join(
                    g, ct.byref(s), u if r is None else single[r], sq if r is None else sq_single[r],
                    post, use, following))
                return [d.read(h, t).reshape(rows, -1) for h, t in zip(o, types)]
            one = [run(X[r], r, 1) for r in range(ROWS)]
            for rows in (2, 3, 5, 8):
                got = run(X[:rows], None, rows)
                for r in range(rows):
                    for a, b in zip(got, one[r]):
                        self.same(f"{tag}: row {r} of {rows}", a[r], b[0])
            h, scaled, sums = got
            x64, u64 = bf16_float(X).astype(np.float64), bf16_float(U).astype(np.float64)
            rms = np.sqrt(np.mean(u64 ** 2, 1, keepdims=True) + EPS)
            want = (x64 + u64 / rms * wp) * (k if use else 1)
            old, tmp = d.buffer(X), self.half(ROWS, H)

            def replaced(g):
                self.emit(g, "gemma_norm", [u, post, tmp], [H, 1, 0, 0, 0], 1, ROWS)
                self.emit(g, "gemma_residual", [old, tmp, scale], [ROWS * H, int(use != 0)],
                          ROWS * H // 256, 1)
            d.run(replaced)
            self.judge(tag, error(bf16_float(h), want), error(self.f(old, ROWS, H), want), 0.0025)
            v = bf16_float(h)
            self.same(f"{tag}: weighted rows", scaled, to_bf16(v * wn.astype(np.float32)))
            exact = np.sum(v.astype(np.float64).reshape(ROWS, -1, 16) ** 2, 2)
            self.check(np.max(np.abs(sums / exact - 1)) < 1e-6, f"{tag}: squares")

    # ---- Attention --------------------------------------------------------------------
    def heads(self, n, kvh, full, pos, slots):
        d, L = self.dev, self.lib
        D = 512 if full else 256
        tag = f"heads {n}/{kvh} at {pos} of {slots}" + (" full" if full else "")
        Q, K = bf16(self.rng, (ROWS, n * D), 5.0), bf16(self.rng, (ROWS, kvh * D), 5.0)
        V = K if full else bf16(self.rng, (ROWS, kvh * D), 5.0)
        (qn, wq), (kn, wk) = self.vector(D), self.vector(D)

        def run(first, rows, caches):
            q, k = d.buffer(Q[first:first + rows]), d.buffer(K[first:first + rows])
            v = k if full else d.buffer(V[first:first + rows])
            out = self.half(rows, n * D)
            d.run(lambda g: L.gemma4_step_heads(g, q, k, v, qn, kn, out, *caches, n, kvh, full,
                                                pos + first, slots, rows, EPS))
            return d.read(out, np.uint16).reshape(rows, -1)
        fresh = lambda: [d.buffer(np.full(slots * kvh * D, 0x7E7E, np.uint16)) for _ in range(2)]
        one = fresh()
        rows1 = np.concatenate([run(r, 1, one) for r in range(ROWS)])
        block = fresh()
        rows8 = run(0, ROWS, block)
        self.same(f"{tag}: queries", rows1, rows8)
        for name, a, b in zip(("keys", "values"), one, block):
            self.same(f"{tag}: {name}", d.read(a, np.uint16), d.read(b, np.uint16))

        def normed(x, w):
            x = bf16_float(x).astype(np.float64).reshape(ROWS, -1, D)
            return x / np.sqrt(np.mean(x ** 2, -1, keepdims=True) + EPS) * w

        def turned(x):
            turn = 64 if full else 128
            i = np.arange(turn)
            angle = (pos + np.arange(ROWS))[:, None] * (1e6 if full else 1e4) ** (-2.0 * i / D)
            c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
            a, b = x[..., i].copy(), x[..., i + D // 2].copy()
            x[..., i], x[..., i + D // 2] = a * c - b * s, a * s + b * c
            return x
        # A layer that reads another one's cache turns its queries the same way.
        q, alone = d.buffer(Q), self.half(ROWS, n * D)
        d.run(lambda g: L.gemma4_step_heads(g, q, 0, 0, qn, 0, alone, 0, 0, n, kvh, full, pos,
                                            slots, ROWS, EPS))
        self.same(f"{tag}: queries alone", d.read(alone, np.uint16).reshape(ROWS, -1), rows8)
        at = (pos + np.arange(ROWS)) % slots
        cached = [self.f(h, slots, kvh, D)[at] for h in block]
        old = [self.half(ROWS, m * D) for m in (n, kvh, kvh)]
        q, k, v = d.buffer(Q), d.buffer(K), d.buffer(V)

        def replaced(g):
            for x, w, o, m, bare in ((q, qn, old[0], n, 0), (k, kn, old[1], kvh, 0),
                                     (v, kn, old[2], kvh, 1)):
                self.emit(g, "gemma_norm", [x, w, o], [D, m, 1 - bare, bare, pos], m, ROWS)
        d.run(replaced)
        for name, got, want, o, m in (
                ("queries", bf16_float(rows8), turned(normed(Q, wq)), old[0], n),
                ("keys", cached[0], turned(normed(K, wk)), old[1], kvh),
                ("values", cached[1], normed(V, 1.0), old[2], kvh)):
            self.judge(f"{tag}: {name}", error(got, want), error(self.f(o, ROWS, m * D), want),
                       0.0035)

    def attention(self, n, kvh, full, pos, slots, window):
        d, L = self.dev, self.lib
        D, group = 512 if full else 256, n // kvh
        tag = f"attention {n}/{kvh} at {pos}" + (" full" if full else "")
        Q = bf16(self.rng, (ROWS, n * D), 0.12)
        # The row at position t sits in slot t % slots; no other row is read.
        K, V = np.full((2, slots, kvh, D), 0x7FC0, np.uint16)
        t = np.arange(max(0, pos + ROWS - slots), pos + ROWS)
        K[t % slots], V[t % slots] = (bf16(self.rng, (len(t), kvh, D)) for _ in range(2))
        k, v = d.buffer(K), d.buffer(V)
        parts = d.buffer(nbytes=ROWS * n * 64 * 514 * 4)

        def run(first, rows):
            q, out = d.buffer(Q[first:first + rows]), self.half(rows, n * D)
            d.run(lambda g: L.gemma4_step_attention(g, q, k, v, parts, out, n, kvh, full,
                                                    window, pos + first, slots, rows))
            return d.read(out, np.uint16).reshape(rows, -1)
        one = np.concatenate([run(r, 1) for r in range(ROWS)])
        for rows in (2, 5, 8):
            self.same(f"{tag}: {rows} rows", run(0, rows), one[:rows])
        want = np.empty((ROWS, n, D))
        for r in range(ROWS):
            end = pos + r + 1
            seen = np.arange(0 if full else max(0, end - window), end) % slots
            for h in range(n):
                keys, values = (bf16_float(a[seen, h // group]).astype(np.float64) for a in (K, V))
                s = keys @ bf16_float(Q[r, h * D:(h + 1) * D]).astype(np.float64)
                p = np.exp(s - s.max())
                want[r, h] = p @ values / p.sum()
        self.judge(tag, error(bf16_float(one), want), None, 0.004)
        if full or window != 512:
            return
        # The kernels of prompt chunks, which see the same window.
        q, out, ends = d.buffer(Q), self.half(ROWS, n * D), d.buffer(np.zeros(ROWS, np.uint32))
        d.run(lambda g: self.emit(g, "gemma_attention_w512", [q, k, v, out, ends],
                                  [D, kvh, pos, slots, n], n, ROWS))
        self.judge(f"{tag}: short chunk", error(self.f(out, ROWS, n * D).reshape(want.shape), want),
                   None, 0.004)
        padded = np.concatenate([Q, np.zeros_like(Q)])
        q, out = d.buffer(padded), self.half(16, n * D)
        d.run(lambda g: self.emit(g, "gemma_local_prefill_w512", [q, k, v, out, ends],
                                  [pos, ROWS, slots, n, kvh], n, 1, D // 4))
        self.judge(f"{tag}: chunk", error(self.f(out, 16, n * D)[:ROWS].reshape(want.shape), want),
                   None, 0.004)

    # ---- Per-layer inputs -------------------------------------------------------------
    def inputs(self, H, layers):
        d, tag = self.dev, f"inputs of {layers} layers"
        width = layers * 256
        projected, table = bf16(self.rng, (ROWS, width), 6.0), bf16(self.rng, (ROWS, width), 0.1)
        w, w64 = self.vector(256)
        y, t = d.buffer(projected), d.buffer(table)
        scale = np.float32(H ** -0.5)
        d.run(lambda g: self.emit(g, "gemma_layer_inputs", [y, t, w],
                                  [layers, bits(scale), bits(1e-6)], layers, ROWS))
        x = bf16_float(projected).astype(np.float64).reshape(ROWS, layers, 256) * H ** -0.5
        x = x / np.sqrt(np.mean(x ** 2, -1, keepdims=True) + 1e-6) * w64
        want = (x + 16 * bf16_float(table).reshape(x.shape)) * 0.5 ** 0.5
        got = self.f(y, ROWS, width)
        self.judge(tag, error(got.reshape(x.shape), want), None, 0.0025)
        for layer in (0, layers // 2, layers - 1):
            gate = bf16(self.rng, (ROWS, 256), 1.5)
            act = d.buffer(gate)
            d.run(lambda g: self.emit(g, "gemma_input_glu", [act, y], [layers, layer], ROWS, 1))
            exact = gelu(bf16_float(gate).astype(np.float64)) * got.reshape(x.shape)[:, layer]
            self.judge(f"{tag}: GLU of layer {layer}", error(self.f(act, ROWS, 256), exact), None,
                       0.004)

    # ---- MoE prep & join (26B-A4B fused decode step) ----------------------------------
    def moe_step(self, H):
        d = self.dev
        X = bf16(self.rng, (ROWS, H), 3.0)
        H1 = bf16(self.rng, (ROWS, H), 25.0)
        H2 = bf16(self.rng, (ROWS, H), 18.0)
        sq_x = np.sum(bf16_float(X).reshape(ROWS, -1, 16) ** 2, 2, dtype=np.float32)
        sq_1 = np.sum(bf16_float(H1).reshape(ROWS, -1, 16) ** 2, 2, dtype=np.float32)
        (r_scale, wr), (pre2, wp2) = self.vector(H), self.vector(H)
        (post1, w1), (post2, w2) = self.vector(H), self.vector(H)
        (post_ff, wff), (following, wn) = self.vector(H), self.vector(H)
        factor = to_bf16(np.array([0.42] * 8, np.float32))
        scalar, k = d.buffer(factor), float(bf16_float(factor)[0])
        inv_sqrt_h = float(bf16_float(to_bf16(np.array([H ** -0.5], np.float32)))[0])

        def run_prep(rows):
            xb, sqb = d.buffer(X[:rows]), d.buffer(sq_x[:rows])
            r_in, h2_in = self.half(rows, H), self.half(rows, H)
            d.run(lambda g: self.emit(
                g, "gemma_step_moe_prep", [xb, sqb, r_scale, pre2, r_in, h2_in],
                [H, bits(inv_sqrt_h), bits(EPS)], H // 32, rows, 32))
            return [d.read(h, np.uint16).reshape(rows, H) for h in (r_in, h2_in)]

        one_p = [run_prep(1)]
        for r in range(1, ROWS):
            xb, sqb = d.buffer(X[r:r + 1]), d.buffer(sq_x[r:r + 1])
            r_in, h2_in = self.half(1, H), self.half(1, H)
            d.run(lambda g: self.emit(
                g, "gemma_step_moe_prep", [xb, sqb, r_scale, pre2, r_in, h2_in],
                [H, bits(inv_sqrt_h), bits(EPS)], H // 32, 1, 32))
            one_p.append([d.read(h, np.uint16).reshape(1, H) for h in (r_in, h2_in)])
        got_p = run_prep(ROWS)
        for r in range(ROWS):
            self.same(f"moe_prep {H}: r_in row {r}", got_p[0][r], one_p[r][0][0])
            self.same(f"moe_prep {H}: h2_in row {r}", got_p[1][r], one_p[r][1][0])
        x64 = bf16_float(X).astype(np.float64)
        rms_x = np.sqrt(np.mean(x64 ** 2, 1, keepdims=True) + EPS)
        self.judge(f"moe_prep {H}: r_in", error(bf16_float(got_p[0]), x64 / rms_x * wr * inv_sqrt_h),
                   None, 0.0025)
        self.judge(f"moe_prep {H}: h2_in", error(bf16_float(got_p[1]), x64 / rms_x * wp2),
                   None, 0.0025)

        def run_join(rows, start=0):
            xb = d.buffer(X[start:start + rows])
            h1b, sq1b = d.buffer(H1[start:start + rows]), d.buffer(sq_1[start:start + rows])
            h2b = d.buffer(H2[start:start + rows])
            scaled, sq_out = self.half(rows, H), d.buffer(nbytes=rows * H // 16 * 4)
            d.run(lambda g: self.emit(
                g, "gemma_step_join_moe",
                [h1b, sq1b, h2b, post1, post2, post_ff, scalar, following, xb, scaled, sq_out],
                [H, bits(EPS)], 1, rows, 256))
            return (d.read(xb, np.uint16).reshape(rows, H),
                    d.read(scaled, np.uint16).reshape(rows, H),
                    d.read(sq_out, np.float32).reshape(rows, H // 16))

        one_j = [run_join(1, r) for r in range(ROWS)]
        got_j = run_join(ROWS, 0)
        for r in range(ROWS):
            for a, b in zip(got_j, one_j[r]):
                self.same(f"moe_join {H}: row {r}", a[r], b[0])
        h1_64, h2_64 = bf16_float(H1).astype(np.float64), bf16_float(H2).astype(np.float64)
        n1 = h1_64 / np.sqrt(np.mean(h1_64 ** 2, 1, keepdims=True) + EPS) * w1
        n2 = h2_64 / np.sqrt(np.mean(h2_64 ** 2, 1, keepdims=True) + EPS) * w2
        s = n1 + n2
        want = (x64 + s / np.sqrt(np.mean(s ** 2, 1, keepdims=True) + EPS) * wff) * k
        self.judge(f"moe_join {H}: x", error(bf16_float(got_j[0]), want), None, 0.004)
        v = bf16_float(got_j[0])
        self.same(f"moe_join {H}: scaled", got_j[1], to_bf16(v * wn.astype(np.float32)))
        exact_sq = np.sum(v.astype(np.float64).reshape(ROWS, -1, 16) ** 2, 2)
        self.check(np.max(np.abs(got_j[2] / exact_sq - 1)) < 1e-6, f"moe_join {H}: squares")


def main():
    dev = Device(sys.argv[1], sys.argv[2])
    declare(dev.lib)
    t = Test(dev)
    for name, H, FF, n, local, full, window in MODELS:
        slots = window + 511
        widths = (3, 4, 5, 6, 8) if name == "e4b" else (4, 8) if name == "12b" else (4,)
        for width in widths:
            for K in (n * 256, n * 512, FF):
                t.out(K, H, width, 64)
            t.geglu(H, FF, width, 64)
        t.join(H)
        t.heads(n, local, 0, 5, 64)
        t.heads(n, local, 0, 2 * slots - 3, slots)  # wraps inside the block
        t.heads(n, full, 1, 5, 64)
        t.heads(n, full, 1, 40000, 40064)
        for pos in (0, 9, 700, 3000):
            t.attention(n, local, 0, pos, slots, window)
        for pos in (0, 9, 700):
            t.attention(n, full, 1, pos, 1024, window)
        if window == 512:
            layers = 35 if name == "e2b" else 42
            t.out(H, layers * 256, 4, 64)
            t.out(H, 256, 4, 64)
            t.out(256, H, 4, 64)
            t.inputs(H, layers)
    t.moe_step(2816)
    t.tails()
    print(f"gemma4 decode kernels: {t.checks - len(t.failures)} of {t.checks} checks passed")
    return bool(t.failures)


if __name__ == "__main__":
    raise SystemExit(main())
