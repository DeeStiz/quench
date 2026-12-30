"""The Qwen3.5 decode kernels (src/step_ops.metal) on synthetic buffers (GPU).

    python tests/qwen35_step_test.py build/stage_device.dylib build/stages.metallib

Every kernel, for 4, 5, 6 and 8-bit and BF16 weights at Qwen3.5 0.8B, 4B and 27B
shapes, and the projections for every packed type of GGUF:
  - against float64, with the error of the kernels it replaces (the ones a
    one-row prefill chunk runs) as the yardstick;
  - verify blocks of 1 to 8 rows against one-row steps, bit for bit, including
    the state they leave behind.
Run inside the GPU guard.
"""
import ctypes as ct
import sys

import numpy as np

from ggml_experts_gpu_test import blocks_of, types
from image_positions import image_rows, pack
from qwen35_rows_test import Device, Matrix, Weights, bf16, bf16_float

U32, F32 = ct.c_uint32, ct.c_float
EPS = 1e-6
ROWS = 8
GGML = 64  # QD_TYPE_GGML
TILED = 0x80000000  # QD_TILED_HEADS


class Step(ct.Structure):
    _fields_ = [("x", U32), ("scaled", U32), ("squares", U32), ("H", U32), ("rows", U32),
                ("offset", U32), ("eps", F32), ("verify", ct.c_int), ("f16", ct.c_int),
                ("norm", U32), ("has_norm", ct.c_int)]


def to_bf16(x):
    """Nearest BF16 of a float32 array, ties to even, as Metal rounds."""
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def declare(lib):
    P, S = ct.c_void_p, ct.POINTER(Step)
    for name, args in {
            "qd_step_norm": [P, S, U32],
            "qd_step_project": [P, S, Matrix, U32, U32],
            "qd_step_head": [P, S, Matrix, U32, U32, ct.c_int],
            "qd_step_glu": [P, S, Matrix, Matrix, U32, U32],
            "qd_step_residual": [P, S, U32, Matrix, U32, ct.c_int, U32],
            "qd_step_conv": [P, S, Matrix, U32, U32, U32, U32, U32, U32],
            "qd_step_recur": [P] + [U32] * 12 + [F32, F32],
            "qd_step_heads": [P, S] + [U32] * 13 + [F32],
            "qd_step_attention": [P] + [U32] * 11 + [F32],
            "qd_op_rmsnorm": [P, U32, U32, U32, U32, F32] + [U32] * 7,
            "qd_op_rope": [P, U32, U32, U32, U32, U32, U32, F32, U32],
            "qd_op_mrope": [P, U32, U32, U32, U32, U32, F32, U32],
            "qd_op_attention": [P] + [U32] * 10 + [F32, U32],
            "qd_op_gate_mul": [P] + [U32] * 9,
            "qd_op_swiglu": [P, U32, U32, U32, U32],
            "qd_op_conv_silu": [P] + [U32] * 8,
            "qd_op_gdn_recur": [P] + [U32] * 13 + [F32],
            "qd_op_gated_rmsnorm": [P, U32, U32, U32, U32, U32, F32, U32, U32, U32],
            "qd_op_add_rmsnorm": [P] + [U32] * 8 + [F32, U32, U32]}.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, None
    lib.qd_step_record_bytes.argtypes = [U32, U32, U32]
    lib.qd_step_record_bytes.restype = ct.c_uint64
    assert lib.qd_step_register() == 0


class Packed:
    """N rows of K weights in random blocks of a packed type."""

    def __init__(self, dev, rng, N, K, bits):
        self.bits = bits
        blocks, self.values = blocks_of(rng, dev.lib, bits - GGML, N * K)
        self.w = dev.buffer(blocks)

    def matrix(self):
        return Matrix(self.w, self.w, self.w, self.bits, 0)


def weights(dev, rng, N, K, bits, group):
    return Packed(dev, rng, N, K, bits) if bits >= GGML else Weights(dev, rng, N, K, bits, group)


def name(bits):
    return dict(types())[bits - GGML] if bits >= GGML else f"q{bits}" if bits else "bf16"


def dense(dev, w, N, K):
    """A weight matrix as float64."""
    if w.bits >= GGML:
        return w.values.reshape(N, K).astype(np.float64)
    if not w.bits:
        return bf16_float(dev.read(w.w, np.uint16)).reshape(-1, K)[:N].astype(np.float64)
    stream = np.unpackbits(dev.read(w.w, np.uint8), bitorder="little").reshape(-1, w.bits)
    codes = np.packbits(stream, axis=1, bitorder="little").reshape(-1, K)[:N].astype(np.float64)
    groups = K // w.group
    s = bf16_float(dev.read(w.s, np.uint16)).reshape(-1, groups)[:N].astype(np.float64)
    b = bf16_float(dev.read(w.b, np.uint16)).reshape(-1, groups)[:N].astype(np.float64)
    return codes * np.repeat(s, w.group, 1) + np.repeat(b, w.group, 1)


def error(got, want):
    """Largest row's RMS error over the row's RMS."""
    got, want = got.reshape(len(want), -1).astype(np.float64), want.reshape(len(want), -1)
    return float(np.max(np.sqrt(np.mean((got - want) ** 2, 1) / np.mean(want ** 2, 1))))


def silu(x):
    return x / (1 + np.exp(-x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Test:
    def __init__(self, dev):
        self.dev, self.lib = dev, dev.lib
        self.rng = np.random.default_rng(35)
        self.checks = 0
        self.lines = []

    def f(self, h, *shape):
        return bf16_float(self.dev.read(h, np.uint16)).reshape(shape).astype(np.float64)

    def half(self, *shape):
        return self.dev.buffer(nbytes=2 * int(np.prod(shape)))

    def judge(self, what, new, old, limit):
        # Two roundings to BF16 give about 0.0025 of a row's RMS.
        assert old < 0.05, f"{what}: the replaced kernels' error of {old:.6f} is no yardstick"
        assert new <= max(old * 1.05, limit), f"{what}: error {new:.6f} against {old:.6f}"
        self.checks += 1
        self.lines.append((what, new, old))

    def same(self, what, a, b):
        assert np.array_equal(a, b), f"{what}: {np.mean(a != b):.4%} of the values differ"
        self.checks += 1

    def normed(self, H, offset=0):
        """Eight residual rows and a norm weight: the step struct for each row
        count, and the normalized rows in float64."""
        d, L = self.dev, self.lib
        x = d.buffer(bf16(self.rng, (ROWS, H), 3.0))
        w = np.abs(self.rng.standard_normal(H)).astype(np.float32) + 0.2 - offset
        w = d.buffer(to_bf16(w))
        whole = Step(x, self.half(ROWS, H), d.buffer(nbytes=ROWS * H // 16 * 4), H, ROWS, offset,
                     EPS, 1)
        d.run(lambda g: L.qd_step_norm(g, ct.byref(whole), w))
        X = self.f(x, ROWS, H)
        weight = bf16_float(d.read(w, np.uint16))
        if offset:
            weight = bf16_float(to_bf16(np.float32(1) + weight))
        self.same("norm: weighted rows", d.read(whole.scaled, np.uint16),
                  to_bf16(X.astype(np.float32) * weight).ravel())
        squares = d.read(whole.squares, np.float32).reshape(ROWS, -1)
        want = np.sum(X.reshape(ROWS, -1, 16) ** 2, 2)
        assert np.max(np.abs(squares / want - 1)) < 1e-6
        ones = []
        for r in range(ROWS):
            one = Step(d.buffer(d.read(x, np.uint16).reshape(ROWS, H)[r]), self.half(H),
                       d.buffer(nbytes=H // 16 * 4), H, 1, offset, EPS, 0)
            d.run(lambda g, s=one: L.qd_step_norm(g, ct.byref(s), w))
            self.same("norm: one row", d.read(one.squares, np.float32), squares[r])
            ones.append(one)
        N = X * weight / np.sqrt(np.mean(X ** 2, 1, keepdims=True) + EPS)
        # The replaced kernel's normalized rows, rounded to BF16.
        old = self.half(ROWS, H)
        d.run(lambda g: L.qd_op_rmsnorm(g, x, w, old, H, EPS, offset, ROWS, 1, H, 0, H, 0))
        return whole, ones, N, old, w

    def blocks(self, what, whole, ones, outputs, emit, prepare=None):
        """emit(g, step, outputs, row or None) for blocks of every size
        against one-row steps. outputs: elements per row, dtype."""
        d = self.dev
        single = []
        keep = [d.buffer(nbytes=n * np.dtype(t).itemsize) for n, t in outputs]
        for r, one in enumerate(ones):
            if prepare:
                prepare(r)
            d.run(lambda g, r=r, one=one: emit(g, one, keep, r))
            single.append([d.read(h, t) for h, (_, t) in zip(keep, outputs)])
        block = [d.buffer(nbytes=ROWS * n * np.dtype(t).itemsize) for n, t in outputs]
        for rows in range(1, ROWS + 1):
            if prepare:
                prepare(None)
            whole.rows = rows
            for h in block:
                d.fill(h, 0x7E)
            d.run(lambda g: emit(g, whole, block, None))
            for i, (h, (n, t)) in enumerate(zip(block, outputs)):
                got = d.read(h, t).reshape(ROWS, n)
                for r in range(rows):
                    self.same(f"{what}: row {r} of {rows}", got[r], single[r][i])
                assert (got[rows:].view(np.uint8) == 0x7E).all(), f"{what}: wrote past {rows} rows"
        whole.rows = ROWS
        return [d.read(h, t).reshape(ROWS, n) for h, (n, t) in zip(block, outputs)]

    # ---- Projections -----------------------------------------------------------
    def projections(self, H, I, bits, group, offset=0):
        d, L = self.dev, self.lib
        tag = f"{H}x{I} {name(bits)}" + (f" g{group}" if group else "")
        whole, ones, N, old_in, w = self.normed(H, offset)
        up, gate, down = (weights(d, self.rng, n, k, bits, group) for n, k in
                          ((I, H), (I, H), (H, I)))
        fused, separate = self.half(ROWS, I), self.half(ROWS, I)

        y, = self.blocks(f"project {tag}", whole, ones, [(I, np.uint16)],
                         lambda g, s, o, r: L.qd_step_project(g, ct.byref(s), up.matrix(), o[0], I))
        if bits == 4:
            # The head overwrites the first sum of squares per row with the inverse RMS.
            for rows in range(1, ROWS + 1):
                head = Step.from_buffer_copy(whole)
                head.rows = rows
                head.squares = d.buffer(d.read(whole.squares, np.float32))
                d.fill(separate, 0x7E)
                d.run(lambda g: L.qd_step_head(g, ct.byref(head), up.matrix(), separate, I, 1))
                got = d.read(separate, np.uint16).reshape(ROWS, I)
                self.same(f"head {tag}: {rows} rows", got[:rows], y[:rows])
                assert (got[rows:] == 0x7E7E).all(), f"head {tag}: wrote past {rows} rows"
        U = dense(d, up, I, H)
        old = lambda g: L.qd_matrix_range(g, old_in, up.matrix(), separate, H, I, ROWS, 0, I, 0)
        d.run(old)
        self.judge(f"project {tag}", error(bf16_float(y), N @ U.T),
                   error(self.f(separate, ROWS, I), N @ U.T), 0.0025)
        # Any number of outputs, and nothing past the last.
        for n in (I - 1, I - 14, 3):
            for s, rows in ((ones[0], 1), (whole, ROWS)):
                part = d.buffer(np.full(rows * n + 32, 0x7E7E, np.uint16))
                d.run(lambda g, s=s, n=n: L.qd_step_project(g, ct.byref(s), up.matrix(), part, n))
                got = d.read(part, np.uint16)
                self.same(f"project {tag}: {n} outputs", got[:rows * n].reshape(rows, n),
                          y[:rows, :n])
                assert (got[rows * n:] == 0x7E7E).all(), f"project {tag}: wrote past {n} outputs"

        y, = self.blocks(f"glu {tag}", whole, ones, [(I, np.uint16)],
                         lambda g, s, o, r: L.qd_step_glu(g, ct.byref(s), gate.matrix(),
                                                          up.matrix(), o[0], I))
        G = dense(d, gate, I, H)
        want = silu(N @ G.T) * (N @ U.T)
        ga, ua = self.half(ROWS, I), self.half(ROWS, I)

        def old(g):
            L.qd_matrix_range(g, old_in, gate.matrix(), ga, H, I, ROWS, 0, I, 0)
            L.qd_matrix_range(g, old_in, up.matrix(), ua, H, I, ROWS, 0, I, 0)
            L.qd_op_swiglu(g, ga, ua, separate, ROWS * I)
        d.run(old)
        self.judge(f"glu {tag}", error(bf16_float(y), want), error(self.f(separate, ROWS, I), want),
                   0.004)

        # Onto the residual, with and without a norm after it.
        act = d.buffer(bf16(self.rng, (ROWS, I)))
        act_rows = [d.buffer(row) for row in d.read(act, np.uint16).reshape(ROWS, I)]
        X = d.read(whole.x, np.uint16).reshape(ROWS, H)
        D = dense(d, down, H, I)
        want = bf16_float(X).astype(np.float64) + self.f(act, ROWS, I) @ D.T
        for follows in (w, 0):
            def emit(g, s, o, r, follows=follows):
                t = Step(o[0], o[1], o[2], H, s.rows, offset, EPS, s.verify)
                L.qd_step_residual(g, ct.byref(t), act if r is None else act_rows[r],
                                   down.matrix(), I, follows != 0, follows)

            # The residual is updated in place, so each run starts from X.
            single = []
            for r in range(ROWS):
                o = [d.buffer(X[r]), self.half(H), d.buffer(nbytes=H // 16 * 4)]
                d.run(lambda g, r=r, o=o: emit(g, ones[r], o, r))
                single.append([d.read(h, t) for h, t in zip(o, (np.uint16, np.uint16, np.float32))])
            for rows in range(1, ROWS + 1):
                o = [d.buffer(X), self.half(ROWS, H), d.buffer(nbytes=ROWS * H // 16 * 4)]
                whole.rows = rows
                d.run(lambda g, o=o: emit(g, whole, o, None))
                for i, t in enumerate((np.uint16, np.uint16, np.float32)):
                    got = d.read(o[i], t).reshape(ROWS, -1)
                    for r in range(rows):
                        self.same(f"residual {tag}: row {r} of {rows}", got[r], single[r][i])
                if rows < ROWS:
                    self.same(f"residual {tag}: other rows", d.read(o[0], np.uint16)
                              .reshape(ROWS, H)[rows:], X[rows:])
            whole.rows = ROWS
        h = self.f(o[0], ROWS, H)
        r_old, h_old, n_old = (self.half(ROWS, H) for _ in range(3))
        x0 = d.buffer(X)

        def old(g):
            L.qd_matrix_range(g, act, down.matrix(), r_old, I, H, ROWS, 0, H, 0)
            L.qd_op_add_rmsnorm(g, x0, r_old, 0, w, h_old, n_old, r_old, H, EPS, offset, ROWS)
        d.run(old)
        self.judge(f"residual {tag}", error(h, want), error(self.f(h_old, ROWS, H), want), 0.0025)
        # What the residual leaves is what the norm on its own computes.
        t = Step(d.buffer(d.read(o[0], np.uint16)), self.half(ROWS, H),
                 d.buffer(nbytes=ROWS * H // 16 * 4), H, ROWS, offset, EPS, 1)
        s = Step(d.buffer(X), self.half(ROWS, H), d.buffer(nbytes=ROWS * H // 16 * 4), H, ROWS,
                 offset, EPS, 1)
        d.run(lambda g: L.qd_step_residual(g, ct.byref(s), act, down.matrix(), I, 1, w))
        d.run(lambda g: L.qd_step_norm(g, ct.byref(t), w))
        self.same(f"residual {tag}: weighted rows", d.read(s.scaled, np.uint16),
                  d.read(t.scaled, np.uint16))
        self.same(f"residual {tag}: squares", d.read(s.squares, np.float32),
                  d.read(t.squares, np.float32))

    def q5_norm(self):
        # (1 + a)^2 - (1 + 2a) - a^2 cancels exactly in F32. Rounding the
        # first product to BF16 loses a^2, which a constant column exposes.
        d, L, H, a = self.dev, self.lib, 256, 7 / 128
        x = np.zeros((2, H), np.float32)
        x[0, :3] = 1 + a, -(1 + 2 * a), -a * a
        x[1, 3] = 1  # a nonzero control row
        weight = np.ones(H, np.float32)
        weight[0] += a
        for number, offset in ((13, 0), (7, 1)):
            # Unit weights in Q5_K (eight unit subscales) and Q5_1.
            blocks = np.zeros((H, 176) if number == 13 else (H * H // 32, 24), np.uint8)
            blocks[:, 1] = 0x3C  # d = half(1)
            if number == 13:
                blocks[:, 4:8] = blocks[:, 12:16] = 1
            blocks[:, 48 if number == 13 else 8:] = 0x11
            b, w = d.buffer(blocks), d.buffer(to_bf16(weight - offset))
            m = Matrix(b, b, b, GGML + number, 0)
            s = Step(d.buffer(to_bf16(x)), self.half(2, H), d.buffer(nbytes=2 * H // 16 * 4),
                     H, 2, offset, EPS, 1)
            proj, glu, zeros = (self.half(2, H) for _ in range(3))

            def emit(g):
                if offset:  # a zero residual update prepares the next norm
                    L.qd_step_residual(g, ct.byref(s), zeros, m, H, 1, w)
                else:
                    L.qd_step_norm(g, ct.byref(s), w)
                L.qd_step_project(g, ct.byref(s), m, proj, H)
                L.qd_step_glu(g, ct.byref(s), m, m, glu, H)
            d.run(emit)
            for op, out in (("project", proj), ("glu", glu)):
                cancel, control = self.f(out, 2, H)
                self.same(f"{op} {name(m.bits)} cancellation", cancel, np.zeros(H))
                assert (control > 0).all()

            # An expert may already have overwritten x. In that case use
            # the original BF16 weighted row, even if a norm handle remains.
            s.x, s.has_norm = zeros, 0
            d.run(lambda g: L.qd_step_glu(g, ct.byref(s), m, m, glu, H))
            rounded, reused = self.f(glu, 2, H)
            self.same(f"glu {name(m.bits)} saved row", reused, control)
            assert (rounded > 0).all()

    # ---- GatedDeltaNet ------------------------------------------------------------
    def linear_attention(self, H, Hk, Hv, bits, group, tiled=False):
        d, L, D, T = self.dev, self.lib, 128, 4
        C = (2 * Hk + Hv) * D
        tag = f"{H}, {Hk}/{Hv} heads {name(bits)}" + (" tiled" if tiled else "")
        whole, ones, N, old_in, _ = self.normed(H)
        qkv = weights(d, self.rng, C, H, bits, group)
        taps = d.buffer(bf16(self.rng, (C, T), 0.5))
        start = bf16(self.rng, (T - 1, C))
        state, save = d.buffer(start), self.half(ROWS, C)

        def fresh(r):
            # One-row steps follow each other; a block starts over.
            if not r:
                ct.memmove(self.lib.stage_data(state), start.ctypes.data, start.nbytes)

        def emit(g, s, o, r):
            L.qd_step_conv(g, ct.byref(s), qkv.matrix(), taps, state, o[0],
                           save if s.verify else 0, C, T)
        y, = self.blocks(f"conv {tag}", whole, ones, [(C, np.uint16)], emit, fresh)
        after = d.read(state, np.uint16)
        saved = d.read(save, np.uint16).reshape(ROWS, C)
        fresh(None)
        for r, one in enumerate(ones):
            d.run(lambda g, one=one: emit(g, one, [self.half(C)], r))
        self.same(f"conv {tag}: state", d.read(state, np.uint16), after)
        self.same(f"conv {tag}: state is the last rows", after, saved[-(T - 1):].ravel())
        # A rollback rebuilds the state and the output from the saved rows.
        fresh(None)
        again = self.half(ROWS, C)
        d.run(lambda g: L.qd_op_conv_silu(g, save, taps, state, again, ROWS, C, T, C))
        self.same(f"conv {tag}: rebuilt state", d.read(state, np.uint16), after)
        if bits == 4:
            # A partial acceptance must save exactly the same rollback rows as a full block.
            history = np.concatenate([start, saved])
            for rows in range(1, 5):
                whole.rows = rows
                fresh(None)
                d.fill(save, 0x7E)
                kernels, _ = d.run(lambda g: emit(g, whole, [again], None))
                assert kernels == ["q35_step_conv_q4_rows2" if rows <= 2 else "q35_step_conv_q4_rows4"]
                prefix = d.read(save, np.uint16).reshape(ROWS, C)
                self.same(f"conv {tag}: saved {rows}", prefix[:rows], saved[:rows])
                assert (prefix[rows:] == 0x7E7E).all(), f"conv {tag}: saved past {rows} rows"
                self.same(f"conv {tag}: state at {rows}", d.read(state, np.uint16),
                          history[rows:rows + T - 1].ravel())
            whole.rows = ROWS
        V = N @ dense(d, qkv, C, H).T
        window = np.concatenate([bf16_float(start).astype(np.float64).reshape(T - 1, C), V])
        w = self.f(taps, C, T)
        want = silu(sum(w[:, k] * window[k:k + ROWS] for k in range(T)))
        proj = self.half(ROWS, C)

        def old(g):
            L.qd_matrix_range(g, old_in, qkv.matrix(), proj, H, C, ROWS, 0, C, 0)
            L.qd_op_conv_silu(g, proj, taps, state, again, ROWS, C, T, C)
        fresh(None)
        d.run(old)
        self.judge(f"conv {tag}", error(bf16_float(y), want), error(self.f(again, ROWS, C), want),
                   0.004)

        # Recurrence and gated norm.
        conv = d.buffer(bf16(self.rng, (ROWS, C)))
        a, b = (d.buffer(bf16(self.rng, (ROWS, Hv))) for _ in range(2))
        z = d.buffer(bf16(self.rng, (ROWS, Hv * D)))
        a_log = d.buffer(self.rng.uniform(-3, 1, Hv).astype(np.float32))
        dt = d.buffer(bf16(self.rng, Hv))
        gn = d.buffer(to_bf16(np.abs(self.rng.standard_normal(D)).astype(np.float32) + 0.2))
        heads = Hk | (TILED if tiled else 0)
        s0 = (self.rng.standard_normal((Hv, D, D)) * 0.3).astype(np.float32)
        rec = d.buffer(s0)
        parts = [[d.buffer(row) for row in d.read(h, np.uint16).reshape(ROWS, -1)]
                 for h in (conv, a, b, z)]

        def fresh(r):
            if not r:
                ct.memmove(self.lib.stage_data(rec), s0.ctypes.data, s0.nbytes)

        def emit(g, s, o, r):
            c, ai, bi, zi = (conv, a, b, z) if r is None else (p[r] for p in parts)
            L.qd_step_recur(g, c, ai, bi, zi, a_log, dt, gn, rec, o[0], s.rows, heads, Hv, EPS, EPS)
        y, = self.blocks(f"recurrence {tag}", whole, ones, [(Hv * D, np.uint16)], emit, fresh)
        after = d.read(rec, np.float32)
        fresh(None)
        for r, one in enumerate(ones):
            d.run(lambda g, r=r, one=one: emit(g, one, [self.half(Hv * D)], r))
        self.same(f"recurrence {tag}: state", d.read(rec, np.float32), after)
        q, k, v = np.split(self.f(conv, ROWS, 2 * Hk + Hv, D), [Hk, 2 * Hk], 1)
        of = np.arange(Hv) % Hk if tiled else np.arange(Hv) // (Hv // Hk)
        q, k = ((m / np.sqrt(np.sum(m ** 2, 2, keepdims=True) + EPS))[:, of] for m in (q, k))
        S = s0.astype(np.float64)
        rate = np.exp(d.read(a_log, np.float32).astype(np.float64))
        keep = np.exp(-rate * np.logaddexp(0, self.f(a, ROWS, Hv) + self.f(dt, Hv)))
        beta = sigmoid(self.f(b, ROWS, Hv))
        Y = np.empty((ROWS, Hv, D))
        for r in range(ROWS):
            S = S * keep[r][:, None, None]
            delta = (v[r] - np.einsum("hij,hj->hi", S, k[r])) * beta[r][:, None]
            S = S + delta[:, :, None] * k[r][:, None, :]
            Y[r] = np.einsum("hij,hj->hi", S, q[r]) / np.sqrt(D)
        want = silu(self.f(z, ROWS, Hv, D)) * self.f(gn, D) * Y / np.sqrt(
            np.mean(Y ** 2, 2, keepdims=True) + EPS)
        plain, out = self.half(ROWS, Hv, D), self.half(ROWS, Hv, D)

        def old(g):
            L.qd_op_gdn_recur(g, conv, a, b, a_log, dt, rec, plain, ROWS, heads, Hv, D, D, C, EPS)
            L.qd_op_gated_rmsnorm(g, plain, z, gn, out, D, EPS, Hv, Hv * D, ROWS)
        fresh(None)
        d.run(old)
        self.judge(f"recurrence {tag}: state", error(after.reshape(1, -1), S.reshape(1, -1)),
                   error(d.read(rec, np.float32).reshape(1, -1), S.reshape(1, -1)), 1e-5)
        self.judge(f"recurrence {tag}", error(bf16_float(y), want), error(self.f(out, ROWS, Hv * D),
                                                                          want), 0.0025)

    def prompt_positions(self, heads=4, D=256, theta=1e7):
        """Prompt rows of an image rotate each axis as text at that position does."""
        d = self.dev
        x = bf16(self.rng, (ROWS, heads, D))
        ats = image_rows(self.rng, ROWS, 2 ** 20)

        def rotated(positions):
            out, at = d.buffer(x), d.buffer(positions.astype(np.uint32))
            d.run(lambda g: self.lib.qd_op_mrope(g, out, heads, D, heads * D, at, theta, ROWS))
            return d.read(out, np.uint16).reshape(x.shape)[..., :64]
        got = rotated(pack(*ats))
        for axis, at in enumerate(ats):
            i = np.arange(64) % 32 % 3 == axis
            self.same(f"image positions, axis {axis}", got[..., i], rotated(at)[..., i])

    # ---- Attention ---------------------------------------------------------------------
    def attention(self, heads, kvh, offset, image, pos0, cap=1100, theta=1e7):
        d, L, D = self.dev, self.lib, 256
        tag = f"{heads}/{kvh} heads at {pos0}" + (", image" if image else "")
        qp = d.buffer(bf16(self.rng, (ROWS, heads, 2 * D)))
        k, v = (d.buffer(bf16(self.rng, (ROWS, kvh, D))) for _ in range(2))
        qn, kn = (d.buffer(to_bf16(np.abs(self.rng.standard_normal(D)).astype(np.float32) + 0.3 -
                                   offset)) for _ in range(2))
        packed = None
        if image:
            axes = image_rows(self.rng, ROWS, 2 ** 15)
            packed = pack(*axes)
        positions = d.buffer(packed) if image else 0
        # Earlier keys and values, random.
        fill = [bf16(self.rng, (kvh, cap, D)) for _ in range(2)]
        caches = [d.buffer(f) for f in fill]
        one, whole = Step(0, 0, 0, 64, 1, offset, EPS, 0), Step(0, 0, 0, 64, ROWS, offset, EPS, 1)
        parts = [[d.buffer(row) for row in d.read(h, np.uint16).reshape(ROWS, -1)]
                 for h in (qp, k, v)]
        at = [d.buffer(packed[r:r + 1]) if image else 0 for r in range(ROWS)]

        def fresh(r):
            if not r:
                for h, f in zip(caches, fill):
                    ct.memmove(self.lib.stage_data(h), f.ctypes.data, f.nbytes)

        def emit(g, s, o, r):
            a, b, c = (qp, k, v) if r is None else (p[r] for p in parts)
            L.qd_step_heads(g, ct.byref(s), a, b, c, qn, kn, positions if r is None else at[r],
                            o[0], *caches, heads, kvh, pos0 + (r or 0), cap, theta)
            rec = d.buffer(nbytes=L.qd_step_record_bytes(s.rows, heads, kvh))
            L.qd_step_attention(g, o[0], *caches, rec, a, o[1], pos0 + (r or 0), s.rows, cap,
                                heads, kvh, D ** -0.5)
        q, y = self.blocks(f"attention {tag}", whole, [one] * ROWS,
                           [(heads * D, np.uint16), (heads * D, np.uint16)], emit, fresh)
        after = [d.read(h, np.uint16).reshape(kvh, cap, D) for h in caches]
        fresh(None)
        for r in range(ROWS):
            d.run(lambda g, r=r: emit(g, one, [self.half(heads * D), self.half(heads * D)], r))
        for h, c in zip(caches, after):
            self.same(f"attention {tag}: caches", d.read(h, np.uint16).reshape(kvh, cap, D), c)
        for f, c in zip(fill, after):
            untouched = np.r_[0:pos0, pos0 + ROWS:cap]
            self.same(f"attention {tag}: other keys", f[:, untouched], c[:, untouched])

        def rotate(x):
            i = np.arange(32)
            t = (pos0 + np.arange(ROWS))[:, None] * np.ones(32)
            if image:
                t = np.stack(axes, 1)[:, i % 3]
            angle = (t * theta ** (-i / 32.0))[:, None, :]
            a, b = x[..., :32].copy(), x[..., 32:64].copy()
            x[..., :32] = a * np.cos(angle) - b * np.sin(angle)
            x[..., 32:64] = a * np.sin(angle) + b * np.cos(angle)
            return x

        def norm(x, w):
            w = bf16_float(d.read(w, np.uint16))
            if offset:
                w = bf16_float(to_bf16(np.float32(1) + w))
            return rotate(x * w / np.sqrt(np.mean(x ** 2, 2, keepdims=True) + EPS))
        Q = norm(self.f(qp, ROWS, heads, 2 * D)[..., :D].copy(), qn)
        K = norm(self.f(k, ROWS, kvh, D), kn)
        G = self.f(qp, ROWS, heads, 2 * D)[..., D:]
        # Rotation angles in float32 lose a few digits at image positions.
        limit = 0.004 if not image else 0.01
        assert error(bf16_float(q), Q.reshape(ROWS, -1)) < limit
        got = bf16_float(after[0][:, pos0:pos0 + ROWS]).transpose(1, 0, 2)
        assert error(got, K.reshape(ROWS, -1)) < limit
        # Attention over the BF16 queries, keys and values the kernels stored.
        Q = bf16_float(q).reshape(ROWS, heads, D).astype(np.float64)
        keys, values = (bf16_float(c).astype(np.float64) for c in after)
        want = np.empty((ROWS, heads, D))
        for r in range(ROWS):
            n = pos0 + r + 1
            for h in range(heads):
                c = h // (heads // kvh)
                s = keys[c, :n] @ Q[r, h] * D ** -0.5
                p = np.exp(s - s.max())
                want[r, h] = p / p.sum() @ values[c, :n]
        want *= sigmoid(G)
        att, out, qb = self.half(ROWS, heads, D), self.half(ROWS, heads, D), d.buffer(q)

        def old(g):
            L.qd_op_attention(g, qb, *caches, att, pos0, ROWS, cap, heads, kvh, D, D ** -0.5, 0)
            L.qd_op_gate_mul(g, att, qp, out, heads * D, D, 2 * heads * D, 2 * D, D, ROWS)
        d.run(old)
        self.judge(f"attention {tag}", error(bf16_float(y), want.reshape(ROWS, -1)),
                   error(self.f(out, ROWS, heads * D), want.reshape(ROWS, -1)), 0.0025)


def main():
    dev = Device(sys.argv[1], sys.argv[2])
    declare(dev.lib)
    t = Test(dev)
    t.prompt_positions()
    # Whole models' shapes, then widths that are no multiple of a SIMD group's
    # 512 channels.
    for H, I, bits, group, offset in ((1024, 3584, 4, 64, 0), (2560, 9216, 4, 64, 0),
                                      (2560, 1056, 4, 32, 1), (1152, 1664, 4, 128, 0),
                                      (1024, 1600, 8, 64, 0), (1088, 1568, 8, 32, 1),
                                      (4096, 1536, 0, 0, 0), (1088, 1552, 0, 0, 1),
                                      (2560, 9216, 5, 64, 0), (1088, 1600, 5, 64, 1),
                                      (1024, 3584, 6, 64, 0), (1088, 1600, 6, 64, 1)):
        t.projections(H, I, bits, group, offset)
    for H, Hk, Hv, bits in ((1024, 16, 16, 4), (2560, 16, 32, 4), (1024, 16, 48, 8), (1088, 16, 32, 0),
                            (2560, 16, 32, 5), (1024, 16, 16, 6)):
        t.linear_attention(H, Hk, Hv, bits, 64)
    for number, _ in types():
        t.projections(1024, 1536, GGML + number, 0)
        t.linear_attention(1024, 16, 48, GGML + number, 0, tiled=True)
    for heads, kvh, offset, image, pos0 in ((8, 2, 0, 0, 0), (16, 4, 0, 0, 57), (24, 4, 1, 0, 700),
                                            (8, 4, 0, 0, 1088), (16, 4, 0, 1, 300), (16, 2, 1, 0, 1024)):
        t.attention(heads, kvh, offset, image, pos0)
    t.q5_norm()
    print("relative error against float64, and of the kernels replaced")
    for what, new, old in t.lines:
        print(f"  {what:36s} {new:.6f}  {old:.6f}")
    print(f"qwen35 step kernels: {t.checks} checks passed")


if __name__ == "__main__":
    main()
