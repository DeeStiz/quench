"""The layers an oQ4e NemoChonk export stores differently, on Metal: MXFP4
experts and a BF16 router (src/nemochonk_moe.*), and input projections that
share one matrix (src/nemochonk_gdp.*, src/nemochonk_attn.*).

Usage: python -I tests/nemochonk_mlx_gpu_test.py build/stage_device.dylib build/stages.metallib

Random weights in the model's shapes (16 experts instead of 512), so it needs
no checkpoint. References are numpy in F64. Checks:
- router logits, both expert steps and the update, in decode and in grouped
  prefill, over every code, exponent bytes 0 and 118-123, and 1 to 160 rows;
- each row's update has the same bits whatever rows run with it, in one
  dispatch of 1 to 160, or repeated until its experts take several runs;
- a mixer that reads its projections from rows of one matrix gives the bits it
  gives with one matrix each, and the BF16 projections match the reference;
- negative control: codes read from the wrong nibble miss by 100 tolerances.
"""
import ctypes as ct
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemochonk_attn_test as attn  # noqa: E402
import nemochonk_gdp_test as gdp  # noqa: E402
import nemochonk_moe_test as moe  # noqa: E402

P = ct.byref
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
TOL = 2e-5      # F32 sums, of the largest value
BF16_ULP = 2.0 ** -8
failures = []


def gate(name, ok, **kw):
    print(f"{'ok  ' if ok else 'FAIL'} {name}", *(f"{k}={v}" for k, v in kw.items()), flush=True)
    if not ok:
        failures.append(name)


def bf16(a):
    """BF16 bits of an array, rounded to nearest even."""
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)).astype(np.uint16)


def f64(bits):
    return moe.bf16_float(bits).astype(np.float64)


def worst(got, ref, rounded=False):
    """Largest error over the largest reference value; rounded allows each
    element one BF16 step."""
    error = np.abs(np.asarray(got, np.float64) - ref)
    if rounded:
        error = np.maximum(error - BF16_ULP * np.abs(ref), 0)
    return float(error.max() / np.abs(ref).max())


def mxfp4(rng, experts, rows, cols):
    """Codes U32 [experts, rows, cols / 8], exponent bytes [.., cols / 32]."""
    codes = rng.integers(0, 1 << 32, (experts, rows, cols // 8), np.uint32)
    scales = rng.integers(118, 124, (experts, rows, cols // 32), np.uint8)
    scales[rng.random(scales.shape) < 0.01] = 0
    return codes, scales


def weight(codes, scales):
    shift = 4 * np.arange(8, dtype=np.uint32)
    value = E2M1[(codes[..., None] >> shift) & 15].reshape(*codes.shape[:-1], -1)
    size = np.where(scales == 0, 0, np.exp2(scales.astype(np.float64) - 127))
    return value * np.repeat(size, 32, -1)


def affine(dev, rng, rows, cols, bits=8):
    """A random MLX affine matrix: (Matrix, codes, scales, biases)."""
    codes = rng.integers(0, 1 << 32, (rows, cols * bits // 32), np.uint32)
    top = (1 << bits) - 1
    scales = bf16(rng.uniform(0.5, 1.5, (rows, cols // 64)) * 4 / top / np.sqrt(cols))
    biases = bf16(-f64(scales) * top / 2)
    return stored(dev, (codes, scales, biases), bits)


def stored(dev, parts, bits=8):
    codes, scales, biases = parts
    return moe.Matrix(dev.buffer(codes), dev.buffer(scales), dev.buffer(biases), bits, 64), parts


def stacked(dev, matrices, bits=8):
    return stored(dev, [np.concatenate(p) for p in zip(*matrices)], bits)[0]


def dense(dev, w):
    return moe.Matrix(dev.buffer(w), 0, 0, 0, 0)


def norm(rng, *shape):
    return rng.standard_normal(shape).astype(np.float32)


class Moe:
    D, L, H, SH, E, K, S, ROWS = 3072, 768, 4096, 4096, 16, 10, 3, 160

    def __init__(self, dev, rng):
        D, L, H, SH, E, S, R = self.D, self.L, self.H, self.SH, self.E, self.S, self.ROWS
        self.dev = dev
        self.dims = moe.Dims(D, L, H, SH, E, self.K, S, 3.16, 16.0, 1e-5)
        self.gate = bf16(norm(rng, E, D) / np.sqrt(D))
        self.up, self.down = mxfp4(rng, E, H, L), mxfp4(rng, E, L, H)
        one = lambda n: dev.buffer(bf16(rng.uniform(0.5, 1.5, n)))  # noqa: E731
        read = lambda: dev.buffer(norm(rng, S))  # noqa: E731
        self.w = moe.Weights(
            gate=dense(dev, self.gate), router_bias=dev.buffer(norm(rng, E) * 0.1),
            down=affine(dev, rng, L, D)[0], up=affine(dev, rng, D, L)[0],
            shared_w1=affine(dev, rng, SH, D)[0], shared_w2=affine(dev, rng, D, SH)[0],
            latent_norm=one(L), sc_read=read(), ffn_read=read(), sc_norm=one(D), ffn_norm=one(D),
            up_codes=dev.buffer(self.up[0]), up_scales=dev.buffer(self.up[1]),
            down_codes=dev.buffer(self.down[0]), down_scales=dev.buffer(self.down[1]))
        need = {}
        for mode, rows in ((moe.PREFILL, R), (moe.DECODE, 8)):
            size = dev.lib.ncm_scratch_size(P(self.dims), rows, mode)
            for n in moe.SCRATCH:
                need[n] = max(need.get(n, 0), getattr(size, n))
        self.s = moe.Scratch(**{n: dev.buffer(nbytes=max(need[n], 16)) for n in moe.SCRATCH})
        self.streams = norm(rng, 2, R, S, D)
        self.inputs = [dev.buffer(nbytes=R * S * D * 4) for _ in range(2)]
        self.out = dev.buffer(nbytes=R * D * 4)
        self.wide = weight(*self.up), weight(*self.down)

    def emit(self, rows, mode, w=None):
        return lambda g: self.dev.lib.ncm_emit_block(
            g, P(self.dims), P(w or self.w), P(self.s), *self.inputs, self.out, rows, mode)

    def run(self, rows, mode, w=None):
        for h, x in zip(self.inputs, self.streams):
            self.dev.write(h, x[rows])
        self.dev.run(self.emit(len(rows), mode, w))
        return self.dev.read(self.out, np.uint32, len(rows) * self.D).reshape(len(rows), self.D)

    def errors(self, count, mode):
        """Errors of the router logits, expert up and expert down of the last
        run, each from the GPU's own input to that step."""
        L, H, E, K, dev, s = self.L, self.H, self.E, self.K, self.dev, self.s
        sc = f64(dev.read(s.sc, np.uint16, count * self.D)).reshape(count, self.D)
        logits = dev.read(s.logits, np.float32, count * E).reshape(count, E)
        lat = f64(dev.read(s.lat, np.uint16, count * L)).reshape(count, L)
        ids = dev.read(s.ids, np.uint32, count * K)
        at, slots = np.arange(count * K), count * K
        if mode == moe.PREFILL:
            at = dev.read(s.pos, np.uint32, slots)
            assert len(set(at.tolist())) == slots
            slots = int(at.max()) + 1
            mid = f64(dev.read(s.mid, np.uint16, slots * H)).reshape(slots, H)[at]
        else:
            mid = dev.read(s.mid, np.float32, slots * H).reshape(slots, H).astype(np.float64)
        y = dev.read(s.y, np.float32, slots * L).reshape(slots, L)[at]
        up, down = np.empty_like(mid), np.empty((count * K, L))
        for e in np.unique(ids):
            of = np.flatnonzero(ids == e)
            hidden = np.maximum(16 * np.tanh(lat[of // K] @ self.wide[0][e].T / 16), 0)
            up[of], down[of] = hidden * hidden, mid[of] @ self.wide[1][e].T
        return (worst(logits, sc @ f64(self.gate).T), worst(mid, up, mode == moe.PREFILL),
                worst(y, down))


def test_moe(dev, rng):
    m = Moe(dev, rng)
    every = list(range(m.ROWS))
    full = {}
    for mode, name, counts in ((moe.PREFILL, "prefill", (160, 1, 9, 16, 17, 65, 100)),
                               (moe.DECODE, "decode", (8, 1, 4, 5))):
        for n in counts:
            out = m.run(every[:n], mode)
            logits, up, down = m.errors(n, mode)
            gate(f"MoE {name} {n} rows", max(logits, up, down) <= TOL,
                 logits=f"{logits:.1e}", up=f"{up:.1e}", down=f"{down:.1e}")
            full.setdefault(mode, out)
            gate(f"MoE {name} {n} rows: same bits as in {counts[0]}",
                 np.array_equal(out, full[mode][:n]))
        value = full[mode].view(np.float32)
        gate(f"MoE {name}: finite and not constant", np.isfinite(value).all() and value.std() > 0)
    again = m.run([3] * m.ROWS, moe.PREFILL)
    gate("MoE prefill, one row 160 times", (again == full[moe.PREFILL][3]).all())
    gap = worst(full[moe.DECODE].view(np.float32),
                full[moe.PREFILL][:8].view(np.float32).astype(np.float64))
    gate("MoE decode against prefill", gap <= 1e-2, gap=f"{gap:.1e}")
    swapped = moe.Weights.from_buffer_copy(m.w)
    codes = m.up[0]
    swapped.up_codes = dev.buffer(((codes >> 4) & 0x0F0F0F0F) | ((codes & 0x0F0F0F0F) << 4))
    for mode, n in ((moe.PREFILL, 17), (moe.DECODE, 4)):
        m.run(every[:n], mode, swapped)
        up = m.errors(n, mode)[1]
        gate(f"negative control, mode {mode}", up > 100 * TOL, up=f"{up:.1e}")


def test_gdp(dev, rng):
    H, Dk, Dv, J, CONV, D, R = 24, 128, 64, 3, 4, 3072, 40
    C, o = H * Dk * (1 + J) + H * J * Dv, H * Dv
    lib = dev.lib
    assert lib.ncg_ops_register() == 0
    lib.ncg_emit_block.argtypes = [ct.c_void_p, ct.POINTER(gdp.Dims), ct.POINTER(gdp.Weights),
                                   ct.POINTER(gdp.Scratch), ct.POINTER(gdp.Cache), moe.U32,
                                   moe.U32, moe.U32, moe.U32]
    dims = gdp.Dims(H, Dk, Dv, J, CONV, D, 1e-5)
    rows = {"wq": H * Dk, "wk": H * J * Dk, "wv": H * J * Dv, "wo_gate": o}
    own = {n: affine(dev, rng, r, D) for n, r in rows.items()}
    ab = bf16(norm(rng, H * (1 + J), D) / np.sqrt(D))
    first = dict(zip(rows, np.cumsum([0, *rows.values()]).tolist()))
    rest = dict(conv_w=dev.buffer(bf16(norm(rng, C, CONV) * 0.5)),
                a_log=dev.buffer(np.log(rng.uniform(1, 16, H)).astype(np.float32)),
                dt_bias=dev.buffer(rng.uniform(-4, -1, H).astype(np.float32)),
                o_norm=dev.buffer(bf16(rng.uniform(0.5, 1.5, o))))
    wo = gdp.Matrix.from_buffer_copy(affine(dev, rng, D, o)[0])
    cast = lambda m: gdp.Matrix.from_buffer_copy(m)  # noqa: E731
    joined, gates = cast(stacked(dev, [p for _, p in own.values()])), cast(dense(dev, ab))
    apart = gdp.Weights(**{n: cast(m) for n, (m, _) in own.items()}, wo=wo,
                        w_decay=cast(dense(dev, ab[:H])), w_beta=cast(dense(dev, ab[H:])), **rest)
    shared = gdp.Weights(wq=joined, wk=joined, wv=joined, wo_gate=joined, w_decay=gates,
                         w_beta=gates, wo=wo, wk_row=first["wk"], wv_row=first["wv"],
                         wo_gate_row=first["wo_gate"], w_beta_row=H, **rest)
    b = lambda n: dev.buffer(nbytes=n)  # noqa: E731
    s = gdp.Scratch(b(R * C * 2), b(R * H * (1 + J) * 2), b(R * o * 2), b(R * C * 2),
                    b(R * o * 4), b(R * o * 2))
    state, conv = H * Dv * Dk * 4, (CONV - 1) * C * 2
    c = gdp.Cache(b(state), b(conv), b(8 * state), b(8 * conv), b(16))
    x, out, xs = b(R * D * 2), b(R * D * 2), bf16(norm(rng, R, D))

    def run(w, plan):
        for h, n in ((c.state, state), (c.conv, conv)):
            ct.memset(lib.stage_data(h), 0, n)
        got, at = [], 0
        for n, mode in plan:
            dev.write(x, xs[at:at + n])
            dev.run(lambda g: lib.ncg_emit_block(g, P(dims), P(w), P(s), P(c), x, out, n, mode))
            got.append(dev.read(out, np.uint16, n * D))
            at += n
        return np.concatenate(got), dev.read(c.state, np.uint32), dev.read(c.conv, np.uint16)

    for plan in (((R, gdp.PREFILL),), ((5, gdp.PREFILL), (1, gdp.DECODE), (8, gdp.DECODE)),
                 ((17, gdp.PREFILL), (4, gdp.DECODE))):
        one, two = run(apart, plan), run(shared, plan)
        value = f64(two[0])
        gate(f"GDP in one matrix, rows {[n for n, _ in plan]}",
             all(np.array_equal(p, q) for p, q in zip(one, two)) and np.isfinite(value).all()
             and value.std() > 0)
        n = plan[-1][0]
        got = f64(dev.read(s.ab, np.uint16, n * H * (1 + J))).reshape(n, -1)
        end = sum(k for k, _ in plan)
        error = worst(got, f64(xs[end - n:end]) @ f64(ab).T, True)
        gate(f"GDP BF16 decay and beta, {n} rows", error <= TOL, error=f"{error:.1e}")


def test_attention(dev, rng):
    H, HD, Hi, Di, D, R, CAP = 16, 256, 4, 128, 3072, 40, 64
    lib = dev.lib
    assert lib.nca_ops_register() == 0
    lib.nca_emit_block.argtypes = [ct.c_void_p, ct.POINTER(attn.Dims), ct.POINTER(attn.Weights),
                                   ct.POINTER(attn.Scratch), ct.POINTER(attn.Cache), moe.U32,
                                   moe.U32, moe.U32, moe.U32]
    cast = lambda m: attn.Matrix.from_buffer_copy(m)  # noqa: E731
    own = {n: affine(dev, rng, r, D) for n, r in (("wq", H * HD), ("wk", HD), ("wv", HD))}
    joined = cast(stacked(dev, [p for _, p in own.values()]))
    iw = bf16(norm(rng, Hi, D) / np.sqrt(D))
    rest = dict(wo=cast(affine(dev, rng, D, H * HD)[0]), iq=cast(affine(dev, rng, Hi * Di, D)[0]),
                ik=cast(dense(dev, bf16(norm(rng, Di, D) / np.sqrt(D)))), iw=cast(dense(dev, iw)),
                q_norm_w=dev.buffer(bf16(rng.uniform(0.5, 1.5, D))),
                q_norm_b=dev.buffer(bf16(norm(rng, D) * 0.01)),
                k_norm_w=dev.buffer(bf16(rng.uniform(0.5, 1.5, Di))),
                k_norm_b=dev.buffer(bf16(norm(rng, Di) * 0.01)))
    apart = attn.Weights(**{n: cast(m) for n, (m, _) in own.items()}, **rest)
    shared = attn.Weights(wq=joined, wk=joined, wv=joined, wk_row=H * HD, wv_row=H * HD + HD, **rest)
    b = lambda n: dev.buffer(nbytes=n)  # noqa: E731
    s = attn.Scratch(b(R * H * HD * 2), b(R * Di * 2), b(R * D * 2), b(R * Hi * Di * 2),
                     b(R * Hi * 2), b(R * CAP * 4), b(R * CAP * 4), b(R * H * HD * 2))
    c = attn.Cache(b(CAP * HD * 2), b(CAP * HD * 2), b(CAP * Di), b(CAP * 4), CAP)
    x, out, xs = b(R * D * 2), b(R * D * 2), bf16(norm(rng, R, D))

    def run(w, topk, plan):
        dims = attn.Dims(H, HD, 1, Hi, Di, topk, D, 1e-6)
        for h in (c.k, c.v, c.ik, c.iks):
            ct.memset(lib.stage_data(h), 0xFF, dev.sizes[h])
        got, at = [], 0
        for n in plan:
            dev.write(x, xs[at:at + n])
            dev.run(lambda g: lib.nca_emit_block(g, P(dims), P(w), P(s), P(c), x, out, at, n))
            got.append(dev.read(out, np.uint16, n * D))
            at += n
        return [np.concatenate(got)] + [dev.read(h, np.uint8) for h in (c.k, c.v, c.ik, c.iks)]

    for topk, name in ((CAP, "dense"), (8, "sparse")):
        for plan in ((R,), (17, 1, 4, 8)):
            one, two = run(apart, topk, plan), run(shared, topk, plan)
            value = f64(two[0])
            gate(f"attention in one matrix, {name}, rows {list(plan)}",
                 all(np.array_equal(p, q) for p, q in zip(one, two)) and np.isfinite(value).all()
                 and value.std() > 0)
    n = 8  # the last step of the sparse run: its indexer weights, rows 22 to 29
    got = f64(dev.read(s.iw, np.uint16, n * Hi)).reshape(n, Hi)
    error = worst(got, f64(xs[22:30]) @ f64(iw).T, True)
    gate("attention BF16 indexer weights", error <= TOL, error=f"{error:.1e}")


def main():
    dev = moe.Device(sys.argv[1], sys.argv[2])
    rng = np.random.default_rng(20261222)
    test_moe(dev, rng)
    test_gdp(dev, rng)
    test_attention(dev, rng)
    if failures:
        sys.exit(f"nemochonk MLX layers: {len(failures)} failures: {failures}")
    print("nemochonk MLX layers: ok")


if __name__ == "__main__":
    main()
