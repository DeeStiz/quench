"""The opt-in NVFP4 KV kernels of src/qwen35_ops.metal on synthetic buffers (GPU).

    python tests/qwen35_nvfp4_test.py build/stage_device.dylib build/stages.metallib

q35_kv_append_q4 against a numpy encoder of the src/nvfp4.h row (FP16 scales
bit-equal; a code may differ only where |x| / scale sits on an E2M1 rounding
threshold, since the kernel divides with fast math), and q35_attention_q4
against float64 attention over the dequantized cache, with the tolerance the
BF16 kernel has in tests/qwen35_ops_test.py (2^-7 of the largest output). A
chunk must give the bits of the same rows appended and attended one at a time
(the property whole-versus-split prefill and copy verification rely on).
Shapes: Qwen3.5 0.8B (8 heads, 2 KV heads) and 4B/Dust (16 and 4), D = 256.
Run inside the GPU guard (or an exclusive GPU window).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen35_ops_test import Device, bf16_float, f32, to_bf16_bits  # noqa: E402

D = 256
RB = D // 2 + D // 8
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float64)
EDGES = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def encode(x16):
    """BF16 bits [n, D] -> NVFP4 rows [n, RB] (uint8) and the per-value |x|/scale."""
    x = bf16_float(x16).reshape(-1, D // 16, 16)
    a = np.abs(x).max(axis=2, keepdims=True).astype(np.float32)
    with np.errstate(divide="ignore"):
        inv = np.where(a > 0, np.float32(6) / a, np.float32(0)).astype(np.float32)
    u = (np.abs(x) * inv).astype(np.float32)
    code = (u[..., None] >= EDGES).sum(axis=-1).astype(np.uint32)
    code |= np.where(x < 0, 8, 0).astype(np.uint32)
    code = code.reshape(-1, D // 8, 8)
    words = np.zeros(code.shape[:2], dtype=np.uint32)
    for i in range(8):
        words |= code[..., i] << (4 * i)
    scale = np.where(a > 0, a * np.float32(1.0 / 6.0), 0).astype(np.float16).reshape(-1, D // 16)
    rows = np.concatenate([words.view(np.uint8).reshape(-1, D // 2),
                           scale.view(np.uint8).reshape(-1, D // 8)], axis=1)
    return rows, u.reshape(-1, D)


def decode(rows):
    rows = rows.reshape(-1, RB)
    words = rows[:, :D // 2].copy().view(np.uint32)
    scale = rows[:, D // 2:].copy().view(np.float16).astype(np.float64)
    codes = np.stack([(words >> (4 * i)) & 15 for i in range(8)], axis=-1).reshape(-1, D)
    vals = E2M1[codes & 7] * np.where(codes & 8, -1.0, 1.0)
    return vals * np.repeat(scale, 16, axis=1)


def main():
    dev = Device(sys.argv[1], sys.argv[2])
    L = dev.lib
    rng = np.random.default_rng(35)
    failures = []

    def check(name, ok, detail):
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
        if not ok:
            failures.append(name)

    for heads, kvh, cap, start, rows in ((8, 2, 96, 37, 9), (16, 4, 160, 120, 17)):
        tag = f"h{heads}/kv{kvh} start {start} rows {rows}"
        n = start + rows
        # Keys and values with a spread of magnitudes per group (and exact zeros).
        k = rng.standard_normal((n, kvh, D)) * rng.choice([0.05, 1, 9], (n, kvh, 1))
        v = rng.standard_normal((n, kvh, D)) * rng.choice([0.05, 1, 9], (n, kvh, 1))
        k[0, 0, :16] = 0
        k16, v16 = to_bf16_bits(k), to_bf16_bits(v)
        kc, vc = dev.buffer(nbytes=kvh * cap * RB), dev.buffer(nbytes=kvh * cap * RB)
        kb, vb = dev.buffer(k16), dev.buffer(v16)
        # History in one append, then the chunk.
        dev.run(lambda g: L.q35_op_kv_append_q4(g, kb, vb, kc, vc, 0, cap, kvh, D, n))
        got_k = dev.read(kc, np.uint8).reshape(kvh, cap, RB)[:, :n]
        got_v = dev.read(vc, np.uint8).reshape(kvh, cap, RB)[:, :n]
        for which, got, src in (("k", got_k, k16), ("v", got_v, v16)):
            want, u = encode(src.transpose(1, 0, 2).reshape(-1, D))
            got = got.reshape(-1, RB)
            scales_equal = np.array_equal(got[:, D // 2:], want[:, D // 2:])
            gc = decode(got)
            wc = decode(want)
            bad = gc != wc
            edge = np.abs(u[..., None] - EDGES).min(axis=-1) <= 1e-5 * np.maximum(u, 1)
            ok = scales_equal and not (bad & ~edge).any()
            check(f"append {which} {tag}", ok,
                  f"scales equal {scales_equal}, codes differing {int(bad.sum())} "
                  f"(all on thresholds: {not (bad & ~edge).any()})")
        q = rng.standard_normal((rows, heads, D))
        q16 = to_bf16_bits(q)
        qb = dev.buffer(q16)
        out = dev.buffer(nbytes=rows * heads * D * 2)
        scale = D ** -0.5
        dev.run(lambda g: L.q35_op_attention_q4(g, qb, kc, vc, out, start, rows, cap, heads, kvh,
                                                f32(scale)))
        got = dev.read(out, np.uint16)
        kf = decode(got_k.reshape(-1, RB)).reshape(kvh, n, D)
        vf = decode(got_v.reshape(-1, RB)).reshape(kvh, n, D)
        qf = bf16_float(q16).astype(np.float64).reshape(rows, heads, D)
        exact = np.zeros((rows, heads, D))
        for r in range(rows):
            keys = start + r + 1
            for h in range(heads):
                kv = h // (heads // kvh)
                sc = kf[kv, :keys] @ qf[r, h] * scale
                pr = np.exp(sc - sc.max())
                exact[r, h] = pr @ vf[kv, :keys] / pr.sum()
        err = np.abs(bf16_float(got).astype(np.float64) - exact.reshape(-1)).max()
        top = np.abs(exact).max()
        check(f"attention {tag}", err <= 2 ** -7 * top, f"max abs {err:.3g} of {top:.3g}")
        # One row at a time: append (rewriting the same positions) and attend.
        k1, v1 = dev.buffer(nbytes=kvh * cap * RB), dev.buffer(nbytes=kvh * cap * RB)
        dev.run(lambda g: L.q35_op_kv_append_q4(g, kb, vb, k1, v1, 0, cap, kvh, D, start))
        rows_out = []
        for r in range(rows):
            kr = dev.buffer(k16[start + r:start + r + 1])
            vr = dev.buffer(v16[start + r:start + r + 1])
            qr = dev.buffer(q16[r:r + 1])
            o1 = dev.buffer(nbytes=heads * D * 2)
            dev.run(lambda g: L.q35_op_kv_append_q4(g, kr, vr, k1, v1, start + r, cap, kvh, D, 1))
            dev.run(lambda g: L.q35_op_attention_q4(g, qr, k1, v1, o1, start + r, 1, cap, heads,
                                                    kvh, f32(scale)))
            rows_out.append(dev.read(o1, np.uint16))
        same_cache = (np.array_equal(dev.read(k1, np.uint8), dev.read(kc, np.uint8)) and
                      np.array_equal(dev.read(v1, np.uint8), dev.read(vc, np.uint8)))
        same_out = np.array_equal(np.concatenate(rows_out), got)
        check(f"chunk = one-row steps {tag}", same_cache and same_out,
              f"cache equal {same_cache}, output equal {same_out}")
    print(f"qwen35 nvfp4: {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
