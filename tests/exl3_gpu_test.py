"""Compare packed EXL3 Metal projections with the independent scalar oracle."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from qwen35_ops_test import Device, bf16_float, to_bf16_bits
from trellis_test import hadamard


def dispatch(device, commands):
    def emit(_):
        for name, buffers, params, groups in commands:
            op = device.ops[device.graph.count]
            op.kernel = name.encode()
            op.count = len(buffers)
            op.buffers[:op.count] = buffers
            op.params[:len(params)] = params
            op.groups[:] = (*groups, 1)
            op.width = 256 if name in ("exl3_embed_tokens", "ink_moe_combine_slots",
                                       "expert_plan", "exl3_expert_combine_grouped",
                                       "exl3_q4_combine_grouped") else 128
            device.graph.count += 1
    device.run(emit)


def fixture(path, bits2):
    rows, k, n = 3, 256, 384
    with path.open("rb") as f:
        x, su, sv, words = [np.fromfile(f, np.uint16, count)
                            for count in (rows * k, k, n, k * n * bits2 // 32)]
        expected = np.fromfile(f, np.float32)
    assert expected.size == rows * n and np.all(np.isfinite(expected))
    return x, su, sv, words, expected


def packed(device, book, bits2, data):
    x, su, sv, words, expected = data
    k, n = su.size, sv.size
    rows = x.size // k
    buf = device.buffer
    rot = buf(nbytes=rows * k * 4)
    product = buf(nbytes=rows * n * 4)
    out = buf(np.full(rows * n + 16, 0x5A5A, np.uint16))
    dispatch(device, [
        ("exl3_input", [buf(x), buf(su), rot], [k], (k // 128, rows)),
        ("exl3_product", [rot, buf(words), product], [k, n, bits2, book], (n // 16, rows)),
        ("exl3_output", [product, buf(sv), out], [n], (n // 128, rows)),
    ])
    raw = device.read(out, np.uint16)
    np.testing.assert_array_equal(raw[rows * n:], 0x5A5A)
    # Allow BF16 rounding and a small FP32 reduction error near zero.
    np.testing.assert_allclose(bf16_float(raw[:rows * n]), expected, rtol=.004, atol=1e-5)

    # Multi-row register reuse (rows == 3) must match exl3_product bit-for-bit.
    out_r = buf(np.full(rows * n + 16, 0x5A5A, np.uint16))
    prod_r = buf(nbytes=rows * n * 4)
    dispatch(device, [
        ("exl3_product_r3", [rot, buf(words), prod_r], [k, n, bits2, book], (n // 16, 1)),
        ("exl3_output", [prod_r, buf(sv), out_r], [n], (n // 128, rows)),
    ])
    raw_r = device.read(out_r, np.uint16)
    np.testing.assert_array_equal(raw_r[rows * n:], 0x5A5A)
    np.testing.assert_array_equal(raw_r[:rows * n], raw[:rows * n])

    # NAX 64x64 tiled prefill over non-multiple row counts (9, 16, 65).
    x_rows = x.reshape(rows, k)
    exp_rows = expected.reshape(rows, n)
    w_buf, su_buf, sv_buf = buf(words), buf(su), buf(sv)
    for m in (9, 16, 65):
        idx = np.arange(m) % rows
        xm = np.ascontiguousarray(x_rows[idx])
        want = exp_rows[idx].ravel()
        rot_m = buf(nbytes=m * k * 4)
        prod_m = buf(nbytes=m * n * 4)
        out_m = buf(np.full(m * n + 16, 0x5A5A, np.uint16))
        dispatch(device, [
            ("exl3_input", [buf(xm), su_buf, rot_m], [k], (k // 128, m)),
            ("exl3_product_nax", [rot_m, w_buf, prod_m], [k, n, bits2, book, m],
             (n // 64, (m + 63) // 64)),
            ("exl3_output", [prod_m, sv_buf, out_m], [n], (n // 128, m)),
        ])
        raw_m = device.read(out_m, np.uint16)
        np.testing.assert_array_equal(raw_m[m * n:], 0x5A5A)
        np.testing.assert_allclose(bf16_float(raw_m[:m * n]), want, rtol=.005,
                                   atol=max(2e-4, 1e-3 * float(np.abs(want).max())))
    print(f"EXL3 book {book}, {bits2 / 2:g} bpw matched 1/3/9/16/65 rows")


def rings(rng, count, width, bits):
    # ExLlamaV3 ngram_codec.py rings place the newest symbol in the low
    # bits. The stream here runs LSB first, unlike a linear's 16x16 tiles.
    symbols = rng.integers(1 << bits, size=(count, width), dtype=np.uint32)
    stream = (symbols[..., None] >> np.arange(bits, dtype=np.uint32)) & 1
    words = np.packbits(stream.reshape(count, -1), axis=1, bitorder="little").view("<u2")
    scales = np.exp2(-rng.integers(1, 6, size=(count, 1))).astype(np.float16)
    packed = np.concatenate((scales.view(np.uint16), words), axis=1)
    states = np.zeros_like(symbols)
    for shift in range(0, 16, bits):
        states |= np.roll(symbols, shift // bits, axis=1) << shift
    product = (states & 65535) * np.uint32(0x83DCD12D)
    byte_sum = product.view(np.uint8).reshape(count, width, 4).sum(axis=2, dtype=np.float32)
    mul, bias = np.array([0x1EEE, 0xC931], np.uint16).view(np.float16).astype(np.float32)
    decoded = ((1024 + byte_sum) * mul + bias).astype(np.float16)
    return packed, decoded.astype(np.float32) * scales


def embeddings(device):
    rng = np.random.default_rng(941)
    rows, heads, groups = 3, 16, 8
    ids = np.array([4, 0, 2, 4], np.uint32)
    bias = (rng.integers(-64, 65, (heads, 128)) / 256).astype(np.float16)
    signs = (rng.integers(2, size=(groups, 256)) * 2 - 1).astype(np.float16)
    for bits in range(1, 9):
        ple, x = rings(rng, rows * heads, 128, bits)
        expected = x.reshape(rows, heads, 128) + bias
        table, z = rings(rng, 5 * groups, 256, bits)
        tokens = hadamard(z, 256).reshape(5, groups, 256)[ids] * signs
        if not device:
            continue
        buf = device.buffer
        out = buf(nbytes=expected.size * 2)
        dispatch(device, [
            ("exl3_ple", [buf(ple), buf(bias), out], [bits, rows], (rows * heads, 1)),
        ])
        np.testing.assert_array_equal(device.read(out, np.uint16), to_bf16_bits(expected.ravel()))
        for copies in (1, 4):
            want = np.repeat(tokens, copies, axis=0).ravel()
            out = buf(np.full(want.size + 16, 0x5A5A, np.uint16))
            dispatch(device, [
                ("exl3_embed_tokens", [buf(ids), buf(table), buf(signs), out],
                 [groups * 256, bits, copies], (groups, ids.size)),
            ])
            raw = device.read(out, np.uint16)
            np.testing.assert_array_equal(raw[want.size:], 0x5A5A)
            np.testing.assert_allclose(bf16_float(raw[:want.size]), want, rtol=.004, atol=1e-6)
    if device:
        print("EXL3 PLE and token embeddings matched for 1 through 8 bits")


def experts(device, cases):
    # Build a mixed-width expert bank from the scalar fixtures. Scales and
    # output signs vary by expert, including experts sharing the same tiles.
    x, su, sv, _, _ = cases[0][2]
    k, n = su.size, sv.size
    inputs = x.reshape(-1, k)
    rng = np.random.default_rng(386)
    offsets, words, factors, outputs, expected = [], [], [], [], []
    offset = 0
    for i in range(9):
        book, bits2, (row, left, right, tiles, y) = cases[i % len(cases)]
        np.testing.assert_array_equal(row, x)
        scale = np.float16((-1 if i % 2 else 1) * 2 ** -(i % 3))
        signs = (rng.integers(2, size=n) * 2 - 1).astype(np.float16)
        offsets.append((offset, bits2, book))
        words.append(tiles.view(np.uint32))
        offset += words[-1].size
        factors.append(left.view(np.float16) * scale)
        outputs.append(right.view(np.float16) * signs)
        expected.append(y.reshape(-1, n) * scale * signs)
    ids = np.array([rng.permutation(len(words))[:8] for _ in inputs], np.uint32).ravel()
    if not device:
        return
    buf = device.buffer
    chosen, bank = buf(ids), buf(np.concatenate(words))
    left, right, index = buf(np.stack(factors)), buf(np.stack(outputs)), buf(np.array(offsets, np.uint32))
    slots = ids.size
    for expand in (1, 0):
        src = np.arange(slots) // 8 if expand else np.arange(slots) % len(inputs)
        rot = buf(nbytes=slots * k * 4)
        dots = buf(nbytes=slots * n * 4)
        out = buf(np.full(slots * n + 16, 0x5A5A, np.uint16))
        dispatch(device, [
            ("exl3_expert_input", [buf(inputs if expand else inputs[src]), left, chosen, rot],
             [k, expand], (k // 128, slots)),
            ("exl3_expert_product", [rot, bank, chosen, index, dots], [k, n], (n // 16, slots)),
            ("exl3_expert_output", [dots, right, chosen, out], [n], (n // 128, slots)),
        ])
        raw = device.read(out, np.uint16)
        np.testing.assert_array_equal(raw[slots * n:], 0x5A5A)
        want = np.stack(expected)[ids, src].ravel()
        np.testing.assert_allclose(bf16_float(raw[:slots * n]), want, rtol=.004, atol=1e-5)
        rows = slots // 8
        weights = np.roll(np.arange(1, 9, dtype=np.float32), 3) / 64
        mixed = buf(nbytes=rows * n * 2)
        dispatch(device, [
            ("ink_moe_combine_slots", [out, buf(np.tile(weights, rows)), mixed],
             [n, rows, 8], ((rows * n + 1023) // 1024, 1)),
        ])
        values = bf16_float(raw[:slots * n]).reshape(rows, 8, n)
        total = np.zeros((rows, n), np.float32)
        for i in range(8):
            total += values[:, i] * weights[i]
        np.testing.assert_array_equal(device.read(mixed, np.uint16), to_bf16_bits(total).ravel())
        print(f"EXL3 mixed experts matched {slots} slots, expand={expand}")

    # Grouped NAX expert prefill across 18 rows (144 slots, 9 experts, top-8).
    m = 18
    idx_m = np.arange(m) % len(inputs)
    xm = np.ascontiguousarray(inputs[idx_m])
    ids_m = np.array([rng.permutation(len(words))[:8] for _ in range(m)], np.uint32).ravel()
    slots_m = ids_m.size
    experts_n = len(words)
    active = min(slots_m, experts_n)
    packed_rows = (active + (slots_m - active) // 16) * 16
    max_runs = active + (slots_m - active) // 64
    wts_m = np.tile(np.roll(np.arange(1, 9, dtype=np.float32), 3) / 64, m).astype(np.float32)
    pos = buf(nbytes=slots_m * 4)
    owner = buf(nbytes=(packed_rows // 16) * 4)
    runs = buf(nbytes=(1 + max_runs) * 4)
    source = buf(nbytes=packed_rows * 4)
    rot_g = buf(nbytes=packed_rows * k * 4)
    dots_g = buf(nbytes=packed_rows * n * 4)
    out_g = buf(nbytes=packed_rows * n * 2)
    comb = buf(nbytes=m * n * 2)
    dispatch(device, [
        ("expert_plan", [buf(ids_m), pos, owner, runs, source], [slots_m, experts_n, 8], (1, 1)),
        ("exl3_expert_input_grouped", [buf(xm), left, owner, runs, source, rot_g],
         [k, 1], (k // 128, max_runs)),
        ("exl3_expert_product_grouped", [rot_g, bank, owner, runs, index, dots_g],
         [k, n], (n // 64, max_runs)),
        ("exl3_expert_output_grouped", [dots_g, right, owner, runs, out_g],
         [n], (n // 128, max_runs)),
        ("exl3_expert_combine_grouped", [out_g, pos, buf(wts_m), comb], [n, 8, m],
         ((m * (n // 4) + 255) // 256, 1)),
    ])
    pos_host = device.read(pos, np.uint32)
    out_g_host = bf16_float(device.read(out_g, np.uint16)).reshape(packed_rows, n)
    exp_all = np.stack(expected)
    want_comb = np.zeros((m, n), np.float32)
    for r in range(m):
        for s in range(8):
            slot = r * 8 + s
            e = ids_m[slot]
            got_row = out_g_host[pos_host[slot]]
            ref_row = exp_all[e, idx_m[r]]
            np.testing.assert_allclose(got_row, ref_row, rtol=.005,
                                       atol=max(2e-4, 1e-3 * float(np.abs(ref_row).max())))
            want_comb[r] += got_row * wts_m[slot]
    np.testing.assert_array_equal(device.read(comb, np.uint16), to_bf16_bits(want_comb).ravel())
    # Also verify Qwen4 grouped expert combine (exl3_q4_combine_grouped).
    q4_m = 4
    q4_h = 2048
    q4_slots = q4_m * 8
    q4_pos = rng.permutation(q4_slots).astype(np.uint32)
    q4_exp = to_bf16_bits(rng.normal(0, 0.5, (q4_slots, q4_h)).astype(np.float32))
    q4_prob = to_bf16_bits(rng.uniform(0.05, 0.25, q4_slots).astype(np.float32))
    q4_sh = to_bf16_bits(rng.normal(0, 0.5, (q4_m, q4_h)).astype(np.float32))
    q4_gate = to_bf16_bits(rng.normal(0, 1.0, q4_m).astype(np.float32))
    q4_out = buf(nbytes=q4_m * q4_h * 2)
    dispatch(device, [
        ("exl3_q4_combine_grouped",
         [buf(q4_exp), buf(q4_pos), buf(q4_prob), buf(q4_sh), buf(q4_gate), q4_out],
         [q4_m], ((q4_m * q4_h + 255) // 256, 1)),
    ])
    exp_f = bf16_float(q4_exp)
    prob_f = bf16_float(q4_prob)
    sh_f = bf16_float(q4_sh)
    gate_f = bf16_float(q4_gate)
    want_q4 = np.zeros((q4_m, q4_h), np.float32)
    def bf16(x):
        return bf16_float(to_bf16_bits(np.asarray(x, dtype=np.float32)))
    for r in range(q4_m):
        acc = np.zeros(q4_h, np.float32)
        for j in range(8):
            s = r * 8 + j
            acc += exp_f[q4_pos[s]] * prob_f[s]
        exp_g = bf16(np.exp(np.abs(gate_f[r])))
        lower = bf16(1.0 / bf16(1.0 + exp_g))
        g_sig = lower if gate_f[r] < 0 else bf16(1.0 - lower)
        res = bf16(sh_f[r] * g_sig)
        want_q4[r] = bf16(bf16(acc) + res)
    np.testing.assert_array_equal(device.read(q4_out, np.uint16), to_bf16_bits(want_q4).ravel())
    print(f"EXL3 grouped experts NAX matched {m} rows ({slots_m} slots) and Q4 combine")


def plain(device):
    # A tied half-precision embedding and head, including the last partial group.
    n, k = 259, 192
    ids = np.array([n - 1, 0, 128], np.uint32)
    w = (np.random.default_rng(28).integers(-32, 33, (n, k)) / 32).astype(np.float16)
    weights = device.buffer(w)
    embed = device.buffer(nbytes=ids.size * k * 2)
    out = device.buffer(nbytes=ids.size * n * 2)
    dispatch(device, [
        ("decoder_f16_embed", [device.buffer(ids), weights, embed], [k], (2, ids.size)),
        ("decoder_f16_linear", [embed, weights, out], [k, n], ((n + 3) // 4, ids.size)),
    ])
    np.testing.assert_array_equal(bf16_float(device.read(embed, np.uint16)), w[ids].ravel())
    expected = w[ids].astype(np.float32) @ w.astype(np.float32).T
    np.testing.assert_allclose(bf16_float(device.read(out, np.uint16)), expected.ravel(), rtol=.004)
    # Also exercise decoder_f16_linear_nax with non-multiple N=259 and m=19 rows.
    ids19 = np.tile(ids, 7)[:19]
    emb19 = device.buffer(nbytes=ids19.size * k * 2)
    out19 = device.buffer(np.full(ids19.size * n + 16, 0x5A5A, np.uint16))
    dispatch(device, [
        ("decoder_f16_embed", [device.buffer(ids19), weights, emb19], [k], (2, ids19.size)),
        ("decoder_f16_linear_nax", [emb19, weights, out19], [k, n, ids19.size],
         ((n + 63) // 64, (ids19.size + 63) // 64)),
    ])
    raw19 = device.read(out19, np.uint16)
    np.testing.assert_array_equal(raw19[ids19.size * n:], 0x5A5A)
    exp19 = w[ids19].astype(np.float32) @ w.astype(np.float32).T
    np.testing.assert_allclose(bf16_float(raw19[:ids19.size * n]), exp19.ravel(), rtol=.004)
    print("F16 embedding, linear, and NAX linear matched")


def bench(device):
    def time_cmds(commands, reps=30):
        device.graph.count = 0
        for name, buffers, params, groups in commands:
            op = device.ops[device.graph.count]
            op.kernel = name.encode()
            op.count = len(buffers)
            op.buffers[:op.count] = buffers
            op.params[:len(params)] = params
            op.groups[:] = (*groups, 1)
            op.width = 256 if name in ("exl3_embed_tokens", "ink_moe_combine_slots",
                                       "expert_plan", "exl3_expert_combine_grouped",
                                       "exl3_q4_combine_grouped") else 128
            device.graph.count += 1
        for i in range(device.graph.count):
            o = device.ops[i]
            sig = device.lib.qd_lookup(o.kernel)
            assert sig, o.kernel
            mask = ((1 << o.count) - 1) & ~sig.contents.writes
            assert device.lib.stage_op_with_read_mask(o.kernel, o.buffers, o.count, o.params,
                                                      o.groups[0], o.groups[1], o.groups[2],
                                                      o.width, mask) == 0, o.kernel
        for _ in range(5):
            assert device.lib.stage_run_range(0, device.graph.count) >= 0
        samples = [device.lib.stage_run_range(0, device.graph.count) for _ in range(reps)]
        device.lib.stage_truncate_ops(0)
        return float(np.median(samples)) * 1e3

    rng = np.random.default_rng(2026)
    buf = device.buffer
    k, n = 2048, 2048
    max_rows = 512
    rot = buf(rng.normal(0, 0.25, (max_rows, k)).astype(np.float32))
    out = buf(nbytes=max_rows * n * 4)
    for label, book, bits2 in (("4.0bpw mul1", 2, 8), ("3.0bpw MCG", 1, 6), ("2.5bpw mul1", 2, 5)):
        words = buf(rng.integers(0, 1 << 32, (k // 16) * (n // 16) * (4 * bits2), dtype=np.uint32))
        t1 = time_cmds([("exl3_product", [rot, words, out], [k, n, bits2, book], (n // 16, 1))])
        t8_old = time_cmds([("exl3_product", [rot, words, out], [k, n, bits2, book], (n // 16, 8))])
        t8_new = time_cmds([("exl3_product_r8", [rot, words, out], [k, n, bits2, book], (n // 16, 1))])
        t512_old = time_cmds([("exl3_product", [rot, words, out], [k, n, bits2, book], (n // 16, 512))], reps=10)
        t512_new = time_cmds([("exl3_product_nax", [rot, words, out], [k, n, bits2, book, 512], (n // 64, 512 // 64))])
        print(f"BENCH dense {k}x{n} {label}: "
              f"r=1 {t1:.3f}ms | r=8 {t8_old:.3f}->{t8_new:.3f}ms ({t8_old/t8_new:.2f}x) | "
              f"r=512 {t512_old:.3f}->{t512_new:.3f}ms ({t512_old/t512_new:.2f}x)")

    # MoE 256 experts, top-8, K=2048, N=512, 4.0 bpw, 256 rows (2048 slots)
    m, e_n, top_k, mk, mn = 256, 256, 8, 2048, 512
    slots = m * top_k
    tile_words = (mk // 16) * (mn // 16) * 32
    bank = buf(rng.integers(0, 1 << 32, e_n * tile_words, dtype=np.uint32))
    offsets = np.zeros((e_n, 3), dtype=np.uint32)
    offsets[:, 0] = np.arange(e_n, dtype=np.uint32) * tile_words
    offsets[:, 1] = 8
    offsets[:, 2] = 2
    idx_buf = buf(offsets)
    x_m = buf(to_bf16_bits(rng.normal(0, 0.25, (m, mk)).astype(np.float32)))
    su_e = buf((rng.integers(2, size=(e_n, mk)) * 2 - 1).astype(np.float16))
    sv_e = buf((rng.integers(2, size=(e_n, mn)) * 2 - 1).astype(np.float16))
    ids = buf(np.array([rng.permutation(e_n)[:top_k] for _ in range(m)], dtype=np.uint32).ravel())
    active = min(slots, e_n)
    packed_rows = (active + (slots - active) // 16) * 16
    max_runs = active + (slots - active) // 64
    rot_s = buf(nbytes=packed_rows * mk * 4)
    dots_s = buf(nbytes=packed_rows * mn * 4)
    out_s = buf(nbytes=packed_rows * mn * 2)
    pos = buf(nbytes=slots * 4)
    owner = buf(nbytes=(packed_rows // 16) * 4)
    runs = buf(nbytes=(1 + max_runs) * 4)
    source = buf(nbytes=packed_rows * 4)
    t_moe_old = time_cmds([
        ("exl3_expert_input", [x_m, su_e, ids, rot_s], [mk, 1], (mk // 128, slots)),
        ("exl3_expert_product", [rot_s, bank, ids, idx_buf, dots_s], [mk, mn], (mn // 16, slots)),
        ("exl3_expert_output", [dots_s, sv_e, ids, out_s], [mn], (mn // 128, slots)),
    ], reps=10)
    t_moe_new = time_cmds([
        ("expert_plan", [ids, pos, owner, runs, source], [slots, e_n, top_k], (1, 1)),
        ("exl3_expert_input_grouped", [x_m, su_e, owner, runs, source, rot_s], [mk, 1], (mk // 128, max_runs)),
        ("exl3_expert_product_grouped", [rot_s, bank, owner, runs, idx_buf, dots_s], [mk, mn], (mn // 64, max_runs)),
        ("exl3_expert_output_grouped", [dots_s, sv_e, owner, runs, out_s], [mn], (mn // 128, max_runs)),
    ], reps=10)
    print(f"BENCH MoE {m} rows ({slots} slots, {e_n}E) {mk}x{mn} 4bpw: "
          f"ungrouped {t_moe_old:.3f}ms -> grouped NAX {t_moe_new:.3f}ms ({t_moe_old/t_moe_new:.2f}x)")

    # Plain FP16 2048x4096, 512 rows
    fk, fn = 2048, 4096
    fx = buf(to_bf16_bits(rng.normal(0, 0.25, (512, fk)).astype(np.float32)))
    fw = buf(rng.normal(0, 0.25, (fn, fk)).astype(np.float16))
    fy = buf(nbytes=512 * fn * 2)
    t_f16_old = time_cmds([("decoder_f16_linear", [fx, fw, fy], [fk, fn], ((fn + 3) // 4, 512))], reps=10)
    t_f16_new = time_cmds([("decoder_f16_linear_nax", [fx, fw, fy], [fk, fn, 512], ((fn + 63) // 64, 512 // 64))])
    print(f"BENCH F16 {fk}x{fn} r=512: linear {t_f16_old:.3f}ms -> NAX {t_f16_new:.3f}ms ({t_f16_old/t_f16_new:.2f}x)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--lib", default="build/stages.metallib")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    host, lib = "build/stage_device.dylib", args.lib
    assert Path(host).is_file() and Path(lib).is_file()
    device = None if args.dry_run else Device(host, lib)
    try:
        if device:
            assert device.lib.qd_decoder_register() == 0
            plain(device)
        embeddings(device)
        with tempfile.TemporaryDirectory(dir="build") as tmp:
            subprocess.run(["build/exl3_decode_test", tmp], check=True)
            cases = []
            for book, bits2 in ((0, 8), (1, 6), (2, 5), (2, 16), (0, 12)):
                data = fixture(Path(tmp) / f"exl3-{book}-{bits2}.bin", bits2)
                cases.append((book, bits2, data))
                if device:
                    packed(device, book, bits2, data)
            experts(device, cases)
        if device and args.bench:
            bench(device)
    finally:
        if device:
            device.lib.stage_close()


if __name__ == "__main__":
    main()
