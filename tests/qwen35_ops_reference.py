"""Per-op references for src/qwen35_ops.metal, from MLX on the CPU device.

Usage: python tests/qwen35_ops_reference.py OUT_DIR

Writes OUT_DIR/ops.npz (inputs and expected outputs; BF16 arrays as uint16 bit
patterns) and OUT_DIR/ops.json (shapes and parameters). The references are the
mlx_lm code paths the Qwen3.5 adapter follows (qwen3_5.py, qwen3_next.py,
gated_delta.py) and acemusic/lm/flash_loop.py's Boundary math, at the production
head geometry (attention 8/2 heads of 256 with 64 rotary channels, GatedDeltaNet
16/16 heads of 128, conv kernel 4). tests/qwen35_ops_test.py runs the kernels
on the GPU and compares. Small random inputs only; never loads a checkpoint.
"""
import json
import math
from pathlib import Path
import sys

import mlx.core as mx

mx.set_default_device(mx.cpu)

import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm.models.activations import swiglu  # noqa: E402
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk  # noqa: E402
from mlx_lm.models.qwen3_next import Qwen3NextRMSNormGated  # noqa: E402

BF = mx.bfloat16
arrays, cases = {}, []


def bits(a):
    a = mx.array(a)
    if a.dtype == BF:
        return np.array(a.view(mx.uint16))
    return np.array(a)


def put(case, name, a):
    key = f"{case}.{name}"
    arrays[key] = bits(a)
    return key


def randn(shape, scale=1.0, key=None):
    return (mx.random.normal(shape, key=key) * scale).astype(BF)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    mx.random.seed(1234)
    eps = 1e-6

    # Offset RMSNorm over strided q heads (q_proj output: 8 heads of query + gate).
    rows, heads, D = 5, 8, 256
    qp = randn((rows, heads * 2 * D))
    w = randn((D,), 0.1)
    queries = qp.reshape(1, rows, heads, 2 * D)[..., :D]
    ref = mx.fast.rms_norm(queries, (w + 1.0), eps)  # mlx_lm sanitize: w + 1 in BF16
    cases.append({"op": "rmsnorm", "name": "q_norm_offset", "n": D, "eps": eps, "flags": 1,
                  "vectors": rows * heads, "heads": heads, "in_row": heads * 2 * D, "in_head": 2 * D,
                  "out_row": heads * D, "out_head": D, "x": put("q_norm", "x", qp),
                  "w": put("q_norm", "w", w), "expect": put("q_norm", "out", ref.reshape(-1))})

    # Residual add + offset RMSNorm (decoder layer), hidden 2048.
    H = 2048
    x, r, w = randn((rows, H)), randn((rows, H)), randn((H,), 0.1)
    h = x + r
    cases.append({"op": "add_rmsnorm", "name": "add_norm", "H": H, "eps": eps, "rows": rows,
                  "x": put("add", "x", x), "r": put("add", "r", r), "w": put("add", "w", w),
                  "expect_sum": put("add", "sum", h),
                  "expect": put("add", "normed", mx.fast.rms_norm(h, w + 1.0, eps))})

    # Partial rotary (64 of 256, theta 1e7) at positions 37..41, as nn.RoPE.
    pos0, rot, theta = 37, 64, 1e7
    xq = randn((rows, heads, D))
    rope = nn.RoPE(rot, traditional=False, base=theta)
    ref = rope(xq.transpose(1, 0, 2)[None], offset=pos0)[0].transpose(1, 0, 2)
    cases.append({"op": "rope", "name": "rope_q", "heads": heads, "head_stride": D,
                  "row_stride": heads * D, "rot": rot, "pos0": pos0, "theta": theta, "rows": rows,
                  "x": put("rope", "x", xq), "expect": put("rope", "out", ref)})
    # Far position (the loop table's last rows).
    ref = rope(xq.transpose(1, 0, 2)[None], offset=24000)[0].transpose(1, 0, 2)
    cases.append({"op": "rope", "name": "rope_far", "heads": heads, "head_stride": D,
                  "row_stride": heads * D, "rot": rot, "pos0": 24000, "theta": theta, "rows": rows,
                  "x": put("rope_far", "x", xq), "expect": put("rope_far", "out", ref)})

    # Gated GQA attention: causal prefill chunk after 37 cached keys, a decode row,
    # and the bidirectional (no mask) variant.
    kvh, cap = 2, 64

    def attention(name, q_rows, start, mode, D, heads, kvh):
        keys = start + q_rows if mode != "bidir" else 23
        q = randn((q_rows, heads, D))
        k = randn((keys, kvh, D))
        v = randn((keys, kvh, D))
        scale = D ** -0.5
        mask = "causal" if mode == "causal" else None
        ref = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None], k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None],
            scale=scale, mask=mask)[0].transpose(1, 0, 2)
        kc = mx.zeros((kvh, cap, D), dtype=BF)
        kc[:, :keys] = k.transpose(1, 0, 2)
        vc = mx.zeros((kvh, cap, D), dtype=BF)
        vc[:, :keys] = v.transpose(1, 0, 2)
        cases.append({"op": "attention", "name": name, "pos0": start, "rows": q_rows, "cap": cap,
                      "heads": heads, "kv_heads": kvh, "D": D, "scale": scale,
                      "kv_len": keys if mode == "bidir" else 0,
                      "q": put(name, "q", q), "k_cache": put(name, "kc", kc),
                      "v_cache": put(name, "vc", vc), "expect": put(name, "out", ref)})

    attention("attn_prefill", 5, 37, "causal", D, heads, kvh)
    attention("attn_decode", 1, 41, None, D, heads, kvh)
    attention("attn_bidir", 6, 0, "bidir", D, heads, kvh)

    # KV append into a [kv_heads, cap, D] cache at positions 37..41.
    k, v = randn((rows, kvh, D)), randn((rows, kvh, D))
    kc = mx.zeros((kvh, cap, D), dtype=BF)
    kc[:, pos0:pos0 + rows] = k.transpose(1, 0, 2)
    vc = mx.zeros((kvh, cap, D), dtype=BF)
    vc[:, pos0:pos0 + rows] = v.transpose(1, 0, 2)
    cases.append({"op": "kv_append", "name": "kv_append", "start": pos0, "cap": cap,
                  "kv_heads": kvh, "D": D, "rows": rows, "k": put("kva", "k", k),
                  "v": put("kva", "v", v), "expect_k": put("kva", "kc", kc),
                  "expect_v": put("kva", "vc", vc)})

    # Output gate: o_proj input = attention * sigmoid(gate).
    att = randn((rows, heads * D))
    gate = qp.reshape(rows, heads, 2 * D)[..., D:].reshape(rows, heads * D)
    cases.append({"op": "gate_mul", "name": "gate_mul", "width": heads * D, "D": D,
                  "g_row": heads * 2 * D, "g_head": 2 * D, "g_off": D, "rows": rows,
                  "a": put("gate", "a", att), "gate": put("gate", "g", qp),
                  "expect": put("gate", "out", att * mx.sigmoid(gate))})

    # SiLU-GLU.
    I = 6144
    gt, upv = randn((rows, I)), randn((rows, I))
    cases.append({"op": "swiglu", "name": "swiglu", "count": rows * I,
                  "gate": put("glu", "g", gt), "up": put("glu", "u", upv),
                  "expect": put("glu", "out", swiglu(gt, upv))})

    # GatedDeltaNet conv: concat(state, qkv) -> depthwise conv1d -> SiLU, new state.
    Hk, Hv, Dk, Dv, K = 16, 16, 128, 128, 4
    C = 2 * Hk * Dk + Hv * Dv
    qkv = randn((1, rows, C))
    state = randn((1, K - 1, C))
    w_hf = randn((C, 1, K), 0.5)  # HF layout
    conv = nn.Conv1d(C, C, K, groups=C, bias=False, padding=0)
    conv.weight = w_hf.moveaxis(2, 1)  # mlx_lm sanitize
    conv_input = mx.concatenate([state, qkv], axis=1)
    conv_out = nn.silu(conv(conv_input))
    cases.append({"op": "conv_silu", "name": "conv_silu", "rows": rows, "C": C, "K": K,
                  "x": put("conv", "x", qkv), "w": put("conv", "w", w_hf),
                  "state": put("conv", "state", state),
                  "expect": put("conv", "out", conv_out),
                  "expect_state": put("conv", "state_out", conv_input[:, -(K - 1):])})

    # GatedDeltaNet recurrence from a nonzero state (normalize_qk + gated_delta_update).
    a = randn((1, rows, Hv))
    b = randn((1, rows, Hv))
    A_log = mx.log(mx.random.uniform(1, 16, (Hv,))).astype(BF)
    dt_bias = randn((Hv,), 0.5)
    s0 = mx.random.normal((1, Hv, Dv, Dk)) * 0.05
    qs, ks, vs = mx.split(conv_out, [Hk * Dk, 2 * Hk * Dk], -1)
    qs = qs.reshape(1, rows, Hk, Dk)
    ks = ks.reshape(1, rows, Hk, Dk)
    vs = vs.reshape(1, rows, Hv, Dv)
    qn, kn = normalize_qk(qs, ks, inv_scale=Dk ** -0.5, eps=1e-6)
    y, s1 = gated_delta_update(qn, kn, vs, a, b, A_log, dt_bias, s0)
    cases.append({"op": "gdn_recur", "name": "gdn_recur", "rows": rows, "Hk": Hk, "Hv": Hv,
                  "Dk": Dk, "Dv": Dv, "x_row": C, "eps": 1e-6,
                  "conv": put("gdn", "conv", conv_out), "a": put("gdn", "a", a),
                  "b": put("gdn", "b", b), "A_log": put("gdn", "A_log", A_log),
                  "dt_bias": put("gdn", "dt_bias", dt_bias), "state": put("gdn", "s0", s0),
                  "expect": put("gdn", "y", y), "expect_state": put("gdn", "s1", s1)})

    # Gated RMSNorm on the recurrence output with the z projection.
    z = randn((1, rows, Hv, Dv))
    gnorm = Qwen3NextRMSNormGated(Dv, eps=eps)
    gnorm.weight = randn((Dv,), 0.3) + 1.0
    cases.append({"op": "gated_rmsnorm", "name": "gated_rmsnorm", "Dv": Dv, "eps": eps,
                  "heads": Hv, "z_row": Hv * Dv, "rows": rows, "y": put("gn", "y", y),
                  "z": put("gn", "z", z), "w": put("gn", "w", gnorm.weight),
                  "expect": put("gn", "out", gnorm(y, z))})

    # Loop boundary (flash_loop Boundary): first visit from the initial table at
    # positions 37.., then a later visit on new hidden rows, orthoinj and additive.
    proj_w = randn((H, H), 0.02)
    dtb, loga = randn((H,), 0.5), randn((H,), 0.5)
    step = nn.softplus(dtb.astype(mx.float32))
    scale_v = step.astype(BF)
    decay_v = mx.exp(-step * mx.exp(loga.astype(mx.float32))).astype(BF)
    initial = randn((64, H), 1 / math.sqrt(H))
    hid = randn((1, rows, H))
    hid2 = randn((1, rows, H))

    def boundary(hidden, write, first, ortho):
        if first:
            write = (hidden @ proj_w.T) * scale_v
            state = initial[pos0:pos0 + rows]
        else:
            state = hidden
        retained = state * decay_v
        if ortho:
            value, anchor = retained.astype(mx.float32), write.astype(mx.float32)
            coefficient = (value * anchor).sum(axis=-1, keepdims=True) / (
                (anchor * anchor).sum(axis=-1, keepdims=True) + 1e-6)
            retained = (value - coefficient * anchor).astype(retained.dtype)
        return retained + write, write

    for ortho in (1, 0):
        out1, write = boundary(hid, None, True, ortho)
        out2, _ = boundary(hid2, write, False, ortho)
        name = f"loop_{'ortho' if ortho else 'add'}"
        cases.append({"op": "loop_boundary", "name": name, "H": H, "rows": rows, "pos0": pos0,
                      "ortho": ortho, "eps": 1e-6, "h": put(name, "h", hid),
                      "h2": put(name, "h2", hid2), "proj_w": put(name, "pw", proj_w),
                      "proj": put(name, "proj", hid @ proj_w.T),
                      "initial": put(name, "init", initial),
                      "scale": put(name, "scale", scale_v), "decay": put(name, "decay", decay_v),
                      "dt_bias": put(name, "dtb", dtb), "log_a": put(name, "loga", loga),
                      "expect_write": put(name, "write", write),
                      "expect": put(name, "out1", out1), "expect2": put(name, "out2", out2)})

    # Linear (BF16, MLX matmul) for 1, 5 and 9 rows, and the restricted-range head.
    for M in (1, 5, 9):
        xl, wl = randn((M, H)), randn((1000, H), 0.05)
        cases.append({"op": "linear", "name": f"linear_{M}", "K": H, "N": 1000, "M": M,
                      "x": put(f"lin{M}", "x", xl), "w": put(f"lin{M}", "w", wl),
                      "expect": put(f"lin{M}", "out", xl @ wl.T)})

    # Embedding gather.
    table = randn((300, H))
    ids = mx.array([5, 299, 0, 17, 5], dtype=mx.uint32)
    cases.append({"op": "embed", "name": "embed", "H": H, "rows": 5, "ids": put("emb", "ids", ids),
                  "table": put("emb", "table", table), "expect": put("emb", "out", table[ids])})

    # NemoChonk shares one KV head across sixteen query heads. Exercise
    # both ends of the dynamic width path without changing the earlier fixtures.
    attention("attn_mqa", 7, 0, "causal", 256, 16, 1)
    attention("attn_narrow", 5, 37, "causal", 32, 4, 2)
    attention("attn_bidir_tail", 6, 0, "bidir", 224, 4, 2)

    np.savez(out / "ops.npz", **arrays)
    (out / "ops.json").write_text(json.dumps(cases, indent=1))
    print(json.dumps({"cases": len(cases), "arrays": len(arrays), "out": str(out)}))


if __name__ == "__main__":
    main()
