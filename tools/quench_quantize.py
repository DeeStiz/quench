#!/usr/bin/env python3
"""Quench4 offline quantizer: zero-overhead AWQ + full-Hessian ActOrder GPTQ + CDQuant.

Supports layer-by-layer Hessian-aware quantization on:
- LFM3-VL BF16 checkpoints (conv + sliding/full attention, sandwich RMSNorm, BF16 tables)
- Standard GQA BF16 checkpoints (Llama / Qwen3 style, F16 or BF16 tables)
"""
import argparse
import fcntl
import json
import math
from pathlib import Path
import shutil
import struct
import sys

import numpy as np

from affine_fit import (
    HessianQuantizer,
    awq_search_scales,
    dequantize_affine,
    fit_ex,
    fold_norm_scales,
    fold_up_down_scales,
)


def _nocache(file):
    if sys.platform == "darwin":
        fcntl.fcntl(file.fileno(), fcntl.F_NOCACHE, 1)


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def rms_norm(x, weight=None, eps=1e-5, centered=False):
    xf = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    y = xf * inv
    if weight is not None:
        w = weight.astype(np.float32)
        y = y * (1.0 + w if centered else w)
    return y.astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def apply_rope(x, theta=None, rot_dim=None, inv_freq=None, attn_scale=1.0):
    """Apply rotary embedding to [T, H, D] (or its first rot_dim channels)."""
    t, _, d = x.shape
    rot = d if rot_dim is None else rot_dim
    half = rot // 2
    pos = np.arange(t, dtype=np.float32)[:, None]
    if inv_freq is None:
        inv_freq = 1.0 / (float(theta) ** (np.arange(0, rot, 2, dtype=np.float32) / float(d)))
    else:
        inv_freq = np.asarray(inv_freq, dtype=np.float32)
    angles = pos * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x_rot = x[..., :rot]
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    out_rot = np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    if float(attn_scale) != 1.0:
        out_rot = out_rot * float(attn_scale)
    if rot == d:
        return out_rot.astype(np.float32)
    return np.concatenate([out_rot, x[..., rot:]], axis=-1).astype(np.float32)


def _yarn_scale(factor, by):
    return 1.0 if factor <= 1.0 else 0.1 * by * math.log(factor) + 1.0


def _gqa_rope_params(cfg, head_dim):
    """Build (inv_freq, attn_scale) matching get_rope()/qd_decoder_rope_frequencies()."""
    p = cfg.get("rope_parameters")
    if not isinstance(p, dict):
        p = cfg.get("rope_scaling")
    theta = p.get("rope_theta") if isinstance(p, dict) and p.get("rope_theta") is not None else cfg.get("rope_theta")
    if theta is None or float(theta) <= 0.0:
        raise ValueError("config.json: positive rope_theta is required")
    theta = float(theta)
    d = float(head_dim)
    idx = np.arange(0, head_dim // 2, dtype=np.float64)
    freq = theta ** (-2.0 * idx / d)
    attn_scale = 1.0
    if not isinstance(p, dict):
        return freq.astype(np.float32), attn_scale
    if p.get("partial_rotary_factor") is not None and float(p["partial_rotary_factor"]) != 1.0:
        raise ValueError("config.json: partial_rotary_factor != 1.0 is not supported for GQA")
    rtype = p.get("rope_type") or p.get("type")
    if not rtype or rtype == "default":
        return freq.astype(np.float32), attn_scale
    factor = float(p.get("factor") or 0.0)
    orig = int(p.get("original_max_position_embeddings") or 0)
    if factor <= 0.0 or orig <= 0:
        raise ValueError(f"config.json: rope_type '{rtype}' requires positive factor and original_max_position_embeddings")
    slow = freq / factor
    if rtype == "llama3":
        low_f = float(p.get("low_freq_factor") or 0.0)
        high_f = float(p.get("high_freq_factor") or 0.0)
        if low_f <= 0.0 or high_f <= low_f:
            raise ValueError("config.json: llama3 RoPE requires 0 < low_freq_factor < high_freq_factor")
        turns = orig * freq / (2.0 * math.pi)
        mix = np.clip((turns - low_f) / (high_f - low_f), 0.0, 1.0)
        freq = (1.0 - mix) * slow + mix * freq
    elif rtype == "yarn":
        if p.get("truncate") is False:
            raise ValueError("config.json: yarn truncate=false is not supported for dense GQA")
        if theta <= 1.0:
            raise ValueError("config.json: yarn RoPE requires rope_theta > 1")
        beta_fast = float(p["beta_fast"]) if p.get("beta_fast") is not None else 32.0
        beta_slow = float(p["beta_slow"]) if p.get("beta_slow") is not None else 1.0
        low = max(math.floor(d * math.log(orig / (beta_fast * 2.0 * math.pi)) / (2.0 * math.log(theta))), 0.0)
        high = min(math.ceil(d * math.log(orig / (beta_slow * 2.0 * math.pi)) / (2.0 * math.log(theta))), d - 1.0)
        if high == low:
            high += 0.001
        mix = np.clip((idx - low) / (high - low), 0.0, 1.0)
        freq = mix * slow + (1.0 - mix) * freq
        by = float(p.get("mscale") or 0.0)
        all_d = float(p.get("mscale_all_dim") or 0.0)
        default_scale = (_yarn_scale(factor, by) / _yarn_scale(factor, all_d)
                         if (by != 0.0 and all_d != 0.0) else _yarn_scale(factor, 1.0))
        attn_scale = (float(p["attention_factor"]) if p.get("attention_factor") is not None
                      else default_scale)
    else:
        raise ValueError(f"config.json: rope_type '{rtype}' is not supported")
    return freq.astype(np.float32), attn_scale


def gqa_attention(q, k, v, window=None):
    """Causal GQA attention in FP32: q [T, H, D], k/v [T, KV, D] -> [T, H, D]."""
    t, heads, d = q.shape
    kv = k.shape[1]
    rep = heads // kv
    k_rep = np.repeat(k, rep, axis=1).transpose(1, 0, 2)  # [H, T, D]
    v_rep = np.repeat(v, rep, axis=1).transpose(1, 0, 2)
    q_t = q.transpose(1, 0, 2)
    scores = (q_t @ k_rep.transpose(0, 2, 1)) * (d ** -0.5)
    qi = np.arange(t)[:, None]
    ki = np.arange(t)[None, :]
    mask = ki <= qi
    if window is not None:
        mask &= ki > qi - int(window)
    scores = np.where(mask[None, :, :], scores, -1e9)
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    return (probs @ v_rep).transpose(1, 0, 2).astype(np.float32)


class SafeTensorsIndex:
    """Streaming safetensors reader for BF16/F16/F32 checkpoints without keeping weights in RAM."""

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.tensors = {}
        for path in sorted(self.model_dir.glob("*.safetensors")):
            with path.open("rb") as f:
                sz = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(sz))
            base = 8 + sz
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                lo, hi = meta["data_offsets"]
                self.tensors[name] = (path, base + lo, base + hi, meta["dtype"], meta["shape"])

    def raw_bytes(self, name):
        path, lo, hi, _, _ = self.tensors[name]
        with path.open("rb", buffering=0) as f:
            _nocache(f)
            f.seek(lo)
            return f.read(hi - lo)

    def read_f32(self, name, rows=None):
        path, lo, hi, dtype, shape = self.tensors[name]
        if dtype == "BF16":
            raw = self._read_array(path, lo, hi, np.uint16, shape, rows)
            return bf16_to_f32(raw)
        if dtype == "F16":
            raw = self._read_array(path, lo, hi, np.uint16, shape, rows)
            return raw.view(np.float16).astype(np.float32)
        if dtype == "F32":
            return self._read_array(path, lo, hi, np.float32, shape, rows).copy()
        raise ValueError(f"unsupported dtype {dtype} at {name}")

    @staticmethod
    def _read_array(path, lo, hi, np_dtype, shape, rows):
        item = np.dtype(np_dtype).itemsize
        if rows is None:
            with path.open("rb", buffering=0) as f:
                _nocache(f)
                f.seek(lo)
                return np.fromfile(f, dtype=np_dtype, count=(hi - lo) // item).reshape(shape)
        mm = np.memmap(path, dtype=np_dtype, mode="r", offset=lo, shape=tuple(shape))
        return np.ascontiguousarray(mm[rows])


def write_safetensors(path, items):
    """Write {name: (dtype_str, shape_list, bytes_like)} with 16 KiB aligned data start."""
    header = {"__metadata__": {"format": "mlx"}}
    offset = 0
    ordered = []
    for name, (dtype, shape, buf) in items.items():
        mv = memoryview(buf).cast("B")
        end = offset + len(mv)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        ordered.append(mv)
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode()
    hdr_bytes += b" " * (-(len(hdr_bytes) + 8) % 16384)
    with Path(path).open("wb", buffering=0) as f:
        _nocache(f)
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for mv in ordered:
            f.write(mv)
    return offset


def _quench_version():
    return (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()


def _adaptive_damp(damp, k, tokens):
    """Scale Hessian ridge up when token count is below 2*K to avoid rank-deficiency overfit."""
    ratio = float(k) / float(max(tokens, 1))
    return max(float(damp), 0.05 * ratio)


def _quantize_linear(w, x_q, x_fp, bits, group, half, damp=0.05,
                        steps=8, use_gptq=True, cd_sweeps=2, refit_tables=True,
                        compensate=False):
    """Quantize [N, K] weight under full Hessian H_q with optional W_eff compensation."""
    t, k = x_q.shape
    x64 = x_q.astype(np.float64)
    hessian = (x64.T @ x64) / float(t)
    cross_xx = None
    if compensate and x_fp is not None and t >= 4 * k:
        cross_xx = (x_fp.astype(np.float64).T @ x64) / float(t)
    hq = HessianQuantizer(hessian, damp=_adaptive_damp(damp, k, t), cross_xx=cross_xx)
    q, s, b, _ = hq.quantize(w, bits, group=group, half=half, steps=steps,
                             use_gptq=use_gptq, cd_sweeps=cd_sweeps, refit_tables=refit_tables)
    w_hat = dequantize_affine(q, s, b, bits, group=group, half=half)
    return q, s, b, w_hat


def _rel_rmse(xs_fp, xs_q):
    """Relative RMSE across variable-length calibration sequences."""
    err = sum(float(np.sum((a - b) ** 2)) for a, b in zip(xs_fp, xs_q, strict=True))
    ref = sum(float(np.sum(a ** 2)) for a in xs_fp)
    return math.sqrt(err) / max(math.sqrt(ref), 1e-8)


def _lfm3_conv_forward(x_norm, in_w, conv_w, out_w):
    """LFM3 gated depthwise short convolution on a batch of sequences [list of [T, H]]."""
    outs = []
    in_inputs = []
    out_inputs = []
    h_dim = conv_w.shape[0]
    cw = conv_w.reshape(h_dim, -1)
    k_taps = cw.shape[1]
    for seq in x_norm:
        in_inputs.append(seq)
        proj = seq @ in_w.T  # [T, 3H]
        g_in = proj[:, :h_dim]
        g_out = proj[:, h_dim:2 * h_dim]
        val = proj[:, 2 * h_dim:]
        u = g_in * val
        t = seq.shape[0]
        conv_out = np.zeros_like(u)
        for k in range(k_taps):
            age = k_taps - 1 - k
            if age == 0:
                conv_out += u * cw[:, k]
            elif age < t:
                conv_out[age:] += u[:-age] * cw[:, k]
        mixed = g_out * conv_out
        out_inputs.append(mixed)
        outs.append(mixed @ out_w.T)
    return outs, np.vstack(in_inputs), np.vstack(out_inputs)


def _lfm3_attn_forward(x_norm, wq, wk, wv, wg, wo, q_norm, k_norm, tc, kind):
    heads = tc["num_attention_heads"]
    kv = tc["num_key_value_heads"]
    d = tc["head_dim"]
    eps = tc["norm_eps"]
    rope = tc["rope_parameters"][kind]
    theta = float(rope["rope_theta"])
    rot_dim = int(round(d * float(rope.get("partial_rotary_factor", 1.0)))) // 2 * 2
    window = tc["sliding_window"] if kind == "sliding_attention" else None
    outs, qkv_inputs, o_inputs = [], [], []
    for seq in x_norm:
        qkv_inputs.append(seq)
        t = seq.shape[0]
        q = (seq @ wq.T).reshape(t, heads, d)
        k = (seq @ wk.T).reshape(t, kv, d)
        v = (seq @ wv.T).reshape(t, kv, d)
        g = sigmoid(seq @ wg.T)  # [T, heads]
        q = apply_rope(rms_norm(q, q_norm, eps), theta, rot_dim)
        k = apply_rope(rms_norm(k, k_norm, eps), theta, rot_dim)
        ctx = gqa_attention(q, k, v, window=window)
        gated = (ctx * g[:, :, None]).reshape(t, heads * d)
        o_inputs.append(gated)
        outs.append(gated @ wo.T)
    return outs, np.vstack(qkv_inputs), np.vstack(o_inputs)


def _lfm3_ffn_forward(x_norm, w1, w3, w2):
    outs, in_list, down_list = [], [], []
    for seq in x_norm:
        in_list.append(seq)
        h = silu(seq @ w1.T) * (seq @ w3.T)
        down_list.append(h)
        outs.append(h @ w2.T)
    return outs, np.vstack(in_list), np.vstack(down_list)


def _validate_lfm3_quant(bits, embed_bits, group):
    if bits not in (4, 8):
        raise ValueError(f"LFM3 supports only 4- or 8-bit projections (got --bits {bits})")
    if embed_bits not in (4, 8):
        raise ValueError(f"LFM3 supports only 4- or 8-bit embeddings (got --embed-bits {embed_bits})")
    if group not in (32, 64, 128):
        raise ValueError(f"LFM3 supports group sizes 32, 64, or 128 (got --group {group})")


def quantize_lfm3(source, target, sequences, bits=4, embed_bits=8, group=32,
                  use_awq=False, use_gptq=True, cd_sweeps=2, sequential=False,
                  damp=0.05, verbose=True):
    """Convert an LFM3-VL BF16 checkpoint to Quench4 MLX affine format."""
    _validate_lfm3_quant(bits, embed_bits, group)
    source, target = Path(source), Path(target)
    cfg = json.loads((source / "config.json").read_bytes())
    tc = cfg["text_config"]
    reader = SafeTensorsIndex(source)
    src_prefix = "model.language_model."
    dst_prefix = "language_model.model."
    if f"{src_prefix}embed_tokens.weight" not in reader.tensors:
        src_prefix = "language_model.model."
    half = False  # Quench LFM3 binder requires BF16 scales/biases.
    tbl_dtype = "BF16"
    eps = tc["norm_eps"]
    layers = tc["num_hidden_layers"]
    out_tensors = {}
    quant_cfg = {"group_size": group, "bits": bits, "mode": "affine"}

    def store_quant(dst_base, q, s, b, b_width):
        out_tensors[dst_base + ".weight"] = ("U32", list(q.shape), np.ascontiguousarray(q))
        out_tensors[dst_base + ".scales"] = (tbl_dtype, list(s.shape), np.ascontiguousarray(s))
        out_tensors[dst_base + ".biases"] = (tbl_dtype, list(b.shape), np.ascontiguousarray(b))
        if b_width != bits:
            quant_cfg[dst_base] = {"group_size": group, "bits": b_width, "mode": "affine"}

    def store_bf16(dst_name, arr):
        u16 = f32_to_bf16(arr)
        out_tensors[dst_name] = ("BF16", list(u16.shape), u16)

    # 1. Tied embed_tokens (fit directly; also evaluate embeddings on calibration sequences).
    w_emb = reader.read_f32(f"{src_prefix}embed_tokens.weight")
    h_emb = np.ones(w_emb.shape[1], dtype=np.float32)
    q_emb, s_emb, b_emb, _ = fit_ex(w_emb, h_emb, embed_bits, group=group, half=half, steps=8)
    store_quant(f"{dst_prefix}embed_tokens", q_emb, s_emb, b_emb, embed_bits)
    w_emb_hat = dequantize_affine(q_emb, s_emb, b_emb, embed_bits, group=group, half=half)

    x_fp = [w_emb[np.asarray(seq, dtype=np.int64)].copy() for seq in sequences]
    x_q = [w_emb_hat[np.asarray(seq, dtype=np.int64)].copy() for seq in sequences]
    del w_emb, w_emb_hat

    # 2. Sequential layer-by-layer quantization.
    for i in range(layers):
        kind = tc["layer_types"][i]
        sp = f"{src_prefix}layers.{i}."
        dp = f"{dst_prefix}layers.{i}."
        op_norm = reader.read_f32(f"{sp}operator_norm.weight")
        post_op = reader.read_f32(f"{sp}post_operator_norm.weight")
        ffn_norm = reader.read_f32(f"{sp}ffn_norm.weight")
        post_ffn = reader.read_f32(f"{sp}post_ffn_norm.weight")

        xn_fp = [rms_norm(s, op_norm, eps) for s in x_fp]
        xn_q = [rms_norm(s, op_norm, eps) for s in x_q]

        if kind == "conv":
            w_in = reader.read_f32(f"{sp}conv.in_proj.weight")
            w_conv = reader.read_f32(f"{sp}conv.conv.weight")
            w_out = reader.read_f32(f"{sp}conv.out_proj.weight")

            # Teacher pass for layer i operator
            op_fp, in_fp, out_fp = _lfm3_conv_forward(xn_fp, w_in, w_conv, w_out)
            in_q = np.vstack(xn_q)

            # Optional zero-overhead AWQ scaling on operator_norm -> conv.in_proj
            if use_awq:
                s_awq, _, _ = awq_search_scales([w_in], in_q, bits, group=group, half=half)
                op_norm = bf16_to_f32(f32_to_bf16(fold_norm_scales(op_norm, s_awq, centered=False)))
                w_in = w_in * s_awq[None, :]
                xn_q_s = [rms_norm(s, op_norm, eps) for s in x_q]
                in_q = np.vstack(xn_q_s)
                in_fp_s = in_fp / s_awq[None, :]
            else:
                in_fp_s = in_fp
                xn_q_s = xn_q

            q_in, s_in, b_in, w_in_hat = _quantize_linear(
                w_in, in_q, in_fp_s, bits, group, half,
                damp=damp, use_gptq=use_gptq, cd_sweeps=cd_sweeps, compensate=sequential)
            store_quant(f"{dp}conv.in_proj", q_in, s_in, b_in, bits)
            store_bf16(f"{dp}operator_norm.weight", op_norm)
            # Keep conv kernel raw bytes/shape ([H, 1, K] or [H, K, 1] are identical bytes).
            _, _, _, _, cshape = reader.tensors[f"{sp}conv.conv.weight"]
            out_tensors[f"{dp}conv.conv.weight"] = ("BF16", cshape, reader.raw_bytes(f"{sp}conv.conv.weight"))

            # Run quantized conv to get exact input distribution for conv.out_proj
            _, _, out_q_in = _lfm3_conv_forward(xn_q_s, w_in_hat, w_conv, w_out)
            q_out, s_out, b_out, w_out_hat = _quantize_linear(
                w_out, out_q_in, out_fp, bits, group, half,
                damp=damp, use_gptq=use_gptq, cd_sweeps=cd_sweeps, compensate=sequential)
            store_quant(f"{dp}conv.out_proj", q_out, s_out, b_out, bits)
            op_q, _, _ = _lfm3_conv_forward(xn_q_s, w_in_hat, w_conv, w_out_hat)
        else:
            wq = reader.read_f32(f"{sp}self_attn.q_proj.weight")
            wk = reader.read_f32(f"{sp}self_attn.k_proj.weight")
            wv = reader.read_f32(f"{sp}self_attn.v_proj.weight")
            wg = reader.read_f32(f"{sp}self_attn.gate_proj.weight")
            wo = reader.read_f32(f"{sp}self_attn.o_proj.weight")
            qn = reader.read_f32(f"{sp}self_attn.q_norm.weight")
            kn = reader.read_f32(f"{sp}self_attn.k_norm.weight")

            op_fp, qkv_fp, o_fp = _lfm3_attn_forward(
                xn_fp, wq, wk, wv, wg, wo, qn, kn, tc, kind)
            qkv_q = np.vstack(xn_q)

            if use_awq:
                s_awq, _, _ = awq_search_scales(
                    [wq, wk, wv, wg], qkv_q, bits, group=group, half=half)
                op_norm = bf16_to_f32(f32_to_bf16(fold_norm_scales(op_norm, s_awq, centered=False)))
                wq = wq * s_awq[None, :]
                wk = wk * s_awq[None, :]
                wv = wv * s_awq[None, :]
                wg = wg * s_awq[None, :]
                xn_q_s = [rms_norm(s, op_norm, eps) for s in x_q]
                qkv_q = np.vstack(xn_q_s)
                qkv_fp_s = qkv_fp / s_awq[None, :]
            else:
                qkv_fp_s = qkv_fp
                xn_q_s = xn_q

            store_bf16(f"{dp}operator_norm.weight", op_norm)
            store_bf16(f"{dp}self_attn.q_norm.weight", qn)
            store_bf16(f"{dp}self_attn.k_norm.weight", kn)

            t_tok, k_qkv = qkv_q.shape
            h_qkv = (qkv_q.astype(np.float64).T @ qkv_q.astype(np.float64)) / float(t_tok)
            c_qkv = ((qkv_fp_s.astype(np.float64).T @ qkv_q.astype(np.float64)) / float(t_tok)
                     if (sequential and t_tok >= 4 * k_qkv) else None)
            hq_qkv = HessianQuantizer(h_qkv, damp=_adaptive_damp(damp, k_qkv, t_tok),
                                      cross_xx=c_qkv)
            hats = []
            for name, mat in (("q_proj", wq), ("k_proj", wk), ("v_proj", wv), ("gate_proj", wg)):
                qq, sq, bq, _ = hq_qkv.quantize(
                    mat, bits, group=group, half=half, use_gptq=use_gptq, cd_sweeps=cd_sweeps)
                store_quant(f"{dp}self_attn.{name}", qq, sq, bq, bits)
                hats.append(dequantize_affine(qq, sq, bq, bits, group=group, half=half))
            wq_h, wk_h, wv_h, wg_h = hats

            _, _, o_q_in = _lfm3_attn_forward(
                xn_q_s, wq_h, wk_h, wv_h, wg_h, wo, qn, kn, tc, kind)
            qo, so, bo, wo_h = _quantize_linear(
                wo, o_q_in, o_fp, bits, group, half,
                damp=damp, use_gptq=use_gptq, cd_sweeps=cd_sweeps, compensate=sequential)
            store_quant(f"{dp}self_attn.o_proj", qo, so, bo, bits)
            op_q, _, _ = _lfm3_attn_forward(
                xn_q_s, wq_h, wk_h, wv_h, wg_h, wo_h, qn, kn, tc, kind)

        store_bf16(f"{dp}post_operator_norm.weight", post_op)
        x_fp = [a + rms_norm(b, post_op, eps) for a, b in zip(x_fp, op_fp, strict=True)]
        x_q = [a + rms_norm(b, post_op, eps) for a, b in zip(x_q, op_q, strict=True)]

        # FFN block: ffn_norm -> w1 (gate), w3 (up) -> silu(w1)*w3 -> w2 (down) -> post_ffn_norm
        w1 = reader.read_f32(f"{sp}feed_forward.w1.weight")
        w3 = reader.read_f32(f"{sp}feed_forward.w3.weight")
        w2 = reader.read_f32(f"{sp}feed_forward.w2.weight")

        fn_fp = [rms_norm(s, ffn_norm, eps) for s in x_fp]
        fn_q = [rms_norm(s, ffn_norm, eps) for s in x_q]
        ffn_fp, f_in_fp, d_in_fp = _lfm3_ffn_forward(fn_fp, w1, w3, w2)
        f_in_q = np.vstack(fn_q)

        if use_awq:
            # 1) ffn_norm -> {w1, w3}
            s_fn, _, _ = awq_search_scales([w1, w3], f_in_q, bits, group=group, half=half)
            ffn_norm = bf16_to_f32(f32_to_bf16(fold_norm_scales(ffn_norm, s_fn, centered=False)))
            w1 = w1 * s_fn[None, :]
            w3 = w3 * s_fn[None, :]
            fn_q_s = [rms_norm(s, ffn_norm, eps) for s in x_q]
            f_in_q = np.vstack(fn_q_s)
            f_in_fp_s = f_in_fp / s_fn[None, :]
            # 2) w3 (up) -> w2 (down) channel scaling (exact through silu(w1)*w3)
            s_ud, _, _ = awq_search_scales([w2], d_in_fp, bits, group=group, half=half)
            w3, w2 = fold_up_down_scales(w3, w2, s_ud)
            d_in_fp_s = d_in_fp / s_ud[None, :]
        else:
            f_in_fp_s = f_in_fp
            fn_q_s = fn_q
            d_in_fp_s = d_in_fp

        store_bf16(f"{dp}ffn_norm.weight", ffn_norm)
        t_tok, k_ff = f_in_q.shape
        h_ff = (f_in_q.astype(np.float64).T @ f_in_q.astype(np.float64)) / float(t_tok)
        c_ff = ((f_in_fp_s.astype(np.float64).T @ f_in_q.astype(np.float64)) / float(t_tok)
                if (sequential and t_tok >= 4 * k_ff) else None)
        hq_ff = HessianQuantizer(h_ff, damp=_adaptive_damp(damp, k_ff, t_tok), cross_xx=c_ff)
        q1, s1, b1, _ = hq_ff.quantize(w1, bits, group=group, half=half,
                                       use_gptq=use_gptq, cd_sweeps=cd_sweeps)
        q3, s3, b3, _ = hq_ff.quantize(w3, bits, group=group, half=half,
                                       use_gptq=use_gptq, cd_sweeps=cd_sweeps)
        store_quant(f"{dp}feed_forward.w1", q1, s1, b1, bits)
        store_quant(f"{dp}feed_forward.w3", q3, s3, b3, bits)
        w1_h = dequantize_affine(q1, s1, b1, bits, group=group, half=half)
        w3_h = dequantize_affine(q3, s3, b3, bits, group=group, half=half)

        _, _, d_in_q = _lfm3_ffn_forward(fn_q_s, w1_h, w3_h, w2)
        q2, s2, b2, w2_h = _quantize_linear(
            w2, d_in_q, d_in_fp_s, bits, group, half,
            damp=damp, use_gptq=use_gptq, cd_sweeps=cd_sweeps, compensate=sequential)
        store_quant(f"{dp}feed_forward.w2", q2, s2, b2, bits)
        ffn_q, _, _ = _lfm3_ffn_forward(fn_q_s, w1_h, w3_h, w2_h)

        store_bf16(f"{dp}post_ffn_norm.weight", post_ffn)
        x_fp = [a + rms_norm(b, post_ffn, eps) for a, b in zip(x_fp, ffn_fp, strict=True)]
        x_q = [a + rms_norm(b, post_ffn, eps) for a, b in zip(x_q, ffn_q, strict=True)]

        if verbose:
            print(f"LFM3 layer {i:2d}/{layers} ({kind:17s}): rel_rmse={_rel_rmse(x_fp, x_q):.4f}",
                  flush=True)

    # Final norm + non-text tensors (e.g. vision tower copied verbatim so VL metadata stays intact).
    out_tensors[f"{dst_prefix}embedding_norm.weight"] = (
        "BF16", reader.tensors[f"{src_prefix}embedding_norm.weight"][4],
        reader.raw_bytes(f"{src_prefix}embedding_norm.weight"))
    for name, (_, _, _, dtype, shape) in reader.tensors.items():
        if not name.startswith(src_prefix):
            out_tensors[name] = (dtype, shape, reader.raw_bytes(name))

    target.mkdir(parents=True, exist_ok=True)
    write_safetensors(target / "model.safetensors", out_tensors)
    cfg["quantization"] = cfg["quantization_config"] = quant_cfg
    (target / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
               "generation_config.json", "processor_config.json", "special_tokens_map.json"):
        src_f = source / fn
        if src_f.is_file():
            shutil.copyfile(src_f, target / fn)
    (target / "quench_quant.json").write_text(json.dumps(dict(
        quench_version=_quench_version(), base_model=source.name, bits=bits, embed_bits=embed_bits,
        group_size=group, tables=tbl_dtype, awq=use_awq, gptq=use_gptq, cd_sweeps=cd_sweeps,
        sequential=sequential, damp=damp,
        calibration_tokens=sum(len(s) for s in sequences)), indent=2) + "\n")
    if verbose:
        print(f"Wrote Quench4 LFM3 checkpoint to {target}", flush=True)


def quantize_gqa_dense(source, target, sequences, bits=4, embed_bits=8, head_bits=8,
                       group=64, half=True, use_awq=True, use_gptq=True, cd_sweeps=2,
                       sequential=False, damp=0.05, verbose=True):
    """Convert a standard Llama/Qwen3 dense GQA BF16 checkpoint to Quench4."""
    source, target = Path(source), Path(target)
    cfg = json.loads((source / "config.json").read_bytes())
    reader = SafeTensorsIndex(source)
    prefix = "model."
    tbl_dtype = "F16" if half else "BF16"
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    layers = int(cfg["num_hidden_layers"])
    heads = int(cfg["num_attention_heads"])
    kv = int(cfg.get("num_key_value_heads", heads))
    d = int(cfg.get("head_dim", cfg["hidden_size"] // heads))
    rope_freq, rope_scale = _gqa_rope_params(cfg, d)
    out_tensors = {}
    quant_cfg = {"group_size": group, "bits": bits, "mode": "affine"}

    def store_quant(dst_base, q, s, b, b_width):
        out_tensors[dst_base + ".weight"] = ("U32", list(q.shape), np.ascontiguousarray(q))
        out_tensors[dst_base + ".scales"] = (tbl_dtype, list(s.shape), np.ascontiguousarray(s))
        out_tensors[dst_base + ".biases"] = (tbl_dtype, list(b.shape), np.ascontiguousarray(b))
        if b_width != bits:
            quant_cfg[dst_base] = {"group_size": group, "bits": b_width, "mode": "affine"}

    def store_bf16(dst_name, arr):
        u16 = f32_to_bf16(arr)
        out_tensors[dst_name] = ("BF16", list(u16.shape), u16)

    w_emb = reader.read_f32(f"{prefix}embed_tokens.weight")
    q_e, s_e, b_e, _ = fit_ex(w_emb, np.ones(w_emb.shape[1], np.float32), embed_bits,
                              group=group, half=half, steps=8)
    store_quant(f"{prefix}embed_tokens", q_e, s_e, b_e, embed_bits)
    w_emb_hat = dequantize_affine(q_e, s_e, b_e, embed_bits, group=group, half=half)
    x_fp = [w_emb[np.asarray(seq, dtype=np.int64)].copy() for seq in sequences]
    x_q = [w_emb_hat[np.asarray(seq, dtype=np.int64)].copy() for seq in sequences]
    del w_emb, w_emb_hat

    for i in range(layers):
        lp = f"{prefix}layers.{i}."
        in_norm = reader.read_f32(f"{lp}input_layernorm.weight")
        post_norm = reader.read_f32(f"{lp}post_attention_layernorm.weight")
        wq = reader.read_f32(f"{lp}self_attn.q_proj.weight")
        wk = reader.read_f32(f"{lp}self_attn.k_proj.weight")
        wv = reader.read_f32(f"{lp}self_attn.v_proj.weight")
        wo = reader.read_f32(f"{lp}self_attn.o_proj.weight")
        qn = reader.read_f32(f"{lp}self_attn.q_norm.weight") if f"{lp}self_attn.q_norm.weight" in reader.tensors else None
        kn = reader.read_f32(f"{lp}self_attn.k_norm.weight") if f"{lp}self_attn.k_norm.weight" in reader.tensors else None

        def attn_pass(xs, mq, mk, mv, mo):
            outs, ins, o_ins = [], [], []
            for seq in xs:
                ins.append(seq)
                t = seq.shape[0]
                q = (seq @ mq.T).reshape(t, heads, d)
                k = (seq @ mk.T).reshape(t, kv, d)
                v = (seq @ mv.T).reshape(t, kv, d)
                if qn is not None:
                    q = rms_norm(q, qn, eps)
                if kn is not None:
                    k = rms_norm(k, kn, eps)
                q = apply_rope(q, inv_freq=rope_freq, attn_scale=rope_scale)
                k = apply_rope(k, inv_freq=rope_freq, attn_scale=rope_scale)
                ctx = gqa_attention(q, k, v).reshape(t, heads * d)
                o_ins.append(ctx)
                outs.append(ctx @ mo.T)
            return outs, np.vstack(ins), np.vstack(o_ins)

        xn_fp = [rms_norm(s, in_norm, eps) for s in x_fp]
        xn_q = [rms_norm(s, in_norm, eps) for s in x_q]
        a_fp, qkv_fp, o_fp = attn_pass(xn_fp, wq, wk, wv, wo)
        qkv_q = np.vstack(xn_q)

        if use_awq:
            s_a, _, _ = awq_search_scales([wq, wk, wv], qkv_q, bits, group=group, half=half)
            in_norm = bf16_to_f32(f32_to_bf16(fold_norm_scales(in_norm, s_a, centered=False)))
            wq, wk, wv = wq * s_a[None, :], wk * s_a[None, :], wv * s_a[None, :]
            xn_q_s = [rms_norm(s, in_norm, eps) for s in x_q]
            qkv_q = np.vstack(xn_q_s)
            qkv_fp_s = qkv_fp / s_a[None, :]
        else:
            qkv_fp_s, xn_q_s = qkv_fp, xn_q

        store_bf16(f"{lp}input_layernorm.weight", in_norm)
        if qn is not None:
            store_bf16(f"{lp}self_attn.q_norm.weight", qn)
        if kn is not None:
            store_bf16(f"{lp}self_attn.k_norm.weight", kn)

        t_tok, k_qkv = qkv_q.shape
        h_qkv = (qkv_q.astype(np.float64).T @ qkv_q.astype(np.float64)) / float(t_tok)
        c_qkv = ((qkv_fp_s.astype(np.float64).T @ qkv_q.astype(np.float64)) / float(t_tok)
                 if (sequential and t_tok >= 4 * k_qkv) else None)
        hq = HessianQuantizer(h_qkv, damp=_adaptive_damp(damp, k_qkv, t_tok), cross_xx=c_qkv)
        hats = []
        for nm, mat in (("q_proj", wq), ("k_proj", wk), ("v_proj", wv)):
            qq, sq, bq, _ = hq.quantize(mat, bits, group=group, half=half,
                                        use_gptq=use_gptq, cd_sweeps=cd_sweeps)
            store_quant(f"{lp}self_attn.{nm}", qq, sq, bq, bits)
            hats.append(dequantize_affine(qq, sq, bq, bits, group=group, half=half))
        wq_h, wk_h, wv_h = hats
        _, _, o_q_in = attn_pass(xn_q_s, wq_h, wk_h, wv_h, wo)
        qo, so, bo, wo_h = _quantize_linear(
            wo, o_q_in, o_fp, bits, group, half,
            damp=damp, use_gptq=use_gptq, cd_sweeps=cd_sweeps, compensate=sequential)
        store_quant(f"{lp}self_attn.o_proj", qo, so, bo, bits)
        a_q, _, _ = attn_pass(xn_q_s, wq_h, wk_h, wv_h, wo_h)
        x_fp = [a + b for a, b in zip(x_fp, a_fp, strict=True)]
        x_q = [a + b for a, b in zip(x_q, a_q, strict=True)]

        # MLP
        wg = reader.read_f32(f"{lp}mlp.gate_proj.weight")
        wu = reader.read_f32(f"{lp}mlp.up_proj.weight")
        wd = reader.read_f32(f"{lp}mlp.down_proj.weight")
        mn_fp = [rms_norm(s, post_norm, eps) for s in x_fp]
        mn_q = [rms_norm(s, post_norm, eps) for s in x_q]
        m_fp, f_fp, d_fp = _lfm3_ffn_forward(mn_fp, wg, wu, wd)
        f_q = np.vstack(mn_q)

        if use_awq:
            s_m, _, _ = awq_search_scales([wg, wu], f_q, bits, group=group, half=half)
            post_norm = bf16_to_f32(f32_to_bf16(fold_norm_scales(post_norm, s_m, centered=False)))
            wg, wu = wg * s_m[None, :], wu * s_m[None, :]
            mn_q_s = [rms_norm(s, post_norm, eps) for s in x_q]
            f_q = np.vstack(mn_q_s)
            f_fp_s = f_fp / s_m[None, :]
            s_ud, _, _ = awq_search_scales([wd], d_fp, bits, group=group, half=half)
            wu, wd = fold_up_down_scales(wu, wd, s_ud)
            d_fp_s = d_fp / s_ud[None, :]
        else:
            f_fp_s, mn_q_s, d_fp_s = f_fp, mn_q, d_fp

        store_bf16(f"{lp}post_attention_layernorm.weight", post_norm)
        t_tok, k_m = f_q.shape
        h_m = (f_q.astype(np.float64).T @ f_q.astype(np.float64)) / float(t_tok)
        c_m = ((f_fp_s.astype(np.float64).T @ f_q.astype(np.float64)) / float(t_tok)
               if (sequential and t_tok >= 4 * k_m) else None)
        hq_m = HessianQuantizer(h_m, damp=_adaptive_damp(damp, k_m, t_tok), cross_xx=c_m)
        qg, sg, bg, _ = hq_m.quantize(wg, bits, group=group, half=half,
                                      use_gptq=use_gptq, cd_sweeps=cd_sweeps)
        qu, su, bu, _ = hq_m.quantize(wu, bits, group=group, half=half,
                                      use_gptq=use_gptq, cd_sweeps=cd_sweeps)
        store_quant(f"{lp}mlp.gate_proj", qg, sg, bg, bits)
        store_quant(f"{lp}mlp.up_proj", qu, su, bu, bits)
        wg_h = dequantize_affine(qg, sg, bg, bits, group=group, half=half)
        wu_h = dequantize_affine(qu, su, bu, bits, group=group, half=half)
        _, _, d_q_in = _lfm3_ffn_forward(mn_q_s, wg_h, wu_h, wd)
        qd, sd, bd, wd_h = _quantize_linear(
            wd, d_q_in, d_fp_s, bits, group, half,
            damp=damp, use_gptq=use_gptq, cd_sweeps=cd_sweeps, compensate=sequential)
        store_quant(f"{lp}mlp.down_proj", qd, sd, bd, bits)
        m_q, _, _ = _lfm3_ffn_forward(mn_q_s, wg_h, wu_h, wd_h)
        x_fp = [a + b for a, b in zip(x_fp, m_fp, strict=True)]
        x_q = [a + b for a, b in zip(x_q, m_q, strict=True)]
        if verbose:
            print(f"GQA layer {i:2d}/{layers}: rel_rmse={_rel_rmse(x_fp, x_q):.4f}", flush=True)

    fn = reader.read_f32(f"{prefix}norm.weight")
    store_bf16(f"{prefix}norm.weight", fn)
    if "lm_head.weight" in reader.tensors and not cfg.get("tie_word_embeddings", False):
        wh = reader.read_f32("lm_head.weight")
        hn_fp = np.vstack([rms_norm(s, fn, eps) for s in x_fp])
        hn_q = np.vstack([rms_norm(s, fn, eps) for s in x_q])
        qh, sh, bh, _ = _quantize_linear(
            wh, hn_q, hn_fp if sequential else None, head_bits, group, half,
            damp=damp, use_gptq=use_gptq, cd_sweeps=cd_sweeps, compensate=sequential)
        store_quant("lm_head", qh, sh, bh, head_bits)

    target.mkdir(parents=True, exist_ok=True)
    write_safetensors(target / "model.safetensors", out_tensors)
    cfg["quantization"] = cfg["quantization_config"] = quant_cfg
    (target / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
               "generation_config.json", "special_tokens_map.json"):
        src_f = source / fn
        if src_f.is_file():
            shutil.copyfile(src_f, target / fn)


def _calibration_sequences(model_dir, build_dir, calib_files=None, max_tokens=8192):
    """Tokenize calibration text with build/tokenizer_cli into 256-token chunks."""
    import subprocess
    if calib_files:
        corpus = "\n\n".join(Path(p).read_text().strip() for p in calib_files)
    else:
        corpus = Path(__file__).with_name("glimmer_calibration.txt").read_text().strip()
    tok = Path(build_dir) / "tokenizer_cli"
    req = json.dumps({"text": corpus, "special": False}) + "\n"
    out = subprocess.run([tok, model_dir], input=req, text=True, stdout=subprocess.PIPE, check=True)
    ids = json.loads(out.stdout)
    cfg = json.loads((Path(model_dir) / "config.json").read_bytes())
    bos = cfg.get("bos_token_id")
    step = 256
    limit = min(len(ids), max_tokens)
    seqs = []
    for i in range(0, limit, step):
        chunk = ids[i:i + step]
        if len(chunk) < 32 and seqs:
            break
        seqs.append([bos, *chunk] if isinstance(bos, int) else chunk)
    return seqs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="BF16 checkpoint directory")
    ap.add_argument("target", type=Path, help="Output quantized directory")
    ap.add_argument("--bits", type=int, default=4, choices=(3, 4, 5, 6, 8))
    ap.add_argument("--embed-bits", type=int, default=8, choices=(4, 5, 6, 8))
    ap.add_argument("--head-bits", type=int, default=8, choices=(4, 5, 6, 8))
    ap.add_argument("--group", type=int, default=None, choices=(32, 64, 128))
    ap.add_argument("--tables", choices=("f16", "bf16"), default=None)
    ap.add_argument("--calib", nargs="+", type=Path, default=None,
                    help="Calibration text files (default: tools/glimmer_calibration.txt)")
    ap.add_argument("--calib-tokens", type=int, default=8192)
    ap.add_argument("--awq", action="store_true", help="Force AWQ channel scaling on")
    ap.add_argument("--no-awq", action="store_true", help="Disable AWQ channel scaling")
    ap.add_argument("--no-gptq", action="store_true")
    ap.add_argument("--compensate", action="store_true",
                    help="Enable W_eff least-squares compensation (only when T >= 4*K)")
    ap.add_argument("--cd-sweeps", type=int, default=2)
    ap.add_argument("--damp", type=float, default=0.05)
    ap.add_argument("--build-dir", type=Path, default=Path(__file__).resolve().parents[1] / "build")
    args = ap.parse_args()

    cfg = json.loads((args.source / "config.json").read_bytes())
    model_type = cfg.get("model_type", "")
    if model_type == "lfm3_vl":
        group = args.group or 32
        try:
            _validate_lfm3_quant(args.bits, args.embed_bits, group)
        except ValueError as exc:
            ap.error(str(exc))
    else:
        heads = int(cfg["num_attention_heads"])
        d = int(cfg.get("head_dim", cfg["hidden_size"] // heads))
        try:
            _gqa_rope_params(cfg, d)
        except ValueError as exc:
            ap.error(str(exc))
    seqs = _calibration_sequences(args.source, args.build_dir, args.calib, args.calib_tokens)
    if model_type == "lfm3_vl":
        use_awq = args.awq and not args.no_awq
        quantize_lfm3(args.source, args.target, seqs, bits=args.bits, embed_bits=args.embed_bits,
                      group=group, use_awq=use_awq, use_gptq=not args.no_gptq,
                      cd_sweeps=args.cd_sweeps, sequential=args.compensate, damp=args.damp)
    else:
        group = args.group or 64
        half = (args.tables or "f16") == "f16"
        use_awq = (not args.no_awq) if half else (args.awq and not args.no_awq)
        quantize_gqa_dense(args.source, args.target, seqs, bits=args.bits,
                           embed_bits=args.embed_bits, head_bits=args.head_bits, group=group,
                           half=half, use_awq=use_awq, use_gptq=not args.no_gptq,
                           cd_sweeps=args.cd_sweeps, sequential=args.compensate,
                           damp=args.damp)


if __name__ == "__main__":
    main()
