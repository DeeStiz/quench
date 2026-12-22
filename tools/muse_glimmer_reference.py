#!/usr/bin/env python3
"""Independent MLX reference oracle for Muse Glimmer 1.5 checkpoints.

Reads the shards of a packed INT4 file (fractional_q4, (q + offset) * scale) or
of an MLX affine conversion (q * scale + bias, with the widths taken from the
tensor shapes) one matrix at a time and follows modeling_muse_glimmer.py
op-for-op, in BF16/FP32 or with --dtype float32 in FP32 throughout.
Supports generating greedy token IDs, teacher-forced logits/KL checks, and
saving per-layer residual taps for bisecting against Quench.
Use --device cpu with float32: MLX's FP32 has been wrong on the M5 GPU.
"""
import argparse
import json
import math
from pathlib import Path
import struct

import mlx.core as mx
import numpy as np


class ShardReader:
    """Tensors read from the shards on request and not kept."""

    TYPES = {"U8": (np.uint8, None), "U32": (np.uint32, None), "F16": (np.uint16, mx.float16),
             "BF16": (np.uint16, mx.bfloat16)}

    def __init__(self, model_dir: str):
        self.index = {}
        for path in sorted(Path(model_dir).glob("*.safetensors")):
            with open(path, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
            data = np.memmap(path, np.uint8, "r")
            for name, t in header.items():
                if name != "__metadata__":
                    begin, end = (8 + size + o for o in t["data_offsets"])
                    self.index[name] = (data, begin, end, t["dtype"], t["shape"])
        names = ("model.language_model.", "language_model.model.", "model.")
        self.text = next(p for p in names if f"{p}norm.weight" in self.index)
        self.affine = f"{self.text}embed_tokens.scales" in self.index
        self.head = next(p for p in ("lm_head", "language_model.lm_head")
                         if any(k.startswith(f"{p}.") for k in self.index))

    def get(self, name: str, rows=slice(None)) -> mx.array:
        data, begin, end, dtype, shape = self.index[name]
        store, view = self.TYPES[dtype]
        # The copy also aligns a tensor that starts at an odd byte.
        a = mx.array(np.frombuffer(data[begin:end].tobytes(), store).reshape(shape)[rows])
        return a.view(view) if view else a

    def matrix(self, module: str, K: int, dtype, rows=slice(None)) -> mx.array:
        """The dense [N, K] weight, or some of its rows, computed in FP32."""
        if self.affine:
            w, scales, biases = (self.get(f"{module}.{leaf}", rows)
                                 for leaf in ("weight", "scales", "biases"))
            # The shapes give the format, independently of config.json.
            bits, group = w.shape[1] * 32 // K, K // scales.shape[1]
            parts = []
            # MLX's CPU fallback makes one integer per bit for 5 and 6-bit codes.
            for i in range(0, w.shape[0], 16384):
                s, b = (x[i:i + 16384].astype(mx.float32) for x in (scales, biases))
                parts.append(mx.dequantize(w[i:i + 16384], s, b, group, bits).astype(dtype))
                mx.eval(parts[-1])
            return mx.concatenate(parts)
        packed = self.get(f"{module}.weight_packed", rows)  # uint8 [N, K/2]
        scale = self.get(f"{module}.weight_scale", rows).astype(mx.float32)  # float16 [N, K/256]
        offset = self.get(f"{module}.weight_offset", rows).astype(mx.float32)  # float16 [N, K/256]
        N = packed.shape[0]
        q_even = (packed & 0x0F).astype(mx.float32)
        q_odd = (packed >> 4).astype(mx.float32)
        q = mx.stack([q_even, q_odd], axis=-1).reshape(N, K // 256, 256)
        return ((q + offset[..., None]) * scale[..., None]).reshape(N, K).astype(dtype)


def rms_norm(x: mx.array, weight: mx.array | None, eps: float, centered: bool = False) -> mx.array:
    """Computed in FP32 and returned in x's type."""
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv
    if weight is not None:
        wf = weight.astype(mx.float32)
        y = y * (1.0 + wf if centered else wf)
    return y.astype(x.dtype)


def rotate_half(x: mx.array) -> mx.array:
    d = x.shape[-1] // 2
    return mx.concatenate([-x[..., d:], x[..., :d]], axis=-1)


def apply_rope(x: mx.array, pos: mx.array, theta: float) -> mx.array:
    # x: [T, H, D]
    D = x.shape[-1]
    inv_freq = 1.0 / (theta ** (mx.arange(0, D, 2, dtype=mx.float32) / D))
    freqs = pos[:, None].astype(mx.float32) * inv_freq[None, :]
    emb = mx.concatenate([freqs, freqs], axis=-1)[:, None, :]
    cos = mx.cos(emb).astype(x.dtype)
    sin = mx.sin(emb).astype(x.dtype)
    return x * cos + rotate_half(x) * sin


def forward(reader: ShardReader, cfg: dict, ids: list[int], dump_taps: bool = False,
            dtype=mx.bfloat16, rows: int = 1):
    """Logits of the last rows positions [rows, V], and the last position's taps."""
    tc = cfg["text_config"]
    L = tc["num_hidden_layers"]
    H = tc["hidden_size"]
    heads = tc["num_attention_heads"]
    kvh = tc["num_key_value_heads"]
    D = tc["head_dim"]
    win = tc["sliding_window"]
    eps = tc["rms_norm_eps"]
    post_eps = tc["post_norm_eps"]
    qk_scale = tc["qk_scale_factor"]
    out_mult = tc["output_multiplier"]
    softcap = tc["final_logit_softcapping"]
    scale = D ** -0.5
    T = len(ids)
    pos = mx.arange(T, dtype=mx.int32)
    Q, FF = heads * D, tc["intermediate_size"]

    x = rms_norm(reader.matrix(f"{reader.text}embed_tokens", H, dtype, np.array(ids)), None, eps)
    mx.eval(x)

    taps = []
    # Causal mask and sliding-window mask: [T, T]
    qi = mx.arange(T)[:, None]
    ki = mx.arange(T)[None, :]
    causal_mask = mx.where(ki <= qi, 0.0, -1e9).astype(mx.float32)
    swa_mask = mx.where((ki <= qi) & (ki > qi - win), 0.0, -1e9).astype(mx.float32)

    for i in range(L):
        p = f"{reader.text}layers.{i}"
        in_w = reader.get(f"{p}.input_layernorm.weight")
        h = rms_norm(x, in_w, eps, centered=True)

        wq = reader.matrix(f"{p}.self_attn.q_proj", H, dtype)
        wk = reader.matrix(f"{p}.self_attn.k_proj", H, dtype)
        wv = reader.matrix(f"{p}.self_attn.v_proj", H, dtype)
        wg = reader.matrix(f"{p}.self_attn.gate_proj", H, dtype)
        wo = reader.matrix(f"{p}.self_attn.o_proj", Q, dtype)

        q = (h @ wq.T).reshape(T, heads, D)
        k = (h @ wk.T).reshape(T, kvh, D)
        v = (h @ wv.T).reshape(T, kvh, D)
        g = h @ wg.T

        q = (rms_norm(q, None, eps) * qk_scale).astype(dtype)
        k = rms_norm(k, None, eps)

        theta = tc["layer_rope_theta"][i]
        if theta:
            q = apply_rope(q, pos, float(theta))
            k = apply_rope(k, pos, float(theta))

        # GQA expand
        rep = heads // kvh
        k_rep = mx.repeat(k, rep, axis=1).transpose(1, 0, 2)  # [heads, T, D]
        v_rep = mx.repeat(v, rep, axis=1).transpose(1, 0, 2)
        q_t = q.transpose(1, 0, 2)
        scores = (q_t.astype(mx.float32) @ k_rep.transpose(0, 2, 1).astype(mx.float32)) * scale
        mask = swa_mask if tc["layer_types"][i] == "sliding_attention" else causal_mask
        scores = scores + mask[None, :, :]
        probs = mx.softmax(scores, axis=-1).astype(dtype)
        attn = (probs @ v_rep).transpose(1, 0, 2).reshape(T, heads * D)
        attn = (attn * mx.sigmoid(g)).astype(dtype)
        attn = attn @ wo.T
        post_aw = reader.get(f"{p}.post_attention_layernorm.weight")
        x = (x + rms_norm(attn, post_aw, post_eps, centered=True)).astype(dtype)

        pre_fw = reader.get(f"{p}.pre_feedforward_layernorm.weight")
        h = rms_norm(x, pre_fw, eps, centered=True)
        mfg = reader.matrix(f"{p}.mlp.gate_proj", H, dtype)
        mfu = reader.matrix(f"{p}.mlp.up_proj", H, dtype)
        mfd = reader.matrix(f"{p}.mlp.down_proj", FF, dtype)
        fg = h @ mfg.T
        fu = h @ mfu.T
        silu_fg = (fg * mx.sigmoid(fg)).astype(dtype)
        ff = (silu_fg * fu) @ mfd.T
        post_fw = reader.get(f"{p}.post_feedforward_layernorm.weight")
        x = (x + rms_norm(ff, post_fw, post_eps, centered=True)).astype(dtype)
        mx.eval(x)
        if dump_taps:
            taps.append(np.array(x[-1].astype(mx.float32)))

    fn = reader.get(f"{reader.text}norm.weight")
    last = rms_norm(x[-rows:], fn, eps, centered=False)
    logits = last @ reader.matrix(reader.head, H, dtype).T
    logits = (logits * out_mult).astype(dtype)
    logits = (logits / softcap).astype(dtype)
    logits = (mx.tanh(logits.astype(mx.float32)).astype(dtype) * softcap).astype(dtype)
    mx.eval(logits)
    return np.array(logits.astype(mx.float32)), (np.stack(taps) if dump_taps else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--ids", nargs="+", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=1)
    ap.add_argument("--out-logits", help="save last-step logits .npy")
    ap.add_argument("--out-taps", help="save layer taps .npy")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = ap.parse_args()

    mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)

    with open(f"{args.model_dir}/config.json") as f:
        cfg = json.load(f)
    reader = ShardReader(args.model_dir)
    ids = list(args.ids)
    generated = []
    for step in range(args.tokens):
        logits, taps = forward(reader, cfg, ids, dump_taps=(step == 0 and bool(args.out_taps)),
                               dtype=getattr(mx, args.dtype))
        logits = logits[0]
        nxt = int(np.argmax(logits))
        top = np.argsort(logits)[-5:][::-1]
        print(f"step {step}: argmax={nxt} top5={[(int(i), round(float(logits[i]), 3)) for i in top]}", flush=True)
        generated.append(nxt)
        ids.append(nxt)
        if step == 0 and args.out_logits:
            np.save(args.out_logits, logits)
        if step == 0 and args.out_taps and taps is not None:
            np.save(args.out_taps, taps)
    print("generated:", generated)


if __name__ == "__main__":
    main()
