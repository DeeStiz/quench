#!/usr/bin/env python3
"""Independent MLX reference oracle for Muse Glimmer 1.5 INT4 (fractional_q4).

Reads meta-models/Muse-Glimmer-1.5-30B-INT4 directly with exact dequantization
((q + offset) * scale) and follows modeling_muse_glimmer.py op-for-op in BF16/FP32.
Supports generating greedy token IDs, teacher-forced logits/KL checks, and
saving per-layer residual taps for bisecting against Quench.
"""
import argparse
import json
import math
import sys

import mlx.core as mx
import numpy as np
from safetensors import safe_open


class ShardReader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        with open(f"{model_dir}/model.safetensors.index.json") as f:
            self.wmap = json.load(f)["weight_map"]
        self.files = {}

    def _open(self, name: str):
        shard = self.wmap[name]
        if shard not in self.files:
            # Use numpy framework for safetensors so BF16/F16/U8 work without torch.
            self.files[shard] = mx.load(f"{self.model_dir}/{shard}")
        return self.files[shard]

    def get(self, name: str) -> mx.array:
        return self._open(name)[name]

    def dequant_q4(self, prefix: str) -> mx.array:
        packed = self.get(f"{prefix}.weight_packed")   # uint8 [N, K/2]
        scale = self.get(f"{prefix}.weight_scale")     # float16 [N, K/256]
        offset = self.get(f"{prefix}.weight_offset")   # float16 [N, K/256]
        N, half_K = packed.shape
        K = half_K * 2
        q_even = (packed & 0x0F).astype(mx.float32)
        q_odd = (packed >> 4).astype(mx.float32)
        q = mx.stack([q_even, q_odd], axis=-1).reshape(N, K // 256, 256)
        w = (q + offset.astype(mx.float32)[..., None]) * scale.astype(mx.float32)[..., None]
        return w.reshape(N, K).astype(mx.bfloat16)

    def dequant_rows(self, prefix: str, ids: list[int]) -> mx.array:
        packed = self.get(f"{prefix}.weight_packed")
        scale = self.get(f"{prefix}.weight_scale")
        offset = self.get(f"{prefix}.weight_offset")
        idx = mx.array(ids, dtype=mx.int32)
        p = packed[idx]
        s = scale[idx].astype(mx.float32)
        o = offset[idx].astype(mx.float32)
        M, half_K = p.shape
        K = half_K * 2
        q_even = (p & 0x0F).astype(mx.float32)
        q_odd = (p >> 4).astype(mx.float32)
        q = mx.stack([q_even, q_odd], axis=-1).reshape(M, K // 256, 256)
        w = (q + o[..., None]) * s[..., None]
        return w.reshape(M, K).astype(mx.bfloat16)


def rms_norm(x: mx.array, weight: mx.array | None, eps: float, centered: bool = False) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv
    if weight is not None:
        wf = weight.astype(mx.float32)
        y = y * (1.0 + wf if centered else wf)
    return y.astype(mx.bfloat16)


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


def forward(reader: ShardReader, cfg: dict, ids: list[int], dump_taps: bool = False):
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

    x = rms_norm(reader.dequant_rows("model.language_model.embed_tokens", ids), None, eps)
    mx.eval(x)

    taps = []
    # Causal mask and sliding-window mask: [T, T]
    qi = mx.arange(T)[:, None]
    ki = mx.arange(T)[None, :]
    causal_mask = mx.where(ki <= qi, 0.0, -1e9).astype(mx.float32)
    swa_mask = mx.where((ki <= qi) & (ki > qi - win), 0.0, -1e9).astype(mx.float32)

    for i in range(L):
        p = f"model.language_model.layers.{i}"
        in_w = reader.get(f"{p}.input_layernorm.weight")
        h = rms_norm(x, in_w, eps, centered=True)

        wq = reader.dequant_q4(f"{p}.self_attn.q_proj")
        wk = reader.dequant_q4(f"{p}.self_attn.k_proj")
        wv = reader.dequant_q4(f"{p}.self_attn.v_proj")
        wg = reader.dequant_q4(f"{p}.self_attn.gate_proj")
        wo = reader.dequant_q4(f"{p}.self_attn.o_proj")

        q = (h @ wq.T).reshape(T, heads, D)
        k = (h @ wk.T).reshape(T, kvh, D)
        v = (h @ wv.T).reshape(T, kvh, D)
        g = h @ wg.T

        q = (rms_norm(q, None, eps) * qk_scale).astype(mx.bfloat16)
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
        probs = mx.softmax(scores, axis=-1).astype(mx.bfloat16)
        attn = (probs @ v_rep).transpose(1, 0, 2).reshape(T, heads * D)
        attn = (attn * mx.sigmoid(g)).astype(mx.bfloat16)
        attn = attn @ wo.T
        post_aw = reader.get(f"{p}.post_attention_layernorm.weight")
        x = (x + rms_norm(attn, post_aw, post_eps, centered=True)).astype(mx.bfloat16)

        pre_fw = reader.get(f"{p}.pre_feedforward_layernorm.weight")
        h = rms_norm(x, pre_fw, eps, centered=True)
        mfg = reader.dequant_q4(f"{p}.mlp.gate_proj")
        mfu = reader.dequant_q4(f"{p}.mlp.up_proj")
        mfd = reader.dequant_q4(f"{p}.mlp.down_proj")
        fg = h @ mfg.T
        fu = h @ mfu.T
        silu_fg = (fg * mx.sigmoid(fg)).astype(mx.bfloat16)
        ff = (silu_fg * fu) @ mfd.T
        post_fw = reader.get(f"{p}.post_feedforward_layernorm.weight")
        x = (x + rms_norm(ff, post_fw, post_eps, centered=True)).astype(mx.bfloat16)
        mx.eval(x)
        if dump_taps:
            taps.append(np.array(x[-1].astype(mx.float32)))

    fn = reader.get("model.language_model.norm.weight")
    last = rms_norm(x[-1:], fn, eps, centered=False)
    head = reader.dequant_q4("lm_head")
    logits = last @ head.T
    logits = (logits * out_mult).astype(mx.bfloat16)
    logits = (logits / softcap).astype(mx.bfloat16)
    logits = (mx.tanh(logits.astype(mx.float32)).astype(mx.bfloat16) * softcap).astype(mx.bfloat16)
    mx.eval(logits)
    return np.array(logits[0].astype(mx.float32)), (np.stack(taps) if dump_taps else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--ids", nargs="+", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=1)
    ap.add_argument("--out-logits", help="save last-step logits .npy")
    ap.add_argument("--out-taps", help="save layer taps .npy")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    args = ap.parse_args()

    mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)

    with open(f"{args.model_dir}/config.json") as f:
        cfg = json.load(f)
    reader = ShardReader(args.model_dir)
    ids = list(args.ids)
    generated = []
    for step in range(args.tokens):
        logits, taps = forward(reader, cfg, ids, dump_taps=(step == 0 and bool(args.out_taps)))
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
