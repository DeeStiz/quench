"""Upstream ACE-Music MLX DiT on the CPU, as a test oracle (BF16 and float32).

Usage:
    python tests/ace_dit_reference.py --ref ~/Worktrees/ace-music-ref --out DIR

Writes a synthetic DiT checkpoint (the real tensor names and structure, random weights at a
small width: backbone 24 layers x 256, text towers 8 layers x 128, vocabulary 1,000) to
DIR/model/{config.json,weights.safetensors}, the inputs of each case to DIR/<case>/ and, per
precision (bf16, f32), the forward inputs/outputs of every DiT evaluation and the final latent:

    DIR/<case>/request.json      codes, caption/lyric IDs, redo, steps, sampler, cfg_scale
    DIR/<case>/noise.f32         [768, 128] float32 (raw), the injected noise
    DIR/<case>/reference.npy     [R, 128] float32 overlap (the f32 oracle's previous window)
    DIR/<case>/<prec>/states.npy     [E, F, 128] forward inputs (after locked-row interpolation)
    DIR/<case>/<prec>/times.npy      [E] float32 forward times
    DIR/<case>/<prec>/velocity.npy   [E, F, 128] forward outputs (conditional prediction)
    DIR/<case>/<prec>/latent.npy     [F, 128] final window latent
    DIR/<case>/<prec>/prompt.npy, lyric.npy  text-encoder outputs (float32 of the run's dtype)
    DIR/<case>/grid.npy          the MLX solver grid (float32)

Oracle path: acemusic/backend/mlx/dit.py @ 7a47038, imported without the package __init__s,
on the CPU device, with three documented substitutions:
  - gated_delta.gated_delta_kernel (an mx.fast.metal_kernel, GPU only) -> mlx_lm's
    gated_delta.gated_delta_ops (the pure-array reference recurrence, same math: S = g S;
    d = (v - S k) beta; S += k d; y = S q, F32 state);
  - _refiner_constants: upstream hard-codes 24 layers x width 2048 and [16, 2048] constants;
    the copy here keeps every other check (layers 18-23 of 24, BF16 key/value, F32 scalar
    scale, the per-head reshape) but takes the width from the config;
  - AceMusicFlashDiT.conditions: tokenization is skipped (the request carries token IDs); the
    encoder call is upstream's (`tower.compiled(self.embed[name](ids)[None], "causal")[0]`).
The float32 oracle runs the same upstream code with `mx.bfloat16` mapped to `mx.float32` in
dit.py's namespace and every checkpoint tensor cast to float32 at load. Text encoders run at
ACEMUSIC_WEIGHT_BITS=16 (BF16 weights, as Quench). Never imported by the engine.
"""

import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import mlx.core as mx

mx.set_default_device(mx.cpu)

import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

TOWER = dict(
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=24,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    linear_num_value_heads=8,
    linear_num_key_heads=4,
    linear_key_head_dim=64,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    max_position_embeddings=262144,
    rms_norm_eps=1e-06,
    rope_parameters={"type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
)
TEXT_LAYERS = 8
TEXT = dict(
    attention_bias=False,
    attn_output_gate=True,
    dtype="bfloat16",
    full_attention_interval=4,
    head_dim=64,
    hidden_act="silu",
    hidden_size=128,
    intermediate_size=256,
    layer_types=["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(TEXT_LAYERS)],
    linear_conv_kernel_dim=4,
    linear_key_head_dim=32,
    linear_num_key_heads=4,
    linear_num_value_heads=4,
    linear_value_head_dim=32,
    max_position_embeddings=262144,
    model_type="qwen3_5_text",
    num_attention_heads=4,
    num_hidden_layers=TEXT_LAYERS,
    num_key_value_heads=2,
    rms_norm_eps=1e-06,
    tie_word_embeddings=True,
    vocab_size=1000,
    rope_parameters={
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
    },
)
SAMPLER = {
    "num_steps": 50,
    "cfg_scale": 1.0,
    "guidance_mode": "apg",
    "shift": 1.0,
    "apg_momentum": -0.75,
    "apg_eta": 0.0,
    "apg_norm_threshold": 2.5,
    "cfg_interval_start": 0.0,
    "cfg_interval_end": 1.0,
}
MUSIC_WIDTH = 64
SILENCE_ROWS = 200  # < 768: exercises the tiling of silence_latents


def layer_weights(rng, prefix, cfg, index, refiner):
    H, I = cfg["hidden_size"], cfg["intermediate_size"]
    w = {}

    def lin(name, out, inp, scale=1.0):
        w[prefix + name] = rng.normal(0, scale / np.sqrt(inp), (out, inp))

    def vec(name, n, scale):
        w[prefix + name] = rng.normal(0, scale, (n,))

    vec("input_layernorm.weight", H, 0.1)
    vec("post_attention_layernorm.weight", H, 0.1)
    lin("mlp.gate_proj.weight", I, H)
    lin("mlp.up_proj.weight", I, H)
    lin("mlp.down_proj.weight", H, I)
    if (index + 1) % 4 == 0:
        D, nq, nk = cfg["head_dim"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
        lin("self_attn.q_proj.weight", 2 * nq * D, H)
        lin("self_attn.k_proj.weight", nk * D, H)
        lin("self_attn.v_proj.weight", nk * D, H)
        lin("self_attn.o_proj.weight", H, nq * D)
        vec("self_attn.q_norm.weight", D, 0.1)
        vec("self_attn.k_norm.weight", D, 0.1)
        heads = nq
    else:
        Hk, Hv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
        Dk, Dv, K = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"], cfg["linear_conv_kernel_dim"]
        C = 2 * Hk * Dk + Hv * Dv
        lin("linear_attn.in_proj_qkv.weight", C, H)
        lin("linear_attn.in_proj_z.weight", Hv * Dv, H)
        lin("linear_attn.in_proj_b.weight", Hv, H)
        lin("linear_attn.in_proj_a.weight", Hv, H)
        lin("linear_attn.out_proj.weight", H, Hv * Dv)
        w[prefix + "linear_attn.conv1d.weight"] = rng.normal(0, 0.5, (C, 1, K))
        w[prefix + "linear_attn.A_log"] = np.log(rng.uniform(1, 16, Hv))
        w[prefix + "linear_attn.dt_bias"] = rng.normal(0, 0.5, Hv)
        w[prefix + "linear_attn.norm.weight"] = 1 + rng.normal(0, 0.1, Dv)
        heads = Hk
    if refiner:
        w[prefix + "refiner_key"] = rng.normal(0, 1, (16, H))
        w[prefix + "refiner_value"] = rng.normal(0, 1, (16, H))
        w[prefix + "refiner_scale"] = np.float32(rng.uniform(0.2, 0.8))
        assert H % heads == 0
    return w


def synthetic_weights(seed=0):
    rng = np.random.default_rng(seed)
    w = {}
    for enc in ("prompt_encoder", "lyrics_encoder"):
        w[f"{enc}.embed_tokens.weight"] = rng.normal(0, 1, (TEXT["vocab_size"], TEXT["hidden_size"]))
        w[f"{enc}.norm.weight"] = rng.normal(0, 0.1, TEXT["hidden_size"])
        for i in range(TEXT_LAYERS):
            w.update(layer_weights(rng, f"{enc}.transformer.layers.{i}.", TEXT, i, False))
    for i in range(TOWER["num_hidden_layers"]):
        w.update(layer_weights(rng, f"model.transformer.layers.{i}.", TOWER, i, i >= 18))
    H, T = TOWER["hidden_size"], TEXT["hidden_size"]

    def lin(name, out, inp, bias=True):
        w[f"model.{name}.weight"] = rng.normal(0, 1 / np.sqrt(inp), (out, inp))
        if bias:
            w[f"model.{name}.bias"] = rng.normal(0, 0.05, out)

    lin("target_proj", H, 128)
    lin("src_proj", H, 128)
    lin("prompt_proj", H, T)
    lin("lyric_proj", H, T)
    lin("flow_head", 128, H)
    lin("t_embed.mlp.0", H, 256)
    lin("t_embed.mlp.2", H, H)
    w["model.proj_in.weight"] = rng.normal(0, 1 / np.sqrt(4 * H), (H, 4 * H, 1))
    w["model.proj_in.bias"] = rng.normal(0, 0.05, H)
    w["model.proj_out.weight"] = rng.normal(0, 1 / np.sqrt(H), (H, H, 1))
    w["model.proj_out.bias"] = rng.normal(0, 0.05, H)
    w["model.final_norm.weight"] = rng.normal(0, 0.1, H)
    w["model.embeddings.mask_embed.weight"] = rng.normal(0, 1, (2, H))
    w["model.embeddings.time_embed.weight"] = rng.normal(0, 1, (4096, H))
    w["model.embeddings.ace_music_token_embed.weight"] = rng.normal(0, 1, (32768, MUSIC_WIDTH))
    w["model.embeddings.ace_music_token_proj.weight"] = rng.normal(0, 1 / np.sqrt(MUSIC_WIDTH), (H, MUSIC_WIDTH))
    w["model.vocal_ref_encoder.null_token"] = rng.normal(0, 1, (1, 1, H))
    w["prompt_null_emb"] = rng.normal(0, 1, (1, T))
    w["lyrics_null_emb"] = rng.normal(0, 1, (1, T))
    out = {}
    for k, v in w.items():
        if k == "silence_latents" or k.endswith("refiner_scale"):
            out[k] = mx.array(np.asarray(v, np.float32))
        else:
            out[k] = mx.array(np.asarray(v, np.float32)).astype(mx.bfloat16)
    out["silence_latents"] = mx.array(rng.normal(0, 1, (1, SILENCE_ROWS, 128)).astype(np.float32))
    return out


def load_upstream(ref):
    """acemusic.backend.mlx.dit (twice: bf16 as is, and a float32 copy) without backend/__init__."""
    sys.path.insert(0, str(ref))
    backend = types.ModuleType("acemusic.backend")
    backend.__path__ = [str(Path(ref) / "acemusic" / "backend")]
    sys.modules["acemusic.backend"] = backend
    importlib.import_module("acemusic")
    from mlx_lm.models import gated_delta

    # The Metal kernels are GPU-only; the CPU oracle uses mlx_lm's array-op recurrence.
    gated_delta.gated_delta_kernel = gated_delta.gated_delta_ops
    gated_delta.gated_delta_kernel_unpacked = gated_delta.gated_delta_ops
    bf16 = importlib.import_module("acemusic.backend.mlx.dit")
    path = Path(ref) / "acemusic" / "backend" / "mlx" / "dit.py"
    spec = importlib.util.spec_from_file_location("acemusic.backend.mlx.dit_f32", path)
    f32 = importlib.util.module_from_spec(spec)
    f32.__package__ = "acemusic.backend.mlx"
    sys.modules[spec.name] = f32
    spec.loader.exec_module(f32)

    class F32Core(types.ModuleType):
        """mlx.core with bfloat16 mapped to float32 and every loaded tensor cast to float32."""

        def __getattr__(self, name):
            return getattr(mx, name)

    core = F32Core("mlx_core_f32")
    core.bfloat16 = mx.float32
    core.load = lambda path: {k: v.astype(mx.float32) for k, v in mx.load(path).items()}
    f32.mx = core
    for module in (bf16, f32):
        module._refiner_constants = make_refiner_constants(module)
    return bf16, f32


def make_refiner_constants(module):
    MISSING_REFINER = module.MISSING_REFINER

    def _refiner_constants(weights, config, *, bidirectional):
        """Upstream's check with the width taken from the config (upstream: 2048)."""
        fields = ("refiner_key", "refiner_value", "refiner_scale")
        found = {key for key in weights if key.rsplit(".", 1)[-1] in fields}
        if not found:
            if bidirectional:
                raise ValueError(MISSING_REFINER)
            return {}
        width = config["hidden_size"]
        expected = {f"layers.{i}.{name}" for i in range(18, 24) for name in fields}
        if not bidirectional or config["num_hidden_layers"] != 24 or found != expected:
            raise ValueError("Refiner constants must cover exactly the six final Flash DiT blocks")
        result = {}
        kv_dtype = module.mx.bfloat16
        for i in range(18, 24):
            key, value, scale = (weights.pop(f"layers.{i}.{name}") for name in fields)
            if (
                key.shape != (16, width)
                or value.shape != key.shape
                or scale.shape != ()
                or key.dtype != kv_dtype
                or value.dtype != kv_dtype
                or scale.dtype != mx.float32
            ):
                raise ValueError(f"Invalid shape or dtype of the refiner constants for layer {i}")
            heads = config["num_attention_heads"] if i in (19, 23) else config["linear_num_key_heads"]
            dim = width // heads
            key = key.reshape(16, heads, dim).transpose(1, 0, 2)
            value = value.reshape(16, heads, dim).transpose(1, 0, 2)
            mx.eval(key, value, scale)
            result[i] = key, value, scale
        return result

    return _refiner_constants


def build(module, assets):
    """AceMusicFlashDiT with the tokenizer skipped (requests carry IDs)."""
    import transformers

    class _NoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return None

    saved = transformers.AutoTokenizer
    transformers.AutoTokenizer = _NoTokenizer
    os.environ["ACEMUSIC_WEIGHT_BITS"] = "16"
    try:
        model = module.AceMusicFlashDiT(assets)
    finally:
        transformers.AutoTokenizer = saved
    mxm = module.mx

    def conditions(self, request):
        embeddings = []
        for name, ids, tower in (
            ("prompt", request["caption_ids"], self.prompt),
            ("lyric", request["lyric_ids"], self.lyric),
        ):
            embeddings.append(tower.compiled(self.embed[name](mxm.array(ids))[None], "causal")[0])
        return embeddings, {"prompt": False, "lyric": False}

    model.conditions = types.MethodType(conditions, model)
    trace = []
    forward = model.forward
    model.raw_forward = forward

    def recorded(latent, static, music, text, time, attention, reverse):
        if not trace:
            model.window_args = (static, music, text, attention, reverse)
        out = forward(latent, static, music, text, time, attention, reverse)
        uncond = text is not model.window_args[2]
        trace.append((np.array(latent.astype(mx.float32)), float(np.array(time)), np.array(out.astype(mx.float32)),
                      uncond))
        return out

    model.forward = recorded
    return model, trace


def teacher(model, mxm, states, times):
    """The model's conditional forward at given (full 768-row) states and times."""
    static, music, text, attention, reverse = model.window_args
    out = []
    for state, time in zip(states, times):
        latent = mxm.array(state).astype(mxm.float32)
        pred = model.raw_forward(latent, static, music, text, mxm.array(time, dtype=mxm.float32), attention, reverse)
        out.append(np.array(pred.astype(mx.float32)))
    return np.stack(out)


def mlx_grid(steps, shift):
    grid = mx.linspace(1, 0, steps + 1)
    return np.array(shift * grid / (1 + (shift - 1) * grid), np.float32)


CASES = [
    # name, frames, prompt, lyric, sampler, steps, scale, continuation of
    dict(name="first", frames=256, prompt=10, lyric=24, sampler="ab3", steps=15, scale=1.0),
    dict(name="continue", frames=400, prompt=10, lyric=24, sampler="ab3", steps=15, scale=1.0,
         after="first", overlap=256, redo=16),
    dict(name="guided", frames=48, prompt=6, lyric=9, sampler="euler", steps=4, scale=3.0),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cases", default="first,continue,guided")
    args = parser.parse_args()
    out = Path(args.out)
    model_dir = out / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"patch_size": 1, "tower": TOWER, "text_tower": TEXT, "sampler": SAMPLER}, indent=2))
    mx.save_safetensors(str(model_dir / "weights.safetensors"), synthetic_weights())
    bf16_mod, f32_mod = load_upstream(Path(args.ref).expanduser())
    runs = {"bf16": build(bf16_mod, model_dir), "f32": build(f32_mod, model_dir)}

    rng = np.random.default_rng(1234)
    song = [int(c) for c in rng.integers(0, 32768, 768)]
    wanted = set(args.cases.split(","))
    results = {}
    for case in CASES:
        if case["name"] not in wanted:
            continue
        d = out / case["name"]
        d.mkdir(parents=True, exist_ok=True)
        frames = case["frames"]
        r = np.random.default_rng(len(results) + 7)
        request = {
            "music_tokens": song[:frames],
            "caption_ids": [int(i) for i in r.integers(0, TEXT["vocab_size"], case["prompt"])],
            "lyric_ids": [int(i) for i in r.integers(0, TEXT["vocab_size"], case["lyric"])],
            "redo": case.get("redo", 0),
            "steps": case["steps"],
            "sampler": case["sampler"],
            "cfg_scale": case["scale"],
        }
        noise = np.random.default_rng(99).normal(0, 1, (768, 128)).astype(np.float32)
        noise.tofile(d / "noise.f32")
        if "after" in case:
            reference = np.load(out / case["after"] / "f32" / "latent.npy")[: case["overlap"]]
        else:
            reference = np.zeros((0, 128), np.float32)
        np.save(d / "reference.npy", reference)
        request["reference"] = "reference.npy"
        request["noise"] = "noise.f32"
        (d / "request.json").write_text(json.dumps(request))
        np.save(d / "grid.npy", mlx_grid(case["steps"], SAMPLER["shift"]))
        full = {}
        for prec, (model, trace) in runs.items():
            trace.clear()
            mxm = (bf16_mod if prec == "bf16" else f32_mod).mx
            (prompt, lyric), _ = model.conditions(request)
            latent, metrics = model.generate(
                request["music_tokens"], request, mx.array(reference), seed=0, redo=request["redo"],
                steps=case["steps"], scale=case["scale"], sampler=case["sampler"], noise=mx.array(noise))
            p = d / prec
            p.mkdir(exist_ok=True)
            np.save(p / "latent.npy", np.array(latent.astype(mx.float32)))
            np.save(p / "prompt.npy", np.array(prompt.astype(mxm.float32)))
            np.save(p / "lyric.npy", np.array(lyric.astype(mxm.float32)))
            # Conditional forwards only (the guided case also records the unconditional ones,
            # which follow each conditional call).
            np.save(p / "states.npy", np.stack([s[:frames] for s, _, _, _ in trace]))
            np.save(p / "times.npy", np.array([t for _, t, _, _ in trace], np.float32))
            np.save(p / "velocity.npy", np.stack([v[:frames] for _, _, v, _ in trace]))
            np.save(p / "uncond.npy", np.array([u for _, _, _, u in trace], np.float32))
            full[prec] = [(s, t) for s, t, _, u in trace if not u]
            print(f"{case['name']} {prec}: {len(trace)} forwards, nfe {metrics['nfe']}, "
                  f"latent rms {float(np.sqrt(np.mean(np.array(latent.astype(mx.float32)) ** 2))):.4f}", flush=True)
        # MLX BF16 at the float32 trajectory's states (conditional forwards): the
        # per-forward baseline for teacher-forced comparisons.
        model, _ = runs["bf16"]
        vel = teacher(model, bf16_mod.mx, [s for s, _ in full["f32"]], [t for _, t in full["f32"]])
        np.save(d / "bf16" / "teacher_velocity.npy", vel[:, :frames])
        results[case["name"]] = case
    (out / "cases.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
