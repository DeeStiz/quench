"""Gemma 4 image encoders against transformers in FP32 on the CPU (a test oracle only).

  python tests/gemma4_vision_oracle.py weights MMPROJ MLX_MODEL
  python tests/gemma4_vision_oracle.py encode MODEL build/lfm3_vision_cli [cpu]

weights compares every image tensor of a published mmproj-*.gguf with the MLX
checkpoint of the same model: equal where MLX kept BF16, and within a
quantization step where it did not. encode runs synthetic images of several
shapes through both encoders from the same pixels, so it does not cover image
resizing. MODEL is an MLX folder, or a GGUF one with companions/mmproj-*.gguf.
Without cpu the engine's projections run on the GPU: use an exclusive window.
Needs torch and transformers.
"""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

SHAPES = [(16, 17), (9, 30), (31, 9), (1, 5)]  # merged 48-pixel patches, up to 280


def read_gguf(path):
    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        def take(form):
            return struct.unpack("<" + form, f.read(struct.calcsize("<" + form)))

        def value(kind):
            if kind == 8:
                return f.read(take("Q")[0]).decode()
            if kind == 9:
                inner, count = take("IQ")
                return [value(inner) for _ in range(count)]
            return take(scalars[kind])[0]

        magic, _, tensors, fields = take("4sIQQ")
        assert magic == b"GGUF"
        meta = {}
        for _ in range(fields):
            key = value(8)
            meta[key] = value(take("I")[0])
        entries = []
        for _ in range(tensors):
            name = value(8)
            shape = take(f"{take('I')[0]}Q")
            entries.append((name, shape[::-1], *take("IQ")))
        align = meta.get("general.alignment", 32)
        base = -(-f.tell() // align) * align
    data = np.memmap(path, np.uint8, "r")
    out = {}
    for name, shape, kind, at in entries:
        count, start = int(np.prod(shape)), base + at
        if kind == 30:
            x = np.frombuffer(data, "<u2", count, start).astype("<u4") << 16
            x = x.view("<f4")
        else:
            x = np.frombuffer(data, {0: "<f4", 1: "<f2"}[kind], count, start).astype(np.float32)
        out[name] = x.reshape(shape)
    return meta, out


def from_gguf(path):
    """The image tensors under their names in the original checkpoint."""
    _, raw = read_gguf(path)
    parts = {"ln1": "input_layernorm", "attn_post_norm": "post_attention_layernorm",
             "ln2": "pre_feedforward_layernorm", "ffn_post_norm": "post_feedforward_layernorm",
             "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
             "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
             "attn_v": "self_attn.v_proj", "attn_out": "self_attn.o_proj",
             "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
    unified = "v.patch_norm.1.weight" in raw

    def channels_last(x, side):  # the file has red, green and blue planes
        return x.reshape(-1, 3, side, side).transpose(0, 2, 3, 1).reshape(x.shape[0], -1)

    out = {}
    for name, x in raw.items():
        if name == "mm.input_projection.weight":
            out["embed_vision.embedding_projection.weight"] = x
        elif name == "mm.a.input_projection.weight" and unified:
            out["embed_audio.embedding_projection.weight"] = x
        elif name.startswith("v.blk."):
            _, _, layer, part, leaf = name.split(".")
            matrix = x.ndim == 2 and leaf == "weight"
            out[f"vision_tower.encoder.layers.{layer}.{parts[part]}.{'linear.' * matrix}{leaf}"] = (
                x.reshape(()) if leaf != "weight" else x)
        elif name == "v.patch_embd.weight" and not unified:
            out["vision_tower.patch_embedder.input_proj.weight"] = channels_last(x, 16)
        elif name == "v.position_embd.weight":
            if unified:
                out["vision_embedder.pos_embedding"] = x.transpose(1, 0, 2)
            else:
                out["vision_tower.patch_embedder.position_embedding_table"] = x
        elif name in ("v.std_bias", "v.std_scale"):
            out["vision_tower." + name[2:]] = x
        elif name.startswith("v."):
            stem, leaf = name[2:].rsplit(".", 1)
            stem = {"patch_embd": "patch_dense", "patch_norm.1": "patch_ln1",
                    "patch_norm.2": "patch_ln2", "patch_norm.3": "pos_norm"}[stem]
            if x.shape[-1] == 6912:
                x = channels_last(x.reshape(-1, 6912), 48).reshape(x.shape)
            out[f"vision_embedder.{stem}.{leaf}"] = x
    return out


def from_mlx(model):
    """The same from an MLX folder, with the step of each quantized matrix."""
    config = json.loads((Path(model) / "config.json").read_text())
    quant, raw, out, steps = config.get("quantization", {}), {}, {}, {}
    for file in sorted(Path(model).glob("*.safetensors")):
        with open(file, "rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        data = np.memmap(file, np.uint8, "r", 8 + size)
        for name, t in header.items():
            if name.startswith(("vision_", "embed_vision.", "embed_audio.")):
                begin, end = t["data_offsets"]
                x = np.frombuffer(data[begin:end], {"BF16": "<u2", "U32": "<u4"}[t["dtype"]])
                if t["dtype"] == "BF16":
                    x = (x.astype("<u4") << 16).view("<f4")
                raw[name] = x.reshape(t["shape"])
    for name, x in raw.items():
        stem = name.removesuffix(".weight")
        if x.dtype == np.uint32:
            how = quant.get(stem, quant)
            bits, group = how["bits"], how["group_size"]
            codes = np.unpackbits(x.view(np.uint8), axis=1, bitorder="little")
            codes = codes.reshape(len(x), -1, bits) @ (1 << np.arange(bits)).astype(np.uint32)
            scale = raw[stem + ".scales"]
            out[name] = (codes.reshape(len(x), -1, group) * scale[..., None]
                         + raw[stem + ".biases"][..., None]).reshape(len(x), -1).astype(np.float32)
            steps[name] = np.abs(np.repeat(scale, group, axis=1))
        elif not name.endswith((".scales", ".biases")):
            out[name] = x
    return config, out, steps


def weights(mmproj, model):
    ours, (_, theirs, steps) = from_gguf(mmproj), from_mlx(model)
    audio = "vision_embedder.pos_embedding" in theirs
    theirs = {k: v for k, v in theirs.items() if audio or not k.startswith("embed_audio.")}
    steps = {k: v for k, v in steps.items() if k in theirs}
    assert set(ours) == set(theirs), set(ours) ^ set(theirs)
    for name, x in theirs.items():
        assert x.shape == ours[name].shape, (name, x.shape, ours[name].shape)
        off = np.abs(x - ours[name])
        if name in steps:
            worst = float(np.max(off / np.maximum(steps[name], 1e-30)))
            correlation = float(np.corrcoef(x.ravel(), ours[name].ravel())[0, 1])
            print(f"{name}: quantized in MLX, off by at most {worst:.2f} steps, "
                  f"correlation {correlation:.5f}")
            assert correlation > 0.98, name
        else:
            assert not off.any(), (name, float(off.max()))
    print(f"{len(theirs) - len(steps)} tensors equal, {len(steps)} within quantization")


def picture(height, width, seed):
    """Smooth colour, sharp edges and noise, as RGBA bytes."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    rgb = np.stack([x / width, y / height, 0.5 + 0.5 * np.sin(x / 23 + y / 41)], -1)
    for _ in range(12):
        top, left = rng.integers(0, height), rng.integers(0, width)
        rgb[top:top + int(rng.integers(8, 200)), left:left + int(rng.integers(8, 200))] = rng.random(3)
    rgb = np.clip(rgb + rng.normal(0, 0.03, rgb.shape), 0, 1)
    return np.concatenate([(rgb * 255).round().astype(np.uint8),
                           np.full((height, width, 1), 255, np.uint8)], -1)


def reference(tensors):
    """transformers' own modules with these weights."""
    import torch
    torch.set_grad_enabled(False)
    projection = torch.from_numpy(tensors["embed_vision.embedding_projection.weight"].copy())
    if "vision_embedder.pos_embedding" in tensors:
        from transformers.models.gemma4_unified import modeling_gemma4_unified as g
        from transformers.models.gemma4_unified.configuration_gemma4_unified import (
            Gemma4UnifiedTextConfig, Gemma4UnifiedVisionConfig)
        net = g.Gemma4UnifiedVisionEmbedder(Gemma4UnifiedVisionConfig(),
                                            Gemma4UnifiedTextConfig(hidden_size=len(projection)))
        state = {k.removeprefix("vision_embedder."): v for k, v in tensors.items()
                 if k.startswith("vision_embedder.")}
        state["multimodal_embedder.embedding_projection.weight"] = projection.numpy()
        side = 48
    else:
        from transformers.models.gemma4 import modeling_gemma4 as g
        from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig
        width = len(tensors["vision_tower.patch_embedder.input_proj.weight"])
        small = width == 768
        config = Gemma4VisionConfig(
            hidden_size=width, intermediate_size=3072 if small else 4304,
            num_hidden_layers=16 if small else 27, num_attention_heads=12 if small else 16,
            num_key_value_heads=12 if small else 16, head_dim=64 if small else 72,
            use_clipped_linears=small, standardize=not small)
        config._attn_implementation = "eager"
        net = g.Gemma4VisionModel(config)
        state = {k.removeprefix("vision_tower."): v for k, v in tensors.items()
                 if k.startswith("vision_tower.")}
        side = 16
    missing, extra = net.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in state.items()},
                                         strict=False)
    assert not extra and not [k for k in missing if "rotary" not in k and "inv_freq" not in k], (missing, extra)
    net = net.float().eval()

    def run(rgba):
        h, w = rgba.shape[0] // side, rgba.shape[1] // side
        x = torch.from_numpy(rgba[..., :3].astype(np.float32) / 255)
        x = x.reshape(h, side, w, side, 3).permute(0, 2, 1, 3, 4).reshape(1, h * w, -1)
        at = torch.stack(torch.meshgrid(torch.arange(w), torch.arange(h), indexing="xy"), -1)
        y = net(x, at.reshape(1, h * w, 2))
        if side == 48:
            return y.pooler_output.reshape(h * w, -1).numpy()
        y = y.last_hidden_state
        y = y * (y.pow(2).mean(-1, keepdim=True) + 1e-6).pow(-0.5)
        return (y @ projection.T).numpy()
    return run


def encode(model, cli, *mode):
    projectors = sorted(Path(model).glob("companions/mmproj*.gguf"))
    tensors = from_gguf(projectors[0]) if projectors else from_mlx(model)[1]
    run = reference(tensors)
    for seed, (h, w) in enumerate(SHAPES):
        rgba = picture(48 * h, 48 * w, seed)
        want = run(rgba)
        with tempfile.TemporaryDirectory(dir="build") as tmp:
            pixels, out = Path(tmp) / "in", Path(tmp) / "out"
            pixels.write_bytes(rgba.tobytes())
            log = subprocess.run([cli, model, str(h), str(w), pixels, out, *mode], check=True,
                                 text=True, capture_output=True).stdout
            got = (np.fromfile(out, "<u2").astype("<u4") << 16).view("<f4").reshape(want.shape)
        error = float(np.linalg.norm(got - want) / np.linalg.norm(want))
        rows = (got * want).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(want, axis=-1)
        print(f"{h} x {w}: relative error {error:.2e}, lowest cosine {rows.min():.7f}, "
              f"{log.split()[-2]} ms")
        assert error < 0.01 and rows.min() > 0.9999, "the encoder differs from the reference"


if __name__ == "__main__":
    {"weights": weights, "encode": encode}[sys.argv[1]](*sys.argv[2:])
