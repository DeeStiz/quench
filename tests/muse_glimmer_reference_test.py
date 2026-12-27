"""Check the Muse Glimmer CPU oracle on the same small weights in three formats."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from muse_glimmer_reference import ShardReader, forward

H = 256
V = 16448  # project the vocabulary in more than one slice
TC = dict(num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2, head_dim=32,
          hidden_size=H, intermediate_size=2 * H, sliding_window=3, rms_norm_eps=1e-5,
          post_norm_eps=1e-8, qk_scale_factor=3.87, output_multiplier=0.2,
          final_logit_softcapping=20.0, layer_rope_theta=[500000, 0],
          layer_types=["sliding_attention", "full_attention"], vocab_size=V)


def store(path, data):
    header = {}
    raw = bytearray()
    for name, (kind, values) in data.items():
        header[name] = dict(shape=values.shape, dtype=kind, data_offsets=[len(raw), len(raw) + values.nbytes])
        raw.extend(values.tobytes())
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(len(text).to_bytes(8, "little") + text + raw)


def build(path, fmt):
    rng = np.random.default_rng(399)
    data = {}

    def bf16(x):
        return "BF16", (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)

    def matrix(name, n, k):
        codes = rng.integers(0, 16, (n, k), np.uint8)
        packed = codes[:, ::2] | codes[:, 1::2] << 4
        if fmt == "dense":
            data[name + ".weight"] = bf16((codes.astype(np.float32) - 8) * 2**-7)
        elif fmt == "packed":
            data[name + ".weight_packed"] = "U8", packed
            data[name + ".weight_scale"] = "F16", np.full((n, k // 256), 2**-7, np.float16)
            data[name + ".weight_offset"] = "F16", np.full((n, k // 256), -8, np.float16)
        else:
            data[name + ".weight"] = "U32", packed.view(np.uint32)
            data[name + ".scales"] = bf16(np.full((n, k // 64), 2**-7))
            data[name + ".biases"] = bf16(np.full((n, k // 64), -8 * 2**-7))

    text = "language_model.model" if fmt == "affine" else "model.language_model"
    matrix(text + ".embed_tokens", V, H)
    matrix("language_model.lm_head" if fmt == "affine" else "lm_head", V, H)
    data[text + ".norm.weight"] = bf16(np.ones(H))
    for i in range(2):
        p = f"{text}.layers.{i}"
        for norm in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            data[f"{p}.{norm}_layernorm.weight"] = bf16(rng.uniform(-.25, .25, H))
        for name in ("q", "k", "v", "gate", "o"):
            matrix(f"{p}.self_attn.{name}_proj", 64 if name in ("k", "v") else H, H)
        for name in ("up", "gate"):
            matrix(f"{p}.mlp.{name}_proj", 2 * H, H)
        matrix(f"{p}.mlp.down_proj", H, 2 * H)
    store(path / "small.safetensors", data)


def run():
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(128 << 20)
    ids = [16, 7, 4, 7, V - 1, 0, 64]
    results = {}
    for fmt in ("packed", "affine", "dense"):
        with tempfile.TemporaryDirectory() as path:
            build(Path(path), fmt)
            reader = ShardReader(path)
            for dtype in (mx.float32, mx.bfloat16):
                seen = []

                def observe(name, x):
                    assert x.shape[0] == len(ids)
                    seen.append((name, x.shape[1]))

                scores, taps = forward(reader, {"text_config": TC}, ids, True, dtype, len(ids), observe)
                assert len(seen) == len(dict(seen)) == 9
                assert [n for _, n in seen] == [H, H, H, 2 * H] * 2 + [H]
                assert scores.shape == (len(ids), V) and taps.shape == (2, H)
                assert np.isfinite(scores).all()
                if str(dtype) in results:
                    for got, want in zip((scores, taps), results[str(dtype)], strict=True):
                        np.testing.assert_array_equal(got, want)
                else:
                    results[str(dtype)] = scores, taps
                print(fmt, dtype, hashlib.sha256(scores.tobytes() + taps.tobytes()).hexdigest())


if __name__ == "__main__":
    run()
