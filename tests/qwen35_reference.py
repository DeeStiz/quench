"""Tiny synthetic Qwen3.5 checkpoint (with an ACE loop sidecar) and its MLX reference.

Usage: python tests/qwen35_reference.py OUT_DIR [--ace-ref PATH]

Writes, with random BF16 weights in the real tensor naming (model.language_model.*,
HF conv1d [C, 1, K], offset norms):
  OUT_DIR/plain/  config.json + model.safetensors              (no loop)
  OUT_DIR/loop/   the same, plus loop/{config.json, weights.safetensors,
                  initial_state.safetensors}                    (layout [2, 2, 2])
  OUT_DIR/ace/    the looped model with the ACE LM's 280,845-ID vocabulary (another
                  random tied embedding, ~144 MB) for the stage head checks at the
                  real token IDs (--ace-vocab 0 skips it)
  OUT_DIR/reference.json
The model keeps the production head geometry (attention 8 query / 2 KV heads of
256 with 64 rotary channels and an output gate, GatedDeltaNet 16 / 16 heads of
128, conv kernel 4) with hidden 256, 6 layers (full attention every 2nd), MLP 512
and vocabulary 512.

The reference runs on the MLX CPU device: mlx_lm.models.qwen3_5 for the plain
model and, for the loop, upstream acemusic/lm/flash_loop.py (Boundary, PositionTap,
Head.restrict) with CORE set to the tiny layout, at loop depths 1, 2 and 3. It
records greedy IDs and every step's BF16 logits for fixed prompts (prefill of the
whole prompt, then one ID at a time with mlx_lm caches), a restricted-head run
(block range and allow list) and hidden taps after chosen logical layers.
"""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

import mlx.core as mx

mx.set_default_device(mx.cpu)

import numpy as np  # noqa: E402
from mlx_lm.utils import load_model  # noqa: E402

BF = mx.bfloat16
H, LAYERS, INTER, VOCAB = 256, 6, 512, 512
HEADS, KV, HD = 8, 2, 256
KH, VH, KD, VD, CK = 16, 16, 128, 128, 4
LAYOUT = [2, 2, 2]
INITIAL_ROWS = 256
PROMPTS = [[7], [11, 300, 42, 5, 99, 260, 1], [(i * 37 + 3) % VOCAB for i in range(23)]]
ACE_VOCAB = 280845
# Text, control and music-code IDs of the ACE LM's vocabulary (codes from 248077).
ACE_PROMPTS = [[248045, 872, 198], [248045, 77091, 198, 248068, 1000, 248069, 248079],
               [(i * 9973 + 11) % ACE_VOCAB for i in range(19)]]
TOKENS = 12
EOS = 2


def config():
    types = ["linear_attention" if (i + 1) % 2 else "full_attention" for i in range(LAYERS)]
    text = {
        "model_type": "qwen3_5_text", "hidden_size": H, "num_hidden_layers": LAYERS,
        "intermediate_size": INTER, "vocab_size": VOCAB, "num_attention_heads": HEADS,
        "num_key_value_heads": KV, "head_dim": HD, "attn_output_gate": True,
        "attention_bias": False, "full_attention_interval": 2, "layer_types": types,
        "linear_num_key_heads": KH, "linear_num_value_heads": VH, "linear_key_head_dim": KD,
        "linear_value_head_dim": VD, "linear_conv_kernel_dim": CK, "rms_norm_eps": 1e-6,
        "hidden_act": "silu", "tie_word_embeddings": True, "eos_token_id": EOS,
        "max_position_embeddings": 262144, "mlp_only_layers": [],
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                            "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                            "rope_type": "default"},
        "partial_rotary_factor": 0.25,
    }
    return {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
            "text_config": text, "tie_word_embeddings": True, "vocab_size": VOCAB}


def weights(initial_rows=INITIAL_ROWS):
    mx.random.seed(20261211)

    def w(*shape, scale):
        return (mx.random.normal(shape) * scale).astype(BF)

    p = "model.language_model."
    t = {p + "embed_tokens.weight": w(VOCAB, H, scale=0.25), p + "norm.weight": w(H, scale=0.1)}
    C = 2 * KH * KD + VH * VD
    for i in range(LAYERS):
        q = f"{p}layers.{i}."
        t[q + "input_layernorm.weight"] = w(H, scale=0.1)
        t[q + "post_attention_layernorm.weight"] = w(H, scale=0.1)
        t[q + "mlp.gate_proj.weight"] = w(INTER, H, scale=H ** -0.5)
        t[q + "mlp.up_proj.weight"] = w(INTER, H, scale=H ** -0.5)
        t[q + "mlp.down_proj.weight"] = w(H, INTER, scale=INTER ** -0.5)
        if (i + 1) % 2:
            a = q + "linear_attn."
            t[a + "in_proj_qkv.weight"] = w(C, H, scale=H ** -0.5)
            t[a + "in_proj_z.weight"] = w(VH * VD, H, scale=H ** -0.5)
            t[a + "in_proj_a.weight"] = w(VH, H, scale=H ** -0.5)
            t[a + "in_proj_b.weight"] = w(VH, H, scale=H ** -0.5)
            t[a + "A_log"] = mx.log(mx.random.uniform(1, 16, (VH,))).astype(BF)
            t[a + "dt_bias"] = w(VH, scale=0.5)
            t[a + "conv1d.weight"] = w(C, 1, CK, scale=0.5)
            t[a + "norm.weight"] = (1.0 + w(VD, scale=0.1).astype(mx.float32)).astype(BF)
            t[a + "out_proj.weight"] = w(H, VH * VD, scale=(VH * VD) ** -0.5)
        else:
            a = q + "self_attn."
            t[a + "q_proj.weight"] = w(2 * HEADS * HD, H, scale=H ** -0.5)
            t[a + "k_proj.weight"] = w(KV * HD, H, scale=H ** -0.5)
            t[a + "v_proj.weight"] = w(KV * HD, H, scale=H ** -0.5)
            t[a + "o_proj.weight"] = w(H, HEADS * HD, scale=(HEADS * HD) ** -0.5)
            t[a + "q_norm.weight"] = w(HD, scale=0.1)
            t[a + "k_norm.weight"] = w(HD, scale=0.1)
    loop = {"projection.weight": w(H, H, scale=H ** -0.5), "dt_bias": w(H, scale=0.5),
            "log_a": w(H, scale=0.5)}
    initial = (mx.random.normal((initial_rows, H), dtype=BF, key=mx.random.key(42))
               / math.sqrt(H))
    return t, loop, initial


def u16(a):
    return np.array(a.astype(BF).view(mx.uint16)).reshape(-1).tolist()


def greedy(model, prompt, tokens):
    cache = model.make_cache()
    logits = model(mx.array([prompt]), cache=cache)[0, -1]
    ids, steps = [], []
    for n in range(tokens):
        mx.eval(logits)
        token = int(mx.argmax(logits).item())
        ids.append(token)
        steps.append(u16(logits))
        if n + 1 < tokens:
            logits = model(mx.array([[token]]), cache=cache)[0, -1]
    return ids, steps


def load(path, flash_loop=None):
    kwargs = {}
    if flash_loop is not None:
        kwargs = {"model_config": {"checkpoint": str(path)},
                  "get_model_classes": lambda config: (flash_loop.Model, flash_loop.ModelArgs)}
    model, _ = load_model(Path(path), **kwargs)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--ace-ref", default=os.environ.get("ACE_REF", str(Path.home() / "Worktrees/ace-music-ref")))
    parser.add_argument("--initial-rows", type=int, default=INITIAL_ROWS)
    parser.add_argument("--ace-vocab", type=int, default=ACE_VOCAB)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    plain, looped = out / "plain", out / "loop"
    (looped / "loop").mkdir(parents=True)
    plain.mkdir()
    tensors, loop_tensors, initial = weights(args.initial_rows)
    for d in (plain, looped):
        (d / "config.json").write_text(json.dumps(config(), indent=1))
        mx.save_safetensors(str(d / "model.safetensors"), tensors)
    (looped / "loop" / "config.json").write_text(json.dumps(
        {"layout": LAYOUT, "depth": 2, "injection": "orthoinj", "ortho_eps": 1e-06}))
    mx.save_safetensors(str(looped / "loop" / "weights.safetensors"), loop_tensors)
    mx.save_safetensors(str(looped / "loop" / "initial_state.safetensors"),
                        {"initial_state": initial})
    if args.ace_vocab:
        ace = out / "ace"
        shutil.copytree(looped / "loop", ace / "loop")
        cfg = config()
        cfg["vocab_size"] = cfg["text_config"]["vocab_size"] = args.ace_vocab
        cfg["text_config"]["eos_token_id"] = 248044
        (ace / "config.json").write_text(json.dumps(cfg, indent=1))
        big = dict(tensors)
        big["model.language_model.embed_tokens.weight"] = (
            mx.random.normal((args.ace_vocab, H), key=mx.random.key(7)) * 0.25).astype(BF)
        mx.save_safetensors(str(ace / "model.safetensors"), big)
        del big

    ref = {"prompts": PROMPTS, "tokens": TOKENS, "vocab": VOCAB, "hidden": H, "runs": {},
           "ace": {"vocab": args.ace_vocab, "prompts": ACE_PROMPTS} if args.ace_vocab else None}
    model = load(plain)
    ref["runs"]["plain"] = [dict(zip(("ids", "logits"), greedy(model, p, TOKENS))) for p in PROMPTS]

    sys.path.insert(0, args.ace_ref)
    flash_loop = importlib.import_module("acemusic.lm.flash_loop")
    flash_loop.CORE = range(LAYOUT[0], LAYOUT[0] + LAYOUT[1])
    for depth in (1, 2, 3):
        os.environ["ACEMUSIC_LOOP_DEPTH"] = str(depth)
        model = load(looped, flash_loop)
        assert len(model.layers) == 2 + 2 * depth + 2
        runs = [dict(zip(("ids", "logits"), greedy(model, p, TOKENS))) for p in PROMPTS]
        ref["runs"][f"loop{depth}"] = runs
        if depth != 2:
            continue
        # Restricted heads (flash_loop Head.restrict): a block range, then an allow list.
        prompt = PROMPTS[1]
        model.set_head(block=(0, 299))
        ids, steps = greedy(model, prompt, TOKENS)
        ref["block"] = {"range": [0, 299], "ids": ids, "logits": steps}
        allow = list(range(100, 164)) + [EOS, 400]
        model.set_head(allow=allow)
        ids, steps = greedy(model, prompt, TOKENS)
        ref["allow"] = {"ranges": [[100, 163], [EOS, EOS], [400, 400]], "ids": ids,
                        "logits": steps}
        model.set_head()
        # Hidden taps: each logical layer's output on the prefill of the longest prompt.
        tower = model.language_model.model
        taps = [1, 3, 5, 7]
        seen = {}

        class Recorder(flash_loop._Wrapped):
            def __init__(self, layer, loop, index):
                super().__init__(layer, loop)
                self._index = index

            def __call__(self, hidden, mask=None, cache=None):
                result = self.layer(hidden, mask=mask, cache=cache)
                seen[self._index] = result
                return result

        original = list(tower.layers)
        for i in taps:
            tower.layers[i] = Recorder(original[i], None, i)
        model(mx.array([PROMPTS[2]]), cache=model.make_cache())
        tower.layers = original
        ref["taps"] = {"layers": taps, "prompt": PROMPTS[2],
                       "rows": {str(i): u16(seen[i][0]) for i in taps}}
    (out / "reference.json").write_text(json.dumps(ref))
    print(json.dumps({"out": str(out), "runs": {k: [r["ids"] for r in v]
                                                for k, v in ref["runs"].items()},
                      "block": ref["block"]["ids"], "allow": ref["allow"]["ids"]}))


if __name__ == "__main__":
    main()
