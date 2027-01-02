"""quench check on synthetic checkpoints and simulated Macs (no GPU). One test
reads a local Qwen4 checkpoint's headers when present, and skips otherwise.

The binder cases pin which tensors Metal counts twice (mapped and copied);
the capacity cases pin the verdicts and the context search on 4-64 GiB Macs.
"""

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from gemma_mmproj_test import SMALL, encoder, settings, write_sparse

RUNNER = Path(sys.argv.pop(1)).resolve()
# No engine would load these tiny checkpoints; the arithmetic tests skip the
# adapters' config checks, and test_engine_checks_run_first covers them.
os.environ["QUENCH_PLAN_SKIP_ADAPTER_CHECK"] = "1"
PAGE = 16384
SIZES = {"BF16": 2, "F32": 4, "U32": 4, "U8": 1}


def pg(n):
    return (n + PAGE - 1) // PAGE * PAGE


def write_model(root, config, tensors, start_mod=0, index=True):
    """tensors: [(name, dtype, shape)] laid out back to back; the payload
    starts at a file offset congruent to start_mod modulo 16."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config))
    header, offset = {}, 0
    for name, dtype, shape in tensors:
        size = SIZES[dtype]
        for d in shape:
            size *= d
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    raw += b" " * ((start_mod - 8 - len(raw)) % 16)
    with open(root / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        f.truncate(8 + len(raw) + offset)
    if index:
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {name: "model.safetensors" for name, _, _ in tensors}}))
    return 8 + len(raw)


# The planners read each family's config with the adapter's own loader, so the
# fixtures hold configs those loaders accept.
# Nemotron-H: three blocks at Nemotron 3.5 Lightning 30B-A3B's widths.
NEMOTRON = {
    "model_type": "nemotron_h", "layers_block_type": ["mamba", "attention", "moe"],
    "hidden_size": 2688, "vocab_size": 131072, "num_attention_heads": 32,
    "num_key_value_heads": 2, "head_dim": 128, "mamba_num_heads": 64, "mamba_head_dim": 64,
    "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4, "n_routed_experts": 128,
    "num_experts_per_tok": 6, "moe_intermediate_size": 1856,
    "moe_shared_expert_intermediate_size": 3712, "n_shared_experts": 1,
    "layer_norm_epsilon": 1e-5, "routed_scaling_factor": 2.5, "use_conv_bias": True,
    "eos_token_id": [2, 11], "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}
BLOCKS = {"M": "mamba", "*": "attention", "E": "moe"}
LIGHTNING = dict(NEMOTRON, layers_block_type=[
    BLOCKS[kind] for kind in "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"])
QWEN35 = {
    "model_type": "qwen3_5", "text_config": {
        "model_type": "qwen3_5_text", "num_hidden_layers": 16, "full_attention_interval": 2,
        "layer_types": ["linear_attention", "full_attention"] * 8,
        "linear_conv_kernel_dim": 4, "linear_num_key_heads": 2, "linear_key_head_dim": 32,
        "linear_num_value_heads": 2, "linear_value_head_dim": 32, "num_key_value_heads": 8,
        "head_dim": 256, "vocab_size": 4096, "hidden_size": 2048, "intermediate_size": 4096,
        "num_attention_heads": 8, "eos_token_id": 1, "rms_norm_eps": 1e-6}}


def qwen35(hidden, intermediate, tied):
    """Qwen3.5 4B (2,560 wide) and Dust 9B (4,096 wide) differ in two widths."""
    return {"model_type": "qwen3_5", "tie_word_embeddings": tied, "text_config": {
        "model_type": "qwen3_5_text", "num_hidden_layers": 32, "full_attention_interval": 4,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
        "linear_conv_kernel_dim": 4, "linear_num_key_heads": 16, "linear_key_head_dim": 128,
        "linear_num_value_heads": 32, "linear_value_head_dim": 128, "num_key_value_heads": 4,
        "num_attention_heads": 16, "head_dim": 256, "vocab_size": 248320,
        "hidden_size": hidden, "intermediate_size": intermediate, "eos_token_id": 248044,
        "rms_norm_eps": 1e-6, "tie_word_embeddings": tied,
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}}}


# A DFlash2 draft in the format of Qwen3.8 27B's, at QWEN35's widths.
QWEN35_DRAFT = {
    "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "is_causal": False,
    "attention_bias": False, "hidden_act": "silu",
    "hidden_size": 2048, "intermediate_size": 4096, "vocab_size": 4096, "num_hidden_layers": 5,
    "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-6,
    "layer_types": ["sliding_attention"] * 5, "sliding_window": 2048, "use_sliding_window": True,
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
                      "mask_token_id": 4090, "selector_rank": 256, "selector_top_k": 16,
                      "target_layer_ids": [1, 4, 7, 10, 13]}}


def qwen35_draft_tensors(hidden, inter, vocab):
    q, kv, conv = 2048, 1024, hidden // 4
    tensors = [("fc.weight", [hidden, 5 * hidden]), ("hidden_norm.weight", [hidden]),
               ("norm.weight", [hidden]),
               ("candidate_selector.hidden_projection.weight", [256, hidden]),
               ("candidate_selector.predecessor_codebook", [vocab, 256]),
               ("candidate_selector.successor_codebook", [vocab, 256])]
    for i in range(5):
        tensors += [(f"layers.{i}.{name}", shape) for name, shape in (
            ("input_layernorm.weight", [hidden]), ("post_attention_layernorm.weight", [hidden]),
            ("self_attn.q_norm.weight", [128]), ("self_attn.k_norm.weight", [128]),
            ("self_attn.q_proj.weight", [q, hidden]), ("self_attn.k_proj.weight", [kv, hidden]),
            ("self_attn.v_proj.weight", [kv, hidden]), ("self_attn.o_proj.weight", [hidden, q]),
            ("mlp.gate_proj.weight", [inter, hidden]), ("mlp.up_proj.weight", [inter, hidden]),
            ("mlp.down_proj.weight", [hidden, inter]),
            ("attention_conv.kernel_projection.weight", [conv, hidden]),
            ("mlp_conv.kernel_projection.weight", [conv, hidden]),
            ("attention_conv.base_kernel", [2, 2, hidden]),
            ("mlp_conv.base_kernel", [2, 2, hidden]))]
    return [(name, "BF16", shape) for name, shape in tensors]


# Inkling-2 Mini's text_config.
INKLING = {"model_type": "inkling2_loop", "eos_token_id": 200006, "text_config": {
    "model_type": "inkling2_loop_text", "hidden_size": 2304, "num_hidden_layers": 24,
    "vocab_size": 201024, "unpadded_vocab_size": 200058, "num_attention_heads": 24,
    "num_key_value_heads": 8, "head_dim": 128, "d_rel": 16, "rel_extent": 1024,
    "q_bias": False, "o_bias": False, "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6, "use_value_norm_no_gamma": True,
    "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8,
    "local_layer_ids": [layer for layer in range(24) if layer % 6 != 5],
    "sconv_kernel_size": 4, "final_logit_softcapping": 30, "swa_head_dim": 128,
    "swa_num_attention_heads": 24, "swa_num_key_value_heads": 8, "sliding_window_size": 1024,
    "n_layers_per_attn_res_block": 6, "attn_res_normalize_values": True,
    "n_routed_experts": 128, "num_experts_per_tok": 8, "n_shared_experts": 0,
    "intermediate_size": 1152, "mlp_gate_softcap": 4, "mlp_up_softcap": 25, "route_scale": 8,
    "use_gate_bias": True,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64,
                    "is_varloop": False}}}
GEMMA = {
    "model_type": "gemma4_text", "layer_types": ["sliding_attention", "full_attention"],
    "hidden_size": 64, "intermediate_size": 128, "vocab_size": 4096,
    "num_attention_heads": 2, "head_dim": 32, "global_head_dim": 64,
    "num_key_value_heads": 1, "num_global_key_value_heads": 1, "sliding_window": 1024,
    "max_position_embeddings": 32768}
# The Gemma 4 releases: type, hidden, dense MLP, layers, heads, KV heads, KV
# heads of global layers, experts.
GEMMA4 = {"12B": ("gemma4_unified", 3840, 15360, 48, 16, 8, 1, 0),
          "26B": ("gemma4", 2816, 2112, 30, 16, 8, 2, 128),
          "31B": ("gemma4", 5376, 21504, 60, 32, 16, 4, 0),
          "E2B": ("gemma4", 1536, 6144, 35, 8, 1, 1, 0),
          "E4B": ("gemma4", 2560, 10240, 42, 8, 2, 2, 0)}
# What E2B and E4B add: layers that read an earlier one's cache, how often a full
# layer comes, whether the former have a feed-forward twice as wide.
GEMMA4_SMALL = {"E2B": (20, 5, True), "E4B": (18, 6, False)}


def gemma4_release(name, quantization, bits):
    """config.json and full-size tensor headers of a release's text tower.
    bits(module) is the width of a matrix's codes, 0 for a plain BF16 one."""
    kind, hidden, ff, layers, heads, kv, global_kv, experts = GEMMA4[name]
    shared, period, wide = GEMMA4_SMALL.get(name, (0, 6, False))
    inputs = 256 if shared else 0
    text = {"model_type": kind + "_text", "hidden_size": hidden, "intermediate_size": ff,
            "vocab_size": 262144, "num_hidden_layers": layers, "num_attention_heads": heads,
            "num_key_value_heads": kv, "num_global_key_value_heads": global_kv, "head_dim": 256,
            "global_head_dim": 512, "sliding_window": 512 if shared else 1024,
            "num_kv_shared_layers": shared,
            "hidden_size_per_layer_input": inputs, "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "max_position_embeddings": 131072 if shared else 262144,
            "tie_word_embeddings": True, "attention_k_eq_v": not shared,
            "enable_moe_block": bool(experts), "attention_bias": False,
            "use_double_wide_mlp": wide, "hidden_activation": "gelu_pytorch_tanh",
            "layer_types": ["full_attention" if i % period == period - 1 else "sliding_attention"
                            for i in range(layers)],
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000},
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000,
                                   "partial_rotary_factor": 0.25}}}
    if experts:
        text.update(num_experts=experts, top_k_experts=8, moe_intermediate_size=704)
    if shared:
        text.update(num_global_key_value_heads=None, num_experts=None, top_k_experts=None,
                    vocab_size_per_layer_input=262144)
    out = []

    def matrix(module, n, k, *bank):
        module, b = "language_model.model." + module, bits(module)
        if not b:
            out.append((module + ".weight", "BF16", [*bank, n, k]))
            return
        out.append((module + ".weight", "U32", [*bank, n, k * b // 32]))
        out.append((module + ".scales", "BF16", [*bank, n, k // 64]))
        out.append((module + ".biases", "BF16", [*bank, n, k // 64]))

    def vector(module, n):
        out.append(("language_model.model." + module, "BF16", [n]))

    matrix("embed_tokens", 262144, hidden)
    vector("norm.weight", hidden)
    if shared:
        matrix("embed_tokens_per_layer", 262144, layers * inputs)
        matrix("per_layer_model_projection", layers * inputs, hidden)
        vector("per_layer_projection_norm.weight", inputs)
    for i, layer in enumerate(text["layer_types"]):
        at, d = f"layers.{i}.", 256 if layer == "sliding_attention" else 512
        keys = d * (kv if d == 256 else global_kv)
        vector(at + "layer_scalar", 1)
        matrix(at + "self_attn.q_proj", d * heads, hidden)
        owner = i < layers - shared
        width = ff if owner or not wide else 2 * ff
        if owner:
            matrix(at + "self_attn.k_proj", keys, hidden)
            vector(at + "self_attn.k_norm.weight", d)
        if owner and (d == 256 or shared):  # the large models' global layers use keys as values
            matrix(at + "self_attn.v_proj", keys, hidden)
        matrix(at + "self_attn.o_proj", hidden, d * heads)
        vector(at + "self_attn.q_norm.weight", d)
        matrix(at + "mlp.gate_proj", width, hidden)
        matrix(at + "mlp.up_proj", width, hidden)
        matrix(at + "mlp.down_proj", hidden, width)
        if shared:
            matrix(at + "per_layer_input_gate", inputs, hidden)
            matrix(at + "per_layer_projection", hidden, inputs)
            vector(at + "post_per_layer_input_norm.weight", hidden)
        norms = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                 "post_feedforward_layernorm"]
        if experts:
            matrix(at + "router.proj", experts, hidden)
            matrix(at + "experts.switch_glu.gate_proj", 704, hidden, experts)
            matrix(at + "experts.switch_glu.up_proj", 704, hidden, experts)
            matrix(at + "experts.switch_glu.down_proj", hidden, 704, experts)
            vector(at + "router.scale", hidden)
            vector(at + "router.per_expert_scale", experts)
            norms += ["pre_feedforward_layernorm_2", "post_feedforward_layernorm_1",
                      "post_feedforward_layernorm_2"]
        for norm in norms:
            vector(at + norm + ".weight", hidden)
    return {"model_type": kind, "quantization": quantization, "text_config": text}, out


def write_gemma4_gguf(root, name):
    """A dense release as one GGUF file, with matrices in Q4_0. The payload is a hole."""
    names = {"embed_tokens": "token_embd", "norm": "output_norm", "embed_tokens_per_layer": "per_layer_token_embd",
             "per_layer_model_projection": "per_layer_model_proj", "per_layer_projection_norm": "per_layer_proj_norm",
             "layer_scalar": "layer_output_scale.weight", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
             "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
             "self_attn.k_norm": "attn_k_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
             "mlp.down_proj": "ffn_down", "per_layer_input_gate": "inp_gate", "per_layer_projection": "proj",
             "post_per_layer_input_norm": "post_norm", "input_layernorm": "attn_norm",
             "post_attention_layernorm": "post_attention_norm", "pre_feedforward_layernorm": "ffn_norm",
             "post_feedforward_layernorm": "post_ffw_norm"}
    config, tensors = gemma4_release(name, None, lambda module: 0)
    text = config["text_config"]
    kinds = text["layer_types"]
    shared, wide = text["num_kv_shared_layers"], text["use_double_wide_mlp"]

    def string(s):
        return struct.pack("<Q", len(s)) + s.encode()

    def value(v):
        if isinstance(v, list):
            return struct.pack("<IIQ", 9, 7 if isinstance(v[0], bool) else 4, len(v)) + b"".join(value(x)[4:] for x in v)
        if isinstance(v, bool):
            return struct.pack("<I?", 7, v)
        if isinstance(v, str):
            return struct.pack("<I", 8) + string(v)
        return struct.pack("<If" if isinstance(v, float) else "<II", 6 if isinstance(v, float) else 4, v)
    settings = {
        "block_count": len(kinds), "embedding_length": text["hidden_size"], "context_length": text["max_position_embeddings"],
        "feed_forward_length": [text["intermediate_size"] * (2 if wide and i >= len(kinds) - shared else 1)
                                for i in range(len(kinds))],
        "attention.head_count": text["num_attention_heads"],
        "attention.head_count_kv": [text["num_key_value_heads"] if kind == "sliding_attention"
                                    else text["num_global_key_value_heads"] or text["num_key_value_heads"] for kind in kinds],
        "attention.key_length": 512, "attention.key_length_swa": 256, "attention.layer_norm_rms_epsilon": 1e-6,
        "attention.sliding_window": text["sliding_window"], "attention.shared_kv_layers": shared,
        "attention.sliding_window_pattern": [kind == "sliding_attention" for kind in kinds],
        "embedding_length_per_layer_input": text["hidden_size_per_layer_input"], "final_logit_softcapping": 30.0,
        "rope.freq_base": 1000000.0, "rope.freq_base_swa": 10000.0}
    meta = [("general.architecture", "gemma4")] + [("gemma4." + k, v) for k, v in settings.items()]
    entries, offset = b"", 0
    listed = [("rope_freqs.weight", [256])]
    for full, _, shape in tensors:
        part, layer = full.removeprefix("language_model.model."), ""
        if part.startswith("layers."):
            _, i, part = part.split(".", 2)
            layer = f"blk.{i}."
        stem = part.removesuffix(".weight")
        listed.append((layer + names[stem] + (".weight" if stem != part else ""), shape))
    for tensor, shape in listed:
        packed = len(shape) == 2
        entries += string(tensor) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *reversed(shape), 2 if packed else 0, offset)
        size = math.prod(shape) * 18 // 32 if packed else 4 * shape[0]
        offset += (size + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(listed), len(meta))
    head += b"".join(string(k) + value(v) for k, v in meta) + entries
    head += b"\0" * (-len(head) % 32)
    root.mkdir(parents=True)
    with open(root / "model.gguf", "wb") as f:
        f.write(head + struct.pack("<256f", *[1.0] * 64, *[1e30] * 192))
        f.truncate(len(head) + offset)


def gemma4_draft(name):
    """config.json and tensors of Google's draft model for a release."""
    _, target, _, _, heads, kv, global_kv, _ = GEMMA4[name]
    small = name in GEMMA4_SMALL
    hidden, ff, heads = (256, 2048, 4) if small else (1024, 8192, heads)
    text = {"hidden_size": hidden, "intermediate_size": ff, "num_hidden_layers": 4,
            "num_attention_heads": heads, "num_key_value_heads": kv,
            "num_global_key_value_heads": global_kv, "head_dim": 256, "global_head_dim": 512,
            "vocab_size": 262144, "sliding_window": 512 if small else 1024, "rms_norm_eps": 1e-6,
            "hidden_activation": "gelu_pytorch_tanh", "tie_word_embeddings": True,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000},
                "full_attention": {"rope_type": "proportional", "rope_theta": 1000000,
                                   "partial_rotary_factor": 0.25}}}
    out = [("model.embed_tokens.weight", [262144, hidden]), ("model.norm.weight", [hidden]),
           ("pre_projection.weight", [hidden, 2 * target]), ("post_projection.weight", [target, hidden])]
    for i in range(4):
        d = 512 if i == 3 else 256
        out += [(f"model.layers.{i}.{part}", shape) for part, shape in (
            ("input_layernorm.weight", [hidden]), ("post_attention_layernorm.weight", [hidden]),
            ("pre_feedforward_layernorm.weight", [hidden]), ("post_feedforward_layernorm.weight", [hidden]),
            ("layer_scalar", [1]), ("self_attn.q_norm.weight", [d]),
            ("self_attn.q_proj.weight", [heads * d, hidden]), ("self_attn.o_proj.weight", [hidden, heads * d]),
            ("mlp.gate_proj.weight", [ff, hidden]), ("mlp.up_proj.weight", [ff, hidden]),
            ("mlp.down_proj.weight", [hidden, ff]))]
    return ({"model_type": "gemma4_assistant", "backbone_hidden_size": target, "text_config": text},
            [(part, "BF16", shape) for part, shape in out])


def size_of(tensors):
    return sum(math.prod(shape) * SIZES[dtype] for _, dtype, shape in tensors)


# The text settings of the released Qwen4-35B-A3B exports (src/qwen4_config.h).
QWEN4_TEXT = {
    "model_type": "qwen4_moe_text", "hidden_size": 2048, "hc_count": 4, "hc_lowrank": 256,
    "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
    "linear_num_key_heads": 16, "linear_num_value_heads": 32, "indexer_budget": 2048,
    "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_n_heads": 4,
    "indexer_kv_heads": 1, "num_experts": 256, "num_experts_per_tok": 8,
    "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
    "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ngram_size": 3, "heads_per_ngram": 8,
    "vocab_size": 248320, "attention_bias": False, "hidden_act": "silu",
    "output_gate_type": "sigmoid", "rms_norm_eps": 1e-06, "partial_rotary_factor": 0.25,
    "ple_layer_ids": [2],
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                        "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                        "type": "default"}}


# Muse Glimmer 1.5 30B's widths, with three sliding layers and one full one.
GLIMMER = {
    "model_type": "muse_glimmer_text", "quantization_config": {
        "quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256},
    "hidden_size": 6656, "intermediate_size": 19968, "vocab_size": 202048,
    "num_hidden_layers": 4, "num_attention_heads": 32, "num_key_value_heads": 2,
    "head_dim": 128, "sliding_window": 2048, "max_position_embeddings": 1048576,
    "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
    "output_multiplier": 0.196, "final_logit_softcapping": 20.0, "hidden_activation": "silu",
    "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
    "layer_rope_theta": [500000.0] * 3 + [0]}


def qwen4_config(layers=40, pattern="LLLA", **changes):
    """The released settings with layers layer kinds from pattern (L or A, repeated)."""
    kinds = ["full_attention" if pattern[i % len(pattern)] == "A" else "linear_attention"
             for i in range(layers)]
    text = dict(QWEN4_TEXT, num_hidden_layers=layers, layer_types=kinds)
    text.update(changes)
    return {"model_type": "qwen4_moe", "text_config": text}


TENSORS = [("language_model.a.weight", "BF16", [8, 8]),      # 128 B
           ("language_model.b.weight", "BF16", [3]),         # 6 B, ends unaligned
           ("language_model.c.weight", "BF16", [8, 8]),      # unaligned: copied
           ("language_model.q.weight", "U32", [4, 1]),       # quantized group
           ("language_model.q.scales", "BF16", [4]),
           ("language_model.q.biases", "BF16", [4]),
           ("language_model.d.weight", "BF16", [2])]


def qwen4_tensors(config):
    """Representative full-size Qwen4 tensor headers (matching tests/qwen4_graph_test.c)
    so the planner can run the real qd_model graph builder."""
    HIDDEN, STREAMS, VOCAB = 2048, 8192, 248320
    out = []

    def affine(base, experts, k, n, bits, group):
        prefix = (experts,) if experts > 1 else ()
        out.append((f"{base}.weight", "U32", [*prefix, n, k * bits // 32]))
        out.append((f"{base}.scales", "BF16", [*prefix, n, k // group]))
        out.append((f"{base}.biases", "BF16", [*prefix, n, k // group]))

    def hyper(base, inject):
        out.append((f"{base}.hc_norm.weight", "BF16", [STREAMS]))
        affine(f"{base}.input_mix_weight_down", 1, STREAMS, 256, 8, 64)
        affine(f"{base}.input_mix_weight_up", 1, 256, STREAMS, 8, 64)
        if inject:
            affine(f"{base}.block_inject_weight", 1, STREAMS, 4, 8, 64)

    for i, kind in enumerate(config["text_config"]["layer_types"]):
        base = f"language_model.model.layers.{i}"
        hyper(f"{base}.attn_hyper_connection", True)
        hyper(f"{base}.mlp_hyper_connection", True)
        if kind == "linear_attention":
            for name, k, n in (("in_proj_qkv", HIDDEN, 8192), ("in_proj_z", HIDDEN, 4096),
                               ("in_proj_a", HIDDEN, 32), ("in_proj_b", HIDDEN, 32),
                               ("out_proj", 4096, HIDDEN)):
                affine(f"{base}.linear_attn.{name}", 1, k, n, 4, 64)
            out.append((f"{base}.linear_attn.conv1d.weight", "BF16", [STREAMS, 4]))
            out.append((f"{base}.linear_attn.A_log", "BF16", [32]))
            out.append((f"{base}.linear_attn.dt_bias", "BF16", [32]))
            out.append((f"{base}.linear_attn.norm.weight", "BF16", [128]))
        else:
            for name, k, n in (("q_proj", HIDDEN, 8192), ("k_proj", HIDDEN, 512),
                               ("v_proj", HIDDEN, 512), ("o_proj", 4096, HIDDEN)):
                affine(f"{base}.self_attn.{name}", 1, k, n, 4, 64)
            affine(f"{base}.self_attn.indexer.index_qk_proj", 1, HIDDEN, 640, 4, 64)
            out.append((f"{base}.self_attn.q_norm.weight", "BF16", [256]))
            out.append((f"{base}.self_attn.k_norm.weight", "BF16", [256]))
            out.append((f"{base}.self_attn.indexer.k_layernorm.weight", "BF16", [128]))
            out.append((f"{base}.self_attn.indexer.q_layernorm.weight", "BF16", [128]))
        out.append((f"{base}.mlp.gate.weight", "BF16", [256, HIDDEN]))
        affine(f"{base}.mlp.shared_expert_gate", 1, HIDDEN, 1, 8, 64)
        for shared, bits, group in ((0, 4, 64), (1, 8, 128)):
            group_name = "shared_expert" if shared else "switch_mlp"
            experts = 1 if shared else 256
            for j, part in enumerate(("gate_proj", "up_proj", "down_proj")):
                affine(f"{base}.mlp.{group_name}.{part}", experts,
                       512 if j == 2 else HIDDEN, HIDDEN if j == 2 else 512, bits, group)

    hyper("language_model.model.hyper_connection_mixer", False)
    ple = "language_model.model.layers.1.ple"
    out.append((f"{ple}.ple_embedding.ngram_embedding.weight_scale", "BF16", [1]))
    out.append((f"{ple}.conv1d.weight", "BF16", [STREAMS, 4]))
    affine(f"{ple}.key_proj", 1, HIDDEN, 8192, 8, 64)
    affine(f"{ple}.value_proj", 1, HIDDEN, HIDDEN, 8, 64)
    for norm in ("norm_key", "norm_query", "norm_conv"):
        out.append((f"{ple}.{norm}.weight", "BF16", [STREAMS]))
    for table, cols in (("language_model.model.embed_tokens", 512),
                        ("language_model.lm_head", 384)):
        out.append((f"{table}.weight", "U32", [VOCAB, cols]))
        out.append((f"{table}.scales", "BF16", [VOCAB, 32]))
        out.append((f"{table}.biases", "BF16", [VOCAB, 32]))
    return out


class Check(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def check(self, model, *args, code=None):
        r = subprocess.run([RUNNER, "check", model, *args, "--json"], capture_output=True, text=True)
        if code is not None:
            self.assertEqual(r.returncode, code, r.stderr + r.stdout)
        return json.loads(r.stdout) if r.stdout.strip() else None, r

    def test_binder_counts_unaligned_copies(self):
        # Untyped (Nemotron): a, b and the quantized group map in one span;
        # c and d sit at unaligned offsets and are copied. c is a hole that
        # holds no page of its own, so the span bridges it; d at the end is
        # left out.
        start = write_model(self.root / "nem", NEMOTRON, TENSORS, start_mod=0)
        plan, _ = self.check(str(self.root / "nem"), "--memory-gib", "64", code=0)
        self.assertEqual(plan["weight_copies"], 2 * PAGE)
        self.assertEqual(plan["weight_duplicates"], 128 + 4)  # c, and d in the span's last page
        self.assertEqual(plan["weights"], pg(start % PAGE + 294) + 2 * PAGE)
        self.assertEqual(plan["weight_buffers"], 3)
        # Typed (Gemma) copies unaligned quantized tensors too, so the span
        # ends after b.
        start = write_model(self.root / "gem", GEMMA, TENSORS, start_mod=0)
        plan, _ = self.check(str(self.root / "gem"), "--memory-gib", "64", code=0)
        self.assertEqual(plan["weight_copies"], 5 * PAGE)  # c, q.weight, q.scales, q.biases, d
        self.assertEqual(plan["weight_duplicates"], 128 + 16 + 8 + 8 + 4)  # same page as a, b
        self.assertEqual(plan["weights"], pg(start % PAGE + 134) + 5 * PAGE)
        self.assertEqual(plan["weight_buffers"], 6)

    def layout(self, name, tensors, spans, copies, start_mod=0):
        """Plans a typed (Gemma) checkpoint of BF16 tensors [(name, elements)]
        and checks it against the expected spans and copies, as (begin, end)
        payload offsets: each span one mapping rounded to whole pages from the
        page that holds its first byte, each copy its own page-rounded buffer,
        duplicates the copied bytes inside a span's pages."""
        layout = [("language_model." + n, "BF16", [e]) for n, e in tensors]
        start = write_model(self.root / name, GEMMA, layout, start_mod=start_mod)
        plan, _ = self.check(str(self.root / name), "--memory-gib", "64", code=0)
        weights = sum(pg((start + b) % PAGE + e - b) for b, e in spans)
        weights += sum(pg(e - b) for b, e in copies)
        dup = 0
        for cb, ce in copies:
            for sb, se in spans:
                low = (start + sb) // PAGE * PAGE - start
                high = pg(start + se) - start
                dup += max(0, min(ce, high) - max(cb, low))
        self.assertEqual(plan["weights"], weights)
        self.assertEqual(plan["weight_copies"], sum(pg(e - b) for b, e in copies))
        self.assertEqual(plan["weight_duplicates"], dup)
        self.assertEqual(plan["weight_buffers"], len(spans) + len(copies))
        return plan, start

    def test_binder_spans_hold_only_mapped_tensors(self):
        # Aligned only: one span over everything, as before.
        self.layout("aligned", [("a", 32768), ("b", 8), ("c", 32768)], [(0, 131088)], [])
        # An unaligned tensor holding whole pages in the middle splits the
        # span: x's bytes are mapped only where its first and last pages are
        # shared with s and b.
        plan, start = self.layout("middle", [("a", 32768), ("s", 3), ("x", 32773), ("b", 32768)],
                                  [(0, 65542), (131088, 196624)], [(65542, 131088)])
        self.assertLess(plan["weight_duplicates"], 2 * PAGE)
        whole = pg(start % PAGE + 196624) + pg(65546)  # one span over x as well
        self.assertLessEqual(whole - plan["weights"], pg(65546))
        self.assertGreaterEqual(whole - plan["weights"], 2 * PAGE)
        # Copies at the start and the end of the group stay out of the span.
        self.layout("ends", [("x", 32773), ("a", 32768), ("s", 3), ("y", 32768)],
                    [(65546, 131088)], [(0, 65546), (131088, 196624)], start_mod=6)

    def test_binder_threshold(self):
        # Alternating mapped and copied tensors. A copy that holds a whole
        # page splits the span; one that does not is bridged, since a split
        # would add a buffer and map the same pages.
        large, small, spans, copies = [], [], [], []
        offset = 0
        for i in range(8):
            large += [(f"a{i}", 32768), (f"s{i}", 3), (f"x{i}", 32773)]
            spans.append((offset, offset + 65542))
            copies.append((offset + 65542, offset + 131088))
            offset += 131088
        self.layout("large", large, spans, copies)
        spans, copies, offset = [], [], 0
        for i in range(8):
            small += [(f"a{i}", 32768), (f"s{i}", 3), (f"x{i}", 5)]
            copies.append((offset + 65542, offset + 65552))
            offset += 65552
        self.layout("small", small, [(0, offset - 10)], copies)

    def test_kv_slope_and_capacity_search(self):
        text = QWEN35["text_config"] | {"max_position_embeddings": 262144}
        write_model(self.root / "q35", QWEN35 | {"text_config": text}, [("language_model.w", "BF16", [64])])
        model = str(self.root / "q35")
        plan, _ = self.check(model, "--capacity", "4096", "--memory-gib", "64", code=0)
        self.assertEqual(plan["per_position"], 2 * 8 * 8 * 256 * 2)
        self.assertEqual(plan["kv_bytes"], 16 * pg(8 * 4096 * 256 * 2))
        last = 0
        for gib in (4, 8, 12, 16, 24, 32):
            plan, _ = self.check(model, "--capacity", "1024", "--memory-gib", str(gib))
            tight, fits = plan["max_capacity_tight"], plan["max_capacity_fits"]
            self.assertGreaterEqual(tight, fits)
            self.assertGreaterEqual(tight, last, gib)
            self.assertEqual(tight % 1024, 0)
            last = tight
            if tight:  # the plan at the reported capacity fits; the next does not
                at, _ = self.check(model, "--capacity", str(tight), "--memory-gib", str(gib))
                self.assertNotEqual(at["fit"], "does not fit")
                if tight < 262144:
                    past, r = self.check(model, "--capacity", str(tight + 1024),
                                         "--memory-gib", str(gib))
                    self.assertEqual(past["fit"], "does not fit")
                    self.assertEqual(r.returncode, 1)
        self.assertEqual(last, 262144)  # the maximum its configuration names
        plan, _ = self.check(model, "--memory-gib", "4", code=1)
        self.assertEqual(plan["fit"], "does not fit")
        # "fits" keeps an eighth of the 2.67 GiB working set free; "tight" uses it.
        self.assertGreater(plan["max_capacity_fits"], 0)
        self.assertLess(plan["max_capacity_fits"], plan["max_capacity_tight"])
        ws = plan["hardware"]["working_set"]
        at, _ = self.check(model, "--capacity", str(plan["max_capacity_fits"]), "--memory-gib", "4")
        self.assertLessEqual(at["total"], ws - ws // 8)

    def test_options_the_family_rejects(self):
        write_model(self.root / "nem", NEMOTRON, TENSORS)
        model = str(self.root / "nem")
        for args in (["--dflash", str(self.root)], ["--mtp", "2"], ["--capacity", "1048577"],
                     ["--chunk", "4096"], ["--kv-cache", "fp8"], ["--capacity", "0"],
                     ["--chunk", "0"], ["--memory-gib", "inf"], ["--memory-gib", "16x"],
                     ["--memory-gib", "1e300"]):
            _, r = self.check(model, *args)
            self.assertEqual(r.returncode, 2, args)
        write_model(self.root / "gem", GEMMA, TENSORS)
        gem = str(self.root / "gem")
        _, r = self.check(gem, "--capacity", "40960", code=2)
        self.assertIn("the model's maximum of 32768 positions", r.stderr)
        self.assertIn("positions fit this Mac", r.stderr)
        most, _ = self.check(gem, "--capacity", "max", "--memory-gib", "64", code=0)
        self.assertEqual((most["capacity"], most["engine_max_capacity"], most["model_max_context"]),
                         (32768, 32768, 32768))
        # The family default stops at the model's positions instead.
        plan, _ = self.check(gem, "--memory-gib", "64", code=0)
        self.assertEqual(plan["capacity"], 32768)
        # Gemma has no NVFP4 KV; the server refuses it, and so does the plan.
        _, r = self.check(gem, "--kv-cache", "nvfp4", code=2)
        self.assertIn("bf16", r.stderr)
        # The chunk never exceeds the capacity (gemma4.c clamps it).
        small, _ = self.check(gem, "--capacity", "1000", "--memory-gib", "64", code=0)
        self.assertEqual(small["chunk"], 2048)  # requested; scratch uses 1,000 rows
        same, _ = self.check(gem, "--capacity", "1000", "--chunk", "1000", "--memory-gib", "64")
        self.assertEqual(small["scratch"], same["scratch"])
        r = subprocess.run([RUNNER, "check", "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("usage", r.stdout)

    def test_latent_attention_plans_one_small_cache(self):
        """A GLM of two layers: 576 BF16 values per layer and position, whatever its heads."""
        h, tensors = 512, []

        def packed(name, *shape):
            *rows, k = shape
            tensors.append((name + ".weight", "U32", [*rows, k // 8]))
            tensors.extend((f"{name}.{table}", "BF16", [*rows, k // 64]) for table in ("scales", "biases"))

        packed("model.embed_tokens", 128, h)
        packed("lm_head", 128, h)
        tensors.append(("model.norm.weight", "BF16", [h]))
        for i in range(2):
            at = f"model.layers.{i}."
            tensors += [(at + name + ".weight", "BF16", [n]) for name, n in (
                ("input_layernorm", h), ("post_attention_layernorm", h), ("self_attn.q_a_layernorm", 64),
                ("self_attn.kv_a_layernorm", 512))]
            packed(at + "self_attn.q_a_proj", 64, h)
            packed(at + "self_attn.q_b_proj", 4 * 256, 64)
            packed(at + "self_attn.kv_a_proj_with_mqa", 576, h)
            packed(at + "self_attn.embed_q", 4, 512, 192)
            packed(at + "self_attn.unembed_out", 4, 256, 512)
            packed(at + "self_attn.o_proj", h, 4 * 256)
            mlp = [("mlp.", ())]
            if i:
                tensors += [(at + "mlp.gate.weight", "BF16", [16, h]),
                            (at + "mlp.gate.e_score_correction_bias", "F32", [16])]
                mlp = [("mlp.shared_experts.", ()), ("mlp.switch_mlp.", (16,))]
            for part, count in mlp:
                packed(at + part + "gate_proj", *count, 192, h)
                packed(at + part + "up_proj", *count, 192, h)
                packed(at + part + "down_proj", *count, h, 192)
        root = self.root / "glm"
        write_model(root, {
            "model_type": "glm4_moe_lite", "architectures": ["Glm4MoeLiteForCausalLM"], "hidden_size": h,
            "intermediate_size": 192, "moe_intermediate_size": 192, "vocab_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 4, "q_lora_rank": 64, "kv_lora_rank": 512,
            "n_routed_experts": 16, "num_experts_per_tok": 4, "n_shared_experts": 1, "first_k_dense_replace": 1,
            "routed_scaling_factor": 1.8, "max_position_embeddings": 65536, "rms_norm_eps": 1e-5,
            "rope_theta": 1e6}, tensors)
        plan, _ = self.check(str(root), "--memory-gib", "64", "--capacity", "4096", code=0)
        self.assertEqual((plan["family"], plan["per_position"]), ("glm", 2 * 576 * 2))
        self.assertEqual(plan["kv_bytes"], 2 * 4096 * 576 * 2)
        more, _ = self.check(str(root), "--memory-gib", "64", "--capacity", "4096", "--chunk", "1024", code=0)
        self.assertLess(more["scratch"], plan["scratch"])

    def test_each_model_runs_to_its_own_maximum(self):
        write_model(self.root / "glimmer", GLIMMER, TENSORS)
        glimmer = str(self.root / "glimmer")
        plan, _ = self.check(glimmer, "--memory-gib", "512", "--gpu-family", "10", code=0)
        self.assertEqual((plan["engine_max_capacity"], plan["model_max_context"]), (1048576, 1048576))
        self.assertEqual(plan["max_capacity_fits"], 1048576)
        _, r = self.check(glimmer, "--capacity", "1048577", "--memory-gib", "512", code=2)
        self.assertIn("the model's maximum of 1048576 positions", r.stderr)
        write_model(self.root / "nem", NEMOTRON | {"max_position_embeddings": 200000}, TENSORS)
        plan, _ = self.check(str(self.root / "nem"), "--capacity", "max", "--memory-gib", "512",
                             code=0)
        self.assertEqual((plan["engine_max_capacity"], plan["capacity"]), (200000, 199680))
        # Inkling-2 calls its maximum model_max_length.
        own = INKLING["text_config"] | {"model_max_length": 200000}
        write_model(self.root / "ink", INKLING | {"text_config": own}, TENSORS)
        plan, _ = self.check(str(self.root / "ink"), "--memory-gib", "512", code=0)
        self.assertEqual((plan["engine_max_capacity"], plan["model_max_context"]), (200000, 200000))

    def test_unsupported_models_name_a_relative(self):
        cases = (("qwen5_moe", "qwen4", "a newer version of"),
                 ("gemma5", "gemma4", "a newer version of"),
                 ("gemma3", "gemma4", "an older relative of"),
                 ("qwen3", "qwen3_5", "an older relative of"),
                 ("glm4_moe_lite", "glm", "a variant of"),  # without GLM's class
                 ("llama", "llama", "a variant of"),  # without Llama's class
                 ("qwen3_asr", None, None), ("phi3", None, None))
        for model_type, nearest, relation in cases:
            config = {"model_type": model_type}
            write_model(self.root / model_type, config, [("language_model.w", "BF16", [64])])
            plan, r = self.check(str(self.root / model_type), "--memory-gib", "16", code=3)
            self.assertFalse(plan["supported"])
            self.assertEqual(plan["nearest_family"], nearest, model_type)
            self.assertEqual(plan.get("relation"), relation, model_type)
            self.assertEqual(plan["weights_bytes"], 128)
        # GLM-5.4 by name, with what it needs. Only its config and index are here.
        glm = self.root / "glm54"
        glm.mkdir()
        (glm / "config.json").write_text(json.dumps({"model_type": "glm_loop", "text_config": {
            "model_type": "glm_loop_text", "num_hidden_layers": 78, "kv_lora_rank": 512, "qk_rope_head_dim": 64}}))
        (glm / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": 780 * 10**9}, "weight_map": {"a": "model-00001.safetensors"}}))
        plan, _ = self.check(str(glm), "--memory-gib", "48", "--capacity", "1000", code=3)
        self.assertEqual((plan["name"], plan["nearest_family"], plan["relation"]), ("GLM-5.4", "glm", "related to"))
        self.assertEqual((plan["weights_bytes"], plan["kv_bytes"]), (780 * 10**9, 78 * 576 * 2 * 1000))
        text = subprocess.run([RUNNER, "check", str(glm), "--memory-gib", "48"], capture_output=True, text=True).stdout
        self.assertIn("This is GLM-5.4. It runs its middle layers twice", text)
        self.assertIn("726.4 GiB, which exceeds", text)
        self.assertIn("5.5 GiB more for 65536 positions", text)
        # Without a readable index, the size comes from the files.
        write_model(self.root / "odd", {"model_type": "odd"}, [("weird.w", "BF16", [64])],
                    index=False)
        plan, _ = self.check(str(self.root / "odd"), code=3)
        self.assertGreater(plan["weights_bytes"], 128)
        text = subprocess.run([RUNNER, "check", str(self.root / "qwen5_moe"), "--memory-gib", "16"],
                              capture_output=True, text=True)
        self.assertEqual(text.returncode, 3)
        self.assertIn("a newer version of Qwen4", text.stdout)

    def test_json_escapes_paths(self):
        root = self.root / 'odd "name" \\ dir'
        write_model(root, NEMOTRON, TENSORS)
        plan, _ = self.check(str(root), "--memory-gib", "64", code=0)
        self.assertEqual(plan["model"], str(root))

    def test_single_file_qwen35(self):
        text = ("language_model.w", "BF16", [64])
        write_model(self.root / "q35", QWEN35, [text], index=False)
        plan, _ = self.check(str(self.root / "q35"), "--memory-gib", "64", code=0)
        self.assertEqual(plan["family"], "qwen3_5")
        # The engine does not load a draft head.
        draft = ("language_model.mtp.fc.weight", "BF16", [4096, 4096])
        write_model(self.root / "q35-mtp", QWEN35, [text, draft], index=False)
        same, _ = self.check(str(self.root / "q35-mtp"), "--memory-gib", "64", code=0)
        self.assertEqual(same["weights"], plan["weights"])

    def test_qwen35_moe(self):
        # Qwen3.5-35B-A3B has eight query heads per KV head and no dense MLP.
        text = qwen35(2048, 512, False)["text_config"]
        del text["intermediate_size"]
        text.update(model_type="qwen3_5_moe_text", num_hidden_layers=40,
                    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
                    num_key_value_heads=2, num_experts=256, num_experts_per_tok=8,
                    moe_intermediate_size=512, shared_expert_intermediate_size=512)
        config = dict(model_type="qwen3_5_moe", architectures=["Qwen3_5MoeForConditionalGeneration"],
                      text_config=text, quantization={"bits": 4, "group_size": 64})
        model = self.root / "q35_moe"
        write_model(model, config, TENSORS)
        args = ("--capacity", "65536", "--chunk", "2048", "--memory-gib", "64")
        plan, _ = self.check(str(model), *args, code=0)
        self.assertEqual(plan["family"], "qwen3_5")
        self.assertEqual(plan["kv_bytes"], 2 * 10 * 2 * 65536 * 256 * 2)
        # One shared scratch bank, padded to 16 rows per active expert.
        wide = self.root / "q35_wide"
        write_model(wide, dict(config, text_config=dict(text, moe_intermediate_size=1024)), TENSORS)
        larger, _ = self.check(str(wide), *args, code=0)
        slots = 2048 * 8
        packed = (256 + (slots - 256) // 16) * 16
        self.assertEqual(larger["scratch"] - plan["scratch"], packed * (1024 - 512) * 2)
        _, refused = self.check(str(model), *args, "--dflash", str(wide), code=2)
        self.assertIn("Qwen3.5 MoE takes no DFlash2 draft", refused.stderr)

    def test_qwen35_dflash2(self):
        write_model(self.root / "q35d", QWEN35, [("language_model.w", "BF16", [64])], index=False)
        model = str(self.root / "q35d")

        def check(config={}, drop=None, options=(), layers=16, code=0):
            draft = self.root / "draft35"
            tensors = [t for t in qwen35_draft_tensors(2048, 4096, 4096) if t[0] != drop]
            write_model(draft, {**QWEN35_DRAFT, **config}, tensors, index=False)
            return self.check(model, "--dflash", str(draft), "--memory-gib", "64", *options,
                              code=code)

        size = ("--capacity", "8192", "--chunk", "2048")
        plain, _ = self.check(model, "--memory-gib", "64", "--plain", *size, code=0)
        plan, _ = check(options=size)
        self.assertEqual(plan["drafts"], "dflash2")
        # The projections are packed to 4 bits: 4.5 bits a weight with scales.
        packed = 5 * (2 * 2048 * 2048 + 2 * 1024 * 2048 + 3 * 4096 * 2048)
        self.assertGreater(plan["draft_weights"], packed * 9 // 16)
        self.assertLess(plan["draft_weights"], packed * 2)
        # Its K and V keep a window, so the context's own cache is all that grows.
        self.assertEqual(plan["kv_bytes"], plain["kv_bytes"])
        rings = 10 * pg((2048 + 8) * 8 * 128 * 2)
        self.assertGreater(plan["state"], plain["state"] + rings)
        larger, _ = check(options=("--capacity", "16384", "--chunk", "2048"))
        self.assertEqual(larger["state"], plan["state"])
        for config, drop, options, message in (
                ({}, "norm.weight", (), "missing tensor norm.weight"),
                ({"hidden_size": 1024}, None, (), "hidden_size"),
                ({"is_causal": True}, None, (), "not a DFlash2 model for Qwen3.5"),
                ({"dflash_config": {**QWEN35_DRAFT["dflash_config"],
                                    "target_layer_ids": [1, 4, 7, 10, 16]}}, None, (),
                 "target_layer_ids"),
                ({}, None, ("--kv-cache", "nvfp4"), "--kv-cache bf16")):
            _, r = check(config, drop, options, code=2)
            self.assertIn(message, r.stderr)

    def test_layer_lists_follow_the_engine(self):
        # Nemotron-H: the engine reads hybrid_override_pattern, layers_block_type
        # or layer_types, as letters or names (src/nemotron_h_config.c).
        base = {k: v for k, v in NEMOTRON.items() if k != "layers_block_type"}
        plans = set()
        for key, value in (("layers_block_type", ["mamba", "attention", "moe"]),
                           ("hybrid_override_pattern", "M*E"),
                           ("layer_types", ["M", "*", "E"])):
            write_model(self.root / key, {**base, key: value}, TENSORS)
            plan, _ = self.check(str(self.root / key), "--memory-gib", "64", code=0)
            plans.add((plan["kv_bytes"], plan["state"]))
        self.assertEqual(len(plans), 1, plans)
        write_model(self.root / "dense", {**base, "hybrid_override_pattern": "M-*"}, TENSORS)
        _, r = self.check(str(self.root / "dense"), "--memory-gib", "64", code=2)
        self.assertIn("block list", r.stderr)
        # Qwen3.5 without layer_types: kinds from full_attention_interval.
        text = {k: v for k, v in QWEN35["text_config"].items() if k != "layer_types"}
        listed = QWEN35["text_config"]
        plans = []
        for name, config in (("q35_interval", text), ("q35_listed", listed)):
            write_model(self.root / name, {**QWEN35, "text_config": config}, TENSORS)
            plan, _ = self.check(str(self.root / name), "--memory-gib", "64", code=0)
            plans.append((plan["kv_bytes"], plan["state"]))
        self.assertEqual(plans[0], plans[1])
        # head_dim falls back to hidden_size / num_attention_heads.
        derived = {k: v for k, v in listed.items() if k != "head_dim"}
        derived.update(hidden_size=2048, num_attention_heads=8)
        write_model(self.root / "q35_hd", {**QWEN35, "text_config": derived}, TENSORS)
        plan, _ = self.check(str(self.root / "q35_hd"), "--memory-gib", "64", code=0)
        self.assertEqual(plan["kv_bytes"], plans[1][0])
        # Opt-in NVFP4 KV: 160-byte rows for head_dim 256 (5/16 of BF16), the
        # same graph scratch, and no copy-draft state (NVFP4 decodes plainly);
        # BF16 stays the default.
        q4, _ = self.check(str(self.root / "q35_hd"), "--kv-cache", "nvfp4", "--memory-gib", "64",
                           code=0)
        self.assertEqual((plan["drafts"], q4["drafts"]), ("copy", "none"))
        self.assertEqual((q4["kv"], plan["kv"]), ("nvfp4", "bf16"))
        self.assertEqual(q4["kv_bytes"] * 16, plan["kv_bytes"] * 5)
        self.assertEqual(q4["scratch"], plan["scratch"])
        self.assertLess(q4["state"], plan["state"])
        narrow = dict(derived, hidden_size=1024)  # head_dim 128
        write_model(self.root / "q35_d128", {**QWEN35, "text_config": narrow}, TENSORS)
        _, r = self.check(str(self.root / "q35_d128"), "--kv-cache", "nvfp4", "--memory-gib", "64",
                          code=2)
        self.assertIn("head_dim 256", r.stderr)
        # A loop sidecar repeats layers 4-11 (four full, four linear) at depth 2,
        # adds its files and caps positions at the initial state's rows.
        looped = self.root / "q35_loop"
        write_model(looped, {**QWEN35, "text_config": {**derived, "num_hidden_layers": 16}}, TENSORS)
        (looped / "loop").mkdir()
        (looped / "loop" / "config.json").write_text(json.dumps({"layout": [4, 8, 4], "depth": 2}))
        for name, shape in (("weights", [64, 64]), ("initial_state", [1000, 64])):
            raw = json.dumps({"initial_state" if name == "initial_state" else "projection.weight":
                              {"dtype": "BF16", "shape": shape,
                               "data_offsets": [0, 2 * shape[0] * shape[1]]}}).encode()
            (looped / "loop" / f"{name}.safetensors").write_bytes(
                struct.pack("<Q", len(raw)) + raw + bytes(2 * shape[0] * shape[1]))
        base, _ = self.check(str(self.root / "q35_hd"), "--capacity", "1000", "--memory-gib", "64",
                             code=0)
        loop, _ = self.check(str(looped), "--memory-gib", "64", code=0)
        self.assertEqual(loop["capacity"], 1000)
        self.assertEqual(loop["max_capacity_fits"], 1000)
        self.assertEqual(loop["kv_bytes"] * 8, base["kv_bytes"] * 12)
        self.assertGreater(loop["state"], base["state"])
        self.assertGreater(loop["weights"], base["weights"])
        self.assertGreater(loop["scratch"], base["scratch"])
        _, r = self.check(str(looped), "--capacity", "2000", "--memory-gib", "64", code=2)
        (looped / "loop" / "initial_state.safetensors").unlink()
        _, r = self.check(str(looped), "--memory-gib", "64", code=2)
        self.assertIn("missing", r.stderr)
        # --mtp 0 turns drafting off; it is not a usage error.
        write_model(self.root / "nem", NEMOTRON, TENSORS)
        self.check(str(self.root / "nem"), "--mtp", "0", "--memory-gib", "64", code=0)

    def test_sabi_loopres(self):
        root = self.root / "sabi"
        text = dict(QWEN35["text_config"], hidden_size=5120, num_key_value_heads=4,
                    num_hidden_layers=64, full_attention_interval=4,
                    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 16)
        write_model(root, {**QWEN35, "text_config": text}, TENSORS)
        args = (str(root), "--capacity", "65536", "--chunk", "512", "--memory-gib", "48")
        plain, _ = self.check(*args, code=0)
        side = root / "loopres_adapter"
        side.mkdir()
        cfg = dict(mixer_type="loopres", loop_start=16, loop_end=48, num_loops=2,
                   max_loops=3, state_policy="A_FULL", kv_policy="a_full",
                   loopres_granularity="superblock", loopres_window=2, loopres_num_heads=8,
                   loopres_query_rank=128, loopres_exit_attn=True, loopres_include_prelude=True,
                   lora_rank=0, gate_lora_rank=0, coda_lora_rank=0, per_pass_lora=False)
        config = side / "adapter_config.json"
        config.write_text(json.dumps(cfg))
        (side / "adapter.safetensors").write_bytes(bytes(128))
        loop, _ = self.check(*args, code=0)
        self.assertEqual(loop["kv_bytes"], 6 * 1024**3)
        self.assertEqual(loop["weights"], plain["weights"] + PAGE)
        self.assertGreater(loop["state"], plain["state"])
        self.assertGreaterEqual(loop["scratch"] - plain["scratch"], 17 * 5120 * 512 * 2)
        for invalid in (dict(num_loops=1), dict(loopres_exit_attn=False),
                        dict(loopres_num_heads=4), dict(kv_policy="shared")):
            config.write_text(json.dumps({**cfg, **invalid}))
            _, r = self.check(*args, code=2)
            self.assertIn("LoopRes", r.stderr)

    def test_engine_checks_run_first(self):
        # A Nemotron-H config the adapter refuses (no 4-bit weights) is not
        # reported as runnable, however much memory there is.
        plain = {k: v for k, v in NEMOTRON.items() if k != "quantization"}
        write_model(self.root / "nem", plain, TENSORS)
        env = {k: v for k, v in os.environ.items() if k != "QUENCH_PLAN_SKIP_ADAPTER_CHECK"}
        r = subprocess.run([RUNNER, "check", str(self.root / "nem"), "--memory-gib", "512"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("would refuse", r.stderr)
        # The plan reads the config with the same loader, so skipping the
        # check does not plan it either.
        _, r = self.check(str(self.root / "nem"), "--memory-gib", "512", code=2)
        self.assertIn("not an MLX quantized checkpoint", r.stderr)

    def scratch(self, model, *args):
        plan, _ = self.check(str(model), "--memory-gib", "512", "--gpu-family", "10", *args,
                             code=0)
        return plan["scratch"]

    def test_gemma_moe_scratch(self):
        # Same backbone, with and without the 26B expert bank. No packed
        # input matrix or separate up matrix, including just past 8 rows.
        dense = dict(GEMMA, hidden_size=2816)
        moe = dict(dense, enable_moe_block=True, num_experts=128,
                   top_k_experts=8, moe_intermediate_size=704)
        write_model(self.root / "dense", dense, TENSORS)
        write_model(self.root / "moe", moe, TENSORS)
        for rows in (8, 9, 2048):
            args = ("--chunk", str(rows))
            extra = self.scratch(self.root / "moe", *args) - self.scratch(self.root / "dense", *args)
            padded = (rows + 15) // 16 * 16
            slots = rows * 8
            buffers = [padded * 2816 * 2] * 3 + [padded * 128 * 2, slots * 4, slots * 4,
                                                 8 * 8 * 704 * 2]
            if rows > 8:
                active = min(slots, 128)
                cap = (active + (slots - active) // 16) * 16
                bound = active + (slots - active) // 64
                buffers += [slots * 4, cap // 16 * 4, (bound + 1) * 4,
                            cap * 4, cap * 704 * 2, cap * 2816 * 2]
            self.assertEqual(extra, sum((size + 16383) // 16384 * 16384 for size in buffers))

    def gemma4(self, name, quantization, bits, extra=(), code=0, memory="512"):
        """quench check, with the adapter's own checks, on a full-size file."""
        config, tensors = gemma4_release(name, quantization, bits)
        write_model(self.root / name, config, [*tensors, *extra])
        env = {k: v for k, v in os.environ.items() if k != "QUENCH_PLAN_SKIP_ADAPTER_CHECK"}
        r = subprocess.run([RUNNER, "check", str(self.root / name), "--memory-gib", memory,
                            "--gpu-family", "10", "--json"], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, code, r.stderr + r.stdout)
        return json.loads(r.stdout) if not code else r.stderr, size_of(tensors)

    def test_gemma4_formats(self):
        # What a format adds to a plan is what it adds to the file: Metal holds
        # each text tensor once, in whole pages.
        def holds(plan, size):
            size -= plan["host_bytes"]  # the small models' table stays out of Metal
            self.assertGreaterEqual(plan["weights"], size)
            self.assertLess(plan["weights"], size + (2 * plan["weight_buffers"] + 2) * PAGE
                            + plan["weight_duplicates"])

        fours = {}
        for name in GEMMA4:
            for bits in (4, 5, 6, 8):
                plan, size = self.gemma4(name, {"group_size": 64, "bits": bits, "mode": "affine"},
                                         lambda module: bits)
                holds(plan, size)
                # Only the weights depend on the format.
                # The small models also hold a chunk's packed table rows.
                other = plan["total"] - plan["weights"]
                if name in GEMMA4_SMALL:
                    self.assertEqual(plan["host_bytes"],
                                     262144 * GEMMA4[name][3] * 256 // 64 * (8 * bits + 4))
                    continue
                self.assertEqual(plan["host_bytes"], 0)
                self.assertEqual(fours.setdefault(name, other), other)
        # As oQ writes its 26B file: experts at the default 4 bits, the rest
        # wider, routers left in BF16 without an entry, and an MTP head that
        # the engine does not load.
        def oq(module):
            if module.endswith("router.proj"):
                return 0
            return 5 if "embed" in module else 4 if "experts" in module else 8

        _, tensors = gemma4_release("26B", {}, oq)
        entries = {name[:-7]: {"group_size": 64, "bits": oq(name[:-7]), "mode": "affine"}
                   for name, kind, _ in tensors if kind == "U32" and oq(name[:-7]) != 4}
        quantization = {"group_size": 64, "bits": 4, "mode": "affine", **entries}
        head = [("language_model.mtp.layers.0.mlp.up_proj.weight", "BF16", [8192, 2816]),
                ("language_model.mtp.norm.weight", "BF16", [2816])]
        plan, size = self.gemma4("26B", quantization, oq, head)
        holds(plan, size)
        alone, _ = self.gemma4("26B", quantization, oq)
        self.assertEqual(plan["total"], alone["total"])
        self.assertEqual(plan["total"] - plan["weights"], fours["26B"])

    def test_gemma4_small_memory(self):
        # Only the layers that compute keys and values have caches: 12 sliding
        # and 3 full ones in E2B, 20 and 4 in E4B.
        pages = lambda size: (size + PAGE - 1) // PAGE * PAGE
        for name, sliding, full, kv in (("E2B", 12, 3, 1), ("E4B", 20, 4, 2)):
            config, tensors = gemma4_release(name, {"group_size": 64, "bits": 4}, lambda module: 4)
            write_model(self.root / name, config, tensors)
            plan, _ = self.check(str(self.root / name), "--memory-gib", "512", "--gpu-family", "10",
                                 "--capacity", "8192", "--chunk", "2048", code=0)
            self.assertEqual(plan["kv_bytes"], 2 * full * pages(8192 * 512 * kv * 2))
            # Without an encoder in the file the text report offers no media.
            self.assertEqual(plan["media"], 0)
            text = subprocess.run([RUNNER, "check", str(self.root / name), "--memory-gib", "512",
                                   "--gpu-family", "10"], capture_output=True, text=True).stdout
            can = next(line for line in text.splitlines() if line.startswith("  Can: "))
            self.assertIn("tools", can)
            for kind in ("images", "audio", "video"):
                self.assertNotIn(kind, can)
            self.assertEqual(plan["state"] - (1 << 20),
                             2 * sliding * pages((512 + 2047) * 256 * kv * 2))

    def test_gemma4_pictures(self):
        # An encoder adds what it holds while it reads a picture, wherever it
        # is stored: in the checkpoint or in the file beside a GGUF model.
        config, tensors = gemma4_release("E2B", {"group_size": 64, "bits": 4}, lambda module: 4)
        args = "--memory-gib", "512", "--gpu-family", "10"
        write_model(self.root / "text", config, tensors)
        plain, _ = self.check(str(self.root / "text"), *args, code=0)
        projector = self.root / "text" / "companions" / "mmproj-BF16.gguf"
        projector.parent.mkdir()
        write_sparse(projector, settings(*SMALL), encoder(*SMALL))
        beside, _ = self.check(str(self.root / "text"), *args, code=0)
        self.assertEqual(plain["media"], 0)
        # The gate and up projections of 2,520 patches alone take 59 MiB in FP32.
        self.assertGreater(beside["media"], 1 << 26)
        self.assertLess(beside["media"], 1 << 28)
        self.assertEqual(beside["total"], plain["total"] + beside["media"])

        vision = {"hidden_size": 768, "num_attention_heads": 12, "intermediate_size": 3072}
        write_model(self.root / "own", config | {"vision_config": vision},
                    [*tensors, ("embed_vision.embedding_projection.weight", "BF16", [1536, 768])])
        own, _ = self.check(str(self.root / "own"), *args, code=0)
        self.assertEqual(own["media"], beside["media"])

        def report():
            return subprocess.run([RUNNER, "check", str(self.root / "text"), *args],
                                  capture_output=True, text=True).stdout

        self.assertIn("images", report())
        self.assertIn("Pictures: ", report())
        # A projector of another model is named, and leaves the model reading text.
        write_sparse(projector, settings(*SMALL[:4], 2560), encoder(*SMALL[:4], 2560))
        self.assertNotIn("images", report())
        self.assertIn("No pictures: ", report())
        self.assertEqual(self.check(str(self.root / "text"), *args, code=0)[0]["total"],
                         plain["total"])

    def test_gemma4_decode_scratch(self):
        # Decode steps keep 64 runs of attention records for each row and full
        # head, and every row's logits. Without copied drafts one row's records
        # fit in the 256 runs the row kernels take.
        pages = lambda size: (size + PAGE - 1) // PAGE * PAGE
        logits = pages(8 * 262144 * 2) - pages(262144 * 2)
        for name, heads in (("12B", 16), ("31B", 32), ("26B", 16)):
            config, tensors = gemma4_release(name, {"group_size": 64, "bits": 4}, lambda module: 4)
            write_model(self.root / name, config, tensors)
            extra = self.scratch(self.root / name) - self.scratch(self.root / name, "--plain")
            records = pages(8 * 64 * heads * 514 * 4) - pages(256 * heads * 514 * 4)
            self.assertEqual(extra, logits + records, name)

    def test_gemma4_draft_memory(self):
        # The loader packs the matrices of Google's BF16 file to 8 bits.
        for name in GEMMA4:
            config, tensors = gemma4_release(name, {"group_size": 64, "bits": 4}, lambda module: 4)
            write_model(self.root / name, config, tensors)
            config, tensors = gemma4_draft(name)
            draft = self.root / f"{name}-draft"
            write_model(draft, config, tensors)
            memory = ("--memory-gib", "512", "--gpu-family", "10")
            alone, _ = self.check(str(self.root / name), *memory, code=0)
            plan, _ = self.check(str(self.root / name), "--dflash", str(draft), *memory, code=0)
            self.assertEqual((alone["drafts"], plan["drafts"]), ("copy", "mtp"))
            packed = sum(math.prod(s) + 4 * math.prod(s) // 64 for _, _, s in tensors if len(s) == 2)
            self.assertGreaterEqual(plan["draft_weights"], packed)
            self.assertLess(plan["draft_weights"], packed + 100 * PAGE)
            for field in ("weights", "kv_bytes", "state"):
                self.assertEqual(plan[field], alone[field])
            # Its logits, and a few rows.
            self.assertGreater(plan["scratch"] - alone["scratch"], 262144 * 2)
            self.assertLess(plan["scratch"] - alone["scratch"], 262144 * 2 + 40 * PAGE)
        r = self.check(str(self.root / "E2B"), "--dflash", str(self.root / "E4B-draft"), code=2)
        self.assertIn("belongs to another Gemma 4", str(r))

    def test_gemma4_refusals(self):
        # 2-bit experts, another quantization mode, and a file whose tensors
        # are not in the format its config names.
        up = "language_model.model.layers.0.experts.switch_glu.up_proj"
        two = {"group_size": 64, "bits": 4, up: {"group_size": 64, "bits": 2}}
        four = {"group_size": 64, "bits": 4, "mode": "affine"}
        for name, quantization, expected in (
                ("26B", two, f"{up} has 2-bit codes in groups of 64"),
                ("12B", {"group_size": 32, "bits": 8, "mode": "mxfp8"}, "'mxfp8'"),
                ("12B", dict(four, bits=6), "language_model.model.embed_tokens.weight is U32 "
                 "[262144, 480]; expected U32 [262144, 720]"),
                ("31B", {**four, "language_model.model.layers.7.mlp.down_proj": False},
                 "language_model.model.layers.7.mlp.down_proj is not quantized")):
            error, _ = self.gemma4(name, quantization, lambda module: 4, code=3)
            self.assertIn("would refuse", error)
            self.assertIn(expected, error)

    def test_scratch_is_what_the_engine_reports(self):
        # scratch_bytes from quench-generate for an 8-ID and a 2,500-ID prompt
        # (chunks of 2,048 and 452 rows) and 64 output IDs on the checkpoints
        # these configs come from (docs/memory-planning.md). quench-generate
        # shortens its chunk to the prompt, so the 8-ID plans pass --chunk 8.
        # The plan runs the adapters' graph builders, so it gives the same
        # bytes. An engine builds its whole chunk's graph when it opens and
        # every later graph runs in those buffers (src/scratch_pool.h), so the
        # 2,500-ID request holds one chunk's scratch. Before that the engines
        # reported 1,676,672 and 666,924,224 (Lightning), 1,313,920 and
        # 374,229,632 (Qwen3.5 4B), 1,645,696 and 466,426,496 (Dust 9B) and
        # 2,455,040 and 709,890,048 (Inkling-2 Mini --mtp 0). A Qwen3.5 decode
        # step's attention records (1,056,768 here) are larger than any buffer
        # of an 8-row chunk and fit in a long chunk's.
        measured = (("lightning", LIGHTNING, ("--plain",), 1436288, 495117056),
                    ("qwen35-4b", qwen35(2560, 9216, True), ("--plain",), 2264064, 306456576),
                    ("dust-9b", qwen35(4096, 12288, False), ("--plain",), 2565120, 381960192),
                    # quench-generate --mtp 0
                    ("inkling-mini", INKLING, ("--plain",), 2229696, 569414720))
        for name, config, extra, short, long in measured:
            write_model(self.root / name, config, TENSORS)
            request = ("--tokens", "64", *extra)
            self.assertEqual(self.scratch(self.root / name, "--chunk", "8", "--prompt", "8",
                                          *request), short, name)
            self.assertEqual(self.scratch(self.root / name, "--chunk", "2048", "--prompt", "2500",
                                          *request), long, name)
            # Opened with a 2,048-row chunk, an engine holds that chunk's
            # scratch whatever it runs, and no plan of it holds more.
            self.assertEqual(self.scratch(self.root / name, "--chunk", "2048", "--prompt", "8",
                                          *request), long, name)
            self.assertEqual(self.scratch(self.root / name, "--chunk", "2048", *extra), long, name)
        # Neither the capacity holding a request, the KV format nor the
        # attention splits decode steps take (part buffers) add to the chunk's.
        model = self.root / "lightning"
        request = ("--chunk", "2048", "--prompt", "2500", "--tokens", "64")
        self.assertEqual(self.scratch(model, "--capacity", "2563", *request), 495117056)
        self.assertEqual(self.scratch(model, "--kv-cache", "nvfp4", *request), 495117056)
        self.assertEqual(self.scratch(model, "--chunk", "2048", "--prompt", "2048"), 495117056)
        self.assertEqual(self.scratch(model, "--chunk", "2048", "--kv-cache", "nvfp4"), 495117056)
        self.assertEqual(self.scratch(self.root / "qwen35-4b", "--chunk", "2048"),
                         self.scratch(self.root / "qwen35-4b", "--chunk", "2048", "--prompt",
                                      "2048", "--tokens", "2"))
        # Copied drafts reserve a whole verify block: eight rows of attention
        # records, which a long chunk's buffers hold.
        qwen = self.root / "qwen35-4b"
        self.assertEqual(self.scratch(qwen, "--chunk", "8", "--prompt", "8", "--tokens", "64"),
                         2264064 + 7 * 1056768)
        self.assertEqual(self.scratch(qwen, "--chunk", "2048", "--prompt", "8", "--tokens", "64"),
                         306456576)
        # Lightning's block is planned at the end of the context: eight rows,
        # 32 heads and 64 parts of 130 F32 values.
        self.assertEqual(self.scratch(model, "--chunk", "8", "--prompt", "8", "--tokens", "64"),
                         1436288 + 8 * 32 * 64 * 130 * 4)
        self.assertEqual(self.scratch(model, "--chunk", "2048", "--prompt", "8", "--tokens", "64"),
                         495117056)
        # A smaller chunk holds less.
        self.assertLess(self.scratch(model, "--chunk", "1024"), 495117056)
        # Inkling-2 prewarms every verify width, and its server verifies copied
        # drafts in steps of up to eight rows; they run in the chunk's buffers.
        inkling = self.root / "inkling-mini"
        self.assertEqual(self.scratch(inkling, "--chunk", "2048", "--prompt", "2500", "--tokens",
                                      "64"), 569414720)
        checkpoint = os.environ.get("QUENCH_TEST_INKLING2", str(
            Path.home() / "models/lmstudio-community/Inkling-2-Mini-MLX-4bit"))
        if Path(checkpoint, "mtp.safetensors").exists():
            # With the DSpark sidecar (before: 7,749,248 measured, and
            # 727,840,768 planned for 723,647,488 measured).
            self.assertEqual(self.scratch(checkpoint, "--chunk", "8", "--prompt", "8", "--tokens",
                                          "64"), 2229696)
            self.assertEqual(self.scratch(checkpoint, "--chunk", "2048", "--prompt", "2500",
                                          "--tokens", "64"), 569414720)

    def test_glimmer_prefill(self):
        # 8-bit prompts hold one batch's codes and steps of the widest input
        # beside the BF16 graph's scratch (docs/int8-prefill.md). The engine
        # reports 208,166,912 bytes for that one (docs/muse-glimmer.md).
        model = self.root / "glimmer"
        write_model(model, GLIMMER, TENSORS)
        self.assertEqual(self.scratch(model, "--plain"), 208166912)
        plain = self.scratch(model)
        self.assertEqual(plain, 224327680)
        self.assertEqual(self.scratch(model, "--prefill", "bf16"), plain)
        extra = self.scratch(model, "--prefill", "int8") - plain
        self.assertGreater(extra, 0)
        self.assertLessEqual(extra, 2048 * 19968 + 2048 * 19968 // 256 * 16)
        self.assertEqual(self.scratch(model, "--prefill", "auto") - plain, extra)
        # Fewer rows than a tile keep BF16, and so does a Mac before the M5.
        self.assertEqual(self.scratch(model, "--chunk", "63", "--prefill", "int8"),
                         self.scratch(model, "--chunk", "63"))
        self.assertEqual(self.scratch(model, "--prefill", "int8", "--gpu-family", "9"), plain)
        # MLX g64 families accept --prefill int8 and add block-64 scratch.
        write_model(self.root / "q35", QWEN35, TENSORS)
        q35_plain = self.scratch(self.root / "q35")
        self.assertGreater(self.scratch(self.root / "q35", "--prefill", "int8"), q35_plain)
        # A family without the kernels refuses the option instead of ignoring it.
        write_model(self.root / "ink_no_i8", INKLING, TENSORS)
        _, r = self.check(str(self.root / "ink_no_i8"), "--prefill", "int8")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no 8-bit prompt processing", r.stderr + r.stdout)

    def test_one_request(self):
        write_model(self.root / "nem", NEMOTRON, TENSORS)
        model = str(self.root / "nem")
        plan, _ = self.check(model, "--memory-gib", "64", code=0)
        self.assertEqual((plan["prompt"], plan["tokens"]), (0, 0))
        plan, _ = self.check(model, "--memory-gib", "64", "--prompt", "100", code=0)
        self.assertEqual((plan["prompt"], plan["tokens"]), (100, 1))
        one, _ = self.check(model, "--memory-gib", "64", "--prompt", "100", "--tokens", "9",
                            "--capacity", "108", code=0)
        self.assertEqual((one["prompt"], one["tokens"], one["capacity"]), (100, 9, 108))
        # The whole chunk's graph holds at most the capacity's rows, and the
        # decode steps run in its buffers.
        short, _ = self.check(model, "--memory-gib", "64", "--prompt", "100", "--capacity", "108",
                              code=0)
        self.assertEqual(one["scratch"], short["scratch"])
        self.assertLess(one["scratch"], plan["scratch"])
        # The longest contexts are for any request, not this one.
        self.assertGreater(one["max_capacity_fits"], 108)
        for args in (["--tokens", "4"], ["--prompt", "0"], ["--prompt", "100", "--tokens", "0"],
                     ["--prompt", "100", "--tokens", "10", "--capacity", "108"],
                     ["--prompt", "70000"], ["--plain", "--mtp", "2"]):
            _, r = self.check(model, "--memory-gib", "64", *args)
            self.assertEqual(r.returncode, 2, args)
        text = subprocess.run([RUNNER, "check", model, "--memory-gib", "64", "--prompt", "100",
                               "--tokens", "9"], capture_output=True, text=True)
        self.assertIn("100 prompt IDs, 9 output IDs", text.stdout)

    def test_scratch_follows_the_widths(self):
        # Nemotron-H expert buffers grow with moe_intermediate_size (src/nemotron_h.c).
        write_model(self.root / "nem", NEMOTRON, TENSORS)
        write_model(self.root / "wide", dict(NEMOTRON, moe_intermediate_size=8192), TENSORS)
        args = ("--memory-gib", "512", "--chunk", "2048")
        base, _ = self.check(str(self.root / "nem"), *args, code=0)
        wide, _ = self.check(str(self.root / "wide"), *args, code=0)
        self.assertGreater(wide["scratch"], base["scratch"] + 2 * 2048 * 6 * (8192 - 1856) * 2)

    def test_scratch_limit(self):
        # The engines refuse graph scratch past 6 GiB, however much memory there is.
        text = dict(QWEN35["text_config"], intermediate_size=524288)
        write_model(self.root / "wide", dict(QWEN35, text_config=text), TENSORS)
        plan, r = self.check(str(self.root / "wide"), "--memory-gib", "512", "--gpu-family", "10",
                             code=1)
        self.assertGreater(plan["scratch"], 6 << 30)
        self.assertEqual(plan["fit"], "does not fit")
        r = subprocess.run([RUNNER, "check", str(self.root / "wide"), "--memory-gib", "512",
                            "--gpu-family", "10"], capture_output=True, text=True)
        self.assertIn("past the engine's 6 GiB limit", r.stdout)
        small, _ = self.check(str(self.root / "wide"), "--memory-gib", "512", "--gpu-family", "10",
                              "--chunk", "256", code=0)
        self.assertLess(small["scratch"], 6 << 30)

    def linked_copy(self, model, name, change):
        # The checkpoint's files linked into a new folder with config.json edited.
        out = self.root / name
        out.mkdir()
        for f in Path(model).iterdir():
            if f.name != "config.json":
                (out / f.name).symlink_to(f.resolve())
        config = json.loads(Path(model, "config.json").read_text())
        change(config)
        (out / "config.json").write_text(json.dumps(config))
        return out

    def test_sidecar_and_config_checks_match_the_loaders(self):
        env = {k: v for k, v in os.environ.items() if k != "QUENCH_PLAN_SKIP_ADAPTER_CHECK"}
        def run(model, *args):
            return subprocess.run([RUNNER, "check", str(model), *args], capture_output=True,
                                  text=True, env=env)
        inkling = os.environ.get("QUENCH_TEST_INKLING2", str(
            Path.home() / "models/lmstudio-community/Inkling-2-Mini-MLX-4bit"))
        qwen4 = os.environ.get("QUENCH_TEST_QWEN4", str(
            Path.home() / ".quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"))
        ran = False
        if Path(inkling, "mtp.safetensors").exists():
            ran = True
            def markov(config):
                text = config.get("text_config", config)
                mtp = text.get("mtp_config") or config["mtp_config"]
                mtp["markov_head_type"] = "lstm"
            bad = self.linked_copy(inkling, "inkling", markov)
            r = run(bad)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("unsupported DSpark mtp_config", r.stderr)
            self.assertEqual(run(bad, "--no-dspark").returncode, 0)
            # A sidecar without the CPU-read fuse_weight (sparse payload, same offsets).
            fused = self.linked_copy(inkling, "inkling-fuse", lambda config: None)
            source = Path(inkling, "mtp.safetensors")
            with open(source, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            payload = source.stat().st_size - 8 - n
            header.pop("fuse_weight")
            text = json.dumps(header).encode()
            (fused / "mtp.safetensors").unlink()
            with open(fused / "mtp.safetensors", "wb") as f:
                f.write(struct.pack("<Q", len(text)) + text)
                f.truncate(8 + len(text) + payload)
            r = run(fused)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("fuse_weight", r.stderr)
        if Path(qwen4, "config.json").exists():
            ran = True
            def wider(config):
                config.get("text_config", config)["hidden_size"] = 4096
            r = run(self.linked_copy(qwen4, "qwen4", wider))
            self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
            self.assertIn("unsupported Qwen4 configuration: hidden_size", r.stderr)
        if not ran:
            self.skipTest("no Inkling-2 or Qwen4 checkpoint")

    def test_gpu_family_gate(self):
        write_model(self.root / "nem", NEMOTRON, TENSORS)
        model = str(self.root / "nem")
        mac = ("--memory-gib", "64", "--gpu-family")
        # Before the Metal 4 programming model (family 7, M1): refused.
        plan, _ = self.check(model, *mac, "6", code=1)
        self.assertEqual(plan["fit"], "fits")
        self.assertEqual(plan["gpu"], "unsupported")
        self.assertIn("start at family 7", plan["gpu_summary"])
        # M1 to M4 have every capability the engine uses, and no output is verified there.
        for family, generation in (("7", "M1"), ("8", "M2"), ("9", "M3 or M4")):
            plan, _ = self.check(model, *mac, family, code=0)
            self.assertEqual((plan["gpu"], plan["gpu_generation"]), ("unverified", generation))
            self.assertIn("issues/51" if family == "7" else "expected to work, unverified", plan["gpu_summary"])
        plan, _ = self.check(model, *mac, "10", code=0)
        self.assertEqual((plan["gpu"], plan["gpu_generation"]), ("supported", "M5"))
        self.assertFalse(plan["hardware"]["simulated"])
        # Newer families, named or not, are accepted and not called verified.
        for family, generation in (("11", "M6"), ("12", "future"), ("31", "future")):
            plan, _ = self.check(model, *mac, family, code=0)
            self.assertEqual((plan["gpu"], plan["gpu_generation"]), ("unverified", generation))
        plan, _ = self.check(model, "--memory-gib", "64", code=0)
        self.assertEqual(plan["gpu"], "unchecked")
        # The text says the same as the stage device would.
        r = subprocess.run([RUNNER, "check", model, *mac, "9"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Apple GPU family 9 (M3 or M4): expected to work, unverified", r.stdout)
        r = subprocess.run([RUNNER, "check", model, *mac, "6"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("Apple GPU family 6: not supported", r.stdout)
        self.assertIn("for reference", r.stdout)
        r = subprocess.run([RUNNER, "check", model, "--memory-gib", "64"], capture_output=True,
                           text=True)
        self.assertIn("GPU not checked", r.stdout)
        self.assertIn("--gpu-family", r.stdout)
        # Without --memory-gib the family is still another Mac's: this
        # machine's own GPU, Metal and macOS are not held against it (a Linux
        # host has none).
        for family, status, code in (("6", "unsupported", 1), ("9", "unverified", 0),
                                     ("10", "supported", 0), ("12", "unverified", 0)):
            plan, _ = self.check(model, "--gpu-family", family, code=code)
            self.assertEqual((plan["gpu"], plan["hardware"]["apple_family"]),
                             (status, int(family)), family)
            self.assertTrue(plan["hardware"]["measured"])

    def test_small_macs_keep_room(self):
        write_model(self.root / "nem", NEMOTRON, TENSORS)
        plan, _ = self.check(str(self.root / "nem"), "--memory-gib", "8")
        self.assertEqual(plan["hardware"]["working_set"], 8 * 2**30 // 3 * 2)
        self.assertEqual(plan["fit"], "fits")

    def qwen4_check(self, name, config, *args, full_tensors=True):
        """quench check --mtp 0 of a synthetic Qwen4 checkpoint with the engine's
        config check on, as the engine would open it."""
        tensors = qwen4_tensors(config) if full_tensors else TENSORS
        write_model(self.root / name, config, tensors)
        env = {k: v for k, v in os.environ.items() if k != "QUENCH_PLAN_SKIP_ADAPTER_CHECK"}
        r = subprocess.run([RUNNER, "check", str(self.root / name), "--mtp", "0",
                            "--memory-gib", "512", *args, "--json"],
                           capture_output=True, text=True, env=env)
        plan = json.loads(r.stdout) if r.stdout.strip() else None
        return plan, r

    def test_qwen4_score_pool_limit(self):
        def scratch(capacity, rows, fmt):
            plan, result = self.qwen4_check(
                f"band-{rows}-{fmt}-{capacity}", qwen4_config(40, "LLLA"),
                "--capacity", str(capacity), "--chunk", str(rows), "--kv-cache", fmt)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return plan["scratch"]

        # With 1,024-row chunks the short experts no longer reserve two
        # 32 MiB buffers for packed inputs and outputs. Scores grow from
        # 16 to 32 MiB at 16K..32K positions, costing one more 32 MiB buffer.
        # The 2,048-row graphs already have buffers of their largest score size.
        bf2048 = scratch(32768, 2048, "bf16")
        nv2048 = scratch(16384, 2048, "nvfp4")
        bf1024 = scratch(32768, 1024, "bf16")
        self.assertGreaterEqual(bf2048, nv2048)
        self.assertGreater(nv2048, bf1024)
        for rows, fmt, end, expected, growth in ((2048, "bf16", 32768, bf2048, 0),
                                                 (2048, "nvfp4", 16384, nv2048, 0),
                                                 (1024, "bf16", 32768, bf1024, 32 << 20)):
            with self.subTest(rows=rows, fmt=fmt):
                self.assertEqual(scratch(end // 2, rows, fmt), expected - growth)
                self.assertEqual(scratch(65536, rows, fmt), expected)
                self.assertEqual(scratch(131072, rows, fmt), expected)
        # Request-specific plans must cover decode transitions through prompt+tokens-1.
        short_gen, r1 = self.qwen4_check(
            "req-short", qwen4_config(40, "LLLA"),
            "--capacity", "65536", "--chunk", "2048", "--kv-cache", "bf16",
            "--prompt", "1", "--tokens", "1")
        long_gen, r2 = self.qwen4_check(
            "req-long", qwen4_config(40, "LLLA"),
            "--capacity", "65536", "--chunk", "2048", "--kv-cache", "bf16",
            "--prompt", "1", "--tokens", "32768")
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertGreater(long_gen["scratch"], short_gen["scratch"])

    def test_qwen4_unrestricted_covers_intermediate_tails(self):
        # An 8-layer affine LLLA model with no drafter must not allocate extra
        # scratch for intermediate tails, including the switch to 16-row
        # routed expert tiles after eight rows.
        for fmt in ("bf16", "nvfp4"):
            base, r0 = self.qwen4_check(
                f"tail-base-{fmt}", qwen4_config(8, "LLLA"),
                "--capacity", "65536", "--chunk", "2048", "--kv-cache", fmt)
            self.assertEqual(r0.returncode, 0, r0.stdout + r0.stderr)
            for tail in (8, 9, 16, 17, 31, 33, 49, 63, 64, 65, 129, 255, 513, 545, 1025, 1569, 2047):
                prompt = 65536 - 2048 + tail
                req, r1 = self.qwen4_check(
                    f"tail-{fmt}-{tail}", qwen4_config(8, "LLLA"),
                    "--capacity", "65536", "--chunk", "2048", "--kv-cache", fmt,
                    "--prompt", str(prompt), "--tokens", "1")
                self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
                self.assertLessEqual(
                    req["scratch"], base["scratch"],
                    f"{fmt} tail={tail} scratch {req['scratch']} > unrestricted {base['scratch']}")

    def test_qwen4_mlx_layout(self):
        # Sparse files with representative dimensions. All the source
        # tensors are 16-byte aligned, so only conversions add copies.
        model = self.root / "mlx-text"
        hc = "model.layers.0.attn_hyper_connection.input_mix_weight_down"
        ple = "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"
        tensors = [("model.embed_tokens.weight", "U32", [32, 256]),
                   ("lm_head.weight", "U32", [32, 256]),
                   (hc + ".weight", "U32", [260, 1024]),
                   (hc + ".scales", "BF16", [260, 128]),
                   (hc + ".biases", "BF16", [260, 128]),
                   ("model.layers.0.self_attn.q_norm.weight", "BF16", [256]),
                   (ple, "U32", [8, 16])]
        write_model(model, qwen4_config(), tensors)
        plan, _ = self.check(str(model), "--memory-gib", "64", code=0)
        self.assertEqual((plan["drafts"], plan["draft_weights"]), ("none", 0))
        self.assertEqual(plan["host_bytes"], 8 * 64)
        converted = pg(32 * 2048) + pg(32 * 1536)
        converted += pg(256 * 8192) + pg(4 * 8192)  # split and widen the mix down
        converted += 2 * (pg(256 * 256) + pg(4 * 256))
        converted += pg(512) + pg(2)  # norm and folded PLE scale
        self.assertEqual(plan["weight_copies"], converted)
        plain, _ = self.check(str(model), "--memory-gib", "64", "--plain", code=0)
        self.assertEqual(plan["total"], plain["total"])
        _, error = self.check(str(model), "--mtp", "2")
        self.assertNotEqual(error.returncode, 0)
        self.assertIn("no MTP head", error.stdout + error.stderr)

    def test_qwen4_layers_follow_the_config(self):
        # The layer count and the order of layer kinds are the sizes the Qwen4
        # check leaves open (docs/qwen4-dimensions.md). The plan counts the
        # layers of each kind; graph scratch does not depend on them
        # (tests/qwen4_graph_test.c).
        args = ("--capacity", "8192", "--chunk", "512")
        plans = {}
        for name, layers, pattern in (("q40", 40, "LLLA"), ("q48", 48, "LLLA"),
                                      ("q8", 8, "LLLA"), ("q40al", 40, "AL"),
                                      ("q2", 2, "AL")):
            plans[name], r = self.qwen4_check(name, qwen4_config(layers, pattern), *args)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertTrue(plans[name]["supported"])
        linear = 2 * pg(3 * 8192 * 2) + 2 * pg(32 * 128 * 128 * 4)  # conv and recurrent, two banks
        width = (8192 + 3) // 4  # index blocks, already a multiple of 32
        attention = (2 * pg(2 * 8192 * 512) + pg(256 * 8192) + pg(4 * 8192)
                     + pg(256 * width))
        base = plans["q40"]
        self.assertEqual(base["kv_bytes"], 10 * attention)
        for name, linears, attentions in (("q48", 36, 12), ("q8", 6, 2), ("q40al", 20, 20),
                                          ("q2", 1, 1)):
            plan = plans[name]
            self.assertEqual(plan["kv_bytes"], attentions * attention, name)
            self.assertEqual(plan["state"] - base["state"], (linears - 30) * linear, name)
            self.assertEqual(plan["scratch"], base["scratch"], name)
            self.assertEqual(plan["per_position"] * 10, base["per_position"] * attentions, name)
        self.assertGreater(plans["q48"]["weights"], base["weights"])
        self.assertGreater(base["weights"], plans["q8"]["weights"])

    def test_qwen4_refusals_name_the_field(self):
        # The planner runs the engine's own check, so each refusal names the
        # setting, its value and what in this build fixes it.
        cases = (
            (qwen4_config(num_experts=512),
             "unsupported Qwen4 configuration: num_experts 512: the router and "
             "expert-offset kernels are written for 256 experts"),
            (qwen4_config(hidden_size=4096),
             "unsupported Qwen4 configuration: hidden_size 4096:"),
            (qwen4_config(hc_count=2), "unsupported Qwen4 configuration: hc_count 2:"),
            (qwen4_config(num_experts_per_tok=4),
             "unsupported Qwen4 configuration: num_experts_per_tok 4:"),
            (qwen4_config(rms_norm_eps=1e-5),
             "unsupported Qwen4 configuration: rms_norm_eps 1e-05: the norm kernels add 1e-6"),
            (qwen4_config(hidden_act="gelu"),
             "unsupported Qwen4 configuration: hidden_act \"gelu\":"),
            (qwen4_config(49), "unsupported Qwen4 configuration: num_hidden_layers 49:"),
            (qwen4_config(48, num_hidden_layers=40),
             "unsupported Qwen4 configuration: num_hidden_layers 40: layer_types lists 48"),
            (qwen4_config(40, "L"),
             "unsupported Qwen4 configuration: layer_types has no full_attention layer"),
            (qwen4_config(40, "A"),
             "unsupported Qwen4 configuration: layer_types has no linear_attention layer"),
            (qwen4_config(ple_layer_ids=[4]),
             "unsupported Qwen4 configuration: ple_layer_ids 4:"),
        )
        for i, (config, message) in enumerate(cases):
            plan, r = self.qwen4_check(f"bad{i}", config, full_tensors=False)
            self.assertEqual(r.returncode, 3, message + r.stdout + r.stderr)
            self.assertIn(message, r.stdout + r.stderr)

    def test_qwen4_dflash_taps_need_their_layers(self):
        # A DFlash2 draft reads the trunk's residual entering the layer after
        # each of its target_layer_ids (20 to 36 for the released draft): a
        # trunk that ends before the last one would leave a tap uncaptured.
        draft = Path(os.environ.get("QUENCH_TEST_DFLASH2",
                                    str(Path.home() / "models/Qwen4-35B-A3B-Dflash2")))
        if not (draft / "config.json").exists():
            self.skipTest("no DFlash2 draft (set QUENCH_TEST_DFLASH2)")
        last = max(json.loads((draft / "config.json").read_text())
                   ["dflash_config"]["target_layer_ids"]) + 1
        for name, layers in (("d40", 40), ("d48", 48), ("dmin", last + 1)):
            plan, r = self.qwen4_check(name, qwen4_config(layers), "--dflash", str(draft))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(plan["drafts"], "dflash2")
        plan, r = self.qwen4_check("dshort", qwen4_config(last), "--dflash", str(draft))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn(f"layer {last}, but the model has {last} layers", r.stdout + r.stderr)

    def test_qwen4_capacity_follows_the_server(self):
        model = os.environ.get("QUENCH_TEST_QWEN4",
                               str(Path.home() / ".quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"))
        if not Path(model, "config.json").exists():
            self.skipTest("no Qwen4 checkpoint (set QUENCH_TEST_QWEN4)")
        def cap(*args, env=None):
            r = subprocess.run([RUNNER, "check", model, "--json", *args], capture_output=True,
                               text=True, env=env)
            return json.loads(r.stdout)
        big = ("--memory-gib", "64", "--gpu-family", "10")
        self.assertEqual(cap(*big, "--kv-cache", "nvfp4")["capacity"], 131072)
        self.assertEqual(cap(*big, "--kv-cache", "bf16")["capacity"], 65536)
        self.assertEqual(cap("--memory-gib", "32", "--gpu-family", "10", "--kv-cache", "nvfp4")
                         ["capacity"], 65536)  # weights > working set - 3 GiB
        self.assertEqual(cap("--memory-gib", "64", "--kv-cache", "nvfp4")["capacity"], 65536)
        # The 131,072 default was measured on family 10: it applies from there
        # up, and an older family that runs the engine keeps 65,536.
        for family, capacity in (("9", 65536), ("11", 131072), ("31", 131072)):
            self.assertEqual(cap("--memory-gib", "64", "--gpu-family", family, "--kv-cache",
                                 "nvfp4")["capacity"], capacity, family)
        env = dict(os.environ, QUENCH_KV_CACHE="nvfp4")
        plan = cap(*big, env=env)
        self.assertEqual((plan["kv"], plan["capacity"]), ("nvfp4", 131072))
        env.pop("QUENCH_KV_CACHE")
        self.assertEqual(cap(*big, env=env)["kv"], "bf16")
        # A DFlash2 draft the loader would refuse is a draft error (exit 2).
        draft = self.root / "draft"
        write_model(draft, {"model_type": "dflash"}, [("fc.weight", "BF16", [2048, 10240])],
                    index=False)
        r = subprocess.run([RUNNER, "check", model, "--dflash", str(draft)], capture_output=True,
                           text=True)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("dflash_config", r.stderr)

    def test_this_machine(self):
        write_model(self.root / "nem", NEMOTRON, TENSORS)
        plan, _ = self.check(str(self.root / "nem"))
        self.assertTrue(plan["hardware"]["measured"])
        self.assertGreater(plan["hardware"]["memory"], 0)
        model = str(self.root / "nem")

        def simulated(family):
            env = dict(os.environ, QUENCH_GPU_FAMILY=family)
            r = subprocess.run([RUNNER, "check", model, "--json"], capture_output=True, text=True,
                               env=env)
            return json.loads(r.stdout), r.returncode

        if sys.platform == "darwin":
            family = plan["hardware"]["apple_family"]
            cores = plan["hardware"]["gpu_cores"]
            self.assertGreaterEqual(family, 7)
            self.assertGreater(cores, 0)
            self.assertNotEqual(plan["gpu"], "unchecked")
            self.assertFalse(plan["hardware"]["simulated"])
            # QUENCH_GPU_FAMILY + QUENCH_GPU_CORES simulating a 10-core pre-M5
            # Mac caps default prompt chunk to 512 while keeping explicit --chunk.
            if family >= 10 and cores > 12:
                env_low = dict(os.environ, QUENCH_GPU_FAMILY="9", QUENCH_GPU_CORES="10")
                r_low = subprocess.run([RUNNER, "check", model, "--json"], capture_output=True,
                                       text=True, env=env_low)
                low = json.loads(r_low.stdout)
                self.assertEqual(low["hardware"]["gpu_cores"], 10)
                self.assertEqual(low["chunk"], 512)
                r_exp = subprocess.run([RUNNER, "check", model, "--chunk", "2048", "--json"],
                                       capture_output=True, text=True, env=env_low)
                self.assertEqual(json.loads(r_exp.stdout)["chunk"], 2048)
            # QUENCH_GPU_FAMILY lowers the measured family (an older GPU
            # simulated on this one) and never raises it.
            old, code = simulated("6")
            self.assertEqual((old["gpu"], old["hardware"]["apple_family"], code),
                             ("unsupported", 6, 1))
            self.assertTrue(old["hardware"]["simulated"])
            self.assertIn("simulated", old["gpu_summary"])
            for value in (str(family), str(family + 1), "64", "0", "x"):
                same, code = simulated(value)
                self.assertEqual((same["gpu"], same["hardware"]["apple_family"], code),
                                 (plan["gpu"], family, 0), value)
                self.assertFalse(same["hardware"]["simulated"])
        else:
            # A host without Metal cannot run the engine (src/hardware_portable.c),
            # and has no Apple family to lower.
            self.assertEqual(plan["gpu"], "unsupported")
            self.assertIn("No Metal device", plan["gpu_summary"])
            same, code = simulated("9")
            self.assertEqual((same["gpu"], same["hardware"]["apple_family"], code),
                             ("unsupported", 0, 1))


if __name__ == "__main__":
    unittest.main()
