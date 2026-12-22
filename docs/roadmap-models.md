# Roadmap Model and Format Specifications

Snapshot date: December 20, 2026 (against `main` after PR #305).

This document records verified Hugging Face `config.json` facts and clean-room bring-up specifications for Steps 2 and 3. Nothing listed here is registered in `src/model_family.c` or claimed as supported until a Metal adapter passes real Mac GPU parity checks.

## Step 2: Format and dense-model reach

### GGUF v2/v3 follow-on (after PR #303)

[src/gguf.h](../src/gguf.h) and [src/gguf.c](../src/gguf.c) implement header/directory parsing, checked tensor byte counts across scalar, K-quant, I-quant, ternary and MXFP4 types, EOF bounds checks, overlap detection and `quench inspect <file.gguf>`.

Verified on real files (header byte sums match `file_bytes` exactly):

| File | Version | Architecture | Tensors | Quant mix |
| --- | ---: | --- | ---: | --- |
| `flint-Q4_K_M.gguf` | 3 | `flint` | 779 | `Q4_K`: 412, `F32`: 293, `Q6_K`: 74 |
| `flux3-image-klein-Q8_0.gguf` | 3 | *(empty)* | 359 | `Q8_0`: 258, `BF16`: 101 |
| `Qwen3VL-4B-Instruct-Q8_0.gguf` | 3 | `qwen3vl` | 398 | `Q8_0`: 253, `F32`: 145 |

Follow-on boundaries:
1. Metadata & tokenizer extraction (`tokenizer.ggml.*` arrays in `qg_kv`) without pulling external dependencies.
2. Offline converter (`tools/gguf_convert.py`) or native loader mapping GGML tensor names and block layouts (`Q4_K`/`Q6_K`/`Q8_0`/`MXFP4`) to Quench's affine or native block kernels, gated against `llama.cpp` / CPU oracle token IDs.

### Mixed-bit MLX affine (`oQ4e` / `oQ3e`)

Inspection of top-level `config.json` quantization blocks confirmed that recent `mlx-community` `oQ4e` exports are ordinary MLX affine checkpoints with per-module `{bits, group_size, mode}` overrides rather than Muse Glimmer's `fractional_q4` (gs=256) format:

| Checkpoint | `model_type` | Base quant | Per-module overrides |
| --- | --- | --- | --- |
| `mlx-community/Muse-Glimmer-1.5-30B-oQ4e` | `muse_glimmer` | affine 4-bit g64 | 103 overrides (e.g., `lm_head` 6-bit, `embed_tokens`/selected `o_proj`/`down_proj` 5-bit g64 affine) |
| `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` | `mistral_large5` | affine 4-bit g64 | 275 overrides (selected `o_proj`, `w1`/`w2`, indexer and routed experts 8-bit g64 affine) |

Required changes before enabling mixed affine:
- Replace single `(bits, group_size)` scalars in per-adapter config structs with per-tensor bit-width derived from `quantization.<module>` (validated against `.weight` shape `in_dim / (32 / bits)` and `.scales`/`.biases` shape `in_dim / group_size`).
- Reuse existing 4/5/6/8-bit affine dispatch paths where kernels exist (add 5/6-bit packed affine matvec/matmul kernels only where missing; verify precision against `mlx_lm`).
- Keep `src/muse_glimmer_config.c` rejecting non-`fractional_q4` checkpoints until a dedicated MLX-affine Glimmer binder/kernel path passes GPU parity.

### Dense GQA (`qwen3` and `llama`)

Target configs verified from Hugging Face:

| Field | `mlx-community/Qwen3-8B-4bit` | `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` |
| --- | --- | --- |
| `model_type` | `qwen3` | `llama` |
| Layers / hidden / inter | 36 / 4,096 / 12,288 | 32 / 4,096 / 14,336 |
| Attention heads / KV / `head_dim` | 32 / 8 / 128 | 32 / 8 / 128 *(implicit `hidden/heads`)* |
| Q/K RMSNorm | Yes (`q_norm`, `k_norm`) | No |
| `rope_theta` / scaling | 1,000,000 / none | 500,000 / `llama3` (`factor=8`, `low=1`, `high=4`, `orig=8192`) |
| `rms_norm_eps` | `1e-6` | `1e-5` |
| `vocab_size` / tied | 151,936 / false | 128,256 / false |
| Quantization | MLX affine 4-bit g64 | MLX affine 4-bit g64 |

Two more facts from the tensor headers, read on December 22:
- Llama's MLX exports store scales, biases and norms as F16. Qwen3's are BF16, which is what the kernels read.
- `mlx-community/Llama-3.2-1B-Instruct-4bit` has 32 heads of width 64. The 3B and 8B models use 128.

The config reader (`src/dense_gqa_config.c`) and a Metal-free graph builder (`src/dense_gqa_graph.c`) are written but not registered. The [shared decoder design](design/shared-decoder.md) proposes how to finish them and which other families would use the same engine.

## Step 3: Frontier model and hardware portability specs

### `gpt_oss` 20B (`mlx-community/gpt-oss-20b-MXFP4-Q8`)

Verified `config.json` parameters:
- `model_type`: `gpt_oss`, 24 layers alternating `sliding_attention` and `full_attention` (`sliding_window = 128`).
- `hidden_size = 2880`, `intermediate_size = 2880`, `num_attention_heads = 64`, `num_key_value_heads = 8`, `head_dim = 64`, `vocab_size = 201088`, `tie_word_embeddings = false`.
- MoE: `num_local_experts = 32`, `experts_per_token = 4`, `swiglu_limit = 7.0`, `attention_bias = true`.
- RoPE: `rope_theta = 150000`, `rope_scaling` `yarn` (`factor = 32.0`, `beta_fast = 32.0`, `beta_slow = 1.0`, `original_max_position_embeddings = 4096`, `truncate = false`), `max_position_embeddings = 131072`.
- Attention sinks: every layer has `self_attn.sinks`, one learned score per head that joins the softmax with no value behind it. It is in the tensor headers, not in `config.json`.
- Quantization: base `mxfp4` (`bits = 4, group_size = 32`) for experts with **122 per-module overrides** at affine 8-bit `group_size = 64` for attention projections, routers, and `lm_head`.

Engineering prerequisites:
- Mixed quant binder (MXFP4 g32 MoE experts + affine Q8 g64 dense projections) — overlaps with mixed-bit work above.
- Attention bias and sinks, alternating sliding-window=128 ring + full attention, clamped SwiGLU (`limit = 7.0`), and YaRN RoPE scaling.
- Estimated footprint fits comfortably in 24–48 GiB unified memory (exact budget requires `src/plan_gpt_oss.c` and real checkpoint headers).

### `convaiinnovations/laya` (System 1 non-autoregressive)

Verified from Hub `encoder/config.json` and model card:
- Apache 2.0, ModernBERT masked-LM backbone (`ModernBertForMaskedLM`, `hidden_size = 1024`, `intermediate_size = 2624`, `global_attn_every_n_layers = 3`, `layer_norm_eps = 1e-5`, `gelu`, `attention_bias = false`, float32).
- Non-autoregressive typed-decision head with conformal prediction sets and `abstain`/`unbound` routing; up to 73,728 context tokens.
- Fits alongside [Nemotron Decision](decision.md) (`POST /v1/systemone`) as a separate small encoder lane rather than a chat LLM adapter.

### `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`deepseek_v41`)

- 763B total parameters, 40 layers, `H = 5120`, `head_dim = 512`, `max_position_embeddings = 1M`.
- Exceeds 48 GiB unified memory even at 2–4 bits/param; requires a dedicated SSD-streaming/Mac-Studio architecture and custom MLA/attention kernels. Not planned for the 48 GiB M5 Max target.

### M1–M4 and 16–32 GiB Mac portability checklist

[hardware.md](hardware.md) marks Apple GPU families 7–9 (M1–M4) as "expected to work, unverified". Without physical hardware, `quench check --memory-gib G --gpu-family F` only models assumed limits (two-thirds working set below 36 GiB, three-quarters from 36 GiB). Before promoting any family to verified on M1–M4:
1. Run `make portable-test` and `tests/stage_test.py` on each target chip (check Metal 4 / simdgroup / residency-set limits and `currentAllocatedSize`).
2. Run `build/plan_probe` and refresh [memory-planning.md](memory-planning.md) working-set and largest-buffer ratios.
3. Verify BF16 and NVFP4 KV parity + thermal behavior on representative 4B/8B/27B checkpoints at 16, 24 and 32 GiB budgets.
