# Muse Glimmer 1.5

Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-INT4`) is a 30B dense multimodal model from Meta Superintelligence Labs: 52 decoder layers (`hidden_size=6656`, `intermediate_size=19968`, `32` Q / `2` KV heads, `head_dim=128`, gated attention output, SwiGLU MLP, sandwich centered RMSNorms with `post_norm_eps=1e-8`, weightless QK-norm scaled by `3.87`, `[Local, Local, Local, Global]` repeating with `sliding_window=2048` and RoPE `theta=500000` on local layers / NoPE on global layers, untied `lm_head` with `output_multiplier=1/sqrt(26)` and `final_logit_softcapping=20.0`), plus a 50-layer ViT-G/14 perception encoder (`model.vision_*`, kept unmapped in text-only v1).

Quench registers it as `QD_ARCH_MUSE_GLIMMER` (`muse_glimmer`) and loads Meta's official Apache-2.0 QAT INT4 checkpoint directly with zero conversion.

## Checkpoint format (`fractional_q4`)

- Backbone weights (`model.language_model.*` and `lm_head.*`, 13.38 GiB across shards 1–3) use `fractional_q4`:
  - `weight_packed`: `U8 [N, K/2]` (low nibble = even column, identical byte order to little-endian `uint32`)
  - `weight_scale`: `F16 [N, K/256]`
  - `weight_offset`: `F16 [N, K/256]` (fractional zero point)
  - Dequantization: `(float(q) + float(offset)) * float(scale)`
- Shard 3 places 119 packed tensors at `offset % 16 == 8` (all 8-byte aligned). `src/checkpoint_bind.c` and `src/model_plan.c` classify `.weight_scale` groups as quantized so untyped binding maps all 13.38 GiB zero-copy (**0.00 GiB copies**). The Metal kernels use 4-byte `uint` / 2-byte `half` loads (`mg15_check_tensors` enforces 8-byte alignment on every `weight_packed` tensor).
- Vision tensors (`model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`, 1.54 GiB in shard 4) classify as `QD_VISION` and stay unmapped.
- BF16 KV cache: 13 global linear layers (`0.81 GiB` at 65,536 positions) + 39 sliding rings capped at `window + chunk - 1 = 4095` slots (`0.15 GiB`).

## Files

| File | Role |
| --- | --- |
| `src/muse_glimmer_config.{h,c}` | Parses and validates `config.json` (`fractional_q4`, `bits=4`, `group_size=256`, `head_dim=128`, layer pattern and NoPE invariant) and checks every backbone tensor's name, dtype, shape and 8-byte alignment. |
| `src/muse_glimmer_graph.{h,c}` | Metal-free forward graph builder on `qd_scratch_pool`, shared with the planner; registers `mg15_*` kernel signatures (`byte_reads` marks mapped weight slots including `mg15_norm_rope` slot 1). |
| `src/muse_glimmer.metal` | `mg15_q4_embed`, `mg15_q4_matvec_m1`, `mg15_q4_matvec`, double-buffered `64×64` MPP `mg15_q4_staged`, `mg15_norm_rope`, `mg15_kv_append`, GQA-grouped `mg15_local_gqa_parts`/`mg15_global_gqa_parts`/`mg15_attn_merge`, barrier-free `16×32` MPP `mg15_prefill_local`/`mg15_prefill_global`, `mg15_attn_gate`, `mg15_swiglu`, `mg15_residual_add`, `mg15_copy_row`, `mg15_softcap`, `mg15_argmax`. |
| `src/muse_glimmer.c` | Token engine adapter (`qd_muse_glimmer_adapter_ops`): greedy generation, `qs_sampler` sampling, exact retry and ring-safe live prefix reuse, optional residual taps. |
| `src/chat_muse_glimmer.c` | `chat_template.jinja` renderer (system prompt, `Reasoning strength` rewrite, escaping, tool schemas with `additionalProperties: false`, namespaces/deferred tools, ATEM tool history, `<tool_output>`) and streaming parser (`to=self` reasoning, `to=commentary`/`to=user` content, `to=<tool>` ATEM XML calls). Rejects `enable_thinking=false` and image/video parts in text-only v1; omits `Current date:` (deterministic prefix reuse) and `response_format: json_schema` in v1. |
| `src/plan_muse_glimmer.c` | Memory planner running `mg15_graph_prime` on a counting pool. |
| `tools/muse_glimmer_reference.py` | Independent MLX reference oracle reading the INT4 shards directly (`--device cpu|gpu`). |

Tokenizer quirk `QD_TOK_IGNORE_MERGES` enables `ignore_merges: true` on the existing `o200k_base` ByteLevel BPE splitter (contractions and `\p{N}{1,3}` preserved, no Nemotron `[INST]` bracket scanning), and `src/tokenizer_hf.c` builds `added_table` for O(1) lookup of the 2,048 `<|...|>` added tokens.

## Verification (48 GiB M5 Max, December 18, 2026)

### CPU and portable checks

- `make portable-test` (Linux): passed, including `build/muse_glimmer_config_test` (config/quant/alignment validation, graph scratch pool invariance across `m = 1, 2, 7, 15, 16, 33, 64` at `pos0 = 0` and `2500`, barrier planning).
- `make model-family-test provider-policy-test`: passed.
- `tests/muse_glimmer_tokenizer_test.py`: 16 strings × `{special=false, true}` plus decode round-trip matched HF `tokenizers` 0.23.2 exactly.
- `tests/muse_glimmer_chat_test.py`: passed (efforts `low`/`medium`/`high`/`xhigh`, escaping, tool defs and `additionalProperties`, ATEM history, `<tool_output>`, `enable_thinking=false` and image refusals, streaming parser for reasoning/commentary/tool/user and typed JSON decoding; verified structurally because `jinja2` is not installed in the test environment).
- `build/quench inspect` / `build/quench check`: 4 shards, 2,772 tensors (backbone 14,364,686,336 B, vision 1,655,198,720 B); at capacity 65,536, chunk 2,048, BF16 KV: **14.61 GiB** total (**13.38 GiB** weights, **0.00 GiB** copies, **0.15 GiB** state, **0.81 GiB** KV, **0.27 GiB** scratch), **22.8 GiB** free; longest context with headroom **131,072** positions.

### GPU parity and speed

All GPU checks ran in an exclusive window on `meta-models/Muse-Glimmer-1.5-30B-INT4` (`--kv-cache bf16`, plain decoding, W4A16 BF16 activations):

| Check | Result | Speed & memory |
| --- | --- | --- |
| Short prompt (`m=9`, matvec + GQA decode, 16 greedy IDs) vs `tools/muse_glimmer_reference.py --device gpu` | **16/16 exact ID match** (`' to=self<\|message\|>We need to respond. The user says "Hi!" Probably simple'`) | **29.06 tok/s wall** (`31.02 tok/s` GPU), `first_id_s=0.224 s`, warm load `0.229 s` (`bind_s=0.015 s`), Metal allocated `14.37 GB`, scratch `1.42 MB` |
| Medium prompt (`m=28`, 32 greedy IDs): `--chunk 2048` (staged MPP) vs `--chunk 8` (matvec) | **32/32 exact ID match** (reasoned and answered `Paris<\|eot\|>`) | `first_id_s=0.069 s` (`chunk=2048`) vs `0.773 s` (`chunk=8`), **27.87 tok/s wall** decode |
| Sliding-window wrap (`m=2176 > 2048`, 16 greedy IDs): `--chunk 2048` vs `--chunk 512` | **16/16 exact ID match** | Prefill `3.06 s` (**711 tok/s**), decode **26.54–26.59 tok/s**, Metal allocated `14.77 GB` (`chunk=2048`) |
| `stream_cli` live prefix reuse (turn-1 retry + turn-2 continuation) | Exact match to cold runs (`reused=14/15` retry, `reused=16` turn 2) | Retry `first_id_s=0.034 s` vs `0.357 s` cold; scratch constant at **288,608,000 B** (`0.27 GiB`, matches plan) |

### Live `quench-server` HTTP smoke test

Ran in an exclusive GPU window (`build/quench-server "$MODEL" --port 18099 --kv-cache bf16`, booted in **4.1 s**: `bind 0.013 s`, `prewarm 3.411 s`):

- `GET /health` and `GET /v1/models`: `status: "ok"`, `architecture: "muse_glimmer"`, capabilities `["chat", "sampling", "prefix_reuse", "tools"]`, `kv_cache: "bf16"`, `draft_mode: "plain"`, planned `15,689,957,376 B` (`14.61 GiB` of `37.44 GiB` working set), `max_capacity_fits: 131072`.
- Non-streaming greedy chat (`reasoning_effort: "low"`): separated `reasoning_content` (`23` tokens) and `content: "Paris"`, `finish_reason: "stop"`, `prompt 153`, first token `0.18 s`, `34` tokens at **28.5 tok/s** (`32.11 ms/token` GPU).
- Streaming chat (SSE): separated reasoning and `content: "323"`, `finish_reason: "stop"`, `prompt 154` (**`reused 138, live`**), first token `0.05 s`, `42` tokens at **28.6 tok/s** (`32.42 ms/token` GPU).
- Seeded sampling (`temperature=1.0`, `top_p=0.95`, `top_k=64`, `seed=12345`): `"Hello, how are you today?"`, `prompt 147` (`reused 138, live`), `68` tokens at **27.9 tok/s**.
- ATEM tool round-trip: turn 1 streamed reasoning, commentary (`"I'll check the current weather for Tokyo."`), and `get_weather({"city": "Tokyo"})` with `finish_reason: "tool_calls"` (`prompt 662`, `reused 30, live`, first token `0.63 s`, `75` tokens at **27.8 tok/s**); turn 2 consumed `<tool_output>` and replied `"The current temperature in Tokyo is **18°C** and it's sunny."` (`finish_reason: "stop"`, `prompt 771`, **`reused 736, live`**, first token `0.07 s`, `27` tokens at **28.1 tok/s**).
- `enable_thinking: false`: rejected cleanly with HTTP `400` (`invalid_request_error`).

## Remaining work / follow-ups

- **DFlash-2 speculative decoding:** `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (1.75 GB, 5 layers, `block_size=16`, `fractional_q4` gs=256) uses the same bilinear candidate selector family as Qwen4 DFlash-2 and could push decode well past plain memory-bandwidth speed (~40 tok/s ceiling on M5 Max).
- **Hybrid Q4 global KV cache:** implementing the trained `fractional_q4` `group_size=32` KV cache for the 13 global layers (leaving the 39 sliding layers BF16) would match `qat_quantization_spec.json` and enable 262K–1M contexts in minimal memory.
- **Vision & video encoder:** shard 4 (`model.vision_tower.*`, `int4_affine` gs=32 + `int8_symmetric` gs=32) plus `model.vision_adapter.*` / `model.vision_projection.*` for image/video inputs.
- **Dynamic INT8 activation quantization:** evaluate W4A16 vs per-token symmetric INT8 activations per `qat_quantization_spec.json` on a larger perplexity/task suite.
- **Host-RAM parking & prefill tuning:** bounded parking for multi-conversation switching and per-dispatch tuning of `mg15_q4_staged` prefill (currently ~711 tok/s at 2K).
