# LFM3-VL

Liquid's LFM3-VL-2B is a small vision-language model: a 24-layer text decoder that mixes gated short convolutions with attention, and a 14-layer image tower. Quench runs the original BF16 checkpoint and MLX affine exports (4- or 8-bit in groups of 32, 64 or 128, including [Quench4 v2](quench4.md#quench4-v2-offline-quantizer-toolsquench_quantizepy)), drafts with the matching DFlash2 model and reads inline images.

| Checkpoint | Size | Use |
| --- | --- | --- |
| [`LiquidAI/LFM3-VL-2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) (`d0d7eda`) | 1.61 GB | Text and images. 4-bit weights in groups of 32, 8-bit embedding, BF16 image tower |
| [`LiquidAI/LFM3-VL-2B`](https://huggingface.co/LiquidAI/LFM3-VL-2B) (`f0d0e1d`) | 3.85 GB | The same in BF16 |
| [`LiquidAI/LFM3-VL-2B-DFlash2`](https://huggingface.co/LiquidAI/LFM3-VL-2B-DFlash2) (`dcde247`) | 0.68 GB | Draft model for either one. It cannot answer by itself |

All three use the LFM Open License v1.0. It allows use and redistribution under conditions, and gives no commercial licence to organisations with annual revenue of $10 million or more. Read it before shipping the weights.

```sh
quench run LFM3-VL-2B-MLX-4bit
```

`quench run` and `quench serve` pick up the draft when its folder is in the models folder. With the server directly:

```sh
build/quench-server --model ~/models/LFM3-VL-2B-MLX-4bit --dflash ~/models/LFM3-VL-2B-DFlash2
```

## What the model is

**Text decoder.** Width 2,048, MLP 7,680 (SiLU-gated), 128,000 tokens, tied embedding and head, 128,000 positions. Each layer is `x + norm(op(norm(x)))` followed by the same around the MLP, all RMSNorm with epsilon 1e-5.

| Layers | Operator |
| --- | --- |
| 13 (0, 1, 3, 5 … 23) | Short convolution. One projection gives a gate, an output gate and a value. A causal depthwise filter 7 positions wide runs over gate × value; the output gate and a projection follow |
| 6 (2, 6, 10, 14, 18, 22) | Attention over the whole context, 16 query and 4 key/value heads of 128. RoPE with base 1,000,000 turns 32 of the 64 channel pairs |
| 5 (4, 8, 12, 16, 20) | Attention over the last 256 positions, RoPE with base 10,000 on every pair |

Queries and keys are RMS-normalized per head. Each head's output is scaled by one sigmoid gate computed from the layer input.

**Draft.** Five attention and MLP layers (width 2,048, MLP 6,144) read the outputs of target layers 2, 6, 10, 18 and 22. A block holds the last accepted token and 15 copies of `<|pad|>` (the config does not name the mask token). Every row sees the whole context and the whole block. Two-tap convolutions, whose kernels depend on the input, wrap each attention and MLP. Its RoPE turns adjacent channels, unlike the target's. The proposals come from the target's head and a rank-256 selector over the 16 best tokens per row. The model was trained to 32,768 positions.

**Image tower.** Width 1,024, eight gated 3 × 3 depthwise convolution layers and six attention layers over 16-pixel patches with a row and column RoPE, then a 2 × 2 merge and a two-layer projector.

## How Quench runs it

| Part | Own code | Reused |
| --- | --- | --- |
| Config, tensor check | `src/lfm3_config.c` | checkpoint index |
| Forward graph | `src/lfm3_graph.c`, three kernels in `src/lfm3.metal` (`lfm3_conv`, `lfm3_conv_keep`, `lfm3_residual_norm`) | Qwen3.5 projections, norms, SwiGLU, embedding and argmax; Glimmer's 128-wide attention, ring append and merge; `scratch_pool.c`, `graph_ir.h` |
| Adapter | `src/lfm3.c` | `row_engine.{h,c}` (prefill, one-row steps, graph cache, shared conversation store, copied drafts, sampler, preemption), `weights_bind.h` |
| Draft | `src/block_draft.c` and `src/block_draft_run.c`, shared with [Qwen3.8 27B](server-api.md#qwen38-27b-with-a-dflash2-draft); `src/affine_quantize.c` | Glimmer's block attention, tap and convolution kernels; the DFlash2 selector (`qd_dflash_walk`); `qd_verify_width` |
| Images | `src/lfm3_vision.c` | `qv_prepare`, its cache and Metal projections; `src/vision_tower.c`, split out of Gemma 4's tower |
| Chat | `src/chat_lfm3.c` | JSON, tool and reasoning helpers in `chat.c`; `tokenizer_hf.c` |
| Memory plan | `src/plan_lfm3.c` | the shared binder and the graph builder |

Some shared parts grew a parameter: `q35_rope` can take the frequencies of a wider head or turn adjacent channels, `q35_gate_mul` can use one gate per head, and the conversation store can copy whole rings. `qd_matrix_tile` runs the matrix-unit projection for any number of rows, where prefill starts at 16. `qv_prepare` takes its image tokens from the connector.

**State.** Full attention keeps keys and values for every position. Windowed attention keeps the window plus the larger of a prefill chunk and the enabled verification block, and a convolution keeps its last 64 gated inputs, both in rings. Nothing is updated in place, so rejecting draft tokens only moves the position back. The draft's keys and values are stored like another five full-attention layers, so they are reused, parked and suspended with the conversation.

**Drafting.** The draft's projections are packed to 4 bits in groups of 64 while loading, because reading them in BF16 was most of a draft pass. Proposals are the selector's greedy choices. A proposal is accepted when the target, sampling from its own logits, draws the same token, so drafting does not change the distribution of replies. The number of rows to verify follows the selector's confidence, up to 16. `--dflash-max-rows` (2–16) lowers it. Copied drafts go first when the last eight tokens occurred before.

**Limits.** KV is BF16 only and there is no disk prefix cache. Images are scaled to at most 512 merged patches, as for the other families, where the model itself accepts up to 16,384. Video is not supported. Requests with images do not reuse earlier conversations.

**Chat.** The two exports ship slightly different templates (the 4-bit one trims system, user and system-like text); Quench reads which one is present. The model thinks by default and `reasoning_effort: "none"` turns that off. Earlier reasoning is dropped from the prompt, as in the template. Sampling defaults are the checkpoint's: temperature 0.1, top-k 50 and a repetition penalty of 1.1.

**Long reasoning.** Without the penalty the 4-bit model can reason about a coding request until it runs out of tokens, in Quench and in mlx-vlm alike. The model card does not recommend it for coding. Four coding prompts with thinking on, drafting on and a limit of 12,000 new tokens (December 22, 2026, 48 GiB M5 Max):

| Model | Penalty | Unfinished | New tokens | Tokens per second |
| --- | ---: | ---: | ---: | ---: |
| 4-bit | none | 5 of 16 | 118,496 | 338 |
| 4-bit | 1.1 | 1 of 16 | 83,236 | 310 |
| BF16 | none | 1 of 8 | 37,622 | 246 |
| BF16 | 1.1 | 0 of 8 | 21,161 | 208 |

The penalty makes a loop less likely but does not rule it out. Set `max_tokens`, or turn thinking off with `reasoning_effort: "none"`. Drafted decoding is slower with the penalty because fewer proposals are accepted. [Penalizing the draft's own scores](experiments.md#december-22-2026-repetition-penalty-for-lfm3) did not win that back. The [speeds](#speed) below were measured without it.

## Speed

Measured December 22, 2026 on the 48 GiB M5 Max with `build/lfm3_step_bench` and 16 prompts (code, essays, stories, math, explanations, tables, JSON, translation, shell and SQL), up to 200 new tokens each, plain and drafted runs alternating. Tokens per second over all prompts:

| Model | Decoding | Plain | DFlash2 | Change |
| --- | --- | ---: | ---: | ---: |
| 4-bit, first pair | greedy / temperature | 266 / 267 | 331 / 322 | +24% / +21% |
| 4-bit, second pair | greedy / temperature | 261 / 260 | 296 / 287 | +13% / +10% |
| BF16 | greedy / temperature | 127 / 127 | 197 / 188 | +55% / +48% |

A step yields about 2.5 tokens. Drafting pays most on math, code, tables and edits (711 against 268 on a file edit, 914 with copies) and loses on free prose and some translations, so `--no-draft` can be faster for those. The second 4-bit pair ran later in the same session and its drafted steps were 12% slower at the same acceptance; we did not find out why.

One step at position 600 on the 4-bit model takes 3.9 ms plain. A draft pass takes 2.7 ms and verification 4.1 ms for two rows, 5.7 for eight and 8.2 for sixteen. An image of 7 × 11 merged patches takes about 90 ms to encode.

**Accuracy.** Against FP32 on the CPU, logits differ by a KL of 5–8 × 10⁻⁴, the same as mlx-vlm's own BF16, and image features by 0.18% at most. Rows verified together are as close to FP32 as single rows, but not bit-identical, so a greedy drafted reply can leave the plain one where two tokens are nearly tied.

## Tests

| Command | Checks |
| --- | --- |
| `make lfm3-config-test` | Config and tensor checks, graph shapes, draft and memory plan on synthetic checkpoints, no GPU |
| `make lfm3-chat-test` | Prompts and token IDs against the checkpoint's own template and tokenizer |
| `make lfm3-reference lfm3-oracle-test` | Logits against mlx-vlm in FP32, with mlx-vlm's own BF16 error as the yardstick |
| `make lfm3-vision-test` | Image features against mlx-vlm in FP32 |
| `make lfm3-state-test` | Drafted and copied replies against plain ones, live and parked reuse, pause and resume |
| `make build/lfm3_step_bench` | Step times by number of rows and by kernel, and decode speed on prompts given as token IDs |
