# Roadmap Model and Format Specifications

What each format or model needs before Quench can run it, from Hugging Face configs read on December 20, 2026. [Next](current-status.md#next) has the order of work. Where a format or family runs by now, its section says so. Nothing else here is registered in `src/model_family.c` or supported until a Metal adapter passes parity checks on a real Mac.

## Formats and dense models

### GGUF weights

[src/gguf.c](../src/gguf.c) reads the format: settings, tensor sizes for every type (including type 40 `NVFP4`, 64 weights in 36 bytes with UE4M3 sub-block scales), bounds and overlap checks. [src/gguf_model.c](../src/gguf_model.c) presents a GGUF model as a folder with a `config.json`, a tokenizer and tensors under their original names, for every family that has [a table](adding-a-model.md#a-family-from-gguf). Qwen3, Qwen3.5 (with Qwen3.8 and `qwen3next`), Qwen4 (with 2560-wide `qwen4exp`), Nemotron-H (`nemotron_h_moe`), Muse Glimmer, [NemoChonk Nano](nemochonk.md#gguf-files), [Gemma 4](google-models.md#gguf-files) and [Inkling-2](runtime.md#inkling-2-from-gguf) have one. Weights packed as Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_0, Q2_K to Q6_K, NVFP4, MXFP4 or an IQ type [become MLX's 8-bit codes](experiments.md#december-25-2026-packed-gguf-weights-as-8-bit-codes) while the model loads, except [Qwen3's experts](runtime.md#qwen-experts), Qwen4's experts and the matrices of Qwen3.5, Nemotron-H, Muse Glimmer, NemoChonk Nano, Gemma 4 and Inkling-2, which kernels read as they are ([Qwen4](experiments.md#december-25-2026-qwen4-from-packed-gguf-files), [Qwen3.8](experiments.md#december-25-2026-qwen38-27b-from-gguf), [Glimmer](experiments.md#december-25-2026-iq-types-and-muse-glimmer-from-gguf)). `quench check` and `quench run` name the types that are missing for a file that doesn't run.

Verified on real files (header byte sums match `file_bytes` exactly):

| File | Version | Architecture | Tensors | Quant mix |
| --- | ---: | --- | ---: | --- |
| `flint-Q4_K_M.gguf` | 3 | `flint` | 779 | `Q4_K`: 412, `F32`: 293, `Q6_K`: 74 |
| `flux3-image-klein-Q8_0.gguf` | 3 | *(empty)* | 359 | `Q8_0`: 258, `BF16`: 101 |
| `Qwen3VL-4B-Instruct-Q8_0.gguf` | 3 | `qwen3vl` | 398 | `Q8_0`: 253, `F32`: 145 |

What is left:

1. The scores at the places where Quench and llama.cpp part on the published [Qwen4](experiments.md#december-25-2026-the-published-qwen4-q3_k-file) and [Muse Glimmer](experiments.md#december-25-2026-the-published-iq3_s-files-of-qwen38-27b-and-muse-glimmer) files.
2. Faster drafts on the IQ types, and the 2-bit files ([Next](current-status.md#memory-and-hardware)).
3. Tables for more families.

### Mixed-bit MLX affine (`oQ4e` / `oQ3e`)

Inspection of top-level `config.json` quantization blocks confirmed that recent `mlx-community` `oQ4e` exports are ordinary MLX affine checkpoints with per-module `{bits, group_size, mode}` overrides rather than Muse Glimmer's `fractional_q4` (gs=256) format:

| Checkpoint | `model_type` | Base quant | Per-module overrides |
| --- | --- | --- | --- |
| `mlx-community/Muse-Glimmer-1.5-30B-oQ4e` | `muse_glimmer` | affine 4-bit g64 | 103 overrides (e.g., `lm_head` 6-bit, `embed_tokens`/selected `o_proj`/`down_proj` 5-bit g64 affine) |
| `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` | `mistral_large5` | affine 4-bit g64 | 275 overrides (every quantized text matrix at 8 bits, and the routed experts in MXFP4, groups of 32) |

Muse Glimmer [runs these files](muse-glimmer.md#mlx-affine-checkpoints) since December 22, 2026. So do [Gemma 4](google-models.md#weight-formats) and [Qwen3.5](server-api.md#qwen35-weight-formats), and NemoChonk [opens its oQ4e file](nemochonk.md#mlx-files). To add them to another adapter:
- Keep one `qd_affine` record per matrix instead of a single `(bits, group_size)` pair. `qd_affine_parse` in [`src/affine_format.h`](../src/affine_format.h) reads `quantization.<module>`, and `qd_affine_words` and `qd_affine_groups` give the shapes to check the tensors against.
- Take the dispatch from `qd_affine_project`. It covers 3, 4, 5, 6 and 8 bits in groups of 32, 64 or 128 with BF16 or F16 scales (and `lut4` where enabled). Above eight rows its kernels round differently from the row kernels, so use `qd_affine_rows` where a row must get the same bits as when it runs alone.
- Copy tables on the CPU with `qd_affine_load` ([`src/affine_load.h`](../src/affine_load.h)), as Gemma's image and audio projections do.
- Check logits against FP32 and greedy IDs against `mlx_lm`, as [`tests/affine_oracle.py`](../tests/affine_oracle.py) does for Gemma 4 and Qwen3.5. Without a file in a format, its `widen` command makes one from a 4-bit file with the same weights.

### Dense GQA (`qwen3` and `llama`)

Target configs verified from Hugging Face:

| Field | `mlx-community/Qwen3-8B-4bit` | `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` |
| --- | --- | --- |
| `model_type` | `qwen3` | `llama` |
| Layers / hidden / inter | 36 / 4,096 / 12,288 | 32 / 4,096 / 14,336 |
| Attention heads / KV / `head_dim` | 32 / 8 / 128 | 32 / 8 / 128 *(implicit `hidden/heads`)*; 64-wide heads in Llama 3.2 1B |
| Scales, biases and norms | BF16 | F16 |
| Q/K RMSNorm | Yes (`q_norm`, `k_norm`) | No |
| `rope_theta` / scaling | 1,000,000 / none | 500,000 / `llama3` (`factor=8`, `low=1`, `high=4`, `orig=8192`) |
| `rms_norm_eps` | `1e-6` | `1e-5` |
| `vocab_size` / tied | 151,936 / false | 128,256 / false |
| Quantization | MLX affine 4-bit g64 | MLX affine 4-bit g64 |

Both run on the [shared decoder](runtime.md#shared-decoder).

## Larger models

### `gpt_oss` 20B (`mlx-community/gpt-oss-20b-MXFP4-Q8`)

Verified `config.json` parameters:
- `model_type`: `gpt_oss`, 24 layers alternating `sliding_attention` and `full_attention` (`sliding_window = 128`).
- `hidden_size = 2880`, `intermediate_size = 2880`, `num_attention_heads = 64`, `num_key_value_heads = 8`, `head_dim = 64`, `vocab_size = 201088`, `tie_word_embeddings = false`.
- MoE: `num_local_experts = 32`, `experts_per_token = 4`, `swiglu_limit = 7.0`, `attention_bias = true`.
- RoPE: `rope_theta = 150000`, `rope_scaling` `yarn` (`factor = 32.0`, `beta_fast = 32.0`, `beta_slow = 1.0`, `original_max_position_embeddings = 4096`, `truncate = false`), `max_position_embeddings = 131072`.
- Attention sinks: every layer has `self_attn.sinks`, one learned score per head that joins the softmax with no value behind it. It is in the tensor headers, not in `config.json`.
- Quantization: base `mxfp4` (`bits = 4, group_size = 32`) for experts with **122 per-module overrides** at affine 8-bit `group_size = 64` for attention projections, routers, and `lm_head`.

The [shared decoder](runtime.md#gpt-oss) reads this export. Its MXFP4
kernels share the E2M1 unpacking and prompt tiles with NemoChonk. The
sliding mask preserves full caches for prefix reuse and verification.
At 4,096 positions the memory planner counts 11.62 GiB on the M5 Max.

### `convaiinnovations/laya` (System 1 non-autoregressive)

Verified from Hub `encoder/config.json` and model card:
- Apache 2.0, ModernBERT masked-LM backbone (`ModernBertForMaskedLM`, `hidden_size = 1024`, `intermediate_size = 2624`, `global_attn_every_n_layers = 3`, `layer_norm_eps = 1e-5`, `gelu`, `attention_bias = false`, float32).
- Non-autoregressive typed-decision head with conformal prediction sets and `abstain`/`unbound` routing; up to 73,728 context tokens.
- Fits alongside [Nemotron Decision](decision.md) (`POST /v1/systemone`) as a separate small encoder lane rather than a chat LLM adapter.

### `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`deepseek_v41`)

- 763B total parameters, 40 layers, `H = 5120`, `head_dim = 512`, `max_position_embeddings = 1M`.
- Exceeds 48 GiB unified memory even at 2–4 bits/param; requires a dedicated SSD-streaming/Mac-Studio architecture and custom MLA/attention kernels. Not planned for the 48 GiB M5 Max target.

### GLM-5.4

`zai-org/GLM-5.4` (`glm_loop`) runs its middle layers twice. `quench check` names it, refuses it and works out its attention cache. Agreed December 23, 2026: the loop engine waits for a looped GLM that fits a Mac. [GLM-4.7-Flash](runtime.md#shared-decoder) runs today and has the same latent attention and the same kind of expert layers. What follows comes from the model's config and tensor index, the [open transformers pull request](https://github.com/huggingface/transformers/pull/52355) at `253bd4a`, and vLLM's and xLLM's code for it, read on December 23. None of it has been run here.

**Size.** The published MXFP8 files are 780 GB, for about 754 billion parameters. A 4-bit copy would be near 424 GB and a 2-bit one 212 to 236 GB (estimates), so no Mac with 48 GB can hold it.

| Setting | GLM-5.4 | GLM-4.7-Flash |
| --- | --- | --- |
| Layers | 78 stored, 106 run | 47 |
| Width, heads | 6,144, 64 | 2,048, 20 |
| Latent attention: query rank, cached row | 2,048, 576 values | 768, 576 values |
| Experts per layer, used per token | 256, 8 | 64, 4 |
| Leading dense layers | 3 | 1 |
| Attention | to 2,048 selected positions | to all positions |
| Context | 1M | 202,752 |
| Other parts | one MTP layer, a 24-layer image encoder | none in the MLX file |

**The loop.** Layers 0–25 run once, layers 26–53 twice and layers 54–77 once. The second pass uses the same weights, so the model does 36% more work with no more to store. After each pass *k* a gate decides, for each position, how much of the pass to keep:

```text
beta = sigmoid(gate_k(rms_norm(x_in)))      # the norm has no weights, the gate is one row and a bias
x    = x_in + beta * (x_out - x_in)
```

The gates are `loop_region_gate_1_0` and `loop_region_gate_1_1`.

**Selected positions.** One layer in four has an indexer, which scores every earlier position with 32 small heads of 128 values and keeps the best 2,048. The three layers after it use the same positions. Layers in the second pass have no indexer. Each attends in one softmax to two sets of keys: its own from the last 128 tokens, and those its first pass saw, at the positions the first pass had selected. A token in both sets counts twice. Layers from 54 on continue with the selection the first pass ended with.

**What an engine needs:**

| Part | State here |
| --- | --- |
| Latent attention, expert layers | Built as modules that know no family: `src/latent_attention.{h,c,metal}`, `src/expert_layer.{h,c,metal}` |
| A schedule that visits layers twice | [Sabi-Noema](sabi.md) has one (`q35_visits`), with a whole cache for each visit and learned attention over depth in place of the gate |
| Gate after a pass | Missing, one small kernel |
| Indexer and attention to selected positions | Missing. NemoChonk [selects keys](nemochonk.md) too, by another rule |
| Cache for the second pass | Missing. It needs only a ring of 128 rows per layer, about 4 MB in all |
| Undoing a rejected draft | The ring must keep rows from before the draft, and the selection has to be restored with them |

## Shared decoder for standard language models

Agreed December 22, 2026 and **now built** (`src/decoder*.c`, `src/row_engine.{h,c}`, `src/chat_decoder.c`), serving Qwen3, Llama 3, GLM-4.7-Flash, GPT-OSS and Mistral Small 4; the template interpreter (`qc_template_render`) is live in `src/chat_decoder.c` for Qwen3, Llama 3, GLM-4.7-Flash and GPT-OSS. What follows records the design plan and remaining untested items.

Adding LFM3 changed 74 files and added 4,672 lines. Its engine loop, config reader, graph and memory planner alone are 1,537 lines, and much of that repeats what other families already have. Seven adapters carry 3,537 lines of loop code between them. Their code for pausing a turn is 73–100% the same text, and their code for copied drafts 97–99%.

The plan is one loop, one graph builder and one planner for models made of ordinary attention and feed-forward layers. A new family is then a short description and a few table rows. The target is at most 12 files and 400 added lines for a family that needs no new kernel.

### Decisions

| | Question | Decision |
| --- | --- | --- |
| 1 | Which models use the shared decoder? | Qwen3, Llama, gpt-oss and Qwen3-MoE. Qwen3.5-MoE and Gemma 4 E2B/E4B extend the adapters that already run most of their layers |
| 2 | Do new families render prompts with the checkpoint's own template? | Yes, through a small Jinja interpreter in C, once its output matches the reference |
| 3 | Do Gemma 4 E2B and E4B go before Qwen3.5-MoE? | Yes. They fit 16 GB Macs, which a 20 GB Qwen3.5-MoE does not, and E4B has the highest download count here. The drawback is that they would probably decode slower than mlx-lm at first ([speed](#speed)) |
| 4 | Which checkpoints are downloaded for testing? | The six [listed below](#checkpoints-for-testing), 16.3 GB in all |

### Where each family goes

A model goes to the adapter that already runs its layer types. The shared decoder takes the rest. The last column counts last month's Hugging Face downloads of the most popular 4-bit MLX build, read on December 22. It is a rough guide only: builds of one model at 4, 5 and 8 bits show nearly equal counts, so many of these can't be separate choices.

| Model | Runs on | What is missing | Downloads |
| --- | --- | --- | ---: |
| `qwen3` | Shared decoder | Nothing for dense/MoE MLX, EXL3 or GGUF (including YaRN RoPE scaling); real-weight DeepSeek-R1-0528-Qwen3-8B comparison remains | 177,000 |
| `llama` | Shared decoder | Nothing for 3.1 and 3.2 text models | 328,000 |
| `gpt_oss` 20B & 120B | Shared decoder | 20B runs today (MXFP4 experts, attention sinks, biases, YaRN, Harmony chat, no tools); 120B is wired with SSD experts and awaits real-checkpoint parity | 164,000 |
| `qwen3_moe` | Shared decoder | [30B-A3B](runtime.md#qwen-experts) runs in MLX, EXL3 and GGUF with Q8/K8V4 KV and SSD experts; mixed dense layers remain | 71,000 |
| `qwen3_5_moe` | `qwen35` adapter | [35B-A3B](runtime.md#qwen-experts) runs in MLX, EXL3 and GGUF; 122B-A10B and Qwen3-Next 80B-A3B are wired with SSD experts and await real checkpoints; no DFlash2 | 255,000 |
| Gemma 4 E2B, E4B | `gemma4` adapter | Nothing for [text](google-models.md#e2b-and-e4b) and [images](google-models.md#media-inputs). Audio needs its own encoder | 1,220,000 |
| Text-only LFM3 | `lfm3` adapter | Accepting a config without `text_config` | 8,000 |
| Ornith-1.5-9B | `qwen35` adapter | Its own prompt template | 303,000 |
| Gemma 4 31B | `gemma4` adapter | Nothing for text: it [runs from GGUF](experiments.md#the-other-gemma-4-sizes-from-gguf). Its MLX files have not run | 131,000 |
| Mistral Small 4 119B | Shared decoder | Wired (256-latent MLA, 128 softmax experts, Tekken chat, SSD experts); awaits real-checkpoint parity | — |
| Nemotron 3.5 Bolt / Super VL | `nemotron_h` adapter | Wired (LatentMoE, NVFP4 GGUF, SSD experts); awaits real-checkpoint parity | — |
| Qwen3.8-Flash-Next (`qwen4_exp`) | `qwen4_exp` adapter | Wired (4-stream hyper-connections, 16-head PLE, QSA sparse attention, 512 SSD experts); awaits real-checkpoint parity | — |

`quench check` already accepts Ornith-1.5-9B. That was tested on its config and tensor headers only, so it still needs a run on real weights. Gemma 4 31B has since run from GGUF.

The alternative was to put every model on the shared decoder. That would have meant building Qwen3.5's GatedDeltaNet a second time, and Gemma 4's extra norms, logit cap and 256- and 512-wide attention.

### How it works

| File | What it does | Starts from |
| --- | --- | --- |
| `src/decoder_config.c` | Knows each family's settings, reads the config, checks every tensor | The `dense_gqa` config reader |
| `src/decoder_graph.c` | Builds the graph, without Metal | The `dense_gqa` graph builder, [`src/lfm3_graph.c`](../src/lfm3_graph.c) |
| `src/decoder.c` | The engine loop | About 600 lines of [`src/lfm3.c`](../src/lfm3.c) |
| `src/plan_decoder.c` | Memory plan for `quench check` | [`src/plan_lfm3.c`](../src/plan_lfm3.c) |
| `src/decoder.metal`, `src/decoder_attention.metal` | RoPE from a table, attention for 64- and 128-wide heads | [`src/muse_glimmer.metal`](../src/muse_glimmer.metal), the new Qwen3.5 decode kernels |

The `dense_gqa` files are gone. Their checks moved into `tests/decoder_config_test.c` and `tests/decoder_graph_test.c`.

#### Config

A family's description gives its config keys, defaults, tensor names and the settings it refuses. When a model opens, this becomes a list of layers. Each layer states its attention (full or sliding), head counts, norms, biases and RoPE table, and its feed-forward (dense or experts, with an activation).

Weight formats come from [`src/affine_format.h`](../src/affine_format.h). It knows no model family and reads 3, 4, 5, 6 and 8-bit weights in groups of 32, 64 or 128, plus `lut4`, mixed within one file, with BF16 or F16 scales. The decoder uses it instead of adding another format reader.

An unsupported setting that would change the output is refused by name.

#### Graph

The builder makes no Metal calls, so the planner can run the same code to count memory. It emits the `qd_op` records of [`src/graph_ir.h`](../src/graph_ir.h). Saved graphs and barrier planning then work as they do for other families.

- **RoPE.** The CPU computes a table of frequencies for the plain, `llama3` and YaRN variants, and one kernel reads it. The tables can be tested without a GPU.
- **Sliding windows.** GPT-OSS keeps [full caches](runtime.md#gpt-oss) and its sliding layers read only the window, so rejected drafts need no undo.
- **Attention.** The fast kernels in the tree take 128-wide heads (Glimmer, LFM3) or 256-wide ones (Qwen3.5). Llama 3.2 1B and gpt-oss need 64, so the decoder brings its own (`src/decoder_attention.metal`) for 64 and 128, with 2, 3, 4 or 8 query heads per key/value head. `q35_attention` takes any width up to 256 in steps of 32, but runs a slower loop below 256. Tests use it as a cross-check.
- **Experts.** One builder for expert layers (`src/expert_layer.{h,c,metal}`) serves this decoder and the Qwen3.5 adapter, supporting up to 512 experts and `top_k` up to 32 across MLX, MXFP4, GGML, EXL3 grouped NAX and SSD-paged banks (`src/moe_experts.{h,c}`).
- **Activations.** SwiGLU, and gpt-oss's clamped form of it. GeGLU has a value in the layer description, but no planned family on this decoder uses it, so its kernels wait.
- **F16 scales.** Llama's MLX exports store scales, biases and norms in F16. The shared weight formats handle that, and the decode step kernels include F16-scale variants for 3, 4, 5, 6 and 8 bits. Llama 3.2 1B has been [compared with its FP32 reference](experiments.md#december-23-2026-llama-on-the-shared-decoder).

#### Engine loop

The loop lives in `src/row_engine.{h,c}`, shared by the decoder, LFM3, Dory2.0 and Qwen4-Exp. It has hooks to build a graph, submit it (for experts on the SSD), limit copied drafts, propose drafts, and commit the accepted rows. It covers prompt chunks, decode with the next step already queued, copied drafts, reuse of earlier prompts, parking, and pausing a turn for another request. The cache is BF16, or opt-in `q8`/`k8v4` on `head_dim 128` GQA families (Qwen3, Llama 3). Prompt caches on disk are left out for these families so far.

#### Speed

This is the main risk. Quench decoded slower than mlx-lm on all three dense models that both engines [ran on December 22](experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt):

| 4-bit checkpoint | Quench, tokens/s | mlx-lm, tokens/s |
| --- | ---: | ---: |
| Qwen3.5 4B | 124.4 | 148.1 |
| Qwen3.8 27B | 19.9 | 27.7 |
| Gemma 4 12B | 38.8 | 48.8 |

Qwen3 and Llama are dense too, so on today's kernels they would probably start with a similar gap. The [Qwen3.5 decode kernels](experiments.md#december-22-2026-qwen35-decode-kernels) run the norm, the activation and the residual add inside the projection. With them the 4B decodes at 174.7 tokens/s against 157.2 for mlx-lm, and the 27B at 33.8 against 31.6. Gemma 4 12B has since gone from 38.8 to [62.9 tokens/s](experiments.md#december-22-2026-gemma-4-decode-kernels) the same way, against 56.4. The projection kernels aren't limited to Qwen3.5's layer sizes, so the shared decoder builds its decode step on them. Its own attention kernels follow the same approach.

That should bring plain decoding about level with mlx-lm, not ahead of it. Drafts can go further when a reply repeats its prompt: in the first test, copied drafts took Gemma 4 12B from 38.8 to 116.6 tokens/s.

Gemma 4 E2B and E4B run on the Gemma adapter with its decode kernels. They [decode faster than mlx-lm](experiments.md#december-23-2026-gemma-4-e2b-and-e4b) and read prompts more slowly.

#### Registry

Every family keeps its own `qd_arch`, so chat, tokenizer, server defaults and `quench list` still work per family. A row in [`src/model_family.c`](../src/model_family.c) gains two optional fields:

```c
{
    .arch = QD_ARCH_QWEN3,
    .name = "qwen3",
    .display_name = "Qwen3",
    MATCHES({"qwen3", NULL, NULL}, {"qwen3_moe", QD_ABSENT, "Qwen3MoeForCausalLM"}),
    .architecture = "Qwen3ForCausalLM",         // default: any
    .engine = QD_ENGINE_DECODER,                // default: the family's own adapter
    // capabilities and tokenizer flags as before
}
```

`src/adapter.c` and `src/model_plan.c` read `engine`, so a family on the shared decoder needs no row in either. `make model-family-test` checks that every family has an engine and a planner.

DFlash and DSpark drafts also declare `model_type: qwen3`, but with other names in `architectures`: `DFlashDraftModel`, `DFlash2DraftModel`, `Qwen3DSparkModel` and `DSparkDraftModel`. The new field refuses them as chat models, and the message says that the folder holds a draft.

### Prompt templates

Each renderer in `src/chat_<family>.c` is written by hand against one version of a template. A fine-tune with a changed template loads normally and then gets slightly wrong prompts, with no warning. Comparing today's Qwen3.5 renderer with newer checkpoints' own templates shows it:

| Checkpoint | What its template does | What Quench does |
| --- | --- | --- |
| Ornith-1.5 9B and 35B | Keeps the reasoning of earlier turns | Drops it |
| Ornith-1.5 35B, Qwen3.6 35B | Writes a true tool argument as `true` | Writes `True` |

DeepSeek-R1-0528-Qwen3-8B, the most downloaded `qwen3` build, has DeepSeek's template instead of Qwen's.

A small interpreter ([`src/jinja.h`](../src/jinja.h)) runs the checkpoint's `chat_template` instead. The 37 checkpoints surveyed have 25 different templates, and it [gives the reference's prompts for all of them](experiments.md#december-22-2026-running-a-checkpoints-own-chat-template). None uses includes, inheritance or recursion.

It replaces prompt rendering only, which is about 2,300 of the 6,000 lines in `src/chat*.c`. Reading replies (reasoning, tool calls) stays in C.

- It parses the template when the model opens. An unsupported construct is refused by name and line.
- Templates come with the download, so steps, nesting and memory are limited.
- It records which bytes came from messages, so text in a message can't act as a control token.
- New families use it from the start. An existing renderer is replaced only after both give the same prompts for every installed model, and as a separate decision.

### Tokenizers

The split rules come from the tokenizer file, and an unknown pattern is refused ([results](experiments.md#december-22-2026-split-rules-from-the-tokenizer-file)). No new ones are needed: Llama 3 splits text exactly as LFM3's file asks, gpt-oss as Glimmer's does, and Qwen3 as Ornith's does.

### Order

1. Tokenizer rules. Done.
2. The template interpreter, compared with jinja2 and with today's renderers. Done.
3. The shared decoder, with Qwen3. Done ([results](experiments.md#december-22-2026-qwen3-on-the-shared-decoder)).
4. Llama. This was the first test of the 12-file, 400-line target. Done ([results](experiments.md#december-23-2026-llama-on-the-shared-decoder)).
5. Text-only LFM3 and Ornith-1.5-9B. Open.
6. Gemma 4 E2B and E4B. Done for text ([results](experiments.md#december-23-2026-gemma-4-e2b-and-e4b)) and images ([results](experiments.md#pictures-for-every-gemma-4-size)). The 31B [runs from GGUF](experiments.md#the-other-gemma-4-sizes-from-gguf).
7. Qwen3.5-MoE. Done for [MLX, EXL3 and GGUF text](runtime.md#qwen-experts).
8. [GPT-OSS 20B](runtime.md#gpt-oss). Done for text with Harmony (without tools); 120B wired with SSD experts.
9. Qwen3-MoE. Done for [MLX, EXL3 and GGUF text](runtime.md#qwen-experts).

For `gpt_oss`, attention sinks, MXFP4 experts (on Metal 4.0) and the Harmony reply parser are implemented.

Every model PR reports:

- `make portable-test` and `make model-family-test`;
- output compared with an FP32 reference computed on the CPU from the same checkpoint;
- prompt and decode speed against mlx-lm, alternating fresh processes;
- a macOS 26.2 and Metal 4.0 path for every kernel;
- files and lines added, next to LFM3's.

### Checkpoints for testing

Steps 3 to 5 use these six from Hugging Face:

| Checkpoint | Size | Used for |
| --- | ---: | --- |
| `mlx-community/Qwen3-0.6B-4bit` | 0.35 GB | Reference comparison |
| `lmstudio-community/DeepSeek-R1-0528-Qwen3-8B-MLX-4bit` | 4.62 GB | YaRN, a template that isn't Qwen's, speed |
| `mlx-community/Llama-3.2-1B-Instruct-4bit` | 0.71 GB | Reference comparison, 64-wide heads |
| `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` | 4.53 GB | Speed |
| `LiquidAI/LFM3-1.7B-MLX-4bit` | 0.99 GB | Text-only LFM3 |
| `ornith-ai/Ornith-1.5-9B-MLX-4bit` | 5.06 GB | Ornith and its template |

The text encoder of FLUX.2 klein is a complete Qwen3-4B in BF16. Where that model is installed, the decoder's first comparison needs no download.

Gemma 4 E2B (3.6 GB) and E4B (6.9 GB) came later. The remaining steps ask again: Gemma 4 31B (18.4 GB), Qwen3.6-35B (20.4 GB), gpt-oss 20B (12.1 GB) and Qwen3-Coder-30B (17.2 GB).
