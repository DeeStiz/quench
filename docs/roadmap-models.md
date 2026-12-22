# Roadmap Model and Format Specifications

What each format or model needs before Quench can run it, from Hugging Face configs read on December 20, 2026. [Next](current-status.md#next) has the order of work. Nothing here is registered in `src/model_family.c` or supported until a Metal adapter passes parity checks on a real Mac.

## Formats and dense models

### GGUF v2/v3 follow-on (after PR [#303](https://github.com/DeeStiz/quench/commit/f0bc5abc6bf28246f91978c452594c221b7e64ad))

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

Muse Glimmer [runs these files](muse-glimmer.md#mlx-affine-checkpoints) since December 22, 2026, and [Gemma 4](google-models.md#weight-formats) does too. To add them to another adapter:
- Keep one `qd_affine` record per matrix instead of a single `(bits, group_size)` pair. `qd_affine_parse` in [`src/affine_format.h`](../src/affine_format.h) reads `quantization.<module>`, and `qd_affine_words` and `qd_affine_groups` give the shapes to check the tensors against.
- Take the dispatch from `qd_affine_project`. It covers 4, 5, 6 and 8 bits in groups of 64 with BF16 or F16 scales. Groups of 32 and 128 and 3-bit codes are still refused. Above eight rows its kernels round differently from the row kernels, so use `qd_affine_rows` where a row must get the same bits as when it runs alone.
- Copy tables on the CPU with `qd_affine_load` ([`src/affine_load.h`](../src/affine_load.h)), as Gemma's image and audio projections do.
- Check logits against FP32 and greedy IDs against `mlx_lm`, as [`tests/affine_oracle.py`](../tests/affine_oracle.py) does for Gemma 4. Without a file in a format, its `widen` command makes one from a 4-bit file with the same weights.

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

The config parser and tensor manifest ([`src/dense_gqa_config.c`](../src/dense_gqa_config.c)) and the Metal-free graph builder ([`src/dense_gqa_graph.c`](../src/dense_gqa_graph.c)) are in place and tested. The [shared decoder](#shared-decoder-for-standard-language-models) plan covers what is left.

## Larger models and other Macs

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

## Shared decoder for standard language models

Agreed December 22, 2026. Nothing in this section is built yet.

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
| `qwen3` | Shared decoder | YaRN RoPE scaling, which the most popular build (DeepSeek-R1-0528-Qwen3-8B) needs | 177,000 |
| `llama` | Shared decoder | `llama3` RoPE scaling, F16 scales, 64-wide heads in the 1B | 328,000 |
| `gpt_oss` 20B | Shared decoder | MXFP4 experts, attention sinks, biases, YaRN RoPE scaling, a reply parser | 164,000 |
| `qwen3_moe` | Shared decoder | Expert layers: 8 of 128 experts per token | 71,000 |
| `qwen3_5_moe` | `qwen35` adapter | Expert layers. Its attention, GatedDeltaNet and tokenizer are ones the adapter has | 255,000 |
| Gemma 4 E2B, E4B | `gemma4` adapter | Layers that reuse an earlier layer's keys and values, a small extra input per layer, a double-width feed-forward in E2B | 1,220,000 |
| Text-only LFM3 | `lfm3` adapter | Accepting a config without `text_config` | 8,000 |
| Ornith-1.5-9B | `qwen35` adapter | Its own prompt template | 303,000 |
| Gemma 4 31B | `gemma4` adapter | Nothing found so far | 131,000 |

`quench check` already accepts Ornith-1.5-9B and Gemma 4 31B. That was tested on their configs and tensor headers only, so both still need a run on real weights.

The alternative was to put every model on the shared decoder. That would have meant building Qwen3.5's GatedDeltaNet a second time, and Gemma 4's extra norms, logit cap and 256- and 512-wide attention.

### How it works

| File | What it does | Starts from |
| --- | --- | --- |
| `src/decoder_families.c` | One description per family | New |
| `src/decoder_config.c` | Reads the config, checks every tensor, lists the layers | [`src/dense_gqa_config.c`](../src/dense_gqa_config.c) |
| `src/decoder_graph.c` | Builds the graph, without Metal | [`src/dense_gqa_graph.c`](../src/dense_gqa_graph.c), [`src/lfm3_graph.c`](../src/lfm3_graph.c) |
| `src/decoder.c` | The engine loop | About 600 lines of [`src/lfm3.c`](../src/lfm3.c) |
| `src/plan_decoder.c` | Memory plan for `quench check` | [`src/plan_lfm3.c`](../src/plan_lfm3.c) |
| `src/decoder.metal` | RoPE from a table, attention for 64- and 128-wide heads | [`src/muse_glimmer.metal`](../src/muse_glimmer.metal), the new Qwen3.5 decode kernels |

The `dense_gqa` files are absorbed and their tests kept. Nothing else uses them.

#### Config

A family's description gives its config keys, defaults, tensor names and the settings it refuses. When a model opens, this becomes a list of layers. Each layer states its attention (full or sliding), head counts, norms, biases and RoPE table, and its feed-forward (dense or experts, with an activation).

Weight formats come from [`src/affine_format.h`](../src/affine_format.h). It knows no model family and reads 4, 5, 6 and 8-bit weights in groups of 64, mixed within one file, with BF16 or F16 scales. The decoder uses it instead of adding another format reader.

An unsupported setting that would change the output is refused by name.

#### Graph

The builder makes no Metal calls, so the planner can run the same code to count memory. It emits the `qd_op` records of [`src/graph_ir.h`](../src/graph_ir.h) instead of `dense_gqa`'s private list. Saved graphs and barrier planning then work as they do for other families.

- **RoPE.** The CPU computes a table of frequencies for the plain, `llama3` and YaRN variants, and one kernel reads it. The tables can be tested without a GPU.
- **Sliding windows.** The cache is a ring holding the window plus one prompt chunk, as in LFM3, so rejected drafts need no undo.
- **Attention.** The fast kernels in the tree take 128-wide heads (Glimmer, LFM3) or 256-wide ones (Qwen3.5). Llama 3.2 1B and gpt-oss need 64, so the decoder brings its own for 64 and 128, with 2, 3, 4 or 8 query heads per key/value head. `q35_attention` takes any width up to 256 in steps of 32, but runs a slower loop below 256. Tests use it as a cross-check.
- **Experts.** One builder for expert layers serves this decoder and the Qwen3.5 adapter. It uses Gemma 4's kernels, which take up to 256 experts of any width divisible by 64. New are a SiLU kernel for short batches and routing without Gemma's per-expert scale.
- **Activations.** SwiGLU, and gpt-oss's clamped form of it. GeGLU has a value in the layer description, but no planned family on this decoder uses it, so its kernels wait.
- **F16 scales.** Llama's MLX exports store scales, biases and norms in F16. The shared weight formats handle that, but the Qwen3.5 decode kernels read only BF16. The Llama PR either gives those kernels an F16 form or converts while loading. In a simulation of a million weights, converting moved a 4-bit weight by at most 0.09 of a quantization step, where quantizing moves it by up to 0.5. Llama 3.2 1B against its FP32 reference is the check on a real file.

#### Engine loop

The loop is copied out of LFM3's, the newest and most general one. It has four hooks: build a graph, describe the saved state, propose drafts, and list blocked tokens. It covers prompt chunks, decode with the next step already queued, copied drafts, reuse of earlier prompts, parking, and pausing a turn for another request. The cache is BF16. Prompt caches on disk are left out at first.

Existing adapters stay as they are. This adds one more copy of the loop now, and later families add none. LFM3 could move onto it and lose about 600 lines, but that is a separate decision.

#### Speed

This is the main risk. Quench decodes slower than mlx-lm on all three dense models that both engines [ran on December 22](experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt):

| 4-bit checkpoint | Quench, tokens/s | mlx-lm, tokens/s |
| --- | ---: | ---: |
| Qwen3.5 4B | 124.4 | 148.1 |
| Qwen3.8 27B | 19.9 | 27.7 |
| Gemma 4 12B | 38.8 | 48.8 |

Qwen3 and Llama are dense too, so on today's kernels they would probably start with a similar gap. The Qwen3.5 decode work, still in progress, adds kernels that run the norm, the activation and the residual add inside the projection. An early version came close to mlx-lm on both Qwen models, though those numbers aren't in the repository yet. Its projection kernels aren't limited to Qwen3.5's layer sizes, so the shared decoder builds its decode step on them and merges after that work. Its own attention kernels follow the same approach.

That should bring plain decoding about level with mlx-lm, not ahead of it. Drafts can go further when a reply repeats its prompt: in the same test, copied drafts took Gemma 4 12B from 38.8 to 116.6 tokens/s.

Gemma 4 E2B and E4B run on the Gemma adapter, so they would probably start with a gap like the 12B's until its decode gets the same treatment.

#### Registry

Every family keeps its own `qd_arch`, so chat, tokenizer, server defaults and `quench list` still work per family. A row in [`src/model_family.c`](../src/model_family.c) gains two optional fields:

```c
{
    .arch = QD_ARCH_QWEN3,
    .name = "qwen3",
    .display_name = "Qwen3",
    MATCHES({"qwen3", NULL}),
    .engine = QD_ENGINE_DECODER,                // default: the family's own adapter
    .architectures = NAMES("Qwen3ForCausalLM"), // default: any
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

A small interpreter would run the checkpoint's `chat_template` instead. The 31 checkpoints surveyed have 22 different templates. All of them parse with `if`, `for`, `set`, macros, about 20 filters and a few string methods. None uses includes, inheritance or recursion. The estimate is about 1,500 lines of C.

It replaces prompt rendering only, which is about 2,300 of the 6,000 lines in `src/chat*.c`. Reading replies (reasoning, tool calls) stays in C.

- It parses the template when the model opens. An unsupported construct is refused by name and line.
- Templates come with the download, so steps, nesting and output size are limited.
- It records which bytes came from messages, so text in a message can't act as a control token.
- New families use it from the start. An existing renderer is replaced only after both give the same prompts for every installed model, and as a separate decision.

### Tokenizers

No new split rules are needed. Llama 3 splits text exactly as LFM3's tokenizer file asks, gpt-oss as Glimmer's does, and Qwen3 uses a pattern Quench already has. The rules do have to come from the file, though. Today a byte-level tokenizer without NFC normalization gets the o200k rules (or Nemotron-H's) whatever its file says.

That is wrong for LFM3: 38 of 5,327 lines from this repository get different tokens from the reference, and `JavaScript` becomes two. Inkling-2 gets 2 of 5,363 lines wrong because Quench ignores its `ignore_merges` setting. One PR fixes both and refuses unknown patterns. It follows the pending change to `src/tokenizer_hf.c`.

### Order

1. Tokenizer rules.
2. The template interpreter, compared with jinja2 and with today's renderers.
3. The shared decoder, with Qwen3. It merges after the Qwen3.5 decode kernels and the shared weight formats, because it uses both.
4. Llama. This is the first test of the 12-file, 400-line target.
5. Text-only LFM3 and Ornith-1.5-9B.
6. Gemma 4 E2B and E4B, with a run of the 31B on real weights.
7. Qwen3.5-MoE.
8. gpt-oss 20B.
9. Qwen3-MoE.

The first three touch different files and can run side by side. gpt-oss gets a larger budget, about 1,500 lines, for three things no other family here has:

- **Attention sinks,** described [above](#gpt_oss-20b-mlx-communitygpt-oss-20b-mxfp4-q8).
- **MXFP4 experts.** They run on Metal 4.0 first. Metal 4.1 can multiply them directly, but only once each row is padded from 1,440 to 1,536 bytes. That means copying about 9.6 GB, at load or in a converted file. Measured load times decide which.
- **Replies in Harmony format,** which need their own parser.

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

Later steps ask again: Gemma 4 31B (18.4 GB), E4B (6.9 GB), E2B (3.6 GB), Qwen3.6-35B (20.4 GB), gpt-oss 20B (12.1 GB) and Qwen3-Coder-30B (17.2 GB).
