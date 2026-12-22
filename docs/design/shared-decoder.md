# Shared decoder design

Proposed December 22, 2026. Nothing on this page is built yet.

Adding LFM3 changed 74 files and added 4,672 lines. Its engine loop, config reader, graph and memory planner alone are 1,537 lines, and much of that repeats what other families already have. Seven adapters carry 3,537 lines of loop code between them. Their code for pausing a turn is 73–100% the same text, and their code for copied drafts 97–99%.

This page proposes one loop, one graph builder and one planner for models made of ordinary attention and feed-forward layers. A new family is then a short description and a few table rows. The target is at most 12 files and 400 added lines for a family that needs no new kernel.

## Open questions

| | Question | Recommendation |
| --- | --- | --- |
| 1 | Which models use the shared decoder? | Qwen3, Llama, gpt-oss and Qwen3-MoE. Qwen3.5-MoE and Gemma 4 E2B/E4B extend the adapters that already run most of their layers |
| 2 | Should new families render prompts with the checkpoint's own template? | Yes, through a small Jinja interpreter in C, once its output matches the reference |
| 3 | May Gemma 4 E2B and E4B go before Qwen3.5-MoE? | Yes. They fit 16 GB Macs, E4B has the highest download count here, and Qwen3.5-MoE has to wait for the Qwen3.5 decode work |
| 4 | Which checkpoints may be downloaded for testing? | The six [listed below](#checkpoints-for-testing), 16.3 GB in all |

## Where each family goes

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

The alternative for question 1 is to put every model on the shared decoder. That would mean building Qwen3.5's GatedDeltaNet a second time, and Gemma 4's extra norms, logit cap and 256- and 512-wide attention.

## The shared decoder

| File | What it does | Starts from |
| --- | --- | --- |
| `src/decoder_families.c` | One description per family | New |
| `src/decoder_config.c` | Reads the config, checks every tensor, lists the layers | [`src/dense_gqa_config.c`](../../src/dense_gqa_config.c) |
| `src/decoder_graph.c` | Builds the graph, without Metal | [`src/dense_gqa_graph.c`](../../src/dense_gqa_graph.c), [`src/lfm3_graph.c`](../../src/lfm3_graph.c) |
| `src/decoder.c` | The engine loop | About 600 lines of [`src/lfm3.c`](../../src/lfm3.c) |
| `src/plan_decoder.c` | Memory plan for `quench check` | [`src/plan_lfm3.c`](../../src/plan_lfm3.c) |
| `src/decoder.metal` | RoPE from a table, attention for 64- and 128-wide heads | [`src/muse_glimmer.metal`](../../src/muse_glimmer.metal) |

The `dense_gqa` files are absorbed and their tests kept. Nothing else uses them.

### Config

A family's description gives its config keys, defaults, tensor names and the settings it refuses. When a model opens, this becomes a list of layers. Each layer states its attention (full or sliding), head counts, norms, biases and RoPE table, and its feed-forward (dense or experts, with an activation).

Bit widths and group sizes come from the stored tensor shapes, so exports that mix 4-bit and 8-bit tensors need no special list. An unsupported setting that would change the output is refused by name.

### Graph

The builder makes no Metal calls, so the planner can run the same code to count memory. It emits the `qd_op` records of [`src/graph_ir.h`](../../src/graph_ir.h) instead of `dense_gqa`'s private list. Saved graphs and barrier planning then work as they do for other families.

- **RoPE.** The CPU computes a table of frequencies for the plain, `llama3` and YaRN variants, and one kernel reads it. The tables can be tested without a GPU.
- **Sliding windows.** The cache is a ring holding the window plus one prompt chunk, as in LFM3, so rejected drafts need no undo.
- **Head width.** The fast attention kernels that LFM3 and Glimmer share only take 128-wide heads. Llama 3.2 1B and gpt-oss use 64, so the new kernels cover both. Qwen3.5's `q35_attention` also takes 64, but it has a different cache layout and no prompt version below 256. Tests use it as a cross-check.
- **Experts.** One builder for expert layers serves this decoder and the Qwen3.5 adapter. It uses Gemma 4's kernels, which take any expert size up to 256 experts, plus one new kernel for short batches with SiLU.
- **Activations.** SwiGLU, and gpt-oss's clamped form of it. GeGLU has a value in the layer description, but no planned family on this decoder uses it, so its kernels wait.
- **F16 scales.** Llama's MLX exports store scales, biases and norms in F16, and the kernels read BF16. The plan is to convert them while loading. In a simulation of a million weights this moved a 4-bit weight by at most 0.09 of a quantization step, where quantizing moves it by up to 0.5. Llama 3.2 1B against its FP32 reference is the check on a real file.

### Engine loop

The loop is copied out of LFM3's, the newest and most general one. It has four hooks: build a graph, describe the saved state, propose drafts, and list blocked tokens. It covers prompt chunks, decode with the next step already queued, copied drafts, reuse of earlier prompts, parking, and pausing a turn for another request. The cache is BF16. Prompt caches on disk are left out at first.

Existing adapters stay as they are. This adds one more copy of the loop now, and later families add none. LFM3 could move onto it and lose about 600 lines, but that is a separate decision.

**Speed.** LFM3 decodes its 4-bit 2B model at 255–267 tokens per second on an M5 Max with this loop, without drafts. That has not been compared with mlx-lm, so the Qwen3 PR will give the first such number. Where general kernels cost a family too much, its description can name a fused one. LFM3's own fused kernel, with regrouped projections, cut a step from 4.23 to 3.87 ms.

### Registry

Every family keeps its own `qd_arch`, so chat, tokenizer, server defaults and `quench list` still work per family. A row in [`src/model_family.c`](../../src/model_family.c) gains two optional fields:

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

## Prompt templates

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

## Tokenizers

No new split rules are needed. Llama 3 splits text exactly as LFM3's tokenizer file asks, gpt-oss as Glimmer's does, and Qwen3 uses a pattern Quench already has. The rules do have to come from the file, though. Today a tokenizer without NFC normalization gets the o200k rules (or Nemotron-H's) whatever its file says.

That is wrong for LFM3: 38 of 5,327 lines from this repository get different tokens from the reference, and `JavaScript` becomes two. Inkling-2 gets 2 of 5,363 lines wrong because Quench ignores its `ignore_merges` setting. One PR fixes both and refuses unknown patterns. It follows the pending change to `src/tokenizer_hf.c`.

## Order

1. Tokenizer rules.
2. The template interpreter, compared with jinja2 and with today's renderers.
3. The shared decoder, with Qwen3.
4. Llama. This is the first test of the 12-file, 400-line target.
5. Text-only LFM3 and Ornith-1.5-9B.
6. Gemma 4 E2B and E4B, with a run of the 31B on real weights.
7. Qwen3.5-MoE, after the Qwen3.5 decode work has merged.
8. gpt-oss 20B.
9. Qwen3-MoE.

The first three touch different files and can run side by side. gpt-oss gets a larger budget, about 1,500 lines, for three things no other family here has:

- **Attention sinks.** Each head has a learned score (`self_attn.sinks`) that joins the softmax with no value behind it.
- **MXFP4 experts.** They run on Metal 4.0 first. Metal 4.1 can multiply them directly, but only once each row is padded from 1,440 to 1,536 bytes. That means copying about 9.6 GB, at load or in a converted file. Measured load times decide which.
- **Replies in Harmony format,** which need their own parser.

Every model PR reports:

- `make portable-test` and `make model-family-test`;
- output compared with an FP32 reference computed on the CPU from the same checkpoint;
- prompt and decode speed against mlx-lm, alternating fresh processes;
- a macOS 26.2 and Metal 4.0 path for every kernel;
- files and lines added, next to LFM3's.

## Checkpoints for testing

Steps 3 to 5 need these six from Hugging Face:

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
