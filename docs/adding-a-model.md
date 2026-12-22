# Adding a model

Quench recognises a checkpoint by the `model_type` (and `text_config.model_type`) in its `config.json`. Each recognised value belongs to one **model family**, listed in [`src/model_family.c`](../src/model_family.c). A family has one engine, one chat protocol, one tokenizer behaviour and one row of server defaults. Names match exactly, so a successor such as `qwen4_5_moe` or `gemma5` is reported as unsupported rather than run on an engine that was never validated on it.

## A new export of a supported family

A new size, quantization or fine-tune that keeps the same `model_type`, tensor names and tokenizer needs no code. Point `quench-generate` or `quench-server` at the directory. The family's config parser validates tensor shapes, dtypes and quantization overrides when the engine opens, and reports the first mismatch.

How far a checkpoint may differ in size depends on the family's kernels. For Qwen4, the layer count and the order of layer kinds are read from the config and every other size is fixed; [Qwen4 dimensions](qwen4-dimensions.md) lists each setting, the kernels that fix it and the message a different value gets.

A Mistral consolidated checkpoint (`params.json`, `consolidated.safetensors.index.json`, `tekken.json`, no `config.json`) has no `model_type`. `qd_load_model_config` falls back to `params.json`, and `qd_consolidated_model_type` derives the type as vLLM does (`mistral_large5` for a hybrid pattern with a `gdp` block). Only family rows marked `consolidated` match that derived type, so no `config.json` can claim them. See [NemoChonk](nemochonk.md#detection). A checkpoint Quench converted for its own kernels is recognised by a metadata file of its own (NemoChonk's `quench_nemochonk.json`): `src/checkpoint.c` reads it with the family's names, and the family's checker derives the expected tensors from the original list rather than keeping a second list.

If the export renames its `model_type` but is otherwise identical, add the name to that family's `MATCHES(...)` list in `src/model_family.c` and to the detection cases in `tests/model_family_test.c`.

## A new family

A new architecture needs its own engine. Registration is one row per layer, and `make model-family-test` fails until every layer has its row.

1. **Registry.** Add a `QD_ARCH_*` value before `QD_ARCH_COUNT` in [`src/model_family.h`](../src/model_family.h) and a row in `k_families` (`src/model_family.c`): name, display name, `model_type` matches, capabilities (`QD_CAP_*`) and tokenizer quirks (`QD_TOK_*`). Capabilities are declared only here; the server's `/v1/models` list, policy checks and generator defaults all read them.
2. **Engine.** Write the adapter (`src/<family>.c`, config parser, Metal kernels) exposing a `qd_adapter_ops` ([`src/adapter.h`](../src/adapter.h)), and add it to `k_adapters` in [`src/adapter.c`](../src/adapter.c). Include [`src/stage_device.h`](../src/stage_device.h), [`src/graph_ir.h`](../src/graph_ir.h) and [`src/weights_bind.h`](../src/weights_bind.h) rather than declaring `stage_*` or binding prototypes by hand, and submit graphs through `qd_graph_cache` ([`src/graph_cache.h`](../src/graph_cache.h)) as Gemma 4 and Nemotron-H do: it records each graph shape once, plans its barriers once and patches only changed parameters on replay. Keep pure-C parts (config, parking) free of Metal so they get CPU tests. Take graph scratch from the shared pool ([`src/scratch_pool.h`](../src/scratch_pool.h)) with a backend that calls `stage_buffer`, as Nemotron-H, Qwen3.5 and Inkling-2 do; its two parameters keep those adapters' earlier failure handling, and a new adapter should copy Nemotron-H's (`lowest_handle = 1`, so a zero handle fails the request). Build the whole chunk's graph once when the engine opens, before any other, as `nh_graph_prime` does, and make the planner do the same: later graphs then run in its buffers and the pool stays at one chunk's working set.
3. **Build.** Add `mk/<family>.mk` appending to `ENGINE_SOURCES` and `STAGE_AIR`, plus CPU test goals, and list GPU-free goals in [`mk/cpu-goals`](../mk/cpu-goals). Add every source, header, fragment and test the portable suite compiles to [`mk/portable-files`](../mk/portable-files) (Apple-only code behind `#ifdef __APPLE__`); `tests/manifest_lint_test.py` in `make portable-test` fails on a missing entry, include-guard drift or a signature mismatch.
4. **Chat.** Add `src/chat_<family>.c` with a `qc_chat_ops` (render, stop IDs, reasoning close ID, streaming parser) and its row in `k_chat_ops` ([`src/chat.c`](../src/chat.c)); add the source to `CHAT_SOURCES` in the Makefile. Check it against the model's `chat_template.jinja` with a reference test like `tests/gemma4_chat_test.py`.
5. **Tokenizer.** Hugging Face ByteLevel BPE (`tokenizer.json`) works without changes, and so does Mistral's `tekken.json` with the pre-tokenizer pattern [NemoChonk](nemochonk.md#tokenizer-srctokenizer_tekkenc) uses (another pattern is refused). A different pretokenizer or merge rule gets a `QD_TOK_*` flag handled in `src/tokenizer.c`/`src/tokenizer_hf.c`.
6. **Server and generator defaults.** Add a row to [`src/provider_policy.c`](../src/provider_policy.c): prefill chunk, default context, draft defaults (`auto_drafts`, MTP depth, copy gram), sampling defaults per thinking mode, reasoning and tool protocol flags, and `media_kind`.
7. **Media (optional).** Image, audio or video input needs a connector row in [`src/vision_adapter.c`](../src/vision_adapter.c) that matches the vision config and verifies the weights.
8. **Memory plan.** Add `src/plan_<family>.c` mirroring the adapter's allocations (graph scratch by running the adapter's own builder) and its row in `k_planners` ([`src/model_plan.c`](../src/model_plan.c)), so `build/quench check` can say whether and with how much context the model runs. Calibrate it with `build/plan_probe` as [memory planning](memory-planning.md#adding-a-familys-planner) describes.

A checkpoint that reuses a family's tokenizer and chat format but runs on its own engine (Fish Audio's `fish_omni` uses Qwen3.5's) goes in `k_chat_aliases` instead of the family table.
9. **Docs tables.** Add a `[<name>]` entry to [`docs/data/families.toml`](data/families.toml), then run `python3.15 tools/docs_tables.py` to put the family in the tables of the README, AGENTS.md and [the runtime guide](runtime.md#chat--llm-adapters). By hand, add its checkpoints and its provider row to the runtime guide. `make docs-tables-test` fails until this is done.

## What fails, and how

- An unrecognised `config.json` fails at open with the `model_type`, the declared `architectures` and the supported families. `build/quench check` also names the closest supported family and whether the weights would fit.
- A recognised family with no engine in this build fails with "this build has no ... engine".
- A tokenizer whose `config.json` names no family (text encoders, ASR) still encodes and decodes, but chat refuses it, and the server refuses a model whose tokenizer speaks a different family's protocol.

Before claiming support, follow [benchmark acceptance](benchmarks.md) and record the checks in the family's guide, as [Gemma 4](google-models.md#adapter-integration) does.
