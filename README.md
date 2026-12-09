# Quench

Quench is a native LLM inference engine for Apple Silicon. This repository contains the model inspector, the native engine (C and Metal) for a fixed-token Qwen4 request, and the design for a standalone runtime. The engine opens a local checkpoint. The design also covers inspecting a Hugging Face model before download, estimating the context that fits, and selecting GPU kernels by hardware capability. [Runtime design and hardware scope](docs/runtime.md)

The engine generates greedy completions from fixed token IDs for **`TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp`** on a **48 GiB M5 Max**. `build/quench-generate` serves a request from token IDs to token IDs with no Python in the process; C runs the prefill, decode and MTP loops, the native library reads file-backed PLE rows concurrently, and Metal executes the model and optional MTP head. Python is used only for tests and tooling. The C executable inspects the checkpoint. Prompts are prefilled in chunks of up to 2,048 tokens: the first ID for a 4,100-token prompt arrives in about 1.2 s. Decoding with depth-2 MTP runs at about 190 tokens/s on short prompts. `build/quench-server` puts the engine behind an OpenAI-compatible chat API: a C tokenizer and chat renderer matched against the checkpoint's own, streamed reasoning and text, Qwen4 tool calls, and prefix reuse across turns. Decoding is greedy and one request runs at a time. [Current implementation, results and experiments](docs/current-status.md) · [Run fixed-token generation](docs/fixed-token-generation.md) · [Chat server](docs/server.md)

In earlier matched decode tests against oMLX pinned at `9f86abb`, run while Python still orchestrated decoding, the opt-in depth-2 batched MTP and 32,768-ID draft shortlist ran coding at **157.88 vs 154.21 tokens/s** for 64 outputs; oMLX led on reasoning and on both tested 256-output tasks. All IDs matched in those pairs. The native C loops have since raised those prompts to about 190 tokens/s, but they have not been compared against oMLX again. Accuracy is judged against oMLX's own variation across chunk sizes. The full 64K tool-request gate, broader correctness and comparable memory measurements remain open. These are fixed-token tests, not server throughput. [Conditions and complete results](docs/current-status.md#matched-decode-results)

The repository retains the earlier stage-by-stage experiments and design as historical context. [Kernel and loading experiments](docs/speed-experiments.md) · [64K oMLX reference](docs/prefill-request-timing.md) · [Build and reference paths](docs/step2-handoff.md#reproduce-on-dereks-m5-max)

## Inspect a local checkpoint

Build on macOS with Apple Clang, Make, pkg-config and Jansson (Homebrew packages `pkgconf` and `jansson`). From the repository root:

```sh
make
build/quench inspect "$HOME/.omlx/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"
make test PYTHON=python3.15
```

The inspector reads the index and shard headers, validates tensor shapes and byte ranges, and reports exact payload bytes for the backbone, MTP, offloaded embedding table, and vision encoder. It supports the first checkpoint’s BF16, U32, and I64 storage types. Runtime memory admission also needs KV, scratch and staging measurements. The [offline reference capture](docs/benchmarks.md#capture-reference-inputs) produces the tokenizer fixtures and full shard identities used to anchor later comparisons.

## Engineering plan

| Document | What it covers |
| --- | --- |
| [Runtime and model compatibility](docs/runtime.md) | Native execution, Metal 4 / M1–M6+ capability dispatch, Phase 1 vs. Phase 2 scope, host dependencies, and memory planning across Mac sizes. |
| [Qwen4 adapter and memory budget](docs/qwen4.md) | Exact first checkpoint, tokenizer, mixed precision, hybrid state rollback, SSD-backed embeddings, MTP, and the Q6 fit estimate. |
| [Benchmarks and acceptance](docs/benchmarks.md) | Measured oMLX baselines, Step 0 profiling, the chunked Metal 4 kernel gate, per-layer fixtures, correctness checks, and acceptance criteria. |

## Implementation order

This is the original roadmap, with current progress summarized above and in [current status](docs/current-status.md). Some proposed techniques were tested and rejected; do not read every item as implemented or still recommended.

Development is split into **Phase 1 (Steps 0–5)**—a vertical local Qwen4 prototype without Hub HTTP, online quantization, multi-slot serving, or premature adapter abstractions—and **Phase 2 (Step 6)** for generalization and broader hardware.

0. **Baselines and fixtures.** Re-baseline against **current oMLX (`v0.8.6rc1` or newer)** on the M5 Max (not only the older December 6 local build, and optionally record **Splash 1.7.8+** as a second native reference point), capturing the [missing baselines](docs/benchmarks.md#baselines-still-to-measure)—64K stage shares, prefill chunk size, non-GPU breakdown, fastest comparison arm, decode profile (base, built-in MTP, and DFlash2), multi-turn follow-up reuse, model load, and thermal-controlled repeats—and record the [per-layer and kernel-gate fixtures](docs/benchmarks.md#per-layer-activation-fixtures). Pin the reference revision and benchmark inputs before timing either arm.
1. **Minimal checkpoint loader.** Dry-run the memory plan, validate the shard index and byte ranges, then load the installed oQ4 backbone in bounded `F_NOCACHE` staging buffers. Check source immutability and quantization metadata. Apply page alignment to mappings and no-copy Metal buffers. The checkpoint stores tensors at arbitrary offsets within each shard.
2. **Kernel gate.** Time oQ4 routed experts, Gated DeltaNet, sparse attention, and hyper-connections against current oMLX on matched inputs and chunk sizes. Use the [predeclared thresholds and stop rule](docs/benchmarks.md#kernel-gate) to decide whether to build the forward pass. Run the 6-bit expert comparison in Step 5 using oQ6 samples.
3. **Base forward pass and speculative decoding (done, native).** `build/quench-generate` runs base generation and the installed MTP head (depths 1–3) in C and Metal, with prefill chunks of up to 2,048 rows and sparse attention to position 65,536. The C graphs match the Python test reference in `tests/reference/` bit for bit, and long-prompt accuracy against pinned oMLX is within oMLX's own variation. Without `--mtp`, requests for 32 or more IDs use the fastest measured configuration: depth-2 MTP with batched verification, the 32,768-ID draft vocabulary and copied drafts. `--mtp 0` decodes plainly, and `--mtp N` leaves every option to the caller, with single-row verification. Full-request 64K latency remains open. [Fixed-token generation](docs/fixed-token-generation.md)
4. **Tokenizer, parsers, and sampling (tokenizer, chat protocol, tool-call parser and an OpenAI-compatible server done: [chat server](docs/server.md); sampling not started).** Implement `tiktoken`, Unicode pre-tokenization, cached-prefix re-tokenization bypass, chat templates, `qwen4` reasoning and tool-call parsers (`reasoning_effort`, plus optional `--strict-thinking` EOS masking), and creator-recommended sampling defaults (including `presence_penalty`). Verify exact token IDs against the reference fixtures for plain text, multi-turn chat, and a tool call.
5. **Memory bounds, SSD I/O, residency, prefix caching, and oQ6.** Bound wired Metal memory and total physical footprint during loading, prompt processing, and generation—using committed Metal 4 residency sets scoped to the command buffer and held through GPU completion, respecting macOS’s 5-second event-wait watchdog, running at interactive QoS with awake-clock timeouts, and offering both periodic idle residency refresh and optional idle weight release. Add host-side n-gram hashing, coalesced parallel `pread` + `mincore()` eviction recovery, `MADV_WILLNEED` decode batching, optional interleaved `F_NOCACHE` row packing with a Zipfian LRU, full reply-state folding (GDN + PLE + QSA pending keys) with sparse SSD checkpointing, two-form QSA KV extents (Full vs. Index-only) with SSD KV spill + compaction, and Qwen4’s QAT 4-bit KV + FP8 indexer cache tier. Compare short, 8K, 64K, and multi-turn workloads on the M5 Max, then validate the 6-bit expert kernels against [matched oQ6 fixtures](docs/benchmarks.md#kernel-gate) and run the matching published oQ6 through the same path and measure quality, wired/physical footprint, swap activity, and latency.
6. **Phase 2: Generalization and broader hardware.** Extract and validate the architecture adapter interface with a second model and tokenizer (such as Llama 3.2), consulting its creator docs and official serving recipes up front. Add Hub remote inspection, the FP16/BF16 importer/quantizer, and local streaming API. Add the M1–M4 `simdgroup_matrix` compute fallback and validate across M1–M6, future Apple M chips, smaller Macs, and larger workstations as hardware becomes available. Physical memory, Metal limits, model layout, and user workload determine the supported range.

## Naming and public release

The engine is named **Quench**, for the fast cooling step that hardens metal. The private working repository is `DeeStiz/quench`.

For a public release, settle the software license, record dependency and model provenance, publish reproducible benchmark fixtures with redistribution rights, and document the combinations of checkpoint, quantization, and hardware actually tested. Model files come from their original publishers. Changing the repository’s visibility is a separate release decision.
