# Quench

Quench is a native LLM inference engine for Apple Silicon. This repository holds its design and first implementation. A user supplies a Hugging Face model ID or an existing checkpoint directory. Before downloading weights, Quench reports compatibility, download and disk requirements, and the context it expects to fit on that Mac. The engine uses C23 on the host, Objective-C at the Metal boundary, and the latest Metal frameworks (Metal 4, Metal Performance Primitives, and Metal Shading Language) for GPU compute. Runtime capability queries target Apple M1–M6 today and remain open-ended for future Apple M-series chips.

The first deliverable is a native text completion from the existing **`TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp`** checkpoint on a **48 GiB M5 Max**. The matching oQ6 checkpoint is the next memory target. Both use the same model adapter. The native CLI currently inspects the on-disk tensor inventory. All 20 native Metal 4 stage cases pass the pinned oMLX numerical gate. The performance gate still holds the forward pass at Step 2. [Current kernel gate and M5 Max timings](docs/step2-parity.md) [First checkpoint](https://huggingface.co/TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp)

**Continuing Step 2?** The [Fable handoff](docs/step2-handoff.md) has the tested commands for this Mac, the saved runs, and the first projection experiment. The [row-reuse result](docs/projection-row-reuse.md) records that experiment, and the [staged projection kernel](docs/staged-projection.md) replaces it. [Submission overhead](docs/submission-overhead.md) measures the harness's per-submission cost, and [back-to-back timing](docs/back-to-back.md) compares the engines without idle gaps. [Dense attention](docs/dense-attention.md) covers the first-chunk attention kernel. [Fused index scoring](docs/fused-index-scoring.md) covers the block-selection chunks. [Chained layer timing](docs/chained-layers.md) times whole layers per submission and bounds the barrier cost.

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

Development is split into **Phase 1 (Steps 0–5)**—a vertical local Qwen4 prototype without Hub HTTP, online quantization, multi-slot serving, or premature adapter abstractions—and **Phase 2 (Step 6)** for generalization and broader hardware.

0. **Baselines and fixtures.** Re-baseline against **current oMLX (`v0.8.6rc1` or newer)** on the M5 Max (not only the older December 6 local build, and optionally record **Splash 1.7.8+** as a second native reference point), capturing the [missing baselines](docs/benchmarks.md#baselines-still-to-measure)—64K stage shares, prefill chunk size, non-GPU breakdown, fastest comparison arm, decode profile (base, built-in MTP, and DFlash2), multi-turn follow-up reuse, model load, and thermal-controlled repeats—and record the [per-layer and kernel-gate fixtures](docs/benchmarks.md#per-layer-activation-fixtures). Pin the reference revision and benchmark inputs before timing either arm.
1. **Minimal checkpoint loader.** Dry-run the memory plan, validate the shard index and byte ranges, then load the installed oQ4 backbone in bounded `F_NOCACHE` staging buffers. Check source immutability and quantization metadata. Apply page alignment to mappings and no-copy Metal buffers. The checkpoint stores tensors at arbitrary offsets within each shard.
2. **Kernel gate.** Time oQ4 routed experts, Gated DeltaNet, sparse attention, and hyper-connections against current oMLX on matched inputs and chunk sizes. Use the [predeclared thresholds and stop rule](docs/benchmarks.md#kernel-gate) to decide whether to build the forward pass. Run the 6-bit expert comparison in Step 5 using oQ6 samples.
3. **Base forward pass and speculative decoding.** The first executable milestone is one short base-only oQ4 completion from fixed token IDs. Require layer parity within the recorded tolerances, identical greedy tokens, and measurements of load time and peak process footprint. Keep this result as the reference for subsequent optimizations. Apply bit-identical decode fusions (folding residual combines into the next hyper-connection norm, folding hyper-connection `low` into down-projections, and overlapping PLE staging beside Layer 0). Then enable the checkpoint’s multi-token prediction (MTP) head—keeping rollback/padding metadata on the host, streaming token 0 before draft initialization, fusing top-k/top-p verification on GPU, keeping separate 8-row and 16-row tree-verify GDN kernels, and verifying accepted and rejected drafts with Gated DeltaNet recurrent-state and sparse-attention index rollback. After the installed head passes, compare the prior and refreshed oQ4e heads using the [December 7 MTP revisions](docs/qwen4.md#december-7-mtp-update). Also evaluate block-diffusion drafting (DFlash2 with `next_layer_mix` capture) as an optional speculative path.
4. **Tokenizer, parsers, and sampling.** Implement `tiktoken`, Unicode pre-tokenization, cached-prefix re-tokenization bypass, chat templates, `qwen4` reasoning and tool-call parsers (`reasoning_effort`, plus optional `--strict-thinking` EOS masking), and creator-recommended sampling defaults (including `presence_penalty`). Verify exact token IDs against the reference fixtures for plain text, multi-turn chat, and a tool call.
5. **Memory bounds, SSD I/O, residency, prefix caching, and oQ6.** Bound wired Metal memory and total physical footprint during loading, prompt processing, and generation—using committed Metal 4 residency sets scoped to the command buffer and held through GPU completion, respecting macOS’s 5-second event-wait watchdog, running at interactive QoS with awake-clock timeouts, and offering both periodic idle residency refresh and optional idle weight release. Add host-side n-gram hashing, coalesced parallel `pread` + `mincore()` eviction recovery, `MADV_WILLNEED` decode batching, optional interleaved `F_NOCACHE` row packing with a Zipfian LRU, full reply-state folding (GDN + PLE + QSA pending keys) with sparse SSD checkpointing, two-form QSA KV extents (Full vs. Index-only) with SSD KV spill + compaction, and Qwen4’s QAT 4-bit KV + FP8 indexer cache tier. Compare short, 8K, 64K, and multi-turn workloads on the M5 Max, then validate the 6-bit expert kernels against [matched oQ6 fixtures](docs/benchmarks.md#kernel-gate) and run the matching published oQ6 through the same path and measure quality, wired/physical footprint, swap activity, and latency.
6. **Phase 2: Generalization and broader hardware.** Extract and validate the architecture adapter interface with a second model and tokenizer (such as Llama 3.2), consulting its creator docs and official serving recipes up front. Add Hub remote inspection, the FP16/BF16 importer/quantizer, and local streaming API. Add the M1–M4 `simdgroup_matrix` compute fallback and validate across M1–M6, future Apple M chips, smaller Macs, and larger workstations as hardware becomes available. Physical memory, Metal limits, model layout, and user workload determine the supported range.

## Naming and public release

The engine is named **Quench**, for the fast cooling step that hardens metal. The private working repository is `DeeStiz/quench`.

For a public release, settle the software license, record dependency and model provenance, publish reproducible benchmark fixtures with redistribution rights, and document the combinations of checkpoint, quantization, and hardware actually tested. Model files come from their original publishers. Changing the repository’s visibility is a separate release decision.
