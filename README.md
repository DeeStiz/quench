# Native LLM inference on Apple Silicon

This repository holds the design for a local model runner. A user supplies a Hugging Face model ID or an existing checkpoint directory. Before downloading weights, the runner reports compatibility, download and disk requirements, and the context it expects to fit on that Mac. The engine uses C23 on the host, Objective-C at the Metal boundary, and Metal Shading Language for GPU compute.

The first deliverable is a native text completion from the existing **`TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp`** checkpoint on a **48 GiB M5 Max**. The matching oQ6 checkpoint is the next memory target. Both use the same model adapter. Engine implementation and native benchmarks are future work. The only code so far is [`include/stdbit.h`](include/stdbit.h) and its test. [First checkpoint](https://huggingface.co/TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp)

## Engineering plan

| Document | What it covers |
| --- | --- |
| [Runtime and model compatibility](docs/runtime.md) | Native execution, architecture adapters, Hugging Face imports, and memory planning from small Macs to large workstations. |
| [Qwen4 adapter and memory budget](docs/qwen4.md) | Exact first checkpoint, tokenizer, mixed precision, SSD-backed embeddings, MTP, and the Q6 fit estimate. |
| [Benchmarks and acceptance](docs/benchmarks.md) | Measured oMLX baselines, the kernel gate, per-layer fixtures, correctness checks, and the proposed 12-second time-to-first-token target. |

## Implementation order

1. Open the installed Q4 in place. Verify tensor inventory, quantization layouts, and token IDs for plain text, multi-turn chat, and a tool call.
2. Pass the [kernel gate](docs/benchmarks.md#kernel-gate) before building the rest of the engine. Write custom Metal kernels for routed experts, Gated DeltaNet, and sparse attention at the checkpoint’s shapes. Time them against oMLX’s kernels on the same tensors.
3. Generate text through the C/Metal engine. Match the reference layer by layer with base decoding first, using the [per-layer fixtures](docs/benchmarks.md#per-layer-activation-fixtures), then enable the checkpoint’s multi-token prediction (MTP) head and verify accepted and rejected drafts.
4. Bound memory during loading, prompt processing, and generation. Compare short, 8K, and 64K workloads on the M5 Max and profile the first GPU bottleneck.
5. Run the matching published oQ6 through the same adapter. Measure quality, peak physical footprint, swap activity, and latency. Choose the available context and concurrency from those measurements.
6. Add a second architecture and tokenizer, such as Llama 3.2, to exercise the adapter interface. Validate smaller machines and larger configurations as hardware becomes available. Physical memory, Metal limits, model layout, and user workload determine the supported range.

## Naming and public release

`mac-inference-plan` is the private working repository. **Weightmill** suggests an engine for model weights, **Commonmill** reflects the aim of running models on an everyday Mac, **Weightspan** refers to the range of model and memory sizes, and **Pocketcrane** evokes a small machine carrying a large load.

For a public release, settle the project name and software license, record dependency and model provenance, publish reproducible benchmark fixtures with redistribution rights, and document the combinations of checkpoint, quantization, and hardware actually tested. Model files come from their original publishers. Changing the repository’s visibility is a separate release decision.
