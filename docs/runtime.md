# Runtime and model compatibility

## Running a model

The proposed CLI and local streaming API share one engine. The CLI accepts a Hub ID or a local snapshot. An inspection command runs the same loader through memory planning and reports its findings. The command name below is illustrative.

```text
runner inspect MODEL --context 8192
runner run MODEL
```

1. **Resolve the input.** Pin a Hub request to a revision. Read the config, generation settings, tokenizer, chat format, shard index, and safetensors headers. Header range requests expose names, shapes, types, and offsets before downloading the payload. An existing directory follows the same path offline. [Safetensors metadata](https://huggingface.co/docs/safetensors/metadata_parsing) · [Checkpoint sharding](https://huggingface.co/docs/transformers/main/en/big_models)
2. **Check compatibility.** Select an adapter for the architecture and validate tensor names, shapes, quantization overrides, tokenizer, and requested features. Report the specific unsupported operation, encoding, or input modality when a match fails. A fine-tune that retains supported layouts can use its own Hub ID. Chat control tokens, templates, and stop IDs are part of compatibility. [Hugging Face chat formats](https://huggingface.co/docs/transformers/main/en/chat_templating)
3. **Quote the cost.** Show download bytes, temporary disk use, and estimated peak memory during import and inference. Include context length, generation allowance, and simultaneous sessions. If the requested settings exceed the budget, show feasible context or precision choices with their costs.
4. **Open the weights.** Use compatible local shards directly. The general importer should also accept original FP16/BF16 safetensors, or convert them in bounded chunks to a documented packed layout. Key a derived cache by source revision or content fingerprint, quantization recipe, and layout version. Build it atomically so an interrupted conversion can be retried. The Qwen4 milestone starts with its existing mixed-precision affine safetensors. [MLX affine weight layout](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)

## Runtime boundaries

| Component | Responsibility |
| --- | --- |
| C23 host | Checkpoint I/O, tokenization and chat formatting, request scheduling, cancellation, and streaming. Expose a small C interface for the CLI, local server, and future app integrations. |
| Architecture adapter | Map published tensors to model operations. Declare attention and recurrent state shapes, routing, position encoding, optional heads and modalities, and state transitions for prompt, decode, and speculative rollback. |
| Execution planner | Create reusable prompt and decode plans. Choose kernel variants by tensor shape, batch size, quantization, and detected device features. Allocate scratch space according to its lifetime. |
| CPU backend | Provide a numerical reference for individual operations and a fallback where appropriate. Use Accelerate or ARM NEON when a measured CPU path is worthwhile. |
| Metal backend | Submit compute through a small Objective-C bridge. Write custom kernels for each adapter’s dominant operations and keep a general path for the rest. Keep weights packed and combine unpacking with matrix multiplication where that reduces traffic. Retain attention and recurrent state across tokens. Return selected tokens or requested scores to the host. |

### Language standard

Build the engine as C23 (`-std=c23`) with Apple Clang. Keep the public C interface header valid as C11 so Swift and other compilers can import it. Set the standard per target, because a vendored C dependency may not compile as C23.

Use `<stdckdint.h>` for offset and size arithmetic on checkpoint metadata. Use `<stdbit.h>` for bit counts, bit widths, and rounding to a power of two. The macOS 27.2 SDK does not ship `<stdbit.h>`, so the repository carries [`include/stdbit.h`](../include/stdbit.h). Put `include/` on the include path. The header forwards to a system `<stdbit.h>` when one exists. Its functions are `static inline`, and its type-generic macros accept the five standard unsigned integer types.

```text
mkdir -p build && clang -std=c23 -Wall -Wextra -Wconversion -Iinclude tests/stdbit_test.c -o build/stdbit_test && build/stdbit_test
```

Prompt processing can reuse weights across many tokens in a tiled matrix multiply. Single-chat decoding typically reads the active weights for each step, so memory bandwidth matters. Start with a baseline Metal path suitable for early Apple Silicon and select hardware-accelerated tensor operations where supported and measured. The CPU can prepare upcoming embedding reads while the GPU works. Routed experts that can execute independently are candidates for CPU/GPU overlap if the gain survives synchronization and shared bandwidth costs. [Apple’s M5 inference analysis](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) · [Accelerate](https://developer.apple.com/documentation/accelerate)

## Memory across Mac sizes

Apple Silicon shares physical memory between CPU and GPU. Count a shared allocation once. Budget the resident weights, attention and recurrent state per session, speculative state, prefetched rows, temporary activations, and peak import buffers. Reserve headroom for macOS and other apps. Metal’s recommended working-set size is advisory. Query the device’s maximum buffer length, use 64-bit offsets, and split large tensors across buffers when necessary. [Unified memory](https://developer.apple.com/documentation/metal/mtldevice/hasunifiedmemory) · [Working-set guidance](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize) · [Buffer limits](https://developer.apple.com/documentation/metal/mtldevice/maxbufferlength)

Grow attention caches with actual context, prefill prompts in bounded chunks, and admit extra sessions only if their state fits. File-backed sparse tables can trade SSD reads for RAM. Estimate physical I/O and measure page faults and swap writes under real prompts. Count the resident pages of a mapped file in the memory budget.

### Example working sets

- On an 8 GB Mac, a published Qwen3-4B 4-bit weight file is 2.26 GB. With 36 attention layers, eight KV heads, a head dimension of 128, and 16-bit K and V, one chat needs 144 KiB of KV per token. That is 1.125 GiB at 8,192 tokens and 4.5 GiB at 32,768, before scratch space. This is an example for the planner. Qwen4 has a different state layout. [Published weights](https://huggingface.co/mlx-community/Qwen3-4B-4bit/tree/main) · [Qwen3 configuration](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)
- A dense 405B model at four bits per weight has 202.5 GB of raw weight payload before scales, higher-precision tensors, and runtime state. A large workstation can spend available capacity on model size, precision, context, or concurrency. The same accounting applies beyond 512 GB. [Llama 3.1 405B](https://huggingface.co/meta-llama/Llama-3.1-405B-Instruct)

Development starts on the available 48 GiB M5 Max. Artificial budgets on that machine can test admission and fallback decisions. Performance claims for an 8 GB Mac or a large workstation require measurements on that hardware.
