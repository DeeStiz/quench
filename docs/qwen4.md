# First adapter and Q6 sizing

The first target is the installed seven-shard **`TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp`** on the 48 GiB M5 Max. The intended Q6 comparison is **`TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ6-mtp`** from the same publisher. Use each checkpoint’s original weights. [oQ4 model card](https://huggingface.co/TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp) · [oQ6 model card](https://huggingface.co/TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ6-mtp)

## Checkpoint contract

- **Tokenizer and chat protocol.** Load the checkpoint’s `tiktoken.model`, pre-tokenization rules, added and special tokens, role formatting, and termination IDs. Use the publisher’s Qwen4 tokenizer and chat encoder as references for native token-ID fixtures, including a tool call. The separately distributed text-only Q4 has a different tokenizer package and omits MTP.
- **Transformer.** The adapter targets `Qwen4MoeForConditionalGeneration`. The 40 layers contain 30 Gated DeltaNet layers and 10 Qwen Sparse Attention layers. Each MoE selects eight of 256 routed experts and also uses a shared expert. Implement the hyper-connections and the bigram/trigram embedding lookup at layer 2. Budget recurrent state, attention keys and values, and sparse-attention index state according to their different shapes. [Qwen4 architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Quantization.** Read the default and per-module settings from the config and validate the associated weight, scale, and bias tensors. The oQ4 backbone mainly uses affine 4-bit groups of 64. The output head already uses 6-bit groups of 64. Other projections use 8-bit groups of 64 or 128, and the n-gram table uses 4-bit groups of 32. oQ6 also needs a 6-bit group-of-32 row decoder for the table. Keep BF16 and integer tensors in their declared formats.
- **Optional model components.** Bring up the base text path, then attach the checkpoint’s MTP head. Track its own state and verify target-model decisions on draft acceptance and rejection. Load the vision encoder on demand when image support is implemented. Record supported modalities separately.

The following SHA-256 fingerprints identify the metadata and tokenizer used to size the installed oQ4. Record the Hub commit or full weight-shard digests for benchmark reproducibility when implementing the loader.

| Installed file | SHA-256 |
| --- | --- |
| `config.json` | `ceec6164f00a5817c3aa120c408bfbb42af26552eaeef853206939fb97d79766` |
| `model.safetensors.index.json` | `39da622cc8b059fd947c574cedde7a3c9b825eb5378ff15cc75e1cb7c976de14` |
| `tiktoken.model` | `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315` |

## Resident weights and SSD access

All sizes below are GiB (2³⁰ bytes). Q4 storage was calculated from the installed safetensors headers. Q6 storage comes from the publisher’s breakdown. Totals were rounded after summation.

| Component | oQ4 | oQ6 | First text runner |
| --- | ---: | ---: | --- |
| Language model | 19.57 | 27.19 | Keep the packed backbone resident and GPU-accessible |
| MTP head | 0.48 | 0.66 | Resident when speculative decoding is active |
| N-gram embedding table | 11.92 | 16.69 | File-backed, with bounded row reads and caching |
| Vision encoder | 0.83 | 0.83 | Load for vision requests |
| Whole checkpoint | **32.80** | **45.37** | On-disk weight inventory |
| Text and MTP weights | **20.04** | **27.85** | Starting point for the text working set |

The n-gram table contains about 20.48 billion values. At layer 2, token history selects 16 rows across eight bigram and eight trigram heads. Each row has 128 values. With group-of-32 scales and biases, the 16 rows total **1.25 KiB of logical data per token at oQ4** and **1.75 KiB at oQ6**. Physical SSD reads can be much larger because rows, scales, and biases may span different pages.

Index the table’s packed data in the existing shards. Compute the row IDs on the CPU, deduplicate and group reads by shard during prompt processing, and prefetch into a bounded buffer while the GPU works. Measure cache misses, physical reads, and stalls on the GPU’s critical path. Size the cache independently of the 11.92 or 16.69 GiB file-backed table.

## What oQ6 could fit on 48 GiB

Moving from Q4 to Q6 adds approximately **7.81 GiB** of resident text and MTP weights. The following projections add that delta to measured oMLX process footprints on the same Mac, holding cache, scratch space, and other overhead fixed. The Q4 figures are medians of peak physical footprint per run from the December 6 two-slot workload study with SSD-backed embeddings, MTP, 8-bit KV cache, and 16-bit prefill activations.

| Workload | Measured oMLX oQ4 | Projected oQ6 |
| --- | ---: | ---: |
| Short writing, one chat | 22.64 GiB | 30.45 GiB |
| 8K coding, cold prefix | 23.46 GiB | 31.27 GiB |
| 64K tool retrieval, cold prefix | 25.05 GiB | 32.86 GiB |
| 8K coding during 64K guide generation | 27.21 GiB | 35.02 GiB |

The existing oMLX process guard was 28 GiB. At that budget the projected Q6 text and MTP weights alone leave about 0.15 GiB for runtime state. A 33 GiB budget would leave about 5.15 GiB. The native runner should query actual headroom, start with one short request, and increase context only after measuring load peaks, physical footprint, page reads, and swap writes. Allocator behavior, six-bit kernels, and the SSD working set can all move the result. Compare oQ6 quality and speed with a reference using the same oQ6 weights. [Benchmark protocol](benchmarks.md)
