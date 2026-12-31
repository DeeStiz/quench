# Qwen4 adapter and oQ6 sizing

The first target is the installed seven-shard **`TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp`** on the 48 GiB M5 Max. The intended Q6 comparison is **`TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ6-mtp`** from the same publisher. Use each checkpoint’s original weights, guided by the upstream model card and the [Qwen4-35B-A3B vLLM serving recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B). [oQ4 model card](https://huggingface.co/TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp) · [oQ6 model card](https://huggingface.co/TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ6-mtp)

The [native engine](native-engine.md) runs oQ4 text with BF16 activations, up to 2,048 prefill rows per chunk and 1,048,576 positions. [Accuracy comparisons](fixed-token-generation.md#accuracy-against-omlxs-own-noise) use pinned oMLX and specific configurations. The [December 11 tool test](archive/dflash-performance.md) used DFlash2 and NVFP4. The [December 14 matched server build](archive/engine-audit.md#final-build) uses DFlash2 and BF16 KV after the [12,000-ID precision comparison](archive/engine-audit.md#precision-choice). oQ6 fit and throughput are unmeasured.

For [EXL3 checkpoints](exl3.md), keep the n-gram file alongside the indexed shards and MTP weights.

For Jundot’s mixed-precision trellis exports, see the [oQh v2 layout, validation and comparison](trellis.md). The shard counts, sizes and precision assumptions below describe the TokenAI-zer checkpoints.

## Reasoning on short replies

For short proof completions, [`quench optimize MODEL --workload lean`](commands.md#reasoning-defaults)
pairs low effort with a soft target for reasoning. The server can finish a
verification block before it closes reasoning. Allow room for the answer
in `max_tokens`. To keep the target, [omit explicit thinking controls](server-api.md#thinking-options).
The [profile comparison](experiments.md#reasoning-defaults-for-lean) used
DFlash2. The [earlier retry experiment](experiments.md#lean-proofs-with-one-retry)
used MTP and a different baseline.

## mlx-lm text exports

The [mlx-community 4-bit text checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f) has no MTP head or vision tower. Give the original directory to Quench. No weight conversion on disk is needed.

```sh
MODEL="$HOME/models/Qwen4-35B-A3B-4bit-text"
build/quench check "$MODEL" --capacity 65536 --kv-cache bf16 --json
build/quench-server "$MODEL" --plan --capacity 65536 --kv-cache bf16
```

For this checkpoint the default plan reports `drafts=none`. The generator stays in plain mode even at 32 or more requested output IDs. Explicit positive `--mtp` fails. The active server entry reports `draft_mode=plain` when no external drafter is configured. The catalog's [capabilities](server.md) describe the adapter, so use the active mode to tell which draft path is running.

### What changes at load time

- Quench maps `model.*` and `lm_head.*` into the `language_model.*` namespace. The [binder and planner](../src/qwen4_mlx.h) share the layout rules.
- The packed matrices use 4-bit affine groups of 64. Quench widens codes for hyper-connections, PLE key and value projections and input embeddings to 8 bits, and for `lm_head` to 6 bits. The scales and biases stay the same. Rows 256–259 of each layer's hyper-connection down projection become the block injection weights.
- The query, key, hyper-connection, DeltaNet and indexer norms store `1 + w`. The binder recovers `w` and checks the BF16 round trip.
- The 16 n-gram tables have one scale and bias per 64 values. The [decoder](../src/decode_loop.c) duplicates them for each pair of 32-value groups. The [PLE reader](../src/qwen4_ple.c) reconstructs missing hash constants from the configured vocabulary base and seed (default 1234). The export already includes the weight scale in its tables.
- A GGUF file has the n-gram table as one tensor of Q8_0 or BF16 rows and the hash constants in its settings. The same reader and decoder take it. The experts are [read as ggml packed them](experiments.md#december-25-2026-qwen4-from-packed-gguf-files), and every other matrix gets the format it has in the oQ4 model.
- The shared expert stays at 4 bits per weight in groups of 64. On the fast-decode and verification path (`1..8` rows) it uses the fused Q4 kernels (`moe_shared_glu_q4_r1..8`, `moe_shared_down_q4_r1..8`); non-fast fallback and wider chunks use the grouped MoE path.
- The Qwen4 JSON tokenizer follows the tiktoken piece pattern and checks for whole pieces when `ignore_merges` is enabled. It recognizes the names in the export. In particular, `<|reserved_token_248300|>` is ordinary text here. The oQ4 tiktoken loader supplies a reserved name for that ID.

### Checks on the 48 GiB M5 Max

Use `make qwen4-layout-test qwen4-tokenizer-json-test ple-tables-test model-plan-test` for synthetic checks. With real weights in an [exclusive window](../AGENTS.md), run the [streaming regression](../tests/qwen4_mlx_stream_test.py) against a checkpoint without an MTP head.

```sh
make build/stream_cli build/stages.metallib
quench-build gpu --consumers-paused -- python3.15 tests/qwen4_mlx_stream_test.py \
  "$MODEL" build/stream_cli build/stages.metallib
```

On December 18, 2026 we ran greedy decoding against [mlx-lm at `2740208`](https://github.com/jundot/mlx-lm/commit/27402086c3bb87b3cdcf0a1a88ea14c33b017854) with MLX 0.32.5. Use the same checkpoint above, a single user message in `build/chat_cli` with `enable_thinking=false` and identical rendered IDs in both runners. Quench used `--ids-stdin --kv-cache bf16 --no-autotune --chunk 2048` and the indicated `--tokens`. The reference used `generate_step` with `prefill_step_size=2048` and the same budget.

| User message | Input IDs | Matching initial IDs / requested |
| --- | --- | --- |
| Return only 7 plus 8. | 31 | 3 / 3 |
| Reply with just the word pong. | 30 | 2 / 2 |
| Print integers 1 through 50, separated by commas. No code or commentary. | 41 | 40 / 40 |
| Write a Python function square(x) that returns the square of x. Code only. | 40 | 20 / 24 |
| Records followed by “Return only the number for item 204.” | 3,079 | 4 / 4 |

The records prefix is `"".join(f"item {n} is {n*7}.\n" for n in range(255))`. All five sequences matched through the first stop ID or the output limit. The Python reply ended with `<|im_end|>` at ID 16. When forced to continue, the first difference was at ID 21 (Quench 95772, mlx-lm 98055). The three-ID arithmetic case checks only the beginning of a reply.

Seven chat renders gave the same IDs as the oQ4 tokenizer. A separate comparison with Hugging Face tokenizers 0.23.3 used the export's `tokenizer.json` with added tokens enabled, and the same model without the added-token list for Quench's literal mode. Both modes matched on 42,278 cases in total plus all 33 added names in both modes.

## Checking seven or eight tokens

The [short-prompt checkpoint experiment](performance-trials.md#reusing-prompt-and-draft-work)
concerns which prefix can be restored before verification. It leaves
the settings below unchanged.

With drafts, one pass checks the pending token and up to seven drafted ones. On M5 and later, unless [row verification applies](#depth-two-mtp-verification), a pass over seven or eight tokens runs the projections, both hyper-connection projections and an 8-bit shared expert's down projection on the GPU's matrix units ([`src/qwen4_tile.metal`](../src/qwen4_tile.metal)). It takes [less GPU time](experiments.md#december-22-2026-matrix-units-for-qwen4-from-seven-rows): 7 to 11% at eight tokens and 3 to 6% at seven.

These kernels round differently from the ones that check fewer tokens, so at a near tie greedy text with drafts can differ from plain decoding. Set `QUENCH_QWEN4_VERIFY=rows` for row verification, or `=matrix` to use the matrix-unit kernels on an older chip. [Bulk copies](copy-drafts.md#bulk-copies-with-dflash2) still use prefill kernels with either setting. Leave `--bulk-copy` off when checking row verification against plain decoding.

### Depth-two MTP verification

The [qualified automatic configuration](optimization-policy.md#automatic-qwen4-selection) selects `rows-mtp`. You can also set `QUENCH_QWEN4_VERIFY=rows-mtp` before launching the generator or
server to combine row verification, a corrected second draft and
parallel routed expert down projections. This option requires fast
decode with the embedded depth-two head, batched verification and BF16
KV. Other configurations follow the normal hardware policy. Unset
the variable to restore the default. The existing `rows` option
continues to select row verification alone.

The correction estimates the target residual for the second prediction.
It skips the GPU sampling path. The target still checks every proposal.
Changing the verification kernels can change greedy output relative to
matrix verification and slow long copy runs. See the [paired measurements](experiments.md#qwen4-mtp-on-a-wider-workload-set).

## Checkpoint contract

- **Chat.** The C tokenizer and renderer implement the publisher’s `tiktoken.model` and encoder, reasoning controls and XML tool calls. The checkpoint has no Jinja template. The [server](server-lanes.md#qwen4-behaviour-and-limits) uses thinking temperature 0.6 (publisher recommendation 1.0), top-p 0.95 and top-k 20. Thinking off uses 0.7, 0.8, 20 and presence penalty 1.5. The repetition guard can close looping reasoning. Strict EOS masking inside a thought remains a proposal.
- **Architecture.** `Qwen4MoeForConditionalGeneration` interleaves 30 Gated DeltaNet layers and 10 Qwen Sparse Attention (QSA) layers. Each MoE selects eight of 256 routed experts and runs a shared expert. The second decoder block (`language_model.model.layers.1.ple`) looks up bigrams and trigrams. Its two-token history must survive rollback. The engine supports up to the model's 1,048,576-position specification when memory allows (longest real prompt tested so far: 278,528 positions).
- **State.** BF16 KV is the default unless overridden by [environment or flags](server.md#per-model-cache-settings). `--kv-cache nvfp4`, `q8` and `k8v4` compress K/V ([measurements](experiments.md#group-32-q8_0-and-mixed-k8v4-kv-cache-quantization)). [Shared parked cache pages](native-engine.md#parked-qwen4-pages) reduce duplicate host storage. The memory [grows with the conversation](native-engine.md#memory-for-long-qwen4-conversations). Parking and save points preserve rolling state for conversation reuse. `quench-generate` also supports experimental per-request `--kv-backing int8|ssd-bf16|ssd-int8` ([details](fixed-token-generation.md#experimental-qwen4-kv-backing)); server-side SSD KV spill and compressed recurrent snapshots remain proposals, and software FP8 indexer storage was [measured and dropped](experiments.md#december-23-2026-qwen4-lightning-indexer-pooling-fusion-fp8-bank-and-2-pass-block-selection). The affine 8-bit KV study below is a sizing reference.
- **Drafts.** The built-in head supports depths 1–3. The automatic MTP path uses depth 2, batched verification, a 32,768-ID shortlist and copied drafts. Alternatively, `--dflash DIR` selects a separate block drafter with up to seven proposals. It drafts from a [98,592-ID shortlist](experiments.md#december-21-2026-cheaper-qwen4-dflash2-drafts-and-draft-trees) unless recent text uses other IDs. The [generation guide](fixed-token-generation.md#choosing-a-decoding-path) covers option interactions. Text inference skips the vision encoder.
- **Prompts.** On an M5, `--prefill int8` reads prompts with [8-bit inputs](int8-prefill.md#qwen4), which gives the first token of a long prompt sooner. It is off by default because it rounds differently.

### Kernel design targets

The following items describe optimization directions. See [measured experiments](archive/qwen4-history.md#experiments-and-findings) for accepted and rejected changes.

- **Quantization and hot-kernel coverage.** Read the default and per-module settings from the config and validate the associated weight, scale, and bias tensors. The oQ4 backbone mainly uses affine 4-bit groups of 64. The output head already uses 6-bit groups of 64. Other projections (including hyper-connection projections, which stay homogeneous and fusable when kept at 8-bit g64) use 8-bit groups of 64 or 128, and the n-gram table uses 4-bit groups of 32. The 40 backbone routers and the MTP router store BF16 weights. Read the declared dtype. In Step 0 record the reference input, weight, accumulator and pre-selection score dtypes and cast points. Verify an FP32 compute path against the recorded scores and expert IDs before timing it. oQ6 also needs a 6-bit group-of-32 row decoder for the table and first-class **6-bit affine tensor-op token-grouped `gather_qmm`** (with fused SwiGLU and indirect row mapping) so oQ6 prefill is not stranded on a slow fallback. Keep BF16 and integer tensors in their declared formats. To avoid kernel sprawl across mixed formats, hand-tune only the hot kernels (4-bit and 6-bit g64 MoE/GEMM/GEMV, 1–2-row register column-tile GEMV, skinny verify GEMMs for small multi-row batches `M = 9..48` with higher K-split on vocab-sized heads, Gated DeltaNet, sparse attention, and hyper-connections) and serve non-bottleneck projections through one MSL function-constant-parameterized fallback kernel or compact row decoder.
- **Architecture-specific kernel fusions (clean-room Metal 4 / MSL designs).**
  - **Hyper-connections:** During long-prompt prefill, avoid writing and re-reading the full normalized stream tensor in DRAM by emitting only per-row inverse norms and applying normalization on tile load, and fuse the dense hyper-connection up-projection with its tail epilogue to eliminate dozens of large DRAM round-trips per chunk. During decode, apply two bit-identical dispatch-cutting fusions: (1) **fold each block’s residual combine into the next hyper-connection mix’s RMSNorm** (eliminating 79 of 80 combine dispatches/cycle), and (2) **fold the hyper-connection `low` epilogue (`silu(bf16(v) / streams)`) into the down projection** (eliminating 81 dispatches/cycle).
  - **Qwen Sparse Attention (QSA):** Run prefill block scoring on hardware tensor units (retaining unrounded FP32 block scores), batch-score multi-row speculative verify windows in a single GEMM pass instead of serial per-row loops, use token-major values so block gathers are contiguous, and fuse batched QSA decode/verify stages (block scoring, radix top-k selection, split-K gather attention, and combine).
  - **Gated DeltaNet (GDN):** On M5+ GPUs (`applegpu gen >= 17`), fuse recurrence, pending rollback replay, gated RMSNorm, and group sums into a single-launch verify megakernel for short verification windows (`length <= 16`), falling back to a two-launch kernel on earlier Apple Silicon generations where register pressure hurts occupancy. For tree-based speculative verification, walk each row’s ancestor path up to the anchor without duplicating GDN state per branch (folding only the accepted path mask into state), and keep a dedicated **narrow 8-row GDN kernel** separate from the 16-row kernel so 8-row chains do not pay 16-row threadgroup-memory overhead.
  - **MoE decode and optional INT8-activation prefill:** Evaluate fusing the dense shared expert with routed MoE during decode/verify alongside low-dispatch launches for `M = 1..4` steps, and prune layer 39’s post-KV compute during prefill to read rows only. Default Qwen4 prefill to **16-bit/BF16 activations** (ecosystem testing showed 4K INT8 prefill gave no speedup on Qwen4 with higher KL, while 64K saw gains on oQ6). Keep register-decoded **QxA8** tensor-op GEMM/MoE prefill—unpacking packed Q4/Q6 weights directly into INT8 tensor-op fragments against dynamically quantized INT8 activations with per-group FP32 affine correction and zero unpacked device-memory staging—strictly as an explicitly opt-in lossy prefill mode (never mixed into the primary 16-bit baseline), keeping decode, verification, down-projections, and MTP on 16-bit activations.
### Metadata fingerprints

These SHA-256 fingerprints identify the installed oQ4 metadata and prompt encoder. Pair them with the [shard digests](archive/dflash-performance.md#how-to-reproduce) or the pinned Hub revision when comparing runs.

| Installed file | SHA-256 |
| --- | --- |
| `config.json` | `ceec6164f00a5817c3aa120c408bfbb42af26552eaeef853206939fb97d79766` |
| `model.safetensors.index.json` | `39da622cc8b059fd947c574cedde7a3c9b825eb5378ff15cc75e1cb7c976de14` |
| `tiktoken.model` | `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315` |
| `tokenizer_config.json` | `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15` |
| `tokenization_qwen4.py` | `ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18` |
| `encoding_qwen4.py` | `65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7` |
| `generation_config.json` | `fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc` |

## December 7 MTP update

Qwen refreshed the built-in speculative head for Qwen4-35B-A3B on December 7, 2026. Treat this as a weight revision of the existing adapter. The official BF16 release changed shards 31, 32, and 33 of 33. Those shards also contain backbone tensors. The local Phase 1 loader should open a complete, pinned checkpoint directory and discover the head through its index. [Qwen release diff](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)

| Local checkpoint target | Prior revision | Refreshed revision | Weight shards changed in this pair |
| --- | --- | --- | --- |
| mlx-community/Qwen4-35B-A3B-oQ4e-mtp, Step 3 | `1818a053e7a73515b84be7661dd628c4db7e375f` | [`b2ba2a3`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/commit/b2ba2a33a33b9885ec2795ad418bcf54735499d1) | 3, 4, 7 of 7 |
| mlx-community/Qwen4-35B-A3B-oQ6e-mtp, Step 5 after memory admission | `4d0d781bd280aa98bddad170406e1837d10f01ce` | [`d60cd03`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp/commit/d60cd0314fde847dc6e2eae7ed757006fefbb7ed) | 4, 5, 10 of 10 |

Each MLX index lists 76 `mtp.*` tensors. Validate their names, shapes, dtypes, affine scales and biases against that revision, including the per-module 8-bit overrides. For incremental acquisition from a matching parent, reuse files with identical content digests and fetch changed files into a separate snapshot. Verify the entire new manifest before selecting it. Key saved MTP state, draft fixtures and reference results by repository, revision and weight identity. Recreate them when the head changes.

The installed TokenAI oQ4 and the planned TokenAI oQ6 use a separately derived backbone. Keep each with its publisher-matched head. A TokenAI refresh can enter the same test when its own provenance and weights are verified. The first base-only completion and the oQ4 kernel gate continue to use the installed checkpoint.

## Resident weights and SSD access

All sizes below are GiB (2³⁰ bytes). Q4 storage was calculated from the installed safetensors headers. Q6 storage comes from the publisher’s breakdown. Totals were rounded after summation.

| Component | oQ4 | oQ6 | First text runner |
| --- | ---: | ---: | --- |
| Language model | 19.57 | 27.19 | Keep the packed backbone resident and GPU-accessible |
| MTP head | 0.48 | 0.66 | Resident for built-in MTP |
| N-gram embedding table | 11.92 | 16.69 | File-backed, with bounded row reads and caching |
| Vision encoder | 0.83 | 0.83 | [Loaded on demand for still images](server-lanes.md#image-input) |
| Whole checkpoint | **32.80** | **45.37** | On-disk weight inventory |
| Text and MTP weights | **20.04** | **27.85** | Starting point for the text working set |

The n-gram table (PLE) spans 128 shards × 3 affine tensors (`weight`, `scales`, `biases` = 384 tensors, ~20.48 billion values). In decoder block `layers.1`, token history selects 16 rows across eight bigram and eight trigram heads. Each row has 128 values. With group-of-32 scales and biases, the 16 rows total **1.25 KiB of logical data per token at oQ4** (80 B/row) and **1.75 KiB at oQ6** (112 B/row).

In the raw safetensors shards, each row’s `weight`, `scales`, and `biases` reside in three separate tensors, causing up to **3 random SSD page reads per unique row**. Reading through standard buffered `pread` or `mmap` also pulls touched 16 KiB pages into macOS’s unified buffer cache, risking 12–17 GiB of OS file-cache pressure on a 48 GiB Mac.

The engine gathers row pieces concurrently from mapped files. [PLE measurements](archive/baseline.md) cover the switch from separate reads. The following are design options for further I/O experiments. A row LRU and prefetch did not show a reliable win in [earlier trials](archive/qwen4-history.md#experiments-and-findings).

- **Host-side `int64` hashing and early scheduling:** Compute all bigram/trigram row indices on the C23 host in exact 64-bit integer arithmetic as soon as token IDs are known, and start gathers before GPU block `layers.0`. Overlap staging with that first block and wait for the rows before `layers.1` consumes them.
- **Fast raw-shard path (zero conversion):** Keep n-gram tensors out of resident Metal buffers (see [shard wiring](runtime.md#memory-across-mac-sizes)) and split prefill from decode access:
  - *Prefill:* Deduplicate cold rows across all 128 shards and 3 tensor families, coalesce nearby cold rows within ~64 KiB windows into a single parallel `pread` thread-pool wave, and probe page residency with `mincore()` so evicted regions fall back to parallel `pread` instead of single-threaded major faults. Because prompt token IDs are known up front, prefetch chunk `k+1` during the 40-layer GPU pass of chunk `k`, leaving only chunk 0 on the critical path.
  - *Decode:* Batch-advise all ~48 touched pages for a token’s 16 n-gram rows with `MADV_WILLNEED` (or parallel async I/O) before copying, vectorize gathers per shard/tensor so NVMe overlaps reads into ~1 drive latency, and **overlap host PLE staging concurrently beside embeddings, RoPE setup, stream initialization, and Layer 0** (~0.55 ms of GPU work that does not touch PLE), synchronizing before the gather in `layers.1`.
- **Optional interleaved `F_NOCACHE` row cache:** Provide an optional derived **interleaved n-gram cache file** packing each row’s `[weight | scales | biases]` contiguously (80 B at oQ4, 112 B at oQ6) to cut random SSD IOPS by 3×. Read with `F_NOCACHE` via parallel `pread` or `MTLIOCommandQueue` into an app-managed **bounded Zipfian LRU row cache**, sized independently of the 11.92 or 16.69 GiB on-disk table so OS unified buffer-cache bloat stays bounded on 48 GiB Macs. Measure cache misses, physical reads, and stalls on the GPU’s critical path.

## Header inventory

After `build/quench inspect CHECKPOINT`, run `$PY tools/qwen4_layout.py CHECKPOINT`. It checks affine matrix shapes against the configured defaults and overrides and counts packed bytes separately for PLE. On the installed oQ4 it found 128 Q4 group-32 PLE matrices, 123 other Q4 matrices, one Q6 output head and 624 Q8 matrices. Widening just those Q4 codes to six bits would add 5,120,114,688 bytes for PLE and 8,254,390,272 elsewhere. This estimate holds every scale, bias and other tensor fixed. A real oQ6 pack can use a different mix. Non-head Q6 matrices are reported as unqualified. The native PLE reader still expects 80-byte rows.

## What oQ6 could fit on 48 GiB

Moving from Q4 to Q6 adds approximately **7.81 GiB** of resident text and MTP weights. The following projections add that delta to measured oMLX process footprints on the same Mac, holding cache, scratch space, and other overhead fixed. The Q4 figures are medians of peak physical footprint per run from the December 6 two-slot workload study with SSD-backed embeddings, MTP, 8-bit KV cache, and 16-bit prefill activations.

| Workload | Measured oMLX oQ4 | Projected oQ6 |
| --- | ---: | ---: |
| Short writing, one chat | 22.64 GiB | 30.45 GiB |
| 8K coding, cold prefix | 23.46 GiB | 31.27 GiB |
| 64K tool retrieval, cold prefix | 25.05 GiB | 32.86 GiB |
| 8K coding during 64K guide generation | 27.21 GiB | 35.02 GiB |

Use the table to plan the experiment. Three effects can change the result:
- **Memory accounting.** The 35.02 GiB overlap estimate is peak process footprint in a two-slot workload. GPU allocations, system-wide wired pages, and process footprint have different scopes. The device’s working-set recommendation and any configured IOGPU override belong in the run manifest.
- **Larger n-gram working set:** Moving to oQ6 also grows the SSD n-gram table by **+4.77 GiB** (11.92 → 16.69 GiB; 1.4× per row), increasing row-cache or OS page-cache memory needed to maintain the same hit rate.
- **6-bit kernel and bandwidth cost:** 6-bit packed matmuls carry higher unpacking register pressure than 4-bit and read ~1.4× more weight bytes per decoded token, scaling decode throughput down roughly proportionally.

The existing oMLX process guard was 28 GiB. At that budget the projected Q6 text and MTP weights alone leave about 0.15 GiB for runtime state. A 33 GiB budget would leave about 5.15 GiB.

**Proposed oQ6 capacity test.** Start with one short oQ6 request, then run one 8,192-token prompt plus 256 generated tokens with MTP on, SSD-backed PLE, affine 8-bit KV and 16-bit prefill. Pin the indexer format and repeat with the same settings at 10,240 plus 256 to demonstrate 2,048 tokens of context headroom. Record the process guard for each run. From load through final token, sample process `phys_footprint`, `MTLDevice.currentAllocatedSize`, system memory pressure events, and the `vm_stat` swapout counter. Record page size, sampling cadence, peaks by phase, and the pre-run system baseline. Record wired GPU bytes with counter name and scope when observable, or mark unavailable. Both runs must finish with correct output against the matched oQ6 reference, normal pressure throughout, zero new host swapouts, and zero GPU allocation or command failures. Stop on elevated pressure or a failed short run. Report the largest passing workload and tested token margin; shared-machine interference makes a run inconclusive. Measure speed and quality separately. [Benchmark protocol](benchmarks.md)

## Qwen4-Exp (`Qwen3.8-Flash-Next`)

The `qwen4_exp` family (`mk/qwen4_exp.mk`, `src/qwen4_exp.c`, `src/qwen4_exp_graph.c`, `src/plan_qwen4_exp.c`, `src/q4x_ops.metal`) wires the 2560-wide Qwen3.8-Flash-Next architecture on `src/row_engine.c` with 4-stream hyper-connections, 16-head PLE, GatedDeltaNet + QSA sparse attention, 512 experts with [SSD expert paging](ssd-experts.md), BF16 or NVFP4 KV, and Qwen4 chat (`src/chat_qwen4.c`, default context 32,768). It passes portable/unit tests (`make qwen4-exp-test`) and Metal 4 compilation and awaits real-checkpoint GPU parity runs.

It decodes one row at a time without overlapping steps, and refuses MTP, DFlash2 and copied drafts.

The December 30 GPU checks used synthetic inputs. For fewer than 16 rows,
compatible contiguous affine down and injection weights share a projection.
[The fused activation](experiments.md#gateddeltanet-8-row-prefill-parallel-ple-copy-and-dropped-prefill-trials)
matched the separate steps bit for bit at 1, 8 and 15 rows. Larger chunks
keep the staged projection.

For selected attention with BF16 KV, each group of 12 query heads shares
one KV head through [the same kernel as NemoChonk](../src/sparse_indexed_attn.h).
[At position 4,096](experiments.md#matrix-unit-indexed-sparse-attention-and-fp8-indexer-scoring),
one row took 0.880 ms against 0.948 ms, while 2,048 rows took 3.851 ms
against 34.686 ms. These kernel times do not cover NVFP4 KV or the
standard Qwen4 adapter.
