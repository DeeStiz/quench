# Qwen4 oQh v2 on the M5 Max

December 14, 2026 · 48 GiB · [Runtime](runtime.md) · [Local service](server.md#local-service)

The local service keeps abliterated oQ4 active by default. Both trellis models are [selectable alternates](server.md#selecting-a-model) under the exact directory names below. Allow extra time for new prompts on either trellis model. Only one engine is resident at a time.

**Keep the original for speed.** At six DFlash2 rows it led both short prompts. oQ3h freed about 4 GiB of Metal allocations and tied oQ4h at nine of ten low-effort tasks. Both took much longer on the first multi-chunk request. See [generation rates](#measured-generation) and [task results](#chat-and-reuse).

## Checkpoints

The [TokenAI-zer primary](https://huggingface.co/TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp) has separate weight edits. Both Jundot exports start from Qwen’s standard model. Switching changes the weights as well as their representation. The [published oQh comparison](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ3h-mtp#quality-vs-oqe) measures divergence from BF16 against oQe at matched levels. It cannot predict which of these three models will solve more tasks. We did not requantize the installed primary or reconstruct a BF16 checkpoint from it.

| Local directory under `~/models` | Safetensors GiB | Revision or local identity |
| --- | ---: | --- |
| Qwen4-35B-A3B-abliterated-oQ4-mtp | 32.797 | `1f0464bee6f9170c74f90ad640421fb80f9f33201576ded49e832d9a1a9227ea` |
| Qwen4-35B-A3B-oQ4h-mtp | 32.787 | [280c0ce](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ4h-mtp/tree/280c0ced8060e431cd9671947a26a782829b3ac2) · `be8cc61c4c89dcf8e3e9e04a2371b52574b73dfdce0700cd233ef97673b67041` |
| Qwen4-35B-A3B-oQ3h-mtp | 28.832 | [b49f164](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ3h-mtp/tree/b49f164c381951e82854b686da6a29563378a23d) · `a3065d9987260e3ce6a8ea23cccdc4c0538952c6266b3d718d18a3a1e9bb8c1f` |
| Qwen4-35B-A3B-Dflash2 | 0.736 | `a7b0df5f2de7bfa80da81cbc1508469845190b821ffab3e8110cc40165f9cd9b` |

Each identity hashes sorted JSON of filename to SHA-256 for the config, index where present and weight shards. Shard totals include the n-gram tables and any optional components. Quench reads the needed n-gram rows from SSD using token IDs and their history. Disk size, active GPU allocations and process footprint answer different questions.

## Implementation

- [Checkpoint binding](../src/checkpoint_bind.c) maps packed words directly. The [graph builder](../src/decode_build.c) derives the code width from the byte count and checks shapes, FP32 scales and packed sign arrays. An explicit unsupported `omlx_oqh.version` fails at open. Both exports contain 302 trellis projections and retain ordinary tensors elsewhere.
- [Metal kernels](../src/trellis.metal) apply a signed Walsh–Hadamard transform, unpack the code stream into dot products and apply the scaled output transform in blocks of 128. They read packed words with the byte-aligned file type. This avoids a full expanded weight copy. One threadgroup covers 16 outputs for one input row. Long prefill repeats that work across rows.
- Routed gate and up weights share the token’s rotation. The down projection uses each selected expert’s own input signs. The dense indexer can read just output channels 512–639. Sparse attention uses all 640. The existing router, rollback, PLE reads, DFlash2 and MTP head remain in the Qwen4 path.
- Format references include [FITQ sections 6–7](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md) by Morrowmake ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and [oMLX’s packed codes](https://github.com/jundot/omlx/blob/640b13b8636de7cfcf0ec0ec9ab467dc4537f99f/omlx/custom_kernels/trellis/codes.py) ([PR 6211](https://github.com/jundot/omlx/pull/6211)). Quench implements the layout directly in C and Metal. No model-supplied Python runs.

## Reproduction

Start from the repository root. Use the configured Python 3.15 JIT environment with NumPy. Keep the four pinned folders above in place for the whole comparison. The preparation step checks that chat rendering produces identical input IDs and writes the manifest to a fresh directory.

```sh
make all build/stages.metallib build/chat_cli build/stage_device.dylib
python3.15 tools/trellis_bench.py prepare build/trellis-run
```

For each GPU command, first follow the [exclusive window procedure](../AGENTS.md) including approval, idle consumers and drained requests. Check service health before resuming consumers. Keep all raw output under `build/`.

```sh
quench-build gpu --consumers-paused -- python3.15 tests/trellis_test.py
quench-build benchmark --consumers-paused -- python3.15 tools/trellis_bench.py fixed build/trellis-run
quench-build benchmark --consumers-paused -- python3.15 tools/trellis_bench.py tasks build/trellis-run
```

To serve one of the two checkpoints in isolation, use the following command inside the same GPU guard. Change `oQ3h` to `oQ4h` to load the other one.

```sh
build/quench-server "$HOME/models/Qwen4-35B-A3B-oQ3h-mtp" --port 8091 \
  --no-autotune --chunk 2048 --kv-cache bf16 --capacity 131072 --park-gib 2 \
  --dflash "$HOME/models/Qwen4-35B-A3B-Dflash2" --dflash-max-rows 6
```

## Checks and limits

[The projection oracle](../tests/trellis_test.py) builds a dense reference from a circular bitstream, applies both rotations and compares the BF16 output with NumPy (relative tolerance 0.0041, absolute 0.0001). Cases cover 16, 20, 24, 28, 32, 40 and 48 words per tile, the indexer slice, a 4,096-wide input and both routed addressing modes. The graph check compares kernel signatures and barrier plans. These are component checks. Full-model logits against a pinned oMLX reference, BF16 divergence, image inputs and the 65,536-ID tool workload remain unmeasured for these two exports.

The first oQ3h attempt failed during binding. Eleven 32 × 2,048 delta projections use affine Q6. The binder now zero-extends these codes to bytes once (704 KiB total destination) and preserves the original scales and biases. Its two MTP input projections use Q4, so both the short and chunked paths now follow the stored bit width. We excluded the incomplete run and started the comparison again.

### Fixed IDs

[Raw trial summary](../benchmarks/trellis-2026-12-14.csv) · [Harness](../tools/trellis_bench.py)

The native generator renders neither chat nor stop rules. We passed identical pre-rendered [merge sort and arithmetic prompts](../tools/adapter_bench.py) with thinking off and requested exactly 128 greedy IDs. Each prompt used one plain round, three DFlash2 rounds rotating model order and one depth-two batched MTP round (32,768 draft vocabulary). Both speculative modes enable eight-ID copy matching. All runs used fresh processes, BF16 KV, autotuning off, a 2,048 chunk limit capped at prompt length and a one-second pause after each run. The generator allocates capacity for the prompt plus 127. The server has a separate capacity.

Compare all output IDs to each checkpoint’s own plain run. Hash the input and output ID arrays as little-endian uint32. Different checkpoints can choose different completions and receive different numbers of accepted drafts. Rates reflect that difference as well as kernel speed. Load includes binding and prewarming. First-ID time starts after setup. Decode throughput covers the remaining 127 IDs. End-of-generation Metal allocations include file-backed buffers. The process footprint high-water mark omits much of the mapped data. Do not add these counters together.

### Measured generation

All 30 launches passed on AC power with normal pressure and nominal thermal endpoints, zero new host swapouts during each generation process and process footprints under 28 GiB. All 24 speculative runs matched their own plain controls on all 128 IDs. Different checkpoints answered differently on both prompts. The table shows ID/s after the first ID. The DFlash2 numbers are medians of three runs. Plain and MTP each have one observation per prompt.

| Model | Code plain / MTP / DFlash2 | Arithmetic plain / MTP / DFlash2 | DFlash2 first ID, code / arithmetic | Metal GiB | Peak process GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| abliterated oQ4 | 117.4 / 189.2 / **271.8** | 119.9 / 196.9 / **269.3** | 91 / 86 ms | 20.56 | 0.642 |
| oQ4h | 83.1 / 142.9 / 138.5 | 85.6 / 151.4 / 162.0 | 135 / 143 ms | 20.45 | 0.545 |
| oQ3h | 92.6 / 162.3 / 145.9 | 94.2 / 181.9 / 198.4 | 106 / 101 ms | 16.53 | 0.576 |

Memory columns cover short DFlash2 runs with the maximum process high-water mark across the six samples. Setup medians for code and arithmetic were 5.69 / 5.72 s, 6.16 / 5.73 s and 4.86 / 4.60 s respectively. Resident file pages varied across fresh processes. These are descriptive load times. With DFlash2 the primary accepted 66.3% of proposals, oQ4h 66.0% and oQ3h 61.7%. The corresponding output IDs per target call were 3.91, 3.85 and 3.39. oQ4h’s acceptance was close to the primary’s, yet plain decoding was already slower. Improving the packed projection speed and reusing decoded tiles across prefill rows are more promising next steps than simply increasing the draft ceiling.

The following SHA-256 digests identify the measured build.

- Generator `87b343f622ed955b681318d47dd93448f1e2a9ec6bc1f017a92168fb347afb85`
- Server `588db144261d6ac5cc2339c4f11456f9c4a7f1c4f0e8f0173b106ccc73d583af`
- Metal `8097f98a6039509af2e23a544d8afc588c10f24fbeac105b7a407e8b42f99b57`

### Chat and reuse

One isolated server per model with 131,072 positions, BF16 KV, DFlash2 capped at six rows, 2,048-row chunks and a 2 GiB parking budget. We ran [the strict suite](../tools/reasoning_bench.py) with seed 117, temperature zero, top-p 0.95, top-k 20 and zero presence penalty. First pass with thinking disabled (256 output IDs per turn), then low effort (4,096). Each pass includes a two-turn tool request with a fixed inventory reply. No generated code or model-selected tools ran. The [earlier service audit](engine-audit.md#task-results) also tested high and extra-high effort. These ten deterministic tasks overlap across passes.

The final prompt asks for the stored quantity for depot 0105 among 384 rows. It crosses the sparse attention threshold and multiple prefill chunks. The expected answer is 7684. The retry checks both identical text and the number of cached input IDs. One request pair per model is a functional check and a latency sample.

The [task rows](../benchmarks/trellis-tasks-2026-12-14.csv) include the number of turns, cache hits, outputs, client time and endpoint counters. Both trellis models passed the cache simulation and wrapping ring-buffer problems that the primary missed at low effort. All three missed the interval task. All three made the requested inventory call with the right arguments and returned just `173` at low effort. With thinking off they still made the call and computed the correct number, but included extra text and failed the parser. oQ3h included a stray closing thought tag. Several thinking-off responses also hit the smaller output limit. The two passes differ in both budget and reasoning setting.

| Model | Thinking off | Low effort | Low effort output IDs | Lookup, fresh / exact retry |
| --- | ---: | ---: | ---: | ---: |
| abliterated oQ4 | 1/10 | 7/10 | 3,444 | 1.339 s / 33 ms |
| oQ4h | 2/10 | 9/10 | 4,099 | 24.386 s / 66 ms |
| oQ3h | 1/10 | 9/10 | 3,885 | 18.820 s / 63 ms |

All three returned 7684 twice with zero cached IDs on the initial request and 6,184 of 6,184 on the retry. The table reports client time to the complete reply. Server diagnostics were enabled. Pressure stayed normal at sampled endpoints and there were no new host swapouts within the recorded tasks. Thermal readings rose from nominal to fair during oQ4h and stayed fair for oQ3h. These single, sequential chat observations are excluded from the matched speed comparison. They flag a substantial prefill cost worth addressing before considering large cold prompts. The small, related task set cannot establish a general quality ranking.
