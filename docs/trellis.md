# Qwen4 oQh v2 on the M5 Max

December 14, 2026 · 48 GiB · [Runtime](runtime.md) · [Server guide](server.md)

The tested server configuration keeps abliterated oQ4 active by default. Both trellis models are [selectable alternates](server-api.md#selecting-a-model) under the exact directory names below. Allow extra time for new prompts on either trellis model. Only one engine is resident at a time.

**Keep the original for speed.** At six DFlash2 rows it led both short prompts. oQ3h freed about 4 GiB of Metal allocations and tied oQ4h at nine of ten low-effort tasks. [Tiled prefill](#matched-first-id-results) reduced median first-ID latency for the 6,184-ID lookup to 7.93 s on oQ3h and 8.21 s on oQ4h. See [generation rates](#measured-generation) and [task results](#chat-and-reuse).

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
- [Metal kernels](../src/trellis.metal) apply a signed Walsh–Hadamard transform, unpack the code stream into dot products and apply the scaled output transform in blocks of 128. They read packed words with the byte-aligned file type. This avoids a full expanded weight copy. Each threadgroup covers 16 outputs. [Tiled prefill](#tiled-prefill) shares decoded values across up to eight input rows.
- Routed gate and up weights share the token’s rotation. The down projection uses each selected expert’s own input signs. The dense indexer can read just output channels 512–639. Sparse attention uses all 640. The existing router, rollback, PLE reads, DFlash2 and MTP head remain in the Qwen4 path.
- Format references include [FITQ sections 6–7](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md) by Morrowmake ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and [oMLX’s packed codes](https://github.com/jundot/omlx/blob/640b13b8636de7cfcf0ec0ec9ab467dc4537f99f/omlx/custom_kernels/trellis/codes.py) ([PR 6211](https://github.com/jundot/omlx/pull/6211)). Quench implements the layout directly in C and Metal. No model-supplied Python runs.

## Tiled prefill

The [original implementation](https://github.com/DeeStiz/quench/commit/1194bcf16b10af9832e73ca0132aeadcd5e0f576) decoded every packed tile again for every input row. The new path decodes once for up to eight rows. It applies to dense projections above eight rows and routed experts from 128 input tokens. Decode and short verification retain the original product kernel.

The router groups the eight selections per token by expert. The gate/up and down projections share the same list of slot indices. Gate/up reads the rotated token once per selection and down reads the corresponding expert activation. Both write to the original slots, so dispatch order cannot change the weighted sum. The last partial tile of an expert has invalid slots that never write. The maximum padding is seven slots per expert. The input transform groups each lane’s four adjacent values together across lanes for contiguous reads. Each dot product retains the original order of accumulation and SIMD reduction.

### What we tried

- A first eight-row implementation retained the old activation layout. On a single 6,184-ID oQ3h pilot it reduced first-ID latency from 11.57 to 9.62 s.
- Synthetic projections compared 2, 4, 8 and 16 rows. Two rows often won with the original layout. The revised layout improved the relative performance of eight rows. Having each SIMD group accumulate eight outputs instead of four cost more on most shapes. We retained four outputs per group and four groups per threadgroup.
- In two 2,048-ID trials the contiguous layout won both orders against the initial eight-row build. Thermal readings were fair throughout, so those timings are excluded. We also tried oQ3h at 127, 128, 256 and 512 IDs to exercise the routing threshold. Each exploratory pair matched all 16 IDs.
- [The kernel test](../tests/trellis_test.py) checks exact FP32 bits before the output rotation and BF16 rounding, alongside the dense NumPy comparison. Eleven input tokens exercise the tile tail. Shuffled routing ordinals cover both expert projections. The graph test checks all 380 signatures and 300 randomized barrier plans.

### Matched first-ID results

On the 48 GiB M5 Max, all three models produced the same 32 IDs as their respective controls on every launch. The timed comparison uses two eligible pairs per model, one pair in each order, on AC power. Values are medians for the 6,184-ID prompt with DFlash2, excluding model load. The table reports the maximum process high-water mark separately from the Metal allocation, which includes file-backed buffers.

| Model | [#185](https://github.com/DeeStiz/quench/commit/1194bcf16b10af9832e73ca0132aeadcd5e0f576) | [#186](https://github.com/DeeStiz/quench/commit/fc42042d33858a3837a59070802aae3c3178c463) | Time saved | Metal GiB, both | Process GiB, before / after |
| --- | ---: | ---: | ---: | ---: | ---: |
| abliterated oQ4 | 1.202 s | 1.224 s | −1.8% | 21.516 | 1.633 / 1.633 |
| oQ3h | 11.534 s | 7.932 s | 31.2% | 17.966 | 2.066 / 2.067 |
| oQ4h | 17.627 s | 8.206 s | 53.4% | 21.880 | 2.032 / 2.036 |

The primary still reached the first ID about 6.5 times faster than oQ3h and 6.7 times faster than oQ4h on this prompt. oQ3h saved 3.55 GiB of Metal allocation relative to the primary. The primary runs used the same inputs and settings in a separate window. The primary uses no trellis kernels. The faster build on that checkpoint changed with launch order, so the small median difference is inconclusive. A reverse-order pair had 64,908 host swapouts and was excluded. The cooled repeat is labeled `primary-retry`.

Scratch stayed at 1.153 GiB for both trellis models and 0.863 GiB for the primary. The draft counts also stayed fixed within each model. The original oQ3h process ended the second pair at fair thermal state. Both rows are marked ineligible. The `retry` series repeats the same candidate-first order after a longer cooldown. Page-ins and setup times varied with file residency. The candidate won in both eligible launch orders on each trellis checkpoint. These observations measure prefill on this prompt. They do not establish a change in decode throughput or 65K latency.

The `mtp` series checks depth-two MTP on a 512-ID prefix with batched verification, a 32,768-ID draft vocabulary and eight-ID copy matching. Each model matched its original 32 IDs. One pair per model is a correctness check only.

The candidate generator and Metal library have SHA-256 digests `96a48aee7ef2920a4189e4790bb2499e8972d07cab6dfaf4e9be4d55781b328e` and `27292a0417c20548bdb90b48fcc4cc5551d37661416ce138ff3b0caaed9af20f`. See [the original digests](#measured-generation) below.

The chat replay covered the primary and both trellis models. All 72 replies across 60 scored tasks and six lookup requests matched [#185](https://github.com/DeeStiz/quench/commit/1194bcf16b10af9832e73ca0132aeadcd5e0f576) on the returned choice and token usage, ignoring generated tool-call identifiers. This includes the six tool follow-ups. With low effort, the primary scored 7/10 and both trellis exports scored 9/10. With thinking disabled, the primary and oQ3h scored 1/10 and oQ4h scored 2/10. All three returned 7684 twice and reused all 6,184 prompt IDs on retry. The replay included fair thermal readings and serves only as a correctness check.

After deployment, each trellis model answered the live lookup correctly and reused all 6,184 IDs. The first deep calibration chose eight DFlash2 rows on the primary. After cooling, a second calibration chose six. The live server returned to abliterated oQ4 with BF16 KV and 131,072 positions and passed the health and chat checks.

### Reproduce the comparison

Keep the pinned model folders above. Put the original generator and its matching Metal library from `1194bcf` in `build/baseline/` before building the candidate. Use the [GPU procedure](../AGENTS.md) and the configured Python 3.15 environment. The harness renders the same depot question on every target and verifies that the 6,184 input IDs agree. Its optional shorter lengths use prefixes of that prompt.

```sh
make all build/stages.metallib build/chat_cli build/stage_device.dylib
quench-build benchmark --consumers-paused -- python3.15 tools/trellis_prefill.py \
  build/long.jsonl --pairs 2 --cooldown 12 --tokens 32
quench-build benchmark --consumers-paused -- python3.15 tools/trellis_prefill.py \
  build/retry.jsonl --after-first --pairs 1 --models oQ3h --cooldown 25 --tokens 32
quench-build benchmark --consumers-paused -- python3.15 tools/trellis_prefill.py \
  build/mtp.jsonl --pairs 1 --lengths 512 --tokens 32 --cooldown 3 --mtp
quench-build benchmark --consumers-paused -- python3.15 tools/trellis_prefill.py \
  build/primary.jsonl --pairs 2 --models abliterated-oQ4 --cooldown 6 --tokens 32
quench-build benchmark --consumers-paused -- python3.15 tools/trellis_prefill.py \
  build/primary-retry.jsonl --pairs 1 --after-first --models abliterated-oQ4 --cooldown 18 --tokens 32
```

[Trial data](../benchmarks/trellis-prefill-2026-12-14.csv) record process order, memory, thermal and swap counters, draft counts and SHA-256 of the complete little-endian ID arrays. Each before/after pair alternates launch order. Each launch uses a fresh process, greedy decoding, 2,048 maximum chunk, BF16 KV, six-row DFlash2, eight-ID copy matching and disabled autotuning. The first-ID timer starts after model setup and prewarming. A pair qualifies only if both runs have matching outputs, nominal thermal endpoints, normal pressure endpoints, no new host swapouts and peak footprint within 28 GiB. These generator runs use prompt length plus output budget minus one for capacity. The original chat observations below used a loaded 131,072-position server under different thermal conditions.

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

The generation and chat results below describe [the initial trellis build](https://github.com/DeeStiz/quench/commit/1194bcf16b10af9832e73ca0132aeadcd5e0f576). Use [tiled prefill](#tiled-prefill) for the subsequent comparison.

All 30 launches passed on AC power with normal pressure and nominal thermal endpoints, zero new host swapouts during each generation process and process footprints under 28 GiB. All 24 speculative runs matched their own plain controls on all 128 IDs. Different checkpoints answered differently on both prompts. The table shows ID/s after the first ID. The DFlash2 numbers are medians of three runs. Plain and MTP each have one observation per prompt.

| Model | Code plain / MTP / DFlash2 | Arithmetic plain / MTP / DFlash2 | DFlash2 first ID, code / arithmetic | Metal GiB | Peak process GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| abliterated oQ4 | 117.4 / 189.2 / **271.8** | 119.9 / 196.9 / **269.3** | 91 / 86 ms | 20.56 | 0.642 |
| oQ4h | 83.1 / 142.9 / 138.5 | 85.6 / 151.4 / 162.0 | 135 / 143 ms | 20.45 | 0.545 |
| oQ3h | 92.6 / 162.3 / 145.9 | 94.2 / 181.9 / 198.4 | 106 / 101 ms | 16.53 | 0.576 |

Memory columns cover short DFlash2 runs with the maximum process high-water mark across the six samples. Setup medians for code and arithmetic were 5.69 / 5.72 s, 6.16 / 5.73 s and 4.86 / 4.60 s respectively. Resident file pages varied across fresh processes. These are descriptive load times. With DFlash2 the primary accepted 66.3% of proposals, oQ4h 66.0% and oQ3h 61.7%. The corresponding output IDs per target call were 3.91, 3.85 and 3.39. oQ4h’s acceptance was close to the primary’s, yet plain decoding was already slower. This led to the [tiled prefill experiment](#tiled-prefill) above.

The following SHA-256 digests identify the measured build.

- Generator `87b343f622ed955b681318d47dd93448f1e2a9ec6bc1f017a92168fb347afb85`
- Server `588db144261d6ac5cc2339c4f11456f9c4a7f1c4f0e8f0173b106ccc73d583af`
- Metal `8097f98a6039509af2e23a544d8afc588c10f24fbeac105b7a407e8b42f99b57`

### Chat and reuse

One isolated server per model with 131,072 positions, BF16 KV, DFlash2 capped at six rows, 2,048-row chunks and a 2 GiB parking budget. We ran [the strict suite](../tools/reasoning_bench.py) with seed 117, temperature zero, top-p 0.95, top-k 20 and zero presence penalty. First pass with thinking disabled (256 output IDs per turn), then low effort (4,096). Each pass includes a two-turn tool request with a fixed inventory reply. No generated code or model-selected tools ran. The [earlier service audit](archive/engine-audit.md#task-results) also tested high and extra-high effort. These ten deterministic tasks overlap across passes.

The final prompt asks for the stored quantity for depot 0105 among 384 rows. It crosses the sparse attention threshold and multiple prefill chunks. The expected answer is 7684. The retry checks both identical text and the number of cached input IDs. One request pair per model is a functional check and a latency sample.

The [task rows](../benchmarks/trellis-tasks-2026-12-14.csv) include the number of turns, cache hits, outputs, client time and endpoint counters. Both trellis models passed the cache simulation and wrapping ring-buffer problems that the primary missed at low effort. All three missed the interval task. All three made the requested inventory call with the right arguments and returned just `173` at low effort. With thinking off they still made the call and computed the correct number, but included extra text and failed the parser. oQ3h included a stray closing thought tag. Several thinking-off responses also hit the smaller output limit. The two passes differ in both budget and reasoning setting.

| Model | Thinking off | Low effort | Low effort output IDs | Lookup, fresh / exact retry |
| --- | ---: | ---: | ---: | ---: |
| abliterated oQ4 | 1/10 | 7/10 | 3,444 | 1.339 s / 33 ms |
| oQ4h | 2/10 | 9/10 | 4,099 | 24.386 s / 66 ms |
| oQ3h | 1/10 | 9/10 | 3,885 | 18.820 s / 63 ms |

All three returned 7684 twice with zero cached IDs on the initial request and 6,184 of 6,184 on the retry. The table reports client time to the complete reply. Server diagnostics were enabled. Pressure stayed normal at sampled endpoints and there were no new host swapouts within the recorded tasks. Thermal readings rose from nominal to fair during oQ4h and stayed fair for oQ3h. These single, sequential chat observations are excluded from the matched speed comparison. They flag a substantial prefill cost worth addressing before considering large cold prompts. The small, related task set cannot establish a general quality ranking.
