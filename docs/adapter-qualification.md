# Adapter qualification, December 11–13, 2026

The later [engine audit](engine-audit.md#final-build) covers the matched 12 s result, [model opening](engine-audit.md#starting-a-model) and [branch and retry fixes](engine-audit.md#pipeline-checks). Opening an engine and switching through HTTP have different timing boundaries.

For Qwen4 host cache ownership and measured savings see the
[December 13 parking comparison](qwen4-sparse-trials.md#production-qwen4-parking).
The results apply to the NVFP4 DFlash2 workload shown there.

Apple M5 Max, 48 GiB, isolated GPU windows. These are local measurements. The chat server, CLI and synthetic tests exercise different configurations.

## Greedy output and speed

[Reproduction commands](benchmarks.md#adapter-comparisons). Three rounds per workload in alternating order, fresh native processes, NVFP4 KV, 64 generated IDs, no stop strings or sampling. Code, arithmetic and repeated records used the built-in messages. Median decode IDs/s counts 63 transitions after the first ID. All 63 requests returned every ID of the corresponding plain run. That tests agreement with the native greedy baseline. It does not score the answers.

| Adapter and mode | Code | Arithmetic | Repeated records | Accepted / proposed | Peak footprint GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkling plain | 83.9 | 83.8 | 72.3 | — | 0.698 |
| Inkling copies | 87.6 | 90.4 | 70.0 | 42 / 63 | 0.747 |
| Inkling DSpark | 49.5 | 76.1 | 60.4 | 357 / 1,365 | 0.878 |
| Inkling DSpark and copies | 48.9 | 78.2 | 61.1 | 354 / 1,386 | 0.879 |
| Qwen4 plain | 125.9 | 126.7 | 98.0 | — | 1.399 |
| Qwen4 MTP and copies | 230.4 | 245.0 | 284.6 | 387 / 471 | 1.469 |
| Qwen4 DFlash2 and copies | 271.2 | 300.7 | 288.5 | 450 / 621 | 1.512 |

The counts sum nine trials per mode, including copied proposals. Peak process footprint excludes much of the file-backed model and cannot size a machine. All trials reported thermal code 1 at both ends, with zero new host swapouts. Results are specific to these prompts, output length and precision. For Inkling try `--no-dspark` for this workload. The later automatic greedy policy is described in [fixed-token generation](fixed-token-generation.md).

| Checkpoint | Input lengths | Chunk cap | SHA-256 of sorted model hash map |
| --- | --- | ---: | --- |
| `lmstudio-community/Inkling-2-Mini-MLX-4bit` including `mtp.safetensors` | 28, 31, 2,330 | 1,024 | `1141188dfa0eba54c248991a88e04214ad1ea0e108870c4ae5e2361379540c64` |
| `Qwen4-35B-A3B-abliterated-oQ4-mtp` | 38, 42, 3,620 | 2,048 | `1f0464bee6f9170c74f90ad640421fb80f9f33201576ded49e832d9a1a9227ea` |

For each JSONL header hash `json.dumps(header["model"], sort_keys=True).encode()`. The header separately records `Qwen4-35B-A3B-Dflash2` file hashes for the Qwen4 comparison.

## Cold tool retrieval

Four fresh servers, each with one cold request followed by an identical retry. The [pinned request](dflash-performance.md#65536-token-tool-request) used 65,664 positions, DFlash2, presence penalty zero and oMLX tool descriptions. All eight calls returned `lookup_inventory` for Cedar in 28 tokens. The first request reused zero IDs and the second reused all 65,536. Client time ends at the first correct tool fragment. Engine first-ID time excludes HTTP and rendering.

| KV in run order | Cold s | Warm s | Cold first ID s | Cold end footprint MiB |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 | 14.003 | 0.156 | 13.82 | 2,965 |
| BF16 | 15.307 | 0.169 | 15.11 | 3,847 |
| BF16 | 15.492 | 0.176 | 15.29 | 3,847 |
| NVFP4 | 15.533 | 0.164 | 15.34 | 2,966 |

The host swapout counter stayed constant throughout and all request samples reported thermal code 0. These runs missed 12 s. The two NVFP4 runs span both BF16 results. The earlier thermal-code-1 timings and historical oMLX results are separate observations.

A separate NVFP4 trace over 32 chunks recorded 14.715 s in timestamp intervals. The largest first-kernel totals were `projection_128x64` (3.349 s), `affine_staged_q4_glu_dual` (2.670 s) and `attention_selected_fast_q4` (2.354 s). Profiling changes scheduling. A 128×128 projection trial preserved all 32 output IDs at 8K and 64K in three alternating pairs per size. Median 64K first-ID time moved from 18.162 to 17.850 s, with a slower final pair and little change at 8K. The trial was dropped.

## Conversation state and switching

- [Nemotron-H](../tests/nemotron_h_stream_test.py) on `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` matched fresh runs at aligned chunk boundaries with BF16 and NVFP4 KV. Coverage includes seed changes, retry, cancellation, live extension, fork, parking and a one-byte budget. The [HTTP test](../tests/nemotron_h_server_test.py) verified default greedy output, streamed reasoning, a tool round trip, seeded replay and exact cached counts.
- [Inkling](../tests/inkling2_park_test.py) matched uninterrupted output IDs and draft statistics for both conversations alternating through one parking slot with and without DSpark. The selected entry must leave the eviction pool before the outgoing conversation takes its slot.
- The [switch test](../tests/adapter_switch_test.py) used a 4,096-position NVFP4 server with `--strict-model --cache-tokenizers`, primary `nem` and alternates `ink`, `qw` and `missing` (nonexistent folder). Both six-switch sequences passed, one with `--no-dspark`. Failed tokenizer loads left the primary usable. With DSpark enabled, the first Inkling tokenizer load took 0.542 s. Cached tokenizers measured 0.000 s at millisecond resolution, but return switches took 4.70–5.44 s. Engine replacement remains above the two-second goal.
- [Qwen3.5 and ACE-Music](ace-music.md#validation-levels) cover seeded streaming, head restrictions, integrated synthetic parity and a real render. The [Qwen3.5 chat route](server.md#qwen35-text-chat) was added after this run.

## December 11 follow-up

The following tests used `f1ec1e8` as the baseline on the same 48 GiB M5 Max. The isolated windows ran one engine at a time. Measurements exclude setup unless indicated.

### Decoder work

The real ACE-Music-V1-Flash decoder processed the same saved 300×128 piano latent in six fresh processes, alternating baseline and candidate order across three pairs. The latent NPY SHA-256 was `cb02eacbced5e207dd0305dde92b16357d23c471af10771d49e539171358f9c8`. Use `quench-decode --model "$ACE_MODEL/decoder" --latent song.npy -o output.wav` from the checkout being measured.

| Version | Decode seconds | Median GPU seconds | Device MiB |
| --- | --- | ---: | ---: |
| Full chunks | 15.74, 15.73, 16.06 | 15.64 | 3,790.9 |
| [Bounded convolution input](audio.md#decoder) | 13.98, 13.97, 14.04 | 13.87 | 3,790.9 |

All six float WAVs had SHA-256 `615f7960ac017afc4be90e7b6879802228a6c7358ec2561416dc308765b5841b`. Median decode wall time fell 11.2%. The 12-second clip still took longer than playback. These times exclude LM and DiT work. Host swap usage stayed at 11,277.81 MiB at the boundaries. Thermal data was unavailable for the audio CLI. Two earlier convolution kernel variants showed little improvement and were dropped.

The synthetic suite passed eight decoder cases plus byte-exact partial seeks, including the final stereo sample alone. The integrated run matched 12 plan IDs, 400 music IDs and the full song latent, with 112.0 dB audio SNR and byte-identical WAV replay from codes.

### Qwen3.5 validation

`make qwen35-chat-test` compares text and IDs against the installed ACE LM template and tokenizer. `make qwen35-parity-test` requires GPU isolation. The 107 oracle checks passed. Synthetic MLX affine Q4 g32, Q4 g64 and Q8 g128 matrices matched their expanded BF16 controls on all eight output IDs and all per-step logits. Missing biases were rejected. A synthetic plain checkpoint with the large vocabulary passed HTTP chat, streaming, sampling and tool rejection. The [later real-weight check](#packed-qwen35-matrices) uses a plain text checkpoint.

### Qwen4 context and prefill

Two fresh NVFP4 DFlash2 runs with copies and 2,048-row chunks consumed the pinned 65,536-ID prompt twice in sequence as one 131,072-ID input. CLI first-ID times were 44.107 and 48.340 s, scratch 1,386,168,320 bytes, peak reported footprint 3.24 GiB excluding much file-backed memory. Both produced the same 32 IDs with no stops. Thermal codes were 0→1 and 1→1. This capacity experiment used a temporary vectorized Q4 kernel. It measures repeatability on a duplicated prompt.

On the original 65,536 IDs, swapping NVFP4 lookup tables for bit arithmetic and vectorizing the Q4 GLU unpack both preserved 32/32 IDs across three fresh pairs each. Median first-ID times were 16.856 vs 16.485 s for the lookup experiment and 20.273 vs 20.263 s for GLU unpack. Neither change shipped. These CLI measurements exclude tool parsing and HTTP.

The final build used the original Metal kernels. [The full-capacity test](../tests/qwen4_long_test.py) sent 131,072 IDs with DFlash2, NVFP4 and no stops. It matched all 129 outputs on exact retry, reusing the full prompt. The final ID needs no subsequent forward, so the request occupied 131,200 positions. Run `$PY tests/qwen4_long_test.py "$MODEL" "$DFLASH" prompt.json` in an isolated GPU window with the original 65,536-ID JSON array. The test duplicates it internally. This establishes capacity and replay for that configuration. Longer-context quality and other adapters at this length remain untested.

One final [tool request](#cold-tool-retrieval) with the original 65,536 IDs returned the correct Cedar call in 28 tokens. Time to first correct tool fragment was 17.892 s cold and 0.174 s warm. The retry reused all IDs. This single pair missed the 12 s cold target.

### Inkling automatic drafting

The earlier table forced depth seven. This run compared automatic verification widths with and without [low-acceptance backoff](fixed-token-generation.md) at 128 output IDs, NVFP4 KV and 1,024-row chunks. All 21 fresh processes agreed on every ID within each task. The plain control ran once per task. Three alternating pairs gave these median decode IDs/s.

| Workload | Plain control | Prior auto | Auto with backoff |
| --- | ---: | ---: | ---: |
| Code | 89.3 | 103.1 | 103.4 |
| Arithmetic | 84.4 | 157.5 | 155.8 |
| Repeated records | 85.9 | 116.7 | 115.5 |

An early fixed threshold reduced all three rates and was discarded. The final policy accounts for verification width. These workloads kept drafting and show no clear gain over prior automatic selection. The CPU selector test exercises suspension and recovery. The benchmark tool now includes the automatic mode separately from forced DSpark.

### Switching costs

On a 4,096-position NVFP4 server with strict names and tokenizer caching, [the switch test](../tests/adapter_switch_test.py) completed six switches and recovered from two missing-model requests. Times below are seconds on the second visit to each model, including engine replacement. Binding and prewarming are parts of open time. Logging these phases separates setup from prompt processing.

| Destination | Total | Close | Open | Bind | Prewarm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkling | 4.74 | 0.093 | 4.644 | 4.618 | 0.019 |
| Qwen4 MTP | 5.36 | 0.064 | 5.297 | 0.201 | 5.083 |
| Nemotron-H | 4.49 | 0.100 | 4.385 | 0.031 | 4.344 |

These switches missed the two-second goal. Touching mapped pages in parallel took 37.91 and 40.20 seconds for the first two switches and was stopped. Caching the Metal compiler and pipelines across engines produced no consistent win. Neither experiment is enabled.

## Engine follow-up

### Qwen4 intermediate prefill chunks

On the fast DFlash2 path, an intermediate chunk now stops the final attention layer after its K/V and index writes. Draft taps are captured before this point. The final chunk and MTP still run the full layer.

Three alternating pairs of fresh `quench-generate` processes used the oQ4 and DFlash2 weights above, NVFP4 KV, copies, 2,048-row chunks, 32 outputs and the pinned [tool input](#cold-tool-retrieval) or its first 8,192 IDs. The baseline was `b703669`. Order was baseline/candidate, candidate/baseline, baseline/candidate. Each length matched all 32 IDs and accepted draft counts in every run.

| Prompt IDs | Baseline first ID (s) | Candidate first ID (s) | Accepted | Peak footprint across both (GiB) |
| ---: | --- | --- | ---: | ---: |
| 8,192 | 1.844, 1.648, 1.684 | 1.544, 1.597, 1.660 | 19 | 1.56 |
| 65,536 | 17.362, 19.954, 22.712 | 15.625, 17.120, 23.062 | 20 | 2.33 |

Thermal codes stayed at 0 for the shorter input, rose from 0 to 1 on the third long run and stayed at 1. The last pair reversed the timing advantage. These data do not establish a sustained speedup. Host swap fell from 11,165.81 to 11,117.81 MiB. Process footprint excludes much file-backed memory.

An additional baseline/candidate pair with 1,023-row chunks on the short prompt matched every ID across partial index blocks. The 131,072-ID [capacity replay](#qwen4-context-and-prefill) also matched all 129 outputs. The first HTTP pair with this change returned the correct Cedar call in 28 tokens at 14.512 s cold and 0.165 s on exact retry. The rebuilt candidate returned the same call in 28 tokens at 14.117 and 0.155 s, again reusing all 65,536 IDs on retry. Both cold times exceeded the 12 s target.

### Switch read-ahead trial

Two more six-switch runs used the [same test](#switching-costs). Each recovered from both missing-model requests. Advising the first 128 MiB of each large mapped span increased the second Qwen4 switch from 5.73 to 6.85 s. Inkling was 5.06 vs 5.05 s and Nemotron-H 5.13 vs 4.90 s. Read-ahead was dropped. This trial missed the two-second target.

[The client test](../tests/adapter_switch_test.py) now compares a non-streamed reply on the first visit with the full streamed reply on the second visit, including reasoning and finish reason. All three matched. From request to first nonempty delta on the return visit, Inkling took 4.737 s, Qwen4 MTP 5.478 s and Nemotron-H 4.608 s. These times include prompt processing and the HTTP path.

### Packed Qwen3.5 matrices

The test checkpoint is `mlx-community/Qwen3.5-0.8B-4bit` at `da28692b5f139cb0ec58a356b437486b7dac7462`. Its single safetensors file has SHA-256 `f5a0d9dd3efa73510542a8023d610ff26be2b4b020d181cfc4bedaa1fcc5dd9e`. Run `make qwen35-checkpoint-test QWEN35_MODEL="$HOME/models/mlx-community/Qwen3.5-0.8B-4bit"` inside an approved isolated GPU window. The test writes a temporary expansion under `build/`, runs both engines in succession and exercises HTTP chat. This checks implementation parity for the text adapter. It does not grade language quality or exercise vision.

With 128 positions and 16-row chunks, the packed and expanded engines matched 32 generated IDs and all 7,946,240 BF16 logits. Metal allocation at open fell from 1,527,398,400 to 446,480,384 bytes (70.8%). This is `currentAllocatedSize`, not process RSS or peak memory. The 512-position server passed greedy, streaming, seeded sampling and tool rejection checks and answered `4` to `2 + 2`. Its own Jinja template and tokenizer matched all 16 chat cases, with six invalid requests rejected. No vision layers ran.

Synthetic Q4 and Q8 tests covered all three group sizes (32, 64 and 128), BF16 fallback matrices, full and restricted logits and rejection of missing biases. All 107 model checks, 37 op cases and 50 shared-session checks passed.

### Mixed-precision audio

Replayed the [saved 12-second piano latent](#decoder-work) with `quench-decode` in six fresh processes. Each run produced 576,000 stereo samples at 48 kHz. The three pairs ran FP32 first, fast first, then FP32 first. Wall times exclude loading, LM and DiT. Both modes reported 3,790.9 MiB device memory. Swap was 10,957.94 MiB at the measurement boundaries. The decoder CLI does not report thermal state.

| Mode | Decode wall (s) | Median GPU (s) | Median wall (s) |
| --- | --- | ---: | ---: |
| `b703669` FP32 | 14.03, 14.25, 14.17 | 14.00 | 14.17 |
| `--fast-decoder` | 1.05, 1.98, 1.73 | 1.38 | 1.73 |

The median ratio was 8.2× on this latent. Each mode repeated its own WAV bytes in all three runs. The rebuilt default decoder also matched the baseline byte for byte in 14.15 s. The integrated synthetic test measured 53.5 dB against FP32 with identical codes. Partial seeks matched the corresponding full decode in each mode. The fast float WAV had SHA-256 `ffa76ad6e9964e1a3c5523e4a05e0c46212966049a3707e17d056deccb36040f`. Compared with FP32, the samples were finite with 62.92 dB SNR, 0.000179 absolute error at the 95th percentile and 0.000794 maximum absolute error. This measures numerical differences on one clip. Listening quality and end-to-end generation speed require separate evaluation. [Both CLIs](audio.md#decoder) retain FP32 by default.

## Latency experiments

These December 11 tests used the 48 GiB M5 Max, one engine at a time, with `aefedf2` as the baseline. Fixed-ID medians use three pairs of fresh processes in baseline/candidate, candidate/baseline, baseline/candidate order. First-ID time starts after setup. Peak footprint excludes some mapped pages. Swap readings are host-wide.

### Qwen4 prefill and tool latency

A discarded 4,096-row chunk experiment changed the output IDs at both 8,192 and 65,536 input IDs. At the longer length the first ID took 14.537 s versus 13.323 s at 2,048 rows, with 2.09 versus 1.12 GB of scratch. Thermal state was nominal. The engine keeps the 2,048-row schedule.

A second trial used shifts for affine scale lookup and eight-value copies to pack expert inputs. It used the [pinned tool prompt](#cold-tool-retrieval) and its 8,192-ID prefix with oQ4, DFlash2, copies, NVFP4 KV, 2,048-row chunks and 32 outputs. All IDs and accepted draft counts matched in all 12 runs.

| Prompt IDs | Baseline first ID (s) | Trial first ID (s) | Accepted | Peak across both (GiB) |
| ---: | --- | --- | ---: | ---: |
| 8,192 | 1.783, 1.544, 1.602 | 1.533, 1.535, 1.557 | 19 | 1.57 |
| 65,536 | 13.804, 17.109, 17.853 | 14.269, 15.443, 18.356 | 20 | 2.33 |

Thermal state rose from 0 to 1 during the third long run and stayed there. The trial lost both long pairs with matching thermal states. The next baseline and trial servers took 18.905 and 19.031 s to the correct cold tool fragment, then 0.192 and 0.189 s with all IDs reused. Host swap stayed at 12,839 MiB.

We repeated the [same HTTP test](#cold-tool-retrieval) with NVFP4, `QUENCH_PROFILE_DRAFT=1` and a 30 s pause before **each** fresh server. Order was baseline/trial, trial/baseline, baseline/trial. All 12 calls returned the correct Cedar arguments in 28 tokens. Each retry reused all 65,536 IDs.

| Server | Cold tool delta (s) | Cold median (s) | Retry median (s) |
| --- | --- | ---: | ---: |
| `aefedf2` | 13.425, 13.205, 13.127 | 13.205 | 0.155 |
| Shift and pack | 13.083, 13.157, 13.036 | 13.083 | 0.156 |

All sampled thermal states were 0. End footprint was about 2,966 MiB, swap stayed at 12,823 MiB and host swapouts did not increase. We kept the change because it preserved the IDs and reduced cold latency in each cooled pair. The median difference was 0.12 s (0.9%). These runs missed 12 s. The earlier runs show why this small difference cannot predict sustained throughput.

### Explicit model selection

[`POST /v1/models/load`](server.md#selecting-a-model) lets a client start replacing the active engine when the user selects a model. The [test](../tests/adapter_switch_test.py) uses the [same model catalog](#conversation-state-and-switching) with tokenizer caching and 4,096 positions. It compares a non-streamed reply, a streamed reply that triggers a switch and a streamed reply after explicit selection. The client times the full load request and the wait for the first nonempty delta separately.

| Destination | Chat-triggered switch to first delta (s) | Explicit load (s) | Chat after load (s) | Combined (s) |
| --- | ---: | ---: | ---: | ---: |
| Inkling with DSpark | 4.659 | 4.785 | 0.099 | 4.884 |
| Qwen4 MTP | 6.532 | 5.467 | 0.095 | 5.562 |
| Nemotron-H | 4.886 | 4.651 | 0.058 | 4.709 |

All nine switches succeeded. Greedy replies matched on each model. Reselecting the active ID preserved exact prompt reuse on all three. Malformed, unknown and missing-model requests left the service usable. The server reported no thermal data. Swap fell from 12,855 to 12,847 MiB. This single sequence shows how much work a picker can overlap with typing. It provides no evidence of a faster engine load. Every full switch exceeded two seconds.

### Qwen3.5 packed decode

The packed reader now shifts indices for the supported power-of-two groups and bit widths. This removes 64-bit integer divisions from the inner loop while retaining BF16 rounding.

The [checkpoint test](#packed-qwen35-matrices) also passed with `QWEN35_MODEL="$HOME/models/mlx-community/Qwen3.5-4B-4bit"` at `0e7ffd5c629ef7719d4cbc04069232580bfa9d9c` (safetensors SHA-256 `5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db`). The packed engine matched all 32 generated IDs and 7,946,240 logits against the BF16 expansion. Metal allocation at open fell from 8,468,381,696 to 2,424,422,400 bytes (71.4%). The 512-position HTTP test covered streaming, seeded sampling and tool rejection. The arithmetic reply was `4`.

Both [0.8B](#packed-qwen35-matrices) and 4B ran with their original 4-bit weights, BF16 KV, 512-row chunks and 96 greedy outputs. The code input was the native non-thinking chat rendering of “Write a Python coroutine to merge two ordered async iterators. Include a small test.” The second input was the first 512 fixed IDs of the tool prompt, used here as a throughput workload. Each row matched all 96 output IDs across six runs.

| Size and input | First ID (s), before → after | Decode IDs/s, before → after | Peak GiB, before → after |
| --- | ---: | ---: | ---: |
| 0.8B code, 28 IDs | 0.052 → 0.026 | 78.0 → 414.3 | 0.55 → 0.55 |
| 0.8B fixed, 512 IDs | 0.606 → 0.215 | 67.5 → 339.3 | 0.59 → 0.59 |
| 4B code, 28 IDs | 0.267 → 0.080 | 12.2 → 123.2 | 2.39 → 2.39 |
| 4B fixed, 512 IDs | 5.080 → 1.367 | 12.7 → 102.6 | 2.50 → 2.48 |

All 24 runs recorded thermal state 1 at both boundaries. Swap fell from 12,839 to 12,823 MiB. Every pair improved on both prompts. These rates apply to the two packed Q4 checkpoints. Q8 has synthetic correctness coverage only.

### Qwen3.5 staged prefill projections

On December 19, 2026, packed Q4 and Q8 projections with at least 16 rows and K and N divisible by 64 moved from `q35_affine_linear`, which rereads the weights for every 8 rows, to `affine_staged_rows_q4/q8`. That kernel uses the 64×64 matrix-unit tiles of `affine_staged_q4` over exactly M rows, so the scratch plan is unchanged. Decode steps, narrow outputs such as the GatedDeltaNet `a`/`b` gates, restricted heads and BF16 matrices keep their kernels. A staged row rounds differently from the row kernel, so a token-at-a-time prefill no longer gives a chunked prefill's bits on packed checkpoints. Within one route, each staged row is still independent of M and the chunk split. `make qwen35-checkpoint-test` therefore compares packed and expanded engines with 8-row chunks.

Against `ba97a91`, 0.8B, 4B and Sabi-Noema 1.5 matched all greedy IDs on an 80-ID prompt (32 outputs) and a 3,000-ID prompt with 1,024-row chunks (16 outputs). With the 3,000-ID prompt, 2 outputs, one warm-up per arm and 4 A,B,B,A pairs of fresh processes, median prefill went from 356.2 to 1,861.0 IDs/s on 4B and from 38.2 to 280.3 IDs/s on Sabi. Every run had thermal state 1 and no swapouts ([decision](experiments.md#december-19-2026-affine-projection-routing)). Other sessions loaded the host during the window. These rates cover the two Q4 checkpoints at that prompt length.

### Shared 256-channel attention

The installed Qwen3.5 0.8B and 4B models, ACE and NemoChonk all have attention heads with 256 channels. Telling the Metal compiler that each lane has eight values lets it unroll the dot product and value update in `q35_attention`. Other widths keep the runtime loop bounds. Both variants use the same BF16 loads, key order, FP32 online softmax, eight SIMD groups and final merge. The [sparse stage](nemochonk.md#sparse-attention-on-the-m5-max) handles later NemoChonk rows separately.

On December 18, 2026 we used a 48 GiB M5 Max on macOS 27.2.1 to compare the [control](https://github.com/DeeStiz/quench/commit/8ca3e476e3f8adbe87f0a375b3e3d27533e338c6) metallib with a version that changes just this kernel. Their SHA-256 digests start with `16e206bc065e` and `c20c3b964265` respectively. The [stage measurements](../benchmarks/qwen35-attention-2026-12-18.csv) cover causal and bidirectional masks, prefill after a cached prefix, one, two and four KV heads, and every supported width. All 36 outputs matched bit for bit in two runs. Each shape used one warmup submission and the median of 17 timed submissions. A second series used 31. A submission contains six copies of the stage at 64 rows or fewer and one otherwise. Both times are per dispatch. GPU time comes from Metal command buffer start and end timestamps. Wall time runs from the start of encoding through the completion notification. The order of the two libraries alternated by shape. All endpoints recorded normal memory pressure, nominal thermal state and no swapouts.

| Causal prefill, 2,048 rows | Control GPU (ms) | Specialized GPU (ms) | Control wall (ms) | Specialized wall (ms) |
| --- | ---: | ---: | ---: | ---: |
| 8 queries per token, 2 KV heads | 21.85 | 5.86 | 22.06 | 6.00 |
| 16 queries per token, 4 KV heads | 43.48 | 11.69 | 43.71 | 11.88 |
| 16 queries per token, 1 KV head | 43.50 | 11.69 | 43.74 | 11.90 |

These medians are from the first series. Across all eleven 256-channel cases with at least 512 query rows, the median ratio of candidate to control GPU time was 0.268, then 0.286. The corresponding wall time ratios were 0.272 and 0.304. The 14 narrower cases retained the runtime loop. Their median GPU time ratios were 1.009 and 1.010. Individual small dispatches varied. For example, the 64-row 8/2 case took 187.46 → 59.20 µs on the GPU in the first run and 50.23 → 58.71 µs on repeat.

Build both checkouts with `make stage-probe build/chat_cli build/quench-generate`. From the candidate, after pausing consumers and draining the service, run the [stage comparison](../tools/qwen35_attention_bench.py) with `baseline` set to the control build directory. For the repeat use `--trials 31` and another output file. For Metal validation use `--small --trials 1` with the API and shader validators enabled.

```sh
quench-build benchmark --consumers-paused -- sh tests/qwen35_gpu_guard.sh \
  python3.15 tools/qwen35_attention_bench.py "$baseline/stages.metallib" \
  build/stages.metallib build/qwen35-attention.jsonl
```

On the two packed Q4 checkpoints above, identical binaries loaded the two Metal libraries. The [paired trials](../benchmarks/qwen35-shared-2026-12-18.csv) used fresh processes with BF16 KV, no drafts, no autotuning, 2,048-row chunks, a capacity of input length plus 47 and 48 greedy outputs. Time to the first ID starts after setup. Decode counts the next 47 IDs. The CSV includes full process time, Metal allocation, scratch and peak physical footprint. We did not measure wired bytes separately. ID hashes cover little-endian uint32 arrays.

Use the code and reasoning inputs from [adapter_bench.py](../tools/adapter_bench.py). For the other cases, render one user message with `enable_thinking=false` through `build/chat_cli`, then take the first 256, 2,048 or 4,096 IDs. Both tokenizers have SHA-256 `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4`.

```python
records = "".join(f"record {i:06d} value {i*73:06d}\n" for i in range(820))
content = "Find the matching record.\n" + records + "Give the value of record 000113."
```

Within an exclusive benchmark window, pass each array to `build/quench-generate "$model" --metallib "$library" --ids-stdin --chunk 2048 --tokens 48 --no-autotune`. Start with a warmup pair, candidate first, then four pairs, reversing the order each time. Before each process wait at least two seconds for 0.8B, three seconds for 4B, and require nominal thermals and normal memory pressure. Discard both times if either run leaves those states at the measurement boundaries, swapouts increase or the footprint exceeds 28 GiB. Check every output ID even in excluded pairs.

| Checkpoint and input | Pairs | First ID (ms) | Decode (IDs/s) | Peak GiB |
| --- | ---: | ---: | ---: | ---: |
| 0.8B code | 4 | 23.18 → 23.27 | 422.75 → 425.72 | 0.55 → 0.55 |
| 0.8B reasoning | 4 | 24.41 → 24.42 | 419.78 → 426.07 | 0.55 → 0.55 |
| 0.8B 256 | 4 | 112.53 → 110.58 | 385.15 → 417.48 | 0.57 → 0.57 |
| 0.8B 2,048 | 4 | 924.39 → 828.05 | 235.62 → 348.94 | 0.73 → 0.73 |
| 0.8B 4,096 | 4 | 2,096.86 → 1,715.30 | 162.50 → 291.66 | 0.75 → 0.75 |
| 4B code | 4 | 76.15 → 76.10 | 128.53 → 129.42 | 2.39 → 2.39 |
| 4B 256 | 4 | 563.70 → 560.06 | 124.02 → 128.17 | 2.43 → 2.43 |
| 4B 2,048 | 4 | 4,724.23 → 4,470.70 | 97.12 → 117.95 | 2.77 → 2.77 |
| 4B 4,096 | 2 | 10,380.64 → 9,381.24 | 77.81 → 108.30 | 2.83 → 2.82 |

All 90 processes agreed with the control on all 48 IDs for each case. The table shows medians, control → candidate. All kept samples had nominal thermals, normal pressure and zero swapouts. Both excluded measured pairs changed thermal state during the control. That left only the two control-first pairs for 4B at 4,096. The small code and reasoning differences do not establish a speed change. In a separate check, each packed model matched all 32 IDs and 7,946,240 BF16 logits from its expanded weights.

NemoChonk KS33mg retained all 24 generated IDs, logits and first-layer values per prompt on eight inputs from 9 to 3,583 IDs, including both sides of the 2,048-key boundary. Capacity was 4,096 with 512-row chunks. The 51 attention tests passed. The synthetic ACE DiT continuation check at forwards 0, 8 and 15 had a worst per-block error ratio of 1.02 relative to the MLX BF16 reference, both compared with FP32.

### Full music pipeline

The [12-second piano prompt](ace-music.md#validation-levels) used real ACE-Music-V1-Flash weights, seed 42, 15 AB3 steps and `--fast-decoder` in both builds. Only the candidate enabled `--fast-dit`. Each fresh `quench-music` process generated the plan, music codes, latent and stereo WAV. The CLI measures total time from text preparation through WAV close, including model loading. DiT time covers conditioning and denoising. The CLI does not report thermal state.

| Mode | DiT times (s) | Total times (s) | Median total (s) |
| --- | --- | --- | ---: |
| Fast decoder | 8.65, 8.20, 8.29 | 16.59, 15.12, 15.19 | 15.19 |
| Tiled DiT and fast decoder | 3.21, 4.31, 3.21 | 10.37, 11.94, 10.10 | 10.37 |

Median total fell 31.7%. All six runs produced identical plan and music dumps (300 codes). Each mode repeated its own latent and WAV bytes three times. With the decoder held fixed, the tiled latent had cosine similarity 0.999947 to the original. The 48 kHz stereo WAVs differed by up to 0.09044 per sample. Swap stayed at 12,983 MiB during the first pair and 12,823 MiB during the other two.

For two more `[Instrumental]` prompts, `quench-music` used standard projections, FP32 decoding and `--max-duration 8`. Each generated 200 codes and 384,000 stereo frames. We replayed the latent with `quench-decode --fast-decoder` and the saved condition, noise and music codes with `quench-dit --fast-dit`.

- Seed 71 requested “Instrumental breakbeat at 120 BPM, close dry kick and snare with sharp hi-hat transients and a deep electric bass riff, no vocals.”
- Seed 72 requested “Slow legato string quartet in E minor at 68 BPM, a high violin melody above sustained viola and cello, gentle crescendos, no vocals.”

| Prompt | Fast decoder vs FP32, WAV SNR | Tiled vs standard DiT, latent cosine | Tiled vs standard DiT, WAV SNR |
| --- | ---: | ---: | ---: |
| Piano | 62.93 dB | 0.999947 | 27.00 dB |
| Drums | 64.12 dB | 0.999957 | 30.86 dB |
| Strings | 61.86 dB | 0.999944 | 26.91 dB |

The decoder comparison uses identical latents. The DiT comparison uses the fast decoder on both sides. All WAVs were finite. The drum prompt exceeded full scale even in the FP32 reference (peak 1.021, fast decoder 1.022, both options 1.016). Allow headroom before converting the float samples to integer PCM. These comparisons measure numerical differences. They do not establish perceptual equivalence or independent upstream real-weight parity. Both options remain off by default.

## Qwen4 expert row gather

On the same M5 Max, `6f8463f` was the control. We used the [65,536-ID tool prompt](#cold-tool-retrieval), DFlash2, copies, NVFP4 KV and 2,048-row chunks unless specified.

The [prefill trace](benchmarks.md#adapter-comparisons) recorded 14.945 s over 32 chunks. Intervals beginning with `projection_128x64` accounted for 3.483 s, `affine_staged_q4_glu_dual` 2.692 s, `attention_selected_fast_q4` 2.285 s, `affine_staged_q4` 1.321 s and `pack_tokens` 0.131 s. Each interval can include other operations. Precise timestamps change scheduling and prevent PLE overlap. One slow chunk at position 61,440 affected the totals.

The [row map](native-engine.md#the-c-graph-above-8-rows) replaces the expanded expert inputs. [The stage test](../tests/stage_test.py) compares the forward and inverse maps and every BF16 gate/up result against a materialized input with 16- and 32-row tiles, shuffled routes and a one-row tail per expert.

The initial gather trial matched all 32 output IDs and draft counts on 2,201 IDs in 1,023-row chunks, 8,192 IDs and 65,536 IDs. Scratch at 65,536 fell from 1,117,732,864 to 983,515,136 bytes, saving 128 MiB. At 8,192 the same saving took scratch from 916,406,272 to 782,188,544 bytes. The shorter partial-chunk test saved 64 MiB. All reported thermal states were 0 and host swap held at 11,908 MiB.

### Sparse KV and dense projection trials

The NVFP4 sparse prefill kernel now expands two E2M1 values at a time in registers. Their sign, exponent and mantissa bits move into two FP16 lanes. Multiplying by 16,384 restores the exponent bias before applying the group scale. This preserves the half-precision rounding point. The stored cache and the decode kernels are unchanged.

The register conversion matched the table lookup on 262,144 synthetic half values. A separate synthetic GPU test used 2,048 queries, two KV heads, 512 randomly selected complete blocks per query and 12 interleaved timings per variant. Every BF16 output matched at each starting position.

| Start position | Table median (ms) | Register median (ms) |
| ---: | ---: | ---: |
| 2,048 | 6.449 | 6.179 |
| 32,768 | 6.880 | 6.489 |
| 63,488 | 7.041 | 6.630 |

A branchless selection between normal and subnormal values also matched but took 11.67–12.10 ms. We dropped it. Dense projection trials varied tile order and dimensions across five shapes at 2,048 rows. The best 2,048 × 8,192 projection median moved from 1.070 to 1.066 ms across 18 samples per variant. Larger 128 × 128 tiles took 1.131 ms. We kept the existing projection schedule. These isolated timings exclude engine overhead.

### Combined prefill checks

The combined build passed 38 stage tests, eight hyper-connection fusion comparisons and 12 verification cases. [DFlash2 replay](../tests/dflash_test.py) passed with 2,048-row NVFP4 and 513-row BF16 chunks, including ring wrap, parking, branching and seeded sampling. On [131,072 prompt IDs](../tests/qwen4_long_test.py), the exact retry matched all 129 output IDs.

Fixed-ID checks used fresh processes at thermal state 1 and 11,844 MiB host swap. Each 8,192-ID run matched 32 outputs and 19 accepted drafts. Order was control/candidate, candidate/control, control/candidate. On the full prompt one candidate/control pair matched 96 outputs and 53 accepted drafts. Scratch savings matched the gather-only trial. The first-ID measurements exclude engine setup. They do not establish a sustained speedup.

| Prompt IDs | Control first ID (s) | Combined first ID (s) | Peak footprint GiB, control → combined |
| ---: | --- | --- | ---: |
| 8,192 | 1.688, 1.814, 1.813 | 1.743, 1.736, 1.783 | 1.56 → 1.44 |
| 65,536 | 17.450 | 15.876 | 2.33 → 2.20 |

For client latency we repeated the [pinned HTTP test](#cold-tool-retrieval) with `QUENCH_PROFILE_DRAFT=1` and one cold tool request and exact retry per fresh server. Both builds used the same 65,664-position capacity, NVFP4 KV and DFlash2. The order within three pairs was control/candidate, candidate/control, control/candidate.

With a 30 s pause per server, the first pair remained at thermal state 1 (17.158 vs 15.002 s cold). The next pairs recorded state 0 (14.752 vs 12.750 and 13.074 vs 12.672 s). Host swap fell from 11,844 to 11,748 MiB with no new swapouts. All 12 calls returned the correct Cedar arguments in 28 tokens. Mixing thermal states makes an overall speed estimate unreliable.

We then waited at least 45 s before each launch and checked thermal state every five seconds until nominal. The third launch waited 100 s. All six servers started at state 0. The last candidate ended at 1. All 12 calls again returned the correct 28-token tool result with zero reused IDs cold and all 65,536 on retry.

| Pair | Control cold (s) | Combined cold (s) | Control retry (s) | Combined retry (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 14.531 | 14.297 | 0.165 | 0.175 |
| 2 | 14.556 | 13.419 | 0.157 | 0.157 |
| 3 | 15.398 | 14.320 | 0.229 | 0.161 |
| Median | 14.556 | 14.297 | 0.165 | 0.161 |

The first control logged 87,905 page-ins by the end of the cold request. The candidate also won the other two pairs. Host swap rose from 11,716 to 12,997 MiB during this repeat. End-of-request footprint was about 2,966–2,970 MiB for the control and 2,838–2,842 MiB for the candidate. Memory pressure and thermal changes limit the speed conclusion. The cold median fell 0.259 s in this repeat. The fastest candidate across both series took 12.672 s, above the 12 s target.

### Narrow Q4 expert tiles

On December 13, 2026 the control was `009d4db`. The fast path now computes 32 output channels per threadgroup instead of 64. Four threads unpack each 64-value weight row, each handling 16 codes. The gate and up projections share the same activations and keep the original accumulation and BF16 rounding order. Threadgroup storage fell from 18 to 12 KiB. The distinct kernel name makes an incompatible library fail lookup instead of launching a 64-column shader on a 32-column grid.

On the 48 GiB M5 Max, 15 synthetic comparisons used 256 experts with K = 2,048, N = 512 and groups of 32, 64 and 128. Each group covered skewed assignments at 65, 512 and 2,048 rows, plus uniform random and full 64-row runs at 2,048. All output words matched. Over 31 interleaved timings per variant the kernel medians fell by 7.2–14.6%. Group 64 with 2,048 skewed rows went from 1.880 to 1.647 ms. [The regression test](../tests/stage_test.py) also compares both row maps with a packed reference at N = 512. API validation passed. Shader instrumentation doubles the packed reference's storage beyond the device's 32 KiB limit, so we compared the instrumented fast path separately with saved reference outputs.

For the [pinned tool prompt](#cold-tool-retrieval) we used its first N IDs, the original oQ4 checkpoint, NVFP4 KV, DFlash2 capped at four rows with copies, 2,048-row chunks and no autotuning. Each pair alternated the launch order of fresh generator processes. Times in seconds are medians to the first ID after engine setup. All pairs matched every generated ID, draft count and scratch size. The shorter cases improved in all 12 pairs at nominal thermal state with zero swapouts.

| Prompt IDs | Pairs × output IDs | Control | 32 channels | Scratch MiB |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 4 × 32 | 0.3873 | 0.3755 | 732 |
| 8,192 | 4 × 32 | 1.5159 | 1.4819 | 746 |
| 11,355 | 4 × 32 | 2.3420 | 2.2935 | 746 |
| 65,536 | 2 × 96 | 13.7416 | 13.5970 | 938 |

The 65,536-ID generator runs were consecutive without cooling. The first pair slowed from 12.791 to 13.352 s and the second improved from 14.693 to 13.842 s. Thermal state rose from 0 to 1, peak process footprint stayed within 2.21 GiB and no swapouts occurred. Use these runs for correctness only. All four runs accepted 47 of 124 drafts. Separate one-pair checks also matched 64 IDs each with Swift oQ4e (4,096 and 8,291 prompt IDs) and original oQ4 with MTP depth two, BF16 KV and 1,023-row chunks (2,101 and 4,117 IDs).

The [HTTP test](#cold-tool-retrieval) used fresh servers, capacity 65,664, zero presence penalty, oMLX tool descriptions and `QUENCH_PROFILE_DRAFT=1`. Each launch followed at least 45 seconds of cooldown to nominal thermal state. Order was control/candidate, candidate/control, control/candidate. Timings start at the client after server readiness and end at the first correct tool fragment. All 12 requests called `lookup_inventory` for Cedar in 28 tokens. Cold requests reused zero IDs. Exact retries reused 65,536. Footprint at request end was 2,834–2,840 MiB, thermal state stayed nominal at the boundaries and host swap held at 14,325 MiB with no swapouts.

| Pair | Control cold (s) | 32 channels cold (s) | Control retry (s) | 32 channels retry (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 12.6004 | 12.2709 | 0.1474 | 0.1458 |
| 2 | 12.4792 | 12.2303 | 0.1449 | 0.1449 |
| 3 | 12.7972 | 12.2088 | 0.1481 | 0.1445 |
| Median | 12.6004 | 12.2303 | 0.1474 | 0.1449 |

The cold median fell 2.9%. Even the fastest run was above the 12 s target. The retry difference is too small for a speed claim.

### Narrow NVFP4 attention accumulators

On December 13, 2026 we compared against `62c3244` on the same M5 Max. The sparse prefill kernel handles eight heads per KV group. It now carries just those eight rows of the 16-row Metal tensor accumulator between tiles. It restores the unused rows as zero for the next multiply. Row addresses are 32-bit byte offsets within one cache head (at most 131,200 × 160 bytes). Only the last partial tile needs a causal mask. The cache layout, block choices, softmax order and decode kernels are unchanged.

[The stage test](../tests/stage_test.py) checks representable values against the BF16 kernel across the 512-block boundary, including a padded stride, nonuniform attention and all four block tails. API and shader validation passed for the sparse cases with both Metal 4.0 and 4.1. A separate same-buffer comparison to the prior NVFP4 kernel matched all 25,939,968 output words. The synthetic fixture used two KV heads, a stride of start + rows + 21 and up to 512 randomly selected complete blocks sorted in causal order per query.

| Start | Rows | Paired timings | Prior median (ms) | New median (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 89 | 9 | 0.281 | 0.274 |
| 2,015 | 100 | 9 | 0.632 | 0.617 |
| 2,048 | 2,048 | 31 | 6.044 | 5.186 |
| 32,768 | 2,048 | 31 | 6.435 | 5.545 |
| 63,488 | 2,048 | 31 | 6.549 | 5.636 |

The new kernel won all 93 shuffled full-chunk pairs. For whole-generator checks we used the [same settings and inputs as the expert comparison](#narrow-q4-expert-tiles) above. Three alternating pairs per length produced identical 32-ID continuations, draft statistics and scratch sizes at nominal thermal state without swapouts. Median time to first ID fell from 0.729 to 0.719 s at 4,096 prompt IDs, 1.466 to 1.419 s at 8,192 and 2.322 to 2.278 s at 11,355. The first control at 4,096 took 1.204 s. Scratch stayed at 746 MiB and peak process footprint was below 1.47 GiB. Separate one-pair checks matched all 64 generated IDs with Swift oQ4e at 8,192 and original oQ4 at 6,221 with MTP depth two and 1,023-row chunks.

Two further alternating pairs with all 65,536 IDs matched every one of 96 generated IDs and accepted 47 of 124 drafts each. Scratch stayed at 938 MiB. Peak footprint was below 2.21 GiB, excluding much file-backed memory. Without cooldown the first pair took 12.551 vs 12.880 s to the first ID and the second took 14.732 vs 13.509 s. Thermal state rose from 0 to 1 with no swapouts. Use these pairs for correctness only.

The [pinned 65,536-token HTTP test](#cold-tool-retrieval) used the expert test's server flags, one cold request and one exact retry per fresh process, reversing launch order every pair. We waited at least 45 s and for nominal thermal state before each launch. All 16 calls returned `lookup_inventory` for Cedar in 28 tokens, with zero reused IDs cold and 65,536 on retry. Footprint at request end was 2,834–2,839 MiB. Thermal state stayed nominal at the boundaries and swap stayed at 14,301 MiB without swapouts. The last candidate had about 328 MiB of compressed process memory at the end of the cold call.

| Pair | Prior cold (s) | New cold (s) | Prior retry (s) | New retry (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 12.2265 | 11.9826 | 0.1442 | 0.1454 |
| 2 | 12.2466 | 12.0145 | 0.1452 | 0.1455 |
| 3 | 12.2582 | 11.9874 | 0.1444 | 0.1449 |
| 4 | 12.3131 | 12.1687 | 0.1460 | 0.1456 |
| Median | 12.2524 | 12.0009 | 0.1448 | 0.1454 |

All four cold pairs improved, for a 2.1% lower median. Two of four runs beat 12 s. The median missed by less than a millisecond, well inside run-to-run variation. Repeated calls measured a similar 145 ms with both builds.

### Parallel expert offsets

On December 13, 2026 we compared against `f605532` on the 48 GiB M5 Max. One thread per expert computes the counts of padded tiles and runs of up to 64 rows. An exclusive sum in each SIMD group followed by a scan of eight subtotals gives each expert its own output range. This keeps the order, bit packing and buffer sizes of the serial loop. The new kernel names require the matching Metal library.

[Stage tests](../tests/stage_test.py) compare bases, tile owners, total rows, run count, packed entries and trailing sentinels against a CPU reference, including zero rows, 31/32 and 127/128 expert boundaries and concentrated assignments. API and shader validation passed with Metal 4.0 and 4.1. The C and Python graphs matched on both banks for 9, 33, 65 and 2,048 rows, with and without final logits. Plain decode and MTP depths one through three matched all 243 state buffers.

Across 20 input shapes (16- and 32-row tiles, 0–2,048 rows), the parallel kernel took less time from encoding through completion in 619 of 620 shuffled pairs. We timed 48 dispatches with barriers per sample, 31 pairs per shape. For 2,048 rows and 16-row tiles, median time per dispatch fell from 43.37 to 10.60 µs with skewed random assignments and from 42.16 to 5.14 µs with uniform random assignments. A separate run using command-buffer GPU timestamps won all 620 pairs. GPU medians for the same two shapes fell from 39.93 to 7.50 µs and from 38.54 to 1.41 µs.

With parallel offsets alone, 32 generator runs on 2,048, 4,096, 8,192 and 11,355 prompt IDs matched all 16 generated IDs, draft counts and scratch sizes. Median changes varied from 0.25% slower to 1.24% faster. Separate pairs matched 48 IDs per case with MTP depth two on 2,052 and 6,221 IDs using 1,023-row chunks, and with DFlash2 on Swift oQ4e at 8,192. Two full 65,536-ID pairs matched all 96 IDs, 47 of 124 accepted drafts and 938 MiB of scratch. Those longer generator checks reached thermal state 1 without swapouts.

The [cold tool protocol](#narrow-nvfp4-attention-accumulators) with cooling and a four-row ceiling gave 12.0191 s before and 12.0617 s after across four alternating pairs, with retries at 0.1458 and 0.1460 s. The individual cold pairs in seconds were 12.0457 → 12.2780, 12.0484 → 12.0773, 11.9907 → 12.0460 and 11.9925 → 11.8772. All 16 calls returned the correct 28-token call with zero cached IDs cold and 65,536 on retry. Peak process footprint was below 2,840 MiB, thermal state stayed nominal at request boundaries and no swapouts occurred. We saw no consistent long-prompt benefit.

For partial chunks we also reduced per-expert padding from 32 to 16 rows on the same Q4 and Q8 down-projection layouts that already used 16 at 2,043–2,048 rows. The fused gate/up path starts at 64 rows. Shorter chunks, BF16 and other layouts keep their previous grouping. Each active expert has at most one partial 64-row run.

We compared the original, 16-row padding alone and both changes, rotating and reversing the order over six fresh-process rounds per prompt. We used the [Q4 tile generator settings](#narrow-q4-expert-tiles) and 16 output IDs. The table gives median milliseconds from generation start to the first ID, excluding model setup.

| Prompt IDs | Original | Less padding | Both | Scratch MiB before → after |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 60.71 | 57.09 | 56.22 | 149.5 → 109.5 |
| 129 | 83.19 | 79.32 | 78.14 | 193.7 → 153.7 |
| 256 | 106.90 | 101.99 | 101.20 | 261.7 → 221.7 |
| 513 | 156.31 | 149.95 | 148.45 | 350.0 → 310.0 |
| 768 | 178.12 | 173.66 | 172.21 | 428.0 → 428.0 |
| 1,024 | 215.54 | 211.77 | 208.45 | 428.0 → 428.0 |
| 1,496 | 345.02 | 336.40 | 334.58 | 638.0 → 558.0 |
| 2,042 | 383.16 | 377.25 | 375.83 | 732.0 → 732.0 |

Less padding alone won 46 of 48 comparisons against the original. Parallel offsets won 42 of 48 against less padding alone. Together they won all 48 against the original, with identical output IDs and draft statistics across all 144 runs. Scratch falls when a buffer crosses an allocation size class. Peak process footprint stayed below 1.36 GiB. Thermal state went from nominal to fair, with no swapouts. This short-prompt result is the reason for adopting both changes.

The experimental generator linked the same compiled graph object in a different order. With the regular Makefile build, another three alternating pairs at each length except 768 won 20 of 21, with median improvements of 3.1–7.3%. Peak footprint was 1.36 GiB. Thermal state changed from nominal to fair on the final pair without swapouts. All 42 runs matched both IDs and draft counts. The regular build also matched 48 output IDs each on Swift at 65, 513, 1,582 and 8,291 prompt IDs, and original oQ4 with BF16 KV, MTP depth two and 1,023-row chunks at 2,101 and 4,117. C and reference graphs agreed on 36 cases at 63, 64, 65, 129, 513, 1,024, 1,496, 2,042 and 2,043 rows.

### Sparse index selection

On December 13, 2026 we compared the same M5 Max with `4879879`. A selector finds the 512 greatest scores of completed four-token blocks. It returns the block indices in increasing order, breaking cutoff ties in favor of the earliest blocks. Rows cannot attend to future blocks or to a partial block in the selection step.

Each radix pass counts higher bins with a SIMD scan. A second scan combines two 16-bit counts per slice of the row, one for greater scores and one for ties. The 131,200-position cap bounds their sum to 32,800. Wider groups keep membership in two 64-bit masks per thread when the slice fits. The smaller kernel and longer slices can re-read scores. Prefill at 128 or more rows through 32,768 positions favors 256 threads. The usual fast path beyond that uses 512 and widens to 1,024 when there are more than 32,768 complete blocks. The tuner still compares the one-row path with 256 threads.

[Regression tests](../tests/stage_test.py) compare all three widths with a stable CPU sort and check unused output, tied bins, future scores and the last legal position. They passed Metal API and shader validation with both 4.0 and 4.1. A separate 60-shape sweep covered 8–2,048 rows at 4,096–32,768 positions. The selected width beat the prior 1,024-thread kernel in 1,016 of 1,020 shuffled submission pairs. Another 23 shapes, including flat, finely separated and sorted scores, matched all expected indices and sentinels.

Three inputs came from layer 3 in the [frozen reference](kernel-gate-run.md). Each timing is the median per dispatch over 23 shuffled pairs. Each submission repeated the dispatch five times for prefill and 36 times for the four-row case, with barriers. Wall time includes encoding, submission and waiting. The GPU column comes from a separate run using command-buffer timestamps.

| Start | Rows | Wall, before → after (µs) | GPU, before → after (µs) |
| ---: | ---: | ---: | ---: |
| 32,768 | 2,048 | 596.12 → 315.79 | 564.63 → 285.76 |
| 63,488 | 2,043 | 974.10 → 551.22 | 942.40 → 518.85 |
| 65,531 | 4 | 33.06 → 21.49 | 28.92 → 17.58 |

Across the three cases, the 512-thread selector matched every block ID and won 69 of 69 pairs by both measures. The 65,536-ID diagnostic trace recorded 127 ms in intervals starting with a selector, out of 15.112 s overall. Multiple operations can share an interval. The corresponding intervals in the earlier expert-offset trace totaled 209 ms.

In 16 fresh generator pairs, outputs and draft counts matched on 2,052–32,769 prompt IDs. The set included both oQ4 and Swift, DFlash2, MTP, plain BF16 and chunk limits of 64, 128 and 2,048. Two additional pairs on 65,536 prompt IDs matched all 96 generated IDs, with 47 of 124 proposed drafts accepted and 938 MiB of scratch each. These uncooled runs crossed thermal states.

On the [cooled server workload](#narrow-nvfp4-attention-accumulators), each fresh process started after at least 45 s of cooling and a nominal thermal reading. The fixed settings used NVFP4, 2,048-row chunks, the original Qwen4 oQ4 checkpoint, a four-row DFlash2 ceiling with copies and no autotuning. Latency starts at the HTTP request and ends at the first correct tool-call fragment. Startup took 0.53–0.78 s separately.

| Build | Cold first fragment (s) | Cold median (s) | Exact retry median (s) |
| --- | --- | ---: | ---: |
| Before | 11.8622, 11.8876, 11.9123, 11.8998 | 11.8937 | 0.1460 |
| After | 11.8864, 11.8935, 11.8500, 11.8452 | 11.8682 | 0.1446 |

Neither build had a swapout during the series. Both builds met the 12-second goal on all four cold calls. Each won two pairs. The median difference of 26 ms is too small for a client speed claim. All 16 calls returned the expected 28-token Cedar lookup, with 0 cached IDs cold and 65,536 on retry. Thermal state stayed nominal at request boundaries. The first control incurred 7,956 page-ins. Peak process footprints through the cold request were 2.773 GiB before and 2.769 GiB after. Clean mapped weights are excluded from this charge. Neither footprint measures wired GPU memory.

### Narrow MPP projections

On December 13, 2026 we tested full-reduction Metal Performance Primitives (MPP) tiles on the M5 Max. The fast Qwen4 graph changes only three projections. The DeltaNet gates use 16×16 tiles in place of 32×32. The 256-column Q8 mixer and BF16 router previously used 64×64. They now use 16×16 through 384 padded rows, 16×32 through 1,280 and 32×64 above that. The smallest two tiles use one SIMD group and the largest uses two. The existing requirements on precision, minimum rows and padding still apply. Keeping the reduction intact allows a bitwise comparison.

[Stage tests](../tests/stage_test.py) checked the original and new kernels and the unused output tail under Metal API and shader validation. Both MSL 4.0 and 4.1 passed. In a separate differential run we replayed the fast graph with its prior dispatches and compared both banks at positions 5 and 6, with and without logits. Residual rows, persistent state and selected IDs agreed in 36 cases across 64, 96, 256, 384, 448, 1,024, 1,280, 1,408 and 2,048 rows.

A synthetic sweep of the shipping kernels used 95 shapes, 27 shuffled pairs per shape, explicit barriers and 6–20 repeated dispatches per GPU timestamp interval. All BF16 results matched, thermals stayed nominal and the candidate won 2,403 of 2,565 GPU intervals. The 32-column gates won all 918 pairs. Six 256-column shapes between 1,472 and 1,728 rows had 0.2–1.2% slower medians.

| Projection | Input → output width | 256 rows (µs) | 1,024 rows (µs) | 2,048 rows (µs) |
| --- | --- | ---: | ---: | ---: |
| DeltaNet gate | 2,048 → 32 | 22.67 → 13.02 | 22.83 → 14.60 | 28.09 → 17.48 |
| Mixer | 8,192 → 256 | 101.72 → 64.40 | 112.83 → 99.47 | 165.89 → 155.35 |
| Router | 2,048 → 256 | 23.80 → 14.18 | 27.09 → 22.91 | 42.98 → 38.63 |

Entries are median GPU time per dispatch, before → after. For the full generator, 99 fresh pairs compared with `1e64232` using prefixes of the 65,536-ID fixture, 2,048-row chunks, greedy decoding and no autotuning. All 5,376 output IDs per build and all draft statistics matched. The set included a 17-pair pilot, 60 alternating oQ4 pairs at 48 outputs with NVFP4 KV and DFlash2 capped at eight rows, 12 Swift pairs at 64 outputs and four draft rows, and ten plain oQ4 BF16 pairs at 64 outputs. The largest scratch allocation was 826 MiB. Peak process footprint reached 1.55 GiB. There were no swapouts in any series.

On 64–1,024 IDs, the new build reached the first ID sooner in 29 of 32 alternating oQ4 pairs at nominal thermals. Median first-ID time over four pairs fell from 55.55 to 54.50 ms at 64 IDs, from 99.99 to 95.28 ms at 256 and from 204.90 to 204.51 ms at 1,024. It won 16 of 28 pairs on 1,280–11,355 IDs. All four 8,192-ID pairs favored the original. The longer series crossed thermal states. These results support a short-prompt gain only.

The [cooled 65,536-ID server test](#narrow-nvfp4-attention-accumulators) used `dc5abbe` as the control after merging the media request checks. Both sides used the original oQ4 checkpoint, NVFP4 KV, DFlash2 capped at four rows, copies, 2,048-row chunks and no autotuning. Cold latency is the interval from the HTTP request to the first correct tool fragment. Each process started after at least 45 s of cooling. Startup took 0.48–0.71 s separately.

| Build | Cold first fragment (s) | Median (s) | Exact retry median (s) |
| --- | --- | ---: | ---: |
| Before | 12.1263, 11.9211, 11.8623, 11.9377 | 11.9294 | 0.1444 |
| After | 11.9182, 11.8416, 11.9131, 11.8745 | 11.8938 | 0.1449 |

The candidate won three pairs and met 12 s on all four calls. The control met 12 s three times. A 36 ms median difference on this workload is too small for a general speed claim. All 16 calls returned the expected 28-token Cedar lookup with 0 cached IDs cold and 65,536 on retry. Peak process footprint was 2.769 GiB on each side. All thermal samples were nominal and the swapout counter held steady.

## Image encoder timing

On December 13 the 48 GiB M5 Max ran four alternating pairs against
`0291fbf`. Each fresh server used Qwen4 oQ4, NVFP4 KV, 131,072 positions,
2,048-row prefill, DFlash2 up to eight rows, no autotuning or idle tick,
and a short text warm-up. Two PNG screenshots swapped order across pairs.
The client timed the POST through the first streamed content for a greedy
transcription with thinking off and a 210-ID limit. This includes image
processing, which the server’s language-model timing excludes.

| Merged grid | Feature miss before / after | Feature hit before / after |
| --- | ---: | ---: |
| 18 × 28 | 2,765 / 872 ms | 140 / 140 ms |
| 33 × 15 | 2,746 / 885 ms | 159 / 158 ms |

All eight misses improved. The 32 responses matched by image across text,
reasoning, tool calls, finish and output count. Each returned the expected
phrase. The 18 × 28 case reached the output limit. This check does not measure full OCR accuracy. The cache hit only skips
the encoder. Prompt token reuse was zero throughout. Peak process footprint
reached 2.59 GiB before and 2.60 GiB after. Thermal samples were nominal
with no host swapouts.

The encoder widens BF16 in groups, splits GELU across independent ranges
and processes attention in 128-query tiles. Each query still uses its
entire head’s keys and values. In separate fresh processes without the
feature cache, all 32 pairs had matching feature bytes within the same
model and projection backend. The following medians cover image preparation
through feature extraction, including file reads and allocations.

| Model | Metal projections, 18 × 28 / 33 × 15 | CPU projections, 18 × 28 / 33 × 15 |
| --- | --- | --- |
| Qwen4 oQ4 | 2,356 → 765 ms / 2,334 → 810 ms | 2,563 → 1,182 ms / 2,552 → 1,651 ms |
| Qwen3.5 0.8B | 774 → 302 ms / 758 → 372 ms | 773 → 567 ms / 781 → 669 ms |

`make vision-input-test` checks widening tails, both GELU modes and tiled
attention against full matrices. See [image input](server.md#image-input)
and the [server tests](server.md#tests) for the two-image HTTP check.
