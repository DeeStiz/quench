# Adapter qualification on December 11, 2026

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

The host swapout counter stayed constant throughout and all request samples reported thermal code 0. The 12 s target remains open. The two NVFP4 runs span both BF16 results. The earlier thermal-code-1 timings and historical oMLX results are separate observations.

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

`make qwen35-chat-test` compares text and IDs against the installed ACE LM template and tokenizer. `make qwen35-parity-test` requires GPU isolation. The 107 oracle checks passed. Synthetic MLX affine Q4 g32, Q4 g64 and Q8 g128 matrices matched their expanded BF16 controls on all eight output IDs and all per-step logits. Missing biases were rejected. A synthetic plain checkpoint with the large vocabulary passed HTTP chat, streaming, sampling and tool rejection. No general-purpose trained Qwen3.5 checkpoint was installed for quality evaluation.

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

The two-second goal remains open. Touching mapped pages in parallel took 37.91 and 40.20 seconds for the first two switches and was stopped. Caching the Metal compiler and pipelines across engines produced no consistent win. Neither experiment is enabled.
