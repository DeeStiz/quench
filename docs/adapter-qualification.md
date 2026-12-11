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

The counts sum nine trials per mode, including copied proposals. Peak process footprint excludes much of the file-backed model and cannot size a machine. All trials reported thermal code 1 at both ends, with zero new host swapouts. Results are specific to these prompts, output length and precision. For Inkling try `--no-dspark` for this workload. The default remains unchanged pending longer sampled and tool workloads.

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
- [Qwen3.5 and ACE-Music](ace-music.md#validation-levels) cover seeded streaming, head restrictions, integrated synthetic parity and a real render. Qwen3.5 remains a BF16 token engine without a chat route.
