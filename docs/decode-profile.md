# Where a decode token's time goes

> Historical report: the measurements, paths and open items below describe this work when it was done, not the current implementation. The Python runner it refers to (`tools/native_*.py`) is now the test oracle in `tests/reference/`; `tools/native_generate.py` is `tests/reference/reference_generate.py`. See [current status](current-status.md).

Measured December 8, 2026 on the M5 Max with the local model service stopped. Kernel and runner code matched `02d284b`; the profiling options below were added afterward. The prompt was “ the capital of Japan” (`--ids 279 6511 314 6124 --chunk 4 --omlx-prefill-schedule`) with 32 greedy outputs. Every profiled, skipped-free and MTP run emitted the same 32 IDs.

## Run

```sh
"$PY" tests/reference/reference_generate.py "$MODEL" --ids 279 6511 314 6124 --chunk 4 --tokens 32 \
  --omlx-prefill-schedule --profile-dispatches host
```

The profiling options exist only in the Python test reference's driver, not in `build/quench-generate`. `--profile-dispatches host` adds `dispatch_profile` to the JSON with per-token host phases for each submission. It does not change GPU time.

Two diagnostic modes measure GPU time:

- `precise` writes a Metal 4 GPU timestamp at every barrier interval, and `--profile-only PREFIXES` limits them to intervals whose first kernel matches. Each bracketed interval forces a drain of roughly 3–10 µs. Full stamping raises decode GPU time from 9.0 to 12.9 ms per token, so these numbers overstate short kernels. Relaxed timestamps were batched by the driver and returned no per-interval data. A timestamp heap holds at most 4,096 entries on this GPU, and a decode token has 924 intervals.
- `--profile-skip PREFIXES` leaves matching kernels unencoded. The output is garbage, so use it only for timing. The drop in GPU time bounds what removing or fully hiding that group could save.

## Decode in different machine states

| State | Decode (tokens/s) | Wall per token | GPU per token | PLE row gather per token |
| --- | ---: | ---: | ---: | ---: |
| Rows and weights in the file cache | 93–99 | 9.8–10.6 ms | 9.0 ms | 0.05 ms |
| PLE and backbone pages evicted | 63–71 | 13.8–14.4 ms | 9.0 ms | 3.5–4.8 ms |
| First run of unseen prompt IDs | 65–73 | 13.7–15.1 ms | 9.2 ms | cold rows |

GPU execution time was the same in every state.

On the slow runs, only 34–44 of the 1,680 PLE pages that the gather was about to read were resident. In a back-to-back run, 1,641–1,680 were. Four runs after a 60 s pause found the pages evicted. Two later repeats of the same sequence did not, and neither did a separate process that read rows, exited and checked again after 75 s. The cause of the earlier eviction was other activity on the machine, which was not isolated.

The table is 11.9 GiB of randomly addressed 80-byte rows. Each token reads 16 rows, each split across three tensors, so the current Python reader issues 48 serial `pread` calls. New text mostly reads rows that are not cached.

Cold-row probe on 16 random rows (48 reads) per token:

| Reader | Cold median | Cold p90 | Cached median |
| --- | ---: | ---: | ---: |
| Python, serial (current) | 3.61 ms | 3.73 ms | 0.018 ms |
| Python thread pool, 48 workers | 0.72 ms | 0.82 ms | 0.52 ms |
| C, serial | 3.46 ms | 3.76 ms | 0.016 ms |
| C, `dispatch_apply` | 0.40 ms | 0.85 ms | 0.064 ms |

PLE enters at layer index 1. Only the embedding and layer 0, about 0.2 ms of GPU work, precede it, so overlapping the read with the GPU would hide little of a cold gather.

## Concurrent PLE row reads

`NGramRows.gather` now passes each step's row pieces to `stage_pread_gather`, which issues them concurrently with `dispatch_apply`. Without the native library it keeps the serial Python reader. Both return identical bytes, which `tests/ple_test.py` checks.

Six alternating pairs at 32 outputs, each run on a new random four-token prompt so its PLE rows start uncached:

| Reader | Decode (tokens/s), six runs | Median | GPU per run |
| --- | --- | ---: | ---: |
| Serial Python | 67.3, 67.5, 66.6, 68.8, 72.5, 67.5 | 67.5 | 285–294 ms |
| Concurrent C | 94.6, 94.9, 94.5, 94.5, 78.9, 84.1 | 94.5 | 280–299 ms |

With cached rows, six alternating Japan pairs gave medians of 91.2 and 89.5 tokens/s. The median paired difference was −0.5%, within run-to-run noise and close to the expected 0.05 ms per token. All twelve runs emitted the same IDs, and depth-3 and batched depth-2 MTP still emitted the pinned sequence.

## Host phases per token

| Phase | Cached rows | PLE rows cold |
| --- | ---: | ---: |
| Encode 1,288 ops | 0.22–0.26 ms | 0.22–0.25 ms |
| Commit returns to GPU start | 0.11–0.13 ms | 0.54–0.62 ms |
| GPU end to waiting thread wakes | 0.08–0.10 ms | 0.08–0.09 ms |

The longer commit-to-start time comes with the 3.5 ms gather that precedes every commit in those runs. Each decode token is one submission of 1,288 dispatches in 924 barrier intervals. With cached rows, wall time minus GPU time is about 0.9 ms per token.

## GPU time by kernel group

Each row skips one kernel group, compared with 9.06–9.10 ms per token across three interleaved baselines:

| Skipped kernels | Intervals per token | GPU ms per token | Saved |
| --- | ---: | ---: | ---: |
| `affine_vector` (attention, DeltaNet and shared-expert projections) | many | 5.66 | 3.42 |
| All hyper-connection glue except `hc_window_inject`, plus `residual_write` | ~560 | 6.96 | 2.12 |
| `vocab_project_q6` | 1 | 8.34 | 0.74 |
| `moe_one_glu` | 40 | 8.36 | 0.72 |
| `hc_window_linear8` | 80 | 8.56 | 0.52 |
| `hc_window_down8_grouped` | 81 | 8.57 | 0.52 |
| `hc_window_up8` | 81 | 8.60 | 0.48 |
| `delta_scan` | 30 | 8.91 | 0.17 |
| `moe_one_down` | 40 | 8.95 | 0.14 |
| Each of `delta_qk`, `delta_gates`, `causal_conv`, `delta_norm_gate`, attention kernels, `hc_window_low`, `hc_window_norm`, `residual_write`, `moe_router_vector` | 10–80 each | 8.97–9.19 | ≤ 0.10 |

Removing a group also removes its barrier intervals, so a step's fixed dispatch and barrier cost is only about 1–2 µs. Short serial steps are not where the time goes. The large savings come from kernels that stream weights.

One token reads about 60 MiB of weights per layer:

| Weights | Per layer |
| --- | ---: |
| Routed experts | 13.5 MiB |
| Shared expert | 3.1 MiB |
| Input projections | 25.5 MiB |
| Output projection | 8.5 MiB |
| Hyper-connection mixes | 8.5 MiB |
| Router | 1 MiB |

With the 0.41 GB q6 vocabulary, that is about 2.8 GB per token. `vocab_project_q6` streams at about 560 GB/s. At that rate the whole token would take about 5.0 ms, against 9.0 ms measured.

## One-row projection and block injection kernels

Two exact kernel changes target one-row decode. Both keep each output's lane assignment, accumulation order and final reduction. On 8 Japan steps, all 40 layer residuals, the final mixer and the logits matched the previous build bit for bit.

- **`affine_vector_rows_q{4,8}_r{R}`.** The attention and DeltaNet projections now use two simdgroups per threadgroup. Each simdgroup computes 2 adjacent output rows, or 4 when `k ≥ 4096`, sharing the activation loads, and the bit width is a compile-time constant.
- **`hc_window_inject8_wide`.** It replaces `hc_window_linear8` for the 8192→4 block injection. The old kernel ran 4 threadgroups of 128 threads, with each lane adding 16 group terms in sequence. That made it the slowest dispatch in its interval, although it reads only 32 KB. The new kernel computes all 2,048 terms in parallel, then each original lane adds its 16 terms in the same order.

`tools/bench_matvec.py` times the projection kernels on the mapped checkpoint tensors, one dispatch per layer with a barrier between layers, and checks every candidate bit for bit against `affine_vector`. Median of 40 repetitions:

| Projection, all layers | Weights | `affine_vector` | Two-simdgroup rows |
| --- | ---: | ---: | ---: |
| `in_proj_qkv` (k 2048, n 8192) | 510 MiB | 1.105 ms | 1.001 ms |
| `in_proj_z` (k 2048, n 4096) | 255 MiB | 0.640 ms | 0.550 ms |
| `out_proj` (k 4096, n 2048) | 255 MiB | 0.650 ms | 0.547 ms |
| `q_proj` (k 2048, n 8192) | 170 MiB | 0.370 ms | 0.335 ms |
| `o_proj` (k 4096, n 2048) | 85 MiB | 0.215 ms | 0.182 ms |

In decode, the four DeltaNet input projections already run concurrently. The projection change alone lowered GPU time from about 281 to 277 ms per 31 tokens. Most of the gain came from the block injection.

Six alternating pairs, 32 outputs, rows cached:

| Prompt | Previous decode | New decode | Previous GPU per token | New GPU per token |
| --- | ---: | ---: | ---: | ---: |
| Japan | 94.6 tokens/s | 101.2 tokens/s | 9.26 ms | 8.48 ms |
| Coffee | 96.0 tokens/s | 103.6 tokens/s | 9.26 ms | 8.47 ms |

All 24 runs emitted the pinned IDs.

Two variants were tried and dropped:

- Reading each packed word pair as aligned 32-bit loads and shifting them into place gained nothing over byte loads.
- Computing several columns per simdgroup in `hc_window_up8` was 5–30% slower than the existing kernel.

### After these kernels

On the Japan prompt, decode GPU time is 8.23 ms per token. Skipping each group lowers it by:

| Skipped kernels | Saved per token |
| --- | ---: |
| `affine_vector_rows` (projections) | 2.67 ms |
| `moe_one_glu` | 1.13 ms |
| `route_rows` | 0.87 ms (overstated) |
| `vocab_project_q6` | 0.70 ms |
| `hc_window_down8_grouped` | 0.51 ms |
| `hc_window_up8` | 0.45 ms |
| `moe_one_down` | 0.36 ms |
| `moe_router_vector` | 0.20 ms |
| DeltaNet steps, attention steps, norms, residual writes, `hc_window_mix`, `hc_window_inject8_wide` | ≤ 0.17 ms each |

The `route_rows` figure is overstated. Skipping it leaves the previous expert IDs in place, which can make the expert kernels faster. Bracketed timestamps put routing near 0.2 ms.

A one-threadgroup-per-column `hc_window_down8_grouped`, built like `hc_window_inject8_wide`, made no difference at 1, 2 or 4 terms per thread (254–256 ms per 31 tokens in every arm). It was not kept.

The `affine_vector_rows_q4_*` instances are unused in decode. Only routed experts are 4-bit, and they take the grouped expert kernels. No checkpoint tensor has exercised their exactness check.

## Multi-token prediction

Medians of three runs, 31 post-first-ID tokens:

| Mode | Decode (tokens/s) | GPU (ms) | Accepted / proposed | Target calls |
| --- | ---: | ---: | ---: | ---: |
| Base | 97.9 | 281 | — | 31 |
| Depth 3, single-row verifier | 77–80 | 327 | 16 / 43 | 31 |
| Depth 2, `--experimental-batch-verify` | 106.4 | 223 | 16 / 29 | 15 |
| Depth 2, batch verify + `--experimental-draft-vocab 32768` | 104.9 | 220 | 15 / 31 | 16 |
| Depth 3, batch verify | 86.1 | 277 | 16 / 43 | 15 |

The first run of each batched configuration was slower, at 73–93 tokens/s.

### On current main

After the PLE and kernel changes (`ba7c117`), three rounds of 64 outputs per prompt, cached rows, median tokens/s:

| Prompt | Base | Depth 2, batch verify | Depth 2, batch verify, 32,768-ID draft vocabulary | Accepted / proposed | Target calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coding | 107.5 | 148.0 | 161.6 | 39 / 48 | 24 |
| Reasoning | 107.4 | 147.1 | 157.5 | 39 / 46 | 24 |
| Japan | 107.4 | 115.7 | 120.8 | 31 / 64 | 32 |
| Coffee | 108.4 | 109.6 | 119.3 | 30 / 66 | 33 |

Every mode emitted the same IDs for each prompt. Coding and reasoning matched the IDs recorded in the earlier pinned-oMLX matched runs. These are native-only numbers: the pinned reference could not load under the host memory guard while other applications were open.

With `--profile-dispatches host`, depth-2 coding took 391 ms of wall time and 314 ms of GPU time over 63 tokens, in 99 submissions. Host time is now about 1.2 ms per token, roughly 20% of the wall. About 0.4 ms of that is inside the submission call (encode, commit to GPU start, wake). The rest is Python graph building and bookkeeping between submissions.

## What this implies

1. **Read PLE rows concurrently.** Done: see [Concurrent PLE row reads](#concurrent-ple-row-reads).
2. **Speed up the weight-streaming kernels.** Partly done: see [One-row projection and block injection kernels](#one-row-projection-and-block-injection-kernels). The projections now reach 470–530 GB/s in isolation. `hc_window_up8` is already near 410 GB/s.
3. **Deprioritize fusion that only cuts dispatches.** Removing the short DeltaNet, norm and residual steps would save little GPU time on its own.
4. **Host submission is a small lever.** Encode plus commit-to-start is about 0.35 ms per token with cached rows.
5. **Use depth 2 with the batched verifier for MTP.** It is the only depth here that beat base decode. On current main it reaches 158–162 tokens/s on coding and reasoning with the draft vocabulary. The next lever there is host time between submissions. (Since then the decode and MTP loops moved to C and reached about 190 tokens/s; see [native engine](native-engine.md).)
