# Where a decode token's time goes

Measured December 8, 2026 on the M5 Max at `02d284b`, with the local model service stopped. The prompt was “ the capital of Japan” (`--ids 279 6511 314 6124 --chunk 4 --omlx-prefill-schedule`) and 32 greedy outputs. All profiled and unprofiled runs emitted the same 32 IDs.

## Run

```sh
"$PY" tools/native_generate.py "$MODEL" --ids 279 6511 314 6124 --chunk 4 --tokens 32 \
  --omlx-prefill-schedule --profile-dispatches host      # host phases only, no GPU perturbation
"$PY" tools/native_generate.py "$MODEL" --ids 279 6511 314 6124 --chunk 4 --tokens 32 \
  --omlx-prefill-schedule --profile-dispatches precise   # plus a GPU timestamp per barrier interval
```

`dispatch_profile` in the JSON reports per-token host phases for each submission, plus GPU time per barrier interval grouped by the kernels in that interval. Precise timestamps raise decode GPU time from 9.0 to 12.9 ms per token. The cost is roughly 3–4 µs per interval, so short intervals are overstated. Use the precise table to rank kernels, not as absolute times. Relaxed timestamps were batched by the driver and gave no per-interval data. A Metal 4 timestamp heap holds at most 4,096 entries on this GPU, and a decode token uses 925.

## Warm and idle machine states

| State | Decode (tokens/s) | Wall per token | GPU per token | PLE row gather per token |
| --- | ---: | ---: | ---: | ---: |
| Back-to-back runs | 97–98 | 9.8–10.2 ms | 9.0 ms | 0.05 ms |
| After 60 s idle, same prompt | 68–71 | 13.8–14.4 ms | 9.0 ms | 3.5 ms |
| First run of unseen prompt IDs | 65–73 | 13.7–15.1 ms | 9.2 ms | (cold rows) |

The README's 66 tokens/s matches the idle state. GPU time is the same in every state. The difference is the 48 serial `pread` calls per token for PLE rows: 16 n-gram rows, each split across three tensors. Their pages had left the file cache 60 s after the previous run. The table is 11.9 GiB of randomly addressed 80-byte rows, so new text reads mostly cold rows.

Cold-row probe on 16 random rows (48 reads) per token:

| Reader | Cold median | Cold p90 | Cached median |
| --- | ---: | ---: | ---: |
| Python, serial (current) | 3.61 ms | 3.73 ms | 0.018 ms |
| Python thread pool, 48 workers | 0.72 ms | 0.82 ms | 0.52 ms |
| C, serial | 3.46 ms | 3.76 ms | 0.016 ms |
| C, `dispatch_apply` | 0.40 ms | 0.85 ms | 0.064 ms |

## Host phases per token, back to back

| Phase | Back to back | After idle |
| --- | ---: | ---: |
| Encode 1,288 ops | 0.22–0.26 ms | 0.22–0.25 ms |
| Commit returns to GPU start | 0.11–0.13 ms | 0.54–0.62 ms |
| GPU end to waiting thread wakes | 0.08–0.10 ms | 0.08–0.09 ms |

Each decode token is one submission of 1,288 dispatches in 924 barrier intervals. Wall time minus GPU time, back to back, is about 0.9 ms per token.

## GPU time by kernel group

Precise timestamps, per token, largest first (including the timestamp overhead):

| ms | Intervals | Kernels in the interval |
| ---: | ---: | --- |
| 2.44 | 40 | `hc_window_inject` + 4 × `affine_vector` (input projections) |
| 1.52 | 40 | `moe_one_down` + `affine_vector` |
| 1.34 | 40 | `moe_one_glu` |
| 0.94 | 40 | `affine_vector` (output projection) |
| 0.85 | 80 | `hc_window_mix` + `hc_window_linear8` |
| 0.74 | 1 | `vocab_project_q6` |
| 0.60 | 40 | `route_rows` |
| 0.60 | 81 | `hc_window_down8_grouped` |
| 0.58 | 81 | `hc_window_up8` |
| 0.54 | 40 | `hc_window_inject` + `moe_router_vector` |
| 0.45 | 30 | `delta_scan` |
| 0.36 each | 30 | `delta_qk` + `delta_gates`, `causal_conv`, `delta_norm_gate` |
| 0.35 | 10 | `attention_dense_vector` |
| 0.22 | 79 | `residual_write` |

One token reads about 60 MiB of weights per layer: 13.5 MiB of routed experts, 3.1 MiB of shared expert, 25.5 MiB of input projections, 8.5 MiB of output projection, 8.5 MiB of hyper-connection mixes and 1 MiB of router. With the 0.41 GB q6 vocabulary that is about 2.8 GB per token. `vocab_project_q6` streams at about 560 GB/s. At that rate the whole token would take about 5.0 ms against 9.0 ms measured. The large projection intervals reach roughly 300–440 GB/s. About 2–2.5 ms goes to short serial steps: routing, hyper-connection glue, the DeltaNet scan chain and residual writes.

## Multi-token prediction

Depth-3 MTP decoded at 77–80 tokens/s against 96–98 for base on the same prompt, with identical outputs. The single-row verifier made 31 target calls for 31 tokens. It accepted 16 of 43 proposals.

## What this implies

1. PLE rows: gather in C with concurrent reads and overlap them with embedding and layers 0–1, because PLE first enters at layer 2. This recovers up to 3.5 ms per token whenever rows are cold, which covers most new text.
2. One-row matvec efficiency: bring the projection and expert kernels closer to the vocabulary kernel's bandwidth. This is worth about 1.5 ms of the 9.0 ms.
3. Serial chain: fusing routing, hyper-connection glue and DeltaNet steps targets the remaining 2–2.5 ms.
4. Host submission: encode plus commit-to-start is about 0.35 ms back to back and up to 0.85 ms after idle.
5. MTP needs a verifier that checks several drafted tokens per target call before it can pay off.
