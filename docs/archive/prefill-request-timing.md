# Timing a cold 64K tool call

For the same prompt serialization at matched precision, see the [December 14 trial](engine-audit.md#matched-65536-token-comparison) and [final timings](engine-audit.md#final-build). The deployed schema renders four fewer IDs.

This is the historical oMLX timeline. The [native DFlash2 tool report](dflash-performance.md#65536-token-tool-request) records the later cold and warm runs and their different cache precision.

The 48 GiB M5 Max served the frozen 65,536-token Qwen4 oQ4 request from an already loaded oMLX v0.8.6rc1 server at `9f86abb`. Each arm used a fresh process and SSD prefix cache, a short warmup, the same 28 GB server guard, GPU prefill and the installed MTP head. The client checked zero cached prompt tokens and the complete `lookup_inventory({"station":"Cedar"})` response. The interval ends at the first streamed tool-call fragment from the verified response. Run ID `20261208T0050Z-prefill-critical-path`. [Reference settings and acceptance](../benchmarks.md#kernel-gate)

## Ordinary client result

Five alternating pairs completed on AC at nominal sampled thermals, normal pressure and zero new host swapouts. Every arm returned the same correct tool call with 27 output tokens.

| Requested chunk limit | Median first correct tool delta | Range | Median server prompt evaluation | Highest sampled process footprint |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 12.961 s | 12.930–13.270 s | 12.64 s | 26.51 GiB |
| 4,096 | 13.398 s | 13.184–13.594 s | 13.08 s | 26.42 GiB |

Requesting 4,096 rows added 0.128–0.634 seconds in every pair. The scheduler initialized at the requested limit in all ten arms. Under the guard, each 4,096 arm ran four full 4,096-row chunks before smaller chunks completed the prompt. Each 2,048 arm ran 31 full chunks followed by 2,043, 4 and 1. The 2,048 median leaves 0.961 seconds to recover to reach the 12.0-second native prefill target. These measurements establish oMLX's reference time on this workload.

## Request timeline

The lightweight observer adds a completion handler to the isolated server's Metal command buffers. It reads their GPU start/end times after completion and timestamps the CPU's PLE gathers and row assembly, including work in the prefetch thread. The analyzer clips all intervals to the client window and takes their union. The output counts each instant once across the GPU command-buffer windows, host PLE outside those windows, and the remainder. The GPU interval can include preemption or internal idle time. Host PLE can overlap other CPU work. Crediting a time saving requires a measured implementation of the work in that interval. [Metal timing properties](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime) · [Observer and analyzer](../../tools/request_timeline.py)

The first four instrumented pairs had nominal thermal samples at both ends. The fifth pair's 2,048 arm finished above nominal. Its replacement passed continuous warmup and sampled thermal checks. The table gives medians across the five eligible pairs in seconds.

| Requested limit | Client tool delta | GPU buffer windows | Host PLE outside GPU windows | Neither | Additional PLE overlapping GPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 13.07 | 11.99 | 0.51 | 0.56 | 0.55 |
| 4,096 | 14.13 | 12.86 | 0.63 | 0.64 | 0.43 |

The three disjoint durations sum to the client interval in each individual arm. Column medians are computed independently. At 2,048 the observer recorded about 19,000 command buffers per request. Host PLE outside their windows accounts for about half a second, including any overlap with other CPU work. Their generic encoder labels leave the time owned by individual DeltaNet, attention and MoE stages unresolved. For the Step 2 projection the attributable savings from these measurements are zero. The four-stage synchronized profile remains a diagnostic. [Gate requirements](../benchmarks.md#kernel-gate)

A separate Instruments diagnostic measured 12.19 seconds of target GPU activity in a 13.67-second client bracket. The trace recorded 10,237 active intervals. The same generic MLX compute encoder label appeared 10,225 times. The host recorded 6,872 new swapouts during collection, excluding this run from the timing comparison. This device reported stage-boundary timestamp sampling support and no dispatch-boundary sampling support.

The saved Instruments Shader Timeline had 899 target-process shader compilation events, zero shader-profiler samples, and no per-dispatch execution durations. The 20,894 device execution points consisted of paired submission starts and ends. The pinned Qwen4 path enqueues eager layer groups only up to 64 rows. On full prefill chunks MLX batches lazy operations according to operation and byte limits. Its graph names support graph export, and shared projection kernels serve several layers. Python call spans and compiled kernel names therefore cannot apportion a mixed buffer's GPU time. [MLX command batching](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/device.cpp#L530) · [Graph naming](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/graph_utils.h)

An experiment that preserves scheduling would track layer ownership through MLX graph lowering and record the owner set of each existing command buffer. Unambiguously owned intervals could be timed separately, leaving mixed buffers at their measured cost. Another direct test would integrate a parity-passing native operation into the pinned serving graph and time the same cold request against the original.

## Reproduce

Use the pinned environment, model paths and `ISOLATE` helper from the [Step 2 handoff](step2-handoff.md#reproduce-the-archived-step-2-environment). Each sweep needs a new output directory. The runner alternates requested chunk limits across five pairs and records the actual chunk sequence, thermal state, sampled footprint and client response for each arm. The scheduler initialization receipt and observed row counts distinguish a requested chunk limit from the smaller chunks the memory guard can select. Thermal retries preserve both arms and their order. A rejected measurement retains its error and any completed client timing.

```zsh
make build/stage_device.dylib build/command_times.dylib
OUT=$(mktemp -d "${TMPDIR:-/tmp}/quench-prefill.XXXXXXXX")
"$PY" "$ISOLATE" "$PINNED" "$PY" tools/bench_prefill_chunks.py \
  "$MODEL" "$RUN" build/stage_device.dylib "$OUT/ordinary" --nominal-seconds 8 --thermal-retries 2
"$PY" "$ISOLATE" "$PINNED" "$PY" tools/bench_prefill_chunks.py \
  "$MODEL" "$RUN" build/stage_device.dylib "$OUT/timed" --command-times --nominal-seconds 8 --thermal-retries 2
"$PY" tools/request_timeline.py "$OUT/timed/pair-1-2048"
```

The optional `--trace` mode records an Instruments Metal System Trace. To export its target-process intervals, pass the arm's `cold.trace` to `tools/request_timeline.py`. Instrumented runs and ordinary client latency have separate receipts.
