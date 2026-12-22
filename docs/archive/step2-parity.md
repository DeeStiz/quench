# Step 2 results on the M5 Max

> [Historical stage gate](../experiments.md#early-stage-gates). Numerical parity passed here. The [typed loader](speed-experiments.md#full-backbone-read-only-mapping) subsequently qualified the route to generation.

**Decision at the time.** Hold Step 3. All 20 oQ4 cases passed the original tolerance across 100 timed pairs. Pinned oMLX reproduced the frozen outputs on all 120 calls including warmups. Eighteen cases matched every output bit. The four-token tail had 3,169 differing attention output values and two differing MLP hyper-connection values, all within tolerance. Every outgoing cache field matched exactly. The native median exceeded the reference in 19 cases. [Decision criteria](../benchmarks.md#kernel-gate)

## Correctness fixes

- **Routed MoE.** The trace found differences in both SwiGLU activations before scatter. Matching BF16 gate arithmetic made the large-chunk routed expert outputs and shared expert output exact. The serving path uses a BF16 sum for route normalization and an FP32 weighted scatter on long chunks. Its four-token router emits the experts in descending score order and uses a different reduction. Matching both paths restored exact stage outputs at all four offsets.
- **Hyper-connections.** The long path required the four BF16 stream sums in order and the same FP32 partitioning of the down projection. The short path carries FP32 projection results into the gates. Matching both schedules fixed the mixed output and injection weights.
- **Attention.** At 63,488 tokens, two query rows selected different blocks. Matching the per-head RMS reduction and rotary operations restored their selected sets. The dense prefix requires two 128-channel score sums and mixed-precision probability/value multiplication. For the long sparse path, each query shares its gathered keys across eight heads and uses two FP16 pieces per FP32 probability. Keeping these fragments in GPU registers preserves parity while reducing repeated threadgroup-memory traffic. All three large attention outputs matched bit-for-bit.

## Matched stage timings

Five alternating-order pairs per case on AC power, with nominal thermal readings, normal memory pressure, zero new host swapouts and a maximum sampled process footprint of 4.97 GiB. Values are medians in milliseconds. The GPU interval is Metal command start to completion. Submitter CPU is active CPU time on the calling thread.

| Incoming tokens | Stage | Previous native | Final native | Pinned oMLX | Native GPU | Submitter CPU |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Routed MoE | 9.82 | 9.23 | 3.80 | 8.90 | 0.19 |
| 0 | Gated DeltaNet | 11.50 | 11.60 | 4.03 | 10.81 | 0.22 |
| 0 | Sparse attention | 7.90 | 7.39 | 3.65 | 6.65 | 0.20 |
| 0 | Attention hyper-connection | 3.83 | 6.70 | 2.31 | 5.97 | 0.21 |
| 0 | MLP hyper-connection | 6.67 | 6.88 | 1.41 | 6.52 | 0.23 |
| 32,768 | Routed MoE | 9.19 | 8.67 | 3.57 | 8.31 | 0.20 |
| 32,768 | Gated DeltaNet | 11.68 | 11.21 | 3.87 | 10.80 | 0.22 |
| 32,768 | Sparse attention | 30.47 | 10.54 | 9.97 | 9.84 | 0.23 |
| 32,768 | Attention hyper-connection | 2.27 | 7.01 | 2.42 | 6.25 | 0.20 |
| 32,768 | MLP hyper-connection | 5.17 | 6.02 | 2.09 | 5.64 | 0.22 |
| 63,488 | Routed MoE | 9.08 | 8.61 | 3.56 | 8.28 | 0.19 |
| 63,488 | Gated DeltaNet | 11.83 | 11.20 | 3.75 | 10.79 | 0.19 |
| 63,488 | Sparse attention | 34.23 | 15.85 | 15.07 | 15.06 | 0.28 |
| 63,488 | Attention hyper-connection | 2.85 | 4.05 | 1.75 | 3.14 | 0.21 |
| 63,488 | MLP hyper-connection | 5.88 | 3.73 | 1.65 | 3.31 | 0.23 |
| 65,531 | Routed MoE | 1.98 | 2.21 | 0.75 | 1.77 | 0.15 |
| 65,531 | Gated DeltaNet | 1.74 | 1.68 | 0.76 | 1.37 | 0.17 |
| 65,531 | Sparse attention | 5.45 | 5.18 | 5.35 | 4.81 | 0.22 |
| 65,531 | Attention hyper-connection | 0.91 | 0.95 | 0.55 | 0.44 | 0.11 |
| 65,531 | MLP hyper-connection | 0.78 | 0.70 | 0.32 | 0.44 | 0.12 |

The first parity-passing candidate staged sparse tiles in threadgroup memory and took 79.48 ms at 32K and 84.32 ms at 63,488. That slower run is retained alongside the final register implementation.

## Hardware utilization

The host is a 48 GiB MacBook Pro with an 18-core CPU and 40-core M5 Max GPU. Native matrix operations use Metal Performance Primitives on the GPU. The separate 16-core Neural Engine has no execution path in these kernels. Apple rates this configuration at 614 GB/s peak unified-memory bandwidth. The gate does not measure achieved bandwidth or per-core occupancy. [Apple hardware specifications](https://www.apple.com/macbook-pro/specs/) · [Apple’s M5 GPU matrix operations](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)

The separate 32K diagnostic repeatedly submitted a complete warm graph for four seconds per stage. The device-wide GPU percentage is the median of IORegistry samples during each burst. It includes other processes and uses the driver’s sampling window. The idle median was 18%. Process CPU seconds divided by elapsed seconds estimates the average number of CPU cores active in the benchmark process, including its sampler threads. The per-dispatch probe ran separately in graph order.

| Native stage | Replays | Device GPU activity | Process CPU cores | Most expensive isolated dispatch | GPU ms |
| --- | ---: | ---: | ---: | --- | ---: |
| Routed MoE | 457 | 96% | 0.06 | affine_projection | 2.31 |
| Gated DeltaNet | 355 | 98% | 0.05 | affine_projection | 4.68 |
| Sparse attention | 381 | 98% | 0.05 | attention_selected | 4.62 |
| Attention hyper-connection | 1960 | 89% | 0.12 | affine_projection | 0.66 |
| MLP hyper-connection | 1836 | 90% | 0.12 | affine_projection | 0.64 |

At 32K, the isolated DeltaNet QKV projection took 4.68 ms. Its recurrent scan took 1.14 ms. The three routed-expert projections took 2.31, 2.22 and 2.20 ms, while scatter took 0.18 ms. The shared packed-weight projection kernel is the first optimization target across both stages. Its current 32-by-32 output tiles each unpack weights again for every 64 input channels. A larger tile or fused gate/up projection can be tested against the same saved inputs. Distinguishing memory stalls from tensor-unit occupancy requires GPU counters.

## What blocked the forward pass at this stage

The gate times resident inputs in one representative linear-attention layer and one sparse-attention layer. This model has 30 linear-attention layers and 10 full-attention layers, with MoE and hyper-connections throughout. PLE reads, persistent weight and cache management, graph submission across layers, and token generation are outside these timings. The native command encoder also fences every dispatch and waits after each stage. Isolated stage timings cannot establish native tokens/s or how much work can overlap in a serving request.

The prefill route requires five paired projections at or below 12.0 seconds to the first correct tool delta, each beating its reference. The synchronized reference hooks change normal scheduling. A matched non-overlapping request breakdown is still missing. The loader route requires the native loader to reach GPU-ready in at most 80% of reference time in every pair. The CLI currently validates shard headers and extents. Loading tensors individually in the replay harness does not exercise a production resident-backbone loader. Neither route has qualifying evidence. [Reference timing and capture limits](kernel-gate-run.md#activation-and-stage-evidence)

The [handoff and clean-checkout replay](step2-handoff.md) include repeat timings and commands for testing a candidate on the same Mac. The [staged projection kernel](staged-projection.md) supersedes the MoE, DeltaNet and hyper-connection timings above.

## Retained evidence

The December 7 project archive keeps each run under a unique directory with its input identity, source snapshot, binaries, log and recorded outcome. The kernel tables record full-graph GPU intervals and submitter CPU separately from end-to-end server measurements. [Timing history](../../benchmarks/speed-history.csv) · [Individual trials](../../benchmarks/trials.csv)

- Final full gate at `step2/20261207T201341Z-register-full-odqmpk9x` on kernel commit `e8387066e68a34b4282922f112d96ca6130a5bba`. Report SHA-256 `640707cb43d4c116f7757899eb3d4e6e65394fdb63469907101549cf9c8c17f6`.
- Earlier full gate at `step2/20261207T201008Z-moe-hc-sparse-full-wfnrk4yl`. Hardware profile at `step2/20261207T201450Z-register-utilization-ntauijjm`. The first hardware diagnostic was stopped because isolated replays needed to reset routing atomics in graph order. Its log and unsuccessful outcome are retained.
- Numerical traces are labeled `mismatch-baseline`, `bf16-streams`, `serving-paths`, `reduction-order`, `mixed-precision`, `attention-dot-halves`, `selected-tensor` and `final-boundary-check`. Each trace verifies that its instrumented oMLX response matches its frozen fixture.

Use the [pinned isolation and recorder instructions](delta-sparse-gate.md#recording-future-runs) with the `gate`, `remaining` and `hardware` drivers. The hardware driver accepts `--offset 32768 --seconds 4`.
