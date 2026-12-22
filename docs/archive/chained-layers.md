# Chained layer timing

> [Historical stage gate](../experiments.md#early-stage-gates). Combining submissions helped both engines. The [loader comparison](speed-experiments.md#full-backbone-read-only-mapping) later qualified the other route.

**Decision at the time.** Hold Step 3. One command buffer per layer saves the native engine 0.25 to 0.5 ms per layer over one submission per stage, but oMLX gains as much or more from one evaluation per layer, so native stays behind on every full chunk. Removing the dispatch barriers inside the hyper-connection and DeltaNet stages saves 0.6 to 0.7 ms of GPU time per DeltaNet layer, which makes dependency-aware barriers worth building. This is a diagnostic and does not change the gate status. [Step 2 decision rules](../benchmarks.md#kernel-gate) · [Back-to-back timing](back-to-back.md)

## Method

[chain_stages.py](../../tools/chain_stages.py) builds one layer's four stages in order: attention hyper-connection, mixer, MLP hyper-connection and routed MoE. The DeltaNet chain uses layer 0. Only layer 3's attention stage was captured, so the attention chain uses it with layer 0's other three stages, which have the same shapes. Five arms alternate order by round, in blocks of 12 calls keeping the last 8, four rounds per case:

- **Native chain:** the whole layer in one command buffer, through `stage_run_mask` in [stage_device.m](../../src/stage_device.m).
- **Native split:** one submission per stage, as the gate harness does.
- **Native probe:** the chain without the barriers inside the hyper-connection and DeltaNet stages, 22 to 24 of the layer's dispatch barriers. Those kernels address memory by fixed geometry only, so the race stays in bounds, but their outputs are wrong. The probe is timed and never checked.
- **oMLX chain:** all four stages evaluated together, then one synchronization.
- **oMLX split:** each stage evaluated and synchronized in turn.

After the last round a barriered native chain and the last oMLX call were checked stage by stage against the captured boundaries. All 32 stage checks passed. Every block ran at nominal thermal state on AC power with zero new host swapouts.

The run used the build at `e8e055a`, before the [dense attention kernel](dense-attention.md) and the fused index scoring. Native attention-layer times are therefore older than the current graph. The DeltaNet-layer figures are current.

## Results

Medians of 32 kept calls, in milliseconds. Native cells give wall and GPU time.

| Layer, incoming offset | Native chain | Native split | Native probe | oMLX chain | oMLX split |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeltaNet, 0 | 10.08 / 9.90 | 10.60 / 9.96 | 9.46 / 9.27 | 8.48 | 9.26 |
| DeltaNet, 32,768 | 9.86 / 9.68 | 10.38 / 9.69 | 9.17 / 8.96 | 8.45 | 9.20 |
| DeltaNet, 63,488 | 10.81 / 10.59 | 11.05 / 10.31 | 10.15 / 9.96 | 9.56 | 10.18 |
| DeltaNet, 65,531 | 1.08 / 0.92 | 1.49 / 0.93 | 1.00 / 0.83 | 0.63 | 1.23 |
| Attention, 0 | 12.73 / 12.51 | 13.18 / 12.53 | 12.62 / 12.39 | 8.36 | 9.11 |
| Attention, 32,768 | 16.56 / 16.31 | 16.83 / 16.11 | 16.23 / 15.99 | 15.92 | 15.80 |
| Attention, 63,488 | 20.76 / 20.54 | 20.93 / 20.20 | 20.67 / 20.43 | 20.04 | 20.42 |
| Attention, 65,531 | 2.06 / 1.91 | 2.41 / 1.85 | 1.96 / 1.80 | 5.00 | 5.77 |

- **Submission.** In one command buffer, native wall time exceeds GPU time by 0.15 to 0.25 ms per layer, against 0.56 to 0.74 ms in four submissions. Per-chunk or double-buffered submission would remove most of the rest.
- **oMLX gains more from chaining.** Its DeltaNet layer drops 0.60 to 0.78 ms from split to chain, against 0.24 to 0.52 ms for native. On full chunks the native DeltaNet layer is 1.25 to 1.6 ms behind the oMLX chain, wider than the per-stage gaps suggested.
- **Barriers.** The probe takes 0.63 to 0.72 ms less GPU time than the chain on full-chunk DeltaNet layers and 0.11 to 0.32 ms less on attention layers, where only the hyper-connections drop barriers. That bounds what dependency-aware barriers could save. It does not show how much of it survives keeping the real dependencies.
- **Per-chunk estimate.** Thirty DeltaNet and ten attention layers, each repeating its captured layer, give 461.5 ms native chain against 412.7 ms oMLX chain at 32,768 and 531.9 against 487.3 ms at 63,488. The attention layers here predate two kernel changes. With the fused index scoring, since merged (see [fused index scoring](fused-index-scoring.md)), measured separately at about 1.4 ms and 3 ms less GPU time per attention layer at those offsets, the gap would shrink by about 14 and 30 ms per chunk. These estimates exclude PLE, embeddings and the output head.

## Limits

- **Independent inputs.** Each stage reads its own captured input, so stages in a chain do not depend on each other. Native still places a barrier between stages. MLX tracks dependencies and may overlap independent stages in one evaluation, which would overstate its chaining gain compared with a real layer. Passing each stage's output to the next would remove that difference; it was not done here.
- **Warm caches.** Repeating one layer keeps weights and inputs cached in a way 40 different layers would not.
- **Diagnostic only.** These samples are not gate pairs and are not in the speed history files. The 64K critical-path breakdown required for Step 3 is still unmeasured.

## Evidence

Under `$ARCHIVE/step2/20261207T223651Z-chained-layers` (external Step 2 archive; see [step2-handoff.md](step2-handoff.md#reproduce-the-archived-step-2-environment)): `results.json` (SHA-256 `fb57fb60bd7ff29ddc30794e5637f32b1e71ae205cda9afc4eeadebee0d8e33d`) with every call, its gap and thermal state, plus the run log, the host library, the metallib and the tool source.
