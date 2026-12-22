# Back-to-back stage timing

> [Historical stage gate](../experiments.md#early-stage-gates). The consecutive runs still trailed oMLX. [Submission overhead](submission-overhead.md) separates encoding from GPU time.

**Decision at the time.** Hold Step 3. Timed in blocks of consecutive dispatches, with no idle gaps, native is still slower than pinned oMLX in 18 of 20 cases in both runs. The idle gaps in the alternating gate were not hiding a native lead. This is a diagnostic and does not change the gate status. [Step 2 decision rules](../benchmarks.md#kernel-gate) · [Submission overhead](submission-overhead.md)

## Method

[burst_stages.py](../../tools/burst_stages.py) runs each engine in blocks of 12 consecutive dispatches of one stage and keeps the last 8 of each block. Each case has four rounds, and the engine that goes first alternates. The oMLX call arguments and cache objects are built before the block, so nothing runs between timed calls: the longest gap between kept calls was 0.04 ms for either engine. Each oMLX call still evaluates and synchronizes its outputs, and each native call waits for completion.

After the last round, the last oMLX call is checked against the captured boundary and the native output against the frozen tolerance, both untimed. All 20 cases matched in both runs. Both runs were on AC power at nominal thermal state throughout, with normal memory pressure and zero new host swapouts during each measured case.

## Results

Medians of 32 kept dispatches per engine, in milliseconds, for two full runs:

| Stage, incoming offset | Native wall, run 1 | Run 2 | Native GPU, run 1 | Run 2 | oMLX wall, run 1 | Run 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Routed MoE, 0 | 4.32 | 4.29 | 4.09 | 4.08 | 3.99 | 3.94 |
| Gated DeltaNet, 0 | 4.26 | 4.26 | 4.06 | 4.05 | 3.92 | 3.82 |
| Sparse attention, 0 | 6.85 | 6.82 | 6.63 | 6.59 | 3.59 | 3.50 |
| Attention hyper-connection, 0 | 0.94 | 0.91 | 0.75 | 0.75 | 0.77 | 0.74 |
| MLP hyper-connection, 0 | 1.05 | 1.03 | 0.89 | 0.89 | 0.82 | 0.81 |
| Routed MoE, 32,768 | 3.95 | 3.84 | 3.73 | 3.67 | 3.87 | 3.66 |
| Gated DeltaNet, 32,768 | 4.37 | 4.25 | 4.14 | 4.06 | 4.00 | 3.84 |
| Sparse attention, 32,768 | 9.98 | 10.00 | 9.75 | 9.80 | 9.99 | 9.84 |
| Attention hyper-connection, 32,768 | 0.90 | 0.91 | 0.74 | 0.75 | 0.68 | 0.73 |
| MLP hyper-connection, 32,768 | 1.05 | 1.03 | 0.89 | 0.88 | 0.80 | 0.79 |
| Routed MoE, 63,488 | 3.87 | 3.89 | 3.69 | 3.69 | 3.68 | 3.75 |
| Gated DeltaNet, 63,488 | 4.24 | 4.36 | 4.04 | 4.11 | 3.87 | 3.85 |
| Sparse attention, 63,488 | 13.37 | 13.54 | 13.13 | 13.32 | 11.97 | 12.13 |
| Attention hyper-connection, 63,488 | 0.90 | 0.91 | 0.75 | 0.75 | 0.71 | 0.71 |
| MLP hyper-connection, 63,488 | 1.13 | 1.03 | 0.96 | 0.88 | 0.96 | 0.81 |
| Routed MoE, 65,531 | 0.57 | 0.52 | 0.41 | 0.39 | 0.35 | 0.33 |
| Gated DeltaNet, 65,531 | 0.64 | 0.53 | 0.47 | 0.37 | 0.44 | 0.39 |
| Sparse attention, 65,531 | 1.42 | 1.40 | 1.24 | 1.23 | 4.09 | 4.06 |
| Attention hyper-connection, 65,531 | 0.33 | 0.25 | 0.18 | 0.12 | 0.23 | 0.21 |
| MLP hyper-connection, 65,531 | 0.46 | 0.31 | 0.32 | 0.18 | 0.32 | 0.22 |

- **Dense stages.** On full 2,048-row and 2,043-row chunks, MoE is 0.07 to 0.35 ms behind oMLX (the 32,768 case is unresolved: oMLX's four rounds span 3.81 to 4.02 ms in run 1 and one is slower than native), DeltaNet 0.35 to 0.51 ms and the hyper-connections 0.17 to 0.25 ms. Native GPU time alone is at or above the oMLX wall time in most of these cases, so the remainder is in the kernels as well as the harness.
- **Sparse attention.** The offset-0 figures predate the [dense attention kernel](dense-attention.md). Native takes 6.8 ms against 3.5 to 3.6 ms at offset 0 and 13.4 to 13.5 ms against 12.0 to 12.1 ms at 63,488. It is level at 32,768 and about 2.7 ms ahead on the four-row tail. The last alternating gate, for comparison, in milliseconds:

  | Incoming offset | Native wall, gate | Back to back | oMLX wall, gate | Back to back |
  | --- | ---: | ---: | ---: | ---: |
  | 0 | 7.95 | 6.85, 6.82 | 3.80 | 3.59, 3.50 |
  | 32,768 | 10.22 | 9.98, 10.00 | 9.90 | 9.99, 9.84 |
  | 63,488 | 15.35 | 13.37, 13.54 | 23.72 | 11.97, 12.13 |
  | 65,531 | 5.45 | 1.42, 1.40 | 6.40 | 4.09, 4.06 |

  Native had the lower gate median at 63,488 because oMLX took 23.7 ms there after an idle gap. Back to back oMLX takes about 12 ms and leads.
- **Harness.** Native wall time exceeds native GPU time by 0.13 to 0.26 ms in every case, in line with the back-to-back probes after command objects were reused.
- **Four-row tail.** Sub-millisecond cases moved by up to 0.15 ms between the two runs; treat differences there as unresolved.

## Limits

- Both engines synchronize after every stage here. A normal prefill does not, and the benchmark notes already say synchronized stage timers perturb the 64K schedule. The 64K critical-path breakdown that Step 3 requires is still unmeasured.
- Each case repeats one captured boundary, so data and weights stay cached in a way a real prefill across 40 layers would not match.
- Each round keeps its 12 prepared oMLX cache objects, with their output state, alive until the round ends. The gate frees outputs after every pair. Any cost of that falls on oMLX.
- These samples are not gate pairs and are not in the speed history files.

## Evidence

Under `$ARCHIVE/step2` (external Step 2 archive; see [step2-handoff.md](step2-handoff.md#reproduce-the-archived-step-2-environment)):

- Run 1: `20261207T214637Z-burst-full-4twshsba`, `results.json` SHA-256 `a5e917307d201c5aab961ac643cb872d18b8a145ea9047f5d8e6f65e28cb52b9`
- Run 2: `20261207T214756Z-burst-full-repeat-e6_l6s8t`, `results.json` SHA-256 `569d18cd837aee78fec42982a1a5c4c30966226f477d12765b4932cdf2a5d64e`
- Focused first run on the 32K MoE and DeltaNet stages: `20261207T214527Z-burst-focused-0kz72kzb`

Each report holds every dispatch with its block position, gap since the previous call and thermal state around the block.
