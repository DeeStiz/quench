# Barriers only on buffer hazards

> [Historical stage gate](../experiments.md#early-stage-gates). This trial reduced dispatch dependencies. The later [DeltaNet correction](engine-audit.md#deltanet-gate-reproducibility) concerns execution order within a threadgroup.

**Decision at the time.** Hold Step 3. The native graph now keeps a dispatch barrier only where a dispatch depends on an earlier one. That removes a quarter to a half of each stage's barriers with bit-identical outputs, but saves little GPU time: about 0.1 ms per full-chunk DeltaNet stage and 0.04 to 0.07 ms per stage on the four-row tail, roughly 3 to 4 ms per 2,048-token chunk. The [chained probe](chained-layers.md) that dropped every barrier in the hyper-connection and DeltaNet stages saved 0.6 to 0.7 ms per DeltaNet layer by racing work that is in fact serial. [Step 2 decision rules](../benchmarks.md#kernel-gate)

## What changed

[native_stages.py](../../tests/reference/native_stages.py) reads every kernel's buffer parameters from the Metal sources. A `device` pointer without `const` may be written, and an atomic counts as a write. Macro-defined kernels are matched through their macro calls and template instantiations through their base name.

`Device.run()` builds a barrier plan for the graph and passes it to `stage_run_mask`. It keeps the barrier before a dispatch that touches a buffer written since the last barrier, or writes a buffer read since then. A kernel the parser cannot match, or whose buffer count differs from its signature, keeps a barrier on both sides. `Device(host, lib, barriers="all")` restores a barrier before every dispatch.

Two stage tests cover the plan: one on a synthetic op list, including an unknown kernel and a slot-count mismatch, and one that compares a routing and token-packing graph run both ways.

## Results

Per stage on the captured chunks, each mode repeated back to back and alternated, median GPU time in milliseconds for three runs (all barriers / hazard barriers):

| Stage, incoming offset | Barriers | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: | ---: |
| Gated DeltaNet, 0 | 9 → 6 | 4.08 / 3.97 | 4.14 / 4.00 | 4.05 / 3.99 |
| Gated DeltaNet, 32,768 | 9 → 6 | 4.04 / 4.00 | 4.22 / 3.97 | 4.06 / 4.02 |
| Gated DeltaNet, 63,488 | 9 → 6 | 4.11 / 3.96 | 4.04 / 4.04 | 4.11 / 3.96 |
| Gated DeltaNet, 65,531 | 9 → 5 | 0.30 / 0.24 | 0.30 / 0.24 | 0.30 / 0.24 |
| Routed MoE, 32,768 | 15 → 10 | 3.73 / 3.60 | 3.75 / 3.60 | 3.64 / 3.66 |
| Routed MoE, 63,488 | 15 → 10 | 3.70 / 3.81 | 3.66 / 3.61 | 3.70 / 3.63 |
| Routed MoE, 65,531 | 14 → 9 | 0.39 / 0.35 | 0.39 / 0.35 | 0.39 / 0.34 |
| Sparse attention, 32,768 | 21 → 12 | 8.37 / 8.28 | 8.46 / 8.37 | 8.45 / 8.43 |
| Sparse attention, 63,488 | 21 → 12 | 10.38 / 10.22 | 10.25 / 10.29 | 10.46 / 10.38 |
| Sparse attention, 65,531 | 16 → 9 | 1.23 / 1.16 | 1.22 / 1.16 | 1.23 / 1.16 |
| Attention hyper-connection, 32,768 | 7 → 5 | 0.75 / 0.74 | 0.74 / 0.74 | 0.77 / 0.77 |
| MLP hyper-connection, 32,768 | 8 → 6 | 0.89 / 0.89 | 0.88 / 0.88 | 0.88 / 0.89 |

Every output was bit-identical between the two modes in all 60 stage runs. The hyper-connections show no change at any offset: their dispatches form one chain. Full-chunk MoE and sparse-attention differences are within the run-to-run spread; the four-row tail improves consistently in every stage. The tail rows match the 1 to 4 row decode and verify shapes, where fixed per-dispatch costs matter most.

The full alternating gate passed all 20 cases at nominal thermal state on AC power, with the same differing-bit counts as before: 3,169 sparse-attention values and two MLP hyper-connection values at 65,531, within tolerance. The native median was higher in 16 of 20 cases.

## Evidence

Under `$ARCHIVE/step2` (external Step 2 archive; see [step2-handoff.md](step2-handoff.md#reproduce-the-archived-step-2-environment)):

- Full gate: `20261207T234518Z-hazard-barriers-full-fylk5o06`, `results.json` SHA-256 `d041fd06939cbdc9d8f7789b970967e3a47ded8cb01478c50c9b43f0458ac8c7`
- Per-stage comparison script and three runs: `20261207T234000Z-hazard-barrier-ab`
