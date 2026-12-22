# Stage submission overhead

> [Historical stage gate](../experiments.md#early-stage-gates). [Chained layers](chained-layers.md) tested whether fewer submissions also helped against a similarly grouped reference.

**Decision at the time.** Hold Step 3. Reusing one command allocator and command buffer removes 0.14 to 0.35 ms of wall time per stage in three of four back-to-back probes; the 32K MoE stage did not change. The alternating gate does not show it: there the native wall median still exceeds native GPU time by 0.16 to 0.70 ms, and the native median is still higher than pinned oMLX in 18 of 20 cases. [Step 2 decision rules](../benchmarks.md#kernel-gate) · [Staged projection kernel](staged-projection.md)

## Where the wall time went

`stage_phase_seconds` in [stage_device.m](../../src/stage_device.m) now reports five phases of the last submission. Medians of 25 submissions of the 32K DeltaNet graph, in milliseconds:

| Phase | New objects, back to back | New objects, after 200 ms idle | Reused, back to back | Reused, after 200 ms idle |
| --- | ---: | ---: | ---: | ---: |
| Create or reset command objects | 0.145 | 0.206 | 0.010 | 0.021 |
| Encode dispatches | 0.023 | 0.023 | 0.012 | 0.018 |
| Commit call | 0.009 | 0.011 | 0.006 | 0.011 |
| Commit return to GPU start | 0.173 | 0.472 | 0.080 | 0.094 |
| GPU end to wake-up | 0.087 | 0.082 | 0.077 | 0.082 |
| GPU time | 4.17 | 12.82 | 4.21 | 12.59 |

- **What changed.** The harness created a command allocator and command buffer for every submission. It now keeps one of each and resets the allocator, which is safe because each submission waits for completion.
- **Back-to-back gain.** Wall minus GPU time fell from 0.50 to 0.18 ms for DeltaNet, 0.51 to 0.16 ms for the attention hyper-connection and 0.30 to 0.16 ms for the four-row MoE tail. The 32K MoE stage did not improve: 0.32 ms before and 0.33 ms after. The reason is unexplained.
- **What remains back to back.** About 0.08 ms from commit to GPU start and 0.08 ms from GPU end to the waiting thread.

## Idle gaps dominate the gate

GPU time itself depends on how recently the GPU worked. The same 32K DeltaNet graph took 4.2 ms back to back, 4.3 to 5.2 ms after 20 ms idle and 12.6 to 12.8 ms after 200 ms idle. MoE went from 4.1 to 11.2 ms. The gate alternates native and reference runs and compares outputs between them, so both engines are timed after idle gaps.

Gate medians with reused command objects, one full run at nominal thermal state, in milliseconds:

| Stage, incoming offset | Native wall | Native GPU | oMLX wall |
| --- | ---: | ---: | ---: |
| Routed MoE, 0 | 4.27 | 4.05 | 3.87 |
| Gated DeltaNet, 0 | 4.25 | 4.06 | 4.04 |
| Routed MoE, 32,768 | 4.19 | 3.60 | 3.62 |
| Gated DeltaNet, 32,768 | 5.27 | 4.72 | 4.13 |
| Routed MoE, 63,488 | 4.36 | 4.08 | 4.16 |
| Gated DeltaNet, 63,488 | 5.38 | 5.16 | 5.08 |

Compared with the previous nominal run, the median gap between native wall and GPU time across all 20 cases went from 0.39 to 0.50 ms. That compares one run with one run. The gate does not resolve the back-to-back gain. Which phase holds the in-gate gap was not measured; the gate does not record phases.

A continuous prefill keeps the GPU busy, so the back-to-back figures are the closer model for it. [Back-to-back timing](back-to-back.md) measures both engines that way; the 64K critical-path breakdown required for Step 3 is still unmeasured.

## Evidence

Under `$ARCHIVE/step2` (external Step 2 archive; see [step2-handoff.md](step2-handoff.md#reproduce-the-archived-step-2-environment)):

- Phase probes before and after: `20261207T213400Z-submission-overhead-probes`
- Full gate, nominal thermal state: `20261207T213801Z-reused-commands-full-third-vpqawv47`, `results.json` SHA-256 `956fcfc7fc85e4dc9d3943168e41aba9b493e615a3d81b135f6d7f0d959ee219`
- Two attempts stopped by the memory probe on host swapouts, retained: `20261207T213512Z-reused-commands-full-wtifc0zs` and `20261207T213635Z-reused-commands-full-retry-41ov7ngn`

The completed gate passed all 20 cases on AC power with normal memory pressure and zero new host swapouts.
