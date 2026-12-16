# Memory planning

`build/quench check MODEL` tells you whether a model runs on a Mac, and with how much context, before anything is loaded. It reads `config.json` and the safetensors headers only. The same planner ([`src/model_plan.c`](../src/model_plan.c)) is meant to drive the server's defaults and admission next.

```sh
build/quench check ~/models/Qwen4-35B-A3B-abliterated-oQ4-mtp --dflash ~/models/Qwen4-35B-A3B-Dflash2
build/quench check ~/models/gemma-4-26b-a4b-it-4bit --memory-gib 16     # plan for another Mac
build/quench check ~/models/some-new-model --json
```

`check` reports:

- the model's family and what it can do, from the [registry](adding-a-model.md);
- this Mac: memory, Metal's recommended GPU working set and the Apple GPU family, probed past the SDK's newest named family so a newer chip reports its own number;
- the planned Metal allocation, split into weights (and the part copied), drafts, fixed state, KV cache and graph scratch;
- the verdict and the longest context that fits.

For a model no family claims, it names the closest supported family ("looks like a new version of Qwen4") and says whether the weights alone would fit. The exit status is 0 when the plan fits and 1 when it does not or the model is unsupported.

Options mirror the server's: `--capacity`, `--chunk`, `--kv-cache bf16|nvfp4`, `--mtp N`, `--dflash DIR` and `--no-dspark`. Defaults come from the family's row in [`src/provider_policy.c`](../src/provider_policy.c), as the server's do. A default capacity above the model's position limit is lowered to it; an explicit one is an error. `--memory-gib G` plans for a Mac with that much unified memory, estimating the working set as three quarters of it and the largest buffer as half. `--gpu-family N` records the family.

## What the verdict compares

The plan counts bytes as Metal does (`MTLDevice.currentAllocatedSize`), because that is what the working-set recommendation is measured against:

- A file-mapped weight span counts in full, rounded to the 16 KiB page.
- A tensor at an unaligned offset is copied into its own buffer **and** stays inside its mapped span, so it counts twice.
- Every other buffer is rounded to the page.

| Verdict | Condition |
| --- | --- |
| fits | total ≤ working set, the largest buffer ≤ Metal's limit, and 8 GiB of memory left for macOS and apps |
| tight | within the working set, but less than 8 GiB of memory left |
| does not fit | past the working set or the largest buffer |

The memory-mapped Qwen4 PLE tables (12 GiB on the oQ4 export) are read from disk as needed and are reported separately, outside the total. So are the DFlash2 candidate codebooks.

Counting Metal's way is conservative for checkpoints with many unaligned tensors. A mapped page that is never read may never become resident. Gemma 4 26B A4B is the extreme case: 12.2 of its 15.0 GiB of weights are copies. `check` prints a note when copies pass a tenth of the weights. Whether those duplicate pages cost physical memory has not been measured.

## How each family is planned

Each family has a planner next to its adapter: [`plan_qwen4.c`](../src/plan_qwen4.c), [`plan_inkling2.c`](../src/plan_inkling2.c), [`plan_nemotron_h.c`](../src/plan_nemotron_h.c), [`plan_qwen35.c`](../src/plan_qwen35.c) and [`plan_gemma4.c`](../src/plan_gemma4.c). A planner has two functions: weights (once per draft setting) and runtime (per capacity and chunk). `k_planners` in `model_plan.c` fails to compile when a family has no row.

- **Weights** replay the family's binder over the checkpoint index:
  - the generic binder in `checkpoint_bind.c`: contiguous spans up to 1 GiB, quantized groups mapped when untyped, and typed for Gemma;
  - Qwen3.5's own binder: 8-byte alignment, spans not required to be contiguous;
  - DSpark's binder: 8- or 16-byte alignment, `fuse_weight` kept on the CPU;
  - DFlash2's binder.
- **State and KV** follow each adapter's allocation code from `config.json`. This covers attention caches per layer and KV format, sliding rings capped at the window plus the chunk, DeltaNet, Mamba and short-conv state, verification snapshots, and draft-head buffers. A residual of 1–4 MiB per family covers constant slabs and small buffers.
- **Scratch** for Gemma is the closed form its `state()` allocates. The other families build graph pools, so their scratch is fitted as `a + b·chunk` to the measurements below:

  | Family | a (bytes) | b (bytes per row) | Adjustments |
  | --- | --- | --- | --- |
  | Qwen4 | 108,700,971 | 362,325.3 | NVFP4 −64 MiB; DFlash2 −1.4 MiB; trellis (oQ3h/oQ4h) ×1.4398 |
  | Inkling-2 | 12,243,584 | 282,688 | — |
  | Nemotron-H | 72,725,116 | 206,511.8 | BF16 +2.5 MiB |
  | Qwen3.5 | 636,203 | 149,674.7 | — |

  Qwen4 also adds the power-of-two pools that sparse prefill takes as the filled positions grow past 4,096. The code bounds this growth, but no run has filled a 64K or 128K context, so it is unmeasured. It adds up to 496 MiB at 131,072 positions with 2,048-row chunks.

## Calibration (M5 Max, 48 GiB, December 16, 2026)

[`tests/plan_probe.c`](../tests/plan_probe.c) opens each engine with the server's options in a fresh process and prefills 4,100 IDs. It records Metal's allocation after open and after the run.

| Configuration | Planned GiB | Measured GiB | Error |
| --- | --- | --- | --- |
| Qwen4 abliterated oQ4, 131,072, BF16, DFlash2 (live) | 24.760 | 24.277 | +1.99% |
| Qwen4 Swift oQ4e, 131,072, NVFP4, DFlash2 (live) | 22.979 | 22.496 | +2.15% |
| Qwen4 oQ3h, 131,072, BF16, DFlash2 (live) | 21.277 | 20.784 | +2.37% |
| Qwen4 oQ4h, 131,072, BF16, DFlash2 (live) | 25.190 | 24.699 | +1.99% |
| Qwen4 oQ4, 65,536, BF16, MTP 2 | 23.101 | 22.868 | +1.02% |
| Qwen4 oQ4, 65,536, NVFP4, MTP 2 | 22.094 | 21.860 | +1.07% |
| Qwen4 oQ4, 65,536, BF16, 512-row chunks | 22.298 | 22.240 | +0.26% |
| Inkling-2 Mini, 65,536, NVFP4, DSpark (live) | 17.383 | 17.391 | −0.05% |
| Inkling-2 Mini, 65,536, BF16 | 19.145 | 19.153 | −0.04% |
| Nemotron-H 30B-A3B, 65,536, NVFP4 (live) | 17.200 | 17.197 | +0.01% |
| Nemotron-H 30B-A3B, 65,536, BF16 | 17.460 | 17.458 | +0.01% |
| Qwen3.5 4B, 65,536 | 4.544 | 4.541 | +0.07% |
| Gemma 4 12B, 65,536 (live) | 11.602 | 11.598 | +0.03% |
| Gemma 4 26B A4B, 65,536 (live) | 17.293 | 17.289 | +0.03% |

All 25 measured configurations are within −0.1% to +0.3%, with Qwen4's unmeasured long-context pools left out. Including them, Qwen4 is 1–2.4% high. Every model and capacity in the [local service](server.md#local-service) plans as "fits" on this Mac.

What is not established:

- The scratch constants pass through only the chunks they were fitted to (512, 1,024 and 2,048), with one point each for the trellis factor and the NVFP4 and DFlash2 offsets.
- The long-context Qwen4 pools are a bound from the code.
- Only an M5 Max has been measured. The working-set and buffer estimates for other Macs come from Metal's documented behaviour, not from runs.

`make plan-gpu-test` repeats the comparison for the checkpoints present (GPU window required). It fails when a plan is more than 0.5% low or 3% high. `make model-plan-test` checks the arithmetic and verdicts on synthetic checkpoints and simulated 4–64 GiB Macs without a GPU.

## Adding a family's planner

Write `src/plan_<family>.c` with `weights` and `runtime` from [`src/model_plan_internal.h`](../src/model_plan_internal.h), mirroring the adapter's `stage_buffer` calls. Add it to `k_planners` and `PLAN_SOURCES` ([`mk/model_plan.mk`](../mk/model_plan.mk)). Then measure with `build/plan_probe` at two capacities and two chunks, fit any scratch constants, and add the family's checkpoints to `tests/plan_gpu_test.py`.
