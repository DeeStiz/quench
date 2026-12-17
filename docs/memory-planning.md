# Memory planning

`build/quench check MODEL` reports whether a model runs on a Mac, and with how much context, before anything is loaded. It reads `config.json` and the safetensors headers only. The same planner ([`src/model_plan.c`](../src/model_plan.c)) [plans each model in the server](#in-the-server).

```sh
build/quench check ~/models/Qwen4-35B-A3B-abliterated-oQ4-mtp --dflash ~/models/Qwen4-35B-A3B-Dflash2
build/quench check ~/models/gemma-4-26b-a4b-it-4bit --memory-gib 16 --gpu-family 9   # another Mac (an M3 or M4)
build/quench check ~/models/some-new-model --json
```

`check` reports:

- **Family and capabilities**, read from the [registry](adding-a-model.md).
- **This Mac**: memory, Metal's recommended GPU working set and the Apple GPU family. The family is probed past the SDK's newest named value, so a newer chip reports its own number.
- **GPU support**, from the same function the stage device uses to accept or refuse a GPU (`qd_hardware_support` in [`src/hardware_common.c`](../src/hardware_common.c)). Family 10 (M5) is "supported". Families 7 to 9 (M1 to M4) and 11 and up (M6 and later) are "expected to work, unverified": every capability is documented and the engine has not run there. Below family 7, on an older macOS than 26.2 or without an Apple silicon GPU, the GPU is "not supported", the line names the missing capability, and the memory plan is shown for reference. [Hardware support](hardware.md) has the table and the reasons.
- **The planned Metal allocation**: weights (and the part copied), drafts, fixed state, KV cache and graph scratch.
- **The verdict** and the longest context that fits.

For a model that no family claims, `check` names a supported family with the same name apart from the version: "a newer version of Qwen4" for `qwen5_moe`, or "an older relative of Gemma 4" for `gemma3`. It also names a shared chat format, as for `fish_omni`, and says whether the weights alone would fit.

| Exit status | Meaning |
| --- | --- |
| 0 | It fits |
| 1 | It does not fit, or this GPU cannot run Quench ("not supported"; an unverified GPU exits 0) |
| 2 | Usage error, an option the family rejects, or a draft (DFlash2 or DSpark) that cannot be read |
| 3 | The model is unsupported or its own checkpoint is unreadable |

Options mirror the server's: `--capacity`, `--chunk`, `--kv-cache bf16|nvfp4`, `--mtp N`, `--dflash DIR` and `--no-dspark`. Defaults come from the family's row in [`src/provider_policy.c`](../src/provider_policy.c), as the server's do.

- Without `--kv-cache`, KV is BF16 unless `QUENCH_KV_CACHE=nvfp4` is set for Qwen4, as in the server.
- Qwen4 with NVFP4 KV defaults to the server's rule (`qd_plan_default_capacity`, which the server calls too): 131,072 positions where `tune_context` allows (this Mac), else 65,536. It needs GPU family 10 or newer, where that default was measured, so `--memory-gib` without `--gpu-family 10` plans 65,536, as does family 9 or older. `check` has no `--no-autotune` or `--optimize memory`, which keep 65,536 in the server.
- A default capacity above the model's position limit is lowered to the limit. An explicit one past it is an error.
- NVFP4 on a family without it is refused, as the server refuses it.

`--memory-gib G` plans for a Mac with that much unified memory. These limits are assumptions, not measurements:

- working set: two-thirds of memory below 36 GiB and three-quarters from there (this M5 Max with 48 GiB reports 0.78);
- largest buffer: half of memory (0.585 measured).

## What the verdict compares

The plan counts bytes as Metal does (`MTLDevice.currentAllocatedSize`), because that is what Metal's working-set recommendation is measured against:

- A file-mapped weight span counts in full, from the 16 KiB page that holds its first byte to the page that holds its last.
- A tensor at an unaligned offset is copied into its own buffer. Copied bytes that a mapped span's pages also cover count twice (`weight_duplicates`).
- Every other buffer is rounded to the page.

| Verdict | Condition |
| --- | --- |
| fits | total within seven-eighths of the working set, and the largest buffer within Metal's limit |
| tight | in the working set's last eighth, leaving little room for other GPU work such as the image lane |
| does not fit | past the working set or the largest buffer |

The working set already leaves a quarter to a third of memory to macOS.

These are reported separately and kept out of the total:

- the memory-mapped Qwen4 PLE tables (12 GiB on the oQ4 export), read from disk as needed;
- the DFlash2 candidate codebooks.

### Spans hold only tensors read in place

The binder and the planner lay out spans with one function, `qd_bind_layout` in [`src/bind_layout.c`](../src/bind_layout.c):

1. Tensors of one shard are grouped while they are contiguous, up to 1 GiB from the page that holds the group's first byte.
2. Within a group, a span starts and ends on tensors read in place. Copies at either end of a group are left out.
3. A run of copies inside a group splits the span when the run holds at least one whole page that no tensor read in place shares. Otherwise the span bridges it, because a split would map the same pages and only add a buffer.

Buffer count is no constraint here. Each copy is already its own buffer, and the residency set takes about 870,000 allocations (`stage_device.m`), so a split is worth making whenever it frees a page. On the two Gemma checkpoints any threshold from 0 to 64 freed pages gives the same spans. The untyped checkpoints (Qwen4, Nemotron-H, Inkling-2) have many runs of copies that free one to four pages. Requiring four pages instead of one would save about 20–100 mappings per checkpoint, at a cost of a few MiB mapped twice. The DFlash2 and DSpark loaders keep their own whole-group mappings (`QD_BIND_WHOLE_GROUP`); the planner models them that way.

`weight_buffers` in `check --json` counts the Metal buffers the weights take: mappings plus copies. `make bind-layout-test` checks the layout without a GPU.

Gemma's typed binder copies every unaligned tensor, and those copies used to sit inside mapped spans. With whole-group spans, 3.12 GiB of Gemma 4 12B's weights and 1.74 GiB of 26B A4B's were mapped and copied. The binder now maps only what it reads in place:

| Checkpoint | Weights before → after (GiB) | Copied | Duplicates before → after | Buffers before → after | Largest buffer before → after (MiB) |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | 9.365 → 6.244 | 5.112 GiB | 3.121 GiB → 78 KiB | 1,110 → 1,113 | 1,021.6 → 480.0 |
| Gemma 4 26B A4B | 14.971 → 13.231 | 12.205 GiB | 1.740 GiB → 38 KiB | 1,221 → 1,221 | 955.8 → 659.1 |
| Qwen4 oQ4 (live) | 19.657 → 19.617 | 0.085 GiB | 42.2 MiB → 2.0 MiB | 743 → 794 | 1,016.0 → 1,016.0 |
| Qwen4 oQ3h | 15.824 → 15.669 | 0.207 GiB | 163.5 MiB → 4.9 MiB | 1,448 → 1,621 | 1,022.1 → 743.7 |
| Qwen4 oQ4h | 19.737 → 19.604 | 0.174 GiB | 139.0 MiB → 3.4 MiB | 1,277 → 1,413 | 1,020.5 → 812.0 |
| Nemotron-H 30B-A3B | 16.574 → 16.558 | 0.019 GiB | 17.0 MiB → 1.2 MiB | 258 → 299 | 1,023.4 → 996.6 |
| Inkling-2 Mini | 15.560 → 15.494 | 0.073 GiB | 70.4 MiB → 2.8 MiB | 550 → 671 | 1,017.5 → 831.5 |

"Duplicates" here are copied bytes inside a mapped span's pages, on both sides. The remainder after the change is the first and last page each copy shares with a neighbouring span. Qwen4's MTP head moves too: 511,180,800 → 511,115,264 B on oQ4. Planned totals at the default 65,536 positions fall from 11.602 to 8.481 GiB on Gemma 4 12B and from 17.293 to 15.553 GiB on 26B A4B. Every row of the calibration table below for Gemma, Qwen4, Nemotron-H and Inkling-2 was measured with the old binder. Their planned totals have since fallen (for example Qwen4 oQ4 at 65,536 BF16 MTP 2 from 23.101 to 23.062 GiB, Inkling-2 BF16 from 19.145 to 19.079, Nemotron-H BF16 from 17.460 to 17.445), so they need measuring again. Qwen3.5's own binder is unchanged.

Process footprint shows the copies (Gemma 26B: 14.65 GiB, against 17.29 GiB counted by Metal). Clean file pages never appear in footprint, though, so whether Metal kept the duplicate mapped pages resident was never measured. With the old binder, Metal's `currentAllocatedSize` matched a plan that counted them (+0.02–0.03% on Gemma).

## How each family is planned

Each family has a planner next to its adapter: [`plan_qwen4.c`](../src/plan_qwen4.c), [`plan_inkling2.c`](../src/plan_inkling2.c), [`plan_nemotron_h.c`](../src/plan_nemotron_h.c), [`plan_qwen35.c`](../src/plan_qwen35.c) and [`plan_gemma4.c`](../src/plan_gemma4.c). Each planner has two functions:

- `weights`, called once per draft setting;
- `runtime`, called per capacity and chunk.

`k_planners` in `model_plan.c` fails to compile when a family has no row.

**Weights** replay the family's binder over the checkpoint index:

- the generic binder in `checkpoint_bind.c`: spans of tensors read in place (above), quantized groups mapped when untyped, typed for Gemma, and Qwen4's `qd_weights_align` copies;
- Qwen3.5's own binder: 8-byte alignment, spans not required to be contiguous, and single-file checkpoints such as ACE-Music's LM, plus the two `loop/` files of a looped model;
- DSpark's binder: 8- or 16-byte alignment, with `fuse_weight` kept on the CPU;
- DFlash2's binder.

**State and KV** follow each adapter's allocation code from `config.json`:

- attention caches per layer and KV format;
- sliding rings capped at the window plus the chunk;
- DeltaNet, Mamba and short-conv state;
- verification snapshots and draft-head buffers.

A residual of 1–4 MiB per family covers constant slabs and small buffers.

**Scratch** for Gemma is the closed form its `state()` allocates. The other families build graph pools, so their scratch is fitted to the measurements below:

| Family | Scratch model (chunk K rows) |
| --- | --- |
| Qwen4 | Piecewise through 241,975,296 B at 43 rows, 294,207,488 at 512 and 850,739,200 at 2,048, held below 43. NVFP4 and DFlash2 subtract 64 MiB and 1.4 MiB, scaled by K/2,048. Trellis (oQ3h/oQ4h) multiplies by 1.4398. |
| Inkling-2 | 12,243,584 + 282,688·K on Mini. The loader pins the hidden, head and expert counts; a wider expert MLP or loop gate adds its per-row buffers |
| Nemotron-H | 72,725,116 + 206,511.8·K on Lightning 30B, plus 2.5 MiB with BF16 KV, scaled by the forward pass's pooled buffers. That pool count gives 177.9 and 495.1 MB at 512 and 2,048 rows against the fitted 178.5 and 495.7 MB; most of the constant is the expert tiles' padding |
| Qwen3.5 | 636,203 + 149,674.7·K on 4B; the per-row term scales with the scratch pool's widths (hidden, MLP, linear and attention) |

Inkling-2, Nemotron-H and Qwen3.5 take this scratch from one pool, [`src/scratch_pool.c`](../src/scratch_pool.c): sizes rounded up to 64 bytes, one buffer list per size, reused across graphs and across the layers of one graph. The pool creates buffers through a function its owner supplies, so it runs without a GPU. `make scratch-pool-test` replays the requests of Nemotron-H's `build_forward` for Lightning 30B on a backend that only counts: 186,368 B for one row and 495,117,056 B for a 2,048-row chunk, the 495.1 MB above. Qwen4 (`src/decode_build.c`, power-of-two size classes freed per scope) and Gemma 4 (a fixed list allocated once) keep their own allocators.

Qwen4 also adds the power-of-two pools that sparse prefill takes as the filled positions grow past 4,096. That growth is a bound taken from the code: up to 496 MiB at 131,072 positions with 2,048-row chunks, never measured.

## Calibration (M5 Max, 48 GiB, December 16, 2026)

[`tests/plan_probe.c`](../tests/plan_probe.c) opens each engine with the server's options in a fresh process, prefills 4,100 IDs and records Metal's allocation. The first rows are planned against the allocation after the run; "open" rows, whose prompt did not fit, against the allocation after open.

| Configuration | Planned GiB | Measured GiB | Error |
| --- | --- | --- | --- |
| Qwen4 abliterated oQ4, 131,072, BF16, DFlash2 (live) | 24.760 | 24.277 | +1.99% |
| Qwen4 Swift oQ4e, 131,072, NVFP4, DFlash2 (live) | 22.979 | 22.496 | +2.15% |
| Qwen4 oQ3h, 131,072, BF16, DFlash2 (live) | 21.275 | 20.784 | +2.36% |
| Qwen4 oQ4h, 131,072, BF16, DFlash2 (live) | 25.188 | 24.699 | +1.98% |
| Qwen4 oQ4, 131,072, BF16, MTP 2 | 24.987 | 24.504 | +1.97% |
| Qwen4 oQ4, 65,536, BF16, MTP 2 | 23.101 | 22.868 | +1.02% |
| Qwen4 oQ4, 65,536, NVFP4, MTP 2 | 22.094 | 21.860 | +1.07% |
| Qwen4 oQ4, 65,536, BF16, 512-row chunks | 22.298 | 22.240 | +0.26% |
| Qwen4 oQ4, 4,096 (open) | 20.541 | 20.606 | −0.32% |
| Inkling-2 Mini, 65,536, NVFP4, DSpark (live) | 17.383 | 17.391 | −0.05% |
| Inkling-2 Mini, 65,536, NVFP4, 2,048-row chunks | 17.719 | 17.736 | −0.09% |
| Inkling-2 Mini, 65,536, BF16 | 19.145 | 19.153 | −0.04% |
| Inkling-2 Mini, 4,096 (open) | 16.443 | 16.458 | −0.09% |
| Nemotron-H 30B-A3B, 65,536, NVFP4 (live) | 17.200 | 17.197 | +0.01% |
| Nemotron-H 30B-A3B, 65,536, BF16 | 17.460 | 17.458 | +0.01% |
| Nemotron-H 30B-A3B, 65,536, 512-row chunks | 16.904 | 16.902 | +0.01% |
| Nemotron-H 30B-A3B, 4,096 (open) | 16.628 | 16.626 | +0.02% |
| Qwen3.5 4B, 65,536 | 4.544 | 4.541 | +0.07% |
| Qwen3.5 4B, 65,536, 512-row chunks | 4.330 | 4.326 | +0.08% |
| Qwen3.5 4B, 4,096 (open) | 2.383 | 2.379 | +0.16% |
| Gemma 4 12B, 65,536 (live) | 11.602 | 11.598 | +0.03% |
| Gemma 4 12B, 65,536, 512-row chunks | 10.918 | 10.915 | +0.03% |
| Gemma 4 12B, 4,096 (open) | 10.664 | 10.661 | +0.03% |
| Gemma 4 26B A4B, 65,536 (live) | 17.293 | 17.289 | +0.02% |
| Gemma 4 26B A4B, 4,096 (open) | 16.122 | 16.117 | +0.03% |

The earlier parity window gives an out-of-sample check. Those runs used `quench-generate` at 32–43-row chunks and 79–106 positions, and were not used for fitting:

| Configuration | Planned GiB | Measured GiB | Error |
| --- | --- | --- | --- |
| Qwen4 oQ4, MTP 2, 43 rows | 20.526 | 20.525 | +0.00% |
| Inkling-2 Mini, DSpark, 34 rows | 16.471 | 16.469 | +0.01% |
| Nemotron-H, 37 rows | 16.699 | 16.696 | +0.02% |
| Qwen3.5 4B, 32 rows | 2.265 | 2.261 | +0.17% |
| Gemma 4 12B, 34 rows | 9.404 | 9.397 | +0.07% |

**Accuracy.** Inkling-2, Nemotron-H, Qwen3.5 and Gemma 4 are within −0.09% to +0.17% on every row. Qwen4 is within ±0.32% where the context stayed under 4,096 positions. With 2,048-row chunks at 64K and 128K capacities Qwen4 plans 1.0–2.4% high: the long-context pool bound, which grows with the chunk, while these prompts stopped at 4,100 IDs. With 512-row chunks the bound is smaller (+0.26%). Every model and capacity in the [local service](server.md#local-service) plans as "fits".

**Not established:**

- **Scratch at untested chunks.** Inkling-2 has been measured only at 1,024 and 2,048 rows; Nemotron-H, Qwen3.5 and Qwen4 at 512 and 2,048 rows (plus 32–43 rows from the first window). The trellis factor and the NVFP4 and DFlash2 offsets rest on one point each.
- **Qwen4 long-context pools.** They are a bound from the code.
- **Decode with many tokens.** The calibration probe generated 4 tokens (`plan-gpu-test` now generates 64).
- **Looped Qwen3.5.** A loop sidecar's extra visits, files, scratch row buffer and position cap come from the code (`q35_loop_load`, `q35_visits`); no looped model has been measured.
- **Other Macs.** Only an M5 Max has been measured. The working-set and buffer figures for other Macs are assumptions, and the GPU verdict for other families comes from [Apple's documentation](hardware.md#sources).

Before planning, `quench check` runs the adapter's own CPU-only configuration check (Qwen4's `src/qwen4_config.c`, Nemotron-H, Qwen3.5 with its loop and tensor manifest, Inkling-2 and Gemma 4). A checkpoint the engine would refuse exits 3, however much memory there is. Qwen4's check takes 2 to 48 layers; the plan counts the linear and attention layers for state and KV, and graph scratch does not depend on the count ([Qwen4 dimensions](qwen4-dimensions.md#layer-count-limits)). A plan whose graph scratch passes the engines' 6 GiB limit (`QD_ENGINE_SCRATCH_LIMIT`) does not fit, however much memory there is; a smaller chunk needs less. Drafts go through their loaders' checks too (`src/dflash_check.c`, `src/dspark_check.c`: config, tensor ranges and shapes, DFlash2's codebook sizes), and a draft the loader would refuse exits 2. `QUENCH_PLAN_SKIP_ADAPTER_CHECK=1` turns these checks off for the planner's synthetic tests only.

`make plan-gpu-test` repeats the comparison for the checkpoints present, with 64 generated tokens (GPU window required). It fails when a plan is more than 0.5% low or 3% high. `make model-plan-test` checks the arithmetic and verdicts without a GPU, on synthetic checkpoints and on simulated 4–64 GiB Macs. It also covers the GPU verdict for each family, JSON escaping and rejected options.

## In the server

`quench-server` links the planner and uses it in four places ([`src/server_plan.c`](../src/server_plan.c), [server guide](server.md#memory-planning)).

| Where | What the plan decides |
| --- | --- |
| Default capacity | The value comes from `qd_plan_default_capacity`, the one copy of the rule. A plan never lowers it. |
| Startup | One log line for the primary. An explicit `--capacity` that does not fit stops the start. A default that does not fit starts with a warning. |
| Model switch | A plan past the working set less what the other lanes hold is refused with HTTP 503 before the active model is closed. |
| `/v1/models` | `quench.memory` per LLM, from plans made at startup and on a background thread. |

`--allow-overcommit` turns the refusals into warnings. `quench-server ... --plan` prints the plans for a set of server arguments and exits.

The server asks for the plan of what it opens: its capacity, the family's chunk (or `--chunk` for Qwen4), the slot's KV format and DFlash2 folder, and `--no-dspark`. A profile from `quench-tune` can lower the chunk or change the MTP depth afterwards, which the plan does not see; a smaller chunk needs less scratch than planned.

Three things stay as they were:

- **Lane admission.** `src/server_lanes.c` still admits and evicts by `est_bytes` (1.25 times the safetensors bytes plus 0.5 GiB) against `--gpu-budget-gib` (32 GiB by default). On the live primary that estimate is 41.5 GiB against a 24.72 GiB plan, because it counts the 12 GiB of PLE tables that stay on disk. Replacing it would change which lanes stay resident together.
- **A default that does not fit.** On a 32 GiB Mac the Qwen4 default of 65,536 positions plans to 22.09 GiB against a 21.33 GiB assumed working set, and 10,240 positions is the most that fits (8,192 with DFlash2; 4,096 and 1,024 with BF16 KV). The server keeps 65,536 and warns. Lowering the default to what fits was not adopted: it would change a context length the server has always given, on Macs whose limits are assumed.
- **Models the planner will not plan.** A checkpoint whose adapter check refuses it, or a capacity past the planner's position limit, loads as before. A Gemma checkpoint whose `max_position_embeddings` is under 65,536 is one: the planner stops its default there, while the server opens 65,536.

## Adding a family's planner

1. Write `src/plan_<family>.c` with `weights` and `runtime` from [`src/model_plan_internal.h`](../src/model_plan_internal.h), mirroring the adapter's `stage_buffer` calls.
2. Add it to `k_planners` and `PLAN_SOURCES` (Makefile), and to [`mk/portable-files`](../mk/portable-files).
3. Measure with `build/plan_probe` at two capacities and two chunks, fit any scratch constants, and add the family's checkpoints to `tests/plan_gpu_test.py`.
