# Memory planning

For a model-free GPU diagnostic, use [`quench check --kernels`](hardware.md#check-metal-kernels).

`build/quench check MODEL` reports whether a model runs on a Mac, and with how much context, before anything is loaded. It reads `config.json` and the safetensors headers only. The same planner ([`src/model_plan.c`](../src/model_plan.c)) [plans each model in the server](#in-the-server).

```sh
build/quench check ~/models/Qwen4-35B-A3B-abliterated-oQ4-mtp --dflash ~/models/Qwen4-35B-A3B-Dflash2
build/quench check ~/models/gemma-4-26b-a4b-it-4bit --memory-gib 16 --gpu-family 9   # another Mac (an M3 or M4)
build/quench check ~/models/some-new-model --json
```

`check` reports:

- **Family and capabilities**, read from the [registry](adding-a-model.md).
- **This Mac**: memory, Metal's recommended GPU working set and the Apple GPU family. The family is probed past the SDK's newest named value, so a newer chip reports its own number.
- **GPU support**, from the same function the stage device uses to accept or refuse a GPU (`qd_hardware_support` in [`src/hardware_common.c`](../src/hardware_common.c)). Family 10 (M5) is "supported". Families 8, 9 (M2 to M4) and 11 and up (M6 and later) are "expected to work, unverified": every capability is documented and no output has been verified there. Family 7 (M1) is "unverified", with what an [M1 Max](hardware.md) showed. Below family 7, on an older macOS than 26.2 or without an Apple silicon GPU, the GPU is "not supported", the line names the missing capability, and the memory plan is shown for reference. [Hardware support](hardware.md) has the table and the reasons.
- **The planned Metal allocation**: weights (and the part copied), drafts, fixed state, KV cache and graph scratch.
- **The verdict**, the suggested context for this Mac, the longest context that fits and the model's own maximum.

For a model that no family claims, `check` names a supported family with the same name apart from the version: "a newer version of Qwen4" for `qwen5_moe`, or "an older relative of Gemma 4" for `gemma3`. It also names a shared chat format, as for `fish_omni`, and says whether the weights alone would fit.

| Exit status | Meaning |
| --- | --- |
| 0 | It fits |
| 1 | It does not fit, or this GPU cannot run Quench ("not supported"; an unverified GPU exits 0) |
| 2 | Usage error, an option the family rejects, or a draft (DFlash2 or DSpark) that cannot be read |
| 3 | The model is unsupported or its own checkpoint is unreadable |

Options mirror the server's: `--capacity`, `--chunk`, `--kv-cache bf16|nvfp4|q8|k8v4`, `--mtp N`, `--dflash DIR` and `--no-dspark`. Defaults come from the family's row in [`src/provider_policy.c`](../src/provider_policy.c), as the server's do. Three more choose the steps whose scratch is counted ([below](#which-steps-the-scratch-covers)): `--prompt N` and `--tokens T` plan one request, and `--plain` plans decoding without drafts, as `quench-generate --mtp 0` runs it. `quench check` also plans Qwen3-TTS checkpoints (`--capacity` in codec frames).

- `--expert-bits B`, `--rest-bits B`, `--no-vision` and `--no-mtp` plan a requantised [Mistral 5 NemoChonk](nemochonk.md) without converting it.
- Without `--kv-cache`, KV is BF16 unless `QUENCH_KV_CACHE=nvfp4` is set for Qwen4, as in the server.
- Qwen4 with NVFP4 KV defaults to the server's rule (`qd_plan_default_capacity`, which the server calls too): 131,072 positions where `tune_context` allows (this Mac), else 65,536. It needs GPU family 10 or newer, where that default was measured, so `--memory-gib` without `--gpu-family 10` plans 65,536, as does family 9 or older. `check` has no `--no-autotune` or `--optimize memory`, which keep 65,536 in the server.
- A default capacity above the model's position limit is lowered to the limit. An explicit one past it is an error that names the model's own maximum and what fits. `--capacity max` plans the longest context that fits with room to spare. JSON output has `engine_max_capacity`, `model_max_context` and `recommended_context` (also printed as `Suggested context`).
- Quantized KV (`nvfp4`, `q8`, `k8v4`) on a family without it is refused, as the server refuses it.
- `--expert-memory auto|all|GIB` plans any MoE family with `QD_CAP_SSD_EXPERTS` with [some experts on the SSD](ssd-experts.md) (measured on NemoChonk, wired for eight families). `auto`, the default, does so only for a model that does not fit otherwise. On [Nano GGUF](nemochonk.md#gguf-companions), this budget applies to the target experts. With `--mtp 1` through `--mtp 3`, a NemoChonk plan includes its full resident [draft head](nemochonk.md#mtp-drafts). Temporary image buffers are extra.
- `--prefill auto|bf16|int8` plans the scratch of [8-bit prompt projections](int8-prefill.md) when that GPU would run them.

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

With experts on the SSD, 0.5.0 also checks whether the cache budget
covers half the expert bytes. Below that threshold the verdict is
"tight". Padding can make the estimate optimistic. The [slot-count
trial](performance-trials.md#packing-mixed-gguf-experts) shows when
the byte and slot thresholds disagree.

These are reported separately and kept out of the total:

- the memory-mapped Qwen4 PLE tables (12 GiB on the oQ4 export), read from disk as needed;
- the DFlash2 candidate codebooks.

### Planning beside other apps

`quench recommend` and `quench optimize` show the weight, draft, fixed state, KV and scratch estimates for the selected plan. They include resident experts and media buffers when present. The GPU budget is the smaller of Metal’s recommended working set and the memory remaining after reserving one eighth of physical RAM for macOS and accounting for other apps. The limit with headroom leaves the final eighth of that budget free. The largest buffer, scratch and expert checks still apply. On macOS a missing Metal limit or a failed reading of memory held by other apps blocks the recommendation.

For a requested context that does not fit, `optimize MODEL` checks a smaller context before suggesting it. A coding calibration with an external draft first checks whether the same context fits without it. If neither plan fits, free memory in other apps or try a lower-bit quantization or smaller model. The suggestions leave the requested launch unchanged. Diagnostics go to stderr so that command output and calibration JSON remain usable in scripts.

### Benchmark memory limits

The [benchmark probe](../tools/memory_probe.py) measures process footprint separately from the Metal allocation above. It reads physical RAM with `sysctl hw.memsize` and counts anonymous and compressed pages minus purgeable pages from `vm_stat`. It subtracts the initial footprint of an already running benchmark process from that count to avoid charging it twice.

The ceiling is the smaller of seven twelfths of physical RAM and the memory left after other apps and the one-eighth system reserve. A lightly loaded 48 GiB Mac keeps the 28 GiB ceiling. The corresponding upper bounds on 16 GiB and 128 GiB machines are 9.33 GiB and 74.67 GiB. These are process limits. Check the actual Metal working set on each Mac before choosing a model or context.

`MemoryProbe` records `footprint_limit_bytes` at the start of each window. Timings require a positive footprint within that limit, normal memory pressure and no new swapouts throughout the window. Missing telemetry or no remaining headroom stops the run. `QUENCH_ALLOW_PRESSURE=1` lets an accuracy run continue after a valid out-of-bounds sample, but the window remains ineligible for timing.

### Copied weights stay out of the file cache

A tensor that the GPU can't read in place is copied into a buffer of its own. A plain `read` for that also leaves the file's pages in macOS's file cache, so for a while the model takes its size twice ([measured](experiments.md#december-23-2026-copied-weights-and-the-file-cache)). The planner can't see this, because the second copy isn't Quench's.

So every loader copies weights through [`src/weight_read.c`](../src/weight_read.c). It reads whole pages past the cache with `F_NOCACHE`, four windows of 8 MiB at once, and copies the tensors out. The flag alone isn't enough: with reads that don't start and end on a page, most of the file still ends up cached. Weights read in place are mapped, and the file cache holds their only copy, so they don't go through it.

[Prompts and conversations kept on disk](server.md#keep-the-prompt-cache-across-restarts) follow the same rule. [`src/park_store.c`](../src/park_store.c) reads them through one window of 8 MiB.

The cache also gets in the way when models are switched. After a model that is read in place closes, its pages stay cached. If the next one copies its weights, macOS used to compress those new buffers while they were being filled, and keep the old pages. So the binders allocate the buffers of a file, pin them with `stage_pin_buffers`, and only then read. macOS can't compress pinned memory, so it drops the old model's pages.

For a [mapped span](#spans-hold-only-tensors-read-in-place) of at least
16 MiB, the shared checkpoint binder [asks macOS](../src/mapped_read.h)
to read ahead on ranges whose middle page is absent. After a successful
hint it commits the pending buffers before mapping another span. Reading
too far ahead [can fill the cache twice](experiments.md#reading-ahead-on-cold-weight-mappings).
The hint never crosses a span boundary. The file layout, copy path and
final residency check are the same with or without the hint. Older
SDKs and failed hints use ordinary demand paging.

Five tests keep it that way:

- `make file-cache-lint-test` lists every call in `src/` that reads or maps a file, with its reason. A new one fails until it uses the reader or is listed. A loader that reads many tensors must pin them first.
- `make weight-read-test` reads a file and asks macOS which of its pages are cached. None may be. It runs on the Mac before each `make portable-test`.
- `make park-store-test` asks the same about a saved prompt, at the same time.
- `tests/file_cache_gpu_test.py` loads real models and fails if more is cached than the weights they read in place.
- `tests/file_cache_server_test.py` switches a running server from Qwen4 to other models, and fails if macOS compresses their weights.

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

The [planner timing comparison](performance-trials.md#planning-time)
measures how long it took to produce the same plans with different
metadata readers. It does not measure model loading.

Each family has a planner next to its adapter: [`plan_qwen4.c`](../src/plan_qwen4.c), [`plan_inkling2.c`](../src/plan_inkling2.c), [`plan_nemotron_h.c`](../src/plan_nemotron_h.c), [`plan_qwen35.c`](../src/plan_qwen35.c), [`plan_gemma4.c`](../src/plan_gemma4.c), [`plan_mistral5.c`](../src/plan_mistral5.c) (NemoChonk's converted and consolidated formats; [details](nemochonk.md#memory-plan-srcplan_mistral5c)), [`plan_muse_glimmer.c`](../src/plan_muse_glimmer.c) ([Muse Glimmer](muse-glimmer.md)), [`plan_lfm3.c`](../src/plan_lfm3.c) ([LFM3](lfm3.md)), [`plan_decoder.c`](../src/plan_decoder.c) (Qwen3, Llama 3, GLM-4.7-Flash, GPT-OSS and Mistral Small 4), [`plan_qwen4_exp.c`](../src/plan_qwen4_exp.c) (Qwen4-Exp) and [`plan_dory2.c`](../src/plan_dory2.c) ([Dory2.0](dory2.md#memory)). Each planner has two functions:

- `weights` runs once per draft setting.
- `runtime` runs for each capacity and chunk size.

`k_planners` in `model_plan.c` checks the family count at compile time. Each family needs a planner row.

**Weights** replay the family's binding decisions over the checkpoint index.

- The generic binder in `checkpoint_bind.c` plans spans for tensors read in place. It supports byte-aligned quantized groups for untyped loads, typed loads for Gemma and Qwen4's `qd_weights_align` copies.
- Qwen3.5 uses 8-byte alignment. Its spans can include gaps. It also supports single-file checkpoints such as ACE-Music's LM and two `loop/` files in a looped model.
- Converted NemoChonk uses the generic typed binder. The cached weight plan and the engine both skip the three [input tables](nemochonk.md#token-embedding-memory). The original Mistral checkpoint has a separate sizing calculation.
- DSpark uses 8- or 16-byte alignment and keeps `fuse_weight` on the CPU.
- DFlash2 has its own binder.

**State and KV** follow the adapter's configuration and allocation rules. The plan counts each layer's attention cache in the selected format, sliding rings sized for the window and the largest enabled block, recurrent state, verification snapshots and draft-head buffers. On converted NemoChonk, state also covers three shared buffers for packed inputs, each sized for `min(chunk, capacity)` rows.

A residual of 1–4 MiB per family covers constant slabs and small buffers.

**Prompt and verification widths.** A four-row prompt can still use an eight-row verification block (the pending ID and seven drafts). Shared ID buffers, sliding rings and scratch must cover the larger operation, bounded by capacity. The [width helper](../src/verify_width.h) does not change prompt boundaries. Gemma and Muse Glimmer distinguish disk prefixes when a larger ring changes their layout. A small `--chunk` no longer reduces the reserved verification space on copy-enabled adapters.

**Scratch** comes from each adapter's own allocation code wherever that code runs without Metal:

- **Inkling-2, Nemotron-H and Qwen3.5** build a graph for every step and take its scratch from one pool, [`src/scratch_pool.c`](../src/scratch_pool.c): sizes rounded up to 64 bytes, one buffer list per size, reused across graphs and across the layers of one graph. A request whose own size has no free buffer takes the free buffer of the smallest larger size that an earlier graph created, and only then creates one. Each engine builds, without running it, its whole chunk's graph (the chunk's rows, or the capacity's when fewer, with the head) when it opens (`nh_graph_prime`, `q35_forward_prime`, `ink_graph_prime`), so every later graph, whatever its rows, runs in those buffers. Qwen3.5 then builds a decode step, and with copied drafts a whole verify block: their attention records can be larger than any buffer of a short chunk. The pool creates buffers through a function its owner supplies. Each adapter's forward graph builder is in a file with no Metal calls ([`nemotron_h_graph.c`](../src/nemotron_h_graph.c), [`qwen35_forward.c`](../src/qwen35_forward.c), [`inkling2_graph.c`](../src/inkling2_graph.c)) that the engine and `quench check` both compile. The planner runs that builder for the steps an engine would take, on a pool whose backend only counts, and reports the pool's total. That total is the `scratch_bytes` the engine reports. Image rows and the DSpark drafter's ops reach the builders through callbacks and take no pool scratch. If Inkling-2 can read pictures, its plan also holds the encoder's buffers for the largest one (`media` in the JSON, from the list in [`src/inkling2_vision_file.c`](../src/inkling2_vision_file.c) that the encoder allocates from) and a buffer for the picture rows of a chunk. LFM3, Muse Glimmer, Dory2.0, Qwen4-Exp and the shared decoder use the same pool and are planned the same way. What a request adds to a graph (sampling and its shortlist pass, rollback snapshots, hidden-state taps, allowed-ID ranges) changes the ops and none of the scratch requests.
- **NemoChonk** reserves scratch for the larger of a full prompt chunk and the enabled verification block ending at capacity, even for a short request. Its [planner](../src/plan_mistral5.c) and engine both call `nk_take_scratch`.
- **Muse Glimmer** reads packed weights, scales and offsets (or MLX codes, scales and biases) in place and copies unaligned BF16 norms. Its planner counts KV and sliding rings and calls `mg15_graph_prime` on a counting pool for scratch. With the matching DFlash-2 assistant, 2,048-row chunks, BF16 KV and 131,072 positions, the [selector update](muse-glimmer-performance.md#draft-vocabulary-and-verification-width) in [#291](https://github.com/DeeStiz/quench/commit/bca6563328f872d13e83982843ee8436e82ee0c1) brings the plan to 18,499,125,248 B, including 250,724,352 B of scratch. The assistant map adds 212,992 B after page rounding compared with the [earlier plan](muse-glimmer-performance.md#verification-indices-and-residual-normalization). The plan holds the KV for every position, though Metal has less of it allocated [while a conversation is short](muse-glimmer.md#memory-for-long-conversations). Host parking and [restart storage](muse-glimmer.md#restart-checkpoints) have separate limits. Glimmer is outside the calibration table below.
- **Gemma 4** allocates a fixed list once at open. [`src/gemma4_scratch.h`](../src/gemma4_scratch.h) holds the sizes; the adapter creates one buffer per entry and the planner adds them up. The [decode kernels](google-models.md#decode-kernels) of the 12B and 31B need room for 64 attention records per head and row. With copied drafts that takes the record buffer from 8.4 to 16.8 MB on the 12B. [E2B and E4B](google-models.md#e2b-and-e4b) count a cache only for the layers that compute keys and values, and their table of per-layer inputs is listed as mapped from disk, outside Metal's memory. If the model can read pictures, the plan also holds the encoder's buffers for the largest one (`media` in the JSON, 0.13 to 0.23 GiB). They come from [`src/gemma_media_memory.h`](../src/gemma_media_memory.h), which the encoder allocates from, and are freed before the reply starts. With `--dflash` the plan adds the [draft model](google-models.md#draft-model) in 8 bits and its buffers, 0.08 GiB for E2B and E4B and 0.42 to 0.46 GiB for the others. A draft has no cache of its own.
- **Qwen4** runs its own graph builder directly on a counting allocator (`builder_scratch` in [`src/plan_qwen4.c`](../src/plan_qwen4.c)), enumerating tail widths up to the chunk and adding a conservative bound for power-of-two score buffers past 4,096 positions (`+112 MiB` max for BF16 KV or `+48 MiB` for NVFP4 KV at 2,048-row chunks). The earlier piecewise fit (`fitted_scratch`) stays only as a fallback when `QUENCH_PLAN_SKIP_ADAPTER_CHECK` is set for synthetic checkpoints.

For the pool families `scratch` is the pool's bytes, the unit of the engines' 6 GiB limit. Metal rounds every buffer up to the 16 KiB page, and that excess is counted under state.

### Which steps the scratch covers

Both kinds of plan start with the graphs the engine builds when it opens: the whole chunk's, for Inkling-2 the verify graphs it prewarms, and for Qwen3.5 a decode step and, with copied drafts, a whole verify block. Every step after them runs in their buffers, so a pool family's scratch is the working set of those graphs however many requests of whatever length the engine runs: the planner still builds the steps below, and they add nothing.

- **Without `--prompt`**: whole chunks of the planned rows (the chunk, or the capacity when smaller), and a decode step at every position up to the capacity. A step's position changes its requests only through the attention's split (`nh_graph_parts`, `ink_graph_parts`; never for Qwen3.5), so the planner builds one graph per split. Inkling-2 adds the verify graphs it prewarms at open and, with drafts, every verify width at every split: up to eight rows, the pending ID and seven copied or DSpark drafts.
- **`--prompt N [--tokens T]`** plans one request on a newly opened engine: N prompt IDs in chunks, the last one partial, then T output IDs (1 when omitted). The capacity must hold N + T − 1 positions.

`--prompt` gives the `scratch_bytes` of a `quench-generate` run with 64 output IDs (`quench-generate` shortens its chunk to the prompt, so the 8-ID plans pass `--chunk 8`). The planned bytes come from the builders; the earlier columns were measured on December 16, 2026, before the pool took larger buffers and the engines built the whole chunk's graph at open, and the planner gave the same bytes then. Both Qwen3.5 rows were measured on an engine on December 22, 2026, and the other new bytes have not been yet:

| Model | 8-ID prompt | 2,500-ID prompt (2,048 and 452 rows) | Earlier 8-ID | Earlier 2,500-ID |
| --- | --- | --- | --- | --- |
| Nemotron 3.5 Lightning 30B-A3B | 1,495,680 | 495,117,056 | 1,676,672 | 666,924,224 |
| Qwen3.5 4B | 2,264,064 | 306,456,576 | 1,313,920 | 374,229,632 |
| Dust 9B | 2,565,120 | 381,960,192 | 1,645,696 | 466,426,496 |
| Inkling-2 Mini, `--mtp 0` (`--plain`) | 2,266,560 | 578,851,904 | 2,455,040 | 709,890,048 |
| Inkling-2 Mini, DSpark and copied drafts | 2,266,560 | 578,851,904 | 7,749,248 | 723,647,488 measured, 727,840,768 planned |

On Qwen3.5 the 8-ID cells include 1,056,768 B for a decode step's attention records, which no buffer of so short a chunk can hold. Each 2,500-ID cell is now the 2,048-row chunk's graph alone: the 452-row remainder (171,559,616 B of sizes of its own before), the decode steps, Inkling-2's verify widths and their split attention's part buffers all run in its buffers. The plan without `--prompt` at a 2,048-row chunk gives the same bytes. That is also why the DSpark cells no longer depend on which widths the drafts chose.

What the plan leaves out:

- **Requests the engine has not seen.** The plan is for an engine that runs the planned steps. The long-lived test below holds the pool at the whole chunk's bytes over 50 prompts of 100 to 6,000 IDs and over every chunk length from 9 to 2,048 rows. A graph with a request larger than every free buffer of the chunk's would still create its own.
- **The order the graphs are built in.** The bound rests on the whole chunk's graph coming first. Shorter chunks (a `quench-tune` profile, forced split boundaries) then run in its buffers. Built the other way round, the larger graph cannot use the smaller one's buffers: one decode row and then a 2,048-row chunk hold 495,245,312 B on Lightning 30B, against 495,117,056 B for the chunk first. Before the pool took larger buffers, 50 random prompts held 14.0 GB on Lightning 30B, past the 6 GiB limit where the next graph fails to build, and every length from 9 to 2,048 rows held 120 GB.

Two tests hold this without a GPU. `make graph-scratch-test` runs the three builders on a counting pool: Nemotron-H's requests against sizes worked out by hand (186,368 B for one row, 495,117,056 B for a 2,048-row chunk), every family's requests over the runs in the table, one step's buffers in creation order with and without sampling, snapshots, taps and ID ranges, every position against the one-graph-per-split rule, and a long-lived engine for each family (Lightning 30B, Qwen3.5 4B, Dust 9B, Sabi LoopRes and Inkling-2 Mini verifying up to eight rows) whose pool stays at the whole chunk's bytes over the prompts above. `make scratch-pool-test` covers the pool itself, including the larger-buffer rule against a model that keeps every buffer's state.

## Longest context

A model runs up to the maximum its configuration names (`max_position_embeddings`, or `model_max_length` for Inkling-2) if the memory is there. The engine itself stops at 1,048,576 positions. A configuration that names no maximum gets 131,200.

| Maximum | Models |
| ---: | --- |
| 1,048,576 | Qwen4, Inkling-2, Muse Glimmer, NemoChonk, Nemotron Cascade 3 |
| 262,144 | Nemotron Lightning, Qwen3.5, Qwen3.8, Gemma 4 12B and larger, LFM3 1.7B, Dory2.0 |
| 202,752 | GLM-4.7-Flash |
| 131,072 | Gemma 4 E2B and E4B, Llama 3, GPT-OSS |

`quench check MODEL` shows a model's own maximum and how much of it fits. Four things to know before using a very long one:

- **Finding facts.** Some models lose track long before their maximum. Cascade 3 [missed a code](experiments.md#cascade-3s-missed-code) at 278,457 IDs and Gemma 4 26B-A4B [missed a fact](experiments.md#december-23-2026-contexts-past-131200-positions) at 140,000.
- **Other apps.** A plan compares the model with the GPU working set, which is most of the memory. On December 28, 2026 a 30 GiB Qwen4 plan at 1,048,576 positions fit a 48 GiB Mac on paper and still ran it out of memory, because open apps held about 14 GiB. So `quench check` warns when a model does not fit beside what is open now, and `--capacity max` stops at what does, though never below the default. Both leave an eighth of the memory for the system.
- **Reading time.** Qwen4 looks at a fixed number of earlier blocks for each token. Models with dense attention slow down as the prompt grows.
- **What has been read.** **No model has read a whole prompt of 1,048,576 IDs yet.** The longest was 278,528, on Qwen4. The [experiments](experiments.md#december-28-2026-contexts-of-1048576-positions) list the lengths each model has read. The rest is covered by [kernel](../tests/stage_test.py) and [graph](../tests/qwen4_graph_test.c) tests at the last position.

[`tests/long_context_test.py`](../tests/long_context_test.py) hides facts in a long prompt and compares the scores with mlx-lm.

## Bounded index scoring

Each Qwen4 sparse attention layer scores every query row against complete four-token blocks. The [original fused scoring kernel](archive/fused-index-scoring.md) reduces four head scores to one FP32 value per block. At 65,536 positions a 2,048-row chunk writes 128 MiB of these scores. At 131,072 it writes 256 MiB. The selector needs only one row at a time.

The fast graph now scores a band of adjacent rows, selects 512 blocks per row and reuses the score buffer for the next band. It writes the picks into their original positions for one attention dispatch over the entire chunk. The absolute query positions, causal mask, tie rule, output order and selector thread count still refer to the same chunk. This keeps the four-token indexing and the remaining attention work unchanged.

- The [graph builder](../src/decode_build.c) rounds each band down to a multiple of eight rows for the 32-query tile. Only the final band can include padding. The score stride in blocks is still rounded up to 32 for the whole chunk.
- A full 2,048-row BF16 chunk can reuse a 64 MiB pool already in the graph. For other chunks and NVFP4 the score cap is 32 MiB. A graph that fits in one band still uses the original [scoring kernel](../src/sparse.metal).
- The [memory estimate](../src/plan_qwen4.c) limits the extra score pools to the same sizes. Its sum is an upper bound on growth from these pools. A pool can serve different layers at different times, so bounding the sum can reduce the estimate more than it reduces actual scratch. The reference graph used for masked attention retains full scores.

The [model-free check](../tests/qwen4_graph_test.c) exercises both cache formats and both schedules on a 48-layer all-attention model, including partial bands and chunks ending at 131,200 and 1,048,576. The [Metal fixture](../tests/stage_test.py) checks the block IDs against full scoring, including ties and spare buffer space.

A separate graph experiment compared fixed caps of 16, 32, 64 and 128 MiB with full scores. It built consecutive 2,048-row chunks from position zero on a synthetic 40-layer affine model with DFlash2 and the released attention pattern. At a filled length of 65,536 with BF16 KV, the 16, 32 and 64 MiB caps each saved 128 MiB of allocated scratch. At 131,072 they each saved 384 MiB. At the 65,536 boundary the 64 MiB cap required only two bands, against four at 32 MiB. For NVFP4 KV, reducing the cap from 64 to 32 MiB saved another 64 MiB at both lengths. These are graph allocations without weights or model execution.

### Long prompts on the M5 Max

All 15 pairs matched on every output ID and draft counter, including the warmup and thermally excluded runs. The table gives medians for the eligible long runs, from control to candidate. A win means the candidate returned the first ID sooner. The 65,536-ID case used BF16 and the 131,072-ID case used NVFP4.

| Input IDs | Kept pairs | First ID wins | First ID (ms) | Decode (IDs/s) | Scratch (MiB) | Peak process (GiB) |
| --- | --- | --- | --- | --- | --- | --- |
| 65536 | 3 | 3 | 15,984.74 → 13,670.99 | 120.3 → 124.3 | 938.0 → 810.0 | 3.06 → 2.94 |
| 131072 | 1 | 1 | 28,810.41 → 28,688.92 | 104.4 → 104.0 | 1,194.0 → 746.0 | 3.11 → 2.68 |

The 65,536-ID BF16 run used 128 MiB less scratch in every pair. Three of the four timed pairs stayed at the same thermal level. The last control moved from fair to nominal, so the table excludes both launches of that pair. First-ID times in the eligible runs ranged from 11.69 to 17.82 s. Background GPU activity varied, so these timings describe this run only.

The 131,072-ID NVFP4 run saved 448 MiB of scratch in both comparisons. The first pair moved from nominal to fair during the candidate run. The single eligible pair cannot establish a speed difference.

At the boundary, 32,768 IDs with BF16 and 16,384 with NVFP4 used the same amount of scratch as the control. Above the boundary the BF16 saving was 64 MiB at 33,793 and 128 MiB at 34,816 and 34,817. NVFP4 saved 64 MiB at 18,431 through 18,433. The 34,817 case used MTP. Each boundary case is one pair to check correctness.

Separately, three [planner probes](../tests/plan_gpu_test.py) prefilled 4,100 IDs at a 2,048-row chunk. With MTP the estimates were 0.48% over the measured Metal allocation at 65,536 BF16 positions and 0.20% over at 131,072 NVFP4 positions. With DFlash2 and BF16 at 131,072 the estimate was 0.45% over. These probes exercise allocation at the indicated capacities. The longer prompts above exercise the actual score bands.

### Reproducing the scoring measurements

On December 18, 2026 we tested the 48 GiB M5 Max on AC power, macOS 27.2.1 build 26B131, Xcode 27.3 build 27C47 and SDK 27.3. Each process ran one greedy `quench-generate` request on `Qwen4-35B-A3B-abliterated-oQ4-mtp` with `--ids-stdin --chunk 2048 --kv-cache bf16 --no-autotune --dflash <Qwen4-35B-A3B-Dflash2> --dflash-max-rows 6 --copy-drafts 8` unless specified below. Capacity was input length plus output length minus one.

The [run log](../benchmarks/qwen4-score-bands-2026-12-18.csv) includes warmups, excluded runs, the generation duration after the first ID, setup, elapsed process time, allocation sizes and host conditions. SHA-256 pins each prompt and the full output as little-endian 32-bit IDs. For the checkpoint fingerprints, pipe each [identity](../tools/adapter_bench.py) object through `jq -cS . | shasum -a 256`, including the final newline.

| File or manifest | SHA-256 |
| --- | --- |
| Target identity | `fc30c5b3a52f4ecf328b58e1209e494427c71d46f9f6443473b2112caf5ed506` |
| Target tokenizer | `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315` |
| Drafter identity | `463b8ddc215bd09f35c838a45935a670733364d4ed43a4277f84ef53e21e3851` |
| [Control](https://github.com/DeeStiz/quench/commit/d42c5ee56a46bf8807a9f992dc4b97017556854b) generator | `bf7824dfabe10fd6f44daaeae05581a09fe633c52dbc13f9e16d59983a849e0c` |
| Candidate generator | `5854905ce49effd73e4721a2945f165c471bd26a3f742c669c59ed7455b5ab98` |
| Control metallib | `31c0a4fe26e6bbc6a786ec4496c45e8b1b0883519cf5c4001c3addc6378ac18c` |
| Candidate metallib | `fd47ff04bfef8107df36f18bc7b673dd51d6987f9fe9b037a95fc9279df4065f` |

Take the first N IDs rendered by `build/chat_cli` with `enable_thinking=false` and one user message constructed as follows.

```python
"Find the matching record.\n" + "".join(
    f"record {i:06d} value {i*73:06d}\n" for i in range(9000)
) + "Give the value of record 000113."
```

Each run used a fresh process. The boundary cases (`x3-edge`, `x3-mtp`, `x3-nv`) requested 40 IDs once per build at each length. The long cases requested 48 IDs, alternating launch order across pairs. Only `x3-cold` included a warmup pair (pair 0). The long BF16 and NVFP4 runs waited at least 18 and 24 seconds respectively before each launch.

- `x3-edge` and `x3-cold` used the BF16 settings above.
- `x3-nv` and `x3-max` changed the cache to `--kv-cache nvfp4`.
- `x3-mtp` used BF16 with `--mtp 2 --experimental-batch-verify --experimental-draft-vocab 32768 --copy-drafts 8` in place of the DFlash2 flags.

Compare every generated ID and draft counter before filtering. Keep a timed pair only if both launches have normal pressure at both ends, zero additional swapouts, peak process bytes at most 28 GiB and the same stable thermal state throughout the pair (0 nominal or 1 fair). Time to first ID starts after setup, includes prefill and ends with the first generated ID. Decode covers the remaining IDs. Peak process memory and Metal allocation measure different things on a unified-memory Mac.

## Calibration (M5 Max, 48 GiB, December 20, 2026)

Measured via `tests/plan_gpu_test.py` and `build/plan_probe` on `main` (`2ec44fa`, December 20) and refreshed for Qwen4 builder-reported scratch and Inkling-2 on December 21. Every tested model is within `−0.04%` to `+1.42%` of measured Metal allocation (Qwen4 rows reflect sampled tail classes `1..1536` below `chunk=2048`; `src/plan_qwen4.c` now enumerates every tail width `1..min(eff_chunk, capacity) - 1`, pending re-measurement on the real checkpoint), and every pooled family's `--prompt`/`--tokens 64` scratch estimate matches the engine's `scratch_bytes` exactly (`+0` B):

| Configuration | Planned GiB | Measured GiB | Error | Scratch (plan / engine) |
| --- | ---: | ---: | ---: | --- |
| Qwen4 abliterated oQ4, 65,536, BF16 | 23.075 | 22.828 | +1.08% | `850,739,200` (`+0`) |
| Qwen4 abliterated oQ4, 131,072, BF16, DFlash2 (live) | 24.484 | 24.237 | +1.02% | `849,297,408` (`+0`) |
| Qwen4 abliterated oQ4, 65,536, NVFP4 | 22.129 | 21.820 | +1.42% | `783,630,336` (`+0`) |
| Inkling-2 Mini, 65,536, NVFP4 | 17.306 | 17.313 | −0.04% | `289,428,544` (`+0`) |
| Inkling-2 Mini, 65,536, BF16 | 19.068 | 19.075 | −0.04% | `289,428,544` (`+0`) |
| Nemotron-H Lightning 30B-A3B, 65,536, NVFP4 | 17.184 | 17.181 | +0.01% | `495,117,056` (`+0`) |
| Nemotron-H Cascade-3 30B-A3B, 65,536, BF16 | 17.495 | 17.493 | +0.01% | `495,117,056` (`+0`) |
| Qwen3.5 4B, 65,536, BF16 | 4.601 | 4.597 | +0.09% | `306,456,576` (`+0`) |
| Qwen3.8 27B, 65,536, BF16 | 18.931 | 18.925 | +0.03% | `562,450,432` (`+0`) |
| Gemma 4 12B, 65,536, BF16 | 8.481 | 8.477 | +0.04% | *(fixed)* |
| Gemma 4 26B A4B, 65,536, BF16 | 15.407 | 15.402 | +0.03% | *(fixed)* |
| NemoChonk KS-33mg, 65,536, BF16 | 34.029 | 34.029 | −0.00% | `480,788,480` (`+0`) |
| Muse Glimmer 1.5 30B, 131,072, BF16, DFlash-2 | 17.229 | 17.229 | −0.00% | *(pool)* |

*(Note: Qwen3-TTS and Nemotron Decision run outside `plan_probe`.)*

### Earlier calibration (M5 Max, 48 GiB, December 16, 2026)

[`tests/plan_probe.c`](../tests/plan_probe.c) opens each engine with the server's options in a fresh process, prefills 4,100 IDs and records Metal's allocation. The first rows are planned against the allocation after the run; "open" rows, whose prompt did not fit, against the allocation after open.

The Inkling-2, Nemotron-H and Qwen3.5 rows were planned with the fitted scratch this page described before the planner ran the builders. Running the builders moved those plans at 65,536 positions by −0.2 MB (Nemotron-H with NVFP4 KV; −1.0 MB with BF16), −0.4 MB (Qwen3.5 4B) and +37.6 MB (Inkling-2 Mini, for every verify width at every split). This table predates the binder double-map fix ([#220](https://github.com/DeeStiz/quench/commit/b06408553c79085136c271e34bdd89cce3818714)), builder-reported scratch ([#224](https://github.com/DeeStiz/quench/commit/5ddb5ef7d6c856bce95450704c33286f2e3b24d0)) and bounded scratch pool ([#230](https://github.com/DeeStiz/quench/commit/78946d563bd8e907234ea14efeff9021f96beb2a)), and does not yet include NemoChonk, Qwen3-TTS or Nemotron Decision; it has not been re-measured since.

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

**Accuracy.** Inkling-2, Nemotron-H, Qwen3.5 and Gemma 4 are within −0.09% to +0.17% on every row. Qwen4 is within ±0.32% where the context stayed under 4,096 positions. With 2,048-row chunks at 64K and 128K capacities Qwen4 plans 1.0–2.4% high: the long-context pool bound, which grows with the chunk, while these prompts stopped at 4,100 IDs. With 512-row chunks the bound is smaller (+0.26%). Every tested Qwen4, Inkling-2, Nemotron-H, Qwen3.5 and Gemma 4 model above plans as "fits" on the 48 GiB M5 Max (NemoChonk KS-33mg plans as "tight" at 34.23 GiB).

**Not established:**

- **Qwen4 scratch at every tail width.** `src/plan_qwen4.c` runs the graph builder directly (measured exact at the table's points), while every tail width on real checkpoints at full 64K and 128K contexts still needs measurement.
- **Pool scratch beyond the calibration table.** The table covers seven of the fifteen chat families, and [Dory2.0](dory2.md#memory) was measured at two settings; LFM3, the shared-decoder families and Qwen4-Exp still need `plan_probe` measurements, as do alternate chunks and quantized KV modes. `make plan-gpu-test` checks the installed checkpoints.
- **Inkling-2's verify widths.** With drafts every verify width runs in the chunk's buffers, so the plan no longer depends on the widths a run takes. Before, it was an upper bound past position 256, by at most the part buffers of the widths a run never took.
- **Qwen4 long-context pools.** They are a bound from the code.
- **Decode with many tokens.** The calibration probe generated 4 tokens (`plan-gpu-test` now generates 64).
- **Looped Qwen3.5.** A loop sidecar's extra visits, files, scratch row buffer and position cap come from the code (`q35_loop_load`, `q35_visits`); no looped model has been measured. A Sabi LoopRes checkpoint's router takes four more buffers for each step in the same builder: 17 saved hidden rows per token, their inverse RMS, the rank-128 projection and the query. `tests/graph_scratch_test.c` holds their sizes and order; no engine's `scratch_bytes` has been compared with that plan.
- **Other Macs.** Only an M5 Max has been measured. The working-set and buffer figures for other Macs are assumptions, and the GPU verdict for other families comes from [Apple's documentation](hardware.md#sources).

Before planning, `quench check` runs the family's own CPU-only configuration check across all eleven planners (validating configs, loops, quantization overrides and tensor shapes/dtypes). A checkpoint the engine would refuse exits 3, however much memory there is. Qwen4's check takes 2 to 48 layers; the plan counts the linear and attention layers for state and KV, and graph scratch does not depend on the count ([Qwen4 dimensions](qwen4-dimensions.md#layer-count-limits)). A plan whose graph scratch passes the engines' 6 GiB limit (`QD_ENGINE_SCRATCH_LIMIT`) does not fit, however much memory there is; a smaller chunk needs less. Drafts go through their loaders' checks too (`src/dflash_check.c`, `src/dspark_check.c`: config, tensor ranges and shapes, DFlash2's codebook sizes), and a draft the loader would refuse exits 2. `QUENCH_PLAN_SKIP_ADAPTER_CHECK=1` turns these checks off for the planner's synthetic tests only.

`make plan-gpu-test` repeats the comparison for the checkpoints present, with 64 generated tokens (GPU window required). It fails when a plan is more than 0.5% low or 3% high. For the pool families it also plans the probe's own request with `--prompt` and `--tokens` and fails unless the planned scratch is the engine's `scratch_bytes` (for Inkling-2 with drafts: no less, and at most 16 MiB more). `make model-plan-test` checks the arithmetic and verdicts without a GPU, on synthetic checkpoints and on simulated 4–64 GiB Macs. It also covers the GPU verdict for each family, JSON escaping and rejected options.

## In the server

`quench-server` links the planner and uses it in four places ([`src/server_plan.c`](../src/server_plan.c), [server guide](server.md#memory-planning)).

| Where | What the plan decides |
| --- | --- |
| Default capacity | The value comes from `qd_plan_default_capacity`, the one copy of the rule. A plan never lowers it. |
| Startup | One log line for the primary. An explicit `--capacity` that does not fit stops the start. A default that does not fit starts with a warning. |
| Model switch | A plan past the working set less what the other lanes hold is refused with HTTP 503 before the active model is closed. |
| `/v1/models` | `quench.memory`, `quench.recommended_context` and `quench.model_max_context` per LLM, from plans made at startup and on a background thread. |

`--allow-overcommit` turns the refusals into warnings. `quench-server ... --plan` prints the plans for a set of server arguments and exits.

The server asks for the plan of what it opens: its capacity, the family's chunk (or `--chunk` for Qwen4), the slot's KV format and DFlash2 folder, and `--no-dspark`. A profile from `quench-tune` can lower the chunk or change the MTP depth afterwards, which the plan does not see; a smaller chunk needs less scratch than planned.

Three things stay as they were:

- **Lane admission.** `src/server_lanes.c` now receives each LLM slot's cached planned total (`qs_lane_bytes`) once planned, falling back to `est_bytes` (`1.25 × safetensors + 0.5 GiB`) only for unplanned models or before the background alternate planner completes. On the live primary that avoids charging Qwen4's 12 GiB of disk-backed PLE tables against `--gpu-budget-gib` (24.72 GiB planned vs 41.5 GiB safetensors estimate).
- **A default that does not fit.** On a 32 GiB Mac the Qwen4 default of 65,536 positions plans to 22.09 GiB against a 21.33 GiB assumed working set, and 10,240 positions is the most that fits (8,192 with DFlash2; 4,096 and 1,024 with BF16 KV). The server keeps 65,536 and warns. Lowering the default to what fits was not adopted: it would change a context length the server has always given, on Macs whose limits are assumed.
- **Models the planner will not plan.** A checkpoint whose adapter check refuses it, or a capacity past the planner's position limit, loads as before. A Gemma checkpoint whose `max_position_embeddings` is under 65,536 is one: the planner stops its default there, while the server opens 65,536.

## Adding a family's planner

1. Write `src/plan_<family>.c` with `weights` and `runtime` from [`src/model_plan_internal.h`](../src/model_plan_internal.h), mirroring the adapter's `stage_buffer` calls for state and KV. For graph scratch, keep the adapter's graph builder in a file without Metal calls and run it on `qd_plan_pool` over the engine's steps, as `plan_nemotron_h.c` does; a fixed list can be shared as `gemma4_scratch.h` is.
2. Add it to `k_planners` and `PLAN_SOURCES` (Makefile), and to [`mk/portable-files`](../mk/portable-files).
3. Measure with `build/plan_probe` at two capacities and two chunks, and add the family's checkpoints to `tests/plan_gpu_test.py`. Add the builder to `tests/graph_scratch_test.c` with the `scratch_bytes` its engine reports.
