# Hardware support

Quench decides whether it can run on a Mac from the GPU's capabilities. One function, `qd_hardware_support` in [`src/hardware_common.c`](../src/hardware_common.c), gives the verdict that the stage device enforces when it opens (`stage_open` in [`src/stage_device.m`](../src/stage_device.m)) and that [`build/quench check`](memory-planning.md) reports before anything is loaded.

The reference machine is a 48 GiB M5 Max. [M1 Max reports](#m1-max-reports) cover two Macs on macOS 27. If you have another Mac, [you can test it](testing-other-macs.md).

This covers the Metal stage device, which every chat adapter, the decision model and ACE-Music run on. The image, video and voice lanes use MLX C and ONNX Runtime and were not examined here. Fish speech ([`src/fish_gpu.m`](../src/fish_gpu.m)) and the vision tower ([`src/vision_metal.m`](../src/vision_metal.m)) open their own Metal 3 queue and do not consult the verdict.

| Mac | Apple GPU family | Status | Reason |
| --- | --- | --- | --- |
| Intel Macs, A-series GPUs up to family 6 | none, or 1–6 | Not supported | No Apple silicon GPU, or a family from before the Metal 4 programming model, which starts at family 7. |
| M1 | 7 | Unverified | Two M1 Max Macs passed [Qwen4 prompt checks](#m1-max-reports) with fallback kernels after incorrect output on 0.3.0. The 32-core Mac passed Qwen4 and Qwen3.5 checks on a 0.5.1 source build. The 24-core Mac also ran Inkling-2 Mini and Muse Glimmer. Other M1 chips have no report. |
| M2 | 8 | Expected to work, unverified | Documented capabilities only. |
| M3 and M4 | 9 | Expected to work, unverified | Documented capabilities only. |
| M5 | 10 | Supported | Verified on an M5 Max with 48 GiB. Base, Pro and other memory sizes are the same family and have not been run. |
| M6 | 11 | Expected to work, unverified | Newer than the verified family. Family 11 adds FP32 denormal support and compute forward-progress guarantees, which could change a result. |
| Later chips | 12 and up | Expected to work, unverified | Accepted on their capabilities and reported as "future". This build knows nothing about them. |

A Mac in an "expected to work" row also needs macOS 26.2 or newer and enough memory for the model; `build/quench check MODEL` reports both. "Expected to work" is a statement about documented capabilities. It says nothing about speed, and it is not a claim that the output matches the M5's token for token ([what is unverified](#what-is-unverified-on-other-chips)).

## M1 Max reports

[@gzorzi tested a 0.5.1 source build](https://github.com/DeeStiz/quench/issues/51#issuecomment-8312004132) on a 32-core M1 Max with 64 GB and macOS 27.3.1. The native tile check still failed, but `quench qualify --report` passed with `mma` for all 14 operations. Qwen3.5-4B-4bit and Qwen4 `oQ4e-MTP` each matched 128 of 128 reply tokens at all four prompt lengths through 32,768. [Compared with 0.5.0](experiments.md#051-on-an-m1-max), Qwen3.5 read prompts about four times as fast. Its reply speed and Qwen4 throughput barely changed.

[gzorzi tested Quench 0.5.0](https://github.com/DeeStiz/quench/issues/51#issuecomment-8275358508) on an M1 Max with 32 GPU cores, 64 GB and macOS 27.3.1. Qwen4 `oQ4e-MTP` matched 128 of 128 reply tokens at every prompt length up to 32,768 and at every chunk tested. The thermal state stayed nominal and no swap was written. Prompts ran at [669 to 685 tokens/s](experiments.md#050-on-an-m1-max) from 2,048 tokens up. `--prefill int8` [stays in BF16](int8-prefill.md#turning-it-on) there, as on every chip before the M5.

[feitelogram tested Quench 0.4.2](https://github.com/DeeStiz/quench/issues/51#issuecomment-8222655666) on an M1 Max with 24 GPU cores, 64 GiB and macOS 27.2. They reported no swap growth during these runs.

| Model and settings | What passed |
| --- | --- |
| Qwen4 `oQ4e-MTP`, BF16 KV, built-in MTP, capacity 163,840 | Both cold prompts passed (20,567 and 142,898 tokens). On the longer one, Quench read 459.0 tokens/s and generated 73.5 tokens/s. |
| Inkling-2 Mini `UD-Q4_K_M`, `--no-dspark`, capacity 36,864 | All four cold and warm checks at 24K and 30K passed. Both warm requests reused the full prompt and returned the first token in 0.08–0.09 s. |
| Muse Glimmer 1.5 `UD-Q5_K_XL`, no DFlash2, capacity 32,768 | All three questions requiring citations and all three multi-turn tool edits passed. |

On a separate set of 14 Python repairs, Qwen4 matched nine answers exactly in each of two runs. A [1,024-token reasoning target](server-api.md#thinking-options) with native high effort had no length stops. Low effort alone had two. The report gives no result for low effort and the target together.

### Earlier prompt and kernel checks

A [community report on M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8015445618) found wrong output at five prompt rows and nonfinite values at nine on 0.3.0. Its native tile checks fail, so later versions use fallback kernels there. On 0.3.3 an M1 Max gives the right output at every prompt chunk tested, on macOS 27. The reports are from Macs with [32](https://github.com/DeeStiz/quench/issues/51#issuecomment-8033104159) and [24](https://github.com/DeeStiz/quench/issues/51#issuecomment-8034105494) GPU cores. All 14 groups use matrix kernels on both, and every round that finished matched 128 of 128 tokens. Prompts were slow. At the chunk the server uses, the first token took 10.0 seconds on 512 tokens and 23.7 on 2,048 with 32 cores, and 12.9 and 31.0 with 24.

On 0.3.4, whose prompt kernels [multiply 8×8 blocks directly](experiments.md#8x8-blocks-in-the-matrix-kernels), the [32-core Mac](https://github.com/DeeStiz/quench/issues/51#issuecomment-8040868788) takes 1.16 and 5.41 seconds and the [24-core one](https://github.com/DeeStiz/quench/issues/51#issuecomment-8041412159) 1.43 and 7.17. All their rounds finished with 128 of 128 tokens, at chunks of 4, 5, 9, 512 and 2,048. The server can [read short prompts four rows at a time](experiments.md#short-prompts-on-matrix-kernels), but measured no length at which that is faster on either Mac. The 24-core Mac also ran [Muse Glimmer](https://github.com/DeeStiz/quench/issues/51#issuecomment-8042694125) with right answers, at 310 seconds for a 16,120-token prompt.

0.3.5 replaces the attention kernels of both models ([Qwen4](experiments.md#8x8-blocks-for-qwen4s-prompt-attention), [Glimmer](experiments.md#8x8-blocks-for-muse-glimmers-prompt-attention)), and the 32-core Mac now takes [0.98 and 3.03 seconds](https://github.com/DeeStiz/quench/issues/51#issuecomment-8046982225) on Qwen4, again with 128 of 128 tokens. The 24-core one takes [1.20 and 4.18 seconds](https://github.com/DeeStiz/quench/issues/51#issuecomment-8052262874), and 152 on the Glimmer prompt. On 0.3.6 its [Glimmer replies](https://github.com/DeeStiz/quench/issues/51#issuecomment-8093061630) to two short prompts came at 42 and 59 tokens/s.

## The verdict

`qd_hardware_probe_device` ([`src/hardware_apple.m`](../src/hardware_apple.m)) fills a `qd_hardware` from the Metal device once, and `qd_hardware_support` turns it into a status, a chip generation and a one-line summary. The engine refuses a GPU when:

| Check | Refused when | Summary says |
| --- | --- | --- |
| Apple GPU family | none (an Intel or AMD GPU, or no Metal device) | "not an Apple silicon GPU" or "No Metal device" |
| Apple GPU family | below 7 | "the Metal 4 programming model and its tensor operations start at family 7 (M1)" |
| macOS version | below 26.2 | "the Metal 4 shader library needs macOS 26.2 or newer; this Mac runs X.Y" |
| `supportsFamily:MTLGPUFamilyMetal4` | false | "the GPU does not report the Metal 4 feature set" |
| `hasUnifiedMemory` | false | "needs unified memory" |
| `maxThreadsPerThreadgroup` | below 1,024 | "kernels use thread groups of 1024 threads; this GPU allows N" |

Otherwise family 10 is "supported" and every other family from 7 up is "unverified". The family number decides only the refusal below 7, the name, and whether the status says verified. A family this build has never heard of is accepted on the same runtime checks as an M5.

Two more checks happen where the value is first known, when a compute pipeline is built:

- `threadExecutionWidth` must be 32 on any GPU but the verified family, where every kernel has already run. Kernels size thread groups in whole SIMD groups of 32 threads, and a tensor operation is undefined when the number of SIMD groups dispatched differs from the number it was written for ([`MPPTensorOpsMatMul2d.h`](#sources)). A run with `QUENCH_GPU_FAMILY=9` applies the check on an M5.
- The dispatch width must not exceed the pipeline's `maxTotalThreadsPerThreadgroup`, on every GPU.

Both print the kernel and the two numbers. Buffer sizes are checked against `maxBufferLength` when each buffer is made. The standalone probe [`src/router_gate.m`](../src/router_gate.m) checks `MTLGPUFamilyMetal4` itself.

**What you see.** On a refused GPU `stage_open` prints `quench: <summary>` and fails, so the generator and server stop before loading a model, and `quench check` exits 1 with the same sentence. On an unverified GPU the engine prints the summary once to standard error. All devices must also pass [kernel qualification](#check-metal-kernels) before inference. `build/quench hardware` adds the verdict as a `support` object, and `quench check --json` reports `gpu` (`supported`, `unverified`, `unsupported` or `unchecked`), `gpu_generation`, `gpu_summary` and `gpu_cores`.

**Chip generation.** On a measured device it comes from the device name ("Apple M4 Pro" gives M4), since family 9 covers both M3 and M4. Otherwise it comes from the family, and a family above 11 is "future".

### Simulating an older GPU

`QUENCH_GPU_FAMILY=N` makes the probe report family N on a measured Apple GPU, for testing the verdict and the untuned defaults on one Mac:

```sh
QUENCH_GPU_FAMILY=9 build/quench hardware     # "unverified", simulated
QUENCH_GPU_FAMILY=6 build/quench check MODEL  # refused, exit 1
```

`QUENCH_MACOS=N` or `N.M` reports an older macOS in the same way, for the defaults that depend on it:

```sh
QUENCH_MACOS=26.2 build/quench hardware       # 8-bit prompts are off by default
```

`QUENCH_GPU_CORES=N` lowers the GPU core count read from IOKit, for the split-K and calibration paths that scale with it:

```sh
QUENCH_GPU_FAMILY=9 QUENCH_GPU_CORES=10 build/quench check MODEL  # plans a 10-core pre-M5 Mac, chunk 512
```

Each only lowers its value. One at or above the device's own, or anything that is not a number, is ignored, so none can carry a GPU past a refusal. They change which defaults apply and nothing about the kernels: the simulated run still executes on the real GPU. On December 22, 2026, 16 installed models from every chat family ran this way as family 9. Fifteen copied the text they were asked to copy, and NemoChonk went wrong at the same two tokens as on family 10. `quench check --gpu-family N`, usually with `--memory-gib G`, plans for another Mac without this variable and accepts any family. That Mac's macOS version and Metal limits are unknown, so only the family is judged.

## What depends on the chip

The engine runs the same shader library on every accepted GPU. Three defaults were measured on family 10 and apply from family 10 up (`tuned` in `qd_gpu_support`):

| Default | Family 10 and up | Families 7–9 |
| --- | --- | --- |
| Qwen4 default context with NVFP4 KV | 131,072 positions where `tune_context` allows | 65,536 positions |
| [Qwen3.5 prefill](server-api.md#qwen35-prefill-route) | Matrix-unit kernels | Row kernels, unless a cached synthetic race on that Mac picks the matrix ones |
| [Qwen4 checks of 7 or 8 drafted tokens](qwen4.md#checking-seven-or-eight-tokens) | Matrix-unit kernels | Row kernels |

[8-bit prompt inputs](int8-prefill.md) are an option for Qwen4, Muse Glimmer, Qwen3.5, Gemma 4 and the shared decoder (Qwen3, Llama 3, GLM-4.7-Flash, GPT-OSS, Mistral Small 4). `--prefill auto` uses them on family 10 and up with macOS 27 or later (`int8_prefill` in `qd_gpu_support`), and an explicit `int8` also on macOS 26. Families 7–9 lack the integer matrix units and always keep BF16.

All can be set explicitly on any chip (`--capacity`, `--chunk`, the other [tuning overrides](tuning.md), `QUENCH_QWEN35_PREFILL` and `QUENCH_QWEN4_VERIFY`). The planner follows the same rule, so `quench check` and the server agree on the default capacity. The suggested context goes past the family default for Qwen4 (262,144 positions), Inkling-2 and Nemotron-H (131,072 each) only from family 10 up, and only as far as it fits.

**GPU core count.** The probe reads it from IOKit (`gpu-core-count` on `AGXAccelerator`; 40 on the reference M5 Max). Several budgets were timed on that 40-core Mac and scale with it:

- Split-K attention partitions in Muse Glimmer, the shared decoder, LFM3, Dory2.0, Qwen3.5 step attention, Nemotron-H and Qwen4-Exp round to the nearest power of two for the Mac's core count, with a floor so small GPUs keep some parallelism and a ceiling so large ones stay bounded. Unknown (0) and 40 cores keep the measured values verbatim.
- On a pre-M5 GPU (family below 10) with 12 cores or fewer, the default prompt chunk is capped at 512 tokens. An explicit `--chunk` keeps its value. Larger chunks on those chips take long enough to risk a macOS GPU watchdog reset.
- Draft-cost timing (Qwen3.5 DFlash2, LFM3 DFlash2, Gemma 4 assistant) runs on the first start of a Mac that is not the 40-core M5 Max and is cached in `~/.quench/tuning/draft-costs-v1-*` under the GPU core count. Muse Glimmer's timed block costs and the Qwen3.5 prefill race also key their cache files by core count. `QUENCH_NO_PIPELINE_CACHE` turns these caches off.

[Kernel calibration](tuning.md) runs on every accepted GPU. It times 16 Qwen4 kernels, none with tensor operations, and picks one only when its output is byte for byte the built-in kernel's on that GPU and it is over 3% faster there. So the choice comes from the Mac itself, not from the chip's name.

## What is unverified on other chips

The [attention trials](performance-trials.md#compressed-attention)
used two Metal language targets on the same M5 Max. Neither a language
target nor a simulated family number provides coverage of another GPU.

- **Coverage.** The M1 Max reports do not establish correctness on all of family 7. They cover one chip, macOS 27 and four model families. The Qwen4 and Qwen3.5 prompt checks compared output token by token. On 0.3.4 each Mac ran three rounds of every chunk and one of chunk 9, and both ran every chunk again on 0.3.5. The 32-core Mac did so on 0.5.0 too. Families 8, 9 and 11 still need native runs. On December 25, 2026 Apple's offline compiler turned the 1,007 kernels without tensor operations into machine code for M1, M2, M3 and M4 (`make older-gpu-test`). It cannot translate those with them (189 that day) for any GPU, the M5 included. Kernels added since then are not in these counts.
- **Tensor operations.** 26 of the 47 stage shaders (`STAGE_AIR`), plus standalone `router.metal`, reach Metal Performance Primitives `matmul2d`. Apple's tables list tensors and machine-learning encoding from family 7, and the operation is resolved by the OS for the GPU at pipeline build time. Chips before the M5 run it without matrix units, more slowly ([which kernels, and the cost](#kernels-with-tensor-operations)).
- **Thread groups.** Some Qwen4, NemoChonk, Nemotron-H and Gemma 4 kernels are dispatched with 512 or 1,024 threads in a group, and an M1 or M2 allows fewer when a kernel needs many registers. On December 22, 2026 the offline compiler's register counts put all 29 of them within the limit there. If one did not fit, the engine would stop with the kernel's name and both numbers.
- **Token parity.** The layout of a cooperative tensor and the accumulation order inside `matmul2d` are the implementation's. Outputs on another family can differ in the last bits, and a greedy token can flip. A match within the M1 Max benchmark does not establish parity with the M5 Max. The layout-independent `stages-linear.metallib` fallback and the 8-bit prompt paths for Qwen3.5, Gemma 4 and the shared decoder have run only on the M5 Max.
- **Speed and thermals.** Chunk sizes, row limits, fusion choices and thread-group shapes were chosen on the M5 Max. Split-K partition counts, the 512-token chunk cap for low-core pre-M5 chips and per-Mac draft-cost timing scale from its 40 cores by formula. The 32-core M1 Max comparison did not isolate their effects or exercise the low-core cap.
- **Long GPU work.** macOS stops GPU work that keeps the display waiting. An MLX user met this on an M2 Pro while training a model, with the display on ([report](https://github.com/ml-explore/mlx/issues/3267)). Quench reads a prompt in steps of up to 2,048 tokens, which take longest on a small GPU. On December 22, 2026 the M5 Max ran a step of 14.6 seconds to its end with the display on (macOS 27.3), but an M1 may need longer than that, and no other Mac or macOS version was tried. `--chunk 256` shortens each step.
- **Memory fit.** The planner's arithmetic does not depend on the chip, but its calibration was done on one machine ([memory planning](memory-planning.md#calibration-m5-max-48-gib-december-20-2026)). On a 16 GiB Mac most registered models do not fit; `quench check` says which do.

### Kernels with tensor operations

An M5 or M6 GPU runs `matmul2d` on matrix units. An M1 to M4 has none, so its shader cores do the work. `python tools/older_gpu_kernels.py --list` names the kernels that use it. The engine does not run all of them. Where its [checks](#check-metal-kernels) reject `matmul2d`, as on both M1 Max reports, the handwritten layouts come from the scalar or matrix library instead, which do not use it. The last column lists what else a model has:

| Model | Shaders | When they run | Kernels without them |
| --- | --- | --- | --- |
| Qwen3.5, Qwen3.8 | `staged`, `layer_prefill`, `exl3`, `int8_prefill` for [8-bit prompts](int8-prefill.md#qwen35) on an M5 (MLX g64) | Prompts, and 6–8-row DFlash2 verification on Qwen3.8 27B | [Row kernels](server-api.md#qwen35-prefill-route), the default below family 10 |
| ACE-Music | `stages`, `audio_dsp` | Optional fast projections and convolutions | The default ones |
| Nemotron Decision | `decision` | Every question on the GPU | [The CPU engine](decision.md) |
| Qwen4 | `staged`, `stages`, `packed`, `ple`, `dense_attention`, `sparse`, `vocabulary`, `qwen4_tile`, `exl3`, and `int8_direct`, `hyper_int8` and `delta_blocks` for [8-bit prompts](int8-prefill.md#qwen4) on an M5 | Prompts, and on M5 and later checking 7 or 8 tokens at once | Up to 4 rows at a time |
| Qwen4-Exp | `staged`, `q4x_ops`, `sparse`, `dense_attention` | Prompts, and sparse attention in every step past 2,051 positions | Up to 8 rows at a time, none for sparse attention |
| Nemotron-H | `staged`, `kv_attention` | Prompts | Up to 8 rows at a time |
| Inkling-2 | `staged`, `kv_attention`, `inkling2`, `quant_decode` | Prompts, and the vocabulary projection of every token | Up to 8 rows at a time, none for the vocabulary |
| NemoChonk | `staged`, `nemochonk_moe`, `nemochonk_attn` | Prompts, and attention in every step | None |
| Gemma 4 | `staged`, `gemma4`, `int8_prefill` for [8-bit prompts](int8-prefill.md#gemma-4) on an M5 (MLX g64) | Prompts | Up to 15 rows at a time, 8 for the 26B-A4B |
| LFM3 | `staged`, `muse_glimmer`, `dflash` | Prompts, and checking 9 or more tokens at once with a draft | Up to 8 rows at a time |
| Dory2.0 | `staged`, `muse_glimmer`, `dflash` | Prompts | Up to 8 rows at a time |
| Shared decoder (Qwen3, Llama 3, GLM-4.7-Flash, GPT-OSS, Mistral Small 4) | `staged`, `decoder_attention`, `latent_attention`, `muse_glimmer`, `exl3`, `int8_prefill` for [8-bit prompts](int8-prefill.md#shared-decoder) on an M5 (MLX g64) | Prompts | Up to 8 rows at a time |
| Muse Glimmer | `muse_glimmer`, `int8_prefill` for [8-bit prompts](int8-prefill.md) on an M5 (INT4 and MLX g64), and `staged` and `ple` for [MLX files](muse-glimmer.md#mlx-affine-checkpoints) | Prompts, and checking 6 or more tokens at once with a draft | Up to 15 rows at a time, 5 with a draft or an MLX file |
| Draft models | `dflash`, `dspark`, `muse_glimmer`, `ple`, `quant_decode`, `vocabulary` | Every drafted block | None. Decode without a draft |

A row is one token. The kernels for a few rows are the ones that write replies, and `--chunk` with that number makes them read a whole prompt. That is slow: on the M5 Max a 2,048-token prompt took 6 to 24 times as long as with tensor operations, except Qwen3.5 with its row kernels (4 to 5 times).

**Estimated cost.** On the M5 Max, tensor kernels took 63% to 99% of the GPU time of a 2,048-token prompt on seven models, and 22% on NemoChonk. The estimates below scale that share by how much slower [llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/4167) reads prompts on each chip, and the rest by how much slower it writes replies. They assume that `matmul2d` without matrix units is as fast as llama.cpp's own kernels, which nobody has checked. On 0.3.3 it was far off: an M1 Max with 32 cores took over 60 times as long as this M5 Max, because it used [slower kernels](experiments.md#8x8-blocks-in-the-matrix-kernels) of ours. Those are replaced in 0.3.4, where it takes [1.16 s](https://github.com/DeeStiz/quench/issues/51#issuecomment-8040868788) on 512 tokens and 5.41 s on 2,048, and [0.98 and 3.03 s](https://github.com/DeeStiz/quench/issues/51#issuecomment-8046982225) on 0.3.5. This M5 Max takes 0.13 and 0.37 s on another export of the same model, about 8 times less.

| Chip (GPU cores) | Prompt time, M5 Max = 1 | Reply time, M5 Max = 1 |
| --- | ---: | ---: |
| M1 (8) | 13 to 27 | 8.5 |
| M2 (10) | 8 to 18 | 5.5 |
| M3 (10) | 8 to 17 | 5.6 |
| M4 (10) | 7 to 14 | 5.0 |
| M4 Pro (20) | 3.5 to 7 | 2.4 |
| M1 Max (32) | 3 to 6 | 2.0 |
| M2 Max (38) | 2.5 to 5 | 1.8 |
| M3 Max (40) | 2.3 to 4 | 1.8 |
| M4 Max (40) | 1.9 to 3.6 | 1.4 |

By the same estimate, Qwen3.5's matrix-unit kernels would also beat its row kernels on these chips. The [test for other Macs](testing-other-macs.md) measures both, and the default stays until someone has.

## Discovery: what the engine uses

Each requirement is one of: **(a)** needs Metal 4 and macOS 26 on any Apple silicon, **(b)** needs a specific GPU family, **(c)** a performance or tuning assumption, **(d)** no requirement, where the old check was only conservative. The family column is the first one Apple's feature tables list for the feature.

### Device layer

| Used by the engine | Where | First family | Class |
| --- | --- | --- | --- |
| `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4CommitOptions` and feedback ("Decoupled command queues and command buffers") | `src/stage_device.m` | 7, Metal 4 | (a) |
| `MTL4CommandAllocator`, two of them ("Command allocators") | `src/stage_device.m` | 7, Metal 4 | (a) |
| `MTL4ArgumentTable` with 16 buffer bindings ("Argument tables"; the limit is 31) | `src/stage_device.m` | 7, Metal 4 | (a) |
| `MTL4Compiler` and `MTL4ComputePipelineDescriptor` ("Dedicated compilation contexts") | `src/stage_device.m` | 7, Metal 4 | (a) |
| `MTL4ComputeCommandEncoder` barriers ("Command barriers") | `src/stage_device.m` | 7, Metal 4 | (a) |
| `MTL4CounterHeap` timestamps ("Performance counter heaps"; 32 per process) | `src/stage_device.m` | 7, Metal 4 | (a) |
| `MTLResidencySet` ("Residency sets"; 32 per queue), one | `src/stage_device.m` | 6, macOS 15 | (d) |
| `gpuAddress` buffer binding | `src/stage_device.m` | macOS 13 | (d) |
| Shared-storage buffers and no-copy mapped files, each within `maxBufferLength` | `stage_buffer`, `stage_map_file` | all | (d), checked per buffer |
| Unified memory | every adapter | Apple silicon | (b), checked |
| Metal 3 queue and encoder | `src/fish_gpu.m`, `src/vision_metal.m` | all | (d) |

### Shaders

Forty-seven files in `src/*.metal` (`STAGE_AIR` in `Makefile` and `mk/*.mk`) compile into `build/stages.metallib` with `-std=metal4.0 -mmacosx-version-min=26.2`; three more (`router.metal`, `fish.metal`, `qwen3_tts.metal`) build standalone libraries (50 `.metal` files total).

| Used by the shaders | Where | First family or version | Class |
| --- | --- | --- | --- |
| Tensors and `matmul2d` with cooperative tensors, in `execution_simdgroup` and `execution_simdgroups<N>` scope | 26 `STAGE_AIR` shaders, some through `src/kv_tiles.h`, `src/sparse_indexed_attn.h` and `src/mpp_accumulator.h`, plus standalone `router.metal` | 7, MSL 4.0, macOS 26 | (a) |
| `bfloat` scalars and vectors | most shaders | 6, MSL 3.1 | (d) |
| SIMD-scoped permute: `simd_shuffle`, `simd_shuffle_xor`, `simd_shuffle_down` | most shaders | 6 | (d) |
| SIMD-scoped reduction: `simd_sum`, `simd_max`, `simd_min`, `simd_any`, prefix sums | most shaders | 7 | (b) family 7 |
| SIMD-scoped matrix multiply: `simdgroup_float8x8` | `src/delta.metal`, `src/audio_dsp.metal`, `src/dense_attention.metal`, `src/muse_glimmer.metal`, `src/staged.metal`, and the matrix library through `src/mpp_accumulator.h`, `src/matrix_blocks.h`, `src/attention_blocks.h` and `src/head_blocks.h` | 7 | (b) family 7 |
| 64-bit integers (`ulong`) | most shaders | 3 | (d) |
| `atomic_uint` with relaxed ordering | counters and selectors | all | (d) |
| Thread groups up to 1,024 threads, with thread-group arrays up to 16 KiB (limits 1,024 and 32 KiB) | dispatch widths 32 to 1,024 | the limits are the same for families 7 to 11 | (d), width checked |
| SIMD groups of 32 threads | every dispatch width is a multiple of 32 | not documented as a guarantee | (c), checked per pipeline |

Not used, although first available on newer families: SIMD shift and fill (family 8), 64-bit atomics (family 9), floating-point atomics, ray tracing, mesh shaders and MetalFX.

So nothing the engine uses is first available above family 7. The earlier threshold of family 10 was class (d): it named the one family that had been run. What does separate the M5 is class (c):

| M5 assumption | Where | Effect elsewhere |
| --- | --- | --- |
| Hardware tensor path for `matmul2d` | [the 26 `STAGE_AIR` tensor shaders](#kernels-with-tensor-operations) (plus `router.metal`) | Slower prompts. Only Qwen3.5 has a second set of kernels for them. |
| Kernel sweep candidates and the 3% threshold | `src/tuning.c` | None on correctness. The candidates were written for the M5, so there may be less to win. |
| 131,072-position default: 48 GiB of memory, a 36 GiB working set, 12 GiB and 3 GiB of headroom | `tune_context` in `src/tuning.h` | Smaller Macs, and families below 10, keep the family default (65,536, or 32,768 for shared-decoder families and Qwen4-Exp). |
| Parking cap of a sixth of memory | `tune_park` in `src/tuning.h` | Scales with memory. |
| Working set two-thirds or three-quarters of memory, largest buffer half of memory | `qd_hardware_assume`, for `--memory-gib` only | Assumptions for a Mac that is not measured. A measured Mac uses Metal's own figures. |
| 1 GiB mapped spans for weights | `src/checkpoint_bind.c`, `src/dflash.c`, `src/dspark.c`, `src/qwen35.c`, `src/ace_dit.c` | None. Every documented `maxBufferLength` is larger, and each span is checked. |
| 6 GiB graph scratch limit | `QD_ENGINE_SCRATCH_LIMIT` in `src/engine.h` | A constant, not scaled to memory. `quench check` reports when a plan passes it. |
| 32 GiB default GPU budget for co-resident lanes | `--gpu-budget-gib` in the server | A constant. Set it on a smaller Mac. |
| Block costs, row limits and fusion gates quoted as "M5 Max" in comments | adapters and drafters | Performance only. |

### The macOS floor

Metal 4 needs macOS 26. The floor is 26.2 because the library is built with that deployment target, and the target selects which tensor-operation entry points the shaders link. The link step names 26.2 too: without it the finished library is marked as needing the macOS of the Mac that built it, and an older one may refuse it. `make shader-version-test` checks the mark. On December 16, 2026 all 26 shaders present then compiled at 26.0 and 26.1 as well, but the resulting library is a different binary that has never been run, so the target stays where it was measured. All recorded runs were on macOS 27.2.1 and 27.3, so macOS 26 itself is untested. The [Metal 4.1 build](../README.md#build-and-run) targets macOS 27.

## Not built

- **A separate library per capability.** On December 16, 2026 ten of the 26 shaders compiled without tensors at MSL 3.2 and macOS 15. Splitting them out would change the library the M5 loads, and with it every saved tuning profile, for no supported configuration.
- **A lower deployment target**, for the reason [above](#the-macos-floor).

## Tests

`make hardware-test` checks the verdict on CPU, on Linux too: each family from 1 to 64, each refusal and its reason, the generation names, the tuned flag, `QUENCH_GPU_FAMILY`, `QUENCH_GPU_CORES`, the core-count scaling tiers and the low-core chunk cap. `make model-plan-test` checks what `quench check` reports and exits with for families 6 to 31, the default capacity for families 9, 10 and 11, and the override on this machine.

## Sources

- Apple, *Metal feature set tables*, October 23, 2026 edition: the chip for each GPU family, the first family for each feature, and the limits. It states that the Metal 4 programming model is available as of Apple7, and that all Metal 3 and Metal 4 devices support at least the limits in the Apple7 column.
- The macOS 27.3 SDK headers: `MTLDevice.h` (`MTLGPUFamilyApple1` to `MTLGPUFamilyApple11`, `MTLGPUFamilyMetal4`), the `MTL4*` headers (available from macOS 26.0), `MTLResidencySet.h` (macOS 15.0) and `MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h` (execution scopes and cooperative tensors).
- The Metal compiler's feature macros, by preprocessing with each `-std=`: `bfloat` needs MSL 3.1 and tensors need MSL 4.0, whatever the deployment target.
- Mesa's Asahi driver for Apple GPUs, [`agx_performance.c`](https://github.com/chaotic-cx/mesa-mirror/blob/main/src/asahi/compiler/agx_performance.c): the most threads per group for each register count.
- This Mac, December 16, 2026: Apple M5 Max, `applegpu_g17s`, family 10, Metal 4, macOS 27.2.1, 1,024 threads per thread group, 32,768 bytes of thread-group memory, a 30,150,672,384-byte largest buffer and a 40,200,896,512-byte working set on 51,539,607,552 bytes of memory.

## Check Metal kernels

Stop the server and other GPU work first. Run `quench qualify --report > tiles.json` without a model. This returns success if a combination passes. For plain text use `quench check --kernels`, which fails if any backend fails. Both print `Metal tile CPU check failed` for each backend that fails. On an M1 Max that is the native one, and the matrix kernels are chosen instead. The JSON contains Quench version, chip generation, GPU family, macOS major and minor, thermal state (0 is nominal), measurement status, per-operation CPU checks, GPU microseconds and choices. It contains no model data, serial numbers or paths. Nothing is uploaded. Inspect the file before attaching it to a [hardware report](testing-other-macs.md).

The shared stage checks nine register products, Q4 and Q8 projections from one row through boundaries up to 2,048 and causal BF16 attention. The short groups cover 5–8 rows, tiny groups 1–4, staged groups 32 padded rows and wide groups larger padded inputs. Attention timings cover 5 and 127 keys. Schema 2 adds independent dense and split attention checks and two Q4 fused expert projections. A working portable layout can switch to MMA only after all fourteen MMA groups pass and the layout saves over 10%. Passing native groups keep priority. Other users of the handwritten 16×32 layout share its product check. In the matrix library the staged and Muse Glimmer projections multiply 8×8 blocks instead (`src/matrix_blocks.h`), and so does the prompt attention of Qwen4 (`src/attention_blocks.h`) and Muse Glimmer (`src/head_blocks.h`). LFM3 and the shared decoder use Muse Glimmer's kernels. The Q4, Q8 and fused expert checks run those blocks. Muse Glimmer's projections and the other staged kernels that use them have no check here. [GPU tests](../tests/README.md) cover them, with `matrix_kernels_test.py` and `matrix_attention_test.py` first. Operations whose layout Metal manages itself stay unchanged. Run [model diagnostics](commands.md#diagnose-a-model) separately for output accuracy.

Others found native `matmul2d` no slower than SIMD-group matrices before the M5: on an M4 Max it ran 1.05 to 1.21 times as fast ([Rigel](https://arxiv.org/abs/2606.12765)), and llama.cpp keeps its own tensor kernels off there because an M2 Ultra was about 5% slower with them and an M4 Max no different ([source](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-device.m)). M1 and M3 have no published figure.

A passing native operation stays native. Otherwise Quench compares FP32 shuffle accumulation, 8×8 SIMD-group matrix multiplication (`stages-mma.metallib`) and the layout-independent MPP path (`stages-linear.metallib`, built from the `PORTABLE_TILES` shaders with `QD_LINEAR_TILES`). A fallback must pass and beat the working one it replaces by over 5% on the median of three warmed samples, at both lengths for attention. Untimed groups keep a working shuffle fallback. Quench checks the assembled route before caching it and refuses uncovered groups. Pipeline warmup and lazy compilation use the same policy. The route is stored as two bits per group in the tile mask: native, portable, MMA or linear. The cache in `~/.quench/tuning/tiles-*` includes the version, GPU, OS build and all four libraries. Each new process repeats short checks.

The [matrix](hardware-matrix.md) counts a native win when all paths pass, the Mac is nominal, all groups choose native and each native timing is within 5% of the fastest or better. To update it, review voluntary JSON reports, put an array of them in `docs/data/tiles-*.json` and run `python3.15 tools/hardware_matrix.py`. Five distinct reports with at least 80% native wins and no native failures enable a startup shortcut for that chip generation, GPU family, OS major and release. It still runs full native correctness checks on a cache miss. Without a profile, Quench runs both full and cached correctness checks for every native group. It skips redundant native timing rounds because these never affect routing. If all pass, the selection rule already determines the result. Only failures need fallback comparisons. Diagnostics always measure all paths.

Install `stages-portable.metallib`, `stages-mma.metallib` and `stages-linear.metallib` next to `stages.metallib`. The optional Metal 4.1 library shares all three companions. A standalone library must pass on its own.
