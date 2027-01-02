# Prompt processing with 8-bit inputs

`--prefill int8` rounds the inputs of a model's large matrix products to 8-bit integers while it reads a prompt. The M5's matrix units multiply small integers about twice as fast as BF16, so the first token of a long prompt comes sooner. The weights keep their stored 4-bit or 8-bit codes. Generated tokens, draft checks and draft models stay in BF16.

[Qwen4](#qwen4), [Muse Glimmer](#muse-glimmer), [Qwen3.5](#qwen35), [Gemma 4](#gemma-4) and the [shared decoder](#shared-decoder) have it.

This changes precision. A reply can differ from the BF16 one, so read how it scored on [Qwen4](#qwen4s-accuracy) or [Glimmer](#quality) before turning it on.

## Turning it on

Pass `--prefill` to `quench-server`, `quench serve`, `quench-generate` or `quench check`.

| Choice | M1 to M4 | M5 on macOS 26 | M5 or newer on macOS 27 and later |
| --- | --- | --- | --- |
| `bf16` (default) | BF16 | BF16 | BF16 |
| `auto` | BF16 | BF16 | 8-bit |
| `int8` | BF16 | 8-bit | 8-bit |

- The server prints the precision in use in its `serving` and `switched to` lines, and `/v1/models` reports it as `quench.prefill` for the active model. When you asked for more than this Mac or checkpoint can do, a log line gives the reason.
- `quench hardware` shows the default, what `auto` picks on this Mac and why.
- `--prefill NAME=int8` sets one model of a server. A model without the kernels refuses `int8`, and ignores a server-wide one when it is an alternate.
- Saved prompts are kept apart by precision, so a switch reads a [saved prefix](muse-glimmer.md) again instead of mixing the two.

`auto` waits for macOS 27 because no Mac with macOS 26 was available to run the kernels. They compile for Metal 4.0 and macOS 26.2, the oldest system Quench supports, so `int8` uses them there when asked.

## Qwen4

MLX checkpoints with 8-bit dense weights and 4-bit experts in groups of 64 use it everywhere, such as the oQ4 files. In GGUF files the experts stay in BF16 and the rest changes. EXL3 and trellis files keep BF16 throughout, and so does a file whose hyper-connections use another group size. The server then says `bf16`.

On the 48 GiB M5 Max with macOS 27.3, December 30, 2026, a server with the oQ4 model, the r12 DFlash2 draft and bulk copies answered the same greedy requests twice with each precision ([data](../benchmarks/qwen4-int8-prompts-2026-12-30.csv)). The order was BF16, 8-bit, 8-bit, BF16. The last run was warm, so compare runs 1 and 2 first.

| Prompt | BF16, runs 1 and 4 | 8-bit, runs 2 and 3 |
| ---: | ---: | ---: |
| 1,996 tokens | 0.60 and 0.56 s | 0.34 and 0.36 s |
| 14,620 tokens | 2.77 and 3.46 s | 2.21 and 2.27 s |
| 60,429 tokens | 12.43 and 14.02 s | 10.12 and 10.22 s |

Heat matters at this length. On December 31, with [reading ahead](experiments.md#after-the-8-bit-kernels) added and 40 s of rest before each one, four 60,433-token prompts took 7.88 to 8.19 s in 8 bits. BF16 was not timed that way.

Without the server and the draft, a 60,337-token prompt took 12.35 and 12.20 s in BF16 and 9.29 and 9.59 s in 8 bits. Planned scratch memory fell from 1.04 to 0.93 GiB. Writing speed does not change for the same text.

### Qwen4's kernels

In chunks of 64 tokens or more, four parts of each layer change. Shorter chunks, generated tokens and draft checks do not.

| Part | Files | What changes |
| --- | --- | --- |
| Dense projections of attention, DeltaNet and the shared expert | `src/int8_direct.metal` | Inputs become codes from -127 to 127 with one step for each 64 values. The matrix units read the 8-bit weights straight from the mapped file. |
| Routed experts | `src/int8_direct.metal` | The same codes, multiplied by the experts' 4-bit weights. |
| Hyper-connections | `src/hyper_int8.metal` | The four normalized streams are stored as codes only, and rebuilt from the residual where the mix needs them. A third less memory is moved. |
| DeltaNet's scan | `src/delta_blocks.metal` | Sixteen tokens at a time on the matrix units instead of one by one. The state stays in FP32. |

The matrix units multiply signed by signed or unsigned by unsigned bytes. The 8-bit weights are unsigned, so their inputs are stored as `code + 128`, and a small table made for each product takes the surplus out again. Each group's sum is an exact integer. Steps and scales are applied in FP32 and the result is rounded to BF16 once.

DeltaNet updates a 128 by 128 state for each head after every token. Within a block, `delta_blocks_solve` works out how much each token's update adds to what later tokens read, from the keys, queries and gates alone. `delta_blocks_scan` then reads the state once for the whole block and writes it back once.

### Qwen4's accuracy

The engine was fed the same tokens after a prompt read either way, and all vocabulary scores were compared at each position ([data](../benchmarks/qwen4-int8-accuracy-2026-12-30.csv)). Four texts are BF16's own greedy replies to chat prompts of 1,984 to 63,353 tokens. Five are real text and code that follows 3,000 to 30,000 tokens of the same file. Each has 128 positions.

Any change of rounding moves this model's scores. To see how far, one BF16 kernel was changed to add a single FP32 rounding step to one sum. The 8-bit prompts moved the scores about as much:

| All 1,152 positions | Mean negative log likelihood | Mean KL | Top choice changed |
| --- | ---: | ---: | ---: |
| BF16 | 0.8699 | | |
| BF16 with one rounding step added | 0.8696 | 0.0143 | 40 |
| 8-bit | 0.8771 | 0.0158 | 54 |

- The 95% interval of the 8-bit difference is -0.003 to +0.019, which includes zero. On the five real texts the mean went from 1.3651 to 1.3659. BF16's own replies favour BF16, because each of their tokens was its top choice.
- Each of the four parts alone moved the scores as far as all of them together (mean KL 0.016 to 0.020 on five of the texts). The errors do not add up.
- On the published Q3_K GGUF file, 384 positions of three real texts gave the same mean KL, 0.0158. The likelihood was 0.017 worse with an interval of 0.001 to 0.036, so that file needs a longer check.

On the server, both precisions made the requested edit, found and fixed the bug and returned the number hidden in the 60,429-token prompt. The edit and the number came with the same answer. The other replies were worded differently, and the module's reached its limit of 2,500 tokens because it wrote more tests. Four tasks are too few to rule out a small loss. The [25 graded repairs](experiments.md#qwen4-graded-repairs-with-8-bit-prompts) passed 22/25 twice in 8 bits against 20/25 twice in BF16: `retry`, `rounding`, `distribution` and `wallet` passed and `nibbles` and `quotient` failed.

## Muse Glimmer

This section and the ones on its quality and speed are about Glimmer's packed INT4 checkpoint. Meta trained that file for INT4 weights with INT8 activations: `qat_quantization_spec.json` describes the rounding, and the model card names the M5 as its target. [MLX conversions](muse-glimmer.md#mlx-affine-checkpoints) with group-64 4-bit or 8-bit weights also accept opt-in `--prefill int8` using block-64 asymmetric packing (`int8_pack_g64`, `int8_affine_q4_g64[_swiglu][_f16]`, `int8_affine_q8_g64[_f16]`); 3-bit, 5-bit, 6-bit and non-g64 matrices fall back to BF16.

### How it works

`src/int8_prefill.c` chooses the precision and describes the dispatches. `src/int8_prefill.metal` has the kernels.

1. **Pack.** `int8_pack` splits each row of an input into blocks of 256 values (or `int8_pack_g64` into blocks of 64 values for MLX group-64 checkpoints, with 4× the step-table bytes). The block's smallest value takes code -128 and its largest 127, which gives the block a step and a base, and each value is rounded to the nearest code. Consecutive projections of one input share its codes.
2. **Multiply.** A packed INT4 weight is `(code + offset) * scale`, with one scale and offset per 256 weights; an MLX group-64 4-bit or 8-bit weight is `code * scale + bias` with BF16 or F16 tables (`int8_affine_q4_g64[_swiglu][_f16]`, `int8_affine_q8_g64[_f16]`). The matrix units multiply the input codes by the weight codes and give an exact 32-bit sum for each group. The step, base, scale and offset/bias are applied in FP32.
3. **Round once.** The groups are added in FP32 and the result is rounded to BF16, as the BF16 kernels do.

So the input's rounding is the only new error. The checkpoint was trained with one step per token, centred on zero. A step per block is finer, because a single large value only coarsens its own 256 neighbours, and the base spends no codes on values the block does not have.

The gate and up projections of the feedforward block are two products. The second multiplies its result into the gate's, already in place, so it needs no further buffer.

Batches of fewer than 64 rows, and matrices whose sizes are not whole blocks and tiles, use the BF16 kernels.

### Quality

On the 48 GiB M5 Max with macOS 27.3, December 22, 2026. BF16 wrote 320 greedy tokens after each of four prompts of 1,978 to 13,426 tokens: an edit, a bug search, a test for that bug and a summary of a guide. Reading the prompts in 8 bits, the engine was then fed the same tokens, and the scores of all 202,048 vocabulary entries were compared at every position. Only the prompt differs, since both write replies in BF16.

| Reply | Perplexity, BF16 | Perplexity, 8-bit | Mean KL | Top choice changed |
| --- | ---: | ---: | ---: | ---: |
| Edit a file | 1.1307 | 1.1301 | 0.0005 | 1 of 320 |
| Find a bug | 1.1829 | 1.1830 | 0.0013 | 1 of 320 |
| Write a test | 1.2718 | 1.2758 | 0.0014 | 6 of 320 |
| Summarize a guide | 1.1265 | 1.1268 | 0.0012 | 5 of 320 |
| All | 1.1766 | 1.1774 | 0.0011 | 13 of 1,280 |

The mean negative log likelihood rose from 0.1626 to 0.1633, or 0.45%, and the 95% interval of the difference includes zero. The limit set beforehand was 1%.

Both precisions also ran the four requests of [`tools/coding_bench.py`](../tools/coding_bench.py) on a server with the assistant. Each wrote a module that passed ten separate checks, made the requested edit, and found and fixed the bug. The tests they wrote were read, not compiled. This is one greedy run of four tasks, too few to rule out a small loss.

The [first pilot](muse-glimmer-engines.md#int8-prefill-quality) used one step per token, which moved scores more (mean KL 0.0101 on another replay).

### Speed

Time to the first token on the same Mac, medians of three rounds of fresh processes that alternated the two precisions ([data](../benchmarks/glimmer-int8-prefill-2026-12-22.csv)):

| Prompt | BF16 | 8-bit | Faster by round |
| ---: | ---: | ---: | --- |
| 2,048 tokens | 3.10 s | 2.10 s | 1.40, 1.48 and 1.45 times |
| 8,192 tokens | 12.96 s | 8.74 s | 1.40, 1.51 and 1.42 times |

On the server, one run each with the 8-bit one first, the bug search with 13,355 tokens started after 16.7 s instead of 25.8 s, and took 23.1 s in all instead of 32.0 s. The edit with 1,978 tokens started after 2.3 s instead of 3.7 s. Writing speed does not change.

At 2,048-token chunks the codes add 42 MB of scratch memory (208 to 250 MB).

#### Threadgroup-staged block-256 and MLX group-64 benchmarks

Staging per-block weight scales/offsets and row quantization parameters into threadgroup memory (`tg_scale[2][64]`, `tg_offset[2][64]`, `tg_steps[2][64]`) eliminated repeated global scale loads inside the K loop while remaining bit-exact against scalar code. On the 48 GiB M5 Max (`int8_prefill_gpu_test --bench`, `m=2048`):

| Kernel | `6656 × 19968` | `19968 × 6656` |
| --- | ---: | ---: |
| `int8_packed_q4` (g256, TG-staged) | 5.78 ms (94.2 TFLOPS) | 6.37 ms (85.5 TFLOPS) |
| `int8_affine_q4_g64_f16` (g64 4-bit) | 8.41 ms (64.7 TFLOPS) | 8.99 ms (60.5 TFLOPS) |
| `affine_staged_rows_q4_f16` (BF16 NAX) | 9.42 ms (57.8 TFLOPS) | 9.86 ms (55.2 TFLOPS) |
| `int8_affine_q8_g64_f16` (g64 8-bit) | 11.59 ms (47.0 TFLOPS) | 12.29 ms (44.3 TFLOPS) |

End-to-end 2,048-token prefill on `Muse-Glimmer-1.5-30B-INT4` (`--prefill int8`) dropped from `1308.4 ms` to `1237.9 ms` (`1565 → 1654 tok/s`, **1.06×**, bit-exact). On mixed-width `Muse-Glimmer-1.5-30B-Quench4` (4/5/6/8-bit), `--prefill int8` agreed on 32/32 greedy tokens (`1927.1 ms` vs `1897.8 ms` BF16, `0.98×`) because 5/6-bit fallback layers and 8-bit `g64` projections offset the 1.10–1.12× 4-bit matmul win; BF16 remains the default.

## Qwen3.5

MLX checkpoints whose projections are 4-bit or 8-bit affine weights in groups of 64 use the group-64 8-bit kernels for prompt chunks of 64 rows or more. EXL3 checkpoints keep BF16. When a layer's gate and up projections are both 4-bit, they share one packed input and the second product fuses the SwiGLU activation (`int8_affine_q4_g64_swiglu`); otherwise each projection runs separately. Packed codes and steps are sized for the widest projection and reused until the input buffer changes. The disk prefix key records the prompt mode (`-mx-a8` with matrix prefill, `-a8` without), so a saved prefix is never mixed with BF16.

## Gemma 4

MLX checkpoints with 4-bit or 8-bit affine weights in groups of 64 use the group-64 8-bit kernels for prompt chunks of 64 rows or more. The fused GeGLU projection is skipped while 8-bit prompts are active so the gate and up projections can each take the 8-bit path; the separate `gemma_geglu` step follows. The prompt-mode flag is part of the disk prefix key.

## Shared decoder

The shared decoder (Qwen3, Llama 3, GLM-4.7-Flash, GPT-OSS and Mistral Small 4) uses the group-64 8-bit kernels for prompt chunks of 64 rows or more when the checkpoint's matrices are MLX 4-bit or 8-bit affine weights in groups of 64. EXL3 checkpoints keep BF16. Consecutive projections of the same input (for example K and V, or Q, K and V) share one pack. The vocabulary head, generated tokens and draft checks stay in BF16.

## Accuracy of the newer paths

On the 48 GiB M5 Max with macOS 27.3, a 128-token synthetic prompt and 16 greedy tokens gave the same output IDs in BF16 and 8-bit on Qwen3.8 27B, Qwen3 0.6B, Llama 3.2 1B, GLM-4.7-Flash 4-bit, Gemma 4 E2B and Gemma 4 12B. Gemma 4 E4B (MLX 4-bit) matched the first three tokens and then differed at token 4 (`128242` in BF16 against `37815` in 8-bit). That is one synthetic input, not a quality measurement: scores on real text have not been compared for these families. Leaving out `--prefill` keeps BF16; `auto` chooses 8-bit on an M5 or newer with macOS 27, as in the table above.

## Checks

- `make int8-prefill-test` checks which Macs take the path and the size of every dispatch, without a GPU.
- `make muse-glimmer-config-test` checks each graph: every target projection from 64 rows up, one pack per input, buffers large enough, nothing in drafting.
- `make int8-prefill-gpu-test` compares the kernels with scalar code on made-up data: each code and step exactly, and the products within the rounding of their FP32 sums. It needs the GPU to itself, so stop a running server first.
- `make int8-direct-gpu-test` does the same for Qwen4's kernels, with partial tiles, weights at odd addresses and both group sizes. The projections must match scalar code bit for bit. The hyper-connections and the DeltaNet scan must stay within 1% of the exact result. `make metal41-int8-test` runs it on the Metal 4.1 library.
- `make qwen4-graph-test` checks which operations a Qwen4 prompt chunk uses, without a GPU.
- `make int8-prefill-engine-test MUSE_GLIMMER_MODEL=DIR` runs a real checkpoint on an M5 through every fallback in the table above, simulated, and checks what `quench-generate`, the server log and `/v1/models` report.
- `STREAM_CLI_PREFILL=int8` runs the Qwen4 conversation tests with 8-bit prompts. Cancelling, resets, shared pages, parking, snapshots and draft acceptance passed on December 30. `tests/prefix_reuse_test.py` also asks a sum after a reply, at four prompt lengths. One of them failed, at 4,702 tokens: the continued conversation answered " what," and the fresh ones 144. BF16 answers " what?" there too, so that prompt has no clear answer. At the other three lengths the replies matched a prompt read one row at a time.
- `tools/bench_prefill.py` times the first token of long prompts with both precisions, in alternating fresh processes.
- To force a fallback on an M5, set `QUENCH_GPU_FAMILY=9` or `QUENCH_MACOS=26.2` ([hardware](hardware.md#simulating-an-older-gpu)).
