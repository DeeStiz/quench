# Prompt processing with 8-bit inputs

`--prefill int8` rounds the inputs of a model's large matrix products to 8-bit integers while it reads a prompt. The M5's matrix units multiply small integers about twice as fast as BF16, so the first token of a long prompt comes sooner. The weights keep their stored 4-bit codes. Generated tokens, draft checks and the [assistant](muse-glimmer.md) stay in BF16.

This changes precision. A reply can differ from the BF16 one, so read [quality](#quality) before turning it on.

Muse Glimmer's packed INT4 checkpoint has it today. Meta trained that file for INT4 weights with INT8 activations: `qat_quantization_spec.json` describes the rounding, and the model card names the M5 as its target. [MLX conversions](muse-glimmer.md#mlx-affine-checkpoints) with group-64 4-bit or 8-bit weights also accept opt-in `--prefill int8` using block-64 asymmetric packing (`int8_pack_g64`, `int8_affine_q4_g64[_swiglu][_f16]`, `int8_affine_q8_g64[_f16]`); 3-bit, 5-bit, 6-bit and non-g64 matrices fall back to BF16.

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

## How it works

`src/int8_prefill.c` chooses the precision and describes the dispatches. `src/int8_prefill.metal` has the kernels.

1. **Pack.** `int8_pack` splits each row of an input into blocks of 256 values (or `int8_pack_g64` into blocks of 64 values for MLX group-64 checkpoints, with 4× the step-table bytes). The block's smallest value takes code -128 and its largest 127, which gives the block a step and a base, and each value is rounded to the nearest code. Consecutive projections of one input share its codes.
2. **Multiply.** A packed INT4 weight is `(code + offset) * scale`, with one scale and offset per 256 weights; an MLX group-64 4-bit or 8-bit weight is `code * scale + bias` with BF16 or F16 tables (`int8_affine_q4_g64[_swiglu][_f16]`, `int8_affine_q8_g64[_f16]`). The matrix units multiply the input codes by the weight codes and give an exact 32-bit sum for each group. The step, base, scale and offset/bias are applied in FP32.
3. **Round once.** The groups are added in FP32 and the result is rounded to BF16, as the BF16 kernels do.

So the input's rounding is the only new error. The checkpoint was trained with one step per token, centred on zero. A step per block is finer, because a single large value only coarsens its own 256 neighbours, and the base spends no codes on values the block does not have.

The gate and up projections of the feedforward block are two products. The second multiplies its result into the gate's, already in place, so it needs no further buffer.

Batches of fewer than 64 rows, and matrices whose sizes are not whole blocks and tiles, use the BF16 kernels.

## Quality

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

## Speed

Time to the first token on the same Mac, medians of three rounds of fresh processes that alternated the two precisions ([data](../benchmarks/glimmer-int8-prefill-2026-12-22.csv)):

| Prompt | BF16 | 8-bit | Faster by round |
| ---: | ---: | ---: | --- |
| 2,048 tokens | 3.10 s | 2.10 s | 1.40, 1.48 and 1.45 times |
| 8,192 tokens | 12.96 s | 8.74 s | 1.40, 1.51 and 1.42 times |

On the server, one run each with the 8-bit one first, the bug search with 13,355 tokens started after 16.7 s instead of 25.8 s, and took 23.1 s in all instead of 32.0 s. The edit with 1,978 tokens started after 2.3 s instead of 3.7 s. Writing speed does not change.

At 2,048-token chunks the codes add 42 MB of scratch memory (208 to 250 MB).

### Threadgroup-staged block-256 and MLX group-64 benchmarks

Staging per-block weight scales/offsets and row quantization parameters into threadgroup memory (`tg_scale[2][64]`, `tg_offset[2][64]`, `tg_steps[2][64]`) eliminated repeated global scale loads inside the K loop while remaining bit-exact against scalar code. On the 48 GiB M5 Max (`int8_prefill_gpu_test --bench`, `m=2048`):

| Kernel | `6656 × 19968` | `19968 × 6656` |
| --- | ---: | ---: |
| `int8_packed_q4` (g256, TG-staged) | 5.78 ms (94.2 TFLOPS) | 6.37 ms (85.5 TFLOPS) |
| `int8_affine_q4_g64_f16` (g64 4-bit) | 8.41 ms (64.7 TFLOPS) | 8.99 ms (60.5 TFLOPS) |
| `affine_staged_rows_q4_f16` (BF16 NAX) | 9.42 ms (57.8 TFLOPS) | 9.86 ms (55.2 TFLOPS) |
| `int8_affine_q8_g64_f16` (g64 8-bit) | 11.59 ms (47.0 TFLOPS) | 12.29 ms (44.3 TFLOPS) |

End-to-end 2,048-token prefill on `Muse-Glimmer-1.5-30B-INT4` (`--prefill int8`) dropped from `1308.4 ms` to `1237.9 ms` (`1565 → 1654 tok/s`, **1.06×**, bit-exact). On mixed-width `Muse-Glimmer-1.5-30B-Quench4` (4/5/6/8-bit), `--prefill int8` agreed on 32/32 greedy tokens (`1927.1 ms` vs `1897.8 ms` BF16, `0.98×`) because 5/6-bit fallback layers and 8-bit `g64` projections offset the 1.10–1.12× 4-bit matmul win; BF16 remains the default.

## Checks

- `make int8-prefill-test` checks which Macs take the path and the size of every dispatch, without a GPU.
- `make muse-glimmer-config-test` checks each graph: every target projection from 64 rows up, one pack per input, buffers large enough, nothing in drafting.
- `make int8-prefill-gpu-test` compares the kernels with scalar code on made-up data: each code and step exactly, and the products within the rounding of their FP32 sums. It needs the GPU to itself, so stop a running server first.
- `make int8-prefill-engine-test MUSE_GLIMMER_MODEL=DIR` runs a real checkpoint on an M5 through every fallback in the table above, simulated, and checks what `quench-generate`, the server log and `/v1/models` report.
- `tools/bench_prefill.py` times the first token of long prompts with both precisions, in alternating fresh processes.
- To force a fallback on an M5, set `QUENCH_GPU_FAMILY=9` or `QUENCH_MACOS=26.2` ([hardware](hardware.md#simulating-an-older-gpu)).
