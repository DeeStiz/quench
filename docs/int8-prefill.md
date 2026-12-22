# Prompt processing with 8-bit inputs

`--prefill int8` rounds the inputs of a model's large matrix products to 8-bit integers while it reads a prompt. The M5's matrix units multiply small integers about twice as fast as BF16, so the first token of a long prompt comes sooner. The weights keep their stored 4-bit codes. Generated tokens, draft checks and the [assistant](muse-glimmer.md) stay in BF16.

This changes precision. A reply can differ from the BF16 one, so read [quality](#quality) before turning it on.

Muse Glimmer's packed INT4 checkpoint has it today. Meta trained that file for INT4 weights with INT8 activations: `qat_quantization_spec.json` describes the rounding, and the model card names the M5 as its target. [MLX conversions](muse-glimmer.md#mlx-affine-checkpoints) of the model have other weight groups and stay in BF16.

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

1. **Pack.** `int8_pack` splits each row of an input into blocks of 256 values. The block's smallest value takes code -128 and its largest 127, which gives the block a step and a base, and each value is rounded to the nearest code. Consecutive projections of one input share its codes.
2. **Multiply.** A 4-bit weight is `(code + offset) * scale`, with one scale and offset per 256 weights. The matrix units multiply the input codes by the weight codes and give an exact 32-bit sum for each group. The step, base, scale and offset are applied in FP32.
3. **Round once.** The groups are added in FP32 and the result is rounded to BF16, as the BF16 kernels do.

So the input's rounding is the only new error. The checkpoint was trained with one step per token, centred on zero. A step per block is finer, because a single large value only coarsens its own 256 neighbours, and the base spends no codes on values the block does not have.

The gate and up projections of the feedforward block are two products. The second multiplies its result into the gate's, already in place, so it needs no further buffer.

Batches of fewer than 64 rows, and matrices whose sizes are not whole blocks and tiles, use the BF16 kernels.

## Quality

The [first pilot](muse-glimmer-engines.md#int8-prefill-quality) used one step per token.

## Speed

## Checks

- `make int8-prefill-test` checks which Macs take the path and the size of every dispatch, without a GPU.
- `make muse-glimmer-config-test` checks each graph: every target projection from 64 rows up, one pack per input, buffers large enough, nothing in drafting.
- `make int8-prefill-gpu-test` compares the kernels with scalar code on made-up data: each code and step exactly, and the products within the rounding of their FP32 sums. It needs the GPU to itself, so stop a running server first.
- `make int8-prefill-engine-test MUSE_GLIMMER_MODEL=DIR` runs a real checkpoint on an M5 through every fallback in the table above, simulated, and checks what `quench-generate`, the server log and `/v1/models` report.
- `tools/bench_prefill.py` times the first token of long prompts with both precisions, in alternating fresh processes.
- To force a fallback on an M5, set `QUENCH_GPU_FAMILY=9` or `QUENCH_MACOS=26.2` ([hardware](hardware.md#simulating-an-older-gpu)).
