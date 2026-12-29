# Glimmer 30B · Quench4

`Muse-Glimmer-1.5-30B-Quench4` is the model directory and server ID.
Tables shorten Quench4 to **Qn4**. The 4 describes the most common
precision. The [recipe](../tools/glimmer_quench4.json) uses four bits
for 260 matrices, five for 51, six for 88 and eight for 19. Use the
[Glimmer guide](muse-glimmer.md) for thinking, tools, sampling and DFlash2.

## Build from the original weights

Use a complete local copy of
[Meta's BF16 release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa).
The [converter](../tools/glimmer_quantize.py) verifies the SHA-256 of
each input file it uses, including the 12 shards. It does no downloading,
executes no checkpoint code and refuses an existing target. Keep about
20 GiB free in addition to the input's 55.5 GiB. Conversion needs MLX and
NumPy on macOS. The measurements used Python 3.15.3, MLX 0.32.5 and
NumPy 2.5.5. Set `PY` to the interpreter in an environment with those
packages and `BF16` to the source directory.

```sh
make build/quench build/tokenizer_cli build/chat_cli build/affine_fit.dylib
make muse-glimmer-precision-test
make muse-glimmer-reference-test muse-glimmer-quantize-test AFFINE_PYTHON="$PY"
export VECLIB_MAXIMUM_THREADS=1
"$PY" tools/glimmer_quantize.py "$BF16" --dry-run
"$PY" tools/glimmer_quantize.py "$BF16"
```

On a routed Mac run the converter under `build-local` for the Apple
CPU libraries. To choose a parent other than `~/models`, pass
`--output-parent DIR`. Conversion streams weights from the SSD. It
runs the BF16 teacher with FP32 operations on the CPU. It keeps each layer's
weights only while it uses them. The check below needs no inference or GPU.
For generation follow the [service coordination steps](../AGENTS.md#quench-working-guide).

```sh
MODEL="$HOME/models/Muse-Glimmer-1.5-30B-Quench4"
(cd "$MODEL" && shasum -a 256 -c SHA256SUMS)
build/quench check "$MODEL"
build/quench serve Muse-Glimmer-1.5-30B-Quench4 --dry-run
```

When [Meta's INT4 assistant](muse-glimmer.md#native-dflash-2) is
installed and fits, the last command prints a server command with
`--dflash`. It does not start a second engine. Use
`--dflash-max-rows 5` for repeatability against plain decoding, or
the normal 16-row maximum for the [speed comparison](experiments.md#glimmer-30b-quench4)
on this Mac.

The output includes `quench_quant.json`, a model card, the upstream
notices, generation settings, tokenizer and one safetensors index.
The 16 weight files put the embedding first, then 13 groups of four layers,
then the final norm and output head. The last shard holds the original
BF16 vision tensors. [Quench runs text only](muse-glimmer.md) for this
family. No vision result or compatibility with another engine is implied.

## Which layers get more bits?

[The planner](../tools/glimmer_precision.py) reproduces all 418 choices
without a GPU or checkpoint. The converter uses the saved result. The
planner solves a multiple-choice knapsack with a limit of 18.95 GiB
for tensor payload including vision, norms and the two half-precision
tables. The unit is 53,248 bytes, one extra bit
on a 6,656 by 64 tile. The embedding and K/V projections get at least
six bits and the output head at least five. Feed-forward gate and up
use the same width so Quench can run the fused prefill kernel.
These are design choices for this profile.

For each option, add the following costs.

- **Estimated sensitivity.** The [probe table](../benchmarks/glimmer-sensitivity-2026-12-27.csv)
  uses the last 384 plain-text calibration IDs. Measure each
  projection's output error on the original inputs with the
  [compact trial](experiments.md#glimmer-30b-quench4). Backpropagate three
  independent logit contrasts through the original network. Each
  contrast samples two token IDs per position from the teacher and
  subtracts their logits, divided by √2. Its gradient in logit space
  has covariance `diag(p) − p pᵀ`. Multiply each projection's error by
  the corresponding gradient elementwise. For the channel estimate,
  square each product. For the token estimate, sum within a position
  before squaring. Sum over the sequence, divide by twice its length
  and average the draws. Use the geometric mean of these estimates.
  For the head use half the probability-weighted variance of its logit
  error directly. Approximate the cost at other widths by multiplying
  by ¼ for each extra bit. This extrapolation and combining estimates
  are heuristics.
- **Estimated time.** Use the measured
  [M5 Max projection times](../benchmarks/glimmer-affine-costs-2026-12-27.csv)
  with F16 tables. Divide each use by its sum for uniform four-bit
  matrices. Give 20% to one-row generation, 45% to regular DFlash2,
  15% to a five-row block and 20% to a 512-row prompt. For the regular
  case, take the [645 native verification blocks](../benchmarks/glimmer-cost-trials-2026-12-27.csv)
  and price widths 1, 2–4, 5, 6–11 and 12–16 at 1, 3, 5, 8 and 16 rows.
  Count the head again for the assistant at 16 or five rows.
  Split the fused prefill time between the two projections. Multiply
  this time score by 0.04 and add it to sensitivity.

The solver returns the least combined cost within budget. The approach
follows the idea of [HAWQ-V3](https://proceedings.mlr.press/v139/yao21a.html)
to consider hardware latency and size in precision selection. The proxy
does not account for memory traffic outside projections, overlap or draft
acceptance. Use whole-model measurements to judge the result.

## How the stored values are fit

The [calibrator](../tools/glimmer_calibrate.py) observes each distinct
projection input once per sequence. Q, K, V and the attention gate
share an input. The [plain text](../tools/glimmer_calibration.txt)
contributes 1,541 tokens in three sequences. Quench renders the three
[conversations](../tools/glimmer_calibration.json) about a library tool,
Python and arithmetic as 800, 269 and 265 tokens. For each channel,
take half the plain-text second moment plus half the mean of the three
conversations' second moments. Sample 32 evenly spaced rows per
sequence for the joint fit below.
The [fitter](../tools/affine_fit.c) alternates assigning integer codes and
solving a weighted two-variable least squares problem for a scale and bias.
It tries ten starts when the group has nonzero range. Each candidate is
scored **after** rounding the two coefficients to F16. The diagonal
weights are the channel second moments, floored at 1% of their mean.
For the embedding lookup, use equal weights and stop here.

For a row's remaining error `e`, fit one adjustment per group. Let
`D` contain the floored moments and `P` the leading 32 directions of
sampled inputs, scaled by singular value divided by the square root of
the sample count. Minimize

```text
sum_j D[j] (e[j] - adjustment[group(j)])²
  + 0.05 ||(e - expanded_adjustment) P||²
```

The [Woodbury solve](../tools/affine_fit.py) inverts a 32 by 32
system per distinct input. Store the result in the existing F16 bias
table. Then make one pass over the integer codes, in column order,
using the same quadratic objective. At each column round the optimal
change to a whole code step and clamp to the available levels. Update
the residual and its 32 projected values before visiting the next
column. Solve for the biases once more. This form of coordinate descent
builds on [QuantEase](https://arxiv.org/abs/2309.01885) and
[CDQuant](https://arxiv.org/abs/2406.17542).

All fitting happens during conversion. The Glimmer engine reads ordinary MLX
affine codes with a scale and bias per 64 weights. Quench also handles
[other code widths and group sizes](muse-glimmer.md#mlx-affine-checkpoints).
Quench4 needs no new buffers or shaders. The [comparison](experiments.md#glimmer-30b-quench4)
measures the full result and lists the limits of the evaluation. For
scored questions and multi-turn calls, see the [answer and tool
checks](experiments.md#glimmer-answer-choices-and-tools).

## Quench4 offline quantizer (`tools/quench_quantize.py`)

[`tools/quench_quantize.py`](../tools/quench_quantize.py) extends Quench4
beyond Muse Glimmer to **LFM3-VL** and **standard GQA** (Llama/Qwen3-style)
BF16 checkpoints. [`tools/affine_fit.c`](../tools/affine_fit.c) and
[`tools/affine_fit.py`](../tools/affine_fit.py) now support:

- Group sizes 32, 64 and 128, bit widths 3, 4, 5, 6 and 8, and non-uniform
  4-bit LUT (`lut4`) fitting.
- Multithreaded `pthread` full-Hessian ActOrder GPTQ (`affine_gptq_rows`).
- Multi-sweep full-Hessian coordinate-descent refinement (`affine_cd_rows`,
  CDQuant) with joint F16/BF16 `(scale, bias)` refits.
- Zero-overhead AWQ channel scaling and folding (`awq_search_scales`,
  `fold_norm_scales`, `fold_up_down_scales`, default on for F16 tables and
  opt-in for BF16 tables).
- Opt-in `--compensate` least-squares `W_eff` fitting (disabled by default
  and gated on `T >= 4 * K`).

Run `make affine-fit-test` (portable) and `make muse-glimmer-quantize-test`
to verify the fitter and quantizer. See [the LFM3-VL-2B-Quench4 evaluation](experiments.md#quench4-offline-quantizer-actorder-gptq-cdquant-awq-g32g128)
(−24.9% held-out KL and 1.22× DFlash2 decode speed vs stock 4-bit).
