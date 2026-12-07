# Staged projection kernel

**Step 3 stays on hold.** A projection kernel modeled on MLX's own quantized matmul roughly halves warm GPU time in the MoE, DeltaNet and hyper-connection stages, with bit-identical outputs. Two full gates passed all 20 cases. In those gates the native GPU time is now close to the pinned oMLX stage time, but the native wall-clock median is still higher in 18 of 20 cases. Neither qualifying route has evidence yet. [Step 2 decision rules](benchmarks.md#kernel-gate) · [Earlier row-reuse kernels](projection-row-reuse.md)

## Why MLX was faster

MLX 0.32.5's quantized matmul kernels were compiled into the native harness and run on the same buffers as the row-reuse kernel. Outputs matched bit-for-bit and MLX took about half the GPU time: 1.10 ms against 2.18 ms for the DeltaNet QKV projection. In the reference itself, a pre-dequantized dense matmul took the same time as the quantized one, and oMLX's prefill wrapper timed the same as plain `mx.quantized_matmul`.

The MLX kernel differs from the row-reuse kernel in four ways. Their separate contributions were not measured.

- Each simdgroup owns 16 rows and runs 16×32×16 multiply-accumulates from registers. The row-reuse kernel shared one 32×32×64 operation across four simdgroups.
- Dequantized weights alternate between two threadgroup buffers, so each 64-input step needs one barrier.
- Packed words for the next step are fetched before the current matrix work.
- Activations are read straight into registers one step ahead.

## What changed

`affine_staged_q4` and `affine_staged_q8` in [staged.metal](../src/staged.metal) implement that design for this checkpoint's layouts. The [graph builder](../tools/native_stages.py) uses them for every packed projection with whole 64-channel output tiles outside sparse attention:

- dense projections, including a trailing 32-row half tile;
- expert-grouped MoE projections, one run of up to two 32-row tiles per threadgroup;
- the hyper-connection down-projection, which keeps its K partitions and FP32 partial sums.

The 32-channel DeltaNet projections and the short tail chunks keep their existing kernels. The row-reuse kernels are removed. A regression test compares the staged kernel with `affine_projection` on random 4-bit and 8-bit weights without the checkpoint. [MLX license](../THIRD_PARTY_NOTICES.md)

## Measurements

Warm GPU time per stage on identical inputs, in milliseconds. "Before" rewrites the staged dispatches back to the kernels they replaced.

| Stage, incoming offset | Before | After |
| --- | ---: | ---: |
| Gated DeltaNet, 32,768 | 6.4 | 4.2 |
| Routed MoE, 32,768 | 7.25 | 3.9 |
| Routed MoE, 0 | 7.9 | 4.25 |
| Attention hyper-connection, 32,768 | 1.45 | 0.76 |
| MLP hyper-connection, 63,488 | 1.6 | 0.9 |

Gate medians in milliseconds. Each cell gives two full runs. "Before" is the two expert-run gates.

| Stage, incoming offset | Native wall before | Native wall after | Native GPU after | oMLX wall, after runs |
| --- | ---: | ---: | ---: | ---: |
| Routed MoE, 0 | 8.30, 8.19 | 6.76, 6.74 | 5.83, 6.27 | 5.82, 5.24 |
| Gated DeltaNet, 0 | 6.90, 7.18 | 5.66, 6.04 | 5.03, 5.32 | 4.77, 5.12 |
| Routed MoE, 32,768 | 8.30, 7.93 | 5.32, 4.58 | 4.54, 3.86 | 5.00, 3.96 |
| Gated DeltaNet, 32,768 | 6.76, 6.62 | 7.54, 5.47 | 6.17, 5.13 | 6.70, 4.90 |
| Routed MoE, 63,488 | 7.51, 7.61 | 4.83, 4.28 | 3.99, 3.88 | 4.57, 3.90 |
| Gated DeltaNet, 63,488 | 6.44, 6.68 | 5.64, 5.22 | 5.00, 4.72 | 5.13, 4.41 |

- **The host was busier in the first "after" run.** Reference medians rose with the native ones, for example DeltaNet at 32,768 from about 4.0 ms to 6.70 ms. An earlier attempt stopped when the memory probe saw host swapouts.
- **Hyper-connection gate medians stay noisy.** They ranged from 2.5 to 6.8 ms before and 2.4 to 5.3 ms after, so the gate does not resolve the warm gain.
- **Wall time exceeds GPU time.** Across the full-chunk MoE, DeltaNet and hyper-connection cases the native wall median was 0.3 to 2.0 ms above its GPU median, typically 0.5 to 0.8 ms. The native harness creates a command allocator and buffer per stage, fences every dispatch and waits for completion.
- **Sparse attention is unchanged.** Its projections still unpack weights and use `projection_wide`.

## Evidence

Under `<archive>/step2`:

- MLX comparison and reference timings: `20261207T212500Z-omlx-projection-study`
- Warm A/B probes: `20261207T212400Z-staged-kernel-probes`
- Full gate: `20261207T212016Z-staged-full-repeat-cvn89qch`, `results.json` SHA-256 `976d8b9ca8c2828502cad3f236d7e6cf1857f59958c47fe95f53aad0076fbfd5`
- Full gate: `20261207T212217Z-staged-full-third-v8cc20le`, `results.json` SHA-256 `f3db010caf62611254481747c83b3288f951a3f4e40a6406b9e217f064a0bf6e`
- Stopped attempt, retained: `20261207T211913Z-staged-full-rzhkr7j2`

Both completed gates ran on AC power with normal memory pressure and zero new host swapouts. The [run summaries](../benchmarks/speed-history.csv) and [individual trials](../benchmarks/trials.csv) include them.
