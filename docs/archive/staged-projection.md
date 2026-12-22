# Staged projection kernel

> [Historical stage gate](../experiments.md#early-stage-gates). The [later prefill profile](engine-audit.md#prefill-profile) separates packed weight expansion from matrix multiplication.

**Decision at the time.** Hold Step 3. A projection kernel modeled on MLX's own quantized matmul roughly halves warm GPU time in the MoE, DeltaNet and hyper-connection stages, with bit-identical outputs. Three full gates passed all 20 cases. In the one run at nominal thermal state, native GPU time is close to the pinned oMLX stage time, but the native wall-clock median is still higher in 18 of 20 cases. The two exceptions are unchanged sparse-attention cases. Neither qualifying route has evidence yet. [Step 2 decision rules](../benchmarks.md#kernel-gate) · [Earlier row-reuse kernels](projection-row-reuse.md)

## Why MLX was faster

MLX 0.32.5's quantized matmul kernels were compiled into the native harness and run on the same buffers as the row-reuse kernel. Outputs matched bit-for-bit and MLX took about half the GPU time: 1.10 ms against 2.18 ms for the DeltaNet QKV projection. In the reference itself, a pre-dequantized dense matmul took the same time as the quantized one, and oMLX's prefill wrapper matched plain `mx.quantized_matmul` at its fastest (1.27 ms against 1.25 ms), with a higher median (1.69 ms against 1.29 ms).

The MLX kernel differs from the row-reuse kernel in four ways. Their separate contributions were not measured.

- Each simdgroup owns 16 rows and runs 16×32×16 multiply-accumulates from registers. The row-reuse kernel shared one 32×32×64 operation across four simdgroups.
- Dequantized weights alternate between two threadgroup buffers, so each 64-input step needs one barrier.
- Packed words for the next step are fetched before the current matrix work.
- Activations are read straight into registers one step ahead.

## What changed

`affine_staged_q4` and `affine_staged_q8` in [staged.metal](../../src/staged.metal) implement that design for this checkpoint's layouts. The [graph builder](../../tests/reference/native_stages.py) uses them for every packed projection with whole 64-channel output tiles outside sparse attention:

- dense projections, including a trailing 32-row half tile;
- expert-grouped MoE projections, one run of up to two 32-row tiles per threadgroup;
- the hyper-connection down-projection, which keeps its K partitions and FP32 partial sums.

The 32-channel DeltaNet projections and the short tail chunks keep their existing kernels. The row-reuse kernels are removed. A regression test compares the staged kernel with `affine_projection` on random 4-bit and 8-bit weights without the checkpoint. [MLX license](../../THIRD_PARTY_NOTICES.md)

## Measurements

Warm GPU time per stage on identical inputs, in milliseconds. "Before" rewrites the staged dispatches back to the kernels they replaced.

| Stage, incoming offset | Before | After |
| --- | ---: | ---: |
| Gated DeltaNet, 32,768 | 6.4 | 4.2 |
| Routed MoE, 32,768 | 7.25 | 3.9 |
| Routed MoE, 0 | 7.9 | 4.25 |
| Attention hyper-connection, 32,768 | 1.45 | 0.76 |
| MLP hyper-connection, 63,488 | 1.6 | 0.9 |

Gate medians in milliseconds. "Before" is the two expert-run gates. "After" is one full run with nominal thermal state throughout.

| Stage, incoming offset | Native wall before | Native wall after | Native GPU after | oMLX wall after |
| --- | ---: | ---: | ---: | ---: |
| Routed MoE, 0 | 8.30, 8.19 | 4.45 | 4.08 | 3.95 |
| Gated DeltaNet, 0 | 6.90, 7.18 | 4.48 | 4.10 | 4.18 |
| Attention hyper-connection, 0 | 2.54, 5.15 | 3.65 | 2.89 | 2.80 |
| MLP hyper-connection, 0 | 3.99, 6.55 | 4.07 | 3.28 | 2.73 |
| Routed MoE, 32,768 | 8.30, 7.93 | 4.02 | 3.63 | 3.65 |
| Gated DeltaNet, 32,768 | 6.76, 6.62 | 5.08 | 4.19 | 3.95 |
| Attention hyper-connection, 32,768 | 3.40, 5.04 | 3.23 | 2.84 | 3.03 |
| MLP hyper-connection, 32,768 | 4.35, 3.24 | 3.81 | 3.27 | 3.09 |
| Routed MoE, 63,488 | 7.51, 7.61 | 4.44 | 4.03 | 4.35 |
| Gated DeltaNet, 63,488 | 6.44, 6.68 | 5.11 | 4.75 | 4.78 |
| Attention hyper-connection, 63,488 | 3.57, 6.34 | 3.32 | 2.97 | 2.97 |
| MLP hyper-connection, 63,488 | 6.77, 5.55 | 3.93 | 3.20 | 2.91 |

- **Remaining wall gap.** On these twelve cases the native wall median is 0.09 to 1.34 ms above the oMLX median. Native wall time exceeds native GPU time by 0.35 to 0.89 ms. The native harness creates a command allocator and buffer per stage, fences every dispatch and waits for completion; the [submission breakdown](submission-overhead.md) measures these back to back, not inside the gate.
- **In-gate GPU time exceeds warm GPU time.** The hyper-connections take about 3 ms of GPU time in the alternating gate against 0.76 ms when replayed back to back. The reference shows the same pattern, so the gate does not resolve their warm gain.
- **Two earlier gates ran warm.** Both passed parity, but every pair recorded thermal state 1 and reference medians rose with the native ones (DeltaNet at 32,768: 6.70 and 4.90 ms). An attempt before them stopped when the memory probe saw host swapouts.
- **The tail chunk is still behind.** At offset 65,531 the four-row MoE and DeltaNet stages take 2.07 and 1.68 ms against 0.78 and 0.81 ms.
- **Sparse attention is unchanged.** Its projections still unpack weights and use `projection_wide`. It accounts for both cases where the native median was lower.
- **K partitions cost a little.** Adding them to the kernel raised warm DeltaNet time from 4.11 to about 4.2 ms and MoE from 3.77 to about 3.9 ms.

## Evidence

Under `$ARCHIVE/step2` (external Step 2 archive; see [step2-handoff.md](step2-handoff.md#reproduce-the-archived-step-2-environment)):

- MLX comparison and reference timings: `20261207T211200Z-omlx-projection-study`
- Warm A/B probes: `20261207T212400Z-staged-kernel-probes`
- Full gate, nominal thermal state: `20261207T212749Z-staged-full-cool-t5pgl2m9`, `results.json` SHA-256 `4344f417409e2887d1fe1a9139b9b8d8f362725537ed7f6c5aae72d77130b188`
- Full gates at thermal state 1: `20261207T212016Z-staged-full-repeat-cvn89qch` and `20261207T212217Z-staged-full-third-v8cc20le`
- Stopped attempt, retained: `20261207T211913Z-staged-full-rzhkr7j2`

All three completed gates ran on AC power with normal memory pressure and zero new host swapouts. The [run summaries](../../benchmarks/speed-history.csv) and [individual trials](../../benchmarks/trials.csv) include them.
