# Projection row reuse

**Step 3 stays on hold.** Sharing each unpacked weight tile across four row tiles cut the native Gated DeltaNet stage from about 11.2 ms to 6.7 ms on full 2,048-row chunks. All 20 stage/offset cases still pass the frozen numerical gate. The native median remains slower than pinned oMLX in 19 of 20 cases, and DeltaNet is still about 1.7 times the reference. [Step 2 decision rules](benchmarks.md#kernel-gate) · [Previous timings](step2-parity.md)

## What changed

`affine_projection` unpacks a 32-channel by 64-input weight tile for every 32-row output tile. `affine_projection_rows` in [packed.metal](../src/packed.metal) unpacks the tile once and runs the same 32×32×64 multiply-accumulate against four row tiles, each with its own FP32 accumulator. Every output element sees the same sequence of operations, so results match the old kernel bit-for-bit.

The [graph builder](../tools/native_stages.py) selects it for dense packed projections with whole 128-row groups and at least 128 output channels. Expert-grouped MoE projections, the partitioned hyper-connection down-projection and the short tail chunks keep the old kernel.

## Measurements

Median synchronized stage times on full 2,048-row chunks, in milliseconds. "Before" is the clean-checkout repeat from the handoff. The two "after" columns are separate full runs.

| Stage, incoming offset | Native before | Native after | Native after, repeat | oMLX, same two runs |
| --- | ---: | ---: | ---: | ---: |
| Gated DeltaNet, 0 | 11.29 | 6.49 | 6.85 | 4.25, 4.43 |
| Gated DeltaNet, 32,768 | 11.18 | 6.79 | 6.99 | 3.87, 3.98 |
| Gated DeltaNet, 63,488 | 11.21 | 6.66 | 6.67 | 3.85, 4.16 |
| Routed MoE, 32,768 | 8.68 | 8.21 | 8.74 | 3.62, 3.97 |

Warm per-dispatch GPU times for the 32K DeltaNet graph, same inputs. The "after" probe applied row reuse to every dense projection, including `in_proj_a` and `in_proj_b`, which the committed rule leaves on the old kernel:

| Projection | Before | After |
| --- | ---: | ---: |
| `in_proj_qkv` (2,048 → 8,192) | 4.6 | 2.15 |
| `in_proj_z` (2,048 → 4,096) | 2.27 | 1.12 |
| `out_proj` (4,096 → 2,048) | 2.28 | 1.17 |
| Whole stage | 10.8 | 6.2 |

- **Tile count.** On `in_proj_qkv`, two row tiles took 2.83 ms, four took 2.17 ms and eight took 2.55 ms.
- **Unpacking is not the whole cost.** Unpacking all QKV weights first and using the plain 32×32 `projection` kernel still took 4.2 ms, against 4.6 ms with unpacking in the tile loop.
- **Small outputs lose.** The 32-channel `in_proj_a` and `in_proj_b` projections went from 0.09 ms to 0.14 ms with row reuse, so they keep the old kernel.
- **Other stages.** In a warm A/B on identical inputs, the attention hyper-connection fell from 1.68 ms to 1.40 ms of GPU time, the MLP hyper-connection from 1.82 ms to 1.54 ms and MoE from 8.4 ms to 7.9 ms. The gate's hyper-connection medians vary by several milliseconds between runs and do not resolve that difference.

## What is left in these stages

The three expert-grouped MoE projections still take 2.2–2.3 ms each and now make up most of that stage. Row tiles there belong to different experts, so reuse needs runs of tiles owned by one expert. In DeltaNet, the three large projections take 4.4 ms of the 6.2 ms warm stage, and the recurrent scan takes 1.14 ms.

## Evidence

Under `<archive>/step2`:

- Focused 32K gate: `20261207T205101Z-row-reuse-32k-l_rtahvt`
- Full gate: `20261207T205202Z-row-reuse-full-f8gxj8_w`, `results.json` SHA-256 `b64a9faeac4c49a4208a4e8074d74bf1190c6752e7be2f53007576947c31af34`
- Full gate repeat: `20261207T205321Z-row-reuse-full-repeat-6nxp7rf0`, `results.json` SHA-256 `15cacd422c98f0370b409ce4321910ce5c00401681d12229b0452adfdbfc239e`
- Per-dispatch and A/B probes, with their scripts: `20261207T205500Z-row-reuse-probes`

All runs were on AC power with normal memory pressure and zero new host swapouts. The [run summaries](../benchmarks/speed-history.csv) and [individual trials](../benchmarks/trials.csv) include the three gate runs.
