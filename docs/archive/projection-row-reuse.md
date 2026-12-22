# Projection row reuse

> [Historical stage gate](../experiments.md#early-stage-gates). See the [later short-row sweep](m5-small-rows.md) for decode and verification shapes.

The [staged projection kernel](staged-projection.md) has replaced the kernels described here.

**Decision at the time.** Hold Step 3. Sharing each unpacked weight tile across four row tiles cut the native Gated DeltaNet stage from about 11.2 ms to 6.7 ms on full 2,048-row chunks. All 20 stage/offset cases still pass the frozen numerical gate. A follow-up applied the same idea to the expert-grouped MoE projections and cut its warm GPU time from 7.9 ms to 6.9 ms. At every offset, every native MoE, DeltaNet and hyper-connection median is still slower than pinned oMLX. DeltaNet is about 1.7 times the reference and MoE about 2 times. [Step 2 decision rules](../benchmarks.md#kernel-gate) · [Previous timings](step2-parity.md)

## What changed

`affine_projection` unpacks a 32-channel by 64-input weight tile for every 32-row output tile. `affine_projection_rows` in [packed.metal](../../src/packed.metal) unpacks the tile once and runs the same 32×32×64 multiply-accumulate against four row tiles, each with its own FP32 accumulator. Every output element sees the same sequence of operations, so results match the old kernel bit-for-bit.

The [graph builder](../../tests/reference/native_stages.py) selects it for dense packed projections with whole 128-row groups and at least 128 output channels. The partitioned hyper-connection down-projection and the short tail chunks keep the old kernel. Expert-grouped MoE projections are covered [below](#expert-grouped-moe-projections).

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

In DeltaNet, the three large projections take 4.4 ms of the 6.2 ms warm stage, and the recurrent scan takes 1.14 ms.

## Expert-grouped MoE projections

`expert_offsets` now also writes a table of runs: up to two consecutive 32-row tiles owned by one expert. `affine_projection_runs` handles one run and two 32-channel column tiles per threadgroup, so each unpacked weight tile serves two row tiles and each token tile serves two weight tiles. Outputs match the old kernel bit-for-bit, and two more full gates passed all 20 cases.

Median synchronized MoE stage times in milliseconds. "Before" is the two dense row-reuse runs above.

| Incoming offset | Native before (two runs) | Native after (two runs) | oMLX, after runs |
| --- | ---: | ---: | ---: |
| 0 | 8.84, 9.28 | 8.30, 8.19 | 4.01, 3.88 |
| 32,768 | 8.21, 8.74 | 8.30, 7.93 | 4.20, 4.19 |
| 63,488 | 8.35, 8.74 | 7.51, 7.61 | 3.93, 3.74 |

The gate medians overlap at 32,768 and do not resolve the gain there. In a warm A/B on identical 32K inputs, MoE GPU time went from 7.9 ms to 6.9 ms, and each expert projection from about 2.2 ms to 1.83–1.93 ms. The 32K chunk fills 610 expert tiles: 251 runs of two and 108 single tiles.

Warm 32K MoE stage time by tile shape, rows × columns per threadgroup:

| Shape | 1×1 | 2×1 | 4×1 | 1×2 | 2×2 | 1×4 | 2×4 | 4×2 | 4×4 | 1×8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage ms | 7.9 | 7.2 | 7.4 | 7.6 | 6.95 | 9.4 | 9.0 | 8.3 | 10.2 | 13.5 |

- **Wide column groups lose.** With four or more column tiles per threadgroup, every shape was slower than the same row count with one column tile, in both MoE and DeltaNet.
- **Dense projections keep 4×1.** On DeltaNet, 4×1 took 6.2 ms warm against 8.0 ms for 2×2.
- **Remaining gap.** The dense 4×1 projections run at about 15 trillion multiply-accumulates per second. The expert projections reach about 10.7 trillion, with short runs: the 32K chunk's 610 tiles are spread over up to 256 experts.

In both follow-up gates sparse attention had the lower native median at offsets 63,488 and 65,531. Those kernels did not change, and the same cases went either way in earlier runs.

## Evidence

Under `$ARCHIVE/step2` (external Step 2 archive; see [step2-handoff.md](step2-handoff.md#reproduce-the-archived-step-2-environment)):

- Focused 32K gate: `20261207T205101Z-row-reuse-32k-l_rtahvt`
- Full gate: `20261207T205202Z-row-reuse-full-f8gxj8_w`, `results.json` SHA-256 `b64a9faeac4c49a4208a4e8074d74bf1190c6752e7be2f53007576947c31af34`
- Full gate repeat: `20261207T205321Z-row-reuse-full-repeat-6nxp7rf0`, `results.json` SHA-256 `15cacd422c98f0370b409ce4321910ce5c00401681d12229b0452adfdbfc239e`
- Per-dispatch and A/B probes, with their scripts: `20261207T205500Z-row-reuse-probes`
- Expert-run full gate: `20261207T210341Z-expert-runs-full-oc4yv3ac`, `results.json` SHA-256 `b89c50bddae2e2ed2018ac6081b438834939c218f6b11ad45254ef1fc15034ca`
- Expert-run full gate repeat: `20261207T210443Z-expert-runs-full-repeat-59i2scpl`, `results.json` SHA-256 `3b4514b6f058341dab4bb4d54e6850fad585eef88f65175a9b0993373a86a00e`
- Expert-run and tile-shape probes, with their scripts: `20261207T210600Z-expert-runs-probes`

All runs were on AC power with normal memory pressure and zero new host swapouts. The [run summaries](../../benchmarks/speed-history.csv) and [individual trials](../../benchmarks/trials.csv) include all five gate runs.
