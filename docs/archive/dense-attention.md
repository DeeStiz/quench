# Dense attention on the first chunk

> [Historical stage gate](../experiments.md#early-stage-gates). For longer inputs see [fused scoring](fused-index-scoring.md). The [later attention gate](engine-audit.md#combining-attention-partitions) compares dense and sparse decode separately.

**Decision at the time.** Hold Step 3. A new dense attention kernel cuts the native sparse-attention stage at offset 0 from 6.8 ms to 4.0 to 4.2 ms back to back. Pinned oMLX takes 3.4 to 3.8 ms, so native is still 0.4 to 0.6 ms behind there, and the later offsets are unchanged. [Step 2 decision rules](../benchmarks.md#kernel-gate) · [Back-to-back timing](back-to-back.md)

## Scope

Rows that see at most 512 four-token blocks attend to every cached token. In the captured 64K schedule that is the first 2,048-token chunk only, on the 10 sparse-attention layers. Every later chunk takes the block-selection path, which this change does not touch.

## What changed

`attention_dense_tile` ran 32x32x128 matrix products across four simdgroups from device memory, with three barriers per 32-key block. [dense_attention.metal](../../src/dense_attention.metal) follows the tiling of MLX's `attention_nax_dsplit`:

- A threadgroup takes 64 query rows of one head. Each simdgroup owns 16 rows and half of the 256 channels.
- The query slice and output accumulators stay in registers. Scores and weighted values are 16x32x16 multiply-accumulates.
- The two channel halves exchange partial scores once per 32-key block, then each runs the same streaming softmax.
- The query packing dispatch is no longer needed.

A stage test compares the new kernel's FP32 records with the old kernel's bit for bit: peak score, probability sum and all 256 channels, for four shapes that include cached rows, a partial 64-row block and a cache that does not end on a 32-key block. The old kernel stays in the library as that reference.

## Results

GPU time per dispatch at offset 0, each repeated back to back, in milliseconds:

| Dispatch | Before | After |
| --- | ---: | ---: |
| Query packing | 0.06 | — |
| Dense attention | 4.25 | 1.35 |
| Four input projections | 1.42 | 1.42 |
| Output projection | 0.65 | 0.65 |
| Whole stage | 6.58 | 3.91 |

MLX's `scaled_dot_product_attention` alone took 1.75 ms (minimum 1.55 ms) on random BF16 data with 16 heads of 2,048 rows and 256 channels, keys and values repeated from two heads. The exact arrays the reference passes were not inspected.

Back-to-back medians for the sparse-attention stage, in milliseconds:

| Incoming offset | Native wall, before | After | oMLX wall, before | After |
| --- | ---: | ---: | ---: | ---: |
| 0 | 6.85, 6.82 | 4.03, 4.17 | 3.59, 3.50 | 3.41, 3.75 |
| 32,768 | 9.98, 10.00 | 9.83, 10.03 | 9.99, 9.84 | 9.46, 10.34 |
| 63,488 | 13.37, 13.54 | 12.99, 13.37 | 11.97, 12.13 | 11.42, 12.16 |
| 65,531 | 1.42, 1.40 | 1.42, 1.51 | 4.09, 4.06 | 3.75, 4.74 |

The "before" columns are the two earlier full runs and the "after" columns two attention-only runs. oMLX did not change, and its figures move by up to 0.9 ms between runs. Only the offset-0 native change is larger than that spread. In each run the offset-0 gap was 0.62 and 0.42 ms.

The full alternating gate passed all 20 cases at nominal thermal state on AC power. The outputs match oMLX bit for bit wherever they did before: sparse attention at 65,531 still has 3,169 differing values and the MLP hyper-connection at 65,531 two, all within tolerance. At offset 0 the gate medians are 4.38 ms native and 3.67 ms oMLX, against 7.95 and 3.80 ms in the previous gate.

## What remains

- **Offset 0.** Native GPU time is 3.9 ms, of which the projections take 2.1 ms. Two further changes were measured and not kept: the staged projection kernel for the attention projections (bit-identical, 3.85 ms for the stage) and a double-buffered score exchange with one barrier per block (1.52 ms for the kernel).
- **Later chunks.** At 63,488 native is about 1.5 ms behind. Between 32,768 and 63,488 the native index scoring, score reduction and block selection grow from 2.5 to 4.8 ms, and `attention_selected` takes 4.5 to 5.3 ms on every such chunk. These apply to 31 of the 34 chunks; the last two hold four rows and one row.

## Evidence

Under `$ARCHIVE/step2` (external Step 2 archive; see [step2-handoff.md](step2-handoff.md#reproduce-the-archived-step-2-environment)):

- Per-dispatch probes and the MLX timing script: `20261207T221000Z-dense-attention-probes`
- Back-to-back runs, sparse attention only: `20261207T220700Z-dense-attention-burst-m_nj1ob6`, `results.json` SHA-256 `c8134de88d3981f11daf22e79a706ed74eb45ce3f27bd410e8604791a86a2c7d`, and `20261207T221202Z-dense-attention-burst-repeat-9gccsko7`, SHA-256 `d507937a43229f5d0abb6c1e504d3c36b0a91a391db46fd37a3f42c4c018e0a1`
- Full gate: `20261207T220807Z-dense-attention-full-5x7jddj5`, `results.json` SHA-256 `e0a925c13be684f65986f5036f65f4b081e57b971e027259f4b38e1ac787247d`
- Parity check with staged attention projections, two trials: `20261207T220430Z-attn-staged-proj-experiment-9er_yps_`
