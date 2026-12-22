# Fused index scoring

> [Historical stage gate](../experiments.md#early-stage-gates). For the subsequent selection changes see [sparse index selection](adapter-qualification.md#sparse-index-selection).

**Decision at the time.** Hold Step 3. Summing the indexer's four heads inside 32x128 scoring tiles cuts native sparse attention by about 1.4 ms at 32,768 incoming tokens and 3 ms at 63,488. Back to back, native now leads pinned oMLX by 1.2 to 1.4 ms at both offsets; it is still 0.6 ms behind on the first chunk. Preloading keys and values in `attention_selected` was measured and not kept. [Step 2 decision rules](../benchmarks.md#kernel-gate) · [Dense attention](dense-attention.md)

## What changed

The block-selection path runs on every chunk whose rows see more than 512 four-token blocks: 31 of the 34 chunks in the captured 64K schedule, on the 10 sparse-attention layers. It scored each query row, indexer head and block into an FP32 matrix, 512 MiB at the 64K chunk, and a second dispatch read it back to sum the four heads' positive scores.

`index_scores_reduced_32x128` in [sparse.metal](../../src/sparse.metal) computes a tile of eight query rows by four heads against 128 blocks in threadgroup memory and writes only the four-head sum, in the same head order as `reduce_scores`. A stage test checks it bit for bit against the two-pass kernels on four shapes, including partial tiles in both directions. The old kernels stay in the library as that reference.

The wider tile accounts for most of the gain. On random data at the gate's shapes the fused kernel took, in milliseconds:

| Tile (rows x blocks) | 2,048 rows, 8,192 blocks | 2,043 rows, 16,384 blocks |
| --- | ---: | ---: |
| 32 x 32 | 1.05 | 2.10 to 2.15 |
| 32 x 64 | 0.53 | 1.06 to 1.11 |
| 32 x 128 | 0.28 | 0.55 |
| 64 x 64 | 0.30 | 0.57 |
| 64 x 128 | 0.36 | 0.71 |

A later repeat with 32 x 256 and 16 x 256 was noisier; neither beat 32 x 128 on the 16,384-block shape (0.72 and 0.64 ms against 0.55 ms).

## Results

GPU time per dispatch on the captured chunks, each repeated back to back, two alternating runs, in milliseconds:

| Incoming offset | Scoring + reduction before | Fused | Whole stage before | Whole stage after |
| --- | ---: | ---: | ---: | ---: |
| 32,768 | 1.85, 1.90 | 0.30, 0.30 | 9.92, 10.17 | 8.51, 8.85 |
| 63,488 | 3.53, 3.59 | 0.56, 0.55 | 13.61, 14.02 | 10.80, 10.63 |
| 65,531 | 0.016, 0.015 | 0.007, 0.007 | 1.26, 1.27 | 1.26, 1.25 |

Back-to-back medians for the sparse-attention stage, two runs, in milliseconds:

| Incoming offset | Native wall | Native GPU | oMLX wall | Earlier native wall |
| --- | ---: | ---: | ---: | ---: |
| 0 | 4.14, 4.14 | 3.98, 3.99 | 3.54, 3.55 | 4.03, 4.17 |
| 32,768 | 8.72, 8.77 | 8.54, 8.59 | 9.89, 10.12 | 9.83, 10.03 |
| 63,488 | 10.70, 10.65 | 10.50, 10.42 | 11.90, 12.02 | 12.99, 13.37 |
| 65,531 | 1.38, 1.63 | 1.22, 1.41 | 3.92, 4.97 | 1.42, 1.51 |

"Earlier native wall" is the two [dense attention](dense-attention.md) runs. Offsets 0 and 65,531 take paths this change does not touch.

The full alternating gate passed all 20 cases at nominal thermal state on AC power, with the same differing-bit counts as before: 3,169 sparse-attention values and two MLP hyper-connection values at 65,531, all within tolerance. Sparse attention's gate medians were 9.41 ms native against 9.88 ms oMLX at 32,768 and 12.05 against 17.57 ms at 63,488. The native median was still higher in 17 of 20 cases; the hyper-connection medians in this gate were about 2 ms above their back-to-back times for both engines, as in earlier gates.

## Not kept: preloading in `attention_selected`

`attention_selected` is now the largest dispatch on these chunks, 4.5 to 5.4 ms. Each threadgroup gathers 2,048 selected key and value rows for one query row and key-value head, 32 tokens at a time. Two variants changed only when those rows are read; both matched the kernel bit for bit on the captured chunks. Medians of two runs, in milliseconds:

| Variant | 32,768 | 63,488 |
| --- | ---: | ---: |
| Current kernel | 4.68, 4.54 | 5.33, 5.45 |
| Next tile's indices and all key fragments read before the dot products | 4.97, 4.86 | 5.32, 5.34 |
| Also the tile's value fragments, before the softmax | 7.81, 7.79 | 8.04, 7.97 |

Neither is faster. The second holds 16 more 16-byte vectors, 64 more registers, per lane and is much slower, consistent with register pressure; occupancy was not measured. Both variants are in [sparse.metal](../../src/sparse.metal) as `attention_selected_prefetch` and `attention_selected_prefetch_values`; the graph does not use them.

## Evidence

Under `$ARCHIVE/step2` (external Step 2 archive; see [step2-handoff.md](step2-handoff.md#reproduce-the-archived-step-2-environment)):

- Full gate: `20261207T225026Z-fused-index-full-x1vv_sex`, `results.json` SHA-256 `0893e531e2b7cf8ddfdc6d6d02d90330a1d7dc2b4d6177790437d028f04445ca`
- Back-to-back runs, sparse attention only: `20261207T225631Z-fused-index-burst-itt65kfl`, SHA-256 `1d7a4997c68db33c942744dd892b57e5db58a4e797f095905371664e78e2fbc3`, and `20261207T225729Z-fused-index-burst-repeat-tt65wbni`, SHA-256 `38cbd89fe00e844b70212f218df89c397276342e6869aaef46576617304d682e`
- Per-dispatch A/B probes, tile-shape timings and `attention_selected` variants: `20261207T225900Z-selected-load-probes`
