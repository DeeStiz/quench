# Speed baseline against oMLX 0.8.6rc1

The [later matched serving comparison](engine-audit.md#final-build) uses oMLX 0.8.6rc2 and measures the first correct tool fragment after load. These rc1 results measure fixed IDs. Keep the two clocks separate.

**Reproduction note (December 13).** The [original harness](https://github.com/DeeStiz/quench/blob/4e84b7b/tools/bench_engine.py) used the same chunk limit with different final calls. Quench could consume all remaining rows together while oMLX reserved the last ID. The recorded medians could include flagged runs. Keep these numbers as historical observations. The [current harness](../fixed-token-generation.md#checking-a-completion) aligns the split and excludes an entire pair from the medians if either arm is ineligible.

Measured December 8, 2026 on the 48 GiB M5 Max with main at `b35dcb8`, the oQ4 MTP checkpoint, and the oMLX 0.8.6rc1 release (`9f86abb`) run from its app's own Python so its compiled kernels load. `tools/bench_engine.py` alternated fresh `build/quench-generate` and `tools/mtp_reference.py` processes on the same prompt IDs, three pairs per row unless noted, with 2,048-row prefill chunks for both. Unless marked, every arm ran at nominal thermal state with no new swap, and each engine repeated its output in every run. Quench's MTP arm uses depth 2, batched verification and the 32,768-ID draft vocabulary; oMLX's uses depth 2. Medians in tokens per second; first ID in seconds.

The prompts: `p120` (120 IDs of short repeated text), `code3000` (3,000 IDs of source code), `doc4100` (4,100 IDs of a document), `doc2100` (its first 2,100 IDs), `doc8300` (the document repeated to 8,300 IDs), and `mix65000` (document and code repeated to 65,000 IDs).

## Plain decode, 64 tokens

| Prompt | Quench | oMLX | Quench first ID | oMLX first ID | Outputs agree |
| --- | ---: | ---: | ---: | ---: | --- |
| p120 | 113.2 | 108.4 | 0.07 | 1.57 | all 64 |
| doc2100 | 95.0 | 98.8 | 0.70 | 2.07 | first 6 |
| code3000 | 96.7 | 99.9 | 0.90 | 2.32 | first 13 |
| doc4100 | 96.6 | 100.8 | 1.15 | 2.74 | first 59 |
| doc8300 | 94.5 | 100.0 | 2.19 | 3.98 | all 64 |

Where outputs part, both engines passed the accuracy check on these prompt families earlier ([native engine](../native-engine.md#in-the-engine)); the split is a near-tie, not an error. On long prompts oMLX decodes 3–6% faster. Quench's sparse attention adds about 1 ms per token from 2,052 keys and does not grow from 2,100 to 8,300 IDs (GPU 9.8–9.9 ms per token, against 8.3 ms at 120 IDs). Decode GPU time was the same after 8-row and 2,048-row chunks, so the slowdown after large chunks reported earlier did not reproduce.

## MTP decode, 64 tokens

oMLX 0.8.6rc1 also drafts by copying from the context: once the last 12 tokens match earlier text, it proposes up to 15 copied tokens in place of the head's drafts. On the repeated prompts nearly every cycle was a copy (54 of 54 copied tokens accepted in 5 of 6 cycles). Quench has no copy drafting. The table gives oMLX both as shipped and with copying disabled (`--no-context-copy`), which compares the two draft heads directly.

| Prompt | Quench | oMLX as shipped | oMLX, head drafts only |
| --- | ---: | ---: | ---: |
| p120 | 204–206 | 190 | 143 |
| code3000 | 154–158 | 133 (87–164) | 118 |
| doc4100 | 126–127 | 91 | 91 |
| doc8300 | 143–144 | 179 | 123 |

With head drafts only, Quench is 16–43% faster. As shipped, oMLX is ahead only where the text repeats. Quench's acceptance falls from 95% at p120 to 74–79% on the documents; a depth-2 block costs 14.6 ms of GPU time at 120 IDs and 17.8 ms at 8,300.

## 65,000-ID prompt, 8 tokens, two pairs

| | Quench | oMLX |
| --- | ---: | ---: |
| First ID | 17.72 s (21.47 s in a run that warmed to thermal state fair) | 20.32, 19.64 s |
| Decode | 87.1 (65.3 warm) | 95.4, 90.2 |
| Peak footprint | 5.4 GiB | 22.5 GiB |

In-process, Quench reaches the first ID sooner than oMLX. Every 2,048-row chunk took 0.53–0.60 s whatever its position, so prefill time is in the per-row weight work, not attention. The earlier 12.96 s figure was oMLX's server on the frozen 64K tool request ([request timing](prefill-request-timing.md)), a different path and prompt; it remains the target for that request.

## Where the time goes

A plain decode token reads about 2.9 GB of weights (1.8 GiB dense layers, 8 of 256 experts per layer, 0.39 GiB output head): about 360 GB/s at 8.1 ms of GPU time. With `--profile-dispatches precise` the totals per token are usable, but time shifts between kernel groups from run to run, so per-group figures are not.

### Decode kernels

`tools/bench_kernels.py` times one kernel over 80 dependent dispatches in one submission, cycling through eight sets of random weights so they stream from memory. Medians of five rounds:

| Kernel | Shape | Time | Weight bytes | Bandwidth |
| --- | --- | ---: | ---: | ---: |
| `affine_vector_rows_q8_r1` | 2,048 → 8,192 | 35.0 µs | 17.8 MB | 510 GB/s |
| `affine_vector_rows_q8_r4` | 4,096 → 2,048 | 21.2 µs | 8.9 MB | 421 GB/s |
| `affine_vector_rows_q8_r1` | 2,048 → 4,096 | 25.8 µs | 8.9 MB | 346 GB/s |
| `affine_vector_rows_q8_r1` | 2,048 → 512 | 6.3 µs | 1.1 MB | 176 GB/s |
| `moe_one_glu` | 8 experts + shared | 29.5 µs | 11.6 MB | 393 GB/s |
| `moe_one_down` | 8 experts + shared | 21.5 µs | 5.8 MB | 270 GB/s |

The smaller the matrix, the lower the rate: each dependent dispatch carries a fixed cost of several microseconds, so the large projections run near 500 GB/s and the small ones far below. Giving `moe_one_down`'s SIMD groups two or four output columns each did not change its time. About 924 dependent intervals make up a token, so the chain of small dependent steps, not the bandwidth of the big kernels, holds decode below the memory limit.

Three fused kernels remove 241 of a decode token's 1,288 ops: `hc_window_merge_norm` (the residual write and the hyper-connection norm), `hc_window_down8_low` (the down projection and its activation) and `hc_window_up8_mix` (the up projection and the stream mix). Each repeats the unfused kernels' arithmetic, including `hc_short.metal`'s fast `exp` and `rsqrt`, so output is bit-identical; the Python reference uses them too. Three alternating fresh-process rounds against main `13ea1a7`, 64 tokens:

| Prompt | Plain, main | Plain, fused | MTP depth 2, main | MTP depth 2, fused |
| --- | ---: | ---: | ---: | ---: |
| p120 | 114.5 | 117.5 (+2.7%) | 207.4 | 209.3 (+0.9%) |
| doc2100 | 96.9 | 98.5 (+1.8%) | 153.1 | 154.8 (+1.1%) |
| doc8300 | 95.8 | 98.0 (+2.3%) | 146.0 | 146.5 (+0.3%) |

Every run of a prompt and mode emitted the same IDs on both builds. One round started at thermal state fair; the rest were nominal. The saving is about 0.7 µs per removed dispatch: in the decode graph, independent ops overlap the barriers that the isolated benchmark serializes.

### MTP acceptance

Where the two engines' outputs agree, Quench's draft head is accepted as often as oMLX's: 62 of 64 depth-1 drafts on code3000 in both, and 21–27 at depth 1 over the first 56 tokens of doc2100 and doc4100. Document text is simply harder to predict. oMLX drafts a second token only in some cycles (17 of 30 on doc4100); a depth controller for Quench, choosing one to three drafts from the measured acceptance and fixed block-cost ratios, matched fixed depth 2 (122–162 against 122–161 tok/s) and only rescued depth 3 (105 → 125 on doc4100). A depth-2 block costs about 10% more GPU time than a depth-1 block, so depth 2 is already the best fixed choice; the controller was not merged.

### Sparse attention decode

From 2,052 keys, one decode row cost about 1.0 ms more per token than dense attention at 2,000 keys (8.78 → 9.78 ms of GPU time on main `32727e8`). `tools/bench_kernels.py` timed each sparse step of one attention layer (10 of the 40 layers attend):

| Kernel | 2,100 keys | 8,300 keys |
| --- | ---: | ---: |
| `index_scores_reduced_32x128` | 5.1 µs | 2.7 µs |
| `select_blocks` | 20.2 µs → 6.0 µs | 9.8 µs → 11.0 µs |
| `attention_partial` (8 splits) | 26.5 µs | 27.4 µs |
| `attention_gate` | 2.8 µs | 2.8 µs |

Two changes:

- **`select_blocks`.** One thread scanned the 256 histogram bins for the 512th-largest score, four times per row. A SIMD prefix sum now finds the bin in parallel; the integer counts are the same, so the selection is unchanged. At 2,100 keys nearly every bin is scanned (512 of about 525 blocks are taken), hence the gain there. At 8,300 keys the remaining time goes to atomic contention on the histogram.
- **One row takes the masked plan.** Two to four rows already ran MLX's masked vector plan (`attention_mask_blocks`, `attention_masked_partition` over 128 or more partitions, `attention_masked_gate`). One row now does too, in the engine and the Python reference. The 8-split kernel did not speed up with 16, 32 or 64 splits, nor when the eight query heads of a KV head shared staged keys in threadgroup memory; neither was kept.

The masked plan sums in a different order, so output can change at a near-tie. It moves toward oMLX: on doc2100 the plain IDs now match oMLX for 25 tokens (6 before), on code3000 for all 64 (13 before), and on doc8300 for all 64 (as before). The C graph matches the Python reference bit for bit on the sparse path (decode and batched MTP at doc2100) and on the full suite.

Three alternating fresh-process rounds against main `32727e8`, 64 tokens, tokens per second (thermal state fair throughout, each output stable across runs):

| Prompt | Plain, main | Plain, new | MTP depth 2, main | MTP depth 2, new |
| --- | ---: | ---: | ---: | ---: |
| doc2100 | 89.6 | 100.1 (+11.7%) | 132.8 | 131.6 (−0.9%) |
| code3000 | 87.1 | 98.7 (+13.3%) | 133.8 | 142.2 (+6.3%) |
| doc8300 | 86.2 | 92.7 (+7.5%) | 125.0 | 129.7 (+3.8%) |

MTP verification of two or more rows already used the masked plan, so MTP gains less: only its one-row steps change.

### Fastest configuration

December 9, 2026, main `97440b0`. First a sweep: 128 tokens, one run each over MTP depth 1–3, draft vocabulary 16,384 / 32,768 / full, and copied drafts on or off, every arm with batched verification. Every run's output matched plain decoding. The sweep ran under sustained load, so it only ranked configurations. Then the five leading configurations ran in three alternating rounds with 20-second cooldowns. Median tokens per second:

| Configuration | p120 | code3000 | doc4100 | doc8300 | Geometric mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--mtp 2 --experimental-batch-verify --experimental-draft-vocab 32768 --copy-drafts` | 284.8 | 223.0 | 131.6 | 187.9 | 199.1 |
| The same with a 16,384-ID draft vocabulary | 284.7 | 223.7 | 121.2 | 188.1 | 195.2 |
| The first row at depth 1 | 284.6 | 188.1 | 115.2 | 187.4 | 184.4 |
| The first row without `--copy-drafts` | 204.5 | 175.7 | 130.0 | 153.8 | 163.7 |
| Plain | 121.0 | 113.0 | 113.0 | 108.8 | 113.9 |

The runs varied by under 2% within each cell. One p120 run started at thermal state fair; the rest were nominal. Depth 3 ranked below depth 2 in every sweep cell that had copied drafts, and the full draft vocabulary ranked below 32,768.

The first row is now the default in `build/quench-generate` for Qwen4 requests of 32 or more output IDs without explicit overrides; `--mtp 0` decodes plainly. Shorter requests still decode plainly, because the head's setup costs more than it saves there. Total wall time, two fresh runs each (December 9, 2026):

| Prompt | Output IDs | Plain | First row | Peak memory, plain → first row |
| --- | ---: | ---: | ---: | --- |
| p120 | 8 | 0.56 s | 0.62 s | 0.70 → 1.25 GB |
| p120 | 16 | 0.62 s | 0.66 s | |
| p120 | 32 | 0.79 s | 0.69 s | |
| doc4100 | 16 | 1.45 s | 1.61 s | 1.53 → 2.18 GB |
| doc4100 | 32 | 1.61 s | 1.70 s | |

Setup with the head takes about 0.1 s longer (0.30 s of it is graph prewarm). The faster decode recovers that after about 20 output IDs at p120 and about 70 at doc4100, where the gain per ID is smallest. A threshold of 32 favors the prompts where MTP helps most; the doc4100 kind of prompt loses up to about 0.1 s between 32 and 70 output IDs.

Ideas measured and set aside:

- **Encoding the next head during verification**, for the outcome that accepts every draft. It hit in 50–74% of blocks, but the host gap per block stayed at about 0.5–0.8 ms and the rates did not move, so encoding is not on the critical path.
- **One graph for every sparse attention width.** Over 1,024 tokens at 8,300 IDs, plain decode encoded 48 new variants, and the time per token outside the GPU stayed at 0.29 ms against 0.26 ms on a short prompt: at most 0.5%.
- **Mixing copied and head drafts in one block.** A copy needs the last eight IDs to repeat, so head drafts could start one at most two IDs sooner in each repeated stretch.
- **Reading PLE rows on the GPU.** The 11.9 GiB table would have to be GPU-resident.
- **The routed-expert prefill kernels** run at about 34 TFLOP/s (gate and up) against about 50 for the dense projections, not about 1 TFLOP/s as noted earlier; a 2,048-row chunk now takes about 0.405 s against oMLX's about 0.39.

### Plain decode overlap

`qd_decoder_run` now encodes each plain step while the previous one runs ([decode loop](../native-engine.md#decode-loop)). December 9, 2026, 256 tokens, three alternating fresh-process pairs against main `173015a`, identical output in every run:

| Prompt | Main | Overlapped | Wall minus GPU per token |
| --- | ---: | ---: | ---: |
| p120 | 110.0–112.8 tok/s | 113.6–115.8 tok/s | 0.45 → 0.26 ms |
| doc4100 | 104.9–106.2 tok/s | 107.3–108.5 tok/s | 0.49 → 0.30 ms |
| doc8300 | 102.3–103.1 tok/s | 105.0–106.1 tok/s | 0.50 → 0.30 ms |

What remains between steps is the PLE row read, the commit and the wake.

### MTP host time

With batched verification each block has two submissions: the draft head (the previous block's rollback and fold, then the drafts) and the verification. The GPU waits on the host twice per block: after the head, while the host reads the drafts, gathers their PLE rows and commits the encoded verification; after the verification, while it reads the result and builds, encodes and commits the next head. The decoder's phase counters, summed over a 64-token depth-2 run at p120 (22 blocks, 44 submissions, 14 ms of wall time beyond GPU time): Metal encoding 5.4 ms (the verification's overlaps the head), commit-to-start 4.2 ms, end-to-wake 3.8 ms, PLE row reads 4.3 ms.

The PLE read was 144 `pread` calls per depth-2 block (16 heads × 3 pieces of 64, 8 and 8 bytes per row), each a system call. The gather now copies the pieces from a read-only map of each shard file, made on first use and found by device and inode, so a reused descriptor number never reads a stale map; it falls back to `pread` when a file cannot be mapped. The copies stay concurrent so cold rows still fault in parallel. PLE wait fell from 4.3 to 0.9–1.5 ms per run at p120 and from 5.3 to 1.7 ms at doc4100; the footprint is unchanged (mapped file pages are clean and not counted).

Three alternating fresh-process rounds against main `6888d7c`, 64 tokens, depth 2 (wall time beyond GPU time in parentheses):

| Prompt | Main | Mapped gather |
| --- | ---: | ---: |
| p120 | 207.6 (13.0 ms) | 208.8 (11.0 ms) |
| code3000 | 164.2 (21.2 ms) | 167.3 (17.4 ms) |
| doc4100 | 130.5 (23.8 ms) | 131.7 (18.9 ms) |

Plain decode did not change: its PLE read already overlaps the encoding of the step. What remains of MTP host time is mostly the two submissions' commit-to-start and wake latency, about 0.36 ms per block, and the head's encoding; removing a submission would need the verification to read the drafts and their PLE rows on the GPU.

### 64K prefill

`tools/profile_prefill.py` runs one engine request and times the last prefill chunk's barrier intervals with precise GPU timestamps; each interval goes to its first kernel. Relaxed timestamps came back unusable. On main `3f09cc2`, a 2,048-row chunk at position 6,144 took 429 ms:

| Kernel | Time | Calls |
| --- | ---: | ---: |
| `affine_staged_q4_glu` (routed gate and up) | 79 ms | 40 |
| `delta_qkv_z` | 62 ms | 30 |
| `affine_staged_q8` | 61 ms | 233 |
| `affine_staged_q4` (routed down) | 46 ms | 40 |
| `attention_selected` | 38 ms | 10 |
| `delta_scan_prefill` | 35 ms | 30 |
| `hc_combine` | 26 ms | 81 |
| `projection_wide` | 21 ms | 50 |
| `residual_write` + `hc_norm` | 20 ms | 160 |
| `select_blocks` at 63,488 keys | 10–16 ms | 10 |

Three changes, each exact:

- **`hc_up_combine`.** The hyper-connection up projection (256 inputs to four 2,048-wide streams) arranges each 64-channel tile as the four streams of 16 output columns, so each thread finishes `hc_combine` from its own accumulators. The 8,192-wide intermediate never reaches memory.
- **`hc_merge_norm`.** The residual write and the hyper-connection norm in one pass, as `hc_window_merge_norm` does for one to eight rows.
- **`select_blocks`.** In the first radix pass, where scores share few top bytes, the lanes of a SIMD group holding the same bin add their count with one atomic. The final pick gives each thread a contiguous slice and uses two block-wide prefix sums instead of a barrier-separated step per 256 blocks. One row at 65,000 keys: 41 → 16 µs; at 8,300: 12.5 → 9.7 µs.

The chain each fusion replaces produces the same bytes on random inputs (`tests/hc_fusion_test.py`, also covering the one-row fusions), and the selections match a NumPy reference with and without ties (`tests/stage_test.py`).

Three alternating fresh processes per build, each after a 60-second cooldown, 65,000 IDs at 2,048-row chunks, thermal state nominal (one main run started fair):

| | Main `3f09cc2` | New |
| --- | ---: | ---: |
| First ID, median | 14.51 s | 13.74 s (−5.3%) |
| Mean chunk, chunks 2–9 | 0.432 s | 0.410 s |
| Mean chunk, the eight before the last | 0.477 s | 0.453 s |
| Peak footprint | 5.44 GiB | 5.33 GiB |

Both builds emitted the same IDs. Chunk time rises through the prompt, but under sustained load every kernel slows alike (the routed GLU from 79 to 91 ms in the late chunk), so most of the rise is clock, not position; attention and block selection add the rest.

The oMLX server's prompt evaluation on its frozen 65,536-token tool request took 12.64 s, about 0.39 s per 2,048-row chunk ([request timing](prefill-request-timing.md)); that request no longer exists here, so the per-chunk time is the comparison. Tried and not kept:

- **4,096-row chunks** (`QD_MAX_CHUNK` raised): 0.79 s per 4,096 rows against 2 × 0.405 s, with scratch nearly doubled.
- **128-row expert runs** with the 128-row staged kernels, so each expert's weights are unpacked once: the routed GLU slowed from 79 to 101 ms.
- **Prefetching expert weights two K steps ahead**: 79 → 84 ms.

The routed projections reach about 1 TFLOP/s: with about 64 rows per expert, unpacking each 64-channel weight tile costs more than its matrix work. Closing the rest of the gap to 0.39 s needs a different routed-expert kernel.

## Reproduce

See [Checking a completion](../fixed-token-generation.md#checking-a-completion) for the oMLX setup, then for example:

```sh
"$PY" tools/bench_engine.py "$MODEL" "$OUT/match" --prompt p120.ids doc8300.ids \
  --omlx-python "$OPY" --omlx-pythonpath "$OPP" [--omlx-flags=--no-context-copy] [--mode mtp]
```
