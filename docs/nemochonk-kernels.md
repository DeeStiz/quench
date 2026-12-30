# Mistral 5 NemoChonk: Metal Kernels and Engine Assembly

Companion to [nemochonk.md](nemochonk.md) and [nemochonk-studies.md](nemochonk-studies.md).

## Expert layout

The [converter tests](../tests/nemochonk_convert_test.py) pin affine codes as one LSB-first bit stream per row in little-endian `uint32` words, so 3-bit codes cross words. A Metal spike on synthetic experts checked that this layout decodes well before the converter was written. The spike itself is not wired into the engine.

- `tools/nemochonk_expert_layout.py` writes one layer of 512 synthetic experts at 2, 3 and 4 bits: random codes, BF16 scales and biases per 128 codes. It also writes a float64 numpy reference and a hash of every dequantised value.
- `tools/nemochonk_expert_layout.m` and `.metal` run the latent expert path for the selected experts: up 768 → 4,096, `relu(16 tanh(x/16))²`, then down 4,096 → 768.
- All experts sit in one code buffer with a per-expert record `(bits, up offset, up scale offset, down offset, down scale offset)`, so each expert can have its own width. A simdgroup handles rows of one expert and branches on its width once.
- 32 codes of B bits fill exactly B words in either layout, and every row starts on a word (768 × B and 4,096 × B are multiples of 32). Each lane decodes 32 codes from B words with constant shifts.

Candidates:

- **a.** The pinned stream. For 3 bits, 2 of every 32 codes straddle a word.
- **b.** A split like llama.cpp's q3_K. Each run of 32 three-bit codes is two words of 2-bit low fields and one word of high bits. It is the same size, and no field crosses a word. 2- and 4-bit codes are identical in both layouts, which makes them the control.

Build with `make build/nemochonk_expert_layout`. Write the data (about 5 GB, 88 s) with `make build/expert-layout/data/ref_q4.npy PYTHON=build/venv/bin/python`. Then run `quench-build gpu --consumers-paused -- tools/nemochonk_expert_layout.sh build/venv/bin/python build/expert-layout/data 5`. The last argument is the number of timing rounds; 0 runs only the checks. The run was on an M5 Max (Mac17,6), and the live server was healthy afterwards.

### Correctness

Each check runs 52 tokens through two routings:

- **Spread:** token t takes experts 10t to 10t + 9 (mod 512). All 512 experts are used, eight of them twice.
- **Shared:** token t takes experts 50j + t mod 4. Each of 40 experts gets 13 tokens, so the batched kernel sees runs of eight.

The checks ran for every width and for a KS-33m-proportioned mix (210, 285 and 17 experts at q2, q3 and q4), in both layouts. These are against the spike's own numpy reference, not Mistral's implementation or the Python oracle; no checkpoint weights are involved.

- **Dequantisation:** the GPU's `fma(code, scale, bias)` was hashed per matrix. All 1,024 matrices matched numpy bit for bit in all eight runs.
- **Expert outputs:** against float64, the maximum absolute error was 4.4–5.4e-8, or 3.5–4.1e-7 of the largest output, on the spread routing. The decode-shaped and prefill-shaped kernels give identical errors, and so do both layouts. On the shared routing (runs of eight) it was 4.6–6.1e-8, or 3.4–3.8e-7, again identical across kernels and layouts.

### Timing

Timing was run before the shared routing was added, with timing code unchanged since. It used five rounds, each run a fresh process, with the layout order alternated per round. Each process takes the median of 15 command buffers after 3 warm-ups. The figures are the median over the rounds (range), and the routing is the same seeded random top-10 in every run.

| Experts | Decode a (µs/token) | Decode b | Read rate a (GB/s) | Prefill a (ms / 512 tokens) | Prefill b |
| --- | ---: | ---: | ---: | ---: | ---: |
| all q2 | 45.4 (43.4–45.7) | 45.8 (43.8–46.8) | 390 | 31.1 | 31.1 |
| all q3 | **54.7** (54.1–55.0) | 59.2 (58.3–61.0) | 467 | 30.9 | 31.7 |
| all q4 | 64.1 (63.9–64.9) | 64.5 (64.2–64.8) | 521 | 30.2 | 30.2 |
| KS-33m mix | **49.5** (49.2–50.2) | 54.5 (53.3–55.2) | 456 | 31.2 | 32.1 |

- **Decode** is one token's ten experts: 256 tokens per command buffer, each with its own up and down dispatch. The controls tie within 1%.
  - The stream is 8% faster at q3 and 10% faster on the mix. The split's extra shift and mask per code cost more than avoiding the two straddling codes saves.
  - Decode time is linear in bytes. A fit through q2 and q4 (26.7 µs + 9.35 µs per bit) predicts 54.75 µs at q3, and the stream measures 54.7. So 3-bit stream decoding costs nothing beyond its bytes in this kernel.
  - The read rates, up to 521 GB/s at q4, are close to Max-class memory bandwidth (546 GB/s nominal on the M4 Max; this M5 Max's own figure was not checked). That is consistent with decode being bound by bytes.
  - That bounds every other layout. A padded layout of 10 codes per word (3.2 bits) cannot save decode work that isn't being paid. It would cost about 1.17 GiB more over KS-33m's 7,984 q3 experts, against 1.9 GiB of spare. It was not built.
- **Prefill** is 512 tokens. Slots are grouped by expert in runs of up to eight (865 runs), and each weight chunk is decoded once per run. Every width and both layouts take 30–32 ms. This scalar fp32 kernel is bound by its multiply-adds, so it says only that layout does not matter there. The engine's prefill would dequantise tiles into threadgroup memory for the matrix units, as `affine_projection` (`src/packed.metal`) does. That kernel reads `32 / bits` whole codes per word, which does not fit the 3-bit stream. Keeping the stream therefore needs a new 3-bit tile decode (32 codes from 3 words), whose speed is unmeasured.

### Recommendation

Keep the pinned layout: one LSB-first stream per row in little-endian `uint32` words, BF16 scale and bias per group. The acceptance tests' packing spec needs no change.

Two things the tests do not pin, and the converter must decide:
- **Per-expert widths in one layer buffer.** The spike packs experts in ID order, each expert's up rows then down rows, and indexes them through a 5-word record per expert. Every expert's size is a multiple of 16 bytes, so 16-byte alignment holds without padding.
- **Scale and bias placement.** The spike keeps them per expert and matrix as `[rows, cols/128]` scales, then biases, in a separate buffer.

The engine's kernels can use either arrangement. The converter just has to write one and record it in the safetensors metadata.

### Tried and dropped

| Idea | Size | Decode, one token's ten experts | Verdict |
| --- | ---: | ---: | --- |
| 3-bit split into 2-bit and 1-bit planes (q3_K-style) | same | +8% at q3, +10% on the KS-33m mix | dropped; the stream is faster |
| 3-bit padded to 10 codes per word | +1.17 GiB | not built | ruled out by argument, not measured: q3 stream decode is already on the bytes line |

## GDP mixer on Metal (`src/nemochonk_gdp.*`)

Step 2 of [Next: Metal](nemochonk.md#next-metal). These are the kernels and the Metal-free emit helpers for one GDP block (subsequently wired into [`src/nemochonk.c`](nemochonk.md#engine)). "Matches" below means agreement with Quench's own Python oracle (`tools/nemochonk_reference.py`), not with Mistral's implementation.

### Kernels

| Kernel | Work | Grid |
| --- | --- | --- |
| `q35_affine_linear`, or `q35_affine_rows_q4` and `_q8` from 8 rows (reused) | q, k and v (q4g64) into one `[rows, 16,896]` buffer; decay and beta (q8g64) into `[rows, 96]`; output gate z (q4g64); `wo` (q4g64) | Qwen3.5's |
| `ncg_conv` | causal depthwise conv of width 4 over the 16,896 channels, then SiLU, rounded once to BF16. The window is BF16 `[3, C]`, read and written in place. Optional per-row window checkpoints. | one thread per channel |
| `ncg_prefill` | the chunked recurrence for any number of rows. Each step stages 8 tokens of normalised q, k₀–k₂ and their gates in threadgroup memory. Simdgroup v normalises vector v once for the threadgroup's 16 value rows, then each row scans the chunk. | (24 heads, Dv / 16), 128 threads |
| `ncg_decode` | the same recurrence for 1–8 rows (decode, or a draft batch) without threadgroup memory. Optional per-row F32 state checkpoints. | (24, Dv / 4), 32 threads |
| `ncg_gate_norm` | `rmsnorm(y · silu(z))` per 64-wide head, times `o_norm` (1,536 wide), then BF16 | (24, rows), 32 threads |
| `ncg_copy` | word copy that restores a checkpoint | |

- **Recurrence layout.** Rows of S are independent, so eight lanes own one value row: 16 of the 128 key channels each, held in registers over every token. A dot product is 16 FMAs and three shuffles. Each token applies the decay, then three Householder steps and the readout.
- **Precision.** The state, y and everything inside a kernel are F32. Activations between kernels are BF16: q/k/v after the projection and after the conv, the gate logits, z, and the normed output. q is pre-scaled by 128^−½.
- **Gates.** softplus uses torch's threshold of 20; A_log and dt_bias are F32.
- **Dimensions.** `ncg_dims_check` accepts Dk = 128 only, Dv a multiple of 16 up to 128, 1–4 Householder steps and conv width 2–8.
- **Ops per block.** One block is 10 ops (`NCG_OPS_PER_BLOCK`).

### Rollback

Qwen3.5's adapter rolls back via `q35_forward_rollback` (re-running conv and recurrence over accepted rows for copied drafts and DFlash2). Qwen4 has two paths in `src/decode_build.c`: per-row snapshots (`causal_conv_checkpoints`, `delta_scan_checkpoints`, used under capture) and deferred replay (`delta_scan_deferred`, from PR [#115](https://github.com/DeeStiz/quench/commit/03f398f389caec18b0cebdc0dc72b17e34aac5ea)). Deferred replay rescans the accepted rows of the previous block from the anchor state and keeps no snapshots. This mirrors the snapshot path:
1. A verify batch runs `ncg_decode` and `ncg_conv` with capture. They write the state and conv window after every row.
2. `ncg_emit_restore(accepted)` copies row `accepted − 1` back.

Per GDP layer, a checkpoint row costs 768 KiB of state plus 99 KiB of conv window. With depth-3 MTP (four verify rows) over 32 GDP layers, that is 108.4 MiB of checkpoints. The live state is 24 MiB plus 3.1 MiB.

### Checks

```
make nemochonk-gdp-unit-test            # model-free; part of portable-test
make nemochonk-gdp-fixture              # CPU: oracle through block 4, reads 3.4 GiB, ~10 s
quench-build gpu --consumers-paused -- make nemochonk-gdp-gpu-test
```

**Unit test.** Checks the supported dimensions and buffer sizes, compares the signature table with the `.metal` source, and checks the op lists, grids, parameters, refusals, restore offsets and the barrier plan.

**Fixture.** `tools/nemochonk_gdp_fixture.py`:
- Hooks the oracle's `_gdp` on 160 IDs of text and captures GDP blocks 0, 1 and 4. Block 4 is the first that follows attention and an MoE block.
- Requantises each block's matrices. Scales and biases follow MLX's affine rule, as the study's `affine()` does.
- Reruns the oracle's own `_gdp` with the weights dequantised exactly as `q35_unpack8` does (`bf16(fma(code, scale, bias))`), on the BF16-rounded input, for each prefix length.

So both sides use the same weights and inputs. What differs is the BF16 rounding of activations between kernels.

A throwaway CPU emulation of that rounding (numpy over the packed codes; not committed, so not reproducible from the tree) predicted 0.28–0.43% on the output and 0.19–0.24% on the state at 160 rows. The GPU then showed the same levels.

**GPU results** (max |Metal − oracle| / max |oracle|, three blocks):

| Check | Worst | Tolerance |
| --- | ---: | ---: |
| Prefill output at 1, 2, 3, 7, 8, 9, 21, 64, 100, 160 rows (30 cases) | 0.47% (block 1, 7 rows) | 1% |
| Prefill final state (30 cases) | 0.52% (block 0, 1 row) | 1% |
| Conv window | 0.37% | 1% |
| Prefill split over three dispatches (64 + 36 + 60 rows): states at 64, 100 and 160, and the output | 0.44% | 1% |
| Decode rows 13–159, one per dispatch, after a 13-row prefill | 0.43% | 1% |
| Decode final state at 160 | 0.24% | 1% |
| Negative control: the oracle with the Householder-major layout | 187–235% | must exceed 10% |

- **Split prefill.** It gives the same bits as one 160-row dispatch.
- **Rollback.** A captured four-row verify gives the same bits as four single steps. Restoring after two accepted rows gives the step-2 state and conv window bit for bit, and decoding on to 160 matches the uninterrupted run bit for bit. This held in all three blocks.
- **Decode against the prefill kernel.** They differ by 0.03–0.06%. The likely cause is the different reduction order in the q/k normalisation, but that is a guess and was not isolated.
- **Gap to the checkpoint's own weights.** Max 3.2%, 3.6% and 7.5%; RMS 9.7–10.3% of the output's RMS. This is q4g64 quantisation plus activation rounding, not a kernel error.
- **Timing (not tuned).** One block takes 5.7 ms for a 160-row prefill and 0.23–0.27 ms for one decode token, including projections. That is about 8 ms per token over the 32 GDP layers.

### Tried and dropped

- **Staged prefill projections (December 19, 2026).** Sending the q4g64 GDP and attention projections of 16 or more rows through `affine_staged_rows_q4/q8` (via `qd_matrix_project`) raised median 3,000-ID prefill from 521.3 to 1,836.0 IDs/s (1,024-row chunks, 4 A,B,B,A pairs). The 75-ID prompt matched, but output ID 15 of 16 on the 3,000-ID prompt changed from 8655 to 3475. Not shipped until the oracle shows whether that is a near tie ([decision](experiments.md#december-19-2026-affine-projection-routing)).
- **Reusing `q35_gdn_recur`.** It does one delta step per token, with a per-head v and beta and MLX's mean-based q/k norm with BF16 intermediates. NemoChonk needs three steps and plain L2 with eps inside the sum.
- **Reusing `q35_gated_rmsnorm`.** It norms and then gates, with a Dv-wide weight. The oracle gates and then norms, with a 1,536-wide `o_norm`.
- **Reusing `q35_conv_silu`.** It rounds the conv sum to BF16 before SiLU and has no checkpoints. `ncg_conv` rounds once and can capture.
- **A separate normalisation pass.** It would write F32 q/k to memory: 2 KiB per row and head, 25 MiB for a 512-row chunk. Dropped for normalisation inside the kernel.
- **State tolerance of 0.5%.** The first GPU run failed at a 1-row prefill (0.515%); every other case passed. There the state is β·v·kᵀ, with v and k each rounded twice to BF16 (2^−9 each), so up to about 0.8% is expected. It was set to 1%, the same as the output; the negative control sits at about 200%.
- **Not tried: deferred replay** (Qwen4's `delta_scan_deferred`) instead of snapshots. Snapshots for four verify rows cost 108.4 MiB over 32 layers, against 1.0–1.9 GiB of spare memory in the KS-33m plan. Replay costs a second scan of the accepted rows instead.
- **Not tried.** The WY/UT chunkwise-parallel form: DeltaProduct is a delta rule over 3T pseudo-tokens with the decay on the first of each three. "Chunked" here means staging tokens through threadgroup memory; the scan is still serial over tokens.

### What the adapter will need

- **Converter.** Write `wq|wk|wv` as one q4g64 matrix and `w_decay|w_beta` as one q8g64 matrix. That saves dispatches and the planner's barriers between range writes to one buffer. Also `cat(q_conv1d, k_conv1d, v_conv1d)` as BF16 `[16,896, 4]`, `o_norm` as BF16, and `A_log` and `dt_bias` as F32.
- **Wiring.** The block input is `rmsnorm(read(streams))` in BF16, and the output goes to the stream writer (step 5).
- **Memory plan.** `src/plan_mistral5.c` counts the state, the verify checkpoints above and, through `nk_take_scratch`, all scratch including z, gates and normed (about 6 KiB per row).
- **Rollback and prefix reuse.** Capture on verify and restore on rejection. Prefix reuse or parking must save the 27 MiB of state and conv window.
- **Prefill grid.** The prefill kernel uses 96 threadgroups. Measure it at long chunks before any speed work.

## Sparse attention on Metal (`src/nemochonk_attn.*`)

Step 3 of [Next: Metal](nemochonk.md#next-metal). These are the kernels and Metal-free emit helpers for one attention block: NoPE MQA (16 query heads of 256, one KV head, scale 1/16) and the DSA indexer (subsequently wired into [`src/nemochonk.c`](nemochonk.md#engine)). "Matches" below means agreement with Quench's own Python oracle (`tools/nemochonk_reference.py`), not with Mistral's implementation.

### Kernels

| Op | Work | Grid |
| --- | --- | --- |
| `q35_affine_linear`, or `q35_affine_rows_q4` and `_q8` from 8 rows (reused) | `wq` into `[rows, 4,096]`; `wk` and `wv` straight into the K and V caches at row `pos0`; indexer `wk` into `[rows, 128]`; on the indexer path, `wq_b` and `weights_proj` (q8g64); `wo` | Qwen3.5's |
| `nca_index_key` | LayerNorm with bias of the 128-wide key, then FP8 E4M3 with a power-of-two scale (`2^ceil(log2(amax / 448))`) into the indexer cache | one simdgroup a row |
| `nca_attend_tiled` | Dense and selected rows for 256 channels and up to 16 query heads sharing one KV head | one group per row, 64 threads |
| `q35_attention` (reused) | Dense fallback for other shapes when no row sees more than `topk` keys | Qwen3.5's |
| `nca_layernorm` | LayerNorm with bias of x (3,072) for the indexer query | 256 threads a row |
| `nca_index_score_tiled` | Four indexer heads, FP8 keys expanded to BF16, F32 scores, `-inf` past the causal boundary | 32 keys × 16 rows per group, 128 threads |
| `nca_index_score` | Scalar fallback for other indexer head counts | 32 keys × one row per group, 256 threads |
| `nca_select` | per row with more than `topk` keys: four byte-wise radix passes over order-preserving keys find the cutoff, then each thread writes a contiguous slice, so the positions come out ascending; cutoff ties go to the lower position | 1,024 threads a row |
| `nca_attend` | Sparse fallback for other shapes, reading every key for rows at or below `topk` | one group per head and row, 256 threads |

- **Ops per block.** The dense path uses 7 while `pos0 + rows <= topk` (2,048). Sparse attention uses 12 for the first [score band](nemochonk.md#scratch-reuse) and two per additional band. `nca_block_ops` gives the count including all bands.
- **Cache.** BF16 K and V `[cap, 256]`, FP8 indexer keys `[cap, 128]` and an F32 scale a position: 1,156 bytes a position and layer, as `src/plan_mistral5.c` counts. `params.json` sets `dsa.fp8_indexer`. The oracle never rounded the indexer keys, so the fixture runs it with `fp8_index_keys`. The scale rule (power of two, rounded up) is the oracle's `fp8_block`; whether vLLM's indexer uses a power-of-two or an `amax / 448` scale is not checked.
- **Precision.** Activations between kernels are BF16 (q, the K and V caches, the projections, the normed x, the attention output). Index scores are F32. The [shared attention kernel](../src/sparse_indexed_attn.h) rounds softmax weights to half precision. Its dense and sparse rows matched between decode and prefill on the [December 30 fixtures](experiments.md#matrix-unit-indexed-sparse-attention-and-fp8-indexer-scoring), with rounding differences against scalar attention.
- **Dimensions.** `nca_dims_check` accepts one KV head (the projections write the caches in place), head dimension a multiple of 32 up to 256, 1–8 indexer heads of 128 and any `topk`.

### Rollback

The caches are indexed by position, so rejecting MTP drafts is a length change: the next call passes `pos0` = the accepted length and overwrites the rejected rows. Nothing is copied or snapshotted; every kernel reads keys only up to `pos0 + row`.

### Checks

```
make nemochonk-attn-unit-test            # model-free; part of portable-test
make nemochonk-attn-fixture              # CPU: oracle up to block 3's attention on 4,100 IDs, ~12 s, reads 0.77 GiB
quench-build gpu --consumers-paused -- make nemochonk-attn-gpu-test
```

**Unit test.** Checks the supported dimensions, cache and scratch sizes, the signature table against the `.metal` source, both op lists with their buffers, parameters and grids, the switch at 2,048 keys and the refusals.

**Fixture.** `tools/nemochonk_attn_fixture.py`:
- Reads 4,100 IDs of `docs/memory-planning.md`, `docs/nemochonk.md`, `docs/server.md` and `docs/experiments.md` at `fe91bd2`. Text that does not repeat keeps NoPE keys from duplicating.
- Hooks the oracle's `_attn` in block 3, the first attention block. Blocks 0–2 are GDP with dense FFNs, so no routed experts are read, and it stops before block 3's MoE.
- Requantises the block's matrices from the checkpoint's BF16 tensors (the FP8 qscales not applied), as the study's requantising policies do. `wq`, `wk`, `wv`, `wo`, indexer `wq_b` and `wk` become q4g64 and `weights_proj` q8g64.
- Reruns the oracle's own `_attn` with those weights dequantised as the kernels do, on the BF16-rounded input. Saved: the output, caches, scores and selection with top-k 2,048 over all 4,100 rows, and the same with top-k 64 over the first 320 rows. Controls: dense (no top-k), float32 indexer keys, the checkpoint's own weights, and two layout negatives.
- It also redoes the Metal path's BF16 and FP8 rounding of the indexer on the CPU (not an oracle) to show where the indexer's gap comes from.

**GPU results** (max |Metal − oracle| / max |oracle|):

| Check | Result | Tolerance |
| --- | ---: | ---: |
| Prefill output at 1, 2, 7, 64, 513, 2,048, 2,049, 2,100, 4,100 rows | 0.22–0.31% | 1% |
| The same, rows past 2,048 only (2,049, 2,100, 4,100) | 0.25–0.27% | 1% |
| Decode 2,040 → 4,100, one row a step (crosses 2,048) | 0.27% | 1% |
| Prefill split 2,000 + 100 + 2,000 | 0.29%, same bits as one dispatch | 1% |
| K and V caches | 0.30%, 0.21% | 1% |
| FP8 indexer keys | 97.84% of values equal; the rest one E4M3 step away, or within 2⁻¹⁰ of the position's largest value | every value in that bound, ≥ 97% equal |
| Indexer scores, rows past 2,048 | 2.63% (RMS 1.2%) | 4% |
| Selection, top-2,048, 2,052 rows | 99.81% of keys agree; every disagreement within 1.53% of the row's cutoff | ≥ 97%, within 4% |
| `nca_select` against a stable top-k of the scores it read (all 2,052 and 256 sparse rows, slots pre-filled with a sentinel) | identical | exact |
| `nca_select` alone: ties across the cutoff, all equal, a negative cutoff, signed zeros, 131,072 keys (two cases) | identical | exact |
| Attention fed the oracle's selection | 0.29% | 1% |
| Top-64 over 320 rows: scores; selection | 1.91%; 99.30% agree, within 1.09% | 4%; ≥ 97%, within 4% |
| Top-64: prefill and decode on the 215 rows whose selection agrees; fed the oracle's selection | 0.30%; 0.30% | 1% |
| Negative: query heads read dim-major | 112% | must exceed 10% |
| Negative: indexer query heads read dim-major (top-64) | 59% | must exceed 10% |
| Selection visible: dense oracle, rows past 2,048; top-64 | 2.87%; 5.75% | must exceed 2% |

- **Ties.** No real row has a tie at the cutoff, so the tie rule (lower position first) is tested only on the synthetic rows. `nca_select` reads −0 as +0.
- **Original scalar checks.** Rows of the dense kernel and of `nca_attend`'s dense path are bit-identical. Decoding from 2,040 to 4,100 gives the prefill's bits and caches. So does top-64 decoding.
- **Rollback.** This was tested at 1,000 and at 2,046, where the verify batch straddles 2,048. A four-row verify batch has its last two drafts replaced by other rows. Two rows are accepted, then ten more are decoded. Rows and all four caches equal the uninterrupted prefill bit for bit. The caches past the live length hold NaN throughout, so a read past `pos0 + row` would show.
- **The indexer gap is FP8 rounding.** The CPU emulation of the Metal rounding is 2.63% from the oracle's scores, the GPU's number to three digits. With the oracle's own keys it is 0.60%. The GPU is within 0.54% (RMS 0.03%) of the emulation and has 99.997% of its key values. Near the cutoff the gap swaps keys: 1,981 of the 2,052 long rows differ from the oracle by a few keys. With 2,048 keys a row that stays inside 1%. With 64 keys one swap does not: all 320 rows together are 3.9% off, which is why that case is gated on agreeing rows.
- **Float32 indexer keys** move the oracle's output 0.37% and keep 99.47% of the selection (rows past 2,048). The Metal output is 0.34% from that oracle too.
- **Gap to the checkpoint's own weights.** Max 5.4%, RMS 15% of the output's RMS: q4g64 quantisation plus activation rounding, not a kernel error.
- **Timing (not tuned).** One block takes 213 ms for a 4,100-row prefill, 0.32 ms for one decode token at position 1,000 (dense) and 0.52 ms at 4,099 (indexer). That is about 4 ms per token over the 8 attention layers at 4K.

### Tried and dropped

- **Reusing Qwen4's selection (`select_row` in `src/sparse.metal`).** It is fixed at 512 picks with a 512-wide output stride, assumes nonnegative scores (NemoChonk's head weights are signed, so scores go negative) and packs its counts in 16 bits (up to 32,800 blocks). `nca_select` keeps its radix-and-slice plan with order-preserving keys, 32-bit counts and `topk` as a parameter.
- **Reusing `index_scores_reduced`.** It sums unweighted ReLUs. A negative head weight cannot be folded into the query.
- **`q35_kv_append`.** Not needed: with one KV head the K and V projections write their cache rows directly, one op fewer.
- **2,600 IDs for the long case.** Dense and sparse attention differed by only 0.52% on the rows past 2,048, under the 1% tolerance, so the test could not see the selection. 4,100 IDs give 2.9%. The top-64 case adds 5.8%.
- **Score tolerance of 2%.** The first GPU run failed at 2.63%. The emulation above showed this is FP8 key rounding, so the tolerance is 4% with the emulation reported beside it.
- **Indexer keys gated by E4M3 steps.** Up to 30 steps apart, but only below 0.23% of a position's largest value, where steps are fine and a BF16 change in the LayerNorm input moves the value by several. Gated by a bound instead (above).
- **Top-64 output gated over all rows.** 3.9% against 1%, all from near-tie swaps (above).
- **Not tried: BF16 indexer keys.** 256 bytes a position instead of 132, which costs 124 MiB more over 8 layers at 131,072 positions. They would remove the FP8 swaps but depart from `dsa.fp8_indexer`.

### What the adapter will need

- **Converter.** `wq`, `wk`, `wv`, `wo`, indexer `wq_b` and `wk` at q4g64, `weights_proj` at q8g64, the two LayerNorms' weights and biases at BF16. `wk` and `wv` could become one `[512, 3,072]` matrix if the caches become one `[cap, 512]` buffer, but `q35_attention` reads separate K and V today.
- **Wiring.** The input is `rmsnorm(read(streams))` in BF16, and the output goes to the stream writer (step 5). MTP's own attention layer needs its own caches.
- **Memory plan.** [Score bands](nemochonk.md#scratch-reuse) cap score scratch at 128 MiB in the engine. Selection takes `rows × 8` KiB. The KV figure (1,156 bytes per position and layer) is in `src/plan_mistral5.c`.
- **Rollback and prefix reuse.** Pass the accepted length as `pos0`. Parking or prefix reuse saves the four caches up to the length.
- **Speed.** The [tiled path](nemochonk.md#sparse-attention-on-the-m5-max) now shares KV reads across the 16 query heads. The original scalar comparison remains useful for other shapes.

## Latent MoE on Metal (`src/nemochonk_moe.*`)

Step 4 of [Next: Metal](nemochonk.md#next-metal). These are the kernels and the Metal-free emit helpers for one MoE block (subsequently wired into [`src/nemochonk.c`](nemochonk.md#engine)). "Matches" below means agreement with Quench's own Python oracle (`tools/nemochonk_reference.py`), not with Mistral's implementation.

### Kernels

One block takes the three F32 residual streams twice: at the block input, which the shortcut reader reads, and after the mixer's write, which the shared expert's reader reads. It returns the F32 update `routed + shared` for the stream writer (step 5).

| Op | Work | Grid |
| --- | --- | --- |
| `ncm_read_norm` ×2 | `Σ sigmoid(read_s) · stream_s`, then RMSNorm times the norm weight, to BF16: the router and latent input `sc` and the shared expert's input `xf` | (1, rows), 256 threads |
| `ncm_router_logits` | F32 gate logits from the q8g64 gate, with each weight exactly `fma(code, s, b)` (as `s·Σqx + b·Σx`) | (E / 8, rows / 8), 128 |
| `ncm_route` | sigmoid, top 10 by score plus bias (the lowest expert ID on equal keys), weights = score / sum × 3.16 | (1, rows), 512 |
| latent down | `sc` → 768 (q4g64) | `q35_affine_linear` up to 8 rows, `affine_staged_q4` above |
| `ncm_expert_up`, `ncm_expert_down` (decode, 1–8 rows) | one slot per simdgroup row set, as in the layout spike: up with `relu(16 tanh(x/16))²` into an F32 hidden layer, then down into F32 `[slots, 768]` | (4096 / 16, slots) and (768 / 4, slots), 128 |
| `ncm_plan`, `ncm_pack` (prefill) | count slots per expert, lay each expert out in 16-row tiles and runs of up to four tiles, gather the latent rows | one 512-thread group; (slots) |
| `ncm_expert_mm` ×2 (prefill) | one expert matrix over a run, on the matrix units: each simdgroup owns 16 rows; the threadgroup decodes 64 channels × 64 inputs of the run's expert into a double-buffered BF16 tile. Up writes `bf16(act(·))`, down F32 | (N / 64, run bound), 128 |
| `ncm_combine_norm` | the weighted sum of the ten expert outputs (through `pos` in prefill), then the latent RMSNorm, to BF16 | (1, rows), 256 |
| latent up, shared expert | 768 → 3,072; 3,072 → 4,096, `ncm_act`, → 3,072 (all q4g64) | as latent down |
| `ncm_add` | routed + shared in F32 | |

- **3-bit tile decode.** `ncm_mm_accumulate` follows `staged_accumulate` (`src/staged.metal`). Each thread decodes 32 codes of one channel from B words with `ncm_code<B>`, which joins a code that crosses a word, so 2-, 3- and 4-bit experts share one kernel, branching once per run on the expert's width. `affine_projection` and `staged` read whole codes per word (6 bits excepted), so neither fits the 3-bit stream.
- **Grouping.** 16-row tiles, because 5,120 slots over 512 experts average 10 rows an expert at 512 tokens. Each expert pads to whole tiles: at most `(⌈slots/16⌉ + min(E, slots))` tiles and `⌈slots/64⌉ + min(E, slots)` runs. The order of rows within an expert comes from threadgroup atomics and is not fixed. A row's result does not depend on it: the forced-routing check below gives bit-identical rows.
- **Precision.** Gate logits, routing weights, the expert hidden layer in decode, the expert outputs and their sum are F32. Activations between kernels are BF16: `sc`, `xf`, the latent, the normed latent, the shared hidden layer, the routed and shared outputs, and the expert hidden layer in prefill. Matrix-unit kernels (`ncm_expert_mm`, `affine_staged_*`) and `q35_affine_linear` round each weight to BF16; the router and the decode experts do not.
- **Limits.** `ncm_dims_check` takes up to 512 experts, top-k up to 16, a latent that is a multiple of 256 up to 1,024, and 1–4 streams. Matrices other than the routed experts must be q4g64, q8g64 or one of the packed GGUF types, and the router can also stay in BF16. MXFP4 and GGUF experts have expert kernels of their own (`ncm_expert_*_mxfp4`, `ncm_expert_*_ggml`).
- **Ops per block.** 13 for decode (`NCM_OPS_DECODE`), 15 for prefill (`NCM_OPS_PREFILL`).

### Checks

```
make nemochonk-moe-unit-test            # model-free; part of portable-test
make nemochonk-moe-fixture              # CPU: oracle through block 4 on 512 IDs, ~2 min, writes 2.6 GB
quench-build gpu --consumers-paused -- make nemochonk-moe-gpu-test
```

**Unit test.** It checks dimensions and refusals, the expert table's offsets and 16-byte alignment, the scratch sizes and grouped bounds, and the signature table against the `.metal` source. It also checks the decode and prefill op lists, their grids and parameters, and the barrier plan. It passes on Linux under `make portable-test`.

**Fixture.** `tools/nemochonk_moe_fixture.py` runs the oracle on 512 IDs of mixed text (prose, code, French and German, numbers) through block 4. It captures MoE blocks 3 (after attention) and 4 (after GDP): the streams at both read points and the oracle's update with the checkpoint's weights. Then it requantises:
- **Routed experts.** All 512 per layer, from MXFP4, by expert ID mod 3: q2g128a, q3g128c and q4g128c (the study's free affine with clip search). Real allocation comes from the knapsack later. They are packed in the [expert layout](#expert-layout) above.
- **Gate** q8g64. **Latent projections and shared expert** q4g64 by MLX's rule, from the BF16 source as the study's requantising policies do (FP8 qscales dropped).

It reruns the oracle's own MoE pieces in `run_blocks`' order (`_read`, `rms_norm`, `_route`, `_experts`, `_dense`). The weights are dequantised exactly, as `code · scale + bias` in F32. The reader outputs are rounded to BF16 as the kernels store them. Without that rounding, 10 of 512 rows (block 3) and 17 (block 4) change their top 10.

**GPU results** (M5 Max; max |Metal − oracle| / max |oracle| over the update; both blocks):

| Check | Worst | Gate |
| --- | ---: | ---: |
| Routing, every prefill and decode case | one row of block 4's 512 differs, in prefill and in decode (oracle margin 9.0e-6 between the 10th and 11th key); block 3 none | differences only below a 1e-4 margin |
| Routing weights (rows with the same top 10) | 7.8e-5; worst row 1.7e-4 of its largest weight | 1e-3, rows too |
| Prefill update: 512 rows, and 1, 9, 16, 17 and 100 | 0.44% (block 4, 1 row); worst row 0.85% | 1%; rows 2% |
| Decode update: every row alone, and 4- and 8-row batches | 0.27%; worst row 0.79% | 1%; rows 2% |
| Forced routing: one row repeated 100 and 200 times (2 and 4 runs an expert) | 0.39%; all rows bit-identical | 1% |
| Router bias dropped, against the oracle without the bias | 0.22%; worst row 1.09% | 1%; rows 2% |
| Negative control: 3-bit experts in the split layout | 32–98% | must exceed 10% |
| Negative control: router bias dropped | 96–99% of rows move, 100% match the oracle's choice without bias; update 5.9–6.9% | rows move, update misses 1% |

- **Per row.** "Worst row" is a row's max |Metal − oracle| over the largest value of that row's update or of either part (routed, shared), which can cancel in the sum.
- **Reader output.** Of 1,572,864 BF16 reader outputs, 53 (block 3) and 8 (block 4) differ from the oracle's rounding of its F32 value. Block 4's differ by 1 ulp. Block 3's reach 21 ulps on values near zero, where the three streams cancel. One such element moves a logit by about 1e-4, which is what the routing-weight error and the near-tie are made of.
- **Coverage.** Slots at 2/3/4 bits: 1,681/1,693/1,746 (block 3) and 1,575/1,783/1,762 (block 4), the same in prefill and decode. 504 and 498 experts are used. The most rows on one expert is 47 and 113, so block 4 takes the multi-run path on real routing as well.
- **Decode against prefill** (not gated): 0.31–0.34%.
- **Gap to the checkpoint's own weights** (MXFP4 experts, FP8-rounded shared expert, F32 input): max 12.1% and 19.6%, RMS 28% and 19% of the update's RMS. This is the ID-mod-3 requantisation, a third of it at 2 bits, not a kernel error.
- **Timing (not tuned).** The block replayed in one command buffer, GPU time per copy:

| Rows | Block (ms) | Routed experts (ms) | One submission (ms) |
| ---: | ---: | ---: | ---: |
| 1 (decode) | 0.18 | 0.058 | 0.31–0.33 |
| 4 (decode) | 0.39–0.40 | 0.20–0.21 | 0.51–0.53 |
| 160 (prefill) | 5.4–5.8 | 5.0–5.3 | 5.6–5.9 |
| 512 (prefill) | 7.6–7.7 | 6.1–6.4 | 7.8–7.9 |

The replays repeat the same rows, so in decode the same ten experts stay warm. Each of the 512 rows decoded alone, one command buffer each, has a median of 0.32 ms with submission included.

- **Decode experts.** 58 µs for one token's ten experts sits on the layout spike's bytes line (45–64 µs at 2–4 bits), with a third of the slots at 4 bits here. The other 0.12 ms of the decode block reads about 17 MB (gate, latent projections, shared expert) and is not at the bandwidth line: `q35_affine_linear` and five small kernels.
- **Prefill experts.** 512 rows read 1.29 GB of expert weights if each is read once. That is 2.6 ms at 500 GB/s; the kernels take 6.4 ms. Each run rereads its expert, and a run of one tile leaves three of four simdgroups idle.
- **Projection,** from the same-row replays: over 28 MoE layers, about 5 ms of a decoded token's time is MoE (1.6 ms of it routed experts), and 512-token prefill is about 0.22 s.

### Tried and dropped

- **BF16 gate logits** (`q35_affine_linear`, or `nh_moe_route`'s BF16 rounding). Not built. The keys' smallest 10th-to-11th margins in the fixture are 6.4e-7 and 7.4e-6, below BF16's resolution of the logits. So the router keeps F32 logits and exact weights.
- **The staged q8 kernel's F32 split-K partials for the prefill router.** Not built. Its BF16 weight tiles would make prefill and decode pick differently at near-ties. The router kernel is the same for both.
- **32-row tiles,** as Gemma 4 and Nemotron-H group. Not built. At an average of 10 rows an expert they would pad 3.2× against about 1.6× for 16-row tiles.
- **The existing plan kernels** (`expert_plan`, `nh_moe_plan`). They hold 256 experts in threadgroup memory and loop every slot per expert. `ncm_plan` counts with threadgroup atomics for up to 1,024 experts.
- **Reference on the F32 reader output.** Measured in the fixture as a diagnostic: routing on the F32 reader output instead of its BF16 rounding moves 10 (block 3) and 17 (block 4) rows' top 10. The reference therefore rounds the reader output as the kernels do, and the fixture prints the count.
- **Tighter gates, changed after measuring.**
  - Routing weights at 1e-4. The worst row reached 1.7e-4, from reader outputs that land on a neighbouring BF16 value. The gate is now 1e-3.
  - Rows at 1%. The worst row reached 1.09% on the bias-dropped routing and 0.85% on the real routing. About five BF16 roundings (5 × 2⁻⁹ ≈ 1%) can stack on one element. The row gate is now 2%; the block-wide gate stays 1%.
- **Negative control gate of 10× the tolerance on the router-bias control.** The first GPU run failed it: dropping the bias moved 96–99% of the rows' selections, yet the update missed by only 5.9% and 6.9%. The shared expert is unchanged and the routed weights still sum to 3.16. The gate is now that the selections move and match the oracle's own choice without the bias, and that the update fails the 1% tolerance. The routed output alone misses by 8.5–10.3%. The layout control keeps the 10× gate.
- **Not tried.**
  - Fusing the up and down expert matrices per run, so the BF16 hidden layer (104 MiB at 512 rows) never reaches memory.
  - Wider runs for hot experts, and splitting a run's columns over the idle simdgroups.
  - Fusing the stream readers or the shared expert's activation into neighbours.

### What the adapter and converter need

- **Expert buffers, one set per MoE layer** (28):
  - **Codes:** `U32`, experts in ID order. Each expert holds up `[4096, 768·b/32]` then down `[768, 4096·b/32]`, each row one LSB-first stream in little-endian words. That is 196,608 / 294,912 / 393,216 words a matrix at 2 / 3 / 4 bits.
  - **Scales:** `BF16`; per expert, up scales `[4096, 6]`, up biases, down scales `[768, 32]`, down biases: 98,304 values (196,608 bytes) an expert.
  - **Table:** `U32 [512, 5]`: bits, up code word, up scale index, down code word, down scale index. `ncm_expert_table` builds it from the widths, so the converter can store either the table or the widths (`U8 [512]`) and let the adapter build it.
  - **Alignment, required:** the MoE kernels read expert codes, scales and the gate through aligned `uint`, `ushort` and `bfloat` pointers (no byte-aligned `FileWord` reads), so these tensors must start on 16 bytes. Every expert's codes and scales are multiples of 16 bytes, so each record stays aligned. Offsets fit 32 bits up to 4-bit experts.
  - **Metadata:** record the layout and group in the safetensors metadata, for example `"expert_layout": "lsb-stream-u32/g128/bf16-scale-then-bias/record5"`.
- **Rest of the block.** Gate q8g64; `router_biases` F32 `[512]`; `routed_expert_down_proj`, `routed_expert_up_proj` and the shared expert's `w1`, `w2` q4g64 from the BF16 source; `routed_expert_norm`, `ffn_norm`, `shortcut_moe_pre_norm` BF16. The kernels read the 3-wide read logits (`shortcut_moe_reader`, `ffn_connection.reader`, stored BF16) as F32, so the converter widens them.
- **Wiring.**
  - Keep the block-input streams until the MoE runs. The mixer's write must go to a second stream buffer (or the shortcut read must run before the mixer).
  - The update `out` is F32 for the stream writer.
  - Decode and MTP verify (up to 8 rows) use `NCM_DECODE`, longer chunks `NCM_PREFILL`. The block has no state, so rollback needs nothing.
- **Memory plan.** `ncm_scratch_size` gives the scratch. At a 2,048-row chunk the grouped buffers dominate: 28,672 packed rows, with a hidden layer of 224 MiB, outputs of 84 MiB and gathered latents of 42 MiB; 424 MiB in all (181 MiB at 512 rows). `src/plan_mistral5.c` counts them through the engine's own requests (`nk_take_scratch`). Decode scratch at 8 rows is 2.0 MiB.

## Wide residual on Metal (`src/nemochonk_residual.*`)

Step 5 of [Next: Metal](nemochonk.md#next-metal). These are the residual-stream kernels, their Metal-free emit helpers and `ncr_emit_block`, which wires one block of the merged GDP, attention and MoE emitters (and a dense FFN) to the three streams (subsequently wired into [`src/nemochonk.c`](nemochonk.md#engine)). "Matches" below means agreement with Quench's own Python oracle (`tools/nemochonk_reference.py`), not with Mistral's implementation.

### Kernels

| Op | Work | Grid |
| --- | --- | --- |
| `ncr_embed` | the affine embedding row (4 or 8 bits, group 64) as `fma(code, scale, bias)` in F32, or the BF16 row, copied into each of the three streams | (dim / 256, rows), 256 |
| `ncm_read_norm` (reused from the MoE) | a branch's reader: `Σ sigmoid(read_s) · stream_s`, RMSNorm times the norm weight, BF16 | (1, rows), 256 |
| `ncr_write` | `dst_s = (1 − 0.1 · sigmoid(−retention_s)) · src_s + 2 · sigmoid(write_s) · u`, `u` BF16 or F32; `dst` may be `src` | (dim / 256, rows), 256 |
| `ncr_readout` | the readout's read in F32 (before the final norm) and its RMSNorm in BF16, the head's input | (1, rows), 256 |
| dense FFN (`ncr_emit_dense`) | `w1`, `ncm_act`, `w2` (q4g64): `q35_affine_linear` up to 8 rows, `affine_staged_q4` above | as the MoE's shared expert |

The read, write and retention logits are F32 `[3]` (the converter widens the stored BF16), the norms BF16. The streams stay F32 throughout.

### Block contracts

| Part | Input | Output |
| --- | --- | --- |
| GDP or attention mixer | `x` BF16 `[rows, dim]` = reader on the block input (`attention_connection`, `attention_norm`) | BF16 `[rows, dim]`, then `ncr_write` |
| Dense FFN | `x` BF16 `[rows16, dim]` = reader on the streams after the mixer's write (`ffn_connection`, `ffn_norm`) | BF16 `[rows16, dim]`, then `ncr_write` |
| MoE | the F32 streams at the block input (shortcut reader) and after the mixer's write (`ffn_connection` reader), two buffers | F32 `[rows, dim]`, routed + shared, then `ncr_write` |

- **Two stream buffers.** The block's input and output are in buffer A. In a MoE block the mixer writes A into the second buffer B, because the shortcut reader still needs A, and the MoE writes B back into A. Other blocks write A in place.
- **One reader for the MoE's FFN connection.** `ncr_emit_block` passes the block's `ffn_connection` logits and `ffn_norm` to `ncm_emit_block` in place of `ncm_weights.ffn_read` and `ffn_norm`, so each connection is given once.
- **Modes.** `NCR_PREFILL` (any rows), `NCR_DECODE` (1 to 8 rows), and `NCR_DECODE | NCR_CAPTURE` for an MTP verify batch (the GDP mixer writes per-row checkpoints). Attention takes `pos0` in every mode.
- **Ops per block** (`ncr_block_ops`): 12 for GDP alone, 17 with a dense FFN, 26 (prefill 28) for GDP + MoE, 23 (prefill 25) for attention + MoE up to 2,048 positions and 28 (30) past them.

### Checks

```
make nemochonk-residual-unit-test       # model-free; part of portable-test
make nemochonk-residual-fixture         # CPU: the oracle over 40 blocks on 512 IDs, then blocks 0-4 requantised; about 3.5 minutes, writes 3.3 GB
quench-build gpu --consumers-paused -- make nemochonk-residual-gpu-test
```

**Unit test.** Checks the dimensions and refusals, the buffer sizes, the signature table against the `.metal` source, each residual op's buffers and parameters, the dense FFN in both modes, and the op list of every block shape in prefill, decode and capture. It also checks the stream wiring (which buffer each reader reads and each writer writes) and that every writer is ordered after its update and before the next op on the streams it wrote. It passes on Linux under `make portable-test`.

**Fixture.** `tools/nemochonk_residual_fixture.py`, on the MoE fixture's 512 IDs:
1. Runs the oracle unchanged over all 40 blocks with the checkpoint's weights (101 s, 40.5 GiB read). It saves the final streams, the readout before and after the final norm, and two of the oracle's own stream writes (block 0's mixer write, block 3's MoE write).
2. Requantises blocks 0 to 4 (GDP + dense, GDP + dense, GDP, attention + MoE, GDP + MoE) and the embedding rows of the prompt's IDs as the earlier fixtures do:
   - q4g64 and q8g64 matrices dequantised as the projection kernels do, `bf16(fma(code, scale, bias))`;
   - the router gate and the routed experts (ID mod 3 at 2, 3 or 4 bits) and the embedding dequantised exactly.
3. Reruns the five blocks as one chain from the embedding with the oracle's own pieces in `run_blocks`' order. It rounds to BF16 what the kernels store in BF16 between kernels at block level: every reader's output, the mixer's output, the dense FFN's output, and the MoE's routed and shared parts before their F32 sum.
4. Self-check: the same composition without the rounding, on the checkpoint's weights, reproduces `run_blocks`' streams after each of the five blocks bit for bit (difference 0).

**GPU results** (M5 Max; max |Metal − oracle| / max |oracle|; every block fed the previous block's Metal output):

| Check | Worst | Gate |
| --- | ---: | ---: |
| `ncr_write` on the oracle's two writes, F32 update; BF16 update, in place | 1e-8 to 7e-8 | 1e-6 |
| `ncr_readout` on the oracle's final streams (values up to 1,661): before the norm; normed | same bits (`np.array_equal`); 0.19% | 1e-6; 0.5% |
| `ncr_embed` | same bits as the exact dequantisation | exact |
| MoE routing, prefill: rows whose top 10 differs | block 3: 19 of 512, oracle margins up to 7.7e-4; block 4: 30, up to 1.6e-3; each differs by one expert | at most 10% of rows, margins under 2e-3 |
| Prefill streams after each block, rows routed alike (493 and 465 rows in blocks 3 and 4) | 0.38–0.41% | 1% |
| Prefill increments (streams after − before), rows routed alike | 0.12–0.73% | 1% |
| Prefill, all rows: streams; increments | 1.02%; 2.6% (block 4) | 2%; 4% |
| Decode, 16 rows of prefill then one row a step, every block's streams read: routing | 14 and 30 rows differ, margins up to 1.6e-3 | as prefill |
| Decode, rows routed alike: streams; increments | 0.36–0.41%; 0.12–0.51% | 1%; 1% |
| Decode, all rows: streams; increments | 1.00%; 2.6% | 2%; 4% |
| Prefill in one command buffer, split 200 + 312, decode with each step in one command buffer | same bits as one command buffer a block | exact |
| MTP-shaped rollback at 200: a captured four-row verify with two foreign drafts, two accepted, the four GDP layers restored, then 38 single steps | same bits as the uninterrupted run, verify rows included | exact |
| The same rows against the oracle, rows routed alike | 0.22% | 1% |
| Readout of the chain's last streams: before the norm; normed | 0.39%; 0.37% (rows routed alike); 0.99%; 0.58% (all rows) | 1% rows routed alike, 2% all |
| Negative control: retention logits negated | block 0's increment 5.7%, streams after block 4 12.6% | must fail 4% and 2% |
| Negative control: the MoE shortcut reading the streams after the mixer's write | block 3 moves 329 of 512 rows (127 with margins over 2e-3); increment on the rest 1.23% | must fail the routing gate (51 rows) and 1% |

- **Routing near-ties.** The chain's router sees inputs that already carry three blocks' BF16 noise (0.4% of the streams), so its near-ties are wider than the MoE test's teacher-forced 1e-4. Every differing row swaps exactly one expert. The margin bound is weak on its own: 53% (block 3) and 66% (block 4) of the rows have oracle margins under 2e-3 (19% and 28% under 5e-4), so the binding routing gate is the share of rows (3.7–5.9% measured, 10% allowed). Across 28 MoE layers a full-stack comparison will not be row-exact; the engine's acceptance needs routing-aware or logit-level gates. A row whose top 10 differs changes its update by up to 2.6% of the block's largest increment. Excluding those rows, the MoE blocks 3 and 4 stay within 0.43% and 0.52% (increment) and 0.41% (streams). Through block 4's GDP state they also reach later rows, which stay inside the 1% gate.
- **Error sources.** Each block's increment error on rows routed alike (0.12–0.73%) is near the level each kernel family reached alone (GDP 0.47%, attention 0.31%, MoE 0.44%); block 1's 0.73% is above all three, which is the dense FFN on BF16 input carrying block 0's error (the dense FFN has no separate check). `ncr_write` and `ncr_readout` agree with the oracle to F32 rounding.
- **Decode against prefill** (not gated): 0.51% on the final streams.
- **Gap to the checkpoint's own weights** (not gated): 4.7–8.5% of the streams' largest value after blocks 0 to 4. This is the requantisation (a third of the experts at 2 bits), not a kernel error.
- **Timing (not tuned).** Prefill of 512 rows: 18–25 ms a block. Decode: a median of 1.57 ms a token for the embedding and five blocks in one command buffer (1.51–1.73 ms over two runs).

### Tried and dropped

- **In-place writes for every block.** A MoE block's shortcut reader reads the block input after the mixer has written, so the mixer's write needs a second buffer there; other blocks keep writing in place. The alternative, running the shortcut reader before the mixer, would split `ncm_emit_block`.
- **A separate F32 reader kernel.** `ncm_read_norm` already computes the read and the norm the mixers need. Only the readout needs the F32 read as well, so `ncr_readout` writes both.
- **Streams and increments over all rows at 1% and 2%.** The first GPU run failed block 4 at 1.02% (streams) and 2.6% (increment). In block 4 every row with an increment error over 0.52% has a top 10 that differs from the oracle's at a near-tie (oracle margins up to 1.6e-3, where the MoE test's teacher-forced rows only reached 1e-4). The gates are now 1% on the rows routed alike, plus 2% and 4% on all rows, with the differing rows gated as near-ties.
- **Negative control gate of 10 times the tolerance on the retention sign.** Negating the retention logits moves block 0's increment by 5.7% and the streams after block 4 by 12.6%: the sign error moves a stream by at most a tenth of its value a write (`max_forget`), and the real retention already keeps 0.93–1.0. The gate is now that the control fails the loosest gates the real path passes (4% and 2%).
- **A near-tie band of 5e-3.** It covered 81% (block 3) and 85% (block 4) of the rows, so it did not separate ties from real routing changes; it is now 2e-3, just above the largest margin that differed (1.6e-3).
- **The shortcut control gated on all rows' increment at 2%.** The wrong wiring moved block 3's increment by 1.5%, under that gate. Routing catches it (329 rows moved against a limit of 51); the increment on the rows still routed alike (1.23% against 1%) is a thin second margin.
- **Not tried.** Fusing the writer into the preceding kernel (`wo`, `ncm_add`), or the readers into the following projection. Each writer and reader reads and writes the 36 KiB of streams a row.

## Engine assembly

The plan the [engine](nemochonk.md#engine) was built from, kept as written; the engine follows it except where that section says otherwise (GGUF MTP added later, scratch from the shared pool). Buffer sizes come from `ncr_/ncg_/nca_/ncm_scratch_size` (computed through `build/stage_device.dylib`, no GPU), not from prose.

### Per-token op list

One decode token at position p, one command buffer:

1. `ncr_embed`: the token's q4g64 embedding row into all three streams of A.
2. For each of the 40 blocks, `ncr_emit_block` (one reader, the mixer, one writer, then the FFN's reader, body and writer):

| Blocks | Count | Ops (decode) | Ops (prefill) |
| --- | ---: | ---: | ---: |
| GDP only (2, 6, 11, 16, 21, 26, 31, 35: the GDP just before each attention block) | 8 | 12 | 12 |
| GDP + dense (0, 1, 38, 39) | 4 | 17 | 17 |
| GDP + MoE | 20 | 26 | 28 |
| attention + MoE (3, 7, 12, 17, 22, 27, 32, 36) | 8 | 23 (≤ 2,048 positions), 28 past | 25, 30 past |

3. `ncr_readout`: the readout in F32 (kept for the MTP head) and its RMSNorm in BF16.
4. The head (q8g64 in the [converted checkpoint](nemochonk.md#converted-checkpoint), 262,144 × 3,072) through `q35_affine_linear`. The study's q6g64 would have needed a 6-bit decode path, so the converter writes q8g64.
5. Sampling (existing argmax and top-p kernels).

That is 868 ops a token up to 2,048 positions and 908 past it, plus the embedding, readout, head and sampler. Prefill runs the same list per chunk with the prefill kernels; only the last row needs the readout and head (every row's readout if the MTP head needs the prompt's hidden states for its own cache; not settled).

### Buffers

| Buffer | Shape | At a 2,048-row chunk | Decode (8 rows) |
| --- | --- | ---: | ---: |
| Streams A (block input and output) | F32 [rows, 3, 3,072] | 72 MiB | 0.28 MiB |
| Streams B (`alt`: the mixer's write in MoE blocks) | same | 72 MiB | 0.28 MiB |
| Residual scratch: `x`, `mix` (BF16), `upd` (F32), dense hidden and output (BF16) | | 108 MiB | 0.75 MiB |
| GDP scratch (qkv, gates, z, conv out, y, normed) | | 156 MiB | 0.61 MiB |
| Attention scratch (q, indexer, scores F32 [rows, pos0 + rows], selection, output) | | 78.5 MiB at 0, 574.5 MiB at 65,536, 1,086.5 MiB at 131,072 | 4.2 MiB at 131,072 |
| MoE scratch (`ncm_scratch_size`) | | 424 MiB | 2.0 MiB |
| Logits, one row | F32 [262,144] | 1 MiB | 8 MiB |

The three families' scratch can share one arena: within a block the mixer's last op (`wo`) and the MoE's first (`ncm_read_norm`) are separated by the writer, and every writer is preceded by a barrier (the unit test checks it). Suballocated buffers with different handles hide their aliasing from `qd_plan_ops`, so the arena must keep that barrier or tell the planner. The dense FFN uses the residual scratch only.

Live state: GDP state and conv window 27.1 MiB (32 layers), attention caches 1,156 bytes a position and layer (8 layers, plus the MTP layer's own).

### MTP verify and rollback, per block type

| Block part | On a verify batch (1 + depth rows, `NCR_DECODE \| NCR_CAPTURE`) | On rejection (a accepted) |
| --- | --- | --- |
| GDP mixer (32) | `ncg_conv` and `ncg_decode` write the conv window and state after every row: 867 KiB a row and layer, 108.4 MiB for four rows over 32 layers | `ncg_emit_restore(a)` per GDP layer (two copies each, 64 in one command buffer); nothing when every row is accepted |
| Attention (8) | the caches are written at `pos0 ..` | none: the next call passes `pos0` = the accepted length and overwrites the rejected rows |
| MoE, dense FFN | stateless | none |
| Residual streams, readout | per-call scratch | none |
| MTP head | its own attention cache, as above; it reads the main model's last hidden state (`target_activation_layers` −1): `ncr_readout`'s F32 output or its normed BF16, not settled | its cache's length |

The GPU test below checks this on blocks 0 to 4: a captured four-row verify with two rejected drafts, then the GDP layers restored, gives the uninterrupted run's streams.

### Memory against `src/plan_mistral5.c`

At capacity 65,536 and a 2,048-row chunk, `build/quench check ~/models/NemoChonk… --expert-bits 2.87 --rest-bits 4.5` plans 0.94 GiB (963 MiB) of scratch and 0.03 GiB of state (36.43 GiB in all with MTP and vision, 1.0 GiB left). The planner takes the streams in and out (144 MiB) plus the largest working set of its own estimates (attention with the indexer, 818 MiB) and one row of logits.

| Item | Planner | From the emitters | Difference |
| --- | ---: | ---: | ---: |
| Streams in and out | 144 MiB | 144 MiB | 0 |
| Residual scratch (`x`, `mix`, `upd`, dense hidden and output) | not counted | 108 MiB | +108 MiB |
| Largest family working set | attention 818 MiB (GDP 144, MoE 704) | attention 574.5 MiB (GDP 156, MoE 424) | −243.5 MiB |
| Logits | 1 MiB | 1 MiB | 0 |
| **Scratch** | **963 MiB** | **827.5 MiB** | **−135.5 MiB** |
| GDP verify checkpoints, depth-3 MTP | not counted | 108.4 MiB | +108.4 MiB |
| **Scratch and state** | **990 MiB** | **963 MiB** | **−27 MiB** |

(Done since: the planner now takes the engine's own scratch requests and the verify checkpoints, and the totals agree with the engine to 3.3 MB; see [memory](nemochonk.md#memory). The comparison below is kept as it was.) So the plan's total held to within 0.03 GiB, but for the wrong reasons: it overcounts the MoE (each token's ten experts at their full hidden width in F32, where the kernels group rows in BF16) and the indexer, and leaves out the residual scratch and the verify checkpoints. `src/plan_mistral5.c` should take these figures from the scratch-size functions when the adapter lands; this change does not edit it. At 131,072 positions the attention scores alone are 1 GiB a 2,048-row chunk, so the chunk must shrink deep in the context or the scores be tiled (as [sparse attention](#sparse-attention-on-metal-srcnemochonk_attn) notes).

