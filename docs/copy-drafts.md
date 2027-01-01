# Drafts copied from the context

The [Qwen4 automatic MTP preset](fixed-token-generation.md#choosing-a-decoding-path) enables context copies. With explicit MTP depth, pass `--experimental-batch-verify --copy-drafts [GRAM]`. With `--dflash DIR`, add `--copy-drafts` explicitly to the generator. The Qwen4 server enables copies in both modes.

The [later BF16 trial](archive/engine-audit.md#how-many-ids-to-copy) compared copies off, five and seven on both MTP and DFlash2. Seven won all twelve rounds on repeated text. The match length and the number of copied IDs are separate controls.

The following experiments used the built-in MTP head. When the last GRAM IDs (default 8, at most 64) occurred earlier in the prompt or output, the IDs that followed their latest earlier occurrence become the block's drafts, up to seven (`--copy-limit N`, 1–7), in place of the head's. They are verified in the same batched verification as head drafts. With `QUENCH_QWEN4_VERIFY=rows` greedy output is unchanged: `tests/copy_drafts_test.py` checks the IDs against batched MTP without copying at depths 1–3. On the M5 and later matrix path, blocks of seven or eight rows [round differently](qwen4.md#checking-seven-or-eight-tokens), so a near tie can pick another ID.

`qd_decoder_copy` keeps the prompt and output IDs and a 262,144-slot table (`COPY_TABLE = 1 << 18`) from each hashed GRAM-gram to the end of its latest occurrence that has a continuation; a match is checked ID by ID, so a hash collision only skips the copy. A copy block skips the head's drafts and afterwards folds the pending row and the accepted rows into the head's cache. A copy shorter than two IDs is not used unless only one ID remains. After two copy blocks in a row whose first draft is rejected, copying pauses for eight blocks. With copying set at engine open, prewarm also encodes the verification (up to eight rows), rollback (up to seven) and fold (up to eight) shapes it uses.

## Results

December 9, 2026, M5 Max, the same protocol with up to seven copied drafts (`tools/bench_engine.py`, three alternating fresh-process pairs per prompt, 64 tokens, depth 2, the 32,768-ID draft vocabulary, oMLX 0.8.6rc1 as shipped). Median tokens per second:

| Prompt | Quench, `--copy-drafts` | oMLX |
| --- | ---: | ---: |
| p120 | 284.8 | 202.2 |
| code3000 | 239.7 | 158.7 |
| doc4100 | 125.3 | 98.1 |
| doc8300 | 232.8 | 147.2 |

Each engine repeated its output in every run; the outputs matched except doc4100, which parts at the same near-tie at position 59. One p120 Quench run was above nominal thermal state.

Each extra verification row cost about 3 ms of GPU time (a block of 4 rows took 15.0 ms, 8 rows 27.4 ms on p120), against about 8.5 ms for a plain step, so a longer copy paid off once a little over a third of its drafts were accepted. Since the multi-row kernels of [#106](https://github.com/DeeStiz/quench/commit/6a13504550db030c497784c63c39a03afa4179c2)–[#108](https://github.com/DeeStiz/quench/commit/141eaaa11aeed9710d228001f8438c7858e8a66b) an extra row costs about 2.05 ms (3 rows 11.4 ms, 8 rows 21.6 ms, December 10, on a 2,847-ID prompt asking for a 260-line file back unchanged); there copied drafts at limits 2 to 7 gave 246, 285, 306, 309, 319 and 326 tok/s against 208 without. Over 256 tokens with identical output, raising the limit from three to seven changed p120 from 258 to 281 tok/s, code3000 from 208 to 222, doc8300 from 196 to 211, and left doc4100 at 161. A match length of 8 stayed best (3: doc8300 133 tok/s; 12: within 1–3%).

The [current fast path](archive/qwen4-verification.md) checks Q4, Q8 and Q6 against single rows. The reference path for five to eight rows uses `affine_vector_n_5` to `_8` and `vocab_project_q6_n_5` to `_8`, which repeat the four-row kernels' arithmetic for each row (`tests/verify_rows_test.py` checks the bytes against `affine_vector_four` and `vocab_project_q6_four`). Attention takes the one-row plans for every verified row, so on these paths a row's verified ID does not depend on the block's row count. `tests/native_verify_test.py` covers 2 to 8 rows with every kept prefix.

Longer copies (December 10): a CPU replay of the copy rule over 60 recent Codex sessions found copy blocks producing about a third of output IDs, and 42% of copy blocks at the limit of 7 accepted in full, which suggested 9–16-row blocks might pay. Modelled with the measured block costs, they do not: fixed limits of 10 and 15 gain +6.3% and +1.2% over no copies against +8.8% at 7, and limits that widen after a fully accepted copy do no better, because rejected rows cost about 2 ms each ([current status](current-status.md) has the table). The limit stays 7.

Mixing copied and head drafts in one block was not built: a copy needs the last eight IDs to repeat, so head drafts could start it at most two IDs sooner in each repeated stretch.

### Up to three copied drafts

December 8, 2026, M5 Max, `tools/bench_engine.py`, three alternating fresh-process pairs per prompt, 64 tokens, MTP depth 2 with the 32,768-ID draft vocabulary, against oMLX 0.8.6rc1 as shipped (its own context copying on). Median tokens per second; prompts as in the [baseline](archive/baseline.md).

| Prompt | Quench, head drafts | Quench, `--copy-drafts` | oMLX |
| --- | ---: | ---: | ---: |
| p120 | 204–206 | 252.6 | 191.9 |
| code3000 | 154–158 | 206.8 | 155.9 |
| doc4100 | 126–127 | 127.2 | 96.7 |
| doc8300 | 143–144 | 192.4 | 173.3 |

Each engine repeated its output in every run, and the two engines' outputs matched except doc4100, where they part at a near-tie at position 59 as before. Two of the p120 pairs had one arm above nominal thermal state; the others were nominal. A match length of 4 to 12 changed rates by a few percent in single runs; 8 is the default.

Copies then stopped at three drafts because batched verification handled at most four rows; oMLX copies up to 15.


## Hybrid recurrent adapters

Nemotron-H, Qwen3.5 (plain checkpoints, MoE, Dust 9B and Sabi-Noema LoopRes) and NemoChonk (converted, MLX and GGUF) use [`src/copy_draft.h`](../src/copy_draft.h) for copied drafts (Qwen3.8 27B also supports DFlash2 and [NemoChonk MTP](nemochonk.md#mtp-drafts) works with converted, MLX and GGUF checkpoints, and copied drafts are likewise active on Gemma 4, Muse Glimmer, LFM3, Dory2.0, Inkling-2 and all five shared-decoder families). The proposer takes the continuation of the latest earlier occurrence of the last `copy_gram` IDs (default 8), up to `copy_limit` IDs (default 7). When those IDs end with the history, the text repeats with a short period, and Qwen3.5 fills the rest of the block with that period. After two consecutive blocks with no accepted copy it pauses for eight steps. The server turns copies on through the provider policy (`default_copy_gram = 8`, `batch_verify = 1`). `quench-generate` takes `--copy-drafts`. `stream_cli` takes `"copy_gram"` in `open`, or `STREAM_CLI_COPY_GRAM` for wrapper tests.

On NemoChonk, `--nemo-mtp` replaces copied drafts. In the [converted checkpoint test](experiments.md#mtp-drafts-from-nemochonks-own-head), copies won both file repeats, one MTP draft won prose and two won code. All 240 output IDs per reply and the final logits matched plain decoding. Gemma 4 [tries copies first](google-models.md#draft-model) when an assistant is installed.

The [combined copy and MTP experiment](performance-trials.md#reusing-prompt-and-draft-work)
has no paired resident result yet. The mixed-expert SSD timings used
plain decoding or copies alone.

A step forwards the last ID plus the copied IDs in one graph of at most eight rows. Every row goes through the final norm, the head and `vocab_argmax_rows_p1/p2`. These are the same kernels a one-row step uses (`ink_affine_q4_rN` and `q35_affine_linear` compute each row independently). Qwen3.5's [decode kernels](server-api.md#qwen35-decode-kernels) have an eight-row form, and for 4-bit MLX weights with BF16 scales also two- and four-row forms, that perform the same operations in the same order for each row. Row r's logits are therefore the logits plain decoding would see after the block's first r + 1 IDs. Greedy picks read row r's ID. Seeded sampling draws once per emitted ID, in order, from row r's logits. The draws and the recorded presence history are the ones plain decoding makes. If the stream callback replaces an ID, the block ends as on a rejection.

Verifying k rows moves the recurrent state through all k. After j accepted rows the state must equal the state after exactly j rows:

| Adapter | Verify mode | Rollback to j rows |
| --- | --- | --- |
| Nemotron-H (Mamba2) | `NH_VERIFY` copies each Mamba2 layer's conv window and SSM state into save buffers and keeps the block's `in_proj` and conv rows (`proj_save`, `conv_out_save`) | `nh_graph_rollback`: copy the saved state back, then rerun `nh_conv` and `nh_ssm` over the first j saved rows. Same kernels and inputs, so the state is bit-identical |
| Qwen3.5 (GatedDeltaNet) | `Q35_VERIFY` saves each linear visit's conv window and recurrent state and keeps the block's qkv, conv, a and b rows (`in_*`) | `q35_forward_rollback`: restore, then rerun `q35_conv_silu` and the block's recurrence kernel over the first j rows. LoopRes visits each keep their own buffers |
| NemoChonk (GDP) | `NK_VERIFY` runs `NCR_DECODE \| NCR_CAPTURE`; `ncg_conv` and `ncg_decode` write the state and conv window after every row into the checkpoint buffers | `nk_forward_rollback`: `ncg_emit_restore(j)` per GDP block (two copies) |
| Dory2.0 (GDP, up to 16 rows) | `DORY2_VERIFY` writes each GDP visit's state to spare buffers and keeps the block's projections (`rows`, `logits`) | `dory2_graph_commit`: run `ncg_conv` and `dory2_gdp` over the first j saved rows from the untouched state. Each pass of the loop has its own buffers |

Attention caches need no rollback: the next block overwrites the rejected positions. At the end of a request the accepted row's logits and ID move to row 0, which is what parking and the prompt snapshot keep.

**Prompt chunks.** `--chunk` controls prompt processing. A four-row chunk can still verify the pending ID and seven copies together. The [memory planner](memory-planning.md) reserves the required space. The separate Qwen4 [bulk-copy mode](#bulk-copies-with-dflash2) still uses prefill chunks.

**Block caps.** A block never spans an attention-plan switch that a one-row step would make at its own position:

- Nemotron-H's split-K decode attention takes its partition count from the block's last position (4, 8, 32 or 64 parts at 1,024, 4,096 and 16,384 keys), so drafts shrink until every row shares the first row's count.
- NemoChonk switches between dense and sparse attention at the indexer's top-k, and a block stays on one side.
- Qwen3.5's attention computes each row independently and needs no cap.

**Where copies do not run.** Nemotron-H and Qwen3.5 with any quantized KV (`nvfp4`, `q8` or `k8v4`), Qwen3.5 image prompts, restricted heads, hidden taps, and NemoChonk debug taps decode plainly. Memory: the save buffers, eight logits rows and the per-row argmax are charged to `state` in each `plan_<family>.c` when copies are on. Qwen3.5 also reserves a whole block's scratch when it opens, and its plan counts it. That adds nothing with a chunk of 512 rows or more, or of 1,024 on the 27B and Sabi-Noema.

### Results (December 19, 2026)

M5 Max 48 GiB, `stream_cli` with capacity 16,384 and chunk 2,048. The baseline is a `4217fbe` (w2-baseline) build decoding plainly; the branch decodes with copies (`copy_gram` 8). The arms ran in fresh processes in the order A,B,B,A,A,B: three per arm, each process running both prompts with 128 greedy IDs. "Repeat" is a 300-ID passage from the family's 3,000-ID fixture, then the same passage again, then its first 40 IDs. "Chat" is the family's short chat fixture. Swap stayed at 6.2–6.6 GiB used and pmset recorded no thermal limit. Complete greedy IDs were identical across all six processes on every row. Seeded sampling matched in 4/4 cases per family (64 IDs, two settings × two prompts). `tests/prefill_cancel_test.py` and `tests/nemotron_h_stream_test.py` passed with copies on and off. Medians in IDs/s:

| Model | Prompt | Plain | Copies | Change | Copied / accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| Nemotron-H Lightning 30B-A3B 4-bit | repeat | 133.42 | 390.59 | +192.8% | 116 / 110 |
| | chat | 135.69 | 400.60 | +195.2% | 111 / 111 |
| Qwen3.5 Sabi-Noema 1.5 | repeat | 11.23 | 30.66 | +172.9% | 115 / 110 |
| | chat | 11.28 | 12.43 | +10.3% | 14 / 13 |
| Qwen3.5 4B 4-bit | repeat | 99.42 | 213.06 | +114.3% | 110 / 103 |
| | chat | 94.13 | 254.72 | +170.6% | 111 / 111 |
| NemoChonk KS33mg (converted) | repeat | 69.49 | 165.32 | +137.9% | 111 / 111 |
| | chat | 67.13 | 75.13 | +11.9% | 14 / 13 |

On Nemotron-H and Qwen3.5 4B the greedy chat reply repeats itself, so the chat rows there are not novel text. In both Sabi and NemoChonk, the first plain process ran 14.3 and 81.2 IDs/s, faster than every later process of either arm. The medians exclude it.

A second window on the final build repeated complete greedy parity: one plain and one copy process per model, both prompts, 128 IDs, all identical. `make qwen35-parity-test` and `make sabi-gpu-test` also passed with copies on in the server. It then measured text that copies rarely match, with the same A,B,B,A,A,B protocol:

- "doc" continues the family's 3,000-ID fixture greedily for 128 IDs.
- "chat sampled" draws 128 IDs from the chat fixture at temperature 0.7, top-p 0.95, top-k 20, seed 4242.

Output IDs matched across all six processes in every row. Medians in IDs/s:

| Model | Prompt | Plain | Copies | Change | Copied / accepted |
| --- | --- | ---: | ---: | ---: | ---: |
| Nemotron-H Lightning | doc | 119.59 | 128.97 | +7.8% | 28 / 20 |
| | chat sampled | 131.00 | 139.20 | +6.3% | 14 / 13 |
| Qwen3.5 Sabi-Noema 1.5 | doc | 11.45 | 11.11 | −3.0% | 9 / 4 |
| | chat sampled | 11.93 | 27.45 | +130.0% | 106 / 104 |
| Qwen3.5 4B | doc | 101.21 | 109.28 | +8.0% | 28 / 18 |
| | chat sampled | 105.94 | 114.15 | +7.8% | 21 / 15 |
| NemoChonk KS33mg | doc | 70.43 | 79.23 | +12.5% | 25 / 20 |
| | chat sampled | 71.55 | 78.45 | +9.6% | 14 / 13 |

The only loss is Sabi on the document, at −3.0% with 4 of 9 copied IDs accepted. Its 64-layer LoopRes target pays a full verify row for each rejected copy. Copies stay on for Sabi because repeated text gained 173% and its sampled chat 130%. Disable them per request (`copy_gram` 0) if a workload is mostly novel prose. These numbers hold only for the measured configuration: 128 output IDs, BF16 KV, capacity 16,384, chunk 2,048.

## Bulk copies with DFlash2

`--bulk-copy` (generator and server, Qwen4 with `--dflash`, off by default) verifies long copied runs in one prefill chunk. After three copy blocks in a row accepted all seven drafts, the next one takes 128 rows, or 64 when fewer IDs are left to copy. The chunk's rows are then scored eight at a time with the verification head, stopping at the first rejection. A rejected chunk returns to the state before it and appends only the accepted rows. Positions below 2,051 keep ordinary blocks.

The prefill kernels round differently from the verification kernels, so a near tie can pick another ID. Sampled replies draw every ID from the target's distribution as before, and repeat for the same seed and settings.

Measured December 21, 2026 on the 48 GiB M5 Max with the r12 draft, BF16 KV and copied drafts, off/on/on/off in fresh processes, greedy, on prompts of about 6,000 IDs:

| Reply | IDs | Off (IDs/s) | On (IDs/s) | Change | IDs |
| --- | ---: | ---: | ---: | ---: | --- |
| Source file with one function renamed | 1,500 | 289 | 792 | +174% | same |
| Document printed verbatim | 1,500 | 309 | 831 | +169% | same |
| Source file with one variable renamed throughout | 1,500 | 285 | 433 | +52% | same |
| Explanation of the file | 1,402 | 154 | 152 | −0.9% | differ from ID 1,235 |

On a server, printing a 5,004-ID file with one rename took 7.2 s instead of 17.2 s greedy, including a 1.1–1.5 s first token, and 5.8–6.7 s instead of 15.0–16.1 s at temperature 0.6 with a presence penalty of 1.5. All replies were exact copies, and a follow-up reused the conversation.

A CPU replay over 80 local agent sessions, with chunk costs of 42 ms plus 0.42 ms a row, predicted +15.5% decode speed for sessions that edit by quoting text and −1.4% for sessions that write patches. The replay leaves out hidden reasoning, which copies less, and its editing sessions repeat some whole outputs, so expect less in use.

`tests/bulk_copy_test.py` compares both modes on a prompt you supply (GPU).
