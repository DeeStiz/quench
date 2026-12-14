# Drafts copied from the context

The [Qwen4 automatic MTP preset](fixed-token-generation.md#choosing-a-decoding-path) enables context copies. With explicit MTP depth, pass `--experimental-batch-verify --copy-drafts [GRAM]`. With `--dflash DIR`, add `--copy-drafts` explicitly to the generator. The Qwen4 server enables copies in both modes.

The [later BF16 trial](engine-audit.md#how-many-ids-to-copy) compared copies off, five and seven on both MTP and DFlash2. Seven won all twelve rounds on repeated text. The match length and the number of copied IDs are separate controls.

The following experiments used the built-in MTP head. When the last GRAM IDs (default 8, at most 64) occurred earlier in the prompt or output, the IDs that followed their latest earlier occurrence become the block's drafts, up to seven (`--copy-limit N`, 1–7), in place of the head's. They are verified in the same batched verification as head drafts, so greedy output is unchanged: `tests/copy_drafts_test.py` checks the IDs against batched MTP without copying at depths 1–3.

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

Each extra verification row cost about 3 ms of GPU time (a block of 4 rows took 15.0 ms, 8 rows 27.4 ms on p120), against about 8.5 ms for a plain step, so a longer copy paid off once a little over a third of its drafts were accepted. Since the multi-row kernels of #106–#108 an extra row costs about 2.05 ms (3 rows 11.4 ms, 8 rows 21.6 ms, December 10, on a 2,847-ID prompt asking for a 260-line file back unchanged); there copied drafts at limits 2 to 7 gave 246, 285, 306, 309, 319 and 326 tok/s against 208 without. Over 256 tokens with identical output, raising the limit from three to seven changed p120 from 258 to 281 tok/s, code3000 from 208 to 222, doc8300 from 196 to 211, and left doc4100 at 161. A match length of 8 stayed best (3: doc8300 133 tok/s; 12: within 1–3%).

The [current fast path](qwen4-verification.md) checks Q4, Q8 and Q6 against single rows. The reference path for five to eight rows uses `affine_vector_n_5` to `_8` and `vocab_project_q6_n_5` to `_8`, which repeat the four-row kernels' arithmetic for each row (`tests/verify_rows_test.py` checks the bytes against `affine_vector_four` and `vocab_project_q6_four`). Attention takes the one-row plans for every verified row, so a row's verified ID does not depend on the block's row count. `tests/native_verify_test.py` covers 2 to 8 rows with every kept prefix.

Longer copies (December 10): a CPU replay of the copy rule over 60 recent Codex sessions found copy blocks producing about a third of output IDs, and 42% of copy blocks at the limit of 7 accepted in full, which suggested 9–16-row blocks might pay. Modelled with the measured block costs, they do not: fixed limits of 10 and 15 gain +6.3% and +1.2% over no copies against +8.8% at 7, and limits that widen after a fully accepted copy do no better, because rejected rows cost about 2 ms each ([current status](current-status.md) has the table). The limit stays 7.

Mixing copied and head drafts in one block was not built: a copy needs the last eight IDs to repeat, so head drafts could start it at most two IDs sooner in each repeated stretch.

### Up to three copied drafts

December 8, 2026, M5 Max, `tools/bench_engine.py`, three alternating fresh-process pairs per prompt, 64 tokens, MTP depth 2 with the 32,768-ID draft vocabulary, against oMLX 0.8.6rc1 as shipped (its own context copying on). Median tokens per second; prompts as in the [baseline](baseline.md).

| Prompt | Quench, head drafts | Quench, `--copy-drafts` | oMLX |
| --- | ---: | ---: | ---: |
| p120 | 204–206 | 252.6 | 191.9 |
| code3000 | 154–158 | 206.8 | 155.9 |
| doc4100 | 126–127 | 127.2 | 96.7 |
| doc8300 | 143–144 | 192.4 | 173.3 |

Each engine repeated its output in every run, and the two engines' outputs matched except doc4100, where they part at a near-tie at position 59 as before. Two of the p120 pairs had one arm above nominal thermal state; the others were nominal. A match length of 4 to 12 changed rates by a few percent in single runs; 8 is the default.

Copies then stopped at three drafts because batched verification handled at most four rows; oMLX copies up to 15.
