# Drafts copied from the context

`--copy-drafts [GRAM]` (with `--mtp` and `--experimental-batch-verify`) lets the MTP loop draft from the text itself. When the last GRAM IDs (default 8, at most 64) occurred earlier in the prompt or output, the IDs that followed their latest earlier occurrence become the block's drafts, up to three, in place of the head's. They are verified in the same batched verification as head drafts, so greedy output is unchanged: `tests/copy_drafts_test.py` checks the IDs against batched MTP without copying at depths 1–3.

`qd_decoder_copy` keeps the prompt and output IDs and a 65,536-slot table from each hashed GRAM-gram to the end of its latest occurrence that has a continuation; a match is checked ID by ID, so a hash collision only skips the copy. A copy block skips the head's drafts and afterwards folds the pending row and the accepted rows into the head's cache. A copy shorter than two IDs is not used unless only one ID remains. After two copy blocks in a row whose first draft is rejected, copying pauses for eight blocks. With copying set at engine open, prewarm also encodes the four-row verification, three-row rollback and four-row fold shapes it uses.

## Results

December 8, 2026, M5 Max, `tools/bench_engine.py`, three alternating fresh-process pairs per prompt, 64 tokens, MTP depth 2 with the 32,768-ID draft vocabulary, against oMLX 0.8.6rc1 as shipped (its own context copying on). Median tokens per second; prompts as in the [baseline](baseline.md).

| Prompt | Quench, head drafts | Quench, `--copy-drafts` | oMLX |
| --- | ---: | ---: | ---: |
| p120 | 204–206 | 252.6 | 191.9 |
| code3000 | 154–158 | 206.8 | 155.9 |
| doc4100 | 126–127 | 127.2 | 96.7 |
| doc8300 | 143–144 | 192.4 | 173.3 |

Each engine repeated its output in every run, and the two engines' outputs matched except doc4100, where they part at a near-tie at position 59 as before. Two of the p120 pairs had one arm above nominal thermal state; the others were nominal. A match length of 4 to 12 changed rates by a few percent in single runs; 8 is the default.

Copies stop at three drafts because batched verification handles at most four rows; oMLX copies up to 15. Wider verification would help most on long repeats.
