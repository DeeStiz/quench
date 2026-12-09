# Speed baseline against oMLX 0.8.6rc1

Measured December 8, 2026 on the 48 GiB M5 Max with main at `78995d4`, the oQ4 MTP checkpoint, and the oMLX 0.8.6rc1 release (`9f86abb`) run from its app's own Python so its compiled kernels load. `tools/bench_engine.py` alternated fresh `build/quench-generate` and `tools/mtp_reference.py` processes on the same prompt IDs, three pairs per row unless noted, with 2,048-row prefill chunks for both. Unless marked, every arm ran at nominal thermal state with no new swap, and each engine repeated its output in every run. Quench's MTP arm uses depth 2, batched verification and the 32,768-ID draft vocabulary; oMLX's uses depth 2. Medians in tokens per second; first ID in seconds.

The prompts: `p120` (120 IDs of short repeated text), `code3000` (3,000 IDs of source code), `doc4100` (4,100 IDs of a document), `doc2100` (its first 2,100 IDs), `doc8300` (the document repeated to 8,300 IDs), and `mix65000` (document and code repeated to 65,000 IDs).

## Plain decode, 64 tokens

| Prompt | Quench | oMLX | Quench first ID | oMLX first ID | Outputs agree |
| --- | ---: | ---: | ---: | ---: | --- |
| p120 | 113.2 | 108.4 | 0.07 | 1.57 | all 64 |
| doc2100 | 95.0 | 98.8 | 0.70 | 2.07 | first 6 |
| code3000 | 96.7 | 99.9 | 0.90 | 2.32 | first 13 |
| doc4100 | 96.6 | 100.8 | 1.15 | 2.74 | first 59 |
| doc8300 | 94.5 | 100.0 | 2.19 | 3.98 | all 64 |

Where outputs part, both engines passed the accuracy check on these prompt families earlier ([native engine](native-engine.md#in-the-engine)); the split is a near-tie, not an error. On long prompts oMLX decodes 3–6% faster. Quench's sparse attention adds about 1 ms per token from 2,052 keys and does not grow from 2,100 to 8,300 IDs (GPU 9.8–9.9 ms per token, against 8.3 ms at 120 IDs). Decode GPU time was the same after 8-row and 2,048-row chunks, so the slowdown after large chunks reported earlier did not reproduce.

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

A plain decode token reads about 2.9 GB of weights (1.8 GiB dense layers, 8 of 256 experts per layer, 0.39 GiB output head): about 350 GB/s at 8.3 ms. The one-row projection kernels have reached 470–530 GB/s in isolation, so short-context decode has headroom. With `--profile-dispatches precise` the totals per token are usable, but time shifts between kernel groups from run to run, so per-group figures are not.

## Reproduce

See [Checking a completion](fixed-token-generation.md#checking-a-completion) for the oMLX setup, then for example:

```sh
"$PY" tools/bench_engine.py "$MODEL" "$OUT/match" --prompt p120.ids doc8300.ids \
  --omlx-python "$OPY" --omlx-pythonpath "$OPP" [--omlx-flags=--no-context-copy] [--mode mtp]
```
