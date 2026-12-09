# Attention replay

> Historical report: the measurements, paths and open items below describe this work when it was done, not the current implementation. The Python runner it refers to (`tools/native_*.py`) is now the test oracle in `tests/reference/`; `tools/native_generate.py` is `tests/reference/reference_generate.py`. See [current status](current-status.md).

> This describes the Python runner's layer replay. The C decode loop instead saves each whole graph variant and patches its position-dependent parameters before replaying it, at every position up to 65,536 ([native engine](native-engine.md#decode-loop)).

For short-row attention, Quench retains the layer's Metal operations and refreshes the append, selection, mask, attention and completed index-block positions before replay. This applies only to one-row decode or verification with up to four rows and context lengths through 8,192 tokens. Other paths use ordinary encoding. Saved parameter buffers are updated only between completed submissions. Operations eligible for replay must have exactly the expected position-dependent operations for its attention layout and must not use temporary CPU uploads.

On the 48 GiB M5 Max with the installed Qwen4-35B-A3B oQ4 MTP checkpoint, three fresh-process alternating 64-token pairs against pinned oMLX `9f86abb` produced these median decode rates (tokens/s):

| Prompt | Quench ordinary | Quench experimental MTP | oMLX ordinary | oMLX MTP |
| --- | ---: | ---: | ---: | ---: |
| Japan | 101.17 | 105.08 | 107.46 | 130.64 |
| Coffee | 101.78 | 105.22 | 109.16 | 102.68 |
| Coding | 101.10 | 144.71 | 109.34 | 161.21 |
| Reasoning | 101.23 | 144.23 | 109.56 | 155.28 |

All configurations returned identical greedy IDs in these pairs. One Japan pair was replaced because compilation overlapped the original run. Quench MTP exceeded oMLX MTP on this Coffee sample, but oMLX ordinary was faster; oMLX MTP remained faster on coding and reasoning. These short fixed-token runs do not establish server throughput, general token parity, or completion of the full performance gate. The process-footprint counters do not measure file-backed model mappings and MLX allocations comparably.

Against the previous Quench implementation, coding and reasoning matched IDs and draft acceptance for 64 outputs at depths 1–3 and 256 outputs at depths 2–3. A 1,000-token prompt followed by 64 outputs crossed the 1,024-token transition with matching results, and a 2,050-token prompt followed by 16 outputs matched in one long-context sample. A GPU test checks that saved parameters update before replay and validates out-of-range parameter access.

With a 4,096-token cache allocated, two warm control/candidate pairs were 99.21/109.90 and 100.18/109.39 tokens/s for Japan; 94.46/103.16 and 93.95/102.73 for Coffee; 128.00/142.70 and 129.23/140.14 for coding; and 128.58/139.47 and 128.97/140.88 for reasoning. All output IDs and acceptance counts matched. Hashes of every completed attention index bank matched for coding and reasoning at depths 1–3, including 256-token runs at depth 2. A 2,050-output-token generation from a short prompt crossed the sparse-attention transition with matching IDs, acceptance and completed index-bank hashes.

For a 1,000-token prompt and 256 output tokens with a 4,096-token cache, alternating control/candidate pairs were 131.70/145.71 and 130.95/143.35 tokens/s. IDs, acceptance counts and completed index-bank hashes matched. A separate no-index-bank comparison matched IDs and acceptance, and a 2,050-output-token generation matched all IDs, acceptance counts and index-bank hashes across both the 1,024-token kernel switch and sparse-attention transition.

A separate two-pair comparison of that 1,000-token prompt against pinned oMLX returned identical 256-token outputs in all four configurations. Quench MTP decoded at 146.50 and 146.08 tokens/s; oMLX MTP decoded at 190.96 and 276.93 tokens/s. The reference varied substantially between these two runs, and both runs remained faster than Quench.

For a 2,050-token prompt and 256 outputs with a 4,096-token cache, alternating control/candidate pairs were 121.80/135.64 and 120.88/134.26 tokens/s. Generated IDs, acceptance and all completed index-bank hashes matched. Additional 64-token sparse-context comparisons matched IDs, acceptance and index banks at depths 1–3. Sparse masks are allocated and dispatched at a padded width while their logical width stays exact; positions beyond 8,192 use the existing encoding path.

In two separate fresh-process comparisons of the 2,050-token prompt against pinned oMLX, all four configurations returned the same 64 output IDs. Quench MTP decoded at 117.25 and 121.61 tokens/s; oMLX MTP decoded at 169.63 and 199.71. The reference varied between runs and was faster in both.

The attention replay cache retains up to 1,024 graphs. In a 4,090-output-token run from the Japan prompt, the previous 256-entry cap filled, while the larger cap retained 540 graphs. A warm candidate/control comparison was 128.94/123.13 tokens/s with identical generated IDs and acceptance counts. Reported process footprints were approximately 810.8/791.3 MB; these counters exclude or account differently for file-backed mappings and do not establish total unified-memory use. One thermally ineligible run was excluded.
