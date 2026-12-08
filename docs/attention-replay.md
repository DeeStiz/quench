# Short-context attention replay

For short dense attention, Quench retains the layer's Metal operations and refreshes the append and attention positions before replay. This applies only to one-row decode or verification with up to four rows, positions below 1,024, and caches without a sparse index bank. Other paths use ordinary encoding. Saved parameter buffers are updated only between completed submissions. Operations eligible for replay must have exactly the expected append and dense-attention position parameters and must not use temporary CPU uploads.

On the 48 GiB M5 Max with the installed Qwen4-35B-A3B oQ4 MTP checkpoint, three fresh-process alternating 64-token pairs against pinned oMLX `9f86abb` produced these median decode rates (tokens/s):

| Prompt | Quench ordinary | Quench experimental MTP | oMLX ordinary | oMLX MTP |
| --- | ---: | ---: | ---: | ---: |
| Japan | 101.17 | 105.08 | 107.46 | 130.64 |
| Coffee | 101.78 | 105.22 | 109.16 | 102.68 |
| Coding | 101.10 | 144.71 | 109.34 | 161.21 |
| Reasoning | 101.23 | 144.23 | 109.56 | 155.28 |

All configurations returned identical greedy IDs in these pairs. One Japan pair was replaced because compilation overlapped the original run. Quench MTP exceeded oMLX MTP on this Coffee sample, but oMLX ordinary was faster; oMLX MTP remained faster on coding and reasoning. These short fixed-token runs do not establish server throughput, general token parity, or completion of the full performance gate. The process-footprint counters do not measure file-backed model mappings and MLX allocations comparably.

Against the previous Quench implementation, coding and reasoning matched IDs and draft acceptance for 64 outputs at depths 1–3 and 256 outputs at depths 2–3. A 1,000-token prompt followed by 64 outputs crossed the 1,024-token transition with matching results, and a 2,050-token prompt followed by 16 outputs matched in one long-context sample. A GPU test checks that saved parameters update before replay and validates out-of-range parameter access.
