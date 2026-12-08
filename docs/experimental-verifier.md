# Experimental batched verification

`--experimental-batch-verify` remains opt-in. At draft depths 1–3, verification retains each row's DeltaNet convolution and recurrent state, then restores the accepted prefix on rejection. PLE history and the live attention-cache length are restored to the same prefix. Wider blocks retain the existing checkpoint-and-replay fallback. The canonical verifier still checks one token at a time.

On the 48 GiB M5 Max with the installed Qwen4-35B-A3B oQ4 MTP checkpoint and pinned oMLX `9f86abb`, five alternating 64-token pairs at depth 2 gave these median decode rates (tokens/s):

| Prompt | Quench ordinary | Quench experimental MTP | oMLX ordinary | oMLX MTP |
| --- | ---: | ---: | ---: | ---: |
| Japan | 84.93 | 101.49 | 108.06 | 128.13 |
| Coffee | 85.21 | 95.23 | 109.31 | 103.85 |

All four configurations returned the same greedy IDs in those pairs. These are short fixed-token requests, not server throughput. The MTP path is faster than ordinary Quench on these samples, but does not beat either the fastest oMLX configuration or the project's full performance gate.

On a separate 2,050-token repeated prompt, one depth-3 comparison across the first sparse-attention boundary returned identical IDs in ordinary and experimental Quench (62.03 versus 76.42 tokens/s). This is one sample, not a comparison with oMLX.

Before the short-prefill dispatch and attention corrections, a coding continuation diverged from pinned oMLX at token 20. After those corrections, five alternating 64-token pairs matched across ordinary and MTP configurations on both a coding and a reasoning prompt. Median decode rates were 131.43 and 132.67 tokens/s for experimental Quench MTP, versus 160.08 and 156.84 for pinned oMLX MTP. Median first-token times were 2.02 and 2.18 seconds for Quench MTP, versus 0.99 and 1.05 seconds for oMLX MTP. In one additional run per prompt, all four configurations also matched for 256 output tokens. These samples do not establish general token parity or complete the performance gate.

Four-row affine and vocabulary projections also accelerate depth-3 verification. Across four warmed pairs per prompt, median decode increased from 95.78 to 116.23 tokens/s for coding and from 95.12 to 116.00 for reasoning; tokens and draft acceptance counts matched in every pair. One separate 256-token comparison per prompt matched pinned oMLX at depth 3. Depth 2 remains faster on these tasks.
