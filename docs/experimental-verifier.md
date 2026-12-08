# Experimental batched verification

`--experimental-batch-verify` remains opt-in. At draft depths 1–3, verification retains each row's DeltaNet convolution and recurrent state, then restores the accepted prefix on rejection. PLE history and the live attention-cache length are restored to the same prefix. Wider blocks retain the existing checkpoint-and-replay fallback. The canonical verifier still checks one token at a time.

On the 48 GiB M5 Max with the installed Qwen4-35B-A3B oQ4 MTP checkpoint and pinned oMLX `9f86abb`, five alternating 64-token pairs at depth 2 gave these median decode rates (tokens/s):

| Prompt | Quench ordinary | Quench experimental MTP | oMLX ordinary | oMLX MTP |
| --- | ---: | ---: | ---: | ---: |
| Japan | 84.93 | 101.49 | 108.06 | 128.13 |
| Coffee | 85.21 | 95.23 | 109.31 | 103.85 |

All four configurations returned the same greedy IDs in those pairs. These are short fixed-token requests, not server throughput. The MTP path is faster than ordinary Quench on these samples, but does not beat either the fastest oMLX configuration or the project's full performance gate.

On a separate 2,050-token repeated prompt, one depth-3 comparison across the first sparse-attention boundary returned identical IDs in ordinary and experimental Quench (62.03 versus 76.42 tokens/s). This is one sample, not a comparison with oMLX.

Broader correctness remains open. A 64-token coding continuation diverged from pinned oMLX at token 20 in ordinary Quench and experimental MTP alike. The short-context BF16 attention and projection corrections made a separate reasoning continuation match for all 64 tokens, but did not fix the coding continuation. Do not infer general oMLX token parity from the passing samples.

Two warmed pairs on that coding continuation compared the short-context corrections with the preceding batched verifier. First-token time improved from 0.465–0.467 s to 0.432–0.435 s, while decode declined from 127.38–127.40 to 123.32–124.55 tokens/s. Both versions emitted the same tokens; the corrected path made one additional draft attempt. The first control in the three-pair sequence was cold, so these ranges are not a five-pair gate.
