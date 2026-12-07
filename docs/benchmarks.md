# Reference performance and acceptance

The first performance question is how soon a user gets a useful response from the exact oQ4 on a 48 GiB M5 Max. The proposed first speed target is **12.0 seconds to the first tool delta on a 64K prefix-cache miss**, with correct arguments, matched precision, and comparable peak memory. A successful comparison against a current oMLX build establishes a result for this workload.

## Existing oMLX measurements

The December 6, 2026 matched comparison used an 18-core CPU, 40-core GPU M5 Max MacBook Pro, macOS 27.2.1, and the local oMLX build at `b7a08502be611891f2bfc18639f2b796825fcbb3`. The figures below are medians for the Python 3.15.2 JIT-off arm, with two runs. The model was loaded, MTP and SSD embedding offload were enabled, prefill used 16-bit activations, packed KV was disabled, and the server had one request slot and a 28 GiB memory guard. “Cold” here means a prefix-cache miss with the model already resident. Model loading is a separate measurement.

| Workload | First visible token or tool delta | Decode throughput | Peak process footprint |
| --- | ---: | ---: | ---: |
| Short writing | 0.154 s | 158.86 tokens/s | 22.795 GiB |
| 8K coding, cold prefix | 1.671 s | 155.27 tokens/s | 23.519 GiB |
| 8K coding, warm prefix | 0.144 s | 177.76 tokens/s | 22.927 GiB |
| 64K tool retrieval, cold prefix | **13.413 s** | — | 25.846 GiB |
| 64K tool retrieval, warm prefix | 0.980 s | — | 25.013 GiB |
| 768-token guide, warm 64K context, one request | 0.334 s | **146.75 tokens/s** | 26.208 GiB |

The two cold 64K runs took 13.163 and 13.663 seconds. The 12.0-second goal would reduce median latency by about 10.5%. Cold and warm tool requests returned the expected call in all seven runs across the three comparison arms, and measured runs produced zero host swapouts. The [Q6 sizing table](qwen4.md) uses a separate two-slot study with affine 8-bit KV. Those footprints estimate the effect of larger weights under that study’s settings.

## Where to optimize

- **Long prompt.** In a separate 64K trace, the GPU was active for about 92% of the 13.84-second first-token window. Instrumented stage timings put routed experts, Gated DeltaNet, and sparse attention ahead of the embedding lookup. Test grouping prompt tokens assigned to the same expert to reuse packed weights. Measure routing and scatter costs, GPU time, and end-to-end latency at the same activation precision.
- **Generation.** Compare non-speculative decoding first, then measure MTP with matched sampling and verification settings. Report accepted output tokens per second, draft acceptance, and time spent verifying. Test cache growth, rollback after a rejected draft, and continued generation on the same conversation.
- **Memory and I/O.** Track peak physical footprint, Metal allocations, page reads, and swap writes. Record cold and warm SSD cache behavior. A proposed CPU/GPU split is worthwhile when the combined workload improves measured latency or throughput within budget.

Earlier trials at oMLX revision `882afa12` put the optimization opportunity in perspective. A 16-bit sparse-attention change improved an isolated 32K kernel test by about 7%, while end-to-end 64K ranges overlapped. A bit-identical expert down-projection tile was estimated to save about 61 ms in one 64K request. An 8-bit activation experiment reduced the two-run mean cold latency from 14.263 to 11.690 seconds and changed greedy wording. Keep 16-bit activations for the primary speed comparison.

## How to claim a result

1. Pin the checkpoint, tokenizer and chat serialization, engine revision, OS, hardware, model settings, and prompt token IDs. Record KV precision, MTP settings, context, prompt-cache state, output budget, and active request count.
2. Compare token IDs with the reference tokenizer. Check base logits with a documented numerical tolerance and inspect greedy output at divergence points. Include multi-turn chat, tool arguments, long-context retrieval, and both accepted and rejected speculative drafts. Check that prefix reuse restores the same conversation state.
3. Run the native candidate and the then-current oMLX baseline sequentially on the same Mac. Alternate their order, warm each as specified, and record repeats and ranges. Use isolated cache directories, distinguish process start from prompt-cache misses, and release the machine’s memory between engines.
4. Report client time to first visible token or tool delta, steady-state decoded tokens per second, end-to-end response time, physical footprint, swap deltas, and correctness. Include a short chat, cold and warm 8K coding, cold and warm 64K retrieval, a fixed-length guide, and an overlap run reported separately.
5. A speed result needs repeatable improvement under equivalent conditions. Report the workload and precision with the result. Treat native oQ6 capacity, oQ6 quality, and oQ6 speed as separate measurements. Publish reusable fixtures and a baseline manifest alongside any public performance claim.
