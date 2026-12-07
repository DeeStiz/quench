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

### Baselines still to measure

Record these on the same oMLX build before comparing a native engine.

- **64K stage shares.** Record each stage’s share of the cold 64K first-token window, and what the non-GPU time consists of. The kernel gate needs both, and the existing trace only ranks the stages.
- **Decode profile.** Measure the GPU-active share and time by stage during the short writing and 768-token guide workloads, with MTP on and off. At the measured throughputs an accepted token takes roughly 6 to 7 ms, so fixed cost per step matters more here than in a long prompt.
- **Model load.** Measure process start to ready and process start to first token, with the checkpoint in the file cache and after it has been evicted. Record peak physical footprint during load.
- **Host sensitivity.** Report first-token and throughput medians for all three arms of the December 6 comparison. The spread between them shows how much of each workload depends on host overhead.
- **Repeats.** The two cold 64K runs span 0.5 seconds, about 3.7% of the median. Run enough repeats that the range is small beside the 10.5% improvement the target asks for.

## Where to optimize

- **Long prompt.** In a separate 64K trace, the GPU was active for about 92% of the 13.84-second first-token window. Instrumented stage timings put routed experts, Gated DeltaNet, and sparse attention ahead of the embedding lookup. Test grouping prompt tokens assigned to the same expert to reuse packed weights. Measure routing and scatter costs, GPU time, and end-to-end latency at the same activation precision.
- **Generation.** Compare non-speculative decoding first, then measure MTP with matched sampling and verification settings. Report accepted output tokens per second, draft acceptance, and time spent verifying. Test cache growth, rollback after a rejected draft, and continued generation on the same conversation.
- **Memory and I/O.** Track peak physical footprint, Metal allocations, page reads, and swap writes. Record cold and warm SSD cache behavior. A proposed CPU/GPU split is worthwhile when the combined workload improves measured latency or throughput within budget.

Earlier trials at oMLX revision `882afa12` put the optimization opportunity in perspective. A 16-bit sparse-attention change improved an isolated 32K kernel test by about 7%, while end-to-end 64K ranges overlapped. A bit-identical expert down-projection tile was estimated to save about 61 ms in one 64K request. An 8-bit activation experiment reduced the two-run mean cold latency from 14.263 to 11.690 seconds and changed greedy wording. Keep 16-bit activations for the primary speed comparison.

## Kernel gate

oMLX at `b7a08502` runs on MLX’s Metal backend and adds its own custom Metal kernels, including ones for Gated DeltaNet, sparse attention, and routed experts. The native runner will use custom kernels too. A speed result therefore depends on kernel design. The host language affects only the time the GPU spends idle.

The 12.0-second target needs 1.41 seconds off the 13.413-second median. With the GPU active for about 92% of the first-token window, non-GPU time is about 1.1 seconds. Kernels must therefore save between 0.3 seconds, if the host removed all of it, and the full 1.41 seconds, if the host removed none.

Run the gate once the loader can read the installed oQ4 tensors, before building the rest of the engine.

1. Write standalone Metal kernels for routed experts, Gated DeltaNet, and sparse attention. Use the checkpoint’s packed weights, its real shapes, and 16-bit activations. Include a variant that groups prompt tokens by expert, with its routing and scatter costs.
2. Time each kernel against the oMLX path for the same stage, on the same tensors and inputs, on the same Mac. Alternate the order and record repeats and ranges. Check that outputs match the [per-layer fixtures](#per-layer-activation-fixtures) within a documented tolerance.
3. Weight each stage’s saving by its share of the 64K first-token window to project the end-to-end saving.

Continue to the engine if the projected kernel saving plus any measured host saving reaches 1.41 seconds. Credit host time only where the host-sensitivity baseline or a non-GPU breakdown supports it, and credit none until then. An isolated 7% kernel gain disappeared end to end in the earlier trials, so treat a projection near the threshold as unproven. If the projection falls short, restate the speed target before building. Decode throughput and model load are the candidates, once their baselines exist.

## Per-layer activation fixtures

Final logits show that a 40-layer model diverged. They do not show where. Record intermediate values from the oMLX reference so the native engine can be checked one layer at a time.

Capture each fixture from the pinned checkpoint and oMLX revision at 16-bit activations, with MTP off and then on. Use fixed prompt token IDs: a short prompt, a multi-turn chat, a tool call, a prompt that produces a rejected draft, and one prompt long enough to exercise sparse attention and prefix reuse. For long prompts, record a fixed set of token positions to bound the size.

oMLX fuses some stages, including the hyper-connections, so an intermediate value may exist only on an unfused path. Record which kernel path produced each fixture. Accept an instrumented run only if its logits and tokens match the uninstrumented run.

| Point | What to record |
| --- | --- |
| Input | Token IDs, embedding output, and the bigram and trigram row IDs and the lookup result at layer 2 |
| Each of the 40 layers | Layer input and output, the hyper-connection inputs and outputs, and the input, incoming state, and output of the Gated DeltaNet or sparse-attention block |
| Each MoE | Block input, router scores, the eight selected expert IDs with their weights, the shared expert’s output, and the combined output |
| State | Gated DeltaNet recurrent state, attention keys and values, and sparse-attention indices after the prompt and after each decoded token |
| Output | The hidden state passed to the output head, logits, and the chosen token |
| MTP | Draft tokens, the head’s own state, and each accept or reject decision |

Run two comparisons. First check each layer in isolation: feed it the recorded input and state and compare its output. Then run end to end and report the first point that differs. The isolated check keeps one early difference from failing every later point.

Compare floating-point tensors within a documented tolerance for each point. Compare token IDs, indices, and draft decisions exactly. Record the margin between the eighth and ninth router scores. When that margin is inside the tolerance, a different expert selection is a near tie: report it separately and continue the isolated checks with the recorded selection. Any other selection mismatch is a failure. Check the CPU reference against the fixtures first, then the Metal backend against both.

The [kernel gate](#kernel-gate) runs before the engine exists, so capture its fixtures first. For the three gated stages, record the full contiguous input, incoming state, and output at the 64K prompt’s real shapes. Sampled positions are not enough to time a kernel. Store all fixtures outside Git with a manifest of the checkpoint, oMLX revision, settings, prompt token IDs, and file hashes. They derive from the model weights, so settle redistribution rights before publishing them.

## How to claim a result

1. Pin the checkpoint, tokenizer and chat serialization, engine revision, OS, hardware, model settings, and prompt token IDs. Record KV precision, MTP settings, context, prompt-cache state, output budget, and active request count.
2. Compare token IDs with the reference tokenizer. Check the [per-layer fixtures](#per-layer-activation-fixtures) and base logits with a documented numerical tolerance, and inspect greedy output at divergence points. Include multi-turn chat, tool arguments, long-context retrieval, and both accepted and rejected speculative drafts. Check that prefix reuse restores the same conversation state.
3. Run the native candidate and the then-current oMLX baseline sequentially on the same Mac. Alternate their order, warm each as specified, and record repeats and ranges. Use isolated cache directories, distinguish process start from prompt-cache misses, and release the machine’s memory between engines.
4. Report client time to first visible token or tool delta, steady-state decoded tokens per second, end-to-end response time, physical footprint, swap deltas, and correctness. Report process start to first token as its own figure. Include a short chat, cold and warm 8K coding, cold and warm 64K retrieval, a fixed-length guide, and an overlap run reported separately.
5. A speed result needs repeatable improvement under equivalent conditions. Report the workload and precision with the result. Treat native oQ6 capacity, oQ6 quality, and oQ6 speed as separate measurements. Publish reusable fixtures and a baseline manifest alongside any public performance claim.
