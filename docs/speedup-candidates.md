# Speedup candidates

December 19, 2026 · from a read of the recorded trials, not from new runs

This page lists places where a speedup could be tested and what the existing measurements say about each. **Nothing here was measured for this page.** Every size is an estimate derived from numbers already in the linked reports, and each candidate names the test that would confirm or reject it. Check [experiment decisions](experiments.md) before starting one, and follow [benchmark acceptance](benchmarks.md#how-to-claim-a-result) when measuring it. All figures are from the 48 GiB M5 Max.

## What the record says first

Kernel work on Qwen4 prefill is close to exhausted at the current design. Six trials on December 13 each moved the cooled 65,536-ID tool request by 0–3%: [narrow Q4 expert tiles](adapter-qualification.md#narrow-q4-expert-tiles) (2.9%), [narrow NVFP4 accumulators](adapter-qualification.md#narrow-nvfp4-attention-accumulators) (2.1%), [parallel expert offsets](adapter-qualification.md#parallel-expert-offsets) (none at 64K), [sparse index selection](adapter-qualification.md#sparse-index-selection) (26 ms), [narrow MPP projections](adapter-qualification.md#narrow-mpp-projections) (36 ms) and [shift and pack](adapter-qualification.md#qwen4-prefill-and-tool-latency) (0.9%). Their savings overlap. The larger remaining gains are likely in work that is skipped, not work that is done faster, and in paths that have not been profiled at all.

## Candidates

| # | Candidate | Evidence | Possible size | Test |
| ---: | --- | --- | --- | --- |
| 1 | Keep Qwen4 prefix state across restarts and model switches | A cold 65,532-ID tool request takes 11.46 s and an exact retry 0.12 s ([final build](engine-audit.md#final-build)). A restart or a switch clears the state. SSD spill is listed only as a [proposal](qwen4.md). | About 11 s on each affected request. No change in steady state. | Write the existing 8,192-position save points to disk, reload after a restart, and require the same output IDs and draft statistics as a fresh engine with the same chunk boundaries. Record write rate, disk use and footprint. |
| 2 | Decode at long context | DFlash2 decodes 286–312 IDs/s on short prompts ([draft methods](engine-audit.md#draft-methods)), 117 IDs/s at 4,100 prompt IDs ([attention gate](engine-audit.md#combining-attention-partitions)) and streams 146–155 IDs/s on the 64,000-ID guide ([extended workloads](engine-audit.md#short-and-extended-workloads)). The only per-kernel decode profile used a four-ID prompt on December 8 ([decode profile](decode-profile.md)). | Unknown until profiled. Attention over selected blocks is the likely cost. | Run the [profiling regression's](engine-audit.md#measuring-speculative-decoding) per-dispatch timing at 4,100, 16,384 and 65,532 prompt IDs with BF16 KV and six rows. These workloads differ in text, so compare kernel shares, not the rates above. |
| 3 | Dense attention between 1,024 and 2,051 keys | In the [gate trial](engine-audit.md#combining-attention-partitions) decode ran at 142–149 IDs/s at 1,624 prompt IDs and 163–164 at 2,052, where sparse selection starts. | Up to about 15% in that range, if the dense kernel is the cause. | The prompts are prefixes of different lengths, so first compare accepted and proposed counts at both lengths. If acceptance is similar, time the dense and selected kernels on the same keys. Any routing change must keep [single-row reductions and end blocks](qwen4-verification.md). |
| 4 | Prefill profile on the deployed BF16 path | The [profile](engine-audit.md#prefill-profile) is from NVFP4 KV at #156: 128 × 64 projections 4.34 s, routed Q4 gate, up and down 4.34 s, selected attention 2.31 s and DeltaNet scan 1.59 s of 17.04 s instrumented. Already item 2 under [next](current-status.md#next). | Low single digits per kernel, on the record above. | `tools/profile_prefill.py` on the 65,532-ID service request with the service settings. |
| 5 | Trellis prefill by expanding once per chunk | oQ3h reaches the first ID in 7.93 s against 1.22 s for the primary at 6,184 IDs ([matched results](trellis.md#matched-first-id-results)). The [trials](trellis.md#what-we-tried) covered 2–16 rows per tile decode, not a single expansion to scratch followed by the dense product the primary uses for Q8. | Possibly several times faster on oQ3h and oQ4h. No effect on the primary. Costs scratch. | Expand one layer's tiles to scratch per chunk, compare all 32 IDs in both launch orders, and record scratch against the 6 GiB limit. |
| 6 | The gap between opening an engine and switching over HTTP | `qd_engine_open` takes 0.50 s on the BF16 primary with a warm file cache ([starting a model](engine-audit.md#starting-a-model)). A switch takes 4.65–5.47 s ([explicit selection](adapter-qualification.md#explicit-model-selection)). Read-ahead and parallel page touches were [dropped](adapter-qualification.md#switching-costs), and no report breaks the gap down. | Up to about 4 s per switch if it is mostly page-in of evicted weights. | Time each phase of one switch: close, tokenizer, map, bind, prewarm, residency, first chunk. Record page-ins. |
| 7 | Drafting and host time per DFlash2 block | On code, verification GPU time was 704.6 ms of about 890 ms of decode for 255 IDs ([draft methods](engine-audit.md#draft-methods)). That leaves about 21% for drafting, state restoration and host work. | At most about 20%, and less in practice because drafting already overlaps. | Extend the `QUENCH_PROFILE_DRAFT` counters to separate drafting, host and wait time per block, on the same three prompts. |
| 8 | Copied drafts for Nemotron-H and Qwen3.5 | Neither drafts ([adapter matrix](runtime.md#running-a-model)). Copies took Qwen4 from 124.6 to 481–486 IDs/s on repeated text and did nothing for novel text ([how many IDs to copy](engine-audit.md#how-many-ids-to-copy)). Dust 9B writes repetitive Sand3D Python. | Large on repetitive output. None elsewhere. | Port the eight-ID match and a multi-row verifier, and require the plain greedy IDs on every prompt. Measure a novel-text prompt too, where rejected rows cost time. |

## Smaller leads

- **Decode after large prefill chunks.** Plain decode ran at 83–86 IDs/s after 512- and 2,048-row chunks against 91–93 after 8-row chunks on the two longer prompts. Thermal state differed between runs and the report [leaves it unexplained](native-engine.md#in-the-engine). Repeat with cooling before treating it as real.
- **Two submissions per MTP block.** Verification waits for a host round trip because its PLE rows depend on the guesses ([follow-up](native-engine.md#follow-up-on-the-original-port)). The [decode profile](decode-profile.md#host-phases-per-token) puts encode plus commit-to-start near 0.35 ms per token, so the bound is small.
- **Streaming Qwen3-TTS audio.** First audio is ready after 0.20–0.24 s and a four-second sentence returns in 0.80 s ([Qwen3-TTS](qwen3-tts.md)). Streaming changes when the listener hears the start, not the total time. It is already item 9 under [next](current-status.md#next).
- **Settings under sustained load.** Uncooled 65,536-ID runs took up to 23 s against 11.5 s cooled ([intermediate chunks](adapter-qualification.md#qwen4-intermediate-prefill-chunks)). The request comparisons behind the service's chunk size and row ceiling used cooled launches. Whether the same choices win at fair thermal state has not been measured.

## Suggested order

1. Run candidates 2 and 4 first. Both are measurements, both fit one exclusive window, and they decide whether 3 and 7 are worth building.
2. Decide candidate 1 separately. It is a feature with its own correctness surface (state equality after reload), and its gain shows after restarts and switches, not in the matched benchmark.
3. Take candidate 6 next if model switching is frequent in daily use, and candidate 5 only if a trellis export is wanted as a primary for its memory saving.
4. Leave candidate 8 until a workload on those adapters shows repeated text.

## Not candidates

These were considered and are already settled in the record. Do not repeat them without a new reason.

- 4,096-row prefill chunks: slower at 65,536 IDs and changed output IDs ([prefill and tool latency](adapter-qualification.md#qwen4-prefill-and-tool-latency)).
- MTP depth three and adaptive depth ([generation trials](experiments.md#qwen4-generation)).
- Removing Q8 weight expansion: an upper bound of 1.83% of prefill ([prefill profile](engine-audit.md#prefill-profile)).
- Fusion that only removes short dispatches: a step's fixed cost is 1–2 µs ([decode profile](decode-profile.md#gpu-time-by-kernel-group)).
- Overlapping the PLE read with layer 0: only about 0.2 ms of GPU work precedes it ([decode profile](decode-profile.md#decode-in-different-machine-states)).
- Metal 4.1 as the default: medians within 0.2% ([language target](engine-audit.md#choosing-the-language-target)).
- Porting Qwen3-ASR or Supertonic for speed: both already run faster than needed on the CPU ([removing ONNX Runtime](speech.md#removing-onnx-runtime)).
