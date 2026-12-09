# Current implementation and performance

Status as of December 8, 2026, with main at `78995d4` (PRs through #77). This page summarizes what runs and what has been measured. The linked reports keep the configurations and earlier measurements. The original design and stage-gate reports are historical: they record decisions as they were made, not everything implemented today.

## What runs

`build/quench-generate` serves one greedy request for the installed `TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp` checkpoint on the 48 GiB M5 Max. It takes token IDs in and gives token IDs out, with no Python in the process. [Commands](fixed-token-generation.md) · [Native engine](native-engine.md)

- **Loading.** C parses the checkpoint index and shard headers, maps the weights and binds them to the graph. The same parser serves the `build/quench` inspector. Setup prewarms the graphs and makes the mapped weights resident.
- **Prefill.** C prefills in chunks of up to 2,048 rows (`--chunk`, default 2,048). The native library reads each chunk's file-backed PLE rows concurrently. A scratch limit, 6 GiB by default, stops a graph before submission if it would need more memory.
- **Decode.** Greedy decoding runs in a native C loop that replays saved graphs, with optional MTP drafting at depths 1 to 3. `build/quench-generate` decodes requests for 32 or more IDs with depth-2 MTP, batched verification, the 32,768-ID draft vocabulary and copied drafts. It decodes shorter requests plainly, because the draft head's setup costs more than it saves there. `--mtp 0` decodes plainly. With an explicit `--mtp N`, single-row verification is the default and batched verification, the draft vocabulary and copied drafts are opt-in. The target verifier always uses the full vocabulary.
- **Context.** Requests stay below position 65,536. From 2,052 keys, attention is sparse over selected index blocks.

- **Chat server.** `build/quench-server` serves OpenAI-compatible chat completions over the same engine: a C tiktoken tokenizer and chat renderer matched against the checkpoint's own, streamed reasoning and text, Qwen4 tool calls, stop handling, and prefix reuse that continues a conversation from the previous turn's state. [Chat server](server.md)

**Not built yet:** sampling (decoding is greedy only), concurrent or multi-session serving (one set of attention caches, one request at a time) and general model support. The full native 64K tool-request performance gate is also not done. The project uses CPU orchestration and Metal GPU execution, not the Neural Engine; the earlier ANE exploration found no useful advantage for this workload.

## How correctness is checked

- **Against the Python reference, bit for bit.** The Python runner the engine was ported from is kept in `tests/reference/` as a test oracle only. The parity tests compare each C graph with it op for op (kernel, parameters, buffers, barriers), then compare the output token and every state buffer bit for bit. That covers decode, MTP with both verifiers, and prefill chunks from 1 to 2,048 rows, from dense attention to sparse. It is verified to 32,771 keys.
- **Against pinned oMLX (`9f86abb`), for accuracy.** The goal is accurate output, not matching MLX's arithmetic. `tools/check_accuracy.py` compares logits (KL, the largest difference, greedy picks) and the per-layer error of one-row decode steps. It judges them against oMLX's own differences across chunk sizes. With 2,048-row chunks, all three long prompts passed (2,052, 3,000 and 4,100 IDs); every greedy disagreement was a near-tie, as oMLX's own are. [Accuracy method](fixed-token-generation.md) · [Results](native-engine.md#in-the-engine)

## Current performance

These are single-machine engineering measurements in fresh processes, not server throughput.

| Measurement | Result | Conditions |
| --- | --- | --- |
| Decode, depth-2 MTP | 204–206 / 154–158 / 126–127 / 143–144 tok/s | 120 IDs / 3,000 code / 4,100 document / 8,300 repeated; batched verification and the 32,768-ID draft vocabulary |
| Decode, plain | 113 / 95–97 tok/s, then +7.5–13% past 2,052 keys and +2–3% from [overlapped steps](baseline.md#plain-decode-overlap) (114–116 / 107–108 / 105–106 tok/s at 120 / 4,100 / 8,300 IDs) | 120 IDs / 2,100–8,300 IDs; Phase 0 figures, then the [sparse decode change](baseline.md#sparse-attention-decode) measured at thermal state fair |
| First ID | 0.07 / 0.70 / 1.15 / 2.19 / 13.7 s | 120 / 2,100 / 4,100 / 8,300 / 65,000 IDs, 2,048-row chunks (65,000: [64K prefill](baseline.md#64k-prefill); the rest Phase 0). With MTP the head is now primed in one fold per chunk, within 0.04 s of these ([prefill graph](native-engine.md#prefill-graph)) |
| Peak footprint at 65,000 IDs | 5.4 GiB | oMLX: 22.5 GiB |

Against oMLX 0.8.6rc1 in the same harness: Quench decodes short prompts faster and long ones 3–6% slower plain; with MTP head drafts it is 16–43% faster, but oMLX's drafts copied from repeated context put it ahead on repetitive text. With `--copy-drafts` (up to seven copied drafts per block), Quench drafts from repeated context too and leads on all four prompts measured (125–285 tok/s against 98–202; [copy drafts](copy-drafts.md)). Quench reaches the first ID sooner at every length measured, including 65,000 IDs (17.7 s against 19.6–20.3 s). [Baseline against oMLX](baseline.md)

[Decode loop and MTP measurements](native-engine.md) · [Large-chunk prefill](native-engine.md#in-the-engine)

## Matched decode results

These comparisons were made after PRs #37–#42, when Python still orchestrated decoding. They predate the native C loops, which now decode these prompts at about 188–192 tok/s, and no matched oMLX comparison has been run since. They are fixed-token, greedy engineering tests on the 48 GiB M5 Max using the installed oQ4 MTP checkpoint and oMLX pinned at `9f86abb`. Both arms used the same inputs and generated the same complete token IDs in every pair. Quench used depth-2 MTP, experimental batched verification and the opt-in 32,768-ID draft vocabulary. Rates are median output tokens per second, not server throughput or time to first token.

| Workload | Output tokens | Alternating pairs | Quench MTP | oMLX MTP |
| --- | ---: | ---: | ---: | ---: |
| Coding | 64 | 3 | 157.88 | 154.21 |
| Reasoning | 64 | 3 | 152.61 | 160.69 |
| Coding | 256 | 2 | 158.57 | 180.61 |
| Reasoning | 256 | 2 | 159.55 | 178.95 |

Quench won all three coding pairs at 64 outputs, but oMLX led the other comparisons. These small samples do not establish a general lead, universal token parity, or production serving performance. The restricted draft head covers leading token IDs, not a probability-ranked vocabulary; reduced acceptance can offset its savings. Both options were off by default when these comparisons were made. [Detailed shortlist results](draft-vocabulary.md)

Earlier long-context comparisons, with attention replay but before the draft shortlist, also matched all output IDs: a 1,000-token prompt and 256 outputs ran at 146.50/146.08 tokens/s in Quench versus 190.96/276.93 in oMLX; a 2,050-token prompt and 64 outputs ran at 117.25/121.61 versus 169.63/199.71. Each comparison had two pairs and the reference varied substantially. [Attention replay and configuration](attention-replay.md)

A separate 4,090-output comparison raised the replay graph cap from 256 to 1,024: the control filled 256 entries and the candidate retained 540; warm candidate/control rates were 128.94/123.13 tokens/s with identical IDs and acceptance. Reported process footprints were about 810.8/791.3 MB, but mapping and allocation accounting differs across engines and does not establish total unified-memory consumption. One thermally ineligible run was excluded. [Attention replay](attention-replay.md)

The combined integration suite passed `make test forward-test` with the project Python environment after the changes were integrated. These results are specific to the recorded checkpoint, machine, revisions and workloads. Fresh comparisons should pin the revisions, settings, token IDs and prefill schedule, alternate fresh processes, check complete outputs and record temperature, memory, swap and timing conditions. Keep decode, first-token and full-request timings distinct. [Benchmark protocol and acceptance](benchmarks.md)

The fastest configuration measured is depth-2 MTP with batched verification, the 32,768-ID draft vocabulary and `--copy-drafts`: a geometric mean of 199 tok/s over the four prompts against 114 plain ([fastest configuration](baseline.md#fastest-configuration)). It is the default in `build/quench-generate` for requests of 32 or more IDs. Below that, plain decoding finishes sooner: the head adds about 0.1 s of setup and 0.55 GB of peak memory, and at 120 prompt IDs the two break even between 16 and 32 IDs.

## Experiments and findings

| Direction | What was learned |
| --- | --- |
| Batched MTP verification and attention replay | Retaining state and replaying eligible short-row attention improved tested workloads. Rollback includes DeltaNet, PLE history and attention state; batched numerical behavior needs continued parity testing. Replay has bounded context and graph-cache limits. |
| Restricted draft vocabulary | The 32,768-ID option helped some short requests, but acceptance and gains varied; fixed depth 3 remained slower in the tested comparisons. The full target head remains authoritative. |
| PLE reads | PLE rows depend on token and two-token history. A row LRU, direct mapping alternative and threaded prefetch did not provide a reliable win; tested prefetch was roughly 2–3% slower on coding and reasoning. Avoid assuming a token-only cache is correct. Reading the current step's rows concurrently in C raised decode from 67.5 to 94.5 tokens/s (medians) on fresh prompts with uncached rows. It was within noise when the rows were cached. [Measurements](decode-profile.md#concurrent-ple-row-reads) |
| Expert projections | Selected expert overlap and grouped expert reuse were roughly 3–5% slower in tested runs. Fused expert gate/up and several hyper-connection fusions showed noise or mixed, small gains despite numerical checks. |
| Kernel and scheduling variants | Vector-width, threadgroup-size and aligned-read variants, chained draft steps, and a dynamic recent-high-ID shortlist did not show a consistent material win. Their results are workload-specific, not proof that all related approaches fail. |
| Submission and barriers | A synthetic no-op target graph measured 1,293 dispatches and 927 barriers: median 1.899 ms versus 1.566 ms without barriers. Removing required dependencies is not correct and this is not a measurement of realizable savings. |
| Two-row target execution | A measured two-row target was slower than the specialized three-row path (13.95 vs 13.56 ms median). A dedicated two-row fusion prototype was started but was not tested or merged. |

The native 256-output coding profile recorded about 1,566 ms warm wall time, including about 1,342 ms of measured GPU submission spans across 417 submissions and 112 ms between submissions. Reference-side timings and GPU traces have different boundaries and instrumentation overhead, so those values are diagnostic, not a direct component-by-component comparison. Local raw traces contained environment information and were removed; derived evidence is recorded in the experiment archive.

## Where to go next

1. **Shorten the decode dependency chain.** The big kernels run near 500 GB/s; small dependent steps hold decode at about 360 GB/s. Three exact hyper-connection fusions gained 0.3–2.7% ([decode kernels](baseline.md#decode-kernels)); larger merges (router, selection and expert GLU; the DeltaNet input chain) are next. MTP acceptance already matches oMLX's ([MTP acceptance](baseline.md#mtp-acceptance)).
2. **Speed up 64K prefill further.** Hyper-connection fusions and a faster block selection brought 65,000 IDs to 13.7 s (0.41–0.45 s per chunk; [64K prefill](baseline.md#64k-prefill)). The oMLX server took about 0.39 s per chunk on its tool request; the routed-expert kernels run at about 30–34 TFLOP/s against about 50 for the dense projections, so their padding and partial tiles are one place to look.
3. **Cut MTP host time.** Mapped PLE reads cut the host gap by 15–20% ([MTP host time](baseline.md#mtp-host-time)); the rest is two submissions' launch and wake latency per block.

The archived Step 0 bundle and the December 7 local artifacts no longer exist; the pinned reference is now the oMLX 0.8.6rc1 release ([setup](fixed-token-generation.md#checking-a-completion)). The linked reports contain the main reproducible findings; model files and bulk traces are not committed here.
