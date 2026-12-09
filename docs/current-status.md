# Current implementation and performance

Status as of December 8, 2026, after merged PRs #37–#42 (main at `c55e913` when this summary was written). This page summarizes the results; the linked reports retain the configurations and earlier measurements. The original design and stage-gate reports are historical, not a description of everything implemented today.

## What runs

The local engineering runner loads the installed `TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp` checkpoint and generates greedy tokens from supplied token IDs. Python orchestrates the request, and the native library reads each step's file-backed PLE rows concurrently; Metal executes the model's embedding, 40 layers, output projection and optional checkpoint MTP draft head. `build/quench-generate` now serves a request from token IDs to token IDs with no Python in the process, for prompts and outputs up to position 65,536, including the sparse attention over selected index blocks from 2,052 keys (bit-identical to Python where tested, up to 32,771 keys); its IDs match the Python-driven runner's, and it starts about 0.15 s sooner per process. The native library parses the checkpoint index and shard headers and binds the backbone and MTP weights to the decode graph; the C inspector uses the same parser. The ordinary verifier processes one target row at a time. Batched verification and a restricted draft vocabulary are separate, opt-in experiments; the target verifier still uses the full vocabulary. The engine is being moved from Python into C and Metal. Below 1,024 tokens without MTP, greedy decode steps now run in a native C loop that matches the Python runner bit for bit in the tested configurations and decodes 5–6% faster on the coding and reasoning prompts. MTP also runs in C there. With depth 2, batched verification and the 32,768-ID draft vocabulary, the C loop measured 178.4 and 176.4 tok/s on the coding and reasoning prompts, against 154.3 and 153.6 in Python (five alternating pairs each). Merging each block's rollback, head fold and drafts into one submission then raised them to 182.2 and 181.7 tok/s. Encoding the graphs at setup instead of on first use measured 189.1 and 190.3 tok/s against 184.3 and 183.4 in the same session. Prompts of up to 1,023 IDs are now also prefilled in C, which brought the first ID from about 0.61–0.73 s to 0.48–0.59 s on those prompts. Making the mapped checkpoint resident during setup then brought it to 0.17–0.25 s, with setup 0.36–0.58 s longer. Encoding each batched verification while its drafts run measured 189.7 and 191.6 tok/s against 187.9 and 188.6 (`--no-overlap`, six pairs each). [Commands and numerical tests](fixed-token-generation.md) · [Batched verification](experimental-verifier.md) · [Draft vocabulary](draft-vocabulary.md) · [Native engine](native-engine.md)

`quench-generate` now prefills in chunks of up to 2,048 rows by default. That reaches the first ID 19 times faster than with 8-row chunks: 1.16 s against 22.0 s for a 4,100-ID prompt. Its accuracy against pinned oMLX is within oMLX's own variation across chunk sizes. [Large chunks](native-engine.md#in-the-engine)

This is not yet a standalone production server: tokenization, chat and tool parsing, general sampling, streaming API, multi-session serving, general model support and the full native 64K tool-request performance gate remain work to do. The project uses CPU orchestration and Metal GPU execution, not the Neural Engine. The earlier ANE exploration did not establish a useful advantage for this workload; no ANE path is being pursued based on those tests.

## Matched decode results

These are fixed-token, greedy engineering tests on the 48 GiB M5 Max using the installed oQ4 MTP checkpoint and oMLX pinned at `9f86abb`. Both arms used the same inputs and generated the same complete token IDs in every pair. Quench used depth-2 MTP, experimental batched verification and the opt-in 32,768-ID draft vocabulary. Rates are median output tokens per second, not server throughput or time to first token.

| Workload | Output tokens | Alternating pairs | Quench MTP | oMLX MTP |
| --- | ---: | ---: | ---: | ---: |
| Coding | 64 | 3 | 157.88 | 154.21 |
| Reasoning | 64 | 3 | 152.61 | 160.69 |
| Coding | 256 | 2 | 158.57 | 180.61 |
| Reasoning | 256 | 2 | 159.55 | 178.95 |

Quench won all three coding pairs at 64 outputs, but oMLX led the other comparisons. These small samples do not establish a general lead, universal token parity, or production serving performance. The restricted draft head covers leading token IDs, not a probability-ranked vocabulary; reduced acceptance can offset its savings. Both experimental options remain off by default. [Detailed shortlist results](draft-vocabulary.md)

Earlier long-context comparisons, with attention replay but before the draft shortlist, also matched all output IDs: a 1,000-token prompt and 256 outputs ran at 146.50/146.08 tokens/s in Quench versus 190.96/276.93 in oMLX; a 2,050-token prompt and 64 outputs ran at 117.25/121.61 versus 169.63/199.71. Each comparison had two pairs and the reference varied substantially. [Attention replay and configuration](attention-replay.md)

A separate 4,090-output comparison raised the replay graph cap from 256 to 1,024: the control filled 256 entries and the candidate retained 540; warm candidate/control rates were 128.94/123.13 tokens/s with identical IDs and acceptance. Reported process footprints were about 810.8/791.3 MB, but mapping and allocation accounting differs across engines and does not establish total unified-memory consumption. One thermally ineligible run was excluded. [Attention replay](attention-replay.md)

The combined integration suite passed `make test forward-test` with the project Python environment after the changes were integrated. These results are specific to the recorded checkpoint, machine, revisions and workloads. Fresh comparisons should pin the revisions, settings, token IDs and prefill schedule, alternate fresh processes, check complete outputs and record temperature, memory, swap and timing conditions. Keep decode, first-token and full-request timings distinct. [Benchmark protocol and acceptance](benchmarks.md)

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

Prioritize measured GPU work and submission overhead on representative coding, reasoning, long-prompt and long-output cases. Test a specialized two-row path only with complete token/state parity and matched reference runs; investigate acceptance and batching costs before changing defaults. Recheck the reference version, thermal conditions and memory accounting before making a speed claim. Full 64K tool-call latency, production usability, wider correctness coverage, and a comparable memory measurement remain open. Keep the original [acceptance criteria](benchmarks.md) separate from the decode results above.

Detailed local experiment artifacts, including the combined 64- and 256-output summaries, are under `~/Documents/Codex/2026-12-07/mac-inference-plan/step3/` on the measurement machine. They are not portable repository fixtures. The linked reports contain the main reproducible findings; model files and bulk traces are not committed here.
