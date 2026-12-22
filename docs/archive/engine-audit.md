# Quench engine audit

For the outcomes by subsystem see [experiment decisions](../experiments.md). For the CSV series and timing fields see [reading the trial data](../benchmarks.md#reading-the-trial-data).

December 13–14, 2026 · M5 Max · 48 GiB

The [local service](#local-service) runs the original Qwen4 oQ4 checkpoint with BF16 KV and DFlash2. Its 131,072 positions include the reply. On the [live server](#launchagent-verification), a 131,071-ID prompt took exactly one output ID. A prompt filling the entire context returned HTTP 400.

[Service configuration](#local-service) · [Task quality](#task-results) · [Correctness fixes](#pipeline-checks) · [Performance profiles](#where-the-time-goes) · [Frameworks](#framework-decisions) · [Reproduction](#reproducing-the-service-trials)

## Final build

The deployed build includes the [context-limit fix](#request-handling-and-model-lifetime), [Inkling branch invalidation](#inkling-branches) and [sampled Qwen4 retry fix](#qwen4-sampled-retries) through [PR #179](https://github.com/DeeStiz/quench/commit/6378426b520c122c7a40f901d7d61e66930db522).

We alternated fresh processes and used greedy decoding for both tool-call comparisons. The clock starts after model load when the request goes out and stops at the first fragment of a correct tool call. The local control kept its original configuration. The oMLX comparison matched precision, prompt serialization, draft width and sampling. See the [request data](#reproducing-the-service-trials) for individual trials.

Across four fresh pairs on the [local settings](#local-service), Quench reduced median cold latency by 8.1% against the pre-audit service. Against [oMLX 0.8.6rc2](#matched-65536-token-comparison) on the matched request, it took 10.2% less time. Quench #179 finished first and met the 12 s target in all eight cold pairs. Each new process answered a cold call and a retry. All eight retries also finished first.

| Configuration | Cold times (s) | Cold median | Retry median | Peak through retry |
| --- | --- | ---: | ---: | ---: |
| Local 65,532 IDs, #135 | 12.5049, 12.4492, 12.4655, 12.4658 | 12.4656 s | 130.0 ms | 3.40 GiB |
| Local 65,532 IDs, #179 | 11.4477, 11.5162, 11.4576, 11.4644 | 11.4610 s | 122.5 ms | 5.12 GiB |
| Matched 65,536 IDs, #179 | 11.4627, 11.4522, 11.7935, 11.4180 | 11.4574 s | 160.8 ms | 3.64 GiB |
| Matched 65,536 IDs, oMLX | 12.7451, 12.8159, 12.7732, 12.7226 | 12.7591 s | 1,096.2 ms | 26.23 GiB |

The local setup took 0.60–0.79 s to reach readiness. There was no greeting. For the matched test, time from launch through the greeting was 0.45–5.72 s on Quench and 9.36–11.23 s on oMLX. The timed calls all returned the expected Cedar lookup. The retry figures include each server’s own cache policy.

From process launch through the first tool fragment, the local median was 13.173 s (13.076–13.321) before the audit and 12.139 s (12.069–12.234) on #179. The matched comparison sent a greeting first. Time from launch to its first text was 0.546 s (0.431–5.695) on Quench and 10.378 s (9.340–11.191) on oMLX. The ranges include file cache variation.

In a separate diagnostic, #179 reproduced [all 65,536 input IDs and 28 raw output IDs](#matched-65536-token-comparison) from the oMLX trace, including the stop token. Both calls matched. Quench reported 22.92 GiB of Metal allocations after each call. The recorded oMLX values were 22.67 and 23.07 GiB. GPU wired bytes by process were unavailable. These counters can overlap process footprint. We use the diagnostic for output and allocation checks only.

A separate run on #177 with the same local settings had already reduced the median cold time from 12.489 s to 11.473 s. The [request data](#reproducing-the-service-trials) retain those trials separately.

### Short and extended workloads

We repeated the [short tasks](#short-requests) with separate sets of four alternating pairs. Each cell shows median time to first text and median time to finish in milliseconds. The sum column takes the median of the three elapsed times added within each process. Footprint is the peak across the series.

| Configuration | Code | Reasoning | Copy | Median sum | Peak footprint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local #135 | 89 / 611 | 69 / 620 | 777 / 1,049 | 2.271 s | 2.59 GiB |
| Local #179 | 68 / 500 | 57 / 530 | 599 / 870 | 1.901 s | 4.76 GiB |
| Matched #179 | 72 / 561 | 57 / 532 | 598 / 870 | 1.964 s | 3.28 GiB |
| Matched oMLX | 138 / 793 | 108 / 697 | 817 / 1,195 | 2.715 s | 23.48 GiB |

The three requests took 16.3% less time on the final local configuration than on the original. In the matched comparison they took 27.7% less time on Quench. Each server reproduced its own text. The code and reasoning answers differed between engines, so the short comparison measures delivery time at a fixed 128-ID budget.

The [writing and queued requests](#code-writing-and-queued-requests) followed the two tool calls in each matched process. Times are medians in milliseconds through the first text and through the end of the stream. The review note and garden guide had different wording on the two engines.

| Request | Quench #179 | oMLX |
| --- | ---: | ---: |
| Review note | 84 / 694 | 116 / 449 |
| Python from 8,192 input IDs | 1,308 / 1,361 | 1,533 / 1,644 |
| Python repeat | 1 / 50 | 117 / 203 |
| Guide from 64,000 input IDs | 11,204 / 16,413 | 12,589 / 19,171 |
| Guide repeat | 3 / 4,958 | 889 / 7,209 |
| Guide with second client | 3 / 5,013 | 342 / 6,765 |
| Queued one-word reply | 5,073 / 5,097 | 6,420 / 6,440 |

Median stream rates on the three guides in order were 146.3, 154.8, 153.1 IDs/s on Quench and 116.5, 121.8, 119.5 on oMLX. Peak process footprints across all ten requests reached 4.38 and 26.39 GiB, respectively.

Quench started the note sooner. oMLX finished first with a shorter answer. Both servers made the second client wait for the guide to finish. In the [strict ten-task suite](#task-results), the original and deployed settings each scored 22/30 across three effort levels. Low effort lost one point and extra high gained one at nearly twice the total generation time.

### Memory pressure

We excluded a separate set of eight local pairs on #176 while the build router listed three active devices. The host compressor held 6.54–8.17 GiB. All 40 replies matched earlier signatures. The BF16 processes encountered warning pressure on all eight tool calls and all 12 short requests. The first cold request coincided with 49,404 host swapouts. In the same comparison the pre-audit NVFP4 processes encountered warnings on three short requests and none of the tool calls, with no new swapouts. These are system-wide readings. They show how little headroom can remain with other workloads running.

The service retains BF16 for [accuracy on long inputs](#precision-choice) and caps inactive conversations at 2 GiB. Closing idle simulators or moving builds off the Mac can restore headroom. The [trial log](../../benchmarks/service-2026-12-13.csv) retains each excluded pair as `pressure-local-long` or `pressure-local-short`.

In the first four matched pairs on #177 (`comparison-unprimed`), three oMLX greetings coincided with host memory warnings. The first Quench guide request also coincided with 29,153 swapouts. For the four short pairs (`comparison-primed-short`), we first read the same 2,467 backbone tensors (21,011,529,242 bytes) into the file cache before each launch. Those reads took 0.76–1.77 s. Three oMLX greetings still encountered warnings. In each series only pair three qualified. In both cases it was the one in which oMLX followed another oMLX process. We kept both series separate from the final pairs. All 80 extended requests passed their response checks and each short task reproduced that server's earlier text.

We then launched oMLX three times in succession with empty prompt caches. Only the first greeting encountered a warning. With one separate warmup process before each measured launch on #177 (`comparison-warmup-short`), three pairs qualified. The fourth pair and its repeat both encountered a warning at the measured oMLX greeting. We used this series to choose the warmup for the next build.

For the final matched comparison, we ran two warmup processes before each measured launch. Each loaded the engine about to be timed, answered the greeting and exited. Each used an independent prompt cache. Readiness, first reply and request measurements start with the new process. These results apply to fresh servers on recently accessed model files.

Across the two matched series on #179, the host reported warnings during 10 of 18 untimed oMLX greetings and 0 of 18 on Quench. The host recorded 52,048 new swapouts during those oMLX warmups and none during the Quench warmups. We observed no new swapouts on either engine during the qualifying measured intervals.

The [request log](../../benchmarks/service-2026-12-13.csv) includes the first `final-comparison` pair as `eligible=0`. The oMLX greeting reached warning pressure. The system also added 300 swapouts during the two overlapping streams. Those rows share one memory probe, so count that delta once. We repeated the pair with oMLX first. All 100 extended replies, including the excluded ones, passed the response checks. The four short pairs qualified on their first attempts. Each server reproduced its own earlier response signatures.

## Configuration and timing

Measurements used one engine at a time on the 48 GiB M5 Max, AC power, macOS 27.2.1, Xcode 27.2 and the 27.2 SDK. The GPU router drained the local LaunchAgent and restored it before clients resumed. Thermal readings use the macOS thermal state. A zero swapout delta means the host counter did not increase during the measurement. Process footprint excludes much of the file-backed model. We left process scheduling and the residency policy at their defaults. The Quench server kept its [300 s idle window](../server-lanes.md#idle-wake-up). The on-device allocation counters could be read in diagnostic runs. Per-process GPU wired bytes were unavailable. The oMLX wired limit is a setting, distinct from observed use.

For Qwen4, the [sorted checkpoint hash map](adapter-qualification.md#greedy-output-and-speed) is `1f0464bee6f9170c74f90ad640421fb80f9f33201576ded49e832d9a1a9227ea`. The same hash over the DFlash2 map is `a7b0df5f2de7bfa80da81cbc1508469845190b821ffab3e8110cc40165f9cd9b`. The [tool request](dflash-performance.md#65536-token-tool-request) has sorted JSON SHA-256 `9e69b52150ecda829cb621cea71c593592400634e3ecdf50cf20922d0c8e4ae0`.

Client timings run from the POST to the first correct tool fragment. A cold call follows model load with no usable prompt cache. A warm call repeats it exactly. Process startup is separate. Decode rates use generated IDs after the first divided by decode wall time. These [three fixed tasks](../../tools/adapter_bench.py) ask for a merge sort, an explanation of divisibility and copied records. A fixed output budget checks token equality and timing. It can end before a solution is complete.

## Matched 65,536-token comparison

We paired Quench at PR #167 with the [oMLX 0.8.6rc2 tag](https://github.com/jundot/omlx/releases/tag/v0.8.6rc2) at `640b13b8636de7cfcf0ec0ec9ab467dc4537f99f`. The wheel built from unmodified tagged source had SHA-256 `01bebf1bcfe4c36983cba7ff63b0b46e2e861b925ff7c7d7820c5d7e0f6e7c96`. It ran on [MLX 0.32.5](https://github.com/ml-explore/mlx/releases/tag/v0.32.5). Both servers used the same Qwen4 weights, BF16 KV, greedy decoding, DFlash2 with at most eight target rows, a 65,664-position context and zero presence penalty. Quench used `--chunk 2048 --park-gib 2 --no-autotune --omlx-tool-descriptions`. oMLX had an unquantized draft, one request slot, `--memory-guard-gb 28` and a fresh 8 GB SSD cache directory. The launcher set the initial MLX wired limit to 8 GiB before starting the server. Runtime adjustments were left to oMLX. All five native-kernel availability checks passed.

Four fresh pairs alternated order. Before each process we waited for host memory to settle, at least 45 seconds of cooling and nominal thermals. A short greeting loaded the active model. After at least 10 seconds and a nominal thermal reading, the first call requested Cedar inventory. The next repeated it immediately. The [request data](#reproducing-the-service-trials) keep each timing separate.

A diagnostic pass outside these timing samples checked all 65,536 input IDs (little-endian uint32 SHA-256 `1785255d7f19e759fa0015d3b8d4916b1bed5714ff6e658ab1b93be420565a53`) and all 28 output IDs including the final stop. oMLX excludes the stop when reporting completion length.

| Server | Cold trials in seconds | Cold median | Retry median | Cached IDs on retry | Peak process footprint through cold call |
| --- | --- | ---: | ---: | ---: | ---: |
| Quench | 11.4546, 11.4345, 11.4338, 11.4548 | 11.4445 s | 163 ms | 65,536 | 3.64 GiB |
| oMLX | 12.7697, 12.6605, 12.6379, 12.7122 | 12.6863 s | 1,045 ms | 65,531 | 25.89 GiB |

Quench took 9.8% less time on the median cold call and finished first in all four cold pairs. All 16 tool calls returned the expected inventory lookup. The warm numbers include each engine's own cache policy. From process start through the greeting, Quench took 0.61–5.89 s and oMLX 10.70–13.83 s. Cooldowns ranged from 46.1 to 92.3 seconds. An earlier comparison at PR #156 yielded cold medians of 11.475 s and 12.762 s.

### Code, writing and queued requests

The same fresh processes continued with a short note, a function using one row of an 8,192-ID lookup table and a 64,000-ID prompt for a garden guide. The function and guide were repeated. A third guide run added a second client asking for one word as soon as the guide stream produced its first text. We waited at least six seconds and for nominal thermals before the note and first guide.

The diagnostic confirmed identical input IDs between engines in all ten cases. The Python answers matched through all 14 output IDs including stop. The note first differed at index 17, with 92 and 52 IDs on Quench and oMLX including stop. The guides diverged at index 14. Both reached the 768-ID limit on each request. [Exact prompts and scoring](#reproducing-the-service-trials) distinguish format checks from complete solutions.

| Request | Quench first text / full stream (ms) | oMLX first text / full stream (ms) |
| --- | ---: | ---: |
| Review note | 161 / 762 | 124 / 458 |
| Python, 8,192 IDs | 1,294 / 1,346 | 1,563 / 1,672 |
| Python repeat | 1 / 50 | 116 / 201 |
| Guide, 64,000 IDs | 11,063 / 16,128 | 12,594 / 19,188 |
| Guide repeat | 3 / 4,950 | 901 / 7,203 |
| Guide with second client | 3 / 4,959 | 340 / 6,629 |
| Queued one-word reply | 5,059 / 5,079 | 6,289 / 6,309 |

The sustained rates use 767 IDs divided by client time between the first and last nonempty text events. The limits and sampling settings were the same, but the prose differed. The second client waited for the first request to finish on both servers. Median rates on the first guide, the repeat and the overlapping request were 151.7, 155.1, 154.8 IDs/s for Quench and 116.4, 122.3, 122.0 for oMLX. The replayed Python and guide prompts reused 8,192 and 64,000 IDs on Quench, 8,187 and 63,995 on oMLX. oMLX finished the shorter note first. All 80 requests passed the stated checks. Each engine repeated its own replies across all four trials. Thermal endpoints stayed nominal and the host swapout counter was unchanged in every process. The highest process footprints were 5.73 and 26.52 GiB, respectively.

A diagnostic used the [Metal device allocation counter](https://developer.apple.com/documentation/metal/mtldevice/currentallocatedsize) along with raw input and output IDs. Just after the cold 65,536-ID answer, Quench reported 22.92 GiB in Metal allocations and oMLX 22.67 GiB. After the first long guide the counters read 23.04 and 24.66 GiB. These are allocation snapshots. They can include memory-mapped weights and overlap with the process footprint. The process figures in these tables alone cannot establish a proportional reduction in unified memory use.

### Short requests

With the same model and draft settings and Quench's default 8 GiB parking budget, Quench PR #163 and oMLX 0.8.6rc2 alternated first in four fresh pairs. Each server loaded, answered a short warm-up, then handled the three tasks in rotated order. Waits before launch and after warm-up were at least 20 and 8 seconds, respectively, and required nominal thermals. Requests used `temperature=0`, seed 47, thinking disabled, no presence penalty and a 128-ID limit. A separate diagnostic checked the prompt IDs and generated sequences.

| Task | Input IDs | Quench first text / complete stream | oMLX first text / complete stream | First different output index |
| --- | ---: | ---: | ---: | ---: |
| Code | 38 | 68 / 570 ms | 142 / 786 ms | 25 |
| Reasoning | 42 | 57 / 536 ms | 161 / 766 ms | 14 |
| Copy | 3,620 | 599 / 880 ms | 872 / 1,272 ms | All 128 matched |

Each engine repeated its own text four times. Median total wall time across the three requests was 1.979 s on Quench and 2.831 s on oMLX. All reached the length limit. Use these results for latency only. Peak process footprints were 3.21 / 23.48 GiB. All request samples were nominal with zero swapout deltas. The host added 7,768 swapouts during the last oMLX warm-up.

## Code changes at fixed settings

We compared `5eee8e7` (the pre-audit build) with `6c92b99` (PR #163) using NVFP4 KV, DFlash2 with at most four verification rows, 65,664 positions, 2,048-row chunks, presence penalty zero, `--no-autotune` and `--omlx-tool-descriptions`. Each pair alternated order. Each fresh process started after at least 45 seconds of cooldown at nominal thermal state. We timed the first request after readiness with no warm-up.

| Build | Cold trials in seconds | Cold median | Repeat median | Peak process footprint |
| --- | --- | ---: | ---: | ---: |
| Before | 12.4905, 12.4854, 12.4859, 12.4958 | 12.4882 s | 144.7 ms | 2.77 GiB |
| After | 11.8444, 11.8427, 11.8245, 11.9012 | 11.8435 s | 145.4 ms | 2.77 GiB |

The new build saved 645 ms (5.2%) at the median and won every cold pair. Retry latency was essentially flat. All sixteen requests returned the expected 28-token call. Every retry reused the full 65,536 positions. Process launch to readiness took 0.61–0.80 s. Thermal state stayed nominal and the swapout counter was unchanged.

## Local service

On December 13 the [audited server configuration](#local-service) kept the same four checkpoints and 131,072 positions on the primary. The primary uses BF16 KV, a 2 GiB limit for parked conversations, DFlash2, early prefix marks and 2,048-row chunks. Cached tokenizers avoid rebuilding them when returning to a model. The global KV default for the other three entries is still NVFP4. Switching models still clears active state.

The primary's 8 GiB parking trial retained about 3.7 GiB of inactive state, reached warning pressure and added 32,012 swapouts. With 2 GiB a long active conversation can still reuse its prefix, but its inactive copy may be evicted sooner. Four cooled pairs on PR #158 with DFlash2 capped at eight put BF16 at 11.660 s cold, 140 ms warm and 5.12 GiB peak process footprint, versus NVFP4 at 11.873 s, 121 ms and 3.40 GiB. The [12,000-ID comparison](#precision-choice) was the deciding factor.

After recalibrating the PR #167 library, deep tuning picked at most six DFlash2 target rows and a width cost slope of 0.140. The alternative MTP head selected depth two. On an earlier 48-request BF16 comparison, median total time for code, reasoning and copy was 1.902 s at six with a fixed chunk of 2,048, 1.961 s at six with automatic chunks, 1.926 s at eight with 2,048 and 1.981 s at eight with automatic chunks. The answers matched at 128 IDs each. These settings are specific to the local Mac.

### Service workload

An isolated copy of the installed command line with the PR #167 build rendered the same tool request as 65,532 IDs. The client omitted the tool parameter description. Quench preserves that omission unless `--omlx-tool-descriptions` adds an empty string as in the 65,536-ID trial. That option accounts for all four extra IDs. Toggling OpenCode compaction on its own left both sequences unchanged. The local input's little-endian uint32 SHA-256 is `8171426b1282b2cb8b4def7f8df186ece2934321bbe7d2a0d7e17637dc8049bd`. We measured four fresh processes after at least 45 s of cooling and nominal thermals, with no warm-up. Setup took 0.747–0.833 s. Cold first-fragment times were 11.6150, 11.4687, 11.5686 and 11.4795 s. **Median 11.524 s cold and 122.7 ms warm.** All eight calls produced the expected 28-token Cedar lookup. Every repeat reused all 65,532 prompt IDs. Peak process footprint was 5.12 GiB with nominal thermals and no swapouts.

The 130,944-ID and 114,688-ID retrieval prompts returned the expected three words in 24.56 and 25.41 s. Exact repeats reused every prompt ID in 70 and 80 ms. A request over capacity returned HTTP 400 and the health check passed. Peak process footprint was 6.06 GiB with normal pressure and no swapouts. Both screenshot replies reproduced their earlier signatures and token counts.

### Draft methods

We [recalibrated](../tuning.md) the #176 library for BF16 KV with `build/quench tune --deep --model "$MODEL" --kv-cache bf16 --dflash "$DRAFT"`. The tuner compared 128 IDs per task on code and reasoning. Four, six and eight DFlash2 target rows took 1.004, 0.935 and 0.933 s of combined decode time. All three reproduced the plain IDs. The eight-row result fell short of the required 3% improvement over six. At six rows a width cost slope of 0.140 reduced the time to 0.893 s. MTP selected depth two. The automatic short chunk was 1,024 and the throughput chunk was 2,048. The service keeps an explicit 2,048 based on the separate request tests above.

We then used all six launch orders for each of the [three prompts](../../tools/adapter_bench.py), with a fresh process and a [low-activity check](#choosing-the-language-target) before each run. We fixed BF16 KV, 2,048-row chunks and 256 outputs. Both speculative methods enabled copied drafts with an eight-ID match. MTP used the reduced 32,768-ID draft vocabulary. The target always scored the full vocabulary.

| Task | Method | First ID | Decode IDs/s | Accepted / proposed | Blocks | Verification GPU time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Code | Plain | 67.0 ms | 131.44 | — | — | — |
| Code | MTP | 67.6 ms | 222.55 | 144 / 220 | 111 | 1004.9 ms |
| Code | DFlash2 | 67.9 ms | 286.33 | 189 / 256 | 66 | 704.6 ms |
| Reasoning | Plain | 67.1 ms | 131.19 | — | — | — |
| Reasoning | MTP | 67.9 ms | 247.80 | 157 / 201 | 98 | 905.8 ms |
| Reasoning | DFlash2 | 68.4 ms | 312.11 | 196 / 240 | 59 | 654.7 ms |
| Copy | Plain | 612.2 ms | 124.64 | — | — | — |
| Copy | MTP | 617.5 ms | 481.70 | 221 / 221 | 34 | 499.8 ms |
| Copy | DFlash2 | 608.0 ms | 486.07 | 222 / 222 | 33 | 494.0 ms |

All 54 launches qualified and reproduced every ID of the corresponding plain run. Peak process footprints across the tasks were 1,425 MiB plain, 1,501 MiB with MTP and 1,538 MiB with DFlash2. The fastest decode path on each prompt was DFlash2. The copy result depends heavily on matching prior text. Copies contributed 215 of 221 accepted MTP proposals and 212 of 222 DFlash2 proposals. The head and copy limits are independent.

For verification timing only, a diagnostic build extended the `QUENCH_PROFILE_DRAFT` counters in [the decode loop](../../src/decode_loop.c) to both methods and every block, including copies. We summed the GPU counter changes between the end of drafting and the end of verification. We alternated the methods across three pairs per task, checking IDs and proposal counts against their ordinary runs. Verification time is part of total decode time. The previous block's deferred state restoration runs with drafting. GPU counter times can overlap host work and are separate from the uninstrumented throughput measurements.

### How many IDs to copy

An independent trial on the same 3,620-ID prompt turned copying off, limited proposals to five copied IDs or kept the default seven. This changes how many tokens can follow an eight-ID match. We ran all six orders on each method. Every launch matched all 256 plain IDs, with normal pressure, nominal thermal endpoints and no new swapouts.

| Method | Copied ID limit | Decode IDs/s | Verification blocks | First ID plus decode |
| --- | ---: | ---: | ---: | ---: |
| DFlash2 | Off | 344.46 | 47 | 1,349.8 ms |
| DFlash2 | 5 | 443.68 | 43 | 1,185.5 ms |
| DFlash2 | 7 | 485.43 | 33 | 1,135.0 ms |
| MTP | Off | 247.17 | 94 | 1,649.4 ms |
| MTP | 5 | 436.17 | 45 | 1,203.4 ms |
| MTP | 7 | 481.99 | 34 | 1,145.7 ms |

Seven decoded fastest in all twelve rounds. For DFlash2 the median time to the first ID ranged from 609.7 to 610.4 ms, with an individual run at 1.10 s. The MTP medians ranged from 616.5 to 617.6 ms. Peak footprint stayed below 1,543 MiB. The service keeps the default. The gain depends on finding reusable sequences.

### Returning to a long prompt

The Qwen4 server keeps the active prompt and the conversation it can continue. With enough space, [PR #172](https://github.com/DeeStiz/quench/commit/59967bf9ebe3210db507c49bf738f9f785d257b3) also saves one full prompt when another conversation takes its place. The prompt must have scores and at least 1,024 IDs. This state uses the existing parking allowance. Other continuations take priority if space runs short. The server runs generation again, so a new seed can still change the reply. See [how parking works](../native-engine.md#parked-qwen4-pages).

We measured the local BF16 configuration with DFlash2 capped at six. Each fresh process handled eight requests in order, with no warm-up.

1. Send the 65,532-ID tool request twice.
2. Ask for the numbers 1 through 30, which took 37 prompt IDs and 81 reply IDs.
3. Read two screenshots in order, then read both again. Their prompts contained 551 and 542 IDs, and the replies contained 210 and 104 IDs. We compared each reply with its stored signature. The first transcription reached its cap.
4. Repeat the original tool request after the other conversations.

The [request log](../../benchmarks/replay-2026-12-13.csv) records both sides of every pair, including excluded trials. Each series alternates order. A pair qualifies only when all 16 replies pass, thermal endpoints are nominal, pressure stays normal and the swapout count stays flat. The tables show medians for the qualifying pairs. The total sums request wall times in each process, excluding setup and measurement gaps. Peak refers to the largest observed process footprint among qualifying pairs.

At [PR #170](https://github.com/DeeStiz/quench/commit/91ec97a11b91f5007a9f33681d12f58f4d9abdcb), changing only the primary model's parking limit gave these results. Each launch waited at least 20 seconds and checked for nominal thermal state and stable memory. Four pairs qualified, two in each order. One additional pair reached fair thermals. All 80 responses passed. The 20 repeated screenshots hit the feature cache and no swapouts were recorded.

| Parking limit | Short chat | Cached IDs on return | Return to long prompt | Eight requests | Peak footprint |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 GiB | 57 ms | 0 | 11.979 s | 27.902 s | 5.55 GiB |
| 2 GiB | 287 ms | 57,344 | 1.711 s | 17.956 s | 7.40 GiB |

The 1 GiB limit cannot hold this continuation. It avoids the copy when switching away but pays for a full prefill on return. The 2 GiB limit won all four complete sequences by a median of 9.904 s per pair. That is why the service kept 2 GiB.

At 2 GiB we then compared PR #171 with PR #172 using the same flags and a 40-second minimum cooldown. Both kept the same model and Metal library. All 96 responses matched. The first and fourth pairs reached warning pressure. The server skipped six of 24 possible image feature hits, with no new swapouts. Across the four qualifying pairs, the median time to first tool fragment on return fell by 87.7%. The new build won all four complete sequences, saving a median 1.282 s per pair.

| Build | Cached IDs on return | Return to long prompt | Eight requests | Peak footprint |
| --- | ---: | ---: | ---: | ---: |
| #171 | 57,344 | 1,650 ms | 17.735 s | 7.40 GiB |
| #172 | 65,532 | 203 ms | 16.454 s | 7.47 GiB |

An independent engine check forced 96 IDs on the cold tool prompt, 96 on its immediate repeat, 47 on unrelated code and another 96 on the restored tool prompt. Before and after PR #172, the 335 generated IDs and all draft and copy counts agreed within BF16 at six rows and within NVFP4 at four. The restored prefix grew from 57,344 to 65,532 IDs. The extra state cost 75,791,504 bytes in both formats. These were correctness runs. The earlier BF16 process reached warning pressure and both NVFP4 processes reached fair thermals.

The DFlash2 fork tests recovered all 9,435 IDs on an exact repeat. Changing the branch at position 9,371 resumed at that position. Switching back to the longer continuation after a shorter retry preserved its original suffix. Host ownership tests and the changed code in the MTP and DFlash2 shared-page tests also ran under AddressSanitizer and UndefinedBehaviorSanitizer.

### Moving save points

[PR #173](https://github.com/DeeStiz/quench/commit/6b9d92c8accc3f3cd17c71213021365c47e33935) transfers the rolling buffers of each save point that a switch will invalidate. A consuming restore takes them back. A branch that keeps using the same prefix on both sides gets a private copy. The transfer keeps the same logical parking limit and passed the same 670-ID comparison with PR #172. The four-conversation, DFlash2 and sanitizer checks passed again.

Across six new pairs with the same eight-request workload and 40-second cooldown, all 96 replies matched. Four pairs reached warning pressure. One PR #172 process recorded 4,876 swapouts. PR #172 used the image cache on six of 12 repeats, and PR #173 on eight of 12. Only two pairs qualified, one per launch order. The time medians below have a small sample. In particular, the original short chat varied from 166 to 583 ms in the two qualifying runs.

| Build | Short chat | Return to long prompt | Eight requests | Peak footprint |
| --- | ---: | ---: | ---: | ---: |
| #172 | 374 ms | 237 ms | 16.737 s | 7.47 GiB |
| #173 | 233 ms | 156 ms | 16.462 s | 6.98 GiB |

For a repeat-switch test, two pairs launched in opposite orders. After cold and warm tool calls, each process alternated the short chat and original tool prompt ten times. All 88 replies passed and every return reused exactly 65,532 IDs. Both pairs qualified. The medians over 20 switches per build were 71.3 to 62.4 ms to first text and 139.2 to 128.9 ms to the first tool fragment on return. Peak footprint fell from 7.11 to 6.63 GiB.

### Keeping untouched pages in place

[PR #174](https://github.com/DeeStiz/quench/commit/1c74833f7bb1529de68f74cbc207338eac66ffdc) reserves the same space at admission. Complete pages past the end of the incoming request stay in place. Quench fills the reserved pages before a longer request or a restore could overwrite them. It copies the incomplete page immediately. Only filled pages can be shared. The byte count tracks reserved payload, so a lower measured process footprint can coexist with the same parking charge.

With [host](../../tests/parking_pages_test.c) and [streaming tests](../../tests/shared_parking_test.py) we exercised requests that disable reuse, fixed-ID generation, greedy and sampled retries, and a branch retained across a switch. We repeated the 100-turn and 670-ID checks. A separate sequence of 31 requests mixed cancellation, eviction and prefix changes. We used DFlash2/BF16 and MTP/NVFP4 with 2,048-row chunks, then DFlash2/NVFP4 and MTP/BF16 with 256. All 1,728 generated IDs matched PR #173, as did the cache counts, parking charges and the totals of 1,761 proposals and 709 acceptances.

All 64 replies in four fresh pairs matched and all pairs qualified. Each pair ran the eight-request sequence above, with launch order alternating across pairs. Both servers used the image cache on every repeated screenshot. Time to the first text of the short chat ranged from 114 to 549 ms before the change and 71 to 88 ms after. The new build won each pair on that request, on return to the long prompt and on total wall time. The median paired saving across the eight requests was 388 ms.

| Build | Cold tool | Immediate repeat | Short chat | Restored tool | Eight requests | Peak footprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| #173 | 11.480 s | 121 ms | 406 ms | 184 ms | 16.573 s | 6.98 GiB |
| #174 | 11.469 s | 121 ms | 77 ms | 122 ms | 16.192 s | 5.73 GiB |

Both repeat-switch pairs qualified. Across 20 switches per server, the median time to first text went from 62.9 to 55.1 ms. The first tool fragment on return went from 129.3 to 120.9 ms. All 88 replies matched and every return reused the complete 65,532-ID prompt. The first short chat in each process improved the most, from 565 and 572 ms to 72 and 72 ms. Peak process footprint went from 6.62 to 5.41 GiB. All six pairs across both workloads had normal memory pressure, nominal thermal endpoints and zero new swapouts.

In the request log, `server_pr` identifies the change under test. Pair, order and step start at one. A blank image hit means the request contained no image. Setup ends at readiness. First-fragment and total times use the service test boundaries. Each reply hash covers the parsed tool call as above or the streamed reasoning, text, tool calls, finish reason and completion count encoded together as a JSON array. Raw screenshots and private inputs stay off GitHub.

### Before and after deployment

We then alternated the pre-audit executable with its original LaunchAgent arguments and the PR #167 executable with its deployed arguments, using isolated ports. Both served four models with the same primary and 131,072 positions. The original primary used NVFP4 and DFlash2 with four target rows. Each fresh process started after at least 45 s of cooling and nominal thermals. No warm-up preceded the 65,532-ID call. Process setup took 0.54–0.80 s.

| Service | Cold trials in seconds | Cold median | Retry median | Peak process footprint |
| --- | --- | ---: | ---: | ---: |
| Before | 12.4600, 12.4314, 12.1822, 12.4543 | 12.4429 s | 129.2 ms | 3.40 GiB |
| Deployed | 11.4199, 11.4186, 11.4453, 11.4317 | 11.4258 s | 122.6 ms | 5.12 GiB |

The deployed combination saved 1.017 s (8.2%) at the median, winning all four cold and all four retry pairs. All sixteen calls returned the same expected 28-token tool request. Repeats reused every prompt ID. All thermal samples were nominal and the swapout counter was unchanged. This includes the effect of the KV and tuning choices. The [fixed-settings comparison](#code-changes-at-fixed-settings) measures code changes separately.

For short requests, four more fresh pairs waited 12 seconds or longer for nominal thermals, answered a short greeting, then took the three 128-ID tasks above in rotated order. Each request used seed 47, greedy decoding, no thinking or presence penalty and zero cached input IDs.

| Task | Before, first text / entire stream | Deployed, first text / entire stream |
| --- | ---: | ---: |
| Code | 96.6 / 602.1 ms | 63.5 / 490.1 ms |
| Reasoning | 67.0 / 613.3 ms | 57.0 / 533.2 ms |
| Copy | 770.7 / 1,042.1 ms | 597.0 / 867.7 ms |

The median sum of the three stream times fell from 2.245 s to 1.892 s (15.7%). Each server repeated its own replies. Only the copy text matched across builds. All 24 requests had nominal thermal endpoints, normal pressure and unchanged swapouts. Even with the [lower raw copy decode rate](#generation-and-state) in the four-row control, this whole copy request finished sooner.

## Precision choice

We used [native traces](../benchmarks.md#fast-qwen4-accuracy-traces) of plain greedy decoding with 2,048-row prefill. Each prompt is a prefix of the 65,536-ID request above. The count includes no generated IDs. The prefixes stop inside the data, so this is a numerical comparison, separate from the test of a completed tool request.

The reference was pinned oMLX `9f86abb63f5c23066933cc9a96e0f35e4b3c40c7` (wheel SHA-256 `a1bef864a95a7c2984f2892b8de2c39a19f435912ee079f175f949293a91dd54`). We used 8-row prefill at 2,052 IDs with 5, 16 and 64 as the noise runs. At the two longer lengths we used 512 rows with 256, 384 and 768. All runs fed the same history for 32 positions. The [checker](../../tools/check_accuracy.py) uses twice the largest observed reference error for each measure and checks margins on disagreements.

| Prefix | KV | Greedy matches | Max KL / limit | Max logit change | Max layer relative L2 | Verdict |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 2,052 | BF16 | 24/32 | 0.901 / 5.533 | 4.66 | 0.950 | Pass |
| 2,052 | NVFP4 | 25/32 | 1.259 / 5.533 | 5.88 | 0.969 | Pass |
| 4,100 | BF16 | 29/32 | 6.472 / 21.970 | 8.91 | 1.310 | Pass |
| 4,100 | NVFP4 | 30/32 | 1.380 / 21.970 | 4.60 | 0.646 | Pass |
| 12,000 | BF16 | 27/32 | 0.735 / 6.362 | 8.73 | 0.508 | Pass |
| 12,000 | NVFP4 | 25/32 | **8.515 / 6.362** | 11.00 | 0.664 | Fail |

At 12,000 IDs, reference token 24 led at the first position. BF16 also chose 24. NVFP4 chose 20 and lowered the logit of 24 from 15.438 to 4.438. Changing NVFP4 prefill to 512, 768 or 1,024 still missed the KL bound. A 1,536-row run passed. The two 2,048-row sequences also reproduced on the original build. This test shows why the primary model switched to BF16. It does not imply a general error rate for either format. The 4,100-ID noise band in particular is wide.

The new trace tool first checked all 192 greedy choices against the ordinary generator. All 109,006,848 captured BF16 words across these six runs matched a separate observation of the same native graphs. A separate 8-row prefill replay matched another 18,167,808 words. No timing claims use the instrumented graphs.

## Task results

[The strict suite](../../tools/reasoning_bench.py) checks ten completed tasks, including a two-turn inventory lookup. Since then the [evaluation suite](../evaluation.md) has added 61 generated tasks. `--suite all` still sends these ten byte-for-byte, and the evaluation guide states the smallest difference a paired comparison can detect. Each run used `--suite all --strict-format --temperature 0 --seed 117`, 4,096 output IDs per turn, top-p 0.95, top-k 20 and zero presence penalty. The grader rejects Markdown around requested JSON, extra text with requested numbers, wrong values and incomplete answers.

At low effort, three fresh pairs on PR #163 repeated the same 7/10 with the BF16 service configuration and 8/10 with NVFP4 at four rows. On the latter, changing to MTP or eight-row DFlash2 reproduced the replies and token counts, apart from transient tool call IDs. Swift at four rows scored 9/10 but missed the trace case.

For the three BF16 failures, we rendered the same inputs and ran plain greedy, DFlash2 at four, six and eight, batched MTP, and the pre-audit plain decoder in each cache format. All 36 sequences matched within each format through the stop token, including the returned text. The old eight-row NVFP4 path scored 10/10 in one trial, but departed from its own plain decoder at output indices 43, 62 and 93 on those tasks. The [corrected verifier](qwen4-verification.md) preserves the target's choices.

The following complete runs used the pre-audit NVFP4 configuration and #179 with the deployed BF16 settings in separate sessions, one qualifying pass per effort per build, on the same ten prompts. The reported time sums the client calls and excludes model load. Output counts include reasoning. Each session began at nominal thermals. The host had normal pressure and zero new swapouts.

| Effort | Before strict | Deployed strict | Before output IDs / time | Deployed output IDs / time |
| --- | ---: | ---: | ---: | ---: |
| Low | 8/10 | 7/10 | 3,562 / 15.92 s | 3,444 / 13.49 s |
| High | 7/10 | 7/10 | 5,865 / 26.61 s | 5,080 / 20.22 s |
| Extra high | 7/10 | 8/10 | 4,659 / 21.44 s | 9,040 / 42.14 s |

For extra high, the first baseline and #177 sessions ended at fair thermal state (21.14 s and 43.88 s). Repeats after at least 75 seconds of cooling took 21.44 s and 43.33 s with nominal endpoints. Each repeated its original replies and token counts. The final-build session also cooled for at least 75 seconds.

At low effort the deployed model missed the LRU, interval and circular queue values. At high effort the LRU value was wrong. The answer to the tool task included the subtraction and the intervals reply included a Markdown fence. At extra high effort both builds got the underlying values right. The new one fenced the trace and intervals answers. The old one also fenced the queue answer. The strict grader counts these as failures. The extra-high run used almost twice as many generated IDs after the switch. At all three efforts, every final-build response matched the #167 and #177 trials after excluding transient IDs, timestamps and cache counts. We kept the effort controls unchanged. A single ten-task run cannot establish a general improvement in answer quality. Even with no flips in the other direction, a paired comparison needs at least six one-way flips to reach p < 0.05 ([evaluation](../evaluation.md#comparing-two-builds)).

The [task data](../../benchmarks/quality-2026-12-14.csv) keep each attempt on the pre-audit and deployed settings, including the intermediate BF16 runs on #167 and #177. Each row gives the time for all turns of one task. Process peak, thermal state, pressure, swapouts and timing eligibility apply to the whole ten-task session. The baseline used NVFP4 with four DFlash2 rows and the later builds used BF16 with six. Each session used a fresh process.

The hashes cover the first request alone, all requests and all responses respectively. For each, encode a list in turn order as compact JSON with sorted keys and ASCII escapes. Drop `id`, `tool_call_id`, `created` and `cached_tokens` recursively before hashing. All 30 initial request hashes match between runs at the same effort. For the high-effort tool case, the second request included a different reasoning field from the first assistant turn on the two KV formats. The user request and tool result were the same.

## Pipeline checks

### Request handling and model lifetime

- [Stop matching](../../src/chat_request.c) uses the first complete match, regardless of request order. If two end at the same byte it uses the earlier start. Streamed and ordinary replies agree. Invalid budgets and unsupported media fail before inference. The [server tests](../../tests/server_test.py) include callers that send a full request and then shut down their write side. Previously all eight such trials lost part or all of the reply. Closing only the write side is valid under [RFC 9112 §9.6](https://www.rfc-editor.org/rfc/rfc9112.html#section-9.6). A reset or failed write still cancels generation.
- [PR #170](https://github.com/DeeStiz/quench/commit/91ec97a11b91f5007a9f33681d12f58f4d9abdcb) fixed the [completion budget](../../src/chat_request.c) to include the last ID on the HTTP path. In 30 of 50 tests with one position left, the old server exceeded the advertised context by one. The other 20 requests explicitly capped generation at one. After the fix, all 100 requests with one or three positions left stayed within budget, and 50 with no room got HTTP 400. Tests covered streaming and ordinary replies with Qwen4 DFlash2, Qwen4 MTP, Qwen3.5, Inkling and Nemotron. They included both limit fields, each alone and neither. The low-level generator can still predict a last ID without storing it.
- The parser handles large chunked bodies in blocks. On an 8 MiB loopback request in 4 KiB chunks, median time from sending the body through response EOF fell from 2.073 to 1.305 ms. Fixed-length requests stayed at 1.49 ms. The [idle timer](../server.md) keeps the device responsive for up to five minutes after use and can be disabled. Before the timer fix, 7 of 14 uncached follow-ups exceeded 100 ms. At a 750 ms idle interval the same replies took 59.7 ms median and 61.6 ms maximum.
- All four adapters check request lengths before adding counts. The Qwen4 loader validates the architecture, size bounds, tensor axes, draft and PLE layout, history indices and bound buffer capacities. Missing optional tensors and failed lookups have distinct outcomes. Trace checks reject missing inputs, non-finite values and failed memory sampling.
- A temporary Metal buffer receiver could survive until a much later autorelease pool drain under [Clang ARC's interior-pointer rules](https://clang.llvm.org/docs/AutomaticReferenceCounting.html#interior-pointers). The [stage session](../../src/stage_device.m) keeps the receiver alive explicitly and releases PLE mappings at close. Six unloads retained buffers in the original harness. After the fix, 100 regular and 100 Metal API validation cycles released them. After two circuits of four checkpoints the server returned to the primary at **4.08 GiB** physical footprint, down from **16.72 GiB**, with graphics allocations down from 4,734 to 732. Two 16-switch trials with and without tokenizer caching finished at 4.06 and 4.03 GiB. Every return visit reproduced the reply. No swapouts occurred during those two trials.

### Generation and state

An [empty prefix](../native-engine.md#empty-prefix-resets) now invalidates old positions and resets rolling state without zeroing every unused cache byte. This is a logical reset. It does not erase memory. At 131,072 positions the median NVFP4 reset fell from 7.683 to 0.208 ms over four alternating pairs. Across the tested modes all 72 outputs and draft counters matched. The Python profiler now checks its options structure against the compiled C layout.

The [sampling path](../../src/decode_loop.c) previously disagreed with greedy on 32 of 36 short copied completions at `top_k=1`. It now avoids a single copied proposal that would read an overwritten score row. The first draw, accepted prefixes, rejected proposals and bonus tokens share the target sampler's filtering rules. Sampled width selection must use only information available before the next draw.

All 36 copied cases then matched. A host comparison against full sorts passed 528 cases and sanitizer checks. A GPU diagnostic with 1,728 distributions from MTP, DFlash2 and Inkling DSpark agreed with full BF16 scans to within 1e-10.

The [verification report](qwen4-verification.md) separates the correction to Q4, Q6, Q8 and router arithmetic from [batch boundaries](qwen4-verification.md#when-a-block-crosses-an-attention-boundary). In the latter test 54 DFlash2 or batched MTP runs matched their own plain target over 5,536 IDs on prefixes of the frozen request. Tests cover the primary and Swift models with BF16 and NVFP4 KV. Draft count, rollback state, batched verification, PLE history and parked branches have separate checks. Keep chunk schedules fixed when comparing engines. Prefill can legitimately change near-ties.

At the old NVFP4 settings we also measured the cost of restoring verification accuracy. In a fixed 128-ID comparison, the three rates before the audit at four rows, after PR #163 at four, and after at eight were as follows.

| Workload | Before, 4 | After, 4 | After, 8 |
| --- | ---: | ---: | ---: |
| Code | 249.6 | 250.7 | 260.2 |
| Reasoning | 242.2 | 247.9 | 299.4 |
| Copy | 412.7 | 376.7 | 388.4 |

These are median decoded IDs/s. All 36 sequences matched in this trial. Thermal state reached fair. No host swapouts occurred. Copying remains slower than on the pre-audit binary even at eight rows.

### Inkling branches

[Inkling](../../src/inkling2.c) saves local convolution and sliding-window state in prompt snapshots. Global attention rows stay in the live cache. Before [#178](https://github.com/DeeStiz/quench/commit/68d4c97e9a3ca82ede9768eed144bc4568a82e34), switching between two prompts with a shared opening could leave the first prompt's snapshot pointing at the second prompt's rows.

In an isolated chat test, the first branch copied a list of trees and the second copied fruit. On returning to trees, the server reported all 408 prompt IDs as cached and repeated the fruit list twice. The fix discards snapshots past the branch point before new rows can overwrite them. The server reused only the 26 common IDs on return, reproduced the tree list and then reused all 408 IDs on the next request. The live LaunchAgent repeated the corrected sequence.

In 20 [direct streaming trials](../../tests/inkling2_park_test.py) and related checks we compared exact retries, extensions, cancellation, seeded sampling and a return to a shorter prefix. The first four tests overwrote one 512-ID suffix with another after 67 shared IDs. With BF16 and NVFP4, each with and without DSpark, 18 of 20 sequences differed from the control before the fix. All 400 output IDs and the draft counts matched afterward. Four shorter HTTP tests capped at 72 IDs went from zero to four matching returns. These affect the Inkling alternate. The reproduction used synthetic requests.

### Qwen4 sampled retries

A prompt snapshot can store rolling state even when the allocation for its scores fails. On an exact sampled retry, [the Qwen4 engine](../../src/engine.c) then used its saved greedy choice for the first token. [#179](https://github.com/DeeStiz/quench/commit/6378426b520c122c7a40f901d7d61e66930db522) skips that exact snapshot for sampling. The same state remains usable for greedy retries and longer prompts. The [host test](../../tests/parking_pages_test.c) checks all three choices using a production snapshot.

A separate diagnostic executable made only the optional `VOCAB_IDS * 2` allocation return null. We used a 30-ID prompt, 12 output IDs, temperature 1.75, top-p 1, top-k 32, zero presence penalty and seeds 1 through 12, with MTP and DFlash2. Four of 24 retries differed from fresh draws before the change. All 24 matched after it, including all 288 output IDs and draft counts. The ordinary build matched all 24 before and after. Adding seven prompt IDs confirmed that both heads could still start from the shorter snapshot when scores were absent. The diagnostic stayed outside production.

## Where the time goes

The [qualification measurements](adapter-qualification.md#narrow-q4-expert-tiles) isolate the Q4 expert tiles, NVFP4 accumulators, expert offsets, sparse block selector and narrow Metal Performance Primitives (MPP) projections. Their savings overlap. Use whole requests to assess the combined effect.

### Combining attention partitions

The fast attention gate now computes the maximum, weights and denominator once per four adjacent channels. Each channel keeps the original reduction order. The 258-float partition stride requires scalar loads on alternating partitions. The original gate remains available in the reference plan.

Across 14 synthetic shapes, 1–8 rows and 32–512 partitions, the selected gate reproduced all 258,048 BF16 results. In 15 shuffled trials per shape at fair thermal state, median GPU time per eight-row operation fell from 29.25 to 9.20 µs at 32 partitions and from 141.22 to 20.67 µs at 128. The permanent test also covers partial SIMD groups, empty partitions, 1,024 partitions and a canary after the output.

The gate alone was tested against PR #163 on four BF16 prefix lengths with DFlash2 capped at six, 2,048-row chunks, autotuning off and 192 generated IDs. All IDs and draft counters matched. Median decoded IDs/s over four alternating pairs were as follows.

| Prompt IDs | Original gate | Four-channel gate | Faster pairs |
| ---: | ---: | ---: | ---: |
| 1,072 | 196.09 | 205.37 | 4/4 |
| 1,624 | 142.21 | 148.95 | 4/4 |
| 2,052 | 164.21 | 163.19 | 2/4 |
| 4,100 | 117.49 | 117.07 | 2/4 |

The gain was 4.7% at the two dense lengths. Sparse results were mixed. At 3,620 IDs on the copy workload over six pairs of 256 generated IDs, BF16 at six rows went from 313.65 to 316.77 IDs/s and NVFP4 at four went from 312.46 to 314.82. The candidate won four of six pairs in each format. All of these request-level samples were nominal without swapouts.

### Prefill profile

A [per-dispatch trace](../../tools/profile_prefill.py) at PR #156 separated Q8 weight expansion from projection. It used 65,536 prompt IDs, 32 chunks of 2,048 rows, NVFP4 KV and DFlash2. The first ID was 248058. At fair thermals, 57,010 timestamp intervals totaled 17.036 s. This is an instrumented diagnostic.

| Operation | Calls | GPU time |
| --- | ---: | ---: |
| 128 × 64 projection | 4,771 | 4.336 s |
| Routed Q4 gate and up | 1,249 | 2.721 s |
| Selected NVFP4 attention | 280 | 2.313 s |
| Routed Q4 down | 1,249 | 1.622 s |
| DeltaNet prefill scan | 960 | 1.586 s |
| All Q8 weight expansion | 13,928 | 0.311 s |

Expansion immediately before the large projections accounted for 0.234 s. Across 12 synthetic shapes, 13 shuffled trials per shape tested up to 35 layouts and group sizes. At 2,097,152 values the fastest unpacker took 3.04 µs compared with 4.02. At 16,777,216 it took 49.71 compared with 51.19. The upper bound from eliminating every Q8 unpack is 1.83% of these intervals. No replacement was selected.

### Image input

[Parallel full-grid attention and GELU](adapter-qualification.md#image-encoder-timing) brought the median time to first content on two uncached Qwen4 images from 2,765 to 872 ms and 2,746 to 885 ms. Cache hits stayed near 140 and 159 ms. On both Qwen4 and plain Qwen3.5, all 32 before/after feature comparisons matched within the selected CPU or Metal backend. All 32 streamed Qwen4 replies matched per image. The larger transcription hit its 210-token cap on both builds.

A separate sanitizer build initially changed 15,958 of 4,598,784 feature values across five CPU or Metal comparisons. The compiler had separated sine and cosine calls in the image encoder. Using separate calls on the release build reproduced the diagnostic values on all five inputs. Using the release build's combined calculation in the diagnostic restored every feature bit and all four streamed replies. Both optimization levels and the controls with floating-point contraction disabled agreed within their respective settings. AddressSanitizer and UndefinedBehaviorSanitizer reported no errors in these runs. No production change was needed.

### Measuring speculative decoding

The MTP and DFlash2 heads previously tried to use an asynchronous command slot while per-dispatch timestamps were active. Both failed before the synchronous verification guard ran. [PR #171](https://github.com/DeeStiz/quench/commit/e34de6e4f79b3f42362552edd34a01183aabe3af) checks the profiling mode at head submission. In the same engine, generation with timing off, on, then off again reproduced the same 32 IDs and speculative counts for both heads. Overlap resumed with timing off. In an exclusive window, run [the profiling regression](../../tests/profile_decode_test.py) with `make profile-decode-test MODEL=... DFLASH=...`.

At that revision the three fixed prompts each produced 128 IDs with DFlash2, first untimed and then timed. BF16 at six rows and NVFP4 at four matched all 768 IDs and all draft and copy counts within each configuration. BF16 also matched the previous build with overlap explicitly disabled.

| BF16 workload | Timed intervals, ms | Intervals starting with 5–8 row Q8, ms | Intervals starting with routed gate, up or down, ms |
| --- | ---: | ---: | ---: |
| Copy | 299.42 | 72.13 | 88.25 |
| Code | 441.37 | 78.17 | 120.99 |
| Reasoning | 465.19 | 74.40 | 130.43 |

Each interval runs from one barrier timestamp to the next and is labeled by the first dispatch. It can include independent operations and instrumentation overhead. On copy, 560 of the Q8 intervals covered four dispatches each. The routed expert intervals each covered one. A five-dispatch interval starting with a DFlash2 tap also included projection work. Its time cannot be attributed to the tap alone. Use these results to choose kernels to investigate. Use ordinary alternating runs to decide which change to keep.

### Q4 expert and Q8 projection alternatives

Two isolated Q4 trials changed lane assignments, the number of outputs per SIMD group, activation sums and threadgroup order. Three sets of synthetic weights covered the 2,048-to-512 gate and up projections and the 512-to-2,048 combined down projection. All 85,340,160 BF16 comparisons matched the production outputs across 1,941 combinations of variant and input shape. Timings used 11 or 15 shuffled passes per shape. These probes did not measure whole requests.

At eight rows, computing two down outputs per SIMD group cut the median from 50.17 to 45.96 µs when four of eight experts were shared across all rows. With distinct experts it increased from 66.58 to 69.15 µs. A second sweep shuffled the expert slots and changed the threadgroup layout. The same trade-off remained, so we kept the current dispatch.

For Q8, precomputing activation sums in a separate dispatch matched the single-row arithmetic. The best such variant in nine shuffled trials reduced the 2,048-to-8,192 projection at eight rows from 49.77 to 48.28 µs. At six rows the 4,096-to-2,048 projection took 22.16 instead of 21.90 µs. A faster matrix path changed 559 values across the 18 shapes. Neither alternative replaced the verification kernels.

### DeltaNet gate reproducibility

Shader validation exposed an intermittent difference in the split-K Q8 gate projection. We saved the seed-20 paired fixture from [the stage tests](../../tests/stage_test.py), including inputs, 32 FP32 partitions and the final BF16 values for 512 rows and 64 columns. The MLX reference used two 32-column projections. Every run cleared both output buffers. We tested the normal dependency plan, barriers before each operation and separate command buffers.

The release kernel matched the saved bits in 900 of 900 runs and with API validation alone in 300 of 300. With shader validation on, partial and final values differed in 84 of 480 runs on Metal 4.0 and 73 of 360 on 4.1, across all three submission methods. The first differences occurred before the sum of partitions. MLX stayed stable. We saw this only with instrumentation. The normal 32-column fast path in [the native graph](../../src/decode_build.c) uses a separate unpack and projection.

A SIMD group barrier alone still produced differences. A threadgroup execution barrier with `mem_none` between filling the fragments and the first matrix multiply cleared the failure. No memory fence or intermediate buffer is needed. The kernel also replaces per-element division with a shift. Each validated group has 32, 64 or 128 weights, each partition starts on a group boundary and each step consumes eight consecutive weights per output column. The multiplication and reduction order is unchanged.

We compared 11 shapes with 64 to 2,048 rows, 32 or 64 columns and all three affine group sizes. With validation on, the original had different FP32 sums and BF16 outputs in 370 of 1,584 runs. Both the barrier alone and the selected variant matched every bit in all 1,584. Without validation we timed 47 shuffled rounds of 12 partial projections per dispatch sequence. The barrier alone took about the same time as the original. The shift plus barrier was faster in 510 of 517 comparisons. Its median time per shape dropped 15.7–26.6%, including 28.06 to 21.40 µs at 512 × 64 and 55.75 to 41.60 µs at 2,048 × 32 with 64-weight groups. These are isolated kernel measurements.

The [merged change](https://github.com/DeeStiz/quench/commit/7c721097cdc4145695b15aeecb9ad9673936afb3) includes a regression test that poisons the buffers, checks every FP32 sum across 32 calls and compares every BF16 result with MLX. It passed with and without shader validation on Metal 4.0 and 4.1. Each release library also passed 1,760 instrumented trials on those 11 shapes. For each library the fixed fixture matched in an additional 300 uninstrumented and 900 instrumented trials across the three submission methods.

To repeat the focused test with the release library, build `stage-probe` first and follow the [GPU handoff](../../AGENTS.md). Drain requests and pause consumers before invoking the wrapper. Use a Python environment with the [reference dependencies](../benchmarks.md).

```sh
quench-build gpu --consumers-paused -- env \
  MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
  "$PYTHON" tests/stage_test.py \
  StageTest.test_paired_delta_gates_keep_each_32_column_projection_order
```

### Selecting the top eight experts

Each row scores 256 experts. In the several-row plan, the [router](../../src/stages.metal) now retains the eight exponentials per lane while summing each group of four contiguous logits in the existing order. The one-row plan keeps its original strided sum and division.

Each nonnegative BF16 probability represented as a float has 16 zero low bits. Storing the expert ID in the low byte lets one SIMD maximum select both the largest probability and the higher ID on ties. The winner's probability is reconstructed by clearing the low 16 bits. The removed-entry value is zero. A zero score at ID 0 would rank last in a valid row, so it cannot affect the eight winners.

A CPU check enumerated all 4,161,792 combinations of a BF16 probability from positive zero through one and a valid ID. The keys were strictly increasing in score then ID and both fields round-tripped. The [GPU tests](../../tests/stage_test.py) check the order of all selected IDs and their normalized BF16 weights for 262,144 rows against MLX. Additional cases cover equal logits, a lone winner at ID 0 with scores underflowing to zero and twelve tied winners across the 128-column split.

The isolated GPU check dispatched identical arrays through the original and proposed kernels. It alternated them in randomized order and compared expert IDs and BF16 weights bit for bit, including large score differences, ties and near-zero values. All 395,291 rows matched. At one, six and 2,048 rows we used 41 rounds. Medians were 2.92 to 2.56, 2.34 to 1.99 and 10.27 to 7.44 µs respectively. Fifteen rounds per plan with 131,072 synthetic rows also improved. Thermal endpoints were nominal with normal pressure and no swapouts.

The [fixed-ID trials](../../benchmarks/decoding-2026-12-13.csv) compared [#175](https://github.com/DeeStiz/quench/commit/7c721097cdc4145695b15aeecb9ad9673936afb3) and [#176](https://github.com/DeeStiz/quench/commit/869eb2d3833363b590be02009db26d7f5e68aed7) using 2,048-row chunks, copied drafts, DFlash2 and no autotuning. Each task ran in six alternating pairs of fresh processes with 256 output IDs. All 18,432 output IDs and draft counts matched within each task and cache format. Peak footprints rounded to 1,541 MiB with BF16 and 1,426 MiB with NVFP4. No pair had a non-nominal thermal endpoint, pressure warning or swapout.

| KV and row cap | Task | Previous IDs/s | New IDs/s | Faster decode pairs |
| --- | --- | ---: | ---: | ---: |
| BF16, six | Code | 278.54 | 279.48 | 6/6 |
| BF16, six | Reasoning | 317.64 | 319.32 | 6/6 |
| BF16, six | Copy | 486.06 | 487.00 | 5/6 |
| NVFP4, four | Code | 230.23 | 235.23 | 6/6 |
| NVFP4, four | Reasoning | 273.76 | 275.42 | 6/6 |
| NVFP4, four | Copy | 467.43 | 468.48 | 5/6 |

The revised kernel won 34 of 36 decode pairs in this comparison. Adding the time to the first ID gave it 32 of 36 wins. The median decode gain was under 1% except on NVFP4 code, where one previous-build run dropped to 176 IDs/s. Separate [language target runs](#choosing-the-language-target) show the variability at this scale.

### Starting a model

[PR #177](https://github.com/DeeStiz/quench/commit/e5987b3a8d5bcfa5f2a12968ad209e6474ff0797) skips the second clear of fresh model state on the CPU. [Metal zeroes the buffer](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28length%3Aoptions%3A%29?language=objc) when [the stage device](../../src/stage_device.m) allocates it. Existing state still needs explicit handling on reset and rollback. The [lifetime test](../../tests/stage_lifetime_test.m) checks the contents on two separate opens and writes a nonzero pattern before closing.

We compared #176 and #177 in fresh processes with a warm file cache. The timer covers `qd_engine_open`, including binding and prewarming. The next column adds the first stream's engine time through its first ID. The last timing adds all five completed streams to opening time. These sums exclude Python setup, tokenization, waits between calls and engine close. Each cell reports #176 followed by #177. Times are medians. Footprint is the maximum across qualifying processes.

| Adapter and KV | Pairs | Open (ms) | Open plus first ID (ms) | Open plus five streams (ms) | Peak footprint (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 BF16 | 6 | 656.0 / 501.4 | 730.4 / 575.2 | 2669.3 / 2518.4 | 4875.2 / 4871.6 |
| Qwen4 NVFP4 | 6 | 536.5 / 462.1 | 611.5 / 537.0 | 2556.3 / 2481.6 | 3064.7 / 3064.1 |
| Inkling BF16 | 4 | 460.4 / 346.2 | 548.3 / 439.8 | 3068.9 / 2990.7 | 4177.7 / 4177.6 |
| Nemotron-H BF16 | 4 | 271.5 / 251.3 | 331.9 / 311.7 | 2294.4 / 2277.6 | 1906.8 / 1906.8 |
| Qwen3.5 BF16 | 4 | 122.4 / 88.0 | 148.1 / 111.7 | 2443.6 / 2405.9 | 1624.8 / 1624.5 |
| Swift Qwen4 NVFP4 | 4 | 532.8 / 456.9 | 607.1 / 531.6 | 1937.0 / 1848.6 | 3060.4 / 3064.6 |
| Inkling NVFP4 | 4 | 368.2 / 326.7 | 438.9 / 397.8 | 2991.5 / 2959.0 | 1873.3 / 1873.2 |
| Nemotron-H NVFP4 | 4 | 272.6 / 265.3 | 332.9 / 325.5 | 2365.4 / 2358.6 | 1627.2 / 1627.2 |

The new build opened faster, reached the first ID sooner and completed the five streams sooner in all 36 qualifying pairs. The largest gain came from primary Qwen4 with BF16 KV. Its median opening time fell 23.6%. Initial Metal allocation stayed at 24,114 MiB on that configuration. Within each configuration, peak footprint changed by less than 5 MiB. This saves work at model load and switch time.

The [launch data](../../benchmarks/startup-2026-12-14.csv) include 96 processes. Ten pairs primed the file cache. Two further Qwen3.5 pairs exceeded the disk-read cutoff and were repeated in the same order. All 21,632 generated IDs and the draft and cache counts agreed within each configuration, including excluded trials. With API validation enabled, 292 Qwen4 state roles started at zero, and 276 buffers matched the reference after generation in each of four modes.

## Framework decisions

The build used [Xcode 27.2](https://developer.apple.com/xcode/system-requirements), the macOS 27.2 SDK and Metal toolchain 27B47. Apple listed [Xcode 27.3 RC](https://developer.apple.com/news/releases/) on December 7. We used the same installed toolchain throughout. The linked JSON library was [Jansson 2.15.1](https://github.com/akheron/jansson/releases/tag/v2.15.1). On December 14, the [Jansson](https://github.com/akheron/jansson/releases), [oMLX](https://github.com/jundot/omlx/releases) and [MLX](https://github.com/ml-explore/mlx/releases) release lists still showed the versions used here as their latest releases. The last two were comparison dependencies. Inference stays native. The [Metal 4](https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api) stage device uses command allocators, argument tables, residency sets and explicit barriers. Dense projections use MPP tensor operations. Vision also uses Metal Performance Shaders and Accelerate.

[Metal Shading Language 4.1](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf#page=12) adds block-scaled types and multiplane tensors. Quench's affine weights have their own scales, offsets and layouts. Substituting those formats would require a separately validated conversion. Correcting MPP operand type deduction allows either language target to compile from the same sources. The 4.0 build at that change was byte-identical to the prior 4.0 library.

At PR #141 the two builds matched their checkpoint's plain NVFP4 IDs in 60 primary and nine Swift processes. With DFlash2 capped at eight, the primary medians for 4.0 and 4.1 were 260.25 and 259.67 IDs/s on code, 302.95 and 302.45 on reasoning. Copy results varied. Keep 4.0 as the shipping target for macOS 26.2 and later. On macOS 27 or newer, build `make build/metal41/stages.metallib` and run `make metal41-test` in the exclusive window. Select it explicitly with `--metallib`.

Both builds passed the ordinary stage, hyper-connection and verifier cases. The focused [DeltaNet gate](#deltanet-gate-reproducibility) test also ran directly with [Metal API and shader validation](https://developer.apple.com/documentation/xcode/validating-your-apps-metal-shader-usage).

### Shader validation limits

With instrumentation enabled, `attention_dense_tile` needed 58,112 bytes of threadgroup storage, and the reference `affine_staged_q4`, `affine_staged_q4_glu` and `affine_staged_q8` kernels needed 36,864 bytes each. The device allows 32,768. An MLX split-K reference also exceeded that limit. A run that instruments every unchanged shader remains out of reach on this configuration.

For broader checks, we recorded 12 reference outputs (39,356,288 bytes) with API validation alone. We checked the inputs or dispatch signatures and used those outputs for the oversized dense tile, Q4 gate and selected MLX comparisons. We exercised the staged projections and hyper-connection tests in a separate diagnostic library with less padding. The production tile layout stayed unchanged. A diagnostic host logged the shader validation state at pipeline creation. At [#175](https://github.com/DeeStiz/quench/commit/7c721097cdc4145695b15aeecb9ad9673936afb3) it confirmed instrumentation on 128 distinct kernel names across the stage, hyper-connection and verifier tests. These checks supplement the unmodified release tests.

### Choosing the language target

At [#176](https://github.com/DeeStiz/quench/commit/869eb2d3833363b590be02009db26d7f5e68aed7), a first comparison of the two language targets used BF16 KV, a six-row ceiling and no autotuning. Each run emitted 256 IDs on one of the same three tasks. Metal 4.1 won all 12 decode pairs. Several Metal 4.0 processes were unusually slow. On copy, its rates ranged from 281 to 485 IDs/s, while the 4.1 range was 477 to 487.

We then ran all six orders of the two targets and the previous router on Metal 4.0. Two code rounds reached warning pressure, and one added 31,428 host swapouts. We dropped all three launches in each affected round. A sample of the device counters during the rest of this test also showed intermittent background rendering. Among eligible runs, copy medians were 486.22 IDs/s on the new 4.0 build and 486.36 on 4.1. Reasoning gave 317.05 and 318.72.

For a second run of all six orders we required normal pressure, nominal thermals and three consecutive low-activity readings before each launch. Device, renderer and tiler utilization had to be at most 5% each, and aggregate background CPU usage at most three cores. The [decode data](../../benchmarks/decoding-2026-12-13.csv) include the earlier trials too.

| Workload | #175 on Metal 4.0 | #176 on Metal 4.0 | #176 on Metal 4.1 |
| --- | ---: | ---: | ---: |
| Code | 278.27 | 279.66 | 279.29 |
| Reasoning | 317.80 | 318.90 | 319.12 |
| Copy | 486.20 | 487.22 | 486.94 |

These are median decoded IDs/s over six rounds. All 54 launches qualified. Each workload reproduced all 256 output IDs. Compared to #175 under the same compiler target, #176 decoded faster in 16 of 18 runs. Changing the language target on #176 moved each median by less than 0.2%.

The long test launched one model at a time with a 131,072-position context, 2,048-row chunks, early prefix marks, compact OpenCode tools and a 2 GiB parking budget. We fixed BF16 KV and six DFlash2 rows with tuning off. Each of four alternating pairs started fresh, after at least 45 seconds with the same low-activity checks. We sent the 65,532-ID service request immediately after readiness, then repeated it.

| Target | Cold times (s) | Cold median | Retry median | Peak footprint |
| --- | --- | ---: | ---: | ---: |
| 4.0 | 11.7660, 11.4145, 11.4589, 11.4765 | 11.4677 s | 125.7 ms | 5.12 GiB |
| 4.1 | 11.7059, 11.5823, 11.5228, 11.4860 | 11.5525 s | 126.3 ms | 5.12 GiB |

Both targets returned the correct tool call every time and reused the whole prompt on every repeat. All four pairs qualified. Metal 4.0 finished first in three cold pairs and three warm pairs. Setup took 0.67–1.03 s. Together with the short trials, this supports keeping 4.0 as the default on this Mac.

## Integrated verification

The first integrated service trials used [`cdde127`](https://github.com/DeeStiz/quench/commit/cdde127776af5b031fc0335c01a406c1f714301c) (PR #167). For that revision the server and Metal library have SHA-256 digests `5269ae19c7c5b905c4cc0e431643c79b3dcd4c330f86ea96501fe0b801836de3` and `36c03b40bdfab0165fb3691f1c20ca97937d12e6b1669f335251ab4b325d42e3`. Deployment used the normal LaunchAgent on loopback. The reference engines, input traces and diagnostic builds stayed outside the service.

- **Reference checks.** `make portable-test tokenizer-test chat-test` ran on Linux. There were no differences in 1,152,354 tokenizer cases, 32 chat renders and six parses. Mac checks included shared page ownership, tensor and PLE layout, sampling, HTTP, tuning and adapter tests.
- **GPU checks.** At that revision both language targets passed 44 stage tests, eight hyper-connection cases and 55 verifier cases. The native graph planner agreed with all 360 signatures and 300 random graphs. The 2,048-position replay at MTP depths two and three matched the Python test driver in IDs, drafts, counters and 262 state buffers.
- **Conversations.** Three continuation tests matched 24 of 24 IDs when replayed with the same one-row steps. Rebuilding the transcript in a batch retained 5, 6 and 5 of those 24 IDs. The four-conversation test ran for 100 turns to 40,051 positions and recovered exactly 16,384 after a history rewrite. The 93-turn scratch test reached 60,050 positions with 1.22 GiB peak scratch. We also tested DFlash2 ring wrap, cancellation, recovery after two model-open failures, concurrent clients and renewed prefix reuse.
- **Other adapters.** Inkling restored parked state with DSpark and with copies alone. Nemotron-H did so in both KV modes. Qwen3.5 passed 37 operator cases, 107 parity checks, 50 shared-session checks and the 0.8B checkpoint smoke test. The [ACE synthetic checks](../ace-music.md#validation-levels) passed, including eight decoder cases. The integrated 400-frame latent was byte-identical to the standalone DiT output. The two-window waveform reached 112.0 dB SNR versus the reference and replaying the codes reproduced its bytes. These tests leave listening quality and long real-weight comparisons open.
- **Frozen stages.** The PR #167 library matched all 1,797,095,610 values across 20 fixtures at offsets 0, 32,768, 63,488 and 65,531, five pairs each. There were no bit differences or routing violations. All 100 pairs had nominal thermal endpoints, normal pressure and no new swapouts. The [stage replay](../../tools/bench_stages.py) tests numerical parity. Its separate `missing qualifying paired route` label remains because this run did not repeat the historical [loader decision](../benchmarks.md#kernel-gate).

For [#176](https://github.com/DeeStiz/quench/commit/869eb2d3833363b590be02009db26d7f5e68aed7), each release library passed 45 stage tests, eight hyper-connection cases and 55 verifier cases. We reran the two-head profiling, DFlash2 ring and parking tests. The cooled replay against the same 20 frozen fixtures matched every one of the 1,797,095,610 values. All 100 pairs had nominal thermal endpoints, normal pressure and zero new swapouts. These comparisons check accuracy of the current library. They do not revisit the historical loader decision.

On [#177](https://github.com/DeeStiz/quench/commit/e5987b3a8d5bcfa5f2a12968ad209e6474ff0797), the HTTP boundary matrix repeated the #170 results across 20 processes. The 100 allowed replies had the same lengths and finish reasons. All 50 full prompts returned the expected error. Four queued replies matched their serial controls. All 60 sampling checks reproduced the #170 replies and token counts. On the same combined build, Inkling passed parking with and without its sidecar. Nemotron-H passed cancellation, reuse, fork and parking with both KV formats. Qwen3.5 passed 37 operator, 107 parity and 50 shared-session checks, plus an arithmetic request on the 0.8B checkpoint.

Both Metal targets repeated the 45 stage tests, eight hyper-connection and 55 verifier cases. The release build passed the six native reset configurations, DFlash2 ring wrap, parking and the MTP and DFlash2 profiling tests. The [startup comparison](#starting-a-model) used unchanged Metal kernels.

The [Inkling branch fix](#inkling-branches) merged at [`68d4c97`](https://github.com/DeeStiz/quench/commit/68d4c97e9a3ca82ede9768eed144bc4568a82e34). The [Qwen4 retry fix](#qwen4-sampled-retries) merged at [`6378426`](https://github.com/DeeStiz/quench/commit/6378426b520c122c7a40f901d7d61e66930db522). On the combined build, all 150 boundary requests, four queued comparisons and 60 seeded checks repeated the earlier results. The same 1,152,354 tokenizer cases, 32 renders and six parses passed. Host coverage included snapshot selection with and without saved scores.

Both Metal targets again passed 45 stage tests, eight hyper-connection cases and 55 verifier cases. On the 38-ID code prompt, all 24 generated IDs, draft counts and 276 state buffers matched the Python oracle in plain mode and at three MTP depths. The 100-turn parking, shared pages, Inkling branch, DFlash2 rollover, reset and decode profiling tests passed. The three continuation checks matched 24 of 24 output IDs with the same one-row steps. With batched replay, the respective matches were 4, 23 and 20 of 24. Prompt processing order still matters.

### LaunchAgent verification

For each release, we drained requests, restarted the LaunchAgent and checked the PID, file hashes, model catalog and actual responses on loopback port 8090. The tool call returned the expected 28-token Cedar lookup. Immediate retries reused all 65,532 prompt IDs. Tests from #172 also switched to an unrelated 81-ID conversation and back. These are individual live checks. Use the alternating pairs above for comparisons.

| Release | Cold | Exact retry | After other chat |
| --- | ---: | ---: | ---: |
| [#167](https://github.com/DeeStiz/quench/commit/cdde127776af5b031fc0335c01a406c1f714301c) | 11.719 s | 126 ms | — |
| [#170](https://github.com/DeeStiz/quench/commit/91ec97a11b91f5007a9f33681d12f58f4d9abdcb) | 11.576 s | 123 ms | — |
| [#172](https://github.com/DeeStiz/quench/commit/59967bf9ebe3210db507c49bf738f9f785d257b3) | 11.419 s | 122 ms | 367 ms |
| [#173](https://github.com/DeeStiz/quench/commit/6b9d92c8accc3f3cd17c71213021365c47e33935) | 11.491 s | 123 ms | 150 ms |
| [#174](https://github.com/DeeStiz/quench/commit/1c74833f7bb1529de68f74cbc207338eac66ffdc) | 11.962 s | 126 ms | 131 ms |
| [#178](https://github.com/DeeStiz/quench/commit/68d4c97e9a3ca82ede9768eed144bc4568a82e34) | 11.765 s | 124 ms | 121 ms |
| [#179](https://github.com/DeeStiz/quench/commit/6378426b520c122c7a40f901d7d61e66930db522) | 11.686 s | 124 ms | 127 ms |

Beginning with #170, the production tests sent 131,071 prompt IDs with one position remaining. Both ordinary and streaming responses counted 131,072 IDs in total. A full prompt returned HTTP 400. We also checked server health, half-closed connections, streaming, stop order and repeat chat. Pressure stayed normal with no new swapouts for these tool calls. On #174 only, a simulator build overlapped the subsequent 131,071-ID boundary check. Memory pressure reached warning and the host added 38,186 swapouts during that check. We used it for correctness alone.

The context-limit build passed the general HTTP tests. Its four queued responses matched the serial controls. In 60 requests with two seeds, three tasks and both disabled and low reasoning, the model defaults reproduced explicit sampling parameters. Retries reproduced the original answer across streaming and ordinary replies. With zero presence penalty, `top_k=1` reproduced greedy output in all 12 comparisons.

Separate image checks with #170 and #173 reached warning pressure. The second overlapped a simulator build. The replies matched the expected signatures, but the server bypassed its image feature cache. We excluded these timings.

An HTTP recheck on #174 reserved the Mac build slot. The 131,071-ID cold request plus one generated ID took 24.10 s. Ordinary and streaming results both counted 131,072, the full prompt returned HTTP 400 and the service stayed healthy. Both screenshots reproduced their expected replies and both repeats hit the image feature cache. Memory pressure stayed normal with no new swapouts throughout these checks.

On #178 and #179, the live Inkling test reproduced the original tree reply after a switch to the fruit list. The server reused just the 26 shared IDs on return and all 408 on the exact retry. Each check switched back to the primary Qwen4 and verified a streamed chat. On #179 the final-position cold request took 25.40 s. Both screenshots again reproduced their reply signatures and the two repeats hit the image feature cache. Inline and URL audio and video parts each returned HTTP 400. The host stayed at normal pressure with no increase in swapouts.

After the final benchmark window, we replayed all 60 seeded HTTP cases against port 8090. The replies and token counts matched the isolated #179 server, including 54 exact prompt hits. Four simultaneous requests matched their solo controls. We kept the installed service's single generation queue and checked health before resuming the two idle clients.

<details>
<summary>Deployed server SHA-256 after #167</summary>

- #170 `1ef14128c1eeff7be483638964d702242930d45d3936dc2d7ad045b75a56138f`
- #172 `a81b633d802e6337784ed9ae0a790b50815ad1bb36b3a47806e595df9d302c5b`
- #173 `67f02702addcd115d962c2f5507ae23e604327ca10abb0bb0f7551255ce5bb59`
- #174 `ccd549a8ed796f92d04c302e652f56ea40401bb9870862c3be2bf48c7583206c`
- #178 `67f82fa9594190cbd4598311c205f44f9d5d89280990bff1aa0ae67147733bfe`
- #179 `b43e1e7e97deddce09fc49cdb6fd8de3e9a6e9d597ee57ac3455065852f4779f`

The Metal SHA-256 was unchanged through #174. The final library has SHA-256 `8af6f2bec1e1efacc5a639bb9eba4182171ffa3995a99a4c789ef1782470279b`.

</details>

### Reading these results

The fixed-ID checks test reproducibility within the stated arithmetic and prefill schedule. They cannot establish output identity between different precision modes, prompt splits or engines. In particular, on the Japan prompt the fast BF16 generator chose 13 while the masked plan and pinned reference chose 11. The first two reference logits tied. The pre-audit executable made the same choices. A four-row call and a 3 + 1 split differed at the fourth output even within the fast plan.

Two fixes affect interpretation of benchmark reports. The [memory probe](../../tools/memory_probe.py) continues sampling through an explicitly allowed pressure warning, keeps the observed peak and swap delta, and invalidates timings outside the limits. Failed reads still abort the run. The [fixed-ID harness](../fixed-token-generation.md#checking-a-completion) uses a final singleton prompt call on both sides, excludes ineligible pairs from both timing medians and compares complete outputs in every pair. It takes prompts on standard input. A 90,000-ID latency test finished in 16.56 s to the first ID using 45 calls, with no decode rate for a single output.

Both Japan pairs per mode and one 38-ID code pair per mode qualified with 32 output IDs each. Every MTP result matched the same engine's plain result. The first cross-engine differences were at indices 0 and 25. A separate masked-plan control with the 3 + 1 split matched all 32 Japan reference IDs.

## Reproducing the service trials

[Request measurements](../../benchmarks/service-2026-12-13.csv) cover the local pairs, the extended comparison, the final release checks and the Metal language trials. Pair and order are one-based. `quench-135` denotes `5eee8e7`, `quench-167` denotes `cdde127`, `quench-176` denotes `869eb2d`, `quench-177` denotes `e5987b3` and `quench-179` denotes `6378426`. In `metal-long` the suffix identifies the shader target. `omlx-rc2` denotes `640b13b`. The local and comparison series use different flags. A row for `intro` starts when the first request is sent after readiness. A row for `queued` starts after the first text of `overlap` arrives. These two overlapping streams share the same host sample interval.

Times are in milliseconds. `ttft_ms` ends at the first text or tool-call fragment of the validated reply. `last_text_ms` is present only for the comparison's text streams. `wall_ms` includes the complete reply. The peak process footprint is the high-water mark observed by that point. Host swapout deltas use the request endpoints except for the original local short series, where the counter was unchanged throughout. The hash is over UTF-8 response text or the compact JSON pair of function name and parsed arguments, with sorted keys. It omits transient tool IDs. The completion count is the server's own count.

The four `final-` series use #179. The two `prior-local-` series and the `comparison-unprimed`, `comparison-primed-short` and `comparison-warmup-short` trials use #177. Both `pressure-local-` series use #176. These runs report compressed bytes on the host immediately before and after each request. The compressor reading can decrease. It includes the rest of the machine.

For the final pairs, `ready_ms` starts just before spawning the server and ends after the readiness check. Earlier local and Metal runs began just after dispatch. In `final-local-long`, `process_first_ms` runs from spawn to the first tool fragment. In `final-comparison` it runs from spawn through the first greeting text. Where present, `greeting_done_ms` runs from process launch through the greeting. The launch measurements repeat on each row of that process. A blank field means that observation is unavailable. In particular, the original request log did not include a pressure flag.

`file_read_ms` measures the explicit backbone read in `comparison-primed-short`, before the server timer starts. `greeting_normal_pressure` and `greeting_swapout_delta` come from sampling the greeting after readiness. We also checked host pressure and swap counters at discrete points before and after each greeting. Short runs took the first of these readings at readiness, extended runs just before launch. We did not sample continuously during startup. `normal_pressure` and `swapout_delta` cover the request itself. A pressure flag of one means every sample in that interval was normal. Warnings or swapouts in a measured interval exclude the entire pair. The separate warmup processes are outside those intervals.

For the local tests, use the [original and deployed arguments](#before-and-after-deployment) and the [65,532-ID request](#service-workload). In each set of four pairs run the original first in pairs one and three. Before each long trial cool for at least 45 seconds and wait for eight consecutive seconds of stable memory. On the short tests allow at least 12 seconds of cooling and rotate the first task by one for each pair. Use the [quiet-host checks](#choosing-the-language-target) before each launch in both sets. The local short test sends a greeting before the three measured requests.

For the final comparison against oMLX, use the [matched settings](#matched-65536-token-comparison). The extended Quench run includes `--park-gib 2`. The separate three-task comparison and the greeting-only warmups use the default eight slots and 8 GiB. The three-task runs on #179 reported at most one parked conversation at 0.2 GiB. The [local service](#local-service) retains its independent 2 GiB limit.

For the final matched pairs, run two untimed processes of the same engine in succession before each measured process. Wait for stable host memory and cool for at least 11 seconds before each warmup. Use the greeting below with streaming off, 12 output IDs and a new cache directory. Require the answer `hello`, shut down each process and wait for eight consecutive seconds of stable host memory. Cool for at least 45 seconds before the extended run, 20 seconds for the three short tasks, with nominal thermals and a quiet host. After the measured launch and greeting, wait for the same memory check and at least 10 or eight more seconds respectively. In each series, start oMLX first in pairs one and three, Quench first in two and four. Repeat excluded pairs in their original order. Keep the results of the initial attempts. The final rows preserve the original pair order followed by any repeats.

[Generator runs](../../benchmarks/decoding-2026-12-13.csv) use the three [adapter prompts](../../tools/adapter_bench.py), 2,048-row chunks, greedy decoding and 256 output IDs. Input and output hashes cover all IDs as little-endian uint32. The decode clock covers the 255 IDs after the first. The load and first-ID clocks are separate. `max_drafts` counts only the head's drafts, excluding the target's own row. `copy_limit` sets the independent maximum number of copied IDs per proposal. Zero disables copying. A blank counter denotes a method without that statistic. Round and process order start at one.

To repeat a generator series, render the inputs with `prompts(model)` from that module and check the prompt hashes first. Feed each ID array on standard input to `build/quench-generate "$MODEL" --ids-stdin --tokens 256 --chunk 2048 --kv-cache bf16`. Use `--kv-cache nvfp4` for `expert-nvfp4`. Follow the recorded `order` for each task and round, starting a new process each time. Set `--metallib` to the library corresponding to the two build columns.

- For the expert and Metal trials, append `--no-autotune --dflash "$DRAFT" --copy-drafts 8 --dflash-max-rows 6`. Use four rows for NVFP4.
- For `heads-bf16`, run [deep tuning](../tuning.md) first with BF16 KV and the same draft model. Append `--mtp 0`, `--copy-drafts 8` or `--dflash "$DRAFT" --copy-drafts 8` for plain, tuned MTP or DFlash2.
- For `copy-mtp` and `copy-dflash2`, use the copy prompt only. Specify `--mtp 2 --experimental-batch-verify --experimental-draft-vocab 32768` or `--dflash "$DRAFT"`. When `copy_limit` is nonzero, add `--copy-drafts 8 --copy-limit N` with the stated value of `N`.

[Startup trials](../../benchmarks/startup-2026-12-14.csv) use the same three [adapter prompts](../../tools/adapter_bench.py). Each process sends code, code again, reasoning, copy and code again, with no stop IDs. Use `qd_engine_stream` in greedy mode, with prewarming on open. Ask the primary Qwen4 for 64, 64, 64, 128 and 64 IDs. Ask all other checkpoints, including Swift, for 32 IDs each time. The prompt hash covers the five concatenated binary SHA-256 digests of little-endian uint32 IDs. The output hash covers the single concatenated sequence of returned uint32 IDs in the same byte order.

Set the capacities and chunks in the CSV. Use four parking slots with a 2 GiB budget, reuse except on Qwen3.5 and an early mark only for Qwen4. Use overlapped batched verification and `copy_gram=8` for Qwen4 and Inkling. Use DFlash2 without calibration, up to six target rows on the primary and four on Swift. Inkling can use its bundled DSpark head. Nemotron-H and Qwen3.5 run plain. The [primary, Swift and draft digests](qwen4-verification.md#throughput) all matched. The [Inkling hash](adapter-qualification.md#greedy-output-and-speed) and [Qwen3.5 checkpoint](adapter-qualification.md#packed-qwen35-matrices) matched the earlier trials. The sorted hash maps for NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit and mlx-community/Qwen3.5-0.8B-4bit have SHA-256 `b125aad4bd2cc07e6d9d4d0ebe2b2f07778cb3ea684b923c2c0532d1b5656ee3` and `2596c2e1d38e0376863c42f69b639bb4099c6dfefca5a2e708a632faddd67b5c`.

Pair zero warms both builds for each session. The first session alternates which build starts first. A later session repeats an excluded pair in its original order. Wait at least five seconds for a quiet host before each launch. Exclude a whole pair if either process reads more than 8 MiB from disk through its last stream, in addition to the thermal and memory limits below. The read fields are cumulative Darwin `ri_diskio_bytesread`. The initial footprint and Metal counts follow opening. Peak footprint uses `ri_lifetime_max_phys_footprint` through the last stream. The sampled Metal maximum is the largest `stage_bytes()` reading after open or a stream. Intermediate allocations may be higher.

For the final service pairs, [replay pairs](../../benchmarks/replay-2026-12-13.csv) and generator rounds, `eligible=0` excludes the whole group from timing comparisons. We required nominal thermal endpoints, normal pressure, no new host swapouts and a process footprint within the 28 GiB budget. Excluded replies still count for correctness.

<details>
<summary>Exact text inputs and scoring for the extended comparison</summary>

Use one user message each, SSE with usage, temperature and top-k zero, top-p one, seed 47, no presence penalty and `chat_template_kwargs.enable_thinking=false`. The token limits for `intro`, `write`, `patch`, `guide` and `queued` are 12, 128, 128, 768 and 12. Use the [frozen tool request](dflash-performance.md#65536-token-tool-request) for `cold` and `warm`. The code and guide input SHA-256 digests over little-endian uint32 IDs are `d9039702f0ce1952c8ab64bb85d9cfd547c423ac65c0dcfde6019d41fa35dde9` and `58c5e5f33ccee3ddb246bd42e85fe014bad78a41b6affa32134b98550b4c3d4c`.

```python
intro = "Reply with exactly the word: hello"
write = ("Write a brief note to a colleague about a code review. "
         "Start with Hi Alex and explain that the parser tests passed.")
patch = (
    "Implement the missing function in Python. Use only the value for key 137 from this table. "
    "The rows are key followed by offset.\n"
    + "".join(f"{i:04d} {(i*43+17)%1009:04d}\n" for i in range(810))
    + "\nReturn just two lines of raw Python, without Markdown: def adjust(n): "
    "and an indented return n + OFFSET. Replace OFFSET with the integer from the row for key 137."
)
guide = (
    "Reference log of evening observations for a community garden. "
    "Each row gives plot, soil moisture in percent, and air temperature in Celsius.\n"
    + "".join(f"plot {i:04d} soil {20+i*3%24} temp {16+i%11}\n" for i in range(4258))
    + " x" * 9
    + "\nWrite a 2,000-word practical field guide for volunteers watering this garden. "
    "Begin with the exact title Garden watering guide on its own line. Cover soil checks, "
    "drip irrigation, mulch, and drainage, in that order. Include a worked example and "
    "a checklist for each topic. Use prose and headings. Do not quote the log."
)
queued = "Reply with exactly the word: ready"
```

The short controls require the specified word after stripping whitespace. The note must begin with `Hi Alex` and contain `parser` and `pass`, ignoring case for those two words. The Python syntax tree must match a two-line `adjust(n)` function returning `n + 863`. The guide must start with the requested title and reach 768 output IDs. This checks delivery of a sustained stream. The limit cuts the guide short of 2,000 words.

</details>
