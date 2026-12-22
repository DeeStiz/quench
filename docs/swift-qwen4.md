# Swift Qwen4 on the M5 Max

December 12, 2026. Swift runs in the existing Qwen4 adapter. The checkpoint changes model behavior. Changing the drafter or reasoning setting is a separate experiment.

The [later verifier](archive/qwen4-verification.md) resolved the width differences on the tested fixtures. In the [December 14 service setup](archive/engine-audit.md#local-service), Swift ran as an NVFP4 alternate with `--dflash-max-rows swift=4`, while abliterated oQ4 ran with BF16 KV and six rows. See [strict task results](archive/engine-audit.md#task-results) before comparing scores across builds.

## Reproduce

Use the [exclusive GPU procedure](../AGENTS.md) and `make build/quench-server build/quench-generate build/chat_cli build/stages.metallib`. Keep the original checkpoint. The two models are too large to run together on this 48 GiB machine.

- **Original** is the installed TokenAI-zer abliterated oQ4 MTP fine-tune. **Swift** is [mlx-community oQ4e MTP at 5c169c2](https://huggingface.co/mlx-community/Swift-Qwen4-35B-A3B-oQ4e-mtp/tree/5c169c21169f34542a4dfae451243e6491d96a58). The parsed config, tokenizer ranks, 3,260 tensor names, shapes and dtypes match. The seven shard digests, hashed as in [DFlash2](archive/dflash-performance.md#how-to-reproduce), give `d007fb8ed818309926157b49c27aaeb55d04c8a7408633d69005ff50ff045d44` and `b8a7150669a0f70d2e213a28fa38493a0f2dfab29d25f21d53797d70252ae60b` respectively.
- Both use the same RadixArk draft weights (`50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`) for DFlash2. MTP uses each model's embedded head. Quantization, abliteration, context, sampling, tasks and serving stack differ from the [publisher evaluation](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B). This comparison cannot isolate post-training effects or reproduce Terminal-Bench.
- Source starts at `6b5e41b` with the changes in this report. Generator SHA-256 for four-row runs was `27f89f3761668387fcf6b8ab3b3d3d843e1ffa45719332c7fd2d53bb3e2852ff`, Metal library `bd1750c458490bb825537e3bb8e878a2e3f3f6e5ad952cb5f4bdfd9c2ac94634`.

```sh
BASE="$HOME/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"
SWIFT="$HOME/models/Swift-Qwen4-35B-A3B-oQ4e-mtp"
DF="$HOME/models/Qwen4-35B-A3B-Dflash2"
# Repeat with BASE. Use a new output file for each run.
quench-build benchmark --consumers-paused -- python3.15 tools/adapter_bench.py "$SWIFT" build/swift4.jsonl \
  --compare qwen4 --dflash "$DF" --dflash-max-rows 4 --kv-cache nvfp4 --chunk 2048 --tokens 128 --rounds 3

# Switch between original MTP and Swift with a named drafter on an isolated server.
quench-build gpu --consumers-paused -- python3.15 tests/qwen4_switch_test.py "$BASE" "$SWIFT" "$DF"
```

## Greedy verification

Fresh processes in plain, MTP, DFlash2 order, reversed in round two. Each model's plain IDs are its own reference. Medians in decoded IDs/s exclude setup and prefill. NVFP4 KV, up to 2,048 prompt IDs per chunk, copied drafts on both speculative paths. The four-row cap allows at most three DFlash2 proposals per verification. Copy blocks can still use eight rows.

| Model and input | Plain | MTP | DFlash2 capped at four |
| --- | ---: | ---: | ---: |
| Original, C merge sort | 126.5 | 220.4 | 245.0 |
| Swift, C merge sort | 126.6 | 249.1 | 249.9 |
| Original, divisibility | 127.7 | 228.9 | 242.8 |
| Swift, divisibility | 127.1 | 244.9 | 251.9 |
| Original, copy | 119.1 | 446.7 | 455.3 |
| Swift, copy | 118.7 | 423.9 | 435.0 |

All 54 runs matched all 128 IDs for the corresponding model and task. Thermal state 1 at both boundaries. Host swapouts stayed at 123,393,667. Maximum process footprint reported by the generator was 1,423.3 MiB, excluding most file-backed weights. Swift and original ran in separate groups. Small differences across checkpoints need repeated interleaved trials.

**Before the [verification fix](archive/qwen4-verification.md).** With the earlier adaptive ceiling of eight, DFlash2 reached 306.0 and 315.9 IDs/s on Swift coding and reasoning, but differed from plain at zero-based IDs 50 and 49 in both rounds. Original diverged at 71 and 74. MTP matched all three prompts on both. Four rows avoid some wide projection kernels. That matched these fixtures, with no guarantee of equivalence for other prompts, copy blocks, sampling or long runs. Defaults remain unchanged.

## Cold prompt and cache reuse

One fresh server per configuration, in table order. Use the [pinned tool procedure](archive/dflash-performance.md#65536-token-tool-request), including the unmodified request model field and the server's active-model fallback. Confirm the active checkpoint via `/v1/models`. All eight calls returned the correct Cedar arguments in 28 tokens. The exact retry reused all 65,536 positions. Seconds to first tool fragment exclude loading.

| Model and draft | Cold | Warm | Cold end footprint MiB | Thermal start → end |
| --- | ---: | ---: | ---: | --- |
| Swift MTP | 13.427 | 0.111 | 2775 | 0 → 0 |
| Original MTP | 14.092 | 0.120 | 2775 | 0 → 0 |
| Original DFlash2 default | 14.885 | 0.161 | 2837 | 0 → 1 |
| Swift DFlash2 default | 15.470 | 0.168 | 2836 | 1 → 1 |

No host swapouts during these cold requests. Thermal differences and one pair per arm preclude ranking them. Neither checkpoint met 12 seconds in this trial. The [later matched comparison](archive/engine-audit.md#final-build) met it on the original checkpoint.

## Task completion

[reasoning_bench.py](../tools/reasoning_bench.py) measures complete non-streamed HTTP responses. It scores raw JSON integers and arrays, the small C assignment after removing whitespace and a two-turn inventory call with a fixed result. An incorrect call fails immediately. The script never runs generated code. A correct value wrapped in Markdown fails the format requirement. The `code` suite uses five additional input/output problems about an LRU cache, half-open intervals, integer overflow, stable sorting and a ring buffer. These small checks do not establish general coding quality. The `extended` and `full` suites add 61 generated tasks ([evaluation guide](evaluation.md)); `all` remains the ten described here.

Start each arm as a fresh primary and wait for `/v1/models` to confirm the expected active checkpoint and draft mode. Omit the drafter flags for MTP or omit only the row cap for the normal DFlash2 path. Use the same named request model as the primary. The example uses two shells in the same exclusive window.

```sh
quench-build benchmark --consumers-paused -- build/quench-server "$SWIFT" --port 18196 \
  --capacity 65664 --kv-cache nvfp4 --omlx-tool-descriptions --presence-penalty 0 \
  --dflash "$DF" --dflash-max-rows 4

python3.15 tools/reasoning_bench.py Swift-Qwen4-35B-A3B-oQ4e-mtp build/swift-tasks.jsonl \
  --port 18196 --suite all --strict-format --effort low --temperature 0 --seed 117
```

Per turn, the limit is 4,096 generated IDs with top-p 0.95, top-k 20 and presence penalty 0. Sum all request times, including failed cases. Exclude startup, model switching and local grading. The JSONL includes full model replies and usage. Keep it outside version control. A nonzero exit on a scoring miss is intentional.

### Exploratory trials

On the five mixed tasks at xhigh without a formatting system message, all four combinations passed only two strict checks each, both greedy and at temperature 0.6 with seed 118. Markdown and extra prose were common. Swift MTP took 7.54 s against 9.13 s for original MTP when greedy, but gave 38 instead of 39 in the trace. Sampled Swift MTP took 12.41 s against 12.00 s. Shorter reasoning is workload-dependent.

Adding `--strict-format` supplies the same machine-readable output instruction to both models. On the first mixed greedy run with default-width DFlash2 at xhigh, Swift took 5.33 s and 1,487 reasoning IDs against 12.18 s and 2,902 for original. Both scored 4/5. Swift added arithmetic to the final inventory answer and original fenced the JSON trace. At low effort that same pair took 5.23 and 5.19 s with 4/5 and 5/5. These were single profiled runs. Neither result is a general speed ratio.

### Integration checks

The reference checks had zero mismatches on 1,152,334 tokenizer cases, 32 renders and six parses. The named alternate test switched from original MTP to Swift DFlash2, back, and to Swift again in 5.16–5.33 s per switch. Both servers passed streamed usage, disconnect, tool and prefix tests. The long Swift prompt hit the test's 400-ID output cap, so its prefix reuse result says nothing about answer quality. With the default DFlash2 width, Swift replay matched output IDs and draft counts across ring wrap, exact retry, parking and fork restoration at NVFP4/2,048 and BF16/513.

### Ten-task comparison

Three fresh-server rounds per arm, profiling off, `--suite all --strict-format --effort low --temperature 0 --seed 117`. The order was A/B/C/D, D/C/B/A, C/D/A/B. These are repeats of the same ten tasks. Each configuration repeated its visible text, reasoning text, usage totals and scores. The draft counts include copies. The later named row-limit option changes server argument routing only.

| Arm | Model and draft | Correct | Seconds per suite | Median s | Thinking IDs | Total IDs | Drafts accepted / proposed |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| A | Original DFlash2, up to 8 | 10/10 | 12.963, 13.174, 13.908 | 13.174 | 3,278 | 3,400 | 2,660 / 3,653 |
| B | Swift MTP | 10/10 | 20.301, 19.717, 20.371 | 20.301 | 3,980 | 4,101 | 2,539 / 3,437 |
| C | Original MTP | 9/10 | 17.908, 18.044, 18.501 | 18.044 | 3,413 | 3,539 | 2,108 / 3,040 |
| D | Swift DFlash2, up to 4 | 10/10 | 16.780, 15.546, 17.025 | 16.780 | 3,287 | 3,408 | 2,348 / 3,211 |

Original MTP missed the half-open intervals problem. Thermal state was 0 or 1. One Swift DFlash2 trial incurred 48 host swapouts. Other trials had none. Comparisons mix different generated sequences and verification widths. For Swift, four-row DFlash2 took 17.3% less time than MTP. The ring task alone went from 7.89 to 3.32 s, while intervals rose from 1.99 to 3.00 s. The original default still finished the suite fastest.

To keep the original primary at its default width while adding Swift with a separate limit, append these flags to a server that already has the original model and its `--dflash` argument.

```sh
--alt-model "$SWIFT" --alt-dflash "Swift-Qwen4-35B-A3B-oQ4e-mtp=$DF" \
  --dflash-max-rows Swift-Qwen4-35B-A3B-oQ4e-mtp=4
```

Use the explicit ID `Swift-Qwen4-35B-A3B-oQ4e-mtp` with the [model selection API](server-api.md#selecting-a-model). Switching discards the previous session cache. Send the original ID to switch back.

### Sampling sensitivity

With the same ten tasks at low effort and temperature 0.6, seeds 118 and 119 reversed the ranking. Swift MTP scored 10/10 in 15.41 s and 8/10 in 17.63 s. Original default DFlash2 scored 8/10 in 21.65 s and 10/10 in 16.33 s. Both 8/10 runs missed intervals and ring arithmetic. Two seeds do not establish a sampling advantage.
