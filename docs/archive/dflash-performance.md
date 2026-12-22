# DFlash2 on Qwen4 oQ4, December 11, 2026

This report covers [PR #117](https://github.com/DeeStiz/quench/commit/4441bc5a1998eaa90e16ebd0840704a2b2822786). For binary defaults and server configuration options see [the server guide](../server.md).

The [verification report](qwen4-verification.md) covers the later reduction-order and boundary fixes. For profiling both heads use [the updated submission path](engine-audit.md#measuring-speculative-decoding).

## What changed

- The draft attention cache holds the 2,048 most recent positions. RoPE still uses absolute positions. At capacity 65,536, five layers × K and V × two heads × 128 BF16 values now reserve **10 MiB** instead of **320 MiB**. Below 2,048 positions the fixed ring can cost more. This is allocation arithmetic. Each rolling-state snapshot, including parked save points, now includes a 10 MiB ring image.
- Prefill skips draft taps and projections for whole chunks that will be overwritten before the next save point or prompt end. With 2,048-row chunks, 65,536 tokens and 8,192-token save points, the draft needs 8 of 32 chunk commits. Trunk prefill still runs all 32.
- Each of the seven draft positions merges 64 blocks of 16 candidates instead of 64 blocks of 64. The verifier keeps its original vocabulary and top-64 kernels. The stage test compares both sizes to a stable sort, including ties across blocks and a nonfinite input.
- DFlash2 and DSpark select sampled verification widths using expected confidence under the proposal distribution. Decisions stop at the first unprofitable extension. Looking at later scores before excluding a proposal can reveal that proposal and bias sampling. Blocks now have disjoint proposal RNG indices even after early rejection. Seeded sequences can change from the prior build. Greedy width scoring is unchanged.
- A same-budget greedy retry of the resident prompt skips parking a duplicate suffix. The server still restores the prompt, decodes and calls the stream handler. Changing the stop condition or disconnecting early may leave a shorter suffix resident. Sampled requests and budget changes retain normal parking.

## How to reproduce

Use the 48 GiB M5 Max on AC and one engine at a time. The candidate code is `a9b7b6d`. The native baseline is `77cd946df127e08e0a605313dc146a8bb682589b`. Use the installed `TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp` and `RadixArk/Qwen4-35B-A3B-Dflash2` checkpoints. The SHA-256 of the seven lowercase oQ4 shard SHA-256 digests in filename order, each followed by LF, is `d007fb8ed818309926157b49c27aaeb55d04c8a7408633d69005ff50ff045d44`. The draft weights have SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.

Set `MODEL` and `DFLASH` to the two checkpoint directories, `PY` to the test interpreter, `REQ` to the pinned request file and `OUT` to the timing output path. Use the [approved isolation procedure](../../AGENTS.md) for the GPU and benchmark commands.

```sh
make portable-test
make verify-width-test build/stream_cli build/stages.metallib build/quench-server
# After approval, draining requests and pausing consumers
quench-build gpu --consumers-paused -- "$PY" tests/dflash_test.py "$MODEL" "$DFLASH" build/stream_cli build/stages.metallib
QUENCH_PROFILE_DRAFT=1 quench-build benchmark --consumers-paused -- build/quench-server "$MODEL" --port 18093 \
  --dflash "$DFLASH" --kv-cache nvfp4 --capacity 65664 \
  --presence-penalty 0 --omlx-tool-descriptions
# From another shell while the isolated server is running
"$PY" tools/measure_tool.py "$REQ" "$OUT" --backend native --port 18093 --key-file /dev/null
```

The profile writes totals to stderr by verification width for DFlash2 blocks. Copied blocks contribute only to overall totals. The draft GPU time includes pending rollback and commit work. Phase times in milliseconds follow `QD_PHASES` in `src/decode_graph.h`. Server start and end samples bracket the engine call. Swap counters cover the host, while footprint, compression and page-ins cover the process. Send time covers writes through that sample. These are diagnostic counters and can overlap.

## 65,536-token tool request

Use the unmodified [pinned oMLX](kernel-gate-run.md) request at `9f86abb`, SHA-256 `9e69b52150ecda829cb621cea71c593592400634e3ecdf50cf20922d0c8e4ae0`. The optional tool flag fills missing top-level property descriptions with empty strings. For this fixture the resulting reference encoding matches all 65,536 captured IDs (little-endian uint32 SHA-256 `1785255d7f19e759fa0015d3b8d4916b1bed5714ff6e658ab1b93be420565a53`). The default template yields 65,532 tokens. The server still defaults to 65,536 positions. Use 65,664 to leave room for the answer.

Two fresh loaded native servers received a cold request followed by the same request with exact prefix reuse. Both produced `lookup_inventory` for station `Cedar` in 28 tokens each time, reusing 0 then 65,536 prompt tokens. Each verified 48 drafts and accepted 18. Client timing starts before the HTTP request and ends at the first correct tool fragment. There was no separate warmup prompt. NVFP4 KV differs from the [historical BF16 run](kernel-gate-run.md), so these timings cannot rank the engines.

| Run | Cold s | Warm s | Cold first ID s | Cold end footprint MiB | Compressed MiB | Host swapout pages during cold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 20.330 | 0.206 | 20.07 | 2,965 | 493 | 12,095 |
| 2 | 22.004 | 0.214 | 21.74 | 2,969 | 422 | 0 |

This build missed 12 s cold. The [later matched BF16 runs](engine-audit.md#final-build) met the target in all four pairs. Thermal state was 1 throughout the samples. Footprint was measured at engine return, so peaks may be higher. The earlier instrumented build with duplicate parking took 1.047 s warm, including 0.83 s parking about 1 GiB. The final runs parked zero bytes. Prefill dominates cold latency. Next, time the routed expert kernels and sparse attention per chunk at long context.

## Fixed-token comparisons

Each case used alternating fresh processes (baseline then candidate, reversed, then baseline first again) and `--dflash "$DFLASH" --kv-cache nvfp4 --copy-drafts --chunk 2048 --tokens 256`. Times exclude setup. First ID includes prefill. Throughput uses the remaining 255 tokens and decode wall time. The table reports medians and the maximum reported process footprint in MiB across three runs per arm. Mapped model size is separate.

Use the checkpoint's Qwen4 chat encoder with one user message and `add_generation_prompt=True`. Source excerpts come from the candidate tree, read as text. Input hashes below use SHA-256 of Python's default `json.dumps(ids).encode()`.

| Task | User content | ID count | Input hash |
| --- | --- | ---: | --- |
| Reasoning | Explain how to find a counterfeit coin among 12 with three weighings using a balance scale when the counterfeit could be heavy or light. Show the decision tree. | 56 | `385e592b5dcb65284978d7640014e4aa80e9ce61db2eb03426cd098b05e5a4e6` |
| Review | Review this C code for concurrency issues and write a patch to address them. + newline + first 14,700 characters of `src/stage_device.m` | 4,417 | `bfa7b98807b9fe5485dc336dc0ffe155ad9bd30fb35ccb8f773694e2e1822ca8` |
| Summary | Summarize the implementation of this program with particular focus on the prefill algorithm. + newline + first 54,000 characters of `src/decode_loop.c` | 17,974 | `bb524ff394c7a33d0e67d3583d06c048be95fe66c8bc3dcc07e4f7f789fa74e5` |

| Task | First ID s, base → candidate | Decode tok/s | Decode GPU s | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Reasoning | 0.097 → 0.080 | 234.6 → 261.4 | 0.993 → 0.928 | 647 → 656 |
| Review | 1.501 → 1.448 | 146.4 → 148.7 | 1.598 → 1.585 | 1,746 → 1,736 |
| Summary | 6.656 → 6.474 | 111.0 → 112.6 | 1.955 → 1.936 | 1,787 → 1,708 |

All 18 processes matched the 256 output IDs and verification statistics of the first baseline run for their task. Thermal state was 1 at both boundaries of each run. Host swapouts rose by 91,312 pages across the window including service restoration. Timing is exploratory. The long prompt's candidate decode ranged from 102.0 to 118.1 tok/s, wider than the median difference. These runs do not qualify a general speedup.

## Checks and experiments

- The CPU selector test varies a proposal across 10,000 quantiles. Its width stays fixed and the 90% candidate appears 9,000 times. This targets one source of bias. It does not establish model-wide distributional parity.
- The DFlash2 stream test exercises NVFP4 with 2,048-row chunks and BF16 with 513-row chunks, seeded exact replay, a parked 8,192-token mark, a fork at 9,371, greedy retries and continuation after a shorter retry. Compare all IDs and draft counts against fresh, equally split prompts.
- The initial NAX draft projection experiment changed a greedy reasoning output at zero-based ID 128. Interleaved routed experts and parallel offsets with 16-row tiles on partial chunks gave no consistent timing advantage in the exploratory runs. None of these experiments ship.

## Intermediate chunks

The [follow-up comparison](adapter-qualification.md#qwen4-intermediate-prefill-chunks) covers the final-layer cache writes, draft acceptance and complete output IDs on two prompt lengths. Only fast DFlash2 prefill chunks with more than eight rows and another chunk pending can omit the unused final query, attention output and feed-forward work.

The [next prefill trials](adapter-qualification.md#qwen4-prefill-and-tool-latency) cover chunk size, affine projection reads, expert input packing and time to the first correct tool delta.

[Expert row gather and NVFP4 prefill](adapter-qualification.md#qwen4-expert-row-gather) reduced graph scratch by 128 MiB at 8,192 and 65,536 prompt IDs. Replay checks cover both KV modes and the 131,072-ID retry.
