# Current implementation and performance

Status as of December 10, 2026 (PRs through #110). This page summarizes what runs and what has been measured. Linked reports hold configurations and earlier measurements; stage-gate reports record decisions as they were made.

## What runs

Everything below runs on the 48 GiB M5 Max with the `TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp` checkpoint, in C and Metal, with no Python in the process.

### Shared engine

- **Loading.** C parses the checkpoint index and shard headers, maps the weights, binds them to the graphs, prewarms the graphs and makes the weights resident. The same parser serves the `build/quench` inspector.
- **Prefill.** Chunks of up to 2,048 rows. File-backed PLE rows are read concurrently. Graph scratch sizes are rounded to powers of two so graphs share buffers, and a 6 GiB cap stops a graph before submission.
- **Decode.** A C loop replays saved graphs, with optional MTP drafting at depths 1–3. The target verifier always uses the full vocabulary.
- **Context.** Up to position 65,536. From 2,052 keys, attention is sparse over selected index blocks.

### `build/quench-generate` ([commands](fixed-token-generation.md), [engine](native-engine.md))

Token IDs in, token IDs out, one greedy request at a time. For 32 or more IDs it uses depth-2 MTP, batched verification, the 32,768-ID draft vocabulary and copied drafts; shorter requests decode plainly. `--mtp 0` decodes plainly, and `--mtp N` makes the other options opt-in.

### `build/quench-server` ([chat server](server.md))

- OpenAI-compatible chat completions with streamed reasoning and text and Qwen4 tool calls.
- Sampling (temperature, top-p/top-k, min-p, presence penalty, seed). It is exact under MTP: each ID is drawn from the target distribution, and drafts only decide how many rows a verification covers.
- A guard that closes reasoning stuck restating itself.
- A C tokenizer and chat renderer that match the checkpoint's own.
- Prefix reuse across turns.
- Conversation parking: when another conversation takes the GPU caches, the current one is copied to RAM and restored when it returns.
- Save points every 8,192 positions, plus one where a prompt leaves a held conversation, so a rewritten or forked history restarts partway through.
- Runs as the LaunchAgent `<label>` and serves the user's coding tools.

**Not built:**
- concurrent requests;
- support for other models;
- the full 64K tool-request performance gate.

The Neural Engine is not used; an earlier exploration found no advantage.

## How correctness is checked

- **Python reference, bit for bit.** `tests/reference/` holds the runner the engine was ported from, as a test oracle. It takes MLX's masked attention plan, which the engine now replaces past 2,051 keys (`--masked-attention` restores it), so parity holds with that plan. Parity tests compare each C graph with it op for op, then compare output tokens and every state buffer. This covers decode, MTP with both verifiers, and prefill chunks of 1–2,048 rows, dense and sparse, verified to 32,771 keys.
- **Pinned oMLX (`9f86abb`), for accuracy.** `tools/check_accuracy.py` judges logits and per-layer error against oMLX's own differences across chunk sizes. With 2,048-row chunks, prompts of 2,052, 3,000 and 4,100 IDs passed; every greedy disagreement was a near-tie, as oMLX's own are.
- **Server state, exactly.** Reused, parked and save-point state must give the same output IDs as a fresh engine with the same chunk boundaries. The draft statistics must match too, except after prefix reuse, which is checked within 0.15 of fresh acceptance. Tokenizer and chat rendering are checked against the checkpoint's Python. [Server tests](server.md#tests)

## Current performance

Single-machine measurements in fresh processes, unless marked as a live session.

| Measurement | Result | Conditions |
| --- | --- | --- |
| Decode, server configuration, after #106–#108 | 133.7 / 147.9 tok/s (medians; before #106: 107.2 / 121.0) | 4,100 / 45,000 IDs, greedy, 128 tokens, five alternating fresh-process pairs with identical IDs, December 10. Absolute rates drift with machine state over a session (the same build ran 155–169 tok/s at 4,100 IDs earlier that night); compare alternating pairs |
| Decode, verbatim copy | 316–336 tok/s with copied drafts against 205–210 without | 2,847-ID prompt asking for a 260-line file back unchanged, 400 tokens |
| Decode, depth-2 MTP with copied drafts | 285 / 223 / 132 / 188 tok/s (geometric mean 199) | 120 IDs / 3,000 code / 4,100 document / 8,300 repeated, before #106 |
| Decode, plain | 121 / 113 / 113 / 109 tok/s (geometric mean 114) | The same prompts |
| Decode in a live opencode session | median 94 tok/s (80–152) | 80 requests on December 9, contexts up to 51,000 tokens, replies of 100+ tokens |
| First ID | 0.07 / 0.70 / 1.15 / 2.19 / 13.7 s | 120 / 2,100 / 4,100 / 8,300 / 65,000 IDs, 2,048-row chunks |
| Server first token, same session | median 0.21 s / 0.44 s / 10 s | continued turn (17) / restored from RAM (46) / prefilled from zero (16) |
| Parking copy | 0.05–0.22 s each way | Conversations of 12,000–39,000 tokens |
| Peak footprint | 5.4 GiB (`quench-generate`, 65,000 IDs) | oMLX: 22.5 GiB. The server adds parked conversations, up to `--park-gib` (8) |

**Against oMLX 0.8.6rc1** in the same harness:
- Quench reaches the first ID sooner at every length measured; at 65,000 IDs, 17.7 s against 19.6–20.3 s (both measured before the later prefill fusions).
- With copied drafts it decodes faster on all four prompts: 125–285 tok/s against 98–202.
- Plain decoding of long prompts is 3–6% slower.

[Baseline against oMLX](baseline.md) · [Copied drafts](copy-drafts.md) · [Fastest configuration](baseline.md#fastest-configuration)

Earlier comparisons made while Python still orchestrated decoding are recorded in [draft vocabulary](draft-vocabulary.md) and [attention replay](attention-replay.md); the native loops have since replaced them.

## Experiments and findings

| Direction | What was learned |
| --- | --- |
| MTP | Depth 2 with batched verification is best. Depth 3 was never better, and adaptive depth gave nothing. Re-measured after the faster verification kernels (December 10): a depth-3 block took 15.3 ms against 13.15 for 2.42 against 2.21 IDs, 148–152 against 155–161 tok/s at 4,100 IDs. Acceptance matches oMLX's where outputs agree. Copied drafts (gram 8, up to 7 a block) win on repetitive text. |
| Draft vocabulary | 32,768 IDs is best. 16K had lower acceptance; the full head is always authoritative. |
| PLE reads | Rows depend on the token and the two-token history. Concurrent reads from mapped shards raised cold-prompt decode from 67.5 to 94.5 tok/s. A row LRU and prefetch gave no reliable win. |
| Kernels | Exact hyper-connection fusions gained 0.3–2.7%, about 0.7 µs per removed dispatch, so fusing the MoE router into the expert GLU (40 dispatches a token) would save about 0.3% and was not built. Expert-overlap, grouped-expert, vector-width and chained-draft variants gave no consistent win. Large projections run near 500 GB/s; small dependent steps hold decode near 360 GB/s.<br>Not built (December 9):<br>• Merging the hyper-connection kernels into neighbouring projections. Skipping a kernel group saves only 1–2 µs of barrier per step ([decode profile](decode-profile.md)), and those mixes stream 8.5 MiB a layer, so the time is in weight streaming.<br>• Chaining drafts into the verification on the GPU. The verification needs host PLE reads keyed by the drafts (a GPU PLE gather over 11.9 GiB was dropped earlier), and all host time is about 0.27 ms a token (about 4%).<br>• Reading shared expert weights once per verification block: expert-overlap variants already gave no win. |
| Prefill | Hyper-connection fusions and faster block selection brought 65,000 IDs to 13.7 s (0.41–0.45 s a chunk). 4,096-row chunks, 128-row expert runs and deeper prefetch were rejected. |
| Long-context attention | Accuracy against pinned oMLX passed on December 9 (`check_accuracy.py`, 32 forced tokens, oMLX at 512-row chunks with 256-, 384- and 768-row runs as noise): max KL 0.065 at 4,100 IDs and 0.115 at 12,000, against noise of 0.110 and 0.086 (the masked plan: 0.051 and 0.120). Every greedy disagreement was a near-tie (margin 0.625 or less). The full suites passed too (#98). Up to eight sparse rows now attend over the selected keys in 32 partitions, not MLX's masked plan. That plan visits every position and grows to 512 partitions past 32,768 keys. Block selection uses 1,024 threads a row and picks the same blocks. Measurements:<br>• A 45,000-key layer takes 89 µs, against 631.<br>• Plain decode GPU time per token at 45,000 tokens is 9.7 ms, against 11.6 (16,000 tokens: 9.3 against 10.1).<br>• MTP GPU time per verification is 10–24% lower.<br>The FP32 partial sums sit slightly closer to an FP64 reference than the masked plan's. `--masked-attention` restores the old plan.<br>Dropped: index scoring with one thread per 128-wide block for up to eight rows took 132 µs per layer at 45,000 keys, against 34 µs for the 32-row matrix tile. |
| Sampling | With argmax drafts, decode at 36,000 tokens runs at 102 tok/s greedy, 87 at temperature 0.55 and 64 at 1.0 (acceptance 0.65 / 0.51 / 0.22). Hence the server's thinking default of 0.6.<br>Dropped: drafts that add the target's Gumbel noise to the head's logits / temperature (the target drawing by Gumbel-max with the same noise) were accepted less often than argmax drafts at temperature 0.6, top-p 0.95, top-k 20: 0.55 against 0.58 at 4,100 and 45,000 tokens. At these settings the sampled ID is usually the argmax, which argmax drafts already guess.<br>Not built: verifying the head's second candidate for the first draft as an extra row. A depth-2 block yields about 2.2 IDs in 14.4 ms; the first draft is rejected about 30% of the time and the second candidate would match the draw perhaps half of those, so about +0.15 IDs for about 3 ms more, roughly 12% slower. Replacing the second draft with it loses more (that draft pays off about 45% of the time). Sibling rows would also need forked DeltaNet and PLE history state and tree attention masks. |
| Serving | Exact scratch sizes grew without bound over a session (14 GiB by 36,000 positions); power-of-two rounding holds it at 1.1–1.3 GiB. Before parking, subagent and compaction requests displaced the main conversation and about half of a live session's requests prefilled from zero; with parking, 46 of 80 restored from RAM and 16 started from zero.<br>Idle wake-up: after 1–20 s idle a 30-token prompt's first token took 0.29–0.52 s, against 0.10 back to back. One small dispatch a second for 300 s after a request (`--keep-warm`) holds it at 0.07 s. |
| Drafting during verification | Dropped December 10. The draft head costs about 0.8 ms of a depth-2 block, not the 3 ms estimated from the depth-3 difference (that difference is mostly the extra verified row, about 2 ms): on the verbatim-copy prompt a 3-row copy block, which drafts nothing, took 11.4 ms against 12.2 for a depth-2 block, and the per-kernel profile at 4,100 IDs (31 tokens, 13 blocks) puts the head's own kernels (`mtp_*`, the 32,768-ID `vocab_project_q6`, its single-row projections) at about 0.33 ms a token. Drafting the next block while the current one verifies shares the same bandwidth-bound GPU, so it could hide at most that 0.8 ms in the roughly 45% of blocks whose drafts are all accepted (about 3%), and would need the head's state rolled back on every other block. |
| Verification kernels (#106–#108) | `affine_vector_three_q{4,8}_r2` replaces `affine_vector_three` for three-row verification at 4 and 8 bits: the bit width is a compile-time constant and each simdgroup computes two output rows sharing the activation loads, with each row's arithmetic unchanged (bit for bit, tested in `stage_test`; the Python reference uses it too). Isolated, 8 bits, medians of three alternating passes: qkv 55.4→40.3 µs, z 36.5→22.1, out 37.5→21.4, kv 8.7→7.8; 1 or 4 rows a simdgroup were no faster. With the server's defaults (128 tokens, three alternating fresh-process pairs, identical IDs) a verification block took 13.6–15.9 ms against 14.9–17.9 at 4,100 IDs and 17.3–17.8 against 19.3–22.8 at 45,000; the new build won all six pairs (median 143.6 against 135.7 tok/s at 4,100). The main build slowed in later pairs, so the larger 45,000 gap overstates the gain. The same change for 4 to 8 rows (`affine_vector_four_q{4,8}_r2`, `affine_vector_n_{5..8}_q{4,8}_r2`, used by copied drafts) followed: qkv 68.7→38.8 µs at 4 rows and 141.4→62.5 at 8, out 38.7→26.0 and 76.0→41.3. Copied blocks are rare in the benchmark prompts (14 copied drafts in 128 tokens), so end to end it measured +1.5% at 4,100 IDs (139.4 against 137.2 tok/s, three pairs, identical IDs). The hyper-connection down and up projections (`hc_window_down8_low`, `hc_window_up8_mix`) got the same treatment for 2 to 8 rows (`_r2` to `_r8`): one threadgroup reads each code byte once for every row, each row's arithmetic unchanged. Isolated at 3 rows: 8.4→7.2 and 13.3→11.5 µs; 1 row was slower, so plain decoding keeps the old kernels. End to end the new build won all 10 alternating pairs with identical IDs: 139.3 against 135.1 tok/s at 4,100 IDs and 138.0 against 133.4 at 45,000 (medians). Vector loads of the code bytes were tried first and gave wrong output: checkpoint weights are mapped at any byte offset (`FileWord` and `FileBF16` have alignment 1), and the kernel tests upload aligned buffers, so only `native_entry` against `main`'s output caught it. Sharing one `float4` shuffle across four rows' 32-lane sums was no faster. Depth-3 MTP was re-measured with the faster verification kernels: a block took 15.3 ms against 13.15 at depth 2 for 2.42 against 2.21 IDs, 148–152 against 155–161 tok/s at 4,100 IDs, so depth 2 stays. MoE at 3 rows (`moe_one_glu`, `moe_one_down`, December 10, isolated, 40 layer sets): all rows choosing different experts ran at about 530 GB/s (57.0 and 29.2 µs), the memory limit; all rows choosing the same experts took 37.7 and 24.7 µs against 25.1 and 12.3 for one row. A version computing each expert once for every row that chose it (each row's arithmetic unchanged, bit for bit) was much slower (94 µs for the same-experts GLU): the repeated work was arithmetic spread across threadgroups, the repeated weights already came from cache, and gathering it into one threadgroup serialized it. Not built. Overall, `main` at `e205a05` against `fbf847f` (before #106–#108), five alternating fresh-process pairs with identical IDs: 133.7 against 107.2 tok/s at 4,100 IDs and 147.9 against 121.0 at 45,000 (medians). |
| Long-context decode | Measured on December 9 with greedy 128-token runs: plain decode GPU time is 8.5–8.9 ms a token at 4,100 IDs and 8.8–9.3 at 45,000, and a depth-2 verification block 14.4–14.9 ms against 14.6–16.6 (145 and 134–150 tok/s). Long context now costs 0–10%. In the Python reference's per-kernel profile, block selection (+0.22 ms a token, the 256-thread kernel the engine no longer uses) and index scoring (+0.05 ms) grow the most. |
| Lower-bit dense weights | Dropped December 10. Every dense projection is 8-bit (routed experts 4-bit, head 6-bit). A 6-bit three-row verification kernel (`affine_vector_three_q6`, four values in three bytes as in `vocab_project_q6`, exact to half a bf16 step against MLX's own 6-bit packing) ran no faster than 8 bits on two of four shapes (medians of three alternating passes: qkv 33.3 against 37.0 µs, out 22.7 against 26.9, z 27.7 against 20.8, kv 7.3 against 6.8), and 4 bits gained only 10–26%. With 6-bit variants needed in about a dozen kernels (row, verification, hyper-connection, MoE shared expert, prefill, MTP) and a quality cost, it was not built. The BF16 source of the 624 8-bit tensors (Qwen revision `849378c`, before abliteration) is in `~/models/Qwen4-35B-A3B-bf16-dense-source`; `mx.quantize` at 8 bits reproduces the stored codes, scales and biases of untouched tensors exactly. |
| Copied drafts in agent sessions | December 10, CPU replay of the engine's copy rule (gram 8, latest earlier occurrence, 2 misses pause 8 blocks) over 60 recent Codex sessions: each assistant output (message or tool-call input) scored against the session before it, 1.27 million output IDs. At the current limit of 7, copy blocks produced 33% of output IDs at 5.1 IDs a block, and 42% of copy blocks were accepted in full; at 15, 6.8 a block; at 31, 7.9. These are another model's outputs and exclude reasoning, which copies less, so live shares will be lower.<br>Cost, measured on the verbatim-copy prompt from block counts and GPU time (December 10): a copy block of 3 rows takes about 11.4 ms and each further row about 2.05 ms (8 rows: 21.6 ms), against 12.2 ms for a depth-2 block there. About half of each extra row is the MoE reading that row's 8 experts (about 0.57 GB), so it is memory-bound. A full 16-row copy block would yield 16 IDs in about 38 ms (0.42 IDs a ms) against 8 in 21.6 (0.37); rejected rows cost about 2 ms each. Modelled policies (December 10, `tools/copy_model.py` over the same 60 sessions, block costs above, depth-2 blocks at 2.21 IDs, rows past 8 extrapolated at 2.05 ms): against no copies, fixed limits of 4 / 5 / 7 / 8 / 10 / 15 gain +9.9 / +9.7 / +8.8 / +8.0 / +6.3 / +1.2%, and adaptive limits that widen after a fully accepted copy do worse than fixed 7 (7→10 +8.3%, 7→15 +7.3%, 4→15 +7.5%; 5→7 +9.6%). Partial matches are common and each rejected row costs about 2 ms, so 9–16-row copy blocks were dropped. Limit 4 models about 1% above 7 on agent sessions but measured 308 against 336 tok/s on the verbatim-copy prompt, so the limit stays 7. |

## Next

1. **64K prefill.** 0.41–0.45 s a chunk against about 0.39 for the oMLX server; the routed-expert kernels (about 34 TFLOP/s against 50 for dense projections) are the place to look.
2. **Thinking temperature.** Acceptance under the server's sampling defaults is about 0.6 against 0.65 greedy; a lower thinking temperature than 0.6 would narrow it but changes output, so it is the user's choice.

Model files and bulk traces are not committed.
