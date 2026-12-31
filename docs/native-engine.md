# Native engine

This report traces the Qwen4 port and its measurements. The public [engine API](../src/engine.h) now dispatches through [`src/adapter.c`](../src/adapter.c). See [runtime compatibility](runtime.md#running-a-model) for other adapters, [stage sessions](ace-music.md#one-process-one-stage-device) for component sharing and [current status](current-status.md) for subsequent changes.

The inference path has moved from the Python runner into C, Objective-C (only to bridge Apple frameworks) and Metal. Python remains for tests and tooling, such as parity checks and benchmark drivers. The Python runner itself is now the test oracle in `tests/reference/`. Throughout this page, "the Python runner" means that reference. The work went in four steps, each verified against it before it replaced anything:

1. **Decode graph builder (done).** Build the one-row decode token graph in C.
2. **Decode loop (done).** Read PLE rows, patch and replay the encoded graph, submit and take the argmax in C.
3. **MTP loop (done).** Draft and verify in C, with single-row or batched verification.
4. **Prefill and request entry point (done).** Load the checkpoint, prefill and serve a request in C. `build/quench-generate` runs a request from token IDs to token IDs without Python (below).

## Request bounds

Every text adapter reserves `prompt IDs + requested output IDs - 1` cache positions. Both counts must be positive. Prefill produces the first output and the final output never needs a cache slot. The native limit is the [model's own maximum](memory-planning.md#longest-context), up to 1,048,576 positions. The [HTTP server](server-lanes.md#qwen4-behaviour-and-limits) rejects a prompt at or above capacity and clamps the output budget to the remaining room.

In an exclusive GPU window, run `make engine-capacity-test MODEL=/path/to/checkpoint` for each adapter. This exercises both C entry points, including a request that exactly fills the cache after rejected budgets. The Qwen4 [state test](../tests/native_state_test.py) checks that a rejected multi-chunk prefill leaves position, bank and two-token PLE history intact.

## Decode graph builder

`src/decode_build.c` (with `src/decode_build_layers.c` and `src/decode_build_draft.c`) records the dispatches for one decode token as a plain `qd_op` array: embedding, the layers (40 in the released checkpoints) including PLE, the final mixer, vocabulary projection and argmax. `qd_submit` (`src/decode_submit.c`) plans the barriers with `src/decode_graph.c`, encodes the ops and runs them as one submission. Kernel choice and parameters follow the layer types and the bound tensor sizes. Bits and group size are read from each affine family and checked against the layouts the decode kernels require.

The builder covers one row and fused experts while the position plus one is at most 1,048,576 (`QD_ENGINE_MAX_CAPACITY`, versus 65,536 in the Python attention cache), with `attention_dense_vector` below 1,024 keys, the masked partition plan from 1,024 and selected index blocks from 2,052 (see [past 1,024 keys](#past-1024-keys)). It refuses positions outside that range. It emits the block-index update on every fourth token when the cache capacity exceeds 2,048. Scratch comes from a size-keyed arena reset at each layer, the same allocation order as `ForwardDevice.scratch_scope`, so buffer aliasing and the barrier plan match the Python runner.

The Qwen4 graph supports `linear_attention` and `full_attention` layers, 2 to 48 of them in any order that has both kinds. Before opening Metal, the loader ([`src/qwen4_config.c`](../src/qwen4_config.c)) checks the declared dimensions, expert routing width, indexer settings, activations, normalization epsilon and rotary parameters against the kernels, which are written for one size each. An incompatible declaration names the field, its value and the reason. [Qwen4 dimensions](qwen4-dimensions.md) traces every setting to the code that fixes it. `make qwen4-dims-test` covers the check and `make qwen4-graph-test` the builder at other layer counts, both without a GPU; the [configuration tests](../tests/qwen4_config_test.py) run the refusals through `quench-generate` for top-level and nested text configs.

Weights are bound by checkpoint tensor name (a column slice as `<name>[512:640]`) and state by role, such as `state.layers.0.conv.1`. Weights come from the C checkpoint binder (below). The Python runner still binds its own state buffers, so it can continue a session the C loop started; a model told to own its state creates them instead (below).

`qd_prepare` must succeed before graph construction. Missing optional views, an MTP head or verification state must not suppress errors from required bindings. For file-backed Qwen4 weights, the builder checks dtype, rank and dimensions, including the expert axis and packed row widths. [The binding test](../tests/forward_binding_test.py) changes types and axes while preserving byte counts. Raw buffer bindings have no shape metadata and still require the expected storage. [The graph test](../tests/native_graph_test.py) checks an empty table and an undersized norm buffer. [The prefill test](../tests/native_prefill_test.py) shortens real DeltaNet, attention and PLE bindings and aligned shared-expert copies by one byte. Use at least 2,052 positions to include both sparse index norms. [The Python binding](../tests/reference/native_decode.py) shares the largest padded I/O buffers across chunk sizes for both attention plans. A large MTP fold consumes the trunk residual and needs an ID and position for every padded row. [The entry test](../tests/native_entry_test.py) compares both plans with and without MTP at 2,048-row chunks when given a long fixture.

## Decode loop

Run `make ple-tables-test` for the Qwen4 n-gram reader and decoder metadata.
The host checks the 248,320-ID vocabulary, history IDs, 16 contiguous head
ranges and up to 256 partitions. Each packed row uses 64 bytes of U32
codes and 8 bytes each of BF16 scales and biases. The multipliers, lengths
and offsets are I64 vectors. The test uses a small temporary checkpoint.

The PLE gather maps each shard with a random access hint because the
n-gram hashes scatter rows. During an asynchronous DFlash2 draft,
the pending token and its history are already known. Quench
[requests those pages early](experiments.md#qwen4-cold-embedding-reads)
with `F_RDADVISEV` when available. This does not advance the history.
Verification still reads every row, including the pending token's,
after the draft selects the block width.

`src/decode_loop.c` runs greedy one-row decode steps over a prepared model. Each step:

1. Hashes the token's 16 PLE n-gram rows and starts reading them on a background queue.
2. Rebuilds the `qd_op` list, which takes about 0.02 ms.
3. Selects a saved encoding of the graph by a hash of its kernels, buffers and threadgroups. Plain decode has one variant per recurrent bank, with or without the block-index update.
4. Checks that the kernels, buffers and threadgroups still match the saved variant, and patches only the parameters that changed.
5. Waits for the rows after encoding, then commits and reads the argmax.

Each variant is encoded once. `qd_decoder_prewarm` encodes the variants a run will use before it starts: each graph is built at positions 0 and 3, which between them cover the bank, row-count and index-update structures, and again at 1,028 and 1,031 for the masked attention plan; later runs only patch parameters. A shape the request's capacity cannot hold is skipped, and the loop still encodes any shape it meets that was not warmed. `tests/reference/reference_generate.py` prewarms during setup, before the request clock starts, and reports `native_prewarm` (seconds and saved variants); `--no-prewarm` restores encoding on first use as a control. A server would do this once per model load. A failed row read, a failed submission or nonfinite logits end the session. After a failed read the command buffer is ended without a commit; that path has no test yet, so the decoder does not continue past it.

`qd_decoder_run` takes all of these steps in one call. It encodes each step into one of two command buffers while the previous step runs: steps 2–4 for the next position and bank need only the position, so once a step completes only its ID, the next step's PLE rows and the commit remain. A step whose variant is not encoded yet, or that needs an eviction, is encoded after the wait instead; with dispatch profiling on the steps run one after another. Over 256 tokens this cut the time per token outside the GPU from about 0.47 to 0.28 ms, 2–3% of decode ([plain decode overlap](archive/baseline.md#plain-decode-overlap)). `tests/reference/reference_generate.py` hands decode to it after prefill when no MTP head, boundary capture, profiling or control flag is set. It returns to the Python runner at position 65,536 and reports `native_decode_steps` and `native_host_ms_per_token`. `--python-decode` keeps the Python steps as the control. `tools/capture_decode_graph.py` passes it so captures still record decode ops (and the historical fixed-token harness measured the native loop before `tools/bench_engine.py` replaced it). Binding adds about 3 ms to request setup. `tests/reference/native_decode.py` binds the loop to the runner's buffers and PLE tables once per request until step 4.

On December 8, 2026, five alternating fresh-process pairs per prompt used the coding and reasoning prompts from the MTP measurements, 64 tokens, chunk 8 and the oMLX prefill schedule:

| Prompt | Native loop | Python decode | Pairs won |
| --- | --- | --- | --- |
| Coding | 110.8 tok/s | 104.5 tok/s | 5 of 5 |
| Reasoning | 110.3 tok/s | 105.1 tok/s | 5 of 5 |

These are medians. All 20 runs emitted the expected IDs, with nominal thermal state and no swap-outs. Median GPU time per token was 8.35–8.4 ms on both paths, and process CPU per token fell from about 1.8 ms to 1.2–1.4 ms. An earlier set of pairs, which called the C step once per token from Python, measured 110.2 against 101.5 and 108.7 against 101.6 tok/s.

Host time per native step averaged:

| Phase | Time per step |
| --- | --- |
| Encoding 1,288 dispatches | 0.24 ms |
| Commit to GPU start | 0.11 ms |
| GPU end to wake | 0.10 ms |
| One-time variant encoding, spread over the run | about 0.1 ms |
| Waiting for PLE rows after encoding | 0 |

Reading the rows before encoding, as the first version did, cost 0.33 ms per token and gave no gain over Python decode. The PLE rows were in the page cache in these runs; a cold prompt was not measured.

On the 1,015-ID prompt with 16 tokens, the loop decoded through position 1,022 and handed the remaining steps to the Python runner. All 16 IDs matched a `--python-decode` run.

## MTP loop

`qd_decoder_speculate` runs `native_mtp.speculative_greedy` in C, with the single-row verifier or the batched one (below), for draft depths 1 to 3 and an optional draft vocabulary limit. Each block:

1. Asks the draft head for up to `depth` guesses in one submission (`qd_build_block`). Each guess is 45 ops: embedding, input fusion, the head layer with fused experts, the mixer, the vocabulary projection over the draft limit and the argmax. Guesses chain on the GPU: guess *i*+1 embeds guess *i*'s token from `mtp.draft.token.<i>` and reads its mixer residual, copied to `mtp.draft.hidden.<i+1>`. The same submission first carries the previous block's work from step 3 (and, with batched verification, its rollback).
2. Verifies the pending token and the guesses one row at a time with the decode graph (`qd_build_verify`), stopping at the first mismatch. The verify graph is the decode graph with its argmax writing `vocab.row_token.0`. A rejected guess never enters the trunk's KV, recurrent or PLE history. Each verified row's residual is copied out after its submission.
3. Rewinds the head to one past the block's start and folds the accepted guesses with their verified residuals: 18 cache-only ops for the keys, values and index. A block without guesses folds the pending token instead. The fold's inputs are written at once, while the GPU is idle; its ops run at the start of the next block's draft submission, or in a final submission after the last block.

Each piece of a draft submission (rollback, fold, each guess) is saved and patched as its own graph segment and replayed into one command buffer, with a barrier between segments, so the number of saved variants stays small. On December 8, 2026, five alternating fresh-process pairs per prompt compared this two-submission loop with the previous one (PR [#53](https://github.com/DeeStiz/quench/commit/dd4524f9a1b04753b53659d5eef46bca85d96aac)), in the batched configuration below (depth 2, 32,768-ID draft vocabulary, 64 tokens, chunk 8). Median rates were 182.2 against 178.5 tok/s for coding (5 of 5 pairs) and 181.7 against 177.4 for reasoning (4 of 5 pairs). All 20 runs emitted the expected IDs with unchanged acceptance, nominal thermal state, no swap-outs and the same 0.683 GiB peak footprint. GPU time stayed at about 5.0 ms per token; commit-to-GPU-start plus GPU-end-to-wake fell from about 0.27 to 0.13 ms per token. The memory-pressure guard rejected three runs, which were repeated. If a guess's logits are nonfinite, the chained guesses after it read an out-of-range embedding row before the loop detects the bad token and ends the session, which is also where Python stops. With the full vocabulary that read lands one row past the embedding table, so the session may end with a Metal dispatch failure instead.

Native head and trunk positions must stay within 1,048,576. `tests/reference/reference_generate.py` uses the C loop for `--mtp 1` to `3` when the whole request fits, unless a diagnostic flag or `--python-decode` is set; otherwise Python runs every block. The JSON `mtp` stats have the same fields as the Python loop.

The first port (PR [#52](https://github.com/DeeStiz/quench/commit/c2a10a3123f85b3649f199861eaf988d50b3c3b4)) kept the Python submission pattern, with every guess and every verified row a separate round trip; with single-row verification it could not beat plain decode. On December 8, 2026, three alternating fresh-process rounds on the Japan prompt (`--chunk 4`, 64 tokens, oMLX prefill schedule, depth 2, full draft vocabulary, 32 of 62 guesses accepted) measured:

| Path | Decode rate |
| --- | --- |
| C MTP loop | 96.4–97.1 tok/s |
| Python MTP loop (`--python-decode`) | 89.6–90.3 tok/s |
| Plain C decode | 110.9–111.3 tok/s |

All nine runs emitted the same IDs, with nominal thermal state and no swap-outs. Only this configuration was timed. `tools/bench_engine.py` now compares `build/quench-generate` with oMLX directly ([Checking a completion](fixed-token-generation.md#checking-a-completion)).

Through `reference_generate.py`, these runs matched their `--python-decode` twins in IDs and `mtp` stats:

| Request | Native steps | Result |
| --- | --- | --- |
| Japan, depth 3, 32,768-ID draft vocabulary, 64 tokens | 63 | Identical |
| Coding repeated to 1,015 IDs, depth 3, 9 tokens (last position 1,022) | 8 | Identical |

With 10 tokens the same request exceeds the limit and runs entirely in Python, producing the same first 9 IDs.

### Prewarming

On December 8, 2026, prewarmed runs were compared with `--no-prewarm` in alternating fresh-process pairs (64 tokens, chunk 8, oMLX prefill schedule; the MTP rows use depth 2, batched verification and the 32,768-ID draft vocabulary). Rates are medians:

| Workload | Prewarmed | `--no-prewarm` | Pairs won |
| --- | --- | --- | --- |
| Coding, MTP | 189.1 tok/s | 184.3 tok/s | 4 of 4 |
| Reasoning, MTP | 190.3 tok/s | 183.4 tok/s | 5 of 5 |
| Coding, plain decode | 113.0 tok/s | 111.5 tok/s | 3 of 3 |

Prewarming saved 17 MTP variants in about 28 ms and 2 decode variants in 8 ms, moving that time from decoding into setup; first-ID time was unchanged. Graph preparation per token fell from 0.13–0.17 ms to about 0.015 ms. All runs emitted the expected IDs with nominal thermal state and no swap-outs. The memory-pressure guard rejected both arms of the first coding MTP pair three times each, while other applications held about 10 GB of compressed memory, so that pair is excluded. These rates are higher than the earlier tables for the same configurations from the same day, so compare only within a table.

Prewarming also compiles the pipeline of every kernel in the signature table and commits one tiny submission that uses the residency set. Before this, the first submission of a request waited 340–375 ms between commit and GPU start while the mapped checkpoint became resident; an empty submission did not trigger that wait, but a single small dispatch did. Pipeline compilation itself was cheap (all 63 in a few milliseconds, with the system shader cache warm). On December 8, 2026, alternating fresh-process pairs with `--no-prewarm` as the control (same configuration as above, medians) measured:

| Prompt | Decode | First ID | `--no-prewarm` | Pairs won | First chunk | Prewarm |
| --- | --- | --- | --- | --- | --- | --- |
| Coding | MTP | 0.178 s | 0.558 s | 2 of 2 | 43 / 423 ms | 0.58 s |
| Coding | Plain | 0.167 s | 0.546 s | 3 of 3 | 41 / 413 ms | 0.36 s |
| Reasoning | MTP | 0.246 s | 0.637 s | 3 of 3 | 43 / 436 ms | 0.44 s |
| Reasoning | Plain | 0.236 s | 0.612 s | 3 of 3 | 41 / 413 ms | 0.37 s |

The residency wait moves into setup, which a server pays once per model load. All 22 runs emitted the expected IDs, with nominal thermal state and no swap-outs. The memory-pressure guard rejected both arms of the first coding MTP pair, so that pair is excluded.

### Batched verification

The optimized path changed in [`03f398f`](https://github.com/DeeStiz/quench/commit/03f398f389caec18b0cebdc0dc72b17e34aac5ea). With batched verification and the default attention plan, the engine keeps an untouched DeltaNet anchor bank and compact post-convolution and gate buffers. It replays accepted rows at the next block and flushes outstanding work on exit. The original per-row checkpoint scheme described below remains relevant to reference comparisons. [Commit `70c0802`](https://github.com/DeeStiz/quench/commit/70c08020f33bd2a9574bee6016829609b7917226) measured 7.5 MiB of intermediate buffers in place of 516 MiB of snapshots.

#### Original MTP implementation

With `--experimental-batch-verify`, step 2 of each block becomes one submission. `qd_build_verify_rows` builds the trunk graph for the pending token and all guesses (2 to 8 rows: up to four with head drafts, up to eight with [copied drafts](copy-drafts.md); about 1,050–1,075 ops since the [hyper-connection fusions](archive/baseline.md#decode-kernels), 1,292–1,315 before). It follows `NativeTarget.verify`: per-row affine kernels (`affine_vector_three_q{4,8}_r2`, `affine_vector_four_q{4,8}_r2` and `affine_vector_n_{5..8}_q{4,8}_r2`, which compute two output rows per SIMD group with the bit width fixed at compile time, or `affine_vector` over two rows), one-threadgroup hyper-connection kernels for 2–8 rows (`hc_window_down8_low_r{2..8}`, `hc_window_up8_mix_r{2..8}`), fused experts for every row, the checkpointing convolution and scan kernels that keep each row's recurrent state, a copy of each row's PLE convolution input, and one argmax per row into `vocab.row_token.<r>`. Before a block with guesses the loop copies the PLE convolution window (147 KB) to the host. On a rejected guess, `qd_build_restore` (62 ops) keeps the accepted prefix: it restores that window, replays the kept rows into it, and selects the kept row's recurrent state and residual. The bank flips once per block, and the PLE history is recomputed from the kept tokens. The stats report `experimental_batch` and one target call per block, as in Python.

While the draft submission runs, the loop builds the block's verify graph (its row count is known before the guesses are), patches its saved variant and encodes it into a second command buffer. Once the guesses are read it copies the PLE convolution window, writes the row IDs, reads the PLE rows and commits. A verify variant that has not been encoded yet, or one the draft submission uses, waits for the drafts as before, as do runs with dispatch profiling on; `--no-overlap` turns the overlap off as a control. `reference_generate.py` reports `native_overlapped_verifications`.

Dispatch timestamps require synchronous submission for both MTP and DFlash2. Turning timestamps off restores the engine's configured overlap behavior. In an [exclusive GPU window](../AGENTS.md), run `make profile-decode-test MODEL=... DFLASH=...` to compare IDs and draft counts across the transition. Omit `DFLASH` for MTP alone.

The overlap can save only the part of the encoding that outlasts the PLE read, which now runs after the guesses return. Probes on December 8, 2026 measured about 230–390 µs of verify encoding per block. Rows already in the page cache took 110–260 µs to read, which left about 130–150 µs per block to save; cold reads (200–2,200 µs) left almost nothing. Six alternating fresh-process pairs per prompt (same configuration as the table below, same build) measured:

| Prompt | Overlap | `--no-overlap` | Pairs won |
| --- | --- | --- | --- |
| Coding | 189.7 tok/s | 187.9 tok/s | 5 of 6 |
| Reasoning | 191.6 tok/s | 188.6 tok/s | 5 of 6 |

All 24 verifications of every overlapped run overlapped. All runs emitted the expected IDs, with nominal thermal state and no swap-outs. GPU time stayed at about 5.0 ms per token. The PLE wait rose from 0 to about 0.07 ms per token because the encode no longer hides it. Each prompt lost its first pair, which ran the overlapped arm first. Commit-to-GPU-start plus GPU-end-to-wake (about 0.14 ms per token) is unchanged; overlap does not address it.

The per-row snapshots, sized for eight rows, take about 516 MB. `NativeModel(batch=True)` creates them only for this mode and shares the handles with the Python runner.

On December 8, 2026, five alternating fresh-process pairs per prompt used the coding and reasoning prompts from the MTP measurements, at depth 2 with batched verification, a 32,768-ID draft vocabulary, 64 tokens, chunk 8 and the oMLX prefill schedule. Rates are medians:

| Prompt | C loop | Python loop (`--python-decode`) | Pairs won | Accepted |
| --- | --- | --- | --- | --- |
| Coding | 178.4 tok/s | 154.3 tok/s | 5 of 5 | 39 of 48 |
| Reasoning | 176.4 tok/s | 153.6 tok/s | 5 of 5 | 39 of 46 |

All 20 runs emitted the expected IDs, with nominal thermal state and no swap-outs. Median GPU time per output token was about 5.0 ms on both paths; process CPU per output token fell from about 2.2 ms to 1.2–1.4 ms. Median peak process footprint was 0.683 GiB in C and 0.671–0.673 GiB in Python; as in the earlier measurements, it excludes the mapped checkpoint. These runs did not include oMLX, so they make no comparison with it. Through `reference_generate.py`, the 1,015-ID request at depth 3 with batched verification matched its `--python-decode` twin in IDs and stats.

## Prefill graph

`qd_build_prefill` builds `NativeForward.forward` for a prompt chunk within the 1,048,576-position limit, 1 to 8 rows as described here, or up to 2,048 rows with `qd_model_max_rows` ([above 8 rows](#the-c-graph-above-8-rows)), optionally ending with the last row's projection and greedy argmax into `vocab.token`. A one-row chunk is the decode graph. For 2 to 8 rows it follows the Python runner outside verification:

- Projections use `affine_short_batch`, or `affine_short_nax` for 6 to 8 rows of the delta qkv, z and out projections, attention and the shared expert. As in Python, the delta a and b projections never take `affine_short_nax`, and the one-column shared-expert gate uses `affine_vector`.
- `route`, `expert_offsets32_parallel` and `pack_tokens` sort the rows by expert into 32-row tiles. `affine_vector` in grouped mode runs the routed GLU and `moe_scatter` combines it with the shared expert. With 8 rows the shared down projection uses `affine_staged_q8` and `sum_partitions`, which read the aligned copy bound as `<name>@aligned` when the file-backed tensor starts on an odd byte.
- Attention uses `attention_dense_vector` for up to 4 rows below 1,024 keys and the masked partition plan from 1,024. For 5 to 8 rows it uses `attention_bf16_probs` and `_value` while the chunk ends below 128 tokens (scores are summed in the order of MLX's wide GEMV: 32 lanes, or 16 from six rows above 64 keys), and `attention_short_split` and its gate from 128 on.
- Routing follows pinned MLX's order for several rows: `moe_router_vector` sums the router logits in its wide-GEMV order (as for attention scores), and `route` takes the probabilities from `mx.softmax(precise=True)` (64 threads each summing four contiguous exponentials, scaled by the reciprocal sum) before the top 8 are renormalized.
- The last row's logits follow the plan MLX uses for the chunk's row count: `vocab_project_q6_wide` (affine_qmv_wide) for 2 to 5 rows and `vocab_project_q6_nax` (affine_qmv_nax's matrix-unit order, one row) for 6 to 8. Verification rows keep `vocab_project_q6`, the one-row order of oMLX's row-exact verifier.

On a 2,052-ID prompt in 8-row chunks, all 257 prefill chunks and the first decode step now match pinned oMLX bit for bit at every layer boundary and in the logits; the first difference is at layer 23 of the second decode step (one row, 2,054 keys).

The PLE buffer must hold the chunk's rows: `ple.packed` holds `size / 1280` rows.

`qd_decoder_prefill` runs a prompt through these graphs in the chunk sizes it is given; `src/engine.c` cuts the prompt into chunks of `--chunk` rows (default 2,048), as `tools/prompt_chunks.py` does. Each chunk reads its PLE rows while the graph is prepared, then replays a saved variant as decode does. With MTP configured, the chunk's residual rows and the prompt IDs after them are then folded into the draft head (`NativeMTP.prime`): up to 8 rows in one fold as Python does, and a larger chunk in one fold too (`qd_build_prime`), which reads the residual rows in place and uses the large-row projections and hyper-connection kernels. Python folds at most 8 rows, so this path has no op-for-op reference; `--prime-parts` keeps the 8-row folds as a control, and `tests/head_prime_test.py` requires the same output and acceptance within a twentieth of the proposed drafts. On December 9, 2026 (256 tokens, depth 2, batched, 32,768-ID draft vocabulary, identical output and acceptance within two drafts) the first ID fell from 0.79 to 0.64 s at 3,000 IDs, 1.06 to 0.85 s at 4,100 and 2.13 to 1.73 s at 8,300, within 0.04 s of plain prefill. At 65,000 IDs (8 tokens, 60-second cooldowns, thermal state nominal) it fell from 16.9 to 13.8 s, with peak process memory unchanged at 6.0 GiB. The last chunk ends with the greedy ID; the last residual row is returned for MTP. `tests/reference/reference_generate.py` uses it whenever the C decode or MTP loop runs and the prompt has at most 65,536 IDs; `--python-prefill` is the control. `NativeModel` now allocates PLE rows for eight tokens and, for prefill, binds the aligned shared-down copies.

On December 8, 2026, three alternating fresh-process pairs per configuration (64 tokens, chunk 8, oMLX prefill schedule; MTP at depth 2 with batched verification and the 32,768-ID draft vocabulary) compared C prefill with `--python-prefill`. Times are medians:

| Prompt | Decode | First ID, C | First ID, Python | Pairs won | 8-row chunk, C / Python |
| --- | --- | --- | --- | --- | --- |
| Coding | MTP | 0.504 s | 0.608 s | 2 of 3 | 39.6 / 53.9 ms |
| Coding | Plain | 0.480 s | 0.612 s | 3 of 3 | 39.0 / 52.3 ms |
| Reasoning | MTP | 0.586 s | 0.728 s | 3 of 3 | 37.8 / 53.5 ms |
| Reasoning | Plain | 0.575 s | 0.692 s | 3 of 3 | 36.9 / 51.8 ms |

All 24 runs emitted the expected IDs, with nominal thermal state and no swap-outs; decode rates did not change beyond run-to-run spread. An 8-row chunk now costs little more than its GPU time (about 35 ms). The first chunk still took about 350–385 ms; that turned out to be the wait for the mapped checkpoint to become resident, which prewarming now takes at setup (above). A 1,015-ID coding prompt (128 chunks) gave identical IDs and MTP stats with either prefill, at depth 3 with either verifier and without MTP; the first ID came after 5.7–6.0 s in C and 7.3–7.5 s in Python. Prompts that long would need larger chunks, which this graph does not build.

On December 8, 2026, the Python runner spent about 15–20 ms building each 8-row chunk's graph of about 1,700 ops, plus about 38 ms in the submission, 35 ms of it on the GPU. The first chunk's submission took about 320 ms because Metal pipelines are compiled on first use. Of the 0.55 s to the first ID on the 32-ID coding prompt, about 290 ms was pipeline compilation and about 80 ms graph building in Python.

## Large chunks

The C prefill graph used to take at most 8 rows. `tests/large_chunk_reference.py` runs the Python runner with chunks of up to 2,048 rows as the reference for porting larger chunks to C. Above 8 rows, `Stage` uses the staged Q4, Q6 and Q8 projections (`affine_staged_q*`, the Q4 GLU and the 128-row variants), the DeltaNet QKV/Z and packed projections, and the Q8 hyper-connection injection. These kernels read the mapped checkpoint through byte-safe loads (`file_affine.h`), so a 2,048-row chunk binds the file's weights instead of copying them. Its first chunk allocates 0.85 GiB of new buffers. The wrapper stops a run before submission if new buffers pass `QUENCH_REFERENCE_CAP_GIB` (default 6), and `QUENCH_REFERENCE_DRY_RUN=1` stops after encoding the first chunk. PLE takes the staged Q8 projection above 8 rows, and `ple_save_conv` writes only the last nine rows of a chunk to its ring. `tests/byte_weight_test.py` checks the kernels on weights at odd byte offsets.

On December 8, 2026, `check_accuracy.py` judged 2,048-row chunks against pinned oMLX at 2,048-row chunks, each run 32 tokens fed oMLX's IDs (`--force-ids`). The noise is the largest measure over three oMLX runs with other chunk sizes:

| Prompt | Chunks | Native max / mean KL | Noise max / mean KL | Native largest layer error (noise) | Different greedy picks |
| --- | --- | --- | --- | --- | --- |
| Repeated passage, 2,052 IDs | 2,048 + 4 | 3.3e-4 / 2.0e-5 | 1.1e-3 / 6.1e-5 | 0.62 (1.2) | 0 |
| Document, 4,100 IDs | 2,048 + 2,048 + 4 | 0.032 / 0.010 | 0.095 / 0.022 | 0.40 (0.42) | 6, all near-ties |
| C source, 3,000 IDs | 2,048 + 952 | 0.069 / 2.4e-3 | 0.12 / 3.9e-3 | 0.84 (0.96) | 1, a near-tie |

All three pass. Every greedy disagreement fell where oMLX's top two logits were at most 0.5 apart, and oMLX with other chunk sizes disagrees with itself on near-ties as often. These runs were base-only: priming the MTP draft head from a long chunk has not been checked.

### The C graph above 8 rows

`qd_model_max_rows`, called before `qd_prepare`, sets the largest prefill chunk, up to 2,048 rows (`QD_MAX_CHUNK`). A model that owns its state sizes the I/O roles and `ple.packed` for that chunk; bound roles must hold each chunk. The decoder sizes its PLE row reads for that chunk too. It primes the draft head with the whole chunk in one fold above 8 rows, or eight rows at a time with `--prime-parts`. Above 8 rows, the hyper-connections, DeltaNet, attention, MoE and PLE follow `Stage`:

- Linear projections choose kernels in the same order (`linear_large`).
- Hyper-connections use `hc_merge_norm` (or `hc_norm` without an incoming write), `hc_low`, `hc_up_combine` for the 8-bit up projection (else the projection and `hc_combine`) and the Q8 injection.
- DeltaNet runs `delta_qkv_z` at 2,043 and 2,048 rows, then `delta_scan_prefill` from 64 rows.
- Attention runs `attention_dense_staged` from 32 rows, `attention_selected` once sparse, and otherwise `attention_partial`.
- The MoE routes with the tiled `projection`, uses 32-row expert tiles below 64 rows and runs a fused Q4 gate/up projection from 64 rows. The fused path uses 16-row tiles with the 512-to-2,048 Q4 or Q8 down projection and keeps 32 rows for other layouts.
- PLE uses the staged Q8 projection.

Scratch and output buffers are sized for each 32-row tile count.

The fast path uses [smaller MPP tiles](archive/adapter-qualification.md#narrow-mpp-projections) for the 32-column DeltaNet gates and the 256-column mixer and router. `narrow_projection` chooses the tile from the padded row count. It preserves the full reduction and the fallback paths above.

[`expert_offsets16_parallel` and `expert_offsets32_parallel`](archive/adapter-qualification.md#parallel-expert-offsets) use one 256-thread group. Each thread counts one expert’s tiles and runs. Two prefix sums assign disjoint ranges in expert order.

The fast Qwen4 prefill path uses `expert_row_map` for chunks of at least 64 rows. For each route, it records the source token in expert order and the inverse index for `moe_scatter`. Only the last route of an expert fills that expert's padding, pointing unused rows at token zero. [`affine_staged_q4_glu_dual32`](archive/adapter-qualification.md#narrow-q4-expert-tiles) computes 32 channels per threadgroup, gathers the two halves of each SIMD tile independently and reuses the activations for gate and up. Outputs remain in expert order through the down projection. The short path and reference graphs keep `pack_tokens`. [Measurements](archive/adapter-qualification.md#qwen4-expert-row-gather) cover scratch, output IDs and client time.

The DeltaNet a and b gate projections are now two dispatches in both runners. Python previously paired them into one, which needed a concatenated copy of the weights. `delta_gate_partials` computes each output column on its own, so the values do not change. It now reads weights through `file_affine.h`, as the other large-row kernels do.

`tests/native_prefill_test.py --large` binds one set of I/O buffers sized for the largest chunk. It checks the C graph against the Python runner op for op and checks the token, residual rows and state bit for bit. On December 8, 2026 it passed:

- at 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 952, 2,043 and 2,048 rows from positions 24 and 25;
- at 9, 31, 32 and 2,048 rows from 2,040, 2,041, 4,100 and 4,101, so chunks end past 2,052 keys or are sparse throughout.

The suites for 1 to 8 rows passed unchanged.

#### In the engine

`quench-generate --chunk` takes up to 2,048 rows, and the engine prefills in chunks of that size (`tools/prompt_chunks.py`'s schedule). The default is 2,048, the fastest measured below. A chunk longer than the prompt is cut to the prompt's length, which leaves the schedule unchanged and sizes the I/O buffers for the prompt. `reference_generate.py` keeps its default of 4, because its Python prefill takes at most 8 rows.

The memory guard is `qd_model_scratch_limit`. Building a graph fails before anything is submitted when its new scratch buffers would take the model's scratch past the limit. Scratch is kept for reuse and never freed. The engine's limit is 6 GiB (`QD_ENGINE_SCRATCH_LIMIT`), or `--scratch-limit-gib`. The JSON reports `scratch_bytes` and each chunk's `prefill_chunk_s`. A 2,052-ID prompt in chunks of 2,048 and 4 created 0.74 GiB of scratch and peaked at a 1.42 GiB process footprint. At `--scratch-limit-gib 0.3`, the 3,000-ID prompt failed on its first chunk with "scratch would reach 0.36 GiB".

`reference_generate.py --c-prefill --python-decode` prefills in C and decodes in Python. With `--boundaries` it saves the logits the last chunk leaves in `vocab.scores`, so `check_accuracy.py` can compare the first position. `NativeModel(rows=...)` gives every chunk size one set of I/O buffers (`share_storage`). `tests/native_engine_reset_test.py` adds a configuration with 64-row chunks, depth 2 and batched verification.

On December 8, 2026, `check_accuracy.py` judged C prefill in 2,048-row chunks, with Python decoding fed oMLX's IDs, against the same oMLX runs and noise floors as the Python reference above. All three prompts passed with the reference's figures: largest KL 3.3e-4, 0.032 and 0.069, and the same near-tie greedy disagreements. This is expected, because the C graph is bit-identical to the Python runner. On the 3,000-ID prompt, depth 2 with single-row verification produced the same 32 IDs as plain decoding.

Speed was measured with `build/quench-generate` in fresh processes, plain decoding, 32 tokens. The chunk sizes 8, 512 and 2,048 alternated within each prompt, over three rounds. Thermal state was nominal at the start of each series and fair from the second round on. Swap use was unchanged (12.0 GiB in use before and after). Medians:

| Prompt | Chunk | First ID | Per chunk | Scratch | Peak footprint | Decode |
| --- | --- | --- | --- | --- | --- | --- |
| Repeated passage, 2,052 IDs | 8 | 10.40 s | 0.04 s × 257 | 0.14 GiB | 0.62 GiB | 92.5 tok/s |
| | 512 | 0.62 s | 0.14–0.17 s × 5 | 0.30 GiB | 0.87 GiB | 91.8 tok/s |
| | 2,048 | 0.55 s | 0.51 s + 0.04 s | 0.74 GiB | 1.42 GiB | 90.6 tok/s |
| C source, 3,000 IDs | 8 | 15.56 s | 0.04 s × 375 | 0.13 GiB | 0.64 GiB | 92.5 tok/s |
| | 512 | 1.07 s | 0.16–0.17 s × 6 | 0.53 GiB | 1.12 GiB | 84.9 tok/s |
| | 2,048 | 0.86 s | 0.52 s + 0.33 s | 1.14 GiB | 1.85 GiB | 83.8 tok/s |
| Document, 4,100 IDs | 8 | 22.01 s | 0.04 s × 513 | 0.15 GiB | 0.69 GiB | 90.7 tok/s |
| | 512 | 1.49 s | 0.16–0.17 s × 9 | 0.31 GiB | 0.93 GiB | 85.6 tok/s |
| | 2,048 | 1.16 s | 0.53 s + 0.63 s + 0.04 s | 0.76 GiB | 1.48 GiB | 82.6 tok/s |

2,048-row chunks reach the first ID 19 times faster than 8-row chunks, and 512-row chunks are within 0.1–0.3 s of them. A 2,048-row chunk takes about 0.5 s, or 0.25 ms per row; an 8-row chunk takes about 5 ms per row. Each chunk size gave the same IDs in all three rounds.

Between chunk sizes, the IDs agree on the 2,052-ID prompt. On the other two prompts they differ at near-ties, as with oMLX at different chunk sizes; `check_accuracy.py` covers that above. Decode after the larger chunks was slower on the two longer prompts (83–86 against 91–93 tok/s). The thermal state differed between runs, and decode after prefill is not what this change targets, so this is noted, not explained. On December 8, 2026, `quench-generate`'s default became 2,048.

## Past 1,024 keys

This section records the original masked attention path and scratch allocation experiments. Current Qwen4 uses selected keys past 2,051 and power-of-two scratch pools. `--masked-attention` restores the reference attention path for comparisons. See [later measurements](archive/qwen4-history.md#experiments-and-findings).

From 1,024 keys, attention for up to 4 rows takes the plan `Stage.attention` uses there before sparse selection: `attention_masked_partition` over 64 partitions at exactly 1,024 keys and 128 after, then `attention_masked_gate`. Prefill chunks of 5 to 8 rows keep `attention_short_split`. From 2,052 keys (more than 512 index blocks) attention is sparse, as in `Stage.attention`:

- The index projection reads all 640 columns of `indexer.index_qk_proj` (the dense graphs read the `[512:640]` index keys only), and `attention_append` takes the index keys at stride 640. The draft head's fold still reads only the index keys.
- `normalize_rope` with `indexer.q_layernorm` makes four 128-wide index queries per row, `index_scores_reduced_32x128` scores them against the normalized block bank, and the [radix selector](archive/adapter-qualification.md#sparse-index-selection) picks up to 512 complete blocks per row in block order. The engine uses 256, 512 or 1,024 threads per row. The Python oracle uses 256.
- For 1 to 4 rows on a GPU whose architecture name ends in "s" (Max class, as MLX's `device_info` reports), `attention_mask_blocks` turns the picks into a mask for `attention_masked_partition` and `attention_masked_gate`, with 128 partitions up to 8,192 keys, 256 to 32,768, 512 to 65,536. Otherwise `attention_partial` over 8 splits and the flat `attention_gate` attend over the picks. One row took the 8-split path until the [sparse decode change](archive/baseline.md#sparse-attention-decode).

The bank width, the mask width and their buffers grow every 128 keys, so each step to a new width is a new variant. The Python reference stops at 65,536. The native limit is 1,048,576 (`QD_ENGINE_MAX_CAPACITY`).

Prewarm covers the shapes below 2,052 keys only. Past that, a request encodes each new width of each graph kind on first use, once per 128 keys, and a verification whose variant is new waits for its drafts instead of overlapping them.

The scratch buffers for block scores and masks change size with each bank width and row count. The builder keeps scratch pools by exact size, as `ForwardDevice` does, so its pool table now grows as a hash table instead of stopping at 256 sizes. Like Python's, these buffers are never freed. At 65,536 keys, the score buffers for decoding, verification and 8-row prefill would total about 300 MB.

On December 8, 2026 the sparse graphs matched the Python runner op for op and bit for bit with prompts repeated to 2,030, 2,100, 8,180, 8,190 and 32,766 IDs:

- decode across 2,052 and 8,192 keys
- single-row and batched MTP at depths 1 to 3
- batched verification of 2 to 4 rows from 2,100, 8,190 and 32,766 IDs, the last two crossing to 256 and 512 partitions
- prefill chunks of 1 to 8 rows from 2,044 and 2,300
- the prefill loop over 4,200 IDs (336 evictions per decoder)
- model-owned state
- the engine reset test with 12 variants
- batched MTP with the Python binding path (`QUENCH_PYTHON_BIND=1`)

The short-prompt suites and `make forward-test` passed unchanged. Parity is verified to 32,771 keys. The 1,024-partition plan beyond 65,536 was outside that test, and the `attention_partial` plan for 2 to 4 rows on non-Max GPUs cannot run on this machine.

Single requests with `--omlx-prefill-schedule --chunk 8` and 64 tokens, at thermal state fair. These ran before large chunks; [2,048-row chunks](#in-the-engine) cut the first-ID times below to about a second:

| Prompt | Path | First ID | Decode | Notes |
| --- | --- | --- | --- | --- |
| 2,100 IDs | `quench-generate`, depth 2, batched, 32,768-ID draft vocabulary | 15.0 s | 112.4 tok/s | 41 of 43 accepted; 139 variants; 0.96 GiB peak |
| 2,100 IDs | `quench-generate`, plain | 15.6 s | 72.7 tok/s | 0.66 GiB peak |
| 2,100 IDs | `reference_generate.py`, C prefill and decode | 12.1 s | 86.9 tok/s | all 64 IDs equal the Python run |
| 2,100 IDs | `reference_generate.py --python-prefill --python-decode` | 14.3 s | 83.6 tok/s | |
| 8,300 IDs | `quench-generate`, depth 2, batched, 32,768-ID draft vocabulary | 50.1 s | 136.1 tok/s | 41 of 43 accepted; 244 variants, no evictions; 1.24 GiB peak |

These are single runs, not alternating pairs, so read only their scale: prefill runs at about 165–175 IDs per second, as in Python, and sparse decoding is slower than the 165 and 96 tok/s measured at 2,030.

The split plan sizes its partitions from the key count, so prefill meets a new graph shape every 32 positions for each row count and bank, and a 2,051-ID prompt needs more than the decoder's 256 saved variants. When every slot is saved, the least recently used variant that the pending submission does not use is evicted, and its saved range is replaced when the new graph is encoded. Eviction releases argument tables, so it never happens while a command buffer is encoded or pending: with the draft submission pending the batched verification waits for it, as for an unencoded variant, and otherwise the request fails. `qd_decoder_evictions` counts evictions and `native_evictions` reports them. `qd_decoder_variant_limit` (`variant_limit` in the engine options, `QUENCH_TEST_VARIANT_LIMIT` for the Python tests) lowers the limit so tests can force eviction.

Each encoded op used to own an 8-word parameter buffer, each a separate residency-set allocation. Metal aborts near 870,000 allocations in one residency set, which two decoders of 256 prefill variants reached. Parameters now live in 32-byte slots of 256 KB shared buffers, added to the residency set once. A slot is freed with its op and reused only when no command buffer is encoded or pending; a slot from a closed device is never reused.

On December 8, 2026, with prompts repeated to 1,015 and 2,030 IDs, every C graph matched the Python runner op for op and its execution bit for bit: decode through position 2,051, single-row and batched MTP, batched verification, prefill chunks of 1 to 8 rows starting at 1,016, 1,020 and 2,042 (ending at exactly 2,051), the prefill loop over six chunk schedules for prompts of 1,100, 2,040 and 2,051 IDs, model-owned state, and `quench-generate` against `reference_generate.py` on the 2,030-ID prompt. The 2,040- and 2,051-ID prefill loops evicted 97 to 109 variants per decoder. With the limit lowered to 12, the decode, MTP (single-row and batched, with overlapped verifications), prefill-loop, state and engine-reset tests gave identical results with up to 362 evictions per decoder, and live parameter slots stayed at about 38,000 of 49,152 made. The short-prompt suites, `make forward-test` and the entry test passed unchanged.

A 2,030-ID request (`--omlx-prefill-schedule --chunk 8`, 21 tokens) saved 107 variants at depth 2 with batched verification and the 32,768-ID draft vocabulary, and 80 without MTP, with no evictions. Prefill took 11.6 s, about 175 IDs per second, as in Python (12.4 s C, 13.5 s Python in the entry test at depth 3); decode ran at 165 and 96 tok/s, with peak footprints of 0.94 and 0.65 GiB. Prewarm saved 28 and 4 variants in 0.34 and 0.31 s.

Below 1,024 keys the graphs are unchanged. Eight alternating fresh-process pairs of `quench-generate` from `main` and from this change (coding prompt, depth 2, batched verification, 32,768-ID draft vocabulary, `--omlx-prefill-schedule --chunk 8`, 64 tokens; thermal state fair throughout, with other compile jobs on the CPU) measured median decode rates of 177.9 against 177.5 tok/s (6 of 8 pairs), first IDs of 0.167 against 0.180 s and peak footprints of 0.651 against 0.671 GiB. Five earlier pairs per prompt under heavier load measured 168.1 against 172.1 tok/s for coding and 161.0 against 159.5 for reasoning. All runs emitted the expected IDs.

## Checkpoint binding

`src/checkpoint.c` parses `model.safetensors.index.json` and each shard header with jansson. It checks that every indexed tensor is present and that payloads neither overlap nor leave gaps. It keeps the checkpoint directory open, so shard files are opened relative to the directory that was validated. The `quench` inspector now uses the same parser; its `manifest` and `inspect` output are byte-identical to before.

`qd_weights_bind` (`src/checkpoint_bind.c`) binds every nonempty tensor of the backbone or the MTP head, following `ForwardDevice.bind_extents`. Adjacent payloads in one shard form spans of at most 1 GiB from the span's first page. A tensor whose file offset is a multiple of 16, or that belongs to a complete packed affine family (weight, scales and biases), becomes a slice of the span's read-only file mapping. Any other tensor is read into a sealed, aligned buffer. It also derives the views the decode graph reads: rows 512:640 of each indexer query-key projection (`<name>[512:640]`, a view of the mapping), and, through `qd_weights_align`, aligned copies of the byte-aligned shared down projections that 8-row prefill chunks read (`<name>@aligned`). `qd_model_bind_weights` binds all of them to the decode graph by name. Python's `bind_backbone` and `bind_mtp` record the result in the bookkeeping the Python runner still uses, so its own uploads of the same slices reuse the C views. `QUENCH_PYTHON_BIND=1` restores the old path, which runs `quench backbone-manifest`, binds in Python and uploads the slices and copies from Python.

The signature table now records which slots of each kernel read through byte-aligned loads, the same slots as `ForwardDevice._byte_reader_slots` (`tests/native_graph_test.py` compares them). When the decode loop first encodes a graph variant, `qd_check_ops` refuses it if an op passes a byte-aligned weight through any other slot; replays bind the same buffers, so the check adds nothing to a step (a decode build stayed at about 10 µs, against 92 µs when every build was checked). Binding a byte-aligned view in place of a layer norm made prewarming fail with `delta_norm_gate needs an aligned weight in slot 2`. The one-shot `qd_submit` used by the tests does not check.

On the installed checkpoint both paths bound the same 2,467 tensors: 20,966,151,168 mapped bytes and 45,378,074 copied bytes, with 2,178 byte-aligned affine handles. A digest over each tensor's name, size, contents, address remainder and handle classes, plus the extents and origins tables, was identical. Binding took 0.048 s in C and 0.087 s in Python, including the inspector process. With `--omlx-prefill-schedule --chunk 8`, depth 2, batched verification and the 32,768-ID draft vocabulary, the coding and reasoning prompts emitted their expected 64 IDs. Three alternating fresh-process pairs on the reasoning prompt measured 187.2–188.4 tok/s with the C binding and 187.8–188.1 with `QUENCH_PYTHON_BIND=1`; the first ID came after 0.242–0.251 s on both. `tests/forward_binding_test.py` binds synthetic checkpoints with an odd payload start through the C path: it runs an affine projection over a byte-aligned family, and checks the index slices, aligned copies and MTP binding.

With the MTP head, batched verification and prefill, the decode graph received the same 2,696 weight bindings on both paths (including 33 index slices and 120 aligned copies), with identical sizes, contents and address remainders; mapped and copied byte totals also matched (21,475,093,632 and 89,751,578). With `--omlx-prefill-schedule --chunk 8`, depth 2, batched verification and the 32,768-ID draft vocabulary, three alternating fresh-process pairs per prompt all emitted the expected 64 IDs. Median decode was 189.2 tok/s (coding) and 190.3 (reasoning) with the C binding, against 190.1 and 190.9 with `QUENCH_PYTHON_BIND=1`; the two slowest C runs (182.2 and 180.6) were the first runs of the series, and the later C runs measured 189.2–190.8. First-ID times matched (0.18 s coding, 0.25 s reasoning).

## Model-owned state

After `qd_model_own_state(m, batch)`, `qd_prepare` creates every state and I/O role left unbound, zero-filled, at the size the graph reads. These are the attention caches and index banks, the recurrent state of both banks, the PLE window, the 8-row packed n-gram buffer, the residuals and vocabulary outputs, and the draft head's inputs and cache. With `batch` they also include the verification snapshots and row outputs. Python's buffers start the same way: fresh shared Metal buffers, and an uploaded zero PLE window.

`tests/native_state_test.py` drives such a model through the C API alone (checkpoint-bound weights, `qd_decoder_ple`, `_mtp`, `_start`, `_prefill`, then `_run` or `_speculate`), next to a model bound to the Python runner's state. Fresh, the owned model created all 284 roles the Python model binds, all zero, and the 268 state buffers matched Python's sizes. For plain decoding and for MTP at depth 1 and 2 with batched verification and at depth 3 with single-row verification, prefilling the prompt in 8-row chunks and generating 24 tokens gave the same IDs, drafts, MTP stats, position, bank, PLE history and head offset, and all 268 state buffers matched bit for bit. At capacity 160, where attention has no index bank, the same four cases passed with 251 roles and 235 state buffers. The PLE table description still comes from the Python reader (`ple_tables`).

```sh
"$PY" tests/native_state_test.py "$MODEL" IDS_FILE [--tokens 24] [--capacity 8192]
```

## Entry point

[`build/quench-generate`](fixed-token-generation.md) opens one engine for a greedy request. The native capacity is prompt length plus requested output length minus one, up to the [model's maximum](memory-planning.md#longest-context). The server normally reserves 65,536 positions (or 131,072 for eligible NVFP4 Qwen4), suggests up to 262,144 on an M5 Max when memory allows, and accepts `--capacity` up to the model's 1,048,576-position limit.

For Qwen4, `src/qwen4_ple.c` reads PLE table layouts and keeps shard file descriptors open for row reads, `src/qwen4_park.c` owns host-RAM snapshots, save points and shared-page parking, and `src/engine.c` reads layer kinds from `config.json`, binds the backbone and any enabled MTP head, makes aligned shared-down copies, and owns the model state. The PLE description includes the hash constants and three file pieces per table partition. After prewarming, the engine chunks the prompt and runs plain or speculative decoding. [DFlash2](archive/dflash-performance.md) uses an external checkpoint and a rolling draft cache.

`qd_engine_generate` resets state between requests while retaining graph variants. `qd_engine_stream` supports callbacks, sampling and optional [prefix reuse and parking](server-lanes.md#qwen4-behaviour-and-limits). The scratch limit bounds graph scratch only. Monitor total memory pressure and swap separately.

### Parked Qwen4 pages

In [qwen4_park.c](../src/qwen4_park.c), `q4_park` finds the parked peer with the longest
matching ID prefix among 2,048-position pages saved on the host.
`q4_cache_transfer` compares bytes in parallel across all cache parts. The
leading pages can share storage only when every head, the pooled index and
any MTP head agree. Equal tokens can yield different bytes when chunk
boundaries change. At the first differing page Quench starts a private
suffix. An incomplete page is always private.

Parking reserves the full host allocation and charges it to the byte limit.
Quench immediately saves the incomplete page. Before a request can overwrite
complete pages, `q4_preserve_pages` copies them up to the prompt and output
limit. This includes requests with reuse disabled and fixed-ID generation.
If a short chat leaves most of a long conversation untouched, a consuming
restore reads only the saved prefix and private tail. The rest of the cache
is still in place on the device.

Page references are pinned before eviction. A full restore releases its slot
after copying. A save-point restore leaves the original owner parked, so its
bytes and slot still count during admission. The extra exchange slot is
temporary. Reference counts change on the engine thread. DeltaNet, PLE,
DFlash2 rolling state, save points, residuals and trailing index rows stay
private. Restoring a partial page copies only the requested rows, rounding
the pooled bank up to groups of four. The GPU still has one contiguous cache.

Save points above the retained prefix move into the parked conversation
after the private state is saved. A complete restore moves their rolling
buffers back. A branch that keeps using the save points on both sides makes
private copies. Both paths charge the same parking budget.

### Memory for long Qwen4 conversations

At 131,072 positions the attention caches take 3.19 GiB in BF16, which few
conversations fill. Keys, values and index keys start with memory for 16,384
positions and double when the conversation needs more, up to the capacity. A prompt
asks for all it needs during its first chunk, so later chunks don't wait. Every
graph that appends to the caches goes through `qd_db_append_rows`, which asks for the
memory first, and so does a restore. The buffers are Metal placement sparse buffers
that keep their address, so nothing is copied. The server log has a line for each step.

A request whose prompt fits in a quarter of the memory gives back the steps it
does not need. A parked conversation may still have complete pages only on the
device, and those keep their memory (`q4_park_needs`).

`quench check` and the server plan for the full capacity, so a conversation can
always grow to it. It needs macOS 26.4 and a GPU with placement sparse buffers.
Elsewhere, and with `QUENCH_GROWING_KV=off` in the environment, all of the memory is
allocated when the model opens. The replies [are the same](experiments.md#growing-memory-on-qwen4).
Muse Glimmer [uses the same policy](muse-glimmer.md#memory-for-long-conversations).
All three adapters, including [NemoChonk](nemochonk.md#memory), use
`src/growing_kv.c`. Compare the two settings in the exclusive GPU window with
`tests/growing_kv_gpu.py "$MODEL" --dflash "$DRAFT" --kv bf16`.

When switching conversations, Quench can move one prompt snapshot into
the parked slot. It chooses the longest matching prompt of at least 1,024
IDs that is about to be overwritten and has prefill logits. The state,
scores, IDs and index tail must fit the remaining parking budget. To fit
another continuation, Quench may reclaim these optional snapshots before
evicting a conversation. A request in the middle of a restore pins its slot.

A request [paused by `--preempt`](server.md#pausing-a-running-generation) takes
its prompt snapshot along when that fits `--preempt-max-gib`, and gets it back
on resume. An exact retry can then still restore the prompt.

A full prompt match restores the prefix and runs generation again, including
sampling and streaming callbacks. If the optional copy of prefill scores could
not be saved, a sampled retry recomputes from a shorter prefix or starts
fresh. That snapshot can still serve a greedy retry or a longer prompt.
For a greedy retry with the original output budget, the restored prompt can
replace its parked copy. A different budget or a sampled request keeps the
original suffix available for a subsequent continuation. With no snapshot,
normal continuation and save-point matching still apply.

See [host and GPU tests](server.md) and [measured workloads](archive/qwen4-sparse-trials.md).

### Entry-point checks

The PLE description matched Python's field by field: the same constants, 128 partitions in four shard files, and file pieces matched by file identity and offset. `tests/native_entry_test.py` runs the binary and `reference_generate.py` in fresh processes. Compare the masked generator with the default reference and the default generator with the fast reference ([matching plans](archive/qwen4-verification.md#checks)). Its seven configurations cover plain decoding, depth 1 to 3, both verifiers, chunks of 3, 4, 5 and 8 with and without the oMLX schedule, `--no-prewarm --no-overlap`, and the 1,015-ID prompt. On December 8, 2026 all gave identical IDs and MTP stats, and the first reproduced the coding prompt's expected IDs. On the 1,015-ID prompt at most 84 of the 256 graph variants were used (depth 3, batched, 8-row chunks), and the peak footprint was 0.99 GiB, against 0.69 GiB without MTP.

Four alternating fresh-process pairs per prompt (depth 2, batched verification, the 32,768-ID draft vocabulary, `--omlx-prefill-schedule --chunk 8`, 64 tokens; one discarded warm-up each; pressure level 1, no swap-outs, nominal thermal state) measured medians of:

| Prompt | Runner | Process wall | Setup | First ID | Decode | Peak footprint |
|---|---|---|---|---|---|---|
| Coding | C binary | 1.12 s | 0.495 s | 0.181 s | 188.3 tok/s | 0.671 GiB |
| Coding | Python | 1.28 s | 0.500 s | 0.178 s | 187.0 tok/s | 0.702 GiB |
| Reasoning | C binary | 1.22 s | 0.511 s | 0.252 s | 188.8 tok/s | 0.669 GiB |
| Reasoning | Python | 1.36 s | 0.527 s | 0.253 s | 189.1 tok/s | 0.699 GiB |

Process wall time runs from spawn to exit; Python's includes the interpreter, imports and decoding the text. Setup covers binding and prewarming, which was 0.37–0.41 s on both. The binary saves about 0.15 s per process and 30 MB of footprint, and leaves first-ID latency and decode speed unchanged, as expected for the same C loops. One C run, the first measured of the series, decoded at 169.0 tok/s; the other seven C runs measured 181.3–190.6. The first run of a newly built binary prewarmed in 1.7 s, against 0.39 s later, while its pipelines compiled.

### Empty-prefix resets

A Qwen4 request starting at position zero clears the same rolling state
used for a snapshot. This covers bank zero of the DeltaNet convolutions
and recurrences, the PLE window and any DFlash2 ring. Writes to the other
bank precede reads. Trunk and MTP attention append positions before
they enter the visible prefix. Invalidating the prefix lets the engine
skip a full-capacity clear. `--no-reuse` discards conversation history
logically. It does not erase every allocated byte. The lower-level
`qd_model_reset_state` still explicitly zeros all model-owned buffers.

On December 13 the 48 GiB M5 Max ran four alternating fresh-process pairs
against `9845af7` with identical shaders and the [original oQ4 checkpoint](archive/qwen4-verification.md#throughput).
Each process ran a 3,620-ID copy request followed by nine unrelated
requests with reuse off. Prompts had 38–3,098 IDs with 1–16 requested
outputs. Timings below exclude process startup and the first request.
The last column gives the median of the differences in wall time for
each matched prompt and round, including reset, prefill, generation and
the local stream test's I/O.

| Draft and KV | Capacity / chunk | Reset median, ms | Median wall saving, ms |
| --- | --- | ---: | ---: |
| DFlash2, NVFP4 | 131,072 / 2,048 | 7.683 → 0.208 | 7.316 |
| MTP depth 2, BF16 | 8,192 / 256 | 1.745 → 0.191 | 1.450 |

All 72 pairs matched IDs and draft counts. Reset improved in all pairs,
wall time in 29/36 and 25/36 respectively. Peak graph scratch stayed at
955,203,584 and 400,932,864 bytes respectively. DFlash2 ran at thermal
state 0. MTP went from 0 to 1 during the first process, then stayed at 1.
No host swapouts occurred. The generator's `first_id_s` excludes reset.

Run `make engine-abi-test` on CPU to check C and Python layout before
profiling. It is part of `make portable-test`. A missing `short_chunk` field previously made the profiler
reserve the last ID, even on an exact multiple of the chunk length.
In an [exclusive GPU window](../AGENTS.md), `make reuse-test` includes
the empty-prefix regression. To check DFlash2 separately, run
`python3.15 tests/qwen4_reset_test.py MODEL build/stream_cli build/stages.metallib DFLASH`.
The test interrupts a seeded request across the sparse attention and ring
boundaries, then checks fresh-engine IDs and draft counts on unrelated
greedy and sampled requests with and without reuse.

### Several requests per engine

`tests/native_engine_reset_test.py` opens one engine per configuration and serves the coding, reasoning and 32-ID test prompts, an over-capacity request (refused, leaving the engine usable), and the coding prompt again. It then runs `build/quench-generate` in a fresh process for each request. On December 8, 2026, all 12 requests over three configurations (depth 2 with batched verification and the 32,768-ID draft vocabulary, plain decoding, depth 3 single-row) gave the same IDs and MTP stats as their fresh processes. Resets took 0.6–16.4 ms; the largest was for the first reset with batched verification, which also zeroes the 258 MB of verification snapshots. With the engine warm, the repeated coding request reached its first ID in 0.153 s at depth 2 and 0.201 s without MTP, against 0.179 s and 0.233 s for the engine's first request. Prompts with new chunk shapes still encode their graph variants on first use.

## Checks

The GPU commands below require an [approved isolated window](../AGENTS.md).

`tests/native_graph_test.py` compares the C kernel signature table with the Metal sources and the C barrier planner with the Python planner (part of `make forward-test`). Pass a graph captured with `tools/capture_decode_graph.py` to replay its decode submissions too.

`tests/native_decode_test.py` needs the checkpoint:

```sh
"$PY" tests/native_decode_test.py "$MODEL" IDS_FILE --tokens 32 [--capacity 2048]
```

After a Python prefill, it compares every Python decode token with the C graph for the same position and bank:

- Kernel, parameters, threadgroups and width must be identical.
- Bound buffers must be identical, and scratch buffers must correspond one to one across all tokens.
- The barrier plans must be identical.

It then restores the post-prefill state and decodes the same tokens three times. The first pass submits the C graph token by token. The second uses the native loop one step at a time. The third uses `qd_decoder_run` in one call. Each pass requires identical IDs and persistent state, and identical full-vocabulary logits: for every token in the first two passes, for the final token in the third.

On December 8, 2026 the test passed in these configurations, all using the coding and reasoning prompts from the MTP measurements:

| Prompt | Tokens | Capacity | Graph | State buffers compared |
| --- | --- | --- | --- | --- |
| Coding | 32 | 8,192 | Block index; 8 index-update tokens | 193 |
| Reasoning | 16 | 8,192 | Block index; 4 index-update tokens | 193 |
| Coding | 16 | 2,048 | No block index | 163 |
| Reasoning | 8 | 600 | No block index | 163 |
| Coding, repeated to 1,015 IDs | 8 | 8,192 | Block index; positions 1,015–1,022 | 193 |

Each run covered both recurrent banks. The same check with the coding prompt ending in EOS (ID 248044) put EOS in the first decode step's PLE history and passed. The builder refused position 1,023, a position equal to a 600-token capacity, and bank 2. Moving the scratch allocation for one hyper-connection buffer makes the structural check fail at the first aliased op.

`tests/native_mtp_test.py` needs the checkpoint:

```sh
"$PY" tests/native_mtp_test.py "$MODEL" IDS_FILE --tokens 48 [--depths 1 2 3] [--limits 0 32768]
```

After a Python prefill that primes the head, it generates each configuration with `speculative_greedy` and again with the C loop from the same restored state. The IDs, every draft guess, the stats, all trunk and head state buffers and the head offset must be identical. On December 8, 2026 it passed for depths 1 to 3 with the full vocabulary and a 32,768-ID draft limit, 48 tokens from the 32-ID coding prompt at capacity 8,192. The head crossed index blocks from offset 31 to 78; 200 state buffers were compared. At capacity 160, without a block index (as `reference_generate.py` sizes short requests), the same matrix compared 167 buffers and passed. The runs covered blocks with no, some and all guesses accepted, and a final block without guesses. The test compares execution, not each head submission's ops; the verify graph differs from the decode graph that `native_decode_test.py` checks op by op only in its argmax output.

`tests/native_verify_test.py` checks the batched graphs directly:

```sh
"$PY" tests/native_verify_test.py "$MODEL" IDS_FILE [--capacity 160]
```

From two starting states (both recurrent banks), it verifies 2 to 8 rows and keeps every prefix length from 1 to all rows. The C verify and restore graphs must match the Python submissions op for op, including scratch aliasing and the barrier plan. Executing them from the same state must reproduce every row's ID and residual, the accepted residual, the trunk state and the per-row snapshots. On December 8, 2026 all 18 cases passed at capacity 8,192 (4-row blocks crossing an index update) and at capacity 160. `tests/native_mtp_test.py --batch` then compares the whole loop with `speculative_greedy(batch_verify=True)`. The same depth and vocabulary matrix passed at capacity 8,192 (262 buffers) and 160 (229 buffers), covering blocks of 2, 3 and 4 rows with rejected and fully accepted guesses. `native_mtp_test.py` and `native_decode_test.py` now prewarm before running the C loop, so they check graphs encoded at other positions and then patched. `tests/native_prefill_loop_test.py` prefills a prompt (repeated to 160 IDs by default) in Python as `reference_generate.py` does and with `qd_decoder_prefill` from the same initial state, for chunk sizes 3, 4, 5, 7 and 8, with and without the reserved last row, each with and without the draft head. The next ID, last residual row, position, bank, PLE history, head offset and all 200 trunk and head state buffers must match. On December 8, 2026 all 12 runs passed for 160 IDs at capacity 8,192, 150 IDs at capacity 160 and 32 IDs.

`tests/native_prefill_test.py` repeats the prompt to at least 160 IDs, prefills in Python to positions 24 and 133 (or those given with `--starts`), and one token later, so both banks and both short-attention plans are covered. At each start it appends chunks of 1 to 8 rows, with and without the greedy ID. The C graph must match the Python submission op for op, including scratch aliasing and the barrier plan. Executing it must reproduce the greedy ID, the new residual rows and every persistent state buffer. On December 8, 2026, all 64 cases passed at capacities 8,192 and 160, with index updates included.

After each block's work was merged into two submissions, both matrices, single-row and batched, passed again at capacities 8,192 and 160, as did `native_verify_test.py`. With verification encoded during the drafts, the batched matrix passed at both capacities with prewarm (every verification overlapped), with `--no-prewarm` (unencoded variants fall back to encoding after the drafts) and with `--no-overlap`, and the single-row matrix and `native_verify_test.py` passed again at both capacities. The 1,015-ID request at depth 3 also matched `--python-decode` with each verifier.

The execution check reads back the IDs, logits and final persistent state, not each layer's residual. Those intermediate values follow from identical ops on identical buffers. The test disables the Python runner's per-op cache. Captured with the cache enabled, the 64 decode submissions of a 64-token coding run had the same kernels, buffers and barrier plans.

## Follow-up on the original port

The [current verifier](archive/qwen4-verification.md) respects single-row reduction order and attention boundaries. [Profiling both draft heads](archive/engine-audit.md#measuring-speculative-decoding) uses synchronous submission. [Fresh model state](archive/engine-audit.md#starting-a-model) relies on zero-initialized allocations, while reset and rollback handle existing buffers explicitly.

The observations below came from the original MTP port. Reproduce timings on the selected build before treating them as current bottlenecks.

- `qd_submit` encodes ops from index 0 and assumes the device has no pending ops.
- In the Python reference, after a batched block that rolled back, `last_residual` would be `accepted_residual`; `NativeDecoder.finish` points it at the bank's residual rows. Nothing reads it after generation.
- Each MTP block still makes two submissions: drafts, then verification. With batched verification the verify graph is encoded during the drafts, but its PLE rows depend on the guesses, so the verification still waits for a host round trip after them.
- Decoding after 512- and 2,048-row chunks measured slower on the two longer prompts ([In the engine](#in-the-engine)); not yet explained.
