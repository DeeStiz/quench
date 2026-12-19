# Muse Glimmer 1.5

Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-INT4`) is a 30B dense multimodal model from Meta Superintelligence Labs: 52 decoder layers (`hidden_size=6656`, `intermediate_size=19968`, `32` Q / `2` KV heads, `head_dim=128`, gated attention output, SwiGLU MLP, sandwich centered RMSNorms with `post_norm_eps=1e-8`, weightless QK-norm scaled by `3.87`, `[Local, Local, Local, Global]` repeating with `sliding_window=2048` and RoPE `theta=500000` on local layers / NoPE on global layers, untied `lm_head` with `output_multiplier=1/sqrt(26)` and `final_logit_softcapping=20.0`), plus a 50-layer ViT-G/14 perception encoder (`model.vision_*`, kept unmapped in text-only v1).

Quench registers it as `QD_ARCH_MUSE_GLIMMER` (`muse_glimmer`) and loads Meta's official Apache-2.0 QAT INT4 checkpoint directly with zero conversion.

## Tuning an OpenCode session

Start with the server log for the slow request. Keep `xhigh` and compare
`prompt`, `reused`, time to first token, generated tokens per second and
queue time separately. A large first prompt benefits from [shorter inputs](#optional-opencode-context-hook).
A large prompt with zero reuse just after a summary benefits from
[conversation snapshots](#conversation-reuse). A slow stream after the first
token calls for a decode comparison on the same prompt and sampling settings.

The [measured setup](#december-19-xhigh-workload) uses the native INT4
checkpoint, BF16 KV, 2,048-token prefill chunks and a 131,072-position server
capacity, with OpenCode allowing 114,688 input and 16,384 output tokens. Check
capacity on your hardware before increasing it. Set `--early-prefix-mark`
and `--park-gib Muse-Glimmer-1.5-30B-INT4=2` to keep up to 2 GiB of Glimmer
snapshots in host memory. Leave prefix reuse enabled.

## Checkpoint format (`fractional_q4`)

- Backbone weights (`model.language_model.*` and `lm_head.*`, 13.38 GiB across shards 1–3) use `fractional_q4`:
  - `weight_packed`: `U8 [N, K/2]` (low nibble = even column, identical byte order to little-endian `uint32`)
  - `weight_scale`: `F16 [N, K/256]`
  - `weight_offset`: `F16 [N, K/256]` (fractional zero point)
  - Dequantization: `(float(q) + float(offset)) * float(scale)`
- Shard 3 places 119 packed tensors at `offset % 16 == 8` (all 8-byte aligned). `src/checkpoint_bind.c` and `src/model_plan.c` classify `.weight_scale` groups as quantized so untyped binding maps all 13.38 GiB zero-copy (**0.00 GiB copies**). The Metal kernels use 4-byte `uint` / 2-byte `half` loads (`mg15_check_tensors` enforces 8-byte alignment on every `weight_packed` tensor).
- Vision tensors (`model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`, 1.54 GiB in shard 4) classify as `QD_VISION` and stay unmapped.
- BF16 KV cache: 13 global linear layers (`0.81 GiB` at 65,536 positions) + 39 sliding rings capped at `window + chunk - 1 = 4095` slots (`0.15 GiB`).

## Files

| File | Role |
| --- | --- |
| `src/muse_glimmer_config.{h,c}` | Parses and validates `config.json` (`fractional_q4`, `bits=4`, `group_size=256`, `head_dim=128`, layer pattern and NoPE invariant) and checks every backbone tensor's name, dtype, shape and 8-byte alignment. |
| `src/muse_glimmer_graph.{h,c}` | Metal-free forward graph builder on `qd_scratch_pool`, shared with the planner; registers `mg15_*` kernel signatures (`byte_reads` marks mapped weight slots including `mg15_norm_rope` slot 1). |
| `src/muse_glimmer.metal` | `mg15_q4_embed`, `mg15_q4_matvec_m1`, `mg15_q4_matvec`, double-buffered `64×64` MPP `mg15_q4_staged`, fused `mg15_q4_swiglu`, `mg15_norm_rope`, `mg15_kv_append`, GQA-grouped `mg15_local_gqa_parts`/`mg15_global_gqa_parts`/`mg15_attn_merge`, barrier-free `16×32` MPP `mg15_prefill_local`/`mg15_prefill_global`, `mg15_attn_gate`, `mg15_swiglu`, `mg15_residual_add`, `mg15_copy_row`, `mg15_softcap`, `mg15_argmax`. |
| `src/muse_glimmer.c` | Token engine adapter (`qd_muse_glimmer_adapter_ops`): greedy generation, `qs_sampler` sampling, exact retry and ring-safe live prefix reuse, optional residual taps. |
| `src/muse_glimmer_park.{h,c}` | Bounded host snapshots of histories, prompt scores, global KV, local rings and their write positions. |
| `src/chat_muse_glimmer.c` | `chat_template.jinja` renderer (system prompt, `Reasoning strength` rewrite, escaping, tool schemas with `additionalProperties: false`, namespaces/deferred tools, ATEM tool history, `<tool_output>`) and streaming parser (`to=self` reasoning, `to=commentary`/`to=user` content, `to=<tool>` ATEM XML calls). Rejects `enable_thinking=false` and image/video parts in text-only v1; omits `Current date:` (deterministic prefix reuse) and `response_format: json_schema` in v1. |
| `src/plan_muse_glimmer.c` | Memory planner running `mg15_graph_prime` on a counting pool. |
| `tools/muse_glimmer_reference.py` | Independent MLX reference oracle reading the INT4 shards directly (`--device cpu|gpu`). |

Tokenizer quirk `QD_TOK_IGNORE_MERGES` enables `ignore_merges: true` on the existing `o200k_base` ByteLevel BPE splitter (contractions and `\p{N}{1,3}` preserved, no Nemotron `[INST]` bracket scanning), and `src/tokenizer_hf.c` builds `added_table` for O(1) lookup of the 2,048 `<|...|>` added tokens.

## Verification (48 GiB M5 Max, December 18, 2026)

### CPU and portable checks

- `make portable-test` (Linux): passed, including `build/muse_glimmer_config_test` (config/quant/alignment validation, graph scratch pool invariance across `m = 1, 2, 7, 15, 16, 33, 64` at `pos0 = 0` and `2500`, barrier planning).
- `make model-family-test provider-policy-test`: passed.
- `tests/muse_glimmer_tokenizer_test.py`: 16 strings × `{special=false, true}` plus decode round-trip matched HF `tokenizers` 0.23.2 exactly.
- `tests/muse_glimmer_chat_test.py`: passed (efforts `low`/`medium`/`high`/`xhigh`, escaping, tool defs and `additionalProperties`, ATEM history, `<tool_output>`, `enable_thinking=false` and image refusals, streaming parser for reasoning/commentary/tool/user and typed JSON decoding; verified structurally because `jinja2` is not installed in the test environment).
- `build/quench inspect` / `build/quench check`: 4 shards, 2,772 tensors (backbone 14,364,686,336 B, vision 1,655,198,720 B); at capacity 65,536, chunk 2,048, BF16 KV: **14.61 GiB** total (**13.38 GiB** weights, **0.00 GiB** copies, **0.15 GiB** state, **0.81 GiB** KV, **0.27 GiB** scratch), **22.8 GiB** free; longest context with headroom **131,072** positions.

### GPU parity and speed

All GPU checks ran in an exclusive window on `meta-models/Muse-Glimmer-1.5-30B-INT4` (`--kv-cache bf16`, plain decoding, W4A16 BF16 activations):

| Check | Result | Speed & memory |
| --- | --- | --- |
| Short prompt (`m=9`, matvec + GQA decode, 16 greedy IDs) vs `tools/muse_glimmer_reference.py --device gpu` | **16/16 exact ID match** (`' to=self<\|message\|>We need to respond. The user says "Hi!" Probably simple'`) | **29.06 tok/s wall** (`31.02 tok/s` GPU), `first_id_s=0.224 s`, warm load `0.229 s` (`bind_s=0.015 s`), Metal allocated `14.37 GB`, scratch `1.42 MB` |
| Medium prompt (`m=28`, 32 greedy IDs): `--chunk 2048` (staged MPP) vs `--chunk 8` (matvec) | **32/32 exact ID match** (reasoned and answered `Paris<\|eot\|>`) | `first_id_s=0.069 s` (`chunk=2048`) vs `0.773 s` (`chunk=8`), **27.87 tok/s wall** decode |
| Sliding-window wrap (`m=2176 > 2048`, 16 greedy IDs): `--chunk 2048` vs `--chunk 512` | **16/16 exact ID match** | Prefill `3.06 s` (**711 tok/s**), decode **26.54–26.59 tok/s**, Metal allocated `14.77 GB` (`chunk=2048`) |
| `stream_cli` live prefix reuse (turn-1 retry + turn-2 continuation) | Exact match to cold runs (`reused=14/15` retry, `reused=16` turn 2) | Retry `first_id_s=0.034 s` vs `0.357 s` cold; scratch constant at **288,608,000 B** (`0.27 GiB`, matches plan) |

### Live `quench-server` HTTP smoke test

Ran in an exclusive GPU window (`build/quench-server "$MODEL" --port 18099 --kv-cache bf16`, booted in **4.1 s**: `bind 0.013 s`, `prewarm 3.411 s`):

- `GET /health` and `GET /v1/models`: `status: "ok"`, `architecture: "muse_glimmer"`, capabilities `["chat", "sampling", "prefix_reuse", "tools"]`, `kv_cache: "bf16"`, `draft_mode: "plain"`, planned `15,689,957,376 B` (`14.61 GiB` of `37.44 GiB` working set), `max_capacity_fits: 131072`.
- Non-streaming greedy chat (`reasoning_effort: "low"`): separated `reasoning_content` (`23` tokens) and `content: "Paris"`, `finish_reason: "stop"`, `prompt 153`, first token `0.18 s`, `34` tokens at **28.5 tok/s** (`32.11 ms/token` GPU).
- Streaming chat (SSE): separated reasoning and `content: "323"`, `finish_reason: "stop"`, `prompt 154` (**`reused 138, live`**), first token `0.05 s`, `42` tokens at **28.6 tok/s** (`32.42 ms/token` GPU).
- Seeded sampling (`temperature=1.0`, `top_p=0.95`, `top_k=64`, `seed=12345`): `"Hello, how are you today?"`, `prompt 147` (`reused 138, live`), `68` tokens at **27.9 tok/s**.
- ATEM tool round-trip: turn 1 streamed reasoning, commentary (`"I'll check the current weather for Tokyo."`), and `get_weather({"city": "Tokyo"})` with `finish_reason: "tool_calls"` (`prompt 662`, `reused 30, live`, first token `0.63 s`, `75` tokens at **27.8 tok/s**); turn 2 consumed `<tool_output>` and replied `"The current temperature in Tokyo is **18°C** and it's sunny."` (`finish_reason: "stop"`, `prompt 771`, **`reused 736, live`**, first token `0.07 s`, `27` tokens at **28.1 tok/s**).
- `enable_thinking: false`: rejected cleanly with HTTP `400` (`invalid_request_error`).

## Remaining work / follow-ups

- **DFlash-2 speculative decoding:** `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (1.75 GB, 5 layers, `block_size=16`, `fractional_q4` gs=256) uses the same bilinear candidate selector family as Qwen4 DFlash-2 and could push decode well past plain memory-bandwidth speed (~40 tok/s ceiling on M5 Max).
- **Hybrid Q4 global KV cache:** implementing the trained `fractional_q4` `group_size=32` KV cache for the 13 global layers (leaving the 39 sliding layers BF16) would match `qat_quantization_spec.json` and enable 262K–1M contexts in minimal memory.
- **Vision & video encoder:** shard 4 (`model.vision_tower.*`, `int4_affine` gs=32 + `int8_symmetric` gs=32) plus `model.vision_adapter.*` / `model.vision_projection.*` for image/video inputs.
- **Dynamic INT8 activation quantization:** evaluate W4A16 vs per-token symmetric INT8 activations per `qat_quantization_spec.json` on a larger perplexity/task suite.
- **Prefill tuning** continues with [matched OpenCode measurements](#glimmer-prefill).

## Conversation reuse

Glimmer can resume a parked chat after a different request uses the GPU.
Quench compares token IDs with both the active conversation and the snapshots.
A rewind is safe only if the oldest required key and value remain in every
sliding ring. The engine remembers the highest position written, even on a
branch that was subsequently shortened. A retry can use saved prompt logits
and draw again with the requested sampling settings. It never returns a
cached answer.

The server's `--park` and `--park-gib` bounds apply together. The engine skips
histories shorter than 256 IDs and evicts the oldest snapshot first. A restore
counts against the byte budget while in progress. A tight budget can therefore
allow a restore without saving the outgoing conversation. Either limit set
to zero disables host snapshots. Live prefix reuse still works.

With `--early-prefix-mark` and parking enabled, a prompt longer than 4,096
IDs that reuses fewer than 4,096 can save the last complete chunk strictly
before the end and no later than 12,288. A short title request can therefore
precede the chat. This retains shared instructions when the tail of a long
prompt changes. It does not split a batch or displace an existing chat.
Explicit test splits disable the checkpoint.

Run `make muse-glimmer-park-test` for synthetic ring, branch and budget tests.
After building the two CLIs and metallib below, use the exclusive GPU window
for `tests/muse_glimmer_park_gpu.py "$MODEL"` with the project interpreter.
Add `--early-mark` to the replay driver to exercise the checkpoint.

## OpenCode replay

Use `make build/chat_cli build/stream_cli build/stages.metallib`. Keep private request bodies,
tool results and token IDs outside version control. Each JSON Lines record contains
`request` (the original OpenCode chat body), `generated` (the server’s recorded output
length, including reasoning) and `seed` (fixed for paired runs). Exclude title generation.
Include checkpoint requests in arrival order. The driver checks for xhigh, renders the
actual text and tools, and samples at temperature 1, top-p 0.95 and top-k 64.

```sh
MODEL="$HOME/models/Muse-Glimmer-1.5-30B-INT4"
python3.15 tools/glimmer_replay.py "$MODEL" "$TRACE" --render-only
# After pausing consumers and draining requests
quench-build benchmark --consumers-paused -- python3.15 tools/glimmer_replay.py "$MODEL" "$TRACE"
```

Each request starts from the captured prompt. A different draw can shorten the reusable
prefix on the next request. The driver generates the recorded number of IDs even past
a stop token. It never executes model-generated calls. Use complete ID comparisons
for identical prompts and settings. Use a separate live OpenCode session to check tool
choice, answer quality and actual completion time. Check host pressure, swap deltas,
thermal state, process peak and first-ID and decode times. Exclude the model open from
warm service timings.

### Following recorded responses

When a sampled replay reaches a stop token before its recorded length,
subsequent draws can repeat it. That can overstate a draft model's benefit.
For a second measurement, add an `output_ids` array to **every** request in the
private fixture and pass `--follow-output`. Include the message headers, tool
syntax and final stop ID. Each array must contain exactly `generated` IDs.
Check that appending these IDs to the rendered prompt reproduces the next
request's prefix wherever the client retained the full message.

The benchmark still samples at every position. The test client's mutable stream
callback replaces the result with the recorded ID before the next model step.
This technique, called teacher forcing, preserves the recorded response and
next-turn reuse. It does not measure whether a fresh run would produce that
answer. Only the test client accepts `follow_ids`.

The `steps` array records the target ID before replacement, cumulative proposed
and accepted counts before feedback, and seconds from stream start to the
callback. Compare **all target draws** across engines with identical seeds,
prompt hashes, output hashes and reused lengths. Identical `out` arrays alone
are tautological here. A change in acceptance between consecutive callbacks
counts the match at the earlier position. New proposals start at the next one.
Run `tests/muse_glimmer_replay_gpu.py "$MODEL"` with the project interpreter
in a coordinated GPU window to check replacements, reuse and input validation.

### Optional OpenCode context hook

For OpenCode 2.6.3, install [the Glimmer hook](../tools/opencode-glimmer/server.js)
as a local plugin directory and put its path before any older read-trimming plugin
in `plugins`. It applies only to the Quench provider and the exact Glimmer model ID.
It keeps one copy of identical marked build instructions. For unbounded reads of
large READMEs and Markdown under docs, it sends a labeled preview and a heading index.
The full result stays in OpenCode. Ask for an explicit offset or limit to read the
rest. Bounded reads, agent instruction files, source code and user messages are
unchanged. Remove the plugin entry to disable this behavior.

The separate server option `--compact-opencode-tools` shortens three fingerprinted
OpenCode descriptions. Set `quench_compact_tools` to false to opt out. Both changes
can affect the model’s choices. Neither sets a reasoning cap.

### December 19 xhigh workload

The original 2.6.3 session took 577 seconds on a 48 GiB M5 Max. Its 12 main turns
included 23 read and search calls, with another two requests for compaction. A
standalone local OpenCode fixture replayed the stored response parts and tool calls,
with the recorded tool results and date restored before tokenization. The baseline
matched all 14 prompt lengths from the server log. Original wire hashes and sampling
seeds were unavailable. Title generation and activity after the session went idle
are excluded.

| Fixed-length replay | Requests | First two prompt lengths | Sum to first ID | Decode | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| 608b5f7, 65,536 capacity | 14 | 17,447 / 42,912 | 294.87 s | 278.52 s | 573.53 s |
| Hook, compact tools, 131,072 capacity | 12 | 15,278 / 19,968 | 59.83 s | 207.09 s | 266.97 s |

The second fixture kept the same 5,089 main output positions and 16,384-token
output allowance. At 114,688 input positions it needed neither the foreground
summary nor the background checkpoint update (1,273 output positions combined).
The hook alone at 65,536 still triggered a checkpoint. Compact descriptions alone
saved 437 input tokens on the first prompt. This comparison bundles context
changes and measures one sustained run per configuration. It does not establish
a kernel gain or a quality score.

Both fresh processes used checkpoint revision
`a40eef960bfbb0afd41ced4ba1fc168f46d968bf`, plain BF16 KV, 2,048-row chunks,
one sequential request at a time and seeds 20261218 plus the original one-based
request index. Temperatures went from nominal to fair on both runs, with normal
memory pressure and no observed swapouts. Candidate peak physical footprint was
2,384,970,592 bytes (mapped weights are separate). Baseline physical footprint
and wired GPU bytes were unavailable. Aggregate time sums the engine requests
and excludes model load, fixture setup and tool execution.

### Restoring interrupted OpenCode conversations

The same 14 original xhigh requests, fixed seeds and output lengths took
420.22 seconds with eight snapshot slots, a 2 GiB host budget and the early
prefix mark. Sum to first ID was 148.33 seconds. Decode took 271.85 seconds.
This is a comparison against the **unmodified prompts**, separate from the
12-request context change above. The two savings overlap.

| Request (one-based) | Prefix restored | Earlier first ID | With parking |
| --- | ---: | ---: | ---: |
| 3, initial summary | 12,288 | 34.27 s | 9.54 s |
| 4, main request | 12,288 | 36.47 s | 13.45 s |
| 11, summary update | 17,483 | 61.23 s | 29.06 s |
| 12, back to the main chat | 34,054 | 65.55 s | 2.66 s |

The engine reported 0.36 seconds of parking work, a peak retained payload of
1,683,363,744 bytes and peak physical footprint of 3,614,018,608 bytes. Thermal
state was fair throughout, pressure normal and swapouts unchanged. Metal buffer
wiring was not measured. These times exclude tool execution and model load.

For validation, replay the summary requests (3 and 11) as one uninterrupted
session and the other twelve as another. Keep the original seeds, order within
each session and exact recorded prompt bodies. Both uninterrupted streams matched
every generated ID with the interleaved parked run (6,362 total). The cold
comparison matched the first ten requests, then differed on the final four.
A cold prefill and a continuation can group BF16 operations differently.
The separate 12-request fixture with the context hook matched all 5,089 IDs
with and without parking. It never switched conversations.

On the uninterrupted 12-turn fixture, a separate four-process run alternated
the two builds in A, B, B, A order. Every one of the 5,089 sampled IDs matched.
Without snapshots it took 298.09 and 312.98 seconds. With snapshots it took
314.12 and 313.92 seconds. The mean with snapshots was 2.8% slower, with
36–37 ms spent in the parking code. All four processes reported fair thermal
state, normal memory pressure and zero additional swapouts. Use parking to
avoid lost context when switching conversations. This run showed no speed
gain for uninterrupted turns.

### Glimmer prefill

In a timestamped baseline, the final 2,048-row chunk at 4,096 positions spent
92% of its time in dispatch intervals starting with staged INT4 projections.
At 32,768 positions this was 79.5%. Global attention accounted for 15.0%,
local attention 2.9%, normalization 1.4%, SwiGLU 0.6%, residual addition 0.4%
and attention gating 0.1%. Precise GPU timestamps can serialize work. These
percentages guide kernel selection, separate from the wall times below.

For 16 or more input rows the gate and up projections share one 64-channel
tile. Each half computes 32 channels. Both values and the SiLU result still
round to BF16 before the final multiplication. This removes the full-sized
up activation and two dispatches per layer. The staged kernels keep a scale
and offset pair across the four 64-value steps of a quantization group. They
retain the original 64-row tile. Wider tiles did worse on this workload.

Prefill attention groups neighboring heads from the same KV head and skips
per-element masking on fully visible intermediate tiles. Edge tiles still
check causal, sliding and partial-row bounds. The graph also primes the
unfused projections and attention partial together for short batches.

Run `tests/muse_glimmer_prefill_gpu.py "$MODEL" --reference OLD_BUILD` with the
project interpreter and a coordinated GPU window. On this checkpoint at
16,384 capacity both 256 and 2,048 chunks matched every next ID and all
202,048 BF16 scores for 20 continuation shapes each. At 2,048 rows the
measured scratch allocation fell from 288,608,000 to 208,166,912 bytes.

The 12 main OpenCode turns were also replayed with `--follow-output`.
The reconstructed assistant messages include 2,388 reasoning IDs, 1,551
tool IDs, 815 answer IDs, 100 progress IDs and 235 protocol IDs. The stored
counts matched on every turn, and all 11 available next prompts retained
the full previous response. The 131,072-capacity, 2,048-chunk builds used
identical settings and seeds. Every target draw before replacement and all
349,831 reused positions matched.

| Recorded response path | Sum to first ID | Decode | Total | Scratch |
| --- | ---: | ---: | ---: | ---: |
| 7a728d8 | 64.67 s | 213.26 s | 277.97 s | 289,423,360 B |
| Fused prefill | 59.23 s | 220.31 s | 279.58 s | 208,166,912 B |

The first reasoning ID arrived at 22.00 and 17.17 seconds respectively.
The first tool arguments arrived at 29.99 and 24.90 seconds. The longer
decode offset the prefill gain, leaving total time within 1%.

A second comparison trimmed the fixed-length sampled fixture to 158 output
positions while preserving its 12 prompts and all 346,745 reused positions.
Four fresh processes ran in A, B, B, A order, A being 7a728d8. All output
IDs matched. The cumulative times to first ID were 70.96, 70.53, 74.95 and
83.84 seconds. The fused mean was 72.74 seconds against 77.40 seconds
(6.0% lower). The baseline spread was larger than the difference in means.
All six processes reported fair thermal state, normal pressure and no
additional swapouts. The repeatable benefit here was the 28% reduction in
scratch memory at 131,072 capacity.
