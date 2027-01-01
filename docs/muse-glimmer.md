# Muse Glimmer 1.5

Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-INT4`) is a 30B dense multimodal model from Meta Superintelligence Labs: 52 decoder layers (`hidden_size=6656`, `intermediate_size=19968`, `32` Q / `2` KV heads, `head_dim=128`, gated attention output, SwiGLU MLP, sandwich centered RMSNorms with `post_norm_eps=1e-8`, weightless QK-norm scaled by `3.87`, `[Local, Local, Local, Global]` repeating with `sliding_window=2048` and RoPE `theta=500000` on local layers / NoPE on global layers, untied `lm_head` with `output_multiplier=1/sqrt(26)` and `final_logit_softcapping=20.0`), plus a 50-layer ViT-G/14 perception encoder (`model.vision_*`, kept unmapped in text-only v1).

Quench registers it as `QD_ARCH_MUSE_GLIMMER` (`muse_glimmer`) and loads Meta's official Apache-2.0 QAT INT4 checkpoint directly with zero conversion. It also loads [MLX conversions](#mlx-affine-checkpoints).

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

On the M5 Max, start with [DFlash-2](#native-dflash-2) at its default row limit,
the [OpenCode hook](#optional-opencode-context-hook), `--compact-opencode-tools`
and `--defer-opencode-background`. Leave `reasoning_effort` at `xhigh`.
Turn off [background summaries](server.md#opencode-summaries) in OpenCode.
The cap limits the size of a single verification batch. It has no effect
on the reasoning budget. To check the active Glimmer entry in
`GET /v1/models`, look for `quench.active` set to true, `quench.draft_mode`
set to `dflash2`, `quench.dflash_max_rows` set to 16 and `quench.kv_cache`
set to `bf16`.

See [DFlash-2 on the same build](muse-glimmer-performance.md#dflash-2-on-the-same-build)
for an on/off comparison. On the recorded 12-request xhigh path on
144d47d, it reduced model request time from 232.95 to 166.98 seconds.

See [what made xhigh faster](muse-glimmer-engines.md) for the latest
replay, a fresh tool-driven coding task and the differences between
Quench, MLX and Meta's Mac path. The checkpoint label INT4 describes
the weights. Quench uses BF16 activations and KV unless
[8-bit prompts](int8-prefill.md) are turned on. The experimental sampler
is unavailable in the server.

Use [follow-up timings](muse-glimmer-performance.md) for changes on
the recorded OpenCode conversation. The tables below document earlier
builds and individual experiments. Their speeds depend on prompt length,
proposal acceptance and how long the GPU has been working.

## When reasoning fills a short reply

A `length` finish and empty answer can mean the model was still reasoning.
Check `usage.completion_tokens_details.reasoning_tokens`. For a short
extraction or calculation, try `"reasoning_effort": "low"`. To keep
`xhigh`, allow more output in `max_tokens`. Both approaches worked on
[nine short questions](experiments.md#glimmer-effort-and-short-answers)
with IQ3_S. Glimmer always reasons. Effort changes the strength in
the prompt and does not impose a token limit.

The [Lean workload](commands.md#reasoning-defaults) selects low effort for
Glimmer. In the [four-task Quench4 comparison](experiments.md#reasoning-defaults-for-lean)
it finished one proof and took longer than xhigh. Check latency as well
as truncation on your own requests.

## Native DFlash-2

Use Meta's `Muse-Glimmer-1.5-30B-INT4-assistant` with the matching 30B INT4
target. Leave the assistant out for plain decoding. The assistant needs its
own model directory, including the original config, index and packed shards.

```sh
MODEL="$HOME/models/Muse-Glimmer-1.5-30B-INT4"
DRAFT="$MODEL-assistant"
build/quench check "$MODEL" --capacity 131072 --chunk 2048 --dflash "$DRAFT" --json
```

In a coordinated GPU window, add `--dflash "$DRAFT"`
to the primary server or fixed-token command. For an alternate registered
as `glimmer`, use `--alt-dflash "glimmer=$DRAFT"`.
Keep BF16 KV and send `reasoning_effort: "xhigh"` as usual. Check
`quench.draft_mode` on the active model and the server log's accepted and
proposed counts. Changing models releases the current engine and snapshots.

The five-layer assistant reads the residual entering layers 1, 13, 25, 37
and 49. It projects them into its own sliding KV rings and uses the target's
embedding and vocabulary weights. A noncausal 16-row block predicts from
the pending token and 15 masks. The bilinear selector scores 16 candidates
per requested slot using a rank-256 projection.

The assistant still receives the full prompt and the 16-row block.
For a prompt of at least 4,096 IDs, when predicting two or more mask
rows together, it can limit its vocabulary projection to IDs 0–65,535,
the final 2,112 IDs including the protocol range and groups of four containing
any prompt ID. The sorted group map costs 202,048 bytes before page
rounding. The engine rebuilds it on every applicable request, including
a retry or a fork. It maps the top 16 candidates back to token IDs before
the bilinear selector uses them. If eight of the last 64 emitted IDs fall
outside the map, subsequent proposals use the full head for that request.
Single-mask predictions always use the full head. Only the assistant
uses this shortcut. The target always scores all 202,048 IDs.

The target verifies 2–16 rows including the pending token. The row limit
defaults to 16, or to 5 [on scalar kernels](optimization-policy.md#local-calibration),
where copied drafts then stop at four tokens. Up to five rows use vector
kernels that reproduce plain decoding exactly. From six rows the projections
use the wide kernels, on an M5 its matrix units, which cost about the same for 6 or 16 rows but round differently, so a
reply can part from a plain run. Scores stayed close over
[640 recorded positions](muse-glimmer-performance.md#sixteen-row-verification),
and their error against FP32 is no larger than plain decoding's. A few
test positions with the INT4 file still
[differ far more](experiments.md#december-22-2026-wide-draft-blocks-for-glimmers-int4-file).
Set `--dflash-max-rows 5` when a run must match plain decoding.
On M5 the native INT4 target reads each scale and offset once per
[256 weights](experiments.md#full-quantization-groups-for-glimmer)
when checking six or more rows on the matrix units. The
[scheduler](muse-glimmer-performance.md#sixteen-row-verification)
uses the estimated probability of reaching each row and the measured
cost of wider batches. It shortens uncertain proposals, respects the
remaining output and chunk limits and splits before an attention
partition changes. A single row falls back to plain decoding. On fallback
kernels the engine [times a few widths](experiments.md#draft-widths-for-muse-glimmer-on-matrix-kernels)
the first time it opens a model and saves them in `~/.quench/tuning`, so later
starts choose the same widths. New shaders, model files or macOS versions are
timed again, which can change a greedy reply. So can every start if that folder
can't be written. The server then says so. `--dflash-max-rows 5` avoids both.

**Copied drafts and wide bulk verification.** The server enables copied drafts
(`copy_gram = 8`) by default, both with and without the DFlash-2 assistant.
Without the assistant (`draft_mode: "copy"`), repeated spans ramp adaptively
through `4 → 16 → 64 → 128` rows after full hits; up to five rows (or an
explicit `quench-generate --copy-limit` of 4 or less) stay bit-exact with
plain decoding, while 32-, 64- and 128-row bulk blocks run the BF16 prefill backbone into a 1.63 MiB
staging buffer and score logits in 16-row head chunks up to the first mismatch.
With wide DFlash-2 enabled (`dflash_max_rows >= 6`), copies require a 16-token
verbatim match inside the prompt with at least 32 continuation rows so they only
preempt the 16-row assistant on long verbatim repeats ([measurements](experiments.md#december-23-2026-copied-drafts-and-wide-bulk-copy-verification-for-muse-glimmer)).

The selector is greedy. Only the target consumes random numbers, one draw
per emitted ID. On a mismatch the sampled ID becomes the next pending token.
Later verified rows remain outside the live history. The ring high-water
mark still accounts for those writes. Snapshots include the assistant rings
and keep their 16 disposable positions separate from live history. Elevated
host pressure drops inactive snapshots and suspends new ones at the next
pressure check. The active conversation and its saved prompt scores remain.
The server also sheds between requests on a system pressure event
([memory pressure](server.md#memory-pressure)). A warning drops the oldest
snapshots and keeps admitting new ones. A critical level does the same as
the check above.

Run `make portable-test` and build the server, `build/chat_cli`,
`build/stream_cli` and `build/stages.metallib`. In an exclusive GPU window
use the project interpreter to run the following checks.

- `tests/muse_glimmer_draft_gpu.py "$MODEL" "$DRAFT" --widths 2 3 4 5 6 8 12 16`
  covers greedy, sampled, interrupted, retried, evicted and restored turns.
  Up to five rows, outputs and final BF16 logits must match plain decoding.
  Wider blocks need `build/stream_wide_cli` and follow the plain run's IDs on
  ordinary text. Their scores must stay
  [close at nearly every position](experiments.md#december-22-2026-wide-draft-blocks-for-glimmers-int4-file).
  `--rows FILE` saves them. Pass `--reference DIR`
  to compare the candidate's plain and assisted paths with a previous
  build's plain decoder using the same prompts and that build's metallib.
- `tests/muse_glimmer_draft_http.py "$MODEL" "$DRAFT"` switches from a plain
  primary to an assisted alternate. It compares xhigh reasoning, streamed
  function arguments, the answer after tool feedback and usage.
- For an [OpenCode replay](#opencode-replay) use
  `--follow-output --dflash "$DRAFT" --dflash-max-rows 5` and compare the
  unmodified target draws with the plain run.

## Checkpoint format (`fractional_q4`)

- Backbone weights (`model.language_model.*` and `lm_head.*`, 13.38 GiB across shards 1–3) use `fractional_q4`:
  - `weight_packed`: `U8 [N, K/2]` (low nibble = even column, identical byte order to little-endian `uint32`)
  - `weight_scale`: `F16 [N, K/256]`
  - `weight_offset`: `F16 [N, K/256]` (fractional zero point)
  - Dequantization: `(float(q) + float(offset)) * float(scale)`
- Shard 3 places 119 packed tensors at `offset % 16 == 8` (all 8-byte aligned). `src/checkpoint_bind.c` and `src/model_plan.c` classify `.weight_scale` groups as quantized so untyped binding maps all 13.38 GiB zero-copy (**0.00 GiB copies**). The Metal kernels use 4-byte `uint` / 2-byte `half` loads (`mg15_check_tensors` enforces 8-byte alignment on every `weight_packed` tensor).
- Vision tensors (`model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`, 1.54 GiB in shard 4, `int4_affine` and `int8_symmetric` in groups of 32) classify as `QD_VISION` and stay unmapped.
- BF16 KV cache: 13 global linear layers (`0.81 GiB` at 65,536 positions) + 39 sliding rings capped at `window + chunk - 1 = 4095` slots (`0.15 GiB`). The global layers [get their memory as the conversation grows](#memory-for-long-conversations).

## MLX affine checkpoints

Quench also runs the text model of MLX conversions, with 3, 4, 5, 6 or 8-bit codes in groups of 32, 64 or 128 (`lut4` is refused). The width and group size may change from one matrix to the next, as in oQ files, and scales and biases may be BF16 or F16.

| File | Weights | Quench |
| --- | --- | --- |
| [Glimmer 30B · Quench4](quench4.md) | 4, 5, 6 and 8-bit groups | [Tested](experiments.md#glimmer-30b-quench4), 16.55 GiB at 65,536 positions |
| `mlx-community/Muse-Glimmer-1.5-30B-oQ4e` | 4-bit, 98 matrices at 5 bits and 5 at 6 | [Tested](experiments.md#december-22-2026-mlx-files-for-muse-glimmer), 16.73 GiB at 65,536 positions |
| `Muse-Glimmer-1.5-30B-MLX-4bit` from mlx-community and lmstudio-community, `…-QAD-INT4-MLX-4bit` | 4-bit | Not run. `quench check` accepts their published `config.json` with stand-in tensors, 15.75 GiB |
| `…-oQ6e`, `…-oQ8e`, `…-MLX-8bit` | 6 and 8-bit | Not run, checked the same way, 22.89 GiB for oQ6e and 28.73 GiB for the 8-bit files |
| `…-Uncensored-QAD-Q4-MLX`, `…-QAD-INT4-Vision-MLX`, `…-oQe-9.2G-MLX` | Groups of 128, or 3-bit | Accepted by the loader (`src/affine_format.c`); untested on real weights |

For a file it cannot read, Quench names the first such tensor and the formats it supports. Tools, sampling, prefix reuse, parking, restart checkpoints and [DFlash-2](#native-dflash-2) with Meta's INT4 assistant work as they do with the INT4 file. MLX copies of the assistant do not load. The assistant always scores the full vocabulary, because the [shorter projection](#native-dflash-2) for long prompts reads packed weights only. Images are not supported.

`src/affine_format.h` holds the format of each matrix and picks its kernel. It knows no model family, so other adapters can use it. `make affine-format-test` covers parsing and dispatch, and `make affine-kernels-gpu-test` compares every kernel with exact products in an exclusive GPU window. The `muse-glimmer-reference`, `muse-glimmer-truth` and `muse-glimmer-oracle-test` goals compare a real file with mlx-lm.

For [short verification blocks](experiments.md#keeping-short-projection-inputs-in-bf16),
keep the MLX and native INT4 results separate. With
`--dflash-max-rows 5` on oQ4e, Quench checks several rows of the
4-bit projections together using their original BF16 inputs. The
5- and 6-bit projections have their own kernels.

## GGUF files

A folder with a GGUF file of Muse Glimmer 1.5 works like any other model folder. Its matrices may have any of ggml's types from IQ1_S to Q8_0, and each may have its own. Metal reads them where they are in the file. Only the embedding is copied, as 8-bit codes.

For Glimmer GGUFs without a separate `tokenizer.json`, Quench reads the vocabulary and merges from the file. Both `llama4` and `inkling2` in `tokenizer.ggml.pre` select Glimmer's split rules.

| Published file | Size | Quench |
| --- | ---: | --- |
| [`ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), IQ3_S | 12.5 GiB | [Runs](experiments.md#december-25-2026-the-published-iq3_s-files-of-qwen38-27b-and-muse-glimmer), also with the DFlash-2 assistant. 11.3 GiB of weights in memory. [32 to 34 tokens/s](experiments.md#december-25-2026-iq-codebooks-with-a-value-to-a-byte) without the assistant, as fast as the INT4 file |
| The same, IQ2_XS | 10.2 GiB | Not run. About 9.1 GiB of weights, by its header |

[Two layers of the model](experiments.md#december-25-2026-iq-types-and-muse-glimmer-from-gguf) in these types match an FP32 reference and llama.cpp. A 3-bit file takes 2 GiB less memory than INT4 and decodes [as fast without drafts](experiments.md#december-25-2026-iq-codebooks-with-a-value-to-a-byte), and more slowly with them. llama.cpp's converter puts the two halves of each rotary pair next to each other, and `mg15_norm_rope` reads them that way instead of moving the packed rows (`"rotary_pairs": "adjacent"` in the settings that `src/gguf_muse_glimmer.c` makes).

## Files

| File | Role |
| --- | --- |
| `src/muse_glimmer_config.{h,c}` | Parses and validates `config.json` (`fractional_q4`, `bits=4`, `group_size=256`, or MLX `quantization`; `head_dim=128`, layer pattern and NoPE invariant) and checks every backbone tensor's name, dtype and shape, and 8-byte alignment in the INT4 file. |
| `src/muse_glimmer_graph.{h,c}` | Metal-free forward graph builder on `qd_scratch_pool`, shared with the planner; registers `mg15_*` kernel signatures (`byte_reads` marks mapped weight slots including `mg15_norm_rope` slot 1). |
| `src/muse_glimmer.metal` | `mg15_q4_embed`, `mg15_q4_matvec_m1`, `mg15_q4_matvec`, double-buffered `64×64` MPP `mg15_q4_staged`, fused `mg15_q4_swiglu`, `mg15_norm_rope`, `mg15_kv_append`, GQA-grouped `mg15_local_gqa_parts`/`mg15_global_gqa_parts`/`mg15_attn_merge`, barrier-free `16×32` MPP `mg15_prefill_local`/`mg15_prefill_global` (8×8 blocks from `src/head_blocks.h` in the matrix library), `mg15_attn_gate`, `mg15_swiglu`, `mg15_residual_add`, `mg15_copy_row`, `mg15_softcap`, `mg15_argmax`. |
| `src/int8_prefill.{h,c,metal}` | Prompt projections with [8-bit inputs](int8-prefill.md) on an M5, off by default. The assistant and generated tokens never use them. |
| `src/muse_glimmer.c` | Token engine adapter (`qd_muse_glimmer_adapter_ops`): greedy generation, `qs_sampler` sampling, exact retry and ring-safe live prefix reuse, optional residual taps. |
| `src/muse_glimmer_draft.{h,c}` | Validates the packed assistant, builds the prompt-specific vocabulary shortlist and selects a verification width. The graph builder emits its taps and predictions. |
| `src/muse_glimmer_prefix.{h,c}` | Optional restart checkpoint format, validation and disk limits. |
| `src/muse_glimmer_park.{h,c}` | Bounded host snapshots of histories, prompt scores, global KV, local rings and their write positions. With `--save-conversations`, whole conversations on disk. |
| `src/chat_muse_glimmer.c` | `chat_template.jinja` renderer (system prompt, `Reasoning strength` rewrite, escaping, tool schemas with `additionalProperties: false`, namespaces/deferred tools, ATEM tool history, `<tool_output>`) and streaming parser (`to=self` reasoning, `to=commentary`/`to=user` content, `to=<tool>` ATEM XML calls). Rejects `enable_thinking=false` and image/video parts in text-only v1; omits `Current date:` (deterministic prefix reuse). [Structured replies](server-api.md#structured-replies) (`response_format: json_schema`, forced tools) are enforced via `glimmer_reply` in `src/chat_grammar.c`. |
| `src/plan_muse_glimmer.c` | Memory planner running `mg15_graph_prime` on a counting pool. |
| `src/affine_format.{h,c}`, `src/affine_rows.metal` | Formats and kernels of [MLX affine matrices](#mlx-affine-checkpoints), shared with `src/ple.metal` and `src/staged.metal`. |
| `tools/muse_glimmer_reference.py` | Independent MLX reference oracle reading INT4 or MLX shards directly (`--device cpu|gpu`, `--dtype`). |

`src/tokenizer_hf.c` reads the `o200k_base` split pattern and `ignore_merges: true` from the tokenizer file, and builds `added_table` for O(1) lookup of the 2,048 `<|...|>` added tokens.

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

Open work is under [Next](current-status.md#next). A packed Q4 global KV cache was [slower than BF16](#sustained-verification-and-attention).

## Conversation reuse

During prefill the server [checks for a disconnect](muse-glimmer-performance.md#cancelling-a-long-prompt) between chunks and
sends progress comments on a [streaming response](server.md#request-queue).
A reset discards the unfinished live turn, unless
[conversations are saved](server.md#save-whole-glimmer-conversations). Then the
next prompt goes on from where the reading stopped. Independent checkpoints and
parked conversations can still be reused within the memory budget.
If early checkpoints are enabled and the last completed chunk is within
the eligible range, the engine can keep that chunk boundary in spare
host memory for a retry. This never displaces a parked conversation or
writes a checkpoint to disk at cancellation. A retry may have to
process later chunks again. Run
`tests/muse_glimmer_prefill_http.py MODEL ASSISTANT` with the project
interpreter in an exclusive GPU window to check both a reset and a
write-half close.

Glimmer can resume a parked chat after a different request uses the GPU.
Quench compares token IDs with both the active conversation and the snapshots.
A rewind is safe only if the oldest required key and value remain in every
sliding ring. The engine remembers the highest position written, even on a
branch that was subsequently shortened. A retry can use saved prompt logits
and draw again with the requested sampling settings. It never returns a
cached answer.

The server's `--park` and `--park-gib` bounds apply together. The engine skips
histories shorter than 256 IDs and evicts shallow checkpoints first, then the
oldest remaining snapshot. A restore counts against the byte budget while
in progress. A tight budget can therefore allow a restore without saving
the outgoing conversation. Either limit set to zero disables host snapshots.
Live prefix reuse still works.

With `--early-prefix-mark` and parking enabled, a prompt longer than 4,096
IDs that reuses fewer than 4,096 can save the last complete chunk strictly
before the end and no later than 12,288. A short title request can therefore
precede the chat. This retains shared instructions when the tail of a long
prompt changes. It does not split a batch or displace an existing chat.

Two projects may share only the beginning of the OpenCode instructions.
If the main checkpoint falls at or after 8,192 and reuse falls below
2,048, Quench also tries to save the first chunk ending at or beyond
2,048. This earlier checkpoint uses spare space only. It yields to chats
and deeper checkpoints. Quench skips a shallow restore if keeping it
in memory during the swap would crowd out a chat or deeper checkpoint
that would otherwise fit. Explicit test splits disable both checkpoints.

Run `make muse-glimmer-park-test` for synthetic ring, branch and budget tests.
After building the two CLIs and metallib below, use the exclusive GPU window
for `tests/muse_glimmer_park_gpu.py "$MODEL"` with the project interpreter.
Add `--early-mark` to the replay driver to exercise the checkpoint.

## Memory for long conversations

The 13 global layers need 1.62 GiB for 131,072 positions, which few conversations
reach. They start with memory for 16,384 positions (0.20 GiB) and double when the
conversation needs more, up to the capacity. A step takes 10 to 25 ms on an M5 Max
and copies nothing, because the buffers are Metal placement sparse buffers that
keep their address. The server log has a line for each step. When the next prompt
would fit in a quarter of the memory, the steps it does not need are given back.

`quench check` and the server still plan for the full capacity, so a conversation
can always grow to it. It needs macOS 26.4 and a GPU with placement sparse buffers.
Elsewhere, and with `QUENCH_GROWING_KV=off` in the environment, all of the memory
is allocated when the model opens. The replies [are the same](experiments.md#growing-memory-on-muse-glimmer).
Compare the two in the exclusive GPU window with
`tests/growing_kv_gpu.py "$MODEL" --dflash "$DRAFT" --prefill int8`.

## Restart checkpoints

By default Glimmer discards parked data when the engine closes. On a
trusted single-user machine, the server can also keep cold prefill
checkpoints across engine restarts and model switches, and with
`--save-conversations` [whole conversations](server.md#save-whole-glimmer-conversations).
For the checkpoints use the server-wide
[`--park-dir` / `--park-disk-gib`](server.md#keep-the-prompt-cache-across-restarts)
options (or `quench serve --workspace-cache`), or the Glimmer-only aliases below:

```sh
--early-prefix-mark --park 8 --park-gib Muse-Glimmer-1.5-30B-INT4=2 \
--glimmer-prefix-dir "$HOME/.quench/private-prefixes" --glimmer-prefix-gib 1
```

**This writes unencrypted prompt IDs and key/value data to disk.** These
can contain instructions, source code and user messages. Only opt in if
storing that data locally is appropriate. Choose a dedicated absolute
directory outside the models, in a trusted parent, with no other writers
or cloud sync. The engine creates it with mode 0700 if absent. Both it
and its `glimmer-v1` child must be private and owned by the current user.
Only one engine can hold the directory lock. To clear stored data, stop
the server and remove that dedicated child. Disabling the options leaves
existing files in place.

The two options apply together to registered Glimmer models. They require
reuse, early marks and nonzero host parking. The disk limit covers the
shared store, independently of the per-model host limit. The engine saves
only checkpoints admitted to memory during an aligned cold prefill.
It looks for the longest complete matching checkpoint before the last
prompt ID, up to position 12,288. A nonempty live or parked match keeps
its original batching. Explicit test splits and feature capture skip
disk reuse. Loading the model, generating the response and processing
any unmatched tail still take time.

Keep local model files immutable. The cache key includes the target and
optional assistant file generations (device, inode, size and modification
and change times for files in each top-level directory), Metal library
generation, host system and build, architecture, capacity, chunk size,
KV format and layout version. File metadata avoids a second pass over
the weights. It assumes trusted files and a standard flat model layout.
Bump the version in `mg15_prefix_key` when changing stored state or
prefill arithmetic. The loader checks the token IDs, expected size and
SHA-256 of the entire payload before touching live state. A bad payload,
memory pressure or inadequate host budget falls back to normal prefill.
A write failure leaves the request usable. The server logs a restored
prefix as `disk prefix`.

Run `make muse-glimmer-prefix-test park-store-test` for CPU coverage.
With the server, both CLIs and metallib built, run
`tests/muse_glimmer_prefix_gpu.py "$MODEL" "$ASSISTANT"` with the project
interpreter in an exclusive GPU window. See the [restart
measurements](muse-glimmer-performance.md#restoring-a-cold-prompt-after-a-restart).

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

### Comparing sampled runs

For an assisted versus plain comparison use the same checkout, checkpoint,
prompt bodies, output IDs and seeds. Capture the model revisions and check
the active build and options for each run. The example uses the context
hook's recorded requests. Keep the four output logs private. After pausing
consumers and draining the server, run the following in one exclusive
benchmark window with the project interpreter.

```sh
set -eu
MODEL="$HOME/models/Muse-Glimmer-1.5-30B-INT4"
DRAFT="$MODEL-assistant"
replay_glimmer() {
  python3.15 tools/glimmer_replay.py "$MODEL" "$TRACE" --follow-output \
    --capacity 131072 --early-mark --compact-tools "$@"
}
replay_glimmer > "$OUT/plain1.jsonl"
replay_glimmer --dflash "$DRAFT" > "$OUT/draft1.jsonl"
replay_glimmer --dflash "$DRAFT" > "$OUT/draft2.jsonl"
replay_glimmer > "$OUT/plain2.jsonl"
```

The comparison itself needs neither the GPU nor a model.

```sh
python3.15 tools/glimmer_compare.py "$OUT/plain1.jsonl" "$OUT/draft1.jsonl" \
  "$OUT/draft2.jsonl" "$OUT/plain2.jsonl"
```

Results appear in argument order. The tool requires matching header
hashes and sampling, complete recordings, identical reuse lengths and
every target draw. Proposal counts can change. Compare prompt reductions
or changes to reuse separately because they change the work. Check the
reported thermal, pressure and swap samples before interpreting times.
The comparison cannot establish model provenance, tool correctness or
quality on a fresh session. Run `make muse-glimmer-compare-test` for the
model-free checks.

Each first ID belongs to prefill. A later ID starts a new block
unless the preceding ID matched a guess. `blocks` counts those starts
and includes plain one-row steps. `ids_per_block` and `ms_per_block`
divide the total number of decode IDs and engine decode time by the
block count. With no decode IDs both means are null. `by_width` groups
the blocks by one plus the number of proposals, including copies.
The width counts IDs in the verification block, which can span several
GPU dispatches. `accepted` counts hits in that group. `interval_s`
sums the intervals between stream callbacks for the group, including
sampling and callback overhead. Use the step benchmark for kernel costs.

### Optional OpenCode context hook

For OpenCode 2.6.3 and 2.6.6, install [the Glimmer hook](../tools/opencode-glimmer/server.js)
as a local plugin directory and put its path before any older read-trimming plugin
in `plugins`. It applies only to the Quench provider and the two model IDs it was
tested with, `Muse-Glimmer-1.5-30B-INT4` and
[`Muse-Glimmer-1.5-30B-Quench4`](experiments.md#documentation-previews-on-glimmer-quench4).
It keeps one copy of identical marked build instructions. For unbounded reads of
large READMEs and Markdown under docs, it sends a labeled preview and a heading index.
The full result stays in OpenCode. Ask for an explicit offset or limit to read the
rest. Source files, agent instructions and user messages stay intact.

Before generation the hook also checks earlier tool results visible in this
request. If two long searches show exactly the same matches in each file,
the later copy lists paths and line numbers in the new order. For overlapping
documentation reads, including bounded reads, a note replaces runs of at
least 600 identical characters with the same path and line numbers. New and
changed lines stay visible. The hook counts read characters after previews
and skips this second read pass at 135,000 characters, where the separate
`quench-context` hook may discard an earlier result. The index is rebuilt
per request. Remove the plugin entry to disable this behavior.

A summary request gets the same guide, previews and notes as the conversation
it summarizes. If the last ordinary request was too long for the read pass,
the summary skips it too. Quench can then
[reuse the conversation](experiments.md#opencode-summaries-that-reuse-the-conversation)
instead of reading it again.

For branching sessions, start OpenCode with `QUENCH_STABLE_READS=1` to try
stable previews. This previews eligible unbounded documentation reads from
4,096 characters instead of 10,000. It indexes only results below 4,096
characters, so appending more reads past the 135,000-character budget
doesn't expand earlier notes or leave references to trimmable results.
Long bounded reads stay verbatim. This can send more text on repeated large
ranges; the speed and tool accuracy of this mode still need a session replay.

In the 12-request xhigh replay below, two overlapping documentation reads
and a repeated search reduced the last prompt from 43,205 to 38,320 IDs.
New input across the conversation fell from 39,973 to 35,088 IDs. All
11 next prompts reused the preceding live prefix. On bfa246f at cap five,
the original hook took 203.26 s and the repeat index took 186.13 s. Sum to
first ID fell from 67.96 to 57.77 s. Both followed the 5,089 recorded output
IDs at normal memory pressure with no swapouts. This single pair measures
different inputs and cannot establish that independent answers agree. A
separate 30-request conversation contained no qualifying repeats and kept
its prompts intact.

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
| dda1be9, 65,536 capacity | 14 | 17,447 / 42,912 | 294.87 s | 278.52 s | 573.53 s |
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
| 37a9e3d | 64.67 s | 213.26 s | 277.97 s | 289,423,360 B |
| Fused prefill | 59.23 s | 220.31 s | 279.58 s | 208,166,912 B |

The first reasoning ID arrived at 22.00 and 17.17 seconds respectively.
The first tool arguments arrived at 29.99 and 24.90 seconds. The longer
decode offset the prefill gain, leaving total time within 1%.

A second comparison trimmed the fixed-length sampled fixture to 158 output
positions while preserving its 12 prompts and all 346,745 reused positions.
Four fresh processes ran in A, B, B, A order, A being 37a9e3d. All output
IDs matched. The cumulative times to first ID were 70.96, 70.53, 74.95 and
83.84 seconds. The fused mean was 72.74 seconds against 77.40 seconds
(6.0% lower). The baseline spread was larger than the difference in means.
All six processes reported fair thermal state, normal pressure and no
additional swapouts. The repeatable benefit here was the 28% reduction in
scratch memory at 131,072 capacity.

A separate chunk sweep used all 42,912 IDs from the second original
OpenCode prompt followed by 22,624 IDs from a different OpenCode request.
Each fresh process prefetched the same sequence incrementally, retained
the entire preceding input and drew one ID per checkpoint, then 32 at
65,536. All 36 draws matched. The table gives cumulative tokens per
second through each length using the sum of times to first ID.

| Chunk, in run order | 2,048 | 8,192 | 16,384 | 32,768 | 65,536 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 701 | 673 | 661 | 641 | 590 |
| 1,024 | 705 | 687 | 672 | 630 | 567 |
| 512 | 1,097 | 786 | 683 | 621 | 557 |
| 2,048 repeat | 1,115 | 686 | 596 | 546 | 514 |

The spread across the two 2,048 runs exceeded the differences between
chunk sizes at 65,536. The thermal state stayed fair and the swapout count
was unchanged. Keep the existing default. This sweep did not establish a
faster universal chunk size.

### Sizing the DFlash-2 target batch

The target revision above used assistant revision
`1966a87abdb368b106ae19d1382667ecf6d0b928`. An exploratory fixed-width
build followed all 375 recorded IDs on the first OpenCode turn. Every
target draw matched the plain reference. The assistant always processed
the complete 16-row noncausal block. The table varies how much of that
block the target verified. The 16-row verification variant was a probe.

| Target width | Accepted / proposed | Emitted IDs per block | Median block time | Decode IDs/s |
| --- | ---: | ---: | ---: | ---: |
| 2 | 166 / 208 | 1.80 | 59.7 ms | 30.8 |
| 4 | 232 / 426 | 2.63 | 86.6 ms | 30.5 |
| 8 | 260 / 798 | 3.28 | 156.0 ms | 21.1 |
| 16 | 272 / 1,515 | 3.67 | 304.3 ms | 12.1 |

At width four, 104 of 109 tool positions reached before the first
mismatch in each block matched, compared with 88 of 161 reasoning
positions. Counting every proposed slot, including those discarded after
a mismatch, gives denominators of 116 and 252 respectively. These
measurements motivated shortening blocks based on selector confidence.

### Checking the assisted path on OpenCode

An M5 Max with 48 GiB ran the same 12 post-hook xhigh prompts described
above. Each fresh process replayed the complete 5,089 recorded IDs using
`--follow-output`, BF16 KV, 131,072 positions, 2,048-row chunks, the early
prefix mark and a 2 GiB snapshot limit. The target drew with temperature
1, top-p 0.95, top-k 64 and the same per-turn seeds. Check both the
draws **before** feeding back the recorded IDs and the reused lengths.
The original session's sampling state is unknown. Following the recorded
path lets us measure exactly its mix of reasoning, prose and tool calls.
It does not show that a fresh conversation will take the same path.

A separate 4,160-position GPU test compared all 316 transitions per cap
from 2 through 8 with plain decoding, including the last 202,048 BF16
scores of each turn. All matched. The test crossed short-context partition
changes and ring wrap and included an interruption, exact retry, parked
restore, presence penalty, greedy outputs and sampled outputs. Five was
the fastest cap in that short test, at 39.52 decode IDs/s. The assisted
memory plan for the full replay was 18,494,636,032 bytes, including
1,750,745,088 assistant weight bytes and 246,448,128 scratch bytes.
Host snapshots have a separate budget.

The table compares adaptive verification capped at five against an
experimental build verifying four rows whenever possible, in ABBA order.
The plain run is a separate reference. Times sum model requests, excluding
OpenCode, tools and model load. Decode rate excludes each turn's first ID.

| Run | Sum to first ID (s) | Decode (s) | Decode IDs/s | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| Plain reference | 59.23 | 220.31 | 23.04 | 279.58 |
| Adaptive, cap 5 | 67.63 | 180.19 | 28.18 | 247.86 |
| Fixed 4 | 72.80 | 206.02 | 24.64 | 278.87 |
| Fixed 4 | 74.40 | 206.25 | 24.62 | 280.69 |
| Adaptive, cap 5 | 75.26 | 188.79 | 26.89 | 264.09 |

All four runs matched all 5,089 target draws and all 12 reused lengths.
The adaptive pair averaged 184.49 s in decode and 255.98 s overall,
versus 206.14 and 279.78 s for the fixed pair. Projecting assistant
features during prefill adds cost. Time to first reasoning on the two
adaptive runs was 24.28 and 26.64 s, to first tool 32.00 and 34.64 s,
and to first answer text 217.78 and 233.05 s. Thermal state was fair,
pressure normal, and swapouts unchanged. Peak process footprint reached
3,433,417,344 bytes, excluding separately mapped weights.

Adaptive verification accepted 3,179 of 4,594 proposals. Fixed width
accepted 3,115 of 5,866. An adaptive block commits 2.67 inputs on average.
Counting only slots reached before rejection gives 1,219 / 1,870 matches
in reasoning, 1,198 / 1,253 in tool calls, 540 / 661 in the answer,
51 / 78 in progress messages and 171 / 177 in protocol spans. This trace
has no separate fenced-code sample.

### Sustained verification and attention

The verifier computes the ordered 16-element activation sums once for
adjacent projections with the same input. One SIMD group evaluates two
output channels across all rows. Keeping the original per-channel product
order makes the result comparable with a one-token decode. Attention shares
KV reads between two or four query heads in one KV family when the group
size permits. It evaluates one exponential for each update since one of
the two weights is always one. The split count, key order, causal limit
and local ring offsets are unchanged.

The table uses the same OpenCode messages, recorded outputs, assistant,
settings and timing boundaries as [the cap comparison](#sizing-the-dflash-2-target-batch).
Each row started a fresh process on the 48 GiB M5 Max. The six replays ran
back to back, in the order shown, at cap five. The reference is c26572f.
The projection-only build used the old attention kernels.

| Kernels | Sum to first ID (s) | Decode (s) | Decode IDs/s | Last turn IDs/s | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 61.25 | 164.84 | 30.80 | 25.63 | 226.13 |
| Projection | 66.33 | 158.37 | 32.06 | 26.78 | 224.74 |
| Projection and attention | 72.52 | 155.09 | 32.74 | 28.31 | 227.66 |
| Projection and attention | 72.38 | 155.38 | 32.68 | 28.26 | 227.80 |
| Projection | 68.33 | 153.12 | 33.16 | 28.91 | 221.48 |
| Reference | 64.27 | 169.49 | 29.95 | 25.23 | 233.81 |

The combined change cut mean decode time by 7.1%, from 167.17 to 155.24 s.
First-ID times varied enough to leave only a 1.0% overall difference.
The projection-only runs averaged 223.11 s overall. The combined runs
averaged 227.73 s and the reference averaged 229.97 s. The last turn
contained 1,846 IDs, including one outside the decode interval.
All six processes reproduced the reference's 5,089 target draws, 349,831
reused positions and 3,179 accepted proposals. For the combined runs the
first reasoning text appeared at 25.91 and 25.97 s, tool arguments at
32.90 and 32.91 s and final answer text at 202.82 and 202.81 s.
Thermal state was fair and memory pressure normal with no new swapouts.
Peak reported footprint was 3,433,498,856 bytes, excluding mapped weights.
The activation sums added 16,384 bytes to the primed scratch pool.

To separate kernel timing from changes in device speed, a local instrumented
build replayed every fourth verification block of each width with all
three graphs. It rotated through all six orders within each width and
compared all 202,048 BF16 scores from every row, including rejected rows.
All 328,732,096 scores across 1,627 rows were identical between graphs.
Numbers below are median reductions in target GPU time measured on the
same inputs. They exclude the assistant, sampling and prompt processing.

| Rows | Blocks | Projection vs reference | Attention vs projection | Combined vs reference |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 170 | 4.7% | 4.6% | 9.3% |
| 3 | 92 | 14.2% | 5.1% | 18.6% |
| 4 | 54 | 18.5% | 7.1% | 24.2% |
| 5 | 159 | 21.4% | 7.7% | 27.3% |

The projection change won 455 of 475 paired comparisons. All 20 losses
were at width two. Grouped attention saved time in 475 of 475, with a
median reduction of 6.1% across 231 blocks past position 39,000. This is
why both changes are enabled despite the noisy total time. Repeating
graphs increases GPU load. Use the six ordinary replays for elapsed time.

A separate Metal experiment packed only the global KV in fractional INT4
groups of 32. On synthetic inputs at 15,247, 43,351, 81,166 and 129,001
prior positions with one or four query rows, the fastest compressed kernel
per shape took 10–23% longer than grouped BF16 even before charging for
packing. These are kernel timings. They give no evidence about model quality
with compressed KV. Both the global and sliding caches remain BF16.

### Reducing work per verification

The assistant projects the requested mask rows into the 202,048-token
vocabulary with the narrow target projection. The transformer still sees
the entire 16-row noisy block. A one-mask prediction keeps its single-row
kernel. Draft arithmetic may affect proposals. All accepted IDs still
come from the target sampler.

The target combines the post-sublayer RMSNorm, residual addition and next
input RMSNorm. Each addition and each normalized output still rounds to
BF16. The final residual skips the next input norm. Both hidden-state
taps and the standalone layer reader see the rounded residual.

The engine retains one Metal dispatch list for prefill, two that alternate
for single rows, one for prediction, three for bulk copies (32, 64 and 128
rows), one for the 16-row head scorer and one for each verification width
from 2 to 16. After the previous submission finishes, it compares each
kernel, grid, width and buffer binding. It patches changed constants in place on a match and
replaces the entire list and barrier plan on a miss. These lists hold no
conversation history. Closing the device releases them.

On the 12-turn OpenCode response path, a private build ran every fourth
block of each width three ways, rotating through all six orders. It ran
the previous graph, the new kernels with ordinary submission, and the
new kernels with saved dispatches. It compared every target row, including
rejected speculative rows. All 328,732,096 BF16 scores matched. The new
kernels reduced GPU time in 470 of 475 target comparisons, with a median
reduction of 2.69%. Reusing dispatches saved a further 2.25 ms of median
host time per target batch, measured as elapsed minus GPU time.

The most frequent prediction projected four mask rows. All 472 such
comparisons improved, from a median 13.27 ms to 8.74 ms on the GPU.
The replay accepted the same 3,179 of 4,594 proposals. The repeated
dispatches in this diagnostic make it unsuitable for end-to-end timing.

The following fresh processes ran back to back, each following all
5,089 recorded output IDs on the same 12 OpenCode prompts at cap five.
The intermediate builds isolate the changes relative to b3c2fe0. The
non-GPU column subtracts Metal time from decode wall time and includes
submission, sampling and the replay callback.

| Build in run order | Sum to first ID (s) | Decode (s) | Non-GPU decode (s) | Decode IDs/s | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| b3c2fe0 (start) | 63.34 | 139.31 | 7.76 | 36.44 | 202.69 |
| Sampler alone (eae26b3 equivalent) | 67.95 | 144.62 | 6.72 | 35.11 | 212.61 |
| Mask projection alone | 64.65 | 133.71 | 8.19 | 37.97 | 198.40 |
| Projection and saved dispatches | 64.32 | 130.25 | 2.71 | 38.98 | 194.61 |
| Projection and fused norms | 64.81 | 135.80 | 7.00 | 37.39 | 200.65 |
| All three graph changes | 67.60 | 135.20 | 2.61 | 37.55 | 202.84 |
| All three with the new sampler | 67.44 | 132.75 | 1.74 | 38.25 | 200.23 |
| b3c2fe0 (end) | 64.11 | 140.44 | 7.83 | 36.15 | 204.59 |

Every process matched the plain reference's 5,089 target draws and 349,831
reused positions. All accepted 3,179 of 4,594 proposals. Thermal state
stayed at or below fair, with normal pressure, no swapouts and a peak
process footprint of 3,433,908,480 bytes. The combined build took 1.7%
less time than the mean of the opening and closing controls. Time to first
answer text was 179.44 s. The spread in prefill time also affected
individual rankings. Use the same-position measurements above to evaluate
the smaller changes. These are model request times, excluding model load,
OpenCode and the tools themselves.
