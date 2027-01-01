# Quench Server API

Companion to [server.md](server.md) and [server-lanes.md](server-lanes.md).

## API

- [`POST /v1/systemone`](decision.md) returns a single JSON response with named decisions.
- `POST /v1/chat/completions`, streaming (server-sent events, with `stream_options.include_usage`) or not.
- `POST /v1/messages` ([`src/api_anthropic.c`](../src/api_anthropic.c)), a thin Anthropic Messages API translator over the same chat queue, renderer and engine path. Accepts `x-api-key` or `Authorization: Bearer` when `--api-key` is set, `system`, `messages` (`text`, base64 `image`, `thinking`, `tool_use`, `tool_result`, and [system messages](#system-messages-inside-a-conversation)), `tools`, `tool_choice` (all four types, and `disable_parallel_tool_use`), `output_config.format` and a tool's `strict` ([structured replies](#structured-replies)), [`thinking` and `output_config.effort`](#thinking-and-effort-on-v1messages), `stop_sequences`, `metadata.user_id`, and `stream` (emitting `message_start`, `content_block_*`, `message_delta` and `message_stop`). When a stop string ends a reply, `stop_sequence` names the match in the response or final `message_delta`. Errors return Anthropic `{"type":"error","error":{...}}` JSON. See [tools, usage and other fields](#tools-usage-and-other-fields-on-v1messages).
- `POST /v1/messages/count_tokens` takes the same body, without `max_tokens`, and returns `{"input_tokens": N}` for the prompt that `/v1/messages` would run. It doesn't wait for the engine or switch models. It keeps a second tokenizer in memory, for the model counted last.
- `POST /v1/responses` ([`src/api_responses.c`](../src/api_responses.c)), the part of the OpenAI Responses API that the Codex CLI uses, over the same path. See [what it supports](#responses-api).
- `GET /health` reports service health.
- `GET /v1/quench/queue` reports the [request queue](server.md#request-queue): the running request's age, the requests waiting, and counts since startup.
- `GET /v1/opencode/models` serves [OpenCode discovery](server.md#pointing-a-client-at-it) with the same API key policy as `/v1/models`.
- `GET /v1/codex/models` serves the [Codex catalog](server.md#codex), in Codex's own format and with the same API key policy.
- `GET /v1/models` lists registered and discovered IDs. `GET /v1/models/:id` looks up a URL-encoded ID and returns HTTP 404 (`model_not_found`) for an unknown ID. Both report the configured capacity as `context_length` and `max_model_len`, and each LLM's [planned memory](server.md#memory-planning) as `quench.memory`. `quench.model_max_context` is the model's own maximum, whatever the server was started with, and `quench.recommended_context` is the [length we suggest](#selecting-a-model) on this Mac. `reasoning` holds the model's [thinking options](#thinking-options).
- `POST /v1/models/load` selects a registered model without generating a reply. See [selecting a model](#selecting-a-model).
- `POST /v1/images/generations` and `POST /v1/images/edits` (multipart `image` + `prompt`) run FLUX.2 Klein 4B (`256`–`2048` multiples of 16) on `QL_LANE_IMAGE`. An edit takes one image of up to 16,384 pixels a side and 50 megapixels, a prompt of up to 8,192 bytes, and optional `size` and `seed`. It refuses `mask`, `n` other than 1, `width`, `height`, `stream`, a transparent `background` and any `output_format` but `png` with a 400 that names the field. Other fields, such as `quality`, are ignored.
- `POST /v1/audio/speech` and `POST /v1/audio/transcriptions` run Supertonic 2 TTS (44.1 kHz) and Qwen3-ASR 0.6B on CPU ONNX without GPU contention. A [Qwen3-TTS](qwen3-tts.md#stage-d-server-voice-lane) Base or CustomVoice model answers `POST /v1/audio/speech` with 24 kHz audio on Metal (CustomVoice needs no `--tts-voice`, falls back from OpenAI default voice names, and rejects unknown speaker names with HTTP 400 listing valid speakers). Pass optional `"language"` (default `"auto"`, rejected with 400 if unknown on Qwen3-TTS), `"response_format": "wav" | "b64_json" | "pcm"`, and `"stream": true` or `"stream_format": "audio"` for chunked streaming audio (`audio/wav` with streaming `0xFFFFFFFF` sizes or raw s16le `audio/pcm`, with `X-Sample-Rate`, `X-Audio-Channels: 1` and `X-Audio-Format: s16le`; HTTP 200 headers wait for the first audio chunk so 400/500/503 errors stay JSON; streaming + `"b64_json"` returns 400). It returns 503 when Qwen3-TTS Metal memory does not fit. `/v1/models` exposes `quench.streaming`, `quench.sample_rate`, and for Qwen3-TTS `quench.variant`, `quench.size` (when set), and sorted `quench.speakers` (when present). Real-weight GPU verification currently covers 1.7B-Base only; CustomVoice and 0.6B have synthetic test coverage.
- `POST /v1/audio/transcriptions` takes WAV audio up to 120 s long. The recognizer hears at most 30 s at once, so a longer recording is [cut at pauses](speech.md#how-long-recordings-are-transcribed) and the texts are joined. Silence can come back as a stray word. `response_format` is `json` (default) or `text`. `language` can only be English (`en`), and `prompt`, `stream`, `include` and `timestamp_granularities` get a 400 that names them. `temperature` is ignored.
- `POST /v1/videos/generations` runs LTX-2.5 audio-video generation on `QL_LANE_VIDEO`. Default size is `768x512`, default `seconds` is `2` (`1`–`4`), and default `quality` is `"balanced"` (`mlx-q6` when present, single-stage full-resolution at `<= 512×512`, two-stage above `512`). Use `"quality": "fast"` (`mlx-q4` two-stage) or `"quality": "high"` (`mlx-q6` full-resolution single-stage), or override `"sampler"` / `"two_stage"` directly. For image-to-video, send `"image_b64"` (PNG/JPEG/HEIC or `data:image/...;base64,...`, auto-oriented, aspect center-cropped, and resized to exact `W×H`), or send `"init_image": "flux2-klein"` (or `true`) with optional `"image_prompt"`, `"image_seed"`, and `"return_first_frame": true` to generate the composition-locked first frame on `QL_LANE_IMAGE` and animate it with LTX-2.5 in one call. Set `"response_format": "mp4"` for raw `video/mp4` bytes or omit (`"b64_json"`) for JSON with timing metadata.
- `GET /v1/quench/progress/:id` reports live stage, step, fraction and elapsed seconds for an in-flight media request tagged with the `X-Request-ID` header (alphanumeric, `-` or `_`, up to 64 chars).

Send chat JSON with `Content-Length` or `Transfer-Encoding: chunked`. The server accepts one request per connection. The header limit is 64 KiB and the body limit is 256 MiB including chunk framing. It reads through the final blank line, ignores chunk extensions and trailers, and honors `Expect: 100-continue` after checking the headers. Conflicting lengths or unsupported transfer encodings return HTTP 400. Test the reader without a model using `make http-body-test`.

### Gemma 4 chat

Register a [Gemma 4 instruction checkpoint](google-models.md) (12B Unified, 26B-A4B MoE, 31B Dense, E2B or E4B) with
`--alt-model gemma-4-12B-it-4bit` or `--alt-model gemma-4-26b-a4b-it-4bit`, or serve any as the primary with BF16 KV.
Use the exact catalog ID. Gemma accepts [inline images (plus speech and video on 12B Unified)](google-models.md#media-inputs)
and [function calls and results](google-models.md#tool-calling). The server verifies
eight-token copy drafts, enables the repetition-loop guard, reuses [live text prefixes](google-models.md#reuse-conversation-parking-loop-guard-and-speculative-decoding),
and parks inactive conversations in bounded host RAM (`--park-gib`).
Media prompts always start fresh.
On [long prompts](google-models.md#long-prompts-in-opencode), streaming replies include
`: prefill completed/total` SSE comments between chunks. Ignore comment lines when
parsing JSON. They carry no generated tokens and OpenCode can hide them while
waiting for content. Check the Quench log for progress. A disconnected reader
can stop Gemma at a chunk boundary once a write fails.

Thinking defaults off. Set `enable_thinking` to true for a separate reasoning
channel. Use temperature zero for greedy output. Sampling defaults to temperature
1, top-k 64, top-p 0.95 and zero presence penalty.

### Qwen3.5 text chat

[Sabi-Noema 1.5](sabi.md) uses this text route with a two-pass LoopRes adapter and separate state for each pass. See its guide for conversion and verification.

Use a plain `qwen3_5` or `qwen3_5_text` checkpoint with the Qwen NFC ByteLevel tokenizer. For `qwen3_5_moe` (35B-A3B and 122B-A10B) and `qwen3_next` (Qwen3-Next 80B-A3B) see the [supported text checkpoints and limits](runtime.md#qwen-experts). A leading system message is optional. Include a user query and use strings or OpenAI text parts. The checkpoint's `chat_template.jinja` sets the native thinking default. It is on for Qwen3.5 4B and Ornith-1.5, off for Qwen3.5 0.8B and for a checkpoint without that file. Set `enable_thinking` to change it. The renderer discards prior reasoning through the last user turn. Compatible checkpoints also accept [inline images](server-lanes.md#image-input) in user messages. Plain checkpoints support function tools, XML tool calls and grouped tool results. Dust rejects tools. Audio, video and ACE loop sidecars are rejected. Sampling is supported. [Conversation reuse](#qwen35-conversation-reuse) keeps the live conversation and parks others in host memory. Text requests with BF16 KV enable [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) (`copy_gram = 8`) by default; image prompts, quantized KV (`nvfp4`, `q8`, `k8v4`), restricted heads and hidden taps decode plainly.

The Qwen3.8 template defaults to `xhigh` and preserves prior reasoning. The [Lean profile](commands.md#reasoning-defaults) turns thinking off on Qwen3.5 and Qwen3.8 27B where supported. It leaves history handling alone. Set `reasoning_effort` to `medium` for no extra reasoning instruction or `low` for a brief one. Set `enable_thinking` to false to turn thinking off.

#### Qwen3.5 prefill route

On M5 and later, prefill chunks of 16 rows or more run the affine projections, the fused gate and up products and BF16 attention (`head_dim` 256) on the GPU's matrix units (`affine_staged_rows_*` in [`src/staged.metal`](../src/staged.metal), [`src/layer_prefill.metal`](../src/layer_prefill.metal)). Shorter chunks keep the row kernels, and so do ACE-Music, older GPUs and shapes the tiles do not take. Decode steps have [kernels of their own](#qwen35-decode-kernels). BF16 checkpoints such as Dust use the matrix units for attention only.

The [GatedDeltaNet path](experiments.md#qwen35-gateddeltanet-prefill) has a separate threshold. With matrix prefill enabled, it takes chunks from **eight rows** for four-tap convolution and 128-wide key and value heads. It processes convolution in blocks of 32 rows, normalizes each query and key once and reuses the input buffer for gates. With at least 16 value heads, [the new recurrence](experiments.md#gateddeltanet-8-row-prefill-parallel-ple-copy-and-dropped-prefill-trials) handles eight value channels per SIMD group. Both versions preserve the row kernel's reduction order. Verification and rollback keep their saved inputs.

The two routes round differently, so the logits after a prompt depend slightly on where its chunks end. A reply that resumes a conversation can therefore differ from a fresh one at a near tie. Set `QUENCH_QWEN35_PREFILL=rows` to keep every prompt row on the row kernels, which give the same bits for any chunking, or `=matrix` to use the matrix units on any GPU. Restart checkpoints from one route are not read by the other. `make qwen35-prefill-accuracy QWEN35_MODEL=DIR` holds the matrix route to the row kernels on a real checkpoint.

#### Qwen3.5 decode kernels

Decode steps and copied-draft verification use [`src/step_ops.metal`](../src/step_ops.metal) on every supported GPU. The small operations of a step (norms, SiLU gates, the short convolution, residual adds and output gates) run inside the projections beside them, and attention scores all query heads of a key/value head in one pass over its keys. This covers plain Qwen3.5 and Qwen3.8 checkpoints, Dust and Sabi-Noema. ACE loops and checkpoints with other head sizes keep the row kernels for every step. Quantized KV (`nvfp4`, `q8`, `k8v4`) uses its own attention kernels, so BF16 decodes faster after a long prompt.

These kernels round to BF16 less often than the row kernels, so a decoded ID's logits differ slightly from a prefill of the same IDs, which is a second way a resumed conversation can differ from a fresh one. A block of copied drafts gives each row the bits of a one-row step, so copies never change the output. Set `QUENCH_QWEN35_DECODE=rows` to decode on the row kernels. `make qwen35-decode-accuracy QWEN35_MODEL=DIR` holds the decode kernels to them on a real checkpoint and compares runs with and without copies.

#### Qwen3.8 27B with a DFlash2 draft

Qwen3.8 27B writes [1.8 times as fast](experiments.md#december-24-2026-a-dflash2-draft-for-qwen38-27b) with its draft model, and its replies stay the same:

```sh
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir ~/.quench/models/Qwen3.8-27B-DFlash2
quench serve Qwen3.8-27B-4bit
```

`quench serve` finds the draft by its shape. With `quench-server`, pass `--dflash DIR`, or `--alt-dflash NAME=DIR` for an alternate. The draft proposes up to seven tokens at once and the 27B checks them in one pass. When the draft is unsure of its first tokens, a plain step is cheaper and runs instead. [Copied drafts](copy-drafts.md) still go first when the reply repeats earlier text.

- The draft takes 1.7 GiB more memory: its projections are packed to 4 bits while loading, and it remembers the last 2,048 positions. Those are saved with a conversation when it is reused, parked or paused.
- `--dflash-max-rows` (2–8, default 8) limits the tokens checked in one pass, the pending one included.
- It needs BF16 KV, and only fits a model of the 27B's size. Models with a loop, such as Sabi-Noema, refuse it.
- Requests with images, restricted heads or hidden taps decode plainly.

#### Qwen3.5 weight formats

The [EXL3 text checkpoints](exl3.md) include dense Qwen3.5, Qwen3.8 and Qwen3.5 35B-A3B MoE. Dense models also load from BF16 files and the following MLX formats.

| Codes | Groups | Examples |
| --- | --- | --- |
| 3, 4, 5, 6 or 8 bits, one setting or per-matrix mixed | 32, 64 or 128 | `mlx-community/Qwen3.8-27B-4bit`, `lmstudio-community/Qwen3.8-27B-MLX-5bit`, `…-6bit`, `Jundot/Qwen3.8-27B-oQ4e-mtp`, `mlx-community/Qwen3.5-4B-OptiQ-4bit` |

GGUF files load too, from [a folder of their own](commands.md#where-models-are-found), with a type from IQ1_S to Q8_0 for each matrix:

| Published file | Weights in memory | Quench |
| --- | ---: | --- |
| [`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF), IQ3_S | 11.0 GiB | [Runs](experiments.md#december-25-2026-the-published-iq3_s-files-of-qwen38-27b-and-muse-glimmer), also with the DFlash2 draft. [About 31 tokens/s](experiments.md#december-25-2026-iq-codebooks-with-a-value-to-a-byte) without it, against 33 to 34 for the 4-bit MLX file |
| The same, IQ2_XS | 7.8 GiB, by its header | Not run |

[Four layers of the model](experiments.md#december-25-2026-qwen38-27b-from-gguf) in these types match FP32 as closely as the 4-bit MLX file does, which takes 14.1 GiB. Choose GGUF to save memory: it is slower, with a draft too. A GGUF model takes no images.

- **Checks.** Each matrix's width comes from the `quantization` block of `config.json` and must match the shapes of its codes, scales and biases. Dense 2D matrices accept 3, 4, 5, 6 or 8-bit codes in groups of 32, 64 or 128 (3D MoE expert banks refuse 3-bit). Quench refuses anything else and names the matrix: MXFP4, MXFP8, `lut4` and F16 scales.
- **Public files.** Of 69 checked by their settings and tensor headers on December 22, 2026, 63 passed before group-32 per-matrix support was added.
- **Kernels.** 3, 5 and 6-bit matrices have their own row, step and prefill kernels in the same files as the 4 and 8-bit ones. Gate and up projections of different widths or group sizes run as two projections instead of one.
- **MTP heads** in these files are not loaded, and `quench check` leaves them out.

No published 5-bit, 6-bit or mixed file has been run, because none was downloaded. [The results](experiments.md#december-23-2026-mlx-files-with-other-widths-for-qwen35) are from copies of 4-bit files in those formats. They match FP32 as closely as the 4-bit file does.

#### Qwen3.5 conversation reuse

`src/conversation_park.c` keeps the IDs the device holds (the prompt and every output ID fed back) and a mark: each GatedDeltaNet visit's conv window and recurrent state, the logits and the greedy ID at the end of the last prompt. Attention caches are position indexed, so resuming at the prompt restores only the mark and overwrites the later rows.

| Next input | Where computation resumes |
| --- | --- |
| Starts with the whole live sequence | After the last ID consumed (`live`). Nothing is copied. |
| Equals the last prompt | The mark, with its logits and greedy ID (`exact`). Sampling redraws from the saved logits. |
| Leaves the live sequence inside the reply (an edited reply) | The mark, then prefill of the rest (`snapshot`). |
| Leaves it inside the generation prompt (the next turn: history drops the empty thinking block) | The turn mark, taken where the reply starts (`snapshot`): the last `<|im_start|>` or `<|assistant|>` (GLM) token. The server finds it in the prompt IDs and passes it as `turn_mark`; prefill splits there, which gives the same IDs as one chunk. |
| Matches a parked conversation further | Restores it from host memory (`parked`), whole or at its mark, and parks the live one. |
| Leaves every held sequence inside its prompt, image requests, head restrictions | Full prefill. |

With `--park` and `--park-gib`, a request that shares nothing with the live conversation first copies it to host memory: the rolling state, the attention rows it filled and its marks: up to three times the rolling state (BF16 logits plus each linear-attention visit's conv window and F32 recurrent state) plus `2 × kv_heads × head_dim × 2` bytes per position for each full-attention visit. The oldest is dropped first. A prompt cancelled between chunks drops the live conversation; parked ones stay. `make conversation-park-test` (portable) checks the store with host buffers.

For a primary Qwen3.5 model, use `--kv-cache bf16` (or opt-in `--kv-cache nvfp4|q8|k8v4` for full-attention layers with `head_dim 256`, which turns copies off, or `--kv-profile FILE` for [measured Q8 selection](server.md#measured-kv-choice)). A server-wide `--kv-cache nvfp4` leaves Qwen3.5 alternates on BF16 unless named explicitly (`NAME=nvfp4`); a server-wide `q8` or `k8v4` applies to Qwen3.5 alternates as well. The loader accepts [BF16 and MLX affine weights](#qwen35-weight-formats). Embeddings, dense projections and restricted heads read codes directly in Metal. The kernels round each unpacked value to BF16 before multiplication. Per-head `A_log` decay vectors may be BF16 or F32. [Checkpoint validation](archive/adapter-qualification.md#qwen35-packed-decode) compares all logits and Metal allocation with a BF16 control for 0.8B and 4B Q4 models.

### Sandflow Dust 9B

[Sandflow/dust-research-v1-9b](https://huggingface.co/Sandflow/dust-research-v1-9b) produces Sand3D Python. The server returns the program as text and never executes it. The [Quench 3D Mac app](studio.md) can build it in a separate Blender process, preview it and save editable revisions. The publisher lists the weights under CC BY-NC 4.0.

Keep the checkpoint directory name `dust-research-v1-9b` so Quench selects the Sandflow prompt. The stock Qwen3.5 configuration alone cannot distinguish Dust. A Hugging Face Hub snapshot path or an exact `_name_or_path` of `Sandflow/dust-research-v1-9b` also works. Use the released BF16 `model.safetensors`, `config.json` and `tokenizer.json` directly. No conversion or index is needed. To register it alongside a primary, append `--alt-model dust-research-v1-9b --capacity dust-research-v1-9b=16384`.

```sh
curl -fsS http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dust-research-v1-9b","temperature":0,"max_tokens":15000,
       "messages":[{"role":"user","content":"A simple cylindrical drinking glass."}]}'
```

Send one description or one to four [inline image parts](server-lanes.md#image-input) with no caption. Quench inserts the fixed system message, the compact `parts` header with joints off and one placeholder per view. It composites transparency on white, fits images to a 32-pixel grid within 512² pixels and uses Core Graphics interpolation. For `flat` CAD, joints or dimensions, supply the exact compact [model-card header](https://huggingface.co/Sandflow/dust-research-v1-9b#prompt) followed by a blank line before the description, or as a text part before the views. The matching system message is optional. Thinking, tools and history are unsupported.

The BF16 checkpoint at `a27c8b9172695616e3bfe398a56b00e039ae946d` has SHA-256 `b00c7eb94d175913ac5e5286403304132746205acff8d0481c0edb1c3d66f682` for the weights. Run `make dust-chat-test` for the manifest and prompt IDs. In an approved GPU window run `sh tests/qwen35_gpu_guard.sh python3.15 tests/dust_server_test.py "$HOME/models/dust-research-v1-9b" photo-guitar.png` using the published sample. The M5 Max smoke test produced Sand3D prefixes for a cup and a guitar in 64 greedy tokens each. It did not validate complete programs or geometry.

### Discover chat checkpoints on disk

Add `--models-dir "$HOME/models"` to the server command, keeping a primary model. Drop a complete [supported chat checkpoint](runtime.md#running-a-model) into `~/models/NAME` or `~/models/PUBLISHER/NAME`. Its ID is `NAME`. No restart is needed. To preview the list without opening an engine, use the same arguments with `--plan` and look for `"role": "discovered"`.

- Only use a trusted local directory. Anyone who can add a checkpoint can make it available to server clients. Stage downloads in a hidden directory and rename it into place when finished. Switch away before moving or replacing an active checkpoint. Never overwrite mapped weights in place.
- Use ordinary folders and files. Quench skips hidden folders, symlinked checkpoints and shards, incomplete or unsupported layouts, ACE loop sidecars. When two folders have the same name, it offers the one directly in the folder before one under a publisher, then the first publisher in alphabetical order, and logs the one it left out. If the offered copy is removed, the other takes over. Explicit registrations win by both ID and directory. Use `--alt-model` for aliases, external drafters or custom cache settings. A Gemma 4 model uses the [draft in its `companions` folder](google-models.md#draft-model) without that, where `quench serve` would.
- Catalog reads and requests for a non-pinned ID check for changes on disk. Quench checks the family, checkpoint headers, memory plan and chat tokenizer, caching the results until files change. A discovered model uses BF16 KV and the family's default context and must fit the machine's memory budget. The plan cannot guarantee a successful engine load. Other resident lanes can still affect admission.
- `GET /v1/models` marks these entries with `quench.discovered`. Discovery does not switch models. Selecting an ID for chat or loading uses the normal queue. With `--models-dir`, unknown names return 404 so a stale picker cannot silently route to the active model. Removing a directory withdraws the entry on refresh.

For automatic updates in OpenCode, [configure its provider once](server.md#pointing-a-client-at-it).

### Selecting a model

For example, add `--alt-model inkling="$HOME/models/lmstudio-community/Inkling-2-Mini-MLX-4bit"` to the startup command. Send `"model": "inkling"` or `"model": "quench/inkling"` to select it. Use the primary ID to switch back.

To try [Swift Qwen4](swift-qwen4.md) as an alternate, add `--alt-model swift=Swift-Qwen4-35B-A3B-oQ4e-mtp`. It uses MTP by default. Add `--alt-dflash swift=Qwen4-35B-A3B-Dflash2` to try the external drafter instead. With that flag, `--dflash-max-rows swift=4` limits Swift alone. The model catalog reports `quench.dflash_max_rows` for configured DFlash2 entries. The service loads one checkpoint at a time.

An omitted chat model uses the active model. By default an unknown name does too, and the response can echo the submitted name. With `--strict-model` or `--models-dir` an explicit unknown, empty or non-string name returns HTTP 404 (`model_not_found`). Registered IDs must be unique. Matching is case-sensitive.

A model picker can start the switch while the user writes. For the example above, send the following when the user selects Inkling.

```sh
curl -fsS http://127.0.0.1:8090/v1/models/load \
  -H 'Content-Type: application/json' -d '{"model":"inkling"}'
```

This Quench extension blocks until the switch finishes. The response includes the active catalog entry in `model`, a boolean `changed` and server-side `load_s` in seconds. Selecting the active ID again preserves the conversation cache. A different ID evicts it. Requests remain serial and another client can switch again, so include the intended model ID in the chat request too.

**Choosing the context.** Add `context_length` to open the model with another amount of context than the server was started with:

```sh
curl -fsS http://127.0.0.1:8090/v1/models/load \
  -H 'Content-Type: application/json' -d '{"model":"inkling","context_length":200000}'
```

It takes a number from 1,024 to the model's own maximum, `"max"` for the most that fits with room to spare, or `"auto"` to go back to the server's setting. `"max"` counts the [memory of other apps](memory-planning.md#longest-context), but never goes below the default. The catalog has what a settings page needs: `context_length` is the size in use, `quench.recommended_context` the one we suggest on this Mac, `quench.memory.max_capacity_fits` the most that fits with room to spare, `max_capacity_tight` the most that fits at all, and `quench.model_max_context` the model's maximum.

- The suggestion is the longest context that fits, up to a length that still reads in about two minutes on an M5 Max: 262,144 for Qwen4, 131,072 for Inkling-2 and Nemotron-H, and the default for the others. Before the M5 it is never above the default.
- Any size up to what fits is accepted. One above the suggestion adds a `warning` to the reply. More context than the model has now is refused when it does not fit beside the memory that other apps hold at that moment (503, `insufficient_memory`). `--allow-overcommit` turns that off.
- A changed size opens the model again, which drops its cached conversations. The same size changes nothing.
- The choice belongs to the model, not to one client. It holds for every client and through model switches until the server restarts.
- A size past the model's maximum returns 400 and one that does not fit 503. Both leave the model as it was.

A client that wants less context than the model has can compact its conversations earlier, without a load.

`model` must be a nonempty string, and only `context_length` may appear beside it. Malformed bodies return 400. Unknown IDs always return 404, even with chat fallback enabled. A load failure returns 500. A model whose [memory plan](server.md#memory-planning) does not fit returns 503 (`insufficient_memory`) and leaves the active model loaded; a chat request naming it gets the same error. [Switch measurements](archive/adapter-qualification.md#explicit-model-selection) include both the load and the following request.

The server logs close and open times during replacement. The first successful completion after open also logs how much setup time went to binding and prewarming. These setup times precede generation.

Each catalog entry has a `quench` object with `architecture`, `capabilities`, `active` and `kv_cache` (plus `kv_retrieval_tokens` when qualified by `--kv-profile`). Capabilities describe adapter support, except that `int8_prefill` is listed only on an M5 or newer, which its kernels need. Quench 0.5.0 lists it on every Mac. Only the active entry includes `draft_mode` and `prefill`, which report the loaded configuration. `prefill` is the [prompt precision](int8-prefill.md) in use, `bf16` or `int8`. For example, an Inkling adapter can support DSpark without a sidecar installed. `structured_outputs` means that the model takes the fields under [structured replies](#structured-replies).

Only the primary loads at startup. On a switch the server checks the new model's memory plan, opens the new tokenizer, closes the old engine and loads the new one. This loses resident and parked conversations. If engine loading fails it attempts to reopen the previous model and returns HTTP 500. The switch log separates tokenizer load or cache hit from engine replacement. `--cache-tokenizers` trades host memory for faster return visits. It never retains a second engine. A catalog entry alone does not guarantee a successful load.

### Messages and replies

Qwen4 request fields include `messages` (system, developer, user, assistant and tool roles, with [inline images](server-lanes.md#image-input) supported in user messages), `tools`, `tool_choice`, `parallel_tool_calls` and `response_format` ([structured replies](#structured-replies)), `max_tokens` / `max_completion_tokens`, `stop` (up to four strings, applied to the content), `reasoning_effort` (`none`/`off`, `minimal`/`low`, `medium`/`high`, `xhigh`/`max`), `enable_thinking`, [`reasoning_budget`](#experimental-qwen4-reasoning-budgets) and `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`, `preserve_thinking`). Qwen4 keeps earlier reasoning and uses high effort by default. See [thinking options](#thinking-options) for how launch settings and request fields interact.

Use a positive integer for either output limit. When both are present, `max_completion_tokens` wins. Omit the limits to use the remaining context. A request with `n` must ask for exactly one choice. Use a boolean for `stream` and integers for `seed` and `top_k`. Both `0` and `-1` disable top-k filtering. The server checks these options, sampling ranges and stop strings before switching to a requested model. Invalid values return HTTP 400.

A stop can be a nonempty string or a list of up to four nonempty strings without null bytes. An empty list or `null` disables matching. The first completed match ends content in both streaming and ordinary responses. If multiple strings end at the same byte, the longest wins. The matched text is omitted. Completion usage counts through the token that completed the stop, excluding later tokens in the same speculative block.

Responses carry `reasoning_content` (as oMLX sends it), `content`, `tool_calls` and `usage`, whose `prompt_tokens_details.cached_tokens` counts the prompt positions reused from earlier state. `usage.completion_tokens_details.reasoning_tokens` counts generated payload IDs inside reasoning, including truncated reasoning. Channel markers, end tokens, answers and tool calls are excluded. These IDs already count toward `completion_tokens`. `finish_reason` is `tool_calls`, `stop` (an end token or stop string) or `length`.

For Qwen4, each tool call is sent whole when its closing tag arrives, with arguments typed by the tool's JSON schema as the checkpoint's `qwen4_detector.py` types them: a string parameter stays a string even when it looks like JSON. Text after the first tool call is dropped, as the detector drops it.

### System messages inside a conversation

This applies to `/v1/messages`, and to later `system` and `developer` messages on [`/v1/responses`](#responses-api).

On `/v1/messages`, `messages` can hold `{"role": "system"}` entries, as the [Messages API](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages) defines them: instructions from the operator that hold from their place on. Claude Code sends one after your first message. Such a message must come right after a `user` message, and be the last message or come before an `assistant` message. Anywhere else gets a 400 that names it. So does content of an unknown type.

Where it goes depends on the model's chat format ([`src/chat_late_system.c`](../src/chat_late_system.c)):

| Model | Place in the prompt |
|---|---|
| Qwen4, Inkling-2, Muse Glimmer, Nemotron-H, Dory2.0, LFM3, Gemma 4 | A system turn where the message stands |
| Qwen3, Llama 3 | The same, if the checkpoint's own template allows it. Qwen's and Meta's do |
| Mistral 5 NemoChonk | A system turn after a user message, and as below after a tool result or an answer |
| Qwen3.5, Qwen3.8 and templates that refuse, drop or move it | At the end of the user turn before it, inside `<system-reminder>` tags. After a tool result or an answer it gets a user turn of its own |

The last row is what the API documentation advises for models without this role. No text is lost, but the model reads it as part of a user turn, so it has no more authority than the user.

| Field | Effect |
|---|---|
| `clear_at: "next_user_message"` | The message counts until a later `user` message follows, including one that holds only tool results |
| `output_config.effort` | Changes the effort. `content` can be `[]`, and then the message can stand anywhere |
| `tool_addition`, `tool_removal` blocks | Add or remove a tool that `tools` declares, named by a `tool_reference`. Other kinds of `tool` get a 400 |

A tool with `defer_loading: true` stays out of the prompt until a `tool_addition` block, or a `tool_reference` block in a tool result, names it. Tools are listed at the start of the prompt, so after a change the model reads the whole prompt again.

### Thinking options

`/v1/models`, `/v1/models/:id` and `/v1/opencode/models` report each model's
supported efforts and effective default in the OpenRouter `reasoning` format.
For example, this excerpt shows Qwen4 on a server started with the
[Lean profile](commands.md#reasoning-defaults).

```json
{
  "reasoning": {
    "mandatory": false, "default_enabled": true,
    "supported_efforts": ["xhigh", "high", "low", "none"], "default_effort": "low"
  }
}
```

On `/v1/models` and `/v1/models/:id`, `quench.thinking.default` also reports
`low` in this example. `quench.reasoning_budget` is `32`. That field appears
only when the launch profile sets a numeric target for this model.

To keep both defaults, omit `reasoning_effort` and `enable_thinking` at the
top level and inside `chat_template_kwargs`, and omit the top-level
`reasoning_budget`. Any one of these controls replaces the entire launch
profile. Setting `preserve_thinking` alone keeps the profile. The same
override rule applies to `reasoning.effort` on
[Responses](#responses-api) and `thinking` or `output_config.effort` on
[Messages](#thinking-and-effort-on-v1messages).

On Qwen4, you can set **both** effort and a numeric target in one
`/v1/chat/completions` request. Include both fields at the top level,
alongside `messages`.

```json
{
  "reasoning_effort": "low",
  "reasoning_budget": 1024
}
```

For example, with [`--reasoning-budget 1024`](commands.md#reasoning-defaults)
at launch, these requests give the following settings.

| Request controls | Qwen4 effort | Reasoning token target |
| --- | --- | --- |
| Omit all three controls | Low | 1,024 |
| `"reasoning_effort": "low"` alone | Low | None |
| `"reasoning_budget": 1024` alone | High | 1,024 |
| Both fields as above | Low | 1,024 |

The last verification block can take reasoning a few tokens past the target.
Check [`usage.quench_reasoning`](#experimental-qwen4-reasoning-budgets) for
the target and whether it ended reasoning. The total output limit still applies.

The next table shows native defaults without a launch profile.

| Model | Thinking | `supported_efforts` | `default_effort` |
|---|---|---|---|
| Qwen4 | Levels | `xhigh`, `high`, `low`, `none` | `high` |
| Qwen4-Exp | Levels | `xhigh`, `high`, `low`, `none` | `high` |
| Inkling-2 | Levels | `xhigh`, `high`, `medium`, `low`, `minimal`, `none` | `high` |
| Qwen3.8, Sabi-Noema 1.5 | Levels | `xhigh`, `medium`, `low`, `none` | `xhigh` |
| Muse Glimmer 1.5 | Levels | `xhigh`, `high`, `medium`, `low` | `xhigh` |
| Mistral 5 NemoChonk | Levels | `max`, `high`, `low` | `high` |
| Nemotron-H, Cascade 3 | On or off | `high`, `none` | `high` |
| Dory2.0 | On or off | `high`, `none` | `high` |
| LFM3 | On or off | `high`, `none` | `high` |
| Qwen3 | On or off | `high`, `none` | `high` |
| GLM-4.7-Flash | On or off | `high`, `none` | `high` |
| GPT-OSS | Levels | `high`, `medium`, `low` | `medium` |
| Qwen3.5 4B, Ornith-1.5 | On or off | `high`, `none` | `high` |
| Qwen3.5 0.8B | On or off | `high`, `none` | `none` |
| Gemma 4 | On or off | `high`, `none` | `none` |
| Mistral Small 4 | On or off | `high`, `none` | `none` |
| DeepSeek-R1-0528-Qwen3 | Always on | | |
| Llama 3, Dust | None | | |

- Each listed effort has its own prompt. `make thinking-options-test` checks the native options in [`src/chat_thinking.c`](../src/chat_thinking.c) and this table against the prompts.
- A model that only turns thinking on or off lists `high` and `none`.
- For your own client, `quench.thinking` in `/v1/models` has the same four fields for every chat model, for example `{"kind": "switch", "efforts": ["high", "none"], "default": "high", "can_disable": true}`. `kind` is `levels`, `switch`, `always` or `never`. `efforts` lists what to send as `reasoning_effort` and is empty when there is nothing to choose, and `default` is then `null`. Show a switch as on and off, and send `high` and `none`.
- `mandatory` is true for a model that can't stop thinking. `reasoning_effort: "none"` and `enable_thinking: false` then get a 400.
- A model that always thinks and has nothing to set has an empty `supported_efforts` and no `default_effort`. A model that never thinks has no `reasoning` at all.
- For Qwen3.5 the default, and for Qwen3, DeepSeek and Llama all the options, come from the checkpoint's own chat template, so another release can differ from the table.

`reasoning_effort` takes `none` (or `off`), `minimal`, `low`, `medium`, `high`, `xhigh` and `max` with every model, because clients send one without knowing the model. An effort that the model doesn't list becomes the next higher one it has, or its highest. `max` and `xhigh` are the same. A model that never thinks accepts every effort and ignores it. `enable_thinking: true` without an effort uses the model's native default, or `high` where the native default is off and thinking is available.

### Thinking and effort on `/v1/messages`

| Field | Effect |
|---|---|
| `thinking.type: "adaptive"` | Thinking is on, and the model decides how long |
| `thinking.type: "enabled"` | Thinking is on. `budget_tokens` limits it on Qwen4 and is ignored by other models. An explicit `reasoning_budget` on `/v1/chat/completions` still gets a 400 there |
| `thinking.type: "disabled"` | Thinking is off, and the effort is ignored. A model that [always thinks](#thinking-options) answers with a 400 |
| `output_config.effort` | `low`, `medium`, `high`, `xhigh` or `max`, used as `reasoning_effort`. A model with fewer levels uses a near one |

Quench returns the full thinking text whatever `thinking.display` says, without a signature. Send it back unchanged: with some models it is part of the next prompt. `context_management` is ignored, so nothing is cleared from the history.

### Tools, usage and other fields on `/v1/messages`

- **Tools.** A tool has no `type` or the type `custom`. `web_search_*`, which Claude Code offers, is left out because there is no search here. Any other type gets a 400 that names it.
- **Failed tools.** Set [`is_error` to `true`](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) on a failed `tool_result`. Quench puts `[Tool error]` on its own line inside that call's result, before any text. A failed search can name a deferred tool without loading it. Omit the flag or send `false` for success. Both Messages routes reject a non-boolean flag with a 400. [Examples and results](experiments.md#failed-tool-results).
- **Usage.** `input_tokens` leaves out the part of the prompt that was cached, which `cache_read_input_tokens` counts. In a stream, `message_start` gives the whole prompt as `input_tokens`, and the final `message_delta` the split.
- **Other fields.** Unknown top-level fields are ignored. The log names them once each time the set changes.

### Responses API

`POST /v1/responses` covers what the Codex CLI 0.179 sends ([setup](server.md#codex)). Other clients can use the same part. A field, item or tool that isn't listed here gets a 400 that names it.

| Field | Support |
|---|---|
| `input` | A string, or an array of the items below |
| `instructions` | Goes before the first message |
| `tools` | `function`, with optional `strict`. Functions in a `namespace` reach the model as `NAMESPACE__NAME`, and calls come back with `namespace` and `name` apart. `web_search` is accepted because Codex always sends it, but the model isn't shown it and nothing is searched |
| `tool_choice`, `parallel_tool_calls`, `text.format`, `quench_schema_prompt` | As in [structured replies](#structured-replies). `text.format` is `response_format` with the schema one level higher |
| `reasoning` | `effort` as `reasoning_effort`. `summary` is accepted, but no summary is written: you get the reasoning itself. `context` can be `auto` or `all_turns` |
| `text.verbosity` | Only `medium` |
| `include` | Only `reasoning.encrypted_content` |
| `max_output_tokens`, `temperature`, `top_p`, `stream` | As in chat completions |
| `store` | Only `false`, which is also the default here. There is no `previous_response_id`, so send the whole conversation |
| `truncation` | Only `disabled` |
| `metadata`, `client_metadata`, `user`, `safety_identifier`, `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`, `service_tier`, `stream_options` | Accepted without effect on the reply. `user` tells clients apart in the [request queue](server.md#request-queue) |

| Input item | Content |
|---|---|
| `message` | `input_text` for `user`, `system` and `developer`, `output_text` and `refusal` for `assistant`. A `user` message can hold `input_image` with a `data:` URL, if the model takes images |
| `reasoning` | Its `content`, or an `encrypted_content` that Quench wrote |
| `function_call` | `call_id`, `name`, `namespace`, `arguments` |
| `function_call_output` | Text, or an array of `input_text` and `input_image`. Images go into a user message after the tool results, because chat formats take them only there |

- **Output.** The reply holds `reasoning`, `message` and `function_call` items. A stream sends the published events for them and ends with `response.completed`, `response.incomplete` when `max_output_tokens` or the context ran out, or `response.failed`. There is no `[DONE]`.
- **Reasoning isn't encrypted.** With `include`, `encrypted_content` holds the reasoning as plain text after `quench-reasoning:`. Codex sends back only that field, and some models need their earlier reasoning in the prompt. Reasoning from another service can't be read and gets a 400, so start a new thread when you switch a client to Quench.
- **Prompt reuse.** When you send the output items back unchanged, the next prompt starts with the same tokens and only the new part is read.

### Structured replies

A request can fix the form of its reply. The server then rules out every token that would break it, in all chat families and with any kind of drafting. Reasoning stays free.

| Field | Value | The reply |
| --- | --- | --- |
| `response_format` | `{"type": "json_schema", "json_schema": {"name": …, "schema": …}}` | JSON that follows the schema |
| | `{"type": "json_object"}` | Any JSON object |
| | `{"type": "text"}` or absent | Free |
| `tool_choice` | `"required"` | One or more tool calls and no text |
| | `{"type": "function", "function": {"name": …}}` | One call of that function |
| | `"auto"` or absent | Text or tool calls, as the model decides |
| | `"none"` | Text; the model isn't shown the tools |
| `parallel_tool_calls` | `false` | At most one tool call |

A function with `"strict": true` gets arguments that follow its `parameters`. So does every other function in a request that uses one of the fields above, as far as its schema is supported.

`/v1/messages` takes the same requests as `tool_choice` `any` and `tool`, `disable_parallel_tool_use`, `strict` on a tool and `output_config.format`.

- **Limits.** A reply cut off by `max_tokens` has `finish_reason` `length` and its JSON is incomplete.
- **After a lookup.** When the answer must use the results already returned, close the tools for that turn with `"tool_choice":{"type":"none"}` on Messages or `"tool_choice":"none"` on chat completions. A response schema alone still allows a [further call](experiments.md#choosing-a-value-after-two-calls).
- **Field meanings.** By default the model sees only what you put in the conversation. The grammar can enforce valid JSON even when the model [doesn't know what to extract](experiments.md#december-22-2026-replies-held-to-a-json-schema-or-a-tool-call). Set `"quench_schema_prompt": true` at the top level to append the compact schema, including descriptions, to the last user message for this reply. Leave it off if your message already explains the fields. The extra text counts toward the context limit and [can hurt accuracy when the message is already explicit](experiments.md#showing-the-reply-schema-to-the-model). Use trusted descriptions, since the model can follow instructions in them.
- **Where it works.** The option needs a user message and a JSON Schema in `response_format` for chat completions, `text.format` for Responses or `output_config.format` for Messages. A forced tool call or a plain `json_object` format cannot use it. Messages token counts include the appended text. Recordings keep the original user content and the option so that replay shows the schema once.
- **Fields that used to be ignored.** Up to 0.2.0 the server ignored `parallel_tool_calls`, `strict` on a function, and on `/v1/messages` `output_config.format`, `strict` and `disable_parallel_tool_use`. It now follows them, and `strict` or a format with an unsupported schema gets the error below. Tools without `strict` are never refused for their schema.
- **Llama 3 with tools.** Llama writes a call as plain JSON, so a request that uses one of these fields gets a call whenever the reply starts with `{`. With `response_format` as well, both JSON and calls are possible, and the JSON never has a `name` next to `parameters` or `arguments`. A schema that requires both is refused, unless `tool_choice` is `none`.
- **Speed.** Qwen4 wrote the same JSON within 3% of its normal speed.
- **Errors.** A request the server cannot honour gets HTTP 400 before it queues. The error's `param` names the field, and the message gives the place in the schema, such as `response_format: "not" is not supported (at #/properties/b)`.

#### Supported JSON Schema

| Values | Keywords |
| --- | --- |
| All | `type` (also a list), `enum`, `const`, `anyOf`, `oneOf` when its options cannot overlap, `allOf` with one entry, `$ref` within the schema (`#/...`), also recursive, but not inside a nested schema with its own `$id` |
| Objects | `properties`, `required`, `additionalProperties` |
| Lists | `items`, `prefixItems`, `additionalItems`, `minItems`, `maxItems` |
| Strings | `minLength`, `maxLength`, `pattern`, `format` (`date`, `time`, `date-time`, `duration`, `email`, `hostname`, `ipv4`, `ipv6`, `uuid`) |
| Numbers | `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` |

These are refused: `not`, `if`, `patternProperties`, `propertyNames`, `minProperties`, `maxProperties`, `dependentRequired`, `dependentSchemas`, `unevaluatedProperties`, `unevaluatedItems`, `contains`, `uniqueItems`, `multipleOf` (other than 1 for integers), an `allOf` with several entries, and `pattern` together with `format` or a length. So are bounds beyond ±9,007,199,254,740,991 and string lengths above 65,536. For tool arguments that a family writes outside JSON quotes (Qwen4, Qwen3.5, Nemotron-H, LFM3 and Muse Glimmer), the length limit is lower. There an argument that can be a string or something else is refused if the other type has limits, because `12` could be either. Patterns cannot use look-around, back-references, `\b`, `\p` or an inner `^` or `$`, and one that takes too many steps to compile is refused. Gemma 4 also refuses lists and objects inside an `enum`. With `"strict": false` in `json_schema`, the server ignores these keywords instead. Annotations such as `title` and `description` never restrict the allowed tokens.

For a strict `oneOf`, Quench must be able to tell the branches apart.
It checks for separate types, [disjoint sets of fixed values](experiments.md#choices-of-fixed-values)
and [different required tags](experiments.md#large-tagged-choices).
For example, `{"oneOf":[{"const":"red"},{"enum":["blue","green"]}]}`
works. Two branches listing `1` and `1.0` overlap. Use `anyOf` when the
same value may satisfy more than one branch.

Some valid JSON is never written:

- Members come in the order the schema lists them. Other names appear only where `additionalProperties` allows them, or where the schema lists none.
- Integers have at most 16 digits.
- A `hostname` has up to three labels of any allowed length, or up to ten of 24 characters.
- In the families named above that write tool arguments outside JSON quotes, a string from `enum` or `const` cannot contain a carriage return. If no other value is left, the schema is refused.

### Experimental OpenCode tool descriptions

Qwen4 and [Muse Glimmer](muse-glimmer.md#opencode-replay) accept `"quench_compact_tools": true` per chat request. Set `--compact-opencode-tools` for the server default and send `false` to opt out. Keep this setting consistent within a session. Tool definitions occur early in the prefix, so changing them can invalidate most cached work.

Quench checks tool names, description lengths and fingerprints against three English descriptions from OpenCode on macOS (2.5.1 for Qwen4 and 2.6.3 for Muse Glimmer). It shortens the descriptions of question, subagent and execute when they match. Tool order, parameter schemas, other descriptions, system instructions, messages and tool outputs stay intact. The model sees different instructions and can choose different actions. This option is independent of reasoning budgets.

For a local first-turn capture with one system message and one text user message, build `make build/chat_cli` and run `python3.15 tests/opencode_cost.py MODEL_DIR REQUEST.json [PEER.json]`. Use private fixture requests and keep them out of Git. Counts use the selected model’s renderer and requested effort, removing sections in order. The shared token prefix is an upper bound on possible reuse. Check actual hits in `usage.prompt_tokens_details.cached_tokens`.

On December 12, 2026 an isolated OpenCode 2.5.1 request with 12 tools and 88 skills took 19,554 tokens with the stock catalog. A copy of the local quench-context plugin reduced it to 7,709. The plugin shortens skills and adds other guidance. Compact descriptions reduced that to 7,269.

| Component | Plugin | Plugin plus compact tools |
| --- | ---: | ---: |
| Function descriptions | 1,302 | 862 |
| Tool schemas and template | 2,013 | 2,013 |
| Skill catalog | 1,518 | 1,518 |
| Environment | 123 | 123 |
| Code Mode | 748 | 748 |
| Remaining system instructions | 1,920 | 1,920 |
| User and framing | 85 | 85 |

An earlier variant also shortened edit, read and shell. It saved 679 tokens but failed the required initial build step in the repair exercise. The narrower version saves 440 tokens and retains all three original coding tool descriptions.

### Experimental stable tool context

On by default. It helps clients that vary their tool order or read the same large file twice in a row. [OpenCode sessions](experiments.md#file-reads-with-a-changing-catalog) did neither and gained nothing. The option changes what the model sees and can affect its choices. Launch with `--no-stable-tool-context` for the checkpoint's original prompt. For a catalog consisting entirely of functions with distinct, nonempty names, Quench orders definitions by name (UTF-8 bytes) and normalizes CRLF to LF in function descriptions. It preserves other whitespace and parameter order. Other catalog shapes keep their original order.

On `/v1/chat/completions`, later identical full reads in the same request become `[Unchanged since the earlier full read of this file.]`. The first copy stays in place. Quench compares each result to the latest full read of that path, so a file changing and then reverting still shows all three versions.

- Each assistant call must stand alone and be followed by its tool result with a matching ID. Parallel calls, reused IDs or unmatched results disable replacement for the history.
- The function must be `read` or `read_file` with only a nonempty `path`, `filePath` or `file_path`. The function and arguments must match exactly, including the spelling of a JSON argument string.
- Results must be identical plain strings of at least 4,096 UTF-8 bytes. Errors, partial reads, unknown result metadata and other tool operations such as edits end reuse. Quench leaves common leading error labels like `Error:` and `[Tool error]` intact. Report failures explicitly with `is_error: true` or an error status so other diagnostic text is also preserved.

Quench keeps no read index across requests. The tool parser and `--record` still receive the original catalog and results. On a server with the option enabled, send `"quench_compact_reads": false` to keep repeated reads in a Chat Completions request while still sorting the catalog. Messages and Responses always keep repeated reads because their adapters may flatten structured results. With the option enabled, the recorder adds this opt-out to converted requests so replaying them as Chat Completions preserves those results.

On [four reads with a changing catalog](experiments.md#file-reads-with-a-changing-catalog), Qwen3.5 4B saw 6,055 uncached prompt tokens with this option against 28,744 on the baseline. It reported the changed file correctly in both orders. The test combined sorting and read compaction.

### Experimental early prefix checkpoint

[Glimmer](muse-glimmer.md#conversation-reuse) can also use this option. It
checkpoints a complete chunk at or before position 12,288 in a cold prompt.
It shares the per-model parking budget with displaced conversations.
Use `--park-gib Muse-Glimmer-1.5-30B-INT4=2` to allow up to 2 GiB for these
snapshots. Quench keeps on generating if there is no room for one.

For a trusted single-user installation only, [Glimmer restart
checkpoints](muse-glimmer.md#restart-checkpoints) can also keep aligned
cold prefixes across reloads. This requires both disk options, early
marks, reuse and host parking. It writes unencrypted prompt data. The
default uses memory only.

For Qwen4, `--early-prefix-mark` requires reuse and host parking. Regular
checkpoints are 8,192 tokens apart. A checkpoint takes a save slot and can
add prefill work. It helps when a later request shares the saved prefix.

For greedy DFlash2 with BF16 KV and in-memory parking, the engine saves
the last full chunk before the prompt ends. Intermediate checkpoints
keep the draft state without computing a next token. A continuation
normally rereads the partial chunk and any generated reply. Exact
retries can use the whole prompt.

On the fast affine path with Q8 mixer projections and 2,048-token chunks,
a resident prompt past 4,096 tokens can also supply part of a chunk.
The prompt must have used a single reduction over all input columns,
the extension must reach the next chunk boundary and both pieces need
at least 256 rows. The engine finishes the chunk with the same reduction
and resumes regular chunks there. It never uses generated rows for this.
A parked conversation keeps untouched complete pages on the device until
a write overlaps them. They still count against the parking budget.

The checkpoint policy applies to chunks of at least 1,024 tokens dividing 8,192,
without explicit splits, a smaller short-prompt chunk in use or a
narrow-row threshold above the chunk size.

In other configurations, including sampling, the extra checkpoint is on
the first prefill of 4,097 through 8,191 tokens, at the last complete
chunk strictly before the end. The engine skips it on continuations,
explicit splits or a detected fork.

For a fresh isolated Qwen4 server on port 18296 with 2,048-token chunks and the option enabled, run `python3.15 tests/early_mark_test.py MODEL_ID` in an exclusive GPU window. For the two-file repair, use `python3.15 tests/opencode_repair_test.py MODEL_ID REQUEST.json original` or `compact` with a trusted local OpenCode fixture. Only its system message and tool catalog are reused. The harness checks the sequence of calls, restricts generated edits to a macro and arithmetic, and runs a fixed Clang build and test instead of executing generated commands.

On December 12, 2026 the 48 GiB M5 Max ran Qwen4 oQ4 at 131,072 context, NVFP4 KV, 2,048-token chunks and four-row DFlash2. The plugin-enabled requests shared 7,641 tokens when the user changed and 7,198 when the fixture directory changed. With original descriptions and one generated token, the new-question request went from zero reuse and 1.693 s to 6,144 reused and 0.491 s. Changing directories went from zero and 1.571 s to 6,144 and 0.471 s. Each is one local HTTP observation. The first cold request still pays for prefill. Three separate synthetic branches returned the expected distinct answers.

With the early checkpoint enabled throughout, four fresh greedy server runs replayed the captured system and 12 tools in original, compact, compact, original order. The two-file repair took 10.000, 6.358, 5.975 and 9.545 s respectively from first request through final report, including compilation. All four exposed the required compiler error, fixed the header, reproduced the logic failure and passed 65,537 inputs after the source edit. Each original run generated 590 reasoning tokens and each compact run 214. No reasoning target or loop closure triggered. The difference reflects changed model behavior on one scripted fixture. Cold first-token times overlapped. The run does not establish general quality or speed. Memory pressure stayed normal and no thermal warning was recorded.

### Experimental Qwen4 reasoning budgets

By default the server adds no reasoning target. On Qwen4, set
`reasoning_budget` in a Chat Completions request to override the
[launch profile](#thinking-options) for that request. Other models reject
this field with HTTP 400.

The request value `"auto"` selects a target by inspecting the request.
`--adaptive-reasoning` enables that classifier by default. The launch flag
[`--reasoning-budget auto`](commands.md#reasoning-defaults) selects a
profile by model, independent of the request text.

| Request value | Behavior |
| --- | --- |
| `"auto"` | Shorten selected routine first turns. Explicit thinking or effort controls, conversation history, multimodal input and unmatched requests leave the target unset. |
| `"steps"` | Add tool-step selection, file lookup guidance and earlier cycle detection to `"auto"`. Use `--step-reasoning` for this server default. |
| `"unlimited"` | Bypass the extra budget. Existing loop detection, context and output limits still apply. |
| integer 1–1048576 | Manually request a reasoning token target. This can end useful reasoning early. Thinking disabled stays disabled. |

The original `"auto"` policy uses the entire plain-text user request after any system or developer messages. It recognizes a few greetings and literal replies (16), addition of two numbers up to three digits each (32), and a single relative path in `Read file src/chat.c` form when a read tool with a path parameter is available (96). A tool result or previous assistant message excludes the request. Kernel reviews and general coding work keep their normal effort. This policy does not estimate task difficulty from prompt length.

With `"steps"`, the server matches the last tool result to one assistant call by ID. A simple file list from `glob` or `list` with a read tool available gets a 96-token target. A clean test summary such as `42 passed in 1.30s` gets 256 tokens after `run_tests`, or after a recognized test command like `pytest -q`. Only the whole result counts. A failed command, mixed log, missing ID, parallel calls or a source file leaves the target unset.

For a navigation step with only a plain `read(path)` tool, the server adds a short reminder after the listing to match the full path and extension and make a single call when the user asks for one file. It supplies no path and does not change the recorded request, rewrite the tool result or filter calls. The tool must have just one required string parameter named `path`. Strict functions, explicit `tool_choice`, `parallel_tool_calls` or `response_format`, and explicit effort or thinking options skip the reminder.

On a server launched with `--step-reasoning`, `"unlimited"` removes the cap and earlier cycle detection but keeps this reminder so both modes see the same prompt. For a comparison with the original checkpoint prompt, use `"unlimited"` without the launch flag. A request for `"steps"` opts in on either server. The reminder uses context and can shorten prefix reuse on the following request.

The rules above require a read-only catalog (`read`, `glob`, `grep`, `list`) or no tools for reporting. With mixed tools such as OpenCode's shell and editor, only a narrow first lookup gets a 96-token target (`step=lookup`). The user must name the file, the first assistant call must be a literal glob (`pages.c` or `**/pages.c`) or an exact shell command (`rg --files -g pages.c`), and the result must be one matching path. A `read` tool with a `path` parameter must be available. The next action is predicted, never forced. Multiple paths, source reads, later edits and test reports in mixed catalogs retain full reasoning.

Step mode also watches for 12 consecutive matching prose sentences with a cycle of one to four sentences, or three complete repetitions of a five to eight sentence passage. Each must have at least five words. Numbers, code punctuation and truncated lines reset the detector. A cycle ends reasoning at the next replaceable token even on an otherwise unrestricted step. The existing 40-sentence guard still applies. Explicit thinking and effort controls bypass both new features. The ordinary loop guard remains available. Inspect `usage.quench_reasoning.step` and `loop_closed` on steps requests without explicit effort controls.

When reasoning reaches its target, the next replaceable ID at the end of a verification block becomes the closing reasoning marker. A block can overshoot the target. The budget preserves a natural `</think>`, `<|im_end|>` or `<|endoftext|>` at that boundary. Answer text and tool arguments are outside the budget. The ordinary completion limit still counts everything, so a small `max_tokens` can still truncate a response. The request field itself leaves the native effort and sampling defaults alone.

On Chat Completions requests with a budget, inspect `usage.quench_reasoning.budget` (zero means no additional limit) and `usage.quench_reasoning.closed` (the budget caused a close). Streaming requires `stream_options.include_usage`. Read `usage.completion_tokens_details.reasoning_tokens` for the actual count.

For validation run `python3.15 tests/reasoning_server_test.py MODEL_ID` in an exclusive window against an isolated Qwen4 server on port 18296 with `--adaptive-reasoning`. The harness grades generated tool calls without executing them.

For step selection, run `python3.15 tests/step_reasoning_test.py MODEL_ID` in the same isolated setup. Append `--selection-only` to score the twelve file choices per mode independently of the preceding repair checks. The harness supplies tool history, checks read calls and evaluates generated integer expressions with a restricted interpreter. It never executes model-generated commands.

On December 12, 2026 the 48 GiB M5 Max ran the original suite with Qwen4 oQ4, NVFP4 KV and DFlash2 at four rows. Both adaptive and unrestricted modes passed 61/61 comparisons per mode, including repetitions. The five protected greedy cases matched reasoning and answer text across both orderings. The separate fixed 128-token control passed three of four exact checks. It returned 397 characters on the page-count task that asked for just `5`.

On the 36 additional sums, adaptive used 863 reasoning tokens versus 1,192 and took 5.321 versus 6.464 seconds summed over local HTTP calls, with balanced request order and a warm server. Only 15 of those 36 reached their target. This small synthetic comparison does not establish faster kernel development or general quality parity.

The same configuration with `--step-reasoning` passed the original auto and unrestricted checks again. In two synthetic workflows, both modes selected the right file and reported the correct passing count. The initial edits and retries after a simulated failure matched across modes and passed 65,537 page-count and 8,256 ring-buffer inputs per pass. Simple navigation and reporting used zero reasoning tokens in both modes.

**Earlier file selection result (December 12).** Across four modules and three seeds each at temperature 0.6, steps selected the exact C file in 10/12 probes and unrestricted in 8/12. Both missed the single-read requirement for pte at seed 53 and ring at seed 65. Steps used 557 reasoning tokens over 6.285 seconds versus 967 over 9.145 seconds unrestricted, summed over warm local HTTP requests with alternating order. Only four step requests reached the target. The harness requires 12/12 for steps and exits unsuccessfully on this run. The [December 29 BF16 run](experiments.md#qwen4-file-selection) passed the same gate with the file lookup reminder. Step reasoning remains experimental pending broader coding sessions.

For mixed tools, run `python3.15 tests/mixed_steps_test.py MODEL_ID` in the same isolated window with Clang available. The harness simulates file discovery and tool responses, restricts edits to unsigned arithmetic and compiles each repair against a fixed test program. Shell strings are checked against expected calls and never executed.

On December 12, 2026 both modes repaired page rounding and ring indexing over 65,537 inputs each. Total session time including builds was 4.118 s for steps and 3.993 s unrestricted, one pair per task in opposite order. Both used 187 reasoning tokens. A separate OpenCode 2.5.1 page repair with 12 tools passed the same compiled checks in both modes. A local proxy buffered responses, allowed only fixture glob, read and validated edit calls and returned them as events. Each mode used 716 reasoning tokens including 469 for editing. All measured mixed lookups used zero reasoning tokens. No speedup was demonstrated.


### Inkling-2-Loop

When testing reuse, fork a conversation, overwrite its suffix, then request the first branch again. [The branch regression](archive/engine-audit.md#inkling-branches) showed that a full cache hit could replay the wrong list. Inkling now drops snapshots beyond the fork before writing new global attention rows. A parked conversation keeps the snapshot taken at the end of its last prompt (when the budget admits it), so repeating that prompt, or re-rendering the reply differently (the chat template drops reasoning from history), restores the conversation at the prompt boundary. Before this, parking discarded the snapshots and HTTP switches reported 0 cached IDs, because a parked history only matched when the new prompt extended every ID it had generated.

Its logits [match mlx-vlm's](experiments.md#december-22-2026-inkling-2-against-mlx-vlm) within rounding. An NVFP4 cache loses more accuracy than BF16 does.

Inkling uses its own chat renderer and streamed tool parser. It distinguishes minimal, low, medium, high and extra-high effort. Its sampling defaults are temperature 1, top-p 1, top-k 0 and presence penalty 0. The server uses 1,024-row chunks, enables copied drafts and loads the DSpark draft (`mtp.safetensors` or a GGUF [companion](runtime.md#companions-of-inkling-2)) when available. Images go in user and tool messages, and each becomes a message of its own, as in the model's template. It supports prefix reuse and parking. DFlash2 is available on Qwen4, [Muse Glimmer 1.5](muse-glimmer.md#native-dflash-2), [LFM3](lfm3.md) and [Qwen3.8 27B](#qwen38-27b-with-a-dflash2-draft), not Inkling.

For Inkling, `enable_thinking: false` sets the template’s effort level to zero, which the model takes as a hint. In plain chat it can still reason before the answer. A [structured reply](#structured-replies) then starts without reasoning. A short `max_tokens` budget can run out during reasoning and leave `content` empty. Check `finish_reason` and allow more tokens if it is `length`.

### Nemotron-H

Nemotron 3.5 Lightning and Cascade-3 30B-A3B (MLX 4, 5, 6 or 8-bit weights) run today, and Bolt 74B-A9B and Super VL 120B-A12B (`nemotron_h_puzzle`/`nemotron_h_omni`, LatentMoE + `NVFP4` GGUF and [SSD expert paging](ssd-experts.md)) are wired and awaiting real-checkpoint GPU parity. The adapter uses Hugging Face ByteLevel BPE and its own C port of `chat_template.jinja`. It accepts text, streams reasoning and content, and uses XML function calls. Old reasoning is removed by default; set `chat_template_kwargs.truncate_history_thinking` to `false` to keep it. `enable_thinking: false` closes the thought in the prompt.

Nemotron defaults to greedy decoding. A positive temperature enables seeded
BF16 logit sampling on the CPU with `top_k`, `top_p`, `min_p` and
`presence_penalty`. The penalty applies to emitted IDs. There is no draft head;
[copied drafts](copy-drafts.md#hybrid-recurrent-adapters) (`copy_gram = 8`) are on
by default with BF16 KV and disabled under quantized KV (`nvfp4`, `q8`, `k8v4`).

With reuse enabled the engine keeps the live prefix through the penultimate
output ID. It snapshots recurrent state and logits at the prompt boundary,
so a retry can change sampling settings or the seed. Other conversations
can park in RAM with their used KV rows, recurrent state and snapshot.
Nemotron evicts the oldest entry at the configured count (up to 16) or byte
limit. Earlier forks without a matching prompt snapshot recompute from zero.

### Mistral 5 NemoChonk

The converted [NemoChonk](nemochonk.md#chat-server) checkpoint (`tools/nemochonk_convert.py`), the published oQ4e MLX export, and the [IQ2_S GGUF file](nemochonk.md#gguf-files) run as primary or alternate models (for example `--alt-model ~/.quench/models/NemoChonk-95B-A7B-KS33mg-quench`). Converted KS-33mg [plans 34.03 GiB](nemochonk.md#memory-plan-srcplan_mistral5c) at the default 65,536 positions with copied drafts ("tight" on the 48 GiB M5 Max), and models that exceed memory can [read experts from the SSD](ssd-experts.md). NemoChonk uses BF16 KV whatever `--kv-cache` says.

- **Requests.** System, multi-turn, tools and streaming work as for other families, with the Mistral v15 format checked against mistral-common. The model always reasons. It has [three efforts](#thinking-options): low, high and max, with high as the default. `"none"` and `enable_thinking: false` get 400. Earlier reasoning is always rendered, and `preserve_thinking` is ignored.
- **Limits.**
  - [Prefix reuse](nemochonk.md#prefix-reuse) keeps the active conversation and its last prompt. Repeating a prompt reuses all its IDs. A continuation, including the next turn, resumes at the end of the last prompt and replays the previous reply as prefill, so its reply equals a fresh request's; `cached_tokens` counts only the prompt. An earlier edit or a model switch starts a fresh prefill. With `--park`, a conversation another request would overwrite moves to host memory and comes back at its prompt when its IDs return ([parking](nemochonk.md#parking)). Pass `--no-reuse` to turn this off.
  - Copied drafts are on by default. `--nemo-mtp` drafts with the model's [MTP head](nemochonk.md#mtp-drafts) instead. The IQ2_S GGUF file takes both that head and inline images from [companion files](nemochonk.md#gguf-companions). Converted and MLX checkpoints have the head and take no images.
  - [Sampling](nemochonk.md#host-sampling) (default temperature 0.7, top-p 0.95) runs on the host. The updated sampler decoded at 81.7 IDs/s in a 20-ID prompt smoke test. Greedy (`"temperature": 0`) decodes at 84–89 IDs/s on short prompts and 63–66 IDs/s at 2,048–8,192 positions.
- **Qwen3-TTS.** While NemoChonk is active, `qwen3-tts` speech requests get 503 because speech needs 4.26 GiB and the model leaves less than that available. Supertonic and Qwen3-ASR are unaffected. A switch to NemoChonk unloads a resident Qwen3-TTS first, and Qwen3-TTS answers again once the primary is back (all seen in `tests/nemochonk_server_test.py --tts`).

