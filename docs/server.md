# Chat server

`build/quench-server` serves OpenAI-compatible chat completions alongside optional image, voice (TTS/ASR) and video lanes from local checkpoints. Every connection is read on its own thread, so health, catalog, queue and progress checks answer while a model generates. Chat generation, streaming and LLM switches stay serialized on `QL_LANE_LLM`, and requests waiting for it take turns in a [fair queue](#request-queue), while image (`QL_LANE_IMAGE`) and video (`QL_LANE_VIDEO`) lanes coordinate through `--gpu-budget-gib` (overlapping when combined footprint fits and auto-evicting idle conflicting lanes otherwise) and CPU/ONNX voice lanes always run concurrently. [Qwen3-TTS](qwen3-tts.md#stage-d-server-voice-lane) runs its talker on Metal outside the budget, after checking the process's Metal headroom. Image and video requests wait for running speech, unload it and hold new speech back until they finish. See [Qwen4 tuning and overrides](tuning.md) for first startup and manual settings. Tokenization, rendering, generation and streamed response parsing run natively. The [adapter matrix](runtime.md#running-a-model) lists the formats supported for chat.

For [spoken replies](speech.md), use `build/quench-speech --gemma input.wav output.wav` with the registered Gemma checkpoint. For English conversation, [install Qwen3-ASR](speech.md#start-a-conversation) and use `build/quench-speech --listen`, adding `--headphones` with a headset. The client detects turns, transcribes locally and sends text to Qwen4 by default. Use `--model ID --listen` for another registered chat model or `--gemma --direct --listen` to send audio. The client synthesizes the response locally. The standalone Fish path does not use this server.

## Run

For a standalone instance on a free GPU, use the following commands. If a background service already holds the GPU, follow the [GPU procedure](../AGENTS.md) before launching a second process.

```sh
make build/quench-server build/stages.metallib
build/quench-server Qwen4-35B-A3B-abliterated-oQ4-mtp --port 8090
```

`MODEL` is a model folder, or the name of one in `~/.quench/models` (`$QUENCH_MODELS` overrides that folder); an argument with a slash, or naming an existing folder in the working directory, is used as a path. `quench-generate` takes `MODEL` the same way.

| Option | Default | Meaning |
| --- | --- | --- |
| `--host`, `--port` | 127.0.0.1, 8090 | Listening address |
| `--model-name` | model folder name | Primary model ID in `/v1/models` |
| `--models-dir DIR` | off | [Discover additional chat checkpoints](#discover-chat-checkpoints-on-disk) on demand |
| `--alt-model [NAME=]MODEL` | none | Register up to 15 additional checkpoints, one flag per checkpoint |
| `--decision-model [NAME=]DIR` | none | [Nemotron Decision 8B](decision.md) for System One. A positional Decision checkpoint can serve alone. |
| `--decision-device metal\|cpu` | `metal` | Metal reads evict the chat engine and its prefix caches. Select CPU to keep chat resident. |
| `--image-model [NAME=]DIR` | none | Register up to four FLUX.2 Klein 4B checkpoints on the MLX C image lane (`POST /v1/images/generations` and `POST /v1/images/edits`, `256`–`2048` multiples of 16 with tiled VAE decode above `1024`, dynamically loaded from `quench_image_lane.dylib`) |
| `--tts-model [NAME=]DIR` | none | Register up to two TTS checkpoints (`POST /v1/audio/speech`, returning `audio/wav` or `b64_json`, dynamically loaded from `quench_voice_lane.dylib`): Supertonic 2 on CPU/ONNX (zero GPU cost) or a [Qwen3-TTS](qwen3-tts.md#stage-d-server-voice-lane) Base checkpoint (Metal talker, about 4.26 GiB, loaded on its first request and [wired in memory](qwen3-tts.md#idle-requests-and-pinned-weights) while loaded; `QUENCH_TTS_PIN=0` opts out, `QUENCH_PROFILE_TTS=1` logs per-stage times) |
| `--tts-voice WAV` | none | Default reference clip for Qwen3-TTS voice cloning (required with a Qwen3-TTS model). A request's `voice` picks `NAME.wav` from the same directory; other names get the default |
| `--asr-model [NAME=]DIR` | none | Register up to two Qwen3-ASR 0.6B CPU/ONNX checkpoints (`POST /v1/audio/transcriptions`, accepting `multipart/form-data`, raw `audio/wav`, or JSON `audio_b64`, zero GPU cost) |
| `--video-model [NAME=]DIR` | none | Register up to two LTX-2.5 checkpoints on `QL_LANE_VIDEO` (`POST /v1/videos/generations`, `256`–`768`, default `768×512`, `1`–`4 s`, `mlx-q6` default, `quality` presets, `image_b64` I2V, one-shot `init_image` via FLUX.2 Klein, and 48 kHz stereo audio via `quench-media` subprocess) |
| `--image-staged` | resident on | Release FLUX.2 Klein safetensors stages after each image instead of keeping them resident in RAM (~9 GiB peak vs ~16.4 GiB resident) |
| `--gpu-budget-gib GIB` | 32 | Shared GPU working-set budget across the LLM, image, and video lanes; lanes run simultaneously when their combined estimate fits and auto-evict idle conflicting lanes when exceeded (`0` forces strict mutual exclusion) |
| `--allow-overcommit` | off | Load a model whose [memory plan](#memory-planning) does not fit, with a warning, instead of refusing it |
| `--plan` | off | Print every LLM's memory plan and the startup decision as JSON, then exit without opening a model. `--plan-memory-gib G` and `--plan-gpu-family N` plan for another Mac |
| `--embedding-model [NAME=]FILE` | none | Register one [EmbeddingGemma 2 text encoder](#local-text-embeddings). The ID defaults to the filename. |
| `--embedding-lane-lib PATH` | beside the executable | Override the path to `quench_embed_lane.dylib` |
| `--image-lane-lib`, `--voice-lane-lib`, `--media-bin` | beside the executable | Override paths to `quench_image_lane.dylib`, `quench_voice_lane.dylib`, and `quench-media` |
| `--no-dspark` | off | Skip the Inkling sidecar and keep copy drafts enabled |
| `--strict-model` | off | Reject unregistered chat model names before switching or rendering |
| `--cache-tokenizers` | off | Retain a tokenizer per successfully loaded model until shutdown |
| `--api-key KEY`, `--api-key-file PATH` | none | Require `Authorization: Bearer KEY` |
| `--capacity [NAME=]N` | [Automatic per model](tuning.md#context-capacity) | Context positions, prompt plus output, up to 131,200 |
| `--dflash DIR` | off | Use a matching DFlash2 assistant for the primary Qwen4 or [Muse Glimmer](muse-glimmer.md#native-dflash-2) model |
| `--alt-dflash NAME=DIR` | off | Configure a drafter for one registered Qwen4 or Muse Glimmer alternate, by its exact model ID. Order is independent of `--alt-model`. |
| `--dflash-max-rows [NAME=]N` | 8 | Limit DFlash2 target verification to 3–8 rows for Qwen4 or 2–8 for Muse Glimmer, including the pending token. Omit the name for the primary. Named limits affect only the selected DFlash2 registration. The limit for copied drafts stays separate. The [Glimmer xhigh profile](muse-glimmer.md#tuning-an-opencode-session) uses five rows. The cap controls verification work independently of reasoning effort. |
| `--omlx-tool-descriptions` | off | Fill absent descriptions on top-level Qwen4 tool parameters with an empty string for the [pinned tool test](dflash-performance.md) |
| `--no-reuse` | reuse on | Start every request with an [empty prefix](native-engine.md#empty-prefix-resets) |
| `--optimize MODE` | `auto` | Tuning objective: `auto`, `latency`, `throughput` or `memory` ([tuning](tuning.md)) |
| `--park N`, `--park-gib [NAME=]GIB` | 8, 8 | Conversations kept in host memory when another takes the caches over, and the memory they may use; `--park 0` turns it off |
| `--glimmer-prefix-dir DIR`, `--glimmer-prefix-gib GIB` | off | Save [Glimmer restart checkpoints](muse-glimmer.md#restart-checkpoints) with unencrypted prompt IDs and KV data in a private directory |
| `--keep-warm S` | 300 | During the first S idle seconds, submit a small GPU dispatch every 750 ms to reduce [wake-up delays](#idle-wake-up). Use 0 to turn it off |
| `--defer-opencode-background` | off | Let foreground requests pass queued OpenCode titles and checkpoints for a named Glimmer model. See [request queue](#request-queue) |
| `--queue-depth N` | 64 | Chat and model-load requests that may wait for the engine in the [request queue](#request-queue), 0–256. One more is refused with HTTP 429 |
| `--queue-wait S` | 0 (no limit) | Longest wait in that queue, 0.1–86,400 seconds, before HTTP 503 |
| `--queue-keepalive S` | 0 (off) | Send a waiting streaming request the event-stream head and a comment every S seconds. Changes how a later queue timeout is reported |
| `--parallel N` | 1, or 4 with media or Decision lanes | Threads accepting connections, 1–8. Each connection gets its own thread, so this matters only [past the thread limit](#request-queue) |
| `--kv-cache [NAME=]bf16\|nvfp4` | bf16 | KV precision for Qwen4, Inkling and Nemotron-H. Qwen3.5 takes NVFP4 only as the primary or when named (`NAME=nvfp4`). A server-wide `nvfp4` leaves Qwen3.5 alternates on BF16. Qwen3.5 with NVFP4 decodes without copies. Gemma 4 uses BF16. NVFP4 shrinks K/V storage. Other state and parked snapshots have separate costs. |
| `--temperature`, `--top-p`, `--top-k`, `--presence-penalty` | see Sampling | Sampling for requests that leave it out |
| `--metallib PATH` | beside the executable | Metal library |

For the earlier Qwen4 BF16 configuration, setup took about 1–3 s. The process footprint at full capacity is about 5–6 GiB on top of the mapped checkpoint, plus parked conversations. Only one engine fits on the GPU at a time.

### Per-model cache settings

Use the registered model ID to override a server-wide value. For example,
`--model-name main --kv-cache nvfp4 --kv-cache main=bf16 --capacity main=131072 --park-gib main=2`
keeps the active context of `main` at 131,072 positions and limits its inactive
conversations to 2 GiB. Larger conversations can still reuse the active
prefix but will need recomputation after eviction. Other models keep their
usual context and parking budgets.

Names match exactly, regardless of option order. An unknown name or two
overrides of the same option for one model are errors. Gemma 4 always uses
BF16 and rejects an explicit named NVFP4 override. Qwen3.5 accepts an explicit
primary or named NVFP4 override (`head_dim 256`, copies off); a server-wide
`--kv-cache nvfp4` leaves Qwen3.5 alternates on BF16. For Qwen4, named choices
take precedence over global flags, then `QUENCH_KV_CACHE=nvfp4`, then BF16.
Check `context_length` and `quench.kv_cache` in `/v1/models`. With tuning
enabled, `--explain` also shows the applied Qwen4 parking budget in bytes.

For the [oQ3h and oQ4h comparison](trellis.md), run either Qwen4 checkpoint as a standalone primary with BF16 KV. A registered alternate needs its own `--alt-dflash` setting and a named BF16 override when the global KV setting is NVFP4.

### Memory planning

The server plans each LLM with the [memory planner](memory-planning.md) behind `quench check`, using the capacity, chunk, KV format and drafts it opens the model with. Plans read `config.json` and the safetensors headers only ([`src/server_plan.c`](../src/server_plan.c)).

- **Startup.** Before anything is opened the log gets one line for the primary:

  ```
  memory plan for Qwen4-35B-A3B-abliterated-oQ4-mtp: 24.72 GiB of a 37.44 GiB GPU working set (weights 19.62, drafts 0.50, state 0.35, KV 2.97, scratch 1.28) at 131072 positions, chunk 2048, KV bf16, drafts dflash2: fits; up to 131072 positions fit
  ```

- **An explicit `--capacity` that does not fit stops the start.** The message gives the shortfall and the longest context that fits. Exit status is 1.
- **The default capacity never changes.** It is 65,536, or 131,072 for [eligible Qwen4 with NVFP4 KV](tuning.md#context-capacity). When the plan says it does not fit, the server warns, names the capacity that would, and starts as before.
- **A switch is refused before anything is closed.** The plan is compared with the GPU working set less what the image and video lanes hold after the lane coordinator's own evictions. When it does not fit, the request gets HTTP 503 with `"code": "insufficient_memory"` and the shortfall in the message. The active model keeps serving. Reloading the model that was already active is not checked.
- **`--allow-overcommit`** turns both refusals into warnings. Metal's working set is a recommendation, and the Qwen4 plan runs up to 2.4% high at long contexts, so a refusal near the limit may be loadable.
- **A model without a plan loads as before**: an unknown family, a checkpoint the adapter's own check refuses, a capacity past the positions the planner allows, or a Mac whose memory cannot be read. The startup line then reads `memory plan for NAME: none (reason)`.

Each LLM in `/v1/models` has `quench.memory` once it has been planned:

```json
"memory": {"planned_bytes": 26543620096, "working_set_bytes": 40200896512, "verdict": "fits",
           "max_capacity_fits": 131072, "max_capacity_tight": 131072}
```

`verdict` is `fits`, `tight` or `does not fit` against the working set alone, as in `quench check`. The primary is planned at startup and the alternates on a background thread right after, so the endpoint only reads cached values. An entry without a plan has no `memory` object.

The lane coordinator admits and evicts LLM slots using the cached planner total (`qs_lane_bytes` in `src/server_plan.c`) once planned, falling back to `1.25 × safetensors + 0.5 GiB` only for unplanned models or before the background alternate plan completes. This avoids counting disk-backed tables (such as Qwen4's 12 GiB PLE tables) as GPU RAM.

`quench-server MODEL ... --plan` takes the same arguments as a real start and prints the plans without opening a model, lane or stage device. It reads this Mac's limits from the Metal device, as `quench check` does, and reports the stage device's verdict on the GPU ([hardware support](hardware.md)) as `hardware.gpu_support` (`supported`, `unverified`, `unsupported` or `unchecked`) with its one-line reason. Exit status is 1 when the server would refuse to start: a primary whose explicit capacity does not fit, or a GPU the engine refuses.

```sh
build/quench-server Qwen4-35B-A3B-abliterated-oQ4-mtp --dflash Qwen4-35B-A3B-Dflash2 --capacity 131072 --plan
build/quench-server gemma-4-26b-a4b-it-4bit --plan --plan-memory-gib 24 --plan-gpu-family 10
```

### Running as a macOS LaunchAgent

Quench has no built-in model list or fixed local catalog: a running `quench-server` exposes exactly the checkpoints you pass on the command line (see [supported models](runtime.md#running-a-model) for what Quench supports and `build/quench check MODEL` to see what fits on a given Mac). For example, a multi-lane server combining a primary LLM with alternates, Decision, embeddings and media lanes looks like:

```sh
build/quench-server "$MODEL_DIR/Qwen4-35B-A3B-abliterated-oQ4-mtp" \
  --port 8090 --capacity 131072 --kv-cache bf16 --chunk 2048 \
  --dflash "$MODEL_DIR/Qwen4-35B-A3B-Dflash2" --park-gib 2 \
  --cache-tokenizers --early-prefix-mark --compact-opencode-tools \
  --alt-model "$MODEL_DIR/gemma-4-26b-a4b-it-4bit" \
  --alt-model "$MODEL_DIR/NemoChonk-95B-A7B-KS33mg-quench" \
  --decision-model "decision=$MODEL_DIR/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4" \
  --image-model "flux2-klein=$MODEL_DIR/FLUX.2-klein-4B" \
  --tts-model "supertonic=$MODEL_DIR/supertonic-2" \
  --tts-model "qwen3-tts=$MODEL_DIR/Qwen3-TTS-12Hz-1.7B-Base" --tts-voice "$VOICE_WAV" \
  --asr-model "qwen3-asr=$MODEL_DIR/Qwen3-ASR-0.6B" \
  --video-model "ltx-2.5=$MODEL_DIR/LTX-2.5" \
  --embedding-model "vectors=$EMBED_LITERTLM"
```

Pass only the lanes you need and have on disk. One LLM engine is active at a time with its own capacity and KV precision; `--gpu-budget-gib` (default 32) coordinates overlapping LLM, image and video lanes, CPU/ONNX voice runs concurrently, and Qwen3-TTS loads on first request outside `--gpu-budget-gib` after a Metal headroom check.

If you run the server as a persistent macOS LaunchAgent (`~/Library/LaunchAgents/<label>.plist`), killing the PID only restarts it. Use `launchctl` to manage it (and pause consumers / drain requests before restarting, since restarting discards cached conversations):

- Stop: `launchctl bootout gui/$(id -u)/<label>`
- Start: `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/<label>.plist`
- Reload a rebuilt binary: `launchctl kickstart -k gui/$(id -u)/<label>`

With build routing configured, `quench-build restart --consumers-paused` wraps draining and restarting. Check health and the effective catalog (including per-model `context_length`, `quench.kv_cache`, `quench.capabilities` and `quench.memory`) after startup or recalibration:

```sh
curl -fsS http://127.0.0.1:8090/health
curl -fsS http://127.0.0.1:8090/v1/models
```

In [the catalog implementation](../src/server_main.c) and [provider policy table](../src/provider_policy.c), `quench.capabilities` describes adapter features with media inputs filtered by connector availability. Read `kv_cache` for the selected format and `draft_mode` on the active entry for the running method. An inactive DFlash2 entry without an explicit cap can report eight until its profile loads. For greedy helper calls, send `"temperature": 0`; requests that omit sampling fields use the active model's [sampling defaults](#qwen4-behaviour-and-limits).

## API

- [`POST /v1/systemone`](decision.md) returns a single JSON response with named decisions.
- `POST /v1/chat/completions`, streaming (server-sent events, with `stream_options.include_usage`) or not.
- `POST /v1/messages` ([`src/api_anthropic.c`](../src/api_anthropic.c)), a thin Anthropic Messages API translator over the same chat queue, renderer and engine path. Accepts `x-api-key` or `Authorization: Bearer` when `--api-key` is set, `system`, `messages` (`text`, base64 `image`, `thinking`, `tool_use`, `tool_result`), `tools`, `tool_choice` (`none` drops tools; others keep them without forcing), `thinking` (`enabled` with optional `budget_tokens`, or `disabled`), `stop_sequences`, `metadata.user_id`, and `stream` (emitting `message_start`, `content_block_*`, `message_delta` and `message_stop`). When a stop string ends a reply, `stop_sequence` names the match in the response or final `message_delta`. Errors return Anthropic `{"type":"error","error":{...}}` JSON.
- `GET /health` reports service health.
- `GET /v1/quench/queue` reports the [request queue](#request-queue): the running request's age, the requests waiting, and counts since startup.
- `GET /v1/opencode/models` serves [OpenCode discovery](#pointing-a-client-at-it) with the same API key policy as `/v1/models`.
- `GET /v1/models` lists registered and discovered IDs. `GET /v1/models/:id` looks up a URL-encoded ID and returns HTTP 404 (`model_not_found`) for an unknown ID. Both report the configured capacity as `context_length` and `max_model_len`, and each LLM's [planned memory](#memory-planning) as `quench.memory`.
- `POST /v1/models/load` selects a registered model without generating a reply. See [selecting a model](#selecting-a-model).
- `POST /v1/images/generations` and `POST /v1/images/edits` (multipart `image` + `prompt`) run FLUX.2 Klein 4B (`256`–`2048` multiples of 16) on `QL_LANE_IMAGE`.
- `POST /v1/audio/speech` and `POST /v1/audio/transcriptions` run Supertonic 2 TTS and Qwen3-ASR 0.6B on CPU ONNX without GPU contention. A Qwen3-TTS model answers `POST /v1/audio/speech` with 24 kHz audio on Metal. It returns 503 when its Metal memory does not fit and 400 for an invalid `voice` name.
- `POST /v1/videos/generations` runs LTX-2.5 audio-video generation on `QL_LANE_VIDEO`. Default size is `768x512`, default `seconds` is `2` (`1`–`4`), and default `quality` is `"balanced"` (`mlx-q6` when present, single-stage full-resolution at `<= 512×512`, two-stage above `512`). Use `"quality": "fast"` (`mlx-q4` two-stage) or `"quality": "high"` (`mlx-q6` full-resolution single-stage), or override `"sampler"` / `"two_stage"` directly. For image-to-video, send `"image_b64"` (PNG/JPEG/HEIC or `data:image/...;base64,...`, auto-oriented, aspect center-cropped, and resized to exact `W×H`), or send `"init_image": "flux2-klein"` (or `true`) with optional `"image_prompt"`, `"image_seed"`, and `"return_first_frame": true` to generate the composition-locked first frame on `QL_LANE_IMAGE` and animate it with LTX-2.5 in one call. Set `"response_format": "mp4"` for raw `video/mp4` bytes or omit (`"b64_json"`) for JSON with timing metadata.
- `GET /v1/quench/progress/:id` reports live stage, step, fraction and elapsed seconds for an in-flight media request tagged with the `X-Request-ID` header (alphanumeric, `-` or `_`, up to 64 chars).

Send chat JSON with `Content-Length` or `Transfer-Encoding: chunked`. The server accepts one request per connection. The header limit is 64 KiB and the body limit is 256 MiB including chunk framing. It reads through the final blank line, ignores chunk extensions and trailers, and honors `Expect: 100-continue` after checking the headers. Conflicting lengths or unsupported transfer encodings return HTTP 400. Test the reader without a model using `make http-body-test`.

### Gemma 4 chat

Register the [12B Unified or 26B-A4B MoE instruction checkpoint](google-models.md) with
`--alt-model gemma-4-12B-it-4bit` or `--alt-model gemma-4-26b-a4b-it-4bit`, or serve either as the primary with BF16 KV.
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

Use a plain `qwen3_5` or `qwen3_5_text` checkpoint with the Qwen NFC ByteLevel tokenizer. A leading system message is optional. Include a user query and use strings or OpenAI text parts. Thinking defaults to off. Set `enable_thinking` to true for a reasoning prefix. The renderer discards prior reasoning through the last user turn. Compatible checkpoints also accept [inline images](#image-input) in user messages. Plain checkpoints support function tools, XML tool calls and grouped tool results. Dust rejects tools. Audio, video and ACE loop sidecars are rejected. Sampling is supported. [Conversation reuse](#qwen35-conversation-reuse) keeps the live conversation and parks others in host memory. Text requests with BF16 KV enable [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) (`copy_gram = 8`) by default; image prompts, NVFP4 KV, restricted heads and hidden taps decode plainly.

When the checkpoint uses the Qwen3.8 template, thinking defaults to `xhigh` and prior reasoning is preserved by default. Set `reasoning_effort` to `medium` for no extra reasoning instruction or `low` for a brief one. Set `enable_thinking` to false to turn thinking off.

#### Qwen3.5 conversation reuse

`src/qwen35_park.c` keeps the IDs the device holds (the prompt and every output ID fed back) and a mark: each GatedDeltaNet visit's conv window and recurrent state, the logits and the greedy ID at the end of the last prompt. Attention caches are position indexed, so resuming at the prompt restores only the mark and overwrites the later rows.

| Next input | Where computation resumes |
| --- | --- |
| Starts with the whole live sequence | After the last ID consumed (`live`). Nothing is copied. |
| Equals the last prompt | The mark, with its logits and greedy ID (`exact`). Sampling redraws from the saved logits. |
| Leaves the live sequence inside the reply (an edited reply) | The mark, then prefill of the rest (`snapshot`). |
| Leaves it inside the generation prompt (the next turn: history drops the empty thinking block) | The turn mark, taken where the final `<|im_start|>assistant` header starts (`snapshot`). The server finds that header in the prompt IDs and passes it as `turn_mark`; prefill splits there, which gives the same IDs as one chunk. |
| Matches a parked conversation further | Restores it from host memory (`parked`), whole or at its mark, and parks the live one. |
| Leaves every held sequence inside its prompt, image requests, head restrictions | Full prefill. |

With `--park` and `--park-gib`, a request that shares nothing with the live conversation first copies it to host memory: the rolling state, the attention rows it filled and its marks: up to three times the rolling state (BF16 logits plus each linear-attention visit's conv window and F32 recurrent state) plus `2 × kv_heads × head_dim × 2` bytes per position for each full-attention visit. The oldest is dropped first. A prompt cancelled between chunks drops the live conversation; parked ones stay. `make qwen35-park-test` (portable) checks the store with host buffers.

For a primary Qwen3.5 model, use `--kv-cache bf16` (or opt-in `--kv-cache nvfp4` for full-attention layers with `head_dim 256`, which turns copies off). A server-wide `--kv-cache nvfp4` leaves Qwen3.5 alternates on BF16 unless named explicitly (`NAME=nvfp4`). The loader accepts BF16 weights and uniform MLX affine U32 matrices at 4 or 8 bits with BF16 scales and biases, in groups of 32, 64 or 128. Embeddings, dense projections and restricted heads read codes directly in Metal. The kernels round each unpacked value to BF16 before multiplication. Per-head `A_log` decay vectors may be BF16 or F32. [Checkpoint validation](adapter-qualification.md#qwen35-packed-decode) compares all logits and Metal allocation with a BF16 control for 0.8B and 4B Q4 models.

### Sandflow Dust 9B

[Sandflow/dust-research-v1-9b](https://huggingface.co/Sandflow/dust-research-v1-9b) produces Sand3D Python. The server returns the program as text and never executes it. The [Quench 3D Mac app](studio.md) can build it in a separate Blender process, preview it and save editable revisions. The publisher lists the weights under CC BY-NC 4.0.

Keep the checkpoint directory name `dust-research-v1-9b` so Quench selects the Sandflow prompt. The stock Qwen3.5 configuration alone cannot distinguish Dust. A Hugging Face Hub snapshot path or an exact `_name_or_path` of `Sandflow/dust-research-v1-9b` also works. Use the released BF16 `model.safetensors`, `config.json` and `tokenizer.json` directly. No conversion or index is needed. To register it alongside a primary, append `--alt-model dust-research-v1-9b --capacity dust-research-v1-9b=16384`.

```sh
curl -fsS http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dust-research-v1-9b","temperature":0,"max_tokens":15000,
       "messages":[{"role":"user","content":"A simple cylindrical drinking glass."}]}'
```

Send one description or one to four [inline image parts](#image-input) with no caption. Quench inserts the fixed system message, the compact `parts` header with joints off and one placeholder per view. It composites transparency on white, fits images to a 32-pixel grid within 512² pixels and uses Core Graphics interpolation. For `flat` CAD, joints or dimensions, supply the exact compact [model-card header](https://huggingface.co/Sandflow/dust-research-v1-9b#prompt) followed by a blank line before the description, or as a text part before the views. The matching system message is optional. Thinking, tools and history are unsupported.

The BF16 checkpoint at `a27c8b9172695616e3bfe398a56b00e039ae946d` has SHA-256 `b00c7eb94d175913ac5e5286403304132746205acff8d0481c0edb1c3d66f682` for the weights. Run `make dust-chat-test` for the manifest and prompt IDs. In an approved GPU window run `sh tests/qwen35_gpu_guard.sh python3.15 tests/dust_server_test.py "$HOME/models/dust-research-v1-9b" photo-guitar.png` using the published sample. The M5 Max smoke test produced Sand3D prefixes for a cup and a guitar in 64 greedy tokens each. It did not validate complete programs or geometry.

### Discover chat checkpoints on disk

Add `--models-dir "$HOME/models"` to the server command, keeping a primary model. Drop a complete [supported chat checkpoint](runtime.md#running-a-model) into `~/models/NAME` or `~/models/PUBLISHER/NAME`. Its ID is `NAME`. No restart is needed. To preview the list without opening an engine, use the same arguments with `--plan` and look for `"role": "discovered"`.

- Only use a trusted local directory. Anyone who can add a checkpoint can make it available to server clients. Stage downloads in a hidden directory and rename it into place when finished. Switch away before moving or replacing an active checkpoint. Never overwrite mapped weights in place.
- Use ordinary folders and files. Quench skips hidden folders, symlinked checkpoints and shards, incomplete or unsupported layouts, ACE loop sidecars and ambiguous IDs. Explicit registrations win by both ID and directory. Use `--alt-model` for aliases, external drafters or custom cache settings.
- Catalog reads and requests for a non-pinned ID check for changes on disk. Quench checks the family, checkpoint headers, memory plan and chat tokenizer, caching the results until files change. A discovered model uses BF16 KV and the family's default context and must fit the machine's memory budget. The plan cannot guarantee a successful engine load. Other resident lanes can still affect admission.
- `GET /v1/models` marks these entries with `quench.discovered`. Discovery does not switch models. Selecting an ID for chat or loading uses the normal queue. With `--models-dir`, unknown names return 404 so a stale picker cannot silently route to the active model. Removing a directory withdraws the entry on refresh.

For automatic updates in OpenCode, [configure its provider once](#pointing-a-client-at-it).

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

Supply exactly one `model` field with a nonempty string. Malformed bodies return 400. Unknown IDs always return 404, even with chat fallback enabled. A load failure returns 500. A model whose [memory plan](#memory-planning) does not fit returns 503 (`insufficient_memory`) and leaves the active model loaded; a chat request naming it gets the same error. [Switch measurements](adapter-qualification.md#explicit-model-selection) include both the load and the following request.

The server logs close and open times during replacement. The first successful completion after open also logs how much setup time went to binding and prewarming. These setup times precede generation.

Each catalog entry has a `quench` object with `architecture`, `capabilities`, `active` and `kv_cache`. Capabilities describe adapter support. Only the active entry includes `draft_mode`, which reports the loaded configuration. For example, an Inkling adapter can support DSpark without a sidecar installed.

Only the primary loads at startup. On a switch the server checks the new model's memory plan, opens the new tokenizer, closes the old engine and loads the new one. This loses resident and parked conversations. If engine loading fails it attempts to reopen the previous model and returns HTTP 500. The switch log separates tokenizer load or cache hit from engine replacement. `--cache-tokenizers` trades host memory for faster return visits. It never retains a second engine. A catalog entry alone does not guarantee a successful load.

### Messages and replies

Qwen4 request fields include `messages` (system, developer, user, assistant and tool roles, with [inline images](#image-input) supported in user messages), `tools`, `tool_choice` (`"none"` drops the tools; other values are not enforced), `max_tokens` / `max_completion_tokens`, `stop` (up to four strings, applied to the content), `reasoning_effort` (`none`/`off`, `minimal`/`low`, `medium`/`high`, `xhigh`/`max`), `enable_thinking` and `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`, `preserve_thinking`). Without them the checkpoint's default applies: high effort, earlier reasoning kept.

Use a positive integer for either output limit. When both are present, `max_completion_tokens` wins. Omit the limits to use the remaining context. A request with `n` must ask for exactly one choice. Use a boolean for `stream` and integers for `seed` and `top_k`. Both `0` and `-1` disable top-k filtering. The server checks these options, sampling ranges and stop strings before switching to a requested model. Invalid values return HTTP 400.

A stop can be a nonempty string or a list of up to four nonempty strings without null bytes. An empty list or `null` disables matching. The first completed match ends content in both streaming and ordinary responses. If multiple strings end at the same byte, the longest wins. The matched text is omitted. Completion usage counts through the token that completed the stop, excluding later tokens in the same speculative block.

Responses carry `reasoning_content` (as oMLX sends it), `content`, `tool_calls` and `usage`, whose `prompt_tokens_details.cached_tokens` counts the prompt positions reused from earlier state. `usage.completion_tokens_details.reasoning_tokens` counts generated payload IDs inside reasoning, including truncated reasoning. Channel markers, end tokens, answers and tool calls are excluded. These IDs already count toward `completion_tokens`. `finish_reason` is `tool_calls`, `stop` (an end token or stop string) or `length`.

For Qwen4, each tool call is sent whole when its closing tag arrives, with arguments typed by the tool's JSON schema as the checkpoint's `qwen4_detector.py` types them: a string parameter stays a string even when it looks like JSON. Text after the first tool call is dropped, as the detector drops it.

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

With `--early-prefix-mark`, Qwen4 can save a state on the first prefill of 4,097 through 8,191 tokens with reuse and parking enabled. The checkpoint is at the last complete chunk strictly before the end of the prompt. The engine skips this extra checkpoint on continuations, explicit splits or a detected fork. Regular checkpoints remain 8,192 tokens apart. This consumes a save point and can add cold prefill work. It only helps when a subsequent request shares the checkpoint prefix.

For a fresh isolated Qwen4 server on port 18296 with 2,048-token chunks and the option enabled, run `python3.15 tests/early_mark_test.py MODEL_ID` in an exclusive GPU window. For the two-file repair, use `python3.15 tests/opencode_repair_test.py MODEL_ID REQUEST.json original` or `compact` with a trusted local OpenCode fixture. Only its system message and tool catalog are reused. The harness checks the sequence of calls, restricts generated edits to a macro and arithmetic, and runs a fixed Clang build and test instead of executing generated commands.

On December 12, 2026 the 48 GiB M5 Max ran Qwen4 oQ4 at 131,072 context, NVFP4 KV, 2,048-token chunks and four-row DFlash2. The plugin-enabled requests shared 7,641 tokens when the user changed and 7,198 when the fixture directory changed. With original descriptions and one generated token, the new-question request went from zero reuse and 1.693 s to 6,144 reused and 0.491 s. Changing directories went from zero and 1.571 s to 6,144 and 0.471 s. Each is one local HTTP observation. The first cold request still pays for prefill. Three separate synthetic branches returned the expected distinct answers.

With the early checkpoint enabled throughout, four fresh greedy server runs replayed the captured system and 12 tools in original, compact, compact, original order. The two-file repair took 10.000, 6.358, 5.975 and 9.545 s respectively from first request through final report, including compilation. All four exposed the required compiler error, fixed the header, reproduced the logic failure and passed 65,537 inputs after the source edit. Each original run generated 590 reasoning tokens and each compact run 214. No reasoning target or loop closure triggered. The difference reflects changed model behavior on one scripted fixture. Cold first-token times overlapped. The run does not establish general quality or speed. Memory pressure stayed normal and no thermal warning was recorded.

### Experimental Qwen4 reasoning budgets

The default server does not add a budget. Opt in per request with `"reasoning_budget": "auto"` or start `quench-server` with `--adaptive-reasoning`. A request can override the flag. Other adapters ignore the flag and reject the request field.

| Request value | Behavior |
| --- | --- |
| `"auto"` | Shorten selected routine first turns. Explicit thinking or effort controls, conversation history, multimodal input and unmatched requests keep the original policy. |
| `"steps"` | Add tool-step selection and earlier cycle detection to `"auto"`. Use `--step-reasoning` for this server default. |
| `"unlimited"` | Bypass the extra budget. Existing loop detection, context and output limits still apply. |
| integer 1–131200 | Manually request a reasoning token target. This can end useful reasoning early. Thinking disabled stays disabled. |

The original `"auto"` policy uses the entire plain-text user request after any system or developer messages. It recognizes a few greetings and literal replies (16), addition of two numbers up to three digits each (32), and a single relative path in `Read file src/chat.c` form when a read tool with a path parameter is available (96). A tool result or previous assistant message excludes the request. Kernel reviews and general coding work keep their normal effort. This policy does not estimate task difficulty from prompt length.

With `"steps"`, the server matches the last tool result to one assistant call by ID. A simple file list from `glob` or `list` with a read tool available gets a 96-token target. A clean test summary such as `42 passed in 1.30s` gets 256 tokens after `run_tests`, or after a recognized test command like `pytest -q`. Only the whole result counts. A failed command, mixed log, missing ID, parallel calls or a source file leaves the target unset.

The rules above require a read-only catalog (`read`, `glob`, `grep`, `list`) or no tools for reporting. With mixed tools such as OpenCode's shell and editor, only a narrow first lookup gets a 96-token target (`step=lookup`). The user must name the file, the first assistant call must be a literal glob (`pages.c` or `**/pages.c`) or an exact shell command (`rg --files -g pages.c`), and the result must be one matching path. A `read` tool with a `path` parameter must be available. The next action is predicted, never forced. Multiple paths, source reads, later edits and test reports in mixed catalogs retain full reasoning.

Step mode also watches for 12 consecutive matching prose sentences with a cycle of one to four sentences, or three complete repetitions of a five to eight sentence passage. Each must have at least five words. Numbers, code punctuation and truncated lines reset the detector. A cycle ends reasoning at the next replaceable token even on an otherwise unrestricted step. The existing 40-sentence guard still applies. Explicit thinking and effort controls bypass both new features. The ordinary loop guard remains available. Inspect `usage.quench_reasoning.step` and `loop_closed` on steps requests without explicit effort controls.

When reasoning reaches its target, the next replaceable ID at the end of a verification block becomes the closing reasoning marker. A block can overshoot the target. Answer text and tool arguments are outside the budget. The ordinary completion limit still counts everything, so a small `max_tokens` can still truncate a response. Neither the prompt template nor the sampling defaults change.

For budget-enabled requests, inspect `usage.quench_reasoning.budget` (zero means no additional limit) and `usage.quench_reasoning.closed` (the budget caused a close). Streaming requires `stream_options.include_usage`. The existing reasoning token count reports actual usage. For validation run `python3.15 tests/reasoning_server_test.py MODEL_ID` in an exclusive window against an isolated Qwen4 server on port 18296 with the flag enabled. The harness grades generated tool calls without executing them.

For step selection, run `python3.15 tests/step_reasoning_test.py MODEL_ID` in the same isolated setup. The harness supplies tool history, checks read calls and evaluates generated integer expressions with a restricted interpreter. It never executes model-generated commands.

On December 12, 2026 the 48 GiB M5 Max ran the original suite with Qwen4 oQ4, NVFP4 KV and DFlash2 at four rows. Both adaptive and unrestricted modes passed 61/61 comparisons per mode, including repetitions. The five protected greedy cases matched reasoning and answer text across both orderings. The separate fixed 128-token control passed three of four exact checks. It returned 397 characters on the page-count task that asked for just `5`.

On the 36 additional sums, adaptive used 863 reasoning tokens versus 1,192 and took 5.321 versus 6.464 seconds summed over local HTTP calls, with balanced request order and a warm server. Only 15 of those 36 reached their target. This small synthetic comparison does not establish faster kernel development or general quality parity.

The same configuration with `--step-reasoning` passed the original auto and unrestricted checks again. In two synthetic workflows, both modes selected the right file and reported the correct passing count. The initial edits and retries after a simulated failure matched across modes and passed 65,537 page-count and 8,256 ring-buffer inputs per pass. Simple navigation and reporting used zero reasoning tokens in both modes.

**The stricter file selection gate remains open.** Across four modules and three seeds each at temperature 0.6, steps selected the exact C file in 10/12 probes and unrestricted in 8/12. Both missed the single-read requirement for pte at seed 53 and ring at seed 65. Steps used 557 reasoning tokens over 6.285 seconds versus 967 over 9.145 seconds unrestricted, summed over warm local HTTP requests with alternating order. Only four step requests reached the target. The harness requires 12/12 for steps and exits unsuccessfully on this run. Keep this experimental until it passes and real coding sessions confirm quality.

For mixed tools, run `python3.15 tests/mixed_steps_test.py MODEL_ID` in the same isolated window with Clang available. The harness simulates file discovery and tool responses, restricts edits to unsigned arithmetic and compiles each repair against a fixed test program. Shell strings are checked against expected calls and never executed.

On December 12, 2026 both modes repaired page rounding and ring indexing over 65,537 inputs each. Total session time including builds was 4.118 s for steps and 3.993 s unrestricted, one pair per task in opposite order. Both used 187 reasoning tokens. A separate OpenCode 2.5.1 page repair with 12 tools passed the same compiled checks in both modes. A local proxy buffered responses, allowed only fixture glob, read and validated edit calls and returned them as events. Each mode used 716 reasoning tokens including 469 for editing. All measured mixed lookups used zero reasoning tokens. No speedup was demonstrated.


### Inkling-2-Loop

When testing reuse, fork a conversation, overwrite its suffix, then request the first branch again. [The branch regression](engine-audit.md#inkling-branches) showed that a full cache hit could replay the wrong list. Inkling now drops snapshots beyond the fork before writing new global attention rows. A parked conversation keeps the snapshot taken at the end of its last prompt (when the budget admits it), so repeating that prompt, or re-rendering the reply differently (the chat template drops reasoning from history), restores the conversation at the prompt boundary. Before this, parking discarded the snapshots and HTTP switches reported 0 cached IDs, because a parked history only matched when the new prompt extended every ID it had generated.

Inkling uses its own chat renderer and streamed tool parser. It distinguishes minimal, low, medium, high and extra-high effort. Its sampling defaults are temperature 1, top-p 1, top-k 0 and presence penalty 0. The server uses 1,024-row chunks, enables copied drafts and loads the DSpark sidecar (`mtp.safetensors`) when available. It supports prefix reuse and parking. DFlash2 is available on Qwen4 and [Muse Glimmer 1.5](muse-glimmer.md#native-dflash-2), not Inkling.

For Inkling, `enable_thinking: false` sets the template’s effort level to zero. The model can still emit reasoning before the answer. A short `max_tokens` budget can run out during reasoning and leave `content` empty. Check `finish_reason` and allow more tokens if it is `length`.

### Nemotron-H

The Nemotron 3.5 Lightning 30B-A3B MLX 4-bit checkpoint uses Hugging Face
ByteLevel BPE and its own C port of `chat_template.jinja`. It accepts text,
streams reasoning and content, and uses XML function calls. Old reasoning is
removed by default; set `chat_template_kwargs.truncate_history_thinking` to
`false` to keep it. `enable_thinking: false` closes the thought in the prompt.

Nemotron defaults to greedy decoding. A positive temperature enables seeded
BF16 logit sampling on the CPU with `top_k`, `top_p`, `min_p` and
`presence_penalty`. The penalty applies to emitted IDs. There is no draft head;
[copied drafts](copy-drafts.md#hybrid-recurrent-adapters) (`copy_gram = 8`) are on
by default with BF16 KV.

With reuse enabled the engine keeps the live prefix through the penultimate
output ID. It snapshots recurrent state and logits at the prompt boundary,
so a retry can change sampling settings or the seed. Other conversations
can park in RAM with their used KV rows, recurrent state and snapshot.
Nemotron evicts the oldest entry at the configured count (up to 16) or byte
limit. Earlier forks without a matching prompt snapshot recompute from zero.

### Mistral 5 NemoChonk

The converted [NemoChonk](nemochonk.md#chat-server) checkpoint (`tools/nemochonk_convert.py`) runs as an alternate: `--alt-model ~/.quench/models/NemoChonk-95B-A7B-KS33mg-quench`. It [plans 34.03 GiB](nemochonk.md#memory-plan-srcplan_mistral5c) at the default 65,536 positions with copied drafts ("tight" on the 48 GiB M5 Max) with BF16 KV whatever `--kv-cache` says.

- **Requests.** System, multi-turn, tools and streaming work as for other families, with the Mistral v15 format checked against mistral-common. The model always reasons. `reasoning_effort` maps `minimal`/`low` to low, `medium`/`high` to high and `xhigh`/`max` to max, with high as the default. `"none"` and `enable_thinking: false` get 400. Earlier reasoning is always rendered, and `preserve_thinking` is ignored.
- **Limits.**
  - [Prefix reuse](nemochonk.md#prefix-reuse) keeps the active conversation and its last prompt. Repeating a prompt reuses all its IDs. A continuation, including the next turn, resumes at the end of the last prompt and replays the previous reply as prefill, so its reply equals a fresh request's; `cached_tokens` counts only the prompt. An earlier edit or a model switch starts a fresh prefill. With `--park`, a conversation another request would overwrite moves to host memory and comes back at its prompt when its IDs return ([parking](nemochonk.md#parking)). Pass `--no-reuse` to turn this off.
  - No MTP and no image input. Copied drafts are on by default.
  - [Sampling](nemochonk.md#host-sampling) (default temperature 0.7, top-p 0.95) runs on the host. The updated sampler decoded at 81.7 IDs/s in a 20-ID prompt smoke test. Greedy (`"temperature": 0`) decodes at 84–89 IDs/s on short prompts and 63–66 IDs/s at 2,048–8,192 positions.
- **Qwen3-TTS.** While NemoChonk is active, `qwen3-tts` speech requests get 503 because speech needs 4.26 GiB and the model leaves less than that available. Supertonic and Qwen3-ASR are unaffected. A switch to NemoChonk unloads a resident Qwen3-TTS first, and Qwen3-TTS answers again once the primary is back (all seen in `tests/nemochonk_server_test.py --tts`).

## Request queue

Chat completions and `POST /v1/models/load` share one engine, so they run one at a time. A request that arrives while another holds the engine waits in a queue ([`src/server_queue.c`](../src/server_queue.c)). By default a request that finds the engine free does not wait and is handled exactly as before the queue existed, with the same tokens, sampling, caches and response.

- **Default order.** Within a client, requests run in arrival order. Across clients the server takes turns. A client joins the round behind the clients already waiting, each turn runs one request, and a client with more requests waiting goes to the back of the round. The client whose request is running rejoins the round when that request ends, behind every client that arrived meanwhile. So a request waits for at most one request from each client ahead of it, however many requests those clients have queued.

  | Arrivals while a request from A runs | Order served |
  | --- | --- |
  | A sends a2, a3, a4 and a5, then B sends b1, then C sends c1 and c2 | b1, c1, a2, c2, a3, a4, a5 |

- **OpenCode background work.** With `--defer-opencode-background`, the server checks the first and last messages of requests that explicitly name a registered Muse Glimmer model. It recognizes the OpenCode 2.6.3 title, initial checkpoint and checkpoint update templates by role, wrapper text and length. Unknown templates use the ordinary queue. This is a scheduling hint. A required checkpoint and a speculative one can use the same template.
  - A waiting match yields to ordinary requests, including new tool results from the same client. After 16 ordinary starts it regains ordinary priority. If only deferred work waits, the server gives the next foreground request 350 ms to arrive after the engine becomes free or the first deferred request arrives on an idle engine. Dispatch happens on the next connection poll, normally within another 100 ms. Consecutive deferred requests can run back to back.
  - The depth, disconnect, keep-alive and timeout rules still apply. Depth zero or a wait limit of 450 ms or less disables deferral. A title may finish much later under load. Deferral cannot interrupt a summary that has already started.
- **Clients.** A request belongs to the `user` named in its body when that is a nonempty string. Otherwise the client is the combination of the peer address, the `Authorization` value and the `User-Agent`. On a loopback service every tool has the same address, so two tools are told apart by their `User-Agent` or API key. Two sessions of one tool are one client and share its turns unless they send different `user` values. The log names the client by `user:NAME` or by address and `User-Agent`; a key appears only as a four-digit hash.
- **Limits.** At most `--queue-depth` requests wait (64 by default, the size of the listen backlog that held them before). One more gets HTTP 429 with type `rate_limit_error` and code `queue_full` at once. With `--queue-wait S`, a request that has waited S seconds gets HTTP 503 with type `server_error` and code `queue_timeout`; the default is no limit. Both carry `Retry-After`, the recent duration of a request rounded up, between 1 and 60 seconds. A limit never interrupts the running request. The wait limit covers the wait in this queue, not a later wait for a media lane to release the GPU.
- **Clients that leave.** The server checks a waiting request's connection every 0.1 s and again when its turn comes. A request whose connection has failed or been reset is dropped before it reaches the engine. An end of input alone does not say that the client left: a client may [close its write side](https://www.rfc-editor.org/rfc/rfc9112.html#section-9.6) and still read. The first time a waiting connection reports an end of input, the server writes to it once: an interim `HTTP/1.1 100 Continue` for an HTTP/1.1 request, which clients [must accept](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.2) before a final response, or a comment line on an event stream that is already open. A client that only closed its write side ignores it and keeps its place. One that left answers with a reset and is dropped at the next check. An HTTP/1.0 request is not probed and keeps its place.
- **Active prefill.** Every chat family also checks for a connection error between prompt chunks. Streaming replies include a `: prefill completed/total` comment at those boundaries. The counts refer to input tokens. Ignore comment lines when parsing events or timing the first output. A failed write or a reset stops the request at that boundary, before any output, and frees the engine for the next request. A client that closes only its write side can still read the entire response.
  - The check runs only where a chunk has already finished on the GPU, so it adds no GPU waits and leaves the chunk schedule and output IDs unchanged. A reset can still arrive during a chunk; it is seen at the next boundary.
  - The stopped prompt is never resumed as the live conversation. Each family keeps only the state that is still exact: Qwen4 and Inkling-2 keep snapshots and save points up to the reused prefix (Qwen4 also those taken during the stopped prompt), Glimmer can keep the last completed chunk ([details](muse-glimmer.md#conversation-reuse)), and parked conversations stay parked everywhere. Nemotron-H, NemoChonk and Qwen3.5 drop the conversation the prompt was extending, and Gemma 4 its live prefix; their next request on that conversation reprocesses it.
  - In an exclusive GPU window, `tests/prefill_cancel_test.py MODEL build/stream_cli build/stages.metallib` checks the engine side for any family with synthetic IDs, and `tests/prefill_cancel_http.py MODEL` the HTTP side.
- **Keep-alive.** Off by default. With `--queue-keepalive S`, a request with `"stream": true` that has waited S seconds gets the event-stream head and a `: queued N` comment, and another comment every S seconds, where N is the number of requests ahead of it. The 200 status is then already sent, so a later `queue_timeout` arrives as a `data: {"error": ...}` event, as a failure during generation does, and not as HTTP 503. Clients that act on the HTTP status should leave the option off. A full queue is still refused with HTTP 429, and ordinary requests never get early bytes.
- **Model switches.** A queued request for another registered model switches the engine when its turn comes. Clients that alternate between two models therefore pay a model load on each turn. A request that names no registered model uses the model that is active when it runs.
- **Other endpoints.** Health, catalog, queue and progress requests never wait here, nor do chat requests refused as malformed. Image, voice, video and `/v1/systemone` requests use the [lane coordinator](../src/server_lanes.c) as before. One that needs the GPU room held by the chat model waits for the running generation and normally takes the device before the next queued chat request, which then reloads its model.
- **Threads.** Each connection has its own thread, up to the queue depth plus 64. Beyond that, the accepting threads (`--parallel`) serve connections themselves and further connections wait in the listen backlog, as all connections did before. A waiting request keeps its parsed body in memory.

`GET /v1/quench/queue` reports the queue. It takes only the queue's own lock.

```json
{"object": "quench.queue", "running": true, "running_s": 12.4,
 "running_client": "127.0.0.1 my-tool/1.0", "waiting": 3, "waiting_clients": 2,
 "max_waiting": 64, "max_wait_s": 0.0, "served": 412, "rejected": 0,
 "timed_out": 0, "cancelled": 1, "last_wait_s": 3.1, "longest_wait_s": 41.7,
 "recent_request_s": 9.6}
```

`running_s` is the age of the running request, including model loading and any wait for a media lane. `served`, `rejected` (429), `timed_out` (503) and `cancelled` (client left) count since startup. `last_wait_s` and `longest_wait_s` are queue waits of requests that reached their turn. `recent_request_s` is the average behind `Retry-After`, weighted towards the latest requests.

The log has a line when a request queues (`queued CLIENT: N ahead, the running request (CLIENT) is S s old`), when one is refused or dropped, and `, queued S s` at the end of the usual line of a request that waited.

With a scripted engine in place of a model (20 ms a token, [`tests/server_stub_engine.c`](../tests/server_stub_engine.c)), client A sent six 100-token requests and client B one 8-token request 0.8 s later. These numbers show the order of service only; they say nothing about a real model's speed. Reproduce them on a model with [`tools/bench_fairness.py`](../tools/bench_fairness.py).

| Server (three runs each) | B's reply complete | A's requests finished before B | Slowest `/health` |
| --- | ---: | ---: | ---: |
| Before, one worker | 14.99–15.30 s | 6 | 10.7–13.3 s |
| Before, `--parallel 4` | 15.26–15.41 s | 6 | 7.8–7.9 s |
| Queue, one accepting thread | 1.99–2.03 s | 1 | 0.6–1.2 ms |
| Queue, `--parallel 4` | 1.98–2.02 s | 1 | 1.1–18.2 ms |

### Not yet: interrupting a running generation

The queue takes turns between requests. A long generation still runs to its end before the next client's request starts, so the default worst wait is one whole generation for each client ahead. Pausing a generation to run another client's request and then resuming it is not implemented, because a resumed generation cannot yet be shown to produce the same tokens.

- **What exists.** The resident state covers the prompt and all but the last output ID, and [parking](#qwen4-behaviour-and-limits) moves it to host memory when another conversation takes the device caches. A paused generation could be parked and later re-entered as a continuation of its prompt plus the output so far.
- **What is missing.** The decoding state of a request lives only inside its `qd_engine_stream` call: the position in the sampler's random sequence (the draw for an output depends on the seed and the output's index in the request), the presence-penalty history, the DFlash2 width and MTP draft state, and the last generated ID, which has not been fed yet. A second call would restart the sequence, forget the penalty history and feed that ID through prefill instead of a verification row. Step shapes matter: three continuation tests matched 24 of 24 IDs when replayed with the same one-row steps, and 5, 6 and 5 of 24 when the transcript was rebuilt in a batch ([engine audit](engine-audit.md)). An earlier experiment that interleaved generations through conversation continuation [changed three responses](tuning.md). Each of the seven adapters would need a pause and resume entry that saves this state, with a test that a paused greedy and a paused seeded generation match the uninterrupted ones ID for ID.
- **Cost of a switch**, from earlier measurements of conversation switches, not repeated here. On Qwen4 with a 65,532-ID prompt held, a short chat from another conversation reached its first text in 77 ms and the return to the long prompt reached its first tool fragment in 122 ms, against 11.469 s for a cold prefill; over 20 switches the medians were 55.1 and 120.9 ms ([measurements](engine-audit.md#keeping-untouched-pages-in-place)). Parking and restoring 16,384-ID conversations took 173 and 165 ms in two runs, each the sum over ten requests ([shared pages](qwen4-sparse-trials.md)). Gemma 4 switched between parked 3,932-token conversations in 86.8–94.1 ms to the first token, against 941.6–968.0 ms cold ([Gemma parking](google-models.md)). Keeping the state to resume that 65,532-ID prompt in full cost 75,791,504 bytes more host memory. A paused conversation has to fit under `--park-gib` (2 GiB for the local primary); one that does not would pay the full prefill when it resumes.
- **Sketch.** Interrupt only between verification blocks, only after a request has produced a set number of tokens while another client waits, never when the paused state would not fit in parking, and never across a model switch.

## Memory pressure

On macOS the server watches the system's memory-pressure level (`src/server_memory.c`) and frees host-parked conversations (`--park-gib`) for every family that parks them: Qwen4, Inkling-2, Nemotron-H, Gemma 4, Glimmer, Qwen3.5 and NemoChonk.

- **Warning.** Drops the least recently used parked conversations until at most half of their bytes remain, and always at least one. Qwen4 counts each shared page only once when it reports the bytes freed.
- **Critical.** Drops every parked conversation. Glimmer also stops taking new snapshots until its own pressure check at the start of a request finds the level normal again ([details](muse-glimmer.md#conversation-reuse)).
- **What stays.** The live conversation in device memory, its prompt snapshots and save points, and any request in flight. The next request on a dropped conversation prefills it again, starting from any matching snapshot that is still resident. Generated IDs are the same as for any other cold prefill with the same chunk boundaries.
- **When it runs.** Never during a request. An event that arrives while the generation lane is idle sheds at once. Otherwise the request that holds the lane sheds after its engine work ends and before it gives the lane back. If several events arrive in the meantime, the most severe one is applied. Each shed is logged, for example `memory pressure warning: shed 3 parked conversations (812.0 MiB)`.
- **Simulating an event.** `kill -USR2 PID` simulates a warning and `kill -USR1 PID` a critical event. `sudo memory_pressure -S -l warn` (or `critical`) raises the real system level.
- **Tests.** `make park-shed-test` checks the policy, a fake adapter and the scheduling with no model (portable). `make server-memory-http-test` sends the signals to `build/quench-server-stub` and checks that no shed overlaps a request. Both are CPU checks. The park tests for each family (`make parking-pages-test gemma4-park-test inkling2-park-test nemotron-h-park-test muse-glimmer-park-test qwen35-park-test nemochonk-park-test`) check their stores.

## Local text embeddings

On Apple silicon with macOS 27, a separate [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM/releases/tag/v0.21.0) library can serve [EmbeddingGemma 2](https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm/tree/8e39b14c46793eb93dbcda2aa21c6c7bf9779689) through [Core AI](https://developers.google.com/edge/litert/next/litert_lm_npu). Chat continues through the native Metal adapters. The default build and service need no LiteRT files.

Use the Core AI `.litertlm` checkpoint from that revision. The tested file has SHA-256 `8de99434743050c930be7ed9539f4bfc10720dd5da5aba7cf144f3ecc3a7bf4a`. Keep it in the model store. Install the C SDK and dispatch library once per build directory. The fetcher checks both archives against pinned hashes. Pass `--archives DIR` to use local copies of `CLiteRTLM_mac.xcframework.zip` and `litert_prebuilts.zip`. Keep `build/litert/` beside the lane library.

```sh
python3.15 tools/fetch_litert.py
make build/quench-server build/stages.metallib build/quench_embed_lane.dylib
weights="$HOME/models/embeddinggemma-2-740m-litert-lm/embeddinggemma-2-740m_coreai.litertlm"
# In an exclusive window, add these flags to your usual server command.
build/quench-server "$MODEL" --embedding-model "vectors=$weights"
```

The optional lane opens at startup and stays resident. It requests the Neural Engine. Core AI decides where individual operations execute. Allow extra unified memory for the model, its bundled encoders and runtime caches. A fresh process reached [2.07 GiB resident with an empty cache](benchmarks.md#core-ai-text-embedding-measurements) on the 48 GiB M5 Max. The LLM plan and GPU budget exclude this cost. `--plan` reports `embedding.planned=false` and `embedding.validated=false` without opening the library or weights. Startup fails if an explicitly requested lane cannot open. Set `QUENCH_COREAI_CACHE` to a writable directory to control where LiteRT caches compiled artifacts. Initial load and first use can each take several seconds.

`POST /v1/embeddings` requires the exact embedding ID. Use the [task prefixes](https://huggingface.co/google/embeddinggemma-2) appropriate to your index. The server passes text through unchanged. For example, compare the two returned vectors by dot product.

```sh
curl -sS http://127.0.0.1:8090/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"vectors","dimensions":256,"input":["task: search result | query: How often should I water basil?","title: Basil | text: Water when the soil surface feels dry."]}'
```

- Send one nonempty string or an ordered batch of up to 32 strings. Each string can use up to 32,768 UTF-8 bytes. The whole JSON body is limited to 256 KiB. The pinned Core AI file accepts up to 1,024 tokens per string including the model’s own special tokens. The lane rejects longer inputs with HTTP 400 and returns no partial batch. Split longer documents before indexing.
- Choose 128, 256, 512 or 768 dimensions (default). Each vector has unit length. `encoding_format` accepts `float` (default) or `base64` (little-endian float32). Results have zero-based indices. The C API supplies no token counts, so the response omits `usage`.
- A batch uses one handle and runs independently of the chat queue. A second simultaneous embedding request gets HTTP 429. Embeddings do not switch the active chat model or use its prefix cache.
- Use `make server-embedding-test` for the model-free HTTP checks. With the dependency installed, run `make server-embedding-gpu-test EMBEDDING_MODEL="$weights"` inside an exclusive GPU window to check retrieval, dimension prefixes and recovery after a failed batch.

## Image input

Check `/v1/models` for `image_input` in each model's `quench.capabilities`.
[Gemma 4 Unified](google-models.md#media-inputs) uses its own image and audio
projections and samples video frames. The rest of this section covers Qwen.
Quench checks the configuration and BF16 vision tensor headers before advertising
Qwen image support. Connectors cover Qwen4 35B-A3B oQ4 and Qwen3.5 0.8B, 4B and 9B
layouts. Text-only exports, Inkling and Nemotron cannot read images. Send
image bytes in a user message.

```json
{"messages":[{"role":"user","content":[
  {"type":"text","text":"What does the alert say?"},
  {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,BASE64_BYTES"}}
]}]}
```

Replace `BASE64_BYTES` with the file's base64 data. Inline static JPEG and
PNG are accepted. File paths and remote URLs are rejected. Send at most four
images, each up to 16 MiB decoded file size, 40 megapixels, 16,384 pixels per
side and 64:1 aspect ratio. ImageIO applies orientation and converts to sRGB.
The server resizes to a 32-pixel grid with up to 512 merged patches per image (256 for Dust).
Crop small text when necessary. Prompt usage includes those patches.

For media input, use `image_url` or `image` on an image-capable checkpoint.
The server returns HTTP 400 for unsupported content parts, including audio
and video on Qwen4 and `input_image` on Inkling.

The [vision encoder](adapter-qualification.md#image-encoder-timing) uses Metal Performance Shaders for linear projections
and Accelerate for attention. Set `QUENCH_VISION_BACKEND=cpu` before startup
to use Accelerate for projections too. This is also the fallback when Metal
vision setup is unavailable. The language decoder still requires Metal.

The active model caches the last four encoded images by processed pixels
and grid size. Changing models clears the cache. The next image request
under memory pressure clears it and skips insertion. The log shows feature
hits. Image requests recompute the language prompt and report zero cached
tokens because identical placeholder IDs can refer to different pixels.
Text requests keep their usual cache rules. The fixed-token CLI takes IDs only.

For explicit OpenCode model overrides, check context separately after changing hardware, weights, KV precision or server flags. Run `python3.15 tools/sync_opencode_images.py --context` to preview Qwen4 limits from the running server. Add `--apply` to set the input budget to context minus the configured output reserve. Run `opencode reload` when idle. At 131,072 positions with 16,384 reserved for output this gives 114,688 input tokens before the client's compaction buffer. Automatic summarization and file read policies belong to the client.

To update existing static overrides, preview with `python3.15 tools/sync_opencode_images.py`.
Use `--apply` and run `opencode reload` when idle. Discovered entries need no sync script.
Run `python3.15 tests/opencode_images_test.py` for the offline sync test.
Only matching entries in `providers.quench.models` are updated. Remove hooks
that replace image parts with text. Prior text summaries cannot recover pixels.

To add a family, register configuration, tensor checks and encoding in
`src/vision_adapter.c`. The decoder must also support its feature layout and
positions, and the chat template must preserve image order. The two Qwen
connectors share preprocessing, the encoder and merged patch positions.

## Qwen4 behaviour and limits

- **Sampling.** `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty` and `seed` are honoured; `temperature` 0 is greedy, and only `n=1` is supported.
  - **Defaults.** Without these fields, the server's `--temperature`, `--top-p`, `--top-k` and `--presence-penalty` apply.
    - Thinking replies use 0.6, 0.95, 20 and presence penalty 0. The checkpoint suggests 1.0, but drafts then match the sampled ID less often: at 36,000 tokens, 64 tok/s against 87 at 0.55 and 102 greedy.
    - Non-thinking replies: the checkpoint's 0.7, 0.8, 20 and presence penalty 1.5.
  - **Sampled verification.** MTP and DFlash2 use rejection sampling. Copied and bonus rows draw directly from the target. When only one copied ID fits, the sampler verifies the current token alone so both rows cannot share one output buffer. A fixed seed is useful for replay on the same build and settings. Changes to the drafter or random number indexing can change the sequence. See [DFlash2 checks](dflash-performance.md#checks-and-experiments).
  - **Target distribution.** Qwen4 and Inkling adjust each previously emitted ID once, including IDs accepted in the current block. Positive presence penalties discourage repeats and negative values encourage them. Filters apply in top-k, top-p, min-p order. The GPU's 64 candidates suffice only when omitted scores cannot affect the result. Otherwise the host reads the full BF16 row. Wide distributions can take longer. An unrestricted draw groups identical logits without sorting every ID.
- **Reasoning loop guard.** A reasoning that keeps restating the same lines is closed with `</think>`, and the model goes on to its answer; the log notes "reasoning loop closed".
  - **Rule:** of the last 40 sentences of two or more words, 36 repeat an earlier one.
  - **Calibration:** in 810 stored opencode reasonings it matched exactly the six that had looped (four had run to the 8,192-token limit) and none of the others.
- **One generation at a time.** Ready requests wait for the engine in the [request queue](#request-queue), which takes turns between clients and drops a waiting request whose client has left. During generation Quench checks for connection errors between verification blocks and stops on a failed write. A client can [close its write side](https://www.rfc-editor.org/rfc/rfc9112.html#section-9.6) after a complete request and still read the reply. A graceful disconnect can look the same until the server writes, so an abandoned nonstreaming request can run to completion. The write timeout is 30 seconds.
- **Context.** The default is 65,536 positions, or 131,072 for [eligible Qwen4 NVFP4 models](tuning.md#context-capacity). Use `--capacity 65664` for a full 65,536-token prompt with 128 output positions. For a 131,072-ID prompt plus 128 output positions use `--capacity 131200`. A prompt at or above capacity gets HTTP 400 with code `context_length_exceeded`. Otherwise the [HTTP budget](engine-audit.md#request-handling-and-model-lifetime) caps the reply at the remaining positions and counts the final generated ID. For example, a 131,071-ID prompt on the 131,072-position server allows one output ID. If both limits are present, `max_completion_tokens` takes precedence.
- **Decoding.** Qwen4 checkpoints with an MTP head default to depth-2 MTP, batched verification, the 32,768-ID draft vocabulary and copied drafts. The [mlx-lm text export](qwen4.md#mlx-lm-text-exports) has no MTP head and defaults to plain decoding. With `--dflash`, it proposes up to seven tokens and varies the number verified together. An end token (`<|im_end|>` or `<|endoftext|>`) is never accepted as a draft, so it is always the last ID and never fed to the trunk.
- **No match.** Qwen4 starts from an [empty prefix](native-engine.md#empty-prefix-resets) without clearing the full cache.
- **Greedy retries.** Immediately repeating the same prompt with the same greedy budget replays the prompt snapshot and regenerates the answer without parking the previous suffix. A disconnect or changed stop condition can shorten the suffix retained for the next turn. Sampling and different budgets still use normal parking.
- **Sampled retries.** An exact prompt snapshot needs scores to sample its first output. [If score allocation failed](engine-audit.md#qwen4-sampled-retries), Quench skips that exact snapshot for sampling. Greedy retries and longer prompts can still use its rolling state.
- **Prefix reuse.** The resident state covers the prompt and all but the last output ID. The engine also keeps snapshots for the four most recent prompts. It resumes at the deepest matching prefix. Only one conversation holds the device attention caches.
- **Parking.** Before a switch, Quench can save a conversation of at least 1,024 tokens in RAM. Qwen4 shares [complete 2,048-position pages](native-engine.md#parked-qwen4-pages) across parked histories when the prefix IDs and saved bytes match. If a short request will leave complete pages untouched, Quench [delays the copies](engine-audit.md#keeping-untouched-pages-in-place) until another request needs to write there. The byte limit still covers the reserved space. Other rows and rolling state stay private. The log counts shared pages once. The oldest eligible entry is evicted to fit `--park` (up to 16) and `--park-gib`. A conversation too large to fit on its own is skipped. Use `--park 0` to disable parking. This changes host storage only. [Measurements and rejected experiments](qwen4-sparse-trials.md).
- **Returning to a prompt.** When there is room under the byte limit, the server also keeps the longest eligible prompt snapshot with its saved scores. An exact match can [reuse the whole prompt after another conversation](engine-audit.md#returning-to-a-long-prompt). Quench regenerates the answer. Greedy retries with the same budget can replace the old suffix. Sampling and changed budgets keep that continuation available. If the server needs space for another conversation, it can release this optional snapshot first.
- **Save points.** The engine saves rolling state every 8,192 prefill positions and at eligible forks. A 40,000-token history rewritten after 20,000 tokens can resume at 16,384. The log identifies `parked` restores and `save point N`. Each DFlash2 snapshot includes a 10 MiB draft ring in addition to the DeltaNet and PLE state.
- **Log.** Each request logs:
  - the prompt, the reused positions and where they came from;
  - the time to the first token, and the tokens and their rate;
  - the finish reason and the sampling settings;
  - accepted of proposed drafts, then the copied drafts alone (accepted of proposed, and their blocks), and decode GPU time per token;
  - the parked conversations and how many prompt IDs the request shares with a held one.

  At 36,000 tokens decode GPU time is about 8.8 ms a token, against 5.5 on short prompts, so long-context decoding is limited by GPU work rather than host time. Attention over the selected keys (see [current status](qwen4-history.md#experiments-and-findings)) has since reduced it.

### Idle wake-up

After startup and each request that takes an engine ticket (including a model listing), a dedicated timer waits 750 ms between submissions until `--keep-warm` seconds have elapsed. Health checks and partially received requests do not renew the window. The timer uses the engine lock and skips generation, queued work and model changes. The dispatch calls `stage_warm_residency()` across all seven text adapters to keep the GPU awake, which can use extra power.

Set `QUENCH_PROFILE_WARM=1` to log the idle time and dispatch duration. In an exclusive window, run `python3.15 tests/server_warm_test.py MODEL` to check partial HTTP requests with one and four workers, expiry, reactivation and opt-out.

On the 48 GiB M5 Max (December 13, 2026), we alternated fresh processes in both orders against `07097f3`. Qwen4 oQ4 used NVFP4 KV, DFlash2 with four rows, capacity 131,072, 2,048-row chunks, four workers, `--keep-warm 6 --no-autotune --no-reuse`. After an initial request, we waited 0.16, 0.95, 1.15, 1.6, 2.2, 2.9 and 3.5 s between requests (reverse the last six in round two). [Client time](../tests/server_test.py) runs from loopback HTTP send through the first nonempty streamed delta. Each greedy request for `Reply with exactly the word: hello` used `reasoning_effort=none`, 30 input IDs, zero cached and two output IDs. All replies matched, thermal samples were nominal and the host recorded no swapouts.

| Timer | Follow-ups | Median (ms) | Maximum (ms) | Over 100 ms |
| --- | ---: | ---: | ---: | ---: |
| Listener poll, 1 s | 14 | 132.8 | 576.9 | 7 |
| Separate timer, 750 ms | 14 | 59.7 | 61.6 | 0 |

In a separate interval sweep with the same delays, the 1 s timer sometimes fired after compute went idle. A single dispatch took up to 521 ms at 1 s and under 1 ms at 750 ms. The 500 ms setting made 39 submissions against 25 at 750 ms with similar 58 ms client medians. Disabling the timer gave a 420 ms median. With one worker, MTP and BF16 at capacity 2,048, the worst follow-up took 298 ms at 1 s and 60.4 ms at 750 ms. These short tests do not measure power or sustained performance.

With the default 300 s window, a separate run on a warm file cache reached health and model discovery at 0.717 s from launch and first text at 0.780 s. A request after 20.1 s idle took 59.9 ms. The next idle period had 352 dispatches, the last after 299.576 s (the scheduler can extend a wait). After 308 s the client waited 430.8 ms, then 60.3 ms after a further 1.25 s. No swapouts occurred. The configured duration stayed unchanged.

## Pointing a client at it

OpenCode v2.6.0 and later support [gateway model discovery](https://opencode.ai/docs/providers/#gateway-model-discovery). Merge this entry into `providers` in `~/.config/opencode/opencode.json`. If you already use the Quench provider, just add `discovery`. Keep any custom names, limits or reasoning variants in `models`. Those entries take precedence and remain visible even if you remove a folder.

```json
{
  "providers": {
    "quench": {
      "name": "Quench",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8090/v1", "apiKey": "unused" },
      "compatibility": {
        "reasoningField": "reasoning_content",
        "streamUsage": true,
        "maxTokensField": "max_completion_tokens"
      },
      "discovery": { "format": "openrouter", "path": "/v1/opencode/models" }
    }
  }
}
```

The path is relative to the server origin. Replace `unused` with your configured key if required. Quench returns OpenRouter-format metadata locally. Chat still goes to the same Quench server. Only general chat models appear in this list. Dust's fixed single-turn protocol and separate media, embedding and classification lanes stay out of the picker. Capabilities include supported input types and tool calling. The output reserve is a quarter of the context, capped at 16,384 tokens.

OpenCode checks for changes every ten minutes and when its configuration changes. To check each side, compare `curl -fsS http://127.0.0.1:8090/v1/opencode/models` with `opencode models | grep '^quench/'`. The first request after a new drop can take longer while Quench checks the files.

## Tests

`make server-catalog-test` runs the directory discovery, queue and OpenCode HTTP checks with synthetic checkpoints and the scripted engine.

`make vision-input-test` runs CPU checks on the Mac. Add `MODEL=...` and
`IMAGE_REQUEST=...` to exercise the tower with a JSON array of messages
containing one inline image. Against a running Qwen4 server, use
`python3.15 tests/vision_server_test.py http://127.0.0.1:8090/v1 a.jpg "phrase in a" b.png "phrase in b"`
with two distinct screenshots. It checks malformed inputs, transcription,
streaming, a greedy repeat, two images in one request and text recovery. Keep the images local.

Start with the tokenizer, chat and loop checks. Reuse, parking, sampling, scratch and live server tests exercise the GPU. Follow the [working guide](../AGENTS.md) before running them. The Qwen4 stream tests do not substitute for the [DFlash2 replay checks](dflash-performance.md#how-to-reproduce).

| Command | Checks |
| --- | --- |
| `make tokenizer-test MODEL=... PYTHON=...` | `src/tokenizer.c` against tiktoken on every Unicode scalar in several contexts, 40,000 random strings, whitespace runs, the repository's sources and special tokens (1,152,267 cases), and every ID's bytes |
| `make nemotron-h-chat-test NEMOTRON_H_MODEL=... PYTHON=...` | CPU-only tokenizer and chat prompt parity against the checkpoint’s Hugging Face tokenizer and Jinja template, plus streamed response parsing |
| `make chat-test MODEL=... PYTHON=...` | `src/chat.c` + `src/chat_qwen4.c` rendering against `encoding_qwen4.py` (tools, tool-result reordering, efforts, preserved and dropped reasoning, JSON number and escape formatting, errors) and tool-call reading against `qwen4_detector.py` |
| `make provider-policy-test` | CPU checks for the table-driven per-family policy defaults, thinking/effort rules and model-specific validations in `src/provider_policy.c` |
| `make model-family-test` | CPU checks that every family in `src/model_family.c` is detected only from its own `config.json` shapes and has its policy and chat rows |
| `make generate-options-test` | CPU checks of `quench-generate`'s per-family draft defaults and option validation (`src/generate_options.c`) |
| `make server-plan-test` | CPU checks of the [memory decisions](#memory-planning): what loads, warns or is refused at startup and on a switch, the default capacity against the earlier rule on simulated Macs, and `quench-server --plan` on synthetic checkpoints (the first two also run in `make portable-test`) |
| `make server-queue-test` | CPU checks of the [request queue](#request-queue) (`src/server_queue.c`): arrival order within a client, turns across clients, the predicted position against service over 4,000 random steps each with and without background requests, no starvation under a burst, depth and wait limits, cancellation, client identity, and threads passing through the gate (also in `make portable-test`) |
| `make mistral5-server-test PYTHON=...` | The Mistral 5 chat path through the real HTTP code with no weights and no GPU (`build/quench-server-stub`, NemoChonk's `params.json` and `tekken.json`): rendered prompts against mistral-common 2.0.0rc1 for system, two turns, every effort name and tools; refusals; parsed reasoning, content and tool calls, streamed and not; stops; switching and the prefix reuse flag. `PYTHON` needs mistral-common |
| `quench-build gpu --consumers-paused -- build/venv/bin/python -I tests/nemochonk_server_test.py [--tts DIR]` | A private server with the primary and NemoChonk: chat, streaming, cached second turn, a tool round trip, a seeded retry, Qwen3-TTS's 503 beside it, switching back and `/health` |
| `make server-queue-http-test` | The queue through the real HTTP path with no model and no GPU: `build/quench-server-stub` is `src/server_main.c` over a scripted engine. Checks unchanged single-client replies, order of service, health and status during a generation, a queued model load, 429 and 503 with `Retry-After`, a queued client that leaves or only closes its write side, keep-alive comments and Glimmer-only OpenCode priority |
| `python3.15 tools/bench_fairness.py MODE --url URL --model ID` | Against an isolated server: `replies` records a fixed set of replies to compare between builds, `fairness` times a short request behind another client's burst and `/health` meanwhile, `limits` fills the queue |
| `make server-lanes-test` | CPU concurrency tests for `src/server_lanes.c` & `src/server_media.c`: simultaneous within-budget overlap, 3-lane video eviction, solo oversize admission, keep-warm locking, base64 codec, multipart WAV parsing, and CoreGraphics I2V image normalization |
| `make voice-lane-test` | CPU check for `build/quench_voice_lane.dylib` ABI and the Qwen3-TTS lane without a GPU (opening, voice checks, sentence splitting); pass `TTS_DIR ASR_DIR` for live Supertonic → Qwen3-ASR CPU round-trip |
| `quench-build gpu --consumers-paused -- python3.15 tests/multimodal_server_test.py` | Exclusive GPU test verifying 3-way simultaneous chat + image + voice (TTS→ASR), tiled 2K (`2048×2048`) FLUX.2 Klein, and LTX-2.5 two-stage video with auto-eviction and LLM reload |
| `quench-build gpu --consumers-paused -- python3.15 tests/video_i2v_test.py` | Exclusive GPU test verifying LTX-2.5 `mlx-q6` / `768×512` defaults, `"quality"` presets, one-shot `init_image: "flux2-klein"` → LTX-2.5 (`quality: "high"`), and explicit aspect-cropped `image_b64` data-URI I2V |
| `make reuse-test MODEL=... PYTHON=...` | `qd_engine_stream` with reuse against a fresh engine with the same prefill chunk boundaries: snapshot reuse, an exact repeat, a cancelled request, an unrelated prompt in between, and continuing from the output (against one-row prefill of it) |
| `python3.15 tests/prefill_cancel_test.py MODEL build/stream_cli build/stages.metallib [CHUNK]` | Exclusive GPU window, any chat family. A prompt extending a conversation is cancelled at its first prefill boundary. A branch of that conversation, the full cancelled prompt and the first prompt again must match a fresh engine ID for ID, with chunks broken where the reused state ended. Also checks the reported boundaries. |
| `python3.15 tests/prefill_cancel_http.py MODEL [--chunk N] [-- SERVER ARGS]` | Exclusive GPU window, any chat family. Starts its own server on port 18197 and checks `: prefill` comments on a half-closed stream, a reset during prefill and unchanged greedy replies afterwards. Boundaries are bounded by the chunk in the server's memory plan line: `--chunk` applies only to Qwen4, the other families keep their own prefill chunk. |
| `make park-shed-test server-memory-http-test` | CPU checks of [memory-pressure shedding](#memory-pressure): policy, scheduling, and the stub server never shedding during a request |
| `make parking-pages-test` | CPU check for page ownership, cache byte mismatches, partial restores and eviction. No model or server interruption required. |
| `make park-test MODEL=... PYTHON=...` | Exclusive GPU window. Includes shared NVFP4 branches, exact byte and slot limits, eviction and restoration. Save points: a prompt sharing 9,000 IDs of a 12,000-ID conversation restarts at 8,192 from the device or from parking, with the IDs and draft statistics of a fresh prompt; a rewritten 40,000-ID history restarts at 16,384. Two conversations alternating through one engine with parking give exactly the IDs and draft statistics each gives continued alone; a too-small budget parks nothing; one slot alternates two conversations and keeps only the newest; at about 2,000 and 10,000 IDs per conversation; then four interleaved conversations, the main one growing to 40,000 IDs, each turn continuing from its own state |
| `make chat-request-test` | CPU checks for request validation and stop strings across chunk boundaries, overlaps and UTF-8 |
| `make qwen4-sampler-test` | Host-only checks of full and shortlisted target distributions, wide ties, signed penalties and residual draws |
| `make sampling-test MODEL=... PYTHON=...` | Sampling with `top_k` 1 gives the greedy IDs; a seed fixes the output and another changes it; an exact repeat samples the same IDs; a large presence penalty avoids repeats; a prompt leaving a held conversation keeps a save point there, and the next one restarts from it with a fresh engine's IDs |
| `make loop-test` | The reasoning loop guard finds restated lines and passes varied reasoning, lists and repeated code lines |
| `make scratch-test MODEL=... PYTHON=...` | Graph scratch over a 93-turn conversation growing to 60,000 positions with turns of 20–1,800 new IDs: at most 1.30 GiB (before rounding scratch sizes it reached 14 GiB by 36,000 positions and the GPU ran out of memory) |
| [`tests/adapter_switch_test.py URL`](../tests/adapter_switch_test.py) | Start an isolated server with the [switch test catalog](adapter-qualification.md#conversation-state-and-switching). Check failed requests, streamed replies, explicit selection and same-model cache reuse. |
| `tests/server_test.py URL` | A running server: plain and streamed replies, a tool call and its follow-up turn, a stop string, errors, a client leaving mid-stream, and a 36,000-token tool-style prompt with its follow-up |

The Python is the oMLX environment, which has tiktoken (`$PY` in the [Step 2 handoff](step2-handoff.md#reproduce-the-archived-step-2-environment)).
