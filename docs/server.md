# Chat server

`build/quench-server` serves OpenAI-compatible chat completions alongside optional image, voice (TTS/ASR) and video lanes from local checkpoints. Every connection is read on its own thread, so health, catalog, queue and progress checks answer while a model generates. Chat generation, streaming and LLM switches stay serialized on `QL_LANE_LLM`, and requests waiting for it take turns in a [fair queue](#request-queue), while image (`QL_LANE_IMAGE`) and video (`QL_LANE_VIDEO`) lanes coordinate through `--gpu-budget-gib` (overlapping when combined footprint fits and auto-evicting idle conflicting lanes otherwise) and CPU/ONNX voice lanes always run concurrently. [Qwen3-TTS](qwen3-tts.md#stage-d-server-voice-lane) runs its talker on Metal outside the budget, after checking the process's Metal headroom. Image and video requests wait for running speech, unload it and hold new speech back until they finish. See [Qwen4 tuning and overrides](tuning.md) for first startup and manual settings. Tokenization, rendering, generation and streamed response parsing run natively. The [adapter matrix](runtime.md#running-a-model) lists the formats supported for chat.

For [spoken replies](speech.md), use `build/quench-speech --gemma input.wav output.wav` with the registered Gemma checkpoint. For English conversation, [install Qwen3-ASR](speech.md#start-a-conversation) and use `build/quench-speech --listen`, adding `--headphones` with a headset. The client detects turns, transcribes locally and sends text to Qwen4 by default. Use `--model ID --listen` for another registered chat model or `--gemma --direct --listen` to send audio. The client synthesizes the response locally. The standalone Fish path does not use this server.

## Run

[`quench serve MODEL`](commands.md#start-the-server) starts this server with a matching draft model and a context that fits. Call `quench-server` directly to choose everything yourself. `quench-server --help` groups the same options.

For a standalone instance on a free GPU, use the following commands. If a background service already holds the GPU, follow the [GPU procedure](../AGENTS.md) before launching a second process.

```sh
make build/quench-server build/stages.metallib
build/quench-server Qwen4-35B-A3B-abliterated-oQ4-mtp --port 8090
```

`MODEL` is a model folder, or the name of a model in [Quench's folder or another app's](commands.md#where-models-are-found). An existing folder in the working directory comes first. `quench-generate` takes `MODEL` the same way.

| Option | Default | Meaning |
| --- | --- | --- |
| `--host`, `--port` | 127.0.0.1, 8090 | Listening address, IPv4 only. Read [who can use the server](#who-can-use-the-server) before opening it to other computers |
| `--allow-origin ORIGIN` | none | Let web pages of this origin, such as `http://localhost:3000`, use the server, and answer requests addressed to its host name. Repeat it for up to 16 |
| `--model-name` | model folder name | Primary model ID in `/v1/models` |
| `--models-dir DIR` | off | [Discover additional chat checkpoints](server-api.md#discover-chat-checkpoints-on-disk) on demand |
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
| `--embedding-model [NAME=]FILE` | none | Register one [EmbeddingGemma 2 text encoder](server-lanes.md#local-text-embeddings). The ID defaults to the filename. |
| `--embedding-lane-lib PATH` | beside the executable | Override the path to `quench_embed_lane.dylib` |
| `--image-lane-lib`, `--voice-lane-lib`, `--media-bin` | beside the executable | Override paths to `quench_image_lane.dylib`, `quench_voice_lane.dylib`, and `quench-media` |
| `--plan-memory-gib GIB`, `--plan-gpu-family N` | this Mac | With `--plan`, plan for a Mac with this much memory or this [Apple GPU family](hardware.md) |
| `--no-dspark` | off | Skip the DSpark draft of Inkling-2 (`mtp.safetensors`, or a GGUF [companion](runtime.md#companions-of-inkling-2)) and keep copied drafts |
| `--nemo-mtp [NAME=]N` | off | Draft 1, 2 or 3 tokens per step with a registered [NemoChonk](nemochonk.md#mtp-drafts) model’s MTP head. The target verifies each draft. A GGUF model needs its head in `companions/`. Omit the option to keep copied drafts. A name selects a single registration. |
| `--strict-model` | off | Reject unregistered chat model names before switching or rendering |
| `--cache-tokenizers` | off | Retain a tokenizer per successfully loaded model until shutdown |
| `--api-key KEY`, `--api-key-file PATH` | none | Require `Authorization: Bearer KEY` or `x-api-key: KEY` |
| `--capacity [NAME=]N\|max` | [Automatic per model](tuning.md#context-capacity) | Context positions, prompt plus output, up to the [model's own maximum](memory-planning.md#longest-context). `max` takes the [most that fits](#memory-planning) |
| `--dflash DIR` | off | Use a matching DFlash2 assistant for the primary Qwen4, [Muse Glimmer](muse-glimmer.md#native-dflash-2), [LFM3](lfm3.md) or [Qwen3.8 27B](server-api.md#qwen38-27b-with-a-dflash2-draft) model, or [Google's draft model](google-models.md#draft-model) for Gemma 4 |
| `--alt-dflash NAME=DIR` | off | Configure a drafter for one registered Qwen4, Muse Glimmer, LFM3, Qwen3.8 27B or Gemma 4 alternate, by its exact model ID. Order is independent of `--alt-model`. |
| `--dflash-max-rows [NAME=]N` | 8 for Qwen4, Qwen3.8 27B and Gemma 4, 16 for Muse Glimmer ([5 on scalar kernels](optimization-policy.md#local-calibration)) and LFM3 | Limit how many rows of the target one drafted step checks: 3–8 for Qwen4, 2–8 for Qwen3.8 27B and Gemma 4 or 2–16 for Muse Glimmer and LFM3, including the pending token. Omit the name for the primary. Named limits affect only the selected DFlash2 registration. The limit for copied drafts stays separate. Muse Glimmer matches plain decoding exactly only [up to five rows](muse-glimmer.md#native-dflash-2), and Qwen4 on M5 and later [up to six](qwen4.md#checking-seven-or-eight-tokens). The cap controls verification work independently of reasoning effort. |
| `--bulk-copy` | off | On Qwen4 models with DFlash2, verify [long copied runs](copy-drafts.md#bulk-copies-with-dflash2) 64 or 128 IDs at a time. Greedy text can differ from plain decoding at near ties. |
| `--omlx-tool-descriptions` | off | Fill absent descriptions on top-level Qwen4 tool parameters with an empty string for the [pinned tool test](archive/dflash-performance.md) |
| `--no-reuse` | reuse on | Start every request with an [empty prefix](native-engine.md#empty-prefix-resets) and disable the in-memory segment cache |
| `--chunk N` | Adapter default or [local calibration](optimization-policy.md#local-calibration) | Pin prompt tokens per step for all models, up to 2,048 |
| `--no-autotune` | tuning on | Ignore saved [tuning](tuning.md) profiles and skip calibration |
| `--explain` | off | Print the settings tuning applied |
| `--optimize MODE` | `auto` | Tuning objective: `auto`, `latency`, `throughput` or `memory` ([tuning](tuning.md)) |
| `--park N`, `--park-gib [NAME=]GIB` | 8, 8 | Conversations kept in host memory when another takes the caches over, and the memory they may use; `--park 0` turns it off |
| `--early-prefix-mark` | off | Save a [complete prompt chunk](server-api.md#experimental-early-prefix-checkpoint) for requests that change the end |
| `--record DIR` | off | Save each chat for [`quench replay`](commands.md#replay-recorded-chats). Full prompts and replies are stored unencrypted in this absolute folder |
| `--park-dir DIR`, `--park-disk-gib GIB` | off | [Keep the prompt cache across restarts](#keep-the-prompt-cache-across-restarts), up to this much disk space. Works with Qwen4, Inkling-2, Nemotron-H, Qwen3.5, Gemma 4, NemoChonk and Muse Glimmer. Prompt IDs and KV data are stored unencrypted. Needs `--early-prefix-mark`, reuse and parking, and excludes the Glimmer pair below |
| `--qwen4-park-tokens N` | off | Save Qwen4 prompt checkpoints in steps of 8,192 tokens up to N. Use a multiple of 8,192 up to 1,048,576 with `--park-dir` and `--park-disk-gib` |
| `--glimmer-prefix-dir DIR`, `--glimmer-prefix-gib GIB` | off | Save [Glimmer restart checkpoints](muse-glimmer.md#restart-checkpoints) with unencrypted prompt IDs and KV data in a private directory |
| `--save-conversations` | off | Save [whole Glimmer conversations](#save-whole-glimmer-conversations) in the same place. **Prompts, replies and tool results are stored unencrypted, so make sure the disk is encrypted** |
| `--keep-warm S` | 300 | During the first S idle seconds, submit a small GPU dispatch every 750 ms to reduce [wake-up delays](server-lanes.md#idle-wake-up). Use 0 to turn it off |
| `--reasoning-budget auto\|coding\|N\|unlimited` | native | Use [model-specific defaults](commands.md#reasoning-defaults) for short answers or coding, a numeric target or native settings. A number requires a Qwen4 primary and applies only to Qwen4 models. Cannot be combined with `--adaptive-reasoning` or `--step-reasoning`. |
| `--adaptive-reasoning`, `--step-reasoning` | off | Use the Qwen4 [request classifier](server-api.md#experimental-qwen4-reasoning-budgets) for routine first turns (`auto`) or include tool steps and a file lookup reminder (`steps`). Other models ignore these flags. |
| `--compact-opencode-tools` | off | Shorten OpenCode's known [tool descriptions](server-api.md#experimental-opencode-tool-descriptions) for Qwen4 and Muse Glimmer |
| `--stable-tool-context`, `--no-stable-tool-context` | on | [Sort function catalogs and shorten repeated full file reads](server-api.md#experimental-stable-tool-context) in the model's prompt. `--no-stable-tool-context` keeps the checkpoint's original order and full reads |
| `--defer-opencode-background` | off | Let foreground requests pass queued OpenCode titles and checkpoints for a named Glimmer model. See [request queue](#request-queue) |
| `--preempt`, `--no-preempt` | off | Pause a running text generation at a completed verification block when another client waits on the same model, then resume with identical output IDs ([details](#pausing-a-running-generation)). Background requests yield immediately to foreground arrivals; foreground requests yield after `--preempt-slice-s` |
| `--preempt-slice-s S` | 0.5 | Minimum run slice in seconds (0.05–60) before a foreground request yields to another client waiting on the same model |
| `--preempt-max-gib GIB` | 2.0 | Maximum host bytes per paused `qd_turn_state` snapshot (0 for no cap, up to 64 GiB); requests exceeding it continue uninterrupted |
| `--queue-depth N` | 64 | Chat and model-load requests that may wait for the engine in the [request queue](#request-queue), 0–256. One more is refused with HTTP 429 |
| `--queue-wait S` | 0 (no limit) | Longest wait in that queue, 0.1–86,400 seconds, before HTTP 503 |
| `--queue-keepalive S` | 0 (off) | Send a waiting streaming request the event-stream head and a comment every S seconds. Changes how a later queue timeout is reported |
| `--parallel N` | 1, or 4 with media or Decision lanes | Threads accepting connections, 1–8. Each connection gets its own thread, so this matters only [past the thread limit](#request-queue) |
| `--kv-cache [NAME=]bf16\|nvfp4\|q8\|k8v4` | bf16 | KV precision: `nvfp4` on Qwen4, Qwen4-Exp, Inkling, Nemotron-H and Qwen3.5; `q8` (group-32 INT8) and `k8v4` (Q8 keys, NVFP4 values) on Qwen4, Nemotron-H, Qwen3.5 (`head_dim 256`), Qwen3 and Llama 3 (`head_dim 128` GQA). Qwen3.5 takes `nvfp4` only as the primary or when named (`NAME=nvfp4`); a server-wide `nvfp4` leaves Qwen3.5 alternates on BF16. Qwen3.5 and Nemotron-H with quantized KV decode without copies. Other families use BF16. Quantized KV shrinks K/V storage; other state and parked snapshots have separate costs. |
| `--kv-profile FILE` | off | [Measured KV choice](#measured-kv-choice) for a Qwen3.5 primary: BF16 when comfortable, otherwise qualified Q8 |
| `--expert-memory [NAME=]auto\|all\|GIB` | auto | Memory for experts on MoE families with [SSD expert paging](ssd-experts.md) (measured on NemoChonk, wired for eight families). The others are read from the SSD. `auto` keeps all experts in memory when the model fits, and otherwise as many as fit comfortably |
| `--prefill [NAME=]auto\|bf16\|int8` | bf16 | [Prompt precision](int8-prefill.md) for Qwen4, Muse Glimmer, Qwen3.5, Gemma 4 and the shared decoder. `int8` rounds the inputs of prompt projections to 8 bits, which an M5 multiplies faster. `auto` does so on an M5 or newer with macOS 27 and keeps BF16 elsewhere. The log's `serving` line names the precision in use |
| `--temperature`, `--top-p`, `--top-k`, `--presence-penalty` | see [Sampling](#sampling) | Sampling for requests that leave it out |
| `--repetition-penalty X` | 1.1 for LFM3, else off | [Repetition penalty](#repetition-penalty) for requests that leave it out; 1 turns it off |
| `--metallib PATH` | beside the executable | Metal library |

For the earlier Qwen4 BF16 configuration, setup took about 1–3 s. The process footprint at full capacity is about 5–6 GiB on top of the mapped checkpoint, plus parked conversations. Only one engine fits on the GPU at a time.

### Tokenized chat segments

This is reuse across requests. The separate [tokenizer trial](performance-trials.md#tokenization)
measured repeated pieces within a single call.

Qwen4, Qwen4-Exp, Inkling-2, Muse Glimmer, Mistral 5 and Mistral Small 4 can reuse token IDs for unchanged
segments of the last rendered request. Each segment must match at the same
position, byte for byte, with the same special-token handling. Chat and
`/v1/messages/count_tokens` each retain at most 2 MiB of text, IDs and index
data. Prompts over 4,096 segments are not saved. Switching tokenizers clears
the corresponding cache. These caches never write to disk. Use `--no-reuse`
to turn both off.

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

### Measured KV choice

`--kv-profile FILE` is opt-in for a Qwen3.5 primary with `head_dim 256`.
At startup the server keeps BF16 if it leaves an eighth of the working set
free after accounting for other apps. Otherwise it uses Q8 only if the same
headroom remains and the local retrieval trials passed. If neither fits, or
the report is missing, stale or failed, startup stops even with
`--allow-overcommit`. Without a profile the usual defaults apply.

```sh
make all build/stages.metallib build/chat_cli
python3.15 tests/long_context_test.py build/kv.json MODEL --qualify-kv --capacity 8192 --dry-run
# On a managed Mac, pause consumers and drain the queue first.
quench-build gpu --consumers-paused -- sh tests/qwen35_gpu_guard.sh \
  python3.15 tests/long_context_test.py build/kv.json MODEL --qualify-kv --capacity 8192
build/quench-server MODEL --capacity 8192 --no-autotune --kv-profile build/kv.json --plan
```

Use a new file outside the checkpoint. The trial needs room for BF16 too.
It asks two numeric definitions from repository text near 2,048 tokens,
half capacity and capacity minus 64. Both cold servers must return only the
correct pair in order, finish normally and emit identical greedy token IDs
on all three prompts. The last check simulates less free memory and checks
the automatic Q8 server. `quench.kv_retrieval_tokens` in `/v1/models` is the
longest prompt tested, **not** a guarantee for other tasks, sampling or every
length. The profile stores prompt hashes, lengths, results and synthetic
answer IDs, not the prompts. Use only trusted, locally generated reports.

Remove `--plan` to serve. Use the same model, server build, Metal library,
OS, GPU and numeric capacity (at least 8,192), default policy, `--no-autotune`,
BF16 prefill and 2,048-row chunks. Do not set a primary or global `--kv-cache`,
expert budget, DFlash draft or Qwen3.5 kernel overrides. The server rejects
client attempts to change that capacity. Precision stays fixed for the
process, and recordings pin the selected format instead of the profile path.

### Memory planning

The [catalog planning trial](performance-trials.md#planning-time)
timed `--plan` in fresh processes. Its elapsed times exclude listening
for requests, loading the selected model and generating the first reply.

The server plans each LLM with the [memory planner](memory-planning.md) behind `quench check`, using the capacity, chunk, KV format and drafts it opens the model with. Plans read `config.json` and the safetensors headers only ([`src/server_plan.c`](../src/server_plan.c)).

- **Startup.** Before anything is opened the log gets one line for the primary:

  ```
  memory plan for Qwen4-35B-A3B-abliterated-oQ4-mtp: 24.72 GiB of a 37.44 GiB GPU working set (weights 19.62, drafts 0.50, state 0.35, KV 2.97, scratch 1.28) at 131072 positions, chunk 2048, KV bf16, drafts dflash2: fits; up to 131072 positions fit; the model's own maximum is 1048576
  ```

- **An explicit `--capacity` that does not fit stops the start.** The message gives the shortfall and the longest context that fits. Exit status is 1.
- **`--capacity max` takes the longest context that fits with room to spare**, an eighth of the working set, or the longest that fits at all when there is no such room. It counts the memory that other apps hold when the server starts, but never goes below the default. The log says what it chose. It plans the model alone, so with image or video lanes a smaller number leaves them space. The start stops when nothing fits or the model cannot be planned.
- **A `--capacity` past the model's limit stops the start.** The message names the model's own maximum, the most Quench runs it at and the longest context that fits this Mac. Exit status is 2. When the value was given for every model, an alternate that allows less opens at its limit with a warning. An alternate that `max` cannot plan keeps its default.
- **The default capacity never changes by itself.** A client can [choose another](server-api.md#selecting-a-model) for a model while the server runs. The default is 65,536, 32,768 for Qwen4-Exp and the families on the shared decoder, or 131,072 for [eligible Qwen4 with NVFP4 KV](tuning.md#context-capacity). When the plan says it does not fit, the server warns, names the capacity that would, and starts as before.
- **A switch is refused before anything is closed.** The plan is compared with the GPU working set less what the image and video lanes hold after the lane coordinator's own evictions. When it does not fit, the request gets HTTP 503 with `"code": "insufficient_memory"` and the shortfall in the message. The active model keeps serving. Reloading the model that was already active is not checked.
- **`--allow-overcommit`** turns both refusals into warnings. Metal's working set is a recommendation, and the Qwen4 plan runs up to 2.4% high at long contexts, so a refusal near the limit may be loadable.
- **A model without a plan loads as before**: an unknown family, a checkpoint the adapter's own check refuses, a default capacity past the model's own maximum, or a Mac whose memory cannot be read. The startup line then reads `memory plan for NAME: none (reason)`.

Each LLM in `/v1/models` has `quench.memory` once it has been planned:

```json
"memory": {"planned_bytes": 26543620096, "working_set_bytes": 40200896512, "verdict": "fits",
           "max_capacity_fits": 131072, "max_capacity_tight": 131072}
```

`verdict` is `fits`, `tight` or `does not fit` against the working set alone, as in `quench check`. The primary is planned at startup and the alternates on a background thread right after, so the endpoint only reads cached values. An entry without a plan has no `memory` object. `quench.model_max_context` beside it is the model's own maximum (`max_position_embeddings`), which can be more than Quench runs or this Mac holds.

The lane coordinator admits and evicts LLM slots using the cached planner total (`qs_lane_bytes` in `src/server_plan.c`) once planned, falling back to `1.25 × safetensors + 0.5 GiB` only for unplanned models or before the background alternate plan completes. This avoids counting disk-backed tables (such as Qwen4's 12 GiB PLE tables) as GPU RAM.

`quench-server MODEL ... --plan` takes the same arguments as a real start and prints the plans without opening a model, lane or stage device. It reads this Mac's limits from the Metal device, as `quench check` does, and reports the stage device's verdict on the GPU ([hardware support](hardware.md)) as `hardware.gpu_support` (`supported`, `unverified`, `unsupported` or `unchecked`) with its one-line reason. Exit status is 1 when the server would refuse to start: a primary whose explicit capacity does not fit, or a GPU the engine refuses.

```sh
build/quench-server Qwen4-35B-A3B-abliterated-oQ4-mtp --dflash Qwen4-35B-A3B-Dflash2 --capacity 131072 --plan
build/quench-server gemma-4-26b-a4b-it-4bit --plan --plan-memory-gib 24 --plan-gpu-family 10
```

### Sampling

A request's own `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty` and `seed` win over the server's options, which win over the family's defaults in [`src/provider_policy.c`](../src/provider_policy.c). Temperature 0 is greedy, and so is a request's `top_p` of 0.

#### Repetition penalty

`repetition_penalty` divides the logit of every token already in the prompt or the reply by this number, or multiplies it when the logit is negative. It must be at least 1, and 1 turns it off. A token counts once however often it occurs. It is applied before the presence penalty, which counts the reply only.

- Check for `repetition_penalty` in the model's `quench.capabilities` at `/v1/models`. All current chat families except NemoChonk apply it.
- Qwen4 and Inkling-2 now honor explicit values above 1. If your client sent a value that older builds ignored, set it to 1 for the old behavior. With it enabled, the target checks the full vocabulary before truncation. During draft verification only earlier accepted IDs count toward the reply. An exact prompt hit or a resumed turn still counts the whole prompt.
- Only [LFM3](lfm3.md) has it on by default, at 1.1. Set it to 1 for verbatim copies or field extraction. [A higher value can penalize the answer itself](experiments.md#repetition-on-speculative-targets).
- At temperature 0 the reply takes the best token after the penalty.
- With both penalties, no grammar or `top_k`, and `0 < top_p < 1`, the stream sampler can [group equal scores](experiments.md#grouping-penalized-scores) on vocabularies of 4,096 or more IDs.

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

A LaunchAgent starts the server at login and restarts it if it stops. This one serves one model from a Homebrew install. Put the name of an [installed model](commands.md#where-models-are-found) in place of `gemma-4-12B-it-4bit`, and any label you like in place of `local.quench.server`, in the file's name too. launchd doesn't expand `~`, so the shell fills in your home folder here:

```sh
mkdir -p ~/Library/LaunchAgents
cat > ~/Library/LaunchAgents/local.quench.server.plist <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>local.quench.server</string>
  <key>ProgramArguments</key>
  <array>
    <string>/opt/homebrew/bin/quench</string>
    <string>serve</string>
    <string>gemma-4-12B-it-4bit</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>$HOME/Library/Logs/quench-server.log</string>
  <key>StandardErrorPath</key>
  <string>$HOME/Library/Logs/quench-server.log</string>
</dict>
</plist>
EOF
plutil -lint ~/Library/LaunchAgents/local.quench.server.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.quench.server.plist
```

The log is `~/Library/Logs/quench-server.log`. Killing the PID only restarts the server. Use `launchctl` to manage it (and pause consumers / drain requests before restarting, since restarting discards cached conversations unless [Glimmer's are saved](#save-whole-glimmer-conversations)):

- Stop and unload: `launchctl bootout gui/$(id -u)/<label>`
- Load and start: `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/<label>.plist`
- Restart, for example after an update: `launchctl kickstart -k gui/$(id -u)/<label>`
- Apply a changed plist: unload, then load

With build routing configured, `quench-build restart --consumers-paused` wraps draining and restarting. Check health and the effective catalog (including per-model `context_length`, `quench.kv_cache`, `quench.capabilities` and `quench.memory`) after startup or recalibration:

```sh
curl -fsS http://127.0.0.1:8090/health
curl -fsS http://127.0.0.1:8090/v1/models
```

In [the catalog implementation](../src/server_catalog_http.c) and [provider policy table](../src/provider_policy.c), `quench.capabilities` describes adapter features, with media inputs filtered by connector availability and `int8_prefill` by this Mac's GPU. Read `kv_cache` for the selected format and `draft_mode` on the active entry for the running method. An inactive DFlash2 entry without an explicit cap reports its family's limit (16 for Muse Glimmer and LFM3, 8 for the others) until it loads. For greedy helper calls, send `"temperature": 0`; requests that omit sampling fields use the active model's [sampling defaults](server-lanes.md#qwen4-behaviour-and-limits).


> Companion documents: [chat & adapter API](server-api.md) · [embeddings, image input and Qwen4 limits](server-lanes.md).

## Who can use the server

By default only programs on this Mac can connect, and they need no key. `--host` opens the server to other computers. Set `--api-key` when you use it. Requests travel unencrypted, so on a network you do not trust, put a tunnel or a TLS proxy in front.

**Web pages** get HTTP 403. A browser sends a page's requests from your Mac, so any site you visit could otherwise use your models and read the replies. To use a web app, allow its origin, which is its address up to the port:

```sh
build/quench-server "$MODEL" --allow-origin http://localhost:3000
```

The log names the origin of a page it refuses. Some desktop apps are web pages inside and send one too, such as `app://obsidian.md`. A page opened straight from a file has no origin to allow, so serve it from a local address.

**Host names** work the same way, because a hostile site can point its own name at your Mac. The server answers requests addressed to `localhost`, a loopback address or the `--host` address, and with `--host 0.0.0.0` also to the address the client connected to. Any other name gets HTTP 403 until you allow it with `--allow-origin http://NAME:PORT`. Examples are `host.docker.internal` from a container, a `.local` name, a name or address that Tailscale forwards, and the public name of a tunnel.

Tools that are not web pages, such as OpenCode, Codex, Claude Code and curl, send no `Origin` header and need nothing. The rules are in [`src/server_access.h`](../src/server_access.h), and [SECURITY.md](../SECURITY.md) lists what else the server exposes.

The server checks the page, the host name and the key before it reads a request's body. A request has 60 seconds to arrive, plus one for every 16 KiB of it, and gets HTTP 408 when it falls behind.

## Request queue

Chat completions and `POST /v1/models/load` share one engine, so they run one at a time. A request that arrives while another holds the engine waits in a queue ([`src/server_queue.c`](../src/server_queue.c)). By default a request that finds the engine free does not wait and is handled exactly as before the queue existed, with the same tokens, sampling, caches and response.

- **Default order.** Within a client, requests run in arrival order. Across clients the server takes turns. A client joins the round behind the clients already waiting, each turn runs one request, and a client with more requests waiting goes to the back of the round. The client whose request is running rejoins the round when that request ends, behind every client that arrived meanwhile. So a request waits for at most one request from each client ahead of it, however many requests those clients have queued.

  | Arrivals while a request from A runs | Order served |
  | --- | --- |
  | A sends a2, a3, a4 and a5, then B sends b1, then C sends c1 and c2 | b1, c1, a2, c2, a3, a4, a5 |

- **OpenCode background work.** With `--defer-opencode-background`, the server checks the first and last messages of requests that explicitly name a registered Muse Glimmer model. It recognizes the OpenCode 2.6.3 title, initial checkpoint and checkpoint update templates by role, wrapper text and length. Unknown templates use the ordinary queue. This is a scheduling hint. A required checkpoint and a speculative one can use the same template.
  - A waiting match yields to ordinary requests, including new tool results from the same client. After 16 ordinary starts it regains ordinary priority. If only deferred work waits, the server gives the next foreground request 350 ms to arrive after the engine becomes free or the first deferred request arrives on an idle engine. Dispatch happens on the next connection poll, normally within another 100 ms. Consecutive deferred requests can run back to back.
  - The depth, disconnect, keep-alive and timeout rules still apply. Depth zero or a wait limit of 450 ms or less disables deferral. A title may finish much later under load. Deferral alone cannot interrupt a summary that has already started; [`--preempt`](#pausing-a-running-generation) can.
- **Clients.** A request belongs to the `user` named in its body when that is a nonempty string. Otherwise the client is the combination of the peer address, the `Authorization` value and the `User-Agent`. On a loopback service every tool has the same address, so two tools are told apart by their `User-Agent` or API key. Two sessions of one tool are one client and share its turns unless they send different `user` values. The log names the client by `user:NAME` or by address and `User-Agent`; a key appears only as a four-digit hash.
- **Limits.** At most `--queue-depth` requests wait (64 by default, the size of the listen backlog that held them before). One more gets HTTP 429 with type `rate_limit_error` and code `queue_full` at once. With `--queue-wait S`, a request that has waited S seconds gets HTTP 503 with type `server_error` and code `queue_timeout`; the default is no limit. Both carry `Retry-After`, the recent duration of a request rounded up, between 1 and 60 seconds. A limit never interrupts the running request. The wait limit covers the wait in this queue, not a later wait for a media lane to release the GPU.
- **Clients that leave.** The server checks a waiting request's connection every 0.1 s and again when its turn comes. A request whose connection has failed or been reset is dropped before it reaches the engine. An end of input alone does not say that the client left: a client may [close its write side](https://www.rfc-editor.org/rfc/rfc9112.html#section-9.6) and still read. The first time a waiting connection reports an end of input, the server writes to it once: an interim `HTTP/1.1 100 Continue` for an HTTP/1.1 request, which clients [must accept](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.2) before a final response, or a comment line on an event stream that is already open. A client that only closed its write side ignores it and keeps its place. One that left answers with a reset and is dropped at the next check. An HTTP/1.0 request is not probed and keeps its place.
- **Running requests.** The same check runs between prompt chunks and between blocks of output, so an abandoned request stops whether or not it streams. The interim response comes at most once per request and never after the final status line. Image and video requests are checked once, when their turn comes, and then run to the end.
- **Clients that stop reading.** While a request holds the engine, one full socket may hold it up for 5 seconds, and all of them together for 20. The server then drops the request and logs `client stopped reading`. Streamed speech, whose players read at their own pace, and replies outside the engine wait up to 60 seconds per write.
- **Active prefill.** Every chat family also checks for a connection error between prompt chunks. Streaming replies include a `: prefill completed/total` comment at those boundaries. The counts refer to input tokens. Ignore comment lines when parsing events or timing the first output. A failed write or a reset stops the request at that boundary, before any output, and frees the engine for the next request. A client that closes only its write side can still read the entire response.
  - The check runs only where a chunk has already finished on the GPU, so it adds no GPU waits and leaves the chunk schedule and output IDs unchanged. A reset can still arrive during a chunk; it is seen at the next boundary.
  - The stopped prompt is never resumed as the live conversation. Each family keeps only the state that is still exact: Qwen4 and Inkling-2 keep snapshots and save points up to the reused prefix (Qwen4 also those taken during the stopped prompt), Glimmer can keep the last completed chunk ([details](muse-glimmer.md#conversation-reuse)), and parked conversations stay parked everywhere. Nemotron-H, NemoChonk, Qwen3.5 and the families on the shared row engine (LFM3, Qwen4-Exp, Dory2.0 and the shared decoder) drop the conversation the prompt was extending, and Gemma 4 its live prefix; their next request on that conversation reprocesses it.
  - In an exclusive GPU window, `tests/prefill_cancel_test.py MODEL build/stream_cli build/stages.metallib` checks the engine side for any family with synthetic IDs, and `tests/prefill_cancel_http.py MODEL` the HTTP side.
- **Keep-alive.** Off by default. With `--queue-keepalive S`, a request with `"stream": true` that has waited S seconds gets the event-stream head and a `: queued N` comment, and another comment every S seconds, where N is the number of requests ahead of it. The 200 status is then already sent, so a later `queue_timeout` arrives as a `data: {"error": ...}` event, as a failure during generation does, and not as HTTP 503. Clients that act on the HTTP status should leave the option off. A full queue is still refused with HTTP 429, and ordinary requests never get early bytes.
- **Model switches.** A queued request for another registered model switches the engine when its turn comes. Clients that alternate between two models therefore pay a model load on each turn. A request that names no registered model uses the model that is active when it runs.
- **Other endpoints.** Health, catalog, queue and progress requests never wait here, nor do chat requests refused as malformed. Image, voice, video and `/v1/systemone` requests use the [lane coordinator](../src/server_lanes.c) as before. One that needs the GPU room held by the chat model waits for the running generation and normally takes the device before the next queued chat request, which then reloads its model.
- **Threads.** Each connection has its own thread, up to the queue depth plus 64. Past that, a new connection takes the thread of the client that has been silent longest while sending its request, so idle clients cannot shut others out. Only when every thread is answering a request do the accepting threads (`--parallel`) serve connections themselves, and further connections wait in the listen backlog. A waiting request keeps its parsed body in memory.

`GET /v1/quench/queue` reports the queue. It takes only the queue's own lock.

```json
{"object": "quench.queue", "running": true, "running_s": 12.4,
 "running_client": "127.0.0.1 my-tool/1.0", "waiting": 3, "paused": 0,
 "waiting_clients": 2, "max_waiting": 64, "max_wait_s": 0.0, "served": 412,
 "rejected": 0, "timed_out": 0, "cancelled": 1, "preemptions": 0,
 "last_wait_s": 3.1, "longest_wait_s": 41.7, "recent_request_s": 9.6}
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

### Pausing a running generation

By default a running generation finishes before the next client's request starts, so the longest wait is one whole generation for each client ahead. With `--preempt`, a running text request can pause for another client and then continue with the same output IDs, greedy or seeded.

- **When it pauses.** Only after a completed verification block, never during prefill. An ordinary request gives way once it has run for `--preempt-slice-s` (0.5 s) and another client has an ordinary request waiting for the same model. A [deferred background request](#request-queue) gives way to an ordinary one at the next block. A client's own queued requests never interrupt it, and background requests never interrupt an ordinary one.
- **When it runs to its end.** Requests with images do. So does every request while the queue holds one for another model, because switching models would discard the paused state, and any request whose state needed to finish the reply would exceed `--preempt-max-gib` (2 GiB).
- **What is kept.** [`qd_turn_state`](../src/turn_state.h) holds a host-memory copy of the KV, rolling and draft state, the sampler position and the IDs so far. The paused request rejoins the round behind the clients already waiting. The chat model stays loaded until it has resumed, so image and decision requests cannot evict it. If its client leaves while it is paused, the request and its saved state are dropped.
- **The next turn.** With prefix reuse enabled, any remaining space under the same byte limit can hold the prompt snapshot. A client that rewrites the reply can then resume at the end of the prompt. [NemoChonk](nemochonk.md#prefix-reuse) uses that checkpoint even for an unchanged reply, replaying the reply as prefill. Qwen3.5 and the shared row engine also keep the earlier assistant header checkpoint when available and space permits. Gemma 4 and Muse Glimmer can reuse the final prompt scores on an exact retry only while the required sliding rows survive. If an optional checkpoint cannot fit, the reply still pauses and resumes normally. A later request may have to read more of the prompt again.
- **What you see.** `GET /v1/quench/queue` counts `paused` requests and `preemptions` since startup, and the request's log line ends with `, preempted N`.
- **How it is checked.** `tests/turn_state_parity_gpu.py MODEL` compares paused and uninterrupted runs ID for ID in an exclusive GPU window, and `tests/turn_resume_reuse_gpu.py MODEL...` checks the next turn and the parked conversations after them. Run the latter with `--snapshot-only` for rewritten replies, exact retries on sliding caches and a cap that fits only the state required to finish the reply. `make server-queue-http-test` checks the order, streaming and disconnects with a scripted engine.
- **The other client's follow-up.** When a paused turn resumes, Qwen4, Qwen3.5 and the shared row engine first try to park the intervening client's completed conversation under the usual slot and byte budgets. Qwen4 does this even below its ordinary 1,024-position parking threshold. With parking off, resuming still replaces the live conversation.
- **What it costs.** In the [earlier Qwen4 trial](experiments.md#december-22-2026-two-clients-with-and-without---preempt), the waiting client's first token came after 0.4 s instead of 3.6 s, but the follow-up lost its cached state, both clients together finished later, and memory peaked about 3 GiB higher. Those timings predate parking on resume. In a [separate Qwen4 snapshot test](experiments.md#reusing-a-paused-prompt), retaining all 512 prompt IDs for a follow-up raised paused state from 73 to 135 MiB. Preemption remains off by default.

## Keep the prompt cache across restarts

Coding tools send the same long system prompt and tool list with every new conversation. The server can save the start of a prompt to disk, so that it doesn't have to be read again after a restart or a model switch. This is off by default.

```sh
build/quench-server "$MODEL" --early-prefix-mark --park-gib 2 \
  --park-dir "$HOME/.quench/prompt-cache" --park-disk-gib 4
```

The files hold your prompts unencrypted, including any source code in them. Use a folder of its own that isn't synced to a cloud service. The server creates it so that only your user can open it.

- **What is saved.** By default, up to the first 12,288 tokens of a text prompt that is longer than one prefill chunk (`--chunk`) and matches nothing already in memory.
- **Sibling branches.** On a disk miss, Qwen3.5 can see a shared prefix even when it has no usable snapshot there. If the branches split before the usual checkpoint, it saves the last complete chunk they share instead, so a third branch can reuse it. A split inside the first chunk leaves the usual checkpoint unchanged.
- **Long Qwen4 prompts.** Add `--qwen4-park-tokens 32768` to save at 8,192, 16,384, 24,576 and 32,768 tokens. Each file holds the new keys and values, one overlapping block, the prompt IDs through that point and the state to continue. Each write adds time to the first request. On restart the server loads one file at a time, stopping before the first missing, damaged or mismatched part. The final token of the prompt must still be read, so a 32,768-token prompt resumes at 24,576 and a prompt of 32,769 or more can resume at 32,768. Prompts of at most 8,192 tokens and off-schedule branches do not create a new chain. A single part has to fit `--park-gib` and the whole chain has to fit `--park-disk-gib`. This setting keeps the model's context limit and the active cache format unchanged.
- **What is reused.** The longest saved part that matches the new prompt exactly. Changing the model files, the draft, the shader library, `--capacity`, `--chunk` or `--kv-cache` starts afresh.
- **How to see it.** The request's log line says `disk prefix`, and `usage.prompt_tokens_details.cached_tokens` counts the reused tokens.
- **What it saves.** After a restart, Qwen4 gave the first token of a 20,199-token OpenCode prompt in 1.6 s instead of 3.8 s, with the same reply. The file took 319 MiB ([measurements](experiments.md#december-22-2026-the-prompt-cache-on-disk)).
- **Space.** Each model family has its own subfolder, and the server deletes the least recently used entries once a store reaches `--park-disk-gib`. Each file's modification time is when it was last used, so the order survives a restart.
- **Clearing it.** Stop the server and delete the folder. Leaving out the options stops the cache but keeps the files.

Families without `QD_CAP_PARK_DISK` (LFM3, Qwen3, Llama 3, GLM-4.7-Flash, GPT-OSS, Mistral Small 4, Qwen4-Exp and Dory2.0) run without this cache. If none of the registered models supports it, the server refuses these options.

### Save whole Glimmer conversations

Glimmer forgets a conversation when others push it out of memory, when the server switches to another model and when the server stops. The next message then has to read all of it again, which took 131 s for 80,000 tokens on a 48 GiB M5 Max. `--save-conversations` writes it to disk instead and reads it back when a prompt continues it, which took 1.0 s. **Nothing is saved unless you add the option:**

```sh
build/quench-server "$GLIMMER" --early-prefix-mark --park-gib 4 \
  --park-dir "$HOME/.quench/conversations" --park-disk-gib 8 --save-conversations
```

**The files aren't encrypted.** They hold all that the model read and wrote: your prompts, its replies, tool results and any source code in them. Other accounts on the Mac can't open them without administrator rights, but whoever gets hold of the disk can, unless the disk itself is encrypted. That is yours to check before you turn this on. In System Settings, open Privacy & Security > FileVault, or run `fdesetup status`. An external disk needs its own encryption. The server prints this warning each time it starts with the option.

- **When one is saved.** When it would be dropped for want of room (`--park`, `--park-gib`) or under [memory pressure](#memory-pressure), before the server switches models or changes the context, and when the server is stopped. A crash, `kill -9` or a power cut saves nothing. Conversations under 2,048 tokens aren't saved.
- **Stopping the server.** On SIGTERM, SIGINT or SIGHUP the running request ends at its next token or prompt chunk, as if its client had left. Then the conversations are saved, the one in use first. Closing the server's terminal window does the same. A second SIGTERM or SIGINT (Ctrl-C) stops the server at once. launchd kills a service that takes longer than its exit timeout, often five seconds. Give a [LaunchAgent](#running-as-a-macos-launchagent) more time with `<key>ExitTimeOut</key><integer>30</integer>` in its plist.
- **What finds it again.** The same model files, draft, shader library, `--chunk` and `--prefill`. After an update of Quench or macOS each conversation is read from the start once. Another `--capacity` still finds those that fit in it. The log line of the request says `disk prefix`.
- **When it doesn't help.** Glimmer can go back only about 2,048 tokens, in memory as from disk. A prompt that changes something earlier is read from the start or from a [checkpoint](muse-glimmer.md#restart-checkpoints). This happens when a client summarizes or edits old messages, or leaves out the reasoning of a long reply.
- **Time and space.** 80,000 tokens take 1.2 GiB. Saving them took 0.5 s, which adds to the time of a model switch, and reading them back took 0.6 s. Each save writes the whole conversation and replaces the file of the state that it continues. Once `--park-disk-gib` is full, the least recently used file goes. A conversation isn't saved if the disk has less than four times its size free.
- **Deleting them.** Stop the server and delete the folder. Without the option the server neither saves nor reads conversations, but the files stay. So do files from before an update, until their space is needed. Time Machine copies the folder too, unless you exclude it with `tmutil addexclusion DIR`.
- **Checks.** `make muse-glimmer-chats-test` covers when a conversation is saved, replaced and restored, and `make save-conversations-http-test` the option, its warning and how the server stops, both without a model. `tests/save_conversations_gpu.py MODEL --dflash DRAFT` compares replies with an engine that keeps everything in memory, and stops and restarts a server between two messages, in an exclusive GPU window ([results](experiments.md#glimmer-conversations-on-disk)).

Only Muse Glimmer saves its conversations. Other models on the same server keep theirs in memory, and a server without a Glimmer refuses the option.

## Memory pressure

On macOS the server watches the system's memory-pressure level (`src/server_memory.c`) and frees host-parked conversations (`--park-gib`) for every chat family (`QD_CAP_PARK`).

- **Warning.** Drops the least recently used parked conversations until at most half of their bytes remain, and always at least one. Qwen4 counts each shared page only once when it reports the bytes freed.
- **Critical.** Drops every parked conversation. Glimmer also stops taking new snapshots until its own pressure check at the start of a request finds the level normal again ([details](muse-glimmer.md#conversation-reuse)).
- **Saved conversations.** With [`--save-conversations`](#save-whole-glimmer-conversations), Glimmer writes a conversation to disk before dropping it, without making a second copy in memory.
- **What stays.** The live conversation in device memory, its prompt snapshots and save points, and any request in flight. The next request on a dropped conversation prefills it again, starting from any matching snapshot that is still resident. Generated IDs are the same as for any other cold prefill with the same chunk boundaries.
- **When it runs.** Never during a request. An event that arrives while the generation lane is idle sheds at once. Otherwise the request that holds the lane sheds after its engine work ends and before it gives the lane back. If several events arrive in the meantime, the most severe one is applied. Each shed is logged, for example `memory pressure warning: shed 3 parked conversations (812.0 MiB)`.
- **Simulating an event.** `kill -USR2 PID` simulates a warning and `kill -USR1 PID` a critical event. `sudo memory_pressure -S -l warn` (or `critical`) raises the real system level.
- **Tests.** `make park-shed-test` checks the policy, a fake adapter and the scheduling with no model (portable). `make server-memory-http-test` sends the signals to `build/quench-server-stub` and checks that no shed overlaps a request. Both are CPU checks. The park tests for each family (`make parking-pages-test gemma4-park-test inkling2-park-test nemotron-h-park-test muse-glimmer-park-test conversation-park-test nemochonk-park-test`) check their stores.


## Pointing a client at it

For the [official integrations](../README.md#official-integrations), follow each plugin's install guide. The OpenCode plugin writes a local model catalog for clients such as T3 Code. Use its sync command to refresh that catalog. The Hermes plugin adds reasoning choices that a custom endpoint alone cannot advertise to Hermes.

### OpenCode without a plugin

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

The path is relative to the server origin. Replace `unused` with your configured key if required. Quench returns OpenRouter-format metadata locally. Chat still goes to the same Quench server. Only general chat models appear in this list. Dust's fixed single-turn protocol and separate media, embedding and classification lanes stay out of the picker. Capabilities include supported input types, tool calling and the [thinking options](server-api.md#thinking-options), from which OpenCode builds each model's effort menu. It has no entry for the model's default. For a model that can turn thinking off, OpenCode asks for its short session titles with `none`. The output reserve is a quarter of the context, capped at 16,384 tokens.

OpenCode checks for changes every ten minutes and when its configuration changes. To check each side, compare `curl -fsS http://127.0.0.1:8090/v1/opencode/models` with `opencode models | grep '^quench/'`. The first request after a new drop can take longer while Quench checks the files.

What each tool finds out by itself:

| Tool | Detects | You set |
|---|---|---|
| OpenCode | Models, context, images, tools and each model's efforts, with the `discovery` entry above | The provider entry. The default effort isn't shown |
| [Codex](#codex) | Context, images and each model's efforts and default, with the `model_catalog_url` below | Model and provider entry |
| [Claude Code](#claude-code) | Nothing. It has no way to learn a local model's efforts or context | Model and address |
| Hermes, with a custom endpoint | Models and context. It has no way to learn efforts | Address, and `agent.reasoning_effort`. Without it, Hermes sends `medium` |
| [Xcode](#xcode) | Models | Port |
| Your own client | All of it, from [`quench.thinking`](server-api.md#thinking-options) and the rest of `/v1/models` | |

Check `quench.thinking.default` and any `quench.reasoning_budget` in
`/v1/models` to see what a request without thinking controls will use.
If your client sends an effort, even one that matches the advertised
default, it [overrides the whole profile](server-api.md#thinking-options)
including any numeric target. Quench rounds an unsupported effort up to the
next available level, or uses the highest. A model that always reasons
rejects attempts to turn thinking off.

### OpenCode summaries

OpenCode summarizes a conversation that gets close to the model's context. By
default it also writes summaries in the background before that point. Quench
runs one chat request at a time, so those hold up your own, and OpenCode may
never use them. Turn them off in `~/.config/opencode/opencode.json`:

```json
{ "compaction": { "background": false } }
```

A summary request then starts with the whole conversation if it fits, and
Quench [reuses it](experiments.md#opencode-summaries-that-reuse-the-conversation).
If you use a plugin with a `context` hook, it has to make the same changes in
the `compaction` hook. A different system prompt or an earlier message that
differs makes Quench read everything after it again.

### Claude Code

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8090 ANTHROPIC_API_KEY=unused ANTHROPIC_MODEL=MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL=MODEL claude
```

Replace `MODEL` with a name from `/v1/models`, and `unused` with your key if the server has one. The last variable is the model for small jobs such as titles. Claude Code's own instructions and tools take about 12,000 tokens, so give the server a context of at least 32,768. Its instructions arrive partly as a [system message inside the conversation](server-api.md#system-messages-inside-a-conversation).

### Codex

Add this to `~/.codex/config.toml`:

```toml
model = "MODEL"
model_provider = "quench"

[model_providers.quench]
name = "Quench"
base_url = "http://127.0.0.1:8090/v1"
model_catalog_url = "http://127.0.0.1:8090/v1/codex/models"
stream_idle_timeout_ms = 1800000
```

Replace `MODEL` with a name from `/v1/models`. From `model_catalog_url`, Codex learns the context the server runs with, so it shortens a long thread in time, and which efforts each model has, for its model menu. The catalog must be at the same address and port as `base_url`, or Codex ignores it. This was tested with Codex 0.179.0. If yours warns that it has no metadata for the model, it didn't get the catalog: set `model_context_window` to the server's context yourself.

Codex gives up on a reply after five quiet minutes unless `stream_idle_timeout_ms` is higher, and a request can wait longer than that behind another client. If the server has a key, add `env_key = "QUENCH_API_KEY"` and put the key in that variable.

If `model_reasoning_effort` in your configuration names an effort the model doesn't have, Codex uses the next lower one. On a model that only turns thinking on or off, `medium` therefore turns it off. Pick one of the model's own efforts, or leave the setting out for its default.

A catalog has to include the instructions that Codex works by. Quench sends the default ones of Codex 0.179.0, unchanged. A later version of Codex would use these too, instead of its own.

Codex's instructions and tools take about 11,000 tokens. Web search doesn't work, and [other limits](server-api.md#responses-api) are listed with the API. To see the model's reasoning, set `show_raw_agent_reasoning = true`.

### Xcode

Xcode's coding assistant can chat with a local model. Tested with Xcode 27.3 and Qwen4.

1. Open Xcode > Settings > Intelligence and click **Add a Chat Provider…** under Chat.
2. Choose **Locally Hosted**, set the port to 8090 and enter a description, such as Quench. It takes no address or key, so it reaches only a server on the same Mac that runs without `--api-key`.
3. In the Coding Assistant sidebar, open the **New Conversation** menu and pick the model under the provider's name.

Xcode lists every model from `/v1/models`, including image and speech models that cannot chat. Turn off the ones you don't want in the provider's settings. Picking a chat model that isn't loaded makes the server switch to it.

The assistant searches the project and applies edits to files. It does this through plain text, so the model needs no tool calling. Xcode's agents, such as Codex, are separate and don't use this provider.

### Apple's Foundation Models framework

On macOS 27, a Swift app can use Quench through Apple's Foundation Models framework. Add Apple's [foundation-models-utilities](https://github.com/apple/foundation-models-utilities) package, which has the client for servers like this one. Tested with version 1.1.0 and Qwen4.

```swift
import FoundationModels
import FoundationModelsUtilities

let model = ChatCompletionsLanguageModel(
  name: "Qwen4-35B-A3B-abliterated-oQ4-mtp",  // an ID from /v1/models
  url: URL(string: "http://127.0.0.1:8090/v1")!
)
let session = LanguageModelSession(model: model)
print(try await session.respond(to: "What is a paper crane?").content)
```

With `--api-key`, also pass `additionalHeaders: ["Authorization": "Bearer KEY"]`.

Conversations, streaming, tools, images, `respond(to:generating:)` and `toolCallingMode: .required` work. The framework doesn't tell the model about your `@Generable` type, so say in the prompt what you want in each field.

With `.required`, the framework asks for another call after every result. Throw an error from the tool to stop, or [change the mode](https://developer.apple.com/documentation/foundationmodels/generationoptions/toolcallingmode-swift.struct) after the first call.

The package needs macOS 27. On macOS 26, call [`/v1/chat/completions`](server-api.md) from your app directly, for example with `URLSession`.

## Tests

`make server-catalog-test` runs the directory discovery, queue and OpenCode HTTP checks with synthetic checkpoints and the scripted engine.

`make reasoning-budget-http-test` checks Qwen4 and Glimmer catalog defaults,
rendered prompts, request overrides and usage with the scripted engine.
It needs neither model weights nor a GPU.

`make vision-input-test` runs CPU checks on the Mac. Add `MODEL=...` and
`IMAGE_REQUEST=...` to exercise the tower with a JSON array of messages
containing one inline image. Against a running Qwen4 server, use
`python3.15 tests/vision_server_test.py http://127.0.0.1:8090/v1 a.jpg "phrase in a" b.png "phrase in b"`
with two distinct screenshots. It checks malformed inputs, transcription,
streaming, a greedy repeat, two images in one request and text recovery. Keep the images local.

Start with the tokenizer, chat and loop checks. Reuse, parking, sampling, scratch and live server tests exercise the GPU. Follow the [working guide](../AGENTS.md) before running them. The Qwen4 stream tests do not substitute for the [DFlash2 replay checks](archive/dflash-performance.md#how-to-reproduce).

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
| `make server-access-test server-http-test server-paths-test chat-utf8-test` | [Who can use the server](#who-can-use-the-server) (Host and Origin rules), request deadlines, connection threads, lane library lookup and model output that is not UTF-8 (also in `make portable-test`) |
| `make mac-cpu-test` | Every check of the HTTP server that needs macOS but no model, GPU or running server (including `replay-http-test` and `reasoning-budget-http-test`) |
| `make server-security-http-test` | The same through the real HTTP path with no model and no GPU: web pages and host names, a wrong key with a large body, 100 silent clients, invalid output and a downloaded folder with libraries of its own |
| `make server-queue-http-test` | The queue through the real HTTP path with no model and no GPU: `build/quench-server-stub` is `src/server_main.c` over a scripted engine. Checks unchanged single-client replies, order of service, health and status during a generation, a queued model load, 429 and 503 with `Retry-After`, a queued or running client that leaves, stops reading or only closes its write side, a port already in use, keep-alive comments and Glimmer-only OpenCode priority |
| `python3.15 tools/bench_fairness.py MODE --url URL --model ID` | Against an isolated server: `replies` records a fixed set of replies to compare between builds, `fairness` times a short request behind another client's burst and `/health` meanwhile, `limits` fills the queue |
| `make server-lanes-test` | CPU concurrency tests for `src/server_lanes.c` & `src/server_media.c`: simultaneous within-budget overlap, 3-lane video eviction, solo oversize admission, keep-warm locking, base64 codec, multipart WAV parsing, CoreGraphics I2V image normalization, and what the video process inherits |
| `make server-media-http-test` | Image edits and transcriptions through the real HTTP path, over stub lanes: every form field followed or refused, and no picture for a client that left |
| `make voice-lane-test` | CPU check for `build/quench_voice_lane.dylib` ABI and the Qwen3-TTS lane without a GPU (opening, voice checks, sentence splitting); pass `TTS_DIR ASR_DIR` for live Supertonic → Qwen3-ASR CPU round-trip |
| `quench-build gpu --consumers-paused -- python3.15 tests/multimodal_server_test.py` | Exclusive GPU test verifying 3-way simultaneous chat + image + voice (TTS→ASR), tiled 2K (`2048×2048`) FLUX.2 Klein, and LTX-2.5 two-stage video with auto-eviction and LLM reload |
| `quench-build gpu --consumers-paused -- python3.15 tests/video_i2v_test.py` | Exclusive GPU test verifying LTX-2.5 `mlx-q6` / `768×512` defaults, `"quality"` presets, one-shot `init_image: "flux2-klein"` → LTX-2.5 (`quality: "high"`), and explicit aspect-cropped `image_b64` data-URI I2V |
| `make reuse-test MODEL=... PYTHON=...` | `qd_engine_stream` with reuse against a fresh engine with the same prefill chunk boundaries: snapshot reuse, an exact repeat, a cancelled request, an unrelated prompt in between, and continuing from the output (against one-row prefill of it) |
| `python3.15 tests/prefill_cancel_test.py MODEL build/stream_cli build/stages.metallib [CHUNK]` | Exclusive GPU window, any chat family. A prompt extending a conversation is cancelled at its first prefill boundary. A branch of that conversation, the full cancelled prompt and the first prompt again must match a fresh engine ID for ID, with chunks broken where the reused state ended. Also checks the reported boundaries. |
| `python3.15 tests/prefill_cancel_http.py MODEL [--chunk N] [-- SERVER ARGS]` | Exclusive GPU window, any chat family. Starts its own server on port 18197 and checks `: prefill` comments on a half-closed stream, a reset during prefill and unchanged greedy replies afterwards. Boundaries are bounded by the chunk in the server's memory plan line, which `--chunk` sets for every family. |
| `make park-shed-test server-memory-http-test` | CPU checks of [memory-pressure shedding](#memory-pressure): policy, scheduling, and the stub server never shedding during a request |
| `make parking-pages-test` | CPU check for page ownership, cache byte mismatches, partial restores and eviction. No model or server interruption required. |
| `make park-test MODEL=... PYTHON=...` | Exclusive GPU window. Includes shared NVFP4 branches, exact byte and slot limits, eviction and restoration. Save points: a prompt sharing 9,000 IDs of a 12,000-ID conversation restarts at 8,192 from the device or from parking, with the IDs and draft statistics of a fresh prompt; a rewritten 40,000-ID history restarts at 16,384. Two conversations alternating through one engine with parking give exactly the IDs and draft statistics each gives continued alone; a too-small budget parks nothing; one slot alternates two conversations and keeps only the newest; at about 2,000 and 10,000 IDs per conversation; then four interleaved conversations, the main one growing to 40,000 IDs, each turn continuing from its own state |
| `make chat-request-test` | CPU checks for request validation and stop strings across chunk boundaries, overlaps and UTF-8 |
| `make qwen4-sampler-test` | Host-only checks of full and shortlisted target distributions, wide ties, signed penalties and residual draws |
| `make sampling-test MODEL=... PYTHON=...` | Sampling with `top_k` 1 gives the greedy IDs; a seed fixes the output and another changes it; an exact repeat samples the same IDs; a large presence penalty avoids repeats; a prompt leaving a held conversation keeps a save point there, and the next one restarts from it with a fresh engine's IDs |
| `make loop-test` | The reasoning loop guard finds restated lines and passes varied reasoning, lists and repeated code lines |
| `make scratch-test MODEL=... PYTHON=...` | Graph scratch over a 93-turn conversation growing to 60,000 positions with turns of 20–1,800 new IDs: at most 1.30 GiB (before rounding scratch sizes it reached 14 GiB by 36,000 positions and the GPU ran out of memory) |
| [`tests/adapter_switch_test.py URL`](../tests/adapter_switch_test.py) | Start an isolated server with the [switch test catalog](archive/adapter-qualification.md#conversation-state-and-switching). Check failed requests, streamed replies, explicit selection and same-model cache reuse. |
| `tests/server_test.py URL` | A running server: plain and streamed replies, a tool call and its follow-up turn, a stop string, errors, a client leaving mid-stream, and a 36,000-token tool-style prompt with its follow-up |

The Python is the oMLX environment, which has tiktoken (`$PY` in the [Step 2 handoff](archive/step2-handoff.md#reproduce-the-archived-step-2-environment)).
