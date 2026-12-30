# Quench Server Lanes, Image Input and Qwen4 Limits

Companion to [server.md](server.md) and [server-api.md](server-api.md).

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

The optional lane opens at startup and stays resident. It requests the Neural Engine. Core AI decides where individual operations execute. Allow extra unified memory for the model, its bundled encoders and runtime caches. A fresh process reached [2.07 GiB resident with an empty cache](benchmarks.md#core-ai-text-embedding-measurements) on the 48 GiB M5 Max. The LLM plan and GPU budget exclude this cost. `--plan` reports `embedding.planned=false` and `embedding.validated=false` without opening the library or weights. Startup fails if an explicitly requested lane cannot open. The exception is a lane library with another interface version: the server logs a warning and starts without embeddings. Set `QUENCH_COREAI_CACHE` to a writable directory to control where LiteRT caches compiled artifacts. Initial load and first use can each take several seconds.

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
[Gemma 4](google-models.md#media-inputs) uses its Unified media projections on 12B (images, audio and video) and `gemma4_vit` for images on E2B, E4B, 26B-A4B and 31B. A GGUF model needs [its projector](google-models.md#image-projectors-for-gguf) for them. [NemoChonk Nano GGUF](nemochonk.md#gguf-companions) uses a Q8_0 or BF16 projector. Quench checks the configuration and vision tensor headers before advertising image support. Other connectors cover Qwen4 35B-A3B oQ4, Qwen3.5 0.8B, 4B and 9B, Qwen3.8 27B and [LFM3-VL](lfm3.md). Inkling-2 reads them with the MLX model or with a [GGUF companion](runtime.md#companions-of-inkling-2). Text-only exports and Nemotron cannot read images. Send image bytes in a user message.

```json
{"messages":[{"role":"user","content":[
  {"type":"text","text":"What does the alert say?"},
  {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,BASE64_BYTES"}}
]}]}
```

Replace `BASE64_BYTES` with the file's base64 data. Inline static JPEG and
PNG are accepted. File paths and remote URLs are rejected. Send at most four
images, each up to 16 MiB decoded file size, 50 megapixels, 16,384 pixels per
side and 64:1 aspect ratio. ImageIO applies orientation and converts to sRGB.
NemoChonk uses a 28-pixel grid with a separator token per row. Qwen and LFM3 use a 32-pixel grid. Inkling-2 uses 40 pixels and keeps the size of an image that needs at most 512 tokens, such as 1,000 x 800 pixels. Each image can have up to 512 merged patches (256 for Dust).
Crop small text when necessary. Prompt usage includes those patches.

For media input, use `image_url` or `image` on an image-capable checkpoint.
The server returns HTTP 400 for unsupported content parts, including audio
and video on Qwen4.

The [vision encoder](archive/adapter-qualification.md#image-encoder-timing) uses Metal Performance Shaders for linear projections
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

- **Sampling.** Send `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty` and `seed`. Temperature 0 is greedy. Only `n=1` is supported.
  - **Defaults.** The [server options](server.md#sampling) apply when the request leaves out those fields.
    - Thinking replies use 0.6, 0.95, 20 and presence penalty 0. The checkpoint suggests 1.0, but drafts then match the sampled ID less often: at 36,000 tokens, 64 tok/s against 87 at 0.55 and 102 greedy.
    - Non-thinking replies: the checkpoint's 0.7, 0.8, 20 and presence penalty 1.5.
  - **Sampled verification.** MTP and DFlash2 use rejection sampling. Copied and bonus rows draw directly from the target. When only one copied ID fits, the sampler verifies the current token alone so both rows cannot share one output buffer. A fixed seed is useful for replay on the same build and settings. Changes to the drafter or random number indexing can change the sequence. See [DFlash2 checks](archive/dflash-performance.md#checks-and-experiments).
  - **Target distribution.** Qwen4 and Inkling apply the [repetition penalty](server.md#repetition-penalty) to prompt and reply IDs, then presence to reply IDs only. Earlier accepted IDs in a block count. Rejected drafts never count. Filters apply in top-k, top-p, min-p order. The GPU's 64 candidates suffice only when omitted scores cannot affect the result. Otherwise the host reads the full BF16 row. Wide distributions can take longer. An unrestricted draw groups identical logits without sorting every ID.
- **Reasoning loop guard.** A reasoning that keeps restating the same lines is closed with `</think>`, and the model goes on to its answer; the log notes "reasoning loop closed".
  - **Rule:** of the last 40 sentences of two or more words, 36 repeat an earlier one.
  - **Calibration:** in 810 stored opencode reasonings it matched exactly the six that had looped (four had run to the 8,192-token limit) and none of the others.
- **One generation at a time.** Ready requests wait for the engine in the [request queue](server.md#request-queue), which takes turns between clients and drops a waiting request whose client has left. A running request also stops when its client [leaves or stops reading](server.md#request-queue). An abandoned HTTP/1.0 request that does not stream is the exception: its client cannot be asked, so it runs to completion unless the connection reports an error.
- **Context.** The default is 65,536 positions, or 131,072 for [eligible Qwen4 NVFP4 models](tuning.md#context-capacity). Use `--capacity 65664` for a full 65,536-token prompt with 128 output positions. For a 131,072-ID prompt plus 128 output positions use `--capacity 131200`. A prompt at or above capacity gets HTTP 400 with code `context_length_exceeded`. Otherwise the [HTTP budget](archive/engine-audit.md#request-handling-and-model-lifetime) caps the reply at the remaining positions and counts the final generated ID. For example, a 131,071-ID prompt on the 131,072-position server allows one output ID. If both limits are present, `max_completion_tokens` takes precedence.
- **Decoding.** Qwen4 checkpoints with an MTP head default to depth-2 MTP, batched verification, the 32,768-ID draft vocabulary and copied drafts. The [mlx-lm text export](qwen4.md#mlx-lm-text-exports) has no MTP head and defaults to plain decoding. With `--dflash`, it proposes up to seven tokens and varies the number verified together. An end token (`<|im_end|>` or `<|endoftext|>`) is never accepted as a draft, so it is always the last ID and never fed to the trunk.
- **No match.** Qwen4 starts from an [empty prefix](native-engine.md#empty-prefix-resets) without clearing the full cache.
- **Greedy retries.** Immediately repeating the same prompt with the same greedy budget replays the prompt snapshot and regenerates the answer without parking the previous suffix. A disconnect or changed stop condition can shorten the suffix retained for the next turn. Sampling and different budgets still use normal parking.
- **Sampled retries.** An exact prompt snapshot needs scores to sample its first output. [If score allocation failed](archive/engine-audit.md#qwen4-sampled-retries), Quench skips that exact snapshot for sampling. Greedy retries and longer prompts can still use its rolling state.
- **Prefix reuse.** The resident state covers the prompt and all but the last output ID. The engine also keeps snapshots for the four most recent prompts. It resumes at the deepest matching prefix. Only one conversation holds the device attention caches.
- **Parking.** Before a switch, Quench can save a conversation of at least 1,024 tokens in RAM (or shorter when resuming a preempted turn under `--preempt`). Qwen4 shares [complete 2,048-position pages](native-engine.md#parked-qwen4-pages) across parked histories when the prefix IDs and saved bytes match. If a short request will leave complete pages untouched, Quench [delays the copies](archive/engine-audit.md#keeping-untouched-pages-in-place) until another request needs to write there. The byte limit still covers the reserved space. Other rows and rolling state stay private. The log counts shared pages once. The oldest eligible entry is evicted to fit `--park` (up to 16) and `--park-gib`. A conversation too large to fit on its own is skipped. Use `--park 0` to disable parking. This changes host storage only. [Measurements and rejected experiments](archive/qwen4-sparse-trials.md).
- **Returning to a prompt.** When there is room under the byte limit, the server also keeps the longest eligible prompt snapshot with its saved scores. An exact match can [reuse the whole prompt after another conversation](archive/engine-audit.md#returning-to-a-long-prompt). Quench regenerates the answer. Greedy retries with the same budget can replace the old suffix. Sampling and changed budgets keep that continuation available. If the server needs space for another conversation, it can release this optional snapshot first.
- **Save points.** The engine saves rolling state every 8,192 prefill positions and at eligible forks. A 40,000-token history rewritten after 20,000 tokens can resume at 16,384. The log identifies `parked` restores and `save point N`. Each DFlash2 snapshot includes a 10 MiB draft ring in addition to the DeltaNet and PLE state.
- **Log.** Each request logs:
  - the prompt, the reused positions and where they came from;
  - the time to the first token, and the tokens and their rate;
  - the finish reason and the sampling settings;
  - accepted of proposed drafts, then the copied drafts alone (accepted of proposed, and their blocks), and decode GPU time per token;
  - the parked conversations and how many prompt IDs the request shares with a held one.

  At 36,000 tokens decode GPU time is about 8.8 ms a token, against 5.5 on short prompts, so long-context decoding is limited by GPU work rather than host time. Attention over the selected keys (see [current status](archive/qwen4-history.md#experiments-and-findings)) has since reduced it.

### Idle wake-up

After startup and each request that takes an engine ticket (including a model listing), a dedicated timer waits 750 ms between submissions until `--keep-warm` seconds have elapsed. Health checks and partially received requests do not renew the window. The timer uses the engine lock and skips generation, queued work and model changes. The active text adapter calls `stage_warm_residency()` to keep the GPU awake, which can use extra power.

Set `QUENCH_PROFILE_WARM=1` to log the idle time and dispatch duration. In an exclusive window, run `python3.15 tests/server_warm_test.py MODEL` to check partial HTTP requests with one and four workers, expiry, reactivation and opt-out.

On the 48 GiB M5 Max (December 13, 2026), we alternated fresh processes in both orders against `e13e5b4`. Qwen4 oQ4 used NVFP4 KV, DFlash2 with four rows, capacity 131,072, 2,048-row chunks, four workers, `--keep-warm 6 --no-autotune --no-reuse`. After an initial request, we waited 0.16, 0.95, 1.15, 1.6, 2.2, 2.9 and 3.5 s between requests (reverse the last six in round two). [Client time](../tests/server_test.py) runs from loopback HTTP send through the first nonempty streamed delta. Each greedy request for `Reply with exactly the word: hello` used `reasoning_effort=none`, 30 input IDs, zero cached and two output IDs. All replies matched, thermal samples were nominal and the host recorded no swapouts.

| Timer | Follow-ups | Median (ms) | Maximum (ms) | Over 100 ms |
| --- | ---: | ---: | ---: | ---: |
| Listener poll, 1 s | 14 | 132.8 | 576.9 | 7 |
| Separate timer, 750 ms | 14 | 59.7 | 61.6 | 0 |

In a separate interval sweep with the same delays, the 1 s timer sometimes fired after compute went idle. A single dispatch took up to 521 ms at 1 s and under 1 ms at 750 ms. The 500 ms setting made 39 submissions against 25 at 750 ms with similar 58 ms client medians. Disabling the timer gave a 420 ms median. With one worker, MTP and BF16 at capacity 2,048, the worst follow-up took 298 ms at 1 s and 60.4 ms at 750 ms. These short tests do not measure power or sustained performance.

With the default 300 s window, a separate run on a warm file cache reached health and model discovery at 0.717 s from launch and first text at 0.780 s. A request after 20.1 s idle took 59.9 ms. The next idle period had 352 dispatches, the last after 299.576 s (the scheduler can extend a wait). After 308 s the client waited 430.8 ms, then 60.3 ms after a further 1.25 s. No swapouts occurred. The configured duration stayed unchanged.

