# Gemma 4 12B Unified

Quench runs the instruction-tuned [Gemma 4 Unified release](https://gemma.ai/models/releases/) on Apple Silicon. Inference is local. Use the [MLX community 4-bit export](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/tree/73bcf09092aa277861d5a191b989b666f7f32e8f) at revision `73bcf09092aa277861d5a191b989b666f7f32e8f`. Keep the config, index, both weight shards, tokenizer and chat template together. The tested directory is `~/models/gemma-4-12B-it-4bit`.

## Selecting the model

Check `GET /v1/models` for the exact ID. On a shared server, switching unloads the active engine and loses its cached conversation state. An unknown ID can fall back to the active engine unless the server uses `--strict-model`. [Explicit loading](server.md#selecting-a-model) rejects unknown IDs.

```sh
curl -fsS http://127.0.0.1:8090/v1/models/load -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-12B-it-4bit"}'
curl -fsS http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-12B-it-4bit","messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"temperature":0,"max_tokens":16}'
```

Use `"stream":true` for server-sent events or `"enable_thinking":true` for a reasoning channel. The [sampling defaults](server.md#gemma-4-chat) follow the checkpoint. The default server capacity is 65,536 positions including the reply. The checkpoint advertises 262,144 positions, above Quench’s 131,200 native limit. The checks below cover shorter prompts.

Start with an optional system or developer message, followed by user and assistant messages. Use strings for plain text or an array of parts for mixed inputs. This adapter uses BF16 KV. Other Gemma sizes and packing formats need separate validation.

## Long prompts in OpenCode

Switching a long conversation to Gemma sends the history to a newly loaded model. On December 14, OpenCode switched after a 39,648-token Nemotron prompt. Gemma opened in 3.27 s. More than nine minutes later there was still no reply. A stack sample showed Quench waiting on Metal in Gemma prefill. The serial worker could not answer a health check. The turn was interrupted, so the exact Gemma token count and time to completion are unknown.

The [adapter](../src/gemma4.c) now uses staged 4-bit projections and [tiled attention](../src/gemma4.metal) from 16 rows. Each SIMD group processes 128 channels and shares partial scores with its peers. From 2,048 prior tokens, global attention for fewer than 16 rows divides the prefix into independent key ranges and merges their softmax statistics. The partial results use about 8 MiB of scratch at the server capacity. Sliding layers preserve their 1,024-token window and bidirectional image spans. Global layers remain causal, so later chunks can take longer. The server sends SSE comments between chunks. It checks for disconnection there and discards an unfinished prefix if the stream fails. Clients need not display comments.

To check progress on this Mac, watch `~/.local/state/quench/server.log` for `Gemma prefill`. Prompt and response text are not logged by this check. An identical text retry can reuse all prompt tokens. A model switch, a media request or a branch older than the ring can require another cold pass.

The optimized build retained all 13 greedy IDs from the four MLX-LM fixtures below. First-row logit cosine similarity was at least 0.99969, with maximum absolute error 0.75. Media, tool, prompt reuse and speculative checks passed again.

The [long test](../tests/gemma4_test.py) on the 48 GiB M5 Max uses 2,400 inventory rows, 38,430 prompt tokens, greedy sampling and a five-token reply. It closes the stream after the first progress comment. Quench detected the disconnect at 6,144 tokens after 2.91 seconds. The identical retry started cold and returned 7684. The next retry reused all 38,430 tokens.

| Development build | Server first token | Five-token decode | Cached first content |
| --- | ---: | ---: | ---: |
| Tiled projections and attention, repeated global scores | 84.39 s | 3.4 tokens/s | 4 ms |
| Shared partial scores | 38.70 s | 3.3 tokens/s | 4 ms |
| Shared scores and partitioned global decode | 28.05 s | 16.4 tokens/s | 4 ms |

These are individual functional runs with the model already loaded. The final cold request took 30.03 s to first content including the tail of the cancelled request. The last change applies to short batches and does not explain the variation in cold prefill. These times cannot establish sustained rates or a speedup against the interrupted OpenCode request. The test also compares attention with a NumPy reference including wrap, partial tiles and image spans, and compares partitioned decode to tiled attention for 1, 8 and 15 rows.

## Media inputs

Check for `image_input`, `audio_input` and `video_input` under `quench.capabilities`. The server checks the projection tensors at registration. Send up to four attachments across the request, each at most 16 MiB decoded. Use inline data in user messages. Remote URLs and filesystem paths are rejected. Replace the ellipses below with base64 data without line breaks.

| Part | Processing |
| --- | --- |
| `{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}` | Single JPEG or PNG (`image/png`), up to 40 megapixels. Up to 280 RGB patches of 48 × 48 pixels. |
| `{"type":"input_audio","input_audio":{"format":"wav","data":"..."}}` | Complete PCM16 WAV, mono or stereo, 8–96 kHz, up to 30 seconds. Quench mixes to mono, resamples to 16 kHz and pads the last 40 ms frame with zeros. |
| `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,..."}}` | Self-contained MP4 readable by AVFoundation, up to 120 seconds, 4,096 pixels per side and 9 megapixels. Up to 70 patches per frame. |

Video uses one frame per second for clips up to eight seconds. For longer clips Quench samples the centers of eight equal intervals. Each frame has a `MM:SS` timestamp. Fast events between samples can be missed. Send speech separately as WAV if the soundtrack matters.

For transcription, put a specific instruction first, followed by the audio part. See [Google’s audio examples](https://gemma.ai/get-started/capabilities/audio/).

```json
{"role":"user","content":[
  {"type":"text","text":"Transcribe the following English speech verbatim. Output only the transcript on one line, with no commentary."},
  {"type":"input_audio","input_audio":{"format":"wav","data":"..."}}
]}
```

## Tool calling

Add a `tools` array to the chat body. This example requests a call without executing it.

```json
{
  "model":"gemma-4-12B-it-4bit",
  "messages":[{"role":"user","content":"Use get_weather to check the weather in Paris."}],
  "tools":[{"type":"function","function":{
    "name":"get_weather","description":"Get the current weather in a city",
    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
  }}],
  "temperature":0,"max_tokens":64
}
```

For `finish_reason: "tool_calls"`, read `message.tool_calls` or collect the streamed deltas. The [renderer and parser](../src/chat.c) translate between [Gemma control tokens](https://gemma.ai/get-started/prompt-formatting/) and OpenAI function calls. Names must match declared functions and arguments must parse as JSON objects. Use simple object schemas with typed properties, arrays, string enums and required fields. The caller validates arguments, decides whether to run the function and supplies the result. Append the returned assistant message and then `{"role":"tool","tool_call_id":"<returned id>","content":"Sunny, 23 degrees Celsius."}` to the history. Resend the tools. A mismatched call ID fails validation. Use `tool_choice: "none"` to omit declarations. Forced choices and arbitrary JSON Schema constraints are not enforced.

## Reuse and speculative decoding

Text and tool turns reuse the resident token prefix. An exact prompt can restore the final logits. A changed suffix resumes only while the sliding layers still contain the needed rows, including after speculative writes. An older branch falls back to a fresh prefill. Read `usage.prompt_tokens_details.cached_tokens` or disable reuse with `--no-reuse`. Media requests always prefill from scratch and invalidate the previous text prefix. There is no conversation parking.

The server uses a four-token match against earlier prompt and generated IDs to propose up to seven following IDs. Gemma verifies them together in one causal pass. Decoding commits only matching predictions, stops at the first disagreement and continues from the target prediction. Sampling draws once per emitted token. The active catalog entry reports `draft_mode: "copy"`. The [fixed-token CLI](fixed-token-generation.md) opts in with `--copy-drafts 4 --copy-limit 7`. This method needs no assistant weights. MTP and DFlash2 are unsupported.

## Adapter integration

- [Dispatch](../src/adapter.c) matches `gemma4_unified` with `gemma4_unified_text`. The [adapter](../src/gemma4.c) checks the 48-layer layout, RoPE settings, tied output table, packed U32 matrices and BF16 scales and biases in groups of 64 before opening Metal. The [loader](../src/checkpoint_bind.c) copies misaligned tensors for typed shader access. The [inspector](../src/inspect.c) counts the modality projections separately. [Media decoding](../src/gemma_media.m) and [projection](../src/gemma_project.c) supply BF16 rows directly to the backbone. Only sliding layers attend bidirectionally within an image or a single video frame. Audio stays causal.
- The [Metal kernels](../src/gemma4.metal) share [packed matrix operations](../src/qwen35_ops.metal) with Qwen3.5. Each block of six layers has five sliding layers with eight KV heads and one global layer with one KV head. The latter shares the key projection with values before normalization and rotates only a quarter of each head. Sliding KV holds up to 1,024 + chunk − 1 rows so the last incoming key cannot overwrite a key needed by the first query. The default 2,048-row server chunk keeps each visual block together.
- The [tokenizer](../src/tokenizer.c) normalizes spaces to `▁`, applies ranked Unicode BPE merges and decodes fallback bytes. [Chat](../src/chat.c) supplies BOS, turn boundaries and the empty thought channel for direct answers. It removes prior thought channels and separates new reasoning from content. Generation suppresses IDs 258882 and 258883. Chat stops on 1, 106 or 50. [Fixed-ID generation](fixed-token-generation.md) takes rendered IDs and continues to the requested count.

## Reproducing the checks

Use the repository Python 3.15 environment with tokenizers 0.23.3 and Jinja2 3.1.6. The GPU comparison also needs NumPy 2.5.5, MLX 0.32.5 and MLX-LM 0.32.3.dev8+g0d4d3d04f with Unified support. These are test dependencies only. The [shared Mac procedure](../AGENTS.md) requires approval, paused consumers and a drained service before the exclusive command. Verify health before resuming consumers.

```sh
make all build/stages.metallib build/stream_cli build/stage_device.dylib
make portable-test
make gemma4-chat-test
build/quench inspect "$HOME/models/gemma-4-12B-it-4bit"
# Optional feature fixtures. The harness verifies their SHA-256 hashes.
curl -fLsS https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg -o build/dog.jpg
curl -fLsS https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav -o build/jfk.wav
curl -fLsS https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4 -o build/flower.mp4
# Only inside the approved maintenance procedure
quench-build gpu --consumers-paused -- python3.15 tests/gemma4_test.py "$HOME/models/gemma-4-12B-it-4bit"
quench-build gpu --consumers-paused -- python3.15 tests/gemma4_test.py "$HOME/models/gemma-4-12B-it-4bit" --features
quench-build gpu --consumers-paused -- python3.15 tests/gemma4_test.py "$HOME/models/gemma-4-12B-it-4bit" --long
```

The [CPU test](../tests/gemma4_chat_test.py) matched 136 tokenizer round trips and 25 rendered prompts against the checkpoint, including Unicode, byte fallback, whitespace, prior reasoning thinking on/off, mixed media markers, function declarations and call history. It also checks channel parsing and rejection of unsupported messages. The two shards total 6,741,039,511 bytes, including headers. Their SHA-256 values in shard order are `0d58feed0c98a69c07317b4481aeae5ab2785f12a496ea96ab24c4842808de78` and `5b00a1bcb596ce6e827b4cdea6ecf2a0f35bb01306eb87c1ea4b3bcde36c7755`.

## What worked and what failed

December 14, 2026 on the 48 GiB M5 Max. The first Metal graph loaded all weights, then returned an invalid token. Replaying individual operations isolated ten non-finite values in the first layer’s gated GELU output. Both inputs were finite. Bounding the tanh argument at ±10 and using precise tanh fixed the failure. The output softcap uses the same guard.

The [isolated GPU test](../tests/gemma4_test.py) ran Quench and MLX-LM sequentially on the same export. All 13 greedy IDs across four prompts matched through the end-of-turn token. The first prediction's 262,144 logits differed slightly. The table compares each complete row to MLX-LM.

| Prompt | Input IDs | Reply | Cosine similarity | Max absolute difference |
| --- | ---: | --- | ---: | ---: |
| Arithmetic | 26 | 4 | 0.999917 | 0.5625 |
| Capital of France | 25 | Paris | 0.999988 | 0.625 |
| Copy six words | 24 | red green blue orange pink yellow | 0.999973 | 0.75 |
| Arithmetic after repeated filler | 1,187 | 4 | 0.999686 | 0.703125 |

At a 128-row chunk size the local ring wraps at 1,151 rows. Additional splits at 1,023, 1,025 and 1,129 gave the same answer. The fixed CLI matched the engine for all 32 IDs with drafting off. Cancellation, retry, same-seed sampling, top-k one, invalid IDs, capacity overflow, mismatched window size and NVFP4 rejection passed. The original text-only build rejected tools and images. The updated 2,048-position server returned the same direct and streamed answer and emitted reasoning when requested.

### Feature checks

The December 14 rerun preserved all 13 greedy IDs. The feature suite also exercised the following cases.

| Check | Observation |
| --- | --- |
| Inline media | The dog JPEG (278 prompt IDs) returned “Dog”. Six sampled flower frames (477 IDs) yielded a blooming red flower. Each request reported zero cached tokens. |
| Speech | An audio-first prompt asking for transcription led to commentary. The instruction-first example above (310 IDs) recovered “ask not what your country can do for you”. The transcript used singular “american” and omitted punctuation. The test requires the key phrase. |
| Tools | Regular and streamed calls requested `get_weather` with `city` set to Paris. The repeated prompt reused 73/73 positions. With the simulated result the model reported 23 degrees and reused 69/104 positions. |
| Cache safety | A short exact replay reused 24/24 IDs. A branch reused 21. Replaying a 1,187-ID prompt after ring wrap worked. Forking behind the oldest resident key forced a cold prefill and matched the uncached result. |
| Speculation | With a two-token match the streaming engine accepted four of seven proposals on the six-word task. The seven-output CLI accepted three of three. Complete greedy and seeded test outputs matched the copy-disabled path. Cancellation after five tokens and retry passed. |

These are correctness fixtures. Media results are behavioral checks. No end-to-end speedup or media logit parity has been established. See [long prompts](#long-prompts-in-opencode) for later text checks. Open-ended answer quality, sustained speed and memory pressure during long conversations remain unmeasured. The Qwen4 tool timings elsewhere in this repository apply only to Qwen4.

## Live service check

These observations apply to the original text deployment. See [feature checks](#feature-checks) for the subsequent media, tools and copy build.

On December 14 the [#182 build](https://github.com/DeeStiz/quench/pull/182) added `gemma-4-12B-it-4bit` as the fifth entry on port 8090. Explicit loading selected Gemma at 65,536 positions with BF16 KV and no drafter in that first build. The greedy capital-of-France request returned `Paris` and stopped after two generated IDs. Explicit loading then switched back to the original Qwen4.

The new shader library changed the [tuning cache key](tuning.md#how-choices-are-made). The original Qwen4 initially reported the fallback cap of eight DFlash2 rows. A fresh deep BF16 calibration with the installed DFlash2 drafter reproduced the reference IDs at four, six and eight rows. The trials took 1.0274, 0.9505 and 0.9452 seconds respectively. Eight missed the required 3% gain over six. After restart, health returned OK and the active Qwen4 catalog entry reported 131,072 positions, BF16 KV and a six-row cap. This was a configuration and switching check. The 65,536-ID Qwen4 tool benchmark was not repeated.
