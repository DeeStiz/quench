# Gemma 4 (E2B, E4B, 12B Unified, 26B-A4B MoE, 31B Dense)

Quench runs instruction-tuned [Gemma 4 releases](https://gemma.ai/models/releases/) locally on Apple Silicon through a modular adapter (`gemma4_config`, `gemma4_moe`, `gemma4_park`, `gemma4` text backbone, and standalone `gemma4_vit` / `gemma_project` media connectors).

| Variant | Pinned export / revision | Verified status | Modalities |
| --- | --- | --- | --- |
| **Gemma 4 12B Unified** | [`mlx-community/gemma-4-12B-it-4bit`](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/tree/73bcf09092aa277861d5a191b989b666f7f32e8f) (`73bcf09092aa277861d5a191b989b666f7f32e8f`) | Text, tools, thinking, reuse, copy drafts, image/audio/video verified vs MLX-LM | `image_input`, `audio_input`, `video_input` |
| **Gemma 4 26B-A4B MoE** | [`mlx-community/gemma-4-26b-a4b-it-4bit`](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit/tree/0d77464eeb233a2da68ebf9d7dc4edaac7db956d) (`0d77464eeb233a2da68ebf9d7dc4edaac7db956d`, 15.34 GB) | Text, tools, thinking, reuse, copy drafts, and inline images (`gemma4_vit`) verified vs MLX-LM / MLX-VLM | `image_input` only (`audio_config: null`) |
| **Gemma 4 31B Dense** | [`mlx-community/gemma-4-31b-it-4bit`](https://huggingface.co/mlx-community/gemma-4-31b-it-4bit/tree/696d436c404745a59f30e4939a658162b0a9e57f) (`696d436c404745a59f30e4939a658162b0a9e57f`) | Config parser (`1,654` expected text tensors) and `32/16` + `32/4` attention kernels unit-tested; this file has not run. [The GGUF file](#gguf-files) answers short requests | `image_input` only |
| **Gemma 4 E2B** | [`mlx-community/gemma-4-e2b-it-4bit`](https://huggingface.co/mlx-community/gemma-4-e2b-it-4bit/tree/238767527555cb75a05732a84dff5d6ba0dd6809) (`238767527555cb75a05732a84dff5d6ba0dd6809`, 3.58 GB) | Text, tools, thinking, JSON schemas, reuse, parking and copy drafts [checked against FP32 and mlx-lm](#e2b-and-e4b), pictures [against transformers](experiments.md#pictures-for-every-gemma-4-size) | `image_input` only |
| **Gemma 4 E4B** | [`lmstudio-community/gemma-4-E4B-it-MLX-4bit`](https://huggingface.co/lmstudio-community/gemma-4-E4B-it-MLX-4bit/tree/ce713a0013bb7090305edfb8e3773a07ccae35c1) (`ce713a0013bb7090305edfb8e3773a07ccae35c1`, 6.86 GB) | Text and copy drafts [checked against FP32 and mlx-lm](#e2b-and-e4b). Tools, reuse and parking only tested on E2B. Pictures [checked against transformers](experiments.md#pictures-for-every-gemma-4-size) | `image_input` only |

Keep each checkpoint's config, index, weight shards, tokenizer and chat template together. The tested local directories are `~/models/gemma-4-12B-it-4bit` and `~/models/gemma-4-26b-a4b-it-4bit`.

## Selecting the model

Check `GET /v1/models` for the exact ID. On a shared server, switching unloads the active engine and loses its cached conversation state. An unknown ID can fall back to the active engine unless the server uses `--strict-model`. [Explicit loading](server-api.md#selecting-a-model) rejects unknown IDs.

```sh
curl -fsS http://127.0.0.1:8090/v1/models/load -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-12B-it-4bit"}'
curl -fsS http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-12B-it-4bit","messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"temperature":0,"max_tokens":16}'
```

Use `"stream":true` for server-sent events or `"enable_thinking":true` for a reasoning channel. The [sampling defaults](server-api.md#gemma-4-chat) follow the checkpoint. The default server capacity is 65,536 positions including the reply. The 12B and larger models allow 262,144 positions, E2B and E4B 131,072, and Quench runs them [up to that](memory-planning.md#longest-context). Most checks below cover shorter prompts.

Start with an optional system or developer message, followed by user and assistant messages. Use strings for plain text or an array of parts for mixed inputs. This adapter uses BF16 KV. Other Gemma sizes need separate validation.

## Long prompts in OpenCode

Switching a long conversation to Gemma sends the history to a newly loaded model. On December 14, OpenCode switched after a 39,648-token Nemotron prompt. Gemma opened in 3.27 s. More than nine minutes later there was still no reply. A stack sample showed Quench waiting on Metal in Gemma prefill. The serial worker could not answer a health check. The turn was interrupted, so the exact Gemma token count and time to completion are unknown.

The [adapter](../src/gemma4.c) now uses staged projections and [tiled attention](../src/gemma4.metal) from 16 rows. Each SIMD group processes 128 channels and shares partial scores with its peers. The matrix library for Macs without matrix units uses the 8×8 blocks of `src/attention_blocks.h` instead. For short batches (`m < 16`) on the row kernels, global attention from 512 prior tokens uses GQA-grouped partitioned decode (`gemma_global_gqa_parts`, one threadgroup per KV head reading `bfloat4` vectors once across all grouped query heads — 8× less KV traffic on 26B-A4B/31B and 16× less on 12B) and sliding attention from 128 prior tokens uses partitioned branchless decode (`gemma_local_gqa_parts` + `gemma_local_merge`). The [decode kernels](#decode-kernels) use the same two at every position. The partial results take about 8 MiB of scratch on the 12B and 26B-A4B, or 16 MiB with room to check eight rows of copied drafts. Sliding layers preserve their window (1,024 tokens, 512 on E2B and E4B) and bidirectional image spans. Global layers remain causal, so later chunks can take longer. The server sends SSE comments between chunks. It checks for disconnection there and discards an unfinished prefix if the stream fails. Clients need not display comments.

To check progress on this Mac, watch `~/.local/state/quench/server.log` for `Gemma prefill`. Prompt and response text are not logged by this check. An identical text retry can reuse all prompt tokens. A model switch, a media request or a branch older than the ring can require another cold pass.

The optimized build retained all 13 greedy IDs from the four MLX-LM fixtures below. First-row logit cosine similarity was at least 0.99969, with maximum absolute error 0.75. Media, tool, prompt reuse and speculative checks passed again.

The [long test](../tests/gemma4_test.py) on the 48 GiB M5 Max uses 2,400 inventory rows, 38,430 prompt tokens, greedy sampling and a five-token reply. It closes the stream after the first progress comment. Quench detected the disconnect at 6,144 tokens after 2.91 seconds. The identical retry started cold and returned 7684. The next retry reused all 38,430 tokens.

| Development build | Server first token | Five-token decode | Cached first content |
| --- | ---: | ---: | ---: |
| Tiled projections and attention, repeated global scores | 84.39 s | 3.4 tokens/s | 4 ms |
| Shared partial scores | 38.70 s | 3.3 tokens/s | 4 ms |
| Shared scores and partitioned global decode | 28.05 s | 16.4 tokens/s | 4 ms |

These are individual functional runs with the model already loaded. The final cold request took 30.03 s to first content including the tail of the cancelled request. The last change applies to short batches and does not explain the variation in cold prefill. These times cannot establish sustained rates or a speedup against the interrupted OpenCode request. The test also compares attention with a NumPy reference including wrap, partial tiles and image spans, and compares partitioned decode to tiled attention for 1, 8 and 15 rows.

## E2B and E4B

The two small models run on the same adapter as the larger ones. They add four things:

- **Shared caches.** The last 20 of E2B's 35 layers and the last 18 of E4B's 42 compute only queries. They read the keys and values of the last earlier layer of their kind, sliding or full, so only 15 and 24 layers have a cache.
- **Inputs for every layer.** A second embedding table gives each token 256 values per layer. A projection of the token's normal embedding is added to them, and each layer mixes its share in after its feed-forward.
- **A window of 512 positions** in the sliding layers, against 1,024 in the larger models. Full layers have their own value projection.
- **A feed-forward twice as wide** in E2B's shared layers.

The second table takes 1.23 GiB in a 4-bit E2B file and 1.48 GiB in E4B's. A step reads one row per token, so Quench maps the table from the file, copies the rows of the current step ([`src/gemma4_table.c`](../src/gemma4_table.c)) and never gives the table to Metal. `quench check` lists it as read from disk as needed. On Apple platforms, `gemma4_table_copy` splits batches of at least 64 rows into parallel chunks of 32. In the [E4B-shaped CPU test](experiments.md#gateddeltanet-8-row-prefill-parallel-ple-copy-and-dropped-prefill-trials), copying 2,048 scattered rows took 0.120 ms against 0.609 ms with identical bytes. This measures only the copy.

The rest needs this much Metal memory:

| File | 8,192 positions | 65,536 positions |
| --- | ---: | ---: |
| E2B, 4-bit | 1.50 GiB | 1.83 GiB |
| E4B, 4-bit | 2.90 GiB | 3.77 GiB |
| E4B, 4-bit with an 8-bit feed-forward (LM Studio) | 4.47 GiB | 5.34 GiB |

These are plans for text from the tensor headers, not measurements. A file with an image encoder needs [0.13 GiB more](#media-inputs) while it reads a picture, and the plan includes that.

On an M5 Max E2B decodes 231 tokens/s and E4B 91, against 133 and 80 for mlx-lm. mlx-lm reads a 4,096-token prompt about twice as fast ([results](experiments.md#december-23-2026-gemma-4-e2b-and-e4b)).

They read text and [pictures](#media-inputs). Their encoder is smaller than that of the 26B-A4B and 31B, and rows of a picture use the padding token's inputs in every layer. The small models also have an audio encoder, which Quench doesn't run. The server answers a request with audio or video with status 400, and `/v1/models` leaves those capabilities out.

With thinking off, the templates of the larger models open a reply with an empty thought. Those of E2B and E4B don't. Quench reads which one applies from the checkpoint's `chat_template.jinja`. A [structured reply](server-api.md#structured-replies) from E2B or E4B with thinking off therefore isn't allowed to start with a thought ([why](experiments.md#december-23-2026-gemma-4-e2b-and-e4b)).

## Weight formats

Quench runs MLX conversions of all five sizes (E2B, E4B, 12B, 26B-A4B and 31B) with 3, 4, 5, 6 or 8-bit codes in groups of 32, 64 or 128. The width and group size may change from one matrix to the next. oQ and OptiQ files do that, and so do recent 4-bit files of the 26B-A4B, which keep its dense layers at 8 bits. The 26B-A4B's router and the image and audio projections can also stay in BF16. Scales, biases and norms must be BF16. Any other format (`lut4`, MXFP4/MXFP8/NVFP4, F16/F32 scales) is refused with the name of the matrix, except in an image or audio projection: the text model still loads and `/v1/models` leaves out `image_input` or `audio_input`.

`quench check` plans this much memory for text at 65,536 positions, and [0.13 to 0.23 GiB more](#media-inputs) for files that can read pictures:

| Published files | Weights | Memory |
| --- | --- | --- |
| `lmstudio-community/gemma-4-12B-it-MLX-` `4bit`, `5bit`, `6bit`, `8bit` | One width | 8.48, 9.87, 11.25 and 14.03 GiB |
| `Jundot/gemma-4-12B-it-oQ4e-mtp` | 4-bit, some matrices at 5, 6 or 8 | 8.90 GiB |
| `lmstudio-community/gemma-4-26B-A4B-it-MLX-` `4bit`, `5bit`, `6bit`, `8bit`, `gemma-4-26B-A4B-it-QAT-MLX-4bit` | One width for attention and experts, 8 bits for the dense layers and the router | 15.66, 18.53, 21.40 and 27.15 GiB, QAT 15.66 GiB |
| `Jundot/gemma-4-26B-A4B-it-oQ4e-mtp` | 4-bit experts, 8-bit dense layers and attention, BF16 router | 16.27 GiB |
| `mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit` | 4 and 8 bits, also within the experts | 18.60 GiB |
| `lmstudio-community/gemma-4-31B-it-MLX-` `4bit`, `5bit`, `6bit`, `8bit` | One width | 23.93, 27.50, 31.08 and 38.22 GiB. The last does not fit on a 48 GB Mac at this length |

These figures come from the published settings and tensor headers. Of 85 public MLX files of these sizes checked that way on December 22, 2026 (before 3-bit and group-32 support was added), 63 loaded, making up 96% of the downloads. Images worked with 52 of them, and the other 11 were text-only conversions without image weights. Quench still refuses MXFP4, MXFP8, NVFP4, `lut4`, F16 or F32 scales, or other tensor names, and names the first matrix it cannot read, its format and the formats it supports. The MTP head in oQ files (`language_model.mtp.*`) is not loaded.

Tested with copies of the 12B and 26B-A4B that hold the 4-bit weights in the wider formats, not with the published files above. Over four prompts Quench was on average about as close to an FP32 reference as mlx-lm was, and three checks [missed their limits](experiments.md#december-22-2026-mlx-files-with-other-widths-for-gemma-4). The 12B decoded at 40 tokens/s with 5-bit weights and 31 with 8-bit ones, and copied drafts reached 113.

### GGUF files

A Gemma 4 GGUF file runs from [a folder of its own](commands.md#where-models-are-found), with chat, tools, thinking, reuse, parking and copied drafts as from an MLX file. Pictures need [a second file](#image-projectors-for-gguf). Quench reads the matrices as they are packed in the file. `quench check` plans this much memory for 65,536 positions without the projector:

| Files | Memory | State |
| --- | --- | --- |
| [E2B](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) `Q4_K_M` | 1.92 GiB, plus 1.50 GiB of tables read from the file as needed | [Runs](experiments.md#gemma-4-and-inkling-2-from-gguf) |
| E2B `Q4_0`, `Q8_0` | 1.86 and 2.92 GiB, plus 1.50 and 2.32 GiB of tables | Headers checked |
| [E4B](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) `Q4_K_M` | 3.99 GiB, plus 1.80 GiB of tables | [Runs](experiments.md#the-other-gemma-4-sizes-from-gguf) |
| [12B](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) `UD-IQ2_M`, `Q4_K_M`, `Q8_0` | 6.16, 8.87 and 14.03 GiB | `Q4_K_M` [runs](experiments.md#the-other-gemma-4-sizes-from-gguf); headers checked for the others |
| [26B-A4B](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) `UD-IQ2_M`, `UD-IQ4_XS`, `MXFP4_MOE`, `UD-Q4_K_M`, `Q8_0` | 11.48, 14.82, 17.57, 17.94 and 27.17 GiB | `UD-Q4_K_M` [runs](experiments.md#the-other-gemma-4-sizes-from-gguf); headers checked for the others |
| [31B](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) `Q4_K_M` | 24.91 GiB | [Runs](experiments.md#the-other-gemma-4-sizes-from-gguf) |

"Headers checked" means that `quench check` accepts every tensor name, type and shape of the published file, but the model has not run. In all it accepts 49 files: 19 of E2B, 1 of E4B, 13 of 12B and 16 of 26B-A4B, with types from `UD-IQ2_XXS` to `UD-Q8_K_XL`. Of the 31B, only the file above was looked at.

The larger sizes write more slowly from GGUF than from MLX: 45 tokens/s against 60 for the 12B and 86 against 131 for the 26B-A4B ([timings](experiments.md#the-other-gemma-4-sizes-from-gguf)). The [decode kernels](#decode-kernels) read MLX weights only, so a GGUF file decodes with the kernels of a short prompt.

Two kinds of file are refused with the reason:

- **Unquantized experts.** `UD-Q8_K_XL` of the 26B-A4B keeps some experts in BF16.
- **An unquantized E2B or E4B**, because the table with inputs for every layer has to be packed.

The draft model (`mtp-*.gguf`) that is published beside these files [works too](#draft-model).

#### Image projectors for GGUF

The image encoder of a GGUF model is published as a file of its own, `mmproj-*.gguf`. Put the one of the same model in a folder called `companions` inside the model's folder:

```sh
dir="$HOME/models/gemma-4-E4B-it-Q4_K_M"
hf download unsloth/gemma-4-E4B-it-GGUF mmproj-BF16.gguf --local-dir "$dir/companions"
build/quench check "$dir"
```

`quench check` then lists `images` among what the model can do, and for the 12B also `audio` and `video`. The file takes 0.92 GiB for E2B and E4B, 0.16 GiB for the 12B, and 1.11 and 1.12 GiB for the 26B-A4B and 31B. Quench reads it from disk for every new picture and keeps none of it in memory afterwards.

- **Which files.** BF16, F16 and F32. A quantized projector (`Q8_0`) is refused.
- **What is checked.** Settings, the name, type and shape of every tensor, and that the projector makes embeddings of this model's width, which differs between all five sizes. If something is wrong, `quench check` says what, and the model runs with text only.
- **One at a time.** With two files called `mmproj*.gguf` in the folder Quench uses neither and names both.
- **Audio.** The files of E2B and E4B hold an audio encoder too, which Quench leaves alone.

## Media inputs

| Model | Pictures | Audio | Video | Memory while reading |
| --- | --- | --- | --- | ---: |
| E2B, E4B | yes | no | no | 0.13 GiB |
| 12B | yes | yes | yes | 0.23 GiB |
| 26B-A4B, 31B | yes | no | no | 0.20 GiB |

This holds for MLX files that include the encoder and for GGUF files with [their projector](#image-projectors-for-gguf). `quench check` counts the memory in its plan, although it is freed before the reply starts.

Check for `image_input`, `audio_input` and `video_input` under `quench.capabilities`. The server checks the projection tensors at registration. Send up to four attachments across the request, each at most 16 MiB decoded. Use inline data in user messages. Remote URLs and filesystem paths are rejected. Replace the ellipses below with base64 data without line breaks.

| Part | Processing |
| --- | --- |
| `{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}` | Single JPEG or PNG (`image/png`), up to 50 megapixels. Up to 280 RGB patches of 48 × 48 pixels. |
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

For `finish_reason: "tool_calls"`, read `message.tool_calls` or collect the streamed deltas. The [renderer and parser](../src/chat_gemma4.c) translate between [Gemma control tokens](https://gemma.ai/get-started/prompt-formatting/) and OpenAI function calls. Names must match declared functions and arguments must parse as JSON objects. Use [structured replies](server-api.md#structured-replies) to require a specific call or enforce supported constraints with `"strict": true`. Use `tool_choice: "none"` to hide the declarations.

A property can have a single type, a type list such as `["string","null"]`, or no type, as in `{"enum":["north","south"]}`. For the last two forms Quench [shows the choices](experiments.md#gemma-tool-properties) in Gemma's array-item notation. It leaves local references in place and includes the parameter definitions once. Use object schemas for properties and simple names (letters, digits, underscore, hyphen or dot). Gemma reserves `<|"|>` as a string delimiter.

Validate the returned arguments before deciding whether to run the function. Append the assistant message and then `{"role":"tool","tool_call_id":"<returned id>","content":"Sunny, 23 degrees Celsius."}` to the history. Resend the tools. A mismatched call ID fails validation.

## Reuse, conversation parking, loop guard and speculative decoding

Text and tool turns reuse the resident token prefix. An exact prompt can restore the final logits. A changed suffix resumes only while the sliding layers still contain the needed rows, including after speculative writes. An older branch falls back to a fresh prefill. Read `usage.prompt_tokens_details.cached_tokens` or disable reuse with `--no-reuse`. Media requests always prefill from scratch and replace the live text prefix, which comes back only if parking saved it.

When `--park` is enabled (server default 8 slots / 8 GiB, or bounded per model with `--park-gib`), switching to a different conversation or major branch parks the active conversation's global KV, active sliding ring rows (preserving keys back to `min(saved_count, valid) - window` for thought-stripped follow-ups), token history and saved prompt logits in host RAM via [`src/gemma4_park.c`](../src/gemma4_park.c). Returning to a parked conversation atomically swaps the live and parked contexts (`QD_CAP_PARK`), avoiding cold prefills when parallel coding agents alternate. With `--park-dir`, the start of a long text prompt also [survives a restart](server.md#keep-the-prompt-cache-across-restarts).

The server uses an eight-token match against earlier prompt and generated IDs (`copy_gram = 8`, matching Qwen4 MoE) to propose up to seven following IDs. Gemma verifies them together in one causal pass. Decoding commits only matching predictions, stops at the first disagreement and continues from the target prediction. Sampling draws once per emitted token. The active catalog entry reports `draft_mode: "copy"`. The [fixed-token CLI](fixed-token-generation.md) opts in with `--copy-drafts 8 --copy-limit 7` (or `--copy-drafts 2` in feature tests). This method needs no other weights. A [draft model](#draft-model) can write where there is nothing to copy.

To prevent runaway repetition loops on long prompts, the server enables the sentence-cycle detector and a token-level periodic repetition guard (`qc_loop_feed_id` in [`src/chat.c`](../src/chat.c)): inside reasoning, repeating periods of 1–64 tokens over at least 128 tokens (≥6 cycles) close the thought channel (`101`); outside reasoning, repeating periods over at least 384 tokens (≥8 cycles) stop generation cleanly.

## Draft model

Google publishes a small draft model for every size, `gemma-4-*-it-assistant`. It proposes the next few tokens, and Gemma checks them together in one step. Replies are the same tokens as without it, greedy and sampled, and come sooner when many proposals are right. GGUF collections call the same model `mtp-gemma-4-*.gguf`.

```sh
dir="$HOME/models/gemma-4-E4B-it-Q4_K_M"
hf download unsloth/gemma-4-E4B-it-GGUF mtp-gemma-4-E4B-it.gguf --local-dir "$dir/companions"
build/quench serve "$dir"
```

Either form works with either kind of target. `--dflash DIR` takes a folder with Google's `model.safetensors` and `config.json`, a folder with the GGUF file, or a model's `companions` folder, where an [image projector](#image-projectors-for-gguf) may lie beside it. `quench serve` and `quench run` look in the model's `companions` folder first, then among the installed models. A server started with `--models-dir` uses the one in the `companions` folder of a model it finds there, for the sizes and formats marked yes below. A draft for another size is refused with the reason. `/v1/models` reports `draft_mode: "mtp"`.

**What you gain.** Tokens per second on a 48 GiB M5 Max over two to four prompts (a review of a long document, code, prose and math with thinking), without drafts and with the draft model and copies:

| Target | Greedy | Sampled | `quench serve` uses a draft it finds |
| --- | ---: | ---: | --- |
| E2B GGUF `Q4_K_M` | 151 → 229 | 145 → 209 | yes |
| E4B GGUF `Q4_K_M` | 95 → 159 | 93 → 151 | yes |
| 12B GGUF `Q4_K_M` | 48 → 77 | 48 → 74 | yes |
| 26B-A4B GGUF `UD-Q4_K_M` | 86 → 147 | 86 → 139 | yes |
| 31B GGUF `Q4_K_M` | 22 → 33 | 21 → 33 | yes |
| E2B MLX 4-bit | 227 → 236 | 229 → 239 | no |
| E4B MLX 4-bit | 89 → 98 | 91 → 105 | no |
| 12B MLX 4-bit | 61 → 67 | 60 → 63 | no |
| 26B-A4B MLX 4-bit | 133 → 129 | 123 → 128 | no |

GGUF targets gained on every prompt, except that E2B's prose stayed level. MLX targets gained most on math and code and lost up to 18% on other prompts, so there you choose with `--dflash`. The 31B from MLX has not been timed and needs `--dflash` too. Nor has any M1 to M4, where `serve` decides as in the table. [All measurements](experiments.md#gemma-4s-own-draft-models) have acceptance and step times.

A [later E2B MLX test](experiments.md#short-verification-blocks-on-mlx-4-bit-weights) used five prompts, 96 IDs per reply and the built-in costs. With BF16-scale Q4 weights the verifier now uses smaller kernels for two to four rows. Checking two rows fell from about 7.3 to 4.6 ms, while greedy replies with the assistant gained about 1%. Compare within that run because the prompts and reply lengths differ from the table above.

**How it works.** The draft is four blocks that compute only queries. They read the keys and values of Gemma's last sliding and last full layer that have a cache, so the draft keeps no state, and nothing has to be undone when a token is rejected. A step takes Gemma's embedding of the last token and its last hidden row, and leaves the next token and hidden row. Its matrices run in 8 bits: GGUF files have them so, and BF16 ones are packed while they load. The code is in [`src/gemma4_draft.c`](../src/gemma4_draft.c) and [`src/gemma4_draft_run.c`](../src/gemma4_draft_run.c).

- **Copies come first.** The draft model writes only where the text has nothing to copy.
- **How many tokens.** Between none and `--dflash-max-rows` − 1 (default 8, so seven), from what was accepted lately and what a step costs on the M5 Max. When drafting doesn't pay, Gemma takes 24 plain steps and tries again. The choice counts tokens and not time, so a repeated request does the same work.
- **Equal rows.** In a GGUF target, a checked block ends where attention would split its keys differently for a single row. Rounding would otherwise change a close choice now and then.
- **Memory.** 0.08 GiB for E2B and E4B, 0.42 GiB for the 12B and 26B-A4B, 0.46 GiB for the 31B. `quench check MODEL --dflash DIR` includes it.
- **Left out.** Google's files for E2B and E4B also have a head that scores only clusters of likely tokens. Quench scores all tokens, which was accepted slightly more often.

## Decode kernels

For GGUF Q4_K and Q6_K, the [12B projection trial](performance-trials.md#gemma-4-packed-decode)
reports decode and overall request time separately. The following
describes the shipped kernels.

On dense checkpoints and on 26B-A4B MoE (`hidden <= 4096`) whose matrices use 3, 4, 5, 6 or 8-bit codes in groups of 32, 64 or 128, decode steps and copied-draft verification use [`src/gemma4_step.metal`](../src/gemma4_step.metal) (with `gemma_step_moe_prep` / `gemma_step_join_moe` for 26B-A4B, raising decode from [128.1 to 152.9 tok/s](experiments.md#mlxgguf-formats-gemma-4-moe-fused-decode-qwen38-dflash2-nax-verify-and-parallel-gguf-load)). The norms, the GELU gate and the residual adds of a step run inside the projections beside them, on the products that the [Qwen3.5 decode kernels](server-api.md#qwen35-decode-kernels) use. A layer has nine stages that wait for an earlier one, against fifteen before. With 4-bit weights, blocks of up to two and up to four rows have [smaller kernels](experiments.md#short-verification-blocks-on-mlx-4-bit-weights) than those of five to eight. Prompts keep their kernels.

A layer whose gate and up matrices have different widths or group sizes, or an MoE model with `hidden > 4096` or per-layer inputs, keeps the row kernels for the whole file.

The decode kernels round to BF16 less often than the row kernels, so a decoded ID's logits differ slightly from a prefill of the same IDs, and a resumed conversation can part from a fresh one at a near tie. Attention splits a row's keys into the same runs at every length and block size, so a block of copied drafts gives each row the bits of a one-row step, and copies never change the output. A copy that ends with the history goes on with its period to fill the block.

Set `QUENCH_GEMMA4_DECODE=rows` to decode on the row kernels. `make gemma4-decode-accuracy` compares the two on a real checkpoint, and runs with and without copies. On `gemma-4-12B-it-4bit` it fails: on raw text the kernels differ by a mean KL of up to 0.074, above its limit of 0.005. They ship [as an exception](experiments.md#december-22-2026-gemma-4-decode-kernels). `tests/affine_oracle.py decode` and `judge-decode` measure both against an FP32 forward ([results](experiments.md#december-22-2026-gemma-4-decode-kernels)).

## Adapter integration

The Gemma 4 stack is split into these modules:

- **Config & role validation ([`src/gemma4_config.h`](../src/gemma4_config.h), [`src/gemma4_config.c`](../src/gemma4_config.c)):** Pure C23 with no Metal dependency (tested on CPU by `make gemma4-config-test`). Parses `config.json` for `gemma4_unified` (`gemma4_unified_text`) and `gemma4` (`gemma4_text`), including the [format of each matrix](#weight-formats), and validates exact 1D/2D/3D tensor shapes, dtypes, byte lengths and alignment (`1,324` text tensors for 12B, `1,339` for 26B-A4B, `1,654` for 31B, `1,096` for E2B, `1,355` for E4B).
- **Matrix kernels ([`src/gemma4_ops.h`](../src/gemma4_ops.h), [`src/gemma4_ops.c`](../src/gemma4_ops.c)):** Pure C23 with no Metal dependency (tested on CPU by `make gemma4-ops-test`). Picks the kernel of each projection from its width and the number of rows. 4-bit matrices and 8-bit routers keep the kernels Gemma has always run, because its saved outputs depend on their rounding. The other widths use [`src/affine_format.h`](../src/affine_format.h): row kernels up to 8 rows, where a row gets the same bits as when it runs alone, short tiles up to 16 and staged tiles above.
- **Decode steps ([`src/gemma4_step.h`](../src/gemma4_step.h), [`src/gemma4_step.c`](../src/gemma4_step.c), [`src/gemma4_step.metal`](../src/gemma4_step.metal)):** Pure C23 graph builder (tested on CPU by `make gemma4-step-graph-test`) for one row or a block of up to eight. Plain one-row steps run through `qd_step_run` ([`src/graph_cache.h`](../src/graph_cache.h)), which encodes the next step while one runs. See [decode kernels](#decode-kernels).
- **Mixture-of-Experts subsystem ([`src/gemma4_moe.h`](../src/gemma4_moe.h), [`src/gemma4_moe.c`](../src/gemma4_moe.c), [`src/gemma4_moe.metal`](../src/gemma4_moe.metal)):** Allocated and emitted only when `enable_moe_block` is true. Implements `gemma4_moe_router_norm` (`rms_norm(x, scale * H^-0.5)`), `router.proj` at any of the widths or in BF16, `gemma4_moe_route` (top-`K` selection with softmax over the selected `K` logits × `per_expert_scale`), fused decode/short-batch kernels (`gemma4_moe_geglu_q{gate}_q{up}` + `gemma4_moe_down_q{down}` for `m <= 8`), and [expert-grouped prefill](#fused-expert-prefill) (`expert_plan`, `affine_staged_q{gate}_q{up}_glu_dual32_geglu`, `affine_staged_q{down}` in mode `p[4]=2`, shared `qd_expert_combine` for `m > 8`), then `post_feedforward_layernorm_2` + `gemma4_moe_add` (`h1 + h2`) before the shared `post_feedforward_layernorm`.
- **Host-RAM conversation parking ([`src/gemma4_park.h`](../src/gemma4_park.h), [`src/gemma4_park.c`](../src/gemma4_park.c)):** Pure C23 with no Metal dependency (tested on CPU by `make gemma4-park-test`). Provides bounded-byte LRU storage of global KV prefixes, wrapped sliding ring slices, token histories and exact-prompt logits, with atomic `gemma4_park_swap` (safe even with a 1-slot budget).
- **Shared text backbone ([`src/gemma4.c`](../src/gemma4.c), [`src/gemma4.metal`](../src/gemma4.metal)):** Dispatched from [`src/adapter.c`](../src/adapter.c) as architecture `"gemma4"`. Shares packed matrix helpers ([`src/layer_ops.metal`](../src/layer_ops.metal), [`src/affine_rows.metal`](../src/affine_rows.metal), [`src/staged.metal`](../src/staged.metal)) and fuses post-block RMSNorm, residual add, optional layer scalar and next-block RMSNorm per row in `gemma_post_norm_residual`. Parameterizes `H`, `FF`, `embed_scale`, `n_heads`, `kv_heads`, `global_kv_heads` and `layer_types` per model (`16/8/1` on 12B, `16/8/2` on 26B-A4B, `32/16/4` on 31B, `8/1/1` on E2B, `8/2/2` on E4B). Global layers of the three larger models share `k_proj` with values before normalization, those of E2B and E4B have their own `v_proj`. All of them apply proportional RoPE (`partial_rotary_factor = 0.25`, `theta = 1e6`). Sliding KV rings hold the window plus `chunk - 1` rows (`1,024 + chunk - 1` on the larger models, `512 + chunk - 1` on E2B and E4B); only sliding layers attend bidirectionally within an image or video frame.
- **Modular media connectors:** Per-connector capability masks in [`src/vision_input.h`](../src/vision_input.h) and [`src/vision_adapter.c`](../src/vision_adapter.c) ensure `/v1/models` and [`src/gemma_media.m`](../src/gemma_media.m) advertise and accept only supported modalities per checkpoint:
  - **12B Unified ([`src/gemma_project.c`](../src/gemma_project.c)):** Direct 48 × 48 RGB patch and 640-sample audio projection (`image_input`, `audio_input`, `video_input`).
  - **E2B / E4B ViT (the same file):** 16 layers with `H=768`, 12 heads × `d=64` and a feed-forward of 3,072, without `std_bias`/`std_scale`. Every projection clips its input and output to bounds stored in the checkpoint (`image_input` only).
  - **GGUF projectors ([`src/gemma_mmproj.c`](../src/gemma_mmproj.c)):** Finds and checks `companions/mmproj*.gguf` without Metal (`make gemma-mmproj-test`) and gives both encoders its tensors under their original names. Patch matrices are stored as three colour planes and the 12B's position table by axis first, so both are put back in order. [`src/gemma_media_memory.h`](../src/gemma_media_memory.h) has the buffer sizes that the encoders allocate and the planner counts.
  - **26B-A4B / 31B ViT ([`src/gemma4_vit.c`](../src/gemma4_vit.c)):** Standalone 27-layer `gemma4_vision` ViT (`H=1152`, 16 heads × `d=72`, 16 × 16 patches, 2D learned position embeddings, 2D RoPE `theta=100`, QKV RMSNorm, `scale=1` bidirectional attention, GeGLU MLP, 3 × 3 pooling × `sqrt(1152)`, `std_bias`/`std_scale`, and `embed_vision` `RMSNormNoScale` + a linear projection in BF16 or any of the [weight formats](#weight-formats)) over MPS (`vision_metal.h`) and Accelerate (`image_input` only when `audio_config` is null).
- **Tokenizer & chat ([`src/tokenizer.c`](../src/tokenizer.c), [`src/tokenizer_hf.c`](../src/tokenizer_hf.c), [`src/chat.c`](../src/chat.c), [`src/chat_gemma4.c`](../src/chat_gemma4.c)):** Matches `gemma4_unified`, `gemma4` and `gemma4_text` as `QT_FORMAT_GEMMA4` (the 26B-A4B `chat_template.jinja` is byte-for-byte identical to 12B Unified). Normalizes spaces to `▁`, applies ranked Unicode BPE merges, formats BOS/turn/thought/tool tokens, suppresses IDs 258882 and 258883 during generation, and stops on 1, 106 or 50.

## Reproducing the checks

Use the repository Python 3.15 environment with tokenizers 0.23.3 and Jinja2 3.1.6. The GPU comparison also needs NumPy 2.5.5, MLX 0.32.5 and MLX-LM 0.32.3.dev8+g0d4d3d04f with Unified support. These are test dependencies only. The [shared Mac procedure](../AGENTS.md) requires approval, paused consumers and a drained service before the exclusive command. Verify health before resuming consumers.

```sh
make all build/stages.metallib build/stream_cli build/stage_device.dylib
make portable-test gemma4-config-test gemma4-ops-test gemma4-park-test vision-input-test
make gemma4-chat-test
make gemma4-chat-test GEMMA4_MODEL="$HOME/models/gemma-4-26b-a4b-it-4bit"
build/gemma4_config_test "$HOME/models/gemma-4-12B-it-4bit" "$HOME/models/gemma-4-26b-a4b-it-4bit"
build/quench inspect "$HOME/models/gemma-4-12B-it-4bit"
build/quench inspect "$HOME/models/gemma-4-26b-a4b-it-4bit"
# Optional feature fixtures. The harness verifies their SHA-256 hashes.
curl -fLsS https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg -o build/dog.jpg
curl -fLsS https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav -o build/jfk.wav
curl -fLsS https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4 -o build/flower.mp4
# Only inside the approved maintenance procedure
quench-build gpu --consumers-paused -- python3.15 tests/gemma4_test.py "$HOME/models/gemma-4-12B-it-4bit"
quench-build gpu --consumers-paused -- python3.15 tests/gemma4_test.py "$HOME/models/gemma-4-12B-it-4bit" --features
quench-build gpu --consumers-paused -- python3.15 tests/gemma4_test.py "$HOME/models/gemma-4-12B-it-4bit" --long
quench-build gpu --consumers-paused -- python3.15 tests/gemma4_test.py "$HOME/models/gemma-4-26b-a4b-it-4bit"
quench-build gpu --consumers-paused -- python3.15 tests/gemma4_test.py "$HOME/models/gemma-4-26b-a4b-it-4bit" --features
```

Three checks cover [pictures](#media-inputs) on every size and format. The first compares the encoder with transformers in 32 bits on the CPU, from the same pixels, and needs torch and transformers 5.27.1. With `cpu` it doesn't use the GPU. The second sends pictures through a real server:

```sh
make build/lfm3_vision_cli build/quench-server build/stages.metallib
python tests/gemma4_vision_oracle.py encode "$HOME/models/gemma-4-E4B-it-MLX-4bit" build/lfm3_vision_cli cpu
# Only inside the approved maintenance procedure
quench-build gpu --consumers-paused -- python3.15 tests/gemma4_images_test.py build/quench-server "$HOME/models/gemma-4-E4B-it-MLX-4bit" --save build/replies.json
# E2B and E4B from MLX: does a 32-bit decoder choose the same tokens?
python tests/gemma4_reply_oracle.py "$HOME/models/gemma-4-E4B-it-MLX-4bit" build/replies.json number "two pictures"
```

The [other weight formats](#weight-formats) have their own checks. The kernel test covers every mix of widths. [`affine_oracle.py`](../tests/affine_oracle.py) then copies a 4-bit file into another format without changing a weight, so that one FP32 forward on the CPU can judge both engines on every copy.

```sh
make build/chat_cli build/qwen35_cli build/stream_cli
model="$HOME/models/gemma-4-12B-it-4bit"
python3.15 tests/affine_oracle.py widen "$model" build/12b-5bit 5bit
# Only inside the approved maintenance procedure
quench-build gpu --consumers-paused -- make affine-kernels-gpu-test gemma4-kernels-gpu-test
quench-build gpu --consumers-paused -- python3.15 tests/affine_oracle.py mlx build/12b-5bit build/chat_cli build/mlx.npz
quench-build gpu --consumers-paused -- python3.15 tests/affine_oracle.py quench build/12b-5bit build/mlx.npz build build/quench.npz
python3.15 tests/affine_oracle.py truth "$model" build/mlx.npz build/truth.npz
python3.15 tests/affine_oracle.py judge build/mlx.npz build/quench.npz build/truth.npz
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

### Fused expert prefill

For more than eight input rows, `expert_plan` counts routed slots with one threadgroup, then builds 16-row tiles and runs of at most 64 rows. Each slot records its expert row. The inverse map supplies the source token to the two projections. Every unused lane reads a valid token, and the final combination visits the original top-K order even when atomic increments assigned different row numbers.

[LiteRT's MoE delegate](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/ml_drift_delegate/delegate/composite/moe_experts_kernel.cc) uses an inverse map to avoid intermediate copies. Quench already combined expert outputs by slot. Here the input gather runs inside Quench's tiled gate and up projections. Both projections round to BF16, the activated gate rounds to BF16, then the product rounds again. This keeps the old GeGLU arithmetic and removes the packed input and separate up buffer. The down projection reads the result in expert order. The helper in [expert_runs.h](../src/expert_runs.h) is shared with the existing Qwen4 kernels.

If `S` is the slot count, `A = min(S, E)` is the maximum number of active experts. At most `A + floor((S - A) / T)` tiles of height `T` are needed. Each active expert consumes one slot to start a tile and another `T` slots for each additional tile. The bound increases with the active count. The scratch planner uses `T = 16` for rows and `T = 64` for run metadata. `StageTest.test_gemma_expert_plan_full_bank` reaches both bounds with 256 active experts. `test_gemma_expert_gather_matches_separate_geglu` compares every BF16 output with the separate projections and activation.

#### Gemma 4 26B-A4B results

[Fresh-process trials](../benchmarks/gemma-experts-2026-12-18.csv) used the 26B checkpoint above on the 48 GiB M5 Max, macOS 27.2.1 (26B131), AC power. The control was `25fcaf1`, the candidate that revision plus the expert changes. Both ran `quench-generate` with `--ids-stdin --tokens 32 --chunk 2048 --kv-cache bf16 --no-autotune`. Each row shows medians, with the control first. Time to first ID includes prompt processing and excludes process startup, binding and tokenization.

| Input IDs | Kept pairs | First ID (ms) | Decode (IDs/s) | Scratch (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 4 | 42.14 → 37.48 | 95.81 → 96.79 | 33.18 → 9.98 |
| 65 | 4 | 52.13 → 44.02 | 86.66 → 85.87 | 69.43 → 25.18 |
| 2,048 | 4 | 389.12 → 313.03 | 92.86 → 92.52 | 493.11 → 342.79 |
| 2,500 | 4 | 498.90 → 401.45 | 91.77 → 92.81 | 493.11 → 342.79 |
| 8,192 | 3 | 1,673.33 → 1,408.18 | 88.53 → 88.28 | 493.11 → 342.79 |

All 50 runs matched the full 32-ID continuation for their prompt. Each length used one warmup pair (pair 0), then four pairs alternating order with one second between runs. Retain only pairs with matching, stable thermal readings of 0 or 1, normal pressure, zero swap-outs and peak process footprint below 28 GiB. One 8,192-ID pair changed thermal state. All 19 retained pairs improved first-ID time. Maximum process footprint was 13.56 GiB before and 13.41 GiB after. The CSV hashes little-endian 32-bit IDs.

To reconstruct the prompts, render this one user message with `build/chat_cli MODEL` and `enable_thinking` false. Take the first indicated number of IDs. The three pinned weight shard SHA-256 prefixes in file order were `683f420ee095`, `feab2873c297`, `bc607486deb1` and the tokenizer was `cc8d3a0ce364`.

```python
text = "Find the matching record.\n"
text += "".join(f"record {i:06d} value {i*73:06d}\n" for i in range(9000))
text += "Give the value of record 000113."
```

### Fused dense prefill

Every step of 16 or more rows runs the dense FFN's gate and up projections and GeGLU in one dispatch, `affine_staged_q4_glu_dual32_geglu` for 4-bit weights and `affine_staged_q{gate}_q{up}_glu_dual32_geglu` for the other widths. This is the expert kernel above in non-grouped mode (`p[4] = 0`), tiled 64 rows by 32 channels. It reads activation rows through an identity row map. The fused steps leave the `up` buffer unused, so the map lives there and scratch does not change. Steps under 16 rows keep the two projections and the separate `gemma_geglu`. Each projection adds its 16-input slices in the same order as the staged kernels and rounds to BF16 before `gemma_geglu_value`. `StageTest.test_gemma_dense_fused_geglu_matches_separate_geglu` checks that every BF16 output matches the three-step path, with tails at 16, 37, 80 and 257 rows. All layers take the fused path or none do, because the unfused path writes the buffer that holds the map.

On December 20, 2026 the change was checked against `68cb945` in one exclusive window on the 48 GiB M5 Max, thermal state 1, with zero swap-outs. 12B and 26B-A4B matched complete output IDs in all 12 greedy cases. The cases used the 86-ID and 3,000-ID fixtures, chunks of 2,048, 1,024 and 997, and copied drafts (`--copy-drafts 8 --copy-limit 7`). Seeded sampling matched all 16 64-ID runs. In `stream_cli`, a 2,000-ID prompt matched the baseline's last-row logits bit for bit, whole and in four split layouts, one with a 9-row step. Its 128 generated IDs matched too. Splits at 700/709/1,400 and 333/1,000/1,500/1,990 change the logits and later IDs against the whole prompt on both builds. That is existing behaviour.

The timings used fresh `quench-generate --ids-stdin --tokens 128 --no-autotune` processes at the default 2,048-row chunk. Each arm had one warm-up run, then the arms ran three pairs in A,B,B,A,A,B order. Medians, baseline first:

| Model | Prompt IDs | First ID (s) | Decode (IDs/s) |
| --- | ---: | ---: | ---: |
| 12B | 3,000 | 1.935 → 1.856 | 39.11 → 39.14 |
| 12B | 86 | 0.0688 → 0.0646 | 37.30 → 37.18 |
| 26B-A4B | 3,000 | 0.4917 → 0.4867 | 108.39 → 108.49 |
| 26B-A4B | 86 | 0.0444 → 0.0443 | 100.53 → 100.58 |

On the 3,000-ID prompt every candidate first-ID time beat every baseline one, by 4.1% on 12B and 1.0% on 26B-A4B. Decode runs the same graph on both builds, and its ranges overlap. 31B Dense takes the same path but was not measured.

### Gemma 4 26B-A4B MoE verification (December 15, 2026)

On the 48 GiB M5 Max (thermal warnings none, swap steady at 5,094 MiB used / 6,144 MiB total), `mlx-community/gemma-4-26b-a4b-it-4bit` (`0d77464eeb233a2da68ebf9d7dc4edaac7db956d`, 3 shards totaling 15,341,205,776 bytes: 1,339 backbone tensors / 14.20 GB + 358 vision tensors / 1.14 GB) passed all CPU and GPU checks while 12B Unified retained all 13/13 MLX-LM greedy IDs (`cosine >= 0.99970`).

| Prompt (26B-A4B MoE) | Input IDs | Reply | Cosine vs MLX-LM `0.32.3.dev8` | Max abs diff |
| --- | ---: | --- | ---: | ---: |
| Arithmetic | 26 | 4 | 0.999744 | 1.4375 |
| Capital of France | 25 | Paris | 0.999993 | 0.625 |
| Copy six words | 24 | red green blue orange pink yellow | 0.999990 | 0.500 |
| Arithmetic after repeated filler (ring wrap) | 1,187 | 4 | 0.999106 | 3.004 |

All 13/13 greedy IDs matched MLX-LM (`mlx 0.32.5`) across all four prompts, including 1,187-token sliding ring wrap, extra split boundaries (`1023, 1025, 1129`), seeded sampling, cancellation, tool calls (`get_weather({"city":"Paris"})`, regular and streamed, `69/104` reused on tool result), thinking (`reasoning_content`), and copy-draft speculation (4/7 accepted in stream, 3/3 in CLI, identical IDs to plain decode).

- **Attention kernel unit tests:** Passed all seven layouts covering 12B (`16/8`, `16/1`), 26B-A4B (`16/2` global), and 31B (`32/16` local, `32/4` global), including `gemma_global_parts`, `gemma_global_gqa_parts`, and `gemma_local_gqa_parts` / `gemma_local_merge`.
- **Long-context parity, conversation parking & 32K decode optimization (December 15, 2026; thermal warnings none, swap 6,104 MiB used / 7,168 MiB total):**
  - **4,454-token MLX-LM parity (`chunk = 2048`):** Matched all 12/12 greedy output IDs bit-for-bit against MLX-LM `0.32.3.dev8` while exercising `gemma_global_gqa_parts` and `gemma_local_gqa_parts`.
  - **Real `dog.jpg` feature suite (`26B-A4B --features`):** Passed end-to-end (`image_url 278 dog`, `80 ms` first token), tools, reuse, copy-drafts, and `parking` capability advertisement.
  - **GPU alternating-conversation parking (`stream_cli`, `capacity = 8192`, `chunk = 1024`, `park = 4`):** Both 626-token and 3,932-token ring-wrapped conversations (sharing a 1,500-token system prompt) restored bit-exact greedy replies (`MANGO`, `CEDAR`, `QUARTZ`, `TOPAZ`) from host RAM (`source = 4`). On the 3,932-token pair, parked switches reached first token in **86.8–94.1 ms** (including 49.7–54.7 ms swap) versus **941.6–968.0 ms** cold (~10–11× faster).
  - **Isolated `quench-generate` 32K & short decode measurements (26B-A4B, fresh processes):**
    - 32,726-token prompt (`chunk = 2048`, 64 output tokens, `scratch = 517.1 MB`, 2 fresh runs): `first_id = 9.91–10.10 s` (**3,241–3,303 tok/s**), **73.70–74.79 tok/s wall** (**90.60–91.38 tok/s GPU**, **`10.94–11.04 ms/tok`**) — compared with 27–33 tok/s (`31–33 ms/tok`) observed in live 36K–43K sessions prior to `gemma_global_gqa_parts` and `gemma_local_gqa_parts`.
    - Short prompt (`prompt = 26`, 128 output tokens): `first_id = 46.2 ms`, **86.10 tok/s wall** (**104.14 tok/s GPU**, **`9.60 ms/tok`**).
    - 2,047-token single-chunk prefill (`chunk = 2047`, `scratch = 493.1 MiB`): `first_id = 0.397 s` (**5,158.6 tok/s**).
- **Modular 27-layer `gemma4_vit` image connector:**
  - CPU embedding parity on a 768 × 768 PNG (`16 × 16 = 256` soft tokens × 2,816 dims): `0.9999988` overall cosine similarity (`0.9999975` worst single token, `max_err = 0.0627`) against FP32 `mlx_vlm` (`0.998146` vs BF16 `mlx_vlm`), completing in 2.05 s on CPU vs 22.21 s for CPU MLX.
  - End-to-end `quench-server` (MPS ViT + Metal 4 MoE, capabilities `chat, copies, image_input, parking, prefix_reuse, sampling, tools`, audio cleanly rejected with HTTP 400): correctly identified `"The image features a blue square inside a red circle."` (284 prompt tokens, 1.86 s end-to-end), read `"QUENCH 42"` verbatim (281 prompt tokens, 1.52 s end-to-end), and returned `"dog"` on the pinned `dog.jpg` fixture (278 prompt tokens).

## Live service check

These observations apply to the original text deployment. See [feature checks](#feature-checks) for the subsequent media, tools and copy build.

On December 14 the [first Gemma 4 build](https://github.com/DeeStiz/quench/commit/74360b3f0115e6efa394edea158c9d52e41ce55e) added `gemma-4-12B-it-4bit` as the fifth entry on port 8090. Explicit loading selected Gemma at 65,536 positions with BF16 KV and no drafter in that first build. The greedy capital-of-France request returned `Paris` and stopped after two generated IDs. Explicit loading then switched back to the original Qwen4.

The new shader library changed the [tuning cache key](tuning.md#how-choices-are-made). The original Qwen4 initially reported the fallback cap of eight DFlash2 rows. A fresh deep BF16 calibration with the installed DFlash2 drafter reproduced the reference IDs at four, six and eight rows. The trials took 1.0274, 0.9505 and 0.9452 seconds respectively. Eight missed the required 3% gain over six. After restart, health returned OK and the active Qwen4 catalog entry reported 131,072 positions, BF16 KV and a six-row cap. This was a configuration and switching check. The 65,536-ID Qwen4 tool benchmark was not repeated.
