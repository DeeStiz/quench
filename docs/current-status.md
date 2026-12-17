# Current implementation and performance

December 17, 2026 · [Gemma 4](google-models.md) · [Multi-lane server](server.md#local-service) · Qwen4 performance baseline [#179](engine-audit.md#launchagent-verification) · 48 GiB M5 Max

**The loaded Qwen4 service met the 12 s cold tool target.** The [matched test](#current-performance) took 11.457 s at the median. The [strict task score](engine-audit.md#task-results) was unchanged overall. BF16 KV costs more memory and passed a long-input accuracy check that NVFP4 missed.

[Run a model](runtime.md#running-a-model) · [Live configuration](server.md#local-service) · [Experiment decisions](experiments.md) · [Gemma 4 Unified](google-models.md) · [Reproduce results](benchmarks.md)

## What runs

| Path | Implementation and evidence |
| --- | --- |
| Qwen4 oQ4 | Fixed-token generation and chat with [inline image support](server.md#image-input) on the 48 GiB M5 Max. The original and [Swift](swift-qwen4.md) use the same adapter. [Greedy verification](qwen4-verification.md) matched the corresponding plain runs through 256 IDs at DFlash2 ceilings of four, six and eight on the tested fixtures. |
| [Qwen4 oQh v2](trellis.md) | Native packed trellis inference on the Jundot 35B-A3B oQ3h and oQ4h exports. [Tiled prefill](trellis.md#matched-first-id-results) cut median first-ID time from 11.53 to 7.93 s on oQ3h and 17.63 to 8.21 s on oQ4h at 6,184 input IDs. The primary remains abliterated oQ4. |
| Inkling-2-Loop | Fixed IDs and chat, copy-only or DSpark drafting, prefix reuse and parking. [CPU tests](../tests/inkling2_cpu_test.py) cover detection, tokenizer, chat and response parsing. |
| [Nemotron Decision](decision.md) | Metal or CPU choice, Boolean and ordered scoring from the 8B NVFP4 export through the CLI and System One API. Up to 4,096 tokens per read. |
| Nemotron-H | Greedy generation, seeded chat sampling, prompt snapshots and bounded conversation parking. On Lightning 30B-A3B 4-bit (`55ac8c8`), grouping experts above eight rows cut 4,096-ID prefill from 8.2 to 1.4 s and 16,384-ID prefill from 33–35 to 5.9–6.2 s. Scratch at 2,048 rows rose from 0.30 to 0.78 GiB. Comparisons with mlx-lm matched or differed at near-ties also seen before grouping ([measurements](https://github.com/DeeStiz/quench/commit/ba27d3396e2bd815bed67a09305adf92b829b132)). |
| Qwen3.5 | [Chat](server.md#qwen35-text-chat) accepts plain checkpoints, including [image input](server.md#image-input) on compatible 0.8B and 4B exports and [Sandflow Dust 9B](server.md#sandflow-dust-9b). The 0.8B and 4B packed Q4 models each matched the BF16 control on 32 IDs and all logits. On a 28-ID coding prompt, [median decode rates](adapter-qualification.md#qwen35-packed-decode) rose from 78 to 414 IDs/s for 0.8B and 12 to 123 IDs/s for 4B. |
| [Gemma 4](google-models.md) | Modular adapter (`gemma4_config`, `gemma4_moe`, `gemma4_park`, `gemma4`, `gemma4_vit`) for MLX affine Q4 group 64. **12B Unified**: greedy IDs, streaming chat, thinking, tools, inline JPEG/PNG/WAV/MP4, BF16 KV, live reuse, host-RAM parking, copy drafts and 38,430-token lookup; all 13/13 MLX-LM IDs matched (`cos >= 0.99970`). **26B-A4B MoE** (`0d77464`): all 13/13 MLX-LM short IDs (`cos 0.99911–0.99999`) plus 12/12 4,454-token MLX-LM IDs matched, tools, thinking, reuse, host-RAM conversation parking (87–94 ms vs 942–968 ms cold on 4K alternating prompts), repetition-loop guard, copy drafts (`copy_gram = 8`), and 27-layer `gemma4_vit` inline images (`cos 0.9999988` vs FP32 `mlx_vlm`); fresh `quench-generate` reached **86.10 tok/s wall** (`104.14 tok/s` GPU, `9.60 ms/tok`) at 26 tokens and **73.7–74.8 tok/s wall** (`90.6–91.4 tok/s` GPU, `10.9–11.0 ms/tok`) at 32,726 tokens (`5,158.6 tok/s` 2K prefill). **31B Dense**: config/role parser and `32/16` + `32/4` attention kernels unit-tested (full checkpoint unmeasured). |
| [Qwen3-TTS](qwen3-tts.md) | In progress (stage c of four): config, tensor layout and loader for the 12 Hz 0.6B/1.7B Base and CustomVoice family, a `quench check` row, an independent PyTorch reference, and the talker and code predictor on Metal (one command buffer per 80 ms frame). Teacher-forced against the reference, 1.7B-Base logits agree to a relative L2 of 4e-6 with every argmax equal; greedy codes match for all 40 frames checked; 13.0 ms a frame (real-time factor 0.16) on the M5 Max. The speaker encoder and the streaming codec decoder run on the CPU, matching the reference at over 100 dB. `build/quench-tts` clones a voice from a clip. On six test runs (three sentences, two seeds) the real-time factor was 0.18–0.21 and the first audio arrived after 0.20–0.24 s, both warm. Every output stopped by itself, and Qwen3-ASR transcribed three of the six exactly. Not in the server yet. |
| [Image generation](image.md) | FLUX.2 Klein 4B in native MLX C (`quench-image` CLI and resident/staged `quench_image_lane.dylib` server lane: `POST /v1/images/generations` and `POST /v1/images/edits`, `256`–`2048` multiples of 16). Above `1024×1024`, a `2×2` overlapping tiled VAE decoder (`144×144` latent tiles, 256 px feather) cuts `2048×2048` peak MLX memory from `67.71 GiB` to **`31.67 GiB`** (`46.0 s` total / `13.95 s` decode). Verified simultaneous execution with `Qwen3.5-4B` in `3.26 s` vs `4.44 s` sequential with bit-exact greedy text and PNG parity. |
| [FLUX.3 and LTX-2.5](media.md) | `quench-media` CLI and `quench-server` `QL_LANE_VIDEO` (`POST /v1/videos/generations`). Verified FLUX.3 generation/editing at `512×512` and LTX-2.5 audio-video with a [native MLX C backend](media.md#native-mlx-ltx-25-backend) (`mlx-q6`/`mlx-q4` 22B DiT, 1-frame video VAE encoder, FP32 Audio VAE/Vocoder/BWE, optional `--two-stage` 2× latent upscaler). At `512×512` 4 s cached teapot I2V, CLI wall time dropped from `66.04 s` (`16.51 s/s`) to **`35.25 s` (`8.81 s/s`)** single-stage Q4, **`32.88 s` (`8.22 s/s`)** two-stage Q4 and **`34.56 s` (`8.64 s/s`)** two-stage Q6 (exact `--sampler sd` / `--reference-decoder` preserved). The server defaults to `768×512` and `mlx-q6`, adds `"quality": "fast"|"balanced"|"high"` presets, `"image_b64"` CoreGraphics EXIF/aspect-crop I2V, and one-shot `"init_image": "flux2-klein"` → LTX-2.5 chaining (verified `768×512` 2 s `high`/`mlx-q6`: `5.77 s` first frame + `41.03 s` video; explicit `512×512`→`768×512` `balanced` I2V: `40.21 s`). |
| [Spoken replies](speech.md) | `quench-speech` CLI and CPU/ONNX `quench_voice_lane.dylib` server lanes (`POST /v1/audio/speech` for Supertonic 2 TTS and `POST /v1/audio/transcriptions` for Qwen3-ASR 0.6B). Zero GPU contention: verified 3-way simultaneous chat (Metal 4) + image (MLX C) + TTS→ASR round-trip (CPU ONNX). Standalone `quench-speech --listen` retains 12-turn English voice chat, direct Gemma 4 audio, and Fish Speech S2 Pro / macOS voices. |
| ACE-Music | On a 12-second piano prompt, [median generation](adapter-qualification.md#full-music-pipeline) took 15.19 s with `--fast-decoder` and 10.37 s with `--fast-dit` added. Both options change samples and remain off by default. See [integrated validation](ace-music.md#validation-levels). |

[Explicit model selection](server.md#selecting-a-model) lets a client load a chat model before sending a request. Across three [measured switches](adapter-qualification.md#explicit-model-selection), loading took 4.65–5.47 s and the following chat took 58–99 ms to the first text delta. The [server](server.md) keeps one active LLM engine at a time while [`src/server_lanes.c`](../src/server_lanes.c) coordinates shared GPU headroom (`--gpu-budget-gib`) across the LLM, image (`QL_LANE_IMAGE`) and video (`QL_LANE_VIDEO`) lanes—overlapping lanes that fit and auto-evicting idle conflicting lanes otherwise.

The [local service](server.md#local-service) registers 13 models across five lanes with nine LLMs (original Qwen4 active at startup, plus [oQ3h and oQ4h](trellis.md), Swift Qwen4, Inkling, Nemotron-H, Dust 9B, Gemma 4 12B Unified and Gemma 4 26B-A4B MoE) and four media models (`flux2-klein`, `supertonic`, `qwen3-asr` and `ltx-2.5`). The [live Gemma check](google-models.md#live-service-check) exercised chat and switching, while [`tests/multimodal_server_test.py`](../tests/multimodal_server_test.py) and [`tests/video_i2v_test.py`](../tests/video_i2v_test.py) verify the multimodal image, voice and video endpoints. ACE has no server endpoint.

## Qwen4 on the M5 Max

These details apply to `TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp`. For other models see the [adapter matrix](runtime.md#running-a-model).

[Swift Qwen4 comparison](swift-qwen4.md) covers alternate model selection, reasoning tokens, full-task timing and greedy output differences across verification widths.

### Shared engine

- **Loading.** C parses the checkpoint index and shard headers, maps the weights, binds them to the graphs, prewarms the graphs and makes the weights resident. The same parser serves the `build/quench` inspector.
- **Prefill.** Chunks of up to 2,048 rows. File-backed PLE rows are read concurrently. Graph scratch sizes are rounded to powers of two so graphs share buffers, and a 6 GiB cap stops a graph before submission.
- **Decode.** A C loop replays saved graphs, with optional MTP drafting at depths 1–3. The target verifier always uses the full vocabulary.
- **Context.** The server defaults to [131,072 for eligible Qwen4 NVFP4 models](tuning.md#context-capacity) and 65,536 otherwise. The [local service](server.md#local-service) explicitly reserves 131,072 positions for the BF16 primary, including the generated reply. The native limit is 131,200. [Qwen4 replay](adapter-qualification.md#qwen4-context-and-prefill) matched all 129 outputs on a duplicated 131,072-ID prompt. From 2,052 keys, attention is sparse over selected index blocks.

### `build/quench-generate` ([commands](fixed-token-generation.md), [engine](native-engine.md))

Token IDs in, token IDs out, one greedy request at a time. The built-in preset at 32 or more requested output IDs uses depth-2 MTP, batched verification, the 32,768-ID draft vocabulary and copied drafts. Shorter requests decode plainly. [Tuning](tuning.md) can change the MTP depth. `--mtp 0` decodes plainly, and `--mtp N` makes the other options opt-in. `--dflash DIR` selects an external drafter. Both entry points default to BF16 KV and accept `--kv-cache nvfp4`.

### `build/quench-server` ([chat server](server.md))

- OpenAI-compatible chat completions with streamed reasoning and text and Qwen4 tool calls.
- Sampling (temperature, top-p/top-k, min-p, presence penalty, seed). The batched GPU top-k path verifies MTP and DFlash2 proposals with rejection sampling and draws copied and bonus rows directly from the target.
- A guard that closes reasoning stuck restating itself.
- A C tokenizer and chat renderer that match the checkpoint's own.
- Prefix reuse across turns.
- [Qwen4 parking](native-engine.md#parked-qwen4-pages) shares verified 2,048-position host pages. Device generation remains serialized. The other adapters retain their own cache policies.
- Save points every 8,192 positions, plus one where a prompt leaves a held conversation, so a rewritten or forked history restarts partway through.
- Modular multi-lane media serving ([`src/server_lanes.c`](../src/server_lanes.c), [`src/server_media.c`](../src/server_media.c)): dynamically loads `quench_image_lane.dylib` (FLUX.2 Klein 4B up to 2K + image edits) and `quench_voice_lane.dylib` (Supertonic 2 TTS + Qwen3-ASR 0.6B on CPU/ONNX), runs LTX-2.5 via `quench-media` subprocess (including `image_b64` and one-shot `init_image: "flux2-klein"`), and tracks long-running media steps via `GET /v1/quench/progress/:id` (`X-Request-ID`), keeping `libmlxc`, `libonnxruntime` and `libstable-diffusion` out of `quench-server`'s link dependencies.
- Runs as the LaunchAgent `<label>` and serves the user's coding tools.

The Qwen4 server defaults to MTP. The [local service configuration](server.md#local-service) selects DFlash2 with BF16 KV for the primary, and NVFP4 KV for Swift. DFlash2 and Inkling DSpark adapt verification width. See [verification changes and test scope](dflash-performance.md#checks-and-experiments).

Quench uses the GPU for inference. Earlier Neural Engine exploration found no advantage.

## How correctness is checked

Use [integrated verification](engine-audit.md#integrated-verification) to identify the build for each check. On #179 the HTTP matrix covered 150 boundary requests, four queued comparisons and 60 seeded cases. The [Inkling stale-branch](engine-audit.md#inkling-branches) and [Qwen4 missing-score](engine-audit.md#qwen4-sampled-retries) regressions each have their own reproducer.

For Qwen4, keep three comparisons separate.

- **Python reference, bit for bit.** `tests/reference/` holds the runner the engine was ported from, as a test oracle. It takes MLX's masked attention plan, which the engine now replaces past 2,051 keys (`--masked-attention` restores it), so parity holds with that plan. Parity tests compare each C graph with it op for op, then compare output tokens and every state buffer. This covers decode, MTP with both verifiers, and prefill chunks of 1–2,048 rows, dense and sparse, verified to 32,771 keys.
- **Pinned oMLX (`9f86abb`), for accuracy.** `tools/check_accuracy.py` judges logits and per-layer error against oMLX's own differences across chunk sizes. In the [precision sweep](engine-audit.md#precision-choice) both KV formats passed at 2,052 and 4,100 IDs. At 12,000 with 2,048-row chunks, BF16 passed and NVFP4 exceeded the KL limit (8.515 against 6.362). Passing allows some disagreement on greedy IDs.
- **Server state, exactly.** Reused, parked and save-point state must give the same output IDs as a fresh engine with the same chunk boundaries. Three continuation checks matched 24/24 IDs each with identical one-row steps. Changing to batched replay matched only 4, 23 and 20 of 24. The draft statistics must match too, except after prefix reuse, which is checked within 0.15 of fresh acceptance. Tokenizer and chat rendering are checked against the checkpoint's Python. [Server tests](server.md#tests)

## Current performance

**December 14, Qwen4.** Across four alternating pairs, median time to the first correct tool fragment on 65,536 IDs was 11.457 s on the [final build](engine-audit.md#final-build) and 12.759 s on oMLX 0.8.6rc2. The [local service](engine-audit.md#service-workload) omitted an empty tool parameter description and rendered 65,532 IDs. The cold median fell from 12.466 to 11.461 s against the pre-audit setup. Exact retries took 123 ms. The [earlier service test](engine-audit.md#service-workload) also retrieved the expected words at 114,688 and 130,944 IDs. See the [precision checks](engine-audit.md#precision-choice) before changing KV or prefill settings.

Quench met the 12 s target in **four of four** matched cold pairs. From *process launch* to the first local tool fragment the median was 12.139 s. The [live Qwen4 tool check](engine-audit.md#launchagent-verification) on #179 took 11.686 s cold, 124 ms on exact retry and 127 ms after another conversation. Those three observations came from one service check.

- [Short and extended requests](engine-audit.md#short-and-extended-workloads) took different paths. The median combined time for three short tasks was 1.964 s on Quench and 2.715 s on oMLX. Some replies differed. oMLX finished the shorter review note sooner. Both servers queued a second client behind the guide.
- [Strict task scoring](engine-audit.md#task-results) stayed at 22/30 across three effort settings. The deployed setup scored 7/10 low, 7/10 high and 8/10 extra high. The extra-high run took 42.14 s against the prior 21.44 s. Ten tasks at three settings give limited evidence for model quality.
- [Memory pressure](engine-audit.md#memory-pressure) excluded whole pairs even with correct answers. The local long-request peak process footprint grew from 3.40 to 5.12 GiB. The matched diagnostic recorded 22.92 GiB of Metal allocations on Quench. These counters overlap and neither measures per-process wired GPU memory.

## December 17 changes

Measured on the 48 GiB M5 Max. Every change below that touches inference was checked against the build before it: greedy output IDs, prompt IDs, prefill chunks and scratch bytes were identical for Qwen4 oQ4 (default MTP, DFlash2 at 8 and 2,500 prompt IDs, `--mtp 0`), oQ3h, oQ4h, Swift oQ4e, Nemotron Lightning, Inkling-2 (with and without drafts), Qwen3.5 4B, Dust 9B, Sabi and Gemma 4 12B and 26B. The deployed build (`01e8258`) gave byte-identical replies to the earlier one on all 71 tasks of the [task suite](evaluation.md) at low, high and extra-high effort (61, 64 and 63 of 71).

- **Hardware ([#222](hardware.md)).** One capability verdict drives `stage_open` and `quench check`. Family 10 (M5) is supported; families 7–9 (M1–M4) and 11+ are accepted as "expected to work, unverified", because Apple documents everything the engine uses from family 7 and nothing has run off the M5. Below family 7, or without Metal 4, unified memory or 1,024-thread groups, the engine refuses with the reason (one line since [#228](hardware.md)). Simulated family 9 and 7 runs accepted every pipeline with the same IDs. The M5 shader library and tuning profile are unchanged.
- **Gemma memory ([#220](memory-planning.md)).** Copied tensors are no longer also covered by a mapped span. Metal's allocation fell by 3,196 MiB on Gemma 12B and 1,782 MiB on 26B (40.5 MiB on live Qwen4, 159 MiB oQ3h, 136 MiB oQ4h, 68 MiB Inkling-2, 16 MiB Nemotron). Process footprint did not move, so the duplicate pages were never resident twice: the gain is working-set headroom.
- **Planner in the server ([#219](server.md#memory-planning)).** Startup logs one plan line; `/v1/models` reports `quench.memory`; a switch that cannot fit beside resident lanes returns 503 `insufficient_memory` and the active model keeps serving (run live with the image lane resident: "needs 25.06 GiB … 3.98 GiB more than the 21.07 GiB free"). Capacities are unchanged.
- **Engine-reported scratch ([#224](memory-planning.md)).** Nemotron-H, Qwen3.5 and Inkling-2 plan scratch by running their own graph builders on a counting pool ([#218](memory-planning.md) shared that pool); Gemma shares its buffer list. Planned scratch equals the engine's `scratch_bytes` for Nemotron (666,924,224 at 2,500 IDs), Qwen3.5 4B (374,229,632), Dust (466,426,496), Inkling-2 `--mtp 0` (709,890,048) and Sabi (4,228,032 / 1,174,879,936). Inkling-2 with drafts plans 727,840,768 against 723,647,488 measured, an upper bound from verify widths a run may not take. Qwen4 keeps its fit (no clean seam in `decode_build.c`; see memory-planning).
- **Fair request queue ([#227](server.md)).** Chat and model loads queue first-come within a client and take turns across clients; health and catalog answer during generation; 64 may wait, then 429. Live on the primary: a short request sent 1.3 s into another client's six 512-token requests finished in 2.2–2.8 s instead of 19.4–24.5 s, `/health` stayed under 1 ms (up to 10 s before), and six greedy replies were identical. Total time for the long requests was within run-to-run drift (21.4 vs 20.7 s and 24.4 vs 25.8 s, alternating builds).
- **Scratch pool bounded ([#230](memory-planning.md)).** The shared pool kept one buffer list per exact size, so each distinct prefill length added buffers (a CPU replay of 50 random prompts took Nemotron Lightning to 14.0 GB, past the 6 GiB limit). A request now takes the smallest larger free buffer an earlier graph created, and each engine builds its chunk graph at open. On the GPU, 34-request sessions on Nemotron, Qwen3.5, Dust, Sabi and Inkling-2 held scratch exactly at the plan (Nemotron 495,117,056 B), output IDs matched, Metal allocation fell 65–203 MiB at a 2,500-ID prompt, and alternating runs showed no prefill or decode slowdown.
- **Qwen4 dimensions ([#226](qwen4-dimensions.md)).** Only the layer count (2–48) and layer-kind order are free; every other size is written into the kernels and is refused by field, value and reason.
- **Task suite ([#221](evaluation.md)).** 71 deterministic tasks with `tools/reasoning_compare.py` (exact McNemar; six one-way flips are needed for p < 0.05).
- **Also:** Apache-2.0 `LICENSE` (#215). The project does not use GitHub Actions: Codex reviews each pull request, `make portable-test` runs on Linux and GPU checks run on this Mac. The proposed workflow (#217) was closed.

## Experiments and findings

See [what worked, what failed and what remains open](experiments.md) for the decisions by subsystem, including the [original stage gates](experiments.md#early-stage-gates). The [earlier measurements](qwen4-history.md) preserve the December 9–11 baselines, timing conditions and rejected variants.

## Next

1. Extend the [Gemma 4 checks](google-models.md) to longer tool conversations, more media and matched copy-on/off timings. Compare sustained generation and time to the first tool call on long prompts.
2. For Qwen4, use the [per-dispatch trace](engine-audit.md#prefill-profile) to test the 128 × 64 projection and Q4 expert products. Retest full output IDs, attention boundaries, tool latency and copy throughput.
3. Compare longer real-weight ACE tracks with upstream and listen for changes from each optional precision mode.
4. Keep FP8 indexing, SSD spill and [oQ6 sizing](qwen4.md#what-oq6-could-fit-on-48-gib) separate from qualified configurations.
5. Measure Qwen4 scratch from its own graph builder as the other adapters now do; `src/decode_build.c` needs injectable `stage_*` calls, a headers-only weight binding and a shared step schedule first ([memory planning](memory-planning.md)).
8. Run on M1–M4 and M6 hardware, then decide on calibration and a fallback from measured speed ([hardware](hardware.md)).
6. Measure Qwen4 scratch with a prompt that fills 64K and 128K contexts. The planner adds the code's bound of up to 496 MiB for long-context prefill pools, which no run has reached ([calibration](memory-planning.md#calibration-m5-max-48-gib-december-16-2026)).

7. Dropped from the planner (December 16, 2026): a "tight" verdict whenever less than a quarter of memory (at most 8 GiB) stayed free. Metal's working set already leaves 22–33% of memory to macOS, so that rule never bound below the working set on any simulated Mac and only demoted 4 GiB Macs. "Tight" now means the last eighth of the working set.

Model files and bulk traces are not committed.
