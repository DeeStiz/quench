# Quench

Quench runs local models on Apple Silicon. C handles inference and serving, Objective-C bridges Apple frameworks, and Metal runs the GPU kernels. Python is used for tests and tooling.

[Current status](docs/current-status.md) · [Docs index](docs/README.md) · [Experiment decisions](docs/experiments.md) · [Modular layout](docs/runtime.md#modular-architecture) · [Supported models](docs/runtime.md#running-a-model) · [Gemma 4](docs/google-models.md) · [Mistral 5 NemoChonk](docs/nemochonk.md) · [Muse Glimmer 1.5](docs/muse-glimmer.md) · [Qwen4 oQ3h and oQ4h](docs/trellis.md)

| Task | Entry point | Scope |
| --- | --- | --- |
| Stream chat, reasoning, tools, images, voice and video | [`build/quench-server`](docs/server.md) | Unified multi-lane OpenAI-compatible server across seven LLM adapters (Qwen4, Inkling-2-Loop, Nemotron-H, Qwen3.5, [Gemma 4 12B Unified & 26B-A4B MoE](docs/google-models.md), [Mistral 5 NemoChonk](docs/nemochonk.md), [Muse Glimmer 1.5](docs/muse-glimmer.md)) plus optional image (`flux2-klein` up to 2K + edits via `quench_image_lane.dylib`), voice (`supertonic` TTS and `qwen3-asr` ASR on CPU/ONNX, [`qwen3-tts`](docs/qwen3-tts.md) voice-cloning TTS on Metal, via `quench_voice_lane.dylib`), video (`ltx-2.5` with quality presets, `image_b64` I2V and one-shot `init_image` via `quench-media`), Decision (`/v1/systemone`) and embeddings (`/v1/embeddings`). Coordinates GPU lanes under `--gpu-budget-gib` and exposes `GET /v1/quench/progress/:id`. |
| [Embed text for local search](docs/server.md#local-text-embeddings) | `POST /v1/embeddings` | Optional EmbeddingGemma 2 through LiteRT-LM and Apple Core AI |
| [Classify evidence and score options](docs/decision.md) | `build/quench-decision` or `POST /v1/systemone` | Nemotron 3.5 Decision 8B NVFP4 on Metal or CPU |
| Generate greedy token IDs | [`build/quench-generate`](docs/fixed-token-generation.md) | All seven chat adapters. Drafting and cache options depend on the adapter. |
| Inspect hardware and tune Qwen4 | [`build/quench hardware` and `build/quench tune`](docs/tuning.md) | Local GPU measurements, cached model profiles and manual overrides. |
| Inspect local shards | `build/quench inspect CHECKPOINT` | Check the index, headers and byte ranges without running inference. |
| Check whether a model runs here | [`build/quench check MODEL`](docs/memory-planning.md) | Family, capabilities, planned GPU memory and the longest context that fits, from headers only. |
| [Generate or edit an image](docs/image.md) | `build/quench-image`, `build/quench_image_lane.dylib` | FLUX.2 Klein 4B on Apple Silicon with MLX C (`256`–`2048` multiples of 16, tiled VAE decode above `1024`). Runs standalone or as a resident/staged server lane (`/v1/images/generations`, `/v1/images/edits`). |
| [Generate a still or a video with audio](docs/media.md) | `build/quench-media` | FLUX.3 Image Klein and LTX-2.5 distilled with a [native MLX C backend](docs/media.md#native-mlx-ltx-25-backend) (`mlx-q6`/`mlx-q4` DiT, FP32 Audio VAE, optional `--two-stage` 2× upscaler, exact `--sampler sd` / `--reference-decoder` fallback). Runs standalone or via `quench-server --video-model` (`/v1/videos/generations`). |
| [Get a spoken reply](docs/speech.md) | `build/quench-speech`, `build/quench_voice_lane.dylib` | `--listen` uses Qwen3-ASR for English speech and local Qwen4 for answers, with Supertonic, Fish Speech S2 Pro or macOS speech. Supertonic 2 and Qwen3-ASR also serve on CPU/ONNX through `quench-server` (`/v1/audio/speech`, `/v1/audio/transcriptions`) with zero GPU contention, and [Qwen3-TTS](docs/qwen3-tts.md) serves on Metal (`build/quench-tts` from the command line). |
| Work on ACE-Music | [`build/quench-music`](docs/ace-music.md), [`build/quench-dit`](docs/ace-dit.md), [`build/quench-decode`](docs/audio.md) | Experimental CLI. Two independent options change the audio. `--fast-dit` speeds up latent generation and `--fast-decoder` speeds up reconstruction. See [timings and sample differences](docs/adapter-qualification.md#full-music-pipeline). |

See [supported models](docs/runtime.md#running-a-model) for every checkpoint family, modality and lane Quench runs—independent of what happens to be downloaded on any given machine. Run `build/quench check MODEL` to check whether a checkpoint fits in a Mac's memory. [Dust 9B](docs/server.md#sandflow-dust-9b) writes Sand3D Python from a description or up to four images, and [Quench 3D](docs/studio.md) builds it in Blender, previews the mesh on Mac and exports STL, 3MF or GLB. Chat generation stays serialized per active LLM while smaller GPU lanes overlap within `--gpu-budget-gib` and CPU voice runs concurrently.

On the 48 GiB M5 Max the [matched 65,536-ID comparison](docs/engine-audit.md#final-build) took **11.457 s on Quench and 12.759 s on oMLX 0.8.6rc2** at the median from request to first correct tool fragment. Both used a loaded Qwen4 model, a cold prompt cache, BF16 KV and DFlash2. With `--omlx-tool-descriptions` omitted (dropping empty parameter descriptions), the same request rendered 65,532 IDs. [Strict task scores](docs/engine-audit.md#task-results) stayed at 22/30 across the previous and tested Quench configurations.

## Build and run

The Metal engine behind the chat adapters runs on Apple silicon with macOS 26.2 or newer. It has been run and measured on one machine, an M5 Max with 48 GiB:

| Mac | Status | Reason |
| --- | --- | --- |
| M5 | Supported | Verified on an M5 Max. |
| M1, M2, M3, M4 | Expected to work, unverified | Apple documents every Metal feature the engine uses from M1. Never run there; slower by an unmeasured amount. |
| M6 and later | Expected to work, unverified | Accepted on their capabilities. Never run there. |
| Intel | Not supported | No Apple silicon GPU with Metal 4. |

`build/quench check MODEL` gives the verdict for this Mac and says whether the model fits in its memory. [Hardware support](docs/hardware.md) lists each requirement and its source. The MLX and ONNX media lanes have their own requirements.

To build, use Apple Clang with C23, the Metal 4 compiler, Make, pkg-config and Jansson (Homebrew `pkgconf` and `jansson`). From the repository root, build the executables **and** the shader library. The `all` target alone builds the executables including the tuning helper.

```sh
make all build/stages.metallib
MODEL="$HOME/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"
build/quench inspect "$MODEL"
make portable-test
```

The default shader library uses Metal Shading Language 4.0 for macOS 26.2
and newer. With a Metal 4.1 compiler, `make build/metal41/stages.metallib`
builds a separate library for macOS 27 and newer. Pass
`--metallib build/metal41/stages.metallib` to the generator or server to
compare it. Run `make metal41-test` in an exclusive GPU window for the same
kernel checks as `make stage-test`. Both builds use the same math flags.

Use a local checkpoint directory. The server and generator also resolve names in `~/.quench/models` (overridable with `QUENCH_MODELS`).

If the login service is running, check it with `curl -fsS http://127.0.0.1:8090/v1/models`. For standalone use choose **one** command below on a free GPU. On the shared Mac follow the [working guide](AGENTS.md) for approval and isolation first.

```sh
build/quench-server "$MODEL" --port 8090
# Or run a single fixed-token request
build/quench-generate "$MODEL" --ids 279 6511 314 6124 --tokens 6
```

### Incremental builds and test routing

Make shares the engine objects across the server, generator, streaming CLI and
stage library. Clang and Metal record their header dependencies in `build/`.
Use a fresh build directory after changing the SDK or compiler flags.

`make portable-test` runs the C bit operations and loop checks, the graph
scratch pool check, synthetic Qwen4 graphs, inspector tests, timing-client
tests, accuracy tooling tests and the [task suite](docs/evaluation.md)
self-test. It requires Jansson, Python 3.15 and NumPy. `make test` alone
omits the loop and accuracy checks. The optional `chat-test` and
`tokenizer-test` also need tiktoken and the Qwen4 tokenizer files in `MODEL`.

Hosts with `~/.config/build-router/quench` opt into `quench-build`. Other hosts
use local Make rules. When build routing is configured, run Make directly from the project
root. Portable checks run on Linux. Local binaries, shader compilation,
model-dependent checks and GPU work stay on the Mac. Mixed requests run
portable checks first and stop on failure. Remote test artifacts are ephemeral.
Request a binary target explicitly when you need the executable here.
The [module fragments](mk/) add binaries, objects, shaders and test goals.
[`mk/cpu-goals`](mk/cpu-goals) lists additional local CPU checks for the router.
Some need checkpoint headers, tokenizers or an upstream reference checkout.

Compiling a shader does not start an engine. Tests that execute Metal or
launch another engine need an isolated window. See the [working guide](AGENTS.md)
before using `quench-build gpu`, `benchmark` or `restart`. For `stage-test`,
set `PYTHON` to a Python 3.15 environment with MLX and NumPy installed.

## Documents

| Document | Covers |
| --- | --- |
| [Docs index](docs/README.md) | Complete index separating living guides from historical stage gates |
| [Current status](docs/current-status.md) | What runs, how correctness is checked, measured performance, next steps |
| [Supported models and runtime design](docs/runtime.md) | Canonical compatibility matrix, modular architecture, hardware scope, planned features |
| [Adding a model](docs/adding-a-model.md) | Family registry, engine adapter, chat, tokenizer, policy and planner checklist |
| [Engine audit](docs/engine-audit.md) | Matched tool latency, model switching, precision and verifier checks, tested builds |
| [DFlash2 performance](docs/dflash-performance.md) | Draft cache, sampled verification, profiling and the 64K tool test |
| [Chat server](docs/server.md) | Running the multi-lane server, chat/image/voice/video/embedding/decision APIs, GPU budget coordination, request queue, LaunchAgent setup, tests |
| [Fixed-token generation](docs/fixed-token-generation.md) | `quench-generate` commands, options, correctness and accuracy checks |
| [Qwen4 adapter](docs/qwen4.md), [dimensions](docs/qwen4-dimensions.md), [Swift](docs/swift-qwen4.md), [oQ3h/oQ4h trellis](docs/trellis.md), [tuning](docs/tuning.md) | Qwen4 architecture, config limits, alternate checkpoints, packed trellis inference and calibration |
| [Gemma 4](docs/google-models.md) | 12B Unified, 26B-A4B MoE and 31B Dense adapters, ViT/audio/video inputs, parking and integration points |
| [Mistral 5 NemoChonk](docs/nemochonk.md) | Consolidated reader, tekken tokenizer, v15 chat, oracle, requantisation study, converter, engine, sparse attention and server path |
| [Muse Glimmer 1.5](docs/muse-glimmer.md) | Native `fractional_q4` INT4 adapter, `o200k_base` `ignore_merges` tokenizer, ATEM tools, optional [DFlash-2](docs/muse-glimmer.md#native-dflash-2) and parity checks |
| [Glimmer on an OpenCode conversation](docs/muse-glimmer-performance.md) | [What made xhigh faster](docs/muse-glimmer-engines.md), real coding sessions, comparisons with other engines and the INT8 quality check |
| [Speedup candidates](docs/speedup-candidates.md) | Where a speedup could be tested next, with the evidence and the test for each. Estimates, not measurements. |
| [Sabi-Noema 1.5](docs/sabi.md) | Qwen3.5 LoopRes adapter, checkpoint packing and verification |
| [Nemotron Decision](docs/decision.md) | Nemotron 3.5 Decision 8B NVFP4 System One CLI and `/v1/systemone` endpoint |
| [Quench 3D](docs/studio.md) | Native macOS app for Sandflow Dust 9B generation and sandboxed Blender Sand3D builds |
| [Image generation](docs/image.md), [FLUX.3 and LTX-2.5](docs/media.md), [Speech](docs/speech.md), [Qwen3-TTS](docs/qwen3-tts.md) | FLUX.2 Klein 4B (up to 2K tiled VAE + image lane), LTX-2.5 native MLX C audio-video + I2V, Supertonic 2 / Qwen3-ASR / Fish voice lanes, Qwen3-TTS voice cloning on Metal |
| [Task evaluation](docs/evaluation.md), [Benchmarks and acceptance](docs/benchmarks.md) | Deterministic 71-task suite, benchmark protocol, CSV guide and acceptance criteria |
| [Native engine](docs/native-engine.md) | Graph, loops, prefill and their measurements |
| [Baseline against oMLX](docs/baseline.md) | Matched comparisons with oMLX 0.8.6rc1 |
| [ACE-Music](docs/ace-music.md), [flow and timeline](docs/ace-flow.md), [DiT](docs/ace-dit.md), [decoder](docs/audio.md) | Pipeline, stage sessions, synthetic comparisons and real checkpoint validation |
| [Hardware support](docs/hardware.md), [memory planning](docs/memory-planning.md) | Which Macs run the engine and why, the capability checks and their sources, planned memory and context per model |

The [experiment log](docs/experiments.md) links the individual trials and [early stage gates](docs/experiments.md#early-stage-gates) to later decisions. See the [original Qwen4 measurements](docs/qwen4-history.md) for the December 9–11 results, [verification details](docs/qwen4-verification.md) and [sparse trials](docs/qwen4-sparse-trials.md) for Qwen4 follow-ups, and [benchmark data](docs/benchmarks.md#reading-the-trial-data) for the recorded runs.

## Remaining work

- Extend [Gemma 4 validation](docs/google-models.md) to longer tool conversations, more media and matched copy-on/off timings before claiming broad greedy parity or throughput.
- For Qwen4, use the [per-dispatch trace](docs/engine-audit.md#prefill-profile) to test large matrix products and routed experts, measure scratch at full 64K/128K contexts, and wire Qwen4 scratch directly to its graph builder ([memory planning](docs/memory-planning.md)).
- [Mistral 5 NemoChonk](docs/nemochonk.md#next-metal): add a prompt that exercises key selection where sparse and dense attention differ, evaluate matrix-unit GEMM tiles against the [many-row projection kernels](docs/experiments.md#december-19-2026-projections-with-the-row-kernels-bits) on near ties, and add MTP.
- [Qwen3-TTS](docs/qwen3-tts.md) and [speech](docs/speech.md#removing-onnx-runtime): port Qwen3-ASR to Metal, decide whether Qwen3-TTS retires Supertonic, and add Qwen3-TTS 0.6B, CustomVoice, clip-plus-transcript cloning and streaming audio.
- Use the [speedup candidates](docs/speedup-candidates.md) to choose the next comparison. For Glimmer, start with [prompt reuse on long histories](docs/muse-glimmer-engines.md#keeping-long-histories-stable) and the [precision results](docs/muse-glimmer-engines.md#int8-prefill-quality).
- Compare [ACE on real weights](docs/ace-music.md#validation-levels) against an independent upstream run and assess quality across longer songs.
- Wire standalone `src/park_store.c` (used by opt-in Glimmer restart checkpoints) into the six remaining adapter parkers with GPU parity/restart tests, extract `qd_turn_state` for deterministic preemption ([server](docs/server.md#not-yet-interrupting-a-running-generation)), run live GPU checks for `POST /v1/messages` (and rebuild/restart any running server), and refresh the [memory-planning calibration table](docs/memory-planning.md#calibration-m5-max-48-gib-december-16-2026).
- Validate on M1–M4 and M6 hardware ([hardware](docs/hardware.md)), split `docs/nemochonk.md` / `docs/server.md` and add a portable markdown link/anchor check, and explore longer-term [runtime plans](docs/runtime.md) (Hub inspection, importer, quantizer and [oQ6 sizing](docs/qwen4.md#what-oq6-could-fit-on-48-gib)).

## Naming and release

Quench is named for the fast cooling step that hardens metal. The repository, `DeeStiz/quench`, is private. A public release needs:
- recorded dependency and model provenance;
- reproducible benchmark fixtures with redistribution rights;
- the tested combinations of checkpoint, quantization and hardware.

Changing the repository's visibility is a separate decision.

## License

Quench is licensed under the [Apache License 2.0](LICENSE). Model weights keep their publishers' licenses and do not ship with Quench. Third-party code that Quench adapts or patches keeps its own license: see the [third-party notices](THIRD_PARTY_NOTICES.md) for the MLX kernels and the optional ggml patch, and for the Fish Audio model terms. The [Studio build](docs/studio.md) bundles the pinned Sand3D source with its own Apache license.
