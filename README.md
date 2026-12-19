# Quench

Quench runs local models on Apple Silicon. C handles inference and serving, Objective-C bridges Apple frameworks, and Metal runs the GPU kernels. Python is used for tests and tooling.

[Current status](docs/current-status.md) · [Experiment decisions](docs/experiments.md) · [Modular layout](docs/runtime.md#modular-architecture) · [Adapter matrix](docs/runtime.md#running-a-model) · [Gemma 4 Unified](docs/google-models.md) · [Qwen4 oQ3h and oQ4h](docs/trellis.md)

| Task | Entry point | Scope |
| --- | --- | --- |
| Stream chat, reasoning, tools, images, voice and video | [`build/quench-server`](docs/server.md) | Unified multi-lane OpenAI-compatible server across five LLM adapters (Qwen4, Inkling-2-Loop, Nemotron-H, Qwen3.5, [Gemma 4 12B Unified & 26B-A4B MoE](docs/google-models.md)) plus optional image (`flux2-klein` up to 2K + edits via `quench_image_lane.dylib`), voice (`supertonic` TTS and `qwen3-asr` ASR on CPU/ONNX, [`qwen3-tts`](docs/qwen3-tts.md) voice-cloning TTS on Metal, via `quench_voice_lane.dylib`) and video (`ltx-2.5` with quality presets, `image_b64` I2V and one-shot `init_image` via `quench-media`). Coordinates GPU lanes under `--gpu-budget-gib` and exposes `GET /v1/quench/progress/:id`. |
| [Classify evidence and score options](docs/decision.md) | `build/quench-decision` or `POST /v1/systemone` | Nemotron 3.5 Decision 8B NVFP4 on Metal or CPU |
| Generate greedy token IDs | [`build/quench-generate`](docs/fixed-token-generation.md) | All five chat adapters. Drafting and cache options depend on the adapter. |
| Inspect hardware and tune Qwen4 | [`build/quench hardware` and `build/quench tune`](docs/tuning.md) | Local GPU measurements, cached model profiles and manual overrides. |
| Inspect local shards | `build/quench inspect CHECKPOINT` | Check the index, headers and byte ranges without running inference. |
| Check whether a model runs here | [`build/quench check MODEL`](docs/memory-planning.md) | Family, capabilities, planned GPU memory and the longest context that fits, from headers only. Also covers [Mistral 5 NemoChonk](docs/nemochonk.md), a sixth family that is detected, tokenized and planned but has no engine yet. |
| [Generate or edit an image](docs/image.md) | `build/quench-image`, `build/quench_image_lane.dylib` | FLUX.2 Klein 4B on Apple Silicon with MLX C (`256`–`2048` multiples of 16, tiled VAE decode above `1024`). Runs standalone or as a resident/staged server lane (`/v1/images/generations`, `/v1/images/edits`). |
| [Generate a still or a video with audio](docs/media.md) | `build/quench-media` | FLUX.3 Image Klein and LTX-2.5 distilled with a [native MLX C backend](docs/media.md#native-mlx-ltx-25-backend) (`mlx-q6`/`mlx-q4` DiT, FP32 Audio VAE, optional `--two-stage` 2× upscaler, exact `--sampler sd` / `--reference-decoder` fallback). Runs standalone or via `quench-server --video-model` (`/v1/videos/generations`). |
| [Get a spoken reply](docs/speech.md) | `build/quench-speech`, `build/quench_voice_lane.dylib` | `--listen` uses Qwen3-ASR for English speech and local Qwen4 for answers, with Supertonic, Fish Speech S2 Pro or macOS speech. Supertonic 2 and Qwen3-ASR also serve on CPU/ONNX through `quench-server` (`/v1/audio/speech`, `/v1/audio/transcriptions`) with zero GPU contention, and [Qwen3-TTS](docs/qwen3-tts.md) serves on Metal (`build/quench-tts` from the command line). |
| Work on ACE-Music | [`build/quench-music`](docs/ace-music.md), [`build/quench-dit`](docs/ace-dit.md), [`build/quench-decode`](docs/audio.md) | Experimental CLI. Two independent options change the audio. `--fast-dit` speeds up latent generation and `--fast-decoder` speeds up reconstruction. See [timings and sample differences](docs/adapter-qualification.md#full-music-pipeline). |

The [local service guide](docs/server.md#local-service) registers 14 models across five lanes with nine LLMs (original, Swift and [trellis Qwen4](docs/trellis.md), Inkling, Nemotron-H, Dust 9B, Gemma 4 12B Unified and Gemma 4 26B-A4B MoE) plus `flux2-klein`, `supertonic`, `qwen3-tts`, `qwen3-asr` and `ltx-2.5`. [Dust 9B](docs/server.md#sandflow-dust-9b) writes Sand3D Python from a description or up to four images. [Quench 3D](docs/studio.md) builds it in Blender, previews the mesh on Mac and exports STL, 3MF or GLB. The primary Qwen4 uses BF16 KV, DFlash2 with up to six target rows and 131,072 positions including the reply. Chat generation stays serialized per active LLM while smaller GPU lanes overlap within `--gpu-budget-gib` and CPU voice runs concurrently.

On the 48 GiB M5 Max the [matched 65,536-ID comparison](docs/engine-audit.md#final-build) took **11.457 s on Quench and 12.759 s on oMLX 0.8.6rc2** at the median from request to first correct tool fragment. Both used a loaded Qwen4 model, a cold prompt cache, BF16 KV and DFlash2. The local service leaves an absent parameter description out of the tool schema, giving 65,532 IDs on its version of the request. [Strict task scores](docs/engine-audit.md#task-results) stayed at 22/30 across the previous and deployed Quench configurations.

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

Use a local checkpoint directory. The server and generator also resolve names in `~/.quench/models` (overridable with `QUENCH_MODELS`). On the configured Mac this directory links to `~/models`.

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
scratch pool check, inspector tests, timing-client tests, accuracy tooling tests
and the [task suite](docs/evaluation.md) self-test. It requires Jansson, Python 3.15
and NumPy. `make test` alone omits the loop and accuracy checks. The optional `chat-test` and `tokenizer-test` also need tiktoken and
the Qwen4 tokenizer files in `MODEL`.

Hosts with `~/.config/build-router/quench` opt into `quench-build`. Other hosts
use local Make rules. On the configured Mac, run Make directly from the project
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
| [Current status](docs/current-status.md) | What runs, how correctness is checked, measured performance, next steps |
| [Engine audit](docs/engine-audit.md) | Matched tool latency, model switching, precision and verifier checks, tested builds |
| [DFlash2 performance](docs/dflash-performance.md) | Draft cache, sampled verification, profiling and the 64K tool test |
| [Chat server](docs/server.md) | Running the multi-lane server, chat/image/voice/video APIs, GPU budget coordination, prefix reuse and parking, client setup, tests |
| [Fixed-token generation](docs/fixed-token-generation.md) | `quench-generate` commands, correctness and accuracy checks |
| [Gemma 4](docs/google-models.md) | 12B Unified, 26B-A4B MoE and 31B Dense adapters, ViT/audio/video inputs, parking and integration points |
| [Image generation](docs/image.md), [FLUX.3 and LTX-2.5](docs/media.md), [Speech](docs/speech.md) | FLUX.2 Klein 4B (up to 2K tiled VAE + image lane), LTX-2.5 native MLX C audio-video + I2V, Supertonic 2 / Qwen3-ASR / Fish voice lanes |
| [Native engine](docs/native-engine.md) | Graph, loops, prefill and their measurements |
| [Baseline against oMLX](docs/baseline.md) | Matched comparisons with oMLX 0.8.6rc1 |
| [Benchmarks and acceptance](docs/benchmarks.md) | Benchmark protocol and acceptance criteria |
| [ACE-Music](docs/ace-music.md), [flow and timeline](docs/ace-flow.md), [DiT](docs/ace-dit.md), [decoder](docs/audio.md) | Pipeline, stage sessions, synthetic comparisons and real checkpoint validation |
| [Hardware support](docs/hardware.md), [memory planning](docs/memory-planning.md) | Which Macs run the engine and why, the capability checks and their sources, planned memory and context per model |
| [Runtime design](docs/runtime.md), [Qwen4 adapter](docs/qwen4.md) | Modular architecture, hardware scope, memory planning, the Qwen4 architecture |
| [Qwen4 oQh v2](docs/trellis.md), [Qwen4 tuning](docs/tuning.md) | Packed trellis exports and tiled prefill, local GPU measurements and cached profiles |
| [Qwen3-TTS](docs/qwen3-tts.md), [Nemotron Decision](docs/decision.md), [Sabi-Noema](docs/sabi.md) | Voice cloning on Metal, System One scoring, the LoopRes second pass on Qwen3.5 |
| [Mistral 5 NemoChonk](docs/nemochonk.md) | Reader, tekken tokenizer, memory plan, Python oracle and requantisation study. No engine yet. |
| [Task suite](docs/evaluation.md) | 71 deterministic tasks and paired comparison of two builds |
| [Quench 3D](docs/studio.md) | Mac app that builds Dust 9B output in Blender and exports meshes |
| [Speedup candidates](docs/speedup-candidates.md) | Where a speedup could be tested next, with the evidence and the test for each. Estimates, not measurements. |
| [Adding a model](docs/adding-a-model.md) | Registering a checkpoint or a new family |

The [experiment log](docs/experiments.md) links the individual trials and [early stage gates](docs/experiments.md#early-stage-gates) to later decisions. See the [original Qwen4 measurements](docs/qwen4-history.md) for the December 9–11 results and [benchmark data](docs/benchmarks.md#reading-the-trial-data) for the recorded runs.

## Remaining work

- Extend [Gemma 4 validation](docs/google-models.md) to longer conversations and more varied prompts before claiming broad greedy parity or throughput.
- Use the [per-dispatch profile](docs/engine-audit.md#prefill-profile) to test large matrix products and routed experts. Recheck the full tool request and copy throughput after any change.
- Compare [ACE on real weights](docs/ace-music.md#validation-levels) against an independent upstream run and assess quality across longer songs.
- Longer-term [runtime plans](docs/runtime.md) include Hub inspection, an importer and quantizer, and validation across Mac sizes. The [oQ6 estimates](docs/qwen4.md#what-oq6-could-fit-on-48-gib) are still sizing work.
- Build the [Mistral 5 NemoChonk](docs/nemochonk.md#next-metal) converter and Metal kernels. Only the reader, tokenizer, plan and Python oracle exist.
- Port Qwen3-ASR to Metal and decide whether [Qwen3-TTS](docs/qwen3-tts.md) retires Supertonic ([evaluation](docs/speech.md#removing-onnx-runtime)). Add the 0.6B checkpoints, CustomVoice and streaming audio to Qwen3-TTS.
- Measure Qwen4 scratch from its own graph builder and at full 64K and 128K contexts ([memory planning](docs/memory-planning.md)), and run the engine on M1–M4 and M6 hardware ([hardware](docs/hardware.md)).
- Test the [speedup candidates](docs/speedup-candidates.md), starting with decode at long context.

The numbered list under [next](docs/current-status.md#next) is the full version of this section.

## Naming and release

Quench is named for the fast cooling step that hardens metal. The repository, `DeeStiz/quench`, is private. A public release needs:
- recorded dependency and model provenance;
- reproducible benchmark fixtures with redistribution rights;
- the tested combinations of checkpoint, quantization and hardware.

Changing the repository's visibility is a separate decision.

## License

Quench is licensed under the [Apache License 2.0](LICENSE). Model weights keep their publishers' licenses and do not ship with Quench. Third-party code that Quench adapts or patches keeps its own license: see the [third-party notices](THIRD_PARTY_NOTICES.md) for the MLX kernels and the optional ggml patch, and for the Fish Audio model terms. The [Studio build](docs/studio.md) bundles the pinned Sand3D source with its own Apache license.
