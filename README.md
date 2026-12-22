<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/quench-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/quench-logo-light.svg">
    <img alt="Quench — C23 · Metal 4" src="docs/assets/quench-logo-light.svg" width="380">
  </picture>
</p>

**Native C23 and Metal 4 inference engine for Apple Silicon.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-2f81f7.svg?style=flat-square)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple_Silicon-macOS_26.2+-111111.svg?style=flat-square)](docs/hardware.md)
[![Stack: C23 · Metal 4 · ObjC](https://img.shields.io/badge/Stack-C23_%C2%B7_Metal_4_%C2%B7_ObjC-555555.svg?style=flat-square)](docs/runtime.md#modular-architecture)

Quench runs local LLMs and multimodal lanes directly on Apple Silicon. Pure **C23** drives inference, memory planning, tokenization, and HTTP serving; **Metal 4** executes the GPU kernels; **Objective-C** bridges Apple frameworks. Python is strictly limited to tests, reference oracles, and offline tooling.

[Quickstart](#quickstart) · [Performance](#measured-performance) · [Entry points](#entry-points) · [Supported models](#supported-models-and-lanes) · [Repository layout](#repository-layout) · [For agents](#for-agents-and-contributors) · [Current status](docs/current-status.md) · [Docs index](docs/README.md) · [Contributing](CONTRIBUTING.md)

---

## Quickstart

You need an Apple silicon Mac with macOS 26.2 or later and Xcode. Quench is tested on an M5. M1 to M4 should work but are [unverified](docs/hardware.md).

**1. Build it.** If the Metal compiler is missing, run `xcodebuild -downloadComponent MetalToolchain` first.

```sh
brew install pkgconf jansson hf
git clone https://github.com/DeeStiz/quench.git && cd quench
make all build/stages.metallib
```

**2. Download a model.** This one is 3 GB and suits most Macs.

```sh
hf download mlx-community/Qwen3.5-4B-4bit --local-dir ~/.quench/models/Qwen3.5-4B-4bit
```

**3. Ask it something.** Leave out the question to chat.

```sh
build/quench run Qwen3.5-4B-4bit "Why is the sky blue?"
```

**4. Connect your apps.** Start the server, then point any OpenAI-compatible app at `http://127.0.0.1:8090/v1` with the model name `Qwen3.5-4B-4bit`. Anthropic-compatible apps [work too](docs/server-api.md).

```sh
build/quench serve Qwen3.5-4B-4bit
```

`build/quench list` shows your models and whether each fits your Mac. The [command guide](docs/commands.md) covers the rest.

**A larger model.** Qwen4 35B with a draft model is the main setup measured below, on a Mac with 48 GB. `run` and `serve` find the draft on their own. The model is a 35 GB download, and its publisher asks you to accept terms on [its page](https://huggingface.co/TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp) and sign in with `hf auth login`. It is an "abliterated" variant, meaning its refusals were removed.

```sh
hf download TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp --local-dir ~/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp
hf download audreyt/Qwen4-35B-A3B-DFlash2-r12 --local-dir ~/.quench/models/Qwen4-35B-A3B-DFlash2-r12
build/quench serve Qwen4-35B-A3B-abliterated-oQ4-mtp
```

---

## Highlights

- **Native LLM adapters** for [these model families](#llm-chat-adapters), behind one OpenAI- and Anthropic-compatible server (`build/quench-server`) and a fixed-token CLI (`build/quench-generate`).
- **Multi-lane multimodal serving** with dynamic `.dylib` lanes so `quench-server` stays decoupled from MLX, ONNX Runtime, and LiteRT-LM: **FLUX.2 Klein 4B** images (up to 2K + edits), **LTX-2.5** audio-video and I2V, **Supertonic 2** and **Qwen3-ASR 0.6B** on CPU/ONNX, **Qwen3-TTS** Metal voice cloning, **Nemotron Decision** (`/v1/systemone`), and **EmbeddingGemma 2** (`/v1/embeddings` via Core AI).
- **Preflight memory planning** (`build/quench check MODEL`) inspects checkpoint headers without loading weights and reports hardware verdicts, planned GPU memory, and maximum fitting context.

---

## Measured performance

Each row links to the report with its inputs and run conditions, then to the build that was measured. Compare rows only when they share a report. [Memory planning](docs/memory-planning.md#calibration-m5-max-48-gib-december-20-2026) has measured memory per model.

### Chat models

<!-- begin speed: written by tools/docs_tables.py from docs/data/speed.toml -->

Tokens per second after the first token, and time to the first token, on a 48 GiB M5 Max:

| Model | Workload | Plain | Drafted | First token | Measured |
| --- | --- | --- | --- | --- | --- |
| **Qwen4 35B-A3B oQ4** (r12 DFlash2 draft and copied drafts, BF16 KV) | Server: tool calls / 7,271-token coding session / code / chat | — | 327 / 205 / 217 / 164 | — | [Dec 21, 2026](docs/experiments.md#december-21-2026-qwen4-dflash2-draft-models), [`17ec56b`](https://github.com/DeeStiz/quench/commit/17ec56bea3450d694df618db77ebbb3c0115c12b) |
| **Qwen4 35B-A3B oQ4** (built-in MTP head and copied drafts, BF16 KV) | 256 tokens of code / reasoning / repeated text | 131.4 / 131.2 / 124.6 | 222.6 / 247.8 / 481.7 | — | [Dec 13, 2026](docs/archive/engine-audit.md#draft-methods), [`869eb2d`](https://github.com/DeeStiz/quench/commit/869eb2d3833363b590be02009db26d7f5e68aed7) |
| **Qwen4 35B-A3B oQ4** (DFlash2 draft, BF16 KV) | Tool call after a 65,532-token prompt | — | — | 11.46 s, repeated 122.5 ms | [Dec 14, 2026](docs/archive/engine-audit.md#final-build), [`6378426`](https://github.com/DeeStiz/quench/commit/6378426b520c122c7a40f901d7d61e66930db522) |
| **Qwen4 35B-A3B oQ4** (DFlash2 draft, BF16 KV) | Lookup in a 130,944-token prompt | — | — | 24.56 s, repeated 70 ms | [Dec 13, 2026](docs/archive/engine-audit.md#service-workload), [`cdde127`](https://github.com/DeeStiz/quench/commit/cdde127776af5b031fc0335c01a406c1f714301c) |
| **Nemotron 3.5 Lightning 30B-A3B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 117.6 | 116.6 | 1.13 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Nemotron Cascade-3 30B-A3B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,097-token prompt | 129.6 | 127.0 | 0.99 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Qwen3.5 4B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 124.4 | 125.0 | 1.07 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Qwen3.8 27B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 19.9 | 21.7 | 7.96 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Gemma 4 12B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 38.8 | 116.6 | 3.41 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Gemma 4 26B-A4B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 98.1 | 248.5 | 0.90 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Mistral 5 NemoChonk 95B-A7B** (KS-33mg, BF16 KV) | 2,048-token prompt | 76.96 | — | — | [Dec 18, 2026](docs/nemochonk.md#sparse-attention-on-the-m5-max), [`2fe407d`](https://github.com/DeeStiz/quench/commit/2fe407dc73edc27378bdca7421a9650452adac26) |
| **Muse Glimmer 1.5 30B** (INT4, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 23.4 | — | 7.52 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Muse Glimmer 1.5 30B** (INT4, DFlash-2 draft, BF16 KV) | Recorded replies: essay / file rewrite / tool call | — | 40.2 / 98.6 / 143.3 | — | [Dec 22, 2026](docs/experiments.md#december-22-2026-wider-verification-for-muse-glimmer), [`da2c9cb`](https://github.com/DeeStiz/quench/commit/da2c9cb3fd56e650d3a99117b0561d43312543e7) |
| **LFM3-VL 2B** (4-bit, DFlash2 draft, no repetition penalty) | 16 prompts, up to 200 new tokens each | 261–266 | 296–331 | — | [Dec 22, 2026](docs/lfm3.md#speed), [`da2c9cb`](https://github.com/DeeStiz/quench/commit/da2c9cb3fd56e650d3a99117b0561d43312543e7) |
| **LFM3-VL 2B** (BF16, DFlash2 draft, no repetition penalty) | 16 prompts, up to 200 new tokens each | 127 | 197 | — | [Dec 22, 2026](docs/lfm3.md#speed), [`da2c9cb`](https://github.com/DeeStiz/quench/commit/da2c9cb3fd56e650d3a99117b0561d43312543e7) |

<!-- end speed -->

### Speech, images, video and embeddings

<!-- begin lane-speed: written by tools/docs_tables.py from docs/data/speed.toml -->

On a 48 GiB M5 Max:

| Model | Workload | Result | Measured |
| --- | --- | --- | --- |
| **Qwen3-TTS 1.7B-Base** (Metal, CPU codec) | Speech in a cloned voice, model loaded | Real-time factor 0.18–0.21, first audio after 0.20–0.24 s | [Dec 17, 2026](docs/qwen3-tts.md#measured), [`8ca0431`](https://github.com/DeeStiz/quench/commit/8ca0431e6b5cbb54b23cb6b897e2296e8b91f224) |
| **Supertonic 2 and Qwen3-ASR 0.6B** (CPU, ONNX Runtime) | 4.44 s of speech, spoken and then transcribed | 0.18–0.19 s to speak, 0.36–0.53 s to transcribe | [Dec 17, 2026](docs/speech.md#removing-onnx-runtime), [`2c605e2`](https://github.com/DeeStiz/quench/commit/2c605e2511a9850fd2a6b3d75fa261c09f5bb13f) |
| **FLUX.2 Klein 4B** (MLX C, tiled VAE) | One 2048×2048 image | 46.0 s, 31.67 GiB peak MLX memory | [Dec 16, 2026](docs/image.md#generate-and-edit), [`a685faa`](https://github.com/DeeStiz/quench/commit/a685faa92759746f9999fe3298cb44ccf14abd53) |
| **LTX-2.5 22B** (MLX C, two-stage) | 4 s of 512×512 video with sound, from an image | 32.88 s with Q4 weights, 34.56 s with Q6 | [Dec 15, 2026](docs/media.md#native-mlx-parity-and-benchmarks-on-december-15-2026), [`b3a44a7`](https://github.com/DeeStiz/quench/commit/b3a44a7729038a8db61032ea8e6dfc3b88981dd7) |
| **EmbeddingGemma 2** (Core AI, Neural Engine) | A short / long text to 768 dimensions, model loaded | 5.11 ms / 14.69 ms | [Dec 18, 2026](docs/benchmarks.md#core-ai-text-embedding-measurements), [`a812489`](https://github.com/DeeStiz/quench/commit/a81248942aa0c8c13927f60fec1481b11a152236) |

<!-- end lane-speed -->

---

## Build and run

### Hardware and prerequisites

| Mac | Metal 4 engine status | Notes |
| --- | --- | --- |
| **M5** | Supported | Verified and measured on a 48 GiB M5 Max (macOS 26.2+). |
| **M1 – M4** | Expected to work, unverified | Apple documents all required Metal features from M1; untested here. |
| **M6+** | Expected to work, unverified | Accepted on capability checks; untested here. |
| **Intel** | Not supported | Requires Apple Silicon GPU with Metal 4. |

> [!NOTE]
> Model weights do not ship with Quench and keep their publishers' licenses. Run `build/quench check MODEL` to check hardware compatibility and memory fit on your Mac ([hardware details](docs/hardware.md)). Optional MLX, ONNX, and Core AI media lanes have their own dependencies in their respective guides.

**Dependencies (macOS):** Apple Clang (`-std=c23`), Metal 4 compiler, Make, `pkg-config`, and Jansson (`brew install pkgconf jansson`). Portable tests also use Python 3.15 + NumPy (or Python 3 + NumPy on Linux).

### Check a build and a checkpoint

```sh
# 1. Build executables and the Metal 4.0 shader library
make all build/stages.metallib

# 2. Check and inspect a local checkpoint directory (headers only, no GPU)
MODEL="$HOME/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"
build/quench check "$MODEL"
build/quench inspect "$MODEL"

# 3. Run the model-free portable test suite
make portable-test
```

Start **one** standalone inference process on an idle GPU (the server and generator also resolve model names inside `~/.quench/models`, overridable via `QUENCH_MODELS`):

```sh
# Unified multi-lane HTTP server
build/quench-server "$MODEL" --port 8090

# Or a single deterministic fixed-token request
build/quench-generate "$MODEL" --ids 279 6511 314 6124 --tokens 6
```

If a background login service is already running, check it with `curl -fsS http://127.0.0.1:8090/v1/models` and stop or drain it before launching another GPU process (see [AGENTS.md](AGENTS.md)).

<details>
<summary><strong>Metal 4.1 shader library (macOS 27+)</strong></summary>

The default `build/stages.metallib` targets Metal Shading Language 4.0 (macOS 26.2+). With a Metal 4.1 compiler, build and compare a separate shader library with the same math flags:

```sh
make build/metal41/stages.metallib
build/quench-server "$MODEL" --metallib build/metal41/stages.metallib
# Run kernel checks in an exclusive GPU window:
make metal41-test
```

</details>

### Incremental builds and test routing

Make shares engine object files across the server, generator, streaming CLI, and stage library, recording header dependencies in `build/`. Start from a clean `build/` directory after changing the SDK or compiler flags.

| Command | Scope | Requirements |
| --- | --- | --- |
| `make portable-test` / `bash scripts/check.sh` | C unit tests, scratch/planner/graph checks, inspector, timing, accuracy, [task suite](docs/evaluation.md) self-test, manifest lint, repo hygiene, docs checks | Jansson, Python 3 / 3.15, NumPy (macOS or Linux; no GPU or models) |
| `make test` | Core C and Python unit checks (omits loop, accuracy, and lint extras) | Jansson, Python, NumPy |
| `make docs-link-test` | Links, anchors, doc indexes, links to commits, and headline figures against the reports they cite | Python 3, full clone |
| `make tokenizer-test chat-test MODEL=...` | Qwen4 C tokenizer and chat template parity | `tiktoken` + Qwen4 tokenizer files |
| `make stage-test` / `make metal41-test` | Metal kernel verification (exclusive GPU window) | Python 3.15 + MLX + NumPy, idle GPU |

<details>
<summary><strong>Optional build-router setup (<code>quench-build</code>)</strong></summary>

Hosts with `~/.config/build-router/quench` opt into `quench-build`; other hosts use standard local Make rules. When configured, invoke `make` directly from the repository root:

- Portable checks run on a configured remote Linux worker (remote artifacts are ephemeral; request a binary target explicitly when you need the executable locally).
- Native binaries, shader compilation, model-dependent checks, [`mk/cpu-goals`](mk/cpu-goals) CPU goals, and GPU suites stay on the Mac.
- Mixed goals run portable checks first and stop on failure. The [module fragments](mk/) declare per-subsystem binaries, objects, shaders, and test goals.
- Compiling a shader does not touch the GPU; tests that execute Metal require an isolated GPU window (see [AGENTS.md](AGENTS.md) before using `quench-build gpu`, `benchmark`, or `restart`).

</details>

---

## Entry points

| Binary / Target | Purpose | Guide |
| --- | --- | --- |
| `build/quench list` / `run` / `serve` | See your models, chat with one, or start the server with suitable settings | [Commands](docs/commands.md) |
| `build/quench-server` | Multi-lane OpenAI / Anthropic HTTP server (`--gpu-budget-gib`, `/v1/quench/progress/:id`) | [Server](docs/server.md) · [API](docs/server-api.md) |
| `build/quench-generate` | Deterministic greedy fixed-token CLI for every chat adapter | [Fixed-token generation](docs/fixed-token-generation.md) |
| `build/quench check` | Family, capabilities, planned GPU memory, and max fitting context (headers only) | [Memory planning](docs/memory-planning.md) |
| `build/quench inspect` | Validate checkpoint index, headers, and byte ranges without inference | [Build and run](#build-and-run) |
| `build/quench hardware` / `tune` | Local GPU measurements, cached Qwen4 profiles, and manual overrides | [Tuning](docs/tuning.md) |
| `build/quench-decision` | Nemotron 3.5 Decision 8B NVFP4 evidence classifier / scorer (Metal or CPU) | [Decision](docs/decision.md) |
| `build/quench-image` | FLUX.2 Klein 4B image generation and editing (`256`–`2048`, tiled VAE > `1024`) | [Image generation](docs/image.md) |
| `build/quench-media` | FLUX.3 Image Klein and LTX-2.5 distilled audio-video + I2V (native MLX C) | [FLUX.3 & LTX-2.5](docs/media.md) |
| `build/quench-speech` / `quench-tts` | Voice chat (`--listen`), Supertonic 2, Qwen3-ASR, Fish Speech, Qwen3-TTS cloning | [Speech](docs/speech.md) · [Qwen3-TTS](docs/qwen3-tts.md) |
| `build/quench-music` / `dit` / `decode` | Experimental ACE-Music pipeline (`--fast-dit`, `--fast-decoder` opt-in; [timings](docs/archive/adapter-qualification.md#full-music-pipeline)) | [ACE-Music](docs/ace-music.md) |
| `studio/` (**Quench 3D**) | Native macOS app for Sandflow Dust 9B → sandboxed Blender STL/3MF/GLB exports | [Quench 3D](docs/studio.md) |

---

## Supported models and lanes

See [supported models](docs/runtime.md#running-a-model) for the canonical compatibility matrix, exact checkpoint layouts, and adapter-specific KV/drafting semantics.

### LLM chat adapters

<!-- begin families: written by tools/docs_tables.py from src/model_family.c and docs/data/families.toml -->

| Family | Highlights | Guide |
| --- | --- | --- |
| **Qwen4** | oQ4, [Swift oQ4e](docs/swift-qwen4.md), [oQ3h/oQ4h trellis](docs/trellis.md) and [4-bit text exports](docs/qwen4.md#mlx-lm-text-exports); text and images; MTP, DFlash2 or copied drafts; BF16 or NVFP4 KV | [qwen4.md](docs/qwen4.md) |
| **Inkling-2** | Inkling-2 Mini; text; DSpark or copied drafts; BF16 or NVFP4 KV | [runtime.md](docs/runtime.md#running-a-model) |
| **Nemotron-H** | Lightning and Cascade-3 30B-A3B; text; copied drafts; BF16 or NVFP4 KV | [runtime.md](docs/runtime.md#running-a-model) |
| **Qwen3.5** | Plain 0.8B and 4B, Qwen3.8 27B, [Sandflow Dust 9B](docs/server-api.md#sandflow-dust-9b) and [Sabi-Noema 1.5 LoopRes](docs/sabi.md); text and images; copied drafts; BF16 or NVFP4 KV | [server-api.md](docs/server-api.md#qwen35-text-chat) |
| **Gemma 4** | 12B Unified, 26B-A4B MoE and 31B Dense (31B kernels tested only); text, images, audio and video (audio and video on 12B only); copied drafts; BF16 KV | [google-models.md](docs/google-models.md) |
| **Mistral 5 NemoChonk** | Converted KS-33mg checkpoints; text; copied drafts; BF16 KV | [nemochonk.md](docs/nemochonk.md) |
| **Muse Glimmer 1.5** | Native `fractional_q4` INT4, `o200k_base` tokenizer, ATEM tools, optional [DFlash-2](docs/muse-glimmer.md#native-dflash-2) and restart checkpoints | [muse-glimmer.md](docs/muse-glimmer.md) |
| **LFM3** | LFM3-VL 2B in BF16 or MLX 4-bit; text and images; DFlash2 or copied drafts; BF16 KV | [lfm3.md](docs/lfm3.md) |

<!-- end families -->

### Non-LLM server lanes and standalone models

Chat generation stays serialized per active LLM while smaller GPU lanes overlap within `--gpu-budget-gib` and CPU/Core AI lanes run concurrently:

| Modality | Model | Server lane / Endpoint | Backend |
| --- | --- | --- | --- |
| **Images** | FLUX.2 Klein 4B (`256`–`2048`) | `quench_image_lane.dylib` (`/v1/images/generations`, `/v1/images/edits`) | Native MLX C |
| **Video + Audio** | LTX-2.5 distilled (`image_b64`, `init_image`) | `quench-media` subprocess (`/v1/videos/generations`) | [Native MLX C](docs/media.md#native-mlx-ltx-25-backend) (FP32 Audio VAE) |
| **TTS & ASR (CPU)** | Supertonic 2 · Qwen3-ASR 0.6B | `quench_voice_lane.dylib` (`/v1/audio/speech`, `/v1/audio/transcriptions`) | CPU / ONNX (zero GPU contention) |
| **Voice Cloning** | Qwen3-TTS 12Hz 1.7B-Base | `quench_voice_lane.dylib` (`/v1/audio/speech`) | Metal talker + CPU codec |
| **Decision** | Nemotron 3.5 Decision 8B NVFP4 | `POST /v1/systemone` | Metal 4 or CPU |
| **Embeddings** | [EmbeddingGemma 2](docs/server-lanes.md#local-text-embeddings) | Optional `quench_embed_lane.dylib` (`POST /v1/embeddings`) | LiteRT-LM + Apple Core AI (macOS 27) |
| **Music** | ACE-Music-V1-Flash | Standalone CLIs (`quench-music`, `quench-dit`, `quench-decode`) | Metal 4 shared stage session |

---

## Repository layout

```text
quench/
├── Makefile              # Core build, shared runtime objects, and top-level test targets
├── mk/                   # Per-family & per-lane build fragments, mk/portable-files, mk/cpu-goals
├── src/                  # C23 engine, Metal 4 shaders (.metal), ObjC bridges (.m), server, lanes
├── include/              # Portable C23 compatibility headers (stdbit.h)
├── tests/                # Portable C/Python suites, parity/GPU tests, manifest & hygiene lints
├── tools/                # Offline benchmarks, converters, profilers, reference oracles (off hot path)
├── studio/               # Quench 3D macOS app (Sandflow Dust 9B + Blender Sand3D)
├── benchmarks/           # Recorded CSV measurement logs
├── scripts/              # Fresh-clone portable runner (check.sh) & maintainer review gate
└── docs/                 # Living guides, architecture specs, experiment decisions & stage gates
```

See the full component diagram in [docs/runtime.md#modular-architecture](docs/runtime.md#modular-architecture).

---

## For agents and contributors

Read [AGENTS.md](AGENTS.md) for engine invariants, module routing, and GPU coordination, and [CONTRIBUTING.md](CONTRIBUTING.md) for prerequisites, test tiers, and pull request guidelines.

| Task | Start here |
| --- | --- |
| **Orient on live status & prior trials** | [docs/current-status.md](docs/current-status.md) · [docs/experiments.md](docs/experiments.md) · [docs/speedup-candidates.md](docs/speedup-candidates.md) |
| **Add a checkpoint export or model family** | [docs/adding-a-model.md](docs/adding-a-model.md) → register in `src/model_family.c` → run `make model-family-test` |
| **Add C sources, headers, or test goals** | Wire rules in `mk/*.mk`, list portable inputs in [`mk/portable-files`](mk/portable-files), list GPU-free Mac goals in [`mk/cpu-goals`](mk/cpu-goals) |
| **Verify before opening a PR** | `bash scripts/check.sh` (or `make portable-test`), which includes the docs checks |
| **Benchmark or tune a kernel** | [docs/benchmarks.md](docs/benchmarks.md) — pin revisions/inputs, alternate fresh processes, verify exact output IDs, log memory/thermal/swap |
| **Run Metal or live-model checks** | Stop or drain any active `quench-server` first; GPU suites require an exclusive GPU window |

**Key invariants:**
- Everything on the inference and serving path stays in **C23, Metal 4, or Objective-C** (never Python).
- Include [`src/stage_device.h`](src/stage_device.h), [`src/graph_ir.h`](src/graph_ir.h), and [`src/weights_bind.h`](src/weights_bind.h) instead of redeclaring internal prototypes; reuse `qd_graph_cache` and `src/scratch_pool.c`.
- `tests/manifest_lint_test.py` and `tests/repo_hygiene_test.py` run automatically inside `make portable-test` to catch manifest drift, include guards, Metal signatures, credentials, and machine-specific paths.
- There is no GitHub Actions CI — run applicable checks locally and note any untested GPU/model steps in your PR description.

---

## Documents

Browse the [complete docs index](docs/README.md) separating living guides from historical stage gates.

| Core guides | Covers |
| --- | --- |
| [Current status](docs/current-status.md) | What runs, correctness checks, measured performance, next steps |
| [Supported models and runtime design](docs/runtime.md) | Canonical compatibility matrix, modular architecture, hardware scope |
| [Adding a model](docs/adding-a-model.md) | Family registry, adapter, chat, tokenizer, policy and planner checklist |
| [Commands](docs/commands.md) | `quench list`, `run`, `serve` and the other subcommands |
| [Chat server](docs/server.md) · [API](docs/server-api.md) · [Lanes](docs/server-lanes.md) | Multi-lane APIs, GPU budget coordination, request queue, LaunchAgent setup |
| [Fixed-token generation](docs/fixed-token-generation.md) | `quench-generate` options, per-adapter draft defaults, verification |
| [Hardware](docs/hardware.md) · [Memory planning](docs/memory-planning.md) · [Tuning](docs/tuning.md) | Capability verdicts, `quench check`, `quench hardware` / `tune` profiles |
| [Evaluation](docs/evaluation.md) · [Benchmarks](docs/benchmarks.md) | Deterministic 71-task suite, benchmark protocol, CSV guide |

<details>
<summary><strong>Model, modality, audit, and historical guides</strong></summary>

| Document | Covers |
| --- | --- |
| [Qwen4](docs/qwen4.md) · [dimensions](docs/qwen4-dimensions.md) · [Swift](docs/swift-qwen4.md) · [oQ3h/oQ4h trellis](docs/trellis.md) | Qwen4 architecture, config limits, alternate checkpoints, packed trellis inference |
| [Gemma 4](docs/google-models.md) | 12B Unified, 26B-A4B MoE and 31B Dense adapters, ViT/audio/video inputs, parking |
| [Mistral 5 NemoChonk](docs/nemochonk.md) · [kernels](docs/nemochonk-kernels.md) · [studies](docs/nemochonk-studies.md) | Consolidated reader, tekken tokenizer, converter, engine, sparse attention, server path |
| [Muse Glimmer 1.5](docs/muse-glimmer.md) · [OpenCode replays](docs/muse-glimmer-performance.md) · [engine comparisons](docs/muse-glimmer-engines.md) | Native `fractional_q4` INT4, `o200k_base`, ATEM tools, DFlash-2, INT8 quality check |
| [Sabi-Noema 1.5](docs/sabi.md) · [Nemotron Decision](docs/decision.md) · [Quench 3D](docs/studio.md) | Qwen3.5 LoopRes, Decision 8B NVFP4 (`/v1/systemone`), Sandflow Dust 9B macOS app |
| [Image](docs/image.md) · [FLUX.3 & LTX-2.5](docs/media.md) · [Speech](docs/speech.md) · [Qwen3-TTS](docs/qwen3-tts.md) | FLUX.2 Klein 4B, LTX-2.5 MLX C audio-video + I2V, Supertonic/ASR/Fish, Qwen3-TTS cloning |
| [ACE-Music](docs/ace-music.md) · [flow](docs/ace-flow.md) · [DiT](docs/ace-dit.md) · [decoder](docs/audio.md) | Experimental music pipeline, stage sessions, validation levels |
| [Engine audit](docs/archive/engine-audit.md) · [DFlash2](docs/archive/dflash-performance.md) · [Native engine](docs/native-engine.md) | Tool latency, model switching, precision and verifier checks, graph/prefill records |
| [Experiment decisions](docs/experiments.md) · [Speedup candidates](docs/speedup-candidates.md) · [Roadmap models](docs/roadmap-models.md) | Accepted/rejected trials, untested optimization leads, upcoming model specs |

Historical Qwen4 records: [original measurements](docs/archive/qwen4-history.md), [verification details](docs/archive/qwen4-verification.md), [sparse trials](docs/archive/qwen4-sparse-trials.md), [early stage gates](docs/experiments.md#early-stage-gates), and [benchmark data](docs/benchmarks.md#reading-the-trial-data).

</details>

---

## Remaining work

- **Adapters and validation:** Extend [Gemma 4 validation](docs/google-models.md) to longer tool and media conversations; exercise sparse vs dense key selection, compare GEMM tiles against [many-row projection kernels](docs/experiments.md#december-19-2026-projections-with-the-row-kernels-bits), and add MTP for [Mistral 5 NemoChonk](docs/nemochonk.md#next-metal); evaluate [Glimmer long-history reuse](docs/muse-glimmer-engines.md#keeping-long-histories-stable) and [INT8 prefill](docs/muse-glimmer-engines.md#int8-prefill-quality).
- **Qwen4 and memory:** Use the [per-dispatch prefill profile](docs/archive/engine-audit.md#prefill-profile) to test large matrix products and routed experts, re-measure Qwen4's full-tail scratch plan and full 64K/128K contexts, and add `plan_probe` coverage for Qwen3-TTS and Nemotron Decision ([memory planning](docs/memory-planning.md#calibration-m5-max-48-gib-december-20-2026)).
- **Speech and audio:** Decide whether [Qwen3-TTS](docs/qwen3-tts.md) retires Supertonic (the Qwen3-ASR Metal port is deferred; ONNX Runtime stays optional in [speech](docs/speech.md#removing-onnx-runtime)), add clip-plus-transcript ICL cloning to Qwen3-TTS (streaming audio, 0.6B Base/CustomVoice, and 1.7B CustomVoice are verified on official checkpoints), and compare [ACE on real weights](docs/ace-music.md#validation-levels) against an independent upstream run.
- **Hardware and roadmap:** Validate on M1–M4 and M6 hardware ([hardware](docs/hardware.md)), choose next comparisons from [speedup candidates](docs/speedup-candidates.md), and explore longer-term [runtime plans](docs/runtime.md) (Hub inspection, importer, quantizer, and [oQ6 sizing](docs/qwen4.md#what-oq6-could-fit-on-48-gib)).

---

## Naming and release

Quench is named for the fast cooling step that hardens metal. Releases at `DeeStiz/quench` track recorded dependency and model provenance, reproducible benchmark fixtures with redistribution rights, and the tested combinations of checkpoint, quantization, and hardware.

The release version lives in [`VERSION`](VERSION) (`quench --version`, `quench-generate --version`, `quench-server --version`, and `GET /health`). On Apple Silicon macOS, `make release` builds a self-contained arm64 tarball targeting macOS 26.2+ (with `libjansson.a` linked statically) and a SHA-256 checksum under `build/release/`.

See [CONTRIBUTING.md](CONTRIBUTING.md) for building, testing, and submitting changes.

## License

Quench is licensed under the [Apache License 2.0](LICENSE). Model weights keep their publishers' licenses and do not ship with Quench. Third-party code that Quench adapts or patches keeps its own license — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the MLX kernels, optional ggml patch, and Fish Audio model terms. The [Studio build](docs/studio.md) bundles the pinned Sand3D source with its own Apache license.
