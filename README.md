<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/quench-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/quench-logo-light.svg">
    <img alt="Quench" src="docs/assets/quench-logo-light.svg" width="380">
  </picture>
</p>

Quench runs open language models on your Mac: Qwen, Gemma, Nemotron, LFM and [others](#supported-models-and-lanes). Ask a question in the terminal, or start a server for the apps you already use, with the OpenAI or Anthropic API. Quench itself is about a 22 MB download and needs neither Python nor Xcode.

On a 48 GiB M5 Max, [Qwen3.5 4B](docs/experiments.md#short-verification-blocks-on-mlx-4-bit-weights) wrote 187 tokens per second and [Gemma 4 E2B](docs/experiments.md#short-verification-blocks-on-mlx-4-bit-weights) wrote 251 on the same 1,024-token code edit. Both used 4-bit MLX weights, a warm model and no drafts.

<p>
  <img alt="A terminal. quench list shows five models with their size and whether each fits this Mac. quench run then asks Qwen3.5 4B why the sky is blue, and it explains Rayleigh scattering with a numbered list: 266 tokens at 181 per second." src="docs/assets/quench-run.svg" width="779">
</p>

Qwen3.5 4B on the same Mac, shown at real speed and including the time to load the model.
[Quickstart](#quickstart) · [Models to try](#models-to-try) · [Speed](#measured-performance) · [Supported models](#supported-models-and-lanes) · [Connect an app](docs/server.md#pointing-a-client-at-it) · [Docs](docs/README.md) · [Contributing](CONTRIBUTING.md) · [@deestiz26 on X](https://x.com/deestiz26)

---

## Quickstart

You need an Apple silicon Mac with macOS 26.2 or later. We test on an M5 Max with macOS 27. [Community contributors](CONTRIBUTORS.md) have also [tested two M1 Max Macs](docs/hardware.md#m1-max-reports). If you have another chip or run macOS 26, [a 15-minute test](docs/testing-other-macs.md) would help.

**1. Install it** with [Homebrew](https://brew.sh), together with `hf`, which downloads models from Hugging Face. Homebrew asks once whether you trust a formula from outside its own collection.

```sh
brew install deestiz/tap/quench hf
```

Without Homebrew, [download the archive](https://github.com/DeeStiz/quench/releases/latest) and add its folder to your `PATH`, or [build it from source](#build-from-source). Then install [`hf`](https://huggingface.co/docs/huggingface_hub/guides/cli) too.

**2. Get a model.** If you use LM Studio, mlx-lm or another MLX app, you may already have one. `quench list` shows what is on your Mac, [other apps' models](docs/commands.md#where-models-are-found) included, and you can go on to step 3 with any of those. Otherwise, download this one. It is 3 GB. By Quench's own estimate, it fits a Mac with 8 GB of memory.

```sh
hf download mlx-community/Qwen3.5-4B-4bit --local-dir ~/.quench/models/Qwen3.5-4B-4bit
```

**3. Ask it something.** Leave out the question to chat.

```sh
quench run Qwen3.5-4B-4bit "Why is the sky blue?"
```

**4. Connect your apps.** Start the server and leave it running.

```sh
quench serve Qwen3.5-4B-4bit
```

Then point any app for the OpenAI API at `http://127.0.0.1:8090/v1`, with the model name `Qwen3.5-4B-4bit`. Apps for the [Anthropic API](docs/server-api.md) use `http://127.0.0.1:8090`. An app that runs in a web page, or reaches your Mac by another name, must [be allowed first](docs/server.md#who-can-use-the-server).

`quench list` shows your models and whether each fits your Mac. The [command guide](docs/commands.md) covers the rest. Other guides assume a build from source and write `build/quench-server`: leave out `build/`.

The guides track `main`, which can be ahead of the last release. The [changelog](CHANGELOG.md) lists what each release has, and `quench --version` says which one you run. To use something newer, [build from source](#build-from-source).

## Models to try

| Mac memory | Model | Download | Tokens per second | Measured with |
| --- | --- | ---: | ---: | --- |
| 8 GB or more | [LFM3-VL 2B](https://huggingface.co/LiquidAI/LFM3-VL-2B-MLX-4bit) | 1.6 GB | [261](docs/lfm3.md#speed) | 16 mixed prompts, no repetition penalty |
| 8 GB or more | [Qwen3.5 4B](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit) | 3.1 GB | [175](docs/experiments.md#december-22-2026-qwen35-decode-kernels) | a 4,096-token prompt |
| 16 GB or more | [Gemma 4 12B](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit) | 6.8 GB | [63](docs/experiments.md#december-22-2026-gemma-4-decode-kernels) | the same prompt |
| 32 GB or more | [Gemma 4 26B-A4B](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) | 15.4 GB | [98](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt) | the same prompt |
| 36 GB or more | [Qwen4 35B-A3B](https://huggingface.co/TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp) and its [draft model](https://huggingface.co/audreyt/Qwen4-35B-A3B-DFlash2-r12) | 36.4 GB | [152](docs/experiments.md#december-21-2026-qwen4-dflash2-draft-models) | two chats at temperature 0.6 |

The middle three rows use the same 4,096-token prompt from December 22. See [recent tests](docs/benchmarks.md#recent-results) for shorter prompts, draft models and graded repairs. The memory column is Quench's own estimate, with room for a 65,536-token conversation. The speeds are from an M5 Max with 48 GB, with 4-bit weights, and each links to its test. On that shared prompt mlx-lm wrote 157, 56 and 74 tokens per second.

Before you download another model, check `quench list`, because Quench runs the copy you have. Then put its full Hugging Face name after `hf download` and the part after the slash in the folder name, as in step 2. GGUF files work [for Qwen3, Qwen3.5, Qwen3.8, Qwen4, Nemotron-H, Muse Glimmer, NemoChonk Nano, Gemma 4 and Inkling-2 Mini](docs/commands.md#where-models-are-found). Quench also runs [Dory2.0 4B](docs/dory2.md), Qwen3.8 27B, Qwen3 and Qwen3.5 MoE, GLM-4.7-Flash, GPT-OSS, Nemotron 3.5, Inkling-2 Mini, Muse Glimmer 1.5, Mistral 5 NemoChonk, small Qwen3 and Llama 3 models, and wires Mistral Small 4, Qwen3-Next and Qwen4-Exp (see the [full list](#llm-chat-adapters)). The original Mistral consolidated weights need [conversion](docs/nemochonk.md#converted-checkpoint).

**Qwen4** reaches that speed with a draft model, a small one that proposes tokens for the large one to check. `run` and `serve` find it on their own. About 13 GB of the download stays on disk and is read as needed. The publisher asks you to accept terms on the model's page and to sign in with `hf auth login`. The model is an "abliterated" variant, meaning its refusals were removed.

```sh
hf download TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp --local-dir ~/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp
hf download audreyt/Qwen4-35B-A3B-DFlash2-r12 --local-dir ~/.quench/models/Qwen4-35B-A3B-DFlash2-r12
quench serve Qwen4-35B-A3B-abliterated-oQ4-mtp
```

**Muse Glimmer 1.5 30B · Quench4** is a mixed-precision version of Meta's model. [Download the weights from Hugging Face](https://huggingface.co/DeeStiz/Muse-Glimmer-1.5-30B-Quench4) (18.95 GiB) or [build them from the original](docs/quench4.md#build-from-the-original-weights) (22 minutes on an M5 Max). In [one test](docs/experiments.md#comparing-the-full-distributions) its next-token scores were closer to the original's than those of Meta's INT4 files. With a draft model it wrote 128 tokens per second on five short prompts, against 116 for INT4, and takes 2 GiB more memory.

```sh
hf download DeeStiz/Muse-Glimmer-1.5-30B-Quench4
quench run DeeStiz/Muse-Glimmer-1.5-30B-Quench4
```

## What else it does

- **Pictures, audio and video.** The server accepts [pictures](docs/server-lanes.md#image-input) for Qwen4, Qwen3.5, Gemma 4, LFM3, [Inkling-2](docs/runtime.md#companions-of-inkling-2) and [NemoChonk Nano GGUF](docs/nemochonk.md#gguf-companions). Gemma 4 12B also accepts [audio and video](docs/google-models.md#media-inputs).
- **Tools.** Coding agents that speak the OpenAI or Anthropic API can use it. There are setups for [OpenCode](docs/server.md#pointing-a-client-at-it), [Claude Code](docs/server.md#claude-code), [Codex](docs/server.md#codex) and [Xcode](docs/server.md#xcode).
- **Long prompts and workspace caches.** The server remembers what it has read and runs models up to their configured context (up to 1,048,576 positions where memory allows). On a cool M5 Max, Qwen4 began to answer a 65,532-token prompt after 11.5 seconds, and after 0.12 seconds when the [same prompt came again](docs/archive/engine-audit.md#final-build). With [8-bit prompts](docs/int8-prefill.md#qwen4), an option on an M5, a 60,433-token one [took 8.0 seconds](docs/experiments.md#after-the-8-bit-kernels). It can also [keep prompts on disk](docs/server.md#keep-the-prompt-cache-across-restarts) (`--workspace-cache` or `--park-dir`) across restarts, and clients can resize a model's context on demand.
- **Copied drafts.** When a reply repeats part of the prompt, Quench proposes the next words from it, as Splash and llama.cpp can too. In a test that [renamed a variable in a file](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), that took Gemma 4 26B from 98 to 248 tokens per second. Gemma 4 12B and Qwen3.8 27B gained too. Qwen3.5 4B and two Nemotron models did not.
- **Memory check and workload planning.** `quench check MODEL` says whether a downloaded model fits and suggests a context for this Mac, without loading it. Add `--memory-gib 16` to ask about [another Mac](docs/memory-planning.md). `quench optimize MODEL --workload coding` prints (or starts with `--serve`) a memory-checked command, and `quench doctor` / `top` / `recommend` inspect local models and the running server.
- **Coding sessions.** [Calibrate installed models](docs/commands.md#choose-a-model-for-coding) on multi-turn repairs, including a conflicting edit and a two-file fix. `quench optimize --workload coding --serve` starts the fastest calibrated plan that still fits. Without one, it starts the installed model that [fixed the most repairs in our tests](docs/commands.md#choose-a-model-for-coding).
- **Short proofs.** `build/quench optimize MODEL --workload lean` prints a server command with [reasoning defaults for that model](docs/commands.md#reasoning-defaults). On [100 Lean tasks](docs/experiments.md#reasoning-defaults-for-lean) with a 96-token reply limit, Qwen4 35B completed 22 proofs on the first try, up from one with the coding profile. Clients can override the profile per request.
- **Models larger than memory.** Mistral 5 NemoChonk (measured) and the other seven MoE families can keep the experts they use most in memory and [read the others from the SSD](docs/ssd-experts.md).
- **Replaying chats.** `quench serve MODEL --record DIR` saves chats to a private local file, and [`quench replay`](docs/commands.md#replay-recorded-chats) diagnoses cache hits offline (`--cache-report`) or runs them again and reports the first token that differs.
- **Hardware diagnostics.** Stop the server. Run [`quench qualify --report`](docs/hardware.md#check-metal-kernels) without a model or [`quench diagnose MODEL --report`](docs/commands.md#diagnose-a-model) to check GPU kernels and compare prompt chunks.
- **Speed test.** `quench bench MODEL` [measures a model on your Mac](docs/commands.md#measure-a-model), checks its output and prints a report.
- **Speech, images, video and embeddings** need a [build from source](#build-from-source). See the guides for [speech](docs/speech.md), [images](docs/image.md), [video](docs/media.md) and [embeddings](docs/server-lanes.md#local-text-embeddings) (macOS 27 only).

Quench is written in C23, Metal 4 and Objective-C.

---

## Official integrations

- [OpenCode and T3 Code](https://github.com/DeeStiz/opencode-quench) can show each model's context window and reasoning choices, limit repeated tool calls and preview long documentation reads. In T3 Code, the plugin also registers background builds and tests for follow-up.
- [Hermes Agent](https://github.com/DeeStiz/hermes-quench) adds a native Quench provider with model discovery, reasoning controls and a cached model picker for mobile clients.

Both plugins are optional. For a direct connection, see [client setup](docs/server.md#pointing-a-client-at-it).

## Measured performance

Start with the [December 28–31 results](docs/benchmarks.md#recent-results) for prompt latency, [coding tasks](docs/evaluation.md#graded-file-repairs), cache reuse and checks on output quality. The tables below also retain earlier workloads for comparison. Each date links to the test conditions and each commit identifies the build or the report that recorded it. Compare only matching prompts and settings. A dash means the test supplied no figure for that column. [Memory planning](docs/memory-planning.md#calibration-m5-max-48-gib-december-20-2026) has measured memory per model.

### Chat models

<!-- begin speed: written by tools/docs_tables.py from docs/data/speed.toml -->

Tokens per second after the first token, and time to the first token, on a 48 GiB M5 Max:

| Model | Workload | Plain | Drafted | First token | Measured |
| --- | --- | --- | --- | --- | --- |
| **Qwen3.8 27B** (4-bit, tuning off) | 2,048-token prompt, median of three fresh processes | — | — | 2.2857 s | [Dec 30, 2026](docs/experiments.md#gateddeltanet-8-row-prefill-parallel-ple-copy-and-dropped-prefill-trials), [`f81649d`](https://github.com/DeeStiz/quench/commit/f81649decaba833ff166e483eb4229a6e28a183c) |
| **Qwen3 0.6B** (MLX 4-bit, BF16 KV) | Tokenizer rename, 1,024-token prompt, 96 output tokens, warm median | 607.8 | — | 24.2 ms | [Dec 29, 2026](docs/experiments.md#short-verification-blocks-on-mlx-4-bit-weights), [`ec80ab0`](https://github.com/DeeStiz/quench/commit/ec80ab04ba7eb4feb7a27b610193e4fef42a9d07) |
| **Qwen3.5 4B** (MLX 4-bit, BF16 KV) | Tokenizer rename, 1,024-token prompt, 96 output tokens, warm median | 187.1 | — | 157.2 ms | [Dec 29, 2026](docs/experiments.md#short-verification-blocks-on-mlx-4-bit-weights), [`ec80ab0`](https://github.com/DeeStiz/quench/commit/ec80ab04ba7eb4feb7a27b610193e4fef42a9d07) |
| **Gemma 4 E2B** (MLX 4-bit, BF16 KV) | Tokenizer rename, 1,024-token prompt, 96 output tokens, warm median | 250.7 | — | 80.6 ms | [Dec 29, 2026](docs/experiments.md#short-verification-blocks-on-mlx-4-bit-weights), [`ec80ab0`](https://github.com/DeeStiz/quench/commit/ec80ab04ba7eb4feb7a27b610193e4fef42a9d07) |
| **Gemma 4 E2B** (MLX 4-bit, assistant and copies) | Five prompts, greedy, 96 tokens each, two runs | — | 290.2 / 289.8 | — | [Dec 29, 2026](docs/experiments.md#short-verification-blocks-on-mlx-4-bit-weights), [`ec80ab0`](https://github.com/DeeStiz/quench/commit/ec80ab04ba7eb4feb7a27b610193e4fef42a9d07) |
| **Gemma 4 E2B / E4B / 12B / 26B-A4B / 31B** (GGUF, assistant and copies) | Greedy, one run per size, shorter prompt set for 31B | 151.1 / 94.9 / 48.3 / 86.3 / 21.7 | 228.6 / 158.7 / 77.2 / 147.4 / 33.1 | — | [Dec 29, 2026](docs/experiments.md#gemma-4s-own-draft-models), [`d8b4f34`](https://github.com/DeeStiz/quench/commit/d8b4f34c480248f622a52081eeb9a5b001157208) |
| **Inkling-2 Mini** (UD-IQ2_XXS GGUF, DSpark and copies) | Repeating code with a change, greedy, 320 tokens, two runs | 88.3 / 87.9 | 147.1 / 141.6 | — | [Dec 29, 2026](docs/experiments.md#inkling-2-companions-dspark-drafts-and-images), [`8854e12`](https://github.com/DeeStiz/quench/commit/8854e12800bbf54afbe01f90c3933e2665caa8f7) |
| **Dory2.0 4B** (NVFP4, copied drafts) | Rename in a repeated file, one greedy run | 58 | 120 | — | [Dec 29, 2026](docs/dory2.md#results), [`a99eb6f`](https://github.com/DeeStiz/quench/commit/a99eb6f42a8be3d8fe474c7ccbc78deee084c1fe) |
| **Mistral 5 NemoChonk 95B-A7B** (converted, copied drafts, BF16 KV) | File copy (3,118 IDs) / prose / code, one greedy run each | 84.4 / 92.1 / 92.4 | 287.4 / 89.4 / 96.9 | — | [Dec 29, 2026](docs/experiments.md#mtp-drafts-from-nemochonks-own-head), [`6001529`](https://github.com/DeeStiz/quench/commit/60015290e453e7c5093f79f6e323c20fc2034595) |
| **Mistral 5 NemoChonk 95B-A7B** (converted, two MTP drafts, BF16 KV) | File copy (3,118 IDs) / prose / code, one greedy run each | 84.4 / 92.1 / 92.4 | 136.1 / 89.7 / 123.0 | — | [Dec 29, 2026](docs/experiments.md#mtp-drafts-from-nemochonks-own-head), [`6001529`](https://github.com/DeeStiz/quench/commit/60015290e453e7c5093f79f6e323c20fc2034595) |
| **Qwen4 35B-A3B oQ4** (8-bit prompts, r12 DFlash2 draft, BF16 KV) | Number hidden in a 60,433-token prompt, mean of four, 40 s of rest before each | — | — | 7.99 s | [Dec 31, 2026](docs/experiments.md#after-the-8-bit-kernels), [`9cd0914`](https://github.com/DeeStiz/quench/commit/9cd0914b4883950c2f7853b98d4d5b40d0f80b7e) |
| **Qwen4 35B-A3B oQ4** (built-in depth-two MTP, BF16 KV, greedy) | Coding / reasoning / prose / copy, 192 IDs after the first | — | 242.07 / 222.94 / 191.13 / 492.62 | — | [Dec 28, 2026](docs/experiments.md#qwen4-parallel-expert-down-in-default-mtp), [`8865776`](https://github.com/DeeStiz/quench/commit/88657761154e634135e5be66fc8e8b56f7515727) |
| **Muse Glimmer 1.5 30B** (Meta INT4 / Quench4, DFlash2, BF16 KV) | Five sampled prompts, 65 tokens each, no prefix reuse | — | 116.2 / 127.5 | 445.9 / 461.3 ms | [Dec 27, 2026](docs/experiments.md#five-checkpoints-on-the-same-engine), [`f612bb7`](https://github.com/DeeStiz/quench/commit/f612bb74f3feda6624ee0184d8b2c227631cba40) |
| **Qwen4 35B-A3B oQ4** (r12 DFlash2 draft, bulk copies, BF16 KV) | Coding: write a module / edit a file / find a bug / write a test | — | 277 / 734 / 185 / 179 | 0.14 / 0.83 / 3.50 / 0.12 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-coding-requests-on-qwen4-and-muse-glimmer), [`73c682a`](https://github.com/DeeStiz/quench/commit/73c682adfb0ae517b880ec4fb73475c9cd7e0b54) |
| **Qwen4 35B-A3B oQ4** (r12 DFlash2 draft and copied drafts, BF16 KV) | Server: tool calls / 7,271-token coding session / code / chat | — | 327 / 205 / 217 / 164 | — | [Dec 21, 2026](docs/experiments.md#december-21-2026-qwen4-dflash2-draft-models), [`17ec56b`](https://github.com/DeeStiz/quench/commit/17ec56bea3450d694df618db77ebbb3c0115c12b) |
| **Qwen4 35B-A3B oQ4** (built-in MTP head and copied drafts, BF16 KV) | 256 tokens of code / reasoning / repeated text | 131.4 / 131.2 / 124.6 | 222.6 / 247.8 / 481.7 | — | [Dec 13, 2026](docs/archive/engine-audit.md#draft-methods), [`869eb2d`](https://github.com/DeeStiz/quench/commit/869eb2d3833363b590be02009db26d7f5e68aed7) |
| **Qwen4 35B-A3B oQ4** (DFlash2 draft, BF16 KV) | Tool call after a 65,532-token prompt | — | — | 11.46 s, repeated 122.5 ms | [Dec 14, 2026](docs/archive/engine-audit.md#final-build), [`6378426`](https://github.com/DeeStiz/quench/commit/6378426b520c122c7a40f901d7d61e66930db522) |
| **Qwen4 35B-A3B oQ4** (DFlash2 draft, BF16 KV) | Lookup in a 130,944-token prompt | — | — | 24.56 s, repeated 70 ms | [Dec 13, 2026](docs/archive/engine-audit.md#service-workload), [`cdde127`](https://github.com/DeeStiz/quench/commit/cdde127776af5b031fc0335c01a406c1f714301c) |
| **Nemotron 3.5 Lightning 30B-A3B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 117.6 | 116.6 | 1.13 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Nemotron Cascade-3 30B-A3B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,097-token prompt | 129.6 | 127.0 | 0.99 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Qwen3.5 4B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 174.7 | 172.1 | 1.02 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-qwen35-decode-kernels), [`2de68b7`](https://github.com/DeeStiz/quench/commit/2de68b7a75349fd495310988c68103dc739142cd) |
| **Qwen3.8 27B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 33.8 | 55.3 | 6.11 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-qwen35-decode-kernels), [`2de68b7`](https://github.com/DeeStiz/quench/commit/2de68b7a75349fd495310988c68103dc739142cd) |
| **Qwen3.8 27B** (4-bit, DFlash2 draft, BF16 KV) | Six short requests: code, review, math, story, JSON, shell | 32.4 | 59.9 | — | [Dec 24, 2026](docs/experiments.md#december-24-2026-a-dflash2-draft-for-qwen38-27b), [`35ac702`](https://github.com/DeeStiz/quench/commit/35ac702a21245a7d9707cd2bfba4e6672f0a85f6) |
| **Gemma 4 12B** (4-bit, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 62.9 | — | — | [Dec 22, 2026](docs/experiments.md#december-22-2026-gemma-4-decode-kernels), [`5825266`](https://github.com/DeeStiz/quench/commit/58252664d35a58d4b6161aa180e995c386ab7cec) |
| **Gemma 4 12B** (4-bit, copied drafts, before the decode kernels, BF16 KV) | Rename a variable in a file, 4,096-token prompt | — | 116.6 | 3.41 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Gemma 4 26B-A4B** (4-bit, copied drafts, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 98.1 | 248.5 | 0.90 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Mistral 5 NemoChonk 95B-A7B** (KS-33mg, BF16 KV) | 2,048-token prompt | 76.96 | — | — | [Dec 18, 2026](docs/nemochonk.md#earlier-scalar-comparison), [`2fe407d`](https://github.com/DeeStiz/quench/commit/2fe407dc73edc27378bdca7421a9650452adac26) |
| **Muse Glimmer 1.5 30B** (INT4, BF16 KV) | Rename a variable in a file, 4,096-token prompt | 23.4 | — | 7.52 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt), [`9b0ba5f`](https://github.com/DeeStiz/quench/commit/9b0ba5f8d1e86e49015156e002cef7419f06fee0) |
| **Muse Glimmer 1.5 30B** (INT4, DFlash-2 draft, BF16 KV) | Recorded replies: essay / file rewrite / tool call | — | 40.2 / 98.6 / 143.3 | — | [Dec 22, 2026](docs/experiments.md#december-22-2026-wider-verification-for-muse-glimmer), [`da2c9cb`](https://github.com/DeeStiz/quench/commit/da2c9cb3fd56e650d3a99117b0561d43312543e7) |
| **Muse Glimmer 1.5 30B** (INT4, DFlash-2 draft, BF16 KV) | Coding: write a module / edit a file / find a bug / write a test | — | 159 / 193 / 85 / 90 | 0.19 / 2.64 / 18.57 / 0.45 s | [Dec 22, 2026](docs/experiments.md#december-22-2026-coding-requests-on-qwen4-and-muse-glimmer), [`73c682a`](https://github.com/DeeStiz/quench/commit/73c682adfb0ae517b880ec4fb73475c9cd7e0b54) |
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

### Build from source

You need Xcode. If its Metal compiler is missing, run `xcodebuild -downloadComponent MetalToolchain` first.

```sh
brew install pkgconf jansson
git clone https://github.com/DeeStiz/quench.git && cd quench
make all build/stages.metallib
```

The programs are in `build/`, so type `build/quench` where the steps above say `quench`. The portable tests also need Python 3.15 and NumPy, or Python 3 and NumPy on Linux. Speech, images, video and embeddings have their own build steps in [their guides](docs/README.md).

### Hardware and prerequisites

| Mac | Metal 4 engine status | Notes |
| --- | --- | --- |
| **M5** | Supported | Verified and measured on a 48 GiB M5 Max with macOS 27. |
| **M1** | Unverified | On macOS 27, the 24- and 32-core M1 Max passed Qwen4 prompt checks, including a [0.5.1 source build on the 32-core Mac](docs/hardware.md#m1-max-reports). On that Mac, Qwen3.5-4B-4bit read prompts about four times as fast as on 0.5.0. The 0.4.2 report covers a 142,898-token Qwen4 prompt, Inkling-2 Mini and Muse Glimmer 1.5 on the 24-core Mac. Other M1 chips remain untested. |
| **M2 – M4** | Expected to work, unverified | Apple documents all required Metal features from M1; untested here. |
| **M6+** | Expected to work, unverified | Accepted on capability checks; untested here. |
| **Intel** | Not supported | Requires Apple Silicon GPU with Metal 4. |

> [!NOTE]
> Model weights do not ship with Quench and keep their publishers' licenses. Run `build/quench check MODEL` to check hardware compatibility and memory fit on your Mac ([hardware details](docs/hardware.md)).

### Check a build and a checkpoint

```sh
# Check and inspect a local checkpoint directory (headers only, no GPU)
MODEL="$HOME/.quench/models/Qwen3.5-4B-4bit"
build/quench check "$MODEL"
build/quench inspect "$MODEL"

# Run the model-free portable test suite
make portable-test
```

Start **one** standalone inference process on an idle GPU (the server and generator also [find models by name](docs/commands.md#where-models-are-found)):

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
| `make portable-test` / `bash scripts/check.sh` | C unit tests, scratch/planner/graph checks, inspector, timing, accuracy, [evaluation](docs/evaluation.md) self-tests, manifest lint, repo hygiene, docs checks | Jansson, Python 3 / 3.15, NumPy (macOS or Linux; no GPU or models) |
| `make test` | Core C and Python unit checks (omits loop, accuracy, and lint extras) | Jansson, Python, NumPy |
| `make lean-bench-test` | Offline fixtures for [Lean evaluation](docs/evaluation.md#lean-proof-tasks), included in `portable-test` | Python, no Lean installation or model |
| `make mac-cpu-test` | Scripted HTTP checks, including reasoning defaults and client overrides | macOS, no GPU or weights |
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
| `build/quench list` / `search` / `recommend` / `pull` | Find installed models, pick one that fits or print an `hf download` command | [Commands](docs/commands.md) |
| `build/quench run` / `serve` / `optimize` | Chat in the terminal, start the server, or plan for `coding`, `chat`, `long-context` or `lean` | [Commands](docs/commands.md#plan-for-a-workload) |
| `build/quench doctor` / `top` | Verify GPU and runtime files, or inspect the active model and queue | [Commands](docs/commands.md) |
| `build/quench-server` | Multi-lane OpenAI / Anthropic HTTP server (`--gpu-budget-gib`, `/v1/quench/progress/:id`) | [Server](docs/server.md) · [API](docs/server-api.md) |
| `build/quench-generate` | Deterministic greedy fixed-token CLI for every chat adapter | [Fixed-token generation](docs/fixed-token-generation.md) |
| `build/quench check` | Family, capabilities, planned GPU memory, suggested context and max fitting context (headers only) | [Memory planning](docs/memory-planning.md) |
| `build/quench qualify` / `diagnose` | Model-free Metal kernel qualification or local JSON report for GPU and model troubleshooting | [Hardware](docs/hardware.md#check-metal-kernels) · [Commands](docs/commands.md#diagnose-a-model) |
| `build/quench replay` | Check cache reuse offline (`--cache-report`) or replay recorded chats token by token | [Commands](docs/commands.md#replay-recorded-chats) |
| `build/quench bench` | A model's speed on this Mac and whether its output is right, as a report to paste | [Commands](docs/commands.md#measure-a-model) |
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
| **Qwen4** | oQ4, [Swift oQ4e](docs/swift-qwen4.md), [oQ3h/oQ4h trellis](docs/trellis.md), [EXL3](docs/exl3.md), [4-bit text exports](docs/qwen4.md#mlx-lm-text-exports), [GGUF](docs/experiments.md#december-25-2026-the-published-qwen4-q3_k-file) and [8-bit prompts](docs/int8-prefill.md#qwen4); text and images; MTP, DFlash2 or copied drafts; BF16, NVFP4 or Q8/K8V4 KV | [qwen4.md](docs/qwen4.md) |
| **Inkling-2** | Inkling-2 Mini in MLX 4-bit or [GGUF](docs/runtime.md#inkling-2-from-gguf); text and images; DSpark or copied drafts; BF16 or NVFP4 KV | [runtime.md](docs/runtime.md#running-a-model) |
| **Nemotron-H** | Lightning and Cascade-3 30B-A3B, Bolt 74B-A9B and Super VL 120B-A12B (LatentMoE, MLX 4, 5, 6 or 8-bit weights or NVFP4 GGUF, SSD experts); text; copied drafts; BF16, NVFP4 or Q8/K8V4 KV | [runtime.md](docs/runtime.md#running-a-model) |
| **Qwen3.5** | Plain 0.8B and 4B, [35B-A3B and 122B-A10B MoE](docs/runtime.md#qwen-experts) (MLX, EXL3 or GGUF text, SSD experts), Qwen3-Next 80B-A3B, Qwen3.8 27B, [EXL3 text](docs/exl3.md), [3, 4, 5, 6 or 8-bit weights and GGUF](docs/server-api.md#qwen35-weight-formats), [Sandflow Dust 9B](docs/server-api.md#sandflow-dust-9b) and [Sabi-Noema 1.5 LoopRes](docs/sabi.md); text and images; DFlash2 or copied drafts; BF16, NVFP4 or Q8/K8V4 KV | [server-api.md](docs/server-api.md#qwen35-text-chat) |
| **Gemma 4** | 12B Unified, 26B-A4B MoE and 31B Dense (31B run from GGUF only), [E2B and E4B](docs/google-models.md#e2b-and-e4b), [3, 4, 5, 6 or 8-bit weights](docs/google-models.md#weight-formats) and [GGUF](docs/google-models.md#gguf-files) (images with [its projector](docs/google-models.md#image-projectors-for-gguf)); text, images, audio and video (audio and video on 12B only); MTP or copied drafts; BF16 KV | [google-models.md](docs/google-models.md) |
| **Mistral 5 NemoChonk** | Converted KS-33mg, oQ4e MLX or [IQ2_S GGUF](docs/nemochonk.md#gguf-files); text and images; MTP or copied drafts ([MTP guide](docs/nemochonk.md#mtp-drafts); images, and MTP with GGUF, need its companion files); BF16 KV | [nemochonk.md](docs/nemochonk.md) |
| **Muse Glimmer 1.5** | Native `fractional_q4` INT4 or [MLX 3, 4, 5, 6 or 8-bit weights](docs/muse-glimmer.md#mlx-affine-checkpoints) (including [Quench4](docs/quench4.md)), [GGUF](docs/muse-glimmer.md#gguf-files), `o200k_base` tokenizer, ATEM tools, [8-bit prompts](docs/int8-prefill.md) and restart checkpoints; text; DFlash2 or copied drafts; BF16 KV | [muse-glimmer.md](docs/muse-glimmer.md) |
| **LFM3** | LFM3-VL 2B in BF16 or MLX 4/8-bit (g32/g64/g128); text and images; DFlash2 or copied drafts; BF16 KV | [lfm3.md](docs/lfm3.md) |
| **Qwen3** | [Qwen3 30B-A3B MoE](docs/runtime.md#qwen-experts) in MLX, EXL3 or GGUF and dense Qwen3 (tested on 0.6B) in BF16, MLX 3, 4, 5, 6 or 8-bit, [EXL3](docs/exl3.md) or [GGUF](docs/experiments.md#december-25-2026-packed-gguf-weights-as-8-bit-codes); text; copied drafts; BF16 or Q8/K8V4 KV | [runtime.md](docs/runtime.md#shared-decoder) |
| **Llama 3** | Llama 3.1 and 3.2 text models (tested on 3.2 1B) in BF16, MLX 3, 4, 5, 6 or 8-bit or [EXL3](docs/exl3.md); text; copied drafts; BF16 or Q8/K8V4 KV | [runtime.md](docs/runtime.md#shared-decoder) |
| **GLM-4.7-Flash** | GLM-4.7-Flash, 30B with experts, in MLX 4, 5, 6 or 8-bit; text; copied drafts; BF16 KV | [runtime.md](docs/runtime.md#shared-decoder) |
| **GPT-OSS** | GPT-OSS 20B and 120B with MXFP4 experts and 8-bit affine projections, Harmony chat with low, medium or high reasoning effort, no tools. text, copied drafts, BF16 KV | [runtime.md](docs/runtime.md#gpt-oss) |
| **Mistral Small 4** | Mistral Small 4 119B (256-latent MLA, YaRN + Llama 4 scaling, 128 softmax experts, Tekken chat); text; copied drafts; BF16 KV | [runtime.md](docs/runtime.md#shared-decoder) |
| **Qwen4-Exp** | [Qwen3.8-Flash-Next](docs/qwen4.md#qwen4-exp-qwen38-flash-next) (synthetic GPU checks only, 2560-wide 4-stream hyper-connections, 16-head PLE, GatedDeltaNet + QSA sparse attention, 512 experts with SSD paging); text; no drafting; BF16 or NVFP4 KV | [qwen4.md](docs/qwen4.md) |
| **Dory2.0** | [Nemotron-Labs-Dory2.0 4B](docs/dory2.md) from NVIDIA's NVFP4 files (BF16 loader tested on synthetic files only); text; copied drafts; BF16 KV | [dory2.md](docs/dory2.md) |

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
└── docs/                 # Guides and experiment decisions; data/ feeds the tables, archive/ has dated reports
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
| **Evaluate reasoning settings** | [Compare launch profiles](docs/evaluation.md#compare-launch-profiles) · [Measured tradeoffs](docs/experiments.md#reasoning-defaults-for-lean) |
| **Benchmark or tune a kernel** | [docs/benchmarks.md](docs/benchmarks.md) — pin revisions/inputs, alternate fresh processes, verify exact output IDs, log memory/thermal/swap |
| **Run Metal or live-model checks** | Stop or drain any active `quench-server` first; GPU suites require an exclusive GPU window |

**Key invariants:**
- Everything on the inference and serving path stays in **C23, Metal 4, or Objective-C** (never Python).
- Include [`src/stage_device.h`](src/stage_device.h), [`src/graph_ir.h`](src/graph_ir.h), and [`src/weights_bind.h`](src/weights_bind.h) instead of redeclaring internal prototypes; reuse `qd_graph_cache` and `src/scratch_pool.c`.
- `tests/manifest_lint_test.py` and `tests/repo_hygiene_test.py` run automatically inside `make portable-test` to catch manifest drift, include guards, Metal signatures, credentials, and machine-specific paths.
- There is no GitHub Actions CI — run applicable checks locally and note any untested GPU/model steps in your PR description.

---

## Documents

The [docs index](docs/README.md) lists every guide.

| Core guides | Covers |
| --- | --- |
| [Current status](docs/current-status.md) | What runs now, how correctness is checked, open work |
| [Supported models and runtime design](docs/runtime.md) | Canonical compatibility matrix, modular architecture, hardware scope |
| [Adding a model](docs/adding-a-model.md) | Family registry, adapter, chat, tokenizer, policy and planner checklist |
| [Commands](docs/commands.md) | `quench list`, `run`, `serve` and the other subcommands |
| [Chat server](docs/server.md) · [API](docs/server-api.md) · [Lanes](docs/server-lanes.md) | Multi-lane APIs, GPU budget coordination, request queue, LaunchAgent setup |
| [Fixed-token generation](docs/fixed-token-generation.md) | `quench-generate` options, per-adapter draft defaults, verification |
| [Hardware](docs/hardware.md) · [Memory planning](docs/memory-planning.md) · [Tuning](docs/tuning.md) | Capability verdicts, `quench check`, `quench hardware` / `tune` profiles |
| [Evaluation](docs/evaluation.md) · [Benchmarks](docs/benchmarks.md) | 71 deterministic tasks, 3 agent workflows, [100 Lean proof tasks](docs/evaluation.md#lean-proof-tasks), benchmark protocol and CSV guide |

<details>
<summary><strong>Model guides, engine internals and past reports</strong></summary>

| Document | Covers |
| --- | --- |
| [Qwen4](docs/qwen4.md) · [dimensions](docs/qwen4-dimensions.md) · [Swift](docs/swift-qwen4.md) · [oQ3h/oQ4h trellis](docs/trellis.md) | Qwen4 architecture, config limits, alternate checkpoints, packed trellis inference |
| [Gemma 4](docs/google-models.md) | E2B through 31B, MLX and GGUF, [draft models](docs/google-models.md#draft-model), image input, 12B audio and video, parking |
| [Inkling-2](docs/runtime.md#companions-of-inkling-2) · [Dory2.0](docs/dory2.md) | DSpark and image companions for Inkling-2, looped inference on Dory2.0 |
| [Mistral 5 NemoChonk](docs/nemochonk.md) · [kernels](docs/nemochonk-kernels.md) · [studies](docs/nemochonk-studies.md) | GGUF and consolidated readers, Tekken tokenizer, converter, engine, sparse attention, server path |
| [Muse Glimmer 1.5](docs/muse-glimmer.md) · [OpenCode replays](docs/muse-glimmer-performance.md) · [engine comparisons](docs/muse-glimmer-engines.md) | Native `fractional_q4` INT4, MLX conversions, `o200k_base`, ATEM tools, DFlash-2, INT8 quality check |
| [Sabi-Noema 1.5](docs/sabi.md) · [Nemotron Decision](docs/decision.md) · [Quench 3D](docs/studio.md) | Qwen3.5 LoopRes, Decision 8B NVFP4 (`/v1/systemone`), Sandflow Dust 9B macOS app |
| [Image](docs/image.md) · [FLUX.3 & LTX-2.5](docs/media.md) · [Speech](docs/speech.md) · [Qwen3-TTS](docs/qwen3-tts.md) | FLUX.2 Klein 4B, LTX-2.5 MLX C audio-video + I2V, Supertonic/ASR/Fish, Qwen3-TTS cloning |
| [ACE-Music](docs/ace-music.md) · [flow](docs/ace-flow.md) · [DiT](docs/ace-dit.md) · [decoder](docs/audio.md) | Experimental music pipeline, stage sessions, validation levels |
| [Native engine](docs/native-engine.md) · [Copied drafts](docs/copy-drafts.md) | Qwen4 graphs, prefill and decode loops, parked pages, drafts copied from earlier text |
| [Experiment decisions](docs/experiments.md) · [Speedup candidates](docs/speedup-candidates.md) · [Roadmap models](docs/roadmap-models.md) | Accepted and rejected trials, evidence for speed ideas, upcoming model specs |

Dated reports are in the [archive](docs/archive/README.md): the December audits, first measurements and stage gates. [Benchmark data](docs/benchmarks.md#reading-the-trial-data) explains the CSV files.

</details>

---

## Remaining work

[Next](docs/current-status.md#next) lists open work. [Experiments](docs/experiments.md) records decisions. The [December 31 performance trials](docs/performance-trials.md) cover prototypes and leave the release measurements above unchanged.

---

## Naming and release

Quench is named for the fast cooling step that hardens metal.

[CHANGELOG.md](CHANGELOG.md) lists what changed in each version. The number is in [`VERSION`](VERSION), and `quench --version` also prints the commit it was built from. `make release` builds the archive, its checksum, the release text and the Homebrew formula. [packaging/README.md](packaging/README.md) has the steps.

See [CONTRIBUTING.md](CONTRIBUTING.md) for building, testing, and submitting changes.

## License

Quench is licensed under the [Apache License 2.0](LICENSE). Model weights keep their publishers' licenses and do not ship with Quench. Third-party code that Quench adapts or patches keeps its own license — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the MLX kernels, optional ggml patch, and Fish Audio model terms. The [Studio build](docs/studio.md) bundles the pinned Sand3D source with its own Apache license.
