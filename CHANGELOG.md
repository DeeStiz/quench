# Changelog

Changes in each release, newest first. The archives and their checksums are on the [releases page](https://github.com/DeeStiz/quench/releases).

## Unreleased

- **Replies in the form you ask for.** `response_format` holds a reply to JSON or to a JSON Schema, and `tool_choice` can require a tool call or name the function. 0.2.0 refuses these requests, and older versions ignored the fields. Apple's Foundation Models framework can use guided generation with Quench. See [structured replies](docs/server-api.md#structured-replies).
- **Claude Code works with its tools.** Its requests got a 400, because `/v1/messages` refused system messages inside a conversation and `adaptive` thinking. It now takes both, follows `output_config.effort`, and leaves out tools marked `defer_loading` until they are needed. A tool result without content no longer fails. See [how to connect it](docs/server.md#claude-code).
- **Codex.** The server answers `/v1/responses`, the only API that current versions of the Codex CLI speak, with streaming, function tools, reasoning and output schemas. With `model_catalog_url` set to `/v1/codex/models`, Codex also learns each model's context and efforts. See [the setup](docs/server.md#codex) and [what is supported](docs/server-api.md#responses-api).
- **Each model's real thinking options.** The model lists say whether a model thinks, whether that can be turned off, which efforts it has and which is the default. OpenCode showed low, medium and high for every model, even those that don't think, and now shows the real ones. `reasoning_effort: "none"` on DeepSeek-R1-0528-Qwen3, which always thinks, now gets a 400 instead of being ignored. See [thinking options](docs/server-api.md#thinking-options).
- **Qwen3.5 4B and Ornith-1.5 think by default**, as their own templates do. Send `reasoning_effort: "none"` for the quick replies they gave before.

## 0.2.0

You can now install Quench without building it, and ask a model a question with one command.

### Security

Update if you run `quench-server`, or load models from people you do not know.

- **Websites can no longer use your server.** Any page you had open could send it requests and read the replies. The server now refuses web pages and unknown host names. To allow a web app, a browser extension or a name such as `host.docker.internal`, add `--allow-origin`, for example `--allow-origin http://localhost:3000`. OpenCode, Codex, Claude Code and curl work as before.
- **Hostile model files are refused.** A crafted tokenizer or config file could crash Quench or make it write outside its memory.
- **Libraries load only from Quench's own folder** or the path you give, not from the folder you start it in.
- **Slow clients cannot block the others.** The server checks the key before it reads a request, and a request has about a minute to arrive.
- **Broken characters in a model's output** no longer crash the server.

[SECURITY.md](SECURITY.md) says what the server exposes and how to report a problem. ([#30](https://github.com/DeeStiz/quench/pull/30))

### New

- **`quench list`, `run` and `serve`.** `list` shows the chat models you have and whether each fits your Mac. `run MODEL "question"` answers in the terminal, or starts a chat when you leave out the question. `serve MODEL` starts the server with a matching draft model and a context that fits. Every program answers `--help`. See the [command guide](docs/commands.md). ([#21](https://github.com/DeeStiz/quench/pull/21))
- **Homebrew.** `brew install deestiz/tap/quench` installs the command line, the chat server and their Metal library. It does not need Xcode.
- **`quench bench MODEL`** measures how fast a model runs on your Mac, checks its output and prints a report to paste into an issue. It sends nothing anywhere. See the [command guide](docs/commands.md#measure-a-model). ([#35](https://github.com/DeeStiz/quench/pull/35))
- **LFM3-VL 2B**, in 4-bit or BF16, with images, tools, thinking and a DFlash2 draft model. See the [LFM3 guide](docs/lfm3.md). ([#23](https://github.com/DeeStiz/quench/pull/23))
- **MLX versions of Muse Glimmer 1.5** with 4, 5, 6 or 8 bits run, for text. Before, only Meta's INT4 file did. ([#36](https://github.com/DeeStiz/quench/pull/36))
- **Prompts that survive a restart.** `--early-prefix-mark --park-dir DIR --park-disk-gib 20` [saves the start of long prompts on disk](docs/server.md#keep-the-prompt-cache-across-restarts), unencrypted, so a restarted server does not process them again. It works for Qwen4, Qwen3.5, Gemma 4, Nemotron-H, Inkling and NemoChonk. ([#4](https://github.com/DeeStiz/quench/pull/4))
- **Taking turns.** With `--preempt`, a long reply pauses while the server answers another client on the same model, then continues with the same output. ([#7](https://github.com/DeeStiz/quench/pull/7), [#10](https://github.com/DeeStiz/quench/pull/10))
- **Faster rewrites.** `--bulk-copy` checks long repeated passages 64 or 128 tokens at a time on Qwen4 with DFlash2. Repeating a file with one function renamed went from 289 to 792 tokens/s. It is off by default because a near tie can pick a different token. ([#20](https://github.com/DeeStiz/quench/pull/20))
- **Repetition penalty.** Set `repetition_penalty` in a request or `--repetition-penalty` on the server. LFM3 uses 1.1 unless you say otherwise, because its 4-bit version sometimes reasoned without ever answering. Qwen4, Inkling and NemoChonk do not support it. ([#25](https://github.com/DeeStiz/quench/pull/25))
- **Qwen3-TTS** sends audio while it is still speaking, and its 0.6B and CustomVoice models work. ([#13](https://github.com/DeeStiz/quench/pull/13))

Speech, images, video and embeddings are not in the archive or the Homebrew package. They need a [build from source](docs/server-lanes.md).

### Faster

Each row compares the code just before a change with the code just after it, on an M5 Max with 48 GB.

| Model | Measured | Before | After |
| --- | --- | ---: | ---: |
| Qwen3.8 27B 4-bit | First token after a 4,309-token prompt | 36.44 s | 7.81 s |
| Qwen3.5 4B 4-bit | First token after a 3,000-token prompt | 3.86 s | 0.85 s |
| Qwen3.8 27B 4-bit | Writing 128 tokens of code after a one-line prompt | 19.8 tokens/s | 27.4 tokens/s |
| Qwen3.5 4B 4-bit | Writing 256 tokens after a 4,096-token prompt, no drafts | 130.4 tokens/s | 174.7 tokens/s |
| Qwen3.8 27B 4-bit | Writing 256 tokens after a 4,096-token prompt, no drafts | 25.5 tokens/s | 33.8 tokens/s |
| Gemma 4 26B-A4B 4-bit | Writing 128 tokens of code after a one-line prompt | 97.2 tokens/s | 108.3 tokens/s |
| Muse Glimmer 1.5 30B with DFlash-2 | Writing a file with a tool | 72 tokens/s | 134 tokens/s |
| Muse Glimmer 1.5 30B with DFlash-2 | Writing an essay | 43.2 tokens/s | 44.5 tokens/s |

Qwen4 with DFlash2 writes 4.5% faster on average over 16 prompts. The two prompt speedups need an M5, because they use its matrix units. ([#12](https://github.com/DeeStiz/quench/pull/12), [#15](https://github.com/DeeStiz/quench/pull/15), [#19](https://github.com/DeeStiz/quench/pull/19), [#22](https://github.com/DeeStiz/quench/pull/22), [#38](https://github.com/DeeStiz/quench/pull/38))

### Changed

- LFM3, Muse Glimmer, Gemma 4, Nemotron-H and Qwen3.5 now apply a `repetition_penalty` that a client sends. Earlier versions ignored it. A value below 1 returns error 400.
- On an M5, Qwen3.5 and Qwen3.8 read prompts with a faster method that rounds differently. When two tokens are almost equally likely, a continued conversation can choose differently from a new one. `QUENCH_QWEN35_PREFILL=rows` brings back the old method.
- Qwen3.5 and Qwen3.8 also write with new GPU code, on every supported chip. It rounds more precisely than the old code, so a reply can differ from the one 0.1.1 gave. `QUENCH_QWEN35_DECODE=rows` brings back the old code. ([#38](https://github.com/DeeStiz/quench/pull/38))
- A fixed seed can give a different reply than in 0.1.1 on Qwen4 with DFlash2 and on Muse Glimmer. On Glimmer, `--dflash-max-rows 5` matches plain decoding exactly.
- LFM3 and Inkling-2 split a few words into tokens differently, because the rules now come from the model's own `tokenizer.json`. A file with rules that Quench does not know is refused. ([#43](https://github.com/DeeStiz/quench/pull/43))
- A `response_format` that asks for JSON, and a `tool_choice` that forces a tool, return error 400. Earlier versions ignored them. A `top_p` of 0 now means greedy. ([#40](https://github.com/DeeStiz/quench/pull/40))
- `quench tune` now runs on every supported GPU, not only the M5. If you have an M1 to M4, [please test it](docs/testing-other-macs.md). ([#48](https://github.com/DeeStiz/quench/pull/48))
- After a wrong option, `quench-server` and `quench-generate` point to `--help` instead of printing every option.

### Fixed

- The server transcribes recordings of up to two minutes. Those over 30 seconds used to fail. This needs a build from source. ([#34](https://github.com/DeeStiz/quench/pull/34))
- The programs find each other and `stages.metallib` when you start them by name from `PATH` or through a link, which is how Homebrew installs them.
- The shader library is now marked for macOS 26.2 and later. Earlier ones were marked for macOS 27.3, so an older macOS may refuse them. ([#33](https://github.com/DeeStiz/quench/pull/33))
- `quench check` works out Qwen4's memory from the graph it will run instead of an estimate. ([#8](https://github.com/DeeStiz/quench/pull/8))

## 0.1.1

- The programs are built for macOS 26.2 and later. 0.1.0 needed 27.3. The shader library in this version was still marked for 27.3, which 0.2.0 fixes.

## 0.1.0

The first public release: the command line, the fixed-token generator, the chat server, the tuning and decision tools, and their Metal library.
