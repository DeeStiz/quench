# Chat server

`build/quench-server` serves the C engine behind an OpenAI-compatible chat API, with no Python in the process. It tokenizes with the checkpoint's tiktoken ranks, renders messages with the checkpoint's own chat protocol, streams reasoning and text back, parses Qwen4's XML tool calls into OpenAI `tool_calls`, and keeps recent prompt state so the next turn of a conversation only prefills what is new.

## Run

```sh
make build/quench-server build/stages.metallib METALC="$METALC"
build/quench-server Qwen4-35B-A3B-abliterated-oQ4-mtp --port 8090
```

`MODEL` is a model folder, or the name of one in `~/.quench/models` (`$QUENCH_MODELS` overrides that folder); an argument with a slash, or naming an existing folder in the working directory, is used as a path. `quench-generate` takes `MODEL` the same way.

| Option | Default | Meaning |
| --- | --- | --- |
| `--host`, `--port` | 127.0.0.1, 8090 | Listening address |
| `--model-name` | model folder name | Name reported by `/v1/models` (any requested name is accepted) |
| `--api-key KEY`, `--api-key-file PATH` | none | Require `Authorization: Bearer KEY` |
| `--capacity N` | 65,536 | Context positions, prompt plus output, up to 65,664 |
| `--dflash DIR` | off | Use a Qwen4 DFlash2 draft checkpoint in place of MTP |
| `--omlx-tool-descriptions` | off | Fill absent descriptions on top-level Qwen4 tool parameters with an empty string for the [pinned tool test](dflash-performance.md) |
| `--no-reuse` | reuse on | Start every request from zeroed state |
| `--park N`, `--park-gib GIB` | 8, 8 | Conversations kept in host memory when another takes the caches over, and the memory they may use; `--park 0` turns it off |
| `--keep-warm S` | 300 | For S seconds after a request, submit one small GPU dispatch a second so the next request does not pay the idle wake-up; 0 turns it off |
| `--kv-cache bf16\|nvfp4` | bf16 | KV cache precision (`nvfp4` uses 160 B/head/pos = 3.2× smaller KV and parked memory, faster at 45K–65K context; `bf16` stays bit-exact) |
| `--temperature`, `--top-p`, `--top-k`, `--presence-penalty` | see Sampling | Sampling for requests that leave it out |
| `--metallib PATH` | beside the executable | Metal library |

Setup takes about 1–3 s. The process footprint at full capacity is about 5–6 GiB on top of the mapped checkpoint, plus parked conversations. Only one engine fits on the GPU at a time.

On the user's Mac the server runs as the LaunchAgent `<label>` (`~/Library/LaunchAgents/<label>.plist`, log `~/.local/state/quench/server.log`). Killing the process only restarts it.
- Stop: `launchctl bootout gui/$(id -u)/<label>`
- Start: `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/<label>.plist`
- Load a rebuilt binary: `launchctl kickstart -k gui/$(id -u)/<label>`

## API

- `POST /v1/chat/completions`, streaming (server-sent events, with `stream_options.include_usage`) or not.
- `GET /v1/models`, `GET /health`.

Request fields read: `messages` (system, developer, user, assistant, tool; text and image/video/audio placeholder parts), `tools`, `tool_choice` (`"none"` drops the tools; other values are not enforced), `max_tokens` / `max_completion_tokens`, `stop` (up to four strings, applied to the content), `reasoning_effort` (`none`/`off`, `minimal`/`low`, `medium`/`high`, `xhigh`/`max`), `enable_thinking` and `chat_template_kwargs` (`enable_thinking`, `reasoning_effort`, `preserve_thinking`). Without them the checkpoint's default applies: high effort, earlier reasoning kept.

Responses carry `reasoning_content` (as oMLX sends it), `content`, `tool_calls` and `usage`, whose `prompt_tokens_details.cached_tokens` counts the prompt positions reused from earlier state. `finish_reason` is `tool_calls`, `stop` (an end token or stop string) or `length`.

Each tool call is sent whole when its closing tag arrives, with arguments typed by the tool's JSON schema as the checkpoint's `qwen4_detector.py` types them: a string parameter stays a string even when it looks like JSON. Text after the first tool call is dropped, as the detector drops it.

### Nemotron-H

The Nemotron 3.5 Lightning 30B-A3B MLX 4-bit checkpoint uses Hugging Face
ByteLevel BPE and its own C port of `chat_template.jinja`. It accepts text,
streams reasoning and content, and uses XML function calls. Old reasoning is
removed by default; set `chat_template_kwargs.truncate_history_thinking` to
`false` to keep it. `enable_thinking: false` closes the thought in the prompt.

The adapter runs greedily (`temperature: 0`, the default for this model).
Sampling filters and penalties do not affect its greedy output. It does not
use speculative decoding, prefix reuse or parking. The same checkpoint can
be selected as the primary model or registered with `--alt-model`.

## Behaviour and limits

- **Sampling.** `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty` and `seed` are honoured; `temperature` 0 is greedy, and `n` above 1 is refused.
  - **Defaults.** Without these fields, the server's `--temperature`, `--top-p`, `--top-k` and `--presence-penalty` apply.
    - Thinking replies: 0.6, 0.95 and 20. The checkpoint suggests 1.0, but drafts then match the sampled ID less often: at 36,000 tokens, 64 tok/s against 87 at 0.55 and 102 greedy.
    - Non-thinking replies: the checkpoint's 0.7, 0.8, 20 and presence penalty 1.5.
  - **Exactness.** Each output ID is drawn from the target's distribution with a random number fixed by the seed and the ID's position. Drafts only decide how many rows one verification covers, so the output is exact for the settings. With `top_k` 1 it is the greedy output.
- **Reasoning loop guard.** A reasoning that keeps restating the same lines is closed with `</think>`, and the model goes on to its answer; the log notes "reasoning loop closed".
  - **Rule:** of the last 40 sentences of two or more words, 36 repeat an earlier one.
  - **Calibration:** in 810 stored opencode reasonings it matched exactly the six that had looped (four had run to the 8,192-token limit) and none of the others.
- **One request at a time.** Other connections wait to be accepted. A client that disconnects, or stops reading for 30 s, ends its request after the current verification block.
- **Context.** The default budget is 65,536 positions. Use `--capacity 65664` for a full 65,536-token prompt with 128 output positions. A longer prompt gets HTTP 400 with code `context_length_exceeded`; `max_tokens` is clamped to the room left.
- **Decoding.** Qwen4 defaults to depth-2 MTP, batched verification, the 32,768-ID draft vocabulary and copied drafts. With `--dflash`, it proposes up to seven tokens and varies the number verified together. An end token (`<|im_end|>` or `<|endoftext|>`) is never accepted as a draft, so it is always the last ID and never fed to the trunk.
- **No match.** A prompt that shares no reusable state zeroes the state first (about 0.08 s at full capacity).
- **Greedy retries.** Immediately repeating the same prompt with the same greedy budget replays the prompt snapshot and regenerates the answer without parking the previous suffix. A disconnect or changed stop condition can shorten the suffix retained for the next turn. Sampling and different budgets still use normal parking.
- **Prefix reuse.** The engine keeps the state the last request left (prompt and output but the last ID) and snapshots of the rolling state (DeltaNet convolution and recurrent banks, PLE convolution window and the optional 10 MiB DFlash2 ring) at the end of the four most recent prompts. The trunk attention and MTP caches are indexed by position, so they are reused in place. A new prompt continues from the deepest state whose IDs are its prefix, or replays the stored first token when it repeats a prompt exactly. There is one set of attention caches on the device. When a request would overwrite another conversation's state (a subagent, a title or a compaction request), the engine first copies that conversation's deepest state to host memory: the rolling state and the attention and draft-head caches up to its length, about 26 KB a token (about 1 GiB at 40,000 tokens). A later request that continues a parked conversation copies it back instead of prefilling it again; the log shows it as `parked`, with the conversations parked, their memory, the time spent copying, and how many prompt IDs the request shares with any held conversation (a long share with no reuse means the client rewrote earlier history). Copying takes 0.05–0.22 s each way for conversations of 12,000–39,000 tokens (measured in `park_replay_test.py`), against 5–19 s to prefill them again. While prefilling, the engine also keeps a save point of the rolling state every 8,192 positions (about 63 MB each), on the device's conversation and with each parked one. A prompt that shares only the start of a held conversation, such as a history rewritten after compaction, restarts from the last save point it shares instead of from zero: a 40,000-token history rewritten after its first 20,000 tokens restarts at 16,384 with its first token in 2.0 s, against about 9–10 s from zero. A prompt that leaves a held conversation partway (a forked or rewritten history, or a subagent with the same system prompt) also keeps a save point where it leaves, so the next prompt sharing that much restarts there; the log shows it as `save point N`. Conversations under 1,024 tokens are not parked, and the oldest is dropped when `--park` or `--park-gib` would be exceeded. Measured on a 36,000-token prompt with tools, with other work running on the machine: first token 9.8–11.3 s cold, 0.07–0.09 s for the follow-up turn.
- **Log.** Each request logs:
  - the prompt, the reused positions and where they came from;
  - the time to the first token, and the tokens and their rate;
  - the finish reason and the sampling settings;
  - accepted of proposed drafts, then the copied drafts alone (accepted of proposed, and their blocks), and decode GPU time per token;
  - the parked conversations and how many prompt IDs the request shares with a held one.

  At 36,000 tokens decode GPU time is about 8.8 ms a token, against 5.5 on short prompts, so long-context decoding is limited by GPU work rather than host time. Attention over the selected keys (see [current status](current-status.md#experiments-and-findings)) has since reduced it.
- **Idle wake-up.** Without `--keep-warm`, after about 1 s or more idle the first request's prefill takes 0.2–0.5 s longer (a 30-token prompt: 0.10 s back to back, 0.29–0.52 s after 1–20 s idle). With the default `--keep-warm 300` it stays at 0.07 s for five minutes after a request.

## Pointing a client at it

For opencode, add a provider such as:

```json
"quench": {
  "name": "Quench",
  "package": "@opencode/ai/providers/openai-compatible",
  "settings": { "baseURL": "http://127.0.0.1:8090/v1", "apiKey": "unused" },
  "models": {
    "Qwen4-35B-A3B-abliterated-oQ4-mtp": {
      "name": "Qwen4 35B A3B oQ4-MTP (Quench)",
      "limit": { "context": 65536, "input": 57344, "output": 8192 },
      "variants": [{ "id": "off", "body": { "reasoning_effort": "off" } }]
    }
  }
}
```

## Tests

| Command | Checks |
| --- | --- |
| `make tokenizer-test MODEL=... PYTHON=...` | `src/tokenizer.c` against tiktoken on every Unicode scalar in several contexts, 40,000 random strings, whitespace runs, the repository's sources and special tokens (1,152,267 cases), and every ID's bytes |
| `make nemotron-h-chat-test NEMOTRON_H_MODEL=... PYTHON=...` | CPU-only tokenizer and chat prompt parity against the checkpoint’s Hugging Face tokenizer and Jinja template, plus streamed response parsing |
| `make chat-test MODEL=... PYTHON=...` | `src/chat.c` rendering against `encoding_qwen4.py` (tools, tool-result reordering, efforts, preserved and dropped reasoning, JSON number and escape formatting, errors) and tool-call reading against `qwen4_detector.py` |
| `make reuse-test MODEL=... PYTHON=...` | `qd_engine_stream` with reuse against a fresh engine with the same prefill chunk boundaries: snapshot reuse, an exact repeat, a cancelled request, an unrelated prompt in between, and continuing from the output (against one-row prefill of it) |
| `make park-test MODEL=... PYTHON=...` | Save points: a prompt sharing 9,000 IDs of a 12,000-ID conversation restarts at 8,192 from the device or from parking, with the IDs and draft statistics of a fresh prompt; a rewritten 40,000-ID history restarts at 16,384. Two conversations alternating through one engine with parking give exactly the IDs and draft statistics each gives continued alone; a too-small budget parks nothing; one slot alternates two conversations and keeps only the newest; at about 2,000 and 10,000 IDs per conversation; then four interleaved conversations, the main one growing to 40,000 IDs, each turn continuing from its own state |
| `make sampling-test MODEL=... PYTHON=...` | Sampling with `top_k` 1 gives the greedy IDs; a seed fixes the output and another changes it; an exact repeat samples the same IDs; a large presence penalty avoids repeats; a prompt leaving a held conversation keeps a save point there, and the next one restarts from it with a fresh engine's IDs |
| `make loop-test` | The reasoning loop guard finds restated lines and passes varied reasoning, lists and repeated code lines |
| `make scratch-test MODEL=... PYTHON=...` | Graph scratch over a 93-turn conversation growing to 60,000 positions with turns of 20–1,800 new IDs: at most 1.30 GiB (before rounding scratch sizes it reached 14 GiB by 36,000 positions and the GPU ran out of memory) |
| `tests/server_test.py URL` | A running server: plain and streamed replies, a tool call and its follow-up turn, a stop string, errors, a client leaving mid-stream, and a 36,000-token tool-style prompt with its follow-up |

The Python is the oMLX environment, which has tiktoken (`$PY` in the [M5 Max handoff](step2-handoff.md#reproduce-on-dereks-m5-max)).
