# The quench command

`build/quench` lists, runs and serves the models you have. `quench --help` shows the commands, and each takes `--help`.

| Command | What it does |
| --- | --- |
| `quench list` | Shows your chat models, their sizes and whether each fits this Mac |
| `quench run MODEL [PROMPT]` | Answers one question, or starts a chat |
| `quench serve MODEL` | Starts the [server](server.md) with suitable settings |
| `quench check MODEL` | Shows a model's [memory use](memory-planning.md) and longest context |
| `quench tune` | Measures this Mac and saves faster [Qwen4 settings](tuning.md) |
| `quench hardware` | Prints this Mac's GPU details as JSON |
| `quench inspect CHECKPOINT` | Validates a checkpoint's files and prints its sizes, or a GGUF file's contents |
| `quench backbone-manifest CHECKPOINT` | Prints where each backbone tensor is stored |
| `quench version` | Prints the version |

`MODEL` is a folder, or the name of one in `~/.quench/models`. `$QUENCH_MODELS` overrides that folder. A `publisher/name` folder inside it works too.

## Chat from the terminal

```sh
build/quench run Qwen3.5-4B-4bit "Why is the sky blue?"
build/quench run Qwen3.5-4B-4bit                          # a chat; /new starts over, /exit leaves
git diff | build/quench run Qwen3.5-4B-4bit --system "Write a commit message for this diff."
```

If a Quench server on port 8090 has the model, `run` uses it. If a server is there without the model, `run` stops and lists what it has, because two engines rarely fit on one GPU. Otherwise `run` starts a private server on a free port and stops it when it ends, so each run loads the model again. Keep `quench serve` running to avoid that.

| Option | Meaning |
| --- | --- |
| `--think`, `--no-think` | Make the model reason first and show the reasoning, or answer directly. Without either, the model's own default applies and any reasoning is hidden. Some models reason even when told not to. |
| `--system TEXT` | A system message |
| `--max-tokens N` | Longest reply, including reasoning |
| `--temperature T` | 0 for the most likely reply; higher varies more |
| `--port N` | Port to look for a running server on (8090) |
| `--dflash DIR`, `--no-draft` | Choose the draft model, or use none |

The reply goes to stdout and everything else to stderr. Set `QUENCH_API_KEY` if the running server needs a key. Exit status is 0 for a reply, 1 for a failure and 2 for a usage error.

## Start the server

`quench serve MODEL` runs `quench-server` with settings chosen for the model and the Mac. It accepts every [server option](server.md#run), and an option you give replaces the automatic choice.

- **Draft model.** Qwen4, Muse Glimmer and [LFM3](lfm3.md) reply faster with a DFlash2 draft model. `serve` uses one from the models folder, or from the folder beside the model, when its shape matches, the [memory planner](memory-planning.md) accepts it and both fit. With several, it takes the newest file and says so. Choose with `--dflash DIR`, or turn this off with `--no-draft`. Muse Glimmer also gets `--dflash-max-rows 5`, its [measured setting](muse-glimmer.md#tuning-an-opencode-session).
- **Context.** When the default context does not fit, `serve` uses the longest that does. The plan uses the draft, `--kv-cache` and `--chunk` you give. A model that cannot hold 4,096 tokens is refused. Set your own with `--capacity N`.

`--port N` listens on another port, and `--dry-run` prints the `quench-server` command without starting it. Use that command for a [LaunchAgent](server.md#running-as-a-macos-launchagent).
