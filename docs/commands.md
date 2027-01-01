# The quench command

`quench` lists, runs and serves the models you have. `quench --help` shows the commands, and each takes `--help`. If you [built it from source](../README.md#build-from-source), it is `build/quench`.

| Command | What it does |
| --- | --- |
| `quench list` | Shows your chat models, their sizes and whether each fits this Mac |
| `quench search TEXT` | Filters that list by installed model name or family, ignoring case |
| `quench pull PUBLISHER/MODEL` | Prints a shell-quoted `hf download` command; makes no network request |
| `quench recommend --workload coding` | [Picks a model for coding](#choose-a-model-for-coding): the fastest one calibrated on this Mac, else the one that did best in our tests |
| `quench recommend [--capacity N]` | Finds the installed model with the lowest comfortable memory estimate at N positions |
| `quench doctor` | Checks GPU support, the server executable and the shader library without running inference |
| `quench top [--port N]` | Shows the active chat model and a snapshot of the local [queue](server.md#request-queue) |
| `quench run MODEL [PROMPT]` | Answers one question, or starts a chat |
| `quench serve MODEL` | Starts the [server](server.md) with suitable settings |
| `quench optimize MODEL --workload NAME` | Prints a [memory-checked server command](#plan-for-a-workload) for coding, chat, long context or Lean |
| `quench check MODEL` | Shows a model's [memory use](memory-planning.md), suggested context and longest context |
| `quench check --kernels` | [Checks Metal tile products](hardware.md#check-metal-kernels) without loading a model |
| `quench qualify --report` | [Check Metal kernels](hardware.md#check-metal-kernels) without a model in a local JSON report |
| `quench diagnose MODEL --report` | [Check kernels and compare chunks](#diagnose-a-model) in a local JSON report |
| `quench bench MODEL` | [Measures](#measure-a-model) a model's speed, checks its output and prints a report to paste |
| `quench replay FILE` | [Runs recorded chats again](#replay-recorded-chats) and reports the first token that differs |
| `quench tune` | Measures this Mac, saves the fastest [Qwen4 settings](tuning.md) and says how many differ from the defaults |
| `quench hardware` | Prints this Mac's GPU details as JSON |
| `quench inspect CHECKPOINT` | Validates a checkpoint's files and prints its sizes, or a GGUF file's contents |
| `quench backbone-manifest CHECKPOINT` | Prints where each backbone tensor is stored |
| `quench version` | Prints the version |

`MODEL` is a folder, or the name of a model that `quench list` shows.

## Where models are found

Quench runs models where they are, so you don't need a second copy of one that another app has downloaded. It looks in these folders, in this order, and never changes the other apps' files:

| Folder | Where |
| --- | --- |
| Quench's own | `~/.quench/models`, or `$QUENCH_MODELS` |
| Hugging Face cache (`hf download` without `--local-dir`, mlx-lm, transformers) | `~/.cache/huggingface/hub`, or where `HF_HUB_CACHE`, `HF_HOME` or `XDG_CACHE_HOME` puts it |
| LM Studio | `~/.lmstudio/models`, or the folder chosen in its settings |
| oMLX | `~/.omlx/models`, or the folders in its settings |
| Osaurus | `~/MLXModels`, or `$OSU_MODELS_DIR` |

- **Names.** `Qwen3.5-4B-4bit` finds the model in any publisher's folder. `mlx-community/Qwen3.5-4B-4bit` finds only that publisher's. When there are several, the first in the order above is used, and a folder without a publisher comes before one with. `quench list` says when two folders have the same name, and `run` and `serve` say when they use another app's copy.
- **Unfinished downloads.** A model in another app's folder counts only when all its weight files are there.
- **Removing models.** If you delete a model in the other app, Quench loses it too.
- **Ollama** keeps models as numbered blobs rather than as model folders, so Quench cannot use them.
- **GGUF files** go in a folder of their own. Qwen3 (dense and MoE), Qwen3.5 (dense, MoE and Qwen3-Next), Qwen3.8, Qwen4 (and Qwen4-Exp), Nemotron-H MoE (including NVFP4), Muse Glimmer, [NemoChonk Nano](nemochonk.md#gguf-files), [Gemma 4](google-models.md#gguf-files) and [Inkling-2 Mini](runtime.md#inkling-2-from-gguf) run with weights in Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_0, MXFP4, a K type such as Q4_K_M or an IQ type such as IQ3_S (Qwen3 also in BF16). The IQ3_S files of [Glimmer](muse-glimmer.md#gguf-files) and [Qwen3.8 27B](server-api.md#qwen35-weight-formats) save 2 to 3 GiB. With a draft model both reply more slowly than the 4-bit models. Without one Glimmer is as fast and Qwen3.8 a little slower. Qwen4 needs its n-gram table too, which is a file of its own in the same folder. The routed experts of Qwen3 MoE and Qwen4, the large matrices of Qwen3.5, Qwen3.8 and Nemotron-H MoE, all of Glimmer's but the embedding, and those of Gemma 4 and Inkling-2 stay packed in memory. All other packed weights are held at 8 bits, so a 4-bit dense Qwen3 file needs as much memory as an 8-bit model. [NemoChonk Nano IQ2_S](nemochonk.md#gguf-files) keeps its quantized matrices packed, supports [SSD expert reads](ssd-experts.md) and looks in `companions/` for [MTP and image files](nemochonk.md#gguf-companions). Inkling-2 looks there for its [DSpark draft and image file](runtime.md#companions-of-inkling-2). For files that don't run, `quench check` names the types that are missing.

When a model is nowhere on the Mac, Quench prints the `hf download` command that puts it in its own folder. It never downloads anything itself.

`quench pull mlx-community/Qwen3.5-4B-4bit` keeps the publisher in the destination
under `QUENCH_MODELS` (by default `~/.quench/models`). Review the printed command
and run it separately if you want the download. Quench doesn't check the remote
repository or create any folders.

`quench recommend` compares BF16 KV plans without an external draft at 8,192
positions by default (`--capacity` takes at least 4,096). It skips models it
can't plan and those without room beside other apps. It ranks by planned Metal
memory. To rank measured repairs, use [`--workload coding`](#choose-a-model-for-coding).

`quench doctor` exits nonzero for an unsupported GPU or missing or unusable
runtime files. It checks file access, not kernel correctness. `quench top`
reads the queue and model catalog separately on `127.0.0.1:8090` by default;
they can change between reads. Set `QUENCH_API_KEY` for an authenticated server.
Neither command loads a model or starts the server.

## Chat from the terminal

```sh
quench run Qwen3.5-4B-4bit "Why is the sky blue?"
quench run Qwen3.5-4B-4bit                          # a chat; /new starts over, /exit leaves
git diff | quench run Qwen3.5-4B-4bit --system "Write a commit message for this diff."
```

If a Quench server on port 8090 has the model, `run` uses it. If a server is there without the model, `run` stops and lists what it has, because two engines rarely fit on one GPU. It also says whether the model is on this Mac. Otherwise `run` starts a private server on a free port and stops it when it ends, so each run loads the model again. Keep `quench serve` running to avoid that.

| Option | Meaning |
| --- | --- |
| `--think`, `--no-think` | Make the model reason first and show the reasoning, or answer directly. Without either, `run` leaves the [server's reasoning defaults](#reasoning-defaults) in effect and hides any reasoning. Some models reason even when told not to. |
| `--system TEXT` | A system message |
| `--max-tokens N` | Longest reply, including reasoning |
| `--temperature T` | 0 for the most likely reply; higher varies more |
| `--port N` | Port to look for a running server on (8090) |
| `--dflash DIR`, `--no-draft` | Choose the draft model, or use none |

The reply goes to stdout and everything else to stderr. Set `QUENCH_API_KEY` if the running server needs a key. Exit status is 0 for a reply, 1 for a failure and 2 for a usage error.

## Start the server

`quench serve MODEL` runs `quench-server` with settings chosen for the model and the Mac. It accepts every [server option](server.md#run), and an option you give replaces the automatic choice.

- **Draft model.** Qwen4, Muse Glimmer, [LFM3](lfm3.md) and [Qwen3.8 27B](server-api.md#qwen38-27b-with-a-dflash2-draft) reply faster with a DFlash2 draft model. `serve` uses one of the [installed models](#where-models-are-found), or one from the folder beside the model, when its shape matches, the [memory planner](memory-planning.md) accepts it and both fit. With several, it takes the one we [measured](experiments.md#december-21-2026-qwen4-dflash2-draft-models) as fastest overall, `Qwen4-35B-A3B-DFlash2-r12` for Qwen4, or else the newest file, and says so. Choose with `--dflash DIR`, or turn this off with `--no-draft`. Gemma 4 has [draft models of its own](google-models.md#draft-model). `serve` uses one for GGUF files, first from the model's `companions` folder. For MLX files, choose it with `--dflash`.
- **Context.** When the default context does not fit, `serve` uses the longest that does. The plan uses the draft, `--kv-cache` and `--chunk` you give. A model whose family supports [SSD expert paging](ssd-experts.md) and that cannot hold 4,096 tokens with all experts resident falls back to reading some experts from the SSD; any other such model is refused. Set your own with `--capacity N`, or ask for the longest that fits with `--capacity max`. `quench check MODEL` suggests a length for this Mac, and a client can [choose one](server-api.md#selecting-a-model) while the server runs.

- **Workspace cache.** `quench serve MODEL --workspace-cache "$HOME/.quench-myproject"` enables [prefix checkpoints](server.md#keep-the-prompt-cache-across-restarts) for branches and restarts. This is shorthand for `--early-prefix-mark --park-dir DIR --park-disk-gib 4`. Set `--park-disk-gib` to change the per-store limit. Use a dedicated absolute path outside your checkout and cloud sync: **the files contain unencrypted prompts**. Choose a different directory for each workspace. All clients of the server share it; it isn't a client isolation boundary. Add `--save-conversations` to keep [whole Glimmer conversations](server.md#save-whole-glimmer-conversations) there as well, with replies and tool results, also unencrypted. Don't combine it with `--no-reuse`, another `--park-dir`, `--glimmer-prefix-dir` or `--glimmer-prefix-gib`.

- **Measured KV choice.** `quench serve MODEL --capacity 8192 --no-autotune --kv-profile FILE` skips draft discovery and lets the server choose between BF16 and [locally qualified Q8](server.md#measured-kv-choice).

`--port N` listens on another port, and `--dry-run` prints the `quench-server` command without starting it. Use that command for a [LaunchAgent](server.md#running-as-a-macos-launchagent).

## Plan for a workload

`quench optimize MODEL --workload coding` prints a shell-quoted `quench-server`
command on stdout and its estimated memory use on stderr. It doesn't start
inference or change any saved settings. Add `--serve` to run the same selection
instead, or `--port N` to pick a port. As with a normal start, the server can
calibrate on a cache miss; `--explain` shows what [tuning](tuning.md) applied.

- `coding` uses the family's recommended context, early prefix checkpoints
  where supported and background OpenCode deferral for Muse Glimmer.
- `lean` uses the coding plan and selects a short-answer reasoning profile
  for [Lean proof tasks](evaluation.md#lean-proof-tasks).
- `chat` caps the context at the usual server default.
- `long-context` takes the longest comfortable context without an external draft.
  This is a memory estimate, not a retrieval score.

All four keep BF16 KV and leave an eighth of the working set free beside
other apps. `--capacity N` requests an exact context (at least 4,096) and
fails rather than shrinking it. For coding, lean and chat, an installed measured
Qwen4 DFlash2 draft is used only if it fits at the chosen capacity.

The memory breakdown separates weights, draft weights, model state, KV and
scratch. It also lists resident experts and media when present. If an exact
plan fails, check the suggested context or draft change before switching
to smaller weights. The [benchmark process limit](memory-planning.md#benchmark-memory-limits)
applies separately during calibration.

### Choose a model for coding

Both commands work on a fresh install:

```sh
build/quench recommend --workload coding
build/quench optimize --workload coding --serve
```

They use the fastest plan calibrated on this Mac. Without one, they pick the
first of these that is installed and fits with headroom at 16,384 positions,
or at your `--capacity N`, and size the context as `optimize MODEL` does.
The model's folder or repository must have this name:

| Model | Draft used if installed | [25 graded repairs](experiments.md#graded-repairs-on-larger-models) fixed |
| --- | --- | ---: |
| `Muse-Glimmer-1.5-30B-Quench4` | `Muse-Glimmer-1.5-30B-INT4-assistant` | 25 |
| `Qwen4-35B-A3B-abliterated-oQ4-mtp` | `Qwen4-35B-A3B-DFlash2-r12` | 20 |
| `Qwen3.8-27B-4bit` | `Qwen3.8-27B-DFlash2` | 18 |

Those scores are from one 48 GiB M5 Max at low reasoning effort, which these
commands select. They say nothing about speed on your Mac. If none of the
three fits, the commands pick the largest installed model that calls tools
and say it is untested. If nothing fits, they stop with an error.

#### Calibrate on your Mac

Use Quench 0.5.0 or newer to compare local models and quantizations. Calibrate each checkpoint at
the context you expect to serve. This is an offline experiment. It needs
Python 3.15 and the matching Quench build. Start with the dry run, which
opens no model. On a Mac with the build router, reserve an
[exclusive window](../AGENTS.md) for the second command.

```sh
python3.15 tools/calibrate_coding.py MODEL --capacity 32768 --dry-run
quench-build benchmark --consumers-paused -- python3.15 tools/calibrate_coding.py MODEL --capacity 32768 --report build/trial.json
build/quench recommend --workload coding
build/quench optimize --workload coding --capacity 32768
build/quench optimize --workload coding --serve
```

Without a router, stop other inference and GPU work first, then run
`python3.15 tools/calibrate_coding.py MODEL --capacity 32768 --idle-mac`.
It refuses to run alongside a Quench server. Use `--quench /path/to/quench`
to select a build. In the binary archive the script finds the adjacent
executable. With Homebrew, invoke it as
`python3.15 -I "$(brew --prefix quench)/libexec/tools/calibrate_coding.py" MODEL --dry-run`.
Use a new file for `--report`. It includes timings,
effective reasoning settings, tool and cache counts, scores and paths,
and omits model replies. The default deadline is 500 seconds
(`--seconds N`, maximum 570). Use `--cooldown N` to give a warm Mac extra
idle seconds between launches, counted against the same deadline. An
interrupted run cannot qualify a plan.

In the [Glimmer Quench4 trial](experiments.md#local-coding-calibration),
holding the draft fixed with `--require-draft` let both orders finish
at nominal temperature. Low effort solved all four repairs twice.
A run that also tested copies alone exceeded the thermal limit and
wrote no profile. Recalibrate after a change to the grader digest.

The tool asks `quench optimize MODEL --workload coding --calibration-plan`
for the exact trial arguments and machine identity. This JSON mode requires
`--capacity N`. By default it compares native reasoning and
[`--reasoning-budget coding`](#reasoning-defaults) without an external
assistant. Add `--dflash DIR` to the calibration command to compare both
settings with a draft as well. Optionally set `--dflash-max-rows N` to
a supported verification width. When the deployment requires that draft,
`--require-draft` holds it fixed in both reasoning modes. These trials use
BF16 KV and prefill, disable server autotuning, and retain the model's built-in drafting and
coding cache policies. Compressed KV needs its own
[retrieval checks](server.md#measured-kv-choice).

Each plan runs in a fresh process in forward and reverse order. After an
eight-token warmup, each request allows 384 output tokens. A plan must
pass all [four graded repairs](evaluation.md#graded-file-repairs) in both
runs, with nominal thermal endpoints, normal pressure, zero swap-outs
and a sampled process footprint within [the measured process limit](memory-planning.md#benchmark-memory-limits).
If native passes, a replacement must save at least 3% of total repair time
in each order. The score is total client time for eight successful repairs
divided by eight. The peak is sampled process footprint. Metal allocation
is reported separately as a plan. A pass at a given capacity tests these
short tasks, without establishing retrieval accuracy at that length.

Each model and capacity gets one winning plan, up to 128 entries in
`~/.quench/coding.json` (override with `QUENCH_CODING_PROFILES`). A complete
retest where no plan qualifies clears that entry. Both commands recheck
the build, shaders, OS, GPU, memory, model and assistant files, grading
suite and current memory headroom. Without an exact `--capacity` filter,
the fastest qualifying entry at any tested context wins.
`recommend` prints the evidence and command. `optimize` prints a shell-quoted
command on stdout, or starts it with `--serve`. If no profile qualifies,
both say what changed since the fastest one, such as a new `quench-server`
or shader build, and use the default above. Neither selection nor inference requires Python.

### Reasoning defaults

The `lean` workload and `--reasoning-budget` need Quench 0.4.2 or later. The first two examples print the same launch plan.
The last one starts a server.

```sh
build/quench optimize MODEL --workload lean
build/quench optimize MODEL --workload coding --reasoning-budget auto
build/quench optimize QWEN4_MODEL --workload lean --reasoning-budget 64 --serve
```

`--reasoning-budget auto` selects these defaults for each served model,
including alternates. `--reasoning-budget coding` (0.5.0 or later) does the same,
except that Qwen3.8 27B, and other models with its template, get low effort.
That took Qwen3.8 from
[0 to 18 of 25 repairs](experiments.md#quench4-again-and-qwen38-with-low-reasoning),
but [cost it Lean proofs](experiments.md#low-reasoning-on-qwen38-for-coding-only).
With `--workload coding`, `optimize` turns `auto` into `coding`.

| Model | Effort | Reasoning token target |
| --- | --- | --- |
| Qwen4 | low | 32 |
| Qwen3.5 and Qwen3.8 27B | none if available | no limit |
| Gemma 4 | none if available | no limit |
| Muse Glimmer | low | no limit |
| Other families, including Qwen4-Exp (Qwen3.8-Flash-Next) | checkpoint default | no limit |

Only Qwen4 supports a numeric target (`1` through `1048576`). It keeps low
effort and may finish a verification block before closing reasoning.
`--reasoning-budget unlimited` restores native defaults, including for
`lean`. The other workloads leave reasoning alone unless you pass the flag.

Any explicit request effort, thinking switch or budget replaces the entire
profile. If your client always sends an effort, [send the numeric target
in the same Qwen4 request](server-api.md#thinking-options) to keep both.
The server still enforces the request's total output limit. See
[the model catalog](server-api.md#thinking-options) for the effective defaults.
The [request field `"reasoning_budget": "auto"`](server-api.md#experimental-qwen4-reasoning-budgets)
uses Qwen4's rules for routine requests. The launch flag selects a profile by model.

The [paired Lean trial](experiments.md#reasoning-defaults-for-lean) measured
first-pass proofs under short output limits. The `lean` workload only plans
the server. Use the [evaluation tools](evaluation.md#lean-proof-tasks) to
generate and check proofs.

## Qualify without a model

Stop the server and run `quench qualify --report > tiles.json`. See [coverage and report fields](hardware.md#check-metal-kernels).

## Diagnose a model

Stop Quench and other GPU workloads, connect power and use the same chat checkpoint for each comparison. Use Quench 0.3.1 or newer.

```sh
quench diagnose "$MODEL" --report > quench-report.json
```

The command refuses to start if port 8090 is in use. It runs [Metal qualification](hardware.md#check-metal-kernels), then tests a synthetic 512-token ledger with chunks 4, 5, 9 and 512. The final 2,048-token test leaves the chunk unset. Tests request up to three rounds of 128 reply tokens with BF16 context and drafting disabled. Each gets a share of the remaining eight-minute budget. Quench reduces planned_rounds if prior timing predicts an overrun. When native layout fails it caps chunk 9 at 45 seconds. Trials for 9, 512 and automatic get one round if the estimate reaches 12 seconds per round or the preceding trial failed. Only completed fixed trials with at least two rounds can inform a recommendation. A timeout marks that chunk as failed and the next trial proceeds. The report includes hardware, build, shader and model fingerprints, kernel choices, memory, thermal and swap data, first-token time and reply throughput. Only stdout is for sharing. Local progress and errors go to stderr. The JSON omits model folder names, prompts, replies and raw errors. Nothing is uploaded.

After timing, `prefill_samples` lists one-token runs on a 128-token ledger prefix with chunks 4, 5, 9 and 128. Each has ten seconds once its model has loaded, and none runs past the eight minutes. `dispatch_us` sums serialized GPU microseconds per kernel with call counts. Serialization adds overhead. Compare relative costs within a sample only. A partial sample can omit operations beyond the timestamp heap. An entry without times has a `reason` instead, which stderr shows too: `timed out`, `skipped` (its ledger trial did not finish, chunk 512 for 128), `diagnostic budget exhausted`, `no usable counters` or `generation failed`. Up to 0.3.3 loading counted toward the ten seconds, and such entries were left out.

Check `kernels.qualified`, `output_as_expected` and `matching_reply_tokens`. Exit 1 means a failure or incomplete test. Keep the JSON even then. `recommended_chunk_512` minimizes median first-token time plus the time for 127 more tokens among correct fixed-size trials. It is null without a qualifying trial. It does not change server settings. Ledger accuracy depends on the model's ability to copy text. Compare the same checkpoint across releases. Use the [server calibration](optimization-policy.md#local-calibration) to compare actual draft settings.

## Replay recorded chats

Run `quench replay FILE --cache-report` offline while the server is live.
It totals reused and uncached tokens, locates changes in the tool catalog,
messages and rendering settings, and flags large tool results repeated
within 64 messages. Tool, message and token positions start at one.
Byte offsets start at zero within decoded UTF-8 string fields.
The default hides request text. **Use `--show-diff` only in a private
terminal.** It prints up to 40 bytes of each changed string around the
first difference, escaping control and non-ASCII bytes.

New recordings include the cache source, ranges of shared tokens that
went unused, branch save points, engine reloads and pressure evictions.
The matching prefix can come from any cached conversation. The field
comparison uses adjacent requests, which may come from different clients.
A change can leave the rendered prompt identical, especially with
[`--stable-tool-context`](server-api.md#experimental-stable-tool-context). Cancelled requests may have
processed only part of the uncached suffix.

A recording holds every chat that one server run answered. `quench replay` sends them again to a new server with the same options and compares the replies token by token. Use it to find where an agent's session went another way, or to check a new Quench version, a setting or a changed prompt on the same requests.

```sh
quench serve Qwen4-35B-A3B-oQ4e-mtp --record "$HOME/quench-recordings"
quench replay "$HOME/quench-recordings/quench-20261224-101500-4242.jsonl"
```

The server names the file in its log with the first chat. `replay` prints one line per chat, for example `differs at token 41 of 300: ID 1234, now 99`, and exits with 0 when every reply is the same and 1 when one is not. Stop Quench first: `replay` loads the model itself and refuses to start while port 8090 is in use, unless you add `--force`.

- **Recordings are private.** They hold full prompts, tool results, images and replies, unencrypted, and any secret in them. Only your account can read the file. Quench doesn't upload it or remove anything from it. API keys and addresses among the server's options are left out. Delete recordings you no longer need: each chat repeats the conversation before it, so a long agent session can take hundreds of megabytes.
- **What is compared.** The IDs of the reply, a hash of the prompt's IDs, how many prompt tokens were reused, and the settings the engine ran with after tuning. Each recorded request has its sampling seed, so sampled replies can repeat too. Requests to `/v1/messages` and `/v1/responses` are saved as the chat request Quench made of them.
- **Change a setting** after `--`: `quench replay FILE -- --dflash-max-rows 16`. It replaces the recorded option of the same name. A different draft setting or chunk can change a reply without being wrong.
- **Change a prompt** by editing a copy of the file. Each `turn` line has one request.
- **`--out DIR`** keeps the recording of the replay. Otherwise it is deleted.

Chats run one after another in the order they finished. When a client left in the middle of a reply, the replay stops at the same token. It can't repeat what memory pressure, `--park-dir` or a client that left during the prompt did to the reused tokens, and it leaves out image, speech, video, embedding and Decision models. A chat whose reuse changed says so.

## Measure a model

```sh
quench bench Qwen3.5-4B-4bit
```

`bench` runs the model on prompts of 512, 2,048, 8,192 and 32,768 tokens, three times each, and prints a report to paste into an issue.

Each prompt is a made-up ledger, a request to write its last entries again and the start of that answer. The model only has to finish it, so the right reply is known beforehand. `wrong from token N` means the reply left it there. On the M5 Max, [NemoChonk](#nemochonk-copies-wrongly) does that too. Replies are 128 tokens, always the most likely token, with no draft model, so `quench serve` with a draft can be faster. First-token time covers the whole prompt. GPU memory includes the model file.

This report is from the 48 GB M5 Max on December 22, 2026. The Mac was warm and in use, which probably explains why the rounds differ so much:

```text
Quench 0.1.1 (d7351a5bc1b4) bench report
Mac: Apple M5 Max, 40 GPU cores, GPU family 10, 48 GiB memory, macOS 27.3 (26C62)
Model: mlx-community/Qwen3.5-4B-4bit (Qwen3.5, 4-bit, 3.1 GB), fingerprint 64ac27772a3f
Shaders: Metal 4.0 library, SHA-256 346958cffed6
Settings: BF16 context, no draft model, 128-token replies, median of 3 rounds

  Prompt  First token  Prompt tok/s  Reply tok/s  GPU memory  Output
     512      0.193 s         2,650        112.6    2.35 GiB  as expected
   2,048      0.806 s         2,542        112.0    2.61 GiB  as expected
   8,192      3.104 s         2,639        101.8    2.79 GiB  as expected
  32,768     14.103 s         2,324         54.7    3.54 GiB  as expected

Rounds differ by up to 34.1% (first token) and 29.5% (reply)
Thermal state: fair at the start, fair at worst
Swap: 7.4 GiB in use before, 7.3 GiB after, 0 MiB written during the run
```

**How far to trust the numbers.** A Mac slows down as it warms up, and short prompts show it most. Three such reports in a row put the first token at 0.14 to 0.19 seconds for 512 tokens, 0.73 to 0.87 for 2,048, 3.0 to 3.3 for 8,192 and 14 to 15 for 32,768. On a cool Mac, twelve rounds of 2,048 tokens without a break went from 0.54 to 0.78 seconds. To compare two Macs, use the long prompts, and let both cool first.

A length that does not fit the Mac's memory is left out, and so is one that would run past the time limit. The report says which and why. An error in one length does not stop the others, and Ctrl-C still prints the report.

The report names the chip, macOS, Quench and the model. Two reports with the same fingerprint measured the same model files. The report has no user name, computer name, serial number or file path, and Quench sends it nowhere.

| Option | Meaning |
| --- | --- |
| `--json` | Print the report as JSON, with every round |
| `--lengths N,N,...` | Up to 8 prompt lengths in tokens, 512 up to the model's maximum minus 128 (at most 1,048,448) |
| `--rounds N` | Times to run each length (3) |
| `--minutes N` | Time to spend (2). Longer prompts get fewer rounds or are left out |
| `--kv-cache bf16\|nvfp4\|q8\|k8v4` | Context precision (`nvfp4`, symmetric `q8`, or mixed `k8v4` where supported) |
| `--chunk N` | Prompt tokens per step, up to 2,048. A smaller step keeps the GPU busy for less time at once |
| `--metallib PATH` | Another build of the Metal shader library |

Stop `quench serve` and other programs that use the GPU first. Exit status is 0 when every length that ran gave the expected reply.

### NemoChonk copies wrongly

On the M5 Max it goes wrong from token 33 at 512 tokens and from token 54 at 2,048, and is right at 8,192. The same numbers on your Mac do not point to your Mac. At 512 tokens the model itself makes the mistake. The one at 2,048 comes from [rounding between experts that nearly tie](experiments.md#december-22-2026-nemochonk-copies-a-ledger-wrongly), which the CPU reference repeats when it rounds the same way.
