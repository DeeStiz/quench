# Task evaluation suite

Use [reasoning_bench.py](../tools/reasoning_bench.py) for the [71-task suite](#suites)
and [three agent workflows](#agent-workflows). Use [lean_bench.py](../tools/lean_bench.py)
for [100 Lean proof tasks](#lean-proof-tasks) or to [compare launch profiles](#compare-launch-profiles).
Both runners collect complete, non-streamed replies from a running Quench server.

Both support Qwen4, Qwen3.5 (including Qwen3.8 27B), Gemma 4 and Muse Glimmer. The
[Glimmer precision experiment](muse-glimmer-engines.md#int8-prefill-quality)
used a separate test harness for Glimmer's sampling settings and xhigh
tasks. Both precision paths passed 24 of 24 selected tasks in one pass.
The result is specific to that model, seed and task selection.

For on-disk changes use [repair_bench.py](../tools/repair_bench.py).
Its [25 graded repairs](#graded-file-repairs) support streaming and a
four-task calibration subset. See [recent scores and exclusions](benchmarks.md#completed-tasks-and-cache-reuse)
before comparing runs from different suites.

## Suites

| Suite | Tasks | Use |
| --- | ---: | --- |
| `mixed` | 5 | The original patch, trace, schedule, modular and two-turn inventory tasks. |
| `code` | 5 | The original LRU, interval, overflow, stable-sort and ring-buffer tasks. |
| `all` (alias `legacy`) | 10 | `mixed` plus `code`. This is the "strict ten-task suite" of the [service audit](archive/engine-audit.md#task-results) and the [trellis comparison](trellis.md). Its request bytes are pinned by the self-test, so old and new `--suite all` scores stay comparable. |
| `extended` | 61 | Generated tasks from [eval_tasks.py](../tools/eval_tasks.py), suite version `eval-1`. |
| `full` | 71 | `all` followed by `extended`. Use this for new baselines. |
| `agent` | 3 | Separate ordered [coding workflows](#agent-workflows), version `agent-1`. Not included in `full`. |

The extended tasks cover what an engine change can plausibly break:

| Category | Tasks | Checks |
| --- | ---: | --- |
| `arithmetic` | 6 | Six-digit products, a 40-term sum, reduced fractions, gcd/lcm, modular powers, hexadecimal. |
| `units_dates` | 6 | Date offsets and differences, weekdays, fixed UTC offsets across midnight, duration sums, binary byte units. |
| `code_trace` | 8 | Python slicing, dict counting, late-binding closures, generator `send`, `finally` ordering, bit operations; C integer promotion and a loop. |
| `structured_json` | 7 | Exact keys and types, decimal totals, grouping, unicode keys, string escaping, integers above 2^53, small decimals, filtering and sorting, required key order. |
| `tool_calls` | 8 | Scripted tool results with exact argument checks: unicode names, numeric amounts (a string "12.50" fails), backslashes and quotes, a chained lookup, three conversions (sequential or parallel), nested objects and arrays, a 160-entry result, and a prompt that must not call the offered tool. |
| `long_context` | 6 | Generated dispatch and register logs of about `--haystack-tokens` each (default 6,000): needles at 5 %, 50 % and 95 %, three needles at once, a filtered count, and last-write-wins state. |
| `long_output` | 5 | Several hundred to about 1,500 output IDs of exact text: counting, a 100-row CSV, 120 reversed words, a repeated alphabet (repetition) and a Collatz sequence. Each request allows at least 8,192 IDs. |
| `format` | 5 | One exact word, uppercase rewriting, CSV quoting, lowercase yes/no, exactly three lines. |
| `stop` | 4 | A stop string, the first of two stop strings, a non-ASCII stop string (the match must be omitted, `finish_reason` must be `stop`), and a `max_tokens` cut with effort `none` that must report `finish_reason: length` and exactly `max_tokens` completion tokens. |
| `multi_turn` | 4 | Recall across turns, a running total over four turns, list edits that depend on the previous reply, and scripted earlier turns supplied as history. Generated replies are sent back as the client would send them. |
| `effort` | 2 | `reasoning_effort: none` and `chat_template_kwargs.enable_thinking: false` must answer with zero reasoning tokens. Other tasks use the run's `--effort`. |

No answer depends on contested world knowledge. Every prompt is generated from `--gen-seed` (default 20261216) with a SHA-256 counter generator, so a seed gives the same bytes on every host and Python build. The sampling `--seed` (default 117) is separate and is sent to the server. Each task draws from its own stream, so adding a task does not change the others.

## Grading

Each task passes only when every turn passes. A turn fails on a wrong value, Markdown fences, labels or extra prose around the requested value, the wrong `finish_reason`, an unexpected or missing tool call, a tool argument with the wrong value or JSON type (true is not 1, 5.0 is not 5, "12.50" is not 12.50), an extra argument, or a usage count the task requires. Numbers expected as decimals compare by value, so 130.0 equals 130. Strings compare exactly with no unicode normalisation. Each row records the reason, for example `turn 2: expected 2107, got 2170` or `wrong call transfer: $.amount: expected number, got string`.

The tool never runs generated code or tools. Tool results are fixed fixtures.

## Running against the server

Run against an isolated server or, for a baseline of the deployed build, the live service with its consumers paused. The tool checks the active model's name and architecture and sets the family's usual top-k. Use a new output name each time, because existing files are never overwritten.

`reasoning_bench.py` sends an explicit effort (default `xhigh`) unless a task
specifies its own thinking controls. This overrides the server's
[reasoning profile](commands.md#reasoning-defaults).

```sh
python3.15 tools/reasoning_bench.py Qwen4-35B-A3B-abliterated-oQ4-mtp build/eval-low.jsonl   --port 8090 --suite full --strict-format --effort low --temperature 0 --seed 117
python3.15 tools/reasoning_bench.py Qwen4-35B-A3B-abliterated-oQ4-mtp build/eval-xhigh.jsonl   --port 8090 --suite full --strict-format --effort xhigh --temperature 0 --seed 117
```

Each run writes the JSONL rows as tasks finish and `OUTPUT.results.json` at the end (override with `--results`). The results file holds the settings, the active model record, per-category totals and every row: case, category, pass, reason, seconds, completion, reasoning, prompt and cached token counts, the prompt fingerprint and all requests and replies. The console prints one line per task and a category table. The original suites exit 1 on any miss as before. `extended`, `full` and `agent` exit 0 when every task passes, 1 for misses and 3 when a request failed (HTTP error, timeout, malformed reply). Rows with an `error` field are infrastructure failures, not wrong answers.

`--list` prints the plan without a server. At the default size the full suite sends 71 tasks in 89 requests, about 160,000 characters of new prompt text (about 40,000 tokens before templates; multi-turn and tool tasks resend their history, mostly from cache). The upper bound on output is 380,948 IDs if every request ran to its limit. Expect far less: the ten original tasks used 3,444 output IDs at low effort and 9,040 at extra high on the deployed build (13.5 s and 42.1 s). The extended tasks are short apart from the five long-output tasks (a few thousand answer IDs together), so a low-effort full run should need roughly 30,000 output IDs, about three to five minutes at the measured 215 to 255 IDs per second, and extra high about two to three times that. The first baseline run calibrates these numbers. Use `--haystack-tokens 24000` (or larger, up to the server's context) to stress long prompts. Different sizes produce different prompts and are not comparable with each other. `--only a,b` reruns selected tasks.

## Agent workflows

```sh
python3.15 tools/reasoning_bench.py MODEL build/agent.jsonl --port 8090 --suite agent --strict-format --effort low
```

Use an isolated server. These are simulated projects: the runner never edits
real files, runs a suggested test or executes model output. `agent_boundary`
requires reading a file, correcting a comparison, checking the result and
answering a follow-up from the updated state. `agent_retry` starts with a
failing test, reads the named file, edits it and checks again. `agent_audit`
follows a manifest to a report without making changes. Each step needs one
call with the right name and exact arguments, in order. Getting the calls
right but reporting a wrong answer still fails the task.

The results file's `agent` object reports successes, total wall time across
tasks, correct calls divided by attempted calls (precision) and by required
calls (recall), and the fraction of all prompt tokens reported cached.
Seconds per success include time spent on misses. A missing cache counter,
an undefined ratio or unavailable measurement is `null`, not zero. An
infrastructure error invalidates cost per success.

On macOS, optionally pass `--server-pid PID` for the isolated server on that
port. This reads `proc_pid_rusage` before and after each task. The maximum
endpoint physical footprint is not a sampled peak or Metal allocation.
Energy is the process's `ri_energy_nj` delta in joules, not system or GPU
power. The PID must be the server's, with no other clients. These three
fixtures are regression checks, not a general coding or speed ranking.

## Graded file repairs

Run the same command on each isolated, warmed chat server. Use a fresh
output path for each run. A compatible local server can take the other
side of a comparison. Its model alias and tool template can differ.

```sh
python3.15 tools/repair_bench.py MODEL build/repairs.json --port 18296 --limit 384
python3.15 tools/repair_bench.py default_model build/other.json --port 18297 --limit 384 --engine mlx-lm
python3.15 tools/repair_bench.py MODEL build/extended.json --port 18296 --limit 384 --extended --stream
```

Use `--extended` for the 25-case regression suite. It keeps the four short
tasks and adds five boundary bugs, five behavior-preserving refactors,
five coordinated multi-file repairs and six bugs that require reproducing
a failed test before editing. Four of the new cases also introduce a
conflicting edit. Only the original four participate in coding calibration.
The two suites have different digests. Use the **same grader** for both builds.

The [December 29 regression runs](experiments.md#coding-regressions-and-prompt-reuse)
used a 256-token limit on Qwen3.5 4B. Their harness also sent
`chat_template_kwargs.enable_thinking=false`. The examples above
use the server's reasoning defaults.
The separate long-history control used the four short tasks and
`--history .`. Both builds passed six extended tasks and no history
tasks. The [run summaries](../benchmarks/repair-runs-2026-12-29.csv)
include the successful case names and the thermal endpoints.

With `--stream`, each turn records client time from sending the request to
the first nonempty reasoning, content or function fragment (`first_token_s`)
and the first content or function fragment (`first_visible_s`). A server
can buffer a tool call before sending it. Role announcements and usage
events do not count. The means include only measured turns and report
sample counts. A missing finish reason or missing `[DONE]` invalidates
the request. Without streaming, both times are null.

To model a longer conversation, add `--history .` on both sides from the
same trusted Quench checkout. This includes the contents of
`src/server_queue.c`, `src/scratch_pool.c` and `src/chat_budget.c` as
earlier tool replies in **every** request to the local server. Uncommitted
edits count. Leave space for this history in the server context. Compare
matching `suite` and `prefix_sha256` values. The regular
[coding calibration](commands.md#choose-a-model-for-coding) uses short
prompts without this history.

Each task gets a fresh directory and up to twelve greedy replies. The model
reads files, replaces exact return lines, runs public examples and must
confirm the repair with `FIXED`. The grader interprets a bounded subset of
integer expressions without executing generated code. It rechecks every
input in the declared domain, including cases the model never sees.
`cartons` and `overlap` are calibration tasks. Reserve `cursor` (an edit
conflict) and `retry` (two files) to check the selected settings.

The JSON includes replies and tool results. Keep it private. Each row
records client wall time through grading, time to the first valid tool
result, token and cache counters (null if absent), first test outcome and
final success. A valid tool call can return failing tests. The summary
divides time across **all** tasks by successes. An infrastructure error
or zero successes leaves this ratio undefined. Exit 0 means all passed,
1 means a missed task and 2 means an error in a request. On macOS,
`--server-pid PID` adds endpoint footprint samples as in the agent suite.

`--effort default` omits the client override so server profiles apply.
This is the default for repairs. The same option works in
`tools/coding_bench.py` (otherwise low) and `tools/reasoning_bench.py`
(otherwise xhigh except for explicit per-task settings). Output limits
apply per request. Compare matching suite digests, limits and settings.
Use both launch orders with fresh processes, report task flips and inspect
tool traces. These tasks measure constrained edits to small Python fixtures.
Use [competitive checks](benchmarks.md#competitive-regression-checks)
for fixed-input generation and output-ID regression checks.

Run A then B, followed by B then A. Check the recorded thermal state,
pressure, swap-outs, model revision and launch options separately. Supply
the baseline first in each pair, including the reverse-order pair.

```sh
python3.15 tools/repair_compare.py build/a1.json build/b1.json build/a2.json build/b2.json
```

The comparison flags a lost pass on either pair or, when the same tasks
passed, a rise of more than 5% in total client time. It reports output
tokens separately. Add `--reference` for a different server with its own
model alias. This displays the results without applying the regression
limit. The reports alone cannot verify hardware conditions or exact ID
parity.

For two Quench builds with identical inputs, also pass `--recordings`
followed by the four private JSONL files from `--record` in the same
A1 B1 A2 B2 order. Use one fresh recording per run, optionally starting
with a single eight-token warmup without tools. The comparison checks
turn counts, token counts and finish reasons against the reports. It
flags the first differing prompt hash, output ID sequence or finish
reason in each pair, even if the same repairs passed. Turn numbers
start at one after warmup. Keep recordings on the benchmark host.

## Comparing two builds

```sh
python3.15 tools/reasoning_compare.py build/eval-low-before.results.json build/eval-low-after.results.json
```

The compare tool also reads JSONL rows, including runs made before this change. Tasks pair by name and effort. It prints per-category pass counts, the tasks that flipped in each direction with the failing reason, the exact two-sided McNemar p-value (a binomial test on the discordant pairs), tasks whose verdict held while the reply changed, and tasks it excluded: missing on one side, an infrastructure error, a changed prompt fingerprint (different `--gen-seed`, `--haystack-tokens` or suite version), or a first request that differs in anything but the model name (for example `--strict-format`, `--seed`, `--temperature` or `--limit`).

How much a difference means:

- At temperature 0, repeat each build to check that it reproduces its replies before attributing a flip to a change. Repeats on the same tasks do not increase the number of independent tasks.
- With p < 0.05 two-sided, the smallest detectable difference is six flips in one direction and none in the other (p = 0.031; five give 0.0625). With more discordant pairs the required split widens: 8 to 1 of 9, 9 to 1 of 10, 10 to 2 of 12, 15 to 5 of 20, 21 to 9 of 30. On the 71-task suite, six one-way flips are 8.5 % of the tasks, the minimum detectable difference for a clean change.
- Read the small category totals descriptively. Testing many categories increases the chance of a false positive.
- Compare each effort separately. Never pool efforts or seeds: the same template at another seed or effort is not an independent task.
- The list of tasks with the same verdict and a different reply is the more sensitive signal for an engine change that should be exact. Any entry there means the generated text changed. Follow it with an output-ID A/B (see [benchmark acceptance](benchmarks.md)).
- The pass rate of a single run has a wide interval. At 70 % of 71 tasks the 95 % binomial interval spans about ±11 percentage points, so compare paired runs rather than a pass rate against an older number.

## What it cannot show

- General answer quality, coding ability or knowledge. The tasks are small, synthetic and English.
- Sampled behaviour. Runs at temperature 0 measure one greedy path per task. A sampled comparison needs repeated seeds per task and a different test.
- Speed. Times are recorded for context only and include thermal and cache state. Use the benchmark tools.
- Tokenisation or template details below the reply text. Use the parity and chat tests.
- Discrimination before calibration. Tasks that every build passes or every build fails add no discordant pairs. The first baseline shows which tasks sit near the model's limit. Grow or resize tasks rather than reading meaning into a zero.

## Self-test

`make reasoning-bench-test` (part of `make portable-test`) needs no server or GPU. It checks that:

- The original ten tasks send the same request bytes as before this suite grew, at three efforts with and without `--strict-format`. It also recomputes their expected answers: it runs the trace snippet, simulates the LRU, intervals and ring buffer, searches every two-worker schedule exhaustively and tests the overflow options on 8-bit arithmetic.
- Every extended answer and every expected tool argument can be recomputed from the prompt text by a second route: Julian day numbers instead of `datetime`, Zeller's congruence, the `csv` module, compiling the C snippets with `cc` when available, and parsing the generated logs.
- Each task's canned good transcript passes, including parallel tool calls. Each task also fails at least three bad transcripts: a wrong value, the right value fenced or labelled (or a kept stop string), the wrong `finish_reason`, wrong, retyped or extra tool arguments, skipped calls, a wrong earlier turn, and reasoning or overshooting token counts where the task checks usage.
- Prompts match a pinned digest, also in fresh processes with different `PYTHONHASHSEED`. Another generation seed changes them, and the haystack size changes only the long-context tasks.
- The McNemar p-values match brute-force enumeration, and the compare report handles flips, changed replies, missing tasks, changed prompts and errors.
- The full CLI runs against an in-process fake server on an ephemeral loopback port, with one all-correct server and one that answers seven tasks wrongly.

The same target checks the repair fixtures, their grader and `tools/repair_compare.py` with scripted replies, and the plan selection and profile storage of `tools/calibrate_coding.py`.

To change a task, edit its builder and verifier, bump `SUITE_VERSION` and update the pinned digest in the test. The compare tool excludes tasks whose fingerprint changed.

## Glimmer answer choices

[glimmer_choices.py](../tools/glimmer_choices.py) scores the 299
validation questions in the Challenge split of [AI2's ARC science
dataset](https://huggingface.co/datasets/allenai/ai2_arc)
([Clark et al.](https://arxiv.org/abs/1803.05457)). Use the local
file `ARC-Challenge/validation-00000-of-00001.parquet` from revision
`210d026faf9955653af8916fad021475a3f00453`. The tool checks the file,
the order of the questions and every token ID. Keep the questions
and any scores by item outside the repository.

Each question uses the original choice order. Relabel the options A–E,
including when the original labels are numbers. Join the question,
one line per option in the form `A. choice` and the words
`The correct answer is` with newlines. Start with BOS (200000).
No examples or chat template. Read the logits of the single tokens
` A`, ` B`, ` C`, ` D` and ` E`. Take the highest among the three to
five available answers. When scores tie, take the earliest and count
the tie. The hash covers all 299 zero-based choices in order, one
byte per answer. A gain means the reference was wrong and the
candidate was right. A loss means the reverse.

This custom test measures the model's next-token preference. The chat
[tool tasks](#suites) measure completed responses. Other ARC protocols
can give different results, for example when scoring the full text of
each option. A model can have seen a public question during training.

### Running the comparison

Build `all build/stages.metallib build/stream_cli build/tokenizer_cli`.
Set `PY` to a Python environment with DuckDB (tested with 2.0.1).
The CPU reference also uses MLX and NumPy as in the
[conversion guide](quench4.md). Set `VALIDATION` to the parquet file,
`BF16` to the original Glimmer release and `MODEL` to one compressed
checkpoint. Use new output names and run `dry` on every model first.

```sh
make muse-glimmer-choices-test
make muse-glimmer-reference-test muse-glimmer-batch-test AFFINE_PYTHON="$PY"
"$PY" tools/glimmer_choices.py dry "$VALIDATION" "$MODEL"
export VECLIB_MAXIMUM_THREADS=1
"$PY" tools/glimmer_choices.py cpu "$VALIDATION" "$BF16" --save build/reference.json
```

Use `build-local` for Apple CPU commands on a routed Mac. The
[CPU batcher](../tools/glimmer_batch.py) reads one layer at a time
and applies it to groups of at most 576 tokens with FP32 math.
Positions restart at zero and attention cannot cross questions.
It reads only the five required rows of the output head.

Follow the [GPU coordination instructions](../AGENTS.md#quench-working-guide)
before running the next command inside an exclusive window. The Metal
path uses a fresh process per model, capacity 8,192, chunk 512,
BF16 prefill and KV, plain decoding and no reuse, copies or parking.
For each question, save the complete BF16 logit row temporarily, read
the five entries, then discard the row. Ignore the sampled token.

```sh
"$PY" tools/glimmer_choices.py metal "$VALIDATION" "$MODEL" \
    --against build/reference.json --save build/candidate.json
```

## Lean proof tasks

[lean_bench.py](../tools/lean_bench.py) runs a separate suite of 100 Lean 4
tasks. Lean checks each proposed proof against the original statement. A
different proof can pass. The existing `full` and `agent` suites keep their
original requests and scores. The M5 Max reports cover two different comparisons,
[one retry with feedback](experiments.md#lean-proofs-with-one-retry) and
[first attempts with different server defaults](experiments.md#reasoning-defaults-for-lean).

[The manifest](../tools/lean_tasks.json) pins line ranges and SHA-256 hashes
in 28 files from [constantterm/gln at 9924a353](https://github.com/constantterm/gln/tree/9924a353b78b2920c20fdf585ae0e302d6206451/ForMathlib)
([Apache 2.0](https://github.com/constantterm/gln/blob/9924a353b78b2920c20fdf585ae0e302d6206451/LICENSE)).
The generated corpus contains adapted excerpts. Keep it local. The generator
replaces imports with Mathlib, converts term proofs to tactics where needed
and removes the answer. Only the prompt goes to the model. No task includes
its own exact reference answer. These are public sources, so earlier exposure
during training is possible.

| Task group | Count | What the model sees |
| --- | ---: | --- |
| easy | 40 | A short theorem or final step |
| intermediate | 30 | A proof requiring more steps or library knowledge |
| repair | 20 | A broken ending and the surrounding declarations |
| long_context | 10 | A target following several thousand characters of dependencies |

The difficulty labels describe the selection. The long cases exercise real
source dependencies and do not measure the maximum context length of a model.

### Prepare and validate

Use Lean 4.34.1 and the Mathlib commit pinned by GLN. With the toolchain on
PATH, a clean checkout of Quench and Git, prepare the compiled imports once.
The checker needs a native Lean executable and absolute paths to compiled
libraries. The commands below use a POSIX shell.

```sh
mkdir -p build/lean
git clone --filter=blob:none https://github.com/leanprover-community/mathlib4.git build/lean/mathlib
git -C build/lean/mathlib checkout --detach d13f23b723b8a846827a245b89c10fc7d3f11612
(cd build/lean/mathlib && lake exe cache get)
LEAN="$(cd build/lean/mathlib && lean --print-prefix)/bin/lean"
LEAN_PATH=$(printf '%s:' "$PWD"/build/lean/mathlib/.lake/packages/*/.lake/build/lib/lean "$PWD"/build/lean/mathlib/.lake/build/lib/lean)
export LEAN_PATH="${LEAN_PATH%:}"
python3.15 tools/lean_corpus.py build/lean/tasks.json --download
python3.15 tools/lean_check.py build/lean/tasks.json --lean "$LEAN" --timeout 240
```

For offline preparation use `--source PATH/TO/ForMathlib` instead of
`--download`. Require all 100 references to pass and all 20 broken repairs to
fail before measuring. Trust only the pinned inputs, compiled imports and
checker. A task file includes executable Lean code. Never use a model's reply
as a task file, library path or command line.

[lean_check.py](../tools/lean_check.py) shares imports within a batch and
starts each proof in a fresh environment. A quoted tactic block can fill
only the hole. The checker requires the target theorem to exist and limits
its transitive axioms to `propext`, `Quot.sound` and `Classical.choice`.
It restricts syntax, including quoted strings and native evaluation, so it can
reject some otherwise valid proofs. It runs Lean with one worker in a macOS
sandbox or Linux Bubblewrap. Missing isolation, failed processes, timeouts and
incomplete verdicts invalidate the run. The offline fixtures in `make lean-bench-test`
also run in `make portable-test`. They need no model, Lean installation or Mathlib.
Set `QUENCH_TEST_LEAN` to the native executable to include a sandbox test.

### Generate, check and retry

Use an isolated server with one active model. Follow the [GPU window
instructions](../AGENTS.md#quench-working-guide) before starting the server.
Set the checkpoint path to your local copy. Use a fresh private folder for each
run and redirect both server streams to the same log. In a second shell with
the same environment, run the client while that server owns the window.

```sh
model=Qwen3.8-27B-4bit
run="$PWD/build/lean/plain"
mkdir -m 700 "$run"
build/quench-server "$HOME/.quench/models/$model" --model-name "$model" --port 18659 --capacity 16384 --chunk 2048 \
  --no-autotune --park 0 --keep-warm 0 --record "$run/record" >"$run/server.log" 2>&1
```

```sh
model=Qwen3.8-27B-4bit
run="$PWD/build/lean/plain"
python3.15 tools/lean_bench.py build/lean/tasks.json "$run/raw.jsonl" \
  --mode generate --model "$model" --port 18659 --max-tokens 96 --effort none \
  --record-dir "$run/record" --server-log "$run/server.log"
```

The server recording supplies output IDs and prompt hashes. The log supplies
draft counts and the server's time to first token. On macOS add
`--server-pid PID` to sample process footprint at each request boundary.
This sampler can miss peaks during a request. For mandatory thinking
models select a supported effort and allow enough output tokens. To smoke
test a subset use `--ids easy-01,repair-01`. Stop the isolated server before
offline grading. No server or weights are needed for this step.

```sh
python3.15 tools/lean_bench.py build/lean/tasks.json "$run/graded.jsonl" \
  --mode grade --input "$run/raw.jsonl" --lean "$LEAN" --check-timeout 240
```

If an exclusive window ends mid-run, keep the complete JSONL lines. Start
the same model in another window with a new recording directory, log and
output. Repeat the original `generate` or `retry` command, adding
`--resume PATH/TO/partial.jsonl`. Both runs need `--record-dir`. A retry still
needs its original graded `--input`. Resumes and retries must retain the
server's effort and budget defaults. The tool verifies the ordered prefix
and preserves the original attempts and times. Grade only the complete
result. Report the restart because it drops the live prefix cache. A split run cannot qualify a setting.

When comparing many runs, [lean_grade.py](../tools/lean_grade.py) can grade
them in one process. It validates each run against the same task file. It
checks each distinct combination of task, response and finish reason once,
without reusing a proof across tasks. It divides that check's elapsed time
among the identical answers and records the count in `checker_copies`. It
writes a fresh `pooled.jsonl` beside each input by default. Use
`--output-name` to choose another filename. A shared verdict does not
count as an independent generation.

```sh
python3.15 tools/lean_grade.py build/lean/tasks.json \
  build/lean/a/raw.jsonl build/lean/b/raw.jsonl --lean "$LEAN"
```

For a second attempt, start a fresh server with the same settings. Run
`--mode retry --input "$run/graded.jsonl"` with the model and port and a new
output path. Give it the new recording and log paths. It reuses the original
request settings and adds the failed attempt and diagnostic. Grade that
output offline as above. Alternatively, `--mode live --attempts 2` checks both
rounds in one session. Truncated and empty answers fail. An infrastructure
failure exits 3. Never compare partial batches. Treat local JSONL files as
private because they contain responses and diagnostics.

### Compare launch profiles

For a Qwen4 comparison, use a name from `build/quench list` and print both
plans from the same [source build](../README.md#build-from-source).

```sh
model=Qwen4-35B-A3B-abliterated-oQ4-mtp
build/quench optimize "$model" --workload coding --capacity 16384 --port 18659
build/quench optimize "$model" --workload lean   --capacity 16384 --port 18659
```

Check that the plans select the same draft. Follow the [isolated server
procedure](#generate-check-and-retry) with the printed commands in order
`a1` (coding), `b1` (lean), `b2` (lean), `a2` (coding). Use a fresh folder
under `build/lean/` for each tag. Append the same `--model-name`, `--chunk`,
`--no-autotune`, `--park` and `--keep-warm` options as above and point
`--record` and the server log at that run's folder.

In the client shell, change the folder for each run. **Omit both `--effort`
and `--reasoning-budget`** because either field would override the
[launch profile](commands.md#reasoning-defaults).

```sh
run="$PWD/build/lean/a1"
python3.15 tools/lean_bench.py build/lean/tasks.json "$run/raw.jsonl" \
  --mode generate --model Qwen4-35B-A3B-abliterated-oQ4-mtp --port 18659 --max-tokens 96 \
  --record-dir "$run/record" --server-log "$run/server.log"
```

Stop each server before starting the next. Grade and compare offline.
Pass the baseline first in each pair, even for the reversed launch order.

```sh
root=build/lean
python3.15 tools/lean_grade.py "$root/tasks.json" \
  "$root/a1/raw.jsonl" "$root/b1/raw.jsonl" "$root/b2/raw.jsonl" "$root/a2/raw.jsonl" --lean "$LEAN"
python3.15 tools/lean_compare.py "$root/a1/pooled.jsonl" "$root/b1/pooled.jsonl" \
  --repeat "$root/a2/pooled.jsonl" "$root/b2/pooled.jsonl" \
  --vary default_effort --vary default_budget
```

Declare only defaults that changed. In the [recorded comparison](experiments.md#repeating-the-optimizer-comparison)
Qwen3.8 and Glimmer needed only `--vary default_effort`. Gemma 4 kept the
same defaults, so its comparison used `--exact` without `--vary`.

For a separate **request-level** test, `lean_bench.py` accepts a positive
Qwen4 budget below `--max-tokens`. The [earlier Qwen4 trial](experiments.md#paired-trials)
used `--effort low --reasoning-budget 32 --max-tokens 96`. These request
fields are named `reasoning_effort` and `reasoning_budget` in comparisons.
The target is soft. Check reported reasoning tokens because the server can
finish a verification block before closing reasoning.

### Compare and choose a setting

Run the same ordered tasks in fresh processes, first A then B, then B then A.
Use identical model, sampling and output limits except for the declared
change. Keep checkpoint hashes, launch arguments, thermal state, swap, time
to load and engine revision with each run. The tool can check recorded
settings only. For example, to compare two KV formats use

```sh
python3.15 tools/lean_compare.py a1.jsonl b1.jsonl --repeat a2.jsonl b2.jsonl --vary kv_cache
```

Each input is a graded JSONL. Declare each changed setting with
`--vary`. The list must match the differences in the request and the
effective settings recorded by the server, including the fingerprint, KV
format, prefill and draft parameters. Unsupported efforts are rejected.
The recommendation requires recordings from distinct generations in
alternating order. Run on one host with a stable clock. Add `--exact` when
neither the rendered prompt nor any output ID may change. Missing or changed
prompt hashes or incomplete or different ID lists then exit 1. A different
precision may change IDs even when Lean accepts
both proofs. The paired results include gains, losses, a two-sided exact
McNemar test, tokens and seconds per success including failed attempts.
`seconds_per_success` includes both request and checker time. The latter
includes the shared import cost divided among checked attempts.

[lean_compare.py](../tools/lean_compare.py) also evaluates a choice for the
whole sample and each group. A deterministic hash of the GLN file holds out
roughly a third of the sources. To select the candidate, both calibration and
held-out sources need at least three tasks and a baseline success, no lost
solutions, no lower first-pass count and at least 5% lower **request time per
success** in each run. Grading time is excluded from this decision. The
recommendation applies only to this workload and these settings. A single run
cannot select a candidate. It never rewrites the server configuration.
