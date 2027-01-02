# Reference performance and acceptance

For task completion, see [chat and agent evaluation](evaluation.md#suites)
or [Lean proofs](evaluation.md#lean-proof-tasks). The
[optimizer comparison](experiments.md#reasoning-defaults-for-lean) measures
how a reasoning profile affects accepted proofs, token use and HTTP time.
The same request can produce a different reply length under each profile.
Use the [engine checks](#how-to-claim-a-result) for throughput claims.

## Recent results

December 28–31, 2026 on a 48 GiB M5 Max. The [README tables](../README.md#measured-performance)
list rates by workload and build. The [trial files](#reading-the-trial-data)
include runs excluded from timing. Use each report's baseline. These tests
span several builds and do not constitute a rerun of every model on one revision.

For the December 31 prototypes, which are not in 0.5.0, see the [separate trial record](performance-trials.md).
Its comparisons use the same Mac and baseline. They cover fixed input
and output checks, with no new score for task completion.

### Prompt and decode measurements

| Test | Observation | What the comparison covers |
| --- | --- | --- |
| [Qwen4 35B-A3B oQ4](experiments.md#qwen4-parallel-expert-down-in-default-mtp), December 28, automatic MTP | Non-copy decode rose from 218.50 to 219.93 IDs/s. Mean process time fell from 1,589 to 1,575 ms. | All 8,878 paired IDs matched. The separate HTTP check repeated two wrong JSON shapes on both builds. |
| [Qwen4 oQ4 with 8-bit prompts](experiments.md#after-the-8-bit-kernels), 60,433 prompt tokens | First token after 7.99 s on average, and after 6.81 s in Splash 1.9.3. | Four prompts per engine, each after 40 s of rest, in mirrored order. Every answer was right. 8-bit prompts are [off by default](int8-prefill.md#qwen4s-accuracy). BF16 took [12.43 and 14.02 s](int8-prefill.md#qwen4) in an earlier, warmer test. |
| [Qwen3.8 27B 4-bit](experiments.md#gateddeltanet-8-row-prefill-parallel-ple-copy-and-dropped-prefill-trials), 2,048 prompt tokens | Median first token fell from 2.4276 to 2.2857 s. Peak footprint was 15.08 GiB. | Three fresh processes per build, tuning off. All eight output IDs matched across six launches. |
| [NemoChonk KS33mg](experiments.md#matrix-unit-indexed-sparse-attention-and-fp8-indexer-scoring), 3,072 prompt tokens, 16 GiB expert budget | First token took 3.4118 and 3.3298 s. Decode measured 55.42 and 55.92 tokens/s. | **Different outputs.** The fourth of 16 IDs changed in both orders. The 12.70× result measures one sparse attention kernel at a different shape. |
| [Gemma 4 E2B MLX](experiments.md#short-verification-blocks-on-mlx-4-bit-weights), assistant and copies | Two-row verification fell from about 7.3 to 4.6 ms. Greedy decode moved from 285.7–286.7 to 289.8–290.2 tokens/s. | Five prompts, 96 IDs each. All 30 replies matched per process across greedy and sampled modes. The [parallel embedding copy](google-models.md#e2b-and-e4b) is a separate CPU test. |
| [Plain MLX controls](experiments.md#short-verification-blocks-on-mlx-4-bit-weights), 1,024-token rename | Qwen3 0.6B, Qwen3.5 4B and Gemma 4 E2B wrote 607.8, 187.1 and 250.7 tokens/s on the candidate. | Warm medians, no drafts, 95 timed IDs after the first. Both native builds matched. Only E2B matched mlx-lm for all 96 IDs. |
| [Qwen4-Exp](qwen4.md#qwen4-exp-qwen38-flash-next), BF16 selected attention | At 2,048 rows starting at 4,096, GPU time went from 34.686 to 3.851 ms. | Synthetic kernel inputs. Real-checkpoint latency and parity remain open. |

For draft selection, compare [all five Gemma GGUF sizes and four MLX sizes](experiments.md#gemma-4s-own-draft-models),
[Inkling-2 DSpark](experiments.md#inkling-2-companions-dspark-drafts-and-images),
[NemoChonk copies and MTP](experiments.md#mtp-drafts-from-nemochonks-own-head)
and [Dory2.0 copies](dory2.md#results) within each prompt set.
See also [packed Q5 accuracy](experiments.md#packed-q5-projections),
[expert retention on recorded routes](experiments.md#which-experts-to-keep-in-memory)
and [KV block selection on Llama 3.1](experiments.md#december-29-2026-old-kv-blocks-and-3-bit-kv-on-llama-31-8b).

### Completed tasks and cache reuse

| Workload | Result | Limits |
| --- | --- | --- |
| [Three larger models, 25 repairs](experiments.md#graded-repairs-on-larger-models) | Glimmer Quench4 passed 25/25 twice, in 114 s on an idle Mac. Qwen4 oQ4 passed 20/25 twice. Qwen3.8 27B 4-bit passed 0/25 without reasoning and 18/25 at low. | 1,024 output tokens per request. The 114 s is one run that began at nominal thermal state and ended at fair. The other times don't support a speed claim. No valid score from another engine. |
| [Qwen3.5 4B, 25 repairs](experiments.md#coding-regressions-and-prompt-reuse) | Both builds passed 6/25 with 11,758 output tokens each. Client time per success was 8.73 and 8.74 s. | All 185 turns matched. Only one pair stayed cool. With long history both passed 0/4, so time per success is undefined. |
| [Qwen3.8 27B IQ3_S, four repairs](experiments.md#four-gguf-repairs) | Quench, llama.cpp and Splash solved the same 3/4, each generating 1,439 tokens. | Different draft settings and warm runs rule out a speed ranking. |
| [Glimmer Quench4 with assistant](experiments.md#local-coding-calibration) | Native xhigh passed 2/4 at 10.62 s per success. Low passed 4/4 at 3.92 s per success. | Repeated in reverse order. This four-task calibration applies to that setup at 32,768 positions. |
| [Qwen4 8-bit prompts, 25 repairs](experiments.md#qwen4-graded-repairs-with-8-bit-prompts) | 8-bit passed 22/25 twice against 20/25 twice in BF16, with four tasks gained and two lost. | Same build `a6b1dcb0`; each precision repeated its replies exactly. Thermal state differed, so no speed claim. |
| [Qwen4 file selection](experiments.md#qwen4-file-selection) | With the reminder, steps and unlimited both chose 12/12 files correctly. Without it, unrestricted reasoning chose 5/12. | The prompts informed the wording. The unrestricted control also passed all 16 independent probes. |
| [Stable tool context](experiments.md#file-reads-with-a-changing-catalog) | Uncached tokens fell from 28,744 to 6,055. Four reads took 4.84–5.02 s with the baseline and 1.10 s with the option. | Two orders, correct answers throughout. Sorting and read compaction were tested together. The option changes the prompt. |
| [Qwen4 pause and resume](experiments.md#reusing-a-paused-prompt) | Reuse rose from 0 to 512 prompt IDs. Paused state grew from 73 to 135 MiB. | One latency observation per build. Other adapters and sliding-cache retries are in the report. |
| [Lean first attempts](experiments.md#reasoning-defaults-for-lean) | Coding → Lean defaults gave Qwen4 1 → 22 of 100, Qwen3.8 0 → 2 of 8, Glimmer 0 → 1 of 4 and Gemma 0 → 0 of 20. | Different task counts. Keep [feedback retries](experiments.md#lean-proofs-with-one-retry) separate. |

[Community M1 Max results](hardware.md#m1-max-reports) include 0.4.2 on a
24-core Mac and a [comparison of 0.5.0 and a 0.5.1 source build](experiments.md#051-on-an-m1-max)
on a 32-core Mac. Both have 64 GiB. The [128 GiB planning check](experiments.md#simulated-capacity)
used simulated hardware. It supplies no M2 Ultra timing.

## Comparing two Quench builds

Use [stream_compare.py](../tools/stream_compare.py) to check a change to
plain greedy decoding. Build `build/stream_cli` and the Metal libraries
in each checkout. Keep the earlier checkout at a fixed commit. Give both
builds the same directory of model weights and a JSON object mapping names
to nonempty prompt ID arrays, for example `{"short":[1,2,3],"repeat":[1,2,3]}`.
Use the model's own tokenizer and save the rendered IDs alongside the result.

```sh
before=../baseline/build
set -- tools/stream_compare.py "$model" "$before" ids.json results.jsonl \
  --capacity 65536 --kv-cache q8 --tokens 64
python3.15 "$@" --dry-run
# Once the exclusive benchmark window is approved and consumers are paused
quench-build benchmark --consumers-paused -- python3.15 "$@"
```

The default gives four fresh processes in the order before, after, after,
before. Each opens the engine once, runs every case in file order with prefix
reuse off and closes it. Expert slots can stay warm between requests in a
process. Set `--expert-gib` explicitly to compare SSD budgets. The driver
pins the executables, libraries, checkpoint metadata, input digest and
hardware. Record both source commits too. Compare the JSONL rows only after
the command succeeds and the [server recovers](server.md).

- Compare `first_id_s` and `(generated - 1) / decode_s` separately. Whole
  process wall time includes model open, result transfer, measurement and
  teardown. CPU seconds are user plus system time for the child process.
- Each request reports Metal bytes, lifetime peak physical footprint and
  process wired bytes. Wired bytes include CPU pages. GPU-only wired
  memory is unavailable here. Disk read and write deltas are process
  counters. The two `experts` arrays give uses, reads and observed wait in
  seconds for the prompt and reply.
- The driver rejects output ID or final score differences, incomplete
  requests, heat, memory pressure and swap-outs. A failed or interrupted
  run can leave a partial log. Use a fresh output path on every attempt.
- For a second check use `--trace-scores` with a new output path. The driver
  hashes the full BF16 vocabulary row behind each output ID and deletes the
  temporary rows. Each request needs two bytes per vocabulary entry per
  generated ID on disk. Keep these instrumented runs out of timing results.
  Adapters must expose a score row for each ID. For drafting or multi-turn
  quality use the [task evaluations](evaluation.md) as well.

## Qwen4 long tool request

The Qwen4 target is 12.0 seconds to the first correct tool delta on oQ4 with a loaded model and a cold 64K prefix-cache miss on the 48 GiB M5 Max. Compare at matched precision and record peak memory. Measure decode latency, process start to first token, and [oQ6 context headroom](qwen4.md#what-oq6-could-fit-on-48-gib) separately as those paths become available.

**December 14, matched precision.** [Quench and oMLX 0.8.6rc2](archive/engine-audit.md#final-build) used the same checkpoint, BF16 KV, DFlash2 and all 65,536 input IDs. The cold medians were 11.4574 and 12.7591 s. A separate diagnostic matched the 28 output IDs. The [service request](archive/engine-audit.md#service-workload) uses 65,532 IDs because its tool schema omits an empty description.

**Earlier December 13 result.** [Narrow MPP projections](archive/adapter-qualification.md#narrow-mpp-projections) improved first-ID time in 29 of 32 short-prompt pairs. On the cooled 65,536-ID server test, the medians were 11.9294 s before and 11.8938 s after. All four candidate runs met the target. The small median difference leaves the long-prompt effect uncertain.

**Earlier December 13 result.** [Sparse index selection](archive/adapter-qualification.md#sparse-index-selection) met the cold target in four of four cooled trials. The prior build also passed all four. Medians were 11.8682 s and 11.8937 s respectively. Both won two pairs, so this result establishes the target latency on these runs without establishing a reliable end-to-end gain.

**Earlier December 13 result.** [Narrow NVFP4 accumulators](archive/adapter-qualification.md#narrow-nvfp4-attention-accumulators) reduced the cooled cold median from 12.2524 to 12.0009 s over four pairs. Two of four runs beat 12 s. All 16 cold and warm calls were correct. The median in that series missed the target by 0.9 ms.

**Earlier December 13 result.** [Narrow Q4 expert tiles](archive/adapter-qualification.md#narrow-q4-expert-tiles) reduced the cooled cold median from 12.600 to 12.230 s over three pairs. Every call was correct.

**December 11 follow-up.** The [native KV comparison](archive/adapter-qualification.md#cold-tool-retrieval) returned the right call on all eight requests. The best cold result in that comparison was 14.003 s. [Later cooled pairs](archive/adapter-qualification.md#qwen4-prefill-and-tool-latency) reached a 13.083 s cold median. Different thermals prevent attributing the change from the earlier runs to code.

**Earlier December 11 result.** The [native DFlash2 and NVFP4 runs](archive/dflash-performance.md#65536-token-tool-request) returned the correct call in 20.330 and 22.004 seconds cold, missing the target. Exact warm retries took 0.206 and 0.214 seconds. One cold run saw host swapouts. The [earlier oMLX request](archive/prefill-request-timing.md) used different cache precision. Use the [December 14 comparison](archive/engine-audit.md#final-build) for matched precision.

The December 7 [stage gate](archive/kernel-gate-run.md) and [loading tests](archive/speed-experiments.md#full-backbone-read-only-mapping) are historical. See [current status](current-status.md) for whole-request evidence. For GPU measurements follow the [working guide](../AGENTS.md).

Native output is judged for accuracy against pinned oMLX with `tools/check_accuracy.py`: logits (KL, largest difference, greedy picks) and one-row layer errors must stay within oMLX's own variation across chunk sizes, and greedy disagreements must be near-ties. Bit-for-bit parity is required only between the C engine and the Python test reference in `tests/reference/`. Separate runs measure end-to-end speed with boundary collection disabled. Use the same pinned prompt IDs for native and oMLX tool runs. [Fixed-token numerical and performance checks](fixed-token-generation.md) · [Ordinary 64K request](archive/prefill-request-timing.md)

The [latency experiments](archive/adapter-qualification.md#latency-experiments) compare against `381d7b0`. Report model load separately from chat latency. For music, time the whole pipeline as well as the individual stages and compare the latent and waveform on identical codes.

The [Qwen4 prefill comparison](archive/adapter-qualification.md#combined-prefill-checks) records both a fixed cooldown and a repeat with a thermal check before every launch. Host paging varied even with nominal starts. Compare within pairs and inspect the swap counters.

The [trellis comparison](trellis.md) holds the native engine, prompt IDs and drafting policy fixed across three Qwen4 checkpoints. It measures the cost of changing models. Quantizer quality against BF16 needs a common source model.

## Glimmer on OpenCode

Use the [sampled replay checks](muse-glimmer.md#comparing-sampled-runs)
for changes that should preserve token choices. Compare prompt hashes,
recorded paths, every target draw before feedback and every reused
length. Count the first ID of each turn in its prompt interval. Report
decode separately and keep the CLI clock for a fresh tool-driven run.
The [engine comparison](muse-glimmer-engines.md) separates those clocks.

A sampler that consumes different random draws or a new activation
precision needs its own quality evidence. Compare free generation on
matched prompts, report lengths and grade the completed tasks. A forced
path can measure divergence, even when it cannot predict how much work
a live answer will do.

## Glimmer answer choices and tools

The [choices](evaluation.md#glimmer-answer-choices) were scored with
the same local [weight files](../benchmarks/glimmer-quench4-models-2026-12-27.csv)
as the [Quench4 comparison](#glimmer-30b-quantization-check). The runtime on
`6eb7f919103c` matches `f612bb74f3fe`. Both builds used the same
Metal library. The Apple MLX CPU reference used FP32 with the BF16
release. For the local run, keep batches in order as each layer
runs, saving the FP32 hidden states after layers 2, 15, 28 and 40
(counting from one) so that other work can run between passes.
Compare questions 1 and 239 independently with the full vocabulary
using the [single-sequence reference](../tools/muse_glimmer_reference.py).
With Quench, run all 299 questions in a single fresh process per file.
First use native INT4, then Qn4, oQ4e, the compact trial and IQ3_S.
Use one GPU window. These are accuracy runs. The process timings
include loading, reading and scoring the responses.

For the [scores](../benchmarks/glimmer-choices-scores-2026-12-27.csv),
count matches to BF16 (`same`) and questions newly right or newly
wrong (`gained` and `lost`). The `paired_p` column is the exact
two-sided binomial test of equal gains and losses, counting only
changes in correctness. The `fractional` column replaces the tie
rule with one point divided among the answers tied for first.
The `clear` subset has a BF16 margin over the runner-up greater than
0.5 logits. Count all changed choices there in `changed_clear`.
For each question, normalize the scores over the available letters
only. Average the negative log probability of the answer and the KL
divergence from BF16 using natural logs (`label_nll` and `label_kl`).
The [process times](../benchmarks/glimmer-choices-times-2026-12-27.csv)
include startup, shutdown and host work. Use them only to estimate the cost of running the checks.

For the tool checks, run the `eval-1` tasks in the `tool_calls` category
through [the evaluator](../tools/reasoning_bench.py) in suite order.
Use `--suite extended --strict-format --gen-seed 20261216 --seed 117
--temperature 0 --limit 192 --effort low`. Use the names in the
[tool results](../benchmarks/glimmer-choices-tools-2026-12-27.csv)
in `--only`, separated by commas. The limit applies to each request.
The evaluator compares the names and parsed arguments and sends
back only predefined results. It checks the final answer and the
finish reason as well. Run a fresh server with Meta's INT4 assistant
at 16 rows, chunk 512, BF16 KV, capacity 8,192, `--strict-model
--no-reuse --no-autotune --keep-warm 0`. Start with Qn4, then native
INT4, oQ4e, the compact trial and IQ3_S. Check the output token
counts against a local [recording](commands.md#replay-recorded-chats).
The `output_sha256` column hashes the ordered list of output ID lists for
that task with SHA-256 over the default Python JSON serialization.

## Glimmer 30B quantization check

The [Quench4 experiment](experiments.md#glimmer-30b-quench4) used the
Quench engine at `f612bb74f3fe`, macOS 27.3 and a 48 GiB M5 Max.
Run `make all build/stages.metallib build/tokenizer_cli build/chat_cli
build/stream_cli`. Check the [conversion](quench4.md) on the CPU.
Use an exclusive benchmark window for the GPU trials. Load one
target at a time.

Use the native INT4, oQ4e and IQ3_S files in the
[model guide](muse-glimmer.md), the compact trial and Qn4. Pin the
local inputs by SHA-256. For each directory, hash the sorted JSON
object mapping basenames to SHA-256 hex strings with Python's
`json.dumps(..., sort_keys=True)`. Include only the safetensors or
GGUF weight files in each checkpoint.

1. For a numerical check, tokenize the
   [scoring text](../benchmarks/glimmer-heldout.txt) after stripping the
   ends. Use `tokenizer_cli` with `special: false`, prepend BOS 200000
   and check 656 IDs (SHA-256 prefix `6a99e36381619d7f` over the same
   Python JSON encoding). This text played no role in fitting or
   choosing widths. Run the [reference](../tools/muse_glimmer_reference.py)
   on the original BF16 weights with `mx.cpu` and
   `forward(reader, config, ids[:-1], dtype=mx.float32, rows=640)`.
   For the plain Quench path, use `ids[:16]` and feed back `ids[16:]`
   as `follow_ids` for 640 steps. Use `row_file` to save each full
   BF16 score vector privately. Convert to FP64 and compare all
   202,048 logits after log-softmax. Compute KL(reference ∥ Quench),
   top ID agreement and the mean loss on the recorded continuation.
   Count a miss as large if the reference ranked its best ID over
   0.5 nats above the runner-up. Use
   [64-position blocks](../tools/logit_score.py) for intervals on
   differences. Ten blocks give little information about other text.
2. For free generation, use `stream_cli`, capacity 8,192, chunk 512,
   BF16 prompt and KV, parking, copies and reuse all off. Use the
   native INT4 assistant with DFlash2 capped at 16 rows. Open a
   fresh process each run. Warm it with the first 96 plain-text
   calibration IDs and draw three greedy IDs.
   Use [prepare](../tools/glimmer_replay.py) at `xhigh` for 65 IDs,
   `compact=False`, overriding `reuse=False`. Use
   [proof, module, reason](../tools/router_bench.py) with seeds
   63879, 9388 and 20261219 respectively, then the copy request
   below with seed 321, then the first [inventory turn](../tests/muse_glimmer_draft_http.py)
   with seed 20261219. Check all five prompt token streams match
   across checkpoints.

   ```python
   prompt = "Reproduce these rows exactly, in their existing order. No introduction.\n"
   prompt += "\n".join(f"case {i:03d} : tank[{i%21}] = {3+i*7};" for i in range(42))
   ```

   Measure the first ID separately from the next 64. Divide 320 by
   the sum of the five decode times. These include target
   sampling and synchronization. Loading, warming up and I/O are
   outside those timers. The process clock includes them all.
   Report CPU time, the peak physical footprint and Metal allocation
   separately. They overlap. Check thermal state and VM pressure at
   both ends of each run and request, and reject runs with swapouts
   or non-nominal readings for timing comparisons. Compare all output
   IDs between repetitions of the same checkpoint. Different targets
   may accept different draft lengths or choose different tokens.
3. To check the assisted path, draw 33 IDs from each prompt in plain
   mode. For that same model replay the resulting histories with
   `follow_ids` at five rows and at 16 rows, saving each `row_file`.
   Compare each unmodified draw (`steps[i][0]`) and the full scores
   with plain decoding. Score these replays separately from timing.
4. For completed replies, run the streamed inventory check, then
   the nine [effort questions](#glimmer-effort-check) at `low` with
   seed 732648, temperature zero and each question's output budget.
   Use a fresh server per model with chunk 512, no reuse, BF16 KV,
   no autotune, capacity 8,192, the same assistant and row cap,
   and `--keep-warm 0`. Require the expected tool name and code AX,
   followed by an answer containing 17 after a synthetic tool result.
   For the nine answers require a normal stop and an exact match
   after trimming. Never execute a proposed tool call.

The [weight pins](../benchmarks/glimmer-quench4-models-2026-12-27.csv)
also give `quench check --dflash ASSISTANT` estimates at capacity
65,536 and chunk 2,048. Only the `regular` rows in the
[process table](../benchmarks/glimmer-quench4-engine-2026-12-27.csv)
and [prompt table](../benchmarks/glimmer-quench4-items-2026-12-27.csv)
measure free DFlash2 generation as described above. Sum the five
first-ID times per process and divide by five. Compute the throughput
and first-ID medians over the common, complete rounds in which all
five models passed the thermal and VM checks. Calculate blocks as the
number of IDs after the first in each request minus accepted draft
IDs. One more accepted ID saves one new block on this path.
The `plain`, `five` and `wide` rows include score capture. The
`bare` runs omit the assistant and capture, and use 33 IDs. The
`follow` runs keep DFlash2 but replace draws in the callback with the
65 IDs generated by the indicated model. They test how much the chosen
continuation affects the comparison.

The three regular rounds used Qn4, native INT4, oQ4e, compact,
IQ3_S, then the reverse, then native INT4, compact, Qn4, IQ3_S,
oQ4e. The HTTP, replay and unassisted runs came between rounds two
and three. Use temperature 1, top-p 0.95 and top-k 64 for the
sampled prompts. Prompt and output digests in these CSVs use SHA-256
over `json.dumps(ids, separators=(",", ":")).encode()`.

For the [arithmetic comparison](../benchmarks/glimmer-quench4-numerics-2026-12-27.csv),
repeat the CPU reference with each compressed safetensors file on
the same IDs. Compare the CPU scores both with the dense reference
and with that model's Metal scores. The reader cannot unpack IQ3_S.
A KL from one comparison cannot be added to another.

## Glimmer effort check

Use the [nine cases](../benchmarks/glimmer-effort-prompts.json) in order.
On the 48 GiB M5 Max with macOS 27.3 the [December 27 comparison](experiments.md#glimmer-effort-and-short-answers)
used `87e9962ea292` and a trial server with the same Metal library
(SHA-256 prefix `2574207c7f52d835`). Use the two targets and assistant
from [the verification test](#comparing-glimmer-verification-costs).
In an exclusive window start one fresh server per group with
`--strict-model --capacity 8192 --chunk 256 --no-autotune --no-reuse --kv-cache bf16`,
`--keep-warm 0`, `--dflash` pointing at the INT4 assistant and
`--dflash-max-rows 16`. Record to private directories.

Use [stream](../tests/server_test.py) on Chat Completions. Send each
`prompt` as the sole user message, temperature 0, seed 732648 and
the given `max_tokens`. Require `stop`, no tool calls and the exact
`answer` after stripping outside whitespace. Inspect the complete
output ID list and the prompt hash in the recording. The CSV digest
is the first 16 hex digits of SHA-256 over Python's default
`json.dumps(ids).encode()`.

1. Compare `reasoning_effort` set to `xhigh` (`std`) on native INT4,
   original then trial, then IQ3_S in the other order.
2. Run [the Qwen4 probes](server-api.md#experimental-qwen4-reasoning-budgets)
   on port 18296, adaptive then step script in each process, original
   then trial. Keep the same flags with `--adaptive-reasoning`,
   the Qwen4 35B abliterated oQ4 MTP pack and r12 draft (manifest
   prefixes `4a310e4f2c6c0590` and `e28f6985e64edd03`), four rows.
3. For each IQ3_S question in a fresh group, rotate the order of the
   experimental close (`96`), `low` and `xhigh` with 768 output IDs
   (`long`) one place left each question. Omit `96` on a normal build.
   The remaining native and coding groups were skipped at the time
   cutoff for starting another group.

Request time includes the initial host sample and local HTTP to stream
completion. First delta starts at the client request. Group wall time
includes startup and shutdown. CPU and peak RSS use child process
counters. Clean requires nominal thermal state and normal memory pressure
at both ends with no swap-outs. Treat timings as diagnostics.

## Comparing Glimmer verification costs

For the [December 27 replay](experiments.md#glimmer-draft-acceptance-and-verification-time)
use `18ee843b7d73`, an M5 Max and the model and assistant from
[the INT4 trial](#glimmer-int4-verification-tiles). Compare against
the [IQ3_S file](muse-glimmer.md#gguf-files)
with SHA-256 starting `646f88d3fc5837a5`. Build `stream_cli`,
`chat_cli`, `muse_glimmer_step_bench`, the server and the Metal library
in `build/`. Use one exclusive window.

1. Run [the first four prompts](#short-projections-with-bf16-inputs)
   in order, then the initial inventory request with the tool from
   [the HTTP test](../tests/muse_glimmer_draft_http.py). Use
   `tools/glimmer_replay.py`'s `prepare` with `xhigh`, 97 generated
   IDs each, temperature 1, top 64, top-p 0.95 and seeds 63879, 9388,
   20261219, 321 and 20261219. Check for 173, 300, 182, 659 and 676
   prompt IDs. Set `reuse` false. Open each target with BF16 prefill
   and KV, capacity 8192, chunk 512, the same INT4 assistant, up to 16
   rows and no copies or parking. Record both sets of output IDs.
2. Replay **each** set with both targets by passing `follow_ids`
   and keeping the pre-replacement steps. Retain logs in the
   [sampled replay format](muse-glimmer.md#comparing-sampled-runs).
   Use fresh processes, reversing both the source and the target order
   between rounds. Check target draws between repeats of the same model
   and schedule. Different checkpoints need not sample the same IDs.
   Include runs without the assistant and with the row cap at five.
   Keep only pairs with normal pressure, nominal thermal state and no
   swapouts for timing. The [trial table](../benchmarks/glimmer-cost-trials-2026-12-27.csv)
   keeps excluded runs too. CPU and wall include open and exit.
   Peak MiB is the process lifetime maximum physical footprint. Rows count blocks by width.
3. After each of the first two rounds run `build/muse_glimmer_step_bench
   MODEL ASSISTANT build/stages.metallib 512` in alternating order.
   [Width zero](../benchmarks/glimmer-cost-steps-2026-12-27.csv)
   means a full proposal. The remaining rows are target steps. The
   serialized kernel report is for attribution only.
4. For the experimental schedule, leave `mgdf_verify_rows`'s formula
   alone and substitute a private `mgdf_costs` per checkpoint. Take
   medians of the nominal wall samples from step 3 (all if none are
   nominal), linearly interpolate missing widths, add the proposal
   to each and scale the context coefficient by the new 16-row price
   divided by 67 ms. Check draws separately from timings.
5. For a quality check on the regular schedule use the HTTP requests of
   [the INT4 trial](#glimmer-int4-verification-tiles), including both
   turns of the inventory request. Inspect the actual call and reply,
   the numeric answer and every copied line. Use no recorded feedback.

## Glimmer INT4 verification tiles

The [December 27 comparison](experiments.md#full-quantization-groups-for-glimmer)
uses commit `3328e44bf849`, the same M5 Max, and the same native
executables with each Metal library. Build the server, `build/chat_cli`,
`build/stream_cli`, `build/stream_wide_cli` and `build/stage_device.dylib`.
Use the [Glimmer draft tests](muse-glimmer.md#native-dflash-2)
in an exclusive window. Use the native INT4 target and assistant. Their
SHA-256 manifests start with `96ee0c95e498d1e2` and `603fcb705ff4bbea`.
Hash the sorted JSON object mapping a filename to the hex SHA-256
of its contents with Python's default separators. Include all JSON,
Jinja and safetensors files and any tokenizer data files.

1. Run [matrix_kernels_test.py](../tests/matrix_kernels_test.py) with
   both libraries and `--kernel mg15_tile_q4 --kernel mg15_tile_short`.
   For the [isolated trials](../benchmarks/glimmer-wide-micro-2026-12-27.csv),
   use rows 6, 10 and 16. Compare all BF16 results before timing. Check
   trailing storage and partial tiles with 68, 300 and 1,044 channels
   and all 16 widths, dense and with 16 fewer channels in shuffled
   groups of four. Keep file offsets for real weights.
2. Seed NumPy with 644158. Draw 16 rows of standard normal inputs for
   K = 512, 1536, 4096, 6656 and 19968 in order and round to BF16.
   The layer group runs Q, gate, K, V, output, MLP gate, up and down
   for layers 0 and 43. The head group runs the entire vocabulary
   and 71,548 channels. For the latter, keep the first 65,536 and
   everything from 199,936 onwards, plus 975 other four-channel
   groups in ascending order. Time each group in one submission
   with barriers. Rotate the twelve libraries through all starting
   positions then reverse the order. Pair 0 is warm-up.
3. Rank each alternative by median paired GPU time ratios for the
   sum of widths, weighting the layers 94% and vocabulary 6%. Require
   eight thermally nominal pairs per sum, less than 1.2% regression
   on either group and at most 3% per width. Prefer a simpler change
   within 0.3 percentage points.
4. For the [engine pairs](../benchmarks/glimmer-wide-engine-2026-12-27.csv)
   reuse the four [short projection prompts](#short-projections-with-bf16-inputs).
   Use BF16 prefill and KV, chunk 512, capacity 8192, `xhigh`, no
   reuse or parking. For `default`, enable copies (`copy_gram = 8`),
   allow up to 16 rows and request 97 IDs. Sample proof and reason at
   temperature 1, top 64, top-p 0.95, seeds 63879 and 20261219.
   For `forced`, use `stream_wide_cli`, no copies, 65 greedy IDs.
   Separately save 49 positions per prompt with `row_file`, forced
   widths and the two sampling seeds. Compare like widths on the two
   builds. Alternate fresh launch order and keep both sides nominal,
   with normal pressure and no swapouts. Fixed budgets can pass stop IDs.
5. Run the Glimmer state and HTTP checks, including all eight widths
   in the [Glimmer guide](muse-glimmer.md). Repeat the streamed
   inventory conversation at the 16-row cap on both builds. Check
   calls, usage, complete output IDs and answers to a sum and a
   verbatim copy request through HTTP. Keep recordings private.

## Qwen4 block selection with hindsight

The [driver](../tools/block_oracle.py) compares the current DFlash2 and copy policy with an offline schedule. Use the same Qwen4 35B-A3B oQ4 target and r12 draft throughout. From the repository root with `MODEL` and `DRAFT` set to the checkpoint directories, build and check the inputs without the GPU.

```sh
make build/block-probe build/quench-generate build/chat_cli build/stages.metallib
python3.15 tools/block_oracle.py "$MODEL" "$DRAFT" build/blocks.jsonl --dry-run
```

Run the same Python command without `--dry-run` once inside the [exclusive benchmark window](../AGENTS.md). Use a new output path. The driver requires the configured benchmark wrapper. Keep the raw JSONL local. It contains checkpoint metadata, prompt and completion IDs and the block records. Run `make block-path-test` for the CPU checks.

1. The regular generator supplies 257 greedy IDs. Only the 256 after prefill count toward decode speed. The instrumented generator must reproduce every ID with the same settings before collecting alternatives.
2. Separate processes probe DFlash2, depth-two batched MTP with a 32,768-ID draft vocabulary, plain decoding, and a copy attempt with a single-row fallback. At each offset the probe records the verified span including its correction or bonus token, then advances by one reference ID using the regular rollback path. Only spans that match every reference ID qualify. The reference trace also contributes its actual bulk copies.
3. The [optimizer](../tools/block_path.py) finds the least total time from the first decode position to the end. It charges the median observed cost for each strategy and verification width on that prompt. It divides this cost by the cost of the original schedule priced the same way. Divide measured stock throughput by that ratio to estimate throughput. The sensitivity run adds 1 ms for each change of strategy.
4. A second schedule uses only DFlash2, copies and single rows with the same draft resident. Two fresh process pairs reverse the order of stock and scheduled decoding. The scheduled generator receives the proposal source and verification width at each selected offset and the first ID check, with no continuation IDs. Check both the route sequence and the complete output before counting a successful replay. Keep only pairs with nominal thermal endpoints, normal pressure, no swap-outs and valid peak footprints.

The mixed estimate assumes free access to different draft states. A deployed selector would need to predict the choices and pay to keep those states current. Dense probes exercise different rollback patterns, and matching IDs do not imply identical hidden states. The schedule may encounter different block boundaries or copy eligibility in an unforced run. The optimizer sees only the candidates measured here, including the existing DFlash2 width rule. Its result is an estimate for these traces.

## Running the Qwen4 draft router

The experimental `build/quench-router` generator can switch between DFlash2
and the Qwen4 MTP head during one greedy request. It takes the ordinary
generator's DFlash2 arguments. Use the 35B-A3B oQ4 checkpoint with its
MTP weights, the r12 draft, BF16 KV and the default eight-row DFlash2
limit. The server and the regular generator retain their usual settings.

```sh
make build/quench-router build/quench-generate build/chat_cli build/stages.metallib
python3.15 tools/router_bench.py "$MODEL" "$DRAFT" build/router.jsonl --dry-run
```

Repeat the Python command without `--dry-run` under the
[exclusive benchmark wrapper](../AGENTS.md). Pick a fresh output file
for each policy. Keep these files local. They contain checkpoint metadata
and complete token sequences. Run `make draft-router-test` for the host
policy checks.

- The default `--policy adaptive` starts on DFlash2. If its last eight
  consecutive passes emitted at most 18 IDs including corrections, use
  two chained MTP predictions from the 32,768-ID shortlist. Return to
  DFlash2 after a complete miss or four MTP passes. `--policy conservative`
  lowers the entry threshold to 15 IDs. `--policy stress` alternates heads
  for a diagnostic. Copy proposals take precedence in all three.
- Both heads see the prompt. Each new GPU submission commits the prior
  verified DFlash2 rows, updates MTP history using accepted target
  residuals, and generates proposals from one head. The regular target
  verifier handles acceptance and rollback. A bulk copy ends MTP routing
  for the request because it may exceed the eight-row history buffer.
  The generator prints `router` counters on stderr. The JSON verifier
  label describes the outer DFlash2 settings and its counts include all
  sources.
- The [paired driver](../tools/router_bench.py) runs two pairs per prompt
  in opposite order. Select a subset with `--cases module,prose`. The
  first five prompts repeat the [offline study](#qwen4-block-selection-with-hindsight).
  Intervals, compost and the proof about cubes are additional prompts.
  Neither arm receives reference output. Compare every one of the 257
  greedily generated IDs and divide 256 by decode wall time. For pooled
  throughput divide total decoded IDs by total decode time. Check
  `eligible` for the whole pair and `counters.m` for actual MTP use.
  Report copy trials separately.

### Training a draft policy

The [training driver](../tools/learned_bench.py) uses only synthetic prompts.
Use the same checkpoints and exclusive window as above. First run

```sh
make build/block-probe build/quench-router build/quench-generate build/chat_cli build/stages.metallib
python3.15 tools/learned_bench.py "$MODEL" "$DRAFT" build/learned.jsonl --dry-run
```

Repeat without `--dry-run` in the window. Use a new output file. Keep the
raw probes local. Add `--weights FILE` to both commands to skip training
and rerun a frozen policy. For a single fixed-token generation set
`QUENCH_ROUTER_POLICY=learned` and `QUENCH_ROUTER_WEIGHTS=FILE` when
running `build/quench-router`. The file contains nine whitespace-separated
numbers, the calibrated bias followed by the eight feature coefficients.
The driver records those numbers in `policies.learned`.

1. Run DFlash2 with both histories active and record candidate offsets.
   After a verified DFlash2 block, consider one MTP pass if the block
   emitted at most three IDs and the last up to eight consecutive DFlash2
   passes averaged at most 3.5 IDs. Keep the copy and remaining-space
   checks. A switch needs another DFlash2 observation before the next one.
2. The features in order are the last and recent mean spans, number of
   verified proposals, first and mean slot confidence, mean binary entropy,
   mean surprise of the accepted slots and first miss, and log of one
   plus mean squared residual sampled every 128 BF16 entries. The last
   three use natural logs. Slot probabilities are draft confidence proxies.
   No information from the next block enters the decision.
3. On ten training prompts, probe MTP at each offset by advancing one
   reference ID at a time. Compare the verified spans including the
   correction or bonus. Charge median measured block times per prompt
   and width, plus 0.4 ms per MTP trial. The [fitter](../tools/fit_draft.py)
   initializes with ridge regression on relative advantage, then optimizes
   expected seconds saved with sigmoid selection. Penalize divergent spans.
   Calibrate temperature and a cutoff on four other prompts. Require
   positive estimated savings and no selected divergence on calibration.
   If no cutoff qualifies, keep DFlash2 and separately test the top decile
   of the learned ranking using the calibration score distribution.
4. Freeze the policy. On four further prompts compare estimated savings
   with 1,000 random selections matching its count within each prompt.
   The probe prices isolated opportunities. It cannot model later block
   boundaries, rounding differences or the full cost of maintaining two
   heads. The MTP probe runs without the DFlash2 draft resident.
5. Measure actual throughput on the eight router prompts. Rotate the
   starting arm and reverse each round for the second run. Every arm
   generates freely in a fresh process. Compare a policy with its stock
   run only when that policy's `eligible` flag is true. For multi-policy
   comparisons take the intersection. Check full IDs even on excluded runs.

### Training DFlash2 versus one target row

```sh
make build/quench-row-router build/quench-router build/quench-generate build/block-probe build/chat_cli build/stages.metallib
python3.15 tools/learned_bench.py "$MODEL" "$DRAFT" build/rows.jsonl --single --dry-run
```

Repeat without `--dry-run` in one exclusive benchmark window. Use a new
output path. This variant uses the [same prompts, features and
calibration](#training-a-draft-policy). Its collection pass keeps only
DFlash2 resident. The second pass measures one target row at every
offset with the same draft resident and copy proposals disabled. The
probe checks the prediction before advancing by the reference ID.
Charge the median row time on that prompt without the MTP surcharge.
The timing estimate misses interactions between successive passes,
including the cost of rolling back a wide block before a single row.

For free generation, compare stock, adaptive MTP, the calibrated row
policy (`learned`) and the calibration top-decile diagnostic (`ranked`).
Only the adaptive control loads MTP. A selected row skips proposal
generation and commits the preceding DFlash2 state normally. Copy
proposals keep priority. Require room for at least three IDs and a
fresh DFlash2 observation after a single row or copy. The `s` counter
counts deliberate skips. One-row tails and mandatory boundary steps
stay in the ordinary `d` count.

To replay a frozen row policy use `--single --weights FILE`. For direct
use with `build/quench-row-router`, set `QUENCH_ROUTER_POLICY=learned`
and `QUENCH_ROW_WEIGHTS=FILE` with the nine numbers from the chosen row
policy. Keep the raw logs and fitted files local. MTP coefficients use
the same layout but predict a different decision.

### Training the Qwen4 verification width

Use the same target, DFlash2 r12, greedy settings and exclusive window
as the [router trials](#running-the-qwen4-draft-router). First run

```sh
make build/quench-width-router build/quench-generate build/chat_cli build/stages.metallib
python3.15 tools/width_bench.py "$MODEL" "$DRAFT" build/width.jsonl --dry-run
```

Repeat without `--dry-run` in the window. Use a new output path.
The [driver](../tools/width_bench.py) uses the four disjoint groups of
synthetic prompts from the [draft training trial](#training-a-draft-policy).
Keep the raw JSONL and fitted models local. Run `make draft-router-test`
for the native and Python policy tests.

1. Verify eight rows on every eligible DFlash2 pass. Fit conditional
   acceptance on ten training prompts. Each pass contributes its accepted
   prefix and first miss. Later slots have no label. The [fitter](../tools/fit_width.py)
   learns a logistic correction to the stock estimate of 0.95 times
   draft confidence. It uses the slot index, current and first confidences,
   prefix and block means, and transformations of the current confidence.
   Choose the correction scale by held-out log loss on four calibration
   prompts. A zero scale retains the stock estimate and the driver then
   measures the unscaled fit as a diagnostic.
2. Time separate passes on the ten training prompts. Cycle through widths
   three to eight, repeating each twice. Use the median time per width
   when the previous width was retained. Estimate the cost of changing
   width by the median across widths of the changed-minus-retained
   median times, floored at zero. Times include drafting and verification.
3. Freeze the policies. On four new prompts, estimate how many IDs
   each width would have emitted by truncating verified eight-row spans.
   This assumes identical prefix arithmetic and keeps the eight-row
   trajectory. Only free generation tests actual output and throughput.
4. On each of the eight evaluation prompts, rotate and reverse two rounds
   of fresh processes. Compare stock, measured costs alone (`price`),
   fitted acceptance alone (`fit`) and their combination (`both`). Choose
   the width maximizing expected emitted IDs per unit time. A change from
   the pre-encoded width pays the switching cost. Leave copies, tails and
   attention boundaries with less than eight rows of room on stock.
   `changed` counts disagreements with stock given the same draft and
   pre-encoded width in that run. `reencoded` counts discarded encodings.
   Keep all ID mismatches in the report. Compare speed only for matching
   pairs with clean conditions and pool 256 decode IDs per run over wall
   time. Report the copy test separately.

Use `--weights FILE` to rerun one frozen policy against stock. The file is
`width-v1`, eight correction coefficients, six costs in ascending width
order and the switching cost, separated by whitespace. The native binary
reads it with `QUENCH_WIDTH_MODE=frozen` and `QUENCH_WIDTH_WEIGHTS=FILE`.
Only this experimental binary accepts these settings.

### Sixteen-row Qwen4 verification

Use the [draft router setup](#running-the-qwen4-draft-router) and run

```sh
make build/quench-verify16 build/quench-generate build/chat_cli build/stages.metallib
python3.15 tools/verify16_bench.py "$MODEL" "$DRAFT" build/verify16.jsonl --dry-run
```

Repeat without `--dry-run` in one exclusive window. Keep the JSONL private.
The separate generator requires greedy 257-ID requests with bulk copies.
When 15 copied proposals are available and fit the attention span, verify
the pending ID and all 15 proposals in one target chunk. Score logits
in two groups of eight, stopping at the first rejection. Restore and
recompute the accepted prefix on rejection as for ordinary bulk copies.
Other passes retain the eight-row draft or short copy path.

The driver compares stock, `grouped` (ordinary 32-row expert tiles)
and `tiles` (16-row expert tiles, mapped inputs and fused Q4 gate/up).
Both group routes by expert, sharing weight reads across rows and
scattering results back to their original positions. Count a pass only
when the target actually verified 16 rows. Rotate process order and
reverse it for the second round. Check all 257 IDs before comparing
256 decode IDs over wall time.

On the seven original non-copy prompts, two more rounds supply stock
IDs as proposals until the first divergent prefix. Only the target
can emit tokens. These probes omit the cost of obtaining the drafts
and measure the verifier with unusually good proposals. Exclude every
replay from speed comparisons, even when all IDs match.

### Narrow Qwen4 verification

Use the [router trial settings](#running-the-qwen4-draft-router) and run

```sh
make build/quench-narrow build/quench-generate build/chat_cli build/stages.metallib
python3.15 tools/narrow_bench.py "$MODEL" "$DRAFT" build/narrow.jsonl --dry-run
```

Repeat without `--dry-run` in the exclusive window. Use a new output
path and keep the JSONL private. The separate generator reads
`QUENCH_NARROW` once. For three and four verification rows only,
`one` and `four` use that many SIMD groups per threadgroup instead
of two in the paired affine projections and the shared expert gate/up
kernel. `parallel` uses one SIMD group per routed expert in the
down projection, retaining the BF16 rounding and rank order.
`both` combines four groups with parallel down. All variants keep
the existing draft model, width rule, copy policy and attention plans.

The [driver](../tools/narrow_bench.py) rotates the five arms across
eight prompts and reverses each order in a second round. Compare all
257 IDs. Pool 256 decode IDs per run over wall time for clean matched
pairs. Measure the two prose prompts again with `QUENCH_PROFILE_DRAFT`
for per-width GPU timings. Keep these runs separate. Graph selection
counts include speculative encodings and can differ from executed
block counts.

### Measuring narrow DeltaNet kernels

Use the same Qwen4 checkpoint, DFlash2 draft and [eight prompts](#narrow-qwen4-verification)
for both builds. Keep each generator, server and Metal library together.
In a separate process per candidate, compare the two kernels in one
library. Use 30 layers with independent buffers and a barrier before
each dispatch. Check the outputs and both state buffers byte for byte
after four warmups and again after 20 timed pairs in alternating order.

For convolution, dispatch one SIMD group per head and row. Each row
reads its four inputs from the previous three rows followed by the
current block. Only the last row writes the next history. Check every
saved window against the unfused operations. For the deferred scan,
assign two or four adjacent value channels to one SIMD group. Keep
the key lanes, reduction order and FP32 state. Replay 0, 1, 3 or 7
accepted rows, averaging the four GPU times for each build and pair
before computing the median paired change. In the [kernel results](../benchmarks/qwen4-delta-kernels-2026-12-28.csv)
these averages have `prior=mean`. Test rollback separately against
two consecutive scans.

The December 28 trial advanced kernels with at least 3% median
savings and 14 wins in 20 clean pairs at both widths. Warm each
prompt once on stock. Alternate which build starts by prompt and
reverse the order for each repeat. Compare all generated IDs and
draft counters. Report the non-copy results in both launch orders.
Keep the per-width profiles and any serialized dispatch traces out
of throughput measurements.

### Measuring narrow Qwen4 projections

The [projection trials](experiments.md#qwen4-projections-at-three-and-four-rows)
use the same 35B checkpoint and r12 draft as the [router](#running-the-qwen4-draft-router).
Build from the same revision with the same Metal flags. Keep each
generator, server and shader library together. Check graph signatures
and model plans before loading any weights.

For [isolated timings](../benchmarks/qwen4-projections-kernels-2026-12-28.csv)
use the mapped weights at their original byte offsets. Generate BF16
activations with a fixed seed. Give each output 64 extra guard words.
Check all BF16 bits and guards after warm-up and again after timing.
For Q8 use independent single-row projections as a second reference.

- Run the input projections together, followed by the output projection
  with an independent input. Time all 30 DeltaNet layers and all ten
  attention layers in separate submissions. Add the two GPU times by
  round for the dense score. Time the 640-column sparse index in a
  separate submission in place of the 128-column view.
- For Q4 time gate/up and down separately. Cycle through layers 0, 7,
  19 and 31 ten times. Draw eight distinct experts per row. Include
  disjoint, fully shared and partly shared sets and vary rank order.
- Rotate the implementations every two rounds, reversing the second
  order. Report the median of the paired fractions of GPU time saved
  against stock and the number of wins. Require exact output, clean
  endpoints, at least 2% savings and 14 wins in 20 rounds at each width.
  Reject regressions over 2.5% on an individual projection block or
  on other affected expert widths (12 rounds at 1, 2 and 5–8 rows).

Prime each prompt on stock. Rotate the builds by prompt and reverse
each order once. Leave at least 1.6 seconds between processes and
start at nominal thermal state. Compare all generated IDs and draft
counters, including primers. In the [generator CSV](../benchmarks/qwen4-projections-2026-12-28.csv),
pool 256 decoded IDs per paired warm run over decode wall time. Keep
copy, profiles, serialized traces and [HTTP requests](../benchmarks/qwen4-projections-http-2026-12-28.csv)
separate. Process CPU, faults and block input operations cover only the
generator child. These counters cannot identify which file caused I/O.

Require lower wall and GPU time on non-copy prompts in both rounds
and both relative launch orders, faster three- and four-row verification
in separate profiles, and at most 1% lower coding or reasoning throughput.
A full run of an implementation that missed the isolated thresholds
is exploratory.

### Measuring Qwen4 experts at one and two rows

Use the [same checkpoint](#measuring-narrow-qwen4-projections) and all
40 routed down projections. Stock computes eight expert products in
rank order, weighting each product and rounding the running sum to
BF16. Try computing two, four or eight independent products before each
ordered reduction. Keep one output column per SIMD group and test two,
four and eight SIMD groups per threadgroup. Keep the nonzero shared
contribution and the rounding points identical.

- Draw three inputs for each width. For two rows, use the same eight
  experts in different orders, disjoint sets, then sets with one to
  seven shared experts. Rotate all ten implementations through every
  launch position twice in 20 rounds per input. Each timing covers
  40 layers. Verify all outputs and guards before and after timing.
- In the [kernel CSV](../benchmarks/qwen4-small-experts-kernels-2026-12-28.csv),
  `pooled` combines the 60 pairs at one width. `saved_ms` and
  `saved_pct` are medians of paired differences and paired percentages.
  Require exact outputs, clean measurements, positive median savings
  on every input, at least 2% median savings and at least 42 wins at
  each width. Rank by the mean of the two median time savings. Prefer
  two ranks and 128 threads if eligible and within 0.002 ms of the best.
- Run the [generator](../benchmarks/qwen4-small-experts-2026-12-28.csv)
  without a draft checkpoint. Use `--mtp 0` for plain decoding and omit
  `--mtp` for automatic depth-two MTP. Keep BF16 KV and prefill, a
  2,048-ID chunk limit, greedy decoding and no autotune. Alternate which
  mode starts by prompt. Prime each mode and prompt once on stock.
  Compare four pairs of fresh processes in the order AB BA BA AB,
  starting with A for stock and B for the trial. Swap A and B on
  alternate prompts and between modes. Compare all
  193 IDs and draft counters within each mode. Pool the 192 IDs after
  the first over decode wall seconds. Exclude primers, graph dumps and
  [DFlash2 HTTP replays](../benchmarks/qwen4-small-experts-http-2026-12-28.csv).

Check `QUENCH_GRAPH_SHAPES=1` in separate runs to see which projections
each mode selected. An unchanged dispatch is a control. Require lower
decode wall and GPU time in each mode, and again in each
launch order pooled across modes. Reject any loss over 1% on coding or
reasoning in either mode. Check the ordinary DFlash2 path, including
the two HTTP suites, against the stock recordings from the wider trial.

### Measuring the parallel Qwen4 expert projection

Use the [35B oQ4 checkpoint](#measuring-narrow-qwen4-projections)
with BF16 KV and prefill, default depth-two MTP, a 2,048-ID
chunk limit, greedy decoding and no autotune. Confirm the
[qualified route](optimization-policy.md#automatic-qwen4-selection)
with `QUENCH_GRAPH_SHAPES=1` in a separate process. A saved variant
shows that the graph exists. Count executions in a separate
`QUENCH_TRACE_VERIFY=1` run with overlap off.

1. Use the eight text cases in [router_bench.py](../tools/router_bench.py).
   For six of them, save the inputs to `moe_routed_down_parallel` on
   the fifth three-row verification pass. In a diagnostic build, turn
   off overlap, wait for the PLE reads and submit the graph in sections
   ending just before and after each projection. Copy the hidden rows,
   expert IDs, probabilities, shared projection and result before
   scratch reuse. Check each 65-ID prefix against ordinary generation.
2. Replay all 40 layers in order with a barrier between dispatches.
   Keep the original weight file offsets. Compare against the captured
   BF16 outputs and the serial kernel. Include nonzero shared outputs
   and guard words. The [kernel data](../benchmarks/qwen4-parallel-down-kernels-2026-12-28.csv)
   give medians of paired differences and percentages. For each input
   warm up in both orders, rotate the schedule order and run the
   reverse after every rotation.
3. Screen 28 alternatives, stock and a serial control on `module`,
   `reason` and `letter`, then synthetic rows with identical, mixed
   and disjoint expert sets. Use 60 rounds per input. Require a
   positive median saving per real input, at least 2% and 70% wins
   pooled across the three, and at most 1% median loss per synthetic
   input. Rank qualifying schedules first by median milliseconds
   saved. Reserve one of three places for the fastest schedule using
   the stock host dispatch.
   Repeat the real-input gates on `sort`, `proof` and `prose` over
   40 rounds per input. Choose the largest of the smaller savings
   across stages, preferring the stock dispatch within 0.003 ms.
4. Check the chosen library separately on the six captures and all
   other widths. In the [generator data](../benchmarks/qwen4-parallel-down-2026-12-28.csv),
   exclude pair zero. Alternate fresh processes in six pairs per
   non-copy input and four on copy. With A for stock and B for the
   candidate, run AB, BA, BA, AB, AB, BA. Reverse the order on
   alternate prompts. Compare all 193 IDs, draft counters and
   [HTTP outputs](../benchmarks/qwen4-parallel-down-http-2026-12-28.csv).
   Pool 192 IDs per launch after the first over decode wall seconds.
   Require nominal thermal state, normal memory pressure, no swap-outs,
   a positive median paired throughput change, at least 0.5%
   higher pooled non-copy throughput and lower non-copy wall and GPU
   times in both launch orders. Reject a loss over 1% on coding,
   reasoning, prose or copy. A candidate missing a kernel gate can
   run for diagnosis only.
5. Compare two fresh local servers per build with default MTP and
   BF16 KV. Use the [task and tool checks](experiments.md#coding-and-tool-checks)
   on one and stream [four coding turns](../tools/coding_bench.py)
   on the other. Exclude the coding primer. Check the recorded input
   hashes, cache reuse, generated IDs, replies, calls, finish reasons
   and grades. In the HTTP table the task grade repeats on every
   turn. Streamed coding has no automatic grade. `coding-repeat`
   repeats those four turns in reverse build order. Record thermal state
   per task turn and across the streamed suite. Use HTTP for parity only.
   Hash each token list as the UTF-8 of Python’s default `json.dumps`
   output with SHA-256. HTTP prompt hashes come from the server.

In the kernel table, `visitN` interleaves the three rows every N
groups by remapping the grid. `gNcM` uses N SIMD groups to produce
M columns, dividing the eight ranks among those groups. `vecM`
reduces M columns as a vector. `carry` keeps the first pair local
and reads the other seven pairs from threadgroup memory. The `t`
suffix splits the grid into tiles eight groups wide. `serial` is
the ordinary non-MTP comparison. The two inputs to each percentage
are from the same round. A positive value means less GPU time.

### Comparing Qwen4 draft checkpoints

Use the [router settings](#running-the-qwen4-draft-router). Supply
distinct checkpoint directories as `name=directory`, reference first.

```sh
make build/quench-generate build/chat_cli build/stages.metallib
python3.15 tools/draft_compare.py "$MODEL" build/drafts.jsonl \
  "r12=$DRAFT" "original=$ORIGINAL" "v3=$V3" "agent=$AGENT" "onpolicy=$ONPOLICY" --dry-run
```

Repeat without `--dry-run` in the exclusive benchmark window. Use a
fresh output path. Keep the JSONL local and check the final `complete`
record. The [driver](../tools/draft_compare.py) pins the rendered IDs,
checkpoint metadata, configuration and binaries. Record weight revisions
or file hashes separately. Each of the eight prompts gets one plain
`--mtp 0` control, then two rounds of all drafts. The first draft to run
rotates by prompt, then the order reverses. Each launch uses a fresh
process. The control checks numerical agreement only.

For each draft and the reference in the same prompt and round, require
clean launches and all 257 greedy IDs equal. Divide 256 times the number
of matched runs by their total decode wall seconds. Exclude first-ID and
setup time. Report `copy` separately. The CSV's `first_diff` and
`plain_diff` are zero-based offsets against the reference and plain
control. A blank means no difference or an inapplicable comparison.
Hashes use SHA-256 of Python's default `json.dumps` of each ID list.

#### Comparing verification arithmetic

Add `--compare-verifiers` to the command above for the
[fixed arithmetic trial](experiments.md#matching-qwen4-drafts-to-plain-decoding).
It disables bulk copying, which would verify long copies with prefill
kernels. It still looks for eight-token matches and verifies at most
seven copied tokens per block.
The driver sets `QUENCH_QWEN4_VERIFY=rows` for every draft and repeats the
first draft with `matrix`. It checks `--explain` on each launch. The
`matrix` name is reserved for that control. Eligibility still compares
against the first draft, now using rows. Read `plain_diff` separately.

For a second check, build `make build/qwen4_trace.dylib` before the
window. From the completed JSONL, make a cases file for
[`tests/qwen4_wide_verify_test.py`](../tests/qwen4_wide_verify_test.py).
For each case use the header's prompt IDs as `prompt` and the corresponding
plain control's 257 generated IDs as `reply`. Use the same exclusive
window for the replay.

```sh
python3.15 -I tests/qwen4_wide_verify_test.py "$MODEL" build/cases.json build/wide --step replay
```

After restoring the service, use `--step judge` on those files to
compare the next 256 positions per case, with eight input IDs per
block. Check each row's highest-scoring ID against reply positions 1–256.
This fixes both the prefixes and the width. The draft runs above choose
widths and discard rejected suffixes. Keep the two comparisons separate.

## Comparing Qwen4 prompt tails

The [short expert comparison](experiments.md#qwen4-experts-on-short-prompt-steps)
uses the same native library, checkpoint and prompt IDs with two builds
of `stream_cli`. Build `make build/stream_cli` on `a361f2165674`.
Keep that executable as `build/stock-stream` **beside the candidate's
`build/stages.metallib`** so both qualify for the same default verifier.
The [driver](../tools/prompt_compare.py) checks the device and inode of
the library beside each real executable, as the engine does.

```sh
make build/stream_cli build/chat_cli build/stages.metallib
MODEL=~/models/Qwen4-35B-A3B-abliterated-oQ4-mtp
DF=~/models/Qwen4-35B-A3B-DFlash2-r12
python3.15 tools/prompt_compare.py "$MODEL" build/stock-stream build/prompts.jsonl --dflash "$DF" --dry-run
```

In one [exclusive window](../AGENTS.md), run the Python command
without `--dry-run`. Leave the verifier and picked-attention overrides
unset. Use a new output file. Keep the raw output local. It contains
checkpoint metadata and complete token IDs.

Each process opens one engine at capacity 4,096 and chunk 512. Prompt
reuse is off. For each of 35 requests, check chunk boundaries and
record all output IDs and proposal and acceptance counts. The plain
BF16 and NVFP4 checks digest all 248,320 scores for each of four
outputs. The DFlash2 check and each embedded MTP request generate 17 IDs.
Only the latter are timed for comparison. Discard MTP pair zero as
warmup. Reverse process order for each subsequent pair. Compare only
pairs with matching outputs, nominal temperature, normal pressure and
no swap-outs. First-ID time excludes model setup. The process time
includes opening, all requests and closing. In the CSV, `tails_ms`
sums first-ID times for twelve prompts of 512 plus 9–63 IDs. `steps_ms`
uses the same twelve widths in isolation. `other_ms` covers one
repetitive and three longer inputs. `controls_ms` covers 512, 520, 576
and 945 IDs.

## Checking fixed choices

Follow [timing schema compilation](#timing-schema-compilation) with
`--finite` on both invocations. Require 80 rows and four clean pairs
per case. Only compare accepted inputs. In a separate correctness run,
check every value of `request("pairs", 5000)` in the [same tool](../tools/schema_bench.py),
every 32nd entry and the last of `request("prefix", 8192)`, and both
forms with `oneOf` in place of `anyOf`.

For the [model comparison](experiments.md#choices-of-fixed-values), use
the [Gemma trial settings](#gemma-tool-properties), including fresh
processes in reverse order on the second pass. Skip the template control.
Use Chat with thinking off and send each request once per launch.

- Qwen3 0.6B 4-bit (weights `392e8d466d56`, tokenizer `aeb13307a71a`,
  SHA-256 prefixes). Request each of 103, 681, 1250, 2000, 4810, 7364,
  8907 and 9999 with `pairs` above. With `prefix`, request the strings at
  zero-based indices 13, 256, 2500, 4095, 4096, 4953, 7034 and 8191.
  Append the JSON spelling to `Reply with this JSON value exactly: `.
  Set `max_tokens` to 52. For each value use a strict JSON schema named
  `answer` in three forms, the flat enum in ascending order, `anyOf`
  and `oneOf`. Leave the schema out of the prompt. Compare parsed values
  and require the same output IDs as the flat enum on the new build.
- Gemma 4 E2B. Use `typed` and `union` from the
  [tool fixtures](../tools/gemma_tool_cases.py). After each `union`
  also send a copy with `oneOf` replacing `anyOf` (`exclusive`).
  Use the same grading as for the original tool trial.

Require both builds to refuse a `oneOf` of 1 and 1.0. In the
[results](../benchmarks/finite-answers-2026-12-27.csv) the outcomes
are in input case order even in the reversed pass. A dot is HTTP 400,
0 is wrong, 1 is correct. Hash the ordered list of successful output
ID arrays as compact JSON.

## Checking tagged replies

Compare `37aeef063173` with the [shared prefix change](experiments.md#large-tagged-choices).
For the CPU comparison add `--composite` to both invocations in
[timing schema compilation](#timing-schema-compilation). Require 80 rows.
The grid has 32 columns, the three tags are decimal digits, and lists
have two allowed values per field. The last tie duplicates the
penultimate choice. Check the exact rejection as well as valid replies.
Keep timing separate from cases where the two builds accept different
answers.

For model answers run `python3.15 tools/structured_cases.py`. Use the
[failed tool protocol](#checking-failed-tools), switching to the 64
emitted requests and streaming an extra `wide:1:first` at the end.
The generator sets the output limit per case to 16, 24 or 48 IDs.
Use the tool fixtures as given. Score `text` after stripping outer
whitespace, and other cases by the decoded JSON value. Count a
truncation or an unexpected tool call as a miss. Reverse request and
build order in the second pair. Check all output IDs on unchanged
cases, including the first four numbers of the 3,000-tag trial. The
last four numbers were unreachable before the fix.

The separate service check used the Qwen4 35B oQ4 server at the
original revision with DFlash2 r12, BF16 KV, a 131,072-ID cap and
prefix reuse on. Skip `tag`. Pair each request as given with the
same request plus `"tool_choice":{"type":"none"}`. Start with
`none` on the first request, then alternate. Check counts including
cached inputs. Keep these results separate from the fresh runs.

## Checking failed tools

Compare `680a4709d8bf` with the [failed tool change](experiments.md#failed-tool-results)
on the [same Qwen3 and Qwen4 checkpoints](#checking-field-meanings).
Run `python3.15 tools/tool_result_cases.py` to emit 48 JSON lines.
Only send the `request` member. Set its model name. Use the same
Metal library for the two builds and a new private recording directory
for each server in an [exclusive window](../AGENTS.md).

- Use `--no-autotune --no-reuse --capacity 4096 --chunk 512 --keep-warm 0
  --temperature 0 --record "$ABSOLUTE_PRIVATE_DIR"`, BF16 KV and the
  default decoder per checkpoint. Each request disables thinking and
  limits output to 16 IDs. The calls and their replies are fixtures.
  No tool runs during the trial.
- Send each request to `/v1/messages/count_tokens` then `/v1/messages`.
  Check predicted input length, zero reuse, prompt hash, finish reason,
  reply and complete output IDs. Stream a repeat of `single:1:failed`
  at the end. Run once in file order and once in reverse, switching
  the order of the two builds. Start the first Qwen3 pair on the
  original build and the first Qwen4 pair on the change.
- Score exact text after stripping outer whitespace. For a single
  lookup, check the value on success and the requested fallback on
  failure. Compare an omitted flag with false and a literal marker
  with true. For two calls, score the successful value. Switch
  which call failed without changing either value. The last two
  examples return the results in reverse order. The controls already
  say the lookup failed. Count each distinct case once, regardless
  of how many times the same prompt ran.

In the case CSV, `base_ids` and `change_ids` are the first 16 hex digits
of SHA-256 over the array of output IDs as compact JSON. The prompt
hash comes from the recording. In the runs CSV, `unchanged_ms` sums
the 28 requests that should render identically per launch (omitted,
false, manual marker and plain error text). Wall and CPU include
server startup, token counts and shutdown. The two-call CSV includes
both answers per pair and build, with outer whitespace stripped.

## Gemma tool properties

To repeat the [declaration comparison](experiments.md#gemma-tool-properties),
use the [four Gemma checkpoints](google-models.md) with Jinja2 3.1.6 and
tokenizers 0.23.3. Run `make gemma4-chat-test GEMMA4_MODEL=...` on each.
Generate the [cases](../tools/gemma_tool_cases.py) with
`python3.15 tools/gemma_tool_cases.py`. Each line has a request and the
expected argument object. For the template control on these fixtures, take
the base renderer at `1a98122847b2` and write only a quoted type when the
property type is absent (empty string) or a list (uppercase Python list
representation). Check every control prompt against the checkpoint's
`chat_template.jinja` and compare the IDs with its tokenizer.

Only the smallest checkpoint, E2B, needs a GPU. Its weights and tokenizer
have SHA-256 prefixes `038e39a37a76` and `cc8d3a0ce364`. Build each
`quench-server` with the same `stages.metallib`. In one exclusive window
start fresh processes in base, template, new order, then reverse both the
builds and cases. Use `--capacity 4096 --chunk 512 --no-autotune --no-reuse
--keep-warm 0 --temperature 0`, BF16 KV, copy drafts and a private
`--record` path. Send each request to `/v1/chat/completions` with the model
ID. Require HTTP 200, a completed call to `choose` and an allowed value,
then compare the parsed arguments with `expected`. Compare the saved
prompt hashes and output IDs on the typed controls and across orders.
In the [table](../benchmarks/gemma-properties-2026-12-27.csv),
`cases_0_to_7` records correct (1), incorrect (0) and refused (.) in case
order. Each row sums the token counts of successful requests.

## Unpacking weights for prompt tiles

Reproduce the [prompt tile comparison](experiments.md#unpacking-weights-for-prompt-tiles)
on a Mac with matrix units. Use two worktrees with the same compiler,
the same fast-math setting and the same minimum OS. Build
`make build/stages.metallib build/stage_device.dylib build/stream_cli build/chat_cli`.
Use one copy of `stream_cli` next to each library and specify its
corresponding metallib. Run Metal work only in an exclusive benchmark
window. Recheck the SHA-256 of the inputs and libraries before and after.

1. Use [matrix fixtures](../tests/matrix_kernels_test.py) with separate
   device contexts and the [dense kernel arguments](../tests/qwen35_dense_tiles_test.py).
   Seed NumPy with 20261227 plus the zero-based case number. Use BF16
   activations from standard normal FP32 values times 0.45. For routed
   projections use `prompt_plan` first, then the activations, and map
   layer 7 of Qwen4 oQ4. For the rest use `make_bank` after the inputs.
   Validate all words including FP32 partial sums and check guard rows.
   Also run `qwen35-prefill-test`, `qwen35-formats-gpu-test`,
   `ggml-experts-gpu-test` and `stage-test`.
2. For [kernel times](../benchmarks/staged-screen-2026-12-27.csv)
   run the following in order, repeating each dispatch in one command
   buffer with barriers. Run one warm-up, then rotate the order of the
   seven libraries and repeat in reverse. Compare paired GPU durations.
   Use the geometric mean of the seven Q4 median ratios. Require at least
   seven nominal pairs per shape, reject a median regression over 3.5%
   on any shape and prefer scalar within 0.4 percentage points.

   | Case | Inputs × outputs | Rows | Repeats |
   | --- | --- | ---: | ---: |
   | Dense gate/up, dual tile | 2,560 × 9,216 | 512 | 2 |
   | Dense down | 9,216 × 2,560 | 512 | 4 |
   | Dense linear | 2,560 × 4,096 | 512 | 7 |
   | Dense gate/up, row tile | 2,560 × 9,216 | 93 | 5 |
   | Routed gate/up | 2,048 × 512 | 512 | 3 |
   | Routed down | 512 × 2,048 | 512 | 3 |
   | Short routed gate/up | 2,048 × 512 | 32 | 6 |
   | Q8 dual gate/up | 2,048 × 512 | 512 | 24 |
   | Q8 down | 512 × 2,048 | 512 | 36 |
   | Q8, four K partitions | 8,192 × 256 | 128 | 32 |

   Use groups of 64 except for Q8 gate/up and down (128). The CSV names
   are the original (`base`), shared scalar extraction (`scalar`), binary16
   with a shift per code (`paired`) or a shift per byte (`packed`),
   integer pairs (`ushort`), byte vectors (`byte`) and BF16 extraction
   for Q4 (`bfloat`). Pair 0 is the warm-up.
3. For [end-to-end results](../benchmarks/staged-trials-2026-12-27.csv)
   render the rename task from [mlx_lm_compare](../tools/mlx_lm_compare.py)
   over `src/tokenizer.c`. If the tokenizer skips the requested count,
   target 16 more and take the first requested IDs. Use plain decoding,
   BF16 prefill and KV, capacity 8,192, chunk 512, no reuse or parking.
   Pair 0 records 19 output IDs with all vocabulary scores. Time the
   winner and base in fresh processes with alternating launch order.
   Within each process, step through the prompt lengths in ascending
   order. Prime each prompt with three output IDs, then ask again with
   64 on dense 4B and 32 on the two routed models. Check every ID,
   including repeats. Sum warm first-ID times per process and compare
   paired ratios. Require nominal thermal state, normal memory pressure
   and no swap-outs on both sides. CPU and wall time cover the whole
   process and repeat on each row. The weight manifest hash uses Python
   `json.dumps` with sorted keys on the map of safetensors file names
   to their SHA-256 digests.

## Glimmer affine projection costs

To reproduce the [December 27 experiment](experiments.md#glimmer-affine-projection-costs)
use the 48 GiB M5 Max on macOS 27.3, engine `d6edd871579a`,
Python 3.15.3 with NumPy 2.5.5 and MLX 0.32.5. The measured Metal
library had SHA-256
`a9f47a1db4cec3f3a3156a8b8bffde8d608db05bd1e59cdd71be78124e009440`.
Build `make build/stage_device.dylib build/stages.metallib` first.
Check the selector on the CPU, then pause consumers and drain the
server before the second command in an exclusive window.

```sh
python3.15 tests/glimmer_affine_cost.py --dry-run
quench-build benchmark --consumers-paused -- python3.15 tests/glimmer_affine_cost.py --output prices.csv
```

The [driver](../tests/glimmer_affine_cost.py) uses synthetic BF16
activations, random packed weights, groups of 64 and the engine's
dispatch rules. It discards one pass after checking output guards,
finiteness and coverage. Each of eight formats then takes each slot
twice, once per direction. Within a shape, row counts shuffle each
round with a fixed seed. One submission covers 24 distinct matrices
for `kv`, four for `query` (also the attention gate) and `out`,
and one for each other shape. Divide both intervals by that count.
At 512 rows, `gate_up` times a fused pair and `separate` times a pair
followed by the activation. At smaller widths `gate_up` times one
projection. The head skips 512 rows.

In the [summary](../benchmarks/glimmer-affine-costs-2026-12-27.csv)
group samples by role, rows, table and bits. Count `nominal` samples
with zero thermal readings, normal pressure (1) and no swap-outs.
Report median Metal and synchronous host intervals (`gpu_us`,
`wall_us`) for those samples, and median GPU time over all rounds
(`all_gpu_us`). Match nominal samples to nominal Q4 BF16 in the same
role, row count and round. Report that count (`q4_pairs`), the median
of GPU time ratios (`ratio`) and strict improvements (`wins`).
All 4,608 samples qualified. The routed job took 31.00 s wall and
14.19 s CPU with 8.22 GiB peak sampled process-tree RSS, including
fixture setup.

## GGUF verification rows

The [December 27 comparison](experiments.md#unpacking-gguf-verification-rows)
used macOS 27.3, baseline `ad599893e016` and the same binaries
beside each shader library. Use the [two IQ3_S files and their
drafts](experiments.md#december-25-2026-the-published-iq3_s-files-of-qwen38-27b-and-muse-glimmer).
Draft manifest prefixes were `603fcb705ff4bbea` for Glimmer and
`dee8dec9d1d61dcc` for Qwen3.8. Use one exclusive window on an
otherwise idle GPU. Compare only matched pairs with normal memory
pressure, no swap-outs and nominal thermal readings throughout the
samples. Retain all other samples in the tables.

1. Run the shared [row and affine checks](#short-projections-with-bf16-inputs).
   For the packed cases, map each packed matrix in file order in
   Glimmer layers 0, 1 and 36 and Qwen3.8 layers 2, 18 and 36. Use
   NumPy's default generator seeded with 171779 for eight standard
   normal rows at each distinct input width, ascending, including
   768. Round to BF16. Add a 272 × 768 matrix from
   [blocks_of](../tests/ggml_experts_gpu_test.py) for each type,
   leaving eight untouched elements on either side of each output
   row. Compare all BF16 outputs for widths 1 through 8. For the
   byte conversion alone, check all 65,536 pairs of unsigned bytes.
2. Time only the real matrices, one model and width per command
   buffer with barriers. Use widths 2 through 5. Rotate the ten
   builds through all starting positions, then use the reverse orders.
   Discard round −1. For each model take the median paired ratio
   of total GPU time over those four widths, requiring at least six
   good rounds. Reject a slowdown of 0.6% or more per model or over
   3.2% per width. Rank by geometric mean of the model ratios and
   prefer the simpler code within 0.3 percentage points.
3. For each model run the four [short projection prompts](#short-projections-with-bf16-inputs)
   with BF16 prompts and KV, 512-ID chunks, capacity 8192 and no
   reuse or parking. Use `xhigh` for Glimmer and disable thinking for
   Qwen3.8. Check 33 output IDs each, plain and at a five-row cap,
   with the seeded proof case. Save Glimmer's scores. Interrupt a
   37-ID proof at nine, run eight IDs of module and resume. Alternate
   fresh launches at 65 greedy IDs per prompt, six pairs for Glimmer
   at cap 5 and four each at cap 16 for Glimmer and cap 8 for Qwen3.8.
   Fixed output counts can pass stop tokens. ID digests use SHA-256
   of Python's default JSON object of case names to ID arrays in order.
4. Separately use the Glimmer HTTP server at cap 16 and chunk 256 for
   [the inventory exchange](../tests/muse_glimmer_draft_http.py) and
   the [nine short questions](#glimmer-effort-check) with low effort.
   Both use natural stops. Launch-level fields repeat on each HTTP row.

## Short projections with BF16 inputs

For the [December 27 experiment](experiments.md#keeping-short-projection-inputs-in-bf16)
build `2aa0cf321373` and the new library as in the
[routed Q4 comparison](#comparing-routed-q4-products). Keep one set of
executables, next to each library. Follow the same rules for thermal state,
swap and the exclusive GPU window. Keep input and output IDs private.

1. Run [verify_rows_test.py](../tests/verify_rows_test.py) and
   [affine_kernels_gpu_test.py](../tests/affine_kernels_gpu_test.py)
   against the new library. Compare the two-output kernels with
   `affine_vector` at each width from 2 through 8. Check groups of 32,
   64 and 128 and extra words beyond the output. Keep original byte
   offsets for the following mapped matrices, in this order.
   - Qwen4 oQ4, 8 bits. Use layer 0 linear attention QKV, Z and
     output, then layer 3 attention query, key and output.
   - Glimmer 30B oQ4e, 4 bits. Use layer 0 gate and up, layer 23
     down, layer 0 query, layer 24 output and layer 0 key.
2. For the [isolated runs](../benchmarks/projection-rows-micro-2026-12-27.csv),
   seed NumPy with 9142370 and draw 8 rows of standard normal inputs at
   K = 512, 1536, 2048, 4096, 6656 and 19968 in order. Round to BF16.
   Use one command buffer with barriers per measurement. Repeat the
   six projections nine times for Qwen4, three for Glimmer. Use
   widths 2–4 and 2–5 respectively. Rotate the nine libraries through
   all starting positions, then reverse the orders. Discard pair 0.
   Compare median paired ratios for the sum at 3 and 4 rows on Qwen4
   and 2 through 5 on Glimmer. Rank by their geometric mean, requiring
   six nominal pairs per sum, less than 0.8% regression per model and
   at most 3.5% per width. Prefer a simpler loop within 0.4 percentage
   points. The variants are described in the experiment.
3. For Qwen4 use steps 4–6 of the [routed trial](#comparing-routed-q4-products).
   For Qwen3 0.6B 4-bit, take the first 2–5 IDs of its module prompt,
   no thinking. Dump scores for 12 greedy steps per input.
4. For Glimmer use `mlx-community/Muse-Glimmer-1.5-30B-oQ4e` and
   Meta's INT4 assistant (file manifests `65670994b5b3d2c1` and
   `603fcb705ff4bbea`), BF16 prompt and KV, chunk 512, capacity 8192,
   `xhigh`, five target rows at most, no bulk copies, reuse or parking.
   Use proof, module and reason in [CASES](../tools/router_bench.py).
   For copy use the following Python expression.

   ```python
   "Reproduce these rows exactly, in their existing order. No introduction.\n" + "\n".join(
       f"case {i:03d} : tank[{i%21}] = {3+i*7};" for i in range(42))
   ```

   Compare `row_file` and all IDs at 33 outputs each, plain and assisted.
   Sample proof at temperature 1, top 64, top-p 0.95, seed 63879.
   Then time 65 greedy IDs each, assisted, in six fresh process pairs.
   Alternate the launch order. The fixed budgets include reasoning and
   may pass a stop ID. They test generation speed and exact arithmetic.

## Comparing routed Q4 products

The [routed expert trial](experiments.md#unpacking-routed-q4-weights)
compares `5b5c29a3d298` with a change to the routed projections in
`src/stages.metal`. Build `build/stages.metallib`, `build/stage_device.dylib`,
`build/chat_cli`, `build/stream_cli` and `build/quench-server`. Use a fresh
directory per library. Put the identical stream and server executables
beside each library as [verifier selection](#comparing-verification-arithmetic)
depends on the path. Use the 35B oQ4 checkpoint (`4a310e4f2c6c0590`) and
DFlash2 r12 (config `62812584d0cb`), with automatic verification.

1. Run the stage checks in an [exclusive GPU window](../AGENTS.md).
   `StageTest.test_routed_q4_matches_separate_projections` compares
   both down kernels and the intermediate BF16 values against the
   separate projections of the same odd-offset data.
2. For the isolated comparison map gate, up and down including scales
   and biases from `mlp.switch_mlp` at layers 0, 7, 19 and 31 with
   their original byte offsets. For each width 1–8 compare all BF16
   results at eight sets of routes per library. Include disjoint
   routes, identical expert sets in different orders and partial
   overlaps. Use NumPy generator seed 20261227 for the inputs and
   routes. Guard each output with 64 extra BF16 words.
3. Time one submission of 40 successive gate/up and down dispatch
   pairs, with a barrier between dispatches. Cycle through the four
   mapped banks. For rows 1, 3, 4, 6 and 8 use the combined down
   kernel and at three also test parallel down. Per width, cycle
   through seven starting positions then reverse each order.
   Exclude pair 0 for warm-up. Compare the sum of GPU times for
   widths 3, 4, 6 and 8 with combined down. Discard candidates with
   a median paired loss above 2.5% on any of the six shapes.
   Test the winner on complete generations separately.
   In the CSV, `scalar` shares the old products, `lanes` uses byte
   vectors, `masks` uses paired integer masks, `packed` uses exact
   binary16 extraction, `byte` masks the packed bytes and `pair`
   shares loads for adjacent rows with equal expert IDs.
4. Use the [draft prompts](../tools/router_bench.py) in `CASES` order
   with thinking off and `tests/stream_cli.c`. No reuse or parking,
   chunk 2,048, capacity 8,192. Use 257 output IDs per prompt with
   r12 at up to eight rows and BF16 KV. Separately use 129 output
   IDs for module, reason, prose and copy with MTP and NVFP4 KV.
   Use one warm-up pair, then alternate launch order in fresh
   processes. Compare every output ID and draft count. Sum prompt
   to first ID, decode wall and decode GPU intervals separately.
   Process wall, CPU and peak footprint include opening the engine.
   The ID hash is the first 16 hex digits of SHA-256 over the output
   arrays keyed by prompt as compact, sorted JSON.
5. For score equality, use plain BF16, capacity 16,384 and the first
   6, 31, 1,023, 2,051, 4,097 and 8,193 IDs of the repeated copy
   prompt. Compare all 248,320 scores at each of 32 steps. With
   r12 sample letter for 64 IDs using seed 42, temperature 0.7,
   top 20, top-p 0.95, presence 1.5 and repetition 1.2. Pause after
   19 IDs, run proof for 12 and resume. Compare the joined output
   with uninterrupted generation and repeat with prefix reuse.
6. For HTTP run [coding_bench.py](../tools/coding_bench.py) with all
   four prompts and its normal limits. Use `--capacity 32768 --chunk 2048
   --kv-cache bf16 --no-autotune --keep-warm 0 --dflash DRAFT
   --dflash-max-rows 8 --bulk-copy` and `--record` in a new absolute
   directory. Compare the recorded IDs, text, reasoning and finish
   reasons on both sides. Reverse the launch order for pair 2.

Use only pairs with nominal thermal readings at both process endpoints,
normal pressure and no new swap-outs. For the fixed lengths also require
nominal readings at every request endpoint. For the isolated timings
check thermal state on both sides of each submission.


## Verifying target repetition penalties

For [the penalty trial](experiments.md#repetition-on-speculative-targets)
compare `477a00989366` and the patch with the [target sampler setup](#timing-the-target-sampler)
and the same 128-row host file. Build each revision's own host driver.
Use the Qwen4 35B oQ4 with MTP (`4a310e4f2c6c0590`) and Inkling-2
Mini 4-bit (`d4d698423dbec738`). Leave the verifier on automatic.
Both CLIs must see the same adjacent Metal library.

- Add `--repetition` to the [GPU checker](../tests/target_sampling_gpu.py)
  for 26 plain requests per checkpoint. To test the old build, draw
  twice from each captured row with the same uniform and actual past IDs,
  once with the requested factor and once with factor 1. Compare the ID
  to both. Only compare score bytes between builds on the controls.
- For timings, take `penalty`, `top-k-20`, `full`, `repeat-first`,
  `repeat-short` and `repeat-wide` from `cases(build, model, True)`,
  in that order per prompt. Use 32 IDs, drafts on, BF16 KV, no dumps.
  Follow the same paired order and exclusions as below. The first
  three settings per prompt make up `control`, the other three
  `repeat`. Each sum covers six requests. Hash the output arrays
  keyed by case name as compact JSON with sorted keys using the first
  16 hex digits of SHA-256. The host hash covers the nine driver hashes
  keyed by setting.
- Separately exercise Qwen4 MTP with BF16 and NVFP4 KV, DFlash2 r12
  with BF16 and Inkling DSpark with BF16. Use all eight repetition cases,
  interrupt the first wide reply at 11, run eight IDs on the other
  prompt, resume and compare with the uninterrupted reply. Use
  `hold=3` on the second short case for constrained redraws. Repeat
  that prompt with reuse for 12 IDs at factors 1, 1.2, 1.2, 1.
  In an untimed probe log each penalized target call's inputs and
  result. Check both bitsets plus accepted IDs against the prompt and
  output prefix, rebuild the masked distribution by stable sort, and
  replay the [acceptance and residual draws](https://proceedings.mlr.press/v202/leviathan23a.html).
  Compare output IDs with the uninstrumented executable.

For the HTTP check set `--repetition-penalty 1.2 --capacity 4096
--kv-cache nvfp4 --no-autotune --keep-warm 0` and give `--record` an
absolute directory. Use greedy chat, presence 0, seed 42,
`enable_thinking: false` and at most 48 IDs. For each of four short
copies, four field lookups, a number sequence, a product and a strict
two-field JSON object, send 1, 1.2 and then omit the factor. Compare
prompt hashes, output IDs, content and finish reason. Score trimmed
text by exact match and JSON by parsed equality.

## Timing the target sampler

The [target sampler trial](experiments.md#ordering-the-target-distribution)
uses two separate measurements.

1. For the CPU measurement, capture every sixteenth row starting at
   zero from each 256-position `rows-*.npy` [verification replay](#comparing-verification-arithmetic),
   in prompt order. Concatenate the eight runs into a headerless file of
   128 × 248,320 little-endian BF16 logits (SHA-256 prefix
   `164f8ac2e3024593`). Run `make build/target_sampler_bench` and
   `build/target_sampler_bench ROWS.bf16`. On `e5b29adf2019`, copy the
   same bench source and link the old target and stream sampler objects
   and `score_groups.o`. Check all nine ID hashes. The driver times
   only the draws, with no shortlist or draft proposal. The host CSV
   gives µs per draw and wall time, CPU and peak RSS for the whole
   process including the file read.
2. For generation, build `build/stream_cli`, `build/chat_cli` and
   `build/stages.metallib`. Keep both stream executables beside the
   same library so automatic Qwen4 verifier selection is identical.
   [The GPU checker](../tests/target_sampling_gpu.py) takes the model
   directory and, for Inkling-2, `--inkling`. First use `--dry-run`.
   In an [exclusive window](../AGENTS.md), run
   without that flag for plain BF16 score capture and full-sort replay.

For timing, pass `cases(build, model)` to `run_session` in order,
without the dumps. Use BF16 KV, capacity 2,048, chunk 512, parking
off and the stream CLI's default drafts. Each of the two prompts has
nine settings at 48 generated IDs each. Check all output IDs and
proposal and acceptance counts. For both measurements use fresh
processes. For generation do one pair on Inkling-2 and one on Qwen4
at each repetition. Exclude pair zero for warm-up and reverse the order on
each of six pairs per model. Keep a pair only if both launches have normal
pressure, nominal thermal readings at every recorded endpoint
and no new swap-outs.

The generation CSV sums the engine's time to first ID and decode time
for each request. `penalized` covers the ten requests with presence
and either no top-k or k = 512. `top_p` covers two with top-p alone.
`controls` covers the remaining six with k = 20, k = 64 or a full
unpenalized draw. Columns ending in `_2_ms` sum one setting across
the two prompts. Decode time excludes the first ID. Process wall and
CPU include opening and closing the engine. Peak is lifetime physical
footprint. Metal and scratch give the largest reported allocations
within the launch.

## Timing full-distribution draws

For the [ID-order run](experiments.md#sampling-in-id-order), repeat the
[penalties protocol](#timing-both-sampling-penalties) against
`9b6e406706db`, replacing `--penalties` with `--full` on the CPU driver.
Use the same two pinned prompts, server flags and six alternating pairs.
Send `cases(full=True)` from [the checker](../tests/penalty_gpu.py) and
pass `--full` to both its dry run and its independent GPU check.

Each launch now serves 16 requests. `hot` sums the ten without top-k
or a nucleus cutoff. Two of those use min-p. `bonus` sums the two top-64
requests with negative presence. `control` sums the four remaining
top-64 requests with and without min-p. The last group also checks that
the previous optimization for nonnegative presence still works.

The separate `full-640` CPU rows use 640 draws per case. They give the
two selected revisions from a three-way rotation including a version with
only the shorter scan. The order rotates three times, then repeats with
each order reversed. These runs used the Mac CPU with an idle server.
The primary 80-draw and HTTP comparisons ran in the exclusive window.

## Timing both sampling penalties

Use the same [CPU driver](../tests/logit_sampler_bench.c) on both
revisions. Build each revision with its own link rules. For the
[December 27 comparison](experiments.md#grouping-penalized-scores),
the baseline was `53873704294e`. Run six fresh pairs of each command,
reversing the order each pair.

```sh
make build/logit_sampler_bench
build/logit_sampler_bench 80 --penalties
build/logit_sampler_bench 80
```

Check every ID hash. The first batch (`both`) starts from 4,096 prompt
IDs. The second (`standard`) starts empty. Each column headed by the
vocabulary size gives the mean ns per draw over all 80 draws after four
warm-ups. The digest covers the ordered array of vocabulary, case and
ID hash triples.

Use [the same Qwen3 weights and server flags](#checking-field-meanings)
for the HTTP check, with one absolute recording directory per process.
Build `all build/stages.metallib build/chat_cli build/stream_cli` and run
`python3.15 tests/penalty_gpu.py "$MODEL" --dry-run` before reserving the GPU.
Send each body from [`cases()`](../tests/penalty_gpu.py) in order with
`model` added, in six alternating pairs of fresh servers. Verify the
settings in the server log, zero reuse, the prompt hash, input and output
counts, every output ID, text and finish reason. The digest covers those
fields in case order, starting each row with the prompt label and mode.
Both digests use SHA-256 of compact ASCII JSON without a newline.

HTTP times include opening a connection through reading the entire reply.
`hot` sums mixed, negative and min-p across both prompts. `all` sums the
untruncated draws with both penalties and `control` sums top-k, repeat
and plain. Process wall time includes startup, requests, a 200 ms drain
delay and shutdown. CPU time and peak resident bytes come from `wait4`.
Check thermal state, memory pressure and swap-outs around each process.

In the same [exclusive window](../AGENTS.md), run the script without
`--dry-run` on the candidate. It needs NumPy. This separate check draws
80 IDs even past a stop, replays each from the full BF16 row, and checks
the interrupted and resumed replies. Keep score dumps out of timings.

## Timing constrained token selection

Use the [same two checkpoints and server flags](#checking-field-meanings)
as the field test. For the [December 27 comparison](experiments.md#skipping-rejected-token-prefixes),
build both revisions with the same `tests/mask_bench.c` and its link rule
in `mk/structured_output.mk`. The original was `8c9e045`. Keep assertions on.

```sh
make build/mask_bench build/logit_sampler_bench
build/mask_bench "$MODEL" > answers.bin 2> timings.csv
build/logit_sampler_bench 80
```

Alternate the launch order in eight fresh CPU pairs per vocabulary and
four pairs of the unrestricted sampler. Compare `answers.bin` byte for
byte. It holds the mask words and the three ID sequences per case. Check
all 18 unrestricted ID hashes too. After the one-time vocabulary setup
in ms, each timing row gives the case, vocabulary, allowed count, calls
per stage and mean µs for mask construction, greedy search, a seeded
stream draw and a Qwen4 target draw. The row uses 512 repeating positive
BF16 values and top-k 20, top-p 0.9, temperature 0.7. These are CPU costs
when a first pick is refused. They exclude the forward pass.

For HTTP, use four fresh pairs per model with identical Metal libraries.
Run the [server](server.md) and GPU checks in an [exclusive window](../AGENTS.md).
Use zero-based entries 0, 1, 8, 11, 12 and 15 from `cases()` in
`tools/schema_prompt_cases.py`, each with `body("default", ...)` then
`body("on", ...)`. For entries 1, 8 and 15 set temperature 0.6, top-k 20,
top-p 0.95, presence penalty 0.15 and seed 17. Finish with “Name six
rivers in Europe and give one fact about each.” twice without a schema,
thinking off, 64 output tokens, top-k 20, top-p 0.95, seed 17 and
temperatures 0 then 0.6. Compare prompt hashes, counts, all output IDs,
text, stop reasons and scores. HTTP times sum the requests in each group,
including connection setup. Launch wall time includes startup, probes
and shutdown. The server digest hashes the compact JSON array of the 14 output ID arrays. CPU and peak RSS come from the child process. RSS excludes
some GPU allocations and cannot establish total model memory use.

For an independent greedy check, build `build/chat_cli build/stream_cli
build/stages.metallib` and run `python3.15 tests/constraint_gpu.py "$MODEL"
--copy-gram 8 --max-tokens 160 --check-scores` in that window. It also
checks seeded replies, drafted blocks and a pause/resume.

## Comparing picked attention

Build `make stage-probe build/quench-generate build/chat_cli` on the Mac.
Keep each revision's `build/stages.metallib` under a different name.
Use the same native probe, generator and Python 3.15 environment with
NumPy and MLX for all runs. Check every fixture on the CPU first.

```sh
python3.15 tools/picked_attention_bench.py partials.jsonl before.metallib single.metallib --dry-run
```

Repeat without `--dry-run` in the [exclusive window](../AGENTS.md).
The driver compares all bytes, including empty partitions, after a warmup
and after 17 timed submissions. Reject a maximum absolute error above 1e-5 for normal inputs or 1e-3 for extreme scores on the sampled heads. Each submission repeats the same dispatch
24 times for up to three rows and 12 otherwise, with barriers between
writes. Compare medians per dispatch. GPU time is the Metal interval.
Wall time covers encoding through completion. CPU time is the process
clock around the submission. The double-precision check combines the
partial numerators and normalizers for heads 0, 7, 8 and 15 of the first
and last rows, then compares with a direct softmax over the chosen keys.

For the [December 27 comparison](experiments.md#sharing-the-qwen4-attention-loop)
we used four libraries in the order before, shared, single, split. Rotate
the sequence before, shared, split, single by adding one to each index
modulo four each round. The two-library command above alternates order.
A mismatch fails the probe after saving the results for diagnosis.

For model checks use the [same Qwen4 weights](#checking-field-meanings).
Render one user message with `enable_thinking` false using `build/chat_cli`.
The following Python builds the two prompts.

```python
def prompt(mtp):
    task = ("Write a Python function to parse this log, find anomalous records and test it." if mtp
            else "Identify any missing numbers and summarize the log in 15 sentences.")
    lines = (f"Sample {i:04d}: pH {65+i%11:d}/10, temperature {22+i%5} C, nitrate {3+(i*7)%31} mg/L.\n"
             for i in range(195 if mtp else 109) if i % 39 != 5)
    return "These are numbered water readings.\n" + "".join(lines) + task
```

Use fresh `build/quench-generate MODEL --ids-stdin --tokens 257 --chunk 2048
--no-autotune --kv-cache PRECISION --metallib LIBRARY` processes. Test
`bf16` and `nvfp4` separately. Add `--mtp 0` for the 3,201-ID prompt
and leave the default depth of two for the 5,704-ID prompt. Check all
257 generated IDs within each workload. Decode rate uses 256 IDs over
decode wall time. First-ID time excludes load and setup. CPU time and
peak footprint cover the child. The CSV hashes compact JSON arrays of
IDs using SHA-256. Check thermal state, pressure, swap-outs and accuracy
before reporting performance.

## Checking field meanings

Use `python3.15 tools/schema_prompt_cases.py` to write 80 JSON lines
per checkpoint. Keep `expected` out of the request. In an
[exclusive window](../AGENTS.md), run one local server at a time
with `--no-autotune --no-reuse --capacity 4096 --chunk 512 --keep-warm 0
--temperature 0 --record "$ABSOLUTE_PRIVATE_DIR"`. Use a fresh recording
directory for each model. Send each `request` in order with the served
model name added to `/v1/chat/completions`. The four modes rotate within
each case. All use greedy decoding, seed 70, thinking off and an 80-token
limit. Check for a normal stop and zero reuse. Parse the answer, check
the exact two keys and membership in their enums, then compare each
value to the answer key. Score both fields together as one correct case.

The [December 27 run](experiments.md#showing-the-reply-schema-to-the-model)
used BF16 KV on a 48 GiB M5 Max running macOS 27.3. Pin the weights by
concatenating the lowercase SHA-256 hex digests of the safetensors files
in filename order without separators and hashing that ASCII string with
SHA-256. The tokenizer column gives the first 16 hex digits of its SHA-256.

| Checkpoint | Weight fingerprint | Tokenizer |
| --- | --- | --- |
| `Qwen3-0.6B-4bit` | `94e2b4b5e11ca6a622562b421ef85d8fbcd496dab5c9fc71f8eb96390e43b14d` | `aeb13307a71acd8f` |
| `Qwen4-35B-A3B-abliterated-oQ4-mtp` | `875a36d8a048d149db7dee9c2f62a18eb04660a9e5c34fccdbc8d6ed25b2f345` | `0962a705e31bbe4a` |

In the CSV, `ms` measures from before opening the HTTP connection to the
last byte of the response. The prompt hash is the recorder's first eight
SHA-256 bytes over the prompt IDs. `output_sha256` hashes the compact JSON
array of generated IDs, with no spaces or newline. Compare complete ID
arrays and prompt hashes for default against off, and on against manual.
Keep recordings private.

## Timing schema compilation

Build `make build/json_grammar_test` at both revisions on the same Mac.
Keep separate copies as `$BEFORE` and `$AFTER`. Run the
[driver](../tools/schema_bench.py) from the candidate checkout.

```sh
python3.15 tools/schema_bench.py "$BEFORE" "$AFTER" --dry-run
```

Repeat without `--dry-run` inside the [exclusive benchmark window](../AGENTS.md)
and save the driver's standard output as CSV. Each arm gets one untimed
smoke test. Four pairs per case alternate process order. Require all 88
rows, matching input and output hashes, and paired nominal thermal state,
normal pressure and no swap-outs. Compare medians for wall and CPU time
separately. Use the maximum of the child peak resident sizes (bytes on macOS).
The timed child reads a prebuilt `[schema, texts]` line, compiles the schema
and tests the texts. The small control repeats its line 500 times per child.
`numbers` interleaves the integers 0 through n² − 1 by residue modulo n in
n required tag enums. `overlap` repeats one value in the last two choices.

## Reading the trial data

Start with [reproduction and exclusions](archive/engine-audit.md#reproducing-the-service-trials). The file dates mark the series. Use the recorded build, prompt and timing boundary to identify a comparison. Keep excluded attempts for correctness and exclude the whole affected pair or round from speed comparisons.

| Data | Compare within | Common mistake |
| --- | --- | --- |
| [Inference](../benchmarks/next-inference-2026-12-31.csv) and [answer digests](../benchmarks/next-answers-2026-12-31.csv) for the December 31 prototypes | Pair by workload, model, KV, expert budget and run. [Arm definitions](performance-trials.md#how-to-read-the-runs) vary by experiment. | A matching final row does not test all earlier score rows. |
| [Planning](../benchmarks/next-planning-2026-12-31.csv) and [expert slots](../benchmarks/next-slots-2026-12-31.csv) | Compare within one series and set of simulated limits. [Settings](performance-trials.md#planning-time) | A plan for an 8 GiB Mac supplies no timing on that Mac. |
| [Encoding](../benchmarks/next-encoding-2026-12-31.csv) | Match each checkpoint and case. [Timing boundaries](performance-trials.md#tokenization) | The batch digest spans seven cases. RSS covers the whole process. |
| [Repair runs on larger models](../benchmarks/repair-runs-2026-12-30.csv) | One row per run. [Three models](experiments.md#graded-repairs-on-larger-models) at 1,024 output tokens per request. `files_correct` counts correct final files whatever the closing reply. | The mlx-lm row is incomplete, and its tool parser removed the indentation the tasks need. Don't use it as a score. |
| [Qwen4 repairs with 8-bit prompts](../benchmarks/repair-runs-2026-12-31.csv) | One row per run, with a `prefill` column. [BF16 and 8-bit](experiments.md#qwen4-graded-repairs-with-8-bit-prompts) at 1,024 output tokens per request. | Thermal state differed between runs; don't use the client times as a speed comparison. |
| [Repair runs](../benchmarks/repair-runs-2026-12-29.csv) | Match `stock` and `candidate` within workload, suite and run number. [Qwen3.5 4B](experiments.md#coding-regressions-and-prompt-reuse) used 256 output tokens per request, [Qwen3.8 GGUF](experiments.md#four-gguf-repairs) used 512. | Use `timed_pair=1` only for client timing. Thermal 0 is nominal, 1 is fair. Exclusions apply to the pair. `peak_bytes` samples the server process. Competitor footprints can exclude worker processes. |
| [Tool context](../benchmarks/tool-context-2026-12-29.csv) | Sum `client_s` and `uncached_tokens` over four turns per run. Compare `stable=0` with `stable=1` within pair 1 or 2. | [Post-merge verification](experiments.md#file-reads-with-a-changing-catalog) has no baseline. `first_token_s` measures the first streamed fragment. |
| [NemoChonk drafts](../benchmarks/nemochonk-mtp-2026-12-29.csv) | Compare the same prompt and weight layout across [draft policies](experiments.md#mtp-drafts-from-nemochonks-own-head). | One run per setting. The 22 GiB expert budget changes residency. The oQ4e test covers the head layout only. |
| [Expert retention](../benchmarks/expert-keep-rules-2026-12-29.csv) and [KV selection](../benchmarks/kv-block-selection-2026-12-29.csv) | Compare rules within a trace and memory budget, or KV choices within a prompt. | [Recorded expert picks](experiments.md#which-experts-to-keep-in-memory) measure cache behavior. [KV trials](experiments.md#december-29-2026-old-kv-blocks-and-3-bit-kv-on-llama-31-8b) simulate Llama 3.1 8B in mlx-lm and report accuracy only. |
| [Lean launch profiles](../benchmarks/optimize-lean-2026-12-29.csv) | Match a model's `a1` with `b1` and `a2` with `b2`. A uses coding defaults, B uses Lean defaults. Check `requests_sha256` for identical requests and `trace_sha256` for identical prompt hashes and output IDs. | Only Qwen4 ran all 100 tasks in [this trial](experiments.md#reasoning-defaults-for-lean). `http_s` excludes startup and grading. Repeats reuse the same tasks. |
| [Lean runs](../benchmarks/lean-runs-2026-12-29.csv) and [pairs](../benchmarks/lean-pairs-2026-12-29.csv) | Match task selection, attempt count and [weight pins](../benchmarks/lean-weights-2026-12-29.csv). [Paired trials](experiments.md#paired-trials) vary specific request or engine settings. | Rows ending in `-r` already include the first round. The [Qwen4 baseline](experiments.md#lean-proofs-with-one-retry) used MTP with reasoning off, unlike the optimizer trial. |
| [Parallel Qwen4 expert down](../benchmarks/qwen4-parallel-down-2026-12-28.csv) | Match case and pair. Exclude pair zero and keep copy separate. | [Default MTP](experiments.md#qwen4-parallel-expert-down-in-default-mtp) compares stock with `carry` at three rows. |
| [Qwen4 experts at one and two rows](../benchmarks/qwen4-small-experts-2026-12-28.csv) | Match mode, case and pair. Exclude pair zero. | [Default MTP](experiments.md#qwen4-experts-at-one-and-two-rows) used the same parallel down kernel in both builds. |
| [Qwen4 projections at three and four rows](../benchmarks/qwen4-projections-2026-12-28.csv) | Match case and pair within `warm` or `profile`. | Keep [copy, primers and profiles](experiments.md#warm-decode-and-verification) out of the pooled non-copy comparison. |
| [Five Qwen4 drafts](../benchmarks/qwen4-drafts-2026-12-27.csv) | Match draft to r12 within prompt and round. | Use the [matched subset](experiments.md#five-qwen4-dflash2-checkpoints) for each comparison. |
| [Qwen4 PLE reads](../benchmarks/qwen4-ple-2026-12-28.csv) and [HTTP](../benchmarks/qwen4-ple-http-2026-12-28.csv) | Match mode, case and pair across all three builds. Exclude primers and triples with any `clean=0`. | The [cold series](experiments.md#measuring-cold-ple-rows) isolates embedding tables. The HTTP checks share the file cache. |
| [Qwen4 narrow projections](../benchmarks/qwen4-narrow-2026-12-28.csv) and [HTTP](../benchmarks/qwen4-narrow-http-2026-12-28.csv) | Match case and round (`pair`) in file order. HTTP `idx` identifies the server. | [Compare each order separately](experiments.md#narrow-qwen4-projection-arithmetic). Use HTTP only for output parity. |
| [Qwen4 narrow schedules](../benchmarks/qwen4-narrow-2026-12-26.csv) | Match prompt and round. | Separate [profile timings](experiments.md#narrow-qwen4-verification-schedules) from ordinary runs. |
| [Qwen4 16-row verification](../benchmarks/qwen4-verify16-2026-12-26.csv) | Match case and pair. | Exclude [reference proposals](experiments.md#reference-proposals) and check how many wide passes ran. |
| [Qwen4 verification widths](../benchmarks/qwen4-width-2026-12-26.csv) | Pair each policy with stock on case and round. | [Exclude divergent outputs](experiments.md#trained-qwen4-verification-widths) and separate repeated text. |
| [Qwen4 single rows](../benchmarks/qwen4-rows-2026-12-26.csv) | Match case and pair, including all IDs. | Check [single-row counts](experiments.md#trained-qwen4-single-row-routing) before crediting the policy for throughput. |
| [Trained Qwen4 router](../benchmarks/qwen4-trained-2026-12-26.csv) | Match case and pair. Read `learned` as calibrated. | Check [actual MTP use](experiments.md#trained-qwen4-dflash2-and-mtp-router) before attributing speed to the trained score. |
| [Qwen4 router](../benchmarks/qwen4-router-2026-12-26.csv) | Match policy, case and pair. Check every ID and compare only eligible pairs. | The [online router](experiments.md#online-qwen4-dflash2-and-mtp-routing) can keep DFlash2 throughout a request. Read the MTP counts. |
| [Qwen4 blocks](../benchmarks/qwen4-blocks-2026-12-26.csv) | Compare paired stock and replay times on matching IDs. Check the [schedule and timing limits](experiments.md#qwen4-draft-selection-with-hindsight). | Forced probes measure candidate costs. Their decode times do not measure generation speed. |
| [Qwen4 scoring](../benchmarks/qwen4-score-bands-2026-12-18.csv) | Compare the same input, cache and pair. Use `kept=1` for timing. The [protocol](memory-planning.md#bounded-index-scoring) gives build hashes and flags. | Scratch is part of the Metal allocation. Adding the two counts it twice. |
| [Service](../benchmarks/service-2026-12-13.csv) | `final-local-long` compares [#135](https://github.com/DeeStiz/quench/commit/5eee8e78d0a68c1e07a4c825940954d5b1f0f537) and [#179](https://github.com/DeeStiz/quench/commit/6378426b520c122c7a40f901d7d61e66930db522) at 65,532 IDs. `final-comparison` compares [#179](https://github.com/DeeStiz/quench/commit/6378426b520c122c7a40f901d7d61e66930db522) and oMLX at 65,536. Filter `eligible=1` and separate cold and warm phases. | `ttft_ms` begins at request submission. `process_first_ms` starts at launch and may refer to the greeting. |
| [Replay](../benchmarks/replay-2026-12-13.csv) | Match the step in each sequence and check cached IDs, image hits and reply hashes. | An immediate retry and a return after other conversations exercise different state. |
| [Decode](../benchmarks/decoding-2026-12-13.csv) | Match task, precision, head and copy policy. The 256-ID runs time 255 transitions after the first ID. | Comparing rates without matching the generated ID hashes can reward a different answer. |
| [Trellis prefill](../benchmarks/trellis-prefill-2026-12-14.csv) | Compare paired first-ID times on the same checkpoint and prompt with both rows eligible. | The loaded chat server has a different context capacity and time boundary. |
| [Trellis](../benchmarks/trellis-2026-12-14.csv) | Group the 128-ID runs by prompt and model. Compare DFlash2 and batched MTP output hashes with that model’s plain control. | The three models can generate different text. Metal bytes include file mappings. |
| [Startup](../benchmarks/startup-2026-12-14.csv) | Compare open time within each adapter and KV format. Exclude priming and excessive reads. | Warm-file engine opening omits HTTP startup and tokenizer costs. |
| [Task quality](../benchmarks/quality-2026-12-14.csv) | Group the eligible ten tasks by build and effort. Count strict passes and sum all turn times. | Three effort settings reuse the same ten tasks. Timing and correctness can move independently. |
| [Trellis tasks](../benchmarks/trellis-tasks-2026-12-14.csv) | Compare oQ3h, oQ4h and abliterated oQ4 on the same ten low-effort tasks. | Separate strict pass rate, token count and time. |
| [EmbeddingGemma 2](../benchmarks/embeddinggemma-2026-12-18.csv) | Compare CPU vs Neural Engine preference within scored pairs (pair 0 is cold cache). | RSS and sampled footprint exclude accelerator memory. |
| [Gemma 4 experts](../benchmarks/gemma-experts-2026-12-18.csv) | Compare paired first-ID time and scratch per prompt length on 26B-A4B (`25fcaf1` vs fused gather/GeGLU). | Exclude pair 0 warmup and thermally unstable pairs. |
| [NemoChonk attention](../benchmarks/nemochonk-attention-2026-12-18.csv) | Compare synthetic stage wall µs/dispatch per shape and row count (1 vs 64). | Excludes projections, cache updates and full model overhead. |
| [NemoChonk decode](../benchmarks/nemochonk-decode-2026-12-18.csv) | Compare eligible paired 96-ID runs holding `qwen35_cli` fixed across metallibs. | Pair 0 is warmup; exclude pairs with memory pressure. |
| [Qwen3.5 attention](../benchmarks/qwen35-attention-2026-12-18.csv) | Compare `q35_attention` stage GPU/wall times per shape and head width. | Narrower heads keep the runtime loop and should sit near 1.0×. |
| [Qwen3.5 shared decode](../benchmarks/qwen35-shared-2026-12-18.csv) | Compare paired 48-ID runs on 0.8B and 4B across prompt lengths. | Discard pairs with thermal changes or swapouts; check ID hashes. |
| [Seven models](../benchmarks/models-2026-12-22.csv) | Compare within one model and prompt length. `copy_drafts` is 1 where copied drafts were allowed. | mlx-lm is timed on its second pass over the prompt, Quench in a fresh process. |
| [Qwen3.5 decode kernels](../benchmarks/qwen35-decode-2026-12-22.csv) | Compare within one model, prompt and token count. `build` is `main` or `branch` for Quench, and `copy_drafts` is 1 where copied drafts were allowed. | mlx-lm is timed on its second pass over the prompt, Quench in a fresh process. |
| [Gemma 4 weight formats](../benchmarks/gemma-formats-2026-12-22.csv) | Compare within one model. The `12b-` rows are copies of the 4-bit file in wider formats. The engine `main` is Quench before the change. | The 8-bit rows are from a later session. The 6-bit rows stop in round 2. |
| [Qwen3.8 weight formats](../benchmarks/qwen35-formats-2026-12-23.csv) | Compare within one model. Both are copies of the 4-bit file in wider formats. | One round each, with mlx-lm first. |
| [Qwen3 0.6B](../benchmarks/qwen3-2026-12-22.csv) | Compare within the file. `copy_drafts` is 1 where copied drafts were allowed. | mlx-lm is timed on its second pass over the prompt, Quench in a fresh process. |
| [Llama 3.2 1B](../benchmarks/llama-2026-12-23.csv) | Compare within the file. `copy_drafts` is 1 where copied drafts were allowed. | mlx-lm is timed on its second pass over the prompt, Quench in a fresh process. |
| [GLM-4.7-Flash](../benchmarks/glm-2026-12-23.csv) | Compare within the file. `copy_drafts` is 1 where copied drafts were allowed. | mlx-lm is timed on its second pass over the prompt, Quench in a fresh process. |
| [GLM-4.7-Flash prompts](../benchmarks/glm-prompts-2026-12-23.csv) | Compare within one `series`, prompt length and chunk. `unpack_from_rows` is the chunk size from which that build computes keys and values. | Series 2 stopped at its time limit, before the last `main` run. |
| [Coding requests](../benchmarks/coding-2026-12-22.csv) | Compare within one model and task. Times and speeds come from the server log, `answer_s` and `total_s` from the client. | Leave out `profiled=1`. A `finish` of `length` gave no answer. |
| [Splash on the coding requests](../benchmarks/coding-splash-2026-12-22.csv) | Compare `setup` values within one task. | The engines wrote different text. Speeds here are timed by the client, and in the coding requests by the server. |
| [Coding requests on three engines](../benchmarks/coding-engines-2026-12-30.csv) | Compare within one `window` and task. | Later runs in window 2 were warmer. The engines wrote different text. |
| [Qwen4 prompts in 8 bits](../benchmarks/qwen4-int8-prompts-2026-12-30.csv) | Compare `first_s` within one task. | The order was BF16, 8-bit, 8-bit, BF16, and the last run was warm. |
| [Accuracy of those prompts](../benchmarks/qwen4-int8-accuracy-2026-12-30.csv) | Compare a setup's KL with the row that adds one rounding step. | 128 positions a text. Greedy replies are BF16's own and favour it. |
| [Long Qwen4 prompts](../benchmarks/qwen4-long-prompts-2026-12-31.csv) | Compare `first_s` within one `series`. | `race` and `race-ahead` time servers after 40 s of rest. `builds` times the engine alone after 12 s. |
| [Qwen4 from GGUF](../benchmarks/qwen4-gguf-2026-12-25.csv) | See how the published Q3_K file compares with the oQ4 model and llama.cpp on six prompts. | One sample each in a fixed order, without thermal and swap records. Not evidence for a small difference. |
| [NemoChonk Nano MTP](../benchmarks/nemochonk-mtp-2026-12-26.csv) | Compare eligible pairs within a prompt at draft depth 3. Both first-round pairs saw swapouts. | [Timings and checks](experiments.md#december-26-2026-nemochonk-nano-gguf-companions). Blank difference indices mean all IDs matched. Pending means no final answer at 256 IDs. |
| [NemoChonk Nano and llama.cpp](../benchmarks/nemochonk-gguf-2026-12-25.csv) | Use pairs with `pair_eligible=1` and compare within each prompt. Includes all input and output IDs. | [Timings and checks](experiments.md#december-25-2026-nemochonk-nano-gguf-and-llamacpp). The engines diverge. Pending means no final answer yet at 256 IDs. |
| [Qwen3.8 27B and Muse Glimmer from GGUF](../benchmarks/gguf-iq3-2026-12-25.csv) | Compare the IQ3_S file with the 4-bit model within one prompt and draft setting. Complete output IDs, thermal state and swap are included. | One sample each, and two for Qwen3.8 on `code`. Drafted speed also depends on the text, which differs between the files. |
| [Fast math functions in the shaders](../benchmarks/shader-math-2026-12-25.csv) | Compare `strict` and `fast` GPU decode time within one model without drafts. Complete output IDs, order and thermal state are included. | The two libraries write different text on every model but Nemotron-H, so the drafted Qwen4 rows compare drafts and copies, not kernels. |
| [IQ codebooks](../benchmarks/iq-codebooks-2026-12-25.csv) | Compare `codebooks` within one window, model and draft setting. | Two or three samples each. In window 1 the second round of a process is the one used. llama.cpp reports its own times and no IDs. |
| [Products with packed GGUF types](../benchmarks/ggml-dense-2026-12-25.csv) | Compare types within one matrix size and row count. | Random weights and single matrices. The first sample of each line warms up. Not tokens per second. |
| [Speed history](../benchmarks/speed-history.csv) & [Trials](../benchmarks/trials.csv) | Historical Step 2 run summaries and individual samples across the December 7 baseline. | Do not compare directly across changed thermal states or KV precisions. |

Compare chat and agent runs between builds with [reasoning_compare.py](evaluation.md#comparing-two-builds). It reports flipped tasks and an exact McNemar p-value. On the 71-task suite, the smallest detectable difference at p < 0.05 is six one-way flips.

Use [lean_compare.py](evaluation.md#compare-and-choose-a-setting) on graded
Lean JSONL files. Record [server defaults](evaluation.md#compare-launch-profiles)
separately from request overrides. Report first passes, gains and losses
alongside time and tokens per accepted proof. When a run solves nothing,
cost per success is undefined.

For the earlier [fixed-ID baseline](archive/baseline.md) and [kernel gate](#kernel-gate), use their original controls. The [decision log](experiments.md) records which results carried forward.

## Core AI text embedding measurements

Use the [optional EmbeddingGemma 2 setup](server-lanes.md#local-text-embeddings) and its pinned Core AI checkpoint. After pausing consumers and draining the service, run the [benchmark](../tools/embed_bench.py) in an exclusive window. It takes a fresh output file.

```sh
make stage-probe build/quench_embed_lane.dylib
quench-build benchmark --consumers-paused -- sh tests/qwen35_gpu_guard.sh \
  python3.15 tools/embed_bench.py "$weights" build/embed.jsonl --pairs 4
```

On December 18, 2026 the 48 GiB M5 Max ran this test on AC power with macOS 27.2.1, LiteRT-LM v0.21.0 and LiteRT 2.5.0's Apple Core AI dispatch library. [Results](../benchmarks/embeddinggemma-2026-12-18.csv) include the first pair with empty compilation caches and four scored pairs. Each run used a fresh process. The order alternated. Both processes in every scored pair had normal memory pressure, zero swapouts and nominal thermal readings.

| Requested compute unit | Cached open | First call | Warm short | Warm long | Peak RSS | Sampled footprint peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 224 ms | 44 ms | 21.25 ms | 231.83 ms | 2,305 MiB | 258 MiB |
| Neural Engine | 462 ms | 54 ms | 5.11 ms | 14.69 ms | 1,161 MiB | 504 MiB |

The table shows medians. An empty cache took 6.34 s and 9.77 s to open respectively. Each call measured the lane's C API including tokenization and normalization to 768 dimensions. HTTP, model opening and JSON encoding are outside those call times. Each process embedded all inputs twice. The warm short value uses the median for the second pass through eight query and document pairs. The long value measures the second pass through one repeated sentence sample. Peak resident size and sampled process footprint count memory differently. Neither measures total accelerator memory.

Every pass ranked each paired document first. The lowest cosine to the first Neural Engine preference run exceeded 0.9999. Repeating the same text with the same settings gave cosine above 0.9999. Core AI controls placement per operation. These measurements cover the two preferences on this encoder only.

## Fast Qwen4 accuracy traces

Build `make all build/stages.metallib build/qwen4_trace.dylib`. Use the Python environment with NumPy and the [exclusive GPU procedure](../AGENTS.md). First save a pinned [oMLX reference](../tools/forward_reference.py) with `--boundaries`. Capture at least three more oMLX runs of the same prompt at other chunk sizes, feeding the reference's generated IDs with `--force-ids`. Give each run a fresh directory.

```sh
python3.15 tools/native_trace.py "$MODEL" "$REF" "$OUT" --chunk 2048 --kv-cache bf16
python3.15 tools/check_accuracy.py "$REF" "$OUT" --floor "$ALT1" "$ALT2" "$ALT3"
```

[The test driver](../tools/native_trace.py) first checks that its one-step replay of the normal generator's history picks every original ID. It then feeds the reference history and saves the native greedy choices, BF16 logits and each decode step's 40 layer boundaries and mixer output. The prefill contributes its final logits. Use another output directory with `--kv-cache nvfp4` to check compressed KV separately. The [extra graph stores](../tests/trace_graph.c) and [synchronous observations](../tests/trace_qwen4.c) are confined to the test library. Measure speed with the ordinary binaries.

## Qwen4 parking comparisons

[December 13 trials](archive/qwen4-sparse-trials.md) separate memory held by parked
states from process footprint. Compare identical prompt IDs, chunk boundaries,
draft settings and slot budgets. Include each previous answer when measuring
continuations. Omitting it exercises a fork. Check restored positions, output
IDs and draft counts before interpreting timing. Run `make parking-pages-test`
on the CPU. In an exclusive GPU window run `make park-test` with the reference
model or pass a DFlash2 directory as the final argument to
`tests/shared_parking_test.py MODEL build/stream_cli build/stages.metallib DFLASH`.

## Adapter comparisons

For [LTX-2.5 comparisons](media.md#reproduce-a-comparison), use the same seed, prompt, reference image and MP4 settings. Compare decoded audio and all frames. Report prompt encoding, video decode and total generation separately. Identify the encoder file, weight loading mode and prompt cache state. When measuring a hit, use a fresh process for the second run and compare the entire MP4 to the miss. For [sampler changes](media.md#m5-sampler), compare all eight steps, report step 1 separately from steps 2–8 and alternate which build goes first in each pair. Use `tests/ltx_compare.py` with `--step-logs` to check exact output and complete timings. Run the [synthetic matrix comparison](media.md#short-audio-projections) when changing the M5 matrix kernel. For [resident batches](media.md#resident-ltx-batches), compare each output with a fresh process at the same seed. Repeat a seed after changing it to check for state leakage. Separate prompt time, first and later clips, whole-process time and footprint between jobs. The single-run step log check expects one clip per log. For [initial images and audio](media.md#initial-images-and-audio), distinguish disk hits from fresh encoding and compare the combined decode wall time since audio and video overlap. Check a second seed and duration against the prior build. Track swap alongside RSS and physical footprint because direct Metal mappings can be underrepresented in process accounting.

Build `make build/quench-generate build/chat_cli build/stages.metallib`. Run [adapter_bench.py](../tools/adapter_bench.py) inside an approved exclusive benchmark window. Choose a new output file each time.

```sh
quench-build benchmark --consumers-paused -- python3.15 tools/adapter_bench.py "$INKLING" build/ink.jsonl --compare inkling --kv-cache nvfp4
quench-build benchmark --consumers-paused -- python3.15 tools/adapter_bench.py "$QWEN" build/qw.jsonl --compare qwen4 --dflash "$DFLASH" --kv-cache nvfp4 --chunk 2048
```

The default workloads use native chat rendering for code, arithmetic and repeated text. Pass `--ids FILE` with a JSON object mapping workload names to ID arrays for fixed fixtures or Qwen3.5. Omit `--compare` for plain generation. The harness hashes weights, the binary and Metal library before timing, alternates fresh processes in reverse order each round and records all prompts, outputs, thermal codes, swap counters, footprint, setup, prefill and decode. It exits nonzero on any ID mismatch. Inspect mismatches and host counters before using a timing result.

Run `make engine-abi-test` to verify the profiling bindings. For Qwen4 diagnostics, `tools/profile_prefill.py MODEL IDS --count 65536 --trace --kv-cache nvfp4 --dflash DIR` writes tab-separated `prefill` records to stderr for every chunk. Each interval is attributed to its first kernel. Profiling changes scheduling and disables PLE overlap. Measure normal client latency separately.

### Gemma 4 on source and documentation

[The December 27 study](experiments.md#gemma-4-on-twelve-fixed-continuations)
uses the 4-bit 12B Unified file. Pin both the model and the repository
revision. The run used MLX 0.32.5, mlx-lm at `0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d`, NumPy 2.5.5
and tokenizers 0.23.3. SHA-256 prefixes were `0d58feed0c98a69c`
and `5b00a1bcb596ce6e` for the two safetensors shards,
`fbc1c1cb48ed86ec` for the config and `cc8d3a0ce36466cc` for the
tokenizer. Use a new scratch directory
on each run. None of the score files belong in Git.

```sh
python3.15 tests/affine_reader_test.py
make build/qwen35_cli build/stages.metallib
REV=00eb49c5707ebb017c4c50a5f1a1465fbcb4dd4b
D=build/gemma-continuations
mkdir "$D"
python3.15 tests/gemma4_continuations.py corpus "$MODEL" "$REV" "$D/inputs.npz"
VECLIB_MAXIMUM_THREADS=2 STEPS=64 python3.15 tests/affine_oracle.py truth \
  "$MODEL" "$D/inputs.npz" "$D/truth.npz"
```

Drain requests and pause consumers for this [GPU step](../AGENTS.md#quench-working-guide).

```sh
quench-build gpu --consumers-paused -- env STEPS=64 python3.15 tests/affine_oracle.py decode \
  "$MODEL" "$D/inputs.npz" build "$D/scores.npz"
```

Back on the CPU, run the comparison.

```sh
python3.15 tests/gemma4_continuations.py judge \
  "$D/inputs.npz" "$D/scores.npz" "$D/truth.npz"
```

The [corpus](../tests/gemma4_continuations.py) starts each file at its first byte. For each of six prefix
lengths (51, 173, 541, 1,025, 1,551 and 2,137 IDs, including BOS),
one document and one source file supply 64 further IDs. The SHA-256
of the 12 complete sequences concatenated as little-endian 32-bit
IDs was `ebd3b372300045088f4cfbf8d91d118a70964985c84b88b9a169400934ab72f3`.
Both kernels score the same next ID at each position with the true
preceding IDs, capacity 8,192, chunk 2,048, BF16 KV and no drafts.
The first score per file is from prefill and must match exactly.
The other 756 scores count equally. The judge prints the negative
log probability (NLL) of the actual ID in nats and the number of
correct top guesses alongside the distance from the CPU FP32 pass.

The raw cases of December 22 used different continuations, generated
by the row kernels. To reproduce them, read the inputs of
[the original test](../tests/qwen35_decode_accuracy.py) at
`58252664d35a58d4b6161aa180e995c386ab7cec`, including the versions
of `docs/*.md` at that commit. Use the same revision for the chat
prompts in [the MLX driver](../tests/muse_glimmer_oracle.py). The
four lengths were 25, 28, 1,462 and 4,058. Keep the current raw
test separate. Its input changes when those documents change.

### Separating a model switch from the first reply

[December 27 results](experiments.md#where-time-goes-when-switching-models)
used `0670cc2d` on the 48 GiB M5 Max. The server had
`--capacity 4096 --no-autotune --strict-model --cache-tokenizers --keep-warm 0`
and `--record` in a fresh private directory. These were the local
checkpoints and the first 16 digits of the SHA-256 of each manifest.

| Alias | Model | KV | Manifest |
| --- | --- | --- | --- |
| nem | `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` | NVFP4 | `1d7905fe585f6c6e` |
| ink | `lmstudio-community/Inkling-2-Mini-MLX-4bit` | NVFP4 | `d4d698423dbec738` |
| qw | `Qwen4-35B-A3B-abliterated-oQ4-mtp` | NVFP4 | `4a310e4f2c6c0590` |
| tiny | `Qwen3-0.6B-4bit` | BF16 | `980c5d11a17ac40b` |

For the manifest hash, map each top-level filename ending in
`.safetensors`, `.json`, `.model` or `.jinja` to its SHA-256 in lowercase hex
and hash `json.dumps(files, sort_keys=True).encode()`. Keep the binary next
to its own metallib. Use an [exclusive GPU window](../AGENTS.md#quench-working-guide).

- **Rotation.** Start with nem and list ink, qw and an absent directory
  named missing as alternates. Use the [switch test](../tests/adapter_switch_test.py)
  for recovery, streaming and explicit selection. For the timed rotation
  use just the question `What is 2+2?`, 8 tokens, no thinking,
  temperature 0, seed 42. [Stream](../tests/server_test.py) ink, qw and
  nem in order, twice. On a third pass issue `POST /v1/models/load`
  before each request and measure that separately.
- **Controlled return.** Start each fresh server with tiny, list qw and
  missing as alternates. Use [the file cache probe](../tests/file_cache_gpu_test.py)
  with `drop=True` on the inactive qw folder only. Before the clock,
  measure how much of that folder is cached. Request qw, tiny and qw in
  order. No other cache resets. The first switch can include time to
  plan the alternate, which the server starts in the background.
  Compare **within** a visit type. On subsequent visits the plan
  and tokenizer are cached.

The [CSV](../benchmarks/model-switch-2026-12-27.csv) records seconds,
bytes and counts. One tag is one process. `pilot` runs chose the hint,
`pair` runs alternate two fresh servers. Modes 0–3 mean no hint,
`F_RDADVISEV`, `MADV_SEQUENTIAL` and `F_SPECULATIVE_READ`. Each hint
applied only to mappings at least 16 MiB, after `mmap` and before
creating the Metal buffer. Mode 1 split a span into ranges of at most
512 MiB, up to 64 per call with flags zero.

- `http` is selection time plus time to the first nonempty delta,
  excluding the cache probe. `held` is all cached weight-file bytes in
  the destination folder, including any CPU-only tables. `signature`
  hashes reasoning, content, finish reason, prompt hash, output IDs and
  draft counts. The last column gives accepted/proposed, accepted/proposed
  copies and copied blocks.
- `log_*` comes from the stock server log. For `probe` rows, temporary
  timers in `server_main.c` split planning from tokenizer lookup, closing,
  applying options and opening. CPU, disk bytes and page-ins (`ins`) are
  process deltas over replacement from `getrusage` and `proc_pid_rusage`.
  Footprint and lifetime peak are snapshots at its end. The counters
  include any concurrent background planning. Disk bytes and page-ins
  are different counters. A page-in can read many pages.
- In `stage_device.m`, sum time in `stage_map_file` excluding hints, in
  the commit and attach work of `ensure_residency` (`pin`), in
  `stage_compile_pipelines` when compiling new pipelines and in the
  warm command after ensuring residency (`dispatch`). The engine
  already reports binding, prewarm and the first ID. These are nested
  timers. Do not add the stage times to the engine times.

### Reading ahead on mapped weights

For [the follow-up](experiments.md#reading-ahead-on-cold-weight-mappings),
start with `edf15901` and use the machine, aliases, checkpoints, server
options, prompt and streaming settings [above](#separating-a-model-switch-from-the-first-reply).
Use a single metallib for all four arms. In this test, wait up to six
seconds for every listed model to have a memory plan in `GET /v1/models`
before taking a sample. No absent alternate or explicit selection in
the timed runs. Don't compare these times directly with the earlier study.

- **Controlled return.** One `start` pilot per arm, then `pair` runs.
  Begin with tiny. Invalidate cached pages of inactive qw only and
  check residency with the file cache probe. Stream qw, tiny, qw.
- **Rotation.** One `circle` pilot per arm starting with nem and
  requesting ink, qw and nem. In `trio` runs repeat those three requests
  once in the same process. Leave the cache alone. The second pass
  reuses tokenizer and plan information even when the checkpoint
  no longer fits in cache.
- **Arms.** `stock` is the base. `paced` is the current
  [hint](../src/mapped_read.h) followed by a residency commit after each
  advised span. `room` also required free pages to cover the span and a
  2 GiB reserve. `spare` kept that guard but omitted the early commit.
  Pick one using the pilots, then compare it to stock with fresh
  processes in alternating order. Start the first controlled pair with
  stock and the first rotation pair with the candidate.

The [requests](../benchmarks/mapped-load-2026-12-27.csv) and
[processes](../benchmarks/mapped-process-2026-12-27.csv) join on `tag`.
Use seconds, bytes and counts. `http` starts just before the streaming
request and ends at the first nonempty delta. `held`, `total`, system
free and file-backed bytes are pre-request readings. `disk` and `ins`
are deltas over the entire reply in the request table. Use
`proc_pid_rusage` v4 before and after the request for those and
take footprint, peak physical footprint and RSS at the end. The hashes
and `log_*` columns follow the preceding study.

Process wall time includes startup, waiting for plans, probes, requests
and shutdown. CPU and maximum RSS come from `wait4`. The last sample
before shutdown gives disk, page-ins and peak footprint. None of these
host memory counters alone measures GPU residency. Require nominal
thermals (0), normal pressure (1) and no new host swapouts for both
processes and every request in a timing pair. Check the full recording
against each row and compare every output ID per model.

In the same window run `stage_lifetime_test`, the switch test with an
absent alternate, and `tests/file_cache_gpu_test.py` on tiny and
`gemma-4-12B-it-4bit` (manifest `30c268f562b7a37b`). Compare both file
cache readings and generated IDs to the base.

## Existing oMLX measurements

The historical December 6, 2026 matched comparison below used an 18-core CPU, 40-core GPU M5 Max MacBook Pro, macOS 27.2.1, and a local oMLX build at `b7a08502be611891f2bfc18639f2b796825fcbb3`. The figures are medians for the Python 3.15.2 JIT-off arm, with two runs. The model was loaded, MTP and SSD embedding offload were enabled, prefill used 16-bit activations, packed KV was disabled, and the server had one request slot and a 28 GiB memory guard. “Cold” here means a prefix-cache miss with the model already resident. Model loading is a separate measurement.

The December 7 comparison uses oMLX `v0.8.6rc1` at `9f86abb`. A changed reference needs a new matched baseline. Keep these December 6 measurements separate.

| Workload | First visible token or tool delta | Decode throughput | Peak process footprint |
| --- | ---: | ---: | ---: |
| Short writing | 0.154 s | 158.86 tokens/s | 22.795 GiB |
| 8K coding, cold prefix | 1.671 s | 155.27 tokens/s | 23.519 GiB |
| 8K coding, warm prefix | 0.144 s | 177.76 tokens/s | 22.927 GiB |
| 64K tool retrieval, cold prefix | **13.413 s** | — | 25.846 GiB |
| 64K tool retrieval, warm prefix | 0.980 s | — | 25.013 GiB |
| 768-token guide, warm 64K context, one request | 0.334 s | **146.75 tokens/s** | 26.208 GiB |

The two cold 64K runs took 13.163 and 13.663 seconds. The 12.0-second goal would reduce that older median by about 10.5%. Cold and warm tool requests returned the expected call in all seven runs across the three comparison arms, and measured runs produced zero host swapouts. The [Q6 sizing table](qwen4.md) uses a separate two-slot study with affine 8-bit KV. Those footprints estimate the effect of larger weights under that study’s settings.

### Capture reference inputs

Run the capture with the installed TokenAI oQ4 checkpoint and a Python 3.15 environment containing the publisher tokenizer’s dependencies. The verified versions are Transformers 5.25.1, tiktoken 0.14.0, and tokenizers 0.23.3. Choose an existing output directory outside Git and the checkpoint. For example, from the repository root:

```sh
HF_HUB_OFFLINE=1 python3.15 tools/capture_inputs.py "$HOME/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp" "$TMPDIR/qwen4-inputs.json"
```

The command verifies the seven metadata and tokenizer fingerprints before importing the publisher tokenizer, hashes all seven shards with bounded reads, and saves a single JSON manifest atomically. It records the original messages and tools, client and encoder options, rendered chat, and exact token IDs for plain Unicode text, default and disabled thinking, multi-turn chat, and a tool follow-up. It also records the oMLX revision used for the timing run. Tokenization is offline and needs no model server. The December 7 run used this manifest for four short activation fixtures and captured stage boundaries on a separate 64K serving request. Speculative draft replay remains pending. [Capture and replay](archive/kernel-gate-run.md#reproduce-the-run)

### Repeating the comparisons

- **Matched 64K tool latency.** Repeat the [paired test](archive/engine-audit.md#reproducing-the-service-trials) with the [fixture and serialization flag](archive/dflash-performance.md#65536-token-tool-request). Compare the same KV precision, prefix state and output budget. Measure from the client through the first correct tool fragment. Report setup, first ID, peak memory and warm reuse separately. Profile routed experts and sparse attention by chunk in separate diagnostic runs.
- **Drafting and reuse.** See [matched draft settings](archive/engine-audit.md#draft-methods) and the [conversation replay](archive/engine-audit.md#returning-to-a-long-prompt). A direct comparison needs the same prompts, chunk boundaries, cache precision and sampling settings for plain, MTP and DFlash2. Record complete greedy outputs, accepted drafts, verification time and the prompt IDs reused on follow-ups.
- **Load and idle time.** Repeat the [idle timer test](server-lanes.md#idle-wake-up). Separate process start to ready, process start to first token, and first-token latency after more than five idle minutes. Record warm or evicted file caches, residency policy, keep-warm interval and counter scope.
- **Host variation.** Apply the [timing and memory checks](archive/engine-audit.md#configuration-and-timing). Alternate fresh processes on AC power under consistent warmup and cooldown. Record thermals, compression and swap deltas. Rebaseline the fastest comparison configuration before a new speed claim.

### Comparing the December 7 MTP heads

Compare the [pinned MLX revision pairs](qwen4.md#december-7-mtp-update) within each model repository. Start with oQ4e in Step 3. Run oQ6e in Step 5 only after its own short-request memory check. Record both revision IDs, quantization overrides, shard digests, engine build, draft depth and sampling settings. Compare hashes of the tokenizer and serialization files across the pair. Compare hashes of the non-MTP tensor payloads in the changed mixed shards and verify base-only logits within the fixture tolerances and greedy IDs exactly. A backbone or tokenizer difference disqualifies a head-only speed comparison.

On the same M5 Max, measure base-only decoding, the prior head, and the refreshed head. Use the same prompts, output budget, cache state and thermal protocol. Replay accepted and rejected drafts against each revision’s reference, including rollback state and next-token logits. Draft proposals and acceptance can legitimately change between heads. Report accepted output tokens/s, accepted tokens per verification step, acceptance rate, verification latency, time to first visible token, peak footprint and swap deltas. Record the measured difference even when it is zero or negative. Use the M5 Max measurement for the Mac performance claim.

## Where to optimize

Start with the [speedup candidates](speedup-candidates.md), the [Quench prefill profile](archive/engine-audit.md#prefill-profile) and [tested alternatives](archive/engine-audit.md#q4-expert-and-q8-projection-alternatives). The priorities below came from the earlier oMLX trace, before the native engine existed. Recheck their cost on the current precision and request before using them to predict gains.

Several items in the list below now have a recorded outcome. Read the result before repeating one.

| Item below | Outcome |
| --- | --- |
| Token-grouped 4-bit `gather_qmm` with fused SwiGLU | Done: [fused gate, up and SwiGLU](archive/speed-experiments.md#initial-measurements-on-the-48-gib-m5-max), [row gather](archive/adapter-qualification.md#qwen4-expert-row-gather), [narrow tiles](archive/adapter-qualification.md#narrow-q4-expert-tiles) |
| Last-layer prefill row pruning | Done for intermediate chunks on the DFlash2 path. No sustained speedup was established ([intermediate chunks](archive/adapter-qualification.md#qwen4-intermediate-prefill-chunks)). |
| Larger prefill chunks | Rejected: 4,096 rows was slower at 65,536 IDs and changed output IDs ([prefill and tool latency](archive/adapter-qualification.md#qwen4-prefill-and-tool-latency)). |
| MTP with three speculative tokens | Rejected: depth two is the default ([generation trials](experiments.md#qwen4-generation)). |
| DFlash2 block drafting | Done ([draft methods](archive/engine-audit.md#draft-methods)). |
| Fused Metal top-k and top-p verify sampling | Done: the batched GPU top-k path ([sampled verification](server-lanes.md#qwen4-behaviour-and-limits)). |
| Overlapping PLE staging beside layer 0 | Low value: about 0.2 ms of GPU work precedes the read. Concurrent row reads were done instead ([decode profile](archive/decode-profile.md#concurrent-ple-row-reads)). |
| Low-dispatch and fused decode launches | Low value where only dispatches are removed ([decode profile](archive/decode-profile.md#what-this-implies)). |
| Shared and routed MoE fusion, skinny verify products | Partly tested: [Q4 and Q8 alternatives](archive/engine-audit.md#q4-expert-and-q8-projection-alternatives) kept the current dispatch. |
| `MADV_WILLNEED` read-ahead | Slowed a Qwen4 model switch ([trial](archive/adapter-qualification.md#switch-read-ahead-trial)) and was dropped for idle Qwen3-TTS requests ([pinned weights](qwen3-tts.md#idle-requests-and-pinned-weights)). `mincore()` recovery has no recorded run. |
| NVFP4 KV as a capacity tier | Done. BF16 is the tested primary's choice after the [precision sweep](archive/engine-audit.md#precision-choice). |

Qwen4 `QxA8` prefill activations, idle weight release and the oQ6 checks have no recorded Quench run. (INT8 prefill shipped opt-in on Muse Glimmer in [docs/int8-prefill.md](int8-prefill.md), software FP8 indexer storage was [measured and dropped](experiments.md#december-23-2026-qwen4-lightning-indexer-pooling-fusion-fp8-bank-and-2-pass-block-selection), and active SSD KV backing was [measured](experiments.md#qwen4-restart-checkpoints-and-active-kv-on-disk) in `quench-generate`.)

- **Long prompt.** In the earlier 64K trace, the GPU was active for about 92% of the 13.84-second first-token window, with routed experts, Gated DeltaNet, and sparse attention ahead of the embedding lookup. Target clean-room Metal 4 / MPP optimizations across all hot prefill stages: token-grouped 4-bit and **6-bit** affine `gather_qmm` with fused SwiGLU (using the router arithmetic captured in Step 0), column-first multi-row-tile walks on a fixed-width grid, tensor-unit QSA block scoring, inverse-norm hyper-connection prefill (eliminating full-stream DRAM round-trips), **last-layer prefill row pruning** (computing only KV for non-final prompt rows on layer 39), and **evenly split larger prefill chunks `C`** where tighter native scratch arenas increase tokens per expert (`C × 8 / 256`). Measure routing and scatter costs, GPU time, wired memory, and end-to-end latency at matched 16-bit/BF16 activation precision. Benchmark any register-decoded **QxA8** INT8-activation prefill mode strictly as a separate precision tier across both 4K and 64K prompts alongside quality checks.
- **Generation.** Compare non-speculative decoding first, then measure built-in MTP (including `num_speculative_tokens = 3` and `index_share_for_mtp_iteration` parity/speedup) and optional **DFlash2** block drafting (verifying `next_layer_mix` capture acceptance rate) with matched sampling and verification settings. Report accepted output tokens per second, draft acceptance, and verify time. Test 1–2-row register column-tile GEMV, low-dispatch/fused decode launches (`M = 1..4`), skinny tensor-op verify GEMMs (`M = 9..48`), bit-identical hyper-connection dispatch reductions (folding combines into the next norm and `low` into down-projections), overlapping PLE staging beside Layer 0, 1-launch M5+ GDN verify with separate narrow 8-row vs. 16-row tree-verify kernels, single-GEMM multi-row QSA verify scoring, fused Metal top-k/top-p verify sampling, streaming token 0 before draft init, host-only rollback metadata, shared + routed MoE fusion, and multi-turn reply-state folding (GDN + PLE + QSA pending keys).
- **Memory and I/O.** Track wired Metal allocations separately from total `phys_footprint`, alongside page reads and swap writes. Compare Metal 4 command-buffer residency sets against queue-wide attachment on the same reachable allocations as the measured working set grows. Record submission latency, GPU stalls, and allocation or command failures. Verify KV extent compaction returns empty extents cleanly. Compare raw-shard SSD access (host `int64` hashing + 64 KiB coalesced parallel `pread` + `mincore()` eviction recovery + `MADV_WILLNEED` decode batching) against an optional interleaved `F_NOCACHE` row file + Zipfian LRU under both cold and evicted states. Evaluate Qwen4’s QAT **NVFP4 KV + FP8 QSA indexer cache** and **two-form QSA SSD KV spill** (Full vs. Index-only extents + token-major V hot block cache) as dedicated capacity/speed tiers (reported separately from 16-bit and affine 8-bit KV baselines), alongside sparse SSD checkpoint write rates, idle residency refresh vs. idle release, and interactive QoS stability. A proposed CPU/GPU split is worthwhile when the combined workload improves measured latency or throughput within budget.

Earlier trials at oMLX revision `882afa12` and later `v0.8.6rc1` and Splash `1.7.6+` experiments put precision vs. speed tradeoffs in perspective: small isolated 16-bit kernel wins can overlap end-to-end, and dynamically quantized 8-bit prefill activations (`QxA8`) cut cold 64K TTFT substantially on oMLX (on both oQ4 and oQ6) while showing no gain at 4K on Qwen4 in Splash and shifting greedy wording / KL. Keep 16-bit/BF16 activations as the default and primary speed comparison, and report `QxA8` separately.

## Kernel gate

These are the historical Step 2 rules. [Numerical parity](archive/step2-parity.md) and [typed weight loading](archive/speed-experiments.md#full-backbone-read-only-mapping) qualified the original route. Later [integrated replays](archive/engine-audit.md#integrated-verification) checked accuracy without repeating that loader decision.

The December 7 reference (`v0.8.6rc1`) runs on MLX’s Metal backend—using M5’s GPU Neural Accelerators across 4-bit and 6-bit MoE prefill, QSA block scoring, and hyper-connection prefill—plus custom Metal kernels for Gated DeltaNet, sparse attention, and fused decode/verify. The native runner must therefore target **Metal 4 / Metal Performance Primitives (`mpp::tensor_ops`)** directly on the M5 Max for the gate (compiled into a capability-gated metallib); an early-Apple-Silicon `simdgroup_matrix` kernel would not be competitive against MLX’s M5 path.

The December 7 pinned cold median was 32.204 s across five trials, a 20.204 s gap to the target. A separate thermally recorded trial took 13.877 s cold, a 1.877 s gap. That spread makes a contemporaneous paired reference essential. The existing stage captures support the numerical check below. The GPU-ready loader route has since qualified in all five pairs; the projected-time route was not pursued further. [Pinned timings and conditions](archive/kernel-gate-run.md#pinned-server-timings)

1. Write standalone clean-room **Metal 4 / MPP tensor-op** kernels for the oQ4 routed experts (4-bit affine), Gated DeltaNet, sparse attention, and hyper-connections using the checkpoint’s packed weights and 16-bit activations. Use **real chunked prefill shapes** (`[C, D]` matching the Step 0 prefill chunk size `C` for MoE, DeltaNet, and hyper-connections, plus growing KV/index history from `0` to `64K` for sparse attention)—not a single unrealistic 64K contiguous activation tensor. Include a token-grouped MoE variant (with routing/scatter costs) and test whether tighter native scratch arenas allow a larger evenly split chunk size `C` within budget.
2. Time each kernel against the fastest current oMLX path for the same stage, on the same tensors and inputs, on the same Mac under controlled thermals. Alternate the order and record repeats and ranges. Check that outputs match the [per-layer fixtures](#per-layer-activation-fixtures) within a documented tolerance.
3. Project the client time to first tool delta from the matched 64K baseline. For each non-overlapping critical-path stage subtract its baseline duration multiplied by `1 − native_stage_time / reference_stage_time`, including routing and scatter. Keep uncovered GPU work and host time at their measured baseline durations. For a changed chunk size, sum over the new chunk count and history lengths for the whole prompt.

**Step 2 decision on the 48 GiB M5 Max.** Freeze the alternatives below, numerical tolerances, benchmark inputs, and reference settings in the Step 0 manifest before recording native timings. Both routes require passing the oQ4 kernel fixtures. Keep the same process guard and precision on each arm, and require normal pressure and zero new host swapouts. For a larger prefill chunk, include its peak scratch requirement in the full model budget before crediting the timing. Evaluate a route only when its paired measurements are available. Collect at least five paired trials with alternating order under the thermal protocol. Use a consistent starting file-cache state for each loader pair and restore it before switching engines. Apply each time threshold to every pair so a marginal median cannot pass the gate.

| Route | Evidence required to proceed to the short oQ4 completion |
| --- | --- |
| 64K prefill | The projected time to first correct tool delta is at most 12.0 s and improves on the paired reference time in every trial. Verify the projection end to end after the forward pass and parser exist. |
| oQ4 weight loading | The Step 1 loader takes at most 80% of the reference loading interval in every pair. Use fresh processes, a warm file cache, and the identical manifest of resident text-backbone tensors. Start both timers before the first tensor read or mapping. End after a common GPU pass has read every resident weight byte and completed, including any deferred materialization in both arms. Match packed layout, byte count, and contents, keep PLE file-backed, exclude MTP and vision, and record peak footprint. This measures GPU-ready backbone loading. Process start to first token remains a separate benchmark. |

(Historical: the loader route passed, and Step 3 went ahead.) If neither route passes, stop before Step 3 and revisit the design. A missing comparable measurement cannot qualify a route. Decode speed and oQ6 capacity become eligible for claims after the corresponding native runs.

**Step 5 oQ6 expert check.** The installed oQ4 has 123 four-bit routed projections and a six-bit output head. When the pinned oQ6 checkpoint is available, capture a real six-bit routed layer’s gate, up and down weights, affine scales/biases, activations, routes, and outputs. Run reference and native at the same chunk shapes, with routing and scatter included. Require parity before using the six-bit path for capacity or speed measurements.

## Per-layer activation fixtures

Final logits show that a 40-layer model diverged. They do not show where. Record intermediate values from the oMLX reference so the native engine can be checked one layer at a time.

Capture each fixture from the pinned checkpoint and oMLX revision at 16-bit activations (recording the exact KV precision: 16-bit or affine 8-bit), with MTP off and then on. Use fixed prompt token IDs: a short prompt, a multi-turn chat, a tool call, a prompt that produces a rejected draft, and one prompt long enough to exercise sparse attention and prefix reuse. For long prompts, record a fixed set of token positions to bound the size.

oMLX fuses some stages, including the hyper-connections, so an intermediate value may exist only on an unfused path. Record which kernel path produced each fixture. Check instrumented and uninstrumented logits within the predeclared tolerances and greedy tokens exactly on the same input prefix.

| Point | What to record |
| --- | --- |
| Input | Token IDs, embedding output, and the bigram and trigram row IDs and the lookup result in `language_model.model.layers.1.ple` (config ID 2) |
| Each of the 40 layers | Layer input and output, the hyper-connection inputs and outputs, and the input, incoming state, and output of the Gated DeltaNet or sparse-attention block |
| Each MoE | Block input, weight/input/accumulator/score dtypes and cast points, pre-selection router scores, the eight selected expert IDs with their weights, the shared expert’s output, and the combined output |
| State | Gated DeltaNet recurrent state, attention keys and values, and sparse-attention indices after the prompt and after each decoded token |
| Output | The hidden state passed to the output head, logits, and the chosen token |
| MTP | Fixed proposals, draft and target probabilities after filtering, ordered random draws, verifier policy and expected decisions, emitted IDs, and the head’s state |

Run two comparisons. First check each layer in isolation: feed it the recorded input and state and compare its output. Then run end to end and report the first point that differs. The isolated check keeps one early difference from failing every later point.

Use deterministic greedy fixtures (MTP off) for base token parity. For sampled verification, replay the recorded proposals and actual random variates for acceptance, residual replacement and bonus-token sampling. Pin candidate order, tie handling, penalties, filtering/normalization order, precision and draw consumption. Include all-accepted, first-rejected and partially accepted drafts with draws clear of numerical decision boundaries. Compare decisions and emitted IDs exactly under replay. Feed the resulting committed prefix to the base-only model and compare the next logits, GDN recurrent and convolution state, PLE history, and QSA KV/index state. Check MTP-specific state against the reference head at that prefix. Independent random streams belong in distributional tests.

For floating-point tensors, predeclare per-point absolute and relative tolerances from reference precision and repeated reference runs. Compare deterministic token IDs and indices exactly. Record the margin between the eighth and ninth router scores. When that margin is inside the tolerance, a different expert selection is a near tie: report it separately and continue the isolated checks with the recorded selection. Any other selection mismatch is a failure. Check the CPU reference against the fixtures first, then the Metal backend against both.

The [kernel gate](#kernel-gate) ran before the engine existed, so its fixtures were captured in Step 0. For the four gated stages (routed experts, Gated DeltaNet, sparse attention, and hyper-connections), record contiguous **chunk-shaped** inputs (`[C, D]` matching the Step 0 prefill chunk size `C`), incoming state (including growing KV and sparse-index history up to 64K for sparse attention), and outputs. Sampled positions are not enough to time a kernel, and a monolithic 64K activation tensor does not match real chunked prefill. Store all fixtures outside Git with a manifest of checkpoint revision or all shard digests, oMLX revision, tokenizer/encoder fingerprints, exact activation and cache dtypes, chunk size, settings, rendered text and prompt IDs, replay data, tolerances, and file hashes. For a larger chunk candidate, capture contiguous reference inputs and state at that size before timing it. They derive from the model weights, so settle redistribution rights before publishing them.

### Replay a short projection

Build `make build/kernel-replay build/stages.metallib`. The tool stops a Muse
Glimmer graph at the selected projection. It supports MLX affine and packed
GGUF matrices. Use a JSON array of 1 to 16 IDs from that checkpoint's
tokenizer. The first ID is at position zero. This isolates a real input to
one operation, with no prior history or speculative acceptance decision.

Check the headers, shape and route before reserving the GPU. For the example
use six to eight IDs so the row kernel differs from the default. If both
kernel names are the same, the pair measures repeatability only.

```sh
build/kernel-replay check "$MODEL" build/ids.json 1 q rows
```

In one [exclusive GPU window](../AGENTS.md#quench-working-guide), run:

```sh
build/kernel-replay capture "$MODEL" build/stages.metallib build/ids.json 1 q build/activation.bin
build/kernel-replay replay "$MODEL" build/stages.metallib build/activation.bin 15 rows
```

The layer index starts at zero. Projections are `q`, `k`, `v`, `o` and `down`.
The last two replay arguments are optional, a run count from 1 to 101
(default 15) and a route. `default` requires the recorded BF16 output bit
for bit. `rows` (up to eight rows), `tile16` (up to sixteen rows)
and `tile64` compare an alternate to the default in alternating order.
The JSON gives median synchronized wall and GPU microseconds after one
warm-up, changed values, maximum absolute error and relative RMS error.
A successful comparison does not qualify different rounding for inference.
Measure full requests and check state before switching a default.

Keep the new fixture outside the checkpoint and out of Git. It contains
activations and reference outputs, which can reveal prompt information.
It pins local model metadata, the projection weights and input digest.
Replay requires the original model files and reports both builds.
See [the selector](../src/affine_format.h) for the supported dispatches.

### Measure greedy verification widths

For LFM3 or Qwen3.8 27B with DFlash2, measure one context position on the
same Mac, model, assistant and Metal build you plan to use. Build the
corresponding benchmark first. Run only the matching command, in an
[exclusive window](../AGENTS.md#quench-working-guide), with
`QUENCH_DRAFT_COSTS` unset and a fresh output path outside the model folders.

```sh
build/lfm3_step_bench "$MODEL" "$DRAFT" build/stages.metallib 600 --save-costs build/lfm.json
build/qwen35_draft_bench "$MODEL" "$DRAFT" build/stages.metallib 2048 --save-costs build/qwen.json
```

Set `QUENCH_DRAFT_COSTS` to that file for an opt-in run. To lower the
maximum width, append the cap after the file and use the same
`--dflash-max-rows` for inference. A mismatched profile fails at open.
Each greedy proposal uses its confidence estimates to maximize expected
committed IDs per millisecond, including proposal time even if the target
takes just one step. Sampling and copied proposals keep their existing
width rules. Without the variable, there is no calibration or file access.
Compare complete replies and times at the intended context lengths before
using a profile. The file records one position and changing width can
change rounding.

## Competitive regression checks

For changes to coding, tools or prompt reuse, run the [25 graded
repairs](evaluation.md#graded-file-repairs) with `--extended --stream`
on both builds in both orders. Add a matched `--history` run when
changing prefix handling. Compare with `tools/repair_compare.py` and
investigate any lost pass or a slowdown above 5% at unchanged outcomes.
Record output IDs for unchanged inputs and check client latency, generated
tokens, memory pressure and completed repairs separately. Keep competitors
with different templates or sampling implementations in a separate
`--reference` comparison.

[competitive_bench.py](../tools/competitive_bench.py) tests one checkpoint
against a previous build and mlx-lm, or against that build and llama.cpp
for a folder with one GGUF. Use trusted local builds from the same Mac.
Build both with `make all build/stages.metallib build/chat_cli`. Run the
following in the candidate checkout. Set `BASE` to the earlier build
directory and `MODEL` to the checkpoint folder. The Python environment
needs MLX and mlx-lm for the MLX case.

```sh
tool=tools/competitive_bench.py
pin=$(python3.15 "$tool" prepare build/dense.json "$MODEL" --baseline "$BASE" \
  --prompt 2048 --tokens 128 --rounds 4 --max-slowdown 0.05)
```

For a GGUF, add `--llama-server /path/to/llama-server` to prepare.
The CPU step renders the exact prompt length with the candidate chat
template and the code rename task. It records file hashes, host, package
versions, weight file metadata and available Hugging Face revisions and
ETags. Local weights without revision metadata get a one-time content
hash. Keep the printed plan digest. Regenerate the plan after changes.

Pause consumers and drain the server before the exclusive window.
Run once per plan, with fresh output paths. Replay needs no GPU or model.

```sh
quench-build benchmark --consumers-paused -- \
  python3.15 "$tool" run build/dense.json build/dense.jsonl --sha256 "$pin"
python3.15 "$tool" report build/dense.jsonl
```

The driver checks isolation, rotates the order of three fresh processes
and checks inputs again at the end. Native runs use greedy BF16 KV and
prefill, 2,048-row chunks, no tuning and no drafts. The first request
checks cold output. The second starts from an empty context for timing.
mlx-lm warms with one prompt, then clears its allocator cache. llama.cpp
runs one slot with BF16 KV and no prompt reuse. Its prompt timer has
different boundaries from a first ID. Only compare decode across that
pair. Decode spans the last N−1 IDs. Process wall time includes startup.

A pass requires every native ID to match the baseline, even in cold and
excluded trials. The report gives the shortest common output prefix per
engine and withholds competitor ratios on any disagreement. Use
`--require-match` to fail on competitor differences too. Raw JSONL
contains local paths and full token sequences. Keep it private.

At a fair thermal state the runner waits for nominal temperature within
the window budget. A serious or critical reading before launch stops
the run. Exclude the entire round on heat, elevated pressure or swap-outs.
For each remaining round divide the candidate's warm first-ID, decode
and total times by the corresponding baseline times. A median ratio above
1.05 on any metric fails by default. Exit 0 means passed, 1 means a
failure and 2 means insufficient evidence when fewer than three rounds
qualify. A required ID mismatch still fails with too few rounds.
`make competitive-bench-test` exercises the driver and verdict without a
model. This check measures greedy generation only. Qualify server latency,
sampling and drafts separately.

## How to claim a result

1. Pin the checkpoint, tokenizer and chat/reasoning/tool serialization, engine revision, OS, hardware, model settings, activation precision (16-bit vs. opt-in `QxA8`), prefill chunk size, `reasoning_effort`, sampling parameters, and prompt token IDs. Record KV and indexer cache precision, speculative mode (off, MTP with `index_share_for_mtp_iteration`, or DFlash2 with pinned draft checkpoint), QoS/residency-refresh settings, context, prompt-cache state, output budget, and active request count.
2. Compare token IDs with the reference tokenizer. Check the [per-layer fixtures](#per-layer-activation-fixtures) and base logits with a documented numerical tolerance, and inspect greedy output at divergence points. Include multi-turn chat, reasoning output, tool arguments, long-context retrieval, and both accepted and rejected speculative drafts (verifying recurrent and sparse-index rollback). Check that prefix reuse restores the same conversation state.
3. Run the native candidate and the **fastest** then-current oMLX configuration sequentially on the same Mac under controlled thermals (AC power, consistent warmup/cooldown, logged thermal state). Alternate their order, warm each as specified, and record repeats and ranges. Use isolated cache directories, distinguish process start from prompt-cache misses, and release the machine’s memory between engines.
4. Report client time to first visible token or tool delta, steady-state decoded tokens per second, end-to-end response time, **Metal allocation bytes, observed wired GPU bytes (or unavailable), and process `phys_footprint` separately**, swap deltas, and correctness. Report process start to first token as its own figure. Include a short chat, cold and warm 8K coding, cold and warm 64K retrieval, a fixed-length guide, and an overlap run reported separately.
5. A speed result needs repeatable improvement under equivalent conditions. Report the workload and precision with the result. Treat native oQ6 capacity, oQ6 quality, and oQ6 speed as separate measurements. Publish reusable fixtures and a baseline manifest alongside any public performance claim.
