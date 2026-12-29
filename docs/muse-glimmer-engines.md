# Glimmer 1.5 engine comparison and open questions

December 19, 2026. The build at [`bca6563`](https://github.com/DeeStiz/quench/commit/bca6563328f872d13e83982843ee8436e82ee0c1)
uses Meta's INT4 weights, BF16 activations and KV, and an optional
DFlash-2 assistant. On the 48 GiB M5 Max, the [OpenCode setup](muse-glimmer.md#tuning-an-opencode-session)
keeps xhigh and limits the target to five rows including the anchor.
The sampler and INT8 experiments below were private builds and did not
change that release. INT8 prompts have since become
[an option](int8-prefill.md) with finer rounding than the one tested
here.

## What made the session faster?

| Comparison on the original question | Earlier | Later | What changed |
| --- | ---: | ---: | --- |
| [Initial fixed-length replay](muse-glimmer.md#december-19-xhigh-workload) | 573.53 s | 266.97 s | Smaller tool and file context plus 131,072 positions removed two compaction requests. |
| [DFlash-2 off and on](muse-glimmer-performance.md#dflash-2-on-the-same-build) | 232.95 s | 166.98 s | Same build and 12 prompts. Decode rose from 28.72 to 46.18 IDs/s. |
| [Latest selector](muse-glimmer-performance.md#fresh-processes-with-the-complete-selector) | 162.04 s | 158.53 s | Two sets of four runs. Mean decode fell 2.52%. The total moved in opposite directions between sets. |

The rows use different controls. The first compares fixed generation
lengths, with 14 requests before and 12 after. The later rows feed the
5,089 recorded IDs back after sampling, keep all 11 prompt joins and
compare the draws before feedback. Adding these savings would count
some work twice. The original interactive session lasted about 577 s.
The replay excludes OpenCode, tool execution, title generation and model
opening. It uses reconstructed prompts and fixed test seeds because the
original wire hashes and seeds were unavailable.

A fresh OpenCode 2.6.3 run of the question on the earlier key-tile build
finished in 155.35 s with nine foreground requests, 16 read-only tool calls
and 4,127 output IDs. The first reasoning, tool and final-answer deltas
arrived at 13.97, 16.23 and 131.10 s. The title finished later. The task
was restricted to reading and searching the project checkout. It needed
no summary. Different tool choices make this a separate observation.

## A live coding task and two fixed replays

Two fresh OpenCode 2.6.3 sessions started from the same broken SQLite view
and summary query in isolated directories. They had to filter out non-main
turns, exclude each first token from aggregate decode throughput, handle a
zero duration and run a focused test. The fixture exposed read and edit plus
one allowed test command. Each session used six foreground xhigh requests
and a separate low-effort title request. Both sessions made four reads,
two edits and one test call. An independent rerun passed all four cases
in both directories. The summary queries differed.

| Fresh session | Main IDs | First reasoning | First tool | First final text | CLI exit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7f05f03, plain | 2,216 | 17.42 s | 26.13 s | 95.01 s | 98.59 s |
| 789a463, assisted with title deferral | 1,746 | 13.79 s | 16.94 s | 40.69 s | 42.49 s |

These times include tool execution. OpenCode started with a healthy
isolated server. The deferred title finished after the second CLI exited.
Both sessions used the same 11,896-token first prompt and seeds, but
the first request reused 31 title tokens on the plain build and zero on
the assisted build. Subsequent inputs and response lengths differed.

To separate the engine improvement from shorter generation, each recorded
path ran on both engines with the same seeds, tool results and xhigh
settings. Each process started with an empty cache. Title generation,
tools and the CLI are outside the totals below. The build order reversed
for the second path.

| Recorded path | Build | Time to first IDs | Decode | IDs/s | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,216 IDs | Plain | 18.89 s | 83.97 s | 26.32 | 102.87 s |
| 2,216 IDs | Assisted | 19.29 s | 44.24 s | 49.96 | 63.54 s |
| 1,746 IDs | Assisted | 19.18 s | 31.80 s | 54.71 | 50.99 s |
| 1,746 IDs | Plain | 19.39 s | 65.55 s | 26.55 | 84.95 s |

Every target draw and reused length matched within each pair. Each
recording had 73 tokens entirely inside the SQL replacement arguments.
The first trace accepted 58 of 62 proposed replacement tokens, with 59
reached before or at a mismatch. The second accepted all 58 proposed.
Across the four replays thermal state stayed at or below fair with
normal memory pressure and no swapouts. This is a small coding workload.
The document-heavy session has longer contexts and lower acceptance.

## How other engines process the same model

The average replay through [#291](https://github.com/DeeStiz/quench/commit/bca6563328f872d13e83982843ee8436e82ee0c1) spent about 53 s waiting for
first IDs across 12 requests, then 105.5 s generating the remaining
5,077 IDs. The first interval includes all prompt processing, cache
and setup work inside each call. It excludes opening the model.

[Meta’s batch-one M5 Max table](https://research.meta.ai/blog/muse-glimmer-1-5)
reports 1,200 prompt IDs/s and 49.8 generated IDs/s at 32K. Its decode
figure uses eight verification rows and acceptance averaged over reasoning
and agent traces. Applying those rates to the 35,088 new positions and
5,077 decode transitions here gives 29.24 s and 101.95 s. The larger
opportunity is prompt processing. The prompt lengths, histories and
timing boundaries differ. This calculation estimates the size of the
gap without predicting the outcome of a matched run.

The [Mac serving defaults](https://github.com/meta-models/muse-inference/blob/0cad95b10701044ebd21a02d49736fc519d7fbbc/default_config.toml#L37-L70)
enable Helion attention and device-specific linears when the export has them.
[ExecuTorch's Glimmer M5 Max configuration](https://github.com/pytorch/executorch/blob/main/examples/models/muse-glimmer/helion_kernels/m5_max_8da4w.py)
tunes short row counts separately. The [packed linear operator](https://github.com/pytorch/executorch/blob/main/backends/mlx/custom_kernel_ops/packed_int4_linear.py)
can multiply per-token INT8 activations by unpacked INT4 codes. The
assistant, activations and KV cache are separate choices. The installed
checkpoint already contains 4-bit target weights.

[Automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
and [RadixAttention](https://www.lmsys.org/blog/2024-01-17-sglang/)
help when prompts share long histories. Here Quench reused 324,705
of 359,793 input positions. All 11 joins reused the preceding prompt
and all but the last response ID. A cache that can find more branches
matters more after a retry, a rewrite or another session takes over.

## Comparing the two large projections with MLX

The [G1 estimate](speedup-candidates.md#muse-glimmer) came from a different workload.
For Glimmer, take the first 2,048 IDs of the first recorded request after
context reduction. Capture the first layer's normalized MLP input and
post-SwiGLU activation. Use its actual packed INT4 weights. Time the two
matrix products individually with BF16 input and output. This excludes the
up projection, the activation itself, file reads, packing and setup.

Each cell gives effective TFLOPS in two fresh runs on macOS 27.2.1.
Divide twice the product of rows, input width and output width by median
wall time from submission to completion. Each implementation had 30 timed
calls per shape, in shuffled order followed by the reverse, after warmup.
The second process reversed the order of the shapes. Both ran at fair
thermal state, normal memory pressure and zero new swapouts.

| Layer 0, 2,048 rows | Staged | Direct | MLX affine 128 | MLX affine 64 |
| --- | ---: | ---: | ---: | ---: |
| Gate, 6,656 to 19,968 | 38.35 / 38.30 | 39.38 / 39.43 | 39.78 / 39.78 | 39.80 / 39.69 |
| Down, 19,968 to 6,656 | 36.48 / 36.73 | 36.62 / 36.89 | 38.35 / 38.68 | 38.33 / 38.65 |

The direct and staged paths matched all 40,894,464 gate outputs and
13,631,488 down outputs. The in-engine gate is fused with up and SiLU.
The isolated down product shows little reason to change its dispatch.

MLX 0.32.5 via mlx-c 0.8.0 lacked the BF16 affine kernel for groups of
256. For the two supported widths above, split each group and repeat
its scale and bias. Converting the fractional offset to a BF16 additive
bias changes the rounding. Relative L2 error was 0.00374 on gate and
0.00230 on down. A separate control retained the codes and used a
common scale of 1/32 and offset of −8, making the bias exact. Both MLX
widths then matched every output. On that control, the direct gate
reached 38.45–38.54 TFLOPS versus 38.83–38.93 for MLX. Staged down
reached 35.13–35.69 versus 36.83–37.65. These measurements do not
support the projected 25–40% prefill gain on this workload.

## Acceptance when sampling

[oMLX’s DFlash path](https://github.com/jundot/omlx/blob/main/docs/experimental/dflash_mlx_integration.md)
can use the draft distribution for sampled rows. This trial used the
same target, assistant, prompt-dependent shortlist, width selector and
five-row cap as `bca6563`. It changed only the way the proposal is
chosen and accepted. The experimental path stayed out of the server.

With target probabilities *p* after filtering, the usual single best
proposal *g* succeeds with probability *p(g)*. Draw from the assistant's
16-candidate distribution *q* instead. [Rejection sampling](https://proceedings.mlr.press/v202/leviathan23a.html)
accepts a proposed ID with probability min(1, *p* / *q*). A rejection
draws from the normalized positive part of *p* minus *q*, including
target IDs outside the shortlist. This preserves the target law under
exact arithmetic. The same seed can give different text. A CPU check
exercised six distributions including disjoint support, a point mass and
top-p truncation. In 150,000 draws per case the largest error in any
target frequency was below 0.005.

First, keep the existing proposal and target selections. At each reached
position compute both *p(g)* and the overlap of *p* and *q*, which is the
expected acceptance after the change on that history. All 5,089 target
draws before feedback matched the reference.

| Field | Reached | Actual matches | Expected with best candidate | Expected with rejection sampling |
| --- | ---: | ---: | ---: | ---: |
| Reasoning | 1,947 | 61.07% | 62.04% | 67.62% |
| Tool call | 1,239 | 96.21% | 96.42% | 96.55% |
| Answer | 661 | 78.67% | 79.12% | 80.06% |
| All, including progress and framing | 4,103 | 76.07% | 76.68% | 79.65% |

Next, let both paths generate freely on each of the 12 prompts. Alternate
which goes first. Keep the original per-turn length as the cap and honor
both stop IDs. Reset to the same prompt for the second path. A third
pass on each turn restores the recorded history for the next turn and
checks every original target draw and reuse length. The two free paths
can stop at different times or ask for more tools. They stopped at an
end token on five and seven turns respectively. The remaining turns
reached the cap. No new tool runs during this comparison.

| Proposal policy | Decode IDs | Decode seconds | IDs/s | Matched / proposed |
| --- | ---: | ---: | ---: | ---: |
| Best candidate | 2,393 | 42.08 | 56.86 | 1,609 / 2,107 |
| Sampled | 2,844 | 51.58 | 55.14 | 1,889 / 2,422 |

The sampled path was faster on eight prompts. Weighting the seconds per
ID of each pair by its shorter decode count gave a 1.5% speedup.
The two paths generated 606 and 1,172 reasoning IDs respectively.
The different mix of text helps explain why the aggregate rate goes the
other way. The effect is too small and uncertain to change the sampler.

## INT8 prefill quality

The checkpoint's `qat_quantization_spec.json` describes dynamic symmetric
INT8 activations. This experiment quantized inputs to the target's
attention and feedforward projections in prompt batches of at least 16
rows. Each token uses an FP16 scale of max(absolute maximum / 127,
2⁻²⁴), rounding to nearest even and clamping to −127 through 127.
The Metal matrix product accumulates integer dot products, corrects for
the fractional weight offset using each 256-element group's activation
sum and applies the group scale in FP32. Output returns to BF16.
Smaller batches, the output head, generation, the assistant and KV
kept the original path. This is a partial implementation of the
checkpoint recipe. It does not reproduce Meta's whole runtime.

An independent CPU calculation checked the first layer's gate and down
inputs from the recorded prompt. At 17, 65 and 2,048 rows all 56,709,120
activation codes, their scales and group sums, and 152,064 sampled BF16
outputs agreed. Scratch at 2,048 rows grew from 250,724,352 to
369,757,568 bytes. Memory pressure stayed normal, thermal state was fair
and swapouts did not grow during the two scoring passes.

Each build then scored all 202,048 vocabulary entries before feedback
at each of the 5,089 recorded positions. Compute perplexity as the
exponential of the average negative log probability of the recorded IDs
using the full softmax. KL is the mean divergence in nats from BF16 to
the experimental path. The last column compares draws with the same
seeds, temperature 1, top-p 0.95 and top-k 64.

| Output | IDs | BF16 perplexity | INT8 perplexity | Mean KL | Top choice changed | Sample changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 2,388 | 2.0650 | 2.0757 | 0.01897 | 135 | 302 |
| Tool calls | 1,551 | 1.0573 | 1.0562 | 0.00077 | 1 | 5 |
| Answer | 815 | 1.3192 | 1.3255 | 0.00467 | 25 | 48 |
| All, including progress and framing | 5,089 | 1.5318 | 1.5368 | 0.01012 | 164 | 372 |

Median KL was 0.00006 and the 99th percentile was 0.13971.
INT8 changed 7.31% of seeded draws. These scores measure the fit to a
single recorded response under a shared history. The timings from this
diagnostic include writing the entire score matrix and cannot establish
a speedup.

### Completed tasks

The comparison uses the ten original [evaluation tasks](evaluation.md),
all eight tool tasks and all six long-context tasks from `eval-1`.
Both builds run on an isolated server with a fresh cache at the start
of the suite, 131,072 positions, early marking, 2,048-row chunks, a
2 GiB parking budget and a five-row verification cap. They share
the original checkpoint and assistant revisions in the
[performance report](muse-glimmer-performance.md#how-to-read-the-timings).

A private copy of the grader's entry point required an active
`muse_glimmer` model and used top-k 64. It kept the task definitions
and graders. Use xhigh with temperature 1, top-p 0.95, seed 117,
generation seed 20261216, the default haystack size and strict output
formatting. Each build answered independently. A different answer can
change the length and contents of a follow-up. One sampled pass cannot
establish equivalence across seeds.

| Category | BF16 passes | INT8 passes |
| --- | ---: | ---: |
| Original mixed and code | 10 / 10 | 10 / 10 |
| Tool use | 8 / 8 | 8 / 8 |
| Long context | 6 / 6 | 6 / 6 |
| All selected tasks | 24 / 24 | 24 / 24 |

Each build handled 33 requests. The six long-context tasks had identical
request bodies on the first turn, one request per task and the same
prompt lengths and reuse in both builds. The server measured the
following times to the first token.

| Task | Prompt IDs | Reused | BF16 | INT8 |
| --- | ---: | ---: | ---: | ---: |
| Early needle | 8,619 | 58 | 13.45 s | 8.30 s |
| Middle needle | 8,636 | 185 | 13.07 s | 8.32 s |
| Late needle | 8,578 | 185 | 13.02 s | 8.21 s |
| Multiple needles | 8,645 | 58 | 13.48 s | 8.30 s |
| Filtered count | 8,609 | 58 | 13.31 s | 8.31 s |
| Last update | 9,625 | 58 | 14.77 s | 9.36 s |

The sum fell from 81.10 to 50.80 s for 52,110 new positions, a 37.4%
reduction. BF16 ran first, followed by INT8. Thermal variation and order
remain possible confounders. The time over all 24 tasks fell from 351.41
to 297.98 s, but the model also generated 14,285 IDs instead of 16,088.
The total conflates faster prefill with shorter replies.

Keep BF16 for reproducible comparisons. The [guide](int8-prefill.md) has the
wider task sample and paired timings that this pilot lacked, measured on
the released kernels.

## Keeping long histories stable

A separate 30-request xhigh trace exposed a prompt reuse problem.
A local read-trimming hook counted reads of at least 4,096 JavaScript
string units. When the eligible text reached 135,000 units, it could
remove older results, changing the prefix long before the current turn.
A private variant kept the opening lines and up to 24 headings of each
eligible [documentation preview](muse-glimmer.md#optional-opencode-context-hook)
within 4,000 units. It left bounded reads and instruction files alone.
Rebuilding the history removed two extra prefix breaks at requests 16
and 29. The last prompt then contained 80,000 IDs instead of 61,744.

On the original 12 requests the same variant reduced new prompt IDs
from 35,088 to 33,768. Two fresh runs per setting in reversed order
averaged 161.74 s on the release and 162.16 s with the variant. A separate
change indexing repeated search lines also showed little benefit.
The 4,000-unit preview and opt-in `QUENCH_STABLE_READS=1` mode have since shipped in the OpenCode hook ([details](muse-glimmer.md#optional-opencode-context-hook)), with stable reads off by default. The next test is a paired replay of the longer trace before considering making stable reads the default. Check the cost of attending to the extra history, exact joins, time to first ID at each break and whether the model can still find the omitted lines. Fewer invalidations alone do not establish a net gain.
