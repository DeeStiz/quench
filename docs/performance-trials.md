# Performance trials, December 31, 2026

Apple M5 Max, 48 GiB, macOS 27.3, internal SSD

**What landed.** The [planner changes](#planning-time) and the
[comparison tool](../tools/stream_compare.py) are in 0.5.0.
The inference and per-call tokenizer results below describe prototypes.
Their remaining checks are [listed separately](current-status.md#next).

The largest measured decode gain was on NemoChonk Nano 95B IQ2_S.
With 14 GiB for experts, decode rose from **42.0 to 54.4 IDs/s**.
Four requests took **5.24 s** instead of **6.32 s**. At the
smallest two budgets the same change had little effect. For smaller models,
the clearest benefit was memory. Llama 3.1 8B saved **6 GiB** on a short
conversation with a 65,536-position limit. Its full process took longer.

On the CPU, [planning a 38-model catalog](#catalog-discovery) took
**11.17 s** against **47.91 s**. The gains from the individual
changes overlap. Their percentages cannot be added together.

These comparisons use separate development builds based on
[`19ef1ab2`](https://github.com/DeeStiz/quench/commit/19ef1ab2dd6b2cf0fd00f20f8b1e626ae46c2c9c).
The prototypes are not in 0.5.0. Its defaults and published speed table
are unchanged.
A planner limit, an expert cache budget and the amount of RAM in a Mac
describe three different things. Every timing below came from the same
48 GiB Mac. No other chip or physical memory size was timed.

## What matched

[108 timed processes](../benchmarks/next-inference-2026-12-31.csv) covered
**31,296 generated IDs and 488 final BF16 score rows**, counting both
sides and repeats. Within each workload the complete output sequences,
final score bytes, draft counts and prefix lengths matched the first
baseline. [42 request records](../benchmarks/next-answers-2026-12-31.csv)
give the lengths and SHA-256 digests once per case. Multiple cases can
use the same text. A final row checks the vocabulary scores at the end
of the request. Earlier rows can differ even when every ID agrees.

| Test | Processes | Output IDs | Final rows | Timing decision |
| --- | ---: | ---: | ---: | --- |
| 95B, four short requests | 72 | 11,520 | 288 | Faster at intermediate SSD budgets |
| 95B, longer prompts, copies and sampling | 16 | 2,688 | 56 | Two pairs per setting |
| Llama 3.1 8B, growing BF16 KV | 4 | 2,624 | 32 | Memory saving, slower process exit |
| Qwen3 0.6B, pairs of query heads | 8 | 8,576 | 72 | Slower long-context decode in both formats |
| Gemma 4 12B, three packed variants | 8 | 5,888 | 40 | No consistent whole-request gain |

These are output checks on fixed requests. None of the 488 requests
was a graded repair or a scored reasoning trial. Tool messages were
fixed inputs. The results do not establish general answer quality,
coverage of every score row, or equivalence across all seeds.
[Open checks](current-status.md#next) cover those gaps.

### How to read the runs

- A is the baseline at `19ef1ab2`. B is the individual candidate in each
  section. Gemma also has C and D. Match the workload, checkpoint, KV,
  expert budget and run number. Two-way order alternated AB and BA.
  Gemma ran ABCD then DCBA. Each letter starts a fresh `stream_cli`
  process in an exclusive window. Model open and close happen once
  per process. The OS file cache was left intact.
- Times are medians over processes. Engine time sums time to first ID
  and decode time over all requests. The mean first-ID time is per
  request within a process. Decode rate excludes each first ID. Process
  elapsed and process CPU include loading and shutdown. These timings
  exclude HTTP, rendering a request and user-visible streaming.
- Peak physical footprint, sampled wired memory and Metal buffer sizes
  measure different things. The first and largest Metal values are from
  request boundaries. A blank disk counter means no positive delta was
  recorded. Each timed process had nominal thermal samples, normal
  memory pressure and zero additional swap-outs. Existing swap use
  was allowed.
- SHA-256 covers the executable, the request set and each request,
  ID array and final score buffer separately. Request and ID digests
  use compact JSON with sorted keys. The hash of the last row uses
  the original bytes. The sampling case always uses seed 57,
  temperature 0.7, top-p 0.9 and top-k 32.
- A thermal change excluded an earlier Llama 8B growing-KV pair and
  one Gemma D process. The timed table uses the completed nominal
  repeats. A heated Llama 8B Q8 pair, an earlier 95B prototype run,
  and a Glimmer prefill baseline also stayed out. Incomplete runs and
  isolated kernels below never contribute to the totals.

## Packing mixed GGUF experts

On the 95B NemoChonk Nano IQ2_S export (revision `e91443894077`), the
two matrices of an expert range from 672 to 1,320 KiB apiece. The old
cache reserved 1,320 KiB for each of the two matrices. The prototype groups
layers by how much padding they would add to each other. It can bind
the larger matrix first even on a layer where that is the down projection.
The file offsets, data, precision, routing and eviction rule are unchanged.
Up to six pools compete with the old layout. Each pool must hold a whole
layer and each group of layers gets the same share of its experts, subject
to rounding and the buffer limit. A tie keeps the original layout.

[53 plans](../benchmarks/next-slots-2026-12-31.csv) use `quench check`
with BF16 KV, 128-row prompt chunks, 16,384 through 131,072 positions,
8–192 GiB of simulated memory and manual or automatic expert budgets.
All 38 paged plans got more slots at the same total memory. All 15 resident
plans stayed the same. At 16,384 positions the automatic 8, 16 and 32 GiB
plans went from 757, 2,611 and 6,318 slots to 801, 3,240 and 7,980. These are slot
counts for simulated Macs. They give no timing for those machines.

With 14 GiB for experts and 16,384 positions, the packed cache holds
6,904 of 14,336 experts. That is under half even though 14 GiB
exceeds half the 27.86 GiB of unpadded expert data.
The verdict changes from “fits” to “tight”.
The maximum context rated at least “tight” and the recommended
context stayed unchanged in all 53 plans. The maximum context rated
“fits” changed in 11.

A separate replay of the 7,196 layer requests from six short prompts
also tried reserving a full layer in each pool before dividing the
remaining space, with as many as twelve pools. At 14 GiB that fit 7,234
experts, but the pools could share fewer slots. The same routed IDs
would have needed 42.95 GiB of reads instead of 39.52 GiB, before
page rounding. We dropped it.

### Timing the same replies

Four short requests ran faster in all four pairs at each of 8, 14 and 16 GiB.
The smallest budgets kept more experts but still spent most of the
request time waiting on the SSD. At 1.29 GiB, the minimum, there was
no measurable speedup. With 22 GiB the two layouts read nearly the
same amount. We kept two slow baseline launches and a long SSD wait
on the second packed run. Seven of the eight pairs favored packing.

| Expert GiB | Pairs | Decode IDs/s | Requests (s) | Process (s) | CPU (s) | Peak GiB | Read GiB | Wait (s) | Faster pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.29 | 6 | 19.1 → 19.1 | 12.33 → 12.35 | 13.15 → 13.16 | 7.26 → 7.26 | 2.31 → 2.31 | 90.5 → 90.0 | 8.79 → 8.75 | 3/6 |
| 1.91 | 6 | 20.5 → 20.5 | 11.78 → 11.72 | 12.62 → 12.55 | 7.00 → 6.94 | 2.93 → 2.93 | 85.0 → 84.0 | 8.33 → 8.22 | 4/6 |
| 4 | 4 | 25.0 → 26.5 | 10.20 → 9.89 | 11.43 → 10.77 | 6.17 → 5.94 | 5.02 → 5.02 | 69.2 → 66.2 | 6.97 → 6.62 | 3/4 |
| 8 | 4 | 33.2 → 35.8 | 8.18 → 7.67 | 9.20 → 8.66 | 5.23 → 4.87 | 9.02 → 9.02 | 51.9 → 47.2 | 5.21 → 4.84 | 4/4 |
| 14 | 4 | 42.0 → 54.4 | 6.32 → 5.24 | 7.67 → 6.40 | 4.53 → 3.78 | 15.03 → 15.03 | 33.7 → 26.5 | 3.59 → 2.75 | 4/4 |
| 16 | 4 | 53.6 → 61.0 | 5.40 → 4.68 | 6.68 → 5.89 | 3.93 → 3.55 | 17.03 → 17.03 | 27.6 → 21.8 | 2.86 → 2.27 | 4/4 |
| 22 | 8 | 63.5 → 65.9 | 4.50 → 4.36 | 5.99 → 5.79 | 4.04 → 3.67 | 23.03 → 23.02 | 19.1 → 18.8 | 2.06 → 1.97 | 7/8 |

Peak is process physical footprint. Read is the change in Darwin's disk
read counter during the requests. Wait sums the expert store's prompt
and generation waits. The last column counts pairs with less engine time.

To repeat the plain runs, use `stream_cli` with 4,096 positions, a 128-row
prompt chunk, BF16 KV, plain greedy decoding and the listed SSD budget.
Use the model's default chat template with a single user message on
each turn. The first message is “In three concise sentences, explain
why rust appears on iron and how to slow it down.” Then run the `patch` case from
[reasoning_bench](../tools/reasoning_bench.py), repeat the first
question and run `trace`. Each process saw the same 273 prompt IDs
and generated 40, 48, 40 and 32 IDs respectively. Prefix reuse was off.
The expert store lived across all four requests. The input digest
was `9a8f4c564e83557e`. Requests sum time to first ID and decode.
The decode rate counts only the 156 IDs after the four first IDs.

### Longer prompts, copied drafts and sampling

Two more pairs per setting used 512-row prompt chunks and eight-ID
matches for copied drafts. A 1,088-ID code review prompt, the patch
task and three suggested test cases for sorting dates each produced
24 IDs. The last used seed 57, temperature 0.7, top-p 0.9 and top-k 32.
The other workload asked to copy C source (2,665 prompt IDs), write a
merge function and answer the same chat question twice. The code
examples used `src/decoder_graph.c` at `19ef1ab2`.

| Workload | Expert GiB | IDs | Drafts accepted/proposed | Requests (s) | Process (s) | Read GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code review and sampling | 8 | 72 | 6/7 | 7.97 → 7.42 | 9.00 → 8.42 | 60.8 → 58.9 |
| Code review and sampling | 16 | 72 | 6/7 | 5.96 → 5.04 | 7.24 → 6.26 | 43.8 → 35.8 |
| Copy, write and chat | 4 | 264 | 33/49 | 20.93 → 19.97 | 21.83 → 20.87 | 163.8 → 157.6 |
| Copy, write and chat | 14 | 264 | 33/49 | 12.84 → 12.17 | 14.05 → 13.35 | 89.6 → 76.9 |

The extra slots can also split a busy pool. For
example, at 8 GiB, the median number of experts read during prefill
increased from 25,412.5 to 25,739.5, but fell from 5,364.5 to 4,655
during decode. These small samples include both orders and show
the cost of each workload, with no claim about the sampling
distribution on other seeds.

### Picking a slot

Another prototype remembers the best eviction candidate in each block
of 32 slots. It preserved every placement in the 7,196-request replay
at eight budgets with both layouts. Randomized checks made 180,000
comparisons against a full scan over 60,000 updates.

| 8 GiB layout | CPU per replay (ms) | Elapsed per replay (ms) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| Original | 110.54 → 12.79 | 111.40 → 12.81 | 15.86 → 15.86 |
| Packed | 32.93 → 9.40 | 33.62 → 9.98 | 15.88 → 15.88 |

Each process replayed the trace three times. The medians use four
processes per version in both orders.
This comparison includes neither SSD reads nor model execution.
It cannot be added to the measured throughput gain.

## Growing KV on demand

Llama 3.1 8B Instruct 4-bit (`241a666dad6c`) kept a 65,536-position
limit. B backed the first 16,384 positions with physical memory and
could grow as needed. The longest prompt here had 8,192 IDs. The
eight requests per process included code, reasoning, sampling and
a tool result with 213 reused IDs. Both builds used BF16 KV,
1,024-row chunks, eight-ID copy matches and a two-entry parking
limit of 5 GiB.

| Median | Fixed backing | Growing backing |
| --- | ---: | ---: |
| First and maximum observed Metal allocation | 12.31 GiB | 6.31 GiB |
| Peak process footprint | 12.52 GiB | 6.53 GiB |
| Mean time to first ID | 0.380 s | 0.389 s |
| Decode | 125.27 IDs/s | 126.36 IDs/s |
| Eight requests | 8.21 s | 8.24 s |
| Process including shutdown | 9.15 s | 9.80 s |
| Process CPU | 1.10 s | 1.61 s |

The 6 GiB saving applies while the used context stays short. A full
context can still require the full allocation. Releasing many mapped
buffers at exit was costly. Batching the releases and trimming before
close gave inconsistent results in isolated trials.

Separate fixed-versus-growing checks crossed page boundaries, paused,
trimmed and restored state up to 32,800 positions. Qwen3 0.6B with
K8/V4, Qwen3.5 4B with BF16 and Llama 3.2 1B with BF16 matched on
IDs, final scores, reused lengths and drafts. Setting a 131,072-position
limit for the latter two did not exercise a full 131,072-token prompt.
A later design with smaller initial allocations has only host checks.

## Compressed attention

Sharing an unpacked key and value between two query heads helped
some isolated shapes. On Qwen3 0.6B 4-bit (`73e3e38d9813`), both
formats decoded more slowly with the paired kernel. The two builds
used a 40,960-position limit, 2,048-row chunks and plain decoding.
Seven short prompts, an 8,192-ID prompt and a 32,768-ID prompt
generated 1,072 IDs per process. The last prompt generated 128.

| KV | Last prompt, IDs/s | All nine, IDs/s | Engine (s) | Process (s) | CPU (s) | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8 | 126.07 → 123.70 | 351.48 → 343.73 | 7.20 → 7.13 | 7.49 → 7.40 | 0.35 → 0.34 | 2.55 → 2.55 |
| K8/V4 | 119.25 → 115.44 | 332.62 → 324.22 | 7.78 → 7.87 | 7.99 → 8.11 | 0.32 → 0.33 | 2.07 → 2.07 |

A separate kernel changed how partial attention results were combined.
The median ratio of baseline to block-reduction time over 40 timed
shapes was 2.93 on Metal 4.2 and 2.99 on Metal 4.1. Each library
also passed 64 guard cases. That ratio describes one dispatch.
It gives no model-level speedup. Neither kernel justifies changing
the hardware selector across Apple GPU families.

With shader validation enabled, the existing `qd_tile_probe` reported
a constant-expression compile error on both library paths and fell
back. The attention guards completed. This leaves the matrix-unit
probe itself unqualified in that configuration.

## Gemma 4 packed decode

Gemma 4 12B Q4_K_M used BF16 KV, 512-row chunks, 16,384 positions
and plain decoding. The 7,121,861,440-byte GGUF had SHA-256 prefix
`027cf331184ea50b` for the concatenated first and last MiB. The five
requests included one sampled reply and a prompt of 8,192 IDs.

| Packed Q4_K and Q6_K paths | Decode IDs/s | Engine (s) | Process (s) | CPU (s) | Metal GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, existing | 53.79 | 18.01 | 18.79 | 0.64 | 7.42 |
| B, both | 54.72 | 18.26 | 18.82 | 0.58 | 7.42 |
| C, projection only | 51.92 | 20.37 | 20.84 | 0.59 | 7.42 |
| D, GeGLU only | 53.69 | 18.00 | 18.76 | 0.64 | 7.42 |

The combined kernel raised decode rate a little but the first ID took
0.98 s on average against 0.88 s. Both full runs count, including the
slow first projection-only run. Faster isolated matrix products did
not translate into a reliable request-time saving.

## Reusing prompt and draft work

- **Muse Glimmer 1.5 30B Quench4.** One pair tried shorter initial copy
  verification blocks with BF16 prefill, a 16-row DFlash2 cap and an
  eight-ID copy match. A paused reply split at 85 + 59 IDs on the
  baseline and 53 + 91 on the prototype. The joined 144 IDs matched
  each other and the continuous control. The resumed final scores
  matched between builds, but differed from the control on **both**
  builds. The paused request reused 30 IDs and the control reused
  zero. This comparison cannot establish cold-state equivalence.
  A separate feed-forward kernel has only isolated timings.
- **Qwen4.** The earlier [repair comparison](experiments.md#graded-repairs-on-larger-models)
  motivated checkpoints inside shorter prompts. The prototypes have
  no paired repair result. Replaying a prefix in a different chunk
  can change rounding even with greedy decoding.
- **Resident NemoChonk.** The SSD results use plain or copied drafts.
  They say nothing about the prototype that uses the model's MTP head
  when a long copy is unavailable. There is no paired resident result.

## Tokenization

A per-call cache remembered exact normalized pieces 3–22 bytes long
while encoding inputs of at least 2,048 bytes. It used up to 16 KiB
for 512 entries, checked the full bytes on a hit and bypassed Gemma
BPE. The change also skipped redundant scans. This cache is separate
from the server's [reuse of chat segments](server.md#tokenized-chat-segments).

[56 cases](../benchmarks/next-encoding-2026-12-31.csv) used eight local
tokenizers. Each had four fresh processes per version with warm
`qt_encode` calls inside each process. The baseline, candidate and
an earlier cache variant ran in the order ABCCBACBAABC. The table
compares A and B. The timings exclude tokenizer creation and I/O.
The seven cases generated **2,121,689 encoded IDs** in total across
the eight models, counting each case once. The ID streams matched.

| Tokenizer | C source | Manual | Tool text | Mixed scripts | Random words | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | -34% | -14% | -40% | -33% | 0% | 78.4 → 77.8 |
| Llama 3.1 8B | -14% | -4% | -30% | -56% | 0% | 58.2 → 57.1 |
| Qwen3.5 4B | -33% | -16% | -40% | -33% | 0% | 109.8 → 109.5 |
| Glimmer 30B | -13% | +1% | -24% | -44% | -3% | 145.0 → 145.3 |
| Qwen4 35B | -13% | -6% | -7% | -56% | 0% | 16.9 → 16.9 |
| NemoChonk 95B | -10% | -1% | +5% | -46% | +2% | 54.3 → 54.3 |
| GPT-OSS | -7% | -2% | -16% | -43% | +1% | 145.4 → 145.5 |
| Nemotron-H | -14% | -3% | -1% | -48% | +4% | 99.8 → 99.7 |

Percentages show the change in elapsed time per call. Negative means
faster. CPU milliseconds, two shorter inputs, iteration counts and
process peak RSS are in the CSV. The input and output digests cover
the complete seven-case batch for that tokenizer. All process endpoints
were thermally nominal with normal memory pressure and no swap-outs.

The source joined `engine.c`, `tokenizer.c`, `decoder_graph.c` and
`model_plan.c` from `src/` at the baseline. The manual joined the
server, runtime and command guides and the README. The tool workload
repeated 768 read calls with different file names. Mixed scripts
repeated a multilingual passage 560 times. The random control used
10,000 twelve-letter words with seed 207. Repetition explains why
the mixed case benefited much more than the random control. On the
95B tool input time rose from 8.31 to 8.74 ms. This trial says
nothing about generation speed.

A separate combined word scanner matched 34,388,192 boundaries on
1,158,480 inputs across eight split rules, including malformed UTF-8.
It passed 1,152,956 tokenizer reference cases, 32 chat renders and
six parses. Against the baseline on 23 installed checkpoints,
821,290 encoded IDs and 1,541 records spanning encoding, decoding,
format lookup and chat queries agreed. Its timing run started
thermally elevated and is excluded. The table above covers the
simpler cache without this scanner.

## Planning time

These CPU tests measured process launch through exit. They ran
`quench check` or `quench-server --plan` without loading a model for
generation or binding a port. Each setting ran twice per build in
opposite orders on the same Mac. The OS file cache stayed intact.
[Per-process measurements](../benchmarks/next-planning-2026-12-31.csv)
include CPU, peak RSS, temperature, pressure, swap-outs and the SHA-256
of the output. All builds within a case returned identical JSON bytes
and exit status. All endpoints were nominal with normal memory pressure
and zero additional swap-outs.

### Reading GGUF metadata

The first version (`91fb990a`) read short GGUF strings separately,
buffered JSON reads and reused Gemma companion scratch sizes across
capacity probes. That helped catalog discovery but regressed individual
GGUF plans. The revised reader walked vocabulary lengths in blocks of
up to 8 KiB. The two versions have different timings.

| GGUF, 8,192 positions | Baseline (s) | First (s) | Blocks (s) |
| --- | ---: | ---: | ---: |
| Gemma 4 12B Q4_K_M | 0.459 | 0.497 | 0.060 |
| Gemma 4 26B UD-Q4_K_M | 0.443 | 0.470 | 0.062 |
| Qwen3.8 27B IQ3_S | 2.101 | 2.242 | 0.254 |
| Qwen4 35B Q3_K | 0.840 | 0.906 | 0.169 |
| Muse Glimmer 30B IQ3_S | 1.026 | 1.112 | 0.158 |
| NemoChonk 95B IQ2_S | 1.492 | 1.619 | 0.192 |

The command used default expert and MTP settings.

```sh
build/quench check MODEL --memory-gib 48 --capacity 8192 --gpu-family 10 --chunk 128 --json
```

The Qwen3.8, Glimmer and NemoChonk exports were `b00a77081c17`,
`910b6e20c976` and `e91443894077`. For Gemma 12B, Gemma 26B and Qwen4
the SHA-256 prefixes of the first and last MiB joined together were
`027cf331184e`, `79272ad80fa6` and `742a4b3a2469` respectively.

### Reusing a NemoChonk layout

The planner reopened the checkpoint to identify the layout and size
the MTP head for each candidate context. The layout change kept those
values for a single plan. It still recomputed all context-dependent
costs. On the 32 GiB, 65,536-position case, the first reader alone took
10.95 s against 9.88 s in the initial series. The later series tested
the revised reader both alone and with layout reuse.

| Format | GiB | Positions | MTP | Expert GiB | Baseline (s) | Layout (s) | Blocks (s) | Both (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GGUF | 16 | 16,384 | 0 | auto | 4.146 | 0.531 | 0.516 | 0.077 |
| GGUF | 32 | 65,536 | 1 | auto | 9.963 | 0.559 | 1.202 | 0.083 |
| GGUF | 48 | 16,384 | 3 | 8 | 2.578 | 0.545 | 0.312 | 0.071 |
| GGUF | 128 | 131,072 | 0 | all | 1.238 | 0.529 | 0.152 | 0.068 |
| KS33 | 16 | 16,384 | 2 | auto | 0.503 | 0.396 | 0.246 | 0.148 |
| KS33 | 64 | 65,536 | 3 | all | 0.350 | 0.317 | 0.092 | 0.064 |

The 32 GiB case with both changes ran in 84.7 and 80.4 ms. CPU time
went from 9.924 to 0.081 s and peak RSS from 5.81 to 5.62 MiB. These
are planner timings, with no change to generated tokens measured here.
The KS33mg conversion had a `quench_nemochonk.json` SHA-256 beginning
`3bd21a3bbb04`. Both series set the chunk to 128 and GPU family to 10.
For example, the 32 GiB case ran as follows.

```sh
build/quench check MODEL --memory-gib 32 --capacity 65536 --gpu-family 10 \
  --chunk 128 --mtp 1 --expert-memory auto --json
```

### Catalog discovery

The first version cut planning for a 38-model catalog from 48.27 to
21.30 s at a 48 GiB limit. Its original five limits covered 8, 16, 32,
48 and 128 GiB. The revised builds were checked at 32 and 48 GiB.

| Limit | Models | Baseline (s) | Blocks (s) | Both (s) | CPU, baseline → both (s) | RSS, baseline → both (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 GiB | 35 | 45.19 | 11.58 | 10.95 | 44.88 → 10.85 | 281.2 → 292.9 |
| 48 GiB | 38 | 47.91 | 11.21 | 11.17 | 47.66 → 11.14 | 288.7 → 297.0 |

The catalog counted models admitted at each budget. That count differs
from the list served by a running, separately configured server.

```sh
build/quench-server ~/models/Qwen3-0.6B-4bit --plan --no-autotune \
  --models-dir ~/models --plan-memory-gib 48 --plan-gpu-family 10
```

## Verification scope

- **CPU and build checks.** The portable suites for expert packing,
  slot selection, their combination, on-demand KV, layout reuse, the
  block reader and the revised word scanner passed. Both slot-selection
  builds produced the native stream executable and Metal library.
  The warm tokenizer harness passed its input check only for the
  revised scanner. Its replacement timing run is still open.
- **Other SSD layouts.** The converted 95B checkpoint at 8 GiB for
  experts, and GPT-OSS, Nemotron Lightning and Qwen3.5 35B at 4 GiB,
  each produced matching plans at 4,096 positions. These were
  planning checks. No inference result follows from them.
- **Independent comparison.** The additional GPU check stopped
  because the selected Python environment could not import MLX.
  The corrected launch passed its dry run. The GPU comparison
  and its downstream SSD test did not run to completion.
- **Comparison tool.** A separate Qwen3 0.6B smoke test of the
  stream comparison tool matched 1,024 IDs, 16 final rows and 512
  intermediate score rows across its timing and score modes. It is
  outside the 108 processes above. It does not supply the missing
  score traces for other models.
- **Source size.** Using `cl100k_base`, the revised readers and
  planners took 11 source and test files from 71,183 to 72,984
  tokens. The comparison tool took four tool and test files from
  4,158 to 8,104. These counts describe code size and are independent
  of generated token counts.
