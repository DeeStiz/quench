# Glimmer 1.5 on an OpenCode conversation

Start with the [xhigh results and engine comparison](muse-glimmer-engines.md)
for a summary across releases, separate live runs and the precision tests.
The [last selector comparison](#fresh-processes-with-the-complete-selector)
uses 35,088 new positions after filtering repeated results.

These are follow-up measurements on the 48 GiB M5 Max. The
[workload and original comparison](muse-glimmer.md#december-19-xhigh-workload)
and [replay instructions](muse-glimmer.md#following-recorded-responses)
describe the December 18 OpenCode session. All input, tool results, model
answers and traces stayed local.

## How to read the timings

Unless otherwise stated, compare the same 12 main requests **before**
the repeated-result filter. They contain 39,973 new and 349,831 reused
prompt positions in total. They use the same 131,072-token capacity,
2,048-row chunks, early mark, BF16 KV and 2 GiB host snapshot limit.
The target is `a40eef960bfbb0afd41ced4ba1fc168f46d968bf`. The DFlash-2
assistant is `1966a87abdb368b106ae19d1382667ecf6d0b928`. Verification
uses up to five rows unless otherwise noted.

The replay renders xhigh (512), temperature 1, top-p 0.95 and top-k 64.
Each request uses seed 20261218 plus its original one-based index. The
model makes a fresh draw, which we compare with the plain decoder on that
prefix. The replay then supplies the stored token so the next step sees
the recorded conversation. A complete comparison covers 5,089 draws,
including first tokens. Decode throughput counts the remaining 5,077
tokens after subtracting time to first token in each request. First
answer time is measured from the first request to the first answer token.

Fresh-process totals sum wall time inside model requests. They exclude
model loading, OpenCode and tools. Temperature and clock changes can mask
small gains even between consecutive runs. For smaller changes we also
time the competing kernels on identical positions in one process,
rotating which runs first. These diagnostic passes repeat work and are
excluded from the fresh-process totals.

## DFlash-2 on the same build

On 144d47d the only change between runs was whether to load the
assistant at a five-row verification cap. This comparison uses the
[repeat index](muse-glimmer.md#optional-opencode-context-hook) on the
recorded question. It gives 35,088 new prompt IDs and 324,705 reused
positions across the same 12 requests. The last prompt has 38,320 IDs.
Each row below starts in a fresh process with a cold conversation cache.

| Order | Sum to first ID (s) | Decode (s) | Decode IDs/s | First tool (s) | First answer (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 53.79 | 172.96 | 29.35 | 27.36 | 196.88 | 226.79 |
| DFlash-2 | 57.30 | 109.27 | 46.46 | 28.44 | 148.82 | 166.60 |
| DFlash-2 | 56.74 | 110.59 | 45.91 | 27.81 | 148.97 | 167.37 |
| Plain | 58.46 | 180.61 | 28.11 | 30.09 | 209.03 | 239.10 |

The assistant saved 65.96 s on average, from 232.95 to 166.98 s
(28.3%). Sum to first ID rose by 0.90 s while decode fell by 66.86 s.
Across both runs per configuration decode rose from 28.72 to 46.18
IDs/s. The first tool timings overlap. The final answer began 54.06 s
earlier on average.

All four runs matched the 5,089 target draws before feedback and all
reused lengths. Each assisted run accepted 3,166 of 4,658 proposed
tokens over 1,911 blocks including single-row steps. Of the proposals
reached before a mismatch, 1,197/1,246 matched in tool arguments,
1,210/1,893 in reasoning and 537/664 in the final answer. An early
mismatch also discards any unexamined proposals in the block.

Thermal state was fair and pressure normal, with no swapouts. The largest
reported process footprint rose from 2.46 to 3.20 GiB, excluding weights
mapped separately. These numbers characterize this response path.
A live answer can make different calls and choose a different length.

## Reading several keys at a time

The grouped attention kernels can issue independent dot products
before updating the softmax. The global kernels and single-head local
kernel handle six keys together. The four-head local kernel handles
two. The smaller tile keeps fewer values live across the four heads.
The score reduction, key order and FP32 update per query head stay
the same. A single-key tail covers uneven partitions.

On every fourth verification batch within each width in a diagnostic
replay, all 328,530,048 BF16 scores matched the prior implementation,
including speculative rows past a mismatch. GPU time for target
verification fell on 474 of 475 pairs. The median reduction was 3.65%.
The 169 two-row pairs saved a median 3.77% and the 158 five-row pairs
saved 2.91%. This measures the change to target verification alone.

| Build | Sum to first ID (s) | Decode (s) | IDs/s | First answer (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 789a463 | 69.67 | 137.76 | 36.86 | 185.29 | 207.46 |
| Key tiles | 69.22 | 134.33 | 37.79 | 182.03 | 203.59 |

Both runs matched every target draw and reused length. Both accepted 3,179
of 4,594 proposals. Peak process footprint was 3,428,108,592 bytes across
the two runs. Pressure was normal, thermal state at most fair and there
were no swapouts. Separate comparisons covered single-key tails, ring
wrap and contexts through 131,072. The previous plain decoder, new plain
decoder and all assisted caps from two to eight matched on 316 transitions
each and every final BF16 logit row, including retries and interruptions.

## Reducing work in the assistant

Each of the five assistant layers projects 16 rows. A SIMD group now
computes a 16 by 32 output tile directly from the packed weights, with
the accumulators in registers. The previous projection staged weights
for a 64-row batch. The inner loop uses eight 16-element steps. An earlier
version compared its induction variable to a moving upper bound and made
the assistant slower on all 1,895 paired blocks, even though it ran the
same number of steps. Keeping that bound constant matters on this M5 Max.

Attention still sees the entire 16-row mask block. Up to 16 partitions
process the visible range in 32-key tiles. Each produces an FP32 numerator,
maximum and sum. The existing attention merge combines them before BF16
rounding. This changes the assistant's reduction order and can change its
proposals. The target still samples each position with its own causal mask.

### Recorded conversation

| Build | Sum to first ID (s) | Decode (s) | IDs/s | First answer (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| f68b789 | 63.85 | 124.47 | 40.79 | 168.05 | 188.36 |
| Both changes | 63.49 | 121.96 | 41.63 | 165.58 | 185.49 |

All target draws and reused lengths matched. The target accepted
3,179 of 4,594 proposals before and 3,177 of 4,597 after. Peak process
footprint was 3,440,544,024 bytes across the two runs. Planned GPU
scratch grew by 4,259,840 bytes to 250,724,352 bytes at 131,072 positions.

### Testing the changes separately

In a diagnostic build we ran every turn once, then retried that exact
prompt three times. Each variant ran once per turn and three times in
each position. The table counts decode after the first ID, excluding the
prefill for the initial request and the prompt restores for the retries.

| Assistant | Decode (s) | GPU decode (s) | IDs/s |
| --- | ---: | ---: | ---: |
| f68b789 | 128.84 | 127.09 | 39.40 |
| Direct projection | 126.92 | 125.19 | 40.00 |
| Attention partitions | 127.95 | 126.20 | 39.68 |
| Both changes | 126.13 | 124.40 | 40.25 |

All 5,089 draws matched the plain decoder in each variant. The combined
change reduced decode time on 11 of 12 turns and by 2.1% in aggregate.
Pressure was normal, thermal state at most fair and no swapouts occurred in either experiment.

Separately, all 614,400 BF16 projection values across the five shapes
matched. Across 19 attention cases including ring wrap, the maximum
relative RMS difference was 0.00102 and the maximum absolute difference
was 0.001953125. The plain decoder and assisted caps two through eight
each matched the reference across 316 transitions and all final BF16
logit rows. The HTTP test also exercised xhigh and a tool call.

## Keeping the running attention maximum

When no dot product in a tile exceeds the running maximum, the old
softmax would multiply the numerator and denominator by one for each
key. The new path evaluates the exponentials independently and adds the
terms in the same order. Tiles with a new maximum and one-key tails
keep the full recurrence.

Four-head sliding attention handles four keys per tile. Other decode
kernels handle eight. With two KV heads, a slot index through the
engine limit of 131,200 fits in a 32-bit element offset. Other layouts
still use 64-bit arithmetic.

In a diagnostic replay, each sampled target batch ran four times in
rotating order. All 328,530,048 BF16 vocabulary scores matched, including
those in rejected rows. The table shows time spent verifying the same
475 batches. It excludes assistant time and prefill.

| Target variant | GPU seconds | Median reduction from 1024b20 | Pairs faster |
| --- | ---: | ---: | ---: |
| 1024b20 | 24.456 | — | — |
| Skip redundant scaling | 23.877 | 2.17% | 465 |
| Also use four and eight keys | 23.876 | 2.18% | 462 |
| Also specialize two KV heads | 23.557 | 3.60% | 474 |

The two-row and five-row batches saved a median 3.56% and 3.87%
respectively. Separate checks covered 200 combinations of head counts,
ring wrap, tails and lengths through 131,200. All 112,369,920 FP32
partial values matched.

| Build | Sum to first ID (s) | Decode (s) | IDs/s | First answer (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024b20 | 63.65 | 122.93 | 41.30 | 166.50 | 186.62 |
| Updated attention | 64.33 | 119.68 | 42.42 | 164.71 | 184.06 |

Both fresh processes matched all 5,089 target draws and 349,831
reused positions. Both accepted 3,177 of 4,597 proposals. The 95th
percentile time per decode block, including prediction and target
draws, fell from 84.99 to 81.54 ms. Peak process footprint was
3,433,662,648 bytes across both runs. Pressure was normal,
thermal state at most fair and swapouts stayed at zero.

## Verification indices and residual normalization

Each verification lane works on 16 weights at a time. The graph checks
the strip and output alignment and the full uncompressed element count
before using 32-bit weight indices. The largest supported matrix has
6,656 × 202,048 elements. An intermediate half exactly represents each
integer from 0 through 15. Products, offset correction and accumulation
remain in FP32. The assistant uses the same kernel for its vocabulary.

The 6,656-channel residual kernel loads 26 activations, residuals and
post-norm weights per thread before the first reduction. It keeps the
same BF16 rounding points and reuses the rounded residual in the second
norm. Other hidden sizes keep the original loop.

Two diagnostic passes rotated four variants on every fourth batch in
each width. The first compared indexing and conversion on top of
`7c844c1`. The second tested normalization with just the conversion
enabled. Each target comparison covered 475 batches and 328,530,048 BF16
scores. The first also compared 381,870,720 scores in 473 assistant
batches. Every score matched, including unused speculative rows.

| Change | Median GPU time saved | Faster batches |
| --- | ---: | ---: |
| Target, 32-bit indices | 5.61% | 467/475 |
| Target, 4-bit conversion | 4.76% | 472/475 |
| Target, both | 8.57% | 475/475 |
| Assistant, both | 3.98% | 473/473 |
| Target, specialized residual | 3.17% | 471/475 |

The percentages have different denominators. The residual test only
changes the 104 normalizations in one verification batch. The following
fresh processes include prefill, sampling, draft and target costs.

| Build in run order | Sum to first ID (s) | Decode (s) | IDs/s | First answer (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7c844c1 | 63.78 | 118.72 | 42.76 | 163.40 | 182.55 |
| Conversion alone | 63.84 | 113.11 | 44.88 | 158.73 | 177.00 |
| Conversion and indexing | 63.55 | 108.66 | 46.72 | 154.57 | 172.26 |
| Both plus residual | 63.50 | 106.70 | 47.58 | 152.84 | 170.23 |
| Conversion and indexing | 63.55 | 108.82 | 46.66 | 154.59 | 172.41 |
| 7c844c1 | 63.55 | 118.77 | 42.75 | 163.24 | 182.35 |

All six runs matched the reference on 5,089 target draws and 349,831
reused positions. Each accepted 3,177 of 4,597 proposals. The combined
build reached 40.95 IDs/s on the final turn. Peak process footprint
across the six replays was 3,429,714,200 bytes. Thermal state stayed at
or below fair, pressure was normal and there were no swapouts.

Separate checks matched 61,541,376 BF16 residual and update values in
64 cases across hidden sizes 128 through 8,192, both with and without a
following norm. The prefill test matched 40 complete logit rows. Widths
two through eight each matched plain decode on 316 transitions and the
final scores. The 131,072-token memory plan stayed at 18,498,912,256
bytes, including 250,724,352 bytes of scratch.

## First request and reuse across projects

The native chat renderer counted the first request below by adding one
component at a time. The recorded session used the original OpenCode
tool catalog. The hook removes a second copy of identical marked build
rules, adds guidance for bounded reads, and works with the server's
shorter descriptions for three known tools.

| Component | Original IDs | With Glimmer hook and compact tools |
| --- | ---: | ---: |
| Chat template and user question | 157 | 157 |
| OpenCode instructions | 1,311 | 1,311 |
| Code Mode and MCP instructions | 2,453 | 2,453 |
| Available skills | 1,585 | 1,585 |
| Global, project, shared and local rules | 7,804 | 6,033 |
| Date, environment and final guidance | 452 | 491 |
| Tool definitions | 3,685 | 3,248 |
| **Total** | **17,447** | **15,278** |

The template, instructions and user question already exceed 10,000
tokens before the tool definitions. Preserve the rules and check how
much work the next conversation can reuse.

A separate test switched among six OpenCode requests. It took the
first 12 response IDs from each of two runs of a coding task, the
recorded speed question and a fresh read-only session. The order was
question, code A, reader, code B, question, reader. The first two
prompts shared 3,262 IDs. Only the first 2,048 could be kept at an
existing chunk boundary. The reader shared 11,415 with the question
and could use the deeper checkpoint.

The reference was 144d47d. Both builds used the same xhigh sampling,
DFlash-2 capped at five rows, eight snapshot slots, a 2 GiB host
limit and the early prefix option. Each process began empty.

| Order | First request (s to first ID) | Switch to code A (s to first ID) | All six requests (s) |
| --- | ---: | ---: | ---: |
| One checkpoint | 23.54 | 18.39 | 46.14 |
| Two checkpoints | 23.19 | 14.46 | 41.60 |
| Two checkpoints | 21.93 | 14.00 | 39.79 |
| One checkpoint | 21.65 | 16.71 | 42.17 |

The second request reused 2,048 positions instead of zero, saving
3.32 s on average. The final four kept 11,415, 11,896, 15,278 and
13,151 positions in both builds. All 72 target draws matched. The
shallow checkpoint added 144 MiB and roughly 11 ms of copying on
the first request. Peak snapshots grew from 1,593 to 1,721 MiB. By
request four the shallow checkpoint had yielded its space. Pressure
stayed normal with fair thermals and no swapouts.

On the uninterrupted 12-turn question the extra checkpoint had no
opportunity for a hit. A fresh run took 168.84 s against the previous
170.23 s. Treat that difference as run variation. All 5,089 target
draws and 349,831 reused positions matched. Copying checkpoints took
54 ms compared with 48 ms.

## Cancelling a long prompt

Send the first recorded 15,278-token xhigh request to a fresh HTTP
server with BF16 KV, DFlash-2 capped at five rows, 2,048-token prompt
chunks, early marks and 2 GiB of host parking. Use the same model
revisions and sampling as [the replay](#how-to-read-the-timings).
After the initial assistant role event, wait for the indicated delay
and reset the connection. Immediately send a second streaming xhigh
request. Measure from that submission to its first nonempty delta.
The server stays loaded across the two requests.

| Second request | Delay before reset | 2f0c76e | With disconnect checks | Reused on the new build |
| --- | ---: | ---: | ---: | ---: |
| New 147-token question | 0.5 s | 20.06 s | 1.98 s | 30 |
| Same prompt | 0.5 s | 20.46 s | 20.32 s | 2,048 |
| Same prompt | 7 s | 14.31 s | 14.60 s | 6,144 |

The first row averages two fresh servers per build in opposite orders.
The retries have one measurement per build and delay. With a 32-token
output limit the streamed text and finish reason matched within
each pair. The old build finished the abandoned prompt and then reused
all of it on an exact retry. Checking the connection between chunks
frees the engine for other requests. Keeping a completed chunk in spare
memory avoids repeating that work on an immediate retry. A reset can
still arrive during a chunk, and a graceful disconnect can remain
undetected until a write fails.

A separate HTTP test finished a 5,552-token prompt after the client
closed its write side. Resetting a different request stopped it at
4,096 of 10,145 input positions. The original prompt still reused
5,552 positions and returned the same output. The interrupted prompt
then resumed at 4,096. Each server planned 17.23 GiB at the 131,072-token
capacity used for the recording. Thermal state was fair and
pressure normal at the sample points with no increase in swapouts.

## Distributing short verification batches

With three or four target rows, one SIMD group now handles a single
sliding-window query head or two global query heads. Larger batches still
share each KV read across four heads. The projection also
addresses a pair of packed 32-bit words directly. Each pair contains 16
INT4 weights. The reader already requires complete 512-column strips.

Four paths ran on each multi-row batch, rotating their order within
each width. All 1,311,695,616 BF16 target scores and 1,527,684,928
assistant scores matched byte for byte, including unused rows. The
assistant changed only its vocabulary projection.

| Change from e862d64 | Target GPU time (s) | Median saving per target batch | Faster batches out of 1,895 |
| --- | ---: | ---: | ---: |
| Reference | 96.903 | — | — |
| Attention groups | 96.470 | 0.22% | 1,228 |
| Packed addresses | 96.502 | 0.44% | 1,487 |
| Both | 96.030 | 0.65% | 1,666 |

The attention change applied to 590 batches. On those, both changes
together saved a median 2.12% and improved 574 batches. The assistant
took 14.586 s on the reference and 14.573 s with both changes. These
are sums of GPU intervals, excluding single-row work, sampling and
prompt processing.

Six fresh processes replayed the conversation in forward and reverse
order. All matched the 5,089 target draws before feedback, the 11 reuse
boundaries and 3,177 accepted proposals out of 4,597.

| Build | Sum to first ID (s) | Decode (s) | Decode IDs/s | First answer (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 52.82 | 100.86 | 50.34 | 135.44 | 153.72 |
| Groups | 68.54 | 114.90 | 44.19 | 164.71 | 183.48 |
| Both | 67.47 | 113.50 | 44.73 | 162.53 | 181.01 |
| Both | 65.37 | 109.37 | 46.42 | 156.96 | 174.78 |
| Groups | 64.94 | 109.57 | 46.34 | 156.61 | 174.55 |
| Reference | 64.11 | 108.35 | 46.86 | 154.86 | 172.50 |

The reference finished sooner in both orders. Its two runs differed
by 18.78 s including an 11.29 s swing in prompt time, where neither
change applies. A further pair on each build put the reference at
165.31 and 172.92 s and both changes at 171.76 and 172.27 s.
These runs do not establish a shorter end-to-end time. All ten ran
at up to fair thermal state, with normal pressure and no swapouts.
The largest reported process footprint was 3.34 GiB.

To check the effect under sustained decode, two more passes ran each
batch once. Within each width, the first pass assigned batches to
reference, candidate, candidate and reference in sequence. The second
pass reversed each assignment. All 5,089 draws and reuse lengths still
matched. Summing the times from submission through completion on the
1,895 target batches gave 92.157 s versus 91.695 s. The 590 batches
with three or four rows accounted for 0.435 s of that 0.462 s saving.
GPU time alone fell from 91.289 to 90.827 s. The measured benefit is
local to verification.

These runs used macOS 27.2.1. The planner reported 18,498,912,256 bytes
with this assistant. Observed Metal allocation and wired bytes were
unavailable in the replay. The HTTP test also checked xhigh streaming,
a tool round trip and token counts. With row limits two through eight
the GPU test matched 316 transitions per limit against plain decoding.

## Prefill projections and visible attention tiles

For batches of 1,024 through 2,048 tokens, a SIMD group now computes two
16-by-32 tiles directly from the packed weights on selected projections.
Gate and up share each tile. The SwiGLU keeps its original BF16 rounding
points. Shorter batches, longer batches and the reduction over 19,968
channels keep their earlier paths. Attention uses a separate softmax
update when all 16 queries can see all 32 keys. Boundary tiles retain the
causal and sliding masks.

The comparison starts at 2a9d64a. Each of the 26 recorded prompt batches
ran on all four paths in rotating order. The test compared all hidden
rows on 14 intermediate chunks and the final vocabulary scores on the
other 12. All 193,265,408 BF16 values matched.

| Change | Sum of prefill GPU times (s) | Median saving per batch | Faster batches out of 26 |
| --- | ---: | ---: | ---: |
| Reference | 62.579 | — | — |
| Attention only | 61.681 | 0.87% | 19 |
| Direct projections only | 61.419 | 1.61% | 20 |
| Both | 60.943 | 2.20% | 19 |

Among the 19 batches large enough to use the direct projections, the
combined change saved a median 2.50%. The assistant shares both kernels.
A second diagnostic checked all 1,528,089,024 BF16 assistant scores across
1,895 batches. All matched. Assistant GPU time went from 12.161 to 12.134 s.

The following fresh processes ran between the extra reference launches
in the [short-batch test](#distributing-short-verification-batches).
“Layout only” is 2a9d64a. The second group ran in reverse order.

| Build | Sum to first ID (s) | Decode (s) | Decode IDs/s | First answer (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layout only | 64.19 | 107.52 | 47.22 | 154.20 | 171.76 |
| Direct projections | 63.16 | 107.81 | 47.09 | 153.25 | 171.01 |
| Both | 62.62 | 108.11 | 46.96 | 152.83 | 170.77 |
| Both | 59.49 | 103.72 | 48.95 | 145.94 | 163.26 |
| Direct projections | 62.64 | 107.77 | 47.11 | 152.93 | 170.46 |
| Layout only | 64.28 | 107.95 | 47.03 | 154.76 | 172.27 |

Time to first ID summed across the conversation fell in both orders.
The 163.26 s run also had faster decode. The paired prefill timings
above give a better estimate of the saving from the kernels alone.
All six processes matched the 5,089 target draws, reuse lengths and
3,177 accepted proposals out of 4,597. Peak reported process footprint
was 3.34 GiB. The runs reached fair thermal state and had normal pressure
and no swapouts. Observed Metal allocation and wired bytes were unavailable.

The separate GPU check compared 25 prefix extensions at each of 256-
and 2,048-row chunk sizes. Every next ID and all 202,048 logits for each
extension matched. A mask test filled unused key and value slots with
NaNs. All 19 shapes matched the reference byte for byte, including
wrapping and partially filled rings.

## Last layer during prefill

Each intermediate chunk needs the last layer's keys and values for the
next chunk. Once the engine has written them it can skip the queries,
gate, attention and MLP for that layer. The final chunk also needs the
last token's logits. For 1,024 through 2,048 rows, move the last 64 to
127 rows to the front of the scratch buffers before the last attention.
Dropping a multiple of 64 keeps the same tile boundaries. Attention uses
the original positions. The assistant always receives every input row.
Layer inspection keeps the full graph.

A private probe started at 393efac and ran each of the 26 prompt chunks
four times in rotating order, toggling each change independently. The
two runs with each setting give two observations per chunk. For each
layer the probe compared every new BF16 key and value, including wrapped
writes in the target and assistant. It also compared the full final
logits. All 1,475,989,248 values per path matched.

| Work changed | Input IDs | Mean GPU time before | Mean GPU time after | Chunks faster |
| --- | ---: | ---: | ---: | ---: |
| Intermediate chunks | 28,672 | 38.844 s | 37.922 s | 12 of 14 |
| Large final chunks | 7,470 | 12.211 s | 11.899 s | 4 of 5 |

The other seven final chunks were too small for compaction. The two
changes together saved about 1.23 s of GPU work on the affected chunks.
On this path they leave the decode graph unchanged.

Six fresh processes replayed the conversation in the order below.
Each matched all 5,089 target draws, all reuse lengths and 3,177 of
4,597 proposals accepted. Peak process footprint reached 3.34 GiB.
Thermal state reached fair, memory pressure stayed normal and there
were no new swapouts.

| Build | Sum to first ID (s) | Decode (s) | Decode IDs/s | First answer (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 53.51 | 96.53 | 52.59 | 133.35 | 150.09 |
| Intermediate only | 60.99 | 107.47 | 47.24 | 150.88 | 168.51 |
| Both | 61.38 | 108.33 | 46.87 | 152.09 | 169.75 |
| Both | 58.20 | 103.84 | 48.89 | 144.71 | 162.07 |
| Intermediate only | 62.00 | 109.46 | 46.38 | 153.72 | 171.51 |
| Reference | 63.37 | 108.73 | 46.69 | 154.49 | 172.14 |

The first process in each order finished fastest. The reference alone
varied by 22.05 s overall. These totals cannot resolve the smaller gain
visible in the paired GPU measurements.

The separate extension test matched all 202,048 BF16 logits and the
next ID on 27 turns each at chunk sizes 256 and 2,048. The short GPU
test matched all 316 transitions at every verification cap from two
through eight. The xhigh HTTP test matched the plain decoder's stream,
tool round trip and usage.

## Restoring a cold prompt after a restart

Replay the first two OpenCode turns after the initial prompt reduction.
The prompts contain 15,278 and 19,968 IDs. The recorded outputs are 375
and 210 IDs. Each of five new processes starts with an empty live cache
on the same Mac, with xhigh, DFlash-2 capped at five rows, BF16 KV,
131,072 capacity, 2,048-ID chunks, early marks, eight host slots and
a 2 GiB host limit. Only the middle three processes share a private
1 GiB disk cache. The first of those starts with an empty directory.

Times below are seconds. The first ID includes lookup, restore or writes
and the remaining prefill. It excludes engine open, tokenization, tool
execution and the rest of generation. Parking time is included in the
first ID time.

| First prompt | Engine open | Reused | Parking | First ID | Next prompt first ID |
| --- | ---: | ---: | ---: | ---: | ---: |
| Disk off | 0.441 | 0 | 0.057 | 17.371 | 5.318 |
| First write | 0.441 | 0 | 0.303 | 17.943 | 5.708 |
| Restore | 0.419 | 12,288 | 0.228 | 3.782 | 5.895 |
| Restore | 0.427 | 12,288 | 0.215 | 3.803 | 5.875 |
| Disk off | 0.419 | 0 | 0.069 | 19.315 | 5.842 |

The stored boundaries were 2,048 and 12,288. Together the two records
used 562,418,864 bytes. Each restore skipped the first 12,288 positions
and retained the verified prefix in a spare host slot. A retry in the
first restore process reused all 15,278 positions. Every continuation
reused the same 15,652 positions from the live cache. All five runs matched
all 585 sampled target decisions before feedback, all recorded output IDs
and all 202,048 final BF16 scores on each turn. The retry matched as well.
The highest process peak reported by the replay was 3,573,647,712 bytes.
Thermal state ranged from nominal to fair, pressure stayed normal and
swapouts did not increase.

The cache is [opt-in](muse-glimmer.md#restart-checkpoints). It helps when
a matching prompt comes back after the engine has closed. On a first
visit it adds a write. With the checkpoint files removed there is no
speedup. An independent HTTP test on a 5,552-ID input matched streamed
output and completion counts across four fresh processes. It reported
4,096 cached IDs on the restore and zero on the first write and both
disabled controls.

The Mac uses CommonCrypto for SHA-256 of payloads that fit the one-shot
length argument. The portable implementation handles larger inputs.
On synthetic 411,309,056-byte payloads on the same volume, two reads
including verification took 1.046 and 1.044 s with the portable digest,
0.176 and 0.165 s with CommonCrypto. Both paths checked every byte.
This is the cost of reading a checkpoint, separate from processing
the remaining prompt. The temporary benchmark store was removed.

## Verification cost by row count

Retest [the earlier width estimate](muse-glimmer.md#sizing-the-dflash-2-target-batch)
on the target graph, Metal kernels and sampler from 2a9d64a. A private
probe proposes up to seven tokens at each output position. It times
one target step at a time, rotating through widths 1, 6, 3, 8, 5, 2, 7
and 4, clipped at turn and attention boundaries. It takes only the
first row and feeds the recorded ID back. Each trajectory starts in a
fresh process. This exercises even the uncertain positions that a
wider batch could have skipped.

Times are median milliseconds from just before building the target
step to its completion, including submission and the features for the
assistant. This excludes the preceding draft, selector, target sampling
and logging.

| Target rows | Original question | Fresh question | Coding A | Coding B |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 33.22 | 33.56 | 31.35 | 31.28 |
| 2 | 37.97 | 38.70 | 34.67 | 34.64 |
| 3 | 42.86 | 43.92 | 38.04 | 37.87 |
| 4 | 52.23 | 53.56 | 45.76 | 45.70 |
| 5 | 64.47 | 66.28 | 56.46 | 56.48 |
| 6 | 77.35 | 79.51 | 67.70 | 67.79 |
| 7 | 91.58 | 94.14 | 80.77 | 80.72 |
| 8 | 108.73 | 111.53 | 95.97 | 95.79 |

On the original question, moving from two to three rows added 4.89 ms.
Moving from seven to eight added 17.15 ms. A five-row block verified
in 64.47 ms. The earlier width sweep included the draft, so subtracting
the two tables would overstate the gain. The current probe also spent
about 9 ms before the target when proposing all seven IDs, including
the cost of recording diagnostics.

The four traces contributed 5,077, 4,118, 2,210 and 1,740 timed steps
respectively. The question paths are the 12-turn recording before the
repeat index and a separate nine-turn run of the same question. Each
of the two coding paths has six turns. All 13,178 target draws including
the first ID of each turn matched their reference before feedback.
Pressure was normal, thermal state reached fair and swapouts were unchanged.

## Sixteen-row verification

A later [copy verification trial](performance-trials.md#reusing-prompt-and-draft-work)
found equal joined IDs but a different reuse length in the continuous
control. It is excluded from these performance results.

December 22, 2026, M5 Max. The vector kernels compute each verified row
separately, so eight rows cost almost three times as much as two. From six
rows, target projections now use the matrix units. One SIMD group computes
16 rows by 32 outputs from the packed weights, expanded to half precision.
The row limit went from 8 to 16. Attention keeps the single-row kernels.

Median milliseconds per target step, new kernels from six rows up:

| Rows | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000–6,000 positions | 34.3 | 37.4 | 45.6 | 55.1 | 56.0 | 57.4 | 59.2 | 61.1 | 63.4 |
| 39,764 positions | 36.8 | 41.2 | 47.2 | 58.2 | 64.7 | 70.5 | 75.3 | 83.6 | 93.9 |

**Accuracy.** Blocks of up to five rows still match plain decoding bit for
bit. Wider blocks round differently. Over 640 recorded positions, always
verified 16 rows at a time, the mean KL divergence from plain decoding was
0.00032 and the largest 0.0114. The top token matched at all 640, and the
mean negative log likelihood was 0.3424 against 0.3415. Near-ties can still
change a sampled ID: 40 of 3,600 seeded draws differed over the four
recordings below, 31 of them in the essay. The draft test later found
[positions that differ far more](experiments.md#december-22-2026-wide-draft-blocks-for-glimmers-int4-file).

**Choosing the width.** The assistant is overconfident except near certainty.
In 781 recorded blocks, proposals with a confidence near 0.75 were accepted
45% of the time and those near 0.86 47%. The scheduler now uses
`0.65 p + 0.34 p^48` as the chance of acceptance, with the step costs above.
Fitting the curve on three recordings and scoring the fourth gave the same
shape each time. It also asks for 4 proposals instead of 15 while the running
mean of accepted proposals is below one a block. Without that, the essay ran
3.5% slower than before.

**Speed.** Decode IDs/s, two passes each in alternating order, following the
same recorded output. "Before" is `6861da3` at its five-row setting.

| Recording | Before | After |
| --- | ---: | ---: |
| Find bugs in a C file | 79.7, 59.4 | 109.8, 99.5 |
| Rewrite a file with comments | 80.0, 60.0 | 97.6, 88.2 |
| Write a file with a tool | 82.7, 62.1 | 141.3, 126.7 |
| Essay, after a minute idle | 43.2, 43.2 | 44.4, 44.5 |
| 20 OpenCode steps, 5,768 IDs, up to 60,504 prompt IDs | 34.1, 33.2 | 34.1, 33.9 |

Thermal state reached fair, and each build was faster in its first pass of the
three coding recordings. The OpenCode steps were rebuilt from the text,
reasoning and tool arguments of two local sessions, so their token boundaries
can differ from the original output. They gained about 1%. Most of their
output is reasoning, where the target accepts about one proposal a block, so
wide blocks are rarely chosen. The gain is large only when the reply writes
out code or repeats its input.

## Assistant cost before the first token

Use the 43,205-ID final prompt by itself on 2a9d64a, with 22 prefill
chunks, prefix reuse and parking disabled. Time through the first
target ID, excluding model load. With a one-token limit the engine
still projects the assistant features during prefill. It makes no
draft proposal.

| Fresh process | First ID (s) | Model load (s) |
| --- | ---: | ---: |
| Plain | 62.270 | 0.309 |
| Assistant | 63.600 | 0.396 |
| Assistant | 65.621 | 0.393 |
| Plain | 65.853 | 0.316 |

All four processes produced the same first token and all 202,048
BF16 logits matched. Thermal state was fair, pressure normal and
swapouts unchanged. The means were 64.062 and 64.610 s. The 0.549 s
gap is smaller than the variation between repetitions of either
configuration. The [earlier assisted runs](muse-glimmer.md#checking-the-assisted-path-on-opencode)
do not establish a several-second penalty for computing these
features. A change that skips rows would have to preserve the
assistant's visible keys and values on a partial request, a retry
and a restore as well as during uninterrupted generation.

## Draft vocabulary and verification width

On the 12-turn question, the assistant spent 1.69 ms of a 7.60 ms
four-mask proposal on the vocabulary product in a diagnostic build.
The target still has to evaluate the entire vocabulary. The assistant
can save work if a smaller projection includes most likely choices.

### Isolating projection time

On synthetic inputs with 6,656 channels and 202,048 INT4 weight rows,
compare the full projection to a sorted, noncontiguous selection of
71,548–71,628 rows. The selection includes a dense beginning and end
and sampled four-row groups in the middle. All 1,933,156 selected BF16
scores matched the same rows in the full result, with no writes beyond
the compact output. Each cell reports the median GPU milliseconds
per dispatch over eight submissions of twelve calls each.

| Mask rows | Full | Selected |
| ---: | ---: | ---: |
| 2 | 1.186 | 0.426 |
| 3 | 1.193 | 0.428 |
| 4 | 1.218 | 0.436 |
| 5 | 2.088 | 0.753 |
| 6 | 3.312 | 1.174 |
| 7 | 3.654 | 1.287 |

### Repeating each recorded turn

Compare four variants in the same diagnostic process, after the last
layer change on ebfd1dd. Each turn runs four times with the same
xhigh sampling and seed. The first request processes the new input.
The other three retry it using the saved prompt scores. Times are
decode seconds only, excluding each first ID. Rotate the order over
successive turns and run a second fresh process in the reverse order.
Each cell is the mean of those two processes.

The schedule estimates the cost of 2–8 rows relative to two rows
as 1, 1.10, 1.30, 1.60, 1.91, 2.22 and 2.53, following the shape
of the [width measurements](#verification-cost-by-row-count).
It weights the first proposed token by `p²` and each subsequent one
by `p(1+p)/2`, where `p` is the selector confidence. It chooses the
width with the most expected progress per unit of cost. These are
heuristics for the assistant. The full target distribution and the
sequence of random draws are unchanged.

| Recording | IDs | Original | Schedule | Shortlist | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original question | 5,089 | 112.118 | 111.807 | 109.566 | 109.087 |
| Fresh question | 4,127 | 92.803 | 92.246 | 91.235 | 90.899 |
| Coding A | 2,216 | 35.942 | 35.888 | 35.553 | 35.177 |
| Coding B | 1,746 | 26.690 | 26.570 | 26.338 | 26.089 |
| All 33 turns | 13,178 | 267.553 | 266.510 | 262.692 | 261.252 |

The shortlist reduced the projected vocabulary to 69,829–71,318 rows
on average per recording. Together the changes saved 2.36% in decode
time and improved 25 of 33 turn means. Throughput across the four
recordings rose from 49.13 to 50.32 IDs/s. On the original question
alone it went from 45.28 to 46.54 IDs/s. The first pass of Coding A
took 36.06 s originally and 36.46 s with both changes, so a single
run would have suggested the opposite. Across all eight passes of
each trajectory the 105,424 sampled target decisions matched their
references before feedback. Thermal state reached fair, pressure
was normal and swapouts did not increase.

### When to use the full head

An unrestricted shortlist saved little on twelve short xhigh prompts
in eleven languages. At 192 IDs each, aggregate decode time rose from
39.32 to 39.63 s. Repeating with the recorded OpenCode instructions
and up to 512 IDs gave 138.21 versus 139.56 s for 6,074 generated IDs.
The full head and both 65,536- and 98,304-ID starting ranges matched
the target outputs and full final BF16 scores. A smaller projection
can lose enough correct proposals to outweigh its lower cost.

On the four recorded paths, no 64 consecutive output tokens contained
more than six IDs outside the prompt-based shortlist. Some multilingual
answers reached 18. Keep the full head below 4,096 prompt IDs and fall
back for the rest of a longer turn after eight misses in a 64-token
window. Both thresholds are conservative heuristics. A new request
starts over with its own prompt.

### Checking the policy on current OpenCode prompts

Run the same rotating comparison on the 12-turn question with the
[repeat index](muse-glimmer.md#optional-opencode-context-hook) enabled.
That changes the last prompt from 43,205 to 38,320 positions. The
reference uses 2f0c76e. This time both the context length rule and
the fallback are enabled. The largest number of misses in any span of 64 tokens was four.

| Decode seconds | Reference | Schedule | Shortlist | Both |
| --- | ---: | ---: | ---: | ---: |
| Forward rotation | 102.889 | 104.896 | 102.111 | 100.030 |
| Reverse rotation | 112.693 | 112.896 | 111.183 | 110.341 |
| Mean | 107.791 | 108.896 | 106.647 | 105.185 |

The combined policy reduced decode time by 2.42% and improved nine
of twelve turn means. Throughput rose from 47.10 to 48.27 IDs/s.
Accepted proposals fell from 3,166 to 3,121. Faster individual
steps outweighed the extra verification work. The schedule by itself
was slower on this trace. All 40,712 target draws matched before
feedback.

On the multilingual test with the OpenCode wrapper, a single pair of
separate processes took 132.98 s for the reference and 142.31 s for
the combined policy. To check order effects, rotate six variants
through the twelve prompts in a single process. The reference took
140.92 s, the schedule 141.23 s, the shortlist 141.10 s and both
141.35 s. Two variants that grew the map during generation took
141.39 and 141.41 s. All 6,074 IDs and the final 202,048 BF16 scores
per prompt matched in every run. There was no speedup on these prompts.
Keep the map fixed for each request.

### Fresh processes with the complete selector

Repeat the twelve current requests with no diagnostic switch in the
inference path. Reference and candidate both use DFlash-2 at the
five-row cap. The reference in the first set is 2f0c76e. The second
set starts from a026eb3 and reverses the order. The intervening HTTP
disconnect change has no client callback in these CLI runs.

| Build | Sum to first ID (s) | Decode (s) | Decode IDs/s | First answer (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 50.76 | 102.78 | 49.40 | 136.41 | 153.58 |
| Candidate | 53.26 | 105.90 | 47.94 | 141.88 | 159.20 |
| Candidate | 53.82 | 105.92 | 47.93 | 142.41 | 159.77 |
| Reference | 54.09 | 108.63 | 46.74 | 145.22 | 162.76 |
| Candidate | 49.45 | 101.45 | 50.05 | 133.67 | 150.93 |
| Reference | 54.52 | 109.74 | 46.26 | 146.49 | 164.29 |
| Reference | 55.73 | 111.75 | 45.43 | 149.33 | 167.52 |
| Candidate | 55.46 | 108.73 | 46.69 | 146.48 | 164.23 |

The mean total went from 162.04 to 158.53 s. The first process in each
set was fastest. The first set alone showed a 1.32 s regression and
the second an 8.32 s saving. Across both sets, mean decode fell
2.52%, from 108.23 to 105.50 s. All twelve turn averages improved
in decode. Throughput rose from 46.91 to 48.12 IDs/s. The mean
0.78 s difference in summed time to first ID is small compared with
the variation in prefill.

All eight processes matched the same prompt hashes, reuse, recorded
responses and 5,089 pre-feedback target draws. The largest reported
process footprint was 3.34 GiB excluding separately mapped weights.
The two rotating tests and fresh runs had normal pressure, at most
fair thermal state and no new swapouts. In the separate GPU regression
suite each cap from two to eight rows matched 340 decisions and final
BF16 scores against plain decoding, including a forced run of IDs
outside the shortlist followed by an exact retry.
