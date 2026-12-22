# Qwen4 sparse attention and prefix reuse trials

December 13, 2026 on a 48 GiB M5 Max, starting at `558beaf`. These are local
adaptations of ideas in [mlx-serve #1692](https://github.com/ddalcu/mlx-serve/pull/1692),
[#1688](https://github.com/ddalcu/mlx-serve/pull/1688) and
[#1687](https://github.com/ddalcu/mlx-serve/pull/1687). The tests use Quench's
single active sequence. Only the shared parking work advanced to production.
The fixed-prefix prototype and production implementation are measured separately.

## Production Qwen4 parking

With parking enabled, [the engine](../native-engine.md#parked-qwen4-pages)
automatically shares whole 2,048-position pages after checking both the
token history and the bytes in every cache part. It can retain multiple
unrelated histories, release the first page owner, and restore a full history
or a save point. Rolling state and incomplete pages remain independent.
One device sequence is active at a time. Continuous batching remains future
work. The MTP scratch change was not tested on the DFlash2 service.

The following fresh-process runs compare unmodified `558beaf` with the
production code using the same Metal library, model and 16,384-ID prefix as
the [prototype](#shared-storage-for-parked-conversations). Each row used
stock, candidate, candidate, stock. Timings sum ten requests per process.
Footprint is the highest process peak in each pair from macOS `time -l`.

| Workload | Peak parked MiB, stock → shared | Saved | Peak process MiB, stock → shared | Parking and restore ms, stock → shared |
| --- | ---: | ---: | ---: | ---: |
| Four parked, one active, continuations | 1,308.1 → 978.1 | 330 MiB (25.2%) | 4,418.3 → 3,541.6 | 309, 231 → 173, 165 |
| Eight parked, forks | 2,614.8 → 1,844.8 | 770 MiB (29.4%) | 4,845.6 → 3,966.2 | 193, 210 → 172, 156 |

Each replay matched its saved reference for all 160 generated IDs, proposed
and accepted counts, reuse sources and restored lengths. All five returning
continuations restored 16,696 positions. There were no swapouts during these
processes. `pmset -g therm` reported no thermal warnings at either boundary.
Two pairs establish the storage difference for these inputs. They give limited
timing evidence. The new implementation also releases the old spare allocation,
so the process peak reduction includes more than the shared pages.

For a repeatable correctness check, run `make parking-pages-test` and the
[GPU comparisons](../benchmarks.md#qwen4-parking-comparisons). The host test
covers mismatched bytes with equal IDs, partial-page reads, eviction and an
exchange at the 16-slot cap. The GPU branch test passed with both NVFP4 MTP
and NVFP4 DFlash2. It checks a tight budget against a wider one, including
a switch to an unrelated prompt. The BF16 MTP parking tests also passed at
256 and 2,048 rows, including a larger 2,048-row case. The four-conversation
replay completed 100 turns, with the main sequence reaching 40,051 IDs and a
rewritten history resuming at 16,384. The production build passed the portable
suite, 1,152,344 tokenizer cases, 32 chat renders and six parses. The later
tokenization section reports separate counts from the experimental build.

## Local service verification

This is the pre-merge check of #135. Shared parking subsequently merged. The [December 14 service audit](engine-audit.md#local-service) switched the primary to BF16 KV. [Later replay trials](engine-audit.md#returning-to-a-long-prompt) separately tested prompt scores, moving save points and keeping untouched pages in place.

On December 13 the Mac service restarted with the server built from
`5a5ef61` on the shared-parking branch. The installed binary matched the
worktree build and both checkouts had the same Metal library. At verification
time [PR #135](https://github.com/DeeStiz/quench/commit/5eee8e78d0a68c1e07a4c825940954d5b1f0f537) was open and
`main` remained at `558beaf`. The service reported healthy, with NVFP4,
DFlash2, prefix reuse and a 131,072-position primary model.

Three 14,348-token prompts with a common system message returned the requested
digits 7, 8 and 9. A 14,369-token follow-up returned 7 and logged 14,349
positions restored from parking, with 0.05 s to the first token. This single
greedy request used a 32-token cap and zero presence penalty. A separate
12-token label probe restored 14,341 positions and returned ALPHA on the
continuation, but two intermediate answers included prose and hit the cap.
These probes check live service behavior. The fixed-ID comparisons above
establish parity for the measured workloads.

## Four KV address ranges

Keep the NVFP4 sparse prefill kernel's single query per threadgroup. At 32,768
keys and above, flatten the grid by KV head, address range, then query. Binary
search the sorted block picks for each of four equal address ranges, include
the trailing incomplete block once, and combine FP32 partial numerators,
denominators and maxima before gating. This changes floating-point reduction
order. The upstream implementation uses paired queries.

| Fresh process | CLI first ID (s) | Sum of chunks 16–32 (s) | Peak process footprint (GiB) | 96 generated IDs |
| --- | ---: | ---: | ---: | --- |
| Stock | 12.851 | 6.947 | 2.20 | reference |
| Four ranges | 13.303 | 7.431 | 2.45 | first difference at ID 4 |
| Four ranges | 13.188 | 7.434 | 2.45 | first difference at ID 4 |
| Stock | 13.010 | 7.362 | 2.20 | exact |

Reject this version. Median first ID rose from 12.930 to 13.245 seconds and
scratch rose by 256 MiB. Both range runs generated the same alternate sequence.
The cause of the divergence was not isolated. The higher decode rate on that
sequence cannot establish a speedup. All four runs started and ended at thermal
state 0. The CLI clock excludes loading and differs from HTTP tool latency.
Process footprint excludes some mapped memory and does not measure total GPU use.

## Cooperative NVFP4 decode

Four SIMD groups each stage two of eight packed K/V rows in threadgroup memory
and share them across the eight query heads. Preserve the order within each
attention partition. This tests cooperative loading on a single Quench sequence.
The upstream BF16 kernel also packs multiple sequences into a dispatch.

At 65,536 input IDs both trials matched the 96-ID reference at 174.5 and 180.0
IDs/s. Adjacent controls reached 177.1 and 184.7 IDs/s. Thermal state rose from
0 to 1 during the first candidate and stayed at 1 for the second and final
control. Use the shorter prefill trial below to assess decode separately.

At 8,192 input IDs and 512 generated IDs, the first four processes ran stock,
cooperative, cooperative, stock. The next four reversed that order. All eight
outputs matched and thermal readings stayed at 0. Median decode speed was
244.7 IDs/s stock and 243.9 cooperative. Peak footprint reached 1,472 and
1,476 MiB respectively. Keep the existing packed loads.

## Tokenization

Cache exact rendered Qwen4 segments with matching special-token policy, from
256 through 262,144 bytes and at most 65,536 IDs per entry. Keep eight entries
in FIFO order, scoped to the tokenizer. Measure effort resolution and rendering
in the C chat driver, excluding JSON I/O and generation. Each series alternated
cached and uncached order across 16 pairs, omitting the first pair for timing.
The system message contained source text and the user question changed each
time. Misses also changed the system message.

| System bytes | Case | Stock median (ms) | Cache median (ms) |
| ---: | --- | ---: | ---: |
| 24,000 | repeated | 0.188 | 0.035 |
| 24,000 | changed | 0.179 | 0.190 |
| 180,000 | repeated | 1.690 | 0.224 |
| 180,000 | changed | 1.433 | 1.469 |

All 64 pairs matched in text and IDs. Portable checks passed, including 48
reference renders, six parses and 1,152,343 tokenizer cases. Saving at most
1.47 ms in these medians gives little reason to retain another copy of prompt
text and IDs by default.

## Shared storage for parked conversations

**Initial fixed-prefix prototype.** See [production results](#production-qwen4-parking) above for the dynamic implementation.

This measures one immutable copy of the first 16,384 positions in host memory.
Each subsequent save compares the actual K, V and pooled index bytes before
storing only the suffix. Restores copy both pieces into the contiguous device
cache. Recurrent state, PLE history, DFlash2 ring, tails and checkpoints stay
private. The prototype requires the fixed shared prefix and stops on a mismatch.
A production implementation needs a fallback for unrelated prompts, ownership
and eviction rules, and tests across mixed histories. No concurrent GPU decoding
or direct GPU reads from a shared prefix were tested.

Each process used the stream driver at 32,768 capacity with eight parking
slots and a 4 GiB budget. Five prompts shared 16,384 IDs, then each added
one unique ID, 256 source IDs and the final 40 fixture IDs. Each request
generated 16 IDs. Compare stock, shared, shared, stock in fresh processes.

* **Forks.** Change the end of each prompt by appending 24 IDs without the
  previous answer. This reuses the common checkpoint, keeping up to eight
  states parked. Peak accounted storage fell from 2,614.8 to 1,844.8 MiB.
  The seven avoided copies cost 110 MiB each. Peak process footprint fell
  from 4,846 to 3,965 MiB. Total parking time across ten requests went from
  218 and 188 ms to 158 and 157 ms. All generated IDs matched.
* **Continuations.** Include the previous 16 output IDs before appending the
  24 IDs. Each return restored 16,696 positions, including 15 generated
  positions. The final generated ID had yet to enter the cache. All 160
  generated IDs per run matched. With four conversations parked and one
  active, peak accounted storage fell from 1,308.1 to 978.1 MiB. Peak process
  footprint fell from 4,422 to 3,541 MiB. Total parking and restore time over
  ten requests went from 194 and 232 ms to 167 and 169 ms.

The strongest result is the storage saving. Process peaks include temporary
copies and spare buffers. The two timing pairs per workload do not establish
a general latency improvement. All stream samples reported thermal state 0.
There were no host swapouts within any measured process in these trials.

## Measurement details

The settings below describe the initial experiments. Production replays used the same stream configuration and five-second intervals.

* Qwen4-35B-A3B-abliterated-oQ4-mtp with Qwen4-35B-A3B-Dflash2, NVFP4 KV,
  2,048-row chunks, greedy decoding and eight-token copy lookup. The generator
  used four maximum DFlash2 rows and disabled autotuning. The stream driver used
  its default DFlash2 width. The same binary selected stock or trial kernels
  within each comparison. The generator waited 12 seconds between fresh
  processes and the stream runs waited five seconds.
* The fixed coding fixture was rendered with thinking off from the trial
  source files (engine, decode builder, chat and tokenizer) and a request for
  C merge sort with tests. Keep the first 65,336 and last 200 IDs. The 8K case
  retains the first 7,992 and last 200 from that fixture. These synthetic
  inputs test token parity and speed, not the quality of the answer.
* SHA-256 of the 65,536-ID JSON array with default Python separators was
  `c1a69cadb0e787d0a2c39107a6041deff8a76b74ccbfed6c76455eb1b315ce93`.
  For each model, hash the sorted JSON object of filename to SHA-256 hex
  for config.json, model.safetensors.index.json if present, and all safetensors
  files, using the same separators. Target digest
  `1f0464bee6f9170c74f90ad640421fb80f9f33201576ded49e832d9a1a9227ea`,
  draft digest
  `a7b0df5f2de7bfa80da81cbc1508469845190b821ffab3e8110cc40165f9cd9b`.
