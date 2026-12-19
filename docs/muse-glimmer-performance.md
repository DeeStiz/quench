# Glimmer 1.5 on an OpenCode conversation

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
| 2b021c6 | 69.67 | 137.76 | 36.86 | 185.29 | 207.46 |
| Key tiles | 69.22 | 134.33 | 37.79 | 182.03 | 203.59 |

Both runs matched every target draw and reused length. Both accepted 3,179
of 4,594 proposals. Peak process footprint was 3,428,108,592 bytes across
the two runs. Pressure was normal, thermal state at most fair and there
were no swapouts. Separate comparisons covered single-key tails, ring
wrap and contexts through 131,072. The previous plain decoder, new plain
decoder and all assisted caps from two to eight matched on 316 transitions
each and every final BF16 logit row, including retries and interruptions.
