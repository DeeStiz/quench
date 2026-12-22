# Qwen4 verification on the M5 Max

December 13, 2026 · 48 GiB · macOS 27.2.1 · Xcode 27.2. The [earlier
Swift comparison](../swift-qwen4.md#greedy-verification) found that changing
the number of DFlash2 proposals could change greedy output. Four rows
avoided some differences on 128-ID answers. It still diverged on Swift
code at output index 158 when asked for 256 IDs.

The [later BF16 trials](engine-audit.md#draft-methods) used a six-row ceiling and matched all 256 plain IDs per fixture. [Sampled retries](engine-audit.md#qwen4-sampled-retries) and [KV accuracy against oMLX](engine-audit.md#precision-choice) have separate checks.

## What changed

* On the original oQ4 checkpoint, the old eight-row path diverged from
  plain decoding at zero-based output index 71 on code and 74 on reasoning.
  On Swift those indices were 50 and 49. In addition to the wide Q8
  reduction, a captured block had the same router input and different
  expert weights. Verification now uses single-token softmax order in
  each row. Grouped prefill keeps its multi-row order.
* The Q4 and Q8 verification projections use the single-token dot-product
  order. The Q6 target head sums each activation group once per row and
  shares it across the vocabulary. A synthetic eight-row, 248,320-column
  test took 1.013 ms instead of 1.347 ms for repeated sums. The prior
  matrix-unit path took 0.816 ms but differed on 122 rounded scores.
  DFlash2 can still use that path to *propose* IDs.
* Rebuild the binaries **and** `build/stages.metallib` together. The Q6
  fast kernels take an additional input. That verification change alone left the live configuration and profiles unchanged.

## Checks

Use the [exclusive window](../../AGENTS.md). Run `make forward-test` for
the synthetic Q4, Q8 and Q6 comparisons and graph checks. For a real
checkpoint, build `make all build/chat_cli build/stages.metallib`, then
run this with each target and with the same prompt IDs. Replace the output
path on each run.

```sh
quench-build benchmark --consumers-paused -- python3.15 tools/adapter_bench.py \
  "$MODEL" build/verify-eight.jsonl --compare qwen4 --dflash "$DF" \
  --dflash-max-rows 8 --kv-cache nvfp4 --chunk 2048 --tokens 256 --rounds 1
```

The frozen code, reason and copy inputs had 38, 42 and 3,620 IDs. With
autotuning disabled, both the original and Swift matched their own
pre-change plain output over 256 generated IDs for plain, batched MTP
depths one and two, and DFlash2 ceilings of four, six and eight. Eight more
original-checkpoint prompts of 50–10,529 IDs matched for 192 outputs at
four and eight. The older eight-row path differed on five of them. BF16 KV
matched on the three original tasks for 256 IDs at four and eight. An
additional original checkpoint run with tuning enabled matched for plain,
MTP and eight-row DFlash2. These are greedy comparisons at fixed chunk
boundaries. A different prefill schedule can change near-ties.

`tests/native_entry_test.py` checks IDs **and** MTP statistics for both
the masked and fast plans. On the code prompt with eight-row chunks
and the last token reserved, both the old and new fast generators picked
24904 at index 25. The masked generator and the default Python-driven
runner picked 307. Use the runner's `--fast-decode` for the fast plan.
The reference has its own state buffers. Its verification test matched
70 accepted-prefix cases including both recurrent banks.

## When a block crosses an attention boundary

The attention graph uses the last key count in a verification block.
A block crossing 1,024 keys can change the reduction for earlier tokens.
At 2,052 keys the graph switches from dense to sparse attention. End
the block before each change, counting the pending token as one row.
Use the same proposal schedule on both plans, including the partition
changes in masked attention after 8,192, 32,768 and 65,536 keys.

We took prefixes of the frozen 65,536-ID request at positions 994,
1,020–1,024 and 2,047–2,051. With 2,048-row chunks and BF16 KV, the
previous six-row DFlash2 verifier disagreed with plain decoding on 9 of
the 11 prompts within 112 generated IDs. The new DFlash2 and batched
MTP runs matched all 11. At 1,020 and 2,048, the C and Python-driven
MTP loops agreed on drafts, IDs, counters and 262 state buffers for
depths two and three. The comparison uses the same prompt chunks and
the same cache format for each pair.

A small reproduction needs no saved prompts. On the original checkpoint
the old six-row path changed the fifth output for both 1,020 and 1,022
ascending IDs. Run `make verify-width-test` for the host checks. For the
GPU comparison, use a fresh output path and the exclusive window above.

```sh
python3.15 -c 'import json; print(json.dumps({str(n): list(range(n)) for n in (1020, 1022, 2048, 2049)}))' > build/edges.json
quench-build benchmark --consumers-paused -- python3.15 tools/adapter_bench.py \
  "$MODEL" build/edges.jsonl --compare qwen4 --dflash "$DF" \
  --dflash-max-rows 6 --kv-cache bf16 --chunk 2048 --tokens 48 --rounds 1 \
  --ids build/edges.json
```

## Throughput

Median decoded IDs/s after the first ID. Three fresh processes per cell,
reversed order on the middle round, 128 output IDs, base `c56af42`,
original oQ4, DFlash2, copy gram 8, NVFP4 KV, 2,048-ID chunks and
`--no-autotune`. A DFlash2 cap of four still allows wider copies.

| Prompt | Previous plain | Previous four | Corrected four | Corrected eight |
| --- | ---: | ---: | ---: | ---: |
| Code | 129.52 | 250.25 | 249.64 | 255.88 |
| Reasoning | 129.99 | 243.83 | 249.04 | 303.27 |
| Copy | 120.81 | 454.85 | 427.18 | 439.82 |

All 36 outputs matched. Process start through exit at the previous four
and corrected eight took 1.205/1.178 s for code, 1.187/1.077 s for
reasoning and 1.649/1.671 s for copy. Thermal state 1 throughout, no
additional host swapouts. Maximum reported process footprint was 1.391 GiB,
excluding most file-backed weights. Wider verification helped reasoning
more than code. Exact copy verification cost throughput. Keep local tuning
and explicit width settings separate from the binary defaults.

The model identifiers below are SHA-256 over the compact JSON from
`tools/adapter_bench.py`'s `identity`, with keys sorted and separators
`(",", ":")`.

| Checkpoint | Digest |
| --- | --- |
| Qwen4-35B-A3B-abliterated-oQ4-mtp | `fecd98bbdfd87606726de56c0542da7dfb7c683d2a814fc720afd73967ade4df` |
| Swift-Qwen4-35B-A3B-oQ4e-mtp | `6f804ccac4667f2c50e9426afdb89adadec81b0652a4aee768e525f68cfd694d` |
| Qwen4-35B-A3B-Dflash2 | `6ccfe24178124fc653555f405b007ed924566205c7d52b79cef3219bb52a18dc` |

## Two-row vocabulary projection

The fast two-row plan now reads each set of Q6 weights once and projects
both rows in the single-row arithmetic order. It uses the existing
three-row logits buffer and the batched argmax. Masked verification keeps
two single-row projections. Sampling still skips a lone proposal so that
the seed and number of draws are independent of that difference.

We compared against `e825a7a` with the original oQ4 model and the three
frozen prompts above. Follow the [two-row procedure](m5-small-rows.md#two-row-verification)
with `--no-autotune`, NVFP4 KV, a 2,048-row chunk, batched MTP depth one,
a 32,768-ID draft vocabulary and no copies. Each row reports the median
of four alternating fresh-process pairs for 128 output IDs.

| Task | Prior IDs/s | Batched head IDs/s | Process start to exit (s) |
| --- | ---: | ---: | ---: |
| Code | 188.79 | 203.64 | 1.208 → 1.169 |
| Reasoning | 190.69 | 205.51 | 1.206 → 1.169 |
| Repeated text | 187.32 | 200.99 | 1.876 → 1.818 |

All 12 pairs improved on decode after the first ID. IDs, draft counts
and scratch bytes matched. Peak process footprint was below 1.33 GiB
excluding most mapped weights. Thermal state stayed nominal with no
swapouts. The first code control was slower at 166.73 IDs/s. This
comparison measures depth one. It does not predict DFlash2 throughput.

On Swift oQ4e both depth-one builds matched plain output for all 192 IDs
on the same tasks. With BF16 KV the original model matched plain output
for 96 IDs on code and reasoning at depth one, depth two and DFlash2
capped at four. [The kernel test](../../tests/verify_rows_test.py) checks
every batched width against individual rows, including a nonzero start
and a partial final group.
