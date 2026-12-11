# Fixed-token Qwen4 generation on the M5 Max

`build/quench-generate` reads the installed TokenAI oQ4 checkpoint and generates token IDs from token IDs, with no Python in the process. C builds the command graph and runs the prefill, decode and MTP loops. The native library reads the required file-backed PLE rows concurrently. Metal executes the embedding, 40 transformer layers, output projection, and greedy selection. The same base path verifies the optional checkpoint MTP head.

The Python runner the engine was ported from now lives in `tests/reference/` as a test oracle only: the parity tests compare the C graphs against it op for op, and `tests/reference/reference_generate.py` drives it, alone or mixed with the C loops, to produce reports for the checks below. It is not an engine, and nothing on the inference path imports it.

## Run

Use the Python environment and model paths in the [M5 Max handoff](step2-handoff.md#reproduce-on-dereks-m5-max). Build the native shaders and run the short prompt “ the capital of Japan” as follows.

```sh
make build/quench-generate build/stages.metallib PYTHON="$PY" METALC="$METALC"
build/quench-generate "$MODEL" --ids 279 6511 314 6124 --tokens 6
build/quench-generate "$MODEL" --ids 279 6511 314 6124 --tokens 6 --mtp 3
```

`MODEL` is a model folder or the name of one in `~/.quench/models` (or `$QUENCH_MODELS`). Native requests use up to 65,664 positions. Use `--dflash DIR` for [DFlash2 drafting](dflash-performance.md). For capacity accounting, see [the entry point](native-engine.md#entry-point). To work with text, use the [chat server](server.md).

The parity tests compare the C graphs with the reference, which uses the same fused kernels, so a fusion's correctness rests on `tests/hc_fusion_test.py` (each fused hyper-connection kernel against the chain it replaces, byte for byte), `tests/verify_rows_test.py` (the five- to eight-row verification kernels against the four-row ones), `tests/head_prime_test.py` (one-fold head priming against 8-row folds) and `make stage-test`. To time kernels: `tools/bench_kernels.py` (decode kernels in isolation) and `tools/profile_prefill.py MODEL IDS_FILE --count N --granularity precise` (the last prefill chunk of one engine request, by kernel).

The JSON result contains the generated IDs, setup and prewarm time, first-ID latency after setup, each prefill chunk's time, the graph scratch created, decode wall and GPU time and throughput, the MTP stats, the thermal state, and the peak process footprint reported by macOS. The file-backed pages still consume physical memory while resident.

The engine handles one request at a time and prefills in chunks of up to 2,048 tokens ([large chunks](native-engine.md#in-the-engine)); the Python reference prefills at most 8 rows at a time. Each DeltaNet layer keeps its recurrent and convolution state. Sparse layers retain keys, values, index entries and positions. The PLE layer reads only the required quantized embedding rows and carries the two-token hash history and the nine-row convolution window between calls.

## Matched results with expert fusion

The final build ran the same five alternating comparisons per prompt against pinned oMLX. Every arm produced the same 32 IDs for its prompt. Throughput and first-ID latency are medians. Peak footprint is the maximum reported by macOS. Reclaimable read-only mapped pages are excluded from this counter.

| Prompt | Engine | Decode (tokens/s) | First ID (s) | Peak process footprint (GiB) |
| --- | --- | ---: | ---: | ---: |
| Japan | Quench base | 66.09 | 1.947 | 0.354 |
| Japan | oMLX base | 109.26 | 0.945 | 20.234 |
| Japan | Quench MTP depth 3 | 55.85 | 2.120 | 0.360 |
| Japan | oMLX MTP depth 3 | 103.91 | 1.017 | 21.307 |
| Coffee | Quench base | 66.58 | 2.610 | 0.345 |
| Coffee | oMLX base | 107.89 | 1.393 | 20.235 |
| Coffee | Quench MTP depth 3 | 52.74 | 2.389 | 0.351 |
| Coffee | oMLX MTP depth 3 | 71.86 | 1.212 | 21.330 |

## Numerical results

The base model produced these greedy IDs on pinned oMLX and on the native M5 Max runner. Each recorded step includes all 40 merged layer residuals, the final mixer and the complete vocabulary logits.

| Input IDs | Prompt chunk | Generated IDs | Recorded BF16 values | Bitwise differences | Outside frozen tolerance |
| --- | ---: | --- | ---: | ---: | ---: |
| `34 2492 933 220` (Coffee) | 1 | `16 24 15 15 11 264` | 5,202,432 | 0 | 0 |
| `279 6511 314 6124` (Japan) | 4 | `11 25358 11 369 264 86088` | 4,457,472 | 45 | 0 |

The tolerance is `2^-10 + 2^-7 × abs(reference)`. In a separate replay, the one- and four-row MoE router matched every BF16 logit in all 171 saved short router fixtures. The PLE test checked 42 tokens at widths one through eight, including EOS, repeated tokens, history wraparound and rollback.

## MTP verification

`--mtp 3` asks the checkpoint head for up to three candidate IDs at a time. The default verifier scores each candidate with the same one-row native forward used by base greedy decode. A rejected candidate never enters the target history. The head rewinds its speculative positions and rebuilds accepted positions using the target’s verified residuals. The JSON reports proposed and accepted tokens, target calls and the verifier mode. `build/quench-generate` decodes requests for 32 or more IDs with depth-2 MTP, batched verification, the 32,768-ID draft vocabulary and copied drafts. It decodes shorter requests plainly, because the draft head's setup costs more than it saves there. `--mtp 0` decodes plainly, and an explicit `--mtp N` uses the single-row verifier unless other options are given. The optional `--experimental-batch-verify` scores several target rows together. On the 16-token Coffee control, chunked verification changed the third generated ID from 15 to 18.

On three captured head calls at the start of the Japan request, embedding fusion, final mixed and residual outputs, and all 248,320 vocabulary logits per call matched pinned oMLX bit for bit. The head predicted IDs 11, 25358 and 369. A separate width sweep covered one through eight token rows and all four hidden streams. Widths five through eight each had two fused BF16 values within the frozen tolerance. Widths one through four were bit-exact.

During prompt priming and confirmed-token folding, the head computes only the keys, values, index and position history needed for subsequent predictions. On a three-row fold, six alternating warm pairs took 2.61 ms median for cache-only execution and 9.08 ms for the full head at offset zero. At offset 2,049 the medians were 2.45 ms and 5.84 ms. Every saved cache field, including the sparse index bank at the later offset, matched bit for bit. The next greedy ID and four-stream residual also matched. Use `--full-mtp-history` for this control.

## Loading the original shards

Safetensors payloads in this checkpoint can start on an odd byte. A byte checksum can succeed while subsequent typed GPU reads return incorrect values. The short-token affine kernels use byte-aligned packed readers. The loader copies tensors required by other kernels into aligned storage and keeps them read-only. On the installed backbone, 20,966,151,168 bytes stay file-backed and 45,378,074 bytes use aligned copies.

On the final expert-fusion build, the same bindings used for generation reached GPU-ready in **0.227 s median**, compared with **0.731 s** for raw MLX. The native/reference ratios in five alternating warm-file-cache pairs were **0.096, 0.402, 0.237, 0.408 and 0.317**. An earlier typed-loader run measured 0.234 s and 0.694 s respectively. Every pair touched all 21,011,529,242 bytes and produced the same GPU checksum at nominal thermals, normal pressure and zero new swapouts. The typed reads produced bit-identical layer and logit buffers to an aligned-copy control across 630 captured tensors.

```sh
"$PY" tools/bench_loader.py pair "$MODEL" build/quench \
  build/stage_device.dylib build/stages.metallib --native-loader forward
```

## Checking a completion

Run hardware comparisons in the [isolated benchmark window](step2-handoff.md#reproduce-on-dereks-m5-max). The pinned reference is the oMLX 0.8.6rc1 release (commit `9f86abb`). Run it with the Python inside that release's app, whose compiled kernels the published wheels cannot load under Python 3.15. Mount the app image read-only; nothing needs installing. `tools/pin_check.py` records the image's SHA-256, and the reference tools check the oMLX and MLX versions, the compiled kernels and the checkpoint metadata before loading:

```sh
gh release download v0.8.6rc1 -R jundot/omlx -p 'oMLX-0.8.6rc1-macos26-27.dmg' -D "$TMPDIR"
hdiutil attach -nobrowse -readonly -mountpoint "$TMPDIR/omlx-rc" "$TMPDIR/oMLX-0.8.6rc1-macos26-27.dmg"
R="$TMPDIR/omlx-rc/oMLX.app/Contents/Resources"
OPY="$R/Python/cpython-3.11/bin/python3"; OPP="$R:$R/Python/framework-mlx-base/lib/python3.11/site-packages"
```

The reference process uses `PYTHONPATH="$OPP" "$OPY"`. The reference and candidate run in separate processes. The checker compares all 40 merged residuals, the final mixer and the vocabulary logits at every step, then checks the emitted token sequence. Boundary collection changes latency.

```sh
PYTHONPATH="$OPP" "$OPY" tools/forward_reference.py "$MODEL" "$OUT/reference" \
  --ids 279 6511 314 6124 --chunk 4 --tokens 6 --boundaries
"$PY" tests/reference/reference_generate.py "$MODEL" --ids 279 6511 314 6124 --chunk 4 \
  --tokens 6 --boundaries "$OUT/native" > "$OUT/native.json"
"$PY" tools/check_forward.py "$OUT/reference" "$OUT/native" "$OUT/native.json"
PYTHONPATH="$OPP" "$OPY" tools/mtp_reference.py "$MODEL" --ids 279 6511 314 6124 \
  --chunk 4 --tokens 16 --mtp 3
"$PY" tools/bench_engine.py "$MODEL" "$OUT/latency" --prompt prompt.ids --pairs 3 \
  --omlx-python "$OPY" --omlx-pythonpath "$OPP"
```

`bench_engine.py` alternates fresh `build/quench-generate` and oMLX processes on the same prompt IDs, plain and with MTP (depth 2; Quench with batched verification, a 32,768-token draft vocabulary and copied drafts by default; plain arms pass `--mtp 0`), and reports median decode rate, first-ID time, peak footprint, whether outputs repeat and where the two engines' outputs first differ. Rows above nominal thermal state or with new swap are marked ineligible. The matched reference uses oMLX’s in-process batch generator, fixed input IDs, greedy sampling, one request slot and the selected MTP depth. Both arms reserve the last prompt token for a singleton call. The resulting prompt calls have widths 3 and 1 for Japan, and four singleton calls for Coffee. Pass `--omlx-prefill-schedule` to reproduce these boundaries in a standalone native run. An initial Japan control using one four-row call diverged at output 15. The harness checks the complete emitted sequence and whether oMLX activated the draft head.

### Accuracy against oMLX's own noise

`check_forward.py` allows about two BF16 rounding steps per value. That suits short runs, but a long one fails it even when nothing is wrong: a value that rounds the other way because a kernel adds in a different order spreads through every later layer. `tools/check_accuracy.py` judges accuracy instead. At every generated position whose history both runs share, it compares the logits (KL divergence, largest difference, greedy token) and, on one-row decode steps, each layer boundary's relative L2 error. With `--floor`, oMLX runs with other chunk sizes supply the yardstick, the largest of each measure over them. MLX picks different kernels for different row counts, so the two oMLX runs differ by the rounding noise of an accurate BF16 engine. The candidate passes when its errors stay within twice that noise and it picks a different greedy token only where oMLX's top two logits are closer than the noise's largest logit difference. A near-tie can make two accurate runs pick different tokens, after which their histories differ and nothing further compares. `--force-ids` (with `--python-decode` for native) feeds each decode step the reference's token instead, while each run still records its own greedy pick, so every position stays comparable; a greedy disagreement then passes only on a near-tie. Save the native report beside its boundaries directory as `DIR.json` (or inside it as `report.json`):

```sh
PYTHONPATH="$OPP" "$OPY" tools/forward_reference.py "$MODEL" "$OUT/omlx-c8" --ids $IDS --chunk 8 --tokens 32 --boundaries
FORCE=$("$PY" -c "import json,sys; print(*json.load(open(sys.argv[1]))['generated_ids'][:-1])" "$OUT/omlx-c8/reference.json")
for chunk in 5 16 64; do
  PYTHONPATH="$OPP" "$OPY" tools/forward_reference.py "$MODEL" "$OUT/omlx-c$chunk" --ids $IDS --chunk $chunk --tokens 32 \
    --boundaries --force-ids $FORCE
done
"$PY" tests/reference/reference_generate.py "$MODEL" --ids $IDS --chunk 8 --tokens 32 --python-prefill --python-decode \
  --boundaries "$OUT/native" --force-ids $FORCE > "$OUT/native.json"
"$PY" tools/check_accuracy.py "$OUT/omlx-c8" "$OUT/native" --floor "$OUT"/omlx-c{5,16,64}
```

On December 8, 2026, for a 2,052-ID prompt and 32 tokens, all three runs emitted the same IDs. Native at chunk 8 differed from oMLX at chunk 8 by a largest KL of 8.3e-5 and a largest logit difference of 2.6. oMLX at chunk 5 differed from it by 1.2e-3 and 3.6. The largest layer errors were 0.37 and 0.61 respectively: in this model, one changed rounding can grow to tens of percent of a later layer's residual without changing the prediction. One noise run is not enough. On a 3,000-ID C source prompt at 2,048-row chunks, oMLX's top two tokens at one position were 0.5 apart. Native picked the other token there, with a KL of 0.069. The one noise run, oMLX at chunk 8, reached at most 0.009 there or anywhere, so the check failed native. oMLX at chunk 1,024 picked the other token too, with a KL of 0.12, and chunks 512 and 64 gave 0.04. Pass three or more noise runs. The reference tools stop when memory pressure rises or the Mac swaps; set `QUENCH_ALLOW_PRESSURE=1` for accuracy runs, whose values memory state does not change, and keep it off for timing. On a 48 GB Mac, oMLX at 2,048-row chunks reaches the warning level, so use 512-row chunks, and `tests/large_chunk_reference.py` for native runs above 8 rows. `QUENCH_REFERENCE_PICKED=32` makes the reference attend over the selected keys, as the engine does. Exact checks remain right for state the engine owns: PLE rows, caches, rollback and positions.

First-ID latency starts when the newly initialized engine receives the request and includes deferred work. Post-first-ID throughput covers the next 31 tokens. Each process runs one request. These timings exclude executable startup and HTTP transport. Base and MTP use the same prompt boundaries, while each engine follows its own draft-priming policy.

## Matched 32-token baseline before expert fusion

Five alternating comparisons on AC power produced the same 32 greedy IDs in all four arms for each prompt. All 40 requests finished at nominal thermals with normal memory pressure and zero new swapouts. The values below are medians. Peak footprint is the largest observed process footprint across the five trials.

| Prompt | Engine | Decode (tokens/s) | First ID (s) | Peak process footprint (GiB) |
| --- | --- | ---: | ---: | ---: |
| Japan | Quench base | 53.82 | 1.683 | 0.353 |
| Japan | oMLX base | 110.88 | 0.978 | 20.233 |
| Japan | Quench MTP depth 3 | 46.81 | 1.818 | 0.360 |
| Japan | oMLX MTP depth 3 | 104.46 | 0.965 | 21.187 |
| Coffee | Quench base | 54.95 | 1.740 | 0.346 |
| Coffee | oMLX base | 110.41 | 0.942 | 20.235 |
| Coffee | Quench MTP depth 3 | 46.39 | 1.840 | 0.351 |
| Coffee | oMLX MTP depth 3 | 72.04 | 0.878 | 21.187 |

oMLX decoded faster in every matched pair. Native base reached 49% of oMLX throughput on Japan and 50% on Coffee by median paired ratio. Native MTP still called the target 31 times for the 31 post-first-ID tokens in each prompt. The macOS footprint counter accounts for read-only checkpoint mappings differently from MLX allocations. Quench maps 19.53 GiB of backbone data, plus the optional MTP tensors and PLE rows, so the footprint column alone cannot establish total unified-memory savings. Individual timings and numerical acceptance are in the [trial history](../benchmarks/trials.csv).

## Single-token expert fusion

The decoder selects eight routed experts for each token and also evaluates the shared expert. The single-token path operates on those nine rows directly. It preserves the existing BF16 rounding points at the gate, activation, down projection and final combine. This reduced the MoE from 15 GPU dispatches to 6. All expert IDs, weights and final outputs matched bit-for-bit on 145 recorded single-row inputs covering 25 layers and on added cases selecting experts 0 and 255. The isolated stage median fell from 604 to 338 µs.

Across five fresh native A/B pairs on each prompt, median throughput increased from 53.35 to 62.54 tokens/s for Japan and from 54.41 to 63.80 for Coffee. Median paired gains were 17.4% and 17.6%, with wins in five and four pairs respectively. All 20 arms emitted the 32 pinned greedy IDs. GPU time for the 31 decode transitions fell from 361 to 300 ms on Japan and from 362 to 301 ms on Coffee.

Use `--unfused-experts` with the same fixed-token request to reproduce the control. Run `"$PY" tests/moe_one_test.py "$MODEL"` after building to compare both paths with real checkpoint weights and explicitly selected first and last experts.

Without `--mtp`, decode steps up to position 65,536 run in the native C loop. With `--mtp 1` to `3`, with single-row or `--experimental-batch-verify` verification, the whole MTP loop runs in C when the request stays within position 65,536. `--python-decode` keeps either in the Python runner. When the C loop decodes and the prompt has at most 65,536 IDs, the C loop also prefills it, folding the prompt into the draft head with MTP; `--python-prefill` keeps prefill in Python. Run `"$PY" tests/native_decode_test.py "$MODEL" IDS_FILE` to check the C graph and loop against the Python runner; see [native engine](native-engine.md).

The opt-in batched MTP verifier can restore accepted recurrent prefixes without replaying them. Matched measurements, coverage and the remaining token-parity limitation are in [experimental batched verification](experimental-verifier.md). The single-row verifier remains the default when `--mtp N` is given explicitly.

The next host-side target is encoding the remaining per-token Metal operations. A separate requesting-thread profile of 27 warmed Japan trunk calls counted 357 operation encodes and 460 checkpoint byte-range lookups per call. Command encoding was the largest named function by exclusive thread CPU time. Cache more immutable argument tables and their synchronization plans, then repeat the matched comparison. The fused control also measured about 9.7 ms of GPU work per post-first token. Reaching oMLX's roughly 9 ms total on Japan will require further GPU savings as well.

The ordinary 65,536-token oMLX tool request measured a median 12.961 s to the first correct tool fragment at the 2,048-token chunk limit. Full-request native prefill at 64K remains a separate benchmark from short native generation and long-context layer replay. [64K workload and timing](prefill-request-timing.md)
