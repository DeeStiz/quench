# Fixed-token generation

`build/quench-generate` accepts a local checkpoint and a nonempty list of token IDs. It prints one JSON result for a greedy request. It does no chat rendering or tokenization. For text and sampling use the [server](server.md).

[Jundot oQh v2 checkpoints](trellis.md) use the same Qwen4 options. Select the original model directory directly. `metal_allocated_bytes` reports the device’s current allocation after generation, separately from the process footprint high-water mark.

## Choosing a decoding path

The default output budget is eight IDs. The built-in chunk size is 2,048, capped at the prompt length. [Qwen4 tuning](tuning.md) can change the chunk size, MTP depth and DFlash2 verification policy. Use `--no-autotune` to reproduce the built-in settings. The CLI checks `prompt IDs + requested output IDs − 1` against the [model's maximum](memory-planning.md#longest-context). The [HTTP budget](server-lanes.md#qwen4-behaviour-and-limits) also counts the final output ID, so a prompt filling the context is rejected there.

| Adapter | Behaviour and options |
| --- | --- |
| Qwen4 with an MTP head | With no overrides, plain below 32 **output** IDs, otherwise depth-2 batched MTP, 32,768 draft IDs and copies (gram 8, limit 7). Setting batch verification, a draft vocabulary or copies also selects this preset on shorter requests unless depth or DFlash2 is explicit. |
| [Qwen4 mlx-lm text](qwen4.md#mlx-lm-text-exports) | Without an MTP head, automatic decoding stays plain at all output lengths. Explicit MTP and its draft options still require a head. |
| Qwen4 explicit modes | `--mtp 0` for plain, `--mtp 1` through `--mtp 3` for the head with extras opt-in. A depth alone checks drafts one at a time and is [slower than no drafts](experiments.md#qwen4s-new-attention-on-an-m1-max). `--dflash DIR` selects [DFlash2](archive/dflash-performance.md) with batched verification. It rejects positive MTP depth and a draft vocabulary. Add `--copy-drafts` explicitly for copies with DFlash2. |
| Inkling-2-Loop | MLX 4-bit or [GGUF](runtime.md#inkling-2-from-gguf). At 32 output IDs the automatic path enables copies and looks for `mtp.safetensors`, or a GGUF model's [DSpark companion](runtime.md#companions-of-inkling-2). Automatic greedy decoding pauses DSpark proposals for 32 generated IDs when 12 eligible blocks accept fewer than 0.1 drafts per block plus 20% of the proposed drafts. Copy proposals and DSpark state updates continue. Explicit `--mtp 1` through `--mtp 7` requests DSpark and caps drafts at the trained width. `--mtp 0` alone disables the automatic preset. |
| Nemotron-H | Plain greedy by default; `--copy-drafts` (gram 8, limit 7) enables verified [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) with Mamba2 state rollback under BF16 KV. Quantized KV (`nvfp4`, `q8`, `k8v4`) decodes plainly. Supports `--expert-memory` on MoE checkpoints. |
| Qwen3.5 | Plain greedy by default with BF16 KV (or opt-in `--kv-cache nvfp4|q8|k8v4` for full-attention layers with `head_dim 256`, no copies) and [BF16, affine, EXL3 or GGUF weights](server-api.md#qwen35-text-chat). `--copy-drafts` enables verified [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) with GatedDeltaNet state rollback on text requests with BF16 KV; `--dflash DIR` enables [DFlash2](server-api.md#qwen38-27b-with-a-dflash2-draft) on Qwen3.8 27B. [Sabi LoopRes](sabi.md) runs at depth 2. `--loop-depth 1` through `3` overrides an ACE sidecar’s depth. See [ACE-Music](ace-music.md) for required sidecar files. Other families reject `--loop-depth` and a set `QUENCH_LOOP_DEPTH`. Supports `--expert-memory` on MoE checkpoints. |
| [Gemma 4](google-models.md) | E2B, E4B, 12B Unified, 26B-A4B MoE and 31B Dense (31B run from GGUF only), in MLX affine or [GGUF](google-models.md#gguf-files). Greedy by default with BF16 KV. Pass rendered text IDs including BOS. Add `--copy-drafts 8 --copy-limit 7` (matching the server default) for [verified copies](google-models.md#reuse-conversation-parking-loop-guard-and-speculative-decoding). Add `--dflash DIR` for [Google's draft model](google-models.md#draft-model). No loop sidecar. Generation continues through turn boundaries to the requested count. |
| [Muse Glimmer 1.5](muse-glimmer.md#native-dflash-2) | Native INT4, MLX affine (including Quench4) or GGUF. Plain greedy with BF16 KV. Add `--dflash DIR` for the matching INT4 assistant, `--copy-drafts` for copied drafts, or `--prefill int8` for [8-bit prompt projections](int8-prefill.md). To measure sampled xhigh tool use, follow the [OpenCode replay procedure](muse-glimmer.md#opencode-replay). |
| [Mistral 5 NemoChonk](nemochonk.md#engine) | Converted KS-33mg, oQ4e MLX or IQ2_S GGUF. Plain greedy by default with BF16 KV. Use `--copy-drafts` for verified [copies](copy-drafts.md#hybrid-recurrent-adapters) or `--mtp 1` through `--mtp 3` for the model's own [draft head](nemochonk.md#mtp-drafts); a GGUF file needs its [companion](nemochonk.md#gguf-companions). Both use GDP checkpoint rollback. Supports `--expert-memory`. DFlash2 and quantized KV are unavailable. |
| [LFM3](lfm3.md) | LFM3-VL 2B in BF16 or MLX affine. Plain greedy by default with BF16 KV. Add `--dflash DIR` (`--dflash-max-rows 2`–`16`) or `--copy-drafts` for verified drafts. |
| [Dory2.0](dory2.md) | Plain greedy by default with BF16 KV, at the loop count in the config. Add `--copy-drafts` for verified copies. |
| [Shared decoder](runtime.md#shared-decoder) (Qwen3, Llama 3, GLM-4.7-Flash, GPT-OSS, Mistral Small 4) | Plain greedy by default with BF16 KV (`--kv-cache q8\|k8v4` on `head_dim 128` Qwen3 and Llama 3). Add `--copy-drafts` for verified copies, and `--expert-memory` on MoE checkpoints (except EXL3). |
| [Qwen4-Exp](runtime.md#running-a-model) (Qwen3.8-Flash-Next) | Wired and unit-tested (awaiting real-checkpoint GPU parity). Plain greedy with BF16 or NVFP4 KV and optional `--expert-memory`. No drafting. |

For long prompts, `--ids-stdin` reads a single JSON array of unsigned token IDs instead of `--ids ID...`. The same position limit applies. `--repeat N` runs the request N times on one engine, each from an empty context, and prints one line of JSON each. For an Inkling copy-only baseline, use `--copy-drafts 8 --no-dspark` even when the sidecar is installed. See [matched comparisons](benchmarks.md#adapter-comparisons).

`--bulk-copy` verifies [long copied runs](copy-drafts.md#bulk-copies-with-dflash2) in larger steps on Qwen4 with DFlash2.

Additional tuning, path and diagnostic flags accepted by `quench-generate`: `--optimize auto|latency|throughput|memory`, `--explain`, `--metallib PATH`, `--profile-prefill` (one output token, one round, serialized GPU counters, after a line `{"loaded": true}` once the model is ready), `--no-overlap`, `--no-prewarm`, `--prime-parts`, `--scratch-limit-gib GIB`, `--experimental-batch-verify` and `--experimental-draft-vocab`.

`--kv-cache bf16` is the default. Qwen4, Qwen4-Exp, Inkling, Nemotron-H and Qwen3.5 (`head_dim 256`, copies off) also accept `--kv-cache nvfp4`; Qwen4, Nemotron-H, Qwen3.5 (`head_dim 256`, copies off), Qwen3 and Llama 3 (`head_dim 128` GQA) also accept `--kv-cache q8` (symmetric group-32 INT8 + FP16 scales, 1.88× smaller than BF16) and `--kv-cache k8v4` (Q8 keys with NVFP4 values, 2.37× smaller than BF16). On Qwen4, `QUENCH_KV_CACHE=nvfp4` supplies the command-line default when the option is omitted. An explicit `--kv-cache bf16` wins. C callers set `kv_cache_q4` to a `qd_kv_mode` (`src/kv_cache.h`). `--masked-attention` selects the reference plan and skips the quantized KV path. Do not use that flag to benchmark compressed KV.

`--expert-memory GIB` keeps that much of a model's experts in memory and [reads the others from the SSD](ssd-experts.md) on MoE families with `QD_CAP_SSD_EXPERTS`. Without it, all are loaded.

`--prefill auto|bf16|int8` sets the [prompt precision](int8-prefill.md) for Qwen4, Muse Glimmer, Qwen3.5, Gemma 4 and the shared decoder; `bf16` is the default. The result's `prefill` field names the one that ran.

## Experimental Qwen4 KV backing

`quench-generate` accepts `--kv-backing int8` for signed 8-bit K/V in RAM or
`--kv-backing ssd-bf16` and `--kv-backing ssd-int8` for a temporary file.
Use `--mtp 0`, one request and BF16 attention. The generator refuses draft
models, masked attention, profiling and repeated requests in this mode.
For disk runs `--kv-hot-blocks N` retains up to N four-token blocks per layer
(0 to 2,048, default 0). Every step uses the model's current selection. Only
blocks selected again are reused. Unselected blocks leave the cache.
INT8 uses a separate FP32 scale per head and can change the generated IDs.

All attention layers share one pair of full-length BF16 buffers. Before each
layer attends, the CPU saves new rows, then gathers the selected history
into the original positions. This adds a synchronization point per layer.
The linear layers and the index stay in memory. The current context limit
still applies. Use a private local temporary directory with space for the
uncompressed or packed context. The file contains unencrypted model state.

JSON reports the arithmetic in `kv_cache` and storage in `kv_backing`.
`kv_read_bytes` and `kv_write_bytes` count logical payload transfers.
`kv_hits` and `kv_misses` count requests for old blocks after merging picks
across a chunk. `kv_host_bytes` counts the store's allocations separately
from Metal and the peak process footprint.

## Run

Build from the repository root. Run the short Qwen4 prompt “ the capital of Japan” only in an [approved GPU window](../AGENTS.md).

```sh
make build/quench-generate build/stages.metallib
MODEL="$HOME/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"
build/quench-generate "$MODEL" --ids 279 6511 314 6124 --tokens 6
build/quench-generate "$MODEL" --ids 279 6511 314 6124 --tokens 6 --mtp 3
```

`MODEL` is a model folder or the [name of an installed model](commands.md#where-models-are-found). Native requests use up to the [model's maximum](memory-planning.md#longest-context) of positions. Use `--dflash DIR` for [DFlash2 drafting](archive/dflash-performance.md). The optional `--dflash-max-rows N` bounds target verification at 3–8 rows for Qwen4 (default 8), 2–8 for Qwen3.8 27B and Gemma 4 (default 8) or 2–16 for Glimmer and LFM3 (default 16), including the pending token. The reported `mtp_depth` is this limit minus one. Copied drafts still use `--copy-limit`. See the [original four-row comparison](swift-qwen4.md), [corrected boundary tests](archive/qwen4-verification.md#when-a-block-crosses-an-attention-boundary) and [BF16 head comparison](archive/engine-audit.md#draft-methods). The deployed six-row ceiling is specific to the primary profile. For capacity accounting, see [the entry point](native-engine.md#entry-point). To work with text, use the [chat server](server.md).

## Qwen4 checks and measurements

The rest of this guide covers the installed TokenAI oQ4 model on the M5 Max. `tests/reference/reference_generate.py` drives the Python test oracle. Its controls are separate from the native CLI. The measured expert-fusion runs below are historical. For subsequent results see [current status](current-status.md).

The parity tests compare the C graphs with the reference, which uses the same fused kernels, so a fusion's correctness rests on `tests/hc_fusion_test.py` (each fused hyper-connection kernel against the chain it replaces, byte for byte), `tests/verify_rows_test.py` ([fast verification](archive/qwen4-verification.md) against single rows and the fallback kernels against four rows), `tests/head_prime_test.py` (one-fold head priming against 8-row folds) and `make stage-test`. To time kernels: `tools/bench_kernels.py` (decode kernels in isolation) and `tools/profile_prefill.py MODEL IDS_FILE --count N --granularity precise` (the last prefill chunk of one engine request, by kernel).

[Large Qwen4 prefill](native-engine.md#the-c-graph-above-8-rows) can gather activations by expert row index. The [prefill comparison](archive/adapter-qualification.md#qwen4-expert-row-gather) separates the scratch saving from the effect of NVFP4 sparse attention on latency.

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

`--mtp 3` asks the checkpoint head for up to three candidate IDs at a time. With that explicit depth, the default verifier scores each candidate with the same one-row native forward used by base greedy decode. A rejected candidate never enters the target history. The head rewinds its speculative positions and rebuilds accepted positions using the target’s verified residuals. The JSON reports proposed and accepted tokens, target calls and the verifier mode. See [decoding options](#choosing-a-decoding-path). On the 16-token Coffee control, chunked verification changed the third generated ID from 15 to 18.

On three captured head calls at the start of the Japan request, embedding fusion, final mixed and residual outputs, and all 248,320 vocabulary logits per call matched pinned oMLX bit for bit. The head predicted IDs 11, 25358 and 369. A separate width sweep covered one through eight token rows and all four hidden streams. Widths five through eight each had two fused BF16 values within the frozen tolerance. Widths one through four were bit-exact.

During prompt priming and confirmed-token folding, the head computes only the keys, values, index and position history needed for subsequent predictions. On a three-row fold, six alternating warm pairs took 2.61 ms median for cache-only execution and 9.08 ms for the full head at offset zero. At offset 2,049 the medians were 2.45 ms and 5.84 ms. Every saved cache field, including the sparse index bank at the later offset, matched bit for bit. The next greedy ID and four-stream residual also matched. These timings describe the original full-history control.

## Loading the original shards

Safetensors payloads in this checkpoint can start on an odd byte. A byte checksum can succeed while subsequent typed GPU reads return incorrect values. The short-token affine kernels use byte-aligned packed readers. The loader copies tensors required by other kernels into aligned storage and keeps them read-only. On the installed backbone, 20,966,151,168 bytes stay file-backed and 45,378,074 bytes use aligned copies.

On the final expert-fusion build, the same bindings used for generation reached GPU-ready in **0.227 s median**, compared with **0.731 s** for raw MLX. The native/reference ratios in five alternating warm-file-cache pairs were **0.096, 0.402, 0.237, 0.408 and 0.317**. An earlier typed-loader run measured 0.234 s and 0.694 s respectively. Every pair touched all 21,011,529,242 bytes and produced the same GPU checksum at nominal thermals, normal pressure and zero new swapouts. The typed reads produced bit-identical layer and logit buffers to an aligned-copy control across 630 captured tensors.

```sh
"$PY" tools/bench_loader.py pair "$MODEL" build/quench \
  build/stage_device.dylib build/stages.metallib --native-loader forward
```

## Checking a completion

Run hardware comparisons in an [approved isolated benchmark window](../AGENTS.md). For `PY` and fixture paths see the [historical setup](archive/step2-handoff.md#reproduce-the-archived-step-2-environment). The pinned reference is the oMLX 0.8.6rc1 release (commit `9f86abb`). Run it with the Python inside that release's app, whose compiled kernels the published wheels cannot load under Python 3.15. Mount the app image read-only; nothing needs installing. `tools/pin_check.py` records the image's SHA-256, and the reference tools check the oMLX and MLX versions, the compiled kernels and the checkpoint metadata before loading:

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

The fixed-ID harness runs Quench and the pinned oMLX batch generator in alternating fresh processes. Both arms use greedy decoding, the same IDs via standard input, one request, and the selected MTP depth. Plain arms pass `--mtp 0`. MTP defaults to depth two with batched verification, a 32,768-ID draft vocabulary and copied drafts on Quench. The reference checks MTP activation for multi-ID outputs.

The Quench arm pins `--no-autotune --kv-cache bf16 --omlx-prefill-schedule`. Both arms reserve the final prompt ID for a singleton call. Japan with chunk four uses widths 3 and 1. Coffee with chunk one uses four singleton calls. The harness checks the reported prefill counts, output lengths and MTP depths before comparing every output ID. The fast plan can still disagree with the reference. For example the historical [masked-plan results](#numerical-results) use different arithmetic.

Read `pair_eligible` alongside the per-arm `eligible` flags. Both arms need nominal thermal endpoints, normal pressure, zero new swapouts and a valid footprint within [the measured process limit](memory-planning.md#benchmark-memory-limits) for either timing to enter the medians. An empty set gives null medians. A single output ID gives latency alone. Peak footprint and raw rates cover all completed runs. `first_differences` lists the first mismatch in each pair, indexed from zero. `first_difference` is the earliest of those indices, or null if all pairs agree. Different outputs limit the comparison to timing. Run `make bench-engine-test` for model-free checks.

Use the full-layer checker only for Qwen4 traces with all 40 residuals,
the mixed state and the logits at every prefill and decode step. It checks
the actual row schedule, the IDs fed back into the model and the reported
greedy picks. For C prefill, which saves only the last prefill logits, use
the accuracy comparison below.

### Accuracy against oMLX's own noise

`check_forward.py` allows about two BF16 rounding steps per value. That suits short runs, but a long one fails it even when nothing is wrong: a value that rounds the other way because a kernel adds in a different order spreads through every later layer. `tools/check_accuracy.py` judges accuracy instead. At every generated position whose history both runs share, it compares the logits (KL divergence, largest difference, greedy token) and, on one-row decode steps, each layer boundary's relative L2 error. With `--floor`, oMLX runs with other chunk sizes supply the yardstick, the largest of each measure over them. MLX picks different kernels for different row counts, so the two oMLX runs differ by the rounding noise of an accurate BF16 engine. The candidate passes when its errors stay within twice that noise and it picks a different greedy token only where oMLX's top two logits are closer than the noise's largest logit difference. A near-tie can make two accurate runs pick different tokens, after which their histories differ and nothing further compares. `--force-ids` (with `--python-decode` for native) feeds each decode step the reference's token instead, while each run still records its own greedy pick, so every position stays comparable; a greedy disagreement then passes only on a near-tie. A diagnostic run without `--floor` can report a shared prefix. A verdict requires equal output counts and the same history at every position for the candidate and each noise run. The checker uses recorded `prefill_rows` when available, validates each reported greedy choice against its logits and rejects nonfinite or malformed decode boundaries.

Save the native report beside its boundaries directory as `DIR.json` (or inside it as `report.json`):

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

The accuracy override keeps sampling after the first warning. A stage report with `memory_window_valid: false` can still be used for output checks. Exclude its timing from comparisons. The probe reports the observed host swapout delta and whether pressure remained normal. A failed measurement still stops the run.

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

Run `tests/moe_one_test.py` for the expert comparison and `tests/native_decode_test.py` for the graph and loop comparison. The [native engine report](native-engine.md) describes the original controls. See [batched verification](archive/experimental-verifier.md) for the measured numerical differences.

The ordinary 65,536-token oMLX tool request measured a median 12.961 s to the first correct tool fragment at the 2,048-token chunk limit. The later [native tool runs](archive/dflash-performance.md) used NVFP4 KV. Comparing these numbers directly would mix cache precisions. [64K workload and timing](archive/prefill-request-timing.md)
