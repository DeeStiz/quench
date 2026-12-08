# Fixed-token Qwen4 generation on the M5 Max

The engineering runner reads the installed TokenAI oQ4 checkpoint and generates text from token IDs. Python builds the command graph and gathers the required file-backed PLE rows. Metal executes the embedding, 40 transformer layers, output projection, and greedy selection. The same base path verifies the optional checkpoint MTP head. The standalone C executable supplies the validated backbone manifest.

## Run

Use the Python environment and model paths in the [M5 Max handoff](step2-handoff.md#reproduce-on-dereks-m5-max). Build the native shaders and run the short prompt “ the capital of Japan” as follows.

```sh
make build/quench stage-probe
"$PY" tools/native_generate.py "$MODEL" --ids 279 6511 314 6124 --chunk 4 --tokens 6
"$PY" tools/native_generate.py "$MODEL" --ids 279 6511 314 6124 --chunk 4 --tokens 6 --mtp 3
```

The JSON result contains generated IDs and their decoded text, setup time, first-ID latency after setup, and subsequent decode throughput. GPU and CPU time cover the decode interval. CPU time includes work on every process thread. The memory sample is the process footprint reported by macOS. The file-backed pages still consume physical memory while resident.

The runner handles one request at a time and accepts chunks of one to eight tokens. Each DeltaNet layer keeps its recurrent and convolution state. Sparse layers retain keys, values, index entries and positions. The PLE layer reads only the required quantized embedding rows and carries the two-token hash history and the nine-row convolution window between calls.

## Numerical results

The base model produced these greedy IDs on pinned oMLX and on the native M5 Max runner. Each recorded step includes all 40 merged layer residuals, the final mixer and the complete vocabulary logits.

| Input IDs | Prompt chunk | Generated IDs | Recorded BF16 values | Bitwise differences | Outside frozen tolerance |
| --- | ---: | --- | ---: | ---: | ---: |
| `34 2492 933 220` (Coffee) | 1 | `16 24 15 15 11 264` | 5,202,432 | 0 | 0 |
| `279 6511 314 6124` (Japan) | 4 | `11 25358 11 369 264 86088` | 4,457,472 | 45 | 0 |

The tolerance is `2^-10 + 2^-7 × abs(reference)`. In a separate replay, the one- and four-row MoE router matched every BF16 logit in all 171 saved short router fixtures. The PLE test checked 42 tokens at widths one through eight, including EOS, repeated tokens, history wraparound and rollback.

## MTP verification

`--mtp 3` asks the checkpoint head for up to three candidate IDs at a time. The default verifier scores each candidate with the same one-row native forward used by base greedy decode. A rejected candidate never enters the target history. The head rewinds its speculative positions and rebuilds accepted positions using the target’s verified residuals. The JSON reports proposed and accepted tokens, target calls and the verifier mode. The optional `--experimental-batch-verify` scores several target rows together. On the 16-token Coffee control, chunked verification changed the third generated ID from 15 to 18.

On three captured head calls at the start of the Japan request, embedding fusion, final mixed and residual outputs, and all 248,320 vocabulary logits per call matched pinned oMLX bit for bit. The head predicted IDs 11, 25358 and 369. A separate width sweep covered one through eight token rows and all four hidden streams. Widths five through eight each had two fused BF16 values within the frozen tolerance. Widths one through four were bit-exact.

During prompt priming and confirmed-token folding, the head computes only the keys, values, index and position history needed for subsequent predictions. On a three-row fold, six alternating warm pairs took 2.61 ms median for cache-only execution and 9.08 ms for the full head at offset zero. At offset 2,049 the medians were 2.45 ms and 5.84 ms. Every saved cache field, including the sparse index bank at the later offset, matched bit for bit. The next greedy ID and four-stream residual also matched. Use `--full-mtp-history` for this control.

## Loading the original shards

Safetensors payloads in this checkpoint can start on an odd byte. A byte checksum can succeed while subsequent typed GPU reads return incorrect values. The short-token affine kernels use byte-aligned packed readers. The loader copies tensors required by other kernels into aligned storage and keeps them read-only. On the installed backbone, 20,966,151,168 bytes stay file-backed and 45,378,074 bytes use aligned copies.

The same bindings used for generation reached GPU-ready in **0.234 s median**, compared with **0.694 s** for raw MLX. The native/reference ratios in five alternating warm-file-cache pairs were **0.070, 0.375, 0.329, 0.409 and 0.333**. Every pair touched all 21,011,529,242 bytes and produced the same GPU checksum at nominal thermals, normal pressure and zero new swapouts. The typed reads produced bit-identical layer and logit buffers to an aligned-copy control across 630 captured tensors.

```sh
"$PY" tools/bench_loader.py pair "$MODEL" build/quench \
  build/stage_device.dylib build/stages.metallib --native-loader forward
```

## Checking a completion

Run hardware comparisons in the [isolated benchmark window](step2-handoff.md#reproduce-on-dereks-m5-max). Keep the pinned oMLX package on the reference process's Python path. The reference and candidate run in separate processes. The checker compares all 40 merged residuals, the final mixer and the vocabulary logits at every step, then checks the emitted token sequence. Boundary collection changes latency.

```sh
"$PY" tools/forward_reference.py "$MODEL" "$RUN" "$OUT/reference" \
  --ids 279 6511 314 6124 --chunk 4 --tokens 6 --boundaries
"$PY" tools/native_generate.py "$MODEL" --ids 279 6511 314 6124 --chunk 4 \
  --tokens 6 --boundaries "$OUT/native" > "$OUT/native.json"
"$PY" tools/check_forward.py "$OUT/reference" "$OUT/native" "$OUT/native.json"
"$PY" tools/mtp_reference.py "$MODEL" "$RUN" --ids 279 6511 314 6124 \
  --chunk 4 --tokens 16 --mtp 3
"$PY" tools/bench_fixed_tokens.py "$MODEL" "$RUN" "$OUT/latency" --tokens 32 --pairs 5
```

The matched reference uses oMLX’s in-process batch generator, fixed input IDs, greedy sampling, one request slot and the selected MTP depth. It checks whether oMLX activated the draft head. The ordinary 65,536-token oMLX tool request measured a median 12.961 s to the first correct tool fragment at the 2,048-token chunk limit. Full-request native prefill at 64K remains a separate benchmark from short native generation and long-context layer replay. [64K workload and timing](prefill-request-timing.md)
