# Append-only attention and packed-weight experiments

> Historical report: the measurements, paths and open items below describe this work when it was done, not the current implementation. The Python runner it refers to (`tools/native_*.py`) is now the test oracle in `tests/reference/`; `tools/native_generate.py` is `tests/reference/reference_generate.py`. See [current status](current-status.md).

The Qwen4 replay keeps K and V in fixed-stride BF16 buffers. Each chunk appends its new K, V, index keys, and positions. It pools and normalizes the index blocks completed by that append. A replay imported from a fixture seeds its prefix once before timing. The dense path projects only the 128 index-key channels while all visible blocks fit in the dense window.

The dependent layer benchmark feeds each stage into the next, including the attention branch and its injection weights. Each measured layer starts with a captured boundary. The runner rotates the order of selected layers across trials and uses their actual weights. It measures one submission per native layer and one evaluation per oMLX layer. This gives per-layer diagnostics for 64K workloads. The full forward pass still needs its own critical-path measurement.

## Initial measurements on the 48 GiB M5 Max

All 20 pinned oQ4 stage fixtures passed. The layer 0 replay also passed at all four offsets after wiring the Metal outputs and the corresponding oMLX outputs through the actual layer dependencies. Its native/oMLX median wall times were 9.78/8.64 ms at offset 0 and 9.40/8.45 ms at both long full-chunk offsets.

The append-only attention stage improved at every measured offset. These are median wall times from separate back-to-back runs of the original `06dd0a2` and the append-only implementation. Each arm retained 48 samples at nominal thermals. Both builds passed all four attention fixtures.

| Incoming tokens | Original Metal | Append-only Metal | Pinned oMLX, append-only run |
| ---: | ---: | ---: | ---: |
| 0 | 4.11 ms | 3.99 ms | 3.43 ms |
| 32,768 | 8.37 ms | 8.10 ms | 9.54 ms |
| 63,488 | 10.19 ms | 9.41 ms | 11.27 ms |
| 65,531 | 1.32 ms | 0.66 ms | 3.66 ms |

On full chunks, fusing routed MoE gate/up projections and SwiGLU reduced Metal wall time by 6.6–7.2%. At 32,768 incoming tokens it ran in 3.49 ms versus 3.75 ms with separate projections. Pairing the two DeltaNet gate projections saved 1.8–1.9% on full chunks. Both paths are selected for replay chunks of at least 64 rows. The 128-row DeltaNet experiment took 4.31–4.34 ms versus 4.15–4.16 ms for the original, so the default uses 64-row tiles.

The rotated replay used layers 0, 3, 20, and 39. It found dependent parity failures, including layer 20 where DeltaNet differences within the per-stage tolerance grew after the hyper-connection and changed expert routes. Replaying the same layer-20 first chunk with the original Metal library reproduced the same dependent failures and seven routing mismatches outside exact cutoff ties. The benchmark retains the frozen tolerances.

The uninstrumented pinned reference returned the correct first tool delta in 13.93 s cold and 1.26 s with a warm prefix. The synchronized four-layer diagnostic covered 34 chunks and 65,536 input tokens. Weighting the sampled layers by the model's layer counts attributed 30.6% of sampled stage time to MoE, 29.5% to DeltaNet, and 21.8% to sparse attention. Applying interpolated native before/after ratios to the sampled stage times gives about 0.67 s less stage work versus the original native graph. The estimate uses synchronized samples. The normal request's non-overlapping critical path still needs a comparable trace before this can qualify the prefill route.

## Reproduce

Use the [pinned checkpoint and Python environment](step2-handoff.md#reproduce-on-dereks-m5-max). The commands below use that guide's `$PY`, `$MODEL`, and `$RUN`. Run with nominal thermal state and zero new swapouts.

```sh
make test stage-test PYTHON="$PY"
"$PY" tools/bench_stages.py "$MODEL" "$RUN" build/stage_device.dylib \
  build/stages.metallib gate.json
"$PY" tools/burst_stages.py "$MODEL" "$RUN" build/stage_device.dylib \
  build/stages.metallib tuning.json --stages linear_attn mlp --compare-tuning --rounds 6
"$PY" tools/bench_layers.py "$MODEL" "$RUN" build/stage_device.dylib \
  build/stages.metallib layers.json --layers 0
```

The tuning report records the original and experimental native stages alongside oMLX. It includes expert occupancy counts, padded row counts, and isolated dispatch timing. The experimental kernels pair the two small DeltaNet gate projections, try 128-row tiles on the three large DeltaNet projections, and fuse the routed Q4 gate, up projection, and SwiGLU epilogue.

The existing bundle captures all four stages for layer 0. For a rotated replay across both attention types, [capture a fresh reference request](kernel-gate-run.md#reproduce-the-run) with `--activations "$OUT/chunks" --layers 0 3 20 39`. Pass `--fixtures "$OUT/chunks" --layers 0 3 20 39` to `bench_layers.py`. A separate `--stage-times "$OUT/profile" --layers 0 3 20 39 --all-profile-chunks` run records the full 64K chunk schedule and synchronized stage times. Use a fresh uninstrumented server run for client latency.

## GPU-ready loader prototype

`quench backbone-manifest CHECKPOINT` validates the shard inventory and reports absolute file ranges for the text backbone. The native benchmark reads each packed extent in bounded reads directly into its shared Metal buffer. The MLX arm uses raw safetensors loading. Both execute the same byte-touch checksum over the retained backbone weights. The loader pair command warms the same file ranges before each fresh process, alternates arm order, and requires matching byte counts and GPU checksums.

```sh
"$PY" tools/bench_loader.py pair "$MODEL" build/quench \
  build/stage_device.dylib build/stages.metallib >loader-pairs.json
```

The loader timer covers reading or mapping the first weight through completion of the GPU touch. It excludes manifest validation and GPU kernel compilation. This measures GPU-ready loading separately from server startup and time to first token. [Step 2 acceptance criteria](benchmarks.md#kernel-gate)

Five warm-file-cache pairs on the M5 Max touched the same 21,011,529,242 bytes across 2,467 tensors and produced matching GPU checksums. The native loader took 3.45 s median (3.39–3.70 s) and raw MLX took 0.89 s (0.87–0.96 s). Peak process footprints were 19.74 GiB and 19.77 GiB. All measured arms stayed nominal with zero new swapouts. The bounds and checksum pass provide a loader baseline. The measured native path misses the loading threshold.

## Expert tile width and chunk size

The routed Q4 projections pack rows by expert. Both tile variants run up to 64 rows per threadgroup. For 2,043–4,096-row MoE replays, Quench rounds each expert's final run to a multiple of 16 rows. This lets one, two, three or four SIMD groups perform the matrix arithmetic for that run. The other groups still participate in shared weight loading. The new schedule also lowers the dispatch grid bound using the number of possible full and partial runs. Shorter replays retain 32-row padding.

Measured median wall time for one complete layer-0 MoE stage on the M5 Max, including routing, packing, the shared expert and scatter. Each arm saw the same captured token activations. A single 4,096-row oMLX fixture supplied both consecutive 2,048-row calls in the first row.

| Incoming tokens | Work timed | Native 32-row padding | Native 16-row padding | Pinned oMLX |
| ---: | --- | ---: | ---: | ---: |
| 0 | Two 2,048-row calls | 7.133 ms | 6.819 ms | 6.945 ms |
| 0 | One 4,096-row call | 6.360 ms | 6.177 ms | 5.977 ms |
| 32,768 | One 2,048-row call | 3.474 ms | 3.345 ms | 3.405 ms |
| 63,488 | One 2,043-row call | 3.532 ms | 3.377 ms | 3.421 ms |

Each median uses six matched rounds at nominal thermals and zero new swapouts. Every output bit and selected expert set matched the fixture. For the single 4,096-row call, 16-row padding reduced scheduled rows from 37,376 to 34,784 and reduced native graph buffer allocation by 36 MiB. Going from a 2,048-row to a 4,096-row graph at 16-row padding increased native graph buffers from 643.1 to 816.3 MiB. These allocations include the layer's weights and scratch buffers. Full-request latency and footprint require separate measurements.

At offset 63,488 the tighter dispatch bound alone reduced the 32-row case to 3.490 ms. Holding that grid fixed at 511 candidate runs, 16-row rounding cut the padded rows from 19,584 to 17,840 and reduced stage time a further 3.2%.

Use the pinned benchmark environment above and the activation directory from a real 4,096-token prefill capture. The diagnostic reports each full timing block, output and route checks, and buffer allocation for each stage graph.

```sh
"$PY" tools/bench_expert_tiles.py "$MODEL" "$RUN" build/stage_device.dylib \
  build/stages.metallib expert-first.json --fixtures "$CAPTURE/chunks" --widths 2048 4096
"$PY" tools/bench_expert_tiles.py "$MODEL" "$RUN" build/stage_device.dylib \
  build/stages.metallib expert-32k.json --fixtures "$CAPTURE/chunks" --offset 32768 --widths 2048
"$PY" tools/bench_expert_tiles.py "$MODEL" "$RUN" build/stage_device.dylib \
  build/stages.metallib expert-tail.json --offset 63488 --widths 2043 --grid-control
```

## Connected DeltaNet parity and shared-input projections

On layer 20's first chunk, the original A and B gate projections differed from oMLX in two and seven BF16 elements. The recurrence propagated those differences to 102,205 output values, then seven tokens selected a different expert outside an exact tie. The native gates now use FP32 8-by-8 SIMD matrix products and preserve each 32-column projection's K partitions through the final BF16 rounding. The short Q8 hyper-connection also preserves the separate activation and quantized dot sums before applying each affine scale and bias. At all four measured offsets, the connected layer-20 replay passes every boundary tolerance with zero routing mismatches.

The QKV and Z projections consume the same input. A single Metal dispatch pairs 32 channels of each in a 64-channel tile. It writes both outputs directly and handles the extra QKV channels in full tiles. This path runs for 2,043- and 2,048-row chunks with matching Q8 layouts. Five alternating burst rounds on layer 0 gave the following median wall times across 40 kept samples per arm. All rounds stayed nominal, passed the output checks and recorded zero new swapouts.

| Incoming tokens | Separate QKV/Z | Shared-input QKV/Z | Pinned oMLX DeltaNet |
| ---: | ---: | ---: | ---: |
| 0 | 4.323 ms | 4.258 ms | 3.813 ms |
| 32,768 | 4.304 ms | 4.260 ms | 3.753 ms |
| 63,488 | 4.298 ms | 4.264 ms | 3.703 ms |

Both arms above used the same exact shared-memory gate kernel. A subsequent GPU-only comparison timed both layer-20 gate projections and their partition sums at the 32,768-token offset. Three implementations ran in all six orders. Each block kept the final 20 of 25 samples and required every BF16 gate value to match the reference. Median block times were 0.514 ms with threadgroup staging, 0.241 ms with 8-by-8 register tiles, and 0.152 ms with 16-by-16 register tiles. The 16-by-16 tile beat shared-memory staging in every order and is now the default. These isolated kernel timings varied with GPU clock state.

To trace a connected layer, supply the real multi-layer fixtures described above. The timing command always includes the separate-projection control.

```sh
"$PY" tools/trace_delta.py "$MODEL" "$RUN" build/stage_device.dylib \
  build/stages.metallib connected-delta.json --fixtures "$CAPTURE/chunks" \
  --layer 20 --offsets 0 32768 63488 65531 --connected
"$PY" tools/burst_stages.py "$MODEL" "$RUN" build/stage_device.dylib \
  build/stages.metallib paired-qkv-z.json --pair-qkv-z --stages linear_attn \
  --offsets 0 32768 63488 --rounds 5
```

## Connected sparse-attention layers

The four-row mask at 65,531 tokens uses the original key positions to partition the selected keys. Each partition rounds its value numerator to BF16 before the final reduction. Quench now follows that partitioning on the Max-class masked vector path. A separate regression compares the gated output with MLX on a random causal mask that changes with each query row. The Q8 prefill hyper-connection also preserves the reduction order of its four injection gates. One differing gate value used to propagate into five out-of-tolerance activation values on the layer-3 replay at 32K.

The [ordinary request measurements](prefill-request-timing.md) cover the full 64K prompt on pinned oMLX. The connected Metal replays start at captured layer boundaries. The final build passed all 16 connected layer cases, with five timed pairs per case. At the 32,768-token offset, layer 3 took 13.08 ms against 14.18 ms for oMLX and layer 39 took 13.05 ms against 14.06 ms. Layers 0 and 20 took 9.01 and 9.21 ms against 8.32 and 8.45 ms. All 20 isolated fixtures matched bit-for-bit in all 100 pairs.

## Full-backbone read-only mapping

Quench can map contiguous resident tensor ranges from an open shard into a read-only shared Metal buffer. Each tensor retains its exact offset within that range. The mapped buffers stay live through a GPU checksum over every byte. Pages remain file-backed, so the sampled process footprint excludes reclaimable mapped pages. The physical checkpoint still contains 21,011,529,242 resident backbone bytes.

On the 48 GiB M5 Max the original byte-checksum benchmark loaded all 2,467 tensors in **0.205 s median**, versus **0.729 s** for raw MLX. Each fresh process started with warm file data. Native/reference time ratios in the five alternating pairs were 0.119, 0.362, 0.239, 0.371 and 0.282. All checksums matched, thermals stayed nominal, pressure stayed normal and host swapouts stayed flat. The highest sampled process footprints were 0.16 GiB for Quench and 19.80 GiB for MLX. A preceding writable private mapping incurred 57,396 host swapouts and was discarded.

The fixed-token runner subsequently validated typed GPU reads on odd-offset tensors. Its inference loader qualified the loading route at 0.227 s median versus 0.731 s for raw MLX. [Generation loader measurements](fixed-token-generation.md#loading-the-original-shards) The 2,048-token prefill policy remains the fastest measured oMLX policy on this request. [Cold 64K measurements](prefill-request-timing.md) · [Acceptance thresholds](benchmarks.md#kernel-gate)

```sh
"$PY" tools/bench_loader.py pair "$MODEL" build/quench \
  build/stage_device.dylib build/stages.metallib --native-loader mmap > mapped-loader.json
```

## Fixed-token decode on the M5 Max

The native runner reuses encoded dispatches for repeated one-row recurrent layers. On the Japan prompt with 32 output IDs, three alternating-order comparisons gave median decode rates of 34.28 tokens/s with graph reconstruction and 50.91 tokens/s with reuse. Across the 31 post-first tokens, median process CPU time fell from 0.498 s to 0.215 s. Median measured GPU time was 0.372 s and 0.369 s, respectively. All three pairs produced identical IDs under nominal thermals with zero new host swapouts. Use `--rebuild-layers` (now an option of the Python test reference's driver only) for the reconstruction control.

Binding layer outputs directly to their next consumers removed 3,904 copies in the 32-token workload. It improved the paired decode rate by 4.5% at the median of five alternating-order pairs. Reported GPU time stayed between 0.360 s and 0.365 s in those ten arms. Compare against `--copy-boundaries` (now an option of the Python test reference's driver only). The two changes address distinct costs in command encoding and output copying. [Fixed-token generation and controls](fixed-token-generation.md)
