# Append-only attention and packed-weight experiments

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
