# DeltaNet parity and sparse-attention timings

> [Historical measurements](../experiments.md#early-stage-gates). The Python runner moved to [the test oracle](../../tests/reference/). Use [native generation](../fixed-token-generation.md) for current commands.

The [subsequent full gate](step2-parity.md) records how the remaining numerical failures were fixed.

**Earlier decision.** Seven of 20 stage/offset cases passed the frozen oQ4 numerical gate, up from one in the [first full run](four-stage-gate.md). All four DeltaNet cases now reproduce every output and outgoing cache byte. Sparse attention passes two cases. The routed MoE still fails all four, the attention hyper-connection passes one, and the MLP hyper-connection fails all four. Both Step 2 routes require all four stages to pass. [Decision criteria](../benchmarks.md#kernel-gate)

## First DeltaNet divergence

At 32,768 incoming tokens the four input projections agreed exactly. The convolution's SiLU first differed at **6,020,182 of 16,777,216 elements**, all inside tolerance. The first tolerance failures were 2,434 normalized key elements. The final projection had 576,657 failures and the recurrent state had 307. The native sigmoid rounded at different points from the BF16 operations in pinned oMLX. Preserving its sign-dependent sigmoid, BF16 softplus and L2 normalization eliminated every difference through the recurrence inputs. The output projection still had 36 failures until the FP32 state update and readout used the same order of partial sums as the pinned prefill kernel.

The four-row tail took a different path. Its first differences were three QKV and two output-gate input projection elements, all within tolerance. Matching the eight-lane affine-group reduction and the short recurrence's four-element partial sums eliminated them. The final trace reproduced all 15 checked arrays at each offset, including both outgoing cache arrays. The instrumented oMLX stage reproduced the saved fixture on each trace. This trace reruns graph prefixes to inspect intermediate buffers. Its wall time is excluded from speed comparisons.

## Sparse attention

The initial native profile measured 23.55 ms for the attention operation alone at 32,768 tokens of history. Grouping adjacent queries helped the dense prefix. Sharing a union of their selected blocks at long history added work when they attended to different tokens. The retained implementation uses 32-head tensor tiles for the dense prefix and streams each selected four-token block for sparse rows. Wide projections reuse weights expanded once per dispatch. Expanding weights, selecting blocks, extending caches and combining partial outputs are all timed. Matching BF16 sigmoid rounding and rotary frequency arithmetic brought all four KV/index cache fields within tolerance at every offset.

| Incoming tokens | New rows | Previous native ms | Revised native ms | Paired oMLX ms | Revised output elements outside tolerance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,048 | 18.98 | 7.90 | 4.32 | 756 |
| 32,768 | 2,048 | 35.79 | 30.47 | 10.15 | 0 |
| 63,488 | 2,043 | 37.96 | 34.23 | 17.21 | 96 |
| 65,531 | 4 | 5.44 | 5.45 | 5.71 | 0 |

Each timing is the median of five paired, synchronized calls. The first three shapes took 58.4%, 14.9% and 9.8% less native time than in the original full run. The four-row result moved by 0.01 ms. On the revised profile, the attention operation alone still took 22.84 ms at 32K history. The revised DeltaNet medians at the same four offsets were 11.50, 11.68, 11.83 and 1.74 ms. At the tail its previous median was 1.09 ms. The change establishes a correctness improvement there, alongside a slower measured median.

## Gate evidence

The completed run on the 48 GiB M5 Max used pinned oMLX `9f86abb63f5c23066933cc9a96e0f35e4b3c40c7`, the original fixture bundle, and the original tolerance. Each arm received one warmup and five alternating timed calls per case. All 120 oMLX invocations reproduced the captured outputs. All 100 timed pairs ran on AC at nominal thermal readings with normal memory pressure, zero new host swapouts and a maximum sampled process footprint of 5.20 GiB. An earlier attempt observed swapouts and retains its partial trial journal in the archive. Only the completed run supplies the table above. Native end-to-end generation speed and 64K time to first tool delta remain unmeasured.

The accepted local run is `step2/20261207T193052Z-delta-sparse-full-0x9g_249`. Its report SHA-256 is `b19a7386a1b5018e981cf70d0b3a3f480ff92b0b0c12c95f745e49b7149ce9dc`. The archive also holds the baseline, intermediate traces, alternative sparse kernels, per-operation profiles and interrupted attempts. [Timing history](../../benchmarks/speed-history.csv) · [Individual completed trials](../../benchmarks/trials.csv)

## Recording future runs

The [handoff runbook](step2-handoff.md#reproduce-the-archived-step-2-environment) gives the archive variables, wheel setup and historical service isolation for that build.

Use the pinned Python environment, unpacked wheel and isolated service setup from the [reference run](kernel-gate-run.md#reproduce-the-run). Set `ARCHIVE` to the persistent project archive, `RUN` to the verified fixture directory, and `MODEL` to the checkpoint. The recorder creates a unique UTC directory, stores the source and binaries it executes, records hashes and settings, and retains the log and partial results on failure. A completed numerical failure writes a report and returns status 1.

```sh
make stage-test PYTHON="$PYTHON"
"$PYTHON" tools/record_run.py "$ARCHIVE/step2" gate candidate "$MODEL" "$RUN"
"$PYTHON" tools/record_run.py "$ARCHIVE/step2" delta intermediate-trace "$MODEL" "$RUN" --offsets 0 32768 63488 65531
"$PYTHON" tools/record_run.py "$ARCHIVE/step2" sparse dispatch-profile "$MODEL" "$RUN" --offsets 32768
```

To record a real serving benchmark, start the intended server with an empty prefix cache and the frozen workload settings. Supply the actual backend, engine revision and checkpoint. The client archives cold and warm responses after checking the tool call and prefix reuse. The CSV exports distinguish end-to-end server metrics from isolated stage latency and include the workload identity, correctness and raw report digest. Keep earlier runs under the archive root when regenerating the history. Runs recorded before the December 21, 2026 history rewrite name commits that are no longer public, so set `COMMIT_MAP` to a file with the old and new commit on each line. The export stops if it finds a Quench commit outside the checked-out history.

```sh
"$PYTHON" tools/measure_tool.py "$RUN/64k-request.json" --archive "$ARCHIVE/serving" \
  --backend omlx --revision "$ENGINE_COMMIT" --checkpoint "$MODEL_ID" \
  --port "$PORT" --key-file "$KEY_FILE"
"$PYTHON" tools/benchmark_history.py "$ARCHIVE" --commit-map "$COMMIT_MAP" > benchmarks/speed-history.csv
"$PYTHON" tools/benchmark_history.py "$ARCHIVE" --commit-map "$COMMIT_MAP" --samples > benchmarks/trials.csv
```
