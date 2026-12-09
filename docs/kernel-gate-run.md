# Qwen4 oQ4 kernel gate on December 7, 2026

> Historical report: the measurements, paths and open items below describe this work when it was done, not the current implementation. The Python runner it refers to (`tools/native_*.py`) is now the test oracle in `tests/reference/`; `tools/native_generate.py` is `tests/reference/reference_generate.py`. See [current status](current-status.md).

**Initial router-only run.** The Metal 4 router projection passes numerical replay. Across the original run and two repeat runs, MLX finished sooner in 59 of 60 synchronized dispatch pairs on the long-prompt fixtures. The subsequent [four-stage comparison](four-stage-gate.md) covers the routed experts and scatter, Gated DeltaNet, sparse attention, and both hyper-connections. Neither the 12.0-second prefill route nor the GPU-ready loader route has a qualifying native result. [Current full-gate decision](step2-parity.md) · [Decision criteria](benchmarks.md#kernel-gate)

## Pinned server timings

The test ran on the 48 GiB M5 Max with macOS 27.2.1. The reference was oMLX `v0.8.6rc1` at `9f86abb63f5c23066933cc9a96e0f35e4b3c40c7`, MLX 0.32.5, and Python 3.15.2 with JIT enabled. The wheel was built from that commit with its five native extensions enabled. Building it required overriding the upstream Python metadata limit of <3.14. The archive includes the exact wheel and its SHA-256.

Each trial started a separate server with an empty prefix cache, warmed the loaded model on a different short prompt, then sent the same 65,536-token request twice. The local client timed the first streamed tool-call delta and checked the assembled name and arguments. All ten responses called `lookup_inventory({"station":"Cedar"})` with no visible prose. Cold requests reused zero tokens. Warm requests reused 65,531.

| First correct tool delta | Trial 1 | Trial 2 | Trial 3 | Trial 4 | Trial 5 | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold prefix (s) | 14.862 | 38.945 | 33.039 | 32.203 | 32.204 | 32.204 |
| Warm prefix (s) | 1.263 | 1.223 | 1.477 | 1.436 | 1.219 | 1.263 |

The server used one request slot, MTP, BF16 activations, 16-bit KV, SSD-backed PLE, a 28 GiB process guard, and an 8 GiB process-local MLX wired limit. The default-wiring attempt triggered a macOS pressure warning while loading. The accepted runs stayed at normal pressure with no new host swapouts at the 0.5-second sampling cadence. Thermal state was unrecorded in the five trials. The fastest cold trial would need 2.862 s of savings to reach 12.0 s, and the median would need 20.204 s. Use contemporaneous alternating pairs under the thermal protocol for a decision. The spread precludes attributing the difference from December 6 to the new oMLX build. A separate check with the committed timing client measured 13.877 s cold and 1.159 s warm. It returned the same tool call, with nominal thermal state, normal pressure, and zero new swapouts. Even this faster cold sample needs 1.877 s of savings.

## Activation and stage evidence

Four fixed prompts of 30, 31, 51, and 211 tokens each produced 1,260 arrays across all 40 layers with MTP disabled. The capture and control evaluated the same lazy-loaded weights one layer at a time. Full logits matched exactly in each case. The recorded forward times include layer synchronization and the capture pass includes fixture writes.

On the serving path with MTP enabled, a separate cold run recorded 31 contiguous chunks of 2,048 tokens followed by 2,043, 4, and 1 token. At four positions it saved complete stage inputs and outputs from layer 0 (MoE, Gated DeltaNet, and both hyper-connections) and layer 3 (sparse attention). The attention inputs include BF16 keys and values and the sparse index history. At offset 65,531 the saved keys have shape `[1, 2, 65531, 256]`. The independent profiling pass saved all 65,536 prompt IDs. Both instrumented cold runs returned the same verified tool call as the uninstrumented server. This checks the long-run response at the tool boundary. Full-logit equality was checked on the four short prompts.

| Prompt offset | Rows | Layer 0 routed + shared MoE (ms) | Layer 0 Gated DeltaNet (ms) | Layer 3 sparse attention (ms) | Layer 0 attention / MLP hyper-connections (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,048 | 48.44 | 15.56 | 4.72 | 9.03 / 5.26 |
| 32,768 | 2,048 | 4.06 | 6.73 | 32.30 | 1.71 / 1.72 |
| 63,488 | 2,043 | 6.09 | 7.38 | 31.12 | 2.10 / 1.89 |
| 65,531 | 4 | 0.55 | 0.83 | 26.20 | 0.43 / 0.30 |

These are single synchronized observations of the named layers. The timer materialized incoming values first and ended after the output and updated cache were evaluated. Fences change the normal scheduling and include host dispatch. Summing these observations across layers would give an unsupported projection of request latency.

The standalone reference replay reconstructed the stages from the saved tensors, checkpoint weights, and incoming cache state. It checked 20 stage/position combinations after one warmup and each of five timed calls, including every returned tensor and outgoing cache array. All 60 array fields matched the captured bytes on every invocation. At 32,768 tokens of incoming history, standalone median dispatch and completion took 3.600 ms for MoE, 3.812 ms for DeltaNet, 9.473 ms for sparse attention, and 0.757 / 0.794 ms for the two hyper-connections. The standalone sparse-attention cache is reconstructed before each call. Its dispatch costs differ from the live server. A separate short-prompt recapture also reproduced all 1,260 array payloads exactly.

## Native replay

The probe computes `X @ W.T` for the BF16 `[256, 2048]` router weight using an MPP tensor operation. It pads only the final input tile and compares every logical row. The independent CPU calculation uses FP32 accumulation and rounds its result to BF16. The per-score tolerance was fixed before native measurements at `abs(error) <= 2^-10 + 2^-7 * abs(reference)`.

All 4,880,128 scores in 164 comparisons met the tolerance across the native, MLX and CPU checks. On the short prompts the 12,920 token-layer rows reproduced all eight recorded expert IDs as sets. The long-prompt comparison covers the captured router scores. The native probe ends before expert selection and dispatch.

| Layer 0 prompt offset | Rows | MLX dispatch + completion (ms) | Metal 4 dispatch + completion (ms) | Metal GPU interval (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2,048 | 0.696 | 1.001 | 0.660 |
| 32,768 | 2,048 | 0.729 | 0.996 | 0.659 |
| 63,488 | 2,043 | 0.416 | 0.942 | 0.657 |
| 65,531 | 4 | 0.193 | 0.371 | 0.124 |

Each cell is the median of five alternating pairs after one warmup per backend. Weights and inputs were already resident. Both dispatch timers include submission and synchronization, with the native timer including command-buffer and encoder setup. The separate GPU interval comes from Metal command feedback. Two repeat runs with the rebuilt binary passed the same numerical checks. The native implementation finished ahead of MLX in one of their 40 long-prompt pairs. Thermal state remained nominal throughout both repeat runs.

## Reproduce the run

The local evidence bundle is `step0/omlx-9f86abb` in the December 7 project archive. It contains the frozen request, settings, input manifest, pinned wheel, raw activations, stage timings, per-trial router results, and file hashes. The original bundle's `sha256.json` digest is `7ba0f98ca43376b379352b26f9218704580f054e0f048b46fd4eed51b550e2d0`. The sibling bundle `omlx-9f86abb-verification` contains the repeated dispatches, byte comparisons, client responses, and thermal and pressure samples. Keep checkpoint-derived fixtures outside Git.

Use the pinned Python environment with the archived wheel unpacked first on `PYTHONPATH`, and set `HF_HUB_OFFLINE=1`. Set `MODEL` to the local checkpoint, `RUN` to the bundle, `WHEEL` to its .whl, and `OUT` to a new scratch directory. Stop competing model processes and monitor host pressure and swapouts throughout the run.

```sh
make router-probe
python3.15 tools/router_replay.py "$MODEL" "$RUN/inputs.json" "$RUN/short" \
  build/router_gate build/router.metallib "$OUT/router-result.json" --chunks "$RUN/chunks"
python3.15 tools/stage_replay.py "$MODEL" "$RUN/inputs.json" "$WHEEL" "$RUN/chunks" "$OUT/stage-result.json"
python3.15 tools/capture_activations.py "$MODEL" "$RUN/inputs.json" "$OUT/short" "$WHEEL"
```

If Xcode supplies Metal as a separate component, set `METALC` to the compiler under the toolchain search path from `xcodebuild -showComponent MetalToolchain`, for example `make router-probe METALC="$METAL_ROOT/Metal.xctoolchain/usr/bin/metal"`.

To repeat the server measurements, create a fresh oMLX base directory for each cold/warm pair. Apply the archived benchmark and per-model settings, give it a new SSD cache directory, the checkpoint's model directory, and a private local API key. Warm the model on a separate short prompt first. Use the same frozen request for both calls. Run the client in a second terminal.

```sh
python3.15 tools/reference_server.py --wheel "$WHEEL" -- serve --headless \
  --host 127.0.0.1 --port 12476 --base-path "$BASE" --model-dir "$MODELS" --memory-guard-gb 28
python3.15 tools/measure_tool.py "$RUN/64k-request.json" "$OUT/timings.jsonl" \
  --port 12476 --key-file "$KEY_FILE"
```

For separate instrumented passes, supply `--activations "$OUT/chunks"` or `--stage-times "$OUT/profile"` before `-- serve`. Each trace expects one cold 64K prompt after the short warmup. Use the uninstrumented server for client latency.
