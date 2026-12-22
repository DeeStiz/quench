# Qwen4 small-row experiments, December 12

On the 48 GiB M5 Max we tested two ideas from [TensorFold #7617](https://github.com/ashhart/TensorFold/pull/7617) against Quench at `dce9a30`. All kernels here use Quench's affine layouts. TensorFold's TFP6 speed ratios do not predict oQ4 performance.

These pairs compare dispatch choices within each mode. For agreement with plain decoding use the later [verification sweep](qwen4-verification.md). The [subsequent Q4 and Q8 trials](engine-audit.md#q4-expert-and-q8-projection-alternatives) kept the existing verification kernels.

## Two-row verification

The two-row verifier used to launch one grid with the two rows along Y. It read the weights independently for each row. Now two adjacent outputs per SIMD group share activation loads and both input rows share the same packed weights. We reuse the existing specialization for four through eight rows, with N = 2. This matters for batched depth-one MTP and sometimes for the tail of a longer generation. A full DFlash2 verification normally has more rows.

The first experiment changed only two-row dispatch. Median decode IDs/s from three alternating fresh-process pairs on the [original checkpoint](../swift-qwen4.md), excluding setup and prefill, were 155.05 → 188.17 on merge sort and 157.91 → 191.52 on divisibility. All six pairs improved and all 128 IDs per run matched the baseline of the same mode. Both depth-one builds differ from plain on divisibility at zero-based index 99. Peak reported footprint stayed below 640 MiB excluding most mapped weights. Thermal state 0 throughout. The first baseline saw 237,572 host swapouts. The other two coding baselines reached 155.05 and 155.15.

To repeat, render the code and reason prompts in `tools/adapter_bench.py` using `build/chat_cli`. Feed each JSON ID array to fresh baseline and candidate generators, reversing order in round two. Run in an [exclusive window](../../AGENTS.md).

```sh
MODEL="$HOME/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"
build/quench-generate "$MODEL" --ids-stdin --tokens 128 --chunk 2048 --kv-cache nvfp4 \
  --mtp 1 --experimental-batch-verify --experimental-draft-vocab 32768
```

## Expert activations

A prototype staged the routed gate/up input once per threadgroup in 512 bfloat4 values. Plain coding went from 128.09 to 127.86 IDs/s and reasoning from 126.89 to 127.52 using the same three-pair design. All IDs matched. We kept the direct loads.

## Projection sweep

Run `python3.15 tools/bench_matvec.py "$MODEL" --reps 30 --inputs 1` and repeat with `--inputs 2` in the same exclusive window using the reference dependencies. The benchmark tries 32, 64 and 128 threads, checks every output word for each mapped layer and reports the fastest exact candidate per family. The production dispatch uses fixed choices so startup and model switches pay no tuning cost.

## Concurrent clients

Start an isolated server with the original model, NVFP4 KV, DFlash2, `--no-reuse --port 18296`. Run `python3.15 tools/bench_concurrent.py "${MODEL##*/}" --port 18296`. The test compares full returned messages, finish reasons and completion counts for four simultaneous clients against solo runs. Times include queueing and prefill.

The server still serializes generation. Verification rows share one history, position, recurrent state and KV cache. Treating unrelated clients as verification rows would mix their histories. Parallel decoding would need per-request state and independent stop, cancellation, sampling and rollback handling, plus shared weight access within one GPU engine. The Metal command slots are process-global.

All four concurrent replies matched. With 128 generated IDs per request, client times in completion order were 0.62, 1.26, 1.91 and 2.36 s. That is 216.6 aggregate IDs/s including HTTP and prompt time. The solo requests summed to 2.62 s. A single round with fixed ordering cannot establish a concurrency speedup.

## Split Q8 and combined results

One thread computes each eight-weight term, then the first SIMD group adds the partials in the original lane order. We select this kernel for one input row at K = 2048 or 4096 with at least 2048 outputs. The smaller shared down projection at K = 512 regressed in isolation, from 0.108 to 0.148 ms. It stays on its existing path.

All 91 candidate configurations across seven mapped families matched every reference word in the final 20-repetition sweep. Across 30 DeltaNet layers, one-row QKV went from 1.003 to 0.961 ms and Z from 0.551 to 0.511 ms. Two-row QKV fell from 1.905 to 1.023 ms with 64 threads. These isolated timings include barriers between layers.

Same generator protocol as above. Plain uses `--mtp 0`. DFlash2 uses `--dflash "$HOME/models/Qwen4-35B-A3B-Dflash2" --copy-drafts 8` at the default width. Both generators load the same candidate Metal library so the comparison isolates dispatch. Each row compares 128 output IDs and draft statistics within mode.

| Mode | Merge sort, baseline → candidate | Divisibility, baseline → candidate |
| --- | ---: | ---: |
| Plain | 127.26 → 129.14 | 127.27 → 128.77 |
| DFlash2 | 293.23 → 296.02 | 316.88 → 319.10 |

All six plain pairs improved. The first baseline in each workload ran slower. The DFlash2 differences are small and one pair regressed. These trials do not establish a DFlash2 gain. Thermal state stayed at 0, with no host swapouts during these pairs. Reported peak footprint was under 655 MiB. See [the earlier width comparison](../swift-qwen4.md#greedy-verification) for differences between default DFlash2 and plain.

On isolated servers the [ten strict-format tasks](../swift-qwen4.md) passed 10/10 in 13.12 s on original DFlash2 and 10/10 in 18.09 s on Swift capped at four rows. Each model ran once, greedy, low effort, seed 117. The pinned 65,536-token request returned the correct Cedar inventory call on both. Cold / exact-retry first tool deltas were 13.746 / 0.156 s and 14.954 / 0.146 s respectively. Neither met 12 s cold. No paired server baseline was measured.

A final repeat of depth-one MTP with both changes enabled won six of six pairs. Coding went from 154.98 to 187.24 IDs/s and divisibility from 153.61 to 192.23. Each set of six runs had identical IDs and draft statistics. Thermal state was 1, peak reported footprint below 635 MiB and no host swapouts during those pairs. Depth one remains opt-in.
