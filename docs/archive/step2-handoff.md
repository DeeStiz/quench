# Step 2 handoff

[Early stage gates](../experiments.md#early-stage-gates) trace how loading qualified despite the compute timings. [Integrated verification](engine-audit.md#integrated-verification) repeated stage accuracy on later builds without reopening the loader decision.

Since this handoff, the native engine (`build/quench-generate`) runs the qualified backbone and optional MTP head in C and Metal; see [current status](../current-status.md). The generation loader passed five warm-file-cache pairs with byte-safe packed-weight reads and aligned storage for typed operands. The earlier Step 2 reports below preserve the measurements that led to implementation. [Current fixed-token results and commands](../fixed-token-generation.md) · [Original loading gate](speed-experiments.md#full-backbone-read-only-mapping)

## Earlier Step 2 run

On December 7, 2026 the M5 Max reproduced the passing oQ4 kernel gate from a fresh build of `607cbe7`. All 20 stage/offset cases passed in both full runs. The native median was slower than pinned oMLX in 19 of 20 cases in each run. At that point neither performance route had qualified. [Step 2 decision rules](../benchmarks.md#kernel-gate)

## What passed

The reference is oMLX `v0.8.6rc1` at `9f86abb`, MLX 0.32.5, on the seven-shard oQ4 checkpoint. The gate covers routed MoE including scatter, Gated DeltaNet, sparse attention and both hyper-connections. It replays layer 0 or 3 at incoming offsets 0, 32,768, 63,488 and 65,531. Those checkpoints add 2,048, 2,048, 2,043 and 4 query rows respectively.

- **Numerical replay.** Each case had a warmup and five alternating-order timed pairs, for 100 timed pairs. Eighteen cases matched bit-for-bit. In the four-row tail, 3,169 sparse attention output values and two MLP hyper-connection values differed within the frozen floating-point tolerance, `2^-10 + 2^-7 × abs(reference)`. All outgoing cache fields matched bit-for-bit.
- **Build and regression tests.** The clean build passed the C bit-operations suite, five checkpoint-inspection tests, four timing tests and five Metal stage regression tests. The full replay ran on AC with nominal thermals, normal memory pressure, zero new host swapouts and a 4.95 GiB peak sampled process footprint. That footprint is for the stage harness.
- **Earlier failures.** The initial full comparison exceeded tolerance in 19 cases. Subsequent traces located DeltaNet’s first mismatch and the BF16 arithmetic and reduction order needed by the router, hyper-connections and attention. The first numerically passing sparse implementation took 79.48 ms at 32K. Register tiling brought that to 10.54 ms in the engineering run. [Initial comparison](four-stage-gate.md) · [DeltaNet and sparse traces](delta-sparse-gate.md) · [MoE, hyper-connection and attention fixes](step2-parity.md)

Median synchronized stage times at 32,768 incoming tokens, in milliseconds. The two columns for each engine are separate full runs on the same Mac.

| Stage | Native, engineering | Native, repeat | oMLX, engineering | oMLX, repeat |
| --- | ---: | ---: | ---: | ---: |
| Routed MoE | 8.67 | 8.68 | 3.57 | 3.81 |
| Gated DeltaNet | 11.21 | 11.18 | 3.87 | 3.89 |
| Sparse attention | 10.54 | 10.71 | 9.97 | 10.02 |
| Attention hyper-connection | 7.01 | 4.78 | 2.42 | 1.75 |
| MLP hyper-connection | 6.02 | 5.61 | 2.09 | 2.53 |

## First experiment for Fable (done)

> Done: the row-reuse change and then the staged projection kernels replaced this path ([projection row reuse](projection-row-reuse.md), [staged projection](staged-projection.md)).

Start with `affine_projection` in [packed.metal](../../src/packed.metal). At 32K the DeltaNet QKV projection alone took 4.68 ms versus 1.14 ms for its recurrent scan. The three routed expert projections each took 2.20–2.31 ms versus 0.18 ms for scatter. Try a tile shape that reuses unpacked weights across more rows in the DeltaNet projection. Compare that one change on the same inputs before extending it to expert routing. The graph builder selects the dispatch geometry and preserves the serving path’s BF16 rounding points. [Native stage graph](../../tests/reference/native_stages.py) · [Boundary trace](../../tools/trace_remaining.py)

The four-second resident graph probes reported 96–98% device-wide GPU activity and 0.05–0.06 process CPU cores for MoE and DeltaNet. The matrix operations use the M5 GPU’s Neural Accelerators. The separate Neural Engine has no execution path here. GPU activity alone cannot distinguish bandwidth stalls, unused matrix capacity or repeated unpacking. The existing probe records individual dispatch times. GPU counters would help distinguish those explanations. [Hardware profile and measurement limits](step2-parity.md#hardware-utilization)

**Step 3 qualification.** The typed GPU-ready loader met the 80% threshold on the same resident backbone bytes in all five pairs. The fixed-token runner now measures native generation and process footprint. The separate 12.0 s prefill route requires timing a full native 64K tool request. The engine can now prefill 65,536 positions in C in 2,048-row chunks, but that request has not been timed. [Loader and generation evidence](../fixed-token-generation.md) · [Pinned 64K request](prefill-request-timing.md)

## Reproduce the archived Step 2 environment

The commands below reproduce the archived December 7 M5 Max environment. For current isolation, build routing and service restoration follow the [working guide](../../AGENTS.md). Do not combine the historical isolation helper with the current wrapper.

Run from the repo root in zsh. Set `ARCHIVE` to the external Step 2 archive directory outside this repository (holding the frozen activations, pinned wheel and historical isolation helper). The historical Python environment directory is named `0.8.5`. Extracting the archived wheel and setting `PYTHONPATH` selects the pinned reference for this test.

```zsh
ARCHIVE="${ARCHIVE:?set ARCHIVE to the external Step 2 archive directory}"
RUN="$ARCHIVE/step0/omlx-9f86abb"
MODEL="$HOME/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"
PY="$HOME/.local/share/omlx-python315/0.8.5/bin/python"
ISOLATE="$ARCHIVE/step2/20261207T192529Z-delta-tail/isolate.py"
PINNED=$(mktemp -d "${TMPDIR:-/tmp}/qwen4-pinned.XXXXXXXX")
"$PY" -m zipfile -e "$RUN/wheels/omlx-0.8.6rc1-cp315-cp315-macosx_27_0_arm64.whl" "$PINNED"
export PYTHONPATH="$PINNED" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
```

Build and run the regressions. Repeat this command after editing the kernel so the recorder archives the freshly compiled binary.

```zsh
compiler=(/private/var/run/com.apple.security.cryptexd/mnt/*MetalToolchain*/Metal.xctoolchain/usr/bin/metal(N))
"$PY" -c 'import sys; assert sys.version_info[:2]==(3,15) and sys._jit.is_available() and sys._jit.is_enabled()'
make test stage-test PYTHON="$PY" METALC="${compiler[1]:-xcrun -sdk macosx metal}"
```

With local inference consumers paused, run this focused comparison while iterating, then the full gate. The wrapper waits for idle service, unloads the original model and restores it afterward. Give each candidate a descriptive label. The recorder allocates a new directory on every invocation, even if the label repeats.

```zsh
"$PY" -u "$ISOLATE" "$PINNED" "$PY" -u tools/record_run.py "$ARCHIVE/step2" gate projection-32k "$MODEL" "$RUN" --offsets 32768 --stages linear_attn mlp --trials 5
"$PY" -u "$ISOLATE" "$PINNED" "$PY" -u tools/record_run.py "$ARCHIVE/step2" gate projection-full "$MODEL" "$RUN"
```

Check `outcome.json` for completion, then `full_fixture_coverage`, `parity_passed` and `gate_status` in `results.json`. A focused replay covers only its named cases. Retain failed and slower candidates. Regenerate the two repo histories from the complete local archive after each benchmark session. Runs recorded before the December 21, 2026 history rewrite name commits that are no longer public, so set `COMMIT_MAP` to a file with the old and new commit on each line. The export stops if it finds a Quench commit outside the checked-out history.

```zsh
"$PY" tools/benchmark_history.py "$ARCHIVE" --commit-map "$COMMIT_MAP" > benchmarks/speed-history.csv
"$PY" tools/benchmark_history.py "$ARCHIVE" --commit-map "$COMMIT_MAP" --samples > benchmarks/trials.csv
```

## Evidence to carry forward

- Engineering baseline under `$ARCHIVE/step2/20261207T201341Z-register-full-odqmpk9x`. [All offsets and hardware measurements](step2-parity.md)
- Clean-checkout repeat under `$ARCHIVE/step2/20261207T203621Z-handoff-replay-5mq3k2st`. Its `results.json` SHA-256 is `a2b966b737e61d5950aca5061caab7b849b6e352efdff50ef8bd20d6ee0ca6e2`. The directory includes the run log, per-pair records, sources, binaries, checksums, regression output and service-restoration log.
- The tracked histories include actual server latency and throughput where measured, plus separately labeled stage timings. Compare the same workload, unit and backend. [Run summaries](../../benchmarks/speed-history.csv) · [Individual trials](../../benchmarks/trials.csv)
