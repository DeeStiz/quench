# Archived reports

Dated measurements and decisions. You don't need them to use or change Quench: the [guides](../README.md) say how it works now, and [experiments](../experiments.md) lists every idea tried, kept or dropped. Look here for the evidence behind a line in either. A report describes the build it measured, so don't quote its numbers as current.

## Qwen4 engine and service

| Report | From | What it covers |
| --- | --- | --- |
| [engine-audit.md](engine-audit.md) | December 13–14 | 65,536-token tool call against oMLX, draft methods, copy length, model switching, precision, prefill profile, framework choices |
| [adapter-qualification.md](adapter-qualification.md) | December 11–13 | Kernel and latency trials on every adapter of the time: narrow projections, sparse index selection, packed Qwen3.5 weights, engine switching, ACE-Music timings |
| [dflash-performance.md](dflash-performance.md) | December 11 | First native DFlash2 draft: draft cache, sampled verification, 65,536-token tool call |
| [qwen4-sparse-trials.md](qwen4-sparse-trials.md) | December 13 | Sparse attention and prefix reuse ideas from mlx-serve |
| [qwen4-verification.md](qwen4-verification.md) | December 13 | Why verifying several rows disagreed with one row at a time, and the fix |
| [m5-small-rows.md](m5-small-rows.md) | December 12 | Two small-row ideas from TensorFold |
| [qwen4-history.md](qwen4-history.md) | December 9–11 | The results behind the first Qwen4 defaults |
| [draft-vocabulary.md](draft-vocabulary.md) | December 8 | MTP head limited to the first token IDs |
| [experimental-verifier.md](experimental-verifier.md) | December 8 | First batched MTP verifier |
| [baseline.md](baseline.md) | December 8–9 | Fixed-token speed against oMLX 0.8.6rc1 |
| [prefill-request-timing.md](prefill-request-timing.md) | December 7 | oMLX's timeline for a cold 64K tool call |
| [status-2026-12.md](status-2026-12.md) | December 22 | The status page before it was shortened, with its change log for December 17–21 |

## Early stage gates

The first kernels against pinned oMLX, stage by stage, before the C engine existed. [Early stage gates](../experiments.md#early-stage-gates) gives the order of decisions.

| Report | From | What it covers |
| --- | --- | --- |
| [kernel-gate-run.md](kernel-gate-run.md) | December 7 | Router projection alone |
| [four-stage-gate.md](four-stage-gate.md) | December 7 | First comparison of all four stages |
| [delta-sparse-gate.md](delta-sparse-gate.md) | December 7 | DeltaNet parity and sparse attention timings |
| [step2-parity.md](step2-parity.md) | December 7 | All 20 cases within tolerance |
| [step2-handoff.md](step2-handoff.md) | December 7 | Repeat from a clean checkout, and how to reproduce it |
| [back-to-back.md](back-to-back.md) | December 7 | Stages timed without idle gaps |
| [submission-overhead.md](submission-overhead.md) | December 7 | One reused command buffer |
| [hazard-barriers.md](hazard-barriers.md) | December 7 | Barriers only where a dispatch depends on another |
| [chained-layers.md](chained-layers.md) | December 7 | One command buffer per layer |
| [dense-attention.md](dense-attention.md) | December 7 | Dense attention on the first chunk |
| [fused-index-scoring.md](fused-index-scoring.md) | December 7 | Index heads summed inside the scoring tiles |
| [projection-row-reuse.md](projection-row-reuse.md) | December 7 | Row reuse in the projection kernel, later replaced |
| [staged-projection.md](staged-projection.md) | December 7 | The projection kernel that replaced it |
| [speed-experiments.md](speed-experiments.md) | December 7–8 | Append-only attention cache and mapped weights |
| [attention-replay.md](attention-replay.md) | December 8 | Replaying recorded layers in the Python runner |
| [decode-profile.md](decode-profile.md) | December 8 | Where a decode token's time went in the Python runner |

## Old pull request numbers

Quench was published on December 21, 2026, and pull requests started again at #1. A bare number up to #319 in these reports is from before that. Its merge commit is in the public history:

```sh
git log --oneline --grep="Merge pull request #179 from"
```

If that finds two commits, the report means the older one.
