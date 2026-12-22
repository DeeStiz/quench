# Qwen4 oQ4 native stage results

For the sequence from one passing case through 20/20 and loader qualification see [early stage gates](../experiments.md#early-stage-gates).

This was the first full comparison. The [parity fixes](step2-parity.md) and [clean-checkout repeat](step2-handoff.md) record the subsequent results.

**Initial decision.** The native implementation exceeded the frozen numerical tolerance in 19 of 20 stage/offset cases. Pinned oMLX returned the captured bytes for every field on all 120 invocations, including warmups. Native median dispatch and completion took longer in every case. Neither Step 2 route qualifies. [Gate criteria](../benchmarks.md#kernel-gate)

## What ran

The 48 GiB M5 Max ran oMLX `v0.8.6rc1` at `9f86abb63f5c23066933cc9a96e0f35e4b3c40c7` and the native Metal 4 implementation on the same saved oQ4 text-prefill boundaries. The native graph ran these operations on the GPU.

- **Routed MoE, layer 0.** Compute router scores, select and normalize eight experts, group and gather tokens, run packed expert gate/up/down projections, compute the gated shared expert, and scatter and combine the results in token order.
- **Gated DeltaNet, layer 0.** Project inputs, apply causal depthwise convolution, update convolution history, normalize queries and keys, update the FP32 recurrent state, gate the normalized output, and project it back to the model width.
- **Sparse attention, layer 3.** Apply per-head normalization and partial rotary embeddings, extend the KV and index history, score pooled four-token blocks, select up to 512 causally eligible blocks per query, attend to those blocks and the partial tail, then gate and project the output.
- **Attention and MLP hyper-connections, layer 0.** Apply the incoming residual write when present, normalize four streams, run the low-rank projections and compute the mixed output, residual streams, and injection weights for both sets of parameters.

Each pair starts from the same saved activations and incoming state. Each stage has one warmup per arm and five timed pairs with alternating order. Timings cover host dispatch through GPU completion with weights resident. Input loading, graph preparation, output comparisons, and state reconstruction precede or follow the timed dispatch. Stage timings apply to the indicated layer and chunk only. [Checkpoint and fixture provenance](kernel-gate-run.md#pinned-server-timings)

## Matched timings and parity

The four incoming token offsets correspond to 2,048, 2,048, 2,043 and 4 new rows. Timings are medians in milliseconds with the five-trial minimum and maximum in parentheses. The last column counts elements outside tolerance across **all outputs and outgoing cache fields** in one invocation. Counts were identical on all five measured repetitions. Floating-point comparisons use `abs(native − reference) <= 2^-10 + 2^-7 × abs(reference)`. Integer positions, shapes, and cache metadata must match exactly.

| Stage | Incoming tokens | oMLX ms (range) | Native ms (range) | Elements outside tolerance |
| --- | ---: | ---: | ---: | ---: |
| Routed MoE with scatter | 0 | 4.28 (3.99–4.85) | 9.73 (9.59–9.78) | 7,910 |
| Routed MoE with scatter | 32,768 | 3.87 (3.71–4.45) | 9.07 (8.98–9.87) | 7,294 |
| Routed MoE with scatter | 63,488 | 3.68 (3.65–4.46) | 9.41 (8.72–9.56) | 7,286 |
| Routed MoE with scatter | 65,531 | 0.53 (0.45–0.59) | 1.02 (0.99–1.13) | 14 |
| Gated DeltaNet | 0 | 4.54 (4.04–4.96) | 12.90 (12.73–13.70) | 585,276 |
| Gated DeltaNet | 32,768 | 3.91 (3.80–4.26) | 13.00 (12.68–13.53) | 576,964 |
| Gated DeltaNet | 63,488 | 3.89 (3.80–4.00) | 12.51 (12.43–13.23) | 576,190 |
| Gated DeltaNet | 65,531 | 0.62 (0.51–0.79) | 1.09 (1.03–1.13) | 831 |
| Sparse attention | 0 | 3.67 (3.49–4.07) | 18.98 (18.24–19.38) | 126,340 |
| Sparse attention | 32,768 | 9.98 (9.54–10.29) | 35.79 (35.36–36.74) | 99,938 |
| Sparse attention | 63,488 | 13.07 (12.10–17.47) | 37.96 (37.56–39.18) | 111,333 |
| Sparse attention | 65,531 | 4.13 (3.41–6.93) | 5.44 (2.80–6.48) | 143 |
| Attention hyper-connection | 0 | 1.29 (0.90–1.77) | 2.98 (2.57–3.29) | 1,339 |
| Attention hyper-connection | 32,768 | 0.85 (0.84–1.14) | 2.26 (2.23–3.02) | 1,432 |
| Attention hyper-connection | 63,488 | 0.95 (0.84–1.78) | 2.60 (2.34–5.80) | 1,354 |
| Attention hyper-connection | 65,531 | 0.32 (0.31–0.34) | 0.85 (0.81–1.67) | 0 |
| MLP hyper-connection | 0 | 2.33 (1.52–3.17) | 7.71 (4.28–9.20) | 3,585 |
| MLP hyper-connection | 32,768 | 1.36 (1.12–2.81) | 4.54 (3.18–8.98) | 2,970 |
| MLP hyper-connection | 63,488 | 1.59 (1.07–2.39) | 4.91 (3.08–7.41) | 3,166 |
| MLP hyper-connection | 65,531 | 0.32 (0.30–0.39) | 0.89 (0.44–1.72) | 21 |

Native selected the reference eight-expert set on all 6,143 rows, including 3,088 exact cutoff ties. At 32,768 incoming tokens, 7,294 of 4,194,304 final MoE output elements exceeded tolerance. The same DeltaNet case had 576,657 out-of-tolerance output elements and 307 recurrent-state elements. Its convolution history passed. Sparse attention had 99,559 output and 379 key-cache elements outside tolerance at this offset. The value cache, raw index keys, and integer positions passed. Both hyper-connections reproduced their residual-stream output within tolerance at all offsets. Only the four-row attention hyper-connection passed every field.

The host remained on AC power, thermal state was nominal at every recorded pair boundary, and the highest sampled process footprint was 4.75 GiB for this single-stage harness. The accepted run had normal host memory pressure and zero new swapouts throughout. Earlier interrupted runs are excluded. Three of the 100 individual pairs favored native. All three were four-row sparse attention. Neither these pairs nor the standalone stage medians establish a 64K request latency. The alternate GPU-ready loading route also requires all four stages to pass parity.

## Reproduction

Use the reference Python environment, exact wheel and fixture bundle described in the [pinned run](kernel-gate-run.md#reproduce-the-run). With competing inference paused, use a new output path on each run. The benchmark verifies the wheel, checkpoint and fixture hashes before timing. `make stage-test` separately exercises expert ties, inverse scatter, sparse block selection at the causal boundary, and convolution history at one token.

```sh
make stage-test PYTHON="$PYTHON"
HF_HUB_OFFLINE=1 "$PYTHON" tools/bench_stages.py "$MODEL" "$RUN" \
  build/stage_device.dylib build/stages.metallib "$OUT/results.json" \
  --offsets 63488 65531 32768 0 --trials 5
```

A completed parity failure writes the report and exits with status 1. Each case records all paired timings, counts, maximum absolute and relative L2 errors by output, thermal observations, pressure sampling, and peak process footprint. The December 7 local project archive stores the raw report and run log under `step2/native-four-stage-d0411dd2/`. Report SHA-256 is `b31928ff2761276a8181e33d1ef44a24efee0a7dad7c6303fe320d86c936d803`. The report identifies both native binaries by SHA-256.
