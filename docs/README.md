# Quench Documentation Index

Living guides are grouped first, followed by model guides, modality lanes, current benchmark/decision records, and historical stage gates. Start with [current status](current-status.md) and [supported models](runtime.md#running-a-model).

## Core guides

| Document | Purpose |
| --- | --- |
| [current-status.md](current-status.md) | What runs today, verification summary, measured performance and next items |
| [runtime.md](runtime.md) | Canonical model compatibility matrix, modular architecture and design goals |
| [adding-a-model.md](adding-a-model.md) | Checklist for adding a checkpoint export or a new architecture family |
| [commands.md](commands.md) | The `quench` command: `list`, `run`, `serve` and the rest |
| [server.md](server.md) | Multi-lane OpenAI/Anthropic HTTP server, LaunchAgent setup, request queue, memory pressure and tests |
| [server-api.md](server-api.md) | Chat/streaming/tool APIs, explicit model switching, directory discovery and OpenCode catalog |
| [server-lanes.md](server-lanes.md) | Local text embeddings, Qwen4/Qwen3.5 image input, idle wake-up and Qwen4 behaviour/limits |
| [fixed-token-generation.md](fixed-token-generation.md) | `quench-generate` options, per-adapter draft defaults and validation |
| [hardware.md](hardware.md) | Apple silicon capability checks, GPU family matrix and unverified chips |
| [memory-planning.md](memory-planning.md) | `quench check`, binder layout, builder-reported scratch, bounded scoring and calibration |
| [tuning.md](tuning.md) | `quench hardware` and `quench tune` calibration, profiles and context defaults |
| [evaluation.md](evaluation.md) | Deterministic 71-task suite (`reasoning_bench.py`) and paired comparison (`reasoning_compare.py`) |

## LLM family guides

| Document | Covers |
| --- | --- |
| [qwen4.md](qwen4.md) | Qwen4 adapter, `mlx-lm` text exports, PLE storage and oQ6 sizing |
| [qwen4-dimensions.md](qwen4-dimensions.md) | Free vs kernel-fixed Qwen4 `config.json` fields |
| [swift-qwen4.md](swift-qwen4.md) | Swift Qwen4 oQ4e comparison on the Qwen4 adapter |
| [trellis.md](trellis.md) | Jundot Qwen4 oQ3h/oQ4h v2 trellis layout, tiled prefill and comparisons |
| [google-models.md](google-models.md) | Gemma 4 12B Unified, 26B-A4B MoE and 31B Dense, ViT/audio/video and fused prefill |
| [nemochonk.md](nemochonk.md) | Mistral 5 NemoChonk reader, tokenizer, memory plan, converted checkpoint, engine and chat server |
| [nemochonk-kernels.md](nemochonk-kernels.md) | NemoChonk expert layout, GDP mixer, sparse attention, latent MoE, wide residual and engine assembly |
| [nemochonk-studies.md](nemochonk-studies.md) | NemoChonk Python oracle, requantisation study and converter core |
| [muse-glimmer.md](muse-glimmer.md) | Muse Glimmer 1.5 INT4 adapter, DFlash-2, reuse, restart checkpoints and OpenCode replays |
| [lfm3.md](lfm3.md) | LFM3-VL: architecture, DFlash2 draft, image input and tests |
| [sabi.md](sabi.md) | Sabi-Noema 1.5 LoopRes on Qwen3.5 |

## Non-LLM models, media and apps

| Document | Covers |
| --- | --- |
| [decision.md](decision.md) | Nemotron 3.5 Decision 8B NVFP4 (`quench-decision`, `/v1/systemone`) |
| [image.md](image.md) | FLUX.2 Klein 4B (`quench-image`, `quench_image_lane.dylib`, 2K tiled VAE) |
| [media.md](media.md) | FLUX.3 Image Klein and LTX-2.5 (`quench-media`, native MLX C backend, I2V) |
| [speech.md](speech.md) | `quench-speech`, Supertonic 2, Qwen3-ASR 0.6B, Fish S2 Pro and Realtime1-Mini-Thinker |
| [qwen3-tts.md](qwen3-tts.md) | Qwen3-TTS 12Hz 1.7B-Base Metal talker/code predictor and voice-lane serving |
| [studio.md](studio.md) | Quench 3D macOS app for Sandflow Dust 9B and sandboxed Blender builds |
| [ace-music.md](ace-music.md) | Experimental ACE-Music-V1-Flash pipeline and validation levels |
| [ace-dit.md](ace-dit.md) | ACE-Music DiT parity gates and continuation fixes |
| [ace-flow.md](ace-flow.md) | ACE-Music CPU flow and timeline |
| [audio.md](audio.md) | ACE-Music audio decoder (`quench-decode`) |

## Decisions, audits and performance records

| Document | Covers |
| --- | --- |
| [experiments.md](experiments.md) | Outcome table of accepted and rejected experiments by subsystem |
| [speedup-candidates.md](speedup-candidates.md) | Untested and follow-up optimization leads grounded in prior records |
| [roadmap-models.md](roadmap-models.md) | Verified configs and bring-up specs for GGUF, mixed-bit `oQ4e`, dense GQA, `gpt_oss`, Laya and DeepSeek-V4.1 |
| [benchmarks.md](benchmarks.md) | Acceptance rules, Core AI embedding measurements and CSV guide |
| [engine-audit.md](engine-audit.md) | December 13–14 Qwen4 service audit, precision checks and tool latency measurements |
| [adapter-qualification.md](adapter-qualification.md) | December 11–13 multi-adapter, Qwen3.5 packed, switching and attention qualifications |
| [copy-drafts.md](copy-drafts.md) | Context-copy drafting for Qwen4 and the hybrid recurrent adapters |
| [dflash-performance.md](dflash-performance.md) | Qwen4 DFlash2 draft cache, sampled verification and 64K tool test |
| [muse-glimmer-performance.md](muse-glimmer-performance.md) | Muse Glimmer OpenCode replay timings and kernel changes |
| [muse-glimmer-engines.md](muse-glimmer-engines.md) | Muse Glimmer engine comparisons, INT8 pilot and long-history reuse |
| [native-engine.md](native-engine.md) | Qwen4 graph, loops, prefill, parked pages and empty-prefix resets |

## Historical studies and early stage gates

Preserved for provenance of earlier measurements and rejected ideas; do not treat current-build numbers here as live defaults.

- Qwen4 baselines & follow-ups: [baseline.md](baseline.md), [qwen4-history.md](qwen4-history.md), [qwen4-verification.md](qwen4-verification.md), [qwen4-sparse-trials.md](qwen4-sparse-trials.md), [prefill-request-timing.md](prefill-request-timing.md), [decode-profile.md](decode-profile.md), [draft-vocabulary.md](draft-vocabulary.md), [experimental-verifier.md](experimental-verifier.md)
- Kernel & kernel-gate history: [speed-experiments.md](speed-experiments.md), [m5-small-rows.md](m5-small-rows.md), [staged-projection.md](staged-projection.md), [projection-row-reuse.md](projection-row-reuse.md), [attention-replay.md](attention-replay.md), [dense-attention.md](dense-attention.md), [fused-index-scoring.md](fused-index-scoring.md), [chained-layers.md](chained-layers.md), [hazard-barriers.md](hazard-barriers.md), [back-to-back.md](back-to-back.md), [submission-overhead.md](submission-overhead.md), [delta-sparse-gate.md](delta-sparse-gate.md), [four-stage-gate.md](four-stage-gate.md), [kernel-gate-run.md](kernel-gate-run.md), [step2-parity.md](step2-parity.md), [step2-handoff.md](step2-handoff.md)
