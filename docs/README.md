# Quench Documentation Index

Start with [current status](current-status.md), [supported models](runtime.md#running-a-model) and [recent benchmark results](benchmarks.md#recent-results).

## Core guides

| Document | Purpose |
| --- | --- |
| [current-status.md](current-status.md) | What runs now, how correctness is checked, and the one list of open work |
| [runtime.md](runtime.md) | Canonical model compatibility matrix, modular architecture and design goals |
| [adding-a-model.md](adding-a-model.md) | Checklist for adding a checkpoint export or a new architecture family |
| [commands.md](commands.md) | Find and run models, [plan a workload](commands.md#plan-for-a-workload), choose [reasoning defaults](commands.md#reasoning-defaults) and inspect a server |
| [server.md](server.md) | Multi-lane OpenAI/Anthropic HTTP server, LaunchAgent setup, request queue, memory pressure and tests |
| [server-api.md](server-api.md) | Chat/streaming/tool APIs, explicit model switching, directory discovery and OpenCode catalog |
| [server-lanes.md](server-lanes.md) | Local text embeddings, inline image input across multimodal families, idle wake-up and Qwen4 limits |
| [fixed-token-generation.md](fixed-token-generation.md) | `quench-generate` options, per-adapter draft defaults and validation |
| [hardware-matrix.md](hardware-matrix.md) | Measured kernel coverage by chip and release |
| [hardware.md](hardware.md) | Apple silicon capability checks, GPU family matrix and unverified chips |
| [testing-other-macs.md](testing-other-macs.md) | How to test Quench on a Mac it has not run on, and when a chip counts as supported |
| [memory-planning.md](memory-planning.md) | `quench check`, binder layout, builder-reported scratch, bounded scoring and calibration |
| [tuning.md](tuning.md) | `quench hardware` and `quench tune` calibration, profiles and context defaults |
| [optimization-policy.md](optimization-policy.md) | Design and CPU checks for automatic defaults across model families |
| [ssd-experts.md](ssd-experts.md) | Run MoE models larger than memory, with some experts on the SSD (measured on NemoChonk, wired for eight families) |
| [int8-prefill.md](int8-prefill.md) | `--prefill`: prompt processing with 8-bit inputs on an M5 |
| [evaluation.md](evaluation.md) | 71 deterministic tasks, 3 agent workflows, [25 graded file repairs](evaluation.md#graded-file-repairs) and [100 Lean proof tasks](evaluation.md#lean-proof-tasks), with [paired profile comparisons](evaluation.md#compare-launch-profiles) |

## LLM family guides

| Document | Covers |
| --- | --- |
| [qwen4.md](qwen4.md) | Qwen4 adapter, `mlx-lm` text exports, PLE storage and oQ6 sizing |
| [qwen4-dimensions.md](qwen4-dimensions.md) | Free vs kernel-fixed Qwen4 `config.json` fields |
| [swift-qwen4.md](swift-qwen4.md) | Swift Qwen4 oQ4e comparison on the Qwen4 adapter |
| [trellis.md](trellis.md) | Jundot Qwen4 oQ3h/oQ4h v2 trellis layout, tiled prefill and comparisons |
| [exl3.md](exl3.md) | EXL3 checkpoints for Qwen3, Llama 3, Qwen3.5, Qwen3.8, Qwen3/Qwen3.5 MoE and Qwen4, layouts, kernels and verification |
| [Inkling-2](runtime.md#inkling-2-from-gguf) | GGUF weights, DSpark and image companions |
| [google-models.md](google-models.md) | Gemma 4 E2B through 31B, MLX and GGUF, [draft models](google-models.md#draft-model), pictures, 12B audio and video, fused kernels |
| [lastkv.md](lastkv.md) | LastKV 8B fixed-token experiment, cache layout and BF16 and Q4 checks |
| [nemochonk.md](nemochonk.md) | Mistral 5 NemoChonk reader, tokenizer, memory plan, converted checkpoint, engine and chat server |
| [nemochonk-kernels.md](nemochonk-kernels.md) | NemoChonk expert layout, GDP mixer, sparse attention, latent MoE, wide residual and engine assembly |
| [nemochonk-studies.md](nemochonk-studies.md) | NemoChonk Python oracle, requantisation study and converter core |
| [muse-glimmer.md](muse-glimmer.md) | Muse Glimmer 1.5 INT4, MLX affine, Quench4 and GGUF adapter, DFlash-2, reuse, restart checkpoints and OpenCode replays |
| [quench4.md](quench4.md) | Glimmer 30B · Quench4 mixed-precision plan and the Quench4 offline quantizer (`tools/quench_quantize.py`) |
| [dory2.md](dory2.md) | Dory2.0: looped GDP and attention model, weight formats, accuracy and tests |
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

## Decisions and performance records

| Document | Covers |
| --- | --- |
| [experiments.md](experiments.md) | Measured results and decisions, including [Lean profiles](experiments.md#reasoning-defaults-for-lean) and [retries](experiments.md#lean-proofs-with-one-retry) |
| [performance-trials.md](performance-trials.md) | December 31 planner improvements (in 0.5.0), inference prototypes (not in it), quality limits and excluded runs |
| [speedup-candidates.md](speedup-candidates.md) | Untested and follow-up optimization leads grounded in prior records |
| [roadmap-models.md](roadmap-models.md) | Format/decoder history and bring-up specs for remaining targets (`GLM-5.4`, Laya and DeepSeek-V4.1) |
| [benchmarks.md](benchmarks.md) | [Recent results](benchmarks.md#recent-results), acceptance rules, Core AI embedding measurements and [how to read the CSVs](benchmarks.md#reading-the-trial-data) |
| [copy-drafts.md](copy-drafts.md) | Context-copy drafting for Qwen4 and the hybrid recurrent adapters |
| [muse-glimmer-performance.md](muse-glimmer-performance.md) | Muse Glimmer OpenCode replay timings and kernel changes |
| [muse-glimmer-engines.md](muse-glimmer-engines.md) | Muse Glimmer engine comparisons, INT8 pilot and long-history reuse |
| [native-engine.md](native-engine.md) | Qwen4 graph, loops, prefill, parked pages and empty-prefix resets |

## Archive

[archive/README.md](archive/README.md) indexes dated reports: the December audits, early Qwen4 measurements and stage gates. They back up the records above and describe older builds.
