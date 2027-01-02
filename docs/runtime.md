# Runtime and model compatibility

The [current status](current-status.md) distinguishes implemented paths from benchmark evidence. This page covers local execution first, followed by design goals.

## Running a model

This table is the canonical list of what Quench supports today—separate from which checkpoints happen to be downloaded on any given Mac. Use `build/quench check MODEL` to see whether a checkpoint fits in a machine's memory and [`build/quench inspect CHECKPOINT`](../README.md#build-and-run) or `build/quench backbone-manifest CHECKPOINT` to verify its headers.

For generation, [`quench-generate`](fixed-token-generation.md) and [`quench-server`](server.md) resolve a model name or directory in [`src/adapter.c`](../src/adapter.c). Family detection ([`src/model_family.c`](../src/model_family.c)) reads `config.json` (or `params.json` for Mistral consolidated checkpoints) and matches `model_type` names exactly. Matching a family name alone does not establish compatibility with its tensor layout or tokenizer.

### Chat / LLM adapters

What each family supports, as registered in [`src/model_family.c`](../src/model_family.c):

<!-- begin families: written by tools/docs_tables.py from src/model_family.c and docs/data/families.toml -->

Every family has chat, sampling, prefix reuse and parking.

| Family | `model_type` | Input | Drafting | KV cache | Also |
| --- | --- | --- | --- | --- | --- |
| [Qwen4](qwen4.md) | `qwen4_moe`, `qwen4_moe_text` | text, images | MTP, DFlash2 (3–8 rows), copied drafts | BF16, NVFP4, Q8/K8V4 | repetition penalty, [8-bit prompts](int8-prefill.md), [prompt cache on disk](server.md#keep-the-prompt-cache-across-restarts) |
| [Inkling-2](runtime.md#running-a-model) | `inkling2_loop`, `inkling2_loop_text` | text, images | DSpark, copied drafts | BF16, NVFP4 | repetition penalty, [prompt cache on disk](server.md#keep-the-prompt-cache-across-restarts) |
| [Nemotron-H](runtime.md#running-a-model) | `nemotron_h`, `nemotron_h_puzzle`, `nemotron_h_omni` | text | copied drafts | BF16, NVFP4, Q8/K8V4 | repetition penalty, [experts on the SSD](ssd-experts.md), [prompt cache on disk](server.md#keep-the-prompt-cache-across-restarts) |
| [Qwen3.5](server-api.md#qwen35-text-chat) | `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text`, `qwen3_next` | text, images | DFlash2 (2–8 rows), copied drafts | BF16, NVFP4, Q8/K8V4 | repetition penalty, `--loop-depth`, [8-bit prompts](int8-prefill.md), [experts on the SSD](ssd-experts.md), [prompt cache on disk](server.md#keep-the-prompt-cache-across-restarts) |
| [Gemma 4](google-models.md) | `gemma4_unified`, `gemma4`, `gemma4_text` | text, images, audio, video | MTP (2–8 rows), copied drafts | BF16 | repetition penalty, [8-bit prompts](int8-prefill.md), [prompt cache on disk](server.md#keep-the-prompt-cache-across-restarts) |
| [Mistral 5 NemoChonk](nemochonk.md) | `mistral_large5` | text, images | MTP, copied drafts | BF16 | [experts on the SSD](ssd-experts.md), [prompt cache on disk](server.md#keep-the-prompt-cache-across-restarts) |
| [Muse Glimmer 1.5](muse-glimmer.md) | `muse_glimmer`, `muse_glimmer_text` | text | DFlash2 (2–16 rows), copied drafts | BF16 | repetition penalty, [8-bit prompts](int8-prefill.md), [prompt cache on disk](server.md#keep-the-prompt-cache-across-restarts) |
| [LFM3](lfm3.md) | `lfm3_vl` | text, images | DFlash2 (2–16 rows), copied drafts | BF16 | repetition penalty |
| [Qwen3](runtime.md#shared-decoder) | `qwen3`, `qwen3_moe` | text | copied drafts | BF16, Q8/K8V4 | repetition penalty, [8-bit prompts](int8-prefill.md), [experts on the SSD](ssd-experts.md) |
| [Llama 3](runtime.md#shared-decoder) | `llama` | text | copied drafts | BF16, Q8/K8V4 | repetition penalty, [8-bit prompts](int8-prefill.md) |
| [GLM-4.7-Flash](runtime.md#shared-decoder) | `glm4_moe_lite` | text | copied drafts | BF16 | repetition penalty, [8-bit prompts](int8-prefill.md), [experts on the SSD](ssd-experts.md) |
| [GPT-OSS](runtime.md#gpt-oss) | `gpt_oss` | text | copied drafts | BF16 | repetition penalty, [8-bit prompts](int8-prefill.md), [experts on the SSD](ssd-experts.md), no tools |
| [Mistral Small 4](runtime.md#shared-decoder) | `mistral3`, `mistral4` | text | copied drafts | BF16 | repetition penalty, [8-bit prompts](int8-prefill.md), [experts on the SSD](ssd-experts.md) |
| [Qwen4-Exp](qwen4.md) | `qwen4_exp`, `qwen4_exp_text` | text | — | BF16, NVFP4 | repetition penalty, [experts on the SSD](ssd-experts.md) |
| [Dory2.0](dory2.md) | `dory2` | text | copied drafts | BF16 | repetition penalty |

<!-- end families -->

Checkpoints we have run, and what differs from the family above:

| Adapter | Example checkpoints | Fixed IDs | Chat & modalities | State and drafting |
| --- | --- | --- | --- | --- |
| [Qwen4 oQ4](qwen4.md) | `Qwen4-35B-A3B-abliterated-oQ4-mtp`, [Swift oQ4e](swift-qwen4.md) | Greedy | Sampled or greedy, [inline images](server-lanes.md#image-input) | [Shared parked pages](native-engine.md#parked-qwen4-pages) and save points |
| [Qwen4 GGUF](qwen4.md) | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, Q3_K, [with the n-gram table of the oQ4 model](experiments.md#december-25-2026-the-published-qwen4-q3_k-file) | Greedy | Text and tools tested | MTP or DFlash2; tested with BF16 KV |
| [Qwen4 mlx-lm text](qwen4.md#mlx-lm-text-exports) | `Qwen4-35B-A3B-4bit-text` | Greedy | Text only | Plain decoding by default, no MTP head. Tested with BF16 KV. |
| [Qwen4 oQh v2](trellis.md) | `Qwen4-35B-A3B-oQ3h-mtp`, `Qwen4-35B-A3B-oQ4h-mtp` | Greedy | Text and tools tested | Mixed trellis and affine projections, SSD-backed n-grams, MTP or external DFlash2; tested with BF16 KV |
| Inkling-2 | `Inkling-2-Mini-MLX-4bit` | Greedy | Sampled or greedy, [inline images](server-lanes.md#image-input) | The DSpark sidecar is optional |
| [Inkling-2 GGUF](#inkling-2-from-gguf) | `unsloth/Inkling-2-Mini-GGUF`, UD-IQ2_XXS | Greedy | Sampled or greedy, inline images with a [companion](#companions-of-inkling-2) | BF16 or NVFP4 KV, copied drafts, DSpark with a companion |
| Nemotron-H | `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit`, `Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` | Greedy | Sampled or greedy (Cascade-3 template parity [#308](https://github.com/DeeStiz/quench/commit/2ec44fa4fef43aa5f1ef833d5a5ddf591b8521cc); live `enable_thinking: true` tool call verified) | Prompt snapshots; [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) need BF16 KV |
| [Qwen3.5](ace-music.md#synthetic-qwen35-parity-gates) | Plain `0.8B`/`4B` 4-bit, `Qwen3.8-27B-4bit`, `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` [IQ3_S](experiments.md#december-25-2026-the-published-iq3_s-files-of-qwen38-27b-and-muse-glimmer), [Sandflow Dust 9B](server-api.md#sandflow-dust-9b), [Sabi-Noema 1.5 LoopRes](sabi.md) | Greedy, ACE or Sabi LoopRes | Text including Sabi, [inline images](server-lanes.md#image-input) on plain checkpoints (`0.8B`/`4B`, `Qwen3.8-27B-4bit` after [#309](https://github.com/DeeStiz/quench/commit/646f1a2231fbf4f32d8e5983366d312810f75e9c)) and Dust 9B, function tools except on Dust, no ACE sidecars | BF16, [MLX affine weights at 3, 4, 5, 6 and 8 bits and GGUF](server-api.md#qwen35-weight-formats), restricted heads and hidden taps; [conversation reuse](server-api.md#qwen35-conversation-reuse), [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) on text requests |
| [Mistral 5 NemoChonk](nemochonk.md#engine) | Converted KS-33mg (`tools/nemochonk_convert.py`), or `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` [as published](nemochonk.md#mlx-files) (needs 96 GB for all experts resident, or runs on 48 GB with [SSD experts](ssd-experts.md)) | Greedy (converted checkpoint only) | [Sampled or greedy, reasoning always on](nemochonk.md#chat-server) | [Exact reuse at prompt checkpoint](nemochonk.md#prefix-reuse), [host-RAM parking](nemochonk.md#parking); [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) or [MTP](nemochonk.md#mtp-drafts). Logits gated against Quench's CPU oracle below 2,048 positions and 3,584–3,711 (sparse attention) |
| [NemoChonk Nano GGUF](nemochonk.md#gguf-files) | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`, IQ2_S | Greedy | Text and optional images, reasoning always on | BF16 KV, [resident or SSD experts](ssd-experts.md), copied drafts or [MTP](nemochonk.md#mtp-drafts) |
| [Gemma 4](google-models.md) | `gemma-4-12B-it-4bit`, `gemma-4-26b-a4b-it-4bit` and [MLX files with 3, 4, 5, 6 or 8-bit weights or a mix](google-models.md#weight-formats), `unsloth/gemma-4-E2B-it-GGUF` [Q4_K_M](google-models.md#gguf-files) and the 4-bit files of the other sizes; 31B from GGUF only | Greedy, optional copy drafts | Sampled or greedy, thinking, [Unified media (12B) or inline images (every other size)](google-models.md#media-inputs) | Local rings and GQA-grouped global/sliding decode, repetition-loop guard, [copied drafts and optional assistants](google-models.md#draft-model) |
| [Muse Glimmer 1.5](muse-glimmer.md) | `meta-models/Muse-Glimmer-1.5-30B-INT4`, `mlx-community/Muse-Glimmer-1.5-30B-oQ4e`, `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` [IQ3_S](experiments.md#december-25-2026-the-published-iq3_s-files-of-qwen38-27b-and-muse-glimmer) | Greedy | Sampled or greedy, thinking (always on), ATEM tools; text only (vision unmapped) | Native `fractional_q4` gs=256 or [MLX affine](muse-glimmer.md#mlx-affine-checkpoints) 3, 4, 5, 6 and 8-bit zero-copy weights, or [GGUF](muse-glimmer.md#gguf-files), BF16 activations and BF16 KV with 2,048-position sliding windows, exact retries and [bounded parking](muse-glimmer.md#conversation-reuse). Optional [DFlash-2](muse-glimmer.md#native-dflash-2). [Sampled OpenCode comparisons](muse-glimmer-engines.md) |
| [LFM3-VL](lfm3.md) | `LFM3-VL-2B-MLX-4bit`, `LFM3-VL-2B` | Greedy | Sampled or greedy, thinking, [inline images](server-lanes.md#image-input) | BF16 or MLX affine weights, 256-position windows and convolution rings, optional [DFlash2](lfm3.md#how-quench-runs-it) |
| [Dory2.0](dory2.md) | `NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` | Greedy | Text, sampled or greedy, thinking | NVFP4 as published, four loops with a cache each, [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) |

*Not yet runnable:* [GGUF files](roadmap-models.md#gguf-weights) of families other than Qwen3, Qwen3.5 (including Qwen3.8 and Qwen3-Next), Qwen4 (including Qwen4-Exp), Nemotron-H (`nemotron_h_moe`, including `NVFP4`), NemoChonk Nano, Muse Glimmer, Gemma 4 and Inkling-2. See [roadmap-models.md](roadmap-models.md) for specs including GLM-5.4, Laya and DeepSeek-V4.1.

Checkpoints whose config, graph, planner and Metal kernels are wired and unit-tested, awaiting real-checkpoint GPU parity runs: GPT-OSS 120B (`gpt_oss`), Mistral Small 4 119B (`mistral3`/`mistral4`, 256-latent MLA), Qwen3.5-122B-A10B (`qwen3_5_moe`, `G=16`), Qwen3-Next-80B-A3B (`qwen3_next`, 512 experts top-10), Nemotron 3.5 Bolt 74B-A9B & Super VL 120B-A12B (`nemotron_h_puzzle`/`nemotron_h_omni`, LatentMoE + `NVFP4` GGUF), and Qwen3.8-Flash-Next (`qwen4_exp`, 2560-wide 4-stream hyper-connections, 16-head PLE, QSA sparse attention, 512 experts).

### Inkling-2 from GGUF

The files of [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) run from [a folder of their own](commands.md#where-models-are-found), with the matrices and experts packed as in the file. `quench check` plans this much memory for 65,536 positions with BF16 KV, against 19.07 GiB for the 4-bit MLX model. A [DSpark draft](#companions-of-inkling-2) adds 0.70 GiB:

| Files | Memory |
| --- | --- |
| `UD-IQ1_S`, `UD-IQ1_M` | 9.79 and 10.03 GiB |
| `UD-IQ2_XXS`, `UD-Q2_K_XL` | 10.46 and 11.07 GiB |
| `UD-IQ3_XXS`, `UD-Q3_K_XL` | 13.42 and 15.25 GiB |
| `UD-IQ4_XS`, `UD-Q4_K_M`, `UD-Q4_K_XL` | 17.21, 18.03 and 18.98 GiB |

UD-IQ2_XXS [has run](experiments.md#gemma-4-and-inkling-2-from-gguf) on the M5 Max and UD-Q4_K_M on [a tester's M1 Max](hardware.md#m1-max-reports). For the others the names, types and shapes in the published headers were checked. The file in `Mainline_Support/` has the same layout. Two kinds are refused with the reason: `UD-Q8_K_XL`, which keeps some experts in BF16, and the files in `Old_Support/`, which name another architecture (`inkling2`).

#### Companions of Inkling-2

DSpark drafts and image input need a file each from the same repository. Put them in `companions/` beside the model file:

```sh
dir=~/models/Inkling-2-Mini-UD-IQ2_XXS
hf download unsloth/Inkling-2-Mini-GGUF dspark-Inkling-2-Mini-Q8_0.gguf mmproj-BF16.gguf \
  --local-dir "$dir/companions"
```

- **Drafts** (`dspark-*.gguf`, 0.47 GiB in Q8_0). They are the MLX model's `mtp.safetensors` in another format, and are on by default. `--no-dspark` turns them off. Quench takes Q8_0 before BF16. It refuses files in the older DSpark layout, and a draft whose embedding norm isn't the model's.
- **Images** (`mmproj-*.gguf`, 0.60 GiB in BF16). The tensors equal the MLX model's vision tower. Quench reads BF16 and F32. The two files must name the same model.
- **Checks.** `quench check` plans the draft and the encoder's buffers, and says why it refuses an image file. A draft that Quench refuses stops the model from opening, as a broken `mtp.safetensors` does.

### Qwen experts

Both adapters share Metal kernels for routing and expert projections. They rank the
router logits, break ties by lower expert ID and normalize the selected
logits with softmax. Every layer must use experts. The MLX checkpoints
use 4, 5, 6 or 8-bit affine weights in groups of 32, 64 or 128 with BF16 scales and biases.
[EXL3 exports](exl3.md) keep the packed trellis for each expert and run
only the eight selected projections per token at each stage.

| Checkpoint | Adapter | Per token |
| --- | --- | --- |
| `mlx-community/Qwen3-30B-A3B-4bit` | [Shared decoder](#shared-decoder) | 8 of 128 experts |
| `mlx-community/Qwen3.5-35B-A3B-4bit` | [Qwen3.5](server-api.md#qwen35-text-chat) | 8 of 256 plus one shared expert with a sigmoid gate |
| Qwen3.5-122B-A10B *(untested on real weights)* | [Qwen3.5](server-api.md#qwen35-text-chat) | 8 of 256 (`G=16` attention, SSD experts) |
| Qwen3-Next-80B-A3B *(untested on real weights)* | [Qwen3.5](server-api.md#qwen35-text-chat) | 10 of 512 (fused `in_proj_qkvz`/`in_proj_ba`, ChatML JSON tools, SSD experts) |

Use the text path with BF16 KV, or opt-in `--kv-cache q8|k8v4` (plus `nvfp4` on Qwen3.5 MoE). The Qwen3.5 MoE adapter rejects DFlash2.
The source build also reads `qwen3moe`, `qwen35moe` and `qwen3next` GGUF files with
separate gate, up and down banks. Gate and up must use the same packed
format in each layer. Down can use another. The GPU reads the selected
experts directly from their GGML blocks for both prompts and single steps.
Qwen3 converts its other packed matrices to 8-bit affine at load time.
Qwen3.5 keeps most of them packed, including the shared expert.
See the [GGUF comparisons](experiments.md#qwen-experts-from-gguf).

`make expert-route-gpu-test` in an exclusive GPU window checks top-k
selection and weights for both softmax and GLM's bias-corrected sigmoid.
Use `make qwen-experts-gpu-test MODEL=...` for the MLX checkpoint's
conversation state and logits against mlx-lm in the same kind of window.
See the [paired timings and output comparisons](experiments.md#qwen-expert-comparisons).

### Shared decoder

Plain language models run on one engine. It reads the model's sizes and settings from `config.json`, so a new family of this kind needs a row in the registry and no engine, graph, planner or chat template of its own. [The plan](roadmap-models.md#shared-decoder-for-standard-language-models) lists the families it is meant for.

| Family | `model_type` and class | Checkpoints |
| --- | --- | --- |
| Qwen3 | `qwen3`, `Qwen3ForCausalLM` | [`mlx-community/Qwen3-0.6B-4bit`](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit), [compared with FP32](experiments.md#december-22-2026-qwen3-on-the-shared-decoder). Other dense Qwen3 sizes use the same code but have not been run |
| Qwen3 MoE | `qwen3_moe`, `Qwen3MoeForCausalLM` | [30B-A3B](#qwen-experts) |
| Llama 3 | `llama`, `LlamaForCausalLM` | [`mlx-community/Llama-3.2-1B-Instruct-4bit`](https://huggingface.co/mlx-community/Llama-3.2-1B-Instruct-4bit), [compared with FP32](experiments.md#december-23-2026-llama-on-the-shared-decoder). Llama 3.1 8B uses the same code but has only been checked for prompts and memory |
| GLM-4.7-Flash | `glm4_moe_lite`, `Glm4MoeLiteForCausalLM` | [`mlx-community/GLM-4.7-Flash-4bit`](https://huggingface.co/mlx-community/GLM-4.7-Flash-4bit), 16.9 GB, [compared with FP32](experiments.md#december-23-2026-glm-47-flash-on-the-shared-decoder). Other GLMs are refused; `quench check` [recognises GLM-5.4](roadmap-models.md#glm-54) |
| [GPT-OSS](#gpt-oss) | `gpt_oss`, `GptOssForCausalLM` | `mlx-community/gpt-oss-20b-MXFP4-Q8` (120B wired with SSD experts; awaiting real checkpoint) |
| Mistral Small 4 | `mistral3`/`mistral4`, `Mistral4ForCausalLM`, `Mistral3ForConditionalGeneration` | 119B 256-latent MLA + 128 experts wired with SSD experts and Tekken chat; awaiting real checkpoint |

A DFlash2 or DSpark draft model also declares `model_type: qwen3`. It has another class, and Quench refuses it as a chat model.

- **Attention.** Shared key and value heads of 64 or 128 values each, with or without an RMS norm on each query and key head. The cache covers the whole context in BF16, or opt-in `q8`/`k8v4` on non-latent, non-sliding GQA models with `head_dim 128` (Qwen3, Qwen3 MoE and Llama 3).
- **Latent attention.** GLM-4.7-Flash caches one row of 576 values per position and layer (512 latent + 64 rotated), which all 20 heads share (3.5 GB at 65,536 positions over 47 layers). Mistral Small 4 caches one row of 320 values per position and layer (256 latent + 64 rotated, `plain=64`, `value=128`, YaRN + Llama 4 query scaling, `kv_b_proj` unpacked to per-head `embed`/`unembed`). In a step, each head turns its query into the latent space instead of unpacking every cached row into keys, and its values come out of the averaged latent. Several SIMD groups split the cached rows, and four heads read each row together. A prompt chunk of 192 rows or more on 512-latent models [unpacks keys and values](experiments.md#december-23-2026-faster-glm-prompts) for it, which halves the work per row; 256-latent models run `latent_prefill_256` directly over the compact latent cache.
- **Expert layers.** GLM uses a sigmoid router and [Qwen](#qwen-experts) and Mistral Small 4 use softmax. The shared expert layer picks up to 32 of at most 512 experts for each token, and a dense MLP that every token takes can sit beside them. A prompt chunk groups its tokens by expert first, so that each expert's matrices multiply whole tiles. When `--expert-memory` is set below full expert size, `src/moe_experts.{h,c}` pages expert weights from the SSD via `src/expert_store.{h,c}` between routing and execution.
- **Positions.** Rotary embeddings in their plain form, with Llama 3's scaling, or with YaRN. GPT-OSS uses YaRN with fractional correction boundaries. The CPU works out a table of frequencies once.
- **Weights.** Qwen3 and Llama 3 also accept [EXL3 checkpoints](exl3.md) with packed trellis projections, and Qwen3 accepts GGUF files. The other layouts are BF16 and MLX affine with 3, 4, 5, 6 or 8-bit codes in groups of 32, 64 or 128 (3D expert and latent banks exclude 3-bit). Each matrix may have its own width. Scales, biases and norms are BF16 or F16. Norms in F16 are converted to BF16 when the model opens, which loses nothing if the original model had them in BF16, as Llama's did.
- **Decoding.** Where every matrix is BF16, or 3, 4, 5, 6 or 8-bit with scales of one type (BF16 or F16), a step runs on [Qwen3.5's decode kernels](server-api.md#qwen35-decode-kernels), which do the norms and the residual inside the projections. They need aligned weights. In a file whose tensors start at offsets not divisible by 8, as both Llama files below do, the weights are copied into aligned memory when the model opens. Other files take one kernel per operation and are read where they are, at any byte offset. Copied drafts are checked in blocks of at most eight rows.
- **Everything else is refused.** A setting that would change the output, a missing tensor or one that isn't used stops the model from opening, with its name in the message.
- **Chat.** The prompt comes from the checkpoint's own chat template. A template that uses something Quench can't run is refused when the model opens. Tools need a template that takes them. For a model that thinks, every `reasoning_effort` other than `none` and `off` turns it on. Llama writes a tool call as bare JSON, so with tools given, a reply that starts with `{` is held back until it ends, and is sent as text unless all of it is calls. Replies can be [held to a schema or a tool call](server-api.md#structured-replies).

| File | What it does |
| --- | --- |
| `src/decoder_config.{h,c}` | Reads the config and checks every tensor |
| `src/decoder_graph.{h,c}` | Records the operations of a step without Metal, so the memory planner runs the same code |
| `src/decoder.c` | Weights, caches, decoding and copied drafts |
| `src/row_engine.{h,c}` | Prompt chunks, picking and emitting IDs, draft verification, reuse and preemption. Also used by LFM3, Dory2.0 and Qwen4-Exp |
| `src/decoder.metal` | Head norm with rotary embedding, and the residual norm. Affine projections come from `src/affine_format.h` |
| `src/exl3.metal` | Packed EXL3 projections and F16 matrices |
| `src/decoder_attention.metal` | Attention for heads of 64 values. Heads of 128 use Muse Glimmer's kernels |
| `src/latent_attention.{h,c,metal}` | Latent attention, for any adapter: it takes sizes and buffers and knows no family |
| `src/expert_layer.{h,c,metal}` | Router and expert layers, likewise. Gemma 4 26B groups its tokens with the same kernels |
| `src/plan_decoder.c` | Memory plan |
| `src/chat_decoder.c` | Chat: prompt, stop IDs, thinking, and tool calls in JSON or GLM's tags |

### GPT-OSS

The source build reads `mlx-community/gpt-oss-20b-MXFP4-Q8` and wires the
120B shape (36 layers, 128 experts, group-32 or group-64 8-bit affine
projections, optional [SSD expert paging](ssd-experts.md); 120B awaits real-checkpoint
GPU parity). Use the whole folder including its tokenizer and chat template.
The shared decoder reads 32-weight MXFP4 groups for the experts and 8-bit affine
groups of 32 or 64 for the attention projections, router, embedding and output.
It selects four experts per token, applies each projection bias and uses the
clamped SwiGLU activation.

The even layers attend to the latest 128 positions including the current
one. The odd layers attend to the whole prefix. Both include a learned
sink per head and keep full BF16 key and value caches for rewind and reuse.
Use `quench check` to size the context. Harmony text chat separates
analysis from the final answer. Function calls are unsupported.
See the [reference checks and timings](experiments.md#gpt-oss-20b).

### Non-LLM models and lanes

| Category | Model | Entry point / lane | Backend & status |
| --- | --- | --- | --- |
| Decision | [Nemotron 3.5 Decision 8B NVFP4](decision.md) | `build/quench-decision`, `POST /v1/systemone` | Metal 4 (evicts chat) or CPU (keeps chat resident); up to 4,096 tokens per question |
| Embeddings | [EmbeddingGemma 2](server-lanes.md#local-text-embeddings) | Optional `quench_embed_lane.dylib`, `POST /v1/embeddings` | LiteRT-LM v0.21.0 + Apple Core AI (macOS 27, `.litertlm`, up to 1,024 tokens/string), independent of chat queue and GPU budget |
| Image | [FLUX.2 Klein 4B](image.md) | `build/quench-image`, `quench_image_lane.dylib` (`QL_LANE_IMAGE`, `/v1/images/generations`, `/v1/images/edits`) | Native MLX C (`256`–`2048` multiples of 16, tiled VAE above `1024`), resident or staged |
| Image / Video | [FLUX.3 Image Klein & LTX-2.5 distilled](media.md) | `build/quench-media`; optional `QL_LANE_VIDEO` (`/v1/videos/generations`) for LTX-2.5 | Native MLX C LTX-2.5 backend (`mlx-q6`/`mlx-q4` DiT, FP32 Audio VAE, optional `--two-stage` 2× upscaler, `image_b64` I2V, `init_image: "flux2-klein"`); `--sampler sd` / `--reference-decoder` fallback |
| Speech (TTS) | [Supertonic 2](speech.md) | `build/quench-speech`, `quench_voice_lane.dylib` (`/v1/audio/speech`) | CPU / ONNX (44.1 kHz WAV, zero GPU contention) |
| Speech (TTS) | [Qwen3-TTS 12Hz](qwen3-tts.md) 0.6B and 1.7B, Base and CustomVoice | `build/quench-tts`, `quench_voice_lane.dylib` (`/v1/audio/speech`) | Metal talker/code predictor + CPU speaker encoder/codec (24 kHz WAV, x-vector voice cloning); loads outside `--gpu-budget-gib` after headroom check |
| Speech (ASR) | [Qwen3-ASR 0.6B](speech.md) | `build/quench-speech`, `quench_voice_lane.dylib` (`/v1/audio/transcriptions`) | CPU / ONNX (zero GPU contention) |
| Speech (standalone) | [Fish Speech S2 Pro & Fish Realtime1-Mini-Thinker](speech.md) | `build/quench-speech` only | Optional ONNX (S2 Pro, CPU) or native Realtime1-Mini-Thinker (CPU default, `--metal` exclusive GPU window) |
| Music (standalone) | [ACE-Music-V1-Flash](ace-music.md) | `build/quench-music`, `build/quench-dit`, `build/quench-decode` | Metal 4 shared stage session (`--fast-dit` and `--fast-decoder` opt-in); no server endpoint |

Qwen3.5's quantized KV paths (`nvfp4`, `q8`, `k8v4`) are opt-in, need `head_dim 256`, disable copied drafts and save memory ([NVFP4 trial](experiments.md#december-20-2026-qwen35-nvfp4-kv-and-decode-after-many-row-prefill), [Q8/K8V4 trial](experiments.md#group-32-q8_0-and-mixed-k8v4-kv-cache-quantization)). The server applies `nvfp4` only to a Qwen3.5 primary or a named alternate; a global `q8`/`k8v4` also applies to Qwen3.5 alternates.

[ACE-Music](ace-music.md) combines the LM, DiT and decoder on one stage device through `src/stage_session.c`. A session shares resources inside a process. The chat server switches engines instead.

For [Qwen4 DFlash2](../src/dflash.c), set an integer `mask_token_id` in the vocabulary and five distinct `target_layer_ids` from 0 through 38. Each identifies a layer output captured on entry to the next layer. [DSpark](../src/dspark.c) uses the target adapter’s visit numbers instead. Inkling allows the final state after the last visit (48 on the Mini checkpoint). Local attention layer IDs index the draft layers starting at zero. Run `make draft-config-test` for both parsers without a GPU or model.

## Modular architecture

Every LLM provider uses the same layered layout: table-driven server policy, per-provider chat modules behind `qc_chat_ops`, split core/HF tokenizers, per-checkpoint media connectors, a shared Metal 4 runtime, and self-contained `mk/<provider>.mk` build fragments. Non-LLM server lanes (`mk/server_lanes.mk`) sit beside the LLM runtime behind `server_lanes.c` (GPU memory budget coordinator) and `server_media.c` (dynamic dylib loaders and video subprocess runner) so `quench-server` never links `libmlxc`, `libonnxruntime` or `libstable-diffusion`. Standalone modality CLIs reuse the same tokenizer, checkpoint, flow, audio and `stage_session` building blocks.

```text
                ┌───────────────────────────────────────────────────────┐
                │                   CLI / HTTP Layer                    │
                │   server_main.c · generate_main.c · server_queue.c    │
                │      server_plan.c · chat_request.c · http_body.c     │
                └──┬─────────────────────────────────────────────────┬──┘
                   │                                                 │
┌──────────────────▼──────────────────┐   ┌──────────────────────────▼──────────┐
│          provider_policy.c          │   │               chat.c                │
│  Table-driven defaults, capabilities│   │  qc_chat_ops vtable, JSON helpers,  │
│  & validation, keyed by family      │   │  reasoning & token loop guards,     │
│                                     │   │  one chat_<family>.c per family     │
└─────────────────────────────────────┘   └──────────────────────────┬──────────┘
                                                                     │
┌─────────────────────────────────────┐   ┌──────────────────────────▼──────────┐
│          vision_adapter.c           │   │             tokenizer.c             │
│  Qwen4 / 3.5: vision.c              │   │  Core tables, Unicode/NFC, tiktoken │
│  Gemma 12B:   gemma_project.c       │   │  tokenizer_hf.c (ByteLevel, Gemma)  │
│  Gemma other: gemma4_vit.c          │   │  tokenizer_tekken.c (Mistral)       │
│  LFM3:        lfm3_vision.c         │   │                                     │
│  NemoChonk:   nemochonk_vision.c    │   │                                     │
│  Inkling-2:   inkling2_vision.c     │   │                                     │
└──────────────────┬──────────────────┘   └──────────────────────────┬──────────┘
                   │                                                 │
┌──────────────────▼─────────────────────────────────────────────────▼──────────┐
│                       Shared Core Runtime  (Makefile)                         │
│  adapter.c · stage_device.m · decode_graph.c · checkpoint.c                   │
│  checkpoint_bind.c · model_plan.c · bind_layout.c · scratch_pool.c            │
│  stage_session.c · logit_sampler.c · score_groups.c · sampling_math.h         │
│  target_order.c · target_sampling.c · tuning.c · hardware_common.c            │
│  Shared Metal: packed · staged · dense_attention · kv_attention               │
│                weight_touch · vocabulary · quant_decode                       │
└──────────────────────────────────────┬────────────────────────────────────────┘
                                       │
┌──────────────────────────────────────▼────────────────────────────────────────┐
│                  One adapter per family  (mk/<family>.mk)                     │
│  config, graph, decode, draft, parking and .metal kernels: see the table      │
└───────────────────────────────────────────────────────────────────────────────┘

Server extensions (mk/server_lanes.mk, mk/server_queue.mk, mk/server_plan.mk, mk/embed.mk):
  server_lanes.c (GPU budget + FIFO coordinator across LLM, Image & Video lanes)
  server_queue.c (fair client queue) · server_plan.c (startup/switch memory plans)
  server_media.c (dlopen + subprocess + CoreGraphics I2V normalize):
    ├── quench_image_lane.dylib (mk/image.mk)       → FLUX.2 Klein 4B (up to 2K + edits)
    ├── quench_voice_lane.dylib (mk/speech.mk)      → Supertonic 2, Qwen3-ASR (CPU) & Qwen3-TTS (Metal)
    ├── quench_embed_lane.dylib (mk/embed.mk)       → EmbeddingGemma 2 (LiteRT-LM / Core AI)
    └── quench-media subprocess (mk/media.mk)       → LTX-2.5 MLX C video/audio + I2V

Standalone CLIs & apps (reuse tokenizer + checkpoint + stage_session):
  quench-decision (mk/decision.mk) · quench-tts (mk/qwen3_tts*.mk) ·
  quench-music (mk/ace*.mk) · quench-image (mk/image.mk) ·
  quench-media (mk/media.mk) · quench-speech (mk/speech.mk) · Quench 3D (mk/studio.mk)
```

| Provider | Build fragment | Pure-C23 Config / Data | Pure-C23 Parking | Metal 4 Runtime & Extras | Chat module |
| --- | --- | --- | --- | --- | --- |
| Qwen4 | [`mk/qwen4.mk`](../mk/qwen4.mk) | [`src/qwen4_ple.c`](../src/qwen4_ple.c), `qwen4_config.c` | [`src/qwen4_park.c`](../src/qwen4_park.c) | [`src/engine.c`](../src/engine.c), `decode_{build,build_layers,build_draft,submit,loop,loop_speculate}.c`, `dflash.c`, `q4_kv_store.c` | [`src/chat_qwen4.c`](../src/chat_qwen4.c) |
| Inkling-2 | [`mk/inkling2.mk`](../mk/inkling2.mk) | [`src/inkling2_config.c`](../src/inkling2_config.c) | [`src/inkling2_park.c`](../src/inkling2_park.c) | [`src/inkling2.c`](../src/inkling2.c), `dspark.c`, [`dspark_gguf.c`](../src/dspark_gguf.c), [`inkling2_vision.c`](../src/inkling2_vision.c) and [`inkling2_vision_file.c`](../src/inkling2_vision_file.c) | [`src/chat_inkling2.c`](../src/chat_inkling2.c) |
| Nemotron-H | [`mk/nemotron_h.mk`](../mk/nemotron_h.mk) | [`src/nemotron_h_config.c`](../src/nemotron_h_config.c) | [`src/nemotron_h_park.c`](../src/nemotron_h_park.c) | [`src/nemotron_h.c`](../src/nemotron_h.c) | [`src/chat_nemotron_h.c`](../src/chat_nemotron_h.c) |
| Qwen3.5 | [`mk/qwen35.mk`](../mk/qwen35.mk) | [`src/qwen35_config.c`](../src/qwen35_config.c) | Live reuse, prompt mark and host-RAM parking ([`src/conversation_park.c`](../src/conversation_park.c)) | [`src/qwen35.c`](../src/qwen35.c), `layer_ops.c`, `step_ops.c` (decode steps) | [`src/chat_qwen35.c`](../src/chat_qwen35.c) |
| Mistral 5 NemoChonk | [`mk/nemochonk.mk`](../mk/nemochonk.mk) | [`src/mistral5_config.c`](../src/mistral5_config.c) | [`src/nemochonk_prefix.c`](../src/nemochonk_prefix.c), [`src/nemochonk_park.c`](../src/nemochonk_park.c) | [`src/nemochonk.c`](../src/nemochonk.c), `nemochonk_graph.c`, `nemochonk_{gdp,attn,moe,residual}.c` | [`src/chat_mistral5.c`](../src/chat_mistral5.c) |
| Gemma 4 | [`mk/gemma4.mk`](../mk/gemma4.mk) | [`src/gemma4_config.c`](../src/gemma4_config.c) | [`src/gemma4_park.c`](../src/gemma4_park.c) | [`src/gemma4.c`](../src/gemma4.c), `gemma4_step.c` (decode steps), `gemma4_draft.c` and `gemma4_draft_run.c` (draft model), `gemma4_moe.c`, `gemma4_vit.c` | [`src/chat_gemma4.c`](../src/chat_gemma4.c) |
| Muse Glimmer 1.5 | [`mk/muse_glimmer.mk`](../mk/muse_glimmer.mk) | [`src/muse_glimmer_config.c`](../src/muse_glimmer_config.c) | [`src/muse_glimmer_park.c`](../src/muse_glimmer_park.c) | [`src/muse_glimmer.c`](../src/muse_glimmer.c), `muse_glimmer_graph.c`, `muse_glimmer_draft.c`, `muse_glimmer.metal` | [`src/chat_muse_glimmer.c`](../src/chat_muse_glimmer.c) |
| LFM3 | [`mk/lfm3.mk`](../mk/lfm3.mk) | [`src/lfm3_config.c`](../src/lfm3_config.c) | Shared store ([`src/conversation_park.c`](../src/conversation_park.c)) | [`src/lfm3.c`](../src/lfm3.c), `lfm3_graph.c`, `row_engine.c`, `block_draft*.c`, `lfm3_vision.c`, `lfm3.metal` | [`src/chat_lfm3.c`](../src/chat_lfm3.c) |
| Shared decoder (Qwen3, Llama 3, GLM, GPT-OSS, Mistral Small 4) | [`mk/decoder.mk`](../mk/decoder.mk) | [`src/decoder_config.c`](../src/decoder_config.c) | Shared store ([`src/conversation_park.c`](../src/conversation_park.c)) | [`src/decoder.c`](../src/decoder.c), `decoder_graph.c`, `row_engine.c`, `decoder.metal`, `latent_attention.{c,metal}`, `expert_layer.{c,metal}` | [`src/chat_decoder.c`](../src/chat_decoder.c), [`src/chat_mistral5.c`](../src/chat_mistral5.c) |
| Qwen4-Exp (Qwen3.8-Flash-Next) | [`mk/qwen4_exp.mk`](../mk/qwen4_exp.mk) | [`src/qwen4_exp_graph.c`](../src/qwen4_exp_graph.c), [`src/qwen4_ple.c`](../src/qwen4_ple.c) | Shared store ([`src/conversation_park.c`](../src/conversation_park.c)) | [`src/qwen4_exp.c`](../src/qwen4_exp.c), `row_engine.c`, `q4x_ops.metal`, `layer_ops.{c,metal}`, `expert_layer.{c,metal}`, `sparse.metal` | [`src/chat_qwen4.c`](../src/chat_qwen4.c) |
| Dory2.0 | [`mk/dory2.mk`](../mk/dory2.mk) | [`src/dory2_config.c`](../src/dory2_config.c), [`src/dory2_weights.c`](../src/dory2_weights.c) | Shared store ([`src/conversation_park.c`](../src/conversation_park.c)) | [`src/dory2.c`](../src/dory2.c), `dory2_graph.c`, `microscaled.c`, `row_engine.c`, `dory2.metal` | [`src/chat_nemotron_h.c`](../src/chat_nemotron_h.c) |

Qwen4's rolling state, the KV parking of Inkling-2, Gemma 4, Nemotron-H and NemoChonk, and the shared store go through the shared [`src/park_copy.c`](../src/park_copy.c) (`mk/park_copy.mk`). A batch of up to about 8 MiB copies serially; larger batches split into 1 MiB chunks across threads with `dispatch_apply` (serially on other platforms). The copied bytes are identical either way. On the M5 Max, with load average 9–15 from other work, one thread copied about 65 GB/s and the split copy about 160–185 GB/s at 64–256 MiB (`make park-copy-benchmark`). `make park-copy-test` checks that chunk boundaries inside spans copy exactly. Qwen4's page transfer (`q4_cache_transfer`) keeps its own per-part `dispatch_apply`, because it also compares pages.

[`src/layer_ops.c`](../src/layer_ops.c) selects the [GatedDeltaNet recurrence](server-api.md#qwen35-text-chat) used by Qwen3.5 and Qwen4-Exp. [`src/sparse_indexed_attn.h`](../src/sparse_indexed_attn.h) shares 256-channel attention across [NemoChonk](nemochonk.md#sparse-attention-on-the-m5-max) and [Qwen4-Exp](qwen4.md#qwen4-exp-qwen38-flash-next). Each adapter supplies its own key mapping.

**Shared runtime interfaces.** Adapters include [`src/stage_device.h`](../src/stage_device.h) for the Metal stage, [`src/graph_ir.h`](../src/graph_ir.h) for the op IR, signature registry and barrier planner, and [`src/weights_bind.h`](../src/weights_bind.h) for checkpoint binding. Gemma 4, Inkling-2, Nemotron-H, Qwen3.5, NemoChonk, LFM3, Dory2.0, the shared decoder and Qwen4-Exp submit through `qd_graph_cache` ([`src/graph_cache.c`](../src/graph_cache.c)): an LRU of saved graphs keyed by a hash of the op shape (kernels, buffers, grid, width). A miss records the ops with `stage_save_range` and plans barriers once; a hit patches the changed u32 parameters in place and replays the saved list. Each adapter keeps its own cache, so variant counts and evictions appear in its request report. The stage keeps one process-wide context; `stage_ctx_create`/`stage_ctx_bind` add isolated contexts for opt-in callers, and no adapter or `stage_session.c` uses them. Lane dylibs export `quench_lane_abi` ([`src/lane_abi.h`](../src/lane_abi.h)); the server refuses a lane whose version, kind or API struct size differs and keeps serving without it.

### Source map

- **Shared runtime.** `src/graph_ir.h` has the op IR, signatures and barrier planner, `src/weights_bind.h` checkpoint binding, `src/weight_read.h` the only way to [copy weights from a file](memory-planning.md#copied-weights-stay-out-of-the-file-cache), and `src/stage_device.h` the Metal stage API; include it instead of redeclaring `stage_*` prototypes (`stage_ctx_*` contexts are opt-in). `src/growing_kv.{h,c}` gives the key-value caches of Qwen4, Muse Glimmer and NemoChonk memory as the conversation grows, and `src/kv_cache.h` / `src/kv_q8.h` define BF16, NVFP4, Q8 and K8V4 KV modes. `src/graph_cache.c` (`qd_graph_cache`) keeps the saved-graph variants that most adapters replay, and its `qd_step_run` runs a one-row step while it encodes the next. `src/layer_ops.{h,c,metal}`, `src/layer_prefill.metal` and `src/step_ops.{h,c,metal}` have the attention, GatedDeltaNet and linear ops that several adapters compose, and `src/conversation_park.{h,c}` keeps their conversations; the kernels keep the `q35_` names they had in Qwen3.5. `src/row_engine.{h,c}` runs requests for the shared decoder, LFM3, Dory2.0 and Qwen4-Exp. All adapters use `src/turn_state.{h,c}` for the common part of a paused turn. `src/affine_format.h` has the format of each matrix, MLX affine (3, 4, 5, 6 or 8 bits, g32/g64/g128, `lut4`) or packed as in GGUF, and picks its kernel (`mk/affine.mk`), for Muse Glimmer, Gemma 4, Qwen3.5, Nemotron-H, NemoChonk, Qwen4-Exp and the shared decoder. `src/latent_attention.{h,c,metal}` and `src/expert_layer.{h,c,metal}` are latent attention and expert layers for any adapter; they take sizes and buffers and know no family. `src/expert_store.{h,c}` keeps some experts in memory and reads the others [from the SSD](ssd-experts.md); `src/nemochonk_experts.c` maps NemoChonk's and `src/moe_experts.{h,c}` maps the other seven MoE families. NemoChonk's [MTP head](nemochonk.md#mtp-drafts) (`src/nemochonk_mtp.{h,c,metal}`, planned in `src/nemochonk_mtp_plan.c`) comes from the checkpoint or, for GGUF, from a [companion file](nemochonk.md#gguf-companions), as does its image projector (`src/nemochonk_vision.{h,c}`, read by `src/nemochonk_vision_file.{h,c}`). Most adapters build their graph in a Metal-free file (`src/*_graph.c`, `src/qwen35_forward.c`) on `src/scratch_pool.c`, so the planner runs the same builder; NemoChonk takes its buffers from the pool once per graph and reuses them by phase. `src/gguf_model.{h,c}` presents a [GGUF model](adding-a-model.md#a-family-from-gguf) as a folder with `config.json`, tokenizer and tensors under safetensors names from one table per family (`src/gguf_<family>.c`); read a model folder's JSON with its `qd_load_model_json`. Weights packed in ggml's types are listed in `src/ggml_types.h`; kernels read them in place via `src/ggml_slices.h`, and `src/gguf_read.{h,c}` with `src/ggml_unpack.{h,c}` converts the others into BF16 or MLX affine during load. [EXL3 checkpoints](exl3.md) go through `src/exl3.h`, `src/exl3_format.c`, `src/exl3_bind.c`, `src/exl3_banks.{h,c}`, `src/exl3_graph.c` and `src/exl3.metal`. Inkling-2's DSpark draft (`src/dspark.{h,c}`) comes from `mtp.safetensors` or a [GGUF companion](runtime.md#companions-of-inkling-2) (`src/dspark_gguf.{h,c}`), and its images go through `src/inkling2_vision.{h,c}` and `src/inkling2_vision_file.{h,c}`. `src/block_draft.{h,c}` and `src/block_draft_run.{h,c}` are the DFlash2 drafts of LFM3 and Qwen3.8 27B. `src/gemma4_draft.{h,c,metal}` and `src/gemma4_draft_run.{h,c}` are Gemma 4's [own draft models](google-models.md#draft-model), which read the target's cache. `src/int8_prefill.{h,c,metal}` has the [8-bit prompt kernels](int8-prefill.md) and the rule for which Macs take them.
- **Commands and planning.** `src/cli.c` runs `quench list`, `search`, `pull`, `recommend`, `doctor`, `top`, `serve`, `run`, `optimize`, `qualify`, `diagnose` and `bench` ([guide](commands.md)); `serve`, `run` and `optimize --serve` start `build/quench-server`, whose `--help` is `src/server_help.c`. `src/model_dirs.c` finds models in Quench's folder and [other apps' folders](commands.md#where-models-are-found). `src/replay.c` is `quench replay`, which checks cache reuse offline (`--cache-report`) or compares two recordings from `src/server_record.c` (`mk/replay.mk`, `make replay-http-test`). `build/quench check` plans memory with `src/model_plan.c`, `src/bind_layout.c` and the family's planner ([guide](memory-planning.md)); the GPU verdict comes from `src/hardware_common.c` ([hardware](hardware.md)).
- **Chat server.** `src/server_options.c` reads CLI options and `src/server_cli.c` handles `--plan` and `--kv-profile`. `src/server_main.c` uses `src/server_plan.c` (memory plans), `src/server_catalog_http.c` and `src/server_codex.c` (model catalogs), `src/server_memory.c` (memory pressure), `src/api_anthropic.c` and `src/api_responses.c` (Anthropic/Responses endpoints), table-driven `src/provider_policy.c`, `src/chat_thinking.c` (per-family thinking options), `src/chat.c` with each family's chat file (`src/chat_template.c` and `src/jinja_*.c` run a checkpoint's own template via `src/chat_decoder.c` for Qwen3, Llama 3, GLM-4.7-Flash and GPT-OSS), and `src/tokenizer.c` + `src/tokenizer_hf.c` + `src/tokenizer_tekken.c`. [Image connectors](server-lanes.md#image-input) live in `src/vision_adapter.c`; [Gemma media](google-models.md#media-inputs) uses `src/gemma_media.m`, `src/gemma_project.c` and `src/gemma4_vit.c`. The [request queue](server.md#request-queue) is `src/server_queue.c` (`make server-queue-test server-queue-http-test`). [Server access](server.md#who-can-use-the-server) is `mk/server_security.mk`: `src/server_access.c`, `src/server_connections.c` and `src/server_paths.c`.
- **Other models and lanes.** `mk/server_lanes.mk` (`src/server_lanes.c`, `src/server_media.c`) loads `build/quench_image_lane.dylib` (FLUX.2 Klein 4B up to 2K + edits), `build/quench_voice_lane.dylib` (Supertonic 2 TTS + Qwen3-ASR 0.6B on CPU/ONNX, Qwen3-TTS on Metal) and optional `build/quench_embed_lane.dylib` (`mk/embed.mk`, EmbeddingGemma 2 via LiteRT-LM/Core AI), and runs LTX-2.5 in a `build/quench-media` subprocess; each dylib exports the `src/lane_abi.h` handshake. [Nemotron Decision](decision.md) (`mk/decision.mk`) serves `/v1/systemone` on Metal or CPU, [Sabi-Noema](sabi.md) runs on Qwen3.5 LoopRes, and [Quench 3D](studio.md) lives in `mk/studio.mk`. [Qwen3-TTS](qwen3-tts.md) builds via `mk/qwen3_tts.mk`, `mk/qwen3_tts_cpu.mk` and `mk/qwen3_tts_engine.mk` (`build/quench-tts`); the voice lane runs it outside the GPU budget (`--tts-voice`). ACE uses `src/music_main.c` and a shared stage session.

## Adding a model

Model families are registered in [`src/model_family.c`](../src/model_family.c), which every layer (engine dispatch, tokenizer, chat, server policy, generator defaults) keys by. A new export of a supported family needs no code; [Swift Qwen4](swift-qwen4.md) reused an existing adapter. A new architecture needs an adapter plus one row per layer, checked by `make model-family-test`. [Adding a model](adding-a-model.md) lists the steps; the [Gemma 4 integration](google-models.md#adapter-integration) is a worked example.

Which models a running server exposes depends on the `--alt-model` and media flags you pass at startup; two catalog entries can share the same adapter, and an omitted model says nothing about support in the build. The proposed importer, storage and scheduling strategies below go beyond the [implemented engine](native-engine.md).

## Import and planning goals

[`quench run`, `serve` and `check`](commands.md) open local folders, plan their memory first and read [GGUF files](adding-a-model.md#a-family-from-gguf) of some families. Inspecting a model on the Hub before downloading it, quoting its cost there and converting weights in general are proposals. The planned import sequence follows.

1. **Resolve the input.** Pin a Hub request to a revision. Read the config, generation settings, tokenizer, chat format, shard index, and safetensors headers. Header range requests expose names, shapes, types, and offsets before downloading the payload. An existing directory follows the same path offline. [Safetensors metadata](https://huggingface.co/docs/safetensors/metadata_parsing) · [Checkpoint sharding](https://huggingface.co/docs/transformers/main/en/big_models)
2. **Check compatibility.** Select an adapter for the architecture and validate tensor names, shapes, quantization overrides, tokenizer, and requested features. Report the specific unsupported operation, encoding, or input modality when a match fails. A fine-tune that retains supported layouts can use its own Hub ID. Chat control tokens, templates, and stop IDs are part of compatibility. [Hugging Face chat formats](https://huggingface.co/docs/transformers/main/en/chat_templating)
3. **Quote the cost.** Show download bytes, temporary disk use, and estimated peak memory during import and inference. Include context length, generation allowance, and simultaneous sessions. If the requested settings exceed the budget, show feasible context or precision choices with their costs.
4. **Open the weights.** Run a dry-run metadata memory plan first so impossible working sets fail cleanly before allocating GPU memory. Use compatible local shards directly, reading weights with `F_NOCACHE` across threads into double-buffered bounded staging chunks overlapped with GPU loading/repacking to avoid a second on-disk weight file and limit file-cache pressure, and verify source files were unchanged after loading. The general importer should also accept original FP16/BF16 safetensors, or convert them in bounded chunks to a documented packed layout. Key a derived cache by source revision or content fingerprint, quantization recipe, and layout version. Build it atomically so an interrupted conversion can be retried. The Qwen4 milestone starts with its existing mixed-precision affine safetensors. [MLX affine weight layout](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)

## Runtime boundaries

This table describes design targets, including proposed optimizations. The [native engine report](native-engine.md) records which Qwen4 paths were implemented and measured.

| Component | Responsibility |
| --- | --- |
| C23 host | Checkpoint I/O (dry-run planning + pipelined `F_NOCACHE` loading), tokenization (with cached-prefix re-tokenization bypass), chat/tool/reasoning formatting and parsing (including optional `--strict-thinking` EOS masking inside unclosed `<think>` blocks), control-plane state (ragged padding, rollback lengths, cache crossover checks, sparse-table row hashing), awake-clock request deadlines (`caffeinate -i` while active), scheduling, cancellation, and streaming (emitting token 0 before speculative drafter init). Expose a small C interface for the CLI, local server, and future app integrations. |
| Architecture adapter | Map published tensors to model operations. Declare attention and recurrent state shapes, native KV/indexer cache precisions, routing, position encoding, optional heads and modalities, reasoning/tool parsers, sampling defaults, and state transitions for prompt, decode, and speculative rollback. |
| Execution planner | Create reusable prompt and decode plans. Choose kernel variants through a **data-driven calibration table** keyed by GPU family and GPU core count (keeping chip-specific branching out of model code), tensor shape, batch size, and quantization. Balance prefill chunk sizes evenly rather than leaving tiny trailing chunks, and prune final-layer post-KV compute to read rows only. Allocate scratch space according to its lifetime. |
| CPU backend | Provide a numerical reference for individual operations and a fallback where appropriate. Use Accelerate or ARM NEON when a measured CPU path is worthwhile. |
| Metal backend | Submit compute through a small Objective-C bridge targeting the latest Metal frameworks (**Metal 4** command buffers, compute encoders, heaps/residency, and tensor operations, **Metal Performance Primitives**, and **`MTLIOCommandQueue`** for async storage I/O). Write clean-room hot kernels for each adapter’s dominant operations—including fused Metal top-k/top-p/min-p sampling and log-density for speculative verification, 1–2-row register column-tile GEMV, and column-first prefill tile walks—and keep one MSL function-constant-parameterized fallback for non-bottleneck operations and quantization variants. Keep weights packed and fuse unpacking with matrix multiplication where that reduces traffic. Retain attention, recurrent, and sparse-index state across tokens. Return selected tokens or requested scores to the host. |

### Creator docs, serving recipes, and clean-room design

Before building any architecture adapter, review the model creator’s documentation, model card, and official serving recipes (such as [vLLM serving recipes](https://recipes.vllm.ai/)). Also track ecosystem baselines (such as oMLX and Splash) to understand current performance bars and macOS hardware behavior, while writing **all C23, Objective-C, and MSL code clean-room** from architecture specs and first principles rather than copying code from existing engines. Record and align with creator guidance in the adapter’s design doc:

- **Native and QAT cache precisions:** Prefer quantization-aware KV and sparse-indexer cache formats the model was actually trained for, rather than guessing generic cache compression.
- **Speculative decoding behavior:** Capture default draft lengths, external block drafters (such as DFlash2 where supported), and model-specific optimizations (such as reusing sparse-attention indices across speculative iterations).
- **Protocol and sampling defaults:** Record reasoning/thinking controls, official reasoning and tool-call parsers, mode-dependent sampling parameters (including penalties such as `presence_penalty`), native context limits, and text-only / modality-skip options.
- **Backend optimization patterns:** Translate proven serving optimizations (such as fused low-concurrency decode launches, fused GPU verification sampling, host-side control-plane metadata, and shared/routed expert overlap) to Metal where they fit unified memory.

### Language standard and host dependencies

C23 owns the host runtime and CPU reference. A small Objective-C `.m` bridge owns Metal objects and command submission behind a C interface. GPU kernels are `.metal` files written in Metal Shading Language (MSL), Apple's C++-based GPU language. Phase 1 requires no host C++ translation units. Equivalent optimized host loops can produce the same machine code. Compare generated instructions for hot CPU loops and profile dispatch, data movement, and GPU work before changing languages. Apple's C++ binding also maps directly to the Objective-C Metal API. [Metal-cpp](https://developer.apple.com/metal/cpp/)

Build the engine as C23 (`-std=c23`) with Apple Clang. Keep both the public C interface header and internal C↔Objective-C Metal bridge headers valid as C11 so Objective-C translation units importing `<Metal/Metal.h>` as well as Swift and other C11 callers compile cleanly. Set the standard per target, because a vendored C dependency may not compile as C23.

Use `<stdckdint.h>` for offset and size arithmetic on checkpoint metadata. Use `<stdbit.h>` for bit counts, bit widths, and rounding to a power of two. The macOS 27.2/27.3 SDKs do not ship `<stdbit.h>`, so the repository carries [`include/stdbit.h`](../include/stdbit.h). Put `include/` on the include path. The header forwards to a system `<stdbit.h>` when one exists. Its functions are `static inline`, and its type-generic macros accept the five standard unsigned integer types.

```text
mkdir -p build && clang -std=c23 -Wall -Wextra -Wconversion -Iinclude tests/stdbit_test.c -o build/stdbit_test && build/stdbit_test
```

#### Host dependencies and conventions

- **Tokenization.** `src/tokenizer.c` owns core tables, Unicode/NFC helpers and tiktoken loading; `src/tokenizer_hf.c` owns Hugging Face ByteLevel and Gemma 4 BPE tokenizers; `src/tokenizer_tekken.c` owns Mistral's `tekken.json` tokenizer. Hugging Face NFC normalization uses CoreFoundation on Apple platforms. The non-Apple path rejects non-ASCII spans requiring NFC. Qwen4 does not use this normalization.
- **Chat and provider policy.** `src/chat.c` provides shared JSON, loop-guard and stream primitives and dispatches per-architecture rendering/parsing via `qc_chat_ops` to each family's `src/chat_<family>.c`. Family detection, capabilities and tokenizer quirks live in `src/model_family.c`; server-side per-family defaults and protocol flags live in the table-driven `src/provider_policy.c`, and `quench-generate`'s draft defaults in `src/generate_options.c`, rather than inline branches in `src/server_main.c` or `src/generate_main.c`. Each LLM provider registers its sources, shaders and CPU tests in its own Make fragment. The [family table](../AGENTS.md#model-families) lists both files for every family.
- **Multi-lane media and embedding serving.** `mk/server_lanes.mk` adds `src/server_lanes.c` (GPU budget coordinator across `QL_LANE_LLM`, `QL_LANE_IMAGE`, `QL_LANE_VIDEO`) and `src/server_media.c` (`dlopen` loaders for `quench_image_lane.dylib` and `quench_voice_lane.dylib`, CoreGraphics/ImageIO I2V normalization, multipart/base64 helpers and `quench-media` subprocess execution). `mk/embed.mk` adds `src/embed.c` and `src/server_embed.c` (`quench_embed_lane.dylib` for LiteRT-LM/Core AI). This keeps `libmlxc`, `libonnxruntime`, `libstable-diffusion` and LiteRT-LM decoupled from `quench-server`.
- **Request queue and protocol adapters.** `mk/server_queue.mk` adds `src/server_queue.c`: chat and model-load requests wait for the engine first come, first served within a client and in turns across clients, with depth and wait limits ([rules](server.md#request-queue)). The queue logic takes the time as an argument and is tested without a server (`make server-queue-test`); `build/quench-server-stub` links `src/server_main.c` with a scripted engine for HTTP tests without a model. `mk/api_anthropic.mk` adds `src/api_anthropic.c`, translating `POST /v1/messages` over the same pipeline (`make api-anthropic-test`, `make anthropic-http-test`). `mk/api_responses.mk` adds `src/api_responses.c`, which does the same for `POST /v1/responses` (`make api-responses-test`, `make responses-http-test`). `mk/park_store.mk` adds `src/park_store.c`, a standalone pure-C23 `F_NOCACHE` content-addressed blob store with SHA-256 integrity and LRU eviction (`make park-store-test`), wired into all seven families with `QD_CAP_PARK_DISK` (`--park-dir`, `--workspace-cache`, and the Glimmer-only `--glimmer-prefix-dir` alias).
- **JSON and HTTP/TLS:** Use a small C JSON parser for configs, safetensors headers, and tool schemas; in Phase 2, use Apple’s `Foundation`/`NSURLSession` (already reachable via the Objective-C bridge) or system `libcurl` for Hub range requests and downloads.

### Metal portability goals

Target the latest Metal frameworks—**Metal 4** (`MTL4` command execution, residency/heaps, and MSL 4 tensor operations), **Metal Performance Primitives** (`MetalPerformancePrimitives`), and **`MTLIOCommandQueue`**—rather than treating modern GPU hardware features as an afterthought.

The measured target is the 48 GiB M5 Max. Broader M-series coverage is a portability goal. [Hardware support](hardware.md) records what is built: one capability verdict (`qd_hardware_support`), which accepts families 7 and up on runtime checks and reports all but family 10 as unverified, with [companion shader libraries](hardware.md#check-metal-kernels) whose SIMD-group matrix and scalar kernels take over where the tensor operations fail their checks. The items below are the original goals. Select kernel paths via **runtime Metal capability and GPU-family queries** (`MTLGPUFamily` and tensor/feature probes) instead of hardcoded chip-name lists:

- **Hardware tensor-op fast path (M5, M6, and future M chips):** Build this path *first* for the M5 Max kernel gate using Metal 4 / MPP tensor operations so prefill competes fairly against MLX’s M5 Neural Accelerator kernels. Compile tensor-op kernels into a **separate capability-gated `.metallib`** loaded only when runtime probes confirm hardware tensor-op support (e.g., `macOS >= 26.2` and `applegpu` generation >= 17, or >= 18 for `'p'`-suffix parts), so older M1–M4 Macs never fail shader loading. Future Apple M chips automatically inherit and extend this path through runtime capability detection.
- **Occupancy-sensitive megakernel and core-count calibration:** Separate runtime `DeviceCapabilities` (GPU family `Apple9` / `Apple10` / `Apple11`+ and reported GPU core count) from a single **table-driven `KernelCalibration`** holding measured tile heights, K-split bounds, and fusion gates—nothing else in the engine should branch on GPU chips. Gate register-heavy single-launch megakernels by GPU generation (earlier generations can lose occupancy where M5+ wins) and calibrate K-split thresholds by **core count** too (per-core bandwidth differs materially between Pro and Max chips).
- **Tile geometry for decode vs. prefill:** Provide a dedicated **1–2-row register column-tile GEMV** for low-batch decode (faster than general staged tiles at `M <= 2`), and for prefill GEMMs walk **multiple row tiles down each column tile** on a fixed-width grid (e.g., 16-wide) so column weights stay cache-resident and non-multiple column counts do not suffer sharp slowdowns. On the **final transformer layer** of a prefill chunk, compute and write KV for every prompt row, but prune attention output reduction, O-projection, norm, and FFN/MoE to each sequence’s final read row (unless a speculative drafter captures that layer).
- **SIMD-group compute fallback (M1–M4 and non-accelerated shapes):** Done in [0.3.3](experiments.md#8x8-blocks-in-the-matrix-kernels) and faster since 0.3.4. Two M1 Max have [run it](hardware.md), no M2 to M4 has.
- **General parameterized fallback:** Keep one MSL function-constant-parameterized kernel (parameterized by bit width and group size) for non-bottleneck projections and mixed-quantization variants so kernel count stays bounded.

Keep control-plane bookkeeping strictly on the host: never place tiny metadata updates (such as ragged batch padding, rollback lengths, cache crossover checks, or sparse-table row hashing) inside a queued GPU command where reading them back forces pipeline sync stalls on subsequent layers. For small `top_k` (e.g., `top_k <= 64`), run top-k/top-p/min-p filtering, categorical sampling, and log-density calculation in one or two compact Metal kernels so speculative verification avoids full-vocabulary `logsumexp` and host sorts.

Prompt processing reuses weights across many tokens in a tiled matrix multiply (where chunk size directly controls MoE expert batching; split long prompts into **evenly sized chunks** rather than leaving a tiny tail chunk). Single-chat decoding reads active weights per step, so memory bandwidth and low step dispatch overhead matter. Stream the first prompt-sampled token to the client immediately before running a speculative drafter’s initialization pass. The CPU can prepare upcoming embedding reads while the GPU works. Routed experts that can execute independently are candidates for CPU/GPU overlap only if the gain survives synchronization and shared bandwidth costs. Keep Phase 1 on public Metal 4 and CPU frameworks rather than undocumented private `AppleNeuralEngine.framework` APIs (which require approximate INT8 requantization, offer narrow splits on M5 tensor-op GPUs, and risk breaking across macOS updates). [Apple’s M5 inference analysis](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) · [Accelerate](https://developer.apple.com/documentation/accelerate)

## Memory across Mac sizes

A maximum context is a capacity limit. The [growing KV trial](performance-trials.md#growing-kv-on-demand)
measured how much memory a shorter conversation actually used while
keeping that limit fixed.

These are planning criteria. For the deployed server’s idle wake-up policy see [keep-warm](server-lanes.md#qwen4-behaviour-and-limits). The optimized Qwen4 implementation attaches the residency set to the command queue and commits changes when dirty.

Apple Silicon shares physical memory between CPU and GPU. Count a shared allocation once. Budget resident weights, attention/recurrent/sparse-index state per session, speculative rollback snapshots, prefetched rows, temporary activations, and peak import buffers. Reserve headroom for macOS and other apps (leaving roughly 10% of system RAM unwired by default).

Record peak process `phys_footprint`, Metal allocation bytes, and a wired GPU measurement when a counter with documented scope is available. `recommendedMaxWorkingSetSize` is advisory. On the 48 GiB M5 Max reviewed here `iogpu.wired_limit_mb` returned `0`, which supplies no explicit capacity in MiB. Determine usable capacity with the [one-session oQ6 test](qwen4.md#what-oq6-could-fit-on-48-gib). Query the device’s maximum buffer length, use checked 64-bit offsets, and split large tensors across buffers as needed. [Working-set guidance](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize) · [Buffer limits](https://developer.apple.com/documentation/metal/mtldevice/maxbufferlength)

Plan for four macOS Metal runtime behaviors that materially affect local LLM servers:
- **Metal 4 residency.** Collect the allocations a submission can reach, including indirect page-table targets and heap-backed allocations. Add them to an `MTLResidencySet`, commit its membership, and call `useResidencySet:` on the `MTL4CommandBuffer` while encoding. Keep resources and membership valid through GPU completion before reclaiming or compacting extents. A separate set can request persistent residency between requests. Measure that policy and queue-wide attachment separately near the observed working-set limit. [Apple command-buffer residency](https://developer.apple.com/documentation/metal/mtl4commandbuffer/useresidencyset(_:))
- **5-second Metal event-wait watchdog:** On macOS 27, Metal fails a command buffer (`Caused GPU Timeout Error`) if a shared-event wait stays unmet 5 s after the queue reaches it. Never span a potentially slow host/SSD step across an open GPU event wait; finish the host step first and commit follow-on command buffers afterward.
- **Idle unwiring (~5 minutes) vs. idle release:** macOS unwires idle Metal allocations after roughly five minutes of inactivity, forcing a simultaneous rewire spike on the next request (adding post-idle TTFT latency and risking watchdog instability on large-memory Macs). Support both an **always-hot periodic residency refresh** (~1 s low-power heartbeat while a model stays loaded) and an optional **idle weight/cache release** (spilling prefix state to SSD and returning wired RAM to macOS after configurable inactivity, restoring cleanly on the next request).
- **Interactive QoS and awake-clock timeouts:** Run long-lived local server processes with interactive QoS (such as an interactive `launchd` service / user-interactive worker threads) so macOS background throttling does not degrade decode throughput under concurrent CPU load. Track request/keep-alive timeouts on an awake clock and hold an idle-sleep assertion (as `caffeinate -i` does) while requests are active so Mac sleep does not spuriously expire in-flight work.

For each shard, compute the absolute payload start as `8 + header_length + data_offsets[0]` with checked arithmetic. Verify both endpoints, expected byte count, index membership, and file bounds. None of the 3,260 installed oQ4 tensor starts is 16 KiB aligned in its file. Read exact byte ranges into owned staging buffers, or align a mapping base down to the system page size and carry the intra-page offset. For `newBufferWithBytesNoCopy`, supply a valid page-aligned pointer and page-multiple length backed for the buffer's lifetime, including at EOF. Copy an edge range into owned storage when necessary. Keep resident weights separate from offloaded tables and vision weights so binding a buffer does not pull an entire mixed shard into the GPU working set.

Allocate KV pages in fixed-size Metal **extents** (e.g., ~128 MiB buffers with 64 KiB-aligned layer regions) grown on demand with actual context. On reclaim, compact scattered live pages out of the sparsest extent so empty extents release back to macOS instead of leaking fragmented GPU memory. Prefill prompts in bounded even chunks, and admit extra sessions only if their state fits. File-backed sparse tables can trade SSD reads for RAM, but buffered file I/O drags touched pages into macOS’s unified buffer cache; use direct I/O (`F_NOCACHE`) with an explicit bounded row cache when tables approach system RAM. Estimate physical I/O and measure wired GPU memory, page faults, and swap writes under real prompts. Count any resident mapped pages in the memory budget.

### Example working sets

- On an 8 GB Mac, a published Qwen3-4B 4-bit weight file is 2.26 GB. With 36 attention layers, eight KV heads, a head dimension of 128, and 16-bit K and V, one chat needs 144 KiB of KV per token. That is 1.125 GiB at 8,192 tokens and 4.5 GiB at 32,768, before scratch space. This is an example for the planner. Qwen4 has a different state layout. [Published weights](https://huggingface.co/mlx-community/Qwen3-4B-4bit/tree/main) · [Qwen3 configuration](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)
- A dense 405B model at four bits per weight has 202.5 GB of raw weight payload before scales, higher-precision tensors, and runtime state. A large workstation can spend available capacity on model size, precision, context, or concurrency. The same accounting applies beyond 512 GB. [Llama 3.1 405B](https://huggingface.co/meta-llama/Llama-3.1-405B-Instruct)

Development starts on the available 48 GiB M5 Max. Artificial budgets on that machine can test admission and fallback decisions. Performance claims for an 8 GB Mac or a large workstation require measurements on that hardware.
