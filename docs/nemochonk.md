# Mistral 5 NemoChonk

NemoChonk Nano 95B-A7B Preview is a Mistral 5 hybrid: 40 blocks of Gated DeltaProduct (GDP) linear attention or sparse one-KV-head attention, each with a dense or latent-MoE feed-forward, three residual streams, a one-layer MTP head and a Pixtral-style vision encoder. vLLM calls the layout `mistral_large5`. Quench reads it in C but has no engine for it yet. A Python CPU oracle and a requantisation study (below) pick the converted format.

## C reader, tokenizer and memory plan

This step adds everything that needs no GPU: the family registration, a checked reader for Mistral's consolidated format, the tekken tokenizer, the v15 chat format and a memory plan with requantised variants. It was written from the mistral-common and vLLM (`mistral/Mistral5-NemoChonk-Preview` @`16916ca8`) sources, read only.

The checkpoint is `~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL`: `params.json`, `consolidated.safetensors.index.json` with four shards, and `tekken.json`. There is no `config.json`.

### Detection

A directory with `params.json` and no `config.json` is a Mistral consolidated checkpoint. Its model type is the one vLLM derives (`transformers_utils/configs/mistral.py`): `mistral_large5` when `params.json` has a non-empty `hybrid_layer_pattern` and `gdp` block, nothing otherwise.

- `qd_load_model_config` (`src/model_family.c`) returns `config.json`, or `params.json` for a consolidated checkpoint. `qd_detect_arch`, `qd_plan_open`, `quench check` and the tokenizer use it.
- The family row (`QD_ARCH_MISTRAL5`, capabilities chat and tools, tokenizer quirk `QD_TOK_TEKKEN`) is marked `consolidated`: it matches only the derived type, so a `config.json` that says `mistral_large5` is not claimed. A consolidated checkpoint without the hybrid pattern (Mistral Large 3 or 4, for example) is reported unsupported.
- `src/checkpoint.c` reads `consolidated.safetensors.index.json` when there is no `model.safetensors.index.json`, and sorts tensors into backbone, MTP (`mtp_*`) and vision (`vision_encoder.`, `patch_merger.`, `pre_mm_projector_norm.`, `vision_language_adapter.`). An unknown namespace is refused.
- The adapter table has no row (`src/adapter.c`), so opening the model for generation fails with "this build has no ... engine".

### Reader (`src/mistral5_config.c`)

Every key of `params.json` is checked against a table of what Quench implements, at every level. An unknown key or an unsupported value is refused as `params.json: FIELD is VALUE; REASON`, for example multi-head latent attention (`q_lora_rank`), indexer rotary dimensions, grouped expert routing, a different qscale block, SwiGLU, tied embeddings or a `dsa.sharing` entry other than `full` at each `*` and `off` elsewhere. Cross-checks cover head counts, dimensions in multiples of 32 and the pattern length.

The hybrid pattern `M-M-M*EMEMEM*EMEM...EMEM-M-` has 72 sublayers: a mixer (`M` GDP, `*` attention) and at most one FFN after it (`-` dense, `E` MoE). That makes 40 blocks: 32 GDP, 8 attention, 28 MoE and 4 dense. Checkpoint names use sublayer indices. A dense FFN's tensors sit under its own index (1, 3, 69, 71); an MoE block's sit under its mixer's (5, 7, 9, 12 and so on), and the `E` indices hold nothing. The checker compares names by block, so either placement is accepted once.

`m5_check_tensors` builds the full expected list from the configuration (trunk, MTP head, vision encoder) and compares names, dtypes and shapes with the index. It reports the first problem and how many more. `m5_expected_tensors` exposes the same list with checkpoint names for the synthetic test and a converter. On the preview all 60,861 tensors check:

| Category | GiB |
| --- | ---: |
| Routed experts (MXFP4 words and UE8M0 scales) | 44.62 |
| Attention and GDP mixers, with indexers | 4.13 |
| Vision encoder, merger and adapter | 3.11 |
| MTP head | 1.75 |
| Embedding | 1.50 |
| Unembedding | 1.50 |
| Shared experts | 1.39 |
| Other (dense FFN, routers, latent projections, norms, logits) | 0.93 |
| **Total** | **58.94** (63,283,851,710 bytes) |

### Tokenizer (`src/tokenizer_tekken.c`)

`tekken.json` holds 261,144 base64 byte-pair ranks and 1,000 special tokens. A token's ID is its rank plus 1,000, so specials take IDs 0–999 (filler names `<SPECIAL_n>` past the 46 listed). Encoding uses the existing tiktoken merge; the pre-tokenizer is new:

- Letters split into an optional non-letter prefix, a run of upper, title, modifier, other letters and marks, then lower, modifier, other letters and marks, with the backtracking the regex implies.
- Digits split from the right, so each run is cut into groups of three with the remainder first.
- Punctuation takes trailing `/` and line breaks.
- The loader refuses any other `config.pattern`.

Special-token names in text stay text, as in mistral-common: `[INST]` typed by a user encodes as ordinary pieces.

`make mistral5-tokenizer-test` compares token IDs with mistral-common's `Tekkenizer`. All 574 corpus strings matched (including numbers of 100,000 digits; a million digits encode in 0.69 s with the vocabulary load) (Unicode scripts, emoji sequences, combining marks, code, special-token text, digit runs of 1–31). So did every one of the 1,112,064 Unicode scalar values in four contexts (69,504 blocks of 64), and all 262,144 IDs decoded to the same bytes.

### Chat format (`src/chat_mistral5.c`)

The renderer follows mistral-common's `InstructTokenizerV15` with the V15 normalizer and validator:

```
<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", ...}][/AVAILABLE_TOOLS]
[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK]hmm[/THINK]Hello</s>
[INST]Add 1 and 2[/INST][TOOL_CALLS]add[ARGS]{"a": 1, "b": 2}</s>[TOOL_RESULTS]3[/TOOL_RESULTS]
```

- Tools and model settings go only before the first user turn; system messages stay where they are (`developer` is a system message).
- Consecutive messages of one role merge, text joined by a blank line between messages and nothing between a message's parts. Tool results follow the order of the latest tool calls; their IDs are not tokenized.
- Tool arguments are re-serialized as Python's `json.dumps` writes them. Arguments that are not JSON become a JSON string, and empty ones become `{}`.
- Tool definitions keep their schema's key order, with `strict` dropped and a missing description written as `""`.
- There is no generation header: the model opens `[THINK]` itself after `[/INST]` or `[/TOOL_RESULTS]`.
- Validation runs on the normalized messages, as mistral-common does. It covers the first and last roles (only a final assistant is refused; a final system message renders, as mistral-common 2.0.0rc1 allows), role order, assistant content or calls, call IDs present, function names, and results paired with the latest calls by ID.

Reasoning effort comes from `tekken.json`'s `model_settings_builder`: `low`, `high` (the default) or `max`. `xhigh` is taken as max. Any other value (`medium`, `none` and so on) and `enable_thinking=false` are refused with the reason: this model always reasons. The stop ID is `</s>` and the reasoning close is `[/THINK]`.

The response parser reads `[THINK]...[/THINK]` as reasoning, then content, and each `[TOOL_CALLS]name[ARGS]{json}` as one call, ending at the next `[TOOL_CALLS]` or `</s>`.

`make mistral5-chat-test` checks 839 requests against mistral-common 2.0.0rc1, the version the vLLM fork requires. 39 are written by hand; 800 are seeded random message sequences and tool conversations with missing, extra and reordered results. All 839 agree: 324 render to the same IDs and 515 are refused by both (image input, a conversation ending on the assistant, an empty conversation, tool messages after a user turn, unmatched result IDs and so on). All four parsed responses also agree. The random cases found one difference, now fixed: Quench refused a conversation ending on a system message, which mistral-common renders.

Tried and dropped: the oracle was first mistral-common 1.13.1. It renders an empty `reasoning` field as `[THINK][/THINK]` and validates the request before merging messages, so two of 39 cases differed. 2.0.0rc1 treats empty reasoning as absent, as the generated chat templates do, and validates after merging. Quench follows 2.0.0rc1.

The family's capabilities are chat and tools. The registry has no reasoning-effort capability (`QD_CAP_*`): effort is handled by the chat format and the provider policy row (thinking preserved across turns).

### Memory plan (`src/plan_mistral5.c`)

`build/quench check MODEL` plans the checkpoint as stored, and the variants beside it. `--expert-bits B --rest-bits B --no-vision --no-mtp` plans one variant directly; other families refuse those options. The bit counts are effective bits per weight, scales included.

- **Weights as stored:** the shared binder over the backbone and vision components; the MTP head counts as draft weights. In the preview's shards 60,616 of the 60,861 tensors (58.26 GiB) start at offsets that are not 16-byte aligned, so the binder plans copies of 56.52 of the 57.20 GiB of trunk and vision weights instead of mapping them in place. A converted checkpoint should align them.
- **Weights requantised:** tensor by tensor from the index. Routed experts are planned at the expert bits (their old scales dropped). BF16 matrices of at least 256 × 256, except the router gate, are planned at the rest bits, and the fp8 qscale tensors are dropped (a converter folds them in). Everything else stays as stored. The largest buffer is one layer's experts or the unembedding.
- **State:** GDP recurrent state `[24 heads, 64, 128]` fp32 plus three-position BF16 convolution tails, 32 layers: 28,409,856 bytes (27.1 MiB).
- **KV, per position:** BF16 K and V for the one KV head of each attention layer (1,024 bytes × 8), fp8 indexer keys with an fp32 scale (132 bytes × 8), and the MTP layer's own pair when the head is kept. That is 10,404 bytes a position with MTP: 0.64 GiB at 65,536. `m5_state` also gives vLLM's fp8 KV row (528 bytes), which the CLI does not offer yet; NVFP4 KV is refused.
- **Scratch, an estimate:** for one 2,048-row chunk, the three fp32 residual streams in and out, plus the largest of three working sets. These are the GDP projections, the attention with the indexer's fp32 scores over every cached position and its top 2,048, or each token's ten routed experts in the latent space. The 1 MiB of logits for one row is added on top. That is 0.94 GiB at 65,536 positions.

None of it is calibrated: there is no engine to measure. On the 48 GiB M5 Max (37.44 GiB working set), at capacity 65,536 and BF16 KV:

| Weights with MTP head (GiB) | Total (GiB) | Verdict | Longest context with room | Variant |
| ---: | ---: | --- | ---: | --- |
| 58.95 | 60.55 | does not fit | – | as stored: MXFP4 experts, BF16 rest, vision, MTP |
| 47.04 | 48.57 | does not fit | – | experts 4.25, rest 4, no vision, no MTP |
| 35.07 | 36.68 | tight | – | experts 3, rest 4, MTP |
| 28.66 | 30.19 | fits | 131,072 | experts 2.5, rest 4, no vision, no MTP |
| 29.64 | 31.24 | fits | 131,072 | experts 2.5, rest 4, MTP |
| 30.42 | 32.02 | fits | 107,520 | experts 2.5, rest 4, vision, MTP |
| 24.98 | 26.58 | fits | 131,072 | experts 2, rest 4, vision, MTP |

The stored checkpoint needs 60.5 GiB and cannot run on this Mac. Even with the MXFP4 experts kept and everything else at 4 bits, it needs 48.6 GiB. At 2.5-bit experts and 4-bit rest it fits with the MTP head at 31.2 GiB and 131,072 positions (the engine limit). Adding the vision encoder brings it to 32.0 GiB and 107,520 positions. Three-bit experts leave only the last eighth of the working set.

### What is refused or left out

- Generation: no adapter, Metal kernels, converter or requantised checkpoint yet. `quench-server` and `quench-generate` refuse the model.
- Image input: the vision encoder is checked and planned, but chat refuses image parts.
- Structured output: `tekken.json` also has a `json_schema` setting (`response_format`). The renderer writes only `reasoning_effort`.
- Continuing a final assistant message (mistral-common's `prefix`) is refused, as a conversation must end on a user or tool turn.
- Tool schemas are not validated as Draft 7 JSON Schema. A tool without `parameters`, which mistral-common refuses, is written with `{}`.
- Tool arguments with `NaN`, `Infinity` or integers past 64 bits are not JSON to jansson, so they are written as a string where Python would keep the number.
- Sampling defaults (temperature 0.7, top-p 0.95) are provisional.
- MTP drafting: the head is planned but the family has no MTP capability, so `--mtp N` is refused.

### Checks

| Command | Where | What |
| --- | --- | --- |
| `make portable-test` | Linux | `build/mistral5_config_test` writes a tiny consolidated checkpoint and checks parsing, refusals by field, detection, the tensor check (and four broken checkpoints), requantised bytes, state and the plan; `quench check` on it |
| `make model-family-test provider-policy-test` | Mac | registry rows, params.json detection and look-alikes |
| `make mistral5-check` | Mac | the real `params.json` and all tensors, then `quench check` |
| `make mistral5-tokenizer-test` | Mac | tekken against mistral-common |
| `make mistral5-chat-test` | Mac | chat rendering and parsing against mistral-common 2.0.0rc1 |

The last two need `PYTHON` to have mistral-common 2.0.0rc1, numpy and tiktoken (test oracles only).

## Python oracle (`tools/nemochonk_reference.py`)

An independent PyTorch implementation on the CPU, written from `params.json`, the checkpoint and a reading of the vLLM fork's `vllm/models/mistral/mistral_large5/nvidia/` (`MistralLarge5ForCausalLM`). Nothing was copied. It is a test oracle only: text prefill and greedy decoding, per-block residual streams and final logits written with `--dump`.

```
build/venv/bin/python -I tools/nemochonk_reference.py --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
    --chat "How many primes are there below 100?" --reasoning-effort low --max-new 32 \
    --dump build/scratch/dump.safetensors --check-decode 3
```

### Design

- **Streaming.** Weights are read tensor by tensor with `pread` and `F_NOCACHE`, so the 59 GB checkpoint does not push the live server's pages out of the cache (an `mmap` would). One block's weights are resident at a time and the whole sequence passes through a block before the next is read. Neighbouring tensors within 1 MB are read in one call. MXFP4 experts are dequantised in chunks of 32, and only the experts some token routes to are read.
- **Arithmetic.** All in float32. Tensors the checkpoint pairs with a `qscale_weight` (the eight attention layers' `wq`, `wk`, `wv`, `wo`, indexer `wq_b`, shared experts, dense FFNs) are rounded to FP8 E4M3 with those 1 × 32 power-of-two scales, as the official loader does; `--no-fp8-weights` turns that off. GDP projections stay BF16. `--served` adds what vLLM's serving path does on top: dynamic MXFP8 activations, BF16 residual streams and FP8 KV.
- **Variants.** Several weight variants run through the model block by block in one pass, sharing the reads; the quant study uses this.
- **Left out.** The Pixtral vision encoder and the MTP head are not loaded.

### Architecture as read

- **Blocks.** The 72-sublayer pattern gives 40 blocks of a mixer and at most one FFN. An MoE block's weights, including its `ffn_connection` and `ffn_norm`, sit under the mixer's sublayer index; a dense FFN's under its own.
- **Three residual streams.** The embedding is copied into three streams. A branch reads `Σ sigmoid(read_s) · stream_s`, then RMSNorm. It writes `stream_s ← (1 − 0.1 · sigmoid(−retention_s)) · stream_s + 2 · sigmoid(write_s) · update`. The model ends with a readout over the streams, `norm`, then `output` with fp32 logits.
- **Block order.** The mixer reads through `attention_connection` and `attention_norm` and writes. An MoE block's shortcut input is read through `shortcut_moe_reader` and `shortcut_moe_pre_norm` from the block input, before the mixer's write. The shared expert or dense FFN reads through `ffn_connection` and `ffn_norm` after it. The MoE update is routed plus shared.
- **GDP mixer.**
  - Projections: q 3,072; k 9,216 (24 heads × 3 Householder steps × 128); v 4,608 (24 × 3 × 64); output gate 1,536; decay 24; beta 72.
  - A causal depthwise convolution of width 4 over `cat(q, k, v)` (last tap on the current token), then SiLU. Then L2 normalisation of q and of each k (eps 1e-6).
  - Gates: `g = −exp(A_log) · softplus(a + dt_bias)` and beta = sigmoid.
  - Per token: `S ← exp(g) S`, then for j = 0, 1, 2: `S ← S + β_j (v_j − S k_j) k_jᵀ`. The output is `S q / √128`.
  - Then a grouped RMSNorm (groups of 64) of `o · silu(gate)`, times `o_norm`, then `wo`.
- **Attention.**
  - MQA: 16 query heads of 256 and one KV head, scale 1/16, no RoPE, no q or k norm.
  - The DSA indexer, one per attention layer, keeps the top 2,048 keys. Its query is `wq_b(LayerNorm(x))` (4 heads × 128) and its keys `LayerNorm(wk(x))` with bias. Head weights are `weights_proj(x) · 128^−½ · 4^−½`, and the score is `Σ_h w_h · relu(q_h · k)`.
  - At up to 2,048 positions this is dense causal attention.
- **MoE.**
  - Router: sigmoid of fp32 gate logits. It picks the top 10 by score plus `router_biases`, and the weights are the chosen scores, normalised and times 3.16.
  - Routed path: `down_proj` 3,072 → 768, then each expert 768 → 4,096 → 768 with `relu(16 tanh(x/16))²`, then RMSNorm `routed_expert_norm` and `up_proj`.
  - The shared expert is 4,096 wide with the same activation.
- **MXFP4.** E2M1 codes, low nibble first, with a UE8M0 scale `2^(e−127)` per 32 values.

### Ambiguous readings

| Point | Reading chosen | Evidence |
| --- | --- | --- |
| Layout of the 9,216-wide k (and v, beta) | head-major: `[heads, householder, dim]` | NLL on 260 IDs of pydoc text: 0.870; Householder-major 13.60 |
| RMSNorm weight | plain `w` | 0.870; the `1 + w` (Gemma-style) reading gives 9.44 |
| Where an MoE block's weights live | under the mixer's sublayer index; the `E` indices are empty | the checkpoint has nothing at the `E` indices; the C checker agrees |
| DSA sharing `full` | each attention layer computes its own top-k | `params.json` and the fork; every attention layer has its own indexer weights |
| Indexer scoring | ReLU of the dot product, weighted per head, scales 128^−½ · 4^−½ | the fork's indexer; a top-16 prefill of 41 IDs keeps the prompt NLL (0.837 against 0.842 dense), a smoke test of the sparse path rather than a validation |
| FP8 `qscale` weights | rounded to FP8 E4M3 with the stored scales | the official loader quantises these tensors; the BF16 copies are not what vLLM multiplies |
| Router bias | used only to choose the experts, not in the weights | the fork's router; the weights are normalised scores |
| Serving rounding | not in the base oracle (`--served` adds it) | `--served` moves NLL from 0.870 to 0.881 on the 260 IDs |

The two A/B readings fail by orders of magnitude, so those choices are not close. The others follow the fork's code with no plausible alternative to test.

### Validation

- **Causal consistency.** Streams from a full prefill, a prefix prefill and decode steps agree to 1e-5–4e-4 absolute at stream magnitudes of 10–1,200 (about 1e-7 relative). `--check-decode 3` on a 41-ID prompt: the largest logit difference was 6.8e-5 at logit scale 12–19, with the same argmax. This check caught an expert row-indexing bug that diverged from block 3 on.
- **Tokenizer.** `mistral-common` 2.0.0rc1 drives the oracle. 29 of 29 encode-decode round trips matched: the 25 study texts below (144,273 IDs) and four strings with accents, CJK, emoji, tabs and literal `[THINK]`. The chat template renders `<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]…[/INST]`.
- **Coherent greedy text.** "How many primes are there below 100?" at effort low gives `[THINK]` with probability 1.0, then "I need to respond with the count of primes below 100. Should be accurate: 25 primes. … There are **25 primes** below 100." The five study prompts reason correctly (25 primes, 17 × 23 = 391, a sensible French translation, Rayleigh scattering).
- **Per-position NLL.** 0.870 on the 260-ID pydoc text and 1.205 on the study's 3,072 eval IDs.

### Speed on this Mac (CPU, `nice -n 10`, 8 threads)

| Work | Time | Read |
| --- | --- | --- |
| Prefill of 24 IDs (chat prompt) | 29.6 s (0.81 IDs/s); experts 23.1 s | 17.0 GiB |
| Prefill of 41 IDs | 29.9 s (1.37 IDs/s) | 18.6 GiB |
| Prefill of 260 IDs | 58 s (4.49 IDs/s) | 30.6 GiB |
| Decode | 2.15–2.48 s per token (median) | the routed experts of each token |

The resident set peaked at 4.5 GB for one prompt and 11.5 GB (12.1 GB footprint) for a four-candidate study pass with chat rows (round 5); the larger rounds were not measured. The live server stayed healthy throughout.

### Limits

- No ground truth: there is no CUDA machine to run the official implementation, so agreement with vLLM's logits is not measured. The evidence is consistency, the readings' A/B results and coherent text.
- Sparse attention beyond 2,048 positions runs but has not been compared with an official run. Every study row is 512 IDs, so DSA selection never engaged there.
- The serving path's rounding (MXFP8 activations, BF16 streams, FP8 KV) is emulated, not bit-exact.
- MTP and vision are absent.

## Requantisation study (`tools/nemochonk_quant_study.py`)

The stored checkpoint plans at 60.55 GiB. The study fake-quantises weights inside the oracle and measures each candidate against the unmodified model (base: MXFP4 experts, FP8-rounded qscale weights, BF16 rest).

### Method

- **Data.** Local, deterministic and licence-clear; each row's SHA-256 is recorded in the results.
  - Eval: 9 rows of 512 IDs, 4,608 positions in all. Prose: three rows (pydoc topics and `docs/memory-planning.md`). Code: `Lib/fractions.py` and `src/tokenizer.c`. Data: synthetic JSON, CSV and arithmetic. Held out by kind (`ood`): CPython's Japanese `cjkencodings` samples, `src/delta.metal` and three `mk/*.mk` files. No Japanese, Metal or Make text is in calibration.
  - Calibration: 16 other rows, 8,192 IDs. More pydoc and stdlib, Quench C and docs, Chinese and Korean samples, synthetic data and LaTeX-style maths.
  - Chat: 5 prompts at effort low with the base model's 48-token greedy continuations, scored teacher-forced. Rounds 1 and 2 used the first 6 eval rows and 4 calibration rows (2,048 IDs).
- **Metrics.**
  - Mean KL(base ‖ candidate) per position, top-1 agreement and the change in NLL (dNLL).
  - Chat agreement: the share of the 240 continuation IDs whose argmax matches, and each prompt's first miss.
  - The noise floor is the served-path emulation: KL 0.0074, top-1 97.2%. Gaps under about 0.01 KL do not rank.
- **Formats.** Quench's affine encoding (b-bit codes, a BF16 scale and bias per group, b + 32/g bits per weight) or OCP MXFP4 at 4.25. Name suffixes:
  - none: MLX's `mx.quantize` rule, which keeps zero exact.
  - `x`: that rule with a clip search.
  - `f`: a free min-max bias.
  - `c`: free, with a symmetric clip search (1.0 to 0.6).
  - `a`: free, with the low and high ends shrunk independently.

  A free bias is the same storage, so the kernels do not change. All suffixes are converter choices.
- **Rest of the model (R).** `q4` and `q4c`: GDP, attention, shared, dense, latent and indexer matrices and the embedding at q4g64; router, decay, beta and indexer weights at q8g64. `mx`: MXFP4 instead of q4. The head is q6g64. Sizes are text-only; the MTP head adds about 0.89 GiB and vision about 0.87 GiB, each at q4g64.
- **Router usage.** For every (layer, expert), the summed routing weight over the calibration rows. The KS candidates allocate expert bits by a greedy knapsack: upgrade the expert with the largest usage × weight-MSE drop per added bit, over the ladder q2g128a (2.25 bpw, relative MSE 0.122), q3g128c (3.25, 0.036), q4g128c (4.25, 0.0097). The MSEs come from 64 real experts of layer 17. `prune20` stops the router choosing the 20% least-used experts.
- **Subsampling.** Every candidate runs over all 40 blocks and all 512 experts. Only the text set is small: 4,608 eval IDs and 240 chat IDs.

### Results

Round 1 (MLX rounding; 6 eval rows):

| Candidate | Expert bpw | GiB | KL | Top-1 | dNLL | Chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| served (noise floor) | 4.25 | 53.93 | 0.0074 | 97.2% | +0.005 | 98.3% |
| E-mxfp4/R-q4 | 4.25 | 47.46 | 0.0565 | 91.8% | +0.020 | 92.1% |
| E-mxfp4/R-mx | 4.25 | 47.34 | 0.0863 | 89.7% | +0.075 | 91.2% |
| E-q3g64 | 3.50 | 39.58 | 0.2347 | 84.3% | +0.198 | 88.8% |
| E-q2g32 | 3.00 | 34.33 | 1.3303 | 58.7% | +1.212 | 62.9% |
| mix-use29-q3 (top 29% by usage at q3g64, rest q2g64) | 2.79 | 32.13 | 0.5917 | 73.5% | +0.505 | 74.6% |
| mix-use29-q3x | 2.79 | 32.13 | 0.5376 | 74.5% | +0.465 | 72.5% |
| mix-use14-q4 | 2.79 | 32.13 | 0.7549 | 69.0% | +0.648 | 73.3% |
| mix-layer8-q3 (first and last four MoE layers at q3) | 2.79 | 32.08 | 1.0286 | 63.7% | +0.922 | 70.0% |
| E-q2g64x | 2.50 | 29.08 | 1.2025 | 61.5% | +1.088 | 67.1% |
| E-q2g64 | 2.50 | 29.08 | 1.2094 | 60.7% | +1.086 | 65.0% |

Round 2 (free affine; same rows):

| Candidate | Expert bpw | GiB | KL | Top-1 | dNLL | Chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E-mxfp4/R-q4c-gdp8 | 4.25 | 48.37 | 0.0390 | 92.4% | +0.023 | 94.6% |
| E-mxfp4/R-q4c | 4.25 | 47.46 | 0.0590 | 91.7% | +0.037 | 93.8% |
| E-q3g64c | 3.50 | 39.58 | 0.1876 | 86.0% | +0.155 | 90.8% |
| E-q3g128c | 3.25 | 36.96 | 0.1842 | 85.5% | +0.146 | 90.4% |
| E-q2g128a | 2.25 | 26.46 | 0.6693 | 71.3% | +0.568 | 79.2% |

Rounds 3 to 5 (9 eval rows including `ood`, 8,192-ID calibration):

| Candidate | Expert bpw | GiB | KL | Top-1 | dNLL | KL ood | Chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E-mxfp4/R-q4 | 4.25 | 47.46 | 0.0513 | 92.2% | +0.024 | 0.041 | 92.1% |
| E-mxfp4/R-q4c | 4.25 | 47.46 | 0.0522 | 92.2% | +0.032 | 0.039 | 93.8% |
| E-q3g128c | 3.25 | 36.96 | 0.1574 | 86.9% | +0.120 | 0.104 | 90.4% |
| KS-33m | 2.87 | 33.00 | 0.1559 | 86.7% | +0.119 | 0.129 | 84.2% |
| **KS-33m/R-q4** | 2.87 | 33.00 | 0.1550 | 86.8% | +0.116 | 0.141 | 83.3% |
| KS-33 | 2.87 | 33.00 | 0.1577 | 86.5% | +0.122 | 0.137 | 84.6% |
| KS-33s | 2.87 | 33.00 | 0.1592 | 86.6% | +0.120 | 0.131 | 83.8% |
| KS-31 | 2.68 | 31.00 | 0.2258 | 84.0% | +0.179 | 0.209 | 83.8% |
| KS-30.2m | 2.61 | 30.20 | 0.2556 | 83.1% | +0.205 | 0.233 | 83.3% |
| KS-30.2 | 2.61 | 30.20 | 0.2599 | 82.7% | +0.205 | 0.236 | 83.8% |
| prune20/q3g128c | 2.60 | 30.13 | 0.1612 | 87.0% | +0.123 | 0.110 | 79.6% |
| E-q2g128a | 2.25 | 26.46 | 0.6128 | 73.0% | +0.511 | 0.500 | 79.2% |

`R-q4` is the rest at MLX-rule q4g64 and q8g64 (round 1's rest) instead of the clip-searched `q4c`. `m` adds each layer's mean usage to every expert's before allocating, and `s` uses the square root. Base NLL is 1.205 on the six original rows and 1.315 with the three `ood` rows. Unchanged candidates reproduce their round-2 numbers on the shared rows exactly. Per-category numbers are in `build/nemochonk-study/results_round*.json`, which is not committed.

Head precision, measured on E-q2g64 and KS-31: q4g64 adds 0.008–0.017 KL for 0.19 GiB, and q8g64 changes nothing measurable over q6g64. The head stays q6g64.

### Findings

- **Rounding matters most.** At 2 bits the converter's choice matters more than group size. A free bias with an asymmetric clip at g128 (2.25 bpw, KL 0.67) beats MLX's zero-exact rule at g64 (2.5 bpw, KL 1.21) and g32 (3.0 bpw, KL 1.33). At 3 bits the free clip drops KL from 0.235 to 0.188 at the same size.
- **Weight MSE mispredicts KL.** MLX q2g32 has lower weight MSE than q2g64 (0.148 against 0.174) yet higher KL. Treat the knapsack's cost model as a heuristic.
- **The rest costs about 0.05 KL.** Every candidate carries the 4-bit rest: about 0.05 KL and 8 points of top-1 even with MXFP4 experts. MXFP4 for the rest is worse than q4g64 (0.086 against 0.057). GDP projections at q8 cut it to 0.039 for 0.91 GiB more. The clip search on the rest does not help: 0.0522 against 0.0513 with MXFP4 experts and 0.1559 against 0.1550 under KS-33m, within noise. It does move single chat tokens: with plain q4 the misses at token 3 of prompts 1 and 5 move to tokens 21 and 23.
- **Usage-based bits help, but the hot set depends on the text.** At 33 GiB the knapsack reaches the KL of uniform q3g128c, which needs 37 GiB. The earlier hand rule (top 29% at q3) was much worse at 32 GiB (0.59). But the two calibration halves (even and odd rows) agree only loosely on each layer's top-29% set: median Jaccard 0.37 (0.28–0.43), so about 54% of one half's hot experts are hot in the other, against 29% by chance. Widening calibration from 2,048 to 8,192 IDs moved KS-31 from 0.263 to 0.234 on the same six rows. Smoothing the usage changes the allocation a lot (KS-33m puts 7,984 experts at q3 against KS-33's 5,546) but not the result (within 0.005 KL).
- **Chat agreement lags KL for calibrated formats.** At equal KL, uniform q3g128c agrees on 90.4% of the chat IDs and KS-33 on 84–85%. Calibration has no chat-format or reasoning text. Several first misses are near-ties in the base model (top-1/top-2 margins of 0.05–0.2 nats). Others are not: 0.85–1.03 nats at token 3 of prompts 1, 3 and 5, which even MXFP4 experts with a 4-bit rest miss, and 1.6 nats at token 21 of prompt 2.
- **Pruning matched uniform q3 on text but lost chat agreement.** Pruning the 20% least-used experts and keeping the rest at q3g128c matched uniform q3g128c on text at 30.1 GiB, ood included (KL 0.161, ood 0.110). It had the lowest chat agreement (79.6%), so it changes behaviour the text set does not see.

### Recommendation

Requantise to **KS-33m/R-q4**: 33.00 GiB text-only.

| Part | Format | Count or bits per weight |
| --- | --- | --- |
| Routed experts, chosen per (layer, expert) by the mean-smoothed knapsack on 8,192 calibration IDs | q2g128a | 5,879 |
| | q3g128c | 7,984 |
| | q4g128c | 473 |
| | average | 2.87 bpw |
| GDP, attention, shared, dense, latent and indexer matrices, and the embedding | q4g64, MLX's rule | |
| Router, decay, beta and indexer weights | q8g64 | |
| Head | q6g64 | |

The MTP head (q4g64) adds 0.89 GiB and the vision encoder 0.87 GiB.

Against the official weights it loses KL 0.155, top-1 86.8% and 12% in perplexity (dNLL +0.116), with 83.3% chat agreement. That is the same as uniform 3-bit experts, which do not fit (39.7 GiB planned).

What is being recommended is the recipe: calibrate, then run the mean-smoothed knapsack at the budget. Calibration has no chat-format text, so the expert counts above are provisional.

`quench check --expert-bits 2.87 --rest-bits 4.5` plans at 65,536 positions:

| Variant | Planned | Spare | Context that fits |
| --- | ---: | ---: | ---: |
| KS-33m with MTP | 35.56 GiB, tight | 1.9 GiB | 131,072 |
| KS-33m with MTP and vision | 36.43 GiB, tight | 1.0 GiB | 122,880 |
| KS-30.2m with MTP | 32.73 GiB, fits | 4.7 GiB | 66,560 with room, 131,072 at all |
| KS-30.2m with MTP and vision | 33.60 GiB, tight | 3.8 GiB | 131,072 |

The hinge is what must share the GPU. The Metal Qwen3-TTS lane loads beside the active LLM, outside `--gpu-budget-gib`, after a headroom check, and needs about 4.26 GiB.
- KS-33m leaves no room for it: TTS requests would get 503 while NemoChonk is loaded.
- KS-30.2m (30.20 GiB, KL 0.256, dNLL +0.205) leaves room for it without vision.

If NemoChonk must coexist with Qwen3-TTS, take KS-30.2m. Otherwise take KS-33m; chat agreement does not separate the two (84.2% against 83.3%, about 2 of 240 IDs), and text KL does.

Confidence is moderate:
- The ranking by KL held across five rounds and the held-out `ood` rows.
- The absolute numbers rest on 4,608 eval and 240 chat IDs.
- The allocation depends on the calibration text, and the 6–7-point chat gap to uniform q3 at equal KL is not explained.

Before converting, add chat-format calibration from different prompts (the model's own reasoning text) and recheck chat agreement.

### Reproducing

With `S="build/venv/bin/python -I tools/nemochonk_quant_study.py"` and `--model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL` on each command:
- **Setup.** `$S sizes`, `$S chat-baseline --max-new 48`, then `$S calibrate` (8,192 IDs, about 3 minutes; writes `usage.json` and `usage_halves.json`).
- **Round 1.** `$S eval --round 1`
- **Round 2.** `$S eval --round 2 --only "E-mxfp4/R-q4c,E-mxfp4/R-q4c-gdp8,E-q3g64c,E-q3g128c,E-q2g128a,KS-31,KS-33,prune20/q3g128c"`
- **Round 3.** `$S eval --results results_round3.json --only "E-mxfp4/R-q4c,E-q3g128c,E-q2g128a,KS-30.2,KS-31,KS-33,prune20/q3g128c"`
- **Round 4.** `--only "KS-30.2s,KS-30.2m,KS-33s,KS-33m"`
- **Round 5.** `--only "E-mxfp4/R-q4,KS-33m/R-q4,KS-33m"`

Results go to `build/nemochonk-study/`, which is not committed.

Quench files are read with `git show` at a pinned commit, and the stdlib and pydoc texts come from CPython 3.15.3. The script warns when a row's text hash differs from the published one.

Rounds 1 and 2 were calibrated on the first four calibration rows only, so rerunning their usage-based candidates (`mix-*`, round-2 KS and prune20) now gives different allocations. Their `src/tokenizer.c` row was read before #239 changed the file past its first 512 IDs; the identical round 2 and 3 numbers confirm that the row is unchanged.

Run `eval` with `--only`: the full default set (16 policies with the head ablations) has not been run in one pass, and its memory is unmeasured.

### Tried and dropped

| Idea | Size | Result | Verdict |
| --- | ---: | --- | --- |
| MLX zero-exact rounding at 2 bits (q2g64) | 29.08 GiB | KL 1.21 | far worse than a free bias |
| q2g32 | 34.33 GiB | KL 1.33 | worse than q2g64 despite lower weight MSE |
| Hand allocation: top 29% of experts at q3, the rest q2g64 | 32.1 GiB | KL 0.59 | |
| Hand allocation: top 14.5% at q4 | 32.1 GiB | KL 0.75 | |
| First and last four MoE layers at q3 | 32.1 GiB | KL 1.03 | |
| MXFP4 for the rest | | KL 0.086 against 0.057 | |
| Clip search on the rest | | no gain | |
| Square-root or mean smoothing of usage | | within 0.005 KL of raw | mean kept as a hedge |
| Clip search on the rest (`q4c`) | | 0.1559 against 0.1550 under KS-33m | plain MLX-rule q4 kept |
| Pruning the 20% least-used experts | 30.1 GiB | KL 0.161 | chat agreement 79.6%; not recommended without chat-format calibration |
| Head at q4g64 | −0.19 GiB | up to +0.017 KL | kept q6g64 |

### Still uncertain without CUDA

- There are no reference logits from vLLM. The oracle's absolute accuracy, and so the study's baseline, rests on consistency and A/B evidence, not on a comparison.
- The served path's own rounding (MXFP8 activations, FP8 KV) is emulated. Its KL of 0.0074 is small beside every candidate.
- Sparse attention selection past 2,048 positions is untested against the official implementation, and the study never engaged it.
- MTP acceptance and vision quality under requantisation are not measured. Their sizes are.

## Latent MoE on Metal (`src/nemochonk_moe.*`)

Step 4 of [Next: Metal](#next-metal). These are the kernels and the Metal-free emit helpers for one MoE block. They are not yet wired into a NemoChonk engine. "Matches" below means agreement with Quench's own Python oracle (`tools/nemochonk_reference.py`), not with Mistral's implementation.

### Kernels

One block takes the three F32 residual streams twice: at the block input, which the shortcut reader reads, and after the mixer's write, which the shared expert's reader reads. It returns the F32 update `routed + shared` for the stream writer (step 5).

| Op | Work | Grid |
| --- | --- | --- |
| `ncm_read_norm` ×2 | `Σ sigmoid(read_s) · stream_s`, then RMSNorm times the norm weight, to BF16: the router and latent input `sc` and the shared expert's input `xf` | (1, rows), 256 threads |
| `ncm_router_logits` | F32 gate logits from the q8g64 gate, with each weight exactly `fma(code, s, b)` (as `s·Σqx + b·Σx`) | (E / 8, rows / 8), 128 |
| `ncm_route` | sigmoid, top 10 by score plus bias (the lowest expert ID on equal keys), weights = score / sum × 3.16 | (1, rows), 512 |
| latent down | `sc` → 768 (q4g64) | `q35_affine_linear` up to 8 rows, `affine_staged_q4` above |
| `ncm_expert_up`, `ncm_expert_down` (decode, 1–8 rows) | one slot per simdgroup row set, as in the layout spike: up with `relu(16 tanh(x/16))²` into an F32 hidden layer, then down into F32 `[slots, 768]` | (4096 / 16, slots) and (768 / 4, slots), 128 |
| `ncm_plan`, `ncm_pack` (prefill) | count slots per expert, lay each expert out in 16-row tiles and runs of up to four tiles, gather the latent rows | one 512-thread group; (slots) |
| `ncm_expert_mm` ×2 (prefill) | one expert matrix over a run, on the matrix units: each simdgroup owns 16 rows; the threadgroup decodes 64 channels × 64 inputs of the run's expert into a double-buffered BF16 tile. Up writes `bf16(act(·))`, down F32 | (N / 64, run bound), 128 |
| `ncm_combine_norm` | the weighted sum of the ten expert outputs (through `pos` in prefill), then the latent RMSNorm, to BF16 | (1, rows), 256 |
| latent up, shared expert | 768 → 3,072; 3,072 → 4,096, `ncm_act`, → 3,072 (all q4g64) | as latent down |
| `ncm_add` | routed + shared in F32 | |

- **3-bit tile decode.** `ncm_mm_accumulate` follows `staged_accumulate` (`src/staged.metal`). Each thread decodes 32 codes of one channel from B words with `ncm_code<B>`, which joins a code that crosses a word, so 2-, 3- and 4-bit experts share one kernel, branching once per run on the expert's width. `affine_projection` and `staged` read whole codes per word (6 bits excepted), so neither fits the 3-bit stream.
- **Grouping.** 16-row tiles, because 5,120 slots over 512 experts average 10 rows an expert at 512 tokens. Each expert pads to whole tiles: at most `(⌈slots/16⌉ + min(E, slots))` tiles and `⌈slots/64⌉ + min(E, slots)` runs. The order of rows within an expert comes from threadgroup atomics and is not fixed. A row's result does not depend on it: the forced-routing check below gives bit-identical rows.
- **Precision.** Gate logits, routing weights, the expert hidden layer in decode, the expert outputs and their sum are F32. Activations between kernels are BF16: `sc`, `xf`, the latent, the normed latent, the shared hidden layer, the routed and shared outputs, and the expert hidden layer in prefill. Matrix-unit kernels (`ncm_expert_mm`, `affine_staged_*`) and `q35_affine_linear` round each weight to BF16; the router and the decode experts do not.
- **Limits.** `ncm_dims_check` takes up to 512 experts, top-k up to 16, a latent that is a multiple of 256 up to 1,024, and 1–4 streams. Matrices other than the routed experts must be q4g64 or q8g64.
- **Ops per block.** 13 for decode (`NCM_OPS_DECODE`), 15 for prefill (`NCM_OPS_PREFILL`).

### Checks

```
make nemochonk-moe-unit-test            # model-free; part of portable-test
make nemochonk-moe-fixture              # CPU: oracle through block 4 on 512 IDs, ~2 min, writes 2.6 GB
quench-build gpu --consumers-paused -- make nemochonk-moe-gpu-test
```

**Unit test.** It checks dimensions and refusals, the expert table's offsets and 16-byte alignment, the scratch sizes and grouped bounds, and the signature table against the `.metal` source. It also checks the decode and prefill op lists, their grids and parameters, and the barrier plan. It passes on Linux under `make portable-test`.

**Fixture.** `tools/nemochonk_moe_fixture.py` runs the oracle on 512 IDs of mixed text (prose, code, French and German, numbers) through block 4. It captures MoE blocks 3 (after attention) and 4 (after GDP): the streams at both read points and the oracle's update with the checkpoint's weights. Then it requantises:
- **Routed experts.** All 512 per layer, from MXFP4, by expert ID mod 3: q2g128a, q3g128c and q4g128c (the study's free affine with clip search). Real allocation comes from the knapsack later. They are packed in the layout settled on `spike/nemochonk-expert-layout` (its `docs/nemochonk.md` "Expert layout"; not on main yet).
- **Gate** q8g64. **Latent projections and shared expert** q4g64 by MLX's rule, from the BF16 source as the study's requantising policies do (FP8 qscales dropped).

It reruns the oracle's own MoE pieces in `run_blocks`' order (`_read`, `rms_norm`, `_route`, `_experts`, `_dense`). The weights are dequantised exactly, as `code · scale + bias` in F32. The reader outputs are rounded to BF16 as the kernels store them. Without that rounding, 10 of 512 rows (block 3) and 17 (block 4) change their top 10.

**GPU results** (M5 Max; max |Metal − oracle| / max |oracle| over the update; both blocks):

| Check | Worst | Gate |
| --- | ---: | ---: |
| Routing, every prefill and decode case | one row of block 4's 512 differs, in prefill and in decode (oracle margin 9.0e-6 between the 10th and 11th key); block 3 none | differences only below a 1e-4 margin |
| Routing weights (rows with the same top 10) | 7.8e-5; worst row 1.7e-4 of its largest weight | 1e-3, rows too |
| Prefill update: 512 rows, and 1, 9, 16, 17 and 100 | 0.44% (block 4, 1 row); worst row 0.85% | 1%; rows 2% |
| Decode update: every row alone, and 4- and 8-row batches | 0.27%; worst row 0.79% | 1%; rows 2% |
| Forced routing: one row repeated 100 and 200 times (2 and 4 runs an expert) | 0.39%; all rows bit-identical | 1% |
| Router bias dropped, against the oracle without the bias | 0.22%; worst row 1.09% | 1%; rows 2% |
| Negative control: 3-bit experts in the split layout | 32–98% | must exceed 10% |
| Negative control: router bias dropped | 96–99% of rows move, 100% match the oracle's choice without bias; update 5.9–6.9% | rows move, update misses 1% |

- **Per row.** "Worst row" is a row's max |Metal − oracle| over the largest value of that row's update or of either part (routed, shared), which can cancel in the sum.
- **Reader output.** Of 1,572,864 BF16 reader outputs, 53 (block 3) and 8 (block 4) differ from the oracle's rounding of its F32 value. Block 4's differ by 1 ulp. Block 3's reach 21 ulps on values near zero, where the three streams cancel. One such element moves a logit by about 1e-4, which is what the routing-weight error and the near-tie are made of.
- **Coverage.** Slots at 2/3/4 bits: 1,681/1,693/1,746 (block 3) and 1,575/1,783/1,762 (block 4), the same in prefill and decode. 504 and 498 experts are used. The most rows on one expert is 47 and 113, so block 4 takes the multi-run path on real routing as well.
- **Decode against prefill** (not gated): 0.31–0.34%.
- **Gap to the checkpoint's own weights** (MXFP4 experts, FP8-rounded shared expert, F32 input): max 12.1% and 19.6%, RMS 28% and 19% of the update's RMS. This is the ID-mod-3 requantisation, a third of it at 2 bits, not a kernel error.
- **Timing (not tuned).** The block replayed in one command buffer, GPU time per copy:

| Rows | Block (ms) | Routed experts (ms) | One submission (ms) |
| ---: | ---: | ---: | ---: |
| 1 (decode) | 0.18 | 0.058 | 0.31–0.33 |
| 4 (decode) | 0.39–0.40 | 0.20–0.21 | 0.51–0.53 |
| 160 (prefill) | 5.4–5.8 | 5.0–5.3 | 5.6–5.9 |
| 512 (prefill) | 7.6–7.7 | 6.1–6.4 | 7.8–7.9 |

The replays repeat the same rows, so in decode the same ten experts stay warm. Each of the 512 rows decoded alone, one command buffer each, has a median of 0.32 ms with submission included.

- **Decode experts.** 58 µs for one token's ten experts sits on the layout spike's bytes line (45–64 µs at 2–4 bits), with a third of the slots at 4 bits here. The other 0.12 ms of the decode block reads about 17 MB (gate, latent projections, shared expert) and is not at the bandwidth line: `q35_affine_linear` and five small kernels.
- **Prefill experts.** 512 rows read 1.29 GB of expert weights if each is read once. That is 2.6 ms at 500 GB/s; the kernels take 6.4 ms. Each run rereads its expert, and a run of one tile leaves three of four simdgroups idle.
- **Projection,** from the same-row replays: over 28 MoE layers, about 5 ms of a decoded token's time is MoE (1.6 ms of it routed experts), and 512-token prefill is about 0.22 s.

### Tried and dropped

- **BF16 gate logits** (`q35_affine_linear`, or `nh_moe_route`'s BF16 rounding). Not built. The keys' smallest 10th-to-11th margins in the fixture are 6.4e-7 and 7.4e-6, below BF16's resolution of the logits. So the router keeps F32 logits and exact weights.
- **The staged q8 kernel's F32 split-K partials for the prefill router.** Not built. Its BF16 weight tiles would make prefill and decode pick differently at near-ties. The router kernel is the same for both.
- **32-row tiles,** as Gemma 4 and Nemotron-H group. Not built. At an average of 10 rows an expert they would pad 3.2× against about 1.6× for 16-row tiles.
- **The existing plan kernels** (`gemma4_moe_plan`, `nh_moe_plan`). They hold 256 experts in threadgroup memory and loop every slot per expert. `ncm_plan` counts with threadgroup atomics for up to 1,024 experts.
- **Reference on the F32 reader output.** Measured in the fixture as a diagnostic: routing on the F32 reader output instead of its BF16 rounding moves 10 (block 3) and 17 (block 4) rows' top 10. The reference therefore rounds the reader output as the kernels do, and the fixture prints the count.
- **Tighter gates, changed after measuring.**
  - Routing weights at 1e-4. The worst row reached 1.7e-4, from reader outputs that land on a neighbouring BF16 value. The gate is now 1e-3.
  - Rows at 1%. The worst row reached 1.09% on the bias-dropped routing and 0.85% on the real routing. About five BF16 roundings (5 × 2⁻⁹ ≈ 1%) can stack on one element. The row gate is now 2%; the block-wide gate stays 1%.
- **Negative control gate of 10× the tolerance on the router-bias control.** The first GPU run failed it: dropping the bias moved 96–99% of the rows' selections, yet the update missed by only 5.9% and 6.9%. The shared expert is unchanged and the routed weights still sum to 3.16. The gate is now that the selections move and match the oracle's own choice without the bias, and that the update fails the 1% tolerance. The routed output alone misses by 8.5–10.3%. The layout control keeps the 10× gate.
- **Not tried.**
  - Fusing the up and down expert matrices per run, so the BF16 hidden layer (104 MiB at 512 rows) never reaches memory.
  - Wider runs for hot experts, and splitting a run's columns over the idle simdgroups.
  - Fusing the stream readers or the shared expert's activation into neighbours.

### What the adapter and converter need

- **Expert buffers, one set per MoE layer** (28):
  - **Codes:** `U32`, experts in ID order. Each expert holds up `[4096, 768·b/32]` then down `[768, 4096·b/32]`, each row one LSB-first stream in little-endian words. That is 196,608 / 294,912 / 393,216 words a matrix at 2 / 3 / 4 bits.
  - **Scales:** `BF16`; per expert, up scales `[4096, 6]`, up biases, down scales `[768, 32]`, down biases: 98,304 values (196,608 bytes) an expert.
  - **Table:** `U32 [512, 5]`: bits, up code word, up scale index, down code word, down scale index. `ncm_expert_table` builds it from the widths, so the converter can store either the table or the widths (`U8 [512]`) and let the adapter build it.
  - **Alignment, required:** the MoE kernels read expert codes, scales and the gate through aligned `uint`, `ushort` and `bfloat` pointers (no byte-aligned `FileWord` reads), so these tensors must start on 16 bytes. Every expert's codes and scales are multiples of 16 bytes, so each record stays aligned. Offsets fit 32 bits up to 4-bit experts.
  - **Metadata:** record the layout and group in the safetensors metadata, for example `"expert_layout": "lsb-stream-u32/g128/bf16-scale-then-bias/record5"`.
- **Rest of the block.** Gate q8g64; `router_biases` F32 `[512]`; `routed_expert_down_proj`, `routed_expert_up_proj` and the shared expert's `w1`, `w2` q4g64 from the BF16 source; `routed_expert_norm`, `ffn_norm`, `shortcut_moe_pre_norm` BF16. The kernels read the 3-wide read logits (`shortcut_moe_reader`, `ffn_connection.reader`, stored BF16) as F32, so the converter widens them.
- **Wiring.**
  - Keep the block-input streams until the MoE runs. The mixer's write must go to a second stream buffer (or the shortcut read must run before the mixer).
  - The update `out` is F32 for the stream writer.
  - Decode and MTP verify (up to 8 rows) use `NCM_DECODE`, longer chunks `NCM_PREFILL`. The block has no state, so rollback needs nothing.
- **Memory plan.** `ncm_scratch_size` gives the scratch. At a 2,048-row chunk the grouped buffers dominate: 28,672 packed rows, with a hidden layer of 224 MiB, outputs of 84 MiB and gathered latents of 42 MiB; 424 MiB in all (181 MiB at 512 rows). `src/plan_mistral5.c` should take these numbers when the adapter lands. Decode scratch at 8 rows is 2.0 MiB.

## Next: Metal

1. **Converter** (Python tooling, output in `~/models/<name>`). It requantises to the [recommended format](#recommendation) (experts mixed 2/3/4-bit by router usage at 2.87 bpw, the rest at 4 bits), folds the fp8 qscales and packs each layer's experts into one buffer. It writes 16-byte-aligned tensors and its tensor list from `m5_expected_tensors`.
2. **GDP mixer:** short causal convolutions on q, k and v, then the gated DeltaProduct recurrence with three Householder steps per token. That means a chunked prefill kernel and a one-token decode kernel over the fp32 state, plus the Mamba2-style output gate and norm. This is new; Qwen3.5's gated delta rule has one step per token.
3. **Sparse attention:** a NoPE MQA with one 256-wide KV head and 16 query heads. The DSA indexer scores every cached key with four 128-wide heads and keeps the top 2,048, and attention runs over those. Qwen4's index-block selection may be reusable.
4. **Latent MoE:** done as kernels; see [Latent MoE on Metal](#latent-moe-on-metal-srcnemochonk_moe). Still to do: wiring it into the engine.
5. **Wide residual:** three streams with per-branch read logits, retention and write logits, and the readout before the final norm.
6. **MTP head** (depth 3 in `params.json`), then the vision encoder.

Check each kernel against the [Python oracle](#python-oracle-toolsnemochonk_referencepy) (`--dump`) before any speed work.
