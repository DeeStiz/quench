# Mistral 5 NemoChonk

NemoChonk Nano 95B-A7B Preview is a Mistral 5 hybrid: 40 blocks of Gated DeltaProduct (GDP) linear attention or sparse one-KV-head attention, each with a dense or latent-MoE feed-forward, three residual streams, a one-layer MTP head and a Pixtral-style vision encoder. vLLM calls the layout `mistral_large5`. Quench reads it in C, and a C/Metal [engine](#engine) runs the [converted checkpoint](#converted-checkpoint) (text only, no MTP yet). A Python CPU oracle and a requantisation study (below) picked the converted format and gate the engine.

## C reader, tokenizer and memory plan

This step adds everything that needs no GPU: the family registration, a checked reader for Mistral's consolidated format, the tekken tokenizer, the v15 chat format and a memory plan with requantised variants. It was written from the mistral-common and vLLM (`mistral/Mistral5-NemoChonk-Preview` @`16916ca8`) sources, read only.

The checkpoint is `~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL`: `params.json`, `consolidated.safetensors.index.json` with four shards, and `tekken.json`. There is no `config.json`.

### Detection

A directory with `params.json` and no `config.json` is a Mistral consolidated checkpoint. Its model type is the one vLLM derives (`transformers_utils/configs/mistral.py`): `mistral_large5` when `params.json` has a non-empty `hybrid_layer_pattern` and `gdp` block, nothing otherwise.

- `qd_load_model_config` (`src/model_family.c`) returns `config.json`, or `params.json` for a consolidated checkpoint. `qd_detect_arch`, `qd_plan_open`, `quench check` and the tokenizer use it.
- The family row (`QD_ARCH_MISTRAL5`, capabilities chat and tools, tokenizer quirk `QD_TOK_TEKKEN`) is marked `consolidated`: it matches only the derived type, so a `config.json` that says `mistral_large5` is not claimed. A consolidated checkpoint without the hybrid pattern (Mistral Large 3 or 4, for example) is reported unsupported.
- `src/checkpoint.c` reads `consolidated.safetensors.index.json` when there is no `model.safetensors.index.json`, and sorts tensors into backbone, MTP (`mtp_*`) and vision (`vision_encoder.`, `patch_merger.`, `pre_mm_projector_norm.`, `vision_language_adapter.`). An unknown namespace is refused.
- A folder with `quench_nemochonk.json` is the [converted checkpoint](#converted-checkpoint): `src/checkpoint.c` reads its `model.safetensors.index.json` with the consolidated names (`tok_embeddings.` and `output.` prefixes for the packed embedding and head), and its `__pad__.<n>` alignment tensors fill the payload without becoming tensors. The [engine](#engine) (`src/adapter.c` row) opens only this format and refuses the original with a "convert it first" message.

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

`build/quench check MODEL` plans the original checkpoint as stored, and the variants beside it. A converted folder is planned as the engine binds it: its trunk mapped in place except for the [token embedding rows](#token-embedding-memory), no requantisation options, and no MTP head, KV or verify checkpoints because the engine does not load the head yet ("drafts none"). `--expert-bits B --rest-bits B --no-vision --no-mtp` plans one variant directly; other families refuse those options. The bit counts are effective bits per weight, scales included.

- **Weights as stored:** the shared binder over the backbone and vision components; the MTP head counts as draft weights. In the preview's shards 60,616 of the 60,861 tensors (58.26 GiB) start at offsets that are not 16-byte aligned, so the binder plans copies of 56.52 of the 57.20 GiB of trunk and vision weights instead of mapping them in place. A converted checkpoint should align them.
- **Weights requantised:** tensor by tensor from the index. Routed experts are planned at the expert bits (their old scales dropped). BF16 matrices of at least 256 × 256, except the router gate, are planned at the rest bits, and the fp8 qscale tensors are dropped (the converter requantises the BF16 source). Everything else stays as stored. The largest buffer is one layer's experts or the unembedding.
- **State:** GDP recurrent state `[24 heads, 64, 128]` fp32 plus three-position BF16 convolution tails, 32 layers, each buffer rounded to whole pages, plus the engine's ID, logit and argmax buffers: 29.4 MiB at a 2,048-row chunk. With the MTP head planned, the GDP verify checkpoints of `1 + depth` rows are added (108.4 MiB at depth 3).
- **KV, per position:** BF16 K and V for the one KV head of each attention layer (1,024 bytes × 8), fp8 indexer keys with an fp32 scale (132 bytes × 8), and the MTP layer's own pair when the head is kept. That is 10,404 bytes a position with MTP: 0.64 GiB at 65,536. `m5_state` also gives vLLM's fp8 KV row (528 bytes), which the CLI does not offer yet; NVFP4 KV is refused.
- **Scratch** comes from the same graph builder as the engine. The planner calls `nk_take_scratch` on a counting pool for a full chunk ending at capacity. [Reusing buffers and banding scores](#scratch-reuse) holds scratch at 480,788,480 bytes for a 2,048-row chunk at both 65,536 and 131,072 positions.

At 65,536 positions and a 2,048-row chunk, `quench check` plans 34.03 GiB for the converted checkpoint with the default copied drafts (32.77 weights, 0.25 state, 0.56 KV, 0.45 scratch). This leaves 3.4 GiB of the M5 Max's 37.44 GiB working set. On December 20, 2026 `build/plan_probe` measured 36,538,466,304 bytes at open and 36,538,728,448 after a 4,100-ID prefill and 64 output IDs, 592 KiB and 848 KiB above the plan. The copy save buffers account for the 0.22 GiB of state over the [earlier plain-decoding measurement](#token-embedding-memory).

The original's variants stay estimates. On the 48 GiB M5 Max (37.44 GiB working set), at capacity 65,536 and BF16 KV, with the scratch and state above (the head priced at q8g64 when requantised, as the converter writes it):

| Weights with MTP head (GiB) | Total (GiB) | Verdict | Longest context with room | Variant |
| ---: | ---: | --- | ---: | --- |
| 58.95 | 60.16 | does not fit | – | as stored, MXFP4 experts, BF16 rest, vision, MTP |
| 47.46 | 48.50 | does not fit | – | experts 4.25, rest 4, no vision, no MTP |
| 35.50 | 36.71 | tight | – | experts 3, rest 4, MTP |
| 29.08 | 30.12 | fits | 131,072 | experts 2.5, rest 4, no vision, no MTP |
| 30.06 | 31.28 | fits | 131,072 | experts 2.5, rest 4, MTP |
| 30.84 | 32.05 | fits | 131,072 | experts 2.5, rest 4, vision, MTP |
| 25.40 | 26.62 | fits | 131,072 | experts 2, rest 4, vision, MTP |

The stored checkpoint still exceeds the working set by more than 22 GiB. Under the smaller scratch plan, uniform 3-bit experts and 4-bit remaining weights with MTP move from 37.67 GiB to 36.71 GiB at 65,536 positions. That leaves only 0.73 GiB of headroom. The 2.5-bit variants fit through 131,072 positions in the planner. These projections do not establish MTP, vision or quality support.

### What is refused or left out

- Generation from the original checkpoint: the engine runs the [converted checkpoint](#converted-checkpoint) only (served via [`quench-server --alt-model`](#chat-server)).
- Image input: the vision encoder is checked and planned, but chat refuses image parts.
- Structured output: `tekken.json` also has a `json_schema` setting (`response_format`). The renderer writes only `reasoning_effort`.
- Continuing a final assistant message (mistral-common's `prefix`) is refused, as a conversation must end on a user or tool turn.
- Tool schemas are not validated as Draft 7 JSON Schema. A tool without `parameters`, which mistral-common refuses, is written with `{}`.
- Tool arguments with `NaN`, `Infinity` or integers past 64 bits are not JSON to jansson, so they are written as a string where Python would keep the number.
- Sampling defaults (temperature 0.7, top-p 0.95) are provisional.
- MTP drafting: the family has no MTP capability, so `--mtp N` is refused; the converted plan leaves the head out.

### Checks

| Command | Where | What |
| --- | --- | --- |
| `make portable-test` | Linux | `build/mistral5_config_test` writes a tiny consolidated checkpoint and checks parsing, refusals by field, detection, the tensor check (and four broken checkpoints), requantised bytes, state and the plan; `quench check` on it. It also writes a tiny converted checkpoint (padded shard, expert tables) and checks detection, the tensor and table checks, the plan as stored, and seven refusals (format, a 6-bit entry, a bad table record, a missing quant entry, short expert codes, vision, an unindexed gap) |
| `make model-family-test provider-policy-test` | Mac | registry rows, params.json detection and look-alikes |
| `make mistral5-check` | Mac | the real `params.json` and all tensors, then `quench check` |
| `make nemochonk-converted-check` | Mac | the converted folder: `quench_nemochonk.json`, all 1,990 tensors and every expert table, then `quench check` |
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
- **Arithmetic.** All in float32. Tensors the checkpoint pairs with a `qscale_weight` (the eight attention layers' `wq`, `wk`, `wv`, `wo`, indexer `wq_b`, shared experts, dense FFNs) are rounded to FP8 E4M3 with those 1 × 32 power-of-two scales, as the official loader does; `--no-fp8-weights` turns that off. GDP projections stay BF16. `--served` adds what vLLM's serving path does on top: dynamic MXFP8 activations, BF16 residual streams and FP8 KV. `--fp8-index-keys` (`Options.fp8_index_keys`) rounds the indexer keys to FP8 E4M3 with a power-of-two scale per position, the Metal cache format; `--served` does not include it.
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
- The indexer's top-k breaks ties by the lower position (a stable descending sort). `torch.topk` left their order unspecified, and exact ties are common: a key whose four head products are all negative scores 0. This changes nothing below 2,048 positions, so no study number moves.
- The serving path's rounding (MXFP8 activations, BF16 streams, FP8 KV) is emulated, not bit-exact.
- MTP and vision are absent.

## Requantisation study (`tools/nemochonk_quant_study.py`)

The stored checkpoint [plans at 60.16 GiB](#scratch-reuse). The study fake-quantises weights inside the oracle and measures each candidate against the unmodified model (base: MXFP4 experts, FP8-rounded qscale weights, BF16 rest).

### Method

- **Data.** Local, deterministic and licence-clear; each row's SHA-256 is recorded in the results.
  - Eval: 9 rows of 512 IDs, 4,608 positions in all. Prose: three rows (pydoc topics and `docs/memory-planning.md`). Code: `Lib/fractions.py` and `src/tokenizer.c`. Data: synthetic JSON, CSV and arithmetic. Held out by kind (`ood`): CPython's Japanese `cjkencodings` samples, `src/delta.metal` and three `mk/*.mk` files. No Japanese, Metal or Make text is in calibration.
  - Calibration: 16 other rows, 8,192 IDs. More pydoc and stdlib, Quench C and docs, Chinese and Korean samples, synthetic data and LaTeX-style maths.
  - Chat: 5 prompts at effort low with the base model's 48-token greedy continuations, scored teacher-forced. Rounds 1 and 2 used the first 6 eval rows and 4 calibration rows (2,048 IDs).
  - Chat calibration (rounds 6 and 7): `CHAT_CALIB`, 96 prompts unlike the five above (24 each of coding, maths, general and tool calls with one or two of six tool schemas), alternating effort low and high. The base model's greedy continuations, at most 64 IDs: 6,092 generated IDs after 5,170 prompt IDs, 11,262 in all. The generated IDs are committed in `tools/nemochonk_chat_calibration.json`. 80 of the 96 rows stop inside `[THINK]`; 16 reach the reply, and 5 end it (one code answer and four tool calls). So this is mostly reasoning openings.
  - Held-out chat (rounds 6 and 7): `CHAT_HELDOUT`, 12 more prompts (3 per kind, effort alternating), 48-token continuations, 576 IDs. The prompts are in neither calibration set, but the three tool prompts reuse the calibration's tool schemas.
- **Metrics.**
  - Mean KL(base ‖ candidate) per position, top-1 agreement and the change in NLL (dNLL).
  - Chat agreement: the share of the 240 continuation IDs whose argmax matches, and each prompt's first miss. From round 6 also the mean KL on those positions, and both numbers on the 576 held-out chat IDs.
  - The noise floor is the served-path emulation: KL 0.0074, top-1 97.2%. Gaps under about 0.01 KL do not rank.
- **Formats.** Quench's affine encoding (b-bit codes, a BF16 scale and bias per group, b + 32/g bits per weight) or OCP MXFP4 at 4.25. Name suffixes:
  - none: MLX's `mx.quantize` rule, which keeps zero exact.
  - `x`: that rule with a clip search.
  - `f`: a free min-max bias.
  - `c`: free, with a symmetric clip search (1.0 to 0.6).
  - `a`: free, with the low and high ends shrunk independently.

  A free bias is the same storage, so the kernels do not change. All suffixes are converter choices.
- **Rest of the model (R).** `q4` and `q4c`: GDP, attention, shared, dense, latent and indexer matrices and the embedding at q4g64; router, decay, beta and indexer weights at q8g64. `mx`: MXFP4 instead of q4. The head is q6g64. Sizes are text-only; the MTP head adds about 0.89 GiB and vision about 0.87 GiB, each at q4g64.
- **Router usage.** For every (layer, expert), the summed routing weight over the calibration rows. Rounds 6 and 7 add the chat rows' usage to the text's (`usage.json`), weighted and with or without the prompts; routing is causal, so the continuations' usage is the full rows' minus the prompts'. The KS candidates allocate expert bits by a greedy knapsack: upgrade the expert with the largest usage × weight-MSE drop per added bit, over the ladder q2g128a (2.25 bpw, relative MSE 0.122), q3g128c (3.25, 0.036), q4g128c (4.25, 0.0097). The MSEs come from 64 real experts of layer 17. `prune20` stops the router choosing the 20% least-used experts.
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

Rounds 6 and 7 (chat-format calibration; same 9 eval rows and 5 chat prompts, plus 12 held-out chat prompts). All KS rows use the R-q4 rest. `E-q3g128c` carries the q4c rest, which made no measurable difference under KS-33m; `E-q3g128c/R-q4` was not run.

| Candidate | Usage | GiB | KL | Top-1 | dNLL | KL ood | Chat | Chat KL | Held-out chat | Held-out KL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E-q3g128c | | 36.96 | 0.1574 | 86.9% | +0.120 | 0.104 | 90.4% | 0.089 | 88.0% | 0.100 |
| KS-33m/R-q4 | text | 33.00 | 0.1550 | 86.8% | +0.116 | 0.141 | 83.3% | 0.184 | 81.4% | 0.324 |
| KS-33mc/R-q4 | text + chat rows | 33.00 | 0.1888 | 85.6% | +0.147 | 0.161 | 90.8% | 0.133 | 84.7% | 0.207 |
| **KS-33mg/R-q4** | text + chat continuations | 33.00 | 0.1812 | 85.3% | +0.138 | 0.155 | 87.9% | 0.138 | 83.5% | 0.206 |
| KS-33mh/R-q4 | text + ½ chat rows | 33.00 | 0.1756 | 85.7% | +0.138 | 0.154 | 89.6% | 0.135 | 84.5% | 0.233 |
| KS-33mq/R-q4 | text + ¼ chat rows | 33.00 | 0.1693 | 86.1% | +0.131 | 0.148 | 87.5% | 0.140 | 83.5% | 0.246 |

The two unchanged rows reproduce round 5 and round 3 exactly. Held-out chat by effort and kind (round 7 only): every chat-calibrated candidate agrees on 88–89% at effort high (KL about 0.10) and 78–80% at effort low (KL 0.32–0.39); general prompts are the weakest kind (73–75%, KL 0.50–0.64) and maths the strongest (86–88%, KL 0.07). One held-out ID is 0.17 points.

Head precision, measured on E-q2g64 and KS-31: q4g64 adds 0.008–0.017 KL for 0.19 GiB, and q8g64 changes nothing measurable over q6g64. The head stays q6g64.

### Findings

- **Rounding matters most.** At 2 bits the converter's choice matters more than group size. A free bias with an asymmetric clip at g128 (2.25 bpw, KL 0.67) beats MLX's zero-exact rule at g64 (2.5 bpw, KL 1.21) and g32 (3.0 bpw, KL 1.33). At 3 bits the free clip drops KL from 0.235 to 0.188 at the same size.
- **Weight MSE mispredicts KL.** MLX q2g32 has lower weight MSE than q2g64 (0.148 against 0.174) yet higher KL. Treat the knapsack's cost model as a heuristic.
- **The rest costs about 0.05 KL.** Every candidate carries the 4-bit rest: about 0.05 KL and 8 points of top-1 even with MXFP4 experts. MXFP4 for the rest is worse than q4g64 (0.086 against 0.057). GDP projections at q8 cut it to 0.039 for 0.91 GiB more. The clip search on the rest does not help: 0.0522 against 0.0513 with MXFP4 experts and 0.1559 against 0.1550 under KS-33m, within noise. It does move single chat tokens: with plain q4 the misses at token 3 of prompts 1 and 5 move to tokens 21 and 23.
- **Usage-based bits help, but the hot set depends on the text.** At 33 GiB the knapsack reaches the KL of uniform q3g128c, which needs 37 GiB. The earlier hand rule (top 29% at q3) was much worse at 32 GiB (0.59). But the two calibration halves (even and odd rows) agree only loosely on each layer's top-29% set: median Jaccard 0.37 (0.28–0.43), so about 54% of one half's hot experts are hot in the other, against 29% by chance. Widening calibration from 2,048 to 8,192 IDs moved KS-31 from 0.263 to 0.234 on the same six rows. Smoothing the usage changes the allocation a lot (KS-33m puts 7,984 experts at q3 against KS-33's 5,546) but not the result (within 0.005 KL).
- **Chat agreement lags KL for calibrated formats.** At equal KL, uniform q3g128c agrees on 90.4% of the chat IDs and KS-33 on 84–85%. Calibration has no chat-format or reasoning text. Several first misses are near-ties in the base model (top-1/top-2 margins of 0.05–0.2 nats). Others are not: 0.85–1.03 nats at token 3 of prompts 1, 3 and 5, which even MXFP4 experts with a 4-bit rest miss, and 1.6 nats at token 21 of prompt 2.
- **Chat-format calibration trades text for chat.** The chat rows' hot set barely overlaps the text's: per-layer Jaccard of the top 29% is 0.29 median (0.18–0.40), against 0.17 by chance, while the chat rows' own halves agree at 0.71 (they are alike: reasoning openings over repeated templates). Adding them moves experts by one rung at nearly the same counts: 18% with the continuations alone (KS-33mg: 5,814 / 8,114 / 408) and 23% with the prompts too. On held-out chat, KL falls by about a third (0.324 to 0.206 for KS-33mg), half of the gap to uniform q3 (0.100). Agreement rises 2–3 points (81.4% to 83.5–84.7%), a third to a half of the gap to uniform q3 (88.0%). KL fell on all 12 held-out prompts under KS-33mg, and agreement rose on 7 and fell on 4. Without the prompt that carries the most KL ("Why is the ocean salty?" at effort low), KS-33m gives 84.5% and KL 0.219 and KS-33mg 86.6% and 0.126, so the gain is not one prompt (per-prompt KS-33m numbers from round 7b). Text KL rises by 0.014–0.034 at every weighting, ood included (0.141 to 0.148–0.161), so no weighting keeps text within 0.01 of KS-33m. The text eval rows come from the same kinds of source as the text calibration, which favours text-only calibration on that metric; the ood rise shows the loss is real but smaller. On the original 240 chat IDs the spread (87.5–90.8%) is within a few IDs and does not rank the weightings.
- **Pruning matched uniform q3 on text but lost chat agreement.** Pruning the 20% least-used experts and keeping the rest at q3g128c matched uniform q3g128c on text at 30.1 GiB, ood included (KL 0.161, ood 0.110). It had the lowest chat agreement (79.6%), so it changes behaviour the text set does not see.

### Recommendation

Requantise to **KS-33mg/R-q4**: 33.00 GiB text-only, with the experts' widths read from [`tools/nemochonk_alloc_ks33mg.json`](../tools/nemochonk_alloc_ks33mg.json) (SHA-256 `fef353421b5b993d14086fab9da11c34027cafe8cbfe7c5163e29c44e5ba9da8`).

| Part | Format | Count or bits per weight |
| --- | --- | --- |
| Routed experts, chosen per (layer, expert) by the mean-smoothed knapsack on 8,192 text IDs plus the 6,092 generated chat IDs | q2g128a | 5,814 |
| | q3g128c | 8,114 |
| | q4g128c | 408 |
| | average | 2.87 bpw |
| GDP, attention, shared, dense, latent and indexer matrices, and the embedding | q4g64, MLX's rule | |
| Router, decay, beta and indexer weights | q8g64 | |
| Head | q6g64 | |

The MTP head (q4g64) adds 0.89 GiB and the vision encoder 0.87 GiB.

The allocation file holds, for each of the 28 MoE layers, the oracle's block index, the checkpoint's `layers.N` index and 512 widths (2, 3 or 4) in expert order; that is the `U8 [512]` the [expert layout](#what-the-adapter-and-converter-need) takes. It also records the rungs, the budget and the calibration (row hashes, ID counts and the SHA-256 of the usage it was allocated from). `export-allocation` rebuilds the usage from its parts and writes it.

Against the unmodified model in Quench's own oracle (not Mistral's implementation, which has not been run), it loses KL 0.181 and 15% in perplexity (dNLL +0.138) on text, with top-1 85.3%. On the 576 held-out chat IDs it agrees on 83.5% with KL 0.206.

**Owner's choice: chat or text calibration.** Chat-format calibration did not reach uniform q3's chat agreement (88.0% held out, 90.4% on the original five). It closed half of the held-out KL gap and a third of the agreement gap. No weighting kept text KL within 0.01 of text-only calibration, so this is a trade:

| Allocation | File | Text KL | KL ood | Held-out chat | Held-out KL |
| --- | --- | ---: | ---: | ---: | ---: |
| KS-33mg (recommended) | `tools/nemochonk_alloc_ks33mg.json` | 0.181 | 0.155 | 83.5% | 0.206 |
| KS-33m (text only, as before) | `tools/nemochonk_alloc_ks33m.json` (SHA-256 `9100af308dcb8da2dd14249cb8cdd1a623b04f857f4e81cbc3b8dbe3767280ba`) | 0.155 | 0.141 | 81.4% | 0.324 |

KS-33mg is recommended because the server is a chat server: held-out chat KL falls by a third while text KL rises by a sixth. Among the chat-calibrated weightings the choice is one of composition, not measurement: KS-33mg and KS-33mc are tied on held-out KL (0.206 against 0.207), their text KL differs by 0.008 (under the 0.01 floor), and KS-33mc agrees on 7 more held-out IDs. KS-33mg is kept because it leaves out the prompts, much of which is the same six tool schemas repeated. If text and code matter more than chat, convert KS-33m instead; the converter reads either file.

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

If NemoChonk must coexist with Qwen3-TTS, take KS-30.2m. Otherwise take KS-33mg; chat agreement did not separate KS-30.2m from KS-33m (84.2% against 83.3%, about 2 of 240 IDs), and text KL does. KS-30.2m was allocated from text only and has no file; `export-allocation --budget 30.2 --chat-weight 1 --no-prompts --recipe KS-30.2mg/R-q4 --export …` writes its chat-calibrated version, which has not been evaluated.

Confidence is moderate:
- The ranking by KL held across five rounds and the held-out `ood` rows.
- The absolute numbers rest on 4,608 eval and 240 chat IDs.
- The allocation depends on the calibration text. Chat calibration closed half of the held-out chat KL gap to uniform q3 and cost text KL. The rest of the gap is not explained.
- The chat calibration and held-out rows are mostly reasoning openings (the first 48–64 generated IDs). Final answers, code blocks and tool-call output in chat format are barely sampled and not scored.
- The held-out chat set is 576 IDs from 12 prompts; one ID is 0.17 points. Under KS-33mg one prompt ("Why is the ocean salty?" at effort low: 24 of 48, KL 1.09) carries over 40% of the held-out KL; the gain holds without it.

### Reproducing

With `S="build/venv/bin/python -I tools/nemochonk_quant_study.py"` and `--model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL` on each command:
- **Setup.** `$S sizes`, `$S chat-baseline --max-new 48`, then `$S calibrate` (8,192 IDs, about 3 minutes; writes `usage.json` and `usage_halves.json`).
- **Round 1.** `$S eval --round 1`
- **Round 2.** `$S eval --round 2 --only "E-mxfp4/R-q4c,E-mxfp4/R-q4c-gdp8,E-q3g64c,E-q3g128c,E-q2g128a,KS-31,KS-33,prune20/q3g128c"`
- **Round 3.** `$S eval --results results_round3.json --only "E-mxfp4/R-q4c,E-q3g128c,E-q2g128a,KS-30.2,KS-31,KS-33,prune20/q3g128c"`
- **Round 4.** `--only "KS-30.2s,KS-30.2m,KS-33s,KS-33m"`
- **Round 5.** `--only "E-mxfp4/R-q4,KS-33m/R-q4,KS-33m"`
- **Chat rows.** `$S chat-generate` (all 108 prompts decoded together, one `Variant` each so block and expert reads are shared; 64 IDs per calibration prompt, `--max-new 48` for the held-out ones; 103 minutes, peak footprint 12.7 GB; resumable). `$S save-chat-rows` writes the committed `tools/nemochonk_chat_calibration.json`, which the later commands read when `chat_rows.json` is absent. Then `$S chat-calibrate` (12 minutes; `usage_chat.json`, its halves and `usage_combined.json`) and `$S chat-calibrate --prompts-only` (7.5 minutes; `usage_chat_prompts.json`). `$S mix-usage --chat-weight 1 --no-prompts --save usage_text_gen.json`, `--chat-weight 0.5 --save usage_text_chat50.json` and `--chat-weight 0.25 --save usage_text_chat25.json` write the mixes.
- **Round 6.** `$S eval --usage-new usage_combined.json --heldout --results results_round6.json --only "KS-33m/R-q4,KS-33mc/R-q4,E-q3g128c"` (22 minutes, peak footprint 14.1 GB).
- **Round 7.** `$S eval --usage-new "g=usage_text_gen.json,h=usage_text_chat50.json,q=usage_text_chat25.json" --heldout --results results_round7.json --only "KS-33mg/R-q4,KS-33mh/R-q4,KS-33mq/R-q4"` (19 minutes, 14.1 GB). Round 7b: `$S eval --heldout --rows 1 --results results_round7b.json --only "KS-33m/R-q4"` for KS-33m's per-prompt held-out numbers (its aggregate reproduces round 6; its text KL covers one row only).
- **Allocation files.** `$S export-allocation --chat-weight 1 --no-prompts --recipe KS-33mg/R-q4 --export tools/nemochonk_alloc_ks33mg.json`; `--chat-weight 0 --recipe KS-33m/R-q4 --export tools/nemochonk_alloc_ks33m.json`. Both are byte-identical on rerun, and the KS-33m file has round 5's counts. `--recipe` and `--chat-weight` are required, so a file cannot carry the wrong name for its mix.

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
| Chat calibration, prompts and continuations (KS-33mc) | 33.0 GiB | text KL 0.189, held-out chat 84.7% / KL 0.207 | KS-33mg matches its held-out KL with less text loss |
| Chat calibration at half weight (KS-33mh) | 33.0 GiB | text KL 0.176, held-out KL 0.233 | in between; no weighting kept text within 0.01 of KS-33m |
| Chat calibration at quarter weight (KS-33mq) | 33.0 GiB | text KL 0.169, held-out KL 0.246 | as above |
| Usage collected during greedy decoding | | | not used: a separate unpadded pass gives halves and the prompts' share; padding would have added pad-token routing |

### Still uncertain without CUDA

- There are no reference logits from vLLM. The oracle's absolute accuracy, and so the study's baseline, rests on consistency and A/B evidence, not on a comparison.
- The served path's own rounding (MXFP8 activations, FP8 KV) is emulated. Its KL of 0.0074 is small beside every candidate.
- Sparse attention selection past 2,048 positions is untested against the official implementation, and the study never engaged it.
- MTP acceptance and vision quality under requantisation are not measured. Their sizes are.

## Expert layout

The converter tests on `chore/cloud-setup` (`tests/nemochonk_convert_test.py`) pin affine codes as one LSB-first bit stream per row in little-endian `uint32` words, so 3-bit codes cross words. A Metal spike on synthetic experts checked that this layout decodes well before any converter is written. It is not wired into the engine.

- `tools/nemochonk_expert_layout.py` writes one layer of 512 synthetic experts at 2, 3 and 4 bits: random codes, BF16 scales and biases per 128 codes. It also writes a float64 numpy reference and a hash of every dequantised value.
- `tools/nemochonk_expert_layout.m` and `.metal` run the latent expert path for the selected experts: up 768 → 4,096, `relu(16 tanh(x/16))²`, then down 4,096 → 768.
- All experts sit in one code buffer with a per-expert record `(bits, up offset, up scale offset, down offset, down scale offset)`, so each expert can have its own width. A simdgroup handles rows of one expert and branches on its width once.
- 32 codes of B bits fill exactly B words in either layout, and every row starts on a word (768 × B and 4,096 × B are multiples of 32). Each lane decodes 32 codes from B words with constant shifts.

Candidates:

- **a.** The pinned stream. For 3 bits, 2 of every 32 codes straddle a word.
- **b.** A split like llama.cpp's q3_K. Each run of 32 three-bit codes is two words of 2-bit low fields and one word of high bits. It is the same size, and no field crosses a word. 2- and 4-bit codes are identical in both layouts, which makes them the control.

Build with `make build/nemochonk_expert_layout`. Write the data (about 5 GB, 88 s) with `make build/expert-layout/data/ref_q4.npy PYTHON=build/venv/bin/python`. Then run `quench-build gpu --consumers-paused -- tools/nemochonk_expert_layout.sh build/venv/bin/python build/expert-layout/data 5`. The last argument is the number of timing rounds; 0 runs only the checks. The run was on an M5 Max (Mac17,6), and the live server was healthy afterwards.

### Correctness

Each check runs 52 tokens through two routings:

- **Spread:** token t takes experts 10t to 10t + 9 (mod 512). All 512 experts are used, eight of them twice.
- **Shared:** token t takes experts 50j + t mod 4. Each of 40 experts gets 13 tokens, so the batched kernel sees runs of eight.

The checks ran for every width and for a KS-33m-proportioned mix (210, 285 and 17 experts at q2, q3 and q4), in both layouts. These are against the spike's own numpy reference, not Mistral's implementation or the Python oracle; no checkpoint weights are involved.

- **Dequantisation:** the GPU's `fma(code, scale, bias)` was hashed per matrix. All 1,024 matrices matched numpy bit for bit in all eight runs.
- **Expert outputs:** against float64, the maximum absolute error was 4.4–5.4e-8, or 3.5–4.1e-7 of the largest output, on the spread routing. The decode-shaped and prefill-shaped kernels give identical errors, and so do both layouts. On the shared routing (runs of eight) it was 4.6–6.1e-8, or 3.4–3.8e-7, again identical across kernels and layouts.

### Timing

Timing was run before the shared routing was added, with timing code unchanged since. It used five rounds, each run a fresh process, with the layout order alternated per round. Each process takes the median of 15 command buffers after 3 warm-ups. The figures are the median over the rounds (range), and the routing is the same seeded random top-10 in every run.

| Experts | Decode a (µs/token) | Decode b | Read rate a (GB/s) | Prefill a (ms / 512 tokens) | Prefill b |
| --- | ---: | ---: | ---: | ---: | ---: |
| all q2 | 45.4 (43.4–45.7) | 45.8 (43.8–46.8) | 390 | 31.1 | 31.1 |
| all q3 | **54.7** (54.1–55.0) | 59.2 (58.3–61.0) | 467 | 30.9 | 31.7 |
| all q4 | 64.1 (63.9–64.9) | 64.5 (64.2–64.8) | 521 | 30.2 | 30.2 |
| KS-33m mix | **49.5** (49.2–50.2) | 54.5 (53.3–55.2) | 456 | 31.2 | 32.1 |

- **Decode** is one token's ten experts: 256 tokens per command buffer, each with its own up and down dispatch. The controls tie within 1%.
  - The stream is 8% faster at q3 and 10% faster on the mix. The split's extra shift and mask per code cost more than avoiding the two straddling codes saves.
  - Decode time is linear in bytes. A fit through q2 and q4 (26.7 µs + 9.35 µs per bit) predicts 54.75 µs at q3, and the stream measures 54.7. So 3-bit stream decoding costs nothing beyond its bytes in this kernel.
  - The read rates, up to 521 GB/s at q4, are close to Max-class memory bandwidth (546 GB/s nominal on the M4 Max; this M5 Max's own figure was not checked). That is consistent with decode being bound by bytes.
  - That bounds every other layout. A padded layout of 10 codes per word (3.2 bits) cannot save decode work that isn't being paid. It would cost about 1.17 GiB more over KS-33m's 7,984 q3 experts, against 1.9 GiB of spare. It was not built.
- **Prefill** is 512 tokens. Slots are grouped by expert in runs of up to eight (865 runs), and each weight chunk is decoded once per run. Every width and both layouts take 30–32 ms. This scalar fp32 kernel is bound by its multiply-adds, so it says only that layout does not matter there. The engine's prefill would dequantise tiles into threadgroup memory for the matrix units, as `affine_projection` (`src/packed.metal`) does. That kernel reads `32 / bits` whole codes per word, which does not fit the 3-bit stream. Keeping the stream therefore needs a new 3-bit tile decode (32 codes from 3 words), whose speed is unmeasured.

### Recommendation

Keep the pinned layout: one LSB-first stream per row in little-endian `uint32` words, BF16 scale and bias per group. The acceptance tests' packing spec needs no change.

Two things the tests do not pin, and the converter must decide:
- **Per-expert widths in one layer buffer.** The spike packs experts in ID order, each expert's up rows then down rows, and indexes them through a 5-word record per expert. Every expert's size is a multiple of 16 bytes, so 16-byte alignment holds without padding.
- **Scale and bias placement.** The spike keeps them per expert and matrix as `[rows, cols/128]` scales, then biases, in a separate buffer.

The engine's kernels can use either arrangement. The converter just has to write one and record it in the safetensors metadata.

### Tried and dropped

| Idea | Size | Decode, one token's ten experts | Verdict |
| --- | ---: | ---: | --- |
| 3-bit split into 2-bit and 1-bit planes (q3_K-style) | same | +8% at q3, +10% on the KS-33m mix | dropped; the stream is faster |
| 3-bit padded to 10 codes per word | +1.17 GiB | not built | ruled out by argument, not measured: q3 stream decode is already on the bytes line |

## GDP mixer on Metal (`src/nemochonk_gdp.*`)

Step 2 of [Next: Metal](#next-metal). These are the kernels and the Metal-free emit helpers for one GDP block (subsequently wired into [`src/nemochonk.c`](#engine)). "Matches" below means agreement with Quench's own Python oracle (`tools/nemochonk_reference.py`), not with Mistral's implementation.

### Kernels

| Kernel | Work | Grid |
| --- | --- | --- |
| `q35_affine_linear` (reused) | q, k and v (q4g64) into one `[rows, 16,896]` buffer; decay and beta (q8g64) into `[rows, 96]`; output gate z (q4g64); `wo` (q4g64) | Qwen3.5's |
| `ncg_conv` | causal depthwise conv of width 4 over the 16,896 channels, then SiLU, rounded once to BF16. The window is BF16 `[3, C]`, read and written in place. Optional per-row window checkpoints. | one thread per channel |
| `ncg_prefill` | the chunked recurrence for any number of rows. Each step stages 8 tokens of normalised q, k₀–k₂ and their gates in threadgroup memory. Simdgroup v normalises vector v once for the threadgroup's 16 value rows, then each row scans the chunk. | (24 heads, Dv / 16), 128 threads |
| `ncg_decode` | the same recurrence for 1–8 rows (decode, or a draft batch) without threadgroup memory. Optional per-row F32 state checkpoints. | (24, Dv / 4), 32 threads |
| `ncg_gate_norm` | `rmsnorm(y · silu(z))` per 64-wide head, times `o_norm` (1,536 wide), then BF16 | (24, rows), 32 threads |
| `ncg_copy` | word copy that restores a checkpoint | |

- **Recurrence layout.** Rows of S are independent, so eight lanes own one value row: 16 of the 128 key channels each, held in registers over every token. A dot product is 16 FMAs and three shuffles. Each token applies the decay, then three Householder steps and the readout.
- **Precision.** The state, y and everything inside a kernel are F32. Activations between kernels are BF16: q/k/v after the projection and after the conv, the gate logits, z, and the normed output. q is pre-scaled by 128^−½.
- **Gates.** softplus uses torch's threshold of 20; A_log and dt_bias are F32.
- **Dimensions.** `ncg_dims_check` accepts Dk = 128 only, Dv a multiple of 16 up to 128, 1–4 Householder steps and conv width 2–8.
- **Ops per block.** One block is 10 ops (`NCG_OPS_PER_BLOCK`).

### Rollback

Qwen3.5's adapter has no rollback: it refuses drafts. Qwen4 has two paths in `src/decode_build.c`: per-row snapshots (`causal_conv_checkpoints`, `delta_scan_checkpoints`, used under capture) and deferred replay (`delta_scan_deferred`, from PR #115). Deferred replay rescans the accepted rows of the previous block from the anchor state and keeps no snapshots. This mirrors the snapshot path:
1. A verify batch runs `ncg_decode` and `ncg_conv` with capture. They write the state and conv window after every row.
2. `ncg_emit_restore(accepted)` copies row `accepted − 1` back.

Per GDP layer, a checkpoint row costs 768 KiB of state plus 99 KiB of conv window. With depth-3 MTP (four verify rows) over 32 GDP layers, that is 108.4 MiB of checkpoints. The live state is 24 MiB plus 3.1 MiB.

### Checks

```
make nemochonk-gdp-unit-test            # model-free; part of portable-test
make nemochonk-gdp-fixture              # CPU: oracle through block 4, reads 3.4 GiB, ~10 s
quench-build gpu --consumers-paused -- make nemochonk-gdp-gpu-test
```

**Unit test.** Checks the supported dimensions and buffer sizes, compares the signature table with the `.metal` source, and checks the op lists, grids, parameters, refusals, restore offsets and the barrier plan.

**Fixture.** `tools/nemochonk_gdp_fixture.py`:
- Hooks the oracle's `_gdp` on 160 IDs of text and captures GDP blocks 0, 1 and 4. Block 4 is the first that follows attention and an MoE block.
- Requantises each block's matrices. Scales and biases follow MLX's affine rule, as the study's `affine()` does.
- Reruns the oracle's own `_gdp` with the weights dequantised exactly as `q35_unpack8` does (`bf16(fma(code, scale, bias))`), on the BF16-rounded input, for each prefix length.

So both sides use the same weights and inputs. What differs is the BF16 rounding of activations between kernels.

A throwaway CPU emulation of that rounding (numpy over the packed codes; not committed, so not reproducible from the tree) predicted 0.28–0.43% on the output and 0.19–0.24% on the state at 160 rows. The GPU then showed the same levels.

**GPU results** (max |Metal − oracle| / max |oracle|, three blocks):

| Check | Worst | Tolerance |
| --- | ---: | ---: |
| Prefill output at 1, 2, 3, 7, 8, 9, 21, 64, 100, 160 rows (30 cases) | 0.47% (block 1, 7 rows) | 1% |
| Prefill final state (30 cases) | 0.52% (block 0, 1 row) | 1% |
| Conv window | 0.37% | 1% |
| Prefill split over three dispatches (64 + 36 + 60 rows): states at 64, 100 and 160, and the output | 0.44% | 1% |
| Decode rows 13–159, one per dispatch, after a 13-row prefill | 0.43% | 1% |
| Decode final state at 160 | 0.24% | 1% |
| Negative control: the oracle with the Householder-major layout | 187–235% | must exceed 10% |

- **Split prefill.** It gives the same bits as one 160-row dispatch.
- **Rollback.** A captured four-row verify gives the same bits as four single steps. Restoring after two accepted rows gives the step-2 state and conv window bit for bit, and decoding on to 160 matches the uninterrupted run bit for bit. This held in all three blocks.
- **Decode against the prefill kernel.** They differ by 0.03–0.06%. The likely cause is the different reduction order in the q/k normalisation, but that is a guess and was not isolated.
- **Gap to the checkpoint's own weights.** Max 3.2%, 3.6% and 7.5%; RMS 9.7–10.3% of the output's RMS. This is q4g64 quantisation plus activation rounding, not a kernel error.
- **Timing (not tuned).** One block takes 5.7 ms for a 160-row prefill and 0.23–0.27 ms for one decode token, including projections. That is about 8 ms per token over the 32 GDP layers.

### Tried and dropped

- **Staged prefill projections (December 19, 2026).** Sending the q4g64 GDP and attention projections of 16 or more rows through `affine_staged_rows_q4/q8` (via `q35_matrix_project`) raised median 3,000-ID prefill from 521.3 to 1,836.0 IDs/s (1,024-row chunks, 4 A,B,B,A pairs). The 75-ID prompt matched, but output ID 15 of 16 on the 3,000-ID prompt changed from 8655 to 3475. Not shipped until the oracle shows whether that is a near tie ([decision](experiments.md#december-19-2026-affine-projection-routing)).
- **Reusing `q35_gdn_recur`.** It does one delta step per token, with a per-head v and beta and MLX's mean-based q/k norm with BF16 intermediates. NemoChonk needs three steps and plain L2 with eps inside the sum.
- **Reusing `q35_gated_rmsnorm`.** It norms and then gates, with a Dv-wide weight. The oracle gates and then norms, with a 1,536-wide `o_norm`.
- **Reusing `q35_conv_silu`.** It rounds the conv sum to BF16 before SiLU and has no checkpoints. `ncg_conv` rounds once and can capture.
- **A separate normalisation pass.** It would write F32 q/k to memory: 2 KiB per row and head, 25 MiB for a 512-row chunk. Dropped for normalisation inside the kernel.
- **State tolerance of 0.5%.** The first GPU run failed at a 1-row prefill (0.515%); every other case passed. There the state is β·v·kᵀ, with v and k each rounded twice to BF16 (2^−9 each), so up to about 0.8% is expected. It was set to 1%, the same as the output; the negative control sits at about 200%.
- **Not tried: deferred replay** (Qwen4's `delta_scan_deferred`) instead of snapshots. Snapshots for four verify rows cost 108.4 MiB over 32 layers, against 1.0–1.9 GiB of spare memory in the KS-33m plan. Replay costs a second scan of the accepted rows instead.
- **Not tried.** The WY/UT chunkwise-parallel form: DeltaProduct is a delta rule over 3T pseudo-tokens with the decay on the first of each three. "Chunked" here means staging tokens through threadgroup memory; the scan is still serial over tokens.

### What the adapter will need

- **Converter.** Write `wq|wk|wv` as one q4g64 matrix and `w_decay|w_beta` as one q8g64 matrix. That saves dispatches and the planner's barriers between range writes to one buffer. Also `cat(q_conv1d, k_conv1d, v_conv1d)` as BF16 `[16,896, 4]`, `o_norm` as BF16, and `A_log` and `dt_bias` as F32.
- **Wiring.** The block input is `rmsnorm(read(streams))` in BF16, and the output goes to the stream writer (step 5).
- **Memory plan.** `src/plan_mistral5.c` already counts the state and the qkv, conv and y scratch. Add z, gates and normed (about 6 KiB per row) and the verify checkpoints above.
- **Rollback and prefix reuse.** Capture on verify and restore on rejection. Prefix reuse or parking must save the 27 MiB of state and conv window.
- **Prefill grid.** The prefill kernel uses 96 threadgroups. Measure it at long chunks before any speed work.

## Sparse attention on Metal (`src/nemochonk_attn.*`)

Step 3 of [Next: Metal](#next-metal). These are the kernels and Metal-free emit helpers for one attention block: NoPE MQA (16 query heads of 256, one KV head, scale 1/16) and the DSA indexer (subsequently wired into [`src/nemochonk.c`](#engine)). "Matches" below means agreement with Quench's own Python oracle (`tools/nemochonk_reference.py`), not with Mistral's implementation.

### Kernels

| Op | Work | Grid |
| --- | --- | --- |
| `q35_affine_linear` (reused) | `wq` into `[rows, 4,096]`; `wk` and `wv` straight into the K and V caches at row `pos0`; indexer `wk` into `[rows, 128]`; on the indexer path, `wq_b` and `weights_proj` (q8g64); `wo` | Qwen3.5's |
| `nca_index_key` | LayerNorm with bias of the 128-wide key, then FP8 E4M3 with a power-of-two scale (`2^ceil(log2(amax / 448))`) into the indexer cache | one simdgroup a row |
| `q35_attention` (reused) | dense causal attention when no row sees more than `topk` keys | Qwen3.5's |
| `nca_layernorm` | LayerNorm with bias of x (3,072) for the indexer query | 256 threads a row |
| `nca_index_score` | `Σ_h w_h · 128^−½ · 4^−½ · relu(q_h · k_l)` in F32 for every key up to the row's position, `-inf` past it, `-0` written as `+0` | (keys / 32, rows), 256 threads |
| `nca_select` | per row with more than `topk` keys: four byte-wise radix passes over order-preserving keys find the cutoff, then each thread writes a contiguous slice, so the positions come out ascending; cutoff ties go to the lower position | 1,024 threads a row |
| `nca_attend` | `q35_attention`'s loop over the selected keys; rows with at most `topk` keys read them all in order | (16, rows), 256 threads |

- **Ops per block.** The dense path uses 7 while `pos0 + rows <= topk` (2,048). Sparse attention uses 12 for the first [score band](#scratch-reuse) and two per additional band. `nca_block_ops` gives the count including all bands.
- **Cache.** BF16 K and V `[cap, 256]`, FP8 indexer keys `[cap, 128]` and an F32 scale a position: 1,156 bytes a position and layer, as `src/plan_mistral5.c` counts. `params.json` sets `dsa.fp8_indexer`. The oracle never rounded the indexer keys, so the fixture runs it with `fp8_index_keys`. The scale rule (power of two, rounded up) is the oracle's `fp8_block`; whether vLLM's indexer uses a power-of-two or an `amax / 448` scale is not checked.
- **Precision.** Activations between kernels are BF16 (q, the K and V caches, the projections, the normed x, the attention output); scores and everything inside a kernel are F32.
- **Dimensions.** `nca_dims_check` accepts one KV head (the projections write the caches in place), head dimension a multiple of 32 up to 256, 1–8 indexer heads of 128 and any `topk`.

### Rollback

The caches are indexed by position, so rejecting MTP drafts is a length change: the next call passes `pos0` = the accepted length and overwrites the rejected rows. Nothing is copied or snapshotted; every kernel reads keys only up to `pos0 + row`.

### Checks

```
make nemochonk-attn-unit-test            # model-free; part of portable-test
make nemochonk-attn-fixture              # CPU: oracle up to block 3's attention on 4,100 IDs, ~12 s, reads 0.77 GiB
quench-build gpu --consumers-paused -- make nemochonk-attn-gpu-test
```

**Unit test.** Checks the supported dimensions, cache and scratch sizes, the signature table against the `.metal` source, both op lists with their buffers, parameters and grids, the switch at 2,048 keys and the refusals.

**Fixture.** `tools/nemochonk_attn_fixture.py`:
- Reads 4,100 IDs of `docs/memory-planning.md`, `docs/nemochonk.md`, `docs/server.md` and `docs/experiments.md` at `6a251f8`. Text that does not repeat keeps NoPE keys from duplicating.
- Hooks the oracle's `_attn` in block 3, the first attention block. Blocks 0–2 are GDP with dense FFNs, so no routed experts are read, and it stops before block 3's MoE.
- Requantises the block's matrices from the checkpoint's BF16 tensors (the FP8 qscales not applied), as the study's requantising policies do. `wq`, `wk`, `wv`, `wo`, indexer `wq_b` and `wk` become q4g64 and `weights_proj` q8g64.
- Reruns the oracle's own `_attn` with those weights dequantised as the kernels do, on the BF16-rounded input. Saved: the output, caches, scores and selection with top-k 2,048 over all 4,100 rows, and the same with top-k 64 over the first 320 rows. Controls: dense (no top-k), float32 indexer keys, the checkpoint's own weights, and two layout negatives.
- It also redoes the Metal path's BF16 and FP8 rounding of the indexer on the CPU (not an oracle) to show where the indexer's gap comes from.

**GPU results** (max |Metal − oracle| / max |oracle|):

| Check | Result | Tolerance |
| --- | ---: | ---: |
| Prefill output at 1, 2, 7, 64, 513, 2,048, 2,049, 2,100, 4,100 rows | 0.22–0.31% | 1% |
| The same, rows past 2,048 only (2,049, 2,100, 4,100) | 0.25–0.27% | 1% |
| Decode 2,040 → 4,100, one row a step (crosses 2,048) | 0.27% | 1% |
| Prefill split 2,000 + 100 + 2,000 | 0.29%, same bits as one dispatch | 1% |
| K and V caches | 0.30%, 0.21% | 1% |
| FP8 indexer keys | 97.84% of values equal; the rest one E4M3 step away, or within 2⁻¹⁰ of the position's largest value | every value in that bound, ≥ 97% equal |
| Indexer scores, rows past 2,048 | 2.63% (RMS 1.2%) | 4% |
| Selection, top-2,048, 2,052 rows | 99.81% of keys agree; every disagreement within 1.53% of the row's cutoff | ≥ 97%, within 4% |
| `nca_select` against a stable top-k of the scores it read (all 2,052 and 256 sparse rows, slots pre-filled with a sentinel) | identical | exact |
| `nca_select` alone: ties across the cutoff, all equal, a negative cutoff, signed zeros, 131,072 keys (two cases) | identical | exact |
| Attention fed the oracle's selection | 0.29% | 1% |
| Top-64 over 320 rows: scores; selection | 1.91%; 99.30% agree, within 1.09% | 4%; ≥ 97%, within 4% |
| Top-64: prefill and decode on the 215 rows whose selection agrees; fed the oracle's selection | 0.30%; 0.30% | 1% |
| Negative: query heads read dim-major | 112% | must exceed 10% |
| Negative: indexer query heads read dim-major (top-64) | 59% | must exceed 10% |
| Selection visible: dense oracle, rows past 2,048; top-64 | 2.87%; 5.75% | must exceed 2% |

- **Ties.** No real row has a tie at the cutoff, so the tie rule (lower position first) is tested only on the synthetic rows. `nca_select` reads −0 as +0.
- **Bits.** Rows of the dense kernel and of `nca_attend`'s dense path are bit-identical. Decoding from 2,040 to 4,100 gives the prefill's bits and caches. So does top-64 decoding.
- **Rollback.** This was tested at 1,000 and at 2,046, where the verify batch straddles 2,048. A four-row verify batch has its last two drafts replaced by other rows. Two rows are accepted, then ten more are decoded. Rows and all four caches equal the uninterrupted prefill bit for bit. The caches past the live length hold NaN throughout, so a read past `pos0 + row` would show.
- **The indexer gap is FP8 rounding.** The CPU emulation of the Metal rounding is 2.63% from the oracle's scores, the GPU's number to three digits. With the oracle's own keys it is 0.60%. The GPU is within 0.54% (RMS 0.03%) of the emulation and has 99.997% of its key values. Near the cutoff the gap swaps keys: 1,981 of the 2,052 long rows differ from the oracle by a few keys. With 2,048 keys a row that stays inside 1%. With 64 keys one swap does not: all 320 rows together are 3.9% off, which is why that case is gated on agreeing rows.
- **Float32 indexer keys** move the oracle's output 0.37% and keep 99.47% of the selection (rows past 2,048). The Metal output is 0.34% from that oracle too.
- **Gap to the checkpoint's own weights.** Max 5.4%, RMS 15% of the output's RMS: q4g64 quantisation plus activation rounding, not a kernel error.
- **Timing (not tuned).** One block takes 213 ms for a 4,100-row prefill, 0.32 ms for one decode token at position 1,000 (dense) and 0.52 ms at 4,099 (indexer). That is about 4 ms per token over the 8 attention layers at 4K.

### Tried and dropped

- **Reusing Qwen4's selection (`select_row` in `src/sparse.metal`).** It is fixed at 512 picks with a 512-wide output stride, assumes nonnegative scores (NemoChonk's head weights are signed, so scores go negative) and packs its counts in 16 bits (up to 32,800 blocks). `nca_select` keeps its radix-and-slice plan with order-preserving keys, 32-bit counts and `topk` as a parameter.
- **Reusing `index_scores_reduced`.** It sums unweighted ReLUs. A negative head weight cannot be folded into the query.
- **`q35_kv_append`.** Not needed: with one KV head the K and V projections write their cache rows directly, one op fewer.
- **2,600 IDs for the long case.** Dense and sparse attention differed by only 0.52% on the rows past 2,048, under the 1% tolerance, so the test could not see the selection. 4,100 IDs give 2.9%. The top-64 case adds 5.8%.
- **Score tolerance of 2%.** The first GPU run failed at 2.63%. The emulation above showed this is FP8 key rounding, so the tolerance is 4% with the emulation reported beside it.
- **Indexer keys gated by E4M3 steps.** Up to 30 steps apart, but only below 0.23% of a position's largest value, where steps are fine and a BF16 change in the LayerNorm input moves the value by several. Gated by a bound instead (above).
- **Top-64 output gated over all rows.** 3.9% against 1%, all from near-tie swaps (above).
- **Not tried: BF16 indexer keys.** 256 bytes a position instead of 132, which costs 124 MiB more over 8 layers at 131,072 positions. They would remove the FP8 swaps but depart from `dsa.fp8_indexer`.

### What the adapter will need

- **Converter.** `wq`, `wk`, `wv`, `wo`, indexer `wq_b` and `wk` at q4g64, `weights_proj` at q8g64, the two LayerNorms' weights and biases at BF16. `wk` and `wv` could become one `[512, 3,072]` matrix if the caches become one `[cap, 512]` buffer, but `q35_attention` reads separate K and V today.
- **Wiring.** The input is `rmsnorm(read(streams))` in BF16, and the output goes to the stream writer (step 5). MTP's own attention layer needs its own caches.
- **Memory plan.** Prefill chunks must bound `rows × keys × 4` bytes of scores: 1 GiB for a 2,048-row chunk at 131,072 positions. Either shrink the chunk deep in the context or score in tiles. Selection takes `rows × 8` KiB. The KV figure (1,156 bytes a position and layer) is already in `src/plan_mistral5.c`.
- **Rollback and prefix reuse.** Pass the accepted length as `pos0`. Parking or prefix reuse saves the four caches up to the length.
- **Speed.** Each `nca_attend` threadgroup reads K and V for one of 16 query heads, so they are read 16 times. Scores are a scalar loop. Measure both at long context before tuning.

## Latent MoE on Metal (`src/nemochonk_moe.*`)

Step 4 of [Next: Metal](#next-metal). These are the kernels and the Metal-free emit helpers for one MoE block (subsequently wired into [`src/nemochonk.c`](#engine)). "Matches" below means agreement with Quench's own Python oracle (`tools/nemochonk_reference.py`), not with Mistral's implementation.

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

## Wide residual on Metal (`src/nemochonk_residual.*`)

Step 5 of [Next: Metal](#next-metal). These are the residual-stream kernels, their Metal-free emit helpers and `ncr_emit_block`, which wires one block of the merged GDP, attention and MoE emitters (and a dense FFN) to the three streams (subsequently wired into [`src/nemochonk.c`](#engine)). "Matches" below means agreement with Quench's own Python oracle (`tools/nemochonk_reference.py`), not with Mistral's implementation.

### Kernels

| Op | Work | Grid |
| --- | --- | --- |
| `ncr_embed` | the affine embedding row (4 or 8 bits, group 64) as `fma(code, scale, bias)` in F32, copied into each of the three streams | (dim / 256, rows), 256 |
| `ncm_read_norm` (reused from the MoE) | a branch's reader: `Σ sigmoid(read_s) · stream_s`, RMSNorm times the norm weight, BF16 | (1, rows), 256 |
| `ncr_write` | `dst_s = (1 − 0.1 · sigmoid(−retention_s)) · src_s + 2 · sigmoid(write_s) · u`, `u` BF16 or F32; `dst` may be `src` | (dim / 256, rows), 256 |
| `ncr_readout` | the readout's read in F32 (before the final norm) and its RMSNorm in BF16, the head's input | (1, rows), 256 |
| dense FFN (`ncr_emit_dense`) | `w1`, `ncm_act`, `w2` (q4g64): `q35_affine_linear` up to 8 rows, `affine_staged_q4` above | as the MoE's shared expert |

The read, write and retention logits are F32 `[3]` (the converter widens the stored BF16), the norms BF16. The streams stay F32 throughout.

### Block contracts

| Part | Input | Output |
| --- | --- | --- |
| GDP or attention mixer | `x` BF16 `[rows, dim]` = reader on the block input (`attention_connection`, `attention_norm`) | BF16 `[rows, dim]`, then `ncr_write` |
| Dense FFN | `x` BF16 `[rows16, dim]` = reader on the streams after the mixer's write (`ffn_connection`, `ffn_norm`) | BF16 `[rows16, dim]`, then `ncr_write` |
| MoE | the F32 streams at the block input (shortcut reader) and after the mixer's write (`ffn_connection` reader), two buffers | F32 `[rows, dim]`, routed + shared, then `ncr_write` |

- **Two stream buffers.** The block's input and output are in buffer A. In a MoE block the mixer writes A into the second buffer B, because the shortcut reader still needs A, and the MoE writes B back into A. Other blocks write A in place.
- **One reader for the MoE's FFN connection.** `ncr_emit_block` passes the block's `ffn_connection` logits and `ffn_norm` to `ncm_emit_block` in place of `ncm_weights.ffn_read` and `ffn_norm`, so each connection is given once.
- **Modes.** `NCR_PREFILL` (any rows), `NCR_DECODE` (1 to 8 rows), and `NCR_DECODE | NCR_CAPTURE` for an MTP verify batch (the GDP mixer writes per-row checkpoints). Attention takes `pos0` in every mode.
- **Ops per block** (`ncr_block_ops`): 12 for GDP alone, 17 with a dense FFN, 26 (prefill 28) for GDP + MoE, 23 (prefill 25) for attention + MoE up to 2,048 positions and 28 (30) past them.

### Checks

```
make nemochonk-residual-unit-test       # model-free; part of portable-test
make nemochonk-residual-fixture         # CPU: the oracle over 40 blocks on 512 IDs, then blocks 0-4 requantised; about 3.5 minutes, writes 3.3 GB
quench-build gpu --consumers-paused -- make nemochonk-residual-gpu-test
```

**Unit test.** Checks the dimensions and refusals, the buffer sizes, the signature table against the `.metal` source, each residual op's buffers and parameters, the dense FFN in both modes, and the op list of every block shape in prefill, decode and capture. It also checks the stream wiring (which buffer each reader reads and each writer writes) and that every writer is ordered after its update and before the next op on the streams it wrote. It passes on Linux under `make portable-test`.

**Fixture.** `tools/nemochonk_residual_fixture.py`, on the MoE fixture's 512 IDs:
1. Runs the oracle unchanged over all 40 blocks with the checkpoint's weights (101 s, 40.5 GiB read). It saves the final streams, the readout before and after the final norm, and two of the oracle's own stream writes (block 0's mixer write, block 3's MoE write).
2. Requantises blocks 0 to 4 (GDP + dense, GDP + dense, GDP, attention + MoE, GDP + MoE) and the embedding rows of the prompt's IDs as the earlier fixtures do:
   - q4g64 and q8g64 matrices dequantised as the projection kernels do, `bf16(fma(code, scale, bias))`;
   - the router gate and the routed experts (ID mod 3 at 2, 3 or 4 bits) and the embedding dequantised exactly.
3. Reruns the five blocks as one chain from the embedding with the oracle's own pieces in `run_blocks`' order. It rounds to BF16 what the kernels store in BF16 between kernels at block level: every reader's output, the mixer's output, the dense FFN's output, and the MoE's routed and shared parts before their F32 sum.
4. Self-check: the same composition without the rounding, on the checkpoint's weights, reproduces `run_blocks`' streams after each of the five blocks bit for bit (difference 0).

**GPU results** (M5 Max; max |Metal − oracle| / max |oracle|; every block fed the previous block's Metal output):

| Check | Worst | Gate |
| --- | ---: | ---: |
| `ncr_write` on the oracle's two writes, F32 update; BF16 update, in place | 1e-8 to 7e-8 | 1e-6 |
| `ncr_readout` on the oracle's final streams (values up to 1,661): before the norm; normed | same bits (`np.array_equal`); 0.19% | 1e-6; 0.5% |
| `ncr_embed` | same bits as the exact dequantisation | exact |
| MoE routing, prefill: rows whose top 10 differs | block 3: 19 of 512, oracle margins up to 7.7e-4; block 4: 30, up to 1.6e-3; each differs by one expert | at most 10% of rows, margins under 2e-3 |
| Prefill streams after each block, rows routed alike (493 and 465 rows in blocks 3 and 4) | 0.38–0.41% | 1% |
| Prefill increments (streams after − before), rows routed alike | 0.12–0.73% | 1% |
| Prefill, all rows: streams; increments | 1.02%; 2.6% (block 4) | 2%; 4% |
| Decode, 16 rows of prefill then one row a step, every block's streams read: routing | 14 and 30 rows differ, margins up to 1.6e-3 | as prefill |
| Decode, rows routed alike: streams; increments | 0.36–0.41%; 0.12–0.51% | 1%; 1% |
| Decode, all rows: streams; increments | 1.00%; 2.6% | 2%; 4% |
| Prefill in one command buffer, split 200 + 312, decode with each step in one command buffer | same bits as one command buffer a block | exact |
| MTP-shaped rollback at 200: a captured four-row verify with two foreign drafts, two accepted, the four GDP layers restored, then 38 single steps | same bits as the uninterrupted run, verify rows included | exact |
| The same rows against the oracle, rows routed alike | 0.22% | 1% |
| Readout of the chain's last streams: before the norm; normed | 0.39%; 0.37% (rows routed alike); 0.99%; 0.58% (all rows) | 1% rows routed alike, 2% all |
| Negative control: retention logits negated | block 0's increment 5.7%, streams after block 4 12.6% | must fail 4% and 2% |
| Negative control: the MoE shortcut reading the streams after the mixer's write | block 3 moves 329 of 512 rows (127 with margins over 2e-3); increment on the rest 1.23% | must fail the routing gate (51 rows) and 1% |

- **Routing near-ties.** The chain's router sees inputs that already carry three blocks' BF16 noise (0.4% of the streams), so its near-ties are wider than the MoE test's teacher-forced 1e-4. Every differing row swaps exactly one expert. The margin bound is weak on its own: 53% (block 3) and 66% (block 4) of the rows have oracle margins under 2e-3 (19% and 28% under 5e-4), so the binding routing gate is the share of rows (3.7–5.9% measured, 10% allowed). Across 28 MoE layers a full-stack comparison will not be row-exact; the engine's acceptance needs routing-aware or logit-level gates. A row whose top 10 differs changes its update by up to 2.6% of the block's largest increment. Excluding those rows, the MoE blocks 3 and 4 stay within 0.43% and 0.52% (increment) and 0.41% (streams). Through block 4's GDP state they also reach later rows, which stay inside the 1% gate.
- **Error sources.** Each block's increment error on rows routed alike (0.12–0.73%) is near the level each kernel family reached alone (GDP 0.47%, attention 0.31%, MoE 0.44%); block 1's 0.73% is above all three, which is the dense FFN on BF16 input carrying block 0's error (the dense FFN has no separate check). `ncr_write` and `ncr_readout` agree with the oracle to F32 rounding.
- **Decode against prefill** (not gated): 0.51% on the final streams.
- **Gap to the checkpoint's own weights** (not gated): 4.7–8.5% of the streams' largest value after blocks 0 to 4. This is the requantisation (a third of the experts at 2 bits), not a kernel error.
- **Timing (not tuned).** Prefill of 512 rows: 18–25 ms a block. Decode: a median of 1.57 ms a token for the embedding and five blocks in one command buffer (1.51–1.73 ms over two runs).

### Tried and dropped

- **In-place writes for every block.** A MoE block's shortcut reader reads the block input after the mixer has written, so the mixer's write needs a second buffer there; other blocks keep writing in place. The alternative, running the shortcut reader before the mixer, would split `ncm_emit_block`.
- **A separate F32 reader kernel.** `ncm_read_norm` already computes the read and the norm the mixers need. Only the readout needs the F32 read as well, so `ncr_readout` writes both.
- **Streams and increments over all rows at 1% and 2%.** The first GPU run failed block 4 at 1.02% (streams) and 2.6% (increment). In block 4 every row with an increment error over 0.52% has a top 10 that differs from the oracle's at a near-tie (oracle margins up to 1.6e-3, where the MoE test's teacher-forced rows only reached 1e-4). The gates are now 1% on the rows routed alike, plus 2% and 4% on all rows, with the differing rows gated as near-ties.
- **Negative control gate of 10 times the tolerance on the retention sign.** Negating the retention logits moves block 0's increment by 5.7% and the streams after block 4 by 12.6%: the sign error moves a stream by at most a tenth of its value a write (`max_forget`), and the real retention already keeps 0.93–1.0. The gate is now that the control fails the loosest gates the real path passes (4% and 2%).
- **A near-tie band of 5e-3.** It covered 81% (block 3) and 85% (block 4) of the rows, so it did not separate ties from real routing changes; it is now 2e-3, just above the largest margin that differed (1.6e-3).
- **The shortcut control gated on all rows' increment at 2%.** The wrong wiring moved block 3's increment by 1.5%, under that gate. Routing catches it (329 rows moved against a limit of 51); the increment on the rows still routed alike (1.23% against 1%) is a thin second margin.
- **Not tried.** Fusing the writer into the preceding kernel (`wo`, `ncm_add`), or the readers into the following projection. Each writer and reader reads and writes the 36 KiB of streams a row.

## Engine assembly

The plan the [engine](#engine) was built from, kept as written; the engine follows it except where that section says otherwise (no MTP, scratch from the shared pool). Buffer sizes come from `ncr_/ncg_/nca_/ncm_scratch_size` (computed through `build/stage_device.dylib`, no GPU), not from prose.

### Per-token op list

One decode token at position p, one command buffer:

1. `ncr_embed`: the token's q4g64 embedding row into all three streams of A.
2. For each of the 40 blocks, `ncr_emit_block` (one reader, the mixer, one writer, then the FFN's reader, body and writer):

| Blocks | Count | Ops (decode) | Ops (prefill) |
| --- | ---: | ---: | ---: |
| GDP only (2, 6, 11, 16, 21, 26, 31, 35: the GDP just before each attention block) | 8 | 12 | 12 |
| GDP + dense (0, 1, 38, 39) | 4 | 17 | 17 |
| GDP + MoE | 20 | 26 | 28 |
| attention + MoE (3, 7, 12, 17, 22, 27, 32, 36) | 8 | 23 (≤ 2,048 positions), 28 past | 25, 30 past |

3. `ncr_readout`: the readout in F32 (kept for the MTP head) and its RMSNorm in BF16.
4. The head (q8g64 in the [converted checkpoint](#converted-checkpoint), 262,144 × 3,072) through `q35_affine_linear`. The study's q6g64 would have needed a 6-bit decode path, so the converter writes q8g64.
5. Sampling (existing argmax and top-p kernels).

That is 868 ops a token up to 2,048 positions and 908 past it, plus the embedding, readout, head and sampler. Prefill runs the same list per chunk with the prefill kernels; only the last row needs the readout and head (every row's readout if the MTP head needs the prompt's hidden states for its own cache; not settled).

### Buffers

| Buffer | Shape | At a 2,048-row chunk | Decode (8 rows) |
| --- | --- | ---: | ---: |
| Streams A (block input and output) | F32 [rows, 3, 3,072] | 72 MiB | 0.28 MiB |
| Streams B (`alt`: the mixer's write in MoE blocks) | same | 72 MiB | 0.28 MiB |
| Residual scratch: `x`, `mix` (BF16), `upd` (F32), dense hidden and output (BF16) | | 108 MiB | 0.75 MiB |
| GDP scratch (qkv, gates, z, conv out, y, normed) | | 156 MiB | 0.61 MiB |
| Attention scratch (q, indexer, scores F32 [rows, pos0 + rows], selection, output) | | 78.5 MiB at 0, 574.5 MiB at 65,536, 1,086.5 MiB at 131,072 | 4.2 MiB at 131,072 |
| MoE scratch (`ncm_scratch_size`) | | 424 MiB | 2.0 MiB |
| Logits, one row | F32 [262,144] | 1 MiB | 8 MiB |

The three families' scratch can share one arena: within a block the mixer's last op (`wo`) and the MoE's first (`ncm_read_norm`) are separated by the writer, and every writer is preceded by a barrier (the unit test checks it). Suballocated buffers with different handles hide their aliasing from `qd_plan_ops`, so the arena must keep that barrier or tell the planner. The dense FFN uses the residual scratch only.

Live state: GDP state and conv window 27.1 MiB (32 layers), attention caches 1,156 bytes a position and layer (8 layers, plus the MTP layer's own).

### MTP verify and rollback, per block type

| Block part | On a verify batch (1 + depth rows, `NCR_DECODE \| NCR_CAPTURE`) | On rejection (a accepted) |
| --- | --- | --- |
| GDP mixer (32) | `ncg_conv` and `ncg_decode` write the conv window and state after every row: 867 KiB a row and layer, 108.4 MiB for four rows over 32 layers | `ncg_emit_restore(a)` per GDP layer (two copies each, 64 in one command buffer); nothing when every row is accepted |
| Attention (8) | the caches are written at `pos0 ..` | none: the next call passes `pos0` = the accepted length and overwrites the rejected rows |
| MoE, dense FFN | stateless | none |
| Residual streams, readout | per-call scratch | none |
| MTP head | its own attention cache, as above; it reads the main model's last hidden state (`target_activation_layers` −1): `ncr_readout`'s F32 output or its normed BF16, not settled | its cache's length |

The GPU test below checks this on blocks 0 to 4: a captured four-row verify with two rejected drafts, then the GDP layers restored, gives the uninterrupted run's streams.

### Memory against `src/plan_mistral5.c`

At capacity 65,536 and a 2,048-row chunk, `build/quench check ~/models/NemoChonk… --expert-bits 2.87 --rest-bits 4.5` plans 0.94 GiB (963 MiB) of scratch and 0.03 GiB of state (36.43 GiB in all with MTP and vision, 1.0 GiB left). The planner takes the streams in and out (144 MiB) plus the largest working set of its own estimates (attention with the indexer, 818 MiB) and one row of logits.

| Item | Planner | From the emitters | Difference |
| --- | ---: | ---: | ---: |
| Streams in and out | 144 MiB | 144 MiB | 0 |
| Residual scratch (`x`, `mix`, `upd`, dense hidden and output) | not counted | 108 MiB | +108 MiB |
| Largest family working set | attention 818 MiB (GDP 144, MoE 704) | attention 574.5 MiB (GDP 156, MoE 424) | −243.5 MiB |
| Logits | 1 MiB | 1 MiB | 0 |
| **Scratch** | **963 MiB** | **827.5 MiB** | **−135.5 MiB** |
| GDP verify checkpoints, depth-3 MTP | not counted | 108.4 MiB | +108.4 MiB |
| **Scratch and state** | **990 MiB** | **963 MiB** | **−27 MiB** |

(Done since: the planner now takes the engine's own scratch requests and the verify checkpoints, and the totals agree with the engine to 3.3 MB; see [memory](#memory). The comparison below is kept as it was.) So the plan's total held to within 0.03 GiB, but for the wrong reasons: it overcounts the MoE (each token's ten experts at their full hidden width in F32, where the kernels group rows in BF16) and the indexer, and leaves out the residual scratch and the verify checkpoints. `src/plan_mistral5.c` should take these figures from the scratch-size functions when the adapter lands; this change does not edit it. At 131,072 positions the attention scores alone are 1 GiB a 2,048-row chunk, so the chunk must shrink deep in the context or the scores be tiled (as [sparse attention](#sparse-attention-on-metal-srcnemochonk_attn) notes).

## Converter core (`tools/nemochonk_convert.py`)

Step 1 of [Next: Metal](#next-metal). numpy and the standard library only (no torch), so `make portable-test` runs its tests on Linux. The [acceptance tests](../tests/nemochonk_convert_test.py) were written before the code and pin:

- `quantize(w, bits, group, mode)` and `dequantize`: mode `""` is MLX's rule (the study's `affine()` without clip; equal to it bit for bit), `"c"` and `"a"` the study's free-range searches (`affine_free()`). Scales and biases are BF16 bits; `dequantize` is `code · scale + bias` in F32 with two roundings, as the study computes it.
- `pack_codes` and `unpack_codes`: one LSB-first bit stream per row in little-endian `uint32` words, for any width from 1 to 8 bits (3- and 6-bit codes cross words). Codes that do not fit are refused.
- `mxfp4_dequant`: E2M1 codes, low nibble first, UE8M0 scale `2^(e − 127)` per 32 values.
- `allocate(usage, budget_bpw)`: the study's greedy knapsack with mean smoothing and ties to the lowest (layer, expert). The converter itself reads the widths from the allocation file and never reallocates; `allocate` is there so the rule that makes those files is tested.
- `write_safetensors` and the streaming `ShardWriter`: every tensor starts on a 16-byte file offset (the header is padded with spaces to 16 bytes), each gap before a boundary is indexed as a zero `U8 [gap]` tensor named `__pad__.<n>` so the byte buffer has no holes (the safetensors format forbids them), and data whose size disagrees with its shape is refused. Names starting `__pad__.` are reserved.

The searches are vectorised over groups in slices of 8,192 groups, so the temporaries stay in cache; nothing loops per weight. One expert's two matrices take 0.14 s at q2g128a (16 clip pairs) and 0.067 s at q3g128c or q4g128c (5 pairs) on one core of the M5 Max.

```
make nemochonk-convert-test                 # model-free; part of portable-test
make nemochonk-convert                      # the conversion (Mac, ~14 minutes)
make nemochonk-convert-verify               # headers, alignment, sizes, sampled round trip
```

## Converted checkpoint

`~/models/NemoChonk-95B-A7B-KS33mg-quench`, written by

```
nice -n 10 python3.15 -I tools/nemochonk_convert.py convert --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
    --alloc tools/nemochonk_alloc_ks33mg.json --expect-alloc-sha fef35342…5e9da8 --out ~/models/NemoChonk-95B-A7B-KS33mg-quench
```

### Format

KS-33mg/R-q4 from the [recommendation](#recommendation), with two departures: the head is q8g64, not q6g64, because `q35_affine_linear` takes only 4 and 8 bits and there is no 6-bit linear op (q8g64 measured no different from q6g64 in the study and costs 0.19 GiB more); and the MTP head is included.

| Part | Format | GiB |
| --- | --- | ---: |
| Routed experts, 28 layers: 5,814 / 8,114 / 408 at q2g128a / q3g128c / q4g128c (2.87 bpw), widths from `tools/nemochonk_alloc_ks33mg.json` | packed per layer | 30.166 |
| GDP, attention, shared, dense, latent and indexer `wq_b` / `wk` matrices | q4g64, MLX's rule | 1.745 |
| Router gates, decay, beta and indexer `weights_proj` | q8g64, MLX's rule | 0.053 |
| Embedding | q4g64 | 0.422 |
| Head | q8g64 | 0.797 |
| Norms, logits, conv weights, `A_log`, `dt_bias`, router biases | BF16 / F32 | 0.005 |
| **Text only** | | **33.188** |
| MTP head: 512 experts at q2g128a, its matrices q4g64 / q8g64, norms | | 0.886 |
| **Total** (36,586,484,400 bytes on disk in 31 shards, headers included) | | **34.074** |

The text-only total is the study's 33.00 GiB plus the head's 0.1875 GiB. The plan in the [recommendation](#recommendation) (KS-33m with MTP, 35.56 GiB, 1.9 GiB spare at 65,536 positions) came from `quench check --rest-bits 4.5`, which prices large BF16 matrices, the head included, at the rest bits, so the converted head's q8g64 should leave about 1.7 GiB (an estimate; `quench check` cannot read the folder yet).

- **Matrices are requantised from the BF16 source.** The 112 FP8 `qscale_weight` tensors are dropped, as the study's requantising policies and the kernel fixtures do; the study's KL numbers were measured that way. Folding the qscales in (quantising the FP8-rounded weights the official loader serves) was not measured and was not done.
- **Experts are requantised from MXFP4**, dequantised exactly, then quantised by their rung's search. The 59,392 MXFP4 tensors are not kept.
- **Vision is left out** (276 tensors); `quench_nemochonk.json` records it.

### Files and tensor names

| File | Contents |
| --- | --- |
| `model-000NN-of-00031.safetensors` | shards 1–28: one MoE layer's experts each, in layer order; 29: the MTP head's experts; 30–31: everything else (embedding, blocks in sublayer order, readout, norm, head, the rest of the MTP head), at most 2 GiB each |
| `model.safetensors.index.json` | `weight_map`, and `metadata` with the format, total size and allocation SHA-256 |
| `quench_nemochonk.json` | the metadata block below |
| `params.json`, `tekken.json` | copied unchanged: the C reader's configuration and the tokenizer |

Every shard's `__metadata__` holds `format` (`quench-nemochonk/1`), `expert_layout`, `allocation_sha256`, `plan_sha256` and `config` (`quench_nemochonk.json`). Every tensor starts on a 16-byte file offset. Gaps are filled by zero `U8` tensors named `__pad__.<n>` (1–15 bytes each, numbered per shard), so stock `safetensors` readers open every shard; they are not in the index's `weight_map`, and `src/checkpoint.c` and `src/model_plan.c` skip them.

Names keep the consolidated checkpoint's prefixes (`layers.N.` with N the sublayer index, so an MoE block's weights sit under its mixer's index as before, `mtp_layers.0.`, top-level names), with these rules:

- **A packed matrix** `NAME` (the source name without `.weight`) is `NAME.weight` (`U32 [rows, cols · bits / 32]`), `NAME.scales` and `NAME.biases` (`BF16 [rows, cols / group]`), as Qwen3.5's binder reads them. Bits, group and rule are in `quench_nemochonk.json`'s `quant` map (443 matrices), since the group cannot be read from the shapes.
- **Routed experts** of a layer are `PREFIX.experts.table` (`U32 [512, 5]`: bits, up word, up scale index, down word, down scale index, exactly as `ncm_expert_table` builds them), `PREFIX.experts.codes` (`U32`, 1-D, experts in ID order, each its up `[4096, 768]` codes then its down `[768, 4096]` codes) and `PREFIX.experts.scales` (`BF16`, 1-D: per expert, up scales `[4096, 6]`, up biases, down scales `[768, 32]`, down biases). Up is the checkpoint's `w1`, down its `w2`. All offsets fit 32 bits; the largest layer has 277,610,496 code words.
- **`layers.N.attention.conv_w`** is `BF16 [16,896, 4]`: `cat(q_conv1d, k_conv1d, v_conv1d)` (3,072 + 9,216 + 4,608 rows), as `ncg_weights.conv_w` reads it. The three source names are gone.
- **Widened to F32:** every `*_connection.reader.read_logit`, `writer.write_logit` and `writer.discount.retention_logit`, `shortcut_moe_reader.read_logit`, `wide_residual_readout.read_logit`, `attention.decay.A_log` and `attention.decay.dt_bias`. `router_biases` were F32 already.
- **Unchanged BF16:** every norm weight, the indexer LayerNorms' weights and biases, `attention.o_norm.weight`, `mtp_norm`, `mtp_norm_e`, `mtp_norm_h`.

The kernel structs bind as follows (N the block's mixer sublayer, F its FFN's):

| Struct field | Tensor |
| --- | --- |
| `ncg_weights` `wq`, `wk`, `wv`, `wo_gate`, `wo` / `w_decay`, `w_beta` | `layers.N.attention.{wq,wk,wv,wo_gate,wo}` q4g64 / `attention.{w_decay,w_beta}` q8g64 |
| `ncg_weights` `conv_w`, `a_log`, `dt_bias`, `o_norm` | `attention.conv_w`, `attention.decay.A_log`, `attention.decay.dt_bias`, `attention.o_norm.weight` |
| `nca_weights` `wq`, `wk`, `wv`, `wo`, `iq`, `ik` / `iw` | `layers.N.attention.{wq,wk,wv,wo}`, `attention.indexer.wq_b`, `attention.indexer.wk` q4g64 / `attention.indexer.weights_proj` q8g64 |
| `nca_weights` `q_norm_w`, `q_norm_b`, `k_norm_w`, `k_norm_b` | `attention.indexer.q_input_norm.{weight,bias}`, `attention.indexer.k_norm.{weight,bias}` |
| `ncm_weights` `gate`, `router_bias`, `down`, `up`, `shared_w1`, `shared_w2`, `latent_norm` | `layers.F.gate` q8g64, `router_biases`, `routed_expert_down_proj`, `routed_expert_up_proj`, `shared_experts.w1`, `shared_experts.w2` q4g64, `routed_expert_norm.weight` |
| `ncm_weights` `sc_read`, `sc_norm`, `table`, `codes`, `scales` | `layers.F.shortcut_moe_reader.read_logit`, `shortcut_moe_pre_norm.weight`, `experts.table`, `experts.codes`, `experts.scales` |
| `ncr_connection` (mixer / FFN) `read`, `norm`, `write`, `keep` | `layers.N.attention_connection.reader.read_logit`, `attention_norm.weight`, `…writer.write_logit`, `…writer.discount.retention_logit` / the same under `layers.F.ffn_connection` and `ffn_norm.weight` |
| `ncr_dense_weights` `w1`, `w2` | `layers.F.ffn.ffn.{w1,w2}` q4g64 (F is the dense FFN's own sublayer) |
| `ncr_emit_embed` table; `ncr_emit_readout`; head | `tok_embeddings` q4g64; `wide_residual_readout.read_logit`, `norm.weight`; `output` q8g64 |

The FP8 indexer keys are computed at run time (`nca_index_key`: LayerNorm with bias, then E4M3 with a power-of-two scale per position), so the checkpoint holds only `attention.indexer.wk` and its `k_norm`; the metadata records the cache format. The MTP head has its own attention (one KV head, 16 query heads), indexer and MoE with the same names under `mtp_layers.0.`, no residual connections (it reads `attention_norm`, `ffn_norm` and `shortcut_moe_pre_norm` only), and `mtp_linear` (q4g64, `[3,072, 6,144]`) with `mtp_norm`, `mtp_norm_e` and `mtp_norm_h`.

`quench_nemochonk.json` holds: the format; the source's name and the SHA-256 of its `params.json` and index; the recipe; the allocation file, its SHA-256, counts and bits per weight; the MTP expert format; the affine conventions; the expert layout, record and matrix shapes; the dimensions each kernel family's `*_dims` struct needs (residual, GDP with the conv row split, attention with the indexer and its key cache format, MoE); the 40 blocks (`block`, `mixer`, `mix_layer`, `ffn`, `ffn_layer`); MTP and vision; what was dropped and widened; the `quant` map; the shards, plan SHA-256 and total size.

### Streaming, memory and resuming

- Every output tensor's dtype, shape and offset is planned from the source index and the allocation before any weight is read, so each shard's header is written first and the data streams after it.
- Experts run in two `spawn` worker processes, four experts a job, each reading its own experts with `pread` and `F_NOCACHE` (the live server's page cache is left alone); the writer also sets `F_NOCACHE`. Large matrices (embedding, head, dense FFNs) are quantised in row chunks of 16 M source values.
- A shard is written as `NAME.partial` and renamed when complete. The plan SHA-256 covers the allocation, the MTP width, every output tensor and the layout, and the source checkpoint's content: a SHA-256 over `params.json`, the index, `tekken.json` and every byte of the four shards (28.6 s for the 59 GB preview, read with `F_NOCACHE`), so a same-shaped but different checkpoint cannot reuse shards. A rerun skips shards whose size matches the plan and whose header carries the same plan SHA-256 (tested: a run stopped during shard 2 and rerun skipped shard 1, and shards 1 and 2 were byte-identical to the full run's); an `flock` on `.convert-lock` refuses a second run on the same folder; `.convert-plan` holds the plan's SHA-256, and a rerun against a different plan is refused. `model.safetensors.index.json`, `quench_nemochonk.json` and the copied files are written last, so a folder without the index is unfinished.
- `--replace` rewrites a finished folder in place: it removes the index first (so the folder reads as unfinished) and rewrites every shard whose header names another plan. The folder was rewritten this way when the padding tensors were added (874 s); all 1,990 tensors' bytes have the same SHA-256 as before, so the round trip and KL results below carry over. The first run took 833 s under `nice -n 10`: 24–29 s a layer of experts (38 s for the MTP head's, all at q2g128a), 36 s for the two rest shards. The main process read 9.5 GiB; the workers read the experts (44.6 GiB of MXFP4 by the reader's tally, not counted during the run).

Memory was measured on a rerun of three representative shards (one MoE layer's experts and both rest shards) under `/usr/bin/time -l`, since the full run was not wrapped: the main process peaks at 2.80 GiB (2,869 MiB) while it quantises the head (it holds the head's 0.8 GiB of codes until the shard's write), each worker at 0.70 GiB, so the conversion stays under 4.2 GiB in all. The rest shard's payload was bit-identical to the full run's.

### Verification

`verify --study` (`build/verify.json`, not committed) reads the written files with its own header parser. It exits 1 when any requested check fails: structure, the NumPy round trip, the study's torch rules (with `--study`) or the allocation file's SHA-256 (with `--alloc`).

- **Structure.** 1,990 tensors in 31 shards; every tensor on a 16-byte file offset, every size equal to its shape, each shard's ranges, its 245 `__pad__` tensors included, tiling the byte buffer from 0 to the end of the file with no hole, the index agreeing with the headers. No problems. `safetensors` 0.x `safe_open` opens all 31 shards.
- **Allocation.** The recorded SHA-256 equals `tools/nemochonk_alloc_ks33mg.json`'s (`fef35342…5e9da8`); the plan refuses a file whose counts disagree with its widths or whose layers are not the checkpoint's MoE layers.
- **Round trip.** Dequantised from the written bytes and compared with quantising the re-read source two ways: the converter's numpy rules, and the study's own torch `fake()` (`affine` and `affine_free` in `tools/nemochonk_quant_study.py`). 22 matrices on 128–256 random rows each (head, embedding, `mtp_linear`, three router gates, 16 others), and 30 experts found through the stored table: three of each width in layers 5, 36 and 66 (the first, middle and last MoE layers), three MTP experts, up and down. **All 82 matrices (22 + 60) are equal to both bit for bit**, so no group's clip choice broke a near-tie differently from the study's summation order. Eight copied tensors (`A_log` widened, `conv_w`, `o_norm`, read logits) are exact.
- **`quench check`** reads the folder through the converted path keyed on `quench_nemochonk.json` (`m5_converted_load`, `m5_check_converted`): all 1,990 tensors and every expert table check, and it plans 34.03 GiB at 65,536 positions with copied drafts (`make nemochonk-converted-check`). Before that path it refused the folder (`layers.5.experts.table: unknown tensor namespace`).

### KL on the converted bytes

`tools/nemochonk_convert_eval.py` reruns the study's eval with the written checkpoint as the candidate: one oracle pass over the nine eval rows (4,608 IDs) and the twelve held-out chat prompts (576 IDs), with the unmodified model (the study's base) and a variant whose every weight is read back from the converted files and dequantised there (experts through the stored table, the embedding, the head, the small tensors and the split `conv_w` included). A wrong layer, expert or row would show here, which the per-tensor round trip cannot.

```
nice -n 10 build/venv/bin/python -I tools/nemochonk_convert_eval.py --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
    --out ~/models/NemoChonk-95B-A7B-KS33mg-quench --threads 4
```

| | KL | Top-1 | dNLL | KL ood | Held-out chat | Held-out KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Converted checkpoint (q8g64 head) | 0.1807 | 85.4% | +0.138 | 0.155 | 83.5% | 0.206 |
| Study, KS-33mg/R-q4 (q6g64 head, fake-quantised) | 0.1812 | 85.3% | +0.138 | 0.155 | 83.5% | 0.206 |

The converted checkpoint reproduces the study's row to the head's difference (0.0005 KL, under the 0.01 noise floor). Per category: code 0.213, data 0.031, ood 0.155, prose 0.235. "Why is the ocean salty?" at effort low again agrees on 24 of 48 IDs (KL 1.09). The pass took 988 s with four threads under `nice -n 10`, at a peak resident set of 9.8 GiB (12.6 GiB footprint); the live server stayed up. Results go to `build/nemochonk-study/results_converted.json` (not committed).

### Tried and dropped

| Idea | Size | Result | Verdict |
| --- | ---: | --- | --- |
| Head at q6g64, as the study recommends | −0.19 GiB | no 6-bit linear op (`q35_affine_linear` takes 4 and 8 bits) | q8g64; the study measured q8 no different from q6 |
| Fusing `wq|wk|wv` into one q4g64 matrix and `w_decay|w_beta` into one q8g64 (as [the GDP section](#what-the-adapter-will-need) suggests) | same | the merged emitters take separate `q35_matrix`es and pass `w_row` 0 | kept separate; the bytes of a row-wise concatenation are the same, so the adapter can still fuse by binding |
| Folding the FP8 qscales (quantising the FP8-rounded weights) | same | not measured | not done; the study and the fixtures requantise the BF16 source |
| Storing the widths (`U8 [512]`) and building the table in the adapter | −10 KiB a layer | | the full table is stored, as the owner asked; the widths are its first column |
| One worker process | | 0.14 s an expert at q2, 0.067 s at q3 and q4, so about 27 minutes by that estimate (not run) | two workers: 14 minutes measured |
| Search slices of 2,048, 8,192 or 32,768 groups | | 0.141–0.151 s an expert at q2 | 8,192 kept; no difference |
| MTP experts at q3g128c | +0.37 GiB | not measured | q2g128a, as the study sized the head (0.89 GiB); MTP acceptance is unmeasured at any width |
| A torch converter | | | numpy only, so the core's tests run on Linux without torch |
| Zero gaps between tensors without index entries | | the first conversion did this; `safetensors` 0.x refused the two rest shards ("invalid offset"), and the format forbids holes in the byte buffer | gaps are now `__pad__.<n>` U8 tensors; every shard opens with `safe_open` |

## Engine

`src/nemochonk.c` (`mk/nemochonk.mk`) is the `QD_ARCH_MISTRAL5` adapter. It runs the converted checkpoint through the merged kernels, wired by the Metal-free graph builder `src/nemochonk_graph.c`, whose scratch requests the planner also counts.

- **Open.** Opening reads `params.json` and `quench_nemochonk.json` and checks every tensor and expert table (`m5_check_converted`). It maps the trunk's shards in place (the MTP head stays on disk) and binds each block's mixer and FFN by the names in [files and tensor names](#files-and-tensor-names). Buffer 0 is reserved, so a handle of 0 always means "unbound".
- **Refused.** The original checkpoint ("convert it with tools/nemochonk_convert.py"), `--mtp N`, DFlash, quantized KV and image input.
- **[Copied drafts](copy-drafts.md#hybrid-recurrent-adapters).** With `copy_gram` (the server's default, 8) a decode step forwards up to eight rows in one `NCR_DECODE | NCR_CAPTURE` graph (`NK_VERIFY`). Every row goes through the readout, head and argmax. The GDP blocks write their state and conv window after each row into the checkpoint buffers. A rejected row restores the accepted row's checkpoint (`nk_forward_rollback`, which calls `ncg_emit_restore` per GDP block). A block never spans the indexer's top-k, where a one-row step switches between dense and sparse attention.
- **Prefill.** Chunks of up to the chunk size (2,048 by default, from the provider policy), split further at the request's `splits`. Only the last row goes through the readout and the q8g64 head.
- **Decode.** One token per graph in `NCR_DECODE` mode. Greedy argmax runs on the GPU, and host sampling uses the shared sampler. The stream callback may replace an ID, which is how the tests teacher-force.
- **Graph variants.** Graphs are saved and replayed with patched parameters (the Qwen3.5 adapter's scheme, up to 64 variants).
- **Between requests.** Streamed requests can [reuse a prefix](#prefix-reuse). A cold prefill zeroes the GDP state and conv windows, then writes each attention row before reading it. Fixed-ID generation always starts cold. Other conversations can be [parked](#parking) in host memory. There is no MTP or vision.
- **Scratch.** When the engine opens, it builds the largest graph (one chunk ending at the capacity) without running it. Every later graph runs in those buffers.
- **Debug taps.** `set_taps` with any layer list records each block's last-row streams and MoE routing into a tap buffer (`tap` returns it); with none, no ops are added. `tools/nemochonk_tap_bisect.py` uses them.
- **Rollback hooks.** `NCR_CAPTURE` and `ncg_emit_restore` stay in the emitters. The adapter allocates no checkpoints (they point at a dummy buffer) and never runs the hooks. They are untested at the engine level.

### Logit gates against the oracle

`tests/nemochonk_engine_test.py` compares the engine's final logits with Quench's own CPU oracle (`tools/nemochonk_reference.py` with `tools/nemochonk_convert_eval.py`'s `Converted` policy, which dequantises every weight from the converted files) on the same converted weights. These numbers are agreement with that oracle, not with vLLM or Mistral's release.

The run has four phases:

1. **Prompts:** write the prompt IDs.
2. **Engine:** greedy decoding of 64 IDs per prompt through `build/qwen35_cli`, saving every step's BF16 logits, under `quench-build gpu --consumers-paused`.
3. **Oracle:** one teacher-forced forward over each prompt plus the engine's own continuation, on the CPU at `nice -n 10`.
4. **Compare.**

Both sides see the same prefix at every position. "Greedy prefix" is the number of steps before the first position where the oracle's argmax differs from the engine's choice. Up to that point it is exactly the oracle's own greedy continuation. The gates were committed (86fb76c) before the first comparison.

The four prompts were:

- **prose:** "The history of the printing press begins in", 9 IDs.
- **code:** a `fibonacci` stub, 15 IDs.
- **chat:** "How many primes are there below 100?" at effort low, 24 IDs.
- **long:** the first 3,200 characters of this file, 854 IDs, prefilled in three chunks of 256, 256 and 342.

All positions stay under 2,048, so the indexer selects every key.

| Prompt | Mean KL | Max KL | Top-1 | Greedy prefix | Disagreements (largest oracle gap, logits) |
| --- | ---: | ---: | ---: | ---: | --- |
| prose | 0.00078 | 0.0048 | 63/64 | 32 | 1 (0.011) |
| code | 0.00357 | 0.117 | 63/64 | 50 | 1 (1.008) |
| chat | 0.00027 | 0.0041 | 64/64 | 64 | 0 |
| long | 0.00236 | 0.011 | 61/64 | 7 | 3 (0.099) |
| all 256 positions | 0.00175 | | 98.0% | | |

| Gate (fixed beforehand) | Result |
| --- | --- |
| Mean KL(oracle ‖ engine) ≤ 0.03, all positions | pass, 0.00175 |
| Mean KL ≤ 0.06 per prompt | pass, at most 0.00357 |
| Top-1 ≥ 95% | pass, 98.0% |
| Every disagreement a near tie: oracle gap < 1.5 logits and the engine's margin for its choice ≤ 0.25 (the rule since the bisection; see [tried and dropped](#tried-and-dropped-7)) | pass; worst oracle gap 1.008 (code), worst engine margin 0.125 |
| *First rule, reported only:* every disagreement within 1 logit of the oracle's top | fail on code, 1.008 logits; pass on the other three |
| Reset: the prose prompt after the long request, in the same process, repeats its IDs and logits bit for bit | pass |
| Prefill of prompt + 32 IDs against decode step 32: KL ≤ 0.01, same argmax | pass, KL 0.0022, largest logit difference 0.47 (at code step 50, not gated, the two paths differ by KL 0.030 with different argmaxes; below) |
| Long prompt in one chunk against three: KL ≤ 0.01, same argmax | pass, identical bits |
| Negative control, another prompt's oracle: mean KL above 0.3 and top-1 below 95% | pass (fails as it should), KL 19.6, top-1 0.4% |
| Negative control, the oracle one position later: same | pass (fails as it should), KL 13.3, top-1 0% |

#### Bisecting the two divergences

The engine's debug taps (`set_taps`; `"taps"` in `build/qwen35_cli`) record, after every block, the last row's three streams and, for an MoE block, its router logits, chosen IDs and weights. With taps off no ops are recorded, and with taps on the gated code run repeated its 64 IDs. `tools/nemochonk_tap_bisect.py` compares three runs block by block at each divergence:

- **decode:** the engine decoding to the step;
- **prefill:** the engine prefilling the prompt plus its own IDs up to the step;
- **oracle:** the CPU oracle teacher-forced on the same IDs (395 s, `nice -n 10`, peak 4.9 GiB).

Routing keys are sigmoid(router logit) + router bias, and a block's margin is its 10th key minus its 11th. Stream differences are the largest absolute difference relative to the largest value.

**Code step 50.**

- **Blocks 0–7 agree.** Decode, prefill and oracle are within 0.43% of each other everywhere. All three choose the same ten experts in blocks 3, 4, 5 and 7. Prefill and decode differ by 3e-6 after block 0 and 0.14% after block 1, the first dense FFN.
- **Block 8 (sublayer 14, GDP + MoE) is the first routing difference.** Decode routes expert 212 where prefill and the oracle route 287.
  - Keys for 212 / 287: decode 0.09366 / 0.09357, prefill 0.09321 / 0.09337, oracle 0.09309 / 0.09390.
  - The 10th–11th margins are 8.8e-5 for decode, 1.65e-4 for prefill and 8.1e-4 for the oracle.
  - The two experts' keys differ by less than 0.0009 on every side. After the swap, decode's streams are 2.1% from the oracle while prefill stays at 0.55%.
- **Decode flips again at block 13** (216 for 425; decode margin 1.3e-4), at 4.4% from the oracle against prefill's 0.72%.
- **Prefill flips at block 17** (19 for 210; prefill margin 9.6e-4, oracle margin 3.4e-3). From there all three paths drift by 5–18%.
- **Logits.** Decode ends at an exact BF16 tie (" are" = " need" = 16.875). Prefill picks the oracle's " need" by 0.5 logits.

So the divergence is a near-tie routing flip at block 8, not a decode bug. Below block 8 the decode path matches prefill and the oracle as closely as prefill does. The flip comes from rounding differences of a few 1e-4 in router keys whose 10th and 11th experts are 9e-5 apart.

**Long step 7.**

- **Engine paths agree.** Decode and prefill route identically in all 32 MoE blocks, stay within 1.2% of each other, and both choose ID 1327.
- **The oracle differs first at block 23** (sublayer 41): it routes 407 where the engine routes 450.
  - Keys for 450 / 407: decode 0.30073 / 0.29918, oracle 0.29985 / 0.30044.
  - Margins: engine 1.6e-3 (decode) and 8.9e-4 (prefill), oracle 5.9e-4.
- **Later near ties:** blocks 28 (oracle margin 1.7e-4), 34 and 37 (decode margin 5.9e-5).
- **Logits.** The engine's two candidates tie exactly in BF16 (margin 0). The oracle prefers its choice (1376) by 0.053 logits.

So this first divergence is also a near tie, on both the routing and the logits.

**All five disagreements** in the gate run are ties on the engine's side. Its logit for its choice is 0, 0.0625 or 0.125 above its logit for the oracle's top: at most one BF16 step at logits of 16–32. The oracle's preference is between 0.011 and 1.008 logits.

| Prompt, step | Engine chose | Oracle's top | Oracle gap (logits) | Engine margin (logits) |
| --- | ---: | ---: | ---: | ---: |
| prose 32 | 1046 | 1413 | 0.011 | 0.125 |
| code 50 | 1907 | 2731 | 1.008 | 0 |
| long 7 | 1327 | 1376 | 0.053 | 0 |
| long 12 | 5936 | 119198 | 0.037 | 0.125 |
| long 48 | 1348 | 2610 | 0.099 | 0.0625 |

The oracle run took 684 s (6 threads, `nice -n 10`) with a peak footprint of 5.0 GiB. The engine phase took one GPU window. The live server's `/health` was `ok` after each window.

### Long-context gates (past 2,048 positions)

Below 2,048 positions the indexer selects every key, so the gates above never run the sparse path. `tests/nemochonk_long_test.py` does. It prefills a 3,584-ID prompt in two chunks (2,048 + 1,536) and decodes 128 IDs greedily from position 3,584. So the last 1,536 prefill rows and every decode step attend only to the indexer's top 2,048 keys.

- **Prompt:** `docs/nemochonk.md` as merged in #249 (`git show 48ed78b:docs/nemochonk.md`), from character 3,200, cut to 3,584 IDs. The test asserts its sha256.
- **Oracle:** Quench's CPU oracle through the `Converted` policy, as above, with `fp8_index_keys` on to match the engine's FP8 E4M3 indexer-key cache. It is teacher-forced on the prompt plus the engine's continuation. A second, dense variant of the same sequence (top-k past the length, so every key is attended) shows how much the selection moves the logits.
- **Gates:** committed in 8e57fdf before the engine or the oracle ran. The thresholds are those of the gates below 2,048. The self-checks accept a differing argmax only for an engine tie within 0.25 logits, the case the code step 50 bisection found. The selection gate (engine closer to the sparse oracle than the dense one) applies only when the dense oracle is at least KL 0.01 from the sparse one.

| Gate (fixed beforehand) | Result |
| --- | --- |
| Mean KL(oracle ‖ engine) ≤ 0.03, 128 positions | pass, 0.00230 (max 0.0139, p95 0.0063) |
| Top-1 ≥ 95% | pass, 97.7% (125/128; greedy prefix 1) |
| Every disagreement a near tie (oracle gap < 1.5 logits, engine margin ≤ 0.25) | pass; steps 1, 50 and 123, worst oracle gap 0.026, worst engine margin 0.125 |
| Reset: a short prompt after the long request repeats its IDs and logits bit for bit | pass |
| Prompt split at 1,024 and 3,000 (three chunks) against chunks of 2,048: KL ≤ 0.01, same argmax or an engine tie within 0.25 | pass, identical bits |
| Prefill of prompt + 32 IDs against decode step 32: KL ≤ 0.01, same argmax or an engine tie within 0.25 | pass, KL 4.9e-7, same argmax, largest logit difference 0.28 |
| Negative control, the oracle one position later: fails mean KL by 10× and top-1 | pass (fails as it should), KL 9.25, top-1 0% |
| Selection: engine closer to the sparse oracle than the dense one, when dense is ≥ KL 0.01 from sparse | not applied: dense is KL 0.0022 from sparse |

**The logits barely see the selection.** On this prompt the dense oracle is KL 0.0022 from the sparse one, with 94.5% top-1 agreement. That is about the engine's own distance from the sparse oracle (0.0023). The engine is 0.0029 from the dense one, slightly farther, but the difference is inside the noise, so the gate was not applied. A logit-level pass therefore does not show that the engine selects the right keys. It does show that sparse decoding past 2,048 positions keeps the oracle's output.

Position by position (`compare` prints these as `REPORT` lines), the logits do not settle it either:

- **Closer per position.** The engine is closer to the sparse oracle at 71 of 128 positions.
- **Where the oracles differ most.** Over the 16 positions where sparse and dense differ most, its mean KL is 0.0047 to sparse and 0.0077 to dense.
- **Where the argmaxes differ** (steps 1, 50, 58, 68, 82, 87 and 123), the engine chose the sparse oracle's token four times and the dense oracle's three times.
- **The three disagreements.** The engine's three disagreements with the sparse oracle (steps 1, 50 and 123) are all among the positions where dense attention flips the sparse oracle's near tie.

**Block-level evidence (reported, not gated).** The engine's per-block taps at position 3,583, the last prompt row, were compared with both oracles. Two engine paths were tapped:

- **Prefill:** the row prefilled in the second chunk.
- **Decode:** the prompt less its last ID prefilled, then that ID forced through one decode graph (the `engine-taps` phase).

The number is the RMS of the difference over the RMS of the oracle's row:

| Block (attention unless noted) | Prefill vs sparse | Prefill vs dense | Decode vs sparse | Decode vs dense | Sparse vs dense |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.0034 | 0.0036 | 0.0034 | 0.0036 | 0.0012 |
| 7 | 0.0036 | 0.0068 | 0.0034 | 0.0067 | 0.0058 |
| 12 | 0.0051 | 0.0081 | 0.0048 | 0.0078 | 0.0067 |
| 17 | 0.016 | 0.023 | 0.016 | 0.023 | 0.018 |
| 22 | 0.084 | 0.087 | 0.025 | 0.035 | 0.031 |
| 27 | 0.079 | 0.080 | 0.065 | 0.034 | 0.070 |
| 32 | 0.067 | 0.064 | 0.055 | 0.038 | 0.062 |
| 36 | 0.070 | 0.059 | 0.061 | 0.043 | 0.065 |
| 39 (last, GDP + dense) | 0.061 | 0.055 | 0.095 | 0.089 | 0.055 |

- **Blocks 7, 12 and 17.** Here sparse and dense differ by more than the engine's rounding (block 3's 0.0034 against 0.0012). Both engine paths sit with the sparse oracle, at about half the distance.
- **Blocks 22–39.** Routing near ties move every path by 3–9%: decode and prefill differ from each other by 5–8% there. These blocks say nothing about the selection: decode is closer to dense at 27–36, and prefill at 32–39.

This is one row of one prompt.

**Cost.** The engine phase took one GPU window (open 8.9 s, the 3,584-ID prefill 6.3 s, 128 IDs in 2.0 s), and the decode taps a second. The oracle ran both variants over 3,711 positions in 715 s (6 threads, `nice -n 10`), with a peak footprint of 6.4 GiB. The live server's `/health` was `ok` after the window.

### Speed

Measured with `build/quench-generate` (64 output IDs, chunk 2,048, capacity = prompt + 63, greedy, no MTP, thermal state 0) on the M5 Max. The prompts repeat the long prompt's IDs. Prefill throughput is prompt IDs over the summed chunk times.

| Prompt IDs | Chunks | First ID (s) | Prefill (IDs/s) | Decode (IDs/s) | Graph variants |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 0.27 | 475 | 81.0 | 2 |
| 512 | 1 | 0.84 | 611 | 78.5 (77.9 on a rerun) | 2 |
| 2,048 | 1 | 3.31 | 618 | 34.3 †, superseded: 66 in the rerun below | 3 |
| 8,192 | 4 | 17.44 | 470 † | 36.6 †, superseded: 63–64 below | 6 |

† Past 2,048 positions the sparse indexer path runs (top-2,048 selection, the extra five ops an attention block); the [long-context gates](#long-context-gates-past-2048-positions) cover it.

**Rerun, December 18 (thermal state 1).** The same build ran `build/quench-generate MODEL --ids-stdin --tokens N --chunk 2048` on prompts cut from or repeating the long-context gates' 3,584 IDs, two fresh processes each. The `engine-taps` phase of `tests/nemochonk_long_test.py` now repeats these runs:

| Prompt IDs | Decode IDs | Chunks | First ID (s) | Decode (IDs/s) |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 64 | 1 | 3.29 | 66.1–66.4 |
| 3,584 | 128 | 2 | 6.28–6.57 | 65.7–66.2 |
| 8,192 | 64 | 4 | 16.0–19.2 | 63.3–63.8 |

This supersedes the 2,048 and 8,192 rows of the table above: their 34.3 and 36.6 IDs/s were not reproduced. The cause was not found. Between that table (801d3ad) and the merge, the engine sources changed only in c963034, which adds debug taps that record no ops when off. The earlier run used the 854-ID long prompt's IDs. `build/qwen35_cli` agrees with the rerun: 63 IDs/s over the gates' 128 steps. The 3,584-ID runs generated the same 128 IDs as the gate run. A 2,048-ID prompt decodes entirely past position 2,048, so its decode rate is the sparse path's. No evictions. Opening took 0.7–0.8 s with warm pipelines and page cache, and 9.8 s (all prewarm) the first time.

### Sparse attention on the M5 Max

`nca_index_score` specializes the four indexer heads and `nca_attend` specializes the 256 channels of the converted checkpoint. Other head counts and widths keep the general loops. Both variants use the same dispatches, score bands, FP8 key conversion, top-k cutoff and order of the reductions. The 51 attention fixture cases passed, including rollback across 2,048. Separate exact tests exercise one, four and eight indexer heads and 32-, 96- and 256-wide attention with Metal API and shader validation.

The [kernel comparison](../tools/nemochonk_attention_bench.py) uses synthetic tensors. It starts with 2,048, 3,583, 8,191, 32,767, 65,535 or 130,976 cached positions and appends one or 64 rows. The metallib from `909179d` is the control. The next merge `d69c53d` produced the same control metallib. Build both with `make stage-probe build/stages.metallib`. Pass the two library paths to this command from the candidate checkout after pausing consumers and draining the service.

```sh
quench-build benchmark --consumers-paused -- sh tests/qwen35_gpu_guard.sh \
  python3.15 tools/nemochonk_attention_bench.py "$baseline" build/stages.metallib build/nca.jsonl
```

On December 18, 2026 the [36 comparisons](../benchmarks/nemochonk-attention-2026-12-18.csv) matched bit for bit on the 48 GiB M5 Max with macOS 27.2.1. All had nominal thermals, normal memory pressure and zero measured swapouts. Order alternated across shapes. Each stage ran once to warm up and 17 times for timing, with six dispatches per sample at one row and two at 64 rows. The times are wall microseconds per dispatch, including command encoding, submission and completion notification divided by the repeat count. The table gives the median of the six ratios of candidate to control time, each using the medians for that shape.

| Stage | 1 row | 64 rows |
| --- | ---: | ---: |
| Index scores | 0.620 | 0.485 |
| Selection (unchanged) | 1.006 | 1.007 |
| Attention | 0.338 | 0.334 |

Attention was faster in all 12 shapes. Index scoring was slightly slower at 2,048 past positions and 64 rows. These timings exclude projections, cache updates and the rest of the model.

On `NemoChonk-95B-A7B-KS33mg-quench` the two libraries produced identical full logits, layer-zero taps and 24 greedy IDs apiece from prompts of 24, 854, 2,047, 2,048, 2,305 and 3,583 IDs (capacity 4,096, chunk 512). A separate 128-output comparison used 2,048 and 3,584 prompt IDs and matched all IDs in five alternating pairs. No pair qualified for timing because of thermal changes, memory pressure or swapouts.

A [second comparison](../benchmarks/nemochonk-decode-2026-12-18.csv) held the `qwen35_cli` binary fixed and changed only the metallib. With BF16 KV, capacity 2,304, chunk 256 and 2,048 input IDs, all ten fresh processes emitted the same 96 greedy IDs. Pair zero warmed both builds. In pair three memory pressure rose during the candidate request, so both timings were excluded. The other three pairs on AC power had nominal thermals, normal pressure and zero swapouts. We alternated the starting build and waited at least 18 seconds before each process.

| Median of eligible runs | Control | Specialized |
| --- | ---: | ---: |
| First ID, seconds | 3.560 | 3.555 |
| Next 95 IDs, IDs/s | 67.23 | 76.96 |
| Request through JSON reply, seconds | 4.970 | 4.794 |

The specialized build decoded faster in all three pairs. Opening the model is timed separately. Each build reported 35,827,941,376 device bytes including 140,841,344 scratch bytes. The CSV's process footprint is a separate host measurement. To reproduce the input, concatenate `f"Record {i}: station {i * 37 % 401} received {i * 19 % 107} crates.\n"` for `i in range(256)`, encode with `tools/nemochonk_reference.py`'s `text_tokens` including BOS and take the first 2,048 IDs. Hashes of prompt and output IDs cover little-endian unsigned 32-bit integers.

Checkpoint manifest SHA-256 was `aaaaed9c4893decb109aba2dbe1995c8bd0810fadcf18f08f445022d6e33d0cd` for these runs. To recompute it, hash the output of `LC_ALL=C shasum -a 256 model-*.safetensors model.safetensors.index.json params.json quench_nemochonk.json tekken.json` in the model directory.

### Token embedding memory

A 262,144-row input table supplies at most one token per position. The converted KS33mg checkpoint stores 1,536 bytes of codes, 96 bytes of scales and 96 bytes of biases per row. Binding the full tables costs 432 MiB. The [input reader](../src/nemochonk_embedding.c) maps all three files or slices read-only on the CPU. It copies just the packed rows for `min(chunk, capacity)` positions into shared Metal buffers. The existing GPU kernel reads sequential indices and performs the same dequantization. The engine keeps the original token IDs for sampling, prefix matching and output. Repeated IDs and rows from either end of the vocabulary use the same lookup.

The planner and [checkpoint binder](../src/checkpoint_bind.c) use the same predicate to omit the three tables from resident weights. [State](../src/plan_mistral5.c) includes the three row buffers, rounded separately to 16 KiB. At 2,048 rows they total 3.375 MiB. At 128 rows they total 224 KiB. The CPU mappings still use virtual address space, and pages touched by the lookup can remain in the file cache. The Metal difference does not measure total host memory saved.

On December 18, 2026 we used fresh `qwen35_cli` processes with the same KS33mg checkpoint, BF16 KV and [control](https://github.com/DeeStiz/quench/commit/b052a46a8b17b7f39eb78b3a43bb38ab6c866db1) on the 48 GiB M5 Max. The table compares Metal bytes at open with the new total predicted by `quench check`.

| Capacity | Chunk | Control | Staged input | New plan | Measured saving (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 2,048 | 36,752,736,256 | 36,307,255,296 | 36,306,599,936 | 424.84 |
| 128 | 2,048 | 35,782,885,376 | 35,334,062,080 | 35,333,586,944 | 428.03 |
| 2,304 | 256 | 35,827,941,376 | 35,379,380,224 | 35,378,872,320 | 427.78 |

The difference between the predicted saving of 428.625 MiB and the measured 424.84 MiB at default capacity includes the change from a private span builder to the shared binder. The measured allocation is 640 KiB above the plan. The device's working set still has little room for other models.

All eight comparisons matched the complete output IDs, logits and first-layer values. At default capacity we used 9, 24, 2,048 and 2,305 prompt IDs, then 24 greedy IDs. With capacity 128 we used prompts of 15 and 112 IDs with 16 outputs. With 256-row chunks we split the 24- and 2,060-ID prompts across calls and compared 24 outputs each. Host pressure and swap activity during the default-capacity runs exclude them from speed comparisons.

### Scratch reuse

The graph reuses eleven Metal buffers across the GDP, attention, dense, MoE and readout phases. Within a phase, tensors that can be live together have separate storage. Sorting each phase's requests by size lets the largest request in each phase share a handle, then the second largest, and so on. The stream and mixer buffers have explicit last consumers. For example, a routed block can write its packed expert input over the original streams once the shortcut has read them. The alternate streams and the router logits, IDs and weights stay live through their respective consumers. The graph records the shared handles so the barrier planner sees the dependencies.

An attention band has at most 33,554,432 F32 scores (128 MiB). Each query still evaluates every eligible key in order. Once the selector has written that band's indices it can reuse the scores for the next band. The indices keep their absolute row offsets. No cache entries are evicted and the query, key and output projections run once per chunk.

| 65,536 positions, chunk 2,048 | Before | With reuse and banding |
| --- | ---: | ---: |
| Scratch bytes | 1,513,239,104 | 480,788,480 |
| Metal bytes at open | 37,785,174,016 | 36,752,736,256 |
| Planned bytes | 37,788,516,352 | 36,756,045,824 |

The converted KS33mg checkpoint on the M5 Max used 984.6 MiB less Metal memory. The header-only 131,072-position plan uses the same amount of scratch. The increase is entirely KV. On a 48 GiB host this model can still cause memory pressure.

The M5 Max comparison used fresh `qwen35_cli` processes, BF16 KV and 24 greedy IDs per prompt. The two short prompts, the 854-ID fixture and prompts of 2,043, 2,072 and 2,305 IDs matched on complete ID lists, BF16 logits and debug taps. Host pressure and swap activity exclude this comparison from timing claims. `make nemochonk-attn-gpu-test` compares 528 queries at 65,536 keys with the same prefill split into 256 and 272 queries. Selected indices and outputs matched exactly. `make mistral5-config-test` checks buffer sizes and overlapping lifetimes without Metal.

### Memory

These measurements predate [scratch reuse](#scratch-reuse). They document the original allocation and the full-chunk planning correction in #249.

| Prompt IDs | Metal allocated | Engine scratch | Plan's scratch (`--prompt N --tokens 64`, capacity 65,536) | Process footprint |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 33.37 GiB | 152.0 MiB | 1,443.1 MiB | 0.34 GiB |
| 512 | 33.52 GiB | 308.9 MiB | 1,443.1 MiB | 0.50 GiB |
| 2,048 | 34.16 GiB | 947.6 MiB | 1,443.1 MiB | 1.13 GiB |
| 8,192 | 34.26 GiB | 995.6 MiB | 1,443.1 MiB | 1.23 GiB |
| 65,536 capacity (the gate run) | 35.19 GiB | 1,443.1 MiB | 1,443.1 MiB | – |

- **Metal allocated** is `metal_allocated_bytes`: the mapped weights plus every buffer.
- **Process footprint** is `peak_process_bytes`, which `/usr/bin/time -l` confirms as the peak footprint. It counts the engine's own allocations, not the file-mapped weights.
- **Plan's scratch** is for an engine opened at capacity 65,536 with a 2,048-row chunk, as the server opens it. Such an engine primes and keeps the whole chunk's scratch whatever the prompt length (`nk_open`, `nk_forward_prime`), so `--prompt` no longer shrinks it; an earlier version planned 184.0 MiB for 128 IDs against the 1,443.1 MiB that engine allocates (Codex review, PR #249). `quench-generate` opens with capacity prompt + 63 and a chunk of at most the prompt, so its scratch is smaller. At capacity 65,536, plan and engine agree to the byte.

### Not verified

- The indexer's key selection at the logit level. Past 2,048 positions the logits pass every gate, but on the tested prompt dense attention is only KL 0.0022 from sparse. Only the block-level look at one row ([long-context gates](#long-context-gates-past-2048-positions)) favours the sparse oracle, for both prefill and decode, at blocks 7–17.
- Past 2,048 positions: more than one prompt, and positions past 3,711.
- The MTP rollback hooks at the engine level.
- Host sampling against an oracle. It is seeded and repeatable through the server, but its distribution was not checked.
- NemoChonk coexisting with every optional server lane at once. The private server test ran the primary, NemoChonk and Qwen3-TTS, so the image and Decision lanes were not exercised while NemoChonk is active.
- The `force` option of `build/qwen35_cli` beyond the decode taps. Those taps depend on it. In that run, the forced step's next ID (1096) equals the gate run's first ID, and at block 3 decode and prefill differ by 1.3e-4.
- Contexts longer than 8,192 (speed and memory only up to 8,192; logits only up to 3,711).

### Tried and dropped

- **Skipping `__pad__.<n>` tensors in the reader** (as the converter's change did). This left holes in each shard's payload, and the reader refused the folder ("gap or overlap in tensor ranges"). The pads now tile the payload as spans but are not indexed as tensors.
- **Reading `ffn_layer` as an MoE block's own FFN sublayer.** The converter writes the mixer's sublayer, where an MoE block's weights sit, so blocks 3 onward were refused. The check now expects the mixer's sublayer for MoE blocks.
- **Letting the first mapped weight take buffer 0.** The binder's "unbound" marker is 0, so `layers.5.experts.table`, the first tensor of the first shard, read as unbound. Buffer 0 is now reserved.
- **Max-abs relative difference as the block-level stream metric** for the long-context look. It is the bisection's metric, but over one row of 9,216 values it follows single outliers. At block 22 it put the engine closer to the dense oracle (0.0299 against 0.0306) while the RMS ratio puts it closer to the sparse one (0.084 against 0.087). The report uses the RMS ratio. Neither is gated, and the metric was changed after seeing the numbers.
- **64 decode steps for the long-context gates**, as in the gates below 2,048. With one prompt, 95% top-1 would have allowed three disagreements, and the earlier 854-ID prompt had three in 64. It was raised to 128 before the first run, adding 2% to the oracle's positions.
- **The first near-tie rule: every disagreement within 1.0 logit of the oracle's top, the oracle's margin alone.** Committed before the first comparison, it failed at code step 50 by 0.008 logits.
  - **What failed:** the [bisection](#bisecting-the-two-divergences) traced the failure to a routing near tie at block 8 (experts 212 and 287, decode margin 8.8e-5, oracle margin 8.1e-4), where decode, prefill and the oracle agree within 0.43% beforehand. The engine's logits then tie exactly.
  - **Why the rule was wrong:** it judged a divergence by the oracle's confidence only. A near-tie flip several blocks upstream can leave the oracle confident while the engine is exactly undecided.
  - **The replacement:** a disagreement passes when the oracle's gap is below 1.5 logits and the engine's own logit for its choice is at most 0.25 above the oracle's top (two BF16 steps at |logit| 16–32), so it rejects a confident wrong answer on the engine's side.
  - **Evidence:** all five disagreements meet it, with engine margins of at most 0.125 and oracle gaps of at most 1.008. The first rule's result is still printed for each prompt (fail on code, pass elsewhere). All other gates are unchanged, and `compare` exits 0.

## Chat server

`quench-server` serves the converted checkpoint as an alternate LLM. The adapter, provider policy row and chat format were already in place, so the server needed no engine changes. The new parts are tests and a corrected policy comment.

```sh
build/quench-server ~/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp ... \
  --alt-model ~/.quench/models/NemoChonk-95B-A7B-KS33mg-quench
```

The model ID is the folder name, `NemoChonk-95B-A7B-KS33mg-quench`, unless it is given as `NAME=DIR`. With a 2,048-row chunk the defaults, copied drafts included, plan 34.03 GiB at 65,536 positions. The 131,072-position plan is 34.59 GiB. Both are tight on the 48 GiB M5 Max. See [token embedding memory](#token-embedding-memory) for measured allocations.

- **Chat format.** `src/chat_mistral5.c` handles system messages (`developer` too), multi-turn history, tools, tool calls and results. Reasoning from earlier assistant turns (`reasoning_content` or `reasoning`) is always rendered, as mistral-common does. `chat_template_kwargs.preserve_thinking` is accepted and ignored.
- **Reasoning effort.** The model always reasons. Requests go through the server's mapping: `minimal` and `low` become low, `medium` and `high` become high, and `xhigh` and `max` become max. With no effort, the default is high. `reasoning_effort: "none"` and `enable_thinking: false` are refused with 400 ("use reasoning_effort=low"). `reasoning_budget` is Qwen4-only and is refused.
- **Replies.** `[THINK]…[/THINK]` becomes `reasoning_content`, and `[TOOL_CALLS]name[ARGS]{json}` becomes `tool_calls` with finish reason `tool_calls`. Streaming, stop strings, `max_tokens` (finish `length`) and the `</s>` stop ID behave as for other families.
- **[Prefix reuse](#prefix-reuse).** The engine resumes at the last prompt and replays the rest, so a reused reply equals a fresh one. `usage.prompt_tokens_details.cached_tokens` counts the input IDs actually skipped. [Parking](#parking) keeps other conversations in host memory.
- **Sampling.** The policy defaults are temperature 0.7, top-p 0.95, no top-k. They are provisional: the preview's card gives none. With `temperature` 0 the engine picks the argmax on the GPU. Sampling reads the logits back to the host and draws there. The [grouped BF16 sampler](#host-sampling) resets the seed and penalty history for each request.
- **Refused.** Image input and MTP. Copied drafts are on by default.
- **Qwen3-TTS.** With NemoChonk active, `POST /v1/audio/speech` for `qwen3-tts` returns 503 because the voice lane needs 4.26 GiB and the remaining GPU working set is smaller. The error's `type` is `invalid_request_error`. Supertonic and Qwen3-ASR run on the CPU and are unaffected. In the other direction, a switch to NemoChonk while Qwen3-TTS is loaded does not fit at first, so `chat_fit` drains speech, unloads Qwen3-TTS and decides again. `tests/server_plan_test.py` checks the first decision without a GPU, and the GPU test saw the unload. Qwen3-TTS answers again after a switch back to the primary.

### Checks

- **`make mistral5-server-test`** needs no weights and no GPU (in `mk/cpu-goals`; `PYTHON` needs mistral-common 2.0.0rc1, as for `mistral5-chat-test`). It runs `build/quench-server-stub` with NemoChonk's `params.json` and `tekken.json` as an alternate. The stub engine now records each prompt and replays scripted output IDs. Checks:
  - **Rendering.** For 14 requests, the prompt IDs the server hands the engine equal mistral-common's: plain, system, every effort name, two turns with reasoning, `preserve_thinking` false, tools with a call and its result, `tool_choice: "none"` and effort in `chat_template_kwargs`.
  - **Refusals.** The three ways of turning reasoning off.
  - **Replies.** Reasoning and content, plain and streamed. A stop string, the `</s>` stop, `max_tokens`, one and two tool calls (plain and streamed) and a tool round trip.
  - **Server.** The catalog entry (chat, tools, prefix reuse and parking, no MTP), switching to the primary and back, `/health`, and forwarding the reuse flag with and without `--no-reuse`.
  - **A foreign tool call ID.** A history whose call ID is in OpenAI's `call_…` format renders as mistral-common renders it.
  The stub checks HTTP behavior. It cannot demonstrate a cache hit.
- **`make provider-policy-test`** also asserts that the row supports reuse, host-RAM parking and copied drafts, its thinking and tool flags, and that it has no MTP or reasoning budget.
- **`tests/server_plan_test.py`'s `NemoChonkPlan`** runs only where the converted folder exists. It checks the plan against the engine's allocation (within 0.1%), "load, tight" on the 48 GiB M5 Max, and that Qwen3-TTS's 4.26 GiB does not fit beside it. With Qwen3-TTS resident, a switch is refused before speech is unloaded.
- **`tests/nemochonk_server_test.py`** (GPU, `quench-build gpu --consumers-paused`) starts a private `build/quench-server` on a spare port. It runs the primary Qwen4 and NemoChonk, plus Qwen3-TTS with `--tts`, with `--kv-cache nvfp4 --chunk 2048 --cache-tokenizers --early-prefix-mark --compact-opencode-tools`. The table records the two December 18, 2026 runs before prefix reuse. The second run added the TTS and flag rows.

| Check (temperature 0, effort low) | Result |
| --- | --- |
| Switch, load and "Reply with exactly: pong" | `pong`, finish stop, 9.2–9.7 s; the server logged the switch at 9.29 s (engine open 8.60 s, close 0.11 s) |
| Streamed "What is 17 times 24?" | `408`, 27 IDs, first delta 0.10 s |
| Two turns (system, a stated favourite colour, then the question) | `teal`; turn 2 re-prefilled all 92 IDs, first delta 0.21 s |
| Tool call and round trip (`lookup_color`) | `lookup_color({"item_id": 17})`, then `teal` |
| Seeded sampling, temperature 0.7, twice | the same reply, `pong` |
| Qwen3-TTS under the primary, before NemoChonk | 200 |
| The switch to NemoChonk | logged "unloaded qwen3-tts for a GPU lane" |
| The catalog entry under `--kv-cache nvfp4 --chunk 2048` and related flags | `kv_cache` `bf16` |
| Qwen3-TTS while NemoChonk is active | 503, as above |
| Switch back to the primary | `pong` in 5.4–5.5 s (switch 5.38 s) |
| Qwen3-TTS under the primary again | 200 |
| `/health` before and after | `ok` |

Server log before [grouped BF16 sampling](#host-sampling), prompt IDs → first token, decode: 20 → 0.08–0.09 s, 84–85 IDs/s; 92 → 0.19 s, 85; 127 → 0.26 s, 87–89; sampled 20 → 0.09 s, 29–30. For long prompts see the [speed rerun](#speed): 66 IDs/s decode at 2,048–3,711 positions and 63 past 8,192; first ID 6.3 s at 3,584 IDs.

### Prefix reuse

`src/nemochonk_prefix.c` tracks the live token IDs and one place where the recurrent GDP state is available: the end of the last prompt. Matching uses the rendered token IDs, including reasoning and tool history. With `--no-reuse`, fixed-ID generation or debug taps the engine clears this history.

| Next input | Where computation resumes |
| --- | --- |
| Starts with the last prompt (whether it extends the live sequence, equals it or branches inside the reply) | At the end of the prompt. The engine restores the prompt's GDP state, convolution windows, logits and greedy ID, then replays the rest, including the previous reply, as prefill. |
| Equals the last prompt | Uses the prompt's saved prefill logits or greedy choice directly. Sampling begins again with the request's seed and penalties. |
| Matches a parked conversation's prompt and that prompt is longer than the live one's | Restores it from host memory, then resumes as above. See [parking](#parking). |
| Earlier edit, model switch or missing checkpoint | Full prefill. |
| After a prompt stopped between chunks (the client left) | Full prefill. The GDP state had moved past the prompt, so the engine dropped the history. |

The engine never resumes from state that decode steps or copied-draft blocks wrote for a reply. A decode step is not a prefill row: the two can [route near ties differently](#bisecting-the-two-divergences), so resuming after the reply (what the engine did before December 20, 2026) could change a later greedy reply. Chunked prefill gives the same bits for any chunk boundaries, so a reused request gives the same output IDs and logits as a fresh one. `usage.prompt_tokens_details.cached_tokens` counts the IDs actually skipped: the last prompt, not the longest match.

The cost is replaying the previous reply as prefill before the first ID of the next one: about 1.2 ms per replayed ID on this checkpoint (1,611 IDs took 1.9 s). Measurements are in [exact reuse](#exact-reuse-december-20-2026).

Attention KV and FP8 indexer rows are append-only, so the rows below the prompt are never copied, and the replay overwrites the rows after it before any query reads them. The single host checkpoint adds about 28 MiB at 65,536 positions for the 32 GDP layers, BF16 logits, greedy ID and token history. Its size is independent of the reply length. It is allocated on first use and falls back to a cold prefill if allocation fails.

- `make nemochonk-prefix-test` checks matching, the rewind to the prompt and the state copies with synthetic host buffers.
- In an exclusive GPU window, `make nemochonk-prefix-gpu-test` runs one conversation with copied drafts off and on (`copy_gram` 0 and 8, with parking) and requires every reused request's complete output IDs and final BF16 logits to equal a fresh request's, prefilled whole and split where the reused state ended. The cases are a live extension, the live sequence itself, a fork inside a reply, a stop before feedback, the turn after it, and a switch that parks and restores both conversations. It also checks an exact repeat, a cancellation during decode, seeded sampling and a fixed-ID run. The 2,043-ID prompt crosses position 2,048 while decoding.
- `tests/nemochonk_server_test.py` checks real HTTP usage: a second turn that reuses its first prompt, an unrelated prompt that starts cold, and the first request's prompt coming back from parking with every ID cached.

#### Exact reuse (December 20, 2026)

One GPU window compared this branch with `w4-baseline` (`19aca03`, which resumed after the live sequence) on the M5 Max at temperature 0.

- **Engine.** `make nemochonk-prefix-gpu-test` passed 69 checks with 0 failures. A 27-ID extension of the 2,043-ID prompt (the 23 reply IDs fed back plus four new ones) took 68–70 ms to its first ID, against 1,932–2,030 ms cold. The same test run on the baseline engine failed 32 checks. All 14 of its reused requests differed from a fresh whole prefill: 12 in the final logits only and 2 in their output IDs as well. Once a prompt checkpoint is taken after decode-written state, every later resume from it inherits the difference.
- **HTTP conversation.** Two interleaved conversations with copies (the server default), `--park 6`, a repeated-text turn, a live follow-up, an exact repeat and three parked restores gave nine greedy replies. All nine equalled a `--no-reuse` server's, on this branch and on the baseline. On the baseline with reuse, the live turn X2 and the parked turn Y2 changed inside reasoning. Cached IDs dropped as expected: X2 127 of 280 (baseline 267), parked X3 280 of 427 (402), X4 427 of 545 (518), parked Y2 24 of 196 (183), parked X5 545 of 720 (691), X6 720 of 848 (820). First IDs on those short-reply turns took 0.23–0.29 s, against 0.05–0.06 s on the baseline.
- **Unchanged paths.** Non-reuse greedy and seeded sampled output IDs matched the baseline in 12 of 12 cases (75- and 3,000-ID prompts with and without copies, four sampling settings at 64 IDs, copies off and on). Prefill cancellation passed 9 of 9 checks with copies off and 9 of 9 with copies on, and over HTTP. The park switch replies equalled `--no-reuse`, and the memory-pressure phase passed 6 of 6.
- **Server test.** `tests/nemochonk_server_test.py` passed all checks. Its old "unrelated prompt starts cold" request rendered the first request's "pong" prompt, which parking (on by default since December 19) restores with 20 of 20 IDs cached. The unmodified test fails the same way on the baseline. The cold check now uses a new prompt (0 cached), and the restore has its own check.
- **Cost.** Over three A,B,B,A,A,B pairs of fresh servers, each running the same seven greedy turns (a 55-ID prompt with a 1,600-ID reply, a 200-ID follow-up, two 160-ID follow-ups, a second conversation, then both conversations restored from parking), median first-ID times went from baseline to branch as follows: cold 0.12 to 0.12 s; the follow-up after the 1,600-ID reply 0.06 to 1.90 s (1.61–1.97 s, 1,611 IDs replayed); follow-ups after 160- and 200-ID replies 0.06 to 0.28 s (179–215 IDs replayed); parked restores 0.06 to 0.29 s (174 IDs replayed) and 0.08 to 0.21 s (134 IDs). Both builds saw the same prompt lengths on every turn. No thermal warning was recorded, but swap stayed at 7.2–7.6 of 8 GiB used, so treat the times as indicative.

### Parking

With `--park` (server default 8) and `--park-gib`, `src/nemochonk_park.c` copies the live conversation to host memory before a request that resumes none of it overwrites the device state: its token IDs, its prompt checkpoint and the attention rows below the prompt (BF16 K and V, the FP8 indexer key and its scale). The state and rows the reply's decode steps wrote are not kept, since a resume never uses them. A later request swaps a parked conversation in when it resumes more of it than of the live one, both counted at their prompts. The engine restores the rows and the checkpoint, then resumes at the end of that prompt as the table above says (`parked` in the server log). The oldest is dropped first within `--park` and `--park-gib`, and memory pressure frees them ([server](server.md#memory-pressure)). Each parked conversation holds about 28 MiB of checkpoint plus 9,248 bytes per prompt position for the 8 attention blocks (BF16 K and V of one 256-channel head, 128 indexer bytes and a 4-byte scale each) and 4 bytes per token ID. `make nemochonk-park-test` (portable) checks swaps, restores at the prompt, the selection rule, budgets and shedding with host buffers.

### Host sampling

[PR #251](https://github.com/DeeStiz/quench/pull/251) groups identical BF16 scores for unmasked top-p sampling with top-k disabled. The comparison used this converted checkpoint on an M5 Max. All 4,480 seeded draws on a replay of 128 rows of 262,144 logits matched the earlier sampler. At temperature 0.7 and top-p 0.95, the sampler alone took 0.448 ms per draw, down from 21.724 ms.

On the private server, all 45 responses matched across two series at capacity 512 with a 2,048-row chunk setting. Median decode rates rose from 30.65 to 82.45 IDs/s for echo (four pairs), 30.70 to 83.05 for arithmetic (four pairs) and 29.40 to 79.50 for a code response that reached the 256-ID limit (three pairs). Both sides of each timed pair had normal pressure, no swapouts during the request and the same steady nominal or fair thermal level. The second series stopped early on memory pressure.

A 65,536-position server smoke test decoded a 26-ID sampled reply to the 20-ID echo prompt at 81.7 IDs/s after the update. That is a single observation. Memory pressure prevented a controlled timing comparison at that capacity.

### Deploying

Pass the converted folder to `quench-server` with `--alt-model` (and include the same entry in `ProgramArguments` if you run a [macOS LaunchAgent](server.md#running-as-a-macos-launchagent)):

```
--alt-model
$MODEL_DIR/NemoChonk-95B-A7B-KS33mg-quench
```

No `--capacity`, `--kv-cache` or `--park-gib` is needed: the default 65,536 positions plan as tight, the KV is always BF16, and `--park` (default 8) parks conversations in host memory. A global `--kv-cache nvfp4` does not apply, since the family has no NVFP4 capability. After changing server flags, rebuild, pause consumers, restart, and check `/v1/models` and `/health`.

## Next: Metal

1. **Converter, C reader, kernels and text engine:** done; see [converted checkpoint](#converted-checkpoint) and [engine](#engine). Logits agree with the oracle at mean KL 0.00175 and 98.0% top-1 below 2,048 positions; every gate passes after the near-tie rule was revised on bisection evidence (code step 50: a routing near tie at block 8).
2. **Positions past 2,048:** gated ([long-context gates](#long-context-gates-past-2048-positions)): mean KL 0.0023 and 97.7% top-1 over 128 positions from 3,584. To check the selection itself, use a prompt where dense and sparse attention differ by more than the engine's noise (a retrieval prompt longer than 2,048 whose answer sits in keys the indexer should drop), or compare the selected key sets directly. Then decide whether to tile the attention scores for long contexts.
3. **Prefill speed:** the GDP and attention projections now route through the bit-preserving [many-row kernels](experiments.md#december-19-2026-projections-with-the-row-kernels-bits) (`q35_matrix_project`) from 8 rows, raising 3,000-ID prefill from 429 to 796 IDs/s (up from 470–618 IDs/s untuned on GEMV). Matrix-unit staged tiles reached 1,836 IDs/s but changed output ID 15; check near ties against the oracle before adopting them.
4. The [chat server](#chat-server) now supports [exact prompt-checkpoint reuse](#prefix-reuse), [host-RAM parking](#parking), [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) and [grouped sampling](#host-sampling).
5. **MTP head** (depth 3 in `params.json`): bind it, allocate the verify checkpoints the plan already prices, run the rollback hooks, then the vision encoder.

Check each kernel against the [Python oracle](#python-oracle-toolsnemochonk_referencepy) (`--dump`) before any speed work.
