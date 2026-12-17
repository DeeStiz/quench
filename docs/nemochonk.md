# Mistral 5 NemoChonk

NemoChonk Nano 95B-A7B Preview is a Mistral 5 hybrid: 40 blocks of Gated DeltaProduct (GDP) linear attention or sparse one-KV-head attention, each with a dense or latent-MoE feed-forward, three residual streams, a one-layer MTP head and a Pixtral-style vision encoder. vLLM calls the layout `mistral_large5`. Quench reads it in C but has no engine for it yet.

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

### Next: Metal

1. **Converter** (Python tooling, output in `~/models/<name>`). It requantises the experts to about 2.5 bits and the rest to 4, folds the fp8 qscales and packs each layer's experts into one buffer. It writes 16-byte-aligned tensors and its tensor list from `m5_expected_tensors`. The quality study running in parallel picks the formats.
2. **GDP mixer:** short causal convolutions on q, k and v, then the gated DeltaProduct recurrence with three Householder steps per token. That means a chunked prefill kernel and a one-token decode kernel over the fp32 state, plus the Mamba2-style output gate and norm. This is new; Qwen3.5's gated delta rule has one step per token.
3. **Sparse attention:** a NoPE MQA with one 256-wide KV head and 16 query heads. The DSA indexer scores every cached key with four 128-wide heads and keeps the top 2,048, and attention runs over those. Qwen4's index-block selection may be reusable.
4. **Latent MoE:** a sigmoid router with normalized weights and a load-balancing bias. Hidden states go down to the 768-wide latent, through ten of 512 experts with squared ReLU and a tanh clamp, and back up. A shortcut reader reads the residual streams, and there is one shared expert.
5. **Wide residual:** three streams with per-branch read logits, retention and write logits, and the readout before the final norm.
6. **MTP head** (depth 3 in `params.json`), then the vision encoder.

Check each kernel against the Python oracle being written alongside before any speed work.
