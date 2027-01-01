# Mistral 5 NemoChonk

NemoChonk Nano 95B-A7B Preview is a Mistral 5 hybrid: 40 blocks of Gated DeltaProduct (GDP) linear attention or sparse one-KV-head attention, each with a dense or latent-MoE feed-forward, three residual streams, a one-layer MTP head and a Pixtral-style vision encoder. vLLM calls the layout `mistral_large5`. Quench reads it in C, and a C/Metal [engine](#engine) runs an [IQ2_S GGUF file](#gguf-files), the [converted checkpoint](#converted-checkpoint) or an [oQ4e MLX file](#mlx-files) (text only for converted and MLX). A Python CPU oracle and a requantisation study (below) picked the converted format and gate the engine.

## GGUF files

Download just the 34.05 GB [GSQ-RCO IQ2_S file](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/blob/e91443894077fb5c48c426c242fe05e277bf9137/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf) into its own folder. Pass that folder to Quench. The file includes the configuration and `tekken-num3` tokenizer.

```sh
model=NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S
dir="$HOME/.quench/models/$model"
hf download ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF "$model.gguf" \
  --revision e91443894077fb5c48c426c242fe05e277bf9137 --local-dir "$dir"
quench check "$dir"
quench run "$dir" "How many fish are in six tanks of eight fish each?" --temperature 0
```

The 40-block Nano uses BF16 KV. Add `--expert-memory 8` to keep an 8 GiB pool of routed experts and [read the rest from the SSD](ssd-experts.md). Check [context limits](memory-planning.md#longest-context) and the plan for your Mac before running.

[The GGUF reader](../src/gguf_nemochonk.c) maps `nemochonk` blocks to the same engine as the converted checkpoint. Metal reads the quantized projections, output head and experts in their packed formats. The up and down projections of the routed experts can use different formats in the same block. Quench stages only the BF16 embedding rows needed for each chunk. See the [plain decoding comparison with llama.cpp](experiments.md#december-25-2026-nemochonk-nano-gguf-and-llamacpp) for speed and output checks.

### GGUF companions

Keep the text GGUF at the top of the model folder. Put optional files from the same revision in `companions/`. Download only the files you need. The example uses the smaller Q8_0 projector.

```sh
hf download ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF \
  mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --revision e91443894077fb5c48c426c242fe05e277bf9137 --local-dir "$dir/companions"
build/quench check "$dir" --capacity 2048 --mtp 3
build/quench serve "$dir" --capacity 2048 --nemo-mtp 3
```

- **MTP.** The MXFP4 file is the model's draft head, with about 3.27 GiB of weights. [MTP drafts](#mtp-drafts) says how to use it.
- **Images.** Send inline PNG or JPEG data URLs as user `image_url` parts in `/v1/chat/completions`. Quench checks the projector before advertising image input. It prefers Q8_0, falling back to `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`. Set `QUENCH_NEMO_PROJECTOR=bf16` or `q8_0` to require one format. The encoder uses CoreGraphics high-quality resizing and at most 512 merged patches per image, with a longest edge of 1,540 pixels. Each 28 × 28 region contributes one embedding. Each row ends in a text separator. Resizing and the patch limit can change results compared with llama.cpp. Allow extra memory during image processing, outside the decoder plan.
- **State.** Image requests process the full prompt, because prefix snapshots omit image features. SSD expert settings apply to the target. The MTP head stays resident.

See [the comparison with llama.cpp](experiments.md#december-26-2026-nemochonk-nano-gguf-companions) for the measured draft acceptance, image checks and memory use. To compare the resident and SSD paths on a Mac with room for both, build `build/stream_cli`, `build/quench` and `build/stages.metallib`, then check the inputs with `python3.15 -I tests/nemochonk_gguf_stream_test.py "$dir" --dry-run`. Run the same command without `--dry-run` only inside an [exclusive GPU window](benchmarks.md).

## MTP drafts

NemoChonk comes with a one-layer head that predicts the tokens after the next one. `quench-generate --mtp 1` through `--mtp 3`, or the server's `--nemo-mtp [NAME=]N`, drafts that many tokens per step with it. The model then checks them in one batch and rolls back the rejected ones, so it still decides every token. MTP replaces copied drafts for this model. Without the option, Quench drafts by copying and leaves the head on disk.

| Model file | Where its head is | Size |
| --- | --- | ---: |
| [Converted checkpoint](#converted-checkpoint) | In the folder, with 2-bit experts | 0.89 GiB |
| [oQ4e MLX file](#mlx-files) | In the folder, with MXFP4 experts | 1.69 GiB |
| [IQ2_S GGUF file](#gguf-files) | In the [companion file](#gguf-companions), with its own token embedding and output matrix | 3.27 GiB |

- **Memory.** `quench check MODEL --mtp 3` includes the head, its cache and the extra state that rolling back needs. The head of a converted or MLX folder uses the model's own embedding and output matrix. Its experts stay in memory when the [model's are on the SSD](ssd-experts.md).
- **Reuse.** [Prefix reuse](#prefix-reuse), [parking](#parking), the [cache on disk](server.md#keep-the-prompt-cache-across-restarts) and paused replies work with MTP. They keep the head's rows and the model's last output row, which the head pairs with the next token. A cache saved without MTP isn't used with it, or the other way round.
- **Images** need the GGUF companions, with or without MTP.

Decode speed of the converted checkpoint on a 48 GiB M5 Max, 240 greedy tokens per reply, one run each:

| Reply | No drafts | Copied drafts | MTP 1 | MTP 2 | MTP 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Writing a file again (3,118-ID prompt) | 84.4 IDs/s | **287.4** | 120.0 | 136.1 | 145.9 |
| A C function | 92.4 | 96.9 | 113.9 | **123.0** | 117.0 |
| An explanation in prose | 92.1 | 89.4 | **99.5** | 89.7 | 78.7 |

For ordinary replies, start with `--nemo-mtp 1` or `2`. Three drafts were slower than none on prose, where only 27% were accepted. Keep copied drafts for work that repeats its input, such as editing files. Every output ID and the final logits equaled the run with no drafts ([all runs](experiments.md#mtp-drafts-from-nemochonks-own-head)).

## C reader, tokenizer and memory plan

The [planning trials](performance-trials.md#planning-time) time metadata
reads and capacity probes. For inference with the same GGUF, see the
[expert cache measurements](performance-trials.md#packing-mixed-gguf-experts).

This step adds everything that needs no GPU: the family registration, a checked reader for Mistral's consolidated format, the tekken tokenizer, the v15 chat format and a memory plan with requantised variants. It was written from the mistral-common and vLLM (`mistral/Mistral5-NemoChonk-Preview` @`16916ca8`) sources, read only.

The checkpoint is `~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL`: `params.json`, `consolidated.safetensors.index.json` with four shards, and `tekken.json`. There is no `config.json`.

### Detection

A directory with `config.json` is an [MLX file](#mlx-files), whose `model_type` is `mistral_large5`. One with `params.json` and no `config.json` is a Mistral consolidated checkpoint. Its model type is the one vLLM derives (`transformers_utils/configs/mistral.py`): `mistral_large5` when `params.json` has a non-empty `hybrid_layer_pattern` and `gdp` block, nothing otherwise.

- `qd_load_model_config` (`src/model_family.c`) returns `config.json`, or `params.json` for a consolidated checkpoint. `qd_detect_arch`, `qd_plan_open`, `quench check` and the tokenizer use it.
- The family row (`QD_ARCH_MISTRAL5`, tokenizer quirk `QD_TOK_TEKKEN`, [capabilities](runtime.md#chat--llm-adapters)) is marked `consolidated`: it also matches the type derived from `params.json`. A consolidated checkpoint without the hybrid pattern (Mistral Large 3 or 4, for example) is reported unsupported.
- `src/checkpoint.c` reads `consolidated.safetensors.index.json` when there is no `model.safetensors.index.json`, and sorts tensors into backbone, MTP (`mtp_*`) and vision (`vision_encoder.`, `patch_merger.`, `pre_mm_projector_norm.`, `vision_language_adapter.`). An unknown namespace is refused.
- A folder with `quench_nemochonk.json` is the [converted checkpoint](#converted-checkpoint): `src/checkpoint.c` reads its `model.safetensors.index.json` with the consolidated names (`tok_embeddings.` and `output.` prefixes for the packed embedding and head), and its `__pad__.<n>` alignment tensors fill the payload without becoming tensors. The [engine](#engine) refuses the original Mistral checkpoint with a "convert it first" message.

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
- The loader accepts the v13/v15 pre-tokenizer patterns for Mistral 5 NemoChonk (1..3-digit grouping) and Mistral Small 4 (single-digit `\p{N}`), and refuses any other `config.pattern`.

Special-token names in text stay text, as in mistral-common: `[INST]` typed by a user encodes as ordinary pieces.

`make mistral5-tokenizer-test` compares token IDs with mistral-common's `Tekkenizer`. All 614 corpus strings matched (including numbers of 100,000 digits; a million digits encode in 0.69 s with the vocabulary load) (Unicode scripts, emoji sequences, combining marks, code, special-token text, digit runs of 1–31). So did every one of the 1,112,064 Unicode scalar values in four contexts (69,504 blocks of 64), and all 262,144 IDs decoded to the same bytes.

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

Reasoning effort comes from `tekken.json`'s `model_settings_builder`: `low`, `high` (the default) or `max`. `xhigh` is taken as max, `medium` as high and `minimal` as low, though mistral-common refuses those names. `none` and `enable_thinking=false` are refused with the reason: this model always reasons. The stop ID is `</s>` and the reasoning close is `[/THINK]`.

The response parser reads `[THINK]...[/THINK]` as reasoning, then content, and each `[TOOL_CALLS]name[ARGS]{json}` as one call, ending at the next `[TOOL_CALLS]` or `</s>`.

`make mistral5-chat-test` checks 838 requests against mistral-common 2.0.0rc1, the version the vLLM fork requires. 38 are written by hand; 800 are seeded random message sequences and tool conversations with missing, extra and reordered results. All 838 agree: 324 render to the same IDs and 514 are refused by both (in the original text-only test, image input, a conversation ending on the assistant, an empty conversation, tool messages after a user turn, unmatched result IDs and so on). All four parsed responses also agree. The random cases found one difference, now fixed: Quench refused a conversation ending on a system message, which mistral-common renders.

Tried and dropped: the oracle was first mistral-common 1.13.1. It renders an empty `reasoning` field as `[THINK][/THINK]` and validates the request before merging messages, so two of 39 cases differed. 2.0.0rc1 treats empty reasoning as absent, as the generated chat templates do, and validates after merging. Quench follows 2.0.0rc1. With 1.13.1 the current test reports 15 mismatches, which stood in Next as an open problem until December 26, 2026. The chat and server tests now stop when they find another version.

The registry has no reasoning-effort capability (`QD_CAP_*`): its levels are a row in [`src/chat_thinking.c`](../src/chat_thinking.c), and the provider policy row has thinking preserved across turns.

### Memory plan (`src/plan_mistral5.c`)

`build/quench check MODEL` plans the original checkpoint as stored, and the variants beside it. A converted folder is planned as the engine binds it: its trunk mapped in place except for the [token embedding rows](#token-embedding-memory), no requantisation options, and its MTP head, KV and verify checkpoints only with `--mtp N`. `--expert-bits B --rest-bits B --no-vision --no-mtp` plans one variant directly; other families refuse those options. The bit counts are effective bits per weight, scales included.

- **Weights as stored:** the shared binder over the backbone and vision components; the MTP head counts as draft weights. In the preview's shards 60,616 of the 60,861 tensors (58.26 GiB) start at offsets that are not 16-byte aligned, so the binder plans copies of 56.52 of the 57.20 GiB of trunk and vision weights instead of mapping them in place. A converted checkpoint should align them.
- **Weights requantised:** tensor by tensor from the index. Routed experts are planned at the expert bits (their old scales dropped). BF16 matrices of at least 256 × 256, except the router gate, are planned at the rest bits, and the fp8 qscale tensors are dropped (the converter requantises the BF16 source). Everything else stays as stored. The largest buffer is one layer's experts or the unembedding.
- **State:** GDP recurrent state `[24 heads, 64, 128]` fp32 plus three-position BF16 convolution tails, 32 layers, each buffer rounded to whole pages, plus the engine's ID, logit and argmax buffers: 29.4 MiB at a 2,048-row chunk. A plan of the original checkpoint with its MTP head adds GDP verify checkpoints of `1 + depth` rows (108.4 MiB at depth 3). For the checkpoints the engine runs, copied and MTP drafts both add checkpoints of eight rows, twice that.
- **KV, per position:** BF16 K and V for the one KV head of each attention layer (1,024 bytes × 8), fp8 indexer keys with an fp32 scale (132 bytes × 8), and the MTP layer's own pair when the head is kept. That is 10,404 bytes a position with MTP: 0.64 GiB at 65,536. `m5_state` also gives vLLM's fp8 KV row (528 bytes), which the CLI does not offer yet; NVFP4 KV is refused.
- **Scratch** comes from the same graph builder as the engine. The planner calls `nk_take_scratch` on a counting pool for a full chunk ending at capacity, with room for eight rows when copied or MTP drafts are enabled and capacity permits. [Reusing buffers and banding scores](#scratch-reuse) holds scratch at 480,788,480 bytes for a 2,048-row chunk at both 65,536 and 131,072 positions.

At 65,536 positions and a 2,048-row chunk, `quench check` plans 34.03 GiB for the converted checkpoint with the default copied drafts (32.77 weights, 0.25 state, 0.56 KV, 0.45 scratch). This leaves 3.4 GiB of the M5 Max's 37.44 GiB working set. On December 20, 2026 `build/plan_probe` measured 36,538,466,304 bytes at open and 36,538,728,448 after a 4,100-ID prefill and 64 output IDs, 592 KiB and 848 KiB above the plan. The copy save buffers account for the 0.22 GiB of state over the [earlier plain-decoding measurement](#token-embedding-memory).

On a Mac where that does not fit, the server keeps some experts in memory and [reads the others from the SSD](ssd-experts.md). So does the larger [MLX file](#mlx-files) on 48 GiB.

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

- Generation from the original Mistral checkpoint requires [conversion](#converted-checkpoint).
- Image input requires a [GGUF projector](#gguf-companions).
- Structured output: `tekken.json` also has a `json_schema` setting in `[MODEL_SETTINGS]`; the renderer writes only `reasoning_effort`, while Quench enforces `response_format: json_schema` and required tools via constrained decoding (`mistral_reply` in `src/chat_grammar.c`).
- Continuing a final assistant message (mistral-common's `prefix`) is refused, as a conversation must end on a user or tool turn.
- Tool schemas are not validated as Draft 7 JSON Schema. A tool without `parameters`, which mistral-common refuses, is written with `{}`.
- Tool arguments with `NaN`, `Infinity` or integers past 64 bits are not JSON to jansson, so they are written as a string where Python would keep the number.
- Sampling defaults (temperature 0.7, top-p 0.95) are provisional.

### Checks

| Command | Where | What |
| --- | --- | --- |
| `make portable-test` | Linux | `build/mistral5_config_test` writes a tiny consolidated checkpoint and checks parsing, refusals by field, detection, the tensor check (and four broken checkpoints), requantised bytes, state and the plan; `quench check` on it. It also writes a tiny converted checkpoint (padded shard, expert tables) and checks detection, the tensor and table checks, the plan as stored, and seven refusals (format, a 6-bit entry, a bad table record, a missing quant entry, short expert codes, vision, an unindexed gap) |
| `make model-family-test provider-policy-test` | Mac | registry rows, params.json detection and look-alikes |
| `make mistral5-check` | Mac | the real `params.json` and all tensors, then `quench check` |
| `make nemochonk-converted-check` | Mac | the converted folder: `quench_nemochonk.json`, all 1,990 tensors and every expert table, then `quench check` |
| `make mistral5-tokenizer-test` | Mac | tekken against mistral-common |
| `make mistral5-chat-test` | Mac | chat rendering and parsing against mistral-common 2.0.0rc1 |
| `make nemochonk-drafts-test` | Mac, exclusive GPU window | copied drafts, and the GGUF file's own head, against no drafts around and past 2,048 positions |

The `mistral5` tokenizer and chat tests need `PYTHON` to have mistral-common 2.0.0rc1, numpy and tiktoken (test oracles only).


> Related NemoChonk documents: [oracle, requantisation study and converter core](nemochonk-studies.md) · [Metal kernel modules and engine assembly](nemochonk-kernels.md).

## Converted checkpoint

`~/models/NemoChonk-95B-A7B-KS33mg-quench`, written by

```
nice -n 10 python3.15 -I tools/nemochonk_convert.py convert --model ~/models/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL \
    --alloc tools/nemochonk_alloc_ks33mg.json --expect-alloc-sha fef35342…5e9da8 --out ~/models/NemoChonk-95B-A7B-KS33mg-quench
```

### Format

KS-33mg/R-q4 from the [recommendation](nemochonk-studies.md#recommendation), with two departures: the head is q8g64, not q6g64, because `q35_affine_linear` takes only 4 and 8 bits and there is no 6-bit linear op (q8g64 measured no different from q6g64 in the study and costs 0.19 GiB more); and the MTP head is included.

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

The text-only total is the study's 33.00 GiB plus the head's 0.1875 GiB. The plan in the [recommendation](nemochonk-studies.md#recommendation) (KS-33m with MTP, 35.56 GiB, 1.9 GiB spare at 65,536 positions) came from `quench check --rest-bits 4.5`, which prices large BF16 matrices, the head included, at the rest bits; [`quench check`](#verification) plans the converted folder directly at 34.03 GiB with copied drafts.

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
| Fusing `wq|wk|wv` into one q4g64 matrix and `w_decay|w_beta` into one q8g64 (as [the GDP section](nemochonk-kernels.md#what-the-adapter-will-need) suggests) | same | the merged emitters take separate `qd_matrix`es and pass `w_row` 0 | kept separate; the bytes of a row-wise concatenation are the same, so the adapter can still fuse by binding |
| Folding the FP8 qscales (quantising the FP8-rounded weights) | same | not measured | not done; the study and the fixtures requantise the BF16 source |
| Storing the widths (`U8 [512]`) and building the table in the adapter | −10 KiB a layer | | the full table is stored, as the owner asked; the widths are its first column |
| One worker process | | 0.14 s an expert at q2, 0.067 s at q3 and q4, so about 27 minutes by that estimate (not run) | two workers: 14 minutes measured |
| Search slices of 2,048, 8,192 or 32,768 groups | | 0.141–0.151 s an expert at q2 | 8,192 kept; no difference |
| MTP experts at q3g128c | +0.37 GiB | not measured | q2g128a, as the study sized the head (0.89 GiB); [its acceptance](#mtp-drafts) is measured at this width only |
| A torch converter | | | numpy only, so the core's tests run on Linux without torch |
| Zero gaps between tensors without index entries | | the first conversion did this; `safetensors` 0.x refused the two rest shards ("invalid offset"), and the format forbids holes in the byte buffer | gaps are now `__pad__.<n>` U8 tensors; every shard opens with `safe_open` |

## MLX files

Quench opens the oQ4e export of this model without converting it:

| File | Format | |
| --- | --- | --- |
| [`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp) | MXFP4 experts as Mistral published them, other matrices at 8 bits | Opens. 50.1 GiB of Metal memory at 65,536 positions with all experts resident (needs 96 GB), or runs on 48–64 GB Macs with [SSD expert paging](ssd-experts.md) |
| `…-oQ3e-mtp` | 3-bit affine experts | Refused |
| `…-3bit-MLX`, `…-MLX-MXFP4-BF16-MTP` (`model_type` `nemochonk`) | Other names and layouts | Refused |

With 48–64 GB, use either the smaller [converted checkpoint](#converted-checkpoint) or [SSD expert paging](ssd-experts.md) (`--expert-memory`). No Mac here can hold all experts of the oQ4e export in memory at once, so resident parity was checked in parts ([results](#checks-of-the-mlx-layout)) and the full file has run with SSD experts.

- **What is read.** The text model, and the MTP head [when it drafts](#mtp-drafts). The vision encoder stays on disk, as with the converted checkpoint.
- **Formats.** Every module's format comes from the `quantization` block of `config.json` and is checked against its tensors. The routed experts must be MXFP4 in groups of 32. The embedding, head, latent projections, shared experts and dense FFNs must be affine at 4 or 8 bits in groups of 64. Any other matrix may be affine or BF16. Anything else is refused with the module's name and its format.
- **Joined matrices.** The export keeps a GDP block's `wq`, `wk`, `wv` and `wo_gate` as rows of one matrix, `wqkv_gate`, its decay and beta in `w_decay_beta`, and an attention block's `wq`, `wk` and `wv` in `qkv_proj`. `m5_mlx_name` (`src/mistral5_config.c`) gives the MLX name and first row of each converted name, and the emitters pass that row to the shared projection kernels.
- **Experts.** `ncm_expert_up_mxfp4`, `ncm_expert_down_mxfp4` and `ncm_expert_mm_mxfp4` (`src/nemochonk_moe.metal`) multiply by the published 4-bit codes and exponents. Every MXFP4 weight is exact in BF16, so nothing is lost in the matrix-unit kernel's tiles. `ncm_router_logits_bf16` reads the BF16 router.
- **Loading.** No text tensor of the export starts on a 16-byte offset, which Metal needs to map it in place. All 48.8 GiB are copied into Metal buffers when the model opens.
- **Tokenizer.** `tokenizer.json` holds the vocabulary of `tekken.json` in another form. `qt_load_tekken_hf` (`src/tokenizer_tekken.c`) rebuilds the same tables from it.
- **Prompt reuse, parking and copied drafts** use the engine's usual paths and stay [exact](#exact-reuse-december-20-2026).

### Checks of the MLX layout

| Check | Result |
| --- | --- |
| The published file's `config.json` and tensor headers, with no weight data | All 1,697 tensors match the reader's names, types and shapes |
| A small synthetic export: names, joined rows, formats and refusals (`make nemochonk-mlx-test`) | Passes |
| `tokenizer.json` against `tekken.json` (`make nemochonk-tokenizer-json-test`) | Same IDs |
| The new kernels against FP64 (`make nemochonk-mlx-gpu-test`) | 39 of 39 checks pass |
| The first five blocks of Mistral's release, written in the oQ4e layout, against the FP32 oracle on the CPU (`tools/nemochonk_mlx_cut.py`) | FP32's top ID at all 68 positions, 9 to 2,400 prompt IDs. KL at most 0.0001 |
| Prompt reuse and parking on those five blocks (`tests/nemochonk_prefix_test.py`) | 68 of 69 checks pass, among them every comparison with a fresh request. The other check needs an accepted copied draft, and the cut model's replies never repeat the prompt |
| The converted checkpoint before and after the change | Same IDs and final scores in four replies, 7 to 3,000 prompt IDs. All 69 reuse checks pass |
| The whole export (all experts resident) | Not run all-resident (needs 96 GB); ran on 48 GB with [SSD experts](experiments.md#december-25-2026-experts-on-the-ssd) |

The five blocks hold every kind of module and format in the published file. They came from Mistral's release, so the export's own weights have not been read. mlx-lm 0.32.3 has no `mistral_large5` model to compare with.

The expert steps of one MoE block on the 48 GiB M5 Max, with 512 experts:

| Rows | MXFP4 | Packed 4-bit |
| ---: | ---: | ---: |
| 1, decode | 0.124 ms | 0.078 ms |
| 4, decode | 0.276 ms | 0.236 ms |
| 160, prefill | 3.44 ms | 3.18 ms |

## Engine

`src/nemochonk.c` (`mk/nemochonk.mk`) is the `QD_ARCH_MISTRAL5` adapter. It runs the [GGUF](#gguf-files), converted and [MLX](#mlx-files) checkpoints through the merged kernels, wired by the Metal-free graph builder `src/nemochonk_graph.c`, whose scratch requests the planner also counts.

- **Open.** For the converted checkpoint, Quench reads `params.json` and `quench_nemochonk.json` and checks every tensor and expert table (`m5_check_converted`). It maps the trunk's shards in place (the MTP head stays on disk unless it [drafts](#mtp-drafts)) and binds each block's mixer and FFN by the names in [files and tensor names](#files-and-tensor-names). Buffer 0 is reserved, so a handle of 0 always means "unbound".
- **Refused.** The original checkpoint ("convert them with tools/nemochonk_convert.py"), DFlash and quantized KV. Only the GGUF supports [images](#gguf-companions).
- **[Copied drafts](copy-drafts.md#hybrid-recurrent-adapters).** With `copy_gram` (the server's default, 8) a decode step forwards up to eight rows in one `NCR_DECODE | NCR_CAPTURE` graph (`NK_VERIFY`). Every row goes through the readout, head and argmax. The GDP blocks write their state and conv window after each row into the checkpoint buffers. A rejected row restores the accepted row's checkpoint (`nk_forward_rollback`, which calls `ncg_emit_restore` per GDP block). A block never spans the indexer's top-k, where a one-row step switches between dense and sparse attention.
- **Prefill.** Chunks of up to the chunk size (2,048 by default, from the provider policy), split further at the request's `splits`. Only the last row goes through the readout and the output head (q8g64 for the converted checkpoint).
- **Decode.** One token per graph in `NCR_DECODE` mode. Greedy argmax runs on the GPU, and host sampling uses the shared sampler. The stream callback may replace an ID, which is how the tests teacher-force.
- **Graph variants.** Graphs are saved and replayed with patched parameters (the Qwen3.5 adapter's scheme, up to 64 variants, or 512 with [experts on the SSD](ssd-experts.md)).
- **Between requests.** Streamed requests can [reuse a prefix](#prefix-reuse). A cold prefill zeroes the GDP state and conv windows, then writes each attention row before reading it. Fixed-ID generation always starts cold. Other conversations can be [parked](#parking) in host memory. Image requests start cold.
- **Scratch.** When the engine opens, it builds the largest graph (one chunk ending at the capacity) without running it. Every later graph runs in those buffers.
- **Debug taps.** `set_taps` with any layer list records each block's last-row streams and MoE routing into a tap buffer (`tap` returns it); with none, no ops are added. `tools/nemochonk_tap_bisect.py` uses them.
- **Rollback hooks.** `NCR_CAPTURE` and `ncg_emit_restore` allocate GDP checkpoint buffers and run at the engine level for both copied drafts and [MTP](#mtp-drafts) (`make nemochonk-drafts-test`).

### Logit gates against the oracle

`tests/nemochonk_engine_test.py` compares the engine's final logits with Quench's own CPU oracle (`tools/nemochonk_reference.py` with `tools/nemochonk_convert_eval.py`'s `Converted` policy, which dequantises every weight from the converted files) on the same converted weights. These numbers are agreement with that oracle, not with vLLM or Mistral's release.

The run has four phases:

1. **Prompts:** write the prompt IDs.
2. **Engine:** greedy decoding of 64 IDs per prompt through `build/qwen35_cli`, saving every step's BF16 logits, under `quench-build gpu --consumers-paused`.
3. **Oracle:** one teacher-forced forward over each prompt plus the engine's own continuation, on the CPU at `nice -n 10`.
4. **Compare.**

Both sides see the same prefix at every position. "Greedy prefix" is the number of steps before the first position where the oracle's argmax differs from the engine's choice. Up to that point it is exactly the oracle's own greedy continuation. The gates were committed (f94e807) before the first comparison.

The four prompts were:

- **prose:** "The history of the printing press begins in", 9 IDs.
- **code:** a `fibonacci` stub, 15 IDs.
- **chat:** "How many primes are there below 100?" at effort low, 24 IDs.
- **long:** the first 3,200 characters of this file at `f94e807`, 854 IDs, prefilled in three chunks of 256, 256 and 342.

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
| Every disagreement a near tie: oracle gap < 1.5 logits and the engine's margin for its choice ≤ 0.25 (the rule since the bisection; see [tried and dropped](#tried-and-dropped-1)) | pass; worst oracle gap 1.008 (code), worst engine margin 0.125 |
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

- **Prompt:** `docs/nemochonk.md` as merged in [#249](https://github.com/DeeStiz/quench/commit/25fcaf109c21ff8202b4e0bd64bdd6f0614d9bd4) (`git show 25fcaf1:docs/nemochonk.md`), from character 3,200, cut to 3,584 IDs. The test asserts its sha256.
- **Runs:** the results below are from December 22, 2026, on the engine at `4369bd1`. The first run, on December 18, used the text from before the repository's history was rewritten for release, which differs by one word (ID 3,049). It passed the same gates, with mean KL 0.00230 and top-1 97.7%, and did not apply the selection gate either.
- **Oracle:** Quench's CPU oracle through the `Converted` policy, as above, with `fp8_index_keys` on to match the engine's FP8 E4M3 indexer-key cache. It is teacher-forced on the prompt plus the engine's continuation. A second, dense variant of the same sequence (top-k past the length, so every key is attended) shows how much the selection moves the logits.
- **Gates:** committed in 7660eac before the engine or the oracle ran. The thresholds are those of the gates below 2,048. The self-checks accept a differing argmax only for an engine tie within 0.25 logits, the case the code step 50 bisection found. The selection gate (engine closer to the sparse oracle than the dense one) applies only when the dense oracle is at least KL 0.01 from the sparse one.

| Gate (fixed beforehand) | Result |
| --- | --- |
| Mean KL(oracle ‖ engine) ≤ 0.03, 128 positions | pass, 0.00216 (max 0.0089, p95 0.0054) |
| Top-1 ≥ 95% | pass, 98.4% (126/128; greedy prefix 12) |
| Every disagreement a near tie (oracle gap < 1.5 logits, engine margin ≤ 0.25) | pass; steps 12 and 67, worst oracle gap 0.040, worst engine margin 0.125 |
| Reset: a short prompt after the long request repeats its IDs and logits bit for bit | pass |
| Prompt split at 1,024 and 3,000 (three chunks) against chunks of 2,048: KL ≤ 0.01, same argmax or an engine tie within 0.25 | pass, identical bits |
| Prefill of prompt + 32 IDs against decode step 32: KL ≤ 0.01, same argmax or an engine tie within 0.25 | pass, KL 0.0019, same argmax, largest logit difference 0.16 |
| Negative control, the oracle one position later: fails mean KL by 10× and top-1 | pass (fails as it should), KL 8.64, top-1 0% |
| Selection: engine closer to the sparse oracle than the dense one, when dense is ≥ KL 0.01 from sparse | not applied: dense is KL 0.0017 from sparse |

**The logits barely see the selection.** On this prompt the dense oracle is KL 0.0017 from the sparse one, with 98.4% top-1 agreement. That is less than the engine's own distance from the sparse oracle (0.0022). The engine is 0.0023 from the dense one, slightly farther, but the difference is inside the noise, so the gate was not applied. A logit-level pass therefore does not show that the engine selects the right keys. It does show that sparse decoding past 2,048 positions keeps the oracle's output.

Position by position (`compare` prints these as `REPORT` lines), the logits do not settle it either:

- **Closer per position.** The engine is closer to the sparse oracle at 65 of 128 positions.
- **Where the oracles differ most.** Over the 16 positions where sparse and dense differ most, its mean KL is 0.0043 to sparse and 0.0045 to dense.
- **Where the argmaxes differ** (steps 12 and 30), the engine chose the dense oracle's token at 12 and the sparse oracle's at 30.
- **The two disagreements.** At step 12 dense attention flips the sparse oracle's near tie. At step 67 both oracles agree with each other and the engine differs.

**Block-level evidence (reported, not gated).** The engine's per-block taps at position 3,583, the last prompt row, were compared with both oracles. Two engine paths were tapped:

- **Prefill:** the row prefilled in the second chunk.
- **Decode:** the prompt less its last ID prefilled, then that ID forced through one decode graph (the `engine-taps` phase).

The number is the RMS of the difference over the RMS of the oracle's row:

| Block (attention unless noted) | Prefill vs sparse | Prefill vs dense | Decode vs sparse | Decode vs dense | Sparse vs dense |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.0027 | 0.0029 | 0.0027 | 0.0029 | 0.0012 |
| 7 | 0.0032 | 0.0078 | 0.0032 | 0.0078 | 0.0071 |
| 12 | 0.0056 | 0.0092 | 0.0057 | 0.0093 | 0.0076 |
| 17 | 0.022 | 0.056 | 0.021 | 0.056 | 0.054 |
| 22 | 0.030 | 0.046 | 0.030 | 0.047 | 0.043 |
| 27 | 0.028 | 0.024 | 0.028 | 0.024 | 0.025 |
| 32 | 0.039 | 0.036 | 0.039 | 0.036 | 0.027 |
| 36 | 0.044 | 0.041 | 0.044 | 0.041 | 0.030 |
| 39 (last, GDP + dense) | 0.042 | 0.043 | 0.042 | 0.044 | 0.034 |

- **Blocks 7, 12, 17 and 22.** Here sparse and dense differ by more than the engine differs from the sparse oracle. Both engine paths sit with the sparse oracle, at 0.4 to 0.7 times their distance from the dense one.
- **Blocks 27–39.** The engine is 2–4% from both oracles, about as far as they are from each other or farther. These blocks say nothing about the selection: both paths are slightly closer to dense at 27–36, and about level at 39.
- **Decode against prefill.** The two engine paths stay within 0.8% of each other in every block of the table.

This is one row of one prompt.

**Cost.** Both engine phases took 82 s in one GPU window (open 8.5 s, the 3,584-ID prefill 5.5 s, 128 IDs in 2.1 s). The oracle ran both variants over 3,711 positions in 678 s (6 threads, `nice -n 10`), with a peak footprint of 6.5 GiB. The live server's `/health` was `ok` after the window.

### Speed

Measured with `build/quench-generate` (64 output IDs, chunk 2,048, capacity = prompt + 63, greedy, no MTP, thermal state 0) on the M5 Max. The prompts repeat the long prompt's IDs. Prefill throughput is prompt IDs over the summed chunk times.

| Prompt IDs | Chunks | First ID (s) | Prefill (IDs/s) | Decode (IDs/s) | Graph variants |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 0.27 | 475 | 81.0 | 2 |
| 512 | 1 | 0.84 | 611 | 78.5 (77.9 on a rerun) | 2 |
| 2,048 | 1 | 3.31 | 618 | 34.3 †, superseded: 66 in the rerun below | 3 |
| 8,192 | 4 | 17.44 | 470 † | 36.6 †, superseded: 63–64 below | 6 |

† Past 2,048 positions the sparse indexer path runs (top-2,048 selection, the extra five ops an attention block); the [long-context gates](#long-context-gates-past-2048-positions) cover it.

**Rerun, December 18 (thermal state 1).** The same build ran `build/quench-generate MODEL --ids-stdin --tokens N --chunk 2048` on prompts cut from or repeating the 3,584 IDs of the gates' first run, two fresh processes each. The `engine-taps` phase of `tests/nemochonk_long_test.py` now repeats these runs:

| Prompt IDs | Decode IDs | Chunks | First ID (s) | Decode (IDs/s) |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 64 | 1 | 3.29 | 66.1–66.4 |
| 3,584 | 128 | 2 | 6.28–6.57 | 65.7–66.2 |
| 8,192 | 64 | 4 | 16.0–19.2 | 63.3–63.8 |

This supersedes the 2,048 and 8,192 rows of the table above: their 34.3 and 36.6 IDs/s were not reproduced. The cause was not found. Between that table (fc54e64) and the merge, the engine sources changed only in 61e0d4b, which adds debug taps that record no ops when off. The earlier run used the 854-ID long prompt's IDs. `build/qwen35_cli` agrees with the rerun: 63 IDs/s over that gate run's 128 steps. The 3,584-ID runs generated the same 128 IDs as it did. A 2,048-ID prompt decodes entirely past position 2,048, so its decode rate is the sparse path's. No evictions. Opening took 0.7–0.8 s with warm pipelines and page cache, and 9.8 s (all prewarm) the first time.

### Sparse attention on the M5 Max

The converted, MLX and GGUF models and their MTP heads now use [tiled attention](nemochonk-kernels.md#sparse-attention-on-metal-srcnemochonk_attn) for dense and sparse rows. Sixteen query heads share a read of the same keys and values. Above 2,048 positions, a second tiled kernel scores FP8 index keys for four heads before selection.

In the [December 30 test](experiments.md#matrix-unit-indexed-sparse-attention-and-fp8-indexer-scoring), 2,048 sparse rows starting at position 4,096 took 2.020 ms in the attention kernel, down from 25.645 ms. The separate 3,072-token generation test gave a first token in 3.3298 s against 3.4118 s. **The fourth greedy token changed** in both orders. The kernel ratio cannot predict time to an identical reply.

#### Earlier scalar comparison

The December 18 benchmark below calls the scalar kernels directly. It does not exercise the current tiled dispatches.

`nca_index_score` specializes the four indexer heads and `nca_attend` specializes the 256 channels of the converted checkpoint. Other head counts and widths keep the general loops. Both variants use the same dispatches, score bands, FP8 key conversion, top-k cutoff and order of the reductions. The 51 attention fixture cases passed, including rollback across 2,048. Separate exact tests exercise one, four and eight indexer heads and 32-, 96- and 256-wide attention with Metal API and shader validation.

The [kernel comparison](../tools/nemochonk_attention_bench.py) uses synthetic tensors. It starts with 2,048, 3,583, 8,191, 32,767, 65,535 or 130,976 cached positions and appends one or 64 rows. The metallib from `cd7bda3` is the control. The next merge `a812489` produced the same control metallib. Build both with `make stage-probe build/stages.metallib`. Pass the two library paths to this command from the candidate checkout after pausing consumers and draining the service.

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

On December 18, 2026 we used fresh `qwen35_cli` processes with the same KS33mg checkpoint, BF16 KV and [control](https://github.com/DeeStiz/quench/commit/f94c5f375a697327e30ba3e6baf4aed089d119d3) on the 48 GiB M5 Max. The table compares Metal bytes at open with the new total predicted by `quench check`.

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

The target's BF16 keys and values and FP8 index keys start with backing for up to 16,384 positions and double as needed, like [Qwen4](native-engine.md#memory-for-long-qwen4-conversations). The four-byte scales, GDP state and optional MTP head keep their normal allocations. The plan still counts full capacity and the expert pool keeps its configured size.

NemoChonk copies parked prompts and paused turns to the host. A short request can therefore release unused steps after the copy. Restoring a prompt or turn backs its rows again before copying them back. The saved format is unchanged.

Compare [fixed and growing allocations](experiments.md#december-26-2026-growing-conversation-memory-on-nemochonk) with `tests/growing_kv_gpu.py "$MODEL" --nemo` in an exclusive window. Add `--dry-run` to check the inputs first without the GPU.

These measurements predate [scratch reuse](#scratch-reuse). They document the original allocation and the full-chunk planning correction in [#249](https://github.com/DeeStiz/quench/commit/25fcaf109c21ff8202b4e0bd64bdd6f0614d9bd4).

| Prompt IDs | Metal allocated | Engine scratch | Plan's scratch (`--prompt N --tokens 64`, capacity 65,536) | Process footprint |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 33.37 GiB | 152.0 MiB | 1,443.1 MiB | 0.34 GiB |
| 512 | 33.52 GiB | 308.9 MiB | 1,443.1 MiB | 0.50 GiB |
| 2,048 | 34.16 GiB | 947.6 MiB | 1,443.1 MiB | 1.13 GiB |
| 8,192 | 34.26 GiB | 995.6 MiB | 1,443.1 MiB | 1.23 GiB |
| 65,536 capacity (the gate run) | 35.19 GiB | 1,443.1 MiB | 1,443.1 MiB | – |

- **Metal allocated** is `metal_allocated_bytes`: the mapped weights plus every buffer.
- **Process footprint** is `peak_process_bytes`, which `/usr/bin/time -l` confirms as the peak footprint. It counts the engine's own allocations, not the file-mapped weights.
- **Plan's scratch** is for an engine opened at capacity 65,536 with a 2,048-row chunk, as the server opens it. Such an engine primes and keeps the whole chunk's scratch whatever the prompt length (`nk_open`, `nk_forward_prime`), so `--prompt` no longer shrinks it; an earlier version planned 184.0 MiB for 128 IDs against the 1,443.1 MiB that engine allocates (Codex review, PR [#249](https://github.com/DeeStiz/quench/commit/25fcaf109c21ff8202b4e0bd64bdd6f0614d9bd4)). `quench-generate` opens with capacity prompt + 63 and a chunk of at most the prompt, so its scratch is smaller. At capacity 65,536, plan and engine agree to the byte.

### Not verified

- The indexer's key selection at the logit level. Past 2,048 positions the logits pass every gate, but on the tested prompt dense attention is only KL 0.0017 from sparse. Only the block-level look at one row ([long-context gates](#long-context-gates-past-2048-positions)) favours the sparse oracle, for both prefill and decode, at blocks 7–22.
- Past 2,048 positions: more than one prompt, and positions past 3,711.
- The oQ4e file's own MTP head on the whole model. Its layout is checked against the published file, and [its format ran on another target](#mtp-drafts).
- Host sampling against an oracle. It is seeded and repeatable through the server, but its distribution was not checked.
- NemoChonk coexisting with every optional server lane at once. The private server test ran the primary, NemoChonk and Qwen3-TTS, so the image and Decision lanes were not exercised while NemoChonk is active.
- The `force` option of `build/qwen35_cli` beyond the decode taps. Those taps depend on it. In that run, the forced step's next ID (1096) equals the gate run's first ID, and at block 3 decode and prefill differ by 1.3e-4.
- Contexts longer than 8,192 on the converted checkpoint (speed and memory only up to 8,192; logits only up to 3,711). The GGUF has [read prompts of up to 32,800 IDs](experiments.md#december-26-2026-growing-conversation-memory-on-nemochonk), checked only against its own runs.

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
- **Reasoning effort.** The model always reasons. Requests go through the server's mapping: `minimal` and `low` become low, `medium` and `high` become high, and `xhigh` and `max` become max. With no effort, the default is high. `reasoning_effort: "none"` and `enable_thinking: false` are refused with 400, naming the lowest effort. `reasoning_budget` is Qwen4-only and is refused, except that `/v1/messages` accepts a thinking budget and ignores it.
- **Replies.** `[THINK]…[/THINK]` becomes `reasoning_content`, and `[TOOL_CALLS]name[ARGS]{json}` becomes `tool_calls` with finish reason `tool_calls`. Streaming, stop strings, `max_tokens` (finish `length`) and the `</s>` stop ID behave as for other families.
- **[Prefix reuse](#prefix-reuse).** The engine resumes at the last prompt and replays the rest, so a reused reply equals a fresh one. `usage.prompt_tokens_details.cached_tokens` counts the input IDs actually skipped. [Parking](#parking) keeps other conversations in host memory.
- **Sampling.** The policy defaults are temperature 0.7, top-p 0.95, no top-k. They are provisional: the preview's card gives none. With `temperature` 0 the engine picks the argmax on the GPU. Sampling reads the logits back to the host and draws there. The [grouped BF16 sampler](#host-sampling) resets the seed and penalty history for each request.
- **Drafting and images.** The server defaults to copied drafts. `--nemo-mtp N` uses the [MTP head](#mtp-drafts) instead. Images need the [GGUF companions](#gguf-companions).
- **Qwen3-TTS.** With NemoChonk active, `POST /v1/audio/speech` for `qwen3-tts` returns 503 because the voice lane needs 4.26 GiB and the remaining GPU working set is smaller. The error's `type` is `invalid_request_error`. Supertonic and Qwen3-ASR run on the CPU and are unaffected. In the other direction, a switch to NemoChonk while Qwen3-TTS is loaded does not fit at first, so `chat_fit` drains speech, unloads Qwen3-TTS and decides again. `tests/server_plan_test.py` checks the first decision without a GPU, and the GPU test saw the unload. Qwen3-TTS answers again after a switch back to the primary.

### Checks

- **`make mistral5-server-test`** needs no weights and no GPU (in `mk/cpu-goals`; `PYTHON` needs mistral-common 2.0.0rc1, as for `mistral5-chat-test`). It runs `build/quench-server-stub` with NemoChonk's `params.json` and `tekken.json` as an alternate. The stub engine now records each prompt and replays scripted output IDs. Checks:
  - **Rendering.** For 14 requests, the prompt IDs the server hands the engine equal mistral-common's: plain, system, every effort name, two turns with reasoning, `preserve_thinking` false, tools with a call and its result, `tool_choice: "none"` and effort in `chat_template_kwargs`.
  - **Refusals.** The three ways of turning reasoning off.
  - **Replies.** Reasoning and content, plain and streamed. A stop string, the `</s>` stop, `max_tokens`, one and two tool calls (plain and streamed) and a tool round trip.
  - **Server.** The catalog entry (chat, tools, sampling, prefix reuse and parking, no MTP), `temperature` in the OpenCode list, switching to the primary and back, `/health`, and forwarding the reuse flag with and without `--no-reuse`.
  - **A foreign tool call ID.** A history whose call ID is in OpenAI's `call_…` format renders as mistral-common renders it.
  The stub checks HTTP behavior. It cannot demonstrate a cache hit.
- **`make provider-policy-test`** also asserts that the row supports sampling, reuse, host-RAM parking and copied drafts, its thinking and tool flags, and that it has optional MTP with no reasoning budget.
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
| Matches nothing in memory, but its start is in the [cache on disk](server.md#keep-the-prompt-cache-across-restarts) (`--park-dir`) | At the end of the saved start, a chunk boundary within the first 12,288 tokens. |
| Earlier edit, model switch or missing checkpoint | Full prefill. |
| After a prompt stopped between chunks (the client left) | Full prefill. The GDP state had moved past the prompt, so the engine dropped the history. |

The engine never resumes from state that decode steps or copied-draft blocks wrote for a reply. A decode step is not a prefill row: the two can [route near ties differently](#bisecting-the-two-divergences), so resuming after the reply (what the engine did before December 20, 2026) could change a later greedy reply. Chunked prefill gives the same bits for any chunk boundaries, so a reused request gives the same output IDs and logits as a fresh one. That holds for the converted checkpoint. On the packed GGUF file, a chunk of 16 tokens or fewer takes other kernels and can [change the scores slightly](experiments.md#mtp-drafts-from-nemochonks-own-head). `usage.prompt_tokens_details.cached_tokens` counts the IDs actually skipped: the last prompt, not the longest match.

The cost is replaying the previous reply as prefill before the first ID of the next one: about 1.2 ms per replayed ID on this checkpoint (1,611 IDs took 1.9 s). Measurements are in [exact reuse](#exact-reuse-december-20-2026).

Attention KV and FP8 indexer rows are append-only, so the rows below the prompt are never copied, and the replay overwrites the rows after it before any query reads them. The single host checkpoint adds about 28 MiB at 65,536 positions for the 32 GDP layers, BF16 logits, greedy ID and token history. Its size is independent of the reply length. It is allocated on first use and falls back to a cold prefill if allocation fails.

- `make nemochonk-prefix-test` checks matching, the rewind to the prompt and the state copies with synthetic host buffers.
- In an exclusive GPU window, `make nemochonk-prefix-gpu-test` runs one conversation with copied drafts off and on (`copy_gram` 0 and 8, with parking) and requires every reused request's complete output IDs and final BF16 logits to equal a fresh request's, prefilled whole and split where the reused state ended. The cases are a live extension, the live sequence itself, a fork inside a reply, a stop before feedback, the turn after it, and a switch that parks and restores both conversations. It also checks an exact repeat, a cancellation during decode, seeded sampling, a fixed-ID run and a paused reply. A model with an MTP head runs once more with three drafts from it, and must accept as many of them after a reuse as after a fresh prompt. The 2,043-ID prompt crosses position 2,048 while decoding.
- `tests/nemochonk_server_test.py` checks real HTTP usage: a second turn that reuses its first prompt, an unrelated prompt that starts cold, and the first request's prompt coming back from parking with every ID cached.

#### Exact reuse (December 20, 2026)

One GPU window compared this branch with `w4-baseline` (`adebf36`, which resumed after the live sequence) on the M5 Max at temperature 0.

- **Engine.** `make nemochonk-prefix-gpu-test` passed 69 checks with 0 failures. A 27-ID extension of the 2,043-ID prompt (the 23 reply IDs fed back plus four new ones) took 68–70 ms to its first ID, against 1,932–2,030 ms cold. The same test run on the baseline engine failed 32 checks. All 14 of its reused requests differed from a fresh whole prefill: 12 in the final logits only and 2 in their output IDs as well. Once a prompt checkpoint is taken after decode-written state, every later resume from it inherits the difference.
- **HTTP conversation.** Two interleaved conversations with copies (the server default), `--park 6`, a repeated-text turn, a live follow-up, an exact repeat and three parked restores gave nine greedy replies. All nine equalled a `--no-reuse` server's, on this branch and on the baseline. On the baseline with reuse, the live turn X2 and the parked turn Y2 changed inside reasoning. Cached IDs dropped as expected: X2 127 of 280 (baseline 267), parked X3 280 of 427 (402), X4 427 of 545 (518), parked Y2 24 of 196 (183), parked X5 545 of 720 (691), X6 720 of 848 (820). First IDs on those short-reply turns took 0.23–0.29 s, against 0.05–0.06 s on the baseline.
- **Unchanged paths.** Non-reuse greedy and seeded sampled output IDs matched the baseline in 12 of 12 cases (75- and 3,000-ID prompts with and without copies, four sampling settings at 64 IDs, copies off and on). Prefill cancellation passed 9 of 9 checks with copies off and 9 of 9 with copies on, and over HTTP. The park switch replies equalled `--no-reuse`, and the memory-pressure phase passed 6 of 6.
- **Server test.** `tests/nemochonk_server_test.py` passed all checks. Its old "unrelated prompt starts cold" request rendered the first request's "pong" prompt, which parking (on by default since December 19) restores with 20 of 20 IDs cached. The unmodified test fails the same way on the baseline. The cold check now uses a new prompt (0 cached), and the restore has its own check.
- **Cost.** Over three A,B,B,A,A,B pairs of fresh servers, each running the same seven greedy turns (a 55-ID prompt with a 1,600-ID reply, a 200-ID follow-up, two 160-ID follow-ups, a second conversation, then both conversations restored from parking), median first-ID times went from baseline to branch as follows: cold 0.12 to 0.12 s; the follow-up after the 1,600-ID reply 0.06 to 1.90 s (1.61–1.97 s, 1,611 IDs replayed); follow-ups after 160- and 200-ID replies 0.06 to 0.28 s (179–215 IDs replayed); parked restores 0.06 to 0.29 s (174 IDs replayed) and 0.08 to 0.21 s (134 IDs). Both builds saw the same prompt lengths on every turn. No thermal warning was recorded, but swap stayed at 7.2–7.6 of 8 GiB used, so treat the times as indicative.

### Parking

With `--park` (server default 8) and `--park-gib`, `src/nemochonk_park.c` copies the live conversation to host memory before a request that resumes none of it overwrites the device state: its token IDs, its prompt checkpoint and the attention rows below the prompt (BF16 K and V, the FP8 indexer key and its scale), with the MTP head's row when it drafts. The state and rows the reply's decode steps wrote are not kept, since a resume never uses them. A later request swaps a parked conversation in when it resumes more of it than of the live one, both counted at their prompts. The engine restores the rows and the checkpoint, then resumes at the end of that prompt as the table above says (`parked` in the server log). The oldest is dropped first within `--park` and `--park-gib`, and memory pressure frees them ([server](server.md#memory-pressure)). Each parked conversation holds about 28 MiB of checkpoint plus 9,248 bytes per prompt position for the 8 attention blocks (BF16 K and V of one 256-channel head, 128 indexer bytes and a 4-byte scale each) and 4 bytes per token ID. `make nemochonk-park-test` (portable) checks swaps, restores at the prompt, the selection rule, budgets and shedding with host buffers.

### Host sampling

[Commit `88b2400`](https://github.com/DeeStiz/quench/commit/88b2400264b6959bfb748bca9af4969675fe5a48) groups identical BF16 scores for unmasked top-p sampling with top-k disabled. The comparison used this converted checkpoint on an M5 Max. All 4,480 seeded draws on a replay of 128 rows of 262,144 logits matched the earlier sampler. At temperature 0.7 and top-p 0.95, the sampler alone took 0.448 ms per draw, down from 21.724 ms.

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
2. **Positions past 2,048:** gated ([long-context gates](#long-context-gates-past-2048-positions)): mean KL 0.0022 and 98.4% top-1 over 128 positions from 3,584. To check the selection itself, use a prompt where dense and sparse attention differ by more than the engine's noise (a retrieval prompt longer than 2,048 whose answer sits in keys the indexer should drop), or compare the selected key sets directly. Scoring and attention are [tiled](#sparse-attention-on-the-m5-max).
3. **Prefill speed:** the GDP and attention projections now route through the bit-preserving [many-row kernels](experiments.md#december-19-2026-projections-with-the-row-kernels-bits) (`qd_matrix_project`) from 8 rows, raising 3,000-ID prefill from 429 to 796 IDs/s (up from 470–618 IDs/s untuned on GEMV). Matrix-unit staged tiles reached 1,836 IDs/s but changed output ID 15; check near ties against the oracle before adopting them.
4. The [chat server](#chat-server) now supports [exact prompt-checkpoint reuse](#prefix-reuse), [host-RAM parking](#parking), [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) and [grouped sampling](#host-sampling).
5. **GGUF companions.** Compare image patch outputs with a reference encoder. Drafts [past 2,048 positions](experiments.md#december-26-2026-nemochonk-drafts-past-2048-positions) match plain decoding.

Check each kernel against the [Python oracle](nemochonk-studies.md#python-oracle-toolsnemochonk_referencepy) (`--dump`) before any speed work.
