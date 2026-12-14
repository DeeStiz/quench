# Gemma 4 12B Unified

Quench runs the text tower of the instruction-tuned [Gemma 4 Unified release](https://gemma.ai/models/releases/) on Apple Silicon. Inference is local. Use the [MLX community 4-bit export](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/tree/73bcf09092aa277861d5a191b989b666f7f32e8f) at revision `73bcf09092aa277861d5a191b989b666f7f32e8f`. Keep the config, index, both weight shards, tokenizer and chat template together. The tested directory is `~/models/gemma-4-12B-it-4bit`.

## Selecting the model

Check `GET /v1/models` for the exact ID. On a shared server, switching unloads the active engine and loses its cached conversation state. An unknown ID can fall back to the active engine unless the server uses `--strict-model`. [Explicit loading](server.md#selecting-a-model) rejects unknown IDs.

```sh
curl -fsS http://127.0.0.1:8090/v1/models/load -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-12B-it-4bit"}'
curl -fsS http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-12B-it-4bit","messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"temperature":0,"max_tokens":16}'
```

Use `"stream":true` for server-sent events or `"enable_thinking":true` for a reasoning channel. The [sampling defaults](server.md#gemma-4-text-chat) follow the checkpoint. The default server capacity is 65,536 positions including the reply. The checkpoint advertises 262,144 positions, above Quench’s 131,200 native limit. The checks below cover shorter prompts.

The supported inputs are text strings or lists of text parts, with an optional initial system or developer turn. The adapter has no tools, image, audio or video input, drafts, NVFP4 KV, prefix reuse or conversation parking. Other Gemma sizes and packing formats need separate validation.

## Adapter integration

- [Dispatch](../src/adapter.c) matches `gemma4_unified` with `gemma4_unified_text`. The [adapter](../src/gemma4.c) checks the 48-layer layout, RoPE settings, tied output table, packed U32 matrices and BF16 scales and biases in groups of 64 before opening Metal. The [loader](../src/checkpoint_bind.c) copies misaligned tensors for typed shader access. The [inspector](../src/inspect.c) counts the modality projections separately. Only the backbone is bound.
- The [Metal kernels](../src/gemma4.metal) share [packed matrix operations](../src/qwen35_ops.metal) with Qwen3.5. Each block of six layers has five sliding layers with eight KV heads and one global layer with one KV head. The latter shares the key projection with values before normalization and rotates only a quarter of each head. Sliding KV holds up to 1,024 + chunk − 1 rows so the last incoming key cannot overwrite a key needed by the first query. Every request starts at position zero.
- The [tokenizer](../src/tokenizer.c) normalizes spaces to `▁`, applies ranked Unicode BPE merges and decodes fallback bytes. [Chat](../src/chat.c) supplies BOS, turn boundaries and the empty thought channel for direct answers. It removes prior thought channels and separates new reasoning from content. Generation suppresses IDs 258882 and 258883. Chat stops on 1, 106 or 50. [Fixed-ID generation](fixed-token-generation.md) takes rendered IDs and continues to the requested count.

## Reproducing the checks

Use the repository Python 3.15 environment with tokenizers 0.23.3 and Jinja2 3.1.6. The GPU comparison also needs NumPy 2.5.5, MLX 0.32.5 and MLX-LM 0.32.3.dev8+g0d4d3d04f with Unified support. These are test dependencies only. The [shared Mac procedure](../AGENTS.md) requires approval, paused consumers and a drained service before the exclusive command. Verify health before resuming consumers.

```sh
make all build/stages.metallib build/stream_cli
make portable-test
make gemma4-chat-test
build/quench inspect "$HOME/models/gemma-4-12B-it-4bit"
# Only inside the approved maintenance procedure
quench-build gpu --consumers-paused -- python3.15 tests/gemma4_test.py "$HOME/models/gemma-4-12B-it-4bit"
```

The [CPU test](../tests/gemma4_chat_test.py) matched 136 tokenizer round trips and 21 rendered prompts against the checkpoint, including Unicode, byte fallback, whitespace, prior reasoning and thinking on/off. It also checks channel parsing and rejection of unsupported messages. The two shards total 6,741,039,511 bytes, including headers. Their SHA-256 values in shard order are `0d58feed0c98a69c07317b4481aeae5ab2785f12a496ea96ab24c4842808de78` and `5b00a1bcb596ce6e827b4cdea6ecf2a0f35bb01306eb87c1ea4b3bcde36c7755`.

## What worked and what failed

December 14, 2026 on the 48 GiB M5 Max. The first Metal graph loaded all weights, then returned an invalid token. Replaying individual operations isolated ten non-finite values in the first layer’s gated GELU output. Both inputs were finite. Bounding the tanh argument at ±10 and using precise tanh fixed the failure. The output softcap uses the same guard.

The [isolated GPU test](../tests/gemma4_test.py) ran Quench and MLX-LM sequentially on the same export. All 13 greedy IDs across four prompts matched through the end-of-turn token. The first prediction's 262,144 logits differed slightly. The table compares each complete row to MLX-LM.

| Prompt | Input IDs | Reply | Cosine similarity | Max absolute difference |
| --- | ---: | --- | ---: | ---: |
| Arithmetic | 26 | 4 | 0.999917 | 0.5625 |
| Capital of France | 25 | Paris | 0.999988 | 0.625 |
| Copy six words | 24 | red green blue orange pink yellow | 0.999973 | 0.75 |
| Arithmetic after repeated filler | 1,187 | 4 | 0.999686 | 0.703125 |

At a 128-row chunk size the local ring wraps at 1,151 rows. Additional splits at 1,023, 1,025 and 1,129 gave the same answer. The fixed CLI matched the engine for all 32 IDs with drafting off. Cancellation, retry, same-seed sampling, top-k one, invalid IDs, capacity overflow, mismatched window size and NVFP4 rejection passed. A separate 2,048-position server returned the same direct and streamed answer, emitted reasoning when requested and rejected tools and image input.

These are correctness fixtures. Larger contexts, open-ended answer quality, sustained speed and memory pressure during long conversations remain unmeasured. The Qwen4 tool timings elsewhere in this repository apply only to Qwen4.

## Live service check

On December 14 the [#182 build](https://github.com/DeeStiz/quench/pull/182) added `gemma-4-12B-it-4bit` as the fifth entry on port 8090. Explicit loading selected Gemma at 65,536 positions with BF16 KV and no drafter. The greedy capital-of-France request returned `Paris` and stopped after two generated IDs. Explicit loading then switched back to the original Qwen4.

The new shader library changed the [tuning cache key](tuning.md#how-choices-are-made). The original Qwen4 initially reported the fallback cap of eight DFlash2 rows. A fresh deep BF16 calibration with the installed DFlash2 drafter reproduced the reference IDs at four, six and eight rows. The trials took 1.0274, 0.9505 and 0.9452 seconds respectively. Eight missed the required 3% gain over six. After restart, health returned OK and the active Qwen4 catalog entry reported 131,072 positions, BF16 KV and a six-row cap. This was a configuration and switching check. The 65,536-ID Qwen4 tool benchmark was not repeated.
