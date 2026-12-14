# Planning Gemini support

December 14, 2026. This is a proposed next pass. Quench currently opens [four local architectures](runtime.md#running-a-model). There is no Gemini provider, Google checkpoint adapter or Gemini-compatible inbound API. No Google model has been qualified here.

## Decide which interface needs to work

| Desired result | First test | Boundary |
| --- | --- | --- |
| An existing Quench client selects a hosted Gemini model | Replay one text completion through a mock of Google's [OpenAI-compatible endpoint](https://ai.google.dev/gemini-api/docs/openai). | An outbound provider sends data off the Mac and needs credentials. Keep it opt-in and separate from the local engine. |
| A client written for Google's API calls Quench locally | Capture a minimal [generateContent](https://ai.google.dev/api/generate-content) request and map it to a known local chat fixture. | This adds a request and response format. The selected model is still the local checkpoint. |
| A Google checkpoint runs on this Mac using Metal | Identify a downloadable, licensed artifact and a trusted reference that runs the exact revision. [Gemma](https://ai.google.dev/gemma/docs) is a separate open model family with [downloadable weights](https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemma-4-12B/). | Name the actual family and export. Google's [ML Kit Gemini Nano path](https://developers.google.com/ml-kit/genai) uses Android AICore. It supplies no checkpoint contract for this engine. |

For a Gemini model ID, start with the hosted text case unless a specific local artifact is identified. For a local-only requirement, resolve the artifact first. Keep the current loopback service local throughout exploration. Neither the existing OpenAI-shaped HTTP surface nor a successful safetensors inspection establishes model support.

**Avoid a false positive.** Today [chat model lookup](../src/server_main.c) falls back to the active model for an unknown name unless `--strict-model` is enabled. Typing a Gemini ID can therefore produce a local answer. Use strict lookup on an isolated test server and verify the [selected model](server.md#selecting-a-model) and actual request destination.

## Hosted Gemini proposal

1. **Pin one conversation.** Record the exact model ID, endpoint, date, roles, output limit and expected finish semantics. Use synthetic messages. Compare an ordinary response with assembled streaming deltas. Keep provider token counts separate from Quench tokenizer counts.
2. **Choose the route before touching local state.** In [server_main.c](../src/server_main.c), inspect model lookup, `switch_model`, `reopen`, catalog generation and the serialized request queue. An explicitly configured remote ID should bypass local tokenization, graph creation, parking and model eviction. Unknown IDs and local load failures must never trigger remote fallback. Surface the provider and data destination to the caller.
3. **Test without credentials.** Use a loopback stub for fragmented SSE, empty or blocked content, finish reasons, usage, cancellation, unavailable credentials, timeouts, 429 and 5xx responses. Verify that local requests never reach the stub, that the active local model and its reusable prefix survive and that logs omit keys and private bodies. Do not forward a client's loopback authorization header.
4. **Qualify features independently.** With authorized test access, compare the same public fixture directly and through Quench. Then test multi-turn tool IDs, argument types, tool results and provider-specific continuation metadata before advertising tools. Verify image transport and reasoning controls separately. Record network time and provider errors apart from [local GPU timing](benchmarks.md).

If the goal is only to point an OpenAI-compatible client at Gemini, Google's endpoint also provides a direct control for the experiment. No hosted request or credential is needed to write the fixture tests.

## Native checkpoint proposal

| Step | Source to inspect | Evidence before advancing |
| --- | --- | --- |
| Identify the export | [Inspector](../README.md#build-and-run), [architecture dispatch](../src/adapter.c) | Pin repository, revision, license, artifact hashes, config, tokenizer, template, stop IDs, tensor names, shapes, dtypes, packing and quantization exceptions. Estimate weights, KV and scratch at a short context. Reject mismatched fixtures. |
| Implement one plain path | [Adapter contract](../src/adapter.h), [engine API](../src/engine.h), [generator](../src/generate_main.c), [Qwen3.5 example](../src/qwen35.c) | Start with fixed IDs, greedy decode and one precision. Compare per-layer outputs, final logits and complete output IDs against the pinned reference. Include short and chunk-boundary prompts. Verify reset and reopen before reusing state. |
| Add text chat | [Tokenizer](../src/tokenizer.c), [format IDs](../src/tokenizer.h), [renderer](../src/chat.c), [request parsing](../src/chat_request.c), [server](../src/server_main.c) | Match rendered bytes, special IDs, tokenization and stop behavior. Test ordinary and streamed text, cancellation, capacity, switching away and back, and rejection of unsupported modes. |
| Expand only measured capabilities | [Capability bits](../src/adapter.h), [image connector](../src/vision_adapter.c), [adapter comparisons](benchmarks.md#adapter-comparisons) | Compare sampled retries, forks, parking, tools, images and drafts separately when implemented. Report setup, prefill, first ID, decode, footprint, Metal allocations, pressure and swap alongside correctness. |

Three details matter before connecting a fifth architecture.

- `qd_detect_arch` inspects both root and nested text config. Its Qwen4 fallback recognizes `text_config.ple_layer_ids`. Test positive and lookalike configs. A comment in [shared attention](../src/kv_attention.metal) and the [DFlash parser](../src/dflash.c) field `use_gemma_norm` do not register a Gemma adapter.
- The generator's automatic preset falls through to MTP at 32 output IDs for architectures outside the existing plain and Inkling cases. Test **31 and 32** requested IDs without overrides. The server's `reopen` separately chooses batched verification and copies from `QT_FORMAT_*`. Audit both paths, along with sampled defaults and reuse, before enabling chat.
- [Native request bounds](native-engine.md#request-bounds) count the last position differently from HTTP. Add a one-position-left and a full-prompt case like [the HTTP matrix](../tests/context_http_test.py). For reuse, compare returned IDs and state after a fork alongside the cache-hit counter.

Follow [the working guide](../AGENTS.md) for build routing and isolation. Use `make portable-test` for existing model-free coverage. Add small host fixtures alongside [Inkling CPU tests](../tests/inkling2_cpu_test.py) or [Qwen3.5 chat tests](../tests/qwen35_chat_test.py) as appropriate. Run Metal and model comparisons only in an approved exclusive window. Keep reference code in tests and tooling. A new adapter needs its own numerical tolerances and checkpoints, independent of [Qwen4's acceptance evidence](engine-audit.md#integrated-verification).
