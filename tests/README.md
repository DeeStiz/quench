# Quench Tests Index

## Fast Model-Free & Portable Suite (`make portable-test` / `bash scripts/check.sh`)
These checks run on Linux or macOS without a GPU, server or model weights.
- **Architecture, CLI, Policy & Release Registries:** `model_family_test.c`, `provider_policy_test.c`, `generate_options_test.c`, `cli_test.py`, `bench_test.py`, `version_test.py`, `release_files_test.py`, `optimization_policy_test.c`, `tile_policy_test.c`, `hardware_matrix_test.py`, `tune_report_test.c`, `engine_abi_test`, `manifest_lint_test.py`, `file_cache_lint_test.py`, `repo_hygiene_test.py`
- **Docs:** `docs_tables_test.py` (generated tables), `docs_link_test.py` (links, history, cited figures), `options_doc_test.py`
- **Memory Planner, I/O & Binder Layout:** `bind_layout_test.c`, `hardware_test.c`, `model_plan_test.py`, `server_plan_test.c`, `server_plan_test.py`, `scratch_pool_test.c`, `graph_scratch_test.c`, `weight_read_test.c`
- **Adapter Configs, Graphs, Formats & Parking (CPU):** `qwen4_dims_test.c`, `qwen4_graph_test.c`, `qwen4_layout_test.c`, `qwen4_exp_test.c`, `q4_kv_store_test.c`, `nemochonk_mlx_test.c`, `nemochonk_tokenizer_json_test.py`, `nemochonk_{gguf,mtp,vision_file,park,embedding,convert}_test.*`, `parking_pages_test.c`, `conversation_park_test.c`, `park_copy_test.c`, `park_shed_test.c`, `turn_state_test.c`, `row_engine_test.c`, `graph_cache_test.c`, `copy_draft_test.c`, `inkling2_config_test.c`, `inkling2_park_test.c`, `affine_format_test.c`, `affine_fit_test.c`, `int8_prefill_test.c`, `gemma4_config_test.c`, `gemma_mmproj_test.*`, `gemma4_ops_test.c`, `gemma4_step_graph_test.c`, `gemma4_park_test.c`, `nemotron_h_park_test.c`, `mistral5_config_test.c`, `nemochonk_*_unit_test.c`, `nemochonk_prefix_test.c`, `lfm3_config_test.c`, `dory2_test.c`, `muse_glimmer_config_test.c`, `muse_glimmer_park_test.c`, `muse_glimmer_prefix_test.c`, `decoder_config_test.c`, `decoder_graph_test.c`, `decoder_chat_test.py`, `exl3_decode_test.c`, `exl3_banks_test.c`, `expert_store_test.c`, `moe_experts_test.c`, `dflash_config_test.c`, `dspark_config_test.c`, `qwen3_tts_config_test.c`
- **GGUF:** `gguf_test.c` (the format), `gguf_model_test.c` (settings, names, tokenizer and unpacked values of each family), `inkling2_graph_test.c` (the kernels Inkling-2 picks for MLX and packed weights), `affine_format_test.c` and `qwen35_formats_test.c` (which kernel each packed type gets)
- **Inkling-2 companions.** `make dspark-gguf-test inkling2-vision-test` checks the draft and image files without loading a model.
- **Conversation Memory:** `growing_kv_test.c`
- **Sampling, Evaluation & Speculative Width:** `logit_sampler_test.c`, `logit_score_test.py`, `qwen4_sampler_test.c`, `verify_width_test.c`, `draft_router_test.c`, `fit_draft_test.py`, `width_router_test.c`, `fit_width_test.py`, `reasoning_bench_test.py`, `check_accuracy_test.py`, `bench_prefill_test.py`, `competitive_bench_test.py`
- **Lean proof evaluation.** `make lean-bench-test` runs `lean_corpus_test.py`, `lean_check_test.py`, `lean_bench_test.py`, `lean_grade_test.py` and `lean_compare_test.py`. The offline fixtures cover the manifest, checker errors, retries, pooled grading and matched settings. The [live suite](../docs/evaluation.md#lean-proof-tasks) is separate.
- **Reasoning defaults.** `cli_test.py` checks the printed and launched commands. `provider_policy_test.c`, `thinking_options_test.py` and `loop_test.c` cover family settings, native prompts and budget selection.
- **Untrusted Files, Clients & Output:** `make sanitize-unit-test` (ASan and UBSan), `segment_cache_test.c` (Unicode classes and bounded segment reuse), `parser_mutation_test.c`, `tokenizer_safety_test.py`, `tokenizer_rules_test.py`, `server_access_test.c`, `server_http_test.c`, `server_paths_test.py`, `chat_utf8_test.py`
- **Server Protocol, Queue, Structured Output & Persistence:** `server_queue_test.c`, `http_body_test.c`, `chat_request_test.c`, `api_anthropic_test.c`, `api_responses_test.c`, `late_system_test.py`, `thinking_options_test.py`, `json_grammar_test.{c,py}`, `chat_grammar_test.py`, `chat_form_test.c`, `park_store_test.c`, `loop_test.c`, `speech_split_test.c`, `voice_asr_test.c`
- **Chat Templates:** `jinja_test.py` (stored and hostile templates), `chat_template_test.py` (what a template gets to see)
- **Server Sources:** `make server-compile-test` compiles `src/server_main.c` and the other server sources without linking them, all but `src/server_media.c`, which needs Apple frameworks. On Linux, `apple_headers/` stands in for the two Mach headers

`make sanitize-test` adds the template tests with sanitizers and takes about half a minute. After changing a parser, run more damaged input: `make parser-mutation-test MUTATIONS=20000`. A failure prints the command that repeats its case. The build fails where the compiler has no sanitizers. `UNSANITIZED=1` runs the same tests without them and says so.

## Local CPU Checks Using Installed Headers/Tokenizers (`mk/cpu-goals`)
Run locally on the Mac alongside a live `quench-server` (never open the Metal stage device):
- `make mac-cpu-test` runs every check of the HTTP server that needs no model: `server-queue-http-test`, `server-security-http-test`, `server-catalog-test`, `server-memory-http-test`, `reply-form-http-test`, `responses-http-test`, `anthropic-http-test`, `reasoning-budget-http-test`, `replay-http-test`, `server-embedding-test`, `server-lanes-test` and `server-media-http-test`. Run it after changing the server.
- `make server-plan-test` checks `quench-server --plan`, including reasoning flag conflicts. `make reasoning-budget-http-test` checks the Qwen4 and Glimmer catalogs, rendered prompts and request overrides using a scripted engine.
- `gguf_chat_test.py` compares token IDs and chat prompts for a GGUF file and an MLX folder. It needs both checkpoints.
- `*-chat-test`, `*-tokenizer-test`, `engine-abi-test` (also in `portable-test`), and `mistral5-server-test`, which needs mistral-common.
- With Node.js: `make cloud-setup-test` (`cloud_setup_test.cjs`, the cloud review gate) and `make opencode-glimmer-test` (`opencode_glimmer_test.mjs`, the context hook for OpenCode).
- Run directly: `sh tests/gpu_guard_test.sh` (the guard of the exclusive window, with simulated processes), `python3.15 tests/opencode_images_test.py` (model discovery in OpenCode) and `inkling2_cpu_test.py` (Inkling-2's checkpoint, tokenizer and chat).

## Exclusive GPU Suites (`quench-build gpu --consumers-paused -- make <goal>`)
Require stopping or draining the live `quench-server` on port 8090:
- `stage-test`, `forward-test`, `reuse-test`, `park-test`, `sampling-test`, `pool-scratch-test`, `scratch-test`, and per-adapter `*-parity-test` / `*-gpu-test` targets.
- Packed weights against exact products, without a model: `affine-kernels-gpu-test` (MLX and ggml types), `ggml-experts-gpu-test`, `qwen35-step-test`, `qwen35-formats-gpu-test`.
- `turn_state_parity_gpu.py` and `turn_resume_reuse_gpu.py`: paused replies, and what they leave for the next turn and for parked conversations. The second takes several models and has a `--dry-run` that needs no GPU.
- Logits against another implementation, on the real checkpoint: `lfm3-oracle-test`, `inkling2-oracle-test` (run `make inkling2-float32` first for its 32-bit reference, which needs only the CPU).

### Scripts without a Make goal

- [EXL3](../docs/exl3.md) uses `exl3_text_test.py` to check a fixed greedy continuation across prefill boundaries and `exl3_compare.py` to record timings and compare full logit rows with `exl3_reference.py` on CUDA.

Each needs the GPU and a checkpoint, and says at its top how to run it.

- **Qwen4 engine against the Python reference:** `native_decode_test.py`, `native_verify_test.py`, `native_prefill_test.py`, `native_prefill_loop_test.py`, `native_mtp_test.py`, `native_state_test.py`, `native_entry_test.py`, `native_engine_reset_test.py`, `ple_test.py`
- **Builds of the matrix prompt kernels:** `matrix_kernels_test.py` compares the error, stray writes and GPU time of several libraries. It needs no checkpoint and has a `--dry-run` that needs no GPU. `matrix_attention_test.py` does the same for the prompt attention of Qwen4, Muse Glimmer with its assistant, Gemma 4 and Qwen3.5. Its layouts also cover the other models that run those kernels.
- **Qwen4 kernels and drafts:** `byte_weight_test.py`, `moe_one_test.py`, `trellis_test.py`, `dflash_test.py`, `head_prime_test.py`, `tuning_gpu_test.py`
- **Growing conversation memory.** `growing_kv_gpu.py` compares fixed and growing allocations. Use `--nemo` for [NemoChonk](../docs/nemochonk.md#memory) with a short request between saving and restoring a long turn.
- **Gemma 4 and Inkling-2 GGUF.** `gguf_model_gpu_test.py` compares prompt chunks of 1 to 200 rows with one-row steps, copied drafts with plain decoding and, given a file of them, logits with a 32-bit reference. `ggml_experts_gpu_test.py` checks the kernels of every packed type without a checkpoint.
- **NemoChonk Nano GGUF.** `nemochonk_gguf_stream_test.py` compares plain generation, MTP depths 1–3, [SSD expert reads and pause recovery](../docs/nemochonk.md#gguf-companions) with identical prompt splits.
- **Copied drafts, state and long prompts, any family:** `copy_drafts_test.py`, `bulk_copy_test.py`, `prefill_cancel_test.py`, `prefill_cancel_http.py`, `long_context_test.py` (including `--qualify-kv` for Qwen3.5 Q8 KV profiles), `park_disk_restart_gpu.py`, `penalty_gpu.py`, `file_cache_gpu_test.py`, `constraint_gpu.py` (replies held to a rule)
- [Gemma 4 continuations](../docs/benchmarks.md#gemma-4-on-source-and-documentation) use `gemma4_continuations.py` to fix the inputs and score the next IDs. `affine_reader_test.py` checks how the CPU reference reads packed weights without a checkpoint.
- **Gemma 4 pictures:** `gemma4_images_test.py` sends them through a server. `gemma4_vision_oracle.py` compares the encoders with transformers, and `gemma4_reply_oracle.py` the replies ([how to run them](../docs/google-models.md#reproducing-the-checks)).
- **Other families:** `decoder_state_test.py`, `gemma4_test.py`, `inkling2_park_test.py`, `nemochonk_engine_test.py`, `nemochonk_long_test.py`, `nemotron_h_stream_test.py`
- **Dory2.0 against a 32-bit reference:** `dory2_gpu.py` with `dory2_probe.c` and `dory2_reference.py` ([how to run it](../docs/dory2.md#tests))
- **Nemotron-H against mlx-lm:** `nemotron_h_parity.py` (greedy IDs), `nemotron_h_teacher.py` (fixed IDs against stored logits), `nemotron_h_long_reference.py` (long prompts and their time)
- **Finding the layer where Qwen4 and oMLX part:** `teacher_forced.py` feeds each layer oMLX's previous output, and `sampled_boundaries.py` keeps only some rows of the traces
- **A running or private server:** `server_test.py`, `server_warm_test.py`, `adapter_switch_test.py`, `qwen4_switch_test.py`, `qwen4_long_test.py`, `qwen4_mlx_stream_test.py`, `context_http_test.py`, `early_mark_test.py`, `file_cache_server_test.py`, `reasoning_server_test.py`, `step_reasoning_test.py`, `mixed_steps_test.py`, `opencode_repair_test.py`, `dust_server_test.py`, `nemochonk_server_test.py`, `nemotron_h_server_test.py`, `vision_server_test.py`
- **Several lanes at once:** `concurrent_lanes_test.py` (chat and images, and eviction), `multimodal_server_test.py`, `video_i2v_test.py`, `qwen3_tts_server_test.sh`, `ltx_matmul_test.sh`
