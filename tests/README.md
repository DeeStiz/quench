# Quench Tests Index

## Fast Model-Free & Portable Suite (`make portable-test` / `bash scripts/check.sh`)
Runs in seconds on Linux or macOS without a GPU, server, or model weights:
- **Architecture & Policy Registries:** `model_family_test.c`, `provider_policy_test.c`, `generate_options_test.c`, `manifest_lint_test.py`, `repo_hygiene_test.py`
- **Docs:** `docs_tables_test.py` (generated tables), `docs_link_test.py` (links, history, cited figures), `options_doc_test.py`
- **Memory Planner & Binder Layout:** `bind_layout_test.c`, `hardware_test.c`, `model_plan_test.py`, `server_plan_test.c`, `server_plan_test.py`, `scratch_pool_test.c`, `graph_scratch_test.c`
- **Adapter Configs, Graphs & Parking (CPU):** `qwen4_dims_test.c`, `qwen4_graph_test.c`, `qwen4_layout_test.c`, `nemochonk_mlx_test.c`, `nemochonk_tokenizer_json_test.py`, `parking_pages_test.c`, `inkling2_config_test.c`, `inkling2_park_test.c`, `affine_format_test.c`, `gemma4_config_test.c`, `gemma4_ops_test.c`, `gemma4_step_graph_test.c`, `gemma4_park_test.c`, `nemotron_h_park_test.c`, `mistral5_config_test.c`, `nemochonk_*_unit_test.c`, `nemochonk_prefix_test.c`, `lfm3_config_test.c`, `muse_glimmer_config_test.c`, `muse_glimmer_park_test.c`, `muse_glimmer_prefix_test.c`, `dflash_config_test.c`, `dspark_config_test.c`, `qwen3_tts_config_test.c`
- **Sampling & Speculative Width:** `logit_sampler_test.c`, `qwen4_sampler_test.c`, `verify_width_test.c`
- **Untrusted Files, Clients & Output:** `make sanitize-unit-test` (eight of these tests with ASan and UBSan), `parser_mutation_test.c`, `tokenizer_safety_test.py`, `tokenizer_rules_test.py`, `server_access_test.c`, `server_http_test.c`, `server_paths_test.py`, `chat_utf8_test.py`
- **Server Protocol, Queue & Persistence:** `server_queue_test.c`, `http_body_test.c`, `chat_request_test.c`, `api_anthropic_test.c`, `park_store_test.c`, `loop_test.c`
- **Chat Templates:** `jinja_test.py` (stored and hostile templates), `chat_template_test.py` (what a template gets to see)
- **Server Sources:** `make server-compile-test` compiles `src/server_main.c` and the other server sources without linking them, all but `src/server_media.c`, which needs Apple frameworks. On Linux, `apple_headers/` stands in for the two Mach headers

`make sanitize-test` adds the template tests with sanitizers and takes about half a minute. After changing a parser, run more damaged input: `make parser-mutation-test MUTATIONS=20000`. A failure prints the command that repeats its case. The build fails where the compiler has no sanitizers. `UNSANITIZED=1` runs the same tests without them and says so.

## Local CPU Checks Using Installed Headers/Tokenizers (`mk/cpu-goals`)
Run locally on the Mac alongside a live `quench-server` (never open the Metal stage device):
- `*-chat-test`, `*-tokenizer-test`, `server-queue-http-test`, `reply-form-http-test`, `server-security-http-test`, `server-lanes-test`, `server-embedding-test`, `anthropic-http-test`, `engine-abi-test`.

## Exclusive GPU Suites (`quench-build gpu --consumers-paused -- make <goal>`)
Require stopping or draining the live `quench-server` on port 8090:
- `stage-test`, `forward-test`, `reuse-test`, `park-test`, `sampling-test`, `pool-scratch-test`, `scratch-test`, and per-adapter `*-parity-test` / `*-gpu-test` targets.
- Logits against another implementation, on the real checkpoint: `lfm3-oracle-test`, `inkling2-oracle-test` (run `make inkling2-float32` first for its 32-bit reference, which needs only the CPU).
