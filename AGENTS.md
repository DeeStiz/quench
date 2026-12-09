# Quench working guide

Read [README.md](README.md), then [current status](docs/current-status.md). Commands and correctness checks: [fixed-token generation](docs/fixed-token-generation.md) and [chat server](docs/server.md). Before changing or measuring a path, read [benchmark acceptance](docs/benchmarks.md) and that path's experiment report. Stage-gate reports are history, not current status.

- **Language.** Everything on the inference path is C, Metal, or Objective-C where Apple frameworks need it: graph building, prefill, decode and MTP loops, PLE reads, kernel selection, submission and the server. Python is only for tests and tooling that cannot affect engine speed.
- **Binaries.** `build/quench-generate` takes token IDs and returns token IDs (`src/engine.c` plus the graph and loops). `build/quench-server` is the OpenAI-compatible chat server (`src/server_main.c`, `src/chat.c`, `src/tokenizer.c`). `tests/reference/` holds the Python runner as a bit-exact test oracle only: change it only in step with the C engine, and never import it on the inference path. Older reports call it `tools/native_generate.py`.
- **Defaults.** Without `--mtp`, `quench-generate` uses depth-2 MTP with batched verification, the 32,768-ID draft vocabulary and copied drafts for 32 or more IDs, and plain decoding below that. `--mtp N` makes those options opt-in. `qd_engine_options` defaults to plain decoding. The server always uses the MTP configuration, with prefix reuse, parking and save points.
- **Correctness.** Keep token and state correctness, including rollback and token-plus-history PLE lookup. Do not generalize parity or speed claims beyond the measured configuration.
- **Live server.** The user's tools use Quench through the LaunchAgent `<label>`. It runs `build/quench-server` on port 8090 with the model at `~/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp` (`~/.quench/models` links to `~/models`). Two engines do not fit on the GPU at once, so ask the user before a GPU test.
  - Stop: `launchctl bootout gui/$(id -u)/<label>`. Killing the process only restarts it.
  - Start: `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/<label>.plist`.
  - After merging a server change, rebuild, then `launchctl kickstart -k gui/$(id -u)/<label>`. This drops cached conversations.
- **Benchmarks.** Pin the model and reference revisions, inputs, and generation and prefill settings. Alternate fresh processes and check complete output IDs. Record timing boundaries, memory, thermal state and swap. Use oMLX only for comparisons. Keep model data and bulky traces out of commits.
- **Workflow.** Follow the inherited Python 3.15 JIT preflight and worktree/PR workflow. The repository is private; public release and deployment need separate authorization.
