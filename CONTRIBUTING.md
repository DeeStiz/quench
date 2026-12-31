# Contributing to Quench

Thanks for contributing to Quench. Quench runs local models on Apple silicon with C23, Metal 4, and Objective-C for Apple frameworks. Python is used only for tests, reference oracles, and offline tooling outside the runtime inference path.

Before opening a pull request, read [README.md](README.md) and [docs/current-status.md](docs/current-status.md). For architecture-specific work, check [docs/runtime.md](docs/runtime.md#modular-architecture), [docs/adding-a-model.md](docs/adding-a-model.md), and [docs/benchmarks.md](docs/benchmarks.md).

## Prerequisites

- **Runtime and GPU tests (macOS):** Apple silicon Mac running macOS 26.2 or newer, Apple Clang with `-std=c23`, the Metal 4 compiler, Make, `pkg-config` (`pkgconf` on Homebrew), Jansson, and Python 3.15 with NumPy (plus MLX for `stage-test` and `tiktoken` for Qwen4 tokenizer/chat reference tests).
- **Portable test suite (macOS or Linux):** Clang with `-std=c23`, Make, `pkg-config`, Jansson (`libjansson-dev` on Debian/Ubuntu), and Python 3 with NumPy. No GPU, server, or model weights are required.

See [docs/hardware.md](docs/hardware.md) for the exact Metal capability requirements and which Apple silicon chips have been verified.

## Building

From the repository root, build both the executables and the Metal 4.0 shader library:

```sh
make all build/stages.metallib
```

On toolchains with Metal 4.1 (macOS 27+), you can also build the separate shader library. Releases include it, so build it after changing a shader:

```sh
make build/metal41/stages.metallib
```

Check a local checkpoint directory without running inference:

```sh
build/quench inspect "$MODEL"
build/quench check "$MODEL"
```

If you change SDK versions or compiler flags, build with a clean `build/` directory.

## Running Tests

Quench uses three verification tiers (see [tests/README.md](tests/README.md)):

1. **Portable model-free suite** (runs on macOS or Linux):

   ```sh
   make portable-test
   # or
   bash scripts/check.sh
   ```

   This compiles and runs the portable C unit tests, graph/planner checks, manifest lint (`tests/manifest_lint_test.py`), file-cache lint (`tests/file_cache_lint_test.py`), repo hygiene check (`tests/repo_hygiene_test.py`), docs and option checks (`tests/docs_link_test.py`, `tests/docs_tables_test.py`, `tests/options_doc_test.py`), and Python tooling self-tests. After editing only Markdown, `make docs-link-test docs-tables-test` is enough.

2. **Local CPU checks** (`mk/cpu-goals`):

   Goals listed in [`mk/cpu-goals`](mk/cpu-goals) never open the Metal stage device and can run alongside a server. Some need local checkpoint headers, tokenizers, or reference checkouts (for example `make tokenizer-test chat-test MODEL=/path/to/checkpoint`).

   `make mac-cpu-test` runs the HTTP server's checks, which need macOS but no model. Run it after changing the server. For reasoning changes, `make reasoning-budget-http-test` exercises the scripted prompts and client overrides. `make server-plan-test` also checks launch flag validation.

3. **Exclusive GPU checks** (macOS only):

   Tests that run Metal kernels or launch an engine (`make stage-test`, `make metal41-test`, adapter `*-parity-test` and `*-gpu-test` targets) need an idle GPU. Stop or drain any running `quench-server` first so two large GPU processes do not compete for memory. If your environment configures `quench-build`, wrap GPU commands in `quench-build gpu --consumers-paused -- ...` or `quench-build benchmark --consumers-paused -- ...`.

Note that this repository does not use GitHub Actions CI. Run the applicable checks locally and include the exact commands and results in your pull request description.

## Project Conventions

- **Keep inference in C / Metal / Objective-C.** Do not move graph building, scheduling, kernel dispatch, or server logic into Python.
- **Compiler warnings.** Most C and Objective-C units build with `-std=c23 -Wall -Wextra -Werror`. Fix warnings rather than suppressing them.
- **Modular build fragments.** Add new modules, binaries, shaders, and test targets in `mk/*.mk`. List every file needed by the portable suite in [`mk/portable-files`](mk/portable-files) (gate Apple-only code with `#ifdef __APPLE__`), and list every GPU-free Mac test goal in [`mk/cpu-goals`](mk/cpu-goals). `tests/manifest_lint_test.py` enforces manifest consistency, include guards, and Metal kernel signatures.
- **Shared runtime interfaces.** Include [`src/stage_device.h`](src/stage_device.h), [`src/graph_ir.h`](src/graph_ir.h), and [`src/weights_bind.h`](src/weights_bind.h) instead of redeclaring internal prototypes. Use `qd_graph_cache` ([`src/graph_cache.h`](src/graph_cache.h)) and the shared scratch pool ([`src/scratch_pool.h`](src/scratch_pool.h)) where applicable.
- **Adding a model or export.** Follow the checklist in [docs/adding-a-model.md](docs/adding-a-model.md) so the family registry (`src/model_family.c`), adapter, chat parser, tokenizer, provider policy, memory planner, and tests stay in sync. Verify with `make model-family-test`.
- **Correctness first.** Preserve exact token and state semantics, including rollback, prefix reuse, parking, and token-plus-history PLE lookup. Do not generalize parity or performance claims beyond the tested model, quantization, and hardware.
- **Options.** Name every new command-line option in the tool's `--help` and its guide. `make options-doc-test` fails otherwise.
- **Docs.** Update the guide in the same change as the behavior, and keep each fact in one place:
  - Model families: `src/model_family.c` and [`docs/data/families.toml`](docs/data/families.toml). Headline speeds: [`docs/data/speed.toml`](docs/data/speed.toml). After changing either, run `python3.15 tools/docs_tables.py` to rewrite the tables in the README, AGENTS.md and docs/runtime.md.
  - Open work: [Next](docs/current-status.md#next).
  - What was tried, kept or dropped: [docs/experiments.md](docs/experiments.md).
  - Dated reports that nobody needs in order to use or change the engine: [docs/archive](docs/archive/README.md). Move the file, fix its links and list it there.
  - List new guides in [docs/README.md](docs/README.md).
  - Link merge commits instead of pull requests. Pull request numbers started again at 1 when the repository became public.

## Benchmarks

Before claiming a speedup or changing kernel defaults, follow [docs/benchmarks.md](docs/benchmarks.md):

- Pin model and reference revisions, inputs, prefill/decode settings, and precision/drafting options.
- Alternate fresh processes and verify identical output token IDs (unless intentionally changing numerical behavior, in which case quantify quality impact separately).
- Record timing boundaries, peak memory, thermal state, memory pressure, and swap activity.

For [Lean proof tasks](docs/evaluation.md#lean-proof-tasks), `make lean-bench-test`
runs the model-free fixtures included in `portable-test`. Actual grading needs
the pinned Lean and Mathlib versions. Keep setup and sandboxed grading outside
the GPU window. To [compare server defaults](docs/evaluation.md#compare-launch-profiles),
omit client reasoning controls and report first-pass results separately from
retry totals. Keep raw prompts, replies and local checkouts out of the PR.

## Submitting Changes

- Work on a focused branch from `main` and keep pull requests small and easy to review.
- Do not commit model weights, audio/image fixtures without redistribution rights, bulky traces, credentials, local `.claude/` files, or machine-specific paths (like `/Users/<name>/...`).
- Include in your PR description:
  - What changed and why.
  - Exact verification commands run and their outcomes.
  - Any Metal, GPU, model-dependent, or benchmark checks you could not run in your environment.
- Do not bundle unrelated refactors, formatting churn, or GitHub Actions workflows into a feature PR.

## Reporting Bugs

Open an issue describing:

- Mac chip, unified memory, macOS version, and Quench version or commit SHA.
- Exact command line, model family and quantization, and whether Metal validation was enabled (`--metallib` or `metal41` if applicable).
- Relevant log output (with API keys, local paths, and personal tokens removed).

Report security problems privately, as [SECURITY.md](SECURITY.md) describes, not in a public issue.

## License

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE). If you adapt or add third-party code or model terms, update [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
