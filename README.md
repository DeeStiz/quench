# Quench

Quench is a native LLM inference engine for Apple Silicon, written in C and Metal with no Python in the process. It runs **`TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ4-mtp`** on a **48 GiB M5 Max** and serves it as an OpenAI-compatible chat API. The user's coding tools (opencode, Codex, Claude Code) use it in place of oMLX.

- **`build/quench-server`** is the chat API. It has a C tokenizer and chat renderer that match the checkpoint's own, streams reasoning and text, and handles Qwen4 tool calls. Conversation state is reused across turns and kept in RAM while other conversations use the GPU. It runs as a login service. [Chat server](docs/server.md)
- **`build/quench-generate`** takes token IDs and returns token IDs, for testing and benchmarks. [Fixed-token generation](docs/fixed-token-generation.md)

On the test machine:

| | Result |
| --- | --- |
| Decoding, short prompts | 190–200 tokens/s |
| Decoding in a live opencode session, up to 51,000-token contexts | median 94 tokens/s (80–152) |
| Prefill, first token for a 4,100-token prompt | about 1.2 s |
| Prefill, first token for a 65,000-token prompt | 13.7 s |
| First token when continuing or returning to a conversation | median 0.21 s (continued) / 0.44 s (from RAM) |
| Peak footprint at 65,000 tokens | 5.4 GiB, against oMLX's 22.5 GiB |

The server samples with the request's settings, closes reasoning that loops, and handles one request at a time. [Current status and results](docs/current-status.md)

## Build and run

Build on macOS with Apple Clang, Make, pkg-config and Jansson (Homebrew `pkgconf` and `jansson`). Models live in `~/models`, and `~/.quench/models` links to it. Quench commands take either a model name from that folder or a path.

```sh
make
build/quench-server Qwen4-35B-A3B-abliterated-oQ4-mtp --port 8090
build/quench-generate Qwen4-35B-A3B-abliterated-oQ4-mtp --ids 279 6511 314 6124 --tokens 6
build/quench inspect ~/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp
make test PYTHON=python3.15
```

The inspector validates the checkpoint index, shard headers, tensor shapes and byte ranges, and reports payload bytes for each component.

### Incremental builds and test routing

Make shares the engine objects across the server, generator, streaming CLI and
stage library. Clang and Metal record their header dependencies in `build/`.
Use a fresh build directory after changing the SDK or compiler flags.

`make portable-test` runs the C bit operations and loop checks, inspector tests,
timing-client tests and accuracy tooling tests. It requires Jansson, Python
and NumPy. The optional `chat-test` and `tokenizer-test` also need tiktoken and
the Qwen4 tokenizer files in `MODEL`.

Hosts with `~/.config/build-router/quench` opt into `quench-build`. Other hosts
use local Make rules. On the configured Mac, run Make directly from the project
root. Portable checks run on Linux. Local binaries, shader compilation,
model-dependent checks and GPU work stay on the Mac. Mixed requests run
portable checks first and stop on failure. Remote test artifacts are ephemeral.
Request a binary target explicitly when you need the executable here.

Compiling a shader does not start an engine. Tests that execute Metal or
launch another engine need an isolated window. See the [working guide](AGENTS.md)
before using `quench-build gpu`, `benchmark` or `restart`.

## Documents

| Document | Covers |
| --- | --- |
| [Current status](docs/current-status.md) | What runs, how correctness is checked, measured performance, next steps |
| [DFlash2 performance](docs/dflash-performance.md) | Draft cache, sampled verification, profiling and the 64K tool test |
| [Chat server](docs/server.md) | Running the server, the API, prefix reuse and parking, client setup, tests |
| [Fixed-token generation](docs/fixed-token-generation.md) | `quench-generate` commands, correctness and accuracy checks |
| [Native engine](docs/native-engine.md) | Graph, loops, prefill and their measurements |
| [Baseline against oMLX](docs/baseline.md) | Matched comparisons with oMLX 0.8.6rc1 |
| [Benchmarks and acceptance](docs/benchmarks.md) | Benchmark protocol and acceptance criteria |
| [Runtime design](docs/runtime.md), [Qwen4 adapter](docs/qwen4.md) | Hardware scope, memory planning, the Qwen4 architecture |

The other reports in `docs/` record individual experiments and stage gates as they were decided.

## Roadmap

Phase 1 is a vertical Qwen4 prototype on the M5 Max. Phase 2 generalizes it.

0. **Baselines and fixtures.** Done. oMLX 0.8.6rc1 is pinned as the reference ([baseline](docs/baseline.md)).
1. **Checkpoint loader.** Done. C parses and binds the checkpoint, maps the weights and makes them resident.
2. **Kernel gate.** Run on December 7 ([report](docs/kernel-gate-run.md)). Later work compares whole requests instead ([baseline](docs/baseline.md)).
3. **Forward pass and speculative decoding.** Done. Prefill in chunks of up to 2,048 rows, sparse attention to position 65,536, and MTP at depths 1–3 with batched verification and copied drafts. With `--masked-attention` it matches the Python reference bit for bit, and its accuracy against oMLX is within oMLX's own variation.
4. **Tokenizer, parsers and sampling.** The tokenizer, chat protocol, tool-call parser and server are done. Sampling, including the creator-recommended defaults and `presence_penalty`, and optional strict-thinking EOS masking are open.
5. **Memory, I/O and caching.**
   - Done: bounded graph scratch, prefix reuse, conversation parking in RAM, and prefill save points.
   - Open: 4-bit KV and FP8 indexer caches, SSD KV spill, idle residency release, and the 6-bit (oQ6) checkpoint.
6. **Phase 2.** An architecture adapter validated with a second model, Hub inspection, an FP16/BF16 importer and quantizer, an M1–M4 fallback, and validation across Mac sizes.

## Naming and release

Quench is named for the fast cooling step that hardens metal. The repository, `DeeStiz/quench`, is private. A public release needs:
- a software license;
- recorded dependency and model provenance;
- reproducible benchmark fixtures with redistribution rights;
- the tested combinations of checkpoint, quantization and hardware.

Changing the repository's visibility is a separate decision.
