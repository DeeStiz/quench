# Quench

Quench runs local models on Apple Silicon. C handles inference and serving, Objective-C bridges Apple frameworks, and Metal runs the GPU kernels. Python is used for tests and tooling.

| Task | Entry point | Scope |
| --- | --- | --- |
| Stream chat, reasoning and tool calls | [`build/quench-server`](docs/server.md) | Qwen4, Inkling-2-Loop and Nemotron-H. Qwen3.5 supports text chat with [packed Q4 and Q8 weights](docs/adapter-qualification.md#packed-qwen35-matrices), without tools. One active model and one request at a time. |
| Generate greedy token IDs | [`build/quench-generate`](docs/fixed-token-generation.md) | All four chat adapters. Drafting and cache options depend on the adapter. |
| Inspect local shards | `build/quench inspect CHECKPOINT` | Check the index, headers and byte ranges without running inference. |
| Work on ACE-Music | [`build/quench-music`](docs/ace-music.md), [`build/quench-dit`](docs/ace-dit.md), [`build/quench-decode`](docs/audio.md) | Experimental CLI. Add `--fast-decoder` for [mixed-precision audio](docs/adapter-qualification.md#mixed-precision-audio). Decoding a saved 12-second latent took 1.73 seconds median. |

The main performance target is Qwen4-35B-A3B oQ4 on a 48 GiB M5 Max. The [65,536-token tool test](docs/adapter-qualification.md#cold-tool-retrieval) returned the correct call on all eight requests. With DFlash2 and NVFP4 KV the first tool fragment arrived in 14.003 and 15.533 seconds cold, 0.156 and 0.164 seconds on exact retries. [Two later pairs](docs/adapter-qualification.md#qwen4-intermediate-prefill-chunks) took 14.512 and 14.117 seconds cold, 0.165 and 0.155 on retry. Full replay matched all 129 outputs on a 131,072-ID prompt. The cold target is 12 seconds. See [current status](docs/current-status.md) for the tested settings, other workloads and remaining work.

## Build and run

Use Apple Clang with C23, the Metal 4 compiler, Make, pkg-config and Jansson (Homebrew `pkgconf` and `jansson`). From the repository root, build the executables **and** the shader library. The `all` target alone builds the six executables.

```sh
make all build/stages.metallib
MODEL="$HOME/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"
build/quench inspect "$MODEL"
make portable-test
```

Use a local checkpoint directory. The server and generator also resolve names in `~/.quench/models` (overridable with `QUENCH_MODELS`). On the configured Mac this directory links to `~/models`.

If the login service is running, check it with `curl -fsS http://127.0.0.1:8090/v1/models`. For standalone use choose **one** command below on a free GPU. On the shared Mac follow the [working guide](AGENTS.md) for approval and isolation first.

```sh
build/quench-server "$MODEL" --port 8090
# Or run a single fixed-token request
build/quench-generate "$MODEL" --ids 279 6511 314 6124 --tokens 6
```

### Incremental builds and test routing

Make shares the engine objects across the server, generator, streaming CLI and
stage library. Clang and Metal record their header dependencies in `build/`.
Use a fresh build directory after changing the SDK or compiler flags.

`make portable-test` runs the C bit operations and loop checks, inspector tests,
timing-client tests and accuracy tooling tests. It requires Jansson, Python 3.15
and NumPy. `make test` alone omits the loop and accuracy checks. The optional `chat-test` and `tokenizer-test` also need tiktoken and
the Qwen4 tokenizer files in `MODEL`.

Hosts with `~/.config/build-router/quench` opt into `quench-build`. Other hosts
use local Make rules. On the configured Mac, run Make directly from the project
root. Portable checks run on Linux. Local binaries, shader compilation,
model-dependent checks and GPU work stay on the Mac. Mixed requests run
portable checks first and stop on failure. Remote test artifacts are ephemeral.
Request a binary target explicitly when you need the executable here.
The [module fragments](mk/) add binaries, objects, shaders and test goals.
[`mk/cpu-goals`](mk/cpu-goals) lists additional local CPU checks for the router.
Some need checkpoint headers, tokenizers or an upstream reference checkout.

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
| [ACE-Music](docs/ace-music.md), [flow and timeline](docs/ace-flow.md), [DiT](docs/ace-dit.md), [decoder](docs/audio.md) | Pipeline, stage sessions, synthetic comparisons and real checkpoint validation |
| [Runtime design](docs/runtime.md), [Qwen4 adapter](docs/qwen4.md) | Hardware scope, memory planning, the Qwen4 architecture |

The other reports in `docs/` record individual experiments and stage gates as they were decided.

## Remaining work

- Measure the cold 64K tool workload at matched cache precision under controlled thermals and swap. Keep first-ID timing separate from the first correct tool fragment.
- Compare [ACE on real weights](docs/ace-music.md#validation-levels) against an independent upstream run and assess quality across longer songs.
- Longer-term [runtime plans](docs/runtime.md) include Hub inspection, an importer and quantizer, and validation across Mac sizes. The [oQ6 estimates](docs/qwen4.md#what-oq6-could-fit-on-48-gib) are still sizing work.

## Naming and release

Quench is named for the fast cooling step that hardens metal. The repository, `DeeStiz/quench`, is private. A public release needs:
- a software license;
- recorded dependency and model provenance;
- reproducible benchmark fixtures with redistribution rights;
- the tested combinations of checkpoint, quantization and hardware.

Changing the repository's visibility is a separate decision.
