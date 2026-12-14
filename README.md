# Quench

Quench runs local models on Apple Silicon. C handles inference and serving, Objective-C bridges Apple frameworks, and Metal runs the GPU kernels. Python is used for tests and tooling.

| Task | Entry point | Scope |
| --- | --- | --- |
| Stream chat, reasoning and tool calls, [read images on Qwen4 and Qwen3.5](docs/server.md#image-input) | [`build/quench-server`](docs/server.md) | Qwen4, Inkling-2-Loop and Nemotron-H. Qwen3.5 supports chat with [packed Q4 and Q8 weights](docs/adapter-qualification.md#packed-qwen35-matrices), without tools. One active model at a time. [Select it before chatting](docs/server.md#selecting-a-model) or in the chat request. |
| Generate greedy token IDs | [`build/quench-generate`](docs/fixed-token-generation.md) | All four chat adapters. Drafting and cache options depend on the adapter. |
| Inspect hardware and tune Qwen4 | [`build/quench hardware` and `build/quench tune`](docs/tuning.md) | Local GPU measurements, cached model profiles and manual overrides. |
| Inspect local shards | `build/quench inspect CHECKPOINT` | Check the index, headers and byte ranges without running inference. |
| Work on ACE-Music | [`build/quench-music`](docs/ace-music.md), [`build/quench-dit`](docs/ace-dit.md), [`build/quench-decode`](docs/audio.md) | Experimental CLI. Two independent options change the audio. `--fast-dit` speeds up latent generation and `--fast-decoder` speeds up reconstruction. See [timings and sample differences](docs/adapter-qualification.md#full-music-pipeline). |

Qwen4 [shares cache pages between parked conversations](docs/qwen4-sparse-trials.md#production-qwen4-parking).
On a 48 GiB M5 Max with NVFP4 KV and DFlash2, a 16,384-token common prefix
saved 330 MiB across four parked continuations and 770 MiB across eight parked
branches. All generated IDs matched. In a [separate BF16 test](docs/engine-audit.md#keeping-untouched-pages-in-place), delaying copies of untouched pages reduced the median wait for a short reply after a long prompt from 406 to 77 ms. The server generates one answer at a time.

On the 48 GiB M5 Max, the [matched 65,536-token test](docs/engine-audit.md#final-build) measured median time to the first correct tool fragment at 11.457 s on Quench and 12.759 s on oMLX 0.8.6rc2. Both used BF16 KV on Qwen4 with DFlash2. The [local service](docs/server.md#local-service) caps DFlash2 verification at six target rows. It preserves omitted tool parameter descriptions. Its 131,072 positions include the reply.

## Build and run

Use Apple Clang with C23, the Metal 4 compiler, Make, pkg-config and Jansson (Homebrew `pkgconf` and `jansson`). From the repository root, build the executables **and** the shader library. The `all` target alone builds the executables including the tuning helper.

```sh
make all build/stages.metallib
MODEL="$HOME/.quench/models/Qwen4-35B-A3B-abliterated-oQ4-mtp"
build/quench inspect "$MODEL"
make portable-test
```

The default shader library uses Metal Shading Language 4.0 for macOS 26.2
and newer. With a Metal 4.1 compiler, `make build/metal41/stages.metallib`
builds a separate library for macOS 27 and newer. Pass
`--metallib build/metal41/stages.metallib` to the generator or server to
compare it. Run `make metal41-test` in an exclusive GPU window for the same
kernel checks as `make stage-test`. Both builds use the same math flags.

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
before using `quench-build gpu`, `benchmark` or `restart`. For `stage-test`,
set `PYTHON` to a Python 3.15 environment with MLX and NumPy installed.

## Documents

| Document | Covers |
| --- | --- |
| [Current status](docs/current-status.md) | What runs, how correctness is checked, measured performance, next steps |
| [Engine audit](docs/engine-audit.md) | Matched tool latency, model switching, precision and verifier checks, tested builds |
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

- Use the [per-dispatch profile](docs/engine-audit.md#prefill-profile) to test large matrix products and routed experts. Recheck the full tool request and copy throughput after any change.
- Compare [ACE on real weights](docs/ace-music.md#validation-levels) against an independent upstream run and assess quality across longer songs.
- Longer-term [runtime plans](docs/runtime.md) include Hub inspection, an importer and quantizer, and validation across Mac sizes. The [oQ6 estimates](docs/qwen4.md#what-oq6-could-fit-on-48-gib) are still sizing work.

## Naming and release

Quench is named for the fast cooling step that hardens metal. The repository, `DeeStiz/quench`, is private. A public release needs:
- a software license;
- recorded dependency and model provenance;
- reproducible benchmark fixtures with redistribution rights;
- the tested combinations of checkpoint, quantization and hardware.

Changing the repository's visibility is a separate decision.
