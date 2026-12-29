# Qwen4 tuning

Use the [diagnostic report](commands.md#diagnose-a-model) to compare fixed prompt chunks with plain decoding. Server tuning also checks memory and latency for [combined plans](optimization-policy.md#local-calibration).

Build with `make all build/stages.metallib`. Keep the executables and shader library together. Follow the [GPU procedure](../AGENTS.md) before running calibration or inference on a shared Mac. Hardware inspection and profile display do not submit benchmarks.

```sh
build/quench hardware
build/quench tune --show
build/quench tune --explain --model "$MODEL" --kv-cache nvfp4
```

All text families participate in [local plan selection](optimization-policy.md#local-calibration). On a cache miss, an eligible server open can spend up to 30 seconds comparing plans in addition to the Qwen4-specific work below.

The first Qwen4 generator or server run measures GPU kernels. With automatic settings on a Mac with [tuned defaults](hardware.md#what-depends-on-the-chip), the server also runs a short prefill comparison before opening an uncached model if capacity is at least 2,100, the stock shader library and generator are available, and the chunk size and picked parts are unpinned. The generator can use a cached model profile without launching child processes. To prepare profiles before serving, run these commands separately on an idle GPU.

```sh
build/quench tune --refresh
build/quench tune --model "$MODEL"
build/quench tune --deep --model "$MODEL" --kv-cache nvfp4 --dflash "$DRAFT"
```

The first command reruns kernel timing. The second replaces the model profile for the selected KV format with a quick prefill profile. Deep tuning reruns kernel timing, repeats prefill trials and tests MTP. Supply a compatible DFlash2 directory to test its verification policy too. Run the deep command last to keep its draft results. The server never searches for, downloads or enables a drafter on its own.

## Reading the result

```text
Already tuned for this Mac (Dec 23, 13:11). 22 of 23 settings match the defaults.
Run quench tune --refresh to measure again.
```

`quench tune` measures once for each build of Quench and macOS version, and after that it shows the saved result. Most settings usually match the defaults. One that differs beat the default by more than 3% in that run, which can be timing noise, so it does not promise faster replies. Four runs in a row on one M5 Max matched 21, 22, 22 and 23 settings.

`--explain` lists every setting and marks the ones that differ. With `--model`, the result also covers that checkpoint's prompt and drafting trials. `--json` prints the profile itself, for scripts. It works with every other option.

## Controls

The `--optimize` option below sets a tuning objective. Use the separate
[`quench optimize MODEL --workload` command](commands.md#plan-for-a-workload)
to plan a server or select a reasoning profile.

The [automatic policy](optimization-policy.md#automatic-qwen4-selection) applies at model open even with `--no-autotune`. Use `--explain` to see the Qwen4 verifier and its selection reason or the other adapter’s defaults. Changing the verifier override or policy version separates saved model profiles. Device kernel calibration remains reusable.

Both executables accept `--explain` to print the applied configuration on stderr. Generator JSON stays on stdout. `--no-autotune` skips calibration and profile use. Explicit `--chunk`, generator `--mtp`, `--dflash-max-rows` and server `--park-gib` take precedence for their respective settings. The tuner preserves explicit context capacity, precision, model selection, sampling options and copy settings.

| Option | Prefill trial objective |
| --- | --- |
| `--optimize auto` (default) | First ID plus decode wall time |
| `--optimize latency` | Time to first ID |
| `--optimize throughput` | Decode wall time for a fixed output count |
| `--optimize memory` | Scratch bytes |

For Qwen4 the first three apply calibrated chunks only through 4,096 prompt IDs. Memory mode uses the smaller allocation across lengths. The server caps the default parked conversation budget at one sixth of physical memory, or one thirty-second in memory mode. This does not increase the normal budget or guarantee the checkpoint fits.

The Qwen4 parking budget counts identical full prefix pages once across
parked conversations. The actual process peak can include a temporary exchange,
allocator overhead and the live device cache. Sharing does not raise the model
context limit. See [parking measurements](archive/qwen4-sparse-trials.md).

## Context capacity

At startup the server sizes each registered model independently. Qwen4 with NVFP4 KV gets 131,072 positions when the GPU is Apple family 10 (M5) or newer, where that default was measured ([hardware support](hardware.md#what-depends-on-the-chip)), with unified memory, at least 48 GiB physical RAM and a recommended working set of at least 36 GiB. The combined on-disk weight sizes (safetensors or GGUF) of the target and any configured drafter must leave at least 12 GiB of physical RAM and 3 GiB of the recommended working set. This is a conservative eligibility rule, not a measurement of free memory. It uses the same checks for base, Pro, Max and Ultra.

The rule is `qd_plan_default_capacity` in [`src/model_plan.c`](../src/model_plan.c), shared with `quench check`. The server also [plans the model's memory](server.md#memory-planning) at the chosen capacity. The plan never lowers a default: when it does not fit, the server warns and names the capacity that would.

Other configurations, unknown sizes, `--optimize memory` and `--no-autotune` keep each family's default (65,536 positions, or 32,768 for Qwen4-Exp and the families on the shared decoder). An explicit `--capacity N` applies to all models, up to [each model's maximum](memory-planning.md#longest-context), and `--capacity max` gives each the most that fits. An alternate that allows less than N opens at its own limit. A [named override](server.md#per-model-cache-settings) takes precedence over the global value for that model. Clients can also inspect `quench.recommended_context` in `/v1/models` and resize a model via [`POST /v1/models/load`](server-api.md#selecting-a-model) (unless pinned by `--kv-profile`). `quench tune --kv-cache` accepts `bf16`, `nvfp4`, `q8` or `k8v4` where supported. Read `context_length` from `/v1/models` for each entry. Check the [OpenCode sync instructions](server-lanes.md#image-input) after changing capacity.

For a dedicated test use an exclusive GPU window with a server on port 18296, the target as its first model, NVFP4 KV, DFlash2, reuse enabled and no capacity override. Build `build/chat_cli` too. Run `python3.15 tests/context_http_test.py "$MODEL"` with an absolute checkpoint path. The test requires the exact token counts, three retrieved words, full cached retries, rejection of an oversized request and continued health.

## How choices are made

* The Metal device reports its architecture, registry ID, memory limits, unified memory and whether it is Apple family 10 or newer (the `apple10` field). A new base, Pro, Max or Ultra gets its own measurements, and so do M1 to M4. `build/quench hardware` also prints the engine's [verdict on this GPU](hardware.md#the-verdict) as `support`, which is not part of the profile key. Quench uses the default Metal device as a whole and assumes no particular die count or bandwidth multiplier. The engine still requires its supported Metal features.
* Profiles in `~/.quench/tuning` use the device record, OS, policy version and shader library digest. Model identity adds the resolved directory, configuration digest, shard and index names, sizes and modification times, and KV format. The drafter has its own identity check. Profiles contain measurements and decisions. No user conversation is used. A missing or invalid device profile triggers calibration on use. Failed calibration leaves built-in choices available.
* The GPU sweep rotates projection weights, compares output bytes and takes median GPU times after warmup (five samples or fifteen for deep). It tests three Q8 projection shapes at one to four rows, shared expert GLU at one to eight rows and sparse block selection at three context sizes. A challenger must improve by over 3%. Serious thermal pressure prevents saving a GPU sweep.
* Prefill probes use fresh processes with 2,048, 1,024 and 512 row limits, requiring matching generated IDs. Quick uses 2,052 input and 16 output IDs. Deep uses 3,076 and 64, repeated three times. Deep tests MTP depths 2, 1 and 3 and optionally DFlash2 caps 4, 6 and 8 against 128 plain greedy IDs each for code and reasoning. It also tests greedy confidence-based verification costs for a qualifying cap. Only matching candidates can replace defaults. When none qualify the existing path stays in effect. These checks cannot establish equivalence for arbitrary prompts or sampling.

Run `make tuning-test` for policy and cache validation. In an exclusive window run `python3.15 tests/tuning_gpu_test.py "$MODEL" "$DRAFT"` for cache recovery, opt-out and manual settings.

## Interpreting profiles across builds

The [December 12 sweep](#m5-max-validation-december-12-2026) predates the [verification fixes](archive/qwen4-verification.md). After those changes the [BF16 retune](archive/engine-audit.md#draft-methods) reproduced plain IDs at four, six and eight rows. Eight missed the 3% step over six. The [audited BF16 configuration](archive/engine-audit.md#local-service) pins 2,048-row chunks and 131,072 positions for the primary; its six-row ceiling is a calibration result. The [Gemma server check](google-models.md#live-service-check) changed the shader digest and required fresh deep tuning to recover that ceiling. Check the active model again after retuning.

## M5 Max validation, December 12, 2026

On the 48 GiB M5 Max the kernel command took 176 ms fresh and 24 ms for cached explanation, including process startup. Deep calibration with the installed Qwen4-35B-A3B-abliterated-oQ4-mtp and Qwen4-35B-A3B-Dflash2 under NVFP4 KV took 42.28 s. These times exclude normal server startup. The final profile kept 2,048 rows for auto, 512 for memory, MTP depth 2 and a DFlash2 cap of 4 with cost 0.082.

Median decode tokens/s for three fresh processes per cell, alternating order with `--no-autotune`, 128 output IDs, the code, reason and copy fixtures in `tools/adapter_bench.py`, and copy gram 8 for drafting. Each pair shows built-in → deep profile. Decode excludes setup and prefill.

| Fixture (prompt IDs) | Plain | MTP | DFlash2 |
| --- | ---: | ---: | ---: |
| Code (38) | 130.2 → 129.5 | 224.2 → 223.6 | 294.4 → 250.7 |
| Reason (42) | 129.8 → 129.9 | 229.3 → 229.2 | 320.6 → 244.7 |
| Copy (3,620) | 121.5 → 121.2 | 400.8 → 453.7 | 431.3 → 422.7 |

All 27 tuned outputs matched plain IDs. Built-in DFlash2 differed on all six code and reasoning runs. The deep sweep rejected caps 6 and 8 on these fixtures. The copy MTP increase did not repeat consistently across sweeps. Thermal state moved from nominal to fair, swap used started and ended at 17,790 MiB, peak reported process bytes reached 1,492,169,064 and scratch reached 781,467,648 bytes. Process memory excludes part of the mapped model footprint. These timings do not establish a general throughput gain.

Four concurrent clients matched four solo responses with reuse disabled. Interleaving generation via conversation continuation changed three responses in an earlier experiment, so only HTTP handling overlaps. Device-key tests simulate future chip names, including Ultra. Physical performance evidence is limited to this Mac.

## Context checks on December 12, 2026

On the 48 GiB M5 Max, the installed Qwen4-35B-A3B-abliterated-oQ4-mtp with NVFP4 KV and Qwen4-35B-A3B-Dflash2 (four rows) selected 131,072 positions. The final HTTP run retrieved three distinct words in order from each of two synthetic prompts. The 130,944 and 114,688 token requests had zero cached tokens and took 29.58 and 26.05 seconds end to end, respectively. Full retries returned identical text in 0.06 and 0.09 seconds. One answer used Markdown emphasis. An oversized request returned HTTP 400 and health stayed OK.

All 19 pressure samples were normal in the final run. System swap used went from 16,296.75 to 16,208.75 MiB. An earlier run under heavier load reached warning pressure and added about 1.3 GiB of swap. Large parked conversations compete for memory. Use `--capacity 65536` or reduce `--park-gib` on constrained hosts. A separate stream test at the explicit 131,200 ceiling replayed 129 IDs exactly after a duplicated 131,072-ID prompt. This tests capacity and state reuse, not general long-context reasoning.
