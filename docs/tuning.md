# Qwen4 tuning

Build with `make all build/stages.metallib`. Keep the executables and shader library together. Follow the [GPU procedure](../AGENTS.md) before running calibration or inference on a shared Mac. Hardware inspection and profile display do not submit benchmarks.

```sh
build/quench hardware
build/quench tune --show
build/quench tune --explain --model "$MODEL" --kv-cache nvfp4
```

The first Qwen4 generator or server run measures GPU kernels. The server also runs a short prefill comparison before opening an uncached model if capacity is at least 2,100, the stock shader library and generator are available, and the chunk size and picked parts are unpinned. The generator can use a cached model profile without launching child processes. To prepare profiles before serving, run these commands separately on an idle GPU.

```sh
build/quench tune --refresh
build/quench tune --model "$MODEL"
build/quench tune --deep --model "$MODEL" --kv-cache nvfp4 --dflash "$DRAFT"
```

The first command reruns kernel timing. The second replaces the model profile for the selected KV format with a quick prefill profile. Deep tuning reruns kernel timing, repeats prefill trials and tests MTP. Supply a compatible DFlash2 directory to test its verification policy too. Run the deep command last to keep its draft results. The server never searches for, downloads or enables a drafter on its own.

## Controls

Both executables accept `--explain` to print the applied configuration on stderr. Generator JSON stays on stdout. `--no-autotune` skips calibration and profile use. Explicit `--chunk`, generator `--mtp`, `--dflash-max-rows` and server `--park-gib` take precedence for their respective settings. The tuner preserves context capacity, precision, model selection, sampling options and copy settings.

| Option | Prefill trial objective |
| --- | --- |
| `--optimize auto` (default) | First ID plus decode wall time |
| `--optimize latency` | Time to first ID |
| `--optimize throughput` | Decode wall time for a fixed output count |
| `--optimize memory` | Scratch bytes |

The first three apply calibrated chunks only through 4,096 prompt IDs. Memory mode uses the smaller allocation across lengths. The server caps the default parked conversation budget at one sixth of physical memory, or one thirty-second in memory mode. This does not increase the normal budget or guarantee the checkpoint fits.

## How choices are made

* The Metal device reports its architecture, registry ID, memory limits, unified memory and Apple10 support. A new base, Pro, Max or Ultra gets its own measurements. Quench uses the default Metal device as a whole and assumes no particular die count or bandwidth multiplier. The engine still requires its supported Metal features.
* Profiles in `~/.quench/tuning` use the device record, OS, policy version and shader library digest. Model identity adds the resolved directory, configuration digest, shard and index names, sizes and modification times, and KV format. The drafter has its own identity check. Profiles contain measurements and decisions. No user conversation is used. A missing or invalid device profile triggers calibration on use. Failed calibration leaves built-in choices available.
* The GPU sweep rotates projection weights, compares output bytes and takes median GPU times after warmup (five samples or fifteen for deep). It tests three Q8 projection shapes at one to four rows, shared expert GLU at one to eight rows and sparse block selection at three context sizes. A challenger must improve by over 3%. Serious thermal pressure prevents saving a GPU sweep.
* Prefill probes use fresh processes with 2,048, 1,024 and 512 row limits, requiring matching generated IDs. Quick uses 2,052 input and 16 output IDs. Deep uses 3,076 and 64, repeated three times. Deep tests MTP depths 2, 1 and 3 and optionally DFlash2 caps 4, 6 and 8 against 128 plain greedy IDs each for code and reasoning. It also tests greedy confidence-based verification costs for a qualifying cap. Only matching candidates can replace defaults. When none qualify the existing path stays in effect. These checks cannot establish equivalence for arbitrary prompts or sampling.

Run `make tuning-test` for policy and cache validation. In an exclusive window run `python3.15 tests/tuning_gpu_test.py "$MODEL" "$DRAFT"` for cache recovery, opt-out and manual settings.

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
