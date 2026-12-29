# Test Quench on another Mac

An [M1 Max report](https://github.com/DeeStiz/quench/issues/51#issuecomment-8015445618) found Qwen4 incorrect at five rows and nonfinite at nine on 0.3.0. On 0.3.3 and [0.3.4](https://github.com/DeeStiz/quench/issues/51#issuecomment-8040868788) an M1 Max with macOS 27 gives the right output at every prompt chunk tested (4, 5, 9, 512 and 2,048). The reports are from Macs with [32](https://github.com/DeeStiz/quench/issues/51#issuecomment-8033104159) and [24](https://github.com/DeeStiz/quench/issues/51#issuecomment-8034105494) GPU cores, and [both](https://github.com/DeeStiz/quench/issues/51#issuecomment-8041412159) have run 0.3.4. [Both](https://github.com/DeeStiz/quench/issues/51#issuecomment-8052262874) have run 0.3.5, which has new attention kernels. Other M1 chips are untested. Please include [`quench check --kernels`](hardware.md#check-metal-kernels) results with new reports. M1 to M4 have everything it needs [on paper](hardware.md), and M6 should work too, but support remains unverified. If you have one of these Macs, a test takes about 15 minutes. Every run so far was also on macOS 27, so a report from macOS 26 helps whatever the chip.

You need macOS 26.2 or newer and at least 8 GB of memory.

## Retest a known failure

With version 0.3.5 or later, stop Quench and other GPU work. Run [model-free qualification](hardware.md#check-metal-kernels) and [the diagnostic](commands.md#diagnose-a-model) with the same checkpoint. Review both reports and attach them to the issue even if the command exits with an error.

```sh
quench qualify --report > tiles.json
quench diagnose "$MODEL" --report > quench-report.json
```

For issue #51 compare the 512-token, chunk-4 result to the previous correct run. Check chunks 5, 9 and 512 separately. Avoid comparing the speed of incorrect outputs.

With a Qwen4 model there is one more result to send. Run `quench-server "$MODEL" --explain` and wait until it serves. The first start measures for up to a few minutes. Then copy the line that says which prompts go four rows at a time, or that every length uses wide steps, and stop it with Control-C.

To compare reply speed with and without drafts on Qwen4, run `quench-generate` once as it is and once with `--mtp 0`, with 128 tokens or more. Leave out `--mtp 2`: it checks drafts one at a time and is slower than no drafts.

## Run the test

**1. Install Quench** (the latest release, 0.3.6 or newer for all commands below), or build it from source. The [README](../README.md) has the commands. If you build it, write `build/quench` for `quench` below.

**2. Get a model** that fits your Mac. If `quench list` shows it, you have it already. Otherwise download it:

| Memory | First | Then, if you have time |
| --- | --- | --- |
| 8 GB | `mlx-community/Qwen3.5-0.8B-4bit` (0.6 GB) | `LiquidAI/LFM3-VL-2B-MLX-4bit` (1.6 GB) |
| 16 GB | `mlx-community/Qwen3.5-4B-4bit` (3 GB) | `mlx-community/gemma-4-12B-it-4bit` (7 GB) |
| 24 GB | `mlx-community/Qwen3.5-4B-4bit` (3 GB) | `mlx-community/gemma-4-12B-it-4bit` (7 GB) |
| 32 GB or more | `mlx-community/Qwen3.5-4B-4bit` (3 GB) | `mlx-community/gemma-4-26b-a4b-it-4bit` (15 GB) |

```sh
hf download mlx-community/Qwen3.5-4B-4bit --local-dir ~/.quench/models/Qwen3.5-4B-4bit
```

`hf` comes from `brew install hf`. To try a different model, run `quench check MODEL` to see whether it fits.

**3. Measure it.** Plug the Mac in and close other apps first.

```sh
quench bench Qwen3.5-4B-4bit
```

This takes about two minutes. A slower Mac skips the longest prompts in that time; `--minutes 10` includes them.

**4. With a Qwen3.5 model, measure it once more** with the GPU code that reads many tokens at once. It is faster since 0.3.6:

```sh
QUENCH_QWEN35_PREFILL=matrix quench bench Qwen3.5-4B-4bit
```

Quench reads Qwen3.5 prompts with simpler code on M1 to M4. The two reports show which is faster on your chip. If it is the second, please say so in the issue.

**5. With 48 GB or more**, you can also run `quench bench` on a [Qwen4 model](../README.md), then `quench tune --refresh`, which picks the fastest GPU code for it.

## Send the result

Paste each report whole in a comment on [issue #51](https://github.com/DeeStiz/quench/issues/51). A report has no user name, computer name, serial number or file path in it, and Quench sends nothing by itself.

If something failed, add the command and everything it printed. A row that says `wrong from token N`, or an error that names a kernel, helps as much as a good result. If the error mentions `Impacting Interactivity` or `GPU Timeout`, macOS stopped a long piece of GPU work. Add `--chunk 256` to make the pieces shorter, and send that report too.

## More checks, from source

With Python 3.15, NumPy and MLX installed, two test suites cover more of the code. The second needs an idle GPU.

```sh
make portable-test
make stage-test
```

## When a chip counts as supported

A row in the [hardware table](hardware.md) stays "unverified" until all of this has run on that chip:

1. `make portable-test` and `make stage-test` pass.
2. `quench bench` gives the expected output on models of about 4B, 8B and 27B, on Macs with 16, 24 and 32 GB, with BF16 and quantized (`nvfp4`/`q8`/`k8v4`) context where the model supports them. The thermal state stays below serious.
3. `build/plan_probe` confirms the share of memory that Metal allows the GPU and the largest buffer, which the [planner](memory-planning.md) assumes for a Mac it has not measured.
