# Experts on the SSD

Quench can run MoE models that are larger than the Mac's memory. It keeps some of the model's experts in memory and reads the others from the SSD when a token needs them. The replies are the same as with everything in memory.

It is measured end-to-end on every kind of [NemoChonk file](nemochonk.md) (converted, MLX and GGUF), and wired through the shared mapper [`src/moe_experts.c`](../src/moe_experts.c) for seven more MoE families (`QD_CAP_SSD_EXPERTS`): Nemotron-H MoE, Qwen3.5 MoE / Qwen3-Next, Qwen3 MoE, GLM-4.7-Flash, GPT-OSS, Mistral Small 4 and Qwen4-Exp (excluding EXL3 MoE exports). Dense models and the remaining families keep all their weights in memory.

## Use it

Nothing to set. When a supported MoE model does not fit, `quench serve`, `quench run` and `quench-server` work out how much memory is left beside the rest of the model and give it to the experts. A model that fits runs as before. See the plan first:

```sh
quench check MODEL
```

```
  Metal memory: 32.76 GiB (weights 4.21, of which copies 4.21; drafts 0.00; state 0.25; KV 0.56; scratch 0.47)
  Experts: 27.27 of 44.62 GiB in memory, included above; the others are read from the
  SSD when they are needed
```

`--expert-memory GIB` sets the amount yourself, for example to leave room for other apps. `--expert-memory all` turns this off. Name a model to set it for that one only: `--expert-memory NAME=20`. The least it takes is one layer's experts, 1.6 GiB for the oQ4e file.

After each reply that needed the SSD, the server's log says how many experts were read and how long the GPU waited:

```
experts read from the SSD: 525 of 3119 for the prompt (waited 0.20 s), 365 of 33320 for the reply (0.21 s)
```

## What to expect

A reply uses mostly the same few experts, so it soon finds nearly all of them in memory. A long prompt uses half to three quarters of all experts in every 2,048 tokens, so its speed depends on the SSD. [Measurements](experiments.md#december-25-2026-experts-on-the-ssd) are from a 48 GiB M5 Max, whose SSD reads about 8 GB/s. No other Mac has been timed. An SSD half as fast makes the waits twice as long.

For a model that fits the hardware limits, 0.5.0 reports "tight" when
the expert budget is less than half the total expert bytes. A GGUF
can mix matrix sizes. Padding then leaves room for fewer experts than
the byte ratio suggests. The [mixed GGUF trial](performance-trials.md#packing-mixed-gguf-experts)
compares actual slot counts and SSD waits across budgets.

Reading does not wear out an SSD. Quench writes nothing.

## How it works

- **Packed GGUF experts.** The [NemoChonk Nano](nemochonk.md) IQ2_S file uses different formats across layers. Quench reserves a slot large enough for the largest up and down matrices and reads each matrix at its packed size. The slot padding counts toward `--expert-memory`. For this file 8 GiB holds 3,177 of 14,336 experts.
- **Choosing what stays** ([`src/expert_store.c`](../src/expert_store.c)). Several layers share one pool of memory, and the expert that has gone unused the longest makes room. A long prompt would push out everything that replies use, so what a prompt brings in is replaced first. [Counting uses instead](experiments.md#which-experts-to-keep-in-memory) was no better.
- **Working while it reads.** NemoChonk picks a layer's experts before that layer's attention, so the GPU runs attention while the CPU reads what is missing. The other seven MoE families split routing, CPU expert loading (`qd_moe_load_step` / `qd_moe_load_chunk`) and expert execution around `qd_expert_store_ahead`. During a long prompt, Quench also starts on the experts that the next layer needed for the previous chunk, up to what the SSD can read before the real choice is known.
- **Reading.** Eight threads read whole pages of the model file past macOS's file cache (`F_NOCACHE`), straight from the SSD. Otherwise macOS would keep a second copy of the experts and take the memory away again. Metal's own file reading (`MTLIOCommandQueue`) is as fast, but [fills that cache](experiments.md#ways-to-read-the-ssd).
- **No GPU waits for a file.** The CPU submits a layer's experts only when they are in memory, because macOS 27 stops GPU work that waits longer than 5 seconds.
- **When a read fails**, the request ends with an error. The next one tries again.

[`src/nemochonk_experts.c`](../src/nemochonk_experts.c) maps NemoChonk's expert locations and [`src/moe_experts.c`](../src/moe_experts.c) maps MLX, MXFP4 and GGML expert banks for the other seven MoE families; each [memory planner](memory-planning.md) uses the same map.

## Tests

| Command | What it checks |
| --- | --- |
| `make expert-store-test` | The pools, reading and read-ahead on small files, without a model. Damaged files and wrong expert numbers too |
| `make moe-experts-test` | Shared 2- and 3-matrix expert bank mapping, slot remapping and planning across the non-NemoChonk MoE adapters (portable) |
| `make nemochonk-ssd-test` | GPU, exclusive window. Every reply, its final scores and its drafts are the same with all, 22 and 8 GiB of experts |
| `make ssd-read-tool` | Builds `build/ssd_read_bench FILE`, which times Apple's ways to read a file |

To compare read-ahead policies, save the original `build/stream_cli` before
rebuilding. Pass `--baseline-stream PATH` to `tests/nemochonk_ssd_test.py`
in an exclusive benchmark window. It runs both drivers in both orders at
each SSD budget, comparing IDs, final logits, reuse and accepted drafts
against the first run. Keep `0` first in `--gib` for an all-resident control.
See the [recurring expert trial](experiments.md#recurring-experts-first).
