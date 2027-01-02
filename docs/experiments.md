# Experiment decisions

Use this page before repeating a trial. Each link gives the setup and the comparison that informed the decision. Open work is under [Next](current-status.md#next), with evidence for each speed idea in [speedup candidates](speedup-candidates.md). Older reports are in the [archive](archive/README.md). Unless a report names another Mac, measurements are from the 48 GiB M5 Max. Server options ([server guide](server.md)), [binary presets](fixed-token-generation.md#choosing-a-decoding-path) and [tuning results](tuning.md) can differ.

## 0.5.1 on an M1 Max

On January 2, 2027, [@gzorzi compared 0.5.0 with a 0.5.1 source build](https://github.com/DeeStiz/quench/issues/51#issuecomment-8312004132) on the [same M1 Max](#050-on-an-m1-max) (32 GPU cores, 64 GB, macOS 27.3.1). Only documentation and the release notes template [changed between the tested commit and the release](https://github.com/DeeStiz/quench/compare/d546ab6c0e55...v0.5.1). The test used `d546ab6c0e55` built with Xcode 27.3 and Metal Toolchain 27C47. It did not test the packaged binaries.

**Qwen3.5-4B-4bit** (`64ac27772a3f`) read prompts 3.94–4.22× as fast at the three lengths both builds reached. **Qwen4-35B-A3B-oQ4e-MTP** (`48030b15c0f5`) changed little. At 8,192 tokens, Qwen3.5 saved 30.45 seconds before the first token and Qwen4 saved 0.024 seconds. Reply rates stayed within 1% on both models.

Each pair shows 0.5.0 → 0.5.1. Both models used BF16 KV and three rounds of `quench bench` with 128-token replies. The 0.5.0 Qwen3.5 run did not reach 32,768 tokens within five minutes.

| Model | Prompt tokens | First token (s) | Prompt tokens/s | Reply tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5 | 512 | 2.196 → 0.557 | 233.1 → 919.4 | 91.75 → 91.78 |
| Qwen3.5 | 2,048 | 9.024 → 2.203 | 226.9 → 929.8 | 89.97 → 90.28 |
| Qwen3.5 | 8,192 | 39.895 → 9.449 | 205.3 → 867.0 | 84.82 → 84.92 |
| Qwen3.5 | 32,768 | — → 48.594 | — → 674.3 | — → 69.35 |
| Qwen4 | 512 | 0.974 → 0.944 | 525.7 → 542.1 | 62.50 → 62.29 |
| Qwen4 | 2,048 | 2.991 → 2.954 | 684.7 → 693.2 | 59.56 → 59.13 |
| Qwen4 | 8,192 | 12.119 → 12.095 | 676.0 → 677.3 | 59.23 → 58.93 |
| Qwen4 | 32,768 | 49.016 → 49.061 | 668.5 → 667.9 | 58.30 → 58.15 |

All eight 0.5.1 rows matched 128/128 tokens in the benchmark. Thermal state stayed nominal and the Mac wrote no swap. The native tile check still failed (`0x3fff`). As on 0.5.0, `quench qualify --report` succeeded with `mma` for all 14 operations. Automatic prefill stayed in BF16. The comparison covers the whole build and cannot separate the [direct 8×8 MMA changes](#direct-88-mma-across-all-portable_tiles-shaders-and-trim8-padding-skip) from changes to per-Mac tuning.

## Layout-independent linear tiles, decode fusions and 8-bit prompts for more families

January 2, 2027 on the 48 GiB M5 Max with macOS 27.3 (`f8fe8cbd` after
rebasing onto `cafeeaac`).

- **`stages-linear.metallib`.** The `PORTABLE_TILES` shaders build a third
  fallback library with `QD_LINEAR_TILES`, using `tensor_inline` threadgroup
  memory and `get_multidimensional_index()` instead of the opaque lane layout.
  `tile_policy.h` stores a two-bit route per group (native, portable, MMA,
  linear), and `stage_device.m` qualifies and caches all four libraries.
- **Decode fusions.** Inkling-2 fuses the attention residual and three
  input norms (`ink_attn_res_norm3`) and the MoE slot combine with its short
  convolution (`ink_moe_combine_sconv`). Nemotron-H fuses embedding with the
  first RMS norm (`nh_embed_q4_norm`) and asks `ink_affine_q4_r*` for
  `relu2` on 4-bit g64 small batches.
- **8-bit prompts for more families.** Qwen3.5, Gemma 4 and the shared decoder
  (Qwen3, Llama 3, GLM-4.7-Flash, GPT-OSS, Mistral Small 4) now accept
  `--prefill int8` on MLX group-64 4/8-bit matrices for chunks of 64 rows or
  more; EXL3 stays BF16. Qwen3.5 and Gemma 4 include the prompt mode in their
  disk prefix keys. Metal 4.1 builds also use native FP8 `matmul2d` for
  Inkling-2's MXFP8 grouped experts.

**Checks.** `make all` with all five shader libraries, `make portable-test`,
`make mac-cpu-test`, `tile-policy-test`, `decoder-graph-test`,
`graph-scratch-test`, `gemma4-park-test`, `inkling2-graph-test`,
`conversation-park-test`, `hardware-test`, `gemma4-step-graph-test` and
`muse-glimmer-config-test` passed. `make older-gpu-test` compiled 1,488
kernels without tensor operations for M1–M5 Max.

In three short exclusive GPU windows on the M5 Max:

- `int8_prefill_gpu_test` and `int8_direct_gpu_test` passed on
  `stages.metallib`; `int8_direct_gpu_test` also passed on
  `build/metal41/stages.metallib`. `gemma4_kernels_gpu_test.py` passed 487
  cases at 4, 5, 6 and 8 bits.
- `tests/stage_test.py` passed 59/59 on `stages.metallib` and 58/59 (1 skip)
  on `stages-mma.metallib`. On `stages-linear.metallib` it exposed a race in
  the linear dense-attention kernel: side 0 overwrote the partial-score tile
  with softmax weights while side 1 was still reading it, which gave errors up
  to 4.3 on a 2,048-row attention record. Holding the weights in registers
  until a barrier fixed it; the linear dense-attention records then matched
  the tile kernel bit for bit. The remaining linear differences are BF16 ULP
  rounding on kernels that use MPP accumulation, and `stage_test.py` now
  allows the same tolerance on `stages-linear.metallib` that it allows on
  `stages-mma.metallib`.
- With a 128-token synthetic prompt and 16 greedy tokens, BF16 and 8-bit gave
  the same output IDs on Qwen3.8 27B, Qwen3 0.6B, Llama 3.2 1B,
  GLM-4.7-Flash 4-bit, Gemma 4 E2B and Gemma 4 12B. Gemma 4 E4B (MLX 4-bit)
  matched three tokens and differed at token 4 (`128242` against `37815`).
  `--prefill auto` reported `int8` on the M5 Max for Qwen3.8 27B, Qwen3 0.6B,
  Gemma 4 E2B and GLM-4.7-Flash 4-bit; `QUENCH_GPU_FAMILY=9 --prefill int8`
  fell back to `bf16` on Qwen3.8 27B.
- Inkling-2 Mini UD-IQ2_XXS (`--no-dspark --copy-drafts`) and
  Nemotron-3.5-Lightning-30B-A3B 4-bit gave the same output IDs on the
  baseline `cafeeaac` build and this change for a 128-token synthetic prompt
  and 16 tokens.
- Gemma 4 E2B (`gemma-4-E2B-it-4bit`) with `--dflash gemma-4-E2B-it-assistant`
  under `QUENCH_GPU_CORES=10` wrote `gemma4-draft-v1-*-c10.json` on its first
  start, read that cache on the second, and gave the same 16 output IDs as the
  40-core run.

Not covered: score comparisons or speed on real text for the new 8-bit prompt
families; timings for `stages-linear.metallib` on hardware where native kernels
fail; and the Metal 4.1 FP8 path on an M6 (only compiled and run on the M5
Max).

## GPU core scaling and per-Mac calibration

January 2, 2027 on the 48 GiB M5 Max with macOS 27.3 (`dbfa31ea`). The engine
read the GPU core count from IOKit (`gpu-core-count` on `AGXAccelerator`, 40
here) and used it where budgets had been timed on this Mac only:

- **Split-K attention partitions** in Muse Glimmer, the shared decoder, LFM3,
  Dory2.0, Qwen3.5 step attention, Nemotron-H and Qwen4-Exp scale from the
  40-core values to the nearest power of two, with floors and ceilings. Unknown
  and 40 cores keep the old values exactly.
- **Prompt chunk cap.** On a pre-M5 GPU (family below 10) with 12 cores or
  fewer, the default prompt chunk is 512 instead of 2,048. An explicit
  `--chunk` keeps its value.
- **Draft-cost timing** for Qwen3.5 DFlash2, LFM3 DFlash2 and Gemma 4
  assistant now runs on the first start of a Mac that is not the 40-core M5 Max
  and caches in `~/.quench/tuning/draft-costs-v1-*` under the core count. The
  Muse Glimmer block-time cache and the Qwen3.5 prefill-race cache also include
  the core count. `QUENCH_NO_PIPELINE_CACHE` turns them off.
- **Qwen3.5 prefill below family 10.** Instead of always using the row kernels,
  the first start on such a Mac races `q35_affine_rows_q4` against
  `affine_staged_rows_q4` on synthetic 512×2048×2048 Q4 g64 inputs and caches
  the winner. It refuses to save a result at thermal state 2 or above.

**Checks.** `make portable-test`, `make mac-cpu-test`, `hardware-test`,
`muse-glimmer-config-test`, `gemma4-step-graph-test`, `decoder-graph-test`,
`tile-policy-test`, `gemma4-draft-test`, `dory2-test`, `lfm3-config-test` and
`mistral5-config-test` passed. Adding IOKit to `hardware_apple.o` needed
`-framework IOKit` on four test link rules that had lacked it
(`decoder_graph_test`, `lfm3_config_test`, `dory2_test` and the Mistral 5
tests).

In two exclusive GPU windows on the M5 Max (the second for prompts long enough
to change the partition count):

- `QUENCH_GPU_FAMILY=9 QUENCH_GPU_CORES=10 build/quench check` reported
  `gpu_cores` 10, family 9 and chunk 512; with `--chunk 2048` it reported 2048.
  The unmodified probe reported 40 cores and chunk 2048.
- With 16-token and 2,048-token synthetic prompts and 8 generated tokens, 40
  cores and simulated 10 cores gave the same output IDs on all six families
  tried: Qwen3 0.6B, Llama 3.2 1B, LFM3-VL-2B with DFlash2, Dory2.0 4B,
  Qwen3.8 27B with DFlash2 and Muse Glimmer 1.5 INT4 with its assistant.
  First-token times were within noise (for example Qwen3.8 27B: 1.969 s both).
- With `QUENCH_GPU_CORES=10`, the first start wrote
  `draft-costs-v1-lfm3-*-c10.json`, `draft-costs-v1-qwen35-*-c10.json`,
  `glimmer-v1-*-c10` and `q35-prefill-v1-*-c10`. With family 9 and 10 cores the
  Qwen3.5 race chose `matrix` and the second start read that cache without
  changing output IDs.

Not covered: real M1–M4 or M6 hardware and speed on any other chip. The scaling
rules and the 512-token cap are formulas from the M5 Max measurements, not
timings on those Macs. Gemma 4 assistant calibration is recorded in the
layout-independent tiles entry above.

## Glimmer conversations on disk

January 1, 2027 on the 48 GiB M5 Max with macOS 27.3. Glimmer can go back only
about 2,048 tokens, so it reads a conversation that has left memory from the
start, or from an early checkpoint. The live server's log of December 29 to 31
has four such messages that waited more than 100 s:

| Prompt | First token | What had removed the conversation |
| ---: | ---: | --- |
| 83,094 tokens | 138 s | Other conversations, with `--park-gib 2` |
| 77,521 tokens | 144 s | The same |
| 81,713 tokens | 143 s | The same |
| 68,403 tokens | 113 s | A 514-token request to another model |

A limit of 4 GiB, which that server has now, leaves room for the first three.
It doesn't help when the server switches models or stops.

**Kept, off by default: [`--save-conversations`](server.md#save-whole-glimmer-conversations).**
It writes a conversation to disk when it would leave memory. With Quench4, its
DFlash2 draft and 80,000 tokens of this repository's documents, across a restart
of the engine:

| | Time |
| --- | ---: |
| First token, the whole prompt read | 131.4 s |
| Saving the conversation as the engine closes | 0.5 s |
| First token with 200 tokens more, after the restart | 1.0 s |
| of that, reading the 1.22 GiB file | 0.6 s |

- **The same replies.** Two conversations of up to 24,000 tokens took turns, eight
  in all and two of them sampled. Output IDs, reuse and accepted drafts were the
  same whether both stayed in memory or went through the disk, also across two
  restarts. A turn through the disk took 0.2 to 0.3 s longer. The second restart
  came while a prompt was being read, and the same prompt then went on from there.
  A server that a signal stopped while it read another prompt gave the same second
  reply after its restart as one that kept running.
  `tests/save_conversations_gpu.py` repeats all of this.
- **Which state to keep.** A prompt that changes something further back than
  Glimmer can go is read again. The conversation then has two states in memory,
  and the older one may be saved last. The first version took the last one saved
  for the newest and deleted the other. Random requests against simulated caches
  found it after 2,844 steps. `make muse-glimmer-chats-test` now covers that case
  and runs 800 such steps.
- **Little is written.** In 19 days of that log the server left Glimmer 21 times,
  through a switch or a restart, with a conversation of at least 2,048 tokens in
  use. Saving each would have written about 6.9 GiB in all.
- **Off by default** because the files hold prompts, replies and tool results
  unencrypted. Whoever turns it on has to make sure the disk is encrypted.
- **No second copy in memory.** Reading a 1 GiB file back left 1,008 MiB of it in
  macOS's file cache at first, as the disk prompt cache always had. The store now
  reads [whole pages](memory-planning.md#copied-weights-stay-out-of-the-file-cache),
  which leaves nothing there and takes as long.
- **A cancelled prompt keeps its conversation** with the option. Without it, as
  before, the engine forgets what a cancelled prompt had continued. A server that
  stops ends its request the same way, so there would have been nothing to save.

Not covered: a crash or power cut, conversations of other families, and files of
another Quench build or macOS version, which are never read. Time on other Macs
depends on the SSD and hasn't been measured.

## Documentation previews on Glimmer Quench4

January 1, 2027 on the 48 GiB M5 Max with macOS 27.3, OpenCode 2.6.6 and the
live server at `dced40f5`. When the model reads a large document whole, the
[Glimmer hook](muse-glimmer.md#optional-opencode-context-hook) sends a preview
and the headings that follow it. Until now it did so only for the INT4 file.

**Kept: Quench4 gets the hook too.** Nine questions and two small edits on this
repository's own documents each ran once without and once with the hook, every
time in a new session and with the order alternating:

| Hook | Right | Time | Requests | New prompt tokens | Sum to first tokens | Longest prompt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 11 of 11 | 328 s | 36 | 151,018 | 208 s | 30,527 |
| On | 11 of 11 | 274 s | 46 | 90,781 | 125 s | 15,173 |

After a preview the model asked for the lines it needed, which takes another
request. Seven tasks finished sooner with the hook. In the other four the model
had searched first without it, so the hook had little or nothing to shorten.
Each is one run, on one repository.

[Summaries](#opencode-summaries-that-reuse-the-conversation) still reuse the
conversation. After a session with seven file reads, the summary prompt reused
33,676 of its 34,240 tokens and took 1.04 s to the first one.

## OpenCode summaries that reuse the conversation

January 1, 2027 on the 48 GiB M5 Max with macOS 27.3, OpenCode 2.6.6 and the
live server at `dced40f5`. OpenCode asks for a summary by sending the
conversation again with an instruction at the end. The server can reuse that
conversation up to the first token that differs. Two context hooks, the
[Glimmer hook](muse-glimmer.md#optional-opencode-context-hook) and a separate
local `quench-context` hook, changed the system prompt for summaries only, so
the server read the whole conversation again.

**Kept: the same system prompt for every request.** A scripted session read
seven files and then asked for a summary. It ran once with each version of
both hooks, and the model's own steps differed a little between runs:

| Model | Hooks | Summary prompt | Reused | First token |
| --- | --- | ---: | ---: | ---: |
| Qwen4 35B A3B oQ4, 8-bit prompts | Before | 38,927 | 6,144 | 5.02 s |
| | After | 38,881 | 38,290 | 0.24 s |
| Glimmer INT4, 8-bit prompts | Before | 34,006 | 4,460 | 33.88 s |
| | After | 36,776 | 36,212 | 0.91 s |

- **Same content.** The Glimmer hook left its guide and its notes on repeated
  searches and reads out of summaries. They now get both. Once a conversation
  has more than 135,000 characters of reads the hook stops adding read notes.
  A summary without the newest messages can fall below that limit, so the
  hook remembers the choice made for the conversation.
- **Dropped: the summary rule as a message of its own.** `quench-context` adds
  a rule on what a summary must keep. Sent just before OpenCode's own
  instruction, it was reused just as well, but Glimmer took it for the user's
  request and wrote "Summarize the conversation above" as the goal. The rule
  now stands in the system prompt of every request.
- **Summaries as good as before.** Two short conversations had an error
  message, an explanation the user rejected and a later change of goal. They
  were summarized on Qwen4, Glimmer INT4 and Glimmer Quench4. All 15 finished
  summaries with the new hooks and all 16 with the old ones quoted the error
  exactly, kept the rejection and named the latest goal. The test's time limit
  cut off one more.

**Background summaries cost more than they save here.** By default OpenCode
writes a summary in the background as a conversation nears its limit
([how to turn that off](server.md#opencode-summaries)). An unused one still
costs its tokens, and on a server that runs one request at a time it also
holds up the conversation. In a recorded Qwen4 session of 445 requests, six
summary requests read 241,764 of the 793,891 new prompt tokens. None was used
while it recorded. Apart from the system prompt they matched the conversation
for 98 to 99% of their text.

A background summary ends before the newest messages. Glimmer can go back only
about 2,048 tokens, so it reads such a prompt from an early checkpoint even
with the new hooks. The same session with the new hooks and OpenCode's context
set to 40,000 tokens, so that it summarized by itself:

| Background summaries | Summary prompt | Reused | First token |
| --- | ---: | ---: | ---: |
| On | 18,092 | 8,192 | 11.74 s |
| Off | 36,706 | 32,203 | 5.28 s |

With them off, OpenCode sent the whole conversation, including a file of about
4,000 tokens that the server had not read yet. These are single runs, and real
conversations are longer. On one day of Glimmer Quench4 sessions, before this
change, six summary prompts of 42,529 to 71,985 tokens reused at most 12,288
and took 486 s to their first tokens.

## Planning a catalog with Gemma 4 companions

On December 31, 2026, planning 38 models on the 48 GiB M5 Max took
**11.17 s** against **47.91 s** at `19ef1ab2`. CPU time fell from
47.66 to 11.14 s. Peak RSS rose from 288.7 to 297.0 MiB. The first
reader revision sped up the catalog but slowed individual GGUF checks.
Reading vocabulary lengths in blocks of up to 8 KiB corrected that
regression on all six GGUF checkpoints tested.

The Gemma 4 planner records the companion's scratch sizes when it
counts the weights. NemoChonk caches the layout, MTP head bytes and
largest head buffer within one plan. It recalculates KV and state for
each candidate. Jansson reads model and tokenizer JSON in blocks.

[Process measurements](../benchmarks/next-planning-2026-12-31.csv)
include the original trial and the revised readers. In the
`catalog-combined` series, `baseline`, `blocks` and `blocks+layout`
ran forward and in reverse on macOS 27.3. The last build includes
NemoChonk layout reuse. At 32 and 48 GiB each budget's plans matched
byte for byte. Times include process startup and exit, with the OS
file cache left intact, nominal thermal samples, normal pressure
and zero swap-outs. The command opens no port and runs no inference.

```sh
build/quench-server ~/models/Qwen3-0.6B-4bit --plan --no-autotune \
  --models-dir ~/models --plan-memory-gib 48 --plan-gpu-family 10
```

The revised reader matched 821,290 encoded IDs and all 1,541 tokenizer
and chat records on 23 installed checkpoints. Tests cover malformed
input, UTF-8 across blocks, string lengths that span a block boundary
and the draft head with fixed and resident expert budgets.

## Qwen4 prompts on 8-bit inputs

December 30, 2026 on the 48 GiB M5 Max with macOS 27.3. Splash 1.9.3 read long Qwen4 prompts sooner than Quench ([comparison](#coding-requests-on-quench-splash-and-omlx)), so this looked for what a prompt spends its time on. The [guide](int8-prefill.md#qwen4) has the kernels, speed and accuracy.

**Kept behind `--prefill int8`.** A 60,337-token prompt took 12.35 and 12.20 s in BF16 and 9.29 and 9.59 s in 8 bits, in the order BF16, 8-bit, 8-bit, BF16. BF16 stays the default.

GPU seconds for that prompt with `quench-generate --profile-prefill`, one operation at a time:

| Part | BF16 | 8-bit |
| --- | ---: | ---: |
| Dense projections, with packing and tables | 3.90 | 3.48 |
| Experts, gate and up, with packing | 1.73 | 1.31 |
| Experts, down | 1.09 | 0.70 |
| Hyper-connections, without their down projection | 1.29 | 0.86 |
| DeltaNet scan | 0.95 | 0.43 |
| Selected attention | 1.00 | 1.03 |
| Everything else | 0.80 | 0.82 |
| Total | 10.76 | 8.63 |

- **A model that amplifies rounding.** One FP32 rounding step added to one sum moved the scores as far as every 8-bit kernel together. Bit parity between two prompt paths says little about accuracy here, and a mean KL near 0.015 is this model's own noise. Compare a candidate with that floor and not with zero.
- **Compiler bug on macOS 27.3.** A `continue` for rows past the end inside `hc_up_int8`'s loop corrupted the sums of other rows and gave nonfinite scores. Clamping the row number instead is right, and faster.
- **Dropped, slower or no gain:** weight offsets as a separate product, 128 by 64 tiles, 32 by 32 and 64 by 32 tiles, loading a dense tile's tables one group ahead, starting several products before folding them, and Glimmer's staged group-64 kernel (47 TFLOPS). One fold for each 256 inputs was faster, at 0.66 ms against 0.83 for the largest projection, but needs weights rounded again to one scale.

### After the 8-bit kernels

December 30 and 31, 2026, on the oQ4 file with 8-bit prompts.

**Heat hid the size of the gap.** A 2,048-token chunk takes about 265 ms on a cool GPU and 345 ms after 15 to 60 s of steady work, while macOS still reports thermal state 0. Compare engines from equally cool starts. With 40 s of rest before every prompt and mirrored orders, a 60,433-token prompt got its first token after ([data](../benchmarks/qwen4-long-prompts-2026-12-31.csv), series `race` and `race-ahead`):

| Window | Engine | Four prompts | Mean |
| --- | --- | ---: | ---: |
| First | Quench at [`7fb9c29d`](https://github.com/DeeStiz/quench/commit/7fb9c29d), `--prefill int8` | 9.01, 9.28, 8.92, 9.04 s | 9.06 s |
| First | Splash 1.9.3 | 6.98, 6.80, 7.05, 6.74 s | 6.89 s |
| Second | Quench, reading ahead as described below | 8.00, 8.19, 7.88, 7.91 s | 7.99 s |
| Second | Splash 1.9.3 | 6.96, 6.71, 6.86, 6.70 s | 6.81 s |

Splash still starts 1.2 s sooner. The two windows are not a paired comparison of the two Quench builds. The one below is, and it shows a smaller gain.

**Kept: reading ahead across save points.** The server stops a prompt every 8,192 tokens to save the conversation. The GPU then waited 45 to 92 ms for the next chunk's n-gram rows, and another 49 to 88 ms whenever the attention caches grew. The last chunk before a stop now starts reading those rows while the GPU works, the caches get the memory for the whole prompt during its first chunk, and a save point no longer computes scores that nobody reads. The wait at a save point is now about 10 ms. With 12 s of rest, a fresh engine for every prompt and four rounds in rotating order, the first token of 60,337 came after (series `builds`):

| Build | Four rounds | Mean |
| --- | ---: | ---: |
| `7fb9c29d` | 8.33, 8.39, 8.44, 8.29 s | 8.36 s |
| Reading ahead | 8.14, 8.36, 8.24, 8.29 s | 8.26 s |
| Reading ahead, kept tables and four-wide kernels | 8.29, 8.36, 8.16, 8.16 s | 8.24 s |

That is 0.10 s on average, and one of the four rounds showed no gain. The waits were longer in the server after 40 s of rest, which may be why the race moved more. Tokens and draft counts were the same as before in BF16 and 8 bits, with DFlash2 and with MTP drafts.

**Dropped:**

- **Keeping the weight tables.** Every chunk makes the scales, biases and sums of its 8-bit products again. Making them once, in 16 bits instead of 32 and with the same bits in the result, saved 0.24 s of GPU time, but the products then took 0.14 s longer, probably because they read them from memory. The whole prompt showed no gain over reading ahead alone, for 140 MiB more memory.
- **Four values to a thread** in `causal_conv` and `moe_scatter`, with the same bits. The first fell from 0.16 to 0.11 s of a prompt and the second stayed at 0.22. Neither showed in the whole prompt.
- **Two prompt rows in one attention tile.** `attention_selected_fast` fills 8 of the 16 query rows of a matrix tile. A kernel that merged the blocks two neighbouring rows had picked was correct, and 1.8 to 3.2 times as fast on random picks. On the real model two rows need 696 blocks together against 512 for one, so attention took 1.33 s instead of 1.18 in 8 bits and 1.22 instead of 1.00 in BF16, plus 0.06 s of merging.
- **Chunks of 4,096 tokens.** The engine refuses them, and an earlier trial was slower and changed output.
- **`QUENCH_GROWING_KV=off`.** 8.41 s against 8.40.

## Qwen4 graded repairs with 8-bit prompts

December 31, 2026 on the 48 GiB M5 Max with macOS 27.3, build
[`a6b1dcb0`](https://github.com/DeeStiz/quench/commit/a6b1dcb04269). Fresh
isolated servers on port 18296 in the order BF16, 8-bit, 8-bit, BF16, each
with the oQ4 model, the r12 DFlash2 draft (8 rows), 16,384 positions, BF16
KV, `--reasoning-budget auto`, `--early-prefix-mark`, `--no-autotune`, and
greedy streamed requests of 1,024 output tokens after an eight-token warmup.
The [run summaries](../benchmarks/repair-runs-2026-12-31.csv) list the
passing cases and a hash of each run's IDs.

| Prompt precision | Passed | Final files correct | Output tokens | Client time |
| --- | ---: | ---: | ---: | ---: |
| BF16, both runs | 20/25 | 20 | 8,148 | 54.8, 67.5 s |
| 8-bit, both runs | 22/25 | 22 | 6,012 | 40.9, 45.1 s |

Both runs of one precision matched every prompt hash, output ID and stop
reason, and the BF16 trace matched the [December 30 run](#graded-repairs-on-larger-models)
(`abeb01ff…`). Against BF16, 8-bit passed `retry`, `rounding`, `distribution`
and `wallet`, and failed `nibbles` and `quotient`; `clip` failed on both. Four
gained and two lost is within the suite's noise (McNemar p = 0.69); the net is
+2. The first BF16 and the first 8-bit run started at nominal thermal state
and the later ones at fair, so the client times are not a speed comparison;
[the prompt timings](#qwen4-prompts-on-8-bit-inputs) cover speed. The
published Q3_K GGUF file still needs a
[longer accuracy check](int8-prefill.md#qwen4s-accuracy).

## Coding requests on Quench, Splash and oMLX

December 30, 2026 on the 48 GiB M5 Max, macOS 27.3: Quench 0.5.0 at [`518872d0`](https://github.com/DeeStiz/quench/commit/518872d0), [Splash](https://github.com/incoai/splash) 1.9.3 and [oMLX](https://github.com/jundot/omlx) 0.8.9, each with the r12 DFlash2 draft, a fresh server per run and the greedy requests of `tools/coding_bench.py` plus a hidden number in a 60,429-token prompt ([data](../benchmarks/coding-engines-2026-12-30.csv)). Every graded reply was right. The engines wrote different text, so tokens per second also depend on what each could draft.

**First window**, all on the oQ4 file. Means of two runs in mirrored order:

| Engine | Module, tokens/s | Edit | Bug | Test | First token after 1,996 | after 14,620 | after 60,429 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quench | 316 | 822 | 177 | 250 | 0.55 s | 3.11 s | 12.21 s |
| Splash | 286 | 756 | 238 | 230 | 0.30 s | 2.13 s | 8.97 s |
| oMLX | 180 | 351 | 152 | 190 | 1.13 s | 3.70 s | 14.78 s |

oMLX was short of memory and read the n-gram table from the SSD.

**Second window**, two weight files. `4-bit` is [`mlx-community/Qwen4-35B-A3B-4bit-text`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f). Both runs are shown, because later runs were warmer:

| Setup | Module, tokens/s | Edit | Bug | Test | First token after 60,429 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quench, oQ4 | 312, 273 | 866, 694 | 183, 161 | 260, 219 | 12.8, 14.8 s |
| Quench, 4-bit | 178, 199 | 588, 698 | 208, 260 | 172, 203 | 17.4, 15.2 s |
| Splash, oQ4 | 255, 267 | 647, 677 | 196, 200 | 185, 238 | 10.5, 10.2 s |
| Splash, 4-bit | 355, 340 | 869, 780 | 302, 301 | 253, 249 | 7.5, 8.9 s |

Splash is fastest on the plain 4-bit file and Quench on oQ4. Quench read every long prompt later. [8-bit prompts](#after-the-8-bit-kernels) narrow that gap, which is larger than these warm runs suggest.

## Performance trials, December 31

[Measurements and limits](performance-trials.md) cover individual
prototypes based on `19ef1ab2`. The planning changes and comparison
tool are in 0.5.0. The inference experiments stopped
before integrated qualification. The release defaults are unchanged.

- **Keep for further checks.** [Packing mixed GGUF experts](performance-trials.md#packing-mixed-gguf-experts)
  reduced SSD traffic on the 95B model. The smallest budgets gained
  little. [Growing KV](performance-trials.md#growing-kv-on-demand)
  saved memory on shorter conversations and added shutdown cost.
- **Kept the revised reader.** [Catalog planning](performance-trials.md#planning-time)
  improved, but a single GGUF plan regressed. Reading vocabulary
  metadata in blocks and reusing one layout per plan fixed that case.
  [Repeated text](performance-trials.md#tokenization) encoded faster
  on most inputs. One tool case got slower.
- **Leave the defaults alone.** [Paired attention](performance-trials.md#compressed-attention)
  slowed Qwen3 0.6B long decode. [Packed Gemma projections](performance-trials.md#gemma-4-packed-decode)
  gave no clear whole-request gain. The Glimmer
  [pause and resume comparison](performance-trials.md#reusing-prompt-and-draft-work)
  had different prefix reuse in the control. The graded Qwen4 repair
  and resident NemoChonk draft comparisons have no new result.

## LastKV and LEND

December 30, 2026. Two long-context projects, read and not built. Speeds and scores are their authors'.

- **[LastKV](https://github.com/Zefan-Cai/LastKV) for Qwen4, dropped.** One of ten attention layers keeps its whole KV. The other nine keep the first 1,024 and last 2,048 tokens and read that layer's KV through trained adapters. It saves memory, about 0.9 of 1.3 GiB at 60,000 tokens by our arithmetic, and the authors say it does not save time on a single stream. 23 of the 33 base weight files changed, so our checkpoint can't be converted. We ran their [8B model](#native-lastkv-8b) earlier, and at Q4 it returned a wrong number at 262,134 tokens. Look again if a Qwen3.8 version appears, since that model holds the most KV.
- **[LEND](https://github.com/TUDa-HWAI/LEND), waiting for its release.** A draft model that finds older text through copies of the target's attention heads. It could raise tokens per pass after long prompts, where our drafts see only the last 2,048 tokens. The authors report 3.96 against 2.73 on text that isn't copied. The repository has no code or weights yet, and lists Qwen4-35B-A3B as coming. When a drafter exists, first measure what today's draft loses: eight prompts of about 30,000 tokens, with the relevant file next to the question and then far from it. Stop if the near version gains less than 20% in tokens per pass.

## Matrix-unit indexed sparse attention and FP8 indexer scoring

December 30, 2026 on the 48 GiB M5 Max. [Tiled kernels](https://github.com/DeeStiz/quench/commit/888c54bda02d577de2d4a1edf8d620a591330afc) against
[`71db0b43`](https://github.com/DeeStiz/quench/commit/71db0b43ea4a315153518b0c537b3bbb9a51a2d2).
Thermal state remained nominal (`[0, 0]`), memory pressure normal (76–77%
free), and swap unchanged (`6669.88 MiB` used) throughout the exclusive GPU
window.

- **Kept (`src/sparse_indexed_attn.h`, `nca_attend_tiled`, `q4x_attn_selected_bf16`).**
  Shared multi-head indexed attention (`width = 64`, 2 SIMD groups × 128
  channels, 4 KiB threadgroup exchange, hoisted `Q`, up to 16 query heads per
  KV head per threadgroup, mapped onto `src/kv_tiles.h` 16×32×16 NAX / MMA /
  portable tiles). Cuts KV reads 16× on NemoChonk (`16/1` MQA) and 12× on
  Qwen4-Exp (`24/2` GQA) while keeping `decode == prefill` bitwise identical
  per query row across both dense (`<= topk`) and sparse (`> topk`) rows.
  Passed parity on both `stages.metallib` (NAX) and `stages-mma.metallib`
  (MMA) with `max_rel <= 0.00645` (`rms_rel <= 0.00083`) vs scalar FP32
  `nca_attend` and `max_rel <= 0.00389` vs FP64 on `q4x_attn_selected_bf16`.
- **Kept (`nca_index_score_tiled`, `src/nemochonk_attn.{c,metal}`).**
  Matrix-unit tiled 4-head FP8 indexer scoring (`16` query rows × `32` keys
  per 128-thread group, 8 KiB shared BF16 key tile via exact E4M3→BF16
  conversion, two `simd_shuffle_xor` head-sum steps, upper-triangular causal
  early-out). Passed NAX and MMA parity within `3.5e-7` max relative error of
  scalar `nca_index_score`, exact `-inf` causal masks, and zero `-0.0`.
- **Alternating GPU kernel medians (`10` timed runs after warmup):**

| Kernel & shape | Baseline (scalar) | Tiled (NAX) | Speedup |
| --- | ---: | ---: | ---: |
| `nca_attend` → `nca_attend_tiled` (`rows=64, pos0=4096`) | 0.991 ms | 0.304 ms | 3.26× |
| `nca_attend` → `nca_attend_tiled` (`rows=512, pos0=4096`) | 6.389 ms | 0.555 ms | 11.52× |
| `nca_attend` → `nca_attend_tiled` (`rows=2048, pos0=0`, dense) | 12.164 ms | 1.137 ms | 10.70× |
| `nca_attend` → `nca_attend_tiled` (`rows=2048, pos0=4096`, sparse) | 25.645 ms | 2.020 ms | 12.70× |
| `nca_index_score` → `nca_index_score_tiled` (`rows=64, keys=4160`) | 0.235 ms | 0.134 ms | 1.76× |
| `nca_index_score` → `nca_index_score_tiled` (`rows=512, keys=4608`) | 1.128 ms | 0.220 ms | 5.14× |
| `nca_index_score` → `nca_index_score_tiled` (`rows=512, keys=16896`) | 3.844 ms | 0.412 ms | 9.34× |
| `q4x_attn_selected_bf16` (`H=24/2, rows=1, start=4096`) | 0.948 ms | 0.880 ms | 1.08× |
| `q4x_attn_selected_bf16` (`H=24/2, rows=64, start=4096`) | 1.563 ms | 0.840 ms | 1.86× |
| `q4x_attn_selected_bf16` (`H=24/2, rows=512, start=4096`) | 9.116 ms | 1.113 ms | 8.19× |
| `q4x_attn_selected_bf16` (`H=24/2, rows=2048, start=4096`) | 34.686 ms | 3.851 ms | 9.01× |

- **End-to-end `NemoChonk-95B-A7B-KS33mg-quench`** (`3072` prompt tokens =
  `2048` dense + `1024` sparse, `--tokens 16 --chunk 2048 --expert-memory 16 --no-autotune`,
  alternating fresh processes, peak footprint `16.70 GiB`). Median first-ID
  latency was 3.4118 s on the baseline and 3.3298 s with tiles (900.7 and
  922.6 prompt tokens/s). The sparse chunk took 0.907 and 0.826 s.
  Decode measured 55.42 and 55.92 tokens/s, while the isolated single-row
  kernel took 0.219 and 0.275 ms. These timings do not establish a cache
  effect. The tiled kernel rounds softmax weights to half precision.
  **One greedy ID differed** at zero-based index 3 (1050 vs 1049) in both
  orders. The other 15 matched. Treat these as observations on different
  outputs and exclude the pair from matched-output speed comparisons.

## GatedDeltaNet 8-row prefill, parallel PLE copy and dropped prefill trials

December 30, 2026 on the 48 GiB M5 Max. [Prefill and projection changes](https://github.com/DeeStiz/quench/commit/f81649decaba833ff166e483eb4229a6e28a183c) against
[`96b6c3c7`](https://github.com/DeeStiz/quench/commit/96b6c3c700bcfbcfe8011ae52c49e636773c688a).
Thermal state remained nominal (`[0, 0]`), memory pressure normal (75–76%
free), and swap unchanged (`6709.88 MiB` used) throughout the exclusive GPU
window.

- **Kept (`q35_gdn_prefill_4`, `src/layer_ops.{c,metal}`).** Packs eight
  value channels per SIMD group (four lanes per channel, 32 contiguous key
  channels per lane, `width = 64`), replacing five-stage `simd_sum` with a
  balanced local tree plus two `simd_shuffle_xor` steps while keeping
  `q35_gdn_recur`'s exact FMA and reduction order. `qd_op_gdn_prefill` now
  triggers from `rows >= 8` (matching `qwen4_exp_graph.c`) and dispatches
  `q35_gdn_prefill_4` for `Hv >= 16`. `tests/qwen35_prefill_test.py` passed
  with 0 bitwise mismatches in `window`, `state` and `y` across `rows` 8–2,048
  and `Hv` 1–48. Alternating GPU kernel medians (`10` timed runs after warmup):

| Shape (`rows, Hk, Hv`) | `q35_gdn_prefill` | `q35_gdn_prefill_4` | Speedup |
| --- | ---: | ---: | ---: |
| `512, 16, 48` (Qwen3.8 27B / Qwen4-Exp) | 0.755 ms | 0.553 ms | 1.36× |
| `2048, 16, 48` (Qwen3.8 27B / Qwen4-Exp) | 2.612 ms | 1.824 ms | 1.43× |
| `2048, 16, 32` (Qwen3.5 9B / 35B-A3B) | 1.821 ms | 1.311 ms | 1.39× |
| `2048, 8, 24` | 1.517 ms | 1.028 ms | 1.48× |
| `2048, 16, 16` (Qwen3.5 0.8B / 2B / 4B) | 1.121 ms | 0.981 ms | 1.14× |

  In three alternating fresh-process pairs of `Qwen3.8-27B-4bit` (`2048` prompt
  tokens, `--tokens 8 --chunk 2048 --no-autotune`), all six runs emitted
  identical output IDs `[220, 197, 1, 317, 201, 1358, 248046, 198]` and median
  first-ID latency improved from `2.4276 s` (`843.6 tok/s`) to `2.2857 s`
  (`896.0 tok/s`, `1.06×`; peak footprint `15.08 GiB`).
- **Kept (parallel `gemma4_table_copy`, `src/gemma4_table.c`).** Splits
  per-layer embedding table copies of `>= 64` rows into 32-row chunks via
  `dispatch_apply_f` on Apple platforms (matching `src/park_copy.c`). On a
  65,536-row E4B-shaped table (`stride = [5376, 336, 336]`, `2048` scattered
  rows, 15 alternating medians), CPU copy time dropped from `0.609 ms` to
  `0.120 ms` (`5.08×`), bitwise identical.
- **Kept (`q4x_hc_low_inject`, `src/q4x_ops.metal`, `src/qwen4_exp_graph.c`).**
  Fuses the contiguous `[L + C]` hyper-connection `down` + `inject` matmul and
  activations on Qwen4-Exp decode/small-verify steps (`rows < QD_STAGED_ROWS`,
  preserving 64-column staged `down` on prefill), eliminating 192 dispatches
  and 96 full `norm` reads per decode step. Verified 0-ULP bitwise identical
  to `q4x_hc_low` + `q4x_hc_inject` for `rows` 1, 8 and 15.
- **Dropped (double-buffered `exchange` + interior-tile branch in
  `gemma_prefill` and `q35_attention_prefill`).** `tests/matrix_attention_test.py`
  confirmed bit-matched FP64 accuracy (`0+128` rows improved 3–8%), but
  doubling threadgroup `exchange` memory (4→8 KiB in `gemma_local_prefill`,
  8→16 KiB in `gemma_global_prefill`, 16→32 KiB in `q35_attention_prefill`)
  reduced M5 dynamic-cache occupancy and regressed long-context attention:
  `+4.5%` on `gemma_local_prefill` (`6144+2048`), `+13.7–15.6%` on
  `gemma_global_prefill` (`6144+2048` and `14336+2048`), and `+8.2–10.0%` on
  `q35_attention_prefill` (`6144+2048` and `14336+2048`). Reverted.
- **Dropped (32-bit `stage_affine<5/6>` unpacking in `src/staged.metal`).**
  Replacing the compile-time-constant `ulong` shift chain with manual 32-bit
  `lo`/`hi` splits was bitwise identical across `tests/gemma4_kernels_gpu_test.py`
  (487 cases), flat at `2048×4096×4096` (`0.994×` q5, `0.995×` q6), `+6.7%` on
  `q5 2048×2816×2112`, and `-25.8%` (`0.799 -> 1.076 ms`) on `q6 2048×2816×2112`
  because Metal already lowers the constant 64-bit shifts into compact bitfield
  extracts. Reverted.

## Graded repairs on larger models

December 30, 2026 on the 48 GiB M5 Max. The [25 graded repairs](evaluation.md#graded-file-repairs),
suite `aaaee9cdcf9f`, ran on `382a040759d6` with fresh servers in the
order Quench4, Qwen4, Qwen3.8, Qwen4. Requests were greedy and streamed,
with 1,024 output tokens each, after an eight-token warmup. Every server
used 16,384 positions, BF16 KV and prefill, `--reasoning-budget auto`,
`--early-prefix-mark`, `--no-autotune` and its DFlash2 draft (up to 16
rows on Glimmer). The earlier [Qwen3.5 4B runs](#coding-regressions-and-prompt-reuse)
allowed 256 tokens, so their scores are not directly comparable.

| Model | Reasoning from `auto` | Passed | Final files correct | Output tokens | Client time |
| --- | --- | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B Quench4 | low | 25/25 | 25 | 12,438 | 126.4 s |
| Qwen4 35B-A3B oQ4, r12 draft | low | 20/25 | 20 | 8,148 | 54.5, 52.6 s |
| Qwen3.8 27B 4-bit | off | 0/25 | 10 | 9,536 | 132.5 s |

The two Qwen4 runs matched on all 142 prompt hashes, output ID sequences
and stop reasons. Quench4 and Qwen3.8 ran once. Memory pressure stayed
normal with no swapouts, but every run ended at a fair thermal state and
only Quench4 started at nominal. A file search left running by mistake
also scanned the disk throughout this window and the mlx-lm one. Don't use
the times for a speed claim. The
[run summaries](../benchmarks/repair-runs-2026-12-30.csv) list the
passing cases and a hash of each run's IDs.

"Final files correct" replays each recorded edit in a fresh project and
applies the grader's full input check, whatever the model said last.

- **Qwen4** asked for two files in one reply on `retry`, `wallet` and
  `clip`, which the suite counts as a miss. `rounding` used all twelve
  turns, and `distribution` passed the public examples but not the rest.
- **Qwen3.8** ran without reasoning, which is what `auto` selects for its
  family. It wrote text around `FIXED`, or read test files that don't
  exist until the turn limit. [Low reasoning](#quench4-again-and-qwen38-with-low-reasoning)
  did far better.
- **Qwen4 reused no prompt tokens.** With greedy requests, a DFlash2 draft
  and early checkpoints it resumes only at 2,048-token chunk boundaries, so
  replies match a cold prefill (`grid` in `src/engine.c`). These prompts
  were nearly all shorter. The Quench4 run reused 160,123 of 168,082.

### Quench4 again, and Qwen3.8 with low reasoning

A later window the same day on `859fcbe88705`, whose engine sources match
the build above, with no file search running. Settings were unchanged
except that Qwen3.8 requests asked for `reasoning_effort: "low"`. Quench4
paused 1.5 s between tasks, which client time leaves out.

| Model | Reasoning | Passed | Final files correct | Output tokens | Client time |
| --- | --- | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B Quench4 | low | 25/25 | 25 | 12,438 | 114.0 s |
| Qwen3.8 27B 4-bit | low | 18/25 | 18 | 21,620 | not usable |

- **Quench4** repeated every prompt hash, output ID and stop reason of its
  first run. That is 4.6 s per repair in one timed run. The first 14 tasks
  started and ended at nominal thermal state and the last ten ran at fair.
  Pressure was normal with no swapouts. Some system services, including the
  Metal compiler, were busy as the tasks began and none at the end.
- **Qwen3.8** went from 0 to 18 passes. All seven misses were replies cut
  off at 1,024 tokens, so a higher limit may pass more. Memory pressure
  rose above normal with 1,220 swapouts, which rules out its 258.9 s.

### Low reasoning on Qwen3.8 for coding only

December 30, 2026, 48 GiB M5 Max. The repairs suggested low for Qwen3.8
under `--reasoning-budget auto`, which Lean proofs and short answers share.
Before the run, the rule was to keep thinking off for Lean if low lost more
than one proof at 96 output tokens. One server ran the 4-bit model with its
DFlash2 draft, 16,384 positions, BF16 KV and prefill, on a trial build where
`auto` selected low. Each setting ran once, greedy, thinking off first.

| Task | Output limit | Passed, off → low | Output tokens, off → low | Cut off, off → low |
| --- | ---: | ---: | ---: | ---: |
| 20 Lean proofs | 96 | 6 → 0 | 411 → 1,878 | 0 → 19 |
| The same proofs | 384 | 6 → 1 | 411 → 7,280 | 0 → 18 |
| 10 short tasks | 1,024 | 2 → 2 | 5,037 → 7,575 | 4 → 6 |

**Kept: thinking off for `auto`.** Low spent almost every token reasoning
and rarely reached a proof. Coding has its own value,
[`--reasoning-budget coding`](commands.md#reasoning-defaults), which selects
low for Qwen3.8 and matches `auto` everywhere else. `optimize MODEL
--workload coding --reasoning-budget auto` and calibration use it.

The Lean tasks were the first 8 easy, 6 intermediate, 4 repair and 2 long
ones of the [pinned corpus](evaluation.md#lean-proof-tasks), first attempts
only. The short tasks are `reasoning_bench.py --suite all`, which wants exact
formats. The replies that finished but missed, four with thinking off and two
at low, had a wrong value or format. The window started at nominal thermal
state and reached fair during the short tasks, so no times are given.

### mlx-lm on the same Quench4 weights, not comparable

mlx-lm `0.32.3.dev8+g0d4d3d04f` ran the same tasks at low reasoning without
a draft in a separate ten-minute window. It missed the first four and the
window ended during the fifth. **This is not a score for the model.** Its
`muse_spark` tool parser calls `strip()` on every string argument, while the
model's template says spaces are kept. All 52 `replace_line` calls arrived
without the four leading spaces the task requires and were refused.
Qwen3.8 did not get to run there, and this mlx-lm has no Qwen4 model.

Before the window, mlx-lm's tokenizer rendered every recorded request on
the CPU. All 233 Qwen3.8 prompts had the same length as in Quench. All 133
Glimmer prompts were 11 tokens longer. mlx-lm's include the current date.

## Coding regressions and prompt reuse

December 29, 2026 on the 48 GiB M5 Max. Compared the candidate with
[`473dcffc`](https://github.com/DeeStiz/quench/commit/473dcffc6d92fe1e620d0c2b9649b7fed5397455)
on Qwen3.5 4B 4-bit (weights SHA-256 prefix `5fb9acd02468`).
The [25 repairs](evaluation.md#graded-file-repairs)
used suite `aaaee9cdcf9f`, greedy streaming with usage, 256 output tokens
per request, `chat_template_kwargs.enable_thinking=false` and at most
twelve turns. Fresh local servers, one eight-token warmup outside timing.
Quench used BF16 KV and prefill, 16,384 positions, 2,048-row chunks,
no tuning or parked conversations and recorded the full token sequences.
Client wall time includes grading and failed attempts.

The [run summaries](../benchmarks/repair-runs-2026-12-29.csv) include both
orders, paced retries, the history control and the GGUF comparisons below.
The `build` field in both CSVs comes from the recording header. A
`-dirty` suffix means the candidate included local changes on top of
that base. Only the separate tool-context check marked `postmerge` ran
on the merge commit `260958a1c1c9`. Competitors have no Quench recording.

For each Quench repair run, `trace_sha256` hashes a JSON array of
`[prompt_hash, reused, finish, output]` for every graded turn in order,
excluding the primer. Use UTF-8 and compact JSON with no spaces or final
newline. Each workload repeated its digest, including the two GGUF draft
settings, which also matched each other.

The two builds passed the same six cases (`cartons`, `overlap`, `timezone`,
`permissions`, `volume` and `tournament`). All 185 graded turns matched
in prompt hash, reuse count, finish reason and every output ID. Each run
generated 11,758 tokens and reused 150,570 of 170,233 prompt tokens.
The [four calibration tasks](commands.md#choose-a-model-for-coding)
still run separately. Changing the grader digest requires recalibration.

In the pair with nominal thermal endpoints, normal pressure and no
new swapouts, total client time was 52.39 s on the baseline and
52.44 s on the candidate (8.73 and 8.74 s per success). Both averaged
146 ms to the first streamed fragment and peaked at 3.43 GiB of sampled
server footprint. The reverse pair ended above nominal temperature,
including a retry with two seconds between tasks. Its output counts
for parity only. One clean pair cannot establish a speedup.

With `--history .` both builds missed all four tasks. All 33 turns
matched in both orders, including 2,191 generated tokens and 349,295
reused out of 397,178 prompt tokens per run. The clean first pair
took 18.98 and 19.37 s respectively. A high reuse count did not
predict successful repairs. Time per success is undefined here.

On the same weights mlx-lm `0.32.3.dev8+g0d4d3d04f` passed the same six
and oMLX 0.8.5 passed eight. On `ticks` the Quench reply hit the output
limit before attempting the edit. On `samples` the model passed all public
examples but returned a negative count on some empty ranges. oMLX
recovered from the conflicting edit on the former and clamped the latter
to zero. The servers rendered different prompts, so these are task scores.
The initial competitor runs ended above nominal thermal state.

### Four GGUF repairs

The four calibration cases also ran on Qwen3.8 27B IQ3_S (GGUF SHA-256
prefix `64b53b64c7aa`, suite `34f46bd9637c`). Each server had 16,384
positions and one client. Requests used the same streaming settings as
above with a 512-token output limit. Quench and llama.cpp 1.2.0 ran
without a separate draft. Splash 1.9.1 used the local Qwen3.8 27B
DFlash2 weights (`67fc76d68dc5`) with automatic verification rows.

All three servers solved `overlap`, `cursor` and `retry`, generating
1,439 tokens across 31 turns. On `cartons` all three tried to iterate
over a single count and repeated the rejected edit until the turn limit.
Both Quench builds had identical prompt hashes, reuse, finish reasons and
output IDs. Repeating the comparison in both orders with the same DFlash2
weights on Quench also matched the original 31 turns exactly. Some runs
exceeded nominal thermal state, so the scores do not support a speed ranking.

### File reads with a changing catalog

The [stable tool context option](server-api.md#experimental-stable-tool-context)
was tested separately with the same 4B checkpoint. Four requests read
180 lines of C and a final code comment, first twice with `PINE`, then
twice after a change to `MINT`. The three tool definitions alternated
order and a description alternated LF and CRLF. Each request asked for
the latest code, with a 24-token limit. Both builds returned the right
code every time, with identical output IDs.

| Four-turn conversation | Uncached prompt tokens | First order | Reverse order |
| --- | ---: | ---: | ---: |
| Baseline | 28,744 | 4.84 s | 5.02 s |
| Candidate with `--stable-tool-context` | 6,055 | 1.10 s | 1.10 s |

These are summed client times after warmup. The [per-turn data](../benchmarks/tool-context-2026-12-29.csv)
also include a separate check after the merge. It returned the correct
code all four times, with 6,055 uncached prompt tokens in 1.14 s. Both pairs had nominal
thermal endpoints, normal pressure and no new swapouts. The final
repeat took 42 ms to first visible output with the option on. This
deliberately repetitive workload measures both changes together.
The flag was off by default because changing a prompt can change
tool selection and responses. It is now on by default;
`--no-stable-tool-context` restores the original prompt.

**OpenCode sessions gained nothing.** On December 31, 2026 OpenCode 2.6.6
worked on ten of Quench's own Python tools with Qwen4 35B A3B oQ4 and the
r12 draft on a 48 GiB M5 Max. Each tool had one wrong operator or constant
that made its test suite fail. OpenCode fixed it, then in a second message
added three docstrings and reread the file. Without the option it ran on
the live server (`260958a1`), with the option on `33780107`. Sampling was on, so
the sessions took different paths.

| | Without | With |
| --- | ---: | ---: |
| Test suite passes after both messages | 8/10 | 8/10 |
| First messages stopped at the 75 s limit | 3 | 2 |
| Uncached tokens, rendering the same 420 recorded requests both ways | 722,508 | 722,508 |

All four failed tools hit the time limit, and they were different tools
in each arm. Ten sampled tasks can only rule out a large loss. The last
row counts tokens that no earlier prompt shares, out of 14.5 million, in
requests recorded without the option. The option changed every prompt,
because it moves `execute` up from the end of the catalog, but shortened
none. OpenCode sent its 12 tools in one fixed order. It did so with two
MCP servers attached too, since it reaches them through `execute`.

It read a file again in full 22 times. Five of those results were
identical and at least 4 KB, each after an edit, a search or a shell
command, which [end reuse](server-api.md#experimental-stable-tool-context).
The saving above needs a client that reorders its tools or reads the same
file twice in a row. Agents other than OpenCode were not tested.

### Reusing a paused prompt

`tests/turn_resume_reuse_gpu.py --snapshot-only` interrupted a 24-token
reply with another request. It then resumed the reply and branched from
the original prompt, or retried it exactly on sliding caches. On Qwen4
the baseline reused 0 of 512 prompt IDs and the candidate reused all
512. First output on that follow-up took 152 and 47 ms respectively in
one observation each. The paused state grew from 73 to 135 MiB.
Qwen3.5 4B, Qwen3 0.6B, LFM3 VL 2B, Nemotron Lightning and Inkling-2
also recovered all 512 IDs. Exact retries recovered the last ID on
Gemma 4 E2B and Muse Glimmer. The candidate checked each follow-up's
output against uninterrupted generation, repeated the interruption,
and tested a cap that fit only the state required to finish the reply.
The Qwen4 parked-page test also kept all 4,732 reusable positions.
NemoChonk Nano IQ2_S went from 0 to 512 reused IDs both with and
without copied drafts. Both NemoChonk runs caused swapouts, so only
their correctness results count.

### Simulated capacity

At 65,536 positions, the [memory planner](memory-planning.md) estimated
34.03 GiB for NemoChonk 95B KS33mg, including 32.77 GiB of weights. The
simulated 48 GiB family 10 plan was tight and the simulated 128 GiB
family 8 plan fit with headroom. Actual M2 Ultra limits, output parity
and speed remain unverified.

## Local coding calibration

December 29, 2026, 48 GiB M5 Max. The [coding calibrator](commands.md#choose-a-model-for-coding)
ran [four repairs](evaluation.md#graded-file-repairs), suite `6e6c508eb6e9`,
with Muse Glimmer 1.5 30B Quench4 and its INT4 assistant. BF16 KV and
prefill, 2,048-row chunks, 32,768 positions, DFlash2 capped at 16 rows,
early prefix checkpoints and background deferral. Greedy requests,
384 output tokens each, no client effort setting. The server planned
18.00 GiB of Metal allocation.

A first run tried both copies alone and the assistant. Copies alone
solved 2/4 at xhigh and 4/4 at low, but the Mac warmed to fair.
Two assistant launches and the final copies baseline missed the thermal
gate. The tool refused to write a profile. In the two usable assistant
runs it solved 4/4 at low and 2/4 at xhigh.

The repeat held the installed assistant fixed (`--require-draft`) and
allowed 28 seconds between processes plus time to return to nominal.
Fresh servers ran xhigh, low, low and xhigh, with an eight-token primer
outside the timed region. Client time includes every graded request
and all four tasks, even misses.

| Reasoning | Passed per run | Seconds per run | Seconds per success | Output IDs per run | Cached prompt IDs per run |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native (xhigh) | 2/4 | 21.21, 21.28 | 10.62 | 2,658 | 19,908 |
| Auto (low) | 4/4 | 15.63, 15.75 | 3.92 | 1,679 | 22,609 |

The first valid tool result on each repair took 1.05–1.76 s at xhigh
and 0.54–1.30 s at low. The native setting hit the per-request output
limit on both single-file calibration tasks. Both modes repaired the
conflict and changed both files on the retry task. All four timed runs
had nominal thermal endpoints, normal pressure and zero swap-outs.
Sampled process footprint peaked at 1.49 GiB. This excludes much of the
mapped model, so use the Metal plan for fit. The target's `SHA256SUMS`
digest starts `24a70e8f54c6`, the assistant's HF revision `1966a87abdb3`,
and the server's SHA-256 `3994a9989dd2`.

A separate `optimize --workload coding --serve` process loaded the
private test profile. Its catalog confirmed low reasoning, 16-row
DFlash2, BF16 KV and 32,768 positions. It solved the conflict case
after a 10,727-token opening prompt with the earlier review
(`--history .`, prefix digest `3fea1d8a05b0`). The four short tasks
alone cannot establish a general coding default. The user must opt
into calibration before Quench uses this selection.

In a separate longer replay, each fresh server solved both held-out
tasks after the same review, with a 10,727-token opening request on
the conflict task and 10,739 tokens on the retry. Seed 117, greedy,
384 output tokens per request, order xhigh, low, low, xhigh. This
control disabled parking and keep-warm, and omitted the extra prefix
and deferral flags. Output counts for the two tasks together were
1,295 at xhigh and 815 at low. Full output IDs repeated within each
setting (SHA-256 prefixes `2982eb068441` and `8ba467be0e59`). Pressure
was normal and swap-outs stayed at zero. All four runs had fair thermal
readings, so they count for correctness and tokens only.

An unassisted mlx-lm run with the same Glimmer weights and low
reasoning did not finish the four repairs within the 150-second
comparison limit. It provides neither a score nor a speed ratio.

### Controls on other models

Use the [paired report check](evaluation.md#graded-file-repairs) on
isolated runs, and check prompt hashes and full output IDs from the
native recordings separately. No calibrated plan was saved for the
following checkpoints.

**Qwen3.5 4B.** A second comparison used oMLX 0.8.5 with the
[original weights](#short-verification-blocks-on-mlx-4-bit-weights)
and the same greedy repairs at 384 output tokens per turn. Quench
used automatic reasoning, BF16 KV and prefill, copies and 8,192
positions. oMLX used `enable_thinking=false`, a fresh paged cache
and one concurrent request. Fresh servers in Quench, oMLX, oMLX,
Quench order all passed cartons and overlap only. Output counts per
run were 1,396 and 1,461 respectively. Sampled peak process footprint
was 3.18 and 4.05 GiB respectively, pressure normal, zero swap-outs.
All four had fair thermal readings, ruling out a timing comparison.

**Qwen4.** In a preliminary single pass on `9c4d2476`, the 35B-A3B
abliterated oQ4 checkpoint with its built-in MTP head passed three
repairs at both native and automatic reasoning. Both missed the
two-file retry, with 926 and 697 output tokens across the four tasks.
BF16 KV and prefill, 8,192 positions, 2,048-row chunks, greedy,
384 output tokens per turn. Both runs were warm enough to exclude
timing. The separate full step workflow stopped when Qwen4 requested
both the ring file and an unrelated file.

For the [selection probes](server-api.md#experimental-qwen4-reasoning-budgets),
use `tests/step_reasoning_test.py MODEL_ID --selection-only` on a fresh
server with the r12 DFlash2 assistant capped at four rows and
`--step-reasoning`. Temperature 0.6, 4,096 output tokens, three seeds
for each of four files. Both builds scored 6/12 in steps mode (1,418
output IDs) and 5/12 with unlimited reasoning (3,858). All 24 file
choices, prompt hashes, output IDs, reuse counts and stop reasons
matched across builds. Steps missed two choices where unlimited
succeeded. See the [follow-up with a file lookup reminder](#qwen4-file-selection).

**Qwen3.8 27B 4-bit.** HF revision `b935172e4bb5`. Same short
repair settings as [Qwen3.5](#multi-turn-file-repairs), suite
`6e6c508eb6e9`, fresh processes in stock, candidate, mlx-lm and
reverse order. The four native recordings matched on every prompt
hash, output ID, reuse count and stop reason (combined SHA-256
prefix per run `9fa412b13df7`). Each produced 1,416 output IDs.
Each mlx-lm run produced 1,406.

The strict workflow score was 0/4 on both Quench builds and 1/4 on
mlx-lm, in both orders. Replaying each recorded tool call into a
fresh project, checking its return value and testing all inputs on
the final files gave a different picture. Quench fixed both overlap
and cursor, then explained the patch instead of replying `FIXED`.
mlx-lm fixed and confirmed cursor only. The remaining attempts used
all twelve turns. Neither server qualified. Pressure stayed normal,
with no swap-outs. Five runs had at least one fair thermal endpoint,
so the times are excluded.

## Qwen4 file selection

December 29, 2026. On the [same Qwen4 checkpoint and settings](#controls-on-other-models),
the original selector often chose a header before an implementation.
Forcing one tool call prevented extra reads but left the steps score
at 6/12. Changing the tool description reached 11/12. Several short
reminders after the list reached 12/12. The selected reminder asks the
model to match the full path and extension and respect a request for
one file. It contains no file names, suffixes or language examples.

The unchanged `tests/step_reasoning_test.py` passed with BF16 KV and
prefill, 8,192 positions, 2,048-row chunks and r12 DFlash2 at four
rows. The page and ring repairs passed both initially and on retry,
including 65,537 and 8,256 inputs per pass respectively. Both modes
made one correct read and reported the right count. The edits and
retries matched across modes.

With `--step-reasoning`, both arms see the reminder. On the twelve
alternating selection pairs at temperature 0.6, steps passed 12/12
(723 output IDs including 349 reasoning IDs, 3.444 s). Unlimited
passed 12/12 (732 including 358, 3.498 s). Only one step hit the cap.
Times sum local HTTP calls after warmup in a single run. Thermal
endpoints were nominal, pressure normal and swap-outs zero. Sampled
peak process footprint was 1.71 GiB, excluding most mapped weights.
These are quality checks, insufficient for a speed claim.

On a fresh server without the flag, the request-level `"steps"`
option also passed 12/12. Plain `"unlimited"` repeated the original
5/12 and matched all twelve pre-change prompt hashes, output ID
sequences and finish reasons. The reminder adds 35 prompt tokens
in the measured Qwen4 navigation requests.

The twelve probes informed the wording. A separate check alternated
source and header requests for four different modules in a different
directory, with two seeds each. Both modes returned 8/8 sources and
8/8 headers, one call each. The plain unrestricted control also
passed all 16. This small read-only catalog does not qualify larger
agent sessions.

A separate oMLX 0.8.5 server used the same local checkpoint, user
messages, tool definitions and seed values. It passed both greedy
lookups and 6/12 sampled selections (1,695 completion tokens,
16.167 s for the twelve local HTTP calls after warmup, one client).
It used a fresh paged cache, its own template and sampler, and no
Quench reminder or DFlash2 assistant. The prompt lengths differed by
four tokens from unmodified Quench. Thermal endpoints were nominal
with normal pressure and zero swap-outs. The different prompts and
outputs preclude a matched-token speed comparison.

## Short verification blocks on MLX 4-bit weights

December 29, 2026, 48 GiB M5 Max, macOS 27.3 (26C62). Against `9c4d2476`,
specializing the BF16-scale Q4 kernels cut Gemma 4 E2B verification time
by 37% at two rows and 27% at three. Drafted replies gained about 1%.
The kernels cover 1–2 and 3–4 verification rows. Ordinary one-row decode,
5–8 rows, FP16 scales and packed GGUF use their existing kernels.
The stock and candidate Metal libraries had SHA-256 prefixes
`cae8da99a603` and `b0def4f4f1f2`.

**Gemma 4 E2B.** Four fresh processes in stock, candidate, candidate,
stock order. Both builds ran `gemma4_draft_bench` with
`GEMMA4_BENCH_IDS` pointing at a fresh file for each process,
`GEMMA4_BUILT_IN_COSTS=1`, 8-ID copies and the five prompts from
[the draft test](../tests/gemma4_draft_test.py) (review, code, prose,
math and JSON, input file SHA-256 prefix `923624bd44df`). The target was
`gemma-4-e2b-it-4bit` with `gemma-4-E2B-it-assistant` (assistant weight
SHA-256 `93682eb1c97639d18f007704dc880bd74cbe530adaf7b1bb561213863fdad2a6`).

After a 1,458-ID prefill, each process measured nine wall times per width
after two warmups. The two stock medians for two rows were 7.28 and
7.33 ms, the candidate's 4.60 and 4.61 ms. Three rows went from 7.39
and 7.41 to 5.37 and 5.41 ms. Across both builds one step took 3.98–4.00 ms,
five rows 7.67–7.72 ms and eight 8.18–8.27 ms.

Plain, copies and assistant plus copies rotated within each process.
Each reply had 96 IDs, greedy or sampled (temperature 1, top-p 0.95,
top-k 64, seed 7). Rates count 95 IDs after the first in each reply
over summed decode wall time. Greedy with the assistant went from 286.7
and 285.7 to 290.2 and 289.8 IDs/s. Sampled went from 277.5 and 273.0 to
279.2 and 277.5. All 30 replies per process matched across builds
(output file SHA-256 prefix `c8afe78eb32d`). Draft acceptance stayed at
104/233 greedy and 124/276 sampled. Peak footprint was 3,111–3,113 MiB
(`time -l`). In run order, whole-process wall times were 12.61, 12.62,
12.61 and 12.85 s. User plus system CPU times were 1.77, 2.03, 2.17 and
2.19 s. The changed C and Metal source in `step_ops` and `gemma4_step`
went from 19,552 to 19,759 cl100k tokens. The separate state test
matched all 822 IDs in 12 replies
across plain, drafts with copies and three-token drafts, including
parking, resume, reuse and cache wraparound.

**Shared kernels.** Synthetic BF16 inputs, Q4 group 64, NumPy seed 35504.
Query, key and GLU used K = 2,560 and N = 8,192/1,024/9,216 (Qwen3.5 4B)
or K = 1,024 and N = 2,048/1,024/3,072 (Qwen3 0.6B). In the candidate
library only the kernel name changed between A (eight-row capacity) and
B (two or four). One warmup ABBA preceded ten timed ABBAs, 16 dispatches
per submission. All 12 cases matched every BF16 output and preserved the
guard. Median paired A/B GPU time ranged from 1.79–2.20× at two rows and
1.42–1.65× at four. Wall ratios including encoding and wait were 1.23–1.95×
and 1.15–1.54×. These isolate kernels, with no Qwen drafting speed claim.

**Plain greedy control.** The [competitive check](benchmarks.md#competitive-regression-checks)
used `--prompt 1024 --tokens 96 --rounds 4` on the tokenizer rename task.
Fresh processes rotated, with no drafts or tuning, one BF16 prefill chunk
and BF16 KV in Quench. Timings use Quench's second request and mlx-lm
after a one-ID warmup. Total is time to first ID plus 95 IDs of decode,
excluding load. Times and rates are warm medians for stock then candidate.

| MLX 4-bit target and weight SHA-256 or HF revision prefix | First ID (ms) | Decode (IDs/s) | Total (ms) | Native peak process GiB, both builds |
| --- | ---: | ---: | ---: | ---: |
| E2B `038e39a37a76` | 81.0 / 80.6 | 250.5 / 250.7 | 460 / 459 | 1.43 |
| Qwen3.5 4B `5fb9acd02468` | 157.0 / 157.2 | 182.5 / 187.1 | 680 / 665 | 2.61 |
| Qwen3 0.6B HF `73e3e38d9813` | 24.2 / 24.2 | 604.2 / 607.8 | 181 / 181 | 0.32 |

All cold and warm native IDs matched. Thermal state rose to fair in
Qwen3.5 round two, excluding the round from timing. Retained runs had
nominal thermal endpoints, normal pressure and no swap-outs. All native
paired median times passed the 5% regression limit. With Python 3.15.3,
MLX 0.32.5 and mlx-lm `0.32.3.dev8+g0d4d3d04f`, only E2B matched all
96 IDs (43.7 ms first ID, 190.5 IDs/s, 543 ms total). The Qwen models
shared only 21 and 20 initial IDs with mlx-lm, so neither supports a
matched-output speed comparison.

**Multi-turn control.** Repeating [the repairs](#multi-turn-file-repairs)
on Qwen3.5 4B in order stock, candidate, mlx-lm and then the reverse,
every run passed the same two tasks. The four Quench runs matched every
prompt hash, output ID, reuse count and stop reason. The suite took
7.36 and 7.47 s on stock, 7.34 and 7.44 s on the candidate and 9.61
and 9.74 s on mlx-lm. Output counts stayed at 1,396 in Quench and 1,230
in mlx-lm. Nominal thermal endpoints, normal pressure, no swap-outs.

**Numerical checks.** Gemma passed all 3,759 synthetic checks. On E2B
and Qwen3.5 4B the decode-versus-row test passed at 27, 600 and 3,000
prompt IDs (64 steps each, largest mean KL 0.00104). Copies matched
plain IDs on repeated text and zeros. The Qwen3.5 synthetic test failed
before the [packed Q5 fix](#packed-q5-projections). Running every comparison through the end for diagnosis left the
same three failures on stock and candidate. For packed Q5_K projection
the relative RMS error was 0.006749 against 0.005244 on row kernels,
for Q5_K GLU 0.009477 against 0.007778 and for Q5_1 projection
0.006050 against 0.005431. These paths do not use the new kernels.
All Q4 widths, saved convolution states, packed NVFP4 and attention
checks passed. The test limits are unchanged.

## Packed Q5 projections

December 29, 2026. Repeated the three failures above on `e1cdbbc5`.
The offset in a packed column can amplify the error from rounding
the product of the residual and its normalization weight to BF16.
The Q5_K and Q5_1 project, gated feed-forward and convolution kernels
now form this product in FP32 in the dot product. If an expert already
reused the residual buffer, they use the saved weighted row.
No extra dispatch or intermediate buffer is needed.

| Largest relative row RMS error against float64 | Before | After | Reference row kernel |
| --- | ---: | ---: | ---: |
| Q5_K projection | 0.006749 | 0.003043 | 0.005244 |
| Q5_K GLU | 0.009477 | 0.004165 | 0.007778 |
| Q5_1 projection | 0.006050 | 0.003427 | 0.005431 |

The original limits and random fixtures are unchanged. The synthetic
1,024 × 1,536 cases above and new exact cancellation and saved-row
checks passed in `make qwen35-step-test` (13,931 checks). Gemma passed
3,759/3,759. The real MLX Qwen3.5 4B and Gemma 4 E2B decode comparisons
also passed at 27, 600 and 3,000 prompt IDs. These are controls for
shared kernels. The Q5 measurements use synthetic packed blocks.

## Multi-turn file repairs

December 29, 2026. [Four repairs](evaluation.md#graded-file-repairs) on
`9c4d2476`, suite `4a0893cb88b5`, with the same local weights in Quench
and mlx-lm `0.32.3.dev8+g0d4d3d04f`. One process at a time in order
Quench, mlx-lm, mlx-lm, Quench. An eight-token warmup preceded the four
tasks. Greedy, 384 tokens per request, one request at a time. Both servers
kept their own templates and caches. Thinking off (Qwen3.5 used
`--reasoning-budget auto` in Quench, `enable_thinking=false` in mlx-lm).
Quench used 8,192 positions, BF16 KV and prefill, chunk 2,048, copies,
no autotuning, parking or keep-warm. Normal pressure, nominal thermal
endpoints, zero swapouts. Wall time includes the missed tasks.

| Model and server | Passed per run | Output tokens per run | Seconds for the suite, both runs | Peak sampled process GiB |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B MLX 4-bit, Quench | 0/4 | 1,279 | 3.20, 3.22 | 1.64 |
| Same, mlx-lm | 0/4 | 1,225 | 8.18, 8.01 | 3.35 |
| Qwen3.5 4B MLX 4-bit, Quench | 2/4 | 1,396 | 7.39, 7.36 | 3.18 |
| Same, mlx-lm | 2/4 | 1,230 | 9.69, 9.70 | 4.85 |

Both E2B servers often dropped indentation and exhausted all twelve
turns. A preliminary Quench run without the explicit four-space reminder
also missed all four. Both Qwen servers passed the two calibration tasks
and missed both held-out tasks. Their generated calls differed, so the
times describe these sessions only. Neither model earned a recommendation
for repairs from this trial.

## Neutrino-2, not merged

**Dropped on December 29, 2026.** Neutrino-2 is Fermion Research's compressed Inkling-2-Mini. An adapter that reads its own weight file ran, but failed a locked accuracy test, so Quench doesn't support the model. The code was never merged.

The reference is mlx-vlm's Inkling-2 on the CPU with the packed weights decoded to 32 bits. BF16 rounding moves this model far more than Inkling-2, so the limits were set from reference runs with rounding added.

- **First test, failed.** One text showed 0.89 of the difference that leaving out the low-rank corrections of attention makes, with a limit of 0.5. The error of a layer was up to 2.71 times that of the rounded reference, with a limit of 2.
- **The rules were wrong in part.** One near tie between two experts, in one of 32 steps, held 91% of the 0.89. A reference that rounds everything a BF16 engine rounds failed the layer limit too, with 2.19 to 2.34.
- **Second test, failed.** The rules were corrected and committed, and then three texts were added that no run had seen. Four correct reference runs passed and five planted mistakes failed. Quench met every limit except one: the share in layer 17 over all three texts was 0.52, with a limit of 0.5.

| Text | Mean KL, of the worse rounded run (limit 2) | Worst layer visit (limit 2) | Share at the first visit (limit 0.5) |
| --- | ---: | ---: | ---: |
| Short chat | 1.30 | 1.12 | 0.11 |
| German letter | 1.04 | 1.15 | 0.03 |
| Story | 1.16 | 1.12 | 0.01 |

The 0.52 may be chance. Its sign is the opposite of missing corrections, the other eleven layers stayed at 0.13 or less, and in layer 17 correct reference runs also reach 0.69 on single texts. It was still a failure under rules fixed beforehand, on the last run agreed on, so the result stands.

**Measured on a 48 GiB M5 Max.** 2,048 prompt IDs took 1.0 s and replies ran at 78 IDs/s, with 7.18 GiB planned at 65,536 positions. Inkling-2-Mini from MLX 4-bit wrote 88 IDs/s from 18.11 GiB. On the kernels for older GPUs, run on the same Mac, the output was right, but 47 prompt IDs and 32 more took 42 s.

**To take it up again,** find what differs in layer 17 before running another text, and judge it by the sign of the share as well as its size. The model's Fermion Community License 1.1 also has terms of its own for commercial use, attribution and training on its output.

## Gemma 4's own draft models

**Added** on December 29, 2026: Google's `gemma-4-*-it-assistant` as a [draft model](google-models.md#draft-model) for all five sizes, from GGUF (`mtp-gemma-4-*.gguf` in Q8_0) or safetensors. `quench serve` uses it unasked for GGUF targets, which wrote 44 to 71% more tokens a second. For MLX targets it is an option.

48 GiB M5 Max. Prompts: a review of a document (1,458 IDs), code (34), prose (22) and math with thinking (59); the 31B ran the first two, the 12B and 26B-A4B from MLX the first three. The two rows marked * ran later, with the step costs that are built in; the others used costs measured in the same run. Each reply was written with no drafts, with copies only and with the draft model and copies, alternating in one process. Tokens per second over all prompts:

| Target, IDs per reply | Greedy: none / copies / draft | Sampled: none / copies / draft | Accepted, greedy; sampled |
| --- | ---: | ---: | ---: |
| E2B GGUF*, 160 | 151.1 / 153.4 / 228.6 | 145.2 / 144.8 / 208.6 | 281 of 466; 253 of 464 |
| E4B GGUF, 160 | 94.9 / 95.5 / 158.7 | 93.0 / 92.9 / 151.0 | 340 of 583; 323 of 572 |
| 12B GGUF, 112 | 48.3 / 46.4 / 77.2 | 47.9 / 47.6 / 74.3 | 266 of 381; 253 of 390 |
| 26B-A4B GGUF, 128 | 86.3 / 89.6 / 147.4 | 86.4 / 86.2 / 138.5 | 327 of 496; 316 of 489 |
| 31B GGUF, 64 | 21.7 / 20.1 / 33.1 | 21.2 / 20.7 / 33.2 | 68 of 93; 70 of 105 |
| E2B MLX, 160 | 226.6 / 223.1 / 236.4 | 229.2 / 214.6 / 239.3 | 156 of 328; 204 of 417 |
| E4B MLX*, 128 | 89.3 / 88.9 / 97.7 | 91.3 / 91.9 / 105.2 | 125 of 228; 167 of 331 |
| 12B MLX, 96 | 60.5 / 59.2 / 66.7 | 59.9 / 58.4 / 62.6 | 104 of 193; 114 of 243 |
| 26B-A4B MLX, 96 | 133.2 / 129.7 / 128.5 | 122.9 / 128.0 / 128.0 | 124 of 212; 81 of 143 |

These are single runs. With nothing to copy, a reply with copies does the work of a plain one, and the two differed by up to 13%, so the MLX totals are close to the noise. Prose gained least: 92.9 to 121.5 on E4B GGUF, 147 to 145 on E2B GGUF and 246 to 237 on E2B MLX. Greedy, E4B MLX gained on math only (79 to 213) and lost 6 to 15% on the others. The largest loss was the review on the 26B-A4B MLX, 130 to 107. The prompts have almost nothing to copy (7 IDs in all), so they don't show what copies add.

**The formats differ in what a checked block costs.** Milliseconds:

| Target | Plain step | 2 / 3 / 5 / 8 rows | 1 / 2 / 4 / 7 draft steps |
| --- | ---: | ---: | ---: |
| E2B GGUF | 5.20 | 5.29 / 5.52 / 6.81 / 9.93 | 0.47 / 0.82 / 1.43 / 2.37 |
| E4B GGUF | 8.91 | 9.09 / 9.35 / 11.59 / 18.64 | 0.47 / 0.84 / 1.49 / 2.42 |
| 12B GGUF | 19.75 | 18.63 / 23.40 / 33.34 / 51.02 | 1.31 / 2.45 / 4.69 / 7.89 |
| 26B-A4B GGUF | 9.99 | 11.26 / 12.33 / 15.22 / 21.77 | 1.22 / 2.20 / 4.31 / 7.35 |
| 31B GGUF | 43.71 | 47.03 / 78.58 / 102.83 / 152.01 | 1.41 / 2.79 / 5.51 / 9.09 |
| E2B MLX | 4.25 | 8.17 / 8.95 / 9.43 / 9.99 | 0.45 / 0.95 / 1.70 / 2.79 |
| E4B MLX | 10.08 | 14.86 / 16.04 / 16.62 / 17.09 | 0.50 / 1.04 / 1.63 / 2.98 |
| 12B MLX | 16.72 | 29.90 / 35.70 / 39.40 / 37.34 | 1.25 / 2.22 / 4.34 / 7.89 |
| 26B-A4B MLX | 7.38 | 11.53 / 12.42 / 14.90 / 19.32 | 1.21 / 2.23 / 4.27 / 7.34 |

These measurements predate the [short verification kernels](#short-verification-blocks-on-mlx-4-bit-weights). In this run, adding a second row to a plain MLX step with the [decode kernels](google-models.md#decode-kernels) made it 1.5 to 1.9 times as long. A GGUF target has no such kernels and a second row costs it little. The number of tokens to draft comes from a line fitted to these times. For E2B GGUF and E4B MLX the engine still has the estimates that they were timed with. In plain steps for a draft, a row and a block, those are 0.09, 0.18 and 0 against 0.06, 0.15 and 0 measured, and 0.09, 0.065 and 0.95 against 0.04, 0.033 and 0.50. The engine therefore drafts less there than it should. With the built-in costs, E4B GGUF went from 88.1 to 146.5 greedy and 88.9 to 140.9 sampled, and the 12B GGUF on two prompts from 48.7 to 74.4 and 47.3 to 74.0.

**Correctness.** All 64 greedy and sampled replies in the table had the IDs of plain decoding, and so did 12 more of the second run. On E2B MLX and E4B GGUF, so did 12 replies each with reuse, parking, pausing, a full context and a wrapped sliding window, also with at most three drafts and no copies. `quench-server` gave four equal replies each with E4B and 12B GGUF, one of them about a picture. A sampled reply draws once per token from Gemma's own scores and keeps a draft only if it is the drawn token, so its distribution can't change. Without a draft model, E2B MLX and E4B GGUF gave the same IDs with the same scratch memory as `47588f8b`, at 230 against 230 tokens/s and 105 against 104.

**The draft against 32 bits.** A NumPy program repeated four draft steps for each target from the same caches and hidden rows. The first choice was equal in 35 of 36 steps. The other, on E2B, was a tie within 0.014. Scores were off by 0.05 to 0.16 rms with the larger drafts and 0.15 to 0.82 with those of E2B and E4B.

Tried on E2B on the CPU in 32 bits and left out:

- **The cluster head** in Google's files for E2B and E4B. At least one and two drafts were accepted in 49 and 24% of places in prose, against 51 and 24% with the full head; in code 73 and 54% against 78 and 61%.
- **4-bit drafts.** Accepted less often than 8-bit ones: in code 73 / 47 / 33 / 27% for at least one to four drafts against 80 / 63 / 50 / 47%. 8 bits gave the acceptance of BF16.
- **Gemma's hidden row before its last norm** as the draft's input. Clearly worse.

Not run: the 31B from MLX, a target with 8-bit weights, and any Mac but the M5 Max.

## Dory2.0 on NVIDIA's NVFP4 files

**Built.** [Dory2.0](dory2.md) loads NVIDIA's NVFP4 checkpoint directly. December 29, 2026,
48 GiB M5 Max. Errors are against a 32-bit NumPy reference.

NVFP4 matrices keep their codes. MXFP8 matrices become Q8_0, which existing kernels read.
To see what that costs, the reference ran the first 100 tokens of a 160-token reply with
each of Quench's differences:

| Reference with | Scores off by, median token | Worst token |
| --- | ---: | ---: |
| BF16 rounding around every projection | 0.028 rms | 0.17 |
| Q8_0 in place of MXFP8 | 0.040 | 0.55 |
| Both | 0.052 | 0.70 |
| Quench on the GPU | 0.051 | 0.79 |

The worst token is the same one in every row, and also when random noise of 2⁻⁹ is added
to the reference (0.10 to 0.13). Its first choice never changed. A kernel that reads MXFP8
as it is would remove the larger part.

Not built:

- **Caching only the last pass.** The config has a mode for it, and it would cut keys and
  values from 60 to 24 KiB for each position. Earlier passes then see only the tokens
  of their own chunk, so a reply depends on how the prompt was split. Quench refuses the mode.
- **Requantizing the BF16 release.** The [BF16 loader](dory2.md) has synthetic
  coverage only. The published 7.67 GiB checkpoint was not run. NVIDIA's
  NVFP4 release already specifies which matrices stay at 8 bits.

## Pictures for every Gemma 4 size

**Added** on December 29, 2026. E2B and E4B read pictures, and all five sizes read them [from GGUF](google-models.md#image-projectors-for-gguf) with the published `mmproj-BF16.gguf` of `unsloth`. With it the 12B also takes sound and video from GGUF. Before, only MLX files of the 12B, 26B-A4B and 31B had an image encoder in Quench. Run on the 48 GiB M5 Max with 4-bit MLX files (E2B, E4B, 12B, 26B-A4B) and `Q4_K_M` GGUF files (all five).

**The projector files against MLX.** Every tensor that MLX keeps in BF16 is equal: 657 each for E2B and E4B, 355 for the 26B-A4B and 8 for the 12B. The others are 4-bit in MLX and within a quantization step (correlation 0.993 or more). There was no MLX file of the 31B to compare. The files store patch matrices as red, green and blue planes, and the 12B's position table by axis first. Read without reordering, the 12B's patch matrix has no correlation with MLX's.

**Encoders against transformers 5.27.1 in 32 bits on the CPU**, from the same pixels, for pictures of 16 × 17, 9 × 30, 31 × 9 and (on the CPU only) 1 × 5 tokens:

| | Relative error | Lowest cosine of a row |
| --- | ---: | ---: |
| E2B, MLX / GGUF | 0.0021 / 0.0017 | 0.9999975 / 0.9999983 |
| E4B, MLX / GGUF | 0.0021 / 0.0017 | 0.9999974 / 0.9999983 |
| 12B, MLX / GGUF | 0.0032 / 0.0034 | 0.9999849 / 0.9999805 |
| 26B-A4B, MLX / GGUF | 0.0021 / 0.0017 | 0.9999974 / 0.9999983 |
| 31B, GGUF | 0.0017 | 0.9999984 |

These are the highest errors with all work on the CPU. With the projections on the GPU no error was above 0.0021. The 12B's always run on the CPU. Most of the difference is the rounding of the result to BF16.

**Replies through a real server.** Each file got nine or eleven requests: two shapes with their colours, the next turn about them, a drawn number, two pictures in both orders, a picture after 2,000 tokens of text, a photo of a dog, and plain text before and after. The 12B also transcribed speech and described a video. All nine files named the shapes, colours, number and dog correctly when asked about one picture. The harder requests showed limits of the models:

- **Two pictures.** E4B and the E2B GGUF called the red circle above a blue square the flag of Japan or Ukraine, and the E2B MLX file described both pictures when asked for the second. The 12B, 26B-A4B and 31B were right.
- **A number after a long text.** E4B wrote 42771 instead of 4271. The 26B-A4B in 4-bit MLX talked about the text instead, as it did before this change. The others were right.
- **The reference agrees.** transformers' own decoder layers in 32 bits, with the unpacked MLX weights and reading the prompt and reply, choose the same token at all 88 places in four replies each of E2B and E4B, the wrong ones included.
- **Pink.** The 12B in 4-bit MLX called the circle pink, before this change too. The GGUF file, whose projections are in BF16, said red.

**What stayed the same.** Against `47588f8b`: the encoder outputs of the MLX 12B and 26B-A4B for three pictures are equal byte for byte, and so are the 12B's 275 rows of speech. Replies of the 26B-A4B to seven requests with and without pictures are equal, and those of the 12B to two. 64 greedy IDs after a prompt of 701 IDs are equal on E2B (MLX and GGUF), E4B and the 12B.

**Without a valid projector.** With none, or with E4B's beside E2B, the server doesn't list `image_input`, refuses a picture with status 400 and answers text.

**Left out:**

- **Audio for E2B and E4B.** They have a separate audio encoder, which is in the projector file too.
- **Video for all but the 12B.** Not tried.
- **Quantized projectors.** The encoder unpacks one matrix at a time and keeps none, so a smaller file would save disk space and no memory.

Not run: the 31B from MLX, projectors in F16 or F32 on a real model (made-up files pass), and any Mac other than the M5 Max. Speed was not compared.

## Which experts to keep in memory

**Dropped.** The [expert store](ssd-experts.md#how-it-works) keeps the experts that
replies used last, and what a prompt brings in is replaced first. Counting how
often an expert is used, and the rule of
[inferrax](https://github.com/erfanzar/inferrax/blob/a44f43d/src/experts.rs), were replayed against it on December 29, 2026.

The picks are from `NemoChonk-95B-A7B-KS33mg-quench` on the 48 GiB M5 Max: three
coding and three chat sessions, 37 replies, 12,168 output IDs and 55,768 new
prompt IDs, greedy, with copied drafts. They ran through `src/expert_store.c`
in one go, without reading ahead and without the SSD. With 26 GiB that counts
9,302 reads for replies where the engine made 9,379, and 42,636 for prompts against
47,862, because the engine also reads ahead.
"4-bit" takes the same picks and gives every expert the 3,264 KiB it has in the oQ4e
file, 44.6 GiB in all. The table has the change in reads against the store
([all runs](../benchmarks/expert-keep-rules-2026-12-29.csv)).

| Experts in memory | The store misses, replies | Fading counts, replies / all | inferrax, replies / all | Best possible, replies / all |
| --- | ---: | ---: | ---: | ---: |
| 8 of 30.2 GiB | 17.55% | −3.3 / −2.3% | +7.4 / +7.5% | −59 / −41% |
| 15 of 30.2 GiB | 4.88% | −2.2 / −0.9% | +2.7 / +7.4% | −67 / −41% |
| 22 of 30.2 GiB | 0.89% | −0.1 / +0.3% | −10.8 / +3.9% | −65 / −45% |
| 26 of 30.2 GiB | 0.27% | −0.1 / −0.1% | −15.1 / +12.8% | −66 / −53% |
| 12 of 44.6 GiB, 4-bit | 13.42% | −4.8 / −2.8% | −3.4 / −0.2% | −59 / −37% |
| 19 of 44.6 GiB, 4-bit | 5.28% | −2.1 / −0.8% | −3.4 / +6.6% | −65 / −36% |
| 27.2 of 44.6 GiB, 4-bit | 1.53% | −0.3 / +0.3% | −7.7 / +12.3% | −62 / −40% |

"Replies" counts experts and "all" the bytes read for replies and prompts.

- **Fading counts.** A use counts half after 32 tokens. That is close to "used last",
  and slower fading is worse: at 512 tokens replies read 38% more with 8 GiB and 46% more with
  15. An unfinished study of December 22 found the same with other sessions.
- **inferrax's rule.** Two queues, with the rarest of 16 experts leaving first. It keeps more of
  what replies use when most experts fit, but lets prompts push out more. With 26 GiB
  replies spent 3% of their time waiting for the SSD, so 15% fewer reads would hardly show.
- **Its queues with the store's rule for prompts** read 2.1% fewer to 5.7% more bytes.
- **Robust.** Sessions in reverse, each from an empty store, or with 32 experts read ahead per
  layer gave the same picture for the three rules tried (half after 64 tokens, inferrax's, and the mix).
- **Best possible** knows every later pick. The room it shows needs a prediction of the
  next picks, not another count of past ones. [Guessing them from the layer before](#december-25-2026-experts-on-the-ssd) did not pay.

Counts only: no reply was timed under another rule. One model and scripted sessions.

## Inkling-2 companions: DSpark drafts and images

**Added** on December 29, 2026. Inkling-2 Mini GGUF files take [DSpark drafts and an image encoder](runtime.md#companions-of-inkling-2) from `companions/`, and the MLX model reads images with its own vision tensors. Everything ran on the 48 GiB M5 Max with `UD-IQ2_XXS`, `dspark-Inkling-2-Mini-Q8_0.gguf` and `mmproj-BF16.gguf` at revision `8078d149`, and the 4-bit MLX model.

**The files, on the CPU**

- **The draft is the MLX one.** Its norms, the joint projection, 200,058 rows of the Markov embedding and the mask equal `mtp.safetensors` bit for bit. The 27 projections in Q8_0 are off by 0.5 to 0.6% (relative RMSE).
- **The image encoder is too.** All 422 tensors equal the MLX vision tower, the patch weights after reordering.
- **Encoder.** For five images of 1 to 96 tokens, one with transparency, the features are within 0.18% of mlx-vlm's in 32 bits on the CPU, for both files. That is BF16 rounding. The opaque pixels equal the reference processor's. Half-transparent ones are off by at most one level of 255. `make inkling2-vision-oracle` repeats this.
- **Time.** The encoder takes 0.30 to 0.41 s for 52 to 96 tokens, and 0.84 to 1.00 s for 493. The CPU alone needs 1.04 to 1.08 s for those. Both give the same features.

**Drafts from GGUF.** Greedy replies of 320 IDs, tokens per second in two fresh processes each, in opposite order:

| Prompt | DSpark and copies | Copies | No drafts | DSpark run: drafts accepted |
| --- | ---: | ---: | ---: | ---: |
| Prose | 98.0, 97.4 | 90.4, 90.5 | 90.8, 90.2 | 174 of 374 |
| Repeating code with a change | 147.1, 141.6 | 110.7, 109.4 | 88.3, 87.9 | 240 of 317 |
| Reasoning | 115.2, 109.5 | 90.2, 90.1 | 90.3, 90.4 | 223 of 432 |

DSpark is the default for GGUF, as for MLX, because it was fastest on all three. It adds 0.70 GiB to the plan at 65,536 positions.

- **Same replies, up to ties.** Prose and code equal the reply without drafts. The reasoning reply parts at ID 281, with DSpark and with copies alone, where the two choices score 28.000 and 27.875. Steps of several rows round differently from steps of one.
- **Kept state.** A conversation that was parked goes on with the same IDs and draft counts as one that wasn't. So do a repeated prompt, one after a cancelled reply and a paused turn. Against an engine that reads everything again, two continued replies part where both choices have the same score.
- **MLX replies are unchanged.** Two prompts of 320 IDs, with DSpark and with copies alone, gave the IDs and draft counts of `47588f8b`. The Metal library is the same file.

**Images through the server.** One `quench-server` ran the MLX model and found the GGUF one through `--models-dir`. The images are drawings of a red house with the number 47 on it.

- **Replies.** Both models read the 47 in five images, among them a transparent one and a large one that was streamed. They said that a black image of the same size as another shows no number, told two images apart, and answered a question about an earlier one. Every prompt had the expected number of tokens.
- **Conversations.** A text conversation of about 2,800 tokens went on after an image request with the same reply, from its parked state. A repeated image gave the same reply and reused no tokens.
- **Drafts.** Three GGUF replies about images were the same with DSpark and with copies alone. In eight short image prompts, four for each model, 49 to 63% of the drafts were accepted, copies included. These replies were not timed against each other.
- **Memory.** With drafts, 8,192 positions and 1,024-row chunks the GGUF model planned 9.195 GiB without the image buffers, and Metal had 9.199. The encoder's own 0.16 GiB is planned but was not measured.

**Not built**

- **Unpacking the draft to BF16.** Q8_0 projections run as they are in the file. BF16 copies would need about twice the memory for the same draft.
- **Images past 512 tokens.** The model takes any size. Quench keeps its limit for an image and makes larger ones smaller, so a 1,700 x 1,000 screenshot gets 493 tokens instead of 1,075.
- **Reuse with images.** The IDs of an image prompt don't tell its images apart, so its state isn't kept, as in the other families. The text conversation before it is parked.

## Gemma 4 and Inkling-2 from GGUF

**Added** on December 29, 2026. Files of [Gemma 4](google-models.md#gguf-files) and [Inkling-2 Mini](runtime.md#inkling-2-from-gguf) run with their weights as packed in the file. Two files of `unsloth` ran on the 48 GiB M5 Max: `gemma-4-E2B-it-Q4_K_M` (2.89 GiB) and `Inkling-2-Mini-UD-IQ2_XXS` (7.90 GiB). Nothing was timed.

**Reading the files, on the CPU**

- **Tensors.** All 742 of E2B and 768 of Inkling-2 were read through Quench and compared with an independent decoder and the 4-bit MLX models. Packed bytes equal the file. 262 and 506 tensors equal MLX's bit for bit. E2B's 71 unpacked matrices become 8-bit codes, off by at most 0.94 of a step.
- **What the converter changes.** It joins the gate and up matrices of each expert. For Inkling-2 it also transposes the relative positions and the fixed part of some convolutions, and turns the latter around.
- **Tokenizer and chat.** 724 texts gave the same IDs as the MLX folder (37,450 for E2B, 28,580 for Inkling-2), and so did 32 of 32 chat prompts each.
- **Published headers.** `quench check` accepts 49 Gemma 4 files and 10 of Inkling-2. It refuses unquantized experts (`UD-Q8_K_XL` of the 26B-A4B and of Inkling-2), E2B in BF16 and Inkling-2's `Old_Support/`.
- **New packed types.** Q4_1, Q5_0, Q5_1, IQ4_NL and ggml's MXFP4 have kernels now, for every family that reads packed weights. The Metal library grew from 15.2 to 17.8 MB.

**Logits.** The references are 32-bit logits of the same GGUF weights, computed on the CPU with mlx-vlm's model code: 32 positions after a 53 or 62-ID chat and 32 after 1,132 IDs of prose. The last row compares prompt chunks of 1 to 32, 33, 48, 63, 64, 65 and 200 rows with one-row steps. Cells are the mean KL divergence, with the [matrix kernels](hardware.md) of older Macs, forced on this one, after the slash.

| | E2B Q4_K_M | Inkling-2 UD-IQ2_XXS |
| --- | ---: | ---: |
| Chat, against 32-bit | 0.0007 / 0.0006 | 0.0017 / 0.0021 |
| Prose, against 32-bit | 0.0037 / 0.0055 | 0.0087 / 0.0074 |
| Chunks, against steps | 0.0038 / 0.0029 | 0.0043 / 0.0030 |

- **First choices.** Where they differ, the two logits are at most 0.25 apart, or 0.5 in one chunk of E2B. The 4-bit MLX E2B has a similar distance between chunks and steps: 0.0037 with matrix kernels.
- **Copied drafts.** Of four replies of 160 IDs, three equal plain decoding. E2B with matrix kernels parts at ID 62, where both choices have the logit 8.812.
- **Memory.** Plan and measurement are 1.923 and 1.918 GiB for E2B, and 8.871 GiB both for Inkling-2 with NVFP4 KV.
- **MLX models are unchanged.** E2B, 26B-A4B and Inkling-2 in 4 bits gave the same logit bytes as `381d0fb9`, over 32 forced steps, a reply and chunks of 12 and 20 rows.
- **A test limit was too tight.** `affine_kernels_gpu_test.py` stopped at Q4_1. Its reference has weights rounded to BF16, and a block's offset rounds with each of them. In a simulation an exact product missed the old limit of 2.2 times the rounding error in 9 of 450 cases for Q4_1 and 3 of 450 for Q5_1, and reached 2.45. The limit for these two is now 3.

**Dropped: Inkling-2's `Old_Support/` files.** They name another architecture (`inkling2`) and have other settings. The current files and `Mainline_Support/` use `inkling2_loop`, so a second table would only serve old downloads.

Not run on an M1 to M4.

### The other Gemma 4 sizes from GGUF

On December 29, 2026 the `Q4_K_M` files of the E4B, 12B and 31B and the `UD-Q4_K_M` file of the 26B-A4B ran on the live server (`47588f8b`, 48 GiB M5 Max, temperature 0, BF16 cache). It was the first run of a 31B on real weights in any format. Each file and, except for the 31B, a 4-bit MLX model answered the same questions: 15 lookups in a list of 159 lines, and eight short questions. All four files also made a tool call, used its result and reused a 1,823-ID prefix.

| | Lookups, GGUF / MLX | Questions, GGUF / MLX |
| --- | ---: | ---: |
| E4B | 15 / 15 | 7 / 7 |
| 12B | 15 / 15 | 8 / 7 |
| 26B-A4B | 15 / 15 | 8 / 8 |
| 31B | 15 / not run | 8 / not run |

The missed question asks for a word spelled backwards. In a second turn the 12B named the wrong colour for one line, with and without the cache, and so did its MLX model. These are checks that the files work. Their logits were not compared with a 32-bit reference, as those of the E2B were.

**Speed.** Medians of three replies of up to 256 IDs, and one prompt of 3,620 or 3,624 IDs, on the server while other work ran on the Mac. The 31B is one reply of 320 IDs and a prompt of 1,833.

| | IDs/s, GGUF | IDs/s, MLX | First ID, GGUF | First ID, MLX |
| --- | ---: | ---: | ---: | ---: |
| E4B | 94.9 | 101.7 | 0.99 s | 1.19 s |
| 12B | 45.3 | 59.9 | 2.76 s | 2.81 s |
| 26B-A4B | 86.5 | 131.1 | 1.01 s | 1.16 s |
| 31B | 19.6 | | 4.81 s | |

GGUF files decode more slowly because the [decode kernels](google-models.md#decode-kernels) take MLX's formats only (`gemma4_step_formats`). Other weights use the kernels of a short prompt, which round and pass over the row more often.

## MTP drafts from NemoChonk's own head

**Added** as an option on December 29, 2026: `--nemo-mtp` works with the converted checkpoint and oQ4e's layout, and with [reuse and parking](nemochonk.md#mtp-drafts). Copied drafts stay the default.

The converted checkpoint already held the draft head, with 2-bit experts, but Quench only
drafted with the GGUF companion's. `tests/nemochonk_drafts_test.py` ran on the 48 GiB
M5 Max: one greedy run of 240 output IDs per prompt and setting, BF16 KV,
capacity 6,144, chunk 2,048 ([all runs](../benchmarks/nemochonk-mtp-2026-12-29.csv)). The cells
are decoded IDs per second and accepted drafts.

| Converted checkpoint | File copy, 3,118 IDs | File copy, 2,008 IDs | Prose, 29 IDs | Code, 33 IDs |
| --- | ---: | ---: | ---: | ---: |
| No drafts | 84.4 | 84.2 | 92.1 | 92.4 |
| Copied drafts | 287.4, 203/203 | 282.4, 202/202 | 89.4, 5/7 | 96.9, 21/28 |
| MTP 1 | 120.0, 116/122 | 116.6, 114/123 | 99.5, 80/158 | 113.9, 106/133 |
| MTP 2 | 136.1, 153/170 | 137.1, 153/168 | 89.7, 103/269 | 123.0, 138/201 |
| MTP 3 | 145.9, 171/201 | 143.2, 169/201 | 78.7, 106/393 | 117.0, 152/259 |
| MTP 3, 22 GiB of experts in memory | 105.0, 171/201 | 132.8, 169/201 | 61.7, 106/393 | 85.6, 152/259 |

- **Output.** All IDs and the final BF16 logits equaled the run with no drafts in every cell.
- **2-bit experts are enough for the head.** The same target also drafted with the head in oQ4e's layout: MXFP4 experts and 8-bit or BF16 matrices, written from the GGUF companion's weights. It accepted 117/121, 115/122, 79/159 and 105/133 with one draft and 173/195, 172/196, 112/376 and 149/268 with three, 606 of 1,035 in all against 598 of 1,054. That head is 0.80 GiB larger.
- **oQ4e itself was not run.** Its weights are not on this Mac. The check above covers the layout and kernels of its head. The names, types and shapes of the published file were checked from its headers.
- **Reuse.** On the converted checkpoint, `make nemochonk-prefix-gpu-test` found equal IDs and logits after an extension, an exact repeat, a fork, a stop, two parked restores and a pause. Each reused reply also accepted and proposed as many drafts as a fresh one, so the head's rows came back too. A restart read a 2,560-ID prefix from disk in 0.12 s to the first ID instead of 2.85 s, with the same reply and drafts.
- **A GGUF bug, now fixed.** The same test stopped on the IQ2_S file with "no finite logit", with and without drafts. When the last chunk of a prompt had 9 to 16 tokens, the kernel for that many packed rows wrote GDP projections to the wrong places, because it has no output stride. Replies to such prompts were wrong or failed in 0.4.0 and 0.4.1. They now use the tile for longer chunks.
- **GGUF reuse gives the same IDs, not always the same scores.** With the fix, every reused reply on the IQ2_S file had the IDs of a fresh one. In nine comparisons the final BF16 logits differed, the same nine with three drafts and with none, so the drafts don't cause it. [As recorded before](#december-26-2026-nemochonk-nano-gguf-companions), scores of packed rows depend on where the prompt is split, because short chunks take other kernels. The [streaming test](../tests/nemochonk_gguf_stream_test.py), which keeps the splits the same, still matched exactly.
- **Not tried: copies first, then the head.** `--nemo-mtp` turns copied drafts off. Copying was twice as fast on the file copies, and the head was faster on the other two replies.

## Reasoning defaults for Lean

**December 29, 2026, M5 Max with 48 GiB.** Compare stock `quench optimize
MODEL --workload coding` (A) with the [Lean profile](commands.md#reasoning-defaults)
(B). Send the same requests without effort or budget fields. Each cell gives
first attempts only. Pass counts and token totals repeated exactly.

| Model | Accepted, A → B | Output tokens, A → B | HTTP seconds A, runs 1 / 2 | HTTP seconds B, runs 1 / 2 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 35B oQ4 | 1 → 22 of 100 | 9,592 → 6,403 | 56.01 / 73.04 | 55.11 / 67.63 |
| Qwen3.8 27B 4-bit | 0 → 2 of 8 | 768 → 129 | 37.42 / 31.99 | 16.52 / 17.00 |
| Glimmer 30B Quench4 | 0 → 1 of 4 | 768 → 724 | 17.26 / 18.41 | 37.46 / 36.61 |
| Gemma 4 26B 4-bit | 0 → 0 of 20 | 824 → 824 | 9.27 / 9.03 | 9.11 / 9.21 |

Qwen4 changed from high effort to low with a 32-token target. It spent
3,419 tokens reasoning against 9,584 on A. Reasoning closed at a block
boundary on all 100 requests. Truncations fell from 99 to 17. B gained 21
proofs and lost none. Calibration went from 1/69 to 16/69 and held-out
files from 0/31 to 6/31. The comparator retained A because the held-out
baseline has no passes to price. These are the same tasks used for the
[earlier trials](#lean-proofs-with-one-retry). The control here is the
native high effort with DFlash2. The earlier control disabled reasoning
and used MTP.

Qwen3.8 went from xhigh to none. All eight A replies reached the output
cap and all eight B replies finished below it. Glimmer went from xhigh
to low. It took longer despite using fewer tokens. The server accepted
540 copied tokens on A against 24 on B. Three of four B replies still
hit the cap. Gemma already had reasoning off and matched every rendered
prompt hash and output ID. Treat the three smaller samples as checks of
behavior. The results support offering an opt-in profile for short proofs.
They do not establish a general coding speedup or justify changing a
default for other workloads.

### Repeating the optimizer comparison

Use the [same corpus and weight pins](#reproducing-the-lean-measurement)
with stock `0fc31a53` (identical engine and CLI sources at `1146bfc2`) and
candidate `158a1edc`. Run the table in order, each row A1, B1, B2, A2 in
fresh processes. Keep `QUENCH_OTHER_APPS_GIB=16` on the command printer
only and select `--capacity 16384`. Run the printed command on a free
loopback port with normal host memory checks, `--model-name` set to the
folder name, `--no-autotune --park 0 --keep-warm 0 --chunk 2048` and a
fresh `--record` directory. Both arms used BF16 KV and prefill, Qwen4's
r12 DFlash2 draft, and copy drafts elsewhere. Use the same sampling and
[Lean runner](evaluation.md#lean-proof-tasks) as below, with 96 output
tokens (192 on Glimmer). In manifest order take the first 4/2/1/1 tasks
by category for Qwen3.8, 1/1/1/1 for Glimmer and 8/6/4/2 for Gemma
(easy, intermediate, repair, long). No retries.

The [16 runs](../benchmarks/optimize-lean-2026-12-29.csv) hash the exact
newline-delimited request bytes. Each trace digest hashes compact JSON of
`[prompt_hash, output_ids]` pairs nested by task and attempt. All repeats
matched within each arm. HTTP time excludes launch and checking. Server
time includes startup and trace collection through the final request.
CPU time and peak RSS come from reaping that server. Footprint is the
largest pre/post-request reading. Pressure stayed normal at the sampled
boundaries and swapouts stayed at zero. Thermal state went from nominal
to fair during B1 on Qwen4 and stayed fair. The window ran for 546.8 s.
Pooled grading took 45.3 s for 228 distinct combinations across 528
requests. The CSV divides shared check time among identical attempts.

All 12 legacy workload plans across these checkpoints matched after
normalizing the executable path and fixing the other-app estimate at
zero. Nanolize 1.1 counted 75,650 → 77,113 cl100k_base tokens across
the 12 changed C sources and headers.

## Lean proofs with one retry

**Measured December 29, 2026 on a 48 GiB M5 Max.** The
[100-task evaluation](evaluation.md#lean-proof-tasks) uses selected
`ForMathlib` proofs from GLN. A pass requires Lean to accept a completion
of the given statement. The score says nothing about the project's main
conjectures. Forty tasks are easy completions, 30 intermediate, 20 repairs
and 10 long dependency contexts. Of the 100, 41 ask for the ending of a
partially supplied proof.

| Initial configuration | First pass | With feedback | HTTP seconds, first → total | Output tokens, first → total | Lean seconds, first → total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 27B 4-bit | 22 | 27 | 176.1 → 322.6 | 2,684 → 5,561 | 19.3 → 34.3 |
| Glimmer 30B Quench4 | 13 | 16 | 387.9 → 772.5 | 18,443 → 35,067 | 29.3 → 54.6 |
| Qwen4 35B oQ4 MTP | 5 | 9 | 51.9 → 96.8 | 7,201 → 13,932 | 31.4 → 42.9 |
| Gemma 4 26B 4-bit | 5 | 6 | 39.0 → 74.5 | 4,476 → 8,851 | 38.7 → 54.2 |

One retry per miss added 13 passes from 355 requests across the four
runs. Each retry received the previous answer and a diagnostic, including
an explicit failure reason for a truncated or empty answer. In the first
round, Qwen3.8 hit its token cap 8 times, Gemma 27 times, Qwen4 55 times
and Glimmer 86 times. Glimmer spent 17,814 of 18,443 output tokens on
reasoning. It returned no answer text 82 times, yet solved 13 of the 14
tasks that stopped normally. A truncated reply never earned credit.

### Paired trials

For Qwen4 and Qwen3.8, use the first eight easy, six intermediate, four repair and two long
tasks by ID, in manifest order. This gives 11 calibration and nine
held-out tasks grouped by source file. The order was fixed before grading.
Controls ran before the alternatives on the first pass and after them on
the repeat. Each run starts a fresh process. Repeated greedy outputs on
the same problems do not increase the number of independent problems.

**Qwen4.** Keep low effort as an opt-in Lean setting. At the same 96-token
cap, `--effort low --reasoning-budget 32` solved 6/20 twice against 1/20
with reasoning off, in about 10.7 seconds each. Raising only the cap to
256 tokens still solved 1/20, in 17.6 and 17.3 seconds. Switching KV from
BF16 to Q8 changed 16/20 outputs, retaining the same one pass. K8V4
changed 18 and lost that pass. DFlash2 in place of MTP changed seven and
kept the one pass.

The effort result prompted a second comparison using all 100 tasks,
including the original 20. The first control is the original `q4` run.
Both full repeats gave the same scores and output IDs within each setting.

| Qwen4, 100 tasks | Passes | Truncations | Output tokens | HTTP seconds, run 1 / 2 |
| --- | ---: | ---: | ---: | ---: |
| Reasoning off | 5 | 55 | 7,201 | 51.91 / 66.77 |
| Low, budget 32 | 21 | 20 | 6,362 | 53.03 / 57.22 |

Low gained 18 proofs but lost `repair-10` and `intermediate-24` (paired
two-sided McNemar p = 0.00040, exploratory). Calibration improved from
2/69 to 16/69 and held-out files from 3/31 to 5/31. Both losses were
on held-out files. The comparator therefore retained the baseline. The
full run overlaps the initial selection, so it is not an independent
replication on new problems.

**Qwen3.8.** On the 20-task set, DFlash2 and the 4-bit control with copy
drafts solved the same seven tasks. Request times were 32.13 vs 36.58
and 24.84 vs 29.04 seconds. One output differed both times. The second
held-out comparison saved only 1.8%, below the 5% threshold. IQ3_S
solved four, losing three, and changed 16 outputs. These are different
checkpoint formats and files. The comparison cannot isolate bit width.

**Glimmer.** With the remaining window time, take the first two easy,
two intermediate, one repair and one long task in manifest order. Quench4
and INT4 with BF16 prefill each solved 1/6. Raising the Quench4 token
cap from 192 to 384 solved 2/6, as did switching INT4 to INT8 prefill
at the original cap. The second INT4 control incurred 16,489 swapouts.
Exclude it from speed claims. Six tasks provide too little evidence to
recommend either setting. No trial changed a server or optimizer default.

### Reproducing the Lean measurement

The [Lean evaluation guide](evaluation.md#lean-proof-tasks) covers corpus generation,
checking, feedback and comparisons. The server and Metal library were built from
`47588f8b` (unchanged at `8e0fef3e`). SHA-256 for the server was
`69c04af1a4bb033d6b7262cb09af6c8ea6b280d8764b7ba59e8f927adb66b28a`
and for the Metal library
`d046f7d8a7888f949f568a56ef02687294c6b08bf05cdf780cb76e34c4c5a1d3`.
The prepared 100-task file hashed to
`8cf002db49f492fab566e86aeaa45d20ab4021e1d2387faea35bab52b182c627`.
Lean 4.34.1 accepted all 100 references and rejected all 20 deliberately broken
endings in 45.0 seconds with the pinned Mathlib on macOS 27.3.

Start a fresh single-model server for each run with `--no-autotune --park 0
--keep-warm 0 --capacity 16384 --chunk 2048` and a fresh `--record`
directory. Send serial non-streamed requests in manifest order. Use seed 117,
temperature 0, top-p 0.95, presence penalty 0 and the runner's family top-k.
Glimmer requires reasoning, so it gets low effort and 192 tokens per request.
The other baselines use effort none and 96 tokens. Tokenizers, live prefix
reuse, model architectures and budgets differ. Use the within-model comparisons
for tuning. None of these scores estimates a model's ceiling with longer answers.

CSV request time covers the HTTP exchanges, including failures. It excludes
loading, reading the recording, waiting in the build queue and running Lean.
The `first_id_ms` column is a median from server logs rounded to 10 ms.
Matched trials share offline grading costs across identical proofs.
Use HTTP times for comparisons. The baseline and retry rows were graded
separately, so their checking costs include separate imports.
Footprint is the largest server sample at request boundaries, which can miss
transient peaks and does not measure the total GPU allocation. The model
fingerprint in recordings is supplemented by the full file pins below.

The [run totals](../benchmarks/lean-runs-2026-12-29.csv) give per-category
scores and solved IDs, completion tokens, prompt tokens reused, draft counts,
timings and memory. Tags ending in `-r` total both attempts. For those rows
the load, pressure, thermal and swap columns refer to the retry process.
`glim-full` combines 94 completed requests from one window with the remaining
six in the next. The prefix matched byte for byte. Load time includes both
starts and the missing swap delta is left blank. The timed-out, unfinished
request and downtime are excluded. A restart loses the live prefix cache,
so this split run is for coverage only. The [paired results](../benchmarks/lean-pairs-2026-12-29.csv)
separate changed output IDs from changed rendered prompts. Each output
digest hashes Python's default JSON encoding of the ordered integer lists
nested by task and attempt.

The [weight pins](../benchmarks/lean-weights-2026-12-29.csv) hash the UTF-8
encoding of Python `json.dumps(files, sort_keys=True)`, where `files` maps
each top-level filename ending in `.json`, `.jinja`, `.safetensors`, `.gguf`
or `.model` to its lowercase SHA-256 hex digest. Supply the matching DFlash2
assistant to each Glimmer launch and the two Qwen DFlash2 alternatives.
Otherwise use the built-in MTP head for Qwen4 or copy drafts for Gemma and
Qwen3.8. Each selected checkpoint ran on the same build.

For the full Qwen4 comparison, `q4-100` in the paired file refers to
`q4` and `q4-100-b`. Elsewhere append `-a` and `-b` to the control
and candidate names for the two runs. The controls and alternatives in
each family ran in the order listed in the totals. All repeats
within the same configuration had identical complete output ID sequences.
The recorded host pressure was normal and thermal states were nominal
or fair. Excluding the split run with no end sample for its first part,
all measured swap deltas were zero except the INT4 repeat above.

### Sharing offline checks

On the same 300 first replies from Qwen4, Gemma and Qwen3.8, single-run
grading used three Lean sessions. Pooling loaded Mathlib once and found
291 distinct task, response and finish combinations. All 32 passes and
268 misses agreed. After dropping only the timing of checking, derived
elapsed time and `checker_copies`, Nano verified byte-identical records
including diagnostics and generation data.

| Offline path | Wall time | CPU | Peak RSS | Source tokens |
| --- | ---: | ---: | ---: | ---: |
| Separate | 89.59 s | 48.71 s | 5.75 GiB | 7,819 |
| Pooled | 51.65 s | 37.59 s | 5.77 GiB | 8,760 |

One observation for each path. Wall and CPU sum the separate jobs, RSS
takes the maximum from macOS time. Source counts use cl100k_base on
`lean_bench.py` and `lean_check.py`, plus `lean_grade.py` in the pooled
case. The 42% wall-time reduction includes avoiding repeated imports.
The trial did not isolate how much came from the nine duplicate checks.

## Qwen3.5 4B agent workflows

One `mlx-community/Qwen3.5-4B-4bit` run of the [agent suite](evaluation.md#agent-workflows)
passed `agent_retry` and `agent_audit`. `agent_boundary` stopped on the
second call: the model omitted the four leading spaces from the old line
in `replace_line`. Seven of eight attempted calls were correct; the three
workflows required nine. There were no HTTP errors. The grader returned 1.

The isolated server used 8,192 positions, BF16 KV, chunk 2,048, reuse on
and autotuning off. With `--strict-format --effort low --limit 512`,
temperature 0 and the default seeds, 4,897 of 6,534 prompt IDs were cached.
Wall time across the tasks was 5.43 s, including the miss. The largest
endpoint process footprint was 3,776,515,216 bytes and the server process
energy counter advanced by 1.11 J. These are not peak Metal memory or
whole-machine energy. This is a single smoke run, not a speed comparison.

## Recurring experts first

**Dropped.** Reading experts used in both preceding long chunks before
those used only in the last one halved reads on a constructed eight-slot
example, but didn't reliably reduce reads or time to first ID on
`NemoChonk-95B-A7B-KS33mg-quench`. The [SSD test](ssd-experts.md#tests)
used `--characters 24000 --tokens 32 --baseline-stream PATH` (7,773 and
27 prompt IDs, capacity 16,384, chunks of 2,048, BF16 KV, stock then
candidate and the reverse, fresh processes). All SSD runs matched the
resident control's complete IDs, final logits, reuse and draft acceptance.

Without copies at 22 GiB, stock took 8.73 and 8.95 s to first ID versus
9.01 and 8.69 s. At 8 GiB it took 10.02 and 10.33 s versus 10.37 and
10.10 s; the first candidate read 37,821 experts against 36,561.
The SSD runs had no new swapouts, but thermal state rose from nominal to
fair during the second 22 GiB pair and stayed fair at 8 GiB. The resident
control incurred swapouts. Keep the existing policy.

## Keeping the second client's conversation

On the 48 GiB M5 Max, `tests/turn_resume_reuse_gpu.py` interrupted a
32-token greedy reply, ran a 12-token reply for a second client, resumed
the first, then asked the second client's follow-up. With BF16 KV, 8,192
positions, 512-row chunks and one 1 GiB parking slot, all three replies
matched their uninterrupted controls ID for ID. The follow-up reused
32 parked positions on Qwen3 0.6B and Qwen3.5 0.8B, and 43 on Qwen4
35B-A3B-abliterated-oQ4-mtp. Qwen4 also restored 4,732 positions from a
separate conversation spanning multiple pages. This checks continuity,
not latency or the DFlash2 workload in the [two-client timing trial](#december-22-2026-two-clients-with-and-without---preempt).

## Qwen3.5 KV retrieval qualification

On the 48 GiB M5 Max, `tests/long_context_test.py --qualify-kv --capacity 8192`
with Ornith-1.5-9B-MLX-4bit, BF16 prefill and 2,048-row chunks produced
identical greedy output IDs with BF16 and Q8 KV on all three cold prompts.
The required pair of definitions matched at 2,003 and 8,087 prompt IDs but
not at 4,063. This is not evidence of a Q8 regression: the BF16 control
also missed the required answer. The [quality gate](server.md#measured-kv-choice)
rejected the run and wrote no profile.

With the same settings, Qwen3.5-0.8B-4bit passed only the 2,003-ID task
and also got no profile. Qwen3.5-4B-4bit returned both definitions in order
on all three prompts, with identical BF16 and Q8 output IDs. Its profiled
server chose Q8 under simulated memory pressure, rejected a resize and
reproduced the first control. The ordinary startup plan kept BF16. This
qualifies that build and checkpoint at 8,192 positions, not longer contexts.

## Qwen3.5 sibling branches on disk

On the 48 GiB M5 Max, `tests/park_disk_restart_gpu.py` with Ornith-1.5-9B-MLX-4bit,
`--subdir qwen35-v1`, BF16 KV, capacity 8,192 and chunks of 512 recovered
2,560 of 2,600 prompt IDs after a restart. The 24 output IDs matched both
cold controls. Two other prompts diverged from the original at 768 IDs.
The first shared 768 but reused none. After a restart the second reused
512 IDs from the [branch checkpoint](server.md#keep-the-prompt-cache-across-restarts).
Both matched their own cold output IDs. This checks reuse, not session speed.

## EXL3 coalesced/multi-row decode, 64×64 NAX prefill, grouped NAX MoE, and F16 NAX linear

Rewrote EXL3 packed matrix and MoE projections (`src/exl3.metal`, `src/exl3_graph.c`, `src/expert_layer.c`, `src/decode_build_layers.c`, `mk/tiles.mk`) with:
- Coalesced threadgroup tile staging for 1-row decode (`exl3_product`) and register multi-row reuse (`exl3_product_r2`..`r8`) for 2–8 row speculative verification (bit-exact with `exl3_product`).
- Double-buffered 64×64 F16 NAX / portable / MMA tiled prefill (`exl3_product_nax`, using already-qualified `case 5` `<half, half, 16, true, true>` with an exact power-of-2 `rot * 0.0625f` / `acc * 16.0f` range shift keeping `|rot|` headroom up to `1,048,064`).
- Expert-grouped 64×64 NAX MoE prefill (`exl3_expert_{input,product,output,combine}_grouped`, `exl3_q4_combine_grouped`) for chunks (`rows >= 16`).
- 64×64 NAX / portable / MMA linear (`decoder_f16_linear_nax`, `case 4` `<bfloat, half, 16, true, true>`) for plain FP16 EXL3 projections.

Verified on the 48 GiB M5 Max (`tests/exl3_gpu_test.py`) across `stages.metallib` (NAX, `--bench`), `stages-portable.metallib`, and `stages-mma.metallib` — all 5 codebook/bitrate combinations (`book 0` 4/6 bpw, `book 1` 3 bpw, `book 2` 2.5/8 bpw across 1/3/9/16/65 rows), 1–8 bit PLE/embeddings, mixed experts, 18-row grouped MoE + bit-exact `exl3_expert_combine_grouped` / `exl3_q4_combine_grouped`, and `decoder_f16_linear_nax` passed on all three metallibs:

| Synthetic EXL3 kernel (`tests/exl3_gpu_test.py --bench`, M5 Max) | Baseline (`exl3_product` / ungrouped) | New kernel | Speedup |
| --- | ---: | ---: | ---: |
| Dense `2048×2048` 4.0 bpw `mul1`, `r=8` verify (`exl3_product_r8`) | 0.425 ms | 0.258 ms | **1.65×** |
| Dense `2048×2048` 4.0 bpw `mul1`, `r=512` prefill (`exl3_product_nax`) | 3.640 ms | 0.383 ms | **9.50×** |
| Dense `2048×2048` 3.0 bpw `MCG`, `r=8` verify (`exl3_product_r8`) | 0.180 ms | 0.144 ms | **1.25×** |
| Dense `2048×2048` 3.0 bpw `MCG`, `r=512` prefill (`exl3_product_nax`) | 3.496 ms | 0.398 ms | **8.79×** |
| Dense `2048×2048` 2.5 bpw `mul1`, `r=8` verify (`exl3_product_r8`) | 0.248 ms | 0.156 ms | **1.59×** |
| Dense `2048×2048` 2.5 bpw `mul1`, `r=512` prefill (`exl3_product_nax`) | 7.444 ms | 0.470 ms | **15.85×** |
| MoE 256 rows (`2048` slots, 256E) `2048×512` 4.0 bpw (`exl3_expert_*_grouped`) | 3.728 ms | 2.126 ms | **1.75×** |
| Plain F16 `2048×4096` `r=512` (`decoder_f16_linear_nax`) | 2.147 ms | 0.321 ms | **6.69×** |

## Quench4 offline quantizer (ActOrder GPTQ, CDQuant, AWQ, g32/g128)

Extended `tools/affine_fit.{c,py}` with group sizes `32`/`64`/`128`, non-uniform 4-bit LUT fitting, multithreaded `pthread` full-Hessian ActOrder GPTQ (`qf_gptq`), multi-sweep coordinate-descent refinement (`qf_cd_hessian_grad`, CDQuant), and zero-overhead AWQ scale search/folding (`awq_search_scales`, `fold_norm_scales`, `fold_up_down_scales`), plus `tools/quench_quantize.py` for end-to-end LFM3-VL and standard GQA BF16 checkpoints.

Evaluated on the 48 GiB M5 Max (`build/stream_cli` + `build/quench-generate --no-autotune`) converting `LFM3-VL-2B` (BF16) to `LFM3-VL-2B-Quench4` (`4-bit g32`, `8-bit` tied embeddings, BF16 tables, 8,224 calibration tokens from `tools/glimmer_calibration.txt`, ActOrder GPTQ + 2 CDQuant sweeps, `1.13 GiB` weights) against stock `LFM3-VL-2B-MLX-4bit` over three held-out sequences (`code`, `prose`, `readme`, 64 teacher-forced steps each = 192 positions) and DFlash2 speculative decoding (`LFM3-VL-2B-DFlash2`, 400p→192):

| Model | Held-out KL vs BF16 | Code / Prose / README KL | Held-out PPL | Top-1 vs BF16 | DFlash2 acceptance | DFlash2 decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LFM3-VL-2B` (BF16 ref) | 0.00000 | 0.00000 / 0.00000 / 0.00000 | 12.933 | 192/192 (100.0%) | — | — |
| `LFM3-VL-2B-MLX-4bit` (stock) | 0.08055 | 0.05462 / 0.09455 / 0.09248 | 14.287 | 166/192 (86.5%) | 150/163 (41 blocks) | 565.2 tok/s |
| `LFM3-VL-2B-Quench4` (`0.4.1`, `g32`) | **0.06049** (−24.9%) | **0.04801 / 0.06275 / 0.07069** | **13.943** | 162/192 (84.4%) | **157/162** (34 blocks) | **687.1 tok/s** (1.22×) |

- **Tried and gated (`--compensate` least-squares `W_eff`):** On ~2K calibration tokens (`T < K` for `6144`-wide FFN projections), fitting `W_eff = W (X_fp^T X_q) H_q^{-1}` severely overfit the calibration corpus (`rel_rmse` on held-out sequences and KL degraded). Disabled by default (`--compensate` opt-in, gated on `T >= 4 * K` with adaptive ridge damping `max(damp, 0.05 * K / T)`). AWQ channel folding is also opt-in for BF16 scale tables (default on for F16 tables).

## Group-32 Q8_0 and mixed K8V4 KV cache quantization

Added opt-in `--kv-cache q8` (symmetric group-32 INT8 with FP16 scales: `136 B` for `D=128`, `272 B` for `D=256`, `1.88×` smaller than BF16) and `--kv-cache k8v4` (Q8_0 keys + NVFP4 values, `2.37×` smaller than BF16) across Qwen4, Nemotron-H, Qwen3.5 (`head_dim 256`), and shared-decoder `head_dim 128` GQA families (Qwen3, Llama 3), including asymmetric K/V row-byte host parking/restore (`src/kv_cache.h`, `src/kv_q8.h`, `src/kv_attention.metal`, `src/layer_ops.metal`, `src/dense_attention.metal`, `src/sparse.metal`, `src/attention_blocks.h`). BF16 remains the default.

Measured on the 48 GiB M5 Max (`--no-autotune`, `--mtp 0`) against BF16 KV:

- **Teacher-forced logit KL & top-1 agreement vs BF16 (16 steps):**

| Model | `q8` KL / top-1 | `k8v4` KL / top-1 | `nvfp4` KL / top-1 |
| --- | ---: | ---: | ---: |
| `Qwen3-0.6B-4bit` (`D=128`, 512p) | 0.007439 / 16/16 | 0.015965 / 14/16 | — |
| `Meta-Llama-3.1-8B-Instruct-4bit` (`D=128`, 512p) | 0.000357 / 16/16 | 0.002480 / 16/16 | — |
| `Qwen4-35B-A3B-abliterated-oQ4-mtp` dense (`D=256`, 512p) | 0.014568 / 16/16 | 0.023131 / 16/16 | 0.031757 / 15/16 |
| `Qwen4-35B-A3B-abliterated-oQ4-mtp` sparse (`D=256`, 2304p) | 0.029585 / 16/16 | 0.041451 / 15/16 | 0.044124 / 13/16 |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` (`D=128`, 1024p) | 0.005621 / 16/16 | 0.011599 / 16/16 | 0.041815 / 16/16 |
| `Qwen3.8-27B-4bit` (`D=256`, 512p) | 0.000519 / 16/16 | 0.003206 / 15/16 | 0.008314 / 16/16 |

- **Long-context speed & Metal allocation (100% greedy match vs BF16 on all runs):**
  - `Qwen3-0.6B-4bit` (8192p→64, 64/64): `1.26 → 0.85 GiB` (`q8`, `288.6 tok/s`) / `0.75 GiB` (`k8v4`, `277.4 tok/s`) vs BF16 `305.9 tok/s`.
  - `Meta-Llama-3.1-8B-Instruct-4bit` (8192p→64, 64/64): `5.42 → 4.95 GiB` (`q8`, `85.0 tok/s`) / `4.84 GiB` (`k8v4`, `86.2 tok/s`) vs BF16 `91.4 tok/s`.
  - `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` (16384p→48, 48/48): `q8` **120.8 tok/s** and `k8v4` **119.4 tok/s** vs BF16 `123.4 tok/s` (**2.16×** faster than `nvfp4` at `55.9 tok/s` via register-streaming split-K `kv_decode_stream_d128_*`).
  - `Qwen4-35B-A3B-abliterated-oQ4-mtp` (8192p→48, 48/48): prefill `2048.2 → 1500.1 ms` (`q8`, **1.37×**) / `1509.1 ms` (`k8v4`, **1.36×**), decode `122.4 tok/s` vs `123.6 tok/s`.
- **Host parking/restore & portable/MMA shaders:** Asymmetric `k8v4` host parking and restore matched unparked output bit-identically on `Qwen3-0.6B-4bit` (24.7 MiB), `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` (95.4 MiB), and `Qwen4-35B-A3B-abliterated-oQ4-mtp` (1,280p, 135.0 MiB). `stages-portable.metallib` and `stages-mma.metallib` both built with zero warnings and ran `q8` and `k8v4` on `Qwen3-0.6B-4bit` and `Qwen4-35B-A3B-abliterated-oQ4-mtp` (dense and sparse).

## Qwen4 verify kernels and TG-staged / group-64 INT8 prefill

Measured on the 48 GiB M5 Max in paired fresh processes (`--no-autotune`)
comparing `main` against this branch:

- **Qwen4 verify hot kernels (`src/stages.metal`).** Bit-exact `FileWord`/`uchar4`/`half2` unpack, parallel `R >= 3` rows in `hc_window_up8_mix_fast`, and hoisted shared-expert unpack (`moe_shared_glu`/`moe_shared_down`). Matched `main` token for token:
  - `Qwen4-35B-A3B-abliterated-oQ4-mtp` (`--mtp 2`, 512p→128): decode **110.7 → 114.9 tok/s (1.04×)**, identical 74/105 accepted across 53 blocks.
  - `Qwen4-35B-A3B-abliterated-oQ4-mtp` (`--dflash Qwen4-35B-A3B-DFlash2-r12`, 512p→160): decode **264.3 → 272.2 tok/s (1.03×)**, prefill **142.1 → 125.1 ms (1.14×)**, identical 115/163 accepted across 44 blocks.
- **TG-staged block-256 and MLX group-64 INT8 prefill (`src/int8_prefill.{h,c,metal}`, `src/muse_glimmer_graph.c`).** `int8_prefill_gpu_test --bench` passed bit-exact across all 9 `g256` shapes and 16 `g64` (`q4`/`q8` × `bf16`/`f16`/SwiGLU) shapes:
  - `int8_packed_q4` (g256, TG-staged): **94.2 TFLOPS** (`6656×19968×2048`), **85.5 TFLOPS** (`19968×6656×2048`). On `Muse-Glimmer-1.5-30B-INT4` 2048p (`--prefill int8`): **1308.4 → 1237.9 ms (1.06×)**, bit-exact.
  - `int8_affine_q4_g64_f16`: **64.7 TFLOPS** vs BF16 NAX **57.8 TFLOPS** (**1.12×**) on `6656×19968×2048`, and **60.5** vs **55.2 TFLOPS** (**1.10×**) on `19968×6656×2048`. On mixed-width `Muse-Glimmer-1.5-30B-Quench4` 2048p (`--prefill int8` vs `bf16`): `1927.1` vs `1897.8 ms` (`0.98×`), 32/32 greedy agreement (BF16 stays default).

## Gemma 4 fused post-norm residual and dropped prefill/decode trials

Measured on the 48 GiB M5 Max in paired fresh processes (`--no-autotune`)
comparing `main` against candidate kernels:

- **Kept (`gemma_post_norm_residual`, `src/gemma4.{c,metal}`).** Fuses
  post-block RMSNorm, residual add, optional layer scalar, and next-block
  RMSNorm per row with zero register spill (`x` stays hot in L1). Matched
  `main` token for token on both NAX (`stages.metallib`) and MMA
  (`stages-mma.metallib`) and lowered 2,048-token prefill latency on both
  `gemma-4-E4B-it-MLX-4bit` (`344.9 -> 340.2 ms`, 1.01×) and
  `gemma-4-12B-it-4bit` (`859.6 -> 854.3 ms`, 1.01×).
- **Dropped (`gemma_global_prefill_32`).** A 256-thread 32-row global
  attention tile doubled threadgroup exchange memory to 16 KiB, halving
  occupancy on M5 (`0.85×` slower on E4B 2048p: `344.7 -> 407.5 ms`) and
  changed FP32 score-sum associativity (`diff@13` on 12B, MMA divergence).
- **Dropped (`bf16_staged_rows`).** Staging dense BF16 weights through
  threadgroup memory was `0.73×` slower than `main`'s existing BF16 path on
  `LFM3-VL-2B` BF16 2048p (`123.4 -> 169.9 ms`, though exact on NAX and MMA).
- **Dropped (register-streaming `nh_attn_decode`).** Removing threadgroup
  staging from Nemotron-H's split-K GQA decode did not improve bandwidth-bound
  decode (`135.3 -> 134.2 tok/s` at 4K with `diff@6`; `123.7 -> 125.4 tok/s`
  at 16K).

## MLX/GGUF formats, Gemma 4 MoE fused decode, Qwen3.8 DFlash2 NAX verify and parallel GGUF load

Measured on the 48 GiB M5 Max in paired fresh processes (`--no-autotune`)
comparing `main` against this branch. Every model matched `main` token for
token on greedy decoding.

- **Synthetic GPU checks.** `tests/affine_kernels_gpu_test.py` passed on both
  `stages.metallib` (NAX) and `stages-mma.metallib` (MMA) across 3-, 4-, 5-,
  6-, 8-bit and non-uniform 4-bit LUT (`lut4`) with group sizes 32, 64 and 128
  and both BF16/F16 tables, plus all packed GGUF types and 8-SIMD-group
  `affine_short_rows_*` kernels (`<= 1.79x` BF16 rounding error across all
  formats, `<= 1.000x` on `rows`/`tile` affine). `tests/gemma4_step_test.py`
  passed 2,484 of 2,484 checks including `q3`/`q5`/`q6` fused decode and
  `moe_prep`/`moe_join` (`H=2816`).
- **End-to-end paired runs (exact greedy parity on all four):**

| Workload | `main` | Branch | Speedup |
| --- | ---: | ---: | ---: |
| `gemma-4-26b-a4b-it-4bit` decode (512p→64, fused MoE steps) | 128.1 tok/s | 152.9 tok/s | 1.19× |
| `Qwen3.8-27B-4bit` + `Qwen3.8-27B-DFlash2` decode (512p→128, 6–8 row `TILE16` NAX verify) | 105.0 tok/s | 122.8 tok/s | 1.17× |
| `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S` cold wall time (512p→48, parallel GGUF unpack) | 4.07 s | 2.75 s | 1.48× |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K` cold wall / prefill / decode (128p→16, parallel `pthread` Q8 unpack+quantize) | 8.53 s / 146.8 ms / 126.8 tok/s | 2.79 s / 65.9 ms / 134.5 tok/s | 3.06× / 2.23× / 1.06× |

## Glimmer answer choices and tools

**Qn4 answered 286 of 299 correctly** on the validation split of
[ARC-Challenge](evaluation.md#glimmer-answer-choices). The original
BF16 model scored 289. On each question we compared the next-token
scores of the possible letters. No examples or generated reasoning.
The original ran on the CPU in FP32. The five compressed models ran
on Metal in Quench with BF16 prefill, no draft and no prefix reuse.

| Model | Correct | Same choice as BF16 | Gained | Lost | KL from BF16 | Log loss | Tool tasks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Meta BF16 | 289 | 299 | — | — | 0 | 0.1170 | — |
| Meta INT4 | 283 | 293 | 0 | 6 | 0.02126 | 0.1539 | 8/8 |
| Quench4 | 286 | 294 | 1 | 4 | 0.00752 | 0.1242 | 8/8 |
| Compact trial | 285 | 295 | 0 | 4 | 0.01041 | 0.1286 | 8/8 |
| oQ4e | 286 | 294 | 1 | 4 | 0.00840 | 0.1213 | 8/8 |
| IQ3_S | 286 | 294 | 1 | 4 | 0.02729 | 0.1542 | 8/8 |

Qn4 stayed closest to the original distribution over letters, as on
the [full vocabulary check](#glimmer-30b-quench4). Among the quants,
oQ4e assigned the least log loss to the correct answers. The compact
trial matched the most original choices. Each of oQ4e and IQ3_S had
one tie. Splitting credit on ties gives both 286.5. Four of the five
Qn4 changes came on questions where the top BF16 scores were within
0.5 logits of each other.

Against Meta INT4 directly, Qn4 got four more right and one more
wrong (two-sided exact paired test, p = 0.375). It traded two wins
and two losses with oQ4e. These small differences on a single public
validation set do not establish a general accuracy ranking. We did
not use the questions to tune the quant.

The [tool checks](benchmarks.md#glimmer-answer-choices-and-tools)
exercised the chat server with a 16-row DFlash2 limit and low reasoning
effort. All 40 tasks passed, 17 requests per model. They include
escaped and nested arguments, multiple calls, a long tool result
and a request that needs no tool. The longest prompt took 4,270 IDs.
All 85 completion lengths matched the server recordings. Prompt reuse
was off. No pages swapped out. The Mac warmed up during the second
science run, so use the [separate paired measurements](#glimmer-30b-quench4)
for speed.

The CPU reference packed the 299 questions into 36 independent
batches, 19,385 IDs total. The five passes took 799 seconds excluding
queue time. Two single-question checks with a full head picked the
same letters, with a maximum score difference below 0.000018.

## Glimmer 30B Quench4

The [converter](quench4.md) builds **Glimmer 30B · Quench4** (Qn4)
from Meta's BF16 weights. It allocates 18.95 GiB of tensor data,
including 3.58 GiB for the original BF16 vision tensors. With tables
and norms included, the text model takes 4.740 bits per weight.
The complete model takes 5.467. This is a local conversion. No model
files are in this repository.

### Choosing the fit

The compact trial put eight bits in K and V, six in the embedding,
five in the head and four in every other matrix. It tried the first
two starting points of the [group fit](../tools/affine_fit.c), used
only the plain text for calibration, fit rank-32 bias corrections
at strength 0.25 and stopped before the integer sweep. That took
18.73 GiB. The [width planner](../tools/glimmer_precision.py) spent
some of the K/V budget and another 229 MiB on other projections.
It also prices the cost of scoring the vocabulary twice on a
DFlash2 block. The [kernel timings](#glimmer-affine-projection-costs)
come from this Mac.

With those widths fixed, compare
[five fits](../benchmarks/glimmer-quench4-rounding-2026-12-27.csv).
Each uses ten starts per nonconstant group. The table gives the sum of
squared projection errors on 128 evenly spaced output rows and 216
input positions sampled from three development chats. The text-only
bias fit used strength 0.25. The other four used 0.05. With text
alone, one sweep of the integer codes lowered the median error by
3.2% relative to the text-only bias fit. With text and chats, fitting
biases alone saved 6.8%, one sweep saved 22.4% and two saved 20.4%.
One sweep with chats won against the text-only bias fit on all 57
matrices tested. These are development measurements. They do not
measure answer accuracy.

### Five checkpoints on the same engine

The [benchmark](benchmarks.md#glimmer-30b-quantization-check) ran
one model at a time on a 48 GiB M5 Max. Conversion from a verified
local BF16 copy took 1,326.5 s (1,167.3 user and 93.6 system) with
a peak physical footprint of 4.69 GiB. Separate checks read every
file, compared the 1,018 unchanged tensors byte for byte and unpacked
four rows independently from each compressed matrix.

Quench needs packed weights for Glimmer. The 55.46 GiB BF16 original
provides a CPU reference for accuracy only. Start comparisons of
speed with Meta's native INT4. The size column counts all
[weight files](../benchmarks/glimmer-quench4-models-2026-12-27.csv).
The files differ in how much they store for images. The Metal
column counts live allocations for text with the same 1.63 GiB
assistant, at 8,192 positions. The process peak alone misses mapped
weights. These measurements overlap.

| Target | Files GiB | Metal GiB | First ID ms | Decode s | IDs/s | Blocks | ms/block | CPU s | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Meta INT4 | 14.92 | 15.35 | 445.9 | 2.754 | 116.2 | 62 | 44.42 | 0.929 | 6.744 |
| Qn4 | 18.95 | 17.34 | 461.3 | 2.509 | 127.5 | 53 | 47.35 | 0.837 | 6.446 |
| Compact trial | 18.73 | 17.12 | 513.0 | 3.211 | 99.7 | 69 | 46.54 | 0.865 | 7.525 |
| oQ4e | 19.15 | 17.54 | 492.7 | 2.926 | 109.4 | 61 | 47.96 | 1.053 | 7.512 |
| IQ3_S | 12.52 | 13.33 | 566.8 | 4.030 | 79.4 | 74 | 54.45 | 4.156 | 9.158 |

Each fresh process ran five sampled prompts of 173–676 IDs,
65 new tokens each. Settings were DFlash2 at 16 rows, BF16 prefill
and KV, no prefix reuse. The first ID column averages the five
first-token latencies. Decode counts the remaining 320 IDs. CPU and
wall include opening the model, a separate warmup and closing the
process. Peak process footprints ranged from 0.94 to 2.30 GiB.

The first two rounds ran in opposite orders with nominal thermals,
normal pressure and no swap-outs. The table reports their medians.
The third round ran warm and included 748 swapped-out pages. We excluded
it from timing. All 325 timed output IDs per model repeated exactly
in all three rounds.

Qn4 produced 9.7% more tokens per second than native INT4 on this
mix. The first token took 15 ms longer on average. Including those
first tokens, the five requests took 4.816 vs 4.984 s, a 3.4% saving.
Against oQ4e, Qn4 saved 10.6% including first tokens and took
201 MiB less space. The results varied by prompt. The inventory request
decoded at 106 vs 86 IDs/s for Qn4 and native INT4. The module
decoded at 230 vs 244.

Draft acceptance explains most of the decode lead. Qn4 accepted
267 of 326 proposals, native INT4 258 of 364. Each native block
was cheaper, but native needed nine more blocks. On one replay of
Qn4's exact continuation, oQ4e accepted 270 proposals to Qn4's 267.
That pair ran warm and the opposite path did not fit in the time
window. This sample does not establish a kernel speedup or a general
ranking.

### File layout and chat checks

The [memory planner](../benchmarks/glimmer-quench4-models-2026-12-27.csv)
reported 29 buffers for Qn4 text weights with no copies, 343 for
oQ4e and 76 for native INT4. This measures
the layout on this Mac. File order and quantization both differ
between models, so these timings cannot isolate a speed benefit from
the layout.

All five models passed the [inventory exchange and nine short
answers](../benchmarks/glimmer-quench4-http-2026-12-27.csv). Qn4
generated 933 IDs over those eleven requests, oQ4e 911 and native
INT4 993. These checks include reasoning and tool syntax. No tool
was executed. The easy questions did not separate the models, and
thermal state reached fair, so the HTTP times are diagnostic.

### Comparing the full distributions

[Score every next token](../benchmarks/glimmer-quench4-quality-2026-12-27.csv)
after the same recorded history on a separate 640-position passage.
Lower mean KL indicates a distribution closer to the original
BF16 weights run on the CPU with FP32 math. Loss is the average
negative log probability of the recorded token in nats. Same top ID
counts matches with the CPU reference. A large miss changes that ID
where the reference margin exceeds 0.5 nats. Text hits count matches
with the actual continuation. All three counts are out of 640.

| Model | Mean KL | Loss | Perplexity | Same top ID | Large misses | Text hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 CPU | 0.00000 | 1.6600 | 5.259 | 640 | 0 | 378 |
| Meta INT4 | 0.04056 | 1.6821 | 5.377 | 564 | 14 | 377 |
| Qn4 | 0.01267 | 1.6703 | 5.314 | 598 | 5 | 380 |
| Compact trial | 0.01517 | 1.6631 | 5.275 | 599 | 4 | 381 |
| oQ4e | 0.01797 | 1.6772 | 5.351 | 596 | 5 | 375 |
| IQ3_S | 0.04810 | 1.6916 | 5.428 | 575 | 15 | 372 |

Qn4 reduced mean KL by 29.5% relative to oQ4e and 68.8% relative to
native INT4. The paired difference against oQ4e was −0.00530 nats
(95% block bootstrap interval −0.00764 to −0.00317). The compact
trial had the most top-ID matches and the lowest loss among the five
compressed models. Its lead over Qn4 was one match and 0.00724 nats
of loss. The intervals for Qn4's differences in loss include zero
against all four peers. This is one passage, with ten blocks for
resampling. It says little about the success rate on other tasks.

[Repeating the comparison on the CPU](../benchmarks/glimmer-quench4-numerics-2026-12-27.csv)
removes differences between CPU and Metal arithmetic. Qn4 still had
the lowest mean KL at 0.01205, followed by the compact trial at
0.01450, oQ4e at 0.01760 and native INT4 at 0.03976. The CPU reader
cannot unpack IQ3_S. Comparing each of those four checkpoints with
itself across CPU and Metal gave KL values of 0.00050 to 0.00058
and changed 11 to 16 top IDs. None of these changes exceeded the
large-miss threshold.

[Plain and assisted replays](../benchmarks/glimmer-quench4-controls-2026-12-27.csv)
compared five 33-token histories per file. With the five-row cap,
all 825 draws and all 166,689,600 BF16 logits matched plain decoding.
With the default cap of 16 rows, five draws changed. Qn4, the
compact trial and native INT4 changed one apiece, oQ4e changed two
and IQ3_S none. All were on the inventory prompt. These are
differences at a fixed history. A free continuation can diverge
after a single change.

## Glimmer at three bits

**Dropped a 3-bit Quench version of Glimmer.** On December 27, 2026 a trial
fitted five of the 52 layers and the output head at three bits, with the
[Quench4 method](quench4.md#how-the-stored-values-are-fit) and the same F16
scale and bias per 64 weights, which makes 3.5 bits per weight. It compared
them with the same matrices in the published
[IQ3_S file](muse-glimmer.md#gguf-files), which mixes types of 2 to 4 bits.
The error is that of each projection's output on 216 positions of the
[scoring text](../benchmarks/glimmer-heldout.txt), relative to the BF16
weights, all in FP32 on the CPU.

- **The file is better for its bits.** On the seven matrices it stores as
  IQ3_S, in 3.44 bits, its error was about half of ours or less. Over all
  [31 matrices](../benchmarks/glimmer-three-bits-2026-12-27.csv) the median was
  0.46 times ours, after scaling our error to the file's bits at a factor of
  four per bit. Between three and four bits we measured 4.0 to 4.2 on the
  matrices that Quench4 stores in four.
- **A mix of widths does not make up for it.** The
  [sensitivities](../benchmarks/glimmer-sensitivity-2026-12-27.csv) and these
  errors estimate a KL of 0.047 for the IQ3_S file, where 0.0481 was
  [measured](#comparing-the-full-distributions), and 0.0138 for Quench4,
  where 0.0127 was. The best mix of 3, 4, 5, 6 and 8 bits, without a limit on
  time, comes to 0.055 in 12.40 GiB of text weights and 0.049 in 12.65, the
  size of the file's matrices. The file spends 2.51 GiB of that on a BF16
  embedding. With ours at six bits it would take 11.2 GiB.
- **From 13.5 GiB on it could be useful.** The estimate is 0.033 there and
  0.026 at 14 GiB, against 15.4 GiB for Quench4's text weights. That needs
  3-bit kernels, which Quench does not have for MLX affine weights, and
  nobody has timed them.

These are estimates. The one for the IQ3_S file scales up the five layers. No
3-bit model was built or run. The trial's only change to the tools was to let `affine_fit` take three bits.

## Glimmer affine projection costs

**Measure each projection at the row counts the model will use.** On
December 27, 2026 the [M5 Max sweep](../benchmarks/glimmer-affine-costs-2026-12-27.csv)
found several reversals. Here are median GPU times in microseconds.
Changes are medians of paired ratios against four bits with BF16
scales and biases, so they can differ from ratios of the two medians.

| Projection | Rows | Q4 BF16 | Alternative | Time | Change | Faster pairs |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Output head | 1 | 1,444.37 | Q5 BF16 | 1,607.50 | +16.22% | 5/16 |
| Output head | 5 | 2,032.60 | Q5 BF16 | 1,929.06 | −5.13% | 15/16 |
| Output head | 16 | 1,749.73 | Q5 BF16 | 2,103.21 | +20.00% | 2/16 |
| MLP down | 5 | 246.69 | Q4 F16 | 217.13 | −12.10% | 14/16 |
| Key or value | 5 | 16.93 | Q8 F16 | 10.95 | −35.38% | 15/16 |
| Key or value | 512 | 82.45 | Q8 F16 | 102.13 | +23.89% | 0/16 |

The [selector](../src/affine_format.c) switches from per-row
projections to tiles after five rows. The assistant and verifier
can both read the head, at different widths. Keeping one more bit
on that matrix can cost time even if verification alone gets faster.
The key and value matrices are small enough that a large percentage
change buys little time per layer.

With 512 input rows and Q4 BF16 tables, fused gate and up took
4,870.60 µs versus 4,755.19 for two projections and SwiGLU.
Those two series ran separately. Keep the current fusion policy
pending a paired prefill test. The [benchmark](benchmarks.md#glimmer-affine-projection-costs)
uses synthetic inputs. It does not measure model accuracy, draft
acceptance, or time to a complete answer.

## Unpacking GGUF verification rows

**Keep the byte conversion for packed matrices with several input
rows.** Across 20 [paired rounds](../benchmarks/gguf-rows-micro-2026-12-27.csv)
on the 48 GiB M5 Max, GPU time for two through five rows fell by a
median 3.96% on the sampled Glimmer layers and 2.90% on Qwen3.8.
Every width improved at the median. The summed widths won 20 and 18
rounds respectively. Whole replies still need a cooler comparison.

The [short projections](../src/affine_rows.metal) already have four
unsigned code bytes in each word. Binary16 represents each integer
from 1,024 through 1,279 exactly. Set the exponent and the low eight
fraction bits in two pairs of lanes, then subtract 1,024 before widening
to FP32. This uses the idea behind [MARLIN's conversion](https://arxiv.org/pdf/2408.11743#page=6)
on the decoded bytes. It keeps the FP32 product order, scale, bias and
accumulator. The one-row and MLX paths still use their own code reads.

All ten builds matched the reference on 13,483,008 BF16 values each,
including all 16 packed types. `convert` changes just the conversion.
Holding input rows as BF16 scalars (`brief`), vectors (`chunk`) or
vectors with a cast through half (`bytes`) saved at most 0.13% on the
combined score. BF16 vectors with the same binary16 conversion
(`magic`) finished within 0.16 percentage points of `convert`. Sharing
packed slices across rows (`shared`, `stream`) and doing so with
binary16 (`direct`, `serial`) also failed to beat the simpler change.
See the [selection rule and setup](benchmarks.md#gguf-verification-rows).

**Whole-engine times were mixed.** Both members of only four of 14
[fresh process pairs](../benchmarks/gguf-rows-engine-2026-12-27.csv)
stayed at nominal temperature. Times below are medians of those pairs
only, in seconds. Each process ran four prompts with 65 output IDs
apiece. First ID and decode sum the four intervals separately. Process
wall includes startup. Peak is the reported process footprint in MiB.

| IQ3_S with DFlash2 | Nominal | First ID | Decode | Process wall | CPU | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer 30B, cap 5 | 2/6 | 1.57 → 1.66 | 3.68 → 3.75 | 6.64 → 6.75 | 3.56 → 3.68 | 2357 → 2356 |
| Glimmer 30B, cap 16 | 1/4 | 1.90 → 1.86 | 2.49 → 2.41 | 5.73 → 5.66 | 3.30 → 3.37 | 2361 → 2361 |
| Qwen3.8 27B, cap 8 | 1/4 | 1.54 → 1.54 | 3.41 → 3.41 | 6.01 → 6.35 | 4.27 → 4.29 | 2937 → 2937 |

All 5,355 IDs per build matched, as did the draft counts and resumed
turns. At 132 positions, Glimmer's 26,670,336 BF16 scores matched
across libraries and between plain decoding and the five-row cap.
The [HTTP checks](../benchmarks/gguf-rows-http-2026-12-27.csv) got
the inventory call and result and all nine short answers right on
both builds. The second HTTP process ended at elevated temperature.

## Glimmer effort and short answers

**For short extractions and calculations on IQ3_S, try `low` if reasoning
takes the whole reply.** On [nine questions](benchmarks.md#glimmer-effort-check)
on December 27, 2026, IQ3_S answered all nine correctly with
`"reasoning_effort": "low"`. With `xhigh` it needed a higher output limit
to finish five of them. All seven unfinished trial replies across both files
had empty final text. The [effort](https://dev.meta.ai/docs/muse-glimmer/settings)
is a prompt setting. The output limit counts reasoning and the answer
together.

| Glimmer 1.5 30B | Effort | Output limit | Exact | Cut off | Reasoning IDs | Total IDs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native INT4 | xhigh | short | 7/9 | 2 | 1,457 | 1,544 |
| GGUF IQ3_S | xhigh | short | 4/9 | 5 | 1,691 | 1,754 |
| GGUF IQ3_S | low | short | 9/9 | 0 | 686 | 789 |
| GGUF IQ3_S | xhigh | 768 | 9/9 | 0 | 2,662 | 2,765 |
| GGUF IQ3_S | xhigh with experimental close | short | 7/9 | 0 | 864 | 967 |

Short means 192 IDs except 384 for the marbles question.
[Per question](../benchmarks/glimmer-effort-answers-2026-12-27.csv),
`low` used 55% fewer output IDs in total than `xhigh` with the same
limits. The effort comparison ran at elevated thermal state. Use the
counts for this set only. We have no matched speed measurement, native
`low` comparison or coding result from this test. Keep the
[OpenCode settings](muse-glimmer.md#tuning-an-opencode-session).

**Dropped the Glimmer cutoff.** Inspired by the early stop in
[s1](https://arxiv.org/abs/2501.19393), a trial build kept the `xhigh`
prompt and replaced the next replaceable ID at a block boundary with `<|eom|>`
once the self message had used 96 IDs. All nine continuations followed
their original first 99 IDs, including the self header, before the
replacement. It stopped the marbles calculation at 41 instead of 58
and returned Ana instead of Gil in the race. Quench has no
`reasoning_budget` option for Glimmer.

**Kept the Qwen4 budget module.** The [planner](../src/chat_budget.c)
owns the existing request, step and automatic rules. In 32,000 cases
under address and undefined behavior sanitizers, 19,200 were rejected
by both planners and all accepted decisions agreed. A [scripted HTTP
test](../tests/reasoning_budget_http_test.py) covers a separate bug.
At the target, the old server recorded `</think>` in place of either
`<|endoftext|>` or `<|im_end|>`. The server now keeps those IDs and
reports no budget intervention for either.

In [seven launches](../benchmarks/glimmer-effort-launches-2026-12-27.csv)
the original and trial servers matched all output IDs, prompt hashes and
finish reasons on 18 Glimmer controls (3,298 IDs per build) and 172 Qwen4
requests (21,173 IDs per build). Both Qwen4 quality probes **failed on
both builds**. With BF16 KV the adaptive and unrestricted runs each
scored 59/61, missing the exact answer twice on `bounds`. On the
[file selection probes](server-api.md#experimental-qwen4-reasoning-budgets)
step and unrestricted mode each chose the right file 5/12 times,
with different misses. The two end tokens were tested on the stub.
The final server drops the trial's Glimmer branch.

## Glimmer draft acceptance and verification time

**Improve the cost of checking several rows on IQ3_S.** On the
[same five prompts](benchmarks.md#comparing-glimmer-verification-costs),
the extra time with the [GGUF checkpoint](muse-glimmer.md#gguf-files)
came mostly from time per block. Both targets accepted a similar number of
guesses on these short, sampled paths. The two targets can choose
different IDs, so each followed both sets of recorded continuations.

On December 27, 2026, on the 48 GiB M5 Max, each run produced 485 IDs,
including five from prefill. The [replay tool](muse-glimmer.md#comparing-sampled-runs)
counts one block for each decode ID that does not follow a hit.
For this experiment `B = 480 − accepted` and `C = decode time / B`.
The cost of a block includes making proposals, target work and
sampling. Split the difference in time exactly as
`ΔB × mean(C) + mean(B) × ΔC`, averaging the two targets in each pair.
This separates changes in block count from changes in time per block.
The second term includes the choice of widths.

| Recorded path | Blocks INT4 / IQ3_S | Decode ms INT4 / IQ3_S | Extra ms from block count | Extra ms from time per block |
| --- | ---: | ---: | ---: | ---: |
| INT4 | 104 / 109 | 4,253 / 5,655 | 232 | 1,171 |
| IQ3_S | 111 / 111 | 4,575 / 5,902 | 0 | 1,327 |

Only two of six [regular pairs](../benchmarks/glimmer-cost-trials-2026-12-27.csv)
stayed thermally nominal. Their mean difference was 1,365 ms,
including 1,249 ms from time per block. The first pair ran INT4
first, the second IQ3_S first. Including model open and exit, the
means were 7.11 and 9.83 s wall, 0.52 and 3.91 s CPU and 969 and
2,357 MiB peak physical footprint. The footprint excludes some
file-backed pages. Neither plain nor five-row pairs stayed cool enough
to time.

The [step benchmark](../benchmarks/glimmer-cost-steps-2026-12-27.csv)
at position 512 also shows the gap. One nominal pair of profiles
survived out of two. Median wall times over 15 steps in ms were

| Checkpoint | Proposal | 1 row | 2 | 3 | 4 | 5 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native INT4 | 6.66 | 27.90 | 28.44 | 29.42 | 31.26 | 39.93 | 47.39 | 48.34 |
| IQ3_S | 7.15 | 26.63 | 32.10 | 38.55 | 45.85 | 54.37 | 57.71 | 62.45 |

The single row was competitive. The short verification blocks
spent most of their time on packed projections. At 16 rows this
checkpoint uses the 64-row staged kernels. The breakdown in the
serialized profile cannot be added to the normal wall times.

As a cross-check, multiply the differences between target step times
by the mean block count at each width. Interpolating missing widths
linearly gives 618 ms of extra target work at widths 2–5 and 435 ms
at widths 6–16, averaged over both paths. Actual context lengths vary
and this estimate omits assistant work and sampling.

**Keep the existing scheduler.** With checkpoint-specific costs
(`priced`), the mean IQ3_S time per block fell from 52.53 to 47.70 ms.
The block count rose from 110 to 116. The two nominal runs per
schedule averaged 5.779 and 5.533 s on IQ3_S and 4.414 and 4.346 s
on INT4. Both regular runs preceded both experiments. The change
also altered target draws, so these figures only suggest a follow-up.

In the [sampled checks](muse-glimmer.md#comparing-sampled-runs)
with 970 original target draws per checkpoint, the five-row cap
matched plain decoding everywhere. The default limit of 16 differed
at eight positions on INT4 and six on IQ3_S. The experimental costs
differed from plain at nine and three. Comparing two forced output
arrays alone would have hidden every difference.

**Fresh HTTP replies.** At `xhigh` and the 16-row cap, both called
inventory for AX, returned 17 and copied all 18 lines exactly.
On the arithmetic request with 384 output IDs, INT4 returned 58
in 345 IDs. IQ3_S reached the limit with 381 reasoning IDs and
no final text. These are individual examples. They and the
recorded continuations say little about general model quality.

## Full quantization groups for Glimmer

**Read the scale and offset once per 256 weights on the M5 matrix
path.** A native [INT4 group](muse-glimmer.md#checkpoint-format-fractional_q4)
in Muse Glimmer 1.5 holds 256 weights. The
[verification loop](../src/muse_glimmer.metal) previously split
that group in half and loaded the same parameters twice. The new
loop walks all sixteen 16-weight tiles before the next load. It
keeps the FP32 scale and offset calculation, the cast to FP16 and
the order of the matrix products. Both full and restricted vocabulary
projections use the same loop.

On two layers in [24 rounds](../benchmarks/glimmer-wide-micro-2026-12-27.csv)
with the 30B target, the sum of GPU times for 6, 10 and 16 rows fell
in every round, by a median 5.01%. The two vocabulary products together
took 0.60% longer. Every alternative matched all 13,097,536 BF16 outputs
in [150 direct cases](benchmarks.md#glimmer-int4-verification-tiles).
The Metal library for the original entry is `base`, and `group` is
the new loop.

Reducing the span to 64 weights (`shorter`) cost 11.87% on layers.
Converting each code through half (`half`), vector conversion
(`vector`, `halfvec`) and loading activations earlier (`early`) stayed
within 1% at 128. Unpacking both bytes with binary16 fraction bits
(`packed`) cost 5.73%. Unpacking two channels together (`pair`) saved
1.08%. None of the 64-weight versions (`halfstep`, `pack64`, `pair64`)
helped.

**The width still matters.** In the 22-turn state test, caps of 2,
3, 4 and 5 reproduced the plain decoder's IDs and final scores.
Forcing blocks of 6, 8, 12 and 16 on ordinary text reproduced the
[previous gap to plain decoding](#december-22-2026-wide-draft-blocks-for-glimmers-int4-file).
At every width, 12 of 381 positions had KL divergence above 0.03,
the median was 0.00040, the maximum 0.37317 and 25 draws differed.
The streamed inventory request at five rows matched the plain
server's reasoning, tool call, result and usage.

**Default decoding was flat.** Compare the two libraries within
each mode. They use different budgets and sampling. The medians
below sum four prompts per process. Paired savings take the median
of the relative changes within launch pairs, so the sign can differ
from the change between column medians. Of the
[alternating pairs](../benchmarks/glimmer-wide-engine-2026-12-27.csv),
three of nine default and three of six forced pairs stayed thermally
nominal on both sides. Pressure was normal with no swapouts.

| Schedule | Decode ms | GPU ms | Paired saving | Wins | Process wall s | CPU s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default, 97 IDs each | 3,199 → 3,231 | 3,118 → 3,148 | 0.25% | 2/3 | 4.91 → 4.98 | 0.369 → 0.373 | 971 → 971 |
| Force wide, 65 IDs each | 1,664 → 1,636 | 1,634 → 1,606 | 1.41% | 3/3 | 3.40 → 3.39 | 0.330 → 0.327 | 966 → 966 |

Across these pairs, saved-score runs and HTTP at 16 rows, all 6,145
output IDs per build agreed. So did the 39,601,408 scores at 196
positions checked at forced widths. In both builds the server called
`inventory` for `AX`, gave `17` after tool feedback, answered the sum
with `58` and copied all 18 lines. The two HTTP runs were warm and
serve as correctness checks only. The change affects neither the
MLX and GGUF targets nor the older Mac matrix kernels.

## Keeping short projection inputs in BF16

**Keep a single loop for two through eight input rows.** Three rows
used to have their own kernel. In the
[shared Metal kernel](../src/stages.metal) each lane retains its
activation strip in the original BF16, then widens to FP32 for the
activation total and each multiply-add. Four-bit products keep four
terms per partial sum. Eight-bit products keep their single running
sum. Quench already checks for groups of 32, 64 or 128 weights,
so the group index is a shift by the number of trailing zeros in the
group size. The names and dispatch shapes stay the same.

On December 27 on the 48 GiB M5 Max, eight alternatives and the
original each matched 3,153,088 BF16 outputs from the single-row
reference across 252 cases. In the
[isolated test](../benchmarks/projection-rows-micro-2026-12-27.csv),
merging the loops alone (`common`) cost Glimmer 13.7% at three rows.
Replacing division alone in the merged loop (`shift`) still cost 6.5%
there. Keeping inputs in BF16 (`brief`) saved 3.0% there and 17.3%
at four rows. It won the combined widths on both models in all 18
rounds. Median paired savings were 6.21% for Glimmer oQ4e and 2.45%
for Qwen4 oQ4.

The other alternatives tried byte vectors (`byte`) and a binary16
unpack (`packed`) for Q8, and the
[two-part Q4 dot product](#unpacking-routed-q4-weights) with buffered
inputs (`pair`), with a byte-vector Q8 path (`fused`) or while
reading the inputs once per pair of weight words (`stream`). Only
`brief` and `stream` met the [per-model and per-width limits](benchmarks.md#short-projections-with-bf16-inputs).

**On Glimmer 30B oQ4e with DFlash-2 limited to five rows**, all six
[fresh process pairs](../benchmarks/projection-rows-engine-2026-12-27.csv)
finished decoding sooner. For 65 IDs each of proof, code, reasoning and
copy, median paired decode time fell 4.11%, including 4.24% on copy.
The four prompts kept the same 188 of 199 proposals. These are medians
per process. The paired percentages compare the two sides within each
launch pair before taking the median.

| Glimmer oQ4e | Before | After |
| --- | ---: | ---: |
| Time to first ID, summed | 1,568 ms | 1,562 ms |
| Decode, wall | 3,489 ms | 3,316 ms |
| Decode, GPU | 3,437 ms | 3,265 ms |
| Process wall | 5.408 s | 5.239 s |
| Process CPU | 331 ms | 326 ms |
| Peak process footprint | 965.94 MiB | 966.00 MiB |

There was no consistent first-ID gain. Other Glimmer formats such
as the native INT4 and IQ3_S files use different projections. The
five-row measurement does not cover the wider default.

Qwen4's full decode time barely changed. Two of six DFlash2 pairs
and two of four MTP pairs stayed nominal. One of two [HTTP pairs](../benchmarks/projection-rows-http-2026-12-27.csv)
did. The other pairs had elevated temperatures.

| Qwen4 35B oQ4 | Decode ms | Process wall s | CPU s | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| DFlash2 r12, BF16 KV | 7,320 → 7,301 | 8.93 → 8.90 | 1.32 → 1.26 | 2,232 → 2,232 |
| MTP, NVFP4 KV | 2,081 → 2,077 | 3.44 → 3.46 | 0.80 → 0.80 | 1,481 → 1,480 |

Both builds gave the same 29,726 output IDs each, including warm
engine runs and excluding the HTTP warm-up prompt. Draft counts,
resumed output, repeated prompts, HTTP text and stop reasons also
matched. Of 108,311,040 equal BF16 scores per build, 47,677,440 came
from Qwen4, 7,292,928 from Qwen3 0.6B and 53,340,672 from Glimmer.
The Glimmer scores at 132 positions also agreed exactly between
plain and assisted decoding on each build, including a seeded sample.

## Choices of fixed values

**Combine finite choices before writing grammar rules.** For
[`oneOf`](https://json-schema.org/draft/2020-12/json-schema-core#section-10.2.1.3)
exactly one branch must match. When the branches allow disjoint sets of
values their union is safe. Apply the same type filter to the
[overlap check](../src/json_index.c) and to generation. Group candidates
by key, then compare actual values, including numbers that share a key
after rounding. Keep strict validation and error paths per branch.
Compile the spellings together as for a single enum. References, relaxed
unions and mixed rules still take the general path.

The [older compiler](https://github.com/DeeStiz/quench/tree/50acd377fc6c)
could lose options while waiting on too many separate parses. For 5,000
`anyOf` branches with two integers each it admitted 4,207 of 10,000.
The new compiler admitted all 10,000. On 8,192 labels sharing a 60-byte
prefix, coverage rose from 128 to 257 of 257 sampled labels. The same
inputs with `oneOf` used to be refused outright. In the
[full check](../benchmarks/finite-coverage-2026-12-27.csv) the new build
accepted all 53,416 legal probes and rejected all 180 invalid ones.

Qwen3 0.6B copied 8/16 requested values under those two `anyOf` schemas,
then 16/16. The eight misses were exactly the values its grammar had
excluded. For example, 4810 became 481. The new `anyOf` and `oneOf`
answers matched every ID of the flat enum. Gemma 4 E2B got all 16
previously refused `oneOf` calls right. The [two orders](../benchmarks/finite-answers-2026-12-27.csv)
matched on all 1,276 control IDs across the two passes per build.
These are constrained copying and selection tasks.

The [paired timings](../benchmarks/schema-finite-2026-12-27.csv) only
cover unchanged answers. All 40 pairs met the
[protocol](benchmarks.md#checking-fixed-choices). Each child starts the
CLI, reads the input, compiles the schema and tests candidates. Wall and
CPU are medians in ms and RSS is the largest child peak in MiB.

| Input | Wall | CPU | RSS |
| --- | ---: | ---: | ---: |
| 8,192 integers | 12.12 → 9.94 | 10.46 → 8.30 | 12.64 → 9.97 |
| 8,192 labels | 12.90 → 10.66 | 11.11 → 8.95 | 14.84 → 10.72 |
| 4,096 long labels | 15.20 → 11.11 | 13.21 → 9.07 | 15.73 → 9.89 |
| 1,024 objects with two tags | 9.04 → 9.02 | 7.49 → 7.36 | 9.00 → 9.02 |

## Gemma tool properties

**Keep the choices visible when a property lacks a single type.**
An [enum](https://json-schema.org/understanding-json-schema/reference/enum)
can stand on its own and [type](https://json-schema.org/understanding-json-schema/reference/type)
can be a list. The four Gemma templates write a blank type or a string
representation of that list, dropping the enum. Use the template's
array-item notation instead and include referenced definitions once.
The strict grammar still sees the original schema.

In [96 forced calls](../benchmarks/gemma-properties-2026-12-27.csv) on
Gemma 4 E2B 4-bit, `1a98122847b2` returned HTTP 400 for 80. Both the
checkpoint template control and the new renderer produced legal arguments
for all 96. Asking for the first through fourth options exposed the difference
between legal and correct. On the 40 previously refused calls asking by
position, the template got 2 right and the new renderer got 40. Naming the
answer in the question gave both 40/40. The extra detail cost an average of
22.75 input IDs across those 80 requests.

The 16 ordinary typed calls had identical prompts and all 220 output IDs
on all three builds. Reversing the [run](benchmarks.md#gemma-tool-properties)
repeated every output ID. The five forms reuse the same eight sets of choices
and positions. This measures selection from a declaration on E2B. The larger
three checkpoints passed tokenizer and prompt checks only.

## Unpacking weights for prompt tiles

**Unpack two codes at a time, then apply each weight's scale and bias in
FP32.** The [binary16 trick](https://arxiv.org/pdf/2408.11743#page=6)
used by the [Q4 expert products](#unpacking-routed-q4-weights) also works
for Q8. The spacing at 1,024 is one and every high nibble fits in eight
bits even before shifting it down. Thus both `(1024 + q) - 1024` and
`(1024 + 16q) / 16 - 64` recover the exact integer. We still round once
to BF16 after the affine multiply-add. The same function stages 32
projection weights or 16 gate or up weights. No change to tile selection,
input alignment, the MMA fallback on older GPUs or the accumulation order.

On the 48 GiB M5 Max with macOS 27.3, [six alternatives to
`b4395bf9fc45`](../benchmarks/staged-screen-2026-12-27.csv)
each matched 28,831,744 16-bit words over 59 cases. With 14 rounds per
shape, the geometric mean of seven paired median GPU time ratios was
0.9834 with binary16 and one shift per byte, 0.9870 shifting per code,
0.9962 for integer pairs, 0.9981 for BF16 on Q4, 1.0008 for shared
scalar extraction and 1.0041 for byte vectors. The winner saved 2.38%
on routed gate/up and 1.59% on routed down. One dense linear projection
(2,560 × 4,096) took 0.84% longer. The Q8 controls took 0.26–2.24%
less time.

[Fresh launches](../benchmarks/staged-trials-2026-12-27.csv) used the
[rename task](benchmarks.md#unpacking-weights-for-prompt-tiles) on
December 27, 2026. Each first-ID column gives the median warm time
in milliseconds before and after. The last two columns use paired
changes in the sum of first-ID times over the listed lengths.

| Four-bit model | 512 | 2,048 | 4,096 | Pairs faster | Median time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 4B | 82.35 → 80.30 | 355.75 → 347.68 | 730.15 → 722.37 | 6/8 | 0.65% |
| Qwen3.5 35B-A3B | 95.99 → 94.83 | 391.17 → 386.48 | — | 6/6 | 1.23% |
| Qwen4 35B-A3B oQ4 | 114.15 → 112.90 | 471.15 → 468.63 | — | 5/6 | 0.87% |

All pairs met thermal, memory pressure and swap criteria. Variation
within nominal thermal state matters. On 4B the sum ranged from 5.73%
slower to 3.41% faster. Decode changed by at most 0.23% in the paired
median. Whole-process CPU changed by under 0.7%, median peak footprint
by under 1 MiB and Metal allocation was unchanged. This comparison
covers plain decoding with BF16 prefill and KV, chunk 512. It leaves
the [earlier comparison with mlx-lm](#dense-qwen35-4b-prompts) open.

Across 52 launches, all 2,695 output IDs per build and the 57,297,920
BF16 scores saved on the first pair matched, including the Qwen3.5 0.8B,
Llama 3.2 1B and Gemma 4 E2B controls. The Qwen3.5 float64 comparisons,
dense tile checks, 698 five- and six-bit comparisons against eight-bit
weights, 16 ggml expert formats and the stage tests passed.

## Large tagged choices

**Check possible overlaps, then share the prefixes that the model writes.**
A [`oneOf` value](https://json-schema.org/understanding-json-schema/reference/combining)
must satisfy exactly one alternative. A table with two columns can have
1,024 unique rows even when each column has just 32 different values.
Quench used to compare all 523,776 pairs in that example.

The [schema index](../src/json_index.c) now splits choices by up to eight
common required properties. Within each group, connect choices that
share a value key, including keys from lists. Each connected component
is a candidate group for the next split. Overlap implies a shared key
in every such field. Hash collisions or chains of ties keep extra pairs
for the exact comparison in input order. No product of the lists is
needed. The example above needed zero exact checks. Duplicating the last
pair needed one, and reported the same conflicting choices.

On December 27 the [paired Mac runs](../benchmarks/schema-tags-2026-12-27.csv)
used [this protocol](benchmarks.md#checking-tagged-replies). All 40 pairs
had nominal thermals, normal pressure, no new swap-outs and identical
output. Wall time includes starting the child, reading, compiling and
checking examples. CPU is user plus system. Times are medians in ms.
RSS is the largest child peak in MiB.

| Choices | Wall | CPU | RSS |
| --- | ---: | ---: | ---: |
| 1,024 pairs of tags | 136.28 → 9.03 | 134.48 → 7.51 | 9.02 → 8.98 |
| 1,024 with a constant first field | 187.93 → 9.59 | 186.19 → 7.91 | 9.64 → 9.48 |
| 576 pairs of two-value lists | 50.84 → 7.55 | 49.21 → 5.96 | 7.59 → 7.53 |
| 1,000 triples | 134.77 → 10.61 | 132.98 → 8.89 | 10.22 → 10.17 |
| 1,024 with a duplicate at the end | 137.52 → 7.67 | 135.73 → 6.03 | 7.61 → 7.63 |
| 200 lists of 200 numbers | 20.95 → 21.32 | 19.14 → 19.32 | 13.91 → 13.98 |

Each two- or three-field case won all four pairs. Single tags,
small schemas and 20,000 empty alternatives moved less than 3%.
These measurements cover the parser only.

A second problem appeared while testing why large schemas were
slow. Two open parses per object at the first optional space exhausted
the limit of 4,096. Choice 2,049 could be silently lost. For 256 or more
alternatives the [grammar builder](../src/grammar.c) now tries to share
the literal prefixes, including whitespace calls. It retains the original
continuations. A prefix stops at 512 bytes, and the pass branches on at
most one short list per path. The first prototype handled only closed
objects of constants and missed seven of 16 shapes. Another used space
needed by later rules. Waiting until the full grammar fits restored the
same largest optional suffix of 1,032,401 bytes next to 800 choices.

Across the 16 shapes, all 324 intended values were reachable, up from
140. All 91 invalid probes stayed out. A separate sanitizer run checked
120,705 inputs across 13 large schemas, including references. Results
and error text matched on 4,450 smaller differential cases. The parser
still bounds simultaneous parses. Long or variable prefixes and schemas
without space left for sharing can still meet the limit.

### Choosing a value after two calls

[JSONSchemaBench](https://arxiv.org/abs/2501.10868) separates constraint
coverage from answer quality. Both builds wrote legal objects for all
eight copy prompts, but the original answered `240` when asked for
`2407`. With 3,000 possible tags, exact numbers rose from 4/8 to 8/8
on **each** model. In [two orders](../benchmarks/structured-runs-2026-12-27.csv)
all 520 input counts matched. Across the other 60 cases per model
and a streamed repeat, all 2,820 output IDs per build matched.

For the [failed tool](#failed-tool-results) pairs, each of the two
possible values was correct half the time. The following
[exact counts](../benchmarks/structured-lookup-2026-12-27.csv)
are the same on both builds. Models could call again. A call or
truncated reply counts as a miss. Showing a schema uses
[`quench_schema_prompt`](server-api.md#structured-replies).

| Output requested | Qwen3 0.6B | Qwen4 35B oQ4 |
| --- | ---: | ---: |
| Value alone | 0/8 | 0/8 |
| JSON string | 6/8 | 1/8 |
| String restricted to both values | 7/8 | 3/8 |
| Same two choices shown to the model | 6/8 | 0/8 |
| Source and value, 4 × 4 combinations | 2/8 | 6/8 |
| Same 16 combinations shown to the model | 3/8 | 7/8 |
| Source and value, 16 × 16 combinations | 2/8 | 6/8 |

When shown just the two values Qwen4 started another tool call on all
eight and reached the 16-ID limit. In a [separate service check](../benchmarks/structured-service-2026-12-27.csv)
with DFlash2 r12, explicitly closing the tools for that turn took that
score from 0/8 to 8/8. The 16-way object with the schema hidden went
from 6/8 to 8/8. Hiding the two-value schema still gave only 2/8
with tools closed. Use the final-turn setting when another lookup
would be wrong. These eight fixtures do not establish a best format
across models.

## Failed tool results

**Keep the failure on the tool result.** A `tool_result` from
`/v1/messages` lost its `is_error` flag during translation. Success and
failure with the same text produced exactly the same prompt. The
[translator](server-api.md#tools-usage-and-other-fields-on-v1messages)
now marks the text inside the family's usual result wrapper and
preserves the flag for Qwen4's reasoning budget. A failed search
leaves the available tools unchanged.

A [study of unreliable tool outputs](https://arxiv.org/abs/2610.10062)
distinguishes detecting an error from recovering from it. The
[December 27 trial](benchmarks.md#checking-failed-tools) tests the
first decision after the error. It includes a failed lookup that
returns a plausible value and pairs of lookups in which only one
value can be used.

| Exact replies, [per case](../benchmarks/tool-errors-2026-12-27.csv) | Qwen3 0.6B | Qwen4 35B oQ4 |
| --- | ---: | ---: |
| Value after success | 8 → 8 of 8 | 7 → 7 of 8 |
| Requested fallback after failure | 0 → 4 of 8 | 1 → 6 of 8 |
| Both right on identical data | 0 → 4 of 8 | 0 → 5 of 8 |
| Successful value alone out of two calls | 2 → 0 of 8 | 0 → 0 of 8 |
| Fallback when the text already explains the failure | 1 → 1 of 4 | 4 → 4 of 4 |

For Juniper, the tool returned 11 either way. Both models used to
answer 11 in both cases. With the marker, both replied 11 for success
and NA for failure. Across the eight single failures, repeating just the
failed value dropped from eight to one on Qwen3 and seven to one on
Qwen4. A wrong answer can still include the failed value in a sentence.

The [two-call replies](../benchmarks/tool-errors-double-2026-12-27.csv)
need a separate check. As a follow-up, count answers that mention
the successful value as a whole word without mentioning the failed one.
Qwen4 went from three to eight. It added prose every time. Qwen3 stayed
at four, and seven of its eight new replies reached the 16-ID limit.
This count can include a truncated answer or a wrong attribution. Keep
the exact scores above for applications that expect just the value.

The flag added four input IDs for Qwen3 and five for Qwen4. The
[second pass](../benchmarks/tool-errors-runs-2026-12-27.csv) repeated
every answer in reverse order. All 392 predicted prompt lengths
matched, including the eight streamed requests. All 112 comparisons
of unchanged inputs matched prompt hash, output IDs, finish and text.
The flag also matched writing the marker by hand on all eight single
failures on both models. Across 13 synthetic tokenizer configurations
the stub server put the marker in the expected result. The real
generations had normal memory pressure, nominal thermal readings and
no new swap-outs at request boundaries. Reply lengths changed. This
was an accuracy check.

## Unpacking routed Q4 weights

**Use one 16-input dot product for the gate, up and down projections.**
The [December 27 trial](benchmarks.md#comparing-routed-q4-products)
keeps Quench's four partial sums and the original 32-lane reduction.
Each SIMD lane still reads two byte-aligned words, even when the
checkpoint starts a matrix seven bytes past an eight-byte boundary.

[MARLIN](https://arxiv.org/pdf/2408.11743#page=6) describes recovering
two 4-bit integers at a time using the fraction bits of a pair of
binary16 numbers. At 1,024 each consecutive representable number is
one unit apart. A low nibble gives `1024 + q`. Subtracting 1,024
recovers the exact unsigned code. A high nibble gives `1024 + 16q`,
so multiplying by 1/16 and subtracting 64 recovers the code. Quench
then does the dot products and affine correction in FP32. This only
changes how the kernel reads codes. All 65,536 possible halves of a
word passed in each position in the host check.

All six alternatives matched 2,359,296 BF16 elements each at widths
1 through 8. Among them, extracting even and odd nibbles as bytes
saved under 1% and sharing weights between adjacent rows that chose
the same expert cost time. The binary16 method won the
[isolated comparison](../benchmarks/routed-weights-micro-2026-12-27.csv).
Across 14 balanced rounds, its median paired reduction for the sum at
3, 4, 6 and 8 rows was 3.06%. Times below are GPU milliseconds for 40
routed layers with a mix of shared and distinct experts.


| Rows | Down | Original | Binary16 unpack | Median paired saving |
| ---: | --- | ---: | ---: | ---: |
| 1 | Combined | 1.214 | 1.204 | 0.80% |
| 3 | Combined | 2.415 | 2.380 | 1.36% |
| 3 | Parallel | 2.410 | 2.370 | 1.61% |
| 4 | Combined | 3.056 | 3.010 | 1.52% |
| 6 | Combined | 4.280 | 4.125 | 3.61% |
| 8 | Combined | 5.510 | 5.280 | 4.32% |

The [full engine runs](../benchmarks/routed-weights-engine-2026-12-27.csv)
on Qwen4 35B oQ4 kept four of six DFlash2 pairs and three of four MTP
pairs. All seven had shorter decode times. These are medians in ms
per launch, each with either eight DFlash2 prompts or four MTP prompts.
The copy prompt is included in the totals. First-ID time was flat.

| Interval | DFlash2 r12 BF16 | MTP NVFP4 |
| --- | ---: | ---: |
| First IDs | 1,004 → 1,002 | 827 → 829 |
| Decode GPU | 7,104 → 7,031 | 1,997 → 1,977 |
| Decode wall | 7,462 → 7,353 | 2,100 → 2,085 |
| Decode without copy | 6,978 → 6,873 | 1,830 → 1,816 |
| Copy alone | 480 → 474 | 271 → 267 |
| Process wall | 9,218 → 9,113 | 3,579 → 3,563 |
| Process CPU | 1,468 → 1,422 | 931 → 926 |

Median paired savings in decode wall time were 1.47% and 0.99%.
CPU time fell in two pairs in each group. Peak footprint stayed
within 1 MiB at 2,232 and 1,480 MiB respectively. Only the first
[HTTP pair](../benchmarks/routed-weights-http-2026-12-27.csv) stayed
cool. Its four coding requests took 18.873 then 18.041 seconds in total.
The other pair ran warmer and changed direction. Leave HTTP speed open.

All 27,854 output IDs per build matched across plain, sampled,
interrupted and resumed turns, both drafters and the coding requests,
including the fixed-length warm-ups. So did all 47,677,440 plain
BF16 scores, the draft counts and recorded replies. Both versions
returned the original queue function for the planted bug and made
only the requested edit to the Python syntax tree. The check did
not execute generated code. These results establish parity on this
sample. They do not measure a change in coding skill.

## Repetition on speculative targets

**Honor the request and leave the default off.** Qwen4 and Inkling-2
used to discard a validated `repetition_penalty`. The [signed logit
rule](https://arxiv.org/abs/1909.05858) now applies once to each ID
in the prompt or reply. Presence then applies to the reply alone.
The draft distribution stays as proposed. The verifier uses the adjusted
target for both acceptance and replacement. Its old GPU shortlist lacks
prompt history, so a factor above 1 takes the full row.

In the [December 27 replay](benchmarks.md#verifying-target-repetition-penalties)
a factor of 1.2 gave these disagreements with an independent stable
sort on each build's own plain BF16 rows and actual prefix.

| Model | Old | New |
| --- | ---: | ---: |
| Qwen4 35B oQ4 | 45/384 | 0/384 |
| Inkling-2 Mini 4-bit | 67/384 | 0/384 |

[Testing processor state during speculation](https://arxiv.org/abs/2611.04042)
motivated checking the two histories at every penalized draw. All 1,456
draws matched, including 741 accepted proposals, 427 residual draws
and 48 masked redraws. All four interrupted replies matched their
uninterrupted runs. With repetition off, 5,152 IDs across 148 requests
per build and 387,398,592 plain scores matched exactly.

**Copying can suffer.** On 11 short HTTP tasks at a 48-ID cap, Qwen4
went from 9 exact answers at factor 1 to 7 at 1.2. It lost two copies
and changed a reading of 22 to 130. Inkling went from 2 to 1 with
9 and 10 replies reaching the cap. The two models each returned the
requested strict JSON object at both settings. An explicit 1.2 matched
inheriting it from the server. Explicit 1 matched the old build.
These checks cover request behavior and a [known risk of raw score
penalties](https://arxiv.org/abs/2607.09791). Use 1 for verbatim tasks.

**Count raw scores first.** Looking up both bitsets on every logit
slowed the host replay. Instead, count each BF16 code, then enumerate
marked IDs a word at a time. Subtract reply and prompt-only counts
once per code. This keeps tie order and fits the existing scratch.

[Host medians](../benchmarks/target-repetition-host-2026-12-27.csv)
over six clean pairs for 1,152 draws with repetition off and no GPU
shortlist went from 241.35 to 197.70 ms wall and 239.31 to 195.40 ms
CPU. Peak RSS went from 67.05 to 66.66 MiB. Top-p fell from 171.99 to
121.50 µs per draw and top-p with presence from 198.71 to 148.15 µs.
Top-20 rose from 20.24 to 21.14 µs. All nine ID hashes matched.

[Engine medians](../benchmarks/target-repetition-generation-2026-12-27.csv)
in ms, six clean pairs, six 32-ID requests per sum.

| Model | Off, old | Off, new | Requested 1.2, ignored | Requested 1.2, applied |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 MTP | 1,260.42 | 1,261.70 | 1,223.43 | 1,229.84 |
| Inkling DSpark | 1,765.63 | 1,766.38 | 1,741.32 | 1,797.68 |

The controls were flat. At 1.2 the replies changed and both sums rose in
all six pairs. Inkling proposed 226 IDs and accepted 121 with the penalty,
against 216 and 123 without it. The host gain did not translate to a
generation speedup on these prompts.

## Reading ahead on cold weight mappings

**Keep the read hint and commit residency one span at a time.**
On December 27 the Qwen4 switch from Qwen3 0.6B took 2.139–2.142 s
to first text with no weight pages cached, down from 4.645–4.784 s.
The [earlier trace](#where-time-goes-when-switching-models) showed
that advising many mappings before pinning them could read the same
bytes twice. Committing the pending Metal buffers after each successful
hint gave the following results on the 48 GiB M5 Max.

[Paired runs](benchmarks.md#reading-ahead-on-mapped-weights), median
seconds from POST to first nonempty streamed delta, with plans ready.

| Visit | Base | Read ahead | Faster pairs |
| --- | ---: | ---: | ---: |
| Qwen4 cold, small peer | 4.663 | 2.140 | 6/6 |
| Back to Qwen3 0.6B | 0.111 | 0.110 | 3/6 |
| Qwen4 warm, small peer | 0.330 | 0.328 | 5/6 |
| Inkling-2 Mini, second visit in rotation | 4.095 | 1.833 | 5/5 |
| Qwen4, second visit in rotation | 4.610 | 2.087 | 5/5 |
| Nemotron-H, second visit in rotation | 4.061 | 1.678 | 5/5 |
| Sum over both passes through the three large models | 26.030 | 11.680 | 5/5 |

For cold Qwen4 the median page-in count fell from 22,701 to 3,020.
Disk reads stayed at 20.17 GiB. Across the six rotation requests they
went from 100.13 to 100.22 GiB. The earlier excess reads didn't recur.
A page sampled midway through each range keeps the warm path cheap.
A sample can miss. Both the sample and the advisory read are optional.

| Per server process, base → read ahead | Small peer | Three large models |
| --- | ---: | ---: |
| Wall time including startup, probes and exit (s) | 7.87 → 5.33 | 30.34 → 16.19 |
| User + system CPU (s) | 2.62 → 2.55 | 8.17 → 7.17 |
| Peak physical footprint (MiB) | 845 → 847 | 1,138 → 1,137 |
| Maximum RSS (MiB) | 456 → 454 | 507 → 523 |

All 11 pairs had nominal thermals, normal pressure and no new host
swapouts. The 340 generated IDs per arm, prompt hashes, text, finish
reasons and draft counts matched. Including the pilots, each model
gave a single reply signature across 120 requests in total. Separate
cache checks on Qwen3 and Gemma 4 12B matched all 64 IDs and the
cached bytes, including 1.13 GiB on Gemma after copying 5.11 GiB.
The switch and recovery test and stage lifetime check passed.

**Dropped two guards.** Both pilots that required enough free pages
plus 2 GiB before advising a span sped up the cold small-peer test. On
a pass through the three large models, the two guarded pilots took
12.77 and 12.91 s, close to 12.94 s on the base. The unguarded hint
with an early commit took 6.02 s. macOS can evict the file pages of
the previous model even with little free memory. The kernel denied
the no-age flag in a separate host probe. Use ordinary hints with
flags zero. No speed claim for other Macs, filesystems, model sizes
or token generation after the switch.

## Where time goes when switching models

**The file cache explains most of the gap.** On December 27 the
unmodified Qwen4 MTP server took 4.814 s to the first streamed
delta when the destination files were cold and 0.413 s when
switching back from Qwen3 0.6B. It took 4.644 s when switching
back in the [three-model rotation](archive/adapter-qualification.md#switching-costs).
The sum of the three models' planned weights alone exceeds this
Mac's 48 GiB.

[Instrumented rotation](benchmarks.md#separating-a-model-switch-from-the-first-reply),
second visit with cached tokenizers. The first five times are
seconds. The last column is from a separate stock process.

| Target | Close | Engine open | Inside residency calls | Engine first ID | First delta | Disk GiB | Page-ins | Stock first delta (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling | 0.095 | 3.808 | 3.720 | 0.067 | 4.034 | 15.42 | 15,758 | 4.027 |
| Qwen4 | 0.090 | 4.479 | 4.353 | 0.058 | 4.686 | 18.16 | 18,815 | 4.644 |
| Nemotron-H | 0.123 | 3.753 | 3.706 | 0.057 | 3.955 | 15.46 | 15,829 | 4.010 |

On these returns, planning and tokenizer lookup together took
less than 0.1 ms per switch. File mapping and wrapping the
mappings in buffers took under 3 ms. There were no new pipelines
in the batch compile calls. The warm command itself took under 4 ms.
The wait is mostly in committing and requesting [Metal residency](https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets).
That can happen inside either binding or prewarm, as subsequent
allocations cause another commit. Selecting Qwen4 explicitly on
the stock server brought the first delta after selection to 56 ms.
Including selection, the client still waited 4.565 s.

**A read hint helped in one case and hurt in two.** We tested all
the large mapped ranges, instead of the [first 128 MiB](archive/adapter-qualification.md#switch-read-ahead-trial)
of each. Sequential access advice barely moved the two cold pilots.
Speculative reads returned 26 errors on cold Qwen4 and were dropped.
Only vector advisory reads (`F_RDADVISEV`) went on to paired trials.

[Six alternating pairs](../benchmarks/model-switch-2026-12-27.csv),
Qwen3 0.6B → Qwen4 → Qwen3 → Qwen4, median seconds on Qwen4.

| Visit | Hint | Plan | Engine open | Advisory read | Residency | First delta | Page-ins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | Off | 0.763 | 4.532 | 0 | 4.403 | 5.438 | 20,788 |
| Cold | On | 0.758 | 2.023 | 1.527 | 0.362 | 2.933 | 1,107 |
| Return | Off | <0.001 | 0.274 | 0 | 0.157 | 0.338 | 0 |
| Return | On | <0.001 | 0.303 | 0.035 | 0.153 | 0.368 | 0 |

At most one 16 KiB page was still cached on each cold visit. Each
read 20.06 GiB during replacement. The advisory version was faster
on all six cold visits and slower on all six returns with over
20 GiB cached. Across the full three-request process, median wall
time fell from 7.945 to 5.472 s, CPU rose from 3.418 to 3.460 s,
and peak RSS was 456 vs 455 MiB. RSS misses file-backed weights.

When rotating the three large models, advising increased bytes
read on every return. Inkling read 27.96 GiB, Qwen4 32.29 and
Nemotron-H 29.61. First deltas took 4.583, 5.356 and 4.798 s.
A lower page-in count alone can hide extra reads. Drop the
unconditional hint. A replacement has to avoid both wasted warm
work and repeated reads when the models compete for file cache.

All 93 timed requests (640 output IDs) matched within model,
including text, finish, draft counts and prompt hashes.
Temperature stayed nominal, pressure normal and swap-outs zero. The separate
[adapter test](../tests/adapter_switch_test.py) passed, including
recovery from two attempts to open a missing model.

## Gemma 4 on twelve fixed continuations

**Keep the decode kernels as they are, including the [raw-text
exception](#december-22-2026-gemma-4-decode-kernels).** On December 27
we checked the 4-bit 12B Unified file on 12 further texts. Six are
documentation, six are code. The [test](benchmarks.md#gemma-4-on-source-and-documentation)
feeds the real continuation, so a choice at one step cannot change
the question at the next. It measures two things.

- How close is the whole distribution to a CPU FP32 pass of the same
  quantized checkpoint? A smaller mean KL is closer. A clear loss
  means the top two FP32 scores differed by more than 0.5 and only
  the row kernels of the two paths being compared got the winner.
- How much probability did the real next ID get? A smaller mean
  negative log probability (NLL) is better. A correct first choice
  counts in the last column regardless of its probability.

[756 decode positions](../benchmarks/gemma4-continuations-2026-12-27.csv),
63 per text, with 12 prefill positions reported separately in the file.

| Arithmetic | Mean KL | KL above 0.03 | FP32 winner | Clear losses | NLL | Real next ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0 | 0 | 756 | 0 | 5.2110 | 308 |
| Row kernels | 0.07838 | 138 | 701 | 0 | 5.1594 | 310 |
| Decode kernels | 0.06593 | 130 | 709 | 4 | 5.1690 | 311 |
| Round the post-norm, sum and product separately | 0.06629 | 132 | 708 | 4 | 5.1654 | 312 |
| Keep the residual in FP32 during decode | 0.06006 | 118 | 712 | 1 | 5.1607 | 310 |
| Also during prefill | 0.03431 | 101 | 718 | 5 | 5.1979 | 307 |

[Work on where to round a residual](https://arxiv.org/abs/2610.32951)
suggested the last three trials. Each kept BF16 projection inputs
and KV. The last trial changed the prompt too. It was closer to FP32
on nine texts but gave the real continuation less probability on
nine. The shipping decode kernels beat the rows on KL on ten texts
and lost on NLL on nine. A few positions can move the mean a long
way. These short passages cannot rank the kernels on instruction
following or factual accuracy.

**Replays.** The original 508 chat positions gave the same mean KL
to FP32 (0.00078), 502 winners and no clear losses. All three raw
KL figures between kernels reproduced. For the 27 and 600 ID cases
the shipping kernels still lost a clear choice each. For 3,000
IDs they met the FP32 limits. The trial with FP32 residuals on both
paths passed those per-case FP32 limits when scored on the original
continuations. It changed prefill and still missed the separate
row comparison. On the documents at `00eb49c5`, the unmodified
`gemma4-decode-accuracy` script failed after 27 and 3,000 IDs, passed
after 600 and matched both copied replies.

**A separate speed trial.** One dispatch replaced the post-norm,
residual addition and next norm, retaining every BF16 rounding.
We left the last feed-forward addition to the original head path.
All 385,875,968 scores from the 19 cases and the IDs of six free replies
of 64 tokens each matched the original. The current raw test also
printed identical results on the original and trial builds. All 2,017 kernel checks passed. We
retested the three arithmetic trials on their original binary after
correcting a fixture that reused FP64 reference sums as FP32 inputs.
All 206 comparisons passed.

Of [eight alternating pairs](../benchmarks/gemma4-joins-2026-12-27.csv)
after warmup, six stayed at nominal temperature. They used
`qwen35_cli`, capacity 4,096, chunks of 1,024, no reuse or drafts.
Summed time to first ID improved in all six pairs for the seven
1–173 ID requests, by a median 1.51%. For the six 512–2,137 ID
requests it improved in two pairs and took a median 0.05% longer.
Across all 13 requests the paired median change was −0.04%, and
process wall time, including setup and a forced 63-ID continuation,
changed by −0.01%. Process CPU time changed by −0.46%. Peak RSS
was 5,294 vs 5,293 MiB, scratch 155 MiB on both. Pressure was
normal and no pages swapped out. We dropped the extra kernel.

**Keep the [CPU reader](../tests/affine_oracle.py).** It selects
rows of a mapped tensor before copying or expanding them. Reading
all 10,956 prompt embeddings, the full tied head in 16 slices of
16,384 rows, the final norm and five gate rows (2, 2, 1, 0, 88) took
1.502 then 1.259 s. CPU time fell from 1.502 to 1.259 s and peak RSS
from 1,765 to 1,146 MiB. This timer covers the reads and MLX
evaluation, excluding hashing and startup.

For a [complete FP32 pass](../benchmarks/gemma4-oracle-2026-12-27.csv)
on the first passage with 51 prompt IDs and 63 subsequent inputs,
the medians were 19.39 then 19.07 s inside `truth`, CPU 21.62 then
21.21 s, peak RSS 8,908 then 8,342 MiB. The 64 score vectors and
all retained IDs were byte identical. Both tests used a 256 MiB MLX
cache limit, two Accelerate threads and four alternating pairs of
fresh processes after warmup. All stayed nominal without swap-outs.
These are timings for a test tool. The inference engine is unchanged.

## Ordering the target distribution

**Keep the grouped fallback.** On Qwen4 and Inkling-2, a top-64
shortlist may be too short to prove the top-p cutoff. A presence
penalty made the fallback sort every vocabulary ID by all four bytes
of its score. Many IDs have the same BF16 logit. Each such logit can
give only two scores, depending on whether the ID has appeared.

The [ranking code](../src/target_order.c) sorts the occupied groups,
adds each weight as many times as the group occurs and scatters just
the retained IDs. Different groups that end at the same score use
one cursor. This preserves increasing ID order if a cutoff splits
a tie. A separate [draw](../src/target_sampling.c) uses that ordered
distribution for both acceptance and residual sampling. The repeated
additions share the stream sampler's FP64 helper. Multiplying by a
count instead could change a borderline decision. [Qrita](https://arxiv.org/abs/2602.01518)
motivated avoiding the full sort while preserving ties. This
implementation counts BF16 codes on the CPU.

On December 27 the [CPU replay](../benchmarks/target-host-2026-12-27.csv)
used 128 captured Qwen4 rows without a shortlist. Across six
[alternating pairs](benchmarks.md#timing-the-target-sampler), the
median in µs per draw with presence 1.5 and top-p 0.95 fell from
2,724 to 192. Replaying four just-accepted IDs took 2,913 then 192.
Top-p alone took 429 then 168. Skipping blocks of 32 that cannot beat
the last positive winner took top-20 from 141 to 19. The unfiltered path still uses its own histogram.
It went from 171 to 181. Whole-process wall time fell
from 2.230 to 0.237 seconds, CPU from 2.226 to 0.235 seconds and
peak RSS from 67.94 to 67.05 MiB. All nine ID hashes matched.

The GPU comparison used the 48 GiB M5 Max on macOS 27.3, starting
at `e5b29adf2019`. The [generation runs](../benchmarks/target-generation-2026-12-27.csv)
used Qwen4 35B oQ4 with two MTP drafts and Inkling-2 Mini MLX
4-bit with DSpark. These are medians of sums in milliseconds over
18 requests, 48 output IDs each. They exclude process startup.

| Setting | Qwen4 before | After | Inkling-2 before | After |
| --- | ---: | ---: | ---: | ---: |
| Ten with presence and a wide candidate set | 3,555 | 2,984 | 5,070 | 4,587 |
| Two with top-p alone | 608 | 612 | 960 | 961 |
| Six controls | 1,692 | 1,697 | 2,763 | 2,776 |
| All 18 | 5,854 | 5,294 | 8,789 | 8,325 |

Only two of six Qwen4 pairs and three of six Inkling-2 pairs stayed
at nominal temperature on both launches. The ten requests improved
in every retained pair, by 16% and 10% respectively using the medians.
The controls moved by less than 1%. Top-20 usually takes the GPU
shortlist, so its CPU-only speedup says little about default chat.
Peak physical footprints rose by less than 1 MiB. The first process
after switching models took longer to open. This particularly affects
Inkling-2, where the old build went first in two of three retained
pairs. Treat process wall time and CPU as diagnostics.

Each measured Qwen4 launch accepted 424 of 784 proposals and each
Inkling-2 launch 504 of 983. The 864 output IDs per launch matched
even in the warmer runs.

The separate plain runs matched all 387,398,592 BF16 scores. The
[full-sort reference](../tests/target_sampling_gpu.py) reproduced
1,728 of 1,728 draws. The 18 requests plus a pause, an unrelated
request, a resume and a constrained draw matched all 968 IDs per
configuration with MTP (BF16 and NVFP4 KV), DFlash2 r12 and DSpark.
All four resumes reproduced the uninterrupted IDs.

The Qwen4 and r12 files are the [five-draft trial](#five-qwen4-dflash2-checkpoints)
files. The Inkling-2 tensor file SHA-256 prefixes in order are
`75cbfb43a4ef`, `6f8239e6de29`, `8df3372ec0b8`, `d3fa0638f62d`
and `7c3b651317f0` (DSpark).

**A separate top-1 fix.** The existing [sampling test](../tests/sampling_test.py)
failed on the original build as well as the first grouped build. In
`rows-mtp`, unpenalized top-1 skipped greedy's correction of the
second draft. Both 160-ID replies already matched. On 30 prompt IDs,
top-1 accepted 82 of 150 drafts against greedy's 80 of 155. On 3,944
prompt IDs it accepted 91 of 132 against 93 of 131. With the same
correction it accepted 80 of 154 and 92 of 130. The sampled schedule
still omits a lone proposal at the end. Both builds passed under
`rows`. The timing cases never use k = 1.

## Matching Qwen4 drafts to plain decoding

Changing only the verifier on r12 reproduced all six first disagreements
with plain decoding from the [five-draft trial](#five-qwen4-dflash2-checkpoints).
With `QUENCH_QWEN4_VERIFY=rows` and no bulk copying, **all 80 draft
runs** matched their plain controls for all 257 greedy IDs. With
`matrix` the first differences appeared at zero-based positions 46, 41, 67,
16, 71 and 93 on `module`, `sort`, `reason`, `intervals`, `letter`
and `proof` respectively, in both orders. `prose` and `copy` still matched.
The [batch invariance analysis](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
explains how a change in projection width can change reduction order.
The drafts can choose different verification widths even on identical
prefixes. Matching greedy IDs measures reproducibility. These prompts
have no answer key.

The [104 launches](../benchmarks/qwen4-arithmetic-2026-12-27.csv)
on December 27 used `54e045ed9dce`, the same M5 Max and checkpoint
hashes as before. [Each round](benchmarks.md#comparing-verification-arithmetic)
rotated the order on each prompt and the second reversed it. Every
launch used a fresh process and had nominal thermal readings, normal
memory pressure and no swap-outs. Each draft below produced the same
3,584 post-prefill IDs across both rounds of the seven non-copy prompts. Rates exclude
the first ID.

| Draft with rows | Accepted / proposed | Passes | ms/pass | IDs/s | Copy IDs/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| r12 | 2,510 / 4,244 | 1,074 | 13.39 | 249.21 | 499.66 |
| Original | 2,502 / 4,174 | 1,082 | 13.38 | 247.63 | 489.66 |
| v3 | 2,532 / 4,686 | 1,052 | 14.03 | 242.87 | 493.75 |
| Agent | 2,484 / 4,042 | 1,100 | 13.13 | 248.25 | 490.88 |
| OnPolicy | 2,506 / 4,234 | 1,078 | 13.36 | 248.89 | 490.42 |

Keep r12. Its lead over OnPolicy was only 0.13%. Even choosing the
fastest draft separately for each prompt **after** timing saved just
2.46% and 1.84% of r12's decode time in the two rounds, ignoring the cost
of switching. v3 took 22 fewer passes, but each cost 0.64 ms
more. Original averaged 0.48 seconds of setup against 0.54 for r12.
Its mean process wall and CPU times were 1.71
and 0.68 seconds against 1.77 and 0.75 for r12 on the non-copy prompts.
Across all launches peak process memory reached 2.04 GiB and Metal
allocations reached 21.35 GiB. These measures overlap.

Both verifiers gave the same r12 IDs on `copy` at 32 passes per
request. Matrix verification reached 533.05 IDs/s here. The previous
trial with bulk copies took ten passes and reached 1,027.82 IDs/s.
Keep the existing defaults. Use rows **without** bulk copies when
testing a draft change against a plain greedy reference.

**Fixed prefixes.** We fed the eight plain replies back in blocks
of eight with every input kept. Row verification picked the plain ID at
all 2,048 scored positions. Relative to rows, the matrix path changed
52 top IDs with mean KL divergence 0.012253. The older single-row
kernels, used as a rounding control, changed 48 with mean KL 0.012788.
Both matrix figures passed the existing limit of twice the control.
Only seven of the 52 changes were exact ties on the row path. Its
median top-two gap on the changed positions was 0.375 logits and its
largest was 1.875. In this replay `prose` alone had 17 changes, though
r12's adaptive run agreed throughout. Fixed-width replay cannot locate
the cause of any single adaptive flip.

## Qwen4 experts on short prompt steps

A Qwen4 row chooses eight of 256 experts. With 32 prompt rows each
expert can receive a different row, leaving a 32-row tile nearly empty.
[ScatterMoE](https://arxiv.org/abs/2403.08245) describes the cost of
padding and copying routed inputs. Quench already avoids the input
copies on long prompts. Use the same row map, fused gate and up
projections and 16-row tiles for **9–63** fast prompt rows with MLX
Q4 g64 experts. Packed weights, masked attention and trial verification
keep their previous dispatches. The Metal library is unchanged.

First, extracting the common small expert path left all 6,103 graph
hashes from `build/qwen4_graph_test --dump` identical. With direct
gathering enabled, a nine-row final step with 40 layers lost
80 operations (1,599 → 1,519). For the installed oQ4 with no drafter,
`quench check` at capacity 4,096 and chunk 512 reserved 144 MiB less
scratch. At chunk 1,024 or 2,048 it saved 64 MiB on the larger contexts
tested. A synthetic model with different projections now needs another
32 MiB for index scores between 16K and 32K positions at chunk 1,024.
The old short-prompt buffers had covered that size class.

The first comparison put the baseline in a subdirectory without a
sibling `stages.metallib`. That [changes the automatic verifier](../src/optimization_identity.h)
even when given the same library by absolute path. Ten of 35 MTP
requests had different draft counts and one had different IDs.
Forcing matrix verification on the baseline beside the library
reproduced all 35 discarded baseline outputs and draft counts.
The [corrected comparison](benchmarks.md#comparing-qwen4-prompt-tails)
checks both paths before loading weights.

[The measurements](../benchmarks/qwen4-short-experts-2026-12-27.csv)
on December 27 used the same Qwen4 oQ4 target and r12 weights as the
[draft comparison](#five-qwen4-dflash2-checkpoints). In all 350
requests per build, every one of the 5,040 output IDs matched, as did
the draft counts. The four plain output rows per prompt also matched
on every BF16 score with both BF16 and NVFP4 caches, 69,529,600 scores
in total. The 13 routing and layout tests, 79 verification comparisons
and Q4 projection and GLU checks passed.

The six timed pairs used embedded MTP and BF16 KV. Two reached thermal
state 1 in the new process, leaving four pairs with both sides nominal.
The new build ran first in three of those four pairs. All launches
had normal pressure and zero swap-outs. The table uses only the four
clean pairs. Sum first-ID times within a launch, then take the median
in ms for each build. The last column counts individual prompts in all
four pairs, including controls outside the affected widths.

| Prompt IDs | Before | After | Faster |
| --- | ---: | ---: | ---: |
| 512 plus 9–63 (twelve lengths) | 1,920.35 | 1,817.43 | 48/48 |
| 545 repeated, 1,033, 1,087 and 2,081 | 1,204.24 | 1,156.46 | 15/16 |
| 512, 520, 576 and 945 controls | 604.10 | 601.58 | 7/16 |
| 9–63 alone (diagnostic) | 565.93 | 494.86 | 48/48 |
| All 35 requests | 4,413.48 | 4,180.92 | 126/140 |

The median **individual paired** first-ID reduction for 512 plus 9–63
was 4.76%. For the 12-request sum the paired reduction ranged from
4.07 to 6.61%. Each MTP process made 578 proposals and accepted 255.
Median decode wall time barely moved (3,166 → 3,163 ms). Whole-process
wall and CPU times went from 8.263 to 8.012 s and 1.112 to 1.098 s.
Peak scratch fell from 430.48 to 286.48 MiB. Reported Metal allocation
fell from 21,311.39 to 21,167.39 MiB, and peak process footprint from
1,059.75 to 915.21 MiB. These measures overlap.

## Sampling in ID order

[Grouping scores](#grouping-penalized-scores) left the full distribution
slower. Without a grammar, a top-k limit or a top-p cutoff, the stream
sampler visits IDs in order. Find the peak with a one-entry heap and
cache each score’s probability after min-p. Save every 512th partial
sum and the last. One uniform draw selects a block. Replay that block
from the saved sum to recover the ID. Every addition uses its original
order. The implementation shares the scaled score with grouped draws
and the prefix search with the per-ID fallback.

Negative presence can raise a score by at most the magnitude of the
penalty. Repetition never raises it. Add this upper bound to the largest
nonnegative BF16 logit of a block, then divide by temperature. Skip when
even this result cannot beat the heap root. An all-negative block uses
zero as its bound before the bonus. This works for small top-k too.

Building separate lists of distinct values before summing took 166 µs
against 93 µs for a plain full draw at 151,936 IDs in the first trial.
The second tried blocks of 64, 128, 256 and 512 IDs. All four had similar
CPU times. The last needs the fewest saved sums.

The first GPU comparison found a regression in the regular top-64
controls. The longer CPU check repeated it at 151,936 IDs, 13.41 → 18.16 µs.
Hold the root aside while moving heap children up, compare probability
and ID together, and on NEON check up to 128
codes before the 32-ID loop. The heap still holds the same IDs in the
same order. With 640 draws per case in six fresh rotating rounds, regular
top-64 went from 13.31 to 12.66 µs and from 16.77 to 15.10 µs. With min-p
the corresponding pairs were 11.65 → 11.32 and 15.32 → 13.88 µs.

[Six alternating pairs](benchmarks.md#timing-full-distribution-draws)
on the M5 Max used the same weights and kernels as the penalties test.
[CPU medians](../benchmarks/ordered-2026-12-27.csv) are in µs per draw
with 80 draws per case. The `full` driver used 495 → 161 ms of CPU and
15.39 → 9.11 MiB of peak RSS.

| Case | 151,936 IDs | 262,144 IDs |
| --- | ---: | ---: |
| Full, temperature 1 | 313.38 → 93.97 | 517.69 → 158.56 |
| Full, both penalties | 359.39 → 104.73 | 589.44 → 167.32 |
| Min-p | 245.56 → 91.57 | 415.55 → 153.47 |
| Top 64, negative presence | 157.53 → 24.69 | 265.07 → 35.29 |

All 36 CPU cases matched their previous ID hashes. Standard controls
were mixed. At 151,936 IDs top 50 with repetition rose from 12.87 to
14.12 µs and top-p with repetition from 145 to 154 µs. Both fell at
262,144 IDs. Plain top-p there rose from 176 to 182 µs on six of six
pairs.

[Qwen3 0.6B 4-bit HTTP](../benchmarks/ordered-http-2026-12-27.csv)
used the same two prompts and up to 80 output IDs. Median wall times
in ms sum requests within one process.

| Requests per launch | Before | After | Pairs faster |
| --- | ---: | ---: | ---: |
| Ten full draws including two with min-p | 1,649.47 | 1,457.08 | 6/6 |
| Two top-64 with negative presence | 296.27 | 273.25 | 6/6 |
| Four other top-64 controls | 523.23 | 522.65 | 4/6 |
| All 16 | 2,469.78 | 2,253.89 | 6/6 |

Server CPU time fell from 0.96 to 0.76 s. Peak RSS rose from 126.43 to
128.77 MiB. All 24 CPU and 12 server processes in the window ran at
nominal thermal state and normal memory pressure with no swap-outs.
All prompt hashes, text, finish reasons and 7,080 output IDs per build
matched. A full sort agreed on 1,280 actual draws and both pause/resume
checks matched. Qwen4 uses a different target sampler.

## Grouping penalized scores

The earlier stream sampler grouped equal BF16 scores with at most
one penalty. Turning on both put every surviving ID into a comparison
sort for top-p. [FlashInfer](https://flashinfer.ai/2025/03/10/sampling.html)
and [FlashSampling](https://arxiv.org/abs/2603.15854) describe other
ways to avoid this sort. Quench also needs the same ID for a given
seed, including at a rounded prefix boundary.

Within each of three classes, the logit transformation is monotone.
An unseen ID keeps its score. An ID in the prompt only gets repetition.
An ID in the reply gets repetition and then presence, even if it was in
the prompt too. Keep one byte per ID for the class. Walk the occupied
BF16 values of each class in descending score order, merge the lists by
probability and accumulate each repeated mass as in the original ID
order. If the nucleus ends inside a tie, recover the drawn rank in
increasing token order across all classes. Count occurrences for windowed
sampling separately so it cannot clear a stream’s history.

[Six alternating pairs](benchmarks.md#timing-both-sampling-penalties)
used the same Metal library and checkpoint. An earlier CPU comparison
was discarded before starting a model because an incremental build reused
a stale object. The repeat checked the actual linked symbols.

[CPU means per draw](../benchmarks/penalties-2026-12-27.csv) in µs,
median across six launches per build. Each row starts with the same
4,096 prompt IDs and both penalties.

| Sampling | 151,936 IDs | 262,144 IDs |
| --- | ---: | ---: |
| Top-p 0.95 | 11,095 → 170 | 19,862 → 231 |
| Top-p 0.9, negative presence | 11,167 → 163 | 20,063 → 228 |
| Top-p 0.98, min-p 0.02 | 392 → 131 | 665 → 194 |
| All IDs, no nucleus cutoff | 451 → 380 | 783 → 633 |
| Top 20, top-p 0.95 | 6.25 → 6.21 | 8.63 → 8.62 |

All 28 ID hashes repeated. The standard controls include losses.
Full draws without penalties rose from 313 to 352 µs and from 524 to
596 µs. Top 64 with min-p rose by 2.03 and 1.72 µs. Plain top-p changed
by less than 1%. Qwen4 uses a separate target sampler and ignores
repetition in the server.

[Qwen3 0.6B 4-bit HTTP](../benchmarks/penalty-http-2026-12-27.csv)
used 24 and 1,020 input IDs with up to 80 output IDs. Median wall
times in ms sum the requests in each row within one process.

| Requests per launch | Before | After | Pairs faster |
| --- | ---: | ---: | ---: |
| Six top-p requests with both penalties, including two with min-p | 5,023.56 | 942.46 | 6/6 |
| Two with both penalties, full distribution | 359.89 | 348.47 | 6/6 |
| Six controls with top-k, repetition alone or neither penalty | 886.59 | 886.78 | 3/6 |
| All 14 | 6,269.36 | 2,177.15 | 6/6 |

The short request at 0.7 temperature, 0.95 top-p, 1.1 repetition and
1 presence fell from 1,159.65 to 160.71 ms. Median server CPU time
fell from 4.38 to 0.83 s, with peak RSS up from 124.55 to 128.59 MiB.
All 24 CPU and 12 server launches had nominal thermal state, normal
memory pressure and no swap-outs. Prompt hashes, text, finish reasons
and all 6,594 output IDs per build matched. Separately, the full sort
of 1,120 actual score rows agreed on every draw, including each HTTP
reply up to its stop. Both pause/resume comparisons matched.

## Skipping rejected token prefixes

A grammar only needs the full mask if it refuses the model’s first pick.
The [llguidance trie](https://github.com/guidance-ai/llguidance/blob/main/docs/optimizations.md)
skips whole rejected subtrees. Quench keeps its sorted vocabulary. If
the grammar accepts `a` bytes, the next entry sharing more than `a`
bytes must also fail. The same is true up to the next shorter common
prefix. Store the length and a bounded skip in the four bytes previously
used for length. A jump longer than 65,535 entries takes several steps.

Both samplers now visit allowed IDs in increasing order. Keep only the
winning candidates for small top-k and skip BF16 blocks whose maximum
cannot improve the greedy pick or heap minimum. The early versions using
only set bits or spans helped sparse masks but still spent hundreds of
microseconds on broad ones. The maximum is useful when many IDs survive.
The tests include ties, signed zero, padded mask words and long prefix runs.

[Host measurements](../benchmarks/masks-2026-12-27.csv) in µs on the
248,320-entry Qwen4 vocabulary. Each cell gives the median before and
after across eight launches per build. The last three columns use
synthetic logits. The stream column runs the shared sampler on this
vocabulary to isolate the algorithm. Qwen4 itself uses the target sampler.

| Allowed | Mask | Greedy | Stream draw | Target draw |
| --- | ---: | ---: | ---: | ---: |
| 1 key token | 83.90 → 1.51 | 52.51 → 1.70 | 70.83 → 1.73 | 60.24 → 1.78 |
| 10 digits | 83.71 → 1.50 | 53.42 → 1.71 | 64.59 → 1.80 | 57.32 → 1.74 |
| 104,260 text tokens | 2,234 → 2,222 | 313 → 3.88 | 440 → 6.04 | 696 → 108 |
| All but two | 0.83 → 0.79 | 654 → 4.13 | 261 → 5.75 | 833 → 225 |

Building the vocabulary once cost 31.76 → 32.77 ms for Qwen4 and
18.65 → 19.42 ms for Qwen3. The Qwen3 key mask took 51.78 → 1.23 µs.
The broad text mask still needs most of the grammar walk. All mask bits
matched individual token checks. All masks and selected IDs matched the
old build. Across 18 unrestricted sampling controls, all ID hashes
matched and median paired changes in mean time per draw varied from
−14.7% to +6.1%.

[Server measurements](../benchmarks/mask-server-2026-12-27.csv) use
four fresh pairs. Median total HTTP time for 12 structured replies was
372.35 → 365.57 ms for Qwen3 and 1,712.91 → 1,705.18 ms for Qwen4.
Both also got slightly faster on two unrestricted requests. The
differences are small enough that we claim only the CPU savings above.
Both builds agreed on prompt hashes and every one of 2,584 generated IDs
in 112 pairs. All structured replies were valid. Qwen3 got both fields
right on 3/12 per run and Qwen4 on 6/12. All 40 CPU and 16 server
launches had normal pressure and thermal readings with no swap-outs.

The first GPU check found that only EXL3 exposed plain Qwen4 scores.
Every plain head writes the same vocabulary buffer. Make those scores
available to diagnostics, still excluding exact prefix hits and drafts.
The [retest](benchmarks.md#timing-constrained-token-selection) repeated the
comparison and recomputed all 960 greedy picks from the two models’
BF16 rows. The drafted replies, seeded draws and pause/resume checks
passed. The tables use only that retest.

## Sharing the Qwen4 attention loop

The two grouped-query kernels for selected keys now share the traversal,
dot products, normalizer and partial writes. Only the cache read differs.
For finite scores let `m` be the running peak, `s` the next score and
`u = max(m, s)`. In the [online normalizer](https://arxiv.org/abs/1805.02867)
the weights are `exp(m-u)` and `exp(s-u)`. One is always 1. Compute
`exp(-abs(m-s))` once and assign it to the smaller score. Keep the
multiply-add order. This saves scalar work in the inner loop, a cost
also discussed in [FlashAttention-2](https://arxiv.org/abs/2307.08691).

On December 27, 2026 the [kernel probe](benchmarks.md#comparing-picked-attention)
compared four implementations over 21 shapes on the 48 GiB M5 Max.
The original, the shared two-exponential loop and the shared one-exponential
loop matched byte for byte in all four rounds. Each covered 10,897,920
FP32 words per round, including the peaks and normalizers. The largest
absolute difference from a double-precision recalculation on the checked
heads was 8.73e-8 for random inputs and 2.98e-5 including extreme scores.
A fourth version branched on a new peak. It differed in all four repeats
of the NVFP4 extreme case and was slower on sparse inputs. Drop it.

| Random inputs, at least 1,024 keys | GPU time change | Faster GPU pairs | Wall change | CPU change |
| --- | ---: | ---: | ---: | ---: |
| BF16, shared | +1.05% | 10/28 | +0.18% | 0.00% |
| BF16, single exponential | −0.15% | 17/28 | −1.77% | +2.25% |
| NVFP4, shared | −2.54% | 32/32 | −1.83% | −1.38% |
| NVFP4, single exponential | −4.01% | 32/32 | −3.64% | −1.10% |

These are median paired changes against `55c7089` in the
[isolated dispatches](../benchmarks/picked-attention-2026-12-27.csv).
The BF16 intervals were noisy. For example, at 16,382 keys with one
query row the original took 26.85–41.27 µs. The clearest win was NVFP4.
At 4,099 previous tokens and eight rows, median GPU time fell from
73.54 to 69.90 µs. Keep the shared loop with one exponential.

| Qwen4 oQ4, 257 IDs | Decode IDs/s, original → new | After first round | Process seconds | CPU seconds |
| --- | ---: | ---: | ---: | ---: |
| BF16, plain | 124.75 → 125.10 | 124.89 → 125.11 | 3.260 → 3.237 | 0.817 → 0.794 |
| BF16, MTP | 207.07 → 206.98 | 207.14 → 206.99 | 2.912 → 2.918 | 0.820 → 0.823 |
| NVFP4, plain | 123.65 → 123.63 | 123.70 → 123.63 | 3.290 → 3.282 | 0.786 → 0.780 |
| NVFP4, MTP | 205.16 → 205.82 | 205.28 → 205.86 | 2.980 → 2.975 | 0.802 → 0.799 |

All [48 fresh processes](../benchmarks/picked-generation-2026-12-27.csv)
matched all output IDs within each workload. Medians use four rounds.
The second rate column excludes round one because the original always
ran first in that round and was slower than on subsequent launches.
This trial does not establish a general decode speedup. Thermal state
was nominal, pressure normal and swap-outs zero. Maximum Metal allocation
was 21.34 GiB and the separately reported peak process footprint was
1.54 GiB or less for every arm.

## Showing the reply schema to the model

On December 27, 2026 we gave each model eight notes. In each note the
two requested values came from the same four choices. Only the schema's
descriptions said which value belonged in `p` and which in `q`. We then
swapped the descriptions and kept the user message, key order, allowed
values and grammar identical. That gives 16 cases, with two related
cases per note. A control put the meanings in the message on four notes
and omitted the descriptions. All 160 replies passed the grammar.

| Model | Where the meanings were | Both fields right, default → shown | Individual fields right | Extra prompt IDs |
| --- | --- | ---: | ---: | ---: |
| Qwen4 35B oQ4 | Schema only | 1 → 16 of 16 | 6 → 32 of 32 | 78–90 |
| Qwen3 0.6B 4-bit | Schema only | 0 → 9 of 16 | 7 → 23 of 32 | 76–88 |
| Qwen4 35B oQ4 | Message | 3 → 4 of 4 | 7 → 8 of 8 | 64–68 |
| Qwen3 0.6B 4-bit | Message | 2 → 0 of 4 | 5 → 3 of 8 | 62–66 |

Keep [`quench_schema_prompt`](server-api.md#structured-replies) opt-in.
It gives the model information the grammar alone cannot convey. It also
costs context. On the train control Qwen3 gave the right two cities
without the schema and repeated the departure city with it. These small
synthetic tasks measure extraction under these prompts. They do not
estimate accuracy on other tasks. Different answer lengths also rule out
a throughput conclusion.

All 40 pairs of omitted and explicit false matched in prompt hash, prompt
length, full output IDs, reply text and finish reason. All 40 pairs of
true and a hand-appended schema matched on the same checks. Streaming
chat, Responses and Messages returned the correct train answer on each
model. Messages predicted 144 input IDs for Qwen4 and 130 for Qwen3,
matching generation. Thermal state was nominal, pressure normal and
swap-outs zero. See the [trial data](../benchmarks/schema-prompt-2026-12-27.csv)
and [procedure](benchmarks.md#checking-field-meanings).

This test follows the [earlier German extraction test](#december-22-2026-replies-held-to-a-json-schema-or-a-tool-call).
[JSONSchemaBench](https://arxiv.org/abs/2501.10868) separates the quality
of generated answers from constraint coverage. A [study of conflicting
schema descriptions](https://arxiv.org/abs/2608.08254) illustrates why
applications should treat descriptions as instructions.

## Compiling large JSON Schemas

The server checks schemas before queueing generation. On December 27, 2026
we repeated the [large input cases](#december-23-2026-damaged-input-for-the-parsers)
with the [acceptance driver](benchmarks.md#timing-schema-compilation).
These are end-to-end CPU test process times. They include launch, JSON
reading and writing, compilation, grammar finalization and the acceptance
checks. They measure neither HTTP latency nor model throughput.

| Input | Median wall ms before → after | Median child CPU ms before → after | Max RSS MiB before → after |
| --- | ---: | ---: | ---: |
| 500 small two-way requests | 11.51 → 11.29 | 10.12 → 9.80 | 4.33 → 4.22 |
| 80,000 empty `anyOf` branches | 745.89 → 41.19 | 742.80 → 39.01 | 56.44 → 57.42 |
| 900 distinct tags | 111.39 → 7.70 | 109.57 → 6.11 | 7.69 → 7.59 |
| 120 × 120 strings | 465.57 → 10.08 | 463.15 → 8.31 | 8.16 → 8.05 |
| 98 × 98 nested objects | 783.78 → 14.65 | 781.04 → 12.97 | 14.19 → 14.19 |
| 200 × 200 numbers, last pair overlaps | 2,999.91 → 22.36 | 2,995.43 → 20.55 | 8.30 → 9.39 |
| 300 × 300 interleaved integers | 15,230.68 → 42.87 | 15,215.43 → 40.42 | 25.02 → 25.03 |

All [44 pairs](../benchmarks/schema-2026-12-27.csv) on the 48 GiB M5 Max
(macOS 27.3) matched byte for byte, including the refusal naming the
overlapping choices. Thermal readings were nominal, pressure normal and
swap-outs zero. The baseline was `eea659b`. The largest `oneOf` took
15.15–15.33 seconds before and 42.40–43.33 ms after. Four pairs give
little evidence for a change on small requests.

**Kept.** Index each rule by its schema, plain argument reader and
outermost flag, reserving it before following references. When all
choices start with the same required tag, distinct keys for every fixed
value prove disjointness in one sort. Otherwise compare pairs as before,
intersecting sorted copies of large enums. Keys group equal numbers and
ignore object member order. Ties still use exact JSON Schema equality.
Ordering nested values by container size alone was slow on equal-sized
objects. Multiple distinguishing properties, repeated keys and deep
values can still require many pairwise checks.

**Separate correctness check.** Optional whitespace used to leave three
waiting parses in addition to the next character. With 1,200 object
tags, the 4,096-parse cap cut off choices 1,024 through 1,199.
A single byte switch for space, LF and CRLF keeps those tags reachable
without raising the cap. The focused regression checks both valid and
invalid whitespace. Wider grammars can still hit the cap. Another
2,600 generated schemas below the cap produced identical acceptances
and refusals on the old and new binaries.

## Five Qwen4 DFlash2 checkpoints

Keep r12. In [88 fresh launches](../benchmarks/qwen4-drafts-2026-12-27.csv)
on December 27, 2026 each challenger matched r12 on only **one** of the
seven non-copy prompts. Each lost on that match. None supplies evidence
for a faster fixed replacement or for training a per-request selector.
For example, Agent took a different path on `sort` at ID 41 (zero-based).
A shorter decode of that different path would mix a change in workload
with a change in speed.

| Draft | Matched non-copy prompt | Matched IDs/s | r12 on same prompt | Copy IDs/s |
| --- | --- | ---: | ---: | ---: |
| Original | prose | 172.11 | 178.60 | 1,001.75 |
| v3 | intervals | 297.25 | 320.63 | 1,015.82 |
| Agent | prose | 170.62 | 178.60 | 1,005.13 |
| OnPolicy | prose | 172.03 | 178.60 | 1,003.96 |
| r12 | all seven | 254.29 | 254.29 | 1,027.82 |

The [trial](benchmarks.md#comparing-qwen4-draft-checkpoints) used
`eea659b` on a 48 GiB M5 Max, macOS 27.3. All five drafts repeated
their own 257 greedy IDs in reverse order of launch. The eight
plain controls agreed with r12 only on `prose` and `copy`. This measures
numerical agreement, not answer quality. All launches had nominal
thermal readings at both ends, normal memory pressure and zero swap-outs.
Peak process memory reached 2.05 GiB and reported Metal allocations
reached 21.36 GiB. They measure different things and can overlap.

Across its 14 non-copy runs r12 accepted 2,520 of 4,198 proposals.
Its 1,064 passes averaged 3.37 decoded IDs and 13.25 ms of decode wall
time each. On `letter` it needed 125 passes for 256 IDs and on `prose`
120. On `copy` it needed ten and 239 of the 256 IDs came from copies.
All five drafts and plain agreed on the entire copy output.
The two repeats check stability on these inputs. They give little
evidence about small timing differences on other requests.

SHA-256 prefixes of the local safetensors files, in shard order for
`Qwen4-35B-A3B-abliterated-oQ4-mtp`, were `d749c002f404`, `9c2b2d23c48f`,
`5c278826f3ca`, `5c9c3f0d81fc`, `ef869eab4b2c`, `80ff66805ed8`,
`1f3217251cd9`. Drafts were r12 `3c67d5be6236`, original `50dd263ecee4`,
v3 `2d323b4646c9`, Agent `c2f9f5cf5147` and OnPolicy `8f0a2e99f477`.

## Qwen4 conversation reuse over HTTP

On December 26, 2026 we replayed six extensions of three private coding
sessions on a 48 GiB M5 Max. Each build had a fresh server per pair,
an unrelated warm-up, a 16-token seed reply and a streamed follow-up
capped at 129 tokens. We rotated build order. The control sent just the
follow-up after warm-up on a fresh `f19b930` server and reused zero IDs.
All 12 input arrays matched across builds. We compared recorded output
IDs and the joined streamed fields separately.

Qwen4-35B-A3B-abliterated-oQ4-mtp used DFlash2 r12, greedy decoding,
BF16 prefill and KV, 131,072 positions, 2,048-row chunks, bulk copies,
[early checkpoints](server-api.md#experimental-early-prefix-checkpoint),
two parking slots, a 1 GiB parking budget and no autotuning or keep-warm.
The first delta excludes the role. HTTP throughput divides all completion
tokens by the sum of times from POST to the stream terminator, including
prompt processing. Post-first throughput omits one token and the time
to the first delta per reply.

| Build | Matches cold | Output IDs | Rows read on follow-ups | Mean first delta | All six replies | HTTP tok/s | Post-first tok/s | Max RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.3.6 (`cc984db`) | 0/6 | 774 | 18,703 | 831 ms | 9.603 s | 80.60 | 166.28 | 9,381 |
| Main (`f19b930`) | 6/6 | 762 | 24,168 | 1,017 ms | 10.849 s | 70.24 | 159.30 | 9,168 |
| Resume compatible chunks (`a66d813`) | 6/6 | 762 | 21,255 | 902 ms | 10.053 s | 75.80 | 162.82 | 8,903 |

| Prompt IDs | Reused on main → new | First delta in ms, tag / main / new | HTTP tok/s, tag / main / new |
| ---: | ---: | ---: | ---: |
| 29,333 | 28,672 → 28,672 | 190 / 279 / 222 | 137.28 / 120.48 / 128.03 |
| 36,484 | 32,768 → 34,429 | 458 / 841 / 510 | 112.83 / 83.29 / 109.62 |
| 42,957 | 36,864 → 36,864 | 1,257 / 1,429 / 1,470 | 68.50 / 61.18 / 60.02 |
| 108,421 | 102,400 → 103,652 | 1,413 / 1,496 / 1,176 | 54.33 / 54.06 / 63.68 |
| 112,162 | 106,496 → 106,496 | 1,217 / 1,435 / 1,410 | 67.57 / 52.80 / 53.71 |
| 116,699 | 114,688 → 114,688 | 450 / 623 / 621 | 95.33 / 84.89 / 85.12 |

**Keep the guarded path.** Two resident prompts already used the full
Q8 reduction. Finishing those chunks on the same path saved 2,913 rows.
The other four went back to complete checkpoints. We skipped unused
checkpoint logits and deferred copies of untouched parked pages. At
29,333 IDs the server reported 0.03 s parking, down from 0.08 s.
Total HTTP throughput rose 7.9% over main and stayed 6.0% below the tag.
All seed replies matched. Main and the new build matched the cold streams
and IDs, including a stop at 117 tokens on the 112,162-ID prompt. The tag
generated 129 there and changed all six replies. This test includes bulk
copies, unlike the earlier stream_cli comparison below.

One run per case gives limited evidence for small timing differences.
Peak RSS covers the whole server process, including the seed. Mean
process CPU time was 9.19 / 9.24 / 9.29 s in table order. Thermal state
was nominal or fair with no observed swap-outs during requests. Paging
still reserves the full host budget. Branch-heavy parking, other models,
devices and coding quality were outside this replay.

### 0.3.6 against 0.4.0

**Follow-ups are no slower in 0.4.0.** The replay above left them 6% behind
0.3.6. On December 27, 2026 we compared the released 0.3.6 with
`2f6a667` (0.4.0) after the later Qwen4 changes, on the same Mac and with
the same settings. The earlier private sessions were not kept, so these
prompts are Quench's own source files at that commit. Three sessions of
about 24,000, 45,000 and 101,000 IDs each got a 16-token first reply and
two follow-ups of 129 tokens, the second with one more file. Each build
ran four times in a fresh server, in the order 0.3.6, 0.4.0, 0.4.0, 0.3.6
and again. Medians, 0.3.6 / 0.4.0:

| Prompt IDs | Reused | First delta in ms | Whole reply in ms |
| ---: | ---: | ---: | ---: |
| 23,908 | 23,854 / 22,528 | 268 / 324 | 937 / 1,146 |
| 24,648 | 23,908 / 23,908 | 418 / 252 | 1,194 / 945 |
| 45,152 | 45,104 / 45,056 | 93 / 77 | 859 / 747 |
| 45,666 | 45,152 / 45,056 | 206 / 195 | 608 / 725 |
| 101,373 | 101,326 / 100,352 | 112 / 287 | 929 / 1,015 |
| 106,785 | 101,373 / 101,373 | 1,611 / 1,460 | 2,570 / 2,188 |

Over the six follow-ups, 0.3.6 wrote 103.6 to 114.6 tokens/s over HTTP
(median 108.5) and 0.4.0 wrote 112.2 to 118.6 (median 113.1). 0.4.0 was
faster in three of the four neighbouring pairs and 0.7% slower in the
last. The lead is within the spread between runs, so this shows no
slowdown and does not establish a gain. Where 0.4.0 goes back to a complete
chunk, the first token came up to 0.18 s later.

All six replies differ between the builds, so their decode speeds are for
different text. Each build repeated its own replies exactly in all four
runs. We did not compare them with uninterrupted runs this time. After the
first run the Mac was warm (thermal pressure level 1 or 2). macOS swapped
out pages in three runs, two of them on 0.3.6. [Every
request](../benchmarks/qwen4-followups-2026-12-27.csv).

## Qwen4 greedy checkpoint boundaries and narrow hyper-connections

On December 26, 2026 we replayed three private coding sessions on the
48 GiB M5 Max against `4c1079e`. The 48 input hashes matched the earlier
profile. Both builds used Qwen4-35B-A3B-abliterated-oQ4-mtp, DFlash2 r12,
BF16 prompt projections and KV, and 2,048-row chunks. Comparisons below
use every generated ID. They do not measure coding task success.

### Verification

In `hc_window_up8_mix_fast` each lane can read the SIMD sum. For three
and four rows we let one lane per row and column handle the gate,
normalized input and final store. This preserves the four-stream sum
order. Over 16 alternating pairs of 64 dispatches after warmup, median
paired GPU time fell 18.4% and 29.1% respectively. All 917,504 BF16
output words matched. A separate change to the down and injection kernel
saved 1.7% and 2.1%. We dropped it because its mean saving was below 2%.

With only the up and mix change in the shaders, two counterbalanced
passes on 8,185–8,197 input IDs generated 193 IDs each with
`quench-generate --no-autotune --copy-drafts 8 --copy-limit 7 --bulk-copy`.
All six pairs matched. Across fresh processes the 192 subsequent IDs per
run went from 195.27 to 198.08 tokens/s over decode wall time. Mean
decode GPU time went from 925.5 to 911.5 ms. Five pairs improved, one
regressed by 2.3%. This is a small observed gain on these inputs.
Mean peak process footprint stayed near 2,229 MiB and Metal allocations
near 21,988 MiB. Thermal state was nominal with zero swap-outs.

As a separate control, forcing `QUENCH_QWEN4_VERIFY=rows` while
retaining bulk copies matched two of the three earlier plain greedy
outputs at 151.2 tokens/s pooled. The third prompt had used 108 copy
proposals in eight blocks on stock, beyond the ordinary seven per block.
[Bulk copies](copy-drafts.md#bulk-copies-with-dflash2) use prefill even
with row verification. This control does not isolate the cause of the
remaining difference. We kept the existing verifier and bulk-copy policy.

### Reusing a conversation

The [early checkpoint](server-api.md#experimental-early-prefix-checkpoint)
test used `stream_cli` with two parking slots and a 1 GiB budget. Each
fresh process generated 16 IDs for a seed prompt and 129 for its
extension. A cold control disabled reuse. Times below
start at prefill and end at the first ID. They exclude model setup,
parking and reset.

| Prompt IDs | Reused before | Reused after | Warm before (s) | Warm after (s) | Cold after (s) | Matched cold before | Matched cold after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 36484 | 34429 | 32768 | 0.471 | 0.911 | 7.779 | no | yes |
| 29333 | 29297 | 28672 | 0.076 | 0.266 | 6.175 | yes | yes |
| 42957 | 37783 | 36864 | 1.388 | 1.504 | 9.717 | no | yes |
| 108421 | 103652 | 102400 | 1.448 | 1.680 | 25.828 | no | yes |
| 112162 | 107217 | 106496 | 1.313 | 1.524 | 27.713 | no | yes |
| 116699 | 114975 | 114688 | 0.472 | 0.689 | 28.563 | no | yes |

All six new warm runs matched their uninterrupted cold runs and the
archived cold outputs. On stock, only one of six matched. Recomputing
the three shorter prompts from scratch with a split at the old snapshot
and the same subsequent 8,192 boundaries reproduced **all three** stock
warm outputs. The split alone explains those differences. The new path
replays more rows to keep the cold chunk boundaries. This costs latency
on a warm turn. Pooled warm generation went from 192.2 to 188.7
tokens/s at 29–43K and 147.8 to 140.7 at 108–117K. Five continuations
changed, so these rates include different generated work. Mean peak
process footprint on those warm turns went from 3,713 to 3,738 MiB
and from 5,842 to 5,775 MiB respectively.

To bound the GPU window, we used the prior cold reference for stock
at 108,421 and 116,699 IDs. All stock warm outputs matched the earlier run.
Thermal endpoints were nominal or fair and swap-outs were zero.

## December 26, 2026: Unicode lookup and chat segment reuse

The build now packs Unicode classes into 139 distinct 256-byte pages and a
4,352-entry 16-bit index (44,288 bytes total). The server can also [reuse IDs
of unchanged segments](server.md#tokenized-chat-segments). Both changes run
on the CPU.

On an M5 Max with macOS 27.3, three private coding conversations were rendered
as Qwen4 chat with the 35B-A3B oQ4 MTP tokenizer. Tool calls and results were
assistant and user text. Each size used the first 90% of the characters as
the previous request. Nine more pairs ended at successive user or tool-result
boundaries. Each row shows the median of per-case medians in milliseconds
for encoding the growing prompt with `qc_render_segments`, including ID
assembly and cache maintenance. No template rendering, model inference or
file I/O was timed.

| Approximate IDs | Stock (6266e15) | Table only | Table and cache |
| --- | ---: | ---: | ---: |
| 1,024 | 0.025 | 0.020 | 0.013 |
| 8,192 | 0.191 | 0.150 | 0.066 |
| 32,768 | 0.807 | 0.651 | 0.094 |
| 66,560 | 1.788 | 1.460 | 0.202 |
| 131,072 | 3.618 | 2.917 | 0.371 |
| Nine follow-ups | 2.269 | 1.823 | 0.083 |

The follow-ups reused a median 95.6% of IDs. At 131,072 IDs, empty-cache time
went from 3.758 to 3.219 ms and peak process RSS from 16.49 to 18.01 MiB,
including both input frames. The cache retained about 1 MiB of heap there.
Swap in use fell by 16 MiB over the run. macOS reported no thermal warnings
at either endpoint.

Twelve rounds rotated and reversed the three fresh processes per pair.
Each process averaged 2 to 50 cycles depending on input size. All 864 trials
matched the stock chat CLI byte for byte on the initial target, previous
request, growing target and exact repeat. These are tokenizer timings only.

## December 26, 2026: growing conversation memory on NemoChonk

**In use.** [NemoChonk](nemochonk.md#memory) backs the target's keys, values and index keys in steps. On the 48 GiB M5 Max (macOS 27.3), [436a29b](https://github.com/DeeStiz/quench/commit/436a29b822691063e36b1d811413697aa2ff2270) ran the [Nano IQ2_S GGUF](nemochonk.md#gguf-files) with BF16 KV, 131,072 positions, 2,048-row chunks, copied drafts and one parked chat. `tests/growing_kv_gpu.py "$MODEL" --nemo` used two fresh processes, first with `QUENCH_GROWING_KV=off`, then the default. Metal allocation includes the model.

| Request | Positions backed by default | All at open | Growing | Saved |
| --- | ---: | ---: | ---: | ---: |
| 300 IDs while a turn was paused | 16,384 | 31.95 GiB | 30.96 GiB | 1,008 MiB |
| Restore a 16,400-ID prompt | 32,768 | 31.95 GiB | 31.10 GiB | 864 MiB |
| Restore a 32,800-ID prompt | 65,536 | 31.95 GiB | 31.38 GiB | 576 MiB |

All ten requests matched on output IDs, final BF16 logits, reused lengths and draft counts. The first crossed 16,384 while decoding. Pausing it, serving a short request and resuming gave the uninterrupted reply. Switching away from the 32,800-ID prompt returned the allocation to 30.96 GiB. Restoring that prompt grew the buffers again in 77 ms. This was one pair with swap activity, so it establishes no speed change.

At 65,536 positions, `tests/nemochonk_gguf_stream_test.py "$MODEL" --capacity 65536` matched plain decoding on greedy and seeded outputs and final logits. It covered MTP depths 1 and 2 with resident experts, plain and depth 3 with an 8 GiB expert pool, and pause and resume. Both tests ran in one exclusive window.

## Native LastKV 8B

**Experimental.** The [fixed-token runner](lastkv.md) uses the checkpoint and MPS reference pinned below. On macOS 27.3 BF16 matched all ten greedy IDs in each of eight cases. The same was true for a second pass over the 4,096-token prompt in pieces of up to 511 rows. The maximum absolute first-step logit difference over the full vocabulary was 0.375. Q4 matched the first ID on all eight and all ten IDs on two, with a maximum logit difference of 7.25. The first ID was often just a space.

Both formats returned 583172 after 1,023, 1,024, 1,025, 2,049 and 4,096 tokens. Both completed a clamp expression, multiplied 17 by 23 and chose the updated tank number 718. These short completions and a single repeated lookup are too narrow to qualify general assistance.

Q4 used fresh processes, 1,024-row prefill, BF16 KV and greedy decoding. Prefill starts after model open and ends with the first ID available. Decode times the next nine IDs after dumping the first logits. One completed trial per length.

| Prompt IDs | Prefill, seconds | Decode, IDs/s | Retrieved |
| ---: | ---: | ---: | --- |
| 65,536 | 54.51 | 16.90 | 583172 |
| 131,072 | 188.41 | 9.41 | 583172 |
| 262,134 | 651.61 | 4.94 | 179157 (wrong) |

**The 256K lookup failed.** After two timeouts, a dedicated 15-minute window allowed the same prompt to finish with ten positions reserved for generation. Q4 returned Tank 8451’s number at token offset 262,022. The requested Kestrel Reef number 583172 was at offset 26. Each appeared once. The completed run used 6.56 GiB of Metal allocations after prefill with no thermal warning or new swapouts. No BF16 or reference run at this length establishes whether the miss came from quantization, the native implementation or the checkpoint.

A separate measurement holds the input at 1,024 tokens and changes reserved capacity. Metal allocation after prefill includes weights, the two-chunk rings, shared history, the temporary attention view and scratch. The BF16 checkpoint has 16,060,539,904 tensor bytes and its affine copy has 4,517,422,080. Process RSS misses much of the mapped data.

| Capacity | BF16, GiB | Q4, GiB |
| ---: | ---: | ---: |
| 65,536 | 15.81 | 5.06 |
| 131,072 | 16.31 | 5.56 |
| 262,144 | 17.31 | 6.56 |

### LastKV 8B reference on the same Mac

The [256K base checkpoint](https://huggingface.co/ZefanCai/LastKV-LLM-8B-Base/tree/735c923431bfc6da880ea4fddc0049675d020e85) ran separately in the [authors' implementation](https://github.com/Zefan-Cai/LastKV/tree/cbc0bf67448540050bbf48fada0d87b25bc0ad9c/llm) with PyTorch 2.16.0, MPS, BF16, SDPA and Transformers 4.57.6. It needs its own adapter. Every 1,024 tokens, it feeds the last layer's history into earlier layers and blends the previous chunk with learned parameters. Existing NemoChonk weights expect each layer's own history.

One greedy completion at each length retrieved the six-digit inventory number for Kestrel Reef near the beginning of a list of tank records. At 4,096 tokens, splitting the input after positions 1,023, 1,025, 2,047 and 2,049 produced the same ten output IDs. The largest absolute difference between next-token logits after prefill was 0.5.

| Prompt tokens | LastKV after prefill | Same shape with per-layer KV, calculated | Prefill | Decode, IDs/s |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 128 MiB | 128 MiB | 0.48 s | 22.6 |
| 4,096 | 144 MiB | 512 MiB | 2.37 s | 22.4 |
| 16,384 | 192 MiB | 2,048 MiB | 10.26 s | 15.8 |
| 32,768 | 256 MiB | 4,096 MiB | 26.39 s | 11.4 |

LastKV counts distinct tensor storage in the cache at chunk boundaries. The comparison counts 32 layers × 8 KV heads × 128 channels × two BF16 tensors per position. Both exclude weights and temporary memory. Loading took 6.35 s. Prefill covers the synchronized forward pass with input IDs on the GPU. Decode times just nine more IDs after the first. No swapouts during this reference run. These are single observations in PyTorch. The memory warrants a native experiment, but this one lookup leaves broader retrieval quality, chat, tool use and contexts beyond 32K untested.

## Qwen4 parallel expert down in default MTP

The [three-row trial](benchmarks.md#measuring-the-parallel-qwen4-expert-projection)
raised non-copy throughput by **0.66%** on December 28, 2026. The
48 GiB M5 Max on macOS 27.3 ran `Qwen4-35B-A3B-abliterated-oQ4-mtp`
from `d503542510f8` with automatic depth-two MTP, BF16 KV and prefill,
greedy decoding, 2,048-ID chunks and no autotune.

In a separate 49-ID trace, 24 of 25 verification passes used three
rows. Each dispatched `moe_routed_down_parallel` once per layer. It
accounted for 0.936 ms of 11.36 ms per three-row pass on stock. With
overlap off and dispatches serialized, the trial brought that to
0.873 ms of 11.45 ms. Use the ordinary generator for throughput.

Each threadgroup projects two columns for eight experts. The trial
keeps the first expert’s weighted pair in registers and reads seven
pairs from threadgroup memory. One lane adds the pairs in BF16 in
rank order, then adds the shared output. This changes only the
three-row affine Q4 kernel on the [parallel route](optimization-policy.md#automatic-qwen4-selection).
The MTP head, other widths, ordinary serial path and packed expert
kernels keep their dispatches.

| [40-layer replays](../benchmarks/qwen4-parallel-down-kernels-2026-12-28.csv) | First three prompts | Held-out three |
| --- | ---: | ---: |
| Keep the first pair | 6.54% saved, 180/180 wins | 7.39% saved, 120/120 wins |
| Store all eight pairs | 5.71% saved, 180/180 wins | 6.49% saved, 119/120 wins |
| Switch rows every 16 groups | 3.35% slower, 0/180 wins | 3.08% slower, 2/120 wins |

All 28 variants matched the captured BF16 outputs and preserved the
guards. The winner also saved 8.66%, 6.69% and 2.98% on synthetic
rows with identical, mixed and disjoint expert sets. In the six real
captures, 1,976 of 5,760 selections repeated an expert from an earlier
row. Only 523 of those repeated at the same rank.

| [Generator](../benchmarks/qwen4-parallel-down-2026-12-28.csv) | Stock IDs/s | Trial IDs/s | Rate change | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Coding | 240.68 | 242.07 | +0.58% | 16/18 |
| Reasoning | 221.32 | 222.94 | +0.73% | 11/12 |
| Prose | 189.83 | 191.13 | +0.69% | 10/12 |
| Non-copy | 218.50 | 219.93 | +0.66% | 37/42 |
| Copy | 492.06 | 492.62 | +0.11% | 2/4 |

The median non-copy pair gained 0.66%. Running stock first gave
+0.69% throughput and 0.59% less GPU time. Running the trial first
gave +0.63% and 0.68% less GPU time. Omitting any one prompt left a
0.58–0.71% gain. The middle 95% of all 823,543 resamples of seven
whole prompts with replacement spanned +0.45% to +0.87%. This measures
sensitivity to the prompt mix on one Mac.

For 192 IDs after the first, mean non-copy decode fell from 878.7 to
873.0 ms and GPU time from 831.9 to 826.6 ms. Mean process time was
1,589 and 1,575 ms, including 510 and 501 ms for setup and 65 and
64 ms to first ID after setup. CPU time was 697 and 690 ms. Peak
process memory was 643 MB on both. Metal allocations peaked at
21,934 MB on both. These counters overlap. All 100 launches, including
eight primers, had nominal thermal state, normal memory pressure and
no swap-outs.

All 8,878 paired IDs and draft counters matched. So did 308 IDs
from separate MTP, plain and DFlash2 r12 checks. Across the [HTTP
checks](../benchmarks/qwen4-parallel-down-http-2026-12-28.csv) both
builds returned the same 8,150 IDs. The CLI edit, duration sum, tool
chain and four-turn ring repair starting at 32,732 tokens passed.
Both gave the wrong JSON shapes on two tasks. Both streamed the
correct queue fix and spent all 1,200 tokens on reasoning for the
follow-up, returning no test code.

The Mac reached fair thermal state during the final streamed coding
checks. A separate repeat at nominal temperature, with the build order
reversed, matched all 5,397 coding IDs again. A final checksum step
missed two relative paths after the repeat. All 18 pinned inputs
matched when checked offline. Both HTTP runs count only for parity.

## Qwen4 experts at one and two rows

**Keep the current expert kernels.** In the [projection trial](#qwen4-projections-at-three-and-four-rows),
pairing two expert products saved 8.34% at one row and 5.66% at two
in a four-layer rotation. Each won 12 of 12 rounds. We repeated this
on the same M5 Max and 35B oQ4 checkpoint with all 40 layers and
[nine schedules](benchmarks.md#measuring-qwen4-experts-at-one-and-two-rows).
All matched the reference bits and preserved the guards. None passed
the speed criteria for both widths.

| Two ranks, 128 threads | Median GPU time saved | Wins |
| --- | ---: | ---: |
| One row, three inputs | 7.65% | 60/60 |
| Two rows, same experts in different orders | 9.65% | 20/20 |
| Two rows, some shared experts | 8.00% | 20/20 |
| Two rows, disjoint experts | −0.44% | 4/20 |
| Two rows, pooled | 8.00% | 44/60 |

This was the fastest [isolated kernel](../benchmarks/qwen4-small-experts-kernels-2026-12-28.csv)
by mean time saved across widths. We ran it on six non-copy prompts
to measure the effect on a full decode. The trial changed only the
ordinary fused Q4 down projection at one and two rows.

| 24 warm pairs per mode | Stock IDs/s | Trial IDs/s | Rate change | GPU time saved | Stock first | Trial first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 130.11 | 130.28 | +0.13% | +0.14% | +0.18% | +0.08% |
| Default MTP | 223.41 | 223.25 | −0.07% | −0.15% | +0.02% | −0.16% |

The last two columns give the rate change by launch order. In isolation,
the one-row kernel saved 0.035 ms across 40 layers. For scale, stock
plain decoding took 7.69 ms per ID. The measured saving in plain decode
was 0.010 ms per ID, or 1.93 ms per 192 decoded IDs. The trial won 15 of
24 pairs and three of six prompts after pooling each prompt's four pairs.

Default depth-two MTP was a control. The
[qualified route](optimization-policy.md#automatic-qwen4-selection)
used `moe_routed_down_parallel` in both builds, including at one and
two rows. All 911 lines of the separate MTP graph dumps matched.
Only the isolated tests measured the new two-row kernel directly.

All [108 launches](../benchmarks/qwen4-small-experts-2026-12-28.csv)
had nominal thermal endpoints, normal memory pressure and no swap-outs.
Mean process CPU time was 707 and 706 ms for stock and trial in plain
decode and 691 and 697 ms with MTP. Peak process memory stayed below
643 MB. Metal allocations peaked at 21,382 MB in plain decode and
21,934 MB with MTP, identical within pairs.

All 9,264 timed output IDs and the draft counters matched. So did
258 IDs in separate graph checks. Both modes gave the same 193 IDs
on each prompt. The [DFlash2 replay](../benchmarks/qwen4-small-experts-http-2026-12-28.csv)
reproduced all 8,027 HTTP IDs from the first window, including the same
two JSON failures. The total of 17,549 IDs per build counts repeats.

## Qwen4 projections at three and four rows

**Keep the current kernels at these widths.** On December 28, 2026, the
48 GiB M5 Max on macOS 27.3 ran `Qwen4-35B-A3B-abliterated-oQ4-mtp`
at `f1515cad5486` with DFlash2 r12, up to eight verification rows, BF16
KV and prefill, 2,048-ID chunks and no autotune. Q8 and Q4 here
describe the weights. We used
the [router settings](#routing-trial-inputs) and screened seven changes
on the [original mapped weights](benchmarks.md#measuring-narrow-qwen4-projections).

| Median paired GPU time saved | 3 rows | Wins / 20 | 4 rows | Wins / 20 |
| --- | ---: | ---: | ---: | ---: |
| Combine three Q8 dispatches | −0.27% | 5 | −0.31% | 3 |
| Decode Q8 bytes with FP16 | +0.39% | 15 | +0.49% | 18 |
| Unroll two Q8 input steps | −0.15% | 8 | −0.20% | 7 |
| Accumulate Q4 gate and up together | −0.10% | 6 | −0.06% | 7 |
| Two columns per SIMD group for Q4 gate and up | −5.57% | 1 | −4.40% | 1 |
| Pair Q4 down products by expert rank | +2.75% | 20 | +1.42% | 20 |
| Two columns per SIMD group for Q4 down | −4.95% | 1 | −4.14% | 1 |

The [kernel measurements](../benchmarks/qwen4-projections-kernels-2026-12-28.csv)
matched all 13,502,080 reference BF16 values and preserved the output
guards. The combined dispatch handled Z and the two DeltaNet gates, or
K, V and the attention index. It cut the number of Q8 dispatches per
40 layers from 200 to 120. The byte unpack kept FP32 accumulation and
saved 0.42% and 0.53% in DeltaNet, 0.46% and 0.63% in dense attention
and 0.71% and 0.54% with the full sparse index. Neither it nor the
ordered pairs of down products cleared 2% at both widths.

### Warm decode and verification

We ran the best Q8 and Q4 candidates separately to see how those
savings carried through. The [fresh processes](../benchmarks/qwen4-projections-2026-12-28.csv)
all matched the output IDs and draft counters with nominal thermal
endpoints, normal memory pressure and no swap-outs.

| Build | Coding | Reasoning | Prose | Copy | Non-copy | Verify 3, ms | Verify 4, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 322.55 | 324.59 | 177.22 | 1,065.43 | 261.70 | 8.900 | 9.570 |
| Q8 bytes | 323.34 | 325.55 | 176.83 | 1,066.01 | 261.86 | 8.918 | 9.581 |
| Q4 rank pairs | 325.34 | 327.45 | 176.70 | 1,065.68 | 262.69 | 8.892 | 9.561 |

Rates are IDs/s, pooling 256 decoded IDs per run. The last columns use
196 three-row and 186 four-row blocks per build in separate prose
profiles. The Q4 change won 12 of 14 non-copy pairs and saved 0.33%
of GPU time. Its throughput rose 1.08% when stock ran earlier and fell
0.32% when the candidate ran earlier. The first round lost 0.02% and
its reverse gained 0.78%. For stock, Q8 bytes and Q4 rank pairs,
mean process CPU time was 764, 747 and 743 ms. On non-copy runs
all three stayed below 1,216 MB of process memory and peaked at
21,972 MB of Metal allocations. These counters overlap.

Priming a prompt mattered more. On the seven non-copy prompts,
we compared the first stock launch to the mean of its two warmed repeats.
The median extra decode time was 59.7 ms. The median GPU difference
was −0.11 ms. Median major faults fell from 11,207 to 5 per process.
These are whole-process counters. They do not isolate PLE reads.

Each build matched the 4,112 timed IDs, 1,028 profile IDs and a
129-ID MTP control. Stock and rank pairs also matched all 8,027 IDs
in [two HTTP suites](../benchmarks/qwen4-projections-http-2026-12-28.csv).
The CLI edit, duration sum, lookup and ring repair passed. Both builds
returned the wrong JSON shapes on the generator trace and filter/sort.
All four streamed answers were byte-identical to the
[previously graded code](#coding-and-tool-checks), including the same
mistaken cache test at expiry. The edit started at 1,996 tokens and
crossed the sparse-index boundary. The tool repair began at 32,732
tokens. The streamed coding runs reached fair thermal state. Use these
single server runs for correctness only.

## Narrow Qwen4 DeltaNet verification

**Keep the rolling convolution and the existing deferred scan.**
On December 28, 2026, running the convolution rows in parallel saved
about 0.03 ms across the 30 DeltaNet layers in isolation. Over 27
[paired non-copy runs](../benchmarks/qwen4-delta-2026-12-28.csv),
stock decoded 235.21 IDs/s and parallel decoded 234.97. Parallel won
10 of 13 pairs when it ran second (+1.02% pooled) and 2 of 14 when
it ran first (−1.16%). The second launch won 22 of the 27 pairs.

| Warm decode | Pairs | Stock IDs/s | Parallel IDs/s | Parallel wins |
| --- | ---: | ---: | ---: | ---: |
| Coding | 12 | 293.87 | 292.84 | 5 |
| Reasoning | 7 | 292.81 | 288.83 | 2 |
| Prose | 8 | 159.84 | 160.98 | 5 |
| Repeated text | 4 | 965.12 | 965.64 | 2 |

The 48 GiB M5 Max ran macOS 27.3. Both builds used `2e70632f2766`,
`Qwen4-35B-A3B-abliterated-oQ4-mtp`, DFlash2 r12 capped at eight
rows, BF16 KV and prefill, and the [router settings](#routing-trial-inputs).
Only fast deferred verification at three and four rows used the new
grid. We warmed each prompt once, alternated fresh processes and
reversed launch order for each repeat. Rates pool 256 IDs per run
over decode wall seconds after the first ID. The time guard stopped
the last launch after a cooling delay. Exclude its unmatched stock
run on the cube proof, marked `paired=0`. The first two complete
rounds gave 238.93 and 237.96 non-copy IDs/s. Keeping only pairs
with a reverse-order repeat on the same prompt left 26 non-copy
pairs at 232.55 and 232.58 IDs/s.

Across those 27 pairs, stock and parallel averaged 1,088.38 and
1,089.50 ms of decode wall time, including 1,035.56 and 1,036.54 ms
on the GPU. Whole-process CPU time averaged 841.23 and 831.59 ms.
Peak process memory stayed below 1,217 MB. Metal allocated 21,910 to
21,972 MB depending on the prompt, identical within each pair.
The counters overlap. All 79 DFlash2 generator launches had
nominal thermal endpoints, normal memory pressure and no swap-outs.

### Kernel and pass timings

The [isolated trials](../benchmarks/qwen4-delta-kernels-2026-12-28.csv)
compared a SIMD group per head and row (`rows`) with a group per head,
and two or four value channels per SIMD group (`pair` and `quad`)
with one in the deferred scan. Each candidate matched the reference
outputs and states byte for byte. Only convolution cleared the
[screening criteria](benchmarks.md#measuring-narrow-deltanet-kernels)
at both widths.

| Median paired GPU time saved | Three rows | Wins / 20 | Four rows | Wins / 20 |
| --- | ---: | ---: | ---: | ---: |
| Parallel convolution | 32.96% | 20 | 39.11% | 19 |
| Two value channels | 1.94% | 14 | −3.38% | 6 |
| Four value channels | 2.49% | 12 | 3.69% | 15 |

In four separate prose profiles per build, mean verification GPU time
fell from 9.990 to 9.822 ms for 196 three-row blocks and from 10.643
to 10.532 ms for 186 four-row blocks. The advantage did not hold
across both launch orders in ordinary decoding. All 7,967 paired
warm IDs and 1,028 profiled IDs matched, as did the draft counts.
Default depth-two MTP also matched on 129 reasoning IDs.

### Coding and tool checks

The [HTTP runs](../benchmarks/qwen4-delta-http-2026-12-28.csv) matched
all 2,790 output IDs across 11 turns. Both builds passed the CLI edit,
duration sum, tool lookup and ring repair with 8,256 index checks.
Both returned the wrong JSON shapes for the generator trace and
filter/sort tasks. A separate run of [the coding requests](../tools/coding_bench.py)
matched all 5,237 IDs. The queue fix exactly restored the reference
function and the generated test caught the planted reversal. The
cache matched 10,000 operations against a reference, but one of its
11 generated tests expected a hit at the expiration time.

Each suite used one fresh server per build. Coding ran parallel first
and reached fair thermal state. Its thermal and peak memory columns
cover the entire suite. Treat HTTP times as single observations.

## Qwen4 cold embedding reads

**Tell macOS the embedding reads are random and request the pending
token's pages while DFlash2 drafts.** On December 28, 2026, this raised
decode throughput from 229.45 to 243.23 IDs/s (+6.01%) over seven
non-copy prompts with cold per-layer embedding (PLE) tables. All 14
pairs got faster, including every pair in reverse order. The first
round went from 229.46 to 243.22 IDs/s and the reverse round from
229.44 to 243.24. The [earlier first-run gap](#narrow-qwen4-projection-arithmetic)
led to this test.

The target hashes a token and its preceding two IDs into 16 rows.
On the oQ4 pack a row needs three small reads. Nearby pages usually
belong to unrelated tokens. `random` applies `MADV_RANDOM` once to
each new gather mapping. `ahead` adds `F_RDADVISEV` for the known
token while the draft runs. The verification still plans and reads
the whole block. A failed hint does not change the input.

| Cold PLE | Coding | Reasoning | Prose | Non-copy | Copy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 283.25 | 283.31 | 155.55 | 229.45 | 1,055.24 |
| Random | 289.88 | 285.82 | 160.88 | 235.07 | 1,052.68 |
| Ahead | 298.37 | 301.05 | 165.55 | 243.23 | 1,066.53 |

Each rate pools 256 decode IDs per process over decode wall time,
excluding the first ID. The next table averages 14 non-copy processes
per build. Times are ms. Reads are MiB charged to the process during
decode. Wait measures time blocked on PLE after other host work. The
GPU column covers decode. CPU and elapsed cover the whole process.

| Cold PLE | Reads | Wait | Commit to GPU start | GPU | Decode | First ID | CPU | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 561.00 | 118.10 | 32.42 | 935.22 | 1,115.71 | 86.05 | 1,155.20 | 1,879.04 |
| Random | 215.72 | 100.05 | 24.50 | 935.44 | 1,089.02 | 81.93 | 995.86 | 1,845.07 |
| Ahead | 215.72 | 74.29 | 18.02 | 930.91 | 1,052.49 | 80.58 | 950.67 | 1,813.42 |

The 63.22 ms reduction in decode wall time included 43.81 ms less
PLE wait and 14.40 ms less time from commit to GPU start. Graph build
and patch together took 5.12 ms on stock and 5.26 ms with both hints.
Peak process memory stayed within 1 MB of 1,216 MB and Metal allocation
was 21,972 MB throughout the cold non-copy set. The two counters overlap.

**Cached rows.** After a primer for each prompt, non-copy throughput
was 256.50, 257.86 and 257.41 IDs/s for stock, random and ahead.
Ahead won seven of 13 pairs (+0.36% pooled). Treat that as a tie.
The module primer ran before the cold series. The other primers ran
immediately before each prompt's warm comparisons. Exclude all three
runs for module round one from timing because one ended at fair thermal
state. The remaining 45 warm runs and all 48 cold runs had nominal
thermal endpoints, normal memory pressure and no swap-outs.
Each build matched all 8,224 generated IDs across both series, including
the excluded round, and every draft and verification count.

[HTTP checks](../benchmarks/qwen4-ple-http-2026-12-28.csv) ran six
tasks on one fresh server per build, in stock, random, ahead order.
All three matched the same 2,790 completion IDs across 11 turns.
The CLI edit, duration addition, three-turn tool lookup and four-turn
ring repair passed, including the 8,256 index checks after the edit.
All three returned the wrong JSON shape on the generator trace and
filter/sort problems. Total request time was 14.43, 14.38 and 14.62 s
respectively. One ordered run with shared file caches checks parity
but cannot establish a server speedup.

### Measuring cold PLE rows

The [generator data](../benchmarks/qwen4-ple-2026-12-28.csv) compare
`857a0ed5664c` and the two changes above on the 48 GiB M5 Max with
macOS 27.3. Use Qwen4-35B-A3B-abliterated-oQ4-mtp, DFlash2 r12 capped
at eight rows and the [router prompts and settings](#routing-trial-inputs).
Rotate the first build by prompt, then reverse all three builds for
the second round. Compare every ID, draft count and verification count.

For each cold process, make private APFS clones (`clonefile`) of the
safetensors shards, index and config in a new directory. In a diagnostic
build of [the engine](../src/engine.c), pass this directory only to
`qd_ple_tables_read` when opening Qwen4. Keep the original paths for
all other weights. This isolates file-cache entries without evicting
the rest of the model. It does not simulate a cold model load. Sample
`proc_pid_rusage`'s `ri_diskio_bytesread` before prefill, after the
first ID and after decode, and take differences of the eight
`qd_decoder_phase_seconds` counters over decode. The phases can overlap.
Remove each clone after the child exits. Warm runs use the ordinary
generator and the original files throughout.

## Narrow Qwen4 projection arithmetic

**Keep the stock kernel.** On December 28, 2026, two changes to
`affine_vector_n_rows` saved at most 0.028 ms per verification pass
on the M5 Max. Both targeted eight-bit **weights** at three and four
rows with two outputs per SIMD group. KV and prefill stayed BF16.
`bytes` unpacked each word as an `uchar4` instead of shifting and
masking. `pair` unpacked both outputs up front and accumulated them
together in a `float2`, one input row at a time.

[Generator runs](../benchmarks/qwen4-narrow-2026-12-28.csv) used
`c6cbbebe05fe`, Qwen4-35B-A3B-abliterated-oQ4-mtp and DFlash2 r12.
We kept the [routing trial settings](#routing-trial-inputs), including
the eight-row cap, and changed only the Metal library between runs.
The [narrow driver](benchmarks.md#narrow-qwen4-verification) rotated
stock, bytes and pair across eight prompts, reversing the order for
each repeat. Each candidate passed 132 kernel checks and matched all
4,112 timed and 1,028 profiled output IDs, verification counts and
copy counts. All 60 processes had nominal thermal endpoints, normal
memory pressure and no swap-outs.

| Kernel | Coding | Reasoning | Prose | Copy | Non-copy | Round 1 non-copy | Reverse non-copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 315.42 | 318.19 | 172.63 | 1,062.42 | 255.64 | 249.91 | 261.64 |
| Bytes | 317.47 | 321.15 | 176.99 | 1,057.16 | 259.48 | 256.62 | 262.40 |
| Pair | 317.73 | 324.25 | 173.14 | 1,068.76 | 257.72 | 253.95 | 261.61 |

Rates pool 256 IDs per eligible run over decode wall seconds. On all
seven non-copy prompts the first process took 48–131 ms longer to
decode than its own repeat. Its GPU time differed by at most 6.2 ms.
Stock went first three times, each candidate twice. The apparent 1.50%
lead for bytes fell to 0.29% in reverse order. For the next trial,
warm each prompt separately and report first runs apart from repeats.

| Kernel | Verify GPU 3 (ms) | Verify GPU 4 (ms) | Non-copy GPU (s) | Non-copy wall (s) | Process CPU (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 8.925 | 9.593 | 13.023 | 14.020 | 11.223 |
| Bytes | 8.906 | 9.566 | 12.999 | 13.812 | 10.735 |
| Pair | 8.914 | 9.574 | 13.000 | 13.907 | 10.867 |

The first two columns divide summed verification GPU milliseconds by
196 three-row and 186 four-row blocks per kernel in separate prose
profiles. The last three sum the 14 ordinary non-copy runs per kernel.
GPU and wall cover decode. CPU covers the whole process. Each kernel
peaked at 1.216 GB process memory and 21.972 GB Metal allocation in
those runs, rounded to decimal GB. These figures overlap.

[HTTP runs](../benchmarks/qwen4-narrow-http-2026-12-28.csv) used
six fresh servers in stock, bytes, pair, pair, bytes, stock order.
Each served the [coding](../tools/coding_bench.py) edit and fix prompts
and the [router](../tools/router_bench.py) letter with greedy decoding,
low reasoning effort, seed 117 and a 4,096-ID limit. All six sets
stopped naturally and matched all 3,451 output IDs per set. Request
seconds include the full response and exclude server startup. Thermal
state rose from nominal to fair during server four and stayed fair at
the remaining endpoints. Use these runs for parity only.

## Narrow Qwen4 verification schedules

**Keep the current schedule.** On December 26, 2026, running routed
expert projections in parallel and using four SIMD groups together
reached 254.95 tokens/s on seven non-copy prompts, up 1.36% from stock.
The gain was 2.70% in the first round and 0.02% in reverse order.
Stock coding throughput itself moved from 292.38 to 315.62 tokens/s.
Two rounds give little evidence for a dependable speedup.

[Paired runs](../benchmarks/qwen4-narrow-2026-12-26.csv) used the
existing eight-row DFlash2 cap and unchanged width decisions. Each
candidate matched all 4,112 timed stock IDs and the number of
verification blocks in every process. Each rate pools 256 decode IDs
per process over decode wall time, excluding the first ID. The
[driver](benchmarks.md#narrow-qwen4-verification) changes scheduling
at three and four rows only. One and four refer to SIMD groups per
threadgroup for paired projections and shared expert gate/up. Parallel
changes the routed down projection. The combined variant uses both changes.

| Workload | Stock | One | Four | Parallel | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three coding prompts | 303.56 | 308.17 | 313.88 | 315.56 | 315.36 |
| Two reasoning prompts | 316.14 | 317.50 | 311.63 | 306.92 | 316.80 |
| Two prose prompts | 172.10 | 168.70 | 167.47 | 172.36 | 171.96 |
| All non-copy prompts | 251.52 | 250.99 | 250.73 | 253.37 | 254.95 |
| Repeated text | 1,037.35 | 1,034.16 | 1,036.16 | 1,044.95 | 1,036.78 |

### Three- and four-row timings

The 20 additional profiles on the two prose prompts matched all
1,028 stock IDs per candidate. Each policy executed 196 three-row
and 186 four-row DFlash2 blocks across four processes. Mean times
below are milliseconds per pass, computed from the summed profile
times and counts per width. The whole block includes drafting.
Parallel alone cut verification GPU time by 0.32% at three rows
and 0.72% at four. These differences were too small to move prose
throughput consistently.

| Schedule | GPU 3 | GPU 4 | Block 3 | Block 4 |
| --- | ---: | ---: | ---: | ---: |
| Stock | 9.211 | 9.996 | 11.443 | 12.250 |
| One | 9.188 | 10.005 | 11.457 | 12.266 |
| Four | 9.190 | 10.019 | 11.455 | 12.323 |
| Parallel | 9.182 | 9.924 | 11.415 | 12.168 |
| Both | 9.187 | 9.965 | 11.423 | 12.228 |

The following means cover 14 unprofiled non-copy processes per arm.
Times are milliseconds and peaks are decimal MB. Process and Metal
memory overlap. All 100 processes had nominal thermal endpoints,
normal memory pressure and no swap-outs.

| Schedule | Setup | First ID | Decode | Full process | CPU | Peak MB | Metal MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 517.0 | 78.0 | 1,017.8 | 1,728.7 | 753.9 | 1,276.6 | 22,035.9 |
| One | 515.9 | 74.3 | 1,020.0 | 1,726.4 | 745.3 | 1,276.8 | 22,035.9 |
| Four | 510.9 | 73.9 | 1,021.0 | 1,720.7 | 734.0 | 1,276.9 | 22,035.9 |
| Parallel | 510.2 | 73.6 | 1,010.4 | 1,713.6 | 724.3 | 1,276.9 | 22,035.9 |
| Both | 515.7 | 72.9 | 1,004.1 | 1,718.2 | 709.6 | 1,276.7 | 22,035.9 |

Use revision `4ac7792c8a9f` and the [routing trial inputs](#routing-trial-inputs).
In the CSV, `proj`, `shared` and `parallel` count changes during graph
building, including discarded encodings. The suffix is the row count.
Only profile rows have executed per-width counts and times. Filter on
`eligible=1` for unprofiled speed comparisons.

| Binary | SHA-256 |
| --- | --- |
| Stock | `5ddbbffb066fa88b1430f48b4dd65cff1ca60584c47800d0b9792de1b9a1e8fc` |
| Narrow probe | `d24f2344d60e3ae561f043abdfd30159e176cc11feb8a718886865aeabce4d21` |

## Sixteen-row Qwen4 verification

**Keep stock DFlash2 and bulk copies.** On December 26, 2026, each
16-row variant matched stock on 16 of 20 free runs. Both changed the
output on sorting at ID index 242 and box counts at 145 in each round
(zero-based). The variants matched **each other** on all 20 free runs
and 14 replay runs, including both rounds.
The experiment does not isolate which operation first diverged from stock.

The [timed records](../benchmarks/qwen4-verify16-2026-12-26.csv) compare
two fresh processes per policy per prompt in reversed order. Stock
reached 309.15 tokens/s on the three coding prompts. A matched speed
for all three is unavailable because sorting diverged. Module and
intervals never found 15 copied proposals. The seven original non-copy
prompts triggered only eight wide passes in 14 runs per variant. None
of those passes accepted all 15 drafts.

The table covers every prompt where a 16-row pass ran and every output
matched. Rates pool 256 decode IDs per run over wall time. Pass counts
sum the two runs for one experimental variant. A full pass emitted 16 IDs.

| Prompt | Stock tokens/s | Grouped tokens/s | Fused tiles tokens/s | Full / attempted |
| --- | ---: | ---: | ---: | ---: |
| Proof | 353.86 | 313.35 | 324.87 | 0 / 4 |
| Long copy | 1,046.44 | 363.17 | 401.00 | 30 / 30 |
| Short copy | 542.62 | 368.03 | 410.34 | 30 / 30 |
| Rename in code | 428.39 | 278.14 | 302.72 | 24 / 34 |
| Pooled | 502.59 | 326.34 | 353.60 | 84 / 98 |

Stock can use [64 or 128 rows](copy-drafts.md#bulk-copies-with-dflash2)
on long repeats. The experiment replaced those blocks and eligible
short copies with 16-row chunks. Both variants bucket routes by expert.
Using mapped inputs, a fused Q4 gate/up projection and 16-row matrix
tiles cut mean pass time from 45.57 to 41.08 ms on the 98 matched passes.
This includes prior pending work, target execution, scoring and rejection
recovery. It excludes the final draft cache commit. The kernel changes
were measured together.

Mean times in ms and peak decimal MB across these eight processes per
policy follow. Metal and process memory overlap.

| Policy | Setup | First ID | Decode | Full process | CPU | Peak MB | Metal MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 478.7 | 267.9 | 509.4 | 1,369.5 | 643.7 | 2,204.1 | 22,932.3 |
| Grouped | 476.8 | 270.4 | 784.5 | 1,640.8 | 669.3 | 2,193.4 | 22,922.6 |
| Fused tiles | 482.5 | 266.8 | 724.0 | 1,588.9 | 654.7 | 2,193.3 | 22,922.6 |

Across the nine clean, matching non-copy runs per policy (original
seven prompts only), stock reached 253.16 tokens/s, grouped 251.39 and
fused tiles 247.72. Only the proof used wide passes in this subset.
All 88 processes had nominal thermal endpoints and normal pressure.
The first stock letter run recorded 6,089 swap-outs. Exclude that
round for all policies. No other run recorded swap-outs.

### Reference proposals

The r12 draft supplies seven proposals. A separate diagnostic supplied
15 **known stock IDs** per attempt until the first divergent prefix.
Only the module matched throughout, in both rounds. The target consumed
the reference proposals at 370.45 tokens/s with ordinary grouping and
414.88 with fused tiles. These figures omit proposal generation.
Each variant matched just 2 of 14 replays. Changing how the trunk runs
can change the continuation even with reference proposals.

Use revision `ea3132566851`, the [driver](benchmarks.md#sixteen-row-qwen4-verification)
and the [routing trial inputs](#routing-trial-inputs). In the CSV,
`calls` counts wide passes, `emitted` counts IDs from those passes and
`layers` counts uses of the fused graph path (40 per wide pass).
`wide_s` sums pass time. Use only paired free runs with `eligible=1`.
Stock matched the preceding width trial on all eight shared prompts.

| Binary | SHA-256 |
| --- | --- |
| Stock | `a74e3a33dcb9f8ec6bea730029989b8b76c89274b94530209519e320d62a98dd` |
| Verification probe | `e89157c2e113a1af32c38bc174b938f30e0b427476e9d472b85540131d730088` |

## Trained Qwen4 verification widths

**Keep the stock width rule.** On December 26, 2026, stock DFlash2
reached 310.22 tokens/s on three coding prompts and 252.29 on all seven
non-copy prompts. Choosing three to eight rows using learned acceptance
and measured costs changed the output on six of those seven prompts.
Every coding and reasoning prompt diverged in both rounds. The same
model and verifier can still make a different greedy decision at another
batch width. These runs do not isolate the first arithmetic difference.

The [64 timed runs](../benchmarks/qwen4-width-2026-12-26.csv) used fresh
processes and reversed the order on the second round. Each policy
repeated its own full 257-ID output on every prompt. The table gives
**tokens/s** when all IDs matched stock and the **first differing ID
index** (zero-based) otherwise. Rates pool 256 decode IDs per run over
decode wall time, excluding prefill. Stock also matched the
[previous trial](#trained-qwen4-single-row-routing) on every ID.

| Prompt | Stock | Measured costs | Fitted acceptance | Both |
| --- | ---: | ---: | ---: | ---: |
| Module | 312.67 | diff 189 | diff 189 | diff 189 |
| Sort | 297.06 | diff 65 | diff 53 | diff 53 |
| Intervals | 321.96 | diff 140 | diff 16 | diff 140 |
| Bicycle | 177.53 | 176.41 | 173.73 | 177.85 |
| Letter | 164.62 | 164.65 | diff 161 | diff 161 |
| Box counts | 284.19 | diff 145 | diff 67 | diff 67 |
| Proof | 350.97 | diff 93 | diff 93 | diff 93 |
| Repeated text | 1,041.77 | 1,036.49 | 1,042.26 | 1,035.65 |
| Exact runs out of 16 | 16 | 6 | 4 | 4 |

On the bicycle explanation, the combined policy disagreed with stock
on 34 width decisions per run. It gained 1.6% in one round and lost
1.2% in the other. The pooled 0.18% difference gives no clear win.
The repeated text used nine copy blocks and one unchanged width
decision per run. Including it would put both stock and the combined
policy above 300 tokens/s on the two matching prompts.

Mean times in milliseconds and peak decimal MB for the bicycle prompt,
the only non-copy case with identical output across all policies, follow.
Setup includes loading. Process and Metal memory overlap. All 28 probes
and 64 timed runs had nominal thermal endpoints, normal memory pressure
and zero swap-outs.

| Policy | Setup | First ID | Decode | Full process | CPU | Peak MB | Metal MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 381.0 | 71.6 | 1,442.0 | 1,972.8 | 578.7 | 1,275.7 | 22,035.5 |
| Measured costs | 373.4 | 71.2 | 1,451.2 | 1,974.9 | 587.4 | 1,276.1 | 22,035.5 |
| Fitted acceptance | 374.5 | 72.3 | 1,473.5 | 2,000.9 | 694.3 | 1,275.7 | 22,035.5 |
| Both | 386.2 | 71.4 | 1,439.4 | 1,976.5 | 594.1 | 1,276.4 | 22,035.5 |

### Width training and controls

Use revision `0e1af3d89a91`, the [width driver](benchmarks.md#training-the-qwen4-verification-width)
and the [same hardware, checkpoints, settings and hash conventions](#routing-trial-inputs).
The ten training prompts yielded 853 full passes with 2,431 observed
draft slots. On 993 slots from 389 calibration passes the full correction
reduced mean log loss from 0.50025 to 0.47934. Separate timing probes
measured 935 passes, including 470 width changes that discarded an
encoding. Median retained-width costs for three through eight rows
were 11.877, 12.917, 13.872, 15.215, 16.107 and 16.956 ms. The estimated
width change cost was 0.010 ms.

On 349 full passes from four more prompts the combined rule changed
118 choices and projected a 1.6% gain. That estimate assumes the same
token prefix and pass positions. Free generation broke that assumption.
The CSV keeps every timing. Filter on `eligible` and pair each policy
with stock on the same prompt and round. `selection` counts full-width
opportunities and `w3` through `w8` count chosen widths. The stock
binary has no such counters. Timing noise can change the cost fit.

| Artifact | SHA-256 |
| --- | --- |
| Stock | `7f5c10227f3a9b955e2a2047f0a1d45290e02e68f1ca6da1b2903809f2c546e5` |
| Width experiment | `9e6f989582fffdc8ebb855fff9a7c0c0a4d65ae12a8e9715b6b5b8a6c2bea899` |
| Measured costs (`price`) | `76998138796e8d322f5e9136b8bc4c5da03af151e977e168bacc5bbb27c21d32` |
| Fitted acceptance (`fit`) | `21659a6790bfe475ad476146d5cb906aead8d3378d5ae54512f45453d2775820` |
| Combined (`both`) | `25ee8986058acc9f2ff0b4c0a632f1552b8fc50c9a3edaad3a7a2c06c3cb26a5` |

## Trained Qwen4 single-row routing

**Keep stock DFlash2.** On December 26, 2026 the calibrated selector
reached 252.12 tokens/s across seven non-copy prompts, 0.6% behind
stock. It chose single rows only on prose. There it needed 498 target
passes against 490 for stock, and throughput fell 1.8%. The more
aggressive ranking needed 516 passes. Both cleared 300 tokens/s on code,
where neither skipped any drafts. Small differences on code give no
evidence for a routing speedup.

[Timed trials](../benchmarks/qwen4-rows-2026-12-26.csv) cover 64 fresh
processes with two runs per arm and prompt in reverse order. Each
alternative matched all **4,112 stock IDs**. Each rate pools 256 decode
IDs per run over decode wall time, excluding the first ID from prefill.
The last column gives deliberate single rows for calibrated and ranked
policies respectively, summed over both runs.

| Workload | Stock | Adaptive MTP | Calibrated | Ranked | Single rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three coding prompts | 312.68 | 305.10 | 313.30 | 314.42 | 0 / 0 |
| Two prose prompts | 171.49 | 169.69 | 168.35 | 168.19 | 22 / 48 |
| Two reasoning prompts | 315.44 | 313.40 | 317.02 | 307.55 | 0 / 2 |
| All non-copy prompts | 253.65 | 249.99 | 252.12 | 250.57 | 22 / 50 |
| Repeated text | 1,017.90 | 1,028.40 | 1,028.84 | 1,044.41 | 0 / 0 |

The bicycle explanation gained 16.7% with [hindsight](#qwen4-draft-selection-with-hindsight).
That schedule knew the reference output and used 50 single rows.
Here the calibrated policy chose seven per run and the ranking chose
11. Stock reached 177.37 tokens/s, calibrated 173.75 and ranked 174.41.

### Single-row training and controls

The [single-row driver](benchmarks.md#training-dflash2-versus-one-target-row)
fit 535 decisions on ten prompts. On four separate calibration prompts
the temperature was 2 and the cutoff 0.70. Ten of 260 opportunities
qualified, four saved time and none differed from the reference.
Estimated aggregate savings were 3.54 ms. The ranked diagnostic used
the 90th percentile of calibration scores as its cutoff.

On four more prompts the calibrated policy selected 22 of 291
opportunities and the ranking selected 45. Each selected one prediction
that differed from the reference. Estimated savings were 14.8 and 50.3 ms,
against 1.4 and 4.5 ms on average for 1,000 random selections matching
each count per prompt (one-sided Monte Carlo p = 0.241 and 0.057).
These estimates price individual decisions on forced trajectories.
They did not predict the timing of free generation. The full ID matches
apply only to the measured prompts and settings.

The following means cover 14 non-copy processes per arm. Times are in
milliseconds and peaks in decimal MB. Metal and process memory overlap.
All 36 probes and 64 timed processes had nominal thermal endpoints,
normal memory pressure and no swap-outs.

| Arm | Setup | First ID | Decode | Full process | CPU | Peak MB | Metal MB | Target passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 534.4 | 74.6 | 1,009.3 | 1,744.1 | 733.8 | 1,276.7 | 22,035.9 | 1,064 |
| Adaptive MTP | 552.2 | 75.9 | 1,024.0 | 1,779.3 | 758.5 | 1,281.3 | 22,549.5 | 1,074 |
| Calibrated | 535.9 | 74.4 | 1,015.4 | 1,751.1 | 752.2 | 1,276.9 | 22,035.9 | 1,072 |
| Ranked | 535.2 | 73.6 | 1,021.7 | 1,760.4 | 739.6 | 1,276.8 | 22,035.9 | 1,092 |

Use revision `04e5dbe10dd7` and the [same hardware, checkpoints,
settings and hash conventions](#routing-trial-inputs) as the adaptive
trial. In the CSV, `learned` is calibrated and `singles` counts deliberate
skips. Retraining can change the coefficients because the labels use
measured time.

| Artifact | SHA-256 |
| --- | --- |
| Stock | `a92f575ce47cdd8c48cd397f125b06a28e64dd08ca050702d0ce43cbc69ffa21` |
| Adaptive MTP | `ff2501726cfd08ae2022ee37c3646fe4148a1d04e35f85f39c7744c86418a9ad` |
| Row router | `ef6d620db27e7282793d540ede620ec15570160d78663483138289b52be807e5` |
| Block probe | `3c958e1cdf4d79903b5e168c514718bbaeb73f32dabd7b1f2db0e8df64fb1610` |
| Calibrated policy | `e0b73ec6f935e3bd47d7ef572b9024c3113499b9a68296a11e0381889f3b6a3e` |
| Ranked policy | `d54a74a15470b4cf85c9bab5531b1c0e72357da07afea963de35394f4abfabc1` |

## Trained Qwen4 DFlash2 and MTP router

**Keep stock DFlash2.** On December 26, 2026 the trained ranking reached
312.2 tokens/s on code, where stock reached 312.9. The ranking never
chose MTP on code. Across seven non-copy prompts it reached 250.4
tokens/s, 1.6% behind stock and within 0.1 tokens/s of the
[adaptive router](#online-qwen4-dflash2-and-mtp-routing).

The [training and measurement procedure](benchmarks.md#training-a-draft-policy)
uses four disjoint sets of synthetic prompts. The fitter saw 535 paired
decisions from ten prompts and used 260 more from four prompts for
calibration. Temperature 2 minimized calibration log loss (0.715).
No tested cutoff gave a positive estimated saving without a mismatched
span. The **calibrated** policy therefore made zero MTP passes while
still maintaining both histories. **Ranked** is the separate diagnostic
that switches above the 90th percentile of calibration scores.

On four additional control prompts the ranking selected 59 of 291
opportunities. It won 43 and selected four spans that differed from the
DFlash2 trajectory. Estimated savings totaled 64.1 ms. Random selections
with the same count per prompt averaged 111.4 ms over 1,000 draws
(one-sided Monte Carlo p = 0.789). These are offline estimates that
include a 0.4 ms charge per MTP pass and a penalty for mismatches.

### Fresh generation

Each policy matched **all 4,112 stock IDs** across 16 runs, including
the first ID from prefill. The [trial records](../benchmarks/qwen4-trained-2026-12-26.csv)
cover two runs per prompt and arm in reversed order. Rates pool the
other 256 IDs per run over decode wall time. The final column counts
ranked MTP passes across both runs. The non-copy row excludes the
repetition test.

| Workload | Stock | Adaptive | Calibrated | Ranked | Ranked MTP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three coding prompts | 312.9 | 305.6 | 311.9 | 312.2 | 0 |
| Two prose prompts | 172.2 | 169.7 | 167.1 | 169.8 | 46 |
| Two reasoning prompts | 316.8 | 314.9 | 313.0 | 304.3 | 4 |
| All non-copy prompts | 254.4 | 250.4 | 250.2 | 250.4 | 50 |
| Repeated text | 1,025.1 | 1,044.7 | 1,028.3 | 1,044.7 | 0 |

The ranked policy accepted 48 of 100 MTP proposals. Adaptive accepted
90 of 208. On the three prompts where ranked switched (bicycle,
compost and box counts), it needed 628 target passes against 620 for
stock. Throughput fell from 198.7 to 194.2 tokens/s.
The matching outputs apply to this configuration and these prompts.
A different verification width can still change a greedy decision.

Mean times in milliseconds and peak decimal MB across the 14 non-copy
runs per arm are below. Setup includes loading. First ID measures prefill.
Process time includes startup and teardown. Process and Metal memory
overlap. All 36 probe processes and 64 timed processes had nominal
thermal endpoints, normal pressure and no swap-outs.

| Arm | Setup | First ID | Decode | Full process | CPU | Peak MB | Metal MB | Target passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 528.1 | 74.0 | 1,006.2 | 1,730.5 | 723.7 | 1,276.3 | 22,035.9 | 1,064 |
| Adaptive | 544.3 | 74.3 | 1,022.3 | 1,768.0 | 746.8 | 1,281.3 | 22,549.5 | 1,074 |
| Calibrated | 546.3 | 75.9 | 1,023.2 | 1,774.3 | 763.3 | 1,281.4 | 22,549.5 | 1,064 |
| Ranked | 539.4 | 74.4 | 1,022.5 | 1,766.9 | 740.2 | 1,281.1 | 22,549.5 | 1,072 |

Use source `1fe22115b864` and the [same hardware, checkpoints, settings
and hash conventions](#routing-trial-inputs) as the adaptive trial.
The calibrated and ranked policy files are local outputs of training.
A fresh fit can differ because its labels include measured times.

| Artifact | SHA-256 |
| --- | --- |
| Stock | `26ebe1dcc032566c955e0565b87a8e668710c702b3892a556db9bfc4a3cde810` |
| Router | `d4ab7274bd144dc63203612e94999953fd25a05809fdcf14f194bb76070c04ab` |
| Block probe | `5eab701a0fb8374a2459c7f2e728d3fa30ffbb640cf5170d32dcc0ad1bc193da` |
| Calibrated policy | `6e37b701f5811aaf25f15154e67e98a9947a7703bac270a144e3be467423367c` |
| Ranked policy | `c0af91330564cdef00c3142808228617e86007a2dc600f5fb1674cce26a1515e` |

## Online Qwen4 DFlash2 and MTP routing

**Keep stock DFlash2.** On December 26, 2026 the adaptive router matched
all 4,112 output IDs in 16 pairs. It reached **300.8 tokens/s** over three
coding prompts, where stock reached **308.7**. Across the seven non-copy
prompts it fell from 250.7 to 242.3 tokens/s. That is a 3.3% slowdown.
The [hindsight estimate](#qwen4-draft-selection-with-hindsight) assumed a
known answer and free access to both draft states. The
[online generator](benchmarks.md#running-the-qwen4-draft-router) makes its
decisions from past verification results and pays to keep both states.

[Trial records](../benchmarks/qwen4-router-2026-12-26.csv) cover 76 fresh
processes. Each prompt has two pairs in opposite order per policy. The
first ID comes from prefill. Rates pool the next 256 IDs per process over
total decode wall time. The table uses the adaptive policy. The last column
counts MTP passes per run. The two runs had the same counts.

| Prompt | Stock tokens/s | Adaptive tokens/s | MTP passes |
| --- | ---: | ---: | ---: |
| Python TTL cache | 301.6 | 315.0 | 2 |
| C merge sort | 301.2 | 284.2 | 0 |
| Python intervals | 324.3 | 304.9 | 4 |
| Bicycle explanation | 177.2 | 166.0 | 22 |
| Compost letter | 160.3 | 164.6 | 24 |
| Box-count proof | 286.1 | 259.2 | 0 |
| Sum of cubes | 353.7 | 337.7 | 0 |
| Repeated text, separate | 1,004.8 | 985.9 | 0 |

- Across just the two coding prompts that used MTP, stock reached 312.5
  tokens/s and the router 309.9. On the TTL cache, the router won the
  first pair (313.1 against 284.8) and lost the second (316.9 against 320.4).
  Two pairs do not establish a reliable win.
- Across the four prompts that used both heads, stock took 718 verification
  passes and the router took 728. MTP supplied 208 proposals in 104 passes
  and the verifier accepted 90 (43.3%). The router needed more target
  passes even before accounting for the cost of maintaining both heads.
- On the original four non-copy prompts, stock reached 253.6 tokens/s and
  the router 241.3. On the three additional prompts the rates were 246.9
  and 243.6. Repetition exercises bulk copies and is excluded throughout.
- The conservative policy matched 14 of 16 pairs. Both compost letters
  diverged at the 72nd ID. The alternating stress policy matched four of
  six pairs, diverging at the 47th ID on both TTL cache runs. Both policies
  used normal greedy target verification. Switching block shapes can
  change rounding and the resulting continuation. Exclude all four pairs
  from speed comparisons. Adaptive equality applies only to these inputs,
  weights, hardware and budgets.

Across the 14 non-copy adaptive pairs, mean initial setup took 532.0 ms
stock and 544.2 ms routed. Mean prefill to first ID took 75.3 and 76.1 ms,
decode 1,021.2 and 1,056.5 ms, and the full processes 1,758.2 and
1,806.5 ms. Mean child CPU time was 746.8 and 795.4 ms. Peak process
memory was 1,277 and 1,281 MB. Peak Metal allocations were 22,036 and
22,550 MB, including mappings. These memory counters overlap. All 76
processes had nominal thermal endpoints, normal pressure and no swap-outs.

### Routing trial inputs

On the 40-core M5 Max with 48 GiB and macOS 27.3, use revision `9d8ba88`
and the [same target, draft, Metal library and chat CLI](#reproducing-the-qwen4-block-trials).
Run the driver with `--policy stress --cases module,prose,copy`, then
`--policy adaptive` and `--policy conservative` on all eight prompts.
Use BF16 KV and prefill, greedy 257-ID generation, no thinking or
autotuning, chunks up to 2,048, DFlash2 r12 with eight rows, copy gram
eight, limit seven and bulk copies. Stock runs across policies matched
on every ID. CSV `first_diff` is zero-based. `switches` includes entering
and leaving copy blocks. Times are seconds and memory is in bytes.
Input and output hashes use SHA-256 over `json.dumps(ids).encode()`.

| Executable | SHA-256 |
| --- | --- |
| Stock | `11b9a948c4da9c8b3a2f42112626fcc0ea64a35eec22c7ddb2a39b6c02212af8` |
| Router | `258eecf712d435beb6f6dafb387b34b4e3751163c004861af6fa78bc0dc0e1fa` |

## December 26, 2026: PRQ weights

**Practical on Metal, but not a way to decode faster.** NVIDIA has [proposed six PRQ types for llama.cpp](https://github.com/ggml-org/llama.cpp/pull/34992) ([paper](https://arxiv.org/abs/2612.11878)), for a Nemotron model that isn't out yet. A block of 128 weights holds 8-bit scales and the seeds of a random number generator. One step of it turns a seed into 4 to 16 weights of 4 bits, which are then scaled. The proposal has code for the CPU, and Metal falls back to that. The question was whether the GPU can make the weights while it multiplies.

`tools/gguf_experts.metal` now reads all six types next to [Q3_K and Q2_K](#december-25-2026-3-bit-gguf-experts), written from the published formulas. `tools/gguf_experts.m` runs them on random seeds at the size of Qwen4's experts: gate, up and down products for eight experts a token over 40 layers, and the gate and up products of a prompt on the matrix units. On the 48 GiB M5 Max (macOS 27.3), medians of 61 samples in alternating order, all from one process:

| Type | Bits a weight | Decode, 1 row | 4 rows | 6 rows | Prompt layer, 512 tokens | 2,048 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4-bit MLX | 4.5 | 1.17 ms | 4.38 | 6.16 | 0.97 | 1.73 |
| IQ2_XXS | 2.06 | 1.06 ms | 4.77 | 7.21 | 0.98 | 1.87 |
| Q2_K | 2.63 | 0.92 ms | 3.93 | 5.88 | 0.86 | 1.90 |
| Q3_K | 3.44 | 1.14 ms | 4.80 | 7.30 | 1.07 | 2.03 |
| PRQ1 | 1.06 | 0.99 ms | 4.46 | 6.69 | 0.98 | 2.00 |
| PRQ2 | 2.06 | 1.08 ms | 4.86 | 7.25 | 1.03 | 2.04 |
| PRQ2_G32 | 2.25 | 1.06 ms | 4.66 | 6.95 | 0.95 | 1.98 |
| PRQ2_G16 | 2.5 | 1.14 ms | 5.15 | 7.74 | 0.96 | 1.95 |
| PRQ3 | 3.06 | 1.20 ms | 5.36 | 7.98 | 1.08 | 2.03 |
| PRQ3_G16 | 3.5 | 1.23 ms | 5.43 | 8.12 | 1.11 | 1.93 |

- **One row takes about as long as with 4-bit weights,** from 16% less for PRQ1 to 4% more for PRQ3_G16. PRQ2 reads less than half the bytes of the 4-bit format, but making the weights takes up nearly all that saves. It is level with IQ2_XXS, which has the same size.
- **Several rows take longer.** With four and six rows PRQ1 took 2 and 9% longer than 4-bit weights, and the others 6 to 32%. The Mac was warm by then (thermal state "fair"), which slows the packed types more than the 4-bit one: IQ2_XXS took 8% less time than 4-bit at four rows in the cooler first process and 9% more in this one. So compare the types within a column, and don't take these as cool speeds.
- **A table of 256 nibble pairs beats arithmetic.** Working out the 4-bit values with integer operations took 2 to 18% longer at one row. At four and six rows PRQ2 then took 16 to 24% longer than IQ2_XXS, and with the table 1 to 2%. Processes before and after the one with the table agreed. The arithmetic is gone from the tool.
- **The products are right.** All three products of each type differed from FP64 ones by at most 0.8% of the largest value, as for the older types (0.9%). A second decoder in Python gave the same weights as the one in the tool.

The reason to support PRQ would be memory, as with the other 2 and 3-bit types. What that needs is under [Next](current-status.md#memory-and-hardware).

Not measured: any real file, how good replies are at these sizes, the shapes of a Nemotron model, the down product of a prompt, cool speeds of the table version past one row, and M1 to M4. The proposal's text doesn't say how two 12-bit seeds of PRQ3 share three bytes. Lowest bits first is an assumption, which doesn't affect the speed.
## Qwen4 draft selection with hindsight

On December 26, 2026, stock Quench decoded **311.1 tokens/s** across two
coding prompts. Across those prompts plus prose and arithmetic, it decoded
**258.4 tokens/s**. Giving an offline selector the stock answer and free
access to both draft states projected **310.0 tokens/s** on the four.
Charging 1 ms each time it changed strategy reduced that estimate to
**296.7 tokens/s**. Keep the current defaults. The mixed schedule has
no live implementation, and changing the block boundaries changed two
of the five answers in the narrower replay.

[Method](benchmarks.md#qwen4-block-selection-with-hindsight) ·
[50 process records](../benchmarks/qwen4-blocks-2026-12-26.csv).
All rates below count 256 IDs after the first ID. Stock and replay use
the sum of decoded IDs divided by the sum of decode times from two
fresh-process pairs in opposite order. Each projection uses the corresponding prompt's stock time,
even when the unforced replay failed the ID check. The copy stress test is separate from both aggregates.

| Prompt | Stock tokens/s | Measured replay tokens/s | DFlash2 resident estimate | Mixed estimate | Mixed with 1 ms switches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python TTL cache | 320.9 | 325.3 with fallback | 341.6 | 368.4 | 358.3 |
| C merge sort | 301.8 | Excluded | 329.2 | 350.8 | 337.6 |
| Bicycle explanation | 179.2 | 209.1 | 209.8 | 230.8 | 217.3 |
| Box-count proof | 288.2 | Excluded | 318.3 | 332.7 | 320.0 |
| Repeated text | 1,022.7 | 1,044.5 | 1,022.7 | 1,022.7 | 1,010.3 |

- **Prose.** Both replays followed all 119 scheduled blocks, using 69
  DFlash2 passes and 50 single rows. Both matched all 257 IDs. Decode
  improved 16.7%, with mean time to first ID going from 72.7 to 73.2 ms.
- **Code and arithmetic.** The cache matched every ID, but four of 59
  blocks in each replay began at unplanned offsets and used the normal
  policy. Both sort replays first differed at output ID 42, both proofs
  at ID 130 (one-based). Stock and instrumented controls agreed on every ID. At zero-based offset 39 in sort, both paths verified eight
  rows but emitted four and three IDs respectively. Local span matches
  do not guarantee that the selected blocks compose into the same answer.
- **Copy.** All ten scheduled blocks were already in the stock path,
  including two bulk copies. Treat the small timing difference as noise.

The resident schedule could use DFlash2, copies and single rows. It
projected 288.3 tokens/s across the four non-copy prompts. To isolate
the contribution of each extra strategy, repeat the mixed optimization in
`tools/block_path.py` with allowed sets `dcsbm` and `dcsbp`. Adding MTP alone
projected 308.6 tokens/s across the four prompts, adding plain pipelined
decoding alone 290.2. The full mixed schedule had 163 switches and only
110 ms to spare over 1,024 IDs at 300 tokens/s. Reoptimizing as the switch
price rises puts the crossover near 0.73 ms per switch. State updates,
prediction errors and selector latency would all spend that budget.

### Reproducing the Qwen4 block trials

Quench base `422fcb9` with the probe and driver in this change. The
local binaries were built from the same native sources and carry build
label `c818368`. Their hashes are below.
M5 Max (40 GPU cores, 48 GiB), macOS 27.3.
`Qwen4-35B-A3B-abliterated-oQ4-mtp` with `Qwen4-35B-A3B-DFlash2-r12`,
eight DFlash2 verification rows at most, copy length seven with bulk copies,
BF16 KV and prefill, chunks up to 2,048, no thinking or autotuning.
Greedy fixed-length generation excludes loading, prompt processing and
network service from decode. No general quality or sustained speed test
was performed. An earlier trial discarded the planned verification widths
on replay. The table uses only the corrected run.

All 50 processes began and ended at nominal thermal state with normal
memory pressure and no swap-outs. The largest process peak was 2,203,955,608
bytes and the largest Metal allocation was 22,932,340,736 bytes. These
measure different things. Forced probes covered 5,120 candidates in
addition to the stock traces. Their elapsed times include rolling back
to advance one reference ID at a time.

In the CSV, `first_diff` is zero-based. `followed` compares starts, kinds
and widths. Route counts use `d` for DFlash2, `s` for single, `c` for copy,
`b` for bulk, `m` for MTP and `p` for plain. Each trace row gives projected
time divided by stock time for all three policies. ID hashes use Python
`json.dumps(ids).encode()`. The target digest hashes the seven binary
SHA-256 digests in shard order.

| Input or executable | SHA-256 |
| --- | --- |
| Target weights | `915fea802ef898a68a51f15f7042f8454fa5cc00d9377dae4b07d4cbb03d2364` |
| Draft weights | `3c67d5be6236ff2dbd6c5f051849b708425d5c6965fe52a94f35353940136b76` |
| Target config | `ceec6164f00a5817c3aa120c408bfbb42af26552eaeef853206939fb97d79766` |
| Draft config | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` |
| Generator | `30c40a477c91ab6ca310cf078e90351cf31e36f7c77f446a37334852165468f2` |
| Block probe | `e656377a7acc4dcf9db647aa6823b93960167f28a937b7cc3f2b835e056fb62d` |
| Metal library | `857a080a409cad05acadfffe6044420e2c24388b2e4aac402125b208aefb4b15` |
| Chat CLI | `579e518075033a676d1d1dce3ae4a2d6f91756881c46b0c49a462267940f0c15` |

## December 26, 2026: NemoChonk drafts past 2,048 positions

Past 2,048 positions NemoChonk attends only to the keys its indexer picks. `make nemochonk-drafts-test` has the model write a file again, so that nearly every draft is right, from a 3,200-ID prompt and from a 2,000-ID one whose reply crosses that boundary. On the 48 GiB M5 Max (macOS 27.3) all 240 greedy IDs and the final BF16 logits equalled those without drafts, in every row.

| Model | Drafts | IDs/s, past / across 2,048 | Accepted, past / across |
| --- | --- | ---: | ---: |
| Converted KS-33mg | none | 85.3 / 85.8 | |
| | copied | 288.4 / 289.4 | 203 of 203 / 202 of 202 |
| [Nano IQ2_S GGUF](nemochonk.md#gguf-files) | none | 85.8 / 85.9 | |
| | copied | 177.9 / 176.0 | 203 of 203 / 202 of 202 |
| | own head, 1 | 117.4 / 121.1 | 117 of 121 / 117 of 121 |
| | own head, 3 | 134.8 / 133.1 | 173 of 194 / 172 of 196 |

One run each. This task suits drafts, so the speeds are an upper end and not what a normal reply gets.

**Decode speed from one launch to the next (`O2`).** Five fresh processes in the same window decoded 128 IDs after the 3,200-ID prompt at 84.4 to 85.4 IDs/s, with the same IDs. The first read the model from the SSD in 8.7 s and paged in 2.3 million pages, the others opened within a second. Thermal state was nominal and memory pressure normal throughout. macOS swapped out 13,636 and 28,912 pages during the first two launches and none later, without a visible effect. Neither the 34–37 IDs/s of December 18 nor the 63–66 after it came back. Their cause stays unknown.

## Qwen4 restart checkpoints and active KV on disk

The December 26, 2026 trials tested two different costs suggested by
[HKV](https://github.com/ashhart/HKV/tree/29b30469a6405ccbc18466fe9efe968bd89a033c).
Reading a saved prompt once paid off here. Moving keys and values between
the SSD and attention layers on every generated token cost much more time
than keeping them in memory. Both experiments remain opt-in.

We used the Qwen4-35B-A3B-abliterated-oQ4-mtp checkpoint and the same build
based on `54048c9` for the existing and experimental paths on macOS 27.3.
Each row averages two fresh processes, with the order reversed on the second
pass. Each process served one greedy request with 2,048-token chunks.
Both CSVs record the trials in order, including input and output ID hashes,
executables and shader library. The weight ID is SHA-256 of the concatenated
binary SHA-256 digests of the seven shards in filename order. Thermal readings
stayed nominal and swap-outs were zero. Metal allocations and observed process
footprints are separate. Wired GPU bytes were unavailable.

### Restart with the same prompt

[Restart trials](../benchmarks/qwen4-restart-2026-12-26.csv) used BF16,
DFlash2 r12, capacity 65,536 and a 33,024-token numbered prompt. The clock
starts at engine reset and includes reading or writing the checkpoints and
processing the remaining prompt. It excludes process and model loading.
We restarted the process with the same private directory for each pair.
The OS file cache could still be warm. All eight replies matched for all
32 IDs, with the same draft proposals and acceptances.

| Disk policy | First request | Restart | Reused tokens | Files | MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing single checkpoint | 6.543 s | 4.243 s | 12,288 | 1 | 319.2 |
| Incremental through 32,768 | 6.927 s | 0.626 s | 32,768 | 4 | 947.2 |

The extra 0.385 s on the first request buys a 3.617 s saving on a matching
restart here. A prompt with a different beginning cannot use those files.
The [server option](server.md#keep-the-prompt-cache-across-restarts) saves
unencrypted state. To repeat in an exclusive GPU window, use
`tests/park_disk_restart_gpu.py MODEL --subdir qwen4-v1 --chunk 2048 --capacity 65536 --prompt-tokens 33024 --max-tokens 32 --qwen4-park-tokens 32768 --dflash DRAFT --rounds 2`.

### Active KV during generation

[Active trials](../benchmarks/qwen4-kv-2026-12-26.csv) used
`tools/kv_backing_bench.py MODEL --prompt 8192 --tokens 96 --rounds 2`,
with a source-code prompt, MTP off and no draft or tuning. First ID starts
at prefill. Decode counts the next 95 IDs. Prefix is the number of consecutive
output IDs equal to BF16 from the start. Reads count logical payload for
the request, including prefill. A dash means the engine used its original
Metal cache. Run either script with `--dry-run` first.

| KV storage | First ID (s) | IDs/s | Prefix of 96 | Read MiB | Host store MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1.565 | 116.63 | 96 | — | — |
| NVFP4 | 1.542 | 118.06 | 4 | — | — |
| INT8 in RAM | 1.544 | 74.86 | 25 | 2,052 | 82.2 |
| BF16 on SSD | 1.750 | 4.75 | 96 | 4,041 | 0.3 |
| BF16 on SSD, 512 blocks per layer | 1.705 | 9.10 | 96 | 1,192 | 40.3 |
| INT8 on SSD, 512 blocks per layer | 1.685 | 9.32 | 25 | 591 | 20.5 |

Reusing blocks still selected on the next step cut BF16 reads by 70.5%.
All SSD runs matched the in-memory IDs at the same precision. The changed
INT8 and NVFP4 prefixes do not measure general answer quality. INT8 cut
the written payload from 161.9 to 82.2 MiB. The [shared staging buffers](fixed-token-generation.md#experimental-qwen4-kv-backing)
reduced Metal allocation by 145.7 MiB from BF16. NVFP4 already used 29.6 MiB
less Metal memory than the experimental paths and needed no host store.

`make q4-kv-scale-test` separately wrote and verified one synthetic BF16
layer at 262,144, 524,288 and 1,048,576 positions, both without caching and
with 512 blocks. All six runs passed, including offsets above 4 GiB and a
nine-position rewrite. This checks host storage only. The [model position
limits](memory-planning.md) are unchanged.

## Dense Qwen3.5 4B prompts

The 4-bit 4B model projects each input row twice to open the feed-forward
gate. The new tile reads the input once and works on 32 channels of each
projection together. It uses the same BF16 rounding as the old tile.
Only contiguous 2,560 by 9,216 projections in 64-weight groups with
at least 512 rows in multiples of 128 use this path. Short prompts,
tails, verification and single-token decoding keep their old kernels.

On December 26, 2026 the 48 GiB M5 Max with macOS 27.3 ran the
[competitive regression checks](benchmarks.md#competitive-regression-checks)
with the same mlx-community 4-bit files in Quench and mlx-lm
0.32.3.dev8+g0d4d3d04f (MLX 0.32.5). [Trial records](../benchmarks/qwen35-dense-2026-12-26.csv)
give weight identities, prompt and output hashes, memory, pressure,
thermal state and swap-outs. Warm medians below exclude loading.
Each cell lists main (`5058e4f`), the dense tile and mlx-lm in order.
The prefix counts matching greedy output IDs between Quench and mlx-lm.
Different continuations can change decode work.

| Model | Prompt + reply | Eligible | First ID ms | Decode IDs/s | Reply ms | Prefix |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4B | 512 + 64 | 4/4 | 95 / 89 / 95 | 176.21 / 179.55 / 158.30 | 451 / 440 / 492 | 64/64 |
| 4B | 2,048 + 128 | 6/6 | 367 / 360 / 336 | 176.34 / 176.17 / 156.52 | 1086 / 1081 / 1153 | 96/128 |
| 4B | 4,096 + 64 | 3/4 | 812 / 799 / 740 | 174.81 / 172.04 / 152.20 | 1174 / 1165 / 1154 | 64/64 |
| 0.8B | 512 + 64 | 6/6 | 18 / 18 / 28 | 647.25 / 649.78 / 528.41 | 115 / 115 / 148 | 64/64 |
| 35B-A3B | 2,048 + 128 | 4/4 | 309 / 316 / 371 | 186.44 / 185.02 / 146.18 | 990 / 1002 / 1240 | 128/128 |

On 4B the first ID came sooner than on main in 10 of 13 eligible
pairs. Median paired reductions were 4.4%, 2.5% and 0.6% in order of
prompt length. The third long round ended warm and was excluded. The
512-ID case beat mlx-lm on both first ID and completion. At 2,048 and
4,096 IDs mlx-lm still started 24 and 59 ms sooner. At 4,096 it also
finished 11 ms sooner. In a separate serialized 2,048-ID profile, the
32 gate/up calls fell from 121.1 to 109.3 ms. Other Q4 projections
still took 172.8 ms. Quench allocated 2.61 GiB on Metal at this length.

All five checks passed the 5% paired limit. Every native output matched
main, including the cold requests and the excluded round. The 35B
control started 3 to 8 ms later in all four warm pairs. It uses 2,048
by 512 experts and never selects the new tile. Of 1,272 existing Metal
functions, 1,236 retained their hashes. All 36 others had identical
Apple intermediate representation after accounting for the extra
template argument in the internal weights symbol. The cause of the
35B timing difference is still open.

Six guarded synthetic comparisons matched every BF16 bit in each of
the native, MMA and portable libraries. Whole and split prompts of
511, 512, 513, 2,048 and 2,081 IDs passed the 4B accuracy check against
row kernels. Four of 160 forced choices differed, all at gaps of 0.125
or less. The 35B state check matched 8/8 choices. Qwen4 35B oQ4 and
Gemma 4 E2B matched main for 24 IDs each across a chunk boundary. The
4B copy run matched all 64 IDs but proposed no drafts.

**Other trials.** In the preliminary screen we varied the linear and
gate tiles and the number of value channels in the recurrence. The
128-row tiles did not consistently help. The fastest combination in
that screen included a four-channel recurrence. In a separate serialized
profile it took 42.6 ms against 39.8 ms for the existing two-channel
recurrence. We dropped that change, which also reached other models.
The initial driver kept launching trials at a thermal state that excluded
them. The corrected driver waits within its deadline for a nominal start.
The table uses only the final build.

## December 26, 2026: converted NemoChonk since 0.3.6

The GGUF, MTP and expert changes after 0.3.6 also touch the code that runs the [converted KS-33mg checkpoint](nemochonk.md#converted-checkpoint). `f0dc57c` still gives exactly the output of 0.3.6 (`cc984db`) on the 48 GiB M5 Max with macOS 27.3. Five requests of 120 greedy IDs matched in every output ID and in the final BF16 logits: a 5,077-ID prompt, a follow-up that reuses it, a 27-ID prompt twice, and the long prompt with copied drafts. That held with all experts in memory and with [22 GiB of them](ssd-experts.md).

| Experts in memory | Runs of each | First ID after 5,077 (s), 0.3.6 / `f0dc57c` | Reply (IDs/s) |
| --- | ---: | ---: | ---: |
| All | 2 | 5.02–5.20 / 5.07–5.21 | 81.8–83.9 / 82.8–82.9 |
| 22 GiB | 1 | 7.11 / 7.07 | 55.1 / 55.3 |

Fresh processes in the order old, new, new, old, then old, new with 22 GiB. The model file was dropped from macOS's cache before each. Temperature and swap were not recorded, so the times only rule out a large change. Only one copied ID was accepted, so this hardly tests drafts. The driver was `tests/stream_cli.c` built from each commit, with the requests of [`nemochonk_ssd_test.py`](../tests/nemochonk_ssd_test.py).

## GPT-OSS 20B

On December 26, 2026 the [shared decoder](runtime.md#gpt-oss) ran
`mlx-community/gpt-oss-20b-MXFP4-Q8` at
`773a7da77e569019bb0fd17a554b263738d669a3` on the 48 GiB M5 Max,
macOS 27.3. Four rounds alternated fresh Quench and mlx-lm processes
(MLX 0.32.5, mlx-lm 0.32.3.dev8+g0d4d3d04f). Both got the same code
rename prompt IDs and ran greedy without drafts. Medians exclude loading
and the first run. Quench used BF16 prefill and KV, chunks up to 2,048
and no autotuning. Decode counts the remaining IDs after the first.

| Prompt + reply | First ID ms, Quench / mlx-lm | Decode IDs/s | Total ms | Common prefix |
| --- | ---: | ---: | ---: | ---: |
| 512 + 64 | 85 / 118 | 151.53 / 128.99 | 501 / 608 | 8/64 |
| 2,048 + 128 | 328 / 374 | 146.63 / 125.80 | 1,194 / 1,383 | 89/128 |

[Trials](../benchmarks/gpt-oss-2026-12-26.csv) include prompt and output
digests, memory, pressure and thermal samples. No swap-outs. Quench
allocated 11.51 and 11.71 GiB on Metal. Outputs repeated within each
engine but diverged between engines, so decode covers different routes.

With the same continuations, Quench matched the CPU FP32 reference on
23/24 choices after one ID and 24/24 after 129 IDs, including every
clear-margin choice. KL was 0.000470 and 0.0000963, compared with
0.000650 and 0.000262 for mlx-lm against the same reference. A separate
comparison with mlx-lm at lengths 1, 17, 124, 129, 255 and 529 matched
48/48 top choices. The 128-key boundary, prefix reuse, pause and resume
and a loopback Harmony reply with separate analysis passed.

At 2,048 + 128 the four rounds matched all output IDs on Qwen3 0.6B
and Llama 3.2 1B 4-bit across main (`98551b9`), this change and mlx-lm.
In that order the decode medians were 488.33 / 485.82 / 460.34 and
481.17 / 478.35 / 420.75 IDs/s. Total times moved from 313 to 316 ms
and 355 to 356 ms. GLM-4.7-Flash, Llama 3.2 1B EXL3 and both Qwen MoE
MLX controls also matched main on 24 IDs over a prompt chunk boundary.

## Qwen experts from GGUF

On December 26, 2026 the M5 Max (48 GiB, macOS 27.3) ran two Unsloth files
with [separate packed banks](runtime.md#qwen-experts). All 64 greedy IDs
matched llama.cpp 1.2.0 in each of four alternating rounds. Quench's first
and second runs matched. Each pair used fresh processes, the same 512
chat IDs from the code rename task, BF16 KV, no drafts and no prompt reuse.
Both chat tokenizers gave the same input as the corresponding MLX folder.

| GGUF | Gate and up / down | Quench Metal GiB | First ID ms / llama.cpp prompt ms | Decode IDs/s, Quench / llama.cpp |
| --- | --- | ---: | ---: | ---: |
| Qwen3-30B-A3B-Q2_K | Q2_K / Q3_K | 11.41 | 89 / 157 | 162.65 / 160.37 |
| Qwen3.5-35B-A3B-UD-IQ2_M | IQ2_XXS / IQ3_XXS | 10.72 | 102 / 174 | 176.50 / 136.64 |

Medians exclude loading. Quench used the second run with BF16 prefill
and autotuning off. llama.cpp used one GPU slot and a 4,096-token context.
Its server prompt timer and Quench's first-ID timer have different endpoints.
Decode uses 63 intervals for both. The small Qwen3 difference needs more
samples. Process footprints exclude some mapped weights, so they cannot
stand in for the Metal allocation.

On the [existing 4-bit checkpoints](#qwen-expert-comparisons), three rounds
of 2,048 input and 128 output IDs used the same revisions and mlx-lm version
as that comparison. Each cell gives `cf921f9`, this change and mlx-lm.
Both native builds agreed on every first and second run.

| Model | First ID ms | Decode IDs/s | Total s | MLX prefix |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 30B-A3B | 287 / 293 / 358 | 172.42 / 172.83 / 135.28 | 1.024 / 1.023 / 1.296 | 45 of 128 |
| Qwen3.5 35B-A3B | 318 / 311 / 370 | 186.54 / 187.84 / 142.72 | 0.998 / 0.992 / 1.260 | 128 of 128 |

Qwen3's first ID took 6 ms longer than on the baseline. Its continuation
differs from mlx-lm after 45 IDs on both builds. [All 34 trials](../benchmarks/gguf-qwen-experts-2026-12-26.csv)
include the revisions, input and output hashes, memory and timing details.
Each had nominal temperature, normal pressure and zero swapouts.

## Qwen3.5 GatedDeltaNet prefill

On December 26 the [2,048-ID prompt](#qwen-expert-comparisons) reached its
first output ID on Qwen3.5-35B-A3B in **307 ms**, down from **469 ms** in
the matched baseline. mlx-lm took **368 ms**. The full 128-ID reply took
0.988 s in Quench, down from 1.147 s. mlx-lm took 1.230 s. All 128 IDs
matched between engines in all six rounds.

[Individual trials](../benchmarks/gdn-prefill-2026-12-26.csv) on the 48 GiB
M5 Max with macOS 27.3. Quench `3bc98cf` and `bfbfa60` used the same
mlx-community 4-bit files as mlx-lm `0.32.3.dev8+g0d4d3d04f` (MLX 0.32.5).
The 35B revision was `1e20fd8d42056f870933bf98ca6211024744f7ec`.
The CSV identifies each checkpoint index, prompt and output by SHA-256.

Each round started fresh processes, alternating the two Quench builds
and rotating mlx-lm through the order. Each engine received the same
code rename request for its model and length. Greedy decoding, BF16 KV,
prompt chunks up to 2,048 IDs, no drafts or tuning. Timings exclude
loading and start with an empty context. The table uses the second
request in each Quench process and the timed request after the mlx-lm
warmup. The CSV also records Quench's first request. Its 35B median at
2,048 input IDs fell from 482 to 320 ms.

All 18 rounds ran at nominal temperature with normal memory pressure
and no swapouts. The cells give medians in the order baseline Quench,
new Quench, mlx-lm. Decode excludes the first ID. The 35B measurements
at 2,048 input IDs used six rounds. The other cases used three each.

| Qwen3.5 | Input / output IDs | First ID (ms) | Decode (IDs/s) | Common prefix with mlx-lm |
| --- | ---: | ---: | ---: | ---: |
| 35B-A3B | 512 / 64 | 139 / 100 / 136 | 190.52 / 188.77 / 148.71 | 61 |
| 35B-A3B | 2,048 / 128 | 469 / 307 / 368 | 187.28 / 186.68 / 147.47 | 128 |
| 35B-A3B | 4,096 / 64 | 967 / 647 / 720 | 185.02 / 182.94 / 145.52 | 23 |
| 0.8B | 2,048 / 128 | 125 / 68 / 74 | 628.55 / 628.42 / 521.47 | 128 |
| 4B | 2,048 / 128 | 544 / 395 / 351 | 177.48 / 178.12 / 158.09 | 96 |

Every Quench output matched its baseline in both requests. The partial
prefixes indicate different continuations in mlx-lm. The dense 4B still
returned its first ID sooner in mlx-lm. Quench's decode kernels stayed
the same. Measured decode rates moved by −1.12% to +0.36%. Every case
finished sooner overall than the prior build. These short decode samples
cannot rule out small regressions.

**What changed.** A serialized profile of one 35B prompt per build
verified the same first ID. Across 30 linear attention layers, the
recurrence took 204.6 ms before and 54.6 ms after, including 1.3 ms for
normalization and gates. The four-tap convolution took 35.4 ms before and
5.0 ms after. The new kernels reuse QKV storage and the driver's Metal
allocation stayed at 19,903,758,336 bytes. Profiling inserts barriers.
These times are separate from the request measurements above.

The unchanged routed expert gate/up and down projections took 62.2 and
36.5 ms in the new profile. Dense and shared matrix tiles together took
114.4 ms. The shared expert uses the same kernels as other projections,
so their counters cannot isolate its cost.

**Correctness.** Six synthetic comparisons in
[`qwen35_prefill_test.py`](../tests/qwen35_prefill_test.py) matched the
old convolution history, FP32 recurrent state and output bits, including
uneven tiles and both mappings of value heads to key heads. The 0.8B
passed whole and unevenly split prompt checks at 63, 64, 65, 529 and
2,081 input IDs. One tied choice changed between the matrix and row
references on the longest whole prompt. The 35B passed prefix reuse,
copied drafts, pause/resume and the [same forced logits checks](#qwen-expert-comparisons).
The 24 greedy IDs after a 97-ID prompt split at 96 also matched the
baseline on Ornith 1.5 9B, Qwen3.5 0.8B EXL3, Qwen3.8 27B 4-bit and
Sabi-Noema 1.5.

## December 26, 2026: NemoChonk Nano GGUF companions

[Quench b1fdada](https://github.com/DeeStiz/quench/commit/b1fdada6d1ad122480162171ffa2f9fdc15c41a2) and llama.cpp b13718 (`5595b906d`) used the same [IQ2_S target and MXFP4 draft head](nemochonk.md#gguf-companions) at revision `e91443894077fb5c48c426c242fe05e277bf9137`. Both ran on a 48 GiB M5 Max with macOS 27.3. The [eight trials](../benchmarks/nemochonk-mtp-2026-12-26.csv) include every input and output ID.

| Prompt | Quench prompt | llama.cpp prompt | Quench decode | llama.cpp decode | Quench accepted | llama.cpp accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fish arithmetic, 83 IDs | 137 ms | 223 ms | 96.01 IDs/s | 69.18 IDs/s | 151/306 | 138/348 |
| Inventory lookup, 540 IDs | 296 ms | 566 ms | 107.12 IDs/s | 85.87 IDs/s | 164/273 | 161/280 |

One eligible pair per input. Quench ran first in round one, llama.cpp first in round two. Both first-round pairs were excluded because the Mac swapped pages out during the Quench run. All thermal readings were nominal. With the target resident, Quench allocated 33.74 and 33.82 GiB in Metal respectively. The process footprints in the CSV exclude reclaimable mapped weights. The two engines use different memory accounting.

Use the [plain comparison commands and timing boundaries](#december-25-2026-nemochonk-nano-gguf-and-llamacpp) with `--mtp 3` on Quench. Add `--model-draft "$dir/companions/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" --spec-type draft-mtp --spec-draft-n-max 3 -ngld 99 --cache-type-k-draft bf16 --cache-type-v-draft bf16` on llama.cpp. Fresh processes, one greedy request apiece, no prompt reuse, BF16 KV, batch limit 1,024, 256 output IDs. Prompt time ends at the first ID and excludes setup. Decode rate uses the remaining 255 IDs over the engine's decode time.

Each engine exactly repeated its own plain continuations in both rounds. The engines diverged at zero-based output indices 32 and 92. Only Quench finished the requested arithmetic JSON before the cutoff (48 initially, 42 remaining). Both were still reasoning about the inventory. The measurements compare the cost of these continuations. They cannot establish relative answer quality or isolate the effect of drafting across sessions.

**Streaming and SSD.** An initial sampled comparison reused a split prompt on the plain path and rebuilt it in two chunks on the MTP path. The IDs agreed but the final logits differed. [The regression test](../tests/nemochonk_gguf_stream_test.py) reproduced both sets of scores by varying only the prompt splits. With the same splits, all output IDs and final BF16 logits matched for greedy and seeded sampled generation, including after a pause and a separate intervening request. It ran plain and MTP depths 1 and 2 with resident experts, then plain and depth 3 with an 8 GiB pool. The 8 GiB plain path allocated 10.40 GiB in Metal and the 8 GiB depth-3 path allocated 13.89 GiB at 2,048 positions with 64-row chunks.

**Image smoke test.** On the [Quench icon](assets/quench-icon-1024.png), both projectors returned “Orange, blue” for the colors at upper left and lower right. BF16 ran with resident experts and copied drafts. Q8_0 ran with MTP depth 3 and a 20 GiB pool, reading 7,426 experts during prefill and 721 during generation. Both processed 573 prompt IDs and emitted 34 IDs. This checks a single image through the HTTP API. Pixel-level parity with an independent encoder remains unmeasured.

## December 26, 2026 · EXL3 scores against ExLlamaV3

The [seven pinned EXL3 checkpoints](exl3.md) agreed on the top token for
111 of 112 positions on matched histories. The [per-token results](../benchmarks/exl3-scores-2026-12-26.csv)
cover 22,806,528 vocabulary scores, of which 243,713 were exactly equal.
This is a single code completion per model. Every row includes the entire
vocabulary, with no sampling, drafting or EOS cutoff.

| Checkpoint | Same pick | Independent generation | Mean absolute error | Max absolute error | Mean KL |
| --- | ---: | --- | ---: | ---: | ---: |
| Qwen3 0.6B | 15/16 | Diverged at 5 | 0.03421 | 0.24219 | 0.000437 |
| Llama 3.2 1B | 16/16 | Matched | 0.02607 | 0.22046 | 0.000331 |
| Qwen3.5 0.8B | 16/16 | Matched | 0.03003 | 0.28613 | 0.000251 |
| Qwen3 30B-A3B | 16/16 | Replay only | 0.10432 | 2.26953 | 0.000136 |
| Qwen3.5 35B-A3B | 16/16 | Replay only | 0.08674 | 1.60938 | 0.001247 |
| Qwen3.8 27B | 16/16 | Replay only | 0.07582 | 1.55078 | 0.001789 |
| Qwen4 35B-A3B | 16/16 | Replay only | 0.18525 | 2.29297 | 0.006104 |

Qwen3 0.6B failed the strict token check. At step five Quench tied tokens
82 and 9651 at 21.75 in BF16 and chose 82. ExLlamaV3 scored them 21.734375
and 21.828125. Replaying Quench's choices restored matching histories for
the later comparisons. Qwen4 had the largest single-row KL divergence,
0.040719 at step six, where both chose 1331. KL is measured in nats from
the reference distribution to Quench. Steps start at one. Each top gap
is the highest logit minus the second highest, and ties count all maxima.

**Method.** The [dense and Qwen4 captures](#december-25-2026--exl3-on-qwen35-qwen38-and-qwen4)
and [MoE captures](#exl3-on-qwen3-and-qwen35-moe) used the same 544-token
prompt recipe and 16 new tokens. The [reference script](../tests/exl3_reference.py)
verified each file digest and passed exactly those prompt IDs to
[ExLlamaV3 1.7.6](https://github.com/turboderp-org/exllamav3/tree/ae654789ee8e6d836c6f9ff9f9fec0200454c850)
on an RTX 4080 with PyTorch 2.15.0+cu132, Triton 3.9.0 and FP16 KV.
The first 543 IDs filled the cache. Each subsequent input produced one
row, stored as FP32 for comparison with the Metal BF16 scores.

The three small models fit in GPU memory for independent generation
and a separate replay. The four larger ones ran [module by module](exl3.md#measurements-and-the-cuda-reference)
on the supplied histories. The two CUDA modes produced byte-identical
rows on Qwen3.5 0.8B. Cross-module fusion may affect rounding on other models.

## EXL3 on Qwen3 and Qwen3.5 MoE

On the 48 GiB M5 Max, both [published MoE exports](exl3.md) produced
all 14 expected counting IDs from a 67-ID prompt, with one prefill and
again with splits at 32 and 33. A 149-ID prompt repeated the sequence
to exercise prompt copies. Both models accepted 11 of 11 proposed IDs
in the single-chunk test and matched all outputs with both prefill schedules.
The mixed-rate Metal fixture also checked the weighted sum of eight experts
against a scalar reduction on three token rows.

The [four trials](../benchmarks/exl3-2026-12-25.csv) across December 25–26,
2026 used Quench `2f06617f0011ff37bf2eb71cbf2071072d0fd762`, macOS 27.3
and the [same 544-ID settings](#december-25-2026--exl3-on-qwen35-qwen38-and-qwen4)
as the dense and Qwen4 measurements. Each trial ran a fresh process with
drafts off. The second pass reversed the model order. All 16 output IDs
matched each model's separate cold capture. The four trials started and
ended in nominal thermal state with no swapouts.

| EXL3 checkpoint | Median prefill IDs/s | Median decode IDs/s | Metal allocation |
| --- | ---: | ---: | ---: |
| Qwen3 30B-A3B | 104.34 | 50.08 | 15.27 GiB |
| Qwen3.5 35B-A3B | 114.60 | 47.93 | 17.59 GiB |

## Qwen expert comparisons

[All 66 trials](../benchmarks/qwen-experts-2026-12-25.csv) on December 25,
2026, M5 Max 48 GiB, macOS 27.3. The [two text adapters](runtime.md#qwen-experts)
use the same softmax router. We compared Quench `2121955` with `b7866e1`
where supported and mlx-lm `0.32.3.dev8+g0d4d3d04f` (MLX 0.32.5).
The mlx-community 4-bit revisions were
`d388dead1515f5e085ef7a0431dd8fadf0886c57` for Qwen3-30B-A3B and
`1e20fd8d42056f870933bf98ca6211024744f7ec` for Qwen3.5-35B-A3B.

Each process saw the same 2,048 input IDs for its model, a code rename
prompt from `src/tokenizer.c`, then generated 128 greedy IDs. BF16 KV,
2,048-row prompt chunks, no drafting. Fresh processes in alternating
order, with the mlx-lm warmup outside the timer. First ID includes
prefill and excludes loading. Decode measures the following 127 IDs.
Totals are measured separately from the process time.

Medians of three rounds in window 2, with nominal temperature, normal
memory pressure and no swapouts. Each cell lists Quench then mlx-lm.

| Model | First ID (ms) | Decode (IDs/s) | Total (s) | Matching output prefix |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-30B-A3B | 307 / 371 | 171.75 / 131.76 | 1.046 / 1.339 | 45 of 128 |
| Qwen3.5-35B-A3B | 494 / 372 | 185.44 / 141.86 | 1.178 / 1.267 | 128 of 128 |

Each engine repeated its own output. Qwen3 diverged at ID 46, so its
decode timings include different continuations. Qwen3.5 took 122 ms
longer to return the first ID. Shorter replies could favor mlx-lm.

For existing models, Quench reproduced **all 128 baseline IDs** on
dense Qwen3 0.6B, dense Qwen3.5 4B, GLM-4.7-Flash and Llama 3.2 1B.
Window 1 was warm. Its two control rounds suggested slowdowns of 6.7%
on dense Qwen3.5 and 3.6% on Llama. Repeating those comparisons in
window 2 gave 176.70 → 175.79 and 477.38 → 481.36 IDs/s respectively
(mlx-lm 156.80 and 417.96). Qwen3 0.6B and GLM have warm runs only.
These are short regression checks. They do not establish performance on
other prompts or hardware.

Both new models passed copied draft, 512-ID prefix reuse and pause/resume
checks. Separately, feeding the same history for eight steps each after
1, 17 and 529 input IDs gave 21/24 top choices in common with mlx-lm for
Qwen3 and 20/24 for Qwen3.5. One Qwen3 row after 529 IDs exceeded the
0.1 KL divergence threshold between BF16 engines. We repeated the
comparison against a layer-by-layer float32 computation over the same
quantized weights. At step 5 the reference and Quench picked ID 12,
mlx-lm picked 17. KL from float32 was 0.0241 for Quench and 0.0661 for
mlx-lm on that row. All four clear choices (logit margin above 0.5)
in that block agreed with float32. This check covers a different prompt
from the timing run and does not establish identical generation.

## December 25, 2026 · EXL3 on Qwen3.5, Qwen3.8 and Qwen4

The [published text checkpoints](exl3.md) continued a 67-ID counting
prompt with all 14 expected IDs in one prefill and with boundaries at
32 and 33. Qwen4 did so with and without MTP. It accepted eight of eight
proposed IDs in the single-chunk case. Qwen3.5 also passed with copied
drafts enabled, though this prompt elicited no proposals. Synthetic Metal
checks matched the reference across all eight token and n-gram bit rates
and both input layouts for 24 mixed-width expert selections.

[Timing samples](../benchmarks/exl3-2026-12-25.csv) used Quench
`f87593d1f9f55b4014e24c011ecaed42dc291b35` on the 48 GiB M5 Max with
macOS 27.3, greedy decoding, BF16 prefill and KV, capacity 2,048, chunk
1,024, no drafts or reuse. Each fresh process read the first 544 IDs of
`src/scratch_pool.c` followed as needed by `src/row_engine.c`. Prefill
includes the first output ID and excludes load and warmup. Decode covers
the next 15. All 16 output IDs matched a separate full-logit capture in
every trial. The CSV hashes compact JSON ID arrays and separates Metal
allocations from peak process footprint.

| EXL3 checkpoint | Prefill IDs/s | Decode IDs/s | Trials |
| --- | ---: | ---: | --- |
| Qwen3 0.6B | 667.15 | 172.48 | Median of two |
| Llama 3.2 1B | 302.59 | 133.24 | Median of two |
| Qwen3.5 0.8B | 565.55 | 170.00 | Median of two |
| Qwen3.8 27B | 8.48 | 6.48 | One warm observation |
| Qwen4 35B-A3B | 81.50 | 26.84 | One warm observation |

The three small models ran in reverse order on the second pass and
stayed at nominal thermal state. Both large models started and ended
at thermal state 1, outside the comparison criteria. No timed trial
incurred swapouts. These short runs do not measure sustained speed.

## December 25, 2026 · Short verification blocks

[Individual trials](../benchmarks/verification-2026-12-25.csv) on the 48 GiB M5 Max,
macOS 27.3, against the selector in `8adf755`. Two rounds, fresh processes
in reverse order on the second pass, greedy BF16 KV, no prompt reuse.
Medians in IDs/s after the first ID. All IDs matched within each comparison,
including both independent engines. These short trials screen for regressions.

| Model and prompt | Baseline | Candidate | Independent engine |
| --- | ---: | ---: | ---: |
| Glimmer IQ3_S, 512 IDs, plain | 36.08 | 35.70 | llama.cpp 1.2.0 35.56 |
| Glimmer IQ3_S, 512 IDs, DFlash2 with dynamic shuffle | 93.74 | 31.09 | |
| Same with fixed shuffle | 97.00 | 95.66 | |
| LFM3 2B 4-bit, 36 IDs, DFlash2 | 403.41 | 401.60 | |
| Qwen3.8 27B 4-bit, 37 IDs, DFlash2 | 91.24 | 95.78 | plain mlx-lm 31.51 |

Glimmer used the first 512 rename IDs from [projection replay](#december-25-2026-short-projection-replay)
and GGUF revision `910b6e20c9764098ef08b708df2e2be98a3c8394`. The
plain comparison used 64 output IDs and BF16 KV on both engines. The
llama.cpp prompt timer differs from time to first ID. All drafted runs
used 96 output IDs. LFM3 and Qwen3.8 used the code prompts in their
state tests. The Qwen3.8 run stayed at thermal state 1, so all six readings
are excluded from speed claims. mlx-lm used the same setup as projection
replay and no draft. Host pressure stayed normal with zero new swapouts.

**Keep the packed 64-row default.** Both 16-row implementations reproduced
the staged outputs in all 448 comparisons (16 GGUF types, four shapes,
seven widths) and both Glimmer IQ2_S query fixtures. Replacing dynamic
fragment indexing with fixed exchanges removed most of the slowdown.
In the second window the 16-row tile still took 532 and 541 µs of GPU time
at 8 and 16 rows, against 425 and 426 µs for the staged tile (31 paired
replays per width). The fixed tile remains available through explicit
`tile16` replay. Shipping graphs and prewarming keep their previous choices.

**Keep [measured widths](benchmarks.md#measure-greedy-verification-widths)
opt-in.** At position 600 the LFM3 proposal cost 2.66 ms, one plain step
3.86 ms and 16 rows 8.05 ms. At 2,048 the corresponding Qwen3.8 costs were
7.08, 30.39 and 72.58 ms for its maximum of eight rows. On the code prompt
LFM3 accepted 64 of 137 proposals against 64 of 131 originally. Qwen3.8
accepted 79 of 112 in both. Both passed state tests with the profile loaded.
There is no evidence here for changing the default policy.

## December 25, 2026 · EXL3 on the shared decoder

[Qwen3 0.6B](https://huggingface.co/turboderp/Qwen3-0.6B-exl3/tree/c24eb896c739f9dea5801dea865866d940d139e6)
and [Llama 3.2 1B Instruct](https://huggingface.co/turboderp/Llama-3.2-1B-Instruct-exl3/tree/0d6cbb561e8a7b4786eeb56cd51a530389d77678)
ran directly from their [EXL3 files](exl3.md) on the M5 Max. Both have F16
embeddings, 4-bit 3inst projections and a 6-bit head despite the tied
embedding setting. Asked for the capital of France by city name alone,
both answered “Paris” through `quench run` at temperature zero with thinking
off. So did the Qwen3 0.6B MLX 4-bit control.

The [model check](../tests/exl3_model_test.py) fed Qwen3 the numbers 1 through
19 in one 67-ID chunk and again one ID at a time. Both cold runs produced
all 14 expected IDs for “20, 21, 22, 23”. The [kernel check](../tests/exl3_gpu_test.py)
matched the scalar reference within BF16 tolerance on 5,760 outputs. It
covered 3inst at 4 and 6 bits, MCG at 3 and mul1 at 2.5 and 8. Only 3inst
was exercised on published models. No speed or cross-engine logit comparison
was made.

## December 25, 2026: short projection replay

The [selector and replay tool](benchmarks.md#replay-a-short-projection) preserve
the default dispatch. Glimmer layer 1 query projections at 8 and 16 IDs
replayed exactly for MLX oQ4e and GGUF IQ3_S. At eight rows the explicit
row implementation differed at 6 and 8,498 of 32,768 BF16 values respectively.
The GGUF matrix here was IQ2_S. At 16 rows the GGUF control dispatched
the same staged kernel twice (429.0 and 428.3 µs, medians of 15).

[All trials](../benchmarks/projection-replay-2026-12-25.csv), M5 Max 48 GiB,
macOS 27.3. Three rounds of fresh processes per model, rotating the order
of the baseline (`cc984db`), selector and mlx-lm 0.32.3.dev8+g0d4d3d04f
(MLX 0.32.5). The rename prompt from `tools/mlx_lm_compare.py` with
`src/tokenizer.c`, 4,096 prompt IDs and 128 greedy outputs. Quench used
BF16 KV and prefill, chunk 2,048, no autotuning, no drafts. mlx-lm read
the same IDs once before the timed pass. Setup excluded. Medians of all
rounds, tokens/s after the first ID and seconds through the last ID.

| Checkpoint | Baseline | Selector | mlx-lm |
| --- | ---: | ---: | ---: |
| Qwen3.5 4B 4-bit | 172.22 / 1.718 | 173.69 / 1.707 | 153.96 / 1.469 |
| Llama 3.2 1B Instruct 4-bit | 453.80 / 0.466 | 450.79 / 0.469 | 360.78 / 0.546 |
| Glimmer 30B oQ4e | 28.27 / 9.877 | 28.23 / 10.025 | 28.59 / 9.803 |

All Quench replies matched their baseline ID for ID. mlx-lm differed on
Qwen3.5. It reached the first token there in 0.644 s versus 0.976 s with the
selector. Only one Glimmer round stayed thermally nominal. The small shifts
between Quench builds do not establish a speed change.

## December 25, 2026: IQ codebooks with a value to a byte

**Live in the kernels: 3-bit Glimmer needs 16% less time per ID, and is now as fast as llama.cpp and as its own INT4 file.** The IQ types store weights as entries of a codebook, and Quench kept the codebooks packed at 2 or 3 bits a value. For every 16 weights a kernel looked up two or four entries and spread their bits into bytes. The shader compiler now makes the codebooks with a byte for each value (`ggml_book2` and `ggml_book3` in `src/ggml_slices.h`), so an entry is ready to use. The weights are the same, so the output is too.

Muse Glimmer IQ3_S, 1,988 prompt IDs and 128 output IDs, milliseconds per ID. Three processes of each kind in alternating order, and two with the draft:

| | Before | Now | llama.cpp 13368 |
| --- | ---: | ---: | ---: |
| No draft | 32.9, 35.7, 35.7 | 29.2, 29.9, 30.9 | 29.4, 29.6, 30.2 |
| DFlash2 | 16.9, 17.0 | 15.4, 15.5 | not run |
| Prompt | 2.2–3.0 s | 2.2–3.0 s | 2.8–3.1 s |

In an earlier window with a prompt of 404 IDs, INT4 Glimmer took 29.7 ms of GPU time per ID and IQ3_S 28.0, against 34.6 before (medians of two). Qwen3.8 27B IQ3_S went from 25.0 to 23.1 ms with its draft. Without one the two old runs were too far apart (33.8 and 38.5, now 32.1 and 32.7) to give a number.

**By type**, a one-row step of Glimmer with every dispatch timed alone, one sample. The product kernels that didn't change took 7 to 15% longer in the second run, so the gains are not overstated:

| Type | Matrices | Before | Now |
| --- | ---: | ---: | ---: |
| IQ3_XXS | 80 | 11.2 ms | 8.7 ms |
| IQ3_S | 81 | 10.3 ms | 8.7 ms |
| IQ2_S | 32 | 5.0 ms | 2.4 ms |
| IQ2_XS | 17 | 1.6 ms | 1.7 ms |
| IQ2_XXS | 8 | 1.4 ms | 1.3 ms |

**Tried and dropped**, all with the same output:

- **Copying the codebook to threadgroup memory** at the start of each threadgroup: 28.8 to 29.1 ms, against 27.3 to 29.4 from constant memory.
- **Eight SIMD groups to a threadgroup** instead of four: 28.4 and 28.5 ms. With the packed codebooks it was slower, 33.7 and 34.4 against 32.1 and 32.5.
- **IQ4_XS values looked up in pairs**: 2.8 ms for its 16 matrices against 2.4. Within the drift above, so it was left out.
- **Not run: one, two or eight channels to a SIMD group.** The trial kernels were not registered, so those runs failed. The step is no slower than INT4's now, so they were not repeated.

**The gap to llama.cpp was smaller than reported.** The [first comparison](#december-25-2026-the-published-iq3_s-files-of-qwen38-27b-and-muse-glimmer) had 24.5 against 32.5 tokens/s from one run each, not in alternating order and with Glimmer at the end of a hot nine-minute window. In these two windows the same code reached 28 to 31 tokens/s and llama.cpp 32 to 36.

**How it was run.** Quench at `edf3e7f` with and without the change (the earlier window at `0c3938a`), greedy, on the 48 GiB M5 Max with macOS 27.3, in two exclusive windows of 5 and 2 minutes for this part. No thermal warning from `pmset`, swap at 4.9 GiB. [All samples](../benchmarks/iq-codebooks-2026-12-25.csv). `make affine-kernels-gpu-test` passes its 1,995 cases. Not measured: M1 to M4, and the other models with IQ types.

## December 25, 2026: fast math functions in the main shaders

**Dropped: no speed gain.** All shaders but `hc_short.metal` build with `-fno-fast-math -ffp-contract=off` (`STAGE_MATH` in the `Makefile`), which makes `exp`, `rsqrt` and similar functions take their slower, precise forms. This trial built them with `-fmetal-math-mode=safe -fmetal-math-fp32-functions=fast`. Across 42 shader files, calls to precise `exp` fell from 468 to 128 and to precise `rsqrt` from 237 to 21. The explicit multiply-adds stayed the same, 5,408 of each.

GPU time to decode without drafts, median:

| Model | IDs | Runs of each | Strict | Fast | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B-A3B oQ4 | 192 | 4 | 1,487 ms | 1,481 ms | 0.4% faster |
| Qwen3.8 27B 4-bit | 160 | 3 | 4,769 ms | 4,786 ms | 0.4% slower |
| Gemma 4 12B 4-bit | 160 | 3 | 2,517 ms | 2,572 ms | 2.2% slower |
| LFM3-VL 2B 4-bit | 256 | 4 | 988 ms | 987 ms | same |
| Nemotron Lightning 4-bit | 192 | 3 | 1,392 ms | 1,393 ms | same |
| Muse Glimmer INT4 | 128 | 2 | 3,837 ms | 3,918 ms | 2.1% slower |

The rule set before the run asked for at least 1% on Qwen4 or Qwen3.8 and no loss above 1% anywhere. Gemma 4's times rose steadily through its six runs in both libraries, and macOS reported a raised thermal state from there on, so its loss and Glimmer's are probably heat. A gain of 1% would still have shown on the first two. These functions run once per value in norms, activations and softmax, a small part of the work next to the matrix products.

**Drafted Qwen4 is not a gain.** With its default MTP and copies, the fast library took 875 ms against 1,318 ms, because it wrote a different text: 146 IDs copied from the prompt instead of 47, and 67 model steps instead of 118.

The texts parted on every model but Nemotron-H, on Qwen4 at the third ID. Accuracy was not measured, as there was no speed to trade it for.

**How it was run.** Quench at `0c3938a` with two shader libraries, one GPU window on the 48 GiB M5 Max with macOS 27.3 on AC power, 1,500 prompt IDs from `docs/`, greedy, a fresh process per run in the order strict, fast, fast, strict after one discarded run. Swap stayed at 5.0 GiB. [Every sample](../benchmarks/shader-math-2026-12-25.csv) has its output IDs.

**What else could come from the compiler.** Little: on Qwen3.8 and Glimmer the GPU was busy for 98 to 99% of the time spent decoding. That leaves 1 to 2% as the most that `-O3` or link-time optimization of the C code could save, so neither was tried.

## December 25, 2026: ftlc instead of clang

**Not usable for Quench today.** [ftlc](https://github.com/rysana-os/ftlc) 0.4.22 is a new C23 and C++23 compiler. It builds the portable C faster than clang and the results are right, but the programs are mostly slower, and it can't build the engine:

- **Objective-C** is not in its documentation, and 14 source files need it, among them the Metal ones.
- **It links only what it compiled itself**, so its objects can't be joined with clang's.
- **No `arm_neon.h`.** `src/dflash.c` and `src/fish_text.c` need it.
- **macOS** is experimental, without a binary, and its source [doesn't build there](https://github.com/rysana-os/ftlc/issues/4) unpatched.

Token speed would hardly change in any case, because most of that time is spent in Metal shaders.

**Portable C on Linux.** The 74 test and tool programs of `make portable-test`, on an M1 Pro with Linux 7.3, against clang 23.1.5 and GCC 16.1.1. ftlc built 71 of them once it had a `scandir`, which its library lacks. The other three need `arm_neon.h`. All 73 test commands that could run ended with the same exit code as with clang, and `quench check` printed the same plans.

| Seconds, lowest and highest of three | clang `-O2` | GCC `-O2` | ftlc |
| --- | ---: | ---: | ---: |
| 71 programs from scratch | 4.0–4.2 | 6.8 | 2.8–3.0 |
| The same after a change to `src/gguf.c` | 0.40–0.50 | 0.46–0.55 | 1.7–1.8 |
| `build/quench` from scratch | 1.9 | 3.0–3.1 | 0.9–1.1 |
| `build/quench` after that change | 0.27–0.30 | 0.34–0.41 | 0.45–0.48 |

ftlc does its work when it links, so a small change costs a whole program each time. It makes the same code at `-O2` and `-O3`.

| Best time on one core | clang `-O2` | GCC `-O2` | ftlc |
| --- | ---: | ---: | ---: |
| Unpack 4.2 million Q4_K weights | 4.3 ms | 7.5 ms | 7.2 ms |
| Q3_K | 7.4 ms | 8.8 ms | 9.0 ms |
| IQ3_S | 5.5 ms | 20.1 ms | 12.3 ms |
| Load a tokenizer with 30,026 IDs | 19.6 ms | 16.9 ms | 13.4 ms |
| Encode 6.6 MB of text | 125 ms | 134 ms | 124 ms |
| Pick a token, top-k 20, 151,936 IDs | 18 µs | 12 µs | 138 µs |
| Pick a token, no top-k, top-p 0.95 | 218 µs | 268 µs | 313 µs |

Every output was the same. With a top-k, token picking takes 4 to 12 times as long as with clang, which is still as fast without the hand-written NEON code that ftlc skips.

**How it was run.** Quench at `c95d6d3` and jansson 2.15.1 built from source with each compiler, in a sandbox without network, `make -j6`, without `-Werror` because ftlc's `-Wextra` warns about struct padding. The order of compilers was reversed in the second of three rounds, except for picking tokens, which ran twice in one order. Speeds are from `build/logit_sampler_bench` and a small program around `src/ggml_unpack.c` and `src/tokenizer.c`, with a vocabulary trained on this repository. Other jobs on that machine were not stopped, but none was using much of it.

**ftlc can't rebuild itself on arm64.** Built from its source with GCC it compiles itself once, and that result then rejects the same source with 8 errors. Starting from GCC at `-O0` and at `-O1` gave the same bytes, so the fault is in ftlc. The compiler tested here is that result. For the unpacking and tokenizer program it made the same file as the one built with GCC.

Worth another look when it has Objective-C or links foreign objects, and has `arm_neon.h`. Not tested: its stable x86-64 version, macOS, and its profile-guided mode.

## December 25, 2026: NemoChonk Nano GGUF and llama.cpp

[Quench at 25cf6da](https://github.com/DeeStiz/quench/commit/25cf6dae8226ff95c664ae51bc8bbc741e0d6ec6) and llama.cpp b13718 (`5595b906d`) ran the [same GSQ-RCO IQ2_S](nemochonk.md#gguf-files) on a 48 GiB M5 Max, macOS 27.3 (26C62), on AC power. File SHA-256 `b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d`. Quench used the embedded Tekken vocabulary and packed Metal projections and experts. No conversion step.

| Input | Eligible pairs | Quench prompt | llama.cpp prompt | Quench decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fish arithmetic, 83 IDs | 1 | 142 ms | 164 ms | 92.13 IDs/s | 76.04 IDs/s |
| Inventory lookup, 540 IDs | 2 | 311 ms | 486 ms | 91.97 IDs/s | 75.63 IDs/s |

Medians within each input from the [eight trials](../benchmarks/nemochonk-gguf-2026-12-25.csv). Exclude both sides of the first arithmetic pair because the Mac swapped out pages during the Quench process. Every other run had zero swapouts. Thermal readings were nominal and memory pressure was normal at the boundaries. File cache state was uncontrolled. Setup includes prewarming and ends at engine readiness or server health. Quench reported 30.25–30.33 GiB of Metal allocations. Peak process footprint excludes reclaimable file pages and cannot be used to compare total GPU memory.

Each engine started fresh for each request, Quench first for both inputs in round one and llama.cpp first in round two. Both tokenizers reproduced the original Tekken prompt IDs. Both engines took those IDs directly in one chunk with BF16 KV, greedy decoding, no drafts or prefix reuse. Use the CSV's space-separated `prompt_ids` as JSON arrays. The hashes use SHA-256 over Python's default `json.dumps` of each integer list.

```sh
build/quench-generate "$dir" --ids-stdin --tokens 256 --chunk 1024 --no-autotune \
  --mtp 0 --kv-cache bf16 --prefill bf16 --metallib build/stages.metallib
llama-server --model "$dir/$model.gguf" --offline --no-ui --parallel 1 --ctx-size 2048 \
  --batch-size 1024 --ubatch-size 1024 --n-gpu-layers 99 --cache-type-k bf16 \
  --cache-type-v bf16 --cache-ram 0 --ctx-checkpoints 0
```

Run separately in an [exclusive window](benchmarks.md). Use the model and directory from [the download](nemochonk.md#gguf-files). Send the array as `prompt` to loopback `/completion` with `n_predict=256`, `temperature=0`, `seed=42`, `ignore_eos=false`, `cache_prompt=false`, `return_tokens=true` and `stream=false`. Quench allocates input length plus 255 positions. Prompt timing is Quench's `first_id_s` or llama.cpp's `prompt_ms`. Decode counts 255 IDs after the first, divided by `decode_wall_s` or `predicted_ms` in seconds. All runs reached 256 IDs without EOS.

Each engine repeated both of its own outputs exactly. The engines agreed for the first 32 and 92 output IDs respectively, then diverged. The difference in decode rate applies to these continuations. Quench returned 48 fish initially and 42 remaining both times. At the cutoff llama.cpp was still reasoning on that task, as were both engines on lookup (`pending` in the CSV). This test does not establish answer quality or token parity across engines. An additional Quench streaming pass with eight-token copy matching accepted 6 of 21 proposals on arithmetic and 2 of 7 on lookup. All 512 output IDs matched plain Quench.

## December 25, 2026: the published IQ3_S files of Qwen3.8 27B and Muse Glimmer

**Both work, and save memory at the cost of speed.** The 3-bit files of [Qwen3.8 27B](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) and [Muse Glimmer 1.5](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) have the published checksums. They take 3.1 and 2.0 GiB less than the installed 4-bit models and reply more slowly, most of all with a draft.

**Speed and memory** on 48 GiB M5 Max, 128 greedy IDs for a short coding question, a short request for prose and a summary of a long document. [Every run](../benchmarks/gguf-iq3-2026-12-25.csv), with its output IDs:

| | Tokens/s, no draft | Tokens/s, DFlash2 (code, prose, summary) | Long prompt | Metal memory, no draft | With draft |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 27B, IQ3_S | 26.3–30.4 | 58–59, 44, 37 | 5.0 s | 11.1–11.8 GiB | 12.8–13.6 GiB |
| Qwen3.8 27B, 4-bit MLX | 32.5–33.6 | 75, 57, 54 | 4.4–4.5 s | 14.3–15.0 GiB | 15.9–16.7 GiB |
| Muse Glimmer, IQ3_S | 24.5–24.6 | 45, 38, 46 | 5.0 s | 11.4–11.8 GiB | 13.0–13.6 GiB |
| Muse Glimmer, INT4 | 31.9–34.6 | 67, 73, 68 | 4.1–4.2 s | 13.4–13.7 GiB | 15.1–15.6 GiB |

- **Drafts work with a GGUF main model.** For every prompt, the IQ3_S files gave the same 128 IDs with and without the draft. The INT4 Glimmer parted from its own plain reply once, at ID 51 on the coding question. Its wider verify kernels can differ at near ties, and the score there was not recorded.
- **Drafts were trained for other weights.** How much of the gap with drafts comes from fewer accepted IDs and how much from slower checking was not separated.
- **At 65,536 positions**, `quench check` plans 15.8 GiB for Qwen3.8 against 18.9, and 12.6 for Glimmer against 14.6.
- **The tokenizer and chat format** made from the GGUF settings gave the same IDs as the installed models on 2,677 texts and seven chats each.

**Against llama.cpp**, on the coding question without drafts, one run each. [Glimmer has caught up since](#december-25-2026-iq-codebooks-with-a-value-to-a-byte):

| | Quench, tokens/s | llama.cpp, tokens/s | Replies |
| --- | ---: | ---: | --- |
| Qwen3.8 27B | 26.3–30.4 | 30.9 | The same text for all 128 IDs |
| Muse Glimmer | 24.5 | 32.5 | Part after 30 characters |

Quench answers the short prompts sooner (0.10 and 0.21 s against 0.33 and 0.35 s). The scores where Glimmer's replies part were not recorded, so it is not known whether that is a near tie. Both go on sensibly.

**Tasks.** Parts of the [suite](evaluation.md) at temperature 0, chosen to fit the time, with DFlash2 drafts for both files of a model. The installed models ran on the live server.

| | Tasks | 4-bit passed | IQ3_S passed | Output IDs | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 27B, thinking off | 59 | 29 | 31 | 1,634 and 2,575 | 97 and 102 |
| Qwen3.8 27B, low effort | 7 | 7 | 7 | not compared | 63 and 84 |
| Muse Glimmer, low effort | 51 | 51 | 51 | 9,027 and 9,068 | 109 and 148 |

Without thinking, Qwen3.8 lost one task and won three (McNemar p = 0.63). The Glimmer tasks are ones the INT4 model passes, so they could only show a loss. The low-effort run of Qwen3.8 stopped after 7 of 16 tasks when its time was up. Fewer than about six changed tasks would not be seen, so these sets rule out a large loss and not a small one.

**How it was run.**

- **Builds.** Quench at `5631999`, llama.cpp build 13368 (`7b923e60a`), macOS 27.3, in one exclusive GPU window of 9 min 41 s.
- **IQ3_S weights.** Qwen3.8 at revision `b00a77081c17303af762b6166ebfe0f07d0bfc90`, SHA-256 `64b53b64c7aa39f20a7e54bd80582fe595b1d745624ee8a72e92508c0326d810`. Glimmer at `910b6e20c9764098ef08b708df2e2be98a3c8394`, `646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5`.
- **4-bit weights.** `Qwen3.8-27B-4bit`, `model.safetensors.index.json` SHA-256 `13b840162b4cb35c66fef7df072f7dbb4717908204364f5e5d9f9655a2758fa8`, and `Muse-Glimmer-1.5-30B-INT4`, `c1dc3841b27efd919ea124e048b4222a1091caa250a2caf1ade50bc515a804c0`. Drafts: `Qwen3.8-27B-DFlash2` and `Muse-Glimmer-1.5-30B-INT4-assistant`.
- **Prompts**, in each model's chat format, for Qwen3.8 with thinking off: `Write a Python function that merges overlapping intervals, with a docstring and three tests.`; `Explain in three paragraphs why the sky is blue and why sunsets are red.`; and the first 9,000 characters of `docs/runtime.md` at `0694c8d`, a blank line and `Summarise the document above in five bullet points.` They have 29, 29 and 3,062 IDs for Qwen3.8 and 158, 157 and 2,998 for Glimmer.
- **Settings.** `quench-generate --ids-stdin --tokens 128 --no-autotune`, and `--dflash` with the draft: a chunk of 2,048, BF16 prompts and cache. `llama-completion --temp 0 -no-cnv -c 4096 -b 2048 -ub 2048`. Each run is a new process.
- **Order.** IQ3_S, 4-bit, IQ3_S with draft, 4-bit with draft, for each prompt. Only Qwen3.8's coding question ran a second time, in the opposite order, and its slowest plain run (26.3) is from there.
- **Timing.** Decode is 127 IDs over the time after the first one, and for llama.cpp its own `eval time`. Loading is not in either.
- **State.** The thermal level was 0 at the start and 1 from the third prompt on. Swap in use fell from 7.0 to 6.8 GiB.

Not tested: the IQ2_XS files, the files with the model's own draft layer (`-mtp`), Glimmer and Qwen3.8 from GGUF on an M1 to M4, and why Glimmer is slower than llama.cpp.

## December 25, 2026: Qwen3.8 27B from GGUF

**Built, for memory.** The engine for Qwen3.5 and Qwen3.8 reads GGUF files with a type of its own for each matrix, such as the GSQ-RCO files of [Qwen3.8 27B](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF). All large matrices stay packed as they are in the file, the embedding and the output head too. Only two small matrices of each linear-attention layer (48 rows) become 8-bit codes, if they are packed at all. One-row decode steps and verify blocks have kernels for all 16 types, with the norms and gates inside the products as for MLX files.

**The published IQ3_S file [has run since](#december-25-2026-the-published-iq3_s-files-of-qwen38-27b-and-muse-glimmer).** This section is from before that. From their headers, the weights take 11.0 GiB (IQ3_S) and 7.8 GiB (IQ2_XS) without the model's own draft layer, which Quench doesn't load. The 4-bit MLX file takes 14.1.

**Tested on four layers.** The first four layers of `mlx-community/Qwen3.8-27B-4bit`, three with linear attention and one with full attention, in three files: MLX as published, all large matrices in Q8_0, and a mix of 15 types, among them all eight IQ types. The reference is an FP32 pass of mlx-lm's code on the CPU over the weights of the same file. The texts have 35, 814 and 2,341 IDs, of which the last 9, 65 and 65 positions are scored. On 48 GiB M5 Max with macOS 27.3:

| Weights | Mean KL, decode kernels | Mean KL, `QUENCH_QWEN35_DECODE=rows` | FP32's top ID |
| --- | ---: | ---: | ---: |
| MLX, 4-bit | 0.000019–0.000025 | 0.000028–0.000035 | 139 of 139 |
| GGUF, Q8_0 | 0.000018–0.000021 | 0.000025–0.000038 | 139 of 139 |
| GGUF, 15 types | 0.000018–0.000019 | 0.000028–0.000031 | 139 of 139 |

- **The file is read as llama.cpp reads it.** On the same texts its scores after the last ID differ from the FP32 pass by a KL of 0.00004 to 0.00007 (Q8_0) and 0.0003 to 0.0004 (15 types).
- **The order of the value heads** is what a converter changes in this model: it puts heads that share a key head 16 apart instead of side by side. Rows of packed types can't all be moved, so the recurrence reads the other order. The test would show a mistake there: with the heads in the wrong order the FP32 pass moves by a KL of 0.04 to 0.07.
- **Four layers are not a language model.** They answer every prompt with spaces, so equal top IDs say little, and neither do the 96 equal IDs with and without copied drafts. That a verify block gives each row the bits of a one-row step is held by `make qwen35-step-test`, for every type.
- **Chunks of 256 and 2,048** gave the same KL to six digits. With the kernels for M1 to M4, run on the M5, it was 0.000017 to 0.000027.
- **Speed of the four layers**, 256 IDs, one run each: 306 IDs/s in 4-bit MLX, 293 with the 15 types and 151 in Q8_0. On the row kernels 285, 279 and 139.

**The tokenizer and chat format match.** The settings in the published IQ3_S file gave the same 1.3 million IDs as `tokenizer.json` on 2,677 texts, and the same prompts and thinking levels. Only the chat template tells Qwen3.8 from Qwen3.5, so Quench now looks for it in the GGUF file too.

**Nothing changes for other files.** Ornith-1.5 9B and Qwen3.8 27B in 4-bit gave the same 96 IDs as `main` after 2,477 prompt IDs, at 104 and 33.4 IDs/s against 102–104 and 32.6–33.4 (two runs each), and Qwen3.8 27B with its DFlash2 draft did in one run.

Not tested: a real M1 to M4, and files from converters that join `attn_qkv` with `attn_gate` or `ssm_beta` with `ssm_alpha`. Quench refuses those and names the tensor.

## December 25, 2026: IQ types, and Muse Glimmer from GGUF

**Built, for memory and not for speed.** Quench reads all eight IQ types of ggml, from IQ1_S to IQ4_XS, and has kernels for whole matrices in every packed type, not only for experts. Muse Glimmer 1.5 is the first dense model on them. That covers the types in the GSQ-RCO files of [Muse Glimmer](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF), which mix 11 and 13 of the 16.

**The published IQ3_S file [has run since](#december-25-2026-the-published-iq3_s-files-of-qwen38-27b-and-muse-glimmer).** This section is from before that. The two files are 10.2 GiB (IQ2_XS) and 12.5 GiB (IQ3_S), of which 2.5 GiB is a BF16 embedding that Quench holds at 8 bits. From their headers that leaves about 9.1 and 11.3 GiB of weights, against 13.4 for the INT4 file. The tests below use the first and fourth layer of the INT4 model as a model of two layers, one with a sliding window and one without.

**Speed.** Products of one matrix on 48 GiB M5 Max with macOS 27.3, against the 4-bit MLX kernels. Medians of eight samples (four at 512 rows) in alternating order, after one that is left out, with random weights and no thermal warning. [All samples](../benchmarks/ggml-dense-2026-12-25.csv):

| Type | Bits | 5,120 × 17,408, 1 row | 3 rows | 512 rows | 6,656 × 19,968, 1 row | 3 rows | 512 rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 8.5 | 0.50× | 0.57× | 0.92× | 0.53× | 0.59× | 0.92× |
| Q6_K | 6.56 | 0.64× | 0.72× | 0.86× | 0.68× | 0.76× | 0.86× |
| Q4_K | 4.5 | 0.94× | 0.91× | 0.96× | 0.98× | 0.97× | 0.97× |
| IQ4_XS | 4.25 | 0.94× | 0.84× | 0.92× | 1.00× | 0.89× | 0.92× |
| Q3_K | 3.44 | 1.06× | 0.86× | 0.92× | 1.12× | 0.91× | 0.82× |
| IQ3_S | 3.44 | 0.91× | 0.75× | 0.92× | 0.97× | 0.80× | 0.76× |
| IQ3_XXS | 3.06 | 0.82× | 0.71× | 0.92× | 0.87× | 0.75× | 0.77× |
| Q2_K | 2.63 | 1.33× | 0.97× | 1.02× | 1.45× | 1.03× | 0.91× |
| IQ2_S | 2.56 | 0.94× | 0.77× | 0.94× | 0.99× | 0.81× | 0.94× |
| IQ2_XS | 2.31 | 0.93× | 0.78× | 0.96× | 0.99× | 0.83× | 0.96× |
| IQ2_XXS | 2.06 | 0.90× | 0.77× | 0.96× | 0.95× | 0.81× | 0.95× |

- **Faster since**, with [another form of the codebooks](#december-25-2026-iq-codebooks-with-a-value-to-a-byte). These numbers are from before.
- **The IQ types are never faster than 4-bit MLX weights**, though they read up to 54% fewer bytes. Looking up each group of weights in a grid takes the time that saves. Q2_K and, for one row, Q3_K are faster, but these files use them for less than a fifth of their matrices.
- **For a whole model**, [the IQ3_S file](#december-25-2026-the-published-iq3_s-files-of-qwen38-27b-and-muse-glimmer) decodes at 71 to 77% of the INT4 file's speed. With 2 to 5 rows, as in a drafted step, a product in an IQ type takes 3 to 40% longer.

**Checked on the GPU.** `make ggml-experts-gpu-test` compares the five expert kernels of all 16 types with exact products, on both shader libraries: at most 0.50% of the largest value. `make affine-kernels-gpu-test` does it for whole matrices of 1 to 130 rows and for SwiGLU.

**Checked on the CPU.** The decoder gives ggml's values on a million weights of each type, except for the sign of some zeros. The tokenizer from the GGUF settings gave the same 1.2 million IDs as `tokenizer.json` on 2,672 texts, and the rendered chats were the same.

**The two-layer model** in INT4 as published, with all matrices in Q8_0, and with every IQ type somewhere. The reference is an FP32 pass on the CPU over the same weights. The texts have 23, 845 and 3,545 IDs, of which the last 17, 33 and 33 positions are scored:

| Weights | Mean KL, Quench | FP32's top ID |
| --- | ---: | ---: |
| INT4 | 0.00039–0.00043 | 76 of 83 |
| GGUF, Q8_0 | 0.00064–0.00081 | 75 of 83 |
| GGUF, IQ types | 0.00066–0.00084 | 75 of 83 |

- **The file is read as llama.cpp reads it.** On the first two texts, with a start token in front, its scores differ from the FP32 pass by a KL of 0.0003 to 0.0017, on both GGUF files. The FP32 scores of the Q8_0 file and of the INT4 weights it was made from differ by 0.0002, so heads, norms and scales are where they belong.
- **Chunks of 256 and 2,048** gave the same bytes. Copied drafts gave the same 96 IDs as plain decoding.
- **Not explained:** why GGUF is a little further from FP32 than INT4 is. The 8-bit embedding, made from BF16 values, is one difference between the files.

**Nothing changes for other files.** Qwen4 in oQ4 and Q3_K and Glimmer in INT4 gave the same 96 IDs as `main` after prompts of 2,477 and 2,146 IDs, at the same speed in one run each.

Not measured: a real file, its memory and speed, drafting with Meta's assistant, and any M1 to M4.

## December 25, 2026: the published Qwen4 Q3_K file

**It works, and saves 5 GiB without a loss that the task suite can see.** The 16.6 GB main file of the Q3_K build of [Qwen4 GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) has the published checksum. Its n-gram table was not downloaded: the one used holds the installed model's 4-bit rows, packed again as Q8_0 behind the published header, so both models read the same rows.

**Tasks.** The [full suite](evaluation.md) at low effort and temperature 0, with the same DFlash2 draft and server settings. The installed model ran on the live server.

| | Installed oQ4 | Q3_K |
| --- | ---: | ---: |
| Passed, of 71 | 62 | 64 |
| Output IDs | 26,580 | 27,755 |
| Seconds | 106 | 130 |

Four tasks changed to a pass and two to a failure (McNemar p = 0.69), so this shows no difference in either direction. Fewer than about six tasks would not be seen. The installed model is also an abliterated one, so more than the packing differs. The draft was trained for the installed weights, and it is not known how much of the 24 seconds comes from that, from longer replies or from a server that had just started.

**Speed and memory** on 48 GiB M5 Max, one run each of 96 greedy IDs for six prompts of 5 to 3,050 tokens:

| | Decode, tokens/s | Metal memory |
| --- | ---: | ---: |
| Installed oQ4, MTP drafts | 125–270 | 20.3–21.4 GiB |
| Q3_K, MTP drafts | 135–281 | 15.1–16.3 GiB |
| Q3_K, no drafts | 110–121 | 14.6–15.8 GiB |
| llama.cpp 13368 on the same files, no drafts | 80–86 | not measured |

**How it was run.** Every sample is in [the CSV](../benchmarks/qwen4-gguf-2026-12-25.csv), in the order they ran.

- **Builds.** Quench at `a573276`, llama.cpp 1.2.0 build 13368 (`7b923e60a`), macOS 27.3, in an exclusive GPU window.
- **Q3_K weights.** Revision `5b8788d17dd22efd7ba0b78c05ac2d02ce35a121`, main file SHA-256 `9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5`. The n-gram file made here is `92813c3629364e4b98c75436cb16b4e198bb9979912cdc40f277d07f11e24c8a`.
- **oQ4 weights.** `Qwen4-35B-A3B-abliterated-oQ4-mtp`, `model.safetensors.index.json` SHA-256 `39da622cc8b059fd947c574cedde7a3c9b825eb5378ff15cc75e1cb7c976de14`.
- **Prompts**, without a chat template: `The capital of France is`; `def fibonacci(n):` with the docstring `"""Return the n-th Fibonacci number."""`; `The lighthouse keeper had not spoken to anyone for eleven days when`; `Die wichtigsten Unterschiede zwischen Butter und Margarine sind`; the first 6,000 characters of `src/gguf.c`; and the first 9,000 of `docs/runtime.md`, a blank line and `In summary, the document above says that`. Both files are at `a573276`.
- **Settings.** `quench-generate --ids-stdin --tokens 96 --no-autotune`, so a chunk of 2,048, BF16 prompts and cache, and depth-2 batched MTP with copied drafts, or `--mtp 0`. `llama-completion --temp 0 -no-cnv -c 8192 -b 2048 -ub 2048`. Each run is a new process with an empty context.
- **Timing.** Decode is 95 IDs over the time after the first one, and for llama.cpp its own `eval time`. Loading is not in either.
- **Limits.** One sample each, in a fixed order: Q3_K without drafts, Q3_K with, oQ4, and llama.cpp after all of those. Prompt times are not compared, because the first run of a prompt reads its n-gram rows from the SSD. Thermal state, swap and the complete output IDs were not kept. The numbers show that the speeds are close, not which model is faster.

llama.cpp has MTP drafts too, which were not timed. Loading takes 4.6 s with the file in the file cache.

**Replies against llama.cpp.** One of the six is the same to the end. The others part after 2, 22, 32, 89 and 113 characters, and both versions read as sensible continuations except one of llama.cpp's, which turns "The capital of France is" into a quiz. The scores at those places were not recorded, so it is not known whether they are near ties.

`quench run` and the server work with the file, with tools and prompts of 6,000 tokens in the suite.

## December 25, 2026: Qwen4 from packed GGUF files

**Built.** Qwen4 runs from GGUF files of mixed types, such as the GSQ-RCO builds. The experts stay in the file's mapping. New kernels read them in Q2_0, Q4_0, Q8_0 and Q2_K to Q6_K, with the same arguments and in the same places of the graph as the 4-bit MLX ones, so drafting, verification and prompts work alike. The kernels for prompts are instances of the existing templates, so M1 to M4 have them too. Every other matrix becomes what the oQ4 model has: 8-bit codes, and 6-bit ones for the output.

**The file it was tested with** is not the published one, which is a 16.6 GB download. It has that file's header, so the same type for each of 1,044 tensors, and weights from the installed oQ4 model that ggml packed again. llama.cpp opens it too. Packing 4-bit weights again to 3 and 2 bits loses more than packing the original ones, so its replies say nothing about the quality of GSQ-RCO.

**Speed and memory** on 48 GiB M5 Max with macOS 27.3, one run each of 96 greedy IDs. The prompts have 5, 15 and 3,052 tokens:

| | Decode, tokens/s | Metal memory |
| --- | ---: | ---: |
| Installed oQ4, drafts | 210, 218, 227 | 20.3–21.4 GiB |
| GGUF, drafts | 217, 206, 226 | 15.1–16.3 GiB |
| GGUF, no drafts | 128, 127, 120 | 14.6–15.8 GiB |
| llama.cpp 13368 on the same file, no drafts | 87, 88, 81 | not measured |

The 3,052 tokens were read in 0.60 s, as with the installed model (0.61 s), and in 1.75 s by llama.cpp. The first run with that prompt took 1.96 s, because it read its n-gram rows from the SSD. On the kernels for M1 to M4, which the M5 can run too, it decoded 182 tokens/s with the same 32 IDs.

**Loading takes 4 s** with the file in the file cache, against 0.4 for the installed model, because 2.7 GiB of codes are made each time. The first loads took 6 to 8 s, against 2 to 6.

**Checked.** `make ggml-experts-gpu-test` compares the five kernels of each type with exact products, on both shader libraries: the largest error is 0.50% of the largest value, which is BF16 rounding. The installed model gives the same IDs as before on all three prompts. Drafts change nothing on the short prompts. On the long one the reply parts from plain decoding after 64 IDs, [as it can at near ties](qwen4.md#checking-seven-or-eight-tokens). Against llama.cpp on the same file, the reply to the second prompt is the same to the end (253 characters). The first parts after 122 characters, at the choice of the next country in a list. The third parts after 19, "supports" against "covers", where the installed model also says "supports".

**What the change of format costs**, measured on 1,024 rows of the published file, relative to the weights as ggml unpacks them:

| Matrix | Codes | Added error |
| --- | --- | ---: |
| Output (Q6_K) | 6 bits, 64 inputs a scale | 2.28% |
| The same | 8 bits, 64 | 0.59% |
| Embedding (BF16) | 8 bits, 64 | 0.57% |
| Linear attention output (Q8_0) | 8 bits, 64 | 0.67% |
| Shared expert, down (Q8_0) | 8 bits, 128 | 0.86% |

The output keeps 6 bits because the draft and score kernels read that format, which the installed model has too. An 8-bit output would need its own ones and 121 MiB more.

Not tested here: a real M1 to M4. The published weights, `quench run` and the server [came next](#december-25-2026-the-published-qwen4-q3_k-file).

## December 25, 2026: packed GGUF weights as 8-bit codes

**Built.** While a GGUF model loads, matrices packed as Q8_0, Q4_0, Q2_0 or Q2_K to Q6_K become MLX affine matrices of 8 bits with a scale and a bias for 64 inputs. The planner, the binder and the kernels then see an ordinary 8-bit MLX model, on M1 to M5 alike. A family turns it on in its table, and Qwen3 has it.

**Why not kernels for each type.** ggml has a different layout for each type, and every kernel would exist for the M5's matrix units and for older chips. Those are worth it for Qwen4's experts, which would not fit in memory at 8 bits, and for little else. The price is memory: a Q4_K_M file of 397 MB takes 633 MB.

**What it costs in accuracy.** For Qwen3 0.6B, against the BF16 weights that the files were packed from:

| File | Error from packing | Added by the 8-bit step |
| --- | ---: | ---: |
| Q8_0 | 0.54% | 0.53% |
| Q4_K_M | 3.81% | 0.52% |

Both are root mean squares over all matrices, relative to the weights. The BF16 file had been widened from a 4-bit one, which makes the packing error of Q4_K_M smaller than usual.

**Checked.** The decoder of the packed types gives the same values as ggml's own on 8 million weights each, and `make gguf-model-test` keeps a hash of ggml's values for every type. Greedy replies of 64 IDs from both files, made with `llama-quantize`, to prompts of 5, 13 and 3,021 tokens agree with llama.cpp on the same file for 85 to 320 characters. Two of the six are the same to the end. The others part in the middle, as the BF16 file also does from llama.cpp on two of the three.

**A bug this found.** `llama-quantize` writes every shape with four dimensions, the unused ones as 1. The loader took the last one for the rows, so it misread every file made with that tool. Files straight from the converter, and the published Qwen4 ones, have no such dimensions.

Not measured: speed, and a Qwen3 larger than 0.6B.

## December 25, 2026: Qwen4's n-gram table from GGUF

**Built.** The engine reads the table from GGUF in Q8_0 (136 bytes a row, 21.8 GB) and BF16 (256 bytes, 41.0 GB), the two builds that exist. GGUF has one tensor of whole rows where other exports have shards with separate scales, so a row is one read instead of three. The hash constants come from the file's settings. The width of a row picks the buffer size and the kernel. The converter folds the table's scale into the values, so these rows need none.

**The installed 4-bit table holds the same rows.** The hash constants, the head sizes and the 160,003,584 rows are the same as in the installed Qwen4. The first 480 rows of the real Q8_0 file, a 64 KB download, differ from the installed ones by 8% of their size (cosine 0.997), as expected from 4-bit rounding. A test of the packed weights can therefore make its table from the installed one instead of downloading 22 GB.

**Checked.** The reader accepts the real file's header and places the table exactly up to the end of the file. The graphs for the installed format are the same as before, operation by operation, on synthetic models. `make ple-rows-gpu-test` compares both kernels with exact values.

Not tested: a reply with a GGUF table. The rest of such a model was packed in types that had no kernels [until later that day](#december-25-2026-qwen4-from-packed-gguf-files).

## December 25, 2026: reading GGUF models

**Built.** A folder with a GGUF model works like any other model folder for the families that have [a table](adding-a-model.md#a-family-from-gguf), Qwen3 and Qwen4 so far. At this point only Qwen3 in BF16 ran.

**Renaming tensors is not enough.** For Qwen4, llama.cpp's converter also joins projections that read the same input, puts the 32 value heads in another order, adds 1 to the norms stored around zero and keeps `A_log` as `-exp(A_log)`. A loader that only renamed would open the model and answer wrongly.

**Checked against the real file.** From the Q3_K build of [Qwen4 GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) only the header and 55 small tensors (17 MB) were downloaded, from layers 0 to 3, the draft layer and the output.

- **Tensors.** All 1,044 get a name and a shape. The 40 unpacked ones from layers 0 to 3 and the output that were compared, covering every change above, are the original weights bit for bit, except one value of 8,192 in one norm, which is off by rounding. A Q8_0 output projection, whose heads are reordered by column, is within 0.8% of the original.
- **The draft layer differs** by 1 to 10% in its norms and 33% in one gate. The authors ship a changed draft layer, so this can't show whether those tensors are read correctly. They use the same flags as the others.
- **Tokenizer and chat.** 1,334 texts of source code, prose, many scripts, emoji and random characters, each with and without special tokens and 1.3 million IDs together, gave the same IDs as the installed Qwen4, apart from a text that spells out `<|reserved_token_248300|>`, a name that Quench gives to unused IDs. The rendered chats were the same too, with tools and reasoning. For Qwen3, all were the same.
- **Speed.** `quench check` takes 0.24 s on the 12 MB header, which it reads several times.

**From end to end.** Qwen3 0.6B, widened from its 4-bit file to BF16, gave the same 64 IDs from GGUF and from safetensors on prompts of 5, 13 and 3,021 tokens. llama.cpp wrote the same text for the second. For the first it chose "." where Quench chose ",", whose scores in FP32 are 18.53 and 18.47, closer than BF16 can tell apart. For the third it parted after 48 characters, which was not looked into.

Not tested: a real GGUF file of Qwen3 made by llama.cpp's converter, Qwen4's packed tensors apart from that projection, the index and draft projections that are joined or split, and any run of a packed model.

## December 25, 2026: 3-bit GGUF experts

**Fast enough to support**, and [built since](#december-25-2026-qwen4-from-packed-gguf-files). GSQ-RCO files are GGUF files with a different type for each tensor ([Qwen4](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), and also Muse Glimmer, Inkling-2 and Qwen3.8 27B). Quench could not run GGUF then. The question was whether Qwen4 would decode more slowly from them, as it did from [trellis files](trellis.md).

**What a file holds.** The header of the Q3_K build, which its authors recommend, has 59% of the expert weights in Q3_K, 35% in Q2_K and the rest in Q2_0 and Q5_K. Its draft layer uses Q4_K. Both of the large types keep 256 weights in a block of 16 groups, each with its own scale. Q3_K takes 3.44 bits a weight and Q2_K 2.63, against 4.5 for our 4-bit format with its scales. The other large matrices are Q8_0.

**The trial.** `tools/gguf_experts.metal` reads both types as the file stores them, without repacking. `tools/gguf_experts.m` runs them and the engine's own 4-bit kernels on synthetic weights of the real size: gate, up and down products for eight random experts a token over 40 layers, and the gate and up products of a prompt on the matrix units. On 48 GiB M5 Max with macOS 27.3, medians of 61 samples in alternating order, with 10th to 90th percentiles and no thermal warning:

| GPU time | 4-bit MLX | Q3_K | Q2_K |
| --- | ---: | ---: | ---: |
| Decode step, 1 row | 1.20 ms (1.18–1.33) | 1.16 (1.15–1.28) | 0.93 (0.93–0.95) |
| Decode step, 4 rows | 4.01 ms (3.91–4.18) | 3.81 (3.79–3.96) | 2.91 (2.90–3.04) |
| Decode step, 6 rows | 5.91 ms (5.73–6.32) | 6.19 (5.69–6.53) | 4.76 (4.36–4.98) |
| Prompt layer, 512 tokens | 0.89 ms (0.84–0.96) | 0.88 (0.83–0.94) | 0.70 (0.66–0.75) |
| Prompt layer, 2,048 tokens | 1.56 ms (1.47–1.67) | 1.67 (1.54–1.82) | 1.58 (1.48–1.73) |

- **Q3_K is as fast as 4-bit, not faster.** It reads 24% fewer bytes, and unpacking takes up what that saves. Q2_K is 20 to 27% faster in decode.
- **For the whole build the gain is small.** Weighted by the mix above, with the other types counted as 4-bit, the experts would take 4 to 12% less time. They are [27 to 28% of a decode step](speedup-candidates.md#qwen4), so a step would be 1 to 3% shorter. That is an estimate.
- **The reason to support it is memory.** The build's weights take 16.1 GB by its authors' count, 1.0 of them a BF16 embedding, against 21.0 GB for the language model in our oQ4 file.
- **The products are right.** ggml quantized and decoded the weights of a separate check. All three products of each format differed from FP64 ones by at most 0.9% of the largest value, which is BF16 rounding, and the engine's 4-bit kernels by 0.7%.

Not measured: the down product of a prompt, Q2_0, Q4_K, Q5_K and Q8_0, the IQ types, fallback kernels for M1 to M4, and any real file. Build with `make build/gguf_experts` and run it with `quench-build gpu --consumers-paused -- build/gguf_experts LIBGGML_BASE`.

## December 25, 2026: conversation memory that grows

**In use for Muse Glimmer and Qwen4.** The key-value cache used to be in memory for the longest conversation a model may have, from the first request. Metal 4 can give a buffer its memory in pieces instead, without a copy. The synthetic measurements came first, then the real models, [Muse Glimmer](#growing-memory-on-muse-glimmer) and [Qwen4](#growing-memory-on-qwen4).

**What was in use.** `vmmap` on the live server, 48 GiB M5 Max, macOS 27.3, BF16 KV, 131,072 positions. After one request of 28 prompt and 60 output tokens, Qwen4's twenty 128 MiB buffers were 2.50 GiB resident out of 2.50. Glimmer's twenty-six 64 MiB ones were 1.62 GiB out of 1.62, after 147 and 60 tokens. The table has the cache as `quench check` plans it:

| Model | 131,072 positions | 65,536 | 32,768 | 8,192 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 oQ4 | 3.19 GiB | 1.59 | 0.80 | 0.20 |
| Muse Glimmer INT4 | 1.62 GiB | 0.81 | 0.41 | 0.10 |
| NemoChonk, converted | 1.13 GiB | 0.56 | 0.28 | 0.07 |

So starting at 32,768 positions would leave 2.4 GiB free on Qwen4 and 1.2 on Glimmer until a conversation grows past that. In this Mac's server log, 75% of 2,415 Qwen4 requests and 83% of 98 Glimmer requests stayed below it. The log includes tests.

**Growing in place.** A placement sparse buffer (`newBufferWithLength:options:placementSparsePageSize:`) keeps its address and length, and `updateBufferMappings` adds memory from a heap. A synthetic probe used 24 buffers of 128 MiB with two heads each, as Qwen4 stores its keys. It filled a quarter, then doubled that. Medians of 25, each arm run twice per process. The first 16 KiB run followed a plain one whose memory was still being freed, so its memory is from the second run:

| Buffers | Memory for a quarter, then half | Read all | Random rows | Adding 0.75 GiB |
| --- | ---: | ---: | ---: | ---: |
| Plain, as now | 3.00 GiB, always | 1.82–1.83 ms | 4.84–4.85 ms | 73 ms, new buffers and a CPU copy |
| Sparse, 16 KiB pages | 0.75, 1.50 GiB | 1.82 ms | 4.84 ms | 32–33 ms |
| Sparse, 256 KiB pages | 0.75, 1.50 GiB | 1.83–1.84 ms | 4.84 ms | 25–27 ms |

- **The buffer has to be private.** Metal stops the process when a sparse buffer is shared. A shared heap can still back a private sparse buffer, and a plain buffer on that heap gives the CPU the same memory. Data stayed right after growing, and CPU and GPU saw each other's writes. Metal's API validation accepted it. Saving and restoring conversations needs this second view, whose addresses follow the heap and not the cache.
- **It needs macOS 26.4 and `supportsPlacementSparse`.** Other Macs keep plain buffers.
- **It does not allow longer conversations.** The memory plan still has to hold the longest one. What it frees is for other apps, or for [experts from the SSD](ssd-experts.md) while a conversation is short.

Not measured: other models, and any Mac but the M5 Max. The idea came from [an article on Glimmer on an M3 Max](#december-25-2026-an-article-on-muse-glimmer-on-an-m3-max), whose engine copies to a larger buffer.

### Growing memory on Muse Glimmer

Its 13 global layers start with memory for 16,384 positions and double up to the capacity ([how it works](muse-glimmer.md#memory-for-long-conversations)). [`tests/growing_kv_gpu.py`](../tests/growing_kv_gpu.py) runs seven requests on the INT4 checkpoint with its draft model, INT8 prompts, 131,072 positions and three saved conversations, once with growing memory and once with `QUENCH_GROWING_KV=off`. They grow during a reply and during a prompt, pause and continue a reply, shrink twice and restore saved conversations longer than the one before. Every output ID, reused length and draft count was the same, greedy and sampled.

| After | All at the start | Growing |
| --- | ---: | ---: |
| 16,600 positions | 17.27 GiB | 16.05 |
| a 300-token prompt | 17.27 GiB | 15.85 |
| 33,800 positions | 17.27 GiB | 16.46 |

The table has Metal's allocated bytes, model included. Growing to 32,768 positions took 10 to 11 ms, from there to 65,536 20 ms, and both at once 25 ms.

**Speed did not change.** In that test the growing run came second and read its prompts 5 to 8% more slowly. Alternating fresh processes showed that this was the order: over six runs each of a 14,000-token prompt and 300 tokens, prompts took 10.77 s against 10.79 and replies 3.79 against 3.80. Single prompts ranged from 9.7 to 11.8 s as the Mac warmed up. Pages of 256 KiB were no clear gain (10.96 and 3.66 s over four runs), so the pages are 16 KiB, which fit any capacity.

### Growing memory on Qwen4

The keys, values and index keys of its 10 attention layers grow, and those of the draft head when it is used ([how it works](native-engine.md#memory-for-long-qwen4-conversations)). They are all but about 0.09 GiB of the BF16 cache. `tests/growing_kv_gpu.py` now runs ten requests and one saved conversation, on the abliterated oQ4 at 131,072 positions, in fresh processes. With BF16 and the r12 DFlash2 draft it ran twice each way in mirrored order, and with NVFP4 and the MTP head once. Every output ID, reused length and draft count was the same. Metal's allocated bytes, model included:

| After | BF16, all at the start | BF16, growing | NVFP4, all at the start | NVFP4, growing |
| --- | ---: | ---: | ---: | ---: |
| 16,600 positions | 24.16 GiB | 22.05 | 22.42 | 21.52 |
| 33,800 positions | 24.35 GiB | 22.94 | 22.68 | 22.07 |
| a 300-token prompt, long chat still saved | 24.35 GiB | 22.24 | 22.68 | 21.77 |
| a 300-token prompt, long chat dropped | 24.38 GiB | 21.92 | 22.71 | 21.65 |

- **Speed did not change.** Three long prompts took 9.54 s growing against 10.22 with BF16, and 10.33 against 10.37 with NVFP4. Single prompts differed by more than that between runs. Replies took 4.58 against 4.62 s and 4.36 against 4.47. A step took 14 to 88 ms with BF16 and 6 to 17 with NVFP4.
- **A saved chat can hold memory back.** Its pages stay on the GPU until something overwrites them, so Qwen4 gives back only the steps that no saved chat needs.
- **A bug the first run found.** Metal kept all memory that was given back. The function that returns the CPU's address let ARC autorelease the buffer, and a C program has no pool to empty, so its heap was never freed. The output was right all along. The test now checks how much the growing run saves after each kind of request.
- **Muse Glimmer again.** It now shares `src/growing_kv.c` with Qwen4. The same test gave the same IDs, and 15.85 GiB after a short chat against 17.27.

## December 25, 2026: an article on Muse Glimmer on an M3 Max

[Alex Pospekhov's engine](https://huggingface.co/blog/alexpospekhov/muse-glimmer-30b-apple-silicon) runs a 2-bit Glimmer with its draft model on a 40-core M3 Max, at 78 tokens/s over 14 short prompts. The numbers here are the author's and were not repeated. Its code has a license of its own (MITNC-1.0), so its repository was not read and nothing from it is used.

- **Wide draft checks.** A block of 16 rows took 112 ms and one of 8 took 71, 1.6 times as long. Our matrix kernels on an M5 Max need [1.5 times](#draft-widths-for-muse-glimmer-on-matrix-kernels). That supports timing the widths on each Mac.
- **Do not repeat: products on both the FP16 and the FP32 units.** The kernels were 11% faster alone and made the whole decoder 17% slower, in four runs. GPU clocks were lower in those runs, and the cause was not isolated.
- **Order of the weights in memory.** Layouts differed by less than 1% there.
- **Builds in the background.** They lowered the GPU clock from 1,398 to 800 MHz and decoding by 43%. Close them before timing anything.

A 2-bit file is not supported here, and the article does not compare its replies with the original model's.

## December 25, 2026: five Qwen4 files

Which Qwen4 is fastest on the 48 GiB M5 Max? The four requests of [`tools/coding_bench.py`](../tools/coding_bench.py) on 0.3.6 (`7b3bbde`), all with the r12 DFlash2 draft, `--bulk-copy`, BF16 KV and 131,072 positions. The live server was stopped, macOS recorded no thermal warning and swap did not change. Seconds for all four, then tokens/s:

| File | Total | Write a module | Edit a file | Find a bug | Write a test |
| --- | ---: | ---: | ---: | ---: | ---: |
| abliterated oQ4 | 20.2 s | 291 | 806 | 174 | 244 |
| Swift oQ4e | 20.4 s | 277 | 842 | 268 | 220 |
| 4bit-text | 26.2 s | 210 | 802 | 273 | 220 |
| oQ3h | 51.6 s | 187 | 385 | 180 | 157 |
| oQ4h | 69.5 s | 117 | 314 | 125 | 101 |

The first three are means of two runs in mirrored order, and the trellis files ran once. The replies differ between files and were not graded. 4bit-text reached the token limit on two requests, oQ4h on two and oQ3h on one, which makes their totals longer. The trellis files also need 19 to 21 s to read a 14,620-token prompt, against 3 for the others. The two leaders are level.

## December 25, 2026: experts on the SSD

**Kept.** [NemoChonk can run with some of its experts on the SSD](ssd-experts.md). A 49.6 GiB oQ4e file, which the planner had refused, runs on the 48 GiB M5 Max in 32 GiB of GPU memory.

`tests/nemochonk_ssd_test.py` gave the same requests to an engine with all experts in memory and to others with less, with the live server stopped and the files dropped from macOS's cache before each run. The requests were a prompt of 5,075 tokens, a follow-up, a question of 27 tokens, that question again, and the long prompt with copied drafts, each with 120 output tokens. Each was run once. IDs, final BF16 scores, reused tokens and accepted drafts were equal at every size.

| Model, experts in memory | Long prompt | Its reply, tokens/s | Follow-up | Question | Again |
| --- | ---: | ---: | ---: | ---: | ---: |
| Converted, all 30.2 GiB | 4.39 s | 82.9 | 84.5 | 93.1 | 95.3 |
| Converted, 22 GiB | 7.15 s | 56.5 | 64.5 | 82.7 | 92.0 |
| Converted, 8 GiB | 9.10 s | 26.7 | 31.2 | 35.5 | 36.8 |
| oQ4e, 27.2 of 44.6 GiB | 10.50 s | 41.9 | 48.0 | 64.6 | 73.8 |
| oQ4e, 12 GiB | 12.61 s | 27.5 | 29.8 | 31.3 | 32.9 |

The oQ4e file has no run with all experts in memory, so its layout was checked on a cut with its first 8 blocks: the same output with all, 4 and 1.7 GiB of experts. The file was written from Mistral's release with `tools/nemochonk_mlx_cut.py --blocks 40`, not downloaded.

Submitting each layer in parts costs about 4% when nothing has to be read.

### Reading ahead for prompts

A chunk of 2,048 tokens uses about 280 of a layer's 512 experts. The first version read every expert of the next layer ahead, or every one that its previous chunk had used. That was too much. At 22 GiB the long prompt read 23,604 experts and took 7.22 s. An earlier run without reading ahead, whose files may have been partly in macOS's cache, read 16,201 and took 6.32 s. The first chunk had filled free memory with experts that nothing used.

Now only experts that the layer's previous chunk used are read ahead, and only as many as the SSD finishes before the layer's routing is known. That number adjusts itself. To compare, recorded picks from a real coding session (15,022 prompt tokens in long and short chunks) ran through the real store and SSD, with timed pauses in place of the GPU:

| Experts in memory | No reading ahead | Everything | As many as fit |
| --- | ---: | ---: | ---: |
| 22 GiB | 15.75 s, 28,897 read | 15.82 s, 43,742 read | 15.94 s, 31,612 read |
| 8 GiB | 27.82 s, 81,824 read | 25.03 s, 95,393 read | 24.17 s, 85,029 read |

One run each. The table at the top has the kept version on the GPU. Against the first version, the long prompt took 7.15 instead of 7.22 s at 22 GiB with 16,894 experts read, and 9.10 instead of 8.73 s at 8 GiB. The oQ4e file took 10.50 instead of 11.24 s at 27.2 GiB, and 12.61 instead of 12.74 s at 12 GiB. So reading ahead helped a long session when memory was short, and otherwise the gain is fewer reads, not a clearly faster prompt.

### Ways to read the SSD

`build/ssd_read_bench` read random experts of 3,264 KiB, 16 at a time or one alone, into a Metal buffer.

| Way | One, median | 16, median | 16, slowest 1% | 16, GB/s | Left in macOS's cache |
| --- | ---: | ---: | ---: | ---: | --- |
| `pread` of whole pages, `F_NOCACHE` | 0.51 ms | 6.0 ms | 8.6 ms | 8.8 | nothing |
| Metal I/O | 0.55 ms | 5.9 ms | 27.9 ms | 7.8 | everything |
| Metal I/O, 512 KiB pieces | 0.57 ms | 7.9 ms | 25.8 ms | 5.2 | everything |
| Dispatch I/O | 0.67 ms | 8.0 ms | 12.1 ms | 6.5 | everything |
| Mapped file, `F_RDADVISE` | 0.57 ms | 9.8 ms | 19.8 ms | 5.2 | everything |

`pread` was chosen. What the others leave in the cache competes with the model for the same memory. `F_GLOBAL_NOCACHE` stops Metal I/O from filling it, at 7.1 GB/s for 16, but that flag changes the file for every program that uses it, and stays on if Quench stops early.

### Dropped

- **Reading the next layer's experts for replies.** Guessing them from this layer's was not worth the reads.
- **An equal share of memory for each layer.** Replies missed 5.3% of their experts, against 3.1% when the layers share memory.

Not measured: Macs other than the M5 Max, conversations over many turns, sampling, and the effect on other apps that use the SSD.

## December 24, 2026: a DFlash2 draft for Qwen3.8 27B

**Kept.** With [its draft model](server-api.md#qwen38-27b-with-a-dflash2-draft), the 27B wrote 59.9 tokens/s instead of 32.4 on six short requests, and every reply had the same IDs as plain decoding.

`tests/qwen35_draft_bench.c` ran each prompt plainly and then with the draft in one process on the 48 GiB M5 Max, with the live server stopped, BF16 KV and copied drafts off. The files were `Qwen3.8-27B-4bit` and `z-lab/Qwen3.8-27B-DFlash2` at revision `50307d4c4cde`. Each prompt was run once, 200 new tokens each way. Swap did not change and macOS gave no thermal warning. Sampled replies used temperature 0.7, top-p 0.95, top-k 20 and one seed.

| Request | Prompt IDs | Greedy, tokens/s | Accepted | Sampled, tokens/s | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Write a Python class with tests | 37 | 32.0 → 96.1 | 166 of 225 | 33.1 → 86.4 | 162 of 252 |
| Word problem, thinking | 53 | 32.5 → 91.2 | 168 of 216 | 32.6 → 77.8 | 162 of 255 |
| List as JSON | 30 | 32.7 → 93.1 | 165 of 230 | 32.4 → 88.5 | 164 of 234 |
| Review a C file | 1,347 | 32.9 → 50.3 | 139 of 385 | 32.6 → 48.5 | 136 of 375 |
| Write a shell script, thinking | 31 | 32.6 → 49.5 | 136 of 390 | 32.7 → 51.0 | 138 of 375 |
| Short story | 26 | 31.7 → 35.8 | 113 of 474 | 32.4 → 34.7 | 110 of 506 |
| All | | 32.4 → 59.9 | | 32.6 → 57.3 | |

Median step times at position 2,048, 15 runs each: 31.0 ms for one plain row, 7.2 ms for a pass of the draft, and 51.3, 51.9, 52.3, 53.1, 53.8, 54.6 and 55.4 ms to verify two to eight rows. A row more costs next to nothing, so most passes check all eight. A plain step runs when the draft's confidence promises less than it would give. These times set the two constants in `propose` (`src/qwen35.c`). The bench used the unrounded values.

A second run compared 64-token replies with plain decoding when a conversation was continued, parked and paused, and when a reply ended on the last of 4,096 positions, which is past the draft's window of 2,048. All had the same IDs, with copied drafts on as well (`tests/qwen35_draft_test.py`).

LFM3's draft code became the shared `src/block_draft.c`. `make lfm3-state-test` still passes.

Not measured: long conversations, longer replies, Macs other than the M5 Max, and the published speeds of other engines on the same prompts.

## December 24, 2026 — Prefill on fallback hardware

**Kept: matrix kernels for attention, the experts and the shared layout. Dropped: choosing four-row chunks on them.** The numbers for both are [below](#four-rows-against-wide-chunks).

The [0.3.2 report from a 32-core M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8026874864) showed why we needed a model check after kernel selection. Nine timed groups used matrix operations but four rows still took 9.31 s to the first token, versus 57.80 s for one completed 512-row round. Retest with the [local report](commands.md#diagnose-a-model) on that Mac. None of the M5 results below establishes M1 speed or accuracy.

### Individual changes and combinations

M5 Max, 48 GiB, macOS 27.3 (26C62), production stopped. Compare the 0.3.2 source at `d2361cd5129e` with each isolated change and all five. The native Metal library SHA-256 starts with `45876ff4f0c5` throughout. Each row covers four fresh processes per input, alternating forward and reverse order. The table gives median **first ID ms / decode IDs per second / total generation ms**. Total is measured per run before taking the median and excludes loading and calibration.

| Build | Qwen4 coding | Qwen4 review | Gemma 4 |
| --- | --- | --- | --- |
| 0.3.2 | 62.11 / 227.50 / 621.00 | 430.03 / 209.72 / 1036.74 | 16.97 / 263.26 / 500.42 |
| A · Four-row scoring | 62.00 / 228.28 / 617.95 | 413.84 / 212.04 / 1012.63 | 12.98 / 261.35 / 498.91 |
| B · Expanded qualification | 61.98 / 230.15 / 614.84 | 409.83 / 210.74 / 1012.97 | 13.13 / 262.79 / 496.40 |
| C · Shared calibration | 62.54 / 229.39 / 616.19 | 409.95 / 210.65 / 1012.85 | 13.03 / 262.23 / 497.24 |
| D · Dispatch profiling available, inactive | 62.42 / 229.82 / 615.03 | 410.71 / 211.06 / 1011.94 | 17.94 / 262.91 / 505.01 |
| E · Adaptive budget | 62.02 / 229.01 / 616.72 | 412.12 / 211.02 / 1013.95 | 13.15 / 261.86 / 500.58 |
| 0.3.3 combined | 62.31 / 228.69 / 617.82 | 410.56 / 207.94 / 1023.92 | 13.17 / 261.62 / 498.64 |

Use BF16 KV, automatic chunks and 128 greedy output IDs. `Qwen4-35B-A3B-abliterated-oQ4-mtp` used embedded depth two on a 25-token Python interval merge request and a 1,813-token review of the first 5,800 characters of `src/bench.c`. `gemma-4-e2b-it-4bit` used plain decode on 32 synthetic IDs (201 + 7i). The same local model files were held fixed. All 84 replies matched their baseline at every position. Metal allocations matched at 21,903,720,448, 22,606,331,904 and 1,296,056,320 bytes respectively. Thermal readings were nominal. Swap used remained 1,884.88 MiB. Generation medians decreased by 0.51%, 1.24% and 0.36% respectively, but decode rates dropped by 0.85% on review and 0.62% on Gemma. These small differences do not establish a speedup. Each source variant was rebuilt with explicit timestamp separation. Build logs confirmed compilation of all five changed inference and benchmark source files. Earlier incremental runs could reuse a stale object and are excluded. The 0.3.3 generator SHA-256 starts with 3021aacba9ce. The combined build and B used the new version key. Other isolated builds kept the baseline version key.

For six additional alternating Gemma pairs with fresh tuning directories, median load and setup was 231.88 ms on the control and 235.67 ms combined (+3.79 ms). OS file caches were not cleared. A trial compiling the checks concurrently gave inconsistent results in isolation and in combination, so it was dropped. The final path keeps full correctness checks and omits unused native timings outside diagnostics.

A and C were dropped afterwards, so the combined row is not what shipped. Neither ran on the M5, whose native kernels passed.

### Decode guard and confirmation checks

We compared four builds from `2e005bf` on the M5 Max. A limits the four-row decode exemption to plain decoding. B checks a provisional global change on 2,048 tokens. C is the test matrix below. Neither code change touches shaders, precision or generation loops.

Median milliseconds from first-ID time plus decode wall time, excluding setup. Each native workload used four fresh processes per build, alternating forward and reverse order. Each generated 128 greedy IDs with BF16 KV. Compare within rows only.

| Workload (input IDs) | Control | A | B | A+B |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 plain, intervals (25) | 1062.28 | 1064.95 | 1052.58 | 1057.44 |
| Qwen4 embedded MTP, code review (1813) | 1019.39 | 1010.12 | 1005.23 | 1010.69 |
| Qwen4 DFlash2 r12, intervals (25) | 546.86 | 548.21 | 546.29 | 546.89 |
| Gemma 4 E2B, synthetic (32) | 504.61 | 500.62 | 504.49 | 502.11 |
| Qwen3 0.6B, copy drafts (512) | 77.55 | 77.51 | 76.69 | 77.64 |

The same local checkpoints were used throughout. Config SHA-256 prefixes for Qwen4-35B-A3B-abliterated-oQ4-mtp, Qwen4-35B-A3B-DFlash2-r12, gemma-4-e2b-it-4bit and Qwen3-0.6B-4bit were `ceec6164f00a`, `62812584d0cb`, `6397cb6eca41` and `15d3ac26c043`. The code review used the first 5,800 characters of `src/bench.c`. Copy inputs repeated the probe's 19-ID sequence with an eight-token copy gram. The 512-token native case proposed 110 copies. Native Metal allocations were unchanged, up to 21,559 MiB. These small timing differences do not establish a speedup. DFlash2 skips calibration and serves as a regression check.

We also forced all 14 groups to MMA, then used the older mixed selection with scalar layout, dense and split attention and both GLU groups. Each path passed kernel qualification before the override. The following Qwen3 runs used two rounds per build. The 32- and 2,048-token cases pinned four rows to exercise capped copy verification.

| Path and input IDs | Control (ms) | A | B | A+B |
| --- | ---: | ---: | ---: | ---: |
| MMA 512 | 404.65 | 404.53 | 401.27 | 405.41 |
| Mixed 512 | 7960.52 | 7958.98 | 8113.78 | 8046.33 |
| Native 32 | 211.50 | 206.41 | 208.28 | 207.07 |
| Native 2048 | 1293.81 | 1315.76 | 1307.73 | 1314.66 |
| MMA 32 | 205.34 | 207.30 | 207.24 | 207.94 |
| MMA 2048 | 1292.90 | 1289.34 | 1284.91 | 1302.55 |
| Mixed 32 | 205.58 | 207.26 | 207.81 | 207.76 |
| Mixed 2048 | 1293.42 | 1296.16 | 1292.63 | 1297.20 |

**Cold calibration.** Twelve Qwen3 server starts with isolated caches and 4,096 positions kept 2,048 rows on native (2.19–2.21 s) and MMA (0.67 s). On mixed, control and B chose four rows (18.59 and 51.64 s to serving). B added a 2,048-token check after 512 and 528. A and A+B kept 2,048 rows (18.72 and 18.49 s), so no longer check was needed. In A+B, four rows cut summed first-ID time from 15.696 to 0.547 s but raised summed decode time from 62.70 to 67.94 ms, beyond the 5% limit. This protects decode at a substantial cost to prompt speed on that forced path.

The mixed 512-token comparison warmed from nominal to fair, with A+B decode down 6.9%. Four additional reversed pairs at fair, explicitly pinning the wide chunk, measured 1,797 versus 1,832 decode tokens/s and 7,845 versus 7,873 ms total (control versus A+B). The decode loss did not repeat. Across 152 generator runs every output matched its same-path, same-input control. Swap stayed at 1,861 MiB at window boundaries. The forced paths test kernels on M5 and cannot establish speed on M1–M4 or M6.

### Independent verification width

The [previous comparison](#decode-guard-and-confirmation-checks) rejected four-row prefill on the mixed path because it also limited copy verification to three drafts. We kept the 5% decode guard and allowed the verifier to use its own block width. The following results compare that A+B build (generator SHA-256 prefix `6bfe2197590f`) with the split widths on the same M5 Max. The inputs repeat the 19-ID sequence above to exercise copying. They are not representative of typical chat.

Qwen3-0.6B-4bit, 512 input IDs, eight-ID copy gram, BF16 KV, 128 greedy IDs. Median of four alternating pairs for each native width and three for each forced path. Total is first-ID plus decode wall time in milliseconds, excluding setup.

| Kernel choice and prompt rows | Decode before (IDs/s) | Decode after | Total before (ms) | Total after |
| --- | ---: | ---: | ---: | ---: |
| Native 512 | 2,041 | 2,043 | 75.96 | 76.49 |
| Native 4 | 1,219 | 2,011 | 373.40 | 329.43 |
| Forced MMA 4 | 1,228 | 2,007 | 370.52 | 332.97 |
| Forced mixed 4 | 1,222 | 2,014 | 369.98 | 326.62 |

At four rows the copier proposed 110 IDs instead of 91, matching wide prefill. Native wide prefill remained fastest. On the forced mixed path the new server selected four rows automatically after the 512-, 528- and 2,048-token probes. Inside the new build, summed first-ID time on the two shorter prompts fell from 15.810 to 0.540 s and summed decode time from 63.9 to 49.0 ms. Cold startup rose from 18.82 to 51.69 s with the longer confirmation. Cached startup took 0.78 s and reused four rows. Both native starts kept 2,048 rows (2.17 and 2.18 s). These are kernel choices on M5, not measurements on older GPUs.

On 96 input IDs with four-row prefill, single paired checks of copy decode speed (before → after, IDs/s) gave Gemma 4 E2B 536 → 999, LFM3-VL-2B 806 → 1,092, Qwen3.8 27B 80 → 151, Nemotron Lightning 30B 259 → 277, Muse Glimmer 30B 124 → 279 and NemoChonk KS33mg 198 → 225. These are coverage checks, not stable speed estimates. The Glimmer numbers use the rerun after separating BF16 bulk scratch from INT8 prompt scratch.

All 67 generator runs (including four Glimmer reruns) matched their same-input greedy controls across 128 output IDs each. We checked plain decoding on all seven checkpoints and eight-row DFlash2 on LFM3 and Glimmer. Copy limits of one, three and seven held with one-row prompts on Qwen3 and LFM3 and with 1,072 IDs crossing Gemma's sliding window at four rows. Metal allocations increased by 1.1 MiB on narrow Qwen3 and 14.4 MiB on narrow Glimmer, with no change on wide Qwen3. Thermal state was nominal or fair. Swap rose from 1,861 to 4,410 MiB over the multi-model run. We did not remeasure Inkling-2 or Qwen4, which already reserve eight rows for normal verification. Qwen4's optional `--bulk-copy` continues to use the prefill kernels and their size limit.

### When the longer check runs

The 2,048-token check took the 100-second budget past its end on slower Macs. By our estimate, that happened once a wide chunk needed about 20 s for 512 tokens. The server then kept that chunk, saved nothing and searched again at the next start. We changed two things:

- Four rows that read both shorter prompts at least twice as fast skip the check. Going from 512 to 2,048 rows made wide chunks 1.33 times as fast [below](#four-rows-against-wide-chunks), too little to change that answer.
- A check that runs out of time saves the current plan.

Running the four-row trial first and stopping the wide one early would not be enough. By the same estimate it runs past the budget at about the same speed.

One server start each on `Qwen3-0.6B-4bit` with an empty plan cache, M5 Max, 8,192 positions. On the forced mixed path four rows took 0.27 and 0.28 s to the first token against 7.81 and 7.96 s, were chosen without the longer check, and the server was ready after 19 s (51.69 s before, at 4,096 positions). Native kernels kept 2,048 rows and were ready after 2 s. Running out of time was not reproduced with a model. Unit tests cover what it saves.

Nemotron-H now reserves its verification block for the end of the context, where attention splits into 64 parts instead of 4. With an eight-row chunk the plan for Lightning grows by 8.5 MB. A 2,048-row chunk already holds it.

### Four rows against wide chunks

M5 Max, macOS 27.3, live server stopped, `Swift-Qwen4-35B-A3B-oQ4e-mtp`, BF16 KV, no draft, `quench bench` with 128 reply tokens and an explicit `--chunk`. The kernel choice was forced in a private tuning directory. "0.3.2 on M1" puts the layout group and the four new groups on the scalar path and the other nine on matrix kernels, as 0.3.2 chose on the M1 Max. "Matrix" puts all 14 there. Two passes ran in opposite orders (4, 2,048, 512, then back), the second at thermal state fair. Seconds to the first token:

| Kernels | Prompt | Chunk 4 | Chunk 512 | Chunk 2,048 |
| --- | --- | --- | --- | --- |
| 0.3.2 on M1 | 512 | 2.26 | 12.42 | |
| Matrix | 512 | 2.26, 2.43 | 1.15, 1.14 | 1.29, 1.15 |
| Matrix | 2,048 | 9.29, 10.23 | 4.61, 4.58 | 3.46, 3.50 |
| Matrix | 8,192 | 37.44, 41.85 | 18.16, 18.31 | 13.91, 13.75 |
| Native | 512 | 2.50 | | 0.13 |
| Native | 2,048 | 10.46 | | 0.37 |
| Native | 8,192 | | | 1.74 |

- With 0.3.2's choices a wide chunk took 5.5 times as long as four rows. The M1 Max reported 6.2 times (57.80 against 9.31 s), so the scalar expert and attention kernels explain its slow prompts. Matrix kernels made the wide chunk 10.8 times as fast and four rows no faster, since their main kernel, `affine_short_batch`, is the same in every library.
- On matrix kernels four rows lose at every length here, but won one of two comparisons at 160 tokens. That comparison set the chunk for every prompt. The server now tries four rows only where a kernel for wide chunks is on the scalar path, on 512 tokens.
- All 26 timed replies matched 128 of 128 tokens. In the first pass the reply speeds of the three chunks were within 1.2% of each other, so the 5% limit on decode time, which decided the other comparison, was judging noise. It no longer applies to four rows with plain decoding. With drafts it still does: four rows also capped copied drafts at three then, so part of that loss was real ([fixed since](#independent-verification-width)).
- Calibration from `quench-generate` and `quench bench` was dropped too. A comparison without a winner is not saved, so each run could repeat a search of up to 100 seconds, and `quench bench` counted that time against the longer prompts.

The changed server then opened `Qwen3-0.6B-4bit` with an empty cache for each set of kernels. On matrix and native kernels it kept a chunk of 2,048. With 0.3.2's choices it measured 0.27 s for four rows against 7.9 s on 512 tokens, and took four.

This is an M5 with an M1's kernel choices, not an M1.

### 8x8 blocks in the matrix kernels

**Kept: the staged projections and Muse Glimmer's multiply 8×8 blocks directly in the matrix library.** That library is what M1 to M4 use, and [an M1 Max](#the-new-kernels-on-an-m1-max) now reads prompts four to nine times as fast. The native and scalar libraries are byte for byte the same as before, so an M5 or M6 on native kernels sees no change.

The fixed cost [below](#short-prompts-on-matrix-kernels) came mostly from imitating the M5's 16×32 tile. Every product shuffled its operands and its running sums between SIMD lanes. In Apple's offline compiler one imitated tile is about 13,000 bytes of M1 Max code, of which the 16 matrix products are about 128. The new routine (`src/matrix_blocks.h`) unpacks FP32 weights straight into `simdgroup_float8x8`, gives each SIMD group 8 output channels, keeps the sums in registers for the whole row and uses no threadgroup memory. The fused expert kernel also skips blocks of 8 rows that hold only padding.

Three designs of `affine_staged_q4_glu_dual32` were timed on the M5 Max (macOS 27.3, server stopped). Microseconds per dispatch, median:

| Prompt rows | Before | A | B (kept) | C |
| --- | --- | --- | --- | --- |
| 16 | 5,136 | 378 | 258 | 309 |
| 32 | 7,079 | 548 | 381 | 455 |
| 128 | 11,178 | 962 | 697 | 804 |
| 512 | 16,957 | 1,948 | 1,582 | 1,668 |
| 2,048 | 43,402 | 5,585 | 4,916 | 4,950 |

A and C are dropped. They were right too, only slower. The RMS error fell from 0.00465 to 0.00403, which is what rounding the output to BF16 costs alone.

B then went into every kernel of `src/staged.metal` and into Glimmer's wide, verification and draft projections. `tests/matrix_kernels_test.py` ran 13 shapes of 10 kernels against FP32 products, before and after. Each took 2 to 16% of its earlier time, and none has a larger RMS error:

| Kernel | Rows | Before, µs | After, µs |
| --- | --- | --- | --- |
| `affine_staged_q4_glu_dual32` | 128 | 12,789 | 715 |
| `affine_staged_q4`, expert down | 128 | 8,364 | 524 |
| `affine_staged_q8`, shared down | 128 | 270 | 29 |
| `affine_staged_q8`, hyper-connection down | 128 | 1,022 | 74 |
| `mg15_q4_staged` | 128 | 10,555 | 720 |
| `mg15_q4_swiglu` | 128 | 3,491 | 334 |
| `mg15_direct_q4` | 2,048 | 53,466 | 8,338 |
| `mg15_direct_swiglu` | 2,048 | 27,730 | 3,790 |
| `mg15_tile_q4` | 16 | 1,678 | 134 |
| `mg15_tile_short` | 16 | 1,805 | 134 |
| `mg15_draft_q4`, 4,096 outputs | 16 | 1,777 | 152 |

- **The old `mg15_direct_q4` was wrong in the matrix library.** Its RMS error was 0.417, where rounding alone gives 0.0039. Glimmer uses it for prompt steps of 1,024 rows or more. This was seen on the M5 Max only, and the cause was not looked for. A CPU model of the same source gave the right products, so an M1 may not be affected. 0.3.3 has the same source. The new kernel is right.
- The other matrix GPU tests passed on the new library: `hc_fusion_test.py`, `affine_kernels_gpu_test.py` (1,083 cases), `gemma4_kernels_gpu_test.py` (487), `qwen35_prefill_test.py`, `qwen35_formats_gpu_test.py` and four staged tests by name. All 14 qualification groups passed on native, scalar and matrix kernels.

Whole prompts on the same Mac, all groups forced to matrix kernels, one run each. `Swift-Qwen4-35B-A3B-oQ4e-mtp` without drafts, chunk 2,048, seconds to the first token:

| Prompt | Before | After | Native |
| --- | --- | --- | --- |
| 64 | 0.76 | 0.09 | 0.05 |
| 128 | 0.95 | 0.13 | 0.06 |
| 512 | 1.16 | 0.23 | 0.13 |
| 2,048 | 3.59 | 0.97 | 0.37 |
| 4,096 | 7.19 | 1.95 | 0.73 |

- The 24 reply tokens matched native from 512 tokens. At 64 and 128 the three differ from each other, as step sizes and kernels [already did](#short-prompts-on-matrix-kernels) after unrelated IDs.
- Four rows at a time now takes 0.08, 0.15 and 0.29 s for 16, 32 and 64 tokens, against 0.08, 0.10 and 0.09 in a wide step. Wide steps already win at 64, the shortest length the server times, so it now sets no limit on this Mac. It measures again after an update, because its saved result covers the shader libraries.
- In a 512-token profile the fused expert kernel is still the largest item, 76 of 256 ms.

`Muse-Glimmer-1.5-30B-INT4` with its assistant, 256 prompt and 128 reply tokens:

| Kernels | Rows checked | First token | Tokens/s |
| --- | --- | --- | --- |
| Before | 5 | 7.75 s | 35.3 |
| After | 5 | 1.07 s | 87.4 |
| After | 8 | 1.06 s | 75.3 |
| After | 16 | 1.06 s | 81.5 |
| Native | 16 | 0.30 s | 129.6 |

- All five replies were identical. Five rows are still fastest here, so the limit stayed, until [an M1 Max](#glimmers-new-attention-on-an-m1-max) replied faster with 16.
- Four-row prompt steps use `mg15_q4_matvec`, which reads all the weights again at each step. It has no tile to imitate and is the same in every library, so this change does not help it.

#### The new kernels on an M1 Max

The [32-core M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8040868788) ran the released 0.3.4 (`f00f10ecfae4`) on macOS 27.3.1 with `Qwen4-35B-A3B-oQ4e-mtp`, no draft, thermal state nominal and no swap. Seconds to the first token, medians of three rounds on 0.3.4 except one for chunk 9. On 0.3.3 the last two rows are one round:

| Prompt | Chunk | 0.3.3 | 0.3.4 |
| --- | --- | --- | --- |
| 512 | 4 | 9.32 | 9.30 |
| 512 | 5 | 14.38 | 14.35 |
| 512 | 9 | timed out | 7.30 |
| 512 | 512 | 10.04 | 1.16 |
| 2,048 | 2,048 | 23.72 | 5.41 |

- A [24-core M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8041412159) on macOS 27.2, with its own copy of the checkpoint (fingerprint `60a97773cc59`), went from 12.94 to 1.43 s on 512 tokens and from 30.95 to 7.17 s on 2,048. Chunks 4 and 5 stayed at 11.14 and 16.48 s, and chunk 9 finished in 8.73 s. Replies stayed at 50 to 51 tokens/s.
- Every round on both matched 128 of 128 tokens, and all 14 groups chose matrix kernels. Replies stayed at 58 to 61 tokens/s with 32 cores.
- Both servers found wide steps faster at every length they measured, so they set no four-row limit.
- GPU time of a 128-token prompt in one chunk fell from 7.79 to 0.35 s. `affine_staged_q8` is now 26% of it, `affine_staged_q4_glu_dual32` 16% and `affine_staged_q4` 10%. `attention_dense_staged` is 5% there, but its share grows with the length: in the qualification fixture it takes 1.75 ms, where the staged projections take 0.03 to 0.08.
- In a four-row step `affine_short_batch` is 67% of the GPU time. It is the same in every library.

**Dropped: the new kernels on an M5.** Its own were faster at every length. The new fused expert kernel took 1.07 times as long as native at 64 rows, 1.13 at 128, 2.1 at 512 and 3.5 at 2,048. `affine_staged_q4` took 1.5 to 2.8 times as long.

### 8x8 blocks for Qwen4's prompt attention

**Kept: Qwen4's prompt attention multiplies 8×8 blocks directly in the matrix library** (`src/attention_blocks.h`), for dense and selected keys, the 5–8 row split and the NVFP4 cache. [An M1 Max](#qwen4s-new-attention-on-an-m1-max) reads 2,048 tokens 1.8 times as fast with it. The native and scalar libraries are byte for byte the same as before.

Attention still imitated the M5's tile after the projections stopped. Apple's offline compiler gave `attention_dense_staged` 217,636 bytes of M1 Max code, all 128 registers and 2,928 bytes of spill per thread. Three designs, with the same compiler and target:

| Design | Code bytes | Registers | Spill |
| --- | --- | --- | --- |
| A: a SIMD group owns 8 rows and all 256 channels | 4,468 | 112 | 0 |
| B (kept): groups score a window of keys, then divide the output channels | 6,638 | 100 | 0 |
| C: the old split of rows and channels, in 8×8 blocks | 5,824 | 104 | 0 |

Microseconds per dispatch on the M5 Max (macOS 27.3, server stopped), median of 40 alternating rounds:

| Kernel | Cached + new rows | Before | A | B (kept) | C |
| --- | --- | --- | --- | --- | --- |
| `attention_dense_staged` | 0 + 128 | 294 | 35 | 43 | 40 |
| `attention_dense_staged` | 0 + 512 | 2,694 | 270 | 277 | 315 |
| `attention_dense_staged` | 0 + 2,048 | 32,704 | 3,618 | 4,408 | 4,644 |
| `attention_dense_staged_q4` | 0 + 2,048 | 43,081 | 4,440 | 4,967 | 4,864 |
| `attention_selected_fast` | 2,048 + 2,048 | 39,485 | 5,902 | 6,249 | 12,482 |
| `attention_selected_fast_q4` | 2,048 + 2,048 | 42,291 | 6,698 | 6,848 | 8,714 |
| `attention_short_split` | 512 + 8 | 539 | 11.9 | 8.4 | 10.2 |
| `attention_bf16_value` | 100 + 8 | 10.7 | 5.5 | 4.3 | 5.6 |

- **A is dropped, though its long steps are up to 18% faster here.** It spills 16 to 288 bytes per thread when compiled for M3 and M4, where B spills nothing on any of M1 to M5. Its FP32 sums also had up to 1.4 times the RMS error of the old kernels when scores were large. Whole prompts took the same time with either. An M1 may rank them differently.
- **C is dropped.** It is slower on selected keys and spills on M3 and M4.
- `tests/matrix_attention_test.py` compares each kernel with FP64 attention, with NaN in every cache slot that no row may use. B's gated output has the error of rounding alone everywhere. The old `attention_dense_staged_q4` had 22 times that when one channel dominates the scores, and fails the test. B also passed with Metal's shader validation on, for the dense, split and selected BF16 kernels.

Whole prompts on the same Mac, all groups forced to matrix kernels, `Swift-Qwen4-35B-A3B-oQ4e-mtp` without drafts, chunk 2,048. Seconds to the first token, mean of two runs:

| Prompt | Before | A | B (kept) | C | Native |
| --- | --- | --- | --- | --- | --- |
| 512 | 0.241 | 0.214 | 0.211 | 0.212 | 0.130 |
| 2,048 | 0.978 | 0.670 | 0.668 | 0.665 | 0.371 |
| 4,096 | 1.952 | 1.296 | 1.312 | 1.388 | 0.725 |

- The 24 reply tokens matched native from 512 tokens. At 128 they differ between kernels, native included, as [before](#8x8-blocks-in-the-matrix-kernels).
- In a profiled 2,048-token prompt `attention_dense_staged` fell from 342 to 38 ms. The largest items are now `affine_staged_q4_glu_dual32` with 230 ms, `affine_staged_q4` with 100 and `projection_128x64` with 100.

#### Qwen4's new attention on an M1 Max

The [32-core M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8046982225) ran the released 0.3.5 (`04e4a39129e6`) on macOS 27.3.1 with the same `Qwen4-35B-A3B-oQ4e-mtp` as before, no draft, thermal state nominal and no swap. Seconds to the first token, medians of three rounds except one for chunk 9:

| Prompt | Chunk | 0.3.3 | 0.3.4 | 0.3.5 |
| --- | --- | --- | --- | --- |
| 512 | 4 | | 9.30 | 9.32 |
| 512 | 5 | | 14.35 | 12.29 |
| 512 | 9 | timed out | 7.30 | 7.26 |
| 512 | 512 | 10.04 | 1.16 | 0.98 |
| 2,048 | 2,048 | 23.72 | 5.41 | 3.03 |

- Every reply matched 128 of 128 tokens. Replies stayed at 57 to 60 tokens/s without drafts.
- At 2,048 tokens the M1 Max gained more than the forced M5 (1.79 against 1.46 times).
- It now takes 4.5 to 4.6 times as long as the forced M5 with wide chunks and 4.1 times with four rows. So wide chunks lose about 1.1 times more than four rows on the way to an M1, not the 1.2 to 1.35 times of 0.3.4.

**Drafts from Qwen4's own head are not settled there.** The same Mac wrote 56 to 62 tokens/s plain and 51 to 52 with `--mtp 2`, 65 of 124 drafts accepted. An explicit `--mtp N` checks drafts one row at a time, so it cannot save a forward pass. The default, without the flag, checks them in one batch. On the M5 Max, 34 prompt and 128 reply tokens on `Swift-Qwen4-35B-A3B-oQ4e-mtp`, median reply tokens/s of three runs forced to matrix kernels with family 9 simulated, and the two native runs:

| Kernels | Plain (`--mtp 0`) | `--mtp 2` | Default |
| --- | --- | --- | --- |
| Matrix | 126 | 110 | 180 |
| Native | 126, 126 | 110, 111 | 179, 190 |

All runs on the same kernels gave the same 128 tokens.

**The default pays off on an M1 too.** The [24-core M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8052262874) (macOS 27.2, no swap) timed all three on 0.3.5 with its own oQ4e checkpoint, 128 reply tokens, median tokens/s of three rounds. Each prompt gave the same 128 tokens in all settings:

| Prompt | Plain (`--mtp 0`) | `--mtp 2` | Default |
| --- | --- | --- | --- |
| Explain something | 53.4 | 47.4 | 62.7 |
| Write a class | 53.6 | 46.6 | 70.7 |
| Rename a variable in a file | 52.8 | 46.6 | 96.1 |

The [32-core M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8058643135) agrees on a 24-token prompt with 128 reply tokens. The medians of five runs were 66.6 tokens/s by default (66.5 to 67.0), 61.1 plain (60.8 to 61.2) and 51.7 with `--mtp 2` (51.3 to 51.9), with the same tokens in every run. The report names no version. 0.3.5 was the latest.

The 24-core Mac now takes 1.20 s to the first token on 512 tokens and 4.18 s on 2,048, down from 1.43 and 7.17 s on 0.3.4. Every chunk matched 128 of 128 tokens. Its first three server starts took 78, 36 and 7 s, so a search that runs out of time stops coming back.

#### 0.5.0 on an M1 Max

The [32-core M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8275358508) ran the released 0.5.0 (`dced40f5f8eb`) on macOS 27.3.1 with the same checkpoint (`48030b15c0f5`), BF16 KV, no draft, thermal state nominal and no swap written. `quench bench`, three rounds:

| Prompt | First token (s) | Prompt tokens/s | Reply tokens/s | Matching |
| --- | --- | --- | --- | --- |
| 512 | 0.974 | 525.7 | 62.5 | 128/128 |
| 2,048 | 2.991 | 684.7 | 59.6 | 128/128 |
| 8,192 | 12.119 | 676.0 | 59.2 | 128/128 |
| 32,768 | 49.016 | 668.5 | 58.3 | 128/128 |

- 512 and 2,048 tokens took 0.98 and 3.03 s on 0.3.5. The two longer prompts had not been timed on this Mac.
- `quench diagnose` matched 128 of 128 tokens at chunks of 4, 5, 9, 512 and 2,048. Chunk 9 took 5.75 s in its one round, down from 7.26 on 0.3.5. Chunks 4 and 5 took 8.99 and 12.02 s.
- `quench qualify` chose matrix kernels for all 14 groups.
- `--prefill int8` stayed in BF16, because the GPU has no integer matrix units.

### 8x8 blocks for Muse Glimmer's prompt attention

**Kept: Muse Glimmer's prompt attention, and its assistant's, multiply 8×8 blocks directly in the matrix library** (`src/head_blocks.h`). LFM3 and the shared decoder's 128-channel models use the same kernels. [An M1 Max](#glimmers-new-attention-on-an-m1-max) reads a 16,120-token prompt twice as fast with it. The native and scalar libraries are byte for byte the same as before.

A [24-core M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8042694125) on 0.3.4 read a 16,120-token Glimmer prompt in 310 s: 85 tokens/s up to 2,048, 57 up to 8,192 and 44 after that. Glimmer has 52 layers. 13 of them attend to every earlier token and 39 to the last 2,048. One fixed cost per token (8.6 ms) and one per attended key and layer (0.059 µs) fit all three spans within 1%. By that fit attention is about 172 s of the 310, at 0.28 TFLOPS. The other 139 s runs at about 5.9, so it has much less to gain.

Two designs were compared. Both take 8 rows at a time, because sums for 16 rows spill when compiled for M3 and M4. Both spill nothing on M1 to M5, where the old kernels spilled 1,920 to 2,080 bytes per thread on an M1:

- **A (kept):** one SIMD group does all the work for a head, with the sums in registers, no barrier and no threadgroup memory.
- **B:** the Qwen4 routine, extended so that the SIMD groups of neighboring heads share the values they load.

Microseconds per dispatch on the M5 Max (macOS 27.3, server stopped), median of 40 alternating rounds:

| Kernel | Cached + new rows | Before | A (kept) | B |
| --- | --- | --- | --- | --- |
| `mg15_prefill_local` | 0 + 2,048 | 21,504 | 2,559 | 3,041 |
| `mg15_prefill_local` | 6,144 + 2,048 | 42,203 | 5,781 | 6,417 |
| `mg15_prefill_global` | 0 + 2,048 | 22,343 | 2,684 | 3,051 |
| `mg15_prefill_global` | 6,144 + 2,048 | 144,866 | 19,275 | 21,920 |
| `mg15_prefill_global` | 14,336 + 2,048 | 311,039 | 41,679 | 46,793 |
| `mg15_draft_parts` | 256 + 16 | 68 | 9.5 | 16.3 |
| `mg15_draft_parts` | 6,144 + 16 | 520 | 55 | 83 |

- **B is dropped.** It is slower here, needs barriers and up to 8.5 KiB of threadgroup memory, and does 2.4 times the work where a SIMD group has no neighbors to share with, as in Qwen3 0.6B. It loads 30 to 40% fewer bytes, so an M1 limited by memory could rank them differently.
- `tests/matrix_attention_test.py` now covers these kernels. The BF16 output of all three versions has the error of rounding alone, with ring wraps, windows that start inside a block and the head layouts of Qwen3 and LFM3.

Whole prompts on the same Mac, all groups forced to matrix kernels, one run each except two at 2,048. Seconds to the first token:

| Model | Prompt | Before | A (kept) | B | Native |
| --- | --- | --- | --- | --- | --- |
| `Muse-Glimmer-1.5-30B-INT4` | 2,048 | 9.07 | 7.98 | 7.91 | 2.35 |
| `Muse-Glimmer-1.5-30B-INT4` | 8,192 | 43.9 | 37.2 | 37.6 | |
| `Muse-Glimmer-1.5-30B-INT4` | 16,120 | | 76.9 | 77.5 | 23.6 |
| `Qwen3-0.6B-4bit` | 3,000 | 0.93 | 0.29 | 0.79 | 0.09 |
| `LFM3-VL-2B-MLX-4bit` | 3,000 | 0.84 | 0.67 | 0.67 | 0.20 |

- The whole prompt gains less than the kernels because the projections take most of the time on this Mac. Attention was a larger share on the M1 Max.
- **Long replies are right.** With the assistant and 5-row drafts, 256-token replies to a question about the 16,120-token prompt gave the correct answer on both designs and on native kernels. They first differ from native at the 42nd token, "many rows" for "most rows". After the first 8,192 tokens, cut off in the middle of a sentence, A continues with a comma where B and the old kernels give a period. The 48 reply tokens of Qwen3 and LFM3 match native.

#### Glimmer's new attention on an M1 Max

The same [24-core M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8052262874) sent the same 16,120-token prompt to 0.3.5 (`04e4a39129e6`), with the assistant and no swap. The first token took 151.6 s instead of 310.6:

| Prompt tokens | 0.3.4 | 0.3.5 |
| --- | --- | --- |
| 0 to 2,048 | 24 s (85 tokens/s) | 19 s (108) |
| 2,048 to 8,192 | 107 s (57) | 57 s (108) |
| 8,192 to 16,120 | about 180 s (44) | about 75 s (105) |

**Changed: matrix kernels no longer limit Glimmer's drafts to five rows.** The reply after that prompt got slower on 0.3.5, and [with `--dflash-max-rows 16`](https://github.com/DeeStiz/quench/issues/51#issuecomment-8054195038) it is faster than on 0.3.4. All replies had the same 77 tokens. The table works out passes as reply tokens minus accepted drafts:

| | 0.3.4 | 0.3.5 | 0.3.5, 16 rows |
| --- | --- | --- | --- |
| Tokens/s | 24.1 | 18.6 | 25.8 |
| GPU ms per token | 41.3 | 53.3 | 38.5 |
| Drafts accepted | 62 of 82 | 52 of 72 | 62 of 84 |
| Of those, copied | 0 of 0 | 12 of 21 | 0 of 0 |
| Passes | about 15 | about 25 | about 15 |
| Drafts per pass | 5.5 | 2.9 | 5.6 |
| Time per pass | about 213 ms | about 166 ms | about 199 ms |

- The [automatic limit of five rows](#short-prompts-on-matrix-kernels) allows four drafts per pass. So it was not in force in the 0.3.4 run, and the 0.3.5 numbers fit it. It also lets copies start after 8 matching tokens instead of 16, which fits the copied drafts.
- The limit was chosen on an M5 Max forced to matrix kernels, where five rows still [beat 16](#8x8-blocks-in-the-matrix-kernels) with the new kernels (87.4 against 81.5 tokens/s). The M1 Max disagrees: a pass with 16 rows takes about 20% longer there, and 40% fewer passes are needed. The kernels that Mac uses decide, so the limit now applies only when a wide kernel is on the scalar path. This rested on one prompt and one short reply, sent twice. Two [short prompts with long replies](#timed-draft-widths-on-an-m1-max) agree. M2 to M4 are not timed.
- Why it was off on 0.3.4 is not known. The code that sets it is the same in both versions. It skips the limit without a message when the kernel choice could not be saved in `~/.quench/tuning`, and this Mac had a sandbox that blocked saving in an earlier 0.3.4 run.

### Draft widths for Muse Glimmer on matrix kernels

**Changed: on fallback kernels, Muse Glimmer times its draft blocks the first time it opens a model, and saves the times.** The scheduler weighed widths with the block times of an M5 Max's own kernels. Native kernels, and so the M5's replies, are unchanged.

December 24, 2026, 48 GiB M5 Max, macOS 27.3, `Muse-Glimmer-1.5-30B-INT4` with its assistant, server stopped. `build/muse_glimmer_step_bench` gives the median milliseconds of a target step after 1,000 positions, and by kernel. Add the assistant's proposal, 12.7 ms on matrix kernels and 7.9 on native ones:

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 31.8 | 32.5 | 35.1 | 41.2 | 56.4 | 50.6 | 50.2 | 51.7 | 53.3 |
| Matrix | 30.1 | 30.9 | 32.4 | 33.2 | 38.9 | 61.7 | 62.6 | 93.9 | 95.7 |

- **Matrix kernels multiply eight rows at a time**, so 9 rows cost as much as 16. The native times rise by a few milliseconds from 6 to 16.
- **Projections take nearly all of a wide step.** At 16,120 positions, 16 rows took 107 ms, of which attention was about 15. Reading the cache once for several rows can save little here.
- **No kernel is broken for an M1.** Apple's offline compiler makes about as much code for an M1 Max as for an M5 Max (3,398 and 3,304 bytes for four rows), and it grows evenly with the rows. The products of 16 rows are about 850 billion operations, roughly 110 ms at the theoretical peak of a 24-core M1 Max (estimate).

Five replies of 240 tokens, all kernels forced to matrix, two runs each in mirrored order. Tokens/s:

| Reply | Before | Limit of 5 rows | Timed widths |
| --- | ---: | ---: | ---: |
| Write a Python class | 53.8 | 62.8 | 62.0 |
| Edit a file | 47.8 | 51.0 | 50.6 |
| Essay | 47.5 | 47.9 | 46.6 |
| Explain two proofs | 65.0 | 68.9 | 72.4 |
| Translate to French | 62.6 | 61.9 | 69.9 |

- Decoding all five took 7% less time than before and 2% less than with five rows. The Mac was warm in the second half of the runs, and every setting slowed down there.
- **A fixed table was not used.** This Mac on matrix kernels and an M1 Max [rank 5 and 16 rows differently](#glimmers-new-attention-on-an-m1-max), so its times would be wrong there again. An M1 Max [has run this since](#timed-draft-widths-on-an-m1-max).
- **Saving the times keeps greedy replies the same after a restart.** In the runs above each start measured again. The times vary, so another width can be chosen, and wide blocks round differently: one of the five replies differed between two starts. With saved times, all five replies and their draft counts were the same over three starts.
- Measuring took about 0.9 s here. Starts that read the saved times opened in 0.33 s, as before.
- A damaged file was measured again and replaced. A limit of 10 rows got times of its own. On native kernels two replies matched the version before, token for token.

#### Timed draft widths on an M1 Max

**The new default pays off there.** The [24-core M1 Max](https://github.com/DeeStiz/quench/issues/51#issuecomment-8093061630) compared 0.3.6's default, up to 16 rows with the widths it timed itself, with `--dflash-max-rows 5`. It ran `Muse-Glimmer-1.5-30B-INT4` (`a40eef9`) with its assistant (`1966a87`), BF16 prefill and KV, 131,072 positions, low reasoning effort, greedy, without prefix reuse. Fresh servers ran in the order default, 5, 5, default, with the prompts reversed halfway. There were no memory or thermal warnings and no new swap. Reply speeds are from the server log. Passes are reply tokens minus accepted drafts, and the time per pass is worked out from both:

| Reply (prompt → reply tokens) | 5 rows, tokens/s | Default, tokens/s | Passes | Time per pass |
| --- | ---: | ---: | ---: | ---: |
| Number 128 labels (177 → 558) | 26.9, 26.9 | 58.8, 58.7 | 118 → 41 | 176 → 232 ms |
| 24 string examples as JSON (293 → 847) | 24.0, 24.2 | 41.9, 42.1 | 222, 220 → 110, 109 | 159 → 184 ms |

- Each prompt gave the same token IDs in all four runs.
- Both replies are easy to predict, which suits long drafts. The forced M5 above gained nothing on an essay, and no free text was compared on the M1.
- A SQL guide was left out of the speeds because the replies differed: 1,021 tokens by default, and with five rows the limit of 2,048. Both repeated exactly. Blocks of six or more rows [round differently](muse-glimmer.md#native-dflash-2), which can send a greedy reply another way. The texts were not compared.

### 8x8 blocks for the prompt attention of Gemma 4, Qwen3.5 and GLM

**Kept: the prompt attention of Gemma 4 and Qwen3.5 multiplies 8×8 blocks directly in the matrix library**, with the routine that Qwen4 uses (`src/attention_blocks.h`), now for 256 or 512 channels a head and sliding windows. GLM-4.7-Flash runs the Qwen3.5 kernel in steps of 192 rows or more. It has not run on an M1 to M4. The native and scalar libraries are byte for byte the same, and so is the machine code of the Qwen4 and Muse Glimmer kernels in the matrix library, for M1 to M5.

Two designs were compared. Neither spills when compiled for M1 to M5, where the old kernels spilled 1,056 to 2,992 bytes per thread on an M1:

- **A (kept):** the SIMD groups first divide the rows and keys and leave the weights in threadgroup memory. Then they divide the output channels. It takes 96 to 104 registers on an M1.
- **B:** every SIMD group keeps 128 channels of its rows, as the old kernels do, and the groups add up partial scores once per 64 keys (`src/head_blocks.h`). It takes 92.

Microseconds per dispatch on the M5 Max (macOS 27.3, server stopped), median of 16 to 40 alternating rounds:

| Kernel | Heads / KV heads | Cached + new rows | Before | A (kept) | B |
| --- | --- | --- | --- | --- | --- |
| `gemma_local_prefill` | 16 / 8 | 0 + 128 | 269 | 50 | 33 |
| `gemma_local_prefill` | 16 / 8 | 6,144 + 2,048 | 32,440 | 2,681 | 2,562 |
| `gemma_local_prefill_w512` | 8 / 2 | 6,144 + 2,048 | 8,464 | 753 | 684 |
| `gemma_global_prefill` | 16 / 1 | 6,144 + 2,048 | 428,452 | 44,152 | 42,318 |
| `gemma_global_prefill` | 16 / 1 | 14,336 + 2,048 | 920,301 | 96,768 | 90,624 |
| `q35_attention_prefill` | 24 / 4 | 0 + 128 | 378 | 50 | 48 |
| `q35_attention_prefill` | 24 / 4 | 6,144 + 2,048 | 315,008 | 33,935 | 30,618 |
| `q35_attention_prefill` | 24 / 4 | 14,336 + 2,048 | 681,150 | 72,488 | 67,553 |

- **B is dropped, though it is 4 to 10% faster here on long prompts** and a third faster on 128 rows of a sliding layer. For Qwen3.5 it reads about 1.5 times as many bytes and shuffles 2.6 times as often as A, by operation count, which should weigh more on an M1. It also changes the code of the released Muse Glimmer kernels. If an M1 report shows long Gemma prompts limited by something other than memory, retest design B against A.
- 16 rows of Gemma at once spilled when compiled for an M3 in every version tried, so both designs read the keys and values once per 8 rows.
- `tests/matrix_attention_test.py` now covers these kernels, with the head layouts of every Gemma 4 size, image spans, ring wraps and GLM's split heads. The BF16 output of all three versions has the error of rounding alone.

Whole prompts on the same Mac, all groups forced to matrix kernels, one run each. Seconds to the first token:

| Model | Prompt | Before | A (kept) | B | Native |
| --- | --- | --- | --- | --- | --- |
| `gemma-4-12B-it-4bit` | 2,048 | 4.74 | 3.89 | 3.97 | 1.23 |
| `gemma-4-12B-it-4bit` | 8,192 | 26.7 | 17.0 | 16.8 | 5.51 |
| `gemma-4-e2b-it-4bit` | 3,000 | 1.68 | 0.95 | 0.95 | 0.27 |
| `GLM-4.7-Flash-4bit` | 3,000 | 6.43 | 3.07 | 2.88 | 0.67 |
| `Qwen3.5-4B-4bit`, `QUENCH_QWEN35_PREFILL=matrix` | 2,048 | 1.60 | 1.33 | 1.33 | 0.54 |

- 40-token replies differ in wording between all four, native included. The 12B names the right design with the right reason on every one. The E2B gets the question wrong on all of them.
- Qwen3.5's accuracy test (`tests/qwen35_prefill_accuracy.py`) passes on the matrix library with A. None of the 256 forced steps changed its choice.

**Not changed: Qwen3.5 still reads prompts with its row kernels below family 10.** The matrix route with the new attention against the row kernels, on the same forced M5, in seconds to the first token of `Qwen3.5-4B-4bit`:

| Prompt | Rows | Matrix | Rows / matrix |
| --- | --- | --- | --- |
| 16 | 0.031 | 0.028 | 1.09 |
| 32 | 0.043 | 0.041 | 1.07 |
| 64 | 0.075 | 0.070 | 1.06 |
| 512 | 0.482 | 0.326 | 1.48 |
| 2,048 | 1.990 | 1.331 | 1.49 |

- The mark set before the run was 1.5 times at 64, 512 and 2,048 tokens. All three miss it, the longer two narrowly. The margin is there because matrix kernels lost 1.2 to 1.35 times more than four-row steps between this M5 and an M1 Max, on Qwen4 with 0.3.4. [With 0.3.5](#qwen4s-new-attention-on-an-m1-max), reported later, it is about 1.1 times. By that figure the matrix route would be about 1.3 times as fast on an M1 at 512 and 2,048 tokens and no faster at 64. Each length has one run per route, because a mistake in the script skipped the repeats.
- The prototype used matrix prompt kernels whenever the device chose the matrix library. It worked in this run. Before changing the default, compare both routes on an M1 ([step 4](testing-other-macs.md#run-the-test)).

### Short prompts on matrix kernels

**Kept: a measured length below which Qwen4 reads four rows at a time, and at most five rows for Muse Glimmer's drafts, the pending token included.** Both applied only on fallback kernels. The draft limit has since been [dropped on matrix kernels](#glimmers-new-attention-on-an-m1-max) and stays on scalar ones.

Two M1 Max ran 0.3.3 on macOS 27, one with [32 GPU cores](https://github.com/DeeStiz/quench/issues/51#issuecomment-8033104159) and one with [24](https://github.com/DeeStiz/quench/issues/51#issuecomment-8034105494). Seconds to the first token. Four rows at 512 tokens is a median of three rounds, everything else is one round. Both ran `Qwen4-35B-A3B-oQ4e-mtp`, but their files differ (fingerprints `48030b15c0f5` and `60a97773cc59`), so compare columns within one Mac:

| Prompt | 32 cores, chunk 4 | 32 cores, one wide chunk | 24 cores, chunk 4 | 24 cores, one wide chunk |
| --- | --- | --- | --- | --- |
| 512 | 9.32 | 10.04 | 11.10 | 12.94 |
| 1,024 | | | 22.30 | 18.55 |
| 2,048 | | 23.72 | 44.86 | 30.95 |

- With 32 cores a wide step costs about 5.5 s plus 9 ms a row, which would leave a greeting waiting almost six seconds. With 24 it is about 7 s plus 12 ms a row. The [comparison above](#four-rows-against-wide-chunks) started at 512 tokens and missed it.
- Most of the fixed cost was the matrix fallback in `src/mpp_accumulator.h`, which shuffles values between SIMD lanes around every product. [Kernels without it](#8x8-blocks-in-the-matrix-kernels) replaced these after the runs below.
- On the 24-core Mac, chunk 9 took 219.53 s for 512 tokens in a single `quench bench` round with a longer limit. The reply was right. `quench diagnose` stops that chunk earlier on both Macs.
- That `diagnose` report had no kernel times. Loading took about 9.5 s of the ten seconds each sample had, and samples that ran out were left out without a note. Run by hand on 128 tokens, chunk 4 took 3.96 s of GPU time and chunk 128 took 8.23 s, 3.97 s of it in `affine_staged_q4_glu_dual32`. The ten seconds now start after loading, and a sample without times gives its reason.

M5 Max, macOS 27.3, live server stopped, BF16 KV, all 14 groups forced to matrix kernels in a private tuning directory. `Swift-Qwen4-35B-A3B-oQ4e-mtp` without drafts, one run each, seconds to the first token:

| Prompt | Matrix, chunk 4 | Matrix, chunk 2,048 | Native, chunk 4 | Native, chunk 2,048 |
| --- | --- | --- | --- | --- |
| 16 | 0.08 | 0.56 | 0.09 | 0.05 |
| 32 | 0.15 | 0.66 | 0.15 | 0.06 |
| 64 | 0.29 | 0.69 | 0.29 | 0.06 |
| 128 | 0.56 | 0.89 | 0.56 | 0.06 |
| 256 | 1.12 | 0.72 | 1.11 | 0.09 |
| 512 | 2.22 | 1.09 | 2.22 | 0.14 |

- The crossing is between 128 and 256 tokens here. The table above puts it near 590 on the 32-core M1 Max and near 680 on the 24-core one, so it has to be measured on each Mac. From this Mac's times at 64 and 512 tokens the server chose 186. Its first start took 36 s and the next, with a DFlash2 draft, reused the result and took 1 s.
- The limit first stopped at 512, the longer of the two lengths. It now follows the same line up to 1,024 tokens without measuring more, and never above the chunk. With the M1 Max times at 64 tokens estimated from the next two lengths in the table, it gives 589 and 683.
- Through the server, the first token of a 29-token chat came after 0.15 s instead of 0.68 s, and of a 119-token one after 0.54 s instead of 0.94 s. At 357 and 2,481 tokens the steps are the same as before. All replies named the right number where one was asked for and reached, but the wording can differ between step sizes, as it does between kernels.
- The first version compared the replies at 64 tokens too, and found no answer: after unrelated IDs, rounding picks another reply. Native kernels differ between step sizes there as well (four of the six lengths above). Only the 512-token replies are compared now, and those matched.
- Native kernels never measure this and keep their chunks.

`Muse-Glimmer-1.5-30B-INT4` with its assistant, 256 prompt and 128 reply tokens, tokens/s:

| Kernels | 4 rows | 5 rows | 6 rows | 8 rows | 16 rows |
| --- | --- | --- | --- | --- | --- |
| Matrix | 29.0 | 28.7 | 9.7 | 8.8 | 8.9 |
| Native | 86.0 | | | 84.5 | 84.3, 75.4 |

- From six rows Glimmer verifies on the wide kernels. All replies were identical. The automatic limit of five gave 28.8 and 29.2. On native kernels it stays at 16.
- Glimmer's prompt took 7.2 to 7.5 s on matrix kernels against 0.25 s on native ones, and four rows were no faster (7.28 s). The [two causes differ](#8x8-blocks-in-the-matrix-kernels).
- Qwen4 checks at most eight rows and has short kernels up to there. With DFlash2 on matrix kernels it replied at 74 to 166 tokens/s on the three longer chats, against 185 to 250 with its MTP head. DFlash2 was not timed on native kernels in these runs, so this may not be about the kernels.

With the new kernels, [an M1 Max](#the-new-kernels-on-an-m1-max) measured no length at which four rows are faster. Glimmer's limit [was wrong there](#glimmers-new-attention-on-an-m1-max).

### Fallback and diagnostic checks

- Forced all 14 groups to MMA in private caches on M5 using `Swift-Qwen4-35B-A3B-oQ4e-mtp` (fingerprint `a31e4d3a4c53`, BF16, plain). Two runs of the same combined binary chose different plans. First, on 160/176-token probes, wide first-ID times were 944/984 ms versus 709/774 ms at four. Decode totals agreed within 1%. Four won and was reused (10.87 s first automatic process, 0.94 s cached). In the second, 948/982 ms fell to 761/803 ms but summed decode rose from 615 to 677 ms. The 5% guard kept wide (11.71 s then 1.52 s). Both plans matched the two 40-ID references and all automatic and cached coding replies matched explicit four. Neither the test length nor the guard was sound ([above](#four-rows-against-wide-chunks)).
- On native M5 the same Swift export matched all 128 expected ledger IDs in three rounds at each of 4, 5, 9, 512 and automatic (2,048-token input). The 512-token recommendation was 512. Separate 128-token serialized samples showed `affine_short_batch` leading at 4 and 5, staged Q8 and Q4 at 9, and dual32 Q4 GLU and staged Q8 at 128. Counter overhead makes these unsuitable for real throughput comparisons.
- After one warmup, [15 measured reports](hardware-matrix.md) passed every native group. Only 8 met the timing rule across every group. The generated fast-start list therefore has no 0.3.3 M5 entry. Local checks still retain all passing native kernels.

## December 23, 2026 — Shared Metal fallback and profiles

The 40-core M5 Max (48 GiB, macOS 27.3 build 26C62) kept all native operations. The Metal 4.0 native and portable libraries were byte-identical to 0.3.1 at `22edacaa82c7` (SHA-256 prefixes `45876ff4f0c5` and `cd1c875fada1`). The 4.1 build compiled separately. Production was stopped throughout. These are M5 measurements. No other GPU family has qualified for a profile.

### Isolated changes

- Five nominal [qualification runs](data/tiles-m5.json) during development passed all three CPU comparisons in every group. For 5-row Q4, GPU medians were 5.62 µs native, 22.83 µs matrix and 62.00 µs shuffle. For 32 padded rows they were 15.50, 287.38 and 1,867.33 µs. For 64 padded rows they were 16.79, 289.67 and 2,107.00 µs. The early selector changed three choices on one run. A passing native kernel now always wins.
- The report command took 314–482 ms wall time across those five launches. Matrix generation runs offline and adds no inference work. A fresh tuning directory per process on Gemma (four alternating trials per build) gave median load and setup of 341 ms on 0.3.1, 473 ms with all three backends and shape checks but no profile, and 226 ms with the native profile. All 128 generated IDs agreed. OS file caches were warm.
- Forcing whole fallback libraries changed greedy IDs versus native on Gemma and Qwen4. The two fallbacks agreed on those 32- and 25-token inputs. On the 1,813-token Qwen4 input, forced shuffle exceeded 95 seconds. Forced matrix reached first ID in 6.25 seconds versus 0.51 for native and differed in output. Do not promote either on a working native path.
- Forced Gemma routes in an isolated tuning directory gave 3.33 s first ID for shuffle, 1.12 s for shuffle layout plus matrix projections and attention, and 0.35 s for all matrix. All three matched one another. A split 1–4 vs 5–8 Q4 route with native staged kernels passed live checks and matched the native output. These are single observations. Forcing a route exercises dispatch on M5 and does not emulate M1.

- Two forward/reverse observations per forced Qwen4 route on the 25-token task gave median first IDs of 15.41 s shuffle, 1.00 s mixed and 0.77 s matrix. The six replies matched one another at all 128 positions. The mixed plan kept the layout group on shuffle and used matrix for all timed operations.

### End-to-end checks

Alternating fresh generator processes, 128 greedy IDs, BF16 KV, chunk 512 capped to prompt length, no model autotuning. Compare the medians of six pairs. First ID excludes load and setup. Decode throughput is the generator's reported tokens/s. The model folders stayed fixed.

| Input | First ID ms, 0.3.1 → 0.3.2 | Decode, 0.3.1 → 0.3.2 | Metal bytes, both |
| --- | --- | --- | --- |
| Gemma 4 E2B 4-bit, 32 synthetic IDs, no MTP | 13.10 → 13.11 | 252.05 → 250.69 | 1,296,056,320 |
| Qwen4 35B abliterated oQ4, depth 2 MTP, 25-token intervals task | 64.05 → 63.08 | 220.00 → 220.70 | 21,903,720,448 |
| Same Qwen4, 1,813-token source review | 520.91 → 519.78 | 245.33 → 244.62 | 22,121,955,328 |

All 18 pairs matched every ID. The initial four comparisons per workload also matched, with decode changes of −4.0%, −1.5% and +1.9% respectively. Both series recorded fair thermal state and unchanged swap use (1,924.88 MiB). The repeat narrowed the spread to within 0.6%. This is evidence for keeping the M5 path, with no claim of a decode speedup.

The [diagnostic](commands.md#diagnose-a-model) on Swift Qwen4 35B oQ4e (fingerprint `a31e4d3a4c53`) matched 128/128 at chunks 4, 5, 9, 512 and automatic 2,048 in three rounds each, no drafting or swap writes. It recommended 512 for the 512-token ledger. A stubbed timeout at chunk 9 verified the next cases still ran. Candidate scoring and persistence tests covered an incomplete default and an exact two-round alternative. The M1 Max still needs a physical retest.

## December 23, 2026 — Operation selection

The first 0.3.1 candidate selected portable attention on an M5 Max after a 5-key value dispatch measured 16.0 µs against native 28.5 µs. The 512-token ledger matched 128/128 at chunks 4, 5, 9 and 512, and all eight embedded-MTP coding pairs matched the previous build at 128 IDs each. Decode medians were within 0.2%. Since this kernel can see up to 127 keys, [operation selection](hardware.md#check-metal-kernels) now requires a second timing win at that boundary. Use [diagnose](commands.md#diagnose-a-model) to collect both measurements.

## December 23, 2026 — Metal tile qualification

[Issue 51](https://github.com/DeeStiz/quench/issues/51#issuecomment-8015445618) reports a Qwen4 boundary failure on M1 Max. Run [the kernel check](hardware.md#check-metal-kernels) and repeat the ledger there before drawing a conclusion about its cause.

On M5 Max (40 GPU cores, 48 GiB, macOS 27.3 26C62), both implementations passed all exact probes. An earlier portable build failed the first product (3 vs −13) and was excluded. After inlining the shuffle loop and requesting full unrolling, the warmed GPU samples were 151.5 µs native and 3,949.2 µs portable. Native stayed selected. Forced portable Gemma 4 E2B matched 128/128 IDs but took 27.01 s to first ID on a 512-ID synthetic prompt. The optional Metal 4.1 run matched too. Portable is a costly fallback.

Compared with `4db9cb9774a9`, Metal 4.0 library hashes starting `4eda8a1bb5f5` and `45876ff4f0c5`, BF16 KV. On Swift-Qwen4-35B-A3B-oQ4e-mtp (`a31e4d3a4c53`), `quench bench` with 512 ledger tokens, one round and no drafts matched the expected 128/128 on both builds at each chunk of 4, 5, 9 and 512. On synthetic IDs (200 + (37i + floor(i/13)) mod 4000 for i from 0 through 511), each same-chunk comparison matched. Changing the chunk from 4 to 5 changed the continuation on both builds.

Qwen4-35B-A3B-abliterated-oQ4-mtp (config SHA-256 prefix `ceec6164f00a`), embedded depth 2, draft vocabulary 32768, `--no-autotune --chunk 512 --tokens 128`. Four fresh process pairs per input alternating order, all 1,024 IDs matched. Median seconds to first ID exclude setup. Decode rates exclude the first ID.

| Input | First ID, baseline → candidate | Decode IDs/s, baseline → candidate |
| --- | --- | --- |
| Merge intervals, 25 tokens | 0.0644 → 0.0654 | 221.13 → 221.58 |
| Review the first 5,800 characters of bench.c, 1,813 tokens | 0.4989 → 0.4974 | 281.61 → 282.33 |

Median setup was 0.4234 → 0.4350 s and 0.4455 → 0.4455 s respectively with a cached decision. Peak reported Metal allocation rose by 80 KiB to 22,121,955,328 bytes. Thermal state reached fair. Swap stayed at 2356.5 MiB. These short runs show similar throughput. They do not measure cold qualification cost or establish parity for other chips or models.

## Service and model quality

| Question | Result | Decision |
| --- | --- | --- |
| Can [`quench-server`](server.md) serve chat, 2K images, voice and video simultaneously without linking MLX/ONNX/SD? | Adding [`src/server_lanes.c`](../src/server_lanes.c) (GPU budget + FIFO coordinator) and [`src/server_media.c`](../src/server_media.c) (`dlopen` for `quench_image_lane.dylib` and `quench_voice_lane.dylib`, subprocess for `quench-media`) ran `Qwen3.5-4B` + `FLUX.2-klein-4B` simultaneously in `3.26 s` vs `4.44 s` sequential with bit-exact greedy text & PNG parity, plus 3-way simultaneous chat + image + CPU TTS/ASR (`tests/multimodal_server_test.py`). Untiled `2048×2048` FLUX.2 VAE hit `67.71 GiB` / `69.5 s` in swap; `2×2` overlapping tiled VAE decoding (`144×144` latent tiles, 256 px feather) dropped peak MLX to **`31.67 GiB`** (`46.0 s` total / `13.95 s` decode). Routing all MLX calls onto a dedicated worker thread in `image_engine.c` fixed MLX GPU stream affinity across HTTP worker threads. | Ship multi-lane serving with dynamic dylibs, tiled 2K VAE above `1024×1024`, CPU/ONNX voice lanes, and isolated `quench-media` video subprocesses (with `launchd` Homebrew `PATH`, `mlx-q6`/`768×512` defaults, `image_b64` normalization, and one-shot `init_image: "flux2-klein"`). |
| Can a [native MLX C LTX-2.5 backend](media.md#native-mlx-ltx-25-backend) beat 10 s/s at 512 × 512? | Replacing the `sd.cpp` encoder, DiT and audio VAE with native MLX C cut 512 × 512 4 s image generation from 66.04 s (`16.51 s/s`) to **35.25 s (`8.81 s/s`)** single-stage Q4 and **32.88 s (`8.22 s/s`)** two-stage Q4 (`34.56 s` / `8.64 s/s` two-stage Q6) with `corr >= 0.999` audio VAE parity and zero swap growth. Pure BF16 activations drifted on image-key (`cos 0.676`); hybrid FP32 residual/AdaLN/norm/RoPE + FP16 NAX restored `cos 0.9805` (`0.9978` text). Lowering DiT MLX cache from 6 to 2 GiB regressed 7–12.5 s. | Adopt native MLX C (`--sampler auto|mlx-q6|mlx-q4|sd`) with 6 GiB cache, 1-block double-buffering, and opt-in `--two-stage`. Keep `--sampler sd` and `--reference-decoder` for exact reference mode. |
| Can a custom Metal 4 MPP [`W4A8` NAX kernel](media.md#native-mlx-parity-and-benchmarks-on-december-15-2026) beat MLX `affine_q4`? | Raw `int8 × int8 → int32` NAX hit 90–107 TFLOPS (`1.74–1.90×` MLX at `M=1024`), but stock MLX `affine_q4` already sustained 51–59 TFLOPS, and per-group-64 rescaling outside NAX dropped fused `W4A8` to 9–16 TFLOPS (`0.16–0.28×` MLX, `cos 0.99996`). | Reject custom per-group-64 `W4A8` NAX; keep MLX `affine_q4`/`q6`. |
| Can we shorten [image preparation and audio decoding](media.md#initial-images-and-audio)? | The first-frame encoder returned the same tensor across seeds. Audio and video finished sooner together despite slower individual decodes. Moving audio weights to CPU raised footprint. | Share the first frame within each batch, opt into disk reuse and overlap work on mapped runs. Keep disk staging for audio. |
| Can clips share the [LTX sampler](media.md#resident-ltx-batches)? | Before first-frame reuse, three-clip batches saved 13.5% per text clip and little on the initial image. Peak memory increased. Nine batch MP4s matched separate runs byte for byte. | Use batches for variations. Check peak footprint when memory is tight. |
| Where does the [LTX transformer](media.md#short-audio-projections) waste GPU work? | Short audio projections underused the 64 × 128 tile. Halving activation precision changed the audio. Wider and taller output tiles slowed the text fixture. | Use 16 × 32 tiles for short K-quant projections and unpack paired Q5_K values on large ones. Keep activation precision. |
| Can [LTX sampling](media.md#m5-sampler) run faster? | Skipping evaluations changed motion and sound. Larger Metal K tiles preserved both test MP4s. | Keep all eight evaluations and offer the M5 kernel separately. |
| How should LTX load [Gemma and its connectors](media.md#ltx-prompt-encoding)? | Mapping GGUF directly and extracting the connector tensors cut a 55.94 s one-second export to 23.27 s. Reusing both embeddings took 9.19 s. Both matched the original. | Prefer the installed packed BF16 pair. Q8 changes both tracks. Keep buffered reads for smaller Macs. |
| How should [LTX-2.5](media.md#ltx-video-decoder) decode video? | Packing temporal taps into MLX 2D filters cut the 384 × 256 decode from 27.53 to 1.28 s. Memory mapping saved another 10.82 s end to end but raised peak RSS to 31.30 GiB. | Use the MLX decoder. The later prompt experiment supersedes the original buffered loading default. Keep the provider decoder available for comparison. |
| Should a [trellis export](trellis.md) replace the local primary? | oQ3h saved 4.03 GiB of Metal allocation in short DFlash2 runs. Both exports decoded more slowly than the original on code and arithmetic. | Keep abliterated oQ4 as the default. Use oQ3h to trade speed for memory. |
| Can trellis prefill reuse packed weights? | [Eight-row products](trellis.md#tiled-prefill) saved 31% on oQ3h and 53% on oQ4h at 6,184 input IDs. All 32 output IDs matched in both orders. | Use tiled dense projections above eight rows and group routed experts from 128 tokens. Keep the original short verification kernels. |
| Did Qwen4 meet the cold tool target? | The [December 11 runs](archive/dflash-performance.md#65536-token-tool-request) missed at 20–22 s. By December 13 [cooled runs](benchmarks.md) were below 12 s on both sides of some comparisons. [#179](archive/engine-audit.md#final-build) reached 11.4574 s versus 12.7591 s on oMLX rc2 at matched BF16 KV. | Use the final four pairs for a matched claim. The older builds, thermal conditions and cache formats changed together. |
| Why BF16 on the primary? | At 12,000 IDs with 2,048-row chunks [NVFP4 failed the KL bound](archive/engine-audit.md#precision-choice). It passed on one 1,536-row run. BF16 passed all three tested lengths at 2,048. | Keep BF16 for this model and budget for [higher memory pressure](archive/engine-audit.md#memory-pressure). Swift, Inkling and Nemotron-H still use NVFP4 locally. |
| Did answers improve? | [Strict scores](archive/engine-audit.md#task-results) stayed at 22/30. Low effort lost a point and extra high gained one at nearly twice the time. [Swift](swift-qwen4.md#sampling-sensitivity) rankings flipped with the seed. | Report formatting, underlying values, output lengths and elapsed time separately. Greedy ID agreement alone says nothing about task success. |
| Should clients request shorter reasoning? | [Step mode](server-api.md#experimental-qwen4-reasoning-budgets) chose the exact file 10/12 times against 8/12 unrestricted. Both missed the single-read target. | Keep the controls experimental. The configured service uses neither reasoning flag. |
| Can we reduce the OpenCode prefix? | With the plugin, [three exact description matches](server-api.md#experimental-opencode-tool-descriptions) saved another 440 IDs. Shortening edit, read and shell too skipped a required build step. | Keep the narrower set. Check actual cached IDs on follow-up requests, including [early marks](server-api.md#experimental-early-prefix-checkpoint). |
| Are more HTTP workers faster? | [Four correct replies](archive/m5-small-rows.md#concurrent-clients) finished one after another. The [queued client](archive/engine-audit.md#short-and-extended-workloads) waited about five seconds for a guide. | Workers allow concurrent HTTP handling. There is still one active generation. |

## State, correctness and load time

- **Sharing parked Qwen4 histories.** On the [16,384-ID NVFP4 prefix](archive/qwen4-sparse-trials.md#production-qwen4-parking), sharing whole, byte-checked host pages saved 330 MiB across four continuations and 770 MiB across eight branches. Keep partial pages and rolling state private. The savings measure parked host payload. GPU generation still uses one contiguous cache.
- **Returning to a long prompt.** With BF16, [1 GiB lost the continuation](archive/engine-audit.md#returning-to-a-long-prompt) and [8 GiB reached warning pressure](archive/engine-audit.md#local-service). Keep 2 GiB locally. Saving scores with the prompt recovered all 65,532 positions and took the median return from 1,650 to 203 ms. [Moving marks](archive/engine-audit.md#moving-save-points) and [delaying copies](archive/engine-audit.md#keeping-untouched-pages-in-place) addressed separate costs. The latter cut the intervening short chat from 406 to 77 ms.
- **Wrong cache hits.** [Inkling #178](archive/engine-audit.md#inkling-branches) drops snapshots whose global rows a new branch can overwrite. The return to a tree list previously repeated fruit with a reported 408-ID hit. Reusing only the 26 common IDs restored the correct answer. [Qwen4 #179](archive/engine-audit.md#qwen4-sampled-retries) skips an exact sampled snapshot if its score allocation failed. All 24 induced retries then matched fresh draws. Greedy and longer requests can still use that state.
- **Opening a model.** [Parallel page touches](archive/adapter-qualification.md#switching-costs) took 38–40 s and sharing compiler state showed no consistent win. [Read-ahead](archive/adapter-qualification.md#switch-read-ahead-trial) slowed the second Qwen4 switch from 5.73 to 6.85 s. [Explicit selection](archive/adapter-qualification.md#explicit-model-selection) moves the wait before chat. [Skipping a redundant clear](archive/engine-audit.md#starting-a-model) reduced warm-file-cache engine open time in 36/36 qualifying pairs, from 656 to 501 ms on primary BF16. Reset and rollback still need explicit handling. This does not establish a sub-two-second HTTP switch.
- **Images.** [Parallel attention and GELU](archive/adapter-qualification.md#image-encoder-timing) brought first content on two uncached Qwen4 inputs from about 2.75 s to under 0.9 s. [Feature comparisons](archive/engine-audit.md#image-input) exposed compiler-sensitive trigonometry. Check the exact features, requested details and cache status independently. A correct response under memory pressure may have bypassed the image cache.

## Qwen4 generation

| Trial | What to keep or avoid |
| --- | --- |
| [MTP vocabulary](archive/draft-vocabulary.md), [batched verification](archive/experimental-verifier.md) and [earlier sweeps](archive/qwen4-history.md#experiments-and-findings) | Depth two and a 32,768-ID shortlist balance cost and acceptance. Depth three and adaptive depth failed to justify a change. Only the draft head gets the shortlist. |
| [DFlash2 versus MTP](archive/engine-audit.md#draft-methods) | On the BF16 code, reasoning and copy prompts DFlash2 decoded 286, 312 and 486 IDs/s versus 223, 248 and 482 for MTP. All 54 launches reproduced the corresponding plain IDs. Eight target rows missed the tuning threshold over six. Keep six for the primary profile. |
| [Copied drafts](copy-drafts.md) | An eight-ID match and up to seven copied IDs won the [five versus seven versus off trial](archive/engine-audit.md#how-many-ids-to-copy) with both heads. Longer copies looked attractive on perfect repeats but rejected rows cost time on mixed text. |
| [Width and attention boundaries](archive/qwen4-verification.md) | Narrowing to four rows alone still diverged on Swift. Match single-row reductions and end blocks before plan changes. Around 1,024 and 2,052 keys, the earlier verifier disagreed on 9/11 prompts. Corrected DFlash2 and MTP matched all 11. Exact verification cost some copy throughput. |
| [Sparse trials](archive/qwen4-sparse-trials.md) | Four-range prefill changed IDs. Cooperative decode failed to improve throughput. Rendered segment caching saved only 1.47 ms on the largest repeat. None replaced the existing paths. |
| [Prefill](archive/adapter-qualification.md#qwen4-expert-row-gather) | Expert row gather and register expansion saved 128 MiB of scratch. [Reduced padding and parallel offsets](archive/adapter-qualification.md#parallel-expert-offsets) won 20/21 short pairs in the regular build. [Sparse selection](archive/adapter-qualification.md#sparse-index-selection) split the cooled 64K pairs. |
| [Small projections](archive/m5-small-rows.md) and [later alternatives](archive/engine-audit.md#q4-expert-and-q8-projection-alternatives) | Split Q8 helped selected shapes. Keep the smaller shared down projection on the prior path. Sharing Q4 work helped repeated experts and hurt distinct experts. One faster Q8 matrix path changed 559 values. |
| [Attention gate](archive/engine-audit.md#combining-attention-partitions), [expert router](archive/engine-audit.md#selecting-the-top-eight-experts) | Four-channel reduction improved two dense lengths by 4.7% with mixed sparse results. Retaining router exponentials won 34/36 decode pairs, usually by less than 1%. |
| [DeltaNet gate](archive/engine-audit.md#deltanet-gate-reproducibility) | A SIMD-group barrier left intermittent validation failures. The threadgroup execution barrier matched every comparison across 1,584 validation runs. Keep the regression on both language targets. |
| [Metal language target](archive/engine-audit.md#choosing-the-language-target) | Metal 4.1 won the first 12 decode pairs against noisy controls. With background activity controlled, 4.0 won three of four cold tool pairs. Keep 4.0 as default and 4.1 optional. |
| [Prefill profile](archive/engine-audit.md#prefill-profile) | All Q8 expansion accounted for only 0.311 s of 17.036 s instrumented GPU time. The 128 × 64 projections and routed Q4 products each accounted for over four seconds in aggregate. Reprofile on the deployed BF16 path before extrapolating from NVFP4. |

## Other adapters and music

- [Gemma 4 26B-A4B MoE and 31B modularization](google-models.md#gemma-4-26b-a4b-moe-verification-december-15-2026) split Gemma 4 into pure-C23 `gemma4_config`, optional `gemma4_moe` (8-bit router, top-`K` softmax × `per_expert_scale`, fused decode `gemma4_moe_geglu_q4`/`down_q4` for `m <= 8`, expert-grouped `affine_staged_q4` for `m > 8`), pure-C23 `gemma4_park` host-RAM conversation parking, parameterized `gemma4` text backbone/attention kernels, and standalone 27-layer `gemma4_vit` (`cos 0.9999988` vs FP32 `mlx_vlm`, `image_input` only when `audio_config` is null). On 26B-A4B, all 13/13 short MLX-LM IDs (`cos 0.99911–0.99999`) and 12/12 4,454-token MLX-LM IDs matched with 12B Unified unchanged (`cos >= 0.99970`). Adding GQA-grouped `gemma_global_gqa_parts` (8× less global KV bandwidth) and partitioned branchless `gemma_local_gqa_parts`/`gemma_local_merge` lifted 32,726-token decode from 27–33 tok/s (`31–33 ms/tok`) to **73.7–74.8 tok/s wall** (`90.6–91.4 tok/s` GPU, `10.9–11.0 ms/tok`), while short decode reached **86.10 tok/s wall** (`104.14 tok/s` GPU, `9.60 ms/tok`). Host-RAM parking restored 4K ring-wrapped alternating conversations in **87–94 ms** vs 942–968 ms cold with bit-exact parity, and `qc_loop_feed_id` + `copy_gram = 8` guard long-context agent turns against verbatim repetition loops and low-acceptance 4-gram MoE verify blocks.
- [Gemma 4 Unified](google-models.md#what-worked-and-what-failed) initially produced an invalid token. A layer trace found non-finite GELU values. Bounding tanh and switching to precise math restored all 13 greedy IDs on four MLX-LM fixtures. Keep the saturation guard when changing these kernels.
- [Gemma long prompts](google-models.md#long-prompts-in-opencode) stalled in Metal before the first token. Tiled projections, shared attention scores and partitioned decode completed a 38,430-token lookup. SSE comments between chunks let Quench detect a disconnected reader during prefill.
- [Gemma features](google-models.md#feature-checks) passed with real image, speech and video inputs. A generic question after speech elicited commentary. Putting an explicit transcription instruction first recovered the tested phrase. Tool follow-ups reused a prefix. Copy drafts preserved greedy and seeded outputs on the fixtures. Measure latency separately before claiming a speedup.

- [Inkling](archive/adapter-qualification.md#inkling-automatic-drafting) can pause low-acceptance DSpark proposals while keeping copies. Compare against explicit copy-only mode. Nemotron-H has no draft head. [Grouping its experts](https://github.com/DeeStiz/quench/commit/9b5015f001693096e9db26b6433e53142c757e0e) above eight rows cut 4,096-ID prefill on Lightning 30B-A3B 4-bit from 8.2 to 1.4 s, and 16,384-ID prefill from 33–35 to 5.9–6.2 s. Scratch at 2,048 rows rose from 0.30 to 0.78 GiB.
- Chat on the Neural Engine was explored early and showed no advantage. No measurement was kept, so treat it as unrecorded. The [embedding lane](server-lanes.md#local-text-embeddings) is the one path that uses it.
- [Packed Qwen3.5](archive/adapter-qualification.md#packed-qwen35-matrices) reduced Metal allocation at open by 70.8% on the 0.8B fixture. [Decode](archive/adapter-qualification.md#qwen35-packed-decode) improved on both measured sizes. Its loop sidecar belongs to fixed-ID and music workflows. Q8 has synthetic coverage only. Plain chat now supports conversation reuse, turn marks, host-RAM parking, [copied drafts](copy-drafts.md#hybrid-recurrent-adapters) (text/BF16) opt-in NVFP4 KV (`head_dim 256`) and XML tools.
- [ACE-Music](ace-music.md#validation-levels) passes the recorded synthetic pipeline checks. The [original DiT continuation](ace-dit.md#parity-gates-decision-and-evidence) missed its gate. The revised gate and streaming fix passed. Keep [CPU timeline](ace-flow.md), [decoder parity](audio.md) and [real renders](archive/adapter-qualification.md#full-music-pipeline) separate. Fast DiT cut the piano median from 15.19 to 10.37 s with fast decoding held on. Both options alter audio. Drums exceeded full scale even in FP32. Independent longer-track comparisons and listening remain open.

## December 17, 2026: tried and dropped

- **Hardware.** A tensor-free shader library (on December 16, 2026, 10 of the 26 shaders compiled at MSL 3.2 for macOS 15 and 16 failed; splitting them would change the M5 library and orphan saved profiles). A lower deployment target (all 26 compiled at 26.0 and 26.1, never run). A SIMD-group fallback for the `matmul2d` sites (34 when audited; not provably equivalent: accumulation order differs). Calibration on families 7–9 (candidates and the 3% threshold come from M5 measurements).
- **Binder spans.** A larger split threshold for copied tensors: identical spans on Gemma at 0–64 pages; on untyped checkpoints a 4-page threshold saves about 20–100 mappings for a few MiB mapped twice. Buffer count is no constraint (residency sets allow about 870,000).
- **Server planning.** Taking the default capacity from the largest that fits: it agrees from 36 GiB up, but on a 32 GiB Mac Qwen4's 65,536 default plans to about 22.1 GiB against a 21.33 GiB working set (10,240 positions fit), so the old default stays with a warning. Lowering a default silently (the Qwen4 plan runs up to 2.4% high). Replacing lane admission's estimate with planned bytes (it would change which lanes are evicted). Planning Gemma checkpoints whose `max_position_embeddings` is below 65,536. A "tight" verdict whenever less than a quarter of memory (at most 8 GiB) stayed free: Metal's working set already leaves 22–33% of memory to macOS, so the rule never bound first on any simulated Mac and only demoted 4 GiB Macs. "Tight" now means the last eighth of the working set.
- **Scratch from the builders.** A second hand-written request walker in the planner: sharing the real builder proves equality for free.
- **Qwen4 dimensions.** Kernel sizes as specializations (no shader uses function constants). Run-time reads of the fixed sizes (a value the kernels cannot honour only looks configurable). Raising the binding table for 64 layers (48 fits). A golden op-hash test (`build/qwen4_graph_test --dump` compares on demand). Single-kind layer lists (now refused).
- **Request queue.** Interrupting a running generation: resumed generations matched 24 of 24 IDs only with identical one-row steps, against 5, 6 and 5 of 24 with batched replay. Dropping a queued request on end of input alone (a half-closed client is valid; the server probes once with `100 Continue`). Peer address alone as the client (every local tool is 127.0.0.1). Keep-alive comments or a wait limit on by default.
- **Task suite.** Python `random` for generated prompts (its stream is not stable across versions; a SHA-256 counter is used). Unicode normalisation in grading. Treating 4 characters per token as exact.
- **CI.** GitHub Actions (#217, closed): the project does not use or pay for hosted CI. Pull requests are gated by Codex review, `make portable-test` on Linux and GPU checks on this Mac.

## December 18, 2026: tokenization, NemoChonk, embeddings and shared attention

| PR / area | Result | Decision |
| --- | --- | --- |
| Long prompt tokenization ([#250](https://github.com/DeeStiz/quench/commit/e4b70c060b577d2b293978a04e3f593a225374cd)) | Quadratic byte-merge scans slowed long Qwen4 and Tekken prompts in `src/tokenizer.c`. | Replace with linear-time merge tracking. |
| Grouped BF16 top-p sampling ([#251](https://github.com/DeeStiz/quench/commit/88b2400264b6959bfb748bca9af4969675fe5a48)) | Repeated BF16 logits cost 21.724 ms/draw on NemoChonk; grouping identical scores dropped it to 0.448 ms (all 4,480 seeded draws matched) and raised private-server sampled decode from 29.4–30.7 to 79.5–83.1 IDs/s. | Ship grouped BF16 top-p in `src/logit_sampler.c`. |
| NemoChonk scratch reuse & banded scores ([#253](https://github.com/DeeStiz/quench/commit/3b67969e609f1028e6d3dd90abde695249782d10)) | Reusing 11 buffers across phases and capping attention scores at 128 MiB bands cut scratch from 1,513 to 480.8 MB (984.6 MiB less Metal memory at 65,536 positions). | Adopt phase buffer reuse and banded scoring (`src/nemochonk_graph.c`, `src/nemochonk_attn.c`). |
| NemoChonk prefix reuse ([#254](https://github.com/DeeStiz/quench/commit/c9698bc5f279cc355483a163d581b266dd391bdc)) | One ~28 MiB host GDP snapshot reuses the live sequence and last prompt; 2,043-ID exact repeat skipped all IDs (`3,450 ms → 0.45 ms`). | Enable via `src/nemochonk_prefix.c` (`--no-reuse` disables). |
| Gemma 4 fused expert prefill ([#255](https://github.com/DeeStiz/quench/commit/cd7bda3842a8c9c98580decb53ab67c467873e5b)) | Gathering activations inside the tiled gate/up projections and fusing GeGLU cut 26B-A4B 2,048-ID first-ID median from 389 to 313 ms and scratch by 150.3 MiB across 50 matching runs. | Ship shared `src/expert_runs.h` gather/GeGLU prefill. |
| EmbeddingGemma 2 Core AI lane ([#256](https://github.com/DeeStiz/quench/commit/a81248942aa0c8c13927f60fec1481b11a152236)) | Optional `quench_embed_lane.dylib` (LiteRT-LM v0.21.0, macOS 27) opened in 462 ms cached on Neural Engine preference and ran 5.11 ms warm short / 14.69 ms warm long at 768 dims (`cos > 0.9999`), separate from chat queue and GPU budget. | Ship as an opt-in server lane (`--embedding-model`). |
| NemoChonk sparse attention ([#257](https://github.com/DeeStiz/quench/commit/2fe407dc73edc27378bdca7421a9650452adac26)) | Specializing 4 index heads and 256 channels matched bit for bit on 36 shapes (`0.334–0.338×` attention, `0.485–0.620×` index scoring) and lifted eligible 2,048-ID decode from 67.23 to 76.96 IDs/s. | Specialize those shapes while keeping general fallback loops. |
| Shared 256-channel `q35_attention` ([#259](https://github.com/DeeStiz/quench/commit/f94c5f375a697327e30ba3e6baf4aed089d119d3)) | Unrolling the 8-value/lane loop matched bit for bit on 36 shapes (`0.268–0.286×` median GPU time at ≥512 rows) and raised 4,096-ID decode medians on Qwen3.5 0.8B (`162.50 → 291.66 IDs/s`) and 4B (`77.81 → 108.30 IDs/s`). | Specialize 256-channel heads in `src/qwen35_ops.metal`. |

## December 18–19, 2026: Muse Glimmer, Qwen4 scratch and server additions

Unless a row says otherwise, the Glimmer rows use one recorded OpenCode xhigh session: 12 requests, 5,089 sampled output IDs, 349,831 reused prompt positions, on the 48 GiB M5 Max at up to fair thermal state. Each replay is a single fresh process. In every Glimmer row all target draws matched the plain decoder and all reused lengths matched. The [performance report](muse-glimmer-performance.md#how-to-read-the-timings) explains the timing columns.

| PR / area | Result | Decision |
| --- | --- | --- |
| NemoChonk input rows ([#261](https://github.com/DeeStiz/quench/commit/4aa6dc1b64812c10e502e3d20abb36934ec0e64f)) | Staging only the token rows a chunk needs cut Metal allocation at open by 424.84 MiB at capacity 65,536. The plan was 640 KiB below the measurement ([details](nemochonk.md#token-embedding-memory)). | Stage rows per chunk and leave dequantization to the existing kernel. |
| Server additions ([#262](https://github.com/DeeStiz/quench/commit/a7fea0d8e9fe86e9b83a64682487af7ae0a189f7), [#263](https://github.com/DeeStiz/quench/commit/7acdd949fee05a27ae2639579e45382f4e760e75), [#268](https://github.com/DeeStiz/quench/commit/dda1be9b851fa9273ff6f1078ee681d2eb222bd2)) | Lane admission uses cached planner bytes, so disk-backed tables such as Qwen4's PLE rows are not charged to `--gpu-budget-gib`. `POST /v1/messages` adds an Anthropic-format adapter and returns the matched stop string. `--models-dir` discovers local chat checkpoints and `GET /v1/opencode/models` publishes a catalog. `src/park_store.c` adds an on-disk snapshot store. | Ship all four. Opt-in Glimmer restart checkpoints ([#289](https://github.com/DeeStiz/quench/commit/2f0c76efc28cf924e0a7bceda5f93759c0c69e31)) and all six other parkers (#4) now use `src/park_store.c`, and live Qwen4 `POST /v1/messages` checks have passed ([current status](current-status.md)). |
| Muse Glimmer 1.5 ([#264](https://github.com/DeeStiz/quench/commit/d42c5ee56a46bf8807a9f992dc4b97017556854b)) | The official INT4 checkpoint loads without conversion. Greedy IDs matched the Python reference on 16 of 16, and matched across prefill chunk sizes on 32 of 32 and 16 of 16. Plain decode ran at 26.5–29.1 tok/s and prefill at 711 tok/s on 2,176 IDs ([verification](muse-glimmer.md#gpu-parity-and-speed)). | Register it as the seventh family, text only. |
| Qwen4 bounded index scoring ([#266](https://github.com/DeeStiz/quench/commit/23b787456d275b6f8572e70889890a5e89e04f0f)) | Reusing one score buffer across bands of query rows cut scratch from 938 to 810 MiB at 65,536 IDs with BF16 KV and from 1,194 to 746 MiB at 131,072 with NVFP4. All 15 pairs matched IDs and draft counters. Only one pair qualified for timing at 131,072 ([details](memory-planning.md#bounded-index-scoring)). | Adopt for memory. No speed claim. |
| Qwen4 mlx-lm text exports ([#267](https://github.com/DeeStiz/quench/commit/7c26ecc348eebddc7f81d2857ea060863783593d)) | The seven-shard `mlx-community` text export opens. It has no MTP head, so automatic MTP is off and decoding is plain ([guide](qwen4.md#mlx-lm-text-exports)). | Support it. An explicit positive `--mtp` still fails. |
| Glimmer context hook, compact tools and capacity ([#269](https://github.com/DeeStiz/quench/commit/7f05f038c600170606ba0519d496f9f7e26591b8), [#278](https://github.com/DeeStiz/quench/commit/789a463be9da8e43ef037153f5df21104f591a71)) | A fixed-length replay took 573.53 s at 65,536 capacity and 266.97 s with the hook, compact tool descriptions and 131,072 capacity. The second run needed neither the summary nor the checkpoint request. The hook alone at 65,536 still triggered a checkpoint. A later filter stops identical documentation ranges and search results being sent twice ([workload](muse-glimmer.md#december-19-xhigh-workload)). | Recommend all three for OpenCode. The comparison bundles context changes and is one run per configuration, so it shows no kernel gain. |
| Glimmer snapshots and background requests ([#270](https://github.com/DeeStiz/quench/commit/2d2240580bf060c750462d85fef22c955ebfb20a), [#275](https://github.com/DeeStiz/quench/commit/b3c2fe0bd65aee98601da03309b21caa79f36b5d)) | Glimmer keeps BF16 KV and prompt logits in host memory within `--park` and `--park-gib` and resumes after another request used the GPU. An exact retry draws again from saved logits. `--defer-opencode-background` lets a foreground request pass queued OpenCode titles and checkpoints ([conversation reuse](muse-glimmer.md#conversation-reuse)). | Ship both as opt-in. |
| Following recorded responses ([#271](https://github.com/DeeStiz/quench/commit/37a9e3d14e8fed59ca80b3d5e389e9c188348efa)) | A new seed can stop before the recorded length, which inflates acceptance and changes later reuse. The replay now samples at each position, records the draw and feeds back the stored ID ([method](muse-glimmer.md#following-recorded-responses)). | Use `--follow-output` for timing comparisons and keep the free-running replay as a separate check. |
| Glimmer fused prefill ([#272](https://github.com/DeeStiz/quench/commit/0f5b911dcc8a63ff8783ebcc0dfa422490cdf25f)) | Gate and up projections share one tile. Scratch fell from 288,608,000 to 208,166,912 B. The sum to first ID was 64.67 s before and 59.23 s after, but total time stayed within 1%, and in a second comparison the baseline spread exceeded the 6.0% difference in means ([prefill](muse-glimmer.md#glimmer-prefill)). | Keep it for the 28% scratch saving. No prefill speed claim. |
| Glimmer DFlash-2 ([#273](https://github.com/DeeStiz/quench/commit/c26572f60e4551f53f59c262718389238334c430)) | Decode took 220.31 s plain, 180.19 and 188.79 s with adaptive verification capped at five rows, and 206.02 and 206.25 s at a fixed four. Fixed widths of 8 and 16 decoded at 21.1 and 12.1 IDs/s against 30.5 at four ([sizing](muse-glimmer.md#sizing-the-dflash-2-target-batch), [assisted path](muse-glimmer.md#checking-the-assisted-path-on-opencode)). | Use adaptive width with a cap of five. |
| Glimmer activation sums and grouped heads ([#274](https://github.com/DeeStiz/quench/commit/19c358a08ecb4b70a20eb039d1f080b0597af16f)) | Median target GPU time fell 9.3% at two rows and 27.3% at five. Mean decode fell from 167.17 to 155.24 s. First-ID times varied enough that total time moved 1.0% ([sustained verification](muse-glimmer.md#sustained-verification-and-attention)). | Enable both on the same-position evidence. |
| Streaming top-k and saved dispatches ([#276](https://github.com/DeeStiz/quench/commit/eae26b348e406e7a695a331f5b243a60981954d0), [#277](https://github.com/DeeStiz/quench/commit/bfa246fa4a1236aec48cfddab12497b86dab0468)) | Non-GPU decode time fell from 7.76–7.83 s to 1.74 s with both. The narrow mask projection took a four-row prediction from 13.27 to 8.74 ms. Keeping one dispatch list per width saved 2.25 ms of host time per target batch. The combined build took 1.7% less total time than the mean of its controls ([reducing work](muse-glimmer.md#reducing-work-per-verification)). | Ship. Judge the smaller changes on same-position timings, not replay totals. |
| Glimmer attention key tiles ([#279](https://github.com/DeeStiz/quench/commit/f68b7892c50579661a89bc663135fbaad2af993b), [#281](https://github.com/DeeStiz/quench/commit/7c844c111c7ec8b6662910fb1761e7bafeaef6b5)) | Reading keys in small groups cut target GPU time by a median 3.65% (474 of 475 pairs). Skipping rescaling when the running maximum is unchanged, with layout-specific offsets, cut a further 3.60% (474 of 475). Replays went from 207.46 to 203.59 s and from 186.62 to 184.06 s ([key tiles](muse-glimmer-performance.md#reading-several-keys-at-a-time), [running maximum](muse-glimmer-performance.md#keeping-the-running-attention-maximum)). | Ship both. All BF16 scores matched. |
| Glimmer assistant projection and attention partitions ([#280](https://github.com/DeeStiz/quench/commit/1024b20d84e6aa7e153c9b25620d4413ac5102be)) | Decode fell 2.1% in aggregate and on 11 of 12 turns. The partitioned attention changes the assistant's reduction order, and accepted proposals moved from 3,179 of 4,594 to 3,177 of 4,597 ([assistant](muse-glimmer-performance.md#reducing-work-in-the-assistant)). | Ship. The target still samples every emitted token. |
| Shared OpenCode prompt start ([#283](https://github.com/DeeStiz/quench/commit/7e348a2ffbfaebbead87268187054f6d3cedfc2a)) | Two sessions in separate projects shared 3,262 prompt IDs, too few for the deep checkpoint. A second, low-priority checkpoint near 2,048 let the switch reuse 2,048 positions instead of none: 17.55 s to the first ID before and 14.23 s after on average over an ABBA run. All 72 target draws matched. Peak snapshots grew from 1,593 to 1,721 MiB inside the 2 GiB limit ([report](muse-glimmer-performance.md#first-request-and-reuse-across-projects)). | Ship. The shallow checkpoint uses spare space only and yields to chats and deeper checkpoints. |
| Glimmer verification indices and residual ([#282](https://github.com/DeeStiz/quench/commit/144d47d1a71264c78a5e0ad3ad28f13074ab1e7f)) | 32-bit weight indices and converting the 4-bit codes through half cut target GPU time by a median 8.57% (475 of 475). The specialized 6,656-channel residual cut a further 3.17%. The replay went from 182.55 and 182.35 s to 170.23 s, and decode from 42.75 to 47.58 IDs/s ([report](muse-glimmer-performance.md#verification-indices-and-residual-normalization)). | Ship all three. |
| Glimmer sampled replay and verification layout ([#285](https://github.com/DeeStiz/quench/commit/e862d64abf0fd240e8bca9f53ec3aaa861635ef5), [#286](https://github.com/DeeStiz/quench/commit/2a9d64ae30711fce570b44bc957d739f71bd8f0b)) | The [comparison tool](muse-glimmer.md#comparing-sampled-runs) checks draws before feedback. Changing the layout saved 0.462 s over 1,895 [verification batches](muse-glimmer-performance.md#distributing-short-verification-batches). |
| Glimmer prompt kernels ([#287](https://github.com/DeeStiz/quench/commit/393efac9a3d0d658a2f0c5a0fedca544db39a8bd), [#288](https://github.com/DeeStiz/quench/commit/ebfd1ddbb3369d06937db49845f69372c61db46f)) | [Projection and attention changes](muse-glimmer-performance.md#prefill-projections-and-visible-attention-tiles) reduced prefill work. [Skipping unused final-layer outputs](muse-glimmer-performance.md#last-layer-during-prefill) saved about 1.23 s on the affected chunks. |
| Glimmer restart and cancellation ([#289](https://github.com/DeeStiz/quench/commit/2f0c76efc28cf924e0a7bceda5f93759c0c69e31), [#290](https://github.com/DeeStiz/quench/commit/a026eb3660ef381316e6da4069ccd225601892e5)) | [Opt-in restart checkpoints](muse-glimmer-performance.md#restoring-a-cold-prompt-after-a-restart) restored 12,288 positions. [Stopping abandoned prefill](muse-glimmer-performance.md#cancelling-a-long-prompt) let a different question start responding in 1.98 s versus 20.06 s after a disconnect. |
| Glimmer assistant selection ([#291](https://github.com/DeeStiz/quench/commit/bca6563328f872d13e83982843ee8436e82ee0c1)) | With 35,088 new positions, the [shortlist and width policy](muse-glimmer-performance.md#fresh-processes-with-the-complete-selector) reduced mean decode from 108.23 to 105.50 s. The target still scores its entire vocabulary. |
| Glimmer engine trials after [#291](https://github.com/DeeStiz/quench/commit/bca6563328f872d13e83982843ee8436e82ee0c1) | [Matched projections, sampled proposals and INT8 prefill](muse-glimmer-engines.md) informed follow-up choices. Retain BF16 activations and the existing seeded sampler. |

Tried and dropped in this work:

- **Glimmer prefill.** Wider projection tiles did worse. A chunk sweep over 512, 1,024 and 2,048 rows found no faster universal size: the two 2,048 runs differed by more than the chunk sizes did at 65,536.
- **Glimmer verification width.** A fixed four rows (206 s of decode against 180–189 s adaptive) and target widths of 8 and 16, which emit more IDs per block but cost more per block than they return.
- **INT4 global KV for Glimmer.** The fastest packed kernel took 10–23% longer than grouped BF16 before the cost of packing. Both caches stay BF16.
- **A moving loop bound in the assistant projection.** Comparing the induction variable with a moving upper bound made the assistant slower on all 1,895 paired blocks at the same step count. The bound is constant now.
- **Replay totals as the test for small kernel changes.** Prefill time varied by several seconds between consecutive runs, so changes under about 3% are judged by rotating the kernels on identical positions in one process.

## December 19, 2026: affine projection routing

All rows ran on the 48 GiB M5 Max against a `489eb8a` build, with fresh `quench-generate --no-autotune` processes, BF16 KV and complete greedy output IDs compared. A/B prefill is the 3,000-ID fixture with `--chunk 1024` and 2 output IDs. Each arm had one unscored warm-up run, then 4 pairs in A,B,B,A,A,B,B,A order. Thermal state was 1 at both ends of every run, and swap stayed at 6.3 GiB used. One NemoChonk baseline run saw 1,200 swapouts and the rest saw none. Host load average was 3–12 because other sessions were building, so treat the ratios as indicative of size rather than precise.

| Area | Result | Decision |
| --- | --- | --- |
| Qwen3.5 prefill through staged affine rows | `affine_staged_rows_q4/q8` (`src/staged.metal`) takes the 64×64 matrix-unit tiles over exactly M rows (tail loads clamped, strided output, no padding, so planner scratch is unchanged). `q35_matrix_project` sends Q4/Q8 projections with M ≥ 16 and K, N divisible by 64 there. Greedy IDs matched the baseline on Qwen3.5 0.8B, Qwen3.5 4B and Sabi-Noema 1.5 (80-ID and 3,000-ID prompts), and on BF16 Dust (unchanged path). Prefill medians rose from 38.2 to 280.3 IDs/s on Sabi and from 356.2 to 1,861.0 IDs/s on 4B. | Shipped, then reverted the same day. A staged row rounds differently from `q35_affine_linear`, so a split prefill no longer reproduces a whole one: `make sabi-gpu-test` (whole versus `[1, n-1]` split logits must be bit-identical) failed, and a seeded Sabi run (temperature 0.7, top_k 20, top_p 0.95, seed 1234, 80-ID prompt) changed at output 33 of 64 against `489eb8a`. Re-land only with a route that keeps every prefill row on one kernel regardless of chunk size, or with an agreed change to that test. |
| NemoChonk GDP and attention prefill through the same rows | Prefill medians rose from 521.3 to 1,836.0 IDs/s. The 75-ID prompt matched, but on the 3,000-ID prompt output ID 15 of 16 changed (8655 → 3475). | Not shipped: the complete-ID gate failed. Re-qualify against `tools/nemochonk_reference.py` (is ID 15 a near tie?) before routing `src/nemochonk_{gdp,attn}.c` through `q35_matrix_project`. |
| Decode and verify (M ≤ 8) through `quant_affine_q4_r1..8` / `quant_affine_q4_nax` | Gemma 4 26B-A4B diverged at output ID 15 both plain and with 8 copied drafts. Gemma 4 12B, Qwen3.5 and NemoChonk matched. Sabi decode was 13.79 IDs/s before and 13.69 after, from one unpaired run per arm. | Rejected for every family. Keep `q35_affine_linear` for decode. |

## December 19, 2026: projections with the row kernels' bits

All rows ran on the 48 GiB M5 Max against a `4217fbe` build in one exclusive window, with complete output IDs compared. A/B runs used fresh `stream_cli` processes, one unscored warm-up per arm, then 3 pairs in A,B,B,A,A,B order. Prefill is the 3,000-ID fixture with 1,024-row chunks and 2 output IDs. Decode is 128 IDs (Sabi: 48) after a 4,096-ID prompt. Swap used rose from 6.6 to 9.5 GiB across the window, and host load averaged 6–8 because other sessions were building. Treat the ratios as indicative.

| Area | Result | Decision |
| --- | --- | --- |
| Many-row projections (`q35_affine_rows_q4/q8`, `q35_linear_rows`) | Lanes split K and nest the FMAs as `q35_affine_linear` and `q35_linear_range` / `quant_bf16_linear_small` do. Each simdgroup computes 8 rows by 4 columns. `make qwen35-rows-test` matched all 351 cases bit for bit: 17 Qwen3.5 and NemoChonk shapes at M from 1 to 1,024, three group sizes, ragged K, N and M, row offsets, strided outputs, and whole versus split chunks. Every greedy case matched: 0.8B, 4B, Sabi and Dust at 80, 3,000 and 4,096 IDs (Dust: 80 and 3,000), plus NemoChonk at 75 and 3,000. So did 40 seeded sampled runs of 64 IDs, `make sabi-gpu-test`, `make qwen35-parity-test`, `tests/qwen35_checkpoint_test.py` with 16-row chunks, and `tests/prefill_cancel_test.py` on Sabi, Dust, 4B and NemoChonk. Prefill medians rose from 299.9 to 615.3 IDs/s on 4B, from 31.7 to 70.9 on Sabi, from 293.1 to 417.1 on Dust (BF16), from 1,724.8 to 2,969.7 on 0.8B and from 429.2 to 795.6 on NemoChonk. Decode at 4,096 IDs keeps the same dispatches, since one-row steps stay on the row kernels, but medians were 0.8–1.7% lower: 87.4 against 86.8 IDs/s on 4B, 247.3 against 243.9 on 0.8B and 10.98 against 10.79 on Sabi. The 4B and 0.8B ranges overlapped; the Sabi ranges did not (10.98–11.00 against 10.73–10.92). The cause is not known. | Ship from 8 rows up for Qwen3.5 and for NemoChonk's GDP and attention projections. This re-lands the reverted staged-rows route without changing any output bit. It is slower than the staged tiles (Sabi 280 IDs/s on `489eb8a`). |
| Other register tiles | In the synthetic 1,024-row benchmark, an 8×4 tile per simdgroup was fastest or tied on all six shapes, with four simdgroups along the columns or two by four. The same tile with the simdgroups along the rows was 1–18% slower. 4×8, 8×8 and 16×4 tiles were 37–85% slower, and 16×2 was 7–80% slower. | Keep 8×4 with four simdgroups along the columns. |
| Span-ordered GQA attention with split keys | Each row's keys were split into up to 64 spans. Spans ran in parallel threadgroups, one per KV head, sharing K/V reads, and merged in order. Prefill, verify and decode gave the same bits as each other, but not as `q35_attention`. Single-run decode at 4,096 IDs rose from 94.2 to 102.1 IDs/s on 4B and from 253 to 329 on 0.8B. The 32,767-key kernel time fell from 1.57 to 0.42 ms. Greedy IDs diverged from the baseline at output 10 (4B, 4,096 IDs), 24 (0.8B, 4,096 IDs) and 29 (Dust, 80 IDs). The span records also needed free V-cache positions, because the planner pins the decode step's scratch. | Dropped: the order change alters output IDs. Grouping query heads that only shares K/V loads would keep the bits, but with fewer threadgroups at decode. Not tried. |

## December 19, 2026: copied drafts on the hybrid recurrent adapters

| Area | Result | Decision |
| --- | --- | --- |
| [Copies for Nemotron-H, Qwen3.5 and NemoChonk](copy-drafts.md#hybrid-recurrent-adapters) (speedup candidate O4) | Blocks of up to eight rows are verified in one forward, and the recurrent state is rolled back to the accepted rows: Mamba2 and GatedDeltaNet replay from a saved state, GDP restores per-row checkpoints. Complete greedy IDs matched plain `4217fbe` decoding across six fresh processes per prompt, and seeded sampling matched 4/4 per family. Repeated text went from 133 to 391 IDs/s on Lightning, 11.2 to 30.7 on Sabi, 99 to 213 on Qwen3.5 4B and 69 to 165 on NemoChonk. On a novel 3,000-ID document, copies gained 8–13% everywhere except Sabi (−3.0%, 4 of 9 copies accepted). | Enabled by default (`default_copy_gram = 8`), Sabi included, since its repeated-text gain far outweighs the document loss. Nemotron-H with NVFP4 KV and Qwen3.5 image prompts decode plainly. |

## December 20, 2026: Gemma 4 dense prefill GeGLU

| Area | Result | Decision |
| --- | --- | --- |
| [Fused dense gate/up/GeGLU](google-models.md#fused-dense-prefill) | From 16 rows, the dense FFN runs the expert kernel `affine_staged_q4_glu_dual32_geglu` in non-grouped mode, with an identity row map in the unused `up` buffer. A stage test matched every BF16 output. Against `68cb945`, 12 greedy cases on 12B and 26B-A4B matched (including chunk 997 and copied drafts), as did 16 seeded 64-ID runs. Whole and split prefill matched the baseline's logits bit for bit. Over 3 A,B,B,A,A,B pairs on the 3,000-ID prompt, median first ID fell from 1.935 to 1.856 s on 12B and from 0.4917 to 0.4867 s on 26B-A4B, with no range overlap. Decode was unchanged. | Ship in `src/gemma4.c`. Scratch is unchanged. |

## December 20, 2026: Qwen3.5 NVFP4 KV and decode after many-row prefill

All rows ran on the 48 GiB M5 Max in one exclusive window against a `68cb945` build. Fresh processes alternated per [benchmark acceptance](benchmarks.md). Every run stayed at nominal thermal state with no new swapouts. The window's results are in `results.jsonl` beside its driver (scratch, not committed).

| Area | Result | Decision |
| --- | --- | --- |
| NVFP4 KV for Qwen3.5 full-attention layers (speedup candidate O5) | `q35_kv_append_q4` and `q35_attention_q4` (`src/qwen35_ops.metal`) store and read the [`src/nvfp4.h`](../src/nvfp4.h) row: E2M1 codes in groups of 16 with FP16 scales, 160 bytes per head and position for head_dim 256. Attention keeps `q35_attention`'s key order, online softmax and merge, and decodes each lane's eight channels exactly in F32. `make qwen35-nvfp4-test` checks encoder bits, float64 attention (2^-7, as for BF16) and chunk equal to one-row steps. Quality follows the Nemotron-H rule (`tests/nemotron_h_compare.py`): complete greedy IDs, or a first divergence in the reference's top 5 within 0.5 logit. The reference was the same build with BF16 KV. 0.8B, 4B, Sabi and Dust each ran 80-, 3,000- and 4,096-ID prompts (Dust: 80 and 3,000) for 64 IDs. Short prompts matched (Dust diverged at ID 29 on a tie). Every other first divergence was a near tie, with gaps of 0–0.25. Prompt-end KL(BF16‖NVFP4) was at most 0.023. NVFP4 whole and `[1, n-1]` split prefill gave bit-equal logits. Parked and restored replies matched on 4B and Sabi (135 MB and 556 MB parked). `tests/prefill_cancel_test.py` passed 9/9 on 4B, Sabi and Dust with `STREAM_CLI_KV_CACHE=nvfp4`. 4B decode, three A,B,B,A pairs of 128 IDs: 89.90 against 89.61 IDs/s at 4,096 (ranges 89.06–90.01 and 89.00–90.44) and 47.54 against 47.45 at 32,768. Metal allocation fell from 2.87 to 2.77 GB at 4,096 and from 3.80 to 3.06 GB at 32,768. The first ID took 1.5% longer at 4,096 and 3% less time at 32,768. | Shipped opt-in (`--kv-cache nvfp4`, head_dim 256), with BF16 still the default. A server-wide `--kv-cache nvfp4` leaves Qwen3.5 alternates on BF16 (`nvfp4_named_only`). Copies are off under NVFP4, as for Nemotron-H. Decode is unchanged because `q35_attention` runs one threadgroup per head and row, which is latency-bound, not bandwidth-bound. |
| Qwen3.5 decode after many-row prefill (about 1.5% slower in an earlier Sabi run) | Sabi decoded 128 IDs right after a 4,096-ID prefill ("hot"), then 128 more after 30 s idle with the conversation reused ("cooled"), in one `stream_cli` process with GPU decode time. Arms were `68cb945` and the same commit with `Q35_ROWS_MIN = 2^30` (many-row kernels compiled but unused). Four pairs were run. Prefill took 44.9–51.4 s against 98.2–109.5 s. The many-row build decoded faster in all four pairs: hot medians 12.66 against 12.49 IDs/s, cooled 12.78 against 12.57. GPU time per ID was 78.4 against 79.5 ms. The gap between command buffers was 0.61 ms per ID in both arms. Both arms drifted from 10.5–11.5 to 12.5–13.1 IDs/s over the 20-minute series, far more than 1.5%. | Not reproduced; no change. Any difference is in GPU time, not host gaps, and lies within this machine's drift. Compare decode only within alternating pairs. |

## December 20, 2026: NemoChonk exact conversation reuse

Both windows ran on the 48 GiB M5 Max against `w4-baseline` (`adebf36`), which resumed after the IDs the live conversation had consumed. Results are in `window.jsonl` and `window2.jsonl` beside the drivers (scratch, not committed).

| Area | Result | Decision |
| --- | --- | --- |
| Resume NemoChonk only at the prompt checkpoint ([prefix reuse](nemochonk.md#prefix-reuse)) | Decode steps and copied-draft blocks are not prefill rows and can route near ties differently, so reusing the reply's KV, indexer rows and GDP state could change a later greedy reply. Now every reuse, live or parked, restores the last prompt's GDP state and replays the rest as prefill. `make nemochonk-prefix-gpu-test` passed 69 checks (copies off and on): every reused request's complete IDs and final logits equalled a fresh whole and split prefill. The baseline engine failed 32 checks, and all 14 of its reused requests differed from fresh (2 in output IDs). Over HTTP with copies and `--park 6`, all 9 greedy turns (a repeated-text turn, an exact repeat and three parked restores) equalled `--no-reuse`. The baseline changed the live turn X2 and the parked turn Y2. Non-reuse greedy and seeded IDs matched the baseline in 12 of 12 cases. Prefill cancellation passed 9/9 and 9/9 (copies off and on) and over HTTP, and memory pressure passed 6/6. Cached IDs fell to the last prompt (X2: 127 against 267 of 280). Cost over three A,B,B,A,A,B pairs of fresh servers: median first ID unchanged when cold (0.12 s), 0.06 to 1.90 s after a 1,600-ID reply, 0.06 to 0.28 s after 160–200-ID replies and 0.06–0.08 to 0.21–0.29 s on parked restores (swap 7.2–7.6 of 8 GiB used, no thermal warning). | Ship: the owner chose exactness over the extra reuse. Parked conversations now hold only their prompt rows and checkpoint, and selection compares what each conversation can resume. |

## December 21, 2026: cross-family host pipelining, O(1) copies and bit-exact `q35_affine_linear`

All kept-build rows ran on the 48 GiB M5 Max against `main` (`147c79d`) in one exclusive window with alternating fresh `quench-generate` processes (A,B,B,A after warm-up), strict complete-ID checks, unchanged Metal allocation and scratch bytes, and swap flat (`1.71–1.75 GiB` used; Gemma 4 plain stayed at thermal `[0, 0]`, longer cases at `[1, 1]`). Portable checks passed on Linux and GPU parity passed `stage_lifetime_test`, `native_graph_test.py` (381 kernels, 300 graphs), `hc_fusion_test.py`, `verify_rows_test.py` (55 cases), `stage_test.py` (50/50), `qwen35_signature_test.py` (35/35) and `qwen35_rows_test.py` (351/351 bit-exact).

| Area | Result | Decision |
| --- | --- | --- |
| Bit-exact `q35_affine_linear` (`R=1..8`, `BITS=4/8`) + `q35_rows_impl` unpack + vectorized `q35_attention` (`D=256`) / `q35_gdn_recur` (`D_k=128`) (`src/qwen35_ops.metal`) | Replacing `q35_affine_linear`'s runtime `for (r < rows)` loop over `a0[8]/a1[8]` (which spilled to thread-local memory) with compile-time `template <uint R, uint BITS>` + hoisted `ctz(group)` preserved all 351/351 `qwen35_rows_test.py` cases bit for bit. Combined with vectorized `B4`/`float4` loads in `q35_attention` / `q35_gdn_recur` and host pipelining, `Gemma4-26B-A4B` rose `97.16 → 108.32 tok/s` plain (**+11.5%**) and `261.15 → 344.62 tok/s` copy-draft (**+32.0%**, `105/105` accepted); `Qwen3.8-27B-4bit` rose `19.77 → 27.39 tok/s` plain (**+38.5%**, TTFT `−11.9%`), `61.09 → 68.46 tok/s` copy-draft (**+12.1%**, TTFT `29.51 → 27.32 s`, `−7.4%`), and on 4,309-ID prefill decode rose `15.51 → 20.37 tok/s` (**+31.3%**) with bit-exact TTFT `52.18 → 48.03 s` (**−8.0%**). | Ship. Zero logit or chunk-boundary drift across Qwen3.5, Gemma 4 and NemoChonk. |
| Metal 4 flat C dispatch, process-wide pipeline cache, dual-bank `qd_graph_cache` & 2-slot async decode pipelining (`src/stage_device.m`, `src/graph_cache.{h,c}`, adapters) | Eliminated per-op ObjC `NSArray`/property dispatch via `StageFlatList` + cached `IMP` + PSO elision, pre-allocated per-slot semaphores and handlers (fresh `MTL4CommitOptions` per commit; reusing `MTL4CommitOptions` hangs commit #2 on macOS 27.3, and `MTL4CommandQueueDescriptor.feedbackQueue` hits `SIGTRAP`), added process-wide `pipelineCache` (`0.52 ms` in-process reload) and overlapped host encoding of step `t+1` during GPU execution of step `t`. `Nemotron-H-30B-A3B` plain decode rose `128.35 → 133.38 tok/s` (**+3.9%**, TTFT `−5.9%`, prewarm `−8.5%`), `Muse-Glimmer-1.5-30B` DFlash-2 rose `45.11 → 46.98 tok/s` (**+4.1%**, TTFT `−5.8%`, `87/101` accepted), and Glimmer plain cut wall-vs-GPU host gap from `0.39` to `0.18 tok/s`. | Ship across Gemma 4, Qwen3.5, Nemotron-H, NemoChonk and Muse Glimmer. |
| O(1) exact-gram 4-way hash copy drafter (`src/copy_draft.h`) & ARM64 NEON DFlash walk (`src/dflash.c`) | Hashing the full `gram` into 32,768 4-way buckets (512 KiB) with backward collision-overflow fallback matches the linear scan identically (`tests/copy_draft_test.c`, including 65,536-ID history and repetitive templates). `Qwen4-35B-A3B` DFlash2+copy matched `95/151` accepted at `257.26` vs `259.39 tok/s` (`−0.8%`, within run noise, TTFT `−6.7%`, prewarm `−4.5%`). | Ship. |

Tried and dropped in this pass:

- **Variable-length `min_gram = 4` copy-draft fallback (`src/copy_draft.h`).** Matching 4-token suffixes on repetitive structured prompts caused false proposals on `Gemma4-26B-A4B` copy-draft (`acc 105/105 calls=22 → 93/129 calls=34`, regressing wall throughput `−32.4%`, `248.60 → 167.98 tok/s`). Removed; keep exact full-`gram` matching only.
- **`affine_vector_fast2_q{4,8}_r{5..8}` (2 output rows/SG for Qwen4 wide verify).** Microbenchmarked `0.94×–1.00×` on 9 of 12 real Qwen4 shapes due to doubled register pressure while `x` already hits L1. Dropped.
- **4-dispatch compact unique-expert grouped MoE (`R=2..8`) on Qwen4 & Gemma 4.** Even after eliminating register-array spills with `tg_slots[8]` + full unrolling, cold-SLC microbenchmarks ran `0.73×–0.93×` against the existing 2-dispatch fused kernels (`moe_routed_glu` + `moe_routed_down_combine` / `gemma4_moe_geglu_q4` + `gemma4_moe_down_q4`), because M5 Max's L2/SLC already deduplicates repeated experts while two extra barriers and the `slot_out` round-trip add latency. Dropped.
- **Qwen4 chunkwise WY NAX Gated DeltaNet (`delta_wy_prep` + `delta_wy_scan`, `C=64`).** Verified numerically (`cos = 0.999989` out, `0.999997` state) and `1.05×–1.09×` hot in isolation, but 48 MiB/layer of intermediate `wy_wu`/`wy_L` DRAM traffic (`+8.4 MiB` scratch) evicted SLC during full 4K Qwen4 prefill, making chunk 0 slower (`420 → 438 ms`, overall TTFT `1,274 → 1,326 ms`) against zero-scratch `delta_scan_prefill_4`. Dropped.
- **Qwen4 `hc_window_up8_mix_fast` `C=4` (`R=5..8`), hoisted `float4` `moe_shared_*` and `FileWord` casts (`src/stages.metal`).** `C=4` + hoisted `moe_shared_*` regressed Qwen4 DFlash2 GPU throughput by `−5.6%` (`R=5..8` occupancy/grid drop), and `FileWord` byte-aligned casts still showed `−2.0%` GPU vs `main`; reverting `src/stages.metal` restored parity (`−0.8%` within noise). Dropped.
- **Disk `MTL4PipelineDataSetSerializer` archive (`src/stage_device.m`).** `serializeAsArchiveAndFlushToURL:` returned `NO` (`error == nil`) on macOS 27.3 for compute-only serializers, while Apple's system shader cache already cuts cross-process warm compile from `606.7` to `41.2 ms`. Kept only the in-process `pipelineCache` (`0.52 ms` reload).
- **TG-staged 64-row bit-exact `q35_rows64` (`64×4` & `64×2`).** Passed 351/351 bit-exact checks, but lost on every `M = 1,024` shape in `qwen35_rows_test.py --bench` (`sabi.down` `36.17` / `78.21 ms` vs `20.13 ms` for zero-TGEM `q35_rows_impl`; `nemochonk.wo` `9.66` / `4.97 ms` vs `2.81 ms`) due to register pressure (`64×4`) or losing column reuse on `x` (`64×2`). Dropped; kept zero-TGEM `q35_rows_impl` with hoisted `gshift` and `BITS=4/8` specialization.
- **Qwen3.5 NAX staged prefill + fused GLU + NAX FA2 `D=256` (`affine_staged_q4`/`affine_staged_q4_glu` + `q35_attention_prefill_nax_d256`).** Measured on `Qwen3.8-27B-4bit` 4,309-ID prefill: cut TTFT **4.56×** (`52.57 → 11.52 s`, `−78.1%`, zero extra scratch, `16/16` exact greedy IDs after 4K prefill), and `q35_attention_prefill_nax_d256` ran `7.73×–12.51×` faster (`52.81 → 4.24 ms` at `pos0 = 2048, rows = 2048`). Not landed by default because, as recorded on [December 19](#december-19-2026-affine-projection-routing), mixing NAX prefill tiles with `q35_affine_linear` breaks Qwen3.5's bit-identical whole-vs-split logit invariant (`make sabi-gpu-test`, `make qwen35-parity-test`, `make qwen35-checkpoint-test`; a 27-ID prompt also flipped token 114 of 128 on a near tie). Revisit only with an agreed change to that invariant or an opt-in prefill precision mode.

## December 21, 2026: Qwen3.5 matrix-unit prefill

The [cross-family pass](#december-21-2026-cross-family-host-pipelining-o1-copies-and-bit-exact-q35_affine_linear) held this back because whole and split prefill no longer share every bit. The owner then replaced that rule for the matrix route with an accuracy check. The limits were fixed before measuring: a forced step's own choice within 0.5 logit of the row kernels' best and in their top 5, and prompt-end KL at most 0.02.

| Area | Result | Decision |
| --- | --- | --- |
| Speed | Fresh `quench-generate` processes on the 48 GiB M5 Max against a clean `01a6dbb` build, alternating, chunk 2,048, BF16 KV, `--no-autotune`, no thermal warning, swap flat. Median first ID: 0.8B 0.676 to 0.190 s and 4B 3.859 to 0.845 s (3,000 IDs, 4 pairs), Dust 6.184 to 5.953 s (3,000 IDs, 4 pairs), `Qwen3.8-27B-4bit` 36.44 to 7.81 s (4,309 IDs, 3 pairs), Sabi 18.45 to 4.42 s (1,500 IDs, 3 pairs). The first-ID ranges did not overlap except on Dust (6.04–6.32 against 5.84–6.08 s). Scratch and Metal allocation were unchanged. Decode kernels are the same: medians moved by at most 2.8% with overlapping ranges, except 0.8B, which read 8% faster. | Ship as the default from GPU family 10. |
| Accuracy | `tests/qwen35_prefill_accuracy.py` forced the row kernels' greedy IDs through the matrix route, whole and in uneven chunks. Over 34 prompt cases and 1,024 forced steps, 12 choices changed, with a largest gap of 0.125 logit. The largest prompt-end KL was 0.0024, and 0.0093 at any step. | Pass. |
| Synthetic checks | All 65 kernel cases held to float64, with the row kernels' error as the yardstick (`make qwen35-prefill-test`). On the tiny checkpoints both routes passed 97 of 97 checks against the float32 oracle, with similar median errors. | Pass. |
| Row route | `QUENCH_QWEN35_PREFILL=rows` still gives bit-identical whole and split logits on all five checkpoints, and the 351 row-kernel cases, the packed-against-expanded checkpoint test, prefill cancellation and the chat server tests pass. | Keep as the switch and the reference. |

Dust at 1,500 IDs measured the same on both routes (3.04 against 3.09 s over three alternating pairs). An accuracy run had shown 4.31 against 2.37 s, but it ran every row case first.

## December 21, 2026: Qwen4 DFlash2 draft models

Two public fine-tunes of the RadixArk DFlash2 draft load without code changes, since their `config.json` matches the original. We compared them on the 48 GiB M5 Max with the abliterated oQ4 target, the engine at `17ec56b`, BF16 KV, copied drafts, 2,048-row chunks, `--no-autotune` and greedy decoding. Each of 16 prompts ran twice per draft in rotated, then reversed order, in fresh processes at thermal state 1. The same prompt and draft differed by a median 1.1% between runs (at most 6.1%). All 96 runs returned the same IDs for a prompt whichever draft was used.

| Prompts (four each) | RadixArk IDs/s | [incoai](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) `c5a9152` | [r12](https://huggingface.co/audreyt/Qwen4-35B-A3B-DFlash2-r12) `0ac0b46` | IDs per block |
| --- | ---: | ---: | ---: | --- |
| Short tool calls | 139.4 | 176.3 (+26.5%) | 295.6 (+112.0%) | 2.58 / 3.36 / 5.39 |
| Coding sessions, 7,271–21,895 prompt IDs | 165.7 | 172.2 (+3.9%) | 175.8 (+6.1%) | 2.76 / 3.22 / 3.13 |
| Code | 193.8 | 182.4 (−5.9%) | 185.7 (−4.2%) | 3.23 / 3.22 / 3.18 |
| Chat | 157.0 | 150.7 (−4.0%) | 154.8 (−1.4%) | 2.37 / 2.41 / 2.39 |
| All | 168.9 | 167.2 (−1.0%) | 176.8 (+4.7%) | 2.72 / 2.87 / 2.92 |

Rates pool IDs over the median decode time of each prompt, so long replies weigh most. In the coding sessions three replies of 29–146 IDs gained 21–32% with r12, while a 448-ID explanation lost 1.5%. On code and chat the fine-tunes accept about as many drafts but propose more of them, so their blocks are wider for the same yield. Prompts above 21,895 IDs were not compared. r12 is the better candidate for agent work.

A server comparison added sampled requests. Eight fresh `quench-server` processes ran in the order RadixArk, r12, r12, RadixArk, r12, RadixArk, RadixArk, r12, alone on the GPU, with BF16 KV, 2,048-row chunks and a 131,072-ID capacity. Each sent the same 32 streamed requests: eight prompts, each once greedy and three times at temperature 0.6 (top-p 0.95, top-k 20), up to 300 IDs. The Mac cooled for 81–137 s before each process until its thermal pressure level read 0. It read 0 again after six of them and 1 after two r12 runs. Resident memory was 5.3–6.0 GiB, swap in use 6,955–6,979 MiB and one-minute load 2.4–4.6. Rates pool IDs within a process, then take the median of four.

| Prompts | Greedy IDs/s | Change | Temperature 0.6 IDs/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Tool calls (3) | 160 → 327 | +105.0% | 149 → 324 | +117.3% |
| Coding session, 7,271 prompt IDs (1) | 162 → 205 | +26.5% | 162 → 202 | +24.5% |
| Code (2) | 227 → 217 | −4.5% | 228 → 218 | −4.7% |
| Chat (2) | 166 → 164 | −1.1% | 155 → 152 | −1.8% |

Every greedy reply matched across drafts. Sampled replies repeated exactly between processes with the same draft and seed, but only 8 of 24 matched across drafts, so changing the draft changes what a seed returns. An earlier four-process run without cooling slowed by up to 23% on code between two RadixArk runs and was discarded. Pass r12 with `--dflash` to use it.

We also compared the RadixArk draft with its published greedy tokens per step, at eight rows without copied drafts, on 12 prompts of our own. Counted up to the end of each reply, the oQ4 target gave 5.76 on math, 4.55 on code and 2.10 on chat, and a 4-bit build of the base model gave 6.02, 4.46 and 2.26. The card reports 5.80 (GSM8K), 4.93 (HumanEval) and 3.01 (MT-Bench) on full datasets. This does not suggest a fault in the draft path, but three chat prompts are too few to explain that gap.

## December 21, 2026: Qwen4 hyper-connection kernels and draft width

Two ideas for faster Qwen4 decode on the 48 GiB M5 Max, both against `17ec56b` with BF16 KV and `--no-autotune`. Neither shipped.

| Area | Result | Decision |
| --- | --- | --- |
| Hyper-connection kernels | One SIMD group per output column for `hc_window_up8_mix_fast` (four streams share the activation loads, no barrier) and two columns per SIMD group for `hc_window_down8_inject` at 6–8 rows. All 1,015,520 values compared matched the current kernels. Over 80 weight sets at six rows, up went from 13.56 to 11.40 µs and down from 11.74 to 11.11 µs. In the engine, four alternating pairs on each of three prompts moved decode GPU time per ID by −1.0 to +0.9% plain and −0.5 to +1.3% with six-row DFlash2. All IDs matched. | Drop. The isolated gain did not reach decode. |
| Verification width | Every block verified at eight rows on 16 prompts (2,517 blocks, 512 IDs each), with block times from forced widths 3–8 on two of them. Median block time at 3, 4, 5, 6, 7 and 8 rows was 12.77, 13.56, 15.59, 16.43, 18.16 and 20.03 ms, drafting included. The replay ignores the cost of changing width. Against the default rule (slope 0.082, up to eight rows), slope 0.140 predicted +1.2%, the measured cost table +0.8% and the table with acceptance fitted on the other 15 prompts +1.0%. With the costs of one prompt alone the fitted rule fell to +0.0%. | Keep the default. Not built, since the prediction is below the tuner's 3% step and within run variation. |
| Saved tuning | The last profile holding a DFlash2 cap (six rows, slope 0.140) dates from December 18. Profiles include the shader library digest, so each later shader build fell back to the defaults. The replay puts that profile 1.7% behind the default. | No retune needed. |

The selector's confidence is close to the real acceptance rate: 0.98 at 0.995, 0.75 at 0.85, 0.46 at 0.55 and 0.19 at 0.25. The first draft was accepted 69% of the time. Choosing the best width with hindsight would give 226.5 IDs/s against 204.9 for the default rule, so width alone is bounded near 11%. Larger gains need better drafts.

`tests/hc_fusion_test.py` now covers both kernels at one to eight rows. The current up kernel differs from the older unfused chain by one BF16 step on 72 of 901,120 values. Plain and verified rows both use it, and every row count matches its one-row form.

## December 21, 2026: cheaper Qwen4 DFlash2 drafts and draft trees

Measured on the 48 GiB M5 Max with the r12 draft, BF16 KV, copied drafts and `--no-autotune`, in fresh alternating processes with no thermal warning. Every greedy run returned the same IDs as `main`'s engine (`17ec56b`).

| Idea | Result | Decision |
| --- | --- | --- |
| Shorter draft vocabulary | Score head rows 0–98,303 and the 288 rows at the end, 98,592 of 248,320, unless one of the conversation's last 64 IDs lies outside them. On 16 prompts of up to 256 IDs (main, new, new, main), total decode wall time improved 4.5% and GPU time 3.5%. Single prompts moved by −0.4 to +7.1% wall. | Kept, on by default. |
| The same without the fallback | About +3% on six of eight prompts, but −9% on Spanish, where 8% of output IDs lie outside the shortlist (Japanese: 26%). | Fallback added. |
| 4-bit draft weights | The q, o, gate, up and down projections quantized at load in groups of 64, with a fused SwiGLU kernel. Proposals were accepted less often (821 blocks against 808 over eight prompts), for −2.2% wall and −1.5% GPU. With the shortlist it gave +1.1% wall against +0.9% for the shortlist alone, before the fallback. | Dropped. |
| Draft trees | CPU replay of 1,539 recorded blocks. With seven proposals always verified, a best-first tree yields 3.29 IDs a block against 2.99 for the chain. When both choose their width by the engine's row cost (slope 0.082), the tree gains 1.3% if it costs nothing extra and loses 4.2% at 1 ms a block. Trees of up to 15 nodes gave 1.5%. | Not built. It would also need tree versions of the DeltaNet, sparse attention and PLE kernels. |

With the server's live settings (main, new, new, main), median decode speed over 32 streamed requests rose from 199 to 208 IDs/s greedy (+4.7%) and from 193 to 201 at temperature 0.6 (+4.3%). All eight greedy replies matched. Sampled replies repeated exactly on the same build, and 22 of 24 matched across builds, so the shortlist can change what a seed returns.

At the first rejected proposal, the target's ID was the draft's second choice 33% of the time, its third 14%, and outside its 16 candidates 28%. The replay covers greedy output only.

## December 21, 2026: bulk copies and 8-bit prefill for Qwen4

| Idea | Result | Decision |
| --- | --- | --- |
| [Bulk copies](copy-drafts.md#bulk-copies-with-dflash2) | Copied runs verified 64 or 128 rows at a time with the prefill kernels: +52 to +174% on replies that copy a file, no gain elsewhere. An earlier trial of 9–16-row copy blocks used the verification kernels, at about 2 ms a row. At 8,192 IDs a prefill chunk averaged 59 ms for 64 rows, 74 for 128 and 108 for 256, so 32 rows gain little and 256 cost more when rejected. | Kept as `--bulk-copy`, off by default because near ties can change greedy text. |
| 8-bit activations in prefill | Not built. MLX's kernel ([ml-explore/mlx#4802](https://github.com/ml-explore/mlx/pull/4802)) reports 1.18–1.23× on 4-bit and about 1.2× on 8-bit projections on an M5 Max from 256 rows. Those products took about 56% of a 2,048-row Qwen4 chunk in the December 10 trace, which bounds prefill near +10%. oMLX reports +15–24% on its own kernels ([jundot/omlx#5945](https://github.com/jundot/omlx/pull/5945)), not reproduced here. | Closed for now. The gain is small and lossy, and MLX later turned its version off by default over precision. |

## December 22, 2026: wider verification for Muse Glimmer

| Idea | Result | Decision |
| --- | --- | --- |
| [Matrix-unit verification of 6–16 rows](muse-glimmer-performance.md#sixteen-row-verification) | Sixteen rows cost 63 ms against 55 for five. Coding replies decoded 33–85% faster, 20 real OpenCode steps about 1%. | On by default, limit 16. `--dflash-max-rows 5` restores exact agreement with plain decoding. |
| Raw or lightly discounted confidence for the width | The first schedule gained as much on code but slowed the essay, because the assistant is overconfident. Using raw confidence was worse still. | Replaced with a fitted acceptance curve. |
| Always drafting 15 proposals | About 1.6 ms a block over drafting four, inferred from the essay's 3.5% loss at equal acceptance. | Short drafts while fewer than one proposal a block is accepted. |
| Exact codes with per-group scaling in the tile | 88 ms for all projections against 45 for the half tile. | Dropped. |
| Attention split counts as powers of two, as in LFM3 | Only the first 4,096 positions can change, because the count is fixed after that. Three recordings starting at 1,636–2,550 positions, replayed twice per process in two alternating passes against `da2c9cb`, first replay: essay 40.2 → 39.4 IDs/s, rewrite 98.6 → 97.4, tool call 143.3 → 134.8. The unchanged build's second replay in a process was only about 1% faster than its first, so new saved graphs cost little next to Glimmer's longer steps. | Dropped. |

## December 22, 2026: 8-bit prompt inputs for Muse Glimmer

[8-bit prompts](int8-prefill.md) round the inputs of the attention and feedforward projections while a prompt is read. Kernel times are medians of seven to nine alternating rounds at 2,048 rows on the 48 GiB M5 Max, for the 6,656 → 19,968 and 19,968 → 6,656 matrices. Two sessions are quoted, and the BF16 kernels took 10.7 and 13.3 ms in the first, 9.3 and 9.8 ms in the second. Compare only times from the same session. Accuracy is against FP32 on the CPU over 512 positions of a document, where BF16 has a mean KL of 0.0002. **Shipped as an option, off by default.** In the engine it cut the time to the first token of an 8,192-token prompt from 12.96 to 8.74 s, and replies to four long prompts scored 0.45% worse ([speed and quality](int8-prefill.md#quality)).

| Idea | Result | Decision |
| --- | --- | --- |
| One rounding step per 256 inputs instead of one per token | The [pilot](muse-glimmer-engines.md#int8-prefill-quality) and the checkpoint's own recipe use one step per token: mean KL 0.0207, 41 of 512 top choices changed. A step per block gives 0.0023 and 13. The rounding moves an input vector by 1–2% instead of 4–9%. The best kernel with block steps was also the fastest one tried. | Kept. |
| A zero point per block, so its smallest and largest values take the end codes | Mean KL 0.0023 → 0.0011, 13 → 11 of 512 top choices changed. That study always kept zero inside a block's range. The kernel does not, so its steps are the same size or smaller. Second session: 5.83 → 5.86 ms and 6.28 → 6.26 ms. A whole feedforward block took 19.0 ms without and 19.8 ms with it, within the spread of both (17.7–21.9 and 17.8–22.2), against 30.8 ms in BF16. | Kept. |
| Weight codes unpacked to bytes in threadgroup memory, signed 8-bit products in 64 × 64 tiles | First session: 10.7 → 5.6 ms and 13.3 → 8.4 ms. Second: 9.3 → 5.8 ms and 9.8 → 6.3 ms. Packing the inputs adds 0.05 and 0.25 ms. The products alone, without scales, take 6.0 and 6.4 ms, so the unpacking and scaling cost little. | Kept. |
| Packed 4-bit weights read in place by the matrix units | First session: 8.3 and 9.0 ms with signed inputs, 8.3–8.8 and 9.2–9.5 ms with unsigned inputs and weights. | Dropped. |
| One SIMD group per tile, or 64 × 128 tiles | First session: 14.2 and 15.3 ms for the first matrix. | Dropped. |
| 8-bit inputs from 64 rows up, not only for full chunks | Second session, 64 rows: 0.39 → 0.31 ms and 0.52 → 0.43 ms. | Kept. |
| One kernel for gate, up and SwiGLU, as the BF16 path has | First session: 17.4 ms at best, against 21.4 ms for the BF16 kernel. Second: 12.5 ms for two separate products (symmetric rounding), against 19.9 ms. | Two separate products. The second multiplies into the gate's output in place, so it needs no buffer. |
| 8-bit inputs for the DFlash-2 assistant | Its context projection is 33,280 inputs wide, past the buffer sized for the target, which a graph test caught before any run. Its share of the prompt time was not measured. | The assistant stays in BF16. |

## December 22, 2026: trials for 8-bit prompts in MLX files, and Metal 4.1 FP8

Kernel timings and CPU studies on the 48 GiB M5 Max. None of these kernels has run in the engine, so nothing here is a speed claim for a model.

MLX files keep one scale per 64 weights, too few for one matrix product. The trial re-rounds each 256 weights to signed bytes with one step while it unpacks them. Times are medians of nine rounds for 5,120 ↔ 17,408 matrices, the size of Qwen3.8 27B's feedforward layers. KL is against FP32 on the CPU, over 512 positions of one document for Qwen3.5 4B and 256 for Qwen3.8 27B.

| Idea | Result | Decision |
| --- | --- | --- |
| 8-bit inputs with one step per 256, weights re-rounded | A feedforward block: 26.4 → 18.9 ms at 2,048 rows, 7.2 → 4.4 at 512, 1.76 → 1.25 at 128. Mean KL 0.0110 for the 4B and 0.0029 for the 27B, against 0.0004 for both in BF16. | Open: try it in the engine. |
| The same with a zero point per block | Mean KL 0.0054 and 0.0019. The trial kernel took 19.3 ms and is wrong: 3–5% from the exact sum of its own codes, where the kernel without a zero point is within 0.5%. | Open: fix the kernel first. |
| One step per token | Mean KL 0.0530 and 0.0344. | Dropped. |
| Gemma 4 | FP32 itself scored a perplexity above 4,000 on the document, with and without `<bos>` for the 12B. The cause is not known, so its numbers are not used. | Open: compare with unmodified mlx-lm. |

Metal 4.1 multiplies FP8 weights directly. Only Nemotron Decision has such weights, in 99 projections with 24% of its multiply-adds. The estimates add up kernel medians for those projections.

| Idea | Result | Decision |
| --- | --- | --- |
| Native FP8 products | 30.9 → 14.1 ms per read at 128 rows, 75.7 → 52.7 at 512 and 269.8 → 214.8 at 2,048. Whole reads take 171 ms at 232 tokens, 672 at 670 and 5,429 at 2,183, so the saving would be about 11%, 4% and 1%. | Not enough alone for a second shader library. The whole 4.0 and 4.1 libraries have still to be compared. |
| Metal 4.0 products that expand FP8 inside the tile | 17.9, 59.2 and 237.0 ms, with the same accuracy. Most of the gain comes from no longer writing expanded weights to memory. | Open: this one also runs on macOS 26. |

## December 22, 2026: LFM3-VL and its DFlash2 draft

Tokens per second are over the same [16 prompts](lfm3.md#speed), greedy then sampled, on the 48 GiB M5 Max. Plain decoding ran at 255–267 on the 4-bit model and 127–128 on BF16. Runs in different GPU sessions vary by about 10%, so compare within a row.

| Idea | Result | Decision |
| --- | --- | --- |
| DFlash2 drafting | Final build: 4-bit 261–266 → 296–331 greedy and 260–267 → 287–322 sampled, BF16 127 → 197 and 188. Prose and some translations are slower with it. | On when the draft is present. |
| Attention split counts as powers of two | The count grew every 64 positions, and each of 16 row counts then needed a new saved graph. Real steps took 10–11.6 ms where the kernels predicted 8.4–9.0; afterwards they agreed (9.4). Glimmer computes its split count the same way (`mg15_decode_parts`), but [did not gain from this](#december-22-2026-wider-verification-for-muse-glimmer). | Kept. |
| One kernel for post-norm, residual add and next norm (`lfm3_residual_norm`) with projections regrouped | 328 → 269 barrier intervals, and a plain step at position 600 went from 4.23 to 3.87 ms across two sessions. | Kept. |
| Draft projections packed while loading | A draft pass took 3.73 ms in BF16, 2.99 in 8 bits and 2.68 in 4. On the 4-bit model BF16 gave 248 / 229, 8 bits 262 / 240 and 4 bits 260 / 245; on BF16 182 / 177, 191 / 184 and 194 / 184. Four bits cost 0–3% of the tokens per step. | 4 bits, groups of 64. |
| Matrix-unit tiles from 9 rows instead of 16 | Verifying 9–15 rows of the 4-bit model fell from 11.8–13.0 ms to 7.9. | Kept. |
| Wide BF16 row kernel from 5 rows instead of 8 | Five to seven rows fell from 12.0–15.9 ms to 8.3–8.4. | Kept. |
| Verification limit of 5, 8 or 16 rows | 4-bit, mean of two runs: 303 / 286, 312 / 295 and 314 / 305. BF16: 196 / 186 at 8 and 197 / 188 at 16. | 16. |
| Fitted acceptance curve | Unlike Glimmer's assistant, this draft's confidence is nearly right (0.75 is accepted 60% of the time, 0.93 85%, 0.98 98%). `0.75 p + 0.25 p^8` scored a held-out log loss of 0.473 against 0.484 for the shared rule and 0.519 for Glimmer's curve, but in a replay changed 4-bit speed by under 1% (BF16 +4%). | Shared rule kept. |
| Pausing the draft while it does badly | Replay: the worst prompt rose from 166 to 208 tokens per second, the average fell or stayed level. | Not built. |
| MLX FP32 on the GPU as the reference | Up to 10% off on image rows, where Quench agreed with MLX on the CPU. | FP32 references run on the CPU with dequantized weights. |

Not tried: 4-bit weights expanded to half in a 16 × 32 tile as in Glimmer, a shorter vocabulary for the draft's head (0.95 ms of its 2.7), and starting the next draft while the target verifies.

## December 22, 2026: repetition penalty for LFM3

4-bit LFM3 could reason about a coding request without ever answering. The checkpoint asks for a repetition penalty of 1.1, which Quench did not have for chat models.

| Check | Result | Decision |
| --- | --- | --- |
| Is it Quench? | Eight prompts, two seeds, 5,000 tokens, 4-bit: Quench left 3 of 16 unfinished and mlx-vlm 4 of 16, all on the two coding prompts. mlx-vlm with the penalty left none. | A missing setting, not a wrong logit. |
| Penalty of 1.1, same prompts | Unfinished replies went from 3 to 2 of 16 on 4-bit and from 0 to 1 of 8 on BF16. Two of those three had reached the answer. | The limit was too low to judge by. |
| Penalty of 1.1, four coding prompts, 12,000 tokens | [Unfinished](lfm3.md) 5 → 1 of 16 on 4-bit and 1 → 0 of 8 on BF16, with 30% and 44% fewer new tokens. Decoding was 8% and 15% slower. | On for LFM3, off elsewhere. |
| Agreement with mlx-vlm | Of 7,241 greedy penalized IDs, plain and drafted, 7,173 were mlx-vlm's first choice for the same history and the rest were within 0.18 of it. Scored without the penalty, 433 were more than 0.5 away. | Kept. |
| The penalty in the draft's scores too | The selector's 16 candidates per slot got the same penalty, counting earlier proposals of the block. Ten prompts, up to 700 tokens, two alternating passes: 4-bit 269 → 274 tokens per second and BF16 191 → 185, with single passes 4–10% apart. Accepted proposals went from 44.7% to 46.0% and from 43.7% to 45.3%, but slightly fewer were accepted per token. | Dropped. |

## December 22, 2026: seven models on one 4,096-token prompt

Seven checkpoints on the 48 GiB M5 Max in one exclusive window, `quench-generate` at `9b0ba5f` against mlx-lm on MLX 0.32.5. The prompt asks for a C file with one variable renamed: the start of `src/tokenizer.c`, cut so that the chat template gives 4,096 tokens (4,097 on Cascade-3). Each run is a fresh process that writes 256 greedy tokens, three per setting in alternating order. Quench ran its defaults, BF16 KV and 2,048-row chunks. mlx-lm read the prompt once before the timed pass. Quench's thermal state was 0 in the first round of the 4B and 1 in every other run. Swap in use fell from 8.4 to 7.0 GiB. Medians from the [data](../benchmarks/models-2026-12-22.csv):

| Checkpoint | Plain, tokens/s | Copied drafts, tokens/s | First token | Metal memory | mlx-lm, tokens/s | mlx-lm, first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 4B, 4-bit | 124.4 | 125.0 | 1.07 s | 2.67 GiB | 148.1 | 0.77 s |
| Qwen3.8 27B, 4-bit | 19.9 | 21.7 | 7.96 s | 15.03 GiB | 27.7 | 7.63 s |
| Gemma 4 12B, 4-bit | 38.8 | 116.6 | 3.41 s | 7.54 GiB | 48.8 | 3.60 s |
| Gemma 4 26B-A4B, 4-bit | 98.1 | 248.5 | 0.90 s | 14.23 GiB | 74.0 | 1.41 s |
| Cascade-3 30B-A3B, 4-bit | 129.6 | 127.0 | 0.99 s | 17.09 GiB | 138.4 | 1.15 s |
| Nemotron 3.5 Lightning 30B-A3B, 4-bit | 117.6 | 116.6 | 1.13 s | 17.09 GiB | 112.3 | 1.50 s |
| Muse Glimmer 1.5 30B, INT4 | 23.4 | — | 7.52 s | 13.78 GiB | did not load | — |

Plain decoding is slower than mlx-lm on the 4B, the 27B, Gemma 4 12B and Cascade-3, and faster on Gemma 4 26B-A4B and Lightning. On the 4B the gap grows with the context: 132.6, 124.4 and 72.7 tokens/s at 160, 4,096 and 16,384 prompt tokens, against 156.6, 148.1 and 127.4 (two runs of 192 tokens at the first and last length). The [Qwen3.5 decode kernels](#december-22-2026-qwen35-decode-kernels) have since changed the 4B and the 27B.

Every setting repeated its own IDs in all rounds. Copied drafts changed one reply, on Gemma 4 12B from output 62. They pay off where the reply repeats the prompt: Gemma 4 copied 209 of 210 and 216 of 223 proposed tokens, the other models at most 25. The Glimmer adapter has no copied drafts.

## December 22, 2026: running a checkpoint's own chat template

A small interpreter in C (`src/jinja_*.c`) runs the `chat_template` of a checkpoint, and [`src/chat_template.c`](../src/chat_template.c) turns a request into what the template expects. No model uses them yet. The reference is `apply_chat_template()` in transformers 5.25.1 with Jinja2 3.1.6.

| Check | Result |
| --- | --- |
| 24 installed checkpoints, 19 requests with three settings each | Same text and token IDs, or refused by both. One difference is intended: a control token's name typed in a message stays text. DeepSeek's template has no place for tools. The reference drops them, Quench refuses the request. |
| 25 templates from 37 checkpoints, 920 random conversations each | Same text, or refused by both. |
| 20,000 random templates and 1,200 damaged copies of real ones | Same text, or refused by name and line. An iterator can't be used again after a loop or filter took part of it, because Python's result depends on how far it got. |
| Upper and lower case of every Unicode character, value of every decimal digit | Same as Python 3.15. The C library on macOS got 220 of them wrong, `Ύ` among them, so the interpreter has its own table. |
| Templates written to hang or to fill memory | Each ended within 7 s in a build with sanitizers, using at most 330 MiB. |
| Speed on an x86 Linux worker | 82 messages take 0.3–2.7 ms. 4,002 messages (2.4 MB) take up to 70 ms, except on Gemma 4 (0.36 s) and gpt-oss (0.54 s). |

The interpreter is about 4,000 lines plus a generated table, where the [design](roadmap-models.md#prompt-templates) estimated 1,500.

The renderers in `src/chat_<family>.c` were then compared with the templates on 1,000 random conversations, with the same settings for thinking. Text parts were joined and `developer` messages renamed to `system` first. Counts are of conversations that both accept:

| Checkpoint | Both accept | Same text | Where the rest differ |
| --- | ---: | ---: | --- |
| Nemotron 3.5 Lightning | 1,000 | 1,000 | |
| Qwen4 text export | 986 | 986 | |
| LFM3-VL 2B | 986 | 986 | |
| Qwen3.8 27B | 977 | 977 | |
| Muse Glimmer 1.5 | 461 | 461 | The template also adds the current date, which was removed for this count |
| Inkling-2 Mini | 845 | 729 | Quench can drop the reasoning of earlier turns, the template can't |
| Qwen3.5 4B | 977 | 947 | A stray `</think>` in a reply |
| Cascade-3 | 1,000 | 873 | Blanks around the text before a tool call |
| Gemma 4 12B | 349 | 260 | `null` arguments, `response` schemas, text next to a call that has no result yet |
| Ornith-1.5 9B | 977 | 384 | The renderer drops the reasoning of earlier turns, the template keeps it |

Dust isn't listed because its renderer has a fixed prompt of its own. The random conversations are full of blanks, stray tags and odd schemas, so these shares don't describe ordinary use. Gemma's renderer also refused 331 conversations that its template accepts. One cause matters in practice: a tool parameter with `anyOf`, `$ref`, a list of types or no type fails the whole request.

**Decision.** New families use the template, and existing renderers stay. The agreed rule replaces one only when both give the same prompts for every installed model. Ornith and Gemma 4 can't meet that rule, because their renderers are the side that is wrong or refuses. Making an exception for those two is proposed, not decided. The Qwen4 oQ builds and NemoChonk come without a template, so they keep their renderers.

## December 22, 2026: Qwen3.5 decode kernels

The [seven-model comparison](#december-22-2026-seven-models-on-one-4096-token-prompt) found plain decoding slower than mlx-lm on the 4B and the 27B. Decode steps now have [kernels of their own](server-api.md#qwen35-decode-kernels) on every supported GPU ([`src/step_ops.metal`](../src/step_ops.metal)). `QUENCH_QWEN35_DECODE=rows` keeps the old ones.

Decode tokens/s on the 48 GB M5 Max, medians with the range, over alternating fresh processes that write 256 greedy tokens for the README's rename prompt. The window was limited to ten minutes: the 4B got three rounds, and the 27B two and a third mlx-lm run. The Mac was not idle, and Quench's thermal state was 1 in every 27B run. The decode kernels were ahead of `main` and of mlx-lm in every round, by 4 to 12% over mlx-lm on the 4B and by 6 and 21% on the 27B. Quench is `main` at [`cc801e0`](https://github.com/DeeStiz/quench/commit/cc801e076bbfa3e2bc1c78474d0d9ae0d8f975e2) and the decode kernels at [`2de68b7`](https://github.com/DeeStiz/quench/commit/2de68b7a75349fd495310988c68103dc739142cd) without drafts. mlx-lm read each prompt once before the timed pass. [Data](../benchmarks/qwen35-decode-2026-12-22.csv).

| Model and prompt | mlx-lm | `main` | Decode kernels | Output against `main` |
| --- | ---: | ---: | ---: | --- |
| Qwen3.5 4B, rename, 4,096 IDs | 157.2 (154.6–160.3) | 130.4 (122.9–130.9) | 174.7 (161.0–179.1) | differs from output 105 over 256 |
| Qwen3.8 27B, rename, 4,096 IDs | 31.6 (28.2–31.9) | 25.5 (23.4–27.7) | 33.8 (33.6–34.1) | differs from output 47 over 256 |

The first token still comes later than mlx-lm's: 1.02 s against 0.66 s on the 4B and 6.11 s against 5.21 s on the 27B, medians. Prompts keep their kernels, and `main` took 0.98 and 7.03 s.

Dust, Sabi-Noema and the 0.8B passed the accuracy and copied-draft checks below but were not timed.

**Where the time went.** GPU time per step at 4,096 keys, from per-dispatch timestamps:

| 4,096 keys | 4B before | 4B now | 27B before | 27B now |
| --- | ---: | ---: | ---: | ---: |
| One row, whole step, quiet GPU | 7.62 ms | 5.57 ms | 34.2 ms | 28.4 ms |
| One row, stamped | 9.13 | 6.53 | 49.9 | 34.4 |
| Products, with the small operations now inside them | 6.00 | 5.86 | 40.0 | 32.1 |
| Attention, with its norms, RoPE and append | 1.87 | 0.32 | 4.0 | 1.3 |
| Residual adds and norms on their own | 0.63 | in the products | 3.0 | in the products |
| Recurrence | 0.25 | 0.27 | 1.1 | 0.8 |
| Eight-row verify block, stamped | 18.8 | 14.9 | 92.3 | 82.8 |

Stamps add time to every dispatch, and the 27B's stamped rows ran on a warm GPU. The quiet 27B step was timed one product rounding earlier (see the dropped 16-channel sums below), which left the 4B's one-row time unchanged.

**The prototype.** It changed two things: the shared attention from 256 keys, and the 4-bit products of shapes with a multiple of 512 channels. Decode tokens/s over two rounds of alternating fresh processes without drafts, on the 48 GB M5 Max:

| Model and prompt | mlx-lm 0.32.3.dev8 | `main` | Prototype | Output against `main` |
| --- | ---: | ---: | ---: | --- |
| Qwen3.5 4B, 4,096 IDs | 151.0, 150.6 | 127.6, 127.7 | 156.1, 156.1 | identical over 192 |
| Qwen3.5 4B, 16,384 IDs | 136.0, 134.1 | 80.7, 77.7 | 134.1, 130.5 | first difference at output 99 |
| Qwen3.8 27B, 4,096 IDs | 26.0, 24.8 | 18.7, 19.4 | 23.1, 23.6 | identical over 128 |

Against a 32-bit CPU reference on the 4B over 96 steps, mean KL was 0.000238 for `main`, 0.000285 for the prototype and 0.000260 for mlx-lm, with the same top pick 96 of 96 times in all three. The 27B was still about 8% behind. Its 34.4 ms step spent 28.0 ms in products and 2.9 ms in 128 norm calls, which is why the kernels now fuse the small operations.

**What changed.**
- Attention: every query head used to read the keys and values of its key/value head again. One SIMD group now walks a run of keys for all of them and keeps each head's running softmax in registers. A second kernel merges the runs. It uses 64 runs, or 128 with six query heads per key/value head.
- Products: a packed weight is rebuilt to F16 where the old kernels round it to BF16, which cuts that rounding error to an eighth. One row reads 16 channels per lane at a time. A verify block reads 8 at a time in the same order, because its sums need the registers.
- Small operations: norms, SiLU gates, the short convolution, residual adds and output gates run inside the projections beside them.

**Accuracy.** The rounding change is intentional, so the kernels are held to an [accuracy rule](server-api.md#qwen35-decode-kernels) instead of equal bits. `make qwen35-decode-accuracy` forces the row kernels' greedy IDs through the decode kernels for 64 steps. Every pick must stay within 0.5 logits of the reference's best and in its top five, and the mean KL divergence at or below 0.005:

| Checkpoint | Mean KL after 27, 600 and 3,000 IDs | Picks changed | Largest gap of a changed pick |
| --- | --- | ---: | ---: |
| Qwen3.5 0.8B | 0.00031, 0.00047, 0.00017 | 1 of 192 | 0 |
| Qwen3.5 4B | 0.00048, 0.00037, 0.00052 | 3 of 192 | 0.0625 |
| Qwen3.8 27B | 0.00029, 0.00089, 0.00070 | 2 of 192 | 0.0625 |
| Dust 9B | 0.00018, 0.00020, 0.00024 | 0 of 192 | — |
| Sabi-Noema | 0.00042, 0.00025, 0.00034 | 1 of 192 | 0 |

Against a 32-bit CPU reference on the 4B, 256 forced steps per prompt. The decode and row kernels differ by less than the noise (95% interval of the mean's change: −0.00005 to +0.00001 and −0.00007 to +0.00002):

| Mean KL (steps with the reference's top pick) | 512 IDs | 4,096 IDs |
| --- | ---: | ---: |
| mlx-lm | 0.000190 (256) | 0.000261 (254) |
| Row kernels | 0.000184 (256) | 0.000189 (254) |
| Decode kernels | 0.000166 (256) | 0.000165 (254) |

**Copied drafts.** A verify block runs each row through the same operations in the same order as a one-row step. Rows, rollbacks and whole replies matched plain decoding bit for bit on all five checkpoints. When a copy ends with the history, Qwen3.5 now repeats its period to fill the block, because the new kernels take as long for a short block as for eight rows (4B: 12.9 ms for two rows, 9.8 before).

| Model and prompt | `main` with copies | Decode kernels with copies | Copies accepted, blocks | Output against plain |
| --- | ---: | ---: | ---: | --- |
| Qwen3.5 4B, rename, 4,096 IDs | 123.0 (112.6–123.4) | 172.1 (163.9–175.6) | 1 of 7 in 1; 1 of 14 in 2 | identical over 256 |
| Qwen3.8 27B, rename, 4,096 IDs | 28.9 (27.7–30.1) | 55.3 (53.0–57.5) | 25 of 35 in 5; 125 of 132 in 19 | identical over 256 |

The 27B's two copied-draft speeds are not comparable. Its reply parts from the one on `main` at output 47 and quotes the prompt's code sooner, as mlx-lm's reply does, so there is more to copy.

**Tried and dropped.**

| Trial | Result |
| --- | --- |
| A cut-over length for the new attention | The prototype gained nothing at 512 keys. The fused step is faster at every length tried. GPU ms per step at 32, 128, 4,096 and 16,384 keys: 5.98 → 5.10, 6.01 → 5.13, 7.44 → 5.37 and 11.79 → 6.07 on the 4B, and 31.79 → 28.41, 31.60 → 27.86, 34.15 → 28.38 and 43.32 → 30.20 on the 27B. One path serves every length. |
| Runs per query head, µs per layer | At 4,096 keys with four query heads per key/value head: 37.9 with 64 runs, 39.9 with 128. With six: 45.6 and 43.0, and 201 against 155.5 at 16,384 keys. 256 runs gave no consistent gain. |
| Keys per softmax rescale | Two instead of one cut 43.7 to 37.9 µs (four heads) and 57.6 to 45.6 µs (six) at 4,096 keys with 64 runs. Four gave no consistent gain. |
| Queries held in BF16 | No consistent gain. |
| Four weight columns per SIMD group for one row | 7.13 against 6.35 ms per step on the 4B, 41.0 against 38.1 on the 27B with two columns. |
| The gated norm apart from the recurrence | 7.28 against 7.13 ms on the 4B, 40.6 against 41.0 on the 27B. |
| Verify blocks with a run-time row count | The sums left the registers: eight rows took 31.4 against 21.4 ms on the 4B and 164.9 against 86.1 on the 27B. A constant 8 x 4 block fixed that. |
| Summing the codes of 16 channels before the scale and bias, as `affine_vector_rows_q4_r2` does | As fast as F16 weights for one row (5.38 and 5.39 ms on the 4B), but eight rows took 15.5 ms against 13.6 for the old kernels on the 4B and 77.0 against 61.1 on the 27B. |
| Weights rebuilt to F32 | 5.51 ms for one row on the 4B, and eight rows no longer fit the registers: 279 against 162 µs for the 27B's gate product. |
| Three pointers per weight column instead of one offset | Eight-row products took 278 against 162 µs with pointers. With offsets they took 199 against 192 (27B gate). `metal-tt` can show this without a GPU: its native code records how many registers a kernel takes, in an undocumented field. The slow variants took 116 to 126 on the M5 Max, the final kernels 97 to 101 and the old ones 106. |
| 1,024-ID prompt chunks on the 4B | 5.92 and 5.90 s to the first ID against 6.33 and 6.09 s with 2,048 at 16,384 IDs, and no difference at 4,096. Not enough to change the default. |

**Gemma 4 12B's stray copied token.** In the seven-model runs copied drafts changed the 12B's reply from output 62. This is 16-bit rounding at an unstable spot, not an engine bug. Quench's hidden states were slightly closer to a 32-bit reference than mlx-lm's on a typical token, and at output 69 both engines missed the 32-bit pick.

## December 22, 2026: preparing for M1 to M4

Nobody has run Quench on these chips yet. These results are from the 48 GiB M5 Max.

| Idea | Result | Decision |
| --- | --- | --- |
| Name the oldest macOS when linking the shaders | Every library built so far, 0.1.1 included, was marked as needing macOS 27.3, because the link named no version. Marked for 26.2, it gave the same IDs on Qwen3.5 4B and Inkling-2 at 512 and 8,192 tokens. | Fixed. `make shader-version-test` checks the finished library. |
| Compile the kernels for M1 to M4 on this Mac | Apple's offline compiler, `metal-tt`, translates all 511 kernels without tensor operations for M1, M2, M3, M4 and M5 Max. It refuses the other 93 for every GPU. | `make older-gpu-test`. |
| Look for thread groups that an M1 cannot run | 29 kernels are dispatched with 512 or 1,024 threads. By the registers in the compiled code, an M1 or M2 allows at least that many for each. | They fit, so no narrower versions. |
| Qwen3.5 prompts without matrix units | On Qwen3.5 4B the row kernels took 4.3 to 4.5 times as long to the first token at 512, 2,048 and 8,192 tokens, with the same IDs. That was against an M5's own matrix kernels. Against the 8×8 blocks for older GPUs they took [1.06 to 1.5 times as long](#8x8-blocks-for-the-prompt-attention-of-gemma-4-qwen35-and-glm). | Still the default below family 10, until someone measures both on such a chip. |
| Run every model with the defaults of an M3 or M4 (`QUENCH_GPU_FAMILY=9`) | Of 16 models at 512 and 2,048 tokens, 15 copied the expected text and NemoChonk went wrong at the same tokens as on family 10. The stage, fusion, shortlist and verification tests passed too. | No fix needed. |
| Tune on families 7 to 9 | It had been refused there. Allowed, it finishes as family 7 and as family 9, and the tuning test passes. The three runs differed only in the first two thread-group choices, on one GPU, so that is noise. | `quench tune` runs on every accepted GPU. |
| Read prompts a few rows at a time, to avoid tensor operations | At 2,048 tokens it took 6 times as long on Gemma 4 12B, 7 to 11 on Inkling-2, Nemotron-H and LFM3, 16 on Muse Glimmer and 24 on Qwen4. | Not a default. The [estimates](hardware.md#kernels-with-tensor-operations) put tensor operations ahead on every chip. |
| Shorter prompt steps on older chips | macOS let one step of 14.6 seconds finish. With Qwen3.5's row kernels, steps of 512 took 2.5 seconds instead of 2.8 on the 4B and 14.1 to 15.3 instead of 13.8 to 14.6 on Qwen3.8 27B. | Left at 2,048. If macOS stops a step on a slower Mac, 512 costs little. |
| Choose between the two by timing them on the user's Mac | Not built. It would delay the first start to settle a question that [one report per chip](testing-other-macs.md) answers. | Left open. |
| Pick Gemma 4's greedy token before the logit cap | Near its limit of 30 the BF16 cap gives one value to raw logits from 87.5 to 103.5, so a tie would go to the smallest ID. Leaving the cap out did not change a wrong copy on the 26B-A4B or the 12B: the logits there were far below the limit, and mlx-lm went wrong at the same tokens. | Not changed. |
| `xcrun metal` in place of `xcrun -sdk macosx metal` | On this Mac the second reports a missing Metal Toolchain although it is installed. The first finds it. | Changed, so a build from source works without `METALC`. |

## December 22, 2026: split rules from the tokenizer file

A byte-level `tokenizer.json` without NFC used to get the o200k split rules, or Nemotron-H's, whatever the file said. Quench now reads the pattern and `ignore_merges` from the file. It has code for the five patterns that the installed checkpoints use and refuses any other.

| Tokenizer | Before | Now |
| --- | --- | --- |
| LFM3 | 38 of 5,327 lines had wrong tokens. `JavaScript` became two. | 0 of 7,965 |
| Inkling-2 | 2 of 5,363 lines, because `ignore_merges` was ignored | 0 of 7,997 |
| The 21 other installed `tokenizer.json` files | Not measured again | 0 of about 8,000 each |

The reference is Hugging Face `tokenizers`. "Before" used lines of this repository. "Now" adds random strings of accents, digits, blanks and CJK text. `make tokenizer-reference-test` repeats it on the Mac.

## December 22, 2026: speech recognition for clips over 30 s

The server accepted recordings up to 120 s, but Qwen3-ASR takes 30 s, so anything in between failed. It now [cuts them at pauses](speech.md#how-long-recordings-are-transcribed). Supertonic 2 spoke a 215-word story, and the voice library built from this change transcribed it on the 48 GiB M5 Max CPU. Each clip ran once in its own process, the story twice with the same text.

| Recording | Wrong words | Time | Peak memory |
| --- | --- | ---: | ---: |
| Story, 79.2 s | none | 7.8 and 8.6 s | 4.2 GiB |
| Every pause cut to 30 ms, 58.7 s | none (one "grey" for "gray") | 7.3 s | 4.2 GiB |
| Noise 20 dB below the speech, 79.2 s | none (one "harbour" for "harbor") | 8.0 s | 3.9 GiB |
| Story and the start of a repeat, 119.5 s | one "of" too many, and one "harbour" | 11.4 s | 3.9 GiB |
| Digital silence, 40 s | "The. The.", one made-up word for each part | 1.7 s | 1.6 GiB |

The library from before the change refused the 79.2 s story.

These rows all start from one reading of the story, and Supertonic speaks it a little differently each time. Six readings had 0, 0, 1, 1, 2 and 3 of 215 words wrong or missing, such as "hole" for "hull" and a lost "rocked once". The four readings whose cuts were checked were all cut in silence, so the cutting did not cause those errors. This is one synthetic voice reading clear sentences, so it says nothing about accents, several speakers or real rooms.

**Not compared: the whole recording in one pass.** The trial raised the recognizer's limits to 2,048 rows, 1,024 tokens and 120 s, but the audio features have a 30 s limit of their own (`FISH_MAX_SECONDS`), so it was refused before decoding. One pass would also copy a longer attention cache for every token.

## December 22, 2026: MLX files for Muse Glimmer

[`mlx-community/Muse-Glimmer-1.5-30B-oQ4e`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-oQ4e/tree/a1db109ecb5c61a0d95db69aa093311d5c7a0165) on the 48 GiB M5 Max. Its text model has 315 matrices at 4 bits, 98 at 5 and 5 at 6.

- **Accuracy.** Four prompts of 153 to 2,727 IDs, scored against an FP32 pass on the CPU over the first 32 IDs of each reply: mean KL 0.00025, against 0.00024 for mlx-lm 0.32.3.dev8 on the same file. Both chose FP32's top ID at 127 of 128 positions. Prefill chunks of 256 and 2,048 gave the same bytes.
- **Greedy replies of 256 IDs.** Two of the four equal mlx-lm's. The others part at IDs 49 and 55, where FP32 prefers mlx-lm's ID by 0.18 and 0.07.
- **Drafting with Meta's INT4 assistant.** Over 22 turns, row limits of 2, 4 and 5 reproduced plain IDs and logits. At 6 and 16 the final scores were at most 0.016 and 0.018 (KL) from plain decoding, and 12 and 13 of 353 draws differed.
- **Speed.** That test decoded at 27.5 IDs/s without a draft and 55.7 at 16 rows. The INT4 file ran it at 24.9 to 27.5 and 54.5 in separate sessions, so the two are about equal.

| Idea | Result | Decision |
| --- | --- | --- |
| Existing affine kernels, with 5 and 6-bit codes and F16 scales added | Against exact products, 1 to 16 rows are as close as rounding the result to BF16 allows. The kernels for more rows round the weights to BF16 first, for 1.39 to 1.48 times that error. A row gets the same bytes in batches of 1 to 5. | Row kernels up to 5 rows, `affine_short_nax_fast` up to 16, staged tiles above. |
| Gate and up projection in one pass with the existing `_glu` kernels | Their BF16 sigmoid raises the error of `silu(gate) * up` on random inputs, from 0.00237 to 0.00326 with small gates (standard deviation 0.5) and from 0.00235 to 0.00261 at 2. | New `_swiglu` kernels with an FP32 sigmoid. They need gate and up in the same format. |
| Overflow in `affine_short_nax_fast`, which multiplies raw codes in relaxed precision | None. With one input of 10,000 and code sums up to 2.5 million, the error stays at BF16 rounding for 4 to 8 bits. The largest input times code in this file was 9,238. | Kept as it is. |
| Groups of 128, as in `Uncensored-QAD-Q4-MLX` | The kernels pass the same tests at 128. No such file has been run. | Refused for now. |
| [Shorter vocabulary](muse-glimmer.md#native-dflash-2) for the assistant | It gathers rows of a packed head. | Off for MLX files. Its cost was not measured. |

## December 22, 2026: Gemma 4 decode kernels

Plain decoding of `gemma-4-12B-it-4bit` was slower than mlx-lm. 337 of its operations per step were norms and residual adds. Decode steps now have [kernels of their own](google-models.md#decode-kernels).

**The rule, written before the run.** The kernels round differently, so they are judged against an FP32 pass on the CPU, on four prompts of 25 to 4,058 IDs and the first 128 IDs of mlx-lm's replies. The first ID of each comes from the prompt and does not count, which leaves 508 positions. Against the row kernels, the decode kernels must keep a mean KL to FP32 of at most 1.25 times theirs, at most two more positions above 0.03, at most two of FP32's top IDs fewer, and FP32's top ID wherever its margin exceeds 0.5 and the row kernels have it. `make gemma4-decode-accuracy` adds the rule the [Qwen3.5 decode kernels](#december-22-2026-qwen35-decode-kernels) had, and equal replies with and without copied drafts.

**Against FP32 the rule is met.** 508 positions on the 48 GiB M5 Max, mlx-lm with the same IDs for comparison:

| Kernels | Mean KL to FP32 | Positions above 0.03 | FP32's top ID |
| --- | ---: | ---: | ---: |
| Decode kernels | 0.00078 | 0 | 502 |
| Row kernels (`main`) | 0.00091 | 0 | 504 |
| mlx-lm | 0.00108 | 1 | 501 |

No choice that FP32 makes by more than 0.5 was lost.

**Against the row kernels one limit was missed.** `make gemma4-decode-accuracy` continues this repository's documentation as raw text, without a chat template. It allows a mean KL of 0.005 between the two sets of kernels and a loss of 0.5 logits per choice. The limits have not been changed:

| Prompt IDs | Mean KL | Largest KL | Choices that differ, of 64 | Largest loss, logits |
| ---: | ---: | ---: | ---: | ---: |
| 27 | 0.0083 | 0.21 | 1 | 1.63 |
| 600 | 0.0197 | 0.30 | 1 | 0.81 |
| 3,000 | 0.0740 | 2.23 | 2 | 0.38 |

On the four chat prompts above the same figure is 0.00045. The run did not keep its scores, so it does not say which kernels are nearer to FP32 on this text. Copied drafts gave the plain reply on both prompts that repeat themselves.

**The rule for these three cases, written before their scores exist.** `tests/affine_oracle.py raw` would score them again and keep the scores. The run must first reproduce the KL figures in the table. Each case must then keep the four FP32 limits by itself, over its 63 positions. At the position at 2.23 the decode kernels' KL to FP32 may be at most 1.25 times the larger of the row kernels' and mlx-lm's. Passing would not undo the missed limit above.

**December 23, 2026: the rule was missed on two of the three cases.** The run gave the KL figures in the table again. Each case has 63 positions, and [every position is listed](../benchmarks/gemma4-raw-accuracy-2026-12-23.csv):

| Prompt IDs | Mean KL to FP32: decode kernels | Row kernels | mlx-lm | Above 0.03, same order | Clear choices lost | Rule |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 27 | 0.0217 | 0.0168 | 0.0281 | 8, 8, 12 | 1 | Missed: 1.29 times the mean, one choice |
| 600 | 0.0427 | 0.0276 | 0.0319 | 11, 5, 10 | 1 | Missed: 1.55 times the mean, six more positions above 0.03, one choice |
| 3,000 | 0.1111 | 0.1412 | 0.0847 | 15, 18, 17 | 0 | Met: 0.79 times the mean |

At the position at 2.23 the decode kernels are the ones near FP32: their KL is 0.007, the row kernels' 0.98 and mlx-lm's 0.20.

**It looks like rounding, not a bug.** This was worked out after the scores were known and changes nothing about the rule:

- Every kernel check passes on the GPU, 834 of 834, within 0.0035 of float64.
- Over all 189 positions the two sets of kernels are about equally far from FP32. The mean KL is 0.058 for the decode kernels, 0.062 for the row kernels and 0.048 for mlx-lm. The error of the logits is 1.02 times the row kernels' (95% interval 0.89 to 1.18, resampling runs of 16 positions). On the 508 chat positions it is 0.90 times (0.88 to 0.92).
- mlx-lm also loses both clear choices, to the same IDs. After 3,000 IDs the row kernels miss one clear choice that the decode kernels keep.
- All three engines are 45 to 75 times further from FP32 on this text, by mean KL, than on the chat prompts. Three texts are few, and errors carry over from one position to the next, so a small real difference could be hidden. After 600 IDs the decode kernels' logits were further off at 43 of 63 positions.

**Decision: shipped, as an exception.** The maintainer accepted both misses, the 0.005 limit and two of the three raw-text cases, for the speed below. Neither limit was changed, so `make gemma4-decode-accuracy` still fails on this file. `QUENCH_GEMMA4_DECODE=rows` selects the row kernels.

**Speed.** The [4,096-token rename prompt](../benchmarks/gemma4-decode-2026-12-22.csv), 256 greedy tokens without copied drafts, medians of three alternating fresh processes. Every run wrote mlx-lm's 256 IDs. The Mac had 8.7 GB in swap, unchanged during the runs:

| Engine | Tokens/s | Range |
| --- | ---: | ---: |
| Decode kernels | 62.9 | 60.3 to 63.0 |
| Row kernels (`main`) | 51.2 | 48.9 to 52.9 |
| mlx-lm | 56.4 | 54.8 to 58.3 |

Decoding with copied drafts was compared for equal output but not timed. The 26B-A4B keeps the row kernels and was not run. The 31B is not on this Mac: its decode kernels passed the synthetic test only.

## December 22, 2026: MLX files with other widths for Gemma 4

Gemma 4 now [reads](google-models.md#weight-formats) 5, 6 and 8-bit weights and files that mix widths. No published file in these formats was downloaded. `tests/affine_oracle.py widen` made copies of `gemma-4-12B-it-4bit` and `gemma-4-26b-a4b-it-4bit` on the 48 GiB M5 Max. A 5, 6 or 8-bit copy holds the 4-bit file's exact weights, so it tests the format and the kernels, and says nothing about the quality of a real file at that width. The mixed copy has random low bits, so that every code occurs.

**Files that loaded before give the same output.** The first 32 scores of four replies, at chunks of 256 and 2,048, are bit for bit those of `main` on both 4-bit files.

**Accuracy.** Four prompts of 25 to 2,856 IDs against an FP32 pass on the CPU, over 32 forced IDs each, on mlx-lm with MLX 0.32.5:

| File | Mean KL, Quench | Mean KL, mlx-lm | Quench has FP32's top ID |
| --- | ---: | ---: | ---: |
| 12B 4-bit | 0.00080 | 0.00077 | 127 of 128 |
| 12B 5-bit | 0.00064 | 0.00064 | 127 of 128 |
| 12B 6-bit | 0.00064 | 0.00071 | 127 of 128 |
| 12B 8-bit | 0.00058 | 0.00054 | 127 of 128 |
| 12B mixed | 0.00138 | 0.00127 | 127 of 128 |
| 26B 4-bit | 0.00347 | 0.00328 | 128 of 128 |
| 26B, LM Studio's layout (dense layers and router at 8 bits) | 0.00319 | 0.00619 | 128 of 128 |

**Three limits were missed.** They were set beforehand and have not been changed:

- **The 2,856-ID prompt at 6 and 8 bits.** Mean KL 0.00052 and 0.00065, against 0.00020 and 0.00016 for mlx-lm. The limit is twice mlx-lm's plus 0.0001. Today's 4-bit file has 0.00056 on that prompt. All 32 top IDs are FP32's.
- **One ID of a 26B reply.** Quench parts from mlx-lm at ID 38, where FP32 prefers mlx-lm's ID by 0.513. The limit is 0.5. `main` gives the same scores on this file.
- **One ID of a reply on the mixed copy.** At ID 42 Quench's choice is FP32's 19th and loses 2.78 to its best. mlx-lm's is 8th and loses 1.75. A rule for telling a bug from an unclear case was written before the two were scored again. FP32's best score there is 2.3, where about 25 is usual, and both engines are far less exact than elsewhere: an RMS error of 1.34 for Quench and 1.17 for mlx-lm, against at most 0.33 over 128 other positions of that copy. Replaying the reply gave the same choice. Reading it as a prompt gave mlx-lm's choice, with an error of 0.76. Over the 31 positions around it Quench's mean KL is 0.00015 and mlx-lm's 0.00057. By the rule that is an unclear case, with no sign of a bug.

**Speed of the 12B.** The [4,096-token rename prompt](../benchmarks/gemma-formats-2026-12-22.csv), 256 greedy tokens, medians of three fresh processes. Every run wrote mlx-lm's 256 IDs:

| Copy | Plain, tokens/s | Copied drafts, tokens/s | First token | mlx-lm, tokens/s | mlx-lm, first token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4-bit | 47.7 | 184 | 2.71 s | 51.7 | 2.72 s |
| 5-bit | 40.4 | 114 | 3.48 s | 37.7 | 3.42 s |
| 8-bit | 31.0 | 113 | 3.06 s | 31.8 | 3.16 s |

The 8-bit copy ran in a later session than the other two. The 6-bit runs were cut short after two rounds: 37 to 40 tokens/s plain and 116 to 119 with copied drafts, against 34.7 in mlx-lm's only run. `quench check` planned 14.053 GB for the 8-bit copy, and the run with copied drafts allocated 14.053 GB.

| Idea | Result | Decision |
| --- | --- | --- |
| The shared `qd_affine_project` for every row count | It changes kernels, and rounding, at 6 and at 17 rows, so a verified row could differ from the same row decoded alone. | `qd_affine_rows` keeps up to eight rows on the row kernels. |
| The shared kernels for 4-bit files too | They round differently from the kernels Gemma has always run. | 4-bit matrices and 8-bit routers keep theirs. |
| Glimmer's embedding kernel for Gemma | It read out of bounds for the ID that marks an image or audio row. | One shared `affine_embed`, which skips those rows, for both families. |

## December 22, 2026: an MLX file for NemoChonk

[`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`](nemochonk.md#mlx-files), whose layout was read from its published headers. The whole file does not fit on the 48 GiB M5 Max, so [five blocks in its layout](nemochonk.md#checks-of-the-mlx-layout) were checked against FP32.

| Idea | Result | Decision |
| --- | --- | --- |
| Convert the file to the engine's KS-33mg format | Measured on Mistral's release: mean KL 0.181 and top-1 85.3%, against 0.039 and 92.4% for the study's mix nearest to the oQ4e file. It needs a second copy of the model on disk. | Dropped. The engine reads the file directly. |
| Map its weights in place | None of its text tensors starts on a 16-byte offset. | All 48.8 GiB are copied when the model opens. |
| Decode MXFP4 to BF16 before the kernels | Exact, but four times the experts' 44.6 GiB. | The kernels read the codes. |

## December 22, 2026: wide draft blocks for Glimmer's INT4 file

Draft blocks of 6 to 16 rows use [matrix kernels](muse-glimmer-performance.md#sixteen-row-verification) that round differently from plain decoding. `tests/muse_glimmer_draft_gpu.py` allowed the final scores of a turn a KL of 0.03 from plain decoding. It had read each BF16 score with its bytes swapped, so the limit never applied. Read correctly, the [oQ4e file](#december-22-2026-mlx-files-for-muse-glimmer) passes and Meta's INT4 file does not. MLX support did not cause this: the INT4 file runs the same operations as before.

**On the test's old prompt, two turns decide.** That prompt repeats one line 330 times. An FP32 pass on the CPU scored seven of its 22 turns, with those over the limit among them. KL to FP32 at the end of each turn:

| Prompt IDs, reply IDs | Plain | 6 rows | 16 rows |
| --- | --- | --- | --- |
| 500, 4 | 0.1865 | 0.0437 | 0.0437 |
| 2,041, 5 | 0.0904 | 0.2472 | 0.2472 |
| 2,041, 39 | 0.0045 | 0.0279 | 0.0094 |
| 3,000, 4 | 0.0107 | 0.0251 | 0.0251 |
| 4,111, 17 | 0.0037 | 0.0023 | 0.0033 |
| 900, 3 | 0.0026 | 0.0026 | 0.0026 |
| 1,500, 6 | 0.0022 | 0.0023 | 0.0023 |
| Mean | 0.0430 | 0.0501 | 0.0477 |

The first two rows decide the mean. Without the first, wide blocks are 2.7 and 2.5 times as far from FP32 as plain decoding. Without the second, they are 0.5 and 0.4 times as far. On the first, the top ID gets 33% in plain decoding, 71% in wide blocks and 60% in FP32. On the second, wide blocks draw a last ID that neither plain decoding nor FP32 prefers.

**On ordinary text, wide blocks are as close to FP32 as plain decoding.** Four prompts of 153 to 2,727 IDs, scored over the first 32 IDs of each reply, with every block at full width (`make muse-glimmer-wide-test`). The rule was set before the run: a mean KL of at most 1.25 times plain's, at most 2 more positions above 0.03, and at most 2 fewer of FP32's top IDs.

| 128 positions | Plain | 6 rows | 16 rows |
| --- | --- | --- | --- |
| Mean KL to FP32 | 0.00028 | 0.00029 | 0.00030 |
| Positions above 0.03 | 0 | 0 | 0 |
| FP32's top ID chosen | 128 | 128 | 127 |

Both widths pass. The largest single change was from 0.0040 to 0.0102, at 16 rows.

**The draft test now checks every position.** It moved to ordinary text for wide blocks, on sampled and greedy turns of up to 4,160 IDs. The INT4 file failed two versions of its limits:

| Check against plain decoding | Result at 6 and at 16 rows |
| --- | --- |
| Last row of each turn, KL below 0.03 | at most 0.00096 |
| Draws that differ, at most 5% | the same 25 of 381 |
| Row behind every ID, KL below 0.03 | 0.373 at the 29th ID after a 4,100-ID prompt |

- **Draws are no measure of accuracy.** The sampler walks the candidates in order of score, so two near-tied IDs that swap places change the draw while the distribution hardly moves. In the FP32 comparison above, a random draw would differ from plain decoding's at 0.93% of positions with FP32's own scores, 0.39% with 6 rows and 0.88% with 16. On one final row with a KL of 0.0005 the chance is 34%. The test now counts these draws without a limit. `--rows` saves the scores.
- **One sampled turn moves the mean.** The replies of eight of the test's turns were scored with FP32 too:

| 247 positions of the draft test | Plain | 6 and 16 rows |
| --- | --- | --- |
| Mean KL to FP32 | 0.00264 | 0.00433 |
| Median | 0.00060 | 0.00057 |
| Positions above 0.03 | 6 | 6 |
| FP32's top ID chosen | 238 | 237 |
| Mean without the 4,100-ID turn | 0.00172 | 0.00147 |

The mean is 1.64 times plain's, over the 1.25 of the rule above. The turn with the 4,100-ID prompt causes all of it, with three positions that go from 0.006, 0.162 and 0.039 to 0.177, 0.261 and 0.217. Resampling the positions puts the ratio anywhere from 1.0 to 2.5. The scores themselves are equally precise: over FP32's 1,000 best IDs, the error of wide blocks is 1.01 times plain's (geometric mean) on these positions and on the 128 above. So rounding differs without being larger, and a few positions turn it into a visible change. Plain decoding has such positions too, up to 0.162.

**Decision: the limit stays at 16 rows, and the draft test allows a few far positions.** At most 5% of positions may be above 0.03 from plain decoding, and the median must stay below 0.001. The INT4 file has 12 of 381 (3.1%) and 0.0004 at both widths. These limits were chosen after seeing those results. They catch an error in most rows, but one wrong row in a long reply would pass. `make muse-glimmer-wide-test` compares with FP32.

## December 22, 2026: NemoChonk copies a ledger wrongly

`quench bench` gives a model the start of a copy, so the right reply is known. NemoChonk's was wrong at two of three lengths. The same prompts went through the CPU reference (`tools/nemochonk_reference.py`), with the converted weights and with Mistral's release. All sides read the same tokens up to the engine's first mistake.

| Prompt, reply token | Engine: its choice, right token | Reference, converted weights | Reference, Mistral's release |
| --- | --- | --- | --- |
| 512, 33rd | 21.5, below 11.25 | same wrong token: 19.3, 8.5 | same wrong token: 18.2, 4.7 |
| 2,048, 54th | 16.9, 11.4 | right token: 16.6, 18.2 | right token: 3.7, 28.7 |
| 2,048, 49th, right on all sides | five leading scores | within 0.8 | not comparable |

- **512 tokens:** the model does this, not the engine or the conversion. Given the right reply so far at each step, the reference picks 121 of 128 tokens correctly with the converted weights and 118 with the release. The reference is Quench's own reading of the architecture, so an error in that reading would show on both sides.
- **2,048 tokens:** rounding decides this token. The converted weights leave it a thin margin (1.6 logits, against 25 with the release). Experts that nearly tie then turn rounding into a different answer. No kernel or key-selection error was found, so the engine and the check stay as they are.

**What decides the 54th token.** One reference pass ran five variants of the converted weights over the same 2,175 IDs (411 s on the CPU). The last two add rounding to every block's inputs and updates, and nothing else.

| Run | Right token | Engine's wrong token |
| --- | ---: | ---: |
| Reference, keys as the engine keeps them | 18.2 | 16.6 |
| Reference, exact indexer keys (`fp8_index_keys` off) | 18.2 | 16.6 |
| Reference, every key attended | 18.1 | 16.7 |
| Reference, rounded to BF16 | 12.8 | 18.0 |
| Reference, random relative noise of 2^-9 | 11.0 | 18.0 |
| Engine | 11.4 | 16.9 |

Both rounded runs still pick 126 of the 128 tokens correctly. They miss the 54th and 55th, and the unrounded reference misses the 55th and 82nd.

**First block that differs.** The engine's [debug taps](nemochonk.md#bisecting-the-two-divergences) at position 2,100, which predicts this token, against the unrounded reference. The number is the RMS of the difference over the RMS of the reference's row:

| Block | Engine | Reference, BF16 | Reference, noise | Experts |
| ---: | ---: | ---: | ---: | --- |
| 0 to 10 | 0.0034 to 0.0051 | 0.0018 to 0.0035 | 0.0022 to 0.0030 | same on all sides |
| 11 | 0.012 | 0.012 | 0.011 | none (GDP only) |
| 12 | 0.019 | 0.020 | 0.020 | same on all sides |
| 13 | 0.042 | 0.044 | 0.045 | engine and BF16 take 149 for 118, noise 149 for 403; reference margin 9.3e-4 |
| 18 | 0.29 | 0.31 | 0.27 | two swapped on each |
| 39 | 0.22 | 0.27 | 0.27 | |

- **Start.** Block 11 is the first above 1%. It chooses no experts, so its difference comes from its input or from earlier positions through its recurrent state. Three positions earlier, block 8 takes expert 425 for 35 in the engine and in both rounded runs (reference margin 1.3e-3). That is the likely source, but it was not isolated.
- **Growth.** Block 13 is the first swap at this position, in the engine and in both rounded runs. More swaps follow in most later MoE blocks.
- **Ruled out:** key selection and the FP8 key cache (table above), the kernels chosen for the M5 (with the defaults of an M3 or M4 it goes wrong at the same tokens), prompt steps of 8 and 64, and decode against prefill, which agree.
- **Not tried:** more precise activations in the engine. They would cost speed and memory on every token, and the model's experts would still tie elsewhere.

## December 22, 2026: coding requests on Qwen4 and Muse Glimmer

The same four greedy requests at low reasoning effort on both models, through [`tools/coding_bench.py`](../tools/coding_bench.py)'s prompts: write a Python cache with tests, return a 1,800-token file with a small edit, find a planted bug in two C files, and write a test for that bug in the same conversation. `quench-server` 0.2.0 at [`73c682a`](https://github.com/DeeStiz/quench/commit/73c682adfb0ae517b880ec4fb73475c9cd7e0b54) ran on the 48 GiB M5 Max with BF16 KV and 2,048-row chunks. Qwen4 oQ4 used the r12 DFlash2 draft and `--bulk-copy`, Glimmer INT4 its DFlash-2 assistant with up to 16 rows. Each round was a fresh server, and the models swapped order in the second. A third round timed Qwen4's draft blocks and is not in the table. macOS recorded no thermal warning, and swap stayed at 7.6 GiB. The table has the means of rounds one and two ([data](../benchmarks/coding-2026-12-22.csv)).

| Request | Prompt tokens, Qwen4 / Glimmer | Qwen4: first token, tokens/s, total | Glimmer: first token, tokens/s, total |
| --- | ---: | ---: | ---: |
| Write a module | 187 / 300 | 0.14 s, 277, 6.0 s | 0.19 s, 159, 11.0 s |
| Edit a file | 1,996 / 1,978 | 0.83 s, 734, 3.6 s | 2.64 s, 193, 12.9 s |
| Find a bug | 14,620 / 13,355 | 3.50 s, 185, 6.6 s | 18.57 s, 85, 23.4 s |
| Write a test, conversation reused | 14,895 / 13,649 | 0.12 s, 179, no answer | 0.45 s, 90, 6.0 s |

Both modules passed ten separate checks, both edits changed only what was asked, and both models found the bug. One of Qwen4's own 13 tests was wrong. On the last request it reasoned until the 1,200-token limit and gave no answer. Every reply was identical in all three rounds. The second round was 2 to 18% slower to decode, and the long prompts took 11 and 23% longer. The cause was not measured.

**What stays slow on Muse Glimmer**

- **Reading new prompt text.** It read 680 to 750 tokens/s on the long prompt, against 3,800 to 4,700 for Qwen4. That was 80% of the time for the bug request. A reused conversation starts in under half a second.
- **The cost of each pass.** One pass over the model takes about 47 to 60 ms, against 15 to 18 for Qwen4, so its speed depends on how many drafts it accepts. A pass gave about 11 tokens on the edit, 8 on the module and 4 to 5 after the long prompt. The passes are counted from the accepted drafts.
- **No copied drafts.** The edit repeats the file, but the assistant still drafts every token. Copying within today's 16 rows could give at most about 1.4 times the speed there. Qwen4 gets further with blocks of 64 and 128.

**What stays slow on Qwen4**

- **Drafts for reasoning and prose after a long prompt.** A pass gave 2.8 to 2.9 tokens on the last two requests, against 4.8 on the module. The draft model had 40 and 53% of its tokens accepted there, against 71%.
- **Narrow passes.** On the last request, two thirds of the passes checked three or four rows. Checking three rows took 11.1 ms of GPU time and eight took 20.7, so a pass that keeps one or two tokens is expensive. Checking was 80% of the decode time on the last two requests and drafting 14%.
- **Text arrives in bursts during bulk copies.** The longest gap was 0.14 to 0.17 s. The total is still the shortest of the four.
- **Reasoning length.** Low effort did not keep the last request short. This costs more time than any kernel here.

**On both.** Switching models took 3.2 to 4.5 s.

## December 22, 2026: matrix units for Qwen4 from seven rows

**Shipped** on M5 and later. The [first trial](#december-22-2026-matrix-units-for-qwen4s-six--to-eight-row-passes) used them from six rows, where kernels alone gained nothing, and compared tokens a second over replies that differed. This one starts at seven rows and times passes by their row count. The rule set beforehand was at least 5% less GPU time at eight rows in every pair on the same tokens, lower eight-row times in the coding requests, and accuracy within twice the rounding noise.

**The same tokens.** Three recorded replies of 400 tokens were fed back in blocks, all kept, with both routes alternating in one process, three pairs each (`tests/qwen4_wide_verify_test.py --step time`). GPU time a block:

| Reply | Eight rows, row kernels | Matrix units | Change | Seven rows, row kernels | Matrix units | Change |
| --- | --- | --- | --- | --- | --- | --- |
| Write a module | 15.57–15.70 ms | 14.37–14.48 ms | −7.2 to −8.5% | 14.45–14.54 ms | 13.80–14.10 ms | −2.7 to −4.5% |
| Edit a file | 16.83–17.02 ms | 15.19–15.42 ms | −8.4 to −10.8% | 15.10–15.35 ms | 14.44–14.57 ms | −3.5 to −5.7% |
| Write a test | 15.92–16.01 ms | 14.18–14.38 ms | −10.2 to −11.1% | 14.05–14.23 ms | 13.56–13.78 ms | −2.9 to −4.3% |

**Coding requests.** Six fresh servers in the order rows, matrix, matrix, rows, rows, matrix, with the live server's checkpoint, r12 draft, BF16 KV and `--bulk-copy`. GPU time a pass over the four requests:

| Pass | Row kernels | Matrix units |
| --- | --- | --- |
| Seven rows, drafted | 14.93, 15.67, 15.96 ms | 14.61, 14.96, 14.90 ms |
| Eight rows, drafted | 16.82, 17.64, 17.91 ms | 15.62, 15.90, 15.86 ms |
| Eight rows, copied | 17.02, 18.93, 19.05 ms | 15.94, 16.30, 16.93 ms |

The edit gave the same reply on both routes, at 764, 653 and 662 tokens a second against 753, 744 and 690. Its first run on the row kernels was the fastest of all six, so the ranges overlap. The other three replies differ, so their speeds do not compare the kernels. Passes of three to six rows are unchanged, and most passes on reasoning and prose are that short.

**Accuracy.** Replaying 1,600 tokens eight at a time, the mean KL divergence from the row kernels was 0.0085 and the top token changed at 51 positions. The rounding noise was 0.0086 and 46. The mean negative log likelihood per reply stayed within 0.007.

## December 22, 2026: two-step hyper-connections for Qwen4

A trial on the 48 GiB M5 Max of merging the branch, normalising the streams and projecting down in one dispatch, for 79 of the 81 hyper-connections a pass. Each SIMD group of the down projection already reads one whole stream, so it summed the squares as it went and passed four scale factors a row to the up projection. **Not shipped:** it was not faster, and its replies were wrong.

| Rows | Three dispatches, GPU time a pass | Two dispatches |
| ---: | --- | --- |
| 3 | 10.09, 10.71, 10.84 ms | 10.01, 10.29, 10.62 ms |
| 4 | 11.06, 11.81, 11.96 ms | 11.34, 11.79, 12.26 ms |
| 5 | 12.05, 12.95, 13.24 ms | 12.34, 13.08, 13.49 ms |
| 6 | 13.35, 14.81, 15.09 ms | 14.31, 15.11, 15.72 ms |
| 7 | 14.71, 15.66, 15.70 ms | 16.88, 16.79, 15.25 ms |

- **Why it is not faster.** Every SIMD group repeats the merge and the scaling for its column, and that work grows with the rows. With timestamps on, hyper-connections went from 2.90 to 2.62 ms at three rows, but from 3.81 to 4.87 ms at eight (18 passes).
- **The replies were garbage**, although the kernel tests passed. The most likely cause, not confirmed, is that the checkpoint stores these matrices at odd byte offsets and the new kernel read their codes four at a time, which needs aligned addresses. The tests upload aligned matrices. Reading single bytes, as the current kernel does, would not be faster, so it was not fixed or timed again. The passes above therefore ran on other tokens than the baseline's.

**A rounding-noise floor for verification.** The same replay as in the [matrix-unit trial](#december-22-2026-matrix-units-for-qwen4s-six--to-eight-row-passes) was run with `fast_decode` turned off after the prompt. Those older kernels do the same arithmetic in another order. Against the current kernels their mean KL divergence was 0.0086 and the top token changed at 46 of 1,600 positions. Use this as the noise when judging a new verification kernel.

## December 22, 2026: Qwen4 graph replay and a full verification profile

Two small ideas for Qwen4 and a profile of whole passes, on the 48 GiB M5 Max with the live server's checkpoint, r12 draft, BF16 KV and `--bulk-copy`, on the requests of `tools/coding_bench.py`. Builds alternated in fresh servers. Every greedy reply was the same on every build.

**Replay from the flat list: kept, for a very small gain.** Qwen4 copied its saved graphs onto the live op list before encoding. It now encodes them directly, as most families do, and joins several saved graphs into one submission. Encoding a verification pass fell from about 0.20 to 0.17 ms of CPU time, with the pass itself taking 10 to 16 ms. Whole replies did not get measurably faster: ten servers ran the edit at 767–774 tokens/s before and 761–774 after. Most of this encoding already overlapped the draft on the GPU.

**Shifts instead of divisions in the affine kernels: dropped.** Replacing `/ group` with `>> ctz(group)` in `stages.metal` and `ple.metal` left replies identical and GPU time a pass unchanged: 9.8, 9.6 and 9.8 ms before and 9.9, 9.8 and 9.8 after at three rows, and 16.2, 16.3 and 16.4 before and 16.3, 17.1 and 16.4 after at eight, on the module request. With both changes the edit ran at 710–726 tokens/s against 760–772. With the replay change alone the gap was gone. Whether the shifts or noise caused it was not tested.

**Where a pass goes.** `QUENCH_TRACE_VERIFY=1` now turns on precise timestamps for a Qwen4 server and names every kernel in an interval. Before, an interval was charged to its first kernel, so `dflash_capture_tap` was blamed for projections that ran beside it. Timestamps slow a pass, from about 16 to 19.4 ms at eight rows.

| Part | 3 rows, 316 passes | 8 rows, 298 passes |
| --- | ---: | ---: |
| Routed experts | 2.98 ms | 6.01 ms |
| Attention and delta projections, with the draft's capture | 3.95 ms | 4.86 ms |
| Hyper-connections | 2.90 ms | 3.81 ms |
| Router and shared expert | 1.04 ms | 1.30 ms |
| Vocabulary | 0.89 ms | 1.19 ms |
| Attention, delta scan, position and index work | 1.64 ms | 2.20 ms |
| Whole pass | 13.41 ms | 19.37 ms |

The parts that the [matrix-unit trial](#december-22-2026-matrix-units-for-qwen4s-six--to-eight-row-passes) left out are spread over many small kernels, so none of them is a large target. Hyper-connections are the largest part without a recent trial of a new design. They take three dependent dispatches, 81 times a pass, and write the normalised streams to memory only to read them back twice. `hc_window_merge_norm`, which writes them, takes 1.16 ms at three rows and 0.85 ms at eight.

## December 22, 2026: matrix units for Qwen4's six- to eight-row passes

A trial on the 48 GiB M5 Max of verifying six or more rows with 16-row matrix-unit kernels, as [Muse Glimmer does](muse-glimmer-performance.md#sixteen-row-verification). **Not shipped from six rows; [shipped from seven](#december-22-2026-matrix-units-for-qwen4-from-seven-rows) later that day:** the gain in real replies was too small to measure clearly. Scores also moved past the limit set beforehand, which a later run showed was too strict.

**Kernels alone.** Random weights in the oQ4 checkpoint's formats, both variants alternating after a warm-up. A pass here is the 40 layers' projections, hyper-connections and experts, without attention, the vocabulary, the router, PLE or the draft.

| Rows | Single-row kernels | Matrix units, except the routed experts |
| ---: | ---: | ---: |
| 3 | 5.86 ms | 5.57 ms, within variation |
| 6 | 7.83 ms | 8.00 ms (7.11 without the shared expert), noisy |
| 8 | 10.64 ms | 8.20 ms |
| 16 | none | 13.29 ms |

A first run was discarded. It always timed the current kernels first, on a GPU that had been idle, and some of them looked up to five times slower than in the second run.

- **Routed experts are the largest part**, 4.8 of the 8.2 ms at eight rows. Grouping rows by expert into tiles was slower: 150 against 120 µs a layer at eight rows, and equal at 16 (237 and 238). On four coding replies, blocks of 3, 8 and 16 consecutive tokens used 17–19, 33–37 and 49–57 different experts a layer, of 24, 64 and 128 picks.
- **Shared gate and up projections** did not gain at up to eight rows.

**In the engine.** From six rows, the projections, both hyper-connection projections and the shared down projection took the matrix units. Six fresh servers alternated the two routes on the requests of `tools/coding_bench.py`, with the live server's checkpoint, r12 draft, BF16 KV and `--bulk-copy`.

| Request | Single-row kernels, tokens/s | Matrix units, tokens/s | Same reply |
| --- | --- | --- | --- |
| Write a module | 279, 274, 273 | 271, 269, 275 | no |
| Edit a file | 732, 640, 683 | 726, 745, 693 | yes |
| Find a bug | 177, 173, 182 | 176, 179, 171 | no |
| Write a test | 173, 172, 170 | 212, 218, 204 | no |

Only the edit compares the same text, and its ranges overlap. The test request's higher figure comes from another reply whose drafts were accepted more often. GPU time a pass, adjusted for its rows with the [measured widths](#december-21-2026-qwen4-hyper-connection-kernels-and-draft-width), fell by an estimated 1 to 5%. The three requests other than the edit averaged 4 to 7 rows a pass, so many passes stay below six.

**Accuracy.** Four recorded replies, 400 tokens each, were fed back eight at a time. Against the single-row kernels the mean KL divergence was 0.0085 and the largest 0.32. The top token changed at 51 of 1,600 positions, at up to 1.1 between the top two logits. The mean negative log likelihood did not get worse (0.7390 and 0.7391). The trial failed the limit set beforehand, a mean KL of 0.001 or twice the rounding noise. The noise run, a prompt read in 512-token chunks, gave the same bytes as 2,048 and so measured nothing. A [later run](#december-22-2026-two-step-hyper-connections-for-qwen4) measured that noise at a mean KL of 0.0086 with 46 changed tokens, so this trial's 0.0085 and 51 are within twice the noise. Its accuracy would have passed.

## December 22, 2026: Splash on the same Qwen4 coding requests

[Splash](https://github.com/incoai/splash) 1.9.1 and `quench-server` 0.2.0 at [`73c682a`](https://github.com/DeeStiz/quench/commit/73c682adfb0ae517b880ec4fb73475c9cd7e0b54) answered the requests of `tools/coding_bench.py` on the 48 GiB M5 Max. Both ran the same weights, `Qwen4-35B-A3B-4bit-text`, and the same r12 DFlash2 draft, greedy at low reasoning effort with 131,072 positions. Splash refused our usual oQ4 checkpoint because it lacks tokenizer files. Quench had BF16 KV and `--bulk-copy`. Splash kept its default INT8 KV, with its SSD cache off. The table has the means of three fresh servers each, in the order Q S S Q S Q, with single runs of other settings in between. Times and speeds are from the client. macOS recorded no thermal warning, and swap did not grow ([data](../benchmarks/coding-splash-2026-12-22.csv)).

| Request | Quench: first token, tokens/s | Splash: first token, tokens/s | Splash's speed against Quench | Time per pass, Quench / Splash |
| --- | ---: | ---: | ---: | ---: |
| Write a module | 0.11 s, 168 | 0.06 s, 369 | 2.2× | 20.4 / 12.5 ms |
| Edit a file | 0.72 s, 630 | 0.40 s, 896 | 1.4× | 41.5 / 16.0 ms |
| Find a bug | 3.39 s, 220 | 2.61 s, 388 | 1.8× | 21.4 / 12.7 ms |
| Write a test, conversation reused | 0.19 s, 144 | 0.10 s, 260 | 1.8× | 20.0 / 11.8 ms |

**Splash was faster on every request.** Every edit and every bug fix was right on both. Neither is graded on the module or the test, because most of those replies reached the token limit while reasoning. The replies differ, so the speeds are not for the same text. Quench repeated its own replies exactly, and Splash's changed between runs.

- **Most of the gap is the cost of a pass.** Outside the edit, a pass over the model and the draft took 20 to 21 ms on Quench and 12 to 13 on Splash. Splash's own measurements at start give 9.2 ms for three rows, 12.3 for eight and 14.5 for sixteen.
- **Tokens per pass matter less.** They were 3.4 against 4.6 on the module, and close on the last two requests (4.7 and 4.9, 2.9 and 3.1). Splash can check 16 rows, Quench 8 outside bulk copies.
- **KV precision does not explain it.** One Splash run with BF16 KV gave 306, 848, 337 and 244 tokens/s. One with Splash's own draft gave 354, 840, 329 and 247.
- **Without `--bulk-copy`,** Quench edited the file at 250 tokens/s.
- **This checkpoint is slower than oQ4 on Quench.** Passes took 14.5 to 18 ms with oQ4 in the [test above](#december-22-2026-coding-requests-on-qwen4-and-muse-glimmer), on other replies. One known difference: the fused small-batch kernels need an 8-bit shared expert, so this file takes the [grouped path](qwen4.md#what-changes-at-load-time). How much that costs was not measured.

## December 22, 2026: two clients with and without --preempt

Does [`--preempt`](server.md#pausing-a-running-generation) help enough to be the default? One client asked for 900 tokens on a 20,199-token OpenCode prompt that was already in memory. 1.5 s later a second client sent two Xcode requests, one after the other, for 150 tokens each. The model was `Qwen4-35B-A3B-abliterated-oQ4-mtp` with its r12 DFlash2 draft on the 48 GiB M5 Max with macOS 27.3. Fresh servers ran in the order off, on, on, off, each greedy and at temperature 0.6. The table has the medians of four runs.

| | Off | On |
| --- | ---: | ---: |
| Second client, first token | 3.63 s | 0.36 s |
| Second client, first reply complete | 4.64 s | 2.54 s |
| Second client, first token of its next request | 0.10 s | 1.01 s |
| Second client, both replies | 5.6 s | 5.7 s |
| First client, whole reply | 4.9 s | 8.2 s |
| Highest memory use, greedy | 5.7 GiB | 8.8 GiB |

- **Paused replies are the same.** The first client's text matched its uninterrupted run in all four paused replies.
- **The second client loses its conversation.** Its next request reused 952 or 1,354 tokens without `--preempt` and none with it. The log shows that its finished conversation isn't kept when the paused reply resumes. Reading the whole prompt again also changed the text of that second reply.

**Decision: off by default.** The rule was identical output and a clear gain. The second client's follow-up differs, and only its first reply comes sooner. Real use has shown no need either: in the live server's log up to December 22, all 26 requests that waited were behind the same client, which `--preempt` never interrupts.

## December 22, 2026: the prompt cache on disk

What does [`--park-dir`](server.md#keep-the-prompt-cache-across-restarts) save after a restart? The same OpenCode prompt, model and Mac as above, 48 tokens, greedy, with a fresh server for each request.

| Server | First token | Tokens reused |
| --- | --- | ---: |
| No directory | 3.62 and 3.81 s | 0 |
| Empty directory | 3.78, 4.39 and 4.55 s | 0 |
| Restarted with the saved prompt | 1.60, 1.62 and 1.70 s | 12,288 |

All eight replies were the same. The saved part took 319 MiB on disk. Its limit of 12,288 tokens leaves 7,911 to read. The operating system still held the file in memory, so a restart of the Mac would make the first read slower.

## December 22, 2026: replies held to a JSON schema or a tool call

[Structured replies](server-api.md#structured-replies) check each token the model picks and choose again only when the request's form rules it out. Measured on the 48 GiB M5 Max with macOS 27.3. `tests/constraint_gpu.py` checks the engines, and the rest went through `quench-server` with `Qwen4-35B-A3B-abliterated-oQ4-mtp` and its r12 DFlash2 draft.

**Speed.** No measurable cost. Two prompts asked for a list as compact JSON, with and without the matching schema, eight alternating runs each. Both forms gave the same text.

| Prompt, sampling | Tokens | Free, tokens/s | Held to the schema | Change |
| --- | ---: | ---: | ---: | ---: |
| Planets, greedy | 304 | 190.0 | 189.4 | −0.3% |
| Planets, temperature 0.6 | 293 | 188.8 | 183.6 | −2.8% |
| Cities, greedy | 380 | 154.2 | 155.3 | +0.7% |
| Cities, temperature 0.6 | 336 | 143.7 | 144.6 | +0.6% |

**Correctness.** A made-up rule that depends on the earlier tokens was never broken in 160 tokens, greedy or seeded, with or without drafts, or across a pause. A rule that refuses nothing changed no reply. This ran on Qwen4 with DFlash2 and with MTP, Inkling-2 Mini with copied drafts, Qwen3.5 0.8B with copied drafts and LFM3-VL 2B with DFlash2. For the comparison with plain decoding, Qwen4 and Qwen3.5 used the kernels that give every row a single row's bytes. LFM3 has none, and its drafted replies left the plain ones at two near ties, 0.0625 and 0.0000 apart. Inkling-2's DSpark draft was not tested, and Gemma 4, Nemotron-H, NemoChonk and Muse Glimmer were tested only without their weights. The shared decoder passed the same test on December 23 with copied drafts, on `Qwen3-0.6B-4bit` and `Llama-3.2-1B-Instruct-4bit`.

**The model has to see the schema.** The test gave a German sentence, and only the schema's descriptions said what to extract.

| Schema in the message | Right in every field | What the others did |
| --- | ---: | --- |
| Yes | 8 of 8 | |
| No | 0 of 8 | Valid JSON with an essay in the first field, or no end within 1,500 tokens |

| Decision | Reason |
| --- | --- |
| Hold replies by checking the pick first | The mask is worked out only for a refused token, which keeps drafts and speed. |
| Don't add the schema to the prompt yet | Clients that already write it in a message would send it twice. The guide tells callers to include it. |

## December 22, 2026: Inkling-2 against mlx-vlm

Until now Inkling-2 had only been compared with itself. [`tests/inkling2_oracle.py`](../tests/inkling2_oracle.py) gives Quench and mlx-vlm 0.8.1 (MLX 0.32.5) the same token IDs on `Inkling-2-Mini-MLX-4bit`, without drafts, on the 48 GiB M5 Max with macOS 27.3. It compares logits and the output of all 48 layer visits at the last ID of each prompt and the 31 that follow, then 64 greedy IDs. The most accurate reference is mlx-vlm's own code with 32-bit weights and values on the CPU.

**Quench's output is right.** With the BF16 cache it is as close to the 32-bit run as MLX is. Each cell is the mean and the largest KL divergence from the 32-bit run.

| Run | Chat, 28 IDs | Code, 1,300 IDs | Prose, 12,000 IDs |
| --- | ---: | ---: | ---: |
| MLX, four ways to split the prompt | 0.0010–0.0047, 0.088 | 0.0030–0.0058, 0.120 | 0.0062–0.0099, 0.050 |
| Quench, BF16 cache | 0.0015, 0.008 | 0.0024, 0.033 | 0.0078, 0.031 |
| 32-bit reference with an NVFP4 cache | 0.0089–0.0236, 0.394 | 0.0032–0.0128, 0.362 | 0.0207, 0.116 |
| Quench, NVFP4 cache | 0.0194, 0.276 | 0.0072, 0.129 | 0.0203, 0.164 |

- **BF16 cache.** Quench chose the 32-bit run's top ID at all 96 positions. At every layer visit its median error was at most 1.11 times that of the worst MLX run. Prompt chunks of 1,024 and 2,048 gave the same bytes. Of 64 greedy IDs it matched MLX for 63, 64 and 39. Where they part, MLX's top two are 0.28 and 0.11 apart, and rounding alone moves its logits by more than that.
- **NVFP4 cache.** It costs accuracy: the largest KL is about 3 times MLX's on the chat and the prose, beyond the limit of 2 that BF16 is held to. The format causes that, not a mistake in Quench. The 32-bit reference with [the same rounding](../src/nvfp4.h) of its cache loses about as much: Quench's median error was at most 1.12 times the reference's at any visit. The top ID still agreed at 94 of 96 positions. BF16 is the default.
- **Could the test have missed a mistake?** The usual limits on the worst position could. They passed MLX with logarithmic scaling turned off, and with a sliding window one ID short, because a few very large activations hide small errors. Two checks were added after seeing that. The median error per visit catches the missing scaling at 3 times the noise. The second check measures how much of each mistake is in a run at the first visit it changes: 0.97 and 0.98 for the broken runs, within 0.03 of zero for the others, and 0.00 for Quench on both.
- **One run is not a spread.** Judged against a single 32-bit run with an NVFP4 cache, Quench failed on the chat and the code. Four repeats with the keys and values rounded at random to BF16 first showed that the reference moves that much by itself, mostly at the same positions. Another four, with different random rounding, reached only 0.148 on the chat, where Quench still passed, just inside the limit of 0.297. The prose has only the single run.

Not covered: DSpark and copied drafts, images, sampling, and prompts past 12,032 IDs. The code prompt is easy to continue, so its greedy IDs prove little. To repeat it, run `make inkling2-float32` (CPU, minutes), then `make inkling2-oracle-test` in an [exclusive window](benchmarks.md), which took 3 minutes.

## December 22, 2026: Qwen3 on the shared decoder

The first model on the [shared decoder](runtime.md#shared-decoder), `mlx-community/Qwen3-0.6B-4bit` at `57cd3e6` on the 48 GiB M5 Max.

**Accuracy.** The reference is mlx-lm in FP32 on the CPU, with the 4-bit weights unpacked. Quench reads the first part of each text as a prompt and the last 24 IDs one at a time. The limits were committed before the first GPU run: the same greedy ID wherever FP32 puts the best two more than 0.5 apart, and a mean KL below four times that of mlx-lm in the checkpoint's own BF16, plus 0.001. All three texts pass.

| Text | IDs | Mean KL, Quench | Mean KL, mlx-lm BF16 | Greedy IDs as FP32 |
| --- | ---: | ---: | ---: | ---: |
| A short chat | 49 | 0.00059 | 0.00058 | 23 of 24 |
| C source | 601 | 0.00029 | 0.00029 | 24 of 24 |
| This repository's guides | 2,700 | 0.00083 | 0.00073 | 24 of 24 |

**Speed.** The [4,096-token rename prompt](../benchmarks/qwen3-2026-12-22.csv), 256 greedy tokens, medians of three fresh processes per setting in alternating order:

| | Tokens/s | First token |
| --- | ---: | ---: |
| mlx-lm | 378.9 | 0.143 s |
| Quench | 391.7 | 0.126 s |
| Quench with copied drafts | 440.8 | 0.127 s |

The ranges do not overlap. Quench's reply leaves mlx-lm's at token 180, and is the same with and without copied drafts. The larger Qwen3 models have not been timed.

**Prompts.** Ten conversations, with and without thinking, a system message, tools and a tool result, gave the same IDs as transformers' own rendering of the checkpoint's template.

**Saved conversations** (at `ee2b94e`). Eleven of thirteen replies equal the plain run's, with copied drafts, after another conversation, after a pause and up to the last position. The other two continue a reused conversation, live and parked, and leave the plain reply at token 165. That is rounding by limits written down before the run ([`tests/decoder_state_test.py`](../tests/decoder_state_test.py)): reuse splits the prompt at another place, and rows computed together round differently.

| At token 165 | Limit | Plain | Reused |
| --- | ---: | ---: | ---: |
| Choice below FP32's best logit | 0.5 | 0.010 | 0.000 |
| Mean KL from FP32 up to there | 0.004 plain, 0.0014 reused | 0.00047 | 0.00051 |
| KL from FP32 there | 0.0093 reused | 0.0008 | 0.0013 |

The limits for the reused reply follow from the plain one: twice its mean plus 0.0005, and twice its largest KL so far.

**Tools.** Asked through the server to use `get_weather` for Oslo, the model called it with `{"city": "Oslo"}`. Asked only for the weather, it answers without the tool, as FP32 does.

**Memory.** `quench check` plans 0.84 GiB for the speed runs, and Metal allocated 0.84.

- **A renamed kernel cost a GPU window.** The builder named an embedding kernel that `main` had renamed, and the barrier planner accepts kernels it has no signature for. `make decoder-graph-test` now looks up every kernel the builder names.
- **Not covered.** YaRN, which DeepSeek-R1-0528-Qwen3-8B needs, has only been tested on its config: the file names a scale for sine and cosine that transformers and mlx-lm ignore. Files in other widths, and 4-bit files whose tensors are not aligned to 8 bytes, take kernels that this checkpoint doesn't use.

To repeat it, run `tests/decoder_oracle.py` and `tests/decoder_state_test.py` as their first lines say, and `tools/mlx_lm_compare.py` for the speed.

## December 23, 2026: Llama on the shared decoder

The second family on the [shared decoder](runtime.md#shared-decoder), `mlx-community/Llama-3.2-1B-Instruct-4bit` at `0823137` on the 48 GiB M5 Max. It has heads of 64 values, scales and norms in F16, and tensors at odd byte offsets, none of which Qwen3's file has.

**Accuracy.** As for [Qwen3](#december-22-2026-qwen3-on-the-shared-decoder), against mlx-lm in FP32 on the CPU. mlx-lm runs this file in F16, which is finer than the BF16 between Quench's kernels, so a multiple of its error is no fair limit. Instead the mean KL had to stay below 0.002 on each text, and the greedy ID had to be FP32's wherever its best two are more than 0.5 apart. Both were committed before Quench had produced any output. All three texts pass.

| Text | IDs | Mean KL, Quench | Mean KL, mlx-lm F16 | Greedy IDs as FP32 |
| --- | ---: | ---: | ---: | ---: |
| A short chat | 71 | 0.00036 | 0.000006 | 24 of 24 |
| C source | 601 | 0.00021 | 0.000005 | 24 of 24 |
| This repository's guides | 2,700 | 0.00037 | 0.000009 | 22 of 24 |

Quench is much further from FP32 than mlx-lm is here. Rounding FP32's own logits to BF16, and nothing else, already gives a mean KL of 0.00012 to 0.00028 on these texts.

**Speed.** The [4,096-token rename prompt](../benchmarks/llama-2026-12-23.csv), 256 greedy tokens, medians of three fresh processes per setting in alternating order. The Mac had 8.4 GB in swap, unchanged during the runs.

| | Tokens/s | First token |
| --- | ---: | ---: |
| mlx-lm | 363.8 | 0.169 s |
| Quench | 449.9 | 0.174 s |
| Quench with copied drafts | 1,389.0 | 0.175 s |

All nine runs wrote the same 256 IDs. Decoding is 24% faster than mlx-lm, and the first token 3% later. Copied drafts help this much because the reply repeats the prompt: all 214 proposed IDs were right.

**Prompts.** Eight conversations with system messages, tools and tool results gave the same IDs as transformers' own rendering of the checkpoint's template, for this file and for Llama 3.1 8B.

**Saved conversations.** Eleven of thirteen replies equal the plain run's. The other two continue a reused conversation, live and parked, and differ from the plain reply at its first token. [The same rules](../tests/decoder_state_test.py) as for Qwen3, with 0.002 as the plain limit, call that rounding: the reused replies start with FP32's best choice, and the plain one with a choice 0.078 below it. The KL there is 0.0003 reused and 0.0008 plain.

**Tools.** Asked through the server to use `get_weather` for Oslo, the model called it with `{"city": "Oslo"}`. Asked for the text `{"city": "Oslo"}` with the same tool available, it wrote that as text.

**Memory.** `quench check` plans 0.89 GiB for the speed runs, and Metal allocated 0.89. The weights count in full, because they are copied into aligned memory.

- **F16 scales have their own decode kernels.** About 31% of this file's scales change when rounded to BF16, by up to 0.4%. The norms don't change at all, so they are converted when the model opens. Qwen3.5's 31 decode kernels share their source with the new ones, and compile to the same code as before.
- **Dropped: decode kernels that read weights at any offset.** Copying the weights once needs no second set of kernels. It costs their size in memory.
- **Not covered.** Llama 3.1 8B has only been checked for prompts and memory. Llama models whose query heads don't divide by four per key head, or with 5 or 6-bit weights, take kernels this file doesn't use.

To repeat it, run the tools named for [Qwen3](#december-22-2026-qwen3-on-the-shared-decoder) on this checkpoint.

## December 23, 2026: MLX files with other widths for Qwen3.5

Qwen3.5 and Qwen3.8 now [read](server-api.md#qwen35-weight-formats) 5 and 6-bit weights and files that mix 4, 5, 6 and 8 bits. As [for Gemma 4](#december-22-2026-mlx-files-with-other-widths-for-gemma-4), no published file was downloaded. `tests/affine_oracle.py widen` made copies of `Qwen3.5-0.8B-4bit` and `Qwen3.8-27B-4bit` on the 48 GiB M5 Max. The 5, 6 and 8-bit copies hold the 4-bit file's exact weights, so they test the format and say nothing about the quality of a real file at that width. The mixed copy has random low bits.

**Files that loaded before give the same output.** All the kernels `main` had compile to the same code. On the 0.8B at 4 bits, the first 32 scores of four replies at chunks of 256 and 2,048, and 256 IDs with and without copied drafts, are those of `main` bit for bit.

**Accuracy of the 0.8B.** Four prompts of 24 to 3,891 IDs against an FP32 pass on the CPU, over 32 forced IDs each. Every case met the limit, twice mlx-lm's mean KL plus 0.0001:

| File | Mean KL, Quench | Mean KL, mlx-lm | Quench has FP32's top ID |
| --- | ---: | ---: | ---: |
| 4-bit | 0.00061 | 0.00080 | 126 of 128 |
| 5-bit | 0.00055 | 0.00086 | 126 of 128 |
| 6-bit | 0.00071 | 0.00172 | 126 of 128 |
| 8-bit | 0.00071 | 0.00172 | 126 of 128 |
| Mixed | 0.00071 | 0.00102 | 127 of 128 |

- **Same weights, same scores.** Where they continue from the same IDs, the 5, 6 and 8-bit copies give the 4-bit file's scores bit for bit. The means differ because each file is scored on mlx-lm's reply to it.
- **Against mlx-lm.** 18 of the 20 replies part from mlx-lm's within 256 IDs. FP32 prefers Quench's ID in 15 of them and mlx-lm's in three, by at most 0.15. Copied drafts changed no reply.

**Speed of the 27B.** The [4,096-token rename prompt](../benchmarks/qwen35-formats-2026-12-23.csv) and 256 greedy tokens, one fresh process per setting:

| Copy | Plain, tokens/s | Copied drafts, tokens/s | First token | mlx-lm, tokens/s | mlx-lm, first token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5-bit | 26.3 | 32.2 | 5.99 s | 25.3 | 5.17 s |
| 6-bit | 22.9 | 27.2 | 6.32 s | 21.5 | 4.63 s |

Quench's reply parts from mlx-lm's at the third ID, a near tie: after the first two, FP32's best three choices are within 0.09 of each other. Both copies gave the same reply in each engine.

In mlx-lm the prompt was read once before the timed pass, in Quench not. `quench check` planned 19.679 GB for the 5-bit copy and 23.041 GB for the 6-bit one. The runs with copied drafts allocated 19.673 and 23.035 GB.

**The 5 and 6-bit kernels.** `tests/qwen35_formats_gpu_test.py` stores the same weights at 8 bits, and all 698 results are equal bit for bit. It also compares the row kernels with an FP64 product. They round each weight to BF16, and against such weights their largest error is 0.0032 at 5 bits and 0.0035 at 6, with a limit of 0.0039. Against unrounded weights it is 0.0038 and 0.0064, so the rounding costs more than the arithmetic. The first run used unrounded weights and stopped at the first 6-bit shape with 0.00405, which a CPU product with rounded weights reproduces. The reference was changed and the limit was not.

**The decode kernel test compares with real errors now.** `tests/qwen35_step_test.py` passed a row stride of 0, so the kernels it uses as a yardstick wrote all rows to one place. Their errors came out near 1, and its 28 comparisons could not fail. With the stride fixed those errors are 0.0020 to 0.0074, and on the GPU the decode kernels pass all 28 with the limit unchanged. That settles whether the kernels already on `main` are accurate enough. A 5% error put into a CPU copy of the kernels passed all 28 before and fails all 28 now. The test also refuses a yardstick above 0.05.

## December 23, 2026: fused 4-bit shared-expert kernels for Qwen4

`Qwen4-35B-A3B-4bit-text` keeps its shared expert at 4 bits in groups of 64. Previously `src/decode_build_layers.c` required an 8-bit group-128 shared expert (`shared_q8`) for the four-dispatch `fast_decode` MoE path, sending `4bit-text` through the 13-dispatch `moe_grouped` fallback. Adding bit-exact `moe_shared_glu_q4_r1..8` and `moe_shared_down_q4_r1..8` in `src/stages.metal` puts `4bit-text` on the same four-dispatch verify/decode path as `oQ4` (keeping `qt_shared_down` gated on Q8 and preserving `moe_grouped` when `fast_decode=0`).

**Correctness.** `tests/verify_rows_test.py` matched `affine_vector` + `swiglu` + exact BF16 `gate_probability` bit for bit across all 79 cases (`rows = 1..8`). `tests/qwen4_mlx_stream_test.py` passed on `Qwen4-35B-A3B-4bit-text` (fixed IDs, stops, cancellation, live reuse and seeded replay).

**Speed.** Two alternating fresh-server pairs (`main`, `branch`, `branch`, `main`, `dbd07b7` vs branch) on the 48 GiB M5 Max running `tools/coding_bench.py` on `Qwen4-35B-A3B-4bit-text` with `Qwen4-35B-A3B-DFlash2-r12`, `--dflash-max-rows 8 --bulk-copy --kv-cache bf16 --capacity 131072`. Swap used fell from 10.74 to 8.04 GiB across the window with no thermal warning.

| Request | `main`, tokens/s | Branch, tokens/s | Change | GPU ms/token (`main` → branch) |
| --- | ---: | ---: | ---: | ---: |
| Write a module | 165.7, 138.3 | 220.2, 212.4 | +42.3% | 5.67–6.94 → 4.26–4.49 |
| Edit a file | 641.3, 519.2 | 731.0, 696.4 | +23.0% | 1.50–1.87 → 1.30–1.39 |
| Find a bug | 171.5, 139.0 | 260.7, 250.0 | +64.5% | 5.45–6.93 → 3.61–3.81 |
| Write a test, reused | 138.9, 117.0 | 210.6, 199.8 | +60.4% | 6.83–8.20 → 4.47–4.79 |

- **Replies.** Both branch runs produced identical replies and solved `edit` and `fix`. Replies differed from `main` because `main` used `moe_grouped` (`route` with `P(rows)` and `moe_scatter`), whereas the branch runs single-token verify arithmetic (`route_rows` with `P(1)` and `moe_routed_down_combine`), matching `oQ4`.

**Tried and dropped in synthetic M5 Max benchmarks (not shipped).**

- **Deduplicated mini-batch Q4 routed experts at 3–8 rows.** A 4-dispatch bit-exact bucketing path (`bucket` → `dedup_glu` → `dedup_down` → `combine`, `MAX_C=4` and `8`) over 40 simulated layers (~2.53 GiB physical Q4 weights, realistic 18/29/35/45/53 unique experts at 3/6/8/12/16 rows) matched `moe_routed_glu` + `moe_routed_down_combine` bit for bit, but was slower at 3–8 rows (`2.56 → 2.77 ms` at 3, `4.22 → 4.39` at 6, `5.22 → 5.36` at 8): M5 Max's L2/SLC already deduplicates the 38 MB/layer unique GLU weights within one dispatch, so the extra 80 barriers/pass hurt. At 12–16 rows (where unique GLU weights spill past SLC), `C4` deduplication won: `7.35 → 7.15 ms` (−3%) at 12 rows and **`10.62 → 9.22 ms` (−13%) at 16 rows**.
- **Scalar-norm hyper-connections (omitting the `norm` buffer).** Over 81 physical HCs (~347 MiB Q8 weights, `+1` odd byte offset), emitting only `merged` + 4 inverse-norm scalars per row and recomputing `B(merged * inv * (1 + weight))` on load matched bit for bit but was slower across every row count: `+16–24%` on row kernels (`1.35 → 1.57 ms` at 3 rows, `2.31 → 2.87` at 8) and `+2–5%` on `qt_hc_*` (`2.14 → 2.26 ms` at 8 rows). In the same benchmark, `qt_hc_*` stayed nearly flat from 8 to 16 rows (`2.14 → 2.30 ms`), while `BaseRow` beat `qt_hc_*` at 3–6 rows (`1.35` vs `2.16 ms` at 3; `1.95` vs `2.13 ms` at 6), confirming the existing `rows >= 7` threshold.

## December 23, 2026: copied drafts and wide bulk copy verification for Muse Glimmer

Muse Glimmer 1.5 now supports copied drafts (`QD_CAP_COPIES`, `default_copy_gram = 8`), including wide blocks of 32, 64 and 128 rows (`MG15_BULK`) that run the BF16 prefill backbone into a 1.63 MiB residual staging buffer (`bulk_x`) and score logits in 16-row head chunks (`mg15_head_graph_build`), stopping on the first mismatch without projecting rejected rows' logits. In copy-only mode (without DFlash-2), matches ramp adaptively through `4 → 16 → 64 → 128` rows after full block hits. With 16-row DFlash-2 loaded (`dflash_max_rows >= 6`), copies require a 16-token verbatim match strictly inside the prompt (`qd_copy_propose_prefix`) with at least 32 rows available and jump directly into `64 → 128`-row bulk verification, so short generated repeats never preempt the assistant.

**Correctness.** On a 381-ID verbatim-repeat prompt (`stream_cli`, 420 generated IDs, `Muse-Glimmer-1.5-30B-INT4`), `copy_gram = 8, copy_limit = 4` matched plain decoding on all 420 IDs and all 202,048 final BF16 logits bit for bit. `tests/muse_glimmer_draft_http.py` passed: `copy` mode (without DFlash-2, `21/37` copied in 5 blocks) and `dflash2` (`--dflash-max-rows 5`, `70/92` drafts with `15/17` copied) produced identical xhigh SSE streams, tool calls (`inventory({"code": "AX"})`), answers and token usage.

**Copy-only speed (no DFlash-2 assistant, 420 IDs on the repeat prompt, M5 Max).**

| Mode | Decode tokens/s | Wall (s) | Accepted / proposed |
| --- | ---: | ---: | ---: |
| Plain | 32.9 | 13.19 | 0 / 0 |
| Copy (`copy_limit = 4`, bit-exact) | 59.9 (+82%) | 7.38 | 193 / 196 |
| Copy with bulk (`4 → 16 → 64 → 128`) | 97.3 (+196%) | 4.78 | 293 / 424 |

**DFlash-2 + bulk copy speed.** Two alternating fresh-server pairs (`main` `984daca`, branch, branch, `main`) on the 48 GiB M5 Max running `tools/coding_bench.py` plus a 900-ID high-effort math reasoning prompt on `Muse-Glimmer-1.5-30B-INT4` + `Muse-Glimmer-1.5-30B-INT4-assistant` (`--kv-cache bf16 --capacity 131072 --chunk 2048 --park 4 --park-gib 2`). Swap used stayed at 5.95–5.98 GiB with no thermal warning. All five requests produced identical greedy replies on both builds.

| Request | `main`, tokens/s | Branch, tokens/s | Change | Copied drafts (branch) | GPU ms/token (`main` → branch) |
| --- | ---: | ---: | ---: | ---: | --- |
| Write a module (1,725 IDs) | 150.4, 141.0 | 150.0, 144.0 | +0.9% | 0 / 0 | 6.57–7.02 → 6.57–6.87 |
| Edit a file (1,987 IDs) | 192.4, 160.3 | 220.1, 200.0 | +19.1% | 728 / 951 (9 blocks) | 5.14–6.19 → 4.50–4.97 |
| Find a bug (407 IDs) | 84.3, 79.8 | 81.8, 70.3 | −7.3% | 111 / 190 (2 blocks) | 11.78–12.45 → 12.14–14.10 |
| Write a test, reused (500 IDs) | 88.3, 87.0 | 78.8, 81.1 | −8.8% | 0 / 0 | 11.25–11.44 → 12.26–12.62 |
| High-effort reasoning (900 IDs) | 80.0, 78.8 | 73.1, 77.5 | −5.2% | 0 / 0 | 12.31–12.53 → 12.73–13.52 |

On `test` and `reason`, branch ran zero copied blocks and identical draft counts (`393/564` and `677/1031`), so the middle-pair dip reflects warm thermal state across consecutive rounds. The 64-block bulk pause after a `< 50%` accepted bulk block limited `edit` to 9 copied blocks (`210.0` tok/s mean); without that pause in an earlier run (`19` copied blocks, `1,577/2,029` accepted), `edit` reached `233.6` tok/s (`+28.9%`), leaving shorter bulk-pause tuning as a follow-up.

**Tried and dropped in this work (not shipped).**

- **Immediate 64-row bulk copy on the first 8-gram hit.** Short boilerplate matches triggered 64-row blocks (`23/189` copied in `muse_glimmer_draft_http.py`, `18/134` on the repeat prompt), hurting throughput and breaking exactness on short prompts. Replaced by the `4 → 16 → 64 → 128` ramp in copy-only mode.
- **8-gram preemption and full-history self-copying alongside 16-row DFlash-2.** On `write`, DFlash-2 already achieved 80% acceptance (`1,516/1,902`, `145–150` tok/s), while 8-gram copies preempted it 46 times (`190/526`, −15.4%) and even 16-gram self-copies across generated `unittest` setup lines fired 15 low-hit 64-row blocks (`174/945`, −18.1%). Restricting DFlash-2 bulk copies to prompt text (`qd_copy_propose_prefix`) eliminated all false triggers on `write` (`0/0` copies, `+0.9%`).
- **Online acceptance-ratio scaling (`cal_scale`) in `mgdf_verify_rows`.** Scaling `accept_rate(c)` by EMA `(obs + 2) / (pred + 2)` in `[0.50, 1.25]` with 1-row backoff when `recent < 0.35` inflated `cal_scale` above `1.0` on greedy (`T=0`) reasoning (where acceptance exceeds the `T=1` curve), widening blocks (`677/1,031 → 669/1,199`) and slowing `reason` by −3.9% (`74.8 → 71.9` tok/s). Reverted.

## December 21, 2026: ideas from Strata 0.2.37

[Strata 0.2.37](https://github.com/Niko1221/Strata/releases/tag/v0.2.37) (MIT) reworked its Qwen4 engine. No code was taken from it.

| Idea | Result | Decision |
| --- | --- | --- |
| Copy drafts from file reads without their line numbers | OpenCode prefixes each line it reads with `30: `, so a quoted block stops matching at every line. Of 113 recorded edits of three or more lines, 19 quoted text found verbatim in earlier output and 66 did once the numbers were stripped. A CPU replay of 92 local OpenCode sessions (3,086,666 generated IDs, seven-ID copies, match length 8) added the stripped text to the copy index. Copied IDs went from 15.3% to 15.4% overall and from 52.0% to 53.0% in edits. Modelled time was unchanged overall and 1.2% lower in edits, which are 1.7% of the output. | Not built. A copy already restarts eight IDs into each line. |
| Screened vocabulary head | Strata bounds each row with 4-bit weights and computes only the rows that can win. Our Qwen4 head takes 5.3–6.1% of a six-row verification ([Q1](speedup-candidates.md#qwen4)). Reading 4 bits instead of 6 could save about 2% of it at best, and the bound gives a greedy winner only, not the scores sampling needs. | Not built. |
| On-disk pipeline cache | Strata cut its start from 9.4 to 0.56 s. `qd_engine_open` already takes 0.50 s on Qwen4 ([O3](speedup-candidates.md#other-adapters-and-the-server)). | Nothing to gain. |
| CPU workers for experts that do not fit, and 64 parallel requests | They help models larger than GPU memory and servers with many users. | Outside Quench's single-user target. |

Strata's M5 Max figures (246 IDs/s on structured output, 295 on code edits) use a GGUF checkpoint and its own prompts, so they are not comparable with ours.

## Early stage gates

These reports preserve the order of decisions. A hold in a report applies to that build. The [acceptance rules](benchmarks.md#kernel-gate) allowed a loading route as well as a compute route.

1. [Router](archive/kernel-gate-run.md) replay passed numerically. The [first full run](archive/four-stage-gate.md) passed one case, [DeltaNet fixes](archive/delta-sparse-gate.md) brought it to seven, and [parity repairs](archive/step2-parity.md) reached 20/20. The [clean repeat](archive/step2-handoff.md) still lost 19/20 on median speed.
2. [Back-to-back trials](archive/back-to-back.md) ruled out idle gaps as the explanation. [Reusing submissions](archive/submission-overhead.md), [dependency barriers](archive/hazard-barriers.md) and [chaining layers](archive/chained-layers.md) saved work without closing the whole gap.
3. [Dense attention](archive/dense-attention.md) narrowed the short-context gap. [Fused index scoring](archive/fused-index-scoring.md) improved long context. [Staged projections](archive/staged-projection.md) superseded [row reuse](archive/projection-row-reuse.md).
4. [Byte-safe mapped loading](archive/speed-experiments.md#full-backbone-read-only-mapping) qualified the loader. [Python attention replay](archive/attention-replay.md) and [decode profiling](archive/decode-profile.md) preceded the [native loop](native-engine.md). The [rc1 fixed-ID baseline](archive/baseline.md) and [earlier request timeline](archive/prefill-request-timing.md) measure different clocks from the [rc2 service comparison](archive/engine-audit.md#final-build).

## December 23, 2026: Gemma 4 E2B and E4B

These rules were committed before either model had run on Quench. The checkpoints are `mlx-community/gemma-4-e2b-it-4bit` at `23876752` and `lmstudio-community/gemma-4-E4B-it-MLX-4bit` at `ce713a00`. Both models must pass each rule, and the FP32 reference runs on the CPU over the same 4-bit weights.

- **Prompts and replies** (`tests/affine_oracle.py judge`). Four prompts, read in chunks of 2,048 and of 256 tokens, with 32 IDs scored in each reply. The mean KL to FP32 must stay below twice mlx-lm's plus 0.0001 for each prompt and chunk size. Quench must pick FP32's top ID wherever its margin is above 0.5. Of the 256 generated IDs, the first that differs from mlx-lm's must be a choice FP32 separates by less than 0.5.
- **Decode kernels** (`judge-decode`). Their mean KL to FP32 may be at most 1.25 times the row kernels', with at most two more positions above 0.03 and at most two fewer top IDs. They must keep FP32's top ID wherever the margin is above 0.5 and the row kernels have it.
- **Conversation state, E2B only** (`tests/decoder_state_test.py`). Copied drafts, reuse, parking and a pause must give the plain reply, or leave it where both choices are within 0.5 of FP32's best. The KL limits there are relative to the plain reply.
- **12B and 26B-A4B.** The same 128 IDs as `main`, with and without copied drafts.

Speed against mlx-lm is reported and decides nothing.

**Accuracy.** The test programs pass both models on every rule, but one sentence above is stricter than its program and E2B misses it. On the first prompt its reply leaves mlx-lm's at the ninth ID, where FP32 separates the two choices by 0.542, more than the 0.5 the sentence allows. FP32 prefers Quench's choice there. The program only limits how far Quench's choice may fall below mlx-lm's.

| Mean KL to FP32 by prompt length | E2B, Quench | E2B, mlx-lm | E4B, Quench | E4B, mlx-lm |
| --- | ---: | ---: | ---: | ---: |
| 21 IDs | 0.0016 | 0.0072 | 0.0006 | 0.0011 |
| 24 IDs | 0.0011 | 0.0010 | 0.0003 | 0.0002 |
| 1,458 IDs | 0.0012 | 0.0015 | 0.0005 | 0.0012 |
| 4,030 IDs | 0.0013 | 0.0015 | 0.0007 | 0.0007 |

Both chunk sizes gave the same figures to three digits. Of 128 scored IDs per model, 127 are FP32's top ID. All four E2B replies leave mlx-lm's at some point, and FP32 prefers Quench's choice in three. Two of E4B's match for all 256 IDs, and FP32 prefers one choice of each engine in the other two. Copied drafts never changed a reply.

**Decode kernels.** Over 124 positions their mean KL is 0.63 times the row kernels' on E2B and 1.05 times on E4B, and no clear choice is lost.

**Conversation state.** On E2B, eleven of thirteen replies equal the plain run's. The other two, a reused conversation live and parked, leave it at ID 90, where their choice is 0.311 below FP32's best. That is within the rule. E4B's saved conversations were not tested.

**12B and 26B-A4B.** Same 128 IDs as `dbd07b7` on a 1,462-ID prompt, with and without copied drafts. Their kernels compile to the same code as before.

**Speed.** The [4,096-token rename prompt](../benchmarks/gemma4-small-2026-12-23.csv) on the 48 GiB M5 Max, 256 greedy tokens, medians of three fresh processes per setting in alternating order. The Mac had 6.1 to 6.5 GB in swap.

| | E2B tokens/s | E2B first token | E4B tokens/s | E4B first token |
| --- | ---: | ---: | ---: | ---: |
| mlx-lm | 132.6 | 0.180 s | 80.1 | 0.652 s |
| Quench | 230.8 | 0.421 s | 90.9 | 1.034 s |
| Quench with copied drafts | 735.7 | 0.424 s | 370.0 | 0.977 s |

Decoding is 74% faster than mlx-lm on E2B and 13% on E4B. Reading the prompt is slower: the first token takes 2.3 times as long on E2B and 1.6 times on E4B. All nine runs of each model wrote the same 256 IDs. Copied drafts help this much because the reply repeats the prompt.

**Memory.** For the speed runs `quench check` plans 1.58 GB on E2B and 4.73 on E4B, and Metal allocated 1.57 and 4.72. The peak of the whole process was 1.63 and 4.87 GB.

**Server, E2B.** It answered a chat, called `get_weather` for Oslo, thought before a reply and followed a JSON schema. An image and an audio clip were refused by name with status 400.

**Server, both models.** After the merge each one answered a chat, called a tool, used its result, took a follow-up turn on the kept conversation, wrote a long reply and refused an image.

**Thinking off under a schema.** The same check found that both models reasoned before a JSON reply although thinking was off: 2,211 characters and 546 tokens in all on E2B, 2,798 and 730 on E4B, at temperature 0. The 12B needed 11 tokens. Their prompts don't close an empty thought as the larger models' do, and the reply grammar let every Gemma 4 reply start with one. Once the schema ruled out ordinary text, the models took that way out. The grammar now leaves it out for these two when thinking is off, also for required and named tool calls. `make chat-grammar-test` covers it on a made-up Gemma vocabulary.

Checked on the live server at `2263ece`, at temperature 0, with one prompt per case:

| Request | E2B | E4B |
| --- | --- | --- |
| Schema, thinking off | 17 tokens, no reasoning | 22 tokens, no reasoning |
| Required or named call, thinking off | 15 tokens, no reasoning | 15 tokens, no reasoning |
| Schema, thinking on | 1,698 characters of reasoning, then valid JSON | 2,548 characters, then valid JSON |

The 12B still takes 11 tokens. With thinking off, a schema reply after a tool result had no reasoning on E2B, E4B, 12B or 26B-A4B. The grammar would still let the 12B and 26B-A4B think there.

The same check led to [a fix for Inkling-2](#december-23-2026-forced-replies-on-inkling-2-with-thinking-off).

- **The per-layer input table stays out of Metal.** Copying each step's rows from the mapped file saves 1.23 GiB of Metal memory on E2B and 1.48 on E4B.
- **Three kernels are new and three have a version for the 512-position window.** The 1,977 checks of `tests/gemma4_step_test.py` on synthetic data pass, including the shapes of both models.

## December 23, 2026: forced replies on Inkling-2 with thinking off

Inkling-2 Mini (`lmstudio-community/Inkling-2-Mini-MLX-4bit`) on the live server at `2263ece`, with its DSpark draft, effort `none` and temperature 0. The schema and the call used the prompt "Tell me about Paris.":

| Request | Result |
| --- | --- |
| Plain chat, two prompts | 101 and 391 characters of reasoning, then an answer |
| JSON schema | 391 characters of reasoning, then valid JSON |
| Required tool call | Never came: still reasoning at 300 and at 2,000 tokens (7,157 characters) |

- **Effort `none` is a hint.** The checkpoint's template writes "Thinking effort level: 0" and nothing more, and the [model card](https://thinkingmachines.ai/model-card/inkling-2-mini?full=true) says the lowest setting doesn't fully disable reasoning. Quench's prompts equal the template's in 128 cases (eight conversations, with and without tools, every effort). So plain chat stays as it is.
- **The missing call was our grammar's doing.** Each thought of Inkling-2 is a message of its own, and the grammar let any number follow each other. This prompt needs no tool. Whenever the model went to answer in text, the grammar ruled that out and another thought was the way on. In the long run 1,293 of 1,309 copied draft tokens were accepted, so it was repeating itself.
- **Change.** A reply that must follow a schema or make a call now gets one thought at most, as in most other families, and none with effort `none`. The template writes earlier replies without a thought too, so the format allows it. Free text with optional tools is as before.
- **Checked without the GPU.** `make chat-grammar-test` fails without the change. On the real tokenizer, required calls, named calls and schema replies without a thought are read back correctly, and the next turn's prompt repeats all their IDs, so the cache is reused.

Checked on the live server at `eee616a`, with DSpark, temperature 0 and "Tell me about Paris.", one run per case:

| Request | Effort `none` | Thinking on |
| --- | --- | --- |
| Required tool call | 32 tokens, no reasoning | 322 tokens, 1,104 characters of reasoning |
| Named tool call | 32 tokens, no reasoning | Not run |
| JSON schema | 13 tokens, no reasoning | 207 tokens, 806 characters of reasoning |

The turn with the tool's result reused 133 of the 134 IDs before it, all but the last, and got an answer. That answer is free text, and the model reasoned for 686 characters first. Plain chat still has 101 characters of reasoning. Forced replies without DSpark were not run.

Muse Glimmer's grammar also lets one thought follow another. At effort `low` it made the required call on this prompt after 55 characters of reasoning, 63 tokens in all. Its grammar is unchanged.

## December 23, 2026: Qwen4 Lightning Indexer pooling fusion, FP8 bank and 2-pass block selection

Measured on the 48 GiB M5 Max against `Qwen4-35B-A3B-abliterated-oQ4-mtp` + `Qwen4-35B-A3B-DFlash2-r12` (`59,945`-ID BF16-KV and `115,948`-ID NVFP4-KV needle-in-a-haystack prompts, 128 greedy tokens, plus synthetic kernel microbenchmarks and `5,117`-ID sparse parking/restore parity):

- **Shipped — fused `pool_normalize_bank` and compact indexer state (100% bit-exact).** Fusing `pool_index` and `normalize_rope` into one 32-lane simdgroup kernel (`pool_normalize_bank` in `src/sparse.metal`, exchanging RoPE peers with `simd_shuffle_xor(v, 8)`) eliminates the permanent `pooled` and `block_positions` device buffers when `own_state` is active (`src/decode_build.c`, `src/decode_build_layers.c`, `src/plan_qwen4.c`). Verified `0 / 131,072` BF16 bit differences against `pool_index` + `normalize_rope`, `128 / 128` greedy ID match at both 60K BF16-KV and 116K NVFP4-KV, and exact sparse parking/restore parity (`source = 4`, `5,117` reused IDs). Cuts planned and allocated GPU memory by **81.25 MiB at 131,072 capacity** (`1,348.7 → 1,263.5 MB` KV+indexer across 10 attention layers; **89.38 MiB** with MTP, **40.63 MiB** at 65,536, `-72.4 MiB` measured Metal allocation at 115,948 positions) and halves block-pooling dispatches (`20 → 10` per block-completing step). Keeps `pool_index` + `normalize_rope` when `!own_state` so `tests/reference/` oracle tests stay unchanged.
- **Tried and dropped — software-unpacked FP8 E4M3 indexer bank (`pool_normalize_bank_fp8` + `index_scores_fp8_32x128`).** Quantizing `bank` to E4M3 (`128 B` codes + `4 B` F32 scale per 4-token block) saved an additional `38.75 MiB` at 131K (`-120 MiB` total with fused pooling; exact parking/restore parity passed), but dequantizing via a 256-entry constant LUT into a 16 KiB staging union for two `K = 64` MPP `matmul2d` passes ran **1.6–4.0× slower** than direct BF16 NAX (`0.020 → 0.039 ms/layer` at 131K 6-row, `0.017 → 0.027 ms` at 64K 6-row, `0.529 → 2.086 ms` at 131K 512-row) because M5 Max NAX reads BF16 directly from SLC without TG unpacking. E4M3's 3-bit mantissa also reduced top-512 block overlap to `97.0%–98.4%` (`corr 0.9995`), causing greedy output divergence (`3/128` at 60K, `1/128` at 116K; both still recovered the needle) and `4.7%–8.1%` slower prefill (`13.16 → 13.78 s` at 60K, `31.10 → 33.61 s` at 116K). Dropped; keep BF16 `bank` on M5 Max.
- **Tried and dropped — 2-pass `select_blocks` with 11-bit (`v >> 20`) histogram and in-TG tie resolution.** Verified 100% bit-exact across 10 adversarial cases (`513..32,800` blocks, exact bin boundaries, intra-bin ties, massive-tie radix fallback, all-zeros) on `256`/`512`/`1024` threads. With a 45-barrier bitonic sort (`15.5 KiB` TG memory), it ran `1.18–1.31×` faster at 131K (`0.044 → 0.037 ms/layer` at 6-row, `0.586 → 0.448 ms` at 512-row) and `0.95–0.99×` at 64K 1–8 rows. Replacing the bitonic sort with a 3-barrier bitset scatter reached `1.63×` at 131K 6-row (`0.051 → 0.032 ms`) and `1.26×` at 64K 8-row, but regressed 2,048-row prefill (`1.790 → 2.488 ms` at 131K, `1.380 → 1.903 ms` at 64K) due to scattered `selected[at++]` writes and lower TG occupancy (`15.5 KiB` vs `1.1 KiB`). Reverted to `main`'s 1.1 KiB `select_row` (the whole kernel is `< 0.3%` of 131K decode and `< 0.02%` of prefill).

## December 23, 2026: contexts past 131,200 positions

Every family stopped at 131,200 positions, although many models allow 262,144 or more. Each family now has its own limit. Nemotron-H and Qwen3.5 run to 262,144.

[`tests/long_context_test.py`](../tests/long_context_test.py) hides codes in this repository's docs and source. One conversation answers at about 140,000 IDs and again at about 262,100, asking each time for a code near the start and one past 131,200. mlx-lm then scores Quench's reply (24 IDs) on the same prompt. The runs used greedy decoding without drafts, BF16 KV, 2,048-row chunks and a capacity of 262,144, on a 48 GiB M5 Max, one run each.

| Model | Prompt IDs | Codes found | Same first choice as mlx-lm | Mean KL | Whole prompt | mlx-lm's |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lightning 30B-A3B | 8,148 | 2 of 2 | 24 of 24 | 0.0011 | 1.9 s | 7.3 s |
| | 139,999 | 2 of 2 | 24 of 24 | 0.0012 | 73.7 s | 81.2 s |
| | 262,092 | 2 of 2 | not run | | 234.7 s | |
| Qwen3.5 0.8B | 8,156 | 2 of 2 | 23 of 24 | 0.0091 | 0.6 s | 0.4 s |
| | 139,945 | 0 of 2 | 24 of 24 | 0.0005 | 26.1 s | 23.2 s |
| | 262,106 | 0 of 2 | 24 of 24 | 0.0003 | 81.6 s | 78.5 s |
| Qwen3.5 4B | 8,156 | 2 of 2 | 24 of 24 | 0.0002 | 3.0 s | 1.9 s |
| | 139,945 | 2 of 2 | 24 of 24 | 0.0035 | 96.1 s | 81.8 s |
| | 262,119 | 2 of 2 | 24 of 24 | 0.0005 | 272.3 s | 235.6 s |
| Gemma 4 26B-A4B | 8,190 | 2 of 2 | not run | | 2.3 s | |
| | 139,936 | 1 of 2 | [see below](#gemma-4s-missed-code) | | 134.4 s | |

The longest prompts continue the conversation before them, so their time adds both parts. Lightning decoded 127, 54 and 40 IDs/s at the three lengths, and the 4B 151, 70 and 46. Lightning ended at thermal level 1, and the 4B and Gemma ran at that level throughout. Lightning's scores past 140,000 IDs have no reference.

Memory at a capacity of 262,144 matched the plan:

| Model | Planned | Metal |
| --- | ---: | ---: |
| Lightning 30B-A3B | 18.567 GiB | 18.564 GiB |
| Qwen3.5 0.8B | 3.574 GiB | 3.571 GiB |
| Qwen3.5 4B | 10.543 GiB | 10.540 GiB |
| Gemma 4 26B-A4B | 19.153 GiB | 19.149 GiB |

- **The 0.8B can't answer at these lengths.** It continues the documents instead, and mlx-lm makes the same choices.
- **Other Qwen3.5 models** (Qwen3.8 27B, Ornith, Dust and Sabi-Noema) run the same engine and were only planned at the new length.
- **Not covered:** NVFP4 KV, copied drafts and reuse from disk at these lengths.
- **A first window** stopped Lightning and Gemma at setup. The driver passed Gemma an option it refuses, and Nemotron-H had no way to return its scores.

### Gemma 4's missed code

Gemma 4 26B-A4B answered `48213, own` at 139,936 IDs: right for the code at position 3,088, wrong for the one at 132,899. **The model makes this mistake, not Quench.** Both engines read the same IDs again in fresh processes, and then a shorter prompt with its second code 6,540 IDs from the end instead of 7,037:

| Prompt IDs | Quench's reply | mlx-lm's reply | Same IDs from the start | Quench's first token | mlx-lm's |
| ---: | --- | --- | ---: | ---: | ---: |
| 139,936 | `48213, own` | `48213, own` | 23 of 24 | 144.5 s | 83.3 s |
| 123,941 | `48213, 90576` | `48213, 90576` | 16 of 24 | 124.3 s | 99.4 s |

Where the second code should start, Quench gave the wrong word 66% and mlx-lm 94% (KL 0.23). On the shorter prompt the right token there got 90% and 56% (KL 0.38). Those are large gaps at the least certain token, and no higher-precision run says which engine is closer. The replies part only after the answer has ended.

Gemma 4 stays at 131,200, because nothing past 140,000 IDs has been checked. Quench read both prompts more slowly than mlx-lm. That is one run each with the Mac already warm for Quench, so it is a lead and not a measurement.

## December 28, 2026: contexts of 1,048,576 positions

Each family had its own limit, between 131,200 and 278,528 positions. A model now runs to the maximum its configuration names, up to 1,048,576. That needed:

- **Positions.** The [word](../src/image_positions.h) that text and image positions share has 20 bits for the position now. An offset past 63 uses a code that no real image can produce otherwise, so images can start anywhere.
- **Operation counts.** Block and key scores go through a buffer of fixed size, in 64 bands per layer for a 2,048-row chunk at the last position. The largest Qwen4 model needs about 8,500 operations for that and had room for 4,096. NemoChonk had room for 2,048.

What ran on a 48 GiB M5 Max:

| Check | Result |
| --- | --- |
| [Kernel tests](../tests/stage_test.py), with block selection and rotation angles up to 1,048,576 | 59 of 59 passed |
| Qwen3.5 attention at positions with and without images, against MLX | 218 checks passed |
| One GPU command of 58 s, where a 2,048-row chunk near the end should take about 11 s on Cascade 3 (an estimate) | Finished, same output |
| Qwen4, NVFP4 KV, 8,155 and 139,948 prompt IDs at a capacity of 1,048,576 | First ID after 2.4 s and 35.4 s |
| Qwen4, about 1,048,500 prompt IDs | **Stopped after about four minutes, with no result** |

The last run used up the Mac's memory. The plan was 30.04 GiB, which fits the 37.4 GiB working set, but open apps held about 14 GiB more. The planner had not counted them. `quench check` and `--capacity max` do now. A complete read at 1,048,576 is [still to do](current-status.md#next), on a Mac with nothing else open or with more memory.

## December 28, 2026: contexts of 278,528 positions

The engine's limit went from 262,144 to 278,528 positions (272 × 1,024), for models that allow more than 262,144. Only Qwen4 uses it so far. It stopped at 131,200 before and needed three changes:

- **Positions.** Text and image positions share a 32-bit word, which had 18 bits for the position. It has [19 now](../src/image_positions.h). An image has at most 512 patches, so the smaller of its row and column offsets fits in 5 bits instead of 7. The Qwen3.5 kernels read the same word.
- **Block selector.** It counted equal scores in 16 bits, and 278,528 positions are 69,632 blocks. It uses 20.
- **Parked conversations.** Their page table ended at 131,072. The number of save points stays at 20, because each one is a copy of the whole rolling state in host memory. Past 163,840 IDs the oldest make room.

[`tests/long_context_test.py`](../tests/long_context_test.py) at a capacity of 278,528, greedy, no drafts, BF16 KV, 2,048-row chunks, 48 GiB M5 Max at thermal level 1, one run each. The prompts past 140,000 IDs continue the conversation before them, so their time adds both parts.

| Model | Prompt IDs | Codes found | Whole prompt | Decode (IDs/s) |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 oQ4 | 8,155 | 2 of 2 | 1.8 s | 108 |
| | 139,948 | 1, then cut short | 48.0 s | 83 |
| | 278,498 | 1, then cut short | 97.7 s | 73 |
| Cascade 3 | 8,156 | 2 of 2 | 2.4 s | 113 |
| | 139,943 | 2 of 2 | 65.2 s | 68 |
| | 278,457 | 1 of 2 | 228.2 s | 42 |

Metal held 27.01 GiB for Qwen4 (26.85 planned) and 18.66 for Cascade 3 (18.66).

- **Qwen4 as the server runs it.** With the r12 DFlash2 draft and NVFP4 KV, a prompt of 271,923 IDs returned its first token after 74.8 s. The conversation was parked for another one and then continued at 274,918 IDs: 271,946 were reused, the first token came after 1.1 s and the reply had the code at position 267,335.
- **Replies were cut short at first.** Both models wrote a sentence instead of two codes, and the test stopped them at 24 IDs. It allows 64 now. Qwen4 was not run again, so its rows show only the first code. The conversation above covers the far one, with a draft and NVFP4 KV.
- **Not covered:** scores against another engine at these lengths, `q8` and `k8v4` KV, MTP and images past 131,200 positions, and prefixes on disk.

### Cascade 3's missed code

At 278,457 IDs `Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` gave the right code for position 4,385 and the wrong one for 271,994: it repeated a code from the start of the prompt. No other engine has read this prompt, so it is open whether the model or Quench is wrong. Nemotron-H stays at 262,144. The farthest code that Lightning found in the [earlier check](#december-23-2026-contexts-past-131200-positions) was halfway through the added text, near 200,000. The test now puts it near the end.

## December 23, 2026: GLM-4.7-Flash on the shared decoder

The third family on the [shared decoder](runtime.md#shared-decoder), and the first there with latent attention and expert layers: `mlx-community/GLM-4.7-Flash-4bit` at `1454cff` on the 48 GiB M5 Max.

**Accuracy.** Against mlx-lm in FP32 on the CPU, with the rule Qwen3 had: a mean KL of at most four times that of mlx-lm in BF16 plus 0.001, and FP32's greedy ID wherever its best two are more than 0.5 apart. All three texts pass.

| Text | IDs | Mean KL, Quench | Mean KL, mlx-lm BF16 | Greedy IDs as FP32 |
| --- | ---: | ---: | ---: | ---: |
| A short chat | 39 | 0.0031 | 0.0046 | 23 of 24 |
| C source | 601 | 0.0019 | 0.0009 | 24 of 24 |
| This repository's guides | 2,700 | 0.0091 | 0.0106 | 21 of 24 |

Both engines are several times further from FP32 than on Qwen3 0.6B. Where two experts nearly tie, rounding decides which one a token gets.

**Speed.** The [4,096-token rename prompt](../benchmarks/glm-2026-12-23.csv), 256 greedy tokens, medians of three fresh processes per setting in alternating order.

| | Tokens/s | First token |
| --- | ---: | ---: |
| mlx-lm | 78.2 | 1.589 s |
| Quench | 113.1 | 2.066 s |
| Quench with copied drafts | 110.5 | 1.950 s |

Decoding is 45% faster than mlx-lm, and the first token 30% later. Both engines got the same IDs, made before the `[gMASK]` fix below, so the prompt starts with three ordinary tokens where that special one belongs. All six Quench runs wrote the same 256 IDs. mlx-lm's reply leaves them at ID 46. Copied drafts don't help here, because the model thinks before it repeats the file: 33 of 101 proposed IDs were right. In a reply that repeats its prompt at once, 129 of 154 were, at 175 tokens/s.

**Why prompts were slower.** This was the reason, and [later that day](#december-23-2026-faster-glm-prompts) the first token came down to 0.97 s. A prompt chunk scored in the latent space, where each head multiplied 576 values per cached row and summed 512. Keys and values unpacked for the chunk have 256 each. A step of one row gains from the shared rows, a chunk of 2,048 doesn't.

**Small models.** `make latent-experts-gpu-test` runs seven random models of one and three layers at 4, 5, 6 and 8 bits, with other numbers of heads and experts. Their median error against FP32 is 0.6 to 0.7 times that of mlx-lm in BF16. Of 14 replies with copied drafts, 13 equal the plain one. The other leaves it at a tie, where the two choices are 0.0015 standard deviations apart.

**Saved conversations.** Three replies with copied drafts, a paused and resumed reply, other conversations in between and drafts up to the last position all equal plain decoding. A follow-up that reuses the earlier conversation, live or parked, leaves the fresh reply at its tenth token. That is rounding:

- **At that token** the reused reply has two words exactly tied at 94.5, where BF16 moves in steps of 0.5. FP32 has them 0.96 apart.
- **Over the whole reply** the mean KL from FP32 is 0.0097 reused and 0.0100 fresh. Eleven other BF16 roundings of the same conversation, made in mlx-lm by moving the input embeddings by up to 1/256, have 0.0098 to 0.0140. None of them flips the word, and the reused reply's KL at that token, 0.078, is above their highest, 0.055.
- **No cached row is wrong.** A mean can't show that: one wrong row adds only 0.003. So the test takes the change that a wrong row makes to FP32's logits and measures how much of it a reply's error holds. With a wrong row added on purpose that is 1.26. For eight such changes near the end of the reused rows it is 0.02 to 0.27 in the reused replies, and 0.01 to 0.27 in the fresh one, which reused nothing.

`tests/decoder_state_test.py judge` failed both replies at first. Its limits came from Qwen3 0.6B, and it judged the token where two replies part by its own KL, although replies part where the error is largest. It now judges whole replies, allows two BF16 steps between the choices and looks for wrong rows as above.

**Prompts.** Sixteen conversations, with and without thinking, system messages, tools and tool results, gave the same IDs as transformers' own rendering of the checkpoint's template. They didn't at first: the tokenizer only looked for special tokens that start with `<`, or with `[` in two families, and split GLM's `[gMASK]` into three ordinary ones. It now takes the first characters from the file.

**Memory.** `quench check` plans 17.7 GiB for 32,768 positions. The weights are copied into aligned memory when the model opens.

- **The memory planner needs the matrix formats.** Latent attention and experts only take packed matrices, so the planner fills in 4-bit ones. The width doesn't change the scratch.
- **Enforced calls and `</arg_value>`.** GLM's reader ends an argument at that text even within a JSON string, so the grammar keeps it out of strings, as it does for Muse Glimmer.
- **Gemma 4 26B** groups its tokens by expert with the same kernels under new names. All 487 cases of its kernel test pass.
- **The next turn of a conversation** reread its whole prompt on the server at first. GLM's prompt ends in `<|assistant|><think>` and its history has `<|assistant|></think>`, and the server only knew `<|im_start|>` as the start of a reply, where it saves the state for the next turn. It now knows `<|assistant|>` too.
- **Not covered.** Only the 4-bit file has been run. GLM-4.7-Flash's MTP layer isn't in the MLX file.

To repeat it, run `tests/decoder_oracle.py` and `tests/decoder_state_test.py` as their first lines say, and `tools/mlx_lm_compare.py` for the speed.

## December 23, 2026: ideas from three long-context papers

Three XSI papers from December 2026 page, compress or skip parts of the KV cache on NVIDIA cards: [Inkling-2 at 1M tokens on 24 GB](https://usaxsi.com/research/papers/inkling-1m-exact-bf16-rtx3090/) ([code](https://github.com/mattmre/inkling-1m-exact-bf16), Apache-2.0), [Chelated KV](https://usaxsi.com/research/papers/phase-before-precision-chelated-kv-vllm/) and [GhostKV](https://usaxsi.com/research/papers/ghostkv-conformal-paging/). We read them for anything that would make Quench faster. Their figures are the authors' own. Nothing was run here except the memory planner, and no code was taken.

| Idea | What we found | Decision |
| --- | --- | --- |
| Page old KV between GPU memory, RAM and SSD | It buys length, not speed. The paper's Inkling-2 decodes at 198 tokens/s with 128K tokens all in GPU memory, 51 at 256K and 15 at 1M once it pages. `quench check` plans 19.07 GiB for Inkling-2 at 65,536 positions and 21.32 at 131,072, with BF16 KV and DSpark. At that rate 262,144 would take about 26 GiB of the 37.4 GiB a 48 GiB Mac gives the GPU, so it needs no paging. 1M would not fit. | Not built. |
| Score pages of 64 tokens and attend only to the best ones | Qwen4 and NemoChonk already select keys, with indexers trained into the model. Elsewhere the selection is a guess. In the GhostKV paper one threshold moved to other models silently missed 31–37% of the facts it should have fetched, and a Quest-style selector missed all of them. The Inkling-2 paper found all six planted keys up to 1M tokens, but failed its 256K coding task. | Not built. Nemotron-H past 140,000 IDs is the one place it might pay (below). |
| KV at 2.69 bits (E8 lattice) | It is faster only when many users overfill GPU memory. With room to spare (32 requests of 4,096 tokens), an ordinary FP8 cache was 2.9 times as fast (908 against 319 tokens/s). Here, smaller KV has not sped up decoding: INT4 took 10–23% longer on [Glimmer](muse-glimmer.md#sustained-verification-and-attention) and NVFP4 changed nothing on [Qwen3.5](#december-20-2026-qwen35-nvfp4-kv-and-decode-after-many-row-prefill). | Not built. |
| Subtract the mean key before quantizing | It rescues FP8 KV on Qwen2.5, which Quench does not run. The paper finds it unnecessary on Qwen4, where simulated NVFP4 KV has an attention KL of 0.0005. | Nothing to gain on Qwen4. |
| Send only the tool schemas a request needs | The paper reaches the first token in 206 ms, against 943 ms when the model searches for its tools first. Tool definitions were 2,013 to 3,685 tokens in our recorded prompts ([OpenCode](server-api.md#experimental-opencode-tool-descriptions), [Glimmer](muse-glimmer-performance.md#first-request-and-reuse-across-projects)), and prefix reuse reads them once per conversation. | Not built. A client with far more tools could choose them itself. |
| Swap old file and tool output for small summaries, and reload it on demand | It saves memory across many sessions. Pausing a hybrid model (Qwen3.5 2B) this way kept only 88.5% of its next tokens. | Outside Quench's single-user target. |

**Nemotron-H at long context.** Lightning decoded [127, 54 and 40 IDs/s](#december-23-2026-contexts-past-131200-positions) at 8,148, 139,999 and 262,092 IDs, which is 7.9, 18.5 and 25.0 ms a token. If attention causes the rise, reading fewer keys could help there. Two things speak against assuming so. The Mac was warm by the end. And its six attention layers hold 6 KiB of BF16 KV per position, so a token at 262,092 reads about 1.6 GB, which takes roughly 3 ms at 500 GB/s and not 17. Profile a step first.

**A claim to ignore until there is code.** The [post](https://x.com/tactical_nook/status/2135265493003153598) that led here is [said to show](https://x.com/Blackwellboy/status/2135743479615467818) 4.19M tokens on Qwen2.5 1.5B with the KV cut 16,384 times, from 112 GB to 7 MB, without loss. We found no code or paper. That model's BF16 KV takes 28,672 bytes a token, so 7 MB is the ordinary cache of about 256 tokens.

## December 29, 2026: old KV blocks and 3-bit KV on Llama 3.1 8B

**Not built.** [coherence-llm](https://github.com/project-89/coherence-llm) (Apache-2.0, read at `ffbe768`) keeps the first tokens and a recent window, packs older KV at 3 bits and reads only a few old blocks per step. The [papers above](#december-23-2026-ideas-from-three-long-context-papers) had already spoken against both ideas. This is the first time we measured them. On this Mac, choosing blocks lost answers, and 3-bit KV lost none but changed the scores much more than `k8v4`.

[`block_selection_trial.py`](../tools/block_selection_trial.py) simulates both in mlx-lm by masking keys and rounding values, so it has no speeds. Meta-Llama-3.1-8B-Instruct-4bit read this repository's docs with planted facts, using exact attention. Each method then read the same question and reply from that cache. We asked nine questions at 32,768 IDs and 13 at 65,536. Exact attention got 18 of the 22 right, and "lost" counts those a method then got wrong. KL is the mean over the exact reply. ([Data](../benchmarks/kv-block-selection-2026-12-29.csv))

| Old KV that each step reads | Lost of 18 | KL at 32,768 | KL at 65,536 | KL on prose, 65,536 |
| --- | ---: | ---: | ---: | ---: |
| All, `k8v4` | 0 | 0.00115 | 0.00184 | 0.00029 |
| All, 3 bits (KIVI) | 0 | 0.01348 | 0.04616 | 0.00975 |
| 48 blocks, their picker | 2 | 0.07946 | 0.39977 | 0.02934 |
| 48 blocks, their picker, 3 bits | 3 | 0.16094 | 0.39571 | 0.03829 |
| 16 blocks, their picker | 10 | 0.39078 | 0.79404 | 0.11215 |
| 8 blocks, their picker | 11 | 0.54943 | 1.32249 | 0.18537 |
| 48 random blocks | 18 | 3.18683 | 3.20198 | 1.00521 |
| None | 18 | 3.32245 | 3.36590 | 1.81011 |

- **Wrong answers look right.** At 48 blocks, both answers the picker lost gave another place's code, and neither said that something was missing.
- **3-bit KV.** By its format it takes about 3.6 bits a value with its scales, against 6.75 for `k8v4`. It kept every answer, but its KL was 12 to 33 times as high. It could be worth another look where memory, not speed, limits the context.
- **The test favours the methods.** A real engine would also read the document with them, not only the question.
- **Not covered.** Their renumbered positions, block choices shared between heads, first two layers kept whole and automatic block count (at most 48). How well an ideal choice of blocks would do is also open: our first attempt let later tokens affect the choice, so we left its numbers out. The script is fixed but was not run again on the GPU. One model, one document and 22 questions, so small differences in lost answers mean little. The question that lists every place counts codes only, and exact attention put some beside the wrong place.

With every block chosen, the masked path matched exact attention on every score. The first GPU run took 371 s and peaked at 23.4 GiB. It had built the picker's index from the 3-bit keys, so the four rows with that picker come from a second run, whose 46 exact and `k8v4` results matched the first.

## December 23, 2026: faster GLM prompts

A long prompt chunk of [latent attention](runtime.md#shared-decoder) now computes keys and values for every head and attends with those. The cache is the same, and so are steps of one row and chunks under 192 rows.

**Why.** Scoring in the latent space costs a head 1,088 products per cached row for every row of the chunk. With keys and values it costs 512, after 229,376 to make them, which a chunk of 2,048 rows shares. They also fit Qwen3.5's prompt attention, which by earlier timings does about three times as many products a second as the latent kernel.

**Speed.** GLM-4.7-Flash 4-bit on the 48 GiB M5 Max, fresh processes in alternating order ([data](../benchmarks/glm-prompts-2026-12-23.csv)).

| Prompt | Chunk | Runs | First token before | After | mlx-lm |
| ---: | ---: | --- | ---: | ---: | ---: |
| 4,096 | 2,048 | Median of 3 | 1.876 s | **0.967 s** | 1.563 s |
| 16,000 | 2,048 | One pair | 23.6 s | **6.8 s** | |
| 1,024 | 1,024 | Mean of 2 | 0.234 s | 0.200 s | |
| 4,096 | 256 | Mean of 2 | 2.89 s | 2.31 s | |
| 4,096 | 192 | Mean of 2 | 2.30 s | 2.03 s | |
| 4,096 | 128 | Mean of 2 | 3.12 s | 3.39 s | |

Times this long vary: in the window before, 16,000 IDs took 28.2 s on `main` and 10.4 and 11.6 s after the change. Decoding is unchanged: 113 IDs/s, and 110 before. Chunks of 128 rows didn't gain, so the change starts at 192. The first version started at 128.

**Accuracy.** The rule and texts of the [first comparison](#december-23-2026-glm-47-flash-on-the-shared-decoder) pass.

| Text | IDs | Mean KL, Quench | Mean KL, mlx-lm BF16 | Greedy IDs as FP32 |
| --- | ---: | ---: | ---: | ---: |
| A short chat | 39 | 0.0031 | 0.0046 | 23 of 24 |
| C source | 601 | 0.0015 | 0.0009 | 24 of 24 |
| This repository's guides | 2,700 | 0.0094 | 0.0106 | 19 of 24 |

- **One changed token.** After the 1,024-ID prompt the second token differs from before. FP32 has the two 0.40 apart, a near tie by the same rule.
- **Heads in turns.** Two random models with 12 heads read 18,000 rows in chunks of 1,024, where not every head fits, and in chunks of 100. The logits are 0.006 apart, less than the 0.009 that either is from FP32 on shorter prompts.
- **Saved conversations.** Drafts, pauses and the end of the context equal plain decoding. Both reused replies leave the fresh one at its tenth token, as before, and pass `tests/decoder_state_test.py judge`.

**Memory.** `quench check` plans 0.09 GiB more at 32,768 positions, 0.15 at 65,536 and 0.40 at 131,072. All keys and values at once would take 2.5 GiB there.

**A test limit that was wrong.** `make latent-experts-gpu-test` compared the token where a copied-draft reply leaves the plain one with FP32, and allowed 0.05 standard deviations. New random prompts failed that, by 0.07 and 0.52. They have 72 rows, where the operations and compiled kernels are those from before this change. mlx-lm in BF16 parts from itself on such prompts by up to 1.26 when it reads the same IDs in one pass and in steps, because rounding can send a row to another expert. Without experts it stays within 0.043.

So the limit now holds only for the model without experts. With them, at most 10% of a reply's IDs may be further off than 0.05. mlx-lm's own replies have up to 6.5%. As a control, one expert's output was removed: all 16 replies of the models with 16 experts then failed, but only 2 of 8 with 48 experts, so the rule doesn't see a small fault there. Quench's own replies pass the changed rule, with at most 2.0%.

To repeat the timing, run `tools/mlx_lm_compare.py` with `--build main=DIR` for a build from before the change.

## December 23, 2026: copied weights and the file cache

**Kept.** Weights that Quench copies are now read past macOS's file cache ([how, and the tests that guard it](memory-planning.md#copied-weights-stay-out-of-the-file-cache)). [MLX PR 5098](https://github.com/ml-explore/mlx/pull/5098) described the problem in MLX's loader. Quench's engine doesn't use that loader, but its own had the same one. It never made an answer wrong, but for a while a model took up to twice its size. On the live server, loading GLM-4.7-Flash left 7.9 GiB of its file cached next to the 15.7 GiB copy.

Each model below started with nothing cached, loaded and wrote 32 tokens (M5 Max, 48 GB, server stopped, one run each). "Cached" is what macOS then held of its files. The replies are the same on both builds.

| Model | Copied weights | Cached before | Cached after | Load before | Load after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama 3.2 1B | 0.65 GiB | 0.65 GiB | 0 | 0.18 s | 0.18 s |
| DeepSeek-R1 8B | 4.29 GiB | 4.29 GiB | 0 | 0.73 s | 0.46 s |
| Ornith 1.5 9B | 4.69 GiB | 4.69 GiB | 0 | 0.81 s | 0.49 s |
| Qwen3.8 27B | 14.10 GiB | 11.49 GiB | 0 | 3.84 s | 1.41 s |
| GLM-4.7-Flash | 15.70 GiB | 10.69 GiB | 0 | 3.82 s | 1.51 s |
| Gemma 4 E2B | 1.12 GiB | 2.62 GiB | 1.31 GiB | 0.72 s | 0.55 s |
| Gemma 4 E4B | 4.01 GiB | 5.48 GiB | 1.48 GiB | 0.99 s | 0.86 s |
| Gemma 4 12B | 5.11 GiB | 6.26 GiB | 1.13 GiB | 1.07 s | 0.80 s |
| Gemma 4 26B | 12.21 GiB | 11.00 GiB | 1.03 GiB | 3.70 s | 1.46 s |

What stays cached for Gemma is weights the GPU reads in place. Muse Glimmer, LFM3-VL and Nemotron-H copy next to nothing and pass the same test. The live Qwen4 copies 0.08 of 19.6 GiB.

Load times vary: a second pair gave GLM 3.00 s before and 3.47 s after, and Qwen3.8 3.77 and 1.37 s. That GLM load followed Nemotron-H, whose pages were still cached ([next section](#december-23-2026-pin-new-buffers-before-reading-into-them)). Loading a model again soon after no longer finds it in the cache.

**How it reads.** One 663 MiB file, starting uncached, with other work running:

| Read | Still cached | Speed |
| --- | ---: | ---: |
| Plain | 663 MiB | 12.6 GB/s |
| `F_NOCACHE`, tensors of 19.5 MiB at their own offsets | 628 MiB | 10.6 GB/s |
| `F_NOCACHE`, whole pages, one thread | 0 | 8.0 GB/s |
| The same with four threads, 8 MiB each | 0 | 12.1 GB/s |
| The same with eight threads | 0 | 12.3 GB/s |

MLX reads past the cache only when a file takes at least half of the free memory. Quench always does. The result then doesn't depend on what else is running, and a test can check it.

**FLUX and LTX** load through MLX, whose release with that fix isn't out yet. Quench drops the file from the cache once MLX holds its own copy: after an image, FLUX had 4.71 GiB cached before and 0 now, and the image is the same to the byte. The LTX change is built but not run, since the model isn't on this Mac.

**Not run on a model:** ACE-Music and NemoChonk's MXFP4 file, which use the same reader. ONNX Runtime opens the small Supertonic and Qwen3-ASR files itself, and that is unchanged.

## December 23, 2026: sockets on macOS

Two plain approaches failed in the server's tests, so `src/server_http.c` and `src/server_main.c` avoid them.

- **Holding the port while a model loads.** A socket that is bound but not listening leaves its clients without an answer: a connection opened then was not refused, and succeeded once the server listened. The server now checks the port, lets it go and takes it again when everything is open. Two servers started within one loading time can still both load, and the second then stops.
- **`MSG_DONTWAIT` for writes.** `send()` still waited on a full socket. The server sets `O_NONBLOCK` once a request holds the engine.

## December 23, 2026: pin new buffers before reading into them

**Kept.** Reading past the file cache left one problem. While the live server switched from Qwen4 to GLM-4.7-Flash, the memory held by macOS's compressor still rose by 12 GiB, as much as before. The cause was the model that had just closed: about 25 GiB of Qwen4's files stayed cached. GLM's new buffers weren't pinned until the GPU first used them, so macOS compressed those, kept Qwen4's pages, and unpacked the buffers again a second later.

The binders now pin a file's buffers before they read into them (`stage_pin_buffers`). Each load below follows one of Qwen4, with 21 to 24 GiB of files cached. Two runs each on an M5 Max with 48 GB, in opposite order, with the same 32 output IDs every time.

| Model | Copied | Load before | Pinned with Metal | Pinned with `mlock` | Compressor grew before | With Metal | With `mlock` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM-4.7-Flash | 15.7 GiB | 3.61, 4.38 s | **1.89, 1.86 s** | 2.08, 2.20 s | 9.2, 12.4 GiB | 1.5, 0.5 GiB | 0.8, 0.0 GiB |
| Qwen3.8 27B | 14.1 GiB | 4.02, 4.11 s | **1.60, 1.53 s** | 1.90, 1.87 s | 12.3, 12.2 GiB | 0.3, 0.4 GiB | 0.5, 0.7 GiB |
| Gemma 4 26B | 12.2 GiB | 3.70, 4.01 s | **1.58, 1.74 s** | 1.80, 1.80 s | 10.1, 10.0 GiB | 0.2, 0.2 GiB | 0.4, 0.3 GiB |

Metal's residency set was faster than `mlock` each time, and the engine needs it anyway. ACE-Music's loaders read one tensor at a time and don't pin first.

## December 23, 2026: damaged input for the parsers

**Kept.** `make sanitize-test` builds the parsers of other people's bytes with AddressSanitizer and UBSan, runs their tests, and gives them damaged safetensors headers, GGUF files, chat templates and JSON schemas ([`tests/parser_mutation_test.c`](../tests/parser_mutation_test.c)). 7,000 cases for each of the four parsers found no memory error, no undefined behaviour and no case over 20 s. `make portable-test` runs 500 of each, about 8 s on an M5 Max.

Two kinds of schema kept the connection's thread busy, on an M5 Max:

| Schema | Before | After |
| --- | --- | --- |
| `pattern` of repeats that add nothing, nested three deep | stopped after 60 s | accepted |
| Tool argument with an `anyOf` of references to itself, a limited integer and a string | 38 s for two of them with three references each, compiled twice. Each further reference multiplies that | refused |

The whole test, with these and 5,800 other checks, now takes 0.6 s.

A repeat now stops once a copy of its body adds nothing. Two totals limit the rest: 8 steps for each of the 1,048,576 places a grammar may have, and 16 Mi characters of `$ref` when a string is told apart from other types.

**Follow-up.** Before [indexing the compiler](#compiling-large-json-schemas), time grew with the square of the input size on these cases. One `anyOf` with 20,000, 40,000 and 80,000 empty schemas took 0.06, 0.21 and 0.79 s. A `oneOf` of 100, 200 and 300 objects, each with as many `enum` values, took 0.21, 3.2 and 16 s.

## December 23, 2026: shared projection and cache experiments

The [four-round medians](../benchmarks/shared-2026-12-23.csv) compare against
[191f3e2](https://github.com/DeeStiz/quench/commit/191f3e2a6427c66c279f6147aad57b8e4195f4b8)
on the 48 GiB M5 Max, macOS 27.3, Xcode 27.3. Each launch uses a fresh native
generator, one greedy request, BF16 KV and prompt arithmetic, 1,024-row chunks,
and 8-gram copies except the 1-gram stress test called mixed. Code asks for a
table parser, copy repeats the input, and long extends the code input to 8,192
IDs with repeated records. The four orders are forward, reverse, shuffled and
reverse shuffled. Compare **within** a trial. Each trial starts from the original
binary and library. Candidate code changes between trials.

- **trials**, 128 output IDs. Sweep projection threadgroup width, terminal
  inverse RMS reuse, copy feedback and, on Llama, the 27.3 linear layout.
  Qwen3 writing proposed no copies and copying accepted all 105, so these
  two tasks did not exercise the new backoff decision.
- **fusion**, 128 IDs. Add one dispatch that rotates keys and writes both KV
  caches, including on partial verification blocks. On Qwen3, decode went from
  460.6 to 465.4 IDs/s with fusion alone and 468.8 with shared inverse RMS
  too. Copy went from 1,394.6 to 1,398.0 and 1,422.6. On Llama the same three
  code rates were 496.1, 496.7 and 501.5. Wider groups did not win consistently.
- **confirm**, 256 IDs. Check automatic selection and add Gemma 4 E2B as a
  control. Backing off after two blocks with fewer than two hits cut Llama's
  mixed proposals from 342 to 289 but also cut accepted copies from 29 to 18.
  Decode fell from 437.0 to 431.7 IDs/s. Keep it experimental.
  The 27.3 layout computes 32 query rows per SIMD group using FP32 online
  softmax. All four synthetic outputs matched byte for byte including tails
  and cached prefixes. On the long Llama task it took 802 ms to first ID
  versus 517 ms for the same pair with ordinary attention. Leave it opt-in.
- **isolate**, 256 IDs, Gemma first. Gemma had slowed down on all four code
  pairs during confirm even though it did not select fusion. Compile the
  inverse-consuming 4-bit head separately so ordinary projections have no
  runtime test. Use this final trial to assess the shipping paths. Thermal
  state and variability limit conclusions, particularly on the control.

The numeric variant digits are SIMD groups per projection threadgroup,
shared inverse RMS, two-hit copy feedback, 27.3 attention and fused KV,
in that order. A missing final digit means no fusion. `auto` uses the
engine defaults and `backoff` changes just the copy feedback. Rates are
decode IDs/s, first is seconds to first ID inside the engine, total is the
median of first plus decode per launch. Setup, HTTP and tokenization are
outside those clocks. Wins count smaller totals than base in the same round.
The CSV also reports the slowest and fastest decode rates, peak thermal
state and swapout deltas. No wired GPU measurement was available.

In isolate, measure first-ID time plus decode wall time within each pair.
The median relative reduction across 16 pairs was 2.26% on Llama (13 wins),
0.90% on Qwen3 (9 wins) and −0.30% on the Gemma control (7 wins).
Llama's code, mixed and long decode medians rose 3.69%, 3.37% and 2.99%.
The Qwen3 mixed median rose 2.04%, but its other decode medians fell
0.44–0.77%. The Qwen3 result is tentative. Do not extrapolate to other
prompts or Macs. All final runs were warm (thermal state 1). The earlier
nominal-temperature confirm pairs used the older projection shader.
There were no swapouts within measured launches. Across all 584 launches
the complete generated sequences matched their reference in each trial.
The final synthetic tests compared every BF16 output of a 514-column Q4
head for 1, 3 and 8 rows, with and without shared RMS at 2, 4 and 8 SIMD
groups. This checks those shapes and greedy fixtures only.

### Reproduce the shared trials

Build `build/quench-generate` and `build/stages.metallib` at the reference
revision and copy them into the trial worktree as `build/base-generate`
and `build/base.metallib`. Build `build/chat_cli build/quench-generate
build/stage_device.dylib build/stages.metallib build/metal273/stages.metallib`
with the 27.3 SDK. Set `QUENCH_TRIAL=isolate` for both preparation and
execution. Run `python3.15 tools/shared_trials.py --prepare` before
reserving the GPU. With consumers paused and requests drained, use
`quench-build benchmark --consumers-paused -- sh tests/qwen35_gpu_guard.sh python3.15 tools/shared_trials.py build/isolate.jsonl`.
Verify service health on return. Use `python3.15 tools/shared_results.py
--summary build/isolate.jsonl` or omit `--summary` for individual runs.
The raw export includes the hashes of checkpoint metadata, input and output,
Metal allocation and process footprint. The earlier sweeps use an unset
`QUENCH_TRIAL`, `fusion` or `confirm` and can be repeated on the current code.
They will include the subsequent shader fixes.

`QUENCH_GRAPH_SHAPES=1` records the kernel, group grid, threadgroup width
and count when saving a graph. It omits parameters and buffers. Counts describe
one saved variant, not its replay frequency. Use a separate run for tracing.
Set `QUENCH_PROJECT_SIMDS` to 2, 4 or 8 before launch to compare shared step
projections. `QUENCH_HEAD_RMS=1` enables reuse at eligible 4-bit step heads,
`QUENCH_FUSE_KV=1` combines non-latent decoder cache writes and key rotation,
and 0 disables each. Only the two measured 4-bit dense shapes select the pair
automatically on M5 Max running 27.3. `QUENCH_COPY_COST=2` changes the miss
threshold for seven proposed copies. Use `--metallib build/metal273/stages.metallib`
only on macOS 27.3 or later. None of these controls converts weights or changes
the stored precision.

## December 23, 2026 — Qwen4 routed experts on M5 Max

Keep the original dispatches. Tiling gate/up looked promising in the first
comparison, but the isolated kernel's result depended on launch order.

At `4a778159492e`, `QUENCH_GRAPH_SHAPES=1` showed 40 calls each to
`moe_routed_glu` and `moe_routed_down_combine` per verification graph.
Across 70 passes on the three prompts, `QUENCH_TRACE_VERIFY=1` attributed
237.7 ms (22.85%) to gate/up and 117.2 ms (11.27%) to down/combine.
These are shares of stamped verification intervals. Tracing changes
submission timing, so all throughput measurements below used fresh,
untraced processes.

The 48 GiB M5 Max ran macOS 27.3. We used
`Qwen4-35B-A3B-abliterated-oQ4-mtp` (weight index SHA-256 prefix
`39da622cc8b0`) with `Qwen4-35B-A3B-DFlash2-r12` (config `62812584d0cb`),
greedy BF16 KV, 2,048-ID chunks, eight verification rows maximum,
`--no-autotune --bulk-copy --copy-drafts 8`. The built-in
`tools/adapter_bench.py` code, reasoning and copy inputs had 38, 42 and
3,620 IDs. Production was stopped. Each pair compares IDs/s after the
first ID, excluding load and prompt processing.

We varied SIMD groups per threadgroup and split columns into tiles so
successive rows could reuse expert weights. Each SIMD group retained
its dot product and reduction order. An initial indexing error produced
nonfinite logits. We discarded that run and used the same flattened
row and expert slot for reads and writes. A 128-ID sweep of 12 layouts
on code and reasoning selected the lowest summed stamped time for
each kernel. Gate/up used 8 tiles of 64 columns and 64 threads per
group. Down/combine used 16 tiles of 128 columns and 128 threads.
The original used 128 threads and one tile for each.

Median paired throughput changes over six rounds per cell follow.
The first three rows used a common experimental shader library with
independent grid controls versus the original binary and library.
The last two rows used a separate gate/up entry point for 2–8 rows,
restoring the original down/combine code. We alternated launch order.

| Change | Output IDs | Code | Reasoning | Copy |
| --- | ---: | ---: | ---: | ---: |
| Gate/up | 256 | +2.67% | +0.08% | +0.85% |
| Down/combine | 256 | +3.34% | −1.66% | +0.69% |
| Both | 256 | +1.47% | −0.43% | −0.10% |
| Isolated gate/up | 256 | +0.55% | +0.12% | −0.36% |
| Isolated gate/up | 512 | +2.69% | +0.91% | +5.57% |

All timed outputs matched the complete baseline ID sequences. In the
isolated comparison all 36 pairs also matched draft counters. The tiled
build won 20/36, with total decode wall time falling from 37.212 to
36.985 s and total time to first ID rising from 11.158 to 11.225 s.
With baseline first it won 8/18 (median −0.39%), with tiled first 12/18
(+1.04%). Thermal state moved from nominal to fair, swap usage ranged
from 2,716.5 to 2,740.5 MiB across the two comparisons, and peak Metal
allocation reached 22.94 GB. The longer outputs ran later in the window.
This does not establish a reliable gain or a length threshold.

## December 23, 2026 — Neural Engine projections for Qwen4 and DFlash2

Keep Metal for these decode shapes. [ane-native PR 26](https://github.com/paoloanzn/ane-native/pull/26)
exposes a working accumulator setting on this M5 Max. Even with resident
weights and fused graphs, evaluation alone exceeded the time available
in the Metal graph.

We captured BF16 inputs and Metal results at `c4fc00c3b02c` on a 48 GiB
M5 Max running macOS 27.3 with production stopped. The oQ4-mtp target,
DFlash2 r12, code prompt and decode settings match the preceding routed
expert trial. We used the code and reasoning inputs from
`tools/adapter_bench.py` (38 and 42 IDs), 128 greedy output IDs each,
and sampled the first occurrence at each observed width. Code used the
first draft and target layers. Reasoning used the third draft and
twentieth target layers. Both capture and separate timestamp runs
reproduced every baseline ID. ANE results were compared offline and
never fed back into generation.

**Eight-row median latency in microseconds.** Metal uses precise device
intervals in the live decode graph across all layers (165 and 140 draft
blocks at layer granularity). ANE uses the captured layer with 20
fractional bits, including host BF16 to FP16 packing, input writes,
synchronous evaluation, readback and conversion to BF16. The table
excludes graph construction, compilation, loading and any additional
Metal-to-host synchronization. ANE had three warmups then 51 timed calls
for code and 31 for reasoning.

| Work | Code Metal | Code ANE | Reasoning Metal | Reasoning ANE |
| --- | ---: | ---: | ---: | ---: |
| Draft Q/K/V together | 23.42 | 161.29 | 23.48 | 154.79 |
| Draft gate/up, SiLU, multiply and down | 155.54 | 576.21 | 155.12 | 576.42 |
| Shared expert including output gate | 23.00 | 138.83 | 22.88 | 119.25 |

The shared Metal intervals also include routing and shared gate projection.
ANE takes that gate as an input. Even allowing the ANE to start at the
router and run through routed GLU gives just 102.35 and 105.52 µs before
the fused routed down/combine dispatch needs the shared result. This
is a timing estimate, not a concurrent execution test.

The SDK at `01e78b467767` used constant FP16 weights. We expanded the
shared expert's Q8 group-128 weights once. We stacked Q/K/V into one
2,560-wide projection and split the 6,144-wide draft MLP into two
3,072-wide branches, summing the down projections inside the graph.
Four more code runs of 101 evaluations each gave 161.29, 582.44 and
130.79 µs at 20 bits. Median evaluation alone took 155.52, 576.44 and
124.44 µs respectively. No transfer optimization closes that gap by itself.

**Precision.** The compiler default and each setting from 4 through 31
ran on 59 captured cases (individual and fused projections, including
shared widths 1–8 for code and 2–8 for reasoning). A synthetic dot of
64 products of 2⁻²⁰ gave zero at default and 2⁻¹⁴ at 20 bits. A sum of
one overflowed at 31. All captured outputs were finite at default and
20 bits. At 23 bits the code sweep had 12 nonfinite elements, counting
standalone and fused results separately. At 24 bits the two sweeps had
276. At 20 bits the fused draft MLP's relative L2 error was 0.616% and
0.442%. The fused shared expert reached 2.887% on eight-row reasoning.
Errors include weight and activation conversion and different reduction
and rounding behavior. These results do not establish ANE token parity
or cover long prefill, other chips or different compiler backends.

## December 23, 2026 — Qwen4 Yukon experiments on M5 Max

Keep the current defaults. We adapted four ideas from
[MLXFast Yukon](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine/tree/d81696c17187e632e53166d27ad1754145d198bb)
to the Quench graph at `0a9376533b02`. We measured Quench against its
own unchanged executable and Metal library on a 48 GiB M5 Max with
production offline. These results apply to our implementations.

The target was `Qwen4-35B-A3B-abliterated-oQ4-mtp` (index SHA-256 prefix
`39da622cc8b0`), with either its embedded MTP head or
`Qwen4-35B-A3B-DFlash2-r12` (config `62812584d0cb`). We used greedy BF16
KV, 2,048-ID chunks, autotuning off and the code, reasoning and copy inputs
from `tools/adapter_bench.py`. DFlash2 used eight verification rows,
eight-token copy matching and bulk copy. MTP used batched verification
with a 32,768-ID draft vocabulary and copy matching at depth two only.

Each round launched fresh processes in the reverse order of the previous
round. Percentages are medians of per-round changes against the same
prompt, depth and draft engine. Decode rate excludes the first ID, prompt
processing and load. Request time adds first-ID latency to decode time.
The first sweep included cold setup. Thermal readings ranged from 0 to 1
and swap used stayed at 2,572.50 MiB. Compare within rounds only.

### A. Routed experts

Eight SIMD groups computed one rank each for two channels. A threadgroup
barrier preceded the original ordered BF16 reduction and shared add.
We crossed this with masked Q4 arithmetic in gate/up and interleaved
down scales and biases in all seven combinations on code and reasoning.
Packing cost another 640 MiB for 40 layers and hurt process time.
In four further 128-ID rounds, folding shared Q8 down into the routed
dispatch where the original used vector math cost 2.7% on code and
1.8% on reasoning. With parallel ranks it cost 5.4% and 1.5%.
The matrix shared-down path remained intact.
Six 256-ID DFlash2 pairs per input put parallel ranks alone at +0.09%
on code (three wins) and +0.32% on reasoning (four wins). These are
too small to call a repeatable improvement.

### B. Reordered matrix accumulation

For 128-row blocks we accumulated alternate 64-wide K slices separately.
An extra matrix product accumulated absolute products. For Q8 we tested
whether both ends of an error interval rounded to the same BF16 value.
The experimental half-width was `(K + 4) × 2^-22 × sumAbs + 1e-30`.
For Q4 we tested whether the absolute sum fit below 2^23 units at
the smallest BF16 product quantum in the fragment. Either test sent
a whole 16×64 SIMD group back to the original accumulation order on
any uncertainty. These are conservative screening experiments, without
a general proof for Metal matrix arithmetic.

In a separate 384-ID copy trace, 132,677,047 of 141,557,760 Q8 values
and all 315,129,856 Q4 values triggered repair. Every group recomputed.
In two untraced rounds Q8 cost 40.0% in decode rate, Q4 cost 29.2%
and both cost 48.9%. Adding parallel ranks and the final prompt trim
still cost 47.4%. A finer repair unit alone would leave most work intact.

### C. Prompt processing

The original already holds gate/up accumulators in registers. We tested
three-slice weight lookahead, buffering the next activation tile in
registers and keeping just the final 64 rows of the last prompt MoE
for DFlash2. The trim follows KV updates and tap capture. It discards
earlier expert outputs and requires separate prefix reuse validation.
On the 3,620-ID copy input we tested all seven combinations with
384 generated IDs. The trim alone led the two-round screen with 7.3%
less time to first ID, versus 3.2% less with all three.
In four further rounds the trim saved 1.1% to first ID and added
1.4% to request time. Paired with parallel ranks it gained 2.9%
in decode but added 1.0% to request time. The trim runs only during
prefill, so treat movement in decode as a warning about noise.

### D. Embedded MTP

We tried retaining the last target residual, adding half the difference
between the head and target mixer outputs to each residual stream,
shrinking the draft vocabulary by 8,192 IDs per depth and disabling
host overlap. We paired the vocabulary change with each alternative.
The target verifier retained its full vocabulary.

In four 128-ID depth-three rounds the correction raised accepted drafts
from 76 to 81 on code and lowered them from 78 to 76 on reasoning.
Accepted drafts per decode second moved from 107.6 to 132.6 and
106.8 to 98.5 respectively. Decode rate changed by +13.0% and −2.5%.
With parallel ranks the changes were +15.5% and −4.7%.
At depth two the same correction gained 3.3% on code and 2.0% on
reasoning. Adding parallel ranks raised those gains to 4.9% and 3.2%,
winning seven of eight pairs. Shrinking the vocabulary alone changed
decode rate by +0.02% and −1.5%. With the correction it gained 3.8%
and 3.0%.

Extending depth two to 256 IDs gave the following paired decode gains.

| Prompt | Parallel down | Correction | Both | Wins with both | Accepted drafts with correction vs baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | +1.6% | +7.0% | +7.4% | 3/4 | 151 vs 144 |
| Reasoning | +0.4% | +2.4% | +3.6% | 4/4 | 159 vs 156 |
| Copy | +7.9% | +5.5% | +5.8% | 1/2 | 221 vs 221 |

Both changes together saved 6.5% of code request time and 3.3% on
reasoning. Copy reversed with launch order and its reference ranged
from 308 to 377 IDs/s. Prioritize the depth-two correction for broader
testing. Most of the gain survived without changing the target kernels.

### Interactions and correctness

For a full factorial test we inserted 90 newline IDs before the code
question so that exactly 128 prompt rows exercised both matrix paths.
A trace confirmed parallel down (A), both screened projections (B),
both prefetch changes (C) and depth-three correction (D) in one request.
The DFlash2-only trim and the embedded draft head cannot run together.
Two rounds covered all 16 combinations. Paired changes in request
time follow, with negative numbers indicating faster requests. The
90 added newlines make this a dispatch test. Use the original inputs
above to judge usefulness on real prompts.

| Options | Neither C nor D | C | D | C and D |
| --- | ---: | ---: | ---: | ---: |
| Neither A nor B | baseline | +3.4% | −3.5% | −3.7% |
| A | −2.3% | +11.0% | −1.7% | −2.5% |
| B | +34.5% | +44.7% | +33.1% | +40.5% |
| A and B | +46.6% | +42.2% | +33.4% | +37.6% |

All 309 candidate runs matched the complete corresponding reference
sequence (56,960 candidate IDs including diagnostics, 377 processes
including references). Separate diagnostic runs compared 224,870,400 BF16
gate/up and combined-output elements across five expert configurations
with zero differing bits. We did not qualify sampled generation, prefix
reuse or arbitrary rollback and continuation. No experimental kernel
or runtime switch ships with this report.

## December 23, 2026: the next turn after a paused reply

A review of [`--preempt`](server.md#pausing-a-running-generation) found two faults in what a resumed reply left behind. Both are fixed and covered by CPU tests of the parking stores.

`tests/turn_resume_reuse_gpu.py` passed on the 48 GiB M5 Max with Qwen3 0.6B, LFM3-VL 2B, Gemma 4 E2B, Ornith 9B (Qwen3.5), Nemotron Cascade-3 30B and Qwen4 oQ3h, on `41f23cb`. Each resumed reply had the uninterrupted reply's IDs, and the next turn reused 727 to 969 positions, all but the reply's last ID. On Qwen4 a parked conversation of 4,732 positions gave the same reply after another one resumed over its pages. LFM3 with a draft or pictures was not run.

- **Parked Qwen4 conversations.** A parked conversation keeps complete pages on the device until something is about to write over them. Resuming a reply wrote over them without copying them first, so another client's parked conversation could come back with the wrong keys and values. The other families copy everything when they park.
- **The client's own next turn.** Qwen4, Qwen3.5, Nemotron-H, Gemma 4, LFM3 and the shared decoder stopped tracking a conversation once it had been paused, so its next turn read the whole prompt again. They now take the IDs from the saved turn. Inkling-2 and Muse Glimmer already did.
- **Ruled out for NemoChonk.** Its next turns start from the state at the end of the prompt, never from decoded rows. The pause drops that state, and the saved turn holds only the later one, so there is nothing to rebuild it from.

## Qwen4 MTP on a wider workload set

The two short prompts in the Yukon experiment missed a problem.
Changing the draft can change the output of the default verifier.
Keep the defaults until a faster path meets the intended parity
contract. These trials used an offline generator and stream driver.
The engine exposes C + P with row verification as an opt-in mode.
Adaptive depth and the individual trial switches remain experimental.

### Setup

At `72e0c6ece6b6` on the 48 GiB M5 Max we tested
`Qwen4-35B-A3B-abliterated-oQ4-mtp` (index SHA-256 prefix
`39da622cc8b0`) with the server unloaded. The three independent changes
were as follows.

- **C** adds half the difference between the head and target mixed
  outputs to each of the four residual streams before the next draft.
  The last prediction skips this work.
- **A** starts at depth two and uses depth three when at least four
  of the last six eligible blocks accepted both initial drafts. Count
  only head blocks with at least two proposals. Skip copy blocks,
  sampling and constraints. Restart the history on entry to generation.
- **P** computes the eight routed down projections in parallel in one
  threadgroup, preserving BF16 rounding and rank order.

Use greedy BF16 KV, 2,048-ID chunks, autotuning off, batched MTP,
32,768 draft IDs and copy gram eight. The baseline uses depth two.
A uses the depth-three configuration with a per-block cap. All
combinations ran in fresh processes, with a seeded permutation per
prompt followed by the reverse order. The first sweep used normal
verification and included an unchanged build, a candidate build
with all changes disabled and fixed depth three. The second used
[`QUENCH_QWEN4_VERIFY=rows`](qwen4.md#checking-seven-or-eight-tokens)
for both the reference and all seven candidates. The default M5 path
uses different arithmetic for seven and eight rows. Changing how many
drafts survive can change which copied spans reach those widths.

The 16 prompts ranged from 53 to 14,688 IDs. They covered the cache
module, terminal capture edit and queue bug in `tools/coding_bench.py`,
a follow-up test with a fixed assistant reply, scheduling, Python
execution tracing, arithmetic, two tool requests with four schemas,
multi-turn SQL teaching, Spanish email, documentation synthesis,
record copying, SQL generation, support writing and JSON extraction.
The coding fixtures came from `73c682adfb0a`. We generated 40–256 IDs
per run even across stop tokens. Tool timing therefore measures a
fixed budget. Streaming checks used stop IDs separately.

### Paired results

Each cell compares with the original engine using the same verifier.
Rates are medians of paired percentage changes after the first token.
Request savings include time to first ID and decode, excluding process
setup. The default column only times pairs with identical complete
outputs. Its subsets differ and cannot rank the candidates fairly.
All 224 strict candidate sequences matched their strict references.

| Changes | Default matches | Default decode on matches | Strict wins | Strict decode | Strict request saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 22/32 | +3.87% | 27/32 | +3.00% | +1.98% |
| A | 26/32 | +0.71% | 9/32 | −1.12% | −0.57% |
| P | 32/32 | +0.19% | 16/32 | +0.07% | +0.13% |
| C + A | 20/32 | +3.68% | 20/32 | +3.06% | +1.55% |
| C + P | 22/32 | +3.86% | 28/32 | +4.08% | +3.36% |
| A + P | 26/32 | +0.36% | 14/32 | −0.68% | −0.30% |
| C + A + P | 20/32 | +2.34% | 24/32 | +2.84% | +2.54% |

The disabled build matched 32/32 and measured −0.44% with normal
verification. Fixed depth three matched 22/32 and measured −4.77%
on matches. Under strict verification A selected depth three in
608 of 1,842 eligible blocks, or 690 of 1,766 with C. The policy
did activate. The extra accepted drafts often failed to repay the
additional head and verification work.

C + P under strict verification gained 8.3% on log lookup, 6.8% on
SQL teaching and 3.1% on queue debugging, but lost 0.7% on both
the Python trace and record copying. C + A matched the default
reference on documentation and JSON where C alone diverged, but
introduced mismatches on other inputs. Two rounds per prompt are
a screen for interactions, with thermal readings of 0 or 1 across
the sweeps. They cannot establish small gains per prompt.

### Streaming and plain decoding

In 16 offline sessions of 25 stream commands, all 32 interruptions
(one greedy and one seeded per session) reproduced the uninterrupted
output of their own configuration. Returning to an interleaved edit
request reused 2,044 IDs every time. Rewriting the prefix reused zero.
The two tool requests stopped after 69 and 99 IDs in the reference.
We checked ID sequences, without executing tools or grading responses.

Strict C + P matched the strict reference on the streaming cases.
With default verification C + P differed on the Spanish email, cache
module, arithmetic and JSON requests. Under both verifiers every A
configuration differed on three of four seeded streams. The driver
opened at depth three for A. Skipping adaptation for sampling left
that depth in place. Keep depth two for seeded requests. A different
sample does not establish worse quality, but fails repeatability.

We generated each prompt again without drafts (`--mtp 0`). Every
strict run matched that plain greedy sequence. The original default
matched plain on eight of the 16 prompts. These are exact ID checks,
not task quality scores. A different output is not proof of an error.

### Final opt-in build

A separate 96-process comparison alternated the untouched binary,
the new build with defaults and the new build with
`QUENCH_QWEN4_VERIFY=rows-mtp`. Each prompt ran in both orders.
The disabled build reproduced the original in 32/32 pairs and its
median decode change was −0.30%. The opt-in matched plain decoding
in 32/32 and the original default in 16/32. In those 16 identical
pairs it won 13, improved decode by 4.50% and saved 3.27% of request
time. Across all 32 pairs, including different texts, it won 23,
improved decode by 3.53% and saved 2.46% of request time. Log lookup
gained 7.7% in decode while the whole-file edit lost 5.7% and record
copying lost 3.0%. Another two 25-command streams compared the final
opt-in against the original with `rows` and matched, including both
interrupted continuations. Production remained offline.

## Direct 8×8 MMA across all `PORTABLE_TILES` shaders and `trim8` padding skip

January 2, 2027 (48 GiB M5 Max, macOS 27.3, `stages-mma.metallib` vs baseline `b8ef3ada` `stages-mma.metallib` and native `stages.metallib`).

Prior to this change, 15 of the 20 `PORTABLE_TILES` shaders in `build/stages-mma.metallib` still fell back to scalar `qd_simd_tile` (`QD_TILE`) emulation on M1–M4 GPUs, and expert-grouped `runs` tables carried no real row count so `affine_staged_*` and `nemochonk_moe` computed trailing padding rows. Converting all remaining `PORTABLE_TILES` shaders (`ple`, `vocabulary`, `qwen4_tile`, `quant_decode`, `latent_attention`, `dspark`, `nemochonk_attn`, `sparse_indexed_attn.h`, `inkling2`, `nemochonk_moe`, `kv_attention`, `decoder_attention`, `exl3`, `audio_dsp`, `int8_direct`) to direct 8×8 `simdgroup_float8x8` (and `simdgroup_half8x8 × simdgroup_half8x8 → simdgroup_float8x8` in `qa_conv2d_fast`) MMA and packing `trim8` (trailing 8-row padding blocks) into bits `28..29` of expert `runs` entries removes the remaining `QD_TILE` emulation from `stages-mma.metallib`.

Offline compilation (`xcrun metal-tt`) translated all 1,799 kernels across M1, M2, M3, M4 and M5 Max. On the 48 GiB M5 Max in an exclusive GPU window (thermal state 0, synthetic inputs; M1–M4 wall-clock timings remain unmeasured locally):

- `quench check --kernels`: 14/14 groups passed on `native`, `portable` and `mma` (`affine_short_nax_fast_q4` `253.83 -> 5.38 µs` vs portable, `affine_staged_q4` `1872.54 -> 16.25 µs`, `affine_staged_q4_glu` `3824.71 -> 23.71 µs`, `attention_dense_staged` `1680.92 -> 26.67 µs`, `affine_staged_q4_glu_dual32` `1230.54 -> 15.50 µs`).
- `tests/stage_test.py`: 59/59 passed bit-exact on `stages.metallib` and 58/58 (1 skip) passed within rounding on `stages-mma.metallib`.
- `tests/exl3_gpu_test.py --lib build/stages-mma.metallib`: passed across books 0–2 (`2.5`–`8 bpw`, `1/3/9/16/65` rows, mixed and grouped experts, PLE, F16).
- `tests/audio_dsp_test.py build/audio.dylib gpu build/stages-mma.metallib`: passed all 13 ordinary/transposed conv shapes within `3.49e-7` relative to float64.
- `tests/matrix_kernels_test.py` and `tests/matrix_attention_test.py`: matched FP32/FP64 rounding-alone error on `affine_staged_q4`, `affine_staged_q4_glu_dual32`, `affine_staged_q8` and all 8 prompt attention kernels.
- Isolated GPU kernel medians on M5 Max (`stages-mma.metallib` baseline `b8ef3ada` → new direct 8×8 MMA, 54/54 parity checks passed):

| Kernel | Old MMA (µs) | New MMA (µs) | Speedup | Max rel RMS vs native |
| --- | ---: | ---: | ---: | ---: |
| `decoder_prefill_64` | 780.8 | 30.0 | 25.99× | `1.37e-3` |
| `decoder_f16_linear_nax` (r=7) | 1149.8 | 47.1 | 24.43× | `1.29e-8` |
| `vocab_project_q6_nax` | 216.2 | 8.9 | 24.37× | `2.58e-3` |
| `q4x_attn_selected_bf16` | 706.1 | 44.1 | 16.02× | `8.24e-4` |
| `nca_attend_tiled` (G=16) | 716.4 | 52.5 | 13.65× | `8.40e-4` |
| `qt_hc_down` (r=7) | 1351.6 | 101.2 | 13.35× | `9.94e-4` |
| `latent_prefill_256` | 429.7 | 33.9 | 12.66× | `1.38e-3` |
| `kv_flash_prefill_d128_bf16` | 1014.0 | 88.7 | 11.43× | `1.34e-3` |
| `latent_prefill` (512) | 800.6 | 75.0 | 10.68× | `1.37e-3` |
| `kv_flash_prefill_d128_{q4,q8,k8v4}` | 1031–1046 | 99.6–102.7 | 10.16–10.36× | `1.37e-3` |
| `quant_bf16_glu_nax` | 681.3 | 73.2 | 9.31× | `3.12e-6` |
| `vocab_project_q6_nax_batch_r{5,7,8}` | 310–318 | 36.0–36.4 | 8.59–8.78× | `3.60e-5` |
| `dspark_fold_q4_lm_head_q8` | 362.1 | 45.6 | 7.94× | `0` |
| `ink_moe_nvfp4_{glu,down}_grouped` | 727 / 108 | 140 / 15.6 | 5.21–6.90× | `0` |
| `affine_short_nax_fast_q{3,4,5,6,8}` | 58–276 | 10.1–57.9 | 4.49–6.47× | `1.19e-5` |
| `ink_moe_mxfp8_{glu,down}_grouped` | 729 / 201 | 138 / 37.1 | 5.27–5.40× | `9.6e-17` |
| `ncm_expert_mm_mxfp4` / `expert_down_mxfp4_mm` | 701 / 691 | 143 / 143 | 4.83–4.89× | `1.17e-8` |
| `affine_staged_q4` (256E, 64 tok, `trim8`) | 536.3 | 331.4 | 1.62× | `2.60e-3` |

