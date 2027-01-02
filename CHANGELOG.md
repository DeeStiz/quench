# Changelog

Changes in each release, newest first. The archives and their checksums are on the [releases page](https://github.com/DeeStiz/quench/releases).

## 0.5.1

Changes merged since the 0.5.0 archive was built.

- **Glimmer conversations on disk, as an option.** [`--save-conversations`](docs/server.md#save-whole-glimmer-conversations) writes a whole conversation to disk when it would leave memory, when the server switches models and when it stops. On a 48 GiB M5 Max, the first token of an 80,000-token one [came after a restart](docs/experiments.md#glimmer-conversations-on-disk) in 1.0 s instead of 131. It is off by default: **the files hold prompts, replies and tool results unencrypted, so make sure your disk is encrypted**, for example with FileVault.
- **Less memory when a prompt comes back from disk.** A prompt read from `--park-dir` or a model's own prefix folder left [a second copy in macOS's file cache](docs/memory-planning.md#copied-weights-stay-out-of-the-file-cache). It no longer does.
- **Faster Qwen3.5 prompts on an M1 Max.** All 20 `PORTABLE_TILES` shaders in `stages-mma.metallib` use [direct 8×8 MMA](docs/experiments.md#direct-88-mma-across-all-portable_tiles-shaders-and-trim8-padding-skip), and expert runs skip `trim8` padding blocks. On a 32-core M1 Max, [@gzorzi tested a 0.5.1 source build](https://github.com/DeeStiz/quench/issues/51#issuecomment-8312004132). With an 8,192-token prompt, Qwen3.5-4B-4bit returned its first token in 9.45 s, down from 39.90 s on 0.5.0. Reply speed stayed near 85 tokens/s. Qwen4 throughput changed little. M2 to M4 timings are still open.
- **GPU core scaling and per-Mac calibration.** Split-K attention budgets scale with the GPU core count, low-core pre-M5 GPUs default to a 512-token prompt chunk, and Qwen3.5 prefill plus draft-cost timing calibrate per Mac ([hardware](docs/hardware.md#what-depends-on-the-chip)).
- **Linear fallback library, decode fusions and 8-bit prompts.** `stages-linear.metallib` joins the fallback libraries, Inkling-2 and Nemotron-H fuse decode work, and [`--prefill int8`](docs/int8-prefill.md) now covers Qwen3.5, Gemma 4 and the shared decoder on MLX group-64 weights.
- **Fixes.** OpenCode summaries reuse the Glimmer conversation, and `int8_prefill` is listed only on Macs that can use it.

## 0.5.0

- **Faster long prompts on Qwen4, as an option.** On an M5, [`--prefill int8`](docs/int8-prefill.md#qwen4) reads prompts with 8-bit inputs. On a 48 GiB M5 Max, a 60,429-token prompt got its first token after 10.1 s instead of 12.4, and a 1,996-token one after 0.34 s instead of 0.60. It is off by default because it rounds differently. On [25 graded repairs](docs/int8-prefill.md#qwen4) it fixed 22 and the default 20, a difference within the noise. The server also [reads ahead](docs/experiments.md#after-the-8-bit-kernels) when it stops to save a long conversation, so the GPU waits less. With both, and a GPU that had rested before each prompt, four 60,433-token prompts averaged 8.0 s.
- **Qwen3.5 and Qwen3.8 prompt processing.** [GatedDeltaNet](docs/server-api.md#qwen35-text-chat) now handles eligible chunks from eight rows. On a 48 GiB M5 Max, [Qwen3.8 27B](docs/experiments.md#gateddeltanet-8-row-prefill-parallel-ple-copy-and-dropped-prefill-trials) returned its first token after 2,048 prompt tokens in 2.29 s, down from 2.43 s. All eight output IDs matched in both orders.
- **NemoChonk attention.** [Tiled attention and FP8 index scoring](docs/nemochonk.md#sparse-attention-on-the-m5-max) share work across heads. On a 3,072-token prompt, one of 16 greedy tokens differed from the previous build.
- **Gemma 4 and Qwen4-Exp.** [E2B and E4B](docs/google-models.md#e2b-and-e4b) copy long embedding batches in parallel on macOS. [Qwen4-Exp](docs/qwen4.md#qwen4-exp-qwen38-flash-next) combines two projections on short steps and shares the tiled attention kernel for BF16 KV. Its GPU checks used synthetic inputs.
- **Graded coding sessions.** [25 repair tasks](docs/evaluation.md#graded-file-repairs) check single-file and multi-file edits, refactoring, failed tests and conflicting edits. Use `--extended --stream` to measure time per successful repair, first output, first valid tool result, tokens and reuse. Add `--history` for a longer conversation. On an M5 Max, Muse Glimmer 1.5 Quench4 [fixed all 25 in both runs](docs/experiments.md#graded-repairs-on-larger-models), Qwen4 fixed 20, and Qwen3.8 27B fixed 18 at low reasoning.
- **Faster model lists and plans.** Quench reads GGUF vocabularies in blocks and works out a NemoChonk layout once per plan. On a 48 GiB M5 Max, [planning 38 installed models](docs/performance-trials.md#planning-time) took 11.2 s instead of 47.9, and a Qwen3.8 27B GGUF file 0.25 s instead of 2.1. This does not change how fast a model replies.
- **Memory planning.** Benchmark limits follow [installed RAM and available memory](docs/memory-planning.md#benchmark-memory-limits). Workload planning shows what consumes memory and suggests a smaller context or a different model when needed.
- **Conversation reuse.** Paused requests can keep prompt snapshots within their memory budget. [Offline replay](docs/commands.md#replay-recorded-chats) locates changes to tools and messages. [`--stable-tool-context`](docs/server-api.md) is now on by default: it stabilizes tool ordering and shortens a file read repeated without other work in between. It saved most of the prompt in a scripted test and [nothing in OpenCode sessions](docs/experiments.md#file-reads-with-a-changing-catalog). `--no-stable-tool-context` restores the checkpoint's original prompt.
- **Faster verification of short drafts.** Shared Q4 kernels now check small blocks in groups of two or four. On a 48 GiB M5 Max, [Gemma 4 E2B](docs/experiments.md#short-verification-blocks-on-mlx-4-bit-weights) took 4.6 ms to check two rows, down from 7.3 ms. Across five prompts with a draft model, throughput rose about 1%.
- **OpenCode, T3 Code and Hermes plugins.** [Two optional plugins](README.md#official-integrations) show each model's context window and reasoning choices in these apps. They install separately.
- **Local coding profiles.** [Compare checkpoints, reasoning settings and an optional draft](docs/commands.md#choose-a-model-for-coding). `quench recommend --workload coding` shows the fastest calibrated setup that fits and `quench optimize --workload coding --serve` starts it. Without a calibration, both use the installed model that did best on 25 repairs, or else the largest that calls tools and fits, marked untested. After an update, they say why an old calibration no longer applies. The original memory-based recommendation remains available.
- **Reasoning for coding.** [`--reasoning-budget coding`](docs/commands.md#reasoning-defaults) matches `auto`, but gives Qwen3.8 27B low effort. With that it fixed 18 of 25 repairs instead of none. `auto` keeps its thinking off, because low [lost all six Lean proofs](docs/experiments.md#low-reasoning-on-qwen38-for-coding-only) it had solved at 96 output tokens.
- **Packed Q5 accuracy.** [Q5_K and Q5_1 projections](docs/experiments.md#packed-q5-projections) keep the normalization product in FP32 when the residual is available. All three previously failing comparisons pass at their original limits.
- **Qwen4 file selection.** [Step reasoning](docs/server-api.md#experimental-qwen4-reasoning-budgets) reminds the model to match the path and extension after a file listing when its only tool is `read(path)`. Both repair workflows and all twelve source selections passed with BF16 KV.

## 0.4.2

- **Gemma 4 from GGUF, with pictures and drafts.** All five sizes run from [GGUF files](docs/google-models.md#gguf-files), and read pictures with [their projector](docs/google-models.md#image-projectors-for-gguf). E2B and E4B now read pictures from MLX files too. Google's small [draft models](docs/google-models.md#draft-model) are used unasked for GGUF files when one is installed. On a 48 GiB M5 Max they made greedy replies [1.5 to 1.7 times as fast](docs/experiments.md#gemma-4s-own-draft-models) on a few prompts. MLX files gained little, so ask for a draft there with `--dflash`.
- **Inkling-2 Mini from GGUF, with pictures.** [GGUF files](docs/runtime.md#inkling-2-from-gguf) run with an optional DSpark draft and image encoder [beside them](docs/runtime.md#companions-of-inkling-2). The MLX model takes pictures too.
- **Dory2.0 4B.** NVIDIA's looped text model runs from [its NVFP4 files](docs/dory2.md), with copied drafts.
- **NemoChonk GGUF fix.** In 0.4.0 and 0.4.1, a reply from the IQ2_S file could be wrong or stop with "no finite logit" when the last chunk of the prompt had [9 to 16 tokens](docs/experiments.md#mtp-drafts-from-nemochonks-own-head). Update if you use that file.
- **NemoChonk's own drafts.** `--nemo-mtp` now works with the [draft head](docs/nemochonk.md#mtp-drafts) in converted and MLX checkpoints as well as the GGUF companion, and keeps prompt reuse and parking. Copied drafts stay the default.
- **Reasoning defaults by model.** `quench optimize MODEL --workload lean` selects a [short-answer profile](docs/commands.md#reasoning-defaults). Use `--reasoning-budget auto` with other workloads, a numeric target on Qwen4, or `unlimited` for native defaults. Explicit request settings win.
- **Lean evaluation.** [100 proof tasks](docs/evaluation.md#lean-proof-tasks) support sandboxed checking, one retry with feedback and paired comparisons. The [launch profile trial](docs/experiments.md#reasoning-defaults-for-lean) measured first attempts separately.
- **More GGUF weight types.** Quench also reads Q4_1, Q5_0, Q5_1, IQ4_NL and ggml's MXFP4.

## 0.4.1

- **Plan a server for your workload.** `quench optimize MODEL --workload coding` prints a [memory-checked command](docs/commands.md#plan-for-a-workload). Add `--serve` to start it. `search`, `recommend`, `doctor` and `top` help find local models and check the running server. `pull` prints a download command without running it.
- **Coding sessions.** `--workspace-cache` saves prompt prefixes across restarts in a directory you choose. The files contain unencrypted prompt data. `quench replay FILE --cache-report` shows where reuse stopped without running the model. With preemption on, [a second client's conversation](docs/experiments.md#keeping-the-second-clients-conversation) can now survive the first client's return.
- **Longer conversations.** A model now runs up to the maximum its configuration names, 1,048,576 tokens at most, if the memory is there. Most families stopped at 131,200 before. Ask for a length with `--capacity N`, or the longest that fits beside your open apps with `--capacity max`. The longest prompt read so far is 278,528 tokens, on Qwen4, so treat longer ones as untested. The defaults stay as they were. See [longest context](docs/memory-planning.md#longest-context).
- **A context for each Mac, and your own choice.** `quench check` and `/v1/models` suggest a context length for each model from its speed and this Mac's memory. A client can open a model with [any length that fits](docs/server-api.md#selecting-a-model), without restarting the server.
- **Q8 and K8V4 KV caches, and measured Qwen3.5 KV choices.** `--kv-cache q8` (group-32 INT8, 1.88× smaller than BF16) and `--kv-cache k8v4` (Q8 keys with NVFP4 values, 2.37× smaller) are available as opt-in choices on Qwen4, Nemotron-H, Qwen3.5 (`head_dim 256`), Qwen3 and Llama 3 (`head_dim 128`), with [host parking](docs/experiments.md#group-32-q8_0-and-mixed-k8v4-kv-cache-quantization). An optional [local profile](docs/server.md#measured-kv-choice) lets the server choose Q8 on Qwen3.5 when BF16 lacks headroom; qualify again after changing the server build.
- **More model configurations and generalized SSD experts.** Added modular wiring (passing portable/unit checks and Metal compilation, awaiting real-checkpoint GPU parity runs) for GPT-OSS 120B, Mistral Small 4 119B, Qwen3.5-122B-A10B, Qwen3-Next 80B-A3B, Nemotron 3.5 Bolt 74B & Super VL 120B (with `NVFP4` GGUF), and Qwen4-Exp (Qwen3.8-Flash-Next), along with shared [SSD expert paging](docs/ssd-experts.md) across all eight MoE families.
- **More MLX formats and faster decode, verify and GGUF loading.** Added MLX affine 3-bit codes, groups of 32 and 128, and `lut4` support; fused decode steps for Gemma 4 26B-A4B MoE (`128.1 -> 152.9` tokens/s) and 3/5/6-bit files across Gemma 4 and the shared decoder; Gemma 4 fused post-norm residual steps; 16-row matrix-unit verification for Qwen3.8 27B with DFlash2 (`105.0 -> 122.8` tokens/s); and parallel GGUF unpacking (`Qwen4 Q3_K` cold wall time `8.53 -> 2.79` s). See [the paired runs](docs/experiments.md#mlxgguf-formats-gemma-4-moe-fused-decode-qwen38-dflash2-nax-verify-and-parallel-gguf-load).
- **Faster Qwen4 verification, INT8 prefill and EXL3 kernels.** Improved Qwen4 verification kernels (`+3–4%` decode, `+14%` prefill on DFlash2), cold PLE/embedding reads, and three-row parallel expert down projections; extended `--prefill int8` with threadgroup-staged g256 (`1.06×` on Glimmer INT4) and opt-in MLX g64 support ([INT8 prefill](docs/int8-prefill.md)); and rewrote [EXL3](docs/exl3.md) decode, prefill and grouped MoE kernels (`1.25–15.85×` in synthetic checks).
- **Quench4 offline quantizer.** Added `tools/quench_quantize.py` and extended `tools/affine_fit.{c,py}` with ActOrder GPTQ, CDQuant refinement, AWQ scale folding, groups of 32/64/128 and LFM3-VL / GQA support ([results](docs/experiments.md#quench4-offline-quantizer-actorder-gptq-cdquant-awq-g32g128)).
- **Agent evaluation.** Three [scripted workflows](docs/evaluation.md#agent-workflows) check ordered tool calls and final answers, with cache and timing reports and optional macOS process measurements.

## 0.4.0

- **Glimmer 30B · Quench4.** [Build a local mixed-precision model](docs/quench4.md) from Meta's BF16 files. The weights take 18.95 GiB including vision. With a DFlash2 assistant on a 48 GiB M5 Max, it wrote 128 tokens/s across [five short prompts](docs/experiments.md#glimmer-30b-quench4). Meta INT4 wrote 116 and returned the first token 15 ms sooner. Quench4 answered 286 of 299 [science questions](docs/experiments.md#glimmer-answer-choices-and-tools) correctly, against 289 for the original BF16 model. No weights ship with Quench.
- **Qwen4 follow-ups reply as a fresh start would.** With a DFlash2 draft and greedy decoding, reusing a conversation could change the reply. In [our test](docs/experiments.md#qwen4-conversation-reuse-over-http) all six long follow-ups now match an uninterrupted run, against none in 0.3.6. Some follow-ups start up to 0.2 s later for it, but six together were [no slower than in 0.3.6](docs/experiments.md#036-against-040).
- **Repetition penalties on Qwen4 and Inkling-2.** When using a draft model, the server now applies the [penalty to the target](docs/experiments.md#repetition-on-speculative-targets) during verification too.
- **Tool calls and structured replies.** The Messages API [keeps failed tool results](docs/experiments.md#failed-tool-results). [Large sets of choices](docs/experiments.md#large-tagged-choices) cost less to compile, and [more property types](docs/experiments.md#gemma-tool-properties) reach Gemma. With `"quench_schema_prompt": true` in a request, the model also [sees the field descriptions](docs/server-api.md#structured-replies) of its JSON Schema.
- **Switching models.** Quench [reads ahead](docs/experiments.md#reading-ahead-on-cold-weight-mappings) while making weights available to Metal.
- **LastKV 8B experiment.** The [fixed-token runner](docs/lastkv.md) shares history between layers. Q4 retrieved the expected value at 128K and missed it at 256K. This base checkpoint remains outside the chat server.
- **GPT-OSS 20B.** `mlx-community/gpt-oss-20b-MXFP4-Q8` runs as a text chat with low, medium or high reasoning effort. Function calls are refused. On a 48 GiB M5 Max it wrote 147 tokens/s after a 2,048-token prompt, against 126 in mlx-lm. See [the guide](docs/runtime.md#gpt-oss).
- **EXL3 checkpoints run as they are.** Quench reads the published files of Qwen3, Llama 3, Qwen3.5, Qwen3.8 and Qwen4 without converting them, text only. It is much slower than the other formats so far: on a 48 GiB M5 Max, Qwen3.8 27B wrote 6 tokens/s and the models with experts 27 to 50. See [the guide](docs/exl3.md).
- **Qwen3 30B-A3B and Qwen3.5 35B-A3B.** These models with experts run from MLX 4-bit, EXL3 and GGUF files, text only and without a DFlash2 draft. On a 48 GiB M5 Max the MLX files wrote 172 and 185 tokens/s, against 132 and 142 in mlx-lm. See [the guide](docs/runtime.md#qwen-experts).
- **NemoChonk Nano from GGUF.** The 34 GB IQ2_S file runs directly. With the companion files beside it, `--nemo-mtp` drafts with the model's own head and the server takes pictures. Its experts can be [read from the SSD](docs/ssd-experts.md) too. See [the guide](docs/nemochonk.md#gguf-files).
- **Less memory for short NemoChonk conversations.** Their memory now [grows with the conversation](docs/experiments.md#december-26-2026-growing-conversation-memory-on-nemochonk), as on Qwen4 and Glimmer. With 131,072 positions, a short prompt leaves about 1 GiB free.
- **Long Qwen4 prompts across restarts.** `--qwen4-park-tokens N` with `--park-dir` [saves more of a prompt to disk](docs/server.md#keep-the-prompt-cache-across-restarts), off by default. After a restart, the first token of a matching 33,024-token prompt came after 0.6 s instead of 4.2. The files are larger and the first request takes longer.
- **Glimmer GGUF files from Unsloth.** Quench reads the tokenizer in files such as UD-Q5_K_XL, which 0.3.6 refused. Contributed by @feitelogram.
- **Qwen3.5 answers long prompts sooner.** Its linear attention repeats less work. On a 48 GiB M5 Max the first token after 2,048 came in 307 ms instead of 469 on 35B-A3B, in 395 instead of 544 on 4B and in 68 instead of 125 on 0.8B, with the same replies. See [the measurements](docs/experiments.md#qwen35-gateddeltanet-prefill).

## 0.3.6

- **Less memory for short Qwen4 and Muse Glimmer conversations.** The memory for a conversation now grows with it, instead of being taken in full when the model opens. With 131,072 positions that leaves 2.5 GiB free on Qwen4 and 1.4 on Glimmer until a conversation passes 16,384 tokens, at the same speed and with the same replies. After a long chat the memory is given back once no saved chat needs it. It needs macOS 26.4. See the guides for [Qwen4](docs/native-engine.md#memory-for-long-qwen4-conversations) and [Glimmer](docs/muse-glimmer.md#memory-for-long-conversations).
- **NemoChonk on Macs that are too small for it.** When the model does not fit, Quench keeps the experts it uses most in memory and reads the others from the SSD as they are needed. A 49.6 GiB NemoChonk that did not run on a 48 GiB M5 Max now answers at 42 to 74 tokens/s there, with 32 GiB of GPU memory. A model that fits runs as before. `--expert-memory` sets the amount. No Mac with less memory has run it yet. See [the guide](docs/ssd-experts.md).
- **Qwen3.8 27B replies faster with a draft model.** `quench serve` uses [Qwen3.8-27B-DFlash2](docs/server-api.md#qwen38-27b-with-a-dflash2-draft) when it is installed. On a 48 GiB M5 Max, six short requests went from 32.4 to 59.9 tokens/s together, with the same replies. Code gained most and a short story least.
- **Record chats and run them again.** `quench serve MODEL --record DIR` saves each chat to a private local file, off by default. `quench replay FILE` sends them again and reports the first token that differs in each reply. Recordings hold full prompts and replies, unencrypted. See [the guide](docs/commands.md#replay-recorded-chats).
- **Faster Gemma 4 and GLM prompts on Macs without the M5's matrix units.** Their prompt attention now multiplies 8×8 blocks directly, as Qwen4 and Muse Glimmer do since 0.3.5. On an M5 made to use an M1's kernels, an 8,192-token Gemma 4 12B prompt went from 26.7 to 17.0 s, a 3,000-token one on Gemma 4 E2B from 1.68 to 0.95 s and one on GLM-4.7-Flash from 6.4 to 3.1 s. No M1 to M4 has timed it yet. Nothing changes on an M5's own kernels.
- **Faster optional Qwen3.5 prompts on those Macs.** `QUENCH_QWEN35_PREFILL=matrix` uses the same kernels. A 2,048-token prompt on Qwen3.5 4B took 1.33 s in that test, down from 1.60 s, and 1.99 s with the default kernels. The default stays until an M1 to M4 has timed both.
- **Faster Muse Glimmer replies on an M1 Max.** Since 0.3.4 the server checked at most five tokens at a time on Macs without the M5's matrix units. A 24-core M1 Max replies at 25.8 tokens/s with up to 16, against 18.6 with that limit, after a 16,120-token prompt. The limit now applies only to the slowest fallback kernels. On 0.3.4 and 0.3.5, `--dflash-max-rows 16` does the same.
- **Better draft lengths for Muse Glimmer on Macs without the M5's matrix units.** It now times a few lengths the first time it opens a model and saves them, instead of using an M5 Max's. On an M5 made to use an M1's kernels, five replies took 7% less time together. No M1 to M4 has timed it yet.
- **Qwen3 and Qwen4 run from GGUF files.** Quench reads the settings, tokenizer and weights of a GGUF model in a folder of its own, with weights in Q8_0, Q4_0 or Q2_K to Q6_K. Qwen4's experts stay as packed as they are in the file, so a 3-bit file takes 5 GiB less memory than the 4-bit MLX model. The other weights become 8-bit ones while they load, so a 4-bit Qwen3 file takes the memory of an 8-bit model.
- **The IQ types of GGUF, and Muse Glimmer from GGUF.** Quench also reads weights in IQ1_S to IQ4_XS, for Qwen3, Qwen4 and Muse Glimmer 1.5. Glimmer's matrices stay as packed as they are in the file. The published 3-bit Glimmer file needs 2 GiB less than the INT4 model on a 48 GiB M5 Max. Without a draft it replies as fast, at 32 to 34 tokens/s. With one, INT4 is faster. See [the guide](docs/muse-glimmer.md#gguf-files).
- **Qwen3.5 and Qwen3.8 27B from GGUF.** All large matrices stay as packed as they are in the file. The published 3-bit file of Qwen3.8 27B needs 3 GiB less than the 4-bit MLX model on a 48 GiB M5 Max and replies at about 31 tokens/s instead of 33 to 34. With its DFlash2 draft it falls further behind. The 2-bit files have not been run. See [the guide](docs/server-api.md#qwen35-weight-formats).
- **Clearer help for `--mtp`.** `quench-generate --mtp 2` checks drafts one at a time, which is slower than no drafts. The help and the guide now say to leave it out for the fastest setting.

## 0.3.5

- **Faster long Qwen4 prompts on Macs without the M5's matrix units.** Prompt attention there now multiplies 8×8 blocks directly too, as the projections do since 0.3.4. On an M5 made to use an M1's kernels, a 2,048-token prompt went from 0.98 to 0.67 s and a 4,096-token one from 1.95 to 1.31 s. No M1 to M4 has timed it yet.
- **Faster long Muse Glimmer prompts on those Macs.** A 24-core M1 Max needed 310 s for 16,120 tokens on 0.3.4, and by our estimate over half of that was attention. In the same test on an M5 the attention kernels now take about an eighth of the time, and an 8,192-token prompt went from 43.9 to 37.2 s. LFM3, Qwen3 and Llama 3.1 8B use the same kernels. A 3,000-token Qwen3 0.6B prompt went from 0.93 to 0.29 s.
- **Faster server starts on Macs that load a model slowly.** A comparison of settings that ran out of time was repeated at every start. The server now tries it at two starts at most, then keeps its settings until the next update.
- **A message when tuning can't be saved.** If `~/.quench/tuning` can't be written, for example in a sandbox, a Mac on fallback kernels checks them again each time a model opens. `quench diagnose`, `quench qualify` and the server now say so. In `diagnose` that work could use up the time of several chunks.

## 0.3.4

- **Faster prompts on Macs without the M5's matrix units.** The kernels that read prompts there imitated the M5's matrix unit, which took far more work than the products themselves. They now multiply 8×8 blocks directly, in Qwen4 and Muse Glimmer and in the parts other models share with Qwen4. On an M5 made to use an M1's kernels, a 512-token Qwen4 prompt went from 1.16 s to 0.23 s, a 4,096-token one from 7.2 s to 2.0 s, and a 256-token Glimmer prompt from 7.7 s to 1.1 s. No M1 to M4 has timed it yet. Nothing changes on an M5's own kernels.
- **Long Muse Glimmer prompts on those Macs.** One kernel for prompt steps of 1,024 tokens or more gave wrong products in a test on an M5 made to use an M1's kernels. It is replaced. No M1 to M4 has checked either version.
- **Short prompts on Macs without the M5's matrix units.** Wide prompt steps had a large fixed cost there, so a short Qwen4 prompt took almost as long as a much longer one. The server now measures once, at the first start with a model, where wide steps begin to pay off, up to 1,024 tokens, and reads anything shorter four tokens at a time. That includes new chat turns and the end of a long prompt. Reports from two M1 Max put the point where wide steps win near 590 and 680 tokens. On an M5 made to use an M1's kernels, the first token of a 29-token chat came after 0.15 s instead of 0.68 s. That was before the new kernels above, with which wide steps win at every length measured on that M5, so it sets no limit. It has not been timed on an M1 yet.
- **Muse Glimmer drafts on those Macs.** The server checks at most five tokens at a time there, four of them drafted, unless `--dflash-max-rows` says otherwise. In the same test, replies went from 9 to 29 tokens/s, and the new kernels bring them to 87.
- **Kernel times in `quench diagnose`.** Loading the model no longer counts toward the ten seconds of each sample. On a 24-core M1 Max it used up nearly all of them. A sample without times now gives the reason.
- **M1 results.** On an M1 Max with macOS 27, 0.3.3 gives the right output at every prompt chunk tested, but prompts are slow. The hardware guide and `quench check` say so.

## 0.3.3

- **Prompts on Macs without the M5's matrix units.** Attention, the experts and every kernel that shares their layout can now use 8×8 matrix kernels there. On an M5 made to choose kernels as an M1 Max did, a 512-token Qwen4 prompt went from 12.4 s to 1.1 s. It has not been timed on an M1 yet.
- **Prompt chunks on those Macs.** The server no longer tries four rows at a time on matrix kernels. A 160-token test could choose them for every prompt, and they read long ones two to three times as slowly.
- **Copy drafts with small prompt chunks.** A four-row prompt can keep a full verification block. The memory planner includes the wider buffers and sliding windows.
- **Automatic calibration.** Global chunk changes that win on short prompts now need a longer check when the current plan runs correctly within its time limit, unless they read those prompts at least twice as fast. Speculative decoding keeps its own speed check, including when only the prompt chunk changes.
- `quench diagnose` plans its rounds by the speed it sees and adds the GPU time of each kernel to its report.
- **Schemas that kept the server busy without end.** A short `pattern` that repeats nothing, such as `^(((){999999}){999999}){999999}$`, now compiles at once. One that still takes too many steps is refused, and so is a tool argument whose choices refer to themselves without end.
- **Large pictures.** Image edits and `image_b64` for videos take at most 16,384 pixels a side and 50 megapixels. Chat has the same limit, which was 40. A small file could declare a size that took gigabytes to decode.
- **Tokens of mixed scripts.** On Inkling-2, Muse Glimmer and Nemotron-H, a letter without case before capitals, as in `漢AB`, now splits as in Hugging Face tokenizers.
- **Abandoned requests stop.** A request that does not stream now ends soon after its client leaves. A client that stops reading its stream is dropped after 5 seconds, 20 in all, so that it no longer holds up everyone else.
- **Anthropic clients.** `thinking.budget_tokens` works with every model that can think. `POST /v1/messages/count_tokens` counts a prompt. Usage no longer counts cached tokens twice, and streams report them. `x-api-key` works on every route. Provider tools other than web search, which is left out, get a clear error.
- **Image edits and transcriptions** refuse the fields they can't follow, such as `mask` or `language: "de"`, where they used to ignore them. Edits take `seed`, and transcriptions `response_format: "text"`.
- **A port in use** is reported before a model loads, with the way out.
- **Video generation** no longer inherits the server's sockets.
- **Paused replies on Qwen4.** With `--preempt`, a reply that resumed could damage another client's conversation kept by `--park-gib`, which then continued from wrong memory. It no longer does.
- **The turn after a paused reply starts sooner.** The next message used to read the whole conversation again. It now continues from memory, except on NemoChonk ([details](docs/server.md#pausing-a-running-generation)).
- **The prompt cache on disk keeps what you use.** After a restart, `--park-dir` deleted prompts by the date they were saved. It now goes by when they were last used.
- **Failed Qwen4 prompts.** Closing the model after a failed prompt step could crash while a table was still being read from disk.
- `quench serve` prefers the Qwen4 draft model that [measured fastest](docs/experiments.md#december-21-2026-qwen4-dflash2-draft-models) over a newer one.
- `quench check` finds models and drafts by name as `serve` does, and says how to download a missing one. It suggests `--kv-cache nvfp4` only when that makes a context fit.
- `quench check` reports what is known about [M1 Macs](docs/hardware.md): wrong output in 0.3.0, and in 0.3.2 correct replies but slow prompts and timeouts.
- Messages link to the guides on GitHub, which the release archive doesn't contain.
- Builds with uncommitted changes print `-dirty` after the commit.

## 0.3.2

- Compare native tiles, 8×8 SIMD-group matrix products and portable SIMD with [quench qualify --report](docs/hardware.md). The command needs no model and uploads nothing.
- Choose projection kernels by row range after local CPU checks. Use measured profiles to avoid redundant startup comparisons on qualified hardware.
- Keep exact two-round fallback plans when a slow candidate times out. Model diagnostics budget time separately for each prompt chunk.

## 0.3.1

- **Hardware diagnostics.** Run [quench diagnose MODEL --report](docs/commands.md#diagnose-a-model) with the server stopped to check Metal kernels, compare prompt chunks and collect a local JSON report.
- **Metal compatibility.** Quench checks native and portable tile implementations against CPU references and can combine them by operation. The M1 Max issue still needs confirmation on that hardware.
- **Automatic model calibration.** Eligible chat models compare complete plans with exact token checks and limits on latency, decode time and memory. The existing KV precision and explicit settings stay in effect.

- **Models you already have.** Quench now finds and runs the models that LM Studio, oMLX, Osaurus and the Hugging Face cache have on your Mac, so you don't need to download them again. `quench list` shows them. See [where models are found](docs/commands.md#where-models-are-found).
- **Two copies of a model no longer hide it.** With `--models-dir`, a server dropped a model when two folders had the same name. It now offers one and logs the other, and `quench list` shows both folders.
- **Clearer messages.** When a running server lacks a model, `quench run` says whether the model is on your Mac. When it is not, Quench prints the command that downloads it.
- **A readable `quench tune`.** It now says in plain words whether it measured this Mac or read a saved result, and how many settings differ from the defaults. Scripts that read its JSON need the new `--json` option. `quench hardware` still prints JSON.

## 0.3.0

Quench runs five more models, works with Codex, and can hold a reply to a JSON Schema.

### New models

Speeds are for a 4,096-token prompt and 256 new tokens on an M5 Max with 48 GB, next to mlx-lm on the same files.

| Model | Quench | mlx-lm | First token | mlx-lm |
| --- | ---: | ---: | ---: | ---: |
| [GLM-4.7-Flash 4-bit](https://huggingface.co/mlx-community/GLM-4.7-Flash-4bit) | 113 tokens/s | 78 tokens/s | 0.97 s | 1.56 s |
| [Gemma 4 E2B 4-bit](https://huggingface.co/mlx-community/gemma-4-e2b-it-4bit) | 231 tokens/s | 133 tokens/s | 0.42 s | 0.18 s |
| [Gemma 4 E4B 4-bit](https://huggingface.co/lmstudio-community/gemma-4-E4B-it-MLX-4bit) | 91 tokens/s | 80 tokens/s | 1.03 s | 0.65 s |
| [Llama 3.2 1B 4-bit](https://huggingface.co/mlx-community/Llama-3.2-1B-Instruct-4bit) | 450 tokens/s | 364 tokens/s | 0.17 s | 0.17 s |
| [Qwen3 0.6B 4-bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) | 392 tokens/s | 379 tokens/s | 0.13 s | 0.14 s |

- **All five take text only**, including Gemma 4 E2B and E4B. Other sizes of Qwen3, and Llama 3.1 8B, use the same code but have not been tested in full. See [what each family supports](docs/runtime.md#running-a-model). ([#64](https://github.com/DeeStiz/quench/pull/64), [#65](https://github.com/DeeStiz/quench/pull/65), [#71](https://github.com/DeeStiz/quench/pull/71), [#84](https://github.com/DeeStiz/quench/pull/84), [#87](https://github.com/DeeStiz/quench/pull/87))
- **More MLX files of Gemma 4, Qwen3.5 and Qwen3.8.** Files with 5 or 6-bit weights open, and so do files that mix widths, such as oQ4e. Gemma 4 also takes 8-bit files. ([#60](https://github.com/DeeStiz/quench/pull/60), [#66](https://github.com/DeeStiz/quench/pull/66))
- **NemoChonk's oQ4e file** opens [without a conversion](docs/nemochonk.md#mlx-files). It needs a Mac with 96 GB. We do not have one, so we tested its parts but never ran the whole model. ([#63](https://github.com/DeeStiz/quench/pull/63))

### New

- **Replies in the form you ask for.** `response_format` holds a reply to JSON or to a JSON Schema, and `tool_choice` can require a tool call or name the function. 0.2.0 refuses these requests, and older versions ignored the fields. Apple's Foundation Models framework can use guided generation with Quench. See [structured replies](docs/server-api.md#structured-replies). ([#62](https://github.com/DeeStiz/quench/pull/62))
- **Codex.** The server answers `/v1/responses`, the only API that current versions of the Codex CLI speak, with streaming, function tools, reasoning and output schemas. With `model_catalog_url` set to `/v1/codex/models`, Codex also learns each model's context and efforts. See [the setup](docs/server.md#codex) and [what is supported](docs/server-api.md#responses-api). ([#70](https://github.com/DeeStiz/quench/pull/70), [#78](https://github.com/DeeStiz/quench/pull/78))
- **Each model's real thinking options.** The model lists say whether a model thinks, whether that can be turned off, which efforts it has and which is the default. OpenCode showed low, medium and high for every model, even those that don't think, and now shows the real ones. See [thinking options](docs/server-api.md#thinking-options). ([#76](https://github.com/DeeStiz/quench/pull/76))
- **Longer conversations.** Nemotron-H, Qwen3.5 and Qwen3.8 run up to 262,144 tokens, twice as many as before. `--capacity max` takes the longest context that fits your Mac, and `quench check` prints the model's own maximum. See [longest context](docs/memory-planning.md#longest-context). ([#81](https://github.com/DeeStiz/quench/pull/81), [#83](https://github.com/DeeStiz/quench/pull/83), [#88](https://github.com/DeeStiz/quench/pull/88))
- **Faster prompts on Muse Glimmer, as an option.** On an M5, `--prefill int8` reads prompts with 8-bit inputs. The first token after 8,192 tokens came after 8.7 seconds instead of 13.0. It is off by default because it rounds more. See the [guide](docs/int8-prefill.md). ([#59](https://github.com/DeeStiz/quench/pull/59))

### Faster

Each row compares the code just before a change with the code just after it, on an M5 Max with 48 GB.

| Model | Measured | Before | After |
| --- | --- | ---: | ---: |
| Qwen4 35B-A3B MLX 4-bit with DFlash2 | Finding a bug | 155 tokens/s | 255 tokens/s |
| Qwen4 35B-A3B MLX 4-bit with DFlash2 | Writing a module | 152 tokens/s | 216 tokens/s |
| Muse Glimmer 1.5 30B with DFlash-2 | Editing a file | 176 tokens/s | 210 tokens/s |
| Gemma 4 12B 4-bit | Writing 256 tokens after a 4,096-token prompt, no drafts | 51.2 tokens/s | 62.9 tokens/s |
| Qwen3.8 27B 4-bit | Loading, right after Qwen4 was closed | 4.1 s | 1.6 s |
| Gemma 4 26B-A4B 4-bit | Loading, right after Qwen4 was closed | 3.9 s | 1.7 s |

- Weights that Quench has to copy no longer leave a second copy in macOS's file cache. That was 11.5 GiB for Qwen3.8 27B. ([#90](https://github.com/DeeStiz/quench/pull/90), [#91](https://github.com/DeeStiz/quench/pull/91))
- On an M5, Qwen4 checks seven or eight drafted tokens at once with 3 to 11% less GPU time. ([#58](https://github.com/DeeStiz/quench/pull/58))
- Muse Glimmer now copies repeated passages from the prompt, also without a draft model. ([#77](https://github.com/DeeStiz/quench/pull/77))

The other rows are from [#68](https://github.com/DeeStiz/quench/pull/68) and [#72](https://github.com/DeeStiz/quench/pull/72).

### Changed

- **Qwen3.5 4B and Ornith-1.5 think by default**, as their own templates do. Send `reasoning_effort: "none"` for the quick replies they gave before. ([#79](https://github.com/DeeStiz/quench/pull/79))
- The server now follows `strict` on a function and `parallel_tool_calls: false`, and on `/v1/messages` also `output_config.format` and `disable_parallel_tool_use`. 0.2.0 ignored them. A schema it cannot enforce returns error 400. ([#62](https://github.com/DeeStiz/quench/pull/62))
- A `--capacity` past the model's own maximum stops the server from starting, and the message names the limit. ([#81](https://github.com/DeeStiz/quench/pull/81))
- Gemma 4 12B writes with new GPU code that rounds differently, so a reply can differ from the one 0.2.0 gave. On raw text it missed two of our accuracy limits, and we accepted that for the speed. On chat prompts it met them. [The numbers](docs/experiments.md#december-22-2026-gemma-4-decode-kernels) are in the report. `QUENCH_GEMMA4_DECODE=rows` brings back the old code. ([#68](https://github.com/DeeStiz/quench/pull/68))
- On an M5, Qwen4 with drafts can choose differently from plain decoding when two tokens are almost equally likely. `QUENCH_QWEN4_VERIFY=rows` brings back the exact check. ([#58](https://github.com/DeeStiz/quench/pull/58))
- The MLX 4-bit version of Qwen4 can also reply differently than in 0.2.0. ([#72](https://github.com/DeeStiz/quench/pull/72))

### Fixed

- **Claude Code works with its tools.** Its requests got a 400, because `/v1/messages` refused system messages inside a conversation and `adaptive` thinking. It now takes both, follows `output_config.effort`, and leaves out tools marked `defer_loading` until they are needed. A tool result without content no longer fails. See [how to connect it](docs/server.md#claude-code). ([#69](https://github.com/DeeStiz/quench/pull/69))

## 0.2.0

You can now install Quench without building it, and ask a model a question with one command.

### Security

Update if you run `quench-server`, or load models from people you do not know.

- **Websites can no longer use your server.** Any page you had open could send it requests and read the replies. The server now refuses web pages and unknown host names. To allow a web app, a browser extension or a name such as `host.docker.internal`, add `--allow-origin`, for example `--allow-origin http://localhost:3000`. OpenCode, Codex, Claude Code and curl work as before.
- **Hostile model files are refused.** A crafted tokenizer or config file could crash Quench or make it write outside its memory.
- **Libraries load only from Quench's own folder** or the path you give, not from the folder you start it in.
- **Slow clients cannot block the others.** The server checks the key before it reads a request, and a request has about a minute to arrive.
- **Broken characters in a model's output** no longer crash the server.

[SECURITY.md](SECURITY.md) says what the server exposes and how to report a problem. ([#30](https://github.com/DeeStiz/quench/pull/30))

### New

- **`quench list`, `run` and `serve`.** `list` shows the chat models you have and whether each fits your Mac. `run MODEL "question"` answers in the terminal, or starts a chat when you leave out the question. `serve MODEL` starts the server with a matching draft model and a context that fits. Every program answers `--help`. See the [command guide](docs/commands.md). ([#21](https://github.com/DeeStiz/quench/pull/21))
- **Homebrew.** `brew install deestiz/tap/quench` installs the command line, the chat server and their Metal library. It does not need Xcode.
- **`quench bench MODEL`** measures how fast a model runs on your Mac, checks its output and prints a report to paste into an issue. It sends nothing anywhere. See the [command guide](docs/commands.md#measure-a-model). ([#35](https://github.com/DeeStiz/quench/pull/35))
- **LFM3-VL 2B**, in 4-bit or BF16, with images, tools, thinking and a DFlash2 draft model. See the [LFM3 guide](docs/lfm3.md). ([#23](https://github.com/DeeStiz/quench/pull/23))
- **MLX versions of Muse Glimmer 1.5** with 4, 5, 6 or 8 bits run, for text. Before, only Meta's INT4 file did. ([#36](https://github.com/DeeStiz/quench/pull/36))
- **Prompts that survive a restart.** `--early-prefix-mark --park-dir DIR --park-disk-gib 20` [saves the start of long prompts on disk](docs/server.md#keep-the-prompt-cache-across-restarts), unencrypted, so a restarted server does not process them again. It works for Qwen4, Qwen3.5, Gemma 4, Nemotron-H, Inkling and NemoChonk. ([#4](https://github.com/DeeStiz/quench/pull/4))
- **Taking turns.** With `--preempt`, a long reply pauses while the server answers another client on the same model, then continues with the same output. ([#7](https://github.com/DeeStiz/quench/pull/7), [#10](https://github.com/DeeStiz/quench/pull/10))
- **Faster rewrites.** `--bulk-copy` checks long repeated passages 64 or 128 tokens at a time on Qwen4 with DFlash2. Repeating a file with one function renamed went from 289 to 792 tokens/s. It is off by default because a near tie can pick a different token. ([#20](https://github.com/DeeStiz/quench/pull/20))
- **Repetition penalty.** Set `repetition_penalty` in a request or `--repetition-penalty` on the server. LFM3 uses 1.1 unless you say otherwise, because its 4-bit version sometimes reasoned without ever answering. Qwen4, Inkling and NemoChonk do not support it. ([#25](https://github.com/DeeStiz/quench/pull/25))
- **Qwen3-TTS** sends audio while it is still speaking, and its 0.6B and CustomVoice models work. ([#13](https://github.com/DeeStiz/quench/pull/13))

Speech, images, video and embeddings are not in the archive or the Homebrew package. They need a [build from source](docs/server-lanes.md).

### Faster

Each row compares the code just before a change with the code just after it, on an M5 Max with 48 GB.

| Model | Measured | Before | After |
| --- | --- | ---: | ---: |
| Qwen3.8 27B 4-bit | First token after a 4,309-token prompt | 36.44 s | 7.81 s |
| Qwen3.5 4B 4-bit | First token after a 3,000-token prompt | 3.86 s | 0.85 s |
| Qwen3.8 27B 4-bit | Writing 128 tokens of code after a one-line prompt | 19.8 tokens/s | 27.4 tokens/s |
| Qwen3.5 4B 4-bit | Writing 256 tokens after a 4,096-token prompt, no drafts | 130.4 tokens/s | 174.7 tokens/s |
| Qwen3.8 27B 4-bit | Writing 256 tokens after a 4,096-token prompt, no drafts | 25.5 tokens/s | 33.8 tokens/s |
| Gemma 4 26B-A4B 4-bit | Writing 128 tokens of code after a one-line prompt | 97.2 tokens/s | 108.3 tokens/s |
| Muse Glimmer 1.5 30B with DFlash-2 | Writing a file with a tool | 72 tokens/s | 134 tokens/s |
| Muse Glimmer 1.5 30B with DFlash-2 | Writing an essay | 43.2 tokens/s | 44.5 tokens/s |

Qwen4 with DFlash2 writes 4.5% faster on average over 16 prompts. The two prompt speedups need an M5, because they use its matrix units. ([#12](https://github.com/DeeStiz/quench/pull/12), [#15](https://github.com/DeeStiz/quench/pull/15), [#19](https://github.com/DeeStiz/quench/pull/19), [#22](https://github.com/DeeStiz/quench/pull/22), [#38](https://github.com/DeeStiz/quench/pull/38))

### Changed

- LFM3, Muse Glimmer, Gemma 4, Nemotron-H and Qwen3.5 now apply a `repetition_penalty` that a client sends. Earlier versions ignored it. A value below 1 returns error 400.
- On an M5, Qwen3.5 and Qwen3.8 read prompts with a faster method that rounds differently. When two tokens are almost equally likely, a continued conversation can choose differently from a new one. `QUENCH_QWEN35_PREFILL=rows` brings back the old method.
- Qwen3.5 and Qwen3.8 also write with new GPU code, on every supported chip. It rounds more precisely than the old code, so a reply can differ from the one 0.1.1 gave. `QUENCH_QWEN35_DECODE=rows` brings back the old code. ([#38](https://github.com/DeeStiz/quench/pull/38))
- A fixed seed can give a different reply than in 0.1.1 on Qwen4 with DFlash2 and on Muse Glimmer. On Glimmer, `--dflash-max-rows 5` matches plain decoding exactly.
- LFM3 and Inkling-2 split a few words into tokens differently, because the rules now come from the model's own `tokenizer.json`. A file with rules that Quench does not know is refused. ([#43](https://github.com/DeeStiz/quench/pull/43))
- A `response_format` that asks for JSON, and a `tool_choice` that forces a tool, return error 400. Earlier versions ignored them. A `top_p` of 0 now means greedy. ([#40](https://github.com/DeeStiz/quench/pull/40))
- `quench tune` now runs on every supported GPU, not only the M5. If you have an M1 to M4, [please test it](docs/testing-other-macs.md). ([#48](https://github.com/DeeStiz/quench/pull/48))
- After a wrong option, `quench-server` and `quench-generate` point to `--help` instead of printing every option.

### Fixed

- The server transcribes recordings of up to two minutes. Those over 30 seconds used to fail. This needs a build from source. ([#34](https://github.com/DeeStiz/quench/pull/34))
- The programs find each other and `stages.metallib` when you start them by name from `PATH` or through a link, which is how Homebrew installs them.
- The shader library is now marked for macOS 26.2 and later. Earlier ones were marked for macOS 27.3, so an older macOS may refuse them. ([#33](https://github.com/DeeStiz/quench/pull/33))
- `quench check` works out Qwen4's memory from the graph it will run instead of an estimate. ([#8](https://github.com/DeeStiz/quench/pull/8))

## 0.1.1

- The programs are built for macOS 26.2 and later. 0.1.0 needed 27.3. The shader library in this version was still marked for 27.3, which 0.2.0 fixes.

## 0.1.0

The first public release: the command line, the fixed-token generator, the chat server, the tuning and decision tools, and their Metal library.
