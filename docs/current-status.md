# Current status

December 23, 2026

This page says what is true of `main` now and what is still open. Results and dropped ideas go in [experiments](experiments.md). Older reports are in the [archive](archive/README.md), including [this page before it was shortened](archive/status-2026-12.md) and its [change log for December 17–21](archive/status-2026-12.md#december-17-changes).

## What runs

- **Chat models.** [Supported models](runtime.md#running-a-model) lists each family's inputs, drafting and KV formats, and the checkpoints we have run. `build/quench check MODEL` says whether one fits your Mac.
- **Other models.** [Models and lanes](runtime.md#non-llm-models-and-lanes) covers speech, images, video, embeddings, decisions and music. ACE-Music runs from the command line only.
- **Server.** [`quench-server`](server.md) keeps one chat model loaded and [switches on request](server-api.md#selecting-a-model). The [other lanes](server-lanes.md) load beside it when memory allows and replace idle ones when it doesn't.
- **Hardware.** Everything here was measured on a 48 GiB M5 Max. Other Apple chips are expected to work but [unverified](hardware.md#what-is-unverified-on-other-chips).

Qwen4 has had the most testing. Start with its [guide](qwen4.md), then the [engine](native-engine.md), the [generator's defaults](fixed-token-generation.md#choosing-a-decoding-path) and [tuning](tuning.md).

## Speed

The [README](../README.md#measured-performance) has one table of headline speeds, generated from [`docs/data/speed.toml`](data/speed.toml). These reports go further:

| Question | Report |
| --- | --- |
| How do the chat models compare on one prompt, and with mlx-lm? | [Seven models on 4,096 tokens](experiments.md#december-22-2026-seven-models-on-one-4096-token-prompt) |
| Is Qwen4 faster than oMLX on a long tool call? | [Matched 65,536-token comparison](archive/engine-audit.md#matched-65536-token-comparison) |
| How does Muse Glimmer do in a real coding session? | [OpenCode replays](muse-glimmer-engines.md) |
| How much memory does each model need? | [Planned and measured memory](memory-planning.md#calibration-m5-max-48-gib-december-20-2026) |
| How do I measure a change? | [Benchmark acceptance](benchmarks.md#how-to-claim-a-result) |

## How correctness is checked

Most families are compared with an independent implementation. Their drafted, reused and restored output is then compared with their own plain, fresh runs. The guides give the references and results for [Gemma 4](google-models.md), [Mistral 5 NemoChonk](nemochonk.md), [Muse Glimmer](muse-glimmer.md) and [LFM3](lfm3.md). Nemotron Cascade-3 and Qwen3.8 27B matched mlx-lm on [three prompts each](archive/status-2026-12.md#what-runs). Inkling-2 [matched mlx-vlm](experiments.md#december-22-2026-inkling-2-against-mlx-vlm) within rounding on three prompts, judged by a 32-bit run on the CPU.

For Qwen4, keep three comparisons separate.

- **Python reference, bit for bit.** `tests/reference/` holds the runner the engine was ported from, as a test oracle. It takes MLX's masked attention plan, which the engine now replaces past 2,051 keys (`--masked-attention` restores it), so parity holds with that plan. Parity tests compare each C graph with it op for op, then compare output tokens and every state buffer. This covers decode, MTP with both verifiers, and prefill chunks of 1–2,048 rows, dense and sparse, verified to 32,771 keys.
- **Pinned oMLX (`9f86abb`), for accuracy.** `tools/check_accuracy.py` judges logits and per-layer error against oMLX's own differences across chunk sizes. BF16 KV [passed at every length tested](archive/engine-audit.md#precision-choice). NVFP4 exceeded the KL limit at 12,000 IDs with 2,048-row chunks. Passing allows some disagreement on greedy IDs.
- **Server state, exactly.** Reused, parked and save-point state must give the same output IDs as a fresh engine with the same chunk boundaries. Replaying the rows in a different batch size can change them. The draft statistics must match too, except after prefix reuse, which is checked within 0.15 of fresh acceptance. Tokenizer and chat rendering are checked against the checkpoint's Python. [Server tests](server.md#tests)

## Next

This is the only list of open work. When an item ships or is dropped, delete it here and record the result in [experiments](experiments.md). Codes such as `G2` are rows in [speedup candidates](speedup-candidates.md), which has the evidence.

### Models and features

- **Gemma 4.** Extend the [checks](google-models.md) to longer tool conversations and more media. Time copied drafts on and off, sustained generation, and the first tool call on long prompts. 31B Dense has only had its config and kernels tested. Bring [E2B and E4B](google-models.md#e2b-and-e4b) prompts closer to mlx-lm, which reads 4,096 tokens [1.6 to 2.3 times as fast](experiments.md#december-23-2026-gemma-4-e2b-and-e4b). Test E4B's saved conversations, and add the image and audio encoders of both. Run published files with [other widths](google-models.md#weight-formats), which have only been tested as converted copies, and time the 26B-A4B in LM Studio's layout.
- **Contexts past 131,200 positions.** Nemotron-H and Qwen3.5 run to 262,144. Gemma 4 26B-A4B itself [missed a fact](experiments.md#december-23-2026-contexts-past-131200-positions) at 140,000 IDs, so decide whether a longer limit is any use there, and find out why its long prompts took longer than in mlx-lm. Muse Glimmer, Inkling-2 and NemoChonk have no blocker on paper. Qwen4 needs [code changes](memory-planning.md#longest-context) first.
- **Mistral 5 NemoChonk MLX files.** Run the whole [oQ4e export](nemochonk.md#mlx-files) on a Mac with 96 GB or more, compare it with the FP32 oracle and measure its speed. Only a cut of five blocks has been run.
- **Mistral 5 NemoChonk.** Find a prompt where sparse and dense attention differ enough to check the key selection. Then add the MTP head, then the vision encoder ([steps](nemochonk.md#next-metal)).
- **Muse Glimmer images and video.** Load the vision tower, adapter and projection from shard 4, which stay [unmapped](muse-glimmer.md#checkpoint-format-fractional_q4) today.
- **Muse Glimmer MLX files.** Run a file with F16 scales, an 8-bit one and one with a top-level head on [real weights](muse-glimmer.md#mlx-affine-checkpoints). Accept groups of 128, which the kernels already pass. Then measure a shorter assistant vocabulary with an MLX head on prompts past 4,096 IDs.
- **Qwen3-TTS.** Clone a voice from a clip plus its transcript, which should sound closer than [the clip alone](qwen3-tts.md). Then decide whether Qwen3-TTS replaces Supertonic 2. ONNX Runtime stays optional, and a Metal port of Qwen3-ASR is [deferred](speech.md#removing-onnx-runtime).
- **Speech voices.** Use Qwen3-TTS in live chat, which `quench-speech --listen` [can't do yet](speech.md#choose-a-voice). Let the server register more than two speech models (`MAX_VOICE_MODELS`), so that Supertonic 2 and the Base and CustomVoice versions of Qwen3-TTS are available together.
- **Silence in speech recognition.** Qwen3-ASR turns a silent part into "The.", so a long quiet stretch [adds stray words](experiments.md#december-22-2026-speech-recognition-for-clips-over-30-s). Skip parts without speech.
- **ONNX Runtime outside Homebrew.** Link `build/quench-speech` with the library path that the voice library already gets (`ORT_RPATH` in `mk/speech.mk`). Homebrew's copy is found without it.
- **ACE-Music.** Compare longer tracks on the [real weights](ace-music.md#validation-levels) with upstream, and listen for what each optional precision mode changes.
- **New formats and families.** The [shared decoder](runtime.md#shared-decoder) runs Qwen3, Llama 3 and GLM-4.7-Flash today. Compare and time [Llama 3.1 8B](experiments.md#december-23-2026-llama-on-the-shared-decoder) on it, and run [DeepSeek-R1-0528-Qwen3-8B](experiments.md#december-22-2026-qwen3-on-the-shared-decoder) against its FP32 reference: it uses YaRN, and names a scale the references ignore. [The plan](roadmap-models.md#shared-decoder-for-standard-language-models) covers more families and sets the order of work. Mixed-bit MLX affine beyond Muse Glimmer, Gemma 4, Qwen3.5 and the shared decoder, GGUF conversion and Laya are separate. The [specifications](roadmap-models.md) list what each one needs.
- **Qwen3.5 and Qwen3.8 MLX files.** Run published files with [other widths](server-api.md#qwen35-weight-formats), which have only been tested as converted copies. Then make prompts faster at 6 bits, where mlx-lm gave the 27B's first token 1.7 s sooner.
- **Looped GLMs.** Build the [loop engine](roadmap-models.md#glm-54) when a GLM with GLM-5.4's loop is released that fits a Mac.
- **Chat templates.** Qwen3, Llama 3 and GLM-4.7-Flash [run their checkpoint's own template](experiments.md#december-22-2026-running-a-checkpoints-own-chat-template), and new families will too. The older ones keep the renderers written for them. Decide whether Ornith, whose prompts are wrong today, and Gemma 4, whose renderer refuses some tool schemas, should switch although their prompts would change.
- **Schemas in the prompt.** Decide whether the server should show the model the `response_format` schema. Replies were [right 8 of 8 times with it and never without](experiments.md#december-22-2026-replies-held-to-a-json-schema-or-a-tool-call), but a client that sends it already would send it twice.
- **Forced replies on Muse Glimmer.** Under a schema or a required call, its grammar lets one thought follow another without limit, which kept [Inkling-2](experiments.md#december-23-2026-forced-replies-on-inkling-2-with-thinking-off) from ever making a call. Glimmer made its call on the one prompt tried. Allow a single thought if another prompt makes it repeat itself.
- **Larger Gemma 4 models after a tool result.** With thinking off, the grammar of a [structured reply](server-api.md#structured-replies) still allows a thought there. The 12B and 26B-A4B didn't use it on the one prompt tried. Try more, or leave it out as for E2B and E4B.
- **DSpark under a schema.** Run `tests/constraint_gpu.py` on an Inkling-2 checkpoint with its DSpark draft. Single [schema replies and tool calls](experiments.md#december-23-2026-forced-replies-on-inkling-2-with-thinking-off) came out right on the live server.
- **Import from the Hub.** Inspect a checkpoint before downloading it, quote its disk and memory cost, and convert weights that can't be used as they are ([plan](runtime.md#import-and-planning-goals)).
- **Second client's conversation under `--preempt`.** Park a finished conversation before a paused reply resumes. Today the next request [reads its whole prompt again](experiments.md#december-22-2026-two-clients-with-and-without---preempt). Then measure again whether `--preempt` should be the default.
- **Ignored request fields.** `/v1/chat/completions` still ignores some fields it doesn't support without saying so. List them, then follow each one or refuse it by name.
- **Gemma 4 tool schemas.** A tool with a property that has no string `type` gets a 400, which some clients' tools run into.
- **Two stale tests.** `make mistral5-chat-test` has 15 mismatches with its reference, and `tests/dust_server_test.py` expects a capability list without `repetition_penalty`. Find out for each whether the test or the server is wrong.
- **Abandoned pictures and videos.** One that has started runs to the end after its client left. Stop it between steps, and clean up what `quench-media` and ffmpeg leave behind.
- **Failed tools on `/v1/messages`.** Show the model a `tool_result`'s `is_error`, in each family's own form.
- **Images in tool results.** `/v1/messages` refuses a `tool_result` that holds an image, which an agent sends after reading a picture.
- **Server privacy.** Keep a video request's prompt out of the process list and its pictures out of `/tmp` ([what the server exposes](../SECURITY.md#what-the-server-exposes)).

### Speed

- **GLM-4.7-Flash prompts.** They [take half the time they did](experiments.md#december-23-2026-faster-glm-prompts), and now start sooner than in mlx-lm. Attention still grows with the square of the length. Profile a chunk by kernel before trying more.
- **Qwen4 passes, against Splash.** On the same weights and draft, [Splash 1.9.1](experiments.md#december-22-2026-splash-on-the-same-qwen4-coding-requests) wrote 1.4 to 2.2 times as fast, mostly because a pass takes it 12 to 13 ms and Quench 20 to 21. Each extra row costs Quench more: 12.8 ms at three rows and 20.0 at eight with [oQ4](experiments.md#december-21-2026-qwen4-hyper-connection-kernels-and-draft-width), against 9.2 and 12.3. [Matrix units from seven rows](experiments.md#december-22-2026-matrix-units-for-qwen4-from-seven-rows) since took 7 to 11% off eight-row passes, and [fused 4-bit shared experts](experiments.md#december-23-2026-fused-4-bit-shared-expert-kernels-for-qwen4) raised `4bit-text` coding throughput by 23 to 65%. A [profile of whole passes](experiments.md#december-22-2026-qwen4-graph-replay-and-a-full-verification-profile) found no single large cost in the rest. [Two-step hyper-connections](experiments.md#december-22-2026-two-step-hyper-connections-for-qwen4), scalar-norm hyper-connections, and 3-to-8-row routed-expert deduplication were not faster; routed-expert deduplication saved 13% at 16 rows. Next, test 16-row verification (combining deduplicated Q4 routed experts with the existing 16-row matrix-unit tiles). Derive any change from our own profile, not from Splash's code.
- **Coding on Qwen4 and Muse Glimmer.** The [coding requests](experiments.md#december-22-2026-coding-requests-on-qwen4-and-muse-glimmer) show where each one waits. [Copied drafts with 32 to 128-row bulk blocks](experiments.md#december-23-2026-copied-drafts-and-wide-bulk-copy-verification-for-muse-glimmer) raised Glimmer's `edit` speed by 19% alongside DFlash-2 (and up to 3× without it). Remaining time lost: Glimmer's prompt reading in BF16 (`G2` below shortens it), Glimmer's 47 to 60 ms passes when few drafts are accepted, and Qwen4's three- and four-row passes on reasoning and prose. Repeat `tools/coding_bench.py` before and after a change.
- **Qwen4 drafts.** A better draft model is the largest lead left: r12 [doubled tool-call decoding](experiments.md#december-21-2026-qwen4-dflash2-draft-models). [Cheaper drafts and draft trees](experiments.md#december-21-2026-cheaper-qwen4-dflash2-drafts-and-draft-trees), [hyper-connection kernels and the width rule](experiments.md#december-21-2026-qwen4-hyper-connection-kernels-and-draft-width) are closed.
- **Qwen4 kernels.** The 8-bit projections and the 4-bit expert products take the most time in both decode (`Q1`) and prefill (`Q3`, [per-dispatch profile](archive/engine-audit.md#prefill-profile)). Six prefill trials moved a 65,536-ID request by 0–3% each, so this needs a new idea. Retest full output IDs, attention boundaries, tool latency and copy throughput.
- **Qwen4 settings when warm.** Chunk size and row limits were chosen from cooled launches. Uncooled 65,536-ID runs took up to 23 s against 11.5 s cooled ([intermediate chunks](archive/adapter-qualification.md#qwen4-intermediate-prefill-chunks)). Check that the same settings win at fair thermal state.
- **Qwen4 decode after large chunks.** Plain decode ran at 83–86 IDs/s after 512- and 2,048-row chunks and 91–93 after 8-row chunks, in different thermal states ([report](native-engine.md#in-the-engine)). Repeat it cooled before treating it as real.
- **Muse Glimmer 8-bit prompts (`G2`).** `--prefill int8` is [an option](int8-prefill.md) that starts replies to long prompts about 1.4 to 1.5 times sooner, with scores 0.45% worse on four replies. Before making it the default, repeat the 24 [evaluation tasks](muse-glimmer-engines.md#completed-tasks) and an OpenCode session on it. MLX files of the model still read prompts in BF16.
- **Muse Glimmer long histories (`G6`).** Replay both [preview policies](muse-glimmer-engines.md#keeping-long-histories-stable) on the same 30 requests and check tool accuracy before changing the OpenCode hook.
- **Muse Glimmer reasoning drafts.** Reasoning accepts fewer drafts than tool calls: 1,219 of 1,870 reached slots against 1,198 of 1,253 ([assisted path](muse-glimmer.md#checking-the-assisted-path-on-opencode)). Try a separate confidence threshold for reasoning.
- **Mistral 5 NemoChonk (`O2`, then `O1`).** Decode once ran at 34–37 IDs/s and later at 63–66, and the cause was never found. Explain that first. Then check matrix-unit prefill tiles on a near tie against the CPU oracle: they are over twice as fast as the [row kernels](experiments.md#december-19-2026-projections-with-the-row-kernels-bits) but changed an output ID.
- **Nemotron-H past 140,000 IDs.** Lightning goes from 127 IDs/s at 8,148 IDs to 40 at 262,092. Profile a decode step at both lengths, cooled, to see [how much of that is attention](experiments.md#december-23-2026-ideas-from-three-long-context-papers) before trying to read fewer keys.
- **Gemma 4 decode kernels (`O8`).** They [missed two accuracy limits](experiments.md#december-22-2026-gemma-4-decode-kernels) on raw text and shipped as an exception. Compare them and the row kernels with FP32 on more texts, to see whether a small loss is real. They do not run 5 and 6-bit files yet, though the products they share with Qwen3.5 now read those widths. Time copied drafts on them.
- **5 and 6-bit files on the shared decoder.** Qwen3.5's decode kernels now read these widths, but `src/decoder_config.c` still uses them only for BF16, 4 and 8 bits. Files with F16 scales need their own versions first.
- **LFM3-VL drafts.** Three [draft ideas](experiments.md#december-22-2026-lfm3-vl-and-its-dflash2-draft) are untested.
- **Dust 9B prefill (`O6`).** Its BF16 projections still use the row kernels. A matrix-unit version is the remaining lead.
- **Model switching (`O3`).** Opening Qwen4 takes 0.50 s, but a switch over HTTP takes 4.65–5.47 s. Time each phase of one switch.
- **When a workload needs them.** Trellis prefill that expands each layer once per chunk (`Q4`), and lossless packing of Glimmer's weights (`G8`).

### Memory and hardware

- **Planner calibration.** Measure Qwen4's scratch for every tail width on the real checkpoint, and at full 64K and 128K contexts. Add `plan_probe` rows for Qwen3-TTS and Nemotron Decision ([calibration](memory-planning.md#calibration-m5-max-48-gib-december-20-2026)).
- **Other Macs.** Recheck the [M1 Max failure](https://github.com/DeeStiz/quench/issues/51#issuecomment-8018645960) with [model-free qualification](hardware.md#check-metal-kernels) and [the diagnostic report](commands.md#diagnose-a-model). Get the [test](testing-other-macs.md) run on M1–M4 and M6. Then choose Qwen3.5's prompt kernels from the speeds it reports, not from the chip's family, and decide whether other models need [prompt kernels without tensor operations](hardware.md#kernels-with-tensor-operations).
- **Not measured yet.** SSD KV spill and [oQ6](qwen4.md#what-oq6-could-fit-on-48-gib) have no recorded run. Keep them out of supported configurations until they do. (Software-unpacked FP8 indexer keys for Qwen4 were [measured and dropped](experiments.md#december-23-2026-qwen4-lightning-indexer-pooling-fusion-fp8-bank-and-2-pass-block-selection) on M5 Max.)
