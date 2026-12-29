# Talk to Quench

On Apple Silicon, `quench-speech` can listen for questions or read a WAV file. For English conversation it uses [Qwen3-ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) to transcribe each turn on CPU, then asks Qwen4 on the [local server](server.md) for an answer. A separate voice speaks the reply. Both Supertonic 2 TTS and Qwen3-ASR 0.6B can also be served directly by [`quench-server`](server.md) via dynamically loaded `build/quench_voice_lane.dylib` (`--tts-model`, `--asr-model`, `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`) on CPU/ONNX with zero GPU contention.

## Start a conversation

Check that `Qwen4-35B-A3B-abliterated-oQ4-mtp` appears in `http://127.0.0.1:8090/v1/models`. Install the transcription model once with Python 3.15, NumPy and curl. Supertonic is optional.

```sh
brew install onnxruntime
ASR="$HOME/models/qwen3-asr-0.6b-onnx-int4"
python3.15 tools/fish_voice_pack.py --asr "$ASR"
python3.15 tools/fish_voice_pack.py --fast "$HOME/models/supertonic-2-quench"
make build/quench-speech
build/quench-speech --mic-check --headphones
build/quench-speech --listen --headphones
```

Allow microphone access when macOS asks. Use `--headphones` with earbuds or a headset. For speakers, omit it on both commands to enable Apple voice processing for echo cancellation. If that fails to start, switch to headphones. The level check prints duration and RMS only. It never opens a model or saves audio.

Wait for “Listening”, speak, then pause for about two thirds of a second. Speak again to cut off a reply. Ctrl-C ends the session. Check the `Heard:` line if an answer seems wrong. You can correct it on your next turn. The client keeps the last 12 rendered exchanges in memory, dropping whole pairs above 16 KiB of UTF-8 text. A reply interrupted during playback can still be in that history. Live mode writes no recordings. Transcribed turns send text and recent context to the loopback server on port 8090, which can switch its active model and retain its normal inference cache. Direct Gemma sends audio and at most one prior exchange. Standalone Fish stays in this process.

| Command after `build/quench-speech` | What it does |
| --- | --- |
| `--listen` or `--qwen --listen` | Qwen3-ASR and Qwen4 with thinking enabled. Use `--no-think` to skip reasoning. |
| `--model ID --listen` | Use the exact ID of another registered chat model. Add `--think` if supported. |
| `--gemma --listen` | Qwen3-ASR and Gemma 4 with thinking off. Falls back to direct audio with a warning if ASR cannot load. Add `--smart` to require transcription or `--direct` to bypass it. |
| `--transcribe "$ASR" question.wav` | Print the English transcript without starting a chat or loading a voice. |
| `--qwen --text-only question.wav` | Print the transcript to stderr and the answer to stdout. Omit `--text-only` and add an output WAV path for speech. |

Use `--asr DIR` to select a different install location. Gemma file mode uses direct audio unless you request `--smart`, `--asr DIR` or a thinking option. A trailing prompt adds instructions for transcribed chats. [The chat client](../src/speech_chat.m) requests up to 1,024 tokens with thinking enabled. If the server hits that limit it retries once with thinking disabled and 256 tokens. It skips incomplete responses and only reads final answer content.

[The recognizer](../src/qwen_asr.c) targets the pinned [merged INT4 export](https://huggingface.co/rhasspy/qwen3-asr-0.6b-onnx-int4-merged/tree/ec5f412eea0d323cd598382c9396a7aaf67149a3) (about 785 MB). It uses centered log-mel features at 16 kHz and the English prefix, with up to 256 generated tokens per utterance. The encoder, decoder and embedding table stay loaded. The decoder cache resets on every utterance. See also the [reference handler](https://github.com/OHF-Voice/wyoming-faster-whisper/blob/main/wyoming_faster_whisper/qwen3_asr_handler.py).

[Live input](../src/speech_live.m) runs at 16 kHz after conversion. The [turn detector](../src/speech_turn.h) uses energy and a running background estimate. It starts after four loud 20 ms blocks, retains up to 240 ms of onset and ends after 640 ms of quiet or 30 seconds total. It can mistake noise for speech or split a long pause. This is acoustic detection. The separate Fish ATD model is not loaded.

A new onset stops playback and cancels an outstanding turn. A running kernel, encoder or voice graph can finish before cancellation takes effect. Only the latest pending turn is kept. Playback begins once the whole response is rendered. This is interruptible turn-taking, with no simultaneous streaming generation or strict realtime latency guarantee.

### How long recordings are transcribed

The recognizer takes at most 30 seconds at once. The server's `POST /v1/audio/transcriptions` accepts up to 120 seconds and [cuts](../src/speech_split.h) longer recordings into parts. Each cut goes in the middle of the quietest 300 ms in the last 10 seconds before the limit, which is normally a pause between sentences. The parts are transcribed one after another and the texts joined with a space. If someone talks through those 10 seconds without a pause, the cut can land in a word. A long silence can add a stray "The.", which the recognizer makes up. Six readings of a 79-second story [came back with 0 to 3 of 215 words wrong](experiments.md#december-22-2026-speech-recognition-for-clips-over-30-s) in about 8 seconds, using up to 4.2 GiB of memory.

## Choose a voice

The macOS synthesizer works without extra packages. For the neural voices install ONNX Runtime before building and use Python 3.15 with NumPy and curl for the download tool. Check the applicable model licenses first. The downloader verifies each pinned file, can resume at file boundaries and refuses to overwrite a mismatched file. Keep each model in its own directory.

```sh
brew install onnxruntime
python3.15 tools/fish_voice_pack.py --fast "$HOME/models/supertonic-2-quench"
S2="$HOME/models/fish-s2-pro-onnx"
python3.15 tools/fish_voice_pack.py "$S2"
make build/quench-speech
build/quench-speech --gemma --s2 "$S2" question.wav spoken.wav
```

| Voice | Selection and limits |
| --- | --- |
| [Supertonic 2](https://huggingface.co/Supertone/supertonic-2/tree/75e6727618a02f323c720cba9478152d4bc16ca4) | Automatic when installed as above. Use `--fast-voice DIR` for another location. About 263 MB, English F1 style, eight refinement steps. Intended for short English sentences. Falls back to macOS for unsupported characters, long lines or render errors. |
| [Fish Speech S2 Pro](https://huggingface.co/fishaudio/s2-pro) | `--s2 DIR` uses the [community ONNX export](https://huggingface.co/moonbox-dev/s2-pro-ONNX/tree/a7f9414bb417351a11a04b390b44b4dc6295fc27), about 4.2 GB. INT4 decoder, FP16 waveform codec and ten codebooks. Samples without a speaker reference, so the voice can change between replies. Allows 512 prompt tokens including formatting and up to 511 audio frames. Slower than conversational pace on the tested CPU. |
| [Qwen3-TTS 12Hz](qwen3-tts.md) (1.7B / 0.6B, Base & CustomVoice) | Served by `quench-server` as `qwen3-tts` and by `build/quench-tts`, not yet by `quench-speech`. Runs on Metal for voice cloning (Base) or named speakers (CustomVoice, 24 kHz output). See [Qwen3-TTS](qwen3-tts.md). |
| macOS | `--system` selects an installed voice, preferring higher quality in the default locale. Also used when no neural voice is installed. |

S2 Pro follows [Fish’s rank mask](https://github.com/fishaudio/fish-speech/blob/0f8a12e8a651062fdee9c33a894bdccd3a8513f1/fish_speech/models/text2semantic/inference.py#L96-L110) and the [export sampler](https://huggingface.co/moonbox-dev/s2-pro-ONNX/blob/a7f9414bb417351a11a04b390b44b4dc6295fc27/int4/pipeline.py#L53-L64). It keeps at most 30 ranks whose cumulative probability stays at or below 0.7, always retaining the first rank. The repeat retry uses 0.9. Temperature applies after filtering.

The [C sampler](../src/fish_voice.c) uses the ONNX Runtime C API on CPU for local graph execution. Both neural voices produce 44.1 kHz mono samples. The [Supertonic path](../src/supertonic.c) uses the model's bundled style. No mic audio conditions a voice. [Fish Realtime](https://github.com/fishaudio/fish-realtime) also describes a hosted voice service. These local voices do not access it.

## Answer a file or use Fish directly

```sh
FISH="$HOME/models/realtime1-mini-thinker-quench-q4"
build/quench-speech --fish "$FISH" question.wav fish-answer.wav
build/quench-speech --gemma --text-only question.wav
afplay fish-answer.wav
```

File input accepts mono or stereo PCM16 WAV at 8–96 kHz, up to 30 seconds and 16 MiB. Supply a fresh path for mono PCM16 output. File mode never opens the microphone or plays audio. Append a quoted prompt after the filenames or live options to change the task. Only complete replies are accepted.

Fish uses CPU by default. `--metal` moves the Thinker's text tower, expert routing, recurrent states, attention, and vocabulary projection to the GPU. The encoder continues to use Accelerate. Keep `fish.metallib` beside the executable. If a background Quench service already holds the GPU, pause consumers and drain requests first, then run one of the commands below in an exclusive window. Check server health before resuming clients.

```sh
quench-build gpu --consumers-paused -- build/quench-speech --fish "$FISH" --metal --listen --headphones
quench-build gpu --consumers-paused -- build/quench-speech --fish "$FISH" --metal --text-only question.wav
```


## Prepare Fish Realtime1-Mini-Thinker

Read the [Fish model card](https://huggingface.co/fishaudio/realtime1-mini-thinker) and [weight license](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/ef956067ef3ec89fc59d9391719b5472854d8a59/LICENSE) before downloading. The weights do not ship with Quench. The [converter](../tools/fish_pack.py) needs Python 3.15, NumPy and curl. It downloads about 72.36 GB and writes about 24.37 GB. Allow 32 GB free. It streams the source through memory, verifies each source shard's SHA-256 against its pinned Hugging Face LFS digest and saves a local checksum for resuming.

```sh
FISH="$HOME/models/realtime1-mini-thinker-quench-q4"
python3.15 tools/fish_pack.py "$FISH"
build/quench-speech --check "$FISH"
```

Use an empty directory. Rerun the same command after an interruption to verify completed shards and retry unfinished ones. To check the encoder separately, use `--audio-only` on the converter, then `build/quench-speech --encoder "$FISH" question.wav`. This fetches the final shard, which also holds the language head. The complete conversion can resume from there. The loader expects Quench's group-64 conversion, so pointing the CLI at the source BF16 directory will fail.

## Execution and limits

- The [pinned checkpoint](https://huggingface.co/fishaudio/realtime1-mini-thinker/tree/ef956067ef3ec89fc59d9391719b5472854d8a59) uses `fish_omni` schema 1. The [reader](../src/fish_model.c) maps the weight files, checks the configuration and tensor layout and uses the checkpoint's ByteLevel tokenizer. It keeps the audio encoder, dense matrices, router, shared experts and output head in BF16. Each 64-value routed expert group contains FP16 scale and minimum followed by 32 bytes of paired 4-bit codes, low nibble first. The one-layer MTP head is omitted.
- The [audio path](../src/fish_audio.c) takes raw samples at 16 kHz, computes non-centered 400-sample periodic Hann frames at a 160-sample hop, and uses 128 Slaney mel bins. It uses the fixed log floor from Fish's [companion frontend](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/86d58f08907d3c9f304eff936109f586516fb2d2/audio_mel.py) as an assumption. Three strided convolutions yield 13 vectors per second, rounding the last block up with silence. A 32-layer causal encoder attends to the current token and up to 255 earlier tokens. Its projection yields 2,048 channels.
- The [text path](../src/fish_text.c) inserts those vectors at audio pad positions between the Fish delimiters. It runs 30 Gated DeltaNet layers and 10 gated grouped-query attention layers with eight of 256 experts and one shared expert per layer. Recurrent state and KV use FP32. Both backends use greedy decoding and a closed thinking block, with 1,024 total positions including a 256-token reply budget. Each turn rebuilds state. A previous exchange that would crowd out the current request is omitted.
- The upstream card describes 262,144 positions, optional three-token MTP, thinking, structured calls and different sampling defaults for offline and live use. Those features are outside this path. The [GPU driver](../src/fish_gpu.m) binds the converted shards without duplicating their storage. The [kernels](../src/fish.metal) use FP32 activations. Floating point reduction order can change token selection.

## Removing ONNX Runtime

**Decision (December 21, 2026): defer the Qwen3-ASR Metal port.** Keep ONNX Runtime as an optional build-time dependency isolated to `build/quench-speech` and `build/quench_voice_lane.dylib`.

Re-evaluated December 21, 2026 against the December 17 baseline (read-only code inspection; no runtime re-benchmark). ONNX Runtime 1.32.0 from Homebrew (~62 MB with onnx, protobuf, re2 and abseil; MIT-licensed, so removal is about packaging and build simplicity, not licensing) is used only by `src/qwen_asr.c`, `src/fish_voice.c` and `src/supertonic.c` (via `src/speech_graph.h` and `src/speech_ort.h`). `src/voice_engine.c` has no ORT headers or `#ifdef FISH_ORT` guards, and `otool -L` confirms `build/quench-server` never links `libonnxruntime`. Porting Qwen3-ASR alone would not remove ORT while Supertonic 2 (ONNX-only weights) and Fish S2 Pro stay supported, and CPU ONNX avoids competing with chat and Qwen3-TTS for unified memory and GPU bandwidth.

| Model | Baseline (CPU, M5 Max, Dec 17) | Decision (Dec 21, 2026) |
| --- | --- | --- |
| Qwen3-ASR 0.6B | 0.36–0.53 s for a 4.44 s clip (0 GiB GPU) | **Defer Metal port.** Already fast with zero GPU contention. |
| Supertonic 2 | 4.44 s of speech in 0.18–0.19 s (0 GiB GPU) | **Keep on optional CPU/ONNX.** Weights exist only as ONNX (OpenRAIL-M); revisit retiring or porting only if ORT must go. |
| Fish S2 Pro | 2.37 s of speech in 44.13 s (one run) | **Do not port.** 4.6B parameters (~3–3.7 GiB GPU estimate) and the non-commercial Fish Audio Research License; stays on optional CPU/ONNX. |
| Qwen3-TTS 12Hz (1.7B / 0.6B, Base & CustomVoice) | Native Metal ([Qwen3-TTS](qwen3-tts.md)) | **Already ORT-free.** Uses its own Metal headroom check and admission gate outside `--gpu-budget-gib` ([stage d](qwen3-tts.md#stage-d-server-voice-lane)). |

**Building without ONNX Runtime.** `mk/speech.mk` gates `-DFISH_ORT` and `pkg-config --cflags libonnxruntime` on `pkg-config --libs libonnxruntime`, computes `$(ORT_RPATH)` from `pkg-config --variable=libdir libonnxruntime` for `build/quench_voice_lane.dylib`, and switches `VOICE_CONFIG` between `build/speech-onnx.stamp` and `build/speech-system.stamp` so the three optional objects rebuild whenever ORT is added or removed. When `libonnxruntime` is absent:
- `build/quench_voice_lane.dylib` links neither `libonnxruntime` nor `ORT_RPATH`, and still serves Qwen3-TTS cleanly because `qv_tts_open_voice` in `src/voice_engine.c` dispatches `qt_is_checkpoint(model_dir)` to `src/qwen3_tts_lane.c` before calling `fish_voice_open`.
- `src/qwen_asr.c`, `src/fish_voice.c` and `src/supertonic.c` pass `clang -std=c23 -Wall -Wextra -Werror -O2 -Iinclude -Isrc -fsyntax-only` cleanly without `-DFISH_ORT`. `qwen_asr_features` stays available unconditionally in `src/fish_audio.c`.
- Supertonic 2 and Qwen3-ASR stubs return `NULL` / `-1`, and `qv_tts_open_voice` / `qv_asr_open` report `"requires ONNX Runtime"`. Two minor quirks remain: `src/supertonic.c` becomes an empty translation unit under `#ifndef FISH_ORT` (accepted without `-Wpedantic`), and `src/fish_voice.c`'s stub prints `"Rebuild quench-speech with libonnxruntime installed to use neural voices"` to stderr even when loaded via `quench_voice_lane.dylib`.

**Revisit the Qwen3-ASR Metal port if:**
- Homebrew `onnxruntime` breaks on macOS or blocks updates;
- shipping self-contained, zero-Homebrew signed app bundles becomes a requirement;
- latency matters on longer clips, which the CPU recognizer takes [30 s at a time](#how-long-recordings-are-transcribed); or
- Supertonic 2 and Fish S2 Pro are retired so ORT can be dropped outright.

If revisited, scope is roughly four PRs and under 1 GiB of GPU memory (estimate): the audio encoder needs a strided 2-D convolution, exact-erf GELU, LayerNorm with bias and windowed bidirectional attention reproducing upstream's 100-frame chunks and 800-frame windows; the decoder is a dense Qwen3-0.6B (28 layers, 1,024 wide, 16/8 heads of 128, 151,936-ID vocab — sharing width and head geometry with the 5-layer Qwen3-TTS code predictor, though Qwen3-TTS's Metal driver caps vocab at 4,096 and Qwen3.5 kernels cover most dense ops). It would also need GPU admission outside `--gpu-budget-gib`, matching Qwen3-TTS, so an ASR turn never evicts the chat model.

## Verification

`make speech-test` runs CPU checks for Fish and Qwen audio features against NumPy, history eviction, response filtering, simulated interruptions, attention, projections, Q4 packing, corrupt downloads and CLI error handling. `make voice-lane-test` checks `build/quench_voice_lane.dylib` ABI without ONNX models; invoke `./build/voice_lane_test TTS_DIR ASR_DIR` directly to have Supertonic speak a phrase and a longer story for Qwen3-ASR to transcribe. `make speech-split-test voice-asr-test` checks where the server cuts long recordings and how it joins the parts, with a stand-in for the recognizer. `make portable-test` covers inventory and shared model-free checks. To try the same [public sample](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav) used in the Gemma tests, run the following after preparing Fish.

```sh
curl -fsSL https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav -o build/jfk.wav
build/quench-speech --encoder "$FISH" build/jfk.wav
build/quench-speech --fish "$FISH" build/jfk.wav build/fish-reply.wav \
  'Summarize what the speaker asks in one short English sentence.'
```

Check the actual answer against the recording. Nonzero audio vectors, a well-formed WAV and a successful process exit alone cannot establish speech understanding.

### Initial CPU check, December 14

On the 48 GiB M5 Max the 11-second WAV (SHA-256 `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`) produced 143 × 2,048 encoder features with RMS 0.3760756. Given the summary prompt above, the Fish reply correctly contrasted serving the country with expecting the country to serve the individual. The system voice produced 133,898 frames at 22,050 Hz (6.07 seconds, overall RMS 0.167). The Gemma client also produced an on-topic reply and a 5.41-second WAV. These are single-clip checks. The first cold Fish CPU run took roughly two minutes for the complete turn. Layer-ordered prefill now prints progress every ten layers to stderr.


### Live speech and Metal checks, December 14

- `make speech-test` exercises onset and end thresholds, brief noise, mid-turn pauses, duration caps, cancelled generation and interrupted playback. `build/speech_live_test question.wav` repeats the silent test with a short recorded question. The test substitutes the audio devices and backend. The two-second AirPods input check passed using `--headphones`. Apple echo processing failed to start on that route with error -10875. A physical speaker echo test and a human multi-turn conversation remain unverified.
- With the same 48 GiB M5 Max and converted checkpoint, Metal returned “Seven plus five is twelve.” and the same JFK summary as CPU. In separate fresh processes the short text-only check took 10.58 s, the short WAV-to-WAV run with Supertonic took 9.71 s, and the JFK text-only run took 11.40 s. These single observations include startup, with varying cache state. Swap usage stayed at 5,818 MiB with no thermal warning. They do not establish warm response latency or a speed ratio.
- Build `make build/fish_metal_test` and run `quench-build gpu --consumers-paused -- env MTL_DEBUG_LAYER=1 build/fish_metal_test "$FISH"` under the same exclusive conditions. Four input positions, one continuation and the repeated prefill matched CPU argmax IDs 236, 100, 236. Maximum relative L2 error in logits was 1.37e-6. Metal API validation reported no error.
- Standalone S2 Pro rendered “Seven plus five is twelve.” in 44.13 s including graph load, producing 2.37 s of clear speech. The Supertonic rendition lasted 2.29 s. Both were intelligible. These tests used ONNX Runtime 1.32.0, with no upstream voice parity claim.
- Gemma misheard a 1.53 s question and emitted emphasis markers with the earlier audio-first prompt. Placing a plain spoken-answer instruction first and padding each boundary by up to 200 ms recovered the expected answer. Padding never extends input beyond 30 seconds. Short utterances can still be misunderstood.

- In a silent two-turn replay, the detector extracted 23,360 samples from the same arithmetic question each time. From handing off each utterance to having complete Supertonic audio in memory, Gemma took 0.385 s then 0.398 s with the existing service. Fish Metal took 10.310 s then 1.019 s. These observations exclude setup, the 640 ms end-of-turn pause and playback. Repeating the same input can favor reuse. This checks the conversation handler and gives a timing example, without establishing general conversation speed.

### English conversation checks, December 14

- In a transcription comparison with seven synthesized questions and the public JFK clip, Qwen3-ASR preserved the intended meaning of all eight by manual inspection. Gemma sometimes answered instead of transcribing, returned no text once and heard “I meant thirty” as “I'm in thirty.” These clips do not measure accuracy on live microphone input.
- We used ten text prompts to check the answer model separately. The local servers ran one at a time, with 8,192 positions, greedy decoding, thinking off and 256 output tokens. Qwen3.5-4B-4bit missed the unequal weights question. Gemma 4 12B 4-bit missed the bat-and-ball and reverse discount questions. Qwen4 oQ4 answered both correctly (five cents and eighty dollars). With thinking enabled and 768 tokens for those two questions, Gemma corrected both, Qwen4 kept both correct and Qwen3.5 hit the limit twice. This small comparison informed the default.
- In a silent four-turn replay through the turn detector, Qwen3-ASR, Qwen4 with thinking and Supertonic, a quarter of twenty gallons became five gallons. Correcting the tank to forty changed the answer to ten. After a train timetable question, the assistant recalled the original and corrected sizes. All four replies produced non-silent 44.1 kHz audio in memory. This exercise excluded physical capture and playback.
