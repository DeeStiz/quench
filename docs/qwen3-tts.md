# Qwen3-TTS

[Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) turns text into 24 kHz speech in a voice cloned from a short reference clip. Quench is adding it as a native Metal voice-lane model in stages; this page records what the checkpoint is, the decisions taken, and what each stage verified.

| Stage | Status |
| --- | --- |
| a. Configuration, tensor layout, loader, `quench check` row, reference tool | done ([#233](https://github.com/DeeStiz/quench/commit/6f398fecd7761d56d5687bf735da2549237aa467)) |
| b. Talker and code predictor on Metal, teacher-forced parity | done ([below](#stage-b-talker-and-code-predictor-on-metal)) |
| c. Speaker encoder, codec decoder, tokenizer ([CPU](#stage-c-cpu)), `build/quench-tts` ([end to end](#end-to-end-quench-tts)) | done |
| d. Voice lane (`--tts-model`), GPU admission beside chat | done ([below](#stage-d-server-voice-lane)) |

## Checkpoints

```sh
M=~/models/Qwen3-TTS-12Hz-1.7B-Base
H=https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/resolve/main
mkdir -p $M/speech_tokenizer
for f in config.json generation_config.json merges.txt vocab.json tokenizer_config.json \
         preprocessor_config.json model.safetensors speech_tokenizer/config.json \
         speech_tokenizer/preprocessor_config.json speech_tokenizer/model.safetensors; do
  curl -fL -C - "$H/$f" -o "$M/$f"
done
build/quench check $M
```

`model.safetensors` (3.86 GB, SHA-256 `38fc7fc5…57c`) holds the talker, code predictor and speaker encoder in BF16. `speech_tokenizer/model.safetensors` (682 MB, SHA-256 `836b7b35…258`) is the 12 Hz codec in float32, the same file (same LFS object) as the separate [Qwen3-TTS-Tokenizer-12Hz](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz) repository, so one copy inside the model directory serves. The repository ships `vocab.json` and `merges.txt` but no `tokenizer.json`.

The family shares one layout, keyed by `config.json` (`src/qwen3_tts.h` reads every size):

| Variant | Talker | Code predictor | Voice |
| --- | --- | --- | --- |
| 1.7B-Base | 28 × 2048, FFN 6144, 16 Q / 8 KV heads of 128 | 5 × 1024, FFN 3072, input projection 2048 → 1024 | x-vector from a reference clip (speaker encoder, 2048 wide) |
| 0.6B-Base | 28 × 1024, FFN 3072 | 5 × 1024, no projection | x-vector (1024 wide); verified on official checkpoint (`2.26 GiB` Metal, `10.22 ms/frame`) |
| 1.7B-CustomVoice | as 1.7B-Base | as 1.7B-Base | nine named speakers as rows of the codec embedding; no speaker encoder; verified on official checkpoint (`4.13 GiB` Metal, `13.35–13.78 ms/frame`) |
| 0.6B-CustomVoice | as 0.6B-Base | as 0.6B-Base | named speakers, no projection; verified on official checkpoint (`2.24 GiB` Metal, `9.11 ms/frame`) |

All variants read text through a 151,936 × 2048 embedding and a two-layer SiLU projection to the talker width, emit 16 codebooks of 2,048 entries per 80 ms frame (12.5 frames per second) and share the codec.

## How it generates

1. **Prompt.** The text is wrapped as `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n` and tokenized with the Qwen2 byte-level BPE. Every talker input row is a text-side embedding (projected text token, or the projected `tts_pad`/`tts_bos`/`tts_eos` tokens) **plus** a codec-side embedding. The prefill is the three role tokens; then `tts_pad` rows (one fewer than the codec prefix) and `tts_bos`, added to the codec prefix `think, think_bos, LANGUAGE, think_eos, SPEAKER, pad` (`nothink, think_bos, think_eos` for language `auto`), where SPEAKER is the x-vector itself (Base) or a codec embedding row (CustomVoice); then the first text token plus `codec_bos`. That is 10 rows for English with a speaker.
2. **Talker.** A Qwen3 decoder (RMSNorm, Q/K RMSNorm per head, SwiGLU, grouped-query attention). The config declares interleaved multimodal rotary embedding with sections [24, 20, 20], but text-to-speech gives all three axes the same position, so it is ordinary rotary embedding over the whole 128-wide head (theta 10⁶). The final-norm state goes through `codec_head` (3,072 rows) to pick codebook 0.
3. **Code predictor.** For each frame a fresh 5-layer decoder reads two rows, the talker state and the embedding of codebook 0, then predicts codebooks 1–15 one at a time, each through its own embedding table (2,048 × talker width) and head. Its inputs go through a 2048 → 1024 linear layer when the widths differ.
4. **Next frame.** The talker's next input is the sum of the 16 codebook embeddings of the frame plus the next text row (streaming text: one remaining prompt token per frame, then `tts_eos`, then `tts_pad`). Generation stops at codebook-0 ID 2150.
5. **Codec decoder.** Per codebook, a lookup in `embedding_sum / max(cluster_usage, 1e-5)` (256 wide); codebook 0 and the sum of codebooks 1–15 each pass a 1 × 1 projection to 512 and are added. A causal convolution (kernel 3) widens to 1024, an 8-layer transformer (512 wide, 16 heads of 64, causal sliding window of 72 frames, layer scales, rotary theta 10⁴) runs at the frame rate, two transposed-convolution + ConvNeXt stages upsample 4×, and a vocoder of four Snake-beta / transposed-convolution blocks (rates 8, 5, 4, 3, channels 1536 → 96, each with three dilated residual units) produces 1,920 samples per frame, clamped to [-1, 1]. Upstream decodes in 300-frame chunks with 25 frames of left context.

Upstream's generation defaults (`generation_config.json`) sample both the talker and the predictor with temperature 0.9 and top-k 50, with a repetition penalty of 1.05 over earlier codebook-0 IDs; codebook-0 IDs 2048–3071 other than EOS are suppressed and EOS is blocked for the first two frames.

### Voice cloning

Base offers two modes. **x-vector** needs only the speaker encoder: an ECAPA-TDNN over a 128-bin log-mel (24 kHz, FFT 1024, hop 256, Slaney filters to 12 kHz, reflect padding of 384 each side, log with floor 10⁻⁵) with blocks of 512 channels (kernels 5, 3, 3, 3, dilations 1–4, Res2Net scale 8, squeeze-excitation 128), attentive statistics pooling and a final 3072 → 2048 layer. **ICL** additionally needs the reference transcript and the reference audio's codes from the codec *encoder* (a Mimi-style convolutional and transformer encoder with 32-level RVQ), which are placed in the prompt and decoded with the output, then cut off.

**Decision:** Quench implements x-vector cloning first. It needs no codec encoder and no reference transcript, so a single clip is the whole voice. ICL (better similarity, per the model card) is left for later and would need either a native codec encoder or reference codes prepared offline.

## Decisions

- **Not a chat family.** `src/model_family.c` is the registry of language-model families: each must have chat, provider-policy and adapter rows. A speech model has none of those, so Qwen3-TTS is recognised by its own `model_type` check (`qt_is_checkpoint`) in `quench check` and, in stage d, by the voice lane. `quench-server MODEL` and `quench-generate` keep refusing it as an unsupported chat model.
- **Self-contained Metal driver**, following the Fish thinker (`src/fish_gpu.m`): BF16 weights bound in place from the mapped file, float32 activations and KV, one command buffer per frame with on-GPU argmax or sampling so the 1 + 15 sequential steps of a frame do not each wait for the CPU. The token-engine adapters, scratch pool and chunked prefill are built around chat (prefix reuse, drafts, parking) and are not used.
- **Codec decoder tensors are copied** (float32, about 0.45 GB of the 682 MB file; the encoder half is not loaded).
- **Reference without upstream code.** `tools/qwen3_tts_reference.py` is an independent PyTorch model of the checkpoint written from the architecture above; it does not import the `qwen-tts` package. Running the upstream package as an oracle was not available in this environment, so the reference's correctness rests on its end-to-end transcription check below.

## Memory

`build/quench check DIR [--capacity FRAMES]` validates every tensor's name, dtype and shape against the config and plans one engine for `FRAMES` codec frames per request (default 2,048, about 164 s; at most 8,192). For 1.7B-Base on the 48 GiB M5 Max:

| Part | GiB |
| --- | --- |
| Talker file, bound in full | 3.59 |
| Codec decoder tensors, copied | 0.42 |
| KV, float32, 2,560 positions (2,048 frames plus 512 prompt rows) | 0.55 |
| Scratch: the streaming codec decoder's four block buffers, transformer rows and window (77 MiB, [stage c](#stage-c-cpu)), plus prompt rows | 0.12 |
| Total | 4.69 |

`quench check` reports 32.8 GiB of the 37.4 GiB working set left. These are planned figures, not measurements; stage d measures the engine beside the live chat model.

## Reference oracle

```sh
python3.15 -m venv build/venv
build/venv/bin/pip install torch numpy soundfile librosa transformers
build/venv/bin/python tools/qwen3_tts_reference.py --model $M --ref build/jfk.wav \
    --out build/qwen3_tts/ref1 [--sample SEED]
```

It runs on CPU in float32 (never MPS, which is GPU work outside a window) and writes the prompt IDs, the 24 kHz reference, its log-mel and x-vector, the prefill and trailing text rows, every talker logit row and final state, every predictor logit row, the codes, the codec transformer output and the waveform (`manifest.json` lists shapes). Torch 2.16 and transformers 4.57.3 install on Python 3.15; transformers is used only for the Qwen2 tokenizer.

Logits at step *t* depend only on the codes before it, so the native stages are checked **teacher-forced**: feed the reference's codes and compare each step's logits, rather than comparing free-running output that diverges after the first different choice.

## Accuracy

Reference, December 17, 1.7B-Base, `build/jfk.wav` (the public 11 s JFK clip, SHA-256 `59dfb9a4…860e`) as the voice, text "Hello from Quench. This voice runs natively on the Mac.", English:

- **Sampled** (`--sample 1`, upstream defaults): stopped by itself after 54 frames (4.32 s). Quench's Qwen3-ASR 0.6B (`build/quench-speech --transcribe`) returned the input text exactly.
- **Greedy** (argmax with the upstream processors): never emitted EOS in 600 frames. After "Hello from Quench." it repeated codebook-0 IDs (1281, later 1449) for the rest of the 48 s; the first 8 s transcribe as "Hello from Quench." Greedy decoding is therefore usable for teacher-forced logit parity but not for output; the engine samples like upstream by default.

## Stage b: talker and code predictor on Metal

`src/qwen3_tts_gpu.m` (Objective-C), `src/qwen3_tts.metal` and `mk/qwen3_tts.mk` (`build/qwen3_tts.metallib`) run both decoder stacks. The API is `src/qwen3_tts_gpu.h`: `qt_gpu_open` binds the model file, `qt_gpu_prefill` feeds float32 prompt rows (stage c builds them), and each `qt_gpu_frame` returns the 16 codes of one frame, or 1 at EOS. `qt_sampling_load` reads `generation_config.json`.

**Layout.** The whole `model.safetensors` mapping is one no-copy `MTLBuffer` (BF16, every tensor offset checked to be 8-byte aligned). Activations, both KV caches, rotary tables and logits live in one float32 buffer. Codes, uniforms, forced codes and the repetition mask live in one integer buffer. Kernels take element offsets in a small argument block, so the three buffers are bound once per command buffer and each dispatch only sets its pipeline and arguments. Every dimension comes from `qt_config`. `qt_gpu_open` refuses a `head_dim` other than 128 (fixed in the rotary and attention kernels) and vocabularies above 4,096. All four published 12 Hz Base and CustomVoice checkpoints (0.6B and 1.7B) meet both limits and run cleanly on Metal, including 0.6B's no-projection copy path.

**Kernels.** There are seven kernels, six dispatches per decoder layer:
- one matrix-vector kernel, a SIMD group per output row, 1 or 8 input rows per weight read, that also does:
  - the RMS norm of its input (the sum of squares accumulates in the same pass, so the norm costs no extra dispatch)
  - fused Q/K/V, with K and V written straight into the cache
  - gate·up with SiLU
  - an optional bias or residual add
- per-head Q/K RMS norm plus rotary embedding, from cos/sin tables computed on the CPU in double
- causal GQA attention, eight SIMD groups per head with an online softmax, merged at the end
- the final RMS norm
- an embedding gather that reads codes from the integer buffer
- selection

**One command buffer per frame:** talker head → codebook-0 selection → predictor (2 rows, then 14 single rows, each followed by its head and selection and the gather of the next input) → sum of the 16 codebook embeddings plus the text row → talker step → final norm. That is 682 dispatches and no CPU round-trip. A 1024-thread threadgroup runs selection. It applies the repetition penalty (a bit mask of earlier codebook-0 IDs that the CPU updates between frames), the suppression of IDs 2048–3071 except EOS, and the EOS block for the first two frames. Then it takes the argmax (lowest ID on ties) or samples: temperature, exact top-k by a 32-step binary search on order-preserving keys (ties to the lower ID), softmax, and an inverse-CDF draw in ID order against a uniform from a seeded xoshiro256** on the CPU. A forced code overrides the result after the same work, so teacher-forced frames cost the same as free-running ones. At EOS the GPU still runs the rest of the frame; the position and history do not advance and the request ends.

### Verification

```sh
make build/qwen3_tts_talker_test
quench-build gpu --consumers-paused -- make qwen3-tts-talker-test MODEL=$M QT_REF=DIR   # DIR holds sample1/ and ref1/
```

`tests/qwen3_tts_talker_test.c` fails above a relative L2 of 1e-3. Results on December 17, 1.7B-Base, against the reference dumps described above (`sample1`: `--sample 1`, 54 frames; `ref1`: greedy):

| Check | Result |
| --- | --- |
| Teacher-forced, 54 frames + EOS row: talker final-norm state, max relative L2 | 2.5e-6 |
| Teacher-forced on `ref1`, 600 frames (positions 10–609) | state 2.5e-6, talker logits 1.0e-6, predictor 5.0e-6; every argmax equal (600/600 talker, 600/600 per group) |
| Talker logits (55 rows) | 1.0e-6; argmax 55/55 |
| Predictor logits (54 × 15 rows) | 3.8e-6 (worst group); argmax 54/54 in every group |
| Free-running greedy vs `ref1` codes, 40 frames | all 640 codes identical |
| Sampled (generation_config.json, seed 1) | EOS by itself after 77 frames (6.16 s); all 1,233 choices match a CPU recomputation from the returned raw logits and uniforms |
| Sampled codes decoded with the reference codec (`tools/qwen3_tts_reference.py`'s `codec_decode`, CPU) and transcribed with `build/quench-speech --transcribe` (Qwen3-ASR 0.6B) | "Hello from Quench. This voice runs natively on the Mac." exactly |
| `MTL_DEBUG_LAYER=1` (`MTL_DEBUG_LAYER_ERROR_MODE=assert`), teacher-forced `sample1` and the sampled run (not the greedy run) | no validation errors; same error figures and the same 77-frame sampled output |

The sampled run differs from the reference's 54 frames because torch's generator cannot be reproduced; the check is that every draw is the one the algorithm defines.

Not covered: prefills over 128 rows (the chunked path) and teacher-forced PyTorch reference parity on 0.6B/CustomVoice (which passed end-to-end CLI, HTTP streaming, and Qwen3-ASR transcription checks on December 21, 2026).

### Speed and memory

48 GiB M5 Max (614 GB/s), live server stopped by `quench-build gpu`, medians over frames 5–39 of the greedy run and 3–76 of the sampled run:

| | Wall | GPU |
| --- | --- | --- |
| Frame, greedy | 13.0 ms | 12.7 ms |
| Frame, sampled | 13.2 ms | 12.9 ms |
| Real-time factor (80 ms of audio per frame) | 0.16–0.17 | |
| Prefill, 10 rows, first in the process (four processes) | 0.28–1.13 s | 18–27 ms |
| Prefill, 10 rows, warm | 19 ms | 18 ms |
| Encoding one frame's 682 dispatches on the CPU | 0.19 ms | |

- A frame streams about 5.3 GB of weights: 2.8 GB for the talker step and 15 × 0.16 GB for the predictor. At 12.7 ms that is about 420 GB/s, 68% of peak. That is close to what Quench's chat decode reaches with similarly sized dependent steps (360–500 GB/s, [baseline](archive/baseline.md)).
- **First-prefill wall time is unattributed.** Across four processes it took 1,084, 980, 1,129 and 279 ms, against 18–27 ms of GPU time; the warm prefill in the same process took 19 ms. Mapping the 3.6 GiB file into the GPU on first use is the likely cause, but this was not measured. This is about a second before the first frame. Stage d found the same cost after idle gaps and now pins the weights; see [Idle requests and pinned weights](#idle-requests-and-pinned-weights).
- **Depth.** Teacher-forced over `ref1`'s 600 frames, the median was 14.0 ms a frame and 14.1 ms over the last 50 (positions 560–609), in a separate window from the 13.0 ms runs. Attention over the longer cache is a small share at this depth; positions up to 2,560 were not timed.
- `MTLDevice.currentAllocatedSize` is 4.15 GiB with 2,560 positions, and it includes the no-copy file buffer: 3.59 GiB of weights plus 0.56 GiB of KV and scratch. That matches the plan above.

### Tried, dropped and not built

- **Selection cost.** Sampling (32-step key search, scans, draw) costs about 0.2 ms a frame over greedy for all 16 selections: 12.89 against 12.66 ms GPU. A sort-based top-k was not built.
- **Pre-encoded frames (indirect command buffers).** Not built. Wall exceeds GPU time by 0.3 ms a frame (2.6%), and encoding takes 0.19 ms of that.
- **Half-precision KV or activations.** Not built. Agreement is at 1e-6. Attention adds about 0.1 ms a frame between positions 300 and 600, so weight streaming dominates a frame.
- **Repetition mask on the GPU.** Not built. The mask changes only between frames, so the CPU sets one bit after each frame and the integer buffer carries it. Nothing waits on it.
- **Fewer dispatches.** Not measured separately. The fusions above were built in from the start, so there is no unfused baseline. The remaining gap to bandwidth is the predictor's small dependent steps: 34 dispatches per codebook over 1,024-wide matrices.

## Stage c (CPU)

The text, voice and codec stages run on the CPU in C with Accelerate (`src/qwen3_tts_cpu.h`): `src/qwen3_tts_text.c` (tokenizer entry point and prompt rows), `src/qwen3_tts_speaker.c` (WAV reading, resampling, log-mel, ECAPA-TDNN) and `src/qwen3_tts_codec.c` (codec decoder). Measurement showed no need for Metal: the decoder runs at about 15× real time on the CPU, leaving the GPU to the talker.

| API | What it does |
| --- | --- |
| `qt_text_open`, `qt_text_encode` | Plain-text IDs from the checkpoint's `vocab.json` + `merges.txt`, as `Qwen2TokenizerFast(text, add_special_tokens=False)` |
| `qt_prompt_build`, `qt_prompt_free`, `qt_voice_language` | Prefill rows, trailing text rows (then `tts_eos`) and the `tts_pad` row for a language (or auto) and an x-vector (Base) or named speaker (CustomVoice, with the dialect override) |
| `qt_wav_read`, `qt_resample` | Any PCM or float WAV, downmixed and resampled to 24 kHz |
| `qt_spk_open`, `qt_spk_mel`, `qt_spk_xvector`, `qt_spk_embed` | Log-mel and x-vector |
| `qt_codec_open`, `qt_codec_decode`, `qt_codec_reset` | Codes → 24 kHz PCM (and optionally the transformer output), streaming |

**Tokenizer.** `src/tokenizer.c` now also opens a directory with `vocab.json` and `merges.txt` but no `tokenizer.json`: it assembles the object `Qwen2TokenizerFast` builds from those files (NFC, the Qwen2 split regex, ByteLevel BPE, the added tokens of `tokenizer_config.json`) and loads it through the existing HuggingFace BPE path, with the plain format (chat refuses it). No second BPE was written.

**Prompt.** The text projection runs as two sgemms over float32 copies of the BF16 weights, which are converted on each call (unmeasured). The speaker row is the x-vector itself for Base and a codec-embedding row for CustomVoice. A dialect speaker replaces `chinese` or `auto` with its dialect's language row; an explicit other language is kept. `qt_language_id` does not offer dialect rows by name, so the override looks them up directly.

**Decision: the codec decoder streams with full causal state instead of upstream's chunks.** Every layer after the codebooks is causal: the convolutions pad on the left, the transposed convolutions cut their right overhang, and the transformer attends to the 72 frames up to and including the current one. So each causal convolution keeps its last dilation × (kernel − 1) input rows, each kernel-2s transposed convolution its last input row, and the transformer its last 71 rotated keys and values. Decoding frames in any split (one at a time for streaming, or all at once) then gives the same samples as one pass over the whole utterance, with fixed scratch: blocks of `QT_CODEC_BLOCK` = 25 frames, four buffers of the widest stage (48,054 × 96 floats) plus the transformer rows and window, 77 MiB in total whatever the length. Upstream's 300-frame chunks with 25 frames of context instead restart the transformer and the convolutions at each chunk. Emulating that chunking with the reference tool's decoder (an ad-hoc script calling its `codec_decode` on 325-frame windows and dropping the 25 context frames, not the upstream package) on the 600-frame greedy fixture gives output that differs from the single pass after frame 300 at 35.0 dB SNR (max 1.2 × 10⁻³; the first 300 frames are identical), while Quench's decoder matches the single pass at 107.8 dB. The memory plan now counts this scratch (`qt_codec_scratch_plan`): 0.12 GiB of scratch instead of 0.71.

Activations are time-major rows, so a causal convolution is one `cblas_sgemm` per kernel tap over rows shifted by tap × dilation, with no im2col. A transposed convolution with stride *s* and kernel 2*s* is two sgemms (current and previous input row) whose output rows are already the interleaved samples. Snake-beta is `vvsinf` plus vDSP; GELU is erf. The decoder copies its float32 weights into these layouts at open: 0.425 GiB, about 0.4–1.3 s depending on load.

### Accuracy

`build/qwen3_tts_cpu_test MODEL REFDIR --tokens tests/qwen3_tts_tokens.json --wav build/jfk.wav` against the stage-a dumps. It is `QT_REF=… QT_WAV=… make qwen3-tts-cpu-test MODEL=…`, a CPU goal. `QT_REF` and `QT_WAV` go in the environment because the build router accepts only a few `make` variables as arguments. Without `QT_REF` the goal runs only the model-free checks. Tolerances are set at least 10× above the measured error and well below anything audible or decision-changing.

| Stage | sample1 (54 frames) | ref1 (600 frames) | Check |
| --- | --- | --- | --- |
| Tokenizer | 20/20 strings, plus the reference prompt IDs | same | exact |
| Prefill / trailing / pad rows | max error 2.0e-6 / 1.4e-6 / 1.1e-6 (relative to the largest value: 1.3e-7, 1.5e-6, 1.6e-6) | same | < 2e-4 relative |
| Prefill, `--language auto` (9 rows; dump from `tools/qwen3_tts_reference.py … --language auto --max-frames 2`) | max error 2.0e-6 | | < 2e-4 relative |
| Log-mel (natural log) | max 2.2e-3, 105.1 dB | same | > 90 dB and < 5e-3 |
| x-vector from the reference mel | max 1.9e-6 (1.2e-7 relative), cosine 1.00000000 | same | < 1e-3 relative |
| x-vector from Quench's mel | 126.5 dB, cosine 1.00000000 | same | cosine > 0.99999 |
| x-vector from `jfk.wav` (16 kHz) resampled by Quench | cosine 0.999965 (librosa's 24 kHz signal vs Quench's: 80.1 dB) | same | cosine > 0.9999 |
| Codec transformer output | max 1.1e-7 (7.7e-7 relative), 120.9 dB | 119.6 dB | < 1e-3 relative |
| Waveform | max 8.9e-6, 106.8 dB | max 6.6e-6, 107.8 dB | > 50 dB |
| Streaming in pieces of 1–9 frames vs one call | max 4.4e-6 | max 4.6e-6 | < 1e-5 |

The log-mel error (vDSP's FFT here, torch's in the reference, both float32) does not reach the x-vector: from Quench's own mel it still has cosine 1.00000000.

The tokenizer cases (`tests/qwen3_tts_tokens.py`, which writes `tests/qwen3_tts_tokens.json` with transformers' `Qwen2TokenizerFast` in the venv) cover contractions, numbers, punctuation runs, decomposed accents (NFC), tabs and CRLF, leading and trailing spaces, Chinese, Japanese, Korean, Cyrillic, Arabic, emoji with ZWJ sequences and skin tones, a URL and an empty string. Strings that spell special tokens are not covered: the reference tokenizer knows only `<|endoftext|>` as special, and plain text never needs them.

The model-free part checks:
- the language and dialect rules on a synthetic CustomVoice config;
- resampling of a 1 kHz sine from 16 to 24 kHz (max error 3.3e-6) and removal of a 15 kHz tone going from 48 to 24 kHz (residual 1.3e-5);
- stereo downmix;
- the log-mel frame count and the mel band of a 3 kHz tone (band 77).

**Verified against official checkpoints (December 21, 2026):** `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (`5d839924`, SHA-256 `180b3b10…`), `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (`0c0e3051`, SHA-256 `38b1d597…`), and `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (`85e237c1`, SHA-256 `bc3c7e78…`) share the exact `speech_tokenizer/model.safetensors` codec (`836b7b35…`). All three passed `qwen3_tts_config_test`, `quench check`, end-to-end CLI streaming, live HTTP `/v1/audio/speech` streaming (`0.047–0.059 s` warm first-audio chunk), and Qwen3-ASR transcription on the 48 GiB M5 Max. Named speakers (`aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee`, `uncle_fu`, `vivian`), invalid-speaker `400` listing, OpenAI `"alloy"` fallback, and `dylan` with `language: "auto"` on Chinese input all passed; `0.6B-CustomVoice` ran with no `--tts-voice` flag.

### Speed

M5 Max CPU, measured while other agents' builds kept the load average at 11–16:

| Step | Time |
| --- | --- |
| Codec decode, 600 frames (48 s of audio) | 3.23 s: 67 ms per audio second, 0.067 × real time |
| Codec decode, 54 frames | 60–110 ms per audio second, depending on load |
| First frame of a streamed decode (one frame, 80 ms of audio) | 13–16 ms |
| Log-mel of 11 s | 1.2 ms |
| x-vector of 11 s | 38–42 ms |
| Weight copy at `qt_codec_open` | 0.4–1.3 s |

In a profile of three 54-frame decodes (816 ms in total), the vocoder convolutions took 536 ms, or two thirds. That is 1.1–1.4 TFLOP/s in each block (48·C² FLOP per output row for the three residual units), and the narrow 96-channel block is only slightly slower than the 768-channel one. The rest: transformer 68 ms, upsamplers and the first convolution 69 ms, transposed convolutions 84 ms, Snake 57 ms.

### Tried and dropped

- **Single-threaded Snake (dropped).** With one `vvsinf` call per whole buffer, Snake took 207 of 977 profiled ms (21%) on three 54-frame decodes. Splitting rows across up to eight GCD workers cut Snake to 57 ms and the total to 816 ms, which is 75 → 63 ms per audio second from the profile totals.
- **Upstream chunking (300 + 25 frames).** Replaced by the stateful decoder above: exact against the single pass instead of 35 dB after the first chunk, with 77 MiB of scratch instead of about 0.7 GiB.
- **im2col.** Not built. A materialised im2col for the 96-channel stage of a 325-frame chunk would be about 1.7 GB. Tap-wise sgemms over shifted time-major rows need no copy, and the narrow blocks already reach nearly the throughput of the wide ones.
- **Precomposing each codebook with its 256 → 512 projection.** Not done: it would double the codebook copies (32 → 64 MiB) to save two small sgemms per block.
- **Linear or box resampling** (as in `voice_engine.c` for 16 kHz ASR input). Not measured; replaced by a Kaiser-windowed sinc (24 zero crossings, β 9, cutoff 0.95 × Nyquist, polyphase table for rational ratios). That resampler reaches cosine 0.999965 against librosa's soxr resampling.
- **A float-angle sine in the unit tests.** `sinf` of a float phase near 10⁵ rad added −47 dB of phase noise and masked the resampler's stopband. The tests now use a periodic double phase.

## End to end: quench-tts

`src/qwen3_tts_engine.c` (`qwen3_tts_engine.h`) joins the stages for one request: text IDs and prompt rows on the CPU, the talker prefill and one Metal command buffer per frame, and the codec decoder on its own thread, which decodes whatever frames have arrived while the GPU works on the next ones. An optional callback receives each decoded block, so a caller can stream. `build/quench-tts` is the command:

```sh
make build/quench-tts       # also builds build/qwen3_tts.metallib next to it
build/quench-tts ~/models/Qwen3-TTS-12Hz-1.7B-Base --ref VOICE.wav --text "..." --out out.wav \
    [--speaker NAME] [--language english|auto] [--seed N] [--greedy] [--temperature T] [--top-k K] [--max-frames N] \
    [--stream] [--format wav|pcm]
```

Use `--speaker NAME` instead of `--ref VOICE.wav` for CustomVoice checkpoints, and `--out -` to stream audio to stdout (with the JSON timing line on stderr). The engine samples with `generation_config.json` by default (temperature 0.9, top-k 50, repetition penalty 1.05), because greedy decoding loops and does not stop (see [Accuracy](#accuracy)). With `--stream`, each decoded block is written as it finishes (for `--format wav`, seekable files patch the final RIFF/data sizes on close while unseekable outputs such as `--out -` keep `0xFFFFFFFF` sizes; `--format pcm` writes raw mono s16le samples). The command prints one JSON line of timings and warns when the frame limit cut the utterance short. Without `--max-frames` the limit is 40 + 8 frames per text ID ([stage d](#stage-d-server-voice-lane)).

### Measured

M5 Max 48 GiB, `quench-build gpu --consumers-paused` (server stopped), reference voice `jfk.wav` (11 s, 16 kHz), language English. Each run is a fresh process. Time to first audio counts from the start of the request (tokenizing) to the first decoded samples. It does not include loading or the x-vector.

| Text (IDs) | Seed | Audio | Frames | Total | Real-time factor | Frame | First audio | Qwen3-ASR transcript |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| "Hello from Quench. This voice runs natively on the Mac." (14) | 1 | 5.76 s | 72 | 2.04 s | 0.355 | 13.51 ms | 1.149 s (first process: 1.0 s prefill) | exact |
| same | 2 | 4.32 s | 54 | 0.89 s | 0.205 | 13.27 ms | 0.219 s | exact |
| "The quick brown fox … warm afternoon sun." (21) | 1 | 6.64 s | 83 | 1.29 s | 0.194 | 13.44 ms | 0.209 s | exact |
| same | 2 | 7.28 s | 91 | 1.40 s | 0.193 | 13.30 ms | 0.203 s | "naps" heard as "gnaps" |
| "Quench runs every stage … nothing leaves the machine." (37) | 1 | 13.28 s | 166 | 2.42 s | 0.183 | 13.49 ms | 0.240 s | "talker" heard as "tokenizer"; "," as "." |
| same | 2 | 13.84 s | 173 | 2.51 s | 0.182 | 13.48 ms | 0.219 s | "speaker encoder" heard as "speaker and coder"; "," as "." |

- Every run stopped on EOS by itself. GPU allocation was 4.15 GiB in every run.
- Frames take 13.3–13.5 ms with the codec decoding beside them, against 13.0–13.2 ms for the talker alone (stage b). The talker sets the pace: the codec needs about 5.4 ms per 80 ms frame on the CPU.
- Prefill was 0.13–0.14 s in all but the first process after the window opened, where it took 1.0 s. The talker alone measured 18–27 ms of GPU time for it (stage b). The rest is likely the first GPU touch of the mapped 3.6 GiB weights, which are no longer in the page cache. This has not been measured.
- The real-time factor counts the whole request, including the prefill. For streaming, the time to first audio matters more: 0.20–0.24 s warm.

## Stage d: server voice lane

`--tts-model qwen3-tts=DIR [--tts-voice WAV|SPEAKER]` serves a Qwen3-TTS Base or CustomVoice checkpoint through `POST /v1/audio/speech`, in the same voice lane as Supertonic (`build/quench_voice_lane.dylib`). The lane detects the checkpoint by `model_type`. It is `src/qwen3_tts_lane.c`, behind optional `qv_tts_*` symbols in `src/voice_engine.h`: a server built before them treats every TTS model as CPU.

- **Loading.** Nothing reaches the GPU at startup. The first request checks that this process's Metal allocations plus the plan (model file, KV and scratch: 4.26 GiB for 1.7B-Base) stay within the device's recommended working set. If they do not, the request gets 503. Otherwise the engine opens: 3.6 s for the first request in the measurement below, including the codec weight copy and the cold prefill.
- **Admission.** The engine stays outside the `--gpu-budget-gib` coordinator. The primary's coordinator estimate (1.25 × its 32.8 GiB of safetensors + 0.5 GiB = 41.5 GiB) already exceeds the 32 GiB default budget. So a speech lane counted there would evict the chat model on every request, and every chat request would evict it. Instead the server keeps a separate gate between GPU speech and image and video work (`heavy_begin`/`heavy_end`, `speech_begin`/`speech_end`). An image or video request stops new speech from starting, waits for speech already running, unloads the Qwen3-TTS engines and only then acquires its lane. Speech that arrives meanwhile waits until every image and video request has released, then reloads the engine. This also covers the LTX subprocess, whose memory the in-process headroom check cannot see. Chat model switches and reloads count the resident speech engine in their memory plan (`chat_fit`). When the model would not load cleanly beside it, they drain and unload speech the same way and hold it back until the new engine is open. A chat engine load and a cold speech engine load never overlap (`chat_load_begin`, `speech_begin`), and only one speech engine loads at a time. Each admission therefore sees the other's memory. Metal Decision requests (`acquire_decision`) count as chat loads for this purpose. They also unload resident speech when Decision, speech and the other lanes together would exceed the working set. The `/v1/models` byte counts are read without waiting for a running request. `/v1/models` reports `device: metal`, `streaming`, `sample_rate`, `variant`, `size` (when set), `speakers` (sorted array, CustomVoice), `planned_gib` and `resident_gib`.
- **Voices and speakers.**
  - **Base** requires `--tts-voice WAV` as the default reference clip. A request's `voice` selects `NAME.wav` beside it; missing names (such as OpenAI defaults like `alloy`) fall back to the default clip. Names outside `[A-Za-z0-9_-]` get 400. x-vectors are cached per voice, up to eight.
  - **CustomVoice** needs no `--tts-voice`. Because `--tts-voice` is server-wide, a value containing `/` or ending in `.wav` is ignored on CustomVoice and the lexicographically smallest speaker in `spk_id` becomes the default; a value matching a speaker name (case-insensitive) sets that default. Per request, `voice` selects a speaker (case-insensitive), OpenAI default names (`alloy`, `ash`, `ballad`, `coral`, `echo`, `fable`, `nova`, `onyx`, `sage`, `shimmer`, `verse`) fall back to the default speaker, and any other unknown name returns 400 listing the valid speakers.
- **Language.** Requests may pass an optional `"language"` string (default `"auto"`). Unknown languages are rejected with 400 before touching the GPU.
- **Streaming and formats.** `POST /v1/audio/speech` accepts `"response_format": "wav" | "b64_json" | "pcm"` and `"stream": true` (or `"stream_format": "audio"`). Streaming emits HTTP chunked `audio/wav` (with a 44-byte `0xFFFFFFFF`-sized RIFF/WAVE header) or raw mono 16-bit little-endian `audio/pcm` with `X-Sample-Rate`, `X-Audio-Channels: 1` and `X-Audio-Format: s16le`, holding back HTTP 200 headers until the first decoded audio block so 400/500/503 errors still return JSON. Streaming + `"b64_json"` returns 400. Supertonic 2 also supports streaming chunk by chunk (160 ms pauses between chunks).
- **Long input.** The endpoint takes up to 8,192 bytes. The lane splits it at sentence ends (then spaces, then character boundaries) into pieces of at most 400 bytes, well inside the talker's 496-ID prompt room. It speaks each piece with the same voice and joins them with 120 ms of silence. With no explicit limit, each piece is capped at 40 + 8 frames per text ID. Measured speech took up to 5.5 frames per ID (77 frames for 14 IDs), so a sample that never emits EOS stops after a few seconds instead of 164 s. A piece that hits the cap is logged ("reached its … cap without EOS") and its audio is kept as cut.
- **Text** goes to the model as UTF-8. The ASCII sanitizer Supertonic needs is not applied. The language defaults to `auto`.
- **Verification scope.** End-to-end GPU timings below cover downloaded **1.7B-Base** weights; real downloaded **0.6B-Base**, **1.7B-CustomVoice** and **0.6B-CustomVoice** checkpoints were verified end-to-end on December 21, 2026 (config, `quench check`, CLI streaming, live HTTP `/v1/audio/speech` streaming and Qwen3-ASR transcription, summarized at the top of this guide), alongside synthetic error-path coverage in `tests/voice_lane_test.c` and `tests/qwen3_tts_config_test.c`.

### Default voice

Supply any clean, mono reference WAV clip as the default narrator voice and copy it to `~/.quench/voices/default.wav`:

```sh
mkdir -p ~/.quench/voices && cp /path/to/reference.wav ~/.quench/voices/default.wav
```

No audio is committed (`examples/speech` is not in git either).

### Measured beside the Qwen4 primary

The test used one test server on port 8091, built from this branch, inside `quench-build gpu --consumers-paused` (any running service stopped). It ran the primary `Qwen4-35B-A3B-abliterated-oQ4-mtp` (`--kv-cache bf16 --capacity 131072 --dflash Qwen4-35B-A3B-Dflash2 --park-gib 2`), `qwen3-tts`, `supertonic` and `qwen3-asr`. Script: `tests/qwen3_tts_server_test.sh` (committed; the figures in this table come from an earlier version of it at `2dc3017`, before the admission gates). The primary was loaded and warm before the first speech request.

| Request | Audio | Wall | Qwen3-ASR transcript |
| --- | --- | --- | --- |
| First speech (engine opens) | 3.68 s | 3.60 s | exact |
| "The quick brown fox …" | 5.68 s | 1.01 s | exact |
| "Quench runs every stage …" | 10.96 s | 1.87 s | "talker" heard as "tokenizer" |
| 8 sentences, 449 bytes (two pieces) | 27.08 s | 4.64 s | exact except "WAV" heard as "wave" |
| Supertonic, same server | 3.22 s | 0.25 s | |
| Speech while the primary generates 400 tokens | 4.32 s | 2.05 s | exact |
| Next speech, still during that generation | 3.68 s | 0.68 s | exact |

- **Chat, 400 tokens, temperature 0, same cached prompt:** 3.32 s alone before, 2.77 s with the two speech requests overlapping, 3.15 s alone after. Speech did not slow chat measurably in this run.
- **Speech during chat:** speech took about 2.5× as long while chat ran. That still kept it faster than real time.
- **Memory:** process footprint went from 4.70 GB to 5.89 GB, and IOAccelerator (dirty) from 3.74 GB to 4.31 GB. Both model files are bound in place, so their pages count as file-backed, not footprint. `/v1/models` showed `resident_gib` 4.26 and no evictions.
- **Swap:** grew from 9.62 GB to 11.57 GB used over the window. Other agents' builds were running on the Mac at the same time, so this run does not attribute the growth. Check `vm.swapusage` again on a quiet Mac before relying on co-residence for long sessions.
- **Gate, on the GPU** (test server with the primary, `flux2-klein` and `qwen3-tts`; now part of `tests/qwen3_tts_server_test.sh`):
  - A 512×512 image requested while speech was running waited for it to finish (+4.43 s), unloaded the speech engine, evicted the chat model and generated (+8.73 s).
  - Speech requested during the image waited until the image finished, then reloaded and finished at +10.83 s.
  - The chat model then reloaded beside the resident speech engine in 3.53 s (its plan fits, so nothing was drained), answered correctly, and speech kept working.
- **Rerun with the gates in place** (`tests/qwen3_tts_server_test.sh` at `84aae44`, one window, primary plus Gemma 4 12B, `flux2-klein`, Decision, `qwen3-tts`, `supertonic` and `qwen3-asr`). All 27 requests returned 200:
  - Speech took 1.02 s for 5.68 s of audio and 4.85 s for 27.08 s.
  - A line of digits, a time and a date (9.28 s) ended on EOS. Qwen3-ASR heard it as written, apart from "415" as "for one five".
  - Chat, 400 tokens: 3.34 s alone and 3.34 s with speech overlapping.
  - Switching to Gemma 4 12B and back with speech resident took 3.08 s and 2.84 s. Speech answered on both models.
  - Decision answered with speech resident and alongside warm speech.
  - Footprint: 5.86–6.00 GB. Swap grew from 11.07 to 11.16 GB used.
- **Also passed** in the same window: `tests/multimodal_server_test.py` (chat, image up to 2048², Supertonic → ASR, and an LTX video, so the video path's gate ran) and `decision_read_test.py --metal`.
- **Not measured:** an alternate LLM large enough to make a chat switch drain speech, and the 503 path (the engine never failed its headroom check here).

### Idle requests and pinned weights

After deployment, five sequential warm requests on the live server (December 17, 2026, right after a restart) took 2.07–3.50 s for 3.9–4.3 s of audio, a real-time factor of 0.5–0.9, against 0.18–0.21 measured above. Two minutes later, back-to-back requests on the same server took 0.68–0.88 s, and the first request after 20–90 s idle took 1.7–2.6 s.

**Cause: macOS drops the weights while the engine is idle.** The talker binds the model file in place (`newBufferWithBytesNoCopy` over `mmap`), so its 3.8 GB are clean file-backed pages. With 14–16 GB of swap in use on the 48 GB Mac, the system reclaims them within seconds of idling. The next prefill then faults the file back in from disk. With `QUENCH_PROFILE_TTS=1` the lane logs prompt, prefill, talker, codec and first-audio times, and the process's page-ins, for every piece. A `mincore` probe (diagnostic only, not committed) showed how much of the file stayed resident:

| Idle before the request | File resident | Page-ins | Prefill | Request |
| --- | --- | --- | --- | --- |
| none (back to back) | 100% | 0 | 17–18 ms | 0.71–0.84 s |
| 5 s | 90% | 998 | 523 ms | 1.33 s |
| 10 s | 61% | 1,605 | 1,693 ms | 4.82 s |
| 20 s | 0% | 4,728 | 1,424 ms | 3.80 s |
| 40 s | 0% | 4,751 | 1,019 ms | 1.84 s |

In the slowest requests the CPU codec also ran at a third of its usual speed (2.1–3.0 s against 0.6–0.8 s), which pushed first audio to 3–3.9 s. That matches the live 3.3–3.5 s requests. The talker itself never slowed: every request ran its frames at 12.4–14.3 ms.

**Fix: wire the weights while the engine is open.** The lane now calls `qt_engine_pin`, which `mlock`s the model file mapping and every codec decoder allocation (weights and state). The pins are released when the engine closes, including when the server unloads it for image or video work. `QUENCH_TTS_PIN=0` turns pinning off. If the OS refuses, the lane logs one line and runs unpinned.

Measured on a test server on port 8091 with the same primary flags, inside one `quench-build gpu --consumers-paused` window, in the order pinned, unpinned, pinned. Each run did two requests after each idle gap:

| Idle | Pinned (two runs), first request | Unpinned, first request |
| --- | --- | --- |
| 1 s | 0.93–1.03 s | 0.85 s |
| 2 s | 0.86–0.89 s | 0.91 s |
| 5 s | 0.87–0.88 s | 1.02 s |
| 10 s | 0.77 s | 2.07 s (3,963 page-ins) |
| 20 s | 0.87–1.00 s | 1.68 s (3,655 page-ins) |
| 40 s | 1.12–1.15 s | 2.13 s (4,918 page-ins) |
| first request (engine opens) | 2.88–4.14 s | 5.61 s |

The pinned runs had at most 32 page-ins per request. The second request after each gap took 0.70–0.90 s in every run. Process footprint was unchanged (5.88–5.95 GB). Pinning adds no memory; it only stops the system from reclaiming pages the engine already uses. Those 3.8 GB now stay in RAM while the engine is open, so under pressure the system reclaims from other processes instead.

An idle gap of a second or more still adds 110–280 ms to prefill (18 ms back to back) with no page-ins, in both modes. This is probably the GPU waking up, as with the [chat keep-warm](server-lanes.md#idle-wake-up) timer, but it was not measured separately. Greedy `quench-tts` output from this branch and from `main` differed by at most one LSB, at 100–111 dB. Two runs of `main` differ by the same amount (99 dB) because of the CPU codec's threading.

Tried and dropped:
- **A Metal residency set** for the no-copy weights buffer (`addResidencySet` with `requestResidency`). It kept the file resident through 10 s idle, but it was at 39% after 20 s and 0% after 40 s, at 1.7–2.0 s per request.
- **`madvise(MADV_WILLNEED)`** on the mapping at the start of each request. It was slower than doing nothing (1.7–3.8 s after idle, 0.8–1.8 s back to back), probably because the read-ahead competed with the prefill's own faults.
