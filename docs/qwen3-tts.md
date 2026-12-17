# Qwen3-TTS

[Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) turns text into 24 kHz speech in a voice cloned from a short reference clip. Quench is adding it as a native Metal voice-lane model in stages; this page records what the checkpoint is, the decisions taken, and what each stage verified.

| Stage | Status |
| --- | --- |
| a. Configuration, tensor layout, loader, `quench check` row, reference tool | this change |
| b. Talker and code predictor on Metal, teacher-forced parity | done ([below](#stage-b-talker-and-code-predictor-on-metal)) |
| c. Speaker encoder, codec decoder, tokenizer, `build/quench-tts` CLI | planned |
| d. Voice lane (`--tts-model`), GPU admission beside chat | planned |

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
| 0.6B-Base | 28 × 1024, FFN 3072 | 5 × 1024, no projection | x-vector (1024 wide) |
| 1.7B-CustomVoice | as 1.7B-Base | as 1.7B-Base | nine named speakers as rows of the codec embedding; no speaker encoder |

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
| Scratch: three buffers of the widest codec stage for a 325-frame chunk, plus prompt rows | 0.71 |
| Total | 5.28 |

`quench check` reports 32.2 GiB of the 37.4 GiB working set left. These are planned figures, not measurements; stage d measures the engine beside the live chat model.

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

**Layout.** The whole `model.safetensors` mapping is one no-copy `MTLBuffer` (BF16, every tensor offset checked to be 8-byte aligned). Activations, both KV caches, rotary tables and logits live in one float32 buffer. Codes, uniforms, forced codes and the repetition mask live in one integer buffer. Kernels take element offsets in a small argument block, so the three buffers are bound once per command buffer and each dispatch only sets its pipeline and arguments. Every dimension comes from `qt_config`. `qt_gpu_open` refuses a `head_dim` other than 128 (fixed in the rotary and attention kernels) and vocabularies above 4,096. 1.7B-Base meets both; no 0.6B config or checkpoint was checked here, so 0.6B's head width and its no-projection path (a copy instead of `small_to_mtp_projection`) are unverified.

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

Not covered: prefills over 128 rows (the chunked path), 0.6B, and timing beside the live chat model (all timings come from `quench-build gpu` windows with the server stopped).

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

- A frame streams about 5.3 GB of weights: 2.8 GB for the talker step and 15 × 0.16 GB for the predictor. At 12.7 ms that is about 420 GB/s, 68% of peak. That is close to what Quench's chat decode reaches with similarly sized dependent steps (360–500 GB/s, [baseline](baseline.md)).
- **First-prefill wall time is unattributed.** Across four processes it took 1,084, 980, 1,129 and 279 ms, against 18–27 ms of GPU time; the warm prefill in the same process took 19 ms. Mapping the 3.6 GiB file into the GPU on first use is the likely cause, but this was not measured. This is about a second before the first frame. It is open for stage d, which keeps the engine open between requests; making the weights resident once (for example with a residency set) is an idea, not tested.
- **Depth.** Teacher-forced over `ref1`'s 600 frames, the median was 14.0 ms a frame and 14.1 ms over the last 50 (positions 560–609), in a separate window from the 13.0 ms runs. Attention over the longer cache is a small share at this depth; positions up to 2,560 were not timed.
- `MTLDevice.currentAllocatedSize` is 4.15 GiB with 2,560 positions, and it includes the no-copy file buffer: 3.59 GiB of weights plus 0.56 GiB of KV and scratch. That matches the plan above.

### Tried, dropped and not built

- **Selection cost.** Sampling (32-step key search, scans, draw) costs about 0.2 ms a frame over greedy for all 16 selections: 12.89 against 12.66 ms GPU. A sort-based top-k was not built.
- **Pre-encoded frames (indirect command buffers).** Not built. Wall exceeds GPU time by 0.3 ms a frame (2.6%), and encoding takes 0.19 ms of that.
- **Half-precision KV or activations.** Not built. Agreement is at 1e-6. Attention adds about 0.1 ms a frame between positions 300 and 600, so weight streaming dominates a frame.
- **Repetition mask on the GPU.** Not built. The mask changes only between frames, so the CPU sets one bit after each frame and the integer buffer carries it. Nothing waits on it.
- **Fewer dispatches.** Not measured separately. The fusions above were built in from the start, so there is no unfused baseline. The remaining gap to bandwidth is the predictor's small dependent steps: 34 dispatches per codebook over 1,024-wide matrices.
