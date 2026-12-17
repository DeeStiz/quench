# Qwen3-TTS

[Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) turns text into 24 kHz speech in a voice cloned from a short reference clip. Quench is adding it as a native Metal voice-lane model in stages; this page records what the checkpoint is, the decisions taken, and what each stage verified.

| Stage | Status |
| --- | --- |
| a. Configuration, tensor layout, loader, `quench check` row, reference tool | this change |
| b. Talker and code predictor on Metal, teacher-forced parity | planned |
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
