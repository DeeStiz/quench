// Qwen3-TTS CPU stages (docs/qwen3-tts.md, "Stage c (CPU)"): the text
// tokenizer, the talker prompt rows, the speaker encoder (log-mel and
// ECAPA-TDNN x-vector) and the 12 Hz codec decoder, in C on Accelerate.
// The talker and code predictor run on Metal elsewhere; everything here is
// CPU-only and thread-compatible (one handle per thread).
#ifndef QUENCH_QWEN3_TTS_CPU_H
#define QUENCH_QWEN3_TTS_CPU_H

#include "qwen3_tts.h"
#include "tokenizer.h"

#include <stddef.h>
#include <stdint.h>

// ---- Text ------------------------------------------------------------------

// The checkpoint's Qwen2 byte-level BPE (vocab.json + merges.txt, read by
// src/tokenizer.c). Free with qt_free.
qt_tokenizer *qt_text_open(const char *directory, char *error, size_t size);
// IDs of plain UTF-8 text (NFC, no special tokens recognised), as
// Qwen2TokenizerFast(text, add_special_tokens=False). Writes at most max IDs
// and returns how many the text needs (call again with more room when the
// result exceeds max), or -1 for invalid input or out of memory.
int qt_text_encode(const qt_tokenizer *t, const char *utf8, uint32_t *ids,
                   uint32_t max);

// ---- Prompt ----------------------------------------------------------------

// The voice and language of one request. language is a codec_language_id
// name (case-insensitive) or "auto"/NULL. Base checkpoints take an x-vector
// of talker.hidden floats (qt_spk_embed); CustomVoice checkpoints take a
// speaker name from spk_id, whose dialect replaces "chinese" or "auto".
// With neither, the speaker row is left out.
typedef struct {
  const char *language;
  const float *xvector;
  const char *speaker;
} qt_voice;

// Talker input rows (float32, hidden wide). Prefill: the three role tokens,
// then tts_pad x (codec prefix - 1) + tts_bos added to the codec prefix, then
// the first text token + codec_bos. Trailing: the remaining text tokens then
// tts_eos, one added to each generated frame's codec sum; after them every
// frame adds pad (tts_pad).
typedef struct {
  uint32_t hidden, prefill_rows, trailing_rows;
  float *prefill, *trailing, *pad;
} qt_prompt;

// text: the plain-text IDs of qt_text_encode (at least one). 0, or -1 with
// a message. Free with qt_prompt_free.
int qt_prompt_build(const qt_weights *w, const uint32_t *text, uint32_t count,
                    const qt_voice *voice, qt_prompt *out, char *error,
                    size_t size);
void qt_prompt_free(qt_prompt *p);
// The codec language row a voice selects (after the dialect override), -2
// for auto, or -1 for an unknown language or speaker.
int qt_voice_language(const qt_config *c, const qt_voice *voice);

// ---- Reference audio and speaker encoder -------------------------------------

// Reads a RIFF/WAVE file (PCM 8/16/24/32-bit or float 32/64) as interleaved
// float samples. Returns frames, or -1 with a message. Free *pcm with free().
long qt_wav_read(const char *path, float **pcm, uint32_t *rate,
                 uint32_t *channels, char *error, size_t size);
// Downmix interleaved PCM to mono and resample it to out_rate with a
// Kaiser-windowed sinc (polyphase for rational ratios). Returns the output
// length ceil(frames * out_rate / rate) written to a malloc'ed *out, or -1.
long qt_resample(const float *pcm, size_t frames, uint32_t channels,
                 uint32_t rate, uint32_t out_rate, float **out);

typedef struct qt_spk qt_spk;
// Converts the speaker encoder's BF16 weights to float32 (Base only).
qt_spk *qt_spk_open(const qt_weights *w, char *error, size_t size);
void qt_spk_close(qt_spk *s);
// Log-mel frames of 24 kHz PCM ((count - 256) / 256 + 1 rows of mel_dim):
// 384-sample reflect padding, periodic Hann, FFT 1024, hop 256, magnitude,
// Slaney filters to 12 kHz, natural log with floor 1e-5. Returns the frame
// count (writes nothing when mel is NULL) or -1 for count < 1024.
long qt_spk_mel(const float *pcm, size_t count, float *mel);
// x-vector (spk_dim floats) of a log-mel [frames x mel_dim]. 0, or -1 for
// too few frames to reflect-pad (5 for the 1.7B encoder).
int qt_spk_xvector(const qt_spk *s, const float *mel, uint32_t frames,
                   float *out);
// Both steps from 24 kHz mono PCM. 0 or -1.
int qt_spk_embed(const qt_spk *s, const float *pcm, size_t count, float *out);

// ---- Codec decoder -----------------------------------------------------------

// The 12 Hz codec decoder with copies of its float32 weights. Decoding is
// streaming and stateful: every causal convolution keeps its left context
// and the transformer keeps a key/value window of sliding_window - 1 frames,
// so decoding frames in pieces gives the same samples as one call over all
// of them (and as the reference's single pass), with memory bounded by
// QT_CODEC_BLOCK frames (qwen3_tts.h) whatever the length.
typedef struct qt_codec qt_codec;
qt_codec *qt_codec_open(const qt_weights *w, char *error, size_t size);
void qt_codec_close(qt_codec *c);
// Wires the decoder's weights and state (mlock) so an idle engine is not
// compressed or swapped out; qt_codec_close releases them. -1 when the OS refuses.
int qt_codec_pin(qt_codec *c);
// Bytes of copied weights and of scratch (for the memory plan).
uint64_t qt_codec_weight_bytes(const qt_codec *c);
uint64_t qt_codec_scratch_bytes(const qt_codec *c);
// Forget all history (a new utterance).
void qt_codec_reset(qt_codec *c);
// Decode frames more codec frames (codes: frames x groups, row-major) that
// follow the ones already decoded since the last reset. Writes
// frames * samples_per_frame samples in [-1, 1] to pcm and, when latent is
// not NULL, the transformer output (frames x latent) as well. 0 or -1.
int qt_codec_decode(qt_codec *c, const int32_t *codes, uint32_t frames,
                    float *pcm, float *latent);

#endif
