// Qwen3-TTS text to speech (docs/qwen3-tts.md): the talker and code
// predictor on Metal (qwen3_tts_gpu.h) with the tokenizer, prompt, speaker
// encoder and codec decoder on the CPU (qwen3_tts_cpu.h). The codec decodes
// on its own thread while the GPU produces the next frames.
#ifndef QUENCH_QWEN3_TTS_ENGINE_H
#define QUENCH_QWEN3_TTS_ENGINE_H

#include "qwen3_tts.h"
#include "qwen3_tts_gpu.h"

#include <stddef.h>
#include <stdint.h>

typedef struct qt_engine qt_engine;

// max_frames bounds one request's output (12.5 frames per second); 0 means
// QT_DEFAULT_FRAMES. One request at a time per engine.
qt_engine *qt_engine_open(const char *directory, uint32_t max_frames, char *error,
                          size_t size);
void qt_engine_close(qt_engine *e);
// Wires the model file and the codec decoder in memory (mlock) until
// qt_engine_close. Without it, a few idle seconds under memory pressure let
// macOS drop or compress them and the next request pages them back in.
// -1 when the OS refuses; the engine still works unpinned.
int qt_engine_pin(qt_engine *e);
const qt_config *qt_engine_config(const qt_engine *e);
// generation_config.json defaults for this checkpoint.
void qt_engine_sampling(const qt_engine *e, qt_sampling *out);

// x-vector (talker hidden floats) of a reference clip given as interleaved
// float PCM at any rate (resampled to 24 kHz, downmixed). Base only.
int qt_engine_xvector(qt_engine *e, const float *pcm, size_t frames, uint32_t rate,
                      uint32_t channels, float *out, char *error, size_t size);

typedef struct {
  const char *language;  // codec_language_id name or "auto" (NULL: auto)
  const float *xvector;  // Base: the voice (qt_engine_xvector)
  const char *speaker;   // CustomVoice: a spk_id name
  qt_sampling sampling;
  uint32_t max_frames;   // 0: 40 + 8 per text ID, within the engine's limit
  // Optional: called on the decoding thread with each block of new 24 kHz
  // samples, in order, as soon as it is decoded. Non-zero stops the request.
  int (*on_audio)(const float *pcm, size_t samples, void *ctx);
  void *ctx;
} qt_request;

typedef struct {
  float *pcm;        // 24 kHz mono, malloc'ed (qt_result_free)
  size_t samples;
  uint32_t frames, prompt_rows, text_ids;
  int stopped;       // 1: the model emitted EOS; 0: max_frames was reached
  double prompt_s, prefill_s, first_audio_s, talker_s, total_s;
  double frame_ms;   // mean GPU wall time per frame
  double max_frame_ms;  // slowest frame's GPU wall time
  double busy_ms, encode_ms;  // mean GPU execution and CPU encoding per frame
  double codec_s;       // CPU codec decoding time (overlaps the talker)
  long page_faults;     // major faults (page-ins) of the whole process during the request
  uint64_t gpu_allocated;
} qt_result;

int qt_engine_synthesize(qt_engine *e, const char *text, const qt_request *r,
                         qt_result *out, char *error, size_t size);
void qt_result_free(qt_result *r);

#endif
