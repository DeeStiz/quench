// Reusable CPU/ONNX voice lane interface (Supertonic 2 TTS + Qwen3-ASR 0.6B).
// Pure C ABI with zero ONNX Runtime headers exposed; built into
// build/quench_voice_lane.dylib and dlopen()'d by quench-server on demand.
#ifndef QUENCH_VOICE_ENGINE_H
#define QUENCH_VOICE_ENGINE_H

#include <stddef.h>
#include <stdint.h>

typedef struct qv_tts qv_tts;
typedef struct qv_asr qv_asr;

typedef struct {
  uint8_t *wav_data;
  size_t wav_len;
  uint32_t sample_rate;
  double duration_s;
  double total_s;
} qv_tts_result;

typedef struct {
  char *text;
  double audio_s;
  double total_s;
} qv_asr_result;

qv_tts *qv_tts_open(const char *model_dir, char *error, size_t err_size);
void qv_tts_close(qv_tts *t);
int qv_tts_synthesize_wav(qv_tts *t, const char *text, qv_tts_result *out,
                          char *error, size_t err_size);
void qv_tts_result_free(qv_tts_result *out);

qv_asr *qv_asr_open(const char *model_dir, char *error, size_t err_size);
void qv_asr_close(qv_asr *a);
int qv_asr_transcribe_wav(qv_asr *a, const uint8_t *wav, size_t wav_len,
                          qv_asr_result *out, char *error, size_t err_size);
void qv_asr_result_free(qv_asr_result *out);

// Dynamic loader function table used by quench-server via dlopen().
typedef struct {
  void *dl_handle;
  qv_tts *(*tts_open)(const char *model_dir, char *error, size_t err_size);
  void (*tts_close)(qv_tts *t);
  int (*tts_synthesize_wav)(qv_tts *t, const char *text, qv_tts_result *out,
                            char *error, size_t err_size);
  void (*tts_result_free)(qv_tts_result *out);
  qv_asr *(*asr_open)(const char *model_dir, char *error, size_t err_size);
  void (*asr_close)(qv_asr *a);
  int (*asr_transcribe_wav)(qv_asr *a, const uint8_t *wav, size_t wav_len,
                            qv_asr_result *out, char *error, size_t err_size);
  void (*asr_result_free)(qv_asr_result *out);
} qv_voice_lane_api;

#endif
