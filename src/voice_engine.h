// Voice lane interface: Supertonic 2 TTS and Qwen3-ASR 0.6B on the CPU
// (ONNX Runtime), and Qwen3-TTS (Metal talker, CPU codec). Pure C ABI with
// no ONNX Runtime or Metal headers exposed; built into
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

// Optional symbols (a lane built before Qwen3-TTS lacks them; the server
// treats every TTS model as CPU then).
// voice_wav: the default reference clip for Qwen3-TTS Base; ignored by
// Supertonic. Other voices are NAME.wav beside it.
qv_tts *qv_tts_open_voice(const char *model_dir, const char *voice_wav, char *error,
                          size_t err_size);
enum { QV_TTS_NO_MEMORY = -2, QV_TTS_BAD_REQUEST = -3, QV_TTS_STOPPED = -4 };
// voice: a NAME.wav beside the default clip; NULL or a name without a file
// gets the default.
// 0, -1, QV_TTS_NO_MEMORY (the GPU engine does not fit now) or
// QV_TTS_BAD_REQUEST (unknown voice or unusable text).
int qv_tts_synthesize_voice_wav(qv_tts *t, const char *text, const char *voice,
                                qv_tts_result *out, char *error, size_t err_size);
typedef int (*qv_tts_pcm_fn)(const uint8_t *pcm16le, size_t bytes,
                             uint32_t sample_rate, void *ctx);
// Stream signed 16-bit little-endian mono PCM chunks as synthesis progresses.
// Returning non-zero from on_pcm stops synthesis early (QV_TTS_STOPPED).
int qv_tts_synthesize_stream(qv_tts *t, const char *text, const char *voice,
                             qv_tts_pcm_fn on_pcm, void *ctx,
                             char *error, size_t err_size);
const char *qv_tts_device(const qv_tts *t);       // "metal" or "cpu"
const char *qv_tts_architecture(const qv_tts *t); // "qwen3_tts" or "supertonic2"
uint64_t qv_tts_resident_bytes(qv_tts *t);        // Metal bytes held now
uint64_t qv_tts_planned_bytes(const qv_tts *t);   // Metal bytes when loaded
int qv_tts_unload(qv_tts *t);                     // 1 if it freed Metal memory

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
  // Optional (NULL when the lane predates them).
  qv_tts *(*tts_open_voice)(const char *model_dir, const char *voice_wav, char *error,
                            size_t err_size);
  int (*tts_synthesize_voice_wav)(qv_tts *t, const char *text, const char *voice,
                                  qv_tts_result *out, char *error, size_t err_size);
  int (*tts_synthesize_stream)(qv_tts *t, const char *text, const char *voice,
                               qv_tts_pcm_fn on_pcm, void *ctx,
                               char *error, size_t err_size);
  const char *(*tts_device)(const qv_tts *t);
  const char *(*tts_architecture)(const qv_tts *t);
  uint64_t (*tts_resident_bytes)(qv_tts *t);
  uint64_t (*tts_planned_bytes)(const qv_tts *t);
  int (*tts_unload)(qv_tts *t);
  qv_asr *(*asr_open)(const char *model_dir, char *error, size_t err_size);
  void (*asr_close)(qv_asr *a);
  int (*asr_transcribe_wav)(qv_asr *a, const uint8_t *wav, size_t wav_len,
                            qv_asr_result *out, char *error, size_t err_size);
  void (*asr_result_free)(qv_asr_result *out);
} qv_voice_lane_api;

#endif
