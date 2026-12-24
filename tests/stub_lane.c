// Image and voice lanes that need no model (tests/server_media_http_test.py).
// The picture is a line of text that names the request, and the transcript is
// always the same. QUENCH_STUB_IMAGE_MS is how long a picture takes.
#ifdef STUB_IMAGE
#include "../src/image_engine.h"
#else
#include "../src/voice_engine.h"
#endif
#include "../src/lane_abi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef STUB_IMAGE
QUENCH_EXPORT_LANE_ABI(QD_LANE_PLUGIN_IMAGE, "stub image", qi_lane_api)

struct qi_engine {
  int loaded;
};

qi_engine *qi_open(const char *dir, int resident, char *error, size_t size) {
  (void)dir, (void)resident, (void)error, (void)size;
  return calloc(1, sizeof(qi_engine));
}
void qi_unload(qi_engine *e) { e->loaded = 0; }
void qi_close(qi_engine *e) { free(e); }
int qi_is_loaded(const qi_engine *e) { return e->loaded; }
uint64_t qi_estimated_bytes(const qi_engine *e) { return e ? 1 << 20 : 0; }

int qi_generate_png(qi_engine *e, const qi_request *q, qi_result *out, char *error, size_t size) {
  (void)error, (void)size;
  const char *text = getenv("QUENCH_STUB_IMAGE_MS");
  long ms = text ? strtol(text, NULL, 10) : 0;
  fprintf(stderr, "stub: picture %.40s\n", q->prompt);
  nanosleep(&(struct timespec){.tv_sec = ms / 1000, .tv_nsec = ms % 1000 * 1000000L}, NULL);
  e->loaded = 1;
  char line[128];
  snprintf(line, sizeof line, "prompt=%zu image=%zu", strlen(q->prompt), q->ref_image_len);
  *out = (qi_result){.png_data = (uint8_t *)strdup(line), .png_len = strlen(line),
                     .seed = q->has_seed ? q->seed : 0, .width = q->width, .height = q->height};
  return 0;
}
void qi_result_free(qi_result *out) { free(out->png_data); }
#else
QUENCH_EXPORT_LANE_ABI(QD_LANE_PLUGIN_VOICE, "stub voice", qv_voice_lane_api)

struct qv_asr {
  int unused;
};

qv_tts *qv_tts_open(const char *dir, char *error, size_t size) {
  (void)dir;
  snprintf(error, size, "the stub does not speak");
  return NULL;
}
void qv_tts_close(qv_tts *t) { (void)t; }
int qv_tts_synthesize_wav(qv_tts *t, const char *text, qv_tts_result *out, char *error, size_t size) {
  (void)t, (void)text, (void)out, (void)error, (void)size;
  return -1;
}
void qv_tts_result_free(qv_tts_result *out) { (void)out; }
qv_asr *qv_asr_open(const char *dir, char *error, size_t size) {
  (void)dir, (void)error, (void)size;
  return calloc(1, sizeof(qv_asr));
}
void qv_asr_close(qv_asr *a) { free(a); }
int qv_asr_transcribe_wav(qv_asr *a, const uint8_t *wav, size_t len, qv_asr_result *out,
                          char *error, size_t size) {
  (void)a, (void)wav, (void)len, (void)error, (void)size;
  *out = (qv_asr_result){.text = strdup("hello there"), .audio_s = 1};
  return 0;
}
void qv_asr_result_free(qv_asr_result *out) { free(out->text); }
#endif
