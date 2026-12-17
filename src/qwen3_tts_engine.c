// Qwen3-TTS request driver: prompt -> Metal frames -> CPU codec thread.
#include "qwen3_tts_engine.h"

#include "qwen3_tts_cpu.h"

#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>

struct qt_engine {
  qt_weights *w;
  qt_gpu *gpu;
  qt_codec *codec;
  qt_spk *spk;
  qt_tokenizer *text;
  qt_sampling sampling;
  uint32_t max_frames;
  int pinned;
};

enum { QT_FRAMES_BASE = 40, QT_FRAMES_PER_ID = 8 };

static int fail(char *error, size_t size, const char *fmt, ...) {
  if (error && size) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
  }
  return -1;
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

qt_engine *qt_engine_open(const char *dir, uint32_t max_frames, char *error, size_t size) {
  if (!max_frames)
    max_frames = QT_DEFAULT_FRAMES;
  if (max_frames > QT_MAX_FRAMES) {
    fail(error, size, "at most %d frames per request", QT_MAX_FRAMES);
    return NULL;
  }
  qt_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, size, "out of memory");
    return NULL;
  }
  e->max_frames = max_frames;
  if (!(e->w = qt_weights_open(dir, error, size)) ||
      qt_sampling_load(dir, &e->sampling, error, size) ||
      !(e->text = qt_text_open(dir, error, size)) ||
      !(e->codec = qt_codec_open(e->w, error, size)) ||
      (qt_weights_config(e->w)->variant == QT_BASE && !(e->spk = qt_spk_open(e->w, error, size))) ||
      !(e->gpu = qt_gpu_open(e->w, max_frames + QT_PROMPT_POSITIONS, error, size))) {
    qt_engine_close(e);
    return NULL;
  }
  return e;
}

int qt_engine_pin(qt_engine *e) {
  size_t length = 0;
  const void *base = qt_file_base(e->w, QT_FILE_MODEL, &length);
  if (!base || mlock(base, length))
    return -1;
  if (qt_codec_pin(e->codec)) {
    munlock(base, length);
    return -1;
  }
  e->pinned = 1;
  return 0;
}

void qt_engine_close(qt_engine *e) {
  if (!e)
    return;
  qt_gpu_close(e->gpu);
  if (e->pinned) {
    size_t length = 0;
    const void *base = qt_file_base(e->w, QT_FILE_MODEL, &length);
    munlock(base, length);
  }
  qt_codec_close(e->codec);
  qt_spk_close(e->spk);
  qt_free(e->text);
  qt_weights_close(e->w);
  free(e);
}

const qt_config *qt_engine_config(const qt_engine *e) { return qt_weights_config(e->w); }
void qt_engine_sampling(const qt_engine *e, qt_sampling *out) { *out = e->sampling; }

int qt_engine_xvector(qt_engine *e, const float *pcm, size_t frames, uint32_t rate,
                      uint32_t channels, float *out, char *error, size_t size) {
  if (!e->spk)
    return fail(error, size, "this checkpoint has no speaker encoder (not a Base model)");
  if (!frames || !rate || !channels)
    return fail(error, size, "empty reference audio");
  const qt_config *c = qt_weights_config(e->w);
  float *mono = NULL;
  long n = qt_resample(pcm, frames, channels, rate, c->spk_rate, &mono);
  if (n < 0)
    return fail(error, size, "cannot resample the reference audio");
  int rc = (size_t)n < 4096 ? -2 : qt_spk_embed(e->spk, mono, (size_t)n, out);
  free(mono);
  if (rc == -2)
    return fail(error, size, "reference audio is too short (needs at least 0.2 s)");
  return rc ? fail(error, size, "speaker encoder failed") : 0;
}

// Frames flow from the GPU thread to the codec thread through a queue of
// codes; the codec decodes whatever has arrived in one call.
typedef struct {
  pthread_mutex_t mu;
  pthread_cond_t cv;
  int32_t *codes;     // capacity frames x groups
  uint32_t produced, consumed, groups, samples_per_frame;
  int done, failed, stop;
  qt_codec *codec;
  float *pcm;         // capacity frames x samples_per_frame
  double start, first_audio, codec_s;
  int (*on_audio)(const float *, size_t, void *);
  void *ctx;
} pipe_state;

static void *codec_thread(void *arg) {
  pipe_state *p = arg;
  pthread_mutex_lock(&p->mu);
  for (;;) {
    while (p->consumed == p->produced && !p->done)
      pthread_cond_wait(&p->cv, &p->mu);
    if (p->consumed == p->produced && p->done)
      break;
    uint32_t from = p->consumed, to = p->produced;
    pthread_mutex_unlock(&p->mu);
    float *out = p->pcm + (size_t)from * p->samples_per_frame;
    double c0 = now();
    int rc = qt_codec_decode(p->codec, p->codes + (size_t)from * p->groups, to - from, out, NULL);
    p->codec_s += now() - c0;
    int stop = 0;
    if (!rc && from == 0)
      p->first_audio = now() - p->start;
    if (!rc && p->on_audio)
      stop = p->on_audio(out, (size_t)(to - from) * p->samples_per_frame, p->ctx);
    pthread_mutex_lock(&p->mu);
    p->consumed = to;
    if (rc)
      p->failed = 1;
    if (rc || stop) {
      p->stop = 1;
      break;
    }
  }
  pthread_cond_broadcast(&p->cv);
  pthread_mutex_unlock(&p->mu);
  return NULL;
}

int qt_engine_synthesize(qt_engine *e, const char *text, const qt_request *r, qt_result *out,
                         char *error, size_t size) {
  memset(out, 0, sizeof *out);
  const qt_config *c = qt_weights_config(e->w);
  double t0 = now();
  struct rusage ru0;
  getrusage(RUSAGE_SELF, &ru0);

  if (!text || !*text)
    return fail(error, size, "empty text");
  if (c->variant == QT_BASE && !r->xvector)
    return fail(error, size, "a Base checkpoint needs a reference voice");
  if (c->variant == QT_CUSTOM_VOICE && (!r->speaker || qt_speaker_id(c, r->speaker) < 0))
    return fail(error, size, "unknown or missing speaker for this CustomVoice checkpoint");
  qt_voice voice = {.language = r->language, .xvector = r->xvector, .speaker = r->speaker};
  if (qt_voice_language(c, &voice) == -1)
    return fail(error, size, "unknown language '%s'", r->language ? r->language : "");
  uint32_t limit = r->max_frames && r->max_frames < e->max_frames ? r->max_frames : e->max_frames;

  // Text IDs: at most the room the talker has for the prompt and text.
  uint32_t cap = QT_PROMPT_POSITIONS;
  uint32_t *ids = malloc(cap * sizeof *ids);
  int n = ids ? qt_text_encode(e->text, text, ids, cap) : -1;
  if (n < 1 || (uint32_t)n > cap - 16) {
    free(ids);
    return fail(error, size, n < 1 ? "the text has no tokens" : "the text is too long (%d tokens, at most %u)",
                n, cap - 16);
  }
  qt_prompt prompt = {0};
  if (qt_prompt_build(e->w, ids, (uint32_t)n, &voice, &prompt, error, size)) {
    free(ids);
    return -1;
  }
  free(ids);
  out->text_ids = (uint32_t)n;
  // Without an explicit limit, stop a sample that never emits EOS. Measured
  // speech took up to 5.5 frames per ID (77 frames for 14 IDs); the cap
  // allows 8 per ID plus 40.
  if (!r->max_frames && QT_FRAMES_BASE + QT_FRAMES_PER_ID * (uint32_t)n < limit)
    limit = QT_FRAMES_BASE + QT_FRAMES_PER_ID * (uint32_t)n;
  out->prompt_rows = prompt.prefill_rows;
  double t1 = now();
  out->prompt_s = t1 - t0;

  pipe_state p = {.groups = c->groups, .samples_per_frame = c->samples_per_frame,
                  .codec = e->codec, .start = t0, .on_audio = r->on_audio, .ctx = r->ctx};
  p.codes = malloc((size_t)limit * c->groups * sizeof *p.codes);
  p.pcm = malloc((size_t)limit * c->samples_per_frame * sizeof *p.pcm);
  if (!p.codes || !p.pcm || pthread_mutex_init(&p.mu, NULL) || pthread_cond_init(&p.cv, NULL)) {
    free(p.codes), free(p.pcm), qt_prompt_free(&prompt);
    return fail(error, size, "out of memory");
  }
  if (qt_gpu_prefill(e->gpu, prompt.prefill, prompt.prefill_rows)) {
    free(p.codes), free(p.pcm), qt_prompt_free(&prompt);
    return fail(error, size, "talker prefill failed");
  }
  double t2 = now();
  out->prefill_s = t2 - t1;
  qt_codec_reset(e->codec);
  pthread_t th;
  if (pthread_create(&th, NULL, codec_thread, &p)) {
    free(p.codes), free(p.pcm), qt_prompt_free(&prompt);
    return fail(error, size, "cannot start the codec thread");
  }
  int rc = 0, stopped = 0;
  double gpu_ms = 0, busy_ms = 0, encode_ms = 0;
  uint32_t frames = 0;
  for (; frames < limit; ++frames) {
    pthread_mutex_lock(&p.mu);
    int halt = p.stop;
    pthread_mutex_unlock(&p.mu);
    if (halt)
      break;
    const float *next = frames < prompt.trailing_rows
                            ? prompt.trailing + (size_t)frames * prompt.hidden
                            : prompt.pad;
    int32_t *codes = p.codes + (size_t)frames * c->groups;
    int f = qt_gpu_frame(e->gpu, &r->sampling, next, NULL, codes, NULL, NULL);
    if (f < 0) {
      rc = fail(error, size, "talker frame %u failed", frames);
      break;
    }
    qt_gpu_stats st;
    qt_gpu_get_stats(e->gpu, &st);
    gpu_ms += st.wall_ms;
    busy_ms += st.gpu_ms;
    encode_ms += st.encode_ms;
    if (st.wall_ms > out->max_frame_ms)
      out->max_frame_ms = st.wall_ms;
    out->gpu_allocated = st.allocated;
    if (f == 1) {
      stopped = 1;
      break;
    }
    pthread_mutex_lock(&p.mu);
    p.produced = frames + 1;
    pthread_cond_signal(&p.cv);
    pthread_mutex_unlock(&p.mu);
  }
  out->talker_s = now() - t2;
  pthread_mutex_lock(&p.mu);
  p.done = 1;
  pthread_cond_broadcast(&p.cv);
  pthread_mutex_unlock(&p.mu);
  pthread_join(th, NULL);
  qt_prompt_free(&prompt);
  pthread_mutex_destroy(&p.mu);
  pthread_cond_destroy(&p.cv);
  free(p.codes);
  if (!rc && p.failed)
    rc = fail(error, size, "codec decoding failed");
  if (rc) {
    free(p.pcm);
    return -1;
  }
  out->frames = p.consumed;
  out->stopped = stopped;
  out->pcm = p.pcm;
  out->samples = (size_t)p.consumed * c->samples_per_frame;
  out->first_audio_s = p.first_audio;
  uint32_t timed = frames + (uint32_t)stopped;
  out->frame_ms = timed ? gpu_ms / timed : 0;
  out->busy_ms = timed ? busy_ms / timed : 0;
  out->encode_ms = timed ? encode_ms / timed : 0;
  out->codec_s = p.codec_s;
  struct rusage ru1;
  getrusage(RUSAGE_SELF, &ru1);
  out->page_faults = ru1.ru_majflt - ru0.ru_majflt;
  out->total_s = now() - t0;
  return 0;
}

void qt_result_free(qt_result *r) {
  free(r->pcm);
  memset(r, 0, sizeof *r);
}
