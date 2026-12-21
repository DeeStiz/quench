// Qwen3-TTS voice-lane wrapper (see qwen3_tts_lane.h).
#include "qwen3_tts_lane.h"

#include "qwen3_tts.h"
#include "qwen3_tts_cpu.h"
#include "qwen3_tts_engine.h"
#include "qwen3_tts_gpu.h"

#include <ctype.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { VOICE_CACHE = 8, PIECE_BYTES = 400, MAX_PIECES = 64, GAP_MS = 120 };

typedef struct {
  char name[65];
  float *xvector;
} voice_entry;

struct qt_lane {
  pthread_mutex_t mu;
  char dir[PATH_MAX], voices[PATH_MAX], default_voice[PATH_MAX];
  qt_engine *engine;
  qt_config config;
  uint64_t planned;
  _Atomic uint64_t resident; // planned while the engine is open (read without mu)
  voice_entry cache[VOICE_CACHE];
  uint32_t cached, next_slot;
  uint64_t seed;
};

static int fail(int rc, char *error, size_t size, const char *fmt, ...) {
  if (error && size) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
  }
  return rc;
}

qt_lane *qt_lane_open(const char *dir, const char *voice_wav, char *error, size_t size) {
  qt_lane *l = calloc(1, sizeof *l);
  if (!l) {
    fail(-1, error, size, "out of memory");
    return NULL;
  }
  if (qt_config_load(dir, &l->config, error, size)) {
    free(l);
    return NULL;
  }
  if (l->config.variant != QT_BASE) {
    fail(-1, error, size, "%s: only Qwen3-TTS Base checkpoints are served (voice cloning)", dir);
    free(l);
    return NULL;
  }
  qt_memory_plan p;
  if (qt_plan(dir, 0, &p, error, size)) {
    free(l);
    return NULL;
  }
  // Metal holds the model file, the KV cache and the GPU scratch; the codec
  // weights and its scratch stay on the CPU.
  l->planned = p.weights + p.kv + p.scratch;
  if (!voice_wav || !*voice_wav) {
    fail(-1, error, size, "%s: a Qwen3-TTS Base model needs a default reference voice (--tts-voice WAV)", dir);
    free(l);
    return NULL;
  }
  if (!realpath(voice_wav, l->default_voice)) {
    fail(-1, error, size, "reference voice %s not found", voice_wav);
    free(l);
    return NULL;
  }
  snprintf(l->dir, sizeof l->dir, "%s", dir);
  snprintf(l->voices, sizeof l->voices, "%s", l->default_voice);
  char *slash = strrchr(l->voices, '/');
  if (slash)
    slash[1] = 0;
  pthread_mutex_init(&l->mu, NULL);
  return l;
}

void qt_lane_close(qt_lane *l) {
  if (!l)
    return;
  qt_engine_close(l->engine);
  for (uint32_t i = 0; i < l->cached; ++i)
    free(l->cache[i].xvector);
  pthread_mutex_destroy(&l->mu);
  free(l);
}

uint64_t qt_lane_planned_bytes(const qt_lane *l) { return l->planned; }

uint64_t qt_lane_resident_bytes(qt_lane *l) { return atomic_load(&l->resident); }

int qt_lane_unload(qt_lane *l) {
  if (pthread_mutex_trylock(&l->mu))
    return 0;
  int freed = l->engine != NULL;
  qt_engine_close(l->engine);
  l->engine = NULL;
  atomic_store(&l->resident, 0);
  pthread_mutex_unlock(&l->mu);
  return freed;
}

// One engine loads at a time in the process, so two lanes cannot both pass
// the headroom check before either allocates. The lane's bytes count as
// resident from the check on, so the server's chat admission sees them.
static pthread_mutex_t admit_mu = PTHREAD_MUTEX_INITIALIZER;

static int ensure_engine(qt_lane *l, char *error, size_t size) {
  if (l->engine)
    return 0;
  pthread_mutex_lock(&admit_mu);
  uint64_t allocated = 0, working_set = 0;
  qt_gpu_device_memory(&allocated, &working_set);
  if (working_set && allocated + l->planned > working_set) {
    pthread_mutex_unlock(&admit_mu);
    return fail(QT_LANE_NO_MEMORY, error, size,
                "Qwen3-TTS needs %.2f GiB of GPU memory; this process already holds %.2f of %.2f GiB",
                (double)l->planned / (1u << 30), (double)allocated / (1u << 30),
                (double)working_set / (1u << 30));
  }
  atomic_store(&l->resident, l->planned);
  l->engine = qt_engine_open(l->dir, 0, error, size);
  if (!l->engine)
    atomic_store(&l->resident, 0);
  // Keep the weights in memory between requests (QUENCH_TTS_PIN=0 opts out).
  const char *pin = getenv("QUENCH_TTS_PIN");
  if (l->engine && !(pin && !strcmp(pin, "0")) && qt_engine_pin(l->engine))
    fprintf(stderr, "qwen3-tts: cannot wire the weights in memory; idle requests may page them back in\n");
  pthread_mutex_unlock(&admit_mu);
  return l->engine ? 0 : -1;
}

static int valid_name(const char *s) {
  size_t n = 0;
  for (; s[n]; ++n)
    if (!isalnum((unsigned char)s[n]) && s[n] != '-' && s[n] != '_')
      return 0;
  return n > 0 && n <= 64;
}

// The cached or freshly computed x-vector of a voice; NULL with an error.
static const float *voice_xvector(qt_lane *l, const char *voice, int *rc, char *error, size_t size) {
  const char *name = voice && *voice ? voice : "";
  for (uint32_t i = 0; i < l->cached; ++i)
    if (!strcmp(l->cache[i].name, name))
      return l->cache[i].xvector;
  char path[PATH_MAX];
  if (*name) {
    if (!valid_name(name)) {
      *rc = fail(QT_LANE_BAD_REQUEST, error, size, "voice names use letters, digits, - and _ (at most 64)");
      return NULL;
    }
    snprintf(path, sizeof path, "%s%s.wav", l->voices, name);
  } else {
    snprintf(path, sizeof path, "%s", l->default_voice);
  }
  float *pcm = NULL;
  uint32_t rate = 0, channels = 0;
  char why[256] = {0};
  long frames = qt_wav_read(path, &pcm, &rate, &channels, why, sizeof why);
  if (frames <= 0) {
    *rc = fail(*name ? QT_LANE_BAD_REQUEST : -1, error, size, "voice %s: %s", *name ? name : path, why);
    return NULL;
  }
  float *x = malloc(l->config.talker.hidden * sizeof *x);
  int bad = !x || qt_engine_xvector(l->engine, pcm, (size_t)frames, rate, channels, x, error, size);
  free(pcm);
  if (bad) {
    free(x);
    *rc = fail(QT_LANE_BAD_REQUEST, error, size, "voice %s: %s", *name ? name : path,
               x ? error : "out of memory");
    return NULL;
  }
  voice_entry *e = &l->cache[l->cached < VOICE_CACHE ? l->cached++ : (l->next_slot++ % VOICE_CACHE)];
  free(e->xvector);
  snprintf(e->name, sizeof e->name, "%s", name);
  e->xvector = x;
  return x;
}

static int sentence_end(const char *t, size_t i) {
  unsigned char c = (unsigned char)t[i];
  if ((c == '.' || c == '!' || c == '?' || c == ';' || c == '\n') &&
      (t[i + 1] == ' ' || t[i + 1] == '\n' || t[i + 1] == 0))
    return 1;
  // 。！？ (E3 80 82, EF BC 81, EF BC 9F) end at their last byte.
  return i >= 2 && ((memcmp(t + i - 2, "\xE3\x80\x82", 3) == 0) ||
                    (memcmp(t + i - 2, "\xEF\xBC\x81", 3) == 0) ||
                    (memcmp(t + i - 2, "\xEF\xBC\x9F", 3) == 0));
}

uint32_t qt_lane_split(const char *t, size_t max, size_t *start, size_t *len, uint32_t cap) {
  size_t n = strlen(t), pos = 0;
  uint32_t count = 0;
  while (pos < n && count < cap) {
    while (pos < n && isspace((unsigned char)t[pos]))
      ++pos;
    if (pos >= n)
      break;
    size_t end = pos + max < n ? pos + max : n;
    if (end < n) {
      size_t cut = 0, space = 0;
      for (size_t i = pos; i < end; ++i) {
        if (sentence_end(t, i))
          cut = i + 1;
        if (t[i] == ' ')
          space = i;
      }
      if (cut > pos)
        end = cut;
      else if (isspace((unsigned char)t[end]))
        ; // the window ends at a word boundary
      else if (space > pos)
        end = space;
      else
        while (end > pos && ((unsigned char)t[end] & 0xC0) == 0x80)
          --end;
    }
    size_t e = end;
    while (e > pos && isspace((unsigned char)t[e - 1]))
      --e;
    if (e > pos) {
      start[count] = pos;
      len[count++] = e - pos;
    }
    pos = end;
  }
  return count;
}

typedef struct {
  qt_lane_audio_fn cb;
  void *ctx;
  uint32_t rate;
  int stopped;
} stream_bridge;

static int on_engine_audio(const float *pcm, size_t samples, void *ctx) {
  stream_bridge *b = ctx;
  if (b->cb(pcm, samples, b->rate, b->ctx)) {
    b->stopped = 1;
    return 1;
  }
  return 0;
}

static int run_pieces(qt_lane *l, const char *text, const char *voice,
                      qt_lane_audio_fn on_audio, void *ctx,
                      float **pcm, size_t *samples, uint32_t *rate,
                      char *error, size_t size) {
  if (pcm)
    *pcm = NULL;
  if (samples)
    *samples = 0;
  if (rate)
    *rate = l->config.sample_rate;
  size_t start[MAX_PIECES], len[MAX_PIECES];
  uint32_t pieces = qt_lane_split(text, PIECE_BYTES, start, len, MAX_PIECES);
  if (!pieces)
    return fail(QT_LANE_BAD_REQUEST, error, size, "the input has no text to speak");
  if (voice && *voice) {
    char path[PATH_MAX];
    if (!valid_name(voice))
      return fail(QT_LANE_BAD_REQUEST, error, size,
                  "voice names use letters, digits, - and _ (at most 64)");
    snprintf(path, sizeof path, "%s%s.wav", l->voices, voice);
    // OpenAI clients send their own voice names ("alloy"): use the default.
    if (access(path, R_OK))
      voice = NULL;
  }
  pthread_mutex_lock(&l->mu);
  int rc = ensure_engine(l, error, size);
  const float *x = rc ? NULL : voice_xvector(l, voice, &rc, error, size);
  float *out = NULL, *silence = NULL;
  size_t total = 0, gap = (size_t)l->config.sample_rate * GAP_MS / 1000;
  if (!rc && on_audio && pieces > 1 && gap) {
    silence = calloc(gap, sizeof *silence);
    if (!silence)
      rc = fail(-1, error, size, "out of memory");
  }
  char *piece = malloc(PIECE_BYTES + 1);
  if (!rc && !piece)
    rc = fail(-1, error, size, "out of memory");
  stream_bridge bridge = {.cb = on_audio, .ctx = ctx, .rate = l->config.sample_rate};
  for (uint32_t i = 0; !rc && i < pieces; ++i) {
    memcpy(piece, text + start[i], len[i]);
    piece[len[i]] = 0;
    for (char *c = piece; *c; ++c)
      if (*c == '\n' || *c == '\r' || *c == '\t')
        *c = ' ';
    qt_request r = {.language = "auto", .xvector = x};
    if (on_audio) {
      r.on_audio = on_engine_audio;
      r.ctx = &bridge;
    }
    qt_engine_sampling(l->engine, &r.sampling);
    r.sampling.seed = l->seed++;
    qt_result res;
    if (qt_engine_synthesize(l->engine, piece, &r, &res, error, size)) {
      rc = -1;
      break;
    }
    if (getenv("QUENCH_PROFILE_TTS"))
      fprintf(stderr,
            "qwen3-tts: piece %u/%u %u frames: prompt %.0f ms, prefill %.0f ms, talker %.0f ms "
            "(per frame %.2f wall, %.2f gpu, %.2f encode, max %.1f), codec %.0f ms, first audio %.0f ms, "
            "total %.0f ms, %ld page-ins\n",
            i + 1, pieces, res.frames, res.prompt_s * 1e3, res.prefill_s * 1e3, res.talker_s * 1e3,
            res.frame_ms, res.busy_ms, res.encode_ms, res.max_frame_ms, res.codec_s * 1e3,
            res.first_audio_s * 1e3, res.total_s * 1e3, res.page_faults);
    if (!bridge.stopped && !res.stopped)
      fprintf(stderr, "qwen3-tts: piece %u of %u reached its %u-frame cap without EOS; audio is cut\n",
              i + 1, pieces, res.frames);
    if (on_audio) {
      qt_result_free(&res);
      if (bridge.stopped) {
        rc = QT_LANE_STOPPED;
        break;
      }
      if (i + 1 < pieces && silence && on_audio(silence, gap, bridge.rate, ctx)) {
        rc = QT_LANE_STOPPED;
        break;
      }
      continue;
    }
    size_t add = res.samples + (i + 1 < pieces ? gap : 0);
    float *grown = realloc(out, (total + add) * sizeof *out);
    if (!grown) {
      qt_result_free(&res);
      rc = fail(-1, error, size, "out of memory");
      break;
    }
    out = grown;
    memcpy(out + total, res.pcm, res.samples * sizeof *out);
    memset(out + total + res.samples, 0, (add - res.samples) * sizeof *out);
    total += add;
    qt_result_free(&res);
  }
  pthread_mutex_unlock(&l->mu);
  free(silence);
  free(piece);
  if (rc) {
    free(out);
    return rc;
  }
  if (pcm)
    *pcm = out;
  if (samples)
    *samples = total;
  return 0;
}

int qt_lane_synthesize(qt_lane *l, const char *text, const char *voice, float **pcm,
                       size_t *samples, uint32_t *rate, char *error, size_t size) {
  return run_pieces(l, text, voice, NULL, NULL, pcm, samples, rate, error, size);
}

int qt_lane_synthesize_stream(qt_lane *l, const char *text, const char *voice,
                              qt_lane_audio_fn on_audio, void *ctx,
                              char *error, size_t size) {
  if (!l || !text || !on_audio)
    return fail(QT_LANE_BAD_REQUEST, error, size, "invalid streaming TTS request");
  return run_pieces(l, text, voice, on_audio, ctx, NULL, NULL, NULL, error, size);
}
