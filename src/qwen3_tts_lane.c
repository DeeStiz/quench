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
#include <strings.h>
#include <time.h>
#include <unistd.h>

enum { VOICE_CACHE = 8, PIECE_BYTES = 400, MAX_PIECES = 64, GAP_MS = 120 };

typedef struct {
  char name[65];
  float *xvector;
} voice_entry;

struct qt_lane {
  pthread_mutex_t mu;
  char dir[PATH_MAX], voices[PATH_MAX], default_voice[PATH_MAX];
  char default_speaker[32];
  qt_engine *engine;
  qt_config config;
  uint64_t planned;
  _Atomic uint64_t resident; // planned while the engine is open (read without mu)
  voice_entry cache[VOICE_CACHE];
  uint32_t cached, next_slot;
  uint64_t seed;
};

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int ends_with_ci(const char *s, const char *suffix) {
  size_t sn = strlen(s), xn = strlen(suffix);
  return sn >= xn && strcasecmp(s + sn - xn, suffix) == 0;
}

static int is_wav_path(const char *s) { return strchr(s, '/') != NULL || ends_with_ci(s, ".wav"); }

static int is_openai_voice(const char *s) {
  static const char *const k_names[] = {"alloy", "ash",  "ballad", "coral", "echo", "fable",
                                        "nova",  "onyx", "sage",   "shimmer", "verse"};
  for (size_t i = 0; i < sizeof k_names / sizeof *k_names; ++i)
    if (!strcasecmp(s, k_names[i]))
      return 1;
  return 0;
}

static const char *find_speaker_name(const qt_config *c, const char *voice) {
  if (!voice || !*voice || qt_speaker_id(c, voice) < 0)
    return NULL;
  for (uint32_t i = 0; i < c->speaker_count; ++i)
    if (!strcasecmp(c->speakers[i].name, voice))
      return c->speakers[i].name;
  return NULL;
}

// Lexicographically smallest speaker name so the default does not depend on
// JSON object hash order.
static const char *pick_default_speaker(const qt_config *c) {
  const char *best = NULL;
  for (uint32_t i = 0; i < c->speaker_count; ++i)
    if (!best || strcmp(c->speakers[i].name, best) < 0)
      best = c->speakers[i].name;
  return best;
}

static void format_speakers(const qt_config *c, char *buf, size_t size) {
  if (!buf || !size)
    return;
  buf[0] = 0;
  const char *names[QT_MAX_NAMES];
  uint32_t n = c->speaker_count < QT_MAX_NAMES ? c->speaker_count : QT_MAX_NAMES;
  for (uint32_t i = 0; i < n; ++i)
    names[i] = c->speakers[i].name;
  for (uint32_t i = 1; i < n; ++i) {
    const char *key = names[i];
    uint32_t j = i;
    while (j > 0 && strcmp(names[j - 1], key) > 0) {
      names[j] = names[j - 1];
      --j;
    }
    names[j] = key;
  }
  size_t off = 0;
  for (uint32_t i = 0; i < n && off + 1 < size; ++i) {
    int wrote = snprintf(buf + off, size - off, "%s%s", i ? ", " : "", names[i]);
    if (wrote < 0)
      break;
    off += (size_t)wrote < size - off ? (size_t)wrote : size - off - 1;
  }
}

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
  if (l->config.variant != QT_BASE && l->config.variant != QT_CUSTOM_VOICE) {
    fail(-1, error, size, "%s: only Qwen3-TTS Base and CustomVoice checkpoints are served", dir);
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
  if (l->config.variant == QT_BASE) {
    if (!voice_wav || !*voice_wav) {
      fail(-1, error, size,
           "%s: a Qwen3-TTS Base model needs a default reference voice (--tts-voice WAV)", dir);
      free(l);
      return NULL;
    }
    if (!realpath(voice_wav, l->default_voice)) {
      fail(-1, error, size, "reference voice %s not found", voice_wav);
      free(l);
      return NULL;
    }
    snprintf(l->voices, sizeof l->voices, "%s", l->default_voice);
    char *slash = strrchr(l->voices, '/');
    if (slash)
      slash[1] = 0;
  } else {
    const char *def = NULL;
    if (voice_wav && *voice_wav && !is_wav_path(voice_wav))
      def = find_speaker_name(&l->config, voice_wav);
    if (!def)
      def = pick_default_speaker(&l->config);
    if (!def) {
      fail(-1, error, size, "%s: CustomVoice checkpoint lists no speakers", dir);
      free(l);
      return NULL;
    }
    snprintf(l->default_speaker, sizeof l->default_speaker, "%s", def);
  }
  snprintf(l->dir, sizeof l->dir, "%s", dir);
  pthread_mutex_init(&l->mu, NULL);
  return l;
}

const qt_config *qt_lane_config(const qt_lane *l) { return l ? &l->config : NULL; }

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

static int resolve_request(const qt_lane *l, const char *voice, const char *language,
                           const char **resolved_voice, const char **resolved_speaker,
                           const char **resolved_lang, char *error, size_t size) {
  const char *lang = language && *language ? language : "auto";
  *resolved_voice = NULL;
  *resolved_speaker = NULL;
  *resolved_lang = lang;
  if (l->config.variant == QT_CUSTOM_VOICE) {
    if (!voice || !*voice) {
      *resolved_speaker = l->default_speaker;
    } else {
      const char *canon = find_speaker_name(&l->config, voice);
      if (canon) {
        *resolved_speaker = canon;
      } else if (is_openai_voice(voice)) {
        *resolved_speaker = l->default_speaker;
      } else {
        char valid[384];
        format_speakers(&l->config, valid, sizeof valid);
        return fail(QT_LANE_BAD_REQUEST, error, size, "unknown speaker '%s'; valid speakers: %s",
                    voice, valid);
      }
    }
    qt_voice v = {.language = lang, .speaker = *resolved_speaker};
    if (qt_voice_language(&l->config, &v) == -1)
      return fail(QT_LANE_BAD_REQUEST, error, size, "unknown language '%s'", lang);
  } else {
    if (voice && *voice) {
      char path[PATH_MAX];
      if (!valid_name(voice))
        return fail(QT_LANE_BAD_REQUEST, error, size,
                    "voice names use letters, digits, - and _ (at most 64)");
      snprintf(path, sizeof path, "%s%s.wav", l->voices, voice);
      // OpenAI clients send their own voice names ("alloy"): use the default.
      if (access(path, R_OK) == 0)
        *resolved_voice = voice;
    }
    qt_voice v = {.language = lang};
    if (qt_voice_language(&l->config, &v) == -1)
      return fail(QT_LANE_BAD_REQUEST, error, size, "unknown language '%s'", lang);
  }
  return 0;
}

static void log_piece(uint32_t i, uint32_t pieces, const qt_result *res) {
  if (getenv("QUENCH_PROFILE_TTS"))
    fprintf(stderr,
            "qwen3-tts: piece %u/%u %u frames: prompt %.0f ms, prefill %.0f ms, talker %.0f ms "
            "(per frame %.2f wall, %.2f gpu, %.2f encode, max %.1f), codec %.0f ms, first audio %.0f ms, "
            "total %.0f ms, %ld page-ins\n",
            i + 1, pieces, res->frames, res->prompt_s * 1e3, res->prefill_s * 1e3,
            res->talker_s * 1e3, res->frame_ms, res->busy_ms, res->encode_ms, res->max_frame_ms,
            res->codec_s * 1e3, res->first_audio_s * 1e3, res->total_s * 1e3, res->page_faults);
  if (!res->stopped)
    fprintf(stderr, "qwen3-tts: piece %u of %u reached its %u-frame cap without EOS; audio is cut\n",
            i + 1, pieces, res->frames);
}

static void copy_piece_text(char *dst, const char *src, size_t len) {
  memcpy(dst, src, len);
  dst[len] = 0;
  for (char *c = dst; *c; ++c)
    if (*c == '\n' || *c == '\r' || *c == '\t')
      *c = ' ';
}

int qt_lane_synthesize(qt_lane *l, const char *text, const char *voice, float **pcm,
                       size_t *samples, uint32_t *rate, char *error, size_t size) {
  return qt_lane_synthesize_ex(l, text, voice, NULL, pcm, samples, rate, error, size);
}

int qt_lane_synthesize_ex(qt_lane *l, const char *text, const char *voice,
                          const char *language, float **pcm, size_t *samples,
                          uint32_t *rate, char *error, size_t size) {
  *pcm = NULL;
  *samples = 0;
  *rate = l->config.sample_rate;
  if (!text)
    return fail(QT_LANE_BAD_REQUEST, error, size, "the input has no text to speak");
  size_t start[MAX_PIECES], len[MAX_PIECES];
  uint32_t pieces = qt_lane_split(text, PIECE_BYTES, start, len, MAX_PIECES);
  if (!pieces)
    return fail(QT_LANE_BAD_REQUEST, error, size, "the input has no text to speak");
  const char *resolved_voice = NULL, *speaker = NULL, *lang = NULL;
  int rc = resolve_request(l, voice, language, &resolved_voice, &speaker, &lang, error, size);
  if (rc)
    return rc;
  pthread_mutex_lock(&l->mu);
  rc = ensure_engine(l, error, size);
  const float *x = (!rc && l->config.variant == QT_BASE)
                       ? voice_xvector(l, resolved_voice, &rc, error, size)
                       : NULL;
  float *out = NULL;
  size_t total = 0, gap = (size_t)l->config.sample_rate * GAP_MS / 1000;
  char *piece = malloc(PIECE_BYTES + 1);
  if (!rc && !piece)
    rc = fail(-1, error, size, "out of memory");
  for (uint32_t i = 0; !rc && i < pieces; ++i) {
    copy_piece_text(piece, text + start[i], len[i]);
    qt_request r = {.language = lang, .xvector = x, .speaker = speaker};
    qt_engine_sampling(l->engine, &r.sampling);
    r.sampling.seed = l->seed++;
    qt_result res;
    if (qt_engine_synthesize(l->engine, piece, &r, &res, error, size)) {
      rc = -1;
      break;
    }
    log_piece(i, pieces, &res);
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
  free(piece);
  if (rc) {
    free(out);
    return rc;
  }
  *pcm = out;
  *samples = total;
  return 0;
}

typedef struct {
  qt_lane_audio_fn on_audio;
  void *ctx;
  uint32_t rate;
  size_t samples_emitted;
  double start_s;
  double first_audio_s;
  int got_audio;
  int cancelled;
} stream_ctx;

static int stream_adapter(const float *pcm, size_t samples, void *arg) {
  stream_ctx *sc = arg;
  if (!samples)
    return 0;
  if (!sc->got_audio) {
    sc->got_audio = 1;
    sc->first_audio_s = now_s() - sc->start_s;
  }
  sc->samples_emitted += samples;
  if (sc->on_audio(pcm, samples, sc->rate, sc->ctx)) {
    sc->cancelled = 1;
    return 1;
  }
  return 0;
}

int qt_lane_synthesize_stream(qt_lane *l, const char *text, const char *voice,
                              const char *language, qt_lane_audio_fn on_audio, void *ctx,
                              qt_lane_stats *stats, char *error, size_t size) {
  if (stats)
    memset(stats, 0, sizeof *stats);
  if (!text)
    return fail(QT_LANE_BAD_REQUEST, error, size, "the input has no text to speak");
  if (!on_audio)
    return fail(QT_LANE_BAD_REQUEST, error, size, "missing audio callback");
  size_t start[MAX_PIECES], len[MAX_PIECES];
  uint32_t pieces = qt_lane_split(text, PIECE_BYTES, start, len, MAX_PIECES);
  if (!pieces)
    return fail(QT_LANE_BAD_REQUEST, error, size, "the input has no text to speak");
  const char *resolved_voice = NULL, *speaker = NULL, *lang = NULL;
  int rc = resolve_request(l, voice, language, &resolved_voice, &speaker, &lang, error, size);
  if (rc)
    return rc;
  double t0 = now_s();
  stream_ctx sc = {.on_audio = on_audio, .ctx = ctx, .rate = l->config.sample_rate, .start_s = t0};
  int all_stopped = 1;
  pthread_mutex_lock(&l->mu);
  rc = ensure_engine(l, error, size);
  const float *x = (!rc && l->config.variant == QT_BASE)
                       ? voice_xvector(l, resolved_voice, &rc, error, size)
                       : NULL;
  size_t gap = (size_t)l->config.sample_rate * GAP_MS / 1000;
  char *piece = malloc(PIECE_BYTES + 1);
  if (!rc && !piece)
    rc = fail(-1, error, size, "out of memory");
  for (uint32_t i = 0; !rc && i < pieces; ++i) {
    copy_piece_text(piece, text + start[i], len[i]);
    qt_request r = {.language = lang,
                    .xvector = x,
                    .speaker = speaker,
                    .on_audio = stream_adapter,
                    .ctx = &sc};
    qt_engine_sampling(l->engine, &r.sampling);
    r.sampling.seed = l->seed++;
    qt_result res;
    int synth_rc = qt_engine_synthesize(l->engine, piece, &r, &res, error, size);
    if (sc.cancelled) {
      if (!synth_rc)
        qt_result_free(&res);
      rc = QT_LANE_CANCELLED;
      break;
    }
    if (synth_rc) {
      rc = -1;
      break;
    }
    log_piece(i, pieces, &res);
    all_stopped &= res.stopped;
    size_t piece_samples = res.samples;
    qt_result_free(&res);
    if (i + 1 < pieces && gap && piece_samples > 0) {
      float zeros[1024] = {0};
      size_t rem = gap;
      while (rem) {
        size_t chunk = rem < 1024 ? rem : 1024;
        if (sc.on_audio(zeros, chunk, sc.rate, sc.ctx)) {
          sc.cancelled = 1;
          rc = QT_LANE_CANCELLED;
          break;
        }
        sc.samples_emitted += chunk;
        rem -= chunk;
      }
    }
  }
  pthread_mutex_unlock(&l->mu);
  free(piece);
  if (stats) {
    stats->sample_rate = l->config.sample_rate;
    stats->duration_s = sc.rate ? (double)sc.samples_emitted / (double)sc.rate : 0.0;
    stats->total_s = now_s() - t0;
    stats->first_audio_s = sc.first_audio_s;
    stats->stopped = all_stopped;
  }
  return rc;
}
