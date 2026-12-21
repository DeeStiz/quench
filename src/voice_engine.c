// Voice lane: Supertonic 2 TTS (44.1 kHz, CPU/ONNX), Qwen3-TTS (24 kHz,
// Metal talker + CPU codec, src/qwen3_tts_lane.c) and Qwen3-ASR 0.6B
// (16 kHz, CPU/ONNX). Supertonic and ASR use no GPU memory; Qwen3-TTS
// checks GPU headroom when it loads and can be unloaded (qv_tts_unload).
#include "lane_abi.h"
#include "voice_engine.h"

QUENCH_EXPORT_LANE_ABI(QD_LANE_PLUGIN_VOICE, "voice", qv_voice_lane_api)

#include "fish_voice.h"
#include "qwen3_tts.h"
#include "qwen3_tts_lane.h"
#include "qwen_asr.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct qv_tts {
  fish_voice *voice;
  qt_lane *native; // Qwen3-TTS instead of Supertonic
  pthread_mutex_t mu;
};

struct qv_asr {
  qwen_asr *asr;
  pthread_mutex_t mu;
};

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int set_error(char *error, size_t size, const char *fmt, ...) {
  if (error && size) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
  }
  return -1;
}

static void put_u16le(uint8_t *p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xffu);
  p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static void put_u32le(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xffu);
  p[1] = (uint8_t)((v >> 8) & 0xffu);
  p[2] = (uint8_t)((v >> 16) & 0xffu);
  p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static uint16_t get_u16le(const uint8_t *p) {
  return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t get_u32le(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

// Normalize common UTF-8 punctuation to ASCII so Supertonic's 128-entry
// ASCII character indexer handles natural LLM prose cleanly.
static size_t sanitize_ascii(const char *src, char *dst, size_t cap) {
  size_t out = 0;
  const unsigned char *p = (const unsigned char *)src;
  int prev_space = 1;
  while (*p && out + 1 < cap) {
    unsigned char c = *p;
    if (c < 128) {
      if (c == '\r' || c == '\n' || c == '\t')
        c = ' ';
      if (c == ' ') {
        if (!prev_space) {
          dst[out++] = ' ';
          prev_space = 1;
        }
      } else if (c >= 32 && c < 127) {
        dst[out++] = (char)c;
        prev_space = 0;
      }
      ++p;
    } else if (c == 0xE2 && p[1] == 0x80) {
      unsigned char b2 = p[2];
      char repl = 0;
      if (b2 == 0x98 || b2 == 0x99)
        repl = '\''; // smart single quotes
      else if (b2 == 0x9C || b2 == 0x9D)
        repl = '"'; // smart double quotes
      else if (b2 == 0x93 || b2 == 0x94)
        repl = '-'; // en/em dash
      else if (b2 == 0xA6)
        repl = '.'; // ellipsis
      if (repl) {
        dst[out++] = repl;
        prev_space = 0;
      }
      p += (p[1] && p[2]) ? 3 : 1;
    } else {
      // Skip unsupported multibyte UTF-8 sequence.
      ++p;
      while ((*p & 0xC0) == 0x80)
        ++p;
    }
  }
  while (out > 0 && dst[out - 1] == ' ')
    --out;
  dst[out] = 0;
  return out;
}

static void encode_pcm16le(const float *pcm, size_t samples, uint8_t *dst) {
  for (size_t i = 0; i < samples; ++i) {
    float s = pcm[i];
    if (!isfinite(s))
      s = 0.0f;
    if (s > 1.0f)
      s = 1.0f;
    else if (s < -1.0f)
      s = -1.0f;
    long v = lrintf(s * 32767.0f);
    if (v > 32767)
      v = 32767;
    if (v < -32768)
      v = -32768;
    put_u16le(dst + i * 2, (uint16_t)(int16_t)v);
  }
}

static int encode_wav_pcm16(const float *pcm, size_t samples,
                            uint32_t sample_rate, uint8_t **out_data,
                            size_t *out_len) {
  if (!pcm || !samples || samples > (size_t)(UINT32_MAX - 44) / 2)
    return -1;
  uint32_t data_bytes = (uint32_t)(samples * 2);
  size_t total = 44u + data_bytes;
  uint8_t *buf = malloc(total);
  if (!buf)
    return -1;
  memcpy(buf + 0, "RIFF", 4);
  put_u32le(buf + 4, 36u + data_bytes);
  memcpy(buf + 8, "WAVE", 4);
  memcpy(buf + 12, "fmt ", 4);
  put_u32le(buf + 16, 16u);
  put_u16le(buf + 20, 1u); // PCM
  put_u16le(buf + 22, 1u); // mono
  put_u32le(buf + 24, sample_rate);
  put_u32le(buf + 28, sample_rate * 2u);
  put_u16le(buf + 32, 2u);
  put_u16le(buf + 34, 16u);
  memcpy(buf + 36, "data", 4);
  put_u32le(buf + 40, data_bytes);
  encode_pcm16le(pcm, samples, buf + 44);
  *out_data = buf;
  *out_len = total;
  return 0;
}

qv_tts *qv_tts_open(const char *model_dir, char *error, size_t err_size) {
  return qv_tts_open_voice(model_dir, NULL, error, err_size);
}

qv_tts *qv_tts_open_voice(const char *model_dir, const char *voice_wav, char *error,
                          size_t err_size) {
  if (!model_dir || !*model_dir) {
    set_error(error, err_size, "missing TTS model directory");
    return NULL;
  }
  if (qt_is_checkpoint(model_dir)) {
    qv_tts *t = calloc(1, sizeof *t);
    if (!t) {
      set_error(error, err_size, "out of memory");
      return NULL;
    }
    if (!(t->native = qt_lane_open(model_dir, voice_wav, error, err_size))) {
      free(t);
      return NULL;
    }
    pthread_mutex_init(&t->mu, NULL);
    return t;
  }
  fish_voice *v = fish_voice_open(model_dir, 1);
  if (!v) {
    set_error(error, err_size,
              "cannot open Supertonic 2 TTS model in %s (requires ONNX Runtime)",
              model_dir);
    return NULL;
  }
  qv_tts *t = calloc(1, sizeof *t);
  if (!t) {
    fish_voice_close(v);
    set_error(error, err_size, "out of memory");
    return NULL;
  }
  t->voice = v;
  pthread_mutex_init(&t->mu, NULL);
  return t;
}

void qv_tts_close(qv_tts *t) {
  if (!t)
    return;
  pthread_mutex_destroy(&t->mu);
  qt_lane_close(t->native);
  if (t->voice)
    fish_voice_close(t->voice);
  free(t);
}

const char *qv_tts_device(const qv_tts *t) { return t && t->native ? "metal" : "cpu"; }
const char *qv_tts_architecture(const qv_tts *t) {
  return t && t->native ? "qwen3_tts" : "supertonic2";
}
uint64_t qv_tts_resident_bytes(qv_tts *t) {
  return t && t->native ? qt_lane_resident_bytes(t->native) : 0;
}
uint64_t qv_tts_planned_bytes(const qv_tts *t) {
  return t && t->native ? qt_lane_planned_bytes(t->native) : 0;
}
int qv_tts_unload(qv_tts *t) { return t && t->native ? qt_lane_unload(t->native) : 0; }

static int native_synthesize(qv_tts *t, const char *text, const char *voice,
                             qv_tts_result *out, char *error, size_t err_size) {
  double start = now_s();
  float *pcm = NULL;
  size_t samples = 0;
  uint32_t rate = 0;
  int rc = qt_lane_synthesize(t->native, text, voice, &pcm, &samples, &rate, error, err_size);
  if (rc == QT_LANE_NO_MEMORY)
    return QV_TTS_NO_MEMORY;
  if (rc == QT_LANE_BAD_REQUEST)
    return QV_TTS_BAD_REQUEST;
  if (rc)
    return -1;
  if (!samples || encode_wav_pcm16(pcm, samples, rate, &out->wav_data, &out->wav_len)) {
    free(pcm);
    return set_error(error, err_size, samples ? "WAV encoding failed" : "empty TTS output");
  }
  free(pcm);
  out->sample_rate = rate;
  out->duration_s = (double)samples / rate;
  out->total_s = now_s() - start;
  return 0;
}

int qv_tts_synthesize_wav(qv_tts *t, const char *text, qv_tts_result *out,
                          char *error, size_t err_size) {
  return qv_tts_synthesize_voice_wav(t, text, NULL, out, error, err_size);
}

typedef struct {
  qv_tts_pcm_fn cb;
  void *ctx;
  uint8_t *buf;
  size_t cap;
  int oom;
} pcm_stream_bridge;

static int on_native_pcm(const float *pcm, size_t samples, uint32_t rate, void *ctx) {
  pcm_stream_bridge *b = ctx;
  if (!samples)
    return 0;
  if (samples > SIZE_MAX / 2u) {
    b->oom = 1;
    return 1;
  }
  size_t bytes = samples * 2u;
  if (bytes > b->cap) {
    uint8_t *grown = realloc(b->buf, bytes);
    if (!grown) {
      b->oom = 1;
      return 1;
    }
    b->buf = grown;
    b->cap = bytes;
  }
  encode_pcm16le(pcm, samples, b->buf);
  return b->cb(b->buf, bytes, rate, b->ctx);
}

int qv_tts_synthesize_stream(qv_tts *t, const char *text, const char *voice,
                             qv_tts_pcm_fn on_pcm, void *ctx,
                             char *error, size_t err_size) {
  if (!t || !text || !on_pcm)
    return set_error(error, err_size, "invalid streaming TTS request");
  size_t raw_len = strlen(text);
  if (!raw_len || raw_len > 8192)
    return set_error(error, err_size, "input text must be 1..8192 bytes");
  if (t->native) {
    pcm_stream_bridge b = {.cb = on_pcm, .ctx = ctx};
    int rc = qt_lane_synthesize_stream(t->native, text, voice, on_native_pcm,
                                       &b, error, err_size);
    free(b.buf);
    if (b.oom)
      return set_error(error, err_size, "out of memory");
    if (rc == QT_LANE_NO_MEMORY)
      return QV_TTS_NO_MEMORY;
    if (rc == QT_LANE_BAD_REQUEST)
      return QV_TTS_BAD_REQUEST;
    if (rc == QT_LANE_STOPPED)
      return QV_TTS_STOPPED;
    return rc ? -1 : 0;
  }
  qv_tts_result res = {0};
  int rc = qv_tts_synthesize_voice_wav(t, text, NULL, &res, error, err_size);
  if (rc)
    return rc;
  if (res.wav_len > 44 && on_pcm(res.wav_data + 44, res.wav_len - 44, res.sample_rate, ctx))
    rc = QV_TTS_STOPPED;
  qv_tts_result_free(&res);
  return rc;
}

int qv_tts_synthesize_voice_wav(qv_tts *t, const char *text, const char *voice,
                                qv_tts_result *out, char *error, size_t err_size) {
  if (!t || !text || !out)
    return set_error(error, err_size, "invalid TTS request");
  memset(out, 0, sizeof *out);
  size_t raw_len = strlen(text);
  if (!raw_len || raw_len > 8192)
    return set_error(error, err_size, "input text must be 1..8192 bytes");
  if (t->native)
    return native_synthesize(t, text, voice, out, error, err_size);

  char *clean = malloc(raw_len + 1);
  if (!clean)
    return set_error(error, err_size, "out of memory");
  size_t clean_len = sanitize_ascii(text, clean, raw_len + 1);
  if (!clean_len) {
    free(clean);
    return set_error(error, err_size, "input contains no speakable ASCII text");
  }

  double start = now_s();
  float *all_pcm = NULL;
  size_t all_len = 0;
  size_t all_cap = 0;
  enum { MAX_CHUNK = 240, PAUSE_SAMPLES = 7056 }; // 160 ms @ 44.1 kHz

  pthread_mutex_lock(&t->mu);
  size_t pos = 0;
  int rc = 0;
  while (pos < clean_len) {
    while (pos < clean_len && clean[pos] == ' ')
      ++pos;
    if (pos >= clean_len)
      break;
    size_t rem = clean_len - pos;
    size_t take = rem;
    if (take > MAX_CHUNK) {
      // Prefer splitting on sentence punctuation, else word boundary.
      size_t best = 0;
      for (size_t i = MAX_CHUNK; i > 40; --i) {
        char ch = clean[pos + i - 1];
        if ((ch == '.' || ch == '!' || ch == '?') &&
            (pos + i == clean_len || clean[pos + i] == ' ')) {
          best = i;
          break;
        }
      }
      if (!best) {
        for (size_t i = MAX_CHUNK; i > 20; --i) {
          if (clean[pos + i] == ' ') {
            best = i;
            break;
          }
        }
      }
      take = best ? best : MAX_CHUNK;
    }
    char chunk[MAX_CHUNK + 1];
    memcpy(chunk, clean + pos, take);
    chunk[take] = 0;
    pos += take;

    size_t part_len = 0;
    float *part = fish_voice_render(t->voice, chunk, &part_len, NULL, NULL);
    if (!part || !part_len) {
      free(part);
      rc = set_error(error, err_size, "Supertonic synthesis failed for chunk");
      break;
    }
    size_t gap = all_len ? PAUSE_SAMPLES : 0;
    if (all_len + gap + part_len > all_cap) {
      size_t next_cap = all_cap ? all_cap * 2 : (all_len + gap + part_len);
      while (next_cap < all_len + gap + part_len)
        next_cap *= 2;
      float *grown = realloc(all_pcm, next_cap * sizeof(float));
      if (!grown) {
        free(part);
        rc = set_error(error, err_size, "out of memory assembling audio");
        break;
      }
      all_pcm = grown;
      all_cap = next_cap;
    }
    if (gap)
      memset(all_pcm + all_len, 0, gap * sizeof(float));
    memcpy(all_pcm + all_len + gap, part, part_len * sizeof(float));
    all_len += gap + part_len;
    free(part);
  }
  pthread_mutex_unlock(&t->mu);
  free(clean);

  if (rc || !all_len) {
    free(all_pcm);
    return rc ? rc : set_error(error, err_size, "empty TTS synthesis output");
  }

  uint8_t *wav = NULL;
  size_t wav_len = 0;
  if (encode_wav_pcm16(all_pcm, all_len, 44100u, &wav, &wav_len)) {
    free(all_pcm);
    return set_error(error, err_size, "WAV encoding failed");
  }
  free(all_pcm);

  out->wav_data = wav;
  out->wav_len = wav_len;
  out->sample_rate = 44100u;
  out->duration_s = (double)all_len / 44100.0;
  out->total_s = now_s() - start;
  return 0;
}

void qv_tts_result_free(qv_tts_result *out) {
  if (!out)
    return;
  free(out->wav_data);
  memset(out, 0, sizeof *out);
}

// ---- ASR (Qwen3-ASR 0.6B, 16 kHz mono float) ------------------------------

static int decode_wav_to_16k_mono(const uint8_t *wav, size_t len,
                                  float **out_pcm, int *out_count,
                                  double *out_dur_s, char *error,
                                  size_t err_size) {
  if (!wav || len < 44 || memcmp(wav, "RIFF", 4) != 0 ||
      memcmp(wav + 8, "WAVE", 4) != 0)
    return set_error(error, err_size, "expected a RIFF/WAVE audio file");

  int have_fmt = 0;
  uint16_t audio_fmt = 0, channels = 0, bits = 0;
  uint32_t rate = 0;
  const uint8_t *data_ptr = NULL;
  size_t data_bytes = 0;

  size_t off = 12;
  while (off + 8 <= len) {
    const uint8_t *id = wav + off;
    uint32_t sz = get_u32le(wav + off + 4);
    off += 8;
    size_t avail = len - off;
    size_t chunk_len = sz <= avail ? sz : avail;
    if (memcmp(id, "fmt ", 4) == 0) {
      if (chunk_len < 16)
        return set_error(error, err_size, "truncated WAV fmt chunk");
      audio_fmt = get_u16le(wav + off + 0);
      channels = get_u16le(wav + off + 2);
      rate = get_u32le(wav + off + 4);
      bits = get_u16le(wav + off + 14);
      have_fmt = 1;
    } else if (memcmp(id, "data", 4) == 0) {
      data_ptr = wav + off;
      data_bytes = (sz == 0xFFFFFFFFu) ? avail : chunk_len;
      break;
    }
    off += chunk_len + (chunk_len & 1u);
  }
  if (!have_fmt || !data_ptr || !data_bytes)
    return set_error(error, err_size, "WAV missing fmt or data chunk");
  if (channels < 1 || channels > 8 || rate < 8000 || rate > 192000)
    return set_error(error, err_size, "unsupported WAV channels (%u) or rate (%u)",
                     channels, rate);
  int supported = (audio_fmt == 1 && (bits == 16 || bits == 24)) ||
                  (audio_fmt == 3 && bits == 32);
  if (!supported)
    return set_error(error, err_size,
                     "WAV must be 16/24-bit PCM or 32-bit float (got fmt=%u bits=%u)",
                     audio_fmt, bits);

  size_t bytes_per_sample = bits / 8u;
  size_t frame_bytes = bytes_per_sample * channels;
  size_t frames = data_bytes / frame_bytes;
  if (!frames)
    return set_error(error, err_size, "WAV contains zero audio frames");
  double dur = (double)frames / (double)rate;
  if (dur > 120.0)
    return set_error(error, err_size, "audio exceeds 120 s limit (%.1f s)", dur);

  float *mono = malloc(frames * sizeof(float));
  if (!mono)
    return set_error(error, err_size, "out of memory decoding WAV");
  float inv_ch = 1.0f / (float)channels;
  for (size_t i = 0; i < frames; ++i) {
    float acc = 0.0f;
    const uint8_t *fp = data_ptr + i * frame_bytes;
    for (uint16_t ch = 0; ch < channels; ++ch) {
      const uint8_t *sp = fp + ch * bytes_per_sample;
      float v = 0.0f;
      if (audio_fmt == 1 && bits == 16) {
        int16_t s16 = (int16_t)get_u16le(sp);
        v = (float)s16 / 32768.0f;
      } else if (audio_fmt == 1 && bits == 24) {
        int32_t s24 = (int32_t)sp[0] | ((int32_t)sp[1] << 8) |
                      ((int32_t)(int8_t)sp[2] << 16);
        v = (float)s24 / 8388608.0f;
      } else {
        uint32_t u = get_u32le(sp);
        memcpy(&v, &u, sizeof v);
        if (!isfinite(v))
          v = 0.0f;
      }
      acc += v;
    }
    mono[i] = acc * inv_ch;
  }

  if (rate == 16000) {
    *out_pcm = mono;
    *out_count = (int)frames;
    *out_dur_s = dur;
    return 0;
  }

  // Resample to 16 kHz mono: box-average when downsampling, linear interp when upsampling.
  size_t out_n = (size_t)llround((double)frames * 16000.0 / (double)rate);
  if (out_n < 160)
    out_n = 160;
  float *res = malloc(out_n * sizeof(float));
  if (!res) {
    free(mono);
    return set_error(error, err_size, "out of memory resampling WAV");
  }
  double step = (double)rate / 16000.0;
  if (step > 1.0) {
    for (size_t i = 0; i < out_n; ++i) {
      double lo = (double)i * step;
      double hi = lo + step;
      size_t a = (size_t)lo;
      size_t b = (size_t)ceil(hi);
      if (a >= frames)
        a = frames - 1;
      if (b > frames)
        b = frames;
      if (b <= a)
        b = a + 1;
      double sum = 0.0;
      for (size_t k = a; k < b; ++k)
        sum += mono[k];
      res[i] = (float)(sum / (double)(b - a));
    }
  } else {
    for (size_t i = 0; i < out_n; ++i) {
      double pos = (double)i * step;
      size_t idx = (size_t)pos;
      double frac = pos - (double)idx;
      float s0 = mono[idx < frames ? idx : frames - 1];
      float s1 = mono[(idx + 1) < frames ? (idx + 1) : frames - 1];
      res[i] = (float)(s0 + (s1 - s0) * frac);
    }
  }
  free(mono);
  *out_pcm = res;
  *out_count = (int)out_n;
  *out_dur_s = dur;
  return 0;
}

qv_asr *qv_asr_open(const char *model_dir, char *error, size_t err_size) {
  if (!model_dir || !*model_dir) {
    set_error(error, err_size, "missing ASR model directory");
    return NULL;
  }
  qwen_asr *a = qwen_asr_open(model_dir);
  if (!a) {
    set_error(error, err_size,
              "cannot open Qwen3-ASR model in %s (requires ONNX Runtime)",
              model_dir);
    return NULL;
  }
  qv_asr *ctx = calloc(1, sizeof *ctx);
  if (!ctx) {
    qwen_asr_close(a);
    set_error(error, err_size, "out of memory");
    return NULL;
  }
  ctx->asr = a;
  pthread_mutex_init(&ctx->mu, NULL);
  return ctx;
}

void qv_asr_close(qv_asr *a) {
  if (!a)
    return;
  pthread_mutex_destroy(&a->mu);
  qwen_asr_close(a->asr);
  free(a);
}

int qv_asr_transcribe_wav(qv_asr *a, const uint8_t *wav, size_t wav_len,
                          qv_asr_result *out, char *error, size_t err_size) {
  if (!a || !wav || !out)
    return set_error(error, err_size, "invalid ASR request");
  memset(out, 0, sizeof *out);

  double start = now_s();
  float *pcm = NULL;
  int count = 0;
  double dur = 0.0;
  if (decode_wav_to_16k_mono(wav, wav_len, &pcm, &count, &dur, error, err_size))
    return -1;

  char text[4096] = {0};
  pthread_mutex_lock(&a->mu);
  int rc = qwen_asr_transcribe(a->asr, pcm, count, text, sizeof text, NULL);
  pthread_mutex_unlock(&a->mu);
  free(pcm);
  if (rc)
    return set_error(error, err_size, "Qwen3-ASR transcription failed");

  // Trim leading/trailing whitespace.
  char *p = text;
  while (*p && isspace((unsigned char)*p))
    ++p;
  size_t n = strlen(p);
  while (n > 0 && isspace((unsigned char)p[n - 1]))
    p[--n] = 0;

  out->text = strdup(p);
  if (!out->text)
    return set_error(error, err_size, "out of memory");
  out->audio_s = dur;
  out->total_s = now_s() - start;
  return 0;
}

void qv_asr_result_free(qv_asr_result *out) {
  if (!out)
    return;
  free(out->text);
  memset(out, 0, sizeof *out);
}
