// Qwen3-TTS reference audio on the CPU: WAV reading, resampling to 24 kHz,
// the speaker encoder's log-mel and its ECAPA-TDNN x-vector
// (docs/qwen3-tts.md, "Voice cloning"). Accelerate does the FFT and every
// convolution (one sgemm per kernel tap over time-major rows).
#include "qwen3_tts_cpu.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (error && size) {
    va_list ap;
    va_start(ap, format);
    vsnprintf(error, size, format, ap);
    va_end(ap);
  }
  return -1;
}

// ---- WAV -----------------------------------------------------------------

static uint32_t rd32(const uint8_t *p) {
  return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }

long qt_wav_read(const char *path, float **pcm, uint32_t *rate, uint32_t *channels, char *error,
                 size_t size) {
  *pcm = NULL;
  FILE *f = fopen(path, "rb");
  if (!f)
    return fail(error, size, "cannot open %s", path);
  uint8_t head[12], chunk[8], fmt[40] = {0};
  uint16_t format = 0, bits = 0, ch = 0;
  uint32_t sr = 0;
  int have_fmt = 0;
  long frames = -1;
  if (fread(head, 1, 12, f) != 12 || memcmp(head, "RIFF", 4) || memcmp(head + 8, "WAVE", 4)) {
    fclose(f);
    return fail(error, size, "%s: not a RIFF/WAVE file", path);
  }
  while (fread(chunk, 1, 8, f) == 8) {
    uint32_t n = rd32(chunk + 4);
    if (!memcmp(chunk, "fmt ", 4)) {
      if (n < 16 || fread(fmt, 1, n < sizeof fmt ? n : sizeof fmt, f) != (n < sizeof fmt ? n : sizeof fmt))
        break;
      if (n > sizeof fmt && fseek(f, (long)(n - sizeof fmt), SEEK_CUR))
        break;
      format = rd16(fmt), ch = rd16(fmt + 2), sr = rd32(fmt + 4), bits = rd16(fmt + 14);
      if (format == 0xFFFE && n >= 26)
        format = rd16(fmt + 24); // WAVE_FORMAT_EXTENSIBLE subformat
      have_fmt = 1;
    } else if (!memcmp(chunk, "data", 4) && have_fmt) {
      int bytes = bits / 8;
      int ok = ch && sr && ((format == 1 && bytes >= 1 && bytes <= 4) ||
                            (format == 3 && (bytes == 4 || bytes == 8)));
      if (!ok)
        break;
      size_t count = n / ((size_t)bytes * ch);
      uint8_t *raw = malloc(count * bytes * ch + 1);
      float *out = malloc((count ? count : 1) * ch * sizeof *out);
      size_t got = raw ? fread(raw, 1, count * bytes * ch, f) : 0;
      if (!raw || !out) {
        free(raw), free(out);
        break;
      }
      count = got / ((size_t)bytes * ch);
      for (size_t i = 0; i < count * ch; ++i) {
        const uint8_t *p = raw + i * (size_t)bytes;
        float v;
        if (format == 3 && bytes == 4) {
          uint32_t u = rd32(p);
          memcpy(&v, &u, 4);
        } else if (format == 3) {
          uint64_t u = (uint64_t)rd32(p) | (uint64_t)rd32(p + 4) << 32;
          double d;
          memcpy(&d, &u, 8);
          v = (float)d;
        } else if (bytes == 1)
          v = ((float)p[0] - 128) / 128.f;
        else if (bytes == 2)
          v = (float)(int16_t)rd16(p) / 32768.f;
        else if (bytes == 3)
          v = (float)((int32_t)((uint32_t)p[0] << 8 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 24) >> 8) /
              8388608.f;
        else
          v = (float)((double)(int32_t)rd32(p) / 2147483648.0);
        out[i] = v;
      }
      free(raw);
      *pcm = out, *rate = sr, *channels = ch;
      frames = (long)count;
      break;
    } else if (fseek(f, (long)(n + (n & 1)), SEEK_CUR))
      break;
  }
  fclose(f);
  if (frames < 0)
    return fail(error, size, "%s: unsupported or truncated WAV (need PCM or float data)", path);
  return frames;
}

// ---- Resampling --------------------------------------------------------------

enum { RS_ZEROS = 24 };            // zero crossings each side at the cutoff
static const double RS_ROLLOFF = .95, RS_BETA = 9.0;

static double bessel_i0(double x) {
  double sum = 1, term = 1;
  for (int k = 1; k < 64; ++k) {
    term *= (x / (2 * k)) * (x / (2 * k));
    sum += term;
    if (term < 1e-17 * sum)
      break;
  }
  return sum;
}

// The lowpass kernel at offset x input samples, cutoff fc (cycles/sample x2).
static double rs_kernel(double x, double fc, double half) {
  if (fabs(x) >= half)
    return 0;
  double r = x / half, s = x * fc;
  double sinc = fabs(s) < 1e-12 ? 1 : sin(M_PI * s) / (M_PI * s);
  return fc * sinc * bessel_i0(RS_BETA * sqrt(1 - r * r)) / bessel_i0(RS_BETA);
}

static uint64_t gcd(uint64_t a, uint64_t b) {
  while (b) {
    uint64_t t = a % b;
    a = b, b = t;
  }
  return a;
}

long qt_resample(const float *pcm, size_t frames, uint32_t channels, uint32_t rate,
                 uint32_t out_rate, float **out) {
  *out = NULL;
  if (!pcm || !channels || !rate || !out_rate || !frames)
    return -1;
  float *mono = malloc(frames * sizeof *mono);
  if (!mono)
    return -1;
  for (size_t i = 0; i < frames; ++i) {
    double s = 0;
    for (uint32_t c = 0; c < channels; ++c)
      s += pcm[i * channels + c];
    mono[i] = (float)(s / channels);
  }
  if (rate == out_rate) {
    *out = mono;
    return (long)frames;
  }
  uint64_t g = gcd(rate, out_rate), up = out_rate / g, down = rate / g;
  size_t n = (size_t)((frames * up + down - 1) / down);
  float *y = malloc(n * sizeof *y);
  double fc = (out_rate < rate ? (double)out_rate / rate : 1.0) * RS_ROLLOFF;
  double half = RS_ZEROS / fc;
  int taps = 2 * (int)ceil(half) + 2;
  // Polyphase table for rational ratios with few phases; else on the fly.
  float *table = up <= 4096 ? malloc(up * (size_t)taps * sizeof *table) : NULL;
  if (!y || (up <= 4096 && !table)) {
    free(mono), free(y), free(table);
    return -1;
  }
  int first = -(int)ceil(half);
  if (table)
    for (uint64_t p = 0; p < up; ++p) {
      double frac = (double)p / up;
      for (int j = 0; j < taps; ++j)
        table[p * taps + j] = (float)rs_kernel(frac - (first + j), fc, half);
    }
  for (size_t i = 0; i < n; ++i) {
    uint64_t num = (uint64_t)i * down;
    long base = (long)(num / up);
    uint64_t phase = num % up;
    double frac = (double)phase / up, acc = 0;
    for (int j = 0; j < taps; ++j) {
      long k = base + first + j;
      if (k < 0 || k >= (long)frames)
        continue;
      double h = table ? table[phase * taps + j] : rs_kernel(frac - (first + j), fc, half);
      acc += h * mono[k];
    }
    y[i] = (float)acc;
  }
  free(mono), free(table);
  *out = y;
  return (long)n;
}

// ---- Log-mel -----------------------------------------------------------------

enum { NFFT = 1024, HOP = 256, BINS = NFFT / 2 + 1, MELS = 128, PAD = (NFFT - HOP) / 2 };

static double slaney_mel(double f) {
  const double sp = 200.0 / 3, step = log(6.4) / 27;
  return f < 1000 ? f / sp : 15 + log(f / 1000) / step;
}
static double slaney_hz(double m) {
  const double sp = 200.0 / 3, step = log(6.4) / 27;
  return m < 15 ? m * sp : 1000 * exp((m - 15) * step);
}

// librosa.filters.mel(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000)
// with Slaney's scale and area normalisation: [MELS x BINS].
static void mel_filters(float *bank) {
  double f[MELS + 2], top = slaney_mel(12000);
  for (int i = 0; i < MELS + 2; ++i)
    f[i] = slaney_hz(top * i / (MELS + 1));
  for (int i = 0; i < MELS; ++i) {
    double norm = 2 / (f[i + 2] - f[i]);
    for (int k = 0; k < BINS; ++k) {
      double hz = 24000.0 * k / NFFT;
      double lower = (hz - f[i]) / (f[i + 1] - f[i]), upper = (f[i + 2] - hz) / (f[i + 2] - f[i + 1]);
      double v = fmin(lower, upper);
      bank[i * BINS + k] = (float)(v > 0 ? v * norm : 0);
    }
  }
}

long qt_spk_mel(const float *pcm, size_t count, float *mel) {
  if (!pcm || count < NFFT)
    return -1;
  long frames = (long)((count + 2 * PAD - NFFT) / HOP + 1);
  if (!mel)
    return frames;
  size_t total = count + 2 * PAD;
  float *x = malloc(total * sizeof *x), *bank = malloc(MELS * BINS * sizeof *bank);
  float *mag = malloc((size_t)frames * BINS * sizeof *mag);
  float window[NFFT], frame[NFFT], re[NFFT / 2], im[NFFT / 2];
  FFTSetup setup = vDSP_create_fftsetup(10, kFFTRadix2);
  long rc = -1;
  if (!x || !bank || !mag || !setup)
    goto done;
  memcpy(x + PAD, pcm, count * sizeof *x);
  for (int j = 0; j < PAD; ++j) {
    x[PAD - 1 - j] = pcm[j + 1];
    x[PAD + count + j] = pcm[count - 2 - j];
  }
  for (int i = 0; i < NFFT; ++i)
    window[i] = (float)(.5 - .5 * cos(2 * M_PI * i / NFFT));
  mel_filters(bank);
  DSPSplitComplex split = {re, im};
  for (long t = 0; t < frames; ++t) {
    vDSP_vmul(x + t * HOP, 1, window, 1, frame, 1, NFFT);
    vDSP_ctoz((const DSPComplex *)frame, 2, &split, 1, NFFT / 2);
    vDSP_fft_zrip(setup, &split, 1, 10, kFFTDirection_Forward);
    // zrip scales by 2 and packs Nyquist into im[0].
    float *m = mag + t * BINS;
    m[0] = sqrtf(re[0] * re[0] / 4 + 1e-9f);
    m[NFFT / 2] = sqrtf(im[0] * im[0] / 4 + 1e-9f);
    for (int k = 1; k < NFFT / 2; ++k)
      m[k] = sqrtf((re[k] * re[k] + im[k] * im[k]) / 4 + 1e-9f);
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)frames, MELS, BINS, 1, mag, BINS, bank,
              BINS, 0, mel, MELS);
  for (long i = 0; i < frames * MELS; ++i)
    mel[i] = logf(fmaxf(mel[i], 1e-5f));
  rc = frames;
done:
  if (setup)
    vDSP_destroy_fftsetup(setup);
  free(x), free(bank), free(mag);
  return rc;
}

// ---- ECAPA-TDNN ----------------------------------------------------------------

typedef struct {
  uint32_t in, out, kernel, dilation;
  float *w; // [kernel][out][in]
  float *b; // [out]
} conv;

typedef struct {
  conv tdnn1, tdnn2, se1, se2;
  conv res[QT_MAX_GROUPS];
} block;

struct qt_spk {
  qt_config c;
  conv first, mfa, asp_tdnn, asp_conv, fc;
  block blocks[QT_MAX_SPK_BLOCKS];
};

static float bf16(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static int load_conv(const qt_weights *w, conv *c, uint32_t in, uint32_t out, uint32_t kernel,
                     uint32_t dilation, const char *fmt, ...) {
  char name[160], full[200];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  snprintf(full, sizeof full, "%s.weight", name);
  const uint16_t *wt = qt_tensor(w, full, NULL);
  snprintf(full, sizeof full, "%s.bias", name);
  const uint16_t *bt = qt_tensor(w, full, NULL);
  *c = (conv){in, out, kernel, dilation, malloc((size_t)in * out * kernel * sizeof(float)),
              malloc(out * sizeof(float))};
  if (!wt || !bt || !c->w || !c->b)
    return -1;
  for (uint32_t o = 0; o < out; ++o) {
    c->b[o] = bf16(bt[o]);
    for (uint32_t i = 0; i < in; ++i)
      for (uint32_t k = 0; k < kernel; ++k)
        c->w[((size_t)k * out + o) * in + i] = bf16(wt[((size_t)o * in + i) * kernel + k]);
  }
  return 0;
}

static void free_conv(conv *c) { free(c->w), free(c->b); }

void qt_spk_close(qt_spk *s) {
  if (!s)
    return;
  free_conv(&s->first), free_conv(&s->mfa), free_conv(&s->asp_tdnn), free_conv(&s->asp_conv),
      free_conv(&s->fc);
  for (uint32_t i = 0; i < QT_MAX_SPK_BLOCKS; ++i) {
    block *b = &s->blocks[i];
    free_conv(&b->tdnn1), free_conv(&b->tdnn2), free_conv(&b->se1), free_conv(&b->se2);
    for (uint32_t j = 0; j < QT_MAX_GROUPS; ++j)
      free_conv(&b->res[j]);
  }
  free(s);
}

qt_spk *qt_spk_open(const qt_weights *w, char *error, size_t size) {
  const qt_config *c = qt_weights_config(w);
  if (c->variant != QT_BASE || c->spk_blocks < 3 || c->spk_scale > QT_MAX_GROUPS) {
    fail(error, size, "this checkpoint has no speaker encoder");
    return NULL;
  }
  qt_spk *s = calloc(1, sizeof *s);
  if (!s) {
    fail(error, size, "out of memory");
    return NULL;
  }
  s->c = *c;
  const uint32_t *ch = c->spk_channels, *k = c->spk_kernels, *d = c->spk_dilations, n = c->spk_blocks;
  int bad = load_conv(w, &s->first, c->mel_dim, ch[0], k[0], d[0], "speaker_encoder.blocks.0.conv");
  uint32_t cat = 0;
  for (uint32_t i = 1; i + 1 < n; ++i) {
    block *b = &s->blocks[i];
    uint32_t part = ch[i] / c->spk_scale;
    cat += ch[i];
    bad |= load_conv(w, &b->tdnn1, ch[i - 1], ch[i], 1, 1, "speaker_encoder.blocks.%u.tdnn1.conv", i);
    for (uint32_t j = 0; j + 1 < c->spk_scale; ++j)
      bad |= load_conv(w, &b->res[j], part, part, k[i], d[i],
                       "speaker_encoder.blocks.%u.res2net_block.blocks.%u.conv", i, j);
    bad |= load_conv(w, &b->tdnn2, ch[i], ch[i], 1, 1, "speaker_encoder.blocks.%u.tdnn2.conv", i);
    bad |= load_conv(w, &b->se1, ch[i], c->spk_se, 1, 1, "speaker_encoder.blocks.%u.se_block.conv1", i);
    bad |= load_conv(w, &b->se2, c->spk_se, ch[i], 1, 1, "speaker_encoder.blocks.%u.se_block.conv2", i);
  }
  uint32_t last = ch[n - 1];
  bad |= load_conv(w, &s->mfa, cat, last, k[n - 1], d[n - 1], "speaker_encoder.mfa.conv");
  bad |= load_conv(w, &s->asp_tdnn, last * 3, c->spk_attention, 1, 1, "speaker_encoder.asp.tdnn.conv");
  bad |= load_conv(w, &s->asp_conv, c->spk_attention, last, 1, 1, "speaker_encoder.asp.conv");
  bad |= load_conv(w, &s->fc, last * 2, c->spk_dim, 1, 1, "speaker_encoder.fc");
  if (bad) {
    fail(error, size, "speaker encoder weights missing or out of memory");
    qt_spk_close(s);
    return NULL;
  }
  return s;
}

// y[T x out] (row stride ldy) = conv(x[T x in], row stride ldx) with "same"
// reflect padding, plus bias, then ReLU when relu. pad is scratch of
// (T + dilation*(kernel-1)) x in floats.
static void conv_same(const conv *c, const float *x, int ldx, uint32_t T, float *y, int ldy,
                      float *pad, int relu) {
  uint32_t total = c->dilation * (c->kernel - 1), left = total / 2;
  const float *src = x;
  int lds = ldx;
  if (total) {
    for (uint32_t t = 0; t < T + total; ++t) {
      long s = (long)t - left;
      if (s < 0)
        s = -s;
      if (s >= (long)T)
        s = 2 * ((long)T - 1) - s;
      memcpy(pad + (size_t)t * c->in, x + (size_t)s * ldx, c->in * sizeof *pad);
    }
    src = pad, lds = (int)c->in;
  }
  for (uint32_t t = 0; t < T; ++t)
    memcpy(y + (size_t)t * ldy, c->b, c->out * sizeof *y);
  for (uint32_t k = 0; k < c->kernel; ++k)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)T, (int)c->out, (int)c->in, 1,
                src + (size_t)k * c->dilation * lds, lds, c->w + (size_t)k * c->out * c->in,
                (int)c->in, 1, y, ldy);
  if (relu)
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t o = 0; o < c->out; ++o)
        y[(size_t)t * ldy + o] = fmaxf(y[(size_t)t * ldy + o], 0);
}

int qt_spk_xvector(const qt_spk *s, const float *mel, uint32_t T, float *out) {
  const qt_config *c = &s->c;
  if (!mel || !out || T < 2)
    return -1;
  const uint32_t n = c->spk_blocks, last = c->spk_channels[n - 1], att = c->spk_attention;
  uint32_t wide = c->mel_dim, cat = 0, maxk = 1;
  // Reflect padding needs more frames than the widest half-span.
  for (uint32_t i = 0; i < n; ++i)
    if (T <= (c->spk_dilations[i] * (c->spk_kernels[i] - 1) + 1) / 2)
      return -1;
  for (uint32_t i = 0; i < n; ++i) {
    if (c->spk_channels[i] > wide)
      wide = c->spk_channels[i];
    uint32_t span = c->spk_dilations[i] * (c->spk_kernels[i] - 1) + 1;
    if (span > maxk)
      maxk = span;
    if (i && i + 1 < n)
      cat += c->spk_channels[i];
  }
  if (3 * last > wide)
    wide = 3 * last;
  // Buffers: x (block input), h, res2net outputs, the concatenation of the
  // block outputs, a padding scratch and the attention rows.
  float *x = malloc((size_t)T * wide * sizeof *x), *h = malloc((size_t)T * wide * sizeof *h);
  float *r = malloc((size_t)T * wide * sizeof *r), *outs = malloc((size_t)T * cat * sizeof *outs);
  float *pad = malloc((size_t)(T + maxk) * wide * sizeof *pad), *part = malloc((size_t)T * wide * sizeof *part);
  float *a = malloc((size_t)T * 3 * last * sizeof *a), *e = malloc((size_t)T * last * sizeof *e);
  float *stats = malloc(4 * (size_t)last * sizeof *stats + 2 * (size_t)wide * sizeof(float));
  int rc = -1;
  if (!x || !h || !r || !outs || !pad || !part || !a || !e || !stats)
    goto done;
  conv_same(&s->first, mel, (int)c->mel_dim, T, x, (int)c->spk_channels[0], pad, 1);
  uint32_t off = 0;
  for (uint32_t i = 1; i + 1 < n; ++i) {
    const block *b = &s->blocks[i];
    uint32_t C = c->spk_channels[i], p = C / c->spk_scale;
    conv_same(&b->tdnn1, x, (int)c->spk_channels[i - 1], T, h, (int)C, pad, 1);
    // Res2Net: part 0 passes through; part j convolves part j (+ output j-1).
    for (uint32_t t = 0; t < T; ++t)
      memcpy(r + (size_t)t * C, h + (size_t)t * C, p * sizeof *r);
    for (uint32_t j = 1; j < c->spk_scale; ++j) {
      for (uint32_t t = 0; t < T; ++t) {
        float *q = part + (size_t)t * p;
        const float *src = h + (size_t)t * C + j * p;
        if (j == 1)
          memcpy(q, src, p * sizeof *q);
        else
          vDSP_vadd(src, 1, r + (size_t)t * C + (j - 1) * p, 1, q, 1, p);
      }
      conv_same(&b->res[j - 1], part, (int)p, T, r + j * p, (int)C, pad, 1);
    }
    conv_same(&b->tdnn2, r, (int)C, T, h, (int)C, pad, 1);
    // Squeeze-excitation over the time mean.
    float *m = stats, *se = stats + wide;
    memset(m, 0, C * sizeof *m);
    for (uint32_t t = 0; t < T; ++t)
      vDSP_vadd(m, 1, h + (size_t)t * C, 1, m, 1, C);
    float inv = 1.f / (float)T;
    vDSP_vsmul(m, 1, &inv, m, 1, C);
    conv_same(&b->se1, m, (int)C, 1, se, (int)c->spk_se, pad, 1);
    conv_same(&b->se2, se, (int)c->spk_se, 1, m, (int)C, pad, 0);
    for (uint32_t o = 0; o < C; ++o)
      m[o] = 1 / (1 + expf(-m[o]));
    for (uint32_t t = 0; t < T; ++t) {
      float *row = outs + (size_t)t * cat + off;
      const float *hr = h + (size_t)t * C, *xr = x + (size_t)t * C;
      for (uint32_t o = 0; o < C; ++o)
        row[o] = hr[o] * m[o] + xr[o];
      memcpy(x + (size_t)t * C, row, C * sizeof *x);
    }
    off += C;
  }
  conv_same(&s->mfa, outs, (int)cat, T, e, (int)last, pad, 1);
  // Attentive statistics pooling.
  float *mean = stats, *std = stats + last, *wmean = stats + 2 * last, *wstd = stats + 3 * last;
  for (uint32_t o = 0; o < last; ++o) {
    double sum = 0, sq = 0;
    for (uint32_t t = 0; t < T; ++t)
      sum += e[(size_t)t * last + o];
    double mu = sum / T;
    for (uint32_t t = 0; t < T; ++t) {
      double dlt = e[(size_t)t * last + o] - mu;
      sq += dlt * dlt;
    }
    mean[o] = (float)mu;
    std[o] = (float)sqrt(fmax(sq / T, 1e-12));
  }
  for (uint32_t t = 0; t < T; ++t) {
    float *row = a + (size_t)t * 3 * last;
    memcpy(row, e + (size_t)t * last, last * sizeof *row);
    memcpy(row + last, mean, last * sizeof *row);
    memcpy(row + 2 * last, std, last * sizeof *row);
  }
  conv_same(&s->asp_tdnn, a, (int)(3 * last), T, h, (int)att, pad, 1);
  int count = (int)(T * att);
  vvtanhf(h, h, &count);
  conv_same(&s->asp_conv, h, (int)att, T, a, (int)last, pad, 0);
  for (uint32_t o = 0; o < last; ++o) {
    float top = -INFINITY;
    for (uint32_t t = 0; t < T; ++t)
      top = fmaxf(top, a[(size_t)t * last + o]);
    double z = 0, sum = 0, sq = 0;
    for (uint32_t t = 0; t < T; ++t)
      z += exp((double)a[(size_t)t * last + o] - top);
    for (uint32_t t = 0; t < T; ++t)
      sum += exp((double)a[(size_t)t * last + o] - top) / z * e[(size_t)t * last + o];
    for (uint32_t t = 0; t < T; ++t) {
      double dlt = e[(size_t)t * last + o] - sum;
      sq += exp((double)a[(size_t)t * last + o] - top) / z * dlt * dlt;
    }
    wmean[o] = (float)sum;
    wstd[o] = (float)sqrt(fmax(sq, 1e-12));
  }
  conv_same(&s->fc, wmean, (int)(2 * last), 1, out, (int)c->spk_dim, pad, 0);
  rc = 0;
done:
  free(x), free(h), free(r), free(outs), free(pad), free(part), free(a), free(e), free(stats);
  return rc;
}

int qt_spk_embed(const qt_spk *s, const float *pcm, size_t count, float *out) {
  long frames = qt_spk_mel(pcm, count, NULL);
  if (frames < 2)
    return -1;
  float *mel = malloc((size_t)frames * MELS * sizeof *mel);
  int rc = mel && qt_spk_mel(pcm, count, mel) == frames ? qt_spk_xvector(s, mel, (uint32_t)frames, out) : -1;
  free(mel);
  return rc;
}
