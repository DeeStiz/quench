// Qwen3-TTS CPU stages against the reference dumps of
// tools/qwen3_tts_reference.py (docs/qwen3-tts.md, "Stage c (CPU)"). No GPU.
//
//   build/qwen3_tts_cpu_test                      model-free unit checks only
//   build/qwen3_tts_cpu_test MODEL REFDIR [--tokens tests/qwen3_tts_tokens.json]
//                            [--wav build/jfk.wav] [--bench]
#include "../src/qwen3_tts_cpu.h"

#include <jansson.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures;

static void check(int ok, const char *what) {
  printf("%-58s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok)
    ++failures;
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

// Raw little-endian dump of REFDIR/name (count = elements).
static void *load(const char *dir, const char *name, size_t *count, size_t width) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  void *p = malloc((size_t)n + 1);
  if (p && fread(p, 1, (size_t)n, f) != (size_t)n) {
    free(p);
    p = NULL;
  }
  fclose(f);
  *count = (size_t)n / width;
  return p;
}

typedef struct {
  double max_abs, ref_max, snr_db, cosine;
} cmp;

static cmp compare(const float *a, const float *ref, size_t n) {
  cmp r = {0};
  double err = 0, sig = 0, dot = 0, na = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = (double)a[i] - ref[i];
    r.max_abs = fmax(r.max_abs, fabs(d));
    r.ref_max = fmax(r.ref_max, fabs(ref[i]));
    err += d * d, sig += (double)ref[i] * ref[i], dot += (double)a[i] * ref[i], na += (double)a[i] * a[i];
  }
  r.snr_db = err > 0 ? 10 * log10(sig / err) : 999;
  r.cosine = na > 0 && sig > 0 ? dot / sqrt(na * sig) : 0;
  return r;
}

static void report(const char *what, cmp c) {
  printf("  %-24s max|d| %.3g (max|ref| %.3g, rel %.3g)  SNR %.1f dB  cos %.8f\n", what, c.max_abs,
         c.ref_max, c.ref_max > 0 ? c.max_abs / c.ref_max : 0, c.snr_db, c.cosine);
}

// ---- Model-free checks --------------------------------------------------------

static void voice_checks(void) {
  // Language rows and the dialect override on a synthetic CustomVoice config.
  qt_config c = {0};
  c.variant = QT_CUSTOM_VOICE;
  const char *langs[] = {"chinese", "english", "beijing_dialect"};
  for (uint32_t i = 0; i < 3; ++i) {
    snprintf(c.languages[i].name, sizeof c.languages[i].name, "%s", langs[i]);
    c.languages[i].id = 2050 + i;
  }
  c.language_count = 3;
  snprintf(c.speakers[0].name, sizeof c.speakers[0].name, "plain");
  c.speakers[0].id = 3000;
  snprintf(c.speakers[1].name, sizeof c.speakers[1].name, "local");
  c.speakers[1].id = 3001;
  snprintf(c.speakers[1].dialect, sizeof c.speakers[1].dialect, "beijing_dialect");
  c.speaker_count = 2;
  qt_voice v = {"English", NULL, NULL};
  check(qt_voice_language(&c, &v) == 2051, "language row by name");
  v.language = "auto";
  check(qt_voice_language(&c, &v) == -2, "auto language");
  v.language = "klingon";
  check(qt_voice_language(&c, &v) == -1, "unknown language refused");
  v = (qt_voice){"chinese", NULL, "Local"};
  check(qt_voice_language(&c, &v) == 2052, "dialect speaker turns chinese into its dialect");
  v.language = NULL;
  check(qt_voice_language(&c, &v) == 2052, "dialect speaker turns auto into its dialect");
  v.language = "english";
  check(qt_voice_language(&c, &v) == 2051, "dialect speaker keeps an explicit english");
  v = (qt_voice){"chinese", NULL, "plain"};
  check(qt_voice_language(&c, &v) == 2050, "plain speaker keeps chinese");
  v.speaker = "nobody";
  check(qt_voice_language(&c, &v) == -1, "unknown speaker refused");
}

static void unit_checks(void) {
  voice_checks();
  // Resampling a 1 kHz sine 16 -> 24 kHz keeps its amplitude and frequency.
  enum { N = 16000 };
  float *x = malloc(N * sizeof *x), *y = NULL;
  for (int i = 0; i < N; ++i)
    x[i] = (float)(.5 * sin(2 * M_PI * (i % 16) / 16));
  long n = qt_resample(x, N, 1, 16000, 24000, &y);
  check(n == 24000, "resample 16 -> 24 kHz length");
  double err = 0;
  for (long i = 2000; i < n - 2000; ++i)
    err = fmax(err, fabs(y[i] - .5 * sin(2 * M_PI * 1000 * i / 24000.0)));
  printf("  1 kHz sine 16 -> 24 kHz max error %.2g\n", err);
  check(err < 1e-4, "resample 16 -> 24 kHz sine accuracy");
  free(y);
  // Stereo downmix and identity rate; 48 -> 24 kHz removes a 15 kHz tone.
  float st[8] = {1, 3, 2, 4, -1, 1, 0, 0};
  n = qt_resample(st, 4, 2, 24000, 24000, &y);
  check(n == 4 && y[0] == 2 && y[1] == 3 && y[2] == 0, "stereo downmix at 24 kHz");
  free(y);
  float *z = malloc(48000 * sizeof *z);
  for (int i = 0; i < 48000; ++i)
    z[i] = (float)sin(2 * M_PI * (i % 16) * 5 / 16);
  n = qt_resample(z, 48000, 1, 48000, 24000, &y);
  double peak = 0;
  for (long i = 1000; i < n - 1000; ++i)
    peak = fmax(peak, fabs(y[i]));
  printf("  15 kHz tone 48 -> 24 kHz residual peak %.2g\n", peak);
  check(n == 24000 && peak < 1e-4, "resample 48 -> 24 kHz stops aliasing");
  free(y), free(z), free(x);
  // Log-mel of a 3 kHz tone peaks in the mel band containing 3 kHz.
  float *s = malloc(24000 * sizeof *s);
  for (int i = 0; i < 24000; ++i)
    s[i] = (float)(.3 * sin(2 * M_PI * (i % 8) / 8));
  long frames = qt_spk_mel(s, 24000, NULL);
  float *mel = malloc((size_t)frames * 128 * sizeof *mel);
  check(frames == 93 && qt_spk_mel(s, 24000, mel) == frames, "log-mel frame count");
  int best = 0;
  for (int b = 1; b < 128; ++b)
    if (mel[40 * 128 + b] > mel[40 * 128 + best])
      best = b;
  printf("  3 kHz tone peaks in mel band %d\n", best);
  check(best >= 76 && best <= 78, "log-mel tone lands in the 3 kHz band (77)");
  free(s), free(mel);
}

// ---- Model checks -------------------------------------------------------------

static void tokens(const qt_tokenizer *t, const char *path) {
  json_error_t e;
  json_t *cases = json_load_file(path, 0, &e);
  if (!json_is_array(cases)) {
    check(0, "tokenizer expectations readable");
    return;
  }
  size_t i, bad = 0;
  json_t *c;
  uint32_t ids[1024];
  json_array_foreach(cases, i, c) {
    const char *text = json_string_value(json_object_get(c, "text"));
    json_t *want = json_object_get(c, "ids");
    int n = qt_text_encode(t, text, ids, 1024);
    int ok = n == (int)json_array_size(want);
    for (int k = 0; ok && k < n; ++k)
      ok = ids[k] == (uint32_t)json_integer_value(json_array_get(want, (size_t)k));
    if (!ok) {
      ++bad;
      printf("  mismatch: %s (%d ids, want %zu)\n", text, n, json_array_size(want));
    }
  }
  printf("  %zu/%zu strings match Qwen2TokenizerFast\n", json_array_size(cases) - bad,
         json_array_size(cases));
  check(!bad, "tokenizer vs Qwen2TokenizerFast");
  json_decref(cases);
}

int main(int argc, char **argv) {
  unit_checks();
  if (argc < 3)
    return failures ? 1 : 0;
  const char *model = argv[1], *ref = argv[2], *token_file = NULL, *wav = NULL;
  int bench = 0;
  for (int i = 3; i < argc; ++i) {
    if (!strcmp(argv[i], "--tokens") && i + 1 < argc)
      token_file = argv[++i];
    else if (!strcmp(argv[i], "--wav") && i + 1 < argc)
      wav = argv[++i];
    else if (!strcmp(argv[i], "--bench"))
      bench = 1;
  }
  char error[512], path[4096];
  qt_weights *w = qt_weights_open(model, error, sizeof error);
  if (!w) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  const qt_config *cfg = qt_weights_config(w);
  snprintf(path, sizeof path, "%s/manifest.json", ref);
  json_t *manifest = json_load_file(path, 0, NULL);
  const char *text = json_string_value(json_object_get(manifest, "text"));
  const char *language = json_string_value(json_object_get(manifest, "language"));
  if (!text) {
    fprintf(stderr, "%s: no text\n", path);
    return 1;
  }

  // Tokenizer.
  qt_tokenizer *tok = qt_text_open(model, error, sizeof error);
  check(tok != NULL, "tokenizer opens vocab.json + merges.txt");
  size_t n_ids;
  int32_t *ref_ids = load(ref, "text_ids", &n_ids, 4);
  uint32_t body[1024];
  int nb = tok ? qt_text_encode(tok, text, body, 1024) : -1;
  int same = ref_ids && nb == (int)n_ids - 8;
  for (int i = 0; same && i < nb; ++i)
    same = body[i] == (uint32_t)ref_ids[3 + i];
  check(same, "reference prompt text IDs");
  if (tok && token_file)
    tokens(tok, token_file);

  // Prompt rows with the reference x-vector.
  size_t n;
  float *spk_ref = load(ref, "speaker", &n, 4);
  float *prefill = load(ref, "prefill", &n, 4), *trailing = load(ref, "trailing", &n, 4);
  float *pad = load(ref, "pad_embed", &n, 4);
  qt_prompt p;
  qt_voice voice = {language, spk_ref, NULL};
  int rc = same ? qt_prompt_build(w, body, (uint32_t)nb, &voice, &p, error, sizeof error) : -1;
  size_t want_rows;
  free(load(ref, "prefill", &want_rows, 4));
  want_rows /= cfg->talker.hidden;
  check(!rc && p.prefill_rows == want_rows && p.trailing_rows == (uint32_t)nb, "prompt rows build");
  if (!rc) {
    size_t h = cfg->talker.hidden;
    cmp a = compare(p.prefill, prefill, p.prefill_rows * h);
    cmp b = compare(p.trailing, trailing, p.trailing_rows * h);
    cmp c = compare(p.pad, pad, h);
    report("prefill", a), report("trailing", b), report("pad", c);
    check(a.max_abs < 2e-4 * a.ref_max && b.max_abs < 2e-4 * b.ref_max && c.max_abs < 2e-4 * c.ref_max,
          "prompt rows within 2e-4 of the largest reference value");
    qt_prompt_free(&p);
  }

  // Speaker encoder.
  size_t n_pcm, n_mel;
  float *pcm = load(ref, "ref_24k", &n_pcm, 4), *ref_mel = load(ref, "ref_mel", &n_mel, 4);
  qt_spk *spk = qt_spk_open(w, error, sizeof error);
  check(spk && pcm && ref_mel, "speaker encoder opens");
  if (spk && pcm && ref_mel) {
    long frames = qt_spk_mel(pcm, n_pcm, NULL);
    float *mel = malloc((size_t)frames * 128 * sizeof *mel);
    double t0 = now();
    qt_spk_mel(pcm, n_pcm, mel);
    double t1 = now();
    check((size_t)frames * 128 == n_mel, "log-mel frame count matches");
    cmp m = compare(mel, ref_mel, n_mel);
    report("log-mel", m);
    // Log units: an absolute error is a relative magnitude error, largest in
    // the quietest bins where the two FFTs' rounding is a larger share.
    check(m.snr_db > 90 && m.max_abs < 5e-3, "log-mel SNR > 90 dB and within 5e-3");
    float x1[4096], x2[4096];
    double t2 = now();
    qt_spk_xvector(spk, ref_mel, (uint32_t)frames, x1);
    double t3 = now();
    qt_spk_xvector(spk, mel, (uint32_t)frames, x2);
    float x0[4096];
    check(qt_spk_xvector(spk, mel, 4, x0) == -1 && qt_spk_xvector(spk, mel, 5, x0) == 0,
          "x-vector refuses 4 frames (reflect pad 4), takes 5");
    cmp a = compare(x1, spk_ref, cfg->spk_dim), b = compare(x2, spk_ref, cfg->spk_dim);
    report("x-vector (ref mel)", a), report("x-vector (own mel)", b);
    check(a.max_abs < 1e-3 * a.ref_max && b.cosine > 0.99999, "x-vector matches the reference");
    printf("  log-mel %.1f ms, x-vector %.1f ms for %.2f s of audio\n", (t1 - t0) * 1e3,
           (t3 - t2) * 1e3, n_pcm / 24000.0);
    if (wav) {
      float *raw, *res;
      uint32_t rate, ch;
      long fr = qt_wav_read(wav, &raw, &rate, &ch, error, sizeof error);
      long rn = fr > 0 ? qt_resample(raw, (size_t)fr, ch, rate, 24000, &res) : -1;
      check(rn > 0, "reference WAV reads and resamples");
      if (rn > 0) {
        printf("  %s: %ld frames, %u Hz, %u channel(s)\n", wav, fr, rate, ch);
        size_t common = (size_t)rn < n_pcm ? (size_t)rn : n_pcm;
        report("resampled vs librosa", compare(res, pcm, common));
        float x3[4096];
        rc = qt_spk_embed(spk, res, (size_t)rn, x3);
        cmp r = compare(x3, spk_ref, cfg->spk_dim);
        report("x-vector (own resample)", r);
        check(!rc && rn == (long)n_pcm && r.cosine > 0.9999, "x-vector from the WAV (cosine > 0.9999)");
        free(res);
      }
      free(raw);
    }
    free(mel);
  }
  qt_spk_close(spk);

  // Codec decoder.
  size_t n_codes, n_lat, n_wav;
  int32_t *codes = load(ref, "codes", &n_codes, 4);
  float *ref_lat = load(ref, "codec_latent", &n_lat, 4), *ref_wav = load(ref, "wav", &n_wav, 4);
  double t0 = now();
  qt_codec *codec = qt_codec_open(w, error, sizeof error);
  double t1 = now();
  check(codec && codes && ref_lat && ref_wav, "codec decoder opens");
  if (codec && codes && ref_lat && ref_wav) {
    uint32_t frames = (uint32_t)(n_codes / cfg->groups), spf = cfg->samples_per_frame;
    printf("  codec weights %.3f GiB copied in %.0f ms, scratch %.1f MiB\n",
           qt_codec_weight_bytes(codec) / 1073741824.0, (t1 - t0) * 1e3,
           qt_codec_scratch_bytes(codec) / 1048576.0);
    float *out = malloc((size_t)frames * spf * sizeof *out), *lat = malloc(n_lat * sizeof *lat);
    float *pieces = malloc((size_t)frames * spf * sizeof *pieces);
    double best = 1e9;
    for (int r = 0; r < (bench ? 3 : 1); ++r) {
      qt_codec_reset(codec);
      double a = now();
      rc = qt_codec_decode(codec, codes, frames, out, lat);
      best = fmin(best, now() - a);
    }
    check(!rc && n_wav == (size_t)frames * spf, "codec decodes every frame");
    cmp l = compare(lat, ref_lat, n_lat), s = compare(out, ref_wav, n_wav);
    report("codec latent", l), report("waveform", s);
    check(l.max_abs < 1e-3 * l.ref_max, "codec latent within 1e-3 of its range");
    check(s.snr_db > 50, "waveform SNR above 50 dB");
    double audio = frames / 12.5;
    printf("  decode %u frames (%.2f s audio): %.1f ms, %.1f ms per audio second (RTF %.4f)\n", frames,
           audio, best * 1e3, best * 1e3 / audio, best / audio);
    // Streaming: odd-sized pieces give the same samples as one call.
    qt_codec_reset(codec);
    double first = 0, a = now();
    for (uint32_t f = 0, step = 1; f < frames; f += step, step = step % 7 + 3) {
      uint32_t k = frames - f < step ? frames - f : step;
      rc |= qt_codec_decode(codec, codes + (size_t)f * cfg->groups, k, pieces + (size_t)f * spf, NULL);
      if (!f)
        first = now() - a;
    }
    cmp st = compare(pieces, out, n_wav);
    printf("  streaming pieces of 1-9 frames: max|d| %.3g vs one call; first frame after %.1f ms\n",
           st.max_abs, first * 1e3);
    check(!rc && st.max_abs < 1e-5, "streaming decode equals a single call");
    free(out), free(lat), free(pieces);
  }
  qt_codec_close(codec);
  qt_free(tok);
  qt_weights_close(w);
  json_decref(manifest);
  printf("%s\n", failures ? "FAILED" : "all checks passed");
  return failures ? 1 : 0;
}
