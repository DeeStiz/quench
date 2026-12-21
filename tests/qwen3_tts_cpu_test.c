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
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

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

static uint16_t f32_to_bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

typedef struct {
  json_t *header[2];
  uint64_t offset[2];
  uint8_t *data[2];
  uint64_t cap[2];
  uint64_t seed;
} synth_writer;

static float synth_next(uint64_t *state) {
  *state = *state * 6364136223846793005ull + 1442695040888963407ull;
  int32_t v = (int32_t)((*state >> 40) % 2001) - 1000;
  return (float)v * 0.0001f;
}

static int synth_add(const qt_tensor_spec *t, void *ctx) {
  synth_writer *w = ctx;
  uint64_t elems = t->dims[0] * t->dims[1] * t->dims[2];
  uint64_t width = t->dtype == QT_BF16 ? 2 : 4;
  uint64_t bytes = elems * width;
  int f = t->file;
  if (w->offset[f] + bytes > w->cap[f]) {
    uint64_t ncap = (w->offset[f] + bytes) * 2 + 4096;
    uint8_t *np = realloc(w->data[f], (size_t)ncap);
    if (!np)
      return -1;
    w->data[f] = np, w->cap[f] = ncap;
  }
  if (t->dtype == QT_BF16) {
    uint16_t *dst = (uint16_t *)(w->data[f] + w->offset[f]);
    for (uint64_t i = 0; i < elems; ++i)
      dst[i] = f32_to_bf16(synth_next(&w->seed));
  } else {
    memset(w->data[f] + w->offset[f], 0, (size_t)bytes);
  }
  json_t *shape = json_array();
  for (int i = 0; i < t->rank; ++i)
    json_array_append_new(shape, json_integer((json_int_t)t->dims[i]));
  json_object_set_new(w->header[f], t->name,
                      json_pack("{s:s,s:o,s:[I,I]}", "dtype", t->dtype == QT_BF16 ? "BF16" : "F32",
                                "shape", shape, "data_offsets", (json_int_t)w->offset[f],
                                (json_int_t)(w->offset[f] + bytes)));
  w->offset[f] += bytes;
  return 0;
}

static int synth_write_st(const char *path, json_t *header, const uint8_t *data, uint64_t bytes) {
  char *h = json_dumps(header, JSON_COMPACT | JSON_SORT_KEYS);
  if (!h)
    return -1;
  size_t n = strlen(h), padded = (n + 7) / 8 * 8;
  FILE *f = fopen(path, "wb");
  if (!f) {
    free(h);
    return -1;
  }
  unsigned char prefix[8];
  for (int i = 0; i < 8; ++i)
    prefix[i] = (unsigned char)(padded >> (8 * i));
  int bad = fwrite(prefix, 1, 8, f) != 8 || fwrite(h, 1, n, f) != n;
  for (size_t i = n; !bad && i < padded; ++i)
    bad |= fputc(' ', f) == EOF;
  if (!bad && bytes)
    bad |= fwrite(data, 1, (size_t)bytes, f) != (size_t)bytes;
  bad |= fclose(f) != 0;
  free(h);
  return bad ? -1 : 0;
}

static int synth_write_text(const char *path, const char *text) {
  FILE *f = fopen(path, "w");
  if (!f)
    return -1;
  int bad = fputs(text, f) == EOF || fclose(f) != 0;
  return bad ? -1 : 0;
}

static void synth_cleanup(const char *dir) {
  char path[4096];
  snprintf(path, sizeof path, "%s/speech_tokenizer/model.safetensors", dir);
  unlink(path);
  snprintf(path, sizeof path, "%s/speech_tokenizer/config.json", dir);
  unlink(path);
  snprintf(path, sizeof path, "%s/speech_tokenizer", dir);
  rmdir(path);
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  unlink(path);
  snprintf(path, sizeof path, "%s/config.json", dir);
  unlink(path);
  rmdir(dir);
}

static int synth_create(const char *dir, const char *cfg_json, const char *codec_json,
                        uint64_t seed) {
  char path[4096];
  mkdir(dir, 0755);
  snprintf(path, sizeof path, "%s/speech_tokenizer", dir);
  mkdir(path, 0755);
  snprintf(path, sizeof path, "%s/config.json", dir);
  if (synth_write_text(path, cfg_json))
    return -1;
  snprintf(path, sizeof path, "%s/speech_tokenizer/config.json", dir);
  if (synth_write_text(path, codec_json))
    return -1;
  qt_config c;
  char error[512];
  if (qt_config_load(dir, &c, error, sizeof error))
    return -1;
  synth_writer w = {.header = {json_object(), json_object()}, .seed = seed};
  int rc = qt_each_tensor(&c, synth_add, &w);
  if (!rc) {
    snprintf(path, sizeof path, "%s/model.safetensors", dir);
    rc |= synth_write_st(path, w.header[0], w.data[0], w.offset[0]);
    snprintf(path, sizeof path, "%s/speech_tokenizer/model.safetensors", dir);
    rc |= synth_write_st(path, w.header[1], w.data[1], w.offset[1]);
  }
  json_decref(w.header[0]);
  json_decref(w.header[1]);
  free(w.data[0]), free(w.data[1]);
  return rc;
}

static void ref_project_text(const qt_weights *w, uint32_t id, float *out) {
  const qt_config *c = qt_weights_config(w);
  uint32_t th = c->text_hidden, h = c->talker.hidden;
  const uint16_t *emb = qt_tensor(w, "talker.model.text_embedding.weight", NULL);
  const uint16_t *w1 = qt_tensor(w, "talker.text_projection.linear_fc1.weight", NULL);
  const uint16_t *b1 = qt_tensor(w, "talker.text_projection.linear_fc1.bias", NULL);
  const uint16_t *w2 = qt_tensor(w, "talker.text_projection.linear_fc2.weight", NULL);
  const uint16_t *b2 = qt_tensor(w, "talker.text_projection.linear_fc2.bias", NULL);
  float mid[128];
  for (uint32_t j = 0; j < th; ++j) {
    double s = bf16_to_f32(b1[j]);
    for (uint32_t k = 0; k < th; ++k)
      s += (double)bf16_to_f32(emb[(size_t)id * th + k]) * bf16_to_f32(w1[(size_t)j * th + k]);
    mid[j] = (float)(s / (1.0 + exp(-s)));
  }
  for (uint32_t j = 0; j < h; ++j) {
    double s = bf16_to_f32(b2[j]);
    for (uint32_t k = 0; k < th; ++k)
      s += (double)mid[k] * bf16_to_f32(w2[(size_t)j * th + k]);
    out[j] = (float)s;
  }
}

static int rows_close(const qt_weights *w, const float *got, uint32_t text_id, int codec_id,
                      const float *xvec) {
  const qt_config *c = qt_weights_config(w);
  uint32_t h = c->talker.hidden;
  float ref[128];
  ref_project_text(w, text_id, ref);
  if (xvec) {
    for (uint32_t i = 0; i < h; ++i)
      ref[i] += xvec[i];
  } else if (codec_id >= 0) {
    const uint16_t *cemb = qt_tensor(w, "talker.model.codec_embedding.weight", NULL);
    for (uint32_t i = 0; i < h; ++i)
      ref[i] += bf16_to_f32(cemb[(size_t)codec_id * h + i]);
  }
  double max_d = 0;
  for (uint32_t i = 0; i < h; ++i)
    max_d = fmax(max_d, fabs((double)got[i] - ref[i]));
  return max_d < 1e-5;
}

static void synthetic_variant_checks(void) {
  static const char *k_codec =
      "{\"model_type\":\"qwen3_tts_tokenizer_12hz\",\"output_sample_rate\":24000,"
      "\"decode_upsample_rate\":16,\"decoder_config\":{\"latent_dim\":32,\"codebook_dim\":16,"
      "\"codebook_size\":64,\"decoder_dim\":64,\"hidden_size\":32,\"intermediate_size\":48,"
      "\"head_dim\":16,\"num_attention_heads\":2,\"num_hidden_layers\":1,\"num_key_value_heads\":2,"
      "\"num_quantizers\":4,\"rms_norm_eps\":1e-05,\"rope_theta\":10000,\"sliding_window\":8,"
      "\"upsample_rates\":[2,2],\"upsampling_ratios\":[2,2]}}";
  static const char *k_custom =
      "{\"model_type\":\"qwen3_tts\",\"tokenizer_type\":\"qwen3_tts_tokenizer_12hz\","
      "\"tts_model_type\":\"custom_voice\",\"tts_model_size\":\"0b6\",\"im_start_token_id\":1,"
      "\"im_end_token_id\":2,\"assistant_token_id\":3,\"tts_bos_token_id\":4,"
      "\"tts_eos_token_id\":5,\"tts_pad_token_id\":6,"
      "\"talker_config\":{\"hidden_size\":16,\"intermediate_size\":32,\"num_hidden_layers\":1,"
      "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":8,\"rms_norm_eps\":1e-06,"
      "\"rope_theta\":1000000,\"vocab_size\":128,\"text_vocab_size\":256,\"text_hidden_size\":32,"
      "\"num_code_groups\":4,\"rope_scaling\":{\"mrope_section\":[2,1,1],\"rope_type\":\"default\"},"
      "\"codec_bos_id\":80,\"codec_eos_token_id\":81,\"codec_think_id\":84,"
      "\"codec_nothink_id\":85,\"codec_pad_id\":79,\"codec_think_bos_id\":86,"
      "\"codec_think_eos_id\":87,\"codec_language_id\":{\"english\":70,\"chinese\":71,"
      "\"beijing_dialect\":72},\"spk_id\":{\"ryan\":90,\"dylan\":91},"
      "\"spk_is_dialect\":{\"ryan\":false,\"dylan\":\"beijing_dialect\"},"
      "\"code_predictor_config\":{\"hidden_size\":16,\"intermediate_size\":32,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":8,"
      "\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"vocab_size\":64}}}";
  static const char *k_0b6 =
      "{\"model_type\":\"qwen3_tts\",\"tokenizer_type\":\"qwen3_tts_tokenizer_12hz\","
      "\"tts_model_type\":\"base\",\"tts_model_size\":\"0b6\",\"im_start_token_id\":1,"
      "\"im_end_token_id\":2,\"assistant_token_id\":3,\"tts_bos_token_id\":4,"
      "\"tts_eos_token_id\":5,\"tts_pad_token_id\":6,"
      "\"speaker_encoder_config\":{\"enc_dim\":16,\"mel_dim\":128,"
      "\"enc_channels\":[16,16,16,16,48],\"enc_attention_channels\":8,\"enc_se_channels\":8},"
      "\"talker_config\":{\"hidden_size\":16,\"intermediate_size\":32,\"num_hidden_layers\":1,"
      "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":8,\"rms_norm_eps\":1e-06,"
      "\"rope_theta\":1000000,\"vocab_size\":128,\"text_vocab_size\":256,\"text_hidden_size\":32,"
      "\"num_code_groups\":4,\"rope_scaling\":{\"mrope_section\":[2,1,1],\"rope_type\":\"default\"},"
      "\"codec_bos_id\":80,\"codec_eos_token_id\":81,\"codec_think_id\":84,"
      "\"codec_nothink_id\":85,\"codec_pad_id\":79,\"codec_think_bos_id\":86,"
      "\"codec_think_eos_id\":87,\"codec_language_id\":{\"english\":70,\"chinese\":71},"
      "\"code_predictor_config\":{\"hidden_size\":16,\"intermediate_size\":32,"
      "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":8,"
      "\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"vocab_size\":64}}}";

  char custom_tmpl[] = "/tmp/qt_cpu_custom_XXXXXX", base_tmpl[] = "/tmp/qt_cpu_0b6_XXXXXX";
  char *custom_dir = mkdtemp(custom_tmpl), *base_dir = mkdtemp(base_tmpl);
  if (!custom_dir || !base_dir) {
    check(0, "create temp dirs for synthetic variant checks");
    return;
  }
  char error[512] = "";
  int made = !synth_create(custom_dir, k_custom, k_codec, 11) &&
             !synth_create(base_dir, k_0b6, k_codec, 23);
  check(made, "synthetic CustomVoice and 0.6B checkpoints created");
  if (!made) {
    synth_cleanup(custom_dir), synth_cleanup(base_dir);
    return;
  }
  qt_weights *wc = qt_weights_open(custom_dir, error, sizeof error);
  qt_weights *wb = qt_weights_open(base_dir, error, sizeof error);
  check(wc && wb, "synthetic CustomVoice and 0.6B weights open");
  if (wc && wb) {
    const uint32_t text_ids[2] = {10, 11};
    qt_prompt p;
    // CustomVoice dialect override for chinese.
    qt_voice v = {"chinese", NULL, "dylan"};
    int rc = qt_prompt_build(wc, text_ids, 2, &v, &p, error, sizeof error);
    check(!rc && p.hidden == 16 && p.prefill_rows == 10 && p.trailing_rows == 2 &&
              rows_close(wc, p.prefill + 0 * 16, 1, -1, NULL) &&
              rows_close(wc, p.prefill + 3 * 16, 6, 84, NULL) &&
              rows_close(wc, p.prefill + 5 * 16, 6, 72, NULL) &&
              rows_close(wc, p.prefill + 7 * 16, 6, 91, NULL) &&
              rows_close(wc, p.prefill + 8 * 16, 4, 79, NULL) &&
              rows_close(wc, p.prefill + 9 * 16, 10, 80, NULL) &&
              rows_close(wc, p.trailing + 0 * 16, 11, -1, NULL) &&
              rows_close(wc, p.trailing + 1 * 16, 5, -1, NULL) &&
              rows_close(wc, p.pad, 6, -1, NULL),
          "CustomVoice prompt dialect override for chinese");
    qt_prompt_free(&p);
    // CustomVoice dialect override for auto.
    v = (qt_voice){"auto", NULL, "Dylan"};
    rc = qt_prompt_build(wc, text_ids, 2, &v, &p, error, sizeof error);
    check(!rc && p.prefill_rows == 10 && rows_close(wc, p.prefill + 5 * 16, 6, 72, NULL) &&
              rows_close(wc, p.prefill + 7 * 16, 6, 91, NULL),
          "CustomVoice prompt dialect override for auto");
    qt_prompt_free(&p);
    // CustomVoice explicit english preserved on dialect speaker.
    v = (qt_voice){"english", NULL, "dylan"};
    rc = qt_prompt_build(wc, text_ids, 2, &v, &p, error, sizeof error);
    check(!rc && p.prefill_rows == 10 && rows_close(wc, p.prefill + 5 * 16, 6, 70, NULL),
          "CustomVoice prompt preserves explicit english");
    qt_prompt_free(&p);
    // CustomVoice plain speaker with auto uses codec_nothink (9 prefill rows).
    v = (qt_voice){"auto", NULL, "ryan"};
    rc = qt_prompt_build(wc, text_ids, 2, &v, &p, error, sizeof error);
    check(!rc && p.prefill_rows == 9 && rows_close(wc, p.prefill + 3 * 16, 6, 85, NULL) &&
              rows_close(wc, p.prefill + 6 * 16, 6, 90, NULL),
          "CustomVoice plain speaker auto uses nothink");
    qt_prompt_free(&p);
    // CustomVoice errors: empty/unknown speaker and x-vector rejected.
    v = (qt_voice){"english", NULL, "nobody"};
    check(qt_prompt_build(wc, text_ids, 2, &v, &p, error, sizeof error) == -1,
          "CustomVoice rejects unknown speaker");
    v = (qt_voice){"english", NULL, ""};
    check(qt_prompt_build(wc, text_ids, 2, &v, &p, error, sizeof error) == -1,
          "CustomVoice rejects empty speaker");
    float fake_xvec[16];
    for (int i = 0; i < 16; ++i)
      fake_xvec[i] = 0.05f * (float)(i + 1);
    v = (qt_voice){"english", fake_xvec, NULL};
    check(qt_prompt_build(wc, text_ids, 2, &v, &p, error, sizeof error) == -1,
          "CustomVoice rejects x-vector");
    check(qt_spk_open(wc, error, sizeof error) == NULL,
          "CustomVoice has no speaker encoder");

    // 0.6B-shaped prompt (text_hidden=32 != talker.hidden=16) with x-vector.
    v = (qt_voice){"english", fake_xvec, NULL};
    rc = qt_prompt_build(wb, text_ids, 2, &v, &p, error, sizeof error);
    check(!rc && p.hidden == 16 && p.prefill_rows == 10 && p.trailing_rows == 2 &&
              rows_close(wb, p.prefill + 5 * 16, 6, 70, NULL) &&
              rows_close(wb, p.prefill + 7 * 16, 6, -1, fake_xvec) &&
              rows_close(wb, p.prefill + 8 * 16, 4, 79, NULL) &&
              rows_close(wb, p.prefill + 9 * 16, 10, 80, NULL) &&
              rows_close(wb, p.trailing + 0 * 16, 11, -1, NULL) &&
              rows_close(wb, p.trailing + 1 * 16, 5, -1, NULL) &&
              rows_close(wb, p.pad, 6, -1, NULL),
          "0.6B-shaped prompt (text_hidden 32 -> talker 16)");
    qt_prompt_free(&p);
    // 0.6B-shaped speaker encoder (spk_dim=16).
    qt_spk *spk = qt_spk_open(wb, error, sizeof error);
    check(spk != NULL, "0.6B-shaped speaker encoder opens");
    if (spk) {
      float pcm[4096], x1[16], x2[16];
      for (int i = 0; i < 4096; ++i)
        pcm[i] = (float)(0.3 * sin(2 * M_PI * 440.0 * i / 24000.0));
      long frames = qt_spk_mel(pcm, 4096, NULL);
      float *mel = malloc((size_t)frames * 128 * sizeof *mel);
      int ok = mel && qt_spk_mel(pcm, 4096, mel) == frames &&
               !qt_spk_embed(spk, pcm, 4096, x1) &&
               !qt_spk_xvector(spk, mel, (uint32_t)frames, x2);
      int finite_nz = 0, same = 1;
      for (int i = 0; ok && i < 16; ++i) {
        if (!isfinite(x1[i]))
          ok = 0;
        if (fabsf(x1[i]) > 1e-8f)
          finite_nz = 1;
        if (fabsf(x1[i] - x2[i]) > 1e-6f)
          same = 0;
      }
      check(ok && finite_nz && same, "0.6B-shaped speaker encoder embed matches xvector");
      free(mel);
      qt_spk_close(spk);
    }
  }
  qt_weights_close(wc);
  qt_weights_close(wb);
  synth_cleanup(custom_dir);
  synth_cleanup(base_dir);
}

static void unit_checks(void) {
  voice_checks();
  synthetic_variant_checks();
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
