#ifdef FISH_ORT
#include "speech_ort.h"
#include <math.h>
#include <stdlib.h>
// Supertonic 2 English voice. Fixed F1 style, no speaker recording.
// The four CPU graphs share the same runtime and cancellation as S2.
#include <jansson.h>
typedef struct fast_style {
  int64_t index[128];
  float duration[8 * 16], style[50 * 256];
} fast_style;

static int style_data(json_t *root, const char *key, float *x, size_t rows,
                      size_t cols) {
  json_t *matrix =
      json_array_get(json_object_get(json_object_get(root, key), "data"), 0);
  if (json_array_size(matrix) != rows)
    return -1;
  for (size_t r = 0; r < rows; r++) {
    json_t *row = json_array_get(matrix, r);
    if (json_array_size(row) != cols)
      return -1;
    for (size_t c = 0; c < cols; c++) {
      json_t *number = json_array_get(row, c);
      if (!json_is_number(number))
        return -1;
      *x++ = (float)json_number_value(number);
    }
  }
  return 0;
}
fast_style *read_style(const char *dir) {
  char path[4096];
  if (snprintf(path, sizeof path, "%s/unicode_indexer.json", dir) >=
      (int)sizeof path)
    return NULL;
  json_t *index = json_load_file(path, 0, NULL);
  fast_style *s = calloc(1, sizeof *s);
  int ok = 0;
  json_t *root = NULL;
  if (!s || json_array_size(index) < 128)
    goto done;
  for (int i = 0; i < 128; i++) {
    json_t *id = json_array_get(index, i);
    if (!json_is_integer(id))
      goto done;
    s->index[i] = json_integer_value(id);
  }
  if (snprintf(path, sizeof path, "%s/F1.json", dir) >= (int)sizeof path)
    goto done;
  root = json_load_file(path, 0, NULL);
  if (style_data(root, "style_dp", s->duration, 8, 16) ||
      style_data(root, "style_ttl", s->style, 50, 256))
    goto done;
  ok = 1;
done:
  json_decref(root);
  json_decref(index);
  if (!ok) {
    free(s);
    return NULL;
  }
  return s;
}

static double uniform(void) { return (arc4random() + .5) / 4294967296.; }
float *supertonic(fish_voice *v, const char *text, size_t *length,
                  fish_cancel cancel, void *user) {
  const OrtApi *a = v->api;
  fast_style *s = v->style;
  float *result = NULL, *noise = NULL;
  OrtValue *ids = NULL, *style = NULL, *dp = NULL, *mask = NULL,
           *duration = NULL, *emb = NULL, *latent = NULL, *next = NULL,
           *lmask = NULL, *current = NULL, *steps = NULL, *wave = NULL;
  char tagged[320];
  int64_t tokens[320];
  float ones[512];
  int n = snprintf(tagged, sizeof tagged, "<en>%s</en>", text);
  if (n <= 9 || n >= (int)sizeof tagged)
    return NULL;
  for (int i = 0; i < 512; i++)
    ones[i] = 1;
  for (int i = 0; i < n; i++) {
    unsigned c = (unsigned char)tagged[i];
    if (c >= 128 || s->index[c] < 0)
      return NULL;
    tokens[i] = s->index[c];
  }
#define FLOATS(value, pointer, size, rank, ...)                                \
  TRY(CreateTensorWithDataAsOrtValue(                                          \
      v->mem, pointer, (size) * sizeof(float), (int64_t[]){__VA_ARGS__}, rank, \
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &value))
  TRY(CreateTensorWithDataAsOrtValue(
      v->mem, tokens, n * sizeof *tokens, (int64_t[]){1, n}, 2,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &ids));
  FLOATS(dp, s->duration, 8 * 16, 3, 1, 8, 16);
  FLOATS(style, s->style, 50 * 256, 3, 1, 50, 256);
  FLOATS(mask, ones, n, 3, 1, 1, n);
  TRY(Run(v->graph[0], NULL,
          (const char *[]){"text_ids", "style_dp", "text_mask"},
          (const OrtValue *[]){ids, dp, mask}, 3, (const char *[]){"duration"},
          1, &duration));
  size_t count = 1;
  float *sec = data(a, duration, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &count);
  if (!sec || !(*sec > 0 && *sec <= 30))
    goto done;
  int samples = (int)(*sec * 44100), frames = (samples + 3071) / 3072;
  if (!samples || frames > 512)
    goto done;
  TRY(Run(v->graph[1], NULL,
          (const char *[]){"text_ids", "style_ttl", "text_mask"},
          (const OrtValue *[]){ids, style, mask}, 3,
          (const char *[]){"text_emb"}, 1, &emb));
  noise = malloc(144 * frames * sizeof(float));
  if (!noise)
    goto done;
  for (int i = 0; i < 144 * frames; i += 2) {
    double r = sqrt(-2 * log(uniform())), theta = 2 * M_PI * uniform();
    noise[i] = r * cos(theta);
    noise[i + 1] = r * sin(theta);
  }
  FLOATS(latent, noise, 144 * frames, 3, 1, 144, frames);
  FLOATS(lmask, ones, frames, 3, 1, 1, frames);
  float step = 0, total = 8;
  FLOATS(steps, &total, 1, 1, 1);
  FLOATS(current, &step, 1, 1, 1);
  for (; step < total; step++) {
    if (cancel && cancel(user))
      goto done;
    TRY(Run(
        v->graph[2], NULL,
        (const char *[]){"noisy_latent", "text_emb", "style_ttl", "latent_mask",
                         "text_mask", "current_step", "total_step"},
        (const OrtValue *[]){latent, emb, style, lmask, mask, current, steps},
        7, (const char *[]){"denoised_latent"}, 1, &next));
    a->ReleaseValue(latent);
    latent = next;
    next = NULL;
  }
  TRY(Run(v->graph[3], NULL, (const char *[]){"latent"},
          (const OrtValue *[]){latent}, 1, (const char *[]){"wav_tts"}, 1,
          &wave));
  count = 3072 * frames;
  float *p = data(a, wave, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &count);
  if (!p)
    goto done;
  float peak = 0;
  for (int i = 0; i < samples; i++) {
    if (!isfinite(p[i]))
      goto done;
    peak = fmaxf(peak, fabsf(p[i]));
  }
  if (peak < .001f)
    goto done;
  result = malloc(samples * sizeof(float));
  if (result) {
    float gain = fminf(1.f, .97f / peak);
    for (int i = 0; i < samples; i++)
      result[i] = p[i] * gain;
    *length = samples;
  }
done:
  a->ReleaseValue(ids);
  a->ReleaseValue(style);
  a->ReleaseValue(dp);
  a->ReleaseValue(mask);
  a->ReleaseValue(duration);
  a->ReleaseValue(emb);
  a->ReleaseValue(latent);
  a->ReleaseValue(next);
  a->ReleaseValue(lmask);
  a->ReleaseValue(current);
  a->ReleaseValue(steps);
  a->ReleaseValue(wave);
  free(noise);
  return result;
#undef FLOATS
}

#endif
