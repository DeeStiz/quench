// Fish Speech S2 Pro reference-free dual autoregressive synthesis.
// Graph interface follows moonbox-dev/s2-pro-ONNX (see docs/speech.md).
#include "fish_voice.h"
#include "tokenizer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef FISH_ORT
#include "speech_ort.h"
void fish_voice_close(fish_voice *v) {
  if (!v)
    return;
  const OrtApi *a = v->api;
  if (a) {
    for (int j = 0; j < GRAPHS; j++)
      a->ReleaseSession(v->graph[j]);
    a->ReleaseMemoryInfo(v->mem);
    a->ReleaseEnv(v->env);
  }
  if (v->tok)
    qt_free(v->tok);
  free(v->style);
  free(v);
}

fish_voice *fish_voice_open(const char *dir, int quick) {
  const OrtApi *a = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  fish_voice *v = calloc(1, sizeof *v);
  if (!v || !a) {
    free(v);
    return NULL;
  }
  v->api = a;
  OrtSessionOptions *opts = NULL;
  int ok = 0;
  char error[256] = {0};
  if (quick) {
    v->style = read_style(dir);
    if (!v->style) {
      fprintf(stderr, "Invalid Supertonic style or index\n");
      goto done;
    }
  } else {
    v->tok = qt_open(dir, error, sizeof error);
    if (!v->tok || qt_special(v->tok, "<|voice|>") != 151673 ||
        qt_special(v->tok, "<|im_end|>") != 151645) {
      fprintf(stderr, "Invalid S2 tokenizer: %s\n", error);
      goto done;
    }
  }
  TRY(CreateEnv(ORT_LOGGING_LEVEL_ERROR, "quench-s2", &v->env));
  TRY(CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &v->mem));
  TRY(CreateSessionOptions(&opts));
  TRY(SetIntraOpNumThreads(opts, 8));
  TRY(AddSessionConfigEntry(opts, "session.intra_op.allow_spinning", "0"));
  TRY(DisableCpuMemArena(opts));
  const char *names[] = {"embed", "decoder", "head", "fast", "codec_dec"};
  const char *fast_names[] = {"duration_predictor", "text_encoder",
                              "vector_estimator", "vocoder"};
  for (int i = 0; i < (quick ? 4 : GRAPHS); i++) {
    char path[4096];
    if (snprintf(path, sizeof path, "%s/%s.onnx", dir,
                 quick ? fast_names[i] : names[i]) >= (int)sizeof path)
      goto done;
    TRY(CreateSession(v->env, path, opts, &v->graph[i]));
  }
  for (int j = 0; j < KV; j++)
    for (int k = 0; k < 2; k++)
      snprintf(v->cache_names[k][j], 48, "%s.%d.%s",
               k ? "present" : "past_key_values", j / 2,
               j % 2 ? "value" : "key");
  ok = 1;
done:
  a->ReleaseSessionOptions(opts);
  if (!ok) {
    fish_voice_close(v);
    return NULL;
  }
  return v;
}

// Keep layer K/V across semantic frames. Inputs and outputs have different
// names.
typedef struct {
  OrtValue *past[KV];
  int total;
} context;
static int step(fish_voice *v, context *ctx, int64_t *codes, int n, float *h) {
  const OrtApi *a = v->api;
  OrtValue *ids = NULL, *embedding = NULL, *in[2 + KV] = {0},
           *out[1 + KV] = {0}, *empty = NULL;
  const char *inputs[2 + KV] = {"inputs_embeds", "attention_mask"},
                         *outputs[1 + KV] = {"hidden_states"};
  int64_t mask[MAX_TEXT + MAX_FRAMES];
  int ok = 0;
  size_t count = (size_t)n * D;
  _Float16 *x = malloc(count * sizeof *x);
  if (!x)
    goto done;
  int total = ctx->total + n;
  for (int i = 0; i < total; i++)
    mask[i] = 1;
  TRY(CreateTensorWithDataAsOrtValue(
      v->mem, codes, 11 * n * sizeof *codes, (int64_t[]){1, 11, n}, 3,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &ids));
  TRY(Run(v->graph[EMBED], NULL, (const char *[]){"codes"},
          (const OrtValue **)&ids, 1, inputs, 1, &embedding));
  float *e = data(a, embedding, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &count);
  if (!e)
    goto done;
  for (size_t i = 0; i < count; i++)
    x[i] = e[i];
  TRY(CreateTensorWithDataAsOrtValue(
      v->mem, x, count * sizeof *x, (int64_t[]){1, n, D}, 3,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &in[0]));
  TRY(CreateTensorWithDataAsOrtValue(
      v->mem, mask, total * sizeof *mask, (int64_t[]){1, total}, 2,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in[1]));
  if (!ctx->total)
    TRY(CreateTensorWithDataAsOrtValue(v->mem, x, 0, (int64_t[]){1, 8, 0, 128},
                                       4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                                       &empty));
  for (int i = 0; i < KV; i++) {
    inputs[i + 2] = v->cache_names[0][i];
    outputs[i + 1] = v->cache_names[1][i];
    in[i + 2] = empty ? empty : ctx->past[i];
  }
  TRY(Run(v->graph[DECODER], NULL, inputs, (const OrtValue **)in, 2 + KV,
          outputs, 1 + KV, out));
  _Float16 *y = data(a, out[0], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &count);
  if (!y)
    goto done;
  for (int i = 0; i < D; i++)
    h[i] = y[count - D + i];
  for (int i = 0; i < KV; i++) {
    a->ReleaseValue(ctx->past[i]);
    ctx->past[i] = out[i + 1];
    out[i + 1] = NULL;
  }
  ctx->total = total;
  ok = 1;
done:
  for (int i = 0; i <= KV; i++)
    a->ReleaseValue(out[i]);
  a->ReleaseValue(ids);
  a->ReleaseValue(embedding);
  a->ReleaseValue(in[0]);
  a->ReleaseValue(in[1]);
  a->ReleaseValue(empty);
  free(x);
  return ok;
}

// Top-k and nucleus filtering use unscaled logits. Raise temperature on a
// recent repeat.
static int sample(const float *x, int n, int retry) {
  int top[30], k = 0;
  double total = 0;
  for (int i = 0; i < n; i++) {
    if (!isfinite(x[i]))
      return -1;
    int j = k;
    while (j && x[i] > x[top[j - 1]]) {
      if (j < 30)
        top[j] = top[j - 1];
      --j;
    }
    if (j < 30)
      top[j] = i;
    if (k < 30)
      k++;
  }
  float best = x[top[0]];
  for (int i = 0; i < n; i++)
    total += exp(x[i] - best);
  double cumulative = 0, weight = 0;
  int id = top[0];
  for (int i = 0; i < k; i++) {
    double delta = x[top[i]] - best;
    cumulative += exp(delta);
    if (i && cumulative > total * (retry ? .9 : .7))
      break;
    double p = exp(delta / (retry ? 1 : .7));
    weight += p;
    if (arc4random() / 4294967296.0 * weight < p)
      id = top[i];
  }
  return id;
}
static int frame(fish_voice *v, float *h, int64_t *codes, int64_t *history,
                 int pos, fish_cancel cancel, void *user) {
  const OrtApi *a = v->api;
  OrtValue *in[2] = {0}, *out = NULL;
  const char *inputs[] = {"hidden", "codes"}, *outputs[] = {"logits"};
  int rc = -1;
  TRY(CreateTensorWithDataAsOrtValue(
      v->mem, h, D * sizeof *h, (int64_t[]){1, D}, 2,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in[0]));
  for (int j = 0; j < 10; j++) {
    if (cancel && cancel(user))
      goto done;
    if (j)
      TRY(CreateTensorWithDataAsOrtValue(
          v->mem, codes + 1, j * sizeof *codes, (int64_t[]){1, j}, 2,
          ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in[1]));
    TRY(Run(v->graph[j ? FAST : HEAD], NULL, inputs, (const OrtValue **)in,
            j ? 2 : 1, outputs, 1, &out));
    size_t n = j ? 4096 : 4097;
    float *x = data(a, out, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &n);
    if (!x)
      goto done;
    int id = sample(x, (int)n, 0);
    if (!j && id != END) {
      for (int i = pos - 1; i >= 0 && i >= pos - 10; i--)
        if (history[i] == id) {
          id = sample(x, (int)n, 1);
          break;
        }
    }
    if (id < 0)
      goto done;
    if (id == END) {
      rc = 0;
      goto done;
    }
    codes[j + 1] = id;
    a->ReleaseValue(out);
    out = NULL;
    a->ReleaseValue(in[1]);
    in[1] = NULL;
  }
  codes[0] = SEM + codes[1];
  rc = 1;
done:
  a->ReleaseValue(out);
  a->ReleaseValue(in[0]);
  a->ReleaseValue(in[1]);
  return rc;
}
static float *decode(fish_voice *v, int64_t *frames, int n, size_t *length) {
  const OrtApi *a = v->api;
  OrtValue *in = NULL, *out = NULL;
  float *result = NULL;
  for (int j = 1; j < 10; j++)
    memmove(frames + j * n, frames + j * MAX_FRAMES, n * sizeof *frames);
  TRY(CreateTensorWithDataAsOrtValue(v->mem, frames, 10 * n * sizeof *frames,
                                     (int64_t[]){1, 10, n}, 3,
                                     ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in));
  TRY(Run(v->graph[CODEC], NULL, (const char *[]){"codes"},
          (const OrtValue **)&in, 1, (const char *[]){"wav"}, 1, &out));
  size_t count = 2048 * n;
  float *p = data(a, out, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &count);
  if (!p)
    goto done;
  float peak = 0;
  for (size_t i = 0; i < count; i++) {
    if (!isfinite(p[i]))
      goto done;
    peak = fmaxf(peak, fabsf(p[i]));
  }
  if (peak < .001f)
    goto done;
  result = malloc(count * sizeof(float));
  if (result) {
    float gain = fminf(1.f, .97f / peak);
    for (size_t i = 0; i < count; i++)
      result[i] = p[i] * gain;
    *length = count;
  }
done:
  a->ReleaseValue(in);
  a->ReleaseValue(out);
  return result;
}
float *fish_voice_render(fish_voice *v, const char *text, size_t *length,
                         fish_cancel cancel, void *user) {
  if (v->style)
    return supertonic(v, text, length, cancel, user);
  const char *prefix = "<|im_start|>system\nconvert the provided text to "
                       "speech<|im_end|>\n<|im_start|>user\n<|speaker:0|>";
  const char *suffix = "<|im_end|>\n<|im_start|>assistant\n<|voice|>";
  qt_ids ids = {0};
  context ctx = {0};
  float *result = NULL;
  int64_t codes[11 * MAX_TEXT] = {0}, frames[10 * MAX_FRAMES];
  float h[D];
  if (qt_encode(v->tok, prefix, strlen(prefix), 1, &ids) ||
      qt_encode(v->tok, text, strlen(text), 0, &ids) ||
      qt_encode(v->tok, suffix, strlen(suffix), 1, &ids) ||
      ids.count > MAX_TEXT)
    goto done;
  for (size_t j = 0; j < ids.count; j++)
    codes[j] = ids.ids[j];
  for (int pos = 0; pos < MAX_FRAMES; pos++) {
    if ((cancel && cancel(user)) ||
        !step(v, &ctx, codes, pos ? 1 : (int)ids.count, h))
      goto done;
    int rc = frame(v, h, codes, frames, pos, cancel, user);
    if (rc < 0)
      goto done;
    if (!rc) {
      if (pos)
        result = decode(v, frames, pos, length);
      goto done;
    }
    for (int j = 0; j < 10; j++)
      frames[j * MAX_FRAMES + pos] = codes[j + 1];
  }
  fprintf(stderr, "S2 Pro exceeded the spoken reply limit\n");
done:
  for (int j = 0; j < KV; j++)
    v->api->ReleaseValue(ctx.past[j]);
  qt_ids_free(&ids);
  return result;
}
#else
fish_voice *fish_voice_open(const char *dir, int quick) {
  (void)dir;
  (void)quick;
  fprintf(stderr, "Rebuild quench-speech with libonnxruntime installed to use "
                  "neural voices\n");
  return NULL;
}
void fish_voice_close(fish_voice *v) { (void)v; }
float *fish_voice_render(fish_voice *v, const char *text, size_t *length,
                         fish_cancel cancel, void *user) {
  (void)v;
  (void)text;
  (void)length;
  (void)cancel;
  (void)user;
  return NULL;
}
#endif
