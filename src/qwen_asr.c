// Qwen3-ASR 0.6B, merged INT4 export. CPU only, independent of the
// server's active chat checkpoint. See docs/speech.md for the exact revision.
#include "qwen_asr.h"
#include <stdio.h>
#ifdef FISH_ORT
#include "speech_graph.h"
#include "tokenizer.h"
#include <fcntl.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { WIDTH = 1024, VOCAB = 151936, MAX_PROMPT = 512, MAX_NEW = 256 };
struct qwen_asr {
  const OrtApi *api;
  OrtEnv *env;
  OrtMemoryInfo *mem;
  OrtSession *encoder, *decoder;
  qt_tokenizer *tok;
  const _Float16 *embedding;
};
static const size_t table_size = VOCAB * WIDTH * sizeof(_Float16);

void qwen_asr_close(qwen_asr *q) {
  if (!q)
    return;
  const OrtApi *a = q->api;
  a->ReleaseSession(q->encoder);
  a->ReleaseSession(q->decoder);
  a->ReleaseMemoryInfo(q->mem);
  a->ReleaseEnv(q->env);
  qt_free(q->tok);
  if (q->embedding)
    munmap((void *)q->embedding, table_size);
  free(q);
}

qwen_asr *qwen_asr_open(const char *dir) {
  const OrtApi *a = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (!a)
    return NULL;
  qwen_asr *q = calloc(1, sizeof *q);
  if (!q)
    return NULL;
  q->api = a;
  int ok = 0;
  OrtSessionOptions *opts = NULL;
  char path[4096], err[256] = {0};
  q->tok = qt_open(dir, err, sizeof err);
  if (!q->tok || qt_special(q->tok, "<asr_text>") != 151704 ||
      qt_special(q->tok, "<|audio_start|>") != 151669) {
    fprintf(stderr, "Invalid Qwen ASR tokenizer: %s\n", err);
    goto done;
  }
  if (snprintf(path, sizeof path, "%s/embed_tokens.bin", dir) >=
      (int)sizeof path)
    goto done;
  int fd = open(path, O_RDONLY | O_NONBLOCK);
  if (fd < 0)
    goto done;
  struct stat st;
  void *map = MAP_FAILED;
  if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size == (off_t)table_size)
    map = mmap(NULL, table_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map == MAP_FAILED)
    goto done;
  q->embedding = map;
  TRY(CreateEnv(ORT_LOGGING_LEVEL_ERROR, "quench-asr", &q->env));
  TRY(CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &q->mem));
  TRY(CreateSessionOptions(&opts));
  TRY(SetIntraOpNumThreads(opts, 6));
  TRY(AddSessionConfigEntry(opts, "session.intra_op.allow_spinning", "0"));
  TRY(DisableCpuMemArena(opts));
  if (snprintf(path, sizeof path, "%s/encoder.int4.onnx", dir) >=
      (int)sizeof path)
    goto done;
  TRY(CreateSession(q->env, path, opts, &q->encoder));
  if (snprintf(path, sizeof path, "%s/decoder_merged.int4.onnx", dir) >=
      (int)sizeof path)
    goto done;
  TRY(CreateSession(q->env, path, opts, &q->decoder));
  ok = 1;
done:
  a->ReleaseSessionOptions(opts);
  if (!ok) {
    qwen_asr_close(q);
    return NULL;
  }
  return q;
}

#define FLOAT_TENSOR(buf, len, out, rank, ...)                                 \
  TRY(CreateTensorWithDataAsOrtValue(                                          \
      q->mem, buf, (len) * sizeof(float), (int64_t[]){__VA_ARGS__}, rank,      \
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &out))
#define INT_TENSOR(buf, len, out, rank, ...)                                   \
  TRY(CreateTensorWithDataAsOrtValue(                                          \
      q->mem, buf, (len) * sizeof(int64_t), (int64_t[]){__VA_ARGS__}, rank,    \
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &out))

static void embed(qwen_asr *q, float *dst, int id) {
  const _Float16 *row = q->embedding + id * WIDTH;
  for (int j = 0; j < WIDTH; j++)
    dst[j] = row[j];
}

static int prompt(qwen_asr *q, const float *pcm, int count, float *x) {
  const OrtApi *a = q->api;
  int n = -1;
  OrtValue *input = NULL, *out = NULL;
  float *mel = malloc(128 * (count / 160) * sizeof(float));
  int frames = qwen_asr_features(pcm, count, mel);
  if (frames <= 0)
    goto done;
  FLOAT_TENSOR(mel, 128 * frames, input, 3, 1, 128, frames);
  TRY(Run(q->encoder, NULL, (const char *[]){"mel"},
          (const OrtValue *[]){input}, 1, (const char *[]){"audio_features"}, 1,
          &out));
  size_t elements = 0;
  float *audio = data(a, out, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &elements);
  // Empty system, user audio, assistant "language English<asr_text>".
  // These ids are specific to this ASR tokenizer, including its audio bounds.
  static const int before[] = {151644, 8948, 198, 151645, 198,
                               151644, 872,  198, 151669};
  static const int after[] = {151670, 151645, 198,  151644, 77091,
                              198,    11528,  6364, 151704};
  const size_t prefix = sizeof before / sizeof *before;
  const size_t suffix = sizeof after / sizeof *after;
  if (!audio || !elements || elements % WIDTH ||
      elements / WIDTH > MAX_PROMPT - prefix - suffix)
    goto done;
  n = 0;
  for (size_t j = 0; j < prefix; j++)
    embed(q, x + n++ * WIDTH, before[j]);
  memcpy(x + n * WIDTH, audio, elements * sizeof(float));
  n += (int)(elements / WIDTH);
  for (size_t j = 0; j < suffix; j++)
    embed(q, x + n++ * WIDTH, after[j]);
done:
  a->ReleaseValue(out);
  a->ReleaseValue(input);
  free(mel);
  return n;
}

typedef struct {
  OrtValue *k, *v;
  int used;
} asr_cache;

static int next_token(qwen_asr *q, asr_cache *c, float *x, int n) {
  const OrtApi *a = q->api;
  int total = c->used + n;
  int64_t pos[MAX_PROMPT], last = 1;
  int token = -1;
  float *mask = malloc(n * total * sizeof(float));
  OrtValue *inputs[6] = {0}, *outputs[3] = {0}, *empty = NULL;
  if (!mask)
    goto done;
  for (int i = 0; i < n; i++) {
    pos[i] = c->used + i;
    for (int j = 0; j < total; j++)
      mask[i * total + j] = j > pos[i] ? -FLT_MAX : 0.f;
  }
  FLOAT_TENSOR(x, n * WIDTH, inputs[0], 3, 1, n, WIDTH);
  INT_TENSOR(pos, n, inputs[1], 2, 1, n);
  FLOAT_TENSOR(mask, n * total, inputs[2], 4, 1, 1, n, total);
  if (!c->used)
    FLOAT_TENSOR(x, 0, empty, 5, 28, 1, 8, 0, 128);
  inputs[3] = c->used ? c->k : empty;
  inputs[4] = c->used ? c->v : empty;
  INT_TENSOR(&last, 1, inputs[5], 1, 1);
  const char *names[] = {"input_embeds", "position_ids", "attention_mask",
                         "past_keys",    "past_values",  "num_logits_to_keep"};
  const char *results[] = {"next_tokens", "present_keys", "present_values"};
  TRY(Run(q->decoder, NULL, names, (const OrtValue *const *)inputs, 6, results,
          3, outputs));
  size_t count = 1;
  int64_t *id =
      data(a, outputs[0], ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &count);
  if (!id || *id < 0 || *id >= VOCAB)
    goto done;
  token = (int)*id;
  a->ReleaseValue(c->k);
  a->ReleaseValue(c->v);
  c->k = outputs[1];
  c->v = outputs[2];
  c->used = total;
  outputs[1] = outputs[2] = NULL;
done:
  for (int i = 0; i < 3; i++) {
    a->ReleaseValue(inputs[i]);
    a->ReleaseValue(outputs[i]);
  }
  a->ReleaseValue(inputs[5]);
  a->ReleaseValue(empty);
  free(mask);
  return token;
}

int qwen_asr_transcribe(qwen_asr *q, const float *pcm, int count, char *text,
                        size_t size, _Atomic bool *cancel) {
  if ((cancel && *cancel) || !q || !pcm || count <= 200 || count > 480000 ||
      !text || size < 2)
    return -1;
  float *x = malloc(MAX_PROMPT * WIDTH * sizeof(float));
  if (!x)
    return -1;
  int n = prompt(q, pcm, count, x), rc = -1;
  size_t used = 0;
  asr_cache cache = {0};
  for (int i = 0; n > 0 && i < MAX_NEW && !(cancel && *cancel); i++) {
    int id = next_token(q, &cache, x, n);
    if (id == 151643 || id == 151645) {
      if (used) {
        text[used] = 0;
        rc = 0;
      }
      break;
    }
    if (id < 0 || id >= 151643)
      break;
    size_t len;
    const uint8_t *p = qt_bytes(q->tok, id, &len);
    if (!p || !len || len >= size - used || memchr(p, 0, len))
      break;
    memcpy(text + used, p, len);
    used += len;
    embed(q, x, id);
    n = 1;
  }
  q->api->ReleaseValue(cache.k);
  q->api->ReleaseValue(cache.v);
  free(x);
  return rc;
}
#else
qwen_asr *qwen_asr_open(const char *dir) {
  (void)dir;
  return NULL;
}
void qwen_asr_close(qwen_asr *q) { (void)q; }
int qwen_asr_transcribe(qwen_asr *q, const float *pcm, int n, char *s,
                        size_t size, _Atomic bool *c) {
  (void)q;
  (void)pcm;
  (void)n;
  (void)s;
  (void)size;
  (void)c;
  return -1;
}
#endif
