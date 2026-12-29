// Gemma 4 Unified has no separate tower. Normalize the raw 48x48 RGB
// patches or 640-sample frames and project directly into language space. With a
// GGUF model, the weights are in the projector beside it.
#define ACCELERATE_NEW_LAPACK
#include "affine_load.h"
#include "gemma_media_memory.h"
#include "gemma_mmproj.h"
#include "vision_input.h"
#include "weight_read.h"
#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

enum { H = GEM_WIDTH, P = GEM_PIXELS, A = GEM_SAMPLES };
typedef struct {
  float *ln1, *b1, *ln2, *b2, *ln3, *b3, *pos, *bias, *patch, *vision, *audio;
} projector;
static float unpack(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static uint16_t pack(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
static float bf(float f) { return unpack(pack(f)); }

// The same shape checks run at catalog discovery and before reading data.
static int vector(const qd_checkpoint *ck, const char *suffix, unsigned rows,
                  float **out) {
  unsigned cols = rows == 1120 ? 2 : 0, depth = cols ? H : 0;
  char name[128];
  snprintf(name, sizeof name, "vision_embedder.%s", suffix);
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); i++) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (strcmp(t->name, name))
      continue;
    size_t n = (size_t)rows * (cols ? cols : 1) * (depth ? depth : 1);
    if (t->rows != rows || t->columns != cols || t->rank != (depth ? 3u : 1u) ||
        t->dtype != QD_TYPE_BF16 || t->bytes != n * 2)
      return -1;
    if (!out)
      return 0;
    int fd = openat(qd_checkpoint_directory(ck),
                    qd_checkpoint_shard(ck, t->shard), O_RDONLY);
    if (fd < 0)
      return -1;
    uint16_t *raw = malloc(t->bytes);
    float *v = malloc(n * sizeof *v);
    int ok = raw && v && !qd_weight_read_one(fd, raw, t->offset, t->bytes);
    close(fd);
    if (ok)
      for (size_t j = 0; j < n; j++)
        v[j] = unpack(raw[j]);
    else
      free(v);
    free(raw);
    *out = ok ? v : NULL;
    return ok ? 0 : -1;
  }
  return -1;
}
static int matrix(const qd_checkpoint *ck, const char *name, unsigned width,
                  float **out) {
  char error[256];
  if (out && !(*out = malloc((size_t)H * width * sizeof **out)))
    return -1;
  return qd_affine_load(ck, name, H, width, out ? *out : NULL, error, sizeof error);
}
static int load(const qd_checkpoint *ck, projector *p, int audio, int visual) {
#define FIELD(k) (p ? &p->k : NULL)
  if (audio && matrix(ck, "embed_audio.embedding_projection", A, FIELD(audio)))
    return -1;
  if (!visual)
    return 0;
  return matrix(ck, "vision_embedder.patch_dense", P, FIELD(patch)) ||
         matrix(ck, "embed_vision.embedding_projection", H, FIELD(vision)) ||
         vector(ck, "patch_dense.bias", H, FIELD(bias)) ||
         vector(ck, "patch_ln1.weight", P, FIELD(ln1)) ||
         vector(ck, "patch_ln1.bias", P, FIELD(b1)) ||
         vector(ck, "patch_ln2.weight", H, FIELD(ln2)) ||
         vector(ck, "patch_ln2.bias", H, FIELD(b2)) ||
         vector(ck, "pos_norm.weight", H, FIELD(ln3)) ||
         vector(ck, "pos_norm.bias", H, FIELD(b3)) ||
         vector(ck, "pos_embedding", 1120, FIELD(pos));
#undef FIELD
}
static float *stored(const gemma_mmproj *file, const char *name, size_t count) {
  float *x = malloc(count * sizeof *x);
  if (x && gemma_mmproj_read(file, name, 0, count, x)) {
    free(x);
    x = NULL;
  }
  return x;
}
static int load_mmproj(const gemma_mmproj *file, projector *p, int audio, int visual) {
  if (audio && !(p->audio = stored(file, "embed_audio.embedding_projection.weight", (size_t)A * H)))
    return -1;
  return visual &&
         (!(p->patch = stored(file, "vision_embedder.patch_dense.weight", (size_t)P * H)) ||
          !(p->vision = stored(file, "embed_vision.embedding_projection.weight", (size_t)H * H)) ||
          !(p->bias = stored(file, "vision_embedder.patch_dense.bias", H)) ||
          !(p->ln1 = stored(file, "vision_embedder.patch_ln1.weight", P)) ||
          !(p->b1 = stored(file, "vision_embedder.patch_ln1.bias", P)) ||
          !(p->ln2 = stored(file, "vision_embedder.patch_ln2.weight", H)) ||
          !(p->b2 = stored(file, "vision_embedder.patch_ln2.bias", H)) ||
          !(p->ln3 = stored(file, "vision_embedder.pos_norm.weight", H)) ||
          !(p->b3 = stored(file, "vision_embedder.pos_norm.bias", H)) ||
          !(p->pos = stored(file, "vision_embedder.pos_embedding", (size_t)2 * GEM_POSITIONS * H)));
}
int qv_gemma_weights(const qv_connector *c, const qd_checkpoint *ck) {
  return c->out == H && !load(ck, NULL, 1, 1);
}
static void normalize(float *x, int n, const float *w, const float *b) {
  double mean = 0, ss = 0;
  if (w) {
    for (int i = 0; i < n; i++)
      mean += x[i];
    mean /= n;
  }
  for (int i = 0; i < n; i++) {
    double d = x[i] - mean;
    ss += d * d;
  }
  float scale = 1.0 / sqrt(ss / n + (w ? 1e-5 : 1e-6));
  for (int i = 0; i < n; i++) {
    float z = (x[i] - mean) * scale;
    x[i] = bf(w ? z * w[i] + b[i] : z);
  }
}
static void linear(float *x, float *w, float *out, int n, int width) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, H, width, 1, x, width,
              w, width, 0, out, H);
}
int qv_gemma_project(const qv_connector *c, const char *dir, qv_prompt *v, const uint32_t *ids,
                     void **raw, char *error, size_t size) {
  int audio = 0, visual = 0, rc = -1;
  projector p = {0};
  for (uint32_t k = 0; k < v->count; k++) {
    if (ids[v->images[k].start] == GEM_AUDIO)
      audio = 1;
    else
      visual = 1;
  }
  int invalid;
  if (c->mmproj) {
    gemma_mmproj file;
    if (gemma_mmproj_open(&file, dir, H, error, size))
      return -1;
    invalid = load_mmproj(&file, &p, audio, visual);
    gemma_mmproj_close(&file);
  } else {
    qd_checkpoint *ck = qd_checkpoint_open(dir, error, size);
    if (!ck)
      return -1;
    invalid = load(ck, &p, audio, visual);
    qd_checkpoint_close(ck);
  }
  float *x = malloc((size_t)GEM_ROWS * P * sizeof(float)),
        *y = malloc((size_t)GEM_ROWS * H * sizeof(float));
  if (invalid || !x || !y)
    goto done;
  for (uint32_t k = 0; k < v->count; k++) {
    qv_image *im = v->images + k;
    int n = im->height * im->width;
    if (n <= 0 || n > GEM_ROWS)
      goto done;
    if (ids[im->start] == GEM_AUDIO) {
      memcpy(x, raw[k], (size_t)n * A * sizeof(float));
      for (int i = 0; i < n; i++)
        normalize(x + i * A, A, NULL, NULL);
      linear(x, p.audio, y, n, A);
    } else {
      const uint8_t *pixels = raw[k];
      int w = im->width;
      for (int i = 0; i < n; i++) {
        float *row = x + i * P;
        for (int j = 0; j < 48; j++)
          for (int u = 0; u < 48; u++) {
            int at = 4 * ((i / w * 48 + j) * w * 48 + i % w * 48 + u);
            for (int rgb = 0; rgb < 3; rgb++)
              row[(j * 48 + u) * 3 + rgb] = pixels[at + rgb] / 255.f;
          }
        normalize(row, P, p.ln1, p.b1);
      }
      linear(x, p.patch, y, n, P);
      for (int i = 0; i < n; i++) {
        float *row = y + i * H;
        for (int j = 0; j < H; j++)
          row[j] = bf(row[j] + p.bias[j]);
        normalize(row, H, p.ln2, p.b2);
        for (int j = 0; j < H; j++)
          row[j] = bf(row[j] + bf(p.pos[2 * (i % w) * H + j] +
                                  p.pos[(2 * (i / w) + 1) * H + j]));
        normalize(row, H, p.ln3, p.b3);
        normalize(row, H, NULL, NULL);
      }
      linear(y, p.vision, x, n, H);
      memcpy(y, x, (size_t)n * H * sizeof(float));
    }
    im->features = malloc((size_t)n * H * 2);
    if (!im->features)
      goto done;
    for (int j = 0; j < n * H; j++)
      im->features[j] = pack(y[j]);
  }
  rc = 0;
done:
  free(x);
  free(y);
  free(p.ln1);
  free(p.b1);
  free(p.ln2);
  free(p.b2);
  free(p.ln3);
  free(p.b3);
  free(p.pos);
  free(p.bias);
  free(p.patch);
  free(p.vision);
  free(p.audio);
  if (rc)
    snprintf(error, size, "failed to project Gemma media");
  return rc;
}
