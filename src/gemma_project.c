// Gemma 4 Unified has no separate tower. Normalize the raw 48x48 RGB
// patches or 640-sample frames and project directly into language space.
#define ACCELERATE_NEW_LAPACK
#include "vision_input.h"
#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

enum { H = 3840, P = 48 * 48 * 3, A = 640 };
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
static int tensor(const qd_checkpoint *ck, const char *prefix,
                  const char *suffix, unsigned rows, unsigned cols,
                  unsigned depth, int packed, void **out) {
  char name[128];
  snprintf(name, sizeof name, "%s%s", prefix, suffix);
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); i++) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (strcmp(t->name, name))
      continue;
    size_t n = (size_t)rows * (cols ? cols : 1) * (depth ? depth : 1);
    if (t->rows != rows || t->columns != cols ||
        t->rank != (depth  ? 3u
                    : cols ? 2u
                           : 1u) ||
        t->dtype != (packed ? QD_TYPE_U32 : QD_TYPE_BF16) ||
        t->bytes != n * (packed ? 4 : 2))
      return -1;
    if (!out)
      return 0;
    int fd = openat(qd_checkpoint_directory(ck),
                    qd_checkpoint_shard(ck, t->shard), O_RDONLY);
    if (fd < 0)
      return -1;
    void *raw = malloc(t->bytes);
    int ok = raw && pread(fd, raw, t->bytes, t->offset) == (ssize_t)t->bytes;
    close(fd);
    if (!ok) {
      free(raw);
      return -1;
    }
    if (!packed) {
      float *v = malloc(n * sizeof *v);
      if (!v) {
        free(raw);
        return -1;
      }
      for (size_t j = 0; j < n; j++)
        v[j] = unpack(((uint16_t *)raw)[j]);
      free(raw);
      raw = v;
    }
    *out = raw;
    return 0;
  }
  return -1;
}
static int matrix(const qd_checkpoint *ck, const char *name, int width,
                  float **out) {
  void *w = NULL, *s = NULL, *b = NULL;
  int rc = tensor(ck, name, ".weight", H, width / 8, 0, 1, out ? &w : NULL) ||
           tensor(ck, name, ".scales", H, width / 64, 0, 0, out ? &s : NULL) ||
           tensor(ck, name, ".biases", H, width / 64, 0, 0, out ? &b : NULL);
  if (!rc && out) {
    size_t n = (size_t)H * width;
    float *v = malloc(n * sizeof *v);
    if (v)
      for (size_t i = 0; i < n; i++) {
        unsigned q = (((uint32_t *)w)[i / 8] >> (4 * (i % 8))) & 15;
        v[i] = bf(fmaf(q, ((float *)s)[i / 64], ((float *)b)[i / 64]));
      }
    *out = v;
    rc = !v;
  }
  free(w);
  free(s);
  free(b);
  return rc;
}
static int vector(const qd_checkpoint *ck, const char *name, unsigned n,
                  float **out) {
  void *data = NULL;
  int rc = tensor(ck, "vision_embedder.", name, n, n == 1120 ? 2 : 0,
                  n == 1120 ? H : 0, 0, out ? &data : NULL);
  if (out)
    *out = data;
  return rc;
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
int qv_gemma_project(const char *dir, qv_prompt *v, const uint32_t *ids,
                     void **raw, char *error, size_t size) {
  int audio = 0, visual = 0, rc = -1;
  projector p = {0};
  for (uint32_t k = 0; k < v->count; k++) {
    if (ids[v->images[k].start] == GEM_AUDIO)
      audio = 1;
    else
      visual = 1;
  }
  qd_checkpoint *ck = qd_checkpoint_open(dir, error, size);
  if (!ck)
    return -1;
  int invalid = load(ck, &p, audio, visual);
  qd_checkpoint_close(ck);
  float *x = malloc(750 * P * sizeof(float)),
        *y = malloc(750 * H * sizeof(float));
  if (invalid || !x || !y)
    goto done;
  for (uint32_t k = 0; k < v->count; k++) {
    qv_image *im = v->images + k;
    int n = im->height * im->width;
    if (n <= 0 || n > 750)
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
            for (int c = 0; c < 3; c++)
              row[(j * 48 + u) * 3 + c] = pixels[at + c] / 255.f;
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
