// Shared image tower parts. See vision_tower.h.
#define ACCELERATE_NEW_LAPACK
#include "vision_tower.h"
#include "vision_metal.h"
#include "weight_read.h"
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <unistd.h>

// Raw BF16 values start halfway through dst; each group is read before the
// widening writes catch up with it.
static void widen_inplace(float *dst, size_t count) {
  const unsigned char *raw = (const unsigned char *)dst + count * 2u;
  size_t j = 0;
  for (; j + 8 <= count; j += 8) {
    uint16_t src[8];
    uint32_t wide[8];
    memcpy(src, raw + j * 2u, sizeof src);
    for (int i = 0; i < 8; ++i)
      wide[i] = (uint32_t)src[i] << 16;
    memcpy(dst + j, wide, sizeof wide);
  }
  for (; j < count; ++j) {
    uint16_t bits;
    memcpy(&bits, raw + j * 2u, 2);
    uint32_t wide = (uint32_t)bits << 16;
    memcpy(dst + j, &wide, 4);
  }
}

const qd_tensor *qv_tower_find(const qd_checkpoint *ck, const char *name) {
  uint32_t n = qd_checkpoint_count(ck);
  for (uint32_t i = 0; i < n; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (t->component == QD_VISION && !strcmp(t->name, name))
      return t;
  }
  return NULL;
}

int qv_tower_load(qv_tower *t, const char *name, uint32_t rank,
                     uint64_t rows, uint64_t cols, uint64_t depth, float *dst) {
  size_t elems =
      (size_t)rows * (cols ? (size_t)cols : 1u) * (depth ? (size_t)depth : 1u);
  if (t->file) {
    if (!dst || !t->read(t->file, name, elems, dst))
      return 0;
    snprintf(t->error, t->error_size, "cannot read %s vision tensor %s", t->family, name);
    return -1;
  }
  const qd_tensor *q = qv_tower_find(t->ck, name);
  if (!q || q->dtype != QD_TYPE_BF16 || q->rank != rank || q->rows != rows ||
      q->columns != cols || q->bytes != elems * 2u) {
    snprintf(t->error, t->error_size,
             "missing or incompatible %s vision tensor %s", t->family, name);
    return -1;
  }
  if (!dst)
    return 0;
  int fd = openat(qd_checkpoint_directory(t->ck),
                  qd_checkpoint_shard(t->ck, q->shard), O_RDONLY);
  if (fd < 0) {
    snprintf(t->error, t->error_size, "cannot open shard for %s", name);
    return -1;
  }
  unsigned char *raw = (unsigned char *)dst + q->bytes;
  int failed = qd_weight_read_one(fd, raw, q->offset, q->bytes);
  close(fd);
  if (failed) {
    snprintf(t->error, t->error_size, "short read for %s", name);
    return -1;
  }
  widen_inplace(dst, elems);
  return 0;
}

void qv_rms_norm(const float *x, const float *w, float *y, int rows, int dim, float eps) {
  for (int i = 0; i < rows; ++i) {
    const float *xr = x + (size_t)i * dim;
    float *yr = y + (size_t)i * dim;
    float sq = 0.0f;
    vDSP_measqv(xr, 1, &sq, (vDSP_Length)dim);
    float inv = 1.0f / sqrtf(sq + eps);
    if (w) {
      for (int j = 0; j < dim; ++j)
        yr[j] = xr[j] * inv * w[j];
    } else {
      vDSP_vsmul(xr, 1, &inv, yr, 1, (vDSP_Length)dim);
    }
  }
}

int qv_tower_matmul(qv_tower *t, const float *x, const float *w, float *y, int n, int in, int out) {
  if (t->gpu) {
    if (qv_gpu_linear(t->gpu, x, w, y, n, in, out, 0)) {
      snprintf(t->error, t->error_size,
               "Metal %s vision projection failed", t->family);
      return -1;
    }
    return 0;
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, out, in, 1.0f, x, in,
              w, in, 0.0f, y, out);
  return 0;
}

int qv_tower_linear(qv_tower *t, const char *name, int n, int in, int out, const float *x,
                    float *y) {
  return qv_tower_load(t, name, 2, (uint64_t)out, (uint64_t)in, 0, t->weight) ||
         qv_tower_matmul(t, x, t->weight, y, n, in, out);
}

typedef struct {
  const float *q, *k, *v;
  float *y;
  int n, head, heads, kv_heads;
  float scale;
} attention_job;

// Split only the query rows: each still sees its head's full keys and values.
static void attention_rows(const attention_job *a, int h, int start, int rows, float *scores) {
  int n = a->n, H = a->head, Q = a->heads * H, KV = a->kv_heads * H;
  int off = h * H, kv = h / (a->heads / a->kv_heads) * H;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, n, H, a->scale,
              a->q + (size_t)start * Q + off, Q, a->k + kv, KV, 0.0f, scores, n);
  for (int i = 0; i < rows; ++i) {
    float *s = scores + (size_t)i * n, mx = 0.0f, sum = 0.0f;
    vDSP_maxv(s, 1, &mx, (vDSP_Length)n);
    float neg = -mx;
    vDSP_vsadd(s, 1, &neg, s, 1, (vDSP_Length)n);
    vvexpf(s, s, &n);
    vDSP_sve(s, 1, &sum, (vDSP_Length)n);
    float inv = 1.0f / sum;
    vDSP_vsmul(s, 1, &inv, s, 1, (vDSP_Length)n);
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, H, n, 1.0f, scores, n, a->v + kv,
              KV, 0.0f, a->y + (size_t)start * Q + off, Q);
}

void qv_attention(const float *q, const float *k, const float *v, int n, int head, int heads,
                  int kv_heads, float scale, float *scores, float *y) {
  attention_job a = {q, k, v, y, n, head, heads, kv_heads, scale};
  int tiles = (n + QV_ATTN_TILE - 1) / QV_ATTN_TILE;
  int jobs = tiles * heads;
  int workers = jobs < QV_ATTN_WORKERS ? jobs : QV_ATTN_WORKERS;
  dispatch_apply((size_t)workers, DISPATCH_APPLY_AUTO, ^(size_t worker) {
    float *local = scores + worker * (size_t)QV_ATTN_TILE * n;
    for (int job = (int)worker; job < jobs; job += workers) {
      int start = (job % tiles) * QV_ATTN_TILE;
      int rows = n - start < QV_ATTN_TILE ? n - start : QV_ATTN_TILE;
      attention_rows(&a, job / tiles, start, rows, local);
    }
  });
}
