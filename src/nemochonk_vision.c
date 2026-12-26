// NemoChonk's Pixtral tower. The shared vision workspace runs every projection
// on MPS or Accelerate and reuses room for just one unpacked weight matrix.
#define ACCELERATE_NEW_LAPACK
#include "nemochonk_vision.h"
#include "nemochonk_vision_math.h"
#include "vision_metal.h"
#include "vision_tower.h"
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int load(qv_tower *t, const nkv_file *f, const qg_tensor *w) {
  if (!nkv_read(f, w, t->weight))
    return 0;
  snprintf(t->error, t->error_size, "cannot read NemoChonk vision tensor %s", w->name);
  return -1;
}

static int norm(qv_tower *t, const nkv_file *f, const qg_tensor *w,
                int n, const float *x, float *y) {
  if (load(t, f, w))
    return -1;
  qv_rms_norm(x, t->weight, y, n, NKV_WIDTH, f->epsilon);
  return 0;
}

static int project(qv_tower *t, const nkv_file *f, const qg_tensor *w,
                   int n, const float *x, float *y) {
  int out = (int)w->shape[w->dims - 1];
  int in = (int)w->elements / out;
  return load(t, f, w) || qv_tower_matmul(t, x, t->weight, y, n, in, out);
}

// The attention workspace is free during the FFN. Use it for one tile of
// exp(-gate) at a time, preserving both projected operands.
static void swiglu(float *gate, const float *up, int count, float *tmp, int capacity) {
  for (int i = 0; i < count; i += capacity) {
    int n = count - i < capacity ? count - i : capacity;
    vDSP_vneg(gate + i, 1, tmp, 1, (vDSP_Length)n);
    vvexpf(tmp, tmp, &n);
    for (int j = 0; j < n; ++j)
      gate[i + j] = gate[i + j] / (1.0f + tmp[j]) * up[i + j];
  }
}

int nk_vision_encode(const char *directory, qv_image *im, const uint8_t *rgba,
                     int metal, char *error, size_t size) {
  if (!im || !rgba || !im->height || !im->width || im->height > NKV_MAX_SIDE / NKV_PIXELS ||
      im->width > NKV_MAX_SIDE / NKV_PIXELS || im->height * im->width > QV_GROUPS) {
    snprintf(error, size, "invalid NemoChonk image patch grid");
    return -1;
  }
  nkv_file file;
  if (nkv_open(&file, directory, error, size))
    return -1;
  int rows = (int)im->height * NKV_MERGE, cols = (int)im->width * NKV_MERGE;
  int n = rows * cols, m = (int)(im->height * im->width), rc = -1;
  int score_count = QV_ATTN_WORKERS * QV_ATTN_TILE * n;
  size_t narrow = (size_t)n * NKV_WIDTH * sizeof(float), wide = (size_t)n * NKV_FF * sizeof(float);
  void *gpu = metal ? qv_gpu_open() : NULL;
  qv_tower t = {.family = "NemoChonk", .gpu = gpu, .error = error, .error_size = size,
                .weight = qv_alloc(gpu, file.merge->bytes)};
  float *x = qv_alloc(gpu, narrow), *y = qv_alloc(gpu, narrow);
  float *q = qv_alloc(gpu, narrow), *k = qv_alloc(gpu, narrow);
  float *a = qv_alloc(gpu, wide), *b = qv_alloc(gpu, wide);
  float *scores = malloc((size_t)score_count * sizeof(float));
  int length = rows > cols ? rows : cols;
  float *table = malloc((size_t)length * NKV_HEAD * sizeof(float));
  uint16_t *features = malloc((size_t)m * NKV_OUT * sizeof(uint16_t));
  if (!t.weight || !x || !y || !q || !k || !a || !b || !scores || !table || !features) {
    snprintf(error, size, "cannot allocate NemoChonk vision buffers");
    goto done;
  }

  nkv_angles(table, length, file.theta);
  nkv_patches(&file, rgba, rows, cols, a);
  if (project(&t, &file, file.patch, n, a, x) || norm(&t, &file, file.pre, n, x, x))
    goto done;
  for (int i = 0; i < NKV_BLOCKS; ++i) {
    const nkv_layer *l = file.layers + i;
    if (norm(&t, &file, l->ln1, n, x, y) ||
        project(&t, &file, l->q, n, y, q) || project(&t, &file, l->k, n, y, k) ||
        project(&t, &file, l->v, n, y, a))
      goto done;
    nkv_rotate(q, rows, cols, table);
    nkv_rotate(k, rows, cols, table);
    qv_attention(q, k, a, n, NKV_HEAD, NKV_HEADS, NKV_HEADS,
                 1.0f / sqrtf(NKV_HEAD), scores, y);
    if (project(&t, &file, l->o, n, y, q))
      goto done;
    vDSP_vadd(x, 1, q, 1, x, 1, (vDSP_Length)n * NKV_WIDTH);

    if (norm(&t, &file, l->ln2, n, x, y) || project(&t, &file, l->gate, n, y, a) ||
        project(&t, &file, l->up, n, y, b))
      goto done;
    swiglu(a, b, n * NKV_FF, scores, score_count);
    if (project(&t, &file, l->down, n, a, y))
      goto done;
    vDSP_vadd(x, 1, y, 1, x, 1, (vDSP_Length)n * NKV_WIDTH);
  }

  if (norm(&t, &file, file.norm, n, x, x))
    goto done;
  nkv_unfold(x, rows, cols, a);
  // Each buffer holding four 2048-wide patch rows also fits one 3072-wide row.
  if (project(&t, &file, file.merge, m, a, y) || project(&t, &file, file.first, m, y, q))
    goto done;
  for (int i = 0; i < m * NKV_OUT; ++i) {
    float z = q[i];
    q[i] = 0.5f * z * (1.0f + tanhf(0.79788456f * z * (1.0f + 0.044715f * z * z)));
  }
  if (project(&t, &file, file.second, m, q, y))
    goto done;
  for (int i = 0; i < m * NKV_OUT; ++i) {
    features[i] = qv_f32_to_bf16(y[i]);
    if (!isfinite(y[i]) || (features[i] & 0x7f80u) == 0x7f80u) {
      snprintf(error, size, "non-finite NemoChonk image embedding");
      goto done;
    }
  }
  im->features = features;
  rc = 0;
done:
  if (rc)
    free(features);
  free(table);
  free(scores);
  if (!gpu) {
    free(t.weight);
    free(x);
    free(y);
    free(q);
    free(k);
    free(a);
    free(b);
  }
  qv_gpu_close(gpu);
  nkv_close(&file);
  return rc;
}
