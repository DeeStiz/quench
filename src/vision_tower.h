// Parts an image tower is built from, on FP32 rows: BF16 tensor loading,
// projections on Metal (MPS) or Accelerate, RMSNorm and bidirectional
// attention. Gemma 4's and LFM3's towers use them.
#ifndef QUENCH_VISION_TOWER_H
#define QUENCH_VISION_TOWER_H
#include "checkpoint.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { QV_ATTN_TILE = 128, QV_ATTN_WORKERS = 16, QV_PATCH = 1536 };

typedef struct {
  const qd_checkpoint *ck;
  const char *family; // for messages
  float *weight;      // room for the largest matrix
  float *vec;         // room for the longest vector
  void *gpu;          // vision_metal.h, or NULL for Accelerate
  char *error;
  size_t error_size;
  // Weights that aren't in ck: read gives count values of a tensor as FP32. Its
  // owner has checked the shapes. NULL without such a file.
  const void *file;
  int (*read)(const void *file, const char *name, uint64_t count, float *dst);
} qv_tower;

static inline float qv_bf16_to_f32(uint16_t bits) {
  uint32_t u = (uint32_t)bits << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

static inline uint16_t qv_f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, sizeof u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// One 16 x 16 patch of a still frame, repeated over both temporal slices, in
// [-1, 1]: channel, frame, row, column order, or with planar 0 frame, row,
// column, channel.
static inline void qv_patch_row(float *row, const uint8_t *rgba, int stride, int planar) {
  for (int a = 0; a < 16; ++a)
    for (int b = 0; b < 16; ++b)
      for (int k = 0; k < 3; ++k) {
        int i = 16 * a + b;
        int at = planar ? k * 512 + i : 3 * i + k;
        float value = rgba[(a * stride + b) * 4 + k] / 127.5f - 1;
        row[at] = row[at + (planar ? 256 : QV_PATCH / 2)] = value;
      }
}

const qd_tensor *qv_tower_find(const qd_checkpoint *ck, const char *name);
// Check a BF16 vision tensor and, with dst, read and widen it. cols and depth
// are 0 for a lower rank; depth is the product of the dimensions after two.
int qv_tower_load(qv_tower *t, const char *name, uint32_t rank, uint64_t rows, uint64_t cols,
                  uint64_t depth, float *dst);
// y[n, out] = x[n, in] w[out, in]^T.
int qv_tower_matmul(qv_tower *t, const float *x, const float *w, float *y, int n, int in, int out);
// Load a [out, in] matrix into t->weight and apply it.
int qv_tower_linear(qv_tower *t, const char *name, int n, int in, int out, const float *x,
                    float *y);
// y = x / rms(x) * w for each row; w may be NULL and y may be x.
void qv_rms_norm(const float *x, const float *w, float *y, int rows, int dim, float eps);
// Every row attends to every row. q is [n, heads * head], k and v are
// [n, kv_heads * head]; scores holds QV_ATTN_WORKERS * QV_ATTN_TILE * n.
void qv_attention(const float *q, const float *k, const float *v, int n, int head, int heads,
                  int kv_heads, float scale, float *scores, float *y);
#endif
