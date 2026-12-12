// Native Qwen4 still-image tower. Accelerate runs the dense products on
// the host. Only one BF16 weight matrix is expanded at a time.
#define ACCELERATE_NEW_LAPACK
#include "vision_input.h"
#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { D = 1152, HEAD = 72, FF = 4304, MERGE = 4 * D, PATCH = 1536 };

typedef struct {
  const qd_checkpoint *ck;
  float *weight, *bias;
  char *error;
  size_t size;
} tower;

static int load(tower *t, int layer, const char *name, const char *suffix,
                int rows, int cols, float *dst) {
  char key[192];
  if (layer >= 0)
    snprintf(key, sizeof key, "vision_tower.blocks.%d.%s.%s", layer, name,
             suffix);
  else
    snprintf(key, sizeof key, "vision_tower.%s.%s", name, suffix);
  const qd_checkpoint *c = t->ck;
  for (uint32_t i = 0; i < qd_checkpoint_count(c); ++i) {
    const qd_tensor *q = qd_checkpoint_tensor(c, i);
    if (q->component != QD_VISION || strcmp(q->name, key))
      continue;
    if (!q->bf16 || q->rows != (uint64_t)rows ||
        q->bytes != (size_t)rows * cols * 2)
      break;
    int fd = openat(qd_checkpoint_directory(c),
                    qd_checkpoint_shard(c, q->shard), O_RDONLY);
    if (fd < 0)
      break;
    // Read into the upper half of the scratch buffer, then widen in place.
    unsigned char *raw = (unsigned char *)dst + q->bytes;
    ssize_t n = pread(fd, raw, q->bytes, (off_t)q->offset);
    close(fd);
    if (n != (ssize_t)q->bytes)
      break;
    for (int j = 0; j < rows * cols; ++j) {
      uint16_t bits;
      memcpy(&bits, raw + 2 * j, 2);
      uint32_t wide = (uint32_t)bits << 16;
      memcpy(dst + j, &wide, 4);
    }
    return 0;
  }
  snprintf(t->error, t->size, "missing or incompatible BF16 tensor %s", key);
  return -1;
}

static int linear(tower *t, int layer, const char *name, int n, int in, int out,
                  const float *x, float *y, int residual) {
  if (load(t, layer, name, "weight", out, in, t->weight) ||
      load(t, layer, name, "bias", out, 1, t->bias))
    return -1;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, out, in, 1, x, in,
              t->weight, in, residual ? 1 : 0, y, out);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < out; ++j)
      y[i * out + j] += t->bias[j];
  return 0;
}

static int norm(tower *t, int layer, const char *name, int n, const float *x,
                float *y) {
  if (load(t, layer, name, "weight", D, 1, t->weight) ||
      load(t, layer, name, "bias", D, 1, t->bias))
    return -1;
  for (int i = 0; i < n; ++i, x += D, y += D) {
    float mu, sq;
    vDSP_meanv(x, 1, &mu, D);
    for (int j = 0; j < D; ++j)
      y[j] = x[j] - mu;
    vDSP_measqv(y, 1, &sq, D);
    float inv = 1 / sqrtf(sq + 1e-6f);
    for (int j = 0; j < D; ++j)
      y[j] = y[j] * inv * t->weight[j] + t->bias[j];
  }
  return 0;
}

static void gelu(float *x, int n, float *tmp, int exact) {
  for (int i = 0; i < n; ++i)
    tmp[i] = exact ? x[i] * 0.70710678f
                   : 0.79788456f * x[i] * (1 + 0.044715f * x[i] * x[i]);
  if (exact) {
    for (int i = 0; i < n; ++i)
      tmp[i] = erff(tmp[i]);
  } else
    vvtanhf(tmp, tmp, &n);
  for (int i = 0; i < n; ++i)
    x[i] *= 0.5f * (1 + tmp[i]);
}

static void attention(float *qkv, int n, const float *angles, float *scores,
                      float *y) {
  for (int i = 0; i < n; ++i) {
    const float *a = angles + i * HEAD;
    for (int h = 0; h < 2 * D; h += HEAD) {
      float *x = qkv + i * 3 * D + h;
      for (int j = 0; j < 36; ++j) {
        float u = x[j], v = x[j + 36];
        x[j] = u * a[j] - v * a[j + 36];
        x[j + 36] = v * a[j] + u * a[j + 36];
      }
    }
  }
  for (int h = 0; h < D; h += HEAD) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, n, HEAD,
                1 / sqrtf(HEAD), qkv + h, 3 * D, qkv + D + h, 3 * D, 0, scores,
                n);
    for (int i = 0; i < n; ++i) {
      float *s = scores + i * n, max, sum;
      vDSP_maxv(s, 1, &max, n);
      for (int j = 0; j < n; ++j)
        s[j] -= max;
      vvexpf(s, s, &n);
      vDSP_sve(s, 1, &sum, n);
      float inv = 1 / sum;
      vDSP_vsmul(s, 1, &inv, s, 1, n);
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, HEAD, n, 1,
                scores, n, qkv + 2 * D + h, 3 * D, 0, y + h, D);
  }
}

// Patches in each 2x2 merger group are adjacent. The learned square
// position table uses align-corners interpolation on the unmerged grid.
static int patches(tower *t, const uint8_t *rgba, int h, int w, float *p,
                   float *x, float *angles) {
  int n = h * w;
  for (int i = 0; i < n; ++i) {
    int y = i / 4 / (w / 2) * 2 + i / 2 % 2, z = i / 4 % (w / 2) * 2 + i % 2;
    float *row = p + i * PATCH;
    for (int a = 0; a < 16; ++a)
      for (int b = 0; b < 16; ++b)
        for (int k = 0; k < 3; ++k)
          row[(16 * a + b) * 3 + k] =
              rgba[((16 * y + a) * 16 * w + 16 * z + b) * 4 + k] / 127.5f - 1;
    memcpy(row + PATCH / 2, row, PATCH / 2 * sizeof(float));
    for (int j = 0; j < 36; ++j) {
      float angle = (j < 18 ? y : z) * powf(10000, -(j % 18) / 18.f);
      angles[i * HEAD + j] = cosf(angle);
      angles[i * HEAD + j + 36] = sinf(angle);
    }
  }
  if (linear(t, -1, "patch_embed.proj", n, PATCH, D, p, x, 0) ||
      load(t, -1, "pos_embed", "weight", 2304, D, t->weight))
    return -1;
  for (int i = 0; i < n; ++i) {
    float y = (i / 4 / (w / 2) * 2 + i / 2 % 2) * 47.f / (h - 1);
    float z = (i / 4 % (w / 2) * 2 + i % 2) * 47.f / (w - 1);
    int r = (int)y, c = (int)z;
    for (int a = 0; a <= 1; ++a)
      for (int b = 0; b <= 1; ++b) {
        float scale = (a ? y - r : 1 - (y - r)) * (b ? z - c : 1 - (z - c));
        if (!scale)
          continue;
        float *pos = t->weight + ((r + a) * 48 + c + b) * D;
        for (int j = 0; j < D; ++j)
          x[i * D + j] += scale * pos[j];
      }
  }
  return 0;
}

int qv_encode(const qd_checkpoint *ck, qv_image *im, const uint8_t *rgba,
              char *error, size_t size) {
  if (!im->height || !im->width || im->height > 128 || im->width > 128 ||
      im->height * im->width > QV_GROUPS) {
    snprintf(error, size, "invalid image patch grid");
    return -1;
  }
  int n = (int)(4 * im->height * im->width);
  int rc = -1;
  tower t = {ck, malloc(MERGE * MERGE * 4), malloc(MERGE * 4), error, size};
  float *x = malloc(n * D * 4), *y = malloc(n * D * 4),
        *a = malloc(n * HEAD * 4);
  float *p = malloc(n * FF * 4), *tmp = malloc(n * FF * 4);
  im->features = malloc(n / 4 * QV_DIM * 2);
  if (!t.weight || !t.bias || !x || !y || !a || !p || !tmp || !im->features) {
    snprintf(error, size, "cannot allocate vision buffers");
    goto done;
  }
  if (patches(&t, rgba, im->height * 2, im->width * 2, p, x, a))
    goto done;
  for (int l = 0; l < 27; ++l) {
    if (norm(&t, l, "norm1", n, x, y) ||
        linear(&t, l, "attn.qkv", n, D, 3 * D, y, p, 0))
      goto done;
    attention(p, n, a, tmp, y);
    if (linear(&t, l, "attn.proj", n, D, D, y, x, 1) ||
        norm(&t, l, "norm2", n, x, y) ||
        linear(&t, l, "mlp.linear_fc1", n, D, FF, y, p, 0))
      goto done;
    gelu(p, n * FF, tmp, 0);
    if (linear(&t, l, "mlp.linear_fc2", n, FF, D, p, x, 1))
      goto done;
  }
  if (norm(&t, -1, "merger.norm", n, x, y) ||
      linear(&t, -1, "merger.linear_fc1", n / 4, MERGE, MERGE, y, p, 0))
    goto done;
  gelu(p, n * D, tmp, 1);
  if (linear(&t, -1, "merger.linear_fc2", n / 4, MERGE, QV_DIM, p, y, 0))
    goto done;
  for (int j = 0; j < n / 4 * QV_DIM; ++j) {
    uint32_t bits;
    if (!isfinite(y[j])) {
      snprintf(error, size, "nonfinite vision feature");
      goto done;
    }
    memcpy(&bits, y + j, 4);
    im->features[j] = (uint16_t)((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
  }
  rc = 0;
done:
  free(t.weight);
  free(t.bias);
  free(x);
  free(y);
  free(a);
  free(p);
  free(tmp);
  return rc;
}
