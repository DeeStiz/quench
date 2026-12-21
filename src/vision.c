// Qwen image tower and merger. Metal and Accelerate share FP32 storage.
#define ACCELERATE_NEW_LAPACK
#include "vision_input.h"
#include "vision_metal.h"
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { PATCH = 1536 };

typedef struct {
  const qd_checkpoint *ck;
  float *weight, *bias;
  char *error;
  size_t size;
  const qv_connector *cfg;
  void *gpu;
} tower;

// Raw BF16 values start halfway through the destination. Read each group
// before the widening writes catch up with the source at the end.
static void widen(float *dst, int count) {
  const unsigned char *raw = (const unsigned char *)dst + 2 * count;
  int j = 0;
  for (; j + 8 <= count; j += 8) {
    uint16_t src[8];
    uint32_t wide[8];
    memcpy(src, raw + 2 * j, sizeof src);
    for (int i = 0; i < 8; ++i)
      wide[i] = (uint32_t)src[i] << 16;
    memcpy(dst + j, wide, sizeof wide);
  }
  for (; j < count; ++j) {
    uint16_t bits;
    memcpy(&bits, raw + 2 * j, 2);
    uint32_t wide = (uint32_t)bits << 16;
    memcpy(dst + j, &wide, 4);
  }
}

static int load(tower *t, int layer, const char *name, const char *suffix,
                int rows, int cols, float *dst) {
  const char *prefix = t->cfg->hf_visual ? "model.visual" : "vision_tower";
  char key[192];
  if (layer >= 0)
    snprintf(key, sizeof key, "%s.blocks.%d.%s.%s", prefix, layer, name,
             suffix);
  else
    snprintf(key, sizeof key, "%s.%s.%s", prefix, name, suffix);
  const qd_checkpoint *c = t->ck;
  for (uint32_t i = 0; i < qd_checkpoint_count(c); ++i) {
    const qd_tensor *q = qd_checkpoint_tensor(c, i);
    if (q->component != QD_VISION || strcmp(q->name, key))
      continue;
    if (q->dtype != QD_TYPE_BF16 || q->rows != (uint64_t)rows ||
        q->bytes != (size_t)rows * cols * 2)
      break;
    if (!dst)
      return 0; // header-only probe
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
    widen(dst, rows * cols);
    return 0;
  }
  snprintf(t->error, t->size, "missing or incompatible BF16 tensor %s", key);
  return -1;
}

int qv_qwen_weights(const qv_connector *c, const qd_checkpoint *ck) {
  char error[192];
  tower t = {.ck = ck, .cfg = c, .error = error, .size = sizeof error};
  int d = c->width, f = c->ff;
#define PAIR(l, name, out, in)                                                 \
  (load(&t, l, name, "weight", out, in, NULL) ||                               \
   load(&t, l, name, "bias", out, 1, NULL))
  if (PAIR(-1, "patch_embed.proj", d, PATCH) ||
      load(&t, -1, "pos_embed", "weight", 2304, d, NULL) ||
      PAIR(-1, "merger.norm", d, 1) ||
      PAIR(-1, "merger.linear_fc1", 4 * d, 4 * d) ||
      PAIR(-1, "merger.linear_fc2", c->out, 4 * d))
    return 0;
  for (int i = 0; i < c->depth; ++i)
    if (PAIR(i, "norm1", d, 1) || PAIR(i, "attn.qkv", 3 * d, d) ||
        PAIR(i, "attn.proj", d, d) || PAIR(i, "norm2", d, 1) ||
        PAIR(i, "mlp.linear_fc1", f, d) || PAIR(i, "mlp.linear_fc2", d, f))
      return 0;
#undef PAIR
  return 1;
}

static int linear(tower *t, int layer, const char *name, int n, int in, int out,
                  const float *x, float *y, int residual) {
  if (load(t, layer, name, "weight", out, in, t->weight) ||
      load(t, layer, name, "bias", out, 1, t->bias))
    return -1;
  if (t->gpu) {
    if (qv_gpu_linear(t->gpu, x, t->weight, y, n, in, out, residual)) {
      snprintf(t->error, t->size, "Metal vision projection failed");
      return -1;
    }
  } else
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, out, in, 1, x, in,
                t->weight, in, residual ? 1 : 0, y, out);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < out; ++j)
      y[i * out + j] += t->bias[j];
  return 0;
}

static int norm(tower *t, int layer, const char *name, int n, const float *x,
                float *y) {
  const int D = t->cfg->width;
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

static void gelu_part(float *x, int n, float *tmp, int exact) {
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

static void gelu(float *x, int n, float *tmp, int exact) {
  const int tile = 16384;
  dispatch_apply((n + tile - 1) / tile, DISPATCH_APPLY_AUTO, ^(size_t index) {
    int start = (int)index * tile;
    int count = n - start < tile ? n - start : tile;
    gelu_part(x + start, count, tmp + start, exact);
  });
}

// Split only the query rows. Every row still sees the full keys and values
// for its head, in the same order as a single call over the whole grid.
static void attention_rows(const qv_connector *cfg, const float *qkv, int n,
                           int h, int start, int rows, float *scores, float *y) {
  const int D = cfg->width, HEAD = cfg->head;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, n, HEAD,
              1 / sqrtf(HEAD), qkv + start * 3 * D + h, 3 * D, qkv + D + h,
              3 * D, 0, scores, n);
  for (int i = 0; i < rows; ++i) {
    float *s = scores + i * n, max, sum;
    vDSP_maxv(s, 1, &max, n);
    for (int j = 0; j < n; ++j)
      s[j] -= max;
    vvexpf(s, s, &n);
    vDSP_sve(s, 1, &sum, n);
    float inv = 1 / sum;
    vDSP_vsmul(s, 1, &inv, s, 1, n);
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, HEAD, n, 1,
              scores, n, qkv + 2 * D + h, 3 * D, 0, y + start * D + h, D);
}

enum { ATTN_TILE = 128, ATTN_WORKERS = 16 };

static void attention(const qv_connector *cfg, float *qkv, int n,
                      const float *angles, float *scores, float *y) {
  const int D = cfg->width, HEAD = cfg->head, half = HEAD / 2;
  for (int i = 0; i < n; ++i) {
    const float *a = angles + i * HEAD;
    for (int h = 0; h < 2 * D; h += HEAD) {
      float *x = qkv + i * 3 * D + h;
      for (int j = 0; j < half; ++j) {
        float u = x[j], v = x[j + half];
        x[j] = u * a[j] - v * a[j + half];
        x[j + half] = v * a[j] + u * a[j + half];
      }
    }
  }
  // Give each worker a disjoint slice of the temporary GELU workspace.
  int tiles = (n + ATTN_TILE - 1) / ATTN_TILE;
  int jobs = tiles * (D / HEAD);
  int workers = jobs < ATTN_WORKERS ? jobs : ATTN_WORKERS;
  dispatch_apply(workers, DISPATCH_APPLY_AUTO, ^(size_t worker) {
    float *local = scores + worker * ATTN_TILE * n;
    for (int job = (int)worker; job < jobs; job += workers) {
      int h = job / tiles * HEAD, start = (job % tiles) * ATTN_TILE;
      int rows = n - start < ATTN_TILE ? n - start : ATTN_TILE;
      attention_rows(cfg, qkv, n, h, start, rows, local, y);
    }
  });
}

// Duplicate the still frame across both temporal slices. Transformers
// Conv3d weights use C,T,H,W, while MLX uses T,H,W,C.
static void patch_row(float *row, const uint8_t *rgba, int stride, int hf) {
  for (int a = 0; a < 16; ++a)
    for (int b = 0; b < 16; ++b)
      for (int k = 0; k < 3; ++k) {
        int i = 16 * a + b;
        int at = hf ? k * 512 + i : 3 * i + k;
        float value = rgba[(a * stride + b) * 4 + k] / 127.5f - 1;
        row[at] = row[at + (hf ? 256 : PATCH / 2)] = value;
      }
}

// Patches in each 2x2 merger group are adjacent. The learned square
// position table uses align-corners interpolation on the unmerged grid.
static int patches(tower *t, const uint8_t *rgba, int h, int w, float *p,
                   float *x, float *angles) {
  const int D = t->cfg->width, HEAD = t->cfg->head, half = HEAD / 2,
            quarter = half / 2;
  int n = h * w;
  for (int i = 0; i < n; ++i) {
    int y = i / 4 / (w / 2) * 2 + i / 2 % 2, z = i / 4 % (w / 2) * 2 + i % 2;
    patch_row(p + i * PATCH, rgba + (16 * y * 16 * w + 16 * z) * 4,
              16 * w, t->cfg->hf_visual);
    for (int j = 0; j < half; ++j) {
      float angle =
          (j < quarter ? y : z) * powf(10000, -(j % quarter) / (float)quarter);
      angles[i * HEAD + j] = cosf(angle);
      angles[i * HEAD + j + half] = sinf(angle);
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

int qv_qwen_encode(const qv_connector *cfg, const qd_checkpoint *ck,
                   qv_image *im, const uint8_t *rgba, int metal, char *error,
                   size_t size) {
  if (!im->height || !im->width || im->height > 128 || im->width > 128 ||
      im->height * im->width > QV_GROUPS) {
    snprintf(error, size, "invalid image patch grid");
    return -1;
  }
  const int D = cfg->width, HEAD = cfg->head, FF = cfg->ff, MERGE = 4 * D;
  const int WMAX = cfg->out > MERGE ? cfg->out : MERGE;
  int n = (int)(4 * im->height * im->width);
  int rc = -1;
  void *gpu = metal ? qv_gpu_open() : NULL;
  tower t = {
      ck, qv_alloc(gpu, (size_t)WMAX * MERGE * 4), malloc((size_t)WMAX * 4),
      error, size, cfg, gpu};
  float *x = qv_alloc(gpu, (size_t)n * D * 4),
        *y = qv_alloc(gpu, (size_t)(n / 4) * WMAX * 4),
        *a = malloc(n * HEAD * 4);
  int scratch = ATTN_TILE * ATTN_WORKERS;
  float *p = qv_alloc(gpu, n * FF * 4);
  float *tmp = malloc((size_t)n * (FF > scratch ? FF : scratch) * sizeof *tmp);
  im->features = malloc(n / 4 * cfg->out * 2);
  if (!t.weight || !t.bias || !x || !y || !a || !p || !tmp || !im->features) {
    snprintf(error, size, "cannot allocate vision buffers");
    goto done;
  }
  if (patches(&t, rgba, im->height * 2, im->width * 2, p, x, a))
    goto done;
  for (int l = 0; l < cfg->depth; ++l) {
    if (norm(&t, l, "norm1", n, x, y) ||
        linear(&t, l, "attn.qkv", n, D, 3 * D, y, p, 0))
      goto done;
    attention(cfg, p, n, a, tmp, y);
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
  if (linear(&t, -1, "merger.linear_fc2", n / 4, MERGE, cfg->out, p, y, 0))
    goto done;
  for (int j = 0; j < n / 4 * cfg->out; ++j) {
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
  if (gpu)
    qv_gpu_close(gpu);
  else {
    free(t.weight);
    free(x);
    free(y);
    free(p);
  }
  free(t.bias);

  free(a);
  free(tmp);
  return rc;
}
