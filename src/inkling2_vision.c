// Inkling-2's image encoder: 23 blocks of full attention over 20-pixel patches with a
// class row, a rotary embedding over both axes, and a projector that joins 2 x 2
// patches into the language model's width. See docs/runtime.md.
#include "inkling2_vision.h"
#include "vision_metal.h"
#include "vision_tower.h"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { D = I2V_WIDTH, HEAD = I2V_WIDTH / I2V_HEADS, PAIRS = HEAD / 2, FREQS = PAIRS / 2 };

typedef struct {
  const i2v_file *file;
  qv_tower t;
  int layer;
} encoder;

static int load(encoder *e, i2v_part part, float *dst) {
  if (!i2v_read(e->file, part < I2V_TOP ? -1 : e->layer, part, dst))
    return 0;
  snprintf(e->t.error, e->t.error_size, "cannot read the image encoder of Inkling-2");
  return -1;
}

// y = x W^T, plus the bias where the part has one after it.
static int project(encoder *e, i2v_part part, int bias, int n, const float *x, float *y) {
  uint32_t rows, columns;
  i2v_shape(e->file, part, &rows, &columns);
  if (load(e, part, e->t.weight) ||
      qv_tower_matmul(&e->t, x, e->t.weight, y, n, (int)columns, (int)rows))
    return -1;
  if (!bias)
    return 0;
  if (load(e, part + 1, e->t.vec))
    return -1;
  for (int i = 0; i < n; ++i)
    vDSP_vadd(y + (size_t)i * rows, 1, e->t.vec, 1, y + (size_t)i * rows, 1, rows);
  return 0;
}

static int norm(encoder *e, i2v_part part, int n, const float *x, float *y) {
  float *w = e->t.vec, *b = w + D;
  if (load(e, part, w) || load(e, part + 1, b))
    return -1;
  for (int i = 0; i < n; ++i, x += D, y += D) {
    float mean, square;
    vDSP_meanv(x, 1, &mean, D);
    mean = -mean;
    vDSP_vsadd(x, 1, &mean, y, 1, D);
    vDSP_measqv(y, 1, &square, D);
    float scale = 1.0f / sqrtf(square + 1e-5f);
    for (int j = 0; j < D; ++j)
      y[j] = y[j] * scale * w[j] + b[j];
  }
  return 0;
}

// x += update * scale
static int add_scaled(encoder *e, i2v_part scale, int n, const float *update, float *x) {
  if (load(e, scale, e->t.vec))
    return -1;
  for (int i = 0; i < n; ++i, x += D, update += D)
    vDSP_vma(update, 1, e->t.vec, 1, x, 1, x, 1, D);
  return 0;
}

static void gelu(float *x, size_t count) {
  enum { TILE = 16384 };
  dispatch_apply((count + TILE - 1) / TILE, DISPATCH_APPLY_AUTO, ^(size_t tile) {
    size_t end = (tile + 1) * TILE < count ? (tile + 1) * TILE : count;
    for (size_t i = tile * TILE; i < end; ++i)
      x[i] *= 0.5f * (1.0f + erff(x[i] * 0.70710678f));
  });
}

// Row i of the sequence is patch (y, x). The four of a token come after each other.
static void place(int i, int columns, int *y, int *x) {
  *y = i / 4 / columns * 2 + i / 2 % 2;
  *x = i / 4 % columns * 2 + i % 2;
}

// Where a row or column of the patches falls in the 32 learned ones, by its centre.
static float sample(int at, int size, int *low, int *high) {
  float where = ((float)at + 0.5f) * (float)I2V_GRID / (float)size - 0.5f;
  where = where > 0 ? where : 0;
  *low = (int)where < I2V_GRID - 1 ? (int)where : I2V_GRID - 1;
  *high = *low < I2V_GRID - 1 ? *low + 1 : *low;
  return where - (float)*low;
}

// Pixels as RGBA; alpha 0 marks the padding on the right and at the bottom. x gets the
// class row and the patches, by way of y: MPS writes to the start of a buffer.
static int embed(encoder *e, const uint8_t *rgba, int rows, int columns, float *values, float *y,
                 float *x) {
  const int patches = rows * columns * 4;
  const size_t stride = (size_t)columns * I2V_PIXELS * 4;
  for (int i = 0; i < patches; ++i) {
    int py, px;
    place(i, columns, &py, &px);
    float *v = values + (size_t)i * I2V_VALUES;
    for (int r = 0; r < I2V_PATCH; ++r) {
      const uint8_t *in = rgba + (size_t)(py * I2V_PATCH + r) * stride + (size_t)px * I2V_PATCH * 4;
      for (int c = 0; c < I2V_PATCH; ++c, in += 4)
        for (int k = 0; k < 3; ++k) // the padding has the value -1 before scaling
          *v++ = (in[3] ? (float)in[k] : -1.0f) / 127.5f - 1.0f;
    }
  }
  if (project(e, I2V_PATCHES, 0, patches, values, y) || load(e, I2V_POSITIONS, e->t.weight))
    return -1;
  for (int i = 0; i < patches; ++i) {
    int py, px, y0, y1, x0, x1;
    place(i, columns, &py, &px);
    float fy = sample(py, rows * 2, &y0, &y1), fx = sample(px, columns * 2, &x0, &x1);
    const float *grid = e->t.weight;
    const float *a = grid + (y0 * I2V_GRID + x0) * D, *b = grid + (y0 * I2V_GRID + x1) * D;
    const float *c = grid + (y1 * I2V_GRID + x0) * D, *d = grid + (y1 * I2V_GRID + x1) * D;
    const float *patch = y + (size_t)i * D;
    float *row = x + (size_t)(i + 1) * D;
    for (int j = 0; j < D; ++j)
      row[j] = patch[j] + (1 - fy) * ((1 - fx) * a[j] + fx * b[j]) +
               fy * ((1 - fx) * c[j] + fx * d[j]);
  }
  float *extra = e->t.vec;
  if (load(e, I2V_CLASS, x) || load(e, I2V_CLASS_POSITION, extra))
    return -1;
  vDSP_vadd(x, 1, extra, 1, x, 1, D);
  return 0;
}

// Cosines and sines [n, PAIRS] each. The class row is at 0 and the patches start at 1.
static void angles(float *table, int n, int columns) {
  for (int i = 0; i < n; ++i) {
    int y = -1, x = -1;
    if (i)
      place(i - 1, columns, &y, &x);
    for (int j = 0; j < PAIRS; ++j) {
      float at = (float)((j < FREQS ? x : y) + 1);
      float angle = at * powf(10000.0f, -(float)(j % FREQS) / (float)FREQS);
      table[i * HEAD + j] = cosf(angle);
      table[i * HEAD + PAIRS + j] = sinf(angle);
    }
  }
}

static void rotate(float *q, int n, const float *table) {
  for (int i = 0; i < n; ++i) {
    const float *c = table + (size_t)i * HEAD, *s = c + PAIRS;
    for (int h = 0; h < I2V_HEADS; ++h, q += HEAD)
      for (int j = 0; j < PAIRS; ++j) {
        float a = q[2 * j], b = q[2 * j + 1];
        q[2 * j] = a * c[j] - b * s[j];
        q[2 * j + 1] = b * c[j] + a * s[j];
      }
  }
}

int i2v_encode(const char *directory, const qd_checkpoint *ck, uint32_t out, qv_image *im,
               const uint8_t *rgba, int metal, char *error, size_t size) {
  if (!im->height || !im->width || im->height > 128 || im->width > 128 ||
      im->height * im->width > QV_GROUPS) {
    snprintf(error, size, "invalid image patch grid");
    return -1;
  }
  i2v_file file;
  if (ck ? i2v_from_checkpoint(&file, ck, out) : i2v_open(&file, directory, error, size)) {
    if (!error[0])
      snprintf(error, size, "no image encoder in %s", directory);
    return -1;
  }
  const int columns = (int)im->width, tokens = (int)im->height * columns, n = 4 * tokens + 1;
  const int widest = file.out > 4 * D ? (int)file.out : 4 * D;
  const size_t narrow = (size_t)n * D * sizeof(float);
  // Room for the patches' values, the hidden rows of the MLP and the projector's.
  const size_t wide = (size_t)n * I2V_FF * sizeof(float);
  void *gpu = metal ? qv_gpu_open() : NULL;
  encoder e = {.file = &file,
               .t = {.family = "Inkling-2", .gpu = gpu, .error = error, .error_size = size,
                     .weight = qv_alloc(gpu, (size_t)I2V_FF * (size_t)widest * sizeof(float)),
                     .vec = malloc((size_t)(widest > 2 * D ? widest : 2 * D) * sizeof(float))}};
  float *x = qv_alloc(gpu, narrow), *y = qv_alloc(gpu, narrow), *q = qv_alloc(gpu, narrow);
  float *k = qv_alloc(gpu, narrow), *v = qv_alloc(gpu, narrow), *f = qv_alloc(gpu, wide);
  float *rows = qv_alloc(gpu, (size_t)tokens * (size_t)widest * sizeof(float));
  float *table = malloc((size_t)n * HEAD * sizeof(float));
  float *scores = malloc((size_t)QV_ATTN_WORKERS * QV_ATTN_TILE * (size_t)n * sizeof(float));
  uint16_t *features = malloc((size_t)tokens * file.out * sizeof *features);
  int rc = -1;
  if (!e.t.weight || !e.t.vec || !x || !y || !q || !k || !v || !f || !rows || !table || !scores ||
      !features) {
    snprintf(error, size, "cannot allocate vision buffers");
    goto done;
  }
  angles(table, n, columns);
  if (embed(&e, rgba, (int)im->height, columns, f, y, x) || norm(&e, I2V_PRE, n, x, x))
    goto done;
  for (e.layer = 0; e.layer < I2V_BLOCKS; ++e.layer) {
    if (norm(&e, I2V_NORM1, n, x, y) || project(&e, I2V_Q, 1, n, y, q) ||
        project(&e, I2V_K, 1, n, y, k) || project(&e, I2V_V, 1, n, y, v))
      goto done;
    rotate(q, n, table);
    rotate(k, n, table);
    qv_attention(q, k, v, n, HEAD, I2V_HEADS, I2V_HEADS, 0.125f, scores, y); // 64^-0.5
    if (project(&e, I2V_O, 1, n, y, q) || add_scaled(&e, I2V_SCALE1, n, q, x) ||
        norm(&e, I2V_NORM2, n, x, y) || project(&e, I2V_FC1, 1, n, y, f))
      goto done;
    gelu(f, (size_t)n * I2V_FF);
    if (project(&e, I2V_FC2, 1, n, f, y) || add_scaled(&e, I2V_SCALE2, n, y, x))
      goto done;
  }
  memcpy(y, x + D, (size_t)tokens * 4 * D * sizeof(float));
  if (project(&e, I2V_PROJ_IN, 0, tokens, y, f))
    goto done;
  gelu(f, (size_t)tokens * I2V_FF);
  if (project(&e, I2V_PROJ_OUT, 0, tokens, f, rows))
    goto done;
  for (size_t i = 0; i < (size_t)tokens * file.out; ++i) {
    features[i] = qv_f32_to_bf16(rows[i]);
    if ((features[i] & 0x7f80u) == 0x7f80u) {
      snprintf(error, size, "nonfinite vision feature");
      goto done;
    }
  }
  im->features = features;
  rc = 0;
done:
  if (rc)
    free(features);
  free(e.t.vec);
  free(table);
  free(scores);
  if (!gpu) {
    free(e.t.weight);
    free(x), free(y), free(q), free(k), free(v), free(f), free(rows);
  }
  qv_gpu_close(gpu);
  i2v_close(&file);
  return rc;
}
