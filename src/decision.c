// One bidirectional Ministral 3 read. Expand weights a tile at a time, retaining
// ModelOpt activation rounding. Accelerate accumulates products in float32.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "decision_internal.h"

enum { TILE = 512, QUERY_TILE = 128 };

static float bf16(uint16_t value) {
  uint32_t bits = (uint32_t)value << 16;
  float out;
  memcpy(&out, &bits, sizeof out);
  return out;
}

static const float fp4[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};

// Round to nearest even with finite saturation. E4M3 subnormals are multiples
// of 2^-9. E2M1 has two wider intervals above 2 and 4.
static float e4m3(float x) {
  float a = fabsf(x);
  if (a >= 448)
    return copysignf(448, x);
  if (a < 0x1p-6f)
    return nearbyintf(x * 512) * 0x1p-9f;
  // Retain three mantissa bits, including carry into the exponent.
  uint32_t bits;
  memcpy(&bits, &x, sizeof bits);
  bits += 0x7ffffu + ((bits >> 20) & 1u);
  bits &= 0xfff00000u;
  memcpy(&x, &bits, sizeof x);
  return x;
}

static float e2m1(float x) {
  float a = fabsf(x);
  float v = a <= 2 ? nearbyintf(a * 2) * .5f : a <= 4 ? nearbyintf(a) : a <= 5 ? 4 : 6;
  return copysignf(v, x);
}

static void activations(const projection *p, const float *x, float *out, int n) {
  if (!p->blocks) {
    for (int i = 0; i < n; ++i)
      out[i] = e4m3(x[i] / p->input) * p->input;
    return;
  }
  for (int i = 0; i < n; i += BLOCK) {
    float peak = 0;
    for (int j = 0; j < BLOCK; ++j)
      peak = fmaxf(peak, fabsf(x[i + j]));
    float scale = e4m3(peak / (6 * p->input)) * p->input;
    for (int j = 0; j < BLOCK; ++j)
      out[i + j] = scale ? e2m1(x[i + j] / scale) * scale : 0;
  }
}

typedef struct {
  const projection *p;
  const float *lut;
  float *w;
  int start;
} unpack_job;

static void unpack(void *ctx, size_t row) {
  const unpack_job *job = ctx;
  const projection *p = job->p;
  size_t offset = (job->start + row) * p->cols;
  float *dst = job->w + row * p->cols;
  if (!p->blocks) {
    for (int j = 0; j < p->cols; ++j)
      dst[j] = job->lut[p->weight[offset + j]] * p->scale;
    return;
  }
  for (int j = 0; j < p->cols; j += BLOCK) {
    float scale = job->lut[p->blocks[(offset + j) / BLOCK]] * p->scale;
    for (int k = 0; k < BLOCK; k += 2) {
      uint8_t b = p->weight[(offset + j + k) / 2];
      dst[j + k] = fp4[b & 15] * scale;
      dst[j + k + 1] = fp4[b >> 4] * scale;
    }
  }
}

typedef struct {
  const decision *model;
  int n;
  float *weights, *rounded, *angles, *scores;
} workspace;

static void linear(workspace *w, const projection *p, const float *x, float *out, int add) {
  activations(p, x, w->rounded, w->n * p->cols);
  for (int start = 0; start < p->rows; start += TILE) {
    int rows = p->rows - start < TILE ? p->rows - start : TILE;
    unpack_job job = {p, w->model->fp8, w->weights, start};
    dispatch_apply_f(rows, DISPATCH_APPLY_AUTO, &job, unpack);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, w->n, rows, p->cols, 1,
                w->rounded, p->cols, w->weights, p->cols, add, out + start, p->rows);
  }
}

static void norm(const float *x, const uint16_t *weight, float *out, int n) {
  for (int i = 0; i < n; ++i) {
    float sum;
    vDSP_svesq(x, 1, &sum, HIDDEN);
    float inv = 1 / sqrtf(sum / HIDDEN + 1e-5f);
    for (int j = 0; j < HIDDEN; ++j)
      out[j] = x[j] * inv * bf16(weight[j]);
    x += HIDDEN;
    out += HIDDEN;
  }
}

void decision_yarn(float *angles, int n) {
  // Both mscale terms are 1, so their ratio is 1. All supported reads
  // stay below the 16384 position threshold for additional query scaling.
  double base = log(5000000.);
  int lo = (int)floor(HEAD * log(16384 / (32 * 2 * M_PI)) / (2 * base));
  int hi = (int)ceil(HEAD * log(16384 / (2 * M_PI)) / (2 * base));
  for (int j = 0; j < HEAD / 2; ++j) {
    double ramp = fmin(1, fmax(0, (double)(j - lo) / (hi - lo)));
    double freq = exp(-2 * j * base / HEAD) * (1 - ramp + ramp / 16);
    for (int i = 0; i < n; ++i) {
      angles[i * HEAD + j] = (float)cos(i * freq);
      angles[i * HEAD + j + HEAD / 2] = (float)sin(i * freq);
    }
  }
}

static void rotate(const workspace *w, float *x, int width) {
  for (int i = 0; i < w->n; ++i) {
    const float *a = w->angles + i * HEAD;
    for (int h = 0; h < width; h += HEAD, x += HEAD)
      for (int j = 0; j < HEAD / 2; ++j) {
        float u = x[j], v = x[j + HEAD / 2];
        x[j] = u * a[j] - v * a[j + HEAD / 2];
        x[j + HEAD / 2] = v * a[j] + u * a[j + HEAD / 2];
      }
  }
}

static void attention(workspace *w, float *q, float *k, float *v, float *out, int boundary) {
  rotate(w, q, HIDDEN);
  rotate(w, k, KV);
  for (int h = 0; h < HIDDEN / HEAD; ++h) {
    int kv = h / (HIDDEN / KV) * HEAD;
    for (int i = 0; i < w->n;) {
      // In state_sees_no_questions only the state rows stop at the separator.
      int keys = i < boundary ? boundary : w->n;
      int rows = keys - i < QUERY_TILE ? keys - i : QUERY_TILE;
      int offset = i * HIDDEN + h * HEAD;
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, keys, HEAD,
                  1 / sqrtf(HEAD), q + offset, HIDDEN, k + kv, KV, 0, w->scores, keys);
      for (int r = 0; r < rows; ++r) {
        float *s = w->scores + r * keys;
        float peak, sum;
        vDSP_maxv(s, 1, &peak, keys);
        peak = -peak;
        vDSP_vsadd(s, 1, &peak, s, 1, keys);
        vvexpf(s, s, &keys);
        vDSP_sve(s, 1, &sum, keys);
        vDSP_vsdiv(s, 1, &sum, s, 1, keys);
      }
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, HEAD, keys, 1,
                  w->scores, keys, v + kv, KV, 0, out + offset, HIDDEN);
      i += rows;
    }
  }
}

int decision_forward(const decision *d, const decision_prompt *p, int isolate_state,
                     float *logits) {
  if (!p->tokens.count || p->tokens.count > DECISION_CONTEXT)
    return -1;
  int n = (int)p->tokens.count;
  size_t total = TILE * FF + (size_t)n * (3 * FF + HEAD + QUERY_TILE + 3 * HIDDEN + 2 * KV);
  float *mem = malloc(total * sizeof(float));
  if (!mem)
    return -1;
  float *rounded = mem + TILE * FF, *angles = rounded + n * FF;
  float *scores = angles + n * HEAD, *x = scores + n * QUERY_TILE;
  float *z = x + n * HIDDEN, *q = z + n * HIDDEN;
  float *k = q + n * HIDDEN, *v = k + n * KV;
  float *gate = v + n * KV, *up = gate + n * FF;
  workspace w = {d, n, mem, rounded, angles, scores};
  decision_yarn(angles, n);
  for (int i = 0; i < n; ++i) {
    const uint16_t *row = d->embedding + p->tokens.ids[i] * HIDDEN;
    for (int j = 0; j < HIDDEN; ++j)
      x[i * HIDDEN + j] = bf16(row[j]);
  }
  for (int i = 0; i < LAYERS; ++i) {
    const decision_layer *a = &d->layers[i];
    norm(x, a->pre, z, n);
    linear(&w, &a->q, z, q, 0);
    linear(&w, &a->k, z, k, 0);
    linear(&w, &a->v, z, v, 0);
    attention(&w, q, k, v, z, isolate_state ? (int)p->boundary : 0);
    linear(&w, &a->o, z, x, 1);
    norm(x, a->post, z, n);
    linear(&w, &a->gate, z, gate, 0);
    linear(&w, &a->up, z, up, 0);
    for (int j = 0; j < n * FF; ++j)
      gate[j] = gate[j] * up[j] / (1 + expf(-gate[j]));
    linear(&w, &a->down, gate, x, 1);
  }
  norm(x + (n - 1) * HIDDEN, d->norm, z, 1);
  int rc = 0;
  for (int i = 0; i < p->count; ++i) {
    const uint16_t *row = d->head + d->codes[p->kind][i] * HIDDEN;
    float dot = 0;
    for (int j = 0; j < HIDDEN; ++j)
      dot += z[j] * bf16(row[j]);
    logits[i] = dot;
    if (!isfinite(dot))
      rc = -1;
  }
  free(mem);
  return rc;
}
