// MLX affine fitting for the offline quantizer. The engine only reads its output.
// Each input row is a group of 64 or a sequence of those groups.
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { GROUP = 64 };

static uint16_t table(float x, int half) {
  if (half) {
    _Float16 v = (_Float16)x;
    uint16_t bits;
    memcpy(&bits, &v, sizeof bits);
    return bits;
  }
  uint32_t bits;
  memcpy(&bits, &x, sizeof bits);
  return (uint16_t)((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

static float value(uint16_t bits, int half) {
  if (half) {
    _Float16 v;
    memcpy(&v, &bits, sizeof v);
    return (float)v;
  }
  uint32_t word = (uint32_t)bits << 16;
  float v;
  memcpy(&v, &word, sizeof v);
  return v;
}

static float code(float x, float inverse, float b, float top) {
  return fminf(top, fmaxf(0, rintf((x - b) * inverse)));
}

typedef struct {
  float scale, bias, error;
} Fit;

// Fit the codes to the stored coefficients, then fit the coefficients to
// those codes. Retain the best iterate, including the rounded min/max fit.
// Given codes q, solve weighted least squares on [q, 1] for the affine
// coefficients. All choices are scored *after* rounding them to the table.
static Fit refine(const float *w, const float *h, float sum, float total,
                  float top, int half, float scale, float bias, unsigned steps,
                  Fit best) {
#ifdef __clang__
#pragma clang fp reassociate(on) // vectorize the offline reductions
#endif
  for (unsigned pass = 0; pass <= steps; ++pass) {
    float s = value(table(scale, half), half), b = value(table(bias, half), half);
    if (!isfinite(s) || !isfinite(b))
      break;
    float inv = s != 0 ? 1 / s : 0;
    if (!isfinite(inv))
      inv = 0;
    float qsum = 0, qsquare = 0, cross = 0, loss = 0;
    for (int i = 0; i < GROUP; ++i) {
      float q = code(w[i], inv, b, top), d = w[i] - (s * q + b);
      float weighted = h[i] * q;
      qsum += weighted;
      qsquare += weighted * q;
      cross += weighted * w[i];
      loss += h[i] * d * d;
    }
    if (loss < best.error)
      best = (Fit){s, b, loss};
    float det = sum * qsquare - qsum * qsum;
    if (det <= 0 || pass == steps)
      break;
    scale = (sum * cross - qsum * total) / det;
    bias = (total - scale * qsum) / sum;
    if (s == value(table(scale, half), half) && b == value(table(bias, half), half))
      break;
  }
  return best;
}

static Fit group(const float *w, const float *h, float top, int half, unsigned steps) {
#ifdef __clang__
#pragma clang fp reassociate(on) // vectorize the offline reductions
#endif
  float lo = w[0], hi = w[0], sum = 0, total = 0;
  for (int i = 0; i < GROUP; ++i) {
    lo = fminf(lo, w[i]);
    hi = fmaxf(hi, w[i]);
    sum += h[i];
    total += h[i] * w[i];
  }
  float step = (hi - lo) / top;
  Fit best = refine(w, h, sum, total, top, half, step, lo, steps, (Fit){0, 0, INFINITY});
  if (steps && hi > lo) {
    // A second start can free levels from outliers. Reversing the endpoints
    // also changes the rounding grid of the bias.
    float clip = top <= 15 ? 0.92f : 0.98f;
    best = refine(w, h, sum, total, top, half, -step * clip,
                  hi - (1 - clip) * (hi - lo) * .5f, steps, best);
    // Additional starts change both the step and the origin of the grid.
    float span = hi - lo;
    static const float starts[][2] = {
        {.84f, .5f}, {.96f, .5f}, {.72f, .5f}, {1.06f, .5f},
        {.90f, .0f}, {.90f, 1.f}, {.75f, .0f}, {.75f, 1.f}
    };
    for (unsigned j = 0; j < sizeof starts / sizeof starts[0]; ++j) {
      float r = starts[j][0], a = starts[j][1];
      if (top > 15)
        r = 1 - (1 - r) * (15 / top);
      best = refine(w, h, sum, total, top, half, step * r, lo + a * (1 - r) * span, steps, best);
    }
  }
  return best;
}

// h contains one strictly positive input second moment per column.
// Pack low bits first into rows * cols * bits / 32 words, plus two
// rows * cols / GROUP tables. Return weighted squared error and, if
// requested, one FP32 reconstruction residual per weight for bias fitting.
int qf_fit(const float *weights, const float *h, unsigned rows, unsigned cols, unsigned bits,
           int half, unsigned steps, uint32_t *packed, uint16_t *scales, uint16_t *biases,
           double *error, float *residual) {
  if (!rows || !cols || (size_t)rows > SIZE_MAX / sizeof(float) / cols ||
      cols % GROUP || (bits != 4 && bits != 5 && bits != 6 && bits != 8) ||
      (half != 0 && half != 1) || steps > 32 ||
      !weights || !h || !packed || !scales || !biases || !error)
    return -1;
  for (unsigned i = 0; i < cols; ++i)
    if (!isfinite(h[i]) || h[i] <= 0)
      return -1;
  float top = (float)((1u << bits) - 1u);
  size_t per_row = cols / GROUP, groups = (size_t)rows * per_row;
  double loss = 0;
  for (size_t g = 0; g < groups; ++g) {
    const float *w = weights + g * GROUP;
    Fit fit = group(w, h + g % per_row * GROUP, top, half, steps);
    if (!isfinite(fit.error))
      return -1;
    scales[g] = table(fit.scale, half);
    biases[g] = table(fit.bias, half);
    loss += fit.error;
    float inv = fit.scale != 0 ? 1 / fit.scale : 0;
    if (!isfinite(inv))
      inv = 0;
    uint64_t word = 0;
    unsigned used = 0;
    for (int i = 0; i < GROUP; ++i) {
      float q = code(w[i], inv, fit.bias, top);
      if (residual)
        residual[g * GROUP + (size_t)i] = w[i] - (fit.scale * q + fit.bias);
      word |= (uint64_t)q << used;
      used += bits;
      if (used >= 32) {
        *packed++ = (uint32_t)word;
        word >>= 32;
        used -= 32;
      }
    }
  }
  *error = loss;
  return 0;
}

// Refine packed codes against the diagonal plus a low rank input moment.
// e = w - dequant(q), u = e P. A coordinate move of d reconstructed
// weight units changes the objective by d^2 * (h[j]+||P[j]||^2)
// - 2 d * (e[j]*h[j]+dot(u,P[j])). Update both residuals in place.
enum { RANK = 32 };

static float projected_dot(const float *u, const float *p) {
#ifdef __clang__
#pragma clang fp reassociate(on)
#endif
  float dot = 0;
  for (unsigned r = 0; r < RANK; ++r)
    dot += u[r] * p[r];
  return dot;
}

int qf_round(const float *h, const float *p, const float *diag, unsigned rows, unsigned cols,
             unsigned bits, uint32_t *packed, const uint16_t *scales, float *residual,
             float *projected) {
  if (!h || !p || !diag || !rows || !cols || cols % GROUP ||
      (size_t)rows > SIZE_MAX / sizeof(float) / cols ||
      (bits != 4 && bits != 5 && bits != 6 && bits != 8) ||
      !packed || !scales || !residual || !projected)
    return -1;
  for (unsigned j = 0; j < cols; ++j)
    if (!(h[j] > 0) || !isfinite(h[j]) || !isfinite(diag[j]) || diag[j] < h[j])
      return -1;
  unsigned top = (1u << bits) - 1u;
  for (size_t i = 0; i < rows; ++i) {
    float *e = residual + i * cols, *u = projected + i * RANK;
    uint32_t *codes = packed + i * (cols / 32) * bits;
    for (unsigned j = 0; j < cols; ++j) {
      float s = value(scales[i * (cols / GROUP) + j / GROUP], 1);
      const float *x = p + (size_t)j * RANK;
      float g = e[j] * h[j] + projected_dot(u, x);
      float step = diag[j] * s;
      if (step == 0 || 2 * fabsf(g) <= fabsf(step))
        continue;
      size_t bit = (size_t)j * bits;
      uint32_t *word = codes + bit / 32;
      unsigned shift = (unsigned)(bit % 32);
      uint32_t old = *word >> shift;
      if (shift + bits > 32)
        old |= word[1] << (32 - shift);
      old &= top;
      float next = (float)old + rintf(g / step);
      uint32_t q = (uint32_t)fminf((float)top, fmaxf(0, next));
      if (q == old)
        continue;
      float d = ((float)q - (float)old) * s;
      e[j] -= d;
      for (unsigned r = 0; r < RANK; ++r)
        u[r] -= d * x[r];
      *word ^= (q ^ old) << shift;
      if (shift + bits > 32)
        word[1] ^= (q ^ old) >> (32 - shift);
    }
  }
  return 0;
}
