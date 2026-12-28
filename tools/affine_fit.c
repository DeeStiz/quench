// MLX affine fitting for the offline quantizer. The engine only reads its output.
// Supports group sizes 32, 64, 128, widths 3/4/5/6/8, ActOrder GPTQ, full-Hessian
// CDQuant coordinate descent with joint F16 (scale, bias) refit, and 4-bit LUT4.
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { GROUP = 64, MAX_THREADS = 8 };

static unsigned pick_threads(unsigned count, size_t work) {
  if (count < 16 || work < 65536)
    return 1;
  return count < MAX_THREADS ? count : MAX_THREADS;
}

static int valid_group(unsigned g) { return g == 32 || g == 64 || g == 128; }
static int valid_bits_ex(unsigned b) { return b == 3 || b == 4 || b == 5 || b == 6 || b == 8; }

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

static uint32_t unpack_code(const uint32_t *codes, size_t j, unsigned bits, uint32_t top) {
  size_t bit = j * bits;
  const uint32_t *word = codes + bit / 32;
  unsigned shift = (unsigned)(bit % 32);
  uint32_t q = *word >> shift;
  if (shift + bits > 32)
    q |= word[1] << (32 - shift);
  return q & top;
}

static void pack_row_codes(const uint32_t *q_row, unsigned cols, unsigned bits, uint32_t *dst) {
  uint64_t word = 0;
  unsigned used = 0;
  for (unsigned j = 0; j < cols; ++j) {
    word |= (uint64_t)q_row[j] << used;
    used += bits;
    if (used >= 32) {
      *dst++ = (uint32_t)word;
      word >>= 32;
      used -= 32;
    }
  }
}

typedef struct {
  float scale, bias, error;
} Fit;

// Fit the codes to the stored coefficients, then fit the coefficients to
// those codes. Retain the best iterate, including the rounded min/max fit.
// Given codes q, solve weighted least squares on [q, 1] for the affine
// coefficients. All choices are scored *after* rounding them to the table.
static Fit refine(const float *w, const float *h, unsigned grp, float sum, float total,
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
    for (unsigned i = 0; i < grp; ++i) {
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

static Fit group_fit(const float *w, const float *h, unsigned grp, float top, int half,
                     unsigned steps) {
#ifdef __clang__
#pragma clang fp reassociate(on) // vectorize the offline reductions
#endif
  float lo = w[0], hi = w[0], sum = 0, total = 0;
  for (unsigned i = 0; i < grp; ++i) {
    lo = fminf(lo, w[i]);
    hi = fmaxf(hi, w[i]);
    sum += h[i];
    total += h[i] * w[i];
  }
  float step = (hi - lo) / top;
  Fit best = refine(w, h, grp, sum, total, top, half, step, lo, steps, (Fit){0, 0, INFINITY});
  if (steps && hi > lo) {
    // A second start can free levels from outliers. Reversing the endpoints
    // also changes the rounding grid of the bias.
    float clip = top <= 7 ? 0.88f : top <= 15 ? 0.92f : 0.98f;
    best = refine(w, h, grp, sum, total, top, half, -step * clip,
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
      best = refine(w, h, grp, sum, total, top, half, step * r, lo + a * (1 - r) * span,
                    steps, best);
    }
  }
  return best;
}

typedef struct {
  const float *weights, *h;
  unsigned r0, r1, cols, grp, bits;
  int half;
  unsigned steps;
  uint32_t *packed;
  uint16_t *scales, *biases;
  float *residual;
  double loss;
  int failed;
} FitExTask;

static void *fit_ex_worker(void *arg) {
  FitExTask *t = (FitExTask *)arg;
  float top = (float)((1u << t->bits) - 1u);
  size_t per_row = t->cols / t->grp;
  size_t words_per_row = (size_t)(t->cols / 32) * t->bits;
  double loss = 0;
  for (size_t r = t->r0; r < t->r1; ++r) {
    uint32_t *dst = t->packed + r * words_per_row;
    for (size_t gp = 0; gp < per_row; ++gp) {
      size_t g = r * per_row + gp;
      const float *w = t->weights + g * t->grp;
      Fit fit = group_fit(w, t->h + gp * t->grp, t->grp, top, t->half, t->steps);
      if (!isfinite(fit.error)) {
        t->failed = 1;
        return NULL;
      }
      t->scales[g] = table(fit.scale, t->half);
      t->biases[g] = table(fit.bias, t->half);
      loss += fit.error;
      float inv = fit.scale != 0 ? 1 / fit.scale : 0;
      if (!isfinite(inv))
        inv = 0;
      uint64_t word = 0;
      unsigned used = 0;
      for (unsigned i = 0; i < t->grp; ++i) {
        float q = code(w[i], inv, fit.bias, top);
        if (t->residual)
          t->residual[g * t->grp + (size_t)i] = w[i] - (fit.scale * q + fit.bias);
        word |= (uint64_t)q << used;
        used += t->bits;
        if (used >= 32) {
          *dst++ = (uint32_t)word;
          word >>= 32;
          used -= 32;
        }
      }
    }
  }
  t->loss = loss;
  return NULL;
}

// Generalized affine fitter supporting group in {32, 64, 128} and bits in {3, 4, 5, 6, 8}.
int qf_fit_ex(const float *weights, const float *h, unsigned rows, unsigned cols, unsigned grp,
              unsigned bits, int half, unsigned steps, uint32_t *packed, uint16_t *scales,
              uint16_t *biases, double *error, float *residual) {
  if (!rows || !cols || (size_t)rows > SIZE_MAX / sizeof(float) / cols ||
      !valid_group(grp) || cols % grp || !valid_bits_ex(bits) ||
      (half != 0 && half != 1) || steps > 32 ||
      !weights || !h || !packed || !scales || !biases || !error)
    return -1;
  for (unsigned i = 0; i < cols; ++i)
    if (!isfinite(h[i]) || h[i] <= 0)
      return -1;
  unsigned nth = pick_threads(rows, (size_t)rows * cols);
  FitExTask tasks[MAX_THREADS];
  pthread_t tids[MAX_THREADS];
  for (unsigned ti = 0; ti < nth; ++ti) {
    unsigned r0 = (unsigned)((size_t)rows * ti / nth);
    unsigned r1 = (unsigned)((size_t)rows * (ti + 1) / nth);
    tasks[ti] = (FitExTask){weights, h, r0, r1, cols, grp, bits, half, steps,
                            packed, scales, biases, residual, 0.0, 0};
  }
  if (nth == 1) {
    fit_ex_worker(&tasks[0]);
  } else {
    for (unsigned ti = 1; ti < nth; ++ti)
      pthread_create(&tids[ti], NULL, fit_ex_worker, &tasks[ti]);
    fit_ex_worker(&tasks[0]);
    for (unsigned ti = 1; ti < nth; ++ti)
      pthread_join(tids[ti], NULL);
  }
  double loss = 0;
  for (unsigned ti = 0; ti < nth; ++ti) {
    if (tasks[ti].failed)
      return -1;
    loss += tasks[ti].loss;
  }
  *error = loss;
  return 0;
}

// Backwards-compatible group-64 entrypoint (bits in {4, 5, 6, 8}).
int qf_fit(const float *weights, const float *h, unsigned rows, unsigned cols, unsigned bits,
           int half, unsigned steps, uint32_t *packed, uint16_t *scales, uint16_t *biases,
           double *error, float *residual) {
  if (bits == 3)
    return -1;
  return qf_fit_ex(weights, h, rows, cols, GROUP, bits, half, steps, packed, scales, biases,
                   error, residual);
}

static int valid_perm(const uint32_t *perm, unsigned cols) {
  uint8_t *seen = calloc(cols, 1);
  if (!seen)
    return 0;
  int ok = 1;
  for (unsigned j = 0; j < cols; ++j) {
    if (perm[j] >= cols || seen[perm[j]]) {
      ok = 0;
      break;
    }
    seen[perm[j]] = 1;
  }
  free(seen);
  return ok;
}

typedef struct {
  const float *weights;
  const uint32_t *perm;
  const float *inv_chol;
  unsigned r0, r1, cols, grp, bits;
  int half;
  uint32_t *packed;
  const uint16_t *scales, *biases;
  float *residual;
  int failed;
} GptqTask;

static void *gptq_worker(void *arg) {
  GptqTask *t = (GptqTask *)arg;
  enum { TILE = 64 };
  unsigned cols = t->cols, grp = t->grp, bits = t->bits;
  int half = t->half;
  size_t per_row = cols / grp;
  size_t words_per_row = (size_t)(cols / 32) * bits;
  float top = (float)((1u << bits) - 1u);
  float *w_tile = malloc((size_t)TILE * cols * sizeof(float));
  uint32_t *q_tile = malloc((size_t)TILE * cols * sizeof(uint32_t));
  float *scale_col = malloc((size_t)TILE * cols * sizeof(float));
  float *bias_col = malloc((size_t)TILE * cols * sizeof(float));
  float *inv_scale_col = malloc((size_t)TILE * cols * sizeof(float));
  if (!w_tile || !q_tile || !scale_col || !bias_col || !inv_scale_col) {
    free(w_tile);
    free(q_tile);
    free(scale_col);
    free(bias_col);
    free(inv_scale_col);
    t->failed = 1;
    return NULL;
  }
  for (unsigned r0 = t->r0; r0 < t->r1; r0 += TILE) {
    unsigned nr = t->r1 - r0 < TILE ? t->r1 - r0 : TILE;
    for (unsigned r = 0; r < nr; ++r) {
      const float *src = t->weights + (size_t)(r0 + r) * cols;
      const uint16_t *sr = t->scales + (size_t)(r0 + r) * per_row;
      const uint16_t *br = t->biases + (size_t)(r0 + r) * per_row;
      float *wp = w_tile + (size_t)r * cols;
      float *sc = scale_col + (size_t)r * cols;
      float *bc = bias_col + (size_t)r * cols;
      float *ic = inv_scale_col + (size_t)r * cols;
      for (unsigned j = 0; j < cols; ++j) {
        unsigned col = t->perm[j];
        unsigned g = col / grp;
        float s = value(sr[g], half), b = value(br[g], half);
        float inv = s != 0 ? 1.0f / s : 0.0f;
        if (!isfinite(inv))
          inv = 0.0f;
        wp[j] = src[col];
        sc[j] = s;
        bc[j] = b;
        ic[j] = inv;
      }
    }
    for (unsigned j = 0; j < cols; ++j) {
      unsigned col = t->perm[j];
      const float *u = t->inv_chol + (size_t)j * cols;
      float inv_d = 1.0f / u[j];
      for (unsigned r = 0; r < nr; ++r) {
        float *wp = w_tile + (size_t)r * cols;
        float s = scale_col[(size_t)r * cols + j];
        float b = bias_col[(size_t)r * cols + j];
        float inv = inv_scale_col[(size_t)r * cols + j];
        float qf = code(wp[j], inv, b, top);
        q_tile[(size_t)r * cols + col] = (uint32_t)qf;
        float err = (wp[j] - (s * qf + b)) * inv_d;
        if (err != 0.0f) {
#ifdef __clang__
#pragma clang fp reassociate(on)
#endif
          for (unsigned m = j + 1; m < cols; ++m)
            wp[m] -= err * u[m];
        }
      }
    }
    for (unsigned r = 0; r < nr; ++r) {
      size_t row = r0 + r;
      const uint32_t *qr = q_tile + (size_t)r * cols;
      pack_row_codes(qr, cols, bits, t->packed + row * words_per_row);
      if (t->residual) {
        const float *src = t->weights + row * cols;
        const uint16_t *sr = t->scales + row * per_row;
        const uint16_t *br = t->biases + row * per_row;
        float *er = t->residual + row * cols;
        for (unsigned col = 0; col < cols; ++col) {
          unsigned g = col / grp;
          float recon = value(sr[g], half) * (float)qr[col] + value(br[g], half);
          er[col] = src[col] - recon;
        }
      }
    }
  }
  free(w_tile);
  free(q_tile);
  free(scale_col);
  free(bias_col);
  free(inv_scale_col);
  return NULL;
}

// ActOrder GPTQ using the upper-triangular Cholesky factor U of H_perm^{-1}
// (U^T U = H_perm^{-1}), tiled across B=64 output rows to keep U in cache.
// Scales and biases remain in the original column groups (zero runtime cost).
int qf_gptq(const float *weights, const uint32_t *perm, const float *inv_chol,
            unsigned rows, unsigned cols, unsigned grp, unsigned bits, int half,
            uint32_t *packed, const uint16_t *scales, const uint16_t *biases,
            float *residual) {
  if (!weights || !perm || !inv_chol || !packed || !scales || !biases ||
      !rows || !cols || (size_t)rows > SIZE_MAX / sizeof(float) / cols ||
      !valid_group(grp) || cols % grp || !valid_bits_ex(bits) || (half != 0 && half != 1))
    return -1;
  if (!valid_perm(perm, cols))
    return -1;
  for (unsigned j = 0; j < cols; ++j) {
    float d = inv_chol[(size_t)j * cols + j];
    if (!isfinite(d) || d <= 0)
      return -1;
  }
  unsigned nth = pick_threads(rows, (size_t)rows * cols);
  GptqTask tasks[MAX_THREADS];
  pthread_t tids[MAX_THREADS];
  for (unsigned ti = 0; ti < nth; ++ti) {
    unsigned r0 = (unsigned)((size_t)rows * ti / nth);
    unsigned r1 = (unsigned)((size_t)rows * (ti + 1) / nth);
    tasks[ti] = (GptqTask){weights, perm, inv_chol, r0, r1, cols, grp, bits, half,
                           packed, scales, biases, residual, 0};
  }
  if (nth == 1) {
    gptq_worker(&tasks[0]);
  } else {
    for (unsigned ti = 1; ti < nth; ++ti)
      pthread_create(&tids[ti], NULL, gptq_worker, &tasks[ti]);
    gptq_worker(&tasks[0]);
    for (unsigned ti = 1; ti < nth; ++ti)
      pthread_join(tids[ti], NULL);
  }
  for (unsigned ti = 0; ti < nth; ++ti)
    if (tasks[ti].failed)
      return -1;
  return 0;
}

static void axpy_add(float *dst, const float *src, float a, unsigned n) {
#ifdef __clang__
#pragma clang fp reassociate(on)
#endif
  for (unsigned m = 0; m < n; ++m)
    dst[m] += a * src[m];
}

static void axpy_sub(float *dst, const float *src, float a, unsigned n) {
#ifdef __clang__
#pragma clang fp reassociate(on)
#endif
  for (unsigned m = 0; m < n; ++m)
    dst[m] -= a * src[m];
}

static float dot_f32(const float *a, const float *b, unsigned n) {
#ifdef __clang__
#pragma clang fp reassociate(on)
#endif
  float acc = 0.0f;
  for (unsigned m = 0; m < n; ++m)
    acc += a[m] * b[m];
  return acc;
}

typedef struct {
  const float *weights, *hessian, *grad_init;
  const uint32_t *perm;
  const double *h_row_sum, *h_blk_sum;
  unsigned r0, r1, cols, grp, bits;
  int half;
  unsigned sweeps;
  int refit_tables;
  uint32_t *packed;
  uint16_t *scales, *biases;
  float *residual;
  int failed;
} CdTask;

static void *cd_hessian_worker(void *arg) {
  CdTask *t = (CdTask *)arg;
  unsigned cols = t->cols, grp = t->grp, bits = t->bits;
  int half = t->half;
  size_t per_row = cols / grp;
  size_t words_per_row = (size_t)(cols / 32) * bits;
  uint32_t top = (1u << bits) - 1u;
  float *e = malloc((size_t)cols * sizeof(float));
  float *grad = malloc((size_t)cols * sizeof(float));
  uint32_t *q_row = malloc((size_t)cols * sizeof(uint32_t));
  if (!e || !grad || !q_row) {
    free(e);
    free(grad);
    free(q_row);
    t->failed = 1;
    return NULL;
  }
  for (size_t row = t->r0; row < t->r1; ++row) {
    const float *w = t->weights + row * cols;
    uint32_t *codes = t->packed + row * words_per_row;
    uint16_t *sr = t->scales + row * per_row;
    uint16_t *br = t->biases + row * per_row;
    for (unsigned col = 0; col < cols; ++col) {
      uint32_t q = unpack_code(codes, col, bits, top);
      q_row[col] = q;
      unsigned g = col / grp;
      e[col] = w[col] - (value(sr[g], half) * (float)q + value(br[g], half));
    }
    for (unsigned sweep = 0; sweep < t->sweeps; ++sweep) {
      if (sweep == 0 && t->grad_init) {
        memcpy(grad, t->grad_init + row * cols, (size_t)cols * sizeof(float));
      } else {
        // Exact grad = e @ H at the start of each sweep to prevent FP32 drift.
        memset(grad, 0, (size_t)cols * sizeof(float));
        for (unsigned k = 0; k < cols; ++k) {
          if (e[k] != 0.0f)
            axpy_add(grad, t->hessian + (size_t)k * cols, e[k], cols);
        }
      }
      // Coordinate descent over integer codes in ActOrder.
      for (unsigned idx = 0; idx < cols; ++idx) {
        unsigned j = t->perm[idx];
        unsigned g = j / grp;
        float s = value(sr[g], half);
        float h_jj = t->hessian[(size_t)j * cols + j];
        float denom = h_jj * s;
        if (denom == 0.0f)
          continue;
        float dq = rintf(grad[j] / denom);
        if (dq == 0.0f)
          continue;
        uint32_t old = q_row[j];
        float next = (float)old + dq;
        uint32_t q = (uint32_t)fminf((float)top, fmaxf(0.0f, next));
        if (q == old)
          continue;
        float d = ((float)q - (float)old) * s;
        // Exact Delta(e^T H e) = d^2 h_jj - 2 d grad[j].
        if (d * (d * h_jj - 2.0f * grad[j]) >= 0.0f)
          continue;
        q_row[j] = q;
        e[j] -= d;
        axpy_sub(grad, t->hessian + (size_t)j * cols, d, cols);
      }
      if (!t->refit_tables)
        continue;
      // Joint 2x2 F16/BF16 (scale, bias) refit per group using exact H_gg and full grad.
      float qf[128];
      for (unsigned g = 0; g < per_row; ++g) {
        unsigned g0 = g * grp;
        double a00 = 0, a01 = 0, r0 = 0, r1 = 0;
        double a11 = t->h_blk_sum[g];
        const double *hrs = t->h_row_sum + g0;
        for (unsigned a = 0; a < grp; ++a)
          qf[a] = (float)q_row[g0 + a];
        for (unsigned a = 0; a < grp; ++a) {
          double qa = (double)qf[a];
          r0 += qa * (double)grad[g0 + a];
          r1 += (double)grad[g0 + a];
          a01 += qa * hrs[a];
          a00 += qa * (double)dot_f32(t->hessian + (size_t)(g0 + a) * cols + g0, qf, grp);
        }
        float s_old = value(sr[g], half), b_old = value(br[g], half);
        uint16_t best_s = sr[g], best_b = br[g];
        double best_delta = 0.0;
        // Candidate 1: joint 2x2 solve.
        double det = a00 * a11 - a01 * a01;
        if (det > 1e-18 * a00 * a11 && a11 > 0.0) {
          double ds = (a11 * r0 - a01 * r1) / det;
          double db = (a00 * r1 - a01 * r0) / det;
          uint16_t cs = table((float)((double)s_old + ds), half);
          uint16_t cb = table((float)((double)b_old + db), half);
          float sv = value(cs, half), bv = value(cb, half);
          if (isfinite(sv) && isfinite(bv)) {
            double dsq = (double)sv - (double)s_old;
            double dbq = (double)bv - (double)b_old;
            double delta = dsq * dsq * a00 + 2.0 * dsq * dbq * a01 + dbq * dbq * a11 -
                           2.0 * (dsq * r0 + dbq * r1);
            if (delta < best_delta) {
              best_delta = delta;
              best_s = cs;
              best_b = cb;
            }
          }
        }
        // Candidate 2: bias-only shift (safe when F16 scale rounding is coarse).
        if (a11 > 0.0) {
          uint16_t cb = table((float)((double)b_old + r1 / a11), half);
          float bv = value(cb, half);
          if (isfinite(bv)) {
            double dbq = (double)bv - (double)b_old;
            double delta = dbq * dbq * a11 - 2.0 * dbq * r1;
            if (delta < best_delta) {
              best_delta = delta;
              best_s = sr[g];
              best_b = cb;
            }
          }
        }
        if (best_delta < 0.0) {
          float dsq = value(best_s, half) - s_old;
          float dbq = value(best_b, half) - b_old;
          sr[g] = best_s;
          br[g] = best_b;
          for (unsigned a = 0; a < grp; ++a) {
            float d = dsq * qf[a] + dbq;
            if (d == 0.0f)
              continue;
            e[g0 + a] -= d;
            axpy_sub(grad, t->hessian + (size_t)(g0 + a) * cols, d, cols);
          }
        }
      }
    }
    pack_row_codes(q_row, cols, bits, codes);
    if (t->residual)
      memcpy(t->residual + row * cols, e, (size_t)cols * sizeof(float));
  }
  free(e);
  free(grad);
  free(q_row);
  return NULL;
}

// Full-Hessian ActOrder CDQuant coordinate descent + optional joint 2x2 F16/BF16
// (scale, bias) refit per group. Accepts optional precomputed grad_init = E @ H
// (for sweep 0) so callers can offload the dense matmul to BLAS.
int qf_cd_hessian_grad(const float *weights, const float *hessian, const uint32_t *perm,
                       const float *grad_init, unsigned rows, unsigned cols, unsigned grp,
                       unsigned bits, int half, unsigned sweeps, int refit_tables,
                       uint32_t *packed, uint16_t *scales, uint16_t *biases, float *residual) {
  if (!weights || !hessian || !perm || !packed || !scales || !biases ||
      !rows || !cols || (size_t)rows > SIZE_MAX / sizeof(float) / cols ||
      !valid_group(grp) || cols % grp || !valid_bits_ex(bits) || (half != 0 && half != 1) ||
      sweeps > 32)
    return -1;
  if (!valid_perm(perm, cols))
    return -1;
  for (unsigned j = 0; j < cols; ++j) {
    float d = hessian[(size_t)j * cols + j];
    if (!isfinite(d) || d <= 0)
      return -1;
  }
  size_t per_row = cols / grp;
  double *h_row_sum = NULL, *h_blk_sum = NULL;
  if (refit_tables) {
    h_row_sum = malloc((size_t)cols * sizeof(double));
    h_blk_sum = malloc(per_row * sizeof(double));
    if (!h_row_sum || !h_blk_sum) {
      free(h_row_sum);
      free(h_blk_sum);
      return -1;
    }
    for (unsigned g = 0; g < per_row; ++g) {
      unsigned g0 = g * grp;
      double blk = 0.0;
      for (unsigned a = 0; a < grp; ++a) {
        const float *ha = hessian + (size_t)(g0 + a) * cols + g0;
        double rs = 0.0;
        for (unsigned b = 0; b < grp; ++b)
          rs += (double)ha[b];
        h_row_sum[g0 + a] = rs;
        blk += rs;
      }
      h_blk_sum[g] = blk;
    }
  }
  unsigned nth = pick_threads(rows, (size_t)rows * cols);
  CdTask tasks[MAX_THREADS];
  pthread_t tids[MAX_THREADS];
  for (unsigned ti = 0; ti < nth; ++ti) {
    unsigned r0 = (unsigned)((size_t)rows * ti / nth);
    unsigned r1 = (unsigned)((size_t)rows * (ti + 1) / nth);
    tasks[ti] = (CdTask){weights, hessian, grad_init, perm, h_row_sum, h_blk_sum,
                         r0, r1, cols, grp, bits, half, sweeps, refit_tables,
                         packed, scales, biases, residual, 0};
  }
  if (nth == 1) {
    cd_hessian_worker(&tasks[0]);
  } else {
    for (unsigned ti = 1; ti < nth; ++ti)
      pthread_create(&tids[ti], NULL, cd_hessian_worker, &tasks[ti]);
    cd_hessian_worker(&tasks[0]);
    for (unsigned ti = 1; ti < nth; ++ti)
      pthread_join(tids[ti], NULL);
  }
  free(h_row_sum);
  free(h_blk_sum);
  for (unsigned ti = 0; ti < nth; ++ti)
    if (tasks[ti].failed)
      return -1;
  return 0;
}

int qf_cd_hessian(const float *weights, const float *hessian, const uint32_t *perm,
                  unsigned rows, unsigned cols, unsigned grp, unsigned bits, int half,
                  unsigned sweeps, int refit_tables, uint32_t *packed, uint16_t *scales,
                  uint16_t *biases, float *residual) {
  return qf_cd_hessian_grad(weights, hessian, perm, NULL, rows, cols, grp, bits, half,
                            sweeps, refit_tables, packed, scales, biases, residual);
}

// ---- Non-uniform 4-bit LUT4 fitting ----------------------------------------
// Fit a shared 16-entry sorted F16/BF16 codebook in [0, 1] and per-group
// affine (scale, bias) so w_hat = scale * lut[q] + bias.
static unsigned lut4_code(float x, float inv, float b, const float *mid) {
  float t = (x - b) * inv;
  // Binary search across 15 sorted midpoints.
  unsigned lo = 0, hi = 15;
  while (lo < hi) {
    unsigned m = (lo + hi) >> 1;
    if (t > mid[m])
      lo = m + 1;
    else
      hi = m;
  }
  return lo;
}

static void lut4_midpoints(const float *lut, float *mid) {
  for (unsigned k = 0; k < 15; ++k)
    mid[k] = 0.5f * (lut[k] + lut[k + 1]);
}

static Fit lut4_refine_group(const float *w, const float *h, unsigned grp, const float *lut,
                             const float *mid, int half, float scale, float bias, unsigned steps,
                             Fit best) {
  float sum = 0, total = 0;
  for (unsigned i = 0; i < grp; ++i) {
    sum += h[i];
    total += h[i] * w[i];
  }
  for (unsigned pass = 0; pass <= steps; ++pass) {
    float s = value(table(scale, half), half), b = value(table(bias, half), half);
    if (!isfinite(s) || !isfinite(b))
      break;
    float inv = s != 0 ? 1.0f / s : 0.0f;
    if (!isfinite(inv))
      inv = 0.0f;
    float lsum = 0, lsq = 0, cross = 0, loss = 0;
    for (unsigned i = 0; i < grp; ++i) {
      unsigned q = lut4_code(w[i], inv, b, mid);
      float lv = lut[q], d = w[i] - (s * lv + b);
      float wl = h[i] * lv;
      lsum += wl;
      lsq += wl * lv;
      cross += wl * w[i];
      loss += h[i] * d * d;
    }
    if (loss < best.error)
      best = (Fit){s, b, loss};
    float det = sum * lsq - lsum * lsum;
    if (det <= 0 || pass == steps)
      break;
    scale = (sum * cross - lsum * total) / det;
    bias = (total - scale * lsum) / sum;
    if (s == value(table(scale, half), half) && b == value(table(bias, half), half))
      break;
  }
  return best;
}

static void sort_floats16(float *a) {
  for (unsigned i = 1; i < 16; ++i) {
    float v = a[i];
    unsigned j = i;
    while (j > 0 && a[j - 1] > v) {
      a[j] = a[j - 1];
      --j;
    }
    a[j] = v;
  }
}

int qf_fit_lut4(const float *weights, const float *h, unsigned rows, unsigned cols, unsigned grp,
                int half, unsigned steps, uint32_t *packed, uint16_t *scales, uint16_t *biases,
                uint16_t *lut_out, double *error, float *residual) {
  if (!weights || !h || !packed || !scales || !biases || !lut_out || !error ||
      !rows || !cols || (size_t)rows > SIZE_MAX / sizeof(float) / cols ||
      !valid_group(grp) || cols % grp || (half != 0 && half != 1) || steps > 32)
    return -1;
  for (unsigned i = 0; i < cols; ++i)
    if (!isfinite(h[i]) || h[i] <= 0)
      return -1;
  // Normal-quantile (NF4-like) and uniform initializations in [0, 1].
  static const float k_init[2][16] = {
      {0.0f, 0.1518f, 0.2374f, 0.3025f, 0.3578f, 0.4080f, 0.4550f, 0.5000f,
       0.5450f, 0.5920f, 0.6422f, 0.6975f, 0.7626f, 0.8482f, 0.9241f, 1.0f},
      {0.0f / 15, 1.0f / 15, 2.0f / 15, 3.0f / 15, 4.0f / 15, 5.0f / 15, 6.0f / 15, 7.0f / 15,
       8.0f / 15, 9.0f / 15, 10.0f / 15, 11.0f / 15, 12.0f / 15, 13.0f / 15, 14.0f / 15, 1.0f},
  };
  size_t per_row = cols / grp, groups = (size_t)rows * per_row;
  uint16_t *cand_s = malloc(groups * sizeof(uint16_t));
  uint16_t *cand_b = malloc(groups * sizeof(uint16_t));
  if (!cand_s || !cand_b) {
    free(cand_s);
    free(cand_b);
    return -1;
  }
  double best_total = INFINITY;
  uint16_t best_lut[16];
  unsigned outer = steps ? (steps < 6 ? steps : 6) : 1;
  unsigned inner = steps ? (steps < 4 ? steps : 4) : 0;

  for (unsigned init = 0; init < 2; ++init) {
    float lut[16], mid[15];
    uint16_t lut_bits[16];
    for (unsigned k = 0; k < 16; ++k) {
      lut_bits[k] = table(k_init[init][k], half);
      lut[k] = value(lut_bits[k], half);
    }
    double total_loss = INFINITY;
    for (unsigned it = 0; it < outer; ++it) {
      lut4_midpoints(lut, mid);
      double num[16] = {0}, den[16] = {0};
      total_loss = 0;
      for (size_t g = 0; g < groups; ++g) {
        const float *w = weights + g * grp;
        const float *hg = h + (g % per_row) * grp;
        float lo = w[0], hi = w[0];
        for (unsigned i = 1; i < grp; ++i) {
          lo = fminf(lo, w[i]);
          hi = fmaxf(hi, w[i]);
        }
        float s0 = it == 0 ? (hi - lo) : value(cand_s[g], half);
        float b0 = it == 0 ? lo : value(cand_b[g], half);
        Fit fit = lut4_refine_group(w, hg, grp, lut, mid, half, s0, b0, inner,
                                    (Fit){0, 0, INFINITY});
        if (it == 0 && inner && hi > lo) {
          float span = hi - lo;
          static const float starts[][2] = {
              {.84f, .5f}, {.96f, .5f}, {.72f, .5f}, {.58f, .5f},
              {.90f, .0f}, {.90f, 1.f}, {.75f, .0f}, {.75f, 1.f},
          };
          fit = lut4_refine_group(w, hg, grp, lut, mid, half, -span * 0.92f,
                                  hi - 0.04f * span, inner, fit);
          for (unsigned j = 0; j < sizeof starts / sizeof starts[0]; ++j) {
            float r = starts[j][0], a = starts[j][1];
            fit = lut4_refine_group(w, hg, grp, lut, mid, half, span * r,
                                    lo + a * (1.0f - r) * span, inner, fit);
          }
        }
        cand_s[g] = table(fit.scale, half);
        cand_b[g] = table(fit.bias, half);
        total_loss += fit.error;
        if (it + 1 < outer && fit.scale != 0.0f) {
          float inv = 1.0f / fit.scale;
          if (isfinite(inv)) {
            for (unsigned i = 0; i < grp; ++i) {
              unsigned q = lut4_code(w[i], inv, fit.bias, mid);
              double hs = (double)hg[i] * (double)fit.scale;
              num[q] += hs * ((double)w[i] - (double)fit.bias);
              den[q] += hs * (double)fit.scale;
            }
          }
        }
      }
      if (total_loss < best_total) {
        best_total = total_loss;
        memcpy(best_lut, lut_bits, sizeof best_lut);
        memcpy(scales, cand_s, groups * sizeof(uint16_t));
        memcpy(biases, cand_b, groups * sizeof(uint16_t));
      }
      if (it + 1 < outer) {
        float next_lut[16];
        for (unsigned k = 0; k < 16; ++k)
          next_lut[k] = den[k] > 0.0 ? (float)(num[k] / den[k]) : lut[k];
        sort_floats16(next_lut);
        float span = next_lut[15] - next_lut[0];
        if (span > 1e-6f && isfinite(span)) {
          float lo = next_lut[0];
          for (unsigned k = 0; k < 16; ++k) {
            float v = (next_lut[k] - lo) / span;
            lut_bits[k] = table(v, half);
            lut[k] = value(lut_bits[k], half);
          }
          // Keep group (scale, bias) consistent with the re-normalized codebook.
          for (size_t g = 0; g < groups; ++g) {
            float sg = value(cand_s[g], half), bg = value(cand_b[g], half);
            cand_s[g] = table(sg * span, half);
            cand_b[g] = table(bg + sg * lo, half);
          }
        }
      }
    }
  }
  free(cand_s);
  free(cand_b);
  if (!isfinite(best_total))
    return -1;
  float lut[16], mid[15];
  for (unsigned k = 0; k < 16; ++k) {
    lut_out[k] = best_lut[k];
    lut[k] = value(best_lut[k], half);
  }
  lut4_midpoints(lut, mid);
  double final_loss = 0;
  for (size_t g = 0; g < groups; ++g) {
    const float *w = weights + g * grp;
    const float *hg = h + (g % per_row) * grp;
    float s = value(scales[g], half), b = value(biases[g], half);
    float inv = s != 0 ? 1.0f / s : 0.0f;
    if (!isfinite(inv))
      inv = 0.0f;
    uint64_t word = 0;
    unsigned used = 0;
    for (unsigned i = 0; i < grp; ++i) {
      unsigned q = lut4_code(w[i], inv, b, mid);
      float d = w[i] - (s * lut[q] + b);
      final_loss += (double)hg[i] * (double)d * (double)d;
      if (residual)
        residual[g * grp + (size_t)i] = d;
      word |= (uint64_t)q << used;
      used += 4;
      if (used >= 32) {
        *packed++ = (uint32_t)word;
        word >>= 32;
        used -= 32;
      }
    }
  }
  *error = final_loss;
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
