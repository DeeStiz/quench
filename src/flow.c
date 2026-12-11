#include "flow.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

// Match separate array operations instead of contracting them into FMAs.
#pragma STDC FP_CONTRACT OFF

int qf_times(double *grid, size_t steps, float shift) {
  if (!grid || !steps || steps == SIZE_MAX || !isfinite(shift) || shift <= 0)
    return -1;
  for (size_t i = 0; i <= steps; ++i) {
    float u = (float)((double)(steps - i) / (double)steps);
    float t = i == 0 ? 1.0f : shift * u / (1.0f + (shift - 1.0f) * u);
    if (!isfinite(t) || (i && !(grid[i - 1] > (double)t)))
      return -1;
    grid[i] = (double)t;
  }
  return 0;
}

static int cpu_update(void *ctx, void *dst, const void *state, const void *value,
                      size_t n, float h) {
  (void)ctx;
  float *y = dst;
  const float *x = state, *v = value;
  for (size_t i = 0; i < n; ++i)
    y[i] = x[i] - h * v[i];
  return 0;
}

static int cpu_mix(void *ctx, void *dst, const void *const *values,
                   const float *weights, size_t count, size_t n) {
  (void)ctx;
  float *y = dst;
  for (size_t i = 0; i < n; ++i) {
    float v = 0;
    for (size_t j = 0; j < count; ++j)
      v += weights[j] * ((const float *)values[j])[i];
    y[i] = v;
  }
  return 0;
}

// Integrate the Lagrange interpolant with two-point Gauss-Legendre quadrature.
static void weights(float *out, const double *node, size_t count, double end) {
  double middle = (node[0] + end) / 2;
  double radius = (node[0] - end) / 2 / sqrt(3.0);
  double p[] = {middle - radius, middle + radius};
  for (size_t i = 0; i < count; ++i) {
    double sum = 0;
    for (size_t k = 0; k < 2; ++k) {
      double prod = 1;
      for (size_t j = 0; j < count; ++j)
        if (j != i)
          prod *= (p[k] - node[j]) / (node[i] - node[j]);
      sum += prod;
    }
    out[i] = (float)(sum / 2);
  }
}

int qf_solve(qf_method method, const double *grid, size_t steps, size_t n,
             void *state, void *const *scratch, qf_velocity velocity,
             void *velocity_ctx, const qf_buffer_ops *ops, void *ops_ctx) {
  static const qf_buffer_ops cpu = {cpu_update, cpu_mix};
  if (!ops)
    ops = &cpu;
  if ((method != QF_EULER && method != QF_AB3) || !grid || !steps || steps == SIZE_MAX ||
      !state || !scratch || !velocity || !n || !ops->update || (method == QF_AB3 && !ops->mix))
    return -1;
  for (size_t i = 0; i < (method == QF_AB3 ? 5u : 1u); ++i) {
    if (!scratch[i] || scratch[i] == state)
      return -1;
    for (size_t j = 0; j < i; ++j)
      if (scratch[j] == scratch[i])
        return -1;
  }
  if (!isfinite(grid[0]))
    return -1;
  for (size_t i = 0; i < steps; ++i)
    if (!isfinite(grid[i + 1]) || !(grid[i] > grid[i + 1]))
      return -1;

  for (size_t i = 0; i < steps; ++i) {
    double t = grid[i], h = t - grid[i + 1];
    void *current = scratch[method == QF_AB3 ? i % 3 : 0];
    int rc = velocity(velocity_ctx, current, state, t, i, false);
    if (rc)
      return rc;
    const void *value = current;
    if (method == QF_AB3) {
      if (!i) {
        rc = ops->update(ops_ctx, scratch[3], state, current, n, (float)(h / 2));
        if (!rc)
          rc = velocity(velocity_ctx, scratch[4], scratch[3], t - h / 2, i, true);
      } else {
        size_t count = i == 1 ? 2 : 3;
        double node[3];
        const void *history[3];
        float mix[3];
        for (size_t j = 0; j < count; ++j) {
          node[j] = grid[i - j];
          history[j] = scratch[(i - j) % 3];
        }
        weights(mix, node, count, grid[i + 1]);
        rc = ops->mix(ops_ctx, scratch[4], history, mix, count, n);
      }
      if (rc)
        return rc;
      value = scratch[4];
    }
    rc = ops->update(ops_ctx, state, state, value, n, (float)h);
    if (rc)
      return rc;
  }
  return 0;
}

bool qf_guidance_active(size_t step, size_t steps, double start, double end, float scale) {
  if (!steps || step >= steps || scale == 1)
    return false;
  double progress = (double)step / (double)steps;
  return start <= progress && progress < end;
}

void qf_cfg(float *out, const float *cond, const float *uncond, const float *valid,
            size_t positions, size_t channels, float scale) {
  for (size_t i = 0; i < positions; ++i)
    for (size_t j = 0; j < channels; ++j) {
      size_t k = i * channels + j;
      out[k] = (uncond[k] + scale * (cond[k] - uncond[k])) * (valid ? valid[i] : 1);
    }
}

void qf_apg(float *out, float *next, const float *cond, const float *uncond,
            const float *previous, const float *valid, size_t positions,
            size_t channels, float momentum, float eta, float threshold, float scale) {
  for (size_t j = 0; j < channels; ++j) {
    float dsq = 0, csq = 0;
    for (size_t i = 0; i < positions; ++i) {
      size_t k = i * channels + j;
      float m = valid ? valid[i] : 1;
      float d = ((cond[k] - uncond[k]) + momentum * (previous ? previous[k] : 0)) * m;
      float c = cond[k] * m;
      out[k] = d;
      if (next)
        next[k] = d;
      dsq += d * d;
      csq += c * c;
    }
    float cn = fmaxf(sqrtf(csq), 1e-12f);
    float factor = threshold > 0 ? fminf(1, threshold / fmaxf(sqrtf(dsq), 1e-12f)) : 1;
    float dot = 0;
    for (size_t i = 0; i < positions; ++i) {
      size_t k = i * channels + j;
      float unit = (cond[k] * (valid ? valid[i] : 1)) / cn;
      out[k] *= factor;
      dot += out[k] * unit;
    }
    for (size_t i = 0; i < positions; ++i) {
      size_t k = i * channels + j;
      float m = valid ? valid[i] : 1;
      float parallel = dot * ((cond[k] * m) / cn);
      out[k] = (cond[k] + (scale - 1) * ((out[k] - parallel) + eta * parallel)) * m;
    }
  }
}

static double uniform(uint64_t *state) {
  uint64_t x = (*state += UINT64_C(0x9e3779b97f4a7c15));
  x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
  // Use 52 bits and midpoints to avoid both endpoints exactly.
  return ((double)((x ^ (x >> 31)) >> 12) + 0.5) * 0x1p-52;
}

void qf_noise_normal(float *out, size_t n, uint64_t seed) {
  for (size_t i = 0; i < n;) {
    double radius = sqrt(-2 * log(uniform(&seed)));
    double phase = 0x1.921fb54442d18p+2 * uniform(&seed);
    out[i++] = (float)(radius * cos(phase));
    if (i < n)
      out[i++] = (float)(radius * sin(phase));
  }
}

int qf_noise_read(const char *path, float *out, size_t n) {
  static_assert(sizeof(float) == sizeof(uint32_t));
  if (!path || (!out && n))
    return -1;
  FILE *f = fopen(path, "rb");
  if (!f)
    return -1;
  int result = -1;
  for (size_t i = 0; i < n; ++i) {
    uint8_t b[4];
    if (fread(b, 1, sizeof b, f) != sizeof b)
      goto done;
    uint32_t bits = (uint32_t)b[0] | (uint32_t)b[1] << 8 |
                    (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    memcpy(out + i, &bits, sizeof bits);
    if (!isfinite(out[i]))
      goto done;
  }
  if (fgetc(f) == EOF && !ferror(f))
    result = 0;
done:
  fclose(f);
  return result;
}
