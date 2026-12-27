#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "../tools/affine_fit.c"

enum { R = 20, K = 192, G = R * K / 64 };

enum { N = 47, COLS = 448, ROUND_GROUPS = N * COLS / GROUP };

static void project(const float *e, const float *p, float *u) {
  for (size_t i = 0; i < N; ++i) {
    for (size_t r = 0; r < RANK; ++r) {
      float dot = 0;
      for (size_t k = 0; k < COLS; ++k)
        dot += e[i * COLS + k] * p[k * RANK + r];
      u[i * RANK + r] = dot;
    }
  }
}

static double objective(const float *h, const float *e, const float *u) {
  double loss = 0;
  for (size_t j = 0; j < N * COLS; ++j)
    loss += h[j % COLS] * e[j] * e[j];
  for (size_t r = 0; r < N * RANK; ++r)
    loss += u[r] * u[r];
  return loss;
}

static void check_rounding(void) {
  float w[N * COLS], e[N * COLS], h[COLS], p[COLS * RANK], u[N * RANK], v[N * RANK], diag[COLS];
  uint16_t scales[ROUND_GROUPS], biases[ROUND_GROUPS];
  uint32_t codes[N * COLS / 4 + 1];
  for (int i = 0; i < N * COLS; ++i)
    w[i] = (i < COLS ? 0 : .03f * sinf((float)i * .872f) + .017f * cosf((float)i * .1332f));
  for (int k = 0; k < COLS; ++k) {
    diag[k] = h[k] = .01f + .07f * (float)(k % 13);
    for (int r = 0; r < RANK; ++r) {
      float x = .1f * sinf((float)k * (float)(r + 1) * .013f + (float)r);
      p[k * RANK + r] = x;
      diag[k] += x * x;
    }
  }
  for (unsigned b = 4; b <= 8; ++b) {
    if (b == 7)
      continue;
    double err;
    codes[N * COLS * b / 32] = 0x4CADDEEEu;
    assert(!qf_fit(w, h, N, COLS, b, 1, 8, codes, scales, biases, &err, e));
    project(e, p, u);
    for (int pass = 0; pass < 2; ++pass) {
      double before = objective(h, e, u);
      assert(!qf_round(h, p, diag, N, COLS, b, codes, scales, e, u));
      assert(codes[N * COLS * b / 32] == 0x4CADDEEEu);
      project(e, p, v);
      assert(objective(h, e, v) < before);
      for (size_t j = 0; j < N * RANK; ++j)
        assert(fabsf(v[j] - u[j]) < 1e-6f);
      for (size_t j = 0; j < N * COLS; ++j) {
        unsigned code = 0;
        for (unsigned r = 0; r < b; ++r) {
          size_t bit = j * b + r;
          code |= ((codes[bit / 32] >> (bit % 32)) & 1u) << r;
        }
        float y = (float)code * value(scales[j / 64], 1) + value(biases[j / 64], 1);
        assert(fabsf(w[j] - y - e[j]) < 1e-7f);
      }
    }
  }
  assert(qf_round(h, p, diag, N, COLS, 7, codes, scales, e, u));
}

int main(void) {
  check_rounding();
  float w[R * K], h[K], residual[R * K + 1];
  uint32_t packed[R * K / 4 + 1];
  uint16_t s[G + 1], b[G + 1];
  double loss;
  for (int i = 0; i < R * K; ++i) {
    w[i] = i < 64 ? .125f : i < 128 ? 0 : i < K ? -1 :
        .03f * sinf((float)i * .4312f) + .052f * cosf((float)i * .391f);
    if (i >= K && i % 151 == 0)
      w[i] *= 12;
  }
  for (int i = 0; i < K; ++i)
    h[i] = i % 21 == 0 ? 33.375f : (float)(i & 7) * .034f + .1f;
  unsigned widths[] = {4, 5, 6, 8};
  for (int i = 0; i < 4; ++i) {
    unsigned bits = widths[i];
    for (int half = 0; half <= 1; ++half) {
      double bound = HUGE_VAL;
      for (unsigned step = 0; step <= 8; ++step) {
        unsigned count = R * K * bits / 32;
        packed[count] = 0xBADF00Du;
        b[G] = s[G] = 0xDEED;
        residual[R * K] = 42;
        assert(!qf_fit(w, h, R, K, bits, half, step, packed, s, b, &loss, residual));
        assert(packed[count] == 0xBADF00Du && b[G] == 0xDEED && s[G] == 0xDEED);
        assert(loss <= bound && residual[R * K] == 42);
        bound = loss;
        double recomputed = 0;
        for (unsigned j = 0; j < R * K; ++j) {
          unsigned code = 0;
          for (unsigned r = 0; r < bits; ++r) {
            unsigned bit = j * bits + r;
            code |= ((packed[bit / 32] >> (bit % 32)) & 1u) << r;
          }
          float y = (float)code * value(s[j / GROUP], half) + value(b[j / GROUP], half);
          assert(isfinite(y));
          if (j < K)
            assert(y == w[j]);
          assert(residual[j] == w[j] - y);
          double d = y - w[j];
          recomputed += h[j % K] * d * d;
        }
        assert(fabs(loss - recomputed) < 2e-5 * recomputed);
      }
    }
  }
  assert(qf_fit(w, h, R, K, 3, 0, 1, packed, s, b, &loss, residual));
  assert(qf_fit(w, h, R, K - 1, 4, 0, 1, packed, s, b, &loss, residual));
  assert(qf_fit(w, h, R, K, 4, 0, 33, packed, s, b, &loss, residual));
  assert(qf_fit(w, h, R, K, 4, -1, 2, packed, s, b, &loss, residual));
  h[0] = -1;
  assert(qf_fit(w, h, R, K, 4, 0, 1, packed, s, b, &loss, residual));
  h[0] = 1;
  w[2] = INFINITY;
  assert(qf_fit(w, h, R, K, 4, 0, 1, packed, s, b, &loss, residual));
  w[2] = NAN;
  assert(qf_fit(w, h, R, K, 4, 0, 1, packed, s, b, &loss, residual));
  puts("affine fit: all widths, both tables, projected rounding, residuals and guards passed");
}
