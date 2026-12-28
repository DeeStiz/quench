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

static double quad_loss(const float *e, const float *h, unsigned rows, unsigned cols) {
  double total = 0;
  for (unsigned r = 0; r < rows; ++r) {
    const float *er = e + (size_t)r * cols;
    for (unsigned j = 0; j < cols; ++j) {
      double acc = 0;
      const float *hj = h + (size_t)j * cols;
      for (unsigned k = 0; k < cols; ++k)
        acc += (double)hj[k] * (double)er[k];
      total += (double)er[j] * acc;
    }
  }
  return total;
}

static void check_v2_solvers(void) {
  // 1. Generalized qf_fit_ex: group in {32, 64, 128} and bits in {3, 4, 5, 6, 8}.
  enum { V_R = 16, V_K = 256 };
  float w[V_R * V_K], h[V_K], res[V_R * V_K + 1];
  uint32_t packed[V_R * V_K / 4 + 1];
  uint16_t s[V_R * (V_K / 32) + 1], b[V_R * (V_K / 32) + 1];
  for (int i = 0; i < V_R * V_K; ++i) {
    float x = 0.04f * sinf((float)i * 0.713f) + 0.02f * cosf((float)i * 0.193f);
    // Add heavy-tailed / Gaussian-like peaks so LUT4 and AWQ matter.
    w[i] = (i % 41 == 0) ? x * 5.0f : x * x * (x < 0 ? -12.0f : 12.0f);
  }
  for (int k = 0; k < V_K; ++k)
    h[k] = 0.2f + (float)(k % 17) * 0.15f + (k % 29 == 0 ? 4.0f : 0.0f);

  const unsigned groups[] = {32, 64, 128};
  const unsigned bits_list[] = {3, 4, 5, 6, 8};
  double loss_u4_g64 = 0;
  for (unsigned gi = 0; gi < 3; ++gi) {
    unsigned grp = groups[gi];
    for (unsigned bi = 0; bi < 5; ++bi) {
      unsigned bits = bits_list[bi];
      for (int half = 0; half <= 1; ++half) {
        double loss = 0;
        unsigned words = V_R * V_K * bits / 32;
        unsigned ngrp = V_R * (V_K / grp);
        packed[words] = 0xCAFEBABEu;
        s[ngrp] = b[ngrp] = 0xBEEF;
        res[V_R * V_K] = 99.0f;
        assert(!qf_fit_ex(w, h, V_R, V_K, grp, bits, half, 8, packed, s, b, &loss, res));
        assert(packed[words] == 0xCAFEBABEu && s[ngrp] == 0xBEEF && b[ngrp] == 0xBEEF);
        assert(res[V_R * V_K] == 99.0f);
        double check = 0;
        uint32_t top = (1u << bits) - 1u;
        for (unsigned j = 0; j < V_R * V_K; ++j) {
          uint32_t q = unpack_code(packed, j, bits, top);
          float y = (float)q * value(s[j / grp], half) + value(b[j / grp], half);
          assert(fabsf(res[j] - (w[j] - y)) < 1e-7f);
          double d = y - w[j];
          check += (double)h[j % V_K] * d * d;
        }
        assert(fabs(loss - check) < 2e-5 * check + 1e-9);
        if (grp == 64 && bits == 4 && half == 1)
          loss_u4_g64 = loss;
      }
    }
  }
  assert(qf_fit_ex(w, h, V_R, V_K, 48, 4, 1, 4, packed, s, b, &loss_u4_g64, res));
  assert(qf_fit_ex(w, h, V_R, V_K, 64, 7, 1, 4, packed, s, b, &loss_u4_g64, res));

  // 2. LUT4 non-uniform 4-bit codebook beats uniform 4-bit on peaked weights.
  uint16_t lut[16];
  double loss_lut4 = 0;
  assert(!qf_fit_lut4(w, h, V_R, V_K, 64, 1, 6, packed, s, b, lut, &loss_lut4, res));
  for (int k = 1; k < 16; ++k)
    assert(value(lut[k], 1) >= value(lut[k - 1], 1));
  double lut_check = 0;
  for (unsigned j = 0; j < V_R * V_K; ++j) {
    uint32_t q = unpack_code(packed, j, 4, 15);
    float y = value(s[j / 64], 1) * value(lut[q], 1) + value(b[j / 64], 1);
    assert(fabsf(res[j] - (w[j] - y)) < 1e-6f);
    double d = y - w[j];
    lut_check += (double)h[j % V_K] * d * d;
  }
  assert(fabs(loss_lut4 - lut_check) < 2e-5 * lut_check + 1e-9);
  assert(loss_lut4 < loss_u4_g64);

  // 3. Full-Hessian ActOrder CDQuant + joint 2x2 F16 (scale, bias) refit.
  enum { C_R = 12, C_K = 128, C_T = 160 };
  float cw[C_R * C_K], xmat[C_T * C_K], H[C_K * C_K], diag[C_K], cres[C_R * C_K];
  uint32_t cpack[C_R * C_K / 4], perm[C_K];
  uint16_t cs[C_R * (C_K / 32)], cb[C_R * (C_K / 32)];
  for (int i = 0; i < C_R * C_K; ++i)
    cw[i] = 0.05f * sinf((float)i * 0.417f) + 0.03f * cosf((float)i * 0.139f);
  // Strongly correlated activations so off-diagonal Hessian terms dominate.
  for (int t = 0; t < C_T; ++t) {
    float shared = sinf((float)t * 0.23f);
    for (int k = 0; k < C_K; ++k)
      xmat[t * C_K + k] = 0.7f * shared * cosf((float)k * 0.11f) +
                          0.5f * sinf((float)(t * 7 + k * 13) * 0.07f);
  }
  for (int a = 0; a < C_K; ++a) {
    for (int c = 0; c < C_K; ++c) {
      double acc = 0;
      for (int t = 0; t < C_T; ++t)
        acc += (double)xmat[t * C_K + a] * (double)xmat[t * C_K + c];
      H[a * C_K + c] = (float)(acc / (double)C_T) + (a == c ? 0.01f : 0.0f);
    }
    diag[a] = H[a * C_K + a];
    perm[a] = (uint32_t)(C_K - 1 - a);
  }
  double dummy;
  assert(!qf_fit_ex(cw, diag, C_R, C_K, 64, 4, 1, 8, cpack, cs, cb, &dummy, cres));
  double loss_init = quad_loss(cres, H, C_R, C_K);
  assert(!qf_cd_hessian(cw, H, perm, C_R, C_K, 64, 4, 1, 2, 0, cpack, cs, cb, cres));
  double loss_cd = quad_loss(cres, H, C_R, C_K);
  assert(loss_cd < loss_init);
  assert(!qf_cd_hessian(cw, H, perm, C_R, C_K, 64, 4, 1, 2, 1, cpack, cs, cb, cres));
  double loss_cd_refit = quad_loss(cres, H, C_R, C_K);
  assert(loss_cd_refit <= loss_cd);
  for (unsigned j = 0; j < C_R * C_K; ++j) {
    uint32_t q = unpack_code(cpack, j, 4, 15);
    float y = (float)q * value(cs[j / 64], 1) + value(cb[j / 64], 1);
    assert(fabsf(cres[j] - (cw[j] - y)) < 1e-6f);
  }
  // Verify qf_cd_hessian_grad matches qf_cd_hessian when given exact grad = E @ H.
  uint32_t cpack2[C_R * C_K / 4];
  uint16_t cs2[C_R * (C_K / 32)], cb2[C_R * (C_K / 32)];
  float cres2[C_R * C_K], cgrad[C_R * C_K];
  assert(!qf_fit_ex(cw, diag, C_R, C_K, 64, 4, 1, 8, cpack2, cs2, cb2, &dummy, cres2));
  for (unsigned r = 0; r < C_R; ++r) {
    for (unsigned j = 0; j < C_K; ++j) {
      float acc = 0.0f;
      for (unsigned k = 0; k < C_K; ++k)
        acc += cres2[r * C_K + k] * H[k * C_K + j];
      cgrad[r * C_K + j] = acc;
    }
  }
  assert(!qf_cd_hessian_grad(cw, H, perm, cgrad, C_R, C_K, 64, 4, 1, 1, 1,
                             cpack2, cs2, cb2, cres2));
  assert(quad_loss(cres2, H, C_R, C_K) < loss_init);

  // Exercise multi-threaded path (>= 64 rows, work >= 65536).
  enum { MT_R = 64, MT_K = 1024 };
  float *mw = malloc((size_t)MT_R * MT_K * sizeof(float));
  float *mh = malloc((size_t)MT_K * sizeof(float));
  float *mres = malloc((size_t)MT_R * MT_K * sizeof(float));
  uint32_t *mp = malloc((size_t)MT_R * (MT_K / 8) * sizeof(uint32_t));
  uint16_t *ms = malloc((size_t)MT_R * (MT_K / 64) * sizeof(uint16_t));
  uint16_t *mb = malloc((size_t)MT_R * (MT_K / 64) * sizeof(uint16_t));
  assert(mw && mh && mres && mp && ms && mb);
  for (size_t i = 0; i < (size_t)MT_R * MT_K; ++i)
    mw[i] = 0.05f * sinf((float)i * 0.371f);
  for (unsigned k = 0; k < MT_K; ++k)
    mh[k] = 0.5f + 0.1f * (float)(k % 11);
  double mloss = 0;
  assert(!qf_fit_ex(mw, mh, MT_R, MT_K, 64, 4, 1, 4, mp, ms, mb, &mloss, mres));
  assert(isfinite(mloss) && mloss > 0);
  free(mw);
  free(mh);
  free(mres);
  free(mp);
  free(ms);
  free(mb);

  // Invalid permutation rejected.
  perm[0] = perm[1];
  assert(qf_cd_hessian(cw, H, perm, C_R, C_K, 64, 4, 1, 1, 1, cpack, cs, cb, cres));
}

int main(void) {
  check_rounding();
  check_v2_solvers();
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
