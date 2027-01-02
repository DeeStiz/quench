#ifndef QUENCH_TILE_POLICY_H
#define QUENCH_TILE_POLICY_H
#include <math.h>
#include <string.h>

// Bit zero covers all other kernels that use the same register layout.
// The remaining bits name the kernels exercised by independent fixtures.
enum { QD_LAYOUT, QD_SHORT4, QD_SHORT8, QD_STAGED4, QD_STAGED8, QD_ATTN,
       QD_TINY4, QD_TINY8, QD_WIDE4, QD_WIDE8, QD_DENSE, QD_SPLIT, QD_GLU, QD_DUAL, QD_GROUPS };
#define QD_ALL_TILES ((1u << QD_GROUPS) - 1u)
static const char *const qd_group_names[QD_GROUPS] = {
  "layout", "affine_short_nax_fast_q4", "affine_short_nax_fast_q8",
  "affine_staged_q4", "affine_staged_q8", "attention_bf16_value",
  "short_q4_1_4", "short_q8_1_4", "staged_q4_over32", "staged_q8_over32",
  "attention_dense_staged", "attention_short_split", "affine_staged_q4_glu",
  "affine_staged_q4_glu_dual32"
};
static inline unsigned qd_tile_group(const char *name) {
  // The dense form reads contiguous rows with the qualified dual tile.
  if (!strcmp(name, "affine_staged_q4_glu_dense32"))
    return QD_DUAL;
  if (!strcmp(name, "attention_bf16_probs"))
    return QD_ATTN;
  for (unsigned i = 1; i < QD_GROUPS; ++i)
    if (!strcmp(name, qd_group_names[i]))
      return i;
  return QD_LAYOUT;
}

static inline unsigned qd_shape_group(unsigned g, const unsigned *params) {
  if (params && (g == QD_SHORT4 || g == QD_SHORT8) && params[4] <= 4)
    return QD_TINY4 + g - QD_SHORT4;
  if (params && (g == QD_STAGED4 || g == QD_STAGED8) && params[2] > 32)
    return QD_WIDE4 + g - QD_STAGED4;
  return g;
}

enum { QD_TILE_NONE, QD_TILE_NATIVE, QD_TILE_SIMD };
// Two-bit route per group packed across low and high QD_GROUPS planes:
// 00 = native, 01 = portable (scalar), 10 = mma (8x8), 11 = linear (layout-independent MPP).
enum { QD_ROUTE_NATIVE = 0, QD_ROUTE_PORTABLE = 1, QD_ROUTE_MMA = 2, QD_ROUTE_LINEAR = 3 };

static inline unsigned qd_group_route(unsigned mask, unsigned group) {
  return ((mask >> group) & 1u) | (((mask >> (group + QD_GROUPS)) & 1u) << 1);
}

static inline unsigned qd_route_bits(unsigned group, unsigned route) {
  unsigned bit = 1u << group;
  return ((route & 1u) ? bit : 0u) | ((route & 2u) ? (bit << QD_GROUPS) : 0u);
}

// Compare a reference and challenger. A missing timer cannot justify a switch.
static inline int qd_tile_choice(int native_ok, int simd_ok, double native, double simd) {
  if (!native_ok)
    return simd_ok ? QD_TILE_SIMD : QD_TILE_NONE;
  return simd_ok && isfinite(native) && isfinite(simd) && native > 0 && simd > 0 &&
         simd < native * 0.95 ? QD_TILE_SIMD : QD_TILE_NATIVE;
}
// Every group uses 2 bits across the low and high QD_GROUPS planes (28 bits total).
static inline int qd_valid_routes(unsigned mask) {
  return !(mask >> (2 * QD_GROUPS));
}

// Whether a kernel that reads many rows is on the scalar path, which can make
// wide chunks slower than four rows, and Glimmer's wide draft blocks than five. On matrix kernels they win on long
// prompts only, from a length that tune_narrow measures.
static inline int qd_wide_prefill_slow(unsigned mask) {
  // Only QD_ROUTE_PORTABLE (low bit set, high bit clear) is scalar; linear MPP
  // and 8x8 MMA are matrix paths.
  unsigned scalar = mask & ~(mask >> QD_GROUPS);
  return !!(scalar & (1u << QD_LAYOUT | 1u << QD_STAGED4 | 1u << QD_STAGED8 | 1u << QD_WIDE4 |
                      1u << QD_WIDE8 | 1u << QD_DENSE | 1u << QD_GLU | 1u << QD_DUAL));
}

static inline unsigned qd_select_routes_with_linear(unsigned native, unsigned linear,
                                                    unsigned portable, unsigned mma,
                                                    const double *l, const double *s,
                                                    const double *m) {
  unsigned mask = 0;
  for (unsigned i = 0; i < QD_GROUPS; ++i) {
    unsigned bit = 1u << i;
    // A fallback can round differently. Never replace a correct native
    // kernel on synthetic timing alone. Compare the fallback paths.
    if (native & bit)
      continue;
    int choice = qd_tile_choice(portable & bit, mma & bit, s[i], m[i]);
    // Unclassified users share layout. Demand a clean full suite and
    // a larger margin before changing their working fallback.
    if (i == QD_LAYOUT && (portable & bit) &&
        (mma != QD_ALL_TILES || m[i] >= 0.9 * s[i]))
      choice = QD_TILE_NATIVE;
    if (i == QD_ATTN && choice == QD_TILE_SIMD && (portable & bit))
      choice = qd_tile_choice(1, 1, s[QD_GROUPS], m[QD_GROUPS]);
    unsigned route = choice == QD_TILE_SIMD ? QD_ROUTE_MMA
                     : choice == QD_TILE_NATIVE ? QD_ROUTE_PORTABLE
                                                : QD_ROUTE_NATIVE;
    if (linear & bit) {
      if (!choice) {
        route = QD_ROUTE_LINEAR;
        choice = QD_TILE_SIMD;
      } else {
        double best_t = route == QD_ROUTE_MMA ? m[i] : s[i];
        int use_lin = qd_tile_choice(1, 1, best_t, l[i]) == QD_TILE_SIMD;
        if (i == QD_LAYOUT && (linear != QD_ALL_TILES || l[i] >= 0.9 * best_t))
          use_lin = 0;
        if (i == QD_ATTN && use_lin) {
          double best_long = route == QD_ROUTE_MMA ? m[QD_GROUPS] : s[QD_GROUPS];
          use_lin = qd_tile_choice(1, 1, best_long, l[QD_GROUPS]) == QD_TILE_SIMD;
        }
        if (use_lin)
          route = QD_ROUTE_LINEAR;
      }
    }
    if (!choice)
      return ~0u;
    mask |= qd_route_bits(i, route);
  }
  return mask;
}

static inline unsigned qd_select_routes(unsigned native, unsigned portable, unsigned mma,
                                        const double *s, const double *m) {
  static const double zeros[QD_GROUPS + 1] = {0};
  return qd_select_routes_with_linear(native, 0, portable, mma, zeros, s, m);
}
#endif
