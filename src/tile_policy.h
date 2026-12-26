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

// Compare a reference and challenger. A missing timer cannot justify a switch.
static inline int qd_tile_choice(int native_ok, int simd_ok, double native, double simd) {
  if (!native_ok)
    return simd_ok ? QD_TILE_SIMD : QD_TILE_NONE;
  return simd_ok && isfinite(native) && isfinite(simd) && native > 0 && simd > 0 &&
         simd < native * 0.95 ? QD_TILE_SIMD : QD_TILE_NATIVE;
}
// Low plane selects scalar SIMD, high plane selects 8x8 MMA. Zero is native.
static inline int qd_valid_routes(unsigned mask) {
  return !(mask >> (2 * QD_GROUPS)) && !(mask & (mask >> QD_GROUPS));
}

// Whether a kernel that reads many rows is on the scalar path, which can make
// wide chunks slower than four rows, and Glimmer's wide draft blocks than five. On matrix kernels they win on long
// prompts only, from a length that tune_narrow measures.
static inline int qd_wide_prefill_slow(unsigned mask) {
  return !!(mask & (1u << QD_LAYOUT | 1u << QD_STAGED4 | 1u << QD_STAGED8 | 1u << QD_WIDE4 |
                    1u << QD_WIDE8 | 1u << QD_DENSE | 1u << QD_GLU | 1u << QD_DUAL));
}

static inline unsigned qd_select_routes(unsigned native, unsigned portable, unsigned mma,
                                        const double *s, const double *m) {
  unsigned mask = 0;
  for (unsigned i = 0; i < QD_GROUPS; ++i) {
    unsigned bit = 1u << i;
    // A fallback can round differently. Never replace a correct native
    // kernel on synthetic timing alone. Compare the two fallback paths.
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
    if (!choice)
      return ~0u;
    mask |= choice == QD_TILE_SIMD ? bit << QD_GROUPS : bit;
  }
  return mask;
}
#endif
