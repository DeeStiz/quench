#ifndef QUENCH_TILE_POLICY_H
#define QUENCH_TILE_POLICY_H
#include <math.h>
#include <string.h>

// Bit zero covers all other kernels that use the same register layout.
// The remaining bits name the kernels exercised by independent fixtures.
enum { QD_LAYOUT, QD_SHORT4, QD_SHORT8, QD_STAGED4, QD_STAGED8, QD_ATTN, QD_GROUPS };
#define QD_ALL_TILES ((1u << QD_GROUPS) - 1u)
static const char *const qd_group_names[QD_GROUPS] = {
  "layout", "affine_short_nax_fast_q4", "affine_short_nax_fast_q8",
  "affine_staged_q4", "affine_staged_q8", "attention_bf16_value"
};
static inline unsigned qd_tile_group(const char *name) {
  if (!strcmp(name, "attention_bf16_probs"))
    return QD_ATTN;
  for (unsigned i = 1; i < QD_GROUPS; ++i)
    if (!strcmp(name, qd_group_names[i]))
      return i;
  return QD_LAYOUT;
}

enum { QD_TILE_NONE, QD_TILE_NATIVE, QD_TILE_SIMD };

// Correctness is a veto. Timing noise must not displace a working native
// implementation. A missing timer is never evidence for a speedup.
static inline int qd_tile_choice(int native_ok, int simd_ok, double native, double simd) {
  if (!native_ok)
    return simd_ok ? QD_TILE_SIMD : QD_TILE_NONE;
  return simd_ok && isfinite(native) && isfinite(simd) && native > 0 && simd > 0 &&
         simd < native * 0.95 ? QD_TILE_SIMD : QD_TILE_NATIVE;
}
static inline unsigned qd_tile_routes(unsigned native, unsigned portable,
                                       const double *n, const double *s) {
  unsigned mask = 0;
  for (unsigned i = 0; i < QD_GROUPS; ++i) {
    unsigned bit = 1u << i;
    int choice = qd_tile_choice(native & bit, portable & bit, n[i], s[i]);
    if (i == QD_ATTN && choice == QD_TILE_SIMD && (native & bit))
      choice = qd_tile_choice(1, 1, n[QD_GROUPS], s[QD_GROUPS]);
    if (!choice)
      return QD_ALL_TILES + 1;
    if (choice == QD_TILE_SIMD)
      mask |= bit;
  }
  return mask;
}
#endif
