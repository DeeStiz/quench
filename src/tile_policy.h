#ifndef QUENCH_TILE_POLICY_H
#define QUENCH_TILE_POLICY_H
#include <math.h>

enum { QD_TILE_NONE, QD_TILE_NATIVE, QD_TILE_SIMD };

// Correctness is a veto. Timing noise must not displace a working native
// implementation. A missing timer is never evidence for a speedup.
static inline int qd_tile_choice(int native_ok, int simd_ok, double native, double simd) {
  if (!native_ok)
    return simd_ok ? QD_TILE_SIMD : QD_TILE_NONE;
  return simd_ok && isfinite(native) && isfinite(simd) && native > 0 && simd > 0 &&
         simd < native * 0.95 ? QD_TILE_SIMD : QD_TILE_NATIVE;
}
#endif
