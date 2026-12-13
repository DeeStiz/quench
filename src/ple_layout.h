// PLE metadata shared by the checkpoint reader and the decoder API.
#ifndef QUENCH_PLE_LAYOUT_H
#define QUENCH_PLE_LAYOUT_H

#include <stdckdint.h>
#include <stdint.h>

enum { QD_PLE_MAX_SHARDS = 256, QD_PLE_HEADS = 16 };

static inline int qd_ple_multipliers_valid(const uint64_t *multipliers,
                                            uint64_t vocab) {
  for (uint32_t i = 0; i < 3; ++i)
    if (multipliers[i] && vocab - 1 > (uint64_t)INT64_MAX / multipliers[i])
      return 0;
  return 1;
}

// The 16 nonempty head ranges must cover [0, end) without gaps or overlap.
// A zero return signals invalid geometry, including a wrapped endpoint.
static inline uint64_t qd_ple_end(const uint64_t *sizes,
                                  const uint64_t *offsets) {
  uint64_t end = 0;
  for (uint32_t h = 0; h < QD_PLE_HEADS; ++h)
    if (!sizes[h] || offsets[h] != end || ckd_add(&end, end, sizes[h]))
      return 0;
  return end;
}

#endif
