#ifndef QUENCH_IMAGE_POSITIONS_H
#define QUENCH_IMAGE_POSITIONS_H
// Time, height and width of a prompt row in one 32-bit word, for interleaved
// M-RoPE. C packs it (vision.h) and Metal reads it. Text is its own position.
//
// Bits 0-18 hold t. Height and width are offsets from it, below 128, and an image
// has few enough patches (QV_GROUPS) that the smaller one is below 32:
// bit 19 says that height is the larger, 20-24 hold the smaller, 25-31 the larger.
#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

enum { QV_POSITIONS = 1 << 19 }; // t is below this

static inline uint32_t qv_pack(uint32_t t, uint32_t h, uint32_t w) {
  uint32_t tall = h > w;
  return t | tall << 19 | (tall ? w : h) << 20 | (tall ? h : w) << 25;
}

// The position on axis 0 (t), 1 (height) or 2 (width).
static inline uint32_t qv_axis(uint32_t packed, uint32_t axis) {
  uint32_t t = packed & (QV_POSITIONS - 1u), tall = packed >> 19 & 1u;
  if (!axis)
    return t;
  return t + ((axis == 1u) == (tall == 1u) ? packed >> 25 : packed >> 20 & 31u);
}

#endif
