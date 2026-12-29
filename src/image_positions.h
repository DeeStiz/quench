#ifndef QUENCH_IMAGE_POSITIONS_H
#define QUENCH_IMAGE_POSITIONS_H
// Time, height and width of a prompt row in one 32-bit word, for interleaved
// M-RoPE. C packs it (vision.h) and Metal reads it. Text is its own position.
//
// Bits 0-19 hold t, 20-25 height - t and 26-31 width - t. An offset can reach
// 127, but an image has few enough patches (QV_GROUPS) that both are never 32 or
// more. Two fields that both are hold an offset past 63 instead: the low five
// bits of each are, from the top, whether height is that one, the other offset (3
// bits, at most 6) and the long one less 64 (6 bits).
#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

enum { QV_POSITIONS = 1 << 20 }; // t is below this

static inline uint32_t qv_pack(uint32_t t, uint32_t h, uint32_t w) {
  if (h > 63u || w > 63u) {
    uint32_t tall = h > w, rest = tall << 9 | (tall ? w : h) << 6 | ((tall ? h : w) - 64u);
    h = 32u | rest >> 5;
    w = 32u | (rest & 31u);
  }
  return t | h << 20 | w << 26;
}

// The position on axis 0 (t), 1 (height) or 2 (width).
static inline uint32_t qv_axis(uint32_t packed, uint32_t axis) {
  uint32_t t = packed & (QV_POSITIONS - 1u), h = packed >> 20 & 63u, w = packed >> 26;
  if (!axis)
    return t;
  if (h & w & 32u) {
    uint32_t tall = h >> 4 & 1u, far = 64u + ((h & 1u) << 5 | (w & 31u));
    return t + ((axis == 1u) == (tall == 1u) ? far : h >> 1 & 7u);
  }
  return t + (axis == 1u ? h : w);
}

#endif
