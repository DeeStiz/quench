#include "affine_quantize.h"

#include <math.h>
#include <string.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

static float widen(uint16_t half) {
  uint32_t bits = (uint32_t)half << 16;
  float v;
  memcpy(&v, &bits, sizeof v);
  return v;
}

static uint16_t narrow(float v) {
  uint32_t bits;
  memcpy(&bits, &v, sizeof bits);
  return (uint16_t)((bits + 0x7fffu + (bits >> 16 & 1u)) >> 16);
}

// The bias is the smallest weight and the scale spans the range. Codes are
// chosen against the rounded BF16 values the kernels read.
static void quantize_group(const uint16_t *w, uint32_t n, uint32_t bits, uint8_t *codes,
                           uint16_t *scale, uint16_t *bias) {
  float low = widen(w[0]), high = low, top = (float)((1u << bits) - 1u);
  for (uint32_t i = 1; i < n; ++i) {
    float v = widen(w[i]);
    low = v < low ? v : low, high = v > high ? v : high;
  }
  *bias = narrow(low);
  low = widen(*bias);
  *scale = narrow((high - low) / top);
  float step = widen(*scale), inverse = step > 0.0f ? 1.0f / step : 0.0f;
  for (uint32_t i = 0; i < n; ++i) {
    float code = rintf((widen(w[i]) - low) * inverse);
    uint8_t q = (uint8_t)(code < 0.0f ? 0.0f : code > top ? top : code);
    if (bits == 8u)
      codes[i] = q;
    else if (bits == 6u) { // four codes in three bytes
      uint8_t *at = codes + i / 4u * 3u;
      uint32_t held = i % 4u ? at[0] | (uint32_t)at[1] << 8 | (uint32_t)at[2] << 16 : 0;
      held |= (uint32_t)q << i % 4u * 6u;
      at[0] = (uint8_t)held, at[1] = (uint8_t)(held >> 8), at[2] = (uint8_t)(held >> 16);
    } else
      codes[i / 2u] = (uint8_t)(i % 2u ? codes[i / 2u] | q << 4 : q);
  }
}

void qd_affine_quantize(const uint16_t *weights, uint32_t rows, uint32_t columns, uint32_t group,
                        uint32_t bits, uint8_t *codes, uint16_t *scales, uint16_t *biases) {
  size_t groups = columns / group, bytes = (size_t)group * bits / 8u;
#ifdef __APPLE__
  dispatch_apply(rows, DISPATCH_APPLY_AUTO, ^(size_t r) {
#else
  for (size_t r = 0; r < rows; ++r) {
#endif
    for (size_t g = 0; g < groups; ++g) {
      size_t at = r * groups + g;
      quantize_group(weights + at * group, group, bits, codes + at * bytes, &scales[at],
                     &biases[at]);
    }
#ifdef __APPLE__
  });
#else
  }
#endif
}
