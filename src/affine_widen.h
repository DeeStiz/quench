// Exact conversions for Qwen4 checkpoints exported by mlx-lm (see
// qd_model_bind_weights). Header-only so CPU tests can check them.
#ifndef QUENCH_AFFINE_WIDEN_H
#define QUENCH_AFFINE_WIDEN_H

#include <stdint.h>
#include <string.h>

// rows x k 4-bit affine codes (eight per word, low nibble first) as 8-bit
// codes (one byte each) or 6-bit codes (four in three bytes, low bits
// first). Scales and biases are unchanged, so every dequantized value is too.
static inline void qd_widen_q4(const void *src, uint64_t rows, uint32_t k,
                               uint32_t bits, uint8_t *dst) {
  const uint8_t *words = src;
  uint64_t row_bytes = (uint64_t)k * bits / 8;
  for (uint64_t r = 0; r < rows; ++r, words += k / 2, dst += row_bytes)
    for (uint32_t i = 0; i < k; i += 8) {
      uint32_t w;
      memcpy(&w, words + i / 2, sizeof w);
      if (bits == 8)
        for (uint32_t j = 0; j < 8; ++j)
          dst[i + j] = (w >> (4 * j)) & 15;
      else
        for (uint32_t j = 0; j < 8; j += 4) {
          uint32_t pack = 0;
          for (uint32_t v = 0; v < 4; ++v)
            pack |= ((w >> (4 * (j + v))) & 15) << (6 * v);
          uint8_t *out = dst + (i + j) / 4 * 3;
          out[0] = pack & 255, out[1] = (pack >> 8) & 255, out[2] = pack >> 16;
        }
    }
}

static inline uint16_t qd_bf16_bits(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

static inline float qd_bf16_value(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float x;
  memcpy(&x, &u, 4);
  return x;
}

// w for a norm stored as 1 + w, when 1 + w gives back exactly v.
static inline int qd_bf16_unfold(uint16_t v, uint16_t *w) {
  *w = qd_bf16_bits(qd_bf16_value(v) - 1.0f);
  return qd_bf16_bits(1.0f + qd_bf16_value(*w)) == v ? 0 : -1;
}

#endif
