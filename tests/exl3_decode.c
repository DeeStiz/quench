// Scalar oracle for the format described by ExLlamaV3 in tests/testlib/trellis.py
// at a7c9ade2940f58281d77a556699ccb3c1bfe8454. Walk the bits in stream order
// so that neither the Metal kernel's addressing nor its reduction is shared.
#include "exl3_decode.h"

#include <stdlib.h>
#include <string.h>

static float fp16(uint16_t bits) {
  _Float16 value;
  memcpy(&value, &bits, sizeof bits);
  return (float)value;
}

static float entry(uint16_t index, unsigned codebook) {
  // One rounding to half after the addition or multiply-add. Both intermediate
  // products and sums are exact in float for these ranges and constants.
  if (codebook == 2) {
    uint32_t p = index * 0x83dcd12du;
    unsigned sum = (p & 255) + (p >> 8 & 255) + (p >> 16 & 255) + (p >> 24);
    return (float)(_Float16)((1024.0f + (float)sum) * fp16(0x1eee) + fp16(0xc931));
  }
  uint32_t p = codebook ? index * 0xcbac1fedu : index * 89226354u + 64248484u;
  p = (p & 0x8fff8fffu) ^ 0x3b603b60u;
  return (float)(_Float16)(fp16((uint16_t)p) + fp16((uint16_t)(p >> 16)));
}

int qd_exl3_decode_tile(const void *packed, size_t bytes, unsigned codebook, float out[256]) {
  if (!packed || !out || codebook > 2 || bytes < 32 || bytes > 256 ||
      bytes % (codebook == 2 ? 16 : 32))
    return -1;

  // A 16-bit sliding window on a ring of little-endian words, high bits
  // first. Start with the last word's low half to cover the tile boundary.
  const uint8_t *p = packed;
  uint16_t window = (uint16_t)(p[bytes - 4] | p[bytes - 3] << 8);
  unsigned bit = 0;
  for (unsigned i = 0; i < 256; ++i) {
    // A half-integer rate adds the extra bit at odd positions.
    unsigned end = (unsigned)bytes * (i + 1) / 32;
    for (; bit < end; ++bit) {
      unsigned byte = p[(bit / 8) ^ 3u];
      window = (uint16_t)(window * 2u + (byte >> (7 - bit % 8) & 1u));
    }
    unsigned row = (i / 8 % 4) * 2 + (i & 1) + (i & 2) * 4;
    unsigned col = i / 32 + (i & 4) * 2;
    out[row * 16 + col] = entry(window, codebook);
  }
  return 0;
}

static void hadamard(double *v, uint32_t count) {
  for (uint32_t width = 1; width < 128; width *= 2)
    for (uint32_t base = 0; base < count; base += 2 * width)
      for (uint32_t i = base; i < base + width; ++i) {
        double a = v[i], b = v[i + width];
        v[i] = a + b;
        v[i + width] = a - b;
      }
}

int qd_exl3_linear(const void *packed, size_t bytes, unsigned codebook,
                   const uint16_t *suh, const uint16_t *svh, uint32_t k, uint32_t n,
                   const float *x, float *y) {
  if (!k || !n || k % 128 || n % 128 || !packed || !suh || !svh || !x || !y)
    return -1;
  size_t tiles = (size_t)(k / 16) * (n / 16);
  if (bytes % tiles)
    return -1;
  size_t step = bytes / tiles;
  double *u = calloc((size_t)k + n, sizeof *u);
  if (!u)
    return -1;
  double *v = u + k;
  for (uint32_t i = 0; i < k; ++i)
    u[i] = (double)x[i] * fp16(suh[i]);
  hadamard(u, k);

  const uint8_t *p = packed;
  for (uint32_t i = 0; i < k; i += 16)
    for (uint32_t j = 0; j < n; j += 16, p += step) {
      float tile[256];
      if (qd_exl3_decode_tile(p, step, codebook, tile)) {
        free(u);
        return -1;
      }
      for (unsigned r = 0; r < 16; ++r)
        for (unsigned c = 0; c < 16; ++c)
          v[j + c] += u[i + r] * tile[16 * r + c];
    }

  hadamard(v, n);
  // Combine the two 1/sqrt(128) normalization factors here.
  for (uint32_t j = 0; j < n; ++j)
    y[j] = (float)(v[j] * fp16(svh[j]) / 128.0);
  free(u);
  return 0;
}
