// See ggml_unpack.h. A value is scale * code + bias. The K types keep 256 values in
// a block, in groups of 16 or 32 with a small scale each, which multiplies an FP16
// scale of the block.
#include "ggml_unpack.h"
#include "gguf.h"

#include <string.h>

enum { MOST = 256 }; // values in the largest block

typedef struct {
  uint8_t code[MOST];
  float scale[16], bias[16]; // of each group
  uint32_t group;
} block;

static uint16_t bf16(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof bits);
  return (uint16_t)((bits + 0x7fffu + (bits >> 16 & 1u)) >> 16);
}

static float half(const uint8_t *p) {
  uint32_t v = p[0] | (uint32_t)p[1] << 8, exponent = v >> 10 & 31, fraction = v & 1023;
  uint32_t bits = (exponent == 31 ? 255 : exponent + 112) << 23 | fraction << 13;
  float x = (float)fraction * 0x1p-24f; // without an exponent
  if (exponent)
    memcpy(&x, &bits, sizeof x);
  return v >> 15 ? -x : x;
}

// Every group has one symmetric scale.
static void symmetric(block *b, uint32_t group, uint32_t g, float scale, float zero) {
  b->group = group, b->scale[g] = scale, b->bias[g] = -zero * scale;
}

// Q4_K and Q5_K: eight 6-bit scales and eight minimums in 12 bytes.
static void scales_6bit(block *b, const uint8_t *p) {
  const float d = half(p), m = half(p + 2);
  const uint8_t *s = p + 4;
  for (int g = 0; g < 4; ++g) {
    b->scale[g] = d * (float)(s[g] & 63), b->bias[g] = -m * (float)(s[4 + g] & 63);
    b->scale[4 + g] = d * (float)((s[8 + g] & 15) | s[g] >> 6 << 4);
    b->bias[4 + g] = -m * (float)(s[8 + g] >> 4 | s[4 + g] >> 6 << 4);
  }
  b->group = 32;
}

static void unpack(uint32_t type, const uint8_t *p, block *b) {
  switch (type) {
  case QG_TYPE_Q8_0:
    for (int i = 0; i < 32; ++i)
      b->code[i] = p[2 + i] ^ 128; // from signed
    symmetric(b, 32, 0, half(p), 128);
    break;
  case QG_TYPE_Q4_0:
    for (int i = 0; i < 16; ++i)
      b->code[i] = p[2 + i] & 15, b->code[16 + i] = p[2 + i] >> 4;
    symmetric(b, 32, 0, half(p), 8);
    break;
  case QG_TYPE_Q2_0:
    for (int i = 0; i < 64; ++i)
      b->code[i] = p[2 + i / 4] >> i % 4 * 2 & 3;
    symmetric(b, 64, 0, half(p), 1);
    break;
  case QG_TYPE_Q2_K:
    for (int i = 0; i < 256; ++i)
      b->code[i] = p[16 + i / 128 * 32 + i % 32] >> i / 32 % 4 * 2 & 3;
    for (int g = 0; g < 16; ++g)
      b->scale[g] = half(p + 80) * (float)(p[g] & 15), b->bias[g] = -half(p + 82) * (float)(p[g] >> 4);
    b->group = 16;
    break;
  case QG_TYPE_Q3_K:
    for (int i = 0; i < 256; ++i)
      b->code[i] = (uint8_t)((p[32 + i / 128 * 32 + i % 32] >> i / 32 % 4 * 2 & 3) |
                             (p[i % 32] >> i / 32 & 1) << 2);
    for (int g = 0; g < 16; ++g) {
      int scale = (p[96 + g % 8] >> g / 8 * 4 & 15) | (p[104 + g % 4] >> g / 4 * 2 & 3) << 4;
      symmetric(b, 16, (uint32_t)g, half(p + 108) * (float)(scale - 32), 4);
    }
    break;
  case QG_TYPE_Q4_K:
    for (int i = 0; i < 256; ++i)
      b->code[i] = p[16 + i / 64 * 32 + i % 32] >> i / 32 % 2 * 4 & 15;
    scales_6bit(b, p);
    break;
  case QG_TYPE_Q5_K:
    for (int i = 0; i < 256; ++i)
      b->code[i] = (uint8_t)((p[48 + i / 64 * 32 + i % 32] >> i / 32 % 2 * 4 & 15) |
                             (p[16 + i % 32] >> i / 32 & 1) << 4);
    scales_6bit(b, p);
    break;
  case QG_TYPE_Q6_K:
    for (int i = 0; i < 256; ++i)
      b->code[i] = (uint8_t)((p[i / 128 * 64 + i % 64] >> i / 64 % 2 * 4 & 15) |
                             (p[128 + i / 128 * 32 + i % 32] >> i / 32 % 4 * 2 & 3) << 4);
    for (int g = 0; g < 16; ++g)
      symmetric(b, 16, (uint32_t)g, half(p + 208) * (float)(int8_t)p[192 + g], 32);
    break;
  }
}

int qd_ggml_unpacks(uint32_t type) {
  switch (type) {
  case QG_TYPE_F32: case QG_TYPE_F16: case QG_TYPE_BF16: case QG_TYPE_Q8_0: case QG_TYPE_Q4_0:
  case QG_TYPE_Q2_0: case QG_TYPE_Q2_K: case QG_TYPE_Q3_K: case QG_TYPE_Q4_K: case QG_TYPE_Q5_K:
  case QG_TYPE_Q6_K:
    return 1;
  }
  return 0;
}

int qd_ggml_unpack(uint32_t type, const void *blocks, uint64_t values, uint16_t *out) {
  const uint8_t *p = blocks;
  uint64_t size = 0, bytes = 0;
  if (!qd_ggml_unpacks(type) || qg_type_geometry(type, &size, &bytes) || values % size)
    return -1;
  if (type == QG_TYPE_BF16) {
    memcpy(out, p, values * 2);
    return 0;
  }
  for (uint64_t i = 0; size == 1 && i < values; ++i) {
    float x = 0;
    if (type == QG_TYPE_F16)
      x = half(p + 2 * i);
    else
      memcpy(&x, p + 4 * i, sizeof x);
    out[i] = bf16(x);
  }
  block b;
  for (uint64_t at = 0; size > 1 && at < values; at += size, p += bytes) {
    unpack(type, p, &b);
    for (uint32_t i = 0; i < size; ++i)
      out[at + i] = bf16((float)((double)b.scale[i / b.group] * b.code[i] + b.bias[i / b.group]));
  }
  return 0;
}
