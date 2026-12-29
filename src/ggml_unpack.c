// See ggml_unpack.h. A value is scale * code + bias. The K types keep 256 values in
// a block, in groups of 16 or 32 with a small scale each, which multiplies an FP16
// scale of the block. The IQ types store vectors from a codebook, and signs apart.
#include "ggml_grids.h"
#include "ggml_unpack.h"
#include "gguf.h"

#include <math.h>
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

static float ue4m3(uint8_t x) {
  if (x == 0 || x == 0x7Fu)
    return 0.0f;
  uint32_t exp = (x >> 3) & 0xFu, man = x & 7u;
  if (!exp)
    return (float)man * 0x1p-10f;
  uint32_t bits = ((exp + 119u) << 23) | (man << 20);
  float v;
  memcpy(&v, &bits, sizeof v);
  return v;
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

// A codebook's vector as codes around 128.
static void vector(block *b, uint32_t at, uint32_t entry, uint32_t type, uint32_t signs) {
  static const uint8_t two_bits[] = {8, 25, 43};
  const int three = type == QG_TYPE_IQ3_XXS || type == QG_TYPE_IQ3_S;
  for (uint32_t i = 0; i < (three ? 4 : 8); ++i) {
    const uint32_t c = three ? entry >> 3 * i & 7 : entry >> 2 * i & 3;
    const int v = !three ? two_bits[c] : type == QG_TYPE_IQ3_S ? (int)(2 * c + 1) : (int)(8 * c + 4 + (c == 7) * 2);
    b->code[at + i] = (uint8_t)(128 + (signs >> i & 1 ? -v : v));
  }
}

// An IQ1 vector of -1, 0 and 1 that is moved by an eighth: codes of an eighth around 128.
static void ternary(block *b, uint32_t at, uint32_t index, int down) {
  for (int i = 0; i < 8; ++i)
    b->code[at + (uint32_t)i] = (uint8_t)(120 + 8 * (qd_grid_iq1[index] >> 2 * i & 3) + (down ? -1 : 1));
}

// Seven signs, and one that makes the number of minuses even.
static uint32_t eighth(uint32_t signs) {
  return signs | (uint32_t)(__builtin_popcount(signs) & 1) << 7;
}

// ggml's sixteen values for IQ4 codes, and MXFP4's doubled, around 128.
static const uint8_t k_iq4[16] = {1,   24,  45,  63,  79,  93,  106, 118,
                                  129, 141, 153, 166, 181, 197, 217, 241};
static const uint8_t k_e2m1[16] = {128, 129, 130, 131, 132, 134, 136, 140,
                                   128, 127, 126, 125, 124, 122, 120, 116};

static uint32_t load16(const uint8_t *p) { return p[0] | (uint32_t)p[1] << 8; }

static void unpack_iq(uint32_t type, const uint8_t *p, block *b) {
  const float d = half(p);
  for (uint32_t v = 0; v < 32; ++v) { // vectors of eight values
    const uint32_t g = v / 2, q = v / 4, k = v % 4;
    uint32_t bits;
    switch (type) {
    case QG_TYPE_IQ4_XS:
      for (uint32_t i = 0; i < 8; ++i) {
        b->code[8 * v + i] = k_iq4[p[8 + 16 * q + (8 * k + i) % 16] >> k / 2 * 4 & 15];
      }
      bits = (p[4 + q / 2] >> q % 2 * 4 & 15) | (load16(p + 2) >> 2 * q & 3) << 4;
      symmetric(b, 16, g, d * (float)((int)bits - 32), 128);
      break;
    case QG_TYPE_IQ3_XXS:
      bits = load16(p + 66 + 4 * q) | load16(p + 68 + 4 * q) << 16;
      vector(b, 8 * v, qd_grid_iq3_xxs[p[2 + 2 * v]], type, eighth(bits >> 7 * k & 127));
      vector(b, 8 * v + 4, qd_grid_iq3_xxs[p[3 + 2 * v]], type, eighth(bits >> 7 * k & 127) >> 4);
      symmetric(b, 16, g, d * (0.25f + 0.5f * (float)(bits >> 28)), 128);
      break;
    case QG_TYPE_IQ3_S:
      bits = (uint32_t)p[66 + q] >> 2 * k;
      vector(b, 8 * v, qd_grid_iq3_s[p[2 + 2 * v] | (bits & 1) << 8], type, p[74 + v]);
      vector(b, 8 * v + 4, qd_grid_iq3_s[p[3 + 2 * v] | (bits & 2) << 7], type, p[74 + v] >> 4u);
      symmetric(b, 16, g, d * (float)(1 + 2 * (p[106 + q / 2] >> q % 2 * 4 & 15)), 128);
      break;
    case QG_TYPE_IQ2_XXS:
      bits = load16(p + 6 + 8 * q) | load16(p + 8 + 8 * q) << 16;
      vector(b, 8 * v, qd_grid_iq2_xxs[p[2 + 8 * q + k]], type, eighth(bits >> 7 * k & 127));
      symmetric(b, 16, g, d * (0.125f + 0.25f * (float)(bits >> 28)), 128);
      break;
    case QG_TYPE_IQ2_XS:
      bits = load16(p + 2 + 2 * v);
      vector(b, 8 * v, qd_grid_iq2_xs[bits & 511], type, eighth(bits >> 9));
      symmetric(b, 16, g, d * (0.125f + 0.25f * (float)(p[66 + g / 2] >> g % 2 * 4 & 15)), 128);
      break;
    case QG_TYPE_IQ2_S:
      vector(b, 8 * v, qd_grid_iq2_s[p[2 + v] | (p[66 + q] >> 2 * k & 3u) << 8], type, p[34 + v]);
      symmetric(b, 16, g, d * (0.125f + 0.25f * (float)(p[74 + g / 2] >> g % 2 * 4 & 15)), 128);
      break;
    case QG_TYPE_IQ1_S:
      bits = load16(p + 34 + 2 * q);
      ternary(b, 8 * v, p[2 + v] | (bits >> 3 * k & 7) << 8, bits >> 15);
      symmetric(b, 16, g, d * (float)(2 * (bits >> 12 & 7) + 1) / 8, 128);
      break;
    default: { // IQ1_M: the block's scale is in four parts, above the small ones
      uint8_t scale[2] = {(uint8_t)(p[49] >> 4 | (p[51] & 240)), (uint8_t)(p[53] >> 4 | (p[55] & 240))};
      bits = p[32 + g] >> 4 * (v % 2);
      ternary(b, 8 * v, p[v] | (bits & 7) << 8, bits & 8);
      bits = load16(p + 48 + g / 4 * 2) >> 3 * (g % 4) & 7;
      symmetric(b, 16, g, half(scale) * (float)(2 * bits + 1) / 8, 128);
    }
    }
  }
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
  case QG_TYPE_Q4_1:
  case QG_TYPE_Q5_1:
  case QG_TYPE_Q5_0: {
    // Five bits: the high ones come first, 32 in a word.
    const int five = type != QG_TYPE_Q4_1, low = type == QG_TYPE_Q5_0 ? 0 : 2;
    const uint8_t *high = p + 2 + low, *q = high + 4 * five;
    for (int i = 0; i < 32; ++i)
      b->code[i] = (uint8_t)((q[i % 16] >> i / 16 * 4 & 15) |
                             (five ? (high[i / 8] >> i % 8 & 1) << 4 : 0));
    symmetric(b, 32, 0, half(p), 16);
    if (low)
      b->bias[0] = half(p + 2);
    break;
  }
  case QG_TYPE_IQ4_NL:
    for (int i = 0; i < 32; ++i)
      b->code[i] = k_iq4[p[2 + i % 16] >> i / 16 * 4 & 15];
    symmetric(b, 32, 0, half(p), 128);
    break;
  case QG_TYPE_MXFP4: // a power of two in one byte, and doubled values
    for (int i = 0; i < 32; ++i)
      b->code[i] = k_e2m1[p[1 + i % 16] >> i / 16 * 4 & 15];
    symmetric(b, 32, 0, ldexpf(1, p[0] - 128), 128);
    break;
  case QG_TYPE_Q2_0:
    for (int i = 0; i < 64; ++i)
      b->code[i] = p[2 + i / 4] >> i % 4 * 2 & 3;
    symmetric(b, 64, 0, half(p), 1);
    break;
  case QG_TYPE_NVFP4: {
    for (int s = 0; s < 4; ++s) {
      for (int j = 0; j < 8; ++j) {
        uint8_t q = p[4 + s * 8 + j];
        b->code[s * 16 + j] = k_e2m1[q & 15u];
        b->code[s * 16 + j + 8] = k_e2m1[q >> 4];
      }
      symmetric(b, 16, (uint32_t)s, ue4m3(p[s]), 128);
    }
    break;
  }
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
  default:
    unpack_iq(type, p, b);
  }
}

int qd_ggml_unpacks(uint32_t type) {
  switch (type) {
  case QG_TYPE_F32: case QG_TYPE_F16: case QG_TYPE_BF16: case QG_TYPE_Q8_0: case QG_TYPE_Q4_0:
  case QG_TYPE_NVFP4: case QG_TYPE_Q2_0: case QG_TYPE_Q2_K: case QG_TYPE_Q3_K: case QG_TYPE_Q4_K: case QG_TYPE_Q5_K:
  case QG_TYPE_Q6_K: case QG_TYPE_IQ4_XS: case QG_TYPE_IQ3_XXS: case QG_TYPE_IQ3_S:
  case QG_TYPE_IQ2_XXS: case QG_TYPE_IQ2_XS: case QG_TYPE_IQ2_S: case QG_TYPE_IQ1_S:
  case QG_TYPE_IQ1_M: case QG_TYPE_Q4_1: case QG_TYPE_Q5_0: case QG_TYPE_Q5_1:
  case QG_TYPE_IQ4_NL: case QG_TYPE_MXFP4:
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
