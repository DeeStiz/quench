// Weights in ggml's packed blocks on the GPU, 16 at a time, as a GGUF file stores
// them. Kernels that are templates on the width of MLX's codes take these types as
// widths from GGML up. src/ggml_unpack.c reads the same blocks on the CPU.
#ifndef QUENCH_GGML_SLICES_H
#define QUENCH_GGML_SLICES_H
#include "ggml_types.h"
#include "matrix_blocks.h"

constant uint GGML = 64; // + the type's number in GGUF

struct Packed16 {
  uint4 codes; // one in each byte
  float scale, bias;
  float4 four(uint i) const thread { return float4(as_type<uchar4>(codes[i])); }
  float weight(uint i) const thread {
    return fma(float(as_type<uchar4>(codes[i / 4])[i % 4]), scale, bias);
  }
};
#define X(TYPE, NAME)                                                          \
  template <> struct Slice<GGML + TYPE> {                                      \
    Packed16 packed;                                                           \
    float weight(uint i) const thread { return packed.weight(i); }             \
  };
QD_GGML_TYPES(X)
#undef X

// Blocks start on any even byte.
inline uint4 ggml_load16(device const uchar *at) {
  device const packed_ushort4 *p = (device const packed_ushort4 *)at;
  return uint4(as_type<uint2>(ushort4(p[0])), as_type<uint2>(ushort4(p[1])));
}
inline float ggml_half(device const uchar *at) { return float(*(device const half *)at); }

inline void ggml_symmetric(thread Packed16 &s, float scale, float zero) {
  s.scale = scale, s.bias = -zero * scale;
}

// Q4_K and Q5_K: a 6-bit scale and minimum for each 32 weights.
inline void ggml_scales_6bit(thread Packed16 &s, device const uchar *b, uint g) {
  uint scale = b[4 + g % 4], low = b[8 + g % 4], more = b[12 + g % 4];
  scale = g < 4 ? scale & 63 : (more & 15) | (scale >> 6 << 4);
  low = g < 4 ? low & 63 : more >> 4 | (low >> 6 << 4);
  s.scale = ggml_half(b) * float(scale), s.bias = -ggml_half(b + 2) * float(low);
}

// The 16 weights from index on. The K types keep 256 in a block. Their low bits
// interleave weights that are 32 apart (Q6_K: 64), so 16 neighbours are the same
// bits of 16 bytes in a row.
template <uint TYPE> inline Packed16 ggml_slice(device const uchar *b, uint index) {
  Packed16 s;
  const uint j = index / 16 % 16, side = (j & 1) * 16;
  if (TYPE == 8) {
    b += index / 32 * 34;
    s.codes = ggml_load16(b + 2 + side) ^ 0x80808080u; // from signed
    ggml_symmetric(s, ggml_half(b), 128);
  } else if (TYPE == 2) {
    b += index / 32 * 18;
    s.codes = ggml_load16(b + 2) >> (4 * (j & 1)) & 0x0f0f0f0fu;
    ggml_symmetric(s, ggml_half(b), 8);
  } else if (TYPE == 42) { // 64 weights, four neighbours in a byte
    b += index / 64 * 18;
    uint4 four = uint4(*(device const packed_uchar4 *)(b + 2 + j % 4 * 4));
    s.codes = (four | four << 6 | four << 12 | four << 18) & 0x03030303u;
    ggml_symmetric(s, ggml_half(b), 1);
  } else if (TYPE == 10) {
    b += index / 256 * 84;
    s.codes = ggml_load16(b + 16 + j / 8 * 32 + side) >> (j & 6) & 0x03030303u;
    s.scale = ggml_half(b + 80) * float(b[j] & 15);
    s.bias = -ggml_half(b + 82) * float(b[j] >> 4);
  } else if (TYPE == 11) {
    b += index / 256 * 110;
    s.codes = (ggml_load16(b + 32 + j / 8 * 32 + side) >> (j & 6) & 0x03030303u) |
              (ggml_load16(b + side) >> (j / 2) & 0x01010101u) << 2;
    uint scale = (b[96 + j % 8] >> (j / 8 * 4) & 15) | (b[104 + j % 4] >> (j / 4 * 2) & 3) << 4;
    ggml_symmetric(s, ggml_half(b + 108) * (float(scale) - 32), 4);
  } else if (TYPE == 12) {
    b += index / 256 * 144;
    s.codes = ggml_load16(b + 16 + j / 4 * 32 + side) >> (j / 2 % 2 * 4) & 0x0f0f0f0fu;
    ggml_scales_6bit(s, b, j / 2);
  } else if (TYPE == 13) {
    b += index / 256 * 176;
    s.codes = (ggml_load16(b + 48 + j / 4 * 32 + side) >> (j / 2 % 2 * 4) & 0x0f0f0f0fu) |
              (ggml_load16(b + 16 + side) >> (j / 2) & 0x01010101u) << 4;
    ggml_scales_6bit(s, b, j / 2);
  } else {
    static_assert(TYPE == 14 || TYPE == 13 || TYPE == 12 || TYPE == 11 || TYPE == 10 ||
                  TYPE == 42 || TYPE == 2 || TYPE == 8, "no such type");
    b += index / 256 * 210;
    s.codes = (ggml_load16(b + j / 8 * 64 + j % 4 * 16) >> (j / 4 % 2 * 4) & 0x0f0f0f0fu) |
              (ggml_load16(b + 128 + j / 8 * 32 + side) >> (j & 6) & 0x03030303u) << 4;
    ggml_symmetric(s, ggml_half(b + 208) * float(as_type<char>(uchar(b[192 + j]))), 32);
  }
  return s;
}

#endif
