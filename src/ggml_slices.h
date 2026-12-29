// Weights in ggml's packed blocks on the GPU, 16 at a time, as a GGUF file stores
// them. Kernels that are templates on the width of MLX's codes take these types as
// widths from GGML up. src/ggml_unpack.c reads the same blocks on the CPU.
#ifndef QUENCH_GGML_SLICES_H
#define QUENCH_GGML_SLICES_H
#include "ggml_grids.h"
#include "ggml_types.h"
#include "matrix_blocks.h"

constant uint GGML = 64; // + the type's number in GGUF

struct Packed16 {
  uint4 codes; // one in each byte
  float scale, bias;
  float4 four(uint i) const thread { return float4(as_type<uchar4>(codes[i])); }
  float code(uint i) const thread { return float(as_type<uchar4>(codes[i / 4])[i % 4]); }
  float weight(uint i) const thread { return fma(code(i), scale, bias); }
};
#define X(TYPE, NAME)                                                          \
  template <> struct Slice<GGML + TYPE> {                                      \
    Packed16 packed;                                                           \
    float code(uint i) const thread { return packed.code(i); }                 \
    float weight(uint i) const thread { return packed.weight(i); }             \
    float product(float codes, float inputs) const thread {                    \
      return fma(packed.scale, codes, packed.bias * inputs);                   \
    }                                                                          \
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

// The IQ types: vectors from a codebook with signs, as codes around 128.
inline uint4 ggml_signed(uint4 v, uint signs) {
  uint4 minus = (uint4(signs, signs >> 4, signs >> 8, signs >> 12) & 15) * 0x00204081u & 0x01010101u;
  return ((v ^ minus * 255) + minus) ^ 0x80808080u;
}
// The codebooks with a value to a byte, made when the shaders are built: spreading
// the bits out for every 16 weights was a sixth of a decode step.
template <typename V, uint N> struct Codebook {
  V at[N];
  constant V &operator[](uint i) const constant { return at[i]; }
};
// Four values of 3 bits to an entry. Code c is step * (c + 1/2), and IQ3_XXS adds 2 to
// its last one.
template <uint N>
constexpr Codebook<uint, N> ggml_book3(constant const ushort (&grid)[N], uint step) {
  Codebook<uint, N> book = {};
  for (uint i = 0; i < N; ++i)
    for (uint v = 0; v < 4; ++v) {
      const uint c = grid[i] >> (3 * v) & 7;
      book.at[i] |= (step * c + step / 2 + (step == 8 && c == 7 ? 2 : 0)) << (8 * v);
    }
  return book;
}
// Eight values of 2 bits: 8, 25 or 43.
template <uint N> constexpr Codebook<uint2, N> ggml_book2(constant const ushort (&grid)[N]) {
  Codebook<uint2, N> book = {};
  for (uint i = 0; i < N; ++i) {
    uint low = 0, high = 0;
    for (uint v = 0; v < 4; ++v) {
      const uint a = grid[i] >> (2 * v) & 3, b = grid[i] >> (2 * v + 8) & 3;
      low |= (17 * a + 8 + (a >> 1)) << (8 * v);
      high |= (17 * b + 8 + (b >> 1)) << (8 * v);
    }
    book.at[i] = uint2(low, high);
  }
  return book;
}
constexpr constant auto ggml_iq3_s = ggml_book3(qd_grid_iq3_s, 2);
constexpr constant auto ggml_iq3_xxs = ggml_book3(qd_grid_iq3_xxs, 8);
constexpr constant auto ggml_iq2_xxs = ggml_book2(qd_grid_iq2_xxs);
constexpr constant auto ggml_iq2_xs = ggml_book2(qd_grid_iq2_xs);
constexpr constant auto ggml_iq2_s = ggml_book2(qd_grid_iq2_s);

// 16 codes of 2 bits, one in each byte.
inline uint4 ggml_two_bits(uint a, uint b) {
  uint4 v = uint4(a, a >> 8, b, b >> 8) & 255;
  return (v | v << 6 | v << 12 | v << 18) & 0x03030303u;
}
// Seven signs, and one that makes the number of minuses even.
inline uint ggml_eighth(uint signs) { return signs | (popcount(signs) & 1) << 7; }
inline uint ggml_load16_1(device const uchar *at) { return *(device const ushort *)at; }
inline uint ggml_load32(device const uchar *at) {
  return ggml_load16_1(at) | ggml_load16_1(at + 2) << 16;
}
// Ternary vectors that are moved by an eighth, in codes of an eighth.
inline uint4 ggml_iq1(uint a, uint b, bool down_a, bool down_b) {
  uint4 move = select(uint4(0x79797979u), uint4(0x77777777u), bool4(down_a, down_a, down_b, down_b));
  return ggml_two_bits(a, b) * 8 + move;
}

// 128 plus ggml's sixteen values for IQ4 codes.
constant uchar ggml_iq4[16] = {1,   24,  45,  63,  79,  93,  106, 118,
                               129, 141, 153, 166, 181, 197, 217, 241};
// 128 plus doubled E2M1 values for NVFP4 (cancelled by 0.5x in ggml_ue4m3).
constant uchar ggml_nvfp4[16] = {128, 129, 130, 131, 132, 134, 136, 140,
                                 128, 127, 126, 125, 124, 122, 120, 116};

inline float ggml_ue4m3(uchar x) {
  if (x == 0u || x == 0x7Fu)
    return 0.0f;
  uint exp = (uint(x) >> 3) & 0xFu, man = uint(x) & 7u;
  if (!exp)
    return float(man) * 0x1p-10f;
  return as_type<float>(((exp + 119u) << 23) | (man << 20));
}

// 16 codes of 4 bits, one in each byte, as the values of a table.
inline uint4 ggml_look_up(uint4 c, constant uchar *book) {
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i) {
    uchar4 at = as_type<uchar4>(c[i]);
    c[i] = as_type<uint>(uchar4(book[at.x], book[at.y], book[at.z], book[at.w]));
  }
  return c;
}

// Block: 256 weights in 32 vectors of eight, or 64 of four. j: of 16 weights, with
// vectors v and v + 1, which are k and k + 1 of the 32 weights that share bits.
template <uint TYPE> inline Packed16 ggml_iq_slice(device const uchar *b, uint j) {
  Packed16 s;
  const uint q = j / 2, k = j % 2 * 2, v = j * 2;
  uint bits;
  float scale;
  if (TYPE == 23) {
    s.codes = ggml_look_up(ggml_load16(b + 8 + 16 * q) >> (2 * k) & 0x0f0f0f0fu, ggml_iq4);
    bits = (b[4 + q / 2] >> (q % 2 * 4) & 15) | (ggml_load16_1(b + 2) >> (2 * q) & 3) << 4;
    scale = float(bits) - 32;
  } else if (TYPE == 18) {
    bits = ggml_load32(b + 66 + 4 * q);
    s.codes = ggml_signed(uint4(ggml_iq3_xxs[b[2 + 2 * v]], ggml_iq3_xxs[b[3 + 2 * v]],
                                ggml_iq3_xxs[b[4 + 2 * v]], ggml_iq3_xxs[b[5 + 2 * v]]),
                          ggml_eighth(bits >> (7 * k) & 127) |
                              ggml_eighth(bits >> (7 * k + 7) & 127) << 8);
    scale = 0.25f + 0.5f * float(bits >> 28);
  } else if (TYPE == 21) {
    bits = uint(b[66 + q]) >> (2 * k);
    s.codes = ggml_signed(uint4(ggml_iq3_s[b[2 + 2 * v] | (bits & 1) << 8],
                                ggml_iq3_s[b[3 + 2 * v] | (bits & 2) << 7],
                                ggml_iq3_s[b[4 + 2 * v] | (bits & 4) << 6],
                                ggml_iq3_s[b[5 + 2 * v] | (bits & 8) << 5]),
                          ggml_load16_1(b + 74 + v));
    scale = 1 + 2 * float(b[106 + q / 2] >> (q % 2 * 4) & 15);
  } else if (TYPE == 16) {
    bits = ggml_load32(b + 6 + 8 * q);
    s.codes = ggml_signed(uint4(ggml_iq2_xxs[b[2 + 8 * q + k]], ggml_iq2_xxs[b[3 + 8 * q + k]]),
                          ggml_eighth(bits >> (7 * k) & 127) |
                              ggml_eighth(bits >> (7 * k + 7) & 127) << 8);
    scale = 0.125f + 0.25f * float(bits >> 28);
  } else if (TYPE == 17) {
    uint first = ggml_load16_1(b + 2 + 2 * v), second = ggml_load16_1(b + 4 + 2 * v);
    s.codes = ggml_signed(uint4(ggml_iq2_xs[first & 511], ggml_iq2_xs[second & 511]),
                          ggml_eighth(first >> 9) | ggml_eighth(second >> 9) << 8);
    scale = 0.125f + 0.25f * float(b[66 + q] >> (j % 2 * 4) & 15);
  } else if (TYPE == 22) {
    bits = uint(b[66 + q]) >> (2 * k);
    s.codes = ggml_signed(uint4(ggml_iq2_s[b[2 + v] | (bits & 3) << 8],
                                ggml_iq2_s[b[3 + v] | (bits & 12) << 6]), ggml_load16_1(b + 34 + v));
    scale = 0.125f + 0.25f * float(b[74 + q] >> (j % 2 * 4) & 15);
  } else if (TYPE == 19) {
    bits = ggml_load16_1(b + 34 + 2 * q);
    s.codes = ggml_iq1(qd_grid_iq1[b[2 + v] | (bits >> (3 * k) & 7) << 8],
                       qd_grid_iq1[b[3 + v] | (bits >> (3 * k + 3) & 7) << 8], bits >> 15, bits >> 15);
    scale = 0.125f * float(2 * (bits >> 12 & 7) + 1);
  } else { // IQ1_M: the block's scale is in four parts, above the small ones
    static_assert(TYPE == 29 || TYPE == 23 || TYPE == 22 || TYPE == 21 || TYPE == 19 ||
                  (TYPE >= 16 && TYPE <= 18), "no such type");
    bits = b[32 + j];
    s.codes = ggml_iq1(qd_grid_iq1[b[v] | (bits & 7) << 8], qd_grid_iq1[b[v + 1] | (bits & 112) << 4],
                       bits & 8, bits & 128);
    uint block = (b[49] >> 4) | (b[51] & 240) | (b[53] >> 4 | (b[55] & 240u)) << 8;
    bits = ggml_load16_1(b + 48 + j / 4 * 2) >> (3 * (j % 4)) & 7;
    ggml_symmetric(s, float(as_type<half>(ushort(block))) * 0.125f * float(2 * bits + 1), 128);
    return s;
  }
  ggml_symmetric(s, ggml_half(b) * scale, 128);
  return s;
}

// The 16 weights from index on. The K types keep 256 in a block. Their low bits
// interleave weights that are 32 apart (Q6_K: 64), so 16 neighbours are the same
// bits of 16 bytes in a row.
template <uint TYPE> inline Packed16 ggml_slice(device const uchar *b, uint index) {
  constexpr uint iq_bytes = TYPE == 16 ? 66 : TYPE == 17 ? 74 : TYPE == 18 ? 98 : TYPE == 19 ? 50
                          : TYPE == 21 ? 110 : TYPE == 22 ? 82 : TYPE == 23 ? 136 : TYPE == 29 ? 56 : 0;
  if constexpr (iq_bytes > 0)
    return ggml_iq_slice<TYPE>(b + index / 256 * iq_bytes, index / 16 % 16);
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
  } else if (TYPE == 3 || TYPE == 6 || TYPE == 7) {
    constexpr uint high = TYPE == 6 ? 2 : 4, low = TYPE == 3 ? 4 : high + 4;
    b += index / 32 * (low + 16);
    s.codes = ggml_load16(b + low) >> (4 * (j & 1)) & 0x0f0f0f0fu;
    if (TYPE != 3) { // the fifth bits, 16 in a half-word
      uint bits = ggml_load16_1(b + high + 2 * (j & 1));
      s.codes |= (uint4(bits, bits >> 4, bits >> 8, bits >> 12) & 15) * 0x00204081u << 4 & 0x10101010u;
    }
    ggml_symmetric(s, ggml_half(b), 16);
    if (TYPE != 6)
      s.bias = ggml_half(b + 2);
  } else if (TYPE == 20) {
    b += index / 32 * 18;
    s.codes = ggml_look_up(ggml_load16(b + 2) >> (4 * (j & 1)) & 0x0f0f0f0fu, ggml_iq4);
    ggml_symmetric(s, ggml_half(b), 128);
  } else if (TYPE == 39) { // 17 bytes, so any of them can start on an odd one
    b += index / 32 * 17;
    device const packed_uchar4 *q = (device const packed_uchar4 *)(b + 1);
    uint4 c = uint4(as_type<uint>(uchar4(q[0])), as_type<uint>(uchar4(q[1])),
                    as_type<uint>(uchar4(q[2])), as_type<uint>(uchar4(q[3])));
    s.codes = ggml_look_up(c >> (4 * (j & 1)) & 0x0f0f0f0fu, ggml_nvfp4);
    ggml_symmetric(s, as_type<float>(uint(max(int(b[0]) - 1, 0)) << 23), 128); // 2^(e - 128)
  } else if (TYPE == 40) { // NVFP4: 64 weights in 4 sub-blocks of 16 (36 bytes)
    b += index / 64 * 36;
    uint sub = j & 3u;
    device const uchar *q = b + 4 + sub * 8;
    uchar4 c0 = uchar4(ggml_nvfp4[q[0] & 15], ggml_nvfp4[q[1] & 15],
                       ggml_nvfp4[q[2] & 15], ggml_nvfp4[q[3] & 15]);
    uchar4 c1 = uchar4(ggml_nvfp4[q[4] & 15], ggml_nvfp4[q[5] & 15],
                       ggml_nvfp4[q[6] & 15], ggml_nvfp4[q[7] & 15]);
    uchar4 c2 = uchar4(ggml_nvfp4[q[0] >> 4], ggml_nvfp4[q[1] >> 4],
                       ggml_nvfp4[q[2] >> 4], ggml_nvfp4[q[3] >> 4]);
    uchar4 c3 = uchar4(ggml_nvfp4[q[4] >> 4], ggml_nvfp4[q[5] >> 4],
                       ggml_nvfp4[q[6] >> 4], ggml_nvfp4[q[7] >> 4]);
    s.codes = uint4(as_type<uint>(c0), as_type<uint>(c1),
                    as_type<uint>(c2), as_type<uint>(c3));
    ggml_symmetric(s, ggml_ue4m3(b[sub]), 128);
  } else if (TYPE == 100) { // the same codes in file order, after four F16 scales
    b += index / 64 * 40;
    device const uchar *q = b + 8 + (j & 3u) * 8;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
      s.codes[i] = as_type<uint>(uchar4(ggml_nvfp4[q[2 * i] & 15], ggml_nvfp4[q[2 * i] >> 4],
                                        ggml_nvfp4[q[2 * i + 1] & 15], ggml_nvfp4[q[2 * i + 1] >> 4]));
    ggml_symmetric(s, ggml_half(b + (j & 3u) * 2) * 0x1p-11f, 128);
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
    static_assert(iq_bytes || TYPE == 14 || TYPE == 13 || TYPE == 12 || TYPE == 11 || TYPE == 10 ||
                  TYPE == 40 || TYPE == 42 || TYPE == 2 || TYPE == 8 || TYPE == 3 || TYPE == 6 ||
                  TYPE == 7 || TYPE == 20 || TYPE == 39 || TYPE == 100, "no such type");
    b += index / 256 * 210;
    s.codes = (ggml_load16(b + j / 8 * 64 + j % 4 * 16) >> (j / 4 % 2 * 4) & 0x0f0f0f0fu) |
              (ggml_load16(b + 128 + j / 8 * 32 + side) >> (j & 6) & 0x03030303u) << 4;
    ggml_symmetric(s, ggml_half(b + 208) * float(as_type<char>(uchar(b[192 + j]))), 32);
  }
  return s;
}

// Byte size of n contiguous weights in ggml's packed layout (n % block == 0).
template <uint TYPE> inline ulong ggml_bytes(ulong n) {
  constexpr ulong blk = TYPE < 10 || TYPE == 20 || TYPE == 39 ? 32
                      : TYPE == 40 || TYPE == 42 || TYPE == 100 ? 64 : 256;
  constexpr ulong sz = TYPE == 2 ? 18 : TYPE == 8 ? 34 : TYPE == 10 ? 84 : TYPE == 11 ? 110
                     : TYPE == 12 ? 144 : TYPE == 13 ? 176 : TYPE == 14 ? 210
                     : TYPE == 40 ? 36 : TYPE == 100 ? 40 : TYPE == 42 ? 18 : TYPE == 16 ? 66 : TYPE == 17 ? 74
                     : TYPE == 18 ? 98 : TYPE == 19 ? 50 : TYPE == 21 ? 110 : TYPE == 22 ? 82
                     : TYPE == 23 ? 136 : TYPE == 3 ? 20 : TYPE == 6 ? 22 : TYPE == 7 ? 24
                     : TYPE == 20 ? 18 : TYPE == 39 ? 17 : 56;
  static_assert(TYPE == 2 || TYPE == 3 || (TYPE >= 6 && TYPE <= 8) || (TYPE >= 10 && TYPE <= 14) ||
                (TYPE >= 16 && TYPE <= 19) || (TYPE >= 20 && TYPE <= 23) ||
                TYPE == 29 || TYPE == 39 || TYPE == 40 || TYPE == 42 || TYPE == 100, "no such type");
  return (n / blk) * sz;
}

// 16 weights of either kind.
template <uint BITS, typename TABLE>
inline Slice<BITS> fetch_slice(device const FileWord *codes,
                               device const TABLE *scales,
                               device const TABLE *biases, uint index,
                               uint group) {
  Slice<BITS> slice;
  if constexpr (BITS >= GGML) {
    slice.packed = ggml_slice<BITS - GGML>((device const uchar *)codes, index);
  } else {
    affine_load16<BITS>((device const uchar *)codes + index / 16 * (2 * BITS), slice.raw);
    slice.scale = scales[index >> ctz(group)];
    slice.bias = biases[index >> ctz(group)];
  }
  return slice;
}

#endif
