// Row kernels for the MLX affine formats that stages.metal does not cover:
// 5 and 6-bit codes, F16 scales and biases at every width, and the types of GGUF
// files, which are widths from GGML up. Then the token embedding for every format.
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;
typedef bfloat B;
typedef bfloat4 B4;
#include "ggml_slices.h"

// One SIMD group computes R output channels of N input rows, and each lane
// owns 16 consecutive inputs of every 512. For each row the order of the
// additions depends on neither R nor N, so a row gets the same bits whether
// it is decoded alone or verified with others. They are the 4-bit order of
// affine_rows_dot in stages.metal.
// p: k (% 16), n (% (R * SIMD groups)), bits, group (a power of two, >= 16).
// Grid n / (R * SIMD groups), width 32 * SIMD groups.
template <uint BITS, typename TABLE, uint R, uint N>
kernel void affine_rows(device const bfloat *x, device const uchar *codes,
                        device const TABLE *scales, device const TABLE *biases,
                        device bfloat *out, constant uint *p [[buffer(15)]],
                        uint g [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint sgs [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], n = p[1];
  uint first = (g * sgs + sg) * R;
  if (first >= n)
    return;
  float sum[R][N];
  for (uint r = 0; r < R; ++r)
    for (uint t = 0; t < N; ++t)
      sum[r][t] = 0;
  for (uint start = lane * 16; start < k; start += 512) {
    float v[16][N], total[N];
#pragma clang loop unroll(full)
    for (uint t = 0; t < N; ++t) {
      total[t] = 0;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 16; i += 4) {
        float4 a = float4(*(device const bfloat4 *)(x + t * k + start + i));
        v[i][t] = a.x;
        v[i + 1][t] = a.y;
        v[i + 2][t] = a.z;
        v[i + 3][t] = a.w;
        total[t] += ((a.x + a.y) + a.z) + a.w;
      }
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) {
      uint at = (first + r) * k + start;
      Slice<BITS> w = fetch_slice<BITS>((device const FileWord *)codes, scales, biases, at, p[3]);
      float dot[N];
#pragma clang loop unroll(full)
      for (uint t = 0; t < N; ++t)
        dot[t] = 0;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 16; i += 4) {
        float4 c;
        if constexpr (BITS >= GGML && N > 1) {
          // Each byte becomes the low fraction bits of 1024 + its code.
          uint word = w.packed.codes[i / 4];
          half2 even = as_type<half2>((word & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
          half2 odd = as_type<half2>(((word >> 8) & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
          c = float4(even.x, odd.x, even.y, odd.y);
        } else {
          c = float4(w.code(i), w.code(i + 1), w.code(i + 2), w.code(i + 3));
        }
#pragma clang loop unroll(full)
        for (uint t = 0; t < N; ++t) {
          float part = v[i][t] * c.x;
          part = fma(v[i + 1][t], c.y, part);
          part = fma(v[i + 2][t], c.z, part);
          part = fma(v[i + 3][t], c.w, part);
          dot[t] += part;
        }
      }
#pragma clang loop unroll(full)
      for (uint t = 0; t < N; ++t)
        sum[r][t] += w.product(dot[t], total[t]);
    }
  }
  for (uint r = 0; r < R; ++r)
    for (uint t = 0; t < N; ++t) {
      float value = simd_sum(sum[r][t]);
      if (!lane)
        // Packed projections may share a row (NemoChonk GDP Q/K/V).
        out[BITS >= GGML && p[4] ? t * p[4] + p[5] + first + r
                                  : t * n + first + r] = bfloat(value);
    }
}

#define AFFINE_ROWS(NAME, BITS, TABLE, R, N)                                     \
  template [[host_name(NAME)]] kernel void affine_rows<BITS, TABLE, R, N>(       \
      device const bfloat *, device const uchar *, device const TABLE *,         \
      device const TABLE *, device bfloat *, constant uint *, uint, uint, uint,  \
      uint);
// One row fills four SIMD groups of four channels, more rows two of two
// (qd_affine_rows in affine_format.c).
#define AFFINE_FORMAT(BITS, TABLE, SUFFIX) AFFINE_KERNELS("q" #BITS, BITS, TABLE, SUFFIX)
#define AFFINE_KERNELS(NAME, BITS, TABLE, SUFFIX)                                \
  AFFINE_ROWS("affine_vector_rows_" NAME "_r4" SUFFIX, BITS, TABLE, 4, 1)        \
  AFFINE_ROWS("affine_vector_n_2_" NAME "_r2" SUFFIX, BITS, TABLE, 2, 2)         \
  AFFINE_ROWS("affine_vector_three_" NAME "_r2" SUFFIX, BITS, TABLE, 2, 3)       \
  AFFINE_ROWS("affine_vector_four_" NAME "_r2" SUFFIX, BITS, TABLE, 2, 4)        \
  AFFINE_ROWS("affine_vector_n_5_" NAME "_r2" SUFFIX, BITS, TABLE, 2, 5)         \
  AFFINE_ROWS("affine_vector_n_6_" NAME "_r2" SUFFIX, BITS, TABLE, 2, 6)         \
  AFFINE_ROWS("affine_vector_n_7_" NAME "_r2" SUFFIX, BITS, TABLE, 2, 7)         \
  AFFINE_ROWS("affine_vector_n_8_" NAME "_r2" SUFFIX, BITS, TABLE, 2, 8)
AFFINE_FORMAT(3, FileBF16, "")
AFFINE_FORMAT(5, FileBF16, "")
AFFINE_FORMAT(6, FileBF16, "")
AFFINE_FORMAT(3, FileF16, "_f16")
AFFINE_FORMAT(4, FileF16, "_f16")
AFFINE_FORMAT(5, FileF16, "_f16")
AFFINE_FORMAT(6, FileF16, "_f16")
AFFINE_FORMAT(8, FileF16, "_f16")
#define X(TYPE, NAME) AFFINE_KERNELS(#NAME, GGML + TYPE, FileBF16, "")
QD_GGML_TYPES(X)
#undef X

// Non-uniform 4-bit LUT4 row kernels: w = scale * lut[q] + bias.
template <typename TABLE, uint R, uint N>
kernel void affine_lut4_rows(device const bfloat *x, device const uchar *codes,
                             device const TABLE *scales, device const TABLE *biases,
                             device const TABLE *lut, device bfloat *out,
                             constant uint *p [[buffer(15)]],
                             uint g [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint sgs [[simdgroups_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], n = p[1], group_shift = ctz(p[3]);
  uint first = (g * sgs + sg) * R;
  if (first >= n)
    return;
  float book[16];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i)
    book[i] = float(lut[i]);
  float sum[R][N];
  for (uint r = 0; r < R; ++r)
    for (uint t = 0; t < N; ++t)
      sum[r][t] = 0;
  for (uint start = lane * 16; start < k; start += 512) {
    float v[16][N], total[N];
#pragma clang loop unroll(full)
    for (uint t = 0; t < N; ++t) {
      total[t] = 0;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 16; i += 4) {
        float4 a = float4(*(device const bfloat4 *)(x + t * k + start + i));
        v[i][t] = a.x;
        v[i + 1][t] = a.y;
        v[i + 2][t] = a.z;
        v[i + 3][t] = a.w;
        total[t] += ((a.x + a.y) + a.z) + a.w;
      }
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) {
      uint at = (first + r) * k + start;
      uint2 raw = uint2(*(device const FileWord *)(codes + (at >> 1)),
                        *(device const FileWord *)(codes + (at >> 1) + 4u));
      float sc = float(scales[at >> group_shift]), bi = float(biases[at >> group_shift]);
      float dot[N];
#pragma clang loop unroll(full)
      for (uint t = 0; t < N; ++t)
        dot[t] = 0;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 16; i += 4) {
        uint shift = (i & 7u) * 4u;
        uint w = raw[i >> 3] >> shift;
        float4 c = float4(book[w & 15u], book[(w >> 4) & 15u], book[(w >> 8) & 15u],
                          book[(w >> 12) & 15u]);
#pragma clang loop unroll(full)
        for (uint t = 0; t < N; ++t) {
          float part = v[i][t] * c.x;
          part = fma(v[i + 1][t], c.y, part);
          part = fma(v[i + 2][t], c.z, part);
          part = fma(v[i + 3][t], c.w, part);
          dot[t] += part;
        }
      }
#pragma clang loop unroll(full)
      for (uint t = 0; t < N; ++t)
        sum[r][t] += fma(sc, dot[t], bi * total[t]);
    }
  }
  for (uint r = 0; r < R; ++r)
    for (uint t = 0; t < N; ++t) {
      float value = simd_sum(sum[r][t]);
      if (!lane)
        out[t * n + first + r] = bfloat(value);
    }
}

#define AFFINE_LUT4(NAME, TABLE, R, N)                                           \
  template [[host_name(NAME)]] kernel void affine_lut4_rows<TABLE, R, N>(        \
      device const bfloat *, device const uchar *, device const TABLE *,         \
      device const TABLE *, device const TABLE *, device bfloat *,               \
      constant uint *, uint, uint, uint, uint);
#define AFFINE_LUT4_KERNELS(TABLE, SUFFIX)                                       \
  AFFINE_LUT4("affine_vector_rows_lut4_r4" SUFFIX, TABLE, 4, 1)                  \
  AFFINE_LUT4("affine_vector_n_2_lut4_r2" SUFFIX, TABLE, 2, 2)                   \
  AFFINE_LUT4("affine_vector_three_lut4_r2" SUFFIX, TABLE, 2, 3)                 \
  AFFINE_LUT4("affine_vector_four_lut4_r2" SUFFIX, TABLE, 2, 4)                  \
  AFFINE_LUT4("affine_vector_n_5_lut4_r2" SUFFIX, TABLE, 2, 5)                   \
  AFFINE_LUT4("affine_vector_n_6_lut4_r2" SUFFIX, TABLE, 2, 6)                   \
  AFFINE_LUT4("affine_vector_n_7_lut4_r2" SUFFIX, TABLE, 2, 7)                   \
  AFFINE_LUT4("affine_vector_n_8_lut4_r2" SUFFIX, TABLE, 2, 8)
AFFINE_LUT4_KERNELS(FileBF16, "")
AFFINE_LUT4_KERNELS(FileF16, "_f16")
#undef AFFINE_LUT4_KERNELS
#undef AFFINE_LUT4

static inline float affine_table(device const packed_uchar2 *table, uint i, bool f16) {
  ushort raw = as_type<ushort>(uchar2(table[i]));
  return f16 ? float(as_type<half>(raw)) : float(as_type<bfloat>(raw));
}

// Column c of a row: a little-endian bit stream of codes at any byte.
static inline float affine_weight(device const uchar *codes,
                                  device const packed_uchar2 *scales,
                                  device const packed_uchar2 *biases, uint c,
                                  uint bits, uint group_shift, bool f16) {
  uint bit = c * bits, shift = bit & 7u;
  uint value = codes[bit >> 3];
  if (shift + bits > 8u)
    value |= uint(codes[(bit >> 3) + 1u]) << 8;
  value = (value >> shift) & ((1u << bits) - 1u);
  uint i = c >> group_shift;
  return fma(float(value), affine_table(scales, i, f16), affine_table(biases, i, f16));
}

// Rows of a matrix by token ID, with or without a weightless RMSNorm.
// p: k, rows, eps_bits (0 skips the norm), code bits, group (a power of two),
// 1 for F16 scales and biases (0: BF16). Grid (1, rows), width 256. The norm
// sees the FP32 weights, so a value is rounded once. ID 0xffffffff leaves its
// row alone: image and audio features are already there.
kernel void affine_embed(device const uint *ids, device const uchar *codes,
                         device const packed_uchar2 *scales,
                         device const packed_uchar2 *biases, device bfloat *out,
                         constant uint *p [[buffer(15)]],
                         uint3 g [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], bits = p[3], group_shift = ctz(p[4]);
  bool f16 = p[5] != 0u;
  if (ids[g.y] == 0xffffffffu)
    return;
  ulong token = ids[g.y];
  codes += token * (k / 8u * bits);
  scales += token * (k >> group_shift);
  biases += token * (k >> group_shift);
  out += ulong(g.y) * k;
  float squares = 0.0f;
  for (uint c = tid; c < k; c += 256u) {
    float v = affine_weight(codes, scales, biases, c, bits, group_shift, f16);
    if (!p[2])
      out[c] = bfloat(v);
    squares = fma(v, v, squares);
  }
  if (!p[2])
    return;
  threadgroup float sums[8];
  squares = simd_sum(squares);
  if (!lane)
    sums[sg] = squares;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < 8u; ++i)
    total += sums[i];
  float inverse = rsqrt(total / float(k) + as_type<float>(p[2]));
  for (uint c = tid; c < k; c += 256u)
    out[c] = bfloat(affine_weight(codes, scales, biases, c, bits, group_shift, f16) * inverse);
}

// The same for the types of GGUF files, 16 weights at a time and without the norm.
template <uint BITS>
kernel void affine_embed_packed(device const uint *ids, device const uchar *codes,
                                device const FileBF16 *scales, device const FileBF16 *biases,
                                device bfloat *out, constant uint *p [[buffer(15)]],
                                uint3 g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  uint k = p[0], token = ids[g.y];
  if (token == 0xffffffffu)
    return;
  for (uint c = tid * 16; c < k; c += 256 * 16) {
    Slice<BITS> w = fetch_slice<BITS>((device const FileWord *)codes, scales, biases, token * k + c, p[4]);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      out[ulong(g.y) * k + c + i] = bfloat(w.weight(i));
  }
}
#define X(TYPE, NAME)                                                            \
  template [[host_name("affine_embed_" #NAME)]] kernel void                      \
  affine_embed_packed<GGML + TYPE>(device const uint *, device const uchar *,    \
      device const FileBF16 *, device const FileBF16 *, device bfloat *,         \
      constant uint *, uint3, uint);
QD_GGML_TYPES(X)
#undef X
