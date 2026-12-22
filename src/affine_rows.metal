// Row kernels for the MLX affine formats that stages.metal does not cover:
// 5 and 6-bit codes, and F16 scales and biases at every width.
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;
#include "file_affine.h"

// Codes of 16 consecutive weights, a little-endian bit stream of 2 * BITS
// bytes. The last word of a 5-bit block has only two bytes left to read.
template <uint BITS>
inline void load_codes(device const uchar *at, thread uint (&raw)[(BITS + 1) / 2]) {
#pragma clang loop unroll(full)
  for (uint i = 0; i < BITS / 2; ++i)
    raw[i] = *(device const FileWord *)(at + 4 * i);
  if constexpr (BITS % 2)
    raw[BITS / 2] = as_type<ushort>(uchar2(*(device const packed_uchar2 *)(at + 4 * (BITS / 2))));
}

template <uint BITS>
inline float code(thread const uint *raw, uint i) {
  uint bit = BITS * i, word = bit / 32, shift = bit % 32;
  uint value = raw[word] >> shift;
  if (shift + BITS > 32)
    value |= raw[word + 1] << (32 - shift);
  return float(value & ((1u << BITS) - 1));
}

// One SIMD group computes R output channels of N input rows, and each lane
// owns 16 consecutive inputs of every 512. For each row the order of the
// additions depends on neither R nor N, so a row gets the same bits whether
// it is decoded alone or verified with others. They are the 4-bit order of
// affine_rows_dot in stages.metal.
// p: k (% 512), n (% (R * SIMD groups)), bits, group (a power of two, >= 16).
// Grid n / (R * SIMD groups), width 32 * SIMD groups.
template <uint BITS, typename TABLE, uint R, uint N>
kernel void affine_rows(device const bfloat *x, device const uchar *codes,
                        device const TABLE *scales, device const TABLE *biases,
                        device bfloat *out, constant uint *p [[buffer(15)]],
                        uint g [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint sgs [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], n = p[1], group_shift = ctz(p[3]);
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
      uint raw[(BITS + 1) / 2];
      load_codes<BITS>(codes + at / 16 * (2 * BITS), raw);
      float dot[N];
#pragma clang loop unroll(full)
      for (uint t = 0; t < N; ++t)
        dot[t] = 0;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 16; i += 4) {
        float c0 = code<BITS>(raw, i), c1 = code<BITS>(raw, i + 1);
        float c2 = code<BITS>(raw, i + 2), c3 = code<BITS>(raw, i + 3);
#pragma clang loop unroll(full)
        for (uint t = 0; t < N; ++t) {
          float part = v[i][t] * c0;
          part = fma(v[i + 1][t], c1, part);
          part = fma(v[i + 2][t], c2, part);
          part = fma(v[i + 3][t], c3, part);
          dot[t] += part;
        }
      }
      uint at_group = at >> group_shift;
      float scale = scales[at_group], bias = biases[at_group];
#pragma clang loop unroll(full)
      for (uint t = 0; t < N; ++t)
        sum[r][t] += fma(scale, dot[t], bias * total[t]);
    }
  }
  for (uint r = 0; r < R; ++r)
    for (uint t = 0; t < N; ++t) {
      float value = simd_sum(sum[r][t]);
      if (!lane)
        out[t * n + first + r] = bfloat(value);
    }
}

#define AFFINE_ROWS(NAME, BITS, TABLE, R, N)                                     \
  template [[host_name(NAME)]] kernel void affine_rows<BITS, TABLE, R, N>(       \
      device const bfloat *, device const uchar *, device const TABLE *,         \
      device const TABLE *, device bfloat *, constant uint *, uint, uint, uint,  \
      uint);
// One row fills four SIMD groups of four channels, more rows two of two
// (qd_affine_project in affine_format.c).
#define AFFINE_FORMAT(BITS, TABLE, SUFFIX)                                       \
  AFFINE_ROWS("affine_vector_rows_q" #BITS "_r4" SUFFIX, BITS, TABLE, 4, 1)      \
  AFFINE_ROWS("affine_vector_n_2_q" #BITS "_r2" SUFFIX, BITS, TABLE, 2, 2)       \
  AFFINE_ROWS("affine_vector_three_q" #BITS "_r2" SUFFIX, BITS, TABLE, 2, 3)     \
  AFFINE_ROWS("affine_vector_four_q" #BITS "_r2" SUFFIX, BITS, TABLE, 2, 4)      \
  AFFINE_ROWS("affine_vector_n_5_q" #BITS "_r2" SUFFIX, BITS, TABLE, 2, 5)
AFFINE_FORMAT(5, FileBF16, "")
AFFINE_FORMAT(6, FileBF16, "")
AFFINE_FORMAT(4, FileF16, "_f16")
AFFINE_FORMAT(5, FileF16, "_f16")
AFFINE_FORMAT(6, FileF16, "_f16")
AFFINE_FORMAT(8, FileF16, "_f16")
