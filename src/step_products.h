// Row times column products of the decode kernels (src/step_ops.metal,
// src/gemma4_step.metal), for one row or a copied-draft verify block of up to
// eight. A row's arithmetic does not depend on the other rows of its dispatch.
//
// Activations are BF16 between kernels and F32 inside them. A packed weight is
// rebuilt to F16, which rounds it eight times finer than the BF16 of the
// prefill kernels and takes no more registers.
#ifndef QUENCH_STEP_PRODUCTS_H
#define QUENCH_STEP_PRODUCTS_H
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

typedef bfloat B;
typedef vec<B, 4> B4;
#include "ggml_slices.h"

#define STEP_P constant uint *p [[buffer(15)]]
#define STEP_SG uint sg [[simdgroup_index_in_threadgroup]]
#define STEP_LANE uint lane [[thread_index_in_simdgroup]]

// Rows of a verify block, and channels per entry of `squares`.
#define STEP_ROWS 8u
#define STEP_SPAN 16u

// A norm weight; HF exports store it minus one (offset).
static inline float step_weight(device const B *w, uint n, bool offset) {
  float v = float(w[n]);
  return offset ? float(B(1.0f + v)) : v;
}

// 1 / RMS of one row of n channels from its sums of squares.
static inline float step_inverse(device const float *squares, uint row, uint n,
                                 float eps, uint lane) {
  uint count = n / STEP_SPAN;
  device const float *s = squares + row * count;
  float4 t = 0.0f;
  for (uint i = lane * 4u; i < count; i += 128u)
    t += *(device const float4 *)(s + i);
  return rsqrt(simd_sum((t.x + t.y) + (t.z + t.w)) / float(n) + eps);
}

// ---- Row times column products ----------------------------------------------
// One weight column of K channels: BITS 4, 5, 6 or 8, MLX affine codes with a
// scale and bias of type T (BF16 or F16) per group; BITS 0, BF16. `first` is
// where the column starts, in words of `code` (BF16: in runs of 4 channels), so
// 32 bits reach 16 GiB. At 5 and 6 bits it counts runs of 8 channels, which are
// BITS bytes long, and 32 bits reach 4 GiB. BITS from GGML up are the packed
// types of ggml, where it counts weights and there are no tables. One offset
// takes a register where three pointers take six, and the sums of a verify block
// need them.
template <typename T> struct step_column_of {
  device const uint *code;
  device const T *scale, *bias;
  uint first;
};
typedef step_column_of<B> step_column;

// T follows from the tables' type, here and in the functions below.
template <uint BITS, typename T>
static inline step_column_of<T> step_column_at(device const uint *w,
                                               device const T *scales,
                                               device const T *biases, uint n,
                                               uint K) {
  constexpr uint UNIT = BITS >= GGML                             ? 1u
                        : BITS == 3u || BITS == 5u || BITS == 6u ? 8u
                        : BITS                                   ? 32u / BITS
                                                                 : 4u;
  return {w, scales, biases, n * (K / UNIT)};
}

template <uint BITS> struct step_vector { typedef half4 type; };
template <> struct step_vector<0u> { typedef B4 type; };

// The 4 * V channels of a column from channel `at`, which share a group.
template <uint BITS, uint V, typename T, typename W>
static inline void step_weights(step_column_of<T> c, uint at, uint shift,
                                thread W (&v)[V]) {
  if constexpr (BITS == 0u) {
    device const B4 *w = (device const B4 *)c.code + (c.first + at / 4u);
#pragma clang loop unroll(full)
    for (uint i = 0; i < V; ++i)
      v[i] = w[i];
  } else if constexpr (BITS >= GGML) {
    static_assert(V == 4u, "the packed types come 16 at a time");
    Packed16 s = ggml_slice<BITS - GGML>((device const uchar *)c.code, c.first + at);
#pragma clang loop unroll(full)
    for (uint i = 0; i < V; ++i)
      v[i] = W(fma(s.four(i), s.scale, s.bias));
  } else if constexpr (BITS == 3u) {
    uint run = c.first + at / 8u, group = run >> (shift - 3u);
    float4 s = float(c.scale[group]), b = float(c.bias[group]);
    device const uchar *base = (device const uchar *)c.code;
#pragma clang loop unroll(full)
    for (uint i = 0; i < V / 2u; ++i) {
      packed_uchar3 p3 = *(device const packed_uchar3 *)(base + (run + i) * 3u);
      uint bits24 = uint(p3[0]) | (uint(p3[1]) << 8) | (uint(p3[2]) << 16);
      v[2u * i] = W(fma(float4((uint4(bits24) >> uint4(0, 3, 6, 9)) & 7u), s, b));
      v[2u * i + 1u] = W(fma(float4((uint4(bits24) >> uint4(12, 15, 18, 21)) & 7u), s, b));
    }
  } else if constexpr (BITS == 4u) {
    uint word = c.first + at / 8u, group = word >> (shift - 3u);
    float4 s = float(c.scale[group]), b = float(c.bias[group]);
    uint2 w = V == 4u ? *(device const uint2 *)(c.code + word)
                      : uint2(c.code[word], 0u);
#pragma clang loop unroll(full)
    for (uint i = 0; i < V; ++i) {
      uint4 shifts = uint4(0, 4, 8, 12) + 16u * (i & 1u);
      v[i] = W(fma(float4((uint4(w[i / 2u]) >> shifts) & 15u), s, b));
    }
  } else if constexpr (BITS == 5u || BITS == 6u) {
    uint run = c.first + at / 8u, group = run >> (shift - 3u);
    float4 s = float(c.scale[group]), b = float(c.bias[group]);
    constexpr uint MASK = (1u << BITS) - 1u;
    const uint4 step = uint4(0, 1, 2, 3) * BITS;
#pragma clang loop unroll(full)
    for (uint i = 0; i < V / 2u; ++i) {
      // A run starts on a byte, and two words hold its 40 or 48 bits.
      uint byte = (run + i) * BITS, off = (byte & 3u) * 8u;
      uint2 w = uint2(*(device const packed_uint2 *)(c.code + (byte >> 2)));
      uint low = (w.x >> off) | ((w.y << (31u - off)) << 1u);
      uint high = (low >> (4u * BITS)) | ((w.y >> off) << (32u - 4u * BITS));
      v[2u * i] = W(fma(float4((uint4(low) >> step) & MASK), s, b));
      v[2u * i + 1u] = W(fma(float4((uint4(high) >> step) & MASK), s, b));
    }
  } else {
    uint word = c.first + at / 4u, group = word >> (shift - 2u);
    float4 s = float(c.scale[group]), b = float(c.bias[group]);
    uint4 w = V == 4u ? uint4(*(device const packed_uint4 *)(c.code + word))
                      : uint4(*(device const uint2 *)(c.code + word), 0u, 0u);
#pragma clang loop unroll(full)
    for (uint i = 0; i < V; ++i)
      v[i] = W(fma(float4((uint4(w[i]) >> uint4(0, 8, 16, 24)) & 255u), s, b));
  }
}

// This lane's share of x[r, :] . column for every row and column: the products
// of channels 16l .. 16l + 15 of every 512, added in order. One row reads the
// 16 at once; a verify block reads 8 at a time, because its sums need the
// registers, except from the packed types. ROWS is a constant for the same
// reason: a shorter block repeats its last row, and the caller drops the copies.
template <uint BITS, uint ROWS, uint COLS, bool NORM = false, typename T>
static inline void step_dots(device const B *x,
                             thread const step_column_of<T> (&w)[COLS], uint K,
                             uint group, uint rows, uint lane,
                             thread float (&sum)[ROWS][COLS]) {
  constexpr uint V = ROWS == 1u || BITS >= GGML ? 4u : 2u;
  uint shift = ctz(group);
#pragma clang loop unroll(full)
  for (uint r = 0; r < ROWS; ++r)
#pragma clang loop unroll(full)
    for (uint n = 0; n < COLS; ++n)
      sum[r][n] = 0.0f;
  for (uint at = lane * 16u; at < K;
       at += V == 2u && !(at & 8u) ? 8u : 512u - (at & 8u)) {
    typename step_vector<BITS>::type c[COLS][V];
#pragma clang loop unroll(full)
    for (uint n = 0; n < COLS; ++n)
      step_weights<BITS>(w[n], at, shift, c[n]);
#pragma clang loop unroll(full)
    for (uint r = 0; r < ROWS; ++r) {
      device const B4 *xr =
          (device const B4 *)(x + ulong(min(r, rows - 1u)) * K + at);
      float4 v[V];
#pragma clang loop unroll(full)
      for (uint i = 0; i < V; ++i) {
        v[i] = float4(xr[i]);
        if constexpr (NORM && (BITS == GGML + 13u || BITS == GGML + 7u)) {
          // Q5_K and Q5_1 inline their scales. step_input can bind the
          // norm here to avoid rounding x * norm to BF16 before the dot.
          if (group & 2u) {
            float4 norm = float4(((device const B4 *)w[0].scale)[at / 4u + i]);
            v[i] *= (group & 1u) ? float4(B4(norm + 1.0f)) : norm;
          }
        }
      }
#pragma clang loop unroll(full)
      for (uint n = 0; n < COLS; ++n) {
        float s = sum[r][n];
#pragma clang loop unroll(full)
        for (uint i = 0; i < V; ++i) {
          s = fma(v[i].x, float(c[n][i].x), s);
          s = fma(v[i].y, float(c[n][i].y), s);
          s = fma(v[i].z, float(c[n][i].z), s);
          s = fma(v[i].w, float(c[n][i].w), s);
        }
        sum[r][n] = s;
      }
    }
  }
}

static inline float step_silu(float x) { return x / (1.0f + exp(-x)); }

struct step_silu_gate {
  static float apply(float x) { return step_silu(x); }
};

// ---- Gated MLP inputs -----------------------------------------------------------
// y = bf16(ACT::apply(gate) * up), both projections of the same normalized row
// (scaled x and squares). p: K, N, rows, group, eps_bits. OUT outputs per SIMD
// group.
template <typename ACT, uint BITS, uint ROWS, uint OUT, typename T>
static inline void step_glu(device const B *x, device const float *squares,
                            device const uint *gw, device const T *gs,
                            device const T *gb, device const uint *uw,
                            device const T *us, device const T *ub, device B *y,
                            constant uint *p, uint index, uint lane) {
  uint K = p[0], N = p[1], rows = ROWS == 1u ? 1u : p[2];
  uint first = index * OUT;
  if (first >= N)
    return;
  step_column_of<T> c[2u * OUT];
#pragma clang loop unroll(full)
  for (uint n = 0; n < OUT; ++n) {
    c[n] = step_column_at<BITS>(gw, gs, gb, first + n, K);
    c[OUT + n] = step_column_at<BITS>(uw, us, ub, first + n, K);
  }
  float sum[ROWS][2u * OUT];
  step_dots<BITS, ROWS, 2u * OUT, true>(x, c, K, p[3], rows, lane, sum);
#pragma clang loop unroll(full)
  for (uint r = 0; r < ROWS; ++r) {
    float inv = step_inverse(squares, min(r, rows - 1u), K,
                             as_type<float>(p[4]), lane);
#pragma clang loop unroll(full)
    for (uint n = 0; n < OUT; ++n) {
      float gate = simd_sum(sum[r][n]) * inv;
      float up = simd_sum(sum[r][OUT + n]) * inv;
      if (lane == n && r < rows)
        y[ulong(r) * N + first + n] = B(ACT::apply(gate) * up);
    }
  }
}

#endif
