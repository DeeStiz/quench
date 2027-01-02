// Causal attention over the cached prefix for rows that see every block.
//
// The tiling follows attention_nax_dsplit in MLX 0.32.5
// (mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h,
// Copyright © 2024-26 Apple Inc., MIT License; see THIRD_PARTY_NOTICES.md).
// A threadgroup takes 64 query rows of one head. Each simdgroup owns 16 rows
// and half of the 256 channels, keeps its query slice and output accumulators
// in registers, and runs 16x32x16 multiply-accumulates over 32-key blocks.
// The two channel halves exchange their partial scores once per block.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>
#include <metal_tensor>
#include "mpp_accumulator.h"
using namespace metal;
using namespace mpp::tensor_ops;
typedef bfloat B;
typedef vec<B, 4> B4;
typedef vec<B, 8> B8;
typedef vec<float, 8> F8;

#ifdef QD_LINEAR_TILES
// Layout-independent MPP dense attention: stages Q, K, V in threadgroup memory
// and uses tensor_inline + matmul2d + get_multidimensional_index() with zero
// opaque lane assumptions (Apple10/11+ safe).
template <bool split>
inline void dense_attention_linear(device const B *query, device const B *keys,
                                   device const B *values, device float *partial,
                                   constant uint *p, uint3 g, uint lane, uint sg,
                                   threadgroup B (&kv_sh)[2][32 * 32],
                                   threadgroup B (&q_sh)[4][2][16 * 32],
                                   threadgroup float (&s_sh)[4][2][16 * 32]) {
  uint past = p[0], count = p[1], total = past + count;
  uint stride = p[2] ? p[2] : total;
  uint head = g.x, kv = head / 8u, group = sg / 2u, side = sg % 2u;
  uint row0 = g.y * 64u + group * 16u;
  uint limit = min(total, past + min(count, g.y * 64u + 64u));
  uint first_key = split ? g.z * p[3] * 32u : 0u;
  if (split)
    limit = min(limit, (g.z + 1u) * p[3] * 32u);
  uint ch_base = side * 128u;
  device const B *kbase = keys + ulong(kv) * stride * 256u + ch_base;
  device const B *vbase = values + ulong(kv) * stride * 256u + ch_base;

  using t_q = tensor<threadgroup B, extents<int, 32, 16>, tensor_inline>;
  using t_k = tensor<threadgroup B, extents<int, 32, 32>, tensor_inline>;
  using t_p = tensor<threadgroup float, extents<int, 32, 16>, tensor_inline>;
  t_q tq(q_sh[group][side], extents<int, 32, 16>());
  t_k tkv(kv_sh[side], extents<int, 32, 32>());
  t_p tp(s_sh[group][0], extents<int, 32, 16>());
  constexpr auto score_spec = matmul2d_descriptor(
      16, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto value_spec = matmul2d_descriptor(
      16, 32, 32, false, false, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<score_spec, execution_simdgroup> score_op;
  matmul2d<value_spec, execution_simdgroup> value_op;
  auto out0 = value_op.template get_destination_cooperative_tensor<t_p, t_k, float>();
  auto out1 = value_op.template get_destination_cooperative_tensor<t_p, t_k, float>();
  auto out2 = value_op.template get_destination_cooperative_tensor<t_p, t_k, float>();
  auto out3 = value_op.template get_destination_cooperative_tensor<t_p, t_k, float>();
#pragma clang loop unroll(full)
  for (uint i = 0; i < out0.get_capacity(); ++i)
    if (out0.is_valid_element(i))
      out0[i] = out1[i] = out2[i] = out3[i] = 0.f;

  float largest[16], denom[16], rescale[16];
#pragma clang loop unroll(full)
  for (uint r = 0; r < 16u; ++r) {
    largest[r] = -INFINITY;
    denom[r] = 0.f;
  }

  for (uint first = first_key; first < limit; first += 32u) {
    auto sc = score_op.template get_destination_cooperative_tensor<t_q, t_k, float>();
#pragma clang loop unroll(full)
    for (uint i = 0; i < sc.get_capacity(); ++i)
      if (sc.is_valid_element(i))
        sc[i] = 0.f;

    for (uint d = 0; d < 4u; ++d) {
      uint ch = d * 32u;
      // 4 row-groups cooperatively load 32 keys x 32 channels (8 keys per group).
      uint k_row = group * 8u + (lane >> 2);
      uint k_col = (lane & 3u) * 8u;
      uint k_tok = min(first + k_row, total - 1u);
      *(threadgroup B8 *)(kv_sh[side] + k_row * 32u + k_col) =
          *(device const B8 *)(kbase + ulong(k_tok) * 256u + ch + k_col);
      // Each SG loads its 16 query rows x 32 channels (16 BF16 per lane).
#pragma clang loop unroll(full)
      for (uint rep = 0; rep < 2u; ++rep) {
        uint idx = lane + rep * 32u;
        uint qr = idx >> 2, qc = (idx & 3u) * 8u;
        uint q_tok = min(row0 + qr, count - 1u);
        *(threadgroup B8 *)(q_sh[group][side] + qr * 32u + qc) =
            *(device const B8 *)(query + (ulong(q_tok) * 16u + head) * 256u + ch_base + ch + qc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      score_op.run(tq, tkv, sc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma clang loop unroll(full)
    for (uint i = 0; i < sc.get_capacity(); ++i)
      if (sc.is_valid_element(i)) {
        auto xy = sc.get_multidimensional_index(i);
        s_sh[group][side][uint(xy[1]) * 32u + uint(xy[0])] = sc[i];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact row-wise online softmax over the 32 keys (lane == key offset).
    // Both sides read s_sh[group][0] (partial scores) here, so hold the
    // weights in registers until a barrier has passed before overwriting it.
    uint key = first + lane;
    float wv[16];
#pragma clang loop unroll(full)
    for (uint r = 0; r < 16u; ++r) {
      uint row = row0 + r;
      bool valid = row < count && key <= past + row;
      float s = valid ? (s_sh[group][0][r * 32u + lane] + s_sh[group][1][r * 32u + lane]) *
                            (1.44269504089f / 16.f)
                      : -INFINITY;
      float pk = max(largest[r], simd_max(s));
      float prev = isinf(pk) ? 1.f : fast::exp2(largest[r] - pk);
      float w = valid ? fast::exp2(s - pk) : 0.f;
      denom[r] = denom[r] * prev + simd_sum(w);
      largest[r] = pk;
      rescale[r] = prev;
      wv[r] = w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (side == 0u) {
#pragma clang loop unroll(full)
      for (uint r = 0; r < 16u; ++r)
        s_sh[group][0][r * 32u + lane] = wv[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (uint i = 0; i < out0.get_capacity(); ++i)
      if (out0.is_valid_element(i)) {
        float sc_r = rescale[uint(out0.get_multidimensional_index(i)[1])];
        out0[i] *= sc_r;
        out1[i] *= sc_r;
        out2[i] *= sc_r;
        out3[i] *= sc_r;
      }

    for (uint t = 0; t < 4u; ++t) {
      uint ch = t * 32u;
      uint v_row = group * 8u + (lane >> 2);
      uint v_col = (lane & 3u) * 8u;
      uint v_tok = min(first + v_row, total - 1u);
      *(threadgroup B8 *)(kv_sh[side] + v_row * 32u + v_col) =
          *(device const B8 *)(vbase + ulong(v_tok) * 256u + ch + v_col);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (t == 0u)
        value_op.run(tp, tkv, out0);
      else if (t == 1u)
        value_op.run(tp, tkv, out1);
      else if (t == 2u)
        value_op.run(tp, tkv, out2);
      else
        value_op.run(tp, tkv, out3);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

#define STORE_OUT(T_IDX, ACC)                                                  \
  for (uint i = 0; i < ACC.get_capacity(); ++i)                                \
    if (ACC.is_valid_element(i)) {                                             \
      auto xy = ACC.get_multidimensional_index(i);                             \
      uint r = row0 + uint(xy[1]);                                             \
      if (r >= count)                                                          \
        continue;                                                              \
      ulong index = ulong(r) * 16u + head;                                     \
      if (split)                                                               \
        index = index * p[4] + g.z;                                            \
      partial[index * 258u + ch_base + (T_IDX) * 32u + uint(xy[0])] = ACC[i];  \
    }
  STORE_OUT(0u, out0)
  STORE_OUT(1u, out1)
  STORE_OUT(2u, out2)
  STORE_OUT(3u, out3)
#undef STORE_OUT

  if (side == 0u && lane < 16u) {
    uint r = row0 + lane;
    if (r < count) {
      ulong index = ulong(r) * 16u + head;
      if (split)
        index = index * p[4] + g.z;
      device float *record = partial + index * 258u;
      record[256] = split ? largest[lane] * 0.6931471805599453f : largest[lane];
      record[257] = denom[lane];
    }
  }
}

#define DENSE_ATTENTION_LINEAR(NAME, SPLIT)                                    \
  kernel void NAME(device const B *query, device const B *keys,                \
                   device const B *values, device float *partial,              \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint lane [[thread_index_in_simdgroup]],                    \
                   uint sg [[simdgroup_index_in_threadgroup]]) {               \
    threadgroup B kv_sh[2][32 * 32];                                           \
    threadgroup B q_sh[4][2][16 * 32];                                         \
    threadgroup float s_sh[4][2][16 * 32];                                     \
    dense_attention_linear<SPLIT>(query, keys, values, partial, p, g, lane,    \
                                  sg, kv_sh, q_sh, s_sh);                      \
  }
DENSE_ATTENTION_LINEAR(attention_dense_staged, false)
DENSE_ATTENTION_LINEAR(attention_short_split, true)
#endif

#ifdef QD_MMA_TILES
#include "attention_blocks.h"
#ifndef QD_LINEAR_TILES
// The buffers and records are those of the kernels below. Take ROWS blocks of
// eight rows at a time: all 64 rows at once would spill registers on an M1.
template <uint ROWS, uint PARTS, uint KEYS, bool split>
inline void dense_attention(device const B *query, device const B *keys,
                            device const B *values, device float *partial,
                            constant uint *p, uint3 g, uint lane, uint sg,
                            threadgroup Window<ROWS, PARTS, KEYS> &window) {
  uint past = p[0], count = p[1], stride = p[2] ? p[2] : past + count;
  uint head = g.x, base = head / 8 * stride * 256;
  uint2 at = block_coord(lane);
  for (uint row0 = g.y * 64; row0 < min(count, g.y * 64 + 64); row0 += ROWS * 8) {
    uint first = split ? g.z * p[3] * 32 : 0, limit = past + min(count, row0 + ROWS * 8);
    if (split)
      limit = min(limit, first + p[3] * 32);
    Attention<ROWS, 1> sums;
    attend(query, CacheBF16{keys + base}, CacheBF16{values + base},
           CausalRows{past, count, row0, 16, head}, first, limit, 1.f / 16.f, at, sg, window,
           sums);
#pragma clang loop unroll(full)
    for (uint r = 0; r < ROWS; ++r) {
      uint row = row0 + r * 8 + at.y;
      if (row >= count)
        continue;
      uint index = row * 16 + head;
      if (split)
        index = index * p[4] + g.z;
      device float *record = partial + ulong(index) * 258;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; ++i)
        record[sg * 32 + at.x * 4 + i] = sums.out[r][0][i % 4].thread_elements()[i / 4];
      if (!sg && !at.x) {
        record[256] = split ? sums.largest[r] * 0.6931471805599453f : sums.largest[r];
        record[257] = sums.denom[r];
      }
    }
  }
}

#define DENSE_ATTENTION(NAME, ROWS, PARTS, KEYS, SPLIT)                        \
  kernel void NAME(device const B *query, device const B *keys,                \
                   device const B *values, device float *partial,              \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint lane [[thread_index_in_simdgroup]],                    \
                   uint sg [[simdgroup_index_in_threadgroup]]) {               \
    threadgroup Window<ROWS, PARTS, KEYS> window;                              \
    dense_attention<ROWS, PARTS, KEYS, SPLIT>(query, keys, values, partial, p, g, \
                                              lane, sg, window);               \
  }
DENSE_ATTENTION(attention_dense_staged, 4, 2, 4, false)
// A partition usually has at most eight rows and 32 keys.
DENSE_ATTENTION(attention_short_split, 1, 4, 1, true)
#endif
#else
// One thread holds a 2x4 patch of each 16x16 fragment: rows y and y + 8,
// columns x to x + 3.
inline uint2 patch(uint lane) {
  uint quad = lane >> 2;
  return uint2(((quad & 2) | (lane & 1)) * 4, (quad & 4) | ((lane >> 1) & 3));
}

inline B8 load(device const B *first, device const B *second) {
  B4 a = *(device const B4 *)first, b = *(device const B4 *)second;
  return B8(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
}

// scores[16 rows, 32 keys] += q[16 rows, 16 channels] * k[32 keys, 16 channels]^T
// Scores are full precision; the value step below is reduced precision.
inline void score_step(thread F8 &c0, thread F8 &c1, B8 a, B8 b0, B8 b1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) op;
  auto left = op.get_left_input_cooperative_tensor<B, B, float>();
  auto right = op.get_right_input_cooperative_tensor<B, B, float>();
  auto acc = mpp_accumulator(op, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8; i++) {
    left[i] = a[i];
    right[i] = b0[i];
    right[8 + i] = b1[i];
    acc[i] = c0[i];
    acc[8 + i] = c1[i];
  }
  op.run(left, right, acc);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8; i++) {
    c0[i] = acc[i];
    c1[i] = acc[8 + i];
  }
}

// out[16 rows, 32 channels] += w[16 rows, 16 keys] * v[16 keys, 32 channels]
inline void value_step(thread F8 &c0, thread F8 &c1, F8 w, B8 v0, B8 v1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, false, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, false) op;
  auto left = op.get_left_input_cooperative_tensor<float, B, float>();
  auto right = op.get_right_input_cooperative_tensor<float, B, float>();
  auto acc = mpp_accumulator(op, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8; i++) {
    left[i] = w[i];
    right[i] = v0[i];
    right[8 + i] = v1[i];
    acc[i] = c0[i];
    acc[8 + i] = c1[i];
  }
  op.run(left, right, acc);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8; i++) {
    c0[i] = acc[i];
    c1[i] = acc[8 + i];
  }
}

// p: cached rows, new rows. query is [rows, 16 heads, 256]; keys and values
// are [2 heads, cached + new rows, 256]. Each output record holds 256
// unnormalized channels, the row's largest score and its probability sum,
// the layout attention_gate reads.
template <bool split>
inline void dense_attention(device const B *query, device const B *keys,
                            device const B *values, device float *partial,
                            constant uint *p, uint3 g, uint lane, uint sg,
                            threadgroup float (&exchange)[4][2][32 * 16]) {
  uint past = p[0], count = p[1], total = past + count;
  uint stride = p[2] ? p[2] : total;
  uint head = g.x, kv = head / 8, group = sg / 2, side = sg % 2;
  uint2 at = patch(lane);
  uint rows[2] = {g.y * 64 + group * 16 + at.y, g.y * 64 + group * 16 + at.y + 8};
  uint limit = min(total, past + min(count, g.y * 64 + 64));
  uint channel = side * 128 + at.x;

  B8 q[8];
  device const B *q0 = query + (ulong(min(rows[0], count - 1)) * 16 + head) * 256 + channel;
  device const B *q1 = query + (ulong(min(rows[1], count - 1)) * 16 + head) * 256 + channel;
#pragma clang loop unroll(full)
  for (uint d = 0; d < 8; d++)
    q[d] = load(q0 + d * 16, q1 + d * 16);
  device const B *kbase = keys + ulong(kv) * stride * 256 + channel;
  device const B *vbase = values + ulong(kv) * stride * 256 + channel;
  F8 out[4][2];
#pragma clang loop unroll(full)
  for (uint t = 0; t < 4; t++)
    out[t][0] = out[t][1] = F8(0);
  float2 largest = float2(-INFINITY), denom = float2(0);

  uint first_key = split ? g.z * p[3] * 32 : 0;
  if (split)
    limit = min(limit, (g.z + 1) * p[3] * 32);
  for (uint first = first_key; first < limit; first += 32) {
    // Token rows of this thread's two patches in each 16-key fragment. A
    // block past the end of the cache reads its last row; those scores are
    // masked.
    ulong token[2][2];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2; f++)
#pragma clang loop unroll(full)
      for (uint h = 0; h < 2; h++)
        token[f][h] = ulong(min(first + f * 16 + at.y + h * 8, total - 1)) * 256;

    F8 s[2] = {F8(0), F8(0)};
#pragma clang loop unroll(full)
    for (uint d = 0; d < 8; d++)
      score_step(s[0], s[1], q[d],
                 load(kbase + token[0][0] + d * 16, kbase + token[0][1] + d * 16),
                 load(kbase + token[1][0] + d * 16, kbase + token[1][1] + d * 16));

    threadgroup float *mine = exchange[group][side] + lane * 16;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++)
      mine[i] = s[i / 8][i % 8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float *low = exchange[group][0] + lane * 16;
    threadgroup const float *high = exchange[group][1] + lane * 16;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++)
      s[i / 8][i % 8] = low[i] + high[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 peak = float2(-INFINITY);
    bool valid[2][8];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2; f++)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; i++) {
        uint key = first + f * 16 + at.x + i % 4, row = rows[i / 4];
        valid[f][i] = row < count && key <= past + row;
        s[f][i] = valid[f][i] ? s[f][i] * (1.44269504089f / 16.f) : -INFINITY;
        peak[i / 4] = max(peak[i / 4], s[f][i]);
      }
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 8));
    peak = max(largest, peak);
    float2 prev = select(fast::exp2(largest - peak), float2(1), isinf(peak));
    float2 mass[2];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2; f++) {
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; i++)
        s[f][i] = valid[f][i] ? fast::exp2(s[f][i] - peak[i / 4]) : 0.f;
      // The same balanced tree over sixteen keys as a lane-per-key reduction.
      mass[f] = float2((s[f][0] + s[f][1]) + (s[f][2] + s[f][3]),
                       (s[f][4] + s[f][5]) + (s[f][6] + s[f][7]));
      mass[f] += simd_shuffle_xor(mass[f], 1);
      mass[f] += simd_shuffle_xor(mass[f], 8);
    }
    denom = (denom * prev + mass[0]) + mass[1];
    largest = peak;
    F8 rescale = F8(prev[0], prev[0], prev[0], prev[0], prev[1], prev[1],
                    prev[1], prev[1]);
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4; t++) {
      out[t][0] *= rescale;
      out[t][1] *= rescale;
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2; f++) {
        device const B *v0 = vbase + token[f][0] + t * 32;
        device const B *v1 = vbase + token[f][1] + t * 32;
        value_step(out[t][0], out[t][1], s[f], load(v0, v1),
                   load(v0 + 16, v1 + 16));
      }
    }
  }

#pragma clang loop unroll(full)
  for (uint h = 0; h < 2; h++) {
    if (rows[h] >= count)
      continue;
    ulong index = ulong(rows[h]) * 16 + head;
    if (split)
      index = index * p[4] + g.z;
    device float *record = partial + index * 258;
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4; t++)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 2; j++)
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++)
          record[channel + t * 32 + j * 16 + c] = out[t][j][h * 4 + c];
    if (!side && !at.x) {
      record[256] = split ? largest[h] * 0.6931471805599453f : largest[h];
      record[257] = denom[h];
    }
  }
}


#define DENSE_ATTENTION(NAME, SPLIT)                                           \
  kernel void NAME(device const B *query, device const B *keys,                \
                   device const B *values, device float *partial,              \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint lane [[thread_index_in_simdgroup]],                    \
                   uint sg [[simdgroup_index_in_threadgroup]]) {               \
    threadgroup float exchange[4][2][32 * 16];                                \
    dense_attention<SPLIT>(query, keys, values, partial, p, g, lane, sg, exchange);       \
  }
DENSE_ATTENTION(attention_dense_staged, false)
DENSE_ATTENTION(attention_short_split, true)
#endif

#include "bf16_gate.h"
#include "nvfp4.h"
#include "kv_q8.h"
// The split matrix kernel stores an FP32 numerator per partition. MLX
// reduces the denominator across lanes and the numerator in partition order.
kernel void attention_short_split_gate(device const float *partial, device const B *query,
                                       device B *out, constant uint *p [[buffer(15)]],
                                       uint3 g [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  uint parts = p[0], head = g.y * 16 + g.x, base = head * parts * 258;
  float peak = -FLT_MAX;
  for (uint s = lane; s < parts; s += 32)
    peak = max(peak, partial[base + s * 258 + 256]);
  peak = simd_max(peak);
  float sum = 0;
  for (uint s = lane; s < parts; s += 32) {
    uint at = base + s * 258;
    sum = fma(fast::exp(partial[at + 256] - peak), partial[at + 257], sum);
  }
  float inv = 1.f / simd_sum(sum);
  float value[8] = {};
  for (uint s = 0; s < parts; ++s) {
    uint at = base + s * 258;
    float w = fast::exp(partial[at + 256] - peak);
    for (uint j = 0; j < 8; ++j)
      value[j] = fma(w, partial[at + lane * 8 + j], value[j]);
  }
  for (uint j = 0; j < 8; ++j) {
    uint col = lane * 8 + j;
    out[head * 256 + col] = B(value[j] * inv) * gate_probability(query[head * 512 + 256 + col]);
  }
}

#ifdef QD_LINEAR_TILES
// Layout-independent MPP BF16 value matmul (Apple10/11+ safe).
kernel void attention_bf16_value(device const B *probs, device const B *values,
                                 device const B *query, device B *out,
                                 constant uint *p [[buffer(15)]],
                                 uint3 g [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  uint rows = p[0], total = p[1], capacity = p[2], head = g.y, colbase = g.x * 32u;
  threadgroup B p_sh[16 * 16];
  threadgroup B v_sh[16 * 32];
  using t_p = tensor<threadgroup B, extents<int, 16, 16>, tensor_inline>;
  using t_v = tensor<threadgroup B, extents<int, 32, 16>, tensor_inline>;
  t_p tp(p_sh, extents<int, 16, 16>());
  t_v tv(v_sh, extents<int, 32, 16>());
  constexpr auto spec = matmul2d_descriptor(
      16, 32, 16, false, false, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> mma;
  auto acc = mma.template get_destination_cooperative_tensor<t_p, t_v, float>();
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i))
      acc[i] = 0.f;
  for (uint block = 0; block < total; block += 16u) {
    for (uint idx = lane; idx < 256u; idx += 32u) {
      uint r = idx >> 4, k = idx & 15u;
      p_sh[idx] = (r < rows && block + k < total)
                      ? probs[(r * 16u + head) * 128u + block + k]
                      : B(0);
    }
    for (uint idx = lane; idx < 512u; idx += 32u) {
      uint kr = idx >> 5, c = idx & 31u;
      v_sh[idx] = (block + kr < total)
                      ? values[((head / 8u) * capacity + block + kr) * 256u + colbase + c]
                      : B(0);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    mma.run(tp, tv, acc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) {
      auto xy = acc.get_multidimensional_index(i);
      uint row = uint(xy[1]), col = colbase + uint(xy[0]);
      if (row < rows) {
        uint headrow = row * 16u + head;
        out[headrow * 256u + col] =
            B(acc[i]) * gate_probability(query[headrow * 512u + 256u + col]);
      }
    }
}
#endif

#ifdef QD_MMA_TILES
#ifndef QD_LINEAR_TILES
// Multiply BF16 probabilities by values, 32 channels of up to 16 rows.
kernel void attention_bf16_value(device const B *probs, device const B *values,
                                 device const B *query, device B *out,
                                 constant uint *p [[buffer(15)]],
                                 uint3 g [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  uint rows = p[0], total = p[1], head = g.y;
  uint2 at = block_coord(lane);
  struct Rows {
    uint count, total;
    uint key(uint i) const { return min(i, total - 1); }
    uint block_end(uint b) const { return b * 8 < count ? total : 0; }
  } source{rows, total};
  simdgroup_float8x8 sum[2][1][4];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8; ++i)
    sum[i / 4][0][i % 4] = simdgroup_float8x8(0);
  add_values(sum, source, CacheBF16{values + head / 8 * p[2] * 256}, g.x * 32, 0,
             total, at, [&](uint r, uint key) {
    uint row = r * 8 + at.y;
    uint2 column = key + at.x + uint2(0, 1);
    device const B *w = probs + (min(row, rows - 1) * 16 + head) * 128;
    // The last block can hold keys that were never written.
    return select(float2(0), float2(w[column.x], w[column.y]), row < rows && column < total);
  });
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i) {
    uint row = i / 8 * 8 + at.y, col = g.x * 32 + at.x * 4 + i % 8;
    if (row < rows) {
      uint headrow = row * 16 + head;
      out[headrow * 256 + col] = B(sum[i / 8][0][i % 4].thread_elements()[i % 8 / 4]) *
                                 gate_probability(query[headrow * 512 + 256 + col]);
    }
  }
}
#endif

// Attention over quantized (NVFP4, Q8_0 or K8+V4) caches with gate applied.
template <typename KC, typename VC, uint K_BYTES, uint V_BYTES>
inline void attention_dense_staged_quant_mma(
    device const B *query, device const uchar *keys, device const uchar *values,
    device const B *qgate, device B *out, constant uint *p, uint3 g, uint lane,
    uint sg, threadgroup Window<4, 2, 4> &window) {
  uint past = p[0], count = p[1], stride = p[2] ? p[2] : past + count;
  uint head = g.x;
  ulong kbase = ulong(head / 8u) * ulong(stride) * K_BYTES;
  ulong vbase = ulong(head / 8u) * ulong(stride) * V_BYTES;
  uint2 at = block_coord(lane);
  for (uint row0 = g.y * 64; row0 < min(count, g.y * 64 + 64); row0 += 32) {
    Attention<4, 1> sums;
    attend(query, KC{keys + kbase}, VC{values + vbase},
           CausalRows{past, count, row0, 16, head}, 0, past + min(count, row0 + 32),
           1.f / 16.f, at, sg, window, sums);
#pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) {
      uint row = row0 + r * 8 + at.y;
      if (row >= count)
        continue;
      uint index = row * 16 + head, channel = sg * 32 + at.x * 4;
      float inverse = 1.f / sums.denom[r];
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; ++i)
        out[index * 256 + channel + i] =
            B(sums.out[r][0][i % 4].thread_elements()[i / 4] * inverse) *
            gate_probability(qgate[index * 512 + 256 + channel + i]);
    }
  }
}

kernel void attention_dense_staged_q4(device const B *query, device const uchar *keys,
                                      device const uchar *values, device const B *qgate,
                                      device B *out, constant uint *p [[buffer(15)]],
                                      uint3 g [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup Window<4, 2, 4> window;
  attention_dense_staged_quant_mma<CacheNVFP4, CacheNVFP4, NVFP4_ROW_BYTES, NVFP4_ROW_BYTES>(
      query, keys, values, qgate, out, p, g, lane, sg, window);
}

kernel void attention_dense_staged_q8(device const B *query, device const uchar *keys,
                                      device const uchar *values, device const B *qgate,
                                      device B *out, constant uint *p [[buffer(15)]],
                                      uint3 g [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup Window<4, 2, 4> window;
  attention_dense_staged_quant_mma<CacheQ8, CacheQ8, KV_Q8_ROW_BYTES, KV_Q8_ROW_BYTES>(
      query, keys, values, qgate, out, p, g, lane, sg, window);
}

kernel void attention_dense_staged_k8v4(device const B *query, device const uchar *keys,
                                        device const uchar *values, device const B *qgate,
                                        device B *out, constant uint *p [[buffer(15)]],
                                        uint3 g [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup Window<4, 2, 4> window;
  attention_dense_staged_quant_mma<CacheQ8, CacheNVFP4, KV_Q8_ROW_BYTES, NVFP4_ROW_BYTES>(
      query, keys, values, qgate, out, p, g, lane, sg, window);
}
#else
// Multiply BF16 probabilities by values using the reference's matrix arithmetic.
kernel void attention_bf16_value(device const B *probs, device const B *values,
                                 device const B *query, device B *out,
                                 constant uint *p [[buffer(15)]],
                                 uint3 g [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  uint rows = p[0], total = p[1], capacity = p[2], head = g.y, colbase = g.x * 32;
  uint2 coord = patch(lane);
  constexpr auto spec = matmul2d_descriptor(16, 32, 16, false, false, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, false) mma;
  auto left = mma.get_left_input_cooperative_tensor<B, B, float>();
  auto right = mma.get_right_input_cooperative_tensor<B, B, float>();
  auto acc = mpp_accumulator(mma, left, right);
  for (uint i = 0; i < 16; ++i) acc[i] = 0;
  for (uint block = 0; block < total; block += 16) {
    for (uint i = 0; i < 8; ++i) {
      uint row = coord.y + 8 * (i / 4), key = block + coord.x + i % 4;
      left[i] = (row < rows && key < total) ? probs[(row * 16 + head) * 128 + key] : B(0);
      uint krow = block + coord.y + 8 * (i / 4);
      for (uint t = 0; t < 2; ++t) {
        uint col = colbase + 16 * t + coord.x + i % 4;
        right[8 * t + i] = krow < total ? values[((head / 8) * capacity + krow) * 256 + col] : B(0);
      }
    }
    mma.run(left, right, acc);
  }
  for (uint i = 0; i < 16; ++i) {
    uint row = coord.y + 8 * ((i % 8) / 4), col = colbase + 16 * (i / 8) + coord.x + i % 4;
    if (row < rows) {
      uint headrow = row * 16 + head;
      out[headrow * 256 + col] = B(acc[i]) * gate_probability(query[headrow * 512 + 256 + col]);
    }
  }
}

// Causal dense prefill attention over NVFP4 KV cache (160 B/head/pos) with
// fused output normalization and SiLU gate (replaces attention_dense_staged +
// attention_gate for chunk 0 when quant_kv is active).
// Grid: (16, (rows + 63) / 64, 1), width 256. p: past, count, capacity.
inline B8 load_q4(device const uchar *row0, device const uchar *row1, uint ch) {
  uint uoff = (ch >> 2) * 2u, soff = 128u + (ch >> 4) * 2u;
  uint w0 = uint(*(device const ushort *)(row0 + uoff));
  float s0 = float(*(device const half *)(row0 + soff));
  uint w1 = uint(*(device const ushort *)(row1 + uoff));
  float s1 = float(*(device const half *)(row1 + soff));
  B4 a = nvfp4_decode4_bf16(w0, s0);
  B4 b = nvfp4_decode4_bf16(w1, s1);
  return B8(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
}

inline B8 load_q8(device const uchar *row0, device const uchar *row1, uint ch) {
  B4 a = kv_q8_load4_bf16(row0, ch, 256u);
  B4 b = kv_q8_load4_bf16(row1, ch, 256u);
  return B8(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
}

template <bool K_Q8, bool V_Q8>
inline void attention_dense_staged_quant_nax(device const B *query,
                                             device const uchar *keys,
                                             device const uchar *values,
                                             device const B *qgate, device B *out_buf,
                                             constant uint *p, uint3 g, uint lane,
                                             uint sg,
                                             threadgroup float (&exchange)[4][2][32 * 16]) {
  constexpr ulong K_BYTES = K_Q8 ? KV_Q8_ROW_BYTES : NVFP4_ROW_BYTES;
  constexpr ulong V_BYTES = V_Q8 ? KV_Q8_ROW_BYTES : NVFP4_ROW_BYTES;
  uint past = p[0], count = p[1], total = past + count;
  uint stride = p[2] ? p[2] : total;
  uint head = g.x, kv = head >> 3, group = sg >> 1, side = sg & 1u;
  uint2 at = patch(lane);
  uint rows[2] = {g.y * 64u + group * 16u + at.y,
                  g.y * 64u + group * 16u + at.y + 8u};
  uint limit = min(total, past + min(count, g.y * 64u + 64u));
  uint channel = side * 128u + at.x;

  B8 q[8];
  device const B *q0 =
      query + (ulong(min(rows[0], count - 1u)) * 16u + head) * 256u + channel;
  device const B *q1 =
      query + (ulong(min(rows[1], count - 1u)) * 16u + head) * 256u + channel;
#pragma clang loop unroll(full)
  for (uint d = 0; d < 8u; ++d)
    q[d] = load(q0 + d * 16u, q1 + d * 16u);
  device const uchar *kbase = keys + ulong(kv) * ulong(stride) * K_BYTES;
  device const uchar *vbase = values + ulong(kv) * ulong(stride) * V_BYTES;
  F8 out[4][2];
#pragma clang loop unroll(full)
  for (uint t = 0; t < 4u; ++t)
    out[t][0] = out[t][1] = F8(0);
  float2 largest = float2(-INFINITY), denom = float2(0);

  for (uint first = 0u; first < limit; first += 32u) {
    ulong ktok[2][2], vtok[2][2];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f)
#pragma clang loop unroll(full)
      for (uint h = 0; h < 2u; ++h) {
        ulong idx = ulong(min(first + f * 16u + at.y + h * 8u, total - 1u));
        ktok[f][h] = idx * K_BYTES;
        vtok[f][h] = idx * V_BYTES;
      }

    F8 s[2] = {F8(0), F8(0)};
#pragma clang loop unroll(full)
    for (uint d = 0; d < 8u; ++d) {
      uint ch = channel + d * 16u;
      B8 k0 = K_Q8 ? load_q8(kbase + ktok[0][0], kbase + ktok[0][1], ch)
                   : load_q4(kbase + ktok[0][0], kbase + ktok[0][1], ch);
      B8 k1 = K_Q8 ? load_q8(kbase + ktok[1][0], kbase + ktok[1][1], ch)
                   : load_q4(kbase + ktok[1][0], kbase + ktok[1][1], ch);
      score_step(s[0], s[1], q[d], k0, k1);
    }

    threadgroup float *mine = exchange[group][side] + lane * 16u;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i)
      mine[i] = s[i >> 3][i & 7u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float *low = exchange[group][0] + lane * 16u;
    threadgroup const float *high = exchange[group][1] + lane * 16u;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i)
      s[i >> 3][i & 7u] = low[i] + high[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 peak = float2(-INFINITY);
    bool valid[2][8];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i) {
        uint key = first + f * 16u + at.x + (i & 3u), row = rows[i >> 2];
        valid[f][i] = row < count && key <= past + row;
        s[f][i] = valid[f][i] ? s[f][i] * (1.44269504089f / 16.f) : -INFINITY;
        peak[i >> 2] = max(peak[i >> 2], s[f][i]);
      }
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 8));
    peak = max(largest, peak);
    float2 prev = select(fast::exp2(largest - peak), float2(1), isinf(peak));
    float2 mass[2];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f) {
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i)
        s[f][i] = valid[f][i] ? fast::exp2(s[f][i] - peak[i >> 2]) : 0.f;
      mass[f] = float2((s[f][0] + s[f][1]) + (s[f][2] + s[f][3]),
                       (s[f][4] + s[f][5]) + (s[f][6] + s[f][7]));
      mass[f] += simd_shuffle_xor(mass[f], 1);
      mass[f] += simd_shuffle_xor(mass[f], 8);
    }
    denom = (denom * prev + mass[0]) + mass[1];
    largest = peak;
    F8 rescale = F8(prev[0], prev[0], prev[0], prev[0], prev[1], prev[1],
                    prev[1], prev[1]);
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t) {
      out[t][0] *= rescale;
      out[t][1] *= rescale;
      uint ch0 = channel + t * 32u, ch1 = ch0 + 16u;
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2u; ++f) {
        B8 v0 = V_Q8 ? load_q8(vbase + vtok[f][0], vbase + vtok[f][1], ch0)
                     : load_q4(vbase + vtok[f][0], vbase + vtok[f][1], ch0);
        B8 v1 = V_Q8 ? load_q8(vbase + vtok[f][0], vbase + vtok[f][1], ch1)
                     : load_q4(vbase + vtok[f][0], vbase + vtok[f][1], ch1);
        value_step(out[t][0], out[t][1], s[f], v0, v1);
      }
    }
  }

  float2 inv_denom = 1.f / denom;
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2u; ++h) {
    if (rows[h] >= count)
      continue;
    ulong head_idx = ulong(rows[h]) * 16u + head;
    ulong gbase = head_idx * 512u + 256u + channel;
    ulong obase = head_idx * 256u + channel;
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 2u; ++j)
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
          uint off = t * 32u + j * 16u + c;
          out_buf[obase + off] =
              B(out[t][j][h * 4u + c] * inv_denom[h]) *
              gate_probability(qgate[gbase + off]);
        }
  }
}

kernel void attention_dense_staged_q4(device const B *query,
                                      device const uchar *keys,
                                      device const uchar *values,
                                      device const B *qgate, device B *out_buf,
                                      constant uint *p [[buffer(15)]],
                                      uint3 g [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float exchange[4][2][32 * 16];
  attention_dense_staged_quant_nax<false, false>(query, keys, values, qgate, out_buf,
                                                 p, g, lane, sg, exchange);
}

kernel void attention_dense_staged_q8(device const B *query,
                                      device const uchar *keys,
                                      device const uchar *values,
                                      device const B *qgate, device B *out_buf,
                                      constant uint *p [[buffer(15)]],
                                      uint3 g [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float exchange[4][2][32 * 16];
  attention_dense_staged_quant_nax<true, true>(query, keys, values, qgate, out_buf,
                                               p, g, lane, sg, exchange);
}

kernel void attention_dense_staged_k8v4(device const B *query,
                                        device const uchar *keys,
                                        device const uchar *values,
                                        device const B *qgate, device B *out_buf,
                                        constant uint *p [[buffer(15)]],
                                        uint3 g [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float exchange[4][2][32 * 16];
  attention_dense_staged_quant_nax<true, false>(query, keys, values, qgate, out_buf,
                                                p, g, lane, sg, exchange);
}
#endif
