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
using namespace metal;
using namespace mpp::tensor_ops;
typedef bfloat B;
typedef vec<B, 4> B4;
typedef vec<B, 8> B8;
typedef vec<float, 8> F8;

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
  matmul2d<spec, execution_simdgroup> op;
  auto left = op.get_left_input_cooperative_tensor<B, B, float>();
  auto right = op.get_right_input_cooperative_tensor<B, B, float>();
  auto acc = op.get_destination_cooperative_tensor<decltype(left),
                                                   decltype(right), float>();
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
  matmul2d<spec, execution_simdgroup> op;
  auto left = op.get_left_input_cooperative_tensor<float, B, float>();
  auto right = op.get_right_input_cooperative_tensor<float, B, float>();
  auto acc = op.get_destination_cooperative_tensor<decltype(left),
                                                   decltype(right), float>();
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
kernel void attention_dense_staged(
    device const B *query, device const B *keys, device const B *values,
    device float *partial, constant uint *p [[buffer(15)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  uint past = p[0], count = p[1], total = past + count;
  uint stride = p[2] ? p[2] : total;
  uint head = g.x, kv = head / 8, group = sg / 2, side = sg % 2;
  uint2 at = patch(lane);
  uint rows[2] = {g.y * 64 + group * 16 + at.y, g.y * 64 + group * 16 + at.y + 8};
  uint limit = min(total, past + min(count, g.y * 64 + 64));
  uint channel = side * 128 + at.x;
  threadgroup float exchange[4][2][32 * 16];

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

  for (uint first = 0; first < limit; first += 32) {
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
    device float *record = partial + (ulong(rows[h]) * 16 + head) * 258;
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4; t++)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 2; j++)
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++)
          record[channel + t * 32 + j * 16 + c] = out[t][j][h * 4 + c];
    if (!side && !at.x) {
      record[256] = largest[h];
      record[257] = denom[h];
    }
  }
}
