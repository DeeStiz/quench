// Fused matrix-unit indexed sparse attention for head_dim = 256 (up to 16
// query heads sharing one KV head per threadgroup, 2 SIMD groups x 128
// channels). Adapted from Apple's mlx-lm sparse_attention.py (MIT License;
// see THIRD_PARTY_NOTICES.md), mapped onto Quench's kv_tiles.h 16x32x16 NAX,
// MMA, and portable cooperative tiles.
#ifndef QUENCH_SPARSE_INDEXED_ATTN_H
#define QUENCH_SPARSE_INDEXED_ATTN_H

#include "kv_tiles.h"

// Compute causal/indexed softmax attention for one (query row, head group)
// over `n >= 1` keys mapped by `key_map(ordinal)` (valid for 0 <= ordinal < n).
//   q_group:   [G, 256] BF16 queries for this row and head group (1 <= G <= 16)
//   k_kv:      [cap, 256] BF16 keys for this KV head
//   v_kv:      [cap, 256] BF16 values for this KV head
//   out_group: [G, 256] BF16 output for this row and head group
//   exchange:  threadgroup F8[2][64] (4 KiB), declared by the calling kernel
// Threadgroup width must be 64 (2 SIMD groups of 128 channels each).
template <typename KeyMap>
static inline void sparse_indexed_attend_256(
    device const B *q_group, device const B *k_kv, device const B *v_kv,
    device B *out_group, uint G, uint n, float scale, uint sg, uint lane,
    threadgroup F8 (*exchange)[64], KeyMap key_map) {
  uint2 at = kv_patch(lane);
  uint channel = sg * 128u + at.x;
  uint h0 = min(at.y, G - 1u);
  uint h1 = min(at.y + 8u, G - 1u);
  device const B *q0 = q_group + ulong(h0) * 256ul + channel;
  device const B *q1 = q_group + ulong(h1) * 256ul + channel;
  device const B *kb = k_kv + channel;
  device const B *vb = v_kv + channel;

  B8 query[8];
  F8 acc[8];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    query[i] = kv_load_dev(q0 + i * 16u, q1 + i * 16u);
    acc[i] = F8(0.0f);
  }

  float scale_l2 = scale * KV_LOG2E;
  float2 peak = -INFINITY, mass = 0.0f;
  uint safe_key = key_map(0u);

  for (uint t = 0u; t < n; t += 32u) {
    uint4 ord = t + at.y + uint4(0u, 8u, 16u, 24u);
    ulong4 off = ulong4(ord.x < n ? key_map(ord.x) : safe_key,
                        ord.y < n ? key_map(ord.y) : safe_key,
                        ord.z < n ? key_map(ord.z) : safe_key,
                        ord.w < n ? key_map(ord.w) : safe_key) * 256ul;
    F8 s[2] = {F8(0.0f), F8(0.0f)};
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
      kv_score_step(s[0], s[1], query[i],
                    kv_load_dev(kb + off.x + i * 16u, kb + off.y + i * 16u),
                    kv_load_dev(kb + off.z + i * 16u, kb + off.w + i * 16u));
    exchange[sg][lane] = s[0];
    exchange[sg][32u + lane] = s[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f)
      s[f] = exchange[0][f * 32u + lane] + exchange[1][f * 32u + lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 next = peak;
    if (t + 32u <= n) {
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2u; ++f) {
        s[f] *= scale_l2;
#pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; ++i)
          next[i >> 2] = max(next[i >> 2], s[f][i]);
      }
    } else {
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2u; ++f)
#pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; ++i) {
          uint k = t + f * 16u + at.x + (i & 3u);
          s[f][i] = k < n ? s[f][i] * scale_l2 : -INFINITY;
          next[i >> 2] = max(next[i >> 2], s[f][i]);
        }
    }
    next = max(next, simd_shuffle_xor(next, 1u));
    next = max(next, simd_shuffle_xor(next, 8u));
    float2 keep = fast::exp2(peak - next), sum = 0.0f;
    peak = next;
    vec<half, 8> w[2];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i) {
        half ph = half(fast::exp2(s[f][i] - peak[i >> 2]));
        w[f][i] = ph;
        sum[i >> 2] += float(ph);
      }
    sum += simd_shuffle_xor(sum, 1u);
    sum += simd_shuffle_xor(sum, 8u);
    mass = mass * keep + sum;
    F8 decay = F8(keep.x, keep.x, keep.x, keep.x,
                  keep.y, keep.y, keep.y, keep.y);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; i += 2u) {
      acc[i] *= decay;
      acc[i + 1u] *= decay;
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2u; ++f) {
        device const B *a = vb + off[f * 2u] + i * 16u;
        device const B *b = vb + off[f * 2u + 1u] + i * 16u;
        kv_value_step(acc[i], acc[i + 1u], w[f], kv_load_dev(a, b),
                      kv_load_dev(a + 16u, b + 16u));
      }
    }
  }

#pragma clang loop unroll(full)
  for (uint r = 0; r < 2u; ++r) {
    uint h = at.y + r * 8u;
    if (h >= G)
      continue;
    float inv = 1.0f / mass[r];
    device B *dst = out_group + ulong(h) * 256ul + channel;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j)
        dst[i * 16u + j] = B(acc[i][4u * r + j] * inv);
  }
}

#endif
