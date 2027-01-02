// Fused matrix-unit indexed sparse attention for head_dim = 256 (up to 16
// query heads sharing one KV head per threadgroup, 2 SIMD groups x 128
// channels). Adapted from Apple's mlx-lm sparse_attention.py (MIT License;
// see THIRD_PARTY_NOTICES.md), mapped onto Quench's kv_tiles.h 16x32x16 NAX,
// MMA, and portable cooperative tiles.
#ifndef QUENCH_SPARSE_INDEXED_ATTN_H
#define QUENCH_SPARSE_INDEXED_ATTN_H

#include "kv_tiles.h"
#ifdef QD_MMA_TILES
#include <metal_simdgroup_matrix>
#endif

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
#ifdef QD_MMA_TILES
  uint2 at = uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
                   ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
  uint ch_base = sg * 128u;
  float scale_l2 = scale * KV_LOG2E;
  uint safe_key = key_map(0u);
  // Reuse caller's 4 KiB exchange buffer as double-buffered [2][2][32][4] floats (2 KiB).
  threadgroup float *ex = (threadgroup float *)exchange;
  uint bank = 0u;

  for (uint h_base = 0u; h_base < G; h_base += 8u) {
    uint h = h_base + at.y;
    device const B *qp = q_group + ulong(min(h, G - 1u)) * 256ul + ch_base + at.x;
    simdgroup_float8x8 query[16], acc[16];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i) {
      query[i].thread_elements()[0] = float(qp[i * 8u]);
      query[i].thread_elements()[1] = float(qp[i * 8u + 1u]);
      acc[i] = simdgroup_float8x8(0.0f);
    }

    float peak = -INFINITY, mass = 0.0f;
    for (uint t = 0u; t < n; t += 16u, bank ^= 1u) {
      uint o0 = t + at.x, o1 = o0 + 1u, o2 = t + 8u + at.x, o3 = o2 + 1u;
      ulong k0_off = ulong(o0 < n ? key_map(o0) : safe_key) * 256ul + ch_base + at.y;
      ulong k1_off = ulong(o1 < n ? key_map(o1) : safe_key) * 256ul + ch_base + at.y;
      ulong k2_off = ulong(o2 < n ? key_map(o2) : safe_key) * 256ul + ch_base + at.y;
      ulong k3_off = ulong(o3 < n ? key_map(o3) : safe_key) * 256ul + ch_base + at.y;

      simdgroup_float8x8 s0 = simdgroup_float8x8(0.0f);
      simdgroup_float8x8 s1 = simdgroup_float8x8(0.0f);
#pragma clang loop unroll(full)
      for (uint i = 0; i < 16u; ++i) {
        simdgroup_float8x8 kb0, kb1;
        kb0.thread_elements()[0] = float(k_kv[k0_off + i * 8u]);
        kb0.thread_elements()[1] = float(k_kv[k1_off + i * 8u]);
        kb1.thread_elements()[0] = float(k_kv[k2_off + i * 8u]);
        kb1.thread_elements()[1] = float(k_kv[k3_off + i * 8u]);
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(s0, query[i], kb0, s0);
        simdgroup_multiply_accumulate(s1, query[i], kb1, s1);
      }

      threadgroup float *dst_ex = ex + ((bank * 2u + sg) * 32u + lane) * 4u;
      dst_ex[0] = s0.thread_elements()[0];
      dst_ex[1] = s0.thread_elements()[1];
      dst_ex[2] = s1.thread_elements()[0];
      dst_ex[3] = s1.thread_elements()[1];
      threadgroup_barrier(mem_flags::mem_threadgroup);

      threadgroup const float *e0 = ex + ((bank * 2u + 0u) * 32u + lane) * 4u;
      threadgroup const float *e1 = ex + ((bank * 2u + 1u) * 32u + lane) * 4u;
      float sc[4] = {e0[0] + e1[0], e0[1] + e1[1], e0[2] + e1[2], e0[3] + e1[3]};
      float next = peak;
      if (t + 16u <= n) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
          sc[j] *= scale_l2;
          next = max(next, sc[j]);
        }
      } else {
        uint ords[4] = {o0, o1, o2, o3};
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
          sc[j] = ords[j] < n ? sc[j] * scale_l2 : -INFINITY;
          next = max(next, sc[j]);
        }
      }
      next = max(next, simd_shuffle_xor(next, 1u));
      next = max(next, simd_shuffle_xor(next, 8u));
      float keep = fast::exp2(peak - next);
      peak = next;

      simdgroup_float8x8 p0, p1;
      float w0 = fast::exp2(sc[0] - peak), w1 = fast::exp2(sc[1] - peak);
      float w2 = fast::exp2(sc[2] - peak), w3 = fast::exp2(sc[3] - peak);
      p0.thread_elements()[0] = w0;
      p0.thread_elements()[1] = w1;
      p1.thread_elements()[0] = w2;
      p1.thread_elements()[1] = w3;
      float sum = (w0 + w1) + (w2 + w3);
      sum += simd_shuffle_xor(sum, 1u);
      sum += simd_shuffle_xor(sum, 8u);
      mass = mass * keep + sum;

      uint vo0 = t + at.y, vo1 = t + 8u + at.y;
      device const B *vp0 = v_kv + ulong(vo0 < n ? key_map(vo0) : safe_key) * 256ul + ch_base + at.x;
      device const B *vp1 = v_kv + ulong(vo1 < n ? key_map(vo1) : safe_key) * 256ul + ch_base + at.x;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 16u; ++i) {
        acc[i].thread_elements()[0] *= keep;
        acc[i].thread_elements()[1] *= keep;
        simdgroup_float8x8 vb0, vb1;
        vb0.thread_elements()[0] = float(vp0[i * 8u]);
        vb0.thread_elements()[1] = float(vp0[i * 8u + 1u]);
        vb1.thread_elements()[0] = float(vp1[i * 8u]);
        vb1.thread_elements()[1] = float(vp1[i * 8u + 1u]);
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(acc[i], p0, vb0, acc[i]);
        simdgroup_multiply_accumulate(acc[i], p1, vb1, acc[i]);
      }
    }

    if (h < G) {
      float inv = 1.0f / mass;
      device B *dst = out_group + ulong(h) * 256ul + ch_base + at.x;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 16u; ++i) {
        dst[i * 8u] = B(acc[i].thread_elements()[0] * inv);
        dst[i * 8u + 1u] = B(acc[i].thread_elements()[1] * inv);
      }
    }
  }
#else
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
#endif
}

#endif
