// Causal prefill attention for Qwen3.5 over BF16 caches with head_dim 256, on
// the 16x32x16 matrix-unit steps of src/kv_tiles.h.
//
// A threadgroup takes 64 query rows of one head. Each pair of simdgroups owns
// 16 rows and each simdgroup half of the 256 channels; the halves exchange
// their partial scores once per 32-key block. The softmax is online, so no
// score buffer is needed. Rounding differs from q35_attention, which one-row
// steps keep, but a row's output does not depend on the other rows of its
// chunk beyond which 32-key blocks are masked.
//
// q [rows, heads, 256], caches [kv_heads, cap, 256], out [rows, heads, 256].
// p as q35_attention: pos0, rows, cap, heads, kv_heads, 256, scale, and the first
// head to compute. The caches start with that head's. Grid (heads, (rows + 63) / 64),
// width 256. The matrix library for older GPUs multiplies 8x8 blocks instead.
#include "kv_tiles.h"

#ifdef QD_MMA_TILES
#include "attention_blocks.h"
// Take 32 rows at a time: all 64 at once would spill registers on an M1.
kernel void q35_attention_prefill(device const B *q, device const B *k_cache,
                                  device const B *v_cache, device B *out,
                                  constant uint *p [[buffer(15)]],
                                  uint3 g [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup Window<4, 2, 4> window;
  uint past = p[0], count = p[1], heads = p[3], head = p[7] + g.x;
  ulong kv = ulong(g.x / (heads / p[4])) * p[2] * 256;
  uint2 at = block_coord(lane);
  for (uint row0 = g.y * 64; row0 < min(count, g.y * 64 + 64); row0 += 32) {
    Attention<4, 1> sums;
    attend(q, CacheBF16{k_cache + kv}, CacheBF16{v_cache + kv},
           CausalRows{past, count, row0, heads, head}, 0, past + min(count, row0 + 32),
           as_type<float>(p[6]), at, sg, window, sums);
#pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) {
      uint row = row0 + r * 8 + at.y;
      if (row >= count)
        continue;
      float inverse = 1.f / sums.denom[r];
      uint to = (row * heads + head) * 256 + sg * 32 + at.x * 4;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; ++i)
        out[to + i] = B(sums.out[r][0][i % 4].thread_elements()[i / 4] * inverse);
    }
  }
}
#else
kernel void q35_attention_prefill(device const B *q, device const B *k_cache,
                                  device const B *v_cache, device B *out,
                                  constant uint *p [[buffer(15)]],
                                  uint3 g [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup F8 exchange[4][2][64];
  uint past = p[0], count = p[1], cap = p[2], heads = p[3];
  float scale = as_type<float>(p[6]) * KV_LOG2E;
  uint total = past + count, pair = sg / 2, side = sg % 2;
  uint2 at = kv_patch(lane);
  uint2 row = g.y * 64 + pair * 16 + at.y + uint2(0, 8);
  uint2 safe = min(row, uint2(count - 1));
  // Every simdgroup of the threadgroup runs the same blocks: they share
  // barriers.
  uint limit = min(total, past + g.y * 64 + 64);
  uint channel = side * 128 + at.x;
  ulong2 base = (ulong2(safe) * heads + p[7] + g.x) * 256 + channel;
  ulong kv = ulong(g.x / (heads / p[4])) * cap * 256 + channel;
  device const B *kb = k_cache + kv, *vb = v_cache + kv;
  B8 query[8];
  F8 acc[8];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8; ++i) {
    query[i] = kv_load_dev(q + base.x + i * 16, q + base.y + i * 16);
    acc[i] = F8(0.f);
  }
  float2 peak = -INFINITY, mass = 0;
  for (uint t = 0; t < limit; t += 32) {
    // The last block may run past the written rows: read the final one again
    // and mask it.
    ulong4 off = ulong4(min(t + at.y + uint4(0, 8, 16, 24), uint4(total - 1))) * 256;
    F8 s[2] = {F8(0.f), F8(0.f)};
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i)
      kv_score_step(s[0], s[1], query[i],
                    kv_load_dev(kb + off.x + i * 16, kb + off.y + i * 16),
                    kv_load_dev(kb + off.z + i * 16, kb + off.w + i * 16));
    exchange[pair][side][lane] = s[0];
    exchange[pair][side][32 + lane] = s[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2; ++f)
      s[f] = exchange[pair][0][f * 32 + lane] + exchange[pair][1][f * 32 + lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 next = peak;
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2; ++f)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; ++i) {
        uint key = t + f * 16 + at.x + (i & 3);
        s[f][i] = key <= past + safe[i >> 2] ? s[f][i] * scale : -INFINITY;
        next[i >> 2] = max(next[i >> 2], s[f][i]);
      }
    // Lanes 0, 1, 8 and 9 (and their peers) hold the same query rows.
    next = max(next, simd_shuffle_xor(next, 1));
    next = max(next, simd_shuffle_xor(next, 8));
    float2 keep = fast::exp2(peak - next), sum = 0;
    peak = next;
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2; ++f)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; ++i) {
        s[f][i] = fast::exp2(s[f][i] - peak[i >> 2]);
        sum[i >> 2] += s[f][i];
      }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    mass = mass * keep + sum;
    F8 decay = F8(keep.x, keep.x, keep.x, keep.x, keep.y, keep.y, keep.y, keep.y);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8; i += 2) {
      acc[i] *= decay;
      acc[i + 1] *= decay;
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2; ++f) {
        device const B *a = vb + off[f * 2] + i * 16;
        device const B *b = vb + off[f * 2 + 1] + i * 16;
        kv_value_step(acc[i], acc[i + 1], s[f], kv_load_dev(a, b),
                      kv_load_dev(a + 16, b + 16));
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2; ++h) {
    if (row[h] >= count)
      continue;
    float inv = 1.f / mass[h];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j)
        out[base[h] + i * 16 + j] = B(acc[i][4 * h + j] * inv);
  }
}
#endif
