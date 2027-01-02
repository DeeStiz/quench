// Shared, architecture-agnostic Metal 4 attention & NVFP4 KV-cache backend
// for head_dim = 128 across model adapters (Inkling-2, Llama, Mistral, Gemma,
// Qwen, etc.).
//
// Provides three reusable kernel families parameterized by KV format (BF16 or
// NVFP4 E2M1 group-16, 80 B/row = 3.2x smaller than BF16), causal or sliding
// ring-buffer windowing, arbitrary GQA ratios, and optional model hooks
// (relative position bias, query-dependent attention sinks, sigmoid output
// gating) compiled out with zero overhead when unused:
//   1. kv_append_q4_d128        -- standalone BF16 -> NVFP4 KV cache append
//   2. kv_flash_prefill_d128_*  -- M5 Max NAX matmul2d(16,32,16) FlashAttention
//   3. kv_decode_gqa*_d128_*    -- GQA-fused split-K decode + reduce
//
// NAX cooperative-tensor tiling follows dense_attention.metal / MLX steel NAX.
#include "nvfp4.h"
#include "kv_q8.h"
#include "kv_tiles.h"
#ifdef QD_MMA_TILES
#include "matrix_blocks.h"
#endif

constant uint KV_FMT_BF16 = 0u;
constant uint KV_FMT_Q4 = 1u;
constant uint KV_FMT_Q8 = 2u;

static inline float kv_sigmoid(float x) {
  return x >= 0.0f ? (1.0f / (1.0f + exp(-x)))
                   : (exp(x) / (1.0f + exp(x)));
}

// ---- 1. Standalone NVFP4 KV-cache append (head_dim = 128) ------------------
// Quantizes [rows, n_kv, 128] BF16 K and V into [n_kv, cap, 80 B] NVFP4 cache.
// p: start_pos, cap, is_ring (0=linear, 1=ring), n_kv.
// Grid: (2 * n_kv, rows, 1), width 32.
kernel void kv_append_q4_d128(device const B *k_in, device const B *v_in,
                              device uchar *k_cache, device uchar *v_cache,
                              constant uint *p [[buffer(15)]],
                              uint3 g [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  uint start_pos = p[0], cap = p[1], is_ring = p[2], n_kv = p[3];
  uint row = g.y;
  uint pos = start_pos + row;
  uint slot = is_ring ? (pos % cap) : pos;
  bool is_v = g.x >= n_kv;
  uint h = is_v ? (g.x - n_kv) : g.x;
  device const B *src =
      (is_v ? v_in : k_in) + (ulong(row) * n_kv + h) * 128u + lane * 4u;
  device uchar *dst =
      (is_v ? v_cache : k_cache) + (ulong(h) * cap + slot) * NVFP4_ROW_BYTES_D128;
  B4 x = *(device const B4 *)src;
  nvfp4_store_d128(dst, lane, float(x[0]), float(x[1]), float(x[2]), float(x[3]));
}

// Quantizes [rows, n_kv, 128] BF16 K and V into [n_kv, cap, 136 B] Q8_0 cache.
// p: start_pos, cap, is_ring (0=linear, 1=ring), n_kv.
// Grid: (2 * n_kv, rows, 1), width 32.
kernel void kv_append_q8_d128(device const B *k_in, device const B *v_in,
                              device uchar *k_cache, device uchar *v_cache,
                              constant uint *p [[buffer(15)]],
                              uint3 g [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  uint start_pos = p[0], cap = p[1], is_ring = p[2], n_kv = p[3];
  uint row = g.y;
  uint pos = start_pos + row;
  uint slot = is_ring ? (pos % cap) : pos;
  bool is_v = g.x >= n_kv;
  uint h = is_v ? (g.x - n_kv) : g.x;
  device const B *src =
      (is_v ? v_in : k_in) + (ulong(row) * n_kv + h) * 128u + lane * 4u;
  device uchar *dst =
      (is_v ? v_cache : k_cache) + (ulong(h) * cap + slot) * KV_Q8_ROW_BYTES_D128;
  B4 x = *(device const B4 *)src;
  kv_q8_store_d128(dst, lane, float(x[0]), float(x[1]), float(x[2]), float(x[3]));
}

// Mixed K8+V4 append: K -> Q8_0 (136 B/row), V -> NVFP4 (80 B/row).
// Grid: (2 * n_kv, rows, 1), width 32.
kernel void kv_append_k8v4_d128(device const B *k_in, device const B *v_in,
                                device uchar *k_cache, device uchar *v_cache,
                                constant uint *p [[buffer(15)]],
                                uint3 g [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
  uint start_pos = p[0], cap = p[1], is_ring = p[2], n_kv = p[3];
  uint row = g.y;
  uint pos = start_pos + row;
  uint slot = is_ring ? (pos % cap) : pos;
  bool is_v = g.x >= n_kv;
  uint h = is_v ? (g.x - n_kv) : g.x;
  device const B *src =
      (is_v ? v_in : k_in) + (ulong(row) * n_kv + h) * 128u + lane * 4u;
  B4 x = *(device const B4 *)src;
  if (is_v) {
    device uchar *dst = v_cache + (ulong(h) * cap + slot) * NVFP4_ROW_BYTES_D128;
    nvfp4_store_d128(dst, lane, float(x[0]), float(x[1]), float(x[2]), float(x[3]));
  } else {
    device uchar *dst = k_cache + (ulong(h) * cap + slot) * KV_Q8_ROW_BYTES_D128;
    kv_q8_store_d128(dst, lane, float(x[0]), float(x[1]), float(x[2]), float(x[3]));
  }
}

// ---- 2. NAX FlashAttention-2 Prefill (head_dim = 128) ----------------------
// 4 simdgroups (width 128) cover 64 Q rows of 1 head against 32-key tiles
// staged once in threadgroup SRAM (8.7 KiB), dequantizing NVFP4 K/V once per
// 64 Q rows. Zero inter-simdgroup score exchange because all 128 channels fit
// in one simdgroup's registers.
//
// Buffers (uniform 8 slots across all adapters; pass dummy for unused ones):
//   0: q        [count, n_heads, 128] BF16
//   1: k_cache  [n_kv, cap, IS_Q4 ? 80 : 256]
//   2: v_cache  [n_kv, cap, IS_Q4 ? 80 : 256]
//   3: r        [count, n_heads, 16] BF16 (when HAS_REL)
//   4: rel_proj [16, rel_ext] BF16        (when HAS_REL)
//   5: sinks    [count, n_heads] BF16     (when HAS_SINK)
//   6: gate     [count, n_heads, 128] BF16(when HAS_GATE)
//   7: out      [count, n_heads, 128] BF16
// Params:
//   p[0]=past, p[1]=count, p[2]=cap, p[3]=n_heads,
//   p[4]=n_kv, p[5]=window (0=global), p[6]=rel_ext, p[7]=scale_bits (float)
// Grid: (n_heads, (count + 63) / 64, 1), width 128.

template <uint FMT>
inline void kv_stage_tile32_d128(device const uchar *cache_head, uint cap,
                                 uint window, uint first, uint k_limit,
                                 uint tid, threadgroup B (&tg_kv)[32][136]) {
  uint lk = tid >> 2;         // 0..31 key row
  uint lc = (tid & 3u) * 32u; // 0, 32, 64, 96 channel start
  uint kp = min(first + lk, k_limit - 1u);
  uint slot = window ? (kp % cap) : kp;
  threadgroup B4 *dst = (threadgroup B4 *)(&tg_kv[lk][lc]);
  if constexpr (FMT == KV_FMT_BF16) {
    device const B4 *src =
        (device const B4 *)(cache_head + ulong(slot) * 256u) + (lc >> 2);
#pragma clang loop unroll(full)
    for (uint u = 0; u < 8u; ++u)
      dst[u] = src[u];
  } else if constexpr (FMT == KV_FMT_Q4) {
    device const uchar *row = cache_head + ulong(slot) * NVFP4_ROW_BYTES_D128;
    uint grp0 = lc >> 4;
    half s0 = *(device const half *)(row + 64u + grp0 * 2u);
    half s1 = *(device const half *)(row + 64u + (grp0 + 1u) * 2u);
    device const uint *wp = (device const uint *)(row + (lc >> 1));
#pragma clang loop unroll(full)
    for (uint u = 0; u < 4u; ++u) {
      uint w = wp[u];
      half sc = (u < 2u) ? s0 : s1;
      half4 a = half4(NVFP4_PAIR[w & 255u], NVFP4_PAIR[(w >> 8) & 255u]) * sc;
      half4 b = half4(NVFP4_PAIR[(w >> 16) & 255u], NVFP4_PAIR[w >> 24]) * sc;
      dst[u * 2u + 0u] = B4(B(a.x), B(a.y), B(a.z), B(a.w));
      dst[u * 2u + 1u] = B4(B(b.x), B(b.y), B(b.z), B(b.w));
    }
  } else {
    device const uchar *row = cache_head + ulong(slot) * KV_Q8_ROW_BYTES_D128;
    float sc = float(*(device const half *)(row + 128u + (lc >> 5) * 2u));
    device const char4 *qp = (device const char4 *)(row + lc);
#pragma clang loop unroll(full)
    for (uint u = 0; u < 8u; ++u) {
      float4 v = float4(qp[u]) * sc;
      dst[u] = B4(B(v.x), B(v.y), B(v.z), B(v.w));
    }
  }
}

template <uint K_FMT, uint V_FMT, bool HAS_REL, bool HAS_SINK, bool HAS_GATE>
inline void kv_flash_prefill_d128_impl(
    device const B *q, device const uchar *k_cache, device const uchar *v_cache,
    device const B *r, device const B *rel_proj, device const B *sinks,
    device const B *gate, device B *out, constant uint *p, uint3 g, uint tid,
    uint lane, uint sg, threadgroup B (&tg_kv)[32][136],
    threadgroup B (&tg_rel)[HAS_REL ? 96 : 1][HAS_REL ? 20 : 1]) {
  uint past = p[0], count = p[1], cap = p[2], n_heads = p[3];
  uint n_kv = p[4], window = p[5], rel_ext = p[6];
  float scale = as_type<float>(p[7]);

  uint head = g.x;
  uint gqa = n_heads / n_kv;
  uint kv_h = head / gqa;
  uint q_blk_start = g.y * 64u;
  ulong k_stride_b = K_FMT == KV_FMT_Q8 ? ulong(KV_Q8_ROW_BYTES_D128)
                                        : (K_FMT == KV_FMT_Q4 ? ulong(NVFP4_ROW_BYTES_D128) : 256ul);
  ulong v_stride_b = V_FMT == KV_FMT_Q8 ? ulong(KV_Q8_ROW_BYTES_D128)
                                        : (V_FMT == KV_FMT_Q4 ? ulong(NVFP4_ROW_BYTES_D128) : 256ul);
  device const uchar *k_head = k_cache + ulong(kv_h) * ulong(cap) * k_stride_b;
  device const uchar *v_head = v_cache + ulong(kv_h) * ulong(cap) * v_stride_b;

#ifdef QD_MMA_TILES
  uint2 at = block_coord(lane);
  for (uint sub = 0; sub < 2u; ++sub) {
    uint sub_start = q_blk_start + sub * 32u;
    if (sub_start >= count)
      break;
    uint sub_end = min(count, sub_start + 32u);
    uint q_row = sub_start + sg * 8u + at.y;
    uint safe_row = min(q_row, count - 1u);
    ulong q_off = (ulong(safe_row) * n_heads + head) * 128u;

    B4 r_reg[4];
    if (HAS_REL) {
      device const B4 *rp = (device const B4 *)(r + (ulong(safe_row) * n_heads + head) * 16u);
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j)
        r_reg[j] = rp[j];
    }

    simdgroup_float8x8 acc[16];
#pragma clang loop unroll(full)
    for (uint c = 0; c < 16u; ++c)
      acc[c] = simdgroup_float8x8(0.0f);

    float largest = -INFINITY, denom = 0.0f;
    if (HAS_SINK && q_row < count) {
      largest = float(sinks[ulong(q_row) * n_heads + head]) * KV_LOG2E;
      denom = 1.0f;
    }

    uint q_min_pos = past + sub_start;
    uint q_max_pos = past + sub_end - 1u;
    uint k_start = (window > 0u && q_min_pos + 1u > window) ? (q_min_pos + 1u - window) : 0u;
    uint k_limit = q_max_pos + 1u;

    for (uint first = k_start; first < k_limit; first += 32u) {
      kv_stage_tile32_d128<K_FMT>(k_head, cap, window, first, k_limit, tid, tg_kv);

      uint k_last = min(first + 31u, k_limit - 1u);
      uint d_lo = (q_min_pos > k_last) ? (q_min_pos - k_last) : 0u;
      bool has_rel_tile =
          HAS_REL && (rel_ext > 0u) && (d_lo < rel_ext) && (q_max_pos >= first);
      if (HAS_REL && has_rel_tile) {
        uint d_hi = min(rel_ext - 1u, q_max_pos - first);
        uint d_cnt = d_hi - d_lo + 1u;
        uint dim = tid >> 3;
        uint lane8 = tid & 7u;
        for (uint off = lane8; off < d_cnt; off += 8u)
          tg_rel[off][dim] = rel_proj[ulong(dim) * rel_ext + (d_lo + off)];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      simdgroup_float8x8 score[4];
#pragma clang loop unroll(full)
      for (uint kb = 0; kb < 4u; ++kb)
        score[kb] = simdgroup_float8x8(0.0f);

      for (uint c = 0; c < 128u; c += 32u) {
        auto qv = *(device const vec<B, 8> *)(q + q_off + c + at.x * 4u);
#pragma clang loop unroll(full)
        for (uint kb = 0; kb < 4u; ++kb) {
          uint k0 = kb * 8u + at.x;
          B4 ka = *(threadgroup const B4 *)(&tg_kv[k0][c + at.y * 4u]);
          B4 kbv = *(threadgroup const B4 *)(&tg_kv[k0 + 1u][c + at.y * 4u]);
#pragma clang loop unroll(full)
          for (uint t = 0; t < 4u; ++t) {
            simdgroup_float8x8 left = lane_block(float(qv[t]), float(qv[4u + t]));
            simdgroup_float8x8 right = lane_block(float(ka[t]), float(kbv[t]));
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(score[kb], left, right, score[kb]);
          }
        }
      }

      float peak = largest;
      uint q_pos = past + q_row;
#pragma clang loop unroll(full)
      for (uint kb = 0; kb < 4u; ++kb) {
#pragma clang loop unroll(full)
        for (uint e = 0; e < 2u; ++e) {
          uint key = first + kb * 8u + at.x + e;
          bool valid = (q_row < count) && (key <= q_pos) &&
                       (window == 0u || (q_pos - key) < window);
          float logit = -INFINITY;
          if (valid) {
            float sc = score[kb].thread_elements()[e] * scale;
            if (HAS_REL && has_rel_tile) {
              uint dist = q_pos - key;
              if (dist < rel_ext) {
                threadgroup const B4 *rp =
                    (threadgroup const B4 *)(&tg_rel[dist - d_lo][0]);
                float rdot = 0.0f;
#pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                  float4 rv = float4(r_reg[j]);
                  float4 pv = float4(rp[j]);
                  rdot = fma(rv.x, pv.x,
                             fma(rv.y, pv.y, fma(rv.z, pv.z, fma(rv.w, pv.w, rdot))));
                }
                sc += rdot;
              }
            }
            logit = sc * KV_LOG2E;
          }
          score[kb].thread_elements()[e] = logit;
          peak = max(peak, logit);
        }
      }

      peak = max(peak, simd_shuffle_xor(peak, 1));
      peak = max(peak, simd_shuffle_xor(peak, 8));
      float prev = isinf(peak) ? 1.0f : fast::exp2(largest - peak);
      float mass = 0.0f;
#pragma clang loop unroll(full)
      for (uint kb = 0; kb < 4u; ++kb) {
#pragma clang loop unroll(full)
        for (uint e = 0; e < 2u; ++e) {
          float logit = score[kb].thread_elements()[e];
          float w = logit == -INFINITY ? 0.0f : fast::exp2(logit - peak);
          score[kb].thread_elements()[e] = w;
          mass += w;
        }
      }
      mass += simd_shuffle_xor(mass, 1);
      mass += simd_shuffle_xor(mass, 8);
      denom = denom * prev + mass;
      largest = peak;

      threadgroup_barrier(mem_flags::mem_threadgroup);
      kv_stage_tile32_d128<V_FMT>(v_head, cap, window, first, k_limit, tid, tg_kv);
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
      for (uint c = 0; c < 16u; ++c)
        acc[c] = lane_block(acc[c].thread_elements()[0] * prev,
                            acc[c].thread_elements()[1] * prev);

#pragma clang loop unroll(full)
      for (uint kb = 0; kb < 4u; ++kb) {
        uint k_row = kb * 8u + at.y;
#pragma clang loop unroll(full)
        for (uint c = 0; c < 16u; c += 4u) {
          auto vv = *(threadgroup const vec<B, 8> *)(&tg_kv[k_row][c * 8u + at.x * 4u]);
#pragma clang loop unroll(full)
          for (uint t = 0; t < 4u; ++t) {
            simdgroup_float8x8 right = lane_block(float(vv[t]), float(vv[4u + t]));
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(acc[c + t], score[kb], right, acc[c + t]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_row < count) {
      float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
      ulong base = (ulong(q_row) * n_heads + head) * 128u;
#pragma clang loop unroll(full)
      for (uint grp = 0; grp < 4u; ++grp) {
#pragma clang loop unroll(full)
        for (uint e = 0; e < 2u; ++e) {
          uint col0 = grp * 32u + (at.x + e) * 4u;
          float4 v = float4(acc[grp * 4u + 0u].thread_elements()[e],
                            acc[grp * 4u + 1u].thread_elements()[e],
                            acc[grp * 4u + 2u].thread_elements()[e],
                            acc[grp * 4u + 3u].thread_elements()[e]) * inv;
          if (HAS_GATE) {
            B4 g4 = *(device const B4 *)(gate + base + col0);
            v = float4(v.x * kv_sigmoid(float(g4.x)), v.y * kv_sigmoid(float(g4.y)),
                       v.z * kv_sigmoid(float(g4.z)), v.w * kv_sigmoid(float(g4.w)));
          }
          *(device B4 *)(out + base + col0) = B4(v);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#else
  uint2 at = kv_patch(lane);
  uint q_blk_end = min(count, q_blk_start + 64u);
  uint rows[2] = {q_blk_start + sg * 16u + at.y,
                  q_blk_start + sg * 16u + at.y + 8u};

  B8 q_reg[8];
  device const B *q0 =
      q + (ulong(min(rows[0], count - 1u)) * n_heads + head) * 128u + at.x;
  device const B *q1 =
      q + (ulong(min(rows[1], count - 1u)) * n_heads + head) * 128u + at.x;
#pragma clang loop unroll(full)
  for (uint d = 0; d < 8u; ++d)
    q_reg[d] = kv_load_dev(q0 + d * 16u, q1 + d * 16u);

  B4 r0[4], r1[4];
  if (HAS_REL) {
    device const B4 *rp0 =
        (device const B4 *)(r + (ulong(min(rows[0], count - 1u)) * n_heads + head) * 16u);
    device const B4 *rp1 =
        (device const B4 *)(r + (ulong(min(rows[1], count - 1u)) * n_heads + head) * 16u);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      r0[j] = rp0[j];
      r1[j] = rp1[j];
    }
  }

  F8 acc[4][2];
#pragma clang loop unroll(full)
  for (uint t = 0; t < 4u; ++t)
    acc[t][0] = acc[t][1] = F8(0.0f);

  float2 largest = float2(-INFINITY);
  float2 denom = float2(0.0f);
  if (HAS_SINK) {
    if (rows[0] < count) {
      largest[0] = float(sinks[ulong(rows[0]) * n_heads + head]) * KV_LOG2E;
      denom[0] = 1.0f;
    }
    if (rows[1] < count) {
      largest[1] = float(sinks[ulong(rows[1]) * n_heads + head]) * KV_LOG2E;
      denom[1] = 1.0f;
    }
  }

  uint q_min_pos = past + q_blk_start;
  uint q_max_pos = past + q_blk_end - 1u;
  uint k_start = (window > 0u && q_min_pos + 1u > window)
                     ? (q_min_pos + 1u - window)
                     : 0u;
  uint k_limit = q_max_pos + 1u;

  for (uint first = k_start; first < k_limit; first += 32u) {
    kv_stage_tile32_d128<K_FMT>(k_head, cap, window, first, k_limit, tid, tg_kv);

    uint k_last = min(first + 31u, k_limit - 1u);
    uint d_lo = (q_min_pos > k_last) ? (q_min_pos - k_last) : 0u;
    bool has_rel_tile =
        HAS_REL && (rel_ext > 0u) && (d_lo < rel_ext) && (q_max_pos >= first);
    if (HAS_REL && has_rel_tile) {
      uint d_hi = min(rel_ext - 1u, q_max_pos - first);
      uint d_cnt = d_hi - d_lo + 1u;
      uint dim = tid >> 3;
      uint lane8 = tid & 7u;
      for (uint off = lane8; off < d_cnt; off += 8u)
        tg_rel[off][dim] = rel_proj[ulong(dim) * rel_ext + (d_lo + off)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    F8 s[2] = {F8(0.0f), F8(0.0f)};
#pragma clang loop unroll(full)
    for (uint d = 0; d < 8u; ++d) {
      uint ch = d * 16u + at.x;
      kv_score_step(s[0], s[1], q_reg[d],
                    kv_load_tg(&tg_kv[at.y][ch], &tg_kv[at.y + 8u][ch]),
                    kv_load_tg(&tg_kv[16u + at.y][ch], &tg_kv[24u + at.y][ch]));
    }

    float2 peak = float2(-INFINITY);
    bool valid[2][8];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f) {
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i) {
        uint key = first + f * 16u + at.x + (i & 3u);
        uint row = rows[i >> 2];
        uint q_pos = past + row;
        bool v = (row < count) && (key <= q_pos) &&
                 (window == 0u || (q_pos - key) < window);
        valid[f][i] = v;
        if (v) {
          float sc = s[f][i] * scale;
          if (HAS_REL && has_rel_tile) {
            uint dist = q_pos - key;
            if (dist < rel_ext) {
              threadgroup const B4 *rp =
                  (threadgroup const B4 *)(&tg_rel[dist - d_lo][0]);
              float rdot = 0.0f;
#pragma clang loop unroll(full)
              for (uint j = 0; j < 4u; ++j) {
                float4 rv = float4((i < 4u) ? r0[j] : r1[j]);
                float4 pv = float4(rp[j]);
                rdot = fma(rv.x, pv.x,
                           fma(rv.y, pv.y, fma(rv.z, pv.z, fma(rv.w, pv.w, rdot))));
              }
              sc += rdot;
            }
          }
          s[f][i] = sc * KV_LOG2E;
        } else {
          s[f][i] = -INFINITY;
        }
        peak[i >> 2] = max(peak[i >> 2], s[f][i]);
      }
    }

    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 8));
    peak = max(largest, peak);
    float2 prev = select(fast::exp2(largest - peak), float2(1.0f), isinf(peak));
    float2 mass[2];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f) {
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i)
        s[f][i] = valid[f][i] ? fast::exp2(s[f][i] - peak[i >> 2]) : 0.0f;
      mass[f] = float2((s[f][0] + s[f][1]) + (s[f][2] + s[f][3]),
                       (s[f][4] + s[f][5]) + (s[f][6] + s[f][7]));
      mass[f] += simd_shuffle_xor(mass[f], 1);
      mass[f] += simd_shuffle_xor(mass[f], 8);
    }
    denom = (denom * prev + mass[0]) + mass[1];
    largest = peak;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    kv_stage_tile32_d128<V_FMT>(v_head, cap, window, first, k_limit, tid, tg_kv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    F8 rescale = F8(prev[0], prev[0], prev[0], prev[0],
                    prev[1], prev[1], prev[1], prev[1]);
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t) {
      acc[t][0] *= rescale;
      acc[t][1] *= rescale;
      uint c0 = t * 32u + at.x;
      uint c1 = c0 + 16u;
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2u; ++f) {
        uint k0 = f * 16u + at.y;
        uint k1 = k0 + 8u;
        kv_value_step(acc[t][0], acc[t][1], s[f],
                      kv_load_tg(&tg_kv[k0][c0], &tg_kv[k1][c0]),
                      kv_load_tg(&tg_kv[k0][c1], &tg_kv[k1][c1]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma clang loop unroll(full)
  for (uint h = 0; h < 2u; ++h) {
    if (rows[h] >= count)
      continue;
    float inv = denom[h] > 0.0f ? (1.0f / denom[h]) : 0.0f;
    ulong base = (ulong(rows[h]) * n_heads + head) * 128u;
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < 2u; ++j) {
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
          uint col = t * 32u + j * 16u + at.x + c;
          float val = acc[t][j][h * 4u + c] * inv;
          if (HAS_GATE)
            val *= kv_sigmoid(float(gate[base + col]));
          out[base + col] = B(val);
        }
      }
    }
  }
#endif
}

#define KV_FLASH_PREFILL(NAME, K_FMT, V_FMT, HAS_REL, HAS_SINK, HAS_GATE)      \
  kernel void NAME(device const B *q, device const uchar *k_cache,             \
                   device const uchar *v_cache, device const B *r,             \
                   device const B *rel_proj, device const B *sinks,            \
                   device const B *gate, device B *out,                        \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint tid [[thread_index_in_threadgroup]],                   \
                   uint lane [[thread_index_in_simdgroup]],                    \
                   uint sg [[simdgroup_index_in_threadgroup]]) {               \
    threadgroup B tg_kv[32][136];                                              \
    threadgroup B tg_rel[(HAS_REL) ? 96 : 1][(HAS_REL) ? 20 : 1];              \
    kv_flash_prefill_d128_impl<K_FMT, V_FMT, HAS_REL, HAS_SINK, HAS_GATE>(     \
        q, k_cache, v_cache, r, rel_proj, sinks, gate, out, p, g, tid, lane,   \
        sg, tg_kv, tg_rel);                                                    \
  }

KV_FLASH_PREFILL(kv_flash_prefill_d128_bf16, KV_FMT_BF16, KV_FMT_BF16, false, false, false)
KV_FLASH_PREFILL(kv_flash_prefill_d128_q4, KV_FMT_Q4, KV_FMT_Q4, false, false, false)
KV_FLASH_PREFILL(kv_flash_prefill_d128_q8, KV_FMT_Q8, KV_FMT_Q8, false, false, false)
KV_FLASH_PREFILL(kv_flash_prefill_d128_k8v4, KV_FMT_Q8, KV_FMT_Q4, false, false, false)
KV_FLASH_PREFILL(kv_flash_prefill_d128_gate_bf16, KV_FMT_BF16, KV_FMT_BF16, false, false, true)
KV_FLASH_PREFILL(kv_flash_prefill_d128_gate_q4, KV_FMT_Q4, KV_FMT_Q4, false, false, true)
KV_FLASH_PREFILL(kv_flash_prefill_d128_rel_sink_gate_bf16, KV_FMT_BF16, KV_FMT_BF16, true, true, true)
KV_FLASH_PREFILL(kv_flash_prefill_d128_rel_sink_gate_q4, KV_FMT_Q4, KV_FMT_Q4, true, true, true)
#undef KV_FLASH_PREFILL

// ---- Register-streaming split-K GQA decode for Q8_0 / K8+V4 (D = 128) -------
// Zero threadgroup memory, zero barriers. One SIMD group per query head sharing
// a KV head; each lane holds 4 channels in registers and streams quantized K/V.
// Outputs [rows, n_heads, parts, 130] = (max, sum, o[128]) for kv_decode_reduce_d128.
// p: start, cap, parts, n_heads, n_kv, scale_bits.
// Grid: (n_kv, rows, parts), width 32 * gqa (gqa <= 16).
template <uint V_FMT>
inline void kv_decode_stream_d128_impl(device const B *q,
                                       device const uchar *kc,
                                       device const uchar *vc,
                                       device float *partial,
                                       constant uint *p, uint3 g, uint sg,
                                       uint lane) {
  uint start = p[0], cap = p[1], parts = p[2], n_heads = p[3], n_kv = p[4];
  float scale = as_type<float>(p[5]) * KV_LOG2E;
  uint kv = g.x, row = g.y, part = g.z, gqa = n_heads / n_kv;
  uint h = kv * gqa + sg;
  uint span = start + row + 1u;
  uint per = (span + parts - 1u) / parts;
  uint k_lo = min(span, part * per), k_hi = min(span, k_lo + per);
  uint col = lane * 4u;
  float4 qv = float4(*(device const B4 *)(q + (ulong(row) * n_heads + h) * 128u + col)) * scale;
  device const uchar *kh = kc + ulong(kv) * ulong(cap) * ulong(KV_Q8_ROW_BYTES_D128);
  constexpr ulong v_stride =
      V_FMT == KV_FMT_Q8 ? ulong(KV_Q8_ROW_BYTES_D128) : ulong(NVFP4_ROW_BYTES_D128);
  device const uchar *vh = vc + ulong(kv) * ulong(cap) * v_stride;
  float m = -1e30f, l = 0.0f;
  float4 o = float4(0.0f);
  for (uint kp = k_lo; kp < k_hi; ++kp) {
    float4 kv4 = kv_q8_load4_d128(kh + ulong(kp) * ulong(KV_Q8_ROW_BYTES_D128), lane);
    float4 d4 = qv * kv4;
    float s = simd_sum((d4.x + d4.y) + (d4.z + d4.w));
    float m_new = max(m, s);
    float alpha = exp2(m - m_new);
    float pr = exp2(s - m_new);
    l = l * alpha + pr;
    device const uchar *vr = vh + ulong(kp) * v_stride;
    float4 vv4;
    if constexpr (V_FMT == KV_FMT_Q8) {
      vv4 = kv_q8_load4_d128(vr, lane);
    } else {
      ushort vw = *(device const ushort *)(vr + lane * 2u);
      half vs = *(device const half *)(vr + 64u + (lane >> 2) * 2u);
      vv4 = nvfp4_decode4_f32(vw, vs);
    }
    o = fma(float4(pr), vv4, o * alpha);
    m = m_new;
  }
  device float *dst = partial + ((ulong(row) * n_heads + h) * parts + part) * 130u;
  if (!lane) {
    dst[0] = m;
    dst[1] = l;
  }
  dst[2u + col + 0u] = o.x;
  dst[2u + col + 1u] = o.y;
  dst[2u + col + 2u] = o.z;
  dst[2u + col + 3u] = o.w;
}

kernel void kv_decode_stream_d128_q8(device const B *q, device const uchar *kc,
                                     device const uchar *vc, device float *partial,
                                     constant uint *p [[buffer(15)]],
                                     uint3 g [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  kv_decode_stream_d128_impl<KV_FMT_Q8>(q, kc, vc, partial, p, g, sg, lane);
}

kernel void kv_decode_stream_d128_k8v4(device const B *q, device const uchar *kc,
                                       device const uchar *vc, device float *partial,
                                       constant uint *p [[buffer(15)]],
                                       uint3 g [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
  kv_decode_stream_d128_impl<KV_FMT_Q4>(q, kc, vc, partial, p, g, sg, lane);
}

// ---- 3. GQA-Fused Split-K Decode Attention (head_dim = 128) ----------------
// One threadgroup owns 1 KV head (sharing K/V/rel_proj DRAM loads across all
// GQA Q heads!), 1 query row, and 1 key partition. 4 simdgroups (width 128)
// split into 8 independent 16-lane sub-workers (8 channels/lane, 2 keys per
// simdgroup per loop iteration = 2x ALU/SFU/shuffle throughput and exact 1:1
// lane match for d_rel=16 relative position bias).
//
// Buffers (uniform 7 slots):
//   0: q, 1: k_cache, 2: v_cache, 3: r, 4: rel_proj, 5: sinks, 6: partial
// Params:
//   p[0]=start_pos, p[1]=cap, p[2]=parts, p[3]=n_heads,
//   p[4]=n_kv, p[5]=window (0=global), p[6]=rel_ext, p[7]=scale_bits
// Grid: (n_kv, rows, parts), width 128.

static inline float kv_sub16_sum(float v) {
  v += simd_shuffle_xor(v, 1);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 4);
  v += simd_shuffle_xor(v, 8);
  return v;
}

template <bool IS_Q4>
inline void kv_load_lane8(device const uchar *cache_head, uint slot, uint slane,
                          thread float4 &lo, thread float4 &hi) {
  if (!IS_Q4) {
    device const B4 *p =
        (device const B4 *)(cache_head + ulong(slot) * 256u + slane * 16u);
    lo = float4(p[0]);
    hi = float4(p[1]);
  } else {
    device const uchar *row = cache_head + ulong(slot) * NVFP4_ROW_BYTES_D128;
    uint w = *(device const uint *)(row + slane * 4u);
    half hs = *(device const half *)(row + 64u + (slane >> 1) * 2u);
    half4 a = half4(NVFP4_PAIR[w & 255u], NVFP4_PAIR[(w >> 8) & 255u]) * hs;
    half4 b = half4(NVFP4_PAIR[(w >> 16) & 255u], NVFP4_PAIR[w >> 24]) * hs;
    lo = float4(a);
    hi = float4(b);
  }
}

template <uint STATIC_GQA, bool IS_Q4, bool HAS_REL, bool HAS_SINK,
          uint OUT_MODE = 0u, bool IS_BIDIR = false>
inline void kv_decode_gqa_d128_impl(device const B *q,
                                    device const uchar *k_cache,
                                    device const uchar *v_cache,
                                    device const B *r,
                                    device const B *rel_proj,
                                    device const B *sinks,
                                    device float *partial,
                                    device const B *gate, device B *out,
                                    constant uint *p, uint3 g, uint sg,
                                    uint lane,
                                    threadgroup float (&sm_m)[8],
                                    threadgroup float (&sm_l)[8],
                                    threadgroup float (&sm_o)[8][128]) {
  uint start_pos = p[0], cap = p[1], parts = p[2];
  uint n_heads = p[3] & 0xFFFFu;
  uint blk_rows = p[3] >> 16;
  uint n_kv = p[4], window = p[5], rel_ext = p[6];
  float scale = as_type<float>(p[7]);

  uint kv_h = g.x, row = g.y, part = g.z;
  uint gqa = STATIC_GQA ? STATIC_GQA : (n_heads / n_kv);
  uint h0 = kv_h * gqa;
  uint q_pos = start_pos + row;

  uint sub = lane >> 4;
  uint slane = lane & 15u;
  uint worker = sg * 2u + sub;

  constexpr uint MAX_G = STATIC_GQA ? STATIC_GQA : 8u;
  float4 qa[MAX_G], qb[MAX_G], oa[MAX_G], ob[MAX_G];
  float m[MAX_G], l[MAX_G];
  float rv[HAS_REL ? MAX_G : 1];

  float sc2 = scale * KV_LOG2E;
  for (uint j = 0; j < gqa; ++j) {
    uint h = h0 + j;
    device const B4 *qp =
        (device const B4 *)(q + (ulong(row) * n_heads + h) * 128u + slane * 8u);
    qa[j] = float4(qp[0]) * sc2;
    qb[j] = float4(qp[1]) * sc2;
    oa[j] = float4(0.0f);
    ob[j] = float4(0.0f);
    if (HAS_SINK && part == 0u && worker == 0u) {
      m[j] = float(sinks[ulong(row) * n_heads + h]) * KV_LOG2E;
      l[j] = 1.0f;
    } else {
      m[j] = -1e30f;
      l[j] = 0.0f;
    }
    if (HAS_REL) {
      device const B *rp = r + (ulong(row) * n_heads + h) * 16u;
      rv[j] = float(rp[slane]) * KV_LOG2E;
    }
  }

  ulong row_stride_b = IS_Q4 ? ulong(NVFP4_ROW_BYTES_D128) : 256ul;
  device const uchar *k_head = k_cache + ulong(kv_h) * ulong(cap) * row_stride_b;
  device const uchar *v_head = v_cache + ulong(kv_h) * ulong(cap) * row_stride_b;

  if (IS_BIDIR) {
    uint prefix_len = start_pos;
    uint k_begin =
        (window > 0u && prefix_len > window) ? (prefix_len - window) : 0u;
    uint ctx_len = prefix_len - k_begin;
    uint span = ctx_len + blk_rows;
    uint per = (span + parts - 1u) / parts;
    uint idx_lo = part * per;
    uint idx_hi = min(span, idx_lo + per);

    for (uint idx = idx_lo + worker; idx < idx_hi; idx += 8u) {
      float4 ka, kb, va, vb;
      if (idx < ctx_len) {
        uint kp = k_begin + idx;
        uint slot = window ? (kp % cap) : kp;
        kv_load_lane8<IS_Q4>(k_head, slot, slane, ka, kb);
        kv_load_lane8<IS_Q4>(v_head, slot, slane, va, vb);
      } else {
        uint br = idx - ctx_len;
        ulong boff = (ulong(br) * n_kv + kv_h) * 128u + slane * 8u;
        device const B4 *kbp = (device const B4 *)(r + boff);
        device const B4 *vbp = (device const B4 *)(rel_proj + boff);
        ka = float4(kbp[0]);
        kb = float4(kbp[1]);
        va = float4(vbp[0]);
        vb = float4(vbp[1]);
      }
      for (uint j = 0; j < gqa; ++j) {
        float4 qaj = qa[j], qbj = qb[j];
        float dot = fma(qaj.x, ka.x, fma(qaj.y, ka.y, fma(qaj.z, ka.z, qaj.w * ka.w)));
        dot = fma(qbj.x, kb.x, fma(qbj.y, kb.y, fma(qbj.z, kb.z, fma(qbj.w, kb.w, dot))));
        float sc = kv_sub16_sum(dot);
        float m_new = max(m[j], sc);
        float alpha = fast::exp2(m[j] - m_new);
        float beta = fast::exp2(sc - m_new);
        oa[j] = fma(float4(beta), va, oa[j] * alpha);
        ob[j] = fma(float4(beta), vb, ob[j] * alpha);
        l[j] = fma(l[j], alpha, beta);
        m[j] = m_new;
      }
    }
  } else {
    uint k_begin =
        (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    uint k_end = q_pos + 1u;
    uint span = k_end - k_begin;
    uint per = (span + parts - 1u) / parts;
    uint k_lo = k_begin + part * per;
    uint k_hi = min(k_end, k_lo + per);

    uint rel_lo = (HAS_REL && rel_ext > 0u)
                      ? ((q_pos + 1u > rel_ext) ? (q_pos + 1u - rel_ext) : 0u)
                      : k_end;
    uint far_hi = min(k_hi, rel_lo);

    // Phase 1: Far keys (dist >= rel_ext) -- branchless, 8 keys/iter per TG.
    for (uint kp = k_lo + worker; kp < far_hi; kp += 8u) {
      uint slot = window ? (kp % cap) : kp;
      float4 ka, kb, va, vb;
      kv_load_lane8<IS_Q4>(k_head, slot, slane, ka, kb);
      kv_load_lane8<IS_Q4>(v_head, slot, slane, va, vb);
      for (uint j = 0; j < gqa; ++j) {
        float4 qaj = qa[j], qbj = qb[j];
        float dot = fma(qaj.x, ka.x, fma(qaj.y, ka.y, fma(qaj.z, ka.z, qaj.w * ka.w)));
        dot = fma(qbj.x, kb.x, fma(qbj.y, kb.y, fma(qbj.z, kb.z, fma(qbj.w, kb.w, dot))));
        float sc = kv_sub16_sum(dot);
        float m_new = max(m[j], sc);
        float alpha = fast::exp2(m[j] - m_new);
        float beta = fast::exp2(sc - m_new);
        oa[j] = fma(float4(beta), va, oa[j] * alpha);
        ob[j] = fma(float4(beta), vb, ob[j] * alpha);
        l[j] = fma(l[j], alpha, beta);
        m[j] = m_new;
      }
    }

    // Phase 2: Near keys (dist < rel_ext) -- fuse dot + rel_proj into 1 sub16_sum.
    if (HAS_REL) {
      uint near_lo = max(k_lo, rel_lo);
      for (uint kp = near_lo + worker; kp < k_hi; kp += 8u) {
        uint slot = window ? (kp % cap) : kp;
        float4 ka, kb, va, vb;
        kv_load_lane8<IS_Q4>(k_head, slot, slane, ka, kb);
        kv_load_lane8<IS_Q4>(v_head, slot, slane, va, vb);
        uint dist = q_pos - kp;
        float rproj = float(rel_proj[ulong(slane) * rel_ext + dist]);
        for (uint j = 0; j < gqa; ++j) {
          float4 qaj = qa[j], qbj = qb[j];
          float dot = fma(qaj.x, ka.x, fma(qaj.y, ka.y, fma(qaj.z, ka.z, qaj.w * ka.w)));
          dot = fma(qbj.x, kb.x, fma(qbj.y, kb.y, fma(qbj.z, kb.z, fma(qbj.w, kb.w, dot))));
          dot = fma(rv[j], rproj, dot);
          float sc = kv_sub16_sum(dot);
          float m_new = max(m[j], sc);
          float alpha = fast::exp2(m[j] - m_new);
          float beta = fast::exp2(sc - m_new);
          oa[j] = fma(float4(beta), va, oa[j] * alpha);
          ob[j] = fma(float4(beta), vb, ob[j] * alpha);
          l[j] = fma(l[j], alpha, beta);
          m[j] = m_new;
        }
      }
    }
  }

  for (uint j = 0; j < gqa; ++j) {
    if (!slane) {
      sm_m[worker] = m[j];
      sm_l[worker] = l[j];
    }
    sm_o[worker][slane * 8u + 0u] = oa[j].x;
    sm_o[worker][slane * 8u + 1u] = oa[j].y;
    sm_o[worker][slane * 8u + 2u] = oa[j].z;
    sm_o[worker][slane * 8u + 3u] = oa[j].w;
    sm_o[worker][slane * 8u + 4u] = ob[j].x;
    sm_o[worker][slane * 8u + 5u] = ob[j].y;
    sm_o[worker][slane * 8u + 6u] = ob[j].z;
    sm_o[worker][slane * 8u + 7u] = ob[j].w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      float gm = -INFINITY;
      for (uint s = 0u; s < 8u; ++s)
        if (sm_l[s] > 0.0f)
          gm = max(gm, sm_m[s]);
      float gl = 0.0f;
      float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
      for (uint s = 0u; s < 8u; ++s) {
        if (sm_l[s] == 0.0f)
          continue;
        float w = fast::exp2(sm_m[s] - gm);
        gl = fma(w, sm_l[s], gl);
        o0 = fma(w, sm_o[s][lane * 4u + 0u], o0);
        o1 = fma(w, sm_o[s][lane * 4u + 1u], o1);
        o2 = fma(w, sm_o[s][lane * 4u + 2u], o2);
        o3 = fma(w, sm_o[s][lane * 4u + 3u], o3);
      }
      uint h = h0 + j;
      if (OUT_MODE == 2u) {
        ulong oidx = (ulong(row) * n_heads + h) * 128u + lane * 4u;
        B4 gv = *(device const B4 *)(gate + oidx);
        B4 ov;
        ov[0] = B((gl > 0.0f ? (o0 / gl) : 0.0f) * kv_sigmoid(float(gv[0])));
        ov[1] = B((gl > 0.0f ? (o1 / gl) : 0.0f) * kv_sigmoid(float(gv[1])));
        ov[2] = B((gl > 0.0f ? (o2 / gl) : 0.0f) * kv_sigmoid(float(gv[2])));
        ov[3] = B((gl > 0.0f ? (o3 / gl) : 0.0f) * kv_sigmoid(float(gv[3])));
        *(device B4 *)(out + oidx) = ov;
      } else if (OUT_MODE == 1u) {
        ulong oidx = (ulong(row) * n_heads + h) * 128u + lane * 4u;
        B4 ov;
        ov[0] = B(gl > 0.0f ? (o0 / gl) : 0.0f);
        ov[1] = B(gl > 0.0f ? (o1 / gl) : 0.0f);
        ov[2] = B(gl > 0.0f ? (o2 / gl) : 0.0f);
        ov[3] = B(gl > 0.0f ? (o3 / gl) : 0.0f);
        *(device B4 *)(out + oidx) = ov;
      } else {
        device float *dst = partial + (ulong(row * n_heads + h) * parts + part) * 130u;
        if (!lane) {
          dst[0] = gm;
          dst[1] = gl;
        }
        dst[2u + lane * 4u + 0u] = o0;
        dst[2u + lane * 4u + 1u] = o1;
        dst[2u + lane * 4u + 2u] = o2;
        dst[2u + lane * 4u + 3u] = o3;
      }
    }
    if (j + 1u < gqa)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define KV_DECODE_GQA(NAME, STATIC_GQA, IS_Q4, HAS_REL, HAS_SINK)              \
  kernel void NAME(device const B *q, device const uchar *k_cache,             \
                   device const uchar *v_cache, device const B *r,             \
                   device const B *rel_proj, device const B *sinks,            \
                   device float *partial, constant uint *p [[buffer(15)]],     \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup float sm_m[8], sm_l[8];                                        \
    threadgroup float sm_o[8][128];                                            \
    kv_decode_gqa_d128_impl<STATIC_GQA, IS_Q4, HAS_REL, HAS_SINK, 0u, false>(  \
        q, k_cache, v_cache, r, rel_proj, sinks, partial, nullptr, nullptr, p, \
        g, sg, lane, sm_m, sm_l, sm_o);                                        \
  }

#define KV_DECODE_GQA_GATE(NAME, STATIC_GQA, IS_Q4, HAS_REL, HAS_SINK)         \
  kernel void NAME(device const B *q, device const uchar *k_cache,             \
                   device const uchar *v_cache, device const B *r,             \
                   device const B *rel_proj, device const B *sinks,            \
                   device const B *gate, device B *out,                        \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup float sm_m[8], sm_l[8];                                        \
    threadgroup float sm_o[8][128];                                            \
    kv_decode_gqa_d128_impl<STATIC_GQA, IS_Q4, HAS_REL, HAS_SINK, 2u, false>(  \
        q, k_cache, v_cache, r, rel_proj, sinks, nullptr, gate, out, p, g, sg, \
        lane, sm_m, sm_l, sm_o);                                               \
  }

#define KV_DECODE_GQA_BIDIR(NAME, STATIC_GQA, IS_Q4)                           \
  kernel void NAME(device const B *q, device const uchar *k_cache,             \
                   device const uchar *v_cache, device const B *k_blk,         \
                   device const B *v_blk, device const B *dummy,               \
                   device float *partial, constant uint *p [[buffer(15)]],     \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup float sm_m[8], sm_l[8];                                        \
    threadgroup float sm_o[8][128];                                            \
    kv_decode_gqa_d128_impl<STATIC_GQA, IS_Q4, false, false, 0u, true>(        \
        q, k_cache, v_cache, k_blk, v_blk, dummy, partial, nullptr, nullptr,   \
        p, g, sg, lane, sm_m, sm_l, sm_o);                                     \
  }

#define KV_DECODE_GQA_BIDIR_DIRECT(NAME, STATIC_GQA, IS_Q4)                    \
  kernel void NAME(device const B *q, device const uchar *k_cache,             \
                   device const uchar *v_cache, device const B *k_blk,         \
                   device const B *v_blk, device B *out,                       \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup float sm_m[8], sm_l[8];                                        \
    threadgroup float sm_o[8][128];                                            \
    kv_decode_gqa_d128_impl<STATIC_GQA, IS_Q4, false, false, 1u, true>(        \
        q, k_cache, v_cache, k_blk, v_blk, nullptr, nullptr, nullptr, out, p,  \
        g, sg, lane, sm_m, sm_l, sm_o);                                        \
  }

KV_DECODE_GQA(kv_decode_gqa_d128_bf16, 0, false, false, false)
KV_DECODE_GQA(kv_decode_gqa_d128_q4, 0, true, false, false)
KV_DECODE_GQA(kv_decode_gqa4_d128_bf16, 4, false, false, false)
KV_DECODE_GQA(kv_decode_gqa4_d128_q4, 4, true, false, false)
KV_DECODE_GQA(kv_decode_gqa3_d128_rel_sink_bf16, 3, false, true, true)
KV_DECODE_GQA(kv_decode_gqa3_d128_rel_sink_q4, 3, true, true, true)
KV_DECODE_GQA_GATE(kv_decode_gqa3_d128_rel_sink_gate_bf16, 3, false, true, true)
KV_DECODE_GQA_GATE(kv_decode_gqa3_d128_rel_sink_gate_q4, 3, true, true, true)
KV_DECODE_GQA_BIDIR(kv_decode_gqa_d128_bidir_bf16, 0, false)
KV_DECODE_GQA_BIDIR(kv_decode_gqa_d128_bidir_q4, 0, true)
KV_DECODE_GQA_BIDIR(kv_decode_gqa3_d128_bidir_bf16, 3, false)
KV_DECODE_GQA_BIDIR(kv_decode_gqa3_d128_bidir_q4, 3, true)
KV_DECODE_GQA_BIDIR_DIRECT(kv_decode_gqa3_d128_bidir_direct_bf16, 3, false)
KV_DECODE_GQA_BIDIR_DIRECT(kv_decode_gqa3_d128_bidir_direct_q4, 3, true)
#undef KV_DECODE_GQA
#undef KV_DECODE_GQA_GATE
#undef KV_DECODE_GQA_BIDIR
#undef KV_DECODE_GQA_BIDIR_DIRECT

// Split-K partition reduction (optionally fused with sigmoid output gate).
// Buffers: 0: partial, 1: gate (unused if !HAS_GATE), 2: out [rows, n_heads, 128].
// Params: p[0]=parts, p[1]=n_heads.
// Grid: (n_heads, rows, 1), width 128.
template <bool HAS_GATE>
inline void kv_decode_reduce_d128_impl(device const float *partial,
                                       device const B *gate, device B *out,
                                       constant uint *p, uint3 g, uint tid) {
  uint parts = p[0], n_heads = p[1];
  uint h = g.x, row = g.y;
  device const float *base = partial + ulong(row * n_heads + h) * parts * 130u;
  float gm = -INFINITY;
  for (uint pt = 0; pt < parts; ++pt) {
    float pl = base[pt * 130u + 1u];
    if (pl > 0.0f)
      gm = max(gm, base[pt * 130u + 0u]);
  }
  float gl = 0.0f, acc = 0.0f;
  for (uint pt = 0; pt < parts; ++pt) {
    float pl = base[pt * 130u + 1u];
    if (pl == 0.0f)
      continue;
    float w = fast::exp2(base[pt * 130u + 0u] - gm);
    gl = fma(w, pl, gl);
    acc = fma(w, base[pt * 130u + 2u + tid], acc);
  }
  float val = gl > 0.0f ? (acc / gl) : 0.0f;
  ulong idx = (ulong(row) * n_heads + h) * 128u + tid;
  if (HAS_GATE)
    val *= kv_sigmoid(float(gate[idx]));
  out[idx] = B(val);
}

kernel void kv_decode_reduce_d128(device const float *partial,
                                  device const B *gate, device B *out,
                                  constant uint *p [[buffer(15)]],
                                  uint3 g [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  kv_decode_reduce_d128_impl<false>(partial, gate, out, p, g, tid);
}

kernel void kv_decode_reduce_gate_d128(device const float *partial,
                                       device const B *gate, device B *out,
                                       constant uint *p [[buffer(15)]],
                                       uint3 g [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  kv_decode_reduce_d128_impl<true>(partial, gate, out, p, g, tid);
}

// ---- 4. Multi-Row Shared-KV Split-K Decode / Block-Diffusion Attention -----
// Processes up to TILE_R = 4 query rows per threadgroup for 1 Q head (tiling
// rows > 4 across grid.y = (rows + 3) / 4), loading each K/V token ONCE from
// DRAM and reusing it across the tile. Compile-time unrolling over TILE_R = 4
// guarantees 100% scalar register allocation for oa/ob/m/l (zero stack spills
// even at 45K+ context) while cutting speculative-verify & block-8 draft KV
// bandwidth up to 4x (with L2 sharing across GQA heads and row tiles).
//
// Two modes share the same 7-buffer signature and identical partial output
// layout to kv_decode_gqa (directly consumed by kv_decode_reduce[_gate]_d128):
//   IS_BIDIR = false (causal verify):
//     bufs: 0:q, 1:k_cache, 2:v_cache, 3:r, 4:rel_proj, 5:sinks, 6:partial
//     p: start_pos, cap, parts, n_heads|(rows<<16), n_kv, window, rel_ext, scale_bits
//   IS_BIDIR = true (bidirectional block-diffusion over context KV + block KV):
//     bufs: 0:q, 1:k_cache, 2:v_cache, 3:k_blk, 4:v_blk, 5:dummy, 6:partial
//     p: prefix_len, cap, parts, n_heads|(rows<<16), n_kv, window, 0, scale_bits
// Grid: (n_heads, (rows + 3) / 4, parts), width 128.
// OUT_MODE: 0=split-K partial, 1=direct BF16 out (parts==1), 2=direct gated BF16 out (parts==1)
template <bool IS_Q4, bool IS_BIDIR, bool HAS_REL, bool HAS_SINK,
          uint OUT_MODE = 0u>
inline void kv_decode_multirow_d128_impl(
    device const B *q, device const uchar *k_cache, device const uchar *v_cache,
    device const B *aux3, device const B *aux4, device const B *sinks,
    device float *partial, device const B *gate, device B *out,
    constant uint *p, uint3 g, uint tid, uint sg, uint lane,
    threadgroup float4 (&tg_qa)[4][16], threadgroup float4 (&tg_qb)[4][16],
    threadgroup float (&tg_rv)[4][16], threadgroup float (&sm_m)[8],
    threadgroup float (&sm_l)[8], threadgroup float (&sm_o)[8][128]) {
  constexpr uint TILE_R = 4u;
  uint start_pos = p[0], cap = p[1], parts = p[2];
  uint n_heads = p[3] & 0xFFFFu;
  uint rows = p[3] >> 16;
  uint n_kv = p[4], window = p[5], rel_ext = p[6];
  float scale = as_type<float>(p[7]);

  uint head = g.x, row0 = g.y * TILE_R, part = g.z;
  uint r_cnt = min(TILE_R, rows > row0 ? rows - row0 : 0u);
  if (r_cnt == 0u)
    return;

  uint kv_h = head / (n_heads / n_kv);
  uint sub = lane >> 4;
  uint slane = lane & 15u;
  uint worker = sg * 2u + sub;

  float sc2 = scale * KV_LOG2E;
  if (worker < r_cnt) {
    uint gr = row0 + worker;
    device const B4 *qp =
        (device const B4 *)(q + (ulong(gr) * n_heads + head) * 128u +
                            slane * 8u);
    tg_qa[worker][slane] = float4(qp[0]) * sc2;
    tg_qb[worker][slane] = float4(qp[1]) * sc2;
    if (HAS_REL) {
      device const B *rp = aux3 + (ulong(gr) * n_heads + head) * 16u;
      tg_rv[worker][slane] = float(rp[slane]) * KV_LOG2E;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float4 oa[TILE_R], ob[TILE_R];
  float m[TILE_R], l[TILE_R];
#pragma clang loop unroll(full)
  for (uint r = 0; r < TILE_R; ++r) {
    oa[r] = float4(0.0f);
    ob[r] = float4(0.0f);
    if (HAS_SINK && part == 0u && worker == 0u && r < r_cnt) {
      m[r] = float(sinks[ulong(row0 + r) * n_heads + head]) * KV_LOG2E;
      l[r] = 1.0f;
    } else {
      m[r] = -1e30f;
      l[r] = 0.0f;
    }
  }

  ulong row_stride_b = IS_Q4 ? ulong(NVFP4_ROW_BYTES_D128) : 256ul;
  device const uchar *k_head = k_cache + ulong(kv_h) * ulong(cap) * row_stride_b;
  device const uchar *v_head = v_cache + ulong(kv_h) * ulong(cap) * row_stride_b;

  if (IS_BIDIR) {
    uint prefix_len = start_pos;
    uint k_begin =
        (window > 0u && prefix_len > window) ? (prefix_len - window) : 0u;
    uint ctx_len = prefix_len - k_begin;
    uint span = ctx_len + rows;
    uint per = (span + parts - 1u) / parts;
    uint idx_lo = part * per;
    uint idx_hi = min(span, idx_lo + per);

    for (uint idx = idx_lo + worker; idx < idx_hi; idx += 8u) {
      float4 ka, kb, va, vb;
      if (idx < ctx_len) {
        uint kp = k_begin + idx;
        uint slot = window ? (kp % cap) : kp;
        kv_load_lane8<IS_Q4>(k_head, slot, slane, ka, kb);
        kv_load_lane8<IS_Q4>(v_head, slot, slane, va, vb);
      } else {
        uint br = idx - ctx_len;
        ulong boff = (ulong(br) * n_kv + kv_h) * 128u + slane * 8u;
        device const B4 *kbp = (device const B4 *)(aux3 + boff);
        device const B4 *vbp = (device const B4 *)(aux4 + boff);
        ka = float4(kbp[0]);
        kb = float4(kbp[1]);
        va = float4(vbp[0]);
        vb = float4(vbp[1]);
      }
#pragma clang loop unroll(full)
      for (uint r = 0; r < TILE_R; ++r) {
        if (r < r_cnt) {
          float4 qaj = tg_qa[r][slane], qbj = tg_qb[r][slane];
          float dot = fma(qaj.x, ka.x, fma(qaj.y, ka.y, fma(qaj.z, ka.z, qaj.w * ka.w)));
          dot = fma(qbj.x, kb.x, fma(qbj.y, kb.y, fma(qbj.z, kb.z, fma(qbj.w, kb.w, dot))));
          float sc = kv_sub16_sum(dot);
          float m_new = max(m[r], sc);
          float alpha = fast::exp2(m[r] - m_new);
          float beta = fast::exp2(sc - m_new);
          oa[r] = fma(float4(beta), va, oa[r] * alpha);
          ob[r] = fma(float4(beta), vb, ob[r] * alpha);
          l[r] = fma(l[r], alpha, beta);
          m[r] = m_new;
        }
      }
    }
  } else {
    uint q_min = start_pos + row0;
    uint q_max = start_pos + row0 + r_cnt - 1u;
    uint k_begin =
        (window > 0u && q_min + 1u > window) ? (q_min + 1u - window) : 0u;
    uint k_end = q_max + 1u;
    uint span = k_end - k_begin;
    uint per = (span + parts - 1u) / parts;
    uint k_lo = k_begin + part * per;
    uint k_hi = min(k_end, k_lo + per);

    // Interior keys [fast_lo, fast_hi): inside window and causal for ALL rows
    // in this tile, and strictly outside rel_ext for ALL rows (worst = q_min).
    uint fast_lo =
        (window > 0u && q_max + 1u > window) ? (q_max + 1u - window) : 0u;
    uint rel_lo = (HAS_REL && rel_ext > 0u)
                      ? ((q_min + 1u > rel_ext) ? (q_min + 1u - rel_ext) : 0u)
                      : (q_min + 1u);
    uint fast_hi = min(q_min + 1u, rel_lo);
    if (fast_lo < k_lo)
      fast_lo = k_lo;
    if (fast_hi > k_hi)
      fast_hi = k_hi;

    // Leading boundary (only when window > 0 and k_lo < fast_lo).
    uint lead_hi = min(k_hi, fast_lo);
    for (uint kp = k_lo + worker; kp < lead_hi; kp += 8u) {
      uint slot = window ? (kp % cap) : kp;
      float4 ka, kb, va, vb;
      kv_load_lane8<IS_Q4>(k_head, slot, slane, ka, kb);
      kv_load_lane8<IS_Q4>(v_head, slot, slane, va, vb);
#pragma clang loop unroll(full)
      for (uint r = 0; r < TILE_R; ++r) {
        uint qp = q_min + r;
        if (r < r_cnt && kp <= qp && (window == 0u || (qp - kp) < window)) {
          float4 qaj = tg_qa[r][slane], qbj = tg_qb[r][slane];
          float dot = fma(qaj.x, ka.x, fma(qaj.y, ka.y, fma(qaj.z, ka.z, qaj.w * ka.w)));
          dot = fma(qbj.x, kb.x, fma(qbj.y, kb.y, fma(qbj.z, kb.z, fma(qbj.w, kb.w, dot))));
          if (HAS_REL && (qp - kp) < rel_ext)
            dot = fma(tg_rv[r][slane], float(aux4[ulong(slane) * rel_ext + (qp - kp)]), dot);
          float sc = kv_sub16_sum(dot);
          float m_new = max(m[r], sc);
          float alpha = fast::exp2(m[r] - m_new);
          float beta = fast::exp2(sc - m_new);
          oa[r] = fma(float4(beta), va, oa[r] * alpha);
          ob[r] = fma(float4(beta), vb, ob[r] * alpha);
          l[r] = fma(l[r], alpha, beta);
          m[r] = m_new;
        }
      }
    }

    // Fast branchless interior: all rows valid, no rel_proj needed.
    if (fast_lo < fast_hi) {
      for (uint kp = fast_lo + worker; kp < fast_hi; kp += 8u) {
        uint slot = window ? (kp % cap) : kp;
        float4 ka, kb, va, vb;
        kv_load_lane8<IS_Q4>(k_head, slot, slane, ka, kb);
        kv_load_lane8<IS_Q4>(v_head, slot, slane, va, vb);
#pragma clang loop unroll(full)
        for (uint r = 0; r < TILE_R; ++r) {
          if (r < r_cnt) {
            float4 qaj = tg_qa[r][slane], qbj = tg_qb[r][slane];
            float dot = fma(qaj.x, ka.x, fma(qaj.y, ka.y, fma(qaj.z, ka.z, qaj.w * ka.w)));
            dot = fma(qbj.x, kb.x, fma(qbj.y, kb.y, fma(qbj.z, kb.z, fma(qbj.w, kb.w, dot))));
            float sc = kv_sub16_sum(dot);
            float m_new = max(m[r], sc);
            float alpha = fast::exp2(m[r] - m_new);
            float beta = fast::exp2(sc - m_new);
            oa[r] = fma(float4(beta), va, oa[r] * alpha);
            ob[r] = fma(float4(beta), vb, ob[r] * alpha);
            l[r] = fma(l[r], alpha, beta);
            m[r] = m_new;
          }
        }
      }
    }

    // Trailing near/causal keys [tail_lo, k_hi).
    uint tail_lo = max(k_lo, max(lead_hi, fast_hi));
    for (uint kp = tail_lo + worker; kp < k_hi; kp += 8u) {
      uint slot = window ? (kp % cap) : kp;
      float4 ka, kb, va, vb;
      kv_load_lane8<IS_Q4>(k_head, slot, slane, ka, kb);
      kv_load_lane8<IS_Q4>(v_head, slot, slane, va, vb);
#pragma clang loop unroll(full)
      for (uint r = 0; r < TILE_R; ++r) {
        uint qp = q_min + r;
        if (r < r_cnt && kp <= qp && (window == 0u || (qp - kp) < window)) {
          float4 qaj = tg_qa[r][slane], qbj = tg_qb[r][slane];
          float dot = fma(qaj.x, ka.x, fma(qaj.y, ka.y, fma(qaj.z, ka.z, qaj.w * ka.w)));
          dot = fma(qbj.x, kb.x, fma(qbj.y, kb.y, fma(qbj.z, kb.z, fma(qbj.w, kb.w, dot))));
          if (HAS_REL && (qp - kp) < rel_ext)
            dot = fma(tg_rv[r][slane], float(aux4[ulong(slane) * rel_ext + (qp - kp)]), dot);
          float sc = kv_sub16_sum(dot);
          float m_new = max(m[r], sc);
          float alpha = fast::exp2(m[r] - m_new);
          float beta = fast::exp2(sc - m_new);
          oa[r] = fma(float4(beta), va, oa[r] * alpha);
          ob[r] = fma(float4(beta), vb, ob[r] * alpha);
          l[r] = fma(l[r], alpha, beta);
          m[r] = m_new;
        }
      }
    }
  }

#pragma clang loop unroll(full)
  for (uint r = 0; r < TILE_R; ++r) {
    if (r >= r_cnt)
      break;
    uint gr = row0 + r;
    if (!slane) {
      sm_m[worker] = m[r];
      sm_l[worker] = l[r];
    }
    sm_o[worker][slane * 8u + 0u] = oa[r].x;
    sm_o[worker][slane * 8u + 1u] = oa[r].y;
    sm_o[worker][slane * 8u + 2u] = oa[r].z;
    sm_o[worker][slane * 8u + 3u] = oa[r].w;
    sm_o[worker][slane * 8u + 4u] = ob[r].x;
    sm_o[worker][slane * 8u + 5u] = ob[r].y;
    sm_o[worker][slane * 8u + 6u] = ob[r].z;
    sm_o[worker][slane * 8u + 7u] = ob[r].w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      float gm = -INFINITY;
      for (uint s = 0u; s < 8u; ++s)
        if (sm_l[s] > 0.0f)
          gm = max(gm, sm_m[s]);
      float gl = 0.0f;
      float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
      for (uint s = 0u; s < 8u; ++s) {
        if (sm_l[s] == 0.0f)
          continue;
        float w = fast::exp2(sm_m[s] - gm);
        gl = fma(w, sm_l[s], gl);
        o0 = fma(w, sm_o[s][lane * 4u + 0u], o0);
        o1 = fma(w, sm_o[s][lane * 4u + 1u], o1);
        o2 = fma(w, sm_o[s][lane * 4u + 2u], o2);
        o3 = fma(w, sm_o[s][lane * 4u + 3u], o3);
      }
      if (OUT_MODE == 2u) {
        ulong oidx = (ulong(gr) * n_heads + head) * 128u + lane * 4u;
        B4 gv = *(device const B4 *)(gate + oidx);
        B4 ov;
        ov[0] = B((gl > 0.0f ? (o0 / gl) : 0.0f) * kv_sigmoid(float(gv[0])));
        ov[1] = B((gl > 0.0f ? (o1 / gl) : 0.0f) * kv_sigmoid(float(gv[1])));
        ov[2] = B((gl > 0.0f ? (o2 / gl) : 0.0f) * kv_sigmoid(float(gv[2])));
        ov[3] = B((gl > 0.0f ? (o3 / gl) : 0.0f) * kv_sigmoid(float(gv[3])));
        *(device B4 *)(out + oidx) = ov;
      } else if (OUT_MODE == 1u) {
        ulong oidx = (ulong(gr) * n_heads + head) * 128u + lane * 4u;
        B4 ov;
        ov[0] = B(gl > 0.0f ? (o0 / gl) : 0.0f);
        ov[1] = B(gl > 0.0f ? (o1 / gl) : 0.0f);
        ov[2] = B(gl > 0.0f ? (o2 / gl) : 0.0f);
        ov[3] = B(gl > 0.0f ? (o3 / gl) : 0.0f);
        *(device B4 *)(out + oidx) = ov;
      } else {
        device float *dst =
            partial + (ulong(gr * n_heads + head) * parts + part) * 130u;
        if (!lane) {
          dst[0] = gm;
          dst[1] = gl;
        }
        dst[2u + lane * 4u + 0u] = o0;
        dst[2u + lane * 4u + 1u] = o1;
        dst[2u + lane * 4u + 2u] = o2;
        dst[2u + lane * 4u + 3u] = o3;
      }
    }
    if (r + 1u < r_cnt)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  (void)tid;
}

#define KV_DECODE_MULTIROW(NAME, IS_Q4, IS_BIDIR, HAS_REL, HAS_SINK)           \
  kernel void NAME(device const B *q, device const uchar *k_cache,             \
                   device const uchar *v_cache, device const B *aux3,          \
                   device const B *aux4, device const B *sinks,                \
                   device float *partial, constant uint *p [[buffer(15)]],     \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint tid [[thread_index_in_threadgroup]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup float4 tg_qa[4][16], tg_qb[4][16];                             \
    threadgroup float tg_rv[4][16];                                            \
    threadgroup float sm_m[8], sm_l[8];                                        \
    threadgroup float sm_o[8][128];                                            \
    kv_decode_multirow_d128_impl<IS_Q4, IS_BIDIR, HAS_REL, HAS_SINK, 0u>(      \
        q, k_cache, v_cache, aux3, aux4, sinks, partial, nullptr, nullptr, p,  \
        g, tid, sg, lane, tg_qa, tg_qb, tg_rv, sm_m, sm_l, sm_o);              \
  }

#define KV_DECODE_MULTIROW_GATE(NAME, IS_Q4, HAS_REL, HAS_SINK)                \
  kernel void NAME(device const B *q, device const uchar *k_cache,             \
                   device const uchar *v_cache, device const B *aux3,          \
                   device const B *aux4, device const B *sinks,                \
                   device const B *gate, device B *out,                        \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint tid [[thread_index_in_threadgroup]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup float4 tg_qa[4][16], tg_qb[4][16];                             \
    threadgroup float tg_rv[4][16];                                            \
    threadgroup float sm_m[8], sm_l[8];                                        \
    threadgroup float sm_o[8][128];                                            \
    kv_decode_multirow_d128_impl<IS_Q4, false, HAS_REL, HAS_SINK, 2u>(         \
        q, k_cache, v_cache, aux3, aux4, sinks, nullptr, gate, out, p, g, tid, \
        sg, lane, tg_qa, tg_qb, tg_rv, sm_m, sm_l, sm_o);                      \
  }

#define KV_DECODE_MULTIROW_BIDIR_DIRECT(NAME, IS_Q4)                           \
  kernel void NAME(device const B *q, device const uchar *k_cache,             \
                   device const uchar *v_cache, device const B *k_blk,         \
                   device const B *v_blk, device B *out,                       \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint tid [[thread_index_in_threadgroup]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup float4 tg_qa[4][16], tg_qb[4][16];                             \
    threadgroup float tg_rv[4][16];                                            \
    threadgroup float sm_m[8], sm_l[8];                                        \
    threadgroup float sm_o[8][128];                                            \
    kv_decode_multirow_d128_impl<IS_Q4, true, false, false, 1u>(               \
        q, k_cache, v_cache, k_blk, v_blk, nullptr, nullptr, nullptr, out, p,  \
        g, tid, sg, lane, tg_qa, tg_qb, tg_rv, sm_m, sm_l, sm_o);              \
  }

KV_DECODE_MULTIROW(kv_decode_multirow_d128_bf16, false, false, false, false)
KV_DECODE_MULTIROW(kv_decode_multirow_d128_q4, true, false, false, false)
KV_DECODE_MULTIROW(kv_decode_multirow_d128_rel_sink_bf16, false, false, true, true)
KV_DECODE_MULTIROW(kv_decode_multirow_d128_rel_sink_q4, true, false, true, true)
KV_DECODE_MULTIROW(kv_decode_multirow_d128_bidir_bf16, false, true, false, false)
KV_DECODE_MULTIROW(kv_decode_multirow_d128_bidir_q4, true, true, false, false)
KV_DECODE_MULTIROW_GATE(kv_decode_multirow_d128_rel_sink_gate_bf16, false, true, true)
KV_DECODE_MULTIROW_GATE(kv_decode_multirow_d128_rel_sink_gate_q4, true, true, true)
KV_DECODE_MULTIROW_BIDIR_DIRECT(kv_decode_multirow_d128_bidir_direct_bf16, false)
KV_DECODE_MULTIROW_BIDIR_DIRECT(kv_decode_multirow_d128_bidir_direct_q4, true)
#undef KV_DECODE_MULTIROW
#undef KV_DECODE_MULTIROW_GATE
#undef KV_DECODE_MULTIROW_BIDIR_DIRECT
