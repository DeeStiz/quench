// NemoChonk latent MoE on Metal (docs/nemochonk.md#latent-moe-on-metal-srcnemochonk_moe).
// Kernels for one MoE block: the residual-stream readers, the sigmoid router,
// the routed experts in the latent space and their combine. The latent
// projections and the shared expert use q35_affine_linear (up to eight rows)
// or affine_staged_q4/q8 (more rows); see src/nemochonk_moe.c.
//
// Routed experts: one code buffer per layer holding every expert's up
// [hidden, latent] then down [latent, hidden] codes, each row one LSB-first
// bit stream in little-endian uint32 words (2, 3 or 4 bits); one BF16 buffer
// holding, per expert and matrix, scales [rows, cols / 128] then biases; and a
// table of NCM_RECORD words per expert: bits, up code word, up scale index,
// down code word, down scale index. A weight is fma(code, scale, bias).
//
// The prefill matrix kernel's tiling follows affine_staged in src/staged.metal,
// itself after qmm_t_nax_staged_impl in MLX 0.32.5
// (mlx/backend/metal/kernels/quantized_nax.h, Copyright © 2023-2024 Apple
// Inc., MIT License; see THIRD_PARTY_NOTICES.md).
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

#define NCM_P constant uint *p [[buffer(15)]]
#define NCM_GROUP uint3 g [[threadgroup_position_in_grid]]
#define NCM_TID uint tid [[thread_index_in_threadgroup]]
#define NCM_SG uint sg [[simdgroup_index_in_threadgroup]]
#define NCM_LANE uint lane [[thread_index_in_simdgroup]]

constant uint NCM_RECORD = 5, NCM_QGROUP = 128, NCM_TILE_ROWS = 16,
              NCM_RUN_TILES = 4;

static inline float ncm_bf(ushort h) { return as_type<float>(uint(h) << 16); }

static inline float ncm_sigmoid(float x) {
  return 1.0f / (1.0f + precise::exp(-x));
}

// relu(c * tanh(x / c))^2, the oracle's clamped squared ReLU.
static inline float ncm_clamped_relu2(float x, float c) {
  float t = max(c * precise::tanh(x / c), 0.0f);
  return t * t;
}

// Code i of 32 packed LSB-first in BITS words (codes may cross a word).
template <uint BITS> static inline uint ncm_code(thread const uint *raw, uint i) {
  uint bit = BITS * i, word = bit / 32, shift = bit % 32;
  uint v = raw[word] >> shift;
  if (shift + BITS > 32)
    v |= raw[word + 1] << (32 - shift);
  return v & ((1u << BITS) - 1u);
}

// ---- Residual-stream reader and RMSNorm --------------------------------------
// v = sum_s sigmoid(logit[s]) * x[row, s] over S streams (x [rows, S, n]), or
// v = x[row] (x [rows, n]) when S is 0; out[row] = bf16(v * rsqrt(mean(v^2) +
// eps) * w). x F32. p: n, S (<= 4), eps bits. Grid (1, rows), width 256.
kernel void ncm_read_norm(device const float *x, device const float *logit,
                          device const B *w, device B *out, NCM_P, NCM_GROUP,
                          NCM_TID, NCM_SG, NCM_LANE) {
  uint n = p[0], S = p[1];
  float eps = as_type<float>(p[2]);
  uint streams = max(S, 1u);
  float a[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < S; ++s)
    a[s] = ncm_sigmoid(logit[s]);
  device const float *xr = x + ulong(g.y) * streams * n;
  float ss = 0.0f;
  for (uint c = tid; c < n; c += 256u) {
    float v = 0.0f;
    for (uint s = 0; s < streams; ++s)
      v = fma(a[s], xr[s * n + c], v);
    ss = fma(v, v, ss);
  }
  threadgroup float sums[8];
  float part = simd_sum(ss);
  if (!lane)
    sums[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = precise::rsqrt(simd_sum(lane < 8u ? sums[lane] : 0.0f) / float(n) + eps);
  device B *o = out + ulong(g.y) * n;
  for (uint c = tid; c < n; c += 256u) {
    float v = 0.0f;
    for (uint s = 0; s < streams; ++s)
      v = fma(a[s], xr[s * n + c], v);
    o[c] = B(v * inv * float(w[c]));
  }
}

// ---- Router logits -------------------------------------------------------------
// out[r, e] = x[r] . W[e] in F32, W affine (4 or 8 bits, groups of 64, one
// LSB-first row of words per expert) with weights exactly fma(code, s, b),
// taken as s * sum(code * x) + b * sum(x) per eight values.
// p: K (% 256), E (% 8), rows, bits. Grid (E / 8, ceil(rows / 8)), width 128:
// simdgroup sg takes experts g.x * 8 + 2 * sg and the next, rows g.y * 8 on.
kernel void ncm_router_logits(device const B *x, device const uint *w,
                              device const B *s, device const B *b,
                              device float *out, NCM_P, NCM_GROUP, NCM_SG,
                              NCM_LANE) {
  uint K = p[0], E = p[1], M = p[2], bits = p[3];
  uint e0 = g.x * 8u + sg * 2u, row0 = g.y * 8u;
  uint rows = min(8u, M - row0);
  float acc[2][8];
  for (uint j = 0; j < 2; ++j)
    for (uint r = 0; r < 8; ++r)
      acc[j][r] = 0.0f;
  for (uint k = lane * 8u; k < K; k += 256u) {
    float q[2][8], sc[2], bi[2];
    for (uint j = 0; j < 2; ++j) {
      ulong at = ulong(e0 + j) * K + k;
      if (bits == 8u) {
        uint w0 = w[at / 4u], w1 = w[at / 4u + 1u];
        for (uint i = 0; i < 4; ++i) {
          q[j][i] = float((w0 >> (8u * i)) & 255u);
          q[j][4 + i] = float((w1 >> (8u * i)) & 255u);
        }
      } else {
        uint w0 = w[at / 8u];
        for (uint i = 0; i < 8; ++i)
          q[j][i] = float((w0 >> (4u * i)) & 15u);
      }
      sc[j] = float(s[at / 64u]);
      bi[j] = float(b[at / 64u]);
    }
    for (uint r = 0; r < rows; ++r) {
      device const B *xr = x + ulong(row0 + r) * K + k;
      float4 x0 = float4(*(device const B4 *)xr);
      float4 x1 = float4(*(device const B4 *)(xr + 4));
      float tot = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
      for (uint j = 0; j < 2; ++j) {
        float dot = fma(q[j][0], x0.x, fma(q[j][1], x0.y, fma(q[j][2], x0.z,
                    fma(q[j][3], x0.w, fma(q[j][4], x1.x, fma(q[j][5], x1.y,
                    fma(q[j][6], x1.z, q[j][7] * x1.w)))))));
        acc[j][r] += fma(sc[j], dot, bi[j] * tot);
      }
    }
  }
  for (uint r = 0; r < rows; ++r)
    for (uint j = 0; j < 2; ++j) {
      float v = simd_sum(acc[j][r]);
      if (!lane)
        out[ulong(row0 + r) * E + e0 + j] = v;
    }
}

// ---- Router choice ---------------------------------------------------------------
// score = sigmoid(logit); the top K by score + bias (highest first, the lowest
// expert on equal keys); weight = score / sum(chosen scores) * scale.
// p: E (<= 512), K (<= 16), scale bits. Grid (1, rows), width 512.
kernel void ncm_route(device const float *logits, device const float *bias,
                      device uint *ids, device float *wts, NCM_P, NCM_GROUP,
                      NCM_TID, NCM_SG, NCM_LANE) {
  uint E = p[0], K = p[1], row = g.y;
  float scale = as_type<float>(p[2]);
  threadgroup float score[512], sv[16];
  threadgroup uint si[16], chosen[16];
  float sc = tid < E ? ncm_sigmoid(logits[ulong(row) * E + tid]) : 0.0f;
  float key = tid < E ? sc + bias[tid] : -INFINITY;
  score[tid] = sc;
  for (uint k = 0; k < K; ++k) {
    float best = simd_max(key);
    uint idx = simd_min(key == best ? tid : 0xffffffffu);
    if (!lane) {
      sv[sg] = best;
      si[sg] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
      float bv = sv[0];
      uint be = si[0];
      for (uint s = 1; s < 16u; ++s)
        if (sv[s] > bv || (sv[s] == bv && si[s] < be)) {
          bv = sv[s];
          be = si[s];
        }
      chosen[k] = be;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == chosen[k])
      key = -INFINITY;
  }
  if (tid)
    return;
  float sum = 0.0f;
  for (uint k = 0; k < K; ++k)
    sum += score[chosen[k]];
  for (uint k = 0; k < K; ++k) {
    ids[row * K + k] = chosen[k];
    wts[row * K + k] = score[chosen[k]] / sum * scale;
  }
}

// ---- Routed experts, one slot each (decode: up to eight rows) ------------------
// up: mid[slot, o] = act(x[slot / K] . up_e[o]) (F32), e = ids[slot].
// p: K (top-k), clamp bits, L (latent, % 256), H (hidden, % 16).
// Grid (H / 16, slots), width 128: a simdgroup takes four rows; eight lanes
// share a row, each reading every eighth run of 32 codes.
template <uint BITS>
static inline void ncm_up_row(device const B *x, device const uint *codes,
                              device const ushort *sb, device const uint *rec,
                              uint L, uint H, uint o, uint part,
                              thread float &acc) {
  uint per_row = L * BITS / 32, groups = L / NCM_QGROUP;
  device const uint *wrow = codes + rec[1] + o * per_row;
  device const ushort *srow = sb + rec[2] + o * groups;
  device const ushort *brow = sb + rec[2] + H * groups + o * groups;
  for (uint c = part; c < L / 32; c += 8) {
    uint raw[BITS];
    for (uint i = 0; i < BITS; i++)
      raw[i] = wrow[c * BITS + i];
    float s = ncm_bf(srow[c / 4]), bb = ncm_bf(brow[c / 4]);
    device const B4 *xs = (device const B4 *)(x + c * 32);
    float dot = 0.0f, tot = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) {
      float4 v = float4(xs[j]);
      dot = fma(float(ncm_code<BITS>(raw, 4 * j)), v.x, dot);
      dot = fma(float(ncm_code<BITS>(raw, 4 * j + 1)), v.y, dot);
      dot = fma(float(ncm_code<BITS>(raw, 4 * j + 2)), v.z, dot);
      dot = fma(float(ncm_code<BITS>(raw, 4 * j + 3)), v.w, dot);
      tot += (v.x + v.y) + (v.z + v.w);
    }
    acc += fma(s, dot, bb * tot);
  }
}

kernel void ncm_expert_up(device const B *x, device const uint *ids,
                          device const uint *table, device const uint *codes,
                          device const ushort *sb, device float *mid, NCM_P,
                          NCM_GROUP, NCM_SG, NCM_LANE) {
  uint K = p[0], L = p[2], H = p[3];
  float clamp_c = as_type<float>(p[1]);
  uint slot = g.y, o = g.x * 16u + sg * 4u + lane / 8u, part = lane % 8u;
  device const uint *rec = table + ids[slot] * NCM_RECORD;
  device const B *xr = x + ulong(slot / K) * L;
  float acc = 0.0f;
  switch (rec[0]) {
  case 2: ncm_up_row<2>(xr, codes, sb, rec, L, H, o, part, acc); break;
  case 3: ncm_up_row<3>(xr, codes, sb, rec, L, H, o, part, acc); break;
  case 4: ncm_up_row<4>(xr, codes, sb, rec, L, H, o, part, acc); break;
  default: break;
  }
  acc += simd_shuffle_xor(acc, 1);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 4);
  if (!part)
    mid[ulong(slot) * H + o] = ncm_clamped_relu2(acc, clamp_c);
}

// down: y[slot, o] = mid[slot] . down_e[o] (F32). p: L, H (% 32).
// Grid (L / 4, slots), width 128: a simdgroup per row.
template <uint BITS>
static inline float ncm_down_row(device const float *m, device const uint *codes,
                                 device const ushort *sb, device const uint *rec,
                                 uint L, uint H, uint o, uint lane) {
  uint per_row = H * BITS / 32, groups = H / NCM_QGROUP;
  device const uint *wrow = codes + rec[3] + o * per_row;
  device const ushort *srow = sb + rec[4] + o * groups;
  device const ushort *brow = sb + rec[4] + L * groups + o * groups;
  float acc = 0.0f;
  for (uint c = lane; c < H / 32; c += 32) {
    uint raw[BITS];
    for (uint i = 0; i < BITS; i++)
      raw[i] = wrow[c * BITS + i];
    float s = ncm_bf(srow[c / 4]), bb = ncm_bf(brow[c / 4]);
    device const float4 *xs = (device const float4 *)(m + c * 32);
    float dot = 0.0f, tot = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) {
      float4 v = xs[j];
      dot = fma(float(ncm_code<BITS>(raw, 4 * j)), v.x, dot);
      dot = fma(float(ncm_code<BITS>(raw, 4 * j + 1)), v.y, dot);
      dot = fma(float(ncm_code<BITS>(raw, 4 * j + 2)), v.z, dot);
      dot = fma(float(ncm_code<BITS>(raw, 4 * j + 3)), v.w, dot);
      tot += (v.x + v.y) + (v.z + v.w);
    }
    acc += fma(s, dot, bb * tot);
  }
  return simd_sum(acc);
}

kernel void ncm_expert_down(device const float *mid, device const uint *ids,
                            device const uint *table, device const uint *codes,
                            device const ushort *sb, device float *y, NCM_P,
                            NCM_GROUP, NCM_SG, NCM_LANE) {
  uint L = p[0], H = p[1];
  uint slot = g.y, o = g.x * 4u + sg;
  device const uint *rec = table + ids[slot] * NCM_RECORD;
  device const float *m = mid + ulong(slot) * H;
  float v = 0.0f;
  switch (rec[0]) {
  case 2: v = ncm_down_row<2>(m, codes, sb, rec, L, H, o, lane); break;
  case 3: v = ncm_down_row<3>(m, codes, sb, rec, L, H, o, lane); break;
  case 4: v = ncm_down_row<4>(m, codes, sb, rec, L, H, o, lane); break;
  default: break;
  }
  if (!lane)
    y[ulong(slot) * L + o] = v;
}

// ---- Weighted combine and the latent RMSNorm -------------------------------------
// acc = sum_k wts[slot] * y[at(slot)], slot = row * K + k, at = pos[slot]
// (grouped) or slot; out[row] = bf16(rmsnorm(acc) * w). y F32.
// p: L (<= 1024), K, eps bits, grouped. Grid (1, rows), width 256.
kernel void ncm_combine_norm(device const float *y, device const float *wts,
                             device const uint *pos, device const B *w,
                             device B *out, NCM_P, NCM_GROUP, NCM_TID, NCM_SG,
                             NCM_LANE) {
  uint L = p[0], K = p[1], grouped = p[3];
  float eps = as_type<float>(p[2]);
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k = 0; k < K; ++k) {
    uint slot = g.y * K + k;
    float wk = wts[slot];
    device const float *yr = y + ulong(grouped ? pos[slot] : slot) * L;
    for (uint i = 0; i < 4; ++i) {
      uint c = tid + 256u * i;
      if (c < L)
        v[i] = fma(wk, yr[c], v[i]);
    }
  }
  float ss = 0.0f;
  for (uint i = 0; i < 4; ++i)
    ss = fma(v[i], v[i], ss);
  threadgroup float sums[8];
  float part = simd_sum(ss);
  if (!lane)
    sums[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = precise::rsqrt(simd_sum(lane < 8u ? sums[lane] : 0.0f) / float(L) + eps);
  for (uint i = 0; i < 4; ++i) {
    uint c = tid + 256u * i;
    if (c < L)
      out[ulong(g.y) * L + c] = B(v[i] * inv * float(w[c]));
  }
}

// ---- Expert-grouped prefill: plan and gather -------------------------------------
// Counts slots per expert and lays each expert's slots out in 16-row tiles;
// runs of up to four tiles of one expert are the matrix kernel's work items.
// runs[0] = run count; runs[1 + 2r] = first tile | tiles << 24 and
// runs[2 + 2r] = expert, in expert order. pos[slot] = its packed row (the
// order within an expert is not fixed; each row's result does not depend on
// it). p: slots, E (<= 1024). Grid (1, 1, 1), width 512.
kernel void ncm_plan(device const uint *ids, device uint *pos, device uint *runs,
                     NCM_P, NCM_TID, NCM_SG, NCM_LANE) {
  uint S = p[0], E = p[1];
  threadgroup atomic_uint count[1024];
  threadgroup uint base[1024], tiles_sg[16], runs_sg[16];
  for (uint e = tid; e < 1024u; e += 512u)
    atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < S; s += 512u)
    atomic_fetch_add_explicit(&count[min(ids[s], 1023u)], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint e0 = 2u * tid, e1 = e0 + 1u;
  uint c0 = e0 < E ? atomic_load_explicit(&count[e0], memory_order_relaxed) : 0u;
  uint c1 = e1 < E ? atomic_load_explicit(&count[e1], memory_order_relaxed) : 0u;
  uint t0 = (c0 + NCM_TILE_ROWS - 1u) / NCM_TILE_ROWS;
  uint t1 = (c1 + NCM_TILE_ROWS - 1u) / NCM_TILE_ROWS;
  uint r0 = (t0 + NCM_RUN_TILES - 1u) / NCM_RUN_TILES;
  uint r1 = (t1 + NCM_RUN_TILES - 1u) / NCM_RUN_TILES;
  uint tpre = simd_prefix_exclusive_sum(t0 + t1);
  uint rpre = simd_prefix_exclusive_sum(r0 + r1);
  if (lane == 31u) {
    tiles_sg[sg] = tpre + t0 + t1;
    runs_sg[sg] = rpre + r0 + r1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint toff = 0, roff = 0, all_runs = 0;
  for (uint i = 0; i < 16u; ++i) {
    if (i < sg) {
      toff += tiles_sg[i];
      roff += runs_sg[i];
    }
    all_runs += runs_sg[i];
  }
  if (!tid)
    runs[0] = all_runs;
  uint first[2] = {toff + tpre, toff + tpre + t0};
  uint run[2] = {roff + rpre, roff + rpre + r0};
  uint tiles[2] = {t0, t1};
  for (uint h = 0; h < 2u; ++h) {
    uint e = e0 + h;
    if (e >= E)
      continue;
    for (uint j = 0; j < tiles[h]; j += NCM_RUN_TILES) {
      uint r = run[h] + j / NCM_RUN_TILES;
      runs[1u + 2u * r] = (first[h] + j) | (min(NCM_RUN_TILES, tiles[h] - j) << 24);
      runs[2u + 2u * r] = e;
    }
    base[e] = first[h] * NCM_TILE_ROWS;
    atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < S; s += 512u) {
    uint e = ids[s];
    pos[s] = base[e] + atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
  }
}

// packed[pos[slot]] = x[slot / K]. p: n (% 4), K. Grid (slots, 1, 1), width 256.
kernel void ncm_pack(device const B *x, device const uint *pos, device B *packed,
                     NCM_P, NCM_GROUP, NCM_TID) {
  uint n = p[0], K = p[1], s = g.x;
  device const B4 *src = (device const B4 *)(x + ulong(s / K) * n);
  device B4 *dst = (device B4 *)(packed + ulong(pos[s]) * n);
  for (uint j = tid; j < n / 4u; j += 256u)
    dst[j] = src[j];
}

// ---- Expert-grouped prefill: one expert matrix over a run ------------------------
// Each simdgroup owns 16 rows and runs 16x32x16 multiply-accumulates; the
// threadgroup decodes 64 output channels by 64 inputs of the run's expert
// into a double-buffered threadgroup tile as bf16(fma(code, scale, bias)).
constant uint NCM_STRIDE = 72, NCM_TILE = 64 * NCM_STRIDE;

static inline uint2 ncm_fragment(uint lane) {
  uint quad = lane >> 2;
  return uint2(((quad & 2) | (lane & 1)) * 4, (quad & 4) | ((lane >> 1) & 3));
}

static inline void ncm_mac(thread F8 &c0, thread F8 &c1, B8 a, B8 b0, B8 b1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> op;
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

// x [rows, k] BF16 (rows of the run from row on, limit of them valid in
// 16-row tiles); W rows col..col+63 of an [n, k] matrix of BITS-bit codes at
// word code_off, scales at sb_off and biases n * k / 128 after them.
template <uint BITS>
static inline void ncm_mm_accumulate(device const B *x, device const uint *codes,
                                     device const ushort *sb, uint code_off,
                                     uint sb_off, uint k, uint n, uint row,
                                     uint col, uint limit,
                                     threadgroup B *weights, uint sg, uint lane,
                                     thread F8 (&acc)[4]) {
  // Each thread decodes 32 values of one output channel: BITS words (32
  // codes of BITS bits fill exactly BITS words, and every row starts on a
  // word), one scale and one bias.
  uint index = sg * 32 + lane, channel = index >> 1, shift = (index & 1) * 32;
  uint groups = k / NCM_QGROUP;
  device const uint *wrow = codes + code_off + (col + channel) * (k * BITS / 32);
  device const ushort *srow = sb + sb_off + (col + channel) * groups;
  device const ushort *brow = srow + n * groups;
  uint raw[BITS];
  float scale, bias;
#define FETCH(first)                                                           \
  {                                                                            \
    device const uint *word = wrow + ((first) + shift) / 32 * BITS;            \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < BITS; i++)                                            \
      raw[i] = word[i];                                                        \
    scale = ncm_bf(srow[((first) + shift) / NCM_QGROUP]);                      \
    bias = ncm_bf(brow[((first) + shift) / NCM_QGROUP]);                       \
  }
#define STORE(tile)                                                            \
  {                                                                            \
    B v[32];                                                                   \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < 32; i++)                                              \
      v[i] = B(fma(float(ncm_code<BITS>(raw, i)), scale, bias));               \
    threadgroup B *dst = weights + (tile) * NCM_TILE + channel * NCM_STRIDE + shift; \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < 32; i += 8)                                           \
      *(threadgroup B8 *)(dst + i) = *(thread B8 *)(v + i);                    \
  }

  uint2 at = ncm_fragment(lane);
  bool active = sg * 16 < limit;
  uint input_row = active ? row + sg * 16 + at.y : row;
  device const B *x0 = x + ulong(input_row) * k + at.x;
  device const B *x1 = x0 + 8 * ulong(k);
  B4 current[4][2], next[4][2];
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; j++)
    acc[j] = F8(0);
  FETCH(0)
  STORE(0)
  if (active) {
#pragma clang loop unroll(full)
    for (uint s = 0; s < 4; s++) {
      current[s][0] = *(device const B4 *)(x0 + s * 16);
      current[s][1] = *(device const B4 *)(x1 + s * 16);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint first = 0, step = 0; first < k; first += 64, step++) {
    bool more = first + 64 < k;
    if (more)
      FETCH(first + 64)
    if (active) {
      uint ahead = more ? first + 64 : first;
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4; s++) {
        next[s][0] = *(device const B4 *)(x0 + ahead + s * 16);
        next[s][1] = *(device const B4 *)(x1 + ahead + s * 16);
      }
      threadgroup const B *tile =
          weights + (step & 1) * NCM_TILE + at.y * NCM_STRIDE + at.x;
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4; s++) {
        B8 a;
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++) {
          a[c] = current[s][0][c];
          a[4 + c] = current[s][1][c];
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4; j += 2) {
          threadgroup const B *w0 = tile + j * 16 * NCM_STRIDE + s * 16;
          threadgroup const B *w1 = w0 + 16 * NCM_STRIDE;
          B8 b0, b1;
#pragma clang loop unroll(full)
          for (uint h = 0; h < 2; h++) {
            B4 u0 = *(threadgroup const B4 *)(w0 + h * 8 * NCM_STRIDE);
            B4 u1 = *(threadgroup const B4 *)(w1 + h * 8 * NCM_STRIDE);
#pragma clang loop unroll(full)
            for (uint c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          ncm_mac(acc[j], acc[j + 1], a, b0, b1);
        }
      }
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4; s++) {
        current[s][0] = next[s][0];
        current[s][1] = next[s][1];
      }
    }
    if (more)
      STORE((step + 1) & 1)
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef FETCH
#undef STORE
}

// out = x . W_e^T over run g.y's rows, W_e the run's expert's up (down = 0:
// act(...) to BF16) or down matrix (down = 1: F32). x and out hold packed rows.
// p: k (% 128), n (% 64), down, clamp bits. Grid (n / 64, run bound), width 128.
kernel void ncm_expert_mm(device const B *x, device const uint *runs,
                          device const uint *table, device const uint *codes,
                          device const ushort *sb, device void *out, NCM_P,
                          NCM_GROUP, NCM_SG, NCM_LANE) {
  uint k = p[0], n = p[1], down = p[2];
  float clamp_c = as_type<float>(p[3]);
  if (g.y >= runs[0])
    return;
  uint run = runs[1u + 2u * g.y];
  device const uint *rec = table + runs[2u + 2u * g.y] * NCM_RECORD;
  uint row = (run & 0xffffffu) * NCM_TILE_ROWS, limit = (run >> 24) * NCM_TILE_ROWS;
  uint col = g.x * 64u;
  uint code_off = rec[down ? 3 : 1], sb_off = rec[down ? 4 : 2];
  threadgroup B weights[2 * NCM_TILE];
  F8 acc[4];
  switch (rec[0]) {
  case 2: ncm_mm_accumulate<2>(x, codes, sb, code_off, sb_off, k, n, row, col, limit, weights, sg, lane, acc); break;
  case 3: ncm_mm_accumulate<3>(x, codes, sb, code_off, sb_off, k, n, row, col, limit, weights, sg, lane, acc); break;
  case 4: ncm_mm_accumulate<4>(x, codes, sb, code_off, sb_off, k, n, row, col, limit, weights, sg, lane, acc); break;
  default: return;
  }
  if (sg * 16 >= limit)
    return;
  uint2 at = ncm_fragment(lane);
  ulong base = ulong(row + sg * 16 + at.y) * n + col + at.x;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; j++)
#pragma clang loop unroll(full)
    for (uint h = 0; h < 2; h++)
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4; c++) {
        ulong index = base + h * 8 * ulong(n) + j * 16 + c;
        float v = acc[j][h * 4 + c];
        if (down)
          ((device float *)out)[index] = v;
        else
          ((device B *)out)[index] = B(ncm_clamped_relu2(v, clamp_c));
      }
}

// ---- Elementwise -----------------------------------------------------------------
// x = bf16(act(x)) in place. p: count, clamp bits. Grid (ceil(count / 256)), width 256.
kernel void ncm_act(device B *x, NCM_P, uint i [[thread_position_in_grid]]) {
  if (i < p[0])
    x[i] = B(ncm_clamped_relu2(float(x[i]), as_type<float>(p[1])));
}

// out = a + b in F32. p: count. Grid (ceil(count / 256)), width 256.
kernel void ncm_add(device const B *a, device const B *b, device float *out,
                    NCM_P, uint i [[thread_position_in_grid]]) {
  if (i < p[0])
    out[i] = float(a[i]) + float(b[i]);
}
