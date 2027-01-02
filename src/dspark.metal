// Reusable Metal 4 kernels for DSpark block-diffusion speculative drafting
// with DFlare multi-layer fusion and recurrent Markov head (rank-256 RNN +
// folded LM-head bias).
//
// Compatible with zero-copy 8-byte-aligned BF16 safetensors mappings (all
// weight loads use B4 / scalar loads) and head_dim=128 BF16 or NVFP4 KV cache
// via src/nvfp4.h + src/kv_attention.metal.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>
#include <metal_tensor>
#include "mpp_accumulator.h"
using namespace metal;
using namespace mpp::tensor_ops;

#include "file_affine.h"
#include "nvfp4.h"
#ifdef QD_MMA_TILES
#include <metal_simdgroup_matrix>

static inline uint2 ds_block_coord(uint lane) {
  return uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
               ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
}
#endif

typedef bfloat B;
typedef vec<B, 4> B4;
typedef vec<B, 8> B8;
typedef vec<float, 8> F8;

#define PARAM constant uint *p [[buffer(15)]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define LOCAL uint tid [[thread_index_in_threadgroup]]
#define LANE uint lane [[thread_index_in_simdgroup]]
#define SG uint sg [[simdgroup_index_in_threadgroup]]

static inline float ds_tanh(float x) {
  if (isnan(x))
    return x;
  x = clamp(x, -18.0f, 18.0f);
  float e = exp(-2.0f * fabs(x));
  float t = (1.0f - e) / (1.0f + e);
  return x < 0.0f ? -t : t;
}

static inline float ds_sigmoid(float x) {
  return x >= 0.0f ? (1.0f / (1.0f + exp(-x)))
                   : (exp(x) / (1.0f + exp(x)));
}

static inline float ds_sub8_sum(float v) {
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

#ifndef QD_MMA_TILES
static inline uint2 ds_frag_coord(uint lane) {
  uint quad = lane >> 2;
  return uint2(((quad & 2u) | (lane & 1u)) * 4u,
               (quad & 4u) | ((lane >> 1) & 3u));
}

static inline void ds_mma_16x32x16(thread F8 &c0, thread F8 &c1, B8 a, B8 b0,
                                   B8 b1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) op;
  auto left = op.get_left_input_cooperative_tensor<B, B, float>();
  auto right = op.get_right_input_cooperative_tensor<B, B, float>();
  auto acc = mpp_accumulator(op, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    left[i] = a[i];
    right[i] = b0[i];
    right[8u + i] = b1[i];
    acc[i] = c0[i];
    acc[8u + i] = c1[i];
  }
  op.run(left, right, acc);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    c0[i] = acc[i];
    c1[i] = acc[8u + i];
  }
}
#endif

// ---- 1. Target hidden tap capture & DFlare fusion --------------------------

// Copy one target layer's [rows, H] BF16 hidden state into slot `tap_idx` of
// packed [max_rows, num_taps, H] BF16 buffer.
// p: rows, tap_idx, num_taps, H. Grid: (1, rows, 1), width 256.
kernel void dspark_capture_tap(device const B *src, device B *dst, PARAM, GROUP,
                               LOCAL) {
  uint rows = p[0], tap = p[1], num_taps = p[2], H = p[3];
  uint row = g.y;
  if (row >= rows)
    return;
  uint H4 = H >> 2;
  device const B4 *s4 = (device const B4 *)(src + ulong(row) * H);
  device B4 *d4 =
      (device B4 *)(dst + (ulong(row) * num_taps + tap) * H);
  for (uint c4 = tid; c4 < H4; c4 += 256u)
    d4[c4] = s4[c4];
}

// DFlare weighted fusion of 4 target taps + plain RMSNorm -> BF16.
// Matches Model.mix(): alpha is BF16-rounded softmax(fuse_weight)[row]; taps
// are accumulated in FP32 and normalized by dflare_norm before BF16 cast.
// p: rows, H, row_offset, eps_bits, alpha0_bits, alpha1_bits, alpha2_bits, alpha3_bits.
// Grid: (1, rows, 1), width 256.
kernel void dspark_dflare_mix_norm(device const B *taps, device const B *norm_w,
                                   device B *out, PARAM, GROUP, LOCAL, SG, LANE) {
  uint rows = p[0], H = p[1], row_off = p[2];
  float eps = as_type<float>(p[3]);
  float a0 = as_type<float>(p[4]);
  float a1 = as_type<float>(p[5]);
  float a2 = as_type<float>(p[6]);
  float a3 = as_type<float>(p[7]);
  uint row = g.y;
  if (row >= rows)
    return;

  uint H4 = H >> 2; // 2304 / 4 = 576 <= 3 * 256
  ulong base = ulong(row_off + row) * 4u * H;
  device const B4 *t0 = (device const B4 *)(taps + base + 0ul * H);
  device const B4 *t1 = (device const B4 *)(taps + base + 1ul * H);
  device const B4 *t2 = (device const B4 *)(taps + base + 2ul * H);
  device const B4 *t3 = (device const B4 *)(taps + base + 3ul * H);

  float4 vals[4];
  float sq = 0.0f;
  uint n = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u) {
    float4 v = float4(t0[c4]) * a0;
    v = fma(float4(t1[c4]), float4(a1), v);
    v = fma(float4(t2[c4]), float4(a2), v);
    v = fma(float4(t3[c4]), float4(a3), v);
    vals[n++] = v;
    sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
  }
  sq = simd_sum(sq);
  threadgroup float smem[8];
  if (!lane)
    smem[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = lane < 8u ? smem[lane] : 0.0f;
  total = simd_sum(total);
  float inv = precise::rsqrt(total / float(H) + eps);

  device const B4 *w4 = (device const B4 *)norm_w;
  device B4 *o4 = (device B4 *)(out + ulong(row) * H);
  uint idx = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u)
    o4[c4] = B4(vals[idx++] * inv * float4(w4[c4]));
}

// ---- 2. Draft block construction, fused add+RMSNorm, QK norm + RoPE --------

// Assemble [block_size, H] draft input: row 0 = anchor_embed, rows 1..B-1 = mask_embed.
// p: H, block_size. Grid: ((H/4 + 255)/256, block_size, 1), width 256.
kernel void dspark_build_block_input(device const B *anchor_embed,
                                     device const B *mask_embed, device B *out,
                                     PARAM, GROUP, LOCAL) {
  uint H = p[0], Bsz = p[1];
  uint row = g.y;
  uint c4 = g.x * 256u + tid;
  uint H4 = H >> 2;
  if (row >= Bsz || c4 >= H4)
    return;
  device const B4 *src = (device const B4 *)(row == 0u ? anchor_embed : mask_embed);
  ((device B4 *)(out + ulong(row) * H))[c4] = src[c4];
}

// Fused residual add + plain RMSNorm matching DraftLayer.__call__:
//   summed  = has_res ? (float(x) + float(res_in)) : float(x)
//   res_out = B(summed)
//   y       = B(RMSNorm_fp32(summed, w, eps))  (normalizes UNROUNDED FP32 sum!)
// p: rows, H, eps_bits, has_res. Grid: (1, rows, 1), width 256.
kernel void dspark_add_rmsnorm(device const B *x, device const B *res_in,
                               device const B *w, device B *y,
                               device B *res_out, PARAM, GROUP, LOCAL, SG, LANE) {
  uint rows = p[0], H = p[1], has_res = p[3];
  float eps = as_type<float>(p[2]);
  uint row = g.y;
  if (row >= rows)
    return;
  uint H4 = H >> 2;
  device const B4 *x4 = (device const B4 *)(x + ulong(row) * H);
  device const B4 *r4 = (device const B4 *)(res_in + ulong(row) * H);
  device B4 *ro4 = (device B4 *)(res_out + ulong(row) * H);

  float4 vals[4];
  float sq = 0.0f;
  uint n = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u) {
    float4 s = has_res ? (float4(x4[c4]) + float4(r4[c4])) : float4(x4[c4]);
    ro4[c4] = B4(s);
    vals[n++] = s;
    sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
  }
  sq = simd_sum(sq);
  threadgroup float smem[8];
  if (!lane)
    smem[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = lane < 8u ? smem[lane] : 0.0f;
  total = simd_sum(total);
  float inv = precise::rsqrt(total / float(H) + eps);

  device const B4 *w4 = (device const B4 *)w;
  device B4 *o4 = (device B4 *)(y + ulong(row) * H);
  uint idx = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u)
    o4[c4] = B4(vals[idx++] * inv * float4(w4[c4]));
}

// Final residual add + plain RMSNorm for prediction rows [1 .. count] ->
// output rows [0 .. count - 1] (skipping anchor row 0).
// p: count (1..7), H, eps_bits. Grid: (1, count, 1), width 256.
kernel void dspark_final_norm_pred(device const B *x, device const B *res_in,
                                   device const B *w, device B *y, PARAM, GROUP,
                                   LOCAL, SG, LANE) {
  uint count = p[0], H = p[1];
  float eps = as_type<float>(p[2]);
  uint out_row = g.y;
  if (out_row >= count)
    return;
  uint src_row = out_row + 1u;
  uint H4 = H >> 2;
  device const B4 *x4 = (device const B4 *)(x + ulong(src_row) * H);
  device const B4 *r4 = (device const B4 *)(res_in + ulong(src_row) * H);

  float4 vals[4];
  float sq = 0.0f;
  uint n = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u) {
    float4 s = float4(x4[c4]) + float4(r4[c4]);
    vals[n++] = s;
    sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
  }
  sq = simd_sum(sq);
  threadgroup float smem[8];
  if (!lane)
    smem[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = lane < 8u ? smem[lane] : 0.0f;
  total = simd_sum(total);
  float inv = precise::rsqrt(total / float(H) + eps);

  device const B4 *w4 = (device const B4 *)w;
  device B4 *o4 = (device B4 *)(y + ulong(out_row) * H);
  uint idx = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u)
    o4[c4] = B4(vals[idx++] * inv * float4(w4[c4]));
}

// Plain RMSNorm (D=128) + NeoX split-half RoPE on draft block Q and K.
// p: rows, start_pos, n_heads, n_kv, eps_bits, rope_theta_bits.
// Grid: (n_heads + n_kv, rows, 1), width 32.
kernel void dspark_qk_norm_rope(device const B *q_in, device const B *k_in,
                                device const B *qn_w, device const B *kn_w,
                                device B *q_out, device B *k_out, PARAM, GROUP,
                                LANE) {
  uint rows = p[0], start_pos = p[1], n_heads = p[2], n_kv = p[3];
  float eps = as_type<float>(p[4]);
  float theta = as_type<float>(p[5]);
  uint row = g.y, head = g.x;
  if (row >= rows)
    return;
  bool is_k = head >= n_heads;
  uint h = is_k ? (head - n_heads) : head;
  uint stride = is_k ? n_kv : n_heads;
  device const B *src = (is_k ? k_in : q_in) + (ulong(row) * stride + h) * 128u;
  device const B *w = is_k ? kn_w : qn_w;
  device B *dst = (is_k ? k_out : q_out) + (ulong(row) * stride + h) * 128u;

  uint d0 = lane, d1 = lane + 32u;
  float x0 = float(src[d0]), y0 = float(src[d0 + 64u]);
  float x1 = float(src[d1]), y1 = float(src[d1 + 64u]);
  float sq = fma(x0, x0, fma(y0, y0, fma(x1, x1, y1 * y1)));
  float inv = precise::rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);

  x0 = float(B(x0 * inv * float(w[d0])));
  y0 = float(B(y0 * inv * float(w[d0 + 64u])));
  x1 = float(B(x1 * inv * float(w[d1])));
  y1 = float(B(y1 * inv * float(w[d1 + 64u])));

  float pos = float(start_pos + row);
  float a0 = pos / precise::pow(theta, float(d0) * (1.0f / 64.0f));
  float c0 = precise::cos(a0), s0 = precise::sin(a0);
  float a1 = pos / precise::pow(theta, float(d1) * (1.0f / 64.0f));
  float c1 = precise::cos(a1), s1 = precise::sin(a1);

  dst[d0] = B(fma(x0, c0, -y0 * s0));
  dst[d0 + 64u] = B(fma(y0, c0, x0 * s0));
  dst[d1] = B(fma(x1, c1, -y1 * s1));
  dst[d1 + 64u] = B(fma(y1, c1, x1 * s1));
}

// Context K (plain RMSNorm + NeoX RoPE) & V append into BF16 or NVFP4 cache.
// p: rows, start_pos, cap, n_kv, is_ring, eps_bits, rope_theta_bits.
// Grid: (n_kv, rows, 1), width 32.
template <bool IS_Q4>
static inline void dspark_k_norm_rope_append_impl(
    device const B *k_in, device const B *v_in, device const B *kn_w,
    device uchar *k_cache, device uchar *v_cache, constant uint *p, uint3 g,
    uint lane) {
  uint rows = p[0], start_pos = p[1], cap = p[2], n_kv = p[3], is_ring = p[4];
  float eps = as_type<float>(p[5]);
  float theta = as_type<float>(p[6]);
  uint kv = g.x, row = g.y;
  if (row >= rows)
    return;
  uint pos_u = start_pos + row;
  uint slot = is_ring ? (pos_u % cap) : pos_u;
  if (!is_ring && slot >= cap)
    return;

  ulong src_off = (ulong(row) * n_kv + kv) * 128u;
  device const B *ks = k_in + src_off;
  device const B *vs = v_in + src_off;

  if (!IS_Q4) {
    uint d0 = lane, d1 = lane + 32u;
    float x0 = float(ks[d0]), y0 = float(ks[d0 + 64u]);
    float x1 = float(ks[d1]), y1 = float(ks[d1 + 64u]);
    float sq = fma(x0, x0, fma(y0, y0, fma(x1, x1, y1 * y1)));
    float inv = precise::rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);
    x0 = float(B(x0 * inv * float(kn_w[d0])));
    y0 = float(B(y0 * inv * float(kn_w[d0 + 64u])));
    x1 = float(B(x1 * inv * float(kn_w[d1])));
    y1 = float(B(y1 * inv * float(kn_w[d1 + 64u])));

    float pos = float(pos_u);
    float a0 = pos / precise::pow(theta, float(d0) * (1.0f / 64.0f));
    float c0 = precise::cos(a0), s0 = precise::sin(a0);
    float a1 = pos / precise::pow(theta, float(d1) * (1.0f / 64.0f));
    float c1 = precise::cos(a1), s1 = precise::sin(a1);

    ulong dst_off = (ulong(kv) * cap + slot) * 128u;
    device B *kd = (device B *)k_cache + dst_off;
    device B *vd = (device B *)v_cache + dst_off;
    kd[d0] = B(fma(x0, c0, -y0 * s0));
    kd[d0 + 64u] = B(fma(y0, c0, x0 * s0));
    kd[d1] = B(fma(x1, c1, -y1 * s1));
    kd[d1 + 64u] = B(fma(y1, c1, x1 * s1));
    vd[d0] = vs[d0];
    vd[d0 + 64u] = vs[d0 + 64u];
    vd[d1] = vs[d1];
    vd[d1 + 64u] = vs[d1 + 64u];
  } else {
    // Lane l owns contiguous channels [4*l .. 4*l + 3] for nvfp4_store_d128.
    // NeoX split-half partners for [4*l .. 4*l + 3] live at (4*l) ^ 64!
    uint base_c = lane * 4u;
    bool hi_half = base_c >= 64u;
    uint pair_c = base_c ^ 64u;
    float x[4], y[4];
    float sq = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      x[j] = float(ks[base_c + j]);
      y[j] = float(ks[pair_c + j]);
      sq = fma(x[j], x[j], sq);
    }
    float inv = precise::rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);
    float pos = float(pos_u);
    float k_rot[4];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      float xn = float(B(x[j] * inv * float(kn_w[base_c + j])));
      float yn = float(B(y[j] * inv * float(kn_w[pair_c + j])));
      uint d = (base_c + j) & 63u;
      float ang = pos / precise::pow(theta, float(d) * (1.0f / 64.0f));
      float ca = precise::cos(ang), sa = precise::sin(ang);
      k_rot[j] = hi_half ? fma(xn, ca, yn * sa) : fma(xn, ca, -yn * sa);
    }
    ulong dst_b = (ulong(kv) * cap + slot) * NVFP4_ROW_BYTES_D128;
    nvfp4_store_d128(k_cache + dst_b, lane, k_rot[0], k_rot[1], k_rot[2],
                     k_rot[3]);
    B4 vv = *(device const B4 *)(vs + base_c);
    nvfp4_store_d128(v_cache + dst_b, lane, float(vv[0]), float(vv[1]),
                     float(vv[2]), float(vv[3]));
  }
}

kernel void dspark_k_norm_rope_append_bf16(device const B *k_in,
                                           device const B *v_in,
                                           device const B *kn_w,
                                           device uchar *k_cache,
                                           device uchar *v_cache, PARAM, GROUP,
                                           LANE) {
  dspark_k_norm_rope_append_impl<false>(k_in, v_in, kn_w, k_cache, v_cache, p,
                                        g, lane);
}

kernel void dspark_k_norm_rope_append_q4(device const B *k_in,
                                         device const B *v_in,
                                         device const B *kn_w,
                                         device uchar *k_cache,
                                         device uchar *v_cache, PARAM, GROUP,
                                         LANE) {
  dspark_k_norm_rope_append_impl<true>(k_in, v_in, kn_w, k_cache, v_cache, p, g,
                                       lane);
}

// ---- 3. One-Time Load-Time GPU Fold: Q4 LM Head @ hidden_out.weight -> Q8 ---
// Computes F[V, R] = dequant_q4(lm_head[V, K]) @ hidden_out.weight[K, R] using
// M5 Max NAX 16x32x16 tensor cores and quantizes each 32-col group directly to
// symmetric INT8 + FP16 scale (272 B/row for R=256: 256 int8 + 8 half scales).
// Zero temporary DRAM allocation; ~3 ms one-time cost at model load.
// p: V, K, rank (256), row_stride_bytes (272).
// Grid: ((V + 63) / 64, rank / 32, 1), width 128.
constant uint DS_FOLD_STRIDE = 36u;

kernel void dspark_fold_q4_lm_head_q8(device const FileWord *lm_codes,
                                      device const FileBF16 *lm_scales,
                                      device const FileBF16 *lm_biases,
                                      device const B *hidden_w,
                                      device uchar *fold_q8, PARAM, GROUP,
                                      LOCAL, SG, LANE) {
  uint V = p[0], K = p[1], rank = p[2], row_stride = p[3];
  uint v_blk = g.x * 64u;
  uint grp = g.y; // 0 .. rank/32 - 1 (32-col Q8 group)
  uint r_blk = grp * 32u;

  threadgroup B w_sh[64u * DS_FOLD_STRIDE]; // 64 vocab rows x 32 K
  threadgroup B h_sh[32u * DS_FOLD_STRIDE]; // 32 rank cols x 32 K (transposed)

#ifdef QD_MMA_TILES
  uint2 at = ds_block_coord(lane);
  simdgroup_float8x8 acc[2][4];
#pragma clang loop unroll(full)
  for (uint r = 0; r < 2u; ++r)
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c)
      acc[r][c] = simdgroup_float8x8(0.0f);
#else
  uint2 at = ds_frag_coord(lane);
  F8 c0 = F8(0.0f), c1 = F8(0.0f);
#endif

  // Cooperative tile load mapping (128 threads):
  //   w_sh: 64 rows x 32 K -> ch = tid >> 1 (0..63), kw = (tid & 1) * 16 (0 or 16)
  //   h_sh: 32 K rows x 32 rank -> hk = tid >> 2 (0..31), hr = (tid & 3) * 8 (0,8,16,24)
  uint w_ch = tid >> 1;
  uint w_koff = (tid & 1u) << 4;
  uint v_load = min(v_blk + w_ch, V - 1u);
  ulong w_vbase = ulong(v_load) * K;

  uint h_k = tid >> 2;
  uint h_roff = (tid & 3u) << 3;

  for (uint k = 0; k < K; k += 32u) {
    // 1. Dequantize 16 Q4 weights per thread into w_sh[w_ch, w_koff..+15].
    ulong elem = w_vbase + k + w_koff;
    ulong widx = elem >> 3;
    uint word0 = lm_codes[widx], word1 = lm_codes[widx + 1u];
    ulong gr = elem >> 6;
    float sc = float(lm_scales[gr]), bi = float(lm_biases[gr]);
    threadgroup B *wdst = w_sh + w_ch * DS_FOLD_STRIDE + w_koff;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      wdst[j] = B(fma(float((word0 >> (j * 4u)) & 15u), sc, bi));
      wdst[8u + j] = B(fma(float((word1 >> (j * 4u)) & 15u), sc, bi));
    }

    // 2. Load 8 BF16 elements from hidden_w[k + h_k, r_blk + h_roff..+7] and
    //    store transposed into h_sh[r_local, h_k].
    device const B4 *hp =
        (device const B4 *)(hidden_w + ulong(k + h_k) * rank + r_blk + h_roff);
    B4 hv0 = hp[0], hv1 = hp[1];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      h_sh[(h_roff + j) * DS_FOLD_STRIDE + h_k] = hv0[j];
      h_sh[(h_roff + 4u + j) * DS_FOLD_STRIDE + h_k] = hv1[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Matrix multiply over the staged 32-K tile.
    uint v_sg = sg * 16u;
#ifdef QD_MMA_TILES
#pragma clang loop unroll(full)
    for (uint s = 0; s < 4u; ++s) {
      uint ks = s * 8u;
      threadgroup const B *ap0 = w_sh + (v_sg + at.y) * DS_FOLD_STRIDE + ks + at.x;
      threadgroup const B *ap1 = ap0 + 8u * DS_FOLD_STRIDE;
      simdgroup_float8x8 a0, a1;
      a0.thread_elements()[0] = float(ap0[0]);
      a0.thread_elements()[1] = float(ap0[1]);
      a1.thread_elements()[0] = float(ap1[0]);
      a1.thread_elements()[1] = float(ap1[1]);
      simdgroup_float8x8 b[4];
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        threadgroup const B *bp = h_sh + (c * 8u + at.x) * DS_FOLD_STRIDE + ks + at.y;
        b[c].thread_elements()[0] = float(bp[0]);
        b[c].thread_elements()[1] = float(bp[DS_FOLD_STRIDE]);
      }
      simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        simdgroup_multiply_accumulate(acc[0][c], a0, b[c], acc[0][c]);
        simdgroup_multiply_accumulate(acc[1][c], a1, b[c], acc[1][c]);
      }
    }
#else
#pragma clang loop unroll(full)
    for (uint s = 0; s < 2u; ++s) {
      uint ks = s * 16u;
      threadgroup const B *ap0 = w_sh + (v_sg + at.y) * DS_FOLD_STRIDE + ks + at.x;
      threadgroup const B *ap1 = ap0 + 8u * DS_FOLD_STRIDE;
      B8 a = B8(*(threadgroup const B4 *)ap0, *(threadgroup const B4 *)ap1);

      threadgroup const B *bp0 = h_sh + at.y * DS_FOLD_STRIDE + ks + at.x;
      threadgroup const B *bp1 = bp0 + 16u * DS_FOLD_STRIDE;
      B8 b0 = B8(*(threadgroup const B4 *)bp0,
                 *(threadgroup const B4 *)(bp0 + 8u * DS_FOLD_STRIDE));
      B8 b1 = B8(*(threadgroup const B4 *)bp1,
                 *(threadgroup const B4 *)(bp1 + 8u * DS_FOLD_STRIDE));
      ds_mma_16x32x16(c0, c1, a, b0, b1);
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Quantize each of the 2 rows owned by this lane (at.y and at.y + 8) across
  // all 32 columns using 4-lane shuffle (lanes differing in xor 1 and xor 8).
#ifdef QD_MMA_TILES
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2u; ++h) {
    uint v_idx = v_blk + sg * 16u + at.y + h * 8u;
    if (v_idx >= V)
      continue;
    float amax = 0.0f;
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c)
      amax = max(amax, max(fabs(acc[h][c].thread_elements()[0]),
                           fabs(acc[h][c].thread_elements()[1])));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 8));
    float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;

    device uchar *dst = fold_q8 + ulong(v_idx) * row_stride;
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c) {
      float v0 = acc[h][c].thread_elements()[0];
      float v1 = acc[h][c].thread_elements()[1];
      device char *qdst = (device char *)(dst + r_blk + c * 8u + at.x);
      qdst[0] = char(clamp(rint(v0 * inv), -127.0f, 127.0f));
      qdst[1] = char(clamp(rint(v1 * inv), -127.0f, 127.0f));
    }
    if (at.x == 0u)
      *(device half *)(dst + rank + grp * 2u) = half(sc);
  }
#else
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2u; ++h) {
    uint v_idx = v_blk + sg * 16u + at.y + h * 8u;
    if (v_idx >= V)
      continue;
    float4 v0 = float4(c0[h * 4u + 0u], c0[h * 4u + 1u], c0[h * 4u + 2u],
                       c0[h * 4u + 3u]);
    float4 v1 = float4(c1[h * 4u + 0u], c1[h * 4u + 1u], c1[h * 4u + 2u],
                       c1[h * 4u + 3u]);
    float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                     max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 8));
    float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;

    char4 q0 = char4(clamp(rint(v0 * inv), -127.0f, 127.0f));
    char4 q1 = char4(clamp(rint(v1 * inv), -127.0f, 127.0f));
    device uchar *dst = fold_q8 + ulong(v_idx) * row_stride;
    *(device char4 *)(dst + r_blk + at.x) = q0;
    *(device char4 *)(dst + r_blk + 16u + at.x) = q1;
    if (at.x == 0u)
      *(device half *)(dst + rank + grp * 2u) = half(sc);
  }
#endif
}

// ---- 4. Markov RNN Head (context + recurrent step + fused vocab projection) -

// Precompute static RNN context for all `count` (1..7) draft slots:
//   ctx[i, c] = bias[c] + dot(x[i], W[c, 2*R..2*R+H-1]) + dot(f_rnn, W[c, 2*R+H..2*R+2*H-1])
// p: H (2304), rank (256), count (1..7). Grid: ((3*rank + 3)/4, 1, 1), width 128.
kernel void dspark_markov_context(device const B *x, device const B *f_rnn,
                                  device const B *rnn_w, device const B *rnn_b,
                                  device float *ctx_out, PARAM, GROUP, SG, LANE) {
  uint H = p[0], rank = p[1], count = p[2];
  uint c = g.x * 4u + sg;
  uint n_out = 3u * rank;
  if (c >= n_out)
    return;
  uint stride = 2u * rank + 2u * H;
  device const B *wx = rnn_w + ulong(c) * stride + 2u * rank;
  device const B *wf = wx + H;

  float f_dot = 0.0f;
  float x_dot[7] = {0, 0, 0, 0, 0, 0, 0};

  for (uint k = lane * 4u; k < H; k += 128u) {
    float4 wfv = float4(*(device const B4 *)(wf + k));
    float4 fv = float4(*(device const B4 *)(f_rnn + k));
    f_dot = fma(fv.x, wfv.x, fma(fv.y, wfv.y, fma(fv.z, wfv.z, fma(fv.w, wfv.w, f_dot))));

    float4 wxv = float4(*(device const B4 *)(wx + k));
    for (uint i = 0; i < count; ++i) {
      float4 xv = float4(*(device const B4 *)(x + ulong(i) * H + k));
      x_dot[i] = fma(xv.x, wxv.x, fma(xv.y, wxv.y, fma(xv.z, wxv.z, fma(xv.w, wxv.w, x_dot[i]))));
    }
  }
  float base = simd_sum(f_dot) + float(rnn_b[c]);
  for (uint i = 0; i < count; ++i) {
    float tot = simd_sum(x_dot[i]) + base;
    if (!lane)
      ctx_out[ulong(i) * n_out + c] = tot;
  }
}

// Single recurrent Markov RNN step (step = 0..count-1):
//   raw = BF16([state_in, markov_w1[prev]] @ W[:, :2*R]^T + ctx[step])
//   gate = BF16(sigmoid(raw[0..R-1]))
//   cand = BF16(tanh(raw[R..2*R-1]))
//   state_out = BF16(gate * state_in + (1 - gate) * cand)
//   latent    = BF16(tanh(raw[2*R..3*R-1]))
// Uses separate state_in / state_out (ping-ponged across steps) to avoid races.
// p: step, rank (256), stride (5120). Grid: ((rank + 3)/4, 1, 1), width 128.
kernel void dspark_markov_rnn_step(device const uint *draft_ids,
                                   device const B *markov_w1,
                                   device const B *rnn_w,
                                   device const float *ctx,
                                   device const B *state_in,
                                   device B *state_out, device B *latent_out,
                                   PARAM, GROUP, SG, LANE) {
  uint step = p[0], rank = p[1], stride = p[2];
  uint c = g.x * 4u + sg;
  if (c >= rank)
    return;
  uint prev_tok = draft_ids[step];
  device const B *emb = markov_w1 + ulong(prev_tok) * rank;
  device const B *wg = rnn_w + ulong(c) * stride;
  device const B *wc = rnn_w + ulong(c + rank) * stride;
  device const B *wo = rnn_w + ulong(c + 2u * rank) * stride;

  float dg = 0.0f, dc = 0.0f, do_ = 0.0f;
  for (uint k = lane * 4u; k < rank; k += 128u) {
    float4 sv = step ? float4(*(device const B4 *)(state_in + k)) : float4(0.0f);
    float4 ev = float4(*(device const B4 *)(emb + k));

    float4 wgs = float4(*(device const B4 *)(wg + k));
    float4 wge = float4(*(device const B4 *)(wg + rank + k));
    dg = fma(sv.x, wgs.x, fma(sv.y, wgs.y, fma(sv.z, wgs.z, fma(sv.w, wgs.w, dg))));
    dg = fma(ev.x, wge.x, fma(ev.y, wge.y, fma(ev.z, wge.z, fma(ev.w, wge.w, dg))));

    float4 wcs = float4(*(device const B4 *)(wc + k));
    float4 wce = float4(*(device const B4 *)(wc + rank + k));
    dc = fma(sv.x, wcs.x, fma(sv.y, wcs.y, fma(sv.z, wcs.z, fma(sv.w, wcs.w, dc))));
    dc = fma(ev.x, wce.x, fma(ev.y, wce.y, fma(ev.z, wce.z, fma(ev.w, wce.w, dc))));

    float4 wos = float4(*(device const B4 *)(wo + k));
    float4 woe = float4(*(device const B4 *)(wo + rank + k));
    do_ = fma(sv.x, wos.x, fma(sv.y, wos.y, fma(sv.z, wos.z, fma(sv.w, wos.w, do_))));
    do_ = fma(ev.x, woe.x, fma(ev.y, woe.y, fma(ev.z, woe.z, fma(ev.w, woe.w, do_))));
  }
  dg = simd_sum(dg);
  dc = simd_sum(dc);
  do_ = simd_sum(do_);
  if (!lane) {
    ulong cbase = ulong(step) * (3u * rank);
    float rg = float(B(dg + ctx[cbase + c]));
    float rc = float(B(dc + ctx[cbase + c + rank]));
    float ro = float(B(do_ + ctx[cbase + c + 2u * rank]));
    float gate = float(B(ds_sigmoid(rg)));
    float cand = float(B(ds_tanh(rc)));
    float prev_s = step ? float(state_in[c]) : 0.0f;
    state_out[c] = B(gate * prev_s + (1.0f - gate) * cand);
    latent_out[c] = B(ds_tanh(ro));
  }
}

// Fused greedy Markov vocab projection + softcap + argmax + online logsumexp:
// Computes logits[v] = softcap(base[step, v] + fold_bias[v] + dot(latent, fold_q8[v]))
// WITHOUT writing [V] logits to DRAM! 16 quarter-SGs (8 lanes/row) per TG.
// p: V, step, softcap_bits, row_stride_bytes (272). Grid: (256, 1, 1), width 128.
kernel void dspark_markov_vocab_greedy_p1(device const B *base_logits,
                                          device const uchar *fold_q8,
                                          device const B *fold_bias,
                                          device const B *latent,
                                          device float4 *partials, PARAM, GROUP,
                                          LOCAL, SG, LANE) {
  uint V = p[0], step = p[1], row_stride = p[3];
  float cap = as_type<float>(p[2]);

  threadgroup float l_sh[256];
  l_sh[tid] = float(latent[tid]);
  l_sh[tid + 128u] = float(latent[tid + 128u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint qtr = lane >> 3;
  uint qlane = lane & 7u;
  uint worker = sg * 4u + qtr; // 0..15
  device const B *base_row = base_logits + ulong(step) * V;

  float4 l0 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 0u);
  float4 l1 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 4u);
  float4 l2 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 8u);
  float4 l3 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 12u);
  float4 l4 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 16u);
  float4 l5 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 20u);
  float4 l6 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 24u);
  float4 l7 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 28u);

  float best_v = -INFINITY;
  uint best_id = 0xFFFFFFFFu;
  float lse_m = -INFINITY;
  float lse_l = 0.0f;
  bool bad = false;

  uint stride_v = 256u * 16u;
  for (uint v = g.x * 16u + worker; v < V; v += stride_v) {
    device const uchar *row = fold_q8 + ulong(v) * row_stride;
    device const char4 *qp = (device const char4 *)(row + qlane * 32u);
    float sc = float(*(device const half *)(row + 256u + qlane * 2u));

    float4 q0 = float4(qp[0]), q1 = float4(qp[1]);
    float4 q2 = float4(qp[2]), q3 = float4(qp[3]);
    float4 q4 = float4(qp[4]), q5 = float4(qp[5]);
    float4 q6 = float4(qp[6]), q7 = float4(qp[7]);
    float d = fma(q0.x, l0.x, fma(q0.y, l0.y, fma(q0.z, l0.z, q0.w * l0.w)));
    d = fma(q1.x, l1.x, fma(q1.y, l1.y, fma(q1.z, l1.z, fma(q1.w, l1.w, d))));
    d = fma(q2.x, l2.x, fma(q2.y, l2.y, fma(q2.z, l2.z, fma(q2.w, l2.w, d))));
    d = fma(q3.x, l3.x, fma(q3.y, l3.y, fma(q3.z, l3.z, fma(q3.w, l3.w, d))));
    d = fma(q4.x, l4.x, fma(q4.y, l4.y, fma(q4.z, l4.z, fma(q4.w, l4.w, d))));
    d = fma(q5.x, l5.x, fma(q5.y, l5.y, fma(q5.z, l5.z, fma(q5.w, l5.w, d))));
    d = fma(q6.x, l6.x, fma(q6.y, l6.y, fma(q6.z, l6.z, fma(q6.w, l6.w, d))));
    d = fma(q7.x, l7.x, fma(q7.y, l7.y, fma(q7.z, l7.z, fma(q7.w, l7.w, d))));
    float dot = ds_sub8_sum(d * sc);

    if (!qlane) {
      float bias_v = float(B(float(fold_bias[v]) + dot));
      float logit = float(B(float(base_row[v]) + bias_v));
      if (cap > 0.0f)
        logit = float(B(ds_tanh(logit * (1.0f / cap)) * cap));
      if (!isfinite(logit)) {
        bad = true;
      } else {
        if (logit > best_v || (logit == best_v && v < best_id)) {
          best_v = logit;
          best_id = v;
        }
        float nm = max(lse_m, logit);
        lse_l = (lse_l > 0.0f ? lse_l * fast::exp(lse_m - nm) : 0.0f) +
                fast::exp(logit - nm);
        lse_m = nm;
      }
    }
  }

  threadgroup float tg_v[16], tg_m[16], tg_l[16];
  threadgroup uint tg_id[16];
  if (!qlane) {
    tg_v[worker] = bad ? NAN : best_v;
    tg_id[worker] = bad ? V : best_id;
    tg_m[worker] = lse_m;
    tg_l[worker] = lse_l;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float bv = -INFINITY, gm = -INFINITY, gl = 0.0f;
    uint bid = 0xFFFFFFFFu;
    bool any_bad = false;
    for (uint w = 0; w < 16u; ++w) {
      if (tg_id[w] == V || isnan(tg_v[w])) {
        any_bad = true;
        break;
      }
      if (tg_id[w] != 0xFFFFFFFFu) {
        if (tg_v[w] > bv || (tg_v[w] == bv && tg_id[w] < bid)) {
          bv = tg_v[w];
          bid = tg_id[w];
        }
        gm = max(gm, tg_m[w]);
      }
    }
    if (any_bad) {
      partials[g.x] = float4(NAN, as_type<float>(V), -INFINITY, 0.0f);
    } else {
      for (uint w = 0; w < 16u; ++w)
        if (tg_l[w] > 0.0f)
          gl += tg_l[w] * fast::exp(tg_m[w] - gm);
      partials[g.x] = float4(bv, as_type<float>(bid), gm, gl);
    }
  }
}

// Pass 2 greedy argmax + exact full-vocab top-1 probability -> draft_ids[step+1]
// and slot_conf[step]. p: step, V. Grid: (1, 1, 1), width 256.
kernel void dspark_markov_vocab_greedy_p2(device const float4 *partials,
                                          device uint *draft_ids,
                                          device float *slot_conf, PARAM, LOCAL,
                                          SG, LANE) {
  uint step = p[0], V = p[1];
  float4 e = partials[tid];
  float v = e.x;
  uint id = as_type<uint>(e.y);
  float m = e.z, l = e.w;
  bool bad = (id >= V) || !isfinite(v);

  threadgroup float sm_v[8], sm_m[8], sm_l[8];
  threadgroup uint sm_id[8], sm_bad[8];

  uint sbad = simd_sum(uint(bad));
  float sv = bad ? -INFINITY : v;
  float smax = simd_max(sv);
  uint cand = (!bad && sv == smax) ? id : 0xFFFFFFFFu;
  uint sid = simd_min(cand);
  float sm = simd_max(l > 0.0f ? m : -INFINITY);
  float sl = simd_sum(l > 0.0f ? l * fast::exp(m - sm) : 0.0f);

  if (!lane) {
    sm_bad[sg] = sbad;
    sm_v[sg] = smax;
    sm_id[sg] = sid;
    sm_m[sg] = sm;
    sm_l[sg] = sl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    bool any_bad = false;
    float bv = -INFINITY, gm = -INFINITY, gl = 0.0f;
    uint bid = V;
    for (uint s = 0; s < 8u; ++s) {
      if (sm_bad[s]) {
        any_bad = true;
        break;
      }
      if (sm_id[s] < V) {
        if (sm_v[s] > bv || (sm_v[s] == bv && sm_id[s] < bid)) {
          bv = sm_v[s];
          bid = sm_id[s];
        }
        gm = max(gm, sm_m[s]);
      }
    }
    if (any_bad || bid >= V) {
      draft_ids[step + 1u] = V;
      slot_conf[step] = 0.0f;
    } else {
      for (uint s = 0; s < 8u; ++s)
        if (sm_l[s] > 0.0f)
          gl += sm_l[s] * fast::exp(sm_m[s] - gm);
      draft_ids[step + 1u] = bid;
      slot_conf[step] = gl > 0.0f ? clamp(fast::exp(bv - gm) / gl, 0.0f, 1.0f) : 0.0f;
    }
  }
}

// Sampling mode: materialize softcapped BF16 draft logits[V] for vocab_topk_pass1/2.
// p: V, step, softcap_bits, row_stride_bytes (272). Grid: ((V + 15) / 16, 1, 1), width 128.
kernel void dspark_markov_vocab_logits(device const B *base_logits,
                                       device const uchar *fold_q8,
                                       device const B *fold_bias,
                                       device const B *latent,
                                       device B *logits_out, PARAM, GROUP,
                                       LOCAL, SG, LANE) {
  uint V = p[0], step = p[1], row_stride = p[3];
  float cap = as_type<float>(p[2]);

  threadgroup float l_sh[256];
  l_sh[tid] = float(latent[tid]);
  l_sh[tid + 128u] = float(latent[tid + 128u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint qtr = lane >> 3;
  uint qlane = lane & 7u;
  uint v = g.x * 16u + sg * 4u + qtr;
  if (v >= V)
    return;

  device const uchar *row = fold_q8 + ulong(v) * row_stride;
  device const char4 *qp = (device const char4 *)(row + qlane * 32u);
  float sc = float(*(device const half *)(row + 256u + qlane * 2u));

  float4 l0 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 0u);
  float4 l1 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 4u);
  float4 l2 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 8u);
  float4 l3 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 12u);
  float4 l4 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 16u);
  float4 l5 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 20u);
  float4 l6 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 24u);
  float4 l7 = *(threadgroup const float4 *)(l_sh + qlane * 32u + 28u);

  float4 q0 = float4(qp[0]), q1 = float4(qp[1]);
  float4 q2 = float4(qp[2]), q3 = float4(qp[3]);
  float4 q4 = float4(qp[4]), q5 = float4(qp[5]);
  float4 q6 = float4(qp[6]), q7 = float4(qp[7]);
  float d = fma(q0.x, l0.x, fma(q0.y, l0.y, fma(q0.z, l0.z, q0.w * l0.w)));
  d = fma(q1.x, l1.x, fma(q1.y, l1.y, fma(q1.z, l1.z, fma(q1.w, l1.w, d))));
  d = fma(q2.x, l2.x, fma(q2.y, l2.y, fma(q2.z, l2.z, fma(q2.w, l2.w, d))));
  d = fma(q3.x, l3.x, fma(q3.y, l3.y, fma(q3.z, l3.z, fma(q3.w, l3.w, d))));
  d = fma(q4.x, l4.x, fma(q4.y, l4.y, fma(q4.z, l4.z, fma(q4.w, l4.w, d))));
  d = fma(q5.x, l5.x, fma(q5.y, l5.y, fma(q5.z, l5.z, fma(q5.w, l5.w, d))));
  d = fma(q6.x, l6.x, fma(q6.y, l6.y, fma(q6.z, l6.z, fma(q6.w, l6.w, d))));
  d = fma(q7.x, l7.x, fma(q7.y, l7.y, fma(q7.z, l7.z, fma(q7.w, l7.w, d))));
  float dot = ds_sub8_sum(d * sc);

  if (!qlane) {
    float bias_v = float(B(float(fold_bias[v]) + dot));
    float logit = float(B(float(base_logits[ulong(step) * V + v]) + bias_v));
    if (cap > 0.0f)
      logit = float(B(ds_tanh(logit * (1.0f / cap)) * cap));
    logits_out[v] = B(logit);
  }
}

// Sample 1 draft token on GPU from sorted top-64 (vocab_topk_pass2 output) and
// record q_ids[step, 64], q_probs[step, 64], and T=1 slot_conf[step] for exact
// Leviathan/Chen rejection sampling against the target distribution.
// p: step, V, temp_bits, top_k, top_p_bits, min_p_bits, u_bits.
// Grid: (1, 1, 1), width 64.
kernel void dspark_sample_topk(device const float *topk_vals,
                               device const uint *topk_ids,
                               device uint *draft_ids, device uint *q_ids_all,
                               device float *q_probs_all,
                               device float *slot_conf, PARAM, LOCAL) {
  uint step = p[0], V = p[1], top_k = p[3];
  float temp = max(as_type<float>(p[2]), 1e-5f);
  float top_p = as_type<float>(p[4]);
  float min_p = as_type<float>(p[5]);
  float u_draw = as_type<float>(p[6]);

  threadgroup float vals[64];
  threadgroup uint ids[64];
  threadgroup float probs[64];
  vals[tid] = topk_vals[tid];
  ids[tid] = topk_ids[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint m = 0;
    while (m < 64u && ids[m] < V && isfinite(vals[m]))
      ++m;
    if (m == 0u) {
      draft_ids[step + 1u] = V;
      slot_conf[step] = 0.0f;
      for (uint i = 0; i < 64u; ++i) {
        q_ids_all[step * 64u + i] = V;
        q_probs_all[step * 64u + i] = 0.0f;
      }
      return;
    }
    uint n = (top_k > 0u && top_k < m) ? top_k : m;
    float peak = vals[0];
    float total = 0.0f;
    for (uint i = 0; i < n; ++i) {
      float w = exp((vals[i] - peak) / temp);
      probs[i] = w;
      total += w;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
      float run = 0.0f;
      for (uint i = 0; i < n; ++i) {
        run += probs[i];
        if (run >= top_p * total) {
          n = i + 1u;
          total = run;
          break;
        }
      }
    }
    if (min_p > 0.0f) {
      uint k = 1u;
      float thresh = min_p * probs[0];
      while (k < n && probs[k] >= thresh)
        ++k;
      for (uint i = k; i < n; ++i)
        total -= probs[i];
      n = k;
    }
    float inv = total > 0.0f ? (1.0f / total) : 0.0f;
    float u = u_draw * total;
    uint pick = n - 1u;
    for (uint i = 0; i < n; ++i) {
      u -= probs[i];
      if (u < 0.0f) {
        pick = i;
        break;
      }
    }
    draft_ids[step + 1u] = ids[pick];
    for (uint i = 0; i < 64u; ++i) {
      q_ids_all[step * 64u + i] = i < n ? ids[i] : V;
      q_probs_all[step * 64u + i] = i < n ? (probs[i] * inv) : 0.0f;
    }
    // T=1 confidence over top-64 for adaptive verify block sizing.
    float sum1 = 0.0f, confidence = 0.0f;
    for (uint i = 0; i < m; ++i) {
      float w1 = exp(vals[i] - peak);
      sum1 += w1;
      if (i < n)
        confidence += w1 * probs[i] * inv;
    }
    slot_conf[step] = sum1 > 0.0f ? (confidence / sum1) : 0.0f;
  }
}
