// Metal 4 kernels for DFlash2 block-diffusion parallel speculative drafting
// (RadixArk/Qwen4-35B-A3B-Dflash2: 5 causal sliding-window GQA layers,
// H=2048, intermediate=6144, 16 Q heads, 2 KV heads, D=128, W=2048, B=8,
// plain RMSNorm eps=1e-6, NeoX RoPE theta=1e7, 2-tap grouped dynamic conv).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

typedef bfloat B;
typedef vec<B, 4> B4;
typedef vec<B, 8> B8;

#define PARAM constant uint *p [[buffer(15)]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]

// Copy one target layer's h.mixed ([rows, 2048] BF16) into slot tap_idx of
// packed [rows, 5 * 2048] BF16 target_hidden buffer.
// Grid: (1, rows, 1), width 256. p: rows, tap_idx, num_taps (5).
kernel void dflash_capture_tap(device const B *src, device B *dst, PARAM, GROUP,
                               uint tid [[thread_index_in_threadgroup]]) {
  uint row = g.y, tap = p[1], num_taps = p[2];
  if (row >= p[0])
    return;
  B8 v = *(device const B8 *)(src + ulong(row) * 2048u + tid * 8u);
  *(device B8 *)(dst + (ulong(row) * num_taps + tap) * 2048u + tid * 8u) = v;
}

// Fast BF16 x BF16 linear projection Y[M, N] = X[M, K] @ W[N, K]^T for M <= 16.
// 4 simdgroups (width 128), 2 output cols/SG (8 cols/TG), coalesced B8 loads
// reusing X across 2 columns and up to 8 rows per TG (0 TG mem, 0 barriers).
// Grid: (N / 8, (M + 7) / 8, 1), width 128. p: K, N, M.
kernel void dflash_bf16_linear_small(device const B *x, device const B *w,
                                     device B *y, PARAM, GROUP, LANE,
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  uint K = p[0], N = p[1], M = p[2];
  uint col0 = g.x * 8u + sg * 2u;
  uint row0 = g.y * 8u;
  uint rows = min(8u, M > row0 ? M - row0 : 0u);
  if (!rows || col0 >= N)
    return;
  device const B *wr0 = w + ulong(col0) * K;
  device const B *wr1 = wr0 + K;
  float a0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float a1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (rows == 8u) {
    for (uint k = lane * 8u; k < K; k += 256u) {
      B8 wv0 = *(device const B8 *)(wr0 + k);
      B8 wv1 = *(device const B8 *)(wr1 + k);
      float4 u0 = float4(wv0[0], wv0[1], wv0[2], wv0[3]);
      float4 u1 = float4(wv0[4], wv0[5], wv0[6], wv0[7]);
      float4 v0 = float4(wv1[0], wv1[1], wv1[2], wv1[3]);
      float4 v1 = float4(wv1[4], wv1[5], wv1[6], wv1[7]);
#pragma clang loop unroll(full)
      for (uint r = 0; r < 8u; ++r) {
        B8 xv = *(device const B8 *)(x + ulong(row0 + r) * K + k);
        float x0 = float(xv[0]), x1 = float(xv[1]), x2 = float(xv[2]), x3 = float(xv[3]);
        float x4 = float(xv[4]), x5 = float(xv[5]), x6 = float(xv[6]), x7 = float(xv[7]);
        a0[r] = fma(x0, u0.x, fma(x1, u0.y, fma(x2, u0.z, fma(x3, u0.w,
                fma(x4, u1.x, fma(x5, u1.y, fma(x6, u1.z, fma(x7, u1.w, a0[r]))))))));
        a1[r] = fma(x0, v0.x, fma(x1, v0.y, fma(x2, v0.z, fma(x3, v0.w,
                fma(x4, v1.x, fma(x5, v1.y, fma(x6, v1.z, fma(x7, v1.w, a1[r]))))))));
      }
    }
  } else {
    for (uint k = lane * 8u; k < K; k += 256u) {
      B8 wv0 = *(device const B8 *)(wr0 + k);
      B8 wv1 = *(device const B8 *)(wr1 + k);
      float4 u0 = float4(wv0[0], wv0[1], wv0[2], wv0[3]);
      float4 u1 = float4(wv0[4], wv0[5], wv0[6], wv0[7]);
      float4 v0 = float4(wv1[0], wv1[1], wv1[2], wv1[3]);
      float4 v1 = float4(wv1[4], wv1[5], wv1[6], wv1[7]);
      for (uint r = 0; r < rows; ++r) {
        B8 xv = *(device const B8 *)(x + ulong(row0 + r) * K + k);
        float x0 = float(xv[0]), x1 = float(xv[1]), x2 = float(xv[2]), x3 = float(xv[3]);
        float x4 = float(xv[4]), x5 = float(xv[5]), x6 = float(xv[6]), x7 = float(xv[7]);
        a0[r] = fma(x0, u0.x, fma(x1, u0.y, fma(x2, u0.z, fma(x3, u0.w,
                fma(x4, u1.x, fma(x5, u1.y, fma(x6, u1.z, fma(x7, u1.w, a0[r]))))))));
        a1[r] = fma(x0, v0.x, fma(x1, v0.y, fma(x2, v0.z, fma(x3, v0.w,
                fma(x4, v1.x, fma(x5, v1.y, fma(x6, v1.z, fma(x7, v1.w, a1[r]))))))));
      }
    }
  }
  for (uint r = 0; r < rows; ++r) {
    float s0 = simd_sum(a0[r]), s1 = simd_sum(a1[r]);
    if (!lane) {
      y[ulong(row0 + r) * N + col0] = B(s0);
      y[ulong(row0 + r) * N + col0 + 1u] = B(s1);
    }
  }
}

// BF16 x BF16 linear projection Y[M, N] = X[M, K] @ W[N, K]^T for prefill M > 16.
// Grid: (N / 64, (M + 63) / 64, 1), width 128. p: K, N, M.
kernel void dflash_bf16_linear_large(device const B *x, device const B *w,
                                     device B *y, PARAM, GROUP) {
  using shape = dextents<int, 2>;
  tensor<device B, shape, tensor_inline> a(const_cast<device B *>(x),
                                           shape(p[0], p[2])),
      b(const_cast<device B *>(w), shape(p[0], p[1]));
  tensor<device B, shape, tensor_inline> c(y, shape(p[1], p[2]));
  constexpr auto spec =
      matmul2d_descriptor(64, 64, int(dynamic_extent), false, true);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto lhs = a.slice(0, g.y * 64);
  auto rhs = b.slice(0, g.x * 64);
  auto dst = c.slice(g.x * 64, g.y * 64);
  op.run(lhs, rhs, dst);
}

// Fused BF16 SwiGLU: Y[M, N] = silu(X[M, K] @ Wg[N, K]^T) * (X[M, K] @ Wu[N, K]^T)
// for M <= 16. Single pass over X for both gate and up, 4 simdgroups (width 128),
// 1 output col/SG (4 cols/TG), 0 intermediate DRAM traffic, 0 TG mem.
// Grid: (N / 4, (M + 7) / 8, 1), width 128. p: K, N, M.
kernel void dflash_bf16_glu_small(device const B *x, device const B *wg,
                                  device const B *wu, device B *y, PARAM,
                                  GROUP, LANE,
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  uint K = p[0], N = p[1], M = p[2];
  uint col = g.x * 4u + sg;
  uint row0 = g.y * 8u;
  uint rows = min(8u, M > row0 ? M - row0 : 0u);
  if (!rows || col >= N)
    return;
  device const B *wgr = wg + ulong(col) * K;
  device const B *wur = wu + ulong(col) * K;
  float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float au[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint k = lane * 8u; k < K; k += 256u) {
    B8 wgv = *(device const B8 *)(wgr + k);
    B8 wuv = *(device const B8 *)(wur + k);
    float4 g0 = float4(wgv[0], wgv[1], wgv[2], wgv[3]);
    float4 g1 = float4(wgv[4], wgv[5], wgv[6], wgv[7]);
    float4 u0 = float4(wuv[0], wuv[1], wuv[2], wuv[3]);
    float4 u1 = float4(wuv[4], wuv[5], wuv[6], wuv[7]);
#pragma clang loop unroll(full)
    for (uint r = 0; r < 8u; ++r) {
      if (r < rows) {
        B8 xv = *(device const B8 *)(x + ulong(row0 + r) * K + k);
        float x0 = float(xv[0]), x1 = float(xv[1]), x2 = float(xv[2]), x3 = float(xv[3]);
        float x4 = float(xv[4]), x5 = float(xv[5]), x6 = float(xv[6]), x7 = float(xv[7]);
        ag[r] = fma(x0, g0.x, fma(x1, g0.y, fma(x2, g0.z, fma(x3, g0.w,
                fma(x4, g1.x, fma(x5, g1.y, fma(x6, g1.z, fma(x7, g1.w, ag[r]))))))));
        au[r] = fma(x0, u0.x, fma(x1, u0.y, fma(x2, u0.z, fma(x3, u0.w,
                fma(x4, u1.x, fma(x5, u1.y, fma(x6, u1.z, fma(x7, u1.w, au[r]))))))));
      }
    }
  }
  for (uint r = 0; r < rows; ++r) {
    float gv = float(B(simd_sum(ag[r])));
    float uv = float(B(simd_sum(au[r])));
    if (!lane) {
      float s = gv / (1.f + precise::exp(-gv));
      y[ulong(row0 + r) * N + col] = B(s * uv);
    }
  }
}

// Plain RMSNorm (use_gemma_norm = false: multiplies by weight, NOT 1 + weight).
// H = 2048, eps = 1e-6. Grid: (1, rows, 1), width 256. p: rows.
kernel void dflash_rmsnorm(device const B *x, device const B *w, device B *y,
                           PARAM, GROUP, LANE,
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  uint row = g.y;
  if (row >= p[0])
    return;
  ulong base = ulong(row) * 2048u;
  B8 xv = *(device const B8 *)(x + base + tid * 8u);
  float sq = 0.f;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8u; ++j) {
    float v = float(xv[j]);
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  if (!lane)
    partial[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = lane < 8u ? partial[lane] : 0.f;
  total = simd_sum(total);
  float inv = precise::rsqrt(total / 2048.f + 1e-6f);
  B8 wv = *(device const B8 *)(w + tid * 8u);
  B8 ov;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8u; ++j)
    ov[j] = B(float(xv[j]) * inv * float(wv[j]));
  *(device B8 *)(y + base + tid * 8u) = ov;
}

// Fused residual add + plain RMSNorm:
//   res_out = B(float(res_in) + float(x))
//   y       = RMSNorm(res_out, w, 1e-6)
// Grid: (1, rows, 1), width 256. p: rows.
kernel void dflash_add_rmsnorm(device const B *x, device const B *res_in,
                               device const B *w, device B *y,
                               device B *res_out, PARAM, GROUP, LANE,
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  uint row = g.y;
  if (row >= p[0])
    return;
  ulong base = ulong(row) * 2048u;
  B8 xv = *(device const B8 *)(x + base + tid * 8u);
  B8 rv = *(device const B8 *)(res_in + base + tid * 8u);
  B8 sumv;
  float sq = 0.f;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8u; ++j) {
    B s = B(float(rv[j]) + float(xv[j]));
    sumv[j] = s;
    float fs = float(s);
    sq = fma(fs, fs, sq);
  }
  *(device B8 *)(res_out + base + tid * 8u) = sumv;
  sq = simd_sum(sq);
  if (!lane)
    partial[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = lane < 8u ? partial[lane] : 0.f;
  total = simd_sum(total);
  float inv = precise::rsqrt(total / 2048.f + 1e-6f);
  B8 wv = *(device const B8 *)(w + tid * 8u);
  B8 ov;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8u; ++j)
    ov[j] = B(float(sumv[j]) * inv * float(wv[j]));
  *(device B8 *)(y + base + tid * 8u) = ov;
}

// Final block residual add + plain RMSNorm for prediction rows [1 .. rows] ->
// output rows [0 .. rows - 1] (skipping anchor row 0 and res_out write).
// Grid: (1, rows, 1), width 256. p: rows (7).
kernel void dflash_final_norm_pred(device const B *x, device const B *res_in,
                                   device const B *w, device B *y, PARAM, GROUP,
                                   LANE, uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  uint out_row = g.y;
  if (out_row >= p[0])
    return;
  ulong src_base = ulong(out_row + 1u) * 2048u;
  ulong dst_base = ulong(out_row) * 2048u;
  B8 xv = *(device const B8 *)(x + src_base + tid * 8u);
  B8 rv = *(device const B8 *)(res_in + src_base + tid * 8u);
  B8 sumv;
  float sq = 0.f;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8u; ++j) {
    B s = B(float(rv[j]) + float(xv[j]));
    sumv[j] = s;
    float fs = float(s);
    sq = fma(fs, fs, sq);
  }
  sq = simd_sum(sq);
  if (!lane)
    partial[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = lane < 8u ? partial[lane] : 0.f;
  total = simd_sum(total);
  float inv = precise::rsqrt(total / 2048.f + 1e-6f);
  B8 wv = *(device const B8 *)(w + tid * 8u);
  B8 ov;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8u; ++j)
    ov[j] = B(float(sumv[j]) * inv * float(wv[j]));
  *(device B8 *)(y + dst_base + tid * 8u) = ov;
}

// DFlash2 grouped dynamic 2-tap causal depthwise conv (block_size=8, group=16,
// H=2048). Matches sglang's _dflash_grouped_conv_kernel bit-for-bit in FP32.
// delta: [rows, 2, 2, 128] BF16 (output of kernel_projection [512, 2048]).
// base:  [2, 2, 2048] BF16 (side 0 = input conv, side 1 = output conv).
// Grid: (8, rows, 1), width 256. p: rows, side (0 or 1).
kernel void dflash_grouped_conv(device const B *h, device const B *delta,
                                device const B *base_k, device B *out, PARAM,
                                GROUP, uint tid [[thread_index_in_threadgroup]]) {
  uint row = g.y, side = p[1];
  if (row >= p[0])
    return;
  uint col = g.x * 256u + tid;
  uint grp = col >> 4;
  uint pos = row & 7u;
  device const B *bside = base_k + side * 4096u;
  device const B *drow = delta + ulong(row) * 512u + side * 256u;

  float c0 = float(bside[col]) + float(drow[grp]);
  float acc = c0 * float(h[ulong(row) * 2048u + col]);
  if (pos >= 1u) {
    float c1 = float(bside[2048u + col]) + float(drow[128u + grp]);
    acc = fma(c1, float(h[ulong(row - 1u) * 2048u + col]), acc);
  }
  out[ulong(row) * 2048u + col] = B(acc);
}

// Plain RMSNorm (D=128, eps=1e-6) + NeoX RoPE (rotary_dim=128, theta=1e7) on
// draft block Q (16 heads) and K (2 heads) in one dispatch.
// Grid: (18, rows, 1), width 32. p: rows, start_pos.
kernel void dflash_qk_norm_rope(device const B *q_in, device const B *k_in,
                                device const B *qn_w, device const B *kn_w,
                                device B *q_out, device B *k_out, PARAM, GROUP,
                                LANE) {
  uint row = g.y, head = g.x;
  if (row >= p[0])
    return;
  bool is_k = head >= 16u;
  uint h = is_k ? (head - 16u) : head;
  device const B *src = (is_k ? k_in : q_in) + (ulong(row) * (is_k ? 2u : 16u) + h) * 128u;
  device const B *w = is_k ? kn_w : qn_w;
  device B *dst = (is_k ? k_out : q_out) + (ulong(row) * (is_k ? 2u : 16u) + h) * 128u;

  // Lane l owns two NeoX pairs: (l, l+64) and (l+32, l+96).
  uint d0 = lane, d1 = lane + 32u;
  float x0 = float(src[d0]), y0 = float(src[d0 + 64u]);
  float x1 = float(src[d1]), y1 = float(src[d1 + 64u]);
  float sq = fma(x0, x0, fma(y0, y0, fma(x1, x1, y1 * y1)));
  float inv = precise::rsqrt(simd_sum(sq) / 128.f + 1e-6f);

  x0 = float(B(x0 * inv * float(w[d0])));
  y0 = float(B(y0 * inv * float(w[d0 + 64u])));
  x1 = float(B(x1 * inv * float(w[d1])));
  y1 = float(B(y1 * inv * float(w[d1 + 64u])));

  float pos = float(p[1] + row);
  float a0 = pos / precise::pow(10000000.f, float(d0) / 64.f);
  float c0 = precise::cos(a0), s0 = precise::sin(a0);
  float a1 = pos / precise::pow(10000000.f, float(d1) / 64.f);
  float c1 = precise::cos(a1), s1 = precise::sin(a1);

  dst[d0] = B(fma(x0, c0, -y0 * s0));
  dst[d0 + 64u] = B(fma(y0, c0, x0 * s0));
  dst[d1] = B(fma(x1, c1, -y1 * s1));
  dst[d1 + 64u] = B(fma(y1, c1, x1 * s1));
}

// Materialize context K (plain RMSNorm + NeoX RoPE) and V into draft KV cache
// at logical positions [start_pos .. start_pos + rows - 1].
// Cache layout: [2 KV heads, capacity, 128] BF16.
// Grid: (2, rows, 1), width 32. p: rows, start_pos, capacity.
kernel void dflash_k_norm_rope_append(device const B *k_in,
                                      device const B *v_in,
                                      device const B *kn_w, device B *k_cache,
                                      device B *v_cache, PARAM, GROUP, LANE) {
  uint kv = g.x, row = g.y, cap = p[2];
  if (row >= p[0])
    return;
  uint pos_u = p[1] + row;
  // Position is absolute for RoPE. Only the physical ring address wraps.
  ulong src_off = (ulong(row) * 2u + kv) * 128u;
  device const B *ks = k_in + src_off;
  device const B *vs = v_in + src_off;

  uint d0 = lane, d1 = lane + 32u;
  float x0 = float(ks[d0]), y0 = float(ks[d0 + 64u]);
  float x1 = float(ks[d1]), y1 = float(ks[d1 + 64u]);
  float sq = fma(x0, x0, fma(y0, y0, fma(x1, x1, y1 * y1)));
  float inv = precise::rsqrt(simd_sum(sq) / 128.f + 1e-6f);

  x0 = float(B(x0 * inv * float(kn_w[d0])));
  y0 = float(B(y0 * inv * float(kn_w[d0 + 64u])));
  x1 = float(B(x1 * inv * float(kn_w[d1])));
  y1 = float(B(y1 * inv * float(kn_w[d1 + 64u])));

  float pos = float(pos_u);
  float a0 = pos / precise::pow(10000000.f, float(d0) / 64.f);
  float c0 = precise::cos(a0), s0 = precise::sin(a0);
  float a1 = pos / precise::pow(10000000.f, float(d1) / 64.f);
  float c1 = precise::cos(a1), s1 = precise::sin(a1);

  ulong dst_off = (ulong(kv) * ulong(cap) + ulong(pos_u & (cap - 1u))) * 128u;
  device B *kd = k_cache + dst_off;
  device B *vd = v_cache + dst_off;
  kd[d0] = B(fma(x0, c0, -y0 * s0));
  kd[d0 + 64u] = B(fma(y0, c0, x0 * s0));
  kd[d1] = B(fma(x1, c1, -y1 * s1));
  kd[d1 + 64u] = B(fma(y1, c1, x1 * s1));

  vd[d0] = vs[d0];
  vd[d0 + 64u] = vs[d0 + 64u];
  vd[d1] = vs[d1];
  vd[d1 + 64u] = vs[d1 + 64u];
}

// Causal sliding-window (W=2048) GQA attention (16 Q heads : 2 KV heads, D=128)
// for a DFlash2 draft block of B=8 rows at positions [prefix_len .. prefix_len+B-1].
// Attends causally to context KV [win_start .. prefix_len-1] and block KV [0 .. row].
// Grid: (16, block_size, 1), width 256 (8 simdgroups). p: prefix_len, capacity, block_size.
kernel void dflash_attn_sliding(device const B *q, device const B *k_blk,
                                device const B *v_blk, device const B *k_cache,
                                device const B *v_cache, device B *out, PARAM,
                                GROUP, LANE,
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  uint qh = g.x, row = g.y, prefix_len = p[0], cap = p[1];
  uint kv = qh >> 3;
  uint q_pos = prefix_len + row;
  uint win_start = q_pos >= cap ? q_pos + 1u - cap : 0u;
  uint col = lane * 4u;

  float4 qv = float4(*(device const B4 *)(q + (ulong(row) * 16u + qh) * 128u + col)) *
              0.08838834764831845f; // 1 / sqrt(128)

  float peak = -FLT_MAX, sum = 0.f;
  float4 num = float4(0.f);
  ulong cache_base = ulong(kv) * ulong(cap) * 128u + col;

  for (uint k_pos = win_start + sg; k_pos <= q_pos; k_pos += 8u) {
    float4 kv4, vv4;
    if (k_pos < prefix_len) {
      ulong off = cache_base + ulong(k_pos & (cap - 1u)) * 128u;
      kv4 = float4(*(device const B4 *)(k_cache + off));
      vv4 = float4(*(device const B4 *)(v_cache + off));
    } else {
      ulong off = (ulong(k_pos - prefix_len) * 2u + kv) * 128u + col;
      kv4 = float4(*(device const B4 *)(k_blk + off));
      vv4 = float4(*(device const B4 *)(v_blk + off));
    }
    float s = fma(qv.x, kv4.x, fma(qv.y, kv4.y, fma(qv.z, kv4.z, qv.w * kv4.w)));
    s = simd_sum(s);
    float nxt = max(peak, s);
    float ow = fast::exp(peak - nxt), nw = fast::exp(s - nxt);
    sum = fma(sum, ow, nw);
    num = fma(num, float4(ow), nw * vv4);
    peak = nxt;
  }

  threadgroup float sg_peak[8], sg_sum[8];
  threadgroup float4 sg_num[8][32];
  if (!lane) {
    sg_peak[sg] = peak;
    sg_sum[sg] = sum;
  }
  sg_num[sg][lane] = num;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float g_peak = -FLT_MAX;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
      g_peak = max(g_peak, sg_peak[i]);
    float g_sum = 0.f;
    float4 g_num = float4(0.f);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
      if (sg_sum[i] > 0.f) {
        float w = fast::exp(sg_peak[i] - g_peak);
        g_sum = fma(w, sg_sum[i], g_sum);
        g_num = fma(float4(w), sg_num[i][lane], g_num);
      }
    }
    float inv = 1.f / g_sum;
    float4 res = g_num * inv;
    *(device B4 *)(out + (ulong(row) * 16u + qh) * 128u + col) =
        B4(B(res.x), B(res.y), B(res.z), B(res.w));
  }
}
