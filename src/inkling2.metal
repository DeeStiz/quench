// Clean-room Metal 4 kernels for the Inkling-2-Loop architecture adapter
// (Inkling2LoopForConditionalGeneration: looped 24-layer / 48-visit transformer
// with Block Attention Residuals, MessageGate loop controllers, static & dynamic
// k=4 short convolutions, sliding+global GQA with relative position bias and
// query-dependent attention sinks, NVFP4 g=16 & MXFP8 g=32 softcapped MoE,
// and softcapped Q4 LM head).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>
#include <metal_tensor>
#include "mpp_accumulator.h"
using namespace metal;
using namespace mpp::tensor_ops;

#include "file_affine.h"
#include "inkling2_glu.h"
#include "nvfp4.h"

typedef bfloat B;
typedef vec<B, 4> B4;
typedef vec<B, 8> B8;
typedef vec<float, 8> F8;
#ifdef QD_MMA_TILES
#include <metal_simdgroup_matrix>

static inline uint2 ink_block_coord(uint lane) {
  return uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
               ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
}

// Multiply up to 16 rows (2 x 8) by 32 channels (4 x 8) over a 32-wide K tile
// staged in threadgroup memory [32][stride]. When has1 is false (<= 8 rows),
// the second 8-row block is skipped completely.
static inline void ink_mma_k32(device const B *xp0, device const B *xp1,
                               bool v0, bool v1, bool has1, uint k,
                               threadgroup const B *w_sh, uint stride,
                               uint2 at, thread simdgroup_float8x8 (&acc0)[4],
                               thread simdgroup_float8x8 (&acc1)[4]) {
#pragma clang loop unroll(full)
  for (uint s = 0; s < 4u; ++s) {
    uint ks = s * 8u;
    simdgroup_float8x8 a0, a1;
    a0.thread_elements()[0] = v0 ? float(xp0[k + ks]) : 0.0f;
    a0.thread_elements()[1] = v0 ? float(xp0[k + ks + 1u]) : 0.0f;
    if (has1) {
      a1.thread_elements()[0] = v1 ? float(xp1[k + ks]) : 0.0f;
      a1.thread_elements()[1] = v1 ? float(xp1[k + ks + 1u]) : 0.0f;
    }
    simdgroup_float8x8 b[4];
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c) {
      threadgroup const B *wp = w_sh + (c * 8u + at.x) * stride + ks + at.y;
      b[c].thread_elements()[0] = float(wp[0]);
      b[c].thread_elements()[1] = float(wp[stride]);
    }
    simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c) {
      simdgroup_multiply_accumulate(acc0[c], a0, b[c], acc0[c]);
      if (has1)
        simdgroup_multiply_accumulate(acc1[c], a1, b[c], acc1[c]);
    }
  }
}
#endif
#define PARAM constant uint *p [[buffer(15)]]
#define GLOBAL uint i [[thread_position_in_grid]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define LOCAL uint tid [[thread_index_in_threadgroup]]
#define LANE uint lane [[thread_index_in_simdgroup]]
#define SG uint sg [[simdgroup_index_in_threadgroup]]

// ---- Format decoders (NVFP4 E2M1 + FP8 E4M3FN + MXFP8 UE8M0) ---------------

constant float kFP4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

constant float kE4M3Lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 480.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, -480.0f,
};

inline float decode_e4m3fn(uchar b) { return kE4M3Lut[b]; }

inline float decode_ue8m0(uchar b) {
  return b == 0u ? 5.87747175e-39f : as_type<float>(uint(b) << 23);
}

inline uint2 ink_frag_coord(uint lane) {
  uint quad = lane >> 2;
  return uint2(((quad & 2) | (lane & 1)) * 4u, (quad & 4) | ((lane >> 1) & 3u));
}

inline void ink_mma_16x32x16(thread F8 &c0, thread F8 &c1, B8 a, B8 b0, B8 b1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) op;
  auto left = op.get_left_input_cooperative_tensor<B, B, float>();
  auto right = op.get_right_input_cooperative_tensor<B, B, float>();
  auto acc = mpp_accumulator(op, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8; ++i) {
    left[i] = a[i];
    right[i] = b0[i];
    right[8 + i] = b1[i];
    acc[i] = c0[i];
    acc[8 + i] = c1[i];
  }
  op.run(left, right, acc);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8; ++i) {
    c0[i] = acc[i];
    c1[i] = acc[8 + i];
  }
}

inline uint load_u32_bytes(device const uchar *base, ulong byte_off) {
  return uint(*(device const FileWord *)(base + byte_off));
}

// ---- Embedding + embed_norm (Q4 affine g=64 -> BF16) -----------------------
// p: H, group, eps_bits. Grid: (1, rows, 1), width 256.
kernel void ink_embed_q4_norm(device const uint *ids,
                              device const FileWord *codes,
                              device const FileBF16 *scales,
                              device const FileBF16 *biases,
                              device const B *norm_w, device B *out, PARAM,
                              GROUP, LOCAL, SG, LANE) {
  uint H = p[0], group = p[1];
  float eps = as_type<float>(p[2]);
  uint row = g.y;
  uint tok = ids[row];
  ulong w_base = ulong(tok) * H;
  ulong s_base = ulong(tok) * (H / group);

  float vals[12];
  float sq = 0.0f;
  uint n_elem = 0;
  for (uint c = tid; c < H; c += 256u) {
    uint word = codes[(w_base + c) >> 3];
    uint nib = (word >> ((c & 7u) * 4u)) & 15u;
    uint gr = c / group;
    float v = fma(float(nib), float(scales[s_base + gr]), float(biases[s_base + gr]));
    // Round embedding lookup to BF16 before embed_norm, matching nn.Embedding -> RMSNorm.
    v = float(B(v));
    vals[n_elem++] = v;
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  threadgroup float smem[8];
  if (!lane)
    smem[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < 8u; ++s)
    total += smem[s];
  float inv = rsqrt(total / float(H) + eps);
  uint idx = 0;
  for (uint c = tid; c < H; c += 256u) {
    float y = vals[idx++] * inv * float(norm_w[c]);
    out[ulong(row) * H + c] = B(y);
  }
}

// x = cap * tanh(x / cap), after a head that has no soft cap of its own.
// p: values, cap. Grid ((values + 255) / 256, 1, 1), width 256.
kernel void ink_softcap(device B *x, PARAM, GLOBAL) {
  float cap = as_type<float>(p[1]);
  if (i < p[0])
    x[i] = B(ink_tanh(float(x[i]) / cap) * cap);
}

// ---- RMSNorm (BF16 or FP32 input -> BF16 output, vectorized float4) --------
// p: H, eps_bits, in_is_f32, in_row_offset. Grid: (1, rows, 1), width 256.
kernel void ink_rmsnorm(device const uchar *x_raw, device const B *weight,
                        device B *out, PARAM, GROUP, LOCAL, SG, LANE) {
  uint H = p[0], in_f32 = p[2], row_off = p[3];
  float eps = as_type<float>(p[1]);
  uint row = g.y;
  uint H4 = H >> 2; // 2304 / 4 = 576
  float4 vals[3];
  float sq = 0.0f;
  uint n = 0;
  if (in_f32) {
    device const float4 *xf =
        (device const float4 *)((device const float *)x_raw + ulong(row_off + row) * H);
    for (uint c4 = tid; c4 < H4; c4 += 256u) {
      float4 v = xf[c4];
      vals[n++] = v;
      sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
  } else {
    device const B4 *xb =
        (device const B4 *)((device const B *)x_raw + ulong(row_off + row) * H);
    for (uint c4 = tid; c4 < H4; c4 += 256u) {
      float4 v = float4(xb[c4]);
      vals[n++] = v;
      sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
  }
  sq = simd_sum(sq);
  threadgroup float smem[8];
  if (!lane)
    smem[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < 8u; ++s)
    total += smem[s];
  float inv = rsqrt(total / float(H) + eps);
  device const B4 *w4 = (device const B4 *)weight;
  device B4 *o4 = (device B4 *)(out + ulong(row) * H);
  uint idx = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u)
    o4[c4] = B4(vals[idx++] * inv * float4(w4[c4]));
}

// ---- Copy rows (BF16) into a block-state slot ------------------------------
// p: H, rows, dst_row_offset, src_row_offset. Grid: ((rows*H+255)/256, 1, 1), width 256.
kernel void ink_copy_bf16(device const B *src, device B *dst, PARAM, GLOBAL) {
  uint H = p[0], rows = p[1], dst_off = p[2], src_off = p[3];
  uint total = rows * H;
  if (i >= total)
    return;
  dst[ulong(dst_off) * H + i] = src[ulong(src_off) * H + i];
}

// ---- Block Attention Residual & Message Attention Residual -----------------
// Single-pass vectorized float4/bfloat4: caches normalized sources in registers
// so blocks and partial are read from DRAM only ONCE.
// p: H, num_blocks(1..4), num_queries(1..4), rows, block_row_stride,
//    query_offset_floats, block_start, flags(bit0=partial_is_f32).
// Grid: (1, rows, 1), width 256.
kernel void ink_attn_res(device const B *blocks, device const uchar *partial_raw,
                         device const float *queries, device float *out, PARAM,
                         GROUP, LOCAL, SG, LANE) {
  uint H = p[0], n_blk = p[1], n_q = p[2], rows = p[3];
  uint blk_stride = p[4], q_off = p[5], blk_start = p[6], partial_f32 = p[7] & 1u;
  uint row = g.y;
  uint M = n_blk + 1u; // <= 5
  uint H4 = H >> 2;    // 576
  constexpr float eps = 1e-6f;
  float inv_sqrt_h = rsqrt(float(H));

  threadgroup float sm_sq[8];
  threadgroup float sm_q[4][8];
  threadgroup float scores[4][5];
  float4 cached[5][3];

  for (uint m = 0; m < M; ++m) {
    float sq = 0.0f;
    float qdot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint k = 0;
    if (m < n_blk) {
      device const B4 *src =
          (device const B4 *)(blocks + (ulong(blk_start + m) * blk_stride + row) * H);
      for (uint c4 = tid; c4 < H4; c4 += 256u) {
        float4 v = float4(src[c4]);
        cached[m][k++] = v;
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        for (uint q = 0; q < n_q; ++q) {
          float4 qv = ((device const float4 *)(queries + ulong(q_off) + ulong(q) * H))[c4];
          qdot[q] = fma(v.x, qv.x, fma(v.y, qv.y, fma(v.z, qv.z, fma(v.w, qv.w, qdot[q]))));
        }
      }
    } else if (partial_f32) {
      device const float4 *src =
          (device const float4 *)((device const float *)partial_raw + ulong(row) * H);
      for (uint c4 = tid; c4 < H4; c4 += 256u) {
        float4 v = src[c4];
        cached[m][k++] = v;
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        for (uint q = 0; q < n_q; ++q) {
          float4 qv = ((device const float4 *)(queries + ulong(q_off) + ulong(q) * H))[c4];
          qdot[q] = fma(v.x, qv.x, fma(v.y, qv.y, fma(v.z, qv.z, fma(v.w, qv.w, qdot[q]))));
        }
      }
    } else {
      device const B4 *src =
          (device const B4 *)((device const B *)partial_raw + ulong(row) * H);
      for (uint c4 = tid; c4 < H4; c4 += 256u) {
        float4 v = float4(src[c4]);
        cached[m][k++] = v;
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        for (uint q = 0; q < n_q; ++q) {
          float4 qv = ((device const float4 *)(queries + ulong(q_off) + ulong(q) * H))[c4];
          qdot[q] = fma(v.x, qv.x, fma(v.y, qv.y, fma(v.z, qv.z, fma(v.w, qv.w, qdot[q]))));
        }
      }
    }
    sq = simd_sum(sq);
    if (!lane)
      sm_sq[sg] = sq;
    for (uint q = 0; q < n_q; ++q) {
      float dq = simd_sum(qdot[q]);
      if (!lane)
        sm_q[q][sg] = dq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3] +
                     sm_sq[4] + sm_sq[5] + sm_sq[6] + sm_sq[7];
    float inv = rsqrt(total_sq / float(H) + eps);
    for (uint j = 0; j < k; ++j)
      cached[m][j] *= inv;
    if (!tid) {
      for (uint q = 0; q < n_q; ++q) {
        float tot = sm_q[q][0] + sm_q[q][1] + sm_q[q][2] + sm_q[q][3] +
                    sm_q[q][4] + sm_q[q][5] + sm_q[q][6] + sm_q[q][7];
        scores[q][m] = tot * inv * inv_sqrt_h;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!tid) {
    for (uint q = 0; q < n_q; ++q) {
      float mx = scores[q][0];
      for (uint m = 1; m < M; ++m)
        mx = max(mx, scores[q][m]);
      float sum_e = 0.0f;
      for (uint m = 0; m < M; ++m) {
        float e = exp(scores[q][m] - mx);
        scores[q][m] = e;
        sum_e += e;
      }
      float inv_s = 1.0f / sum_e;
      for (uint m = 0; m < M; ++m)
        scores[q][m] *= inv_s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint k = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u, ++k) {
    float4 acc[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    for (uint m = 0; m < M; ++m) {
      float4 nv = cached[m][k];
      for (uint q = 0; q < n_q; ++q)
        acc[q] = fma(float4(scores[q][m]), nv, acc[q]);
    }
    for (uint q = 0; q < n_q; ++q)
      ((device float4 *)(out + (ulong(q) * rows + row) * H))[c4] = acc[q];
  }
}

// Fused single-query BlockAttentionResidual + RMSNorm -> BF16 (bit-exact with
// ink_attn_res(n_q=1) + ink_rmsnorm, eliminating the FP32 DRAM round-trip & barrier).
// p: H, num_blocks(1..4), rows, block_row_stride, flags(bit0=partial_is_f32),
//    norm_eps_bits, row_offset(for logits_mode==1 single-row final_norm).
// Grid: (1, out_rows, 1), width 256.
kernel void ink_attn_res_norm(device const B *blocks,
                              device const uchar *partial_raw,
                              device const float *query,
                              device const B *norm_w, device B *out, PARAM,
                              GROUP, LOCAL, SG, LANE) {
  uint H = p[0], n_blk = p[1], blk_stride = p[3];
  uint partial_f32 = p[4] & 1u;
  float norm_eps = as_type<float>(p[5]);
  uint row_off = p[6];
  uint out_row = g.y;
  uint row = row_off + out_row;
  uint M = n_blk + 1u;
  uint H4 = H >> 2;
  constexpr float eps = 1e-6f;
  float inv_sqrt_h = rsqrt(float(H));

  threadgroup float sm_sq[8];
  threadgroup float sm_q[8];
  threadgroup float scores[5];
  float4 cached[5][3];

  for (uint m = 0; m < M; ++m) {
    float sq = 0.0f;
    float qdot = 0.0f;
    uint k = 0;
    if (m < n_blk) {
      device const B4 *src =
          (device const B4 *)(blocks + (ulong(m) * blk_stride + row) * H);
      for (uint c4 = tid; c4 < H4; c4 += 256u) {
        float4 v = float4(src[c4]);
        cached[m][k++] = v;
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        float4 qv = ((device const float4 *)query)[c4];
        qdot = fma(v.x, qv.x, fma(v.y, qv.y, fma(v.z, qv.z, fma(v.w, qv.w, qdot))));
      }
    } else if (partial_f32) {
      device const float4 *src =
          (device const float4 *)((device const float *)partial_raw + ulong(row) * H);
      for (uint c4 = tid; c4 < H4; c4 += 256u) {
        float4 v = src[c4];
        cached[m][k++] = v;
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        float4 qv = ((device const float4 *)query)[c4];
        qdot = fma(v.x, qv.x, fma(v.y, qv.y, fma(v.z, qv.z, fma(v.w, qv.w, qdot))));
      }
    } else {
      device const B4 *src =
          (device const B4 *)((device const B *)partial_raw + ulong(row) * H);
      for (uint c4 = tid; c4 < H4; c4 += 256u) {
        float4 v = float4(src[c4]);
        cached[m][k++] = v;
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
        float4 qv = ((device const float4 *)query)[c4];
        qdot = fma(v.x, qv.x, fma(v.y, qv.y, fma(v.z, qv.z, fma(v.w, qv.w, qdot))));
      }
    }
    sq = simd_sum(sq);
    qdot = simd_sum(qdot);
    if (!lane) {
      sm_sq[sg] = sq;
      sm_q[sg] = qdot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3] +
                     sm_sq[4] + sm_sq[5] + sm_sq[6] + sm_sq[7];
    float inv = rsqrt(total_sq / float(H) + eps);
    for (uint j = 0; j < k; ++j)
      cached[m][j] *= inv;
    if (!tid) {
      float tot = sm_q[0] + sm_q[1] + sm_q[2] + sm_q[3] +
                  sm_q[4] + sm_q[5] + sm_q[6] + sm_q[7];
      scores[m] = tot * inv * inv_sqrt_h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!tid) {
    float mx = scores[0];
    for (uint m = 1; m < M; ++m)
      mx = max(mx, scores[m]);
    float sum_e = 0.0f;
    for (uint m = 0; m < M; ++m) {
      float e = exp(scores[m] - mx);
      scores[m] = e;
      sum_e += e;
    }
    float inv_s = 1.0f / sum_e;
    for (uint m = 0; m < M; ++m)
      scores[m] *= inv_s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float4 mix[3];
  float nsq = 0.0f;
  uint k = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u, ++k) {
    float4 acc = float4(0.0f);
    for (uint m = 0; m < M; ++m)
      acc = fma(float4(scores[m]), cached[m][k], acc);
    mix[k] = acc;
    nsq = fma(acc.x, acc.x, fma(acc.y, acc.y, fma(acc.z, acc.z, fma(acc.w, acc.w, nsq))));
  }
  nsq = simd_sum(nsq);
  if (!lane)
    sm_sq[sg] = nsq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total_n = sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3] +
                  sm_sq[4] + sm_sq[5] + sm_sq[6] + sm_sq[7];
  float inv_n = rsqrt(total_n / float(H) + norm_eps);

  device const B4 *w4 = (device const B4 *)norm_w;
  device B4 *o4 = (device B4 *)(out + ulong(out_row) * H);
  uint j = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u, ++j)
    o4[c4] = B4(mix[j] * inv_n * float4(w4[c4]));
}

// Fused 3-query BlockAttentionResidual + 3x RMSNorm -> BF16 (bit-exact with
// ink_attn_res(n_q=3, partial_is_bf16) + 3x ink_rmsnorm for non-looped full
// attention layers, eliminating FP32 mixed DRAM round-trips and 3 dispatches).
// p: H, num_blocks(1..4), rows, block_row_stride, norm_eps_bits.
// Grid: (1, rows, 1), width 256.
kernel void ink_attn_res_norm3(device const B *blocks, device const B *partial,
                               device const float *queries,
                               device const B *q_norm, device const B *k_norm,
                               device const B *v_norm, device B *q_out,
                               device B *k_out, device B *v_out, PARAM, GROUP,
                               LOCAL, SG, LANE) {
  uint H = p[0], n_blk = p[1], blk_stride = p[3];
  float norm_eps = as_type<float>(p[4]);
  uint row = g.y;
  uint M = n_blk + 1u;
  uint H4 = H >> 2;
  constexpr float eps = 1e-6f;
  float inv_sqrt_h = rsqrt(float(H));

  threadgroup float sm_sq[8];
  threadgroup float sm_q[3][8];
  threadgroup float scores[3][5];
  float4 cached[5][3];

  for (uint m = 0; m < M; ++m) {
    float sq = 0.0f;
    float qdot[3] = {0.0f, 0.0f, 0.0f};
    uint k = 0;
    device const B4 *src =
        m < n_blk
            ? (device const B4 *)(blocks + (ulong(m) * blk_stride + row) * H)
            : (device const B4 *)(partial + ulong(row) * H);
    for (uint c4 = tid; c4 < H4; c4 += 256u) {
      float4 v = float4(src[c4]);
      cached[m][k++] = v;
      sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
      for (uint q = 0; q < 3u; ++q) {
        float4 qv = ((device const float4 *)(queries + ulong(q) * H))[c4];
        qdot[q] = fma(v.x, qv.x, fma(v.y, qv.y, fma(v.z, qv.z, fma(v.w, qv.w, qdot[q]))));
      }
    }
    sq = simd_sum(sq);
    if (!lane)
      sm_sq[sg] = sq;
    for (uint q = 0; q < 3u; ++q) {
      float dq = simd_sum(qdot[q]);
      if (!lane)
        sm_q[q][sg] = dq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3] +
                     sm_sq[4] + sm_sq[5] + sm_sq[6] + sm_sq[7];
    float inv = rsqrt(total_sq / float(H) + eps);
    for (uint j = 0; j < k; ++j)
      cached[m][j] *= inv;
    if (!tid) {
      for (uint q = 0; q < 3u; ++q) {
        float tot = sm_q[q][0] + sm_q[q][1] + sm_q[q][2] + sm_q[q][3] +
                    sm_q[q][4] + sm_q[q][5] + sm_q[q][6] + sm_q[q][7];
        scores[q][m] = tot * inv * inv_sqrt_h;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!tid) {
    for (uint q = 0; q < 3u; ++q) {
      float mx = scores[q][0];
      for (uint m = 1; m < M; ++m)
        mx = max(mx, scores[q][m]);
      float sum_e = 0.0f;
      for (uint m = 0; m < M; ++m) {
        float e = exp(scores[q][m] - mx);
        scores[q][m] = e;
        sum_e += e;
      }
      float inv_s = 1.0f / sum_e;
      for (uint m = 0; m < M; ++m)
        scores[q][m] *= inv_s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float4 mix[3][3];
  float nsq[3] = {0.0f, 0.0f, 0.0f};
  uint k = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u, ++k) {
    float4 acc[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};
    for (uint m = 0; m < M; ++m) {
      float4 nv = cached[m][k];
      for (uint q = 0; q < 3u; ++q)
        acc[q] = fma(float4(scores[q][m]), nv, acc[q]);
    }
    for (uint q = 0; q < 3u; ++q) {
      mix[q][k] = acc[q];
      nsq[q] = fma(acc[q].x, acc[q].x,
                   fma(acc[q].y, acc[q].y,
                       fma(acc[q].z, acc[q].z, fma(acc[q].w, acc[q].w, nsq[q]))));
    }
  }
  for (uint q = 0; q < 3u; ++q) {
    float s = simd_sum(nsq[q]);
    if (!lane)
      sm_q[q][sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv_n[3];
  for (uint q = 0; q < 3u; ++q) {
    float tot = sm_q[q][0] + sm_q[q][1] + sm_q[q][2] + sm_q[q][3] +
                sm_q[q][4] + sm_q[q][5] + sm_q[q][6] + sm_q[q][7];
    inv_n[q] = rsqrt(tot / float(H) + norm_eps);
  }
  device const B4 *qw4 = (device const B4 *)q_norm;
  device const B4 *kw4 = (device const B4 *)k_norm;
  device const B4 *vw4 = (device const B4 *)v_norm;
  device B4 *qo4 = (device B4 *)(q_out + ulong(row) * H);
  device B4 *ko4 = (device B4 *)(k_out + ulong(row) * H);
  device B4 *vo4 = (device B4 *)(v_out + ulong(row) * H);
  uint j = 0;
  for (uint c4 = tid; c4 < H4; c4 += 256u, ++j) {
    qo4[c4] = B4(mix[0][j] * inv_n[0] * float4(qw4[c4]));
    ko4[c4] = B4(mix[1][j] * inv_n[1] * float4(kw4[c4]));
    vo4[c4] = B4(mix[2][j] * inv_n[2] * float4(vw4[c4]));
  }
}

// ---- Loop MessageController (rank-64 gated residual blend, multi-TG) -------
// Stage 1: pair = [rms_norm(x), rms_norm(msg)] (BF16), hidden = pair @ down_w.T (FP32)
// Parallelized across rank/4 = 16 threadgroups per row (4 simdgroups, 1 rank/SG)
// with vectorized float4/bfloat4 reads!
// p: H, rank(64), x_row_off, msg_row_off, eps_bits.
// Grid: (rank / 4, rows, 1), width 128.
kernel void ink_msg_down(device const float *x, device const float *msg,
                         device const B *down_w, device float *hidden, PARAM,
                         GROUP, LOCAL, SG, LANE) {
  uint H = p[0], rank = p[1], x_off = p[2], m_off = p[3];
  float eps = as_type<float>(p[4]);
  uint row = g.y;
  uint r = g.x * 4u + sg;
  uint H4 = H >> 2;
  device const float4 *xp4 = (device const float4 *)(x + ulong(x_off + row) * H);
  device const float4 *mp4 = (device const float4 *)(msg + ulong(m_off + row) * H);

  float sq_x = 0.0f, sq_m = 0.0f;
  for (uint c4 = tid; c4 < H4; c4 += 128u) {
    float4 vx = xp4[c4], vm = mp4[c4];
    sq_x = fma(vx.x, vx.x, fma(vx.y, vx.y, fma(vx.z, vx.z, fma(vx.w, vx.w, sq_x))));
    sq_m = fma(vm.x, vm.x, fma(vm.y, vm.y, fma(vm.z, vm.z, fma(vm.w, vm.w, sq_m))));
  }
  sq_x = simd_sum(sq_x);
  sq_m = simd_sum(sq_m);
  threadgroup float sm_x[4], sm_m[4];
  if (!lane) {
    sm_x[sg] = sq_x;
    sm_m[sg] = sq_m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tx = sm_x[0] + sm_x[1] + sm_x[2] + sm_x[3];
  float tm = sm_m[0] + sm_m[1] + sm_m[2] + sm_m[3];
  float ix = rsqrt(tx / float(H) + eps);
  float im = rsqrt(tm / float(H) + eps);

  if (r >= rank)
    return;
  device const B4 *wx4 = (device const B4 *)(down_w + ulong(r) * (2u * H));
  device const B4 *wm4 = (device const B4 *)(down_w + ulong(r) * (2u * H) + H);
  float acc = 0.0f;
  for (uint c4 = lane; c4 < H4; c4 += 32u) {
    float4 nx = float4(B4(xp4[c4] * ix));
    float4 nm = float4(B4(mp4[c4] * im));
    float4 wx = float4(wx4[c4]);
    float4 wm = float4(wm4[c4]);
    acc = fma(nx.x, wx.x, fma(nx.y, wx.y, fma(nx.z, wx.z, fma(nx.w, wx.w, acc))));
    acc = fma(nm.x, wm.x, fma(nm.y, wm.y, fma(nm.z, wm.z, fma(nm.w, wm.w, acc))));
  }
  acc = simd_sum(acc);
  if (!lane)
    hidden[ulong(row) * rank + r] = acc;
}

// Stage 2: forget = tanh(h @ forget_w.T), gain = tanh(h @ gain_w.T),
//          out_f32 = (1 - forget) * x + gain * msg  (followed by ink_rmsnorm!)
// Parallelized across (H + 127)/128 = 18 threadgroups per row!
// p: H, rank(64), x_row_off, msg_row_off.
// Grid: ((H + 127)/128, rows, 1), width 128.
kernel void ink_msg_apply_norm(device const float *x, device const float *msg,
                               device const float *hidden,
                               device const B *forget_w, device const B *gain_w,
                               device float *out_f32, PARAM, GROUP, LOCAL) {
  uint H = p[0], rank = p[1], x_off = p[2], m_off = p[3];
  uint row = g.y;
  uint c = g.x * 128u + tid;
  threadgroup float4 h_sh[16];
  if (tid < (rank >> 2))
    h_sh[tid] = ((device const float4 *)(hidden + ulong(row) * rank))[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= H)
    return;
  device const B4 *fw4 = (device const B4 *)(forget_w + ulong(c) * rank);
  device const B4 *gw4 = (device const B4 *)(gain_w + ulong(c) * rank);
  float fd = 0.0f, gd = 0.0f;
  uint r4 = rank >> 2;
  for (uint j = 0; j < r4; ++j) {
    float4 hr = h_sh[j];
    float4 fv = float4(fw4[j]);
    float4 gv = float4(gw4[j]);
    fd = fma(hr.x, fv.x, fma(hr.y, fv.y, fma(hr.z, fv.z, fma(hr.w, fv.w, fd))));
    gd = fma(hr.x, gv.x, fma(hr.y, gv.y, fma(hr.z, gv.z, fma(hr.w, gv.w, gd))));
  }
  float fg = ink_tanh(fd);
  float gg = ink_tanh(gd);
  out_f32[ulong(row) * H + c] =
      (1.0f - fg) * x[ulong(x_off + row) * H + c] +
      gg * msg[ulong(m_off + row) * H + c];
}

// ---- Byte-safe Q4 affine g=64 GEMV for arbitrary K%64==0, rows=1..8 --------
// p: k, n, out_softcap_bits(0=none). Grid: ((n + 3)/4, 1, 1), width 128.
template <uint N>
kernel void ink_affine_q4(device const B *x, device const FileWord *code,
                          device const FileBF16 *scale,
                          device const FileBF16 *bias, device B *out,
                          PARAM, uint g [[threadgroup_position_in_grid]],
                          SG, uint sgs [[simdgroups_per_threadgroup]],
                          LANE) {
  uint k = p[0], n = p[1];
  float cap = as_type<float>(p[2]);
  uint row = g * sgs + sg;
  if (row >= n)
    return;
  ulong base = ulong(row) * k;
  float sum[N];
#pragma clang loop unroll(full)
  for (uint t = 0; t < N; ++t)
    sum[t] = 0.0f;

  // Each lane reads 16 nibbles (2 uint32 words) per step = 1/4 of a 64-elem group.
  for (uint start = lane * 16u; start < k; start += 512u) {
    ulong widx = (base + start) >> 3;
    uint w0 = code[widx], w1 = code[widx + 1u];
    ulong gr = (base + start) >> 6;
    float s = float(scale[gr]), b = float(bias[gr]);
    float4 q0 = float4(float(w0 & 15u), float((w0 >> 4) & 15u),
                       float((w0 >> 8) & 15u), float((w0 >> 12) & 15u));
    float4 q1 = float4(float((w0 >> 16) & 15u), float((w0 >> 20) & 15u),
                       float((w0 >> 24) & 15u), float((w0 >> 28) & 15u));
    float4 q2 = float4(float(w1 & 15u), float((w1 >> 4) & 15u),
                       float((w1 >> 8) & 15u), float((w1 >> 12) & 15u));
    float4 q3 = float4(float((w1 >> 16) & 15u), float((w1 >> 20) & 15u),
                       float((w1 >> 24) & 15u), float((w1 >> 28) & 15u));
#pragma clang loop unroll(full)
    for (uint t = 0; t < N; ++t) {
      device const B *xt = x + ulong(t) * k + start;
      float4 x0 = float4(*(device const bfloat4 *)(xt));
      float4 x1 = float4(*(device const bfloat4 *)(xt + 4));
      float4 x2 = float4(*(device const bfloat4 *)(xt + 8));
      float4 x3 = float4(*(device const bfloat4 *)(xt + 12));
      float tot = ((x0.x + x0.y) + (x0.z + x0.w)) +
                  ((x1.x + x1.y) + (x1.z + x1.w)) +
                  ((x2.x + x2.y) + (x2.z + x2.w)) +
                  ((x3.x + x3.y) + (x3.z + x3.w));
      float dot = fma(q0.x, x0.x, fma(q0.y, x0.y, fma(q0.z, x0.z, q0.w * x0.w)));
      dot = fma(q1.x, x1.x, fma(q1.y, x1.y, fma(q1.z, x1.z, fma(q1.w, x1.w, dot))));
      dot = fma(q2.x, x2.x, fma(q2.y, x2.y, fma(q2.z, x2.z, fma(q2.w, x2.w, dot))));
      dot = fma(q3.x, x3.x, fma(q3.y, x3.y, fma(q3.z, x3.z, fma(q3.w, x3.w, dot))));
      sum[t] += fma(s, dot, b * tot);
    }
  }
#pragma clang loop unroll(full)
  for (uint t = 0; t < N; ++t) {
    float v = simd_sum(sum[t]);
    if (!lane) {
      if (cap > 0.0f)
        v = ink_tanh(v * (1.0f / cap)) * cap;
      else if (cap < 0.0f) {
        float bv = max(float(B(v)), 0.0f);
        v = bv * bv;
      }
      out[ulong(t) * n + row] = B(v);
    }
  }
}

#define INK_Q4_SMALL(N)                                                        \
  template [[host_name("ink_affine_q4_r" #N)]] kernel void                     \
  ink_affine_q4<N>(device const B *, device const FileWord *,                  \
                   device const FileBF16 *, device const FileBF16 *,           \
                   device B *, constant uint *, uint, uint, uint, uint);
INK_Q4_SMALL(1) INK_Q4_SMALL(2) INK_Q4_SMALL(3) INK_Q4_SMALL(4)
INK_Q4_SMALL(5) INK_Q4_SMALL(6) INK_Q4_SMALL(7) INK_Q4_SMALL(8)
#undef INK_Q4_SMALL

// ---- Static k=4 short causal depthwise convolution -------------------------
// weight: [C, 4] BF16 (w[0]=t-3, w[1]=t-2, w[2]=t-1, w[3]=t)
// state:  [3, C] FP32 (state[0]=t-3, state[1]=t-2, state[2]=t-1)
// flags: bit0=add_residual, bit1=out_is_f32, bit2=residual_is_f32, bit3=capture_snap
// p: C, rows, flags. Grid: ((C + 255)/256, 1, 1), width 256.
kernel void ink_sconv_static(device const B *x, device const B *weight,
                             device float *state, device uchar *out_raw,
                             device const uchar *res_raw, device float *snap,
                             PARAM, GLOBAL) {
  uint C = p[0], rows = p[1], flags = p[2];
  if (i >= C)
    return;
  bool add_res = (flags & 1u) != 0u;
  bool out_f32 = (flags & 2u) != 0u;
  bool res_f32 = (flags & 4u) != 0u;
  bool cap_snap = (flags & 8u) != 0u;
  float w0 = float(weight[i * 4u + 0u]);
  float w1 = float(weight[i * 4u + 1u]);
  float w2 = float(weight[i * 4u + 2u]);
  float w3 = float(weight[i * 4u + 3u]);
  float s0 = state[0u * C + i];
  float s1 = state[1u * C + i];
  float s2 = state[2u * C + i];
  constexpr float inv_sqrt5 = 0.4472135954999579f;

  for (uint r = 0; r < rows; ++r) {
    float xf = float(x[ulong(r) * C + i]);
    float c = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * xf)));
    float y = float(B((c + xf) * inv_sqrt5));
    if (add_res) {
      float rv = res_f32 ? ((device const float *)res_raw)[ulong(r) * C + i]
                         : float(((device const B *)res_raw)[ulong(r) * C + i]);
      y += rv;
    }
    if (out_f32)
      ((device float *)out_raw)[ulong(r) * C + i] = y;
    else
      ((device B *)out_raw)[ulong(r) * C + i] = B(y);
    s0 = s1;
    s1 = s2;
    s2 = xf;
    if (cap_snap) {
      ulong sb = ulong(r) * 3u * C + i;
      snap[sb + 0u * C] = s0;
      snap[sb + 1u * C] = s1;
      snap[sb + 2u * C] = s2;
    }
  }
  state[0u * C + i] = s0;
  state[1u * C + i] = s1;
  state[2u * C + i] = s2;
}

// ---- Dynamic k=4 short causal conv (full-attention K & V) ------------------
// static_w: [4, C] BF16 (lag 0 = current t, lag 3 = t-3)
// dyn_w:    [rows, num_kv, 4] BF16 (lag 0 = current t, lag 3 = t-3)
// state:    [3, C] FP32 (state[0]=t-3, state[1]=t-2, state[2]=t-1)
// p: C(1024), num_kv(8), rows, capture_snap. Grid: ((C+255)/256, 1, 1), width 256.
kernel void ink_sconv_dynamic(device const B *x, device const B *static_w,
                              device const B *dyn_w, device float *state,
                              device B *out, device float *snap, PARAM, GLOBAL) {
  uint C = p[0], num_kv = p[1], rows = p[2], cap_snap = p[3];
  if (i >= C)
    return;
  uint head_dim = C / num_kv;
  uint h = i / head_dim;
  float sw0 = float(static_w[0u * C + i]);
  float sw1 = float(static_w[1u * C + i]);
  float sw2 = float(static_w[2u * C + i]);
  float sw3 = float(static_w[3u * C + i]);
  float s0 = state[0u * C + i]; // t-3
  float s1 = state[1u * C + i]; // t-2
  float s2 = state[2u * C + i]; // t-1
  constexpr float inv_3 = 1.0f / 3.0f; // 1 / sqrt(2*4 + 1)

  for (uint r = 0; r < rows; ++r) {
    float xf = float(x[ulong(r) * C + i]);
    ulong db = (ulong(r) * num_kv + h) * 4u;
    float w0 = sw0 + float(dyn_w[db + 0u]); // lag 0 (t)
    float w1 = sw1 + float(dyn_w[db + 1u]); // lag 1 (t-1)
    float w2 = sw2 + float(dyn_w[db + 2u]); // lag 2 (t-2)
    float w3 = sw3 + float(dyn_w[db + 3u]); // lag 3 (t-3)
    float c = fma(w0, xf, fma(w1, s2, fma(w2, s1, w3 * s0)));
    out[ulong(r) * C + i] = B((c + xf) * inv_3);
    s0 = s1;
    s1 = s2;
    s2 = xf;
    if (cap_snap) {
      ulong sb = ulong(r) * 3u * C + i;
      snap[sb + 0u * C] = s0;
      snap[sb + 1u * C] = s1;
      snap[sb + 2u * C] = s2;
    }
  }
  state[0u * C + i] = s0;
  state[1u * C + i] = s1;
  state[2u * C + i] = s2;
}

// Restore conv state [3, C] FP32 from snap[keep - 1] after a rejected verify.
// p: C, keep. Grid: ((3*C + 255)/256, 1, 1), width 256.
kernel void ink_sconv_restore(device const float *snap, device float *state,
                              PARAM, GLOBAL) {
  uint C = p[0], keep = p[1];
  uint total = 3u * C;
  if (i >= total)
    return;
  state[i] = snap[ulong(keep - 1u) * total + i];
}

// ---- Fused head prep (Q/K/V/R scale, L2 clip, V norm, log-scale) + KV write -
// Grid: (64, rows, 1), width 32:
//   g.x in [0..23]:  Q head (D=128), scale + L2 clip + optional log-scale (in-place)
//   g.x in [24..31]: K head (D=128), L2 clip -> k_cache[h, slot]
//   g.x in [32..39]: V head (D=128), unweighted RMSNorm -> v_cache[h, slot]
//   g.x in [40..63]: R head (D=16),  scale + L2 clip + optional log-scale (in-place)
// p: start_pos, cache_cap, is_sliding, log_scale, qk_clip_bits, rel_clip_bits,
//    eps_bits, log_floor.
template <bool IS_Q4>
static inline void ink_prepare_heads_append_impl(
    device B *q, device const B *k, device const B *v, device B *r,
    device const B *q_scale, device const B *rel_scale,
    device uchar *k_cache, device uchar *v_cache, constant uint *p, uint3 g,
    uint lane) {
  uint start_pos = p[0], cap = p[1], is_sliding = p[2], log_scale = p[3];
  float qk_clip = as_type<float>(p[4]);
  float rel_clip = as_type<float>(p[5]);
  float eps = as_type<float>(p[6]);
  float log_floor = float(p[7]);
  uint row = g.y;
  uint pos = start_pos + row;
  uint slot = is_sliding ? (pos % cap) : pos;
  float tau = 1.0f;
  if (log_scale) {
    float ratio = float(pos + 1u) / log_floor;
    if (ratio > 1.0f)
      tau = 1.0f + 0.1f * log(ratio);
  }

  if (g.x < 24u) {
    uint h = g.x;
    device B *qp = q + (ulong(row) * 24u + h) * 128u;
    device const B *sp = q_scale + ulong(h) * 128u;
    float x0 = float(qp[lane * 4u + 0u]) * float(sp[lane * 4u + 0u]);
    float x1 = float(qp[lane * 4u + 1u]) * float(sp[lane * 4u + 1u]);
    float x2 = float(qp[lane * 4u + 2u]) * float(sp[lane * 4u + 2u]);
    float x3 = float(qp[lane * 4u + 3u]) * float(sp[lane * 4u + 3u]);
    float sq = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
    float factor = min(qk_clip / (sqrt(sq) + 1e-6f), 1.0f);
    x0 = float(B(x0 * factor)) * tau;
    x1 = float(B(x1 * factor)) * tau;
    x2 = float(B(x2 * factor)) * tau;
    x3 = float(B(x3 * factor)) * tau;
    qp[lane * 4u + 0u] = B(x0);
    qp[lane * 4u + 1u] = B(x1);
    qp[lane * 4u + 2u] = B(x2);
    qp[lane * 4u + 3u] = B(x3);
  } else if (g.x < 32u) {
    uint h = g.x - 24u;
    device const B *kp = k + (ulong(row) * 8u + h) * 128u;
    float x0 = float(kp[lane * 4u + 0u]);
    float x1 = float(kp[lane * 4u + 1u]);
    float x2 = float(kp[lane * 4u + 2u]);
    float x3 = float(kp[lane * 4u + 3u]);
    float sq = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
    float factor = min(qk_clip / (sqrt(sq) + 1e-6f), 1.0f);
    if (!IS_Q4) {
      device B *dst = (device B *)k_cache + (ulong(h) * cap + slot) * 128u;
      dst[lane * 4u + 0u] = B(x0 * factor);
      dst[lane * 4u + 1u] = B(x1 * factor);
      dst[lane * 4u + 2u] = B(x2 * factor);
      dst[lane * 4u + 3u] = B(x3 * factor);
    } else {
      device uchar *dst =
          k_cache + (ulong(h) * cap + slot) * NVFP4_ROW_BYTES_D128;
      nvfp4_store_d128(dst, lane, x0 * factor, x1 * factor, x2 * factor,
                       x3 * factor);
    }
  } else if (g.x < 40u) {
    uint h = g.x - 32u;
    device const B *vp = v + (ulong(row) * 8u + h) * 128u;
    float x0 = float(vp[lane * 4u + 0u]);
    float x1 = float(vp[lane * 4u + 1u]);
    float x2 = float(vp[lane * 4u + 2u]);
    float x3 = float(vp[lane * 4u + 3u]);
    float sq = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
    float inv = rsqrt(sq * (1.0f / 128.0f) + eps);
    if (!IS_Q4) {
      device B *dst = (device B *)v_cache + (ulong(h) * cap + slot) * 128u;
      dst[lane * 4u + 0u] = B(x0 * inv);
      dst[lane * 4u + 1u] = B(x1 * inv);
      dst[lane * 4u + 2u] = B(x2 * inv);
      dst[lane * 4u + 3u] = B(x3 * inv);
    } else {
      device uchar *dst =
          v_cache + (ulong(h) * cap + slot) * NVFP4_ROW_BYTES_D128;
      nvfp4_store_d128(dst, lane, x0 * inv, x1 * inv, x2 * inv, x3 * inv);
    }
  } else {
    uint h = g.x - 40u;
    device B *rp = r + (ulong(row) * 24u + h) * 16u;
    device const B *sp = rel_scale + ulong(h) * 16u;
    float x = lane < 16u ? float(rp[lane]) * float(sp[lane]) : 0.0f;
    float sq = simd_sum(x * x);
    float factor = min(rel_clip / (sqrt(sq) + 1e-6f), 1.0f);
    if (lane < 16u)
      rp[lane] = B(float(B(x * factor)) * tau);
  }
}

kernel void ink_prepare_heads_append(device B *q, device const B *k,
                                     device const B *v, device B *r,
                                     device const B *q_scale,
                                     device const B *rel_scale,
                                     device uchar *k_cache,
                                     device uchar *v_cache, PARAM, GROUP,
                                     LANE) {
  ink_prepare_heads_append_impl<false>(q, k, v, r, q_scale, rel_scale, k_cache,
                                       v_cache, p, g, lane);
}

kernel void ink_prepare_heads_append_q4(device B *q, device const B *k,
                                        device const B *v, device B *r,
                                        device const B *q_scale,
                                        device const B *rel_scale,
                                        device uchar *k_cache,
                                        device uchar *v_cache, PARAM, GROUP,
                                        LANE) {
  ink_prepare_heads_append_impl<true>(q, k, v, r, q_scale, rel_scale, k_cache,
                                      v_cache, p, g, lane);
}

// ---- Sliding-window & Prefill Attention (fused rel_proj + sink + gate) -----
// GQA 24:8, head_dim=128, d_rel=16. Online softmax seeded with query-dependent
// sink (equivalent to an extra zero K/V token with logit = sink_proj).
// p: start_pos, cache_cap, is_sliding, rel_extent(1024).
// Grid: (24, rows, 1), width 256 (8 simdgroups splitting keys).
kernel void ink_attn_fused(device const B *q, device const B *r,
                           device const B *sinks, device const B *gate,
                           device const B *rel_proj, device const B *k_cache,
                           device const B *v_cache, device B *out, PARAM, GROUP,
                           SG, LANE) {
  uint start_pos = p[0], cap = p[1], is_sliding = p[2], rel_ext = p[3];
  uint h = g.x, row = g.y;
  uint kv_h = h / 3u;
  uint q_pos = start_pos + row;
  uint k_start = (is_sliding && q_pos + 1u > rel_ext) ? (q_pos + 1u - rel_ext) : 0u;
  constexpr float scale = 0.08838834764831845f; // 1 / sqrt(128)

  device const B *qp = q + (ulong(row) * 24u + h) * 128u;
  float q0 = float(qp[lane * 4u + 0u]) * scale;
  float q1 = float(qp[lane * 4u + 1u]) * scale;
  float q2 = float(qp[lane * 4u + 2u]) * scale;
  float q3 = float(qp[lane * 4u + 3u]) * scale;

  device const B *rp = r + (ulong(row) * 24u + h) * 16u;
  float r_val = lane < 16u ? float(rp[lane]) : 0.0f;

  float m = (sg == 0u) ? float(sinks[ulong(row) * 24u + h]) : -INFINITY;
  float l = (sg == 0u) ? 1.0f : 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  device const B *kc = k_cache + ulong(kv_h) * cap * 128u;
  device const B *vc = v_cache + ulong(kv_h) * cap * 128u;

  for (uint kp = k_start + sg; kp <= q_pos; kp += 8u) {
    uint slot = is_sliding ? (kp % cap) : kp;
    device const B *kk = kc + ulong(slot) * 128u;
    float dot = fma(q0, float(kk[lane * 4u + 0u]),
                    fma(q1, float(kk[lane * 4u + 1u]),
                        fma(q2, float(kk[lane * 4u + 2u]),
                            q3 * float(kk[lane * 4u + 3u]))));
    uint dist = q_pos - kp;
    float rdot = (dist < rel_ext && lane < 16u)
                     ? r_val * float(rel_proj[ulong(lane) * rel_ext + dist])
                     : 0.0f;
    float score = simd_sum(dot) + simd_sum(rdot);

    float m_new = max(m, score);
    float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
    float beta = exp(score - m_new);
    device const B *vv = vc + ulong(slot) * 128u;
    a0 = fma(beta, float(vv[lane * 4u + 0u]), a0 * alpha);
    a1 = fma(beta, float(vv[lane * 4u + 1u]), a1 * alpha);
    a2 = fma(beta, float(vv[lane * 4u + 2u]), a2 * alpha);
    a3 = fma(beta, float(vv[lane * 4u + 3u]), a3 * alpha);
    l = l * alpha + beta;
    m = m_new;
  }

  threadgroup float sm_m[8], sm_l[8];
  threadgroup float sm_o[8][128];
  if (!lane) {
    sm_m[sg] = m;
    sm_l[sg] = l;
  }
  sm_o[sg][lane * 4u + 0u] = a0;
  sm_o[sg][lane * 4u + 1u] = a1;
  sm_o[sg][lane * 4u + 2u] = a2;
  sm_o[sg][lane * 4u + 3u] = a3;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float gm = sm_m[0];
    for (uint s = 1u; s < 8u; ++s)
      gm = max(gm, sm_m[s]);
    float gl = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      if (sm_l[s] == 0.0f)
        continue;
      float w = exp(sm_m[s] - gm);
      gl += w * sm_l[s];
      o0 = fma(w, sm_o[s][lane * 4u + 0u], o0);
      o1 = fma(w, sm_o[s][lane * 4u + 1u], o1);
      o2 = fma(w, sm_o[s][lane * 4u + 2u], o2);
      o3 = fma(w, sm_o[s][lane * 4u + 3u], o3);
    }
    float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    device const B *gp = gate + (ulong(row) * 24u + h) * 128u;
    device B *op = out + (ulong(row) * 24u + h) * 128u;
    op[lane * 4u + 0u] = B(o0 * inv * ink_sigmoid(float(gp[lane * 4u + 0u])));
    op[lane * 4u + 1u] = B(o1 * inv * ink_sigmoid(float(gp[lane * 4u + 1u])));
    op[lane * 4u + 2u] = B(o2 * inv * ink_sigmoid(float(gp[lane * 4u + 2u])));
    op[lane * 4u + 3u] = B(o3 * inv * ink_sigmoid(float(gp[lane * 4u + 3u])));
  }
}

// ---- Split-K Global Decode Attention (for long contexts on the 8 full layers)
// Part 1: grid (24, rows, parts), width 128 (4 simdgroups/partition).
// partial layout: [((row * 24 + h) * parts + part) * 130] floats: (m, l, o[128]).
// p: start_pos, cache_cap, parts, rel_extent(1024).
kernel void ink_attn_global_part(device const B *q, device const B *r,
                                 device const B *sinks, device const B *rel_proj,
                                 device const B *k_cache,
                                 device const B *v_cache, device float *partial,
                                 PARAM, GROUP, SG, LANE) {
  uint start_pos = p[0], cap = p[1], parts = p[2], rel_ext = p[3];
  uint h = g.x, row = g.y, part = g.z;
  uint kv_h = h / 3u;
  uint q_pos = start_pos + row;
  uint total_k = q_pos + 1u;
  uint per = (total_k + parts - 1u) / parts;
  uint k_lo = part * per;
  uint k_hi = min(total_k, k_lo + per);
  constexpr float scale = 0.08838834764831845f;

  device const B *qp = q + (ulong(row) * 24u + h) * 128u;
  float q0 = float(qp[lane * 4u + 0u]) * scale;
  float q1 = float(qp[lane * 4u + 1u]) * scale;
  float q2 = float(qp[lane * 4u + 2u]) * scale;
  float q3 = float(qp[lane * 4u + 3u]) * scale;

  device const B *rp = r + (ulong(row) * 24u + h) * 16u;
  float r_val = lane < 16u ? float(rp[lane]) : 0.0f;

  float m = (part == 0u && sg == 0u) ? float(sinks[ulong(row) * 24u + h]) : -INFINITY;
  float l = (part == 0u && sg == 0u) ? 1.0f : 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  device const B *kc = k_cache + ulong(kv_h) * cap * 128u;
  device const B *vc = v_cache + ulong(kv_h) * cap * 128u;
  for (uint kp = k_lo + sg; kp < k_hi; kp += 4u) {
    device const B *kk = kc + ulong(kp) * 128u;
    float dot = fma(q0, float(kk[lane * 4u + 0u]),
                    fma(q1, float(kk[lane * 4u + 1u]),
                        fma(q2, float(kk[lane * 4u + 2u]),
                            q3 * float(kk[lane * 4u + 3u]))));
    uint dist = q_pos - kp;
    float rdot = (dist < rel_ext && lane < 16u)
                     ? r_val * float(rel_proj[ulong(lane) * rel_ext + dist])
                     : 0.0f;
    float score = simd_sum(dot) + simd_sum(rdot);
    float m_new = max(m, score);
    float alpha = isfinite(m) ? exp(m - m_new) : 0.0f;
    float beta = exp(score - m_new);
    device const B *vv = vc + ulong(kp) * 128u;
    a0 = fma(beta, float(vv[lane * 4u + 0u]), a0 * alpha);
    a1 = fma(beta, float(vv[lane * 4u + 1u]), a1 * alpha);
    a2 = fma(beta, float(vv[lane * 4u + 2u]), a2 * alpha);
    a3 = fma(beta, float(vv[lane * 4u + 3u]), a3 * alpha);
    l = l * alpha + beta;
    m = m_new;
  }

  threadgroup float sm_m[4], sm_l[4];
  threadgroup float sm_o[4][128];
  if (!lane) {
    sm_m[sg] = m;
    sm_l[sg] = l;
  }
  sm_o[sg][lane * 4u + 0u] = a0;
  sm_o[sg][lane * 4u + 1u] = a1;
  sm_o[sg][lane * 4u + 2u] = a2;
  sm_o[sg][lane * 4u + 3u] = a3;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float gm = sm_m[0];
    for (uint s = 1u; s < 4u; ++s)
      gm = max(gm, sm_m[s]);
    float gl = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
      if (sm_l[s] == 0.0f)
        continue;
      float w = exp(sm_m[s] - gm);
      gl += w * sm_l[s];
      o0 = fma(w, sm_o[s][lane * 4u + 0u], o0);
      o1 = fma(w, sm_o[s][lane * 4u + 1u], o1);
      o2 = fma(w, sm_o[s][lane * 4u + 2u], o2);
      o3 = fma(w, sm_o[s][lane * 4u + 3u], o3);
    }
    device float *dst = partial + (ulong(row * 24u + h) * parts + part) * 130u;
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

// Part 2: reduce partitions + fused sigmoid(gate). Grid: (24, rows, 1), width 128.
// p: parts.
kernel void ink_attn_global_reduce(device const float *partial,
                                   device const B *gate, device B *out, PARAM,
                                   GROUP, LOCAL) {
  uint parts = p[0];
  uint h = g.x, row = g.y;
  device const float *base = partial + ulong(row * 24u + h) * parts * 130u;
  float gm = -INFINITY;
  for (uint pt = 0; pt < parts; ++pt) {
    float pm = base[pt * 130u + 0u];
    float pl = base[pt * 130u + 1u];
    if (pl > 0.0f)
      gm = max(gm, pm);
  }
  float gl = 0.0f, acc = 0.0f;
  for (uint pt = 0; pt < parts; ++pt) {
    float pl = base[pt * 130u + 1u];
    if (pl == 0.0f)
      continue;
    float w = exp(base[pt * 130u + 0u] - gm);
    gl += w * pl;
    acc = fma(w, base[pt * 130u + 2u + tid], acc);
  }
  float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
  ulong idx = (ulong(row) * 24u + h) * 128u + tid;
  out[idx] = B(acc * inv * ink_sigmoid(float(gate[idx])));
}

// ---- FP32 Sigmoid + Bias Top-8 MoE Router ----------------------------------
// Stage 1: logits[row, e] = dot(float(x[row]), float(gate_w[e]))
// p: H(2304), E(128). Grid: (E/4, rows, 1), width 128.
kernel void ink_moe_route_logits(device const B *x, device const B *gate_w,
                                 device float *logits, PARAM, GROUP, SG, LANE) {
  uint H = p[0], E = p[1];
  uint e = g.x * 4u + sg;
  uint row = g.y;
  if (e >= E)
    return;
  device const B *xp = x + ulong(row) * H;
  device const B *wp = gate_w + ulong(e) * H;
  float acc = 0.0f;
  for (uint c = lane * 4u; c < H; c += 128u) {
    float4 xv = float4(*(device const bfloat4 *)(xp + c));
    float4 wv = float4(*(device const bfloat4 *)(wp + c));
    acc = fma(xv.x, wv.x, fma(xv.y, wv.y, fma(xv.z, wv.z, fma(xv.w, wv.w, acc))));
  }
  acc = simd_sum(acc);
  if (!lane)
    logits[ulong(row) * E + e] = acc;
}

// Stage 2: sigmoid(logits) + e_score_correction_bias -> top-8 normalized * route_scale
// Parallel 4-simdgroup simd_max selection (no serial 128-element scan).
// p: E(128), top_k(8), route_scale_bits. Grid: (1, rows, 1), width 128.
kernel void ink_moe_route_topk(device const float *logits,
                               device const float *bias, device uint *topk_ids,
                               device float *topk_weights, PARAM, GROUP, LOCAL,
                               SG, LANE) {
  uint E = p[0], top_k = p[1];
  float rscale = as_type<float>(p[2]);
  uint row = g.y;
  float my_s = tid < E ? ink_sigmoid(logits[ulong(row) * E + tid]) : 0.0f;
  float my_b = tid < E ? (my_s + bias[tid]) : -INFINITY;

  threadgroup float sg_val[4];
  threadgroup uint sg_id[4];
  threadgroup uint chosen[8];
  threadgroup float wts[8];
  threadgroup uint win_e;

  for (uint k = 0; k < top_k; ++k) {
    float sm = simd_max(my_b);
    uint cand = (my_b == sm) ? tid : 0xFFFFFFFFu;
    uint se = simd_min(cand);
    if (!lane) {
      sg_val[sg] = sm;
      sg_id[sg] = se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
      float bv = sg_val[0];
      uint be = sg_id[0];
      for (uint s = 1u; s < 4u; ++s) {
        if (sg_val[s] > bv || (sg_val[s] == bv && sg_id[s] < be)) {
          bv = sg_val[s];
          be = sg_id[s];
        }
      }
      win_e = be;
      chosen[k] = be;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == win_e) {
      wts[k] = my_s;
      my_b = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid < top_k) {
    float sum_w = 0.0f;
    for (uint k = 0; k < top_k; ++k)
      sum_w += wts[k];
    float inv = rscale / (sum_w + 1e-20f);
    topk_ids[ulong(row) * top_k + tid] = chosen[tid];
    topk_weights[ulong(row) * top_k + tid] = wts[tid] * inv;
  }
}

// ---- NVFP4 (g=16, FP4 E2M1 + FP8 E4M3FN scales + F32 weight_scale_2) MoE ---
// Byte-safe loads so safetensors weights map zero-copy at any alignment.
// Gate + Up + Softcapped SwiGLU fused!
// p: H(2304), I(1152), top_k(8). Grid: (I/4, rows * top_k, 1), width 128.
kernel void ink_moe_nvfp4_glu(device const B *x, device const uint *ids,
                              device const uchar *gw, device const uchar *gs,
                              device const float *gs2, device const uchar *uw,
                              device const uchar *us, device const float *us2,
                              device B *mid, PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1], top_k = p[2];
  uint o = g.x * 4u + sg;
  if (o >= I)
    return;
  uint slot = g.y;
  uint row = slot / top_k;
  uint expert = ids[slot];

  uint groups = H >> 4; // 2304 / 16 = 144
  ulong w_row_bytes = ulong(expert) * I * (H >> 1) + ulong(o) * (H >> 1);
  ulong s_row_bytes = ulong(expert) * I * groups + ulong(o) * groups;
  device const B *xp = x + ulong(row) * H;

  float g_acc = 0.0f, u_acc = 0.0f;
  for (uint gr = lane; gr < groups; gr += 32u) {
    uint start = gr << 4;
    float4 x0 = float4(*(device const bfloat4 *)(xp + start));
    float4 x1 = float4(*(device const bfloat4 *)(xp + start + 4u));
    float4 x2 = float4(*(device const bfloat4 *)(xp + start + 8u));
    float4 x3 = float4(*(device const bfloat4 *)(xp + start + 12u));

    ulong wb = w_row_bytes + ulong(gr) * 8u;
    uint gw0 = load_u32_bytes(gw, wb);
    uint gw1 = load_u32_bytes(gw, wb + 4u);
    float gsc = decode_e4m3fn(gs[s_row_bytes + gr]);
    float gd = fma(kFP4Lut[gw0 & 15u], x0.x,
                   fma(kFP4Lut[(gw0 >> 4) & 15u], x0.y,
                       fma(kFP4Lut[(gw0 >> 8) & 15u], x0.z,
                           kFP4Lut[(gw0 >> 12) & 15u] * x0.w)));
    gd = fma(kFP4Lut[(gw0 >> 16) & 15u], x1.x,
             fma(kFP4Lut[(gw0 >> 20) & 15u], x1.y,
                 fma(kFP4Lut[(gw0 >> 24) & 15u], x1.z,
                     fma(kFP4Lut[(gw0 >> 28) & 15u], x1.w, gd))));
    gd = fma(kFP4Lut[gw1 & 15u], x2.x,
             fma(kFP4Lut[(gw1 >> 4) & 15u], x2.y,
                 fma(kFP4Lut[(gw1 >> 8) & 15u], x2.z,
                     fma(kFP4Lut[(gw1 >> 12) & 15u], x2.w, gd))));
    gd = fma(kFP4Lut[(gw1 >> 16) & 15u], x3.x,
             fma(kFP4Lut[(gw1 >> 20) & 15u], x3.y,
                 fma(kFP4Lut[(gw1 >> 24) & 15u], x3.z,
                     fma(kFP4Lut[(gw1 >> 28) & 15u], x3.w, gd))));
    g_acc = fma(gd, gsc, g_acc);

    uint uw0 = load_u32_bytes(uw, wb);
    uint uw1 = load_u32_bytes(uw, wb + 4u);
    float usc = decode_e4m3fn(us[s_row_bytes + gr]);
    float ud = fma(kFP4Lut[uw0 & 15u], x0.x,
                   fma(kFP4Lut[(uw0 >> 4) & 15u], x0.y,
                       fma(kFP4Lut[(uw0 >> 8) & 15u], x0.z,
                           kFP4Lut[(uw0 >> 12) & 15u] * x0.w)));
    ud = fma(kFP4Lut[(uw0 >> 16) & 15u], x1.x,
             fma(kFP4Lut[(uw0 >> 20) & 15u], x1.y,
                 fma(kFP4Lut[(uw0 >> 24) & 15u], x1.z,
                     fma(kFP4Lut[(uw0 >> 28) & 15u], x1.w, ud))));
    ud = fma(kFP4Lut[uw1 & 15u], x2.x,
             fma(kFP4Lut[(uw1 >> 4) & 15u], x2.y,
                 fma(kFP4Lut[(uw1 >> 8) & 15u], x2.z,
                     fma(kFP4Lut[(uw1 >> 12) & 15u], x2.w, ud))));
    ud = fma(kFP4Lut[(uw1 >> 16) & 15u], x3.x,
             fma(kFP4Lut[(uw1 >> 20) & 15u], x3.y,
                 fma(kFP4Lut[(uw1 >> 24) & 15u], x3.z,
                     fma(kFP4Lut[(uw1 >> 28) & 15u], x3.w, ud))));
    u_acc = fma(ud, usc, u_acc);
  }
  g_acc = simd_sum(g_acc) * gs2[expert];
  u_acc = simd_sum(u_acc) * us2[expert];
  if (!lane)
    mid[ulong(slot) * I + o] = B(softcapped_swiglu(g_acc, u_acc));
}

// NVFP4 down projection + FP32 weighted combine over all top_k experts!
// p: H(2304), I(1152), top_k(8). Grid: (H/4, rows, 1), width 128.
kernel void ink_moe_nvfp4_down_combine(device const B *mid,
                                       device const uint *ids,
                                       device const float *weights,
                                       device const uchar *dw,
                                       device const uchar *ds,
                                       device const float *ds2, device B *out,
                                       PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1], top_k = p[2];
  uint o = g.x * 4u + sg;
  if (o >= H)
    return;
  uint row = g.y;
  uint groups = I >> 4; // 1152 / 16 = 72
  float total = 0.0f;

  for (uint k = 0; k < top_k; ++k) {
    uint slot = row * top_k + k;
    uint expert = ids[slot];
    float wt = weights[slot] * ds2[expert];
    ulong w_row_bytes = ulong(expert) * H * (I >> 1) + ulong(o) * (I >> 1);
    ulong s_row_bytes = ulong(expert) * H * groups + ulong(o) * groups;
    device const B *mp = mid + ulong(slot) * I;
    float acc = 0.0f;
    for (uint gr = lane; gr < groups; gr += 32u) {
      uint start = gr << 4;
      float4 m0 = float4(*(device const bfloat4 *)(mp + start));
      float4 m1 = float4(*(device const bfloat4 *)(mp + start + 4u));
      float4 m2 = float4(*(device const bfloat4 *)(mp + start + 8u));
      float4 m3 = float4(*(device const bfloat4 *)(mp + start + 12u));
      ulong wb = w_row_bytes + ulong(gr) * 8u;
      uint w0 = load_u32_bytes(dw, wb);
      uint w1 = load_u32_bytes(dw, wb + 4u);
      float sc = decode_e4m3fn(ds[s_row_bytes + gr]);
      float d = fma(kFP4Lut[w0 & 15u], m0.x,
                    fma(kFP4Lut[(w0 >> 4) & 15u], m0.y,
                        fma(kFP4Lut[(w0 >> 8) & 15u], m0.z,
                            kFP4Lut[(w0 >> 12) & 15u] * m0.w)));
      d = fma(kFP4Lut[(w0 >> 16) & 15u], m1.x,
              fma(kFP4Lut[(w0 >> 20) & 15u], m1.y,
                  fma(kFP4Lut[(w0 >> 24) & 15u], m1.z,
                      fma(kFP4Lut[(w0 >> 28) & 15u], m1.w, d))));
      d = fma(kFP4Lut[w1 & 15u], m2.x,
              fma(kFP4Lut[(w1 >> 4) & 15u], m2.y,
                  fma(kFP4Lut[(w1 >> 8) & 15u], m2.z,
                      fma(kFP4Lut[(w1 >> 12) & 15u], m2.w, d))));
      d = fma(kFP4Lut[(w1 >> 16) & 15u], m3.x,
              fma(kFP4Lut[(w1 >> 20) & 15u], m3.y,
                  fma(kFP4Lut[(w1 >> 24) & 15u], m3.z,
                      fma(kFP4Lut[(w1 >> 28) & 15u], m3.w, d))));
      acc = fma(d, sc, acc);
    }
    total = fma(simd_sum(acc), wt, total);
  }
  if (!lane)
    out[ulong(row) * H + o] = B(total);
}

// ---- MXFP8 (g=32, FP8 E4M3FN weights + UE8M0 scales) MoE (layers 20..23) ---
// p: H(2304), I(1152), top_k(8). Grid: (I/4, rows * top_k, 1), width 128.
kernel void ink_moe_mxfp8_glu(device const B *x, device const uint *ids,
                              device const uchar *gw, device const uchar *gs,
                              device const uchar *uw, device const uchar *us,
                              device B *mid, PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1], top_k = p[2];
  uint o = g.x * 4u + sg;
  if (o >= I)
    return;
  uint slot = g.y;
  uint row = slot / top_k;
  uint expert = ids[slot];

  uint groups = H >> 5; // 2304 / 32 = 72
  ulong w_row_bytes = ulong(expert) * I * H + ulong(o) * H;
  ulong s_row_bytes = ulong(expert) * I * groups + ulong(o) * groups;
  device const B *xp = x + ulong(row) * H;

  float g_acc = 0.0f, u_acc = 0.0f;
  for (uint gr = lane; gr < groups; gr += 32u) {
    uint start = gr << 5;
    ulong wb = w_row_bytes + start;
    float gsc = decode_ue8m0(gs[s_row_bytes + gr]);
    float usc = decode_ue8m0(us[s_row_bytes + gr]);
    float gd = 0.0f, ud = 0.0f;
    for (uint j = 0; j < 32u; j += 4u) {
      float4 xv = float4(*(device const bfloat4 *)(xp + start + j));
      gd = fma(decode_e4m3fn(gw[wb + j + 0u]), xv.x,
               fma(decode_e4m3fn(gw[wb + j + 1u]), xv.y,
                   fma(decode_e4m3fn(gw[wb + j + 2u]), xv.z,
                       fma(decode_e4m3fn(gw[wb + j + 3u]), xv.w, gd))));
      ud = fma(decode_e4m3fn(uw[wb + j + 0u]), xv.x,
               fma(decode_e4m3fn(uw[wb + j + 1u]), xv.y,
                   fma(decode_e4m3fn(uw[wb + j + 2u]), xv.z,
                       fma(decode_e4m3fn(uw[wb + j + 3u]), xv.w, ud))));
    }
    g_acc = fma(gd, gsc, g_acc);
    u_acc = fma(ud, usc, u_acc);
  }
  g_acc = simd_sum(g_acc);
  u_acc = simd_sum(u_acc);
  if (!lane)
    mid[ulong(slot) * I + o] = B(softcapped_swiglu(g_acc, u_acc));
}

// MXFP8 down projection + FP32 weighted combine.
// p: H(2304), I(1152), top_k(8). Grid: (H/4, rows, 1), width 128.
kernel void ink_moe_mxfp8_down_combine(device const B *mid,
                                       device const uint *ids,
                                       device const float *weights,
                                       device const uchar *dw,
                                       device const uchar *ds, device B *out,
                                       PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1], top_k = p[2];
  uint o = g.x * 4u + sg;
  if (o >= H)
    return;
  uint row = g.y;
  uint groups = I >> 5; // 1152 / 32 = 36
  float total = 0.0f;

  for (uint k = 0; k < top_k; ++k) {
    uint slot = row * top_k + k;
    uint expert = ids[slot];
    float wt = weights[slot];
    ulong w_row_bytes = ulong(expert) * H * I + ulong(o) * I;
    ulong s_row_bytes = ulong(expert) * H * groups + ulong(o) * groups;
    device const B *mp = mid + ulong(slot) * I;
    float acc = 0.0f;
    for (uint gr = lane; gr < groups; gr += 32u) {
      uint start = gr << 5;
      ulong wb = w_row_bytes + start;
      float sc = decode_ue8m0(ds[s_row_bytes + gr]);
      float d = 0.0f;
      for (uint j = 0; j < 32u; j += 4u) {
        float4 mv = float4(*(device const bfloat4 *)(mp + start + j));
        d = fma(decode_e4m3fn(dw[wb + j + 0u]), mv.x,
                fma(decode_e4m3fn(dw[wb + j + 1u]), mv.y,
                    fma(decode_e4m3fn(dw[wb + j + 2u]), mv.z,
                        fma(decode_e4m3fn(dw[wb + j + 3u]), mv.w, d))));
      }
      acc = fma(d, sc, acc);
    }
    total = fma(simd_sum(acc), wt, total);
  }
  if (!lane)
    out[ulong(row) * H + o] = B(total);
}

// ---- Grouped Expert Prefill Kernels (NVFP4 & MXFP8 weight reuse!) ----------
// Group all (row, k) assignments by expert id (0..127) so each expert's weights
// are loaded once per 8 tokens instead of once per token!
// Step 1: count & pack assignments per expert + emit compact active_experts[].
// Buffers: (0: topk_ids, 1: offsets[E+1], 2: sorted_slots, 3: active_experts)
// p: total_slots (rows * top_k), E (128), cap_active (0=unused, else <=128).
// Grid: (1, 1, 1), width 128.
kernel void ink_moe_group_sort(device const uint *topk_ids,
                               device uint *offsets, device uint *sorted_slots,
                               device uint *active_experts, PARAM, LOCAL, SG,
                               LANE) {
  uint total = p[0], E = p[1], cap_act = p[2];
  threadgroup uint sm_ids[64];
  threadgroup uint sg_base[4];
  threadgroup uint sg_act[4];
  bool small = total <= 64u;
  if (small) {
    if (tid < total)
      sm_ids[tid] = topk_ids[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint my_cnt = 0u;
  if (tid < E) {
    if (small) {
      for (uint s = 0; s < total; ++s)
        my_cnt += uint(sm_ids[s] == tid);
    } else {
      for (uint s = 0; s < total; ++s)
        my_cnt += uint(topk_ids[s] == tid);
    }
  }
  uint ex = simd_prefix_exclusive_sum(my_cnt);
  uint sg_tot = simd_sum(my_cnt);
  uint is_act = (tid < E && my_cnt > 0u) ? 1u : 0u;
  uint act_ex = simd_prefix_exclusive_sum(is_act);
  uint act_tot = simd_sum(is_act);
  if (!lane) {
    sg_base[sg] = sg_tot;
    sg_act[sg] = act_tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint carry = 0u, act_carry = 0u;
  for (uint s = 0; s < sg; ++s) {
    carry += sg_base[s];
    act_carry += sg_act[s];
  }
  uint my_off = ex + carry;
  if (tid < E)
    offsets[tid] = my_off;
  if (tid == 0u)
    offsets[E] = sg_base[0] + sg_base[1] + sg_base[2] + sg_base[3];
  if (cap_act > 0u) {
    uint total_act = sg_act[0] + sg_act[1] + sg_act[2] + sg_act[3];
    if (is_act)
      active_experts[act_ex + act_carry] = tid;
    if (tid >= total_act && tid < cap_act)
      active_experts[tid] = 0xFFFFFFFFu;
  }
  if (tid < E && my_cnt > 0u) {
    uint cursor = my_off;
    if (small) {
      for (uint s = 0; s < total; ++s)
        if (sm_ids[s] == tid)
          sorted_slots[cursor++] = s;
    } else {
      for (uint s = 0; s < total; ++s)
        if (topk_ids[s] == tid)
          sorted_slots[cursor++] = s;
    }
  }
}

// ---- Grouped NAX Tensor-Core Prefill MoE (NVFP4 & MXFP8) -------------------
// Each TG (width=128 = 4 simdgroups) owns 32 output channels for 1 expert and
// processes 64 tokens per pass (16 tokens/simdgroup) using M5 Max hardware
// matmul2d(16, 32, 16) over 32x32 BF16 dequantized weight tiles in TG memory!
// Stride 36 (+4 padding) eliminates threadgroup bank conflicts.
constant uint INK_W_STRIDE = 36u;

// Grouped NVFP4 gate+up+softcapped-SwiGLU (NAX 16x32x16).
// p: H(2304), I(1152), top_k(8). Grid: (I/32, E=128, 1), width 128.
kernel void ink_moe_nvfp4_glu_grouped(device const B *x,
                                      device const uint *offsets,
                                      device const uint *sorted_slots,
                                      device const uchar *gw,
                                      device const uchar *gs,
                                      device const float *gs2,
                                      device const uchar *uw,
                                      device const uchar *us,
                                      device const float *us2, device B *mid,
                                      PARAM, GROUP, LOCAL, SG, LANE) {
  uint H = p[0], I = p[1], top_k = p[2];
  uint col = g.x * 32u;
  uint expert = g.y;
  uint begin = offsets[expert], end = offsets[expert + 1u];
  if (begin >= end)
    return;

  uint groups = H >> 4;
  ulong exp_w_base = ulong(expert) * I * (H >> 1);
  ulong exp_s_base = ulong(expert) * I * groups;
  float gs2_e = gs2[expert], us2_e = us2[expert];
#ifdef QD_MMA_TILES
  uint2 at = ink_block_coord(lane);
#else
#ifdef QD_MMA_TILES
  uint2 at = ink_block_coord(lane);
#else
  uint2 at = ink_frag_coord(lane);
#endif
#endif

  // Thread mapping for cooperative 32x32 weight tile load:
  // ch = tid >> 2 (0..31), k_off = (tid & 3) * 8 (0, 8, 16, 24).
  uint ch = tid >> 2;
  uint k_off = (tid & 3u) << 3;
  uint out_ch = col + ch;
  ulong w_ch_base = exp_w_base + ulong(out_ch) * (H >> 1);
  ulong s_ch_base = exp_s_base + ulong(out_ch) * groups;

  threadgroup B gw_sh[32u * INK_W_STRIDE];
  threadgroup B uw_sh[32u * INK_W_STRIDE];

  for (uint base_idx = begin; base_idx < end; base_idx += 64u) {
    uint m_base = base_idx + sg * 16u;
    uint r_idx0 = m_base + at.y;
    uint r_idx1 = m_base + at.y + 8u;
    bool v0 = r_idx0 < end;
    bool v1 = r_idx1 < end;
    uint slot0 = v0 ? sorted_slots[r_idx0] : 0u;
    uint slot1 = v1 ? sorted_slots[r_idx1] : 0u;
    uint row0 = v0 ? (slot0 / top_k) : 0u;
    uint row1 = v1 ? (slot1 / top_k) : 0u;
    device const B *xp0 = x + ulong(row0) * H + at.x;
    device const B *xp1 = x + ulong(row1) * H + at.x;
    bool active = m_base < end;
#ifdef QD_MMA_TILES
    bool has1 = m_base + 8u < end;
    simdgroup_float8x8 g0[4], g1[4], u0[4], u1[4];
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c) {
      g0[c] = g1[c] = u0[c] = u1[c] = simdgroup_float8x8(0.0f);
    }
#else
    F8 g0 = F8(0.0f), g1 = F8(0.0f), u0 = F8(0.0f), u1 = F8(0.0f);
#endif

    for (uint k = 0; k < H; k += 32u) {
      uint kk = k + k_off;
      uint gr = kk >> 4;
      ulong wb = w_ch_base + (kk >> 1);
      uint gword = load_u32_bytes(gw, wb);
      float gsc = kE4M3Lut[gs[s_ch_base + gr]];
      uint uword = load_u32_bytes(uw, wb);
      float usc = kE4M3Lut[us[s_ch_base + gr]];
      threadgroup B *gdst = gw_sh + ch * INK_W_STRIDE + k_off;
      threadgroup B *udst = uw_sh + ch * INK_W_STRIDE + k_off;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8u; ++j) {
        gdst[j] = B(kFP4Lut[(gword >> (j * 4u)) & 15u] * gsc);
        udst[j] = B(kFP4Lut[(uword >> (j * 4u)) & 15u] * usc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (active) {
#ifdef QD_MMA_TILES
        ink_mma_k32(xp0, xp1, v0, v1, has1, k, gw_sh, INK_W_STRIDE, at, g0, g1);
        ink_mma_k32(xp0, xp1, v0, v1, has1, k, uw_sh, INK_W_STRIDE, at, u0, u1);
#else
#pragma clang loop unroll(full)
        for (uint s = 0; s < 2u; ++s) {
          uint ks = s * 16u;
          B4 a0 = v0 ? *(device const B4 *)(xp0 + k + ks) : B4(B(0));
          B4 a1 = v1 ? *(device const B4 *)(xp1 + k + ks) : B4(B(0));
          B8 a = B8(a0, a1);

          threadgroup const B *gt0 = gw_sh + at.y * INK_W_STRIDE + ks + at.x;
          threadgroup const B *gt1 = gt0 + 16u * INK_W_STRIDE;
          B8 gb0 = B8(*(threadgroup const B4 *)(gt0),
                      *(threadgroup const B4 *)(gt0 + 8u * INK_W_STRIDE));
          B8 gb1 = B8(*(threadgroup const B4 *)(gt1),
                      *(threadgroup const B4 *)(gt1 + 8u * INK_W_STRIDE));
          ink_mma_16x32x16(g0, g1, a, gb0, gb1);

          threadgroup const B *ut0 = uw_sh + at.y * INK_W_STRIDE + ks + at.x;
          threadgroup const B *ut1 = ut0 + 16u * INK_W_STRIDE;
          B8 ub0 = B8(*(threadgroup const B4 *)(ut0),
                      *(threadgroup const B4 *)(ut0 + 8u * INK_W_STRIDE));
          B8 ub1 = B8(*(threadgroup const B4 *)(ut1),
                      *(threadgroup const B4 *)(ut1 + 8u * INK_W_STRIDE));
          ink_mma_16x32x16(u0, u1, a, ub0, ub1);
        }
#endif
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (v0) {
      device B *dst0 = mid + ulong(slot0) * I + col + at.x;
#ifdef QD_MMA_TILES
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst0[c * 8u] = B(softcapped_swiglu(g0[c].thread_elements()[0] * gs2_e,
                                           u0[c].thread_elements()[0] * us2_e));
        dst0[c * 8u + 1u] = B(softcapped_swiglu(g0[c].thread_elements()[1] * gs2_e,
                                                u0[c].thread_elements()[1] * us2_e));
      }
#else
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst0[c] = B(softcapped_swiglu(g0[c] * gs2_e, u0[c] * us2_e));
        dst0[16u + c] = B(softcapped_swiglu(g1[c] * gs2_e, u1[c] * us2_e));
      }
#endif
    }
    if (v1) {
      device B *dst1 = mid + ulong(slot1) * I + col + at.x;
#ifdef QD_MMA_TILES
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst1[c * 8u] = B(softcapped_swiglu(g1[c].thread_elements()[0] * gs2_e,
                                           u1[c].thread_elements()[0] * us2_e));
        dst1[c * 8u + 1u] = B(softcapped_swiglu(g1[c].thread_elements()[1] * gs2_e,
                                                u1[c].thread_elements()[1] * us2_e));
      }
#else
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst1[c] = B(softcapped_swiglu(g0[4u + c] * gs2_e, u0[4u + c] * us2_e));
        dst1[16u + c] = B(softcapped_swiglu(g1[4u + c] * gs2_e, u1[4u + c] * us2_e));
      }
#endif
    }
  }
}

// Grouped NVFP4 down projection (NAX 16x32x16).
// p: H(2304), I(1152). Grid: (H/32, E=128, 1), width 128.
kernel void ink_moe_nvfp4_down_grouped(device const B *mid,
                                       device const uint *offsets,
                                       device const uint *sorted_slots,
                                       device const uchar *dw,
                                       device const uchar *ds,
                                       device const float *ds2,
                                       device B *slot_out, PARAM, GROUP, LOCAL,
                                       SG, LANE) {
  uint H = p[0], I = p[1];
  uint col = g.x * 32u;
  uint expert = g.y;
  uint begin = offsets[expert], end = offsets[expert + 1u];
  if (begin >= end)
    return;

  uint groups = I >> 4;
  ulong exp_w_base = ulong(expert) * H * (I >> 1);
  ulong exp_s_base = ulong(expert) * H * groups;
  float ds2_e = ds2[expert];
#ifdef QD_MMA_TILES
  uint2 at = ink_block_coord(lane);
#else
#ifdef QD_MMA_TILES
  uint2 at = ink_block_coord(lane);
#else
  uint2 at = ink_frag_coord(lane);
#endif
#endif

  uint ch = tid >> 2;
  uint k_off = (tid & 3u) << 3;
  uint out_ch = col + ch;
  ulong w_ch_base = exp_w_base + ulong(out_ch) * (I >> 1);
  ulong s_ch_base = exp_s_base + ulong(out_ch) * groups;

  threadgroup B w_sh[32u * INK_W_STRIDE];

  for (uint base_idx = begin; base_idx < end; base_idx += 64u) {
    uint m_base = base_idx + sg * 16u;
    uint r_idx0 = m_base + at.y;
    uint r_idx1 = m_base + at.y + 8u;
    bool v0 = r_idx0 < end;
    bool v1 = r_idx1 < end;
    uint slot0 = v0 ? sorted_slots[r_idx0] : 0u;
    uint slot1 = v1 ? sorted_slots[r_idx1] : 0u;
    device const B *mp0 = mid + ulong(slot0) * I + at.x;
    device const B *mp1 = mid + ulong(slot1) * I + at.x;
    bool active = m_base < end;
#ifdef QD_MMA_TILES
    bool has1 = m_base + 8u < end;
    simdgroup_float8x8 c0[4], c1[4];
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c)
      c0[c] = c1[c] = simdgroup_float8x8(0.0f);
#else
    F8 c0 = F8(0.0f), c1 = F8(0.0f);
#endif

    for (uint k = 0; k < I; k += 32u) {
      uint kk = k + k_off;
      uint gr = kk >> 4;
      uint word = load_u32_bytes(dw, w_ch_base + (kk >> 1));
      float sc = kE4M3Lut[ds[s_ch_base + gr]];
      threadgroup B *wdst = w_sh + ch * INK_W_STRIDE + k_off;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8u; ++j)
        wdst[j] = B(kFP4Lut[(word >> (j * 4u)) & 15u] * sc);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (active) {
#ifdef QD_MMA_TILES
        ink_mma_k32(mp0, mp1, v0, v1, has1, k, w_sh, INK_W_STRIDE, at, c0, c1);
#else
#pragma clang loop unroll(full)
        for (uint s = 0; s < 2u; ++s) {
          uint ks = s * 16u;
          B4 a0 = v0 ? *(device const B4 *)(mp0 + k + ks) : B4(B(0));
          B4 a1 = v1 ? *(device const B4 *)(mp1 + k + ks) : B4(B(0));
          B8 a = B8(a0, a1);
          threadgroup const B *wt0 = w_sh + at.y * INK_W_STRIDE + ks + at.x;
          threadgroup const B *wt1 = wt0 + 16u * INK_W_STRIDE;
          B8 b0 = B8(*(threadgroup const B4 *)(wt0),
                     *(threadgroup const B4 *)(wt0 + 8u * INK_W_STRIDE));
          B8 b1 = B8(*(threadgroup const B4 *)(wt1),
                     *(threadgroup const B4 *)(wt1 + 8u * INK_W_STRIDE));
          ink_mma_16x32x16(c0, c1, a, b0, b1);
        }
#endif
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (v0) {
      device B *dst0 = slot_out + ulong(slot0) * H + col + at.x;
#ifdef QD_MMA_TILES
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst0[c * 8u] = B(c0[c].thread_elements()[0] * ds2_e);
        dst0[c * 8u + 1u] = B(c0[c].thread_elements()[1] * ds2_e);
      }
#else
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst0[c] = B(c0[c] * ds2_e);
        dst0[16u + c] = B(c1[c] * ds2_e);
      }
#endif
    }
    if (v1) {
      device B *dst1 = slot_out + ulong(slot1) * H + col + at.x;
#ifdef QD_MMA_TILES
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst1[c * 8u] = B(c1[c].thread_elements()[0] * ds2_e);
        dst1[c * 8u + 1u] = B(c1[c].thread_elements()[1] * ds2_e);
      }
#else
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst1[c] = B(c0[4u + c] * ds2_e);
        dst1[16u + c] = B(c1[4u + c] * ds2_e);
      }
#endif
    }
  }
}

// Grouped MXFP8 gate+up+softcapped-SwiGLU (NAX 16x32x16, layers 20..23).
// On Metal 4.1+ (macOS 27.0+), multiply half-staged inputs directly against
// raw metal_fp8_e4m3_format weights without kE4M3Lut or BF16 weight staging.
// p: H(2304), I(1152), top_k(8). Grid: (I/32, E=128, 1), width 128.
kernel void ink_moe_mxfp8_glu_grouped(device const B *x,
                                      device const uint *offsets,
                                      device const uint *sorted_slots,
                                      device const uchar *gw,
                                      device const uchar *gs,
                                      device const uchar *uw,
                                      device const uchar *us, device B *mid,
                                      PARAM, GROUP, LOCAL, SG, LANE) {
  uint H = p[0], I = p[1], top_k = p[2];
  uint col = g.x * 32u;
  uint expert = g.y;
  uint begin = offsets[expert], end = offsets[expert + 1u];
  if (begin >= end)
    return;

  uint groups = H >> 5;
  ulong exp_w_base = ulong(expert) * I * H;
  ulong exp_s_base = ulong(expert) * I * groups;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 410 && !defined(QD_PORTABLE_TILES)
  (void)sg;
  (void)lane;
  threadgroup half x_sh[64u * 32u];
  using t_a = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;
  using t_b = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline>;
  t_a ta(x_sh, extents<int, 32, 64>());
  t_b gw_t(const_cast<device uchar *>(gw + exp_w_base + ulong(col) * H),
           dextents<int, 2>(int(H), 32));
  t_b uw_t(const_cast<device uchar *>(uw + exp_w_base + ulong(col) * H),
           dextents<int, 2>(int(H), 32));
  constexpr auto spec = matmul2d_descriptor(
      64, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<t_a, t_b, float>();
  constexpr uint CAP = 16u; // 64*32 / 128 threads = 16 elements per thread
  float g_tot[CAP], u_tot[CAP];
  ushort2 xy[CAP];
#pragma clang loop unroll(full)
  for (uint i = 0; i < CAP; ++i) {
    auto c = acc.get_multidimensional_index(i);
    xy[i] = ushort2(c[0], c[1]);
  }
  for (uint base_idx = begin; base_idx < end; base_idx += 64u) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < CAP; ++i)
      g_tot[i] = u_tot[i] = 0.0f;
    for (uint k = 0; k < H; k += 32u) {
      uint gr = k >> 5;
      // 128 threads load 64 rows x 32 inputs (16 half elements per thread = 2 rows x 8 cols? 4 threads/row x 8 cols = 32 rows/pass x 2 passes).
#pragma clang loop unroll(full)
      for (uint pass = 0; pass < 2u; ++pass) {
        uint r_off = pass * 32u + (tid >> 2);
        uint c_off = (tid & 3u) << 3;
        uint r_idx = base_idx + r_off;
        threadgroup half *dst = x_sh + r_off * 32u + c_off;
        if (r_idx < end) {
          uint row = sorted_slots[r_idx] / top_k;
          B4 v0 = *(device const B4 *)(x + ulong(row) * H + k + c_off);
          B4 v1 = *(device const B4 *)(x + ulong(row) * H + k + c_off + 4u);
          *(threadgroup half4 *)(dst) = half4(float4(v0));
          *(threadgroup half4 *)(dst + 4u) = half4(float4(v1));
        } else {
          *(threadgroup half4 *)(dst) = half4(0.0h);
          *(threadgroup half4 *)(dst + 4u) = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto g_sl = gw_t.slice(int(k), 0);
      op.run(ta, g_sl, acc);
#pragma clang loop unroll(full)
      for (uint i = 0; i < CAP; ++i) {
        float gsc = decode_ue8m0(gs[exp_s_base + ulong(col + xy[i].x) * groups + gr]);
        g_tot[i] = fma(acc[i], gsc, g_tot[i]);
      }
      auto u_sl = uw_t.slice(int(k), 0);
      op.run(ta, u_sl, acc);
#pragma clang loop unroll(full)
      for (uint i = 0; i < CAP; ++i) {
        float usc = decode_ue8m0(us[exp_s_base + ulong(col + xy[i].x) * groups + gr]);
        u_tot[i] = fma(acc[i], usc, u_tot[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < CAP; ++i) {
      uint r_idx = base_idx + xy[i].y;
      if (r_idx < end) {
        uint slot = sorted_slots[r_idx];
        mid[ulong(slot) * I + col + xy[i].x] = B(softcapped_swiglu(g_tot[i], u_tot[i]));
      }
    }
  }
#else
  uint2 at = ink_frag_coord(lane);
#endif

  uint ch = tid >> 2;
  uint k_off = (tid & 3u) << 3;
  uint out_ch = col + ch;
  ulong w_ch_base = exp_w_base + ulong(out_ch) * H;
  ulong s_ch_base = exp_s_base + ulong(out_ch) * groups;

  threadgroup B gw_sh[32u * INK_W_STRIDE];
  threadgroup B uw_sh[32u * INK_W_STRIDE];

  for (uint base_idx = begin; base_idx < end; base_idx += 64u) {
    uint m_base = base_idx + sg * 16u;
    uint r_idx0 = m_base + at.y;
    uint r_idx1 = m_base + at.y + 8u;
    bool v0 = r_idx0 < end;
    bool v1 = r_idx1 < end;
    uint slot0 = v0 ? sorted_slots[r_idx0] : 0u;
    uint slot1 = v1 ? sorted_slots[r_idx1] : 0u;
    uint row0 = v0 ? (slot0 / top_k) : 0u;
    uint row1 = v1 ? (slot1 / top_k) : 0u;
    device const B *xp0 = x + ulong(row0) * H + at.x;
    device const B *xp1 = x + ulong(row1) * H + at.x;
    bool active = m_base < end;
#ifdef QD_MMA_TILES
    bool has1 = m_base + 8u < end;
    simdgroup_float8x8 g0[4], g1[4], u0[4], u1[4];
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c)
      g0[c] = g1[c] = u0[c] = u1[c] = simdgroup_float8x8(0.0f);
#else
    F8 g0 = F8(0.0f), g1 = F8(0.0f), u0 = F8(0.0f), u1 = F8(0.0f);
#endif

    for (uint k = 0; k < H; k += 32u) {
      uint gr = k >> 5;
      ulong wb = w_ch_base + k + k_off;
      uint gw0 = load_u32_bytes(gw, wb), gw1 = load_u32_bytes(gw, wb + 4u);
      float gsc = decode_ue8m0(gs[s_ch_base + gr]);
      uint uw0 = load_u32_bytes(uw, wb), uw1 = load_u32_bytes(uw, wb + 4u);
      float usc = decode_ue8m0(us[s_ch_base + gr]);
      threadgroup B *gdst = gw_sh + ch * INK_W_STRIDE + k_off;
      threadgroup B *udst = uw_sh + ch * INK_W_STRIDE + k_off;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j) {
        gdst[j] = B(kE4M3Lut[(gw0 >> (j * 8u)) & 255u] * gsc);
        gdst[4u + j] = B(kE4M3Lut[(gw1 >> (j * 8u)) & 255u] * gsc);
        udst[j] = B(kE4M3Lut[(uw0 >> (j * 8u)) & 255u] * usc);
        udst[4u + j] = B(kE4M3Lut[(uw1 >> (j * 8u)) & 255u] * usc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (active) {
#ifdef QD_MMA_TILES
        ink_mma_k32(xp0, xp1, v0, v1, has1, k, gw_sh, INK_W_STRIDE, at, g0, g1);
        ink_mma_k32(xp0, xp1, v0, v1, has1, k, uw_sh, INK_W_STRIDE, at, u0, u1);
#else
#pragma clang loop unroll(full)
        for (uint s = 0; s < 2u; ++s) {
          uint ks = s * 16u;
          B4 a0 = v0 ? *(device const B4 *)(xp0 + k + ks) : B4(B(0));
          B4 a1 = v1 ? *(device const B4 *)(xp1 + k + ks) : B4(B(0));
          B8 a = B8(a0, a1);

          threadgroup const B *gt0 = gw_sh + at.y * INK_W_STRIDE + ks + at.x;
          threadgroup const B *gt1 = gt0 + 16u * INK_W_STRIDE;
          B8 gb0 = B8(*(threadgroup const B4 *)(gt0),
                      *(threadgroup const B4 *)(gt0 + 8u * INK_W_STRIDE));
          B8 gb1 = B8(*(threadgroup const B4 *)(gt1),
                      *(threadgroup const B4 *)(gt1 + 8u * INK_W_STRIDE));
          ink_mma_16x32x16(g0, g1, a, gb0, gb1);

          threadgroup const B *ut0 = uw_sh + at.y * INK_W_STRIDE + ks + at.x;
          threadgroup const B *ut1 = ut0 + 16u * INK_W_STRIDE;
          B8 ub0 = B8(*(threadgroup const B4 *)(ut0),
                      *(threadgroup const B4 *)(ut0 + 8u * INK_W_STRIDE));
          B8 ub1 = B8(*(threadgroup const B4 *)(ut1),
                      *(threadgroup const B4 *)(ut1 + 8u * INK_W_STRIDE));
          ink_mma_16x32x16(u0, u1, a, ub0, ub1);
        }
#endif
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (v0) {
      device B *dst0 = mid + ulong(slot0) * I + col + at.x;
#ifdef QD_MMA_TILES
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst0[c * 8u] = B(softcapped_swiglu(g0[c].thread_elements()[0],
                                           u0[c].thread_elements()[0]));
        dst0[c * 8u + 1u] = B(softcapped_swiglu(g0[c].thread_elements()[1],
                                                u0[c].thread_elements()[1]));
      }
#else
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst0[c] = B(softcapped_swiglu(g0[c], u0[c]));
        dst0[16u + c] = B(softcapped_swiglu(g1[c], u1[c]));
      }
#endif
    }
    if (v1) {
      device B *dst1 = mid + ulong(slot1) * I + col + at.x;
#ifdef QD_MMA_TILES
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst1[c * 8u] = B(softcapped_swiglu(g1[c].thread_elements()[0],
                                           u1[c].thread_elements()[0]));
        dst1[c * 8u + 1u] = B(softcapped_swiglu(g1[c].thread_elements()[1],
                                                u1[c].thread_elements()[1]));
      }
#else
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst1[c] = B(softcapped_swiglu(g0[4u + c], u0[4u + c]));
        dst1[16u + c] = B(softcapped_swiglu(g1[4u + c], u1[4u + c]));
      }
#endif
    }
  }
#endif
}

// Grouped MXFP8 down projection (NAX 16x32x16).
// On Metal 4.1+ (macOS 27.0+), uses native FP8 E4M3 matmul2d.
// p: H(2304), I(1152). Grid: (H/32, E=128, 1), width 128.
kernel void ink_moe_mxfp8_down_grouped(device const B *mid,
                                       device const uint *offsets,
                                       device const uint *sorted_slots,
                                       device const uchar *dw,
                                       device const uchar *ds,
                                       device B *slot_out, PARAM, GROUP, LOCAL,
                                       SG, LANE) {
  uint H = p[0], I = p[1];
  uint col = g.x * 32u;
  uint expert = g.y;
  uint begin = offsets[expert], end = offsets[expert + 1u];
  if (begin >= end)
    return;

  uint groups = I >> 5;
  ulong exp_w_base = ulong(expert) * H * I;
  ulong exp_s_base = ulong(expert) * H * groups;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 410 && !defined(QD_PORTABLE_TILES)
  (void)sg;
  (void)lane;
  threadgroup half x_sh[64u * 32u];
  using t_a = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>;
  using t_b = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline>;
  t_a ta(x_sh, extents<int, 32, 64>());
  t_b dw_t(const_cast<device uchar *>(dw + exp_w_base + ulong(col) * I),
           dextents<int, 2>(int(I), 32));
  constexpr auto spec = matmul2d_descriptor(
      64, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<t_a, t_b, float>();
  constexpr uint CAP = 16u;
  float tot[CAP];
  ushort2 xy[CAP];
#pragma clang loop unroll(full)
  for (uint i = 0; i < CAP; ++i) {
    auto c = acc.get_multidimensional_index(i);
    xy[i] = ushort2(c[0], c[1]);
  }
  for (uint base_idx = begin; base_idx < end; base_idx += 64u) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < CAP; ++i)
      tot[i] = 0.0f;
    for (uint k = 0; k < I; k += 32u) {
      uint gr = k >> 5;
#pragma clang loop unroll(full)
      for (uint pass = 0; pass < 2u; ++pass) {
        uint r_off = pass * 32u + (tid >> 2);
        uint c_off = (tid & 3u) << 3;
        uint r_idx = base_idx + r_off;
        threadgroup half *dst = x_sh + r_off * 32u + c_off;
        if (r_idx < end) {
          uint slot = sorted_slots[r_idx];
          B4 v0 = *(device const B4 *)(mid + ulong(slot) * I + k + c_off);
          B4 v1 = *(device const B4 *)(mid + ulong(slot) * I + k + c_off + 4u);
          *(threadgroup half4 *)(dst) = half4(float4(v0));
          *(threadgroup half4 *)(dst + 4u) = half4(float4(v1));
        } else {
          *(threadgroup half4 *)(dst) = half4(0.0h);
          *(threadgroup half4 *)(dst + 4u) = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto d_sl = dw_t.slice(int(k), 0);
      op.run(ta, d_sl, acc);
#pragma clang loop unroll(full)
      for (uint i = 0; i < CAP; ++i) {
        float sc = decode_ue8m0(ds[exp_s_base + ulong(col + xy[i].x) * groups + gr]);
        tot[i] = fma(acc[i], sc, tot[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < CAP; ++i) {
      uint r_idx = base_idx + xy[i].y;
      if (r_idx < end) {
        uint slot = sorted_slots[r_idx];
        slot_out[ulong(slot) * H + col + xy[i].x] = B(tot[i]);
      }
    }
  }
#else
  uint2 at = ink_frag_coord(lane);
#endif

  uint ch = tid >> 2;
  uint k_off = (tid & 3u) << 3;
  uint out_ch = col + ch;
  ulong w_ch_base = exp_w_base + ulong(out_ch) * I;
  ulong s_ch_base = exp_s_base + ulong(out_ch) * groups;

  threadgroup B w_sh[32u * INK_W_STRIDE];

  for (uint base_idx = begin; base_idx < end; base_idx += 64u) {
    uint m_base = base_idx + sg * 16u;
    uint r_idx0 = m_base + at.y;
    uint r_idx1 = m_base + at.y + 8u;
    bool v0 = r_idx0 < end;
    bool v1 = r_idx1 < end;
    uint slot0 = v0 ? sorted_slots[r_idx0] : 0u;
    uint slot1 = v1 ? sorted_slots[r_idx1] : 0u;
    device const B *mp0 = mid + ulong(slot0) * I + at.x;
    device const B *mp1 = mid + ulong(slot1) * I + at.x;
    bool active = m_base < end;
#ifdef QD_MMA_TILES
    bool has1 = m_base + 8u < end;
    simdgroup_float8x8 c0[4], c1[4];
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c)
      c0[c] = c1[c] = simdgroup_float8x8(0.0f);
#else
    F8 c0 = F8(0.0f), c1 = F8(0.0f);
#endif

    for (uint k = 0; k < I; k += 32u) {
      uint gr = k >> 5;
      ulong wb = w_ch_base + k + k_off;
      uint w0 = load_u32_bytes(dw, wb), w1 = load_u32_bytes(dw, wb + 4u);
      float sc = decode_ue8m0(ds[s_ch_base + gr]);
      threadgroup B *wdst = w_sh + ch * INK_W_STRIDE + k_off;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j) {
        wdst[j] = B(kE4M3Lut[(w0 >> (j * 8u)) & 255u] * sc);
        wdst[4u + j] = B(kE4M3Lut[(w1 >> (j * 8u)) & 255u] * sc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (active) {
#ifdef QD_MMA_TILES
        ink_mma_k32(mp0, mp1, v0, v1, has1, k, w_sh, INK_W_STRIDE, at, c0, c1);
#else
#pragma clang loop unroll(full)
        for (uint s = 0; s < 2u; ++s) {
          uint ks = s * 16u;
          B4 a0 = v0 ? *(device const B4 *)(mp0 + k + ks) : B4(B(0));
          B4 a1 = v1 ? *(device const B4 *)(mp1 + k + ks) : B4(B(0));
          B8 a = B8(a0, a1);
          threadgroup const B *wt0 = w_sh + at.y * INK_W_STRIDE + ks + at.x;
          threadgroup const B *wt1 = wt0 + 16u * INK_W_STRIDE;
          B8 b0 = B8(*(threadgroup const B4 *)(wt0),
                     *(threadgroup const B4 *)(wt0 + 8u * INK_W_STRIDE));
          B8 b1 = B8(*(threadgroup const B4 *)(wt1),
                     *(threadgroup const B4 *)(wt1 + 8u * INK_W_STRIDE));
          ink_mma_16x32x16(c0, c1, a, b0, b1);
        }
#endif
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (v0) {
      device B *dst0 = slot_out + ulong(slot0) * H + col + at.x;
#ifdef QD_MMA_TILES
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst0[c * 8u] = B(c0[c].thread_elements()[0]);
        dst0[c * 8u + 1u] = B(c0[c].thread_elements()[1]);
      }
#else
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst0[c] = B(c0[c]);
        dst0[16u + c] = B(c1[c]);
      }
#endif
    }
    if (v1) {
      device B *dst1 = slot_out + ulong(slot1) * H + col + at.x;
#ifdef QD_MMA_TILES
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst1[c * 8u] = B(c1[c].thread_elements()[0]);
        dst1[c * 8u + 1u] = B(c1[c].thread_elements()[1]);
      }
#else
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst1[c] = B(c0[4u + c]);
        dst1[16u + c] = B(c1[4u + c]);
      }
#endif
    }
  }
#endif
}

// Combine per-slot grouped expert outputs into out[row, H] in FP32 (vectorized B4).
// p: H(2304, %4==0), rows, top_k(8). Grid: ((rows*(H/4)+255)/256, 1, 1), width 256.
kernel void ink_moe_combine_slots(device const B *slot_out,
                                  device const float *weights, device B *out,
                                  PARAM, GLOBAL) {
  uint H4 = p[0] >> 2, rows = p[1], top_k = p[2];
  uint total = rows * H4;
  if (i >= total)
    return;
  uint row = i / H4;
  uint c4 = i - row * H4;
  device const B4 *s4 = (device const B4 *)slot_out;
  float4 sum = float4(0.0f);
  for (uint k = 0; k < top_k; ++k) {
    uint slot = row * top_k + k;
    sum = fma(float4(s4[ulong(slot) * H4 + c4]), float4(weights[slot]), sum);
  }
  ((device B4 *)out)[i] = B4(sum);
}

// Fused MoE slot combine + post-MLP static k=4 sconv + FP32 residual add -> BF16.
// Bit-exact with ink_moe_combine_slots + ink_sconv_static(flags = 1|4|cap_snap),
// eliminating 48 dispatches, 48 GPU barriers, and moe_out DRAM round-trips per token.
// p: H, rows, top_k, flags(bit3=capture_snap). Grid: ((H+255)/256, 1, 1), width 256.
kernel void ink_moe_combine_sconv(device const B *slot_out,
                                  device const float *weights,
                                  device const B *sconv_w, device float *state,
                                  device B *out, device const float *residual,
                                  device float *snap, PARAM, GLOBAL) {
  uint H = p[0], rows = p[1], top_k = p[2];
  bool cap_snap = (p[3] & 8u) != 0u;
  if (i >= H)
    return;
  float w0 = float(sconv_w[i * 4u + 0u]);
  float w1 = float(sconv_w[i * 4u + 1u]);
  float w2 = float(sconv_w[i * 4u + 2u]);
  float w3 = float(sconv_w[i * 4u + 3u]);
  float s0 = state[0u * H + i];
  float s1 = state[1u * H + i];
  float s2 = state[2u * H + i];
  constexpr float inv_sqrt5 = 0.4472135954999579f;

  for (uint r = 0; r < rows; ++r) {
    float sum = 0.0f;
    for (uint k = 0; k < top_k; ++k) {
      uint slot = r * top_k + k;
      sum = fma(float(slot_out[ulong(slot) * H + i]), weights[slot], sum);
    }
    float xf = float(B(sum));
    float c = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * xf)));
    float y = float(B((c + xf) * inv_sqrt5)) + residual[ulong(r) * H + i];
    out[ulong(r) * H + i] = B(y);
    s0 = s1;
    s1 = s2;
    s2 = xf;
    if (cap_snap) {
      ulong sb = ulong(r) * 3u * H + i;
      snap[sb + 0u * H] = s0;
      snap[sb + 1u * H] = s1;
      snap[sb + 2u * H] = s2;
    }
  }
  state[0u * H + i] = s0;
  state[1u * H + i] = s1;
  state[2u * H + i] = s2;
}
