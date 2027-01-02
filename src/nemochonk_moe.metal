// NemoChonk latent MoE on Metal (docs/nemochonk.md#latent-moe-on-metal-srcnemochonk_moe).
// Kernels for one MoE block: the residual-stream readers, the sigmoid router,
// the routed experts in the latent space and their combine. The latent
// projections and the shared expert use the common affine and GGUF kernels;
// see src/nemochonk_moe.c.
//
// Routed experts: one code buffer per layer holding every expert's up
// [hidden, latent] then down [latent, hidden] codes, each row one LSB-first
// bit stream in little-endian uint32 words (2, 3 or 4 bits); one BF16 buffer
// holding, per expert and matrix, scales [rows, cols / 128] then biases; and a
// table of NCM_RECORD words per expert: bits, up code word, up scale index,
// down code word, down scale index. A weight is fma(code, scale, bias).
//
// The *_mxfp4 kernels read the experts of oQ4e files instead: one tensor per
// layer and matrix, codes [experts, rows, cols / 8] of eight E2M1 values a word
// and one exponent byte per 32 columns. A weight is value * 2^(byte - 127),
// exact in BF16.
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

#include "step_products.h"
typedef vec<B, 8> B8;
typedef vec<float, 8> F8;
#ifdef QD_MMA_TILES
#include <metal_simdgroup_matrix>

static inline uint2 ncm_block_coord(uint lane) {
  return uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
               ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
}
#endif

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

// E2M1 values by code, and the scale of an exponent byte. Byte 0 stands for
// 2^-127, which the GPU flushes to zero. Weights that small do not matter.
constant float NCM_E2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
static inline float ncm_exponent(uchar b) { return as_type<float>(uint(b) << 23); }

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

// The same product for a BF16 W [E, K]. p: K (% 256), E (% 8), rows. Same grid.
kernel void ncm_router_logits_bf16(device const B *x, device const B *w,
                                   device float *out, NCM_P, NCM_GROUP, NCM_SG,
                                   NCM_LANE) {
  uint K = p[0], E = p[1], M = p[2];
  uint e0 = g.x * 8u + sg * 2u, row0 = g.y * 8u;
  uint rows = min(8u, M - row0);
  float4 acc[2][8];
  for (uint j = 0; j < 2; ++j)
    for (uint r = 0; r < 8; ++r)
      acc[j][r] = 0.0f;
  for (uint k = lane * 8u; k < K; k += 256u) {
    float4 lo[2], hi[2];
    for (uint j = 0; j < 2; ++j) {
      device const B *wr = w + ulong(e0 + j) * K + k;
      lo[j] = float4(*(device const B4 *)wr);
      hi[j] = float4(*(device const B4 *)(wr + 4));
    }
    for (uint r = 0; r < rows; ++r) {
      device const B *xr = x + ulong(row0 + r) * K + k;
      float4 x0 = float4(*(device const B4 *)xr);
      float4 x1 = float4(*(device const B4 *)(xr + 4));
      for (uint j = 0; j < 2; ++j)
        acc[j][r] = fma(hi[j], x1, fma(lo[j], x0, acc[j][r]));
    }
  }
  for (uint r = 0; r < rows; ++r)
    for (uint j = 0; j < 2; ++j) {
      float4 v = acc[j][r];
      float sum = simd_sum((v.x + v.y) + (v.z + v.w));
      if (!lane)
        out[ulong(row0 + r) * E + e0 + j] = sum;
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

// The same two for MXFP4 experts. Each thread takes runs of 32 codes, four
// words under one exponent.
static inline float ncm_mxfp4_run(device const uint *w, float scale, float4 x0,
                                  float4 x1, float4 x2, float4 x3, float4 x4,
                                  float4 x5, float4 x6, float4 x7) {
#define NCM_Q4(word, s)                                                        \
  float4(NCM_E2M1[(word >> (s)) & 15u], NCM_E2M1[(word >> ((s) + 4)) & 15u],   \
         NCM_E2M1[(word >> ((s) + 8)) & 15u], NCM_E2M1[(word >> ((s) + 12)) & 15u])
  uint a = w[0], b = w[1], c = w[2], d = w[3];
  float4 v = NCM_Q4(a, 0) * x0;
  v = fma(NCM_Q4(a, 16), x1, v);
  v = fma(NCM_Q4(b, 0), x2, v);
  v = fma(NCM_Q4(b, 16), x3, v);
  v = fma(NCM_Q4(c, 0), x4, v);
  v = fma(NCM_Q4(c, 16), x5, v);
  v = fma(NCM_Q4(d, 0), x6, v);
  v = fma(NCM_Q4(d, 16), x7, v);
#undef NCM_Q4
  return scale * ((v.x + v.y) + (v.z + v.w));
}

kernel void ncm_expert_up_mxfp4(device const B *x, device const uint *ids,
                                device const uint *codes, device const uchar *scales,
                                device float *mid, NCM_P, NCM_GROUP, NCM_SG,
                                NCM_LANE) {
  uint K = p[0], L = p[2], H = p[3];
  float clamp_c = as_type<float>(p[1]);
  uint slot = g.y, o = g.x * 16u + sg * 4u + lane / 8u, part = lane % 8u;
  ulong row = (ulong(ids[slot]) * H + o) * (L / 32u);
  device const uint *w = codes + row * 4u;
  device const uchar *s = scales + row;
  device const B4 *xr = (device const B4 *)(x + ulong(slot / K) * L);
  float acc = 0.0f;
  for (uint c = part; c < L / 32u; c += 8u) {
    device const B4 *v = xr + c * 8u;
    acc += ncm_mxfp4_run(w + c * 4u, ncm_exponent(s[c]), float4(v[0]), float4(v[1]),
                         float4(v[2]), float4(v[3]), float4(v[4]), float4(v[5]),
                         float4(v[6]), float4(v[7]));
  }
  acc += simd_shuffle_xor(acc, 1);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 4);
  if (!part)
    mid[ulong(slot) * H + o] = ncm_clamped_relu2(acc, clamp_c);
}

kernel void ncm_expert_down_mxfp4(device const float *mid, device const uint *ids,
                                  device const uint *codes, device const uchar *scales,
                                  device float *y, NCM_P, NCM_GROUP, NCM_SG,
                                  NCM_LANE) {
  uint L = p[0], H = p[1];
  uint slot = g.y, o = g.x * 4u + sg;
  ulong row = (ulong(ids[slot]) * L + o) * (H / 32u);
  device const uint *w = codes + row * 4u;
  device const uchar *s = scales + row;
  device const float4 *m = (device const float4 *)(mid + ulong(slot) * H);
  float acc = 0.0f;
  for (uint c = lane; c < H / 32u; c += 32u) {
    device const float4 *v = m + c * 8u;
    acc += ncm_mxfp4_run(w + c * 4u, ncm_exponent(s[c]), v[0], v[1], v[2], v[3], v[4],
                         v[5], v[6], v[7]);
  }
  acc = simd_sum(acc);
  if (!lane)
    y[ulong(slot) * L + o] = acc;
}

// ---- Biased MXFP4 SwiGLU experts (src/expert_layer.c) -----------------------
// Keep projection and bias rounding separate, as in a quantized linear layer.
static inline B expert_bias(float dot, B bias) {
  return B(float(B(dot)) + float(bias));
}

static inline B expert_clamped_glu(B gate, B up) {
  float g = min(float(gate), 7.0f), u = clamp(float(up), -7.0f, 7.0f);
  return B((u + 1.0f) * (g * ncm_sigmoid(1.702f * g)));
}

// One SIMD group shares the input of two projections, one lane per group
// of 32 channels. Width 2880 has 90 groups, so the last pass uses 26 lanes.
static inline float2 expert_mxfp4_pair(device const B *x, uint k, uint lane,
                                       device const uint *w0, device const uchar *s0, ulong row0,
                                       device const uint *w1, device const uchar *s1, ulong row1) {
  uint groups = k / 32u;
  float2 acc = 0.0f;
  for (uint c = lane; c < groups; c += 32u) {
    device const B4 *v = (device const B4 *)(x + c * 32u);
    ulong a = row0 * groups + c, b = row1 * groups + c;
    acc.x += ncm_mxfp4_run(w0 + a * 4u, ncm_exponent(s0[a]), float4(v[0]), float4(v[1]),
                            float4(v[2]), float4(v[3]), float4(v[4]), float4(v[5]),
                            float4(v[6]), float4(v[7]));
    acc.y += ncm_mxfp4_run(w1 + b * 4u, ncm_exponent(s1[b]), float4(v[0]), float4(v[1]),
                            float4(v[2]), float4(v[3]), float4(v[4]), float4(v[5]),
                            float4(v[6]), float4(v[7]));
  }
  return simd_sum(acc);
}

// One row or a verify block. Same grids and parameters as expert_layer.metal.
kernel void expert_glu_mxfp4(device const B *x, device const float *squares, device const uint *ids,
                             device const uint *gw, device const uchar *gs, device const B *gb,
                             device const uint *uw, device const uchar *us, device const B *ub,
                             device B *mid, NCM_P, NCM_GROUP, NCM_SG, NCM_LANE) {
  uint H = p[0], F = p[1], row = g.y / p[2], n = g.x * 4u + sg;
  ulong at = ulong(ids[g.y]) * F + n;
  float inv = step_inverse(squares, row, H, as_type<float>(p[4]), lane);
  float2 v = expert_mxfp4_pair(x + ulong(row) * H, H, lane, gw, gs, at, uw, us, at) * inv;
  if (!lane)
    mid[ulong(g.y) * F + n] = expert_clamped_glu(expert_bias(v.x, gb[at]), expert_bias(v.y, ub[at]));
}

kernel void expert_down_mxfp4(device const B *mid, device const uint *ids, device const float *weights,
                              device const uint *w, device const uchar *scales, device const B *bias,
                              device B *x, NCM_P, NCM_GROUP, NCM_SG, NCM_LANE) {
  uint F = p[0], H = p[1], K = p[2], n = (g.x * 4u + sg) * 2u;
  float sum = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint slot = g.y * K + k;
    ulong at = ulong(ids[slot]) * H + n;
    float2 v = expert_mxfp4_pair(mid + ulong(slot) * F, F, lane, w, scales, at, w, scales, at + 1);
    // Apply the bias once per selected expert, before its routing weight.
    if (lane < 2u)
      sum += float(B(float(expert_bias(v[lane], bias[at + lane])) * weights[slot]));
  }
  if (lane < 2u) {
    ulong at = ulong(g.y) * H + n + lane;
    x[at] = B(float(x[at]) + float(B(sum)));
  }
}

// GGUF stores a whole [experts, outputs, inputs] tensor in one format.
// The type is uniform across the dispatch but can differ between up and down.
static inline Packed16 ncm_slice(device const uchar *codes, uint index, uint type) {
  switch (type) {
#define X(TYPE, NAME) case TYPE: return ggml_slice<TYPE>(codes, index);
    QD_GGML_TYPES(X)
#undef X
  default: return {}; // checked by ncm_emit_halves
  }
}

// The SSD pool can exceed the 32-bit index range of a resident tensor.
// Shift the byte base to the slot before indexing the rows within it.
static inline device const uchar *ncm_ggml_base(device const uchar *codes, uint stride,
                                                thread uint &expert) {
  if (stride) {
    codes += ulong(expert) * stride;
    expert = 0;
  }
  return codes;
}

// As for MXFP4, eight lanes share an up row and a full SIMD group a down
// row. The caller bounds the whole tensor's index in 32 bits.
template <uint LANES, typename V>
static inline float ncm_ggml_dot(device const V *x, device const uchar *codes,
                                 uint row, uint k, uint type, uint lane) {
  float acc = 0;
  for (uint i = lane * 16u; i < k; i += LANES * 16u) {
    Packed16 w = ncm_slice(codes, row * k + i, type);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j)
      acc += dot(float4(x[i / 4 + j]), fma(w.four(j), float4(w.scale), float4(w.bias)));
  }
  if constexpr (LANES == 32)
    return simd_sum(acc);
#pragma clang loop unroll(full)
  for (uint mask = 1; mask < LANES; mask *= 2)
    acc += simd_shuffle_xor(acc, mask);
  return acc;
}

kernel void ncm_expert_up_ggml(device const B *x, device const uint *ids,
                               device const uchar *codes, device float *mid,
                               NCM_P, NCM_GROUP, NCM_SG, NCM_LANE) {
  uint K = p[0], L = p[2], H = p[3];
  uint slot = g.y, o = g.x * 16u + sg * 4u + lane / 8u, part = lane % 8u;
  device const B4 *v = (device const B4 *)(x + ulong(slot / K) * L);
  uint expert = ids[slot];
  codes = ncm_ggml_base(codes, p[5], expert);
  float acc = ncm_ggml_dot<8>(v, codes, expert * H + o, L, p[4], part);
  if (!part)
    mid[ulong(slot) * H + o] = ncm_clamped_relu2(acc, as_type<float>(p[1]));
}

kernel void ncm_expert_down_ggml(device const float *mid, device const uint *ids,
                                 device const uchar *codes, device float *y,
                                 NCM_P, NCM_GROUP, NCM_SG, NCM_LANE) {
  uint L = p[0], H = p[1], slot = g.y, o = g.x * 4u + sg;
  device const float4 *v = (device const float4 *)(mid + ulong(slot) * H);
  uint expert = ids[slot];
  codes = ncm_ggml_base(codes, p[3], expert);
  float acc = ncm_ggml_dot<32>(v, codes, expert * L + o, H, p[2], lane);
  if (!lane)
    y[ulong(slot) * L + o] = acc;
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
  uint counts_h[2] = {c0, c1};
  for (uint h = 0; h < 2u; ++h) {
    uint e = e0 + h;
    if (e >= E)
      continue;
    for (uint j = 0; j < tiles[h]; j += NCM_RUN_TILES) {
      uint r = run[h] + j / NCM_RUN_TILES;
      uint ntiles = min(NCM_RUN_TILES, tiles[h] - j);
      uint run_rows = min(ntiles * NCM_TILE_ROWS, counts_h[h] - j * NCM_TILE_ROWS);
      uint trim8 = (ntiles * NCM_TILE_ROWS - run_rows) >> 3;
      runs[1u + 2u * r] = (first[h] + j) | (ntiles << 24) | (trim8 << 28);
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

#ifndef QD_MMA_TILES
static inline uint2 ncm_fragment(uint lane) {
  uint quad = lane >> 2;
  return uint2(((quad & 2) | (lane & 1)) * 4, (quad & 4) | ((lane >> 1) & 3));
}

static inline void ncm_mac(thread F8 &c0, thread F8 &c1, B8 a, B8 b0, B8 b1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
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
#endif

// One output channel's weights, fetched and decoded 32 at a time. Rows start
// on a word and 32 codes fill whole words.
template <uint BITS> struct ncm_packed_row {
  device const uint *codes;
  device const ushort *scales, *biases;
  uint raw[BITS];
  float scale, bias;
  // Row o of an [n, k] matrix with codes at word code_off, scales at sb_off
  // and biases n * k / 128 after them.
  ncm_packed_row(device const uint *c, device const ushort *sb, uint code_off,
                 uint sb_off, uint k, uint n, uint o) {
    uint groups = k / NCM_QGROUP;
    codes = c + code_off + o * (k * BITS / 32);
    scales = sb + sb_off + o * groups;
    biases = scales + n * groups;
  }
  void fetch(uint first) {
    device const uint *word = codes + first / 32 * BITS;
#pragma clang loop unroll(full)
    for (uint i = 0; i < BITS; i++)
      raw[i] = word[i];
    scale = ncm_bf(scales[first / NCM_QGROUP]);
    bias = ncm_bf(biases[first / NCM_QGROUP]);
  }
  B value(uint i) const thread {
    return B(fma(float(ncm_code<BITS>(raw, i)), scale, bias));
  }
};

struct ncm_mxfp4_row {
  device const uint *codes;
  device const uchar *scales;
  uint raw[4];
  float scale;
  // Row o of expert e's [n, k] matrix.
  ncm_mxfp4_row(device const uint *c, device const uchar *s, uint e, uint k,
                uint n, uint o) {
    ulong at = (ulong(e) * n + o) * (k / 32);
    codes = c + at * 4;
    scales = s + at;
  }
  void fetch(uint first) {
    device const uint *word = codes + first / 32 * 4;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++)
      raw[i] = word[i];
    scale = ncm_exponent(scales[first / 32]);
  }
  B value(uint i) const thread {
    return B(NCM_E2M1[(raw[i / 8] >> (4 * (i % 8))) & 15u] * scale);
  }
};

// x [rows, k] BF16 (rows of the run from row on, limit of them valid in
// 16-row tiles) times 64 rows of W, each thread decoding half of the channel
// source points at. A map gathers token rows for a shared expert plan.
#ifdef QD_MMA_TILES
// Direct 8x8 MMA for M1-M4: all 4 SIMD groups stay active even on 1..8 row
// runs (each SG takes 16 output channels across nblocks = ceil(real_limit/8)
// 8-row blocks, skipping trailing padding marked by trim8).
template <typename Row>
static inline void ncm_mm_accumulate_mma(device const B *x, thread Row &source,
                                         uint k, uint row, uint real_limit,
                                         threadgroup B *weights, uint sg,
                                         uint lane,
                                         thread simdgroup_float8x8 (&acc)[8][2],
                                         device const uint *map = nullptr) {
  uint index = sg * 32u + lane, channel = index >> 1, shift = (index & 1u) * 32u;
#define FETCH(first) source.fetch((first) + shift);
#define STORE(tile)                                                            \
  {                                                                            \
    B v[32];                                                                   \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < 32u; ++i)                                             \
      v[i] = source.value(i);                                                  \
    threadgroup B *dst =                                                       \
        weights + (tile) * NCM_TILE + channel * NCM_STRIDE + shift;            \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < 32u; i += 8u)                                         \
      *(threadgroup B8 *)(dst + i) = *(thread B8 *)(v + i);                    \
  }

  uint2 at = ncm_block_coord(lane);
  uint nblocks = (real_limit + 7u) >> 3;
  ulong xrow[8];
#pragma clang loop unroll(full)
  for (uint b = 0; b < 8u; ++b) {
    acc[b][0] = acc[b][1] = simdgroup_float8x8(0.0f);
    if (b < nblocks) {
      uint ir = row + b * 8u + at.y;
      xrow[b] = ulong(map ? map[ir] : ir) * k + at.x;
    } else {
      xrow[b] = 0ul;
    }
  }
  FETCH(0)
  STORE(0)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint first = 0, step = 0; first < k; first += 64u, ++step) {
    bool more = first + 64u < k;
    if (more)
      FETCH(first + 64u)
    threadgroup const B *tile =
        weights + (step & 1u) * NCM_TILE + (sg * 16u + at.x) * NCM_STRIDE + at.y;
#pragma clang loop unroll(full)
    for (uint s = 0; s < 8u; ++s) {
      uint ks = s * 8u;
      threadgroup const B *p0 = tile + ks;
      threadgroup const B *p1 = p0 + 8u * NCM_STRIDE;
      simdgroup_float8x8 w0, w1;
      w0.thread_elements()[0] = float(p0[0]);
      w0.thread_elements()[1] = float(p0[NCM_STRIDE]);
      w1.thread_elements()[0] = float(p1[0]);
      w1.thread_elements()[1] = float(p1[NCM_STRIDE]);
#define NCM_STEP_B(B_IDX)                                                      \
  if ((B_IDX) < nblocks) {                                                     \
    simdgroup_float8x8 a;                                                      \
    device const B *xp = x + xrow[B_IDX] + first + ks;                         \
    a.thread_elements()[0] = float(xp[0]);                                     \
    a.thread_elements()[1] = float(xp[1]);                                     \
    simdgroup_barrier(mem_flags::mem_none);                                    \
    simdgroup_multiply_accumulate(acc[B_IDX][0], a, w0, acc[B_IDX][0]);        \
    simdgroup_multiply_accumulate(acc[B_IDX][1], a, w1, acc[B_IDX][1]);        \
  }
      NCM_STEP_B(0u) NCM_STEP_B(1u) NCM_STEP_B(2u) NCM_STEP_B(3u)
      NCM_STEP_B(4u) NCM_STEP_B(5u) NCM_STEP_B(6u) NCM_STEP_B(7u)
#undef NCM_STEP_B
    }
    if (more)
      STORE((step + 1u) & 1u)
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef FETCH
#undef STORE
}

static inline void ncm_mm_store_mma(device void *out,
                                    thread const simdgroup_float8x8 (&acc)[8][2],
                                    uint n, uint row, uint col, uint real_limit,
                                    uint down, float clamp_c, uint sg, uint lane) {
  uint2 at = ncm_block_coord(lane);
  uint nblocks = (real_limit + 7u) >> 3;
  uint c0 = col + sg * 16u + at.x;
#pragma clang loop unroll(full)
  for (uint b = 0; b < 8u; ++b) {
    if (b >= nblocks)
      break;
    ulong base = ulong(row + b * 8u + at.y) * n + c0;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 2u; ++j) {
#pragma clang loop unroll(full)
      for (uint e = 0; e < 2u; ++e) {
        ulong index = base + j * 8u + e;
        float v = acc[b][j].thread_elements()[e];
        if (down)
          ((device float *)out)[index] = v;
        else
          ((device B *)out)[index] = B(ncm_clamped_relu2(v, clamp_c));
      }
    }
  }
}
#else
template <typename Row>
static inline void ncm_mm_accumulate(device const B *x, thread Row &source, uint k,
                                     uint row, uint limit, threadgroup B *weights,
                                     uint sg, uint lane, thread F8 (&acc)[4],
                                     device const uint *map = nullptr) {
  uint index = sg * 32 + lane, channel = index >> 1, shift = (index & 1) * 32;
#define FETCH(first) source.fetch((first) + shift);
#define STORE(tile)                                                            \
  {                                                                            \
    B v[32];                                                                   \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < 32; i++)                                              \
      v[i] = source.value(i);                                                  \
    threadgroup B *dst = weights + (tile) * NCM_TILE + channel * NCM_STRIDE + shift; \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < 32; i += 8)                                           \
      *(threadgroup B8 *)(dst + i) = *(thread B8 *)(v + i);                    \
  }

  uint2 at = ncm_fragment(lane);
  bool active = sg * 16 < limit;
  uint input_row = active ? row + sg * 16 + at.y : row;
  uint r0 = map ? map[input_row] : input_row;
  uint r1 = map ? map[input_row + 8u] : input_row + 8u;
  device const B *x0 = x + ulong(r0) * k + at.x;
  device const B *x1 = x + ulong(r1) * k + at.x;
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

// The run's rows of the product, from acc.
static inline void ncm_mm_store(device void *out, thread const F8 (&acc)[4], uint n,
                                uint row, uint col, uint down, float clamp_c,
                                uint sg, uint lane) {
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
#endif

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
  uint row = (run & 0xffffffu) * NCM_TILE_ROWS;
  uint limit = ((run >> 24) & 0xfu) * NCM_TILE_ROWS;
  uint col = g.x * 64u;
  uint code_off = rec[down ? 3 : 1], sb_off = rec[down ? 4 : 2];
  uint channel = col + sg * 16 + lane / 2;
  threadgroup B weights[2 * NCM_TILE];
#ifdef QD_MMA_TILES
  uint trim8 = (run >> 28) & 0x3u;
  uint real_limit = limit > trim8 * 8u ? limit - trim8 * 8u : 8u;
  simdgroup_float8x8 acc[8][2];
#define PACKED(BITS)                                                           \
  case BITS: {                                                                 \
    ncm_packed_row<BITS> source(codes, sb, code_off, sb_off, k, n, channel);   \
    ncm_mm_accumulate_mma(x, source, k, row, real_limit, weights, sg, lane, acc); \
    break;                                                                     \
  }
  switch (rec[0]) {
    PACKED(2)
    PACKED(3)
    PACKED(4)
  default: return;
  }
#undef PACKED
  ncm_mm_store_mma(out, acc, n, row, col, real_limit, down, clamp_c, sg, lane);
#else
  F8 acc[4];
#define PACKED(BITS)                                                           \
  case BITS: {                                                                 \
    ncm_packed_row<BITS> source(codes, sb, code_off, sb_off, k, n, channel);   \
    ncm_mm_accumulate(x, source, k, row, limit, weights, sg, lane, acc);       \
    break;                                                                     \
  }
  switch (rec[0]) {
    PACKED(2)
    PACKED(3)
    PACKED(4)
  default: return;
  }
#undef PACKED
  if (sg * 16 < limit)
    ncm_mm_store(out, acc, n, row, col, down, clamp_c, sg, lane);
#endif
}

// The same over MXFP4 experts [E, n, k].
kernel void ncm_expert_mm_mxfp4(device const B *x, device const uint *runs,
                                device const uint *codes, device const uchar *scales,
                                device void *out, NCM_P, NCM_GROUP, NCM_SG,
                                NCM_LANE) {
  uint k = p[0], n = p[1], down = p[2];
  if (g.y >= runs[0])
    return;
  uint run = runs[1u + 2u * g.y], expert = runs[2u + 2u * g.y];
  uint row = (run & 0xffffffu) * NCM_TILE_ROWS;
  uint limit = ((run >> 24) & 0xfu) * NCM_TILE_ROWS;
  uint col = g.x * 64u;
  threadgroup B weights[2 * NCM_TILE];
  ncm_mxfp4_row source(codes, scales, expert, k, n, col + sg * 16 + lane / 2);
#ifdef QD_MMA_TILES
  uint trim8 = (run >> 28) & 0x3u;
  uint real_limit = limit > trim8 * 8u ? limit - trim8 * 8u : 8u;
  simdgroup_float8x8 acc[8][2];
  ncm_mm_accumulate_mma(x, source, k, row, real_limit, weights, sg, lane, acc);
  ncm_mm_store_mma(out, acc, n, row, col, real_limit, down, as_type<float>(p[3]), sg, lane);
#else
  F8 acc[4];
  ncm_mm_accumulate(x, source, k, row, limit, weights, sg, lane, acc);
  if (sg * 16 < limit)
    ncm_mm_store(out, acc, n, row, col, down, as_type<float>(p[3]), sg, lane);
#endif
}

// Shared expert plans use one word per run and a tile-to-expert table.
// Gate and up gather the same token rows. Keep the first result in registers
// and reuse the threadgroup tile for the second. Down reads packed rows.
// p: input width, output width. Grid (output width / 64, run bound), width 128.
template <bool GLU>
static inline void expert_mxfp4_mm(device const B *x, device const uint *w, device const uchar *s,
                                    device const B *bias, device B *out, device const uint *owner,
                                    device const uint *runs, device const uint *uw,
                                    device const uchar *us, device const B *ub, device const uint *map,
                                    constant uint *p, uint3 g, uint sg, uint lane,
                                    threadgroup B *weights) {
  if (g.y >= runs[0])
    return;
  uint run = runs[1u + g.y], tile = run & 0xffffffu, expert = owner[tile];
  uint row = tile * NCM_TILE_ROWS, limit = ((run >> 24) & 0xfu) * NCM_TILE_ROWS;
  uint k = p[0], n = p[1], col = g.x * 64u, channel = col + sg * 16 + lane / 2;
#ifdef QD_MMA_TILES
  uint trim8 = (run >> 28) & 0x3u;
  uint real_limit = limit > trim8 * 8u ? limit - trim8 * 8u : 8u;
  uint nblocks = (real_limit + 7u) >> 3;
  uint2 at = ncm_block_coord(lane);
  ulong first = ulong(expert) * n + col + sg * 16u + at.x;
  simdgroup_float8x8 acc[8][2];
  B gates[8][2][2];
  ncm_mxfp4_row source(w, s, expert, k, n, channel);
  ncm_mm_accumulate_mma(x, source, k, row, real_limit, weights, sg, lane, acc, map);
  if constexpr (GLU) {
#pragma clang loop unroll(full)
    for (uint b = 0; b < 8u; ++b)
      if (b < nblocks)
#pragma clang loop unroll(full)
        for (uint j = 0; j < 2u; ++j)
#pragma clang loop unroll(full)
          for (uint e = 0; e < 2u; ++e)
            gates[b][j][e] = expert_bias(acc[b][j].thread_elements()[e], bias[first + j * 8u + e]);
    ncm_mxfp4_row up(uw, us, expert, k, n, channel);
    ncm_mm_accumulate_mma(x, up, k, row, real_limit, weights, sg, lane, acc, map);
  }
  uint c0 = col + sg * 16u + at.x;
#pragma clang loop unroll(full)
  for (uint b = 0; b < 8u; ++b) {
    if (b >= nblocks)
      break;
    ulong base = ulong(row + b * 8u + at.y) * n + c0;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 2u; ++j)
#pragma clang loop unroll(full)
      for (uint e = 0; e < 2u; ++e) {
        uint offset = j * 8u + e;
        B v = expert_bias(acc[b][j].thread_elements()[e], (GLU ? ub : bias)[first + offset]);
        if constexpr (GLU)
          v = expert_clamped_glu(gates[b][j][e], v);
        out[base + offset] = v;
      }
  }
#else
  uint2 at = ncm_fragment(lane);
  ulong first = ulong(expert) * n + col + at.x;
  F8 acc[4];
  B8 gates[4];
  ncm_mxfp4_row source(w, s, expert, k, n, channel);
  ncm_mm_accumulate(x, source, k, row, limit, weights, sg, lane, acc, map);
  if constexpr (GLU) {
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; ++i)
        gates[j][i] = expert_bias(acc[j][i], bias[first + j * 16 + i % 4]);
    ncm_mxfp4_row up(uw, us, expert, k, n, channel);
    ncm_mm_accumulate(x, up, k, row, limit, weights, sg, lane, acc, map);
  }
  if (sg * 16 >= limit)
    return;
  ulong base = ulong(row + sg * 16 + at.y) * n + col + at.x;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j)
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
      uint offset = j * 16 + i % 4;
      B v = expert_bias(acc[j][i], (GLU ? ub : bias)[first + offset]);
      if constexpr (GLU)
        v = expert_clamped_glu(gates[j][i], v);
      out[base + (i / 4) * 8 * n + offset] = v;
    }
#endif
}

kernel void expert_glu_mxfp4_mm(device const B *x, device const uint *gw, device const uchar *gs,
                                device const B *gb, device B *mid, device const uint *owner,
                                device const uint *runs, device const uint *uw, device const uchar *us,
                                device const B *ub, device const uint *map,
                                NCM_P, NCM_GROUP, NCM_SG, NCM_LANE) {
  threadgroup B weights[2 * NCM_TILE];
  expert_mxfp4_mm<true>(x, gw, gs, gb, mid, owner, runs, uw, us, ub, map, p, g, sg, lane, weights);
}

kernel void expert_down_mxfp4_mm(device const B *mid, device const uint *w, device const uchar *s,
                                 device const B *bias, device B *out, device const uint *owner,
                                 device const uint *runs, NCM_P, NCM_GROUP, NCM_SG, NCM_LANE) {
  threadgroup B weights[2 * NCM_TILE];
  expert_mxfp4_mm<false>(mid, w, s, bias, out, owner, runs, nullptr, nullptr, nullptr, nullptr,
                         p, g, sg, lane, weights);
}

// The same grouped product on GGUF blocks. Fetch two consecutive slices for
// the 32 values a thread contributes to a tile.
struct ncm_ggml_row {
  device const uchar *codes;
  uint base, type;
  Packed16 first, second;
  void fetch(uint start) {
    first = ncm_slice(codes, base + start, type);
    second = ncm_slice(codes, base + start + 16, type);
  }
  B value(uint i) const thread {
    return B(i < 16 ? first.weight(i) : second.weight(i - 16));
  }
};

kernel void ncm_expert_mm_ggml(device const B *x, device const uint *runs,
                               device const uchar *codes, device void *out,
                               NCM_P, NCM_GROUP, NCM_SG, NCM_LANE) {
  uint k = p[0], n = p[1], down = p[2];
  if (g.y >= runs[0])
    return;
  uint run = runs[1u + 2u * g.y], expert = runs[2u + 2u * g.y];
  uint row = (run & 0xffffffu) * NCM_TILE_ROWS;
  uint limit = ((run >> 24) & 0xfu) * NCM_TILE_ROWS;
  uint col = g.x * 64u;
  threadgroup B weights[2 * NCM_TILE];
  codes = ncm_ggml_base(codes, p[5], expert);
  ncm_ggml_row source = {codes, (expert * n + col + sg * 16 + lane / 2) * k, p[4], {}, {}};
#ifdef QD_MMA_TILES
  uint trim8 = (run >> 28) & 0x3u;
  uint real_limit = limit > trim8 * 8u ? limit - trim8 * 8u : 8u;
  simdgroup_float8x8 acc[8][2];
  ncm_mm_accumulate_mma(x, source, k, row, real_limit, weights, sg, lane, acc);
  ncm_mm_store_mma(out, acc, n, row, col, real_limit, down, as_type<float>(p[3]), sg, lane);
#else
  F8 acc[4];
  ncm_mm_accumulate(x, source, k, row, limit, weights, sg, lane, acc);
  if (sg * 16 < limit)
    ncm_mm_store(out, acc, n, row, col, down, as_type<float>(p[3]), sg, lane);
#endif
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
