// Reusable high-bandwidth Metal 4 decode & small-batch (R=1..8) quantized
// GEMV / NAX GEMM / MoE / BF16 kernels shared across model adapters.
//
// Designed for zero-copy safetensors mappings (byte-safe FileWord/FileBF16 for
// quantized tensors; 8-byte B4 loads for BF16 weights) and full 256-byte
// coalesced DRAM cache-line utilization + M5 Max NAX 16x32x16 tensor cores.
//
// Kernel families:
//   1. quant_affine_q4_r1..8          -- MLX Q4 affine g=64 GEMV (16-lane, 1 row/half-SG, width=64)
//   2. quant_affine_q4_nax            -- Exact-code M5 Max NAX 16x32x16 Q4 GEMM (R=2..16, optional softcap)
//   3. quant_moe_nvfp4_{glu,down}_*   -- NVFP4 E2M1 + E4M3FN g=16 MoE (32-lane R=1 & compact grouped R=2..8)
//   4. quant_moe_mxfp8_{glu,down}_*   -- MXFP8 E4M3FN + UE8M0 g=32 MoE (R=1 & compact grouped R=2..8)
//   5. quant_bf16_{linear,glu}_small  -- 8-byte aligned BF16 linear & SwiGLU (M <= 16 / tiled)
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

static inline uint2 qd_block_coord(uint lane) {
  return uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
               ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
}
#endif

typedef bfloat B;
typedef vec<B, 4> B4;

#define PARAM constant uint *p [[buffer(15)]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]
#define SG uint sg [[simdgroup_index_in_threadgroup]]

// Direct FP32 E4M3FN LUT (1 KiB in L1C) — avoids half->float cast on every group/byte.
static constant float E4M3_LUT[256] = {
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

// Direct FP32 E2M1 pair LUT (2 KiB in L1C) — zero half2->float2 conversions!
static constant float2 NVFP4_PAIR_F32[256] = {
    { 0.0f, 0.0f}, { 0.5f, 0.0f}, { 1.0f, 0.0f}, { 1.5f, 0.0f}, { 2.0f, 0.0f}, { 3.0f, 0.0f}, { 4.0f, 0.0f}, { 6.0f, 0.0f},
    {-0.0f, 0.0f}, {-0.5f, 0.0f}, {-1.0f, 0.0f}, {-1.5f, 0.0f}, {-2.0f, 0.0f}, {-3.0f, 0.0f}, {-4.0f, 0.0f}, {-6.0f, 0.0f},
    { 0.0f, 0.5f}, { 0.5f, 0.5f}, { 1.0f, 0.5f}, { 1.5f, 0.5f}, { 2.0f, 0.5f}, { 3.0f, 0.5f}, { 4.0f, 0.5f}, { 6.0f, 0.5f},
    {-0.0f, 0.5f}, {-0.5f, 0.5f}, {-1.0f, 0.5f}, {-1.5f, 0.5f}, {-2.0f, 0.5f}, {-3.0f, 0.5f}, {-4.0f, 0.5f}, {-6.0f, 0.5f},
    { 0.0f, 1.0f}, { 0.5f, 1.0f}, { 1.0f, 1.0f}, { 1.5f, 1.0f}, { 2.0f, 1.0f}, { 3.0f, 1.0f}, { 4.0f, 1.0f}, { 6.0f, 1.0f},
    {-0.0f, 1.0f}, {-0.5f, 1.0f}, {-1.0f, 1.0f}, {-1.5f, 1.0f}, {-2.0f, 1.0f}, {-3.0f, 1.0f}, {-4.0f, 1.0f}, {-6.0f, 1.0f},
    { 0.0f, 1.5f}, { 0.5f, 1.5f}, { 1.0f, 1.5f}, { 1.5f, 1.5f}, { 2.0f, 1.5f}, { 3.0f, 1.5f}, { 4.0f, 1.5f}, { 6.0f, 1.5f},
    {-0.0f, 1.5f}, {-0.5f, 1.5f}, {-1.0f, 1.5f}, {-1.5f, 1.5f}, {-2.0f, 1.5f}, {-3.0f, 1.5f}, {-4.0f, 1.5f}, {-6.0f, 1.5f},
    { 0.0f, 2.0f}, { 0.5f, 2.0f}, { 1.0f, 2.0f}, { 1.5f, 2.0f}, { 2.0f, 2.0f}, { 3.0f, 2.0f}, { 4.0f, 2.0f}, { 6.0f, 2.0f},
    {-0.0f, 2.0f}, {-0.5f, 2.0f}, {-1.0f, 2.0f}, {-1.5f, 2.0f}, {-2.0f, 2.0f}, {-3.0f, 2.0f}, {-4.0f, 2.0f}, {-6.0f, 2.0f},
    { 0.0f, 3.0f}, { 0.5f, 3.0f}, { 1.0f, 3.0f}, { 1.5f, 3.0f}, { 2.0f, 3.0f}, { 3.0f, 3.0f}, { 4.0f, 3.0f}, { 6.0f, 3.0f},
    {-0.0f, 3.0f}, {-0.5f, 3.0f}, {-1.0f, 3.0f}, {-1.5f, 3.0f}, {-2.0f, 3.0f}, {-3.0f, 3.0f}, {-4.0f, 3.0f}, {-6.0f, 3.0f},
    { 0.0f, 4.0f}, { 0.5f, 4.0f}, { 1.0f, 4.0f}, { 1.5f, 4.0f}, { 2.0f, 4.0f}, { 3.0f, 4.0f}, { 4.0f, 4.0f}, { 6.0f, 4.0f},
    {-0.0f, 4.0f}, {-0.5f, 4.0f}, {-1.0f, 4.0f}, {-1.5f, 4.0f}, {-2.0f, 4.0f}, {-3.0f, 4.0f}, {-4.0f, 4.0f}, {-6.0f, 4.0f},
    { 0.0f, 6.0f}, { 0.5f, 6.0f}, { 1.0f, 6.0f}, { 1.5f, 6.0f}, { 2.0f, 6.0f}, { 3.0f, 6.0f}, { 4.0f, 6.0f}, { 6.0f, 6.0f},
    {-0.0f, 6.0f}, {-0.5f, 6.0f}, {-1.0f, 6.0f}, {-1.5f, 6.0f}, {-2.0f, 6.0f}, {-3.0f, 6.0f}, {-4.0f, 6.0f}, {-6.0f, 6.0f},
    { 0.0f,-0.0f}, { 0.5f,-0.0f}, { 1.0f,-0.0f}, { 1.5f,-0.0f}, { 2.0f,-0.0f}, { 3.0f,-0.0f}, { 4.0f,-0.0f}, { 6.0f,-0.0f},
    {-0.0f,-0.0f}, {-0.5f,-0.0f}, {-1.0f,-0.0f}, {-1.5f,-0.0f}, {-2.0f,-0.0f}, {-3.0f,-0.0f}, {-4.0f,-0.0f}, {-6.0f,-0.0f},
    { 0.0f,-0.5f}, { 0.5f,-0.5f}, { 1.0f,-0.5f}, { 1.5f,-0.5f}, { 2.0f,-0.5f}, { 3.0f,-0.5f}, { 4.0f,-0.5f}, { 6.0f,-0.5f},
    {-0.0f,-0.5f}, {-0.5f,-0.5f}, {-1.0f,-0.5f}, {-1.5f,-0.5f}, {-2.0f,-0.5f}, {-3.0f,-0.5f}, {-4.0f,-0.5f}, {-6.0f,-0.5f},
    { 0.0f,-1.0f}, { 0.5f,-1.0f}, { 1.0f,-1.0f}, { 1.5f,-1.0f}, { 2.0f,-1.0f}, { 3.0f,-1.0f}, { 4.0f,-1.0f}, { 6.0f,-1.0f},
    {-0.0f,-1.0f}, {-0.5f,-1.0f}, {-1.0f,-1.0f}, {-1.5f,-1.0f}, {-2.0f,-1.0f}, {-3.0f,-1.0f}, {-4.0f,-1.0f}, {-6.0f,-1.0f},
    { 0.0f,-1.5f}, { 0.5f,-1.5f}, { 1.0f,-1.5f}, { 1.5f,-1.5f}, { 2.0f,-1.5f}, { 3.0f,-1.5f}, { 4.0f,-1.5f}, { 6.0f,-1.5f},
    {-0.0f,-1.5f}, {-0.5f,-1.5f}, {-1.0f,-1.5f}, {-1.5f,-1.5f}, {-2.0f,-1.5f}, {-3.0f,-1.5f}, {-4.0f,-1.5f}, {-6.0f,-1.5f},
    { 0.0f,-2.0f}, { 0.5f,-2.0f}, { 1.0f,-2.0f}, { 1.5f,-2.0f}, { 2.0f,-2.0f}, { 3.0f,-2.0f}, { 4.0f,-2.0f}, { 6.0f,-2.0f},
    {-0.0f,-2.0f}, {-0.5f,-2.0f}, {-1.0f,-2.0f}, {-1.5f,-2.0f}, {-2.0f,-2.0f}, {-3.0f,-2.0f}, {-4.0f,-2.0f}, {-6.0f,-2.0f},
    { 0.0f,-3.0f}, { 0.5f,-3.0f}, { 1.0f,-3.0f}, { 1.5f,-3.0f}, { 2.0f,-3.0f}, { 3.0f,-3.0f}, { 4.0f,-3.0f}, { 6.0f,-3.0f},
    {-0.0f,-3.0f}, {-0.5f,-3.0f}, {-1.0f,-3.0f}, {-1.5f,-3.0f}, {-2.0f,-3.0f}, {-3.0f,-3.0f}, {-4.0f,-3.0f}, {-6.0f,-3.0f},
    { 0.0f,-4.0f}, { 0.5f,-4.0f}, { 1.0f,-4.0f}, { 1.5f,-4.0f}, { 2.0f,-4.0f}, { 3.0f,-4.0f}, { 4.0f,-4.0f}, { 6.0f,-4.0f},
    {-0.0f,-4.0f}, {-0.5f,-4.0f}, {-1.0f,-4.0f}, {-1.5f,-4.0f}, {-2.0f,-4.0f}, {-3.0f,-4.0f}, {-4.0f,-4.0f}, {-6.0f,-4.0f},
    { 0.0f,-6.0f}, { 0.5f,-6.0f}, { 1.0f,-6.0f}, { 1.5f,-6.0f}, { 2.0f,-6.0f}, { 3.0f,-6.0f}, { 4.0f,-6.0f}, { 6.0f,-6.0f},
    {-0.0f,-6.0f}, {-0.5f,-6.0f}, {-1.0f,-6.0f}, {-1.5f,-6.0f}, {-2.0f,-6.0f}, {-3.0f,-6.0f}, {-4.0f,-6.0f}, {-6.0f,-6.0f},
};

static inline uint qd_load_u32(device const uchar *base, ulong byte_off) {
  return uint(*(device const FileWord *)(base + byte_off));
}

static inline float qd_decode_ue8m0(uchar b) {
  return b == 0u ? 5.87747175e-39f : as_type<float>(uint(b) << 23);
}

static inline float qd_tanh(float x) {
  if (isnan(x))
    return x;
  x = clamp(x, -18.0f, 18.0f);
  float e = exp(-2.0f * fabs(x));
  float t = (1.0f - e) / (1.0f + e);
  return x < 0.0f ? -t : t;
}

static inline float qd_sigmoid(float x) {
  return x >= 0.0f ? 1.0f / (1.0f + exp(-x))
                   : (exp(x) / (1.0f + exp(x)));
}

static inline float qd_glu_act(float g_val, float u_val, uint act_mode) {
  if (act_mode == 1u) {
    float gc = qd_tanh(g_val * 0.25f) * 4.0f;
    float uc = qd_tanh(u_val * 0.04f) * 25.0f;
    return gc * qd_sigmoid(g_val) * uc;
  }
  return (g_val * qd_sigmoid(g_val)) * u_val;
}

static inline float qd_sub16_sum(float v) {
  v += simd_shuffle_down(v, 8);
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

static inline float qd_sub8_sum(float v) {
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

static inline void qd_nvfp4_decode16(uint w0, uint w1, thread float4 &v0,
                                     thread float4 &v1, thread float4 &v2,
                                     thread float4 &v3) {
  float2 p0 = NVFP4_PAIR_F32[w0 & 255u];
  float2 p1 = NVFP4_PAIR_F32[(w0 >> 8) & 255u];
  float2 p2 = NVFP4_PAIR_F32[(w0 >> 16) & 255u];
  float2 p3 = NVFP4_PAIR_F32[w0 >> 24];
  float2 p4 = NVFP4_PAIR_F32[w1 & 255u];
  float2 p5 = NVFP4_PAIR_F32[(w1 >> 8) & 255u];
  float2 p6 = NVFP4_PAIR_F32[(w1 >> 16) & 255u];
  float2 p7 = NVFP4_PAIR_F32[w1 >> 24];
  v0 = float4(p0, p1);
  v1 = float4(p2, p3);
  v2 = float4(p4, p5);
  v3 = float4(p6, p7);
}

static inline float qd_dot16(float4 w0, float4 w1, float4 w2, float4 w3,
                             float4 x0, float4 x1, float4 x2, float4 x3) {
  float d = fma(w0.x, x0.x, fma(w0.y, x0.y, fma(w0.z, x0.z, w0.w * x0.w)));
  d = fma(w1.x, x1.x, fma(w1.y, x1.y, fma(w1.z, x1.z, fma(w1.w, x1.w, d))));
  d = fma(w2.x, x2.x, fma(w2.y, x2.y, fma(w2.z, x2.z, fma(w2.w, x2.w, d))));
  d = fma(w3.x, x3.x, fma(w3.y, x3.y, fma(w3.z, x3.z, fma(w3.w, x3.w, d))));
  return d;
}

static inline float qd_nvfp4_dot16(uint w0, uint w1, float4 x0, float4 x1,
                                   float4 x2, float4 x3) {
  float4 v0, v1, v2, v3;
  qd_nvfp4_decode16(w0, w1, v0, v1, v2, v3);
  return qd_dot16(v0, v1, v2, v3, x0, x1, x2, x3);
}

static inline float4 qd_fp8_decode4(uint w) {
  return float4(E4M3_LUT[w & 255u], E4M3_LUT[(w >> 8) & 255u],
                E4M3_LUT[(w >> 16) & 255u], E4M3_LUT[w >> 24]);
}

static inline float qd_fp8_dot4(uint w, float4 xv, float acc) {
  float4 wv = qd_fp8_decode4(w);
  return fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
}

// ---- 1. Fast MLX Q4 Affine (g=64) Decode GEMV (R=1..8) ---------------------
// 16-lane half-SG workers, 1 output row per half-SG, width=64 (4 rows/TG).
// p: k, n, out_softcap_bits (0=none). Grid: ((n + 3) / 4, 1, 1), width 64.
template <uint N>
kernel void quant_affine_q4(device const B *x, device const FileWord *code,
                            device const FileBF16 *scale,
                            device const FileBF16 *bias, device B *out, PARAM,
                            uint g [[threadgroup_position_in_grid]], SG, LANE) {
  uint k = p[0], n = p[1];
  float cap = as_type<float>(p[2]);
  uint sub = lane >> 4;
  uint slane = lane & 15u;
  uint row = g * 4u + sg * 2u + sub;
  if (row >= n)
    return;
  ulong base = ulong(row) * k;

  float sum[N];
#pragma clang loop unroll(full)
  for (uint t = 0; t < N; ++t)
    sum[t] = 0.0f;

  for (uint start = slane * 16u; start < k; start += 256u) {
    ulong widx = (base + start) >> 3;
    uint a0 = code[widx], a1 = code[widx + 1u];
    ulong gr = (base + start) >> 6;
    float s = float(scale[gr]), b = float(bias[gr]);
    float4 q0 = float4(float(a0 & 15u), float((a0 >> 4) & 15u),
                       float((a0 >> 8) & 15u), float((a0 >> 12) & 15u));
    float4 q1 = float4(float((a0 >> 16) & 15u), float((a0 >> 20) & 15u),
                       float((a0 >> 24) & 15u), float((a0 >> 28) & 15u));
    float4 q2 = float4(float(a1 & 15u), float((a1 >> 4) & 15u),
                       float((a1 >> 8) & 15u), float((a1 >> 12) & 15u));
    float4 q3 = float4(float((a1 >> 16) & 15u), float((a1 >> 20) & 15u),
                       float((a1 >> 24) & 15u), float((a1 >> 28) & 15u));

#pragma clang loop unroll(full)
    for (uint t = 0; t < N; ++t) {
      device const B *xt = x + ulong(t) * k + start;
      float4 x0 = float4(*(device const B4 *)(xt));
      float4 x1 = float4(*(device const B4 *)(xt + 4u));
      float4 x2 = float4(*(device const B4 *)(xt + 8u));
      float4 x3 = float4(*(device const B4 *)(xt + 12u));
      float tot = ((x0.x + x0.y) + (x0.z + x0.w)) +
                  ((x1.x + x1.y) + (x1.z + x1.w)) +
                  ((x2.x + x2.y) + (x2.z + x2.w)) +
                  ((x3.x + x3.y) + (x3.z + x3.w));
      float d = qd_dot16(q0, q1, q2, q3, x0, x1, x2, x3);
      sum[t] += fma(s, d, b * tot);
    }
  }

#pragma clang loop unroll(full)
  for (uint t = 0; t < N; ++t) {
    float v = qd_sub16_sum(sum[t]);
    if (!slane) {
      if (cap > 0.0f)
        v = qd_tanh(v * (1.0f / cap)) * cap;
      out[ulong(t) * n + row] = B(v);
    }
  }
}

#define QUANT_Q4_SMALL(N)                                                      \
  template [[host_name("quant_affine_q4_r" #N)]] kernel void                   \
  quant_affine_q4<N>(device const B *, device const FileWord *,                \
                     device const FileBF16 *, device const FileBF16 *,         \
                     device B *, constant uint *, uint, uint, uint);
QUANT_Q4_SMALL(1) QUANT_Q4_SMALL(2) QUANT_Q4_SMALL(3) QUANT_Q4_SMALL(4)
QUANT_Q4_SMALL(5) QUANT_Q4_SMALL(6) QUANT_Q4_SMALL(7) QUANT_Q4_SMALL(8)
#undef QUANT_Q4_SMALL

#ifndef QD_MMA_TILES
// Exact BF16 lookup for Q4 integer codes 0..15 (avoids int->float->bfloat casts).
static constant B Q4_NIB_BF16[16] = {
    B(0.0f),  B(1.0f),  B(2.0f),  B(3.0f),  B(4.0f),  B(5.0f),  B(6.0f),  B(7.0f),
    B(8.0f),  B(9.0f),  B(10.0f), B(11.0f), B(12.0f), B(13.0f), B(14.0f), B(15.0f),
};
constant uint QD_NAX_STRIDE = 68u;
#endif

// ---- 2. Coalesced 4-SG Exact-Code M5 Max NAX 16x32x16 Q4 GEMM (R=1..8) -----
// 128 threads cooperatively load 32 output rows x 64 nibbles (1 affine group)
// in 100% coalesced 32-byte transactions into 4.35 KiB TG memory (stride 68),
// then all 4 SGs simultaneously run 16x32x16 NAX MMA on their 16-elem quarter
// (exploiting distributivity: s*sum(grp_sg) + b*sum(xs_sg)).
// Exact integer codes 0..15 in BF16 -> zero weight rounding loss; identical
// FP32 reduction across R=1..8 -> bit-exact greedy parity when shared!
// p: k (%64==0), n, rows (1..8), out_softcap_bits (0=none).
// Grid: ((n + 31) / 32, 1, 1), width 128 (4 SGs).

kernel void quant_affine_q4_nax(device const B *x,
                                device const FileWord *codes,
                                device const FileBF16 *scales,
                                device const FileBF16 *biases, device B *out,
                                PARAM, GROUP,
                                uint tid [[thread_index_in_threadgroup]], SG,
                                LANE) {
  uint k = p[0], n = p[1], rows = min(p[2], 8u);
  float cap = as_type<float>(p[3]);
  uint col = g.x * 32u;
  if (col >= n || !rows)
    return;
#ifdef QD_MMA_TILES
  (void)tid;
  uint2 at = qd_block_coord(lane);
  uint c = col + sg * 8u + at.y;
  uint wrow = min(c, n - 1u);
  uint ngroups = k >> 6;
  ulong wbase = (ulong(wrow) * k + ulong(at.x) * 8u) >> 3;
  ulong sbase = ulong(wrow) * ngroups;
  device const B *xr0 = x + ulong(min(at.x, rows - 1u)) * k + at.y * 8u;
  device const B *xr1 = x + ulong(min(at.x + 1u, rows - 1u)) * k + at.y * 8u;

  simdgroup_float8x8 sum = simdgroup_float8x8(0.f);
  for (uint gr = 0; gr < ngroups; ++gr) {
    uint k0 = gr << 6;
    float s = float(scales[sbase + gr]), b = float(biases[sbase + gr]);
    ulong wi = wbase + (ulong(k0) >> 3);
    uint w0 = uint(codes[wi]), w1 = uint(codes[wi + 1u]);
    bfloat4 x00 = *(device const bfloat4 *)(xr0 + k0);
    bfloat4 x01 = *(device const bfloat4 *)(xr0 + k0 + 4u);
    bfloat4 x10 = *(device const bfloat4 *)(xr1 + k0);
    bfloat4 x11 = *(device const bfloat4 *)(xr1 + k0 + 4u);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      simdgroup_float8x8 w, right;
      w.thread_elements()[0] = fma(float((w0 >> (j * 4u)) & 15u), s, b);
      w.thread_elements()[1] = fma(float((w1 >> (j * 4u)) & 15u), s, b);
      right.thread_elements()[0] = float(j < 4u ? x00[j] : x01[j - 4u]);
      right.thread_elements()[1] = float(j < 4u ? x10[j] : x11[j - 4u]);
      simdgroup_barrier(mem_flags::mem_none);
      simdgroup_multiply_accumulate(sum, w, right, sum);
    }
  }
  if (c < n) {
    float v0 = sum.thread_elements()[0], v1 = sum.thread_elements()[1];
    if (cap > 0.0f) {
      float inv_cap = 1.0f / cap;
      v0 = qd_tanh(v0 * inv_cap) * cap;
      v1 = qd_tanh(v1 * inv_cap) * cap;
    }
    if (at.x < rows)
      out[ulong(at.x) * n + c] = B(v0);
    if (at.x + 1u < rows)
      out[ulong(at.x + 1u) * n + c] = B(v1);
  }
#else
  uint ngroups = k >> 6;
  uint fm = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
  uint fn = (((lane >> 2) & 2u) | (lane & 1u)) * 4u;

  threadgroup B w_sh[2][32u * QD_NAX_STRIDE];
  threadgroup float s_sh[2][32];
  threadgroup float b_sh[2][32];

  constexpr auto spec = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) mma;
  auto left = mma.get_left_input_cooperative_tensor<B, B, float>();
  auto right = mma.get_right_input_cooperative_tensor<B, B, float>();
  auto grp = mpp_accumulator(mma, left, right);

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  float acc8 = 0.f, acc9 = 0.f, acc10 = 0.f, acc11 = 0.f;

  uint l_row = tid >> 3;
  uint l_word = tid & 7u;
  uint wrow0 = min(col + l_row, n - 1u);
  uint wrow1 = min(col + 16u + l_row, n - 1u);
  ulong wbase0 = (ulong(wrow0) * k) >> 3;
  ulong wbase1 = (ulong(wrow1) * k) >> 3;
  uint s_wrow = min(col + tid, n - 1u);
  ulong s_base = ulong(s_wrow) * ngroups;

  uint ks = sg * 16u;
  bool row_valid = fm < rows;
  device const B *x_ptr = x + ulong(row_valid ? fm : 0u) * k;

  for (uint gr = 0; gr < ngroups; ++gr) {
    uint buf = gr & 1u;
    uint gbase = gr << 6;
    ulong woff = (ulong(gbase) >> 3) + l_word;

    uint w0 = uint(codes[wbase0 + woff]);
    threadgroup B *d0 = w_sh[buf] + l_row * QD_NAX_STRIDE + l_word * 8u;
    *(threadgroup B4 *)(d0) =
        B4(Q4_NIB_BF16[w0 & 15u], Q4_NIB_BF16[(w0 >> 4) & 15u],
           Q4_NIB_BF16[(w0 >> 8) & 15u], Q4_NIB_BF16[(w0 >> 12) & 15u]);
    *(threadgroup B4 *)(d0 + 4u) =
        B4(Q4_NIB_BF16[(w0 >> 16) & 15u], Q4_NIB_BF16[(w0 >> 20) & 15u],
           Q4_NIB_BF16[(w0 >> 24) & 15u], Q4_NIB_BF16[w0 >> 28]);

    uint w1 = uint(codes[wbase1 + woff]);
    threadgroup B *d1 = w_sh[buf] + (16u + l_row) * QD_NAX_STRIDE + l_word * 8u;
    *(threadgroup B4 *)(d1) =
        B4(Q4_NIB_BF16[w1 & 15u], Q4_NIB_BF16[(w1 >> 4) & 15u],
           Q4_NIB_BF16[(w1 >> 8) & 15u], Q4_NIB_BF16[(w1 >> 12) & 15u]);
    *(threadgroup B4 *)(d1 + 4u) =
        B4(Q4_NIB_BF16[(w1 >> 16) & 15u], Q4_NIB_BF16[(w1 >> 20) & 15u],
           Q4_NIB_BF16[(w1 >> 24) & 15u], Q4_NIB_BF16[w1 >> 28]);

    if (tid < 32u) {
      s_sh[buf][tid] = float(scales[s_base + gr]);
      b_sh[buf][tid] = float(biases[s_base + gr]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    B4 lv = row_valid ? *(device const B4 *)(x_ptr + gbase + ks + fn) : B4(0);
    left[0] = lv.x; left[1] = lv.y; left[2] = lv.z; left[3] = lv.w;
    left[4] = B(0); left[5] = B(0); left[6] = B(0); left[7] = B(0);

    float xs = (float(lv.x) + float(lv.y)) + (float(lv.z) + float(lv.w));
    xs += simd_shuffle_xor(xs, 1);
    xs += simd_shuffle_xor(xs, 8);

    threadgroup const B *rp0 = w_sh[buf] + fm * QD_NAX_STRIDE + ks + fn;
    threadgroup const B *rp1 = rp0 + 8u * QD_NAX_STRIDE;
    threadgroup const B *rp2 = rp0 + 16u * QD_NAX_STRIDE;
    threadgroup const B *rp3 = rp0 + 24u * QD_NAX_STRIDE;
    B4 r0 = *(threadgroup const B4 *)rp0;
    B4 r1 = *(threadgroup const B4 *)rp1;
    B4 r2 = *(threadgroup const B4 *)rp2;
    B4 r3 = *(threadgroup const B4 *)rp3;
    right[0] = r0.x; right[1] = r0.y; right[2] = r0.z; right[3] = r0.w;
    right[4] = r1.x; right[5] = r1.y; right[6] = r1.z; right[7] = r1.w;
    right[8] = r2.x; right[9] = r2.y; right[10] = r2.z; right[11] = r2.w;
    right[12] = r3.x; right[13] = r3.y; right[14] = r3.z; right[15] = r3.w;

#pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i)
      grp[i] = 0.f;
    mma.run(left, right, grp);

    acc0 += fma(grp[0], s_sh[buf][fn + 0u], xs * b_sh[buf][fn + 0u]);
    acc1 += fma(grp[1], s_sh[buf][fn + 1u], xs * b_sh[buf][fn + 1u]);
    acc2 += fma(grp[2], s_sh[buf][fn + 2u], xs * b_sh[buf][fn + 2u]);
    acc3 += fma(grp[3], s_sh[buf][fn + 3u], xs * b_sh[buf][fn + 3u]);
    acc8 += fma(grp[8], s_sh[buf][16u + fn + 0u], xs * b_sh[buf][16u + fn + 0u]);
    acc9 += fma(grp[9], s_sh[buf][16u + fn + 1u], xs * b_sh[buf][16u + fn + 1u]);
    acc10 += fma(grp[10], s_sh[buf][16u + fn + 2u], xs * b_sh[buf][16u + fn + 2u]);
    acc11 += fma(grp[11], s_sh[buf][16u + fn + 3u], xs * b_sh[buf][16u + fn + 3u]);
  }

  threadgroup float partial[3][32][8];
  if (sg) {
    partial[sg - 1u][lane][0] = acc0;
    partial[sg - 1u][lane][1] = acc1;
    partial[sg - 1u][lane][2] = acc2;
    partial[sg - 1u][lane][3] = acc3;
    partial[sg - 1u][lane][4] = acc8;
    partial[sg - 1u][lane][5] = acc9;
    partial[sg - 1u][lane][6] = acc10;
    partial[sg - 1u][lane][7] = acc11;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && row_valid) {
    float v[8] = {acc0, acc1, acc2, acc3, acc8, acc9, acc10, acc11};
    for (uint z = 0; z < 3u; ++z) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8u; ++j)
        v[j] += partial[z][lane][j];
    }
    if (cap > 0.0f) {
      float inv_cap = 1.0f / cap;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8u; ++j)
        v[j] = qd_tanh(v[j] * inv_cap) * cap;
    }
    device B *orow = out + ulong(fm) * n;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      uint c0 = col + fn + j;
      uint c1 = col + 16u + fn + j;
      if (c0 < n)
        orow[c0] = B(v[j]);
      if (c1 < n)
        orow[c1] = B(v[4u + j]);
    }
  }
#endif
}

// ---- 3. Shared NVFP4 (g=16, FP4 E2M1 + FP8 E4M3FN + F32 s2) MoE Decode -----

// Single-token (rows=1) NVFP4 gate+up+activation:
// 16-lane half-SG (128 B cache line/row, 0% idle lanes for H=2304 -> 144/16=9),
// 8 channels/TG at width=128 -> 1152 TGs across all 8 parallel experts.
// p: H, I, top_k, act_mode (0=SwiGLU, 1=softcapped SwiGLU).
// Grid: ((I + 7) / 8, top_k, 1), width 128.
kernel void quant_moe_nvfp4_glu_r1(device const B *x, device const uint *ids,
                                   device const uchar *gw, device const uchar *gs,
                                   device const float *gs2, device const uchar *uw,
                                   device const uchar *us, device const float *us2,
                                   device B *mid, PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1], act_mode = p[3];
  uint sub = lane >> 4;
  uint slane = lane & 15u;
  uint o = g.x * 8u + sg * 2u + sub;
  if (o >= I)
    return;
  uint slot = g.y;
  uint expert = ids[slot];

  uint groups = H >> 4;
  ulong w_row_bytes = (ulong(expert) * I + o) * (H >> 1);
  ulong s_row_bytes = (ulong(expert) * I + o) * groups;

  float g_acc = 0.0f, u_acc = 0.0f;
  for (uint gr = slane; gr < groups; gr += 16u) {
    uint start = gr << 4;
    float4 x0 = float4(*(device const B4 *)(x + start));
    float4 x1 = float4(*(device const B4 *)(x + start + 4u));
    float4 x2 = float4(*(device const B4 *)(x + start + 8u));
    float4 x3 = float4(*(device const B4 *)(x + start + 12u));

    ulong wb = w_row_bytes + ulong(gr) * 8u;
    uint gw0 = qd_load_u32(gw, wb), gw1 = qd_load_u32(gw, wb + 4u);
    float gsc = E4M3_LUT[gs[s_row_bytes + gr]];
    g_acc = fma(qd_nvfp4_dot16(gw0, gw1, x0, x1, x2, x3), gsc, g_acc);

    uint uw0 = qd_load_u32(uw, wb), uw1 = qd_load_u32(uw, wb + 4u);
    float usc = E4M3_LUT[us[s_row_bytes + gr]];
    u_acc = fma(qd_nvfp4_dot16(uw0, uw1, x0, x1, x2, x3), usc, u_acc);
  }
  g_acc = qd_sub16_sum(g_acc) * gs2[expert];
  u_acc = qd_sub16_sum(u_acc) * us2[expert];
  if (!slane)
    mid[ulong(slot) * I + o] = B(qd_glu_act(g_acc, u_acc, act_mode));
}

// Single-token (rows=1) parallel 8-expert NVFP4 down projection -> slot_out:
// 8-lane quarter-SG (0% idle lanes for I=1152 -> 72/8=9 exact!), 16 ch/TG at
// width=128 -> 144 * 8 = 1152 parallel TGs across all top_k experts!
// Writes 36 KiB slot_out (L2 hit) followed by vectorized ink_moe_combine_slots.
// p: H, I, top_k. Grid: ((H + 15) / 16, top_k, 1), width 128.
kernel void quant_moe_nvfp4_down_r1(device const B *mid, device const uint *ids,
                                    device const uchar *dw,
                                    device const uchar *ds,
                                    device const float *ds2,
                                    device B *slot_out, PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1];
  uint qtr = lane >> 3;
  uint qlane = lane & 7u;
  uint o = g.x * 16u + sg * 4u + qtr;
  if (o >= H)
    return;
  uint slot = g.y;
  uint expert = ids[slot];
  uint groups = I >> 4;
  ulong w_row_bytes = (ulong(expert) * H + o) * (I >> 1);
  ulong s_row_bytes = (ulong(expert) * H + o) * groups;
  device const B *mp = mid + ulong(slot) * I;

  float acc = 0.0f;
  for (uint gr = qlane; gr < groups; gr += 8u) {
    uint start = gr << 4;
    float4 m0 = float4(*(device const B4 *)(mp + start));
    float4 m1 = float4(*(device const B4 *)(mp + start + 4u));
    float4 m2 = float4(*(device const B4 *)(mp + start + 8u));
    float4 m3 = float4(*(device const B4 *)(mp + start + 12u));
    ulong wb = w_row_bytes + ulong(gr) * 8u;
    uint w0 = qd_load_u32(dw, wb), w1 = qd_load_u32(dw, wb + 4u);
    float sc = E4M3_LUT[ds[s_row_bytes + gr]];
    acc = fma(qd_nvfp4_dot16(w0, w1, m0, m1, m2, m3), sc, acc);
  }
  float v = qd_sub8_sum(acc) * ds2[expert];
  if (!qlane)
    slot_out[ulong(slot) * H + o] = B(v);
}

// Single-token (rows=1) NVFP4 down projection + weighted combine (zero-scratch option):
kernel void quant_moe_nvfp4_down_combine_r1(device const B *mid,
                                            device const uint *ids,
                                            device const float *weights,
                                            device const uchar *dw,
                                            device const uchar *ds,
                                            device const float *ds2,
                                            device B *out, PARAM, GROUP, SG,
                                            LANE) {
  uint H = p[0], I = p[1], top_k = p[2];
  uint o = g.x * 4u + sg;
  if (o >= H)
    return;
  uint groups = I >> 4;
  float total = 0.0f;

  for (uint k = 0; k < top_k; ++k) {
    uint expert = ids[k];
    float s2 = ds2[expert];
    float wt = weights[k];
    ulong w_row_bytes = (ulong(expert) * H + o) * (I >> 1);
    ulong s_row_bytes = (ulong(expert) * H + o) * groups;
    device const B *mp = mid + ulong(k) * I;
    float acc = 0.0f;
    for (uint gr = lane; gr < groups; gr += 32u) {
      uint start = gr << 4;
      float4 m0 = float4(*(device const B4 *)(mp + start));
      float4 m1 = float4(*(device const B4 *)(mp + start + 4u));
      float4 m2 = float4(*(device const B4 *)(mp + start + 8u));
      float4 m3 = float4(*(device const B4 *)(mp + start + 12u));
      ulong wb = w_row_bytes + ulong(gr) * 8u;
      uint w0 = qd_load_u32(dw, wb), w1 = qd_load_u32(dw, wb + 4u);
      float sc = E4M3_LUT[ds[s_row_bytes + gr]];
      acc = fma(qd_nvfp4_dot16(w0, w1, m0, m1, m2, m3), sc, acc);
    }
    float ev = float(B(simd_sum(acc) * s2));
    total = fma(ev, wt, total);
  }
  if (!lane)
    out[o] = B(total);
}

// Compact active-expert small-batch (rows=2..8) NVFP4 gate+up+activation:
// Uses compact active_experts[] (grid.y = min(E, rows*top_k)) and 16-lane
// half-SG (0% idle lanes for H=2304 -> 144/16=9!) + hoisted FP32 LUT decode.
// p: H, I, top_k, act_mode, E. Grid: ((I + 7) / 8, min(E, rows*top_k), 1), width 128.
kernel void quant_moe_nvfp4_glu_grouped_small(
    device const B *x, device const uint *offsets,
    device const uint *sorted_slots, device const uint *active_experts,
    device const uchar *gw, device const uchar *gs, device const float *gs2,
    device const uchar *uw, device const uchar *us, device const float *us2,
    device B *mid, PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1], top_k = p[2], act_mode = p[3], E = p[4];
  uint expert = active_experts[g.y];
  if (expert >= E)
    return;
  uint begin = offsets[expert], end = offsets[expert + 1u];
  if (begin >= end)
    return;
  uint sub = lane >> 4;
  uint slane = lane & 15u;
  uint o = g.x * 8u + sg * 2u + sub;
  if (o >= I)
    return;

  uint groups = H >> 4;
  ulong w_row_bytes = (ulong(expert) * I + o) * (H >> 1);
  ulong s_row_bytes = (ulong(expert) * I + o) * groups;
  float gs2_e = gs2[expert], us2_e = us2[expert];

  for (uint base = begin; base < end; base += 4u) {
    uint m = min(4u, end - base);
    uint slots[4];
    device const B *xp[4];
    for (uint t = 0; t < m; ++t) {
      slots[t] = sorted_slots[base + t];
      xp[t] = x + ulong(slots[t] / top_k) * H;
    }
    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (m == 1u) {
      device const B *x0p = xp[0];
      for (uint gr = slane; gr < groups; gr += 16u) {
        uint start = gr << 4;
        float4 x0 = float4(*(device const B4 *)(x0p + start));
        float4 x1 = float4(*(device const B4 *)(x0p + start + 4u));
        float4 x2 = float4(*(device const B4 *)(x0p + start + 8u));
        float4 x3 = float4(*(device const B4 *)(x0p + start + 12u));
        ulong wb = w_row_bytes + ulong(gr) * 8u;
        uint gw0 = qd_load_u32(gw, wb), gw1 = qd_load_u32(gw, wb + 4u);
        float gsc = E4M3_LUT[gs[s_row_bytes + gr]];
        g_acc[0] = fma(qd_nvfp4_dot16(gw0, gw1, x0, x1, x2, x3), gsc, g_acc[0]);
        uint uw0 = qd_load_u32(uw, wb), uw1 = qd_load_u32(uw, wb + 4u);
        float usc = E4M3_LUT[us[s_row_bytes + gr]];
        u_acc[0] = fma(qd_nvfp4_dot16(uw0, uw1, x0, x1, x2, x3), usc, u_acc[0]);
      }
    } else if (m == 2u) {
      device const B *xp0 = xp[0], *xp1 = xp[1];
      for (uint gr = slane; gr < groups; gr += 16u) {
        uint start = gr << 4;
        ulong wb = w_row_bytes + ulong(gr) * 8u;
        float4 v0, v1, v2, v3;
        float4 a0 = float4(*(device const B4 *)(xp0 + start));
        float4 a1 = float4(*(device const B4 *)(xp0 + start + 4u));
        float4 a2 = float4(*(device const B4 *)(xp0 + start + 8u));
        float4 a3 = float4(*(device const B4 *)(xp0 + start + 12u));
        float4 b0 = float4(*(device const B4 *)(xp1 + start));
        float4 b1 = float4(*(device const B4 *)(xp1 + start + 4u));
        float4 b2 = float4(*(device const B4 *)(xp1 + start + 8u));
        float4 b3 = float4(*(device const B4 *)(xp1 + start + 12u));
        qd_nvfp4_decode16(qd_load_u32(gw, wb), qd_load_u32(gw, wb + 4u), v0, v1, v2, v3);
        float gsc = E4M3_LUT[gs[s_row_bytes + gr]];
        g_acc[0] = fma(qd_dot16(v0, v1, v2, v3, a0, a1, a2, a3), gsc, g_acc[0]);
        g_acc[1] = fma(qd_dot16(v0, v1, v2, v3, b0, b1, b2, b3), gsc, g_acc[1]);
        qd_nvfp4_decode16(qd_load_u32(uw, wb), qd_load_u32(uw, wb + 4u), v0, v1, v2, v3);
        float usc = E4M3_LUT[us[s_row_bytes + gr]];
        u_acc[0] = fma(qd_dot16(v0, v1, v2, v3, a0, a1, a2, a3), usc, u_acc[0]);
        u_acc[1] = fma(qd_dot16(v0, v1, v2, v3, b0, b1, b2, b3), usc, u_acc[1]);
      }
    } else {
      for (uint gr = slane; gr < groups; gr += 16u) {
        uint start = gr << 4;
        ulong wb = w_row_bytes + ulong(gr) * 8u;
        float4 gv0, gv1, gv2, gv3;
        qd_nvfp4_decode16(qd_load_u32(gw, wb), qd_load_u32(gw, wb + 4u), gv0, gv1, gv2, gv3);
        float gsc = E4M3_LUT[gs[s_row_bytes + gr]];
        float4 uv0, uv1, uv2, uv3;
        qd_nvfp4_decode16(qd_load_u32(uw, wb), qd_load_u32(uw, wb + 4u), uv0, uv1, uv2, uv3);
        float usc = E4M3_LUT[us[s_row_bytes + gr]];
        for (uint t = 0; t < m; ++t) {
          device const B *xt = xp[t] + start;
          float4 x0 = float4(*(device const B4 *)(xt));
          float4 x1 = float4(*(device const B4 *)(xt + 4u));
          float4 x2 = float4(*(device const B4 *)(xt + 8u));
          float4 x3 = float4(*(device const B4 *)(xt + 12u));
          g_acc[t] = fma(qd_dot16(gv0, gv1, gv2, gv3, x0, x1, x2, x3), gsc, g_acc[t]);
          u_acc[t] = fma(qd_dot16(uv0, uv1, uv2, uv3, x0, x1, x2, x3), usc, u_acc[t]);
        }
      }
    }
    for (uint t = 0; t < m; ++t) {
      float gv = qd_sub16_sum(g_acc[t]) * gs2_e;
      float uv = qd_sub16_sum(u_acc[t]) * us2_e;
      if (!slane)
        mid[ulong(slots[t]) * I + o] = B(qd_glu_act(gv, uv, act_mode));
    }
  }
}

// Compact active-expert small-batch (rows=2..8) NVFP4 down projection:
// 8-lane quarter-SG (0% idle lanes for I=1152 -> 72/8=9!), 16 ch/TG at width=128.
// p: H, I, E. Grid: ((H + 15) / 16, min(E, rows*top_k), 1), width 128.
kernel void quant_moe_nvfp4_down_grouped_small(
    device const B *mid, device const uint *offsets,
    device const uint *sorted_slots, device const uint *active_experts,
    device const uchar *dw, device const uchar *ds, device const float *ds2,
    device B *slot_out, PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1], E = p[2];
  uint expert = active_experts[g.y];
  if (expert >= E)
    return;
  uint begin = offsets[expert], end = offsets[expert + 1u];
  if (begin >= end)
    return;
  uint qtr = lane >> 3;
  uint qlane = lane & 7u;
  uint o = g.x * 16u + sg * 4u + qtr;
  if (o >= H)
    return;

  uint groups = I >> 4;
  ulong w_row_bytes = (ulong(expert) * H + o) * (I >> 1);
  ulong s_row_bytes = (ulong(expert) * H + o) * groups;
  float ds2_e = ds2[expert];

  for (uint base = begin; base < end; base += 4u) {
    uint m = min(4u, end - base);
    uint slots[4];
    device const B *mp[4];
    for (uint t = 0; t < m; ++t) {
      slots[t] = sorted_slots[base + t];
      mp[t] = mid + ulong(slots[t]) * I;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (m == 1u) {
      device const B *m0p = mp[0];
      for (uint gr = qlane; gr < groups; gr += 8u) {
        uint start = gr << 4;
        float4 m0 = float4(*(device const B4 *)(m0p + start));
        float4 m1 = float4(*(device const B4 *)(m0p + start + 4u));
        float4 m2 = float4(*(device const B4 *)(m0p + start + 8u));
        float4 m3 = float4(*(device const B4 *)(m0p + start + 12u));
        ulong wb = w_row_bytes + ulong(gr) * 8u;
        uint w0 = qd_load_u32(dw, wb), w1 = qd_load_u32(dw, wb + 4u);
        float sc = E4M3_LUT[ds[s_row_bytes + gr]];
        acc[0] = fma(qd_nvfp4_dot16(w0, w1, m0, m1, m2, m3), sc, acc[0]);
      }
    } else if (m == 2u) {
      device const B *mp0 = mp[0], *mp1 = mp[1];
      for (uint gr = qlane; gr < groups; gr += 8u) {
        uint start = gr << 4;
        ulong wb = w_row_bytes + ulong(gr) * 8u;
        float4 v0, v1, v2, v3;
        qd_nvfp4_decode16(qd_load_u32(dw, wb), qd_load_u32(dw, wb + 4u), v0, v1, v2, v3);
        float sc = E4M3_LUT[ds[s_row_bytes + gr]];
        float4 a0 = float4(*(device const B4 *)(mp0 + start));
        float4 a1 = float4(*(device const B4 *)(mp0 + start + 4u));
        float4 a2 = float4(*(device const B4 *)(mp0 + start + 8u));
        float4 a3 = float4(*(device const B4 *)(mp0 + start + 12u));
        acc[0] = fma(qd_dot16(v0, v1, v2, v3, a0, a1, a2, a3), sc, acc[0]);
        float4 b0 = float4(*(device const B4 *)(mp1 + start));
        float4 b1 = float4(*(device const B4 *)(mp1 + start + 4u));
        float4 b2 = float4(*(device const B4 *)(mp1 + start + 8u));
        float4 b3 = float4(*(device const B4 *)(mp1 + start + 12u));
        acc[1] = fma(qd_dot16(v0, v1, v2, v3, b0, b1, b2, b3), sc, acc[1]);
      }
    } else {
      for (uint gr = qlane; gr < groups; gr += 8u) {
        uint start = gr << 4;
        ulong wb = w_row_bytes + ulong(gr) * 8u;
        float4 v0, v1, v2, v3;
        qd_nvfp4_decode16(qd_load_u32(dw, wb), qd_load_u32(dw, wb + 4u), v0, v1, v2, v3);
        float sc = E4M3_LUT[ds[s_row_bytes + gr]];
        for (uint t = 0; t < m; ++t) {
          device const B *mt = mp[t] + start;
          float4 m0 = float4(*(device const B4 *)(mt));
          float4 m1 = float4(*(device const B4 *)(mt + 4u));
          float4 m2 = float4(*(device const B4 *)(mt + 8u));
          float4 m3 = float4(*(device const B4 *)(mt + 12u));
          acc[t] = fma(qd_dot16(v0, v1, v2, v3, m0, m1, m2, m3), sc, acc[t]);
        }
      }
    }
    for (uint t = 0; t < m; ++t) {
      float v = qd_sub8_sum(acc[t]) * ds2_e;
      if (!qlane)
        slot_out[ulong(slots[t]) * H + o] = B(v);
    }
  }
}

// ---- 4. Shared MXFP8 (g=32, FP8 E4M3FN + UE8M0) MoE Decode -----------------

// Single-token (rows=1) MXFP8 gate+up+activation:
// 8-lane quarter-SG (0% idle for H=2304 -> 72/8=9!), 16 ch/TG at width=128.
// p: H, I, top_k, act_mode. Grid: ((I + 15) / 16, top_k, 1), width 128.
kernel void quant_moe_mxfp8_glu_r1(device const B *x, device const uint *ids,
                                   device const uchar *gw, device const uchar *gs,
                                   device const uchar *uw, device const uchar *us,
                                   device B *mid, PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1], act_mode = p[3];
  uint qtr = lane >> 3;
  uint qlane = lane & 7u;
  uint o = g.x * 16u + sg * 4u + qtr;
  if (o >= I)
    return;
  uint slot = g.y;
  uint expert = ids[slot];

  uint groups = H >> 5;
  ulong w_row_bytes = (ulong(expert) * I + o) * H;
  ulong s_row_bytes = (ulong(expert) * I + o) * groups;

  float g_acc = 0.0f, u_acc = 0.0f;
  for (uint gr = qlane; gr < groups; gr += 8u) {
    uint start = gr << 5;
    ulong wb = w_row_bytes + start;
    float gsc = qd_decode_ue8m0(gs[s_row_bytes + gr]);
    float usc = qd_decode_ue8m0(us[s_row_bytes + gr]);
    float gd = 0.0f, ud = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 32u; j += 4u) {
      float4 xv = float4(*(device const B4 *)(x + start + j));
      gd = qd_fp8_dot4(qd_load_u32(gw, wb + j), xv, gd);
      ud = qd_fp8_dot4(qd_load_u32(uw, wb + j), xv, ud);
    }
    g_acc = fma(gd, gsc, g_acc);
    u_acc = fma(ud, usc, u_acc);
  }
  g_acc = qd_sub8_sum(g_acc);
  u_acc = qd_sub8_sum(u_acc);
  if (!qlane)
    mid[ulong(slot) * I + o] = B(qd_glu_act(g_acc, u_acc, act_mode));
}

// Single-token (rows=1) parallel 8-expert MXFP8 down projection -> slot_out:
// 8-lane quarter-SG (0% idle for I=1152 -> 72/8=9!), 16 ch/TG at width=128.
// p: H, I, top_k. Grid: ((H + 15) / 16, top_k, 1), width 128.
kernel void quant_moe_mxfp8_down_r1(device const B *mid, device const uint *ids,
                                    device const uchar *dw,
                                    device const uchar *ds,
                                    device B *slot_out, PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1];
  uint qtr = lane >> 3;
  uint qlane = lane & 7u;
  uint o = g.x * 16u + sg * 4u + qtr;
  if (o >= H)
    return;
  uint slot = g.y;
  uint expert = ids[slot];
  uint groups = I >> 5;
  uint hgroups = I >> 4;
  ulong w_row_bytes = (ulong(expert) * H + o) * I;
  ulong s_row_bytes = (ulong(expert) * H + o) * groups;
  device const B *mp = mid + ulong(slot) * I;

  float acc = 0.0f;
  for (uint hg = qlane; hg < hgroups; hg += 8u) {
    uint start = hg << 4;
    ulong wb = w_row_bytes + start;
    float sc = qd_decode_ue8m0(ds[s_row_bytes + (hg >> 1)]);
    float d = 0.0f;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 16u; j += 4u) {
      float4 mv = float4(*(device const B4 *)(mp + start + j));
      d = qd_fp8_dot4(qd_load_u32(dw, wb + j), mv, d);
    }
    acc = fma(d, sc, acc);
  }
  float v = qd_sub8_sum(acc);
  if (!qlane)
    slot_out[ulong(slot) * H + o] = B(v);
}

// Single-token (rows=1) MXFP8 down projection + weighted combine (zero-scratch option):
kernel void quant_moe_mxfp8_down_combine_r1(device const B *mid,
                                            device const uint *ids,
                                            device const float *weights,
                                            device const uchar *dw,
                                            device const uchar *ds,
                                            device B *out, PARAM, GROUP, SG,
                                            LANE) {
  uint H = p[0], I = p[1], top_k = p[2];
  uint qtr = lane >> 3;
  uint qlane = lane & 7u;
  uint o = g.x * 16u + sg * 4u + qtr;
  if (o >= H)
    return;
  uint groups = I >> 5;
  uint hgroups = I >> 4;
  float total = 0.0f;

  for (uint k = 0; k < top_k; ++k) {
    uint expert = ids[k];
    float wt = weights[k];
    ulong w_row_bytes = (ulong(expert) * H + o) * I;
    ulong s_row_bytes = (ulong(expert) * H + o) * groups;
    device const B *mp = mid + ulong(k) * I;
    float acc = 0.0f;
    for (uint hg = qlane; hg < hgroups; hg += 8u) {
      uint start = hg << 4;
      ulong wb = w_row_bytes + start;
      float sc = qd_decode_ue8m0(ds[s_row_bytes + (hg >> 1)]);
      float d = 0.0f;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 16u; j += 4u) {
        float4 mv = float4(*(device const B4 *)(mp + start + j));
        d = qd_fp8_dot4(qd_load_u32(dw, wb + j), mv, d);
      }
      acc = fma(d, sc, acc);
    }
    float ev = float(B(qd_sub8_sum(acc)));
    total = fma(ev, wt, total);
  }
  if (!qlane)
    out[o] = B(total);
}

// Compact active-expert small-batch (rows=2..8) MXFP8 gate+up+activation:
// 8-lane quarter-SG (0% idle for H=2304 -> 72/8=9!), hoisted FP8 LUT decode.
// p: H, I, top_k, act_mode, E. Grid: ((I + 15) / 16, min(E, rows*top_k), 1), width 128.
kernel void quant_moe_mxfp8_glu_grouped_small(
    device const B *x, device const uint *offsets,
    device const uint *sorted_slots, device const uint *active_experts,
    device const uchar *gw, device const uchar *gs, device const uchar *uw,
    device const uchar *us, device B *mid, PARAM, GROUP, SG, LANE) {
  uint H = p[0], I = p[1], top_k = p[2], act_mode = p[3], E = p[4];
  uint expert = active_experts[g.y];
  if (expert >= E)
    return;
  uint begin = offsets[expert], end = offsets[expert + 1u];
  if (begin >= end)
    return;
  uint qtr = lane >> 3;
  uint qlane = lane & 7u;
  uint o = g.x * 16u + sg * 4u + qtr;
  if (o >= I)
    return;

  uint groups = H >> 5;
  ulong w_row_bytes = (ulong(expert) * I + o) * H;
  ulong s_row_bytes = (ulong(expert) * I + o) * groups;

  for (uint base = begin; base < end; base += 4u) {
    uint m = min(4u, end - base);
    uint slots[4];
    device const B *xp[4];
    for (uint t = 0; t < m; ++t) {
      slots[t] = sorted_slots[base + t];
      xp[t] = x + ulong(slots[t] / top_k) * H;
    }
    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint gr = qlane; gr < groups; gr += 8u) {
      uint start = gr << 5;
      ulong wb = w_row_bytes + start;
      float gsc = qd_decode_ue8m0(gs[s_row_bytes + gr]);
      float usc = qd_decode_ue8m0(us[s_row_bytes + gr]);
      float gd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float ud[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma clang loop unroll(full)
      for (uint j = 0; j < 32u; j += 4u) {
        float4 gwv = qd_fp8_decode4(qd_load_u32(gw, wb + j));
        float4 uwv = qd_fp8_decode4(qd_load_u32(uw, wb + j));
        for (uint t = 0; t < m; ++t) {
          float4 xv = float4(*(device const B4 *)(xp[t] + start + j));
          gd[t] = fma(gwv.x, xv.x, fma(gwv.y, xv.y, fma(gwv.z, xv.z, fma(gwv.w, xv.w, gd[t]))));
          ud[t] = fma(uwv.x, xv.x, fma(uwv.y, xv.y, fma(uwv.z, xv.z, fma(uwv.w, xv.w, ud[t]))));
        }
      }
      for (uint t = 0; t < m; ++t) {
        g_acc[t] = fma(gd[t], gsc, g_acc[t]);
        u_acc[t] = fma(ud[t], usc, u_acc[t]);
      }
    }
    for (uint t = 0; t < m; ++t) {
      float gv = qd_sub8_sum(g_acc[t]);
      float uv = qd_sub8_sum(u_acc[t]);
      if (!qlane)
        mid[ulong(slots[t]) * I + o] = B(qd_glu_act(gv, uv, act_mode));
    }
  }
}

// Compact active-expert small-batch (rows=2..8) MXFP8 down projection:
// 8-lane quarter-SG (0% idle for I=1152 -> 72/8=9!), hoisted FP8 LUT decode.
// p: H, I, E. Grid: ((H + 15) / 16, min(E, rows*top_k), 1), width 128.
kernel void quant_moe_mxfp8_down_grouped_small(
    device const B *mid, device const uint *offsets,
    device const uint *sorted_slots, device const uint *active_experts,
    device const uchar *dw, device const uchar *ds, device B *slot_out, PARAM,
    GROUP, SG, LANE) {
  uint H = p[0], I = p[1], E = p[2];
  uint expert = active_experts[g.y];
  if (expert >= E)
    return;
  uint begin = offsets[expert], end = offsets[expert + 1u];
  if (begin >= end)
    return;
  uint qtr = lane >> 3;
  uint qlane = lane & 7u;
  uint o = g.x * 16u + sg * 4u + qtr;
  if (o >= H)
    return;

  uint groups = I >> 5;
  uint hgroups = I >> 4;
  ulong w_row_bytes = (ulong(expert) * H + o) * I;
  ulong s_row_bytes = (ulong(expert) * H + o) * groups;

  for (uint base = begin; base < end; base += 4u) {
    uint m = min(4u, end - base);
    uint slots[4];
    device const B *mp[4];
    for (uint t = 0; t < m; ++t) {
      slots[t] = sorted_slots[base + t];
      mp[t] = mid + ulong(slots[t]) * I;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint hg = qlane; hg < hgroups; hg += 8u) {
      uint start = hg << 4;
      ulong wb = w_row_bytes + start;
      float sc = qd_decode_ue8m0(ds[s_row_bytes + (hg >> 1)]);
      float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma clang loop unroll(full)
      for (uint j = 0; j < 16u; j += 4u) {
        float4 dwv = qd_fp8_decode4(qd_load_u32(dw, wb + j));
        for (uint t = 0; t < m; ++t) {
          float4 mv = float4(*(device const B4 *)(mp[t] + start + j));
          d[t] = fma(dwv.x, mv.x, fma(dwv.y, mv.y, fma(dwv.z, mv.z, fma(dwv.w, mv.w, d[t]))));
        }
      }
      for (uint t = 0; t < m; ++t)
        acc[t] = fma(d[t], sc, acc[t]);
    }
    for (uint t = 0; t < m; ++t) {
      float v = qd_sub8_sum(acc[t]);
      if (!qlane)
        slot_out[ulong(slots[t]) * H + o] = B(v);
    }
  }
}

// ---- 5. 8-Byte (B4) Aligned BF16 Small-Batch Linear & SwiGLU ---------------
// Safe for zero-copy mmap of 8-byte-aligned BF16 safetensors (e.g. DSpark).
// Grid: ((N + 7) / 8, (M + 7) / 8, 1), width 128. p: K, N, M.
kernel void quant_bf16_linear_small(device const B *x, device const B *w,
                                    device B *y, PARAM, GROUP, SG, LANE) {
  uint K = p[0], N = p[1], M = p[2];
  uint col0 = g.x * 8u + sg * 2u;
  uint row0 = g.y * 8u;
  uint rows = min(8u, M > row0 ? M - row0 : 0u);
  if (!rows || col0 >= N)
    return;
  bool has1 = (col0 + 1u) < N;
  device const B *wr0 = w + ulong(col0) * K;
  device const B *wr1 = has1 ? (wr0 + K) : wr0;

  float a0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float a1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  if (rows == 8u) {
    for (uint k = lane * 8u; k < K; k += 256u) {
      float4 u0 = float4(*(device const B4 *)(wr0 + k));
      float4 u1 = float4(*(device const B4 *)(wr0 + k + 4u));
      float4 v0 = float4(*(device const B4 *)(wr1 + k));
      float4 v1 = float4(*(device const B4 *)(wr1 + k + 4u));
#pragma clang loop unroll(full)
      for (uint r = 0; r < 8u; ++r) {
        device const B *xr = x + ulong(row0 + r) * K + k;
        float4 x0 = float4(*(device const B4 *)(xr));
        float4 x1 = float4(*(device const B4 *)(xr + 4u));
        a0[r] = fma(x0.x, u0.x, fma(x0.y, u0.y, fma(x0.z, u0.z, fma(x0.w, u0.w,
                fma(x1.x, u1.x, fma(x1.y, u1.y, fma(x1.z, u1.z, fma(x1.w, u1.w, a0[r]))))))));
        a1[r] = fma(x0.x, v0.x, fma(x0.y, v0.y, fma(x0.z, v0.z, fma(x0.w, v0.w,
                fma(x1.x, v1.x, fma(x1.y, v1.y, fma(x1.z, v1.z, fma(x1.w, v1.w, a1[r]))))))));
      }
    }
  } else {
    for (uint k = lane * 8u; k < K; k += 256u) {
      float4 u0 = float4(*(device const B4 *)(wr0 + k));
      float4 u1 = float4(*(device const B4 *)(wr0 + k + 4u));
      float4 v0 = float4(*(device const B4 *)(wr1 + k));
      float4 v1 = float4(*(device const B4 *)(wr1 + k + 4u));
      for (uint r = 0; r < rows; ++r) {
        device const B *xr = x + ulong(row0 + r) * K + k;
        float4 x0 = float4(*(device const B4 *)(xr));
        float4 x1 = float4(*(device const B4 *)(xr + 4u));
        a0[r] = fma(x0.x, u0.x, fma(x0.y, u0.y, fma(x0.z, u0.z, fma(x0.w, u0.w,
                fma(x1.x, u1.x, fma(x1.y, u1.y, fma(x1.z, u1.z, fma(x1.w, u1.w, a0[r]))))))));
        a1[r] = fma(x0.x, v0.x, fma(x0.y, v0.y, fma(x0.z, v0.z, fma(x0.w, v0.w,
                fma(x1.x, v1.x, fma(x1.y, v1.y, fma(x1.z, v1.z, fma(x1.w, v1.w, a1[r]))))))));
      }
    }
  }
  for (uint r = 0; r < rows; ++r) {
    float s0 = simd_sum(a0[r]), s1 = simd_sum(a1[r]);
    if (!lane) {
      y[ulong(row0 + r) * N + col0] = B(s0);
      if (has1)
        y[ulong(row0 + r) * N + col0 + 1u] = B(s1);
    }
  }
}

// 8-byte aligned fused BF16 SwiGLU: silu(X @ Wg^T) * (X @ Wu^T).
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), width 128. p: K, N, M.
kernel void quant_bf16_glu_small(device const B *x, device const B *wg,
                                 device const B *wu, device B *y, PARAM, GROUP,
                                 SG, LANE) {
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

  if (rows == 8u) {
    for (uint k = lane * 8u; k < K; k += 256u) {
      float4 g0 = float4(*(device const B4 *)(wgr + k));
      float4 g1 = float4(*(device const B4 *)(wgr + k + 4u));
      float4 u0 = float4(*(device const B4 *)(wur + k));
      float4 u1 = float4(*(device const B4 *)(wur + k + 4u));
#pragma clang loop unroll(full)
      for (uint r = 0; r < 8u; ++r) {
        device const B *xr = x + ulong(row0 + r) * K + k;
        float4 x0 = float4(*(device const B4 *)(xr));
        float4 x1 = float4(*(device const B4 *)(xr + 4u));
        ag[r] = fma(x0.x, g0.x, fma(x0.y, g0.y, fma(x0.z, g0.z, fma(x0.w, g0.w,
                fma(x1.x, g1.x, fma(x1.y, g1.y, fma(x1.z, g1.z, fma(x1.w, g1.w, ag[r]))))))));
        au[r] = fma(x0.x, u0.x, fma(x0.y, u0.y, fma(x0.z, u0.z, fma(x0.w, u0.w,
                fma(x1.x, u1.x, fma(x1.y, u1.y, fma(x1.z, u1.z, fma(x1.w, u1.w, au[r]))))))));
      }
    }
  } else {
    for (uint k = lane * 8u; k < K; k += 256u) {
      float4 g0 = float4(*(device const B4 *)(wgr + k));
      float4 g1 = float4(*(device const B4 *)(wgr + k + 4u));
      float4 u0 = float4(*(device const B4 *)(wur + k));
      float4 u1 = float4(*(device const B4 *)(wur + k + 4u));
      for (uint r = 0; r < rows; ++r) {
        device const B *xr = x + ulong(row0 + r) * K + k;
        float4 x0 = float4(*(device const B4 *)(xr));
        float4 x1 = float4(*(device const B4 *)(xr + 4u));
        ag[r] = fma(x0.x, g0.x, fma(x0.y, g0.y, fma(x0.z, g0.z, fma(x0.w, g0.w,
                fma(x1.x, g1.x, fma(x1.y, g1.y, fma(x1.z, g1.z, fma(x1.w, g1.w, ag[r]))))))));
        au[r] = fma(x0.x, u0.x, fma(x0.y, u0.y, fma(x0.z, u0.z, fma(x0.w, u0.w,
                fma(x1.x, u1.x, fma(x1.y, u1.y, fma(x1.z, u1.z, fma(x1.w, u1.w, au[r]))))))));
      }
    }
  }
  for (uint r = 0; r < rows; ++r) {
    float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
    if (!lane)
      y[ulong(row0 + r) * N + col] = B((gv * qd_sigmoid(gv)) * uv);
  }
}

// 8-byte (B4) aligned coalesced 4-SG M5 Max NAX 16x32x16 BF16 linear (M <= 8):
// Safe for zero-copy 8B-aligned BF16 safetensors (DSpark/DFlash/MTP).
// 128 threads load 32 rows x 64 BF16 in 128-byte coalesced B4 transactions into
// double-buffered TG memory (1 barrier / 64 K elements); all 4 SGs run NAX MMA!
// p: K (%64==0), N, M (1..8). Grid: ((N + 31) / 32, 1, 1), width 128.
kernel void quant_bf16_linear_nax(device const B *x, device const B *w,
                                  device B *y, PARAM, GROUP,
                                  uint tid [[thread_index_in_threadgroup]], SG,
                                  LANE) {
  uint K = p[0], N = p[1], rows = min(p[2], 8u);
  uint col = g.x * 32u;
  if (col >= N || !rows)
    return;
#ifdef QD_MMA_TILES
  (void)tid;
  uint2 at = qd_block_coord(lane);
  uint c = col + sg * 8u + at.y;
  device const B *wr = w + ulong(min(c, N - 1u)) * K + at.x * 8u;
  device const B *xr0 = x + ulong(min(at.x, rows - 1u)) * K + at.y * 8u;
  device const B *xr1 = x + ulong(min(at.x + 1u, rows - 1u)) * K + at.y * 8u;

  simdgroup_float8x8 sum = simdgroup_float8x8(0.f);
  for (uint kbase = 0; kbase < K; kbase += 64u) {
    B4 w0 = *(device const B4 *)(wr + kbase);
    B4 w1 = *(device const B4 *)(wr + kbase + 4u);
    B4 w2 = *(device const B4 *)(wr + kbase + 8u);
    B4 w3 = *(device const B4 *)(wr + kbase + 12u);
    B4 x00 = *(device const B4 *)(xr0 + kbase);
    B4 x01 = *(device const B4 *)(xr0 + kbase + 4u);
    B4 x10 = *(device const B4 *)(xr1 + kbase);
    B4 x11 = *(device const B4 *)(xr1 + kbase + 4u);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      simdgroup_float8x8 wm, right;
      wm.thread_elements()[0] = float(j < 4u ? w0[j] : w1[j - 4u]);
      wm.thread_elements()[1] = float(j < 4u ? w2[j] : w3[j - 4u]);
      right.thread_elements()[0] = float(j < 4u ? x00[j] : x01[j - 4u]);
      right.thread_elements()[1] = float(j < 4u ? x10[j] : x11[j - 4u]);
      simdgroup_barrier(mem_flags::mem_none);
      simdgroup_multiply_accumulate(sum, wm, right, sum);
    }
  }
  if (c < N) {
    if (at.x < rows)
      y[ulong(at.x) * N + c] = B(sum.thread_elements()[0]);
    if (at.x + 1u < rows)
      y[ulong(at.x + 1u) * N + c] = B(sum.thread_elements()[1]);
  }
#else
  uint fm = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
  uint fn = (((lane >> 2) & 2u) | (lane & 1u)) * 4u;

  threadgroup B w_sh[2][32u * QD_NAX_STRIDE];
  constexpr auto spec = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) mma;
  auto left = mma.get_left_input_cooperative_tensor<B, B, float>();
  auto right = mma.get_right_input_cooperative_tensor<B, B, float>();
  auto acc = mpp_accumulator(mma, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i)
    acc[i] = 0.f;

  uint l_row = tid >> 4;   // 0..7
  uint l_k4 = tid & 15u;   // 0..15 (16 lanes x 8 B = 128 B cache line!)
  device const B *wr[4];
#pragma clang loop unroll(full)
  for (uint q = 0; q < 4u; ++q)
    wr[q] = w + ulong(min(col + q * 8u + l_row, N - 1u)) * K;

  uint ks = sg * 16u;
  bool row_valid = fm < rows;
  device const B *x_ptr = x + ulong(row_valid ? fm : 0u) * K;
  uint nsteps = K >> 6;

  for (uint st = 0; st < nsteps; ++st) {
    uint buf = st & 1u;
    uint kbase = st << 6;
#pragma clang loop unroll(full)
    for (uint q = 0; q < 4u; ++q) {
      B4 wv = *(device const B4 *)(wr[q] + kbase + l_k4 * 4u);
      *(threadgroup B4 *)(w_sh[buf] + (q * 8u + l_row) * QD_NAX_STRIDE + l_k4 * 4u) = wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    B4 lv = row_valid ? *(device const B4 *)(x_ptr + kbase + ks + fn) : B4(0);
    left[0] = lv.x; left[1] = lv.y; left[2] = lv.z; left[3] = lv.w;
    left[4] = B(0); left[5] = B(0); left[6] = B(0); left[7] = B(0);

    threadgroup const B *rp0 = w_sh[buf] + fm * QD_NAX_STRIDE + ks + fn;
    threadgroup const B *rp1 = rp0 + 8u * QD_NAX_STRIDE;
    threadgroup const B *rp2 = rp0 + 16u * QD_NAX_STRIDE;
    threadgroup const B *rp3 = rp0 + 24u * QD_NAX_STRIDE;
    B4 r0 = *(threadgroup const B4 *)rp0;
    B4 r1 = *(threadgroup const B4 *)rp1;
    B4 r2 = *(threadgroup const B4 *)rp2;
    B4 r3 = *(threadgroup const B4 *)rp3;
    right[0] = r0.x; right[1] = r0.y; right[2] = r0.z; right[3] = r0.w;
    right[4] = r1.x; right[5] = r1.y; right[6] = r1.z; right[7] = r1.w;
    right[8] = r2.x; right[9] = r2.y; right[10] = r2.z; right[11] = r2.w;
    right[12] = r3.x; right[13] = r3.y; right[14] = r3.z; right[15] = r3.w;

    mma.run(left, right, acc);
  }

  threadgroup float partial[3][32][8];
  if (sg) {
    partial[sg - 1u][lane][0] = acc[0];
    partial[sg - 1u][lane][1] = acc[1];
    partial[sg - 1u][lane][2] = acc[2];
    partial[sg - 1u][lane][3] = acc[3];
    partial[sg - 1u][lane][4] = acc[8];
    partial[sg - 1u][lane][5] = acc[9];
    partial[sg - 1u][lane][6] = acc[10];
    partial[sg - 1u][lane][7] = acc[11];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && row_valid) {
    float v[8] = {acc[0], acc[1], acc[2], acc[3], acc[8], acc[9], acc[10], acc[11]};
    for (uint z = 0; z < 3u; ++z) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8u; ++j)
        v[j] += partial[z][lane][j];
    }
    device B *orow = y + ulong(fm) * N;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      uint c0 = col + fn + j;
      uint c1 = col + 16u + fn + j;
      if (c0 < N)
        orow[c0] = B(v[j]);
      if (c1 < N)
        orow[c1] = B(v[4u + j]);
    }
  }
#endif
}

// 8-byte (B4) aligned coalesced 4-SG M5 Max NAX 16x32x16 BF16 SwiGLU (M <= 8):
// Loads X once and runs gate + up NAX MMAs in registers, then silu(gate) * up!
// p: K (%64==0), N, M (1..8). Grid: ((N + 31) / 32, 1, 1), width 128.
kernel void quant_bf16_glu_nax(device const B *x, device const B *wg,
                               device const B *wu, device B *y, PARAM, GROUP,
                               uint tid [[thread_index_in_threadgroup]], SG,
                               LANE) {
  uint K = p[0], N = p[1], rows = min(p[2], 8u);
  uint col = g.x * 32u;
  if (col >= N || !rows)
    return;
#ifdef QD_MMA_TILES
  (void)tid;
  uint2 at = qd_block_coord(lane);
  uint c = col + sg * 8u + at.y;
  ulong woff = ulong(min(c, N - 1u)) * K + at.x * 8u;
  device const B *wgr = wg + woff;
  device const B *wur = wu + woff;
  device const B *xr0 = x + ulong(min(at.x, rows - 1u)) * K + at.y * 8u;
  device const B *xr1 = x + ulong(min(at.x + 1u, rows - 1u)) * K + at.y * 8u;

  simdgroup_float8x8 ga = simdgroup_float8x8(0.f);
  simdgroup_float8x8 ua = simdgroup_float8x8(0.f);
  for (uint kbase = 0; kbase < K; kbase += 64u) {
    B4 g0 = *(device const B4 *)(wgr + kbase);
    B4 g1 = *(device const B4 *)(wgr + kbase + 4u);
    B4 g2 = *(device const B4 *)(wgr + kbase + 8u);
    B4 g3 = *(device const B4 *)(wgr + kbase + 12u);
    B4 u0 = *(device const B4 *)(wur + kbase);
    B4 u1 = *(device const B4 *)(wur + kbase + 4u);
    B4 u2 = *(device const B4 *)(wur + kbase + 8u);
    B4 u3 = *(device const B4 *)(wur + kbase + 12u);
    B4 x00 = *(device const B4 *)(xr0 + kbase);
    B4 x01 = *(device const B4 *)(xr0 + kbase + 4u);
    B4 x10 = *(device const B4 *)(xr1 + kbase);
    B4 x11 = *(device const B4 *)(xr1 + kbase + 4u);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      simdgroup_float8x8 gm, um, right;
      gm.thread_elements()[0] = float(j < 4u ? g0[j] : g1[j - 4u]);
      gm.thread_elements()[1] = float(j < 4u ? g2[j] : g3[j - 4u]);
      um.thread_elements()[0] = float(j < 4u ? u0[j] : u1[j - 4u]);
      um.thread_elements()[1] = float(j < 4u ? u2[j] : u3[j - 4u]);
      right.thread_elements()[0] = float(j < 4u ? x00[j] : x01[j - 4u]);
      right.thread_elements()[1] = float(j < 4u ? x10[j] : x11[j - 4u]);
      simdgroup_barrier(mem_flags::mem_none);
      simdgroup_multiply_accumulate(ga, gm, right, ga);
      simdgroup_multiply_accumulate(ua, um, right, ua);
    }
  }
  if (c < N) {
    float gv0 = ga.thread_elements()[0], uv0 = ua.thread_elements()[0];
    float gv1 = ga.thread_elements()[1], uv1 = ua.thread_elements()[1];
    if (at.x < rows)
      y[ulong(at.x) * N + c] = B((gv0 * qd_sigmoid(gv0)) * uv0);
    if (at.x + 1u < rows)
      y[ulong(at.x + 1u) * N + c] = B((gv1 * qd_sigmoid(gv1)) * uv1);
  }
#else
  uint fm = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
  uint fn = (((lane >> 2) & 2u) | (lane & 1u)) * 4u;

  threadgroup B wg_sh[32u * QD_NAX_STRIDE];
  threadgroup B wu_sh[32u * QD_NAX_STRIDE];
  constexpr auto spec = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) mma;
  auto left = mma.get_left_input_cooperative_tensor<B, B, float>();
  auto right = mma.get_right_input_cooperative_tensor<B, B, float>();
  auto ga = mpp_accumulator(mma, left, right);
  auto ua = mpp_accumulator(mma, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i) {
    ga[i] = 0.f;
    ua[i] = 0.f;
  }

  uint l_row = tid >> 4;
  uint l_k4 = tid & 15u;
  device const B *wgr[4], *wur[4];
#pragma clang loop unroll(full)
  for (uint q = 0; q < 4u; ++q) {
    ulong off = ulong(min(col + q * 8u + l_row, N - 1u)) * K;
    wgr[q] = wg + off;
    wur[q] = wu + off;
  }

  uint ks = sg * 16u;
  bool row_valid = fm < rows;
  device const B *x_ptr = x + ulong(row_valid ? fm : 0u) * K;
  uint nsteps = K >> 6;

  for (uint st = 0; st < nsteps; ++st) {
    uint kbase = st << 6;
#pragma clang loop unroll(full)
    for (uint q = 0; q < 4u; ++q) {
      uint dst_off = (q * 8u + l_row) * QD_NAX_STRIDE + l_k4 * 4u;
      *(threadgroup B4 *)(wg_sh + dst_off) = *(device const B4 *)(wgr[q] + kbase + l_k4 * 4u);
      *(threadgroup B4 *)(wu_sh + dst_off) = *(device const B4 *)(wur[q] + kbase + l_k4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    B4 lv = row_valid ? *(device const B4 *)(x_ptr + kbase + ks + fn) : B4(0);
    left[0] = lv.x; left[1] = lv.y; left[2] = lv.z; left[3] = lv.w;
    left[4] = B(0); left[5] = B(0); left[6] = B(0); left[7] = B(0);

    threadgroup const B *gp0 = wg_sh + fm * QD_NAX_STRIDE + ks + fn;
    B4 g0 = *(threadgroup const B4 *)gp0;
    B4 g1 = *(threadgroup const B4 *)(gp0 + 8u * QD_NAX_STRIDE);
    B4 g2 = *(threadgroup const B4 *)(gp0 + 16u * QD_NAX_STRIDE);
    B4 g3 = *(threadgroup const B4 *)(gp0 + 24u * QD_NAX_STRIDE);
    right[0] = g0.x; right[1] = g0.y; right[2] = g0.z; right[3] = g0.w;
    right[4] = g1.x; right[5] = g1.y; right[6] = g1.z; right[7] = g1.w;
    right[8] = g2.x; right[9] = g2.y; right[10] = g2.z; right[11] = g2.w;
    right[12] = g3.x; right[13] = g3.y; right[14] = g3.z; right[15] = g3.w;
    mma.run(left, right, ga);

    threadgroup const B *up0 = wu_sh + fm * QD_NAX_STRIDE + ks + fn;
    B4 u0 = *(threadgroup const B4 *)up0;
    B4 u1 = *(threadgroup const B4 *)(up0 + 8u * QD_NAX_STRIDE);
    B4 u2 = *(threadgroup const B4 *)(up0 + 16u * QD_NAX_STRIDE);
    B4 u3 = *(threadgroup const B4 *)(up0 + 24u * QD_NAX_STRIDE);
    right[0] = u0.x; right[1] = u0.y; right[2] = u0.z; right[3] = u0.w;
    right[4] = u1.x; right[5] = u1.y; right[6] = u1.z; right[7] = u1.w;
    right[8] = u2.x; right[9] = u2.y; right[10] = u2.z; right[11] = u2.w;
    right[12] = u3.x; right[13] = u3.y; right[14] = u3.z; right[15] = u3.w;
    mma.run(left, right, ua);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float pg[3][32][8];
  threadgroup float pu[3][32][8];
  if (sg) {
    pg[sg - 1u][lane][0] = ga[0];  pu[sg - 1u][lane][0] = ua[0];
    pg[sg - 1u][lane][1] = ga[1];  pu[sg - 1u][lane][1] = ua[1];
    pg[sg - 1u][lane][2] = ga[2];  pu[sg - 1u][lane][2] = ua[2];
    pg[sg - 1u][lane][3] = ga[3];  pu[sg - 1u][lane][3] = ua[3];
    pg[sg - 1u][lane][4] = ga[8];  pu[sg - 1u][lane][4] = ua[8];
    pg[sg - 1u][lane][5] = ga[9];  pu[sg - 1u][lane][5] = ua[9];
    pg[sg - 1u][lane][6] = ga[10]; pu[sg - 1u][lane][6] = ua[10];
    pg[sg - 1u][lane][7] = ga[11]; pu[sg - 1u][lane][7] = ua[11];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && row_valid) {
    float gv[8] = {ga[0], ga[1], ga[2], ga[3], ga[8], ga[9], ga[10], ga[11]};
    float uv[8] = {ua[0], ua[1], ua[2], ua[3], ua[8], ua[9], ua[10], ua[11]};
    for (uint z = 0; z < 3u; ++z) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8u; ++j) {
        gv[j] += pg[z][lane][j];
        uv[j] += pu[z][lane][j];
      }
    }
    device B *orow = y + ulong(fm) * N;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      uint c0 = col + fn + j;
      uint c1 = col + 16u + fn + j;
      if (c0 < N)
        orow[c0] = B((gv[j] * qd_sigmoid(gv[j])) * uv[j]);
      if (c1 < N)
        orow[c1] = B((gv[4u + j] * qd_sigmoid(gv[4u + j])) * uv[4u + j]);
    }
  }
#endif
}
