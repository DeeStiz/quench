#ifndef QUENCH_KV_Q8_H
#define QUENCH_KV_Q8_H
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

// Symmetric Q8_0 (group-32 signed int8 with FP16 scales) KV cache layout.
// General layout for any head_dim D (% 32 == 0):
//   bytes [0 .. D - 1]:          D signed int8_t codes
//   bytes [D .. D + D/16 - 1]:   D/32 FP16 scales (scales[g] = amax / 127.0f)
// D=128 -> 136 B (8-B aligned), D=256 -> 272 B (16-B aligned).
constant uint KV_Q8_ROW_BYTES = 272u;
constant uint KV_Q8_ROW_BYTES_D128 = 136u;

static inline constexpr uint kv_q8_row_bytes(uint D) {
  return D + (D >> 4);
}

static inline int8_t kv_q8_encode(float x, float inv_scale) {
  return int8_t(clamp(rint(x * inv_scale), -127.0f, 127.0f));
}

// Quantize a 128-channel vector across 32 SIMD lanes (4 channels/lane) into a
// 136-byte Q8_0 group-32 row (128 B codes + 8 B FP16 scales).
static inline void kv_q8_store_d128(device uchar *dst, uint lane,
                                    float x0, float x1, float x2, float x3) {
  float a = max(max(fabs(x0), fabs(x1)), max(fabs(x2), fabs(x3)));
  a = max(a, simd_shuffle_xor(a, 1));
  a = max(a, simd_shuffle_xor(a, 2));
  a = max(a, simd_shuffle_xor(a, 4));
  float sc = a > 0.0f ? a * (1.0f / 127.0f) : 0.0f;
  float inv = a > 0.0f ? (127.0f / a) : 0.0f;
  char4 q = char4(kv_q8_encode(x0, inv), kv_q8_encode(x1, inv),
                  kv_q8_encode(x2, inv), kv_q8_encode(x3, inv));
  *(device char4 *)(dst + lane * 4u) = q;
  if ((lane & 7u) == 0u)
    *(device half *)(dst + 128u + (lane >> 3) * 2u) = half(sc);
}

// Decode 4 channels at lane*4 of a D=128 Q8_0 row into float4.
static inline float4 kv_q8_load4_d128(device const uchar *row, uint lane) {
  char4 q = *(device const char4 *)(row + lane * 4u);
  float s = float(*(device const half *)(row + 128u + (lane >> 3) * 2u));
  return float4(q) * s;
}

// Decode 4 consecutive channels (aligned to 4) of a Q8_0 row into bfloat4.
static inline vec<bfloat, 4> kv_q8_load4_bf16(device const uchar *row, uint ch,
                                              uint D) {
  char4 q = *(device const char4 *)(row + ch);
  float s = float(*(device const half *)(row + D + (ch >> 5) * 2u));
  float4 f = float4(q) * s;
  return vec<bfloat, 4>(bfloat(f.x), bfloat(f.y), bfloat(f.z), bfloat(f.w));
}

// Decode 8 consecutive channels (8*w .. 8*w+7) of a D-channel Q8_0 row to F32.
static inline void kv_q8_decode8_f32(device const uchar *row, uint w, uint D,
                                     thread float4 &lo, thread float4 &hi) {
  char4 a = *(device const char4 *)(row + w * 8u);
  char4 b = *(device const char4 *)(row + w * 8u + 4u);
  float s = float(*(device const half *)(row + D + (w >> 2) * 2u));
  lo = float4(a) * s;
  hi = float4(b) * s;
}

// Decode 8 consecutive channels (aligned to 8) of a D-channel Q8_0 row to half8.
static inline vec<half, 8> kv_q8_load8_h(device const uchar *row, uint ch,
                                         uint D) {
  char4 a = *(device const char4 *)(row + ch);
  char4 b = *(device const char4 *)(row + ch + 4u);
  half s = *(device const half *)(row + D + (ch >> 5) * 2u);
  half4 ha = half4(a) * s;
  half4 hb = half4(b) * s;
  return vec<half, 8>(ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w);
}

#endif
