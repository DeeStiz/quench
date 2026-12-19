#ifndef QUENCH_NVFP4_H
#define QUENCH_NVFP4_H
#include <metal_stdlib>
using namespace metal;

// QAT-native NVFP4 E2M1 (group-16 with FP16 group scales) KV cache layout.
// General layout for any head_dim D (% 16 == 0):
//   bytes [0 .. D/2 - 1]:      D/8 uint32 words of 8 packed 4-bit FP4 E2M1 codes
//                              (word 2*g holds channels 16*g + 0..7;
//                               word 2*g+1 holds channels 16*g + 8..15).
//   bytes [D/2 .. 5*D/8 - 1]:  D/16 FP16 scales (scales[g] = amax / 6.0f).
// D=64 -> 40 B, D=128 -> 80 B (16-B aligned), D=256 -> 160 B (16-B aligned).
constant uint NVFP4_ROW_BYTES = 160u;
constant uint NVFP4_ROW_BYTES_D128 = 80u;

static inline constexpr uint nvfp4_row_bytes(uint D) {
  return (D >> 1) + (D >> 3);
}

// 256-entry byte-pair LUT (1 KiB, fits in L1C): maps 2 packed E2M1 nibbles
// (lo = byte & 15, hi = byte >> 4) to half2 in one 32-bit load.
#define NVFP4_ROW(HI)                                                          \
  half2(0.h, HI), half2(0.5h, HI), half2(1.h, HI), half2(1.5h, HI),            \
  half2(2.h, HI), half2(3.h, HI), half2(4.h, HI), half2(6.h, HI),              \
  half2(-0.h, HI), half2(-0.5h, HI), half2(-1.h, HI), half2(-1.5h, HI),        \
  half2(-2.h, HI), half2(-3.h, HI), half2(-4.h, HI), half2(-6.h, HI)

static constant half2 NVFP4_PAIR[256] = {
  NVFP4_ROW(0.h),  NVFP4_ROW(0.5h),  NVFP4_ROW(1.h),  NVFP4_ROW(1.5h),
  NVFP4_ROW(2.h),  NVFP4_ROW(3.h),   NVFP4_ROW(4.h),  NVFP4_ROW(6.h),
  NVFP4_ROW(-0.h), NVFP4_ROW(-0.5h), NVFP4_ROW(-1.h), NVFP4_ROW(-1.5h),
  NVFP4_ROW(-2.h), NVFP4_ROW(-3.h),  NVFP4_ROW(-4.h), NVFP4_ROW(-6.h)
};

#undef NVFP4_ROW

static inline uint nvfp4_encode(float x, float inv_scale) {
  float u = fabs(x) * inv_scale;
  uint c = uint(u >= 0.25f) + uint(u >= 0.75f) + uint(u >= 1.25f) +
           uint(u >= 1.75f) + uint(u >= 2.5f) + uint(u >= 3.5f) +
           uint(u >= 5.0f);
  return c | (x < 0.f ? 8u : 0u);
}

static inline void nvfp4_decode8_f32(uint w, float s, thread float4 &lo,
                                     thread float4 &hi) {
  half hs = half(s);
  half4 a = half4(NVFP4_PAIR[w & 255u], NVFP4_PAIR[(w >> 8) & 255u]) * hs;
  half4 b = half4(NVFP4_PAIR[(w >> 16) & 255u], NVFP4_PAIR[w >> 24]) * hs;
  lo = float4(a);
  hi = float4(b);
}

// Each nibble holds a sign, two exponent bits and one mantissa bit.
// Put the low three bits in the least significant exponent fields and
// the high mantissa bit of a half. Scaling by 2^14 corrects the exponent
// bias, including the E2M1 subnormal (0.5). Keep the scale multiply last.
static inline vec<half, 8> nvfp4_decode8_h(uint w, half hs) {
  vec<half, 8> values;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i) {
    uint pair = w >> (4 * i);
    uint bits = ((pair & 0x00070007u) << 9) | ((pair & 0x00080008u) << 12);
    half2 v = (as_type<half2>(bits) * half(16384)) * hs;
    values[i] = v.x;
    values[i + 4] = v.y;
  }
  return values;
}

static inline float4 nvfp4_decode4_f32(ushort w, half hs) {
  half4 a = half4(NVFP4_PAIR[w & 255u], NVFP4_PAIR[w >> 8]) * hs;
  return float4(a);
}

static inline vec<bfloat, 4> nvfp4_decode4_bf16(uint w, float s) {
  half4 a = half4(NVFP4_PAIR[w & 255u], NVFP4_PAIR[(w >> 8) & 255u]) * half(s);
  return vec<bfloat, 4>(bfloat(a.x), bfloat(a.y), bfloat(a.z), bfloat(a.w));
}

// Quantize a 128-channel vector distributed across 32 SIMD lanes (4 channels/lane)
// into an 80-byte NVFP4 E2M1 group-16 row (64 B codes + 16 B FP16 scales).
static inline void nvfp4_store_d128(device uchar *dst, uint lane,
                                    float x0, float x1, float x2, float x3) {
  float a = max(max(fabs(x0), fabs(x1)), max(fabs(x2), fabs(x3)));
  a = max(a, simd_shuffle_xor(a, 1));
  a = max(a, simd_shuffle_xor(a, 2));
  float sc = a > 0.0f ? a * (1.0f / 6.0f) : 0.0f;
  float inv = a > 0.0f ? (6.0f / a) : 0.0f;
  uint code = nvfp4_encode(x0, inv) |
              (nvfp4_encode(x1, inv) << 4u) |
              (nvfp4_encode(x2, inv) << 8u) |
              (nvfp4_encode(x3, inv) << 12u);
  *(device ushort *)(dst + lane * 2u) = ushort(code);
  if ((lane & 3u) == 0u)
    *(device half *)(dst + 64u + (lane >> 2) * 2u) = half(sc);
}

#endif
