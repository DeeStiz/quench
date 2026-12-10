#pragma once
#include <metal_stdlib>
using namespace metal;

// QAT-native NVFP4 E2M1 (group-16 with FP16 group scales) KV cache layout.
// One 256-channel KV head row occupies 160 bytes (16-byte aligned, 3.2x smaller
// than 512-byte BF16):
//   bytes [0 .. 127]:  32 uint32 words of 8 packed 4-bit FP4 E2M1 codes
//                      (word 2*g holds channels 16*g + 0..7;
//                       word 2*g+1 holds channels 16*g + 8..15).
//   bytes [128 .. 159]: 16 FP16 scales (scales[g] = amax / 6.0f).
constant uint NVFP4_ROW_BYTES = 160u;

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

static inline vec<half, 8> nvfp4_decode8_h(uint w, half hs) {
  half4 a = half4(NVFP4_PAIR[w & 255u], NVFP4_PAIR[(w >> 8) & 255u]) * hs;
  half4 b = half4(NVFP4_PAIR[(w >> 16) & 255u], NVFP4_PAIR[w >> 24]) * hs;
  return vec<half, 8>(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
}

static inline vec<bfloat, 4> nvfp4_decode4_bf16(uint w, float s) {
  half4 a = half4(NVFP4_PAIR[w & 255u], NVFP4_PAIR[(w >> 8) & 255u]) * half(s);
  return vec<bfloat, 4>(bfloat(a.x), bfloat(a.y), bfloat(a.z), bfloat(a.w));
}
