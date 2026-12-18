// NemoChonk routed-expert layout spike (docs/nemochonk.md#expert-layout).
// Not part of the engine. Latent MoE experts: up 768 -> 4096, the clamped
// squared ReLU, down 4096 -> 768, affine codes with BF16 scale and bias per
// 128 codes, each expert 2, 3 or 4 bits.
//
// Codes are read 32 at a time: 32 codes of B bits fill exactly B uint32 words
// in either layout, and every row starts on a word.
//   LAYOUT_B == 0: the pinned layout, one LSB-first bit stream per row.
//   LAYOUT_B == 1: 3-bit codes split per 32 codes into two words of 2-bit
//                  fields (low bits, LSB-first) and one word of high bits.
//                  2- and 4-bit codes are the same stream in both layouts.
#include <metal_stdlib>
using namespace metal;

#ifndef LAYOUT_B
#define LAYOUT_B 0
#endif

constant uint HID = 4096, LAT = 768, GROUP = 128;
constant uint REC = 5; // bits, up code word, up scale index, down code word, down scale index

struct Work {
  uint expert, first, count;
};

template <uint B> inline void decode32(device const uint *w, thread float *q) {
  uint ws[B];
#pragma clang loop unroll(full)
  for (uint k = 0; k < B; k++)
    ws[k] = w[k];
#if LAYOUT_B
  if (B == 3) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 32; i++)
      q[i] = float(((ws[i / 16] >> (2 * (i % 16))) & 3u) |
                   (((ws[2] >> i) & 1u) << 2));
    return;
  }
#endif
#pragma clang loop unroll(full)
  for (uint i = 0; i < 32; i++) {
    uint bit = i * B, k = bit / 32, sh = bit % 32;
    uint v = ws[k] >> sh;
    if (sh + B > 32)
      v |= ws[k + 1] << (32 - sh);
    q[i] = float(v & ((1u << B) - 1u));
  }
}

inline float bf(ushort h) { return as_type<float>(uint(h) << 16); }

inline float clamp_sq_relu(float v) {
  float t = 16.0f * precise::tanh(v * (1.0f / 16.0f));
  t = max(t, 0.0f);
  return t * t;
}

// Up: grid (HID / 16, works), 128 threads. A simdgroup takes four rows; eight
// lanes share a row and each reads three 32-code chunks of its 768.
template <uint B, uint N>
inline void up_body(device const float *x, device const uint *slot_token,
                    device const uint *rec, device const uint *codes,
                    device const ushort *sb, Work wk, device float *mid,
                    uint row, uint p) {
  uint per_row = LAT * B / 32, groups = LAT / GROUP;
  device const uint *wrow = codes + rec[1] + row * per_row;
  device const ushort *srow = sb + rec[2] + row * groups;
  device const ushort *brow = sb + rec[2] + HID * groups + row * groups;
  float acc[N];
#pragma clang loop unroll(full)
  for (uint t = 0; t < N; t++)
    acc[t] = 0.0f;
  for (uint c = p; c < LAT / 32; c += 8) {
    float q[32];
    decode32<B>(wrow + c * B, q);
    float s = bf(srow[c / 4]), b = bf(brow[c / 4]);
#pragma clang loop unroll(full)
    for (uint t = 0; t < N; t++) {
      if (N > 1 && t >= wk.count)
        break;
      device const float4 *xs =
          (device const float4 *)(x + slot_token[wk.first + t] * LAT + c * 32);
      float dot = 0.0f, tot = 0.0f;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8; j++) {
        float4 v = xs[j];
        dot = fma(q[4 * j], v.x, dot);
        dot = fma(q[4 * j + 1], v.y, dot);
        dot = fma(q[4 * j + 2], v.z, dot);
        dot = fma(q[4 * j + 3], v.w, dot);
        tot += (v.x + v.y) + (v.z + v.w);
      }
      acc[t] += fma(s, dot, b * tot);
    }
  }
#pragma clang loop unroll(full)
  for (uint t = 0; t < N; t++) {
    float v = acc[t];
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    if (p == 0 && (N == 1 || t < wk.count))
      mid[(wk.first + t) * HID + row] = clamp_sq_relu(v);
  }
}

template <uint N>
kernel void expert_up(device const float *x [[buffer(0)]],
                      device const uint *slot_token [[buffer(1)]],
                      device const uint *table [[buffer(2)]],
                      device const uint *codes [[buffer(3)]],
                      device const ushort *sb [[buffer(4)]],
                      device const Work *works [[buffer(5)]],
                      device float *mid [[buffer(6)]],
                      uint2 g [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  Work wk = works[g.y];
  device const uint *rec = table + wk.expert * REC;
  uint row = g.x * 16 + sg * 4 + lane / 8, p = lane % 8;
  switch (rec[0]) {
  case 2: up_body<2, N>(x, slot_token, rec, codes, sb, wk, mid, row, p); break;
  case 3: up_body<3, N>(x, slot_token, rec, codes, sb, wk, mid, row, p); break;
  case 4: up_body<4, N>(x, slot_token, rec, codes, sb, wk, mid, row, p); break;
  }
}

// Down: grid (LAT / 4, works), 128 threads. A simdgroup takes one row of 4096;
// each lane reads four 32-code chunks.
template <uint B, uint N>
inline void down_body(device const float *mid, device const uint *rec,
                      device const uint *codes, device const ushort *sb,
                      Work wk, device float *y, uint row, uint lane) {
  uint per_row = HID * B / 32, groups = HID / GROUP;
  device const uint *wrow = codes + rec[3] + row * per_row;
  device const ushort *srow = sb + rec[4] + row * groups;
  device const ushort *brow = sb + rec[4] + LAT * groups + row * groups;
  float acc[N];
#pragma clang loop unroll(full)
  for (uint t = 0; t < N; t++)
    acc[t] = 0.0f;
  for (uint c = lane; c < HID / 32; c += 32) {
    float q[32];
    decode32<B>(wrow + c * B, q);
    float s = bf(srow[c / 4]), b = bf(brow[c / 4]);
#pragma clang loop unroll(full)
    for (uint t = 0; t < N; t++) {
      if (N > 1 && t >= wk.count)
        break;
      device const float4 *xs =
          (device const float4 *)(mid + (wk.first + t) * HID + c * 32);
      float dot = 0.0f, tot = 0.0f;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8; j++) {
        float4 v = xs[j];
        dot = fma(q[4 * j], v.x, dot);
        dot = fma(q[4 * j + 1], v.y, dot);
        dot = fma(q[4 * j + 2], v.z, dot);
        dot = fma(q[4 * j + 3], v.w, dot);
        tot += (v.x + v.y) + (v.z + v.w);
      }
      acc[t] += fma(s, dot, b * tot);
    }
  }
#pragma clang loop unroll(full)
  for (uint t = 0; t < N; t++) {
    float v = simd_sum(acc[t]);
    if (lane == 0 && (N == 1 || t < wk.count))
      y[(wk.first + t) * LAT + row] = v;
  }
}

template <uint N>
kernel void expert_down(device const float *mid [[buffer(0)]],
                        device const uint *table [[buffer(2)]],
                        device const uint *codes [[buffer(3)]],
                        device const ushort *sb [[buffer(4)]],
                        device const Work *works [[buffer(5)]],
                        device float *y [[buffer(6)]],
                        uint2 g [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  Work wk = works[g.y];
  device const uint *rec = table + wk.expert * REC;
  uint row = g.x * 4 + sg;
  switch (rec[0]) {
  case 2: down_body<2, N>(mid, rec, codes, sb, wk, y, row, lane); break;
  case 3: down_body<3, N>(mid, rec, codes, sb, wk, y, row, lane); break;
  case 4: down_body<4, N>(mid, rec, codes, sb, wk, y, row, lane); break;
  }
}

template [[host_name("expert_up_1")]] kernel void expert_up<1>(
    device const float *, device const uint *, device const uint *,
    device const uint *, device const ushort *, device const Work *,
    device float *, uint2, uint, uint);
template [[host_name("expert_up_8")]] kernel void expert_up<8>(
    device const float *, device const uint *, device const uint *,
    device const uint *, device const ushort *, device const Work *,
    device float *, uint2, uint, uint);
template [[host_name("expert_down_1")]] kernel void expert_down<1>(
    device const float *, device const uint *, device const uint *,
    device const ushort *, device const Work *, device float *, uint2, uint,
    uint);
template [[host_name("expert_down_8")]] kernel void expert_down<8>(
    device const float *, device const uint *, device const uint *,
    device const ushort *, device const Work *, device float *, uint2, uint,
    uint);

// Dequantise every code of every expert as fma(code, scale, bias) in float32
// and fold the bit patterns into an order-free hash per matrix:
// sum(bits(v_i) * (i * 2654435761 + 1)) mod 2^32, i the flat index.
template <uint B>
inline uint hash_chunk(device const uint *codes, device const ushort *sb,
                       device const uint *rec, uint m, uint row, uint c) {
  uint cols = m ? HID : LAT, rows = m ? LAT : HID, groups = cols / GROUP;
  device const uint *w = codes + rec[m ? 3 : 1] + row * (cols * B / 32) + c * B;
  uint sbase = rec[m ? 4 : 2];
  float s = bf(sb[sbase + row * groups + c / 4]);
  float b = bf(sb[sbase + rows * groups + row * groups + c / 4]);
  float q[32];
  decode32<B>(w, q);
  uint h = 0;
  for (uint i = 0; i < 32; i++) {
    uint idx = row * cols + c * 32 + i;
    h += as_type<uint>(fma(q[i], s, b)) * (idx * 2654435761u + 1u);
  }
  return h;
}

kernel void expert_hash(device const uint *table [[buffer(2)]],
                        device const uint *codes [[buffer(3)]],
                        device const ushort *sb [[buffer(4)]],
                        device atomic_uint *hash [[buffer(6)]],
                        uint id [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint per_m = HID * (LAT / 32); // chunks per matrix, both matrices
  uint e = id / (2 * per_m), r = id % (2 * per_m), m = r / per_m;
  r %= per_m;
  uint cols = m ? HID : LAT, row = r / (cols / 32), c = r % (cols / 32);
  device const uint *rec = table + e * REC;
  uint h = 0;
  switch (rec[0]) {
  case 2: h = hash_chunk<2>(codes, sb, rec, m, row, c); break;
  case 3: h = hash_chunk<3>(codes, sb, rec, m, row, c); break;
  case 4: h = hash_chunk<4>(codes, sb, rec, m, row, c); break;
  }
  h = simd_sum(h);
  if (lane == 0)
    atomic_fetch_add_explicit(&hash[e * 2 + m], h, memory_order_relaxed);
}
