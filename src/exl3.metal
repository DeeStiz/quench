// EXL3 projections on packed checkpoints. See docs/exl3.md for the layout.
#include <metal_stdlib>
using namespace metal;

#define PARAM constant uint *p [[buffer(15)]]
#define GRID uint3 g [[threadgroup_position_in_grid]]
#define TID uint t [[thread_index_in_threadgroup]]

// One Sylvester transform per block of 128. Normalize both transforms
// together on output. The first five butterflies stay within a SIMD group.
inline float hadamard128(float x, uint t, threadgroup float *block) {
  for (uint d = 1; d < 32; d *= 2) {
    float other = simd_shuffle_xor(x, ushort(d));
    x = t & d ? other - x : other + x;
  }
  block[t] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint j = t & 31;
  float a = block[j], b = block[j + 32], c = block[j + 64], d = block[j + 96];
  float lo = t & 32 ? a - b : a + b;
  float hi = t & 32 ? c - d : c + d;
  return t & 64 ? lo - hi : lo + hi;
}

kernel void exl3_input(device const bfloat *x, device const half *su, device float *rot,
                       PARAM, GRID, TID) {
  threadgroup float block[128];
  uint col = g.x * 128 + t;
  ulong i = ulong(g.y) * p[0] + col;
  rot[i] = hadamard128(float(x[i]) * float(su[col]), t, block);
}

kernel void exl3_output(device const float *product, device const half *sv, device bfloat *y,
                        PARAM, GRID, TID) {
  threadgroup float block[128];
  uint col = g.x * 128 + t;
  ulong i = ulong(g.y) * p[0] + col;
  y[i] = bfloat(hadamard128(product[i], t, block) * (1.0f / 128.0f) * float(sv[col]));
}

// The last 16 bits ending at 'end' in a circular, MSB-first stream of
// little-endian words. A window ending on a word boundary needs no next word.
inline uint window16(device const uint *tile, uint words, uint end) {
  uint j = end >> 5, shift = end & 31;
  uint v = tile[j ? j - 1 : words - 1];
  if (shift)
    v = (v << shift) | (tile[j] >> (32 - shift));
  return v & 65535;
}

inline float value16(uint i, uint book) {
  if (book == 2) { // mul1: one half-precision fused multiply-add
    uchar4 u = as_type<uchar4>(i * 0x83dcd12du);
    half h = half(1024u + uint(u.x) + u.y + u.z + u.w);
    return float(fma(h, as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931))));
  }
  uint v = book ? i * 0xcbac1fedu : i * 89226354u + 64248484u; // MCG or 3inst
  half2 pair = as_type<half2>((v & 0x8fff8fffu) ^ 0x3b603b60u);
  return float(half(pair.x + pair.y));
}

// One group per 16 output channels and row. A SIMD group walks every
// fourth input tile. Its lanes follow the checkpoint's fragment order:
// four adjacent lanes share two output channels, eight weights per lane.
// p: input width, output width, twice the bit rate, codebook.
kernel void exl3_product(device const float *rot, device const uint *packed, device float *out,
                         PARAM, GRID, TID, uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float2 parts[4][8];
  uint K = p[0], N = p[1], bits2 = p[2], words = 4 * bits2;
  float2 sum = 0.0f;
  for (uint k = sg; k < K / 16; k += 4) {
    device const uint *tile = packed + (ulong(k) * (N / 16) + g.x) * words;
    device const float *row = rot + ulong(g.y) * K + 16 * k + 2 * (lane & 3);
    for (uint j = 0; j < 4; ++j) {
      uint pos = lane * 8 + j + 1;
      uint a = window16(tile, words, pos * bits2 / 2);
      uint b = window16(tile, words, (pos + 4) * bits2 / 2);
      float x = row[(j & 1) + (j & 2) * 4];
      sum += x * float2(value16(a, p[3]), value16(b, p[3]));
    }
  }
  sum += simd_shuffle_xor(sum, 1);
  sum += simd_shuffle_xor(sum, 2);
  if ((lane & 3) == 0)
    parts[sg][lane / 4] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 8) {
    float2 v = (parts[0][t] + parts[1][t]) + (parts[2][t] + parts[3][t]);
    ulong off = ulong(g.y) * N + g.x * 16 + t;
    out[off] = v.x;
    out[off + 8] = v.y;
  }
}

// EXL3 exports can keep the embedding, tied head and some projections
// in FP16. Read them in place, keeping the shared decoder's BF16 activations.
kernel void decoder_f16_embed(device const uint *ids, device const half *w, device bfloat *y,
                              PARAM, GRID, TID) {
  uint col = g.x * 128 + t;
  if (col < p[0])
    y[ulong(g.y) * p[0] + col] = bfloat(float(w[ulong(ids[g.y]) * p[0] + col]));
}

kernel void decoder_f16_linear(device const bfloat *x, device const half *w, device bfloat *y,
                               PARAM, GRID, uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  uint K = p[0], N = p[1], col = g.x * 4 + sg;
  if (col >= N)
    return;
  float sum = 0.0f;
  for (uint k = lane; k < K; k += 32)
    sum += float(x[ulong(g.y) * K + k]) * float(w[ulong(col) * K + k]);
  sum = simd_sum(sum);
  if (!lane)
    y[ulong(g.y) * N + col] = bfloat(sum);
}
