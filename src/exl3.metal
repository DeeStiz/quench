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
  ulong i = ulong(g.y) * ((p[0] + 127u) & ~127u) + col;
  float dot = hadamard128(product[i], t, block);
  if (col < p[0])
    y[ulong(g.y) * p[0] + col] = bfloat(dot * (1.0f / 128.0f) * float(sv[col]));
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
inline void product16(device const float *rot, device const uint *packed, device float *out,
                      uint K, uint N, uint bits2, uint book, uint3 g, uint t,
                      threadgroup float2 (*parts)[8]) {
  uint lane = t & 31, sg = t / 32, words = 4 * bits2;
  float2 sum = 0.0f;
  for (uint k = sg; k < K / 16; k += 4) {
    device const uint *tile = packed + (ulong(k) * (N / 16) + g.x) * words;
    device const float *row = rot + ulong(g.y) * K + 16 * k + 2 * (lane & 3);
    for (uint j = 0; j < 4; ++j) {
      uint pos = lane * 8 + j + 1;
      uint a = window16(tile, words, pos * bits2 / 2);
      uint b = window16(tile, words, (pos + 4) * bits2 / 2);
      float x = row[(j & 1) + (j & 2) * 4];
      sum += x * float2(value16(a, book), value16(b, book));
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

kernel void exl3_product(device const float *rot, device const uint *packed, device float *out,
                         PARAM, GRID, TID) {
  threadgroup float2 parts[4][8];
  product16(rot, packed, out, p[0], p[1], p[2], p[3], g, t, parts);
}

// The Qwen adapters route eight experts per token. The gate and up projections share
// the token input, while down projects one distinct activation per selection.
kernel void exl3_expert_input(device const bfloat *x, device const half *su, device const uint *ids,
                              device float *rot, PARAM, GRID, TID) {
  threadgroup float block[128];
  uint K = p[0], col = g.x * 128 + t, row = p[1] ? g.y / 8 : g.y;
  float a = float(x[ulong(row) * K + col]) * float(su[ids[g.y] * K + col]);
  rot[ulong(g.y) * K + col] = hadamard128(a, t, block);
}

kernel void exl3_expert_product(device const float *rot, device const uint *packed,
                                device const uint *ids, device const uint *offsets,
                                device float *out, PARAM, GRID, TID) {
  threadgroup float2 parts[4][8];
  device const uint *entry = offsets + ids[g.y] * 3;
  product16(rot, packed + entry[0], out, p[0], p[1], entry[1], entry[2], g, t, parts);
}

kernel void exl3_expert_output(device const float *product, device const half *sv,
                               device const uint *ids, device bfloat *y, PARAM, GRID, TID) {
  threadgroup float block[128];
  uint N = p[0], col = g.x * 128 + t;
  ulong i = ulong(g.y) * N + col;
  float dot = hadamard128(product[i], t, block);
  y[i] = bfloat(dot * (1.0f / 128.0f) * float(sv[ids[g.y] * N + col]));
}

// Embedding rings use LSB-first symbols, unlike the matrix tiles. The
// current symbol occupies the low bits. Older symbols wrap around the row.
inline float ring_value(device const ushort *ring, uint bits, uint dim, uint t) {
  uint words = dim * bits / 16, state = 0;
  for (uint shift = 0, j = t; shift < 16; shift += bits, j = (j - 1) & (dim - 1)) {
    uint pos = j * bits, i = pos >> 4;
    uint window = uint(ring[1 + i]) | (uint(ring[i + 1 == words ? 1 : i + 2]) << 16);
    state |= ((window >> (pos & 15)) & ((1u << bits) - 1)) << shift;
  }
  return value16(state & 65535, 2) * float(as_type<half>(ring[0]));
}

kernel void exl3_ple(device const ushort *packed, device const half *bias, device bfloat *y,
                     PARAM, GRID, TID) {
  uint bits = p[0];
  float a = ring_value(packed + g.x * (1 + 8 * bits), bits, 128, t);
  y[g.x * 128 + t] = bfloat(a + float(bias[(g.x % 16) * 128 + t]));
}

kernel void exl3_embed_tokens(device const uint *ids, device const ushort *packed,
                              device const half *signs, device bfloat *y, PARAM, GRID, TID) {
  if (ids[g.y] == 0xffffffffu)
    return;
  threadgroup float blocks[2][128];
  threadgroup float joined[256];
  uint H = p[0], bits = p[1], copies = p[2], col = g.x * 256 + t;
  ulong group = ulong(ids[g.y]) * (H / 256) + g.x;
  float a = ring_value(packed + group * (1 + 16 * bits), bits, 256, t);
  joined[t] = hadamard128(a, t & 127, blocks[t / 128]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float b = joined[t & 127], c = joined[128 + (t & 127)];
  bfloat v = bfloat((t < 128 ? b + c : b - c) * (1.0f / 16.0f) * float(signs[col]));
  for (uint i = 0; i < copies; ++i)
    y[(ulong(g.y) * copies + i) * H + col] = v;
}

// EXL3 exports can keep the embedding, tied head and some projections
// in FP16. Read them in place, keeping the shared decoder's BF16 activations.
kernel void decoder_f16_embed(device const uint *ids, device const half *w, device bfloat *y,
                              PARAM, GRID, TID) {
  uint col = g.x * 128 + t;
  if (col < p[0] && ids[g.y] != 0xffffffffu)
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
