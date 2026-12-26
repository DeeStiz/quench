// Qwen4's routed experts in GGUF's Q3_K and Q2_K, read as the file stores them
// (docs/experiments.md, "3-bit GGUF experts"), and in the PRQ types proposed for
// it ("PRQ weights"). A trial for tools/gguf_experts.m, not part of the engine.
//
// Q3_K and Q2_K hold 256 weights in a block of 16 groups, each with its own scale.
// Bytes of a block:
//   Q3_K  32 third bits, 64 low bits, 12 scales, 2 of an FP16 factor d
//         weight = d * (scale - 32) * (code - 4)
//   Q2_K  16 scales and minimums, 64 codes, 2 of d, 2 of an FP16 factor m
//         weight = d * scale * code - m * minimum
// Code i of group j has its low bits in byte 32 * (j / 8) + 16 * (j % 2) + i, from
// bit 2 * (j / 2 % 4), and its third bit in byte 16 * (j % 2) + i, bit j / 2.
#include "../src/staged.metal"

struct Group {
  uint4 codes; // one in each byte
  float scale, bias;
  float4 four(uint i) const thread { return float4(as_type<uchar4>(codes[i])); }
};

// Blocks start on any even byte.
inline uint4 load16(device const uchar *at) {
  device const packed_ushort4 *p = (device const packed_ushort4 *)at;
  return uint4(as_type<uint2>(ushort4(p[0])), as_type<uint2>(ushort4(p[1])));
}

template <uint BITS> inline Group load_group(device const uchar *weights, uint index);

template <> inline Group load_group<3>(device const uchar *weights, uint index) {
  device const uchar *b = weights + index / 256 * 110;
  uint j = index / 16 % 16, pair = j / 2;
  uint4 low = load16(b + 32 + (j / 8) * 32 + (j & 1) * 16) >> (2 * (pair & 3));
  uint4 high = load16(b + (j & 1) * 16) >> pair;
  uint scale = ((b[96 + (j & 7)] >> (4 * (j / 8))) & 15) |
               (((b[104 + (j & 3)] >> (2 * (j / 4))) & 3) << 4);
  Group g;
  g.codes = (low & 0x03030303u) | ((high & 0x01010101u) << 2);
  g.scale = float(*(device const half *)(b + 108)) * (float(scale) - 32.0f);
  g.bias = -4.0f * g.scale;
  return g;
}

template <> inline Group load_group<2>(device const uchar *weights, uint index) {
  device const uchar *b = weights + index / 256 * 84;
  uint j = index / 16 % 16, scale = b[j];
  uint4 low = load16(b + 16 + (j / 8) * 32 + (j & 1) * 16) >> (j & 6);
  half2 factors = half2(*(device const packed_half2 *)(b + 80));
  Group g;
  g.codes = low & 0x03030303u;
  g.scale = float(factors.x) * float(scale & 15);
  g.bias = -float(factors.y) * float(scale >> 4);
  return g;
}

// PRQ (https://github.com/ggml-org/llama.cpp/pull/34992) stores seeds instead of
// codes. A block of 128 weights has an E4M3 scale for each group, then the seeds.
// One step of a random number generator turns a seed into 32 bits, which are eight
// E2M1 weights from the lowest nibble up:
//   1 bit   16-bit seeds, two generators for 8 weights each
//   2 bits  16-bit seeds for 8 weights
//   3 bits  12-bit seeds for 4 weights, from the low half of the 32 bits
constexpr uint prq(uint bits, uint group) { return 1000 * bits + group; }

// Two nibbles as codes of half a unit around 16. Working them out for every 16
// weights made a one-row decode step 2 to 18% slower.
constexpr Codebook<ushort, 256> prq_book() {
  Codebook<ushort, 256> book = {};
  const uint size[8] = {0, 1, 2, 3, 4, 6, 8, 12};
  for (uint i = 0; i < 256; ++i) {
    const uint a = size[i & 7], b = size[i >> 4 & 7];
    book.at[i] = ushort((i & 8 ? 16 - a : 16 + a) | (i & 128 ? 16 - b : 16 + b) << 8);
  }
  return book;
}
constexpr constant auto prq_pairs = prq_book();

// Eight nibbles in each half.
inline uint4 prq_codes(uint2 x) {
  uint4 n = uint4(x.x & 0xffff, x.x >> 16, x.y & 0xffff, x.y >> 16);
  return uint4(prq_pairs[n.x & 255], prq_pairs[n.y & 255], prq_pairs[n.z & 255],
               prq_pairs[n.w & 255]) |
         uint4(prq_pairs[n.x >> 8], prq_pairs[n.y >> 8], prq_pairs[n.z >> 8],
               prq_pairs[n.w >> 8]) << 16;
}

template <uint BITS, uint GROUP> inline Group load_prq(device const uchar *b, uint index) {
  constexpr uint scales = 128 / GROUP;
  b += index / 128 * (scales + 16 * BITS);
  uint j = index / 16 % 8, scale = b[j * scales / 8];
  b += scales + 2 * BITS * j; // at any byte
  uint2 x;
  if (BITS == 1) {
    uint s = as_type<ushort>(uchar2(*(device const packed_uchar2 *)b));
    x = s * uint2(1664525, 1103515245) + uint2(1013904223, 12345);
  } else if (BITS == 2) {
    x = uint2(as_type<ushort2>(uchar4(*(device const packed_uchar4 *)b))) * 1664525 + 1013904223;
  } else {
    uint3 p = uint3(*(device const packed_uchar3 *)b);
    uint3 q = uint3(*(device const packed_uchar3 *)(b + 3));
    uint4 s = uint4(p.x | p.y << 8, p.y >> 4 | p.z << 4, q.x | q.y << 8, q.y >> 4 | q.z << 4) & 4095;
    s = (s * 1664525 + 1013904223) & 0xffff;
    x = s.xz | s.yw << 16;
  }
  Group g;
  g.codes = prq_codes(x);
  // E4M3 has FP16's layout with fewer bits, and an exponent bias of 7 instead of 15.
  g.scale = 128 * float(as_type<half>(ushort((scale & 127) << 7 | (scale & 128) << 8)));
  g.bias = -16 * g.scale;
  return g;
}

struct Sixteen {
  float4 x[4];
  float total;
  Sixteen(device const B *at) {
    total = 0;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      x[i] = float4(*(device const B4 *)(at + 4 * i));
      total += dot(x[i], float4(1));
    }
  }
  float times(thread const Group &g) const thread {
    float sum = 0;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
      sum += dot(x[i], g.four(i));
    return fma(g.scale, sum, g.bias * total);
  }
};

#define PLACE                                                                  \
  uint3 g [[threadgroup_position_in_grid]],                                    \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]

// moe_routed_glu. Grid: (512 / 4, 8, rows), width 128.
template <uint BITS>
kernel void gguf_routed_glu(device const B *x, device const uchar *gate_w,
                            device const uchar *up_w, device const uint *ids,
                            device B *out, PLACE) {
  uint col = 4 * g.x + sg, slot = g.z * 8 + g.y;
  uint base = (ids[slot] * 512 + col) * 2048;
  x += g.z * 2048;
  float gate_sum = 0, up_sum = 0;
  for (uint start = lane * 16; start < 2048; start += 512) {
    Sixteen v(x + start);
    gate_sum += v.times(load_group<BITS>(gate_w, base + start));
    up_sum += v.times(load_group<BITS>(up_w, base + start));
  }
  B gate = B(simd_sum(gate_sum)), up = B(simd_sum(up_sum));
  if (!lane)
    out[slot * 512 + col] = B(gate * gate_probability(gate)) * up;
}

template <uint BITS>
inline B down_rank(device const B *x, device const uchar *w, uint expert, uint col,
                   uint lane) {
  uint index = (expert * 2048 + col) * 512 + lane * 16;
  return B(simd_sum(Sixteen(x).times(load_group<BITS>(w, index))));
}

// moe_routed_down_combine. Grid: (2048 / 4, rows, 1), width 128.
template <uint BITS>
kernel void gguf_routed_down(device const B *x, device const uchar *w,
                             device const uint *ids, device const B *weights,
                             device const B *shared_out, device B *out, PLACE) {
  uint col = 4 * g.x + sg, row = g.y;
  B sum = 0;
  for (uint j = 0; j < 8; ++j) {
    uint slot = row * 8 + j;
    B value = down_rank<BITS>(x + slot * 512 + lane * 16, w, ids[slot], col, lane);
    if (!lane)
      sum = B(sum + B(value * weights[slot]));
  }
  if (!lane)
    out[row * 2048 + col] = B(sum + shared_out[row * 2048 + col]);
}

// The six types of the proposal.
#define PRQ_TYPES(X)                                                           \
  X(prq1, 1, 128) X(prq2, 2, 128) X(prq2_g32, 2, 32) X(prq2_g16, 2, 16)        \
  X(prq3, 3, 128) X(prq3_g16, 3, 16)
#define X(NAME, BITS, GROUP)                                                   \
  template <> inline Group load_group<prq(BITS, GROUP)>(                       \
      device const uchar *weights, uint index) {                               \
    return load_prq<BITS, GROUP>(weights, index);                              \
  }
PRQ_TYPES(X)
#undef X

#define DECODE(NAME, BITS)                                                     \
  template [[host_name("glu_" #NAME)]] kernel void gguf_routed_glu<BITS>(      \
      device const B *, device const uchar *, device const uchar *,            \
      device const uint *, device B *, uint3, uint, uint);                     \
  template [[host_name("down_" #NAME)]] kernel void                            \
  gguf_routed_down<BITS>(device const B *, device const uchar *,               \
                         device const uint *, device const B *,                \
                         device const B *, device B *, uint3, uint, uint);
DECODE(q3k, 3)
DECODE(q2k, 2)
#define X(NAME, BITS, GROUP) DECODE(NAME, prq(BITS, GROUP))
PRQ_TYPES(X)
#undef X

// Prompts: the engine's own matrix-unit kernel, with another way to unpack 16
// weights. It has no other use for 2 and 3 bits, so those widths mean GGUF here.
#define PROMPT(NAME, BITS)                                                     \
  template <> struct Slice<BITS> { Group group; };                             \
  template <>                                                                  \
  inline Slice<BITS> fetch_slice<BITS, FileBF16>(                              \
      device const FileWord *codes, device const FileBF16 *,                   \
      device const FileBF16 *, uint index, uint) {                             \
    return {load_group<BITS>((device const uchar *)codes, index)};             \
  }                                                                            \
  template <>                                                                  \
  inline void stage_slice<BITS>(threadgroup B * dst,                           \
                                thread const Slice<BITS> &slice) {             \
    for (uint i = 0; i < 4; ++i)                                               \
      *(threadgroup B4 *)(dst + 4 * i) =                                       \
          B4(fma(slice.group.four(i), float4(slice.group.scale),               \
                 float4(slice.group.bias)));                                   \
  }                                                                            \
  template [[host_name("prompt_glu_" #NAME)]] kernel void                      \
  affine_staged_glu_dual32<BITS, BITS, false>(                                 \
      device const B *, device const FileWord *, device const FileBF16 *,      \
      device const FileBF16 *, device B *, device const uint *,                \
      device const uint *, device const FileWord *, device const FileBF16 *,   \
      device const FileBF16 *, device const uint *, constant uint *, uint3,    \
      uint, uint);
PROMPT(q3k, 3)
PROMPT(q2k, 2)
#define X(NAME, BITS, GROUP) PROMPT(NAME, prq(BITS, GROUP))
PRQ_TYPES(X)
#undef X
