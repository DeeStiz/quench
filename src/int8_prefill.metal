// Prompt projections on 8-bit inputs (src/int8_prefill.h, docs/int8-prefill.md).
//
// A block of 256 inputs x is stored as signed codes c with one step d and one
// base b, x ~ d c + b. Over one weight group, with 4-bit codes q,
//
//   sum x w = scale (d sum c q + b sum q + offset sum x).
//
// The matrix units give sum c q as an exact 32-bit integer. sum x of the
// rounded inputs is stored beside the step, and sum q is counted while the
// codes are unpacked. Groups are added in FP32 and rounded to BF16 once.
//
// The units can read packed 4-bit codes, but multiply bytes from threadgroup
// memory faster. Inputs are stored in the order 0 2 4 6 1 3 5 7 within each
// eight, so that one mask and one shift unpack the weight codes to match.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "file_affine.h"

typedef bfloat B;
typedef vec<bfloat, 4> B4;

#define I8_P constant uint *p [[buffer(15)]]
#define I8_GROUP uint3 g [[threadgroup_position_in_grid]]

constant int I8_TILE = 64;     // rows and outputs of a tile
constant int I8_HALF = 128;    // inputs multiplied at a time, half a block
constant uint I8_STRIDE = 144; // bytes between two outputs' staged weights
constant int I8_G64 = 64;      // inputs in an MLX affine g64 block
constant uint I8_G64_STRIDE = 80; // bytes between two outputs' staged g64 weights

// Codes of x[M, K], and (step, base, sum) of each block. One SIMD group takes
// one block of one row. Rows past M repeat the last one, so a tile only
// multiplies what was written.
// p: K, unused, M. Grid (K / 256, M rounded up to 64, 1), width 32.
kernel void int8_pack(device const B *x, device int8_t *codes, device float4 *steps,
                      I8_P, I8_GROUP, uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], row = min(g.y, p[2] - 1u);
  device const B4 *v = (device const B4 *)(x + ulong(row) * K + g.x * 256u) + 2u * lane;
  float4 a = float4(v[0]), b = float4(v[1]), lo = min(a, b), hi = max(a, b);
  float least = simd_min(min(min(lo.x, lo.y), min(lo.z, lo.w)));
  float most = simd_max(max(max(hi.x, hi.y), max(hi.z, hi.w)));
  // The least input takes code -128 and the greatest 127. A block of one value
  // keeps a step it can divide by.
  float step = max(precise::divide(most - least, 255.0f), 0x1p-120f);
  float base = fma(128.0f, step, least), inverse = precise::divide(1.0f, step);
  int4 ca = int4(clamp(rint((a - base) * inverse), -128.0f, 127.0f));
  int4 cb = int4(clamp(rint((b - base) * inverse), -128.0f, 127.0f));
  ((device uint2 *)(codes + ulong(g.y) * K + g.x * 256u))[lane] =
      uint2(as_type<uint>(char4(int4(ca.xz, cb.xz))), as_type<uint>(char4(int4(ca.yw, cb.yw))));
  int4 c = ca + cb;
  int sum = simd_sum(c.x + c.y + c.z + c.w);
  if (!lane)
    steps[g.y * (K / 256u) + g.x] = float4(step, base, fma(step, float(sum), 256.0f * base), 0.0f);
}

static inline float i8_silu(float x) {
  return x >= 0.0f ? x / (1.0f + exp(-x)) : x * exp(x) / (1.0f + exp(x));
}

// Unpacks 64 weight codes and returns their sum. Sixteen codes in a byte's
// place reach 240.
static inline uint i8_unpack(thread const uint *from, threadgroup uint2 *to) {
  uint bytes = 0;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    uint2 codes = uint2(from[i], from[i] >> 4) & 0x0f0f0f0fu;
    to[i] = codes;
    bytes += codes.x + codes.y;
  }
  bytes = (bytes & 0x00ff00ffu) + ((bytes >> 8) & 0x00ff00ffu);
  return (bytes & 0xffffu) + (bytes >> 16);
}

// A tile of 64 rows by 64 outputs, by four SIMD groups. Each thread unpacks 64
// weight codes of one output, half a block ahead of the product that reads
// them. SWIGLU multiplies the result into silu(y), which is already there.
template <bool SWIGLU>
inline void int8_product(device const int8_t *codes, device const uint *w,
                         device const half *scale, device const half *offset,
                         device B *y, device const float4 *steps, constant uint *p, uint3 g,
                         uint tid, threadgroup uint2 *staged, threadgroup ushort *weight_sums,
                         threadgroup float (*tg_scale)[64], threadgroup float (*tg_offset)[64],
                         threadgroup float4 (*tg_steps)[64]) {
  constexpr uint COUNT = uint(I8_TILE * I8_TILE) / 128u; // sums a thread holds
  constexpr uint HALF = uint(I8_TILE) * I8_STRIDE / 8u;  // staged words per half
  const int K = p[0], N = p[1], M = p[2], blocks = K / 256;
  const int row = int(g.y) * I8_TILE, col = int(g.x) * I8_TILE;
  typedef tensor<device int8_t, dextents<int, 2>, tensor_inline> inputs;
  typedef tensor<threadgroup int8_t, extents<int, I8_HALF, I8_TILE>, tensor_inline> weights;
  constexpr auto d = matmul2d_descriptor(I8_TILE, I8_TILE, I8_HALF, false, true, false,
                                         matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroups<4>> op;
  auto sum = op.template get_destination_cooperative_tensor<inputs, weights, int>();
  inputs A((device int8_t *)codes, dextents<int, 2>(K, (M + I8_TILE - 1) / I8_TILE * I8_TILE));
  float total[COUNT];
  ushort2 at[COUNT]; // output and row within the tile
#pragma clang loop unroll(full)
  for (uint i = 0; i < COUNT; ++i) {
    auto c = sum.get_multidimensional_index(i);
    at[i] = ushort2(c[0], c[1]);
    total[i] = 0.0f;
  }

  const uint channel = tid >> 1, piece = (tid & 1u) * 8u;
  threadgroup uint2 *slot = staged + channel * (I8_STRIDE / 8u) + piece;
  device const uint *from = w + ulong(uint(col) + channel) * uint(K / 8) + piece;
  uint ahead[8];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i)
    ahead[i] = from[i];
  uint tally = i8_unpack(ahead, slot);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < blocks; ++k) {
    const uint kslot = uint(k & 1);
#pragma clang loop unroll(full)
    for (uint i = 0; i < COUNT; ++i)
      sum[i] = 0;
#pragma clang loop unroll(full)
    for (int half_block = 0; half_block < 2; ++half_block) {
      const int next = k * 2 + half_block + 1;
      const bool more = next < blocks * 2;
      if (more)
#pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; ++i)
          ahead[i] = from[next * 16 + i];
      auto left = A.template slice<I8_HALF, I8_TILE>((next - 1) * I8_HALF, row);
      weights right((threadgroup int8_t *)(staged + half_block * HALF),
                    extents<int, I8_HALF, I8_TILE>(), array<int, 2>{1, int(I8_STRIDE)});
      op.run(left, right, sum);
      if (more)
        tally += i8_unpack(ahead, slot + (1 - half_block) * HALF);
      if (!half_block) {
        // Both halves of block k are unpacked, by this thread and its neighbour.
        tally += simd_shuffle_xor(tally, 1);
        if (!piece) {
          weight_sums[kslot * uint(I8_TILE) + channel] = ushort(tally);
          uint idx = uint(col + int(channel)) * uint(blocks) + uint(k);
          tg_scale[kslot][channel] = float(scale[idx]);
          tg_offset[kslot][channel] = float(offset[idx]);
        } else {
          tg_steps[kslot][channel] = steps[(row + int(channel)) * blocks + k];
        }
        tally = 0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < COUNT; ++i) {
      uint ox = at[i].x, ry = at[i].y;
      float4 s = tg_steps[kslot][ry];
      float q = float(weight_sums[kslot * uint(I8_TILE) + ox]);
      float part = fma(tg_offset[kslot][ox], s.z, fma(s.y, q, s.x * float(sum[i])));
      total[i] = fma(part, tg_scale[kslot][ox], total[i]);
    }
  }

#pragma clang loop unroll(full)
  for (uint i = 0; i < COUNT; ++i) {
    int r = row + at[i].y;
    if (r >= M)
      continue;
    device B *out = y + ulong(r) * uint(N) + uint(col + at[i].x);
    B v = B(total[i]);
    *out = SWIGLU ? B(float(B(i8_silu(float(*out)))) * float(v)) : v;
  }
}

// y[M, N] = x[M, K] W^T for packed INT4 weights in groups of 256.
// p: K, N, M. Grid (N / 64, tiles of 64 rows, 1), width 128.
kernel void int8_packed_q4(device const int8_t *codes, device const uint *w,
                           device const half *scale, device const half *offset, device B *y,
                           device const float4 *steps, I8_P, I8_GROUP,
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint2 staged[2u * uint(I8_TILE) * I8_STRIDE / 8u];
  threadgroup ushort weight_sums[2u * uint(I8_TILE)];
  threadgroup float tg_scale[2][64], tg_offset[2][64];
  threadgroup float4 tg_steps[2][64];
  int8_product<false>(codes, w, scale, offset, y, steps, p, g, tid, staged, weight_sums,
                      tg_scale, tg_offset, tg_steps);
}

// y = silu(y) * (x W^T), with the gate's projection already in y.
kernel void int8_packed_q4_swiglu(device const int8_t *codes, device const uint *w,
                                  device const half *scale, device const half *offset, device B *y,
                                  device const float4 *steps, I8_P, I8_GROUP,
                                  uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint2 staged[2u * uint(I8_TILE) * I8_STRIDE / 8u];
  threadgroup ushort weight_sums[2u * uint(I8_TILE)];
  threadgroup float tg_scale[2][64], tg_offset[2][64];
  threadgroup float4 tg_steps[2][64];
  int8_product<true>(codes, w, scale, offset, y, steps, p, g, tid, staged, weight_sums,
                     tg_scale, tg_offset, tg_steps);
}

// ---- MLX affine group-64 8-bit prompt projections ---------------------------

// Pack x[M, K] into signed int8 codes and per-64-block (step, base, sum_x).
// Each SIMD group packs four 64-input blocks of one row (8 lanes per block).
// p: K, unused, M. Grid (ceil((K / 64) / 4), M rounded up to 64, 1), width 32.
kernel void int8_pack_g64(device const B *x, device int8_t *codes, device float4 *steps,
                          I8_P, I8_GROUP, uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], blocks = K / 64u;
  uint blk = g.x * 4u + (lane >> 3);
  if (blk >= blocks)
    return;
  uint sub = lane & 7u, row = min(g.y, p[2] - 1u);
  device const B4 *v = (device const B4 *)(x + ulong(row) * K + blk * 64u) + 2u * sub;
  float4 a = float4(v[0]), b = float4(v[1]), lo = min(a, b), hi = max(a, b);
  float least = min(min(lo.x, lo.y), min(lo.z, lo.w));
  float most = max(max(hi.x, hi.y), max(hi.z, hi.w));
  least = min(least, simd_shuffle_xor(least, 1));
  least = min(least, simd_shuffle_xor(least, 2));
  least = min(least, simd_shuffle_xor(least, 4));
  most = max(most, simd_shuffle_xor(most, 1));
  most = max(most, simd_shuffle_xor(most, 2));
  most = max(most, simd_shuffle_xor(most, 4));
  float step = max(precise::divide(most - least, 255.0f), 0x1p-120f);
  float base = fma(128.0f, step, least), inverse = precise::divide(1.0f, step);
  int4 ca = int4(clamp(rint((a - base) * inverse), -128.0f, 127.0f));
  int4 cb = int4(clamp(rint((b - base) * inverse), -128.0f, 127.0f));
  ((device uint2 *)(codes + ulong(g.y) * K + blk * 64u))[sub] =
      uint2(as_type<uint>(char4(int4(ca.xz, cb.xz))), as_type<uint>(char4(int4(ca.yw, cb.yw))));
  int4 c = ca + cb;
  int sum = c.x + c.y + c.z + c.w;
  sum += simd_shuffle_xor(sum, 1);
  sum += simd_shuffle_xor(sum, 2);
  sum += simd_shuffle_xor(sum, 4);
  if (!sub)
    steps[ulong(g.y) * blocks + blk] = float4(step, base, fma(step, float(sum), 64.0f * base), 0.0f);
}

static inline int i8_unpack32_q4(thread const uint *from, threadgroup uint2 *to) {
  uint bytes = 0;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4u; ++i) {
    uint2 codes = uint2(from[i], from[i] >> 4) & 0x0f0f0f0fu;
    to[i] = codes;
    bytes += codes.x + codes.y;
  }
  bytes = (bytes & 0x00ff00ffu) + ((bytes >> 8) & 0x00ff00ffu);
  return int((bytes & 0xffffu) + (bytes >> 16));
}

// Reorder 32 unsigned weight bytes into signed q_s = q - 128 in 0 2 4 6 1 3 5 7 order.
static inline int i8_unpack32_q8(thread const uint *from, threadgroup uint2 *to) {
  int sum = 0;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4u; ++i) {
    uint w0 = from[2u * i] ^ 0x80808080u;
    uint w1 = from[2u * i + 1u] ^ 0x80808080u;
    uint even = (w0 & 0x000000ffu) | ((w0 >> 8) & 0x0000ff00u) |
                ((w1 << 16) & 0x00ff0000u) | ((w1 << 8) & 0xff000000u);
    uint odd = ((w0 >> 8) & 0x000000ffu) | ((w0 >> 16) & 0x0000ff00u) |
               ((w1 << 8) & 0x00ff0000u) | (w1 & 0xff000000u);
    to[i] = uint2(even, odd);
    char4 c0 = as_type<char4>(even), c1 = as_type<char4>(odd);
    sum += (int(c0.x) + int(c0.y)) + (int(c0.z) + int(c0.w)) +
           (int(c1.x) + int(c1.y)) + (int(c1.z) + int(c1.w));
  }
  return sum;
}

// Double-buffered 64x64x64 INT8 NAX projection for MLX affine g64 weights
// (w = scale * q + bias) with TG-staged scales, biases, weight sums and steps.
template <uint BITS, typename TABLE, bool SWIGLU>
inline void int8_affine_product_g64(device const int8_t *codes, device const FileWord *w,
                                    device const TABLE *scale, device const TABLE *bias,
                                    device B *y, device const float4 *steps, constant uint *p,
                                    uint3 g, uint tid, threadgroup uint2 *staged,
                                    threadgroup float (*tg_scale)[64],
                                    threadgroup float (*tg_bias)[64],
                                    threadgroup float (*tg_wsum)[64],
                                    threadgroup float4 (*tg_steps)[64]) {
  constexpr uint COUNT = uint(I8_TILE * I8_TILE) / 128u;
  constexpr uint SLOT_WORDS = uint(I8_TILE) * I8_G64_STRIDE / 8u;
  constexpr uint W_WORDS = BITS == 8u ? 8u : 4u;

  const int K = p[0], N = p[1], M = p[2], blocks = K / I8_G64;
  const int row = int(g.y) * I8_TILE, col = int(g.x) * I8_TILE;
  typedef tensor<device int8_t, dextents<int, 2>, tensor_inline> inputs;
  typedef tensor<threadgroup int8_t, extents<int, I8_G64, I8_TILE>, tensor_inline> weights;
  constexpr auto d = matmul2d_descriptor(I8_TILE, I8_TILE, I8_G64, false, true, false,
                                         matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroups<4>> op;
  auto sum = op.template get_destination_cooperative_tensor<inputs, weights, int>();
  inputs A((device int8_t *)codes, dextents<int, 2>(K, (M + I8_TILE - 1) / I8_TILE * I8_TILE));
  float total[COUNT];
  ushort2 at[COUNT];
#pragma clang loop unroll(full)
  for (uint i = 0; i < COUNT; ++i) {
    auto c = sum.get_multidimensional_index(i);
    at[i] = ushort2(c[0], c[1]);
    total[i] = 0.0f;
  }

  const uint channel = tid >> 1, half32 = tid & 1u;
  threadgroup uint2 *slot0 = staged + channel * (I8_G64_STRIDE / 8u) + half32 * 4u;
  device const FileWord *from =
      w + ulong(uint(col) + channel) * uint(K / 32 * int(BITS)) + half32 * W_WORDS;
  uint ahead[W_WORDS];
#define I8_G64_FETCH(BLK)                                                      \
  _Pragma("clang loop unroll(full)")                                           \
  for (uint i = 0; i < W_WORDS; ++i)                                           \
    ahead[i] = from[uint(BLK) * (2u * W_WORDS) + i];
#define I8_G64_STAGE(SLOT, BLK)                                                \
  {                                                                            \
    int tally = BITS == 8u                                                     \
                    ? i8_unpack32_q8(ahead, slot0 + (SLOT) * SLOT_WORDS)       \
                    : i8_unpack32_q4(ahead, slot0 + (SLOT) * SLOT_WORDS);      \
    tally += simd_shuffle_xor(tally, 1);                                       \
    if (!half32) {                                                             \
      uint idx = uint(col + int(channel)) * uint(blocks) + uint(BLK);          \
      float sc = float(scale[idx]), bi = float(bias[idx]);                     \
      tg_scale[SLOT][channel] = sc;                                            \
      tg_bias[SLOT][channel] = BITS == 8u ? fma(128.0f, sc, bi) : bi;          \
      tg_wsum[SLOT][channel] = float(tally);                                   \
    } else {                                                                   \
      tg_steps[SLOT][channel] = steps[ulong(row + int(channel)) * uint(blocks) + uint(BLK)]; \
    }                                                                          \
  }

  I8_G64_FETCH(0)
  I8_G64_STAGE(0u, 0)
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < blocks; ++k) {
    const uint cur = uint(k & 1), nxt = cur ^ 1u;
    const bool more = k + 1 < blocks;
#pragma clang loop unroll(full)
    for (uint i = 0; i < COUNT; ++i)
      sum[i] = 0;
    if (more)
      I8_G64_FETCH(k + 1)
    auto left = A.template slice<I8_G64, I8_TILE>(k * I8_G64, row);
    weights right((threadgroup int8_t *)(staged + cur * SLOT_WORDS),
                  extents<int, I8_G64, I8_TILE>(), array<int, 2>{1, int(I8_G64_STRIDE)});
    op.run(left, right, sum);
    if (more)
      I8_G64_STAGE(nxt, k + 1)
#pragma clang loop unroll(full)
    for (uint i = 0; i < COUNT; ++i) {
      uint ox = at[i].x, ry = at[i].y;
      float4 s = tg_steps[cur][ry];
      float part = fma(s.y, tg_wsum[cur][ox], s.x * float(sum[i]));
      total[i] = fma(tg_bias[cur][ox], s.z, fma(tg_scale[cur][ox], part, total[i]));
    }
    if (more)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef I8_G64_FETCH
#undef I8_G64_STAGE

#pragma clang loop unroll(full)
  for (uint i = 0; i < COUNT; ++i) {
    int r = row + at[i].y;
    if (r >= M)
      continue;
    device B *out = y + ulong(r) * uint(N) + uint(col + at[i].x);
    B v = B(total[i]);
    *out = SWIGLU ? B(float(B(i8_silu(float(*out)))) * float(v)) : v;
  }
}

#define I8_AFFINE_G64(NAME, BITS, TABLE, SWIGLU)                               \
  kernel void NAME(device const int8_t *codes, device const FileWord *w,       \
                   device const TABLE *scale, device const TABLE *bias,        \
                   device B *y, device const float4 *steps, I8_P, I8_GROUP,    \
                   uint tid [[thread_index_in_threadgroup]]) {                 \
    threadgroup uint2 staged[2u * uint(I8_TILE) * I8_G64_STRIDE / 8u];         \
    threadgroup float tg_scale[2][64], tg_bias[2][64], tg_wsum[2][64];         \
    threadgroup float4 tg_steps[2][64];                                        \
    int8_affine_product_g64<BITS, TABLE, SWIGLU>(                              \
        codes, w, scale, bias, y, steps, p, g, tid, staged, tg_scale, tg_bias, \
        tg_wsum, tg_steps);                                                    \
  }
I8_AFFINE_G64(int8_affine_q4_g64, 4, FileBF16, false)
I8_AFFINE_G64(int8_affine_q4_g64_f16, 4, FileF16, false)
I8_AFFINE_G64(int8_affine_q4_g64_swiglu, 4, FileBF16, true)
I8_AFFINE_G64(int8_affine_q4_g64_swiglu_f16, 4, FileF16, true)
I8_AFFINE_G64(int8_affine_q8_g64, 8, FileBF16, false)
I8_AFFINE_G64(int8_affine_q8_g64_f16, 8, FileF16, false)
#undef I8_AFFINE_G64
