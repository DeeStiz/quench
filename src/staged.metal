// Packed affine projection in 64-row by 64-channel tiles.
//
// The tiling follows qmm_t_nax_staged_impl in MLX 0.32.5
// (mlx/backend/metal/kernels/quantized_nax.h, Copyright © 2023-2024 Apple
// Inc., MIT License; see THIRD_PARTY_NOTICES.md). Each simdgroup owns 16 rows
// and runs 16x32x16 multiply-accumulates from registers. Weights for the next
// 64 inputs are fetched before the current matrix work and dequantized into
// the other half of a double buffer, so each K step needs one barrier.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;
typedef bfloat B;
typedef vec<B, 4> B4;
typedef vec<B, 8> B8;
typedef vec<float, 8> F8;

// Padding each 64-value weight row keeps the two buffers' rows apart.
constant uint STRIDE = 72, TILE = 64 * STRIDE;

// One thread holds a 2x4 patch of each 16x16 fragment: rows y and y + 8,
// columns x to x + 3.
inline uint2 fragment_coord(uint lane) {
  uint quad = lane >> 2;
  return uint2(((quad & 2) | (lane & 1)) * 4, (quad & 4) | ((lane >> 1) & 3));
}

inline void multiply_accumulate(thread F8 &c0, thread F8 &c1, B8 a, B8 b0,
                                B8 b1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> op;
  auto left = op.get_left_input_cooperative_tensor<B, B, float>();
  auto right = op.get_right_input_cooperative_tensor<B, B, float>();
  auto acc = op.get_destination_cooperative_tensor<decltype(left),
                                                   decltype(right), float>();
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

#include "bf16_gate.h"
#include "file_affine.h"

// Code i of 32 packed in BITS words, before masking.
template <uint BITS> inline uint code(thread const uint *raw, uint i) {
  if constexpr (BITS == 6) {
    uint bit = 6 * i, word = bit / 32, shift = bit % 32;
    uint low = raw[word] >> shift;
    return shift > 26 ? low | (raw[word + 1] << (32 - shift)) : low;
  } else {
    constexpr uint PER = 32 / BITS;
    return raw[i / PER] >> (BITS * (i % PER));
  }
}

template <uint BITS, uint ROWS>
inline void staged_accumulate(device const B *x, device const FileWord *codes,
                              device const FileBF16 *scales,
                              device const FileBF16 *biases,
                              uint k, uint n, uint group, uint begin, uint end,
                              uint row, uint col, uint limit, uint expert,
                              threadgroup B *weights, uint sg, uint lane,
                              thread F8 (&acc)[4], uint source_mask = 63,
                              uint block_stride = 16) {
  // Each thread dequantizes 32 values of one output channel: BITS words,
  // which start on a word for 4, 6 and 8 bits. Six-bit codes form a
  // little-endian bit stream (MLX packs four in three bytes).
  constexpr uint WORDS = BITS, MASK = (1u << BITS) - 1;
  // Tile channel c reads output channel col + c % 16 + c / 16 * block_stride
  // (contiguous for the default stride of 16).
  uint index = sg * 32 + lane, channel = index >> 1, shift = (index & 1) * 32;
  uint source = channel & source_mask;
  uint value =
      (expert * n + col + source % 16 + source / 16 * block_stride) * k + shift;
  uint raw[WORDS];
  float scale, bias;
#define FETCH(first)                                                           \
  {                                                                            \
    device const FileWord *word = codes + (value + (first)) / 32 * BITS;       \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < WORDS; i++)                                           \
      raw[i] = word[i];                                                        \
    scale = scales[(value + (first)) >> ctz(group)];                           \
    bias = biases[(value + (first)) >> ctz(group)];                            \
  }
#define STORE(tile)                                                            \
  {                                                                            \
    B v[32];                                                                   \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < 32; i++)                                              \
      v[i] = B(fma(float(code<BITS>(raw, i) & MASK), scale, bias));            \
    threadgroup B *dst = weights + (tile) * TILE + channel * STRIDE + shift;    \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < 32; i += 8)                                           \
      *(threadgroup B8 *)(dst + i) = *(thread B8 *)(v + i);                    \
  }

  uint2 at = fragment_coord(lane);
  bool active = sg * 16 < limit;
  // Keep even inactive SIMD groups' base pointers inside the final allocation.
  uint input_row = active ? row + sg * 16 + at.y : 0;
  device const B *x0 = x + ulong(input_row) * k + at.x;
  device const B *x1 = x0 + 8 * ulong(k);
  B4 current[4][2], next[4][2];
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; j++)
    acc[j] = F8(0);

  // With eight SIMD groups, the first four unpack weights for the whole tile.
  // All eight consume the shared weights and take the same barriers.
  bool load_weights = ROWS == 64 || sg < 4;
  if (load_weights) {
    FETCH(begin)
    STORE(0)
  }
  if (active) {
#pragma clang loop unroll(full)
    for (uint s = 0; s < 4; s++) {
      current[s][0] = *(device const B4 *)(x0 + begin + s * 16);
      current[s][1] = *(device const B4 *)(x1 + begin + s * 16);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint first = begin, step = 0; first < end; first += 64, step++) {
    bool more = first + 64 < end;
    if (more && load_weights)
      FETCH(first + 64)
    if (active) {
      uint ahead = more ? first + 64 : first;
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4; s++) {
        next[s][0] = *(device const B4 *)(x0 + ahead + s * 16);
        next[s][1] = *(device const B4 *)(x1 + ahead + s * 16);
      }
      threadgroup const B *tile =
          weights + (step & 1) * TILE + at.y * STRIDE + at.x;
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
          threadgroup const B *w0 = tile + j * 16 * STRIDE + s * 16;
          threadgroup const B *w1 = w0 + 16 * STRIDE;
          B8 b0, b1;
#pragma clang loop unroll(full)
          for (uint h = 0; h < 2; h++) {
            B4 u0 = *(threadgroup const B4 *)(w0 + h * 8 * STRIDE);
            B4 u1 = *(threadgroup const B4 *)(w1 + h * 8 * STRIDE);
#pragma clang loop unroll(full)
            for (uint c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          multiply_accumulate(acc[j], acc[j + 1], a, b0, b1);
        }
      }
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4; s++) {
        current[s][0] = next[s][0];
        current[s][1] = next[s][1];
      }
    }
    if (more && load_weights)
      STORE((step + 1) & 1)
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef FETCH
#undef STORE
}

// p: inputs, outputs, rows, power-of-two affine group size, expert-grouped,
// K partitions. Shift the code offset to select its scale and bias.
// A grouped dispatch takes a run of up to 64 rows owned by one expert;
// grouping mode 1 pads runs to 32 rows and mode 2 to 16. With K partitions,
// grid z selects one and the FP32 partial sums go to sum_partitions.
template <uint BITS, uint ROWS, bool GLU = false>
inline void staged(device const B *x, device const FileWord *codes,
                   device const FileBF16 *scales, device const FileBF16 *biases,
                   device void *out, device const uint *owner,
                   device const uint *runs, constant uint *p,
                   threadgroup B *weights, uint3 g, uint sg, uint lane,
                   device const FileWord *up_codes = nullptr,
                   device const FileBF16 *up_scales = nullptr,
                   device const FileBF16 *up_biases = nullptr) {
  uint k = p[0], n = p[1], m = p[2], group = p[3], parts = p[5];
  uint begin = g.z * (k / parts), end = begin + k / parts;
  uint col = g.x * 64, row = g.y * ROWS, limit, expert = 0;
  if (p[4]) {
    if (g.y >= runs[0])
      return;
    uint run = runs[1 + g.y];
    uint tile_rows = p[4] == 2 ? 16 : 32;
    uint first_tile = run & 0xffffffu;
    row = first_tile * tile_rows;
    limit = (run >> 24) * tile_rows;
    expert = owner[first_tile];
  } else {
    limit = min(ROWS, m - row);
  }

  F8 acc[4];
  staged_accumulate<BITS, ROWS>(x, codes, scales, biases, k, n, group, begin, end,
                          row, col, limit, expert, weights, sg, lane, acc);
  B8 gate[4];
  if constexpr (GLU) {
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j)
      gate[j] = B8(acc[j]);
    staged_accumulate<BITS, ROWS>(x, up_codes, up_scales, up_biases, k, n, group,
                            begin, end, row, col, limit, expert, weights, sg,
                            lane, acc);
  }
  if (sg * 16 >= limit)
    return;
  uint2 at = fragment_coord(lane);
  ulong base = ulong(row + sg * 16 + at.y) * n + col + at.x;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; j++)
#pragma clang loop unroll(full)
    for (uint h = 0; h < 2; h++)
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4; c++) {
        ulong index = base + h * 8 * ulong(n) + j * 16 + c;
        if constexpr (GLU) {
          B a = gate[j][h * 4 + c], up = B(acc[j][h * 4 + c]);
          ((device B *)out)[index] = B(a * gate_probability(a)) * up;
        } else if (parts == 1)
          ((device B *)out)[index] = B(acc[j][h * 4 + c]);
        else
          ((device float *)out)[g.z * ulong(m) * n + index] = acc[j][h * 4 + c];
      }
}

#define STAGED_KERNEL(NAME, BITS, ROWS)                                              \
  kernel void NAME(device const B *x, device const FileWord *codes,            \
                   device const FileBF16 *scales,                              \
                   device const FileBF16 *biases,                              \
                   device void *out, device const uint *owner,                 \
                   device const uint *runs, constant uint *p [[buffer(15)]],   \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup B weights[2 * TILE];                                           \
    staged<BITS, ROWS>(x, codes, scales, biases, out, owner, runs, p, weights, g,    \
                 sg, lane);                                                    \
  }
STAGED_KERNEL(affine_staged_q4, 4, 64)
STAGED_KERNEL(affine_staged_q8, 8, 64)
STAGED_KERNEL(affine_staged_q6, 6, 64)
STAGED_KERNEL(affine_staged_q4_rows128, 4, 128)
STAGED_KERNEL(affine_staged_q8_rows128, 8, 128)

// A mixed 64-channel tile uses the same left fragment for 32 QKV and 32 Z
// channels. The wider QKV projection finishes in ordinary 64-channel tiles.
kernel void delta_qkv_z(device const B *x, device const FileWord *qkv_codes,
                        device const FileBF16 *qkv_scales,
                        device const FileBF16 *qkv_biases,
                        device const FileWord *z_codes,
                        device const FileBF16 *z_scales,
                        device const FileBF16 *z_biases, device B *qkv,
                        device B *z,
                        constant uint *p [[buffer(15)]],
                        uint3 g [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], nq = p[1], nz = p[2], rows = p[3];
  uint mixed_tiles = nz / 32, row = g.y * 64;
  bool mixed = g.x < mixed_tiles;
  uint col = mixed ? g.x * 32 : nz + (g.x - mixed_tiles) * 64;
  bool load_z = mixed && sg >= 2;
  uint limit = min(64u, rows - row);
  threadgroup B weights[2 * TILE];
  F8 acc[4];
  staged_accumulate<8, 64>(x, load_z ? z_codes : qkv_codes,
      load_z ? z_scales : qkv_scales, load_z ? z_biases : qkv_biases,
      k, nq, p[4], 0, k, row, col, limit, 0, weights, sg, lane, acc,
      mixed ? 31 : 63);
  if (sg * 16 >= limit)
    return;
  uint2 at = fragment_coord(lane);
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    bool write_z = mixed && j >= 2;
    uint stride = write_z ? nz : nq;
    device B *out = write_z ? z : qkv;
    uint channel = col + at.x + (write_z ? j - 2 : j) * 16;
    ulong first = ulong(row + sg * 16 + at.y) * stride + channel;
#pragma clang loop unroll(full)
    for (uint h = 0; h < 2; ++h)
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4; ++c)
        out[first + h * 8 * stride + c] = B(acc[j][h * 4 + c]);
  }
}

inline float logistic(float x) { return 1.f / (1.f + exp(-x)); }

// The hyper-connection up projection (8-bit, K inputs to four 2,048-wide
// streams) followed by hc_combine. Fragment j of a tile holds stream j of the
// same 16 output columns, so each thread finishes hc_combine for its values:
// the BF16 projection output, its logistic, the product with the norm and the
// stream sum in stream order, as hc_combine computes them. p: K, rows (padded
// to 64), affine group size, rows to write. Grid (2048 / 16, padded / 64).
kernel void hc_up_combine(device const B *x, device const FileWord *codes,
                          device const FileBF16 *scales,
                          device const FileBF16 *biases, device const B *norm,
                          device B *y, constant uint *p [[buffer(15)]],
                          uint3 g [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], m = p[1], group = p[2], rows = p[3];
  uint col = g.x * 16, row = g.y * 64, limit = min(64u, m - row);
  threadgroup B weights[2 * TILE];
  F8 acc[4];
  staged_accumulate<8, 64>(x, codes, scales, biases, k, 8192, group, 0, k, row,
                           col, limit, 0, weights, sg, lane, acc, 63, 2048);
  if (sg * 16 >= limit)
    return;
  uint2 at = fragment_coord(lane);
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2; h++) {
    uint r = row + sg * 16 + at.y + h * 8;
    if (r >= rows)
      continue;
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4; c++) {
      uint d = col + at.x + c;
      B sum = B(0);
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4; s++) {
        B mix = B(acc[s][h * 4 + c]);
        sum = B(sum + B(B(logistic(float(mix))) * norm[r * 8192 + s * 2048 + d]));
      }
      y[r * 2048 + d] = B(sum * .25f);
    }
  }
}

kernel void affine_staged_q4_glu(
    device const B *x, device const FileWord *gate,
    device const FileBF16 *gate_scales, device const FileBF16 *gate_biases,
    device B *out, device const uint *owner, device const uint *runs,
    device const FileWord *up, device const FileBF16 *up_scales,
    device const FileBF16 *up_biases, constant uint *p [[buffer(15)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup B weights[2 * TILE];
  staged<4, 64, true>(x, gate, gate_scales, gate_biases, out, owner, runs, p,
                  weights, g, sg, lane, up, up_scales, up_biases);
}

// Single-pass 64-gate + 64-up fused SwiGLU: loads each 64x64 activation tile
// of `packed` ONCE into registers and reuses it for both gate (buffer 0) and
// up (buffer 1), cutting packed DRAM reads in half (67 -> 33.5 MiB/layer).
// Bit-exact to affine_staged_q4_glu. Grid: (n / 64, bound, 1), width 128.
kernel void affine_staged_q4_glu_dual(
    device const B *x, device const FileWord *gate,
    device const FileBF16 *gate_scales, device const FileBF16 *gate_biases,
    device B *out, device const uint *owner, device const uint *runs,
    device const FileWord *up, device const FileBF16 *up_scales,
    device const FileBF16 *up_biases, constant uint *p [[buffer(15)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], n = p[1], m = p[2], group = p[3];
  uint col = g.x * 64, row = g.y * 64, limit, expert = 0;
  if (p[4]) {
    if (g.y >= runs[0])
      return;
    uint run = runs[1 + g.y];
    uint tile_rows = p[4] == 2 ? 16 : 32;
    uint first_tile = run & 0xffffffu;
    row = first_tile * tile_rows;
    limit = (run >> 24) * tile_rows;
    expert = owner[first_tile];
  } else {
    limit = min(64u, m - row);
  }
  threadgroup B weights[2 * TILE];
  uint index = sg * 32 + lane, channel = index >> 1, shift = (index & 1) * 32;
  uint value = (expert * n + col + channel) * k + shift;
  uint raw[4];
  float scale, bias;
#define FETCH_Q4(C, S, BI, first)                                              \
  {                                                                            \
    device const FileWord *word = (C) + (value + (first)) / 8;                 \
    raw[0] = word[0]; raw[1] = word[1]; raw[2] = word[2]; raw[3] = word[3];    \
    scale = (S)[(value + (first)) >> ctz(group)];                              \
    bias = (BI)[(value + (first)) >> ctz(group)];                              \
  }
#define STORE_Q4(tile)                                                         \
  {                                                                            \
    B v[32];                                                                   \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < 32; i++)                                              \
      v[i] = B(fma(float((raw[i >> 3] >> ((i & 7) * 4)) & 15u), scale, bias)); \
    threadgroup B *dst = weights + (tile) * TILE + channel * STRIDE + shift;   \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < 32; i += 8)                                           \
      *(threadgroup B8 *)(dst + i) = *(thread B8 *)(v + i);                    \
  }
#define MMA_TILE(tile_idx, acc_arr)                                            \
  {                                                                            \
    threadgroup const B *tile =                                                \
        weights + (tile_idx) * TILE + at.y * STRIDE + at.x;                    \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint s = 0; s < 4; s++) {                                             \
      B8 a;                                                                    \
      _Pragma("clang loop unroll(full)")                                       \
      for (uint c = 0; c < 4; c++) {                                           \
        a[c] = current[s][0][c];                                               \
        a[4 + c] = current[s][1][c];                                           \
      }                                                                        \
      _Pragma("clang loop unroll(full)")                                       \
      for (uint j = 0; j < 4; j += 2) {                                        \
        threadgroup const B *w0 = tile + j * 16 * STRIDE + s * 16;             \
        threadgroup const B *w1 = w0 + 16 * STRIDE;                            \
        B8 b0, b1;                                                             \
        _Pragma("clang loop unroll(full)")                                     \
        for (uint h = 0; h < 2; h++) {                                         \
          B4 u0 = *(threadgroup const B4 *)(w0 + h * 8 * STRIDE);              \
          B4 u1 = *(threadgroup const B4 *)(w1 + h * 8 * STRIDE);              \
          _Pragma("clang loop unroll(full)")                                   \
          for (uint c = 0; c < 4; c++) {                                       \
            b0[h * 4 + c] = u0[c];                                             \
            b1[h * 4 + c] = u1[c];                                             \
          }                                                                    \
        }                                                                      \
        multiply_accumulate((acc_arr)[j], (acc_arr)[j + 1], a, b0, b1);        \
      }                                                                        \
    }                                                                          \
  }

  uint2 at = fragment_coord(lane);
  bool active = sg * 16 < limit;
  uint input_row = active ? row + sg * 16 + at.y : 0;
  device const B *x0 = x + ulong(input_row) * k + at.x;
  device const B *x1 = x0 + 8 * ulong(k);
  B4 current[4][2];
  F8 acc_g[4], acc_u[4];
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; j++) {
    acc_g[j] = F8(0);
    acc_u[j] = F8(0);
  }

  FETCH_Q4(gate, gate_scales, gate_biases, 0)
  STORE_Q4(0)
  if (active) {
#pragma clang loop unroll(full)
    for (uint s = 0; s < 4; s++) {
      current[s][0] = *(device const B4 *)(x0 + s * 16);
      current[s][1] = *(device const B4 *)(x1 + s * 16);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint first = 0; first < k; first += 64) {
    bool more = first + 64 < k;
    FETCH_Q4(up, up_scales, up_biases, first)
    if (active)
      MMA_TILE(0, acc_g)
    STORE_Q4(1)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (more)
      FETCH_Q4(gate, gate_scales, gate_biases, first + 64)
    if (active)
      MMA_TILE(1, acc_u)
    if (more) {
      STORE_Q4(0)
      if (active) {
#pragma clang loop unroll(full)
        for (uint s = 0; s < 4; s++) {
          current[s][0] = *(device const B4 *)(x0 + first + 64 + s * 16);
          current[s][1] = *(device const B4 *)(x1 + first + 64 + s * 16);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#undef FETCH_Q4
#undef STORE_Q4
#undef MMA_TILE

  if (!active)
    return;
  ulong base = ulong(row + sg * 16 + at.y) * n + col + at.x;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4; j++)
#pragma clang loop unroll(full)
    for (uint h = 0; h < 2; h++)
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4; c++) {
        B a = B(acc_g[j][h * 4 + c]), u = B(acc_u[j][h * 4 + c]);
        out[base + h * 8 * ulong(n) + j * 16 + c] =
            B(a * gate_probability(a)) * u;
      }
}
