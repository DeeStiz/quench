// Packed affine projection in 64-row by 64-channel tiles.
//
// The tiling follows qmm_t_nax_staged_impl in MLX 0.32.5
// (mlx/backend/metal/kernels/quantized_nax.h, Copyright © 2023-2024 Apple
// Inc., MIT License; see THIRD_PARTY_NOTICES.md). Each simdgroup owns 16 rows
// and runs 16x32x16 multiply-accumulates from registers. Weights for the next
// 64 inputs are fetched before the current matrix work and dequantized into
// the other half of a double buffer, so each K step needs one barrier. The
// matrix library for older GPUs takes 8x8 blocks instead (QD_MMA_TILES).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>
#include <metal_tensor>
#include "affine_codes.h"
#include "mpp_accumulator.h"
#include "gemma4_geglu.h"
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
  QD_TILE(spec, 16, true) op;
  auto left = op.get_left_input_cooperative_tensor<B, B, float>();
  auto right = op.get_right_input_cooperative_tensor<B, B, float>();
  auto acc = mpp_accumulator(op, left, right);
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
#include "matrix_blocks.h"
#include "ggml_slices.h"

// How a kernel joins its gate and up projections, rounded to BF16.
constant uint LINEAR = 0;
constant uint GLU_BF16 = 1; // MLX's sigmoid, rounded to BF16 at each step
constant uint GLU_FP32 = 2; // an FP32 sigmoid, as mg15_swiglu computes it

#ifdef QD_MMA_TILES
template <uint BITS, typename TABLE> struct Affine {
  device const FileWord *codes;
  device const TABLE *scales;
  device const TABLE *biases;
  Slice<BITS> slice(uint index, uint group) const {
    return fetch_slice<BITS>(codes, scales, biases, index, group);
  }
};

constant uint GEGLU_FP32 = 3; // Gemma's tanh GELU
template <uint ACTIVATION> inline B activate(B a, B up) {
  if constexpr (ACTIVATION == GEGLU_FP32)
    return gemma_geglu_value(a, up);
  else if constexpr (ACTIVATION == GLU_BF16)
    return B(a * gate_probability(a)) * up;
  else {
    float gate = float(a);
    float open = gate >= 0.0f ? 1.0f / (1.0f + exp(-gate)) : exp(gate) / (1.0f + exp(gate));
    return B(float(B(gate * open)) * float(up));
  }
}

// Where a kernel finds the activations of row r, and whether it stores that row.
template <bool DENSE> struct MappedRows {
  device const uint *source;
  uint input(uint r) const { return DENSE ? r : source[r]; }
  bool stored(uint) const { return true; }
};

// Channels col to col + 15 go to y, with stride values a row, as BF16 or as
// FP32 partial sums. bank is the expert's first channel.
template <uint BLOCKS, uint BITS, typename TABLE>
inline void linear_blocks(device const B *x, FirstRows source,
                          Affine<BITS, TABLE> w, device void *y, ulong stride,
                          bool partial, uint k, uint group, uint begin,
                          uint end, uint row, uint bank, uint col, uint lane) {
  uint2 at = block_coord(lane);
  simdgroup_float8x8 sums[2][BLOCKS];
  accumulate_blocks(x, source, row, w, bank + col + at.y, w, bank + col + 8 + at.y,
                    k, group, begin, end, at, sums[0], sums[1]);
#pragma clang loop unroll(full)
  for (uint r = 0; r < BLOCKS; ++r)
#pragma clang loop unroll(full)
    for (uint e = 0; e < 2; ++e) {
      uint to = row + r * 8 + at.x + e;
      if (!source.stored(to))
        continue;
#pragma clang loop unroll(full)
      for (uint c = 0; c < 2; ++c) {
        ulong index = to * stride + col + c * 8 + at.y;
        float value = sums[c][r].thread_elements()[e];
        if (partial)
          ((device float *)y)[index] = value;
        else
          ((device B *)y)[index] = B(value);
      }
    }
}

// The same for 8 channels of activation(gate, up).
template <uint BLOCKS, uint ACTIVATION, uint GATE, uint UP, typename TABLE, typename ROWS>
inline void glu_blocks(device const B *x, ROWS source, Affine<GATE, TABLE> gate,
                       Affine<UP, TABLE> up, device B *y, ulong stride, uint k,
                       uint group, uint row, uint bank, uint col, uint lane) {
  uint2 at = block_coord(lane);
  simdgroup_float8x8 sum_g[BLOCKS], sum_u[BLOCKS];
  accumulate_blocks(x, source, row, gate, bank + col + at.y, up, bank + col + at.y,
                    k, group, 0, k, at, sum_g, sum_u);
#pragma clang loop unroll(full)
  for (uint r = 0; r < BLOCKS; ++r)
#pragma clang loop unroll(full)
    for (uint e = 0; e < 2; ++e) {
      uint to = row + r * 8 + at.x + e;
      if (source.stored(to))
        y[to * stride + col + at.y] = activate<ACTIVATION>(
            B(sum_g[r].thread_elements()[e]), B(sum_u[r].thread_elements()[e]));
    }
}

#else
// Unpack 16 gate or up weights or 32 projection weights into the tile.
// Keep the affine operation in float and round the result once.
template <uint BITS, uint COUNT>
inline void stage_affine(threadgroup B *dst, thread const uint *raw,
                         float scale, float bias) {
#pragma clang loop unroll(full)
  for (uint i = 0; i < COUNT; i += 8) {
    B8 values;
    if constexpr (BITS == 4 || BITS == 8) {
      constexpr uint per = 32 / BITS;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8; j += per) {
        uint word = raw[(i + j) / per];
#pragma clang loop unroll(full)
        for (uint c = 0; c < per / 2; ++c) {
          // As in expert_pair, recover one code from each half-word.
          // The spacing at 1024 in binary16 is one, so the low fraction
          // bits give 1024 + q, or 1024 + 16*q for the high nibble.
          constexpr uint base = 0x64006400u;
          uint w = word >> (BITS == 4 ? (c / 2) * 8 : c * 8);
          constexpr uint mask = BITS == 4 ? 0x000f000fu : 0x00ff00ffu;
          half2 q = as_type<half2>(base | (w & mask)) - half(1024);
          if (BITS == 4 && (c & 1))
            q = fma(as_type<half2>(base | (w & 0x00f000f0u)),
                    half2(0.0625h), half2(-64));
          float2 v = fma(float2(q), float2(scale), float2(bias));
          values[j + c] = B(v.x);
          values[j + c + per / 2] = B(v.y);
        }
      }
    } else {
#pragma clang loop unroll(full)
      for (uint c = 0; c < 8; ++c)
        values[c] = B(fma(affine_code16<BITS>(raw, i + c), scale, bias));
    }
    *(threadgroup B8 *)(dst + i) = values;
  }
}

// TABLE is the type of the scales and biases.
template <uint BITS, uint ROWS, typename TABLE>
inline void staged_accumulate(device const B *x, device const FileWord *codes,
                              device const TABLE *scales,
                              device const TABLE *biases,
                              uint k, uint n, uint group, uint begin, uint end,
                              uint row, uint col, uint limit, uint expert,
                              threadgroup B *weights, uint sg, uint lane,
                              thread F8 (&acc)[4], uint source_mask = 63,
                              uint block_stride = 16,
                              uint last_row = 0xffffffffu) {
  // Each thread dequantizes 32 values of one output channel: BITS words,
  // which start on a word at every width. Five and six-bit codes form a
  // little-endian bit stream (MLX packs eight in five or six bytes).
  // ggml's blocks are read as two slices of 16.
  constexpr bool PACKED = BITS >= GGML;
  constexpr uint WORDS = PACKED ? 1 : BITS;
  // Tile channel c reads output channel col + c % 16 + c / 16 * block_stride
  // (contiguous for the default stride of 16).
  uint index = sg * 32 + lane, channel = index >> 1, shift = (index & 1) * 32;
  uint source = channel & source_mask;
  uint value =
      (expert * n + col + source % 16 + source / 16 * block_stride) * k + shift;
  uint raw[WORDS];
  float scale, bias;
  Packed16 packed[2];
#define FETCH(first)                                                           \
  if constexpr (PACKED) {                                                      \
    for (uint i = 0; i < 2; ++i)                                               \
      packed[i] = ggml_slice<PACKED ? BITS - GGML : 8>(                        \
          (device const uchar *)codes, value + (first) + i * 16);              \
  } else {                                                                     \
    device const FileWord *word = codes + (value + (first)) / 32 * BITS;       \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint i = 0; i < WORDS; i++)                                           \
      raw[i] = word[i];                                                        \
    scale = scales[(value + (first)) >> ctz(group)];                           \
    bias = biases[(value + (first)) >> ctz(group)];                            \
  }
#define STORE(tile)                                                            \
  {                                                                            \
    threadgroup B *dst = weights + (tile) * TILE + channel * STRIDE + shift;   \
    if constexpr (PACKED) {                                                    \
      _Pragma("clang loop unroll(full)")                                       \
      for (uint i = 0; i < 32; i += 8) {                                       \
        B8 values;                                                             \
        _Pragma("clang loop unroll(full)")                                     \
        for (uint c = 0; c < 8; ++c)                                           \
          values[c] = B(packed[i / 16].weight(i % 16 + c));                    \
        *(threadgroup B8 *)(dst + i) = values;                                 \
      }                                                                        \
    } else {                                                                   \
      stage_affine<BITS, 32>(dst, raw, scale, bias);                           \
    }                                                                          \
  }

  uint2 at = fragment_coord(lane);
  bool active = sg * 16 < limit;
  // Keep even inactive SIMD groups' base pointers inside the final allocation.
  uint input_row = active ? row + sg * 16 + at.y : 0;
  // last_row clamps the loads of a tail fragment to real input rows (the
  // default leaves every row of a padded allocation readable).
  device const B *x0 = x + ulong(min(input_row, last_row)) * k + at.x;
  device const B *x1 = x + ulong(min(input_row + 8, last_row)) * k + at.x;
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
    if (more && load_weights) {
      FETCH(first + 64)
    }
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
#endif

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

#ifdef QD_MMA_TILES
  // Each SIMD group takes 16 channels of 64 rows. Nothing here tells a run's
  // padding from its rows, so all of them are computed.
  uint skip = sg / 4 * 64;
  if (skip >= limit)
    return;
  row += skip;
  col += sg % 4 * 16;
  uint bank = expert * n;
  Affine<BITS, FileBF16> w = {codes, scales, biases}, up = {up_codes, up_scales, up_biases};
  if constexpr (GLU) {
#define PASS(N)                                                                \
  for (uint c = 0; c < 16; c += 8)                                             \
  glu_blocks<N, GLU_BF16>(x, FirstRows{m}, w, up, (device B *)out, n, k,       \
                          group, row + done * 8, bank, col + c, lane)
    BLOCK_PASSES((min(limit - skip, 64u) + 7) / 8, PASS)
#undef PASS
  } else {
    bool partial = parts > 1;
    if (partial)
      out = (device float *)out + g.z * ulong(m) * n;
#define PASS(N)                                                                \
  linear_blocks<N>(x, FirstRows{m}, w, out, n, partial, k, group, begin, end,  \
                   row + done * 8, bank, col, lane)
    BLOCK_PASSES((min(limit - skip, 64u) + 7) / 8, PASS)
#undef PASS
  }
#else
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
#endif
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
STAGED_KERNEL(affine_staged_q5, 5, 64)
STAGED_KERNEL(affine_staged_q4_rows128, 4, 128)
STAGED_KERNEL(affine_staged_q8_rows128, 8, 128)
#define X(TYPE, NAME) STAGED_KERNEL(affine_staged_##NAME, GGML + TYPE, 64)
QD_GGML_TYPES(X)
#undef X

// The same tiles over exactly m rows: loads of a tail fragment repeat the
// last real row and only real rows are stored, so x and y need no 16-row
// padding. Row r goes to y + r * y_row + y_col. With an ACTIVATION, y is
// silu(gate) * up from two matrices that share x.
// p: k (% 64), n (% 64), m, power-of-two affine group size (>= 32), y_row,
// y_col. Grid (n / 64, (m + 63) / 64), width 128.
template <uint BITS, uint ACTIVATION, typename TABLE>
inline void staged_rows(device const B *x, device const FileWord *codes,
                        device const TABLE *scales,
                        device const TABLE *biases, device B *y,
                        constant uint *p, threadgroup B *weights, uint3 g,
                        uint sg, uint lane,
                        device const FileWord *up_codes = nullptr,
                        device const TABLE *up_scales = nullptr,
                        device const TABLE *up_biases = nullptr) {
  [[maybe_unused]] uint k = p[0], n = p[1], m = p[2], group = p[3];
  uint col = g.x * 64, row = g.y * 64, limit = min(64u, m - row);
#ifdef QD_MMA_TILES
  col += sg * 16;
  y += p[5];
  Affine<BITS, TABLE> w = {codes, scales, biases}, up = {up_codes, up_scales, up_biases};
  if constexpr (ACTIVATION == LINEAR) {
#define PASS(N)                                                                \
  linear_blocks<N>(x, FirstRows{m}, w, y, p[4], false, k, group, 0, k,         \
                   row + done * 8, 0, col, lane)
    BLOCK_PASSES((limit + 7) / 8, PASS)
#undef PASS
  } else {
#define PASS(N)                                                                \
  for (uint c = 0; c < 16; c += 8)                                             \
  glu_blocks<N, ACTIVATION>(x, FirstRows{m}, w, up, y, p[4], k, group,         \
                            row + done * 8, 0, col + c, lane)
    BLOCK_PASSES((limit + 7) / 8, PASS)
#undef PASS
  }
#else
  F8 acc[4];
  staged_accumulate<BITS, 64>(x, codes, scales, biases, k, n, group, 0, k, row,
                              col, limit, 0, weights, sg, lane, acc, 63, 16,
                              m - 1);
  B8 gate[4];
  if constexpr (ACTIVATION != LINEAR) {
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j)
      gate[j] = B8(acc[j]);
    staged_accumulate<BITS, 64>(x, up_codes, up_scales, up_biases, k, n, group,
                                0, k, row, col, limit, 0, weights, sg, lane,
                                acc, 63, 16, m - 1);
  }
  if (sg * 16 >= limit)
    return;
  uint2 at = fragment_coord(lane);
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2; h++) {
    uint r = row + sg * 16 + at.y + h * 8;
    if (r >= m)
      continue;
    device B *out = y + ulong(r) * p[4] + p[5] + col + at.x;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; j++)
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4; c++) {
        B value = B(acc[j][h * 4 + c]);
        if constexpr (ACTIVATION == GLU_BF16) {
          B a = gate[j][h * 4 + c];
          value = B(a * gate_probability(a)) * value;
        } else if constexpr (ACTIVATION == GLU_FP32) {
          float a = float(gate[j][h * 4 + c]);
          float open = a >= 0.0f ? 1.0f / (1.0f + exp(-a)) : exp(a) / (1.0f + exp(a));
          value = B(float(B(a * open)) * float(value));
        }
        out[j * 16 + c] = value;
      }
  }
#endif
}

#ifndef QD_MMA_TILES
// Transpose one bit of a 4x4 block. Each lane keeps the half whose
// index agrees with its lane bit and sends the other half to its peer.
template <ushort MASK>
inline void transpose_pair(thread uint2 &lo, thread uint2 &hi, uint lane) {
  bool upper = (lane & MASK) != 0;
  uint2 peer = simd_shuffle_xor(upper ? lo : hi, MASK);
  if (upper)
    lo = peer;
  else
    hi = peer;
}
#endif

// Short packed projections. One SIMD group covers 16 rows by 32 channels.
// Each lane unpacks one contiguous 16-weight slice. The four lanes with
// the same fragment y transpose their four BF16 vectors in registers,
// avoiding the 64-row kernel's shared memory and threadgroup barriers.
template <uint TYPE>
inline void packed_short(device const B *x, device const FileWord *codes, device B *out,
                         uint k, uint n, uint rows, uint col, uint lane) {
#ifdef QD_MMA_TILES
  // Older GPUs already use exact 8x8 blocks. Keep the same accumulation order.
  Affine<GGML + TYPE, FileBF16> w = {codes, nullptr, nullptr};
  for (uint c = 0; c < 32; c += 16)
    linear_blocks<2>(x, FirstRows{rows}, w, out, n, false, k, 64, 0, k, 0, 0, col + c, lane);
#else
  uint2 at = fragment_coord(lane);
  uint part = at.x / 4;
  uint channel = col + at.y + part * 8;
  device const B *lo = x + min(at.y, rows - 1) * k + at.x;
  device const B *hi = x + min(at.y + 8, rows - 1) * k + at.x;
  F8 acc0 = 0, acc1 = 0;
  for (uint base = 0; base < k; base += 16) {
    Packed16 slice = ggml_slice<TYPE>((device const uchar *)codes, channel * k + base);
    B8 a, right[2];
    B4 x0 = *(device const B4 *)(lo + base), x1 = *(device const B4 *)(hi + base);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      a[i] = x0[i];
      a[i + 4] = x1[i];
    }
    // Constant indices keep the fragments in registers. The two bits of
    // part occupy lane bits 0 and 3. After both exchanges, group i holds
    // the four weights this lane needs from channel at.y + 8*i.
    uint2 group[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
      group[i] = as_type<uint2>(B4(fma(slice.four(i), float4(slice.scale), float4(slice.bias))));
    transpose_pair<1>(group[0], group[1], lane);
    transpose_pair<1>(group[2], group[3], lane);
    transpose_pair<8>(group[0], group[2], lane);
    transpose_pair<8>(group[1], group[3], lane);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      B4 block = as_type<B4>(group[i]);
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4; ++c)
        right[i >> 1][(i & 1) * 4 + c] = block[c];
    }
    multiply_accumulate(acc0, acc1, a, right[0], right[1]);
  }
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2; ++h) {
    uint row = at.y + 8 * h;
    if (row >= rows)
      continue;
    device B *dst = out + row * n + col + at.x;
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4; ++c) {
      dst[c] = B(acc0[h * 4 + c]);
      dst[c + 16] = B(acc1[h * 4 + c]);
    }
  }
#endif
}

#define X(TYPE, NAME)                                                          \
  kernel void affine_short_rows_##NAME(                                        \
      device const B *x, device const FileWord *codes, device const B *,        \
      device const B *, device B *out, constant uint *p [[buffer(15)]],         \
      uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    packed_short<TYPE>(x, codes, out, p[0], p[1], p[4], g * 32u, lane);        \
  }
QD_GGML_TYPES(X)
#undef X

#define STAGED_ROWS_KERNEL(NAME, BITS, TABLE)                                  \
  kernel void NAME(device const B *x, device const FileWord *codes,            \
                   device const TABLE *scales,                                 \
                   device const TABLE *biases, device B *y,                    \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup B weights[2 * TILE];                                           \
    staged_rows<BITS, LINEAR>(x, codes, scales, biases, y, p, weights, g, sg,  \
                              lane);                                           \
  }
STAGED_ROWS_KERNEL(affine_staged_rows_q4, 4, FileBF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q5, 5, FileBF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q6, 6, FileBF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q8, 8, FileBF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q4_f16, 4, FileF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q5_f16, 5, FileF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q6_f16, 6, FileF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q8_f16, 8, FileF16)
#define X(TYPE, NAME) STAGED_ROWS_KERNEL(affine_staged_rows_##NAME, GGML + TYPE, FileBF16)
QD_GGML_TYPES(X)
#undef X

#define STAGED_ROWS_GLU(NAME, BITS, TABLE, ACTIVATION)                         \
  kernel void NAME(device const B *x, device const FileWord *codes,            \
                   device const TABLE *scales,                                 \
                   device const TABLE *biases, device B *y,                    \
                   device const FileWord *up_codes,                            \
                   device const TABLE *up_scales,                              \
                   device const TABLE *up_biases,                              \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup B weights[2 * TILE];                                           \
    staged_rows<BITS, ACTIVATION>(x, codes, scales, biases, y, p, weights, g,  \
                                  sg, lane, up_codes, up_scales, up_biases);   \
  }
STAGED_ROWS_GLU(affine_staged_rows_q4_glu, 4, FileBF16, GLU_BF16)
STAGED_ROWS_GLU(affine_staged_rows_q5_glu, 5, FileBF16, GLU_BF16)
STAGED_ROWS_GLU(affine_staged_rows_q6_glu, 6, FileBF16, GLU_BF16)
STAGED_ROWS_GLU(affine_staged_rows_q8_glu, 8, FileBF16, GLU_BF16)
STAGED_ROWS_GLU(affine_staged_rows_q4_swiglu, 4, FileBF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q5_swiglu, 5, FileBF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q6_swiglu, 6, FileBF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q8_swiglu, 8, FileBF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q4_swiglu_f16, 4, FileF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q5_swiglu_f16, 5, FileF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q6_swiglu_f16, 6, FileF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q8_swiglu_f16, 8, FileF16, GLU_FP32)
#define X(TYPE, NAME) STAGED_ROWS_GLU(affine_staged_rows_##NAME##_swiglu, GGML + TYPE, FileBF16, GLU_FP32)
QD_GGML_TYPES(X)
#undef X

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
#ifdef QD_MMA_TILES
  Affine<8, FileBF16> w = {qkv_codes, qkv_scales, qkv_biases};
  if (load_z)
    w = {z_codes, z_scales, z_biases};
  col += (load_z ? sg - 2 : sg) * 16;
#define PASS(N)                                                                \
  linear_blocks<N>(x, FirstRows{rows}, w, load_z ? z : qkv, load_z ? nz : nq,  \
                   false, k, p[4], 0, k, row + done * 8, 0, col, lane)
  BLOCK_PASSES((limit + 7) / 8, PASS)
#undef PASS
#else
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
#endif
}

inline float logistic(float x) { return 1.f / (1.f + exp(-x)); }

#ifdef QD_MMA_TILES
// hc_combine for 8 of the output columns.
template <uint BLOCKS>
inline void hc_blocks(device const B *x, Affine<8, FileBF16> w,
                      device const B *norm, device B *y, uint k, uint group,
                      uint row, uint rows, uint col, uint lane) {
  uint2 at = block_coord(lane);
  uint d = col + at.y;
  simdgroup_float8x8 sums[4][BLOCKS];
#pragma clang loop unroll(full)
  for (uint s = 0; s < 4; s += 2)
    accumulate_blocks(x, FirstRows{rows}, row, w, s * 2048 + d, w,
                      (s + 1) * 2048 + d, k, group, 0, k, at, sums[s],
                      sums[s + 1]);
#pragma clang loop unroll(full)
  for (uint b = 0; b < BLOCKS; ++b)
#pragma clang loop unroll(full)
    for (uint e = 0; e < 2; ++e) {
      uint r = row + b * 8 + at.x + e;
      if (r >= rows)
        continue;
      B sum = B(0);
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4; ++s) {
        B mix = B(sums[s][b].thread_elements()[e]);
        sum = B(sum + B(B(logistic(float(mix))) * norm[r * 8192 + s * 2048 + d]));
      }
      y[r * 2048 + d] = B(sum * .25f);
    }
}
#endif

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
#ifdef QD_MMA_TILES
  // Two SIMD groups take 8 columns each of the first half of the rows, and two
  // of the second.
  if (row >= rows)
    return;
  uint total = (min(limit, rows - row) + 7) / 8, each = (total + 1) / 2;
  uint skip = sg / 2 * each;
  Affine<8, FileBF16> w = {codes, scales, biases};
#define PASS(N)                                                                \
  hc_blocks<N>(x, w, norm, y, k, group, row + (skip + done) * 8, rows,         \
               col + sg % 2 * 8, lane)
  BLOCK_PASSES(min(each, total - skip), PASS)
#undef PASS
#else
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
#endif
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

#ifndef QD_MMA_TILES
// Four threads each unpack 16 values of one 64-input weight row. Padding
// separates rows in threadgroup memory. Two 32-channel tiles take 12 KiB.
constant uint GLU_STRIDE = 96, GLU_TILE = 32 * GLU_STRIDE;

template <uint BITS>
inline void stage_slice(threadgroup B *dst, thread const Slice<BITS> &slice) {
  if constexpr (BITS < GGML) {
    stage_affine<BITS, 16>(dst, slice.raw, slice.scale, slice.bias);
  } else {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i += 8) {
      B8 values;
#pragma clang loop unroll(full)
      for (uint c = 0; c < 8; ++c)
        values[c] = B(slice.weight(i + c));
      *(threadgroup B8 *)(dst + i) = values;
    }
  }
}

inline void glu_accumulate(thread const B4 (&current)[4][2],
                           threadgroup const B *tile, thread F8 (&acc)[2]) {
#pragma clang loop unroll(full)
  for (uint s = 0; s < 4; ++s) {
    B8 a, b0, b1;
#pragma clang loop unroll(full)
    for (uint h = 0; h < 2; ++h) {
      threadgroup const B *w = tile + s * 16 + h * 8 * GLU_STRIDE;
      B4 u0 = *(threadgroup const B4 *)w;
      B4 u1 = *(threadgroup const B4 *)(w + 16 * GLU_STRIDE);
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4; ++c) {
        a[h * 4 + c] = current[s][h][c];
        b0[h * 4 + c] = u0[c];
        b1[h * 4 + c] = u1[c];
      }
    }
    multiply_accumulate(acc[0], acc[1], a, b0, b1);
  }
}
#endif

// Gather each activation from its original token row and reuse it for both
// gate and up, which may have codes of different widths. The output stays in
// expert order for the down projection. Grid: (n / 32, bound, 1), width 128.
// Dense dispatches use m / 64 full tiles of contiguous rows without a map.
template <uint GATE, uint UP, bool GEGLU, bool DENSE = false>
kernel void affine_staged_glu_dual32(
    device const B *x, device const FileWord *gate,
    device const FileBF16 *gate_scales, device const FileBF16 *gate_biases,
    device B *out, device const uint *owner, device const uint *runs,
    device const FileWord *up, device const FileBF16 *up_scales,
    device const FileBF16 *up_biases, device const uint *source,
    constant uint *p [[buffer(15)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], n = p[1], m = p[2], group = p[3];
  uint col = g.x * 32, row = g.y * 64, limit, expert = 0;
  if constexpr (DENSE) {
    limit = 64;
  } else if (p[4]) {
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
#ifndef QD_MMA_TILES
  threadgroup B weights[2 * GLU_TILE];
  uint index = sg * 32 + lane, channel = index >> 2, shift = (index & 3) * 16;
#endif
  if constexpr (GEGLU) {
    // Gemma's configurable expert bank can span more than 2^32 codes.
    // Move to its slice once, keeping the hot loop's offsets 32-bit.
    ulong offset = ulong(expert) * n * k;
    gate += offset / 32 * GATE;
    up += offset / 32 * UP;
    gate_scales += offset / group;
    up_scales += offset / group;
    gate_biases += offset / group;
    up_biases += offset / group;
    expert = 0;
  }
#ifdef QD_MMA_TILES
  // Row 0 fills the end of a run's last tile, and a token picks an expert at
  // most once. Two zeros in a row are therefore padding from the second on,
  // and an 8-row block that starts there needs no output.
  uint used = (limit + 7) / 8;
  if (!DENSE && p[4])
    while (used > 1 && !(source[row + used * 8 - 9] | source[row + used * 8 - 8]))
      --used;
#define PASS(N)                                                                \
  glu_blocks<N, GEGLU ? GEGLU_FP32 : GLU_BF16>(                                \
      x, MappedRows<DENSE>{source}, Affine<GATE, FileBF16>{gate, gate_scales, gate_biases}, \
      Affine<UP, FileBF16>{up, up_scales, up_biases}, out, n, k, group,        \
      row + done * 8, expert * n, col + sg * 8, lane)
  BLOCK_PASSES(used, PASS)
#undef PASS
#else
  uint value = (expert * n + col + channel) * k + shift;
  threadgroup B *dst = weights + channel * GLU_STRIDE + shift;
  uint2 at = fragment_coord(lane);
  threadgroup const B *tile = weights + at.y * GLU_STRIDE + at.x;
  bool active = sg * 16 < limit;
  uint input_row = active ? row + sg * 16 + at.y : 0;
  device const B *x0 = x + ulong(DENSE ? input_row : source[input_row]) * k + at.x;
  device const B *x1 = x + ulong(DENSE ? input_row + 8 : source[input_row + 8]) * k + at.x;
  B4 current[4][2];
  F8 acc_g[2] = {F8(0), F8(0)}, acc_u[2] = {F8(0), F8(0)};

  stage_slice(dst, fetch_slice<GATE>(gate, gate_scales, gate_biases, value, group));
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
    Slice<UP> u = fetch_slice<UP>(up, up_scales, up_biases, value + first, group);
    if (active)
      glu_accumulate(current, tile, acc_g);
    stage_slice(dst + GLU_TILE, u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Slice<GATE> next;
    if (more)
      next = fetch_slice<GATE>(gate, gate_scales, gate_biases, value + first + 64, group);
    if (active)
      glu_accumulate(current, tile + GLU_TILE, acc_u);
    if (more) {
      stage_slice(dst, next);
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

  if (!active)
    return;
  ulong base = ulong(row + sg * 16 + at.y) * n + col + at.x;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 2; j++)
#pragma clang loop unroll(full)
    for (uint h = 0; h < 2; h++)
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4; c++) {
        B a = B(acc_g[j][h * 4 + c]), u = B(acc_u[j][h * 4 + c]);
        ulong index = base + h * 8 * ulong(n) + j * 16 + c;
        if constexpr (GEGLU)
          out[index] = gemma_geglu_value(a, u);
        else
          out[index] = B(a * gate_probability(a)) * u;
      }
#endif
}

#define DUAL_GLU(NAME, ...)                                                   \
  template [[host_name(NAME)]] kernel void                                    \
  affine_staged_glu_dual32<__VA_ARGS__>(                                      \
      device const B *, device const FileWord *, device const FileBF16 *,     \
      device const FileBF16 *, device B *, device const uint *,               \
      device const uint *, device const FileWord *, device const FileBF16 *,  \
      device const FileBF16 *, device const uint *, constant uint *, uint3,   \
      uint, uint);
DUAL_GLU("affine_staged_q4_glu_dual32", 4, 4, false)
DUAL_GLU("affine_staged_q4_glu_dense32", 4, 4, false, true)
DUAL_GLU("affine_staged_q5_glu_dual32", 5, 5, false)
DUAL_GLU("affine_staged_q6_glu_dual32", 6, 6, false)
DUAL_GLU("affine_staged_q8_glu_dual32", 8, 8, false)
DUAL_GLU("affine_staged_q4_glu_dual32_geglu", 4, 4, true)
#define DUAL_GEGLU(GATE, UP)                                                  \
  DUAL_GLU("affine_staged_q" #GATE "_q" #UP "_glu_dual32_geglu", GATE, UP, true)
DUAL_GEGLU(4, 5) DUAL_GEGLU(4, 6) DUAL_GEGLU(4, 8)
DUAL_GEGLU(5, 4) DUAL_GEGLU(5, 5) DUAL_GEGLU(5, 6) DUAL_GEGLU(5, 8)
DUAL_GEGLU(6, 4) DUAL_GEGLU(6, 5) DUAL_GEGLU(6, 6) DUAL_GEGLU(6, 8)
DUAL_GEGLU(8, 4) DUAL_GEGLU(8, 5) DUAL_GEGLU(8, 6) DUAL_GEGLU(8, 8)
#undef DUAL_GEGLU
#define X(TYPE, NAME) DUAL_GLU("affine_staged_" #NAME "_glu_dual32", GGML + TYPE, GGML + TYPE, false)
QD_GGML_TYPES(X)
#undef X
#undef DUAL_GLU
