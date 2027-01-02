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
#include "inkling2_glu.h"
using namespace metal;
using namespace mpp::tensor_ops;
typedef bfloat B;
typedef vec<B, 4> B4;
typedef vec<B, 8> B8;
typedef vec<float, 8> F8;

// Padding each 64-value weight row keeps the two buffers' rows apart.
#ifdef QD_LINEAR_TILES
constant uint STRIDE = 64, TILE = 64 * STRIDE;
#else
constant uint STRIDE = 72, TILE = 64 * STRIDE;
#endif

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
constant uint GEGLU_FP32 = 3; // Gemma's tanh GELU
// Inkling's sigmoid and soft caps. scale has an expert's factors for both inputs
// and for the result.
constant uint GLU_SOFTCAP = 4;
inline B softcap_glu(B a, B up, float2 scale) {
  return B(softcapped_swiglu(float(a) * scale.x, float(up) * scale.x) * scale.y);
}

#ifdef QD_MMA_TILES
template <uint BITS, typename TABLE> struct Affine {
  device const FileWord *codes;
  device const TABLE *scales;
  device const TABLE *biases;
  Slice<BITS> slice(uint index, uint group) const {
    return fetch_slice<BITS>(codes, scales, biases, index, group);
  }
};

template <uint ACTIVATION> inline B activate(B a, B up, float2 scale) {
  if constexpr (ACTIVATION == GEGLU_FP32)
    return gemma_geglu_value(a, up);
  else if constexpr (ACTIVATION == GLU_SOFTCAP)
    return softcap_glu(a, up, scale);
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
                       uint group, uint row, uint bank, uint col, uint lane,
                       float2 scale = float2(1)) {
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
            B(sum_g[r].thread_elements()[e]), B(sum_u[r].thread_elements()[e]), scale);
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
    } else if constexpr (BITS == 3) {
      uint bit = 3u * i, widx = bit >> 5, s = bit & 31u;
      uint v24 = raw[widx] >> s;
      if (s > 8u)
        v24 |= raw[widx + 1u] << (32u - s);
#pragma clang loop unroll(full)
      for (uint p = 0; p < 4u; ++p) {
        uint pair = ((v24 >> (6u * p)) & 7u) | (((v24 >> (6u * p + 3u)) & 7u) << 16);
        half2 q = as_type<half2>(0x64006400u | pair) - 1024.0h;
        float2 v = fma(float2(q), float2(scale), float2(bias));
        values[2u * p] = B(v.x);
        values[2u * p + 1u] = B(v.y);
      }
    } else if constexpr (BITS == 5 || BITS == 6) {
      // Eight 5-bit (40 bits) or 6-bit (48 bits) codes always span at most two words.
      uint bit = BITS * i, widx = bit >> 5, s = bit & 31u;
      ulong bits64 = (ulong(raw[widx]) | (ulong(raw[widx + 1u]) << 32)) >> s;
      constexpr uint MASK = (1u << BITS) - 1u;
#pragma clang loop unroll(full)
      for (uint p = 0; p < 4u; ++p) {
        uint lo = uint(bits64 >> (2u * BITS * p)) & MASK;
        uint hi = uint(bits64 >> (2u * BITS * p + BITS)) & MASK;
        half2 q = as_type<half2>(0x64006400u | lo | (hi << 16)) - 1024.0h;
        float2 v = fma(float2(q), float2(scale), float2(bias));
        values[2u * p] = B(v.x);
        values[2u * p + 1u] = B(v.y);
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
      for (uint p = 0; p < 2u; ++p) {                                          \
        float sc = packed[p].scale, bi = packed[p].bias;                       \
        _Pragma("clang loop unroll(full)")                                     \
        for (uint w = 0; w < 4u; w += 2u) {                                    \
          B8 values;                                                           \
          _Pragma("clang loop unroll(full)")                                   \
          for (uint j = 0; j < 2u; ++j) {                                      \
            uint word = packed[p].codes[w + j];                                \
            half2 even = as_type<half2>((word & 0x00ff00ffu) | 0x64006400u) - 1024.0h; \
            half2 odd = as_type<half2>(((word >> 8) & 0x00ff00ffu) | 0x64006400u) - 1024.0h; \
            float2 ve = fma(float2(even), float2(sc), float2(bi));             \
            float2 vo = fma(float2(odd), float2(sc), float2(bi));              \
            values[j * 4u + 0u] = B(ve.x);                                     \
            values[j * 4u + 1u] = B(vo.x);                                     \
            values[j * 4u + 2u] = B(ve.y);                                     \
            values[j * 4u + 3u] = B(vo.y);                                     \
          }                                                                    \
          *(threadgroup B8 *)(dst + p * 16u + w * 4u) = values;                \
        }                                                                      \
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

#ifdef QD_LINEAR_TILES
// Layout-independent MPP helpers: stage 64-input tiles of X and W in
// threadgroup memory and consume them via tensor_inline + matmul2d +
// get_multidimensional_index(). Zero opaque lane assumptions (Apple10/11+ safe).
template <uint BITS, uint N_TILE, typename TABLE>
inline void linear_stage_weights(device const FileWord *codes,
                                 device const TABLE *scales,
                                 device const TABLE *biases,
                                 threadgroup B *w_tile, uint k, uint n,
                                 uint group, uint first, uint col, uint expert,
                                 uint tid, uint threads) {
  for (uint s = tid; s < N_TILE * 4u; s += threads) {
    uint ch = s >> 2, off = (s & 3u) * 16u;
    uint idx = (expert * n + col + ch) * k + first + off;
    Slice<BITS> sl = fetch_slice<BITS>(codes, scales, biases, idx, group);
    threadgroup B *dst = w_tile + ch * 64u + off;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i)
      dst[i] = B(sl.weight(i));
  }
}

template <uint ROWS, typename ROW_SRC>
inline void linear_stage_inputs(device const B *x, ROW_SRC src,
                                threadgroup B *x_tile, uint k, uint first,
                                uint row, uint limit, uint last_row, uint tid,
                                uint threads) {
  for (uint s = tid; s < ROWS * 8u; s += threads) {
    uint r = s >> 3, off = (s & 7u) * 8u;
    threadgroup B8 *dst = (threadgroup B8 *)(x_tile + r * 64u + off);
    if (r < limit) {
      uint in_r = min(src.input(row + r), last_row);
      *dst = *(device const B8 *)(x + ulong(in_r) * k + first + off);
    } else {
      *dst = B8(B(0));
    }
  }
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
  uint col = g.x * 64, row = g.y * ROWS, limit, expert = 0, trim8 = 0;
  if (p[4]) {
    if (g.y >= runs[0])
      return;
    uint run = runs[1 + g.y];
    uint tile_rows = p[4] == 2 ? 16 : 32;
    uint first_tile = run & 0xffffffu;
    row = first_tile * tile_rows;
    limit = ((run >> 24) & 0xfu) * tile_rows;
    trim8 = (run >> 28) & 0x3u;
    expert = owner[first_tile];
  } else {
    limit = min(ROWS, m - row);
  }

#ifdef QD_LINEAR_TILES
  uint real_limit = limit > trim8 * 8u ? limit - trim8 * 8u : 8u;
  constexpr uint SGS = ROWS / 16u;
  constexpr uint THREADS = SGS * 32u;
  uint tid = sg * 32u + lane;
  threadgroup B *w_tile = weights;
  threadgroup B *x_tile = weights + TILE;
  using t_a = tensor<threadgroup B, extents<int, 64, ROWS>, tensor_inline>;
  using t_b = tensor<threadgroup B, extents<int, 64, 64>, tensor_inline>;
  t_a ta(x_tile, extents<int, 64, ROWS>());
  t_b tb(w_tile, extents<int, 64, 64>());
  constexpr auto spec = matmul2d_descriptor(
      ROWS, 64, 64, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroups<SGS>> op;
  auto acc = op.template get_destination_cooperative_tensor<t_a, t_b, float>();
  auto acc_u = op.template get_destination_cooperative_tensor<t_a, t_b, float>();
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) {
      acc[i] = 0.f;
      if constexpr (GLU)
        acc_u[i] = 0.f;
    }
  FirstRows src{m};
  for (uint first = begin; first < end; first += 64u) {
    linear_stage_inputs<ROWS>(x, src, x_tile, k, first, row, limit, m - 1u, tid, THREADS);
    linear_stage_weights<BITS, 64u>(codes, scales, biases, w_tile, k, n, group,
                                    first, col, expert, tid, THREADS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(ta, tb, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (GLU) {
      linear_stage_weights<BITS, 64u>(up_codes, up_scales, up_biases, w_tile, k, n,
                                      group, first, col, expert, tid, THREADS);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb, acc_u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) {
      auto xy = acc.get_multidimensional_index(i);
      uint r_off = uint(xy[1]), c_off = uint(xy[0]);
      if (r_off >= real_limit || row + r_off >= m)
        continue;
      ulong index = ulong(row + r_off) * n + col + c_off;
      if constexpr (GLU) {
        B a = B(acc[i]), u = B(acc_u[i]);
        ((device B *)out)[index] = B(a * gate_probability(a)) * u;
      } else if (parts == 1u) {
        ((device B *)out)[index] = B(acc[i]);
      } else {
        ((device float *)out)[g.z * ulong(m) * n + index] = acc[i];
      }
    }
#elif defined(QD_MMA_TILES)
  // Each SIMD group takes 16 channels of 64 rows. Skip trailing 8-row padding
  // blocks marked by trim8 in the run entry.
  uint real_limit = limit > trim8 * 8u ? limit - trim8 * 8u : 8u;
  uint skip = sg / 4 * 64;
  if (skip >= real_limit)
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
    BLOCK_PASSES((min(real_limit - skip, 64u) + 7) / 8, PASS)
#undef PASS
  } else {
    bool partial = parts > 1;
    if (partial)
      out = (device float *)out + g.z * ulong(m) * n;
#define PASS(N)                                                                \
  linear_blocks<N>(x, FirstRows{m}, w, out, n, partial, k, group, begin, end,  \
                   row + done * 8, bank, col, lane)
    BLOCK_PASSES((min(real_limit - skip, 64u) + 7) / 8, PASS)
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

#ifdef QD_LINEAR_TILES
#define STAGED_KERNEL(NAME, BITS, ROWS)                                        \
  kernel void NAME(device const B *x, device const FileWord *codes,            \
                   device const FileBF16 *scales,                              \
                   device const FileBF16 *biases,                              \
                   device void *out, device const uint *owner,                 \
                   device const uint *runs, constant uint *p [[buffer(15)]],   \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup B weights[(ROWS == 128 ? 3 : 2) * TILE];                       \
    staged<BITS, ROWS>(x, codes, scales, biases, out, owner, runs, p, weights, \
                       g, sg, lane);                                           \
  }
#else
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
#endif
STAGED_KERNEL(affine_staged_q3, 3, 64)
STAGED_KERNEL(affine_staged_q4, 4, 64)
STAGED_KERNEL(affine_staged_q8, 8, 64)
STAGED_KERNEL(affine_staged_q6, 6, 64)
STAGED_KERNEL(affine_staged_q5, 5, 64)
STAGED_KERNEL(affine_staged_q4_rows128, 4, 128)
STAGED_KERNEL(affine_staged_q5_rows128, 5, 128)
STAGED_KERNEL(affine_staged_q6_rows128, 6, 128)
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
#ifdef QD_LINEAR_TILES
  uint tid = sg * 32u + lane;
  threadgroup B *w_tile = weights;
  threadgroup B *x_tile = weights + TILE;
  using t_a = tensor<threadgroup B, extents<int, 64, 64>, tensor_inline>;
  using t_b = tensor<threadgroup B, extents<int, 64, 64>, tensor_inline>;
  t_a ta(x_tile, extents<int, 64, 64>());
  t_b tb(w_tile, extents<int, 64, 64>());
  constexpr auto spec = matmul2d_descriptor(
      64, 64, 64, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<t_a, t_b, float>();
  auto acc_u = op.template get_destination_cooperative_tensor<t_a, t_b, float>();
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) {
      acc[i] = 0.f;
      if constexpr (ACTIVATION != LINEAR)
        acc_u[i] = 0.f;
    }
  FirstRows src{m};
  for (uint first = 0; first < k; first += 64u) {
    linear_stage_inputs<64u>(x, src, x_tile, k, first, row, limit, m - 1u, tid, 128u);
    linear_stage_weights<BITS, 64u>(codes, scales, biases, w_tile, k, n, group,
                                    first, col, 0u, tid, 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(ta, tb, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (ACTIVATION != LINEAR) {
      linear_stage_weights<BITS, 64u>(up_codes, up_scales, up_biases, w_tile, k, n,
                                      group, first, col, 0u, tid, 128u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb, acc_u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) {
      auto xy = acc.get_multidimensional_index(i);
      uint r_off = uint(xy[1]), c_off = uint(xy[0]);
      if (r_off >= limit || row + r_off >= m)
        continue;
      B value = B(acc[i]);
      if constexpr (ACTIVATION != LINEAR)
        value = activate<ACTIVATION>(value, B(acc_u[i]), float2(1));
      y[ulong(row + r_off) * p[4] + p[5] + col + c_off] = value;
    }
#elif defined(QD_MMA_TILES)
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

#ifndef QD_MMA_TILES
inline void multiply_accumulate_half(thread F8 &c0, thread F8 &c1, B8 a, vec<half, 8> b0,
                                     vec<half, 8> b1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) op;
  auto left = op.get_left_input_cooperative_tensor<B, half, float>();
  auto right = op.get_right_input_cooperative_tensor<B, half, float>();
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
#endif

// Short packed projections. Eight SIMD groups split K across 16 rows by 32
// channels, using half weights (11-bit mantissa) and vectorized binary16 byte
// unpack, then combine partials once in threadgroup memory.
template <uint TYPE>
inline void packed_short(device const B *x, device const FileWord *codes, device B *out,
                         uint k, uint n, uint rows, uint col, uint sg, uint lane,
                         threadgroup float (*partial)[32][16]) {
#ifdef QD_MMA_TILES
  (void)partial;
  // Older GPUs already use exact 8x8 blocks. Keep the same accumulation order.
  if (sg)
    return;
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
  for (uint base = sg * 16u; base < k; base += 128u) {
    Packed16 slice = ggml_slice<TYPE>((device const uchar *)codes, channel * k + base);
    B8 a;
    vec<half, 8> right[2];
    B4 x0 = *(device const B4 *)(lo + base), x1 = *(device const B4 *)(hi + base);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      a[i] = x0[i];
      a[i + 4] = x1[i];
    }
    // Constant indices keep the fragments in registers. The two bits of
    // part occupy lane bits 0 and 3. After both exchanges, group i holds
    // the four half weights this lane needs from channel at.y + 8*i.
    uint2 group[4];
    float sc = slice.scale, bi = slice.bias;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      uint word = slice.codes[i];
      half2 even = as_type<half2>((word & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
      half2 odd = as_type<half2>(((word >> 8) & 0x00ff00ffu) | 0x64006400u) - 1024.0h;
      float2 ve = fma(float2(even), float2(sc), float2(bi));
      float2 vo = fma(float2(odd), float2(sc), float2(bi));
      group[i] = as_type<uint2>(half4(half(ve.x), half(vo.x), half(ve.y), half(vo.y)));
    }
    transpose_pair<1>(group[0], group[1], lane);
    transpose_pair<1>(group[2], group[3], lane);
    transpose_pair<8>(group[0], group[2], lane);
    transpose_pair<8>(group[1], group[3], lane);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      half4 block = as_type<half4>(group[i]);
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4; ++c)
        right[i >> 1][(i & 1) * 4 + c] = block[c];
    }
    multiply_accumulate_half(acc0, acc1, a, right[0], right[1]);
  }
  if (sg) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
      partial[sg - 1u][lane][i] = acc0[i];
      partial[sg - 1u][lane][8u + i] = acc1[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg)
    return;
#pragma clang loop unroll(full)
  for (uint z = 0; z < 7u; ++z) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
      acc0[i] += partial[z][lane][i];
      acc1[i] += partial[z][lane][8u + i];
    }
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
      uint g [[threadgroup_position_in_grid]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]],                               \
      uint lane [[thread_index_in_simdgroup]]) {                                \
    threadgroup float partial[7][32][16];                                       \
    packed_short<TYPE>(x, codes, out, p[0], p[1], p[4], g * 32u, sg, lane,      \
                       partial);                                                \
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
STAGED_ROWS_KERNEL(affine_staged_rows_q3, 3, FileBF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q4, 4, FileBF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q5, 5, FileBF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q6, 6, FileBF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q8, 8, FileBF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q3_f16, 3, FileF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q4_f16, 4, FileF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q5_f16, 5, FileF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q6_f16, 6, FileF16)
STAGED_ROWS_KERNEL(affine_staged_rows_q8_f16, 8, FileF16)
#define X(TYPE, NAME) STAGED_ROWS_KERNEL(affine_staged_rows_##NAME, GGML + TYPE, FileBF16)
QD_GGML_TYPES(X)
#undef X

// Staged 64x64 tiled prefill for non-uniform 4-bit LUT4 (w = scale * lut[q] + bias).
#ifdef QD_MMA_TILES
struct Lut4Slice {
  uint raw[2];
  float scale, bias;
  const thread float *book;
  float weight(uint i) const thread {
    return fma(book[(raw[i >> 3] >> ((i & 7u) * 4u)) & 15u], scale, bias);
  }
};

template <typename TABLE> struct Lut4Weight {
  device const FileWord *codes;
  device const TABLE *scales;
  device const TABLE *biases;
  const thread float *book;
  Lut4Slice slice(uint index, uint group) const {
    device const FileWord *w = codes + (index >> 3);
    return {{w[0], w[1]}, float(scales[index >> ctz(group)]),
            float(biases[index >> ctz(group)]), book};
  }
};
#endif

template <typename TABLE>
inline void staged_rows_lut4(device const B *x, device const FileWord *codes,
                             device const TABLE *scales,
                             device const TABLE *biases,
                             device const TABLE *lut, device B *y,
                             constant uint *p, threadgroup B *weights,
                             uint3 g, uint sg, uint lane) {
  uint k = p[0], m = p[2], group = p[3];
  uint col = g.x * 64u, row = g.y * 64u, limit = min(64u, m - row);
  float book[16];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i)
    book[i] = float(lut[i]);
#ifdef QD_MMA_TILES
  Lut4Weight<TABLE> w = {codes, scales, biases, book};
  uint2 at = block_coord(lane);
  uint c_col = col + sg * 16u;
#define PASS(N)                                                                \
  {                                                                            \
    simdgroup_float8x8 sums[2][N];                                             \
    accumulate_blocks(x, FirstRows{m}, row + done * 8u, w, c_col + at.y, w,    \
                      c_col + 8u + at.y, k, group, 0u, k, at, sums[0],         \
                      sums[1]);                                                \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint r = 0; r < N; ++r)                                               \
      _Pragma("clang loop unroll(full)")                                       \
      for (uint e = 0; e < 2u; ++e) {                                          \
        uint to = row + (done + r) * 8u + at.x + e;                            \
        if (to >= m)                                                           \
          continue;                                                            \
        _Pragma("clang loop unroll(full)")                                     \
        for (uint c = 0; c < 2u; ++c)                                          \
          y[ulong(to) * p[4] + p[5] + c_col + c * 8u + at.y] =                 \
              B(sums[c][r].thread_elements()[e]);                              \
      }                                                                        \
  }
  BLOCK_PASSES((limit + 7u) / 8u, PASS)
#undef PASS
  (void)weights;
#else
  uint index = sg * 32u + lane, channel = index >> 1, shift = (index & 1u) * 32u;
  uint value = (col + channel) * k + shift;
  uint raw[4];
  float scale, bias;
#define LUT4_FETCH(first)                                                      \
  {                                                                            \
    device const FileWord *word = codes + ((value + (first)) >> 3);            \
    raw[0] = word[0]; raw[1] = word[1]; raw[2] = word[2]; raw[3] = word[3];    \
    scale = float(scales[(value + (first)) >> ctz(group)]);                    \
    bias = float(biases[(value + (first)) >> ctz(group)]);                     \
  }
#define LUT4_STORE(tile)                                                       \
  {                                                                            \
    threadgroup B *dst = weights + (tile) * TILE + channel * STRIDE + shift;   \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint w = 0; w < 4u; ++w) {                                            \
      uint word = raw[w];                                                      \
      B8 vals;                                                                 \
      _Pragma("clang loop unroll(full)")                                       \
      for (uint c = 0; c < 8u; ++c)                                            \
        vals[c] = B(fma(book[(word >> (4u * c)) & 15u], scale, bias));         \
      *(threadgroup B8 *)(dst + w * 8u) = vals;                                \
    }                                                                          \
  }
  uint2 at = fragment_coord(lane);
  bool active = sg * 16u < limit;
  uint input_row = active ? row + sg * 16u + at.y : 0u;
  device const B *x0 = x + ulong(min(input_row, m - 1u)) * k + at.x;
  device const B *x1 = x + ulong(min(input_row + 8u, m - 1u)) * k + at.x;
  B4 current[4][2], next[4][2];
  F8 acc[4];
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4u; ++j)
    acc[j] = F8(0);
  LUT4_FETCH(0u)
  LUT4_STORE(0u)
  if (active) {
#pragma clang loop unroll(full)
    for (uint s = 0; s < 4u; ++s) {
      current[s][0] = *(device const B4 *)(x0 + s * 16u);
      current[s][1] = *(device const B4 *)(x1 + s * 16u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint first = 0, step = 0; first < k; first += 64u, ++step) {
    bool more = first + 64u < k;
    if (more)
      LUT4_FETCH(first + 64u)
    if (active) {
      uint ahead = more ? first + 64u : first;
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4u; ++s) {
        next[s][0] = *(device const B4 *)(x0 + ahead + s * 16u);
        next[s][1] = *(device const B4 *)(x1 + ahead + s * 16u);
      }
      threadgroup const B *tile = weights + (step & 1u) * TILE + at.y * STRIDE + at.x;
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4u; ++s) {
        B8 a;
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
          a[c] = current[s][0][c];
          a[4u + c] = current[s][1][c];
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; j += 2u) {
          threadgroup const B *w0 = tile + j * 16u * STRIDE + s * 16u;
          threadgroup const B *w1 = w0 + 16u * STRIDE;
          B8 b0, b1;
#pragma clang loop unroll(full)
          for (uint h = 0; h < 2u; ++h) {
            B4 u0 = *(threadgroup const B4 *)(w0 + h * 8u * STRIDE);
            B4 u1 = *(threadgroup const B4 *)(w1 + h * 8u * STRIDE);
#pragma clang loop unroll(full)
            for (uint c = 0; c < 4u; ++c) {
              b0[h * 4u + c] = u0[c];
              b1[h * 4u + c] = u1[c];
            }
          }
          multiply_accumulate(acc[j], acc[j + 1u], a, b0, b1);
        }
      }
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4u; ++s) {
        current[s][0] = next[s][0];
        current[s][1] = next[s][1];
      }
    }
    if (more)
      LUT4_STORE((step + 1u) & 1u)
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef LUT4_FETCH
#undef LUT4_STORE
  if (!active)
    return;
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2u; ++h) {
    uint r = row + sg * 16u + at.y + h * 8u;
    if (r >= m)
      continue;
    device B *out = y + ulong(r) * p[4] + p[5] + col + at.x;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j)
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c)
        out[j * 16u + c] = B(acc[j][h * 4u + c]);
  }
#endif
}

#define STAGED_ROWS_LUT4_KERNEL(NAME, TABLE)                                   \
  kernel void NAME(device const B *x, device const FileWord *codes,            \
                   device const TABLE *scales, device const TABLE *biases,     \
                   device const TABLE *lut, device B *y,                       \
                   constant uint *p [[buffer(15)]],                            \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]],                 \
                   uint lane [[thread_index_in_simdgroup]]) {                  \
    threadgroup B weights[2 * TILE];                                           \
    staged_rows_lut4<TABLE>(x, codes, scales, biases, lut, y, p, weights, g,   \
                            sg, lane);                                         \
  }
STAGED_ROWS_LUT4_KERNEL(affine_staged_rows_lut4, FileBF16)
STAGED_ROWS_LUT4_KERNEL(affine_staged_rows_lut4_f16, FileF16)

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
STAGED_ROWS_GLU(affine_staged_rows_q3_glu, 3, FileBF16, GLU_BF16)
STAGED_ROWS_GLU(affine_staged_rows_q4_glu, 4, FileBF16, GLU_BF16)
STAGED_ROWS_GLU(affine_staged_rows_q5_glu, 5, FileBF16, GLU_BF16)
STAGED_ROWS_GLU(affine_staged_rows_q6_glu, 6, FileBF16, GLU_BF16)
STAGED_ROWS_GLU(affine_staged_rows_q8_glu, 8, FileBF16, GLU_BF16)
STAGED_ROWS_GLU(affine_staged_rows_q3_swiglu, 3, FileBF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q4_swiglu, 4, FileBF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q5_swiglu, 5, FileBF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q6_swiglu, 6, FileBF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q8_swiglu, 8, FileBF16, GLU_FP32)
STAGED_ROWS_GLU(affine_staged_rows_q3_swiglu_f16, 3, FileF16, GLU_FP32)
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
// ggml's blocks hold their scales, so with GLU_SOFTCAP the buffers for them have
// an FP32 factor per expert instead: gate_scales for both inputs and up_scales
// for the result. p[5] says whether they are there.
template <uint GATE, uint UP, uint ACTIVATION, bool DENSE = false>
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
  uint col = g.x * 32, row = g.y * 64, limit, expert = 0, trim8 = 0;
  if constexpr (DENSE) {
    limit = 64;
  } else if (p[4]) {
    if (g.y >= runs[0])
      return;
    uint run = runs[1 + g.y];
    uint tile_rows = p[4] == 2 ? 16 : 32;
    uint first_tile = run & 0xffffffu;
    row = first_tile * tile_rows;
    limit = ((run >> 24) & 0xfu) * tile_rows;
    trim8 = (run >> 28) & 0x3u;
    expert = owner[first_tile];
  } else {
    limit = min(64u, m - row);
  }
#ifndef QD_MMA_TILES
  threadgroup B weights[2 * GLU_TILE];
  uint index = sg * 32 + lane, channel = index >> 2, shift = (index & 3) * 16;
#endif
  if constexpr (ACTIVATION == GEGLU_FP32 && GATE < GGML) {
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
  float2 scale = 1;
  if constexpr (ACTIVATION == GLU_SOFTCAP)
    if (p[5])
      scale = float2(((device const float *)gate_scales)[expert],
                     ((device const float *)up_scales)[expert]);
#ifdef QD_LINEAR_TILES
  uint real_limit = limit;
  if (!DENSE && p[4]) {
    uint used = (limit + 7) / 8;
    used = trim8 < used ? used - trim8 : 1u;
    while (used > 1 && !(source[row + used * 8 - 9] | source[row + used * 8 - 8]))
      --used;
    real_limit = used * 8u;
    if (real_limit > limit)
      real_limit = limit;
  }
  threadgroup B x_tile[64u * 64u];
  threadgroup B w_tile[32u * 64u];
  uint tid = sg * 32u + lane;
  using t_a = tensor<threadgroup B, extents<int, 64, 64>, tensor_inline>;
  using t_b = tensor<threadgroup B, extents<int, 64, 32>, tensor_inline>;
  t_a ta(x_tile, extents<int, 64, 64>());
  t_b tb(w_tile, extents<int, 64, 32>());
  constexpr auto spec = matmul2d_descriptor(
      64, 32, 64, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto acc_g = op.template get_destination_cooperative_tensor<t_a, t_b, float>();
  auto acc_u = op.template get_destination_cooperative_tensor<t_a, t_b, float>();
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc_g.get_capacity(); ++i)
    if (acc_g.is_valid_element(i)) {
      acc_g[i] = 0.f;
      acc_u[i] = 0.f;
    }
  MappedRows<DENSE> src{source};
  for (uint first = 0; first < k; first += 64u) {
    linear_stage_inputs<64u>(x, src, x_tile, k, first, row, limit, 0xffffffffu, tid, 128u);
    linear_stage_weights<GATE, 32u>(gate, gate_scales, gate_biases, w_tile, k, n,
                                    group, first, col, expert, tid, 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(ta, tb, acc_g);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    linear_stage_weights<UP, 32u>(up, up_scales, up_biases, w_tile, k, n,
                                  group, first, col, expert, tid, 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(ta, tb, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc_g.get_capacity(); ++i)
    if (acc_g.is_valid_element(i)) {
      auto xy = acc_g.get_multidimensional_index(i);
      uint r_off = uint(xy[1]), c_off = uint(xy[0]);
      if (r_off >= real_limit)
        continue;
      out[ulong(row + r_off) * n + col + c_off] =
          activate<ACTIVATION>(B(acc_g[i]), B(acc_u[i]), scale);
    }
#elif defined(QD_MMA_TILES)
  // Skip trailing 8-row padding blocks marked by trim8, then fall back to
  // checking zero-padded source rows for callers that leave trim8 unset.
  uint used = (limit + 7) / 8;
  if (!DENSE && p[4]) {
    used = trim8 < used ? used - trim8 : 1u;
    while (used > 1 && !(source[row + used * 8 - 9] | source[row + used * 8 - 8]))
      --used;
  }
#define PASS(N)                                                                \
  glu_blocks<N, ACTIVATION>(                                                   \
      x, MappedRows<DENSE>{source}, Affine<GATE, FileBF16>{gate, gate_scales, gate_biases}, \
      Affine<UP, FileBF16>{up, up_scales, up_biases}, out, n, k, group,        \
      row + done * 8, expert * n, col + sg * 8, lane, scale)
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
        if constexpr (ACTIVATION == GEGLU_FP32)
          out[index] = gemma_geglu_value(a, u);
        else if constexpr (ACTIVATION == GLU_SOFTCAP)
          out[index] = softcap_glu(a, u, scale);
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
DUAL_GLU("affine_staged_q3_glu_dual32", 3, 3, GLU_BF16)
DUAL_GLU("affine_staged_q4_glu_dual32", 4, 4, GLU_BF16)
DUAL_GLU("affine_staged_q4_glu_dense32", 4, 4, GLU_BF16, true)
DUAL_GLU("affine_staged_q5_glu_dual32", 5, 5, GLU_BF16)
DUAL_GLU("affine_staged_q6_glu_dual32", 6, 6, GLU_BF16)
DUAL_GLU("affine_staged_q8_glu_dual32", 8, 8, GLU_BF16)
DUAL_GLU("affine_staged_q4_glu_dual32_geglu", 4, 4, GEGLU_FP32)
#define DUAL_GEGLU(GATE, UP)                                                  \
  DUAL_GLU("affine_staged_q" #GATE "_q" #UP "_glu_dual32_geglu", GATE, UP, GEGLU_FP32)
DUAL_GEGLU(3, 3) DUAL_GEGLU(3, 4) DUAL_GEGLU(3, 5) DUAL_GEGLU(3, 6) DUAL_GEGLU(3, 8)
DUAL_GEGLU(4, 3) DUAL_GEGLU(4, 5) DUAL_GEGLU(4, 6) DUAL_GEGLU(4, 8)
DUAL_GEGLU(5, 3) DUAL_GEGLU(5, 4) DUAL_GEGLU(5, 5) DUAL_GEGLU(5, 6) DUAL_GEGLU(5, 8)
DUAL_GEGLU(6, 3) DUAL_GEGLU(6, 4) DUAL_GEGLU(6, 5) DUAL_GEGLU(6, 6) DUAL_GEGLU(6, 8)
DUAL_GEGLU(8, 3) DUAL_GEGLU(8, 4) DUAL_GEGLU(8, 5) DUAL_GEGLU(8, 6) DUAL_GEGLU(8, 8)
#undef DUAL_GEGLU
#define X(TYPE, NAME)                                                         \
  DUAL_GLU("affine_staged_" #NAME "_glu_dual32", GGML + TYPE, GGML + TYPE, GLU_BF16)          \
  DUAL_GLU("affine_staged_" #NAME "_glu_dual32_geglu", GGML + TYPE, GGML + TYPE, GEGLU_FP32)  \
  DUAL_GLU("affine_staged_" #NAME "_glu_dual32_softcap", GGML + TYPE, GGML + TYPE, GLU_SOFTCAP)
QD_GGML_TYPES(X)
#undef X
#undef DUAL_GLU
