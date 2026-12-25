#ifndef QUENCH_MATRIX_BLOCKS_H
#define QUENCH_MATRIX_BLOCKS_H
// Projections in 8x8 SIMD-group blocks, for the matrix library of GPUs without
// matrix units (QD_MMA_TILES). Include this after defining B and B4.
#include "affine_codes.h"
#include <metal_simdgroup_matrix>

// The codes of 16 consecutive weights: weight = code * scale + bias.
template <uint BITS> struct Slice {
  uint raw[(BITS + 1) / 2];
  float scale, bias;
  float code(uint i) const thread { return affine_code16<BITS>(raw, i); }
  float weight(uint i) const thread { return fma(code(i), scale, bias); }
  // The sum of input * weight, from those of input * code and of the inputs.
  float product(float codes, float inputs) const thread { return fma(scale, codes, bias * inputs); }
};

// A lane holds entries x and x + 1 of row y. Compute channels x rows with the
// weights on the left. Each SIMD group takes its own channels, unpacks its own
// weights and shares nothing, so all of them work even when a run has few rows.
inline uint2 block_coord(uint lane) {
  return uint2((lane & 8) / 2 + (lane & 1) * 2, ((lane >> 2) & 4) | ((lane >> 1) & 3));
}

inline simdgroup_float8x8 lane_block(float a, float b) {
  simdgroup_float8x8 m;
  m.thread_elements()[0] = a;
  m.thread_elements()[1] = b;
  return m;
}

struct FirstRows { // m rows, of which the last is read again past the end
  uint m;
  uint input(uint r) const { return min(r, m - 1); }
  bool stored(uint r) const { return r < m; }
};

// Multiply 8 * BLOCKS rows by two sets of 8 channels over inputs begin to end.
// This lane unpacks weight row ca of a and cb of b, whose slice(index, group)
// returns 16 weights. Block r of a sum holds rows row + r * 8 + x.
//
// The K order is free, so split 64 inputs into eight blocks by i % 8 and give
// column c of block j input 8 * c + j. A lane then reads 16 consecutive codes
// (columns x and x + 1) and 8 consecutive activations of two rows.
template <uint BLOCKS, typename WA, typename WB, typename ROWS>
inline void accumulate_blocks(device const B *x, ROWS source, uint row, WA a,
                              uint ca, WB b, uint cb, uint k, uint group,
                              uint begin, uint end, uint2 at,
                              thread simdgroup_float8x8 (&sum_a)[BLOCKS],
                              thread simdgroup_float8x8 (&sum_b)[BLOCKS]) {
  uint value_a = ca * k + at.x * 8, value_b = cb * k + at.x * 8;
  uint input[BLOCKS][2]; // 32-bit offsets into x keep the rows in few registers
#pragma clang loop unroll(full)
  for (uint r = 0; r < BLOCKS; ++r) {
    sum_a[r] = sum_b[r] = simdgroup_float8x8(0);
#pragma clang loop unroll(full)
    for (uint e = 0; e < 2; ++e)
      input[r][e] = source.input(row + r * 8 + at.x + e) * k + at.y * 8;
  }

  for (uint first = begin; first < end; first += 64) {
    auto codes_a = a.slice(value_a + first, group);
    auto codes_b = b.slice(value_b + first, group);
    simdgroup_float8x8 weight_a[8], weight_b[8];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; ++j)
#pragma clang loop unroll(full)
      for (uint e = 0; e < 2; ++e) {
        weight_a[j].thread_elements()[e] = codes_a.weight(e * 8 + j);
        weight_b[j].thread_elements()[e] = codes_b.weight(e * 8 + j);
      }
#pragma clang loop unroll(full)
    for (uint r = 0; r < BLOCKS; ++r) {
      B4 current[2][2];
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4; ++i)
        current[i / 2][i % 2] =
            *(device const B4 *)(x + (input[r][i / 2] + first + i % 2 * 4));
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8; ++j) {
        simdgroup_float8x8 right;
#pragma clang loop unroll(full)
        for (uint e = 0; e < 2; ++e)
          right.thread_elements()[e] = float(current[e][j / 4][j % 4]);
        // Finish writing the elements before the SIMD group multiplies.
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(sum_a[r], weight_a[j], right, sum_a[r]);
        simdgroup_multiply_accumulate(sum_b[r], weight_b[j], right, sum_b[r]);
      }
    }
  }
}

// Run PASS(N) for each N blocks of 8 rows, from block `done`. Constant counts
// keep the sums in registers. Take at most 32 rows at once: 64 need about a
// third more registers on an M1.
#define BLOCK_PASSES(BLOCKS, PASS)                                             \
  for (uint done = 0, blocks = (BLOCKS); done < blocks; done += 4)             \
    switch (min(blocks - done, 4u)) {                                          \
    case 1: PASS(1); break;                                                    \
    case 2: PASS(2); break;                                                    \
    case 3: PASS(3); break;                                                    \
    case 4: PASS(4); break;                                                    \
    }
#endif
