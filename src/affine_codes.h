// Codes of MLX affine matrices on the GPU: a little-endian stream of BITS-bit
// values along each row, so 16 consecutive codes fill 2 * BITS bytes.
#ifndef QUENCH_AFFINE_CODES_H
#define QUENCH_AFFINE_CODES_H
#include "file_affine.h"

// Read the codes of 16 consecutive weights. The last word of a 5-bit block has
// only two bytes left to read.
template <uint BITS>
inline void affine_load16(device const uchar *at, thread uint (&raw)[(BITS + 1) / 2]) {
#pragma clang loop unroll(full)
  for (uint i = 0; i < BITS / 2; ++i)
    raw[i] = *(device const FileWord *)(at + 4 * i);
  if constexpr (BITS % 2)
    raw[BITS / 2] = as_type<ushort>(uchar2(*(device const packed_uchar2 *)(at + 4 * (BITS / 2))));
}

// Code i from the words covering a 16- or 32-weight block.
template <uint BITS>
inline float affine_code16(thread const uint *raw, uint i) {
  uint bit = BITS * i, word = bit / 32, shift = bit % 32;
  uint value = raw[word] >> shift;
  if (shift + BITS > 32)
    value |= raw[word + 1] << (32 - shift);
  return float(value & ((1u << BITS) - 1));
}

#endif
