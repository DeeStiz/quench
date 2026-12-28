#ifndef QUENCH_ATTENTION_BLOCKS_H
#define QUENCH_ATTENTION_BLOCKS_H
// Softmax attention in 8x8 SIMD-group blocks, for the matrix library of GPUs
// without matrix units (QD_MMA_TILES). Include this after defining B and B4.
//
// A threadgroup works through a window of keys in two phases. First its SIMD
// groups divide the rows and keys, score them over all channels and leave the
// weights in threadgroup memory. Then they divide the output channels and
// multiply the weights by the values. That takes two barriers per window, and
// each group finishes its own sums, so no partial sums are exchanged.
//
// A lane holds columns x and x + 1 of row y of a block (block_coord). Channel
// order is free, so split 32 channels into four blocks and give column c of
// block t channel 4 * c + t. A lane then reads 8 consecutive channels of a key.
#include "matrix_blocks.h"
#include "nvfp4.h"
#include "kv_q8.h"

// Keys or values of one head, DIM channels each. load() returns 8 channels from
// a multiple of 8.
struct CacheBF16 {
  enum { DIM = 256 };
  device const B *base;
  vec<B, 8> load(uint key, uint channel) const {
    return *(device const vec<B, 8> *)(base + (key * 256 + channel));
  }
};
struct CacheNVFP4 {
  enum { DIM = 256 };
  device const uchar *base;
  vec<half, 8> load(uint key, uint channel) const {
    device const uchar *row = base + key * NVFP4_ROW_BYTES;
    return nvfp4_decode8_h(*(device const uint *)(row + channel / 2),
                           *(device const half *)(row + 128 + channel / 16 * 2));
  }
};
struct CacheQ8 {
  enum { DIM = 256 };
  device const uchar *base;
  vec<half, 8> load(uint key, uint channel) const {
    return kv_q8_load8_h(base + ulong(key) * KV_Q8_ROW_BYTES, channel, 256u);
  }
};

// The weights of ROWS * 8 rows and PARTS * KEYS * 8 keys. A part is what one
// SIMD group scores. Its weights are relative to its own largest logit.
template <uint ROWS, uint PARTS, uint KEYS> struct Window {
  float weight[ROWS * 8][PARTS * KEYS * 8];
  float peak[ROWS * 8][PARTS], mass[ROWS * 8][PARTS];
};

// The running softmax of row y of each block, and its sums over the values.
template <uint ROWS, uint CHANNELS> struct Attention {
  simdgroup_float8x8 out[ROWS][CHANNELS][4];
  float largest[ROWS], denom[ROWS];
};

// out[rows, channels] += weight(block, key)[rows, 8 keys] * values[8 keys, channels]
// for the keys that a block of rows can see.
template <uint ROWS, uint CHANNELS, typename SOURCE, typename CACHE, typename WEIGHT>
inline void add_values(thread simdgroup_float8x8 (&out)[ROWS][CHANNELS][4],
                       SOURCE source, CACHE values, uint channel, uint first,
                       uint limit, uint2 at, WEIGHT weight) {
  for (uint key = first; key < limit; key += 8) {
    uint token = source.key(key + at.y);
#pragma clang loop unroll(full)
    for (uint c = 0; c < CHANNELS; ++c) {
      auto v = values.load(token, channel + c * 32 + at.x * 4);
      simdgroup_float8x8 right[4];
#pragma clang loop unroll(full)
      for (uint t = 0; t < 4; ++t)
        right[t] = lane_block(v[t], v[4 + t]);
#pragma clang loop unroll(full)
      for (uint r = 0; r < ROWS; ++r) {
        if (key >= source.block_end(r))
          continue;
        float2 w = weight(r, key);
        simdgroup_float8x8 left = lane_block(w.x, w.y);
        // Finish writing the elements before the SIMD group multiplies.
        simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
        for (uint t = 0; t < 4; ++t)
          simdgroup_multiply_accumulate(out[r][c][t], left, right[t], out[r][c][t]);
      }
    }
  }
}

// Score one block of rows against KEYS blocks of keys from `first`, and leave
// the weights in the window.
template <uint KEYS, typename WINDOW, typename SOURCE, typename CACHE>
inline void score_part(device const B *query, SOURCE source, CACHE keys,
                       float scale, uint block, uint part, uint first, uint2 at,
                       threadgroup WINDOW &window) {
  uint row = block * 8 + at.x, end = source.block_end(block);
  // Look picked keys up once. A computed key would only take a register.
  uint token[SOURCE::PICKED ? KEYS : 1];
  simdgroup_float8x8 sum[KEYS]; // keys x rows
#pragma clang loop unroll(full)
  for (uint k = 0; k < KEYS; ++k) {
    sum[k] = simdgroup_float8x8(0);
    if (SOURCE::PICKED)
      token[k] = source.key(first + k * 8 + at.y);
  }
  device const B *q0 = query + source.query(row) + at.y * 4;
  device const B *q1 = query + source.query(row + 1) + at.y * 4;
  for (uint channel = 0; channel < CACHE::DIM; channel += 32) {
    // Sums of 128 channels round less than one of them all. Keep the earlier
    // ones in the window, where they take no registers.
    bool later = CACHE::DIM > 256 && channel > 128;
    if (channel == 128 || (later && channel % 128 == 0))
#pragma clang loop unroll(full)
      for (uint k = 0; k < KEYS; ++k) {
        uint column = (part * KEYS + k) * 8 + at.y;
        float2 v = float2(sum[k].thread_elements()[0], sum[k].thread_elements()[1]);
        if (later)
          v += float2(window.weight[row][column], window.weight[row + 1][column]);
        window.weight[row][column] = v.x;
        window.weight[row + 1][column] = v.y;
        sum[k] = simdgroup_float8x8(0);
      }
    B4 a = *(device const B4 *)(q0 + channel), b = *(device const B4 *)(q1 + channel);
    simdgroup_float8x8 right[4];
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4; ++t)
      right[t] = lane_block(a[t], b[t]);
#pragma clang loop unroll(full)
    for (uint k = 0; k < KEYS; ++k) {
      if (first + k * 8 >= end)
        continue;
      uint key = SOURCE::PICKED ? token[k] : source.key(first + k * 8 + at.y);
      auto v = keys.load(key, channel + at.x * 4);
#pragma clang loop unroll(full)
      for (uint t = 0; t < 4; ++t) {
        simdgroup_float8x8 left = lane_block(v[t], v[4 + t]);
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(sum[k], left, right[t], sum[k]);
      }
    }
  }

  uint2 a = source.visible(row), b = source.visible(row + 1);
  uint2 begin = uint2(a.x, b.x), seen = uint2(a.y, b.y);
  float2 logit[KEYS], peak = -INFINITY, mass = 0;
#pragma clang loop unroll(full)
  for (uint k = 0; k < KEYS; ++k) {
    uint column = (part * KEYS + k) * 8 + at.y;
    float2 v = float2(sum[k].thread_elements()[0] + window.weight[row][column],
                      sum[k].thread_elements()[1] + window.weight[row + 1][column]);
    uint key = first + k * 8 + at.y;
    logit[k] = select(float2(-INFINITY), v * (1.44269504089f * scale),
                      key >= begin && key < seen);
    peak = max(peak, logit[k]);
  }
  // Lanes that differ in bits 1, 2 and 4 hold the other keys of the same rows.
#pragma clang loop unroll(full)
  for (uint bit = 2; bit <= 16; bit *= bit == 4 ? 4 : 2)
    peak = max(peak, simd_shuffle_xor(peak, bit));
#pragma clang loop unroll(full)
  for (uint k = 0; k < KEYS; ++k) {
    uint key = first + k * 8 + at.y;
    float2 w = select(float2(0), fast::exp2(logit[k] - peak), key >= begin && key < seen);
    mass += w;
    uint column = (part * KEYS + k) * 8 + at.y;
    window.weight[row][column] = w.x;
    window.weight[row + 1][column] = w.y;
  }
#pragma clang loop unroll(full)
  for (uint bit = 2; bit <= 16; bit *= bit == 4 ? 4 : 2)
    mass += simd_shuffle_xor(mass, bit);
  if (!at.y) {
    window.peak[row][part] = peak.x;
    window.peak[row + 1][part] = peak.y;
    window.mass[row][part] = mass.x;
    window.mass[row + 1][part] = mass.y;
  }
}

// Attend to keys first to limit. SIMD group sg of DIM / 32 / CHANNELS sums output
// channels sg * CHANNELS * 32 and up. SOURCE maps rows and keys to the buffers:
// query(row) is the offset of a row's channels, key(i) the cache row of the
// i-th key, visible(row) the first key that a row sees and the one after its
// last, and block_end(block) the furthest that a row of the block sees.
template <uint ROWS, uint PARTS, uint KEYS, uint CHANNELS, typename SOURCE, typename KCACHE,
          typename VCACHE>
inline void attend(device const B *query, KCACHE keys, VCACHE values, SOURCE source,
                   uint first, uint limit, float scale, uint2 at, uint sg,
                   threadgroup Window<ROWS, PARTS, KEYS> &window,
                   thread Attention<ROWS, CHANNELS> &sums) {
#pragma clang loop unroll(full)
  for (uint r = 0; r < ROWS; ++r) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < CHANNELS * 4; ++i)
      sums.out[r][i / 4][i % 4] = simdgroup_float8x8(0);
    sums.largest[r] = -INFINITY;
    sums.denom[r] = 0;
  }
  for (; first < limit; first += PARTS * KEYS * 8) {
    for (uint i = sg; i < ROWS * PARTS; i += KCACHE::DIM / 32 / CHANNELS)
      score_part<KEYS>(query, source, keys, scale, i / PARTS, i % PARTS,
                       first + i % PARTS * KEYS * 8, at, window);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale[ROWS][PARTS];
#pragma clang loop unroll(full)
    for (uint r = 0; r < ROWS; ++r) {
      uint row = r * 8 + at.y;
      float peak = sums.largest[r];
#pragma clang loop unroll(full)
      for (uint i = 0; i < PARTS; ++i)
        peak = max(peak, window.peak[row][i]);
      bool none = isinf(peak); // no visible key yet
      float old = none ? 1.f : fast::exp2(sums.largest[r] - peak);
      sums.largest[r] = peak;
      sums.denom[r] *= old;
#pragma clang loop unroll(full)
      for (uint i = 0; i < PARTS; ++i) {
        scale[r][i] = none ? 0.f : fast::exp2(window.peak[row][i] - peak);
        sums.denom[r] += scale[r][i] * window.mass[row][i];
      }
#pragma clang loop unroll(full)
      for (uint i = 0; i < CHANNELS * 4; ++i) {
        thread auto &m = sums.out[r][i / 4][i % 4];
        m = lane_block(m.thread_elements()[0] * old, m.thread_elements()[1] * old);
      }
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < PARTS; ++i)
      add_values(sums.out, source, values, sg * CHANNELS * 32, first + i * KEYS * 8,
                 min(first + (i + 1) * KEYS * 8, limit), at, [&](uint r, uint key) {
        threadgroup const float *w = window.weight[r * 8 + at.y] + (key - first + at.x);
        return float2(w[0], w[1]) * scale[r][i];
      });
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Query rows of one head of 256 channels, from row0. A row sees the cached keys
// and the new ones up to its own. Reads past the last row or key repeat it, unused.
struct CausalRows {
  enum { PICKED = false };
  uint past, count, row0, heads, head;
  uint query(uint r) const { return (min(row0 + r, count - 1) * heads + head) * 256; }
  uint key(uint i) const { return min(i, past + count - 1); }
  uint2 visible(uint r) const { return uint2(0, row0 + r < count ? past + row0 + r + 1 : 0); }
  uint block_end(uint b) const {
    return row0 + b * 8 < count ? past + min(row0 + b * 8 + 8, count) : 0;
  }
};
#endif
