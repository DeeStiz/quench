#ifndef QUENCH_HEAD_BLOCKS_H
#define QUENCH_HEAD_BLOCKS_H
// Softmax attention of one query head in 8x8 SIMD-group blocks, for the matrix
// library of GPUs without matrix units (QD_MMA_TILES). Include this after
// defining B and B4.
//
// One SIMD group does all the work for 8 rows, so it needs no barrier and no
// threadgroup memory. The sums stay in registers: 32 per lane for 128 channels.
// Sixteen rows would read the keys and values half as often, but their sums take
// 64, and every version of that spilled when compiled for an M3 or M4.
//
// A lane holds columns x and x + 1 of row y of a block (block_coord). Channel
// order is free, so split 32 channels into four blocks and give column c of
// block t channel 4 * c + t. Scores are rows x keys, so a lane reads 8
// consecutive channels of a query or a value, and 4 of each of two keys.
#include "matrix_blocks.h"

// Row y of 8: the sums over the values, the largest logit so far in powers of
// two, and the sum of the weights relative to it.
template <uint CHANNELS> struct HeadSums {
  simdgroup_float8x8 out[CHANNELS / 8];
  float peak, mass;
  // Channels group * 32 + (x + e) * 4 and the three after it, for e = 0 or 1.
  float4 channels(uint group, uint e) const thread {
    float4 v;
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4; ++t)
      v[t] = out[group * 4 + t].thread_elements()[e];
    return v;
  }
};

// Attend to keys first to limit. SOURCE maps rows and keys to the buffers:
// query(row) is the offset of a row's channels, key(i) that of the i-th key and
// of its value, and visible(row, i) whether the row sees that key. Every key
// from first to limit has to hold numbers, seen or not.
template <uint CHANNELS, typename SOURCE>
inline void attend_head(device const B *query, device const B *keys,
                        device const B *values, SOURCE source, uint first,
                        uint limit, float scale, uint2 at,
                        thread HeadSums<CHANNELS> &sums,
                        float init_peak = -INFINITY, float init_mass = 0.f) {
  constexpr uint KEYS = 2; // blocks per step. Three or more spill on an M3 or M4.
#pragma clang loop unroll(full)
  for (uint c = 0; c < CHANNELS / 8; ++c)
    sums.out[c] = simdgroup_float8x8(0);
  sums.peak = init_peak;
  sums.mass = init_mass;

  for (; first < limit; first += KEYS * 8) {
    simdgroup_float8x8 weight[KEYS]; // logits, then their exponentials
#pragma clang loop unroll(full)
    for (uint k = 0; k < KEYS; ++k)
      weight[k] = simdgroup_float8x8(0);
    for (uint c = 0; c < CHANNELS; c += 32) {
      auto row = *(device const vec<B, 8> *)(query + (source.query(at.y) + at.x * 4 + c));
#pragma clang loop unroll(full)
      for (uint k = 0; k < KEYS; ++k) {
        // Past the end, read the last key again.
        uint2 key = min(first + k * 8 + at.x + uint2(0, 1), limit - 1);
        B4 a = *(device const B4 *)(keys + (source.key(key.x) + c + at.y * 4));
        B4 b = *(device const B4 *)(keys + (source.key(key.y) + c + at.y * 4));
#pragma clang loop unroll(full)
        for (uint t = 0; t < 4; ++t) {
          simdgroup_float8x8 right = lane_block(a[t], b[t]);
          simdgroup_float8x8 left = lane_block(row[t], row[4 + t]);
          // Finish writing the elements before the SIMD group multiplies.
          simdgroup_barrier(mem_flags::mem_none);
          simdgroup_multiply_accumulate(weight[k], left, right, weight[k]);
        }
      }
    }

    float old = sums.peak, peak = old, mass = 0;
#pragma clang loop unroll(full)
    for (uint i = 0; i < KEYS * 2; ++i) {
      thread auto &m = weight[i / 2];
      bool seen = source.visible(at.y, first + i / 2 * 8 + at.x + i % 2);
      float logit = seen ? m.thread_elements()[i % 2] * scale : -INFINITY;
      m.thread_elements()[i % 2] = logit;
      peak = max(peak, logit);
    }
    // Lanes that differ in bits 1 and 8 hold the other keys of the same row.
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 8));
#pragma clang loop unroll(full)
    for (uint i = 0; i < KEYS * 2; ++i) {
      thread auto &m = weight[i / 2];
      float logit = m.thread_elements()[i % 2];
      float w = logit == -INFINITY ? 0.f : fast::exp2(logit - peak);
      m.thread_elements()[i % 2] = w;
      mass += w;
    }
    mass += simd_shuffle_xor(mass, 1);
    mass += simd_shuffle_xor(mass, 8);
    if (peak > old) { // rare after the first keys
      float keep = isinf(old) ? 0.f : fast::exp2(old - peak);
      sums.peak = peak;
      sums.mass *= keep;
#pragma clang loop unroll(full)
      for (uint c = 0; c < CHANNELS / 8; ++c) {
        thread auto &m = sums.out[c];
        m = lane_block(m.thread_elements()[0] * keep, m.thread_elements()[1] * keep);
      }
    }
    sums.mass += mass;

#pragma clang loop unroll(full)
    for (uint k = 0; k < KEYS; ++k) {
      uint from = source.key(min(first + k * 8 + at.y, limit - 1)) + at.x * 4;
#pragma clang loop unroll(full)
      for (uint c = 0; c < CHANNELS / 8; c += 4) {
        auto v = *(device const vec<B, 8> *)(values + (from + c * 8));
#pragma clang loop unroll(full)
        for (uint t = 0; t < 4; ++t) {
          simdgroup_float8x8 right = lane_block(v[t], v[4 + t]);
          simdgroup_barrier(mem_flags::mem_none);
          simdgroup_multiply_accumulate(sums.out[c + t], weight[k], right, sums.out[c + t]);
        }
      }
    }
  }
}

#endif
