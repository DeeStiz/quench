// PLE metadata shared by the checkpoint reader and the decoder API.
#ifndef QUENCH_PLE_LAYOUT_H
#define QUENCH_PLE_LAYOUT_H

#include <stdckdint.h>
#include <stdint.h>

enum { QD_PLE_MAX_SHARDS = 256, QD_PLE_HEADS = 16 };

// Bytes of a table row of 128 values, which tell its format: 64 bytes of 4-bit
// codes with 8 of scales and 8 of biases, or a row as GGUF stores it.
enum { QD_PLE_ROW_Q4 = 80, QD_PLE_ROW_Q8_0 = 136, QD_PLE_ROW_BF16 = 256 };

static inline int qd_ple_multipliers_valid(const uint64_t *multipliers,
                                            uint64_t vocab) {
  for (uint32_t i = 0; i < 3; ++i)
    if (multipliers[i] && vocab - 1 > (uint64_t)INT64_MAX / multipliers[i])
      return 0;
  return 1;
}

// The 16 nonempty head ranges must cover [0, end) without gaps or overlap.
// A zero return signals invalid geometry, including a wrapped endpoint.
static inline uint64_t qd_ple_end(const uint64_t *sizes,
                                  const uint64_t *offsets) {
  uint64_t end = 0;
  for (uint32_t h = 0; h < QD_PLE_HEADS; ++h)
    if (!sizes[h] || offsets[h] != end || ckd_add(&end, end, sizes[h]))
      return 0;
  return end;
}

// Packed rows of 80 bytes (64 code bytes, then 8 scale and 8 bias bytes, one
// BF16 per 32 values) read from tables with one scale and bias per 64
// values, which land in the first 4 bytes of each: repeat each for both
// 32-value halves. Exact.
static inline void qd_ple_spread(uint8_t *packed, uint32_t rows) {
  for (uint32_t r = 0; r < rows; ++r) {
    uint8_t *side = packed + (uint64_t)r * 80 + 64;
    for (uint32_t f = 0; f < 2; ++f, side += 8) {
      uint8_t first[2] = {side[0], side[1]}, second[2] = {side[2], side[3]};
      side[0] = side[2] = first[0], side[1] = side[3] = first[1];
      side[4] = side[6] = second[0], side[5] = side[7] = second[1];
    }
  }
}

// The n-gram hash constants of PLE layer `index` (0 for the first PLE layer),
// rebuilt from config.json for exports that drop them (mlx-lm). Head g of
// the layer reads a table of the (index*16+g)-th prime at or above
// `base` (ngram_vocab_size_base) rows; the tables sit back to back. Each
// multiplier is odd and below INT64_MAX / vocab, drawn from SplitMix64 at
// seed + golden * (i + 1). config.json does not record the seed: the
// reference model uses 1234 plus 10007 per PLE layer. The oQ export stores
// these constants, and they match this derivation.
static inline int qd_ple_prime(uint64_t v) {
  if (v < 2)
    return 0;
  if (v % 2 == 0)
    return v == 2;
  for (uint64_t d = 3; d <= v / d; d += 2)
    if (v % d == 0)
      return 0;
  return 1;
}

static inline uint64_t qd_ple_splitmix(uint64_t v) {
  v += 0x9E3779B97F4A7C15ull;
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
  return v ^ (v >> 31);
}

static inline int qd_ple_derive(uint64_t base, uint64_t vocab, uint64_t seed,
                                uint32_t index, uint64_t *sizes,
                                uint64_t *offsets, uint64_t *multipliers) {
  if (base < 2 || base > (1ull << 40) || !vocab)
    return -1;
  uint64_t p = base, end = 0;
  for (uint32_t g = 0; g < (index + 1) * QD_PLE_HEADS; ++g, ++p) {
    while (!qd_ple_prime(p))
      ++p;
    if (g >= index * QD_PLE_HEADS) {
      uint32_t h = g - index * QD_PLE_HEADS;
      sizes[h] = p;
      offsets[h] = end;
      end += p;
    }
  }
  uint64_t half = (uint64_t)INT64_MAX / vocab / 2;
  if (!half)
    half = 1;
  uint64_t s = seed + 10007ull * index;
  for (uint32_t i = 0; i < 3; ++i)
    multipliers[i] = 2 * (qd_ple_splitmix(s + 0x9E3779B97F4A7C15ull * (i + 1)) % half) + 1;
  return 0;
}

#endif
