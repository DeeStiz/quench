// CPU only. The exact conversions that load mlx-lm Qwen4 exports.
#include "../src/affine_widen.h"
#include "../src/ple_layout.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static void derived_constants(void) {
  // Stored by the oQ export of Qwen4-35B-A3B (layer 1, the first PLE layer).
  static const uint64_t sizes[16] = {
      10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
      10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
  static const uint64_t multipliers[3] = {23703573157769ull, 20109073645365ull,
                                          8052911324071ull};
  uint64_t s[16], o[16], m[3], end = 0;
  assert(!qd_ple_derive(10000000, 248320, 1234, 0, s, o, m));
  for (int h = 0; h < 16; ++h) {
    assert(s[h] == sizes[h] && o[h] == end);
    end += sizes[h];
  }
  assert(o[15] == 150002747); // stored ngram_heads_offsets[15]
  for (int i = 0; i < 3; ++i)
    assert(m[i] == multipliers[i]);
  assert(qd_ple_end(s, o) == end && qd_ple_multipliers_valid(m, 248320));
  assert(qd_ple_derive(1, 248320, 1234, 0, s, o, m)); // no base
  // A second PLE layer reads the next 16 primes and its own seed.
  uint64_t s2[16], o2[16], m2[3];
  assert(!qd_ple_derive(10000000, 248320, 1234, 1, s2, o2, m2));
  assert(s2[0] > sizes[15] && o2[0] == 0 && m2[0] != m[0]);
}

static void widened_codes(void) {
  enum { ROWS = 3, K = 64 };
  uint32_t words[ROWS * K / 8];
  srand(7);
  for (size_t i = 0; i < sizeof words / sizeof *words; ++i)
    words[i] = (uint32_t)rand() ^ ((uint32_t)rand() << 16);
  uint8_t q8[ROWS * K], q6[ROWS * K * 6 / 8];
  qd_widen_q4(words, ROWS, K, 8, q8);
  // A file mapping can start at a byte offset.
  uint8_t unaligned[sizeof words + 1];
  memcpy(unaligned + 1, words, sizeof words);
  qd_widen_q4(unaligned + 1, ROWS, K, 6, q6);
  for (uint32_t r = 0; r < ROWS; ++r)
    for (uint32_t i = 0; i < K; ++i) {
      uint32_t code = (words[r * K / 8 + i / 8] >> (4 * (i % 8))) & 15;
      assert(q8[r * K + i] == code);
      // Read back as the Q6 kernels and the oQ3h delta-gate widening do.
      const uint8_t *b = q6 + r * K * 6 / 8 + i / 4 * 3;
      uint32_t pack = b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16);
      assert(((pack >> (6 * (i % 4))) & 63) == code);
    }
}

static void unfolded_norms(void) {
  // A BF16 v in [0, 3) is 1 + w for a BF16 w exactly when v is a multiple
  // of 2^-8 (always from 0.5 up). The export rounds 1 + w to BF16, so its
  // norms are such values; the binder checks each one.
  for (uint32_t bits = 0; bits < 65536; ++bits) {
    float v = qd_bf16_value((uint16_t)bits);
    if (!(v >= 0.0f && v < 3.0f) || bits == 0x8000) // -0 comes back as +0
      continue;
    uint16_t w;
    int exact = v * 256.0f == (float)(int)(v * 256.0f);
    assert((qd_bf16_unfold((uint16_t)bits, &w) == 0) == exact);
    if (exact)
      assert(qd_bf16_bits(1.0f + qd_bf16_value(w)) == bits);
  }
  uint16_t w;
  assert(qd_bf16_unfold(0x0001, &w)); // 1 + w cannot rebuild a subnormal
  assert(!qd_bf16_unfold(qd_bf16_bits(1.25f), &w) && qd_bf16_value(w) == 0.25f);
}

static void spread_rows(void) {
  uint8_t rows[2 * 80] = {0};
  for (int r = 0; r < 2; ++r) {
    uint16_t scale[2] = {(uint16_t)(0x3f80 + r), 0x4000}, bias[2] = {0xbf80, (uint16_t)(0x3c00 + r)};
    memcpy(rows + r * 80 + 64, scale, 4);
    memcpy(rows + r * 80 + 72, bias, 4);
  }
  qd_ple_spread(rows, 2);
  for (int r = 0; r < 2; ++r) {
    uint16_t s[4], b[4];
    memcpy(s, rows + r * 80 + 64, 8);
    memcpy(b, rows + r * 80 + 72, 8);
    assert(s[0] == 0x3f80 + r && s[1] == s[0] && s[2] == 0x4000 && s[3] == 0x4000);
    assert(b[0] == 0xbf80 && b[1] == 0xbf80 && b[2] == 0x3c00 + r && b[3] == b[2]);
  }
}

int main(void) {
  derived_constants();
  widened_codes();
  unfolded_norms();
  spread_rows();
  puts("qwen4 layout: derived PLE constants, widened codes, unfolded norms and spread rows passed");
  return 0;
}
