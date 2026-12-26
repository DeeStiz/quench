// Without arguments, check the reference. With an existing directory,
// also write the same synthetic matrices and products for the GPU checks.
#undef NDEBUG
#include "exl3_decode.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_tiles(void) {
  // FP16 bits from extracting each 16-bit window independently at
  // floor((position + 1) * bpp) - 16, including windows spanning the wrap.
  static const unsigned positions[] = {0, 16, 128, 8, 113, 255, 1, 53};
  static const struct {
    unsigned book, twice_bpp;
    uint16_t bits[8];
  } cases[] = {
      {0, 2, {0x347c, 0xbd6e, 0xc012, 0xbb27, 0xa844, 0xc250, 0x387a, 0xb1c0}},
      {0, 8, {0x3977, 0xbe40, 0xbd3d, 0xb8c3, 0x3bb0, 0xbc9e, 0xbc36, 0xbf24}},
      {1, 6, {0xc0de, 0xbefa, 0xb652, 0x396f, 0x3844, 0xa920, 0xb9d2, 0x408d}},
      {2, 5, {0xbe57, 0xbf6d, 0xb805, 0x357e, 0xb6da, 0x28f7, 0x3c76, 0x3cd0}},
      {2, 16, {0xa765, 0xb6a2, 0xc006, 0x3da6, 0xc0f9, 0xbf58, 0xbd6c, 0xb334}},
  };
  uint8_t storage[257], *packed = storage + 1;
  for (unsigned i = 0; i < 256; ++i)
    packed[i] = (uint8_t)(97 * i + 13);
  float tile[256];
  for (size_t t = 0; t < sizeof cases / sizeof *cases; ++t) {
    assert(!qd_exl3_decode_tile(packed, 16 * cases[t].twice_bpp, cases[t].book, tile));
    for (unsigned i = 0; i < 8; ++i) {
      _Float16 expected;
      memcpy(&expected, &cases[t].bits[i], 2);
      assert(tile[positions[i]] == (float)expected);
    }
  }
  for (unsigned book = 0; book < 3; ++book)
    for (unsigned bytes = 0; bytes <= 257; ++bytes) {
      int valid = bytes >= 32 && bytes <= 256 && bytes % 16 == 0 && (bytes % 32 == 0 || book == 2);
      assert(qd_exl3_decode_tile(packed, bytes, book, tile) == (valid ? 0 : -1));
    }
  assert(qd_exl3_decode_tile(packed, 128, 3, tile) == -1);
}

static uint32_t seed;
static uint32_t next_word(void) {
  seed = 1664525u * seed + 1013904223u;
  return seed;
}

static uint16_t scale(float magnitude) {
  uint32_t word = next_word();
  float value = magnitude * (0.5f + (float)(word >> 8 & 255) / 256);
  _Float16 h = (_Float16)(word >> 31 ? -value : value);
  uint16_t bits;
  memcpy(&bits, &h, 2);
  return bits;
}

enum { ROWS = 3, K = 256, N = 384 };

typedef struct {
  unsigned book, twice_bpp;
  uint32_t expected[3];
} projection;

static void check_projection(const projection *test, const char *dir) {
  seed = 3759;
  uint16_t inputs[ROWS * K], suh[K], svh[N];
  float x[ROWS * K], y[ROWS * N];
  for (unsigned i = 0; i < ROWS * K; ++i) {
    // Odd numerators make these nonzero and exactly representable in BF16.
    x[i] = (float)(2 * (int)(next_word() >> 24) - 255) / 256;
    uint32_t bits;
    memcpy(&bits, &x[i], 4);
    inputs[i] = (uint16_t)(bits >> 16);
  }
  for (unsigned i = 0; i < K; ++i)
    suh[i] = scale(1.0f);
  for (unsigned i = 0; i < N; ++i)
    svh[i] = scale(0.125f);
  size_t bytes = K * N * test->twice_bpp / 16;
  uint32_t *packed = malloc(bytes);
  assert(packed);
  for (size_t i = 0; i < bytes / 4; ++i)
    packed[i] = next_word();

  assert(qd_exl3_linear(packed, bytes - 1, test->book, suh, svh, K, N, x, y) == -1);
  assert(qd_exl3_linear(packed, bytes, test->book, suh, svh, K, N - 16, x, y) == -1);
  // Independent dense products using H[i,j] = (-1)^popcount(i & j).
  static const unsigned sample[ROWS] = {0, 386, 1075};
  for (unsigned r = 0; r < ROWS; ++r) {
    assert(!qd_exl3_linear(packed, bytes, test->book, suh, svh, K, N, x + r * K, y + r * N));
    uint32_t bits;
    memcpy(&bits, &y[sample[r]], 4);
    assert(bits == test->expected[r]);
  }

  if (dir) {
    // Headerless, little endian: BF16 x, FP16 suh, FP16 svh, I16 trellis, FP32 y.
    char path[4096];
    int len = snprintf(path, sizeof path, "%s/exl3-%u-%u.bin", dir, test->book, test->twice_bpp);
    assert(len > 0 && (size_t)len < sizeof path);
    FILE *file = fopen(path, "wb");
    if (!file) {
      perror(path);
      exit(1);
    }
    assert(fwrite(inputs, sizeof inputs, 1, file) == 1);
    assert(fwrite(suh, sizeof suh, 1, file) == 1);
    assert(fwrite(svh, sizeof svh, 1, file) == 1);
    assert(fwrite(packed, bytes, 1, file) == 1);
    assert(fwrite(y, sizeof y, 1, file) == 1);
    assert(!fclose(file));
  }
  free(packed);
}

int main(int argc, char **argv) {
  if (argc > 2) {
    fprintf(stderr, "usage: %s [fixture-directory]\n", argv[0]);
    return 2;
  }
  check_tiles();
  static const projection cases[] = {
      {0, 8, {0xbd30eee4, 0x3fe7a6f5, 0x407c7354}},
      {1, 6, {0xbf95b81a, 0x3e50040c, 0xbee261b3}},
      {2, 5, {0xbeaee195, 0xbe6b7ba8, 0x3f74457c}},
      {2, 16, {0xbf019234, 0xbf1189ce, 0xbfe25584}},
      {0, 12, {0xbe38c95e, 0x3fb665b1, 0x407a164d}},
  };
  for (size_t t = 0; t < sizeof cases / sizeof *cases; ++t)
    check_projection(&cases[t], argc == 2 ? argv[1] : NULL);
  puts("EXL3 reference tiles and projections passed");
  return 0;
}
