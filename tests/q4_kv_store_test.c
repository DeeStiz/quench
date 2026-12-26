// CPU test of the Qwen4 K/V store, using the same head layout and sorted
// 4-token block IDs as sparse.metal.
#undef NDEBUG
#include "../src/q4_kv_store.h"
#include "../src/affine_widen.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

enum { N = 2071, WIDTH = 256, PREFIX = 2060, PICKS = 512 };
static uint16_t k[2 * N * WIDTH], v[2 * N * WIDTH];
static uint16_t *const head[] = {k, k + N * WIDTH, v, v + N * WIDTH};

static void clear(void) {
  memset(k, 0, sizeof k);
  memset(v, 0, sizeof v);
}

// Range [-127,127] is exact under both formats. seed changes whenever
// a layer or a replacement suffix would otherwise look like the old one.
static void pattern(int check, int seed, int start, int end) {
  for (int h = 0; h < 4; h++)
    for (int r = start; r < end; r++)
      for (int d = 0; d < WIDTH; d++) {
        int x = seed ? (seed + r + d + 17 * h) % 255 - 127 : 0;
        uint16_t bits = qd_bf16_bits((float)x);
        if (check)
          assert(head[h][r * WIDTH + d] == bits);
        else
          head[h][r * WIDTH + d] = bits;
      }
}

static void replay(int int8, int disk, int adaptive) {
  q4_kv_store *s = q4_kv_open(2, N, int8, disk, adaptive ? PICKS : 0);
  assert(s);
  assert(q4_kv_step(s, 0, 1, 1, NULL, k, v)); // gap
  assert(q4_kv_step(s, 2, 0, 1, NULL, k, v)); // layer
  assert(q4_kv_step(s, 0, 0, UINT32_MAX, NULL, k, v));
  assert(q4_kv_step(s, 0, 0, 0, NULL, k, v));
  pattern(0, 1, 0, PREFIX);
  assert(!q4_kv_step(s, 0, 0, PREFIX, NULL, k, v));
  pattern(0, 2, 0, 4);
  assert(!q4_kv_step(s, 1, 0, 4, NULL, k, v));

  uint32_t picks[2 * PICKS];
  for (unsigned i = 0; i < PICKS; i++) {
    picks[i] = i;
    picks[i + PICKS] = i + 1;
  }
  clear();
  pattern(0, 1, PREFIX, PREFIX + 1);
  picks[0] = 1;
  assert(q4_kv_step(s, 0, PREFIX, 1, picks, k, v)); // duplicate
  picks[0] = 0;
  picks[PICKS - 1] = PREFIX / 4;
  assert(q4_kv_step(s, 0, PREFIX, 1, picks, k, v)); // future block
  picks[PICKS - 1] = PICKS - 1;
  assert(!q4_kv_step(s, 0, PREFIX, 1, picks, k, v));
  pattern(1, 1, 0, 2048);
  pattern(1, 0, 2048, PREFIX);
  pattern(1, 1, PREFIX, PREFIX + 1);

  clear();
  pattern(0, 1, PREFIX + 1, PREFIX + 2);
  assert(!q4_kv_step(s, 0, PREFIX + 1, 1, picks + PICKS, k, v));
  pattern(1, 0, 0, 4);
  pattern(1, 1, 4, 2052);
  pattern(1, 0, 2052, PREFIX);
  pattern(1, 1, PREFIX, PREFIX + 2); // includes old partial block
  q4_kv_stats stats = q4_kv_get_stats(s);
  uint64_t row = int8 ? 1040 : 2048;
  assert(stats.write_bytes == row * (PREFIX + 6));
  assert(stats.hits == (adaptive ? 511u : 0u));
  assert(stats.misses + stats.hits == 2 * PICKS + 1);
  assert(stats.read_bytes == row * (4097 - 4 * stats.hits));

  // Two different selections in one chunk, crossing a block boundary.
  clear();
  pattern(0, 1, PREFIX + 2, PREFIX + 4);
  assert(!q4_kv_step(s, 0, PREFIX + 2, 2, picks, k, v));
  pattern(1, 1, 0, 2052);
  pattern(1, 0, 2052, PREFIX);
  pattern(1, 1, PREFIX, PREFIX + 4);

  // Reject a suffix inside a previously cached block, then append again.
  clear();
  pattern(0, 3, 5, 9);
  uint64_t before = q4_kv_get_stats(s).read_bytes;
  assert(!q4_kv_append(s, 0, 5, 4, k, v));
  assert(q4_kv_get_stats(s).read_bytes == before);
  pattern(1, 0, 0, 5); // append-only prefill does not load history
  assert(q4_kv_step(s, 0, 10, 1, NULL, k, v));
  clear();
  pattern(0, 3, 9, 10);
  assert(!q4_kv_step(s, 0, 9, 1, NULL, k, v));
  pattern(1, 1, 0, 5);
  pattern(1, 3, 5, 10);

  clear();
  pattern(0, 2, 4, 5);
  assert(!q4_kv_step(s, 1, 4, 1, NULL, k, v));
  pattern(1, 2, 0, 5);
  q4_kv_close(s);
}

static void quantization(void) {
  q4_kv_store *s = q4_kv_open(1, N, 1, 0, 0);
  assert(s);
  clear();
  for (int h = 0; h < 4; h++) {
    head[h][0] = qd_bf16_bits(254.f * h);
    head[h][1] = qd_bf16_bits(-13.f * h);
  }
  assert(!q4_kv_step(s, 0, 0, 1, NULL, k, v));
  uint16_t rounded[4];
  for (int h = 0; h < 4; h++) {
    assert(head[h][0] == qd_bf16_bits(254.f * h));
    rounded[h] = head[h][1];
    float err = qd_bf16_value(rounded[h]) + 13.f * h;
    assert(err >= -h && err <= h);
  }
  clear();
  assert(!q4_kv_step(s, 0, 1, 1, NULL, k, v));
  for (int h = 0; h < 4; h++)
    assert(head[h][1] == rounded[h]);
  k[2 * WIDTH] = 0x7f80;
  assert(q4_kv_step(s, 0, 2, 1, NULL, k, v));
  q4_kv_close(s);
}

int main(void) {
  assert(!q4_kv_open(0, N, 0, 1, 0));
  assert(!q4_kv_open(1, UINT32_MAX, 0, 1, 0));
  for (int int8 = 0; int8 <= 1; int8++) {
    replay(int8, 0, 0);
    replay(int8, 1, 0);
    replay(int8, 1, 1);
  }
  quantization();
  puts("q4 KV store: ok");
  return 0;
}
