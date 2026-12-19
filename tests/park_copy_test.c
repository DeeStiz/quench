// park_copy: every batch must leave exactly the bytes a serial memcpy of each
// span leaves, for empty, one-byte, odd and large spans and for chunks that
// start and end inside spans.
#include "../src/park_copy.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng = 0x243f6a8885a308d3ull;
static uint64_t next(void) {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return rng;
}

static void fill(uint8_t *p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    p[i] = (uint8_t)next();
}

// Scatter `count` spans of the given sizes from src into dst with gaps, copy
// them with pc_copy_tuned, and compare against serial memcpy into a twin.
static void check(const size_t *sizes, size_t count, size_t chunk, size_t parallel) {
  size_t total = 0;
  for (size_t i = 0; i < count; ++i)
    total += sizes[i] + 3;
  uint8_t *src = malloc(total + 1), *a = malloc(total + 1), *b = malloc(total + 1);
  pc_span *spans = malloc((count ? count : 1) * sizeof *spans);
  assert(src && a && b && spans);
  fill(src, total + 1);
  fill(a, total + 1);
  memcpy(b, a, total + 1);
  // Destinations run in reverse order so source and destination offsets differ.
  size_t s_at = 0, d_at = total;
  for (size_t i = 0; i < count; ++i) {
    d_at -= sizes[i] + 3;
    spans[i] = (pc_span){a + d_at + 1, src + s_at + 2, sizes[i]};
    if (sizes[i])
      memcpy(b + d_at + 1, src + s_at + 2, sizes[i]);
    s_at += sizes[i] + 3;
  }
  pc_copy_tuned(spans, count, chunk, parallel);
  assert(!memcmp(a, b, total + 1));
  free(src);
  free(a);
  free(b);
  free(spans);
}

int main(void) {
  const size_t chunks[] = {1, 7, 64, 4096, PC_CHUNK_BYTES};
  const size_t odd[] = {0, 1, 0, 3, 17, 0, 1023, 1, 4097, 65537, 0};
  for (size_t c = 0; c < sizeof chunks / sizeof *chunks; ++c) {
    check(NULL, 0, chunks[c], 0);
    check((const size_t[]){0}, 1, chunks[c], 0);
    check((const size_t[]){1}, 1, chunks[c], 0);
    check(odd, sizeof odd / sizeof *odd, chunks[c], 0);
    check(odd, sizeof odd / sizeof *odd, chunks[c], SIZE_MAX);
  }
  // Large spans whose sizes straddle chunk boundaries, parallel and serial.
  const size_t large[] = {3 * PC_CHUNK_BYTES + 17, PC_CHUNK_BYTES - 1, 1,
                          PC_CHUNK_BYTES + 1, 5 * PC_CHUNK_BYTES, 0, 12345};
  check(large, sizeof large / sizeof *large, PC_CHUNK_BYTES, 0);
  check(large, sizeof large / sizeof *large, PC_CHUNK_BYTES, PC_PARALLEL_BYTES);
  check(large, sizeof large / sizeof *large, 4093, 0);
  // Random batches with chunk sizes around the span sizes.
  for (int trial = 0; trial < 200; ++trial) {
    size_t sizes[40], count = 1 + next() % 40;
    for (size_t i = 0; i < count; ++i)
      sizes[i] = next() % 5 == 0 ? 0 : next() % (trial % 4 ? 300 : 70000);
    check(sizes, count, trial % 4 ? 1 + next() % 500 : 1000 + next() % 9000,
          trial % 3 ? 0 : SIZE_MAX);
  }
  // The batch builder copies everything once, including after a run.
  uint8_t from[1000], to[1000], want[1000];
  fill(from, sizeof from);
  memset(to, 0, sizeof to);
  memset(want, 0, sizeof want);
  pc_batch batch = {0};
  for (size_t i = 0; i < 300; ++i) {
    size_t at = i * 3;
    pc_add(&batch, to + at, from + 999 - at, i % 3);
    memcpy(want + at, from + 999 - at, i % 3);
    if (i == 150)
      pc_run(&batch);
  }
  pc_run(&batch);
  pc_free(&batch);
  assert(!memcmp(to, want, sizeof to));
  puts("park copy: chunked and serial batches match memcpy");
  return 0;
}
