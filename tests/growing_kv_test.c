// When conversation memory grows and shrinks, on a stage that only counts.
#undef NDEBUG
#include "../src/growing_kv.h"

#include <assert.h>
#include <stdio.h>

static size_t backed[3]; // bytes in each part of the buffers from handles 10, 20 and 30
static int grows, no_memory;

int stage_growing_buffers(size_t bytes, uint32_t parts, uint32_t count) {
  static int next = 0;
  static const size_t expect_row[3] = {272u, 160u, 256u};
  static const uint32_t expect_parts[3] = {2u, 2u, 1u};
  assert(next < 3);
  assert(bytes == expect_parts[next] * expect_row[next] * 100000u);
  assert(parts == expect_parts[next] && count == 11u);
  return ++next * 10;
}
int stage_grow(unsigned first, size_t bytes) {
  size_t *b = &backed[first / 10 - 1];
  if (no_memory)
    return -1;
  assert(bytes > *b);
  *b = bytes;
  ++grows;
  return 1;
}
int stage_trim(unsigned first, size_t bytes) {
  size_t *b = &backed[first / 10 - 1];
  assert(bytes < *b);
  *b = bytes;
  return 0;
}

static void holds(const qd_growing_kv *g, uint32_t positions) {
  assert(g->ready == positions);
  assert(backed[0] == positions * 272ull && backed[1] == positions * 160ull &&
         backed[2] == positions * 256ull);
}

int main(void) {
  qd_growing_kv none = {.capacity = 4096}; // plain caches
  assert(!qd_kv_reserve(&none, 4096) && !qd_kv_trim(&none, 1, 0));

  qd_growing_kv g = {.name = "test", .capacity = 100000};
  assert(qd_kv_add(&g, 272, 2, 11) == 10 && qd_kv_add(&g, 160, 2, 11) == 20 &&
         qd_kv_add(&g, 256, 1, 11) == 30);
  assert(qd_kv_add(&g, 4, 1, 11) == -1);
  no_memory = 1;
  assert(qd_kv_reserve(&g, 1) && !g.ready);
  no_memory = 0;
  assert(!qd_kv_reserve(&g, 1) && grows == 3);
  holds(&g, QD_KV_START);
  assert(!qd_kv_reserve(&g, QD_KV_START) && grows == 3);
  assert(!qd_kv_reserve(&g, 70000) && grows == 12); // 32,768, 65,536 and the rest
  holds(&g, 100000);
  assert(!qd_kv_reserve(&g, 100000) && grows == 12 && qd_kv_reserve(&g, 100001));

  assert(!qd_kv_trim(&g, 20000, 0)); // it could need 65,536
  holds(&g, 100000);
  assert(!qd_kv_trim(&g, 10, 40000)); // a parked conversation still does
  holds(&g, 100000);
  assert(!qd_kv_trim(&g, 10, 32768));
  holds(&g, 32768);
  assert(!qd_kv_trim(&g, 10000, 0));
  holds(&g, 32768);
  assert(!qd_kv_trim(&g, 10, 0) && !qd_kv_trim(&g, 10, 0));
  holds(&g, QD_KV_START);
  puts("growing conversation memory: ok");
  return 0;
}
