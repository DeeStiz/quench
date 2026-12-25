// When conversation memory grows and shrinks, on a stage that only counts.
#undef NDEBUG
#include "../src/growing_kv.h"

#include <assert.h>
#include <stdio.h>

static size_t backed[2]; // bytes in each part of the buffers from handle 10 and 20
static int grows, no_memory;

int stage_growing_buffers(size_t bytes, uint32_t parts, uint32_t count) {
  static int next = 0;
  assert(bytes == (next ? 256u * 100000u : 2u * 512u * 100000u));
  assert(parts == (next ? 1u : 2u) && count == (next ? 11u : 22u));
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
  assert(backed[0] == positions * 512ull && backed[1] == positions * 256ull);
}

int main(void) {
  qd_growing_kv none = {.capacity = 4096}; // plain caches
  assert(!qd_kv_reserve(&none, 4096) && !qd_kv_trim(&none, 1, 0));

  qd_growing_kv g = {.name = "test", .capacity = 100000};
  assert(qd_kv_add(&g, 512, 2, 22) == 10 && qd_kv_add(&g, 256, 1, 11) == 20);
  assert(qd_kv_add(&g, 4, 1, 11) == -1);
  no_memory = 1;
  assert(qd_kv_reserve(&g, 1) && !g.ready);
  no_memory = 0;
  assert(!qd_kv_reserve(&g, 1) && grows == 2);
  holds(&g, QD_KV_START);
  assert(!qd_kv_reserve(&g, QD_KV_START) && grows == 2);
  assert(!qd_kv_reserve(&g, 70000) && grows == 8); // 32,768, 65,536 and the rest
  holds(&g, 100000);
  assert(!qd_kv_reserve(&g, 100000) && grows == 8 && qd_kv_reserve(&g, 100001));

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
