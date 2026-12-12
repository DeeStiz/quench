#include "../src/tuning.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
  tune_options o = {0};
  uint64_t gib = 1ull << 30;
  assert(tune_shape(2048, 8192) == 0);
  assert(tune_shape(2048, 4096) == 1);
  assert(tune_shape(4096, 2048) == 2);
  assert(tune_shape(123, 456) == -1);
  assert(tune_bucket(8192) == 0 && tune_bucket(8193) == 1 &&
         tune_bucket(32769) == 2);
  assert(tune_valid(8, 1) && !tune_valid(8, 2) && !tune_valid(3, 1) &&
         !tune_valid(0, 4));
  assert(tune_park(8 * gib, 24 * gib, o) == 4 * gib);
  assert(tune_park(8 * gib, 48 * gib, o) == 8 * gib);
  assert(tune_park(8 * gib, 512 * gib, o) == 8 * gib);
  assert(!tune_mode(&o, "memory") &&
         tune_park(8 * gib, 64 * gib, o) == 2 * gib);
  assert(tune_context(48*gib, 37*gib, 34*gib, o) == 65536);
  o.policy = AUTO;
  assert(tune_context(48*gib, 37*gib, 34*gib, o) == 131072);
  assert(tune_context(32*gib, 37*gib, 20*gib, o) == 65536);
  assert(tune_context(48*gib, 37*gib, 35*gib, o) == 65536);
  assert(tune_context(48*gib, 0, 30*gib, o) == 65536);
  assert(tune_context(512*gib, 384*gib, 0, o) == 65536);
  assert(tune_context(512*gib, 384*gib, 100*gib, o) == 131072);
  o.disabled = 1;
  assert(tune_context(512*gib, 384*gib, 100*gib, o) == 65536);
  o.disabled = 0;
  o.policy = MEMORY;
  o.park_set = 1;
  assert(tune_park(8 * gib, 16 * gib, o) == 8 * gib);
  assert(tune_mode(&o, "invalid") != 0);
  puts("tuning policy checks passed");
}
