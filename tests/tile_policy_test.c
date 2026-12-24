#include "../src/tile_policy.h"
#include <assert.h>
int main(void) {
  assert(qd_tile_choice(0, 0, 1, 2) == QD_TILE_NONE);
  assert(qd_tile_choice(0, 1, 1, 99) == QD_TILE_SIMD);
  assert(qd_tile_choice(1, 0, 99, 1) == QD_TILE_NATIVE);
  assert(qd_tile_choice(1, 1, 100, 96) == QD_TILE_NATIVE);
  assert(qd_tile_choice(1, 1, 100, 94) == QD_TILE_SIMD);
  assert(qd_tile_choice(1, 1, NAN, 1) == QD_TILE_NATIVE);
  assert(qd_tile_choice(1, 1, 1, 0) == QD_TILE_NATIVE);
  return 0;
}
