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
  double n[QD_GROUPS + 1] = {0, 1, 2, 3, 4, 5, 6}, s[QD_GROUPS + 1] = {0, 2, 3, 4, 5, 6, 7};
  for (unsigned i = 0; i < QD_GROUPS; ++i) {
    unsigned bit = 1u << i;
    assert(qd_tile_group(qd_group_names[i]) == i);
    assert(qd_tile_routes(QD_ALL_TILES ^ bit, QD_ALL_TILES, n, s) == bit);
    assert(qd_tile_routes(QD_ALL_TILES ^ bit, QD_ALL_TILES ^ bit, n, s) > QD_ALL_TILES);
  }
  assert(qd_tile_group("attention_bf16_probs") == QD_ATTN);
  assert(qd_tile_group("affine_staged_q4_glu") == QD_LAYOUT);
  s[QD_ATTN] = 1;
  assert(qd_tile_routes(QD_ALL_TILES, QD_ALL_TILES, n, s) == 0);
  s[QD_GROUPS] = 3;
  assert(qd_tile_routes(QD_ALL_TILES, QD_ALL_TILES, n, s) == (1u << QD_ATTN));
  return 0;
}
