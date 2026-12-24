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
    assert(qd_select_routes(QD_ALL_TILES ^ bit, QD_ALL_TILES, 0, n, s) == bit);
    assert(qd_select_routes(QD_ALL_TILES ^ bit, QD_ALL_TILES ^ bit, 0, n, s) > QD_ALL_TILES);
  }
  assert(qd_tile_group("attention_bf16_probs") == QD_ATTN);
  assert(qd_tile_group("affine_staged_q4_glu") == QD_GLU);
  assert(qd_tile_group("other") == QD_LAYOUT);
  n[0] = 1;
  s[0] = 0.8;
  assert(qd_select_routes(QD_ALL_TILES ^ 1, QD_ALL_TILES, QD_ALL_TILES, n, s) == (1u << QD_GROUPS));
  assert(qd_select_routes(QD_ALL_TILES ^ 1, QD_ALL_TILES, 1, n, s) == 1);
  // Slow scalar kernels for many rows are a reason to try four. Matrix ones,
  // and scalar ones for a few rows, are not.
  assert(!qd_wide_prefill_slow(0) && !qd_wide_prefill_slow(QD_ALL_TILES << QD_GROUPS));
  assert(!qd_wide_prefill_slow(1u << QD_SHORT4 | 1u << QD_TINY8 | 1u << QD_ATTN | 1u << QD_SPLIT));
  assert(qd_wide_prefill_slow(1) && qd_wide_prefill_slow(1u << QD_GLU | 1u << (QD_STAGED4 + QD_GROUPS)));
  n[QD_GROUPS] = 6;
  s[QD_ATTN] = 1;
  assert(qd_select_routes(QD_ALL_TILES ^ (1u << QD_ATTN), QD_ALL_TILES, QD_ALL_TILES, n, s) == (1u << QD_ATTN));
  s[QD_GROUPS] = 3;
  assert(qd_select_routes(QD_ALL_TILES ^ (1u << QD_ATTN), QD_ALL_TILES, QD_ALL_TILES, n, s) == (1u << (QD_ATTN + QD_GROUPS)));
  unsigned params[5] = {0, 0, 32, 64, 4};
  assert(qd_shape_group(QD_SHORT8, params) == QD_TINY8);
  assert(qd_shape_group(QD_STAGED4, params) == QD_STAGED4);
  params[2] = 64;
  params[4] = 5;
  assert(qd_shape_group(QD_SHORT8, params) == QD_SHORT8);
  assert(qd_shape_group(QD_STAGED4, params) == QD_WIDE4);
  double m[QD_GROUPS+1] = {0, 0.5};
  assert(qd_select_routes(QD_ALL_TILES ^ 2u, QD_ALL_TILES, 2, n, m) == (2u << QD_GROUPS));
  assert(qd_select_routes(QD_ALL_TILES, QD_ALL_TILES, QD_ALL_TILES, s, m) == 0);
  assert(!qd_valid_routes(qd_select_routes(0, 0, 0, n, s)));
  assert(!qd_valid_routes(1 | (1u << QD_GROUPS)));
  assert(qd_valid_routes(2 | (1u << QD_GROUPS)));
  return 0;
}
