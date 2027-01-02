#ifndef QUENCH_EXPERT_RUNS_H
#define QUENCH_EXPERT_RUNS_H
// One 256-thread group computes the tile and run bases in expert order.
// Each entry packs: bits 0..23 first tile, bits 24..27 tiles in this <=64-row
// run (1..8), bits 28..29 trailing empty 8-row blocks in the run (0..3).
template <uint TILE_ROWS>
inline uint build_expert_runs(uint rows,
                              device uint *owner, device uint *total,
                              device uint *runs, uint e, uint lane,
                              threadgroup uint2 *offsets) {
  constexpr uint per_run = 64 / TILE_ROWS;
  uint tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
  uint groups = (rows + 63) / 64;
  uint first = simd_prefix_exclusive_sum(tiles);
  uint used = simd_prefix_exclusive_sum(groups);
  if (lane == 31)
    offsets[e / 32] = uint2(first + tiles, used + groups);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // The first SIMD group scans the eight subtotals. Lane eight receives
  // the exclusive sum of all of them, including the last nonempty expert.
  if (e < 32) {
    uint2 pair = lane < 8 ? offsets[lane] : uint2(0);
    uint t = simd_prefix_exclusive_sum(pair.x);
    uint g = simd_prefix_exclusive_sum(pair.y);
    if (lane < 8)
      offsets[lane] = uint2(t, g);
    if (lane == 8) {
      if (total) total[0] = t * TILE_ROWS;
      runs[0] = g;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  first += offsets[e / 32].x;
  used += offsets[e / 32].y;
  for (uint j = 0; j < tiles; ++j)
    owner[first + j] = e;
  for (uint j = 0; j < tiles; j += per_run) {
    uint ntiles = min(per_run, tiles - j);
    uint run_rows = min(ntiles * TILE_ROWS, rows - j * TILE_ROWS);
    uint trim8 = (ntiles * TILE_ROWS - run_rows) >> 3;
    runs[++used] = (first + j) | (ntiles << 24) | (trim8 << 28);
  }
  return first * TILE_ROWS;
}

#endif
