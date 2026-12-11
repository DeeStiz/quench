#pragma once

#include <stdint.h>

// Scores are pre-draw expectations conditional on earlier proposals. For
// sampling, include a slot or stop BEFORE looking at any subsequent score.
// Searching past a local maximum leaks the excluded proposal through later
// conditional distributions and biases the target draw on the bonus row.
// Greedy verification can search the entire block.
static inline uint32_t qd_verify_width(const float *confidence, uint32_t min_rows,
                                       uint32_t max_rows, uint32_t pre_rows,
                                       int sampling, double alpha, double slope,
                                       double switch_cost) {
  double reach = 1, expected = 1, best_rate = -1;
  uint32_t best = min_rows;
  for (uint32_t r = 2; r <= max_rows; ++r) {
    double p = sampling ? 0.15 + alpha * confidence[r - 2]
                        : 0.95 * confidence[r - 2];
    reach *= p;
    expected += reach;
    if (r < min_rows)
      continue;
    double cost = 1 + slope * ((double)r - 3) + (r != pre_rows ? switch_cost : 0);
    double rate = expected / cost;
    if (rate > best_rate) {
      best = r;
      best_rate = rate;
    } else if (sampling) {
      break;
    }
  }
  return best;
}

// Count only greedy DSpark blocks. A narrow verification costs less than a
// wide one. Use a conservative cost floor of 1.1 + 0.2 * drafts target rows
// (see qd_dspark_choose_rows), avoiding wall-clock decisions during replay.
typedef struct {
  uint32_t blocks, offered, hits, resume;
} qd_dspark_feedback;

static inline void qd_dspark_observe(qd_dspark_feedback *w, uint32_t proposed,
                                     uint32_t accepted, uint32_t next) {
  w->offered += proposed;
  w->hits += accepted;
  if (++w->blocks == 12) {
    if (10 * w->hits < w->blocks + 2 * w->offered)
      w->resume = next + 32;
    w->blocks = w->offered = w->hits = 0;
  }
}
