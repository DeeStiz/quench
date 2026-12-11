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
