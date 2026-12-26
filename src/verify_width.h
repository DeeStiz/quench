#ifndef QUENCH_VERIFY_WIDTH_H
#define QUENCH_VERIFY_WIDTH_H
#include <stdint.h>

// The prompt loop still uses chunk. Shared storage must also fit one
// verification block, including the pending token, up to context capacity.
static inline uint32_t qd_work_rows(uint32_t chunk, uint32_t verify, uint32_t capacity) {
  uint32_t rows = chunk > verify ? chunk : verify;
  return rows < capacity ? rows : capacity;
}

// Rows of the next prompt step, of the rows still to read. A wide step can
// cost almost the same for few rows as for many, so a short rest goes in fours.
static inline uint32_t qd_prompt_rows(uint32_t chunk, uint32_t narrow_below, uint32_t left) {
  if (left < narrow_below && chunk > 4)
    chunk = 4;
  return left < chunk ? left : chunk;
}

// Prefix stores key both prompt boundaries and the physical ring layout.
// Keep existing keys when the ring was already wide enough. Quench chunks
// and verification blocks each fit in 16 bits.
static inline uint32_t qd_prefix_rows_key(uint32_t chunk, uint32_t work) {
  return work > chunk ? chunk | (work << 16) : chunk;
}

// The target selects one attention plan for the whole batch from its
// last key count. A verification row must use the same reduction as a
// single-token call. Dense uses a separate plan at exactly 1024 keys,
// sparse starts at 2052, and the masked plan changes its partition count
// after 8192, 32768 and 65536. Keep the draft schedule shared by both plans.
static inline uint32_t qd_verify_span(uint32_t position, uint32_t remaining) {
  static const uint32_t ends[] = {1023, 1024, 2051, 8192, 32768, 65536};
  for (unsigned i = 0; i < sizeof ends / sizeof ends[0]; ++i)
    if (position < ends[i]) {
      uint32_t room = ends[i] - position;
      return remaining < room ? remaining : room;
    }
  return remaining;
}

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

// One measured DFlash cycle. ms[0] is the proposal, ms[1] the plain
// target step, and ms[2..cap] target verification. A zero cap means off.
enum { QD_COST_ROWS = 16 };
typedef struct {
  uint32_t cap;
  double ms[QD_COST_ROWS + 1];
} qd_draft_costs;

static inline int qd_cost_valid(const qd_draft_costs *costs) {
  if (costs->cap < 2 || costs->cap > QD_COST_ROWS)
    return 0;
  for (uint32_t i = 0; i <= costs->cap; ++i)
    if (!(costs->ms[i] > 0.0 && costs->ms[i] < 1e6))
      return 0;
  return 1;
}

// Greedy only, after a proposal. Even a plain step pays for that proposal.
// The same conditional acceptance estimate as qd_verify_width, divided by
// measured time. Cross multiply so ties keep the shorter block.
static inline uint32_t qd_measured_rows(const qd_draft_costs *costs, const float *confidence,
                                         uint32_t limit) {
  double reach = 1, expected = 1, best_expected = 1;
  uint32_t best = 1;
  for (uint32_t r = 2; r <= limit && r <= costs->cap; ++r) {
    reach *= 0.95 * (double)confidence[r - 2];
    expected += reach;
    if (expected * (costs->ms[0] + costs->ms[best]) >
        best_expected * (costs->ms[0] + costs->ms[r])) {
      best = r;
      best_expected = expected;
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

#endif
