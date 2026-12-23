// Compare complete plans. Never discard a combination because a component lost.
#ifndef QUENCH_OPTIMIZATION_SCORE_H
#define QUENCH_OPTIMIZATION_SCORE_H

#include "optimization_probe.h"
#include <math.h>

// Normalize the adapter-default sentinel before measuring. Keep exactly
// one baseline and never promote an unsupported corrected-draft route.
static inline unsigned qd_normalize_plans(qd_candidate *plans, unsigned count,
                                          qd_verify_route base, int allow_corrected) {
  unsigned used = 0;
  for (unsigned i = 0; i < count; ++i) {
    qd_candidate p = plans[i];
    if (p.verifier == QD_VERIFY_FAMILY)
      p.verifier = base;
    if (p.verifier == QD_VERIFY_ROWS_MTP && !allow_corrected)
      continue;
    unsigned j = 0;
    for (; j < used; ++j)
      if (p.verifier == plans[j].verifier && p.chunk == plans[j].chunk &&
          p.copy_gram == plans[j].copy_gram)
        break;
    if (j == used)
      plans[used++] = p;
  }
  return used;
}

static inline int qd_valid_cost(const qd_probe_result *r) {
  return isfinite(r->total_s[0] + r->total_s[1]) &&
         r->total_s[0] > 0 && r->total_s[1] > 0;
}

// Round two reverses execution order. Prefer baseline on noise, except
// when an exact candidate can restore parity with the reference.
static inline int qd_best_candidate(const qd_probe_result *results, unsigned count) {
  if (!results || !count || !qd_valid_cost(results))
    return -1;
  int best = 0;
  double cost = INFINITY;
  for (unsigned i = 1; i < count; ++i) {
    const qd_probe_result *r = &results[i];
    if (!r->exact || !r->exercised || !qd_valid_cost(r))
      continue;
    if (results->exact && (r->total_s[0] > .97 * results->total_s[0] ||
                           r->total_s[1] > .97 * results->total_s[1]))
      continue;
    double sum = r->total_s[0] + r->total_s[1];
    if (sum < cost) {
      best = (int)i;
      cost = sum;
    }
  }
  return (best || results->exact) ? best : -1;
}
#endif
