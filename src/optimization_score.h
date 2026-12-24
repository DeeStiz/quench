// Compare complete plans. Never discard a combination because a component lost.
#ifndef QUENCH_OPTIMIZATION_SCORE_H
#define QUENCH_OPTIMIZATION_SCORE_H

#include "optimization_probe.h"
#include <math.h>
#include <string.h>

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

// A large prefill gain must not hide a sustained decode regression or
// material memory increase. Never protect a baseline with incorrect IDs.
static inline int qd_plan_regressed(const qd_probe_result *base, const qd_probe_result *r) {
  double decode = base->decode_s[0] + base->decode_s[1];
  double first = base->first_s[0] + base->first_s[1];
  return (decode > 0 && r->decode_s[0] + r->decode_s[1] > decode * 1.05) ||
         (first > 0 && r->first_s[0] + r->first_s[1] > first * 1.05) ||
         (base->peak_bytes[0] && r->peak_bytes[0] > base->peak_bytes[0] * 1.05) ||
         (base->peak_bytes[1] && r->peak_bytes[1] > base->peak_bytes[1] * 1.05);
}

// Round two reverses execution order. Prefer baseline on noise, except
// when an exact candidate can restore parity with the reference.
static inline int qd_best_candidate(const qd_probe_result *results, unsigned count) {
  if (!results || !count || (results->exact && !qd_valid_cost(results)))
    return -1;
  int best = 0;
  double cost = INFINITY;
  for (unsigned i = 1; i < count; ++i) {
    const qd_probe_result *r = &results[i];
    if (!r->exact || !r->exercised || !qd_valid_cost(r))
      continue;
    if (results->exact && (qd_plan_regressed(results, r) || r->total_s[0] > .97 * results->total_s[0] ||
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
// A fallback layout can be fast for decode yet very slow on prompt tiles.
// Use the verified four-row plan as the reference on that hardware. Keep
// the wide plan if the short plan fails parity or regresses a resource.
static inline int qd_prefill_winner(const qd_candidate *plans, const qd_probe_result *r,
                                    unsigned count) {
  if (!plans || !count || count > QD_MAX_CANDIDATES || !r)
    return -1;
  for (unsigned i = 1; i < count; ++i) {
    if (plans[0].chunk <= 4 || plans[i].chunk != 4 ||
        plans[i].copy_gram != plans[0].copy_gram || plans[i].verifier != plans[0].verifier ||
        !r[i].exact || !r[i].exercised || !qd_valid_cost(r + i) ||
        (r[0].exact && (!qd_valid_cost(r) || qd_plan_regressed(r, r + i))))
      continue;
    qd_probe_result ordered[QD_MAX_CANDIDATES];
    memcpy(ordered, r, count * sizeof *r);
    // A combination must respect the original budget too. Two successive
    // five-percent allowances must never compound.
    if (r[0].exact)
      for (unsigned j = 1; j < count; ++j)
        if (qd_plan_regressed(r, r + j))
          ordered[j].exercised = 0;
    ordered[0] = r[i];
    ordered[i] = r[0];
    int best = qd_best_candidate(ordered, count);
    return best == 0 ? (int)i : best == (int)i ? 0 : best;
  }
  return qd_best_candidate(r, count);
}
#endif
