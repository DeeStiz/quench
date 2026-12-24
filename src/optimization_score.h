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

// The prompt length below which four rows beat a wide chunk, on a line through
// the difference of their times at two lengths, which may cross past the second.
// Setup is in both and drops out. Near the result both take equally long, so an
// error there costs little. Never above chunk, so that no full chunk is split.
static inline uint32_t qd_narrow_below(const uint32_t length[2], const double narrow[2],
                                       const double wide[2], uint32_t chunk) {
  uint32_t most = chunk < QD_NARROW_MOST ? chunk : QD_NARROW_MOST;
  double lead = wide[0] - narrow[0], late = wide[1] - narrow[1];
  if (!isfinite(lead + late) || !(lead > .05 * wide[0]))
    return 0;
  if (late >= lead) // the lines never cross
    return most;
  double at = length[0] + (length[1] - length[0]) * lead / (lead - late);
  return at < most ? (uint32_t)at : most;
}

static inline int qd_valid_cost(const qd_probe_result *r) {
  return isfinite(r->total_s[0] + r->total_s[1]) &&
         r->total_s[0] > 0 && r->total_s[1] > 0;
}

// Keep a separate decode guard for speculation even when prompt and
// verification widths are independent. Only plain decoding can skip it. The
// comparison shares the engine's KV format, graph options and checkpoint.
static inline int qd_plain_prefill_change(const qd_engine_options *e,
                                          qd_candidate base, qd_candidate c) {
  return e && base.chunk > 4 && c.chunk == 4 && c.verifier == base.verifier &&
         !c.copy_gram && !base.copy_gram && !e->copy_gram && !e->depth &&
         !e->dflash_dir && !e->batch_verify && !e->masked_attention &&
         !e->prime_parts && !e->copy_limit && !e->vocab_limit;
}

// A large prefill gain must not hide a sustained decode regression or
// material memory increase. Never protect a baseline with incorrect IDs.
static inline int qd_plan_regressed(const qd_probe_result *base, const qd_probe_result *r) {
  double decode = base->decode_s[0] + base->decode_s[1];
  double first = base->first_s[0] + base->first_s[1];
  return (!r->prefill_only && decode > 0 && r->decode_s[0] + r->decode_s[1] > decode * 1.05) ||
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
#endif
