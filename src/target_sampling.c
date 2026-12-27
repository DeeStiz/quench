#include "target_sampling.h"
#include "token_mask.h"
#include <float.h>
#include <math.h>
#include <string.h>

static inline float bf16(uint16_t v) {
  uint32_t bits = (uint32_t)v << 16;
  float f;
  memcpy(&f, &bits, sizeof f);
  return f;
}

static inline int earlier(qd_candidate a, qd_candidate b) {
  return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

// Map finite floats to unsigned keys in descending logit order. Treat
// signed zeros as a tie. A stable sort retains increasing ID within ties.
static inline uint32_t order_key(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof bits);
  if (value == 0)
    bits = 0;
  return bits & 0x80000000u ? bits : bits ^ 0x7fffffffu;
}

static void order_all(qd_candidate *c, qd_candidate *scratch, uint32_t n,
                      int penalized) {
  // Without a presence adjustment the low 16 bits of every logit are
  // zero. Sort by the high bytes only, preserving the full BF16 order.
  for (unsigned shift = penalized ? 0 : 16; shift < 32; shift += 8) {
    uint32_t offsets[256] = {0};
    for (uint32_t i = 0; i < n; ++i)
      ++offsets[(order_key(c[i].logit) >> shift) & 255];
    uint32_t start = 0;
    for (unsigned i = 0; i < 256; ++i) {
      uint32_t count = offsets[i];
      offsets[i] = start;
      start += count;
    }
    for (uint32_t i = 0; i < n; ++i)
      scratch[offsets[(order_key(c[i].logit) >> shift) & 255]++] = c[i];
    qd_candidate *swap = c;
    c = scratch;
    scratch = swap;
  }
}

// A single counting pass and a stable scatter suffice for unadjusted
// BF16 logits. Reuse the second candidate buffer as the histogram.
static uint32_t order_bf16(const uint16_t *logits, uint32_t vocab,
                           uint32_t k, qd_candidate *c) {
  qd_candidate *bucket = c + vocab;
  memset(bucket, 0, 65536 * sizeof *bucket);
  for (uint32_t i = 0; i < vocab; ++i) {
    float f = bf16(logits[i]);
    if (!isfinite(f))
      return 0;
    ++bucket[order_key(f) >> 16].id;
  }
  uint32_t start = 0;
  for (unsigned i = 0; i < 65536; ++i) {
    uint32_t count = bucket[i].id;
    bucket[i].id = start;
    start += count;
  }
  for (uint32_t i = 0; i < vocab; ++i) {
    float f = bf16(logits[i]);
    uint32_t rank = bucket[order_key(f) >> 16].id++;
    if (rank < k)
      c[rank] = (qd_candidate){f, i};
  }
  return k;
}

static inline int contains(const uint32_t *ids, uint32_t n, uint32_t id) {
  for (uint32_t i = 0; i < n; ++i)
    if (ids[i] == id)
      return 1;
  return 0;
}

// Insertion into a small sorted list. A full list rejects any item that
// ranks below its last entry without shifting the array.
static inline uint32_t insert(qd_candidate *c, uint32_t n, uint32_t limit,
                              qd_candidate item) {
  if (n == limit && !earlier(item, c[n - 1]))
    return n;
  if (n < limit)
    ++n;
  uint32_t i = n - 1;
  while (i && earlier(item, c[i - 1])) {
    c[i] = c[i - 1];
    --i;
  }
  c[i] = item;
  return n;
}

static uint32_t filtered(const qd_engine_sampling *s, const qd_candidate *c,
                         double *probs, uint32_t n, uint32_t k) {
  if (!n)
    return 0;

  double total = 0;
  for (uint32_t i = 0; i < n; ++i) {
    probs[i] = i && c[i].logit == c[i - 1].logit
                   ? probs[i - 1]
                   : exp((double)(c[i].logit - c[0].logit) / s->temperature);
    total += probs[i];
  }
  if (s->top_p > 0 && s->top_p < 1) {
    // A sorted prefix of n is sufficient only if even giving all k-n
    // unknown entries the last known weight cannot move the cutoff.
    // Allow for rounding in the full row's sequential sum.
    double upper = total;
    if (n < k)
      upper = (total + (k - n) * probs[n - 1]) * (1 + 2.0 * k * DBL_EPSILON);
    double run = 0;
    for (uint32_t i = 0; i < n; ++i)
      if ((run += probs[i]) >= s->top_p * total) {
        if (run < s->top_p * upper)
          return 0;
        n = i + 1;
        total = run;
        break;
      }
  } else if (n < k && probs[n - 1] >= s->min_p) {
    return 0;
  }
  if (s->min_p > 0) {
    uint32_t keep = 1;
    double run = probs[0];
    while (keep < n && probs[keep] >= s->min_p * probs[0])
      run += probs[keep++];
    n = keep;
    total = run;
  }
  double inv = 1.0 / total;
  for (uint32_t i = 0; i < n; ++i)
    probs[i] *= inv;
  return n;
}

enum { SMALL = 256 };

uint32_t qd_target_dist(const qd_engine_sampling *s, uint32_t vocab,
                        const uint16_t *logits, const uint8_t *seen,
                        const uint32_t *intra, uint32_t intra_n,
                        const float *values, const uint32_t *ids,
                        qd_candidate *c, double *probs) {
  if (!(s->temperature > 0) || !isfinite(s->temperature) ||
      !isfinite(s->presence) || !vocab)
    return 0;
  const float penalty = s->presence;
  const uint32_t k = s->top_k && s->top_k < vocab ? s->top_k : vocab;
  // Keep only a small winning set when k is bounded. This also avoids
  // sorting a full row when an intra-block adjustment needs a rescan.
  uint32_t n = 0;
  // At most intra_n entries can drop below the GPU cutoff. A negative
  // penalty could promote an ID from anywhere outside the shortlist.
  uint32_t reserve = penalty ? intra_n : 0;
  if (values && ids && qd_use_shortlist(s) && vocab >= 64 &&
      reserve < 64 && (!reserve || penalty > 0)) {
    uint32_t known = k < 64 - reserve ? k : 64 - reserve;
    uint32_t examined = known + reserve;
    for (uint32_t i = 0; i < examined; ++i) {
      if (ids[i] >= vocab || !isfinite(values[i]))
        return 0;
      float value = values[i];
      if (penalty && contains(intra, intra_n, ids[i])) {
        value -= penalty;
        if (!isfinite(value))
          return 0;
      }
      n = insert(c, n, known, (qd_candidate){value, ids[i]});
    }
    uint32_t kept = filtered(s, c, probs, n, k);
    if (kept)
      return kept;
    n = 0;
  }
  if (logits && !penalty && k > SMALL && vocab >= 65536) {
    n = order_bf16(logits, vocab, k, c);
  } else {
    if (!logits || (penalty && !seen))
      return 0;
    for (uint32_t i = 0; i < vocab; ++i) {
      float value = bf16(logits[i]);
      if (!isfinite(value))
        return 0;
      // IDs arrive in increasing order. A nonnegative penalty cannot
      // make a tie or a lower score outrank an existing winner.
      if (k <= SMALL && n == k && penalty >= 0 && value <= c[n - 1].logit)
        continue;
      if (penalty && ((seen[i >> 3] & (1u << (i & 7))) ||
                      contains(intra, intra_n, i))) {
        value -= penalty;
        if (!isfinite(value))
          return 0;
      }
      if (k <= SMALL)
        n = insert(c, n, k, (qd_candidate){value, i});
      else
        c[n++] = (qd_candidate){value, i};
    }
    if (k > SMALL) {
      order_all(c, c + vocab, n, penalty != 0);
      if (n > k)
        n = k;
    }
  }
  return filtered(s, c, probs, n, k);
}

// As qd_target_dist, over the allowed IDs of a full row.
static uint32_t allowed_dist(qd_target_row row) {
  const qd_engine_sampling *s = row.sample;
  const float penalty = s->presence;
  uint32_t n = 0;
  if (!(s->temperature > 0) || !isfinite(s->temperature) || !isfinite(penalty) ||
      !row.logits || (penalty && !row.seen))
    return 0;
  const uint32_t k = s->top_k;
  qs_ids ids = {.mask = row.allowed, .vocab = row.vocab};
  for (uint32_t i = qs_next(&ids); i < row.vocab; i = qs_next(&ids)) {
    float value = bf16(row.logits[i]);
    if (penalty && ((row.seen[i >> 3] & (1u << (i & 7))) ||
                    contains(row.intra, row.intra_n, i)))
      value -= penalty;
    if (!isfinite(value))
      return 0;
    if (k && k <= SMALL)
      n = insert(row.c, n, k, (qd_candidate){value, i});
    else
      row.c[n++] = (qd_candidate){value, i};
  }
  if (!k || k > SMALL) {
    order_all(row.c, row.c + row.vocab, n, penalty != 0);
    if (k && k < n)
      n = k;
  }
  return filtered(s, row.c, row.probs, n, n);
}

static double residual(qd_candidate *c, double *probs, uint32_t n,
                       uint32_t vocab, const uint32_t *ids,
                       const double *draft, uint32_t count) {
  if (n <= 64) {
    for (uint32_t j = 0; j < count; ++j)
      for (uint32_t i = 0; i < n; ++i)
        if (c[i].id == ids[j]) {
          probs[i] = fmax(0, probs[i] - draft[j]);
          break;
        }
  } else {
    // Index just the current distribution. Only proposal IDs will be read,
    // so initialize those slots (including any outside the nucleus) first.
    qd_candidate *rank = c + vocab;
    for (uint32_t j = 0; j < count; ++j)
      if (ids[j] < vocab)
        rank[ids[j]].id = n;
    for (uint32_t i = 0; i < n; ++i)
      rank[c[i].id].id = i;
    for (uint32_t j = 0; j < count; ++j) {
      uint32_t i = ids[j] < vocab ? rank[ids[j]].id : n;
      if (i < n)
        probs[i] = fmax(0, probs[i] - draft[j]);
    }
  }
  double remaining = 0;
  for (uint32_t i = 0; i < n; ++i)
    remaining += probs[i];
  return remaining;
}

// With no filtering or presence adjustment the BF16 logit determines
// each ID's probability. Sum equal scores in a histogram, then visit
// only the chosen bucket in ID order instead of sorting the full row.
// The same residual subtraction applies to each proposed ID, even if
// several of them share a score.
static uint32_t full_draw(qd_target_row row, const qd_proposal *q,
                          const double *draft, double qx, double u,
                          double accept) {
  enum { BINS = 65536 };
  qd_candidate *bucket = row.c;
  double *weight = row.probs, *mass = row.probs + BINS;
  memset(bucket, 0, BINS * sizeof *bucket);
  uint32_t lo = BINS, hi = 0;
  for (uint32_t i = 0; i < row.vocab; ++i) {
    float value = bf16(row.logits[i]);
    if (!isfinite(value))
      return row.vocab;
    uint32_t b = order_key(value) >> 16;
    ++bucket[b].id;
    bucket[b].logit = value;
    if (b < lo) lo = b;
    if (b > hi) hi = b;
  }
  double total = 0;
  for (uint32_t b = lo; b <= hi; ++b) {
    if (!bucket[b].id)
      continue;
    weight[b] = exp((double)(bucket[b].logit - bucket[lo].logit) /
                    row.sample->temperature);
    total += mass[b] = weight[b] * bucket[b].id;
  }
  double remaining = total;
  if (q) {
    double px = weight[order_key(bf16(row.logits[q->id])) >> 16];
    if (accept * qx * total < px)
      return q->id;
    for (uint32_t j = 0; j < q->n; ++j) {
      uint32_t b = order_key(bf16(row.logits[q->ids[j]])) >> 16;
      double remove = fmin(weight[b], draft[j] * total);
      mass[b] -= remove;
      remaining -= remove;
    }
    if (remaining <= 0)
      return q->id;
  }
  u *= remaining;
  uint32_t chosen = lo;
  for (uint32_t b = lo; b <= hi; ++b) {
    if (!bucket[b].id || mass[b] <= 0)
      continue;
    chosen = b;
    if (u < mass[b])
      break;
    u -= mass[b];
  }
  uint32_t last = row.vocab;
  for (uint32_t i = 0; i < row.vocab; ++i) {
    if (bf16(row.logits[i]) != bucket[chosen].logit)
      continue;
    double p = weight[chosen];
    if (q)
      for (uint32_t j = 0; j < q->n; ++j)
        if (q->ids[j] == i) {
          p -= draft[j] * total;
          break;
        }
    if (p > 0) {
      last = i;
      if ((u -= p) < 0)
        break;
    }
  }
  return last;
}

uint32_t qd_target_pick(qd_target_row row, const qd_proposal *q,
                        double u, double accept) {
  const qd_engine_sampling *s = row.sample;
  double draft[64], qx = 0;
  if (q) {
    if (!q->ids || !q->probs || q->id >= row.vocab || q->n > 64)
      return row.vocab;
    double sum = 0;
    for (uint32_t j = 0; j < q->n; ++j) {
      if (q->ids[j] >= row.vocab || !isfinite(q->probs[j]) || q->probs[j] < 0)
        return row.vocab;
      sum += q->probs[j];
    }
    if (!(sum > 0))
      return row.vocab;
    for (uint32_t j = 0; j < q->n; ++j) {
      draft[j] = q->probs[j] / sum;
      if (q->ids[j] == q->id)
        qx = draft[j];
    }
    if (!(qx > 0))
      return row.vocab;
  }
  if (!row.allowed && row.vocab >= 2 * 65536 && row.logits && !s->presence && !s->min_p &&
      s->temperature > 0 && isfinite(s->temperature) &&
      (!s->top_p || s->top_p == 1) && (!s->top_k || s->top_k >= row.vocab))
    return full_draw(row, q, draft, qx, u, accept);

  uint32_t n = row.allowed ? allowed_dist(row)
                           : qd_target_dist(s, row.vocab, row.logits, row.seen, row.intra,
                                            row.intra_n, row.values, row.ids, row.c, row.probs);
  if (!n)
    return row.vocab;
  if (q) {
    for (uint32_t i = 0; i < n; ++i)
      if (row.c[i].id == q->id && accept * qx < row.probs[i])
        return q->id;
    double remaining = residual(row.c, row.probs, n, row.vocab,
                                 q->ids, draft, q->n);
    if (remaining <= 0)
      return q->id;
    u *= remaining;
  }
  uint32_t last = row.vocab;
  for (uint32_t i = 0; i < n; ++i)
    if (row.probs[i] > 0) {
      last = row.c[i].id;
      if ((u -= row.probs[i]) < 0)
        break;
    }
  return last;
}
