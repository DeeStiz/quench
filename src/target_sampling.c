// Verify one proposal or draw a token directly from a target distribution.
#include "target_sampling.h"
#include "sampling_math.h"
#include <math.h>

const uint8_t *qd_target_begin(uint8_t *seen, uint32_t vocab,
                               const qd_engine_sampling *s,
                               const uint32_t *ids, uint32_t count) {
  size_t bytes = qd_target_history_bytes(vocab) / 2;
  memset(seen, 0, bytes);
  if (!(s->repetition > 1))
    return NULL;
  uint8_t *prompt = seen + bytes;
  memset(prompt, 0, bytes);
  for (uint32_t j = 0; j < count; ++j) {
    uint32_t id = ids[j];
    if (id < vocab)
      prompt[id >> 3] |= (uint8_t)(1u << (id & 7));
  }
  return prompt;
}

uint32_t qd_target_hold(qd_target_row row, const qd_constraint *c, uint32_t id, double u) {
  if (id >= row.vocab || c->accept(c->context, id))
    return id;
  if (!row.logits || !(row.allowed = c->mask(c->context, row.vocab)))
    return row.vocab;
  id = qd_target_pick(row, NULL, u, 0);
  if (id < row.vocab)
    c->accept(c->context, id);
  return id;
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

// With no filtering or penalties, the BF16 logit determines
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
  if (!row.allowed && row.vocab >= 2 * 65536 && row.logits &&
      s->presence == 0 && s->min_p == 0 && (s->repetition == 0 || s->repetition == 1) &&
      s->temperature > 0 && isfinite(s->temperature) &&
      (s->top_p == 0 || s->top_p == 1) && (!s->top_k || s->top_k >= row.vocab))
    return full_draw(row, q, draft, qx, u, accept);

  uint32_t n = qd_target_dist(row);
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
