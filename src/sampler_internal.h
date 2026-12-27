// Private state shared by the per-ID sampler and grouped stream draws.
#ifndef QUENCH_SAMPLER_INTERNAL_H
#define QUENCH_SAMPLER_INTERNAL_H

#include "logit_sampler.h"
#include <string.h>

typedef struct {
  double p;
  uint32_t id;
} cand;

// An ID is unseen, gets every enabled penalty, or gets repetition alone.
enum { UNSEEN, SEEN, PROMPT_ONLY, SCORE_BANKS };

struct qs_sampler {
  uint32_t vocab;
  qd_engine_sampling options;
  uint64_t rng;
  cand *c;
  uint32_t *bins; // lazy histogram for unrestricted streaming top-p
  uint8_t *classes; // stream penalty per ID
  uint32_t *count;  // occurrence counts for windowed sampling
  double *memo;    // lazy exp(score - best) per score key, valid where
  uint32_t *stamp; // stamp[key] == epoch
  uint32_t epoch;
  cand *merge;     // per-bank group lists when a penalty splits keys
};

// Whether seen IDs score differently from the rest.
static inline int penalized(const qd_engine_sampling *o) {
  return o->presence != 0 || o->repetition != 1;
}

// The logit of an ID that has occurred. It never rises when presence >= 0.
static inline float penalize(const qd_engine_sampling *o, float l, uint32_t seen) {
  if (o->repetition != 1)
    l = l < 0 ? l * o->repetition : l / o->repetition;
  return seen == SEEN ? l - o->presence : l;
}

static inline float bf16(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

// Descending probability, then ascending ID.
static inline int before(const cand *a, const cand *b) {
  // Both tests are cheap. Evaluate them together on each heap level.
  return (a->p > b->p) | ((a->p == b->p) & (a->id < b->id));
}

static inline int compare(const void *x, const void *y) {
  const cand *a = x, *b = y;
  return before(a, b) ? -1 : before(b, a) ? 1 : 0;
}

enum { BF16_VALUES = 1u << 16, SCORE_KEYS = SCORE_BANKS * BF16_VALUES };

// With either penalty alone, every penalized ID uses the SEEN bank.
// Only with both penalties do prompt-only IDs need their own bank.
static inline unsigned score_banks(const qd_engine_sampling *o) {
  return 1u + (o->presence != 0) + (o->repetition != 1);
}

static inline uint32_t score_key(const qs_sampler *s, const uint16_t *logits, uint32_t id) {
  uint32_t bank = penalized(&s->options) ? s->classes[id] : UNSEEN;
  return logits[id] | (bank << 16);
}

static inline float scaled(const qd_engine_sampling *o, uint32_t key) {
  float l = bf16((uint16_t)key);
  if (key >= BF16_VALUES)
    l = penalize(o, l, key >> 16);
  return l / o->temperature;
}

int64_t qs_draw_by_score(qs_sampler *s, const uint16_t *logits, uint64_t *rng);
uint32_t qs_add_repeat(double *acc, double p, uint32_t n, double stop, int strict);

#endif
