// Scalar BF16 and accumulation helpers shared by the two host samplers.
#ifndef QUENCH_SAMPLING_MATH_H
#define QUENCH_SAMPLING_MATH_H

#include "engine.h"
#include <stdint.h>
#include <string.h>

// An ID is unseen, gets every enabled penalty, or gets repetition alone.
enum { UNSEEN, SEEN, PROMPT_ONLY, SCORE_BANKS };

enum { BF16_VALUES = 1u << 16, SCORE_KEYS = SCORE_BANKS * BF16_VALUES };

// Zero is the unset request value. A repetition penalty of one is also off.
static inline int penalized(const qd_engine_sampling *o) {
  return o->presence != 0 || o->repetition > 1;
}

// The logit of an ID that has occurred. It never rises when presence >= 0.
static inline float penalize(const qd_engine_sampling *o, float l, uint32_t seen) {
  if (o->repetition > 1)
    l = l < 0 ? l * o->repetition : l / o->repetition;
  return seen == SEEN ? l - o->presence : l;
}

static inline float bf16(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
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

// Add p up to n times, exactly as sequential FP64 additions, until
// *acc >= stop (or > stop when strict). Implemented in score_groups.c.
uint32_t qs_add_repeat(double *acc, double p, uint32_t n, double stop, int strict);

#endif
