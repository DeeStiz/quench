// Scalar BF16 and accumulation helpers shared by the two host samplers.
#ifndef QUENCH_SAMPLING_MATH_H
#define QUENCH_SAMPLING_MATH_H

#include <stdint.h>
#include <string.h>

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
