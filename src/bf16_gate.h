#ifndef QUENCH_BF16_GATE_H
#define QUENCH_BF16_GATE_H
// Preserve MLX's BF16 exponential and sign-dependent sigmoid rounding.
static inline bfloat gate_probability(bfloat x) {
  bfloat exponent = bfloat(precise::exp(abs(float(x))));
  bfloat lower = bfloat(1) / (bfloat(1) + exponent);
  return x < bfloat(0) ? bfloat(lower) : bfloat(1 - lower);
}

#endif
