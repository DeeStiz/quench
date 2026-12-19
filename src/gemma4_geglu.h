#ifndef QUENCH_GEMMA4_GEGLU_H
#define QUENCH_GEMMA4_GEGLU_H
#include <metal_stdlib>

// Both inputs have already been rounded by their BF16 projections. Keep
// the activation rounding before the multiply, even in the fused kernel.
static inline bfloat gemma_geglu_value(bfloat gate, bfloat up) {
  float a = float(gate);
  // Saturate the tails before tanh to avoid overflow on negative inputs.
  float z = 0.7978845608f * a * (1.f + 0.044715f * a * a);
  float g = 0.5f * a * (1.f + metal::precise::tanh(metal::clamp(z, -10.f, 10.f)));
  return bfloat(float(bfloat(g)) * float(up));
}

#endif
