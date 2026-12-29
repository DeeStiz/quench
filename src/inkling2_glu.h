#ifndef QUENCH_INKLING2_GLU_H
#define QUENCH_INKLING2_GLU_H
// Inkling-2's activations, for the kernels of its own banks and of ggml's.
#include <metal_stdlib>
using namespace metal;

inline float ink_tanh(float x) {
  // Preserve NaN so downstream nonfinite checks catch bugs instead of clamping!
  if (isnan(x))
    return x;
  x = clamp(x, -18.0f, 18.0f);
  float e = exp(-2.0f * fabs(x));
  float t = (1.0f - e) / (1.0f + e);
  return x < 0.0f ? -t : t;
}

inline float ink_sigmoid(float x) {
  return x >= 0.0f ? 1.0f / (1.0f + exp(-x))
                   : (exp(x) / (1.0f + exp(x)));
}

inline float softcapped_swiglu(float g_val, float u_val) {
  constexpr float g_cap = 4.0f;
  constexpr float u_cap = 25.0f;
  float gc = ink_tanh(g_val * (1.0f / g_cap)) * g_cap;
  float uc = ink_tanh(u_val * (1.0f / u_cap)) * u_cap;
  return gc * ink_sigmoid(g_val) * uc;
}

#endif
