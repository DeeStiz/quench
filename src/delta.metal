#include <metal_stdlib>
using namespace metal;
typedef bfloat B;
#define PARAM constant uint *p [[buffer(15)]]
#define GLOBAL uint i [[thread_position_in_grid]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]

kernel void causal_conv(device const B *qkv, device const B *prior,
                        device const B *w, device B *value, device B *next,
                        PARAM, GLOBAL) {
  if (i >= p[0] * 8192)
    return;
  uint row = i / 8192, d = i % 8192;
  float sum = 0;
  for (uint j = 0; j < 4; j++) {
    uint at = row + j;
    float x =
        at < 3 ? float(prior[at * 8192 + d]) : float(qkv[(at - 3) * 8192 + d]);
    sum = fma(x, float(w[d * 4 + j]), sum);
  }
  float v = float(B(sum));
  value[i] = B(v * float(B(1.f / (1.f + exp(-v)))));
  if (row == 0 && p[0] < 3)
    for (uint j = 0; j < 3 - p[0]; j++)
      next[j * 8192 + d] = prior[(j + p[0]) * 8192 + d];
  if (row + 3 >= p[0])
    next[(row + 3 - p[0]) * 8192 + d] = qkv[i];
}
kernel void delta_qk(device B *qkv, GROUP, LANE) {
  uint head = g.x % 32, base = g.y * 8192 + head * 128;
  float s = 0;
  for (uint j = lane * 4; j < lane * 4 + 4; j++) {
    float x = qkv[base + j];
    s = float(B(s + float(B(x * x))));
  }
  float inv = float(B(rsqrt(float(B(simd_sum(s))) + 1e-6f)));
  for (uint j = lane; j < 128; j += 32) {
    B unit = B(float(qkv[base + j]) * inv);
    qkv[base + j] =
        head < 16 ? B(float(unit) * float(B(0.0883883476483f))) : unit;
  }
}
kernel void delta_gates(device const B *a, device const B *b,
                        device const B *log_rate, device const B *bias,
                        device float2 *decay_beta, PARAM, GLOBAL) {
  if (i >= p[0] * 32)
    return;
  float x = B(float(a[i]) + float(bias[i % 32]));
  float sp = B(max(x, 0.f) + log(1.f + exp(-abs(x))));
  decay_beta[i] = float2(exp(-exp(float(log_rate[i % 32])) * sp),
                         float(B(1.f / (1.f + exp(-float(b[i]))))));
}
// A SIMD group owns one value row of one recurrent head; the key dimension
// is distributed across lanes. Keep its FP32 state in registers over time.
kernel void delta_scan(device const B *qkv, device const float2 *decay_beta,
                       device const float *prior, device float *next,
                       device B *out, PARAM, GROUP, LANE) {
  uint h = g.y, d = g.x, state = (h * 128 + d) * 128;
  float s[4];
  for (uint j = 0; j < 4; j++)
    s[j] = prior[state + lane + 32 * j];
  for (uint row = 0; row < p[0]; row++) {
    uint base = row * 8192 + (h / 2) * 128;
    float k[4], q[4], dot = 0;
    float2 gb = decay_beta[row * 32 + h];
    for (uint j = 0; j < 4; j++) {
      k[j] = float(qkv[base + 2048 + lane + j * 32]);
      q[j] = float(qkv[base + lane + j * 32]);
      s[j] *= gb.x;
      dot = fma(s[j], k[j], dot);
    }
    float correction =
        (float(qkv[row * 8192 + 4096 + h * 128 + d]) - simd_sum(dot)) * gb.y;
    float y = 0;
    for (uint j = 0; j < 4; j++) {
      s[j] = fma(k[j], correction, s[j]);
      y = fma(q[j], s[j], y);
    }
    y = simd_sum(y);
    if (!lane)
      out[(row * 32 + h) * 128 + d] = B(y);
  }
  for (uint j = 0; j < 4; j++)
    next[state + lane + j * 32] = s[j];
}
kernel void delta_norm_gate(device const B *value, device const B *z,
                            device const B *weight, device B *out, GROUP,
                            LANE) {
  uint base = g.x * 128;
  float sum = 0;
  for (uint j = lane * 4; j < lane * 4 + 4; j++) {
    float v = value[base + j];
    sum = fma(v, v, sum);
  }
  float inv = rsqrt(simd_sum(sum) / 128.f + 1e-6f);
  for (uint j = lane; j < 128; j += 32) {
    B normalized = B(float(value[base + j]) * inv);
    B norm = B(float(normalized) * float(weight[j]));
    out[base + j] = B(float(norm) / (1.f + exp(-float(z[base + j]))));
  }
}
