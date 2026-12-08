// Short Qwen4 hyper-connections retain FP32 gates through the stream mean.
#include <metal_stdlib>
using namespace metal;

kernel void hc_window_norm(device const bfloat *x, device const bfloat *weight,
                           device bfloat *out, uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float partial[8];
  uint base = row * 2048 + tid;
  float values[8], scales[8], sum = 0;
  for (uint j = 0; j < 8; ++j) {
    uint i = base + j * 256;
    values[j] = x[i];
    scales[j] = 1.f + float(weight[i % 8192]);
    sum += values[j] * values[j];
  }
  sum = simd_sum(sum);
  if (lane == 0) partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0;
  for (uint j = 0; j < 8; ++j) sum += partial[j];
  float inv = rsqrt(sum / 2048.f + 1e-6f);
  for (uint j = 0; j < 8; ++j) out[base + j * 256] = bfloat(values[j] * inv * scales[j]);
}

kernel void hc_window_low(device const float *x, device bfloat *out,
                          constant uint *p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
  if (i < p[0]) {
    float z = x[i] * .25f;
    out[i] = bfloat(z / (1.f + exp(-z)));
  }
}

kernel void hc_window_mix(device const float *mix, device const bfloat *normed,
                          device bfloat *out, uint i [[thread_position_in_grid]]) {
  uint row = i / 8192, stream = i % 4, col = (i % 8192) / 4;
  uint j = row * 8192 + stream * 2048 + col;
  float gate = 1.f / (1.f + exp(-mix[j]));
  float v = gate * float(normed[j]);
  v += simd_shuffle_down(v, 1);
  v += simd_shuffle_down(v, 2);
  if (stream == 0) out[row * 2048 + col] = bfloat(v * .25f);
}

kernel void hc_window_inject(device const float *x, device bfloat *out,
                             constant uint *p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
  if (i < p[0]) out[i] = bfloat(2.f / (1.f + exp(-x[i] * .25f)));
}
