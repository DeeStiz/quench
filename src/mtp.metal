#include <metal_stdlib>
using namespace metal;

// The MTP head normalizes the entire 8192-channel residual before projecting
// its four 2048-channel streams. The embedding norm uses 2048 channels.
kernel void mtp_input_norm(device const bfloat *x, device const bfloat *weight,
                           device bfloat *out, constant uint *p [[buffer(15)]],
                           uint3 g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  uint width = p[0], base = g.x * width;
  threadgroup float sums[8];
  float sum = 0;
  for (uint i = tid; i < width; i += 256) {
    float v = x[base + i];
    sum = fma(v, v, sum);
  }
  sum = simd_sum(sum);
  if (!lane) sums[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg) {
    float total = simd_sum(lane < 8 ? sums[lane] : 0.f);
    if (!lane) sums[0] = fast::rsqrt(total / float(width) + 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < width; i += 256)
    out[base + i] = bfloat((float(x[base + i]) * sums[0]) * (1.f + float(weight[i])));
}

kernel void mtp_add_embedding(device const bfloat *embedding, device const bfloat *hidden,
                              device bfloat *out, constant uint *p [[buffer(15)]],
                              uint i [[thread_position_in_grid]]) {
  if (i < p[0] * 8192)
    out[i] = bfloat(float(hidden[i]) + float(embedding[(i / 8192) * 2048 + i % 2048]));
}
