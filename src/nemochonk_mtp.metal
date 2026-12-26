// Glue between the standalone NextN projection and the shared sparse
// attention / latent MoE kernels. Nano has one 3072-wide residual here.
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

constant uint nkt_dim = 3072;

static inline float nkt_rms(float squares, float eps, threadgroup float *partial,
                            uint sg, uint lane) {
  float sum = simd_sum(squares);
  if (!lane)
    partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return precise::rsqrt(simd_sum(lane < 8u ? partial[lane] : 0.0f) / float(nkt_dim) + eps);
}

// One group per half of [norm(token embedding), norm(target hidden)].
kernel void nkt_join(device const bfloat *embed, device const bfloat *hidden,
                     device const bfloat *enorm, device const bfloat *hnorm,
                     device bfloat *joined, constant uint *p [[buffer(15)]],
                     uint3 g [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  device const bfloat *x = g.x ? hidden + (p[0] + g.y) * nkt_dim : embed + g.y * nkt_dim;
  device const bfloat *w = g.x ? hnorm : enorm;
  device bfloat *out = joined + (g.y * 2 + g.x) * nkt_dim;
  float ss = 0.0f;
  for (uint i = tid; i < nkt_dim; i += 256) {
    float v = float(x[i]);
    ss = fma(v, v, ss);
  }
  threadgroup float partial[8];
  float inv = nkt_rms(ss, as_type<float>(p[1]), partial, sg, lane);
  for (uint i = tid; i < nkt_dim; i += 256)
    out[i] = bfloat(float(x[i]) * inv * float(w[i]));
}

kernel void nkt_residual(device const bfloat *x, device const bfloat *attn,
                         device float *shortcut, device float *residual,
                         constant uint *p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
  if (i < p[0]) {
    shortcut[i] = float(x[i]);
    residual[i] = float(x[i]) + float(attn[i]);
  }
}

kernel void nkt_finish(device const float *residual, device const float *update,
                       device const bfloat *w, device bfloat *out,
                       constant uint *p [[buffer(15)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  float ss = 0.0f;
  for (uint i = tid; i < nkt_dim; i += 256) {
    float v = residual[i] + update[i];
    ss = fma(v, v, ss);
  }
  threadgroup float partial[8];
  float inv = nkt_rms(ss, as_type<float>(p[0]), partial, sg, lane);
  for (uint i = tid; i < nkt_dim; i += 256)
    out[i] = bfloat((residual[i] + update[i]) * inv * float(w[i]));
}
