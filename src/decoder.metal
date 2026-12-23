// Kernels of the shared decoder (src/decoder_graph.c) that no other family
// has. Attention, projections and the output head are shared kernels.
#include <metal_stdlib>
using namespace metal;

typedef bfloat B;

#define DECODER_P constant uint *p [[buffer(15)]]
#define DECODER_GROUP uint3 g [[threadgroup_position_in_grid]]
#define DECODER_TID uint tid [[thread_index_in_threadgroup]]

// y = one query or key head of x, normed by w if p[3], then rotated. The
// first half of a head pairs with the second. frequencies holds the angle per
// position of each pair, so every rotary variant runs the same code.
// p: D, heads, eps, normed, pos0, scale of sine and cosine.
// Grid (heads, rows, 1), width D.
inline void rotate_head(device const B *in, device const B *w, device const float *frequencies,
                        device B *out, constant uint *p, uint3 g, uint tid, uint simds,
                        uint sg, threadgroup float *sums) {
  uint D = p[0], half_d = D / 2u;
  float inv = 1.0f;
  if (p[3]) {
    float v = float(in[tid]);
    float sum = simd_sum(v * v);
    if (tid % 32u == 0u)
      sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float square = 0.0f;
    for (uint i = 0; i < simds; ++i)
      square += sums[i];
    inv = rsqrt(square / float(D) + as_type<float>(p[2]));
  }
  if (tid >= half_d)
    return;
  float a = float(in[tid]), b = float(in[tid + half_d]);
  if (p[3]) {
    a = float(B(a * inv * float(w[tid])));
    b = float(B(b * inv * float(w[tid + half_d])));
  }
  float angle = float(p[4] + g.y) * frequencies[tid], scale = as_type<float>(p[5]);
  float s = sin(angle) * scale, c = cos(angle) * scale;
  out[tid] = B(a * c - b * s);
  out[tid + half_d] = B(a * s + b * c);
}

kernel void decoder_heads(device const B *x, device const B *w, device const float *frequencies,
                          device B *y, DECODER_P, DECODER_GROUP, DECODER_TID,
                          uint simds [[simdgroups_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sums[8];
  ulong offset = (ulong(g.y) * p[1] + g.x) * p[0];
  rotate_head(x + offset, w, frequencies, y + offset, p, g, tid, simds, sg, sums);
}

// The graph bounds start + rows by cache capacity. No intermediate rotated
// key buffer or separate cache append dispatch is needed.
kernel void decoder_kv_heads(device const B *k, device const B *w, device const float *frequencies,
                             device const B *v, device B *kc, device B *vc, DECODER_P,
                             DECODER_GROUP, DECODER_TID, uint simds [[simdgroups_per_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sums[8];
  ulong src = (ulong(g.y) * p[1] + g.x) * p[0];
  ulong dst = src + ulong(p[4]) * p[1] * p[0];
  vc[dst + tid] = v[src + tid];
  rotate_head(k + src, w, frequencies, kc + dst, p, g, tid, simds, sg, sums);
}

// x += update, then normed = RMSNorm(x) with weight next.
// p: H, eps. Grid (1, rows, 1), width 256.
kernel void decoder_residual_norm(device B *x, device const B *update, device const B *next,
                                  device B *normed, DECODER_P, DECODER_GROUP, DECODER_TID,
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sums[8];
  uint H = p[0];
  ulong row = ulong(g.y) * H;
  float square = 0.0f;
  for (uint c = tid; c < H; c += 256u) {
    B v = B(float(x[row + c]) + float(update[row + c]));
    x[row + c] = v;
    square = fma(float(v), float(v), square);
  }
  sums[sg] = simd_sum(square);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  square = 0.0f;
  for (uint i = 0; i < 8u; ++i)
    square += sums[i];
  float inv = rsqrt(square / float(H) + as_type<float>(p[1]));
  for (uint c = tid; c < H; c += 256u)
    normed[row + c] = B(float(x[row + c]) * inv * float(next[c]));
}
