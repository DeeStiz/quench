// LFM3 gated short convolution. Attention, norms, projections and the head
// use the shared q35_* and mg15_* kernels (src/lfm3_graph.c).
#include <metal_stdlib>
using namespace metal;

typedef bfloat B;

#define LFM3_P constant uint *p [[buffer(15)]]
#define LFM3_GROUP uint3 g [[threadgroup_position_in_grid]]
#define LFM3_TID uint tid [[thread_index_in_threadgroup]]

// x holds [rows, 3H]: input gate, output gate, value. The convolution runs
// over u = gate * value; ring keeps u of the last `slots` positions, so
// dropping rejected rows only moves the position back.
static inline float lfm3_u(device const B *x, uint H, uint row, uint c) {
  ulong at = ulong(row) * 3u * H + c;
  return float(B(float(x[at]) * float(x[at + 2u * H])));
}

// y[r, c] = out_gate[r, c] * sum_k w[c, k] * u[pos0 + r - (K - 1 - k), c],
// with u zero before position 0.
// p: H, pos0, slots, K. Grid (ceil(H / 256), rows, 1), width 256.
kernel void lfm3_conv(device const B *x, device const B *ring, device const B *w,
                      device B *y, LFM3_P, LFM3_GROUP, LFM3_TID) {
  uint H = p[0], slots = p[2], K = p[3], c = g.x * 256u + tid, r = g.y;
  if (c >= H)
    return;
  uint pos = p[1] + r;
  float sum = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint age = K - 1u - k;
    if (age > pos)
      continue;
    float u = age <= r ? lfm3_u(x, H, r - age, c)
                       : float(ring[ulong((pos - age) % slots) * H + c]);
    sum = fma(u, float(w[c * K + k]), sum);
  }
  y[ulong(r) * H + c] = B(float(x[ulong(r) * 3u * H + H + c]) * float(B(sum)));
}

// Store u of rows first + g.y. p: H, pos0, slots, first.
// Grid (ceil(H / 256), min(rows, slots), 1), width 256.
kernel void lfm3_conv_keep(device const B *x, device B *ring, LFM3_P, LFM3_GROUP,
                           LFM3_TID) {
  uint H = p[0], c = g.x * 256u + tid, r = p[3] + g.y;
  if (c < H)
    ring[ulong((p[1] + r) % p[2]) * H + c] = B(lfm3_u(x, H, r, c));
}

#define LFM3_NORM_LANES 256u
static inline float lfm3_sum(float v, threadgroup float *part, uint sg, uint lane) {
  v = simd_sum(v);
  if (lane == 0)
    part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < LFM3_NORM_LANES / 32u; ++i)
    total += part[i];
  return total;
}

// x += rmsnorm(update, post), then normed = rmsnorm(x, next): the values of
// q35_rmsnorm and q35_add_rmsnorm in one dispatch. mg15_residual_norm is the
// same step for weights stored as offsets from one.
// p: H, eps_bits. Grid (1, rows, 1), width 256.
kernel void lfm3_residual_norm(device B *x, device const B *update, device const B *post,
                               device const B *next, device B *normed, LFM3_P, LFM3_GROUP,
                               LFM3_TID, uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  // One buffer a sum: groups may still read the first when others write the second.
  threadgroup float first[LFM3_NORM_LANES / 32u], second[LFM3_NORM_LANES / 32u];
  uint H = p[0];
  float eps = as_type<float>(p[1]), square = 0.0f;
  ulong row = ulong(g.y) * H;
  for (uint c = tid; c < H; c += LFM3_NORM_LANES) {
    float v = float(update[row + c]);
    square = fma(v, v, square);
  }
  float inv = rsqrt(lfm3_sum(square, first, sg, lane) / float(H) + eps);
  square = 0.0f;
  for (uint c = tid; c < H; c += LFM3_NORM_LANES) {
    B delta = B(float(post[c]) * float(B(float(update[row + c]) * inv)));
    B v = B(float(x[row + c]) + float(delta));
    x[row + c] = v;
    square = fma(float(v), float(v), square);
  }
  inv = rsqrt(lfm3_sum(square, second, sg, lane) / float(H) + eps);
  for (uint c = tid; c < H; c += LFM3_NORM_LANES)
    normed[row + c] = B(float(next[c]) * float(B(float(x[row + c]) * inv)));
}
