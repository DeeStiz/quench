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
  if (p[3] == 2u) {
    // LastKV applies the learned head weights after rotary embedding.
    uint i = tid % 64;
    float angle = float(p[4] + g.y) * frequencies[i];
    B a = x[offset + tid], b = x[offset + (tid ^ 64u)];
    B v = B(B(float(a) * float(B(cos(angle)))) +
            B(float(b) * float(B(sin(angle))) * (tid < 64 ? -1.0f : 1.0f)));
    float sum = simd_sum(float(v) * float(v));
    if (tid % 32 == 0)
      sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sq = sums[0] + sums[1] + sums[2] + sums[3];
    y[offset + tid] = B(float(B(float(v) * rsqrt(sq / 128 + as_type<float>(p[2])))) * float(w[tid]));
    return;
  }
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

// One lane per rotary pair of a 64-wide head. The projection bias and
// YaRN input scaling each round to BF16 before RoPE. V takes only its bias.
// p: first position, query heads (0 for cache only), KV heads, YaRN scale.
kernel void decoder_biased_heads(device const B *q, device const B *k, device const B *v,
                                 device const B *qb, device const B *kb, device const B *vb,
                                 device const float *frequencies, device B *qr, device B *kc,
                                 device B *vc, DECODER_P, DECODER_GROUP, DECODER_TID) {
  bool key = g.x >= p[1];
  uint head = key ? g.x - p[1] : g.x, heads = key ? p[2] : p[1];
  uint col = head * 64u + tid;
  ulong src = ulong(g.y) * heads * 64u + col;
  ulong dst = key ? src + ulong(p[0]) * heads * 64u : src;
  if (key) {
    vc[dst] = B(float(v[src]) + float(vb[col]));
    vc[dst + 32] = B(float(v[src + 32]) + float(vb[col + 32]));
  }
  device const B *x = key ? k : q, *bias = key ? kb : qb;
  device B *out = key ? kc : qr;
  float scale = as_type<float>(p[3]);
  float a = float(B(float(B(float(x[src]) + float(bias[col]))) * scale));
  float b = float(B(float(B(float(x[src + 32]) + float(bias[col + 32]))) * scale));
  float angle = float(p[0] + g.y) * frequencies[tid];
  float s = sin(angle), c = cos(angle);
  out[dst] = B(a * c - b * s);
  out[dst + 32] = B(a * s + b * c);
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

// Absolute rows [0, base-1024) use deep history. Blend just the preceding
// chunk. Current rows always use their own layer, even during decode.
kernel void decoder_lastkv(device const B *dk, device const B *dv, device const B *rk,
                           device const B *rv, device const B *alpha, device const B *scale,
                           device B *k, device B *v, DECODER_P, DECODER_GROUP, DECODER_TID) {
  uint col = g.x * 256 + tid, head = col / 128;
  uint dst = g.y * 1024 + col, slot = dst % (2048 * 1024);
  if (g.y >= p[0]) {
    k[dst] = rk[slot];
    v[dst] = rv[slot];
    return;
  }
  B scaled = B(float(dv[dst]) * float(scale[head]));
  if (g.y + 1024 < p[0]) {
    k[dst] = dk[dst];
    v[dst] = scaled;
    return;
  }
  float a = float(B(1.0f / (1.0f + exp(-float(alpha[head])))));
  float b = float(B(1.0f - a));
  k[dst] = B(B(a * float(dk[dst])) + B(b * float(rk[slot])));
  v[dst] = B(B(a * float(scaled)) + B(b * float(rv[slot])));
}
