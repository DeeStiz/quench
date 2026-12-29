// Gemma 4 decode kernels (prefix gemma_step_, src/gemma4_step.c): one row at a
// time, or a copied-draft verify block of up to eight rows. Prefill chunks and
// MoE files use src/gemma4.metal.
//
// Gemma normalizes the output of each block before adding it to the residual,
// so a block ends in norm, residual add and the next block's norm. One kernel
// does all three (gemma_step_join). The projection before it leaves the sums of
// squares of its output (gemma_step_out), and the projections after it apply the
// reciprocal RMS of the new residual themselves (q35_step_project in
// src/step_ops.metal, gemma_step_geglu).
//
// The products and their rounding are in step_products.h. The _rows variants
// perform the one-row kernels' operations in the same order, so a verified row
// has the bits of the one-row step it stands for.
#include "step_products.h"

// GELU with the tanh approximation. The argument is bounded because a large
// negative one overflows inside tanh.
struct gemma_step_gelu {
  static float apply(float x) {
    float z = 0.7978845608f * x * (1.0f + 0.044715f * x * x);
    return 0.5f * x * (1.0f + precise::tanh(clamp(z, -10.0f, 10.0f)));
  }
};

// ---- Projection whose output a norm reads -------------------------------------
// y[r, n] = bf16(x[r, :] . W[n, :]) and the sums of squares of every 16
// channels of y. p: K, N, rows, group. Grid (N / 16, 1, 1).
template <uint BITS, uint ROWS, uint COLS>
static inline void gemma_out(device const B *x, device const uint *w,
                             device const B *scales, device const B *biases,
                             device B *y, device float *squares,
                             constant uint *p, uint g, uint sg, uint sgs,
                             uint lane,
                             threadgroup float (&part)[ROWS][STEP_SPAN]) {
  uint K = p[0], N = p[1], rows = ROWS == 1u ? 1u : p[2];
  uint first = sg * COLS;
  step_column c[COLS];
#pragma clang loop unroll(full)
  for (uint n = 0; n < COLS; ++n)
    c[n] = step_column_at<BITS>(w, scales, biases, g * STEP_SPAN + first + n, K);
  float sum[ROWS][COLS];
  step_dots<BITS, ROWS, COLS>(x, c, K, p[3], rows, lane, sum);
#pragma clang loop unroll(full)
  for (uint r = 0; r < ROWS; ++r)
#pragma clang loop unroll(full)
    for (uint n = 0; n < COLS; ++n) {
      float v = simd_sum(sum[r][n]);
      if (lane == n)
        part[r][first + n] = v;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < rows; r += sgs) {
    float q = 0.0f;
    if (lane < STEP_SPAN) {
      B v = B(part[r][lane]);
      y[ulong(r) * N + g * STEP_SPAN + lane] = v;
      q = float(v) * float(v);
    }
    q = simd_sum(q);
    if (!lane)
      squares[r * (N / STEP_SPAN) + g] = q;
  }
}

// ---- Norm, residual add, next norm ----------------------------------------------
// h = bf16((h + u * post / rms(u)) * scale), then for the norm that follows
// scaled = bf16(h * next) and squares. `scale` is the layer's output scale,
// which only the second join of a layer applies.
// p: H, eps_bits, apply scale. Grid (H / 32, rows, 1), width 32.
kernel void gemma_step_join(device const B *u, device const float *u_squares,
                            device const B *post, device const B *scale,
                            device const B *next, device B *h,
                            device B *scaled, device float *squares, STEP_P,
                            uint3 g [[threadgroup_position_in_grid]],
                            STEP_LANE) {
  uint H = p[0], n = g.x * 32u + lane;
  ulong at = ulong(g.y) * H + n;
  float inv = step_inverse(u_squares, g.y, H, as_type<float>(p[1]), lane);
  float v = float(h[at]) + float(u[at]) * inv * float(post[n]);
  if (p[2])
    v *= float(scale[0]);
  v = float(B(v));
  h[at] = B(v);
  scaled[at] = B(v * float(next[n]));
  float2 q = lane < STEP_SPAN ? float2(v * v, 0.0f) : float2(0.0f, v * v);
  q = simd_sum(q);
  if (!lane)
    *(device float2 *)(squares + g.y * (H / STEP_SPAN) + g.x * 2u) = q;
}

// ---- Attention: query and key norms, rotary embedding, cache append ---------------
// Threadgroup i of a row: query head i < heads, then the row's key heads and
// value heads, D channels each. A thread holds channels c and c + D / 2, which
// the rotary embedding turns together. Queries and keys take RMSNorm with a
// weight, values without. Local heads (D = 256) rotate every pair by
// position * 10000^(-2c / D), full heads (D = 512) their first 64 pairs by
// position * 1000000^(-2c / D). Full layers project keys and values together,
// so k and v are then the same buffer.
// Caches [slots, kv_heads, D] wrap after `slots` positions.
// p: heads, kv_heads, D, pos0, slots, rotated pairs, log2_theta_bits, eps_bits.
// Grid (heads + 2 * kv_heads, rows, 1), width D / 2.
kernel void gemma_step_heads(device const B *q, device const B *k,
                             device const B *v, device const B *q_norm,
                             device const B *k_norm, device B *q_out,
                             device B *k_cache, device B *v_cache, STEP_P,
                             uint3 g [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], STEP_SG,
                             uint sgs [[simdgroups_per_threadgroup]],
                             STEP_LANE) {
  threadgroup float part[8];
  uint heads = p[0], kvh = p[1], D = p[2], row = g.y, pos = p[3] + row;
  bool query = g.x < heads, value = g.x >= heads + kvh;
  uint head = query ? g.x : (g.x - heads) % kvh, other = tid + D / 2u;
  device const B *in = query ? q + (ulong(row) * heads + head) * D
                             : (value ? v : k) + (ulong(row) * kvh + head) * D;
  float2 x = float2(float(in[tid]), float(in[other]));
  float s = simd_sum(dot(x, x));
  if (!lane)
    part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  s = 0.0f;
  for (uint i = 0; i < sgs; ++i)
    s += part[i];
  x *= rsqrt(s / float(D) + as_type<float>(p[7]));
  device B *out = query ? q_out + (ulong(row) * heads + head) * D
                        : (value ? v_cache : k_cache) +
                              (ulong(pos % p[4]) * kvh + head) * D;
  if (!value) {
    device const B *w = query ? q_norm : k_norm;
    x *= float2(float(w[tid]), float(w[other]));
    if (tid < p[5]) {
      float angle = float(pos) *
                    exp2(-(2.0f * float(tid) / float(D)) * as_type<float>(p[6]));
      float c = cos(angle), n = sin(angle);
      x = float2(x.x * c - x.y * n, x.x * n + x.y * c);
    }
  }
  out[tid] = B(x.x);
  out[other] = B(x.y);
}

// The queries alone, for a layer that reads an earlier layer's cache: the
// operations of gemma_step_heads.
// p: heads, D, pos0, rotated pairs, log2_theta_bits, eps_bits.
// Grid (heads, rows, 1), width D / 2.
kernel void gemma_step_query(device const B *q, device const B *q_norm,
                             device B *q_out, STEP_P,
                             uint3 g [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], STEP_SG,
                             uint sgs [[simdgroups_per_threadgroup]],
                             STEP_LANE) {
  threadgroup float part[8];
  uint D = p[1], other = tid + D / 2u;
  ulong at = (ulong(g.y) * p[0] + g.x) * D;
  float2 x = float2(float(q[at + tid]), float(q[at + other]));
  float s = simd_sum(dot(x, x));
  if (!lane)
    part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  s = 0.0f;
  for (uint i = 0; i < sgs; ++i)
    s += part[i];
  x *= rsqrt(s / float(D) + as_type<float>(p[5]));
  x *= float2(float(q_norm[tid]), float(q_norm[other]));
  if (tid < p[3]) {
    float angle = float(p[2] + g.y) *
                  exp2(-(2.0f * float(tid) / float(D)) * as_type<float>(p[4]));
    float c = cos(angle), n = sin(angle);
    x = float2(x.x * c - x.y * n, x.x * n + x.y * c);
  }
  q_out[at + tid] = B(x.x);
  q_out[at + other] = B(x.y);
}

#define STEP_WEIGHTS                                                           \
  device const uint *w, device const B *scales, device const B *biases
#define GEMMA_OUT(NAME, BITS, ROWS, COLS)                                      \
  kernel void gemma_step_out_##NAME(                                           \
      device const B *x, STEP_WEIGHTS, device B *y, device float *squares,     \
      STEP_P, uint g [[threadgroup_position_in_grid]], STEP_SG,                \
      uint sgs [[simdgroups_per_threadgroup]], STEP_LANE) {                    \
    threadgroup float part[ROWS][STEP_SPAN];                                   \
    gemma_out<BITS, ROWS, COLS>(x, w, scales, biases, y, squares, p, g, sg,    \
                                sgs, lane, part);                              \
  }
#define GEMMA_GEGLU(NAME, BITS, ROWS, OUT)                                     \
  kernel void gemma_step_geglu_##NAME(                                         \
      device const B *x, device const float *squares, STEP_WEIGHTS,            \
      device const uint *uw, device const B *us, device const B *ub,           \
      device B *y, STEP_P, uint g [[threadgroup_position_in_grid]], STEP_SG,   \
      uint sgs [[simdgroups_per_threadgroup]], STEP_LANE) {                    \
    step_glu<gemma_step_gelu, BITS, ROWS, OUT>(x, squares, w, scales, biases,  \
                                               uw, us, ub, y, p, g * sgs + sg, \
                                               lane);                          \
  }
// Prepare both router_norm and pre_ff2 norm for Gemma 4 MoE from s->x and
// s->squares in one pass (no extra reduction barrier).
// p: H, inv_sqrt_H_bits, eps_bits. Grid (H / 32, rows, 1), width 32.
kernel void gemma_step_moe_prep(device const B *x, device const float *squares,
                                device const B *router_scale,
                                device const B *pre_ff2, device B *r_in,
                                device B *h2_in, STEP_P,
                                uint3 g [[threadgroup_position_in_grid]],
                                STEP_LANE) {
  uint H = p[0], n = g.x * 32u + lane;
  ulong at = ulong(g.y) * H + n;
  float inv = step_inverse(squares, g.y, H, as_type<float>(p[2]), lane);
  float v = float(x[at]);
  float rs = float(B(float(router_scale[n]) * as_type<float>(p[1])));
  r_in[at] = B(v * inv * rs);
  h2_in[at] = B(v * inv * float(pre_ff2[n]));
}

// Fuse Gemma 4 MoE post_ff1(h1) + post_ff2(h2) -> post_ff norm -> residual add
// + layer_scalar -> next layer scaled & squares in one threadgroup per row.
// p: H (<= 4096, % 32 == 0), eps_bits. Grid (1, rows, 1), width 256.
kernel void gemma_step_join_moe(device const B *h1, device const float *h1_sq,
                                device const B *h2, device const B *post_ff1,
                                device const B *post_ff2,
                                device const B *post_ff,
                                device const B *scalar, device const B *next,
                                device B *x, device B *scaled,
                                device float *squares, STEP_P,
                                uint3 g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                STEP_SG, STEP_LANE) {
  threadgroup float sm[8];
  uint H = p[0], row = g.y;
  float eps = as_type<float>(p[1]);
  ulong base = ulong(row) * H;
  float inv1 = step_inverse(h1_sq, row, H, eps, lane);

  float sq2 = 0.0f;
  for (uint c = tid; c < H; c += 256u) {
    float v = float(h2[base + c]);
    sq2 = fma(v, v, sq2);
  }
  sq2 = simd_sum(sq2);
  if (!lane)
    sm[sg] = sq2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot2 = 0.0f;
  for (uint i = 0; i < 8u; ++i)
    tot2 += sm[i];
  float inv2 = rsqrt(tot2 / float(H) + eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float comb[16];
  float sqc = 0.0f;
  uint j = 0;
  for (uint c = tid; c < H; c += 256u, ++j) {
    float u1 = float(B(float(h1[base + c]) * inv1 * float(post_ff1[c])));
    float u2 = float(B(float(h2[base + c]) * inv2 * float(post_ff2[c])));
    float s = float(B(u1 + u2));
    comb[j] = s;
    sqc = fma(s, s, sqc);
  }
  sqc = simd_sum(sqc);
  if (!lane)
    sm[sg] = sqc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float totc = 0.0f;
  for (uint i = 0; i < 8u; ++i)
    totc += sm[i];
  float invc = rsqrt(totc / float(H) + eps);

  float sc = float(scalar[0]);
  uint spans = H / STEP_SPAN;
  j = 0;
  for (uint blk = 0; blk < H; blk += 256u, ++j) {
    uint c = blk + tid;
    float v = 0.0f;
    if (c < H) {
      float upd = float(B(comb[j] * invc * float(post_ff[c])));
      v = float(B(float(B(float(x[base + c]) + upd)) * sc));
      x[base + c] = B(v);
      scaled[base + c] = B(v * float(next[c]));
    }
    float2 q = lane < STEP_SPAN ? float2(v * v, 0.0f) : float2(0.0f, v * v);
    q = simd_sum(q);
    uint sp = (blk >> 4) + sg * 2u;
    if (!lane && sp < spans) {
      squares[row * spans + sp] = q.x;
      if (sp + 1u < spans)
        squares[row * spans + sp + 1u] = q.y;
    }
  }
}

#define GEMMA_VERIFY(NAME, BITS, ROWS)                                         \
  GEMMA_OUT(NAME, BITS, ROWS, 4)                                               \
  GEMMA_GEGLU(NAME, BITS, ROWS, 2)
#define GEMMA_FORMAT(NAME, BITS)                                               \
  GEMMA_OUT(NAME, BITS, 1, 2)                                                  \
  GEMMA_GEGLU(NAME, BITS, 1, 1)                                                \
  GEMMA_VERIFY(NAME##_rows, BITS, STEP_ROWS)
GEMMA_VERIFY(q4_rows2, 4, 2)
GEMMA_VERIFY(q4_rows4, 4, 4)
GEMMA_FORMAT(q3, 3)
GEMMA_FORMAT(q4, 4)
GEMMA_FORMAT(q5, 5)
GEMMA_FORMAT(q6, 6)
GEMMA_FORMAT(q8, 8)
