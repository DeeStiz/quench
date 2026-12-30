// Layer kernels for any adapter (prefix q35_, from Qwen3.5), parameterized by head
// counts and dimensions: BF16 embedding gather and row-range linear, offset /
// plain RMSNorm over strided head vectors, residual add + RMSNorm, partial
// RoPE, KV-cache append, gated GQA attention (causal or bidirectional), output
// gate, SiLU-GLU, the GatedDeltaNet mixer (causal depthwise conv + SiLU, L2
// q/k normalization, gates, F32 recurrence, gated RMSNorm), the ACE loop
// boundary (orthogonal injection in F32) and a restricted argmax.
//
// Rounding follows mlx_lm/models/qwen3_5.py and qwen3_next.py on BF16
// activations: where MLX materializes a BF16 array the kernel rounds to BF16.
// Dense BF16 projections reuse quant_bf16_linear_small
// (src/quant_decode.metal) or q35_linear_range below, which has the same
// inner loop. Each kernel computes every row independently with a fixed
// reduction order, so a prefill chunk gives the same bits as row-at-a-time.
//
// Weights are read with scalar (2-byte) loads unless noted; q35_linear_range
// needs 8-byte aligned weight rows (the adapter copies any tensor that is
// not). Parameters are eight words at buffer(15).
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;
#include "nvfp4.h"
#include "kv_q8.h"
#include "image_positions.h"

typedef bfloat B;
typedef vec<B, 4> B4;

#define Q35_P constant uint *p [[buffer(15)]]
#define Q35_GROUP uint3 g [[threadgroup_position_in_grid]]
#define Q35_TID uint tid [[thread_index_in_threadgroup]]
#define Q35_SG uint sg [[simdgroup_index_in_threadgroup]]
#define Q35_LANE uint lane [[thread_index_in_simdgroup]]

static inline float q35_bf(float x) { return float(B(x)); }

static inline float q35_sigmoid(float x) {
  return x >= 0.0f ? 1.0f / (1.0f + exp(-x)) : exp(x) / (1.0f + exp(x));
}

// MSL has no log1p: softplus = max(x, 0) + log(1 + exp(-|x|)).
static inline float q35_softplus(float x) {
  return max(x, 0.0f) + log(1.0f + exp(-fabs(x)));
}

// Sum over a threadgroup of `groups` simdgroups (at most 32).
static inline float q35_tg_sum(float v, threadgroup float *sm, uint sg,
                               uint lane, uint groups) {
  v = simd_sum(v);
  if (!lane)
    sm[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint s = 0; s < groups; ++s)
    t += sm[s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// ---- Embedding --------------------------------------------------------------
// out[r, :] = table[ids[r], :]. p: H. Grid ((H + 255) / 256, rows, 1), width 256.
kernel void q35_embed(device const uint *ids, device const B *table,
                      device B *out, Q35_P, Q35_GROUP, Q35_TID) {
  uint H = p[0], c = g.x * 256u + tid;
  if (c < H && ids[g.y] != 0xffffffffu)
    out[ulong(g.y) * H + c] = table[ulong(ids[g.y]) * H + c];
}

// ---- RMSNorm over strided vectors -------------------------------------------
// mx.fast.rms_norm: out = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))), with
// w = bf16(1 + weight) for offset norms (flags bit 0) and no weight (flags
// bit 1). Vector v = g.y is head v % heads of row v / heads:
//   in  = x   + row * in_row  + head * in_head
//   out = out + row * out_row + head * out_head
// p: n, eps_bits, flags, heads, in_row, in_head, out_row, out_head.
// Grid (1, rows * heads, 1), width 256.
kernel void q35_rmsnorm(device const B *x, device const B *w, device B *out,
                        Q35_P, Q35_GROUP, Q35_TID, Q35_SG, Q35_LANE) {
  uint n = p[0], flags = p[2], heads = p[3];
  float eps = as_type<float>(p[1]);
  uint row = g.y / heads, head = g.y % heads;
  device const B *xr = x + ulong(row) * p[4] + ulong(head) * p[5];
  device B *o = out + ulong(row) * p[6] + ulong(head) * p[7];
  float sq = 0.0f;
  for (uint c = tid; c < n; c += 256u) {
    float v = float(xr[c]);
    sq = fma(v, v, sq);
  }
  threadgroup float sm[8];
  float inv = rsqrt(q35_tg_sum(sq, sm, sg, lane, 8u) / float(n) + eps);
  for (uint c = tid; c < n; c += 256u) {
    float y = q35_bf(float(xr[c]) * inv);
    if (!(flags & 2u)) {
      float wc = float(w[c]);
      if (flags & 1u)
        wc = q35_bf(1.0f + wc);
      y = wc * y;
    }
    o[c] = B(y);
  }
}

// ---- Residual add, then RMSNorm ---------------------------------------------
// sum = bf16(x + r) (r2 too when flags bit 2); with flags bit 1 also
// normed = rmsnorm(sum, w) (offset weight with flags bit 0).
// p: H, eps_bits, flags. Grid (1, rows, 1), width 256.
kernel void q35_add_rmsnorm(device const B *x, device const B *r,
                            device const B *r2, device const B *w,
                            device B *sum, device B *normed, Q35_P, Q35_GROUP,
                            Q35_TID, Q35_SG, Q35_LANE) {
  uint H = p[0], flags = p[2];
  float eps = as_type<float>(p[1]);
  ulong base = ulong(g.y) * H;
  float sq = 0.0f;
  for (uint c = tid; c < H; c += 256u) {
    float v = q35_bf(float(x[base + c]) + float(r[base + c]));
    if (flags & 4u)
      v = q35_bf(v + float(r2[base + c]));
    sum[base + c] = B(v);
    sq = fma(v, v, sq);
  }
  if (!(flags & 2u))
    return;
  threadgroup float sm[8];
  float inv = rsqrt(q35_tg_sum(sq, sm, sg, lane, 8u) / float(H) + eps);
  for (uint c = tid; c < H; c += 256u) {
    float v = q35_bf(float(x[base + c]) + float(r[base + c]));
    if (flags & 4u)
      v = q35_bf(v + float(r2[base + c]));
    float wc = float(w[c]);
    if (flags & 1u)
      wc = q35_bf(1.0f + wc);
    normed[base + c] = B(wc * q35_bf(v * inv));
  }
}

// ---- Partial rotary embedding (in place) --------------------------------------
// mx.fast.rope(traditional=False) on the first `rot` channels of each head:
// x1 = x[i], x2 = x[i + rot/2], theta = pos * base^(-2i/rot);
// x1' = x1 cos - x2 sin, x2' = x1 sin + x2 cos. pos = pos0 + row.
// p: heads, head_stride, row_stride, rot, pos0, log2(base) bits, span, pairs.
// A nonzero span takes the frequencies and the pair distance of a head of
// that width, x2 = x[i + span/2] and theta = pos * base^(-2i/span), and still
// rotates only rot channels. pairs rotates adjacent channels, x1 = x[2i] and
// x2 = x[2i + 1]. Grid (heads, rows, 1), width rot / 2.
kernel void q35_rope(device B *x, Q35_P, Q35_GROUP, Q35_TID) {
  uint half_rot = p[3] / 2u;
  if (tid >= half_rot)
    return;
  device B *h = x + ulong(g.y) * p[2] + ulong(g.x) * p[1];
  float pos = float(p[4] + g.y);
  uint gap = p[6] ? p[6] / 2u : half_rot;
  float inv_freq = exp2(-(float(tid) / float(gap)) * as_type<float>(p[5]));
  if (p[7]) { // adjacent channels
    h += tid;
    gap = 1u;
  }
  float theta = pos * inv_freq;
  float c = cos(theta), s = sin(theta);
  float x1 = float(h[tid]), x2 = float(h[tid + gap]);
  h[tid] = B(x1 * c - x2 * s);
  h[tid + gap] = B(x1 * s + x2 * c);
}

// The image connector validates 64 rotary dimensions and [11,11,10] interleaving.
kernel void q35_mrope(device B *x, device const uint *positions,
                      Q35_P, Q35_GROUP, Q35_TID) {
  device B *h = x + ulong(g.y) * p[1] + ulong(g.x) * p[0];
  float pos = float(qv_axis(positions[g.y], tid % 3));
  float angle = pos * exp2(-(float(tid) / 32.f) * as_type<float>(p[2]));
  float c = cos(angle), s = sin(angle), a = float(h[tid]), b = float(h[tid+32]);
  h[tid] = B(a*c - b*s);
  h[tid+32] = B(a*s + b*c);
}

// ---- KV cache append --------------------------------------------------------
// k, v: [rows, kv_heads, D] -> caches [kv_heads, cap, D] at positions
// start + row. p: start, cap, kv_heads, D. Grid (2 * kv_heads, rows, 1),
// width 256.
kernel void q35_kv_append(device const B *k, device const B *v,
                          device B *k_cache, device B *v_cache, Q35_P,
                          Q35_GROUP, Q35_TID) {
  uint start = p[0], cap = p[1], kvh = p[2], D = p[3];
  uint head = g.x % kvh;
  device const B *src = (g.x < kvh ? k : v) + (ulong(g.y) * kvh + head) * D;
  device B *dst = (g.x < kvh ? k_cache : v_cache) +
                  (ulong(head) * cap + start + g.y) * D;
  for (uint d = tid; d < D; d += 256u)
    dst[d] = src[d];
}

// ---- Gated GQA attention ----------------------------------------------------
// out[r, h, :] = softmax(q . K^T * scale) V for query head h over KV head
// h / (heads / kv_heads). Causal (kv_len 0): row r attends to keys
// [0, pos0 + r]; bidirectional: keys [0, kv_len). F32 scores and online
// softmax per simdgroup (keys strided by 8), merged across the threadgroup.
// q: [rows, heads, D]; caches [kv_heads, cap, D]; out [rows, heads, D].
// p: pos0, rows, cap, heads, kv_heads, D (<= 256, % 32 == 0), scale_bits,
// kv_len. Grid (heads, rows, 1), width 256.
// Most Qwen3.5 and NemoChonk layers use eight channels per lane.
// Keep the key order, online softmax and eight-way merge identical.
template <uint Width>
static inline void q35_attend_impl(
    device const B *q, device const B *k_cache, device const B *v_cache,
    device B *out, constant uint *p, uint3 g, uint tid, uint sg, uint lane,
    threadgroup float (&sm_m)[8], threadgroup float (&sm_l)[8],
    threadgroup float (&sm_acc)[8][256]) {
  uint pos0 = p[0], cap = p[2], heads = p[3], kvh = p[4];
  uint D = Width ? Width : p[5];
  float scale = as_type<float>(p[6]);
  uint head = g.x, row = g.y, kv = head / (heads / kvh);
  uint keys = p[7] ? p[7] : pos0 + row + 1u;
  uint per = D / 32u;
  float qv[8], acc[8];
  device const B *qr = q + (ulong(row) * heads + head) * D + lane * per;
  if (Width == 256u) {
    float4 q0 = float4(*(device const B4 *)(qr)) * scale;
    float4 q1 = float4(*(device const B4 *)(qr + 4u)) * scale;
    qv[0] = q0.x; qv[1] = q0.y; qv[2] = q0.z; qv[3] = q0.w;
    qv[4] = q1.x; qv[5] = q1.y; qv[6] = q1.z; qv[7] = q1.w;
#pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i)
      acc[i] = 0.0f;
  } else {
    for (uint i = 0; i < 8u; ++i) {
      qv[i] = i < per ? float(qr[i]) * scale : 0.0f;
      acc[i] = 0.0f;
    }
  }
  float m = -INFINITY, l = 0.0f;
  device const B *kb = k_cache + ulong(kv) * cap * D + lane * per;
  device const B *vb = v_cache + ulong(kv) * cap * D + lane * per;
  for (uint j = sg; j < keys; j += 8u) {
    device const B *kr = kb + ulong(j) * D;
    float s = 0.0f;
    if (Width == 256u) {
      float4 k0 = float4(*(device const B4 *)(kr));
      float4 k1 = float4(*(device const B4 *)(kr + 4u));
      s = fma(qv[0], k0.x, s);
      s = fma(qv[1], k0.y, s);
      s = fma(qv[2], k0.z, s);
      s = fma(qv[3], k0.w, s);
      s = fma(qv[4], k1.x, s);
      s = fma(qv[5], k1.y, s);
      s = fma(qv[6], k1.z, s);
      s = fma(qv[7], k1.w, s);
    } else {
      for (uint i = 0; i < per; ++i)
        s = fma(qv[i], float(kr[i]), s);
    }
    s = simd_sum(s);
    float nm = max(m, s);
    float f = exp(m - nm), e = exp(s - nm);
    l = l * f + e;
    device const B *vr = vb + ulong(j) * D;
    if (Width == 256u) {
      float4 v0 = float4(*(device const B4 *)(vr));
      float4 v1 = float4(*(device const B4 *)(vr + 4u));
      acc[0] = acc[0] * f + e * v0.x;
      acc[1] = acc[1] * f + e * v0.y;
      acc[2] = acc[2] * f + e * v0.z;
      acc[3] = acc[3] * f + e * v0.w;
      acc[4] = acc[4] * f + e * v1.x;
      acc[5] = acc[5] * f + e * v1.y;
      acc[6] = acc[6] * f + e * v1.z;
      acc[7] = acc[7] * f + e * v1.w;
    } else {
      for (uint i = 0; i < per; ++i)
        acc[i] = acc[i] * f + e * float(vr[i]);
    }
    m = nm;
  }
  if (!lane) {
    sm_m[sg] = m;
    sm_l[sg] = l;
  }
  for (uint i = 0; i < per; ++i)
    sm_acc[sg][lane * per + i] = acc[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float M = -INFINITY;
  for (uint s = 0; s < 8u; ++s)
    M = max(M, sm_m[s]);
  float L = 0.0f;
  for (uint s = 0; s < 8u; ++s)
    L += sm_m[s] == -INFINITY ? 0.0f : sm_l[s] * exp(sm_m[s] - M);
  for (uint d = tid; d < D; d += 256u) {
    float o = 0.0f;
    for (uint s = 0; s < 8u; ++s)
      o += sm_m[s] == -INFINITY ? 0.0f : sm_acc[s][d] * exp(sm_m[s] - M);
    out[(ulong(row) * heads + head) * D + d] = B(o / L);
  }
}

kernel void q35_attention(device const B *q, device const B *k_cache,
                          device const B *v_cache, device B *out, Q35_P,
                          Q35_GROUP, Q35_TID, Q35_SG, Q35_LANE) {
  threadgroup float sm_m[8], sm_l[8];
  threadgroup float sm_acc[8][256];
  if (p[5] == 256u)
    q35_attend_impl<256>(q, k_cache, v_cache, out, p, g, tid, sg, lane,
                         sm_m, sm_l, sm_acc);
  else
    q35_attend_impl<0>(q, k_cache, v_cache, out, p, g, tid, sg, lane,
                       sm_m, sm_l, sm_acc);
}

// ---- NVFP4 KV cache (opt-in) ------------------------------------------------
// The QAT-native NVFP4 E2M1 row of src/nvfp4.h (group 16, FP16 scale amax / 6,
// D / 2 + D / 8 bytes): word w holds channels 8w..8w+7, low nibble first, and
// the scales follow the codes. Caches [kv_heads, cap, row bytes].
//
// q35_kv_append_q4: as q35_kv_append, quantizing each row (one thread per
// channel, D <= 256, D % 32 == 0). Grid (2 * kv_heads, rows, 1), width 256.
kernel void q35_kv_append_q4(device const B *k, device const B *v,
                             device uchar *k_cache, device uchar *v_cache,
                             Q35_P, Q35_GROUP, Q35_TID) {
  uint start = p[0], cap = p[1], kvh = p[2], D = p[3];
  uint head = g.x % kvh, rb = nvfp4_row_bytes(D);
  bool key = g.x < kvh;
  device const B *src = (key ? k : v) + (ulong(g.y) * kvh + head) * D;
  device uchar *dst = (key ? k_cache : v_cache) +
                      (ulong(head) * cap + start + g.y) * rb;
  float x = tid < D ? float(src[tid]) : 0.0f;
  float a = fabs(x);
  a = max(a, simd_shuffle_xor(a, 8));
  a = max(a, simd_shuffle_xor(a, 4));
  a = max(a, simd_shuffle_xor(a, 2));
  a = max(a, simd_shuffle_xor(a, 1));
  float inv = a > 0.0f ? 6.0f / a : 0.0f;
  uint code = nvfp4_encode(x, inv) << ((tid & 7u) * 4u);
  code |= simd_shuffle_xor(code, 1);
  code |= simd_shuffle_xor(code, 2);
  code |= simd_shuffle_xor(code, 4);
  if (tid < D && (tid & 7u) == 0u)
    *(device uint *)(dst + (tid >> 3) * 4u) = code;
  if (tid < D && (tid & 15u) == 0u)
    *(device half *)(dst + (D >> 1) + (tid >> 4) * 2u) =
        half(a > 0.0f ? a * (1.0f / 6.0f) : 0.0f);
}

// Symmetric Q8_0 (group-32, D + D/16 B/row) KV append for Qwen3.5 (D <= 256).
// Grid (2 * kv_heads, rows, 1), width 256.
kernel void q35_kv_append_q8(device const B *k, device const B *v,
                             device uchar *k_cache, device uchar *v_cache,
                             Q35_P, Q35_GROUP, Q35_TID) {
  uint start = p[0], cap = p[1], kvh = p[2], D = p[3];
  uint head = g.x % kvh, rb = kv_q8_row_bytes(D);
  bool key = g.x < kvh;
  device const B *src = (key ? k : v) + (ulong(g.y) * kvh + head) * D;
  device uchar *dst = (key ? k_cache : v_cache) +
                      (ulong(head) * cap + start + g.y) * rb;
  float x = tid < D ? float(src[tid]) : 0.0f;
  float a = simd_max(fabs(x));
  float sc = a > 0.0f ? a * (1.0f / 127.0f) : 0.0f;
  float inv = a > 0.0f ? 127.0f / a : 0.0f;
  if (tid < D)
    ((device int8_t *)dst)[tid] = kv_q8_encode(x, inv);
  if (tid < D && (tid & 31u) == 0u)
    *(device half *)(dst + D + (tid >> 5) * 2u) = half(sc);
}

// Mixed K8+V4 KV append for Qwen3.5: K in Q8_0, V in NVFP4.
// Grid (2 * kv_heads, rows, 1), width 256.
kernel void q35_kv_append_k8v4(device const B *k, device const B *v,
                               device uchar *k_cache, device uchar *v_cache,
                               Q35_P, Q35_GROUP, Q35_TID) {
  uint start = p[0], cap = p[1], kvh = p[2], D = p[3];
  uint head = g.x % kvh;
  bool key = g.x < kvh;
  device const B *src = (key ? k : v) + (ulong(g.y) * kvh + head) * D;
  float x = tid < D ? float(src[tid]) : 0.0f;
  if (key) {
    uint rb = kv_q8_row_bytes(D);
    device uchar *dst = k_cache + (ulong(head) * cap + start + g.y) * rb;
    float a = simd_max(fabs(x));
    float sc = a > 0.0f ? a * (1.0f / 127.0f) : 0.0f;
    float inv = a > 0.0f ? 127.0f / a : 0.0f;
    if (tid < D)
      ((device int8_t *)dst)[tid] = kv_q8_encode(x, inv);
    if (tid < D && (tid & 31u) == 0u)
      *(device half *)(dst + D + (tid >> 5) * 2u) = half(sc);
  } else {
    uint rb = nvfp4_row_bytes(D);
    device uchar *dst = v_cache + (ulong(head) * cap + start + g.y) * rb;
    float a = fabs(x);
    a = max(a, simd_shuffle_xor(a, 8));
    a = max(a, simd_shuffle_xor(a, 4));
    a = max(a, simd_shuffle_xor(a, 2));
    a = max(a, simd_shuffle_xor(a, 1));
    float inv = a > 0.0f ? 6.0f / a : 0.0f;
    uint code = nvfp4_encode(x, inv) << ((tid & 7u) * 4u);
    code |= simd_shuffle_xor(code, 1);
    code |= simd_shuffle_xor(code, 2);
    code |= simd_shuffle_xor(code, 4);
    if (tid < D && (tid & 7u) == 0u)
      *(device uint *)(dst + (tid >> 3) * 4u) = code;
    if (tid < D && (tid & 15u) == 0u)
      *(device half *)(dst + (D >> 1) + (tid >> 4) * 2u) =
          half(a > 0.0f ? a * (1.0f / 6.0f) : 0.0f);
  }
}

// Eight channels 8w..8w+7 of an NVFP4 row, decoded exactly in F32 (the FP4
// value times the FP16 scale).
static inline void q35_nvfp4_load8(device const uchar *row, uint w, uint D,
                                   thread float (&x)[8]) {
  uint word = *(device const uint *)(row + w * 4u);
  float s = float(*(device const half *)(row + (D >> 1) + (w >> 1) * 2u));
  for (uint i = 0; i < 4u; ++i) {
    half2 pair = NVFP4_PAIR[(word >> (8u * i)) & 255u];
    x[2u * i] = float(pair.x) * s;
    x[2u * i + 1u] = float(pair.y) * s;
  }
}

static inline void q35_q8_load8(device const uchar *row, uint w, uint D,
                                thread float (&x)[8]) {
  float4 lo, hi;
  kv_q8_decode8_f32(row, w, D, lo, hi);
  x[0] = lo.x; x[1] = lo.y; x[2] = lo.z; x[3] = lo.w;
  x[4] = hi.x; x[5] = hi.y; x[6] = hi.z; x[7] = hi.w;
}

template <bool K_Q8, bool V_Q8>
inline void q35_attention_quant(device const B *q, device const uchar *k_cache,
                                device const uchar *v_cache, device B *out,
                                constant uint *p, uint3 g, uint tid, uint sg,
                                uint lane, threadgroup float (&sm_m)[8],
                                threadgroup float (&sm_l)[8],
                                threadgroup float (&sm_acc)[8][256]) {
  const uint D = 256u;
  constexpr uint krb = K_Q8 ? kv_q8_row_bytes(256u) : nvfp4_row_bytes(256u);
  constexpr uint vrb = V_Q8 ? kv_q8_row_bytes(256u) : nvfp4_row_bytes(256u);
  uint pos0 = p[0], cap = p[2], heads = p[3], kvh = p[4];
  float scale = as_type<float>(p[6]);
  uint head = g.x, row = g.y, kv = head / (heads / kvh);
  uint keys = pos0 + row + 1u;
  float qv[8], acc[8], kx[8], vx[8];
  device const B *qr = q + (ulong(row) * heads + head) * D + lane * 8u;
  for (uint i = 0; i < 8u; ++i) {
    qv[i] = float(qr[i]) * scale;
    acc[i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  device const uchar *kb = k_cache + ulong(kv) * cap * krb;
  device const uchar *vb = v_cache + ulong(kv) * cap * vrb;
  for (uint j = sg; j < keys; j += 8u) {
    if constexpr (K_Q8)
      q35_q8_load8(kb + ulong(j) * krb, lane, D, kx);
    else
      q35_nvfp4_load8(kb + ulong(j) * krb, lane, D, kx);
    float s = 0.0f;
    for (uint i = 0; i < 8u; ++i)
      s = fma(qv[i], kx[i], s);
    s = simd_sum(s);
    float nm = max(m, s);
    float f = exp(m - nm), e = exp(s - nm);
    l = l * f + e;
    if constexpr (V_Q8)
      q35_q8_load8(vb + ulong(j) * vrb, lane, D, vx);
    else
      q35_nvfp4_load8(vb + ulong(j) * vrb, lane, D, vx);
    for (uint i = 0; i < 8u; ++i)
      acc[i] = acc[i] * f + e * vx[i];
    m = nm;
  }
  if (!lane) {
    sm_m[sg] = m;
    sm_l[sg] = l;
  }
  for (uint i = 0; i < 8u; ++i)
    sm_acc[sg][lane * 8u + i] = acc[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float M = -INFINITY;
  for (uint s = 0; s < 8u; ++s)
    M = max(M, sm_m[s]);
  float L = 0.0f;
  for (uint s = 0; s < 8u; ++s)
    L += sm_m[s] == -INFINITY ? 0.0f : sm_l[s] * exp(sm_m[s] - M);
  float o = 0.0f;
  for (uint s = 0; s < 8u; ++s)
    o += sm_m[s] == -INFINITY ? 0.0f : sm_acc[s][tid] * exp(sm_m[s] - M);
  out[(ulong(row) * heads + head) * D + tid] = B(o / L);
}

// q35_attention_q4: q35_attention<256> over NVFP4 caches.
kernel void q35_attention_q4(device const B *q, device const uchar *k_cache,
                             device const uchar *v_cache, device B *out, Q35_P,
                             Q35_GROUP, Q35_TID, Q35_SG, Q35_LANE) {
  threadgroup float sm_m[8], sm_l[8];
  threadgroup float sm_acc[8][256];
  q35_attention_quant<false, false>(q, k_cache, v_cache, out, p, g, tid, sg,
                                    lane, sm_m, sm_l, sm_acc);
}

kernel void q35_attention_q8(device const B *q, device const uchar *k_cache,
                             device const uchar *v_cache, device B *out, Q35_P,
                             Q35_GROUP, Q35_TID, Q35_SG, Q35_LANE) {
  threadgroup float sm_m[8], sm_l[8];
  threadgroup float sm_acc[8][256];
  q35_attention_quant<true, true>(q, k_cache, v_cache, out, p, g, tid, sg,
                                  lane, sm_m, sm_l, sm_acc);
}

kernel void q35_attention_k8v4(device const B *q, device const uchar *k_cache,
                               device const uchar *v_cache, device B *out,
                               Q35_P, Q35_GROUP, Q35_TID, Q35_SG, Q35_LANE) {
  threadgroup float sm_m[8], sm_l[8];
  threadgroup float sm_acc[8][256];
  q35_attention_quant<true, false>(q, k_cache, v_cache, out, p, g, tid, sg,
                                   lane, sm_m, sm_l, sm_acc);
}

// ---- Output gate --------------------------------------------------------------
// y[r, c] = bf16(a[r, c] * bf16(sigmoid(gate[r * g_row + (c / D) * g_head +
// g_off + c % D]))) for c < width. p: width, D, g_row, g_head, g_off, scalar.
// scalar drops the c % D: one gate value for each head.
// Grid ((width + 255) / 256, rows, 1), width 256.
kernel void q35_gate_mul(device const B *a, device const B *gate, device B *y,
                         Q35_P, Q35_GROUP, Q35_TID) {
  uint W = p[0], D = p[1], c = g.x * 256u + tid;
  if (c >= W)
    return;
  float gv = float(gate[ulong(g.y) * p[2] + (c / D) * p[3] + p[4] + (p[5] ? 0u : c % D)]);
  ulong i = ulong(g.y) * W + c;
  y[i] = B(float(a[i]) * q35_bf(q35_sigmoid(gv)));
}

// ---- SiLU-GLU -----------------------------------------------------------------
// mlx_lm swiglu on BF16: y = bf16(bf16(g * bf16(sigmoid(g))) * u).
// p: count. Grid ((count + 255) / 256, 1, 1), width 256.
kernel void q35_swiglu(device const B *gate, device const B *up, device B *y,
                       Q35_P, Q35_GROUP, Q35_TID) {
  uint i = g.x * 256u + tid;
  if (i >= p[0])
    return;
  float gv = float(gate[i]);
  y[i] = B(q35_bf(gv * q35_bf(q35_sigmoid(gv))) * float(up[i]));
}

// ---- GatedDeltaNet: causal depthwise conv + SiLU --------------------------------
// conv_input = concat(state [K - 1, C], x [rows, C]); y = silu(conv1d(.))
// with BF16 conv output and MLX's BF16 SiLU; the state keeps the last K - 1
// rows. Weight [C, K] (HF [C, 1, K] and mlx_lm [C, K, 1] share the bytes).
// p: rows, C, K (<= 8), x_row (row stride of x). Grid ((C + 255) / 256, 1, 1),
// width 256.
kernel void q35_conv_silu(device const B *x, device const B *w,
                          device B *state, device B *y, Q35_P, Q35_GROUP,
                          Q35_TID) {
  uint rows = p[0], C = p[1], K = p[2], xs = p[3];
  uint c = g.x * 256u + tid;
  if (c >= C)
    return;
  float win[8], wt[8];
  for (uint k = 0; k < 8u; ++k) {
    wt[k] = k < K ? float(w[ulong(c) * K + k]) : 0.0f;
    win[k] = k + 1u < K ? float(state[ulong(k) * C + c]) : 0.0f;
  }
  for (uint t = 0; t < rows; ++t) {
    win[K - 1u] = float(x[ulong(t) * xs + c]);
    float s = 0.0f;
    for (uint k = 0; k < K; ++k)
      s = fma(wt[k], win[k], s);
    s = q35_bf(s);
    y[ulong(t) * C + c] = B(s * q35_bf(q35_sigmoid(s)));
    for (uint k = 0; k + 1u < K; ++k)
      win[k] = win[k + 1u];
  }
  for (uint k = 0; k + 1u < K; ++k)
    state[ulong(k) * C + c] = B(win[k]);
}

// Four taps, contiguous rows. Tile zero alone reads and replaces the state.
// Every other tile gets its three preceding rows from the immutable input.
// p: rows, C. Grid ((C + 255) / 256, (rows + 31) / 32, 1), width 256.
kernel void q35_conv_silu_prefill4(device const B *x, device const B *w,
                                   device B *state, device B *y, Q35_P,
                                   Q35_GROUP, Q35_TID) {
  uint rows = p[0], C = p[1], c = g.x * 256u + tid, first = g.y * 32u;
  if (c >= C)
    return;
  device const B *before = first ? x + ulong(first - 3u) * C : state;
  float a = float(before[c]), b = float(before[C + c]), d = float(before[2u * C + c]);
  device const B *wc = w + ulong(c) * 4u;
  float4 wt = float4(wc[0], wc[1], wc[2], wc[3]);
  uint end = min(first + 32u, rows);
  for (uint t = first; t < end; ++t) {
    ulong at = ulong(t) * C + c;
    float v = float(x[at]);
    float s = fma(wt.x, a, 0.0f);
    s = fma(wt.y, b, s);
    s = fma(wt.z, d, s);
    s = q35_bf(fma(wt.w, v, s));
    y[at] = B(s * q35_bf(q35_sigmoid(s)));
    a = b;
    b = d;
    d = v;
  }
  // The chunk has at least 8 rows (well past the 3-row history). The next
  // chunk needs its last three input rows, regardless of which tile finishes first.
  if (!first)
    for (uint k = 0; k < 3u; ++k)
      state[k * C + c] = x[ulong(rows - 3u + k) * C + c];
}

// Prompt-only path for 128-wide heads. Keep the four FMAs and reduction
// order of q35_gdn_recur, including the BF16 rounding before scaling.
static inline float q35_fma4(float4 x, float4 y) {
  float s = fma(x.x, y.x, 0.0f);
  s = fma(x.y, y.y, s);
  s = fma(x.z, y.z, s);
  return fma(x.w, y.w, s);
}

static inline float q35_dot128(float4 x, float4 y) {
  return simd_sum(q35_fma4(x, y));
}

// Four-lane reduction matching q35_dot128's 32-lane binary tree: each lane
// holds eight consecutive float4s (32 key channels), reduces them in a
// balanced tree, then folds across the four-lane group.
static inline float q35_dot32_4(float p0, float p1, float p2, float p3,
                                float p4, float p5, float p6, float p7) {
  float s = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
  s += simd_shuffle_xor(s, 1u);
  s += simd_shuffle_xor(s, 2u);
  return s;
}

// Normalize each Q or K just once in the convolution result. SIMD group
// zero of each row also writes one decay and update factor per value head.
kernel void q35_gdn_prepare(device B4 *conv, device const B *a,
                            device const B *b, device const float *A_log,
                            device const B *dt_bias, device float2 *gates,
                            Q35_P, Q35_GROUP, Q35_SG, Q35_LANE) {
  uint Hk = p[0], Hv = p[1], h = g.x * 4u + sg;
  if (h >= 2u * Hk)
    return;
  ulong at = (ulong(g.y) * (2u * Hk + Hv) + h) * 32u + lane;
  float4 x = float4(conv[at]);
  float inv = rsqrt(q35_dot128(x, x) * (1.0f / 128.0f) + as_type<float>(p[2]) / 128.0f);
  float scale = float(as_type<B>(ushort(h < Hk ? p[3] & 0xffffu : p[3] >> 16)));
  conv[at] = B4(float4(B4(x * inv)) * scale);
  if (h == 0) {
    for (uint hv = lane; hv < Hv; hv += 32u) {
      ulong i = ulong(g.y) * Hv + hv;
      float sp = q35_bf(q35_softplus(q35_bf(float(a[i]) + float(dt_bias[hv]))));
      gates[i] = float2(exp(-exp(A_log[hv]) * sp), q35_bf(q35_sigmoid(float(b[i]))));
    }
  }
}

// Two independent value channels per SIMD group reuse each Q, K and gate
// load. The state of each channel still advances in token order.
kernel void q35_gdn_prefill(device const B4 *conv, device const float2 *gates,
                            device float4 *state, device vec<B, 2> *y,
                            Q35_P, Q35_GROUP, Q35_SG, Q35_LANE) {
  uint rows = p[0], Hk = p[1] & 0x7fffffffu, Hv = p[2], hv = g.x;
  uint hk = p[1] >> 31 ? hv % Hk : hv / (Hv / Hk);
  uint pair = g.y * 4u + sg;
  device float4 *st = state + (ulong(hv) * 64u + pair) * 64u + lane;
  float4 s0 = st[0], s1 = st[32];
  for (uint t = 0; t < rows; ++t) {
    device const B4 *row = conv + ulong(t) * (2u * Hk + Hv) * 32u;
    float4 q = float4(row[hk * 32u + lane]);
    float4 k = float4(row[(Hk + hk) * 32u + lane]);
    float2 v = float2(((device const vec<B, 2> *)row)[(2u * Hk + hv) * 64u + pair]);
    ulong i = ulong(t) * Hv + hv;
    float2 factors = gates[i];
    s0 *= factors.x;
    s1 *= factors.x;
    float2 delta = (v - float2(q35_dot128(s0, k), q35_dot128(s1, k))) * factors.y;
    s0 = fma(k, float4(delta.x), s0);
    s1 = fma(k, float4(delta.y), s1);
    float2 out = float2(q35_dot128(s0, q), q35_dot128(s1, q));
    if (!lane)
      y[i * 64u + pair] = vec<B, 2>(out);
  }
  st[0] = s0;
  st[32] = s1;
}

// Eight independent value channels per SIMD group (four lanes per channel,
// 32 contiguous key channels per lane). Keeps the four-FMA and reduction
// order of q35_gdn_recur while cutting cross-lane shuffles and reusing each
// Q, K and gate load across eight value channels. Grid (Hv, Dv / 16, 1), width 64.
kernel void q35_gdn_prefill_4(device const B4 *conv, device const float2 *gates,
                              device float4 *state, device B *y,
                              Q35_P, Q35_GROUP, Q35_SG, Q35_LANE) {
  uint rows = p[0], Hk = p[1] & 0x7fffffffu, Hv = p[2], hv = g.x;
  uint hk = p[1] >> 31 ? hv % Hk : hv / (Hv / Hk);
  uint part = lane & 3u, dv = g.y * 16u + sg * 8u + (lane >> 2);
  device float4 *st = state + (ulong(hv) * 128u + dv) * 32u + part * 8u;
  float4 s[8];
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8u; ++j)
    s[j] = st[j];
  for (uint t = 0; t < rows; ++t) {
    device const B4 *row = conv + ulong(t) * (2u * Hk + Hv) * 32u;
    device const B4 *qr = row + hk * 32u + part * 8u;
    device const B4 *kr = row + (Hk + hk) * 32u + part * 8u;
    ulong i = ulong(t) * Hv + hv;
    float2 factors = gates[i];
    float v = float(((device const B *)row)[(2u * Hk + hv) * 128u + dv]);
    B4 kv[8];
    float dp[8];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      s[j] *= factors.x;
      kv[j] = kr[j];
      dp[j] = q35_fma4(s[j], float4(kv[j]));
    }
    float mem = q35_dot32_4(dp[0], dp[1], dp[2], dp[3],
                            dp[4], dp[5], dp[6], dp[7]);
    float delta = (v - mem) * factors.y;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      s[j] = fma(float4(kv[j]), float4(delta), s[j]);
      dp[j] = q35_fma4(s[j], float4(qr[j]));
    }
    float out = q35_dot32_4(dp[0], dp[1], dp[2], dp[3],
                            dp[4], dp[5], dp[6], dp[7]);
    if (!part)
      y[i * 128u + dv] = B(out);
  }
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8u; ++j)
    st[j] = s[j];
}

// ---- GatedDeltaNet recurrence -----------------------------------------------------
// mlx_lm normalize_qk + gated_delta_update for one value head hv (key head
// hv / (Hv / Hk), or hv % Hk with the top bit of Hk set) and four value
// channels per threadgroup (one per simdgroup; Dk spread over the lanes,
// Dk / 32 <= 8 each):
//   q = bf16(q_scale * bf16(q * rsqrt(mean(q^2) + eps / Dk)))
//   k = bf16(k_scale * bf16(k * rsqrt(mean(k^2) + eps / Dk)))
//   g = exp(-exp(A_log) * bf16(softplus(bf16(a + dt_bias)))), beta = bf16(sigmoid(b))
//   S = S * g; kv = S k; S += k * ((v - kv) * beta); y = bf16(S q)
// conv: [rows, x_row] with q at 0, k at Hk*Dk, v at 2*Hk*Dk; a, b: [rows, Hv];
// state F32 [Hv, Dv, Dk]; y: [rows, Hv, Dv].
// p: rows, Hk, Hv, Dk, Dv, x_row, eps_bits, scale_bits (q_scale in the low
// half, k_scale in the high half, each a BF16). Grid (Hv, Dv / 4, 1),
// width 128.
kernel void q35_gdn_recur(device const B *conv, device const B *a,
                          device const B *b, device const float *A_log,
                          device const B *dt_bias, device float *state,
                          device B *y, Q35_P, Q35_GROUP, Q35_SG, Q35_LANE) {
  uint rows = p[0], Hk = p[1] & 0x7fffffffu, Hv = p[2], Dk = p[3], Dv = p[4], xs = p[5];
  float eps = as_type<float>(p[6]) / float(Dk);
  float q_scale = float(as_type<B>(ushort(p[7] & 0xffffu)));
  float k_scale = float(as_type<B>(ushort(p[7] >> 16)));
  uint hv = g.x, hk = p[1] >> 31 ? hv % Hk : hv / (Hv / Hk), dv = g.y * 4u + sg;
  uint per = Dk / 32u;
  device float *st = state + (ulong(hv) * Dv + dv) * Dk + lane * per;
  float decay_rate = exp(A_log[hv]);
  float bias = float(dt_bias[hv]);
  if (Dk == 128u && (xs & 3u) == 0u) {
    float4 s = *(device const float4 *)st;
    for (uint t = 0u; t < rows; ++t) {
      device const B *row = conv + ulong(t) * xs;
      float4 qv = float4(*(device const B4 *)(row + hk * 128u + lane * 4u));
      float4 kv =
          float4(*(device const B4 *)(row + (Hk + hk) * 128u + lane * 4u));
      float qq = fma(qv.x, qv.x, 0.0f);
      qq = fma(qv.y, qv.y, qq);
      qq = fma(qv.z, qv.z, qq);
      qq = fma(qv.w, qv.w, qq);
      float kk = fma(kv.x, kv.x, 0.0f);
      kk = fma(kv.y, kv.y, kk);
      kk = fma(kv.z, kv.z, kk);
      kk = fma(kv.w, kv.w, kk);
      float qi = rsqrt(simd_sum(qq) * (1.0f / 128.0f) + eps);
      float ki = rsqrt(simd_sum(kk) * (1.0f / 128.0f) + eps);
      qv = float4(q35_bf(q_scale * q35_bf(qv.x * qi)),
                  q35_bf(q_scale * q35_bf(qv.y * qi)),
                  q35_bf(q_scale * q35_bf(qv.z * qi)),
                  q35_bf(q_scale * q35_bf(qv.w * qi)));
      kv = float4(q35_bf(k_scale * q35_bf(kv.x * ki)),
                  q35_bf(k_scale * q35_bf(kv.y * ki)),
                  q35_bf(k_scale * q35_bf(kv.z * ki)),
                  q35_bf(k_scale * q35_bf(kv.w * ki)));
      float sp =
          q35_bf(q35_softplus(q35_bf(float(a[ulong(t) * Hv + hv]) + bias)));
      float gate = exp(-decay_rate * sp);
      float beta = q35_bf(q35_sigmoid(float(b[ulong(t) * Hv + hv])));
      float v = float(row[2u * Hk * 128u + hv * Dv + dv]);
      s *= gate;
      float mem = fma(s.x, kv.x, 0.0f);
      mem = fma(s.y, kv.y, mem);
      mem = fma(s.z, kv.z, mem);
      mem = fma(s.w, kv.w, mem);
      mem = simd_sum(mem);
      float delta = (v - mem) * beta;
      s = fma(kv, float4(delta), s);
      float o = fma(s.x, qv.x, 0.0f);
      o = fma(s.y, qv.y, o);
      o = fma(s.z, qv.z, o);
      o = fma(s.w, qv.w, o);
      o = simd_sum(o);
      if (!lane)
        y[(ulong(t) * Hv + hv) * Dv + dv] = B(o);
    }
    *(device float4 *)st = s;
    return;
  }
  float s[8];
  for (uint i = 0; i < 8u; ++i)
    s[i] = i < per ? st[i] : 0.0f;
  for (uint t = 0; t < rows; ++t) {
    device const B *row = conv + ulong(t) * xs;
    device const B *qr = row + hk * Dk + lane * per;
    device const B *kr = row + Hk * Dk + hk * Dk + lane * per;
    float qv[8], kv[8], qq = 0.0f, kk = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
      qv[i] = i < per ? float(qr[i]) : 0.0f;
      kv[i] = i < per ? float(kr[i]) : 0.0f;
      qq = fma(qv[i], qv[i], qq);
      kk = fma(kv[i], kv[i], kk);
    }
    float qi = rsqrt(simd_sum(qq) / float(Dk) + eps);
    float ki = rsqrt(simd_sum(kk) / float(Dk) + eps);
    for (uint i = 0; i < 8u; ++i) {
      qv[i] = q35_bf(q_scale * q35_bf(qv[i] * qi));
      kv[i] = q35_bf(k_scale * q35_bf(kv[i] * ki));
    }
    float sp = q35_bf(q35_softplus(q35_bf(float(a[ulong(t) * Hv + hv]) + bias)));
    float gate = exp(-decay_rate * sp);
    float beta = q35_bf(q35_sigmoid(float(b[ulong(t) * Hv + hv])));
    float v = float(row[2u * Hk * Dk + hv * Dv + dv]);
    float mem = 0.0f;
    for (uint i = 0; i < per; ++i) {
      s[i] *= gate;
      mem = fma(s[i], kv[i], mem);
    }
    mem = simd_sum(mem);
    float delta = (v - mem) * beta;
    float o = 0.0f;
    for (uint i = 0; i < per; ++i) {
      s[i] = fma(kv[i], delta, s[i]);
      o = fma(s[i], qv[i], o);
    }
    o = simd_sum(o);
    if (!lane)
      y[(ulong(t) * Hv + hv) * Dv + dv] = B(o);
  }
  for (uint i = 0; i < per; ++i)
    st[i] = s[i];
}

// ---- Gated RMSNorm (Qwen3NextRMSNormGated) ------------------------------------
// x = bf16(w * bf16(y * rsqrt(mean(y^2) + eps))) per head of Dv channels;
// out = bf16(silu(f32 z) * x) (precise_swiglu, F32 throughout).
// y: [rows, heads, Dv]; z: [rows, z_row] (head h at h * Dv); out [rows,
// heads * Dv]. p: Dv, eps_bits, heads, z_row. Grid (1, rows * heads, 1),
// width 256.
kernel void q35_gated_rmsnorm(device const B *y, device const B *z,
                              device const B *w, device B *out, Q35_P,
                              Q35_GROUP, Q35_TID, Q35_SG, Q35_LANE) {
  uint Dv = p[0], heads = p[2];
  float eps = as_type<float>(p[1]);
  uint row = g.y / heads, head = g.y % heads;
  device const B *yr = y + ulong(g.y) * Dv;
  device const B *zr = z + ulong(row) * p[3] + head * Dv;
  device B *o = out + ulong(g.y) * Dv;
  float sq = 0.0f;
  for (uint c = tid; c < Dv; c += 256u) {
    float v = float(yr[c]);
    sq = fma(v, v, sq);
  }
  threadgroup float sm[8];
  float inv = rsqrt(q35_tg_sum(sq, sm, sg, lane, 8u) / float(Dv) + eps);
  for (uint c = tid; c < Dv; c += 256u) {
    float x = q35_bf(float(w[c]) * q35_bf(float(yr[c]) * inv));
    float zv = float(zr[c]);
    o[c] = B(zv * q35_sigmoid(zv) * x);
  }
}

// ---- ACE loop boundary -----------------------------------------------------------
// First visit (flags bit 0): write = bf16(proj * scale) (stored to `write`),
// state = initial[pos0 + row]; later visits: state = h, write read back.
// retained = bf16(state * decay); with orthoinj (flags bit 1) in F32:
// retained = bf16(retained - <retained, write> / (<write, write> + eps) *
// write); out = bf16(retained + write).
// p: H, flags, pos0, eps_bits. Grid (1, rows, 1), width 256.
kernel void q35_loop_boundary(device const B *h, device const B *proj,
                              device B *write, device const B *initial,
                              device const B *scale, device const B *decay,
                              device B *out, Q35_P, Q35_GROUP, Q35_TID,
                              Q35_SG, Q35_LANE) {
  uint H = p[0], flags = p[1];
  float eps = as_type<float>(p[3]);
  ulong base = ulong(g.y) * H;
  device const B *src = flags & 1u ? initial + ulong(p[2] + g.y) * H : h + base;
  float dot = 0.0f, ww = 0.0f;
  for (uint c = tid; c < H; c += 256u) {
    float wv;
    if (flags & 1u) {
      wv = q35_bf(float(proj[base + c]) * float(scale[c]));
      write[base + c] = B(wv);
    } else {
      wv = float(write[base + c]);
    }
    float r = q35_bf(float(src[c]) * float(decay[c]));
    dot = fma(r, wv, dot);
    ww = fma(wv, wv, ww);
  }
  float coef = 0.0f;
  if (flags & 2u) {
    threadgroup float sm[8];
    dot = q35_tg_sum(dot, sm, sg, lane, 8u);
    ww = q35_tg_sum(ww, sm, sg, lane, 8u);
    coef = dot / (ww + eps);
  }
  for (uint c = tid; c < H; c += 256u) {
    // The same thread wrote write[base + c] above.
    float wv = float(write[base + c]);
    float r = q35_bf(float(src[c]) * float(decay[c]));
    if (flags & 2u)
      r = q35_bf(r - coef * wv);
    out[base + c] = B(r + wv);
  }
}

// ---- BF16 linear over a range of weight rows --------------------------------------
// y[r * y_row + y_col + n] = x[r, :] . W[w_row + n, :] for n < N, with the
// inner loop of quant_bf16_linear_small (8-byte aligned weight rows, K % 8
// == 0), so the same rows give the same bits. Used for restricted output
// heads (allowed ID ranges of a tied embedding).
// p: K, N, M, w_row, y_row, y_col. Grid ((N + 7) / 8, (M + 7) / 8, 1),
// width 128.
kernel void q35_linear_range(device const B *x, device const B *w, device B *y,
                             Q35_P, Q35_GROUP, Q35_SG, Q35_LANE) {
  uint K = p[0], N = p[1], M = p[2];
  uint col0 = g.x * 8u + sg * 2u;
  uint row0 = g.y * 8u;
  uint rows = min(8u, M > row0 ? M - row0 : 0u);
  if (!rows || col0 >= N)
    return;
  bool has1 = (col0 + 1u) < N;
  device const B *wr0 = w + ulong(p[3] + col0) * K;
  device const B *wr1 = has1 ? (wr0 + K) : wr0;
  float a0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float a1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint k = lane * 8u; k < K; k += 256u) {
    float4 u0 = float4(*(device const B4 *)(wr0 + k));
    float4 u1 = float4(*(device const B4 *)(wr0 + k + 4u));
    float4 v0 = float4(*(device const B4 *)(wr1 + k));
    float4 v1 = float4(*(device const B4 *)(wr1 + k + 4u));
    for (uint r = 0; r < rows; ++r) {
      device const B *xr = x + ulong(row0 + r) * K + k;
      float4 x0 = float4(*(device const B4 *)(xr));
      float4 x1 = float4(*(device const B4 *)(xr + 4u));
      a0[r] = fma(x0.x, u0.x, fma(x0.y, u0.y, fma(x0.z, u0.z, fma(x0.w, u0.w,
              fma(x1.x, u1.x, fma(x1.y, u1.y, fma(x1.z, u1.z, fma(x1.w, u1.w, a0[r]))))))));
      a1[r] = fma(x0.x, v0.x, fma(x0.y, v0.y, fma(x0.z, v0.z, fma(x0.w, v0.w,
              fma(x1.x, v1.x, fma(x1.y, v1.y, fma(x1.z, v1.z, fma(x1.w, v1.w, a1[r]))))))));
    }
  }
  for (uint r = 0; r < rows; ++r) {
    float s0 = simd_sum(a0[r]), s1 = simd_sum(a1[r]);
    if (!lane) {
      device B *yr = y + ulong(row0 + r) * p[4] + p[5];
      yr[col0] = B(s0);
      if (has1)
        yr[col0 + 1u] = B(s1);
    }
  }
}

// Affine matrices stay packed. Eight consecutive values never cross a
// group or word boundary at the start of a lane. Round to BF16 before
// multiplication, exactly as for the expanded checkpoint.
static inline void q35_unpack8(device const uint *w, device const B *scales,
                               device const B *biases, ulong at, uint bits,
                               uint group, thread B4 &lo, thread B4 &hi) {
  // All validated groups are powers of two. Avoid 64-bit integer division
  // for each half of each output pair on the decode path.
  ulong index = at >> ctz(group);
  float s = float(scales[index]), b = float(biases[index]);
  uint word = w[at >> (bits == 4 ? 3u : 2u)];
  uint4 shift = uint4(0, 1, 2, 3) * bits;
  uint upper = bits == 4 ? word >> 16 : w[at / 4 + 1];
  uint mask = (1u << bits) - 1;
  lo = B4(fma(float4((uint4(word) >> shift) & mask), float4(s), float4(b)));
  hi = B4(fma(float4((uint4(upper) >> shift) & mask), float4(s), float4(b)));
}

// The same eight values for 5 and 6-bit codes, a little-endian bit stream.
// `at` is a multiple of eight, so its 24, 40 or 48 bits start on a byte.
template <uint BITS>
static inline void q35_unpack_stream(device const uint *w,
                                     device const B *scales,
                                     device const B *biases, ulong at,
                                     uint gshift, thread B4 &lo,
                                     thread B4 &hi) {
  float s = float(scales[at >> gshift]), b = float(biases[at >> gshift]);
  uint4 step = uint4(0, 1, 2, 3) * BITS;
  constexpr uint MASK = (1u << BITS) - 1u;
  if constexpr (BITS == 3u) {
    packed_uchar3 p3 = *(device const packed_uchar3 *)((device const uchar *)w + (at >> 3) * 3u);
    uint bits24 = uint(p3[0]) | (uint(p3[1]) << 8) | (uint(p3[2]) << 16);
    lo = B4(fma(float4((uint4(bits24) >> step) & MASK), float4(s), float4(b)));
    hi = B4(fma(float4((uint4(bits24 >> 12) >> step) & MASK), float4(s), float4(b)));
    return;
  }
  ulong bit = at * BITS;
  uint shift = uint(bit) & 31u;
  uint w0 = w[bit >> 5], w1 = w[(bit >> 5) + 1u];
  // Bits 0-31 and the 32 from bit 4 * BITS, where the second four codes start.
  uint first = (w0 >> shift) | ((w1 << (31u - shift)) << 1u);
  uint second = (first >> (4u * BITS)) | ((w1 >> shift) << (32u - 4u * BITS));
  lo = B4(fma(float4((uint4(first) >> step) & MASK), float4(s), float4(b)));
  hi = B4(fma(float4((uint4(second) >> step) & MASK), float4(s), float4(b)));
}

kernel void q35_affine_embed(device const uint *ids, device const uint *w,
                             device const B *scales, device const B *biases,
                             device B *y, Q35_P, Q35_GROUP, Q35_TID) {
  uint H = p[0], col = (g.x * 128 + tid) * 8;
  if (col >= H || ids[g.y] == 0xffffffffu)
    return;
  B4 lo, hi;
  q35_unpack8(w, scales, biases, ulong(ids[g.y]) * H + col, p[1], p[2], lo, hi);
  device B4 *out = (device B4 *)(y + ulong(g.y) * H + col);
  out[0] = lo;
  out[1] = hi;
}

template <uint BITS>
static inline void q35_affine_embed_stream(device const uint *ids,
                                           device const uint *w,
                                           device const B *scales,
                                           device const B *biases, device B *y,
                                           constant uint *p, uint3 g,
                                           uint tid) {
  uint H = p[0], col = (g.x * 128 + tid) * 8;
  if (col >= H || ids[g.y] == 0xffffffffu)
    return;
  B4 lo, hi;
  q35_unpack_stream<BITS>(w, scales, biases, ulong(ids[g.y]) * H + col,
                          ctz(p[2]), lo, hi);
  device B4 *out = (device B4 *)(y + ulong(g.y) * H + col);
  out[0] = lo;
  out[1] = hi;
}

kernel void q35_affine_embed_q3(device const uint *ids, device const uint *w,
                                device const B *scales, device const B *biases,
                                device B *y, Q35_P, Q35_GROUP, Q35_TID) {
  q35_affine_embed_stream<3>(ids, w, scales, biases, y, p, g, tid);
}

kernel void q35_affine_embed_q5(device const uint *ids, device const uint *w,
                                device const B *scales, device const B *biases,
                                device B *y, Q35_P, Q35_GROUP, Q35_TID) {
  q35_affine_embed_stream<5>(ids, w, scales, biases, y, p, g, tid);
}

kernel void q35_affine_embed_q6(device const uint *ids, device const uint *w,
                                device const B *scales, device const B *biases,
                                device B *y, Q35_P, Q35_GROUP, Q35_TID) {
  q35_affine_embed_stream<6>(ids, w, scales, biases, y, p, g, tid);
}

// Compile-time row- and bit-width-specialized body for q35_affine_linear: keeps
// accumulators in registers (eliminating thread-local stack spills on a0[8]/a1[8])
// and hoists group shift and bit-width dispatch outside the K loop while
// preserving the exact lane assignment, BF16 weight rounding, and FMA nesting.
template <uint R, uint BITS>
static inline void q35_affine_linear_impl(device const B *x,
                                          device const uint *w,
                                          device const B *scales,
                                          device const B *biases, device B *y,
                                          uint K, uint col0, bool has1,
                                          uint row0, ulong row, uint y_row,
                                          uint y_col, uint bits, uint group,
                                          uint lane) {
  uint gshift = ctz(group);
  ulong row1 = row + (has1 ? ulong(K) : 0ul);
  float a0[R], a1[R];
#pragma clang loop unroll(full)
  for (uint r = 0; r < R; ++r) {
    a0[r] = 0.0f;
    a1[r] = 0.0f;
  }
  for (uint k = lane * 8u; k < K; k += 256u) {
    float4 u0, u1, v0, v1;
    if constexpr (BITS == 4u) {
      ulong at0 = row + k, at1 = row1 + k;
      float s0 = float(scales[at0 >> gshift]), b0 = float(biases[at0 >> gshift]);
      float s1 = float(scales[at1 >> gshift]), b1 = float(biases[at1 >> gshift]);
      uint w0 = w[at0 >> 3], w1 = w[at1 >> 3];
      u0 = float4(B4(fma(float4(float(w0 & 15u), float((w0 >> 4) & 15u),
                                float((w0 >> 8) & 15u), float((w0 >> 12) & 15u)),
                         float4(s0), float4(b0))));
      u1 = float4(B4(fma(float4(float((w0 >> 16) & 15u), float((w0 >> 20) & 15u),
                                float((w0 >> 24) & 15u), float((w0 >> 28) & 15u)),
                         float4(s0), float4(b0))));
      v0 = float4(B4(fma(float4(float(w1 & 15u), float((w1 >> 4) & 15u),
                                float((w1 >> 8) & 15u), float((w1 >> 12) & 15u)),
                         float4(s1), float4(b1))));
      v1 = float4(B4(fma(float4(float((w1 >> 16) & 15u), float((w1 >> 20) & 15u),
                                float((w1 >> 24) & 15u), float((w1 >> 28) & 15u)),
                         float4(s1), float4(b1))));
    } else if constexpr (BITS == 8u) {
      ulong at0 = row + k, at1 = row1 + k;
      float s0 = float(scales[at0 >> gshift]), b0 = float(biases[at0 >> gshift]);
      float s1 = float(scales[at1 >> gshift]), b1 = float(biases[at1 >> gshift]);
      uint w0a = w[at0 >> 2], w0b = w[(at0 >> 2) + 1u];
      uint w1a = w[at1 >> 2], w1b = w[(at1 >> 2) + 1u];
      u0 = float4(B4(fma(float4(as_type<uchar4>(w0a)), float4(s0), float4(b0))));
      u1 = float4(B4(fma(float4(as_type<uchar4>(w0b)), float4(s0), float4(b0))));
      v0 = float4(B4(fma(float4(as_type<uchar4>(w1a)), float4(s1), float4(b1))));
      v1 = float4(B4(fma(float4(as_type<uchar4>(w1b)), float4(s1), float4(b1))));
    } else if constexpr (BITS == 3u || BITS == 5u || BITS == 6u) {
      B4 lo, hi, lo1, hi1;
      q35_unpack_stream<BITS>(w, scales, biases, row + k, gshift, lo, hi);
      q35_unpack_stream<BITS>(w, scales, biases, row1 + k, gshift, lo1, hi1);
      u0 = float4(lo);
      u1 = float4(hi);
      v0 = float4(lo1);
      v1 = float4(hi1);
    } else {
      B4 lo, hi, lo1, hi1;
      q35_unpack8(w, scales, biases, row + k, bits, group, lo, hi);
      q35_unpack8(w, scales, biases, row1 + k, bits, group, lo1, hi1);
      u0 = float4(lo);
      u1 = float4(hi);
      v0 = float4(lo1);
      v1 = float4(hi1);
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) {
      device const B *xr = x + ulong(row0 + r) * K + k;
      float4 x0 = float4(*(device const B4 *)(xr));
      float4 x1 = float4(*(device const B4 *)(xr + 4u));
      a0[r] = fma(x0.x, u0.x, fma(x0.y, u0.y, fma(x0.z, u0.z, fma(x0.w, u0.w,
              fma(x1.x, u1.x, fma(x1.y, u1.y, fma(x1.z, u1.z, fma(x1.w, u1.w, a0[r]))))))));
      a1[r] = fma(x0.x, v0.x, fma(x0.y, v0.y, fma(x0.z, v0.z, fma(x0.w, v0.w,
              fma(x1.x, v1.x, fma(x1.y, v1.y, fma(x1.z, v1.z, fma(x1.w, v1.w, a1[r]))))))));
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < R; ++r) {
    float s0 = simd_sum(a0[r]), s1 = simd_sum(a1[r]);
    if (!lane) {
      device B *yr = y + ulong(row0 + r) * y_row + y_col;
      yr[col0] = B(s0);
      if (has1)
        yr[col0 + 1u] = B(s1);
    }
  }
}

template <uint BITS>
static inline void q35_affine_linear_dispatch(device const B *x,
                                              device const uint *w,
                                              device const B *scales,
                                              device const B *biases,
                                              device B *y, uint K, uint col0,
                                              bool has1, uint row0, uint rows,
                                              ulong row, uint y_row, uint y_col,
                                              uint bits, uint group,
                                              uint lane) {
  switch (rows) {
  case 1u:
    q35_affine_linear_impl<1u, BITS>(x, w, scales, biases, y, K, col0, has1,
                                     row0, row, y_row, y_col, bits, group, lane);
    break;
  case 2u:
    q35_affine_linear_impl<2u, BITS>(x, w, scales, biases, y, K, col0, has1,
                                     row0, row, y_row, y_col, bits, group, lane);
    break;
  case 3u:
    q35_affine_linear_impl<3u, BITS>(x, w, scales, biases, y, K, col0, has1,
                                     row0, row, y_row, y_col, bits, group, lane);
    break;
  case 4u:
    q35_affine_linear_impl<4u, BITS>(x, w, scales, biases, y, K, col0, has1,
                                     row0, row, y_row, y_col, bits, group, lane);
    break;
  case 5u:
    q35_affine_linear_impl<5u, BITS>(x, w, scales, biases, y, K, col0, has1,
                                     row0, row, y_row, y_col, bits, group, lane);
    break;
  case 6u:
    q35_affine_linear_impl<6u, BITS>(x, w, scales, biases, y, K, col0, has1,
                                     row0, row, y_row, y_col, bits, group, lane);
    break;
  case 7u:
    q35_affine_linear_impl<7u, BITS>(x, w, scales, biases, y, K, col0, has1,
                                     row0, row, y_row, y_col, bits, group, lane);
    break;
  default:
    q35_affine_linear_impl<8u, BITS>(x, w, scales, biases, y, K, col0, has1,
                                     row0, row, y_row, y_col, bits, group, lane);
    break;
  }
}

// Same row ranges, lane order and reductions as q35_linear_range.
// p[6:8] are the code width and affine group size.
kernel void q35_affine_linear(device const B *x, device const uint *w,
                              device const B *scales, device const B *biases,
                              device B *y, Q35_P, Q35_GROUP, Q35_SG, Q35_LANE) {
  uint K = p[0], N = p[1], M = p[2];
  uint col0 = g.x * 8u + sg * 2u;
  uint row0 = g.y * 8u;
  uint rows = min(8u, M > row0 ? M - row0 : 0u);
  if (!rows || col0 >= N)
    return;
  bool has1 = (col0 + 1u) < N;
  ulong row = ulong(p[3] + col0) * K;
  uint bits = p[6], group = p[7];
  if (bits == 4u)
    q35_affine_linear_dispatch<4u>(x, w, scales, biases, y, K, col0, has1,
                                   row0, rows, row, p[4], p[5], bits, group,
                                   lane);
  else if (bits == 8u)
    q35_affine_linear_dispatch<8u>(x, w, scales, biases, y, K, col0, has1,
                                   row0, rows, row, p[4], p[5], bits, group,
                                   lane);
  else
    q35_affine_linear_dispatch<0u>(x, w, scales, biases, y, K, col0, has1,
                                   row0, rows, row, p[4], p[5], bits, group,
                                   lane);
}

// The same for 5 and 6-bit codes, in kernels of their own so that the one
// above compiles as before.
template <uint BITS>
static inline void q35_affine_linear_stream(device const B *x,
                                            device const uint *w,
                                            device const B *scales,
                                            device const B *biases,
                                            device B *y, constant uint *p,
                                            uint3 g, uint sg, uint lane) {
  uint K = p[0], N = p[1], M = p[2];
  uint col0 = g.x * 8u + sg * 2u;
  uint row0 = g.y * 8u;
  uint rows = min(8u, M > row0 ? M - row0 : 0u);
  if (!rows || col0 >= N)
    return;
  q35_affine_linear_dispatch<BITS>(x, w, scales, biases, y, K, col0,
                                   (col0 + 1u) < N, row0, rows,
                                   ulong(p[3] + col0) * K, p[4], p[5], BITS,
                                   p[7], lane);
}

kernel void q35_affine_linear_q3(device const B *x, device const uint *w,
                                 device const B *scales, device const B *biases,
                                 device B *y, Q35_P, Q35_GROUP, Q35_SG,
                                 Q35_LANE) {
  q35_affine_linear_stream<3>(x, w, scales, biases, y, p, g, sg, lane);
}

kernel void q35_affine_linear_q5(device const B *x, device const uint *w,
                                 device const B *scales, device const B *biases,
                                 device B *y, Q35_P, Q35_GROUP, Q35_SG,
                                 Q35_LANE) {
  q35_affine_linear_stream<5>(x, w, scales, biases, y, p, g, sg, lane);
}

kernel void q35_affine_linear_q6(device const B *x, device const uint *w,
                                 device const B *scales, device const B *biases,
                                 device B *y, Q35_P, Q35_GROUP, Q35_SG,
                                 Q35_LANE) {
  q35_affine_linear_stream<6>(x, w, scales, biases, y, p, g, sg, lane);
}

// ---- Projections over many rows ---------------------------------------------
// The same bits per output as q35_affine_linear (packed weights) and
// q35_linear_range / quant_bf16_linear_small (BF16 weights): lane L of a
// simdgroup accumulates k = 8L + 256j with the same FMA nesting, and one
// simd_sum gives each output. A simdgroup computes RS rows by CS columns,
// so a dequantized weight vector serves RS rows and an input vector CS
// columns; the row kernels reread the weights every 8 rows and the inputs
// every 2 columns. Every row is independent of M and of which kernel ran.
// p: K, N, M, w_row, y_row, y_col, bits, group (as q35_affine_linear).
// Grid (ceil(N / (CS * SC)), ceil(M / (RS * SR)), 1), width 32 * SR * SC.
template <uint BITS>
static inline void q35_rows_unpack_b4(device const uint *w,
                                      device const B *scales,
                                      device const B *biases, ulong at,
                                      uint gshift, thread B4 &lo,
                                      thread B4 &hi) {
  if constexpr (BITS == 4u) {
    ulong index = at >> gshift;
    float s = float(scales[index]), b = float(biases[index]);
    uint word = w[at >> 3];
    lo = B4(fma(float4(float(word & 15u), float((word >> 4) & 15u),
                       float((word >> 8) & 15u), float((word >> 12) & 15u)),
                float4(s), float4(b)));
    hi = B4(fma(float4(float((word >> 16) & 15u), float((word >> 20) & 15u),
                       float((word >> 24) & 15u), float((word >> 28) & 15u)),
                float4(s), float4(b)));
  } else if constexpr (BITS == 8u) {
    ulong index = at >> gshift;
    float s = float(scales[index]), b = float(biases[index]);
    uint w0 = w[at >> 2], w1 = w[(at >> 2) + 1u];
    lo = B4(fma(float4(as_type<uchar4>(w0)), float4(s), float4(b)));
    hi = B4(fma(float4(as_type<uchar4>(w1)), float4(s), float4(b)));
  } else if constexpr (BITS == 3u || BITS == 5u || BITS == 6u) {
    q35_unpack_stream<BITS>(w, scales, biases, at, gshift, lo, hi);
  } else {
    device const B *wr = (device const B *)w + at;
    lo = *(device const B4 *)(wr);
    hi = *(device const B4 *)(wr + 4u);
  }
}

template <uint BITS, uint RS, uint CS, uint SR, uint SC>
static inline void q35_rows_impl(device const B *x, device const uint *w,
                                 device const B *scales,
                                 device const B *biases, device B *y,
                                 constant uint *p, uint3 g, uint sg,
                                 uint lane) {
  uint K = p[0], N = p[1], M = p[2];
  uint row0 = (g.y * SR + sg / SC) * RS;
  uint col0 = (g.x * SC + sg % SC) * CS;
  if (row0 >= M || col0 >= N)
    return;
  uint gshift = BITS == 16u ? 0u : ctz(p[7]);
  // Tail rows and columns repeat the last real one and are not stored.
  ulong wrow[CS];
#pragma clang loop unroll(full)
  for (uint c = 0; c < CS; ++c)
    wrow[c] = ulong(p[3] + min(col0 + c, N - 1u)) * K;
  device const B *xr[RS];
#pragma clang loop unroll(full)
  for (uint r = 0; r < RS; ++r)
    xr[r] = x + ulong(min(row0 + r, M - 1u)) * K;
  float acc[RS][CS];
#pragma clang loop unroll(full)
  for (uint r = 0; r < RS; ++r)
#pragma clang loop unroll(full)
    for (uint c = 0; c < CS; ++c)
      acc[r][c] = 0.0f;
  for (uint k = lane * 8u; k < K; k += 256u) {
    float4 u0[CS], u1[CS];
#pragma clang loop unroll(full)
    for (uint c = 0; c < CS; ++c) {
      B4 lo, hi;
      q35_rows_unpack_b4<BITS>(w, scales, biases, wrow[c] + k, gshift, lo, hi);
      u0[c] = float4(lo);
      u1[c] = float4(hi);
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < RS; ++r) {
      float4 x0 = float4(*(device const B4 *)(xr[r] + k));
      float4 x1 = float4(*(device const B4 *)(xr[r] + k + 4u));
#pragma clang loop unroll(full)
      for (uint c = 0; c < CS; ++c) {
        float4 a = u0[c], b = u1[c];
        acc[r][c] = fma(x0.x, a.x, fma(x0.y, a.y, fma(x0.z, a.z, fma(x0.w, a.w,
                    fma(x1.x, b.x, fma(x1.y, b.y, fma(x1.z, b.z, fma(x1.w, b.w,
                    acc[r][c]))))))));
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < RS; ++r)
#pragma clang loop unroll(full)
    for (uint c = 0; c < CS; ++c) {
      float s = simd_sum(acc[r][c]);
      uint row = row0 + r, col = col0 + c;
      if (lane == ((r * CS + c) & 31u) && row < M && col < N)
        y[ulong(row) * p[4] + p[5] + col] = B(s);
    }
}

#define Q35_ROWS_CALL x, w, scales, biases, y, p, g, sg, lane

kernel void q35_affine_rows_q3(device const B *x, device const uint *w,
                               device const B *scales, device const B *biases,
                               device B *y, Q35_P, Q35_GROUP, Q35_SG,
                               Q35_LANE) {
  q35_rows_impl<3, 8, 4, 1, 4>(Q35_ROWS_CALL);
}

kernel void q35_affine_rows_q4(device const B *x, device const uint *w,
                               device const B *scales, device const B *biases,
                               device B *y, Q35_P, Q35_GROUP, Q35_SG,
                               Q35_LANE) {
  q35_rows_impl<4, 8, 4, 1, 4>(Q35_ROWS_CALL);
}

kernel void q35_affine_rows_q5(device const B *x, device const uint *w,
                               device const B *scales, device const B *biases,
                               device B *y, Q35_P, Q35_GROUP, Q35_SG,
                               Q35_LANE) {
  q35_rows_impl<5, 8, 4, 1, 4>(Q35_ROWS_CALL);
}

kernel void q35_affine_rows_q6(device const B *x, device const uint *w,
                               device const B *scales, device const B *biases,
                               device B *y, Q35_P, Q35_GROUP, Q35_SG,
                               Q35_LANE) {
  q35_rows_impl<6, 8, 4, 1, 4>(Q35_ROWS_CALL);
}

kernel void q35_affine_rows_q8(device const B *x, device const uint *w,
                               device const B *scales, device const B *biases,
                               device B *y, Q35_P, Q35_GROUP, Q35_SG,
                               Q35_LANE) {
  q35_rows_impl<8, 8, 4, 1, 4>(Q35_ROWS_CALL);
}

// BF16 weights in w (read as B); scales and biases are unused.
kernel void q35_linear_rows(device const B *x, device const uint *w,
                            device const B *scales, device const B *biases,
                            device B *y, Q35_P, Q35_GROUP, Q35_SG, Q35_LANE) {
  q35_rows_impl<16, 8, 4, 1, 4>(Q35_ROWS_CALL);
}

// ---- Restricted argmax -------------------------------------------------------------
// Pass 1 (flags bit 2 clear): block g.x of `span` logits -> (value bits,
// index) of its largest allowed logit, ties to the lowest index; IDs whose
// bit is clear in `allow` (flags bit 0) or that fall in [lo, hi] (flags bit
// 1) are skipped. Pass 2 (flags bit 2): reduce `count` pairs into token[0]
// (UINT_MAX when nothing was allowed).
// p: count (V or blocks), span, flags, lo, hi.
// Grid (blocks or 1, 1, 1), width 256.
static inline bool q35_better(float v, uint i, float best, uint at) {
  return i != 0xffffffffu &&
         (at == 0xffffffffu || v > best || (v == best && i < at));
}

kernel void q35_argmax(device const B *logits, device const uint *allow,
                       device uint2 *pairs, device uint *token, Q35_P,
                       Q35_GROUP, Q35_TID, Q35_SG, Q35_LANE) {
  uint count = p[0], span = p[1], flags = p[2];
  float best = -INFINITY;
  uint at = 0xffffffffu;
  if (!(flags & 4u)) {
    uint begin = g.x * span, end = min(count, begin + span);
    for (uint i = begin + tid; i < end; i += 256u) {
      if ((flags & 1u) && !((allow[i >> 5] >> (i & 31u)) & 1u))
        continue;
      if ((flags & 2u) && i >= p[3] && i <= p[4])
        continue;
      float v = float(logits[i]);
      if (!isnan(v) && q35_better(v, i, best, at)) {
        best = v;
        at = i;
      }
    }
  } else {
    for (uint i = tid; i < count; i += 256u) {
      uint2 e = pairs[i];
      float v = as_type<float>(e.x);
      if (q35_better(v, e.y, best, at)) {
        best = v;
        at = e.y;
      }
    }
  }
  for (uint off = 16u; off; off >>= 1u) {
    float ov = simd_shuffle_down(best, off);
    uint oi = simd_shuffle_down(at, off);
    if (lane + off < 32u && q35_better(ov, oi, best, at)) {
      best = ov;
      at = oi;
    }
  }
  threadgroup float sv[8];
  threadgroup uint si[8];
  if (!lane) {
    sv[sg] = best;
    si[sg] = at;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid)
    return;
  for (uint s = 1; s < 8u; ++s)
    if (q35_better(sv[s], si[s], best, at)) {
      best = sv[s];
      at = si[s];
    }
  if (flags & 4u)
    token[0] = at;
  else
    pairs[g.x] = uint2(as_type<uint>(best), at);
}

// ---- Row copy (hidden taps) ---------------------------------------------------------
// dst[dst_off + i] = src[src_off + i] for i < count (BF16 elements).
// p: count, src_off, dst_off. Grid ((count + 255) / 256, 1, 1), width 256.
kernel void q35_copy(device const B *src, device B *dst, Q35_P, Q35_GROUP,
                     Q35_TID) {
  uint i = g.x * 256u + tid;
  if (i < p[0])
    dst[ulong(p[2]) + i] = src[ulong(p[1]) + i];
}


// ==== Diffusion-tower entries (ACE-Music DiT, src/ace_dit.c) ====================
// Added for bidirectional Qwen3.5 towers; the kernels above are unchanged.

// ---- Bias and residual add over a column range -------------------------------
// v = y[r * y_row + y_off + c]; with flags bit 0 v = bf16(v + bias[c]); with
// flags bit 1 v = bf16(v + res[r * res_row + c]). In place, c < N.
// p: N, y_row, y_off, res_row, flags. Grid ((N + 255) / 256, rows, 1),
// width 256.
kernel void q35_bias_add(device B *y, device const B *bias,
                         device const B *res, Q35_P, Q35_GROUP, Q35_TID) {
  uint N = p[0], flags = p[4], c = g.x * 256u + tid;
  if (c >= N)
    return;
  ulong i = ulong(g.y) * p[1] + p[2] + c;
  float v = float(y[i]);
  if (flags & 1u)
    v = q35_bf(v + float(bias[c]));
  if (flags & 2u)
    v = q35_bf(v + float(res[ulong(g.y) * p[3] + c]));
  y[i] = B(v);
}

// ---- SiLU on BF16 (mlx nn.silu: x * sigmoid(x), each op rounded) ------------
// p: count. Grid ((count + 255) / 256, 1, 1), width 256.
kernel void q35_silu(device const B *x, device B *y, Q35_P, Q35_GROUP,
                     Q35_TID) {
  uint i = g.x * 256u + tid;
  if (i >= p[0])
    return;
  float v = float(x[i]);
  y[i] = B(v * q35_bf(q35_sigmoid(v)));
}

// ---- Depthwise conv + SiLU over a whole sequence, either scan direction ------
// Zero initial state. Forward: y_t = silu(bf16(sum_k w[c, k] x[t - K + 1 + k]));
// reverse (the conv of the row-reversed sequence, written in original row
// order): y_t = silu(bf16(sum_k w[c, k] x[t + K - 1 - k])); rows outside
// [0, rows) are zero. BF16 conv output and MLX's BF16 SiLU, as q35_conv_silu.
// x: [rows, x_row] (channel c at c); w: [C, K]; y: [rows, C].
// p: rows, C, K (<= 8), x_row, reverse. Grid ((C + 255) / 256, rows, 1),
// width 256.
kernel void q35_conv_silu_dir(device const B *x, device const B *w,
                              device B *y, Q35_P, Q35_GROUP, Q35_TID) {
  uint rows = p[0], C = p[1], K = p[2], xs = p[3], rev = p[4];
  uint c = g.x * 256u + tid, t = g.y;
  if (c >= C)
    return;
  float s = 0.0f;
  for (uint k = 0; k < K; ++k) {
    int src = rev ? int(t + K - 1u - k) : int(t + k) - int(K - 1u);
    float xv = (src >= 0 && src < int(rows)) ? float(x[ulong(src) * xs + c]) : 0.0f;
    s = fma(float(w[ulong(c) * K + k]), xv, s);
  }
  s = q35_bf(s);
  y[ulong(t) * C + c] = B(s * q35_bf(q35_sigmoid(s)));
}

// ---- GatedDeltaNet recurrence over a whole sequence (ACE DiT _gdn) -----------
// Upstream acemusic/backend/mlx/dit.py _gdn numerics, zero initial state, scan
// forward or (reverse) from the last row to the first:
//   q = bf16(q * bf16(rsqrt(bf16(bf16(sum q^2) + eps)))) * q_scale (F32)
//   k = bf16(k * bf16(rsqrt(bf16(bf16(sum k^2) + eps))))
//   g = exp(-exp(A_log) * softplus(a + dt_bias)) (F32), beta = bf16(sigmoid(b))
//   S = S * g; kv = S k; S += k * ((v - kv) * beta); y = bf16(S q)
// conv: [rows, x_row] with q at 0, k at Hk*Dk, v at 2*Hk*Dk; a, b: [rows, Hv];
// y: [rows, Hv, Dv]. p: rows | reverse << 31, Hk, Hv, Dk (% 32, <= 256), Dv
// (% 4), x_row, eps_bits, q_scale_bits. Grid (Hv, Dv / 4, 1), width 128.
static inline float q35_l2_inv(float ss, float eps) {
  return q35_bf(rsqrt(q35_bf(q35_bf(ss) + eps)));
}

kernel void q35_gdn_scan(device const B *conv, device const B *a,
                         device const B *b, device const B *A_log,
                         device const B *dt_bias, device B *y, Q35_P,
                         Q35_GROUP, Q35_SG, Q35_LANE) {
  uint rows = p[0] & 0x7fffffffu, rev = p[0] >> 31;
  uint Hk = p[1], Hv = p[2], Dk = p[3], Dv = p[4], xs = p[5];
  float eps = as_type<float>(p[6]), q_scale = as_type<float>(p[7]);
  uint hv = g.x, hk = hv / (Hv / Hk), dv = g.y * 4u + sg;
  uint per = Dk / 32u;
  float s[8];
  for (uint i = 0; i < 8u; ++i)
    s[i] = 0.0f;
  float decay_rate = exp(float(A_log[hv]));
  float bias = float(dt_bias[hv]);
  for (uint n = 0; n < rows; ++n) {
    uint t = rev ? rows - 1u - n : n;
    device const B *row = conv + ulong(t) * xs;
    device const B *qr = row + hk * Dk + lane * per;
    device const B *kr = row + Hk * Dk + hk * Dk + lane * per;
    float qv[8], kv[8], qq = 0.0f, kk = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
      qv[i] = i < per ? float(qr[i]) : 0.0f;
      kv[i] = i < per ? float(kr[i]) : 0.0f;
      qq += q35_bf(qv[i] * qv[i]);
      kk += q35_bf(kv[i] * kv[i]);
    }
    float qi = q35_l2_inv(simd_sum(qq), eps);
    float ki = q35_l2_inv(simd_sum(kk), eps);
    for (uint i = 0; i < 8u; ++i) {
      qv[i] = q35_bf(qv[i] * qi) * q_scale;
      kv[i] = q35_bf(kv[i] * ki);
    }
    float x = float(a[ulong(t) * Hv + hv]) + bias;
    float gate = exp(-decay_rate * q35_softplus(x));
    float beta = q35_bf(q35_sigmoid(float(b[ulong(t) * Hv + hv])));
    float v = float(row[2u * Hk * Dk + hv * Dv + dv]);
    float mem = 0.0f;
    for (uint i = 0; i < per; ++i) {
      s[i] *= gate;
      mem = fma(s[i], kv[i], mem);
    }
    mem = simd_sum(mem);
    float delta = (v - mem) * beta;
    float o = 0.0f;
    for (uint i = 0; i < per; ++i) {
      s[i] = fma(kv[i], delta, s[i]);
      o = fma(s[i], qv[i], o);
    }
    o = simd_sum(o);
    if (!lane)
      y[(ulong(t) * Hv + hv) * Dv + dv] = B(o);
  }
}

// ---- Attention against fixed key/value rows (ACE DiT refiner) ----------------
// For query row r (absolute row r0 + g.y) and head h (D channels at
// q + row * q_row + h * D): d = bf16(softmax(q K_h^T / sqrt(D)) V_h) over the
// `slots` rows of K_h, V_h ([heads, slots, D], BF16); then in place
// out[row * out_row + h * D + i] = bf16(out + bf16(d * scale)).
// p: score_scale_bits (1 / sqrt(D) as F32), slots, D (% 32, <= 256), q_row,
// q_off (elements), out_row, out_off (elements), scale_bits.
// Grid (heads, rows, 1), width 32.
kernel void q35_refiner(device const B *q, device const B *key,
                        device const B *value, device B *out, Q35_P,
                        Q35_GROUP, Q35_LANE) {
  uint slots = p[1], D = p[2];
  float inv = as_type<float>(p[0]), scale = as_type<float>(p[7]);
  uint h = g.x, per = D / 32u;
  device const B *qr = q + p[4] + ulong(g.y) * p[3] + h * D + lane * per;
  float qv[8], acc[8];
  for (uint i = 0; i < 8u; ++i) {
    qv[i] = i < per ? float(qr[i]) : 0.0f;
    acc[i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  device const B *kb = key + ulong(h) * slots * D + lane * per;
  device const B *vb = value + ulong(h) * slots * D + lane * per;
  for (uint j = 0; j < slots; ++j) {
    float sc = 0.0f;
    for (uint i = 0; i < per; ++i)
      sc = fma(qv[i], float(kb[j * D + i]), sc);
    sc = simd_sum(sc) * inv;
    float nm = max(m, sc);
    float f = exp(m - nm), e = exp(sc - nm);
    l = l * f + e;
    for (uint i = 0; i < per; ++i)
      acc[i] = acc[i] * f + e * float(vb[j * D + i]);
    m = nm;
  }
  device B *o = out + p[6] + ulong(g.y) * p[5] + h * D + lane * per;
  for (uint i = 0; i < per; ++i) {
    float d = q35_bf(acc[i] / l);
    o[i] = B(float(o[i]) + q35_bf(d * scale));
  }
}

// ---- RMSNorm in F32 with an F32 offset weight (upstream ACE `_rms`) -------------
// out = bf16(x * rsqrt(mean(x^2) + eps) * (1 + w)) with (1 + w) kept in F32 and
// one rounding (mx.fast.rms_norm on F32 input and weight, then astype BF16).
// Strided vectors as q35_rmsnorm. p: n, eps_bits, heads, in_row, in_head,
// out_row, out_head. Grid (1, rows * heads, 1), width 256.
kernel void q35_rmsnorm_f32(device const B *x, device const B *w, device B *out,
                            Q35_P, Q35_GROUP, Q35_TID, Q35_SG, Q35_LANE) {
  uint n = p[0], heads = p[2];
  float eps = as_type<float>(p[1]);
  uint row = g.y / heads, head = g.y % heads;
  device const B *xr = x + ulong(row) * p[3] + ulong(head) * p[4];
  device B *o = out + ulong(row) * p[5] + ulong(head) * p[6];
  float sq = 0.0f;
  for (uint c = tid; c < n; c += 256u) {
    float v = float(xr[c]);
    sq = fma(v, v, sq);
  }
  threadgroup float sm[8];
  float inv = rsqrt(q35_tg_sum(sq, sm, sg, lane, 8u) / float(n) + eps);
  for (uint c = tid; c < n; c += 256u)
    o[c] = B(float(xr[c]) * inv * (1.0f + float(w[c])));
}

// ---- Residual add, then the F32 offset RMSNorm ---------------------------------
// sum = bf16(x + r); normed = bf16(sum * rsqrt(mean(sum^2) + eps) * (1 + w)),
// F32 weight, one rounding. sum must not alias x or r.
// p: H, eps_bits. Grid (1, rows, 1), width 256.
kernel void q35_add_rmsnorm_f32(device const B *x, device const B *r,
                                device const B *w, device B *sum,
                                device B *normed, Q35_P, Q35_GROUP, Q35_TID,
                                Q35_SG, Q35_LANE) {
  uint H = p[0];
  float eps = as_type<float>(p[1]);
  ulong base = ulong(g.y) * H;
  float sq = 0.0f;
  for (uint c = tid; c < H; c += 256u) {
    float v = q35_bf(float(x[base + c]) + float(r[base + c]));
    sum[base + c] = B(v);
    sq = fma(v, v, sq);
  }
  threadgroup float sm[8];
  float inv = rsqrt(q35_tg_sum(sq, sm, sg, lane, 8u) / float(H) + eps);
  for (uint c = tid; c < H; c += 256u) {
    float v = q35_bf(float(x[base + c]) + float(r[base + c]));
    normed[base + c] = B(v * inv * (1.0f + float(w[c])));
  }
}

// BF16 addmm with a single rounding in the epilogue. p: K, N, M, w_row, y_row, y_col.
kernel void q35_linear_bias_range(device const B *x, device const B *w,
                                   device const B *bias, device B *y,
                                   Q35_P, Q35_GROUP, Q35_SG, Q35_LANE) {
  uint K = p[0], N = p[1], M = p[2];
  uint col0 = g.x * 8u + sg * 2u;
  uint row0 = g.y * 8u;
  uint rows = min(8u, M > row0 ? M - row0 : 0u);
  if (!rows || col0 >= N)
    return;
  bool has1 = (col0 + 1u) < N;
  device const B *wr0 = w + ulong(p[3] + col0) * K;
  device const B *wr1 = has1 ? (wr0 + K) : wr0;
  float a0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float a1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint k = lane * 8u; k < K; k += 256u) {
    float4 u0 = float4(*(device const B4 *)(wr0 + k));
    float4 u1 = float4(*(device const B4 *)(wr0 + k + 4u));
    float4 v0 = float4(*(device const B4 *)(wr1 + k));
    float4 v1 = float4(*(device const B4 *)(wr1 + k + 4u));
    for (uint r = 0; r < rows; ++r) {
      device const B *xr = x + ulong(row0 + r) * K + k;
      float4 x0 = float4(*(device const B4 *)(xr));
      float4 x1 = float4(*(device const B4 *)(xr + 4u));
      a0[r] = fma(x0.x, u0.x, fma(x0.y, u0.y, fma(x0.z, u0.z, fma(x0.w, u0.w,
              fma(x1.x, u1.x, fma(x1.y, u1.y, fma(x1.z, u1.z, fma(x1.w, u1.w, a0[r]))))))));
      a1[r] = fma(x0.x, v0.x, fma(x0.y, v0.y, fma(x0.z, v0.z, fma(x0.w, v0.w,
              fma(x1.x, v1.x, fma(x1.y, v1.y, fma(x1.z, v1.z, fma(x1.w, v1.w, a1[r]))))))));
    }
  }
  for (uint r = 0; r < rows; ++r) {
    float s0 = simd_sum(a0[r]), s1 = simd_sum(a1[r]);
    if (!lane) {
      device B *yr = y + ulong(row0 + r) * p[4] + p[5];
      yr[col0] = B(s0 + float(bias[col0]));
      if (has1)
        yr[col0 + 1u] = B(s1 + float(bias[col0 + 1u]));
    }
  }
}

// Sabi-Noema 1.5 LoopRes. The manifest fixes width 5120, 8 heads, rank
// 128 and nine sites. Attention is across depth, independently per token.
// Keep the router math in float, including both low-rank projections.
kernel void q35_lr_save(device const B *x, device B *bank, device float *inv,
                        Q35_P, Q35_GROUP, Q35_LANE) {
  uint row = p[0] * p[1] + g.x;
  float sum = 0;
  for (uint j = lane; j < 5120; j += 32) {
    B a = x[g.x * 5120 + j];
    bank[row * 5120 + j] = a;
    sum += float(a) * float(a);
  }
  sum = simd_sum(sum);
  if (!lane)
    inv[row] = rsqrt(sum / 5120.0f + as_type<float>(p[2]));
}

kernel void q35_lr_down(device const B *x, device const float *inv,
                        device const B *norm, device const B *a,
                        device float *low, Q35_P, Q35_GROUP, Q35_SG, Q35_LANE) {
  uint i = g.x * 4 + sg;
  float scale = inv[p[0] * p[1] + g.y], dot = 0;
  for (uint j = lane; j < 5120; j += 32) {
    float v = float(x[g.y * 5120 + j]) * scale * (1.0f + float(norm[j]));
    dot += v * float(a[i * 5120 + j]);
  }
  dot = simd_sum(dot);
  if (!lane)
    low[g.y * 128 + i] = dot * q35_sigmoid(dot);
}

kernel void q35_lr_up(device const float *low, device const B *b,
                      device const B *pseudo, device float *query,
                      Q35_P, Q35_GROUP, Q35_SG, Q35_LANE) {
  uint i = g.x * 4 + sg;
  float dot = 0;
  for (uint j = lane; j < 128; j += 32)
    dot += low[g.y * 128 + j] * float(b[i * 128 + j]);
  dot = simd_sum(dot);
  if (!lane)
    query[g.y * 5120 + i] = dot + float(pseudo[p[0] * 5120 + i]);
}

kernel void q35_lr_mix(device const B *bank, device const float *inv,
                       device const B *norm, device const B *keys,
                       device const B *bias, device const float *query,
                       device B *out, Q35_P, Q35_GROUP, Q35_LANE) {
  uint site = p[0], rows = p[1], n = 9 + site;
  float scores[17], peak = -INFINITY;
  for (uint k = 0; k < n; ++k) {
    uint row = k * rows + g.y;
    float dot = 0;
    for (uint j = lane; j < 640; j += 32) {
      uint i = g.x * 640 + j;
      float key = float(bank[row * 5120 + i]) * inv[row] * (1.0f + float(norm[i]));
      key += float(keys[k * 5120 + i]);
      dot += query[g.y * 5120 + i] * key;
    }
    // Relative bias indexes the pass lag. The prelude has a dedicated slot.
    uint rel = k == 0 ? 0 : (k <= 8 ? k + 8 : k - 8);
    scores[k] = simd_sum(dot) * rsqrt(640.0f) +
                float(bias[(site * 8 + g.x) * 25 + rel]);
    peak = max(peak, scores[k]);
  }
  float total = 0;
  for (uint k = 0; k < n; ++k) {
    scores[k] = exp(scores[k] - peak);
    total += scores[k];
  }
  for (uint j = lane; j < 640; j += 32) {
    uint i = g.y * 5120 + g.x * 640 + j;
    float value = 0;
    for (uint k = 0; k < n; ++k)
      value += (scores[k] / total) * float(bank[k * rows * 5120 + i]);
    out[i] = B(value);
  }
}

// ---- Qwen3-Next fused GDN projection unpack -----------------------------------
// Unpacks in_proj_qkvz [rows, Hk * (2*Dk + 2*r*Dv)] per key-head group into
// qkv [rows, 2*Hk*Dk + Hv*Dv] ([q, k, v]) and z [rows, Hv*Dv], where r = Hv/Hk.
// p: Hk, Dk, r, Dv. Grid ((Hk * (2*Dk + 2*r*Dv) + 255) / 256, rows, 1), width 256.
kernel void q35_split_qkvz(device const B *in, device B *qkv, device B *z,
                           Q35_P, Q35_GROUP, Q35_TID) {
  uint Hk = p[0], Dk = p[1], r = p[2], Dv = p[3];
  uint vd_grp = r * Dv, gstride = 2u * Dk + 2u * vd_grp, total = Hk * gstride;
  uint c = g.x * 256u + tid;
  if (c >= total)
    return;
  uint row = g.y, hk = c / gstride, off = c % gstride;
  uint key_dim = Hk * Dk, vd = Hk * vd_grp, cd = 2u * key_dim + vd;
  B val = in[ulong(row) * total + c];
  if (off < Dk)
    qkv[ulong(row) * cd + hk * Dk + off] = val;
  else if (off < 2u * Dk)
    qkv[ulong(row) * cd + key_dim + hk * Dk + (off - Dk)] = val;
  else if (off < 2u * Dk + vd_grp)
    qkv[ulong(row) * cd + 2u * key_dim + hk * vd_grp + (off - 2u * Dk)] = val;
  else
    z[ulong(row) * vd + hk * vd_grp + (off - 2u * Dk - vd_grp)] = val;
}

// Unpacks in_proj_ba [rows, Hk * 2 * r] per key-head group (beta then alpha)
// into b [rows, Hv] and a [rows, Hv].
// p: Hk, r. Grid ((2*Hk*r + 255) / 256, rows, 1), width 256.
kernel void q35_split_ba(device const B *in, device B *b, device B *a,
                         Q35_P, Q35_GROUP, Q35_TID) {
  uint Hk = p[0], r = p[1], Hv = Hk * r, total = 2u * Hv;
  uint c = g.x * 256u + tid;
  if (c >= total)
    return;
  uint row = g.y, hk = c / (2u * r), off = c % (2u * r);
  B val = in[ulong(row) * total + c];
  if (off < r)
    b[ulong(row) * Hv + hk * r + off] = val;
  else
    a[ulong(row) * Hv + hk * r + (off - r)] = val;
}
