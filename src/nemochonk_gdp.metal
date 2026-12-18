// NemoChonk gated DeltaProduct (GDP) mixer kernels (prefix ncg_), driven by
// the emit helpers in src/nemochonk_gdp.c (docs/nemochonk.md#gdp-mixer-on-metal-srcnemochonk_gdp).
//
// Per block and token, after the q4g64/q8g64 projections (q35_affine_linear):
//   conv  = silu(depthwise causal conv, width K, over cat(q, k, v))
//   q, k_j = l2norm(.) (eps 1e-6 inside the sum), q also times Dk^-1/2
//   decay = exp(-exp(A_log) * softplus(a + dt_bias)), beta_j = sigmoid(b_j)
//   S = decay * S; for j < J: S += beta_j (v_j - S k_j) k_j^T; y = S q
//   out = bf16(rmsnorm(y * silu(z)) per head of Dv * o_norm)
// Layouts are head-major: k [H, J, Dk], v [H, J, Dv], beta [H, J].
// Activations are BF16 between kernels; the state, y and everything inside a
// kernel are F32. Rows of S are independent, so one group of eight lanes owns
// one value row (16 key channels per lane) and keeps it in registers over all
// tokens. Dk is fixed at 128. Parameters are eight words at buffer(15).
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

typedef bfloat B;
typedef vec<B, 4> B4;

#define NCG_P constant uint *p [[buffer(15)]]
#define NCG_GROUP uint3 g [[threadgroup_position_in_grid]]
#define NCG_TID uint tid [[thread_index_in_threadgroup]]
#define NCG_SG uint sg [[simdgroup_index_in_threadgroup]]
#define NCG_LANE uint lane [[thread_index_in_simdgroup]]
#define NCG_GLOBAL uint i [[thread_position_in_grid]]

constant constexpr uint NCG_DK = 128;
constant constexpr uint NCG_CHUNK = 8; // tokens staged per prefill step
constant constexpr uint NCG_MAX_J = 4;

static inline float ncg_sigmoid(float x) {
  return x >= 0.0f ? 1.0f / (1.0f + precise::exp(-x))
                   : precise::exp(x) / (1.0f + precise::exp(x));
}

// torch.nn.functional.softplus (threshold 20) without log1p: for small
// exp(-|x|) the series term keeps the relative accuracy log(1 + e) loses.
static inline float ncg_softplus(float x) {
  if (x > 20.0f)
    return x;
  float e = precise::exp(-fabs(x));
  float one = 1.0f + e;
  float tail = one == 1.0f ? e : e * (precise::log(one) / (one - 1.0f));
  return max(x, 0.0f) + tail;
}

// Sum over the eight lanes of one value row (lanes 8r .. 8r + 7).
static inline float ncg_row_sum(float v) {
  v += simd_shuffle_xor(v, 1);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 4);
  return v;
}

// ---- Causal depthwise convolution + SiLU -------------------------------------
// x: [rows, x_row] BF16 (channel c at c); prior, next: [K - 1, C] BF16 (the
// previous K - 1 inputs, oldest first; may be the same buffer); w: [C, K]
// (tap K - 1 on the current row); y: [rows, C] BF16. With capture, ckpt
// [rows, K - 1, C] receives the window after each row (rollback).
// p: rows, C, x_row, capture, K. Grid ((C + 255) / 256, 1, 1), width 256.
kernel void ncg_conv(device const B *x, device const B *prior,
                     device const B *w, device B *y, device B *next,
                     device B *ckpt, NCG_P, NCG_GLOBAL) {
  uint rows = p[0], C = p[1], xs = p[2], capture = p[3], K = p[4];
  if (i >= C)
    return;
  float win[8], wt[8];
  for (uint k = 0; k < 8u; ++k) {
    wt[k] = k < K ? float(w[ulong(i) * K + k]) : 0.0f;
    win[k] = k + 1u < K ? float(prior[ulong(k) * C + i]) : 0.0f;
  }
  for (uint t = 0; t < rows; ++t) {
    win[K - 1u] = float(x[ulong(t) * xs + i]);
    float s = 0.0f;
    for (uint k = 0; k < K; ++k)
      s = fma(wt[k], win[k], s);
    y[ulong(t) * C + i] = B(s * ncg_sigmoid(s));
    for (uint k = 0; k + 1u < K; ++k)
      win[k] = win[k + 1u];
    if (capture)
      for (uint k = 0; k + 1u < K; ++k)
        ckpt[(ulong(t) * (K - 1u) + k) * C + i] = B(win[k]);
  }
  for (uint k = 0; k + 1u < K; ++k)
    next[ulong(k) * C + i] = B(win[k]);
}

// Gates of one token for head h: decay (j = 0) or beta_{j - 1}.
static inline float ncg_gate(device const B *ab, uint ab_row, uint t, uint H,
                             uint J, uint h, uint j, float rate, float bias) {
  device const B *r = ab + ulong(t) * ab_row;
  if (!j)
    return precise::exp(-rate * ncg_softplus(float(r[h]) + bias));
  return ncg_sigmoid(float(r[H + h * J + j - 1u]));
}

// One token of one value row: decay, J Householder steps, readout. s holds
// keys 4 * part + 32 * n + (0..3) for n < 4; k(j, n) and q(n) give the same
// slices of the normalized vectors.
#define NCG_STEP(DECAY, BETA, KEY, VAL, QRY, OUT)                              \
  {                                                                            \
    float decay_ = (DECAY);                                                    \
    for (uint n = 0; n < 4u; ++n)                                              \
      s[n] *= decay_;                                                          \
    for (uint j = 0; j < J; ++j) {                                             \
      float d_ = 0.0f;                                                         \
      for (uint n = 0; n < 4u; ++n) {                                          \
        float4 kv_ = KEY(j, n);                                                \
        d_ = fma(s[n].x, kv_.x, d_);                                           \
        d_ = fma(s[n].y, kv_.y, d_);                                           \
        d_ = fma(s[n].z, kv_.z, d_);                                           \
        d_ = fma(s[n].w, kv_.w, d_);                                           \
      }                                                                        \
      float r_ = (float(VAL(j)) - ncg_row_sum(d_)) * (BETA(j));                \
      for (uint n = 0; n < 4u; ++n)                                            \
        s[n] = fma(KEY(j, n), float4(r_), s[n]);                               \
    }                                                                          \
    float o_ = 0.0f;                                                           \
    for (uint n = 0; n < 4u; ++n) {                                            \
      float4 qv_ = QRY(n);                                                     \
      o_ = fma(s[n].x, qv_.x, o_);                                             \
      o_ = fma(s[n].y, qv_.y, o_);                                             \
      o_ = fma(s[n].z, qv_.z, o_);                                             \
      o_ = fma(s[n].w, qv_.w, o_);                                             \
    }                                                                          \
    OUT = ncg_row_sum(o_);                                                     \
  }

// ---- Chunked prefill recurrence ----------------------------------------------
// conv: [rows, x_row] after ncg_conv (q at h * 128, k_j at H * 128 +
// (h * J + j) * 128, v_j at H * 128 * (1 + J) + (h * J + j) * Dv); ab:
// [rows, ab_row] BF16 (decay logits [H], then beta logits [H, J]); A_log,
// dt_bias: F32 [H]; prior, next: F32 state [H, Dv, 128] (may be the same
// buffer); y: F32 [rows, H, Dv].
// Each step stages NCG_CHUNK tokens of normalized q and k_j and their gates
// in threadgroup memory: simdgroup v normalizes vector v (0 = q, then k_j)
// once for the 16 value rows of the threadgroup, then each row scans the
// chunk. p: rows, H, Dv, J, x_row, ab_row.
// Grid (H, Dv / 16, 1), width 128 (four simdgroups of four rows).
kernel void ncg_prefill(device const B *conv, device const B *ab,
                        device const float *A_log, device const float *dt_bias,
                        device const float *prior, device float *next,
                        device float *y, NCG_P, NCG_GROUP, NCG_TID, NCG_SG,
                        NCG_LANE) {
  uint rows = p[0], H = p[1], Dv = p[2], J = p[3], xs = p[4], ab_row = p[5];
  uint h = g.x, part = lane % 8u, dv = g.y * 16u + sg * 4u + lane / 8u;
  threadgroup float4 tq[NCG_CHUNK][NCG_DK / 4];
  threadgroup float4 tk[NCG_CHUNK][NCG_MAX_J][NCG_DK / 4];
  threadgroup float tgate[NCG_CHUNK][NCG_MAX_J + 1];
  ulong at = (ulong(h) * Dv + dv) * NCG_DK + part * 4u;
  float4 s[4];
  for (uint n = 0; n < 4u; ++n)
    s[n] = *(device const float4 *)(prior + at + 32u * n);
  float rate = precise::exp(A_log[h]), bias = dt_bias[h];
  float qscale = rsqrt(float(NCG_DK));
  uint v0 = H * NCG_DK * (1u + J) + h * J * Dv + dv;
  for (uint c0 = 0; c0 < rows; c0 += NCG_CHUNK) {
    uint count = min(NCG_CHUNK, rows - c0);
    for (uint t = 0; t < count; ++t)
      for (uint v = sg; v <= J; v += 4u) {
        ulong off = ulong(c0 + t) * xs +
                    (v ? H * NCG_DK + (h * J + v - 1u) * NCG_DK : h * NCG_DK);
        float4 a = float4(*(device const B4 *)(conv + off + lane * 4u));
        float sq = fma(a.x, a.x, fma(a.y, a.y, fma(a.z, a.z, a.w * a.w)));
        float inv = rsqrt(simd_sum(sq) + 1e-6f);
        if (v)
          tk[t][v - 1u][lane] = a * inv;
        else
          tq[t][lane] = a * (inv * qscale);
      }
    if (tid < count * (J + 1u)) {
      uint t = tid / (J + 1u), j = tid % (J + 1u);
      tgate[t][j] = ncg_gate(ab, ab_row, c0 + t, H, J, h, j, rate, bias);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0; t < count; ++t) {
      device const B *vr = conv + ulong(c0 + t) * xs + v0;
#define K_(j, n) tk[t][j][part + 8u * n]
#define Q_(n) tq[t][part + 8u * n]
#define V_(j) vr[(j) * Dv]
#define BETA_(j) tgate[t][(j) + 1u]
      float o;
      NCG_STEP(tgate[t][0], BETA_, K_, V_, Q_, o)
#undef K_
#undef Q_
#undef V_
#undef BETA_
      if (!part)
        y[(ulong(c0 + t) * H + h) * Dv + dv] = o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint n = 0; n < 4u; ++n)
    *(device float4 *)(next + at + 32u * n) = s[n];
}

// ---- Decode / verify recurrence ----------------------------------------------
// Same buffers and results as ncg_prefill for a few rows (one decode token
// or a draft batch), without threadgroup memory: each simdgroup normalizes
// the vectors itself (eight-lane partial sums) and owns four value rows. With
// capture (p[6] bit 0), ckpt [rows, H, Dv, 128] F32 receives the state after
// each row, so a rejected draft suffix rolls back with ncg_copy.
// p: rows, H, Dv, J, x_row, ab_row, flags. Grid (H, Dv / 4, 1), width 32.
kernel void ncg_decode(device const B *conv, device const B *ab,
                       device const float *A_log, device const float *dt_bias,
                       device const float *prior, device float *next,
                       device float *y, device float *ckpt, NCG_P, NCG_GROUP,
                       NCG_LANE) {
  uint rows = p[0], H = p[1], Dv = p[2], J = p[3], xs = p[4], ab_row = p[5];
  bool capture = p[6] & 1u;
  uint h = g.x, part = lane % 8u, dv = g.y * 4u + lane / 8u;
  ulong at = (ulong(h) * Dv + dv) * NCG_DK + part * 4u;
  float4 s[4];
  for (uint n = 0; n < 4u; ++n)
    s[n] = *(device const float4 *)(prior + at + 32u * n);
  float rate = precise::exp(A_log[h]), bias = dt_bias[h];
  float qscale = rsqrt(float(NCG_DK));
  uint v0 = H * NCG_DK * (1u + J) + h * J * Dv + dv;
  for (uint t = 0; t < rows; ++t) {
    device const B *row = conv + ulong(t) * xs;
    float4 qv[4], kv[NCG_MAX_J][4];
    for (uint v = 0; v <= J; ++v) {
      device const B *src = row + (v ? H * NCG_DK + (h * J + v - 1u) * NCG_DK
                                      : h * NCG_DK) + part * 4u;
      float4 a[4];
      float sq = 0.0f;
      for (uint n = 0; n < 4u; ++n) {
        a[n] = float4(*(device const B4 *)(src + 32u * n));
        sq = fma(a[n].x, a[n].x, fma(a[n].y, a[n].y,
                 fma(a[n].z, a[n].z, fma(a[n].w, a[n].w, sq))));
      }
      float inv = rsqrt(ncg_row_sum(sq) + 1e-6f);
      for (uint n = 0; n < 4u; ++n) {
        if (v)
          kv[v - 1u][n] = a[n] * inv;
        else
          qv[n] = a[n] * (inv * qscale);
      }
    }
    float beta[NCG_MAX_J];
    for (uint j = 0; j < J; ++j)
      beta[j] = ncg_gate(ab, ab_row, t, H, J, h, j + 1u, rate, bias);
    device const B *vr = row + v0;
#define K_(j, n) kv[j][n]
#define Q_(n) qv[n]
#define V_(j) vr[(j) * Dv]
#define BETA_(j) beta[j]
    float o;
    NCG_STEP(ncg_gate(ab, ab_row, t, H, J, h, 0u, rate, bias), BETA_, K_, V_,
             Q_, o)
#undef K_
#undef Q_
#undef V_
#undef BETA_
    if (!part)
      y[(ulong(t) * H + h) * Dv + dv] = o;
    if (capture)
      for (uint n = 0; n < 4u; ++n)
        *(device float4 *)(ckpt + ulong(t) * H * Dv * NCG_DK + at + 32u * n) =
            s[n];
  }
  for (uint n = 0; n < 4u; ++n)
    *(device float4 *)(next + at + 32u * n) = s[n];
}

// ---- Output gate and grouped RMSNorm (Mamba2 style) -------------------------
// u = y * silu(z); out = bf16(u * rsqrt(mean(u^2) + eps) * o_norm) per head of
// Dv channels. y: F32 [rows, H, Dv]; z: BF16 [rows, z_row] (head h at h * Dv);
// o_norm: BF16 [H * Dv]; out: BF16 [rows, H * Dv].
// p: H, Dv, z_row, eps_bits. Grid (H, rows, 1), width 32. Dv <= 128.
kernel void ncg_gate_norm(device const float *y, device const B *z,
                          device const B *o_norm, device B *out, NCG_P,
                          NCG_GROUP, NCG_LANE) {
  uint H = p[0], Dv = p[1], zs = p[2];
  float eps = as_type<float>(p[3]);
  uint h = g.x, row = g.y;
  ulong base = (ulong(row) * H + h) * Dv;
  float u[4], sq = 0.0f;
  for (uint n = 0; n < 4u; ++n) {
    uint c = lane + 32u * n;
    if (c < Dv) {
      float zv = float(z[ulong(row) * zs + h * Dv + c]);
      u[n] = y[base + c] * (zv * ncg_sigmoid(zv));
      sq = fma(u[n], u[n], sq);
    } else {
      u[n] = 0.0f;
    }
  }
  float inv = rsqrt(simd_sum(sq) / float(Dv) + eps);
  for (uint n = 0; n < 4u; ++n) {
    uint c = lane + 32u * n;
    if (c < Dv)
      out[base + c] = B(u[n] * inv * float(o_norm[h * Dv + c]));
  }
}

// ---- Word copy (state restore) ----------------------------------------------
// dst[dst_off + i] = src[src_off + i] for i < count 32-bit words.
// p: count, src_off, dst_off. Grid ((count + 255) / 256, 1, 1), width 256.
kernel void ncg_copy(device const uint *src, device uint *dst, NCG_P,
                     NCG_GLOBAL) {
  if (i < p[0])
    dst[ulong(p[2]) + i] = src[ulong(p[1]) + i];
}
