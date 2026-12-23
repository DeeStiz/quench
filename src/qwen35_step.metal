// Qwen3.5 decode kernels (prefix q35_step_, src/qwen35_step.c): one row at a
// time, or a copied-draft verify block of up to eight rows. Prefill chunks use
// src/qwen35_ops.metal and src/qwen35_prefill.metal.
//
// A decode step is a long chain of short dispatches, and each link costs a
// barrier. So the small operations run inside the projections beside them:
//   - the projection that ends a block adds the residual and leaves what the
//     next norm needs: the new residual times the norm's weight (`scaled`) and
//     the sum of squares of every 16 channels (`squares`);
//   - a projection that starts a block multiplies its result by the reciprocal
//     RMS from `squares`, which is the product of the normalized row;
//   - the convolution, the SiLU gate of the MLP, the gated norm after the
//     recurrence and the attention output gate each run in the kernel that
//     produces their input.
//
// Rounding: activations are stored as BF16 between kernels, and F32 inside
// them. A packed weight is rebuilt to F16, which rounds it eight times finer
// than the BF16 of the prefill kernels and takes no more registers.
//
// A row's arithmetic does not depend on the other rows of its dispatch, and
// the _rows variants perform the one-row kernels' operations in the same
// order, so a verified row has the bits of the one-row step it stands for.
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

typedef bfloat B;
typedef vec<B, 4> B4;

#define STEP_P constant uint *p [[buffer(15)]]
#define STEP_SG uint sg [[simdgroup_index_in_threadgroup]]
#define STEP_LANE uint lane [[thread_index_in_simdgroup]]

// Rows of a verify block, and channels per entry of `squares`.
#define STEP_ROWS 8u
#define STEP_SPAN 16u

static inline float step_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float step_silu(float x) { return x / (1.0f + exp(-x)); }

// A norm weight; HF exports store it minus one (offset).
static inline float step_weight(device const B *w, uint n, bool offset) {
  float v = float(w[n]);
  return offset ? float(B(1.0f + v)) : v;
}

// 1 / RMS of one row of n channels from its sums of squares.
static inline float step_inverse(device const float *squares, uint row, uint n,
                                 float eps, uint lane) {
  uint count = n / STEP_SPAN;
  device const float *s = squares + row * count;
  float4 t = 0.0f;
  for (uint i = lane * 4u; i < count; i += 128u)
    t += *(device const float4 *)(s + i);
  return rsqrt(simd_sum((t.x + t.y) + (t.z + t.w)) / float(n) + eps);
}

// ---- Row times column products ----------------------------------------------
// One weight column of K channels: BITS 4 or 8, MLX affine codes with a scale
// and bias per group; BITS 0, BF16. `first` is where the column starts, in
// words of `code` (BF16: in runs of 4 channels), so 32 bits reach 16 GiB. One
// offset takes a register where three pointers take six, and the sums of a
// verify block need them.
struct step_column {
  device const uint *code;
  device const B *scale, *bias;
  uint first;
};

template <uint BITS>
static inline step_column step_column_at(device const uint *w,
                                         device const B *scales,
                                         device const B *biases, uint n,
                                         uint K) {
  return {w, scales, biases, n * (K / (BITS ? 32u / BITS : 4u))};
}

template <uint BITS> struct step_vector { typedef half4 type; };
template <> struct step_vector<0u> { typedef B4 type; };

// The 4 * V channels of a column from channel `at`, which share a group.
template <uint BITS, uint V, typename W>
static inline void step_weights(step_column c, uint at, uint shift,
                                thread W (&v)[V]) {
  if constexpr (BITS == 0u) {
    device const B4 *w = (device const B4 *)c.code + (c.first + at / 4u);
#pragma clang loop unroll(full)
    for (uint i = 0; i < V; ++i)
      v[i] = w[i];
  } else if constexpr (BITS == 4u) {
    uint word = c.first + at / 8u, group = word >> (shift - 3u);
    float4 s = float(c.scale[group]), b = float(c.bias[group]);
    uint2 w = V == 4u ? *(device const uint2 *)(c.code + word)
                      : uint2(c.code[word], 0u);
#pragma clang loop unroll(full)
    for (uint i = 0; i < V; ++i) {
      uint4 shifts = uint4(0, 4, 8, 12) + 16u * (i & 1u);
      v[i] = W(fma(float4((uint4(w[i / 2u]) >> shifts) & 15u), s, b));
    }
  } else {
    uint word = c.first + at / 4u, group = word >> (shift - 2u);
    float4 s = float(c.scale[group]), b = float(c.bias[group]);
    uint4 w = V == 4u ? uint4(*(device const packed_uint4 *)(c.code + word))
                      : uint4(*(device const uint2 *)(c.code + word), 0u, 0u);
#pragma clang loop unroll(full)
    for (uint i = 0; i < V; ++i)
      v[i] = W(fma(float4((uint4(w[i]) >> uint4(0, 8, 16, 24)) & 255u), s, b));
  }
}

// This lane's share of x[r, :] . column for every row and column: the products
// of channels 16l .. 16l + 15 of every 512, added in order. One row reads the
// 16 at once; a verify block reads 8 at a time, because its sums need the
// registers. ROWS is a constant for the same reason: a shorter block repeats
// its last row, and the caller drops the copies.
template <uint BITS, uint ROWS, uint COLS>
static inline void step_dots(device const B *x,
                             thread const step_column (&w)[COLS], uint K,
                             uint group, uint rows, uint lane,
                             thread float (&sum)[ROWS][COLS]) {
  constexpr uint V = ROWS == 1u ? 4u : 2u;
  uint shift = ctz(group);
#pragma clang loop unroll(full)
  for (uint r = 0; r < ROWS; ++r)
#pragma clang loop unroll(full)
    for (uint n = 0; n < COLS; ++n)
      sum[r][n] = 0.0f;
  for (uint at = lane * 16u; at < K;
       at += ROWS > 1u && !(at & 8u) ? 8u : 512u - (at & 8u)) {
    typename step_vector<BITS>::type c[COLS][V];
#pragma clang loop unroll(full)
    for (uint n = 0; n < COLS; ++n)
      step_weights<BITS>(w[n], at, shift, c[n]);
#pragma clang loop unroll(full)
    for (uint r = 0; r < ROWS; ++r) {
      device const B4 *xr =
          (device const B4 *)(x + ulong(min(r, rows - 1u)) * K + at);
      float4 v[V];
#pragma clang loop unroll(full)
      for (uint i = 0; i < V; ++i)
        v[i] = float4(xr[i]);
#pragma clang loop unroll(full)
      for (uint n = 0; n < COLS; ++n) {
        float s = sum[r][n];
#pragma clang loop unroll(full)
        for (uint i = 0; i < V; ++i) {
          s = fma(v[i].x, float(c[n][i].x), s);
          s = fma(v[i].y, float(c[n][i].y), s);
          s = fma(v[i].z, float(c[n][i].z), s);
          s = fma(v[i].w, float(c[n][i].w), s);
        }
        sum[r][n] = s;
      }
    }
  }
}

// ---- Norm on its own ----------------------------------------------------------
// scaled = bf16(x * w) and squares for a residual no projection has just
// written: the embeddings and LoopRes output. p: H, offset.
// Grid (H / 16, rows, 1), width 32.
kernel void q35_step_norm(device const B *x, device const B *w,
                          device B *scaled, device float *squares, STEP_P,
                          uint3 g [[threadgroup_position_in_grid]],
                          STEP_LANE) {
  uint H = p[0], n = g.x * STEP_SPAN + lane;
  float q = 0.0f;
  if (lane < STEP_SPAN) {
    float v = float(x[ulong(g.y) * H + n]);
    scaled[ulong(g.y) * H + n] = B(v * step_weight(w, n, p[1]));
    q = v * v;
  }
  q = simd_sum(q);
  if (!lane)
    squares[g.y * (H / STEP_SPAN) + g.x] = q;
}

// ---- Projection of a normalized row -------------------------------------------
// y[r, n] = bf16(inverse RMS * scaled[r, :] . W[n, :]).
// p: K, N, rows, group, eps_bits. COLS columns per SIMD group; N is any count.
// Grid (N / (COLS * SIMD groups), 1, 1), rounded up.
template <uint BITS, uint ROWS, uint COLS>
static inline void step_project(device const B *x, device const float *squares,
                                device const uint *w, device const B *scales,
                                device const B *biases, device B *y,
                                constant uint *p, uint index, uint lane) {
  uint K = p[0], N = p[1], rows = ROWS == 1u ? 1u : p[2];
  uint first = index * COLS;
  if (first >= N)
    return;
  step_column c[COLS];
#pragma clang loop unroll(full)
  for (uint n = 0; n < COLS; ++n)
    c[n] = step_column_at<BITS>(w, scales, biases, min(first + n, N - 1u), K);
  float sum[ROWS][COLS];
  step_dots<BITS, ROWS, COLS>(x, c, K, p[3], rows, lane, sum);
#pragma clang loop unroll(full)
  for (uint r = 0; r < ROWS; ++r) {
    float inv = step_inverse(squares, min(r, rows - 1u), K,
                             as_type<float>(p[4]), lane);
#pragma clang loop unroll(full)
    for (uint n = 0; n < COLS; ++n) {
      float v = simd_sum(sum[r][n]) * inv;
      if (lane == n && r < rows && first + n < N)
        y[ulong(r) * N + first + n] = B(v);
    }
  }
}

// ---- SiLU-gated MLP inputs ------------------------------------------------------
// y = bf16(silu(gate) * up), both projections of the same normalized row.
// p as q35_step_project. OUT outputs per SIMD group.
template <uint BITS, uint ROWS, uint OUT>
static inline void step_glu(device const B *x, device const float *squares,
                            device const uint *gw, device const B *gs,
                            device const B *gb, device const uint *uw,
                            device const B *us, device const B *ub, device B *y,
                            constant uint *p, uint index, uint lane) {
  uint K = p[0], N = p[1], rows = ROWS == 1u ? 1u : p[2];
  uint first = index * OUT;
  if (first >= N)
    return;
  step_column c[2u * OUT];
#pragma clang loop unroll(full)
  for (uint n = 0; n < OUT; ++n) {
    c[n] = step_column_at<BITS>(gw, gs, gb, first + n, K);
    c[OUT + n] = step_column_at<BITS>(uw, us, ub, first + n, K);
  }
  float sum[ROWS][2u * OUT];
  step_dots<BITS, ROWS, 2u * OUT>(x, c, K, p[3], rows, lane, sum);
#pragma clang loop unroll(full)
  for (uint r = 0; r < ROWS; ++r) {
    float inv = step_inverse(squares, min(r, rows - 1u), K,
                             as_type<float>(p[4]), lane);
#pragma clang loop unroll(full)
    for (uint n = 0; n < OUT; ++n) {
      float gate = simd_sum(sum[r][n]) * inv;
      float up = simd_sum(sum[r][OUT + n]) * inv;
      if (lane == n && r < rows)
        y[ulong(r) * N + first + n] = B(step_silu(gate) * up);
    }
  }
}

// ---- Projection onto the residual -------------------------------------------------
// h[r, n] = bf16(h[r, n] + x[r, :] . W[n, :]), then for the next norm
// scaled = bf16(h * w) and squares. p: K, N, rows, group, flags (1: offset
// norm weights, 2: a norm follows). 16 columns per threadgroup, whose SIMD
// groups then share out the rows. Grid (N / 16, 1, 1).
template <uint BITS, uint ROWS, uint COLS>
static inline void step_residual(device const B *x, device const uint *w,
                                 device const B *scales, device const B *biases,
                                 device const B *norm, device B *h,
                                 device B *scaled, device float *squares,
                                 constant uint *p, uint g, uint sg, uint sgs,
                                 uint lane,
                                 threadgroup float (&part)[ROWS][STEP_SPAN]) {
  uint K = p[0], N = p[1], rows = ROWS == 1u ? 1u : p[2], flags = p[4];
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
      uint n = g * STEP_SPAN + lane;
      ulong at = ulong(r) * N + n;
      float v = float(B(float(h[at]) + part[r][lane]));
      h[at] = B(v);
      if (flags & 2u)
        scaled[at] = B(v * step_weight(norm, n, flags & 1u));
      q = v * v;
    }
    q = simd_sum(q);
    if (!lane && (flags & 2u))
      squares[r * (N / STEP_SPAN) + g] = q;
  }
}

// ---- GatedDeltaNet: projection, causal depthwise convolution, SiLU ------------------
// v = bf16(inverse RMS * scaled . W) is the new row of the convolution window;
// y = bf16(silu(conv(window))) and the state keeps the last taps - 1 rows
// (src/qwen35_ops.metal, q35_conv_silu). A verify block also stores v, from
// which a rollback rebuilds the state.
// p: K, C, rows, group, eps_bits, taps (<= 8).
template <uint BITS, uint ROWS, uint COLS>
static inline void step_conv(device const B *x, device const float *squares,
                             device const uint *w, device const B *scales,
                             device const B *biases, device const B *taps,
                             device B *state, device B *y, device B *save,
                             constant uint *p, uint index, uint lane) {
  uint K = p[0], C = p[1], rows = ROWS == 1u ? 1u : p[2], T = p[5];
  uint first = index * COLS;
  if (first >= C)
    return;
  step_column c[COLS];
#pragma clang loop unroll(full)
  for (uint n = 0; n < COLS; ++n)
    c[n] = step_column_at<BITS>(w, scales, biases, first + n, K);
  float sum[ROWS][COLS], v[ROWS];
  step_dots<BITS, ROWS, COLS>(x, c, K, p[3], rows, lane, sum);
#pragma clang loop unroll(full)
  for (uint r = 0; r < ROWS; ++r) {
    float inv = step_inverse(squares, min(r, rows - 1u), K,
                             as_type<float>(p[4]), lane);
    v[r] = 0.0f;
#pragma clang loop unroll(full)
    for (uint n = 0; n < COLS; ++n) {
      float s = simd_sum(sum[r][n]) * inv;
      v[r] = lane == n ? float(B(s)) : v[r];
    }
  }
  if (lane >= COLS)
    return;
  uint n = first + lane;
  float window[8], weight[8];
  for (uint k = 0; k < T; ++k) {
    weight[k] = float(taps[ulong(n) * T + k]);
    window[k] = k + 1u < T ? float(state[ulong(k) * C + n]) : 0.0f;
  }
  for (uint r = 0; r < rows; ++r) {
    window[T - 1u] = v[r];
    float s = 0.0f;
    for (uint k = 0; k < T; ++k)
      s = fma(weight[k], window[k], s);
    y[ulong(r) * C + n] = B(step_silu(s));
    if (ROWS > 1u)
      save[ulong(r) * C + n] = B(v[r]);
    for (uint k = 0; k + 1u < T; ++k)
      window[k] = window[k + 1u];
  }
  for (uint k = 0; k + 1u < T; ++k)
    state[ulong(k) * C + n] = B(window[k]);
}

#define STEP_WEIGHTS                                                           \
  device const uint *w, device const B *scales, device const B *biases
#define STEP_PROJECT(NAME, BITS, ROWS, COLS)                                   \
  kernel void q35_step_project_##NAME(                                         \
      device const B *x, device const float *squares, STEP_WEIGHTS,            \
      device B *y, STEP_P, uint g [[threadgroup_position_in_grid]], STEP_SG,   \
      uint sgs [[simdgroups_per_threadgroup]], STEP_LANE) {                    \
    step_project<BITS, ROWS, COLS>(x, squares, w, scales, biases, y, p,        \
                                   g * sgs + sg, lane);                        \
  }
#define STEP_GLU(NAME, BITS, ROWS, OUT)                                        \
  kernel void q35_step_glu_##NAME(                                             \
      device const B *x, device const float *squares, STEP_WEIGHTS,            \
      device const uint *uw, device const B *us, device const B *ub,           \
      device B *y, STEP_P, uint g [[threadgroup_position_in_grid]], STEP_SG,   \
      uint sgs [[simdgroups_per_threadgroup]], STEP_LANE) {                    \
    step_glu<BITS, ROWS, OUT>(x, squares, w, scales, biases, uw, us, ub, y, p, \
                              g * sgs + sg, lane);                             \
  }
#define STEP_RESIDUAL(NAME, BITS, ROWS, COLS)                                  \
  kernel void q35_step_residual_##NAME(                                        \
      device const B *x, STEP_WEIGHTS, device const B *norm, device B *h,      \
      device B *scaled, device float *squares, STEP_P,                         \
      uint g [[threadgroup_position_in_grid]], STEP_SG,                        \
      uint sgs [[simdgroups_per_threadgroup]], STEP_LANE) {                    \
    threadgroup float part[ROWS][STEP_SPAN];                                   \
    step_residual<BITS, ROWS, COLS>(x, w, scales, biases, norm, h, scaled,     \
                                    squares, p, g, sg, sgs, lane, part);       \
  }
#define STEP_CONV(NAME, BITS, ROWS, COLS)                                      \
  kernel void q35_step_conv_##NAME(                                            \
      device const B *x, device const float *squares, STEP_WEIGHTS,            \
      device const B *taps, device B *state, device B *y, device B *save,      \
      STEP_P, uint g [[threadgroup_position_in_grid]], STEP_SG,                \
      uint sgs [[simdgroups_per_threadgroup]], STEP_LANE) {                    \
    step_conv<BITS, ROWS, COLS>(x, squares, w, scales, biases, taps, state, y, \
                                save, p, g * sgs + sg, lane);                  \
  }

#define STEP_FORMAT(NAME, BITS)                                                \
  STEP_PROJECT(NAME, BITS, 1, 2)                                               \
  STEP_GLU(NAME, BITS, 1, 1)                                                   \
  STEP_RESIDUAL(NAME, BITS, 1, 2)                                              \
  STEP_CONV(NAME, BITS, 1, 2)                                                  \
  STEP_PROJECT(NAME##_rows, BITS, STEP_ROWS, 4)                                \
  STEP_GLU(NAME##_rows, BITS, STEP_ROWS, 2)                                    \
  STEP_RESIDUAL(NAME##_rows, BITS, STEP_ROWS, 4)                               \
  STEP_CONV(NAME##_rows, BITS, STEP_ROWS, 4)
STEP_FORMAT(q4, 4)
STEP_FORMAT(q8, 8)
STEP_FORMAT(bf16, 0)

// ---- GatedDeltaNet: recurrence and gated norm -----------------------------------------
// One value head per threadgroup (128 value rows of 128 key channels, eight
// value rows at a time in each SIMD group's registers), as q35_gdn_recur in
// src/qwen35_ops.metal but with F32 between the operations:
//   q = q / |q| * 128^-0.5, k = k / |k|
//   g = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b)
//   S = S * g; S += k * ((v - S k) * beta); y = S q
//   out = bf16(silu(z) * w * y / rms(y))
// conv [rows, (2 Hk + Hv) * 128] holds q, k and v; z and out [rows, Hv * 128].
// p: rows, Hk, Hv, eps_qk_bits, eps_bits. Grid (Hv, 1, 1), width 256.
kernel void q35_step_recur(device const B *conv, device const B *a,
                           device const B *b, device const B *z,
                           device const float *A_log, device const B *dt_bias,
                           device const B *w, device float *state,
                           device B *out, STEP_P,
                           uint hv [[threadgroup_position_in_grid]], STEP_SG,
                           STEP_LANE) {
  threadgroup float4 y[STEP_ROWS][32];
  uint rows = p[0], Hk = p[1], Hv = p[2], hk = hv / (Hv / Hk);
  uint stride = (2u * Hk + Hv) * 128u;
  float eps = as_type<float>(p[3]) / 128.0f;
  float rate = exp(A_log[hv]), bias = float(dt_bias[hv]);
#pragma clang loop unroll(disable)
  for (uint pass = 0; pass < 2u; ++pass) {
    uint first = sg * 16u + pass * 8u;
    device float4 *st =
        (device float4 *)(state + (ulong(hv) * 128u + first) * 128u) + lane;
    float4 s[8];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
      s[i] = st[i * 32u];
    for (uint t = 0; t < rows; ++t) {
      device const B *row = conv + ulong(t) * stride;
      float4 q = float4(*(device const B4 *)(row + hk * 128u + lane * 4u));
      float4 k = float4(*(device const B4 *)(row + (Hk + hk) * 128u + lane * 4u));
      q *= rsqrt(simd_sum(dot(q, q)) * (1.0f / 128.0f) + eps) * (1.0f / 128.0f);
      k *= rsqrt(simd_sum(dot(k, k)) * (1.0f / 128.0f) + eps) * 0.088388347648f;
      float x = float(a[ulong(t) * Hv + hv]) + bias;
      float keep = exp(-rate * (max(x, 0.0f) + log(1.0f + exp(-fabs(x)))));
      float beta = step_sigmoid(float(b[ulong(t) * Hv + hv]));
      device const B4 *vr =
          (device const B4 *)(row + (2u * Hk + hv) * 128u + first);
      float4 v0 = float4(vr[0]), v1 = float4(vr[1]);
      float4 o[2];
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i) {
        s[i] *= keep;
        float v = i < 4u ? v0[i] : v1[i - 4u];
        float delta = (v - simd_sum(dot(s[i], k))) * beta;
        s[i] = fma(k, float4(delta), s[i]);
        o[i / 4u][i % 4u] = simd_sum(dot(s[i], q));
      }
      if (lane < 2u)
        y[t][first / 4u + lane] = o[lane];
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
      st[i * 32u] = s[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= rows)
    return;
  float4 v = y[sg][lane];
  float inv = rsqrt(simd_sum(dot(v, v)) * (1.0f / 128.0f) + as_type<float>(p[4]));
  ulong at = (ulong(sg) * Hv + hv) * 32u + lane;
  float4 zv = float4(((device const B4 *)z)[at]);
  float4 wv = float4(((device const B4 *)w)[lane]);
  ((device B4 *)out)[at] = B4(zv / (1.0f + exp(-zv)) * (wv * (v * inv)));
}

// ---- Attention: query and key norms, rotary embedding, cache append ---------------------
// Threadgroup i of a row: query head i < heads, then the row's key heads and
// value heads, 256 channels each. Queries and keys take RMSNorm, then the
// rotation of their first 64 channels (x[i], x[i + 32]) by
// position * theta^(-i / 32), rounded once. qp [rows, heads, 512] holds each
// head's query, then its output gate; q [rows, heads, 256]; caches [kv_heads,
// cap, 256]. With image input `positions` holds the packed positions of
// q35_mrope. p: heads, kv_heads, pos0, cap, log2_theta_bits, eps_bits, flags
// (1: offset norm weights, 2: image positions).
// Grid (heads + 2 * kv_heads, rows, 1), width 256.
kernel void q35_step_heads(device const B *qp, device const B *k,
                           device const B *v, device const B *q_norm,
                           device const B *k_norm, device const uint *positions,
                           device B *q, device B *k_cache, device B *v_cache,
                           STEP_P, uint3 g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], STEP_SG,
                           STEP_LANE) {
  uint heads = p[0], kvh = p[1], cap = p[3], row = g.y, pos = p[2] + row;
  bool query = g.x < heads;
  uint head = query ? g.x : (g.x - heads) % kvh;
  ulong slot = (ulong(head) * cap + pos) * 256u + tid;
  ulong from = (ulong(row) * kvh + head) * 256u + tid;
  if (g.x >= heads + kvh) {
    v_cache[slot] = v[from];
    return;
  }
  threadgroup float part[8], turn[64];
  float x = float(query ? qp[(ulong(row) * heads + head) * 512u + tid] : k[from]);
  float s = simd_sum(x * x);
  if (!lane)
    part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  s = 0.0f;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i)
    s += part[i];
  x *= rsqrt(s * (1.0f / 256.0f) + as_type<float>(p[5])) *
       step_weight(query ? q_norm : k_norm, tid, p[6] & 1u);
  if (tid < 64u)
    turn[tid] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 64u) {
    uint i = tid & 31u;
    float at = float(pos);
    if (p[6] & 2u) {
      uint packed = positions[row];
      at = float((packed & 0x3ffffu) + (i % 3u == 1u   ? (packed >> 18) & 127u
                                        : i % 3u == 2u ? packed >> 25
                                                       : 0u));
    }
    float angle = at * exp2(-(float(i) / 32.0f) * as_type<float>(p[4]));
    float c = cos(angle), n = sin(angle);
    x = tid < 32u ? turn[i] * c - turn[i + 32u] * n
                  : turn[i] * n + turn[i + 32u] * c;
  }
  if (query)
    q[(ulong(row) * heads + head) * 256u + tid] = B(x);
  else
    k_cache[slot] = B(x);
}

// ---- Attention over a shared key/value head ------------------------------------------------
// The G query heads of one key/value head are scored together, so each key
// and value is loaded once. The row's keys [0, pos0 + row] split into `spans`
// runs, one per SIMD group; a lane holds eight channels of every query head's
// query and weighted value sum. Keys go two at a time, with the softmax kept
// relative to the highest score so far. Records per query head: spans * 256
// sums, then a (peak, total) pair per span; a span without keys keeps
// STEP_LOWEST and zeros.
// p: pos0, spans, cap, heads, scale_bits.
// Grid (kv_heads, spans / SIMD groups, rows).
// Below every score, and finite: fast::exp promises nothing for infinities.
#define STEP_LOWEST -1e30f
static inline float step_score(float4 q0, float4 q1, float4 k0, float4 k1) {
  float4 d = fma(q0, k0, q1 * k1);
  return simd_sum((d.x + d.y) + (d.z + d.w));
}
template <uint G>
static inline void step_spans(device const B *q, device const B *k_cache,
                              device const B *v_cache, device float *rec,
                              constant uint *p, uint3 g, uint span, uint lane) {
  uint keys = p[0] + g.z + 1u, spans = p[1], cap = p[2], heads = p[3];
  float scale = as_type<float>(p[4]);
  uint first = uint(ulong(keys) * span / spans);
  uint last = uint(ulong(keys) * (span + 1u) / spans);
  uint head = g.z * heads + g.x * G, col = lane * 8u;
  float4 q0[G], q1[G], a0[G], a1[G];
  float peak[G], total[G];
#pragma clang loop unroll(full)
  for (uint h = 0; h < G; ++h) {
    device const B4 *qr = (device const B4 *)(q + ulong(head + h) * 256u + col);
    q0[h] = float4(qr[0]) * scale;
    q1[h] = float4(qr[1]) * scale;
    a0[h] = a1[h] = 0.0f;
    peak[h] = STEP_LOWEST;
    total[h] = 0.0f;
  }
  ulong base = (ulong(g.x) * cap + first) * 256u + col;
  device const B4 *kr = (device const B4 *)(k_cache + base);
  device const B4 *vr = (device const B4 *)(v_cache + base);
  uint t = first;
  for (; t + 1u < last; t += 2u, kr += 128, vr += 128) {
    float4 k0 = float4(kr[0]), k1 = float4(kr[1]);
    float4 v0 = float4(vr[0]), v1 = float4(vr[1]);
    float4 k2 = float4(kr[64]), k3 = float4(kr[65]);
    float4 v2 = float4(vr[64]), v3 = float4(vr[65]);
#pragma clang loop unroll(full)
    for (uint h = 0; h < G; ++h) {
      float s = step_score(q0[h], q1[h], k0, k1);
      float u = step_score(q0[h], q1[h], k2, k3);
      float next = max(max(peak[h], s), u), f = fast::exp(peak[h] - next);
      float e = fast::exp(s - next), i = fast::exp(u - next);
      total[h] = (total[h] * f + e) + i;
      a0[h] = fma(i, v2, fma(e, v0, a0[h] * f));
      a1[h] = fma(i, v3, fma(e, v1, a1[h] * f));
      peak[h] = next;
    }
  }
  if (t < last) {
    float4 k0 = float4(kr[0]), k1 = float4(kr[1]);
    float4 v0 = float4(vr[0]), v1 = float4(vr[1]);
#pragma clang loop unroll(full)
    for (uint h = 0; h < G; ++h) {
      float s = step_score(q0[h], q1[h], k0, k1);
      float next = max(peak[h], s);
      float f = fast::exp(peak[h] - next), e = fast::exp(s - next);
      total[h] = total[h] * f + e;
      a0[h] = fma(e, v0, a0[h] * f);
      a1[h] = fma(e, v1, a1[h] * f);
      peak[h] = next;
    }
  }
#pragma clang loop unroll(full)
  for (uint h = 0; h < G; ++h) {
    device float *dst = rec + ulong(head + h) * spans * 258u;
    device float4 *sums = (device float4 *)(dst + span * 256u + col);
    sums[0] = a0[h];
    sums[1] = a1[h];
    if (!lane)
      *(device float2 *)(dst + spans * 256u + span * 2u) =
          float2(peak[h], total[h]);
  }
}
#define STEP_SPANS(G)                                                          \
  kernel void q35_step_spans_##G(                                              \
      device const B *q, device const B *k_cache, device const B *v_cache,     \
      device float *rec, STEP_P, uint3 g [[threadgroup_position_in_grid]],     \
      STEP_SG, uint sgs [[simdgroups_per_threadgroup]], STEP_LANE) {           \
    step_spans<G>(q, k_cache, v_cache, rec, p, g, g.y * sgs + sg, lane);       \
  }
STEP_SPANS(2)
STEP_SPANS(4)
STEP_SPANS(6)

// Merge a query head's spans and apply its output gate:
// out = bf16(sigmoid(gate) * sum(e^(peak - highest) * sums) / total).
// p: spans, heads. Grid (heads, rows, 1), width 256.
kernel void q35_step_merge(device const float *rec, device const B *qp,
                           device B *out, STEP_P,
                           uint3 g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], STEP_SG,
                           STEP_LANE) {
  threadgroup float4 part[8][64];
  threadgroup float totals[8];
  uint spans = p[0], col = lane * 8u;
  ulong head = ulong(g.y) * p[1] + g.x;
  device const float *src = rec + head * spans * 258u;
  device const float2 *stats = (device const float2 *)(src + spans * 256u);
  float highest = STEP_LOWEST;
  for (uint i = lane; i < spans; i += 32u)
    highest = max(highest, stats[i].x);
  highest = simd_max(highest);
  float4 a0 = 0.0f, a1 = 0.0f;
  float total = 0.0f;
  for (uint i = sg; i < spans; i += 8u) {
    float2 s = stats[i];
    float e = fast::exp(s.x - highest);
    device const float4 *sums = (device const float4 *)(src + i * 256u + col);
    total += e * s.y;
    a0 = fma(e, sums[0], a0);
    a1 = fma(e, sums[1], a1);
  }
  part[sg][lane * 2u] = a0;
  part[sg][lane * 2u + 1u] = a1;
  if (!lane)
    totals[sg] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float o = 0.0f;
  total = 0.0f;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    o += part[i][tid / 4u][tid % 4u];
    total += totals[i];
  }
  float gate = float(qp[head * 512u + 256u + tid]);
  out[head * 256u + tid] = B(o / total * step_sigmoid(gate));
}
