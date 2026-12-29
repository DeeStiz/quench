// Dory2.0 kernels: the residual stream and loop state in F32, and the gated delta
// product (GDP) with several value heads to a key head. The convolution (ncg_conv),
// attention (mg15_*) and projections are shared ones. See src/dory2_graph.c.
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

typedef bfloat B;
typedef vec<B, 4> B4;

#define D2_P constant uint *p [[buffer(15)]]
#define D2_GROUP uint3 g [[threadgroup_position_in_grid]]
#define D2_TID uint tid [[thread_index_in_threadgroup]]
#define D2_SG uint sg [[simdgroup_index_in_threadgroup]]
#define D2_LANE uint lane [[thread_index_in_simdgroup]]

constant constexpr uint D2_NONE = 0xffffffffu;
constant constexpr uint D2_WIDTH = 256; // threads that share a row

static inline float d2_sigmoid(float x) {
  return x >= 0 ? 1 / (1 + precise::exp(-x)) : precise::exp(x) / (1 + precise::exp(x));
}
// MSL has no log1p. For a small e, log(1 + e) alone would lose its digits.
static inline float d2_softplus(float x) {
  const float e = precise::exp(-fabs(x)), one = 1 + e;
  return max(x, 0.0f) + (one == 1 ? e : e * (precise::log(one) / (one - 1)));
}

static inline float d2_row_sum(float v, threadgroup float *part, uint sg, uint lane) {
  v = simd_sum(v);
  if (!lane)
    part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0;
  for (uint i = 0; i < D2_WIDTH / 32; ++i)
    total += part[i];
  return total;
}

// x += gate * update, then out = scale * weight * rmsnorm(x) + shift, where table
// holds the gate at p[2] (or D2_NONE: no update) and scale and shift at p[3].
// p: H, eps_bits, gate, block, fresh (x starts at zero). Grid (1, rows, 1), width 256.
kernel void dory2_norm(device float *x, device const B *update, device const B *weight,
                       device const float *table, device B *out, D2_P, D2_GROUP, D2_TID, D2_SG,
                       D2_LANE) {
  threadgroup float part[D2_WIDTH / 32];
  const uint H = p[0], gate = p[2], block = p[3];
  const ulong row = ulong(g.y) * H;
  float square = 0;
  for (uint c = tid; c < H; c += D2_WIDTH) {
    float v = p[4] ? 0 : x[row + c];
    if (gate != D2_NONE) {
      v = fma(table[gate + c], float(update[row + c]), v);
      x[row + c] = v;
    }
    square = fma(v, v, square);
  }
  const float inv = rsqrt(d2_row_sum(square, part, sg, lane) / float(H) + as_type<float>(p[1]));
  for (uint c = tid; c < H; c += D2_WIDTH)
    out[row + c] =
        B(fma(table[block + c], x[row + c] * inv * float(weight[c]), table[block + H + c]));
}

// Between loops. x += gate * update. The first time, x is the input block's output:
// it becomes the state and input. After a loop the state moves towards x by
// step * sigmoid(logits + bias), with step and bias in the table. Then x = sum =
// state + input for the next loop, or x = state after the last one.
// p: H, gate, step, bias, first, last. Grid (ceil(H / 256), rows, 1), width 256.
kernel void dory2_loop(device float *x, device const B *update, device float *state,
                       device float *input, device const B *logits, device const float *table,
                       device B *sum, D2_P, D2_GROUP, D2_TID) {
  const uint H = p[0], c = g.x * D2_WIDTH + tid;
  if (c >= H)
    return;
  const ulong at = ulong(g.y) * H + c;
  float v = fma(table[p[1] + c], float(update[at]), x[at]), s = v;
  if (p[4])
    input[at] = v;
  else
    s = fma(table[p[2] + c] * d2_sigmoid(float(logits[at]) + table[p[3] + c]), v - state[at],
            state[at]);
  state[at] = s;
  if (!p[5])
    s += p[4] ? v : input[at];
  x[at] = s;
  sum[at] = B(s);
}

// x = scale * weight * rmsnorm(x) + shift + share * input, with scale, shift and
// share at p[2] of the table. p: H, eps_bits, seam. Grid (1, rows, 1), width 256.
kernel void dory2_entry(device float *x, device const B *weight, device const float *input,
                        device const float *table, D2_P, D2_GROUP, D2_TID, D2_SG, D2_LANE) {
  threadgroup float part[D2_WIDTH / 32];
  const uint H = p[0], seam = p[2];
  const ulong row = ulong(g.y) * H;
  float square = 0;
  for (uint c = tid; c < H; c += D2_WIDTH)
    square = fma(x[row + c], x[row + c], square);
  const float inv = rsqrt(d2_row_sum(square, part, sg, lane) / float(H) + as_type<float>(p[1]));
  for (uint c = tid; c < H; c += D2_WIDTH)
    x[row + c] = fma(table[seam + c], x[row + c] * inv * float(weight[c]),
                     fma(table[seam + 2 * H + c], input[row + c], table[seam + H + c]));
}

// x *= table[p[1] + c]. p: width, at. Grid (width / 64, rows, 1), width 64.
kernel void dory2_scale(device B *x, device const float *table, D2_P, D2_GROUP, D2_TID) {
  const uint c = g.x * 64 + tid;
  const ulong at = ulong(g.y) * p[0] + c;
  x[at] = B(float(x[at]) * table[p[1] + c]);
}

// The recurrence of one value head: its 32 rows of the state S, each with 64 keys.
//   S *= exp(-exp(A_log) * softplus(a + dt_bias))
//   three times: S += sigmoid(b_j) * (v_j - S k_j) k_j^T
//   y = S q / 8
// k_j and q are normalized to length one, with 1e-6 added to the squares.
// in: [rows, C] after the convolution: v_0..v_2 [value heads, 32], then k_0..k_2 and
// q [key heads, 64]. logits: [rows, 4 * value heads]: a, then b_0..b_2. prior and
// next may be the same buffer. y: [rows, value heads, 32].
// A SIMD group owns eight rows of S, four lanes to a row, and works out the keys itself.
// p: rows, value heads, key heads. Grid (value heads, 1, 1), width 128.
constant constexpr uint D2_KEYS = 64, D2_VALUES = 32, D2_STEPS = 3;

static inline float d2_lanes(float v) {
  v += simd_shuffle_xor(v, 1);
  return v + simd_shuffle_xor(v, 2);
}

kernel void dory2_gdp(device const B *in, device const B *logits, device const B *a_log,
                      device const B *dt_bias, device const float *prior, device float *next,
                      device float *y, D2_P, D2_GROUP, D2_SG, D2_LANE) {
  const uint rows = p[0], Hv = p[1], Hk = p[2], h = g.x, kh = h / (Hv / Hk);
  const uint part = lane % 4, row = sg * 8 + lane / 4;
  const uint width = Hv * D2_VALUES, keys = Hk * D2_KEYS;
  const uint C = D2_STEPS * width + (D2_STEPS + 1) * keys;
  const ulong at = (ulong(h) * D2_VALUES + row) * D2_KEYS + part * 4;
  const float rate = precise::exp(float(a_log[h])), bias = float(dt_bias[h]);
  float4 s[4];
  for (uint n = 0; n < 4; ++n)
    s[n] = *(device const float4 *)(prior + at + 16 * n);
  for (uint t = 0; t < rows; ++t) {
    device const B *x = in + ulong(t) * C;
    device const B *gates = logits + ulong(t) * (D2_STEPS + 1) * Hv + h;
    const float decay = precise::exp(-rate * d2_softplus(float(gates[0]) + bias));
    for (uint n = 0; n < 4; ++n)
      s[n] *= decay;
    for (uint j = 0; j <= D2_STEPS; ++j) {
      device const B *key = x + D2_STEPS * width + j * keys + kh * D2_KEYS + part * 4;
      float4 k[4];
      float square = 0, product = 0;
      for (uint n = 0; n < 4; ++n) {
        k[n] = float4(*(device const B4 *)(key + 16 * n));
        square += dot(k[n], k[n]);
        product += dot(s[n], k[n]);
      }
      const float inv = rsqrt(d2_lanes(square) + 1e-6f);
      product = d2_lanes(product) * inv;
      if (j == D2_STEPS) { // the query
        if (!part)
          y[ulong(t) * width + h * D2_VALUES + row] = product * 0.125f;
        break;
      }
      const float value = float(x[j * width + h * D2_VALUES + row]);
      const float move = d2_sigmoid(float(gates[(j + 1) * Hv])) * (value - product) * inv;
      for (uint n = 0; n < 4; ++n)
        s[n] = fma(k[n], move, s[n]);
    }
  }
  for (uint n = 0; n < 4; ++n)
    *(device float4 *)(next + at + 16 * n) = s[n];
}

// out = weight * rmsnorm(y * silu(z)) over the channels of each key head.
// p: channels (a multiple of 128, at most 1024), key heads, eps_bits.
// Grid (key heads, rows, 1), width 32.
kernel void dory2_gdp_norm(device const float *y, device const B *z, device const B *weight,
                           device B *out, D2_P, D2_GROUP, D2_LANE) {
  const uint N = p[0], first = g.x * N;
  const ulong row = ulong(g.y) * N * p[1];
  float4 u[8];
  float square = 0;
  for (uint n = 0; n < N / 128; ++n) {
    const ulong at = row + first + n * 128 + lane * 4;
    const float4 gate = float4(*(device const B4 *)(z + at));
    const float4 value = *(device const float4 *)(y + at);
    for (uint i = 0; i < 4; ++i)
      u[n][i] = value[i] * gate[i] * d2_sigmoid(gate[i]);
    square += dot(u[n], u[n]);
  }
  const float inv = rsqrt(simd_sum(square) / float(N) + as_type<float>(p[2]));
  for (uint n = 0; n < N / 128; ++n) {
    const uint c = first + n * 128 + lane * 4;
    *(device B4 *)(out + row + c) = B4(u[n] * inv * float4(*(device const B4 *)(weight + c)));
  }
}
