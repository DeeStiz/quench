#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
typedef bfloat B;
#define PARAM constant uint *p [[buffer(15)]]
#define GLOBAL uint i [[thread_position_in_grid]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]

#include "bf16_gate.h"
#include "file_affine.h"

// MLX accumulates each 32-output gate with 8x8 FP32 SIMD matrix products,
// summing independent K partitions before the single BF16 output rounding.
kernel void delta_gate_partials(device const B *x, device const uchar *codes,
                                device const FileBF16 *scales,
                                device const FileBF16 *biases,
                                device float *out, PARAM, GROUP, LANE) {
  uint k = p[0], n = p[1], rows = p[2], width = k / p[4];
  // Affine groups contain 32, 64 or 128 elements. Each aligned step
  // of eight K values uses one scale and bias per output column.
  uint shift = ctz(p[3]);
  uint groups = k >> shift;
  uint row = g.y * 16, col = g.x * 16;
  uint frag_row = ((lane / 4) & 4) + ((lane / 2) & 3);
  uint frag_col = ((lane / 4) & 2) * 2 + (lane & 1) * 2;
  simdgroup_float8x8 acc[2][2];
  for (uint y = 0; y < 2; ++y)
    for (uint x = 0; x < 2; ++x)
      acc[y][x] = make_filled_simdgroup_matrix<float, 8>(0.f);
  for (uint start = g.z * width; start < (g.z + 1) * width; start += 8) {
    simdgroup_float8x8 left[2], right[2];
    for (uint tile = 0; tile < 2; ++tile) {
      for (uint j = 0; j < 2; ++j) {
        left[tile].thread_elements()[j] = x[(row + 8 * tile + frag_row) * k + start + frag_col + j];
        uint column = col + 8 * tile + frag_col + j;
        uint index = column * k + start + frag_row;
        uint group = column * groups + (start >> shift);
        right[tile].thread_elements()[j] = float(B(fma(float(codes[index]), float(scales[group]),
                                                       float(biases[group]))));
      }
    }
    // Finish filling both fragments before the collective. A SIMD-only
    // barrier still gave intermittent differences under shader validation.
    threadgroup_barrier(mem_flags::mem_none);
    for (uint y = 0; y < 2; ++y)
      for (uint x = 0; x < 2; ++x)
        simdgroup_multiply_accumulate(acc[y][x], left[y], right[x], acc[y][x]);
  }
  for (uint y = 0; y < 2; ++y)
    for (uint x = 0; x < 2; ++x)
      simdgroup_store(acc[y][x], out + (g.z * rows + row + 8 * y) * n + col + 8 * x, n);
}

kernel void causal_conv(device const B *qkv, device const B *prior,
                        device const B *w, device B *value, device B *next,
                        PARAM, GLOBAL) {
  if (i >= p[0] * 8192)
    return;
  uint row = i / 8192, d = i % 8192;
  float sum = 0;
  for (uint j = 0; j < 4; j++) {
    uint at = row + j;
    float x =
        at < 3 ? float(prior[at * 8192 + d]) : float(qkv[(at - 3) * 8192 + d]);
    sum = fma(x, float(w[d * 4 + j]), sum);
  }
  B value_before_gate = B(sum);
  value[i] = value_before_gate * gate_probability(value_before_gate);
  if (row == 0 && p[0] < 3)
    for (uint j = 0; j < 3 - p[0]; j++)
      next[j * 8192 + d] = prior[(j + p[0]) * 8192 + d];
  if (row + 3 >= p[0])
    next[(row + 3 - p[0]) * 8192 + d] = qkv[i];
}
kernel void causal_conv_checkpoints(device const B *qkv, device const B *prior,
                        device const B *w, device B *value, device B *next, device B *checkpoints,
                        PARAM, GLOBAL) {
  if (i >= p[0] * 8192)
    return;
  uint row = i / 8192, d = i % 8192;
  float sum = 0;
  for (uint j = 0; j < 4; j++) {
    uint at = row + j;
    float x =
        at < 3 ? float(prior[at * 8192 + d]) : float(qkv[(at - 3) * 8192 + d]);
    sum = fma(x, float(w[d * 4 + j]), sum);
  }
  B value_before_gate = B(sum);
  value[i] = value_before_gate * gate_probability(value_before_gate);
  for (uint j = 0; j < 3; ++j) {
    uint at = row + j + 1;
    checkpoints[(row * 3 + j) * 8192 + d] =
        at < 3 ? prior[at * 8192 + d] : qkv[(at - 3) * 8192 + d];
  }
  if (row == 0 && p[0] < 3)
    for (uint j = 0; j < 3 - p[0]; j++)
      next[j * 8192 + d] = prior[(j + p[0]) * 8192 + d];
  if (row + 3 >= p[0])
    next[(row + 3 - p[0]) * 8192 + d] = qkv[i];
}
kernel void delta_qk(device B *qkv, GROUP, LANE) {
  uint head = g.x % 32, base = g.y * 8192 + head * 128;
  float s = 0;
  for (uint j = lane * 4; j < lane * 4 + 4; j++) {
    float x = qkv[base + j];
    s = float(B(s + float(B(x * x))));
  }
  for (uint span = 16; span; span >>= 1)
    s += simd_shuffle_xor(s, span);
  B denominator = B(s) + B(1e-6f);
  float inv = float(B(precise::rsqrt(float(denominator))));
  for (uint j = lane; j < 128; j += 32) {
    B unit = B(float(qkv[base + j]) * inv);
    qkv[base + j] =
        head < 16 ? B(float(unit) * float(B(0.0883883476483f))) : unit;
  }
}
kernel void delta_gates(device const B *a, device const B *b,
                        device const B *log_rate, device const B *bias,
                        device float2 *decay_beta, PARAM, GLOBAL) {
  if (i >= p[0] * 32)
    return;
  uint row = i / 32, head = i % 32;
  uint index = p[1] ? row * 64 + head : i;
  float x = B(float(a[index]) + float(bias[head]));
  float exponential = float(B(precise::exp(-abs(x))));
  float plus_one = 1.f + exponential;
  float log_term =
      plus_one == 1.f
          ? exponential
          : exponential * (precise::log(plus_one) / (plus_one - 1.f));
  float sp = B(max(x, 0.f) + float(B(log_term)));
  decay_beta[i] =
      float2(precise::exp(-precise::exp(float(log_rate[i % 32])) * sp),
             float(gate_probability(b[index + (p[1] ? 32 : 0)])));
}
// A SIMD group owns one value row of one recurrent head; the key dimension
// is distributed across lanes. Keep its FP32 state in registers over time.
static inline void delta_step_state(device const B *qkv,
                                    device const float2 *decay_beta,
                                    uint row, uint h, uint d, uint lane,
                                    thread float4 &s, thread float *y_out) {
  uint base = row * 8192 + (h / 2) * 128 + lane * 4;
  float4 k = float4(*(device const bfloat4 *)(qkv + base + 2048));
  float2 gb = decay_beta[row * 32 + h];
  s *= gb.x;
  float dot = fma(s.x, k.x, 0.f);
  dot = fma(s.y, k.y, dot);
  dot = fma(s.z, k.z, dot);
  dot = fma(s.w, k.w, dot);
  for (ushort span = 1; span < 32; span <<= 1)
    dot += simd_shuffle_xor(dot, span);
  float correction =
      (float(qkv[row * 8192 + 4096 + h * 128 + d]) - dot) * gb.y;
  s = fma(k, float4(correction), s);
  if (y_out) {
    float4 q = float4(*(device const bfloat4 *)(qkv + base));
    float y = fma(q.x, s.x, 0.f);
    y = fma(q.y, s.y, y);
    y = fma(q.z, s.z, y);
    y = fma(q.w, s.w, y);
    for (ushort span = 1; span < 32; span <<= 1)
      y += simd_shuffle_xor(y, span);
    *y_out = y;
  }
}

kernel void delta_scan(device const B *qkv, device const float2 *decay_beta,
                       device const float *prior, device float *next,
                       device B *out, PARAM, GROUP, LANE) {
  uint h = g.y, d = g.x, state = (h * 128 + d) * 128 + lane * 4;
  float4 s = *(device const float4 *)(prior + state);
  for (uint row = 0; row < p[0]; row++) {
    float y;
    delta_step_state(qkv, decay_beta, row, h, d, lane, s, &y);
    if (!lane)
      out[(row * 32 + h) * 128 + d] = B(y);
  }
  *(device float4 *)(next + state) = s;
}

// Batched verification without per-row state_snapshots (516 MiB) or
// checkpoint_select_f32 restores. p[0]: current block rows (0 to flush only),
// p[1]: accepted rows to replay from the previous rejected block (0 when none).
// Invariant:
//   prev_count == 0: state_cur holds the anchor; scan rows into state_alt.
//   prev_count >  0: state_alt holds the pre-previous-block anchor; replay
//                    prev_count rows from (prev_qkv, prev_gb), store the
//                    updated anchor into state_cur, then (if rows > 0) scan
//                    rows from (qkv, decay_beta) into state_alt.
kernel void delta_scan_deferred(device const B *prev_qkv,
                                device const float2 *prev_gb,
                                device const B *qkv,
                                device const float2 *decay_beta,
                                device float *state_cur,
                                device float *state_alt,
                                device B *out, PARAM, GROUP, LANE) {
  uint rows = p[0], prev_count = p[1];
  uint h = g.y, d = g.x, state = (h * 128 + d) * 128 + lane * 4;
  float4 s;
  if (prev_count) {
    s = *(device const float4 *)(state_alt + state);
    for (uint row = 0; row < prev_count; row++)
      delta_step_state(prev_qkv, prev_gb, row, h, d, lane, s, nullptr);
    *(device float4 *)(state_cur + state) = s;
    if (!rows)
      return;
  } else {
    s = *(device const float4 *)(state_cur + state);
  }
  for (uint row = 0; row < rows; row++) {
    float y;
    delta_step_state(qkv, decay_beta, row, h, d, lane, s, &y);
    if (!lane)
      out[(row * 32 + h) * 128 + d] = B(y);
  }
  *(device float4 *)(state_alt + state) = s;
}
kernel void delta_scan_checkpoints(device const B *qkv, device const float2 *decay_beta,
                       device const float *prior, device float *next,
                       device B *out, device float *checkpoints, PARAM, GROUP, LANE) {
  uint h = g.y, d = g.x, state = (h * 128 + d) * 128;
  float s[4];
  for (uint j = 0; j < 4; j++)
    s[j] = prior[state + lane * 4 + j];
  for (uint row = 0; row < p[0]; row++) {
    uint base = row * 8192 + (h / 2) * 128;
    float k[4], q[4], dot = 0;
    float2 gb = decay_beta[row * 32 + h];
    for (uint j = 0; j < 4; j++) {
      k[j] = float(qkv[base + 2048 + lane * 4 + j]);
      q[j] = float(qkv[base + lane * 4 + j]);
      s[j] *= gb.x;
      dot = fma(s[j], k[j], dot);
    }
    for (ushort span = 1; span < 32; span <<= 1)
      dot += simd_shuffle_xor(dot, span);
    float correction =
        (float(qkv[row * 8192 + 4096 + h * 128 + d]) - dot) * gb.y;
    float y = 0;
    for (uint j = 0; j < 4; j++) {
      s[j] = fma(k[j], correction, s[j]);
      y = fma(q[j], s[j], y);
    }
    for (ushort span = 1; span < 32; span <<= 1)
      y += simd_shuffle_xor(y, span);
    for (uint j = 0; j < 4; ++j)
      checkpoints[row * (32 * 128 * 128) + state + lane * 4 + j] = s[j];
    if (!lane)
      out[(row * 32 + h) * 128 + d] = B(y);
  }
  for (uint j = 0; j < 4; j++)
    next[state + lane * 4 + j] = s[j];
}
// Eight lanes cooperate on each 128-wide key dot product. The two FP32
// partial sums per lane and the reduction order preserve the prefill contract.
static inline float reduce_key(float2 partial) {
  float result = partial.x + partial.y;
  for (ushort span = 4; span; span >>= 1)
    result += simd_shuffle_xor(result, span);
  return result;
}
kernel void delta_scan_prefill(device const B *qkv,
                               device const float2 *decay_beta,
                               device const float *prior, device float *next,
                               device B *out, PARAM, GROUP, LANE) {
  uint part = lane % 8, value = g.x * 4 + lane / 8, head = g.y;
  uint state_row = (head * 128 + value) * 128;
  float4 state[4];
  for (uint tile = 0; tile < 4; tile++) {
    uint at = state_row + 4 * part + tile * 32;
    state[tile] = *(device const float4 *)(prior + at);
  }
  for (uint row = 0; row < p[0]; row++) {
    uint base = row * 8192 + head / 2 * 128 + 4 * part;
    float2 gates = decay_beta[row * 32 + head];
    float2 prediction = 0;
    float4 keys[4];
    for (uint tile = 0; tile < 4; tile++) {
      keys[tile] =
          float4(*(device const bfloat4 *)(qkv + base + 2048 + tile * 32));
      state[tile] *= gates.x;
      prediction = fma(state[tile].xy, keys[tile].xy, prediction);
      prediction = fma(state[tile].zw, keys[tile].zw, prediction);
    }
    float diff = (float(qkv[row * 8192 + 4096 + head * 128 + value]) -
                  reduce_key(prediction)) *
                 gates.y;
    float2 readout = 0;
    for (uint tile = 0; tile < 4; tile++) {
      float4 query = float4(*(device const bfloat4 *)(qkv + base + tile * 32));
      state[tile] = fma(keys[tile], float4(diff), state[tile]);
      readout = fma(state[tile].xy, query.xy, readout);
      readout = fma(state[tile].zw, query.zw, readout);
    }
    float y = reduce_key(readout);
    if (!part)
      out[(row * 32 + head) * 128 + value] = B(y);
  }
  for (uint tile = 0; tile < 4; tile++)
    *(device float4 *)(next + state_row + 4 * part + tile * 32) = state[tile];
}

kernel void delta_norm_gate(device const B *value, device const B *z,
                            device const B *weight, device B *out, GROUP,
                            LANE) {
  uint base = g.x * 128;
  float sum = 0;
  for (uint j = lane * 4; j < lane * 4 + 4; j++) {
    float v = value[base + j];
    sum = fma(v, v, sum);
  }
  float inv = rsqrt(simd_sum(sum) / 128.f + 1e-6f);
  for (uint j = lane; j < 128; j += 32) {
    B normalized = B(float(value[base + j]) * inv);
    B norm = B(float(normalized) * float(weight[j]));
    float gate = float(z[base + j]);
    float tail = 1.f / (1.f + precise::exp(abs(gate)));
    out[base + j] = B(float(norm) * (gate < 0 ? tail : 1.f - tail));
  }
}

// Fused causal_conv (+ optional checkpoints) + delta_qk for R <= 8 decode/verify
// rows. One SIMD group owns one 128-channel head (4 adjacent channels per lane)
// across all R rows: loads conv1d weights and prior window once, shifts the
// 3-row window in registers, writes checkpoints/next as bfloat4, and L2-norms
// Q/K heads (head < 32) in registers before writing conv. Bit-exact to
// causal_conv[_checkpoints] + delta_qk. Grid: (64, 1, 1), width 32.
kernel void causal_conv_qk(device const B *qkv, device const B *prior,
                           device const B *w, device B *value, device B *next,
                           device B *checkpoints, PARAM, GROUP, LANE) {
  uint rows = p[0], capture = p[1], head = g.x;
  uint d0 = head * 128 + lane * 4;
  float4 w0 = float4(w[d0 * 4 + 0], w[(d0 + 1) * 4 + 0],
                     w[(d0 + 2) * 4 + 0], w[(d0 + 3) * 4 + 0]);
  float4 w1 = float4(w[d0 * 4 + 1], w[(d0 + 1) * 4 + 1],
                     w[(d0 + 2) * 4 + 1], w[(d0 + 3) * 4 + 1]);
  float4 w2 = float4(w[d0 * 4 + 2], w[(d0 + 1) * 4 + 2],
                     w[(d0 + 2) * 4 + 2], w[(d0 + 3) * 4 + 2]);
  float4 w3 = float4(w[d0 * 4 + 3], w[(d0 + 1) * 4 + 3],
                     w[(d0 + 2) * 4 + 3], w[(d0 + 3) * 4 + 3]);
  bfloat4 p0 = *(device const bfloat4 *)(prior + d0);
  bfloat4 p1 = *(device const bfloat4 *)(prior + 8192 + d0);
  bfloat4 p2 = *(device const bfloat4 *)(prior + 16384 + d0);
  for (uint r = 0; r < rows; ++r) {
    bfloat4 cur = *(device const bfloat4 *)(qkv + r * 8192 + d0);
    float4 sum = fma(float4(p0), w0, 0.f);
    sum = fma(float4(p1), w1, sum);
    sum = fma(float4(p2), w2, sum);
    sum = fma(float4(cur), w3, sum);
    B v0 = B(sum.x), v1 = B(sum.y), v2 = B(sum.z), v3 = B(sum.w);
    v0 = v0 * gate_probability(v0);
    v1 = v1 * gate_probability(v1);
    v2 = v2 * gate_probability(v2);
    v3 = v3 * gate_probability(v3);
    p0 = p1;
    p1 = p2;
    p2 = cur;
    if (capture) {
      *(device bfloat4 *)(checkpoints + (r * 3 + 0) * 8192 + d0) = p0;
      *(device bfloat4 *)(checkpoints + (r * 3 + 1) * 8192 + d0) = p1;
      *(device bfloat4 *)(checkpoints + (r * 3 + 2) * 8192 + d0) = p2;
    }
    if (head < 32) {
      float s = 0;
      float fv[4] = {float(v0), float(v1), float(v2), float(v3)};
      for (uint j = 0; j < 4; ++j)
        s = float(B(s + float(B(fv[j] * fv[j]))));
      for (uint span = 16; span; span >>= 1)
        s += simd_shuffle_xor(s, span);
      B denominator = B(s) + B(1e-6f);
      float inv = float(B(precise::rsqrt(float(denominator))));
      B u0 = B(fv[0] * inv), u1 = B(fv[1] * inv),
        u2 = B(fv[2] * inv), u3 = B(fv[3] * inv);
      if (head < 16) {
        float sc = float(B(0.0883883476483f));
        v0 = B(float(u0) * sc);
        v1 = B(float(u1) * sc);
        v2 = B(float(u2) * sc);
        v3 = B(float(u3) * sc);
      } else {
        v0 = u0; v1 = u1; v2 = u2; v3 = u3;
      }
    }
    *(device bfloat4 *)(value + r * 8192 + d0) = bfloat4(v0, v1, v2, v3);
  }
  *(device bfloat4 *)(next + d0) = p0;
  *(device bfloat4 *)(next + 8192 + d0) = p1;
  *(device bfloat4 *)(next + 16384 + d0) = p2;
}

// 4-lane-per-value-row FP32 DeltaNet prefill scan (Step 9):
// 8 value rows per simdgroup, only 2 shuffles per dot product, 2x fewer Q/K
// reads than 8-lane delta_scan_prefill, compact bfloat4 keys[8] in registers,
// zero scratch memory, and exact FP32 state (~3e-8 vs 8-lane).
// Grid: (16, 32, 1), width 32. p: rows, first row (delta_blocks_scan did the rest).
kernel void delta_scan_prefill_4(device const B *qkv,
                                 device const float2 *decay_beta,
                                 device const float *prior, device float *next,
                                 device B *out, PARAM, GROUP, LANE) {
  uint part = lane & 3u, value = g.x * 8u + (lane >> 2), head = g.y;
  uint srow = (head * 128u + value) * 128u + 4u * part;
  float4 state[8];
#pragma clang loop unroll(full)
  for (uint tile = 0; tile < 8u; ++tile)
    state[tile] = *(device const float4 *)(prior + srow + tile * 16u);
  uint rows = p[0], kh = head >> 1;
  for (uint row = p[1]; row < rows; ++row) {
    uint base = row * 8192u + kh * 128u + 4u * part;
    float2 gates = decay_beta[row * 32u + head];
    float2 pred = 0.f;
    bfloat4 keys[8];
#pragma clang loop unroll(full)
    for (uint tile = 0; tile < 8u; ++tile) {
      keys[tile] = *(device const bfloat4 *)(qkv + base + 2048u + tile * 16u);
      float4 k = float4(keys[tile]);
      state[tile] *= gates.x;
      pred = fma(state[tile].xy, k.xy, pred);
      pred = fma(state[tile].zw, k.zw, pred);
    }
    float dot = pred.x + pred.y;
    dot += simd_shuffle_xor(dot, 2);
    dot += simd_shuffle_xor(dot, 1);
    float diff = (float(qkv[row * 8192u + 4096u + head * 128u + value]) - dot) *
                 gates.y;
    float2 rd = 0.f;
#pragma clang loop unroll(full)
    for (uint tile = 0; tile < 8u; ++tile) {
      float4 k = float4(keys[tile]);
      float4 q = float4(*(device const bfloat4 *)(qkv + base + tile * 16u));
      state[tile] = fma(k, float4(diff), state[tile]);
      rd = fma(state[tile].xy, q.xy, rd);
      rd = fma(state[tile].zw, q.zw, rd);
    }
    float y = rd.x + rd.y;
    y += simd_shuffle_xor(y, 2);
    y += simd_shuffle_xor(y, 1);
    if (!part)
      out[(row * 32u + head) * 128u + value] = B(y);
  }
#pragma clang loop unroll(full)
  for (uint tile = 0; tile < 8u; ++tile)
    *(device float4 *)(next + srow + tile * 16u) = state[tile];
}

// Vectorized bfloat4 delta_norm_gate (bit-exact to delta_norm_gate, single read
// of value, 4 heads/TG). Grid: (rows * 8, 1, 1), width 128.
kernel void delta_norm_gate_fast(device const B *value, device const B *z,
                                 device const B *weight, device B *out, GROUP,
                                 LANE, uint sg [[simdgroup_index_in_threadgroup]]) {
  uint base = (g.x * 4u + sg) * 128u + lane * 4u;
  bfloat4 vb = *(device const bfloat4 *)(value + base);
  bfloat4 zb = *(device const bfloat4 *)(z + base);
  bfloat4 wb = *(device const bfloat4 *)(weight + lane * 4u);
  float4 v = float4(vb);
  float sum = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
  float inv = rsqrt(simd_sum(sum) / 128.f + 1e-6f);
  float fv[4] = {v.x, v.y, v.z, v.w};
  float fz[4] = {float(zb.x), float(zb.y), float(zb.z), float(zb.w)};
  float fw[4] = {float(wb.x), float(wb.y), float(wb.z), float(wb.w)};
  B r[4];
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4u; ++j) {
    B normalized = B(fv[j] * inv);
    B norm = B(float(normalized) * fw[j]);
    float gate = fz[j];
    float tail = 1.f / (1.f + precise::exp(abs(gate)));
    r[j] = B(float(norm) * (gate < 0.f ? tail : 1.f - tail));
  }
  *(device bfloat4 *)(out + base) = bfloat4(r[0], r[1], r[2], r[3]);
}
