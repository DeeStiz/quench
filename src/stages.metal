#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;
typedef bfloat B;
#define GLOBAL uint i [[thread_position_in_grid]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]
#define PARAM constant uint *p [[buffer(15)]]
inline float rounded_bf(float value) {
  uint bits = as_type<uint>(value);
  return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}
inline float sigmoid(float x) { return 1.f / (1.f + exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }

// Materialize affine groups as part of the timed graph. Each thread expands one
// packed word. The source checkpoint stores the low-order code first.
kernel void affine(device const uint *codes, device const B *scale,
                   device const B *bias, device B *y, PARAM, GLOBAL) {
  if (i >= p[0])
    return;
  uint bits = p[1], per = 32 / bits, group = i * per / p[2], v = codes[i],
       mask = (1u << bits) - 1;
  for (uint j = 0; j < per; j++) {
    y[i * per + j] =
        B(fma(float(v & mask), float(scale[group]), float(bias[group])));
    v >>= bits;
  }
}

// The expert-grouped input has whole 32-row tiles. One lookup assigns a tile
// to its expert. The dense variant uses the same tensor operation at offset 0.
kernel void projection(device B *x, device B *w, device B *y,
                       device uint *owner, device uint *valid, PARAM, GROUP) {
  uint k = p[0], n = p[1], m = p[2], expert = 0;
  if (p[3]) {
    if (g.y * 32 >= valid[0])
      return;
    expert = owner[g.y];
  }
  using shape = dextents<int, 2>;
  tensor<device B, shape, tensor_inline> lhs(x, shape(k, m));
  tensor<device B, shape, tensor_inline> rhs(w + ulong(expert) * k * n,
                                             shape(k, n));
  tensor<device B, shape, tensor_inline> dst(y, shape(n, m));
  constexpr auto spec =
      matmul2d_descriptor(32, 32, int(dynamic_extent), false, true);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto a = lhs.slice(0, g.y * 32);
  auto b = rhs.slice(0, g.x * 32);
  auto c = dst.slice(g.x * 32, g.y * 32);
  op.run(a, b, c);
}

// A wider output tile amortizes the full-K projection over repeated rows.
kernel void projection_wide(device B *x, device B *w, device B *y, PARAM,
                            GROUP) {
  using shape = dextents<int, 2>;
  tensor<device B, shape, tensor_inline> a(x, shape(p[0], p[2])),
      b(w, shape(p[0], p[1])), c(y, shape(p[1], p[2]));
  constexpr auto spec =
      matmul2d_descriptor(64, 64, int(dynamic_extent), false, true);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto lhs = a.slice(0, g.y * 64);
  auto rhs = b.slice(0, g.x * 64);
  auto dst = c.slice(g.x * 64, g.y * 64);
  op.run(lhs, rhs, dst);
}

// Skinny injection and shared-expert gates have fewer than 32 output channels.
kernel void skinny(device const B *x, device const B *w, device B *y, PARAM,
                   GROUP, LANE) {
  float sum = 0;
  for (uint j = lane; j < p[0]; j += 32)
    sum = fma(float(x[g.y * p[0] + j]), float(w[g.x * p[0] + j]), sum);
  sum = simd_sum(sum);
  if (!lane)
    y[g.y * p[1] + g.x] = B(sum);
}

kernel void residual_write(device const B *x, device const B *branch,
                           device const B *gate, device B *y, PARAM, GLOBAL) {
  if (i >= p[0] * 8192)
    return;
  uint row = i / 8192, stream = (i / 2048) % 4;
  y[i] = B(float(x[i]) + rounded_bf(float(branch[row * 2048 + i % 2048]) *
                                    float(gate[row * 4 + stream])));
}
kernel void hc_norm(device const B *x, device const B *weight, device B *y,
                    GROUP, LANE) {
  uint base = g.x * 2048;
  float sum = 0;
  for (uint j = lane; j < 2048; j += 32) {
    float v = x[base + j];
    sum = fma(v, v, sum);
  }
  float inv = rsqrt(simd_sum(sum) / 2048.f + 1e-6f);
  for (uint j = lane; j < 2048; j += 32)
    y[base + j] =
        B(float(x[base + j]) * inv * (1.f + float(weight[(base + j) % 8192])));
}
kernel void hc_low(device const B *x, device B *y, PARAM, GLOBAL) {
  if (i < p[0])
    y[i] = B(silu(float(x[i]) * .25f));
}
kernel void hc_combine(device const B *mix, device const B *norm, device B *y,
                       PARAM, GLOBAL) {
  if (i >= p[0] * 2048)
    return;
  uint base = i / 2048 * 8192 + i % 2048;
  float sum = 0;
  for (uint s = 0; s < 4; s++) {
    uint idx = base + s * 2048;
    sum += float(B(float(B(sigmoid(float(mix[idx])))) * float(norm[idx])));
  }
  y[i] = B(sum * .25f);
}
kernel void hc_injection(device const B *x, device B *y, PARAM, GLOBAL) {
  if (i < p[0])
    y[i] = B(2.f * sigmoid(float(x[i]) * .25f));
}

kernel void clear_counts(device atomic_uint *count, GLOBAL) {
  if (i < 256)
    atomic_store_explicit(count + i, 0u, memory_order_relaxed);
}
// Softmax, top eight and within-expert offsets. Stable higher index breaks
// exact ties.
kernel void route(device const B *logits, device uint *ids, device B *weights,
                  device uint *ordinal, device atomic_uint *counts, GROUP,
                  LANE) {
  uint row = g.x;
  float v[8], mx = -INFINITY, sum = 0;
  uint selected[8];
  float prob[8];
  for (uint j = 0; j < 8; j++) {
    v[j] = float(logits[row * 256 + j * 32 + lane]);
    mx = max(mx, v[j]);
  }
  mx = simd_max(mx);
  for (uint j = 0; j < 8; j++) {
    v[j] = exp(v[j] - mx);
    sum += v[j];
  }
  sum = simd_sum(sum);
  for (uint j = 0; j < 8; j++)
    v[j] = float(B(v[j] / sum));
  float total = 0;
  for (uint r = 0; r < 8; r++) {
    float best = -1;
    uint id = 0;
    for (uint j = 0; j < 8; j++)
      if (v[j] >= best) {
        best = v[j];
        id = j * 32 + lane;
      }
    float winning = simd_max(best);
    uint winner = simd_max(best == winning ? id : 0u);
    if (lane == winner % 32)
      v[winner / 32] = -1;
    selected[7 - r] = winner;
    prob[7 - r] = winning;
    total += winning;
  }
  if (lane < 8) {
    uint pos = row * 8 + lane, expert = selected[lane];
    ids[pos] = expert;
    weights[pos] = B(prob[lane] / float(B(total)));
    ordinal[pos] =
        atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
  }
}
kernel void expert_offsets(device uint *counts, device uint *base,
                           device uint *owner, device uint *total, GLOBAL) {
  if (i)
    return;
  uint at = 0;
  for (uint e = 0; e < 256; e++) {
    base[e] = at;
    uint tiles = (counts[e] + 31) / 32;
    for (uint j = 0; j < tiles; j++)
      owner[at / 32 + j] = e;
    at += tiles * 32;
  }
  total[0] = at;
}
kernel void pack_tokens(device const B *x, device const uint *ids,
                        device const uint *ordinal, device const uint *base,
                        device B *packed, device uint *inverse, GROUP, LANE) {
  uint tag = g.x, pos = base[ids[tag]] + ordinal[tag];
  if (!lane)
    inverse[tag] = pos;
  for (uint j = lane; j < 2048; j += 32)
    packed[pos * 2048 + j] = x[tag / 8 * 2048 + j];
}
kernel void swiglu(device const B *gate, device const B *up, device B *y, PARAM,
                   GLOBAL) {
  if (i < p[0])
    y[i] = B(float(B(silu(float(gate[i])))) * float(up[i]));
}
kernel void moe_scatter(device const B *expert, device const uint *inverse,
                        device const B *weights, device const B *shared,
                        device const B *shared_gate, device B *y, PARAM,
                        GLOBAL) {
  if (i >= p[0] * 2048)
    return;
  uint row = i / 2048, d = i % 2048;
  float sum = 0;
  for (uint r = 0; r < 8; r++) {
    uint tag = row * 8 + r;
    sum +=
        float(B(float(expert[inverse[tag] * 2048 + d]) * float(weights[tag])));
  }
  B sh = B(float(shared[i]) * float(B(sigmoid(float(shared_gate[row])))));
  y[i] = B(float(B(sum)) + float(sh));
}
kernel void affine_vector(device const B *x, device const uint *code,
                          device const B *scale, device const B *bias,
                          device B *out, device const uint *ids,
                          device const uint *inverse, PARAM, GROUP, LANE) {
  uint k = p[0], n = p[1], bits = p[2], group = p[3], per = 32 / bits;
  uint row = p[4] ? inverse[g.y] : g.y, e = p[4] ? ids[g.y] : 0;
  uint base = (e * n + g.x) * k;
  float sum = 0;
  for (uint i = lane; i < k / per; i += 32) {
    uint word = code[base / per + i], gr = (base + per * i) / group;
    float sc = scale[gr], offset = bias[gr];
    for (uint j = 0; j < per; j++) {
      float w = fma(float(word & ((1u << bits) - 1)), sc, offset);
      sum = fma(float(x[row * k + per * i + j]), w, sum);
      word >>= bits;
    }
  }
  sum = simd_sum(sum);
  if (!lane)
    out[row * n + g.x] = B(sum);
}
// Small dense batches share each unpacked octet across four input rows.
// Eight lanes reduce independent affine groups for one output channel.
kernel void affine_short_batch(device const B *x, device const uint *codes,
                               device const B *scales, device const B *biases,
                               device B *out, PARAM, GROUP, LANE) {
  uint k = p[0], n = p[1], bits = p[2], size = p[3], rows = p[4],
       per = 32 / bits;
  uint col = g.x * 4 + lane / 8, part = lane % 8, first_row = g.y * 4;
  if (col >= n)
    return;
  float sum[4] = {};
  for (uint group = part; group < k / size; group += 8) {
    uint weight_group = col * (k / size) + group;
    float scale = scales[weight_group], bias = biases[weight_group];
    for (uint offset = 0; offset < size; offset += 8) {
      uint start = group * size + offset;
      float decoded[8];
      for (uint j = 0; j < 8; j++) {
        uint i = col * k + start + j;
        uint code = (codes[i / per] >> ((i % per) * bits)) & ((1u << bits) - 1);
        decoded[j] = fma(float(code), scale, bias);
      }
      for (uint r = 0; r < 4 && first_row + r < rows; r++) {
        float dot = 0;
        for (uint j = 0; j < 8; j++)
          dot = fma(float(x[(first_row + r) * k + start + j]), decoded[j], dot);
        sum[r] += dot;
      }
    }
  }
  for (uint r = 0; r < 4 && first_row + r < rows; r++) {
    float y = sum[r];
    for (ushort step = 4; step; step >>= 1)
      y += simd_shuffle_down(y, step);
    if (!part)
      out[(first_row + r) * n + col] = B(y);
  }
}
