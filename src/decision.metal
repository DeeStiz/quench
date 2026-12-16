// Nemotron Decision 8B. All tensors between layers are FP32. Only the
// quantized operands enter the matrix units as half (see decision_matmul).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

#define PARAM constant uint *p [[buffer(15)]]
#define GLOBAL uint i [[thread_position_in_grid]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define TID uint tid [[thread_index_in_threadgroup]]
#define LANE uint lane [[thread_index_in_simdgroup]]
#define SIMD uint sg [[simdgroup_index_in_threadgroup]]

kernel void decision_embed(device const bfloat *weights, device const uint *ids,
                           device float *x, GLOBAL) {
  x[i] = float(weights[ids[i / 4096] * 4096 + i % 4096]);
}

// 128 threads, one threadgroup per full row or per output code.
inline float reduce_sum(float v, threadgroup float *tmp, uint sg, uint lane) {
  float part = simd_sum(v);
  if (!lane) tmp[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum(lane < 4 ? tmp[lane] : 0.f);
}

kernel void decision_norm(device const float *x, device const bfloat *weights,
                          device float *out, PARAM, GROUP, TID, SIMD, LANE) {
  threadgroup float tmp[4];
  x += (g.x + p[0]) * 4096;
  out += g.x * 4096;
  float sum = 0;
  for (uint j = tid; j < 4096; j += 128)
    sum += x[j] * x[j];
  float inv = 1.f / sqrt(reduce_sum(sum, tmp, sg, lane) / 4096.f + 1e-5f);
  for (uint j = tid; j < 4096; j += 128)
    out[j] = x[j] * inv * float(weights[j]);
}

kernel void decision_head(device const float *x, device const bfloat *head,
                          device const uint *codes, device float *logits,
                          GROUP, TID, SIMD, LANE) {
  threadgroup float tmp[4];
  head += codes[g.x] * 4096;
  float dot = 0;
  for (uint j = tid; j < 4096; j += 128)
    dot += x[j] * float(head[j]);
  float total = reduce_sum(dot, tmp, sg, lane);
  if (!tid) logits[g.x] = total;
}

inline float round_e4m3(float x) {
  if (abs(x) >= 448.f) return copysign(448.f, x);
  if (abs(x) < 0x1p-6f) return rint(x * 512.f) * 0x1p-9f;
  uint bits = as_type<uint>(x);
  return as_type<float>((bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u);
}

inline float round_e2m1(float x) {
  float a = abs(x);
  float v = a <= 2 ? rint(a * 2) * .5f : a <= 4 ? rint(a) : a <= 5 ? 4.f : 6.f;
  return copysign(v, x);
}

kernel void decision_quantize(device const float *x, device half *out, PARAM, GLOBAL) {
  float input = as_type<float>(p[0]);
  if (!p[1]) {
    out[i] = half(round_e4m3(x[i] / input));
    return;
  }
  float peak = abs(x[i]);
  for (ushort delta = 1; delta < 16; delta *= 2)
    peak = max(peak, simd_shuffle_xor(peak, delta));
  float block = round_e4m3(peak / (6.f * input));
  float scale = block * input;
  out[i] = scale ? half(round_e2m1(x[i] / scale) * block) : half(0);
}

constant half decision_fp4[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};

// Expand a single projection into reusable scratch. The low nibble is first.
kernel void decision_unpack(device const uchar *w, device const uchar *blocks,
                            device const float *lut, device half *out, PARAM, GLOBAL) {
  if (p[0]) {
    half scale = half(lut[blocks[i / 8]]);
    uchar pair = w[i];
    out[2 * i] = decision_fp4[pair & 15] * scale;
    out[2 * i + 1] = decision_fp4[pair >> 4] * scale;
  } else {
    out[i] = half(lut[w[i]]);
  }
}

// E4M3 and E2M1 * E4M3 are exactly representable in FP16. Apply the two
// non-power-of-two tensor scales only after the FP32 dot product.
kernel void decision_matmul(device half *x, device half *w, device float *y,
                            PARAM, GROUP) {
  using shape = dextents<int, 2>;
  tensor<device half, shape, tensor_inline> lhs(x, shape(p[0], p[2])),
      rhs(w, shape(p[0], p[1]));
  tensor<device float, shape, tensor_inline> dst(y, shape(p[1], p[2]));
  constexpr auto spec = matmul2d_descriptor(64, 64, int(dynamic_extent), false, true);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto a = lhs.slice(0, 64 * g.y);
  auto b = rhs.slice(0, 64 * g.x);
  auto c = dst.slice(64 * g.x, 64 * g.y);
  op.run(a, b, c);
}

kernel void decision_scale(device const float *product, device float *out, PARAM, GLOBAL) {
  float v = product[i] * as_type<float>(p[0]);
  out[i] = p[1] ? out[i] + v : v;
}

kernel void decision_swiglu(device float *gate, device const float *up, GLOBAL) {
  float v = gate[i];
  gate[i] = v * up[i] / (1.f + exp(-v));
}

kernel void decision_rope(device float *x, device const float *angles, PARAM, GLOBAL) {
  uint j = i % 64, pos = (i * 2) / p[0];
  uint idx = (i / 64) * 128 + j;
  float c = angles[pos * 128 + j], s = angles[pos * 128 + j + 64];
  float u = x[idx], v = x[idx + 64];
  x[idx] = u * c - v * s;
  x[idx + 64] = v * c + u * s;
}

// One group per query and head. Each SIMD group owns every fourth key.
// Only one row of the attention matrix lives in threadgroup memory.
kernel void decision_attention(device const float *q, device const float *k,
                               device const float *v, device float *out,
                               PARAM, GROUP, TID, LANE, SIMD) {
  threadgroup float scores[4096], tmp[4];
  uint keys = g.y < p[1] ? p[1] : p[0];
  uint offset = g.y * 4096 + g.x * 128;
  uint kv = (g.x / 4) * 128;
  float4 query = *(device const float4 *)(q + offset + lane * 4);
  float peak = -INFINITY;
  for (uint t = sg; t < keys; t += 4) {
    float4 key = *(device const float4 *)(k + t * 1024 + kv + lane * 4);
    float score = simd_sum(dot(query, key)) * 0.08838834764831845f;
    peak = max(peak, score);
    if (!lane) scores[t] = score;
  }
  if (!lane) tmp[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = simd_max(lane < 4 ? tmp[lane] : -INFINITY);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  for (uint t = tid; t < keys; t += 128) {
    float z = exp(scores[t] - peak);
    scores[t] = z;
    sum += z;
  }
  float inv = 1.f / reduce_sum(sum, tmp, sg, lane);
  float result = 0;
  for (uint t = 0; t < keys; ++t)
    result += (scores[t] * inv) * v[t * 1024 + kv + tid];
  out[offset + tid] = result;
}
