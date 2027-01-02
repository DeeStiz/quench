// Attention of the shared decoder for heads of 64 values (src/decoder_graph.c).
// Heads of 128 use the kernels of src/muse_glimmer.metal. Queries, keys and
// values are BF16; caches are [positions, kv_heads, 64]. Scores, exponentials
// and sums are FP32, with the softmax kept relative to the highest score so far.
#include "kv_tiles.h"
#ifdef QD_MMA_TILES
#include "head_blocks.h"
#endif

#define DECODER_P constant uint *p [[buffer(15)]]
#define DECODER_GROUP uint3 g [[threadgroup_position_in_grid]]
#define DECODER_SG uint sg [[simdgroup_index_in_threadgroup]]
#define DECODER_LANE uint lane [[thread_index_in_simdgroup]]

constant float SCALE = 0.125f; // 1 / sqrt(64)
// Below every score, and finite: fast::exp promises nothing for infinities.
constant float LOWEST = -1e30f;

// The current key counts toward the window. A zero window keeps all keys.
inline uint first_visible(uint position, uint window) {
  return window && position >= window ? position + 1u - window : 0u;
}

// One SIMD group scores HEADS query heads of one key/value head against its
// part of the row's keys, four keys at a time; a lane holds two channels. A
// row's result does not depend on the other rows of its dispatch.
// Records: 64 sums, the highest score and the total, per head and part.
// p: position, parts, heads, KV heads.
// Grid (heads / (HEADS * SIMD groups), parts, rows).
template <uint HEADS, bool SINKS>
inline void decoder_spans(device const B *q, device const B *k, device const B *v,
                          device const B *sinks, device float *records, constant uint *p,
                          uint3 g, uint sg, uint lane, uint simds) {
  typedef vec<B, 2> B2;
  uint keys = p[0] + g.z + 1u, parts = p[1], heads = p[2], kv_heads = p[3];
  uint head = (g.x * simds + sg) * HEADS, stride = kv_heads * 64u;
  uint base = SINKS ? first_visible(keys - 1u, p[4]) : 0u;
  uint first = base + uint(ulong(keys - base) * g.y / parts);
  uint stop = base + uint(ulong(keys - base) * (g.y + 1u) / parts);
  uint col = lane * 2u, at = head / (heads / kv_heads) * 64u + col;
  float2 query[HEADS], sum[HEADS];
  float peak[HEADS], total[HEADS];
#pragma clang loop unroll(full)
  for (uint h = 0; h < HEADS; ++h) {
    query[h] = float2(*(device const B2 *)(q + (ulong(g.z) * heads + head + h) * 64u + col)) * SCALE;
    sum[h] = 0.0f;
    // The sink contributes one score with no value, once across all parts.
    peak[h] = SINKS && !g.y ? float(sinks[head + h]) : LOWEST;
    total[h] = SINKS && !g.y ? 1.0f : 0.0f;
  }
  for (uint t = first; t < stop; t += 4u) {
    // Past the end the last key repeats, with a weight of zero.
    uint4 key = t + uint4(0, 1, 2, 3);
    bool4 used = key < stop;
    ulong4 from = ulong4(min(key, stop - 1u)) * stride + at;
    float2 kr[4], vr[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
      kr[i] = float2(*(device const B2 *)(k + from[i]));
      vr[i] = float2(*(device const B2 *)(v + from[i]));
    }
#pragma clang loop unroll(full)
    for (uint h = 0; h < HEADS; ++h) {
      float4 s = simd_sum(float4(dot(query[h], kr[0]), dot(query[h], kr[1]),
                                 dot(query[h], kr[2]), dot(query[h], kr[3])));
      s = select(LOWEST, s, used);
      float next = max(peak[h], max(max(s.x, s.y), max(s.z, s.w)));
      float keep = fast::exp(peak[h] - next);
      float4 e = select(0.0f, fast::exp(s - next), used);
      total[h] = total[h] * keep + ((e.x + e.y) + (e.z + e.w));
      float2 a = sum[h] * keep;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i)
        a = fma(e[i], vr[i], a);
      sum[h] = a;
      peak[h] = next;
    }
  }
#pragma clang loop unroll(full)
  for (uint h = 0; h < HEADS; ++h) {
    device float *out = records + ((ulong(g.z) * heads + head + h) * parts + g.y) * 66u;
    out[col] = sum[h].x;
    out[col + 1u] = sum[h].y;
    if (!lane) {
      out[64] = peak[h];
      out[65] = total[h];
    }
  }
}

#define DECODER_SPANS(NAME, HEADS)                                                                 \
  kernel void NAME(device const B *q, device const B *k, device const B *v,                        \
                   device float *records, DECODER_P, DECODER_GROUP, DECODER_SG, DECODER_LANE,      \
                   uint simds [[simdgroups_per_threadgroup]]) {                                    \
    decoder_spans<HEADS, false>(q, k, v, q, records, p, g, sg, lane, simds);                       \
  }
DECODER_SPANS(decoder_spans_64, 1)
DECODER_SPANS(decoder_spans_64_quad, 4)

kernel void decoder_spans_64_sinks(device const B *q, device const B *k, device const B *v,
                                   device const B *sinks, device float *records, DECODER_P,
                                   DECODER_GROUP, DECODER_SG, DECODER_LANE,
                                   uint simds [[simdgroups_per_threadgroup]]) {
  decoder_spans<4, true>(q, k, v, sinks, records, p, g, sg, lane, simds);
}

// Merge the parts of each head. p: parts, heads. Grid (heads, rows, 1), width 64.
kernel void decoder_merge_64(device const float *records, device B *out, DECODER_P, DECODER_GROUP,
                             uint tid [[thread_index_in_threadgroup]], DECODER_LANE) {
  uint parts = p[0];
  ulong head = ulong(g.y) * p[1] + g.x;
  device const float *from = records + head * parts * 66u;
  float highest = LOWEST;
  for (uint i = lane; i < parts; i += 32u)
    highest = max(highest, from[i * 66u + 64u]);
  highest = simd_max(highest);
  float sum = 0.0f, total = 0.0f;
  for (uint i = 0; i < parts; ++i) {
    device const float *r = from + i * 66u;
    float e = fast::exp(r[64] - highest);
    total += e * r[65];
    sum = fma(e, r[tid], sum);
  }
  out[head * 64u + tid] = B(sum / total);
}

#if defined(QUENCH_LINEAR_273)
// Same host ABI as the 16-row kernel. Each SIMD group owns a 32-row
// tile. Surplus groups return uniformly, including on an odd tail.
using Layout = matmul2d_cooperative_tensor_layout;
template <typename Op, typename L, typename R>
inline auto linear_result(thread Op &op, thread L &, thread R &) {
  return op.template get_destination_cooperative_tensor<L, R, float, int, Layout::linear>();
}

template <bool SINKS>
inline void prefill_64(device const B *q, device const B *k, device const B *v,
                       device const B *sinks, device B *out, constant uint *p, uint3 g,
                       uint sg, uint lane, uint simds) {
  uint past = p[0], count = p[1], heads = p[2], kv_heads = p[3];
  uint head = g.x * simds + sg, first = g.y * 32u;
  if (first >= count)
    return;
  uint limit = past + min(first + 32u, count);
  uint kv = head / (heads / kv_heads) * 64u;
  using shape = dextents<int, 2>;
  using matrix = tensor<device B, shape, tensor_inline>;
  matrix queries(const_cast<device B *>(q), shape(heads * 64, count));
  matrix keys(const_cast<device B *>(k), shape(kv_heads * 64, limit));
  matrix values(const_cast<device B *>(v), shape(kv_heads * 64, limit));
  constexpr auto score_desc = matmul2d_descriptor(32, 32, 64, false, true);
  constexpr auto value_desc = matmul2d_descriptor(32, 64, 32, false, false, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<score_desc, execution_simdgroup> score_op;
  matmul2d<value_desc, execution_simdgroup> value_op;
  auto a = queries.slice(head * 64, first);
  auto b = keys.slice(kv, 0);
  auto scores = linear_result(score_op, a, b);
  auto prob = value_op.get_left_input_cooperative_tensor<float, B, float, int, Layout::linear>();
  auto val = values.slice(kv, 0);
  auto acc = linear_result(value_op, prob, val);
  uint row = first + scores.get_multidimensional_index(ushort(0))[1];
  uint window = SINKS ? p[4] : 0u;
  uint begin = first_visible(past + first, window) & ~31u;
  uint low = first_visible(past + row, window);
  float peak = SINKS ? float(sinks[head]) * KV_LOG2E : LOWEST, total = SINKS ? 1.0f : 0.0f;
  for (ushort i = 0; i < 64; ++i)
    acc[i] = 0;
  for (uint t = begin; t < limit; t += 32) {
    auto key = keys.slice(kv, t);
    score_op.run(a, key, scores);
    float next = peak;
    for (ushort i = 0; i < 32; ++i) {
      scores[i] = t + i >= low && t + i <= past + row ? scores[i] * (SCALE * KV_LOG2E) : LOWEST;
      next = max(next, scores[i]);
    }
    float keep = fast::exp2(peak - next);
    peak = next;
    // Match the baseline's four partial sums and XOR reduction order.
    float4 mass = 0;
    for (ushort i = 0; i < 32; ++i) {
      float w = t + i >= low && t + i <= past + row ? fast::exp2(scores[i] - peak) : 0.0f;
      prob[i] = w;
      mass[(i / 4) % 4] += w;
    }
    total = total * keep + ((mass.x + mass.y) + (mass.z + mass.w));
    for (ushort i = 0; i < 64; ++i)
      acc[i] *= keep;
    auto value = values.slice(kv, t);
    value_op.run(prob, value, acc);
  }
  if (row < count) {
    float inv = 1.0f / total;
    for (ushort i = 0; i < 64; ++i)
      out[(ulong(row) * heads + head) * 64 + i] = B(acc[i] * inv);
  }
}
#elif defined(QD_MMA_TILES)
// Causal 64-channel prompt attention in 8x8 SIMD-group blocks via head_blocks.h.
// Each SIMD group processes its head's 16 rows in two 8-row passes with zero
// threadgroup memory and zero register spill across M1..M4.
struct DecoderRows64 {
  uint past, count, row0, heads, stride, kv, window;
  uint query(uint r) const { return (min(row0 + r, count - 1u) * heads) * 64u; }
  uint key(uint i) const { return i * stride + kv; }
  bool visible(uint r, uint i) const {
    uint row = row0 + r;
    if (row >= count)
      return false;
    uint pos = past + row;
    return i >= first_visible(pos, window) && i <= pos;
  }
};

template <bool SINKS>
inline void prefill_64(device const B *q, device const B *k, device const B *v,
                       device const B *sinks, device B *out, constant uint *p, uint3 g,
                       uint sg, uint lane, uint simds) {
  uint past = p[0], count = p[1], heads = p[2], kv_heads = p[3];
  uint head = g.x * simds + sg, first = g.y * 16u;
  uint window = SINKS ? p[4] : 0u;
  uint stride = kv_heads * 64u, kv = head / (heads / kv_heads) * 64u;
  uint2 at = block_coord(lane);
  float sink_peak = SINKS ? float(sinks[head]) * KV_LOG2E : -INFINITY;
  float sink_mass = SINKS ? 1.0f : 0.0f;
  for (uint r0 = first; r0 < min(first + 16u, count); r0 += 8u) {
    uint limit = past + min(r0 + 8u, count);
    uint begin = first_visible(past + r0, window);
    DecoderRows64 source = {past, count, r0, heads, stride, kv, window};
    HeadSums<64> sums;
    attend_head<64>(q + ulong(head) * 64u, k, v, source, begin, limit,
                    SCALE * KV_LOG2E, at, sums, sink_peak, sink_mass);
    uint row = r0 + at.y;
    if (row >= count)
      continue;
    float inv = 1.0f / sums.mass;
    device B *dst = out + (ulong(row) * heads + head) * 64u;
#pragma clang loop unroll(full)
    for (uint grp = 0; grp < 2u; ++grp)
#pragma clang loop unroll(full)
      for (uint e = 0; e < 2u; ++e)
        *(device B4 *)(dst + grp * 32u + (at.x + e) * 4u) = B4(sums.channels(grp, e) * inv);
  }
}
#else
// Causal attention of a prompt chunk on the 16x32x16 matrix steps of
// src/kv_tiles.h, one head and 16 rows per SIMD group.
// p: past, rows, heads, KV heads. Grid (heads / SIMD groups, (rows + 15) / 16, 1).
template <bool SINKS>
inline void prefill_64(device const B *q, device const B *k, device const B *v,
                       device const B *sinks, device B *out, constant uint *p, uint3 g,
                       uint sg, uint lane, uint simds) {
  uint past = p[0], count = p[1], heads = p[2], kv_heads = p[3];
  uint head = g.x * simds + sg, first = g.y * 16u;
  uint2 at = kv_patch(lane);
  uint2 row = first + at.y + uint2(0u, 8u), safe = min(row, uint2(count - 1u));
  uint limit = past + min(first + 16u, count);
  ulong2 base = (ulong2(safe) * heads + head) * 64u + at.x;
  uint stride = kv_heads * 64u, kv = head / (heads / kv_heads) * 64u + at.x;
  B8 query[4];
  F8 sum[4];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4u; ++i) {
    query[i] = kv_load_dev(q + base.x + i * 16u, q + base.y + i * 16u);
    sum[i] = F8(0.0f);
  }
  uint window = SINKS ? p[4] : 0u;
  uint begin = first_visible(past + first, window) & ~31u;
  uint2 low = uint2(first_visible(past + safe.x, window), first_visible(past + safe.y, window));
  float2 peak = SINKS ? float(sinks[head]) * KV_LOG2E : LOWEST, total = SINKS ? 1.0f : 0.0f;
  for (uint t = begin; t < limit; t += 32u) {
    // Past the end the last key repeats, and the mask drops it.
    ulong4 off = ulong4(min(t + at.y + uint4(0u, 8u, 16u, 24u), uint4(limit - 1u))) * stride + kv;
    F8 s[2] = {F8(0.0f), F8(0.0f)};
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i)
      kv_score_step(s[0], s[1], query[i], kv_load_dev(k + off.x + i * 16u, k + off.y + i * 16u),
                    kv_load_dev(k + off.z + i * 16u, k + off.w + i * 16u));
    float2 next = peak;
    bool seen[2][8];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i) {
        uint pos = t + f * 16u + at.x + (i & 3u);
        seen[f][i] = pos >= low[i >> 2] && pos <= past + safe[i >> 2];
        s[f][i] = seen[f][i] ? s[f][i] * (SCALE * KV_LOG2E) : LOWEST;
        next[i >> 2] = max(next[i >> 2], s[f][i]);
      }
    // Lanes 0, 1, 8 and 9 (and their peers) hold the same query rows.
    next = max(next, simd_shuffle_xor(next, 1));
    next = max(next, simd_shuffle_xor(next, 8));
    float2 keep = fast::exp2(peak - next), sums = 0.0f;
    peak = next;
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i) {
        s[f][i] = seen[f][i] ? fast::exp2(s[f][i] - peak[i >> 2]) : 0.0f;
        sums[i >> 2] += s[f][i];
      }
    sums += simd_shuffle_xor(sums, 1);
    sums += simd_shuffle_xor(sums, 8);
    total = total * keep + sums;
    F8 decay = F8(keep.x, keep.x, keep.x, keep.x, keep.y, keep.y, keep.y, keep.y);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; i += 2u) {
      sum[i] *= decay;
      sum[i + 1u] *= decay;
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2u; ++f) {
        device const B *a = v + off[f * 2u] + i * 16u, *b = v + off[f * 2u + 1u] + i * 16u;
        kv_value_step(sum[i], sum[i + 1u], s[f], kv_load_dev(a, b),
                      kv_load_dev(a + 16u, b + 16u));
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2u; ++h) {
    if (row[h] >= count)
      continue;
    float inv = 1.0f / total[h];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j)
        out[base[h] + i * 16u + j] = B(sum[i][4u * h + j] * inv);
  }
}
#endif

kernel void decoder_prefill_64(device const B *q, device const B *k, device const B *v,
                               device B *out, DECODER_P, DECODER_GROUP, DECODER_SG, DECODER_LANE,
                               uint simds [[simdgroups_per_threadgroup]]) {
  prefill_64<false>(q, k, v, q, out, p, g, sg, lane, simds);
}

kernel void decoder_prefill_64_sinks(device const B *q, device const B *k, device const B *v,
                                     device const B *sinks, device B *out, DECODER_P, DECODER_GROUP,
                                     DECODER_SG, DECODER_LANE, uint simds [[simdgroups_per_threadgroup]]) {
  prefill_64<true>(q, k, v, sinks, out, p, g, sg, lane, simds);
}
