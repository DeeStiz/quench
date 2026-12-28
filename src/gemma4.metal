// Gemma 4 text tower (12B Unified, 26B-A4B MoE, 31B Dense, E2B, E4B). BF16 activations and FP32 reductions.
#include "kv_tiles.h"
#include "gemma4_geglu.h"
using namespace metal;

#define PARAMS constant uint *p [[buffer(15)]]
#define INDEX uint i [[thread_position_in_grid]]

// The tied table is scaled only on entry (BF16-rounded sqrt(H)).
// p: count (m*H), H (0 -> 3840), scale_bits (0 -> 62.f).
kernel void gemma_embed_scale(device bfloat *x, device const uint *ids, PARAMS, INDEX) {
  uint h = p[1] ? p[1] : 3840u;
  float scale = p[2] ? as_type<float>(p[2]) : 62.f;
  if (i < p[0] && ids[i / h] != 0xffffffffu) x[i] = bfloat(float(x[i]) * scale);
}

kernel void gemma_residual(device bfloat *x, device const bfloat *update,
                            device const bfloat *scale, PARAMS, INDEX) {
  if (i >= p[0]) return;
  bfloat sum = bfloat(float(x[i]) + float(update[i]));
  x[i] = p[1] ? bfloat(float(sum) * float(scale[0])) : sum;
}

// Fuse post-block RMSNorm, residual add, optional layer scalar, and optional
// next-block RMSNorm per row (matches gemma_norm + gemma_residual + gemma_norm
// bit for bit while keeping update and x hot in L1 instead of 3 dispatches).
// p: H, eps_bits, has_scalar, do_next_norm. Grid (1, m, 1), width 256.
kernel void gemma_post_norm_residual(device const bfloat *update,
                                     device const bfloat *post_w,
                                     device const bfloat *scalar,
                                     device const bfloat *next_w,
                                     device bfloat *x, device bfloat *next_out,
                                     PARAMS,
                                     uint2 g [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  uint d = p[0], has_scalar = p[2], do_next = p[3];
  float eps = as_type<float>(p[1]);
  ulong base = ulong(g.y) * d;
  float ss = 0.f;
  for (uint c = tid; c < d; c += 256u) {
    float a = float(update[base + c]);
    ss = fma(a, a, ss);
  }
  threadgroup float sums[8];
  float part = simd_sum(ss);
  if (!lane) sums[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv_u = rsqrt(simd_sum(lane < 8u ? sums[lane] : 0.f) / float(d) + eps);
  float sc = has_scalar ? float(scalar[0]) : 1.f;
  float sq_x = 0.f;
  for (uint c = tid; c < d; c += 256u) {
    bfloat upd = bfloat(float(update[base + c]) * inv_u * float(post_w[c]));
    bfloat sum = bfloat(float(x[base + c]) + float(upd));
    bfloat xv = has_scalar ? bfloat(float(sum) * sc) : sum;
    x[base + c] = xv;
    if (do_next) {
      float fx = float(xv);
      sq_x = fma(fx, fx, sq_x);
    }
  }
  if (!do_next) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  part = simd_sum(sq_x);
  if (!lane) sums[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv_x = rsqrt(simd_sum(lane < 8u ? sums[lane] : 0.f) / float(d) + eps);
  for (uint c = tid; c < d; c += 256u)
    next_out[base + c] = bfloat(float(x[base + c]) * inv_x * float(next_w[c]));
}

kernel void gemma_geglu(device bfloat *gate, device const bfloat *up,
                         PARAMS, INDEX) {
  if (i >= p[0]) return;
  gate[i] = gemma_geglu_value(gate[i], up[i]);
}

// The inputs of every layer (E2B and E4B), 256 values each:
// y = (table * 16 + norm(y / sqrt(H)) * w) / sqrt(2). y holds the projection of
// the scaled embedding, table the unpacked rows of the tokens.
// p: layers, 1 / sqrt(H) bits, eps bits. Grid (layers, m), width 256.
kernel void gemma_layer_inputs(device bfloat *y, device const bfloat *table,
                               device const bfloat *w, PARAMS,
                               uint2 g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  ulong at = (ulong(g.y) * p[0] + g.x) * 256u + tid;
  float x = float(y[at]) * as_type<float>(p[1]);
  threadgroup float sums[8];
  float part = simd_sum(x * x);
  if (!lane) sums[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt(simd_sum(lane < 8 ? sums[lane] : 0.f) / 256.f + as_type<float>(p[2]));
  y[at] = bfloat((float(table[at]) * 16.f + x * inv * float(w[tid])) * M_SQRT1_2_F);
}

// gate[r] = gelu(gate[r]) * the inputs of one layer. p: layers, layer.
// Grid (m), width 256.
kernel void gemma_input_glu(device bfloat *gate, device const bfloat *inputs, PARAMS,
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  ulong at = ulong(row) * 256u + tid;
  gate[at] = gemma_geglu_value(gate[at], inputs[(ulong(row) * p[0] + p[1]) * 256u + tid]);
}

kernel void gemma_softcap(device bfloat *logits, PARAMS, INDEX) {
  if (i >= p[0]) return;
  float x = float(bfloat(float(logits[i]) / 30.f));
  logits[i] = bfloat(30.f * float(bfloat(precise::tanh(clamp(x, -10.f, 10.f)))));
}

// One group per vector. Full attention rotates 64 pairs separated by 256
// channels, with exponents based on the entire 512-channel head.
kernel void gemma_norm(device const bfloat *x, device const bfloat *w,
                        device bfloat *out, PARAMS,
                        uint2 g [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  uint d = p[0], base = (g.y * p[1] + g.x) * d;
  float ss = 0.f;
  for (uint c = tid; c < d; c += 256) {
    float a = float(x[base+c]);
    ss = fma(a, a, ss);
  }
  threadgroup float sums[8];
  float part = simd_sum(ss);
  if (!lane) sums[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt(simd_sum(lane < 8 ? sums[lane] : 0.f) / float(d) + 1e-6f);
  if (!p[2]) {
    for (uint c = tid; c < d; c += 256)
      out[base+c] = bfloat(float(x[base+c]) * inv * (p[3] ? 1.f : float(w[c])));
    return;
  }
  if (tid >= d/2) return;
  uint other = tid + d/2;
  float a = float(bfloat(float(x[base+tid]) * inv * float(w[tid])));
  float b = float(bfloat(float(x[base+other]) * inv * float(w[other])));
  float angle = (d == 512 && tid >= 64) ? 0.f :
    float(p[4] + g.y) / pow(d == 512 ? 1e6f : 1e4f, 2.f * float(tid) / float(d));
  float s = sin(angle), c = cos(angle);
  out[base+tid] = bfloat(a*c - b*s);
  out[base+other] = bfloat(a*s + b*c);
}

// Ring length includes the entire incoming chunk. Its last row cannot
// overwrite any of the first query's 1,024 visible keys.
kernel void gemma_append(device const bfloat *k, device const bfloat *v,
                          device bfloat *kc, device bfloat *vc, PARAMS, INDEX) {
  if (i >= p[0]*p[1]) return;
  uint slot = ((p[2] + i/p[0]) % p[3]) * p[0] + i%p[0];
  kc[slot] = k[i];
  vc[slot] = v[i];
}

// Eight disjoint key streams per query head. Combine their online softmax
// numerators using the same max correction as the denominators. Scale is 1.
template <uint WINDOW>
kernel void gemma_attention_kernel(device const bfloat *query, device const bfloat *kc,
                            device const bfloat *vc, device bfloat *out, device const uint *ends,
                            PARAMS, uint2 g [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  uint d = p[0], heads = p[1], end = p[2] + g.y + 1;
  uint n_heads = p[4] ? p[4] : 16u;
  uint start = d == 256 && end > WINDOW ? end-WINDOW : 0;
  // Only local layers can see the rest of their image/frame.
  if(d==256)end=max(end,ends[g.y]);
  uint kv = g.x / (n_heads / heads), base = (g.y * n_heads + g.x) * d;
  float q[16], acc[16] = {};
  for (uint j = 0; j < d/32; ++j)
    q[j] = float(query[base + 32*j + lane]);
  float peak = -INFINITY, total = 0;
  for (uint t = start + sg; t < end; t += 8) {
    ulong off = (ulong(t % p[3]) * heads + kv) * d + lane;
    float dot = 0;
    for (uint j = 0; j < d/32; ++j)
      dot = fma(q[j], float(kc[off + 32*j]), dot);
    float score = simd_sum(dot);
    float next = max(peak,score);
    float a = fast::exp(peak-next), b = fast::exp(score-next);
    total = total*a + b;
    for (uint j = 0; j < d/32; ++j)
      acc[j] = fma(b, float(vc[off + 32*j]), acc[j]*a);
    peak = next;
  }
  threadgroup float stats[16], partial[8*512];
  if (!lane) {
    stats[sg] = peak;
    stats[sg+8] = total;
  }
  for (uint j = 0; j < d/32; ++j)
    partial[sg*512 + 32*j + lane] = acc[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return;
  float global_max = simd_max(lane < 8 ? stats[lane] : -INFINITY);
  float denom = 0;
  for (uint j = 0; j < d/32; ++j) acc[j] = 0;
  for (uint s = 0; s < 8; ++s) {
    float factor = fast::exp(stats[s] - global_max);
    denom += stats[s+8] * factor;
    for (uint j = 0; j < d/32; ++j)
      acc[j] += partial[s*512 + 32*j + lane] * factor;
  }
  for (uint j = 0; j < d/32; ++j)
    out[base + 32*j + lane] = bfloat(acc[j]/denom);
}

// A sliding layer sees 1,024 positions, and 512 in E2B and E4B.
#define GEMMA_WINDOW(NAME, KERNEL, WINDOW)                                     \
  template [[host_name(NAME)]] kernel decltype(KERNEL<WINDOW>) KERNEL<WINDOW>;
GEMMA_WINDOW("gemma_attention", gemma_attention_kernel, 1024)
GEMMA_WINDOW("gemma_attention_w512", gemma_attention_kernel, 512)

// A long global prefix leaves too few groups busy at decode. Partition
// the keys by position, with adjacent heads consuming the same K/V range.
// Records store an unnormalized vector, its maximum and its softmax mass.
kernel void gemma_global_parts(device const B *q, device const B *k,
                               device const B *v, device float *parts, PARAMS,
                               uint3 g [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  uint n = p[0] + g.z + 1, count = p[1];
  uint n_heads = p[2] ? p[2] : 16u;
  uint kv_heads = p[3] ? p[3] : 1u;
  uint first = n * g.y / count, end = n * (g.y + 1) / count;
  uint head = g.z * n_heads + g.x;
  uint kv = g.x / (n_heads / kv_heads);
  float query[16], acc[16] = {};
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i)
    query[i] = float(q[head * 512 + i * 32 + lane]);
  float peak = -INFINITY, total = 0;
  for (uint t = first; t < end; ++t) {
    ulong off = (ulong(t) * kv_heads + kv) * 512u + lane;
    float dot = 0;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      dot = fma(query[i], float(k[off + 32*i]), dot);
    float score = simd_sum(dot);
    float next = max(peak, score);
    float a = fast::exp(peak-next), b = fast::exp(score-next);
    total = total*a + b;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      acc[i] = fma(b, float(v[off + 32*i]), acc[i]*a);
    peak = next;
  }
  device float *dst = parts + (head * count + g.y) * 514;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i)
    dst[i * 32 + lane] = acc[i];
  if (!lane) {
    dst[512] = peak;
    dst[513] = total;
  }
}

kernel void gemma_global_merge(device const float *parts, device B *out, PARAMS,
                               uint2 g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  uint count = p[0], n_heads = p[1] ? p[1] : 16u;
  uint head = g.y * n_heads + g.x;
  device const float *src = parts + ulong(head) * count * 514u;
  float peak = -INFINITY;
  for (uint i = lane; i < count; i += 32)
    peak = max(peak, src[i * 514 + 512]);
  peak = simd_max(peak);
  float2 acc = 0;
  float total = 0;
  for (uint i = 0; i < count; ++i) {
    device const float *r = src + i * 514;
    float a = fast::exp(r[512] - peak);
    total += a * r[513];
    acc += a * float2(r[tid], r[tid + 256]);
  }
  out[ulong(head) * 512u + tid] = B(acc.x / total);
  out[ulong(head) * 512u + tid + 256u] = B(acc.y / total);
}

// GQA-grouped global decode partition: one threadgroup owns all query heads
// sharing a single KV head (group = n_heads / kv_heads simdgroups) so each
// K/V row is fetched once in L1 with coalesced bfloat4 loads.
// p: pos, parts, n_heads, kv_heads. Grid (kv_heads, parts, m), width group*32.
kernel void gemma_global_gqa_parts(device const B *q, device const B *k,
                                   device const B *v, device float *parts,
                                   PARAMS, uint3 g [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  uint n = p[0] + g.z + 1u, count = p[1];
  uint n_heads = p[2], kv_heads = p[3];
  uint group = n_heads / kv_heads;
  uint first = n * g.y / count, end = n * (g.y + 1u) / count;
  uint head = g.z * n_heads + g.x * group + sg;
  uint col = lane * 4u;
  device const B *qp = q + ulong(head) * 512u + col;
  float4 q0 = float4(*(device const bfloat4 *)(qp));
  float4 q1 = float4(*(device const bfloat4 *)(qp + 128u));
  float4 q2 = float4(*(device const bfloat4 *)(qp + 256u));
  float4 q3 = float4(*(device const bfloat4 *)(qp + 384u));
  float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float peak = -INFINITY, total = 0.0f;
  for (uint t = first; t < end; ++t) {
    ulong off = (ulong(t) * kv_heads + g.x) * 512u + col;
    device const B *kp = k + off;
    float4 k0 = float4(*(device const bfloat4 *)(kp));
    float4 k1 = float4(*(device const bfloat4 *)(kp + 128u));
    float4 k2 = float4(*(device const bfloat4 *)(kp + 256u));
    float4 k3 = float4(*(device const bfloat4 *)(kp + 384u));
    float4 d4 = fma(q0, k0, fma(q1, k1, fma(q2, k2, q3 * k3)));
    float score = simd_sum((d4.x + d4.y) + (d4.z + d4.w));
    float next = max(peak, score);
    float a = fast::exp(peak - next), b = fast::exp(score - next);
    total = total * a + b;
    device const B *vp = v + off;
    a0 = fma(b, float4(*(device const bfloat4 *)(vp)), a0 * a);
    a1 = fma(b, float4(*(device const bfloat4 *)(vp + 128u)), a1 * a);
    a2 = fma(b, float4(*(device const bfloat4 *)(vp + 256u)), a2 * a);
    a3 = fma(b, float4(*(device const bfloat4 *)(vp + 384u)), a3 * a);
    peak = next;
  }
  device float *dst = parts + (ulong(head) * count + g.y) * 514u;
  dst[col + 0u] = a0.x; dst[col + 1u] = a0.y; dst[col + 2u] = a0.z; dst[col + 3u] = a0.w;
  dst[col + 128u] = a1.x; dst[col + 129u] = a1.y; dst[col + 130u] = a1.z; dst[col + 131u] = a1.w;
  dst[col + 256u] = a2.x; dst[col + 257u] = a2.y; dst[col + 258u] = a2.z; dst[col + 259u] = a2.w;
  dst[col + 384u] = a3.x; dst[col + 385u] = a3.y; dst[col + 386u] = a3.z; dst[col + 387u] = a3.w;
  if (!lane) {
    dst[512] = peak;
    dst[513] = total;
  }
}

// Partitioned, GQA-grouped sliding-window decode (d = 256, causal, branchless
// ring wrap). Saturates wide Apple GPUs across the window.
// p: pos, parts, slots, n_heads, kv_heads. Grid (kv_heads, parts, m), width group*32.
template <uint WINDOW>
kernel void gemma_local_gqa_kernel(device const B *q, device const B *k,
                                  device const B *v, device float *parts,
                                  PARAMS, uint3 g [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  uint end = p[0] + g.z + 1u, count = p[1], slots = p[2];
  uint n_heads = p[3], kv_heads = p[4];
  uint group = n_heads / kv_heads;
  uint start = end > WINDOW ? end - WINDOW : 0u;
  uint len = end - start;
  uint first = start + len * g.y / count;
  uint stop = start + len * (g.y + 1u) / count;
  uint head = g.z * n_heads + g.x * group + sg;
  uint col = lane * 4u;
  device const B *qp = q + ulong(head) * 256u + col;
  float4 q0 = float4(*(device const bfloat4 *)(qp));
  float4 q1 = float4(*(device const bfloat4 *)(qp + 128u));
  float4 a0 = 0.0f, a1 = 0.0f;
  float peak = -INFINITY, total = 0.0f;
  uint slot = first % slots;
  for (uint t = first; t < stop; ++t) {
    ulong off = (ulong(slot) * kv_heads + g.x) * 256u + col;
    device const B *kp = k + off;
    float4 k0 = float4(*(device const bfloat4 *)(kp));
    float4 k1 = float4(*(device const bfloat4 *)(kp + 128u));
    float4 d4 = fma(q0, k0, q1 * k1);
    float score = simd_sum((d4.x + d4.y) + (d4.z + d4.w));
    float next = max(peak, score);
    float a = fast::exp(peak - next), b = fast::exp(score - next);
    total = total * a + b;
    device const B *vp = v + off;
    a0 = fma(b, float4(*(device const bfloat4 *)(vp)), a0 * a);
    a1 = fma(b, float4(*(device const bfloat4 *)(vp + 128u)), a1 * a);
    peak = next;
    if (++slot == slots) slot = 0u;
  }
  device float *dst = parts + (ulong(head) * count + g.y) * 258u;
  dst[col + 0u] = a0.x; dst[col + 1u] = a0.y; dst[col + 2u] = a0.z; dst[col + 3u] = a0.w;
  dst[col + 128u] = a1.x; dst[col + 129u] = a1.y; dst[col + 130u] = a1.z; dst[col + 131u] = a1.w;
  if (!lane) {
    dst[256] = peak;
    dst[257] = total;
  }
}

GEMMA_WINDOW("gemma_local_gqa_parts", gemma_local_gqa_kernel, 1024)
GEMMA_WINDOW("gemma_local_gqa_parts_w512", gemma_local_gqa_kernel, 512)
#undef GEMMA_WINDOW

kernel void gemma_local_merge(device const float *parts, device B *out, PARAMS,
                              uint2 g [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  uint count = p[0], n_heads = p[1];
  uint head = g.y * n_heads + g.x;
  device const float *src = parts + ulong(head) * count * 258u;
  float peak = -INFINITY;
  for (uint i = lane; i < count; i += 32u)
    peak = max(peak, src[i * 258u + 256u]);
  peak = simd_max(peak);
  float2 acc = 0.0f;
  float total = 0.0f;
  for (uint i = 0; i < count; ++i) {
    device const float *r = src + i * 258u;
    float a = fast::exp(r[256] - peak);
    total += a * r[257];
    acc += a * float2(r[tid], r[tid + 128u]);
  }
  out[ulong(head) * 256u + tid] = B(acc.x / total);
  out[ulong(head) * 256u + tid + 128u] = B(acc.y / total);
}

#ifdef QD_MMA_TILES
#include "attention_blocks.h"
// Keys or values of one head, D channels each. Rows are token-major, so those
// of the other heads lie between them.
template <uint D> struct CacheTokens {
  enum { DIM = D };
  device const B *base;
  vec<B, 8> load(uint offset, uint channel) const {
    return *(device const vec<B, 8> *)(base + (offset + channel));
  }
};

// Eight query rows of one head, from row0. Local rows (WINDOW > 0) see the last
// WINDOW keys of a ring, and rows of an image also those after them, to ends[].
template <uint D, uint WINDOW> struct PromptRows {
  enum { PICKED = true }; // The offsets take a product and a wrap each.
  device const uint *ends;
  uint past, count, row0, heads, head;
  uint stride, slots, lap, limit; // lap: the key in slot 0 before a wrap
  uint query(uint r) const { return (min(row0 + r, count - 1) * heads + head) * D; }
  uint key(uint i) const {
    uint slot = min(i, limit - 1) - lap;
    return (WINDOW && slot >= slots ? slot - slots : slot) * stride;
  }
  uint2 visible(uint r) const {
    if (row0 + r >= count)
      return 0;
    uint end = past + row0 + r + 1;
    return WINDOW ? uint2(max(end, WINDOW) - WINDOW, max(end, ends[row0 + r])) : uint2(0, end);
  }
  uint block_end(uint) const { return limit; }
};

// Take 8 of the 16 rows at a time. The sums of 16 would spill registers.
template <uint D, uint WINDOW>
inline void gemma_prefill(device const B *q, device const B *k,
                          device const B *v, device B *out,
                          device const uint *ends, constant uint *p, uint3 g,
                          uint lane, uint sg, threadgroup Window<1, 4, 4> &window) {
  uint past = p[0], count = p[1], slots = p[2];
  uint n_heads = p[3] ? p[3] : 16u;
  uint heads = p[4] ? p[4] : (D == 256 ? 8u : 1u);
  uint kv = g.x / (n_heads / heads) * D;
  uint2 at = block_coord(lane);
  for (uint row0 = g.y * 16; row0 < min(count, g.y * 16 + 16); row0 += 8) {
    PromptRows<D, WINDOW> rows = {ends, past, count, row0, n_heads, g.x, D * heads, slots, 0, 0};
    uint first = rows.visible(0).x;
    // The ring has room for all the keys of a step, so they wrap once at most.
    if (WINDOW)
      rows.lap = first - first % slots;
    rows.limit = simd_max(rows.visible(at.y).y);
    Attention<1, 4> sums;
    attend(q, CacheTokens<D>{k + kv}, CacheTokens<D>{v + kv}, rows, first, rows.limit, 1.f, at,
           sg, window, sums);
    uint row = row0 + at.y;
    if (row >= count)
      continue;
    float inverse = 1.f / sums.denom[0];
    uint to = (row * n_heads + g.x) * D + sg * 128 + at.x * 4;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 32; ++i)
      out[to + i / 8 * 32 + i % 8] =
          B(sums.out[0][i / 8][i % 4].thread_elements()[i % 8 / 4] * inverse);
  }
}

#define GEMMA_PREFILL(NAME, D, WINDOW)                                         \
  kernel void NAME(device const B *q, device const B *k, device const B *v,    \
                   device B *out, device const uint *ends, PARAMS,             \
                   uint3 g [[threadgroup_position_in_grid]],                   \
                   uint lane [[thread_index_in_simdgroup]],                    \
                   uint sg [[simdgroup_index_in_threadgroup]]) {               \
    threadgroup Window<1, 4, 4> window;                                        \
    gemma_prefill<D, WINDOW>(q, k, v, out, ends, p, g, lane, sg, window);      \
  }
#else
// One group computes 16 queries against 32 keys per step. Each SIMD
// group keeps 128 channels of Q and the result in registers. Exchange
// partial QK scores so all channels use the same softmax (dense_attention).
// K/V rows are token-major. Local rows wrap, global rows never wrap.
template <uint D, uint WINDOW>
inline void gemma_prefill(device const B *q, device const B *k,
                          device const B *v, device B *out,
                          device const uint *ends, constant uint *p,
                          uint3 g, uint lane, uint sg,
                          threadgroup F8 *exchange) {
  uint past = p[0], count = p[1], slots = p[2];
  uint n_heads = p[3] ? p[3] : 16u;
  uint heads = p[4] ? p[4] : (D == 256 ? 8u : 1u);
  uint stride = D * heads;
  uint2 at = kv_patch(lane);
  uint first = g.y * 16;
  uint2 row = first + at.y + uint2(0, 8);
  uint2 safe = min(row, uint2(count - 1));
  uint2 end = past + safe + 1;
  uint2 begin = D == 256 ? max(end, uint2(WINDOW)) - WINDOW : uint2(0);
  if (D == 256)
    end = max(end, uint2(ends[safe.x], ends[safe.y]));
  uint limit = simd_max(max(end.x, end.y));
  uint start = D == 256 ? max(past + first + 1, WINDOW) - WINDOW : 0;
  uint channel = sg * 128 + at.x;
  uint2 base = (safe * n_heads + g.x) * D + channel;
  uint kv = (g.x / (n_heads / heads)) * D + channel;
  B8 query[8];
  F8 acc[8];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8; ++i) {
    query[i] = kv_load_dev(q + base.x + i * 16, q + base.y + i * 16);
    acc[i] = F8(0.f);
  }
  float2 peak = -INFINITY, total = 0;
  for (uint t = start; t < limit; t += 32) {
    // Clamp tile reads before masking so the final tile never reads
    // unwritten cache rows, even at capacity or after a ring wrap.
    uint4 keys = min(t + at.y + uint4(0, 8, 16, 24), uint4(limit - 1));
    if (D == 256) keys %= slots;
    uint4 off = keys * stride + kv;
    F8 scores[2] = {F8(0.f), F8(0.f)};
#pragma clang loop unroll(full)
    for (uint c = 0; c < 128; c += 16)
      kv_score_step(scores[0], scores[1], query[c / 16],
                    kv_load_dev(k + off.x + c, k + off.y + c),
                    kv_load_dev(k + off.z + c, k + off.w + c));
    exchange[sg * 64 + lane] = scores[0];
    exchange[sg * 64 + 32 + lane] = scores[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2; ++f) {
      uint i = f * 32 + lane;
      scores[f] = exchange[i] + exchange[64 + i];
      if (D == 512)
        scores[f] += exchange[128 + i] + exchange[192 + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 next = peak;
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2; ++f) {
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; ++i) {
        uint h = i >> 2, key = t + f * 16 + at.x + (i & 3);
        float z = key >= begin[h] && key < end[h]
                    ? scores[f][i] * KV_LOG2E : -INFINITY;
        scores[f][i] = z;
        next[h] = max(next[h], z);
      }
    }
    // Lanes 0, 1, 8 and 9 (and their peers) share the same query rows.
    next = max(next, simd_shuffle_xor(next, 1));
    next = max(next, simd_shuffle_xor(next, 8));
    float2 weight = fast::exp2(peak - next);
    peak = next;
    float2 sum = 0;
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2; ++f) {
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; ++i) {
        scores[f][i] = fast::exp2(scores[f][i] - peak[i >> 2]);
        sum[i >> 2] += scores[f][i];
      }
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    total = total * weight + sum;
    F8 scale = F8(weight.x, weight.x, weight.x, weight.x,
                  weight.y, weight.y, weight.y, weight.y);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8; i += 2) {
      acc[i] *= scale;
      acc[i + 1] *= scale;
      uint c = i * 16;
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2; ++f) {
        device const B *a = v + off[f * 2] + c;
        device const B *b = v + off[f * 2 + 1] + c;
        kv_value_step(acc[i], acc[i + 1], scores[f],
                      kv_load_dev(a, b), kv_load_dev(a + 16, b + 16));
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2; ++h) {
    if (row[h] >= count) continue;
    float inv = 1.f / total[h];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j)
        out[base[h] + i * 16 + j] = B(acc[i][4*h+j] * inv);
  }
}

#define GEMMA_PREFILL(NAME, D, WINDOW)                                         \
  kernel void NAME(device const B *q, device const B *k, device const B *v,    \
                   device B *out, device const uint *ends, PARAMS,            \
                   uint3 g [[threadgroup_position_in_grid]],                 \
                   uint lane [[thread_index_in_simdgroup]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]]) {              \
    threadgroup F8 exchange[D / 128 * 64];                                   \
    gemma_prefill<D, WINDOW>(q, k, v, out, ends, p, g, lane, sg, exchange);   \
  }
#endif
GEMMA_PREFILL(gemma_local_prefill, 256, 1024)
GEMMA_PREFILL(gemma_local_prefill_w512, 256, 512)
GEMMA_PREFILL(gemma_global_prefill, 512, 0)
#undef GEMMA_PREFILL

// One threadgroup per verification row. Resolve ties by smallest token ID.
kernel void gemma_pick(device const bfloat *x, device uint *tokens,
                       PARAMS, uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  float best=-INFINITY;
  uint idx=0xffffffffu;
  for(uint i=tid;i<p[0];i+=256){
    if(i==258882 || i==258883)continue;
    float v=float(x[row*p[0]+i]);
    if(v>best){best=v;idx=i;}
  }
  threadgroup float peaks[8];
  threadgroup uint ids[8];
  float peak=simd_max(best);
  uint id=simd_min(best==peak?idx:0xffffffffu);
  if(!lane){peaks[sg]=peak;ids[sg]=id;}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(!sg){
    best=lane<8?peaks[lane]:-INFINITY;
    peak=simd_max(best);
    id=simd_min(lane<8 && best==peak?ids[lane]:0xffffffffu);
    if(!lane)tokens[row]=id;
  }
}
