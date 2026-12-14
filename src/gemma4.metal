// Gemma 4 Unified 12B text tower. BF16 activations and FP32 reductions.
#include "kv_tiles.h"
using namespace metal;

#define PARAMS constant uint *p [[buffer(15)]]
#define INDEX uint i [[thread_position_in_grid]]

// The tied table is scaled only on entry. sqrt(3840) rounds to 62 in BF16.
kernel void gemma_embed_scale(device bfloat *x, device const uint *ids, PARAMS, INDEX) {
  if (i < p[0] && ids[i/3840]!=0xffffffffu) x[i] = bfloat(float(x[i]) * 62.f);
}

kernel void gemma_residual(device bfloat *x, device const bfloat *update,
                            device const bfloat *scale, PARAMS, INDEX) {
  if (i >= p[0]) return;
  bfloat sum = bfloat(float(x[i]) + float(update[i]));
  x[i] = p[1] ? bfloat(float(sum) * float(scale[0])) : sum;
}

kernel void gemma_geglu(device bfloat *gate, device const bfloat *up,
                         PARAMS, INDEX) {
  if (i >= p[0]) return;
  float a = float(gate[i]);
  // Saturate the tails before tanh. Metal fast::tanh can overflow on
  // large negative inputs even though the BF16 result is already zero.
  float z = 0.7978845608f * a * (1.f + 0.044715f * a * a);
  float g = 0.5f * a * (1.f + precise::tanh(clamp(z, -10.f, 10.f)));
  gate[i] = bfloat(float(bfloat(g)) * float(up[i]));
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
kernel void gemma_attention(device const bfloat *query, device const bfloat *kc,
                            device const bfloat *vc, device bfloat *out, device const uint *ends,
                            PARAMS, uint2 g [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  uint d = p[0], heads = p[1], end = p[2] + g.y + 1;
  uint start = d == 256 && end > 1024 ? end-1024 : 0;
  // Only local layers can see the rest of their image/frame.
  if(d==256)end=max(end,ends[g.y]);
  uint kv = g.x / (16 / heads), base = (g.y*16 + g.x)*d;
  float q[16], acc[16] = {};
  for (uint j = 0; j < d/32; ++j)
    q[j] = float(query[base + 32*j + lane]);
  float peak = -INFINITY, total = 0;
  for (uint t = start + sg; t < end; t += 8) {
    uint off = ((t % p[3])*heads + kv)*d + lane;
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

// A long global prefix leaves too few groups busy at decode. Partition
// the keys by position, with adjacent heads consuming the same K/V range.
// Records store an unnormalized vector, its maximum and its softmax mass.
kernel void gemma_global_parts(device const B *q, device const B *k,
                               device const B *v, device float *parts, PARAMS,
                               uint3 g [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  uint n = p[0] + g.z + 1, count = p[1];
  uint first = n * g.y / count, end = n * (g.y + 1) / count;
  uint head = g.z * 16 + g.x;
  float query[16], acc[16] = {};
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i)
    query[i] = float(q[head * 512 + i * 32 + lane]);
  float peak = -INFINITY, total = 0;
  for (uint t = first; t < end; ++t) {
    uint off = t * 512 + lane;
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
  uint head = g.y * 16 + g.x, count = p[0];
  device const float *src = parts + head * count * 514;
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
  out[head * 512 + tid] = B(acc.x / total);
  out[head * 512 + tid + 256] = B(acc.y / total);
}

// One group computes 16 queries against 32 keys per step. Each SIMD
// group keeps 128 channels of Q and the result in registers. Exchange
// partial QK scores so all channels use the same softmax (dense_attention).
// K/V rows are token-major. Local rows wrap, global rows never wrap.
template <uint D>
inline void gemma_prefill(device const B *q, device const B *k,
                          device const B *v, device B *out,
                          device const uint *ends, constant uint *p,
                          uint3 g, uint lane, uint sg,
                          threadgroup F8 *exchange) {
  constexpr uint heads = D == 256 ? 8 : 1;
  constexpr uint stride = D * heads;
  uint past = p[0], count = p[1], slots = p[2];
  uint2 at = kv_patch(lane);
  uint first = g.y * 16;
  uint2 row = first + at.y + uint2(0, 8);
  uint2 safe = min(row, uint2(count - 1));
  uint2 end = past + safe + 1;
  uint2 begin = D == 256 ? max(end, uint2(1024)) - 1024 : uint2(0);
  if (D == 256)
    end = max(end, uint2(ends[safe.x], ends[safe.y]));
  uint limit = simd_max(max(end.x, end.y));
  uint start = D == 256 ? max(past + first + 1, 1024u) - 1024 : 0;
  uint channel = sg * 128 + at.x;
  uint2 base = (safe * 16 + g.x) * D + channel;
  uint kv = g.x / (16 / heads) * D + channel;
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

#define GEMMA_PREFILL(NAME, D)                                                \
  kernel void NAME(device const B *q, device const B *k, device const B *v,    \
                   device B *out, device const uint *ends, PARAMS,            \
                   uint3 g [[threadgroup_position_in_grid]],                 \
                   uint lane [[thread_index_in_simdgroup]],                   \
                   uint sg [[simdgroup_index_in_threadgroup]]) {              \
    threadgroup F8 exchange[D / 128 * 64];                                   \
    gemma_prefill<D>(q, k, v, out, ends, p, g, lane, sg, exchange);           \
  }
GEMMA_PREFILL(gemma_local_prefill, 256)
GEMMA_PREFILL(gemma_global_prefill, 512)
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
