// Kernels of latent attention (src/latent_attention.h). A cached row holds 512
// latent channels and 64 rotated ones, BF16. Scores, exponentials and sums are
// FP32, with the softmax kept relative to the highest score so far.
#include "kv_tiles.h"
#include "step_products.h"

#define LATENT_P constant uint *p [[buffer(15)]]
#define LATENT_GROUP uint3 g [[threadgroup_position_in_grid]]
#define LATENT_TID uint tid [[thread_index_in_threadgroup]]
#define LATENT_SG uint sg [[simdgroup_index_in_threadgroup]]
#define LATENT_LANE uint lane [[thread_index_in_simdgroup]]

constant uint LATENT = 512, ROTARY = 64, PLAIN = 192, VALUE = 256;
constant uint ROW = LATENT + ROTARY, QUERY = PLAIN + ROTARY;
constant float SCALE = 0.0625f; // 1 / sqrt(QUERY)
// Below every score, and finite: fast::exp promises nothing for infinities.
constant float LOWEST = -1e30f;

// (x, y) turned by the angle of a pair at a position.
static inline float2 latent_turn(float2 v, float angle) {
  float s = sin(angle), c = cos(angle);
  return float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

// Cache a row: RMSNorm of the latent, and the rest rotated in adjacent pairs.
// p: start, eps. Grid (1, rows, 1), width 256.
kernel void latent_append(device const B *x, device const B *w, device const float *frequencies,
                          device B *cache, LATENT_P, LATENT_GROUP, LATENT_TID, LATENT_SG) {
  threadgroup float sums[8];
  device const B *in = x + ulong(g.y) * ROW;
  device B *out = cache + ulong(p[0] + g.y) * ROW;
  float2 v = float2(in[tid], in[tid + 256u]);
  sums[sg] = simd_sum(dot(v, v));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float square = 0.0f;
  for (uint i = 0; i < 8u; ++i)
    square += sums[i];
  float inv = rsqrt(square / float(LATENT) + as_type<float>(p[1]));
  out[tid] = B(v.x * inv * float(w[tid]));
  out[tid + 256u] = B(v.y * inv * float(w[tid + 256u]));
  if (tid >= ROTARY / 2u)
    return;
  uint at = LATENT + 2u * tid;
  float2 r = latent_turn(float2(in[at], in[at + 1u]), float(p[0] + g.y) * frequencies[tid]);
  out[at] = B(r.x);
  out[at + 1u] = B(r.y);
}

// Split a query head of [rows, heads, 256] into its plain channels and its
// rotated ones. Head h of row r becomes vector h * p[2] + r * p[3] of both.
// p: heads, start, head stride, row stride. Grid (heads, rows, 1), width 128.
kernel void latent_query(device const B *x, device const float *frequencies, device B *plain,
                         device B *rotary, LATENT_P, LATENT_GROUP, LATENT_TID) {
  device const B *in = x + (ulong(g.y) * p[0] + g.x) * QUERY;
  ulong to = ulong(g.x) * p[2] + ulong(g.y) * p[3];
  if (tid < PLAIN / 2u) {
    plain[to * PLAIN + 2u * tid] = in[2u * tid];
    plain[to * PLAIN + 2u * tid + 1u] = in[2u * tid + 1u];
    return;
  }
  uint i = tid - PLAIN / 2u;
  float2 r = latent_turn(float2(in[2u * tid], in[2u * tid + 1u]),
                         float(p[1] + g.y) * frequencies[i]);
  rotary[to * ROTARY + 2u * i] = B(r.x);
  rotary[to * ROTARY + 2u * i + 1u] = B(r.y);
}

// y[r, h, n] = x[r, h, :] . W[h, n, :], one output per thread.
// p: K (% 16), N, group, heads. Grid (N / 256, heads, rows), width 256.
template <uint BITS>
kernel void latent_heads(device const B *x, device const uint *w, device const B *scales,
                         device const B *biases, device B *y, LATENT_P, LATENT_GROUP, LATENT_TID) {
  uint K = p[0], N = p[1], n = g.x * 256u + tid, shift = ctz(p[2]);
  if (n >= N)
    return;
  ulong vector = ulong(g.z) * p[3] + g.y;
  device const B4 *in = (device const B4 *)(x + vector * K);
  step_column c = step_column_at<BITS>(w, scales, biases, g.y * N + n, K);
  float sum = 0.0f;
  for (uint at = 0; at < K; at += 16u) {
    half4 v[4];
    step_weights<BITS>(c, at, shift, v);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i)
      sum += dot(float4(in[at / 4u + i]), float4(v[i]));
  }
  y[vector * N + n] = B(sum);
}
#define LATENT_HEADS(BITS)                                                                         \
  template [[host_name("latent_heads_q" #BITS)]] kernel void latent_heads<BITS>(                   \
      device const B *, device const uint *, device const B *, device const B *, device B *,       \
      constant uint *, uint3, uint);
LATENT_HEADS(4)
LATENT_HEADS(5)
LATENT_HEADS(6)
LATENT_HEADS(8)

// One SIMD group scores four heads against its part of a row's keys and sums
// the latents, which every head shares, so each cached row is loaded once. A
// lane holds 16 latent channels and two rotated ones. A row's result does not
// depend on the other rows of its dispatch.
// Records: 512 sums, the highest score and the total, per head and part.
// p: position, parts, heads. Grid (heads / 4, parts, rows), width 32.
kernel void latent_spans(device const B *q, device const B *r, device const B *cache,
                         device float *records, LATENT_P, LATENT_GROUP, LATENT_LANE) {
  constexpr uint HEADS = 4;
  typedef vec<B, 2> B2;
  uint keys = p[0] + g.z + 1u, parts = p[1], heads = p[2], head = g.x * HEADS;
  uint first = uint(ulong(keys) * g.y / parts), stop = uint(ulong(keys) * (g.y + 1u) / parts);
  uint col = lane * 16u, turn = lane * 2u;
  B4 query[HEADS][4];
  float2 rotary[HEADS];
  float4 sum[HEADS][4];
  float4 peak = LOWEST, total = 0.0f; // one component per head
#pragma clang loop unroll(full)
  for (uint h = 0; h < HEADS; ++h) {
    ulong vector = ulong(g.z) * heads + head + h;
    rotary[h] = float2(*(device const B2 *)(r + vector * ROTARY + turn));
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
      query[h][i] = *(device const B4 *)(q + vector * LATENT + col + 4u * i);
      sum[h][i] = 0.0f;
    }
  }
  for (uint t = first; t < stop; t += 2u) {
    // Past the end the last key repeats, with a weight of zero.
    bool used = t + 1u < stop;
    device const B *row[2] = {cache + ulong(t) * ROW, cache + ulong(used ? t + 1u : t) * ROW};
    B4 key[2][4];
    float4 s[2];
#pragma clang loop unroll(full)
    for (uint k = 0; k < 2u; ++k) {
      float2 kr = float2(*(device const B2 *)(row[k] + LATENT + turn));
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i)
        key[k][i] = *(device const B4 *)(row[k] + col + 4u * i);
#pragma clang loop unroll(full)
      for (uint h = 0; h < HEADS; ++h) {
        float a = dot(rotary[h], kr);
#pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i)
          a += dot(float4(query[h][i]), float4(key[k][i]));
        s[k][h] = a;
      }
    }
    s[0] = simd_sum(s[0]) * SCALE;
    s[1] = used ? simd_sum(s[1]) * SCALE : LOWEST;
    float4 next = max(peak, max(s[0], s[1]));
    float4 keep = fast::exp(peak - next), e0 = fast::exp(s[0] - next);
    float4 e1 = used ? fast::exp(s[1] - next) : 0.0f;
    total = total * keep + (e0 + e1);
    peak = next;
#pragma clang loop unroll(full)
    for (uint h = 0; h < HEADS; ++h)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i)
        sum[h][i] = fma(e1[h], float4(key[1][i]),
                        fma(e0[h], float4(key[0][i]), sum[h][i] * keep[h]));
  }
#pragma clang loop unroll(full)
  for (uint h = 0; h < HEADS; ++h) {
    device float *out = records + ((ulong(g.z) * heads + head + h) * parts + g.y) * (LATENT + 2u);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j)
        out[col + 4u * i + j] = sum[h][i][j];
    if (!lane) {
      out[LATENT] = peak[h];
      out[LATENT + 1u] = total[h];
    }
  }
}

// Merge the parts of each head. p: parts, heads. Grid (heads, rows, 1), width 256.
kernel void latent_merge(device const float *records, device B *out, LATENT_P, LATENT_GROUP,
                         LATENT_TID, LATENT_LANE) {
  uint parts = p[0], stride = LATENT + 2u;
  ulong head = ulong(g.y) * p[1] + g.x;
  device const float *from = records + head * parts * stride;
  float highest = LOWEST;
  for (uint i = lane; i < parts; i += 32u)
    highest = max(highest, from[i * stride + LATENT]);
  highest = simd_max(highest);
  float2 sum = 0.0f;
  float total = 0.0f;
  for (uint i = 0; i < parts; ++i) {
    device const float *r = from + i * stride;
    float e = fast::exp(r[LATENT] - highest);
    total += e * r[LATENT + 1u];
    sum = fma(e, float2(r[tid], r[tid + 256u]), sum);
  }
  out[head * LATENT + tid] = B(sum.x / total);
  out[head * LATENT + tid + 256u] = B(sum.y / total);
}

// Heads as the experts of src/staged.metal: tile t of 16 rows belongs to head
// t / tiles, and a run takes up to four tiles of one head.
// p: heads, tiles. Grid (heads * tiles / 256, 1, 1), width 256.
kernel void latent_tiles(device uint *owner, device uint *runs, LATENT_P,
                         uint i [[thread_position_in_grid]]) {
  uint heads = p[0], tiles = p[1], each = (tiles + 3u) / 4u;
  if (i < heads * tiles)
    owner[i] = i / tiles;
  if (!i)
    runs[0] = heads * each;
  if (i < heads * each) {
    uint first = i % each * 4u;
    runs[1u + i] = (i / each * tiles + first) | min(4u, tiles - first) << 24;
  }
}

// Turn the rotated channels of the query heads [rows, heads, 256] in place.
// p: heads, start. Grid (heads, rows, 1), width 32.
kernel void latent_turn_queries(device B *q, device const float *frequencies, LATENT_P,
                                LATENT_GROUP, LATENT_TID) {
  device B *at = q + (ulong(g.y) * p[0] + g.x) * QUERY + PLAIN + 2u * tid;
  float2 r = latent_turn(float2(at[0], at[1]), float(p[1] + g.y) * frequencies[tid]);
  at[0] = B(r.x);
  at[1] = B(r.y);
}

// Unpack a bank of matrices [heads, N, K] to BF16, as [heads, N, K] or with
// p[4] as [heads, K, N]. p: heads, N, K, group, transpose.
// Grid (heads * N * K / 4096, 1, 1), width 256, 16 weights per thread.
template <uint BITS>
kernel void latent_matrices(device const uint *w, device const B *scales, device const B *biases,
                            device B *out, LATENT_P, uint i [[thread_position_in_grid]]) {
  uint N = p[1], K = p[2], runs = K / 16u, row = i / runs, at = i % runs * 16u;
  if (row >= p[0] * N)
    return;
  half4 v[4];
  step_weights<BITS>(step_column_at<BITS>(w, scales, biases, row, K), at, ctz(p[3]), v);
  ulong bank = ulong(row / N) * N * K;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 16u; ++j)
    out[bank + (p[4] ? (at + j) * N + row % N : row % N * K + at + j)] = B(v[j / 4u][j % 4u]);
}
#define LATENT_MATRICES(BITS)                                                                      \
  template [[host_name("latent_matrices_q" #BITS)]] kernel void latent_matrices<BITS>(             \
      device const uint *, device const B *, device const B *, device B *, constant uint *, uint);
LATENT_MATRICES(4)
LATENT_MATRICES(5)
LATENT_MATRICES(6)
LATENT_MATRICES(8)

// Keys and values of some heads from the cached latents, BF16 [heads, keys, 256]
// each. A SIMD group makes 32 channels of 16 keys: six groups the plain part of
// the keys, eight the values, and two copy the rotated part of the keys.
// embed: [heads, 512, 192], unembed: [heads, 512, 256], both from latent_matrices.
// p: first head, keys. Grid (heads, (keys + 15) / 16, 2), width 256.
kernel void latent_expand(device const B *cache, device const B *embed, device const B *unembed,
                          device B *k, device B *v, LATENT_P, LATENT_GROUP, LATENT_SG,
                          LATENT_LANE) {
  uint keys = p[1], first = g.y * 16u, run = g.z * 8u + sg;
  ulong head = p[0] + g.x, bank = ulong(g.x) * keys;
  if (run >= 14u) {
    uint t = first + lane % 16u, at = (run - 14u) * 32u + lane / 16u * 16u;
    if (t >= keys)
      return;
    device const B4 *from = (device const B4 *)(cache + ulong(t) * ROW + LATENT + at);
    device B4 *to = (device B4 *)(k + (bank + t) * QUERY + PLAIN + at);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i)
      to[i] = from[i];
    return;
  }
  bool value = run >= PLAIN / 32u;
  uint N = value ? VALUE : PLAIN, col = (value ? run - PLAIN / 32u : run) * 32u;
  uint2 at = kv_patch(lane);
  uint2 row = first + at.y + uint2(0u, 8u);
  ulong2 from = ulong2(min(row, uint2(keys - 1u))) * ROW + at.x;
  device const B *w = (value ? unembed : embed) + head * LATENT * N + col + at.x;
  F8 sum[2] = {F8(0.0f), F8(0.0f)};
  for (uint j = 0; j < LATENT; j += 16u) {
    device const B *a = w + (j + at.y) * N, *b = a + 8u * N;
    kv_value_step(sum[0], sum[1], kv_load_dev(cache + from.x + j, cache + from.y + j),
                  kv_load_dev(a, b), kv_load_dev(a + 16u, b + 16u));
  }
  device B *out = (value ? v : k) + bank * 256u + col + at.x;
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2u; ++h) {
    if (row[h] >= keys)
      continue;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2u; ++i)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j)
        out[ulong(row[h]) * 256u + i * 16u + j] = B(sum[i][4u * h + j]);
  }
}

// Causal attention of a short prompt chunk on the 16x32x16 matrix steps of
// src/kv_tiles.h, one head and 16 rows per threadgroup. Each of its four SIMD
// groups holds 128 latent channels and 16 rotated ones, and adds the scores of
// the others to its own.
// q: [heads, padded rows, 512], r: [heads, padded rows, 64], out as q.
// p: past, rows, padded rows. Grid (heads, (rows + 15) / 16, 1), width 128.
kernel void latent_prefill(device const B *q, device const B *r, device const B *cache,
                           device B *out, LATENT_P, LATENT_GROUP, LATENT_SG, LATENT_LANE) {
  constexpr uint COLUMNS = 8; // runs of 16 latent channels in a SIMD group
  threadgroup F8 shared[2][4][32][2];
  uint past = p[0], count = p[1], first = g.y * 16u;
  uint2 at = kv_patch(lane);
  uint2 row = first + at.y + uint2(0u, 8u), safe = min(row, uint2(count - 1u));
  uint limit = past + min(first + 16u, count);
  ulong2 vector = ulong(g.x) * p[2] + ulong2(safe);
  uint col = sg * COLUMNS * 16u + at.x, turn = sg * 16u + at.x;
  B8 query[COLUMNS + 1u];
  F8 sum[COLUMNS];
#pragma clang loop unroll(full)
  for (uint i = 0; i < COLUMNS; ++i) {
    query[i] = kv_load_dev(q + vector.x * LATENT + col + i * 16u,
                           q + vector.y * LATENT + col + i * 16u);
    sum[i] = F8(0.0f);
  }
  query[COLUMNS] = kv_load_dev(r + vector.x * ROTARY + turn, r + vector.y * ROTARY + turn);
  float2 peak = LOWEST, total = 0.0f;
  uint bank = 0;
  for (uint t = 0; t < limit; t += 32u, bank ^= 1u) {
    // Past the end the last key repeats, and the mask drops it.
    ulong4 off = ulong4(min(t + at.y + uint4(0u, 8u, 16u, 24u), uint4(limit - 1u))) * ROW;
    F8 s[2] = {F8(0.0f), F8(0.0f)};
#pragma clang loop unroll(full)
    for (uint i = 0; i <= COLUMNS; ++i) {
      device const B *k = cache + (i < COLUMNS ? col + i * 16u : LATENT + turn);
      kv_score_step(s[0], s[1], query[i], kv_load_dev(k + off.x, k + off.y),
                    kv_load_dev(k + off.z, k + off.w));
    }
    // Two banks, so a barrier per tile is enough.
    shared[bank][sg][lane][0] = s[0];
    shared[bank][sg][lane][1] = s[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f)
      s[f] = (shared[bank][0][lane][f] + shared[bank][1][lane][f]) +
             (shared[bank][2][lane][f] + shared[bank][3][lane][f]);
    float2 next = peak;
    bool seen[2][8];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i) {
        seen[f][i] = t + f * 16u + at.x + (i & 3u) <= past + safe[i >> 2];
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
    for (uint i = 0; i < COLUMNS; i += 2u) {
      sum[i] *= decay;
      sum[i + 1u] *= decay;
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2u; ++f) {
        device const B *a = cache + off[f * 2u] + col + i * 16u;
        device const B *b = cache + off[f * 2u + 1u] + col + i * 16u;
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
    for (uint i = 0; i < COLUMNS; ++i)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j)
        out[vector[h] * LATENT + col + i * 16u + j] = B(sum[i][4u * h + j] * inv);
  }
}

// [heads, padded rows, 256] back to [rows, heads, 256].
// p: heads, padded rows. Grid (heads, rows, 1), width 64.
kernel void latent_join(device const B *x, device B *y, LATENT_P, LATENT_GROUP, LATENT_TID) {
  device const B4 *from = (device const B4 *)(x + (ulong(g.x) * p[1] + g.y) * VALUE);
  device B4 *to = (device B4 *)(y + (ulong(g.y) * p[0] + g.x) * VALUE);
  to[tid] = from[tid];
}
