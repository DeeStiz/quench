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

#ifdef QD_MMA_TILES
#include <metal_simdgroup_matrix>

static inline uint2 latent_block_coord(uint lane) {
  return uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
               ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
}

// Direct 8x8 MMA causal latent prefill for M1-M4 (QD_MMA_TILES).
// Processes 16 query rows in 8-row passes over 16-key tiles (2 x 8 keys).
template <uint LAT_DIM, uint ROW_DIM>
static inline void latent_prefill_mma(device const B *q, device const B *r,
                                      device const B *cache, device B *out,
                                      uint past, uint count, uint padded,
                                      float scale_l2, uint head, uint first,
                                      uint sg, uint lane,
                                      threadgroup float (&shared)[2][4][32][4]) {
  constexpr uint COLS8 = LAT_DIM / 32u; // 16 for 512, 8 for 256
  uint2 at = latent_block_coord(lane);
  uint col = sg * COLS8 * 8u;
  uint turn = sg * 16u;
  uint bank = 0u;

  for (uint pass = 0u; pass < 2u; ++pass) {
    uint q_base = first + pass * 8u;
    if (q_base >= count)
      break;
    uint row = q_base + at.y;
    uint safe = min(row, count - 1u);
    uint q_limit = past + min(q_base + 8u, count);
    ulong vector = ulong(head) * padded + safe;

    simdgroup_float8x8 qlat[COLS8], qrot[2], sum[COLS8];
#pragma clang loop unroll(full)
    for (uint i = 0; i < COLS8; ++i) {
      device const B *qp = q + vector * LAT_DIM + col + i * 8u + at.x;
      qlat[i].thread_elements()[0] = float(qp[0]);
      qlat[i].thread_elements()[1] = float(qp[1]);
      sum[i] = simdgroup_float8x8(0.0f);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2u; ++i) {
      device const B *rp = r + vector * ROTARY + turn + i * 8u + at.x;
      qrot[i].thread_elements()[0] = float(rp[0]);
      qrot[i].thread_elements()[1] = float(rp[1]);
    }

    float peak = LOWEST, total = 0.0f;
    for (uint t = 0u; t < q_limit; t += 16u, bank ^= 1u) {
      ulong k0_a = ulong(min(t + at.x, q_limit - 1u)) * ROW_DIM;
      ulong k0_b = ulong(min(t + at.x + 1u, q_limit - 1u)) * ROW_DIM;
      ulong k1_a = ulong(min(t + 8u + at.x, q_limit - 1u)) * ROW_DIM;
      ulong k1_b = ulong(min(t + 8u + at.x + 1u, q_limit - 1u)) * ROW_DIM;

      simdgroup_float8x8 s0 = simdgroup_float8x8(0.0f);
      simdgroup_float8x8 s1 = simdgroup_float8x8(0.0f);
#pragma clang loop unroll(full)
      for (uint i = 0; i < COLS8; ++i) {
        uint ch = col + i * 8u + at.y;
        simdgroup_float8x8 kb0, kb1;
        kb0.thread_elements()[0] = float(cache[k0_a + ch]);
        kb0.thread_elements()[1] = float(cache[k0_b + ch]);
        kb1.thread_elements()[0] = float(cache[k1_a + ch]);
        kb1.thread_elements()[1] = float(cache[k1_b + ch]);
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(s0, qlat[i], kb0, s0);
        simdgroup_multiply_accumulate(s1, qlat[i], kb1, s1);
      }
#pragma clang loop unroll(full)
      for (uint i = 0; i < 2u; ++i) {
        uint ch = LAT_DIM + turn + i * 8u + at.y;
        simdgroup_float8x8 kb0, kb1;
        kb0.thread_elements()[0] = float(cache[k0_a + ch]);
        kb0.thread_elements()[1] = float(cache[k0_b + ch]);
        kb1.thread_elements()[0] = float(cache[k1_a + ch]);
        kb1.thread_elements()[1] = float(cache[k1_b + ch]);
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(s0, qrot[i], kb0, s0);
        simdgroup_multiply_accumulate(s1, qrot[i], kb1, s1);
      }

      shared[bank][sg][lane][0] = s0.thread_elements()[0];
      shared[bank][sg][lane][1] = s0.thread_elements()[1];
      shared[bank][sg][lane][2] = s1.thread_elements()[0];
      shared[bank][sg][lane][3] = s1.thread_elements()[1];
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float sc[4];
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j)
        sc[j] = (shared[bank][0][lane][j] + shared[bank][1][lane][j]) +
                (shared[bank][2][lane][j] + shared[bank][3][lane][j]);

      bool seen[4];
      float next = peak;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j) {
        uint key_idx = t + (j >> 1) * 8u + at.x + (j & 1u);
        seen[j] = key_idx <= past + safe;
        sc[j] = seen[j] ? sc[j] * scale_l2 : LOWEST;
        next = max(next, sc[j]);
      }
      next = max(next, simd_shuffle_xor(next, 1u));
      next = max(next, simd_shuffle_xor(next, 8u));
      float keep = fast::exp2(peak - next);
      peak = next;

      simdgroup_float8x8 p0, p1;
      float w0 = seen[0] ? fast::exp2(sc[0] - peak) : 0.0f;
      float w1 = seen[1] ? fast::exp2(sc[1] - peak) : 0.0f;
      float w2 = seen[2] ? fast::exp2(sc[2] - peak) : 0.0f;
      float w3 = seen[3] ? fast::exp2(sc[3] - peak) : 0.0f;
      p0.thread_elements()[0] = w0;
      p0.thread_elements()[1] = w1;
      p1.thread_elements()[0] = w2;
      p1.thread_elements()[1] = w3;
      float sums = (w0 + w1) + (w2 + w3);
      sums += simd_shuffle_xor(sums, 1u);
      sums += simd_shuffle_xor(sums, 8u);
      total = total * keep + sums;

      ulong v0_off = ulong(min(t + at.y, q_limit - 1u)) * ROW_DIM;
      ulong v1_off = ulong(min(t + 8u + at.y, q_limit - 1u)) * ROW_DIM;
#pragma clang loop unroll(full)
      for (uint i = 0; i < COLS8; ++i) {
        sum[i].thread_elements()[0] *= keep;
        sum[i].thread_elements()[1] *= keep;
        uint ch = col + i * 8u + at.x;
        simdgroup_float8x8 vb0, vb1;
        vb0.thread_elements()[0] = float(cache[v0_off + ch]);
        vb0.thread_elements()[1] = float(cache[v0_off + ch + 1u]);
        vb1.thread_elements()[0] = float(cache[v1_off + ch]);
        vb1.thread_elements()[1] = float(cache[v1_off + ch + 1u]);
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(sum[i], p0, vb0, sum[i]);
        simdgroup_multiply_accumulate(sum[i], p1, vb1, sum[i]);
      }
    }

    if (row < count) {
      float inv = 1.0f / total;
      device B *dst = out + vector * LAT_DIM + col + at.x;
#pragma clang loop unroll(full)
      for (uint i = 0; i < COLS8; ++i) {
        dst[i * 8u] = B(sum[i].thread_elements()[0] * inv);
        dst[i * 8u + 1u] = B(sum[i].thread_elements()[1] * inv);
      }
    }
  }
}
#endif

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
#ifdef QD_MMA_TILES
  uint2 at = latent_block_coord(lane);
  device const B *w = (value ? unembed : embed) + head * LATENT * N + col + at.x;
  device B *out = (value ? v : k) + bank * 256u + col + at.x;
  for (uint pass = 0u; pass < 2u; ++pass) {
    uint row = first + pass * 8u + at.y;
    if (first + pass * 8u >= keys)
      break;
    device const B *xp = cache + ulong(min(row, keys - 1u)) * ROW + at.x;
    simdgroup_float8x8 sum[4];
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c)
      sum[c] = simdgroup_float8x8(0.0f);
    for (uint j = 0u; j < LATENT; j += 8u) {
      simdgroup_float8x8 lhs;
      lhs.thread_elements()[0] = float(xp[j]);
      lhs.thread_elements()[1] = float(xp[j + 1u]);
      device const B *wp = w + ulong(j + at.y) * N;
      simdgroup_float8x8 rhs[4];
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        rhs[c].thread_elements()[0] = float(wp[c * 8u]);
        rhs[c].thread_elements()[1] = float(wp[c * 8u + 1u]);
      }
      simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c)
        simdgroup_multiply_accumulate(sum[c], lhs, rhs[c], sum[c]);
    }
    if (row < keys) {
      device B *dst = out + ulong(row) * 256u;
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        dst[c * 8u] = B(sum[c].thread_elements()[0]);
        dst[c * 8u + 1u] = B(sum[c].thread_elements()[1]);
      }
    }
  }
#else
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
#endif
}

// Causal attention of a short prompt chunk on the 16x32x16 matrix steps of
// src/kv_tiles.h, one head and 16 rows per threadgroup. Each of its four SIMD
// groups holds 128 latent channels and 16 rotated ones, and adds the scores of
// the others to its own.
// q: [heads, padded rows, 512], r: [heads, padded rows, 64], out as q.
// p: past, rows, padded rows. Grid (heads, (rows + 15) / 16, 1), width 128.
kernel void latent_prefill(device const B *q, device const B *r, device const B *cache,
                           device B *out, LATENT_P, LATENT_GROUP, LATENT_SG, LATENT_LANE) {
#ifdef QD_MMA_TILES
  threadgroup float shared[2][4][32][4];
  latent_prefill_mma<LATENT, ROW>(q, r, cache, out, p[0], p[1], p[2],
                                  SCALE * KV_LOG2E, g.x, g.y * 16u, sg, lane,
                                  shared);
#else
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
#endif
}

// [heads, padded rows, 256] back to [rows, heads, 256].
// p: heads, padded rows. Grid (heads, rows, 1), width 64.
kernel void latent_join(device const B *x, device B *y, LATENT_P, LATENT_GROUP, LATENT_TID) {
  device const B4 *from = (device const B4 *)(x + (ulong(g.x) * p[1] + g.y) * VALUE);
  device B4 *to = (device B4 *)(y + (ulong(g.y) * p[0] + g.x) * VALUE);
  to[tid] = from[tid];
}

// ---- 256-latent MLA variant (Mistral Small 4: latent 256, plain 64, value 128) ----

constant uint LATENT256 = 256, PLAIN64 = 64, VALUE128 = 128;
constant uint ROW320 = LATENT256 + ROTARY, QUERY128 = PLAIN64 + ROTARY;

// Cache a 320-channel row: RMSNorm of 256 latent channels, rotate 64 key channels.
// p: start, eps. Grid (1, rows, 1), width 256.
kernel void latent_append_256(device const B *x, device const B *w,
                              device const float *frequencies, device B *cache, LATENT_P,
                              LATENT_GROUP, LATENT_TID, LATENT_SG) {
  threadgroup float sums[8];
  device const B *in = x + ulong(g.y) * ROW320;
  device B *out = cache + ulong(p[0] + g.y) * ROW320;
  float v = float(in[tid]);
  sums[sg] = simd_sum(v * v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float square = 0.0f;
  for (uint i = 0; i < 8u; ++i)
    square += sums[i];
  float inv = rsqrt(square / float(LATENT256) + as_type<float>(p[1]));
  out[tid] = B(v * inv * float(w[tid]));
  if (tid >= ROTARY / 2u)
    return;
  uint at = LATENT256 + 2u * tid;
  float2 r = latent_turn(float2(in[at], in[at + 1u]), float(p[0] + g.y) * frequencies[tid]);
  out[at] = B(r.x);
  out[at + 1u] = B(r.y);
}

// Split a 128-channel query head into plain[64] and rotated rotary[64], applying
// optional Llama 4 position scaling 1 + beta * log(1 + floor(pos / orig)).
// p: heads, start, head stride, row stride, llama4_beta, llama4_orig.
// Grid (heads, rows, 1), width 64.
kernel void latent_query_256(device const B *x, device const float *frequencies, device B *plain,
                             device B *rotary, LATENT_P, LATENT_GROUP, LATENT_TID) {
  uint pos = p[1] + g.y;
  float beta = as_type<float>(p[4]);
  float qscale = (beta != 0.0f && p[5])
                     ? float(B(1.0f + beta * log(1.0f + floor(float(pos) / float(p[5])))))
                     : 1.0f;
  device const B *in = x + (ulong(g.y) * p[0] + g.x) * QUERY128;
  ulong to = ulong(g.x) * p[2] + ulong(g.y) * p[3];
  if (tid < PLAIN64 / 2u) {
    plain[to * PLAIN64 + 2u * tid] = B(float(in[2u * tid]) * qscale);
    plain[to * PLAIN64 + 2u * tid + 1u] = B(float(in[2u * tid + 1u]) * qscale);
    return;
  }
  uint i = tid - PLAIN64 / 2u;
  float2 r = latent_turn(float2(in[PLAIN64 + 2u * i], in[PLAIN64 + 2u * i + 1u]),
                         float(pos) * frequencies[i]);
  rotary[to * ROTARY + 2u * i] = B(float(B(r.x)) * qscale);
  rotary[to * ROTARY + 2u * i + 1u] = B(float(B(r.y)) * qscale);
}

// BF16 per-head projection: y[r, h, n] = x[r, h, :] . W[h, n, :].
// p: K (% 4), N, heads. Grid ((N + 255) / 256, heads, rows), width 256.
kernel void latent_heads_bf16(device const B *x, device const B *w, device B *y, LATENT_P,
                              LATENT_GROUP, LATENT_TID) {
  uint K = p[0], N = p[1], n = g.x * 256u + tid;
  if (n >= N)
    return;
  ulong vector = ulong(g.z) * p[2] + g.y;
  device const B4 *in = (device const B4 *)(x + vector * K);
  device const B4 *wr = (device const B4 *)(w + (ulong(g.y) * N + n) * K);
  float sum = 0.0f;
  for (uint i = 0; i < K / 4u; ++i)
    sum += dot(float4(in[i]), float4(wr[i]));
  y[vector * N + n] = B(sum);
}

// BF16 per-head chunk bank: y[h, r, n] = x[h, r, :] . W[h, n, :].
// x: [heads, padded, K], w: [heads, N, K], y: [heads, padded, N].
// p: K (% 16), N (% 64), padded (% 16). Grid (N / 64, padded / 16, heads), width 64.
kernel void latent_bank_bf16(device const B *x, device const B *w, device B *y, LATENT_P,
                             LATENT_GROUP, LATENT_SG, LATENT_LANE) {
  uint K = p[0], N = p[1], padded = p[2];
  uint head = g.z, row0 = g.y * 16u, col0 = g.x * 64u + sg * 32u;
#ifdef QD_MMA_TILES
  uint2 at = latent_block_coord(lane);
  device const B *wh = w + (ulong(head) * N + col0 + at.y) * K + at.x * 2u;
  device const B *xh = x + (ulong(head) * padded + row0 + at.x) * K + at.y * 2u;
  simdgroup_float8x8 sum[4][2];
#pragma clang loop unroll(full)
  for (uint c = 0; c < 4u; ++c) {
    sum[c][0] = simdgroup_float8x8(0.0f);
    sum[c][1] = simdgroup_float8x8(0.0f);
  }
  for (uint k = 0; k < K; k += 16u) {
    device const B *xr00 = xh + k, *xr01 = xr00 + K;
    device const B *xr10 = xr00 + 8ul * K, *xr11 = xr10 + K;
    simdgroup_float8x8 rhs[2][2];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 2u; ++j) {
      rhs[0][j].thread_elements()[0] = float(xr00[j]);
      rhs[0][j].thread_elements()[1] = float(xr01[j]);
      rhs[1][j].thread_elements()[0] = float(xr10[j]);
      rhs[1][j].thread_elements()[1] = float(xr11[j]);
    }
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c) {
      B4 wv = *(device const B4 *)(wh + ulong(c * 8u) * K + k);
#pragma clang loop unroll(full)
      for (uint j = 0; j < 2u; ++j) {
        simdgroup_float8x8 lhs;
        lhs.thread_elements()[0] = float(wv[j]);
        lhs.thread_elements()[1] = float(wv[2u + j]);
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(sum[c][0], lhs, rhs[0][j], sum[c][0]);
        simdgroup_multiply_accumulate(sum[c][1], lhs, rhs[1][j], sum[c][1]);
      }
    }
  }
  device B *out = y + (ulong(head) * padded + row0 + at.x) * N + col0 + at.y;
#pragma clang loop unroll(full)
  for (uint c = 0; c < 4u; ++c) {
    out[c * 8u] = B(sum[c][0].thread_elements()[0]);
    out[ulong(N) + c * 8u] = B(sum[c][0].thread_elements()[1]);
    out[8ul * N + c * 8u] = B(sum[c][1].thread_elements()[0]);
    out[9ul * N + c * 8u] = B(sum[c][1].thread_elements()[1]);
  }
#else
  uint2 at = kv_patch(lane);
  device const B *xh = x + (ulong(head) * padded + row0 + at.y) * K;
  device const B *wh = w + (ulong(head) * N + col0 + at.y) * K;
  F8 c0 = F8(0.0f), c1 = F8(0.0f);
  for (uint k = 0; k < K; k += 16u) {
    B8 a = kv_load_dev(xh + k + at.x, xh + 8u * K + k + at.x);
    B8 b0 = kv_load_dev(wh + k + at.x, wh + 8u * K + k + at.x);
    B8 b1 = kv_load_dev(wh + 16u * K + k + at.x, wh + 24u * K + k + at.x);
    kv_score_step(c0, c1, a, b0, b1);
  }
  device B *out = y + (ulong(head) * padded + row0 + at.y) * N + col0 + at.x;
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2u; ++h) {
    device B *dst = out + ulong(h * 8u) * N;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      dst[j] = B(c0[4u * h + j]);
      dst[16u + j] = B(c1[4u * h + j]);
    }
  }
#endif
}

// Decode attention for 256-latent cache: 4 heads per SIMD group, 8 latent + 2 rotary per lane.
// p: position, parts, heads, scale_bits. Grid (heads / 4, parts, rows), width 32.
kernel void latent_spans_256(device const B *q, device const B *r, device const B *cache,
                             device float *records, LATENT_P, LATENT_GROUP, LATENT_LANE) {
  constexpr uint HEADS = 4;
  typedef vec<B, 2> B2;
  uint keys = p[0] + g.z + 1u, parts = p[1], heads = p[2], head = g.x * HEADS;
  float scale = as_type<float>(p[3]);
  uint first = uint(ulong(keys) * g.y / parts), stop = uint(ulong(keys) * (g.y + 1u) / parts);
  uint col = lane * 8u, turn = lane * 2u;
  B4 query[HEADS][2];
  float2 rotary[HEADS];
  float4 sum[HEADS][2];
  float4 peak = LOWEST, total = 0.0f;
#pragma clang loop unroll(full)
  for (uint h = 0; h < HEADS; ++h) {
    ulong vector = ulong(g.z) * heads + head + h;
    rotary[h] = float2(*(device const B2 *)(r + vector * ROTARY + turn));
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2u; ++i) {
      query[h][i] = *(device const B4 *)(q + vector * LATENT256 + col + 4u * i);
      sum[h][i] = 0.0f;
    }
  }
  for (uint t = first; t < stop; t += 2u) {
    bool used = t + 1u < stop;
    device const B *row[2] = {cache + ulong(t) * ROW320,
                              cache + ulong(used ? t + 1u : t) * ROW320};
    B4 key[2][2];
    float4 s[2];
#pragma clang loop unroll(full)
    for (uint k = 0; k < 2u; ++k) {
      float2 kr = float2(*(device const B2 *)(row[k] + LATENT256 + turn));
#pragma clang loop unroll(full)
      for (uint i = 0; i < 2u; ++i)
        key[k][i] = *(device const B4 *)(row[k] + col + 4u * i);
#pragma clang loop unroll(full)
      for (uint h = 0; h < HEADS; ++h) {
        float a = dot(rotary[h], kr);
#pragma clang loop unroll(full)
        for (uint i = 0; i < 2u; ++i)
          a += dot(float4(query[h][i]), float4(key[k][i]));
        s[k][h] = a;
      }
    }
    s[0] = simd_sum(s[0]) * scale;
    s[1] = used ? simd_sum(s[1]) * scale : LOWEST;
    float4 next = max(peak, max(s[0], s[1]));
    float4 keep = fast::exp(peak - next), e0 = fast::exp(s[0] - next);
    float4 e1 = used ? fast::exp(s[1] - next) : 0.0f;
    total = total * keep + (e0 + e1);
    peak = next;
#pragma clang loop unroll(full)
    for (uint h = 0; h < HEADS; ++h)
#pragma clang loop unroll(full)
      for (uint i = 0; i < 2u; ++i)
        sum[h][i] = fma(e1[h], float4(key[1][i]),
                        fma(e0[h], float4(key[0][i]), sum[h][i] * keep[h]));
  }
#pragma clang loop unroll(full)
  for (uint h = 0; h < HEADS; ++h) {
    device float *out =
        records + ((ulong(g.z) * heads + head + h) * parts + g.y) * (LATENT256 + 2u);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 2u; ++i)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j)
        out[col + 4u * i + j] = sum[h][i][j];
    if (!lane) {
      out[LATENT256] = peak[h];
      out[LATENT256 + 1u] = total[h];
    }
  }
}

// Merge parts of 256-latent decode attention. p: parts, heads. Grid (heads, rows, 1), width 256.
kernel void latent_merge_256(device const float *records, device B *out, LATENT_P, LATENT_GROUP,
                             LATENT_TID, LATENT_LANE) {
  uint parts = p[0], stride = LATENT256 + 2u;
  ulong head = ulong(g.y) * p[1] + g.x;
  device const float *from = records + head * parts * stride;
  float highest = LOWEST;
  for (uint i = lane; i < parts; i += 32u)
    highest = max(highest, from[i * stride + LATENT256]);
  highest = simd_max(highest);
  float sum = 0.0f, total = 0.0f;
  for (uint i = 0; i < parts; ++i) {
    device const float *r = from + i * stride;
    float e = fast::exp(r[LATENT256] - highest);
    total += e * r[LATENT256 + 1u];
    sum = fma(e, r[tid], sum);
  }
  out[head * LATENT256 + tid] = B(sum / total);
}

// Causal chunk attention for 256-latent cache (any chunk length).
// q: [heads, padded, 256], r: [heads, padded, 64], out as q.
// p: past, rows, padded, scale_bits. Grid (heads, (rows + 15) / 16, 1), width 128.
kernel void latent_prefill_256(device const B *q, device const B *r, device const B *cache,
                               device B *out, LATENT_P, LATENT_GROUP, LATENT_SG, LATENT_LANE) {
#ifdef QD_MMA_TILES
  threadgroup float shared[2][4][32][4];
  latent_prefill_mma<LATENT256, ROW320>(q, r, cache, out, p[0], p[1], p[2],
                                        as_type<float>(p[3]) * KV_LOG2E, g.x,
                                        g.y * 16u, sg, lane, shared);
#else
  constexpr uint COLUMNS = 4; // 4 x 16 = 64 latent channels per SIMD group (256 total)
  threadgroup F8 shared[2][4][32][2];
  uint past = p[0], count = p[1], first = g.y * 16u;
  float scale = as_type<float>(p[3]) * KV_LOG2E;
  uint2 at = kv_patch(lane);
  uint2 row = first + at.y + uint2(0u, 8u), safe = min(row, uint2(count - 1u));
  uint limit = past + min(first + 16u, count);
  ulong2 vector = ulong(g.x) * p[2] + ulong2(safe);
  uint col = sg * COLUMNS * 16u + at.x, turn = sg * 16u + at.x;
  B8 query[COLUMNS + 1u];
  F8 sum[COLUMNS];
#pragma clang loop unroll(full)
  for (uint i = 0; i < COLUMNS; ++i) {
    query[i] = kv_load_dev(q + vector.x * LATENT256 + col + i * 16u,
                           q + vector.y * LATENT256 + col + i * 16u);
    sum[i] = F8(0.0f);
  }
  query[COLUMNS] = kv_load_dev(r + vector.x * ROTARY + turn, r + vector.y * ROTARY + turn);
  float2 peak = LOWEST, total = 0.0f;
  uint bank = 0;
  for (uint t = 0; t < limit; t += 32u, bank ^= 1u) {
    ulong4 off = ulong4(min(t + at.y + uint4(0u, 8u, 16u, 24u), uint4(limit - 1u))) * ROW320;
    F8 s[2] = {F8(0.0f), F8(0.0f)};
#pragma clang loop unroll(full)
    for (uint i = 0; i <= COLUMNS; ++i) {
      device const B *k = cache + (i < COLUMNS ? col + i * 16u : LATENT256 + turn);
      kv_score_step(s[0], s[1], query[i], kv_load_dev(k + off.x, k + off.y),
                    kv_load_dev(k + off.z, k + off.w));
    }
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
        s[f][i] = seen[f][i] ? s[f][i] * scale : LOWEST;
        next[i >> 2] = max(next[i >> 2], s[f][i]);
      }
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
        out[vector[h] * LATENT256 + col + i * 16u + j] = B(sum[i][4u * h + j] * inv);
  }
#endif
}

// [heads, padded rows, 128] back to [rows, heads, 128].
// p: heads, padded rows. Grid (heads, rows, 1), width 32.
kernel void latent_join_256(device const B *x, device B *y, LATENT_P, LATENT_GROUP, LATENT_TID) {
  device const B4 *from = (device const B4 *)(x + (ulong(g.x) * p[1] + g.y) * VALUE128);
  device B4 *to = (device B4 *)(y + (ulong(g.y) * p[0] + g.x) * VALUE128);
  to[tid] = from[tid];
}
