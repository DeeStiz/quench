// NemoChonk sparse attention kernels (prefix nca_), driven by the emit
// helpers in src/nemochonk_attn.c (docs/nemochonk.md#sparse-attention-on-metal-srcnemochonk_attn).
//
// NoPE MQA: 16 query heads of 256 share one KV head; scale 1/16. The DSA
// lightning indexer scores every cached key with four 128-wide heads,
//   score[l] = sum_h w_h * relu(q_h . k_l),
// and attention runs over the 2,048 best keys. Projections are
// q35_affine_linear; the dense path (at most topk keys) is q35_attention.
// Indexer keys are cached as FP8 E4M3 (OCP, as torch.float8_e4m3fn) with a
// power-of-two F32 scale per position, params.json's dsa.fp8_indexer.
// Activations between kernels are BF16; everything inside a kernel is F32.
// Parameters are eight words at buffer(15).
#include "sparse_indexed_attn.h"

#define NCA_P constant uint *p [[buffer(15)]]
#define NCA_GROUP uint3 g [[threadgroup_position_in_grid]]
#define NCA_TID uint tid [[thread_index_in_threadgroup]]
#define NCA_SG uint sg [[simdgroup_index_in_threadgroup]]
#define NCA_LANE uint lane [[thread_index_in_simdgroup]]

constant constexpr uint NCA_DI = 128;     // indexer head dimension
constant constexpr uint NCA_MAX_HI = 8;   // indexer heads
constant constexpr uint NCA_SELECT = 1024; // nca_select threads

// ---- FP8 E4M3 ----------------------------------------------------------------
// Bias 7, no infinities, 0x7f / 0xff NaN, largest finite 448.
static inline float nca_fp8_decode(uint c) {
  uint e = (c >> 3) & 15u, m = c & 7u;
  float v = e ? ldexp(1.0f + float(m) * 0.125f, int(e) - 7)
              : float(m) * 0.001953125f;
  return (c & 128u) ? -v : v;
}

// Every finite E4M3 code is exact in BF16 (8-bit exponent, 7-bit mantissa).
static inline B nca_fp8_to_bf16(uint c) {
  uint e = (c >> 3) & 15u, m = c & 7u;
  if (e)
    return as_type<B>(ushort(((c & 0x80u) << 8) | ((e + 120u) << 7) | (m << 4)));
  float v = float(m) * 0.001953125f;
  return B((c & 0x80u) ? -v : v);
}

// Round to nearest even, saturating at 448 (the caller's values are already
// scaled into range, as the oracle's clamp then cast).
static inline uint nca_fp8_encode(float y) {
  uint sign = (as_type<uint>(y) >> 31) << 7;
  float a = min(fabs(y), 448.0f);
  uint code;
  if (a < 0.015625f) { // below 2^-6: subnormal steps of 2^-9 (8 is 2^-6)
    code = uint(rint(a * 512.0f));
  } else {
    uint bits = as_type<uint>(a);
    bits += 0x7ffffu + ((bits >> 20) & 1u);
    code = (((bits >> 23) - 120u) << 3) | ((bits >> 20) & 7u);
  }
  return sign | code;
}

// 2^ceil(log2(s)) for s > 0, exactly (the oracle's fp8_block scale).
static inline float nca_pow2_ceil(float s) {
  uint bits = as_type<uint>(s);
  uint e = (bits >> 23) & 255u, m = bits & 0x7fffffu;
  if (!e) // subnormal: no indexer key gets here; keep it finite
    return 1.1754944e-38f;
  return as_type<float>((e + (m ? 1u : 0u)) << 23);
}

// ---- LayerNorm with weight and bias ------------------------------------------
// out[r] = bf16((x[r] - mean) * rsqrt(var + eps) * w + b) over n values
// (biased variance, two passes in F32, as torch.nn.functional.layer_norm).
// x, out: BF16 [rows, n]; w, b: BF16 [n].
// p: n, eps_bits. Grid (rows, 1, 1), width 256.
kernel void nca_layernorm(device const B *x, device const B *w,
                          device const B *b, device B *out, NCA_P, NCA_GROUP,
                          NCA_TID, NCA_SG, NCA_LANE) {
  uint n = p[0];
  float eps = as_type<float>(p[1]);
  device const B *xr = x + ulong(g.x) * n;
  threadgroup float part[8];
  float s = 0.0f;
  for (uint c = tid; c < n; c += 256u)
    s += float(xr[c]);
  s = simd_sum(s);
  if (!lane)
    part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mean = 0.0f;
  for (uint k = 0; k < 8u; ++k)
    mean += part[k];
  mean /= float(n);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q = 0.0f;
  for (uint c = tid; c < n; c += 256u) {
    float d = float(xr[c]) - mean;
    q = fma(d, d, q);
  }
  q = simd_sum(q);
  if (!lane)
    part[sg] = q;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint k = 0; k < 8u; ++k)
    var += part[k];
  float inv = rsqrt(var / float(n) + eps);
  device B *o = out + ulong(g.x) * n;
  for (uint c = tid; c < n; c += 256u)
    o[c] = B(fma((float(xr[c]) - mean) * inv, float(w[c]), float(b[c])));
}

// ---- Indexer key: LayerNorm, FP8, cache append --------------------------------
// k: BF16 [rows, 128] (the indexer wk projection); w, b: BF16 [128];
// keys: FP8 bytes [cap, 128]; scales: F32 [cap]. Row r goes to position
// pos0 + r with scale 2^ceil(log2(amax / 448)) (1 for an all-zero row).
// p: rows, pos0, eps_bits. Grid (rows, 1, 1), width 32.
kernel void nca_index_key(device const B *k, device const B *w,
                          device const B *b, device uchar *keys,
                          device float *scales, NCA_P, NCA_GROUP, NCA_LANE) {
  float eps = as_type<float>(p[2]);
  device const B *kr = k + ulong(g.x) * NCA_DI + lane * 4u;
  float v[4], s = 0.0f;
  for (uint i = 0; i < 4u; ++i) {
    v[i] = float(kr[i]);
    s += v[i];
  }
  float mean = simd_sum(s) / float(NCA_DI);
  float q = 0.0f;
  for (uint i = 0; i < 4u; ++i) {
    float d = v[i] - mean;
    q = fma(d, d, q);
  }
  float inv = rsqrt(simd_sum(q) / float(NCA_DI) + eps), amax = 0.0f;
  for (uint i = 0; i < 4u; ++i) {
    uint c = lane * 4u + i;
    v[i] = fma((v[i] - mean) * inv, float(w[c]), float(b[c]));
    amax = max(amax, fabs(v[i]));
  }
  amax = simd_max(amax);
  float scale = amax > 0.0f ? nca_pow2_ceil(amax / 448.0f) : 1.0f;
  ulong pos = ulong(p[1]) + g.x;
  uchar4 code;
  for (uint i = 0; i < 4u; ++i)
    code[i] = uchar(nca_fp8_encode(v[i] / scale));
  *(device uchar4 *)(keys + pos * NCA_DI + lane * 4u) = code;
  if (!lane)
    scales[pos] = scale;
}

// ---- Indexer scores -----------------------------------------------------------
// q: BF16 [rows, Hi, 128]; wt: BF16 [rows, w_row] (head h at h); keys, scales
// as nca_index_key; scores: F32 [band rows, keys]. score[r, l] = sum_h (w_h *
// scale) * relu(q_h . k_l) for l <= pos0 + r, -inf past it; -0 becomes +0
// so that nca_select sees one zero.
// p: pos0, band rows, keys, Hi, scale_bits, w_row, first query row.
// Grid ((keys + 31) / 32, rows, 1), width 256: simdgroup sg takes four keys.
// Keep the installed model's four query heads in registers with static
// loop bounds. Other supported indexers use the same arithmetic, including
// the order of the per-head accumulation and the FP8 key conversion.
template <uint H>
static inline void nca_score_impl(device const B *q, device const B *wt,
                                  device const uchar *keys,
                                  device const float *scales, device float *scores,
                                  constant uint *p, uint3 g, uint sg, uint lane) {
  constexpr uint limit = H ? H : NCA_MAX_HI;
  uint pos0 = p[0], L = p[2], Hi = H ? H : p[3], row = p[6] + g.y, last = pos0 + row;
  float sc = as_type<float>(p[4]);
  float qv[limit][4], wh[limit];
  for (uint h = 0; h < limit; ++h) {
    wh[h] = h < Hi ? float(wt[ulong(row) * p[5] + h]) * sc : 0.0f;
    for (uint i = 0; i < 4u; ++i)
      qv[h][i] = h < Hi ? float(q[(ulong(row) * Hi + h) * NCA_DI + lane * 4u + i])
                        : 0.0f;
  }
  device float *out = scores + ulong(g.y) * L;
  for (uint n = 0; n < 4u; ++n) {
    uint l = g.x * 32u + sg * 4u + n;
    if (l >= L)
      break;
    if (l > last) {
      if (!lane)
        out[l] = -INFINITY;
      continue;
    }
    uchar4 kb = *(device const uchar4 *)(keys + ulong(l) * NCA_DI + lane * 4u);
    float ks = scales[l], kd[4];
    for (uint i = 0; i < 4u; ++i)
      kd[i] = nca_fp8_decode(kb[i]) * ks;
    float s = 0.0f;
    for (uint h = 0; h < Hi; ++h) {
      float d = 0.0f;
      for (uint i = 0; i < 4u; ++i)
        d = fma(qv[h][i], kd[i], d);
      d = simd_sum(d);
      s = fma(wh[h], max(d, 0.0f), s);
    }
    if (!lane)
      out[l] = s + 0.0f;
  }
}

kernel void nca_index_score(device const B *q, device const B *wt,
                            device const uchar *keys,
                            device const float *scales, device float *scores,
                            NCA_P, NCA_GROUP, NCA_SG, NCA_LANE) {
  if (p[3] == 4u)
    nca_score_impl<4>(q, wt, keys, scales, scores, p, g, sg, lane);
  else
    nca_score_impl<0>(q, wt, keys, scales, scores, p, g, sg, lane);
}

// Matrix-unit tiled 4-head indexer scoring: 16 query rows x 32 keys per
// threadgroup (4 SIMD groups x 4 query rows x 4 heads = 16x32x16 tiles).
// Decodes the 32 FP8 keys once into 8 KiB of threadgroup BF16 memory (exact
// for every finite E4M3 code), reduces the 4 heads in registers via two
// simd_shuffle_xor steps, and multiplies by the positive power-of-two key
// scale after ReLU. Strictly upper-triangular tiles exit early with -inf.
// p: pos0, band_rows, keys (L), Hi (4), scale_bits, w_row, first_row.
// Grid ((keys + 31) / 32, (band_rows + 15) / 16, 1), width 128.
kernel void nca_index_score_tiled(device const B *q, device const B *wt,
                                  device const uchar *keys,
                                  device const float *scales,
                                  device float *scores, NCA_P, NCA_GROUP,
                                  NCA_TID, NCA_SG, NCA_LANE) {
  uint pos0 = p[0], band_rows = p[1], L = p[2], first_row = p[6];
  uint r_tg = g.y * 16u, k_base = g.x * 32u;
  uint last_row_in_tg = first_row + min(r_tg + 15u, band_rows - 1u);
  uint max_causal = pos0 + last_row_in_tg;
  if (k_base > max_causal) {
    uint rows_here = min(16u, band_rows - r_tg);
    uint cols_here = min(32u, L - k_base);
    for (uint idx = tid; idx < rows_here * cols_here; idx += 128u) {
      uint r = idx / cols_here, c = idx % cols_here;
      scores[ulong(r_tg + r) * L + k_base + c] = -INFINITY;
    }
    return;
  }

  threadgroup B ktile[32][128];
  threadgroup float kscale[32];
  uint valid_k = min(L, max_causal + 1u);
  uint k_idx = tid >> 2, chunk = tid & 3u;
  if (k_base + k_idx < valid_k) {
    device const uchar4 *src =
        (device const uchar4 *)(keys + ulong(k_base + k_idx) * NCA_DI + chunk * 32u);
    threadgroup B4 *dst = (threadgroup B4 *)(&ktile[k_idx][chunk * 32u]);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      uchar4 b = src[j];
      dst[j] = B4(nca_fp8_to_bf16(b[0]), nca_fp8_to_bf16(b[1]),
                  nca_fp8_to_bf16(b[2]), nca_fp8_to_bf16(b[3]));
    }
    if (chunk == 0u)
      kscale[k_idx] = scales[k_base + k_idx];
  } else {
    threadgroup B4 *dst = (threadgroup B4 *)(&ktile[k_idx][chunk * 32u]);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j)
      dst[j] = B4(B(0.0f));
    if (chunk == 0u)
      kscale[k_idx] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint r_base = r_tg + sg * 4u;
  if (r_base >= band_rows)
    return;
#ifdef QD_MMA_TILES
  uint2 at = uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
                   ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
  uint h = at.y & 3u;
  uint r0 = r_base + (at.y >> 2), r1 = r_base + 2u + (at.y >> 2);
  uint sr0 = min(r0, band_rows - 1u), sr1 = min(r1, band_rows - 1u);
  uint gr0 = first_row + sr0, gr1 = first_row + sr1;
  device const B *q0 = q + (ulong(gr0) * 4u + h) * NCA_DI + at.x;
  device const B *q1 = q + (ulong(gr1) * 4u + h) * NCA_DI + at.x;

  simdgroup_float8x8 s0[4], s1[4];
#pragma clang loop unroll(full)
  for (uint f = 0; f < 4u; ++f) {
    s0[f] = simdgroup_float8x8(0.0f);
    s1[f] = simdgroup_float8x8(0.0f);
  }
#pragma clang loop unroll(full)
  for (uint c = 0; c < NCA_DI; c += 8u) {
    simdgroup_float8x8 qa0, qa1;
    qa0.thread_elements()[0] = float(q0[c]);
    qa0.thread_elements()[1] = float(q0[c + 1u]);
    qa1.thread_elements()[0] = float(q1[c]);
    qa1.thread_elements()[1] = float(q1[c + 1u]);
    simdgroup_float8x8 kb[4];
#pragma clang loop unroll(full)
    for (uint f = 0; f < 4u; ++f) {
      kb[f].thread_elements()[0] = float(ktile[f * 8u + at.x][c + at.y]);
      kb[f].thread_elements()[1] = float(ktile[f * 8u + at.x + 1u][c + at.y]);
    }
    simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
    for (uint f = 0; f < 4u; ++f) {
      simdgroup_multiply_accumulate(s0[f], qa0, kb[f], s0[f]);
      simdgroup_multiply_accumulate(s1[f], qa1, kb[f], s1[f]);
    }
  }

  float sc = as_type<float>(p[4]);
  float w0 = float(wt[ulong(gr0) * p[5] + h]) * sc;
  float w1 = float(wt[ulong(gr1) * p[5] + h]) * sc;
  uint last0 = pos0 + gr0, last1 = pos0 + gr1;
#pragma clang loop unroll(full)
  for (uint f = 0; f < 4u; ++f) {
#pragma clang loop unroll(full)
    for (uint e = 0; e < 2u; ++e) {
      float v0 = w0 * max(s0[f].thread_elements()[e], 0.0f);
      float v1 = w1 * max(s1[f].thread_elements()[e], 0.0f);
      v0 += simd_shuffle_xor(v0, 2u);
      v0 += simd_shuffle_xor(v0, 4u);
      v1 += simd_shuffle_xor(v1, 2u);
      v1 += simd_shuffle_xor(v1, 4u);
      if (h == 0u) {
        uint col = f * 8u + at.x + e;
        uint l = k_base + col;
        if (l < L) {
          float ks = kscale[col];
          if (r0 < band_rows)
            scores[ulong(r0) * L + l] =
                l <= last0 ? (v0 * ks + 0.0f) : -INFINITY;
          if (r1 < band_rows)
            scores[ulong(r1) * L + l] =
                l <= last1 ? (v1 * ks + 0.0f) : -INFINITY;
        }
      }
    }
  }
#else
  uint2 at = kv_patch(lane);
  uint h = at.y & 3u;
  uint r0 = r_base + (at.y >> 2), r1 = r_base + 2u + (at.y >> 2);
  uint sr0 = min(r0, band_rows - 1u), sr1 = min(r1, band_rows - 1u);
  uint gr0 = first_row + sr0, gr1 = first_row + sr1;
  device const B *q0 = q + (ulong(gr0) * 4u + h) * NCA_DI + at.x;
  device const B *q1 = q + (ulong(gr1) * 4u + h) * NCA_DI + at.x;
  threadgroup const B *k0 = &ktile[at.y][at.x];
  threadgroup const B *k1 = &ktile[at.y + 8u][at.x];
  threadgroup const B *k2 = &ktile[at.y + 16u][at.x];
  threadgroup const B *k3 = &ktile[at.y + 24u][at.x];

  F8 s[2] = {F8(0.0f), F8(0.0f)};
#pragma clang loop unroll(full)
  for (uint c = 0; c < NCA_DI; c += 16u)
    kv_score_step(s[0], s[1], kv_load_dev(q0 + c, q1 + c),
                  kv_load_tg(k0 + c, k1 + c), kv_load_tg(k2 + c, k3 + c));

  float sc = as_type<float>(p[4]);
  float w0 = float(wt[ulong(gr0) * p[5] + h]) * sc;
  float w1 = float(wt[ulong(gr1) * p[5] + h]) * sc;
#pragma clang loop unroll(full)
  for (uint f = 0; f < 2u; ++f) {
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      s[f][j] = w0 * max(s[f][j], 0.0f);
      s[f][4u + j] = w1 * max(s[f][4u + j], 0.0f);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
      float v = s[f][i];
      v += simd_shuffle_xor(v, 2u);
      v += simd_shuffle_xor(v, 4u);
      s[f][i] = v;
    }
  }

  if (h == 0u) {
    uint last0 = pos0 + gr0, last1 = pos0 + gr1;
#pragma clang loop unroll(full)
    for (uint f = 0; f < 2u; ++f) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j) {
        uint col = f * 16u + at.x + j;
        uint l = k_base + col;
        if (l < L) {
          float ks = kscale[col];
          if (r0 < band_rows)
            scores[ulong(r0) * L + l] =
                l <= last0 ? (s[f][j] * ks + 0.0f) : -INFINITY;
          if (r1 < band_rows)
            scores[ulong(r1) * L + l] =
                l <= last1 ? (s[f][4u + j] * ks + 0.0f) : -INFINITY;
        }
      }
    }
  }
#endif
}

// ---- Top-k selection ------------------------------------------------------------
// Per row r (count = pos0 + r + 1 keys): when count > topk, sel[r] receives
// the positions of the topk greatest scores in ascending order, cutoff ties
// to the lower position; rows with count <= topk are left alone (nca_attend
// reads all their keys). Four byte-wise radix passes over order-preserving
// keys (-0 read as +0) find the cutoff, then each thread emits a contiguous
// slice. Adapted from sparse.metal's select_row, which is fixed at 512
// nonnegative block scores and packs its counts in 16 bits.
// p: pos0, keys (score row stride), topk, first query row. Grid (band rows, 1, 1), width 1024.
static inline uint nca_order(float f) {
  uint u = as_type<uint>(f + 0.0f); // -0 and +0 are one value
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void nca_select(device const float *scores, device uint *sel, NCA_P,
                       NCA_GROUP, NCA_TID, NCA_SG, NCA_LANE) {
  threadgroup atomic_uint hist[256];
  threadgroup uint sums[32], gsum[32], esum[32];
  threadgroup uint found[2];
  uint row = p[3] + g.x, count = p[0] + row + 1u, K = p[2];
  if (count <= K)
    return;
  device const float *sr = scores + ulong(g.x) * p[1];
  uint prefix = 0, mask = 0, rank = K;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256u)
      atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < count; i += NCA_SELECT) {
      uint v = nca_order(sr[i]);
      if ((v & mask) == prefix)
        atomic_fetch_add_explicit(&hist[(v >> shift) & 255u], 1u,
                                  memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Thread t < 256 holds bin 255 - t, so an exclusive scan counts the
    // keys in all higher bins.
    uint bin = 255u - (tid & 255u);
    uint k = tid < 256u ? atomic_load_explicit(&hist[bin], memory_order_relaxed)
                        : 0u;
    uint higher = simd_prefix_exclusive_sum(k);
    if (lane == 31u)
      sums[sg] = higher + k;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
      for (uint s = 0; s < sg; ++s)
        higher += sums[s];
      if (higher < rank && rank <= higher + k) {
        found[0] = prefix | (bin << shift);
        found[1] = rank - higher;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = found[0];
    rank = found[1];
    mask |= 255u << shift;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // prefix is now the cutoff key and rank the ties at it to keep.
  uint per = (count + NCA_SELECT - 1u) / NCA_SELECT;
  uint lo = min(tid * per, count), hi = min(lo + per, count);
  uint gt = 0, eq = 0;
  for (uint i = lo; i < hi; ++i) {
    uint v = nca_order(sr[i]);
    gt += uint(v > prefix);
    eq += uint(v == prefix);
  }
  uint gx = simd_prefix_exclusive_sum(gt), ex = simd_prefix_exclusive_sum(eq);
  if (lane == 31u) {
    gsum[sg] = gx + gt;
    esum[sg] = ex + eq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 0; s < sg; ++s) {
    gx += gsum[s];
    ex += esum[s];
  }
  uint taken = min(ex, rank), at = gx + taken, ties = min(eq, rank - taken);
  device uint *out = sel + ulong(row) * K;
  for (uint i = lo; i < hi; ++i) {
    uint v = nca_order(sr[i]);
    if (v > prefix || (v == prefix && ties)) {
      out[at++] = i;
      ties -= uint(v == prefix);
    }
  }
}

// ---- Attention over the selected keys --------------------------------------------
// q35_attention (same loop, F32 online softmax per simdgroup with keys
// strided by 8, merged across the threadgroup) with one KV head, where key
// i of a row that sees more than topk keys is sel[r, i]. Rows that see at
// most topk keys read keys 0 .. pos0 + r in order, as q35_attention does,
// and give its bits.
// q: BF16 [rows, heads, D]; k, v: BF16 [cap, D]; sel: [rows, topk];
// out: BF16 [rows, heads, D].
// p: pos0, rows, heads, D (<= 256, % 32 == 0), scale_bits, topk.
// Grid (heads, rows, 1), width 256.
// Specialize the 256-wide head so the compiler can unroll all eight
// components per lane. Both branches keep the same SIMD reductions,
// selected-key traversal, online softmax and final threadgroup merge.
template <uint Width>
static inline void nca_attend_impl(
    device const B *q, device const B *k_cache, device const B *v_cache,
    device const uint *sel, device B *out, constant uint *p, uint3 g,
    uint tid, uint sg, uint lane, threadgroup float (&sm_m)[8],
    threadgroup float (&sm_l)[8], threadgroup float (&sm_acc)[8][256]) {
  uint pos0 = p[0], heads = p[2], D = Width ? Width : p[3], K = p[5];
  float scale = as_type<float>(p[4]);
  uint head = g.x, row = g.y;
  uint keys = pos0 + row + 1u;
  bool sparse = keys > K;
  uint n = sparse ? K : keys;
  device const uint *idx = sel + ulong(row) * K;
  uint per = D / 32u;
  float qv[8], acc[8];
  device const B *qr = q + (ulong(row) * heads + head) * D + lane * per;
  for (uint i = 0; i < 8u; ++i) {
    qv[i] = i < per ? float(qr[i]) * scale : 0.0f;
    acc[i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  device const B *kb = k_cache + lane * per;
  device const B *vb = v_cache + lane * per;
  for (uint t = sg; t < n; t += 8u) {
    uint j = sparse ? idx[t] : t;
    device const B *kr = kb + ulong(j) * D;
    float s = 0.0f;
    for (uint i = 0; i < per; ++i)
      s = fma(qv[i], float(kr[i]), s);
    s = simd_sum(s);
    float nm = max(m, s);
    float f = exp(m - nm), e = exp(s - nm);
    l = l * f + e;
    device const B *vr = vb + ulong(j) * D;
    for (uint i = 0; i < per; ++i)
      acc[i] = acc[i] * f + e * float(vr[i]);
    m = nm;
  }
  if (!lane) {
    sm_m[sg] = m;
    sm_l[sg] = l;
  }
  for (uint i = 0; i < per; ++i)
    sm_acc[sg][lane * per + i] = acc[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float M = -INFINITY;
  for (uint s = 0; s < 8u; ++s)
    M = max(M, sm_m[s]);
  float L = 0.0f;
  for (uint s = 0; s < 8u; ++s)
    L += sm_m[s] == -INFINITY ? 0.0f : sm_l[s] * exp(sm_m[s] - M);
  for (uint d = tid; d < D; d += 256u) {
    float o = 0.0f;
    for (uint s = 0; s < 8u; ++s)
      o += sm_m[s] == -INFINITY ? 0.0f : sm_acc[s][d] * exp(sm_m[s] - M);
    out[(ulong(row) * heads + head) * D + d] = B(o / L);
  }
}

kernel void nca_attend(device const B *q, device const B *k_cache,
                       device const B *v_cache, device const uint *sel,
                       device B *out, NCA_P, NCA_GROUP, NCA_TID, NCA_SG,
                       NCA_LANE) {
  threadgroup float sm_m[8], sm_l[8];
  threadgroup float sm_acc[8][256];
  if (p[3] == 256u)
    nca_attend_impl<256>(q, k_cache, v_cache, sel, out, p, g, tid, sg, lane,
                         sm_m, sm_l, sm_acc);
  else
    nca_attend_impl<0>(q, k_cache, v_cache, sel, out, p, g, tid, sg, lane,
                       sm_m, sm_l, sm_acc);
}

struct NcaKeyMap {
  device const uint *idx;
  bool sparse;
  inline uint operator()(uint ord) const { return sparse ? idx[ord] : ord; }
};

// Fused multi-head matrix-unit attention for MQA head_dim = 256 (up to 16
// query heads sharing one KV head in one threadgroup). Handles both dense
// (pos0 + row + 1 <= topk) and sparse (indexed via sel) rows identically.
// p: pos0, rows, heads (<= 16), D (256), scale_bits, topk.
// Grid (rows, 1, 1), width 64.
kernel void nca_attend_tiled(device const B *q, device const B *k_cache,
                             device const B *v_cache, device const uint *sel,
                             device B *out, NCA_P, NCA_GROUP, NCA_SG,
                             NCA_LANE) {
  uint pos0 = p[0], heads = p[2], K = p[5], row = g.x;
  float scale = as_type<float>(p[4]);
  uint keys = pos0 + row + 1u;
  bool sparse = keys > K;
  uint n = sparse ? K : keys;
  ulong q_off = ulong(row) * heads * 256ul;
  threadgroup F8 exchange[2][64];
  NcaKeyMap key_map = {sel + ulong(row) * K, sparse};
  sparse_indexed_attend_256(q + q_off, k_cache, v_cache, out + q_off,
                            heads, n, scale, sg, lane, exchange, key_map);
}
