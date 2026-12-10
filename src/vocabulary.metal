#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;
#include "file_affine.h"

kernel void vocab_embed_q8(device const uint *ids, device const uchar *weight,
                           device const FileBF16 *scale, device const FileBF16 *bias,
                           device bfloat *out, constant uint *p [[buffer(15)]],
                           uint i [[thread_position_in_grid]]) {
  if (i >= p[0] * 2048) return;
  uint row = i / 2048, col = i % 2048;
  uint index = ids[row] * 2048 + col;
  bfloat value = bfloat(fma(float(weight[index]), float(scale[index / 64]), float(bias[index / 64])));
  for (uint stream = 0; stream < p[1]; ++stream)
    out[(row * p[1] + stream) * 2048 + col] = value;
}

// Each lane reads two Q6 packs within one affine group. Accumulate a separate activation sum for the affine bias.
kernel void vocab_project_q6(device const bfloat *hidden, device const uchar *weight,
                             device const FileBF16 *scale, device const FileBF16 *bias,
                             device bfloat *out, constant uint *p [[buffer(15)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  uint base = group * 8 + sg * 4;
  float acc[4] = {};
  for (uint start = lane * 8; start < 2048; start += 256) {
    float x[8], sum = 0;
    for (uint pack = 0; pack < 2; ++pack) {
      for (uint j = 0; j < 4; ++j)
        x[4 * pack + j] = float(hidden[p[0] * 2048 + start + 4 * pack + j]);
      uint k = 4 * pack;
      sum += ((x[k] + x[k + 1]) + x[k + 2]) + x[k + 3];
    }
    for (uint r = 0; r < 4; ++r) {
      uint token = base + r;
      if (token >= p[1]) continue;
      device const uchar *codes = weight + token * 1536 + start * 3 / 4;
      float dot = 0;
      for (uint pack = 0; pack < 2; ++pack) {
        uint k = 4 * pack, a = codes[3 * pack], b = codes[3 * pack + 1], c = codes[3 * pack + 2];
        dot = fma(float(a & 63), x[k], dot);
        dot = fma(float(a & 192), x[k+1] / 64, dot);
        dot = fma(float(b & 15), x[k+1] * 4, dot);
        dot = fma(float(b & 240), x[k+2] / 16, dot);
        dot = fma(float(c & 3), x[k+2] * 16, dot);
        dot = fma(float(c & 252), x[k+3] / 4, dot);
      }
      uint affine = token * 32 + start / 64;
      acc[r] += fma(float(scale[affine]), dot, sum * float(bias[affine]));
    }
  }
  for (uint r = 0; r < 4; ++r) {
    float v = simd_sum(acc[r]);
    if (!lane && base + r < p[1]) out[base + r] = bfloat(v);
  }
}

kernel void vocab_project_q6_three(device const bfloat *hidden, device const uchar *weight,
                                    device const FileBF16 *scale, device const FileBF16 *bias,
                                    device bfloat *out, constant uint *p [[buffer(15)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  uint base = group * 8 + sg * 4;
  float3 acc[4] = {};
  for (uint start = lane * 8; start < 2048; start += 256) {
    float3 x[8], sum = 0;
    for (uint pack = 0; pack < 2; ++pack) {
      for (uint j = 0; j < 4; ++j) {
        uint pos = start + 4 * pack + j;
        x[4 * pack + j] = float3(hidden[pos], hidden[2048 + pos], hidden[4096 + pos]);
      }
      uint k = 4 * pack;
      sum += ((x[k] + x[k + 1]) + x[k + 2]) + x[k + 3];
    }
    for (uint r = 0; r < 4; ++r) {
      uint token = base + r;
      if (token >= p[0]) continue;
      device const uchar *codes = weight + token * 1536 + start * 3 / 4;
      float3 dot = 0;
      for (uint pack = 0; pack < 2; ++pack) {
        uint k = 4 * pack, a = codes[3 * pack], b = codes[3 * pack + 1], c = codes[3 * pack + 2];
        dot = fma(float3(a & 63), x[k], dot);
        dot = fma(float3(a & 192), x[k+1] / 64, dot);
        dot = fma(float3(b & 15), x[k+1] * 4, dot);
        dot = fma(float3(b & 240), x[k+2] / 16, dot);
        dot = fma(float3(c & 3), x[k+2] * 16, dot);
        dot = fma(float3(c & 252), x[k+3] / 4, dot);
      }
      uint affine = token * 32 + start / 64;
      acc[r] += fma(float3(float(scale[affine])), dot, sum * float(bias[affine]));
    }
  }
  for (uint r = 0; r < 4; ++r) {
    float a = simd_sum(acc[r].x), b = simd_sum(acc[r].y), c = simd_sum(acc[r].z);
    if (!lane && base + r < p[0]) {
      out[base + r] = bfloat(a);
      out[p[0] + base + r] = bfloat(b);
      out[2 * p[0] + base + r] = bfloat(c);
    }
  }
}

kernel void vocab_project_q6_four(device const bfloat *hidden, device const uchar *weight,
                                    device const FileBF16 *scale, device const FileBF16 *bias,
                                    device bfloat *out, constant uint *p [[buffer(15)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  uint base = group * 8 + sg * 4;
  float4 acc[4] = {};
  for (uint start = lane * 8; start < 2048; start += 256) {
    float4 x[8], sum = 0;
    for (uint pack = 0; pack < 2; ++pack) {
      for (uint j = 0; j < 4; ++j) {
        uint pos = start + 4 * pack + j;
        x[4 * pack + j] = float4(hidden[pos], hidden[2048 + pos], hidden[4096 + pos], hidden[6144 + pos]);
      }
      uint k = 4 * pack;
      sum += ((x[k] + x[k + 1]) + x[k + 2]) + x[k + 3];
    }
    for (uint r = 0; r < 4; ++r) {
      uint token = base + r;
      if (token >= p[0]) continue;
      device const uchar *codes = weight + token * 1536 + start * 3 / 4;
      float4 dot = 0;
      for (uint pack = 0; pack < 2; ++pack) {
        uint k = 4 * pack, a = codes[3 * pack], b = codes[3 * pack + 1], c = codes[3 * pack + 2];
        dot = fma(float4(a & 63), x[k], dot);
        dot = fma(float4(a & 192), x[k+1] / 64, dot);
        dot = fma(float4(b & 15), x[k+1] * 4, dot);
        dot = fma(float4(b & 240), x[k+2] / 16, dot);
        dot = fma(float4(c & 3), x[k+2] * 16, dot);
        dot = fma(float4(c & 252), x[k+3] / 4, dot);
      }
      uint affine = token * 32 + start / 64;
      acc[r] += fma(float4(float(scale[affine])), dot, sum * float(bias[affine]));
    }
  }
  for (uint r = 0; r < 4; ++r) {
    float a = simd_sum(acc[r].x), b = simd_sum(acc[r].y), c = simd_sum(acc[r].z), d = simd_sum(acc[r].w);
    if (!lane && base + r < p[0]) {
      out[base + r] = bfloat(a);
      out[p[0] + base + r] = bfloat(b);
      out[2 * p[0] + base + r] = bfloat(c);
      out[3 * p[0] + base + r] = bfloat(d);
    }
  }
}

// vocab_project_q6_four for N rows (5 to 8), with its per-row arithmetic.
template <uint N>
kernel void vocab_project_q6_n(device const bfloat *hidden, device const uchar *weight,
                               device const FileBF16 *scale, device const FileBF16 *bias,
                               device bfloat *out, constant uint *p [[buffer(15)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  uint base = group * 8 + sg * 4;
  float acc[4][N];
  for (uint t = 0; t < 4; ++t)
    for (uint r = 0; r < N; ++r)
      acc[t][r] = 0;
  for (uint start = lane * 8; start < 2048; start += 256) {
    float x[8][N], sum[N];
    for (uint r = 0; r < N; ++r)
      sum[r] = 0;
    for (uint pack = 0; pack < 2; ++pack) {
      for (uint j = 0; j < 4; ++j) {
        uint pos = start + 4 * pack + j;
        for (uint r = 0; r < N; ++r)
          x[4 * pack + j][r] = float(hidden[r * 2048 + pos]);
      }
      uint k = 4 * pack;
      for (uint r = 0; r < N; ++r)
        sum[r] += ((x[k][r] + x[k + 1][r]) + x[k + 2][r]) + x[k + 3][r];
    }
    for (uint t = 0; t < 4; ++t) {
      uint token = base + t;
      if (token >= p[0]) continue;
      device const uchar *codes = weight + token * 1536 + start * 3 / 4;
      float dot[N];
      for (uint r = 0; r < N; ++r)
        dot[r] = 0;
      for (uint pack = 0; pack < 2; ++pack) {
        uint k = 4 * pack, a = codes[3 * pack], b = codes[3 * pack + 1], c = codes[3 * pack + 2];
        for (uint r = 0; r < N; ++r) {
          dot[r] = fma(float(a & 63), x[k][r], dot[r]);
          dot[r] = fma(float(a & 192), x[k+1][r] / 64, dot[r]);
          dot[r] = fma(float(b & 15), x[k+1][r] * 4, dot[r]);
          dot[r] = fma(float(b & 240), x[k+2][r] / 16, dot[r]);
          dot[r] = fma(float(c & 3), x[k+2][r] * 16, dot[r]);
          dot[r] = fma(float(c & 252), x[k+3][r] / 4, dot[r]);
        }
      }
      uint affine = token * 32 + start / 64;
      for (uint r = 0; r < N; ++r)
        acc[t][r] += fma(float(scale[affine]), dot[r], sum[r] * float(bias[affine]));
    }
  }
  for (uint t = 0; t < 4; ++t)
    for (uint r = 0; r < N; ++r) {
      float v = simd_sum(acc[t][r]);
      if (!lane && base + t < p[0])
        out[r * p[0] + base + t] = bfloat(v);
    }
}
#define VOCAB_N(N)                                                             \
  template [[host_name("vocab_project_q6_n_" #N)]] kernel void                 \
  vocab_project_q6_n<N>(device const bfloat *, device const uchar *,          \
                        device const FileBF16 *, device const FileBF16 *,     \
                        device bfloat *, constant uint *, uint, uint, uint);
VOCAB_N(5)
VOCAB_N(6)
VOCAB_N(7)
VOCAB_N(8)
#undef VOCAB_N

// First pass emits one winner per threadgroup, the second returns the lowest
// vocabulary ID tied for the largest logit.
kernel void vocab_argmax(device const bfloat *logits, device const uint *ids,
                         device uint *out, constant uint *p [[buffer(15)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  logits += p[3];
  threadgroup uint winners[256];
  constexpr uint invalid = UINT_MAX, empty = UINT_MAX - 1;
  uint best = empty;
  float score = -INFINITY;
  for (uint at = group * 256 + tid; at < p[0]; at += 256 * p[1]) {
    uint candidate = p[2] ? ids[at] : at;
    if (candidate == invalid || !isfinite(float(logits[candidate]))) { best = invalid; break; }
    float value = float(logits[candidate]);
    if (value > score || (value == score && candidate < best)) { best = candidate; score = value; }
  }
  winners[tid] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint width = 128; width; width >>= 1) {
    if (tid < width) {
      uint a = winners[tid], b = winners[tid + width];
      if (a == invalid || b == invalid) winners[tid] = invalid;
      else if (b != empty && (a == empty || logits[b] > logits[a] || (logits[b] == logits[a] && b < a)))
        winners[tid] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!tid) out[group] = winners[0];
}

// One row of the Q6 head as pinned MLX projects 6 to 16 rows (affine_qmv_nax):
// each threadgroup's eight SIMD groups split K in 128-wide steps for 32
// tokens. A lane owns 32 values of one affine group per step and feeds four
// of them to each of eight 16-deep matrix steps; SIMD group 0 then adds the
// other seven partial tiles in order. Rows are independent, so the other
// fifteen left-operand rows stay zero.
kernel void vocab_project_q6_nax(device const bfloat *hidden, device const uchar *weight,
                                 device const FileBF16 *scale, device const FileBF16 *bias,
                                 device bfloat *out, constant uint *p [[buffer(15)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  device const FileWord *words = (device const FileWord *)weight;
  uint quad = lane >> 2;
  uint cx = ((quad & 2) | (lane & 1)) * 4, fm = (quad & 4) | ((lane >> 1) & 3);
  uint k_lane = 8 * cx, first = group * 32;
  device const bfloat *x = hidden + p[0] * 2048;
  constexpr auto spec = matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> mma;
  auto left = mma.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = mma.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = mma.get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
  for (uint i = 0; i < 16; ++i) acc[i] = 0;
  for (uint k = sg * 128; k < 2048; k += 1024) {
    uint span = k + k_lane, g = span / 64;
    for (uint f = 0; f < 8; ++f) {
      for (uint i = 0; i < 8; ++i)
        left[i] = fm == 0 && i < 4 ? x[span + 4 * f + i] : bfloat(0);
      for (uint t = 0; t < 2; ++t)
        for (uint r = 0; r < 2; ++r) {
          uint token = min(first + 16 * t + 8 * r + fm, p[1] - 1);
          float s = scale[token * 32 + g], b = bias[token * 32 + g];
          uint bit = span * 6 + 24 * f, word = bit / 32, shift = bit % 32;
          device const FileWord *row = words + token * 384;
          uint q = uint(row[word]) >> shift;
          if (shift + 24 > 32) q |= uint(row[word + 1]) << (32 - shift);
          for (uint j = 0; j < 4; ++j)
            right[8 * t + 4 * r + j] = bfloat(s * float((q >> (6 * j)) & 63) + b);
        }
      mma.run(left, right, acc);
    }
  }
  threadgroup float parts[7 * 32];
  // Only the first destination row is real: lanes with fm == 0 hold it in
  // elements 0-3 and 8-11.
  if (sg > 0 && fm == 0)
    for (uint i = 0; i < 16; ++i)
      if (i % 8 < 4) parts[(sg - 1) * 32 + 16 * (i / 8) + cx + i % 4] = acc[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && fm == 0)
    for (uint i = 0; i < 16; ++i) {
      if (i % 8 >= 4) continue;
      uint column = 16 * (i / 8) + cx + i % 4;
      float v = acc[i];
      for (uint part = 0; part < 7; ++part) v += parts[part * 32 + column];
      if (first + column < p[1]) out[first + column] = bfloat(v);
    }
}

// One row of the Q6 head as pinned MLX projects 2 to 5 rows (affine_qmv_wide):
// eight lanes per token each take every eighth affine group, add each 8-value
// sub-chunk's dot to the row total, then shuffle down by 4, 2 and 1.
kernel void vocab_project_q6_wide(device const bfloat *hidden, device const uchar *weight,
                                  device const FileBF16 *scale, device const FileBF16 *bias,
                                  device bfloat *out, constant uint *p [[buffer(15)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  uint owner = lane % 8, token = group * 8 + sg * 4 + lane / 8;
  uint row = min(token, p[1] - 1);
  device const uchar *codes = weight + row * 1536;
  device const bfloat *x = hidden + p[0] * 2048;
  float result = 0;
  for (uint g = owner; g < 32; g += 8) {
    float s = scale[row * 32 + g], b = bias[row * 32 + g];
    for (uint chunk = 0; chunk < 8; ++chunk) {
      uint k0 = g * 64 + chunk * 8;
      device const uchar *c = codes + k0 * 3 / 4;
      float w[8];
      for (uint i = 0; i < 2; ++i) {
        uint a0 = c[3 * i], a1 = c[3 * i + 1], a2 = c[3 * i + 2];
        w[4 * i] = fma(float(a0 & 63), s, b);
        w[4 * i + 1] = fma(float(((a0 >> 6) & 3) + ((a1 & 15) << 2)), s, b);
        w[4 * i + 2] = fma(float(((a1 >> 4) & 15) + ((a2 & 3) << 4)), s, b);
        w[4 * i + 3] = fma(float((a2 >> 2) & 63), s, b);
      }
      float acc = 0;
      for (uint i = 0; i < 8; ++i) acc = fma(float(x[k0 + i]), w[i], acc);
      result += acc;
    }
  }
  result += simd_shuffle_down(result, 4);
  result += simd_shuffle_down(result, 2);
  result += simd_shuffle_down(result, 1);
  if (owner == 0 && token < p[1]) out[token] = bfloat(result);
}

// ---- Exact GPU top-64 and draft sampling (Step 4) ---------------------------

static inline uint float_to_sort_key(float v) {
  if (v == -INFINITY) return 0u;
  uint u = (v == 0.f) ? 0u : as_type<uint>(v);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline float sort_key_to_float(uint key) {
  if (key == 0u) return -INFINITY;
  uint u = (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
  return as_type<float>(u);
}

static inline uint tg_prefix_256(uint val, uint sg, uint lane,
                                 threadgroup uint *sg_totals,
                                 threadgroup uint &total_out) {
  uint local = simd_prefix_exclusive_sum(val);
  uint ssum = simd_sum(val);
  if (lane == 0) sg_totals[sg] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    uint v = lane < 8 ? sg_totals[lane] : 0u;
    uint p = simd_prefix_exclusive_sum(v);
    if (lane < 8) sg_totals[lane] = p;
    if (lane == 7) total_out = p + v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return local + sg_totals[sg];
}

static inline void bitonic_sort_64(threadgroup float *vals,
                                   threadgroup uint *ids, uint tid) {
  for (uint k = 2; k <= 64; k <<= 1) {
    for (uint j = k >> 1; j > 0; j >>= 1) {
      if (tid < 64) {
        uint ixj = tid ^ j;
        if (ixj > tid) {
          float va = vals[tid], vb = vals[ixj];
          uint ia = ids[tid], ib = ids[ixj];
          bool a_better = (va > vb) || (va == vb && ia < ib);
          bool want_a_first = ((tid & k) == 0);
          if (want_a_first ? !a_better : a_better) {
            vals[tid] = vb; vals[ixj] = va;
            ids[tid] = ib;  ids[ixj] = ia;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

struct TopKScratch {
  atomic_uint hist[256];
  uint sg_totals[8];
  uint total;
  uint bin;
  uint above;
  uint eq;
  uint found;
  atomic_uint out_n;
  float vals[64];
  uint ids[64];
};

// Exact top-64 extraction over `iters` (<= 16) keys per thread across 256
// threads, breaking ties by lowest ID. `fine_bits` enables lower-16-bit passes
// when FP32 presence penalties may split a BF16 bucket.
static inline void tg_extract_topk64(const thread uint *keys,
                                     const thread uint *ids, uint iters,
                                     bool fine_bits, bool ordered_ids,
                                     uint tid, uint sg, uint lane,
                                     threadgroup TopKScratch &s) {
  uint prefix = 0u, mask_above = 0u, above = 0u, eq = 0u;
  bool all_fit = false;
  for (uint pass = 0; pass < 4; ++pass) {
    if (pass >= 2 && (!fine_bits || above + eq <= 64u)) break;
    uint shift = 24u - pass * 8u;
    atomic_store_explicit(&s.hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0; it < iters; ++it) {
      uint k = keys[it];
      if (k != 0u && (k & mask_above) == prefix)
        atomic_fetch_add_explicit(&s.hist[(k >> shift) & 255u], 1u,
                                  memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint h = atomic_load_explicit(&s.hist[255u - tid], memory_order_relaxed);
    uint before = tg_prefix_256(h, sg, lane, s.sg_totals, s.total);
    uint need = 64u - above;
    if (tid == 0) { s.bin = 0u; s.above = above; s.eq = 0u; s.found = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (before < need && before + h >= need) {
      s.bin = 255u - tid;
      s.above = above + before;
      s.eq = h;
      s.found = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!s.found) {
      all_fit = true;
      break;
    }
    prefix |= (s.bin << shift);
    mask_above |= (0xFFu << shift);
    above = s.above;
    eq = s.eq;
    if (above + eq <= 64u) break;
  }

  if (tid < 64) { s.vals[tid] = -INFINITY; s.ids[tid] = 0xFFFFFFFFu; }
  if (tid == 0) atomic_store_explicit(&s.out_n, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (all_fit || above + eq <= 64u) {
    for (uint it = 0; it < iters; ++it) {
      uint k = keys[it];
      if (k != 0u && (k & mask_above) >= prefix) {
        uint pos = atomic_fetch_add_explicit(&s.out_n, 1u, memory_order_relaxed);
        if (pos < 64u) {
          s.vals[pos] = sort_key_to_float(k);
          s.ids[pos] = ids[it];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }

  // Strictly above cutoff: all `above` (< 64) items fit.
  for (uint it = 0; it < iters; ++it) {
    uint k = keys[it];
    if (k != 0u && (k & mask_above) > prefix) {
      uint pos = atomic_fetch_add_explicit(&s.out_n, 1u, memory_order_relaxed);
      if (pos < 64u) {
        s.vals[pos] = sort_key_to_float(k);
        s.ids[pos] = ids[it];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Tie-overflow at `prefix`: pick the `rem = 64 - above` lowest-ID items.
  if (ordered_ids) {
    uint taken = above;
    for (uint it = 0; it < iters && taken < 64u; ++it) {
      uint k = keys[it];
      uint match = (k != 0u && (k & mask_above) == prefix) ? 1u : 0u;
      uint off = tg_prefix_256(match, sg, lane, s.sg_totals, s.total);
      if (match && taken + off < 64u) {
        s.vals[taken + off] = sort_key_to_float(k);
        s.ids[taken + off] = ids[it];
      }
      taken += s.total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }

  // Unordered IDs (pass 2): ascending 3-pass radix on 24-bit unique token ID.
  uint rem = 64u - above;
  uint id_pref = 0u, id_mask = 0u, id_less = 0u;
  for (uint pass = 0; pass < 3; ++pass) {
    uint shift = 16u - pass * 8u;
    atomic_store_explicit(&s.hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint it = 0; it < iters; ++it) {
      uint k = keys[it];
      if (k != 0u && (k & mask_above) == prefix &&
          (ids[it] & id_mask) == id_pref)
        atomic_fetch_add_explicit(&s.hist[(ids[it] >> shift) & 255u], 1u,
                                  memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint h = atomic_load_explicit(&s.hist[tid], memory_order_relaxed);
    uint before = tg_prefix_256(h, sg, lane, s.sg_totals, s.total);
    uint need = rem - id_less;
    if (tid == 0) { s.bin = 255u; s.above = id_less; s.found = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (before < need && before + h >= need) {
      s.bin = tid;
      s.above = id_less + before;
      s.found = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    id_pref |= (s.bin << shift);
    id_mask |= (0xFFu << shift);
    id_less = s.above;
  }
  for (uint it = 0; it < iters; ++it) {
    uint k = keys[it];
    if (k != 0u && (k & mask_above) == prefix && ids[it] <= id_pref) {
      uint pos = atomic_fetch_add_explicit(&s.out_n, 1u, memory_order_relaxed);
      if (pos < 64u) {
        s.vals[pos] = sort_key_to_float(k);
        s.ids[pos] = ids[it];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Pass 1: extract exact per-block top-64 logits (applying optional `seen`
// presence penalty on GPU). Grid: (blocks, rows, 1), width 256.
kernel void vocab_topk_pass1(device const bfloat *logits,
                             device const uint *seen,
                             device float *out_vals,
                             device uint *out_ids,
                             device uint *out_bad,
                             constant uint *p [[buffer(15)]],
                             uint3 g [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  uint vocab = p[0], blocks = p[1], apply_seen = p[3];
  float presence = as_type<float>(p[2]);
  uint block = g.x, row = g.y;
  uint chunk = (((vocab + blocks - 1u) / blocks) + 255u) & ~255u;
  uint iters = min(16u, chunk / 256u);
  uint base = block * chunk;
  device const bfloat *row_logits = logits + row * vocab;

  uint keys[16], ids[16];
  bool bad = false;
  for (uint it = 0; it < iters; ++it) {
    uint id = base + it * 256u + tid;
    ids[it] = id;
    if (id < vocab) {
      float v = float(row_logits[id]);
      if (!isfinite(v)) {
        bad = true;
        keys[it] = 0u;
      } else {
        if (apply_seen && ((seen[id >> 5] >> (id & 31u)) & 1u))
          v -= presence;
        keys[it] = float_to_sort_key(v);
      }
    } else {
      keys[it] = 0u;
    }
  }

  threadgroup TopKScratch s;
  threadgroup atomic_uint tg_bad;
  if (tid == 0) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_any(bad) && lane == 0)
    atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);

  tg_extract_topk64(keys, ids, iters, apply_seen != 0u, true, tid, sg, lane, s);

  uint dst = (row * blocks + block) * 64u;
  if (tid < 64) {
    out_vals[dst + tid] = s.vals[tid];
    out_ids[dst + tid] = s.ids[tid];
  }
  if (tid == 0)
    out_bad[row * blocks + block] =
        atomic_load_explicit(&tg_bad, memory_order_relaxed);
}

// Pass 2: merge per-block top-64 into sorted global top-64 per row.
// Grid: (1, rows, 1), width 256.
kernel void vocab_topk_pass2(device const float *in_vals,
                             device const uint *in_ids,
                             device const uint *in_bad,
                             device float *out_vals,
                             device uint *out_ids,
                             device uint *out_meta,
                             constant uint *p [[buffer(15)]],
                             uint3 g [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  uint blocks = p[0], apply_seen = p[1];
  uint row = g.y;
  uint total = blocks * 64u;
  uint iters = (total + 255u) / 256u;
  uint src = row * total;

  uint keys[16], ids[16];
  for (uint it = 0; it < iters; ++it) {
    uint idx = it * 256u + tid;
    if (idx < total) {
      float v = in_vals[src + idx];
      uint id = in_ids[src + idx];
      ids[it] = id;
      keys[it] = (id == 0xFFFFFFFFu) ? 0u : float_to_sort_key(v);
    } else {
      ids[it] = 0xFFFFFFFFu;
      keys[it] = 0u;
    }
  }

  threadgroup TopKScratch s;
  threadgroup atomic_uint tg_bad;
  if (tid == 0) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool bad = (tid < blocks) && (in_bad[row * blocks + tid] != 0u);
  if (simd_any(bad) && lane == 0)
    atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);

  tg_extract_topk64(keys, ids, iters, apply_seen != 0u, false, tid, sg, lane, s);
  bitonic_sort_64(s.vals, s.ids, tid);

  if (tid < 64) {
    out_vals[row * 64u + tid] = s.vals[tid];
    out_ids[row * 64u + tid] = s.ids[tid];
  }
  if (tid == 0) {
    uint any_bad = atomic_load_explicit(&tg_bad, memory_order_relaxed);
    out_meta[row] = (any_bad || !isfinite(s.vals[0])) ? 0xFFFFFFFFu : s.ids[0];
  }
}

// Draft head pass 2 + stochastic draw from filtered top-64 q distribution,
// writing draft_token[i] for chained drafting and saving q's normalized
// distribution for exact Leviathan/Chen rejection sampling. Grid: (1,1,1), 256.
kernel void vocab_topk_sample(device const float *in_vals,
                              device const uint *in_ids,
                              device const uint *in_bad,
                              device const uint *seen,
                              device const uint *prev0,
                              device const uint *prev1,
                              device uint *out_token,
                              device uint *out_dist_ids,
                              device float *out_dist_probs,
                              device uint *out_dist_n,
                              constant uint *p [[buffer(15)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  uint blocks = p[0] & 0xFFFFu;
  uint draft_idx = p[0] >> 16;
  uint vocab_limit = p[1];
  float temp = as_type<float>(p[2]);
  float top_p = as_type<float>(p[3]);
  float min_p = as_type<float>(p[4]);
  uint top_k = p[5];
  float presence = as_type<float>(p[6]);
  float rng_u = as_type<float>(p[7]);
  bool apply_seen = presence > 0.f;

  uint total = blocks * 64u;
  uint iters = (total + 255u) / 256u;
  uint keys[16], ids[16];
  for (uint it = 0; it < iters; ++it) {
    uint idx = it * 256u + tid;
    if (idx < total) {
      float v = in_vals[idx];
      uint id = in_ids[idx];
      ids[it] = id;
      keys[it] = (id == 0xFFFFFFFFu) ? 0u : float_to_sort_key(v);
    } else {
      ids[it] = 0xFFFFFFFFu;
      keys[it] = 0u;
    }
  }

  threadgroup TopKScratch s;
  threadgroup atomic_uint tg_bad;
  if (tid == 0) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool bad = (tid < blocks) && (in_bad[tid] != 0u);
  if (simd_any(bad) && lane == 0)
    atomic_store_explicit(&tg_bad, 1u, memory_order_relaxed);

  tg_extract_topk64(keys, ids, iters, apply_seen, false, tid, sg, lane, s);

  // Penalize earlier chained draft tokens from this same submission if not
  // already marked in `seen`.
  if (apply_seen && draft_idx > 0u && tid < 64u) {
    uint id = s.ids[tid];
    if (id != 0xFFFFFFFFu && !((seen[id >> 5] >> (id & 31u)) & 1u)) {
      uint p0 = prev0[0];
      uint p1 = draft_idx >= 2u ? prev1[0] : 0xFFFFFFFFu;
      if (id == p0 || id == p1)
        s.vals[tid] -= presence;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bitonic_sort_64(s.vals, s.ids, tid);

  if (tid == 0) {
    uint any_bad = atomic_load_explicit(&tg_bad, memory_order_relaxed);
    if (any_bad || !isfinite(s.vals[0]) || s.ids[0] >= vocab_limit) {
      out_token[0] = vocab_limit;
      out_dist_n[0] = 0u;
      return;
    }
    uint n = (top_k > 0u && top_k < 64u) ? top_k : 64u;
    while (n > 1u && (s.ids[n - 1u] >= vocab_limit || !isfinite(s.vals[n - 1u])))
      --n;
    float w[64];
    float sum = 0.f;
    float top = s.vals[0];
    for (uint i = 0; i < n; ++i) {
      w[i] = exp((s.vals[i] - top) / temp);
      sum += w[i];
    }
    if (top_p > 0.f && top_p < 1.f) {
      float run = 0.f;
      for (uint i = 0; i < n; ++i) {
        run += w[i];
        if (run >= top_p * sum) {
          n = i + 1u;
          sum = run;
          break;
        }
      }
    }
    if (min_p > 0.f) {
      uint k = 1u;
      while (k < n && w[k] >= min_p * w[0]) ++k;
      for (uint i = k; i < n; ++i) sum -= w[i];
      n = k;
    }
    float inv = 1.f / sum;
    for (uint i = 0; i < n; ++i) {
      out_dist_ids[i] = s.ids[i];
      out_dist_probs[i] = w[i] * inv;
    }
    for (uint i = n; i < 64u; ++i) {
      out_dist_ids[i] = 0xFFFFFFFFu;
      out_dist_probs[i] = 0.f;
    }
    out_dist_n[0] = n;
    float u = rng_u * sum;
    uint chosen = s.ids[n - 1u];
    for (uint i = 0; i < n; ++i) {
      if ((u -= w[i]) < 0.f) {
        chosen = s.ids[i];
        break;
      }
    }
    out_token[0] = chosen;
  }
}

// Fast 2-dispatch batched greedy argmax across all R verify rows in parallel.
// Bit-exact to vocab_argmax (ties go to lowest ID, nonfinite -> UINT_MAX).
// Grid pass1: (blocks, rows, 1), width 256; pass2: (1, rows, 1), width 64.
kernel void vocab_argmax_rows_p1(device const bfloat *logits,
                                 device float *out_vals,
                                 device uint *out_ids,
                                 constant uint *p [[buffer(15)]],
                                 uint3 g [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  uint vocab = p[0], blocks = p[1];
  uint block = g.x, row = g.y;
  uint chunk = (((vocab + blocks - 1u) / blocks) + 255u) & ~255u;
  uint base = block * chunk;
  device const bfloat *row_logits = logits + row * vocab;

  constexpr uint invalid = UINT_MAX, empty = UINT_MAX - 1u;
  float best_v = -INFINITY;
  uint best_i = empty;
  bool bad = false;
  for (uint off = tid; off < chunk; off += 256u) {
    uint id = base + off;
    if (id >= vocab) break;
    float v = float(row_logits[id]);
    if (!isfinite(v)) { bad = true; break; }
    if (v > best_v || (v == best_v && id < best_i)) {
      best_v = v;
      best_i = id;
    }
  }
  if (simd_any(bad)) {
    best_i = invalid;
  } else {
    for (ushort d = 16; d > 0; d >>= 1) {
      float ov = simd_shuffle_down(best_v, d);
      uint oi = simd_shuffle_down(best_i, d);
      if (oi != empty && (best_i == empty || ov > best_v || (ov == best_v && oi < best_i))) {
        best_v = ov;
        best_i = oi;
      }
    }
  }
  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  if (lane == 0) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float bv = -INFINITY;
    uint bi = empty;
    for (uint s = 0; s < 8; ++s) {
      uint si = sg_i[s];
      float sv = sg_v[s];
      if (si == invalid) { bi = invalid; break; }
      if (si != empty && (bi == empty || sv > bv || (sv == bv && si < bi))) {
        bv = sv;
        bi = si;
      }
    }
    out_vals[row * blocks + block] = bv;
    out_ids[row * blocks + block] = bi;
  }
}

kernel void vocab_argmax_rows_p2(device const float *in_vals,
                                 device const uint *in_ids,
                                 device uint *out_meta,
                                 constant uint *p [[buffer(15)]],
                                 uint3 g [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  uint blocks = p[0], row = g.y;
  constexpr uint invalid = UINT_MAX, empty = UINT_MAX - 1u;
  float best_v = -INFINITY;
  uint best_i = empty;
  if (tid < blocks) {
    best_v = in_vals[row * blocks + tid];
    best_i = in_ids[row * blocks + tid];
  }
  if (simd_any(best_i == invalid)) {
    best_i = invalid;
  } else {
    for (ushort d = 16; d > 0; d >>= 1) {
      float ov = simd_shuffle_down(best_v, d);
      uint oi = simd_shuffle_down(best_i, d);
      if (oi != empty && (best_i == empty || ov > best_v || (ov == best_v && oi < best_i))) {
        best_v = ov;
        best_i = oi;
      }
    }
  }
  threadgroup float sg_v[2];
  threadgroup uint sg_i[2];
  if (lane == 0) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint a = sg_i[0], b = sg_i[1];
    float va = sg_v[0], vb = sg_v[1];
    if (a == invalid || b == invalid)
      out_meta[row] = invalid;
    else if (b != empty && (a == empty || vb > va || (vb == va && b < a)))
      out_meta[row] = b;
    else
      out_meta[row] = a;
  }
}
