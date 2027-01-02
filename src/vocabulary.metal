#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
#include "mpp_accumulator.h"
using namespace metal;
using namespace mpp::tensor_ops;
#include "file_affine.h"

kernel void vocab_embed_q8(device const uint *ids, device const uchar *weight,
                           device const FileBF16 *scale, device const FileBF16 *bias,
                           device bfloat *out, constant uint *p [[buffer(15)]],
                           uint i [[thread_position_in_grid]]) {
  if (i >= p[0] * 2048) return;
  uint row = i / 2048, col = i % 2048;
  if (ids[row] == 0xffffffffu) return; // prefilled visual row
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
  uint first = group * 32;
  device const bfloat *x = hidden + p[0] * 2048;
#ifdef QD_MMA_TILES
  // One row across 8 SIMD groups (4 tokens per SG, 8 lanes per token): avoids
  // running a 16-row matrix tile with 15 zero rows.
  uint owner = lane & 7u;
  uint token = first + sg * 4u + (lane >> 3);
  if (token >= p[1])
    return;
  device const FileWord *wbase = words + ulong(token) * 384u;
  device const FileBF16 *sbase = scale + ulong(token) * 32u;
  device const FileBF16 *bbase = bias + ulong(token) * 32u;
  float acc = 0.f;
  for (uint g = owner; g < 32u; g += 8u) {
    float s = float(sbase[g]), b = float(bbase[g]);
    device const FileWord *w32 = wbase + g * 12u;
    float dot = 0.f, xsum = 0.f;
#pragma clang loop unroll(full)
    for (uint ch = 0; ch < 4u; ++ch) {
      uint u0 = uint(w32[ch * 3u]), u1 = uint(w32[ch * 3u + 1u]),
           u2 = uint(w32[ch * 3u + 2u]);
      float4 q0 = float4(float(u0 & 63u), float((u0 >> 6) & 63u),
                         float((u0 >> 12) & 63u), float((u0 >> 18) & 63u));
      float4 q1 = float4(float((u0 >> 24) & 63u),
                         float(((u0 >> 30) | (u1 << 2)) & 63u),
                         float((u1 >> 4) & 63u), float((u1 >> 10) & 63u));
      float4 q2 = float4(float((u1 >> 16) & 63u), float((u1 >> 22) & 63u),
                         float(((u1 >> 28) | (u2 << 4)) & 63u),
                         float((u2 >> 2) & 63u));
      float4 q3 = float4(float((u2 >> 8) & 63u), float((u2 >> 14) & 63u),
                         float((u2 >> 20) & 63u), float((u2 >> 26) & 63u));
      uint k = g * 64u + ch * 16u;
      float4 x0 = float4(*(device const bfloat4 *)(x + k));
      float4 x1 = float4(*(device const bfloat4 *)(x + k + 4u));
      float4 x2 = float4(*(device const bfloat4 *)(x + k + 8u));
      float4 x3 = float4(*(device const bfloat4 *)(x + k + 12u));
      xsum += ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w)) +
              ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
      dot = fma(q0.x, x0.x, fma(q0.y, x0.y, fma(q0.z, x0.z, fma(q0.w, x0.w, dot))));
      dot = fma(q1.x, x1.x, fma(q1.y, x1.y, fma(q1.z, x1.z, fma(q1.w, x1.w, dot))));
      dot = fma(q2.x, x2.x, fma(q2.y, x2.y, fma(q2.z, x2.z, fma(q2.w, x2.w, dot))));
      dot = fma(q3.x, x3.x, fma(q3.y, x3.y, fma(q3.z, x3.z, fma(q3.w, x3.w, dot))));
    }
    acc += fma(s, dot, b * xsum);
  }
  acc += simd_shuffle_down(acc, 4);
  acc += simd_shuffle_down(acc, 2);
  acc += simd_shuffle_down(acc, 1);
  if (owner == 0u)
    out[token] = bfloat(acc);
#else
  uint quad = lane >> 2;
  uint cx = ((quad & 2) | (lane & 1)) * 4, fm = (quad & 4) | ((lane >> 1) & 3);
  uint k_lane = 8 * cx;
  constexpr auto spec = matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) mma;
  auto left = mma.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = mma.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = mpp_accumulator(mma, left, right);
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
#endif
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

template <uint K>
static inline void bitonic_sort_topk(threadgroup float *vals,
                                   threadgroup uint *ids, uint tid) {
  for (uint k = 2; k <= K; k <<= 1) {
    for (uint j = k >> 1; j > 0; j >>= 1) {
      if (tid < K) {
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

// Exact top-K extraction over `iters` (<= 16) keys per thread across 256
// threads, breaking ties by lowest ID. `fine_bits` enables lower-16-bit passes
// when FP32 presence penalties may split a BF16 bucket.
template <uint K>
static inline void tg_extract_topk(const thread uint *keys,
                                     const thread uint *ids, uint iters,
                                     bool fine_bits, bool ordered_ids,
                                     uint tid, uint sg, uint lane,
                                     threadgroup TopKScratch &s) {
  uint prefix = 0u, mask_above = 0u, above = 0u, eq = 0u;
  bool all_fit = false;
  for (uint pass = 0; pass < 4; ++pass) {
    if (pass >= 2 && (!fine_bits || above + eq <= K)) break;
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
    uint need = K - above;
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
    if (above + eq <= K) break;
  }

  if (tid < K) { s.vals[tid] = -INFINITY; s.ids[tid] = 0xFFFFFFFFu; }
  if (tid == 0) atomic_store_explicit(&s.out_n, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (all_fit || above + eq <= K) {
    for (uint it = 0; it < iters; ++it) {
      uint k = keys[it];
      if (k != 0u && (k & mask_above) >= prefix) {
        uint pos = atomic_fetch_add_explicit(&s.out_n, 1u, memory_order_relaxed);
        if (pos < K) {
          s.vals[pos] = sort_key_to_float(k);
          s.ids[pos] = ids[it];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }

  // Strictly above cutoff: all `above` (< K) items fit.
  for (uint it = 0; it < iters; ++it) {
    uint k = keys[it];
    if (k != 0u && (k & mask_above) > prefix) {
      uint pos = atomic_fetch_add_explicit(&s.out_n, 1u, memory_order_relaxed);
      if (pos < K) {
        s.vals[pos] = sort_key_to_float(k);
        s.ids[pos] = ids[it];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Tie-overflow at `prefix`: pick the `rem = K - above` lowest-ID items.
  if (ordered_ids) {
    uint taken = above;
    for (uint it = 0; it < iters && taken < K; ++it) {
      uint k = keys[it];
      uint match = (k != 0u && (k & mask_above) == prefix) ? 1u : 0u;
      uint off = tg_prefix_256(match, sg, lane, s.sg_totals, s.total);
      if (match && taken + off < K) {
        s.vals[taken + off] = sort_key_to_float(k);
        s.ids[taken + off] = ids[it];
      }
      taken += s.total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }

  // Unordered IDs (pass 2): ascending 3-pass radix on 24-bit unique token ID.
  uint rem = K - above;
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
      if (pos < K) {
        s.vals[pos] = sort_key_to_float(k);
        s.ids[pos] = ids[it];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Pass 1: extract exact per-block top-K logits (applying optional `seen`
// presence penalty on GPU). Grid: (blocks, rows, 1), width 256.
template <uint K>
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

  tg_extract_topk<K>(keys, ids, iters, apply_seen != 0u, true, tid, sg, lane, s);

  uint dst = (row * blocks + block) * K;
  if (tid < K) {
    out_vals[dst + tid] = s.vals[tid];
    out_ids[dst + tid] = s.ids[tid];
  }
  if (tid == 0)
    out_bad[row * blocks + block] =
        atomic_load_explicit(&tg_bad, memory_order_relaxed);
}

// Pass 2: merge per-block top-K into sorted global top-K per row.
// Grid: (1, rows, 1), width 256.
template <uint K>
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
  uint total = blocks * K;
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

  tg_extract_topk<K>(keys, ids, iters, apply_seen != 0u, false, tid, sg, lane, s);
  bitonic_sort_topk<K>(s.vals, s.ids, tid);

  if (tid < K) {
    out_vals[row * K + tid] = s.vals[tid];
    out_ids[row * K + tid] = s.ids[tid];
  }
  if (tid == 0) {
    uint any_bad = atomic_load_explicit(&tg_bad, memory_order_relaxed);
    out_meta[row] = (any_bad || !isfinite(s.vals[0])) ? 0xFFFFFFFFu : s.ids[0];
  }
}

// DFlash2 uses compact top-16 rows in both passes. Target sampling
// and the other draft heads retain the original top-64 layout.
#define VOCAB_TOPK(K, NAME)                                                   \
  template [[host_name("vocab_topk_pass1" NAME)]] kernel void vocab_topk_pass1<K>(      \
      device const bfloat *, device const uint *, device float *, device uint *, \
      device uint *, constant uint *, uint3, uint, uint, uint);               \
  template [[host_name("vocab_topk_pass2" NAME)]] kernel void vocab_topk_pass2<K>(      \
      device const float *, device const uint *, device const uint *,         \
      device float *, device uint *, device uint *, constant uint *, uint3,   \
      uint, uint, uint);
VOCAB_TOPK(64, "")
VOCAB_TOPK(16, "_16")
#undef VOCAB_TOPK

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

  tg_extract_topk<64>(keys, ids, iters, apply_seen, false, tid, sg, lane, s);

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
  bitonic_sort_topk<64>(s.vals, s.ids, tid);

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

// Sum each activation group once across the vocabulary. Keep the same
// order of FP32 additions as the single-row Q6 head.
kernel void vocab_group_sums(device const bfloat *hidden, device float *out,
                              constant uint *p [[buffer(15)]],
                              uint r [[threadgroup_position_in_grid]],
                              uint g [[thread_index_in_simdgroup]]) {
  device const bfloat *hbase = hidden + p[0] * 2048u;
  float sum = 0;
  for (uint ch = 0; ch < 4u; ++ch) {
    uint k = g * 64u + ch * 16u;
    device const bfloat *xr = hbase + r * 2048u + k;
    float4 x0 = float4(*(device const bfloat4 *)(xr));
    float4 x1 = float4(*(device const bfloat4 *)(xr + 4));
    float4 x2 = float4(*(device const bfloat4 *)(xr + 8));
    float4 x3 = float4(*(device const bfloat4 *)(xr + 12));
    sum += ((x0.x + x0.y) + (x0.z + x0.w)) +
           ((x1.x + x1.y) + (x1.z + x1.w)) +
           ((x2.x + x2.y) + (x2.z + x2.w)) +
           ((x3.x + x3.y) + (x3.z + x3.w));
  }
  out[r * 32 + g] = sum;
}

// Eight lanes per token. Unpack 16 Q6 weights from three words and
// reuse them across rows. The reduction order is independent of N.
// p: vocabulary size, starting row in hidden. Grid: ceil(vocab/8), width 64.
template <uint N>
kernel void vocab_project_q6_fast(device const bfloat *hidden,
                                  device const uchar *weight,
                                  device const FileBF16 *scale,
                                  device const FileBF16 *bias,
                                  device bfloat *out,
                                  device const float *sums,
                                  constant uint *p [[buffer(15)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  uint vocab = p[0], row0 = p[1];
  uint owner = lane & 7u;
  uint token = group * 8u + sg * 4u + (lane >> 3);
  if (token >= vocab)
    return;
  device const FileWord *wbase = ((device const FileWord *)weight) + token * 384u;
  device const FileBF16 *sbase = scale + token * 32u;
  device const FileBF16 *bbase = bias + token * 32u;
  device const bfloat *hbase = hidden + row0 * 2048u;
  float acc[N];
#pragma clang loop unroll(full)
  for (uint r = 0; r < N; ++r)
    acc[r] = 0.f;

  for (uint g = owner; g < 32u; g += 8u) {
    float s = float(sbase[g]), b = float(bbase[g]);
    device const FileWord *w32 = wbase + g * 12u;
    float dot[N] = {};
    for (uint ch = 0; ch < 4u; ++ch) {
      uint u0 = uint(w32[ch * 3u]), u1 = uint(w32[ch * 3u + 1u]),
           u2 = uint(w32[ch * 3u + 2u]);
      float4 q0 = float4(float(u0 & 63u), float((u0 >> 6) & 63u),
                         float((u0 >> 12) & 63u), float((u0 >> 18) & 63u));
      float4 q1 = float4(float((u0 >> 24) & 63u),
                         float(((u0 >> 30) | (u1 << 2)) & 63u),
                         float((u1 >> 4) & 63u), float((u1 >> 10) & 63u));
      float4 q2 = float4(float((u1 >> 16) & 63u), float((u1 >> 22) & 63u),
                         float(((u1 >> 28) | (u2 << 4)) & 63u),
                         float((u2 >> 2) & 63u));
      float4 q3 = float4(float((u2 >> 8) & 63u), float((u2 >> 14) & 63u),
                         float((u2 >> 20) & 63u), float((u2 >> 26) & 63u));
      uint k = g * 64u + ch * 16u;
#pragma clang loop unroll(full)
      for (uint r = 0; r < N; ++r) {
        device const bfloat *xr = hbase + r * 2048u + k;
        float4 x0 = float4(*(device const bfloat4 *)(xr));
        float4 x1 = float4(*(device const bfloat4 *)(xr + 4));
        float4 x2 = float4(*(device const bfloat4 *)(xr + 8));
        float4 x3 = float4(*(device const bfloat4 *)(xr + 12));
        dot[r] = fma(q0.x, x0.x, fma(q0.y, x0.y, fma(q0.z, x0.z, fma(q0.w, x0.w, dot[r]))));
        dot[r] = fma(q1.x, x1.x, fma(q1.y, x1.y, fma(q1.z, x1.z, fma(q1.w, x1.w, dot[r]))));
        dot[r] = fma(q2.x, x2.x, fma(q2.y, x2.y, fma(q2.z, x2.z, fma(q2.w, x2.w, dot[r]))));
        dot[r] = fma(q3.x, x3.x, fma(q3.y, x3.y, fma(q3.z, x3.z, fma(q3.w, x3.w, dot[r]))));
      }
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < N; ++r)
      acc[r] += fma(s, dot[r], b * sums[r * 32u + g]);
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < N; ++r) {
    float v = acc[r];
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    if (owner == 0)
      out[r * vocab + token] = bfloat(v);
  }
}
#define VOCAB_FAST(N)                                                          \
  template [[host_name("vocab_project_q6_fast_r" #N)]] kernel void             \
  vocab_project_q6_fast<N>(device const bfloat *, device const uchar *,        \
                           device const FileBF16 *, device const FileBF16 *,   \
                           device bfloat *, device const float *,              \
                           constant uint *, uint, uint, uint);
VOCAB_FAST(1)
VOCAB_FAST(2)
VOCAB_FAST(3)
VOCAB_FAST(4)
VOCAB_FAST(5)
VOCAB_FAST(6)
VOCAB_FAST(7)
VOCAB_FAST(8)
#undef VOCAB_FAST

// The seven-row DFlash proposal head may use a different reduction order.
// Multi-row Q6 vocabulary head using NAX 16x32x16 matmul2d (for N = 5..8).
// Feeds exact integer Q6 codes (0..63 are bit-exact in BF16!) into NAX per
// 64-element affine group, then applies s * acc_g + b * xsum in FP32 once per
// group: zero inner-loop dequant FMAs and ~99.99% BF16 parity with scalar Q6.
// p: rows to score, rows before the skip, rows skipped (both multiples of 32).
// Grid: ((rows + 31) / 32, 1, 1), width 256.
template <uint N>
kernel void vocab_project_q6_nax_batch(device const bfloat *hidden,
                                       device const uchar *weight,
                                       device const FileBF16 *scale,
                                       device const FileBF16 *bias,
                                       device bfloat *out,
                                       constant uint *p [[buffer(15)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  uint vocab = p[0];
  device const FileWord *words = (device const FileWord *)weight;
  uint first = group * 32u;
  // A shortlist scores rows [0, p[1]) and then the rows p[2] further on.
  uint skip = first >= p[1] ? p[2] : 0u;
#ifdef QD_MMA_TILES
  // 8 SIMD groups: 2 halves of 16 tokens (ch_half = sg & 1) x 4 K-splits
  // (k_part = sg >> 1), 8 groups of 64 per SG, 1 block of 8 rows (N <= 8).
  uint ch_half = sg & 1u;
  uint k_part = sg >> 1;
  uint2 at = uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
                   ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
  uint col0 = ch_half * 16u + at.y;
  uint col1 = col0 + 8u;
  uint tok0 = min(first + col0, vocab - 1u) + skip;
  uint tok1 = min(first + col1, vocab - 1u) + skip;
  device const FileWord *wbase0 = words + ulong(tok0) * 384u + (at.x >> 1) * 3u;
  device const FileWord *wbase1 = words + ulong(tok1) * 384u + (at.x >> 1) * 3u;
  device const bfloat *xr0 = hidden + ulong(min(at.x, N - 1u)) * 2048u + at.y * 8u;
  device const bfloat *xr1 = hidden + ulong(min(at.x + 1u, N - 1u)) * 2048u + at.y * 8u;

  simdgroup_float8x8 sum0 = simdgroup_float8x8(0.f);
  simdgroup_float8x8 sum1 = simdgroup_float8x8(0.f);

  for (uint g = k_part; g < 32u; g += 4u) {
    uint k0 = g * 64u;
    float s0 = float(scale[ulong(tok0) * 32u + g]), b0 = float(bias[ulong(tok0) * 32u + g]);
    float s1 = float(scale[ulong(tok1) * 32u + g]), b1 = float(bias[ulong(tok1) * 32u + g]);
    device const FileWord *p0 = wbase0 + g * 12u;
    device const FileWord *p1 = wbase1 + g * 12u;
    uint a0 = uint(p0[0]), a1 = uint(p0[1]), a2 = uint(p0[2]);
    uint c0 = uint(p1[0]), c1 = uint(p1[1]), c2 = uint(p1[2]);
    float qa[16] = {
        float(a0 & 63u), float((a0 >> 6) & 63u), float((a0 >> 12) & 63u), float((a0 >> 18) & 63u),
        float((a0 >> 24) & 63u), float(((a0 >> 30) | (a1 << 2)) & 63u),
        float((a1 >> 4) & 63u), float((a1 >> 10) & 63u),
        float((a1 >> 16) & 63u), float((a1 >> 22) & 63u),
        float(((a1 >> 28) | (a2 << 4)) & 63u), float((a2 >> 2) & 63u),
        float((a2 >> 8) & 63u), float((a2 >> 14) & 63u),
        float((a2 >> 20) & 63u), float((a2 >> 26) & 63u)};
    float qb[16] = {
        float(c0 & 63u), float((c0 >> 6) & 63u), float((c0 >> 12) & 63u), float((c0 >> 18) & 63u),
        float((c0 >> 24) & 63u), float(((c0 >> 30) | (c1 << 2)) & 63u),
        float((c1 >> 4) & 63u), float((c1 >> 10) & 63u),
        float((c1 >> 16) & 63u), float((c1 >> 22) & 63u),
        float(((c1 >> 28) | (c2 << 4)) & 63u), float((c2 >> 2) & 63u),
        float((c2 >> 8) & 63u), float((c2 >> 14) & 63u),
        float((c2 >> 20) & 63u), float((c2 >> 26) & 63u)};
    bfloat4 x00 = *(device const bfloat4 *)(xr0 + k0);
    bfloat4 x01 = *(device const bfloat4 *)(xr0 + k0 + 4u);
    bfloat4 x10 = *(device const bfloat4 *)(xr1 + k0);
    bfloat4 x11 = *(device const bfloat4 *)(xr1 + k0 + 4u);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      simdgroup_float8x8 wa, wb, right;
      wa.thread_elements()[0] = fma(qa[j], s0, b0);
      wa.thread_elements()[1] = fma(qa[8u + j], s0, b0);
      wb.thread_elements()[0] = fma(qb[j], s1, b1);
      wb.thread_elements()[1] = fma(qb[8u + j], s1, b1);
      right.thread_elements()[0] = float(j < 4u ? x00[j] : x01[j - 4u]);
      right.thread_elements()[1] = float(j < 4u ? x10[j] : x11[j - 4u]);
      simdgroup_barrier(mem_flags::mem_none);
      simdgroup_multiply_accumulate(sum0, wa, right, sum0);
      simdgroup_multiply_accumulate(sum1, wb, right, sum1);
    }
  }

  threadgroup float parts[3][2][32][4];
  if (k_part) {
    parts[k_part - 1u][ch_half][lane][0] = sum0.thread_elements()[0];
    parts[k_part - 1u][ch_half][lane][1] = sum0.thread_elements()[1];
    parts[k_part - 1u][ch_half][lane][2] = sum1.thread_elements()[0];
    parts[k_part - 1u][ch_half][lane][3] = sum1.thread_elements()[1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_part == 0u) {
    float v0 = sum0.thread_elements()[0], v1 = sum0.thread_elements()[1];
    float v2 = sum1.thread_elements()[0], v3 = sum1.thread_elements()[1];
#pragma clang loop unroll(full)
    for (uint part = 0; part < 3u; ++part) {
      v0 += parts[part][ch_half][lane][0];
      v1 += parts[part][ch_half][lane][1];
      v2 += parts[part][ch_half][lane][2];
      v3 += parts[part][ch_half][lane][3];
    }
    if (at.x < N) {
      if (first + col0 < vocab) out[at.x * vocab + first + col0] = bfloat(v0);
      if (first + col1 < vocab) out[at.x * vocab + first + col1] = bfloat(v2);
    }
    if (at.x + 1u < N) {
      if (first + col0 < vocab) out[(at.x + 1u) * vocab + first + col0] = bfloat(v1);
      if (first + col1 < vocab) out[(at.x + 1u) * vocab + first + col1] = bfloat(v3);
    }
  }
#else
  uint quad = lane >> 2;
  uint cx = ((quad & 2) | (lane & 1)) * 4u;
  uint fm = (quad & 4) | ((lane >> 1) & 3);
  constexpr auto spec = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) mma;
  auto left = mma.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = mma.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = mpp_accumulator(mma, left, right);
  auto grp = mpp_accumulator(mma, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i)
    acc[i] = 0.f;
  uint tok[4];
#pragma clang loop unroll(full)
  for (uint t = 0; t < 2; ++t)
    for (uint r = 0; r < 2; ++r)
      tok[2 * t + r] = min(first + 16u * t + 8u * r + fm, vocab - 1u);
  uint out_tok[8];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i) {
    out_tok[i] = min(first + cx + i, vocab - 1u);
    out_tok[4u + i] = min(first + 16u + cx + i, vocab - 1u);
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i) {
    tok[i] += skip;
    out_tok[i] += skip;
    out_tok[4u + i] += skip;
  }

  for (uint g = sg; g < 32u; g += 8u) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      grp[i] = 0.f;
    float xsum = 0.f;
#pragma clang loop unroll(full)
    for (uint f = 0; f < 4u; ++f) {
      uint kpos = g * 64u + f * 16u + cx;
      bfloat4 lx = fm < N ? *(device const bfloat4 *)(hidden + fm * 2048u + kpos)
                          : bfloat4(0);
      left[0] = lx.x; left[1] = lx.y; left[2] = lx.z; left[3] = lx.w;
      left[4] = left[5] = left[6] = left[7] = bfloat(0);
      xsum += (float(lx.x) + float(lx.y)) + (float(lx.z) + float(lx.w));
      uint bit = kpos * 6u, word = bit >> 5, shift = bit & 31u;
#pragma clang loop unroll(full)
      for (uint m = 0; m < 4; ++m) {
        device const FileWord *row = words + tok[m] * 384u;
        uint q = uint(row[word]) >> shift;
        if (shift > 8u)
          q |= uint(row[word + 1u]) << (32u - shift);
        right[4u * m + 0u] = bfloat(float(q & 63u));
        right[4u * m + 1u] = bfloat(float((q >> 6) & 63u));
        right[4u * m + 2u] = bfloat(float((q >> 12) & 63u));
        right[4u * m + 3u] = bfloat(float((q >> 18) & 63u));
      }
      mma.run(left, right, grp);
    }
    xsum += simd_shuffle_xor(xsum, 1);
    xsum += simd_shuffle_xor(xsum, 8);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      uint idx0 = out_tok[i] * 32u + g;
      uint idx1 = out_tok[4u + i] * 32u + g;
      acc[i] += fma(grp[i], float(scale[idx0]), xsum * float(bias[idx0]));
      acc[8u + i] +=
          fma(grp[8u + i], float(scale[idx1]), xsum * float(bias[idx1]));
    }
  }
  threadgroup float parts[7][N][32];
  if (sg > 0 && fm < N) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      parts[sg - 1][fm][cx + i] = acc[i];
      parts[sg - 1][fm][16u + cx + i] = acc[8u + i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && fm < N) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      uint col0 = cx + i, col1 = 16u + cx + i;
      float v0 = acc[i], v1 = acc[8u + i];
      for (uint part = 0; part < 7; ++part) {
        v0 += parts[part][fm][col0];
        v1 += parts[part][fm][col1];
      }
      if (first + col0 < vocab)
        out[fm * vocab + first + col0] = bfloat(v0);
      if (first + col1 < vocab)
        out[fm * vocab + first + col1] = bfloat(v1);
    }
  }
#endif
}
#define VOCAB_NAX(N)                                                           \
  template [[host_name("vocab_project_q6_nax_batch_r" #N)]] kernel void        \
  vocab_project_q6_nax_batch<N>(device const bfloat *, device const uchar *,   \
                                device const FileBF16 *,                       \
                                device const FileBF16 *, device bfloat *,      \
                                constant uint *, uint, uint, uint);
VOCAB_NAX(5)
VOCAB_NAX(6)
VOCAB_NAX(7)
VOCAB_NAX(8)
#undef VOCAB_NAX
