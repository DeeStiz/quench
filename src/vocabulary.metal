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
