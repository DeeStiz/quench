#include <metal_stdlib>
using namespace metal;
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
