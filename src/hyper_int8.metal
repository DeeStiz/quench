// Qwen4's hyper-connections for prompt chunks on 8-bit inputs: four streams of
// 2,048 values are normalized, projected to 256 values and back, and mixed.
//
// The normalized streams are read by three products. Storing their codes
// instead, taking the injection's four outputs while the values are at hand and
// normalizing the residual again for the mix moves a third less memory than
// hc_merge_norm, projection, hc_prefill_inject_q8 and hc_up_combine do.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

typedef bfloat B;
typedef vec<bfloat, 4> B4;

#include "file_affine.h"
#include "int8_direct_tile.h"

// Four weights of a checkpoint, which only aligns single values.
inline float4 file_row(device const B *w) { return float4(w[0], w[1], w[2], w[3]); }

inline float4 logistic(float4 x) { return 1.0f / (1.0f + exp(-x)); }

// merged = x + branch * gate, as hc_merge_norm, then the codes and steps of the
// normalized values, each stream's factor and its part of the injection.
// p: rows of codes, injection outputs (4 or 0). Grid (4 M, 1, 1), width 256.
kernel void hc_merge_int8(device const B *x, device const B *branch, device const B *gate,
                          device const B *weight, device B *merged, device uint2 *codes,
                          device float2 *steps, device float *factor, device const uchar *inject,
                          device const FileBF16 *scales, device const FileBF16 *biases,
                          device float4 *injection, constant uint *p [[buffer(15)]],
                          uint3 g [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float squares[8];
  threadgroup float4 parts[8];
  const uint row = g.x / 4, stream = g.x % 4, at = tid * 8, base = g.x * 2048 + at;
  const float gain = float(gate[g.x]);
  B4 v[2];
  float sum = 0;
  UNROLL for (uint t = 0; t < 2; ++t) {
    float4 add = float4(B4(float4(*(device const B4 *)(branch + row * 2048 + at + 4 * t)) * gain));
    v[t] = B4(float4(*(device const B4 *)(x + base + 4 * t)) + add);
    *(device B4 *)(merged + base + 4 * t) = v[t];
    float4 f = float4(v[t]);
    sum += dot(f, f);
  }
  sum = simd_sum(sum);
  if (!lane)
    squares[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0;
  UNROLL for (uint j = 0; j < 8; ++j)
    sum += squares[j];
  const float inverse = precise::rsqrt(sum / 2048.0f + 1e-6f);
  if (!tid)
    factor[g.x] = inverse;

  float4 y[2];
  UNROLL for (uint t = 0; t < 2; ++t) {
    float4 w = file_row(weight + stream * 2048 + at + 4 * t);
    y[t] = float4(B4(float4(v[t]) * inverse * (1.0f + w)));
  }
  const uint block = stream * 32 + tid / 8;
  DirectCodes c = direct_codes(y[0], y[1]);
  codes[ulong(g.x) * 256 + tid] = direct_unsigned(c);
  if (!(tid & 7))
    steps[block * p[0] + row] = float2(c.step, c.step * float(c.sum));
  if (!p[1])
    return;
  const float inputs = dot(y[0] + y[1], 1.0f);
  float4 out;
  UNROLL for (uint n = 0; n < 4; ++n) {
    device const packed_uchar4 *q = (device const packed_uchar4 *)(inject + n * 8192 + stream * 2048 + at);
    float products = dot(y[0], float4(uchar4(q[0]))) + dot(y[1], float4(uchar4(q[1])));
    out[n] = fma(products, float(scales[n * 128 + block]), inputs * float(biases[n * 128 + block]));
  }
  out = simd_sum(out);
  if (!lane)
    parts[sg] = out;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    out = 0;
    UNROLL for (uint j = 0; j < 8; ++j)
      out += parts[j];
    injection[g.x] = out;
  }
}

// The injection gates of a row from its four streams' parts. p: M. Grid M threads.
kernel void hc_inject_int8(device const float4 *parts, device B4 *out,
                           constant uint *p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
  if (i >= p[0])
    return;
  float4 sum = parts[i * 4] + parts[i * 4 + 1] + parts[i * 4 + 2] + parts[i * 4 + 3];
  B4 gate = B4(logistic(float4(B4(sum)) * 0.25f));
  out[i] = B4(2.0f * float4(gate));
}

// y = the mean over the streams of sigmoid(low W^T) * norm(residual).
// p: M, rows of codes. Grid (32, M / 64 rounded up, 1), width 128.
kernel void hc_up_int8(device const uchar *codes, device const uchar *w,
                       device const float4 *columns, device const float2 *steps,
                       device const B *residual, device const B *weight, device const float *factor,
                       device B *y, constant uint *p [[buffer(15)]],
                       uint3 g [[threadgroup_position_in_grid]]) {
  const uint row = g.y * 64, col = g.x * 64;
  const DirectRuns at = direct_runs();
  B4 sum[8];
  UNROLL for (uint i = 0; i < 8; ++i)
    sum[i] = 0;
  for (uint s = 0; s < 4; ++s) {
    float4 total[8];
    const uint first = s * 2048 + col;
    direct_tile(codes, w, columns, steps, 256, 8192, p[1], row, first, at, total);
    const float4 scale[2] = {1.0f + file_row(weight + first + at.col[0]),
                             1.0f + file_row(weight + first + at.col[1])};
    UNROLL for (uint i = 0; i < 8; ++i) {
      // A row past the last is computed and dropped. Skipping it here made the
      // compiler of macOS 27.3 corrupt the sums of other rows.
      const uint r = min(row + at.r(i), p[0] - 1);
      float4 v = float4(*(device const B4 *)(residual + ulong(r) * 8192 + first + at.c(i)));
      B4 norm = B4(v * factor[r * 4 + s] * scale[i >> 1 & 1]);
      B4 gate = B4(logistic(float4(B4(total[i]))));
      sum[i] = B4(sum[i] + B4(gate * norm));
    }
  }
  UNROLL for (uint i = 0; i < 8; ++i)
    if (row + at.r(i) < p[0])
      *(device B4 *)(y + ulong(row + at.r(i)) * 2048 + col + at.c(i)) = B4(sum[i] * B(0.25f));
}
