// The end of a Gemma 4 draft step (src/gemma4_draft.c): its token, and how sure
// the draft is of it. The rest runs on the kernels of src/gemma4_step.metal.
#include <metal_stdlib>
using namespace metal;

// Of one span of logits: the largest, its lowest token, and the sum of
// exp(x - largest). Two tokens, first to last, are left out.
// p: tokens, span, first, last. Grid (spans, 1, 1), width 256.
kernel void gemma_draft_spans(device const bfloat *logits, device uint4 *spans,
                              constant uint *p [[buffer(15)]],
                              uint g [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float peaks[8], sums[8];
  threadgroup uint ids[8];
  uint begin = g * p[1], end = min(p[0], begin + p[1]);
  float best = -INFINITY;
  uint at = 0xffffffffu;
  for (uint i = begin + tid; i < end; i += 256u) {
    float x = float(logits[i]);
    if ((i < p[2] || i > p[3]) && x > best) {
      best = x;
      at = i;
    }
  }
  float peak = simd_max(best);
  at = simd_min(best == peak ? at : 0xffffffffu);
  if (!lane) {
    peaks[sg] = peak;
    ids[sg] = at;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = -INFINITY;
  for (uint i = 0; i < 8u; ++i)
    peak = max(peak, peaks[i]);
  float sum = 0.0f;
  for (uint i = begin + tid; i < end; i += 256u)
    if (i < p[2] || i > p[3])
      sum += exp(float(logits[i]) - peak);
  sum = simd_sum(sum);
  if (!lane)
    sums[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid)
    return;
  at = 0xffffffffu;
  sum = 0.0f;
  for (uint i = 0; i < 8u; ++i) {
    if (peaks[i] == peak)
      at = min(at, ids[i]);
    sum += sums[i];
  }
  spans[g] = uint4(as_type<uint>(peak), at, as_type<uint>(sum), 0u);
}

// The token of a step, which the next one reads, and its probability.
// p: spans, step, tokens. One threadgroup of 32.
kernel void gemma_draft_pick(device const uint4 *spans, device uint *token,
                             device uint2 *picks, constant uint *p [[buffer(15)]],
                             uint tid [[thread_index_in_threadgroup]]) {
  if (tid)
    return;
  float peak = -INFINITY, sum = 0.0f;
  uint at = 0xffffffffu;
  for (uint i = 0; i < p[0]; ++i) {
    float x = as_type<float>(spans[i].x);
    if (x > peak || (x == peak && spans[i].y < at)) {
      peak = x;
      at = spans[i].y;
    }
  }
  for (uint i = 0; i < p[0]; ++i)
    sum += as_type<float>(spans[i].z) * exp(as_type<float>(spans[i].x) - peak);
  at = min(at, p[2] - 1u);
  token[0] = at;
  picks[p[1]] = uint2(at, as_type<uint>(1.0f / sum));
}
