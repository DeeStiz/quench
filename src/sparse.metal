#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;
typedef bfloat B;
#define PARAM constant uint *p [[buffer(15)]]
#define GLOBAL uint i [[thread_position_in_grid]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]

// Extract, group-normalize and rotate a single projected head. The Qwen text
// coordinates use the same position on all three mRoPE axes.
kernel void normalize_rope(device const B *x, device const B *weight,
                           device const int *positions, device B *out, PARAM,
                           GROUP, LANE) {
  uint d = p[0], heads = p[1], stride = p[2], step = p[3], row = g.y, h = g.x;
  uint base = row * stride + h * step;
  float sq = 0;
  for (uint j = lane; j < d; j += 32) {
    float v = x[base + j];
    sq = fma(v, v, sq);
  }
  float inv = rsqrt(simd_sum(sq) / float(d) + 1e-6f);
  for (uint j = lane; j < d; j += 32) {
    float v = B(float(x[base + j]) * inv * (1.f + float(weight[j])));
    if (j < 64) {
      uint peer = j ^ 32u, frequency = j % 32;
      float u = B(float(x[base + peer]) * inv * (1.f + float(weight[peer])));
      float angle =
          float(positions[row]) * pow(10000000.f, -float(frequency) / 32.f);
      v = v * cos(angle) + (j < 32 ? -u : u) * sin(angle);
    }
    out[(row * heads + h) * d + j] = B(v);
  }
}
kernel void kv_append(device const B *prior, device const B *recent,
                      device B *out, PARAM, GLOBAL) {
  uint past = p[0], rows = p[1], total = past + rows;
  if (i >= 2 * total * 256)
    return;
  uint h = i / (total * 256), row = (i / 256) % total, d = i % 256;
  out[i] = row < past ? prior[(h * past + row) * 256 + d]
                      : recent[((row - past) * 2 + h) * 256 + d];
}
kernel void index_append(device const B *old_keys, device const B *qk,
                         device const int *old_pos, device const int *pos,
                         device B *keys, device int *positions, PARAM, GLOBAL) {
  uint past = p[0], total = past + p[1], row = i / 128, d = i % 128;
  if (row >= total)
    return;
  keys[i] = row < past ? old_keys[i] : qk[(row - past) * 640 + 512 + d];
  if (!d)
    positions[row] = row < past ? old_pos[row] : pos[row - past];
}
kernel void pool_index(device const B *keys, device const int *positions,
                       device B *pooled, device int *position, PARAM, GLOBAL) {
  uint block = i / 128, j = i % 128;
  if (block >= p[0])
    return;
  float v = 0;
  for (uint r = 0; r < 4; r++)
    v += float(keys[(block * 4 + r) * 128 + j]);
  pooled[i] = B(v * .25f);
  if (!j)
    position[block] = positions[4 * block];
}
kernel void index_scores(device B *queries, device B *keys,
                         device float *scores, PARAM, GROUP) {
  using shape = dextents<int, 2>;
  tensor<device B, shape, tensor_inline> lhs(queries, shape(128, p[0])),
      rhs(keys, shape(128, p[1]));
  tensor<device float, shape, tensor_inline> dst(scores, shape(p[1], p[0]));
  constexpr auto spec = matmul2d_descriptor(32, 32, 128, false, true);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto a = lhs.slice(0, g.y * 32);
  auto b = rhs.slice(0, g.x * 32);
  auto c = dst.slice(g.x * 32, g.y * 32);
  op.run(a, b, c);
}
kernel void reduce_scores(device const float *scores, device float *out, PARAM,
                          GLOBAL) {
  uint n = p[1], row = i / n, b = i % n;
  if (row >= p[0])
    return;
  float s = 0;
  for (uint h = 0; h < 4; h++)
    s += max(scores[(row * 4 + h) * n + b], 0.f);
  out[i] = s;
}
// Four radix passes find the exact 512th positive floating-point score.
// Prefix ranks in each 256-block slab preserve increasing key order on ties.
kernel void select_blocks(device const float *scores, device uint *selected,
                          PARAM, GROUP,
                          uint tid [[thread_index_in_threadgroup]], LANE,
                          uint simd [[simdgroup_index_in_threadgroup]]) {
  uint row = g.x, end = p[0] + row + 1, count = end / 4, n = p[1];
  if (count <= 512) {
    for (uint b = tid; b < count; b += 256)
      selected[row * 512 + b] = b;
    return;
  }
  threadgroup atomic_uint hist[256];
  threadgroup uint prefix, mask, rank, above, ties_written, written;
  threadgroup uint sums[8], ties[8];
  if (!tid) {
    prefix = 0;
    mask = 0;
    rank = 512;
    above = 0;
    ties_written = 0;
    written = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(hist + tid, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < count; b += 256) {
      uint v = as_type<uint>(scores[row * n + b]);
      if ((v & mask) == prefix)
        atomic_fetch_add_explicit(hist + ((v >> shift) & 255), 1,
                                  memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
      for (int j = 255; j >= 0; j--) {
        uint k = atomic_load_explicit(hist + j, memory_order_relaxed);
        if (rank <= k) {
          prefix |= uint(j) << shift;
          mask |= 255u << shift;
          break;
        }
        rank -= k;
        above += k;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint base = 0; base < count; base += 256) {
    uint b = base + tid, v = b < count ? as_type<uint>(scores[row * n + b]) : 0;
    uint tie = uint(b < count && v == prefix),
         local = simd_prefix_exclusive_sum(tie), st = simd_sum(tie);
    if (!lane)
      ties[simd] = st;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = ties_written + local;
    for (uint j = 0; j < simd; j++)
      before += ties[j];
    uint take =
        uint(b < count && (v > prefix || (tie && before < 512 - above)));
    local = simd_prefix_exclusive_sum(take);
    st = simd_sum(take);
    if (!lane)
      sums[simd] = st;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = written + local;
    for (uint j = 0; j < simd; j++)
      at += sums[j];
    if (take)
      selected[row * 512 + at] = b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid)
      for (uint j = 0; j < 8; j++) {
        written += sums[j];
        ties_written += ties[j];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
kernel void attention_partial(device const B *q, device const B *k,
                              device const B *v, device const uint *selected,
                              device float *partial, PARAM, GROUP, LANE) {
  uint row = g.y, h = g.x, split = g.z, total = p[0] + p[1],
       end = p[0] + row + 1;
  uint full = end / 4, winners = min(full, 512u), limit = 4 * winners + end % 4;
  float query[8], acc[8] = {};
  for (uint j = 0; j < 8; j++)
    query[j] = float(q[(row * 16 + h) * 256 + 32 * j + lane]) * .0625f;
  float peak = -INFINITY, z = 0;
  for (uint t = split; t < limit; t += 8) {
    uint key = t;
    if (full > 512)
      key = t < winners * 4 ? selected[row * 512 + t / 4] * 4 + t % 4
                            : full * 4 + t % 4;
    uint addr = ((h / 8) * total + key) * 256;
    float dot = 0;
    for (uint j = 0; j < 8; j++)
      dot = fma(query[j], float(k[addr + j * 32 + lane]), dot);
    dot = simd_sum(dot);
    float peak2 = max(peak, dot), a = exp(peak - peak2), b = exp(dot - peak2);
    z = z * a + b;
    for (uint j = 0; j < 8; j++)
      acc[j] = fma(float(v[addr + j * 32 + lane]), b, acc[j] * a);
    peak = peak2;
  }
  uint base = ((row * 16 + h) * 8 + split) * 258;
  for (uint j = 0; j < 8; j++)
    partial[base + j * 32 + lane] = acc[j];
  if (!lane) {
    partial[base + 256] = peak;
    partial[base + 257] = z;
  }
}
kernel void attention_gate(device const float *partial, device const B *qgate,
                           device B *out, PARAM, GLOBAL) {
  if (i >= p[0] * 4096)
    return;
  uint head = i / 256, d = i % 256, base = head * 8 * 258;
  float peak = -INFINITY, z = 0, v = 0;
  for (uint s = 0; s < 8; s++)
    peak = max(peak, partial[base + s * 258 + 256]);
  for (uint s = 0; s < 8; s++) {
    float w = exp(partial[base + s * 258 + 256] - peak);
    z += partial[base + s * 258 + 257] * w;
    v += partial[base + s * 258 + d] * w;
  }
  float gate = qgate[head * 512 + 256 + d];
  out[i] = B(float(B(v / z)) * float(B(1.f / (1.f + exp(-gate)))));
}
