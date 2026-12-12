#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;
typedef bfloat B;
#include "bf16_gate.h"
#include "nvfp4.h"
#define PARAM constant uint *p [[buffer(15)]]
#define GLOBAL uint i [[thread_position_in_grid]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]

// Extract, group-normalize and rotate a single projected head. The Qwen text
// coordinates use the same position on all three mRoPE axes.
kernel void normalize_rope(device const B *x, device const B *weight,
                           device const int *positions, device B *out, PARAM,
                           GROUP, LANE,
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[2];
  uint d = p[0], heads = p[1], stride = p[2], step = p[3], row = g.y + p[4], h = g.x;
  uint base = row * stride + h * step;
  float sq = 0;
  for (uint j = 4 * tid; j < 4 * tid + 4; j++) {
    float v = x[base + j];
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  if (!lane)
    partial[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = precise::rsqrt(
      (partial[0] + (d == 256 ? partial[1] : 0.f)) / float(d) + 1e-6f);
  for (uint j = 4 * tid; j < 4 * tid + 4; j++) {
    float v = B(float(x[base + j]) * inv * (1.f + float(weight[j])));
    if (j < 64) {
      uint peer = j ^ 32u, frequency = j % 32;
      float u = B(float(x[base + peer]) * inv * (1.f + float(weight[peer])));
      // Qwen4 interleaved M-RoPE sections [11,11,10]. For text
      // both offsets are zero and the low 18 bits hold the position.
      uint packed = uint(positions[row]);
      uint offset = frequency % 3 == 1 ? ((packed >> 18) & 127u)
                    : frequency % 3 == 2 ? (packed >> 25) : 0u;
      float angle = float((packed & 0x3ffffu) + offset) *
                    (1.f / precise::pow(10000000.f, float(frequency) / 32.f));
      v = fma(v, fast::cos(angle), (j < 32 ? -u : u) * fast::sin(angle));
    }
    out[(row * heads + h) * d + j] = B(v);
  }
}
// Keep the head stride independent of the visible history. This writes
// only new rows and pairs contiguous source and destination channels.
kernel void attention_append(device const B *k, device const B *v,
                             device const B *qk, device const int *pos,
                             device B *keys, device B *values,
                             device B *index, device int *positions,
                             PARAM, GLOBAL) {
  uint row = i / 512, channel = i % 512;
  if (row >= p[1])
    return;
  uint dest = ((channel / 256) * p[2] + p[0] + row) * 256 + channel % 256;
  keys[dest] = k[i];
  values[dest] = v[i];
  if (channel < 128)
    index[(p[0] + row) * 128 + channel] =
        qk[row * p[3] + p[3] - 128 + channel];
  if (!channel)
    positions[p[0] + row] = pos[row];
}
kernel void pool_index(device const B *keys, device const int *positions,
                       device B *pooled, device int *position, PARAM, GLOBAL) {
  uint block = p[1] + i / 128, j = i % 128;
  if (block >= p[0])
    return;
  float v = 0;
  for (uint r = 0; r < 4; r++)
    v += float(keys[(block * 4 + r) * 128 + j]);
  pooled[block * 128 + j] = B(v * .25f);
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
// index_scores followed by reduce_scores without the FP32 score matrix in
// device memory. A tile holds M / 4 query rows by four heads against N
// blocks; it stays in threadgroup memory and each output sums the four heads'
// positive scores in head order, as reduce_scores does. At the 64K chunk, 32x128
// took 0.55 ms against 1.1 ms for 32x64 and 2.1 ms for 32x32; 64x64,
// 64x128, 32x256 and 16x256 were slower than 32x128.
template <int M, int N>
kernel void index_scores_reduced(device B *queries, device B *keys,
                                 device float *out, PARAM, GROUP,
                                 uint tid [[thread_index_in_threadgroup]]) {
  using shape = dextents<int, 2>;
  threadgroup float tile[M * N];
  tensor<device B, shape, tensor_inline> lhs(queries, shape(128, p[0])),
      rhs(keys, shape(128, p[1]));
  tensor<threadgroup float, shape, tensor_inline> dst(tile, shape(N, M));
  constexpr auto spec = matmul2d_descriptor(M, N, 128, false, true);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto a = lhs.slice(0, g.y * M);
  auto b = rhs.slice(0, g.x * N);
  op.run(a, b, dst);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n = p[1];
  for (uint k = tid; k < M / 4 * N; k += 128) {
    uint r = k / N, c = k % N, row = g.y * (M / 4) + r, block = g.x * N + c;
    if (row >= p[2] || block >= n)
      continue;
    float s = 0;
    for (uint h = 0; h < 4; h++)
      s += max(tile[(r * 4 + h) * N + c], 0.f);
    out[row * n + block] = s;
  }
}
#define SCORES(M, N)                                                           \
  template [[host_name("index_scores_reduced_" #M "x" #N)]] kernel void         \
  index_scores_reduced<M, N>(device B *, device B *, device float *, PARAM,     \
                             GROUP, uint);
SCORES(32, 128)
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
  threadgroup uint prefix, mask, rank, above;
  threadgroup uint sums[8], ties[8];
  if (!tid) {
    prefix = 0;
    mask = 0;
    rank = 512;
    above = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(hist + tid, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scores share few top bytes (sign and exponent), so in the first pass
    // lanes holding the same bin add their count once: one atomic per
    // distinct bin in each SIMD group.
    for (uint base = 0; base < count; base += 256) {
      uint b = base + tid;
      uint v = b < count ? as_type<uint>(scores[row * n + b]) : 0;
      bool pending = b < count && (v & mask) == prefix;
      uint bin = (v >> shift) & 255;
      if (shift < 24) {
        // Later passes spread over more bins: add directly.
        if (pending)
          atomic_fetch_add_explicit(hist + bin, 1, memory_order_relaxed);
        continue;
      }
      while (simd_any(pending)) {
        uint lead = simd_min(pending ? bin : 256u);
        bool mine = pending && bin == lead;
        uint same = simd_sum(uint(mine));
        if (mine && simd_prefix_exclusive_sum(uint(mine)) == 0)
          atomic_fetch_add_explicit(hist + lead, same, memory_order_relaxed);
        pending = pending && !mine;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The bin holding the rank-th largest value: the one whose higher bins
    // count fewer than rank values and which reaches rank with its own.
    uint k = atomic_load_explicit(hist + tid, memory_order_relaxed);
    uint inclusive = simd_prefix_inclusive_sum(k), total = simd_sum(k);
    if (!lane)
      sums[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint higher = total - inclusive, want = rank;
    for (uint j = simd + 1; j < 8; j++)
      higher += sums[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (higher < want && want <= higher + k) {
      prefix |= tid << shift;
      mask |= 255u << shift;
      rank = want - higher;
      above += higher;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Take every score above the threshold and the first 512 - above scores
  // equal to it, in index order. Each thread scans a contiguous slice, so two
  // block-wide prefix sums give the ties before it and its write position.
  uint per = (count + 255) / 256, lo = min(tid * per, count),
       hi = min(lo + per, count), greater = 0, equal = 0;
  for (uint b = lo; b < hi; ++b) {
    uint v = as_type<uint>(scores[row * n + b]);
    greater += uint(v > prefix);
    equal += uint(v == prefix);
  }
  uint local = simd_prefix_exclusive_sum(equal), total = simd_sum(equal);
  if (!lane)
    ties[simd] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint ties_before = local;
  for (uint j = 0; j < simd; j++)
    ties_before += ties[j];
  uint quota = 512 - above;
  uint tie_takes = ties_before >= quota ? 0 : min(equal, quota - ties_before);
  uint takes = greater + tie_takes;
  local = simd_prefix_exclusive_sum(takes);
  total = simd_sum(takes);
  if (!lane)
    sums[simd] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint at = local;
  for (uint j = 0; j < simd; j++)
    at += sums[j];
  for (uint b = lo; b < hi; ++b) {
    uint v = as_type<uint>(scores[row * n + b]);
    bool take = v > prefix;
    if (v == prefix && tie_takes) {
      take = true;
      --tie_takes;
    }
    if (take)
      selected[row * 512 + at++] = b;
  }
}
// select_blocks with 1,024 threads a row: the same four radix passes and
// the same picks, with four times the threads scanning long rows. The
// histogram stays 256 bins, kept by the first eight SIMD groups.
kernel void select_blocks_wide(device const float *scores, device uint *selected,
                          PARAM, GROUP,
                          uint tid [[thread_index_in_threadgroup]], LANE,
                          uint simd [[simdgroup_index_in_threadgroup]]) {
  uint row = g.x, end = p[0] + row + 1, count = end / 4, n = p[1];
  if (count <= 512) {
    for (uint b = tid; b < count; b += 1024)
      selected[row * 512 + b] = b;
    return;
  }
  threadgroup atomic_uint hist[256];
  threadgroup uint prefix, mask, rank, above, done;
  threadgroup uint sums[32], ties[32];
  if (!tid) {
    prefix = 0;
    mask = 0;
    rank = 512;
    above = 0;
    done = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (done)
      break;
    if (tid < 256)
      atomic_store_explicit(hist + tid, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scores share few top bytes (sign and exponent), so in the first pass
    // lanes holding the same bin add their count once: one atomic per
    // distinct bin in each SIMD group.
    for (uint base = 0; base < count; base += 1024) {
      uint b = base + tid;
      uint v = b < count ? as_type<uint>(scores[row * n + b]) : 0;
      bool pending = b < count && (v & mask) == prefix;
      uint bin = (v >> shift) & 255;
      if (shift < 24) {
        // Later passes spread over more bins: add directly.
        if (pending)
          atomic_fetch_add_explicit(hist + bin, 1, memory_order_relaxed);
        continue;
      }
      while (simd_any(pending)) {
        uint lead = simd_min(pending ? bin : 256u);
        bool mine = pending && bin == lead;
        uint same = simd_sum(uint(mine));
        if (mine && simd_prefix_exclusive_sum(uint(mine)) == 0)
          atomic_fetch_add_explicit(hist + lead, same, memory_order_relaxed);
        pending = pending && !mine;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The bin holding the rank-th largest value: the one whose higher bins
    // count fewer than rank values and which reaches rank with its own.
    uint k = tid < 256 ? atomic_load_explicit(hist + tid, memory_order_relaxed) : 0;
    uint inclusive = simd_prefix_inclusive_sum(k), total = simd_sum(k);
    if (!lane && simd < 8)
      sums[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint higher = total - inclusive, want = rank;
    for (uint j = simd + 1; j < 8; j++)
      higher += sums[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256 && higher < want && want <= higher + k) {
      prefix |= tid << shift;
      mask |= 255u << shift;
      rank = want - higher;
      above += higher;
      if (k == want - higher)
        done = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Take every score above the threshold and the first 512 - above scores
  // equal to it, in index order. Each thread scans a contiguous slice, so two
  // block-wide prefix sums give the ties before it and its write position.
  uint per = (count + 1023) / 1024, lo = min(tid * per, count),
       hi = min(lo + per, count), greater = 0, equal = 0;
  for (uint b = lo; b < hi; ++b) {
    uint v = as_type<uint>(scores[row * n + b]);
    greater += uint(v > prefix);
    equal += uint(v == prefix);
  }
  uint local = simd_prefix_exclusive_sum(equal), total = simd_sum(equal);
  if (!lane)
    ties[simd] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint ties_before = local;
  for (uint j = 0; j < simd; j++)
    ties_before += ties[j];
  uint quota = 512 - above;
  uint tie_takes = ties_before >= quota ? 0 : min(equal, quota - ties_before);
  uint takes = greater + tie_takes;
  local = simd_prefix_exclusive_sum(takes);
  total = simd_sum(takes);
  if (!lane)
    sums[simd] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint at = local;
  for (uint j = 0; j < simd; j++)
    at += sums[j];
  for (uint b = lo; b < hi; ++b) {
    uint v = as_type<uint>(scores[row * n + b]);
    bool take = v > prefix;
    if (v == prefix && tie_takes) {
      take = true;
      --tie_takes;
    }
    if (take)
      selected[row * 512 + at++] = b;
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
    uint addr = ((h / 8) * (p[2] ? p[2] : total) + key) * 256;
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
  uint head = i / 256, d = i % 256, base = head * p[1] * 258;
  float peak = -INFINITY, z = 0, v = 0;
  for (uint s = 0; s < p[1]; s++)
    peak = max(peak, partial[base + s * 258 + 256]);
  for (uint s = 0; s < p[1]; s++) {
    float w = exp(partial[base + s * 258 + 256] - peak);
    z += partial[base + s * 258 + 257] * w;
    v += partial[base + s * 258 + d] * w;
  }
  B gate = qgate[head * 512 + 256 + d];
  out[i] = B(float(B(p[1] == 1 ? v * (1.f / z) : v / z)) *
             float(gate_probability(gate)));
}

// Pack four queries from the same KV head for a 32-row tensor tile.
kernel void pack_queries(device const B *q, device B *packed, PARAM, GLOBAL) {
  uint tile = i / (32 * 256), local = i % (32 * 256),
       row = tile / 2 * 4 + local / (8 * 256);
  if (tile >= 2 * ((p[0] + 3) / 4))
    return;
  packed[i] =
      row < p[0] ? q[(row * 2 + tile % 2) * 8 * 256 + local % (8 * 256)] : B(0);
}

// Adjacent causal queries share contiguous 32-token tiles. Most tiles
// bind the original cache; only the last unaligned cache tile needs padding.
kernel void attention_dense_tile(device B *packed, device B *keys,
                                 device B *values, device float *partial, PARAM,
                                 GROUP, LANE,
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  uint total = p[0] + p[1], row0 = g.y * 4, kv = g.x;
  uint limit = min(total, p[0] + row0 + 4);
  threadgroup B bank[32 * 256];
  threadgroup float probability[32 * 32];
  threadgroup float logits[32 * 32], other[32 * 32], maxima[32], sums[32],
      scale[32];

  using shape = dextents<int, 2>;
  tensor<device B, shape, tensor_inline> query(
      packed + (g.y * 2 + kv) * 32 * 256, shape(256, 32));
  tensor<device B, shape, tensor_inline> key_cache(keys + kv * total * 256,
                                                   shape(256, total)),
      value_cache(values + kv * total * 256, shape(256, total));
  tensor<threadgroup B, shape, tensor_inline> key_bank(bank, shape(256, 32)),
      value_bank(bank, shape(256, 32));
  tensor<threadgroup float, shape, tensor_inline> probs(probability,
                                                        shape(32, 32));
  tensor<threadgroup float, shape, tensor_inline> dots(logits, shape(32, 32)),
      second(other, shape(32, 32));
  constexpr auto qspec = matmul2d_descriptor(32, 32, 128, false, true);
  constexpr auto vspec =
      matmul2d_descriptor(32, 256, 32, false, false, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qspec, execution_simdgroups<4>> qk;
  matmul2d<vspec, execution_simdgroups<4>> pv;
  auto acc =
      pv.get_destination_cooperative_tensor<decltype(probs),
                                            decltype(value_bank), float>();
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); i++)
    if (acc.is_valid_element(i))
      acc[i] = 0;
  if (tid < 32) {
    maxima[tid] = -INFINITY;
    sums[tid] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint first = 0; first < limit; first += 32) {
    bool full = first + 32 <= total;
    if (full) {
      auto slice = key_cache.slice(0, first);
      auto q0 = query.slice(0, 0), q1 = query.slice(128, 0);
      auto k1 = key_cache.slice(128, first);
      qk.run(q0, slice, dots);
      qk.run(q1, k1, second);
    } else {
      for (uint i = tid; i < 32 * 64; i += 128) {
        uint t = first + i / 64;
        ((threadgroup bfloat4 *)bank)[i] =
            t < total
                ? *(device const bfloat4 *)(keys + (kv * total + t) * 256 +
                                            4 * (i % 64))
                : bfloat4(0);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto q0 = query.slice(0, 0), q1 = query.slice(128, 0);
      auto k0 = key_bank.slice(0, 0), k1 = key_bank.slice(128, 0);
      qk.run(q0, k0, dots);
      qk.run(q1, k1, second);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = sg; h < 32; h += 4) {
      bool valid = first + lane < limit && first + lane <= p[0] + row0 + h / 8;
      float score = valid ? (logits[h * 32 + lane] + other[h * 32 + lane]) *
                                (1.44269504089f / 16.f)
                          : -INFINITY;
      float peak = max(maxima[h], simd_max(score));
      float prev = isinf(peak) ? 1.f : fast::exp2(maxima[h] - peak),
            w = valid ? fast::exp2(score - peak) : 0.f;
      probability[h * 32 + lane] = w;
      float sub = w;
      for (ushort step = 1; step < 16; step *= 2)
        sub += simd_shuffle_xor(sub, step);
      float right = simd_shuffle(sub, 16);
      if (!lane) {
        sums[h] = (sums[h] * prev + sub) + right;
        maxima[h] = peak;
        scale[h] = prev;
      }
    }
    if (!full)
      for (uint i = tid; i < 32 * 64; i += 128) {
        uint t = first + i / 64;
        ((threadgroup bfloat4 *)bank)[i] =
            t < total
                ? *(device const bfloat4 *)(values + (kv * total + t) * 256 +
                                            4 * (i % 64))
                : bfloat4(0);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint j = 0; j < acc.get_capacity(); j++)
      if (acc.is_valid_element(j))
        acc[j] *= scale[acc.get_multidimensional_index(j)[1]];
    if (full) {
      auto slice = value_cache.slice(0, first);
      pv.run(probs, slice, acc);

    } else {
      pv.run(probs, value_bank, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma clang loop unroll(full)
  for (uint j = 0; j < acc.get_capacity(); j++)
    if (acc.is_valid_element(j)) {
      auto pos = acc.get_multidimensional_index(j);
      uint head = pos[1], d = pos[0], row = row0 + head / 8;
      if (row < p[1]) {
        uint base = ((row * 2 + kv) * 8 + head % 8) * 258;
        partial[base + d] = acc[j];
        if (!d) {
          partial[base + 256] = maxima[head];
          partial[base + 257] = sums[head];
        }
      }
    }
}
// Coordinates of one lane's four adjacent values in a Metal 16x16 fragment.
inline uint fragment_row(uint lane) { return (lane / 16) * 4 + (lane / 2) % 4; }
inline uint fragment_column(uint lane) {
  return 4 * ((lane % 2) + 2 * ((lane / 8) % 2));
}

// LOAD 0 gathers keys and values where they are used. LOAD 1 also reads the
// next tile's token indices and all of a tile's key fragments before the dot
// products. LOAD 2 also reads the tile's value fragments before the softmax.
// The arithmetic is the same in every variant.
template <int LOAD>
kernel void attention_selected(device const B *query, device const B *keys,
                               device const B *values,
                               device const uint *selected,
                               device float *partial, PARAM, GROUP, LANE,
                               uint half_dim
                               [[simdgroup_index_in_threadgroup]]) {
  // Two SIMD groups share the dot product and each writes 128 output channels.
  // Eight heads share the gathered keys. A lane supplies four keys in each
  // sixteen-key fragment. Keep the key and value fragments in registers.
  constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
  constexpr auto qt = matmul2d_descriptor(16, 32, 32, false, true, true, mode);
  constexpr auto vt = matmul2d_descriptor(16, 32, 32, false, false, true, mode);
  matmul2d<qt, execution_simdgroup> dots;
  matmul2d<vt, execution_simdgroup> weighted;
  auto q = dots.get_left_input_cooperative_tensor<B, B, float>();
  auto k = dots.get_right_input_cooperative_tensor<B, B, float>();
  auto w = weighted.get_left_input_cooperative_tensor<half, B, float>();
  auto v = weighted.get_right_input_cooperative_tensor<half, B, float>();
  auto score = dots.get_destination_cooperative_tensor<decltype(q), decltype(k),
                                                       float>();
  using Acc = decltype(weighted.get_destination_cooperative_tensor<
                       decltype(w), decltype(v), float>());
  Acc c0, c1, c2, c3;
  uint head = fragment_row(lane), col = fragment_column(lane), row = g.y,
       kv = g.x;
  uint end = p[0] + row + 1, complete = end / 4, kept = min(complete, 512u),
       total = p[0] + p[1];
  uint stride = p[2] ? p[2] : total;
  uint visible = 4 * kept + end % 4;
  device const B *qbase =
      query + ((row * 2 + kv) * 8 + head) * 256 + half_dim * 128 + 2 * col;
  device const B *kbase = keys + kv * stride * 256 + half_dim * 128 + 2 * col;
  device const B *vbase = values + kv * stride * 256 + half_dim * 128 + 2 * col;
  threadgroup float exchange[2][32][8];
  float largest = -INFINITY, denom = 0;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; i++) {
    c0[i] = 0;
    c1[i] = 0;
    c2[i] = 0;
    c3[i] = 0;
  }
  auto tokens = [&](uint first, thread uint *token) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++) {
      uint ordinal = first + i * 8 + head, b = ordinal / 4;
      token[i] = b < kept ? 4 * selected[row * 512 + b] + ordinal % 4
                          : min(end - 1, 4 * complete + ordinal % 4);
    }
  };
  uint token[4];
  if (LOAD)
    tokens(0, token);
  for (uint first = 0; first < visible; first += 32) {
    if (!LOAD)
      tokens(first, token);
    vec<B, 8> kd[4][4], vd[2][4][2];
    if (LOAD) {
#pragma clang loop unroll(full)
      for (uint d = 0; d < 4; d++)
        for (uint r = 0; r < 4; r++)
          kd[d][r] = *(device const vec<B, 8> *)(kbase + token[r] * 256 + d * 32);
    }
    if (LOAD > 1) {
#pragma clang loop unroll(full)
      for (uint block = 0; block < 2; block++)
        for (uint t = 0; t < 4; t++)
          for (uint r = 0; r < 2; r++)
            vd[block][t][r] = *(device const vec<B, 8> *)(
                vbase + token[2 * block + r] * 256 + t * 32);
    }
    uint upcoming[4];
    if (LOAD)
      tokens(first + 32, upcoming);
    for (uint i = 0; i < 16; i++)
      score[i] = 0;
#pragma clang loop unroll(full)
    for (uint d = 0; d < 128; d += 32) {
      auto a = *(device const vec<B, 8> *)(qbase + d);
      for (uint j = 0; j < 16; j++)
        q[j] = j % 8 < 4 ? a[(j / 8) * 4 + j % 4] : B(0);
#pragma clang loop unroll(full)
      for (uint r = 0; r < 4; r++) {
        auto b = LOAD ? kd[d / 32][r]
                      : *(device const vec<B, 8> *)(kbase + token[r] * 256 + d);
        for (uint j = 0; j < 8; j++)
          k[(j / 4) * 16 + r * 4 + j % 4] = b[j];
      }
      dots.run(q, k, score);
    }
    float prob[8], tile_peak = -INFINITY;
    for (uint j = 0; j < 8; j++)
      exchange[half_dim][lane][j] = score[(j / 4) * 8 + j % 4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 8; j++) {
      float logit =
          (score[(j / 4) * 8 + j % 4] + exchange[1 - half_dim][lane][j]) *
          (1.44269504089f / 16.f);
      prob[j] =
          first + (j / 4) * 16 + col + j % 4 < visible ? logit : -INFINITY;
      tile_peak = max(tile_peak, prob[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tile_peak = max(tile_peak, simd_shuffle_xor(tile_peak, 1));
    tile_peak = max(tile_peak, simd_shuffle_xor(tile_peak, 8));
    float next = max(largest, tile_peak), adjust = fast::exp2(largest - next),
          mass = 0;
    for (uint j = 0; j < 8; j++) {
      prob[j] = fast::exp2(prob[j] - next);
      mass += prob[j];
    }
    mass += simd_shuffle_xor(mass, 1);
    mass += simd_shuffle_xor(mass, 8);
    denom = fma(denom, adjust, mass);
    largest = next;
    if (simd_any(adjust != 1.f)) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < 16; j++) {
        c0[j] *= adjust;
        c1[j] *= adjust;
        c2[j] *= adjust;
        c3[j] *= adjust;
      }
    }
#pragma clang loop unroll(full)
    for (uint block = 0; block < 2; block++) {
      for (uint j = 0; j < 4; j++) {
        float value = prob[block * 4 + j];
        w[j] = half(value);
        w[8 + j] = half(value - float(w[j]));
        w[4 + j] = w[12 + j] = half(0);
      }
#pragma clang loop unroll(full)
      for (uint t = 0; t < 4; t++) {
        for (uint r = 0; r < 2; r++) {
          auto data =
              LOAD > 1 ? vd[block][t][r]
                       : *(device const vec<B, 8> *)(vbase +
                                                     token[2 * block + r] * 256 +
                                                     t * 32);
          for (uint j = 0; j < 8; j++) {
            uint pos = (j / 4) * 8 + r * 4 + j % 4;
            v[pos] = v[16 + pos] = data[j];
          }
        }
        if (t == 0)
          weighted.run(w, v, c0);
        else if (t == 1)
          weighted.run(w, v, c1);
        else if (t == 2)
          weighted.run(w, v, c2);
        else
          weighted.run(w, v, c3);
      }
    }
    if (LOAD)
      for (uint i = 0; i < 4; i++)
        token[i] = upcoming[i];
  }
  uint base = ((row * 2 + kv) * 8 + head) * 258;
  for (uint j = 0; j < 8; j++) {
    uint slot = (j / 4) * 8 + j % 4;
    uint out = base + half_dim * 128 + 2 * col + j;
    partial[out] = c0[slot];
    partial[out + 32] = c1[slot];
    partial[out + 64] = c2[slot];
    partial[out + 96] = c3[slot];
  }
  if (!half_dim && !col) {
    partial[base + 256] = 0;
    partial[base + 257] = denom;
  }
}
#define SELECTED(LOAD, NAME)                                                   \
  template [[host_name(NAME)]] kernel void attention_selected<LOAD>(            \
      device const B *, device const B *, device const B *, device const uint *, \
      device float *, PARAM, GROUP, LANE, uint);
SELECTED(0, "attention_selected")
SELECTED(1, "attention_selected_prefetch")
SELECTED(2, "attention_selected_prefetch_values")

// Fast prefill sparse attention:
// 1. Hoists Q loads out of the 64-iteration `first` loop into registers.
// 2. Uses double-buffered `exchange` (1 TG barrier per 32-key tile, not 2).
// 3. Packs all 32 FP16 softmax probabilities into ONE 16x32x32 NAX P*V step
//    per 32-channel output block (4 matmuls/tile instead of 8, no V dup).
// 4. Fuses normalization (/ denom) and SiLU output gate directly into BF16
//    output, eliminating the 34 MiB FP32 partial buffer, 338 MiB/chunk DRAM
//    traffic, and 10 attention_gate dispatches/barriers.
// Grid: (rows, 2, 1), width 64 (2 simdgroups, 128 output channels each).
kernel void attention_selected_fast(device const B *query,
                                    device const B *keys,
                                    device const B *values,
                                    device const uint *selected,
                                    device const B *qgate,
                                    device B *out, PARAM, GROUP, LANE,
                                    uint half_dim
                                    [[simdgroup_index_in_threadgroup]]) {
  constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
  constexpr auto qt = matmul2d_descriptor(16, 32, 32, false, true, true, mode);
  constexpr auto vt = matmul2d_descriptor(16, 32, 32, false, false, true, mode);
  matmul2d<qt, execution_simdgroup> dots;
  matmul2d<vt, execution_simdgroup> weighted;
  auto q = dots.get_left_input_cooperative_tensor<B, B, float>();
  auto k = dots.get_right_input_cooperative_tensor<B, B, float>();
  auto w = weighted.get_left_input_cooperative_tensor<half, B, float>();
  auto v = weighted.get_right_input_cooperative_tensor<half, B, float>();
  auto score =
      dots.get_destination_cooperative_tensor<decltype(q), decltype(k), float>();
  using Acc = decltype(weighted.get_destination_cooperative_tensor<
                       decltype(w), decltype(v), float>());
  Acc c0, c1, c2, c3;
  uint head = fragment_row(lane), col = fragment_column(lane), row = g.x,
       kv = g.y;
  uint end = p[0] + row + 1, complete = end / 4, kept = min(complete, 512u),
       total = p[0] + p[1];
  uint stride = p[2] ? p[2] : total;
  uint visible = 4 * kept + end % 4;
  device const B *qbase =
      query + ((row * 2 + kv) * 8 + head) * 256 + half_dim * 128 + 2 * col;
  device const B *kbase = keys + kv * stride * 256 + half_dim * 128 + 2 * col;
  device const B *vbase = values + kv * stride * 256 + half_dim * 128 + 2 * col;

  // Hoist Q out of the `first` loop (4 x vec<B, 8> = 16 regs, read once).
  vec<B, 8> qreg[4];
#pragma clang loop unroll(full)
  for (uint d = 0; d < 4; d++)
    qreg[d] = *(device const vec<B, 8> *)(qbase + d * 32);

  threadgroup float exchange[2][2][32][8];
  float largest = -INFINITY, denom = 0;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; i++) {
    c0[i] = 0;
    c1[i] = 0;
    c2[i] = 0;
    c3[i] = 0;
  }

  uint step = 0;
  for (uint first = 0; first < visible; first += 32, ++step) {
    uint token[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++) {
      uint ordinal = first + i * 8 + head, b = ordinal / 4;
      token[i] = b < kept ? 4 * selected[row * 512 + b] + ordinal % 4
                          : min(end - 1, 4 * complete + ordinal % 4);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i++)
      score[i] = 0;
#pragma clang loop unroll(full)
    for (uint d = 0; d < 4; d++) {
      vec<B, 8> a = qreg[d];
#pragma clang loop unroll(full)
      for (uint j = 0; j < 16; j++)
        q[j] = j % 8 < 4 ? a[(j / 8) * 4 + j % 4] : B(0);
#pragma clang loop unroll(full)
      for (uint r = 0; r < 4; r++) {
        auto b = *(device const vec<B, 8> *)(kbase + token[r] * 256 + d * 32);
#pragma clang loop unroll(full)
        for (uint j = 0; j < 8; j++)
          k[(j / 4) * 16 + r * 4 + j % 4] = b[j];
      }
      dots.run(q, k, score);
    }
    uint buf = step & 1;
    float prob[8], tile_peak = -INFINITY;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++)
      exchange[buf][half_dim][lane][j] = score[(j / 4) * 8 + j % 4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) {
      float logit =
          (score[(j / 4) * 8 + j % 4] + exchange[buf][1 - half_dim][lane][j]) *
          (1.44269504089f / 16.f);
      prob[j] =
          first + (j / 4) * 16 + col + j % 4 < visible ? logit : -INFINITY;
      tile_peak = max(tile_peak, prob[j]);
    }
    tile_peak = max(tile_peak, simd_shuffle_xor(tile_peak, 1));
    tile_peak = max(tile_peak, simd_shuffle_xor(tile_peak, 8));
    float next = max(largest, tile_peak), adjust = fast::exp2(largest - next),
          mass = 0;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8; j++) {
      prob[j] = fast::exp2(prob[j] - next);
      mass += prob[j];
    }
    mass += simd_shuffle_xor(mass, 1);
    mass += simd_shuffle_xor(mass, 8);
    denom = fma(denom, adjust, mass);
    largest = next;
    if (simd_any(adjust != 1.f)) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < 16; j++) {
        c0[j] *= adjust;
        c1[j] *= adjust;
        c2[j] *= adjust;
        c3[j] *= adjust;
      }
    }
    // Single-pass 32-key P*V: K=0..15 holds keys 0..15 (prob[0..3]),
    // K=16..31 holds keys 16..31 (prob[4..7]). Halves NAX P*V matmuls!
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; j++) {
      w[j] = half(prob[j]);
      w[8 + j] = half(prob[4 + j]);
      w[4 + j] = w[12 + j] = half(0);
    }
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4; t++) {
#pragma clang loop unroll(full)
      for (uint r = 0; r < 2; r++) {
        auto d0 = *(device const vec<B, 8> *)(vbase + token[r] * 256 + t * 32);
        auto d1 = *(device const vec<B, 8> *)(vbase + token[2 + r] * 256 + t * 32);
#pragma clang loop unroll(full)
        for (uint j = 0; j < 8; j++) {
          uint pos = (j / 4) * 8 + r * 4 + j % 4;
          v[pos] = d0[j];
          v[16 + pos] = d1[j];
        }
      }
      if (t == 0)
        weighted.run(w, v, c0);
      else if (t == 1)
        weighted.run(w, v, c1);
      else if (t == 2)
        weighted.run(w, v, c2);
      else
        weighted.run(w, v, c3);
    }
  }
  float inv_denom = 1.f / denom;
  uint head_idx = (row * 2 + kv) * 8 + head;
  uint gbase = head_idx * 512 + 256 + half_dim * 128 + 2 * col;
  uint obase = head_idx * 256 + half_dim * 128 + 2 * col;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8; j++) {
    uint slot = (j / 4) * 8 + j % 4;
    out[obase + j] =
        B(c0[slot] * inv_denom) * gate_probability(qgate[gbase + j]);
    out[obase + 32 + j] =
        B(c1[slot] * inv_denom) * gate_probability(qgate[gbase + 32 + j]);
    out[obase + 64 + j] =
        B(c2[slot] * inv_denom) * gate_probability(qgate[gbase + 64 + j]);
    out[obase + 96 + j] =
        B(c3[slot] * inv_denom) * gate_probability(qgate[gbase + 96 + j]);
  }
}

// The short masked attention path uses the original token position to assign
// partitions. Compacting the winning keys first changes BF16 rounding.
kernel void attention_mask_blocks(device const uint *selected, device uchar *mask,
                                  PARAM, GLOBAL) {
  uint width = p[0], block = i % width, row = i / width;
  if (row >= p[1]) return;
  uint count = min((p[2] + row + 1) / 4, 512u);
  uint lo = 0, hi = count;
  while (lo < hi) {
    uint mid = (lo + hi) / 2;
    if (selected[row * 512 + mid] < block) lo = mid + 1;
    else hi = mid;
  }
  mask[i] = lo < count && selected[row * 512 + lo] == block;
}

kernel void attention_masked_partition(device const B *q, device const B *k,
    device const B *v, device const uchar *mask, device float *partial,
    PARAM, GROUP, LANE) {
  uint row = g.y, h = g.x, split = g.z, stride = p[2], parts = p[3];
  uint end = p[0] + row + 1, width = (p[0] + p[1] + 3) / 4;
  uint head = row * 16 + h, column = 8 * lane;
  float query[8], numerator[8] = {};
  for (uint j = 0; j < 8; ++j)
    query[j] = float(q[head * 256 + column + j]) * .0625f;
  float peak = -FLT_MAX, sum = 0;
  for (uint pos = split; pos < end; pos += parts) {
    if (!p[4] && pos / 4 < end / 4 && !mask[row * width + pos / 4]) continue;
    uint addr = ((h / 8) * stride + pos) * 256 + column;
    float score = 0;
    for (uint j = 0; j < 8; ++j) score = fma(query[j], float(k[addr + j]), score);
    score = simd_sum(score);
    float updated = max(peak, score);
    float old_weight = fast::exp(peak - updated), new_weight = fast::exp(score - updated);
    sum = fma(sum, old_weight, new_weight);
    // MLX rounds the new term, then fuses rescaling the previous numerator.
    for (uint j = 0; j < 8; ++j)
      numerator[j] = fma(numerator[j], old_weight, new_weight * float(v[addr + j]));
    peak = updated;
  }
  uint base = (head * parts + split) * 258;
  for (uint j = 0; j < 8; ++j) partial[base + column + j] = float(B(numerator[j]));
  if (!lane) {
    partial[base + 256] = peak;
    partial[base + 257] = sum;
  }
}

// attention_masked_partition over the selected blocks only: split s takes
// every parts-th of the (at most 2,051) selected keys, so the work and the
// partial sums stay the same however long the context grows, where the
// masked plan visits every position and keeps up to 1,024 partitions.
kernel void attention_picked_partition(device const B *q, device const B *k,
    device const B *v, device const uint *selected, device float *partial,
    PARAM, GROUP, LANE) {
  uint row = g.y, h = g.x, split = g.z, stride = p[2], parts = p[3];
  uint end = p[0] + row + 1, full = end / 4, winners = min(full, 512u);
  uint limit = 4 * winners + end % 4;
  uint head = row * 16 + h, column = 8 * lane;
  float query[8], numerator[8] = {};
  for (uint j = 0; j < 8; ++j)
    query[j] = float(q[head * 256 + column + j]) * .0625f;
  float peak = -FLT_MAX, sum = 0;
  for (uint t = split; t < limit; t += parts) {
    uint pos = t;
    if (full > 512)
      pos = t < winners * 4 ? selected[row * 512 + t / 4] * 4 + t % 4
                            : full * 4 + t % 4;
    uint addr = ((h / 8) * stride + pos) * 256 + column;
    float score = 0;
    for (uint j = 0; j < 8; ++j) score = fma(query[j], float(k[addr + j]), score);
    score = simd_sum(score);
    float updated = max(peak, score);
    float old_weight = fast::exp(peak - updated), new_weight = fast::exp(score - updated);
    sum = fma(sum, old_weight, new_weight);
    for (uint j = 0; j < 8; ++j)
      numerator[j] = fma(numerator[j], old_weight, new_weight * float(v[addr + j]));
    peak = updated;
  }
  uint base = (head * parts + split) * 258;
  // Unlike MLX's masked plan, the partial numerators stay in FP32.
  for (uint j = 0; j < 8; ++j) partial[base + column + j] = numerator[j];
  if (!lane) {
    partial[base + 256] = peak;
    partial[base + 257] = sum;
  }
}

// GQA-sharing variant of attention_picked_partition: one threadgroup (4 SIMD
// groups = 128 threads) handles all 8 query heads belonging to one KV head
// (2 query heads per SIMD group), reading K and V once as bfloat4 per step
// instead of 8 separate scalar loads across 8 threadgroups.
// Grid: (2, rows, parts), width 128.
kernel void attention_picked_gqa(device const B *q, device const B *k,
    device const B *v, device const uint *selected, device float *partial,
    PARAM, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]]) {
  uint kv = g.x, row = g.y, split = g.z, stride = p[2], parts = p[3];
  uint end = p[0] + row + 1, full = end / 4, winners = min(full, 512u);
  uint limit = 4 * winners + end % 4;
  uint column = 8 * lane;
  uint h0 = row * 16 + kv * 8 + sg * 2;
  uint h1 = h0 + 1;
  float4 q0a = float4(*(device const bfloat4 *)(q + h0 * 256 + column)) * .0625f;
  float4 q0b = float4(*(device const bfloat4 *)(q + h0 * 256 + column + 4)) * .0625f;
  float4 q1a = float4(*(device const bfloat4 *)(q + h1 * 256 + column)) * .0625f;
  float4 q1b = float4(*(device const bfloat4 *)(q + h1 * 256 + column + 4)) * .0625f;
  float4 num0a = 0, num0b = 0, num1a = 0, num1b = 0;
  float peak0 = -FLT_MAX, sum0 = 0;
  float peak1 = -FLT_MAX, sum1 = 0;
  for (uint t = split; t < limit; t += parts) {
    uint pos = t;
    if (full > 512)
      pos = t < winners * 4 ? selected[row * 512 + t / 4] * 4 + t % 4
                            : full * 4 + t % 4;
    uint addr = (kv * stride + pos) * 256 + column;
    float4 ka = float4(*(device const bfloat4 *)(k + addr));
    float4 kb = float4(*(device const bfloat4 *)(k + addr + 4));
    float4 va = float4(*(device const bfloat4 *)(v + addr));
    float4 vb = float4(*(device const bfloat4 *)(v + addr + 4));

    float s0 = fma(q0a.x, ka.x, 0.f);
    s0 = fma(q0a.y, ka.y, s0); s0 = fma(q0a.z, ka.z, s0); s0 = fma(q0a.w, ka.w, s0);
    s0 = fma(q0b.x, kb.x, s0); s0 = fma(q0b.y, kb.y, s0); s0 = fma(q0b.z, kb.z, s0); s0 = fma(q0b.w, kb.w, s0);
    s0 = simd_sum(s0);

    float s1 = fma(q1a.x, ka.x, 0.f);
    s1 = fma(q1a.y, ka.y, s1); s1 = fma(q1a.z, ka.z, s1); s1 = fma(q1a.w, ka.w, s1);
    s1 = fma(q1b.x, kb.x, s1); s1 = fma(q1b.y, kb.y, s1); s1 = fma(q1b.z, kb.z, s1); s1 = fma(q1b.w, kb.w, s1);
    s1 = simd_sum(s1);

    float up0 = max(peak0, s0);
    float ow0 = fast::exp(peak0 - up0), nw0 = fast::exp(s0 - up0);
    sum0 = fma(sum0, ow0, nw0);
    num0a = fma(num0a, float4(ow0), nw0 * va);
    num0b = fma(num0b, float4(ow0), nw0 * vb);
    peak0 = up0;

    float up1 = max(peak1, s1);
    float ow1 = fast::exp(peak1 - up1), nw1 = fast::exp(s1 - up1);
    sum1 = fma(sum1, ow1, nw1);
    num1a = fma(num1a, float4(ow1), nw1 * va);
    num1b = fma(num1b, float4(ow1), nw1 * vb);
    peak1 = up1;
  }
  uint base0 = (h0 * parts + split) * 258;
  partial[base0 + column + 0] = num0a.x; partial[base0 + column + 1] = num0a.y;
  partial[base0 + column + 2] = num0a.z; partial[base0 + column + 3] = num0a.w;
  partial[base0 + column + 4] = num0b.x; partial[base0 + column + 5] = num0b.y;
  partial[base0 + column + 6] = num0b.z; partial[base0 + column + 7] = num0b.w;
  if (!lane) {
    partial[base0 + 256] = peak0;
    partial[base0 + 257] = sum0;
  }
  uint base1 = (h1 * parts + split) * 258;
  partial[base1 + column + 0] = num1a.x; partial[base1 + column + 1] = num1a.y;
  partial[base1 + column + 2] = num1a.z; partial[base1 + column + 3] = num1a.w;
  partial[base1 + column + 4] = num1b.x; partial[base1 + column + 5] = num1b.y;
  partial[base1 + column + 6] = num1b.z; partial[base1 + column + 7] = num1b.w;
  if (!lane) {
    partial[base1 + 256] = peak1;
    partial[base1 + 257] = sum1;
  }
}

kernel void attention_masked_gate(device const float *partial, device const B *query,
    device B *out, PARAM, GROUP, LANE) {
  uint column = g.x, head = g.y, parts = p[0];
  uint base = head * parts * 258;
  float peak = -FLT_MAX;
  for (uint s = lane; s < parts; s += 32)
    peak = max(peak, partial[base + s * 258 + 256]);
  peak = simd_max(peak);
  float sum = 0, value = 0;
  for (uint s = lane; s < parts; s += 32) {
    uint at = base + s * 258;
    float w = fast::exp(partial[at + 256] - peak);
    sum = fma(w, partial[at + 257], sum);
    value = fma(w, partial[at + column], value);
  }
  value = simd_sum(value);
  sum = simd_sum(sum);
  if (!lane)
    out[head * 256 + column] = B(value / sum) * gate_probability(query[head * 512 + 256 + column]);
}

// Short dense attention uses MLX's one-pass vector layout. A SIMD group
// visits every 32nd key and each lane holds eight consecutive head channels.
kernel void attention_dense_vector(device const B *q, device const B *k,
                                  device const B *v, device const B *qgate,
                                  device B *out, PARAM, GROUP, LANE,
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float peaks[32], sums[32], transpose[32 * 32];
  uint head = g.y * 16 + g.x, column = lane * 8, end = p[0] + g.y + 1;
  float query[8], numerator[8] = {};
  for (uint j = 0; j < 8; ++j)
    query[j] = float(q[head * 256 + column + j]) * 0.0625f;
  float peak = -FLT_MAX, sum = 0;
  for (uint pos = sg; pos < end; pos += 32) {
    uint start = ((g.x / 8) * p[1] + pos) * 256 + column;
    float score = 0;
    for (uint j = 0; j < 8; ++j)
      score = fma(query[j], float(k[start + j]), score);
    score = simd_sum(score);
    float next = max(peak, score);
    float a = fast::exp(peak - next), b = fast::exp(score - next);
    sum = fma(sum, a, b);
    for (uint j = 0; j < 8; ++j)
      numerator[j] = fma(numerator[j], a, b * float(v[start + j]));
    peak = next;
  }
  if (!lane) {
    peaks[sg] = peak;
    sums[sg] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float factor = fast::exp(peaks[lane] - simd_max(peaks[lane]));
  float denominator = simd_sum(sums[lane] * factor);
  for (uint j = 0; j < 8; ++j) {
    transpose[lane * 32 + sg] = numerator[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value = simd_sum(transpose[sg * 32 + lane] * factor) / denominator;
    if (!lane) {
      uint d = sg * 8 + j;
      out[head * 256 + d] = B(value) * gate_probability(qgate[head * 512 + 256 + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
// Match BF16 score and probability rounding for short-context attention.
// MLX scores these rows with its wide GEMV: each of k_lanes lanes adds the
// four-element dots it owns in each 4 * k_lanes-wide chunk, then halving
// shuffles reduce the lanes. It uses 16 lanes from six rows above 64 keys.
kernel void attention_bf16_probs(device const B *q, device const B *k,
                                 device B *probs, PARAM, GROUP, LANE,
                                 uint3 groups [[threadgroups_per_grid]]) {
  threadgroup float scores[128];
  uint head = g.y * 16 + g.x, end = p[0] + g.y + 1;
  uint k_lanes = groups.y >= 6 && p[0] + groups.y > 64 ? 16 : 32;
  uint owner = lane % k_lanes, chunks = 64 / k_lanes;
  float query[16];
  for (uint c = 0; c < chunks; ++c)
    for (uint j = 0; j < 4; ++j)
      query[c * 4 + j] = float(q[head * 256 + (c * k_lanes + owner) * 4 + j]) * 0.0625f;
  for (uint pos = 0; pos < end; ++pos) {
    uint base = ((g.x / 8) * p[1] + pos) * 256;
    float score = 0;
    for (uint c = 0; c < chunks; ++c) {
      uint d = base + (c * k_lanes + owner) * 4;
      float part = query[c * 4] * float(k[d]);
      for (uint j = 1; j < 4; ++j) part += query[c * 4 + j] * float(k[d + j]);
      score += part;
    }
    for (ushort offset = k_lanes / 2; offset >= 1; offset >>= 1)
      score += simd_shuffle_down(score, offset);
    if (!lane) scores[pos] = float(B(score));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float value[4], peak = -INFINITY;
  for (uint j = 0; j < 4; ++j) {
    uint pos = lane * 4 + j;
    value[j] = pos < end ? scores[pos] : -INFINITY;
    peak = max(peak, value[j]);
  }
  peak = simd_max(peak);
  float normalizer = 0;
  for (uint j = 0; j < 4; ++j) {
    value[j] = fast::exp(value[j] - peak);
    normalizer += value[j];
  }
  float inv = 1.0f / simd_sum(normalizer);
  for (uint j = 0; j < 4; ++j) {
    uint pos = lane * 4 + j;
    if (pos < 128) probs[head * 128 + pos] = B(value[j] * inv);
  }
}

// ---- QAT-native NVFP4 KV cache (Step 10) ------------------------------------

// Append rows new keys/values quantized to NVFP4 E2M1 (group-16, 160 B/head/pos)
// and copy raw index keys + positions. Grid: (rows, 2, 1), width 256.
// p: start, rows, capacity, index_stride.
kernel void attention_append_q4(device const B *k, device const B *v,
                                device const B *qk, device const int *pos,
                                device uchar *keys, device uchar *values,
                                device B *index, device int *positions,
                                PARAM, GROUP,
                                uint tid [[thread_index_in_threadgroup]]) {
  uint row = g.x, kv = g.y;
  if (row >= p[1])
    return;
  uint grp = tid >> 4, e = tid & 15u;
  uint src_idx = (row * 2u + kv) * 256u + tid;
  float fk = float(k[src_idx]);
  float fv = float(v[src_idx]);

  // 16-lane group amax (4 shuffles, zero TG memory).
  float ak = fabs(fk), av = fabs(fv);
  ak = max(ak, simd_shuffle_xor(ak, 8));
  ak = max(ak, simd_shuffle_xor(ak, 4));
  ak = max(ak, simd_shuffle_xor(ak, 2));
  ak = max(ak, simd_shuffle_xor(ak, 1));
  av = max(av, simd_shuffle_xor(av, 8));
  av = max(av, simd_shuffle_xor(av, 4));
  av = max(av, simd_shuffle_xor(av, 2));
  av = max(av, simd_shuffle_xor(av, 1));

  float sk = ak > 0.f ? ak / 6.f : 0.f;
  float sv = av > 0.f ? av / 6.f : 0.f;
  float invk = ak > 0.f ? 6.f / ak : 0.f;
  float invv = av > 0.f ? 6.f / av : 0.f;

  uint ck = nvfp4_encode(fk, invk) << ((e & 7u) * 4u);
  uint cv = nvfp4_encode(fv, invv) << ((e & 7u) * 4u);
  ck |= simd_shuffle_xor(ck, 1);
  ck |= simd_shuffle_xor(ck, 2);
  ck |= simd_shuffle_xor(ck, 4);
  cv |= simd_shuffle_xor(cv, 1);
  cv |= simd_shuffle_xor(cv, 2);
  cv |= simd_shuffle_xor(cv, 4);

  ulong row_off = (ulong(kv) * ulong(p[2]) + ulong(p[0] + row)) * NVFP4_ROW_BYTES;
  if ((e & 7u) == 0u) {
    uint word = grp * 2u + (e >> 3);
    *(device uint *)(keys + row_off + word * 4u) = ck;
    *(device uint *)(values + row_off + word * 4u) = cv;
  }
  if (e == 0u) {
    *(device half *)(keys + row_off + 128u + grp * 2u) = half(sk);
    *(device half *)(values + row_off + 128u + grp * 2u) = half(sv);
  }
  if (kv == 0u) {
    if (tid < 128u)
      index[(p[0] + row) * 128u + tid] =
          qk[row * p[3] + p[3] - 128u + tid];
    if (tid == 0u)
      positions[p[0] + row] = pos[row];
  }
}

// GQA-sharing decode & short-prefill attention over NVFP4 KV cache (160 B/row).
// Handles both sparse (full > 512, using selected) and dense (full <= 512).
// Each lane loads 1 uint32 + 1 half scale for 8 channels (3.2x less DRAM!).
// Grid: (2, rows, parts), width 128. p: start, rows, capacity, parts.
kernel void attention_picked_gqa_q4(device const B *q, device const uchar *k,
                                    device const uchar *v,
                                    device const uint *selected,
                                    device float *partial, PARAM, GROUP, LANE,
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  uint kv = g.x, row = g.y, split = g.z, stride = p[2], parts = p[3];
  uint end = p[0] + row + 1u, full = end >> 2, winners = min(full, 512u);
  uint limit = 4u * winners + (end & 3u);
  uint column = 8u * lane, grp = lane >> 1;
  uint h0 = row * 16u + kv * 8u + sg * 2u;
  uint h1 = h0 + 1u;
  float4 q0a = float4(*(device const bfloat4 *)(q + h0 * 256u + column)) * .0625f;
  float4 q0b = float4(*(device const bfloat4 *)(q + h0 * 256u + column + 4u)) * .0625f;
  float4 q1a = float4(*(device const bfloat4 *)(q + h1 * 256u + column)) * .0625f;
  float4 q1b = float4(*(device const bfloat4 *)(q + h1 * 256u + column + 4u)) * .0625f;
  float4 num0a = 0, num0b = 0, num1a = 0, num1b = 0;
  float peak0 = -FLT_MAX, sum0 = 0;
  float peak1 = -FLT_MAX, sum1 = 0;
  ulong kv_base = ulong(kv) * ulong(stride) * NVFP4_ROW_BYTES;
  for (uint t = split; t < limit; t += parts) {
    uint pos = t;
    if (full > 512u)
      pos = t < winners * 4u ? selected[row * 512u + (t >> 2)] * 4u + (t & 3u)
                             : full * 4u + (t & 3u);
    ulong row_off = kv_base + ulong(pos) * NVFP4_ROW_BYTES;
    uint kw = *(device const uint *)(k + row_off + lane * 4u);
    float ks = float(*(device const half *)(k + row_off + 128u + grp * 2u));
    uint vw = *(device const uint *)(v + row_off + lane * 4u);
    float vs = float(*(device const half *)(v + row_off + 128u + grp * 2u));
    float4 ka, kb, va, vb;
    nvfp4_decode8_f32(kw, ks, ka, kb);
    nvfp4_decode8_f32(vw, vs, va, vb);

    float s0 = fma(q0a.x, ka.x, 0.f);
    s0 = fma(q0a.y, ka.y, s0); s0 = fma(q0a.z, ka.z, s0); s0 = fma(q0a.w, ka.w, s0);
    s0 = fma(q0b.x, kb.x, s0); s0 = fma(q0b.y, kb.y, s0); s0 = fma(q0b.z, kb.z, s0); s0 = fma(q0b.w, kb.w, s0);
    s0 = simd_sum(s0);

    float s1 = fma(q1a.x, ka.x, 0.f);
    s1 = fma(q1a.y, ka.y, s1); s1 = fma(q1a.z, ka.z, s1); s1 = fma(q1a.w, ka.w, s1);
    s1 = fma(q1b.x, kb.x, s1); s1 = fma(q1b.y, kb.y, s1); s1 = fma(q1b.z, kb.z, s1); s1 = fma(q1b.w, kb.w, s1);
    s1 = simd_sum(s1);

    float up0 = max(peak0, s0);
    float ow0 = fast::exp(peak0 - up0), nw0 = fast::exp(s0 - up0);
    sum0 = fma(sum0, ow0, nw0);
    num0a = fma(num0a, float4(ow0), nw0 * va);
    num0b = fma(num0b, float4(ow0), nw0 * vb);
    peak0 = up0;

    float up1 = max(peak1, s1);
    float ow1 = fast::exp(peak1 - up1), nw1 = fast::exp(s1 - up1);
    sum1 = fma(sum1, ow1, nw1);
    num1a = fma(num1a, float4(ow1), nw1 * va);
    num1b = fma(num1b, float4(ow1), nw1 * vb);
    peak1 = up1;
  }
  uint base0 = (h0 * parts + split) * 258u;
  partial[base0 + column + 0] = num0a.x; partial[base0 + column + 1] = num0a.y;
  partial[base0 + column + 2] = num0a.z; partial[base0 + column + 3] = num0a.w;
  partial[base0 + column + 4] = num0b.x; partial[base0 + column + 5] = num0b.y;
  partial[base0 + column + 6] = num0b.z; partial[base0 + column + 7] = num0b.w;
  if (!lane) {
    partial[base0 + 256u] = peak0;
    partial[base0 + 257u] = sum0;
  }
  uint base1 = (h1 * parts + split) * 258u;
  partial[base1 + column + 0] = num1a.x; partial[base1 + column + 1] = num1a.y;
  partial[base1 + column + 2] = num1a.z; partial[base1 + column + 3] = num1a.w;
  partial[base1 + column + 4] = num1b.x; partial[base1 + column + 5] = num1b.y;
  partial[base1 + column + 6] = num1b.z; partial[base1 + column + 7] = num1b.w;
  if (!lane) {
    partial[base1 + 256u] = peak1;
    partial[base1 + 257u] = sum1;
  }
}

// One-pass short dense decode attention over NVFP4 KV cache (< 1024 keys).
// Grid: (16, rows, 1), width 1024. p: start, capacity.
kernel void attention_dense_vector_q4(device const B *q, device const uchar *k,
                                      device const uchar *v,
                                      device const B *qgate, device B *out,
                                      PARAM, GROUP, LANE,
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float peaks[32], sums[32], transpose[32 * 32];
  uint head = g.y * 16u + g.x, column = lane * 8u, grp = lane >> 1;
  uint end = p[0] + g.y + 1u;
  float4 qa = float4(*(device const bfloat4 *)(q + head * 256u + column)) * 0.0625f;
  float4 qb = float4(*(device const bfloat4 *)(q + head * 256u + column + 4u)) * 0.0625f;
  float4 numa = 0, numb = 0;
  float peak = -FLT_MAX, sum = 0;
  ulong kv_base = ulong(g.x >> 3) * ulong(p[1]) * NVFP4_ROW_BYTES;
  for (uint pos = sg; pos < end; pos += 32u) {
    ulong row_off = kv_base + ulong(pos) * NVFP4_ROW_BYTES;
    uint kw = *(device const uint *)(k + row_off + lane * 4u);
    float ks = float(*(device const half *)(k + row_off + 128u + grp * 2u));
    uint vw = *(device const uint *)(v + row_off + lane * 4u);
    float vs = float(*(device const half *)(v + row_off + 128u + grp * 2u));
    float4 ka, kb, va, vb;
    nvfp4_decode8_f32(kw, ks, ka, kb);
    nvfp4_decode8_f32(vw, vs, va, vb);
    float score = fma(qa.x, ka.x, fma(qa.y, ka.y, fma(qa.z, ka.z, qa.w * ka.w)));
    score = fma(qb.x, kb.x, fma(qb.y, kb.y, fma(qb.z, kb.z, fma(qb.w, kb.w, score))));
    score = simd_sum(score);
    float next = max(peak, score);
    float a = fast::exp(peak - next), b = fast::exp(score - next);
    sum = fma(sum, a, b);
    numa = fma(numa, float4(a), b * va);
    numb = fma(numb, float4(a), b * vb);
    peak = next;
  }
  if (!lane) {
    peaks[sg] = peak;
    sums[sg] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float factor = fast::exp(peaks[lane] - simd_max(peaks[lane]));
  float denominator = simd_sum(sums[lane] * factor);
  float num[8] = {numa.x, numa.y, numa.z, numa.w, numb.x, numb.y, numb.z, numb.w};
  for (uint j = 0; j < 8u; ++j) {
    transpose[lane * 32u + sg] = num[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value = simd_sum(transpose[sg * 32u + lane] * factor) / denominator;
    if (!lane) {
      uint d = sg * 8u + j;
      out[head * 256u + d] = B(value) * gate_probability(qgate[head * 512u + 256u + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Fast prefill sparse NAX attention over NVFP4 KV cache + fused SiLU gate.
// Grid: (rows, 2, 1), width 64 (2 simdgroups, 128 output channels each).
kernel void attention_selected_fast_q4(device const B *query,
                                       device const uchar *keys,
                                       device const uchar *values,
                                       device const uint *selected,
                                       device const B *qgate, device B *out,
                                       PARAM, GROUP, LANE,
                                       uint half_dim
                                       [[simdgroup_index_in_threadgroup]]) {
  constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
  constexpr auto qt = matmul2d_descriptor(16, 32, 32, false, true, true, mode);
  constexpr auto vt = matmul2d_descriptor(16, 32, 32, false, false, true, mode);
  matmul2d<qt, execution_simdgroup> dots;
  matmul2d<vt, execution_simdgroup> weighted;
  auto q = dots.get_left_input_cooperative_tensor<half, half, float>();
  auto k = dots.get_right_input_cooperative_tensor<half, half, float>();
  auto w = weighted.get_left_input_cooperative_tensor<half, half, float>();
  auto v = weighted.get_right_input_cooperative_tensor<half, half, float>();
  auto score =
      dots.get_destination_cooperative_tensor<decltype(q), decltype(k), float>();
  using Acc = decltype(weighted.get_destination_cooperative_tensor<
                       decltype(w), decltype(v), float>());
  Acc c0, c1, c2, c3;
  uint head = fragment_row(lane), col = fragment_column(lane), row = g.x,
       kv = g.y;
  uint end = p[0] + row + 1u, complete = end >> 2, kept = min(complete, 512u),
       total = p[0] + p[1];
  uint stride = p[2] ? p[2] : total;
  uint visible = 4u * kept + (end & 3u);
  uint ch_base = half_dim * 128u + 2u * col;
  device const B *qbase = query + ((row * 2u + kv) * 8u + head) * 256u + ch_base;
  device const uchar *kbase = keys + ulong(kv) * ulong(stride) * NVFP4_ROW_BYTES;
  device const uchar *vbase = values + ulong(kv) * ulong(stride) * NVFP4_ROW_BYTES;

  vec<half, 8> qreg[4];
#pragma clang loop unroll(full)
  for (uint d = 0; d < 4u; ++d) {
    vec<B, 8> qb = *(device const vec<B, 8> *)(qbase + d * 32u);
    qreg[d] = vec<half, 8>(half(qb[0]), half(qb[1]), half(qb[2]), half(qb[3]),
                           half(qb[4]), half(qb[5]), half(qb[6]), half(qb[7]));
  }

  threadgroup float exchange[2][2][32][8];
  float largest = -INFINITY, denom = 0.f;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i) {
    c0[i] = 0.f;
    c1[i] = 0.f;
    c2[i] = 0.f;
    c3[i] = 0.f;
  }

  uint step = 0u;
  for (uint first = 0u; first < visible; first += 32u, ++step) {
    uint token[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
      uint ordinal = first + i * 8u + head, b = ordinal >> 2;
      token[i] = b < kept ? 4u * selected[row * 512u + b] + (ordinal & 3u)
                          : min(end - 1u, 4u * complete + (ordinal & 3u));
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i)
      score[i] = 0.f;
#pragma clang loop unroll(full)
    for (uint d = 0; d < 4u; ++d) {
      vec<half, 8> a = qreg[d];
#pragma clang loop unroll(full)
      for (uint j = 0; j < 16u; ++j)
        q[j] = (j & 7u) < 4u ? a[(j >> 3) * 4u + (j & 3u)] : half(0);
      uint ch = ch_base + d * 32u;
      uint woff = (ch >> 3) * 4u, soff = 128u + (ch >> 4) * 2u;
#pragma clang loop unroll(full)
      for (uint r = 0; r < 4u; ++r) {
        device const uchar *kr = kbase + ulong(token[r]) * NVFP4_ROW_BYTES;
        uint kw = *(device const uint *)(kr + woff);
        half ks = *(device const half *)(kr + soff);
        vec<half, 8> b = nvfp4_decode8_h(kw, ks);
#pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j)
          k[(j >> 2) * 16u + r * 4u + (j & 3u)] = b[j];
      }
      dots.run(q, k, score);
    }
    uint buf = step & 1u;
    float prob[8], tile_peak = -INFINITY;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j)
      exchange[buf][half_dim][lane][j] = score[(j >> 2) * 8u + (j & 3u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      float logit =
          (score[(j >> 2) * 8u + (j & 3u)] + exchange[buf][1u - half_dim][lane][j]) *
          (1.44269504089f / 16.f);
      prob[j] =
          first + (j >> 2) * 16u + col + (j & 3u) < visible ? logit : -INFINITY;
      tile_peak = max(tile_peak, prob[j]);
    }
    tile_peak = max(tile_peak, simd_shuffle_xor(tile_peak, 1));
    tile_peak = max(tile_peak, simd_shuffle_xor(tile_peak, 8));
    float next = max(largest, tile_peak), adjust = fast::exp2(largest - next),
          mass = 0.f;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      prob[j] = fast::exp2(prob[j] - next);
      mass += prob[j];
    }
    mass += simd_shuffle_xor(mass, 1);
    mass += simd_shuffle_xor(mass, 8);
    denom = fma(denom, adjust, mass);
    largest = next;
    if (simd_any(adjust != 1.f)) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < 16u; ++j) {
        c0[j] *= adjust;
        c1[j] *= adjust;
        c2[j] *= adjust;
        c3[j] *= adjust;
      }
    }
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      w[j] = half(prob[j]);
      w[8u + j] = half(prob[4u + j]);
      w[4u + j] = w[12u + j] = half(0);
    }
#pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t) {
      uint ch = ch_base + t * 32u;
      uint woff = (ch >> 3) * 4u, soff = 128u + (ch >> 4) * 2u;
#pragma clang loop unroll(full)
      for (uint r = 0; r < 2u; ++r) {
        device const uchar *vr0 = vbase + ulong(token[r]) * NVFP4_ROW_BYTES;
        device const uchar *vr1 = vbase + ulong(token[2u + r]) * NVFP4_ROW_BYTES;
        vec<half, 8> d0 = nvfp4_decode8_h(*(device const uint *)(vr0 + woff),
                                          *(device const half *)(vr0 + soff));
        vec<half, 8> d1 = nvfp4_decode8_h(*(device const uint *)(vr1 + woff),
                                          *(device const half *)(vr1 + soff));
#pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
          uint pos = (j >> 2) * 8u + r * 4u + (j & 3u);
          v[pos] = d0[j];
          v[16u + pos] = d1[j];
        }
      }
      if (t == 0u)
        weighted.run(w, v, c0);
      else if (t == 1u)
        weighted.run(w, v, c1);
      else if (t == 2u)
        weighted.run(w, v, c2);
      else
        weighted.run(w, v, c3);
    }
  }
  float inv_denom = 1.f / denom;
  uint head_idx = (row * 2u + kv) * 8u + head;
  uint gbase = head_idx * 512u + 256u + ch_base;
  uint obase = head_idx * 256u + ch_base;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 8u; ++j) {
    uint slot = (j >> 2) * 8u + (j & 3u);
    out[obase + j] =
        B(c0[slot] * inv_denom) * gate_probability(qgate[gbase + j]);
    out[obase + 32u + j] =
        B(c1[slot] * inv_denom) * gate_probability(qgate[gbase + 32u + j]);
    out[obase + 64u + j] =
        B(c2[slot] * inv_denom) * gate_probability(qgate[gbase + 64u + j]);
    out[obase + 96u + j] =
        B(c3[slot] * inv_denom) * gate_probability(qgate[gbase + 96u + j]);
  }
}
