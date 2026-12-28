#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
#include "mpp_accumulator.h"
using namespace metal;
using namespace mpp::tensor_ops;
typedef bfloat B;
#include "bf16_gate.h"
#include "nvfp4.h"
#include "kv_q8.h"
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

// Fused pool_index + normalize_rope writing BF16 directly to bank (bit-exact
// with the two-kernel sequence, eliminating pooled and block_positions).
// p: end, first. Grid (end - first, 1, 1), width 32.
kernel void pool_normalize_bank(device const B *keys,
                                device const int *positions,
                                device const B *weight, device B *bank,
                                PARAM, GROUP, LANE) {
  uint block = p[1] + g.x;
  if (block >= p[0])
    return;
  float x[4], sq = 0.f;
  for (uint k = 0; k < 4u; ++k) {
    uint j = 4u * lane + k;
    float s = 0.f;
    for (uint r = 0; r < 4u; ++r)
      s += float(keys[(ulong(block) * 4u + r) * 128u + j]);
    x[k] = float(B(s * 0.25f));
    sq = fma(x[k], x[k], sq);
  }
  float inv = precise::rsqrt(simd_sum(sq) / 128.f + 1e-6f);
  float v[4];
  for (uint k = 0; k < 4u; ++k) {
    uint j = 4u * lane + k;
    v[k] = float(B(x[k] * inv * (1.f + float(weight[j]))));
  }
  uint packed = uint(positions[4u * block]);
  for (uint k = 0; k < 4u; ++k) {
    // peer = j ^ 32 lives in lane ^ 8 with the same channel offset k.
    float u = simd_shuffle_xor(v[k], 8u);
    uint j = 4u * lane + k;
    if (j < 64u) {
      uint frequency = j % 32u;
      uint offset = frequency % 3u == 1u ? ((packed >> 18) & 127u)
                  : frequency % 3u == 2u ? (packed >> 25) : 0u;
      float angle = float((packed & 0x3ffffu) + offset) *
                    (1.f / precise::pow(10000000.f, float(frequency) / 32.f));
      v[k] = fma(v[k], fast::cos(angle), (j < 32u ? -u : u) * fast::sin(angle));
    }
    bank[ulong(block) * 128u + j] = B(v[k]);
  }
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
template <int M, int N, bool Band>
kernel void index_scores_reduced(device B *queries, device B *keys,
                                 device float *out, PARAM, GROUP,
                                 uint tid [[thread_index_in_threadgroup]]) {
  // p[3] skips whole query rows, each with four 128-channel heads.
  if constexpr (Band)
    queries += p[3] * 512;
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
template [[host_name("index_scores_reduced_32x128")]] kernel void
index_scores_reduced<32, 128, false>(device B *, device B *, device float *,
                                     PARAM, GROUP, uint);
template [[host_name("index_scores_band_32x128")]] kernel void
index_scores_reduced<32, 128, true>(device B *, device B *, device float *,
                                    PARAM, GROUP, uint);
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

// Scores are nonnegative FP32. Four byte-wise radix passes locate the
// greatest 512 values, breaking cutoff ties by increasing block index.
struct BlockSelection {
  atomic_uint hist[256];
  uint prefix, mask, rank, done, sums[32];
};

template <uint WIDTH>
inline void select_row(device const float *scores, device uint *selected,
                       uint count, uint tid, uint lane, uint simd,
                       threadgroup BlockSelection &s) {
  if (count <= 512) {
    for (uint b = tid; b < count; b += WIDTH)
      selected[b] = b;
    return;
  }
  if (!tid) {
    s.prefix = s.mask = s.done = 0;
    s.rank = 512;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (s.done)
      break;
    if (tid < 256)
      atomic_store_explicit(s.hist + tid, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < count; b += WIDTH) {
      uint v = as_type<uint>(scores[b]);
      if ((v & s.mask) == s.prefix)
        atomic_fetch_add_explicit(s.hist + ((v >> shift) & 255), 1,
                                  memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Count the keys in all higher bins, first within the SIMD group
    // and then across the eight groups holding the histogram.
    uint k = tid < 256 ? atomic_load_explicit(s.hist + tid, memory_order_relaxed) : 0;
    uint inclusive = simd_prefix_inclusive_sum(k), total = simd_sum(k);
    if (!lane && simd < 8)
      s.sums[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint higher = total - inclusive;
    if (tid < 256) {
      uint preceding = simd_prefix_exclusive_sum(lane < 8 ? s.sums[7 - lane] : 0u);
      higher += simd_shuffle(preceding, 7 - simd);
    }
    uint want = s.rank;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256 && higher < want && want <= higher + k) {
      s.prefix |= tid << shift;
      s.mask |= 255u << shift;
      s.rank = want - higher;
      // When the whole bin fits, all keys sharing this prefix win.
      if (k == want - higher)
        s.done = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Contiguous slices keep the result in block order. Wider groups can
  // cache both membership masks for slices up to 64 keys.
  uint per = (count + WIDTH - 1) / WIDTH, lo = min(tid * per, count);
  uint hi = min(lo + per, count), prefix = s.prefix;
  bool cache = WIDTH > 256 && per <= 64;
  uint greater = 0, equal = 0;
  ulong gt = 0, eq = 0;
  for (uint b = lo; b < hi; ++b) {
    uint v = as_type<uint>(scores[b]);
    if (cache) {
      gt |= ulong(v > prefix) << (b - lo);
      eq |= ulong(v == prefix) << (b - lo);
    } else {
      greater += uint(v > prefix);
      equal += uint(v == prefix);
    }
  }
  if (cache) {
    greater = popcount(gt);
    equal = popcount(eq);
  }

  // There are at most 32,800 blocks. The tie count cannot carry into the
  // high half, so a single scan counts both categories before each slice.
  uint counts = (greater << 16) + equal;
  uint local = simd_prefix_exclusive_sum(counts), total = simd_sum(counts);
  if (!lane)
    s.sums[simd] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint groups = simd_prefix_exclusive_sum(lane < WIDTH / 32 ? s.sums[lane] : 0u);
  uint before = local + simd_shuffle(groups, simd);
  uint used = min(before & 65535u, s.rank);
  uint at = (before >> 16) + used, ties = min(equal, s.rank - used);
  if (cache) {
    // Reserve the earliest remaining ties, then emit set bits from low to high.
    for (uint j = 0; j < ties; ++j) {
      gt |= eq & (0ul - eq);
      eq &= eq - 1;
    }
    while (gt) {
      selected[at++] = lo + ctz(gt);
      gt &= gt - 1;
    }
  } else {
    for (uint b = lo; b < hi; ++b) {
      uint v = as_type<uint>(scores[b]);
      if (v > prefix || (v == prefix && ties)) {
        selected[at++] = b;
        ties -= uint(v == prefix);
      }
    }
  }
}

// Scores begin at band row zero. p[0] is its absolute position and p[2]
// is the first output row in the prompt chunk (zero for a single band).
kernel void select_blocks(device const float *scores, device uint *selected,
                          PARAM, GROUP,
                          uint tid [[thread_index_in_threadgroup]], LANE,
                          uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup BlockSelection scratch;
  select_row<256>(scores + g.x * p[1], selected + (p[2] + g.x) * 512,
                  (p[0] + g.x + 1) / 4, tid, lane, simd, scratch);
}

kernel void select_blocks_512(device const float *scores, device uint *selected,
                          PARAM, GROUP,
                          uint tid [[thread_index_in_threadgroup]], LANE,
                          uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup BlockSelection scratch;
  select_row<512>(scores + g.x * p[1], selected + (p[2] + g.x) * 512,
                  (p[0] + g.x + 1) / 4, tid, lane, simd, scratch);
}

kernel void select_blocks_wide(device const float *scores, device uint *selected,
                          PARAM, GROUP,
                          uint tid [[thread_index_in_threadgroup]], LANE,
                          uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup BlockSelection scratch;
  select_row<1024>(scores + g.x * p[1], selected + (p[2] + g.x) * 512,
                  (p[0] + g.x + 1) / 4, tid, lane, simd, scratch);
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

#ifdef QD_MMA_TILES
typedef vec<B, 4> B4;
#include "attention_blocks.h"
// Eight query heads of one row that share a key/value head. They see its
// selected blocks of four keys, then the keys after the last whole block.
struct SelectedKeys {
  enum { PICKED = true };
  device const uint *blocks;
  uint head, kept, complete, end;
  uint count() const { return kept * 4 + end % 4; }
  uint query(uint r) const { return (head + r) * 256; }
  uint key(uint i) const {
    return i < kept * 4 ? blocks[i / 4] * 4 + i % 4 : min(end - 1, complete * 4 + i % 4);
  }
  uint2 visible(uint) const { return uint2(0, count()); }
  uint block_end(uint) const { return count(); }
};
constant uint SELECTED_PARTS = 4, SELECTED_KEYS = 4;
typedef Window<1, SELECTED_PARTS, SELECTED_KEYS> SelectedWindow;

inline SelectedKeys selected_keys(device const uint *selected, uint row, uint kv, uint start) {
  uint end = start + row + 1, complete = end / 4;
  return {selected + row * 512, (row * 2 + kv) * 8, min(complete, 512u), complete, end};
}

// The same buffers and results as below, from two SIMD groups. Each scores
// half of a window's keys, then sums 128 output channels over all of them.
#define SELECTED(NAME)                                                         \
  kernel void NAME(device const B *query, device const B *keys,                \
                   device const B *values, device const uint *selected,        \
                   device float *partial, PARAM, GROUP, LANE,                  \
                   uint sg [[simdgroup_index_in_threadgroup]]) {               \
    threadgroup SelectedWindow window;                                         \
    selected_partial(query, keys, values, selected, partial, p, g, lane, sg, window); \
  }
inline void selected_partial(device const B *query, device const B *keys,
                             device const B *values, device const uint *selected,
                             device float *partial, constant uint *p, uint3 g,
                             uint lane, uint sg, threadgroup SelectedWindow &window) {
  uint base = g.x * (p[2] ? p[2] : p[0] + p[1]) * 256;
  uint2 at = block_coord(lane);
  SelectedKeys source = selected_keys(selected, g.y, g.x, p[0]);
  Attention<1, 4> sums;
  attend(query, CacheBF16{keys + base}, CacheBF16{values + base}, source, 0,
         source.count(), 1.f / 16.f, at, sg, window, sums);
  device float *record = partial + (source.head + at.y) * 258;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 32; ++i)
    record[sg * 128 + at.x * 4 + i / 8 * 32 + i % 8] =
        sums.out[0][i / 8][i % 4].thread_elements()[i % 8 / 4];
  if (!sg && !at.x) {
    record[256] = 0;
    record[257] = sums.denom[0];
  }
}
SELECTED(attention_selected)
// Prefetching is a matter of register use in the kernels below.
SELECTED(attention_selected_prefetch)
SELECTED(attention_selected_prefetch_values)

// The same with the gate applied, over either cache format.
template <typename KCACHE, typename VCACHE>
inline void selected_gated(device const B *query, KCACHE keys, VCACHE values,
                           device const uint *selected, device const B *qgate,
                           device B *out, constant uint *p, uint3 g, uint lane,
                           uint sg, threadgroup SelectedWindow &window) {
  uint2 at = block_coord(lane);
  SelectedKeys source = selected_keys(selected, g.x, g.y, p[0]);
  Attention<1, 4> sums;
  attend(query, keys, values, source, 0, source.count(), 1.f / 16.f, at, sg, window, sums);
  float inverse = 1.f / sums.denom[0];
  uint head = source.head + at.y, channel = sg * 128 + at.x * 4;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 32; ++i) {
    uint c = channel + i / 8 * 32 + i % 8;
    out[head * 256 + c] =
        B(sums.out[0][i / 8][i % 4].thread_elements()[i % 8 / 4] * inverse) *
        gate_probability(qgate[head * 512 + 256 + c]);
  }
}
kernel void attention_selected_fast(device const B *query, device const B *keys,
                                    device const B *values, device const uint *selected,
                                    device const B *qgate, device B *out, PARAM, GROUP, LANE,
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SelectedWindow window;
  uint base = g.y * (p[2] ? p[2] : p[0] + p[1]) * 256;
  selected_gated(query, CacheBF16{keys + base}, CacheBF16{values + base}, selected, qgate,
                 out, p, g, lane, sg, window);
}
kernel void attention_selected_fast_q4(device const B *query, device const uchar *keys,
                                       device const uchar *values, device const uint *selected,
                                       device const B *qgate, device B *out, PARAM, GROUP, LANE,
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SelectedWindow window;
  uint base = g.y * (p[2] ? p[2] : p[0] + p[1]) * NVFP4_ROW_BYTES;
  selected_gated(query, CacheNVFP4{keys + base}, CacheNVFP4{values + base}, selected, qgate,
                 out, p, g, lane, sg, window);
}
kernel void attention_selected_fast_q8(device const B *query, device const uchar *keys,
                                       device const uchar *values, device const uint *selected,
                                       device const B *qgate, device B *out, PARAM, GROUP, LANE,
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SelectedWindow window;
  ulong stride = ulong(p[2] ? p[2] : p[0] + p[1]);
  ulong base = ulong(g.y) * stride * KV_Q8_ROW_BYTES;
  selected_gated(query, CacheQ8{keys + base}, CacheQ8{values + base}, selected, qgate,
                 out, p, g, lane, sg, window);
}
kernel void attention_selected_fast_k8v4(device const B *query, device const uchar *keys,
                                         device const uchar *values, device const uint *selected,
                                         device const B *qgate, device B *out, PARAM, GROUP, LANE,
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup SelectedWindow window;
  ulong stride = ulong(p[2] ? p[2] : p[0] + p[1]);
  ulong kbase = ulong(g.y) * stride * KV_Q8_ROW_BYTES;
  ulong vbase = ulong(g.y) * stride * NVFP4_ROW_BYTES;
  selected_gated(query, CacheQ8{keys + kbase}, CacheNVFP4{values + vbase}, selected, qgate,
                 out, p, g, lane, sg, window);
}
#else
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
  QD_TILE(qt, 32, true) dots;
  QD_TILE(vt, 32, false) weighted;
  auto q = dots.get_left_input_cooperative_tensor<B, B, float>();
  auto k = dots.get_right_input_cooperative_tensor<B, B, float>();
  auto w = weighted.get_left_input_cooperative_tensor<half, B, float>();
  auto v = weighted.get_right_input_cooperative_tensor<half, B, float>();
  auto score = mpp_accumulator(dots, q, k);
  using Acc = decltype(mpp_accumulator(weighted, w, v));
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
  QD_TILE(qt, 32, true) dots;
  QD_TILE(vt, 32, false) weighted;
  auto q = dots.get_left_input_cooperative_tensor<B, B, float>();
  auto k = dots.get_right_input_cooperative_tensor<B, B, float>();
  auto w = weighted.get_left_input_cooperative_tensor<half, B, float>();
  auto v = weighted.get_right_input_cooperative_tensor<half, B, float>();
  auto score = mpp_accumulator(dots, q, k);
  using Acc = decltype(mpp_accumulator(weighted, w, v));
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
#endif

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

// The two query heads of a SIMD group share one load of the key and value.
// Grid (2, rows, parts), four SIMD groups per KV head. The cache format
// changes only how each lane reads its eight channels.
struct PickedChannels {
  float4 lo, hi;
};

inline PickedChannels picked_load(device const B *cache, uint row, uint lane) {
  device const bfloat4 *ptr = (device const bfloat4 *)(cache + row * 256 + lane * 8);
  return {float4(ptr[0]), float4(ptr[1])};
}

inline PickedChannels picked_load(device const uchar *cache, uint row, uint lane) {
  device const uchar *ptr = cache + ulong(row) * NVFP4_ROW_BYTES;
  uint word = *(device const uint *)(ptr + lane * 4);
  float scale = float(*(device const half *)(ptr + 128 + (lane >> 1) * 2));
  PickedChannels channels;
  nvfp4_decode8_f32(word, scale, channels.lo, channels.hi);
  return channels;
}

inline PickedChannels picked_query(device const B *q, uint head, uint lane) {
  PickedChannels x = picked_load(q, head, lane);
  return {x.lo * .0625f, x.hi * .0625f};
}

inline float picked_score(PickedChannels q, PickedChannels k) {
  float s = fma(q.lo.x, k.lo.x, 0.f);
  s = fma(q.lo.y, k.lo.y, s);
  s = fma(q.lo.z, k.lo.z, s);
  s = fma(q.lo.w, k.lo.w, s);
  s = fma(q.hi.x, k.hi.x, s);
  s = fma(q.hi.y, k.hi.y, s);
  s = fma(q.hi.z, k.hi.z, s);
  s = fma(q.hi.w, k.hi.w, s);
  return simd_sum(s);
}

struct PickedSum {
  float4 lo, hi;
  float peak, sum;
};

inline void picked_add(thread PickedSum &a, float s, PickedChannels v) {
  // Online softmax for finite scores. One exponent is zero and the other
  // is the negative distance to the new maximum. Keep the two FMAs in order.
  float weight = fast::exp(-abs(a.peak - s));
  float old = s > a.peak ? weight : 1.f;
  float add = s > a.peak ? 1.f : weight;
  a.sum = fma(a.sum, old, add);
  a.lo = fma(a.lo, float4(old), add * v.lo);
  a.hi = fma(a.hi, float4(old), add * v.hi);
  a.peak = max(a.peak, s);
}

inline void picked_store(device float *dst, uint lane, PickedSum a) {
  // A 258-float stride need not be float4 aligned.
  for (uint i = 0; i < 4; ++i) {
    dst[8 * lane + i] = a.lo[i];
    dst[8 * lane + 4 + i] = a.hi[i];
  }
  if (!lane) {
    dst[256] = a.peak;
    dst[257] = a.sum;
  }
}

template <typename T>
inline void picked_gqa(device const B *q, device const T *k, device const T *v,
                       device const uint *selected, device float *partial,
                       constant uint *p, uint3 g, uint lane, uint sg) {
  uint kv = g.x, row = g.y, split = g.z, stride = p[2], parts = p[3];
  uint end = p[0] + row + 1, full = end / 4, winners = min(full, 512u);
  uint limit = 4 * winners + end % 4;
  uint h = row * 16 + kv * 8 + sg * 2;
  PickedChannels q0 = picked_query(q, h, lane), q1 = picked_query(q, h + 1, lane);
  PickedSum a = {0, 0, -FLT_MAX, 0}, b = {0, 0, -FLT_MAX, 0};
  for (uint t = split; t < limit; t += parts) {
    uint pos = t;
    if (full > 512)
      pos = t < winners * 4 ? selected[row * 512 + t / 4] * 4 + t % 4
                            : full * 4 + t % 4;
    uint index = kv * stride + pos;
    PickedChannels key = picked_load(k, index, lane), value = picked_load(v, index, lane);
    float s0 = picked_score(q0, key), s1 = picked_score(q1, key);
    picked_add(a, s0, value);
    picked_add(b, s1, value);
  }
  picked_store(partial + (h * parts + split) * 258, lane, a);
  picked_store(partial + ((h + 1) * parts + split) * 258, lane, b);
}

kernel void attention_picked_gqa(device const B *q, device const B *k,
    device const B *v, device const uint *selected, device float *partial,
    PARAM, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]]) {
  picked_gqa(q, k, v, selected, partial, p, g, lane, sg);
}

inline PickedChannels picked_load_q8(device const uchar *cache, uint row, uint lane) {
  PickedChannels channels;
  kv_q8_decode8_f32(cache + ulong(row) * KV_Q8_ROW_BYTES, lane, 256u, channels.lo, channels.hi);
  return channels;
}

template <bool K_Q8, bool V_Q8>
inline void picked_gqa_quant(device const B *q, device const uchar *k, device const uchar *v,
                             device const uint *selected, device float *partial,
                             constant uint *p, uint3 g, uint lane, uint sg) {
  uint kv = g.x, row = g.y, split = g.z, stride = p[2], parts = p[3];
  uint end = p[0] + row + 1, full = end / 4, winners = min(full, 512u);
  uint limit = 4 * winners + end % 4;
  uint h = row * 16 + kv * 8 + sg * 2;
  PickedChannels q0 = picked_query(q, h, lane), q1 = picked_query(q, h + 1, lane);
  PickedSum a = {0, 0, -FLT_MAX, 0}, b = {0, 0, -FLT_MAX, 0};
  for (uint t = split; t < limit; t += parts) {
    uint pos = t;
    if (full > 512)
      pos = t < winners * 4 ? selected[row * 512 + t / 4] * 4 + t % 4
                            : full * 4 + t % 4;
    uint index = kv * stride + pos;
    PickedChannels key = K_Q8 ? picked_load_q8(k, index, lane) : picked_load(k, index, lane);
    PickedChannels value = V_Q8 ? picked_load_q8(v, index, lane) : picked_load(v, index, lane);
    float s0 = picked_score(q0, key), s1 = picked_score(q1, key);
    picked_add(a, s0, value);
    picked_add(b, s1, value);
  }
  picked_store(partial + (h * parts + split) * 258, lane, a);
  picked_store(partial + ((h + 1) * parts + split) * 258, lane, b);
}

kernel void attention_picked_gqa_q4(device const B *q, device const uchar *k,
    device const uchar *v, device const uint *selected, device float *partial,
    PARAM, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]]) {
  picked_gqa(q, k, v, selected, partial, p, g, lane, sg);
}

kernel void attention_picked_gqa_q8(device const B *q, device const uchar *k,
    device const uchar *v, device const uint *selected, device float *partial,
    PARAM, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]]) {
  picked_gqa_quant<true, true>(q, k, v, selected, partial, p, g, lane, sg);
}

kernel void attention_picked_gqa_k8v4(device const B *q, device const uchar *k,
    device const uchar *v, device const uint *selected, device float *partial,
    PARAM, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]]) {
  picked_gqa_quant<true, false>(q, k, v, selected, partial, p, g, lane, sg);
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

// Eight SIMD groups cover 32 adjacent channels of one head. Reuse the
// partition maximum, weights and denominator for four channels. The 258-float
// stride does not keep float4 loads aligned on odd partitions.
kernel void attention_masked_gate4(device const float *partial, device const B *query,
    device B *out, PARAM, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]]) {
  uint column = (g.x * 8 + sg) * 4, head = g.y, parts = p[0];
  uint base = head * parts * 258;
  float peak = -FLT_MAX;
  for (uint s = lane; s < parts; s += 32)
    peak = max(peak, partial[base + s * 258 + 256]);
  peak = simd_max(peak);
  float sum = 0, value[4] = {};
  for (uint s = lane; s < parts; s += 32) {
    uint at = base + s * 258;
    float w = fast::exp(partial[at + 256] - peak);
    sum = fma(w, partial[at + 257], sum);
    for (uint j = 0; j < 4; ++j)
      value[j] = fma(w, partial[at + column + j], value[j]);
  }
  sum = simd_sum(sum);
  for (uint j = 0; j < 4; ++j) {
    float v = simd_sum(value[j]);
    if (lane == j)
      out[head * 256 + column + j] = B(v / sum) *
          gate_probability(query[head * 512 + 256 + column + j]);
  }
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

template <bool V_Q8>
inline void attention_append_q8_impl(device const B *k, device const B *v,
                                     device const B *qk, device const int *pos,
                                     device uchar *keys, device uchar *values,
                                     device B *index, device int *positions,
                                     constant uint *p, uint3 g, uint tid) {
  uint row = g.x, kv = g.y;
  if (row >= p[1])
    return;
  uint src_idx = (row * 2u + kv) * 256u + tid;
  float fk = float(k[src_idx]);
  float fv = float(v[src_idx]);

  // K in Q8_0 (group-32, 272 B/head/pos).
  float ak = simd_max(fabs(fk));
  float sk = ak > 0.f ? ak * (1.f / 127.f) : 0.f;
  float invk = ak > 0.f ? 127.f / ak : 0.f;
  ulong k_off = (ulong(kv) * ulong(p[2]) + ulong(p[0] + row)) * KV_Q8_ROW_BYTES;
  ((device int8_t *)(keys + k_off))[tid] = kv_q8_encode(fk, invk);
  if ((tid & 31u) == 0u)
    *(device half *)(keys + k_off + 256u + (tid >> 5) * 2u) = half(sk);

  if constexpr (V_Q8) {
    float av = simd_max(fabs(fv));
    float sv = av > 0.f ? av * (1.f / 127.f) : 0.f;
    float invv = av > 0.f ? 127.f / av : 0.f;
    ((device int8_t *)(values + k_off))[tid] = kv_q8_encode(fv, invv);
    if ((tid & 31u) == 0u)
      *(device half *)(values + k_off + 256u + (tid >> 5) * 2u) = half(sv);
  } else {
    uint grp = tid >> 4, e = tid & 15u;
    float av = fabs(fv);
    av = max(av, simd_shuffle_xor(av, 8));
    av = max(av, simd_shuffle_xor(av, 4));
    av = max(av, simd_shuffle_xor(av, 2));
    av = max(av, simd_shuffle_xor(av, 1));
    float sv = av > 0.f ? av / 6.f : 0.f;
    float invv = av > 0.f ? 6.f / av : 0.f;
    uint cv = nvfp4_encode(fv, invv) << ((e & 7u) * 4u);
    cv |= simd_shuffle_xor(cv, 1);
    cv |= simd_shuffle_xor(cv, 2);
    cv |= simd_shuffle_xor(cv, 4);
    ulong v_off = (ulong(kv) * ulong(p[2]) + ulong(p[0] + row)) * NVFP4_ROW_BYTES;
    if ((e & 7u) == 0u)
      *(device uint *)(values + v_off + (grp * 2u + (e >> 3)) * 4u) = cv;
    if (e == 0u)
      *(device half *)(values + v_off + 128u + grp * 2u) = half(sv);
  }
  if (kv == 0u) {
    if (tid < 128u)
      index[(p[0] + row) * 128u + tid] = qk[row * p[3] + p[3] - 128u + tid];
    if (tid == 0u)
      positions[p[0] + row] = pos[row];
  }
}

kernel void attention_append_q8(device const B *k, device const B *v,
                                device const B *qk, device const int *pos,
                                device uchar *keys, device uchar *values,
                                device B *index, device int *positions,
                                PARAM, GROUP, uint tid [[thread_index_in_threadgroup]]) {
  attention_append_q8_impl<true>(k, v, qk, pos, keys, values, index, positions, p, g, tid);
}

kernel void attention_append_k8v4(device const B *k, device const B *v,
                                  device const B *qk, device const int *pos,
                                  device uchar *keys, device uchar *values,
                                  device B *index, device int *positions,
                                  PARAM, GROUP, uint tid [[thread_index_in_threadgroup]]) {
  attention_append_q8_impl<false>(k, v, qk, pos, keys, values, index, positions, p, g, tid);
}

// One-pass short dense decode attention over Q8_0 or K8+V4 KV cache (< 1024 keys).
template <bool K_Q8, bool V_Q8>
inline void attention_dense_vector_quant(device const B *q, device const uchar *k,
                                         device const uchar *v, device const B *qgate,
                                         device B *out, constant uint *p, uint3 g,
                                         uint lane, uint sg,
                                         threadgroup float (&peaks)[32],
                                         threadgroup float (&sums)[32],
                                         threadgroup float (&transpose)[32 * 32]) {
  constexpr ulong K_BYTES = K_Q8 ? KV_Q8_ROW_BYTES : NVFP4_ROW_BYTES;
  constexpr ulong V_BYTES = V_Q8 ? KV_Q8_ROW_BYTES : NVFP4_ROW_BYTES;
  uint head = g.y * 16u + g.x, column = lane * 8u, grp = lane >> 1;
  uint end = p[0] + g.y + 1u;
  float4 qa = float4(*(device const bfloat4 *)(q + head * 256u + column)) * 0.0625f;
  float4 qb = float4(*(device const bfloat4 *)(q + head * 256u + column + 4u)) * 0.0625f;
  float4 numa = 0, numb = 0;
  float peak = -FLT_MAX, sum = 0;
  ulong k_base = ulong(g.x >> 3) * ulong(p[1]) * K_BYTES;
  ulong v_base = ulong(g.x >> 3) * ulong(p[1]) * V_BYTES;
  for (uint pos = sg; pos < end; pos += 32u) {
    float4 ka, kb, va, vb;
    if constexpr (K_Q8) {
      kv_q8_decode8_f32(k + k_base + ulong(pos) * K_BYTES, lane, 256u, ka, kb);
    } else {
      ulong row_off = k_base + ulong(pos) * K_BYTES;
      nvfp4_decode8_f32(*(device const uint *)(k + row_off + lane * 4u),
                        float(*(device const half *)(k + row_off + 128u + grp * 2u)), ka, kb);
    }
    if constexpr (V_Q8) {
      kv_q8_decode8_f32(v + v_base + ulong(pos) * V_BYTES, lane, 256u, va, vb);
    } else {
      ulong row_off = v_base + ulong(pos) * V_BYTES;
      nvfp4_decode8_f32(*(device const uint *)(v + row_off + lane * 4u),
                        float(*(device const half *)(v + row_off + 128u + grp * 2u)), va, vb);
    }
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

kernel void attention_dense_vector_q4(device const B *q, device const uchar *k,
                                      device const uchar *v,
                                      device const B *qgate, device B *out,
                                      PARAM, GROUP, LANE,
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float peaks[32], sums[32], transpose[32 * 32];
  attention_dense_vector_quant<false, false>(q, k, v, qgate, out, p, g, lane, sg,
                                             peaks, sums, transpose);
}

kernel void attention_dense_vector_q8(device const B *q, device const uchar *k,
                                      device const uchar *v,
                                      device const B *qgate, device B *out,
                                      PARAM, GROUP, LANE,
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float peaks[32], sums[32], transpose[32 * 32];
  attention_dense_vector_quant<true, true>(q, k, v, qgate, out, p, g, lane, sg,
                                           peaks, sums, transpose);
}

kernel void attention_dense_vector_k8v4(device const B *q, device const uchar *k,
                                        device const uchar *v,
                                        device const B *qgate, device B *out,
                                        PARAM, GROUP, LANE,
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float peaks[32], sums[32], transpose[32 * 32];
  attention_dense_vector_quant<true, false>(q, k, v, qgate, out, p, g, lane, sg,
                                            peaks, sums, transpose);
}

#ifndef QD_MMA_TILES
// Fast prefill sparse NAX attention over quantized KV caches + fused SiLU gate.
// Grid: (rows, 2, 1), width 64 (2 simdgroups, 128 output channels each).
template <bool K_Q8, bool V_Q8>
inline void attention_selected_fast_quant(device const B *query,
                                          device const uchar *keys,
                                          device const uchar *values,
                                          device const uint *selected,
                                          device const B *qgate, device B *out,
                                          constant uint *p, uint3 g, uint lane,
                                          uint half_dim,
                                          threadgroup float (&exchange)[2][2][32][8]) {
  constexpr ulong K_BYTES = K_Q8 ? KV_Q8_ROW_BYTES : NVFP4_ROW_BYTES;
  constexpr ulong V_BYTES = V_Q8 ? KV_Q8_ROW_BYTES : NVFP4_ROW_BYTES;
  constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
  constexpr auto qt = matmul2d_descriptor(16, 32, 32, false, true, true, mode);
  constexpr auto vt = matmul2d_descriptor(16, 32, 32, false, false, true, mode);
  QD_TILE(qt, 32, true) dots;
  QD_TILE(vt, 32, false) weighted;
  auto q = dots.get_left_input_cooperative_tensor<half, half, float>();
  auto k = dots.get_right_input_cooperative_tensor<half, half, float>();
  auto w = weighted.get_left_input_cooperative_tensor<half, half, float>();
  auto v = weighted.get_right_input_cooperative_tensor<half, half, float>();
  auto score = mpp_accumulator(dots, q, k);
  using Acc = decltype(mpp_accumulator(weighted, w, v));
  vec<float, 8> acc[4] = {};
  uint head = fragment_row(lane), col = fragment_column(lane), row = g.x,
       kv = g.y;
  uint end = p[0] + row + 1u, complete = end >> 2, kept = min(complete, 512u),
       total = p[0] + p[1];
  uint stride = p[2] ? p[2] : total;
  uint visible = 4u * kept + (end & 3u);
  uint ch_base = half_dim * 128u + 2u * col;
  device const B *qbase = query + ((row * 2u + kv) * 8u + head) * 256u + ch_base;
  device const uchar *kbase = keys + ulong(kv) * ulong(stride) * K_BYTES;
  device const uchar *vbase = values + ulong(kv) * ulong(stride) * V_BYTES;

  vec<half, 8> qreg[4];
#pragma clang loop unroll(full)
  for (uint d = 0; d < 4u; ++d) {
    vec<B, 8> qb = *(device const vec<B, 8> *)(qbase + d * 32u);
    qreg[d] = vec<half, 8>(half(qb[0]), half(qb[1]), half(qb[2]), half(qb[3]),
                           half(qb[4]), half(qb[5]), half(qb[6]), half(qb[7]));
  }

  float largest = -INFINITY, denom = 0.f;
  uint step = 0u;
  for (uint first = 0u; first < visible; first += 32u, ++step) {
    bool full_tile = first + 32u <= visible;
    ulong k_off[4], v_off[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
      uint ordinal = first + i * 8u + head, b = ordinal >> 2;
      uint token = b < kept ? 4u * selected[row * 512u + b] + (ordinal & 3u)
                            : min(end - 1u, 4u * complete + (ordinal & 3u));
      k_off[i] = ulong(token) * K_BYTES;
      v_off[i] = ulong(token) * V_BYTES;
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
        device const uchar *kr = kbase + k_off[r];
        vec<half, 8> b = K_Q8
            ? kv_q8_load8_h(kr, ch, 256u)
            : nvfp4_decode8_h(*(device const uint *)(kr + woff),
                              *(device const half *)(kr + soff));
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
          (full_tile || first + (j >> 2) * 16u + col + (j & 3u) < visible)
              ? logit : -INFINITY;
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
      for (uint t = 0; t < 4u; ++t)
        acc[t] *= adjust;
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
        device const uchar *vr0 = vbase + v_off[r];
        device const uchar *vr1 = vbase + v_off[2u + r];
        vec<half, 8> d0 = V_Q8
            ? kv_q8_load8_h(vr0, ch, 256u)
            : nvfp4_decode8_h(*(device const uint *)(vr0 + woff),
                              *(device const half *)(vr0 + soff));
        vec<half, 8> d1 = V_Q8
            ? kv_q8_load8_h(vr1, ch, 256u)
            : nvfp4_decode8_h(*(device const uint *)(vr1 + woff),
                              *(device const half *)(vr1 + soff));
#pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
          uint pos = (j >> 2) * 8u + r * 4u + (j & 3u);
          v[pos] = d0[j];
          v[16u + pos] = d1[j];
        }
      }
      Acc tile;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8u; ++j) {
        uint at = (j >> 2) * 8u + (j & 3u);
        tile[at] = acc[t][j];
        tile[at + 4u] = 0.f;
      }
      weighted.run(w, v, tile);
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8u; ++j)
        acc[t][j] = tile[(j >> 2) * 8u + (j & 3u)];
    }
  }
  float inv_denom = 1.f / denom;
  uint head_idx = (row * 2u + kv) * 8u + head;
  uint gbase = head_idx * 512u + 256u + ch_base;
  uint obase = head_idx * 256u + ch_base;
#pragma clang loop unroll(full)
  for (uint t = 0; t < 4u; ++t)
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j) {
      uint ch = 32u * t + j;
      out[obase + ch] =
          B(acc[t][j] * inv_denom) * gate_probability(qgate[gbase + ch]);
    }
}

kernel void attention_selected_fast_q4(device const B *query,
                                       device const uchar *keys,
                                       device const uchar *values,
                                       device const uint *selected,
                                       device const B *qgate, device B *out,
                                       PARAM, GROUP, LANE,
                                       uint half_dim
                                       [[simdgroup_index_in_threadgroup]]) {
  threadgroup float exchange[2][2][32][8];
  attention_selected_fast_quant<false, false>(query, keys, values, selected,
                                              qgate, out, p, g, lane, half_dim,
                                              exchange);
}

kernel void attention_selected_fast_q8(device const B *query,
                                       device const uchar *keys,
                                       device const uchar *values,
                                       device const uint *selected,
                                       device const B *qgate, device B *out,
                                       PARAM, GROUP, LANE,
                                       uint half_dim
                                       [[simdgroup_index_in_threadgroup]]) {
  threadgroup float exchange[2][2][32][8];
  attention_selected_fast_quant<true, true>(query, keys, values, selected,
                                            qgate, out, p, g, lane, half_dim,
                                            exchange);
}

kernel void attention_selected_fast_k8v4(device const B *query,
                                         device const uchar *keys,
                                         device const uchar *values,
                                         device const uint *selected,
                                         device const B *qgate, device B *out,
                                         PARAM, GROUP, LANE,
                                         uint half_dim
                                         [[simdgroup_index_in_threadgroup]]) {
  threadgroup float exchange[2][2][32][8];
  attention_selected_fast_quant<true, false>(query, keys, values, selected,
                                             qgate, out, p, g, lane, half_dim,
                                             exchange);
}
#endif
