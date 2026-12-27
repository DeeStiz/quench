#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;
#include "file_affine.h"
typedef bfloat B;
#define GLOBAL uint i [[thread_position_in_grid]]
#define GROUP uint3 g [[threadgroup_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]
#define PARAM constant uint *p [[buffer(15)]]
inline float rounded_bf(float value) {
  uint bits = as_type<uint>(value);
  return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}
#include "bf16_gate.h"
inline float logistic(float x) { return 1.f / (1.f + exp(-x)); }

// Materialize affine groups as part of the timed graph. Each thread expands one
// packed word. The source checkpoint stores the low-order code first.
kernel void affine(device const FileWord *codes, device const FileBF16 *scale,
                   device const FileBF16 *bias, device B *y, PARAM, GLOBAL) {
  if (i >= p[0])
    return;
  uint bits = p[1], per = 32 / bits, group = i * per / p[2], v = codes[i],
       mask = (1u << bits) - 1;
  for (uint j = 0; j < per; j++) {
    y[i * per + j] =
        B(fma(float(v & mask), float(scale[group]), float(bias[group])));
    v >>= bits;
  }
}

// The expert-grouped input has whole 32-row tiles. One lookup assigns a tile
// to its expert. The dense variant uses the same tensor operation at offset 0.
kernel void projection(device const B *x, device const B *w, device B *y,
                       device const uint *owner, device const uint *valid, PARAM, GROUP) {
  uint k = p[0], n = p[1], m = p[2], expert = 0;
  if (p[3]) {
    if (g.y * 32 >= valid[0])
      return;
    expert = owner[g.y];
  }
  using shape = dextents<int, 2>;
  tensor<device B, shape, tensor_inline> lhs(const_cast<device B *>(x), shape(k, m));
  tensor<device B, shape, tensor_inline> rhs(const_cast<device B *>(w) + ulong(expert) * k * n,
                                             shape(k, n));
  tensor<device B, shape, tensor_inline> dst(y, shape(n, m));
  constexpr auto spec =
      matmul2d_descriptor(32, 32, int(dynamic_extent), false, true);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto a = lhs.slice(0, g.y * 32);
  auto b = rhs.slice(0, g.x * 32);
  auto c = dst.slice(g.x * 32, g.y * 32);
  op.run(a, b, c);
}

// A wider output tile amortizes the full-K projection over repeated rows.
kernel void projection_wide(device const B *x, device const B *w, device B *y, PARAM,
                            GROUP) {
  using shape = dextents<int, 2>;
  tensor<device B, shape, tensor_inline> a(const_cast<device B *>(x), shape(p[0], p[2])),
      b(const_cast<device B *>(w), shape(p[0], p[1]));
  tensor<device B, shape, tensor_inline> c(y, shape(p[1], p[2]));
  constexpr auto spec =
      matmul2d_descriptor(64, 64, int(dynamic_extent), false, true);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto lhs = a.slice(0, g.y * 64);
  auto rhs = b.slice(0, g.x * 64);
  auto dst = c.slice(g.x * 64, g.y * 64);
  op.run(lhs, rhs, dst);
}

kernel void affine_q8_vec(device const FileWord *codes,
                          device const FileBF16 *scale,
                          device const FileBF16 *bias, device B *y, PARAM,
                          GLOBAL) {
  if (i >= p[0])
    return;
  uint group = (i * 4) >> ctz(p[1]), v = codes[i];
  float s = float(scale[group]), b = float(bias[group]);
  *(device bfloat4 *)(y + i * 4) = bfloat4(
      B(fma(float(v & 255), s, b)), B(fma(float((v >> 8) & 255), s, b)),
      B(fma(float((v >> 16) & 255), s, b)), B(fma(float(v >> 24), s, b)));
}

kernel void projection_128x64(device const B *x, device const B *w, device B *y,
                              PARAM, GROUP) {
  using shape = dextents<int, 2>;
  tensor<device B, shape, tensor_inline> a(const_cast<device B *>(x),
                                           shape(p[0], p[2])),
      b(const_cast<device B *>(w), shape(p[0], p[1]));
  tensor<device B, shape, tensor_inline> c(y, shape(p[1], p[2]));
  constexpr auto spec =
      matmul2d_descriptor(128, 64, int(dynamic_extent), false, true);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto lhs = a.slice(0, g.y * 128);
  auto rhs = b.slice(0, g.x * 64);
  auto dst = c.slice(g.x * 64, g.y * 128);
  op.run(lhs, rhs, dst);
}

// A small output grid can leave most of the GPU idle. Use one SIMD group
// per 16-row tile or two per 32-row tile without splitting the reduction.
template <int Rows, int Columns, typename Scope>
inline void narrow_product(device const B *x, device const B *w, device B *y,
                           constant uint *p, uint3 g) {
  using shape = dextents<int, 2>;
  tensor<device B, shape, tensor_inline> a(const_cast<device B *>(x),
                                           shape(p[0], p[2])),
      b(const_cast<device B *>(w), shape(p[0], p[1]));
  tensor<device B, shape, tensor_inline> c(y, shape(p[1], p[2]));
  constexpr auto spec =
      matmul2d_descriptor(Rows, Columns, int(dynamic_extent), false, true);
  matmul2d<spec, Scope> op;
  auto lhs = a.slice(0, g.y * Rows);
  auto rhs = b.slice(0, g.x * Columns);
  auto dst = c.slice(g.x * Columns, g.y * Rows);
  op.run(lhs, rhs, dst);
}

kernel void projection_16x16(device const B *x, device const B *w, device B *y,
                             PARAM, GROUP) {
  narrow_product<16, 16, execution_simdgroup>(x, w, y, p, g);
}

kernel void projection_16x32(device const B *x, device const B *w, device B *y,
                             PARAM, GROUP) {
  narrow_product<16, 32, execution_simdgroup>(x, w, y, p, g);
}

kernel void projection_32x64(device const B *x, device const B *w, device B *y,
                             PARAM, GROUP) {
  narrow_product<32, 64, execution_simdgroups<2>>(x, w, y, p, g);
}

// Skinny injection and shared-expert gates have fewer than 32 output channels.
kernel void skinny(device const B *x, device const B *w, device B *y, PARAM,
                   GROUP, LANE) {
  float sum = 0;
  for (uint j = lane; j < p[0]; j += 32)
    sum = fma(float(x[g.y * p[0] + j]), float(w[g.x * p[0] + j]), sum);
  sum = simd_sum(sum);
  if (!lane)
    y[g.y * p[1] + g.x] = B(sum);
}

kernel void residual_write(device const B *x, device const B *branch,
                           device const B *gate, device B *y, PARAM, GLOBAL) {
  if (i >= p[0] * 8192)
    return;
  uint row = i / 8192, stream = (i / 2048) % 4;
  y[i] = B(float(x[i]) + rounded_bf(float(branch[row * 2048 + i % 2048]) *
                                    float(gate[row * 4 + stream])));
}
kernel void hc_norm(device const B *x, device const B *weight, device B *y,
                    PARAM, GROUP, LANE, uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  uint base = g.x * 2048;
  float sum = 0;
  for (uint j = tid; j < 2048; j += 256) {
    float v = x[base + j];
    sum = fma(v, v, sum);
  }
  sum = simd_sum(sum);
  if (!lane)
    partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0;
  for (uint j = 0; j < 8; j++)
    sum += partial[j];
  float ms = sum / 2048.f + 1e-6f;
  float inv = precise::rsqrt(ms);
  for (uint j = tid; j < 2048; j += 256)
    y[base + j] =
        B(float(x[base + j]) * inv * (1.f + float(weight[(base + j) % 8192])));
}
// residual_write followed by hc_norm for rows above eight: each threadgroup
// writes one row's 2,048-value stream of the merged residual and normalizes
// it with the values it just computed. p: rows.
kernel void hc_merge_norm(device const B *x, device const B *branch,
                          device const B *gate, device const B *weight,
                          device B *merged, device B *y, GROUP, LANE,
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  uint base = g.x * 2048, row = g.x / 4, stream = g.x % 4;
  float gain = float(gate[row * 4 + stream]);
  B values[8];
  float sum = 0;
  for (uint t = 0; t < 8; t++) {
    uint j = tid + t * 256;
    B v = B(float(x[base + j]) +
            rounded_bf(float(branch[row * 2048 + j]) * gain));
    merged[base + j] = v;
    values[t] = v;
    float f = v;
    sum = fma(f, f, sum);
  }
  sum = simd_sum(sum);
  if (!lane)
    partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0;
  for (uint j = 0; j < 8; j++)
    sum += partial[j];
  float ms = sum / 2048.f + 1e-6f;
  float inv = precise::rsqrt(ms);
  for (uint t = 0; t < 8; t++) {
    uint j = tid + t * 256;
    y[base + j] =
        B(float(values[t]) * inv * (1.f + float(weight[(base + j) % 8192])));
  }
}
kernel void hc_low(device const B *x, device B *y, PARAM, GLOBAL) {
  if (i < p[0])
    y[i] = (x[i] * B(.25f)) * gate_probability(x[i] * B(.25f));
}
kernel void hc_combine(device const B *mix, device const B *norm, device B *y,
                       PARAM, GLOBAL) {
  if (i >= p[0] * 2048)
    return;
  uint base = i / 2048 * 8192 + i % 2048;
  B sum = B(0);
  for (uint s = 0; s < 4; s++) {
    uint idx = base + s * 2048;
    sum = B(sum + B(B(logistic(float(mix[idx]))) * norm[idx]));
  }
  y[i] = B(sum * .25f);
}
kernel void hc_injection(device const B *x, device B *y, PARAM, GLOBAL) {
  if (i < p[0])
    y[i] = B(2.f * logistic(float(x[i]) * .25f));
}

kernel void clear_counts(device atomic_uint *count, GLOBAL) {
  if (i < 256)
    atomic_store_explicit(count + i, 0u, memory_order_relaxed);
}
// Softmax, top eight and within-expert offsets. Stable higher index breaks
// exact ties.
// The one-token router accumulates four adjacent products per lane before
// advancing by 128. A one-ULP logit shift can change a selected BF16 score.
// Router logits in pinned MLX's order: gemv for one row; for more, its wide
// GEMV (unroll 8), where each of k_lanes lanes adds eight four-element dots per
// pass and the passes in turn, with 16 lanes from six rows (over 64 outputs).
kernel void moe_router_vector(device const B *x, device const B *w, device B *out,
                              PARAM, GROUP, LANE,
                              uint3 groups [[threadgroups_per_grid]]) {
  device const B *xr = x + g.y * p[0], *wr = w + g.x * p[0];
  float sum = 0;
  ushort k_lanes = 32;
  if (groups.y == 1) {
    for (uint block = 0; block < p[0]; block += 128) {
      uint first = block + 4 * lane;
      for (uint j = 0; j < 4; ++j)
        sum = fma(float(xr[first + j]), float(wr[first + j]), sum);
    }
  } else {
    k_lanes = groups.y >= 6 && p[1] > 64 ? 16 : 32;
    uint owner = lane % k_lanes;
    for (uint base = 0; base < p[0] / 4; base += k_lanes * 8) {
      float pass = 0;
      for (uint i = 0; i < 8; ++i) {
        uint e = (base + i * k_lanes + owner) * 4;
        float dot = float(wr[e]) * float(xr[e]);
        for (uint j = 1; j < 4; ++j) dot += float(wr[e + j]) * float(xr[e + j]);
        pass += dot;
      }
      sum += pass;
    }
  }
  for (ushort stride = k_lanes / 2; stride; stride >>= 1)
    sum += simd_shuffle_down(sum, stride);
  if (lane == 0) out[g.y * p[1] + g.x] = B(sum);
}

template <bool count>
inline void route_selected(device const B *logits, device uint *ids, device B *weights,
                           device uint *ordinal, device atomic_uint *counts, constant uint *p,
                           uint row, uint lane) {
  float v[8], mx = -INFINITY, sum = 0;
  uint selected[8], keys[8];
  float prob[8];
  bool grouped = p[0] > 1;
  for (uint j = 0; j < 8; j++) {
    uint offset = grouped ? (j / 4) * 128 + 4 * lane + j % 4 : j * 32 + lane;
    v[j] = float(logits[row * 256 + offset]);
    keys[j] = offset;
    mx = max(mx, v[j]);
  }
  mx = simd_max(mx);
  if (grouped) {
    // Match MLX's two SIMD groups of four contiguous logits per thread.
    // Keep the exponentials in registers for the final scaling.
    for (uint part = 0; part < 2; part++) {
      float local = 0;
      for (uint i = 0; i < 4; i++) {
        uint j = part * 4 + i;
        v[j] = fast::exp(v[j] - mx);
        local += v[j];
      }
      sum += simd_sum(local);
    }
    float inv = 1 / sum;
    for (uint j = 0; j < 8; j++)
      v[j] = float(B(v[j] * inv));
  } else {
    for (uint j = 0; j < 8; j++) {
      v[j] = exp(v[j] - mx);
      sum += v[j];
    }
    sum = simd_sum(sum);
    for (uint j = 0; j < 8; j++)
      v[j] = float(B(v[j] / sum));
  }
  // Nonnegative BF16 scores sort as unsigned bits. The low 16 bits
  // of their float representation are clear. Use eight for the expert
  // ID so one SIMD maximum also selects the higher ID on ties.
  for (uint j = 0; j < 8; j++) {
    keys[j] = v[j] >= 0 ? (as_type<uint>(v[j]) | keys[j]) : 0u;
  }
  float total = 0;
  for (uint r = 0; r < 8; r++) {
    uint best = 0;
    for (uint j = 0; j < 8; j++)
      best = max(best, keys[j]);
    uint pick = simd_max(best);
    // A zero probability at ID zero ranks last even if every score
    // ties. Reuse zero for a removed or unordered entry.
    float winning = pick ? as_type<float>(pick & 0xffff0000u) : -1.f;
    for (uint j = 0; j < 8; j++)
      if (keys[j] == pick)
        keys[j] = 0;
    selected[7 - r] = pick & 255u;
    prob[7 - r] = winning;
    total += winning;
  }
  B rounded_total = B(0);
  for (uint j = 0; j < 8; j++)
    rounded_total += B(prob[j]);
  if (lane < 8) {
    uint pos = row * 8 + lane, slot = p[0] <= 8 ? 7 - lane : lane,
         expert = selected[slot];
    ids[pos] = expert;
    weights[pos] = (p[0] <= 8 ? B(prob[slot] * (1.f / total))
                              : B(prob[slot] / float(rounded_total)));
    if (count) ordinal[pos] =
        atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
  }
}
kernel void route(device const B *logits, device uint *ids, device B *weights,
                  device uint *ordinal, device atomic_uint *counts, PARAM,
                  GROUP, LANE) {
  route_selected<true>(logits, ids, weights, ordinal, counts, p, g.x, lane);
}
kernel void route_one(device const B *logits, device uint *ids, device B *weights, PARAM, LANE) {
  route_selected<false>(logits, ids, weights, nullptr, nullptr, p, 0, lane);
}
kernel void route_rows(device const B *logits, device uint *ids, device B *weights, PARAM, GROUP, LANE) {
  route_selected<false>(logits, ids, weights, nullptr, nullptr, p, g.x, lane);
}
#include "expert_runs.h"

kernel void expert_offsets32_parallel(
    device const uint *counts, device uint *base, device uint *owner,
    device uint *total, device uint *runs, GLOBAL, LANE) {
  threadgroup uint2 offsets[8];
  base[i] = build_expert_runs<32>(counts[i], owner, total, runs, i, lane, offsets);
}
kernel void tq_expert_offsets(
    device const uint *counts, device uint *base, device uint *owner,
    device uint *total, device uint *runs, GLOBAL, LANE) {
  threadgroup uint2 offsets[8];
  base[i] = build_expert_runs<8>(counts[i], owner, total, runs, i, lane, offsets);
}
kernel void expert_offsets16_parallel(
    device const uint *counts, device uint *base, device uint *owner,
    device uint *total, device uint *runs, GLOBAL, LANE) {
  threadgroup uint2 offsets[8];
  base[i] = build_expert_runs<16>(counts[i], owner, total, runs, i, lane, offsets);
}

// The dual GLU can gather the original activation rows directly. Record
// both directions of the permutation without materializing eight copies.
// p: number of routes, rows per tile (16 or 32).
kernel void expert_row_map(device const uint *ids, device const uint *ordinal,
                           device const uint *base, device const uint *counts,
                           device uint *source, device uint *inverse, PARAM, GLOBAL) {
  if (i >= p[0])
    return;
  uint e = ids[i], rank = ordinal[i], pos = base[e] + rank;
  inverse[i] = pos;
  source[pos] = i / 8;
  // Padded rows run the same matrix instructions, but never reach scatter.
  // The last route owns the padding up to the next aligned expert base.
  if (rank + 1 == counts[e])
    for (uint j = pos + 1; (j & (p[1] - 1)) != 0; ++j)
      source[j] = 0;
}
kernel void pack_tokens(device const B *x, device const uint *ids,
                        device const uint *ordinal, device const uint *base,
                        device B *packed, device uint *inverse, GROUP, LANE) {
  uint tag = g.x, pos = base[ids[tag]] + ordinal[tag];
  if (!lane)
    inverse[tag] = pos;
  // Both rows start in aligned activation buffers. Copy eight BF16 values
  // per lane at a time, keeping the inverse index in units of rows.
  using Eight = vec<B, 8>;
  for (uint j = lane; j < 256; j += 32)
    ((device Eight *)packed)[pos * 256 + j] =
        ((device const Eight *)x)[tag / 8 * 256 + j];
}
kernel void swiglu(device const B *gate, device const B *up, device B *y, PARAM,
                   GLOBAL) {
  if (i < p[0])
    y[i] = B(gate[i] * gate_probability(gate[i])) * up[i];
}
kernel void moe_scatter(device const B *expert, device const uint *inverse,
                        device const B *weights, device const B *shared,
                        device const B *shared_gate, device B *y, PARAM,
                        GLOBAL) {
  if (i >= p[0] * 2048)
    return;
  uint row = i / 2048, d = i % 2048;
  float sum = 0;
  for (uint r = 0; r < 8; r++) {
    uint tag = row * 8 + r;
    float value = float(expert[inverse[tag] * 2048 + d]) * float(weights[tag]);
    sum = p[0] <= 8 ? float(B(B(sum) + B(value))) : sum + value;
  }
  B sh = B(float(shared[i]) * float(gate_probability(shared_gate[row])));
  y[i] = B(float(B(sum)) + float(sh));
}
static inline float affine_dot(device const B *x, device const FileWord *code,
                               device const FileBF16 *scale, device const FileBF16 *bias,
                               uint k, uint n, uint bits, uint group, uint row,
                               uint base, uint lane) {
  uint per = 32 / bits;
  float sum = 0;
  if (k % 512 == 0 && n % 8 == 0) {
    // The fast QMV assigns two packed words to each lane, accumulating the
    // activation sum separately for the affine bias before the SIMD reduction.
    uint width = 2 * per;
    for (uint start = lane * width; start < k; start += 32 * width) {
      float dot = 0.f, total = 0.f;
      for (uint word_id = 0; word_id < 2; ++word_id) {
        uint word = code[(base + start) / per + word_id];
        for (uint part = 0; part < per; part += 4) {
          float values[4];
          for (uint j = 0; j < 4; ++j)
            values[j] = float(x[row * k + start + word_id * per + part + j]);
          if (bits == 8) {
            for (uint j = 0; j < 4; ++j) {
              total += values[j];
              dot = fma(values[j], float((word >> (8 * j)) & 255), dot);
            }
          } else {
            float packed_dot = values[0] * float((word >> (4 * part)) & 15);
            for (uint j = 1; j < 4; ++j)
              packed_dot = fma(values[j], float((word >> (4 * (part + j))) & 15), packed_dot);
            total += ((values[0] + values[1]) + values[2]) + values[3];
            dot += packed_dot;
          }
        }
      }
      uint gr = (base + start) / group;
      sum += fma(float(scale[gr]), dot, float(bias[gr]) * total);
    }
  } else {
    for (uint i = lane; i < k / per; i += 32) {
      uint word = code[base / per + i], gr = (base + per * i) / group;
      float sc = scale[gr], offset = bias[gr];
      for (uint j = 0; j < per; j++) {
        float w = fma(float(word & ((1u << bits) - 1)), sc, offset);
        sum = fma(float(x[row * k + per * i + j]), w, sum);
        word >>= bits;
      }
    }
  }
  return simd_sum(sum);
}
kernel void affine_vector(device const B *x, device const FileWord *code,
                          device const FileBF16 *scale, device const FileBF16 *bias,
                          device B *out, device const uint *ids,
                          device const uint *inverse, PARAM, GROUP, LANE) {
  uint k = p[0], n = p[1], bits = p[2], group = p[3];
  uint row = p[4] ? inverse[g.y] : g.y, e = p[4] ? ids[g.y] : 0;
  uint base = (e * n + g.x) * k;
  float sum = affine_dot(x, code, scale, bias, k, n, bits, group, row, base, lane);
  if (!lane) out[row * n + g.x] = B(sum);
}

// One-row decode QMV computing R adjacent output rows per simdgroup. Each row
// repeats affine_dot's fast-path arithmetic exactly: the same lane owns the
// same elements, and dot, activation total and sum update in the same order.
// Only the activation loads and their total are shared across the R rows.
template <uint BITS, uint R, bool single = false>
static inline void affine_rows_dot(device const B *x, device const FileWord *code,
                                   device const FileBF16 *scale, device const FileBF16 *bias,
                                   uint k, uint group, uint first, uint lane,
                                   thread float (&sum)[R]) {
  constexpr uint per = 32 / BITS, width = 2 * per;
  for (uint r = 0; r < R; ++r)
    sum[r] = 0;
  for (uint start = lane * width; start < k; start += 32 * width) {
    float v[width];
    float total = 0.f;
    for (uint word_id = 0; word_id < 2; ++word_id)
      for (uint part = 0; part < per; part += 4) {
        uint at = word_id * per + part;
        float4 xf = float4(*(device const bfloat4 *)(x + start + at));
        v[at] = xf.x; v[at + 1] = xf.y; v[at + 2] = xf.z; v[at + 3] = xf.w;
        if (BITS == 8) {
          total = (((total + xf.x) + xf.y) + xf.z) + xf.w;
        } else {
          total += ((xf.x + xf.y) + xf.z) + xf.w;
        }
      }
    for (uint r = 0; r < R; ++r) {
      uint base = (first + r) * k;
      float dot = 0.f;
      for (uint word_id = 0; word_id < 2; ++word_id) {
        uint word = code[(base + start) / per + word_id];
        for (uint part = 0; part < per; part += 4) {
          uint at = word_id * per + part;
          if (BITS == 8) {
            for (uint j = 0; j < 4; ++j)
              dot = fma(v[at + j], float((word >> (8 * j)) & 255), dot);
          } else {
            float packed_dot = v[at] * float((word >> (4 * part)) & 15);
            for (uint j = 1; j < 4; ++j)
              packed_dot = fma(v[at + j], float((word >> (4 * (part + j))) & 15), packed_dot);
            dot += packed_dot;
          }
        }
      }
      uint gr = (base + start) / group;
      sum[r] += fma(float(scale[gr]), dot, float(bias[gr]) * total);
    }
    if (single) break;
  }
}

// One thread per eight Q8 weights. Reassemble the original per-lane
// sequence before the SIMD sum. Launch 128 threads per output, k <= 4096.
kernel void affine_split_q8(device const B *x, device const FileWord *code,
                            device const FileBF16 *scale, device const FileBF16 *bias,
                            device B *out, PARAM, uint col [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], LANE) {
  threadgroup float part[512];
  uint k = p[0];
  for (uint i = tid; i < k / 8; i += 128) {
    float v[1];
    affine_rows_dot<8, 1, true>(x, code, scale, bias, k, p[3], col, i, v);
    part[i] = v[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) {
    float total = 0;
    for (uint i = lane; i < k / 8; i += 32)
      total += part[i];
    float z = simd_sum(total);
    if (!lane) out[col] = B(z);
  }
}

// p: k, n, bits, group. Requires k % 512 == 0 and n % (R * simdgroups) == 0.
template <uint BITS, uint R>
kernel void affine_vector_rows(device const B *x, device const FileWord *code,
                               device const FileBF16 *scale, device const FileBF16 *bias,
                               device B *out, PARAM,
                               uint g [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint sgs [[simdgroups_per_threadgroup]], LANE) {
  uint k = p[0], n = p[1], group = p[3];
  uint first = (g * sgs + sg) * R;
  if (first >= n)
    return;
  float sum[R];
  affine_rows_dot<BITS, R>(x, code, scale, bias, k, group, first, lane, sum);
  for (uint r = 0; r < R; ++r) {
    float value = simd_sum(sum[r]);
    if (!lane)
      out[first + r] = B(value);
  }
}
#define AFFINE_ROWS(BITS, R)                                                      \
  template [[host_name("affine_vector_rows_q" #BITS "_r" #R)]] kernel void        \
  affine_vector_rows<BITS, R>(device const B *, device const FileWord *,         \
                              device const FileBF16 *, device const FileBF16 *,  \
                              device B *, constant uint *, uint, uint, uint, uint);
AFFINE_ROWS(4, 1)
AFFINE_ROWS(4, 2)
AFFINE_ROWS(4, 4)
AFFINE_ROWS(4, 8)
AFFINE_ROWS(8, 1)
AFFINE_ROWS(8, 2)
AFFINE_ROWS(8, 4)
#undef AFFINE_ROWS

kernel void affine_vector_three(device const B *x, device const FileWord *code,
                                device const FileBF16 *scale, device const FileBF16 *bias,
                                device B *out, PARAM, GROUP, LANE) {
  uint k = p[0], n = p[1], bits = p[2], group = p[3], per = 32 / bits;
  uint base = g.x * k, width = 2 * per;
  float3 sum = 0;
  for (uint start = lane * width; start < k; start += 32 * width) {
    float3 dot = 0, total = 0;
    for (uint word_id = 0; word_id < 2; ++word_id) {
      uint word = code[(base + start) / per + word_id];
      for (uint part = 0; part < per; part += 4) {
        float3 v[4];
        for (uint j = 0; j < 4; ++j) {
          uint i = start + word_id * per + part + j;
          v[j] = float3(x[i], x[k + i], x[2 * k + i]);
        }
        if (bits == 8) {
          for (uint j = 0; j < 4; ++j) {
            total += v[j];
            dot = fma(v[j], float3((word >> (8 * j)) & 255), dot);
          }
        } else {
          float3 partial = v[0] * float((word >> (4 * part)) & 15);
          for (uint j = 1; j < 4; ++j)
            partial = fma(v[j], float3((word >> (4 * (part + j))) & 15), partial);
          total += ((v[0] + v[1]) + v[2]) + v[3];
          dot += partial;
        }
      }
    }
    uint gr = (base + start) / group;
    sum += fma(float3(float(scale[gr])), dot, float(bias[gr]) * total);
  }
  float a = simd_sum(sum.x), b = simd_sum(sum.y), c = simd_sum(sum.z);
  if (!lane) {
    out[g.x] = B(a);
    out[n + g.x] = B(b);
    out[2 * n + g.x] = B(c);
  }
}
// affine_vector_three with BITS a compile-time constant and R adjacent output
// rows per simdgroup (two simdgroups a threadgroup). Each output repeats
// affine_vector_three's arithmetic exactly: the same lane owns the same
// elements, and dot, activation total and sum update in the same order. Only
// the activation loads and their totals are shared across the R rows.
// p: k, n, bits, group. Requires n % (2 * R) == 0.
template <uint BITS, uint R>
kernel void affine_vector_three_rows(device const B *x, device const FileWord *code,
                                     device const FileBF16 *scale, device const FileBF16 *bias,
                                     device B *out, PARAM,
                                     uint g [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint sgs [[simdgroups_per_threadgroup]], LANE) {
  constexpr uint per = 32 / BITS, width = 2 * per;
  uint k = p[0], n = p[1], group = p[3];
  uint first = (g * sgs + sg) * R;
  if (first >= n)
    return;
  float3 sum[R];
  for (uint r = 0; r < R; ++r)
    sum[r] = 0;
  for (uint start = lane * width; start < k; start += 32 * width) {
    float3 v[width];
    float3 total = 0;
    for (uint word_id = 0; word_id < 2; ++word_id)
      for (uint part = 0; part < per; part += 4) {
        uint at = word_id * per + part;
        float4 x0 = float4(*(device const bfloat4 *)(x + start + at));
        float4 x1 = float4(*(device const bfloat4 *)(x + k + start + at));
        float4 x2 = float4(*(device const bfloat4 *)(x + 2 * k + start + at));
        v[at]     = float3(x0.x, x1.x, x2.x);
        v[at + 1] = float3(x0.y, x1.y, x2.y);
        v[at + 2] = float3(x0.z, x1.z, x2.z);
        v[at + 3] = float3(x0.w, x1.w, x2.w);
        if (BITS == 8) {
          for (uint j = 0; j < 4; ++j)
            total += v[at + j];
        } else {
          total += ((v[at] + v[at + 1]) + v[at + 2]) + v[at + 3];
        }
      }
    for (uint r = 0; r < R; ++r) {
      uint base = (first + r) * k;
      float3 dot = 0;
      for (uint word_id = 0; word_id < 2; ++word_id) {
        uint word = code[(base + start) / per + word_id];
        for (uint part = 0; part < per; part += 4) {
          uint at = word_id * per + part;
          if (BITS == 8) {
            for (uint j = 0; j < 4; ++j)
              dot = fma(v[at + j], float3((word >> (8 * j)) & 255), dot);
          } else {
            float3 partial = v[at] * float((word >> (4 * part)) & 15);
            for (uint j = 1; j < 4; ++j)
              partial = fma(v[at + j], float3((word >> (4 * (part + j))) & 15), partial);
            dot += partial;
          }
        }
      }
      uint gr = (base + start) / group;
      sum[r] += fma(float3(float(scale[gr])), dot, float(bias[gr]) * total);
    }
  }
  for (uint r = 0; r < R; ++r) {
    float a = simd_sum(sum[r].x), b = simd_sum(sum[r].y), c = simd_sum(sum[r].z);
    if (!lane) {
      out[first + r] = B(a);
      out[n + first + r] = B(b);
      out[2 * n + first + r] = B(c);
    }
  }
}
#define AFFINE_THREE(BITS, R)                                                     \
  template [[host_name("affine_vector_three_q" #BITS "_r" #R)]] kernel void       \
  affine_vector_three_rows<BITS, R>(device const B *, device const FileWord *,    \
                                    device const FileBF16 *, device const FileBF16 *, \
                                    device B *, constant uint *, uint, uint, uint, uint);
AFFINE_THREE(4, 1)
AFFINE_THREE(4, 2)
AFFINE_THREE(4, 4)
AFFINE_THREE(8, 1)
AFFINE_THREE(8, 2)
AFFINE_THREE(8, 4)
#undef AFFINE_THREE
// affine_vector_four and affine_vector_n<N> (4 to 8 rows) with BITS a
// compile-time constant and R adjacent output rows a simdgroup, two simdgroups
// a threadgroup. Each output repeats their arithmetic exactly (the same lane
// owns the same elements; dot, activation total and sum update in the same
// order); only the activation loads and totals are shared across the R rows.
// p: k, n, bits, group. Requires n % (2 * R) == 0.
template <uint BITS, uint R, uint N>
kernel void affine_vector_n_rows(device const B *x, device const FileWord *code,
                                 device const FileBF16 *scale, device const FileBF16 *bias,
                                 device B *out, PARAM,
                                 uint g [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint sgs [[simdgroups_per_threadgroup]], LANE) {
  constexpr uint per = 32 / BITS, width = 2 * per;
  uint k = p[0], n = p[1], group = p[3];
  uint first = (g * sgs + sg) * R;
  if (first >= n)
    return;
  float sum[R][N];
  for (uint r = 0; r < R; ++r)
    for (uint t = 0; t < N; ++t)
      sum[r][t] = 0;
  for (uint start = lane * width; start < k; start += 32 * width) {
    float v[width][N];
    float total[N];
    for (uint t = 0; t < N; ++t)
      total[t] = 0;
    for (uint word_id = 0; word_id < 2; ++word_id)
      for (uint part = 0; part < per; part += 4) {
        uint at = word_id * per + part;
        for (uint t = 0; t < N; ++t) {
          float4 xf = float4(*(device const bfloat4 *)(x + t * k + start + at));
          v[at][t] = xf.x; v[at + 1][t] = xf.y; v[at + 2][t] = xf.z; v[at + 3][t] = xf.w;
          if (BITS == 8) {
            total[t] = (((total[t] + xf.x) + xf.y) + xf.z) + xf.w;
          } else {
            total[t] += ((xf.x + xf.y) + xf.z) + xf.w;
          }
        }
      }
    for (uint r = 0; r < R; ++r) {
      uint base = (first + r) * k;
      float dot[N];
      for (uint t = 0; t < N; ++t)
        dot[t] = 0;
      for (uint word_id = 0; word_id < 2; ++word_id) {
        uint word = code[(base + start) / per + word_id];
        for (uint part = 0; part < per; part += 4) {
          uint at = word_id * per + part;
          for (uint t = 0; t < N; ++t) {
            if (BITS == 8) {
              for (uint j = 0; j < 4; ++j)
                dot[t] = fma(v[at + j][t], float((word >> (8 * j)) & 255), dot[t]);
            } else {
              float partial = v[at][t] * float((word >> (4 * part)) & 15);
              for (uint j = 1; j < 4; ++j)
                partial = fma(v[at + j][t], float((word >> (4 * (part + j))) & 15), partial);
              dot[t] += partial;
            }
          }
        }
      }
      uint gr = (base + start) / group;
      float s = float(scale[gr]), b = float(bias[gr]);
      for (uint t = 0; t < N; ++t)
        sum[r][t] += fma(s, dot[t], b * total[t]);
    }
  }
  for (uint r = 0; r < R; ++r)
    for (uint t = 0; t < N; ++t) {
      float value = simd_sum(sum[r][t]);
      if (!lane)
        out[t * n + first + r] = B(value);
    }
}
#define AFFINE_N_ROWS(NAME, BITS, R, N)                                          \
  template [[host_name(NAME "_q" #BITS "_r" #R)]] kernel void                     \
  affine_vector_n_rows<BITS, R, N>(device const B *, device const FileWord *,     \
                                   device const FileBF16 *, device const FileBF16 *, \
                                   device B *, constant uint *, uint, uint, uint, uint);
AFFINE_N_ROWS("affine_vector_n_2", 4, 2, 2) AFFINE_N_ROWS("affine_vector_n_2", 8, 2, 2)
AFFINE_N_ROWS("affine_vector_four", 4, 1, 4) AFFINE_N_ROWS("affine_vector_four", 4, 2, 4)
AFFINE_N_ROWS("affine_vector_four", 8, 1, 4) AFFINE_N_ROWS("affine_vector_four", 8, 2, 4)
AFFINE_N_ROWS("affine_vector_n_5", 4, 1, 5) AFFINE_N_ROWS("affine_vector_n_5", 4, 2, 5)
AFFINE_N_ROWS("affine_vector_n_5", 8, 1, 5) AFFINE_N_ROWS("affine_vector_n_5", 8, 2, 5)
AFFINE_N_ROWS("affine_vector_n_6", 4, 1, 6) AFFINE_N_ROWS("affine_vector_n_6", 4, 2, 6)
AFFINE_N_ROWS("affine_vector_n_6", 8, 1, 6) AFFINE_N_ROWS("affine_vector_n_6", 8, 2, 6)
AFFINE_N_ROWS("affine_vector_n_7", 4, 1, 7) AFFINE_N_ROWS("affine_vector_n_7", 4, 2, 7)
AFFINE_N_ROWS("affine_vector_n_7", 8, 1, 7) AFFINE_N_ROWS("affine_vector_n_7", 8, 2, 7)
AFFINE_N_ROWS("affine_vector_n_8", 4, 1, 8) AFFINE_N_ROWS("affine_vector_n_8", 4, 2, 8)
AFFINE_N_ROWS("affine_vector_n_8", 8, 1, 8) AFFINE_N_ROWS("affine_vector_n_8", 8, 2, 8)
#undef AFFINE_N_ROWS
kernel void affine_vector_four(device const B *x, device const FileWord *code,
                                device const FileBF16 *scale, device const FileBF16 *bias,
                                device B *out, PARAM, GROUP, LANE) {
  uint k = p[0], n = p[1], bits = p[2], group = p[3], per = 32 / bits;
  uint base = g.x * k, width = 2 * per;
  float4 sum = 0;
  for (uint start = lane * width; start < k; start += 32 * width) {
    float4 dot = 0, total = 0;
    for (uint word_id = 0; word_id < 2; ++word_id) {
      uint word = code[(base + start) / per + word_id];
      for (uint part = 0; part < per; part += 4) {
        float4 v[4];
        for (uint j = 0; j < 4; ++j) {
          uint i = start + word_id * per + part + j;
          v[j] = float4(x[i], x[k + i], x[2 * k + i], x[3 * k + i]);
        }
        if (bits == 8) {
          for (uint j = 0; j < 4; ++j) {
            total += v[j];
            dot = fma(v[j], float4((word >> (8 * j)) & 255), dot);
          }
        } else {
          float4 partial = v[0] * float((word >> (4 * part)) & 15);
          for (uint j = 1; j < 4; ++j)
            partial = fma(v[j], float4((word >> (4 * (part + j))) & 15), partial);
          total += ((v[0] + v[1]) + v[2]) + v[3];
          dot += partial;
        }
      }
    }
    uint gr = (base + start) / group;
    sum += fma(float4(float(scale[gr])), dot, float(bias[gr]) * total);
  }
  float a = simd_sum(sum.x), b = simd_sum(sum.y), c = simd_sum(sum.z), d = simd_sum(sum.w);
  if (!lane) {
    out[g.x] = B(a);
    out[n + g.x] = B(b);
    out[2 * n + g.x] = B(c);
    out[3 * n + g.x] = B(d);
  }
}
// affine_vector_four for N rows (5 to 8): each row's arithmetic is
// affine_vector_four's, so batched verification of up to eight rows gives
// every row the result of the three- and four-row kernels.
template <uint N>
kernel void affine_vector_n(device const B *x, device const FileWord *code,
                            device const FileBF16 *scale, device const FileBF16 *bias,
                            device B *out, PARAM, GROUP, LANE) {
  uint k = p[0], n = p[1], bits = p[2], group = p[3], per = 32 / bits;
  uint base = g.x * k, width = 2 * per;
  float sum[N];
  for (uint r = 0; r < N; ++r)
    sum[r] = 0;
  for (uint start = lane * width; start < k; start += 32 * width) {
    float dot[N], total[N];
    for (uint r = 0; r < N; ++r)
      dot[r] = total[r] = 0;
    for (uint word_id = 0; word_id < 2; ++word_id) {
      uint word = code[(base + start) / per + word_id];
      for (uint part = 0; part < per; part += 4) {
        float v[4][N];
        for (uint j = 0; j < 4; ++j) {
          uint i = start + word_id * per + part + j;
          for (uint r = 0; r < N; ++r)
            v[j][r] = x[r * k + i];
        }
        if (bits == 8) {
          for (uint j = 0; j < 4; ++j)
            for (uint r = 0; r < N; ++r) {
              total[r] += v[j][r];
              dot[r] = fma(v[j][r], float((word >> (8 * j)) & 255), dot[r]);
            }
        } else {
          for (uint r = 0; r < N; ++r) {
            float partial = v[0][r] * float((word >> (4 * part)) & 15);
            for (uint j = 1; j < 4; ++j)
              partial = fma(v[j][r], float((word >> (4 * (part + j))) & 15), partial);
            total[r] += ((v[0][r] + v[1][r]) + v[2][r]) + v[3][r];
            dot[r] += partial;
          }
        }
      }
    }
    uint gr = (base + start) / group;
    for (uint r = 0; r < N; ++r)
      sum[r] += fma(float(scale[gr]), dot[r], float(bias[gr]) * total[r]);
  }
  for (uint r = 0; r < N; ++r) {
    float value = simd_sum(sum[r]);
    if (!lane)
      out[r * n + g.x] = B(value);
  }
}
#define AFFINE_N(N)                                                            \
  template [[host_name("affine_vector_n_" #N)]] kernel void affine_vector_n<N>( \
      device const B *, device const FileWord *, device const FileBF16 *,     \
      device const FileBF16 *, device B *, constant uint *, uint3, uint);
AFFINE_N(5)
AFFINE_N(6)
AFFINE_N(7)
AFFINE_N(8)
#undef AFFINE_N

// The first eight rows are the selected experts in router order. Row eight
// is the shared expert. One SIMD group owns a projected output channel.

kernel void moe_one_glu(device const B *x,
                        device const FileWord *routed_gate,
                        device const FileBF16 *routed_gate_scales,
                        device const FileBF16 *routed_gate_biases,
                        device const FileWord *routed_up,
                        device const FileBF16 *routed_up_scales,
                        device const FileBF16 *routed_up_biases,
                        device const FileWord *shared_gate,
                        device const FileBF16 *shared_gate_scales,
                        device const FileBF16 *shared_gate_biases,
                        device const FileWord *shared_up,
                        device const FileBF16 *shared_up_scales,
                        device const FileBF16 *shared_up_biases,
                        device const uint *ids, device B *out, GROUP, LANE,
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  uint col = 4 * g.x + sg;
  uint row = g.z;
  x += row * 2048;
  ids += row * 8;
  out += row * 9 * 512;
  B gate, up;
  if (g.y < 8) {
    uint base = (ids[g.y] * 512 + col) * 2048;
    gate = B(affine_dot(x, routed_gate, routed_gate_scales, routed_gate_biases, 2048, 512, 4, 64, 0, base, lane));
    up = B(affine_dot(x, routed_up, routed_up_scales, routed_up_biases, 2048, 512, 4, 64, 0, base, lane));
  } else {
    uint base = col * 2048;
    gate = B(affine_dot(x, shared_gate, shared_gate_scales, shared_gate_biases, 2048, 512, 8, 128, 0, base, lane));
    up = B(affine_dot(x, shared_up, shared_up_scales, shared_up_biases, 2048, 512, 8, 128, 0, base, lane));
  }
  if (lane == 0) out[g.y * 512 + col] = B(gate * gate_probability(gate)) * up;
}

kernel void moe_one_down(device const B *x,
                         device const FileWord *routed, device const FileBF16 *routed_scales, device const FileBF16 *routed_biases,
                         device const FileWord *shared, device const FileBF16 *shared_scales, device const FileBF16 *shared_biases,
                         device const uint *ids, device B *out, GROUP, LANE,
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  uint col = 4 * g.x + sg;
  uint row = g.z;
  x += row * 9 * 512;
  ids += row * 8;
  out += row * 9 * 2048;
  B result;
  if (g.y < 8) {
    uint base = (ids[g.y] * 2048 + col) * 512;
    result = B(affine_dot(x, routed, routed_scales, routed_biases, 512, 2048, 4, 64, g.y, base, lane));
  } else {
    result = B(affine_dot(x, shared, shared_scales, shared_biases, 512, 2048, 8, 128, g.y, col * 512, lane));
  }
  if (lane == 0) out[g.y * 2048 + col] = result;
}

kernel void moe_one_combine(device const B *expert, device const B *weights,
                            device const B *shared_gate, device B *out, PARAM, GLOBAL) {
  if (i >= p[0] * 2048) return;
  uint row = i / 2048, col = i % 2048;
  expert += row * 9 * 2048;
  weights += row * 8;
  B sum = 0;
  for (uint j = 0; j < 8; ++j) sum = B(sum + B(expert[j * 2048 + col] * weights[j]));
  B shared = B(expert[8 * 2048 + col] * gate_probability(shared_gate[row]));
  out[i] = B(sum + shared);
}

// Small dense batches share each unpacked octet across four input rows.
// Eight lanes reduce independent affine groups for one output channel.
kernel void affine_short_batch(device const B *x, device const FileWord *codes,
                               device const FileBF16 *scales, device const FileBF16 *biases,
                               device B *out, PARAM, GROUP, LANE) {
  uint k = p[0], n = p[1], bits = p[2], size = p[3], rows = p[4],
       per = 32 / bits;
  uint col = g.x * 4 + lane / 8, part = lane % 8, first_row = g.y * 4;
  if (col >= n)
    return;
  float sum[4] = {};
  for (uint group = part; group < k / size; group += 8) {
    uint weight_group = col * (k / size) + group;
    float scale = scales[weight_group], bias = biases[weight_group];
    for (uint offset = 0; offset < size; offset += 8) {
      uint start = group * size + offset;
      float decoded[8];
      for (uint j = 0; j < 8; j++) {
        uint i = col * k + start + j;
        uint code = (codes[i / per] >> ((i % per) * bits)) & ((1u << bits) - 1);
        decoded[j] = fma(float(code), scale, bias);
      }
      for (uint r = 0; r < 4 && first_row + r < rows; r++) {
        float dot = 0;
        for (uint j = 0; j < 8; j++)
          dot = fma(float(x[(first_row + r) * k + start + j]), decoded[j], dot);
        sum[r] += dot;
      }
    }
  }
  for (uint r = 0; r < 4 && first_row + r < rows; r++) {
    float y = sum[r];
    for (ushort step = 4; step; step >>= 1)
      y += simd_shuffle_down(y, step);
    if (!part)
      out[(first_row + r) * n + col] = B(y);
  }
}

// Small-window HC keeps each projection in float through the nonlinear gate.
kernel void hc_window_linear(device const B *x, device const FileWord *codes,
                             device const FileBF16 *scales, device const FileBF16 *biases,
                             device float *out, PARAM, GROUP, LANE) {
  uint k = p[0], n = p[1], bits = p[2], size = p[3], per = 32 / bits;
  float sum = 0;
  for (uint i = lane; i < k / per; i += 32) {
    uint base = g.x * k + i * per, word = codes[base / per];
    float scale = scales[base / size], bias = biases[base / size];
    for (uint j = 0; j < per; j++) {
      sum = fma(float(x[g.y * k + i * per + j]),
                fma(float(word & ((1u << bits) - 1)), scale, bias), sum);
      word >>= bits;
    }
  }
  sum = simd_sum(sum);
  if (!lane)
    out[g.y * n + g.x] = sum;
}
// A small Q8 hyper-connection applies each affine scale to a local dot and
// the bias to its activation sum. The four long-projection partials follow
// the four residual streams, so each stream is reduced before combining.
kernel void hc_window_up8(device const B *x, device const uchar *codes,
                          device const FileBF16 *scales, device const FileBF16 *biases,
                          device float *out, PARAM, GROUP, LANE,
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  uint n = p[1], group = p[2], col = g.x * 4 + sg;
  if (col >= n) return;
  float sum = 0;
  for (uint j = lane * 8; j < 256; j += 256) {
    float dot = 0, total = 0;
    uint base = col * 256 + j;
    for (uint t = 0; t < 8; ++t) {
      float v = x[g.y * 256 + j + t];
      dot = fma(v, float(codes[base + t]), dot);
      total += v;
    }
    sum += fma(float(scales[base / group]), dot, float(biases[base / group]) * total);
  }
  float combined = 0;
  for (ushort i = 0; i < 32; ++i)
    combined += simd_shuffle(sum, i);
  if (!lane) out[g.y * n + col] = combined;
}

kernel void hc_window_down8_grouped(device const B *x, device const uchar *codes,
                                    device const FileBF16 *scales, device const FileBF16 *biases,
                                    device float *out, PARAM, GROUP, LANE,
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  uint n = p[1], group = p[2], col = g.x * 4 + sg / 4, part = sg % 4;
  uint begin = part * 2048;
  float sum = 0;
  for (uint j = begin + lane * 8; j < begin + 2048; j += 256) {
    float dot = 0, total = 0;
    uint base = col * 8192 + j;
    for (uint t = 0; t < 8; ++t) {
      float v = x[g.y * 8192 + j + t];
      dot = fma(v, float(codes[base + t]), dot);
      total += v;
    }
    sum += fma(float(scales[base / group]), dot, float(biases[base / group]) * total);
  }
  threadgroup float partial[16];
  sum = simd_sum(sum);
  if (!lane) partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!part && !lane && col < n)
    out[g.y * n + col] = ((partial[sg] + partial[sg + 1]) + partial[sg + 2]) + partial[sg + 3];
}

kernel void hc_window_linear8(device const B *x, device const uchar *codes,
                              device const FileBF16 *scales, device const FileBF16 *biases,
                              device float *out, PARAM, GROUP, LANE,
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  uint k = p[0], n = p[1], group = p[2], pack = n == 4 ? 4 : 8;
  bool up = k == 256;
  uint begin = up ? 0 : sg * k / 4, end = up ? k : begin + k / 4;
  float sum = 0;
  for (uint j = begin + lane * pack; j < end; j += 32 * pack) {
    float dot = 0, total = 0;
    uint base = g.x * k + j;
    for (uint t = 0; t < pack; ++t) {
      float v = x[g.y * k + j + t];
      dot = fma(v, float(codes[base + t]), dot);
      total += v;
    }
    sum += fma(float(scales[base / group]), dot, float(biases[base / group]) * total);
  }
  if (up) {
    float combined = 0;
    for (ushort i = 0; i < 32; ++i)
      combined += simd_shuffle(sum, i);
    if (!lane)
      out[g.y * n + g.x] = combined;
    return;
  }
  threadgroup float partial[4];
  sum = simd_sum(sum);
  if (!lane)
    partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane)
    out[g.y * n + g.x] = ((partial[0] + partial[1]) + partial[2]) + partial[3];
}

// hc_window_linear8 for k = 8192, n = 4 (block injection) with the same
// result bits. The original runs 128 threads per output, each lane adding 16
// group terms in sequence. Here 1,024 threads compute all 2,048 terms at once,
// then the original 128 lanes add their 16 terms in the original order and
// reduce exactly as before. One threadgroup of 1,024 threads per output.
// Decode fusions of the one-row hyper-connection chain. Each repeats its
// unfused kernels' arithmetic exactly (same lane ownership, summation order
// and rounding points) and saves one dependent dispatch per sublayer. The
// hc_short.metal parts use its fast fp32 functions, spelled fast:: here.

// residual_write then hc_window_norm: merge the branch into the residual
// stream, store it, and normalize the stream. One threadgroup per row stream.
kernel void hc_window_merge_norm(device const B *x, device const B *branch,
                                 device const B *gate, device const B *weight,
                                 device B *merged, device B *out,
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float partial[8];
  uint base = group * 2048 + tid, row = group / 4, stream = group % 4;
  float values[8], scales[8], sum = 0;
  for (uint j = 0; j < 8; ++j) {
    uint i = base + j * 256;
    B value = B(float(x[i]) + rounded_bf(float(branch[row * 2048 + i % 2048]) *
                                         float(gate[row * 4 + stream])));
    merged[i] = value;
    values[j] = value;
    scales[j] = 1.f + float(weight[i % 8192]);
    sum += values[j] * values[j];
  }
  sum = simd_sum(sum);
  if (lane == 0) partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0;
  for (uint j = 0; j < 8; ++j) sum += partial[j];
  float inv = fast::rsqrt(sum / 2048.f + 1e-6f);
  for (uint j = 0; j < 8; ++j) out[base + j * 256] = B(values[j] * inv * scales[j]);
}

// hc_window_down8_grouped then hc_window_low: the activation applied to the
// projected value before its single rounding to BF16.
kernel void hc_window_down8_low(device const B *x, device const uchar *codes,
                                device const FileBF16 *scales, device const FileBF16 *biases,
                                device B *out, PARAM, GROUP, LANE,
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  uint n = p[1], group = p[2], col = g.x * 4 + sg / 4, part = sg % 4;
  uint begin = part * 2048;
  float sum = 0;
  for (uint j = begin + lane * 8; j < begin + 2048; j += 256) {
    float dot = 0, total = 0;
    uint base = col * 8192 + j;
    for (uint t = 0; t < 8; ++t) {
      float v = x[g.y * 8192 + j + t];
      dot = fma(v, float(codes[base + t]), dot);
      total += v;
    }
    sum += fma(float(scales[base / group]), dot, float(biases[base / group]) * total);
  }
  threadgroup float partial[16];
  sum = simd_sum(sum);
  if (!lane) partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!part && !lane && col < n) {
    float z = (((partial[sg] + partial[sg + 1]) + partial[sg + 2]) + partial[sg + 3]) * .25f;
    out[g.y * n + col] = B(z / (1.f + fast::exp(-z)));
  }
}

// hc_window_up8 then hc_window_mix: one threadgroup per output column, one
// SIMD group per stream. Each projects its stream's mix value as hc_window_up8
// does, gates the normalized stream, and the four add as hc_window_mix's
// shuffles do.
kernel void hc_window_up8_mix(device const B *x, device const uchar *codes,
                              device const FileBF16 *scales, device const FileBF16 *biases,
                              device const B *normed, device B *out, PARAM, GROUP, LANE,
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  uint group = p[2], row = g.y, stream = sg, col = g.x;
  uint j = stream * 2048 + col;
  float sum = 0;
  for (uint i = lane * 8; i < 256; i += 256) {
    float dot = 0, total = 0;
    uint base = j * 256 + i;
    for (uint t = 0; t < 8; ++t) {
      float v = x[row * 256 + i + t];
      dot = fma(v, float(codes[base + t]), dot);
      total += v;
    }
    sum += fma(float(scales[base / group]), dot, float(biases[base / group]) * total);
  }
  float combined = 0;
  for (ushort i = 0; i < 32; ++i)
    combined += simd_shuffle(sum, i);
  threadgroup float terms[4];
  if (!lane) {
    float gate = 1.f / (1.f + fast::exp(-combined));
    terms[stream] = gate * float(normed[row * 8192 + j]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane)
    out[row * 2048 + col] = B(((terms[0] + terms[1]) + (terms[2] + terms[3])) * .25f);
}

// hc_window_down8_low for R rows in one threadgroup: each code byte is read
// once and applied to every row. Each row repeats hc_window_down8_low's
// arithmetic exactly (the same lane owns the same elements; dot, total, sum and
// the four-part reduction run in the same order). p: k, n, group.
template <uint R>
kernel void hc_window_down8_low_rows(device const B *x, device const uchar *codes,
                                     device const FileBF16 *scales, device const FileBF16 *biases,
                                     device B *out, PARAM, GROUP, LANE,
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  uint n = p[1], group = p[2], col = g.x * 4 + sg / 4, part = sg % 4;
  uint begin = part * 2048;
  float sum[R];
  for (uint r = 0; r < R; ++r)
    sum[r] = 0;
  for (uint j = begin + lane * 8; j < begin + 2048; j += 256) {
    float dot[R], total[R];
    for (uint r = 0; r < R; ++r)
      dot[r] = total[r] = 0;
    uint base = col * 8192 + j;
    for (uint t = 0; t < 8; ++t) {
      float c = float(codes[base + t]);  // weights may sit at any byte offset
      for (uint r = 0; r < R; ++r) {
        float v = x[r * 8192 + j + t];
        dot[r] = fma(v, c, dot[r]);
        total[r] += v;
      }
    }
    float s = float(scales[base / group]), b = float(biases[base / group]);
    for (uint r = 0; r < R; ++r)
      sum[r] += fma(s, dot[r], b * total[r]);
  }
  threadgroup float partial[R][16];
  for (uint r = 0; r < R; ++r) {
    float value = simd_sum(sum[r]);
    if (!lane) partial[r][sg] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!part && !lane && col < n)
    for (uint r = 0; r < R; ++r) {
      float z = (((partial[r][sg] + partial[r][sg + 1]) + partial[r][sg + 2]) + partial[r][sg + 3]) * .25f;
      out[r * n + col] = B(z / (1.f + fast::exp(-z)));
    }
}
#define HC_DOWN_ROWS(R)                                                           \
  template [[host_name("hc_window_down8_low_r" #R)]] kernel void                  \
  hc_window_down8_low_rows<R>(device const B *, device const uchar *,            \
                              device const FileBF16 *, device const FileBF16 *,  \
                              device B *, constant uint *, uint3, uint, uint);
HC_DOWN_ROWS(1) HC_DOWN_ROWS(2) HC_DOWN_ROWS(3) HC_DOWN_ROWS(4) HC_DOWN_ROWS(5) HC_DOWN_ROWS(6) HC_DOWN_ROWS(7) HC_DOWN_ROWS(8)
#undef HC_DOWN_ROWS

// hc_window_up8_mix for R rows in one threadgroup, each row with
// hc_window_up8_mix's arithmetic: the code bytes are read once.
template <uint R>
kernel void hc_window_up8_mix_rows(device const B *x, device const uchar *codes,
                                   device const FileBF16 *scales, device const FileBF16 *biases,
                                   device const B *normed, device B *out, PARAM, GROUP, LANE,
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  uint group = p[2], stream = sg, col = g.x;
  uint j = stream * 2048 + col;
  float sum[R];
  for (uint r = 0; r < R; ++r)
    sum[r] = 0;
  for (uint i = lane * 8; i < 256; i += 256) {
    float dot[R], total[R];
    for (uint r = 0; r < R; ++r)
      dot[r] = total[r] = 0;
    uint base = j * 256 + i;
    for (uint t = 0; t < 8; ++t) {
      float c = float(codes[base + t]);  // weights may sit at any byte offset
      for (uint r = 0; r < R; ++r) {
        float v = x[r * 256 + i + t];
        dot[r] = fma(v, c, dot[r]);
        total[r] += v;
      }
    }
    float s = float(scales[base / group]), b = float(biases[base / group]);
    for (uint r = 0; r < R; ++r)
      sum[r] += fma(s, dot[r], b * total[r]);
  }
  threadgroup float terms[R][4];
  for (uint r = 0; r < R; ++r) {
    float combined = 0;
    for (ushort i = 0; i < 32; ++i)
      combined += simd_shuffle(sum[r], i);
    if (!lane) {
      float gate = 1.f / (1.f + fast::exp(-combined));
      terms[r][stream] = gate * float(normed[r * 8192 + j]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && !lane)
    for (uint r = 0; r < R; ++r)
      out[r * 2048 + col] = B(((terms[r][0] + terms[r][1]) + (terms[r][2] + terms[r][3])) * .25f);
}
#define HC_UP_ROWS(R)                                                             \
  template [[host_name("hc_window_up8_mix_r" #R)]] kernel void                    \
  hc_window_up8_mix_rows<R>(device const B *, device const uchar *,              \
                            device const FileBF16 *, device const FileBF16 *,    \
                            device const B *, device B *, constant uint *, uint3, uint, uint);
HC_UP_ROWS(1) HC_UP_ROWS(2) HC_UP_ROWS(3) HC_UP_ROWS(4) HC_UP_ROWS(5) HC_UP_ROWS(6) HC_UP_ROWS(7) HC_UP_ROWS(8)
#undef HC_UP_ROWS

kernel void hc_window_inject8_wide(device const B *x, device const uchar *codes,
                                   device const FileBF16 *scales, device const FileBF16 *biases,
                                   device float *out, PARAM, GROUP, LANE,
                                   uint t [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  uint k = p[0], n = p[1], group = p[2];
  threadgroup float terms[2048];
  threadgroup float partial[4];
  for (uint h = 0; h < 2; ++h) {
    uint q = t + h * 1024, part = q / 512, ln = q % 32, it = (q / 32) % 16;
    uint j = part * 2048 + ln * 4 + it * 128, base = g.x * k + j;
    float dot = 0, total = 0;
    for (uint u = 0; u < 4; ++u) {
      float v = x[g.y * k + j + u];
      dot = fma(v, float(codes[base + u]), dot);
      total += v;
    }
    terms[q] = fma(float(scales[base / group]), dot, float(biases[base / group]) * total);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 4) {
    float sum = 0;
    for (uint it = 0; it < 16; ++it)
      sum += terms[sg * 512 + it * 32 + lane];
    sum = simd_sum(sum);
    if (!lane)
      partial[sg] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!t && g.x < n)
    out[g.y * n + g.x] = ((partial[0] + partial[1]) + partial[2]) + partial[3];
}

// Preserve the packed-word, SIMD-group and four-stream summation order of the
// Q8 prefill injection projection. Its four gates feed the next residual.
kernel void hc_prefill_inject_q8(device const B *x, device const uchar *codes,
    device const FileBF16 *scales, device const FileBF16 *biases, device B *out,
    GROUP, LANE, uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup float totals[8];
  uint col = g.x, row = g.y;
  uint first = tid * 32, base = col * 8192 + first;
  float scale = scales[base / 64], bias = biases[base / 64], sum = 0;
  for (uint j = 0; j < 32; j += 4) {
    float dot = 0, input_sum = 0;
    for (uint n = 0; n < 4; ++n) {
      float value = x[row * 8192 + first + j + n];
      dot = fma(value, float(codes[base + j + n]), dot);
      input_sum += value;
    }
    sum += fma(dot, scale, input_sum * bias);
  }
  sum = simd_sum(sum);
  if (!lane) totals[simd] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float combined = 0;
    for (uint i = 0; i < 8; ++i) combined += totals[i];
    B gate = B(logistic(float(B(combined)) * .25f));
    out[row * 4 + col] = B(2.f * float(gate));
  }
}

// ---- Fast decode/verify kernels (Step 3) ------------------------------------

// Fused HC down8+low (g.x < 64) and optional block_inject8+sigmoid (g.x == 64)
// in one dispatch for R rows. Eliminates 160 inject dispatches/token and uses
// bfloat4 activation loads. Bit-exact to hc_window_down8_low_r{R} + inject.
template <uint R>
kernel void hc_window_down8_inject(
    device const B *x,
    device const uchar *down_codes, device const FileBF16 *down_scales, device const FileBF16 *down_biases,
    device const uchar *inj_codes, device const FileBF16 *inj_scales, device const FileBF16 *inj_biases,
    device B *active_out, device B *inj_out,
    PARAM, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]]) {
  bool is_inj = g.x == 64;
  uint n = is_inj ? 4u : p[1];
  uint group = is_inj ? p[3] : p[2];
  uint col = is_inj ? (sg / 4) : (g.x * 4 + sg / 4);
  uint part = sg % 4;
  device const uchar *codes = is_inj ? inj_codes : down_codes;
  device const FileBF16 *scales = is_inj ? inj_scales : down_scales;
  device const FileBF16 *biases = is_inj ? inj_biases : down_biases;
  uint begin = part * 2048;
  float sum[R];
  for (uint r = 0; r < R; ++r)
    sum[r] = 0;
  for (uint j = begin + lane * 8; j < begin + 2048; j += 256) {
    float4 xv0[R], xv1[R];
    float dot[R], total[R];
    for (uint r = 0; r < R; ++r) {
      xv0[r] = float4(*(device const bfloat4 *)(x + r * 8192 + j));
      xv1[r] = float4(*(device const bfloat4 *)(x + r * 8192 + j + 4));
      dot[r] = 0;
      total[r] = ((((((xv0[r].x + xv0[r].y) + xv0[r].z) + xv0[r].w) +
                    xv1[r].x) + xv1[r].y) + xv1[r].z) + xv1[r].w;
    }
    uint base = col * 8192 + j;
    float c0 = float(codes[base]),     c1 = float(codes[base + 1]),
          c2 = float(codes[base + 2]), c3 = float(codes[base + 3]),
          c4 = float(codes[base + 4]), c5 = float(codes[base + 5]),
          c6 = float(codes[base + 6]), c7 = float(codes[base + 7]);
    for (uint r = 0; r < R; ++r) {
      float d = fma(xv0[r].x, c0, 0.f);
      d = fma(xv0[r].y, c1, d);
      d = fma(xv0[r].z, c2, d);
      d = fma(xv0[r].w, c3, d);
      d = fma(xv1[r].x, c4, d);
      d = fma(xv1[r].y, c5, d);
      d = fma(xv1[r].z, c6, d);
      d = fma(xv1[r].w, c7, d);
      dot[r] = d;
    }
    float s = float(scales[base / group]), b = float(biases[base / group]);
    for (uint r = 0; r < R; ++r)
      sum[r] += fma(s, dot[r], b * total[r]);
  }
  threadgroup float partial[R][16];
  for (uint r = 0; r < R; ++r) {
    float value = simd_sum(sum[r]);
    if (!lane) partial[r][sg] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!part && !lane && col < n) {
    device B *dst = is_inj ? inj_out : active_out;
    for (uint r = 0; r < R; ++r) {
      float z = (((partial[r][sg] + partial[r][sg + 1]) + partial[r][sg + 2]) +
                 partial[r][sg + 3]) * .25f;
      dst[r * n + col] = is_inj ? B(2.f / (1.f + fast::exp(-z)))
                                : B(z / (1.f + fast::exp(-z)));
    }
  }
}
#define HC_DOWN_INJ(R)                                                             \
  template [[host_name("hc_window_down8_inject_r" #R)]] kernel void                \
  hc_window_down8_inject<R>(                                                       \
      device const B *, device const uchar *, device const FileBF16 *,             \
      device const FileBF16 *, device const uchar *, device const FileBF16 *,      \
      device const FileBF16 *, device B *, device B *, constant uint *, uint3,     \
      uint, uint);
HC_DOWN_INJ(1) HC_DOWN_INJ(2) HC_DOWN_INJ(3) HC_DOWN_INJ(4)
HC_DOWN_INJ(5) HC_DOWN_INJ(6) HC_DOWN_INJ(7) HC_DOWN_INJ(8)
#undef HC_DOWN_INJ

// Fast HC up8+mix using hardware simd_sum (replacing the 32-step serial
// simd_shuffle loop), bfloat4 activation loads, and C adjacent output columns
// per threadgroup sharing x loads and the single barrier.
template <uint R, uint C>
kernel void hc_window_up8_mix_fast(
    device const B *x, device const uchar *codes,
    device const FileBF16 *scales, device const FileBF16 *biases,
    device const B *normed, device B *out, PARAM, GROUP, LANE,
    uint sg [[simdgroup_index_in_threadgroup]]) {
  uint group = p[2], stream = sg, col0 = g.x * C;
  uint i = lane * 8;
  float4 xv0[R], xv1[R];
  float total[R];
  for (uint r = 0; r < R; ++r) {
    xv0[r] = float4(*(device const bfloat4 *)(x + r * 256 + i));
    xv1[r] = float4(*(device const bfloat4 *)(x + r * 256 + i + 4));
    total[r] = ((((((xv0[r].x + xv0[r].y) + xv0[r].z) + xv0[r].w) +
                  xv1[r].x) + xv1[r].y) + xv1[r].z) + xv1[r].w;
  }
  // Each SIMD sum is broadcast. For 3/4 rows, collect one result per
  // lane so all the sigmoid gates and norm loads can run together.
  constexpr bool parallel = R == 3 || R == 4;
  float picked = 0;
  threadgroup float terms[C][R][4];
  for (uint c = 0; c < C; ++c) {
    uint col = col0 + c;
    uint j = stream * 2048 + col;
    uint base = j * 256 + i;
    float w0 = float(codes[base]),     w1 = float(codes[base + 1]),
          w2 = float(codes[base + 2]), w3 = float(codes[base + 3]),
          w4 = float(codes[base + 4]), w5 = float(codes[base + 5]),
          w6 = float(codes[base + 6]), w7 = float(codes[base + 7]);
    float s = float(scales[base / group]), b = float(biases[base / group]);
    for (uint r = 0; r < R; ++r) {
      float dot = fma(xv0[r].x, w0, 0.f);
      dot = fma(xv0[r].y, w1, dot);
      dot = fma(xv0[r].z, w2, dot);
      dot = fma(xv0[r].w, w3, dot);
      dot = fma(xv1[r].x, w4, dot);
      dot = fma(xv1[r].y, w5, dot);
      dot = fma(xv1[r].z, w6, dot);
      dot = fma(xv1[r].w, w7, dot);
      float combined = simd_sum(fma(s, dot, b * total[r]));
      if (parallel) {
        if (lane == r * C + c) picked = combined;
      } else if (!lane) {
        float gate = 1.f / (1.f + fast::exp(-combined));
        terms[c][r][stream] = gate * float(normed[r * 8192 + j]);
      }
    }
  }
  if (parallel && lane < R * C) {
    uint r = lane / C, c = lane % C;
    float gate = 1.f / (1.f + fast::exp(-picked));
    terms[c][r][stream] = gate * float(normed[r * 8192 + stream * 2048 + col0 + c]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && lane < (parallel ? R * C : 1u)) {
    for (uint i = lane; i < R * C; i += parallel ? R * C : 1u) {
      uint r = i / C, c = i % C;
      out[r * 2048 + col0 + c] =
          B(((terms[c][r][0] + terms[c][r][1]) +
             (terms[c][r][2] + terms[c][r][3])) * .25f);
    }
  }
}
#define HC_UP_FAST(R, C)                                                           \
  template [[host_name("hc_window_up8_mix_fast_r" #R)]] kernel void                \
  hc_window_up8_mix_fast<R, C>(                                                    \
      device const B *, device const uchar *, device const FileBF16 *,             \
      device const FileBF16 *, device const B *, device B *, constant uint *,      \
      uint3, uint, uint);
HC_UP_FAST(1, 2) HC_UP_FAST(2, 2) HC_UP_FAST(3, 2) HC_UP_FAST(4, 2)
HC_UP_FAST(5, 1) HC_UP_FAST(6, 1) HC_UP_FAST(7, 1) HC_UP_FAST(8, 1)
#undef HC_UP_FAST

// Multi-row BF16 router reading the 1 MiB router matrix once for all R rows
// with bfloat4 loads. Grid (256/2, 1, 1), width 64 (2 simdgroups/TG).
template <uint R>
kernel void moe_router(device const B *x, device const B *w,
                            device B *out, PARAM, GROUP, LANE,
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  uint k = p[0], n = p[1], col = g.x * 2 + sg;
  if (col >= n) return;
  device const B *wr = w + col * k;
  float sum[R];
  for (uint r = 0; r < R; ++r)
    sum[r] = 0;
  for (uint block = 0; block < k; block += 128) {
    uint first = block + 4 * lane;
    float4 wf = float4(*(device const bfloat4 *)(wr + first));
    for (uint r = 0; r < R; ++r) {
      float4 xf = float4(*(device const bfloat4 *)(x + r * k + first));
      float acc = fma(xf.x, wf.x, sum[r]);
      acc = fma(xf.y, wf.y, acc);
      acc = fma(xf.z, wf.z, acc);
      sum[r] = fma(xf.w, wf.w, acc);
    }
  }
  for (uint r = 0; r < R; ++r) {
    float v = simd_sum(sum[r]);
    if (!lane) out[r * n + col] = B(v);
  }
}
#define MOE_ROUTER(R)                                                              \
  template [[host_name("moe_router_r" #R)]] kernel void moe_router<R>(             \
      device const B *, device const B *, device B *, constant uint *, uint3,      \
      uint, uint);
MOE_ROUTER(1) MOE_ROUTER(2) MOE_ROUTER(3) MOE_ROUTER(4)
MOE_ROUTER(5) MOE_ROUTER(6) MOE_ROUTER(7) MOE_ROUTER(8)
#undef MOE_ROUTER

// Shared expert 8-bit g128 gate+up+SwiGLU for R rows: reads weights once for
// all R rows and loads x once for both gate and up. Runs concurrently with
// moe_router_r{R}. Grid (512/2, 1, 1), width 64.
template <uint R>
kernel void moe_shared_glu(
    device const B *x,
    device const FileWord *gate_w, device const FileBF16 *gate_s, device const FileBF16 *gate_b,
    device const FileWord *up_w, device const FileBF16 *up_s, device const FileBF16 *up_b,
    device B *out, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]]) {
  uint col = g.x * sgs + sg;
  uint base = col * 2048;
  float gsum[R], usum[R];
  for (uint r = 0; r < R; ++r)
    gsum[r] = usum[r] = 0;
  for (uint start = lane * 8; start < 2048; start += 256) {
    float4 xv0[R], xv1[R];
    float total[R];
    for (uint r = 0; r < R; ++r) {
      xv0[r] = float4(*(device const bfloat4 *)(x + r * 2048 + start));
      xv1[r] = float4(*(device const bfloat4 *)(x + r * 2048 + start + 4));
      total[r] = ((((((xv0[r].x + xv0[r].y) + xv0[r].z) + xv0[r].w) +
                    xv1[r].x) + xv1[r].y) + xv1[r].z) + xv1[r].w;
    }
    uint widx = (base + start) / 4;
    uint gw0 = gate_w[widx], gw1 = gate_w[widx + 1];
    uint uw0 = up_w[widx],   uw1 = up_w[widx + 1];
    uint gr = (base + start) / 128;
    float gs = float(gate_s[gr]), gb = float(gate_b[gr]);
    float us = float(up_s[gr]),   ub = float(up_b[gr]);
    for (uint r = 0; r < R; ++r) {
      float gd = fma(xv0[r].x, float(gw0 & 255), 0.f);
      gd = fma(xv0[r].y, float((gw0 >> 8) & 255), gd);
      gd = fma(xv0[r].z, float((gw0 >> 16) & 255), gd);
      gd = fma(xv0[r].w, float((gw0 >> 24) & 255), gd);
      gd = fma(xv1[r].x, float(gw1 & 255), gd);
      gd = fma(xv1[r].y, float((gw1 >> 8) & 255), gd);
      gd = fma(xv1[r].z, float((gw1 >> 16) & 255), gd);
      gd = fma(xv1[r].w, float((gw1 >> 24) & 255), gd);
      gsum[r] += fma(gs, gd, gb * total[r]);

      float ud = fma(xv0[r].x, float(uw0 & 255), 0.f);
      ud = fma(xv0[r].y, float((uw0 >> 8) & 255), ud);
      ud = fma(xv0[r].z, float((uw0 >> 16) & 255), ud);
      ud = fma(xv0[r].w, float((uw0 >> 24) & 255), ud);
      ud = fma(xv1[r].x, float(uw1 & 255), ud);
      ud = fma(xv1[r].y, float((uw1 >> 8) & 255), ud);
      ud = fma(xv1[r].z, float((uw1 >> 16) & 255), ud);
      ud = fma(xv1[r].w, float((uw1 >> 24) & 255), ud);
      usum[r] += fma(us, ud, ub * total[r]);
    }
  }
  for (uint r = 0; r < R; ++r) {
    B gate = B(simd_sum(gsum[r]));
    B up = B(simd_sum(usum[r]));
    if (!lane)
      out[r * 512 + col] = B(gate * gate_probability(gate)) * up;
  }
}
#define MOE_SH_GLU(R)                                                              \
  template [[host_name("moe_shared_glu_r" #R)]] kernel void                        \
  moe_shared_glu<R>(                                                               \
      device const B *, device const FileWord *, device const FileBF16 *,          \
      device const FileBF16 *, device const FileWord *, device const FileBF16 *,   \
      device const FileBF16 *, device B *, uint3, uint, uint, uint);
MOE_SH_GLU(1) MOE_SH_GLU(2) MOE_SH_GLU(3) MOE_SH_GLU(4)
MOE_SH_GLU(5) MOE_SH_GLU(6) MOE_SH_GLU(7) MOE_SH_GLU(8)
#undef MOE_SH_GLU

// Shared expert 8-bit g128 down projection + shared_gate scaling for R rows.
// Runs concurrently with route_rows, hiding its latency. Grid (2048/4, 1, 1),
// width 64 (2 simdgroups/TG, 2 cols/simdgroup).
template <uint R>
kernel void moe_shared_down(
    device const B *x,
    device const FileWord *w, device const FileBF16 *scales, device const FileBF16 *biases,
    device const B *shared_gate, device B *out, GROUP, LANE,
    uint sg [[simdgroup_index_in_threadgroup]]) {
  uint col0 = g.x * 4 + sg * 2;
  float sum[2][R];
  for (uint c = 0; c < 2; ++c)
    for (uint r = 0; r < R; ++r)
      sum[c][r] = 0;
  for (uint start = lane * 8; start < 512; start += 256) {
    float4 xv0[R], xv1[R];
    float total[R];
    for (uint r = 0; r < R; ++r) {
      xv0[r] = float4(*(device const bfloat4 *)(x + r * 512 + start));
      xv1[r] = float4(*(device const bfloat4 *)(x + r * 512 + start + 4));
      total[r] = ((((((xv0[r].x + xv0[r].y) + xv0[r].z) + xv0[r].w) +
                    xv1[r].x) + xv1[r].y) + xv1[r].z) + xv1[r].w;
    }
    for (uint c = 0; c < 2; ++c) {
      uint base = (col0 + c) * 512 + start;
      uint w0 = w[base / 4], w1 = w[base / 4 + 1];
      uint gr = base / 128;
      float s = float(scales[gr]), b = float(biases[gr]);
      for (uint r = 0; r < R; ++r) {
        float d = fma(xv0[r].x, float(w0 & 255), 0.f);
        d = fma(xv0[r].y, float((w0 >> 8) & 255), d);
        d = fma(xv0[r].z, float((w0 >> 16) & 255), d);
        d = fma(xv0[r].w, float((w0 >> 24) & 255), d);
        d = fma(xv1[r].x, float(w1 & 255), d);
        d = fma(xv1[r].y, float((w1 >> 8) & 255), d);
        d = fma(xv1[r].z, float((w1 >> 16) & 255), d);
        d = fma(xv1[r].w, float((w1 >> 24) & 255), d);
        sum[c][r] += fma(s, d, b * total[r]);
      }
    }
  }
  for (uint c = 0; c < 2; ++c)
    for (uint r = 0; r < R; ++r) {
      B v = B(simd_sum(sum[c][r]));
      if (!lane)
        out[r * 2048 + col0 + c] = B(v * gate_probability(shared_gate[r]));
    }
}
#define MOE_SH_DOWN(R)                                                             \
  template [[host_name("moe_shared_down_r" #R)]] kernel void                       \
  moe_shared_down<R>(                                                              \
      device const B *, device const FileWord *, device const FileBF16 *,          \
      device const FileBF16 *, device const B *, device B *, uint3, uint, uint);
MOE_SH_DOWN(1) MOE_SH_DOWN(2) MOE_SH_DOWN(3) MOE_SH_DOWN(4)
MOE_SH_DOWN(5) MOE_SH_DOWN(6) MOE_SH_DOWN(7) MOE_SH_DOWN(8)
#undef MOE_SH_DOWN

// Shared expert 4-bit g64 gate+up+SwiGLU for R rows (used by mlx-lm 4-bit
// checkpoints): reads Q4 weights once for all R rows and loads x once for both
// gate and up. Matches affine_vector + swiglu bit for bit. Grid (512/groups, 1, 1).
template <uint R>
kernel void moe_shared_glu_q4(
    device const B *x,
    device const FileWord *gate_w, device const FileBF16 *gate_s, device const FileBF16 *gate_b,
    device const FileWord *up_w, device const FileBF16 *up_s, device const FileBF16 *up_b,
    device B *out, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]]) {
  uint col = g.x * sgs + sg;
  uint base = col * 2048;
  float gsum[R], usum[R];
  for (uint r = 0; r < R; ++r)
    gsum[r] = usum[r] = 0;
  for (uint start = lane * 16; start < 2048; start += 512) {
    uint widx = (base + start) / 8;
    uint gw0 = gate_w[widx], gw1 = gate_w[widx + 1];
    uint uw0 = up_w[widx],   uw1 = up_w[widx + 1];
    uint gr = (base + start) / 64;
    float gs = float(gate_s[gr]), gb = float(gate_b[gr]);
    float us = float(up_s[gr]),   ub = float(up_b[gr]);
    float4 gq0 = float4(float(gw0 & 15u), float((gw0 >> 4) & 15u), float((gw0 >> 8) & 15u), float((gw0 >> 12) & 15u));
    float4 gq1 = float4(float((gw0 >> 16) & 15u), float((gw0 >> 20) & 15u), float((gw0 >> 24) & 15u), float((gw0 >> 28) & 15u));
    float4 gq2 = float4(float(gw1 & 15u), float((gw1 >> 4) & 15u), float((gw1 >> 8) & 15u), float((gw1 >> 12) & 15u));
    float4 gq3 = float4(float((gw1 >> 16) & 15u), float((gw1 >> 20) & 15u), float((gw1 >> 24) & 15u), float((gw1 >> 28) & 15u));
    float4 uq0 = float4(float(uw0 & 15u), float((uw0 >> 4) & 15u), float((uw0 >> 8) & 15u), float((uw0 >> 12) & 15u));
    float4 uq1 = float4(float((uw0 >> 16) & 15u), float((uw0 >> 20) & 15u), float((uw0 >> 24) & 15u), float((uw0 >> 28) & 15u));
    float4 uq2 = float4(float(uw1 & 15u), float((uw1 >> 4) & 15u), float((uw1 >> 8) & 15u), float((uw1 >> 12) & 15u));
    float4 uq3 = float4(float((uw1 >> 16) & 15u), float((uw1 >> 20) & 15u), float((uw1 >> 24) & 15u), float((uw1 >> 28) & 15u));
    for (uint r = 0; r < R; ++r) {
      device const B *xr = x + r * 2048 + start;
      float4 x0 = float4(*(device const bfloat4 *)(xr));
      float4 x1 = float4(*(device const bfloat4 *)(xr + 4));
      float4 x2 = float4(*(device const bfloat4 *)(xr + 8));
      float4 x3 = float4(*(device const bfloat4 *)(xr + 12));
      float total = (((x0.x + x0.y) + x0.z) + x0.w) +
                    (((x1.x + x1.y) + x1.z) + x1.w) +
                    (((x2.x + x2.y) + x2.z) + x2.w) +
                    (((x3.x + x3.y) + x3.z) + x3.w);
      float gp0 = fma(x0.w, gq0.w, fma(x0.z, gq0.z, fma(x0.y, gq0.y, x0.x * gq0.x)));
      float gp1 = fma(x1.w, gq1.w, fma(x1.z, gq1.z, fma(x1.y, gq1.y, x1.x * gq1.x)));
      float gp2 = fma(x2.w, gq2.w, fma(x2.z, gq2.z, fma(x2.y, gq2.y, x2.x * gq2.x)));
      float gp3 = fma(x3.w, gq3.w, fma(x3.z, gq3.z, fma(x3.y, gq3.y, x3.x * gq3.x)));
      float gdot = ((gp0 + gp1) + gp2) + gp3;
      float up0 = fma(x0.w, uq0.w, fma(x0.z, uq0.z, fma(x0.y, uq0.y, x0.x * uq0.x)));
      float up1 = fma(x1.w, uq1.w, fma(x1.z, uq1.z, fma(x1.y, uq1.y, x1.x * uq1.x)));
      float up2 = fma(x2.w, uq2.w, fma(x2.z, uq2.z, fma(x2.y, uq2.y, x2.x * uq2.x)));
      float up3 = fma(x3.w, uq3.w, fma(x3.z, uq3.z, fma(x3.y, uq3.y, x3.x * uq3.x)));
      float udot = ((up0 + up1) + up2) + up3;
      gsum[r] += fma(gs, gdot, gb * total);
      usum[r] += fma(us, udot, ub * total);
    }
  }
  for (uint r = 0; r < R; ++r) {
    B gate = B(simd_sum(gsum[r]));
    B up = B(simd_sum(usum[r]));
    if (!lane)
      out[r * 512 + col] = B(gate * gate_probability(gate)) * up;
  }
}
#define MOE_SH_GLU_Q4(R)                                                           \
  template [[host_name("moe_shared_glu_q4_r" #R)]] kernel void                     \
  moe_shared_glu_q4<R>(                                                            \
      device const B *, device const FileWord *, device const FileBF16 *,          \
      device const FileBF16 *, device const FileWord *, device const FileBF16 *,   \
      device const FileBF16 *, device B *, uint3, uint, uint, uint);
MOE_SH_GLU_Q4(1) MOE_SH_GLU_Q4(2) MOE_SH_GLU_Q4(3) MOE_SH_GLU_Q4(4)
MOE_SH_GLU_Q4(5) MOE_SH_GLU_Q4(6) MOE_SH_GLU_Q4(7) MOE_SH_GLU_Q4(8)
#undef MOE_SH_GLU_Q4

// Shared expert 4-bit g64 down projection + shared_gate scaling for R rows.
// Single K-iteration (32 lanes x 16 = 512). Grid (2048/4, 1, 1), width 64.
template <uint R>
kernel void moe_shared_down_q4(
    device const B *x,
    device const FileWord *w, device const FileBF16 *scales, device const FileBF16 *biases,
    device const B *shared_gate, device B *out, GROUP, LANE,
    uint sg [[simdgroup_index_in_threadgroup]]) {
  uint col0 = g.x * 4 + sg * 2;
  uint start = lane * 16;
  float4 xv0[R], xv1[R], xv2[R], xv3[R];
  float total[R];
  for (uint r = 0; r < R; ++r) {
    device const B *xr = x + r * 512 + start;
    xv0[r] = float4(*(device const bfloat4 *)(xr));
    xv1[r] = float4(*(device const bfloat4 *)(xr + 4));
    xv2[r] = float4(*(device const bfloat4 *)(xr + 8));
    xv3[r] = float4(*(device const bfloat4 *)(xr + 12));
    total[r] = (((xv0[r].x + xv0[r].y) + xv0[r].z) + xv0[r].w) +
               (((xv1[r].x + xv1[r].y) + xv1[r].z) + xv1[r].w) +
               (((xv2[r].x + xv2[r].y) + xv2[r].z) + xv2[r].w) +
               (((xv3[r].x + xv3[r].y) + xv3[r].z) + xv3[r].w);
  }
  for (uint c = 0; c < 2; ++c) {
    uint base = (col0 + c) * 512 + start;
    uint w0 = w[base / 8], w1 = w[base / 8 + 1];
    uint gr = base / 64;
    float s = float(scales[gr]), b = float(biases[gr]);
    float4 q0 = float4(float(w0 & 15u), float((w0 >> 4) & 15u), float((w0 >> 8) & 15u), float((w0 >> 12) & 15u));
    float4 q1 = float4(float((w0 >> 16) & 15u), float((w0 >> 20) & 15u), float((w0 >> 24) & 15u), float((w0 >> 28) & 15u));
    float4 q2 = float4(float(w1 & 15u), float((w1 >> 4) & 15u), float((w1 >> 8) & 15u), float((w1 >> 12) & 15u));
    float4 q3 = float4(float((w1 >> 16) & 15u), float((w1 >> 20) & 15u), float((w1 >> 24) & 15u), float((w1 >> 28) & 15u));
    for (uint r = 0; r < R; ++r) {
      float p0 = fma(xv0[r].w, q0.w, fma(xv0[r].z, q0.z, fma(xv0[r].y, q0.y, xv0[r].x * q0.x)));
      float p1 = fma(xv1[r].w, q1.w, fma(xv1[r].z, q1.z, fma(xv1[r].y, q1.y, xv1[r].x * q1.x)));
      float p2 = fma(xv2[r].w, q2.w, fma(xv2[r].z, q2.z, fma(xv2[r].y, q2.y, xv2[r].x * q2.x)));
      float p3 = fma(xv3[r].w, q3.w, fma(xv3[r].z, q3.z, fma(xv3[r].y, q3.y, xv3[r].x * q3.x)));
      float dot = ((p0 + p1) + p2) + p3;
      B v = B(simd_sum(fma(s, dot, b * total[r])));
      if (!lane)
        out[r * 2048 + col0 + c] = B(v * gate_probability(shared_gate[r]));
    }
  }
}
#define MOE_SH_DOWN_Q4(R)                                                          \
  template [[host_name("moe_shared_down_q4_r" #R)]] kernel void                    \
  moe_shared_down_q4<R>(                                                           \
      device const B *, device const FileWord *, device const FileBF16 *,          \
      device const FileBF16 *, device const B *, device B *, uint3, uint, uint);
MOE_SH_DOWN_Q4(1) MOE_SH_DOWN_Q4(2) MOE_SH_DOWN_Q4(3) MOE_SH_DOWN_Q4(4)
MOE_SH_DOWN_Q4(5) MOE_SH_DOWN_Q4(6) MOE_SH_DOWN_Q4(7) MOE_SH_DOWN_Q4(8)
#undef MOE_SH_DOWN_Q4

// Pure Q4 routed-expert gate+up+SwiGLU: loads x once per K-step for both gate
// and up using bfloat4, with no 8-bit shared-expert straggler. Bit-exact to
// moe_one_glu (g.y < 8). Grid (512/4, 8, rows), width 128.
kernel void moe_routed_glu(
    device const B *x,
    device const FileWord *gate_w, device const FileBF16 *gate_s, device const FileBF16 *gate_b,
    device const FileWord *up_w, device const FileBF16 *up_s, device const FileBF16 *up_b,
    device const uint *ids, device B *out, GROUP, LANE,
    uint sg [[simdgroup_index_in_threadgroup]]) {
  uint col = 4 * g.x + sg;
  uint row = g.z;
  x += row * 2048;
  uint expert = ids[row * 8 + g.y];
  uint base = (expert * 512 + col) * 2048;
  float gsum = 0, usum = 0;
  for (uint start = lane * 16; start < 2048; start += 512) {
    float4 x0 = float4(*(device const bfloat4 *)(x + start));
    float4 x1 = float4(*(device const bfloat4 *)(x + start + 4));
    float4 x2 = float4(*(device const bfloat4 *)(x + start + 8));
    float4 x3 = float4(*(device const bfloat4 *)(x + start + 12));
    float total = (((x0.x + x0.y) + x0.z) + x0.w) +
                  (((x1.x + x1.y) + x1.z) + x1.w) +
                  (((x2.x + x2.y) + x2.z) + x2.w) +
                  (((x3.x + x3.y) + x3.z) + x3.w);
    uint widx = (base + start) / 8;
    uint gw0 = gate_w[widx], gw1 = gate_w[widx + 1];
    uint uw0 = up_w[widx],   uw1 = up_w[widx + 1];
    float gp0 = fma(x0.w, float((gw0 >> 12) & 15), fma(x0.z, float((gw0 >> 8) & 15), fma(x0.y, float((gw0 >> 4) & 15), x0.x * float(gw0 & 15))));
    float gp1 = fma(x1.w, float((gw0 >> 28) & 15), fma(x1.z, float((gw0 >> 24) & 15), fma(x1.y, float((gw0 >> 20) & 15), x1.x * float((gw0 >> 16) & 15))));
    float gp2 = fma(x2.w, float((gw1 >> 12) & 15), fma(x2.z, float((gw1 >> 8) & 15), fma(x2.y, float((gw1 >> 4) & 15), x2.x * float(gw1 & 15))));
    float gp3 = fma(x3.w, float((gw1 >> 28) & 15), fma(x3.z, float((gw1 >> 24) & 15), fma(x3.y, float((gw1 >> 20) & 15), x3.x * float((gw1 >> 16) & 15))));
    float gdot = ((gp0 + gp1) + gp2) + gp3;

    float up0 = fma(x0.w, float((uw0 >> 12) & 15), fma(x0.z, float((uw0 >> 8) & 15), fma(x0.y, float((uw0 >> 4) & 15), x0.x * float(uw0 & 15))));
    float up1 = fma(x1.w, float((uw0 >> 28) & 15), fma(x1.z, float((uw0 >> 24) & 15), fma(x1.y, float((uw0 >> 20) & 15), x1.x * float((uw0 >> 16) & 15))));
    float up2 = fma(x2.w, float((uw1 >> 12) & 15), fma(x2.z, float((uw1 >> 8) & 15), fma(x2.y, float((uw1 >> 4) & 15), x2.x * float(uw1 & 15))));
    float up3 = fma(x3.w, float((uw1 >> 28) & 15), fma(x3.z, float((uw1 >> 24) & 15), fma(x3.y, float((uw1 >> 20) & 15), x3.x * float((uw1 >> 16) & 15))));
    float udot = ((up0 + up1) + up2) + up3;

    uint gr = (base + start) / 64;
    gsum += fma(float(gate_s[gr]), gdot, float(gate_b[gr]) * total);
    usum += fma(float(up_s[gr]), udot, float(up_b[gr]) * total);
  }
  B gate = B(simd_sum(gsum)), up = B(simd_sum(usum));
  if (!lane)
    out[(row * 8 + g.y) * 512 + col] = B(gate * gate_probability(gate)) * up;
}

inline B routed_down_rank(device const B *xj, device const FileWord *routed,
                          device const FileBF16 *routed_s, device const FileBF16 *routed_b,
                          uint expert, uint col, uint lane) {
  float4 x0 = float4(*(device const bfloat4 *)(xj));
  float4 x1 = float4(*(device const bfloat4 *)(xj + 4));
  float4 x2 = float4(*(device const bfloat4 *)(xj + 8));
  float4 x3 = float4(*(device const bfloat4 *)(xj + 12));
  float total = (((x0.x + x0.y) + x0.z) + x0.w) +
                (((x1.x + x1.y) + x1.z) + x1.w) +
                (((x2.x + x2.y) + x2.z) + x2.w) +
                (((x3.x + x3.y) + x3.z) + x3.w);
  uint base = (expert * 2048 + col) * 512 + lane * 16;
  uint widx = base / 8;
  uint w0 = routed[widx], w1 = routed[widx + 1];
  float p0 = fma(x0.w, float((w0 >> 12) & 15), fma(x0.z, float((w0 >> 8) & 15), fma(x0.y, float((w0 >> 4) & 15), x0.x * float(w0 & 15))));
  float p1 = fma(x1.w, float((w0 >> 28) & 15), fma(x1.z, float((w0 >> 24) & 15), fma(x1.y, float((w0 >> 20) & 15), x1.x * float((w0 >> 16) & 15))));
  float p2 = fma(x2.w, float((w1 >> 12) & 15), fma(x2.z, float((w1 >> 8) & 15), fma(x2.y, float((w1 >> 4) & 15), x2.x * float(w1 & 15))));
  float p3 = fma(x3.w, float((w1 >> 28) & 15), fma(x3.z, float((w1 >> 24) & 15), fma(x3.y, float((w1 >> 20) & 15), x3.x * float((w1 >> 16) & 15))));
  float dot = ((p0 + p1) + p2) + p3;
  uint gr = base / 64;
  B val = B(simd_sum(fma(float(routed_s[gr]), dot, float(routed_b[gr]) * total)));
  return val;
}

// Pure Q4 routed-expert down projection fused with weighted combine + shared
// expert sum. Loops over all 8 routed experts per (row, col), eliminating the
// projected scratch buffer and 40 moe_one_combine dispatches/barriers. Bit-exact
// to moe_one_down + moe_one_combine. Grid (2048/4, rows, 1), width 128.
kernel void moe_routed_down_combine(
    device const B *x,
    device const FileWord *routed, device const FileBF16 *routed_s, device const FileBF16 *routed_b,
    device const uint *ids, device const B *weights, device const B *shared_out,
    device B *out, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]]) {
  uint col = 4 * g.x + sg;
  uint row = g.y;
  device const B *xr = x + row * 8 * 512 + lane * 16;
  device const uint *id = ids + row * 8;
  device const B *w = weights + row * 8;
  B sum = 0;
  for (uint j = 0; j < 8; ++j) {
    B val = routed_down_rank(xr + j * 512, routed, routed_s, routed_b, id[j], col, lane);
    if (!lane)
      sum = B(sum + B(val * w[j]));
  }
  if (!lane)
    out[row * 2048 + col] = B(sum + shared_out[row * 2048 + col]);
}

// One SIMD group per expert, two adjacent output columns. Round the
// weighted values before reducing in the same rank order as the serial path.
kernel void moe_routed_down_parallel(
    device const B *x,
    device const FileWord *routed, device const FileBF16 *routed_s, device const FileBF16 *routed_b,
    device const uint *ids, device const B *weights, device const B *shared_out,
    device B *out, GROUP, LANE, uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup B partial[16];
  uint slot = g.y * 8 + sg;
  device const B *xr = x + slot * 512 + lane * 16;
  for (uint ch = 0; ch < 2; ++ch) {
    B val = routed_down_rank(xr, routed, routed_s, routed_b, ids[slot], g.x * 2 + ch, lane);
    if (!lane)
      partial[2 * sg + ch] = B(val * weights[slot]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && lane < 2) {
    B sum = 0;
    for (uint rank = 0; rank < 8; ++rank)
      sum = B(sum + partial[2 * rank + lane]);
    uint index = g.y * 2048 + 2 * g.x + lane;
    out[index] = B(sum + shared_out[index]);
  }
}

// Each of Qwen4's four residual streams receives the same half-step.
kernel void mtp_correct_residual(device const B *input, device const B *head,
                                 device const B *target, device B *out, GLOBAL) {
  uint channel = i % 2048;
  out[i] = B(float(input[i]) + 0.5f * (float(head[channel]) - float(target[channel])));
}

// Verification of 5-8 rows. Unpack each pair of weight words once
// and stream the corresponding activations across the rows.
// The Q8 specialization requires group size 64. Each accumulator follows
// affine_dot, including its order of additions and four-code Q4 partials.
// p: k, n, bits, group. Grid: (n / 4, 1, 1), width 128.
template <uint BITS, uint N>
kernel void affine_vector_fast(device const B *x, device const FileWord *code,
                               device const FileBF16 *scale,
                               device const FileBF16 *bias, device B *out,
                               PARAM, uint g [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint sgs [[simdgroups_per_threadgroup]], LANE) {
  constexpr uint per = 32u / BITS, width = 2u * per;
  uint k = p[0], n = p[1], group = BITS == 8 ? 64u : p[3];
  uint row = g * sgs + sg;
  if (row >= n)
    return;
  uint base = row * k;
  float sum[N];
#pragma clang loop unroll(full)
  for (uint t = 0; t < N; ++t)
    sum[t] = 0.f;

  for (uint start = lane * width; start < k; start += 32u * width) {
    uint widx = (base + start) / per;
    uint w0 = code[widx], w1 = code[widx + 1u];
    uint gr = (base + start) / group;
    float s = float(scale[gr]), b = float(bias[gr]);
    float4 q[width / 4];
    if (BITS == 8) {
      q[0] = float4(as_type<uchar4>(w0));
      q[1] = float4(as_type<uchar4>(w1));
    } else {
      for (uint i = 0; i < 4; ++i) {
        uint word = (i < 2 ? w0 : w1) >> ((i & 1u) * 16u);
        q[i] = float4(float(word & 15u), float((word >> 4) & 15u),
                      float((word >> 8) & 15u), float((word >> 12) & 15u));
      }
    }
#pragma clang loop unroll(full)
    for (uint t = 0; t < N; ++t) {
      device const bfloat4 *xt = (device const bfloat4 *)(x + t * k + start);
      float total = 0, dot = 0;
      for (uint i = 0; i < width / 4; ++i) {
        float4 v = float4(xt[i]);
        if (BITS == 8) {
          for (uint j = 0; j < 4; ++j) {
            total += v[j];
            dot = fma(v[j], q[i][j], dot);
          }
        } else {
          total += ((v.x + v.y) + v.z) + v.w;
          float partial = v.x * q[i].x;
          for (uint j = 1; j < 4; ++j)
            partial = fma(v[j], q[i][j], partial);
          dot += partial;
        }
      }
      sum[t] += fma(s, dot, b * total);
    }
  }
#pragma clang loop unroll(full)
  for (uint t = 0; t < N; ++t) {
    float v = simd_sum(sum[t]);
    if (!lane)
      out[t * n + row] = B(v);
  }
}
#define AFFINE_FAST(BITS, N)                                                   \
  template [[host_name("affine_vector_fast_q" #BITS "_r" #N)]] kernel void     \
  affine_vector_fast<BITS, N>(device const B *, device const FileWord *,       \
                              device const FileBF16 *, device const FileBF16 *, \
                              device B *, constant uint *, uint, uint, uint,   \
                              uint);
AFFINE_FAST(4, 5) AFFINE_FAST(4, 6) AFFINE_FAST(4, 7) AFFINE_FAST(4, 8)
AFFINE_FAST(8, 5) AFFINE_FAST(8, 6) AFFINE_FAST(8, 7) AFFINE_FAST(8, 8)
#undef AFFINE_FAST
