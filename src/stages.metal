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
  uint selected[8];
  float prob[8];
  for (uint j = 0; j < 8; j++) {
    v[j] = float(logits[row * 256 + j * 32 + lane]);
    mx = max(mx, v[j]);
  }
  mx = simd_max(mx);
  if (p[0] > 1) {
    // Several rows take MLX's softmax_single_row: 64 threads sum the
    // exponentials of four contiguous logits each, each SIMD group reduces
    // its threads, the two groups add, and every value is scaled by 1/sum.
    for (uint part = 0; part < 2; part++) {
      float local = 0;
      for (uint i = 0; i < 4; i++)
        local += fast::exp(float(logits[row * 256 + part * 128 + lane * 4 + i]) - mx);
      sum += simd_sum(local);
    }
    float inv = 1 / sum;
    for (uint j = 0; j < 8; j++)
      v[j] = float(B(fast::exp(v[j] - mx) * inv));
  } else {
    for (uint j = 0; j < 8; j++) {
      v[j] = exp(v[j] - mx);
      sum += v[j];
    }
    sum = simd_sum(sum);
    for (uint j = 0; j < 8; j++)
      v[j] = float(B(v[j] / sum));
  }
  float total = 0;
  for (uint r = 0; r < 8; r++) {
    float best = -1;
    uint id = 0;
    for (uint j = 0; j < 8; j++)
      if (v[j] >= best) {
        best = v[j];
        id = j * 32 + lane;
      }
    float winning = simd_max(best);
    uint winner = simd_max(best == winning ? id : 0u);
    if (lane == winner % 32)
      v[winner / 32] = -1;
    selected[7 - r] = winner;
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
// Each entry packs a first tile and the number of tiles in a <=64-row run.
template <uint TILE_ROWS>
inline void build_expert_runs(device const uint *counts, device uint *base,
                              device uint *owner, device uint *total,
                              device uint *runs) {
  uint at = 0, used = 0;
  for (uint e = 0; e < 256; e++) {
    base[e] = at;
    uint tiles = (counts[e] + TILE_ROWS - 1) / TILE_ROWS;
    for (uint j = 0; j < tiles; j++)
      owner[at / TILE_ROWS + j] = e;
    for (uint j = 0; j < tiles; j += 64 / TILE_ROWS)
      runs[++used] = (at / TILE_ROWS + j) | min(64u / TILE_ROWS, tiles - j) << 24;
    at += tiles * TILE_ROWS;
  }
  total[0] = at;
  runs[0] = used;
}
kernel void expert_offsets(device const uint *counts, device uint *base,
                           device uint *owner, device uint *total,
                           device uint *runs, GLOBAL) {
  if (!i)
    build_expert_runs<32>(counts, base, owner, total, runs);
}
kernel void expert_offsets16(device const uint *counts, device uint *base,
                             device uint *owner, device uint *total,
                             device uint *runs, GLOBAL) {
  if (!i)
    build_expert_runs<16>(counts, base, owner, total, runs);
}
kernel void pack_tokens(device const B *x, device const uint *ids,
                        device const uint *ordinal, device const uint *base,
                        device B *packed, device uint *inverse, GROUP, LANE) {
  uint tag = g.x, pos = base[ids[tag]] + ordinal[tag];
  if (!lane)
    inverse[tag] = pos;
  for (uint j = lane; j < 2048; j += 32)
    packed[pos * 2048 + j] = x[tag / 8 * 2048 + j];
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
template <uint BITS, uint R>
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
        for (uint j = 0; j < 4; ++j)
          v[at + j] = float(x[start + at + j]);
        if (BITS == 8) {
          for (uint j = 0; j < 4; ++j)
            total += v[at + j];
        } else {
          total += ((v[at] + v[at + 1]) + v[at + 2]) + v[at + 3];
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
        for (uint j = 0; j < 4; ++j) {
          uint i = start + at + j;
          v[at + j] = float3(x[i], x[k + i], x[2 * k + i]);
        }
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
        for (uint j = 0; j < 4; ++j)
          for (uint t = 0; t < N; ++t)
            v[at + j][t] = float(x[t * k + start + at + j]);
        for (uint t = 0; t < N; ++t) {
          if (BITS == 8) {
            for (uint j = 0; j < 4; ++j)
              total[t] += v[at + j][t];
          } else {
            total[t] += ((v[at][t] + v[at + 1][t]) + v[at + 2][t]) + v[at + 3][t];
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
