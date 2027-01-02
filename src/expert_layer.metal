// Kernels of mixture-of-experts layers (src/expert_layer.h). The routers
// and the products of a few rows are here; a prompt chunk plans its slots here
// and multiplies them with src/staged.metal. MXFP4 steps and chunks share
// the E2M1 decoder and the matrix tile in src/nemochonk_moe.metal.
#include "step_products.h"

#include "expert_runs.h"

#define EXPERT_P constant uint *p [[buffer(15)]]
#define EXPERT_GROUP uint3 g [[threadgroup_position_in_grid]]
#define EXPERT_TID uint tid [[thread_index_in_threadgroup]]
#define EXPERT_LANE uint lane [[thread_index_in_simdgroup]]

// The experts of a row, highest sigmoid(score) + bias first and the lower ID
// between equals, and weights = scale * sigmoid / (sum of the chosen ones).
// p: experts (<= 512), top_k (<= 32), scale. Grid (1, rows, 1), width 256.
kernel void expert_route(device const B *scores, device const float *bias, device uint *ids,
                         device float *weights, EXPERT_P, EXPERT_GROUP, EXPERT_TID, STEP_SG,
                         EXPERT_LANE) {
  uint E = p[0], K = p[1];
  threadgroup float best[8], share[32];
  threadgroup uint at[8], chosen[32];
  float s0 = 0.0f, mine0 = -INFINITY, s1 = 0.0f, mine1 = -INFINITY;
  if (tid < E) {
    s0 = 1.0f / (1.0f + precise::exp(-float(scores[ulong(g.y) * E + tid])));
    mine0 = s0 + bias[tid];
  }
  uint tid1 = tid + 256u;
  if (tid1 < E) {
    s1 = 1.0f / (1.0f + precise::exp(-float(scores[ulong(g.y) * E + tid1])));
    mine1 = s1 + bias[tid1];
  }
  for (uint k = 0; k < K; ++k) {
    // Lower expert ID wins ties between mine0 and mine1.
    float mine = mine1 > mine0 ? mine1 : mine0;
    uint eid = mine1 > mine0 ? tid1 : tid;
    float top = simd_max(mine);
    uint id = simd_min(mine == top ? eid : 0xffffffffu);
    if (!lane) {
      best[sg] = top;
      at[sg] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
      uint first = 0;
      for (uint i = 1; i < 8u; ++i)
        if (best[i] > best[first] || (best[i] == best[first] && at[i] < at[first]))
          first = i;
      chosen[k] = min(at[first], E - 1u); // in range even for NaN scores
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == chosen[k]) {
      share[k] = s0;
      mine0 = -INFINITY;
    } else if (tid1 == chosen[k]) {
      share[k] = s1;
      mine1 = -INFINITY;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid)
    return;
  float sum = 1e-20f;
  for (uint k = 0; k < K; ++k)
    sum += share[k];
  for (uint k = 0; k < K; ++k) {
    ids[g.y * K + k] = chosen[k];
    weights[g.y * K + k] = share[k] / sum * as_type<float>(p[2]);
  }
}

// One SIMD group per row, up to 16 candidates per lane (<= 512 experts, <= 32
// selected). Rank logits directly. Normalizing over just the winners cancels
// the full denominator. Lower expert IDs win ties, including across lanes.
kernel void expert_route_softmax(device const B *scores, device uint *ids, device float *weights,
                                 EXPERT_P, EXPERT_GROUP, EXPERT_LANE) {
  uint E = p[0], K = p[1];
  uint batches = (E + 31u) / 32u;
  float values[16];
  for (uint i = 0; i < batches; ++i) {
    uint id = i * 32u + lane;
    values[i] = id < E ? float(scores[ulong(g.y) * E + id]) : -INFINITY;
  }
  uint chosen = 0;
  float peak = 0, logit = 0;
  for (uint k = 0; k < K; ++k) {
    float best = -INFINITY;
    uint id = 0xffffffffu;
    for (uint i = 0; i < batches; ++i) {
      if (values[i] > best) {
        best = values[i];
        id = i * 32u + lane;
      }
    }
    float top = simd_max(best);
    uint winner = min(simd_min(best == top ? id : 0xffffffffu), E - 1u);
    for (uint i = 0; i < batches; ++i)
      if (i * 32u + lane == winner)
        values[i] = -INFINITY;
    if (!k)
      peak = top;
    if (lane == k) {
      chosen = winner;
      logit = top;
    }
  }
  float share = lane < K ? precise::exp(logit - peak) : 0.0f;
  float sum = simd_sum(share);
  if (lane < K) {
    ids[g.y * K + lane] = chosen;
    weights[g.y * K + lane] = share / sum * as_type<float>(p[2]);
  }
}

// ---- One-row steps and verify blocks -----------------------------------------
// mid[slot, n] = silu(gate) * up of the slot's expert, from its row's scaled
// residual and squares (src/step_ops.h). One output per SIMD group.
// p: H, F, top_k, group, eps. Grid (F / 4, rows * top_k, 1), width 128.
template <uint BITS>
kernel void expert_glu(device const B *x, device const float *squares, device const uint *ids,
                       device const uint *gw, device const B *gs, device const B *gb,
                       device const uint *uw, device const B *us, device const B *ub,
                       device B *mid, EXPERT_P, EXPERT_GROUP, STEP_SG, EXPERT_LANE) {
  uint H = p[0], F = p[1], n = g.x * 4u + sg, row = g.y / p[2];
  if (n >= F)
    return;
  uint at = ids[g.y] * F + n;
  step_column c[2] = {step_column_at<BITS>(gw, gs, gb, at, H),
                      step_column_at<BITS>(uw, us, ub, at, H)};
  float sum[1][2];
  step_dots<BITS, 1, 2>(x + ulong(row) * H, c, H, p[3], 1, lane, sum);
  float inv = step_inverse(squares, row, H, as_type<float>(p[4]), lane);
  float gate = simd_sum(sum[0][0]) * inv, up = simd_sum(sum[0][1]) * inv;
  if (!lane)
    mid[ulong(g.y) * F + n] = B(step_silu_gate::apply(gate) * up);
}

// x[row, n] += the weighted outputs of the row's experts, two per SIMD group.
// p: F, H, top_k, group. Grid (H / 8, rows, 1), width 128.
template <uint BITS>
kernel void expert_down(device const B *mid, device const uint *ids, device const float *weights,
                        device const uint *w, device const B *scales, device const B *biases,
                        device B *x, EXPERT_P, EXPERT_GROUP, STEP_SG, EXPERT_LANE) {
  uint F = p[0], H = p[1], K = p[2], n = (g.x * 4u + sg) * 2u;
  if (n >= H)
    return;
  float2 total = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint slot = g.y * K + k, at = ids[slot] * H + n;
    step_column c[2] = {step_column_at<BITS>(w, scales, biases, at, F),
                        step_column_at<BITS>(w, scales, biases, at + 1u, F)};
    float sum[1][2];
    step_dots<BITS, 1, 2>(mid + ulong(slot) * F, c, F, p[3], 1, lane, sum);
    total += weights[slot] * float2(sum[0][0], sum[0][1]);
  }
  total = simd_sum(total);
  if (lane < 2u) {
    ulong at = ulong(g.y) * H + n + lane;
    x[at] = B(float(x[at]) + total[lane]);
  }
}

#define EXPERT_WIDTH(NAME, BITS)                                                                   \
  template [[host_name("expert_glu_" #NAME)]] kernel void expert_glu<BITS>(                       \
      device const B *, device const float *, device const uint *, device const uint *,            \
      device const B *, device const B *, device const uint *, device const B *, device const B *, \
      device B *, constant uint *, uint3, uint, uint);                                             \
  template [[host_name("expert_down_" #NAME)]] kernel void expert_down<BITS>(                     \
      device const B *, device const uint *, device const float *, device const uint *,            \
      device const B *, device const B *, device B *, constant uint *, uint3, uint, uint);
EXPERT_WIDTH(q4, 4)
EXPERT_WIDTH(q5, 5)
EXPERT_WIDTH(q6, 6)
EXPERT_WIDTH(q8, 8)
#define X(TYPE, NAME) EXPERT_WIDTH(NAME, GGML + TYPE)
QD_GGML_TYPES(X)
#undef X

// ---- Prompt chunks: slots grouped by expert ----------------------------------
// One 256-thread group builds 16-row expert tiles and runs of up to 64 rows
// for up to 512 experts (two experts per thread). Each active slot gets a
// unique row, and the inverse map restores the original top-K summation order.
// p: slots (rows * K), E (<= 512), K.
kernel void expert_plan(device const uint *ids, device uint *pos,
                            device uint *owner, device uint *runs,
                            device uint *source, EXPERT_P, EXPERT_TID, EXPERT_LANE) {
  uint slots = p[0], E = p[1], sg = tid / 32u;
  threadgroup atomic_uint counts[512];
  threadgroup uint base[512];
  threadgroup uint2 offsets[16];
  atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
  atomic_store_explicit(counts + tid + 256u, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < slots; s += 256u)
    pos[s] = atomic_fetch_add_explicit(counts + ids[s], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  uint c0 = tid < E ? atomic_load_explicit(counts + tid, memory_order_relaxed) : 0u;
  uint c1 = tid + 256u < E ? atomic_load_explicit(counts + tid + 256u, memory_order_relaxed) : 0u;
  uint t0 = (c0 + 15u) / 16u, g0 = (c0 + 63u) / 64u;
  uint t1 = (c1 + 15u) / 16u, g1 = (c1 + 63u) / 64u;
  uint f0 = simd_prefix_exclusive_sum(t0), u0 = simd_prefix_exclusive_sum(g0);
  uint f1 = simd_prefix_exclusive_sum(t1), u1 = simd_prefix_exclusive_sum(g1);
  if (lane == 31u) {
    offsets[sg] = uint2(f0 + t0, u0 + g0);
    offsets[8u + sg] = uint2(f1 + t1, u1 + g1);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 32u) {
    uint2 pair = lane < 16u ? offsets[lane] : uint2(0u);
    uint t = simd_prefix_exclusive_sum(pair.x);
    uint g = simd_prefix_exclusive_sum(pair.y);
    if (lane < 16u)
      offsets[lane] = uint2(t, g);
    if (lane == 16u)
      runs[0] = g;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  f0 += offsets[sg].x;
  u0 += offsets[sg].y;
  for (uint j = 0; j < t0; ++j)
    owner[f0 + j] = tid;
  for (uint j = 0; j < t0; j += 4u) {
    uint nt = min(4u, t0 - j);
    uint rr = min(nt * 16u, c0 - j * 16u);
    uint trim8 = (nt * 16u - rr) >> 3;
    runs[++u0] = (f0 + j) | (nt << 24) | (trim8 << 28);
  }
  uint b0 = f0 * 16u;
  base[tid] = b0;
  for (uint j = c0; j < ((c0 + 15u) & ~15u); ++j)
    source[b0 + j] = 0u;

  f1 += offsets[8u + sg].x;
  u1 += offsets[8u + sg].y;
  for (uint j = 0; j < t1; ++j)
    owner[f1 + j] = tid + 256u;
  for (uint j = 0; j < t1; j += 4u) {
    uint nt = min(4u, t1 - j);
    uint rr = min(nt * 16u, c1 - j * 16u);
    uint trim8 = (nt * 16u - rr) >> 3;
    runs[++u1] = (f1 + j) | (nt << 24) | (trim8 << 28);
  }
  uint b1 = f1 * 16u;
  base[tid + 256u] = b1;
  for (uint j = c1; j < ((c1 + 15u) & ~15u); ++j)
    source[b1 + j] = 0u;

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < slots; s += 256u) {
    uint at = base[ids[s]] + pos[s];
    pos[s] = at;
    source[at] = s / p[2];
  }
}

// Weighted sum of expert-grouped down outputs into row order.
// p: H, K, rows. Grid ((rows * H + 255) / 256, 1, 1), width 256.
kernel void expert_combine(device const B *y, device const uint *pos,
                               device const float *wts, device B *out, EXPERT_P,
                               uint i [[thread_position_in_grid]]) {
  uint H = p[0], K = p[1];
  if (i >= p[2] * H)
    return;
  uint row = i / H, o = i % H;
  float acc = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint slot = row * K + k;
    acc += float(B(float(y[ulong(pos[slot]) * H + o]) * wts[slot]));
  }
  out[i] = B(acc);
}
