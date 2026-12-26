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
// p: experts (<= 256), top_k (<= 16), scale. Grid (1, rows, 1), width 256.
kernel void expert_route(device const B *scores, device const float *bias, device uint *ids,
                         device float *weights, EXPERT_P, EXPERT_GROUP, EXPERT_TID, STEP_SG,
                         EXPERT_LANE) {
  uint E = p[0], K = p[1];
  threadgroup float best[8], share[16];
  threadgroup uint at[8], chosen[16];
  float s = 0.0f, mine = -INFINITY;
  if (tid < E) {
    s = 1.0f / (1.0f + precise::exp(-float(scores[ulong(g.y) * E + tid])));
    mine = s + bias[tid];
  }
  for (uint k = 0; k < K; ++k) {
    float top = simd_max(mine);
    uint id = simd_min(mine == top ? tid : 0xffffffffu);
    if (!lane) {
      best[sg] = top;
      at[sg] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
      uint first = 0;
      for (uint i = 1; i < 8u; ++i)
        first = best[i] > best[first] ? i : first;
      chosen[k] = min(at[first], E - 1u); // in range even for NaN scores
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == chosen[k]) {
      share[k] = s;
      mine = -INFINITY;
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

// One SIMD group per row, at most eight candidates per lane. Rank logits
// directly. Normalizing over just the winners cancels the full denominator.
// Lower expert IDs win ties, including ties between lanes. Same p as above.
kernel void expert_route_softmax(device const B *scores, device uint *ids, device float *weights,
                                 EXPERT_P, EXPERT_GROUP, EXPERT_LANE) {
  uint E = p[0], K = p[1];
  float values[8];
  for (uint i = 0; i < 8; ++i) {
    uint id = i * 32 + lane;
    values[i] = id < E ? float(scores[ulong(g.y) * E + id]) : -INFINITY;
  }
  uint chosen = 0;
  float peak = 0, logit = 0;
  for (uint k = 0; k < K; ++k) {
    float best = -INFINITY;
    uint id = 0xffffffffu;
    for (uint i = 0; i < 8; ++i) {
      if (values[i] > best) {
        best = values[i];
        id = i * 32 + lane;
      }
    }
    float top = simd_max(best);
    uint winner = min(simd_min(best == top ? id : 0xffffffffu), E - 1u);
    for (uint i = 0; i < 8; ++i)
      if (i * 32 + lane == winner)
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
// One threadgroup builds 16-row expert tiles and runs of up to 64 rows.
// p: slots (rows * K), E (<= 256), K. Each active slot gets a unique row.
// The inverse map restores the original top-K summation order.
kernel void expert_plan(device const uint *ids, device uint *pos,
                            device uint *owner, device uint *runs,
                            device uint *source, EXPERT_P, EXPERT_TID, EXPERT_LANE) {
  uint slots = p[0];
  threadgroup atomic_uint counts[256];
  threadgroup uint base[256];
  threadgroup uint2 offsets[8];
  atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < slots; s += 256u)
    pos[s] = atomic_fetch_add_explicit(counts + ids[s], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  uint count = atomic_load_explicit(counts + tid, memory_order_relaxed);
  uint first = build_expert_runs<16>(count, owner, nullptr, runs, tid, lane, offsets);
  base[tid] = first;
  // Inactive lanes of the last tile must still load a valid input token.
  for (uint j = count; j < ((count + 15u) & ~15u); ++j)
    source[first + j] = 0;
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
