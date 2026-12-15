// Modular Gemma 4 Mixture-of-Experts kernels (26B-A4B and compatible MoE
// checkpoints). Follows mlx_lm/models/gemma4_text.py Router + SwitchGLU math:
//   router: rms_norm(x, scale * H^-0.5) -> router.proj -> top-k -> softmax(top-k)
//           * per_expert_scale[top-k]
//   experts: sum_k weight_k * down[e_k](geglu(gate[e_k](h2), up[e_k](h2)))
// Prefill (m > 8) reuses affine_staged_q4 in expert-grouped mode (p[4] = 1).
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

#include "file_affine.h"

typedef bfloat B;
#define G4M_P constant uint *p [[buffer(15)]]
#define G4M_GROUP uint3 g [[threadgroup_position_in_grid]]
#define G4M_TID uint tid [[thread_index_in_threadgroup]]
#define G4M_SG uint sg [[simdgroup_index_in_threadgroup]]
#define G4M_LANE uint lane [[thread_index_in_simdgroup]]

static inline float g4m_bf(float x) { return float(B(x)); }

// ---- Router RMSNorm with fused scale * H^-0.5 -------------------------------
// out[r, c] = bf16(x[r, c] * rsqrt(mean(x[r]^2) + eps) * bf16(scale[c] * inv_sqrt_H))
// p: H, inv_sqrt_H_bits, eps_bits. Grid (1, rows, 1), width 256.
kernel void gemma4_moe_router_norm(device const B *x, device const B *scale,
                                   device B *out, G4M_P, G4M_GROUP, G4M_TID,
                                   G4M_SG, G4M_LANE) {
  uint H = p[0];
  float inv_sqrt_h = as_type<float>(p[1]);
  float eps = as_type<float>(p[2]);
  ulong base = ulong(g.y) * H;
  float ss = 0.0f;
  for (uint c = tid; c < H; c += 256u) {
    float v = float(x[base + c]);
    ss = fma(v, v, ss);
  }
  threadgroup float sums[8];
  float part = simd_sum(ss);
  if (!lane)
    sums[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt(simd_sum(lane < 8u ? sums[lane] : 0.0f) / float(H) + eps);
  for (uint c = tid; c < H; c += 256u) {
    float w_eff = g4m_bf(float(scale[c]) * inv_sqrt_h);
    out[base + c] = B(float(x[base + c]) * inv * w_eff);
  }
}

// ---- Router top-k selection + softmax(top-k) * per_expert_scale -------------
// p: E (<= 256), K (<= 16). Grid (1, rows, 1), width 256.
kernel void gemma4_moe_route(device const B *scores,
                             device const B *per_expert_scale,
                             device uint *ids, device float *wts, G4M_P,
                             G4M_GROUP, G4M_TID, G4M_SG, G4M_LANE) {
  uint E = p[0], K = p[1], row = g.y;
  device const B *sr = scores + ulong(row) * E;
  float mine = tid < E ? float(sr[tid]) : -INFINITY;

  threadgroup float sv[8];
  threadgroup uint si[8];
  threadgroup uint chosen[16];
  threadgroup float picked[16];

  for (uint k = 0; k < K; ++k) {
    float best = simd_max(mine);
    uint idx = simd_min(mine == best ? tid : 0xffffffffu);
    if (!lane) {
      sv[sg] = best;
      si[sg] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
      float bv = sv[0];
      uint be = si[0];
      for (uint s = 1; s < 8u; ++s) {
        if (sv[s] > bv || (sv[s] == bv && si[s] < be)) {
          bv = sv[s];
          be = si[s];
        }
      }
      chosen[k] = be;
      picked[k] = bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == chosen[k])
      mine = -INFINITY;
  }

  if (tid)
    return;
  float mx = picked[0];
  for (uint k = 1; k < K; ++k)
    mx = max(mx, picked[k]);
  float ex[16], sum = 0.0f;
  for (uint k = 0; k < K; ++k) {
    ex[k] = exp(picked[k] - mx);
    sum += ex[k];
  }
  for (uint k = 0; k < K; ++k) {
    uint e = chosen[k];
    float prob = g4m_bf(ex[k] / sum);
    ids[row * K + k] = e;
    wts[row * K + k] = g4m_bf(prob * float(per_expert_scale[e]));
  }
}

// ---- One simdgroup dot of BF16 x[0..k) with MLX affine 4-bit group-64 -------
static inline float g4m_q4_dot(device const B *x, device const FileWord *w,
                               device const FileBF16 *s,
                               device const FileBF16 *b, ulong at, uint k,
                               uint lane) {
  float sum = 0.0f;
  for (uint start = lane * 16u; start < k; start += 512u) {
    ulong widx = (at + start) >> 3;
    uint w0 = w[widx], w1 = w[widx + 1u];
    ulong gr = (at + start) >> 6;
    float sc = float(s[gr]), bi = float(b[gr]);
    float4 q0 = float4(float(w0 & 15u), float((w0 >> 4) & 15u),
                       float((w0 >> 8) & 15u), float((w0 >> 12) & 15u));
    float4 q1 = float4(float((w0 >> 16) & 15u), float((w0 >> 20) & 15u),
                       float((w0 >> 24) & 15u), float((w0 >> 28) & 15u));
    float4 q2 = float4(float(w1 & 15u), float((w1 >> 4) & 15u),
                       float((w1 >> 8) & 15u), float((w1 >> 12) & 15u));
    float4 q3 = float4(float((w1 >> 16) & 15u), float((w1 >> 20) & 15u),
                       float((w1 >> 24) & 15u), float((w1 >> 28) & 15u));
    device const B *xs = x + start;
    float4 x0 = float4(*(device const bfloat4 *)(xs));
    float4 x1 = float4(*(device const bfloat4 *)(xs + 4));
    float4 x2 = float4(*(device const bfloat4 *)(xs + 8));
    float4 x3 = float4(*(device const bfloat4 *)(xs + 12));
    float tot = ((x0.x + x0.y) + (x0.z + x0.w)) +
                ((x1.x + x1.y) + (x1.z + x1.w)) +
                ((x2.x + x2.y) + (x2.z + x2.w)) +
                ((x3.x + x3.y) + (x3.z + x3.w));
    float dot = fma(q0.x, x0.x, fma(q0.y, x0.y, fma(q0.z, x0.z, q0.w * x0.w)));
    dot = fma(q1.x, x1.x, fma(q1.y, x1.y, fma(q1.z, x1.z, fma(q1.w, x1.w, dot))));
    dot = fma(q2.x, x2.x, fma(q2.y, x2.y, fma(q2.z, x2.z, fma(q2.w, x2.w, dot))));
    dot = fma(q3.x, x3.x, fma(q3.y, x3.y, fma(q3.z, x3.z, fma(q3.w, x3.w, dot))));
    sum += fma(sc, dot, bi * tot);
  }
  return simd_sum(sum);
}

// ---- Decode/short-batch fused expert gate+up+GeGLU (m <= 8) -----------------
// Reads x[row] once for both gate[e, o] and up[e, o].
// p: H, MF, K. Grid ((MF + 3) / 4, rows * K, 1), width 128.
kernel void gemma4_moe_geglu_q4(device const B *x, device const uint *ids,
                                device const FileWord *gw,
                                device const FileBF16 *gs,
                                device const FileBF16 *gb,
                                device const FileWord *uw,
                                device const FileBF16 *us,
                                device const FileBF16 *ub, device B *mid,
                                G4M_P, G4M_GROUP, G4M_SG, G4M_LANE) {
  uint H = p[0], MF = p[1], K = p[2];
  uint o = g.x * 4u + sg;
  if (o >= MF)
    return;
  uint slot = g.y, row = slot / K;
  ulong at = (ulong(ids[slot]) * MF + o) * H;
  device const B *xr = x + ulong(row) * H;
  float gsum = 0.0f, usum = 0.0f;
  for (uint start = lane * 16u; start < H; start += 512u) {
    ulong widx = (at + start) >> 3;
    ulong gr = (at + start) >> 6;
    device const B *xs = xr + start;
    float4 x0 = float4(*(device const bfloat4 *)(xs));
    float4 x1 = float4(*(device const bfloat4 *)(xs + 4));
    float4 x2 = float4(*(device const bfloat4 *)(xs + 8));
    float4 x3 = float4(*(device const bfloat4 *)(xs + 12));
    float tot = ((x0.x + x0.y) + (x0.z + x0.w)) +
                ((x1.x + x1.y) + (x1.z + x1.w)) +
                ((x2.x + x2.y) + (x2.z + x2.w)) +
                ((x3.x + x3.y) + (x3.z + x3.w));
    {
      uint w0 = gw[widx], w1 = gw[widx + 1u];
      float sc = float(gs[gr]), bi = float(gb[gr]);
      float4 q0 = float4(float(w0 & 15u), float((w0 >> 4) & 15u),
                         float((w0 >> 8) & 15u), float((w0 >> 12) & 15u));
      float4 q1 = float4(float((w0 >> 16) & 15u), float((w0 >> 20) & 15u),
                         float((w0 >> 24) & 15u), float((w0 >> 28) & 15u));
      float4 q2 = float4(float(w1 & 15u), float((w1 >> 4) & 15u),
                         float((w1 >> 8) & 15u), float((w1 >> 12) & 15u));
      float4 q3 = float4(float((w1 >> 16) & 15u), float((w1 >> 20) & 15u),
                         float((w1 >> 24) & 15u), float((w1 >> 28) & 15u));
      float dot = fma(q0.x, x0.x, fma(q0.y, x0.y, fma(q0.z, x0.z, q0.w * x0.w)));
      dot = fma(q1.x, x1.x, fma(q1.y, x1.y, fma(q1.z, x1.z, fma(q1.w, x1.w, dot))));
      dot = fma(q2.x, x2.x, fma(q2.y, x2.y, fma(q2.z, x2.z, fma(q2.w, x2.w, dot))));
      dot = fma(q3.x, x3.x, fma(q3.y, x3.y, fma(q3.z, x3.z, fma(q3.w, x3.w, dot))));
      gsum += fma(sc, dot, bi * tot);
    }
    {
      uint w0 = uw[widx], w1 = uw[widx + 1u];
      float sc = float(us[gr]), bi = float(ub[gr]);
      float4 q0 = float4(float(w0 & 15u), float((w0 >> 4) & 15u),
                         float((w0 >> 8) & 15u), float((w0 >> 12) & 15u));
      float4 q1 = float4(float((w0 >> 16) & 15u), float((w0 >> 20) & 15u),
                         float((w0 >> 24) & 15u), float((w0 >> 28) & 15u));
      float4 q2 = float4(float(w1 & 15u), float((w1 >> 4) & 15u),
                         float((w1 >> 8) & 15u), float((w1 >> 12) & 15u));
      float4 q3 = float4(float((w1 >> 16) & 15u), float((w1 >> 20) & 15u),
                         float((w1 >> 24) & 15u), float((w1 >> 28) & 15u));
      float dot = fma(q0.x, x0.x, fma(q0.y, x0.y, fma(q0.z, x0.z, q0.w * x0.w)));
      dot = fma(q1.x, x1.x, fma(q1.y, x1.y, fma(q1.z, x1.z, fma(q1.w, x1.w, dot))));
      dot = fma(q2.x, x2.x, fma(q2.y, x2.y, fma(q2.z, x2.z, fma(q2.w, x2.w, dot))));
      dot = fma(q3.x, x3.x, fma(q3.y, x3.y, fma(q3.z, x3.z, fma(q3.w, x3.w, dot))));
      usum += fma(sc, dot, bi * tot);
    }
  }
  float gv = g4m_bf(simd_sum(gsum));
  float uv = g4m_bf(simd_sum(usum));
  if (!lane) {
    float z = 0.7978845608f * gv * (1.0f + 0.044715f * gv * gv);
    float act = 0.5f * gv * (1.0f + precise::tanh(clamp(z, -10.0f, 10.0f)));
    mid[ulong(slot) * MF + o] = B(g4m_bf(act) * uv);
  }
}

// ---- Decode/short-batch expert down + weighted combine (m <= 8) -------------
// out[row, o] = bf16(sum_k bf16(bf16(mid[slot] . down[e, o]) * wts[slot])).
// p: H, MF, K. Grid ((H + 3) / 4, rows, 1), width 128.
kernel void gemma4_moe_down_q4(device const B *mid, device const uint *ids,
                               device const float *wts,
                               device const FileWord *w,
                               device const FileBF16 *s,
                               device const FileBF16 *b, device B *out, G4M_P,
                               G4M_GROUP, G4M_SG, G4M_LANE) {
  uint H = p[0], MF = p[1], K = p[2];
  uint o = g.x * 4u + sg;
  if (o >= H)
    return;
  uint row = g.y;
  float acc = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint slot = row * K + k;
    ulong at = (ulong(ids[slot]) * H + o) * MF;
    float y = g4m_bf(g4m_q4_dot(mid + ulong(slot) * MF, w, s, b, at, MF, lane));
    acc += g4m_bf(y * wts[slot]);
  }
  if (!lane)
    out[ulong(row) * H + o] = B(acc);
}

// ---- Expert-grouped prefill planning, scatter, and combine (m > 8) ----------
// Matches affine_staged_q4 expert-grouped mode (p[4] = 1: 32-row tiles in runs
// of 1 or 2 tiles). p: slots (rows * K), E (<= 256). Grid (1, 1, 1), width 256.
kernel void gemma4_moe_plan(device const uint *ids, device uint *pos,
                            device uint *owner, device uint *runs, G4M_P,
                            G4M_TID) {
  uint S = p[0], E = p[1];
  threadgroup uint tiles_sm[256];
  uint count = 0;
  if (tid < E)
    for (uint s = 0; s < S; ++s)
      count += uint(ids[s] == tid);
  uint tiles = (count + 31u) / 32u;
  tiles_sm[tid] = tid < E ? tiles : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint first = 0, run0 = 0, all_runs = 0;
  for (uint e = 0; e < 256u; ++e) {
    uint t = tiles_sm[e], r = (t + 1u) / 2u;
    if (e < tid) {
      first += t;
      run0 += r;
    }
    all_runs += r;
  }
  if (tid == 0)
    runs[0] = all_runs;
  if (tid >= E || !count)
    return;
  for (uint j = 0; j < tiles; ++j)
    owner[first + j] = tid;
  for (uint j = 0; j < tiles; j += 2u)
    runs[1u + run0 + j / 2u] = (first + j) | (min(2u, tiles - j) << 24);
  uint at = first * 32u;
  for (uint s = 0; s < S; ++s)
    if (ids[s] == tid)
      pos[s] = at++;
}

// Gather each slot's input row into its packed expert-ordered position.
// p: H (multiple of 4), K. Grid (slots, 1, 1), width 256.
kernel void gemma4_moe_pack(device const B *x, device const uint *pos,
                            device B *packed, G4M_P, G4M_GROUP, G4M_TID) {
  uint H = p[0], K = p[1], s = g.x;
  device const bfloat4 *src = (device const bfloat4 *)(x + ulong(s / K) * H);
  device bfloat4 *dst = (device bfloat4 *)(packed + ulong(pos[s]) * H);
  for (uint j = tid; j < H / 4u; j += 256u)
    dst[j] = src[j];
}

// Weighted sum of expert-grouped down outputs into row order.
// p: H, K, rows. Grid ((rows * H + 255) / 256, 1, 1), width 256.
kernel void gemma4_moe_combine(device const B *y, device const uint *pos,
                               device const float *wts, device B *out, G4M_P,
                               uint i [[thread_position_in_grid]]) {
  uint H = p[0], K = p[1];
  if (i >= p[2] * H)
    return;
  uint row = i / H, o = i % H;
  float acc = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint slot = row * K + k;
    acc += g4m_bf(float(y[ulong(pos[slot]) * H + o]) * wts[slot]);
  }
  out[i] = B(acc);
}

// Elementwise BF16 add: out[i] = bf16(a[i] + b[i]). p: count.
kernel void gemma4_moe_add(device const B *a, device const B *b, device B *out,
                           G4M_P, uint i [[thread_position_in_grid]]) {
  if (i < p[0])
    out[i] = B(float(a[i]) + float(b[i]));
}
