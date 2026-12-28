// Modular Gemma 4 Mixture-of-Experts kernels (26B-A4B and compatible MoE
// checkpoints). Follows mlx_lm/models/gemma4_text.py Router + SwitchGLU math:
//   router: rms_norm(x, scale * H^-0.5) -> router.proj -> top-k -> softmax(top-k)
//           * per_expert_scale[top-k]
//   experts: sum_k weight_k * down[e_k](geglu(gate[e_k](h2), up[e_k](h2)))
// Prefill (m > 8) gathers the original input rows in the fused GeGLU of
// staged.metal.
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

#include "affine_codes.h"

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

// ---- Sixteen products of a lane with MLX affine codes, group 64 -------------
// Every width adds them in one order.
template <uint BITS>
static inline float g4m_dot16(device const uchar *codes, ulong at,
                              thread const float4 (&x)[4]) {
  uint raw[(BITS + 1) / 2];
  affine_load16<BITS>(codes + at / 16 * (2 * BITS), raw);
  float dot = 0.0f;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i) {
    float4 q = float4(affine_code16<BITS>(raw, 4 * i), affine_code16<BITS>(raw, 4 * i + 1),
                      affine_code16<BITS>(raw, 4 * i + 2), affine_code16<BITS>(raw, 4 * i + 3));
    float last = i ? fma(q.w, x[i].w, dot) : q.w * x[i].w;
    dot = fma(q.x, x[i].x, fma(q.y, x[i].y, fma(q.z, x[i].z, last)));
  }
  return dot;
}

static inline void g4m_load16(device const B *at, thread float4 (&x)[4]) {
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i)
    x[i] = float4(*(device const bfloat4 *)(at + 4 * i));
}

static inline float g4m_total(thread const float4 (&x)[4]) {
  return ((x[0].x + x[0].y) + (x[0].z + x[0].w)) +
         ((x[1].x + x[1].y) + (x[1].z + x[1].w)) +
         ((x[2].x + x[2].y) + (x[2].z + x[2].w)) +
         ((x[3].x + x[3].y) + (x[3].z + x[3].w));
}

// ---- Decode/short-batch fused expert gate+up+GeGLU (m <= 8) -----------------
// Reads x[row] once for both gate[e, o] and up[e, o], whose codes may differ
// in width.
// p: H, MF, K, [gate_group (0->64), up_group (0->64)]. Grid ((MF + 3) / 4, rows * K, 1), width 128.
template <uint GATE, uint UP>
kernel void gemma4_moe_geglu(device const B *x, device const uint *ids,
                             device const uchar *gw,
                             device const FileBF16 *gs,
                             device const FileBF16 *gb,
                             device const uchar *uw,
                             device const FileBF16 *us,
                             device const FileBF16 *ub, device B *mid,
                             G4M_P, G4M_GROUP, G4M_SG, G4M_LANE) {
  uint H = p[0], MF = p[1], K = p[2];
  uint gs_shift = p[3] ? ctz(p[3]) : 6u;
  uint us_shift = p[4] ? ctz(p[4]) : gs_shift;
  uint o = g.x * 4u + sg;
  if (o >= MF)
    return;
  uint slot = g.y, row = slot / K;
  ulong at = (ulong(ids[slot]) * MF + o) * H;
  device const B *xr = x + ulong(row) * H;
  float gsum = 0.0f, usum = 0.0f;
  for (uint start = lane * 16u; start < H; start += 512u) {
    float4 xs[4];
    g4m_load16(xr + start, xs);
    float tot = g4m_total(xs);
    gsum += fma(float(gs[(at + start) >> gs_shift]), g4m_dot16<GATE>(gw, at + start, xs),
                float(gb[(at + start) >> gs_shift]) * tot);
    usum += fma(float(us[(at + start) >> us_shift]), g4m_dot16<UP>(uw, at + start, xs),
                float(ub[(at + start) >> us_shift]) * tot);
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
// p: H, MF, K, [group (0->64)]. Grid ((H + 3) / 4, rows, 1), width 128.
template <uint BITS>
kernel void gemma4_moe_down(device const B *mid, device const uint *ids,
                            device const float *wts,
                            device const uchar *w,
                            device const FileBF16 *s,
                            device const FileBF16 *b, device B *out, G4M_P,
                            G4M_GROUP, G4M_SG, G4M_LANE) {
  uint H = p[0], MF = p[1], K = p[2];
  uint gshift = p[3] ? ctz(p[3]) : 6u;
  uint o = g.x * 4u + sg;
  if (o >= H)
    return;
  uint row = g.y;
  float acc = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint slot = row * K + k;
    ulong at = (ulong(ids[slot]) * H + o) * MF;
    device const B *ms = mid + ulong(slot) * MF;
    float sum = 0.0f;
    for (uint start = lane * 16u; start < MF; start += 512u) {
      ulong gr = (at + start) >> gshift;
      float4 xs[4];
      g4m_load16(ms + start, xs);
      sum += fma(float(s[gr]), g4m_dot16<BITS>(w, at + start, xs),
                 float(b[gr]) * g4m_total(xs));
    }
    float y = g4m_bf(simd_sum(sum));
    acc += g4m_bf(y * wts[slot]);
  }
  if (!lane)
    out[ulong(row) * H + o] = B(acc);
}

#define G4M_GEGLU(GATE, UP)                                                    \
  template [[host_name("gemma4_moe_geglu_q" #GATE "_q" #UP)]] kernel void      \
  gemma4_moe_geglu<GATE, UP>(                                                  \
      device const B *, device const uint *, device const uchar *,             \
      device const FileBF16 *, device const FileBF16 *, device const uchar *,  \
      device const FileBF16 *, device const FileBF16 *, device B *,            \
      constant uint *, uint3, uint, uint);
#define G4M_WIDTH(BITS)                                                        \
  G4M_GEGLU(BITS, 3) G4M_GEGLU(BITS, 4) G4M_GEGLU(BITS, 5) G4M_GEGLU(BITS, 6) G4M_GEGLU(BITS, 8) \
  template [[host_name("gemma4_moe_down_q" #BITS)]] kernel void                \
  gemma4_moe_down<BITS>(device const B *, device const uint *,                 \
                        device const float *, device const uchar *,            \
                        device const FileBF16 *, device const FileBF16 *,      \
                        device B *, constant uint *, uint3, uint, uint);
G4M_WIDTH(3)
G4M_WIDTH(4)
G4M_WIDTH(5)
G4M_WIDTH(6)
G4M_WIDTH(8)
#undef G4M_WIDTH
#undef G4M_GEGLU

// Prefill (m > 8) plans and combines with src/expert_layer.metal.

// Elementwise BF16 add: out[i] = bf16(a[i] + b[i]). p: count.
kernel void gemma4_moe_add(device const B *a, device const B *b, device B *out,
                           G4M_P, uint i [[thread_position_in_grid]]) {
  if (i < p[0])
    out[i] = B(float(a[i]) + float(b[i]));
}
