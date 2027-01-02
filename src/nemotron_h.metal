// Nemotron-H (nemotron_h) kernels: quantized embedding, RMSNorm, the Mamba2
// mixer (causal depthwise conv + SiLU, FP32 selective-state recurrence, gated
// group RMSNorm), BF16 KV append, and the sigmoid-routed ReLU^2 MoE (per-slot
// matvecs up to eight rows; expert-grouped affine_staged_q4 above).
// Projections reuse ink_affine_q4_r* / affine_staged_q4, attention reuses
// kv_flash_prefill_d128_* and the head reuses vocab_argmax.
//
// Rounding follows mlx_lm/models/nemotron_h.py on BF16 activations: each
// MLX op's BF16 output is rounded where the reference materializes it. The
// recurrence is the token-at-a-time form (mlx_lm ssm_update_kernel), used for
// prefill too, so prefill is near (not bit-equal to) MLX's chunked ssm_attn.
#include "step_products.h"
#include "file_affine.h"

#define NH_P constant uint *p [[buffer(15)]]
#define NH_GROUP uint3 g [[threadgroup_position_in_grid]]
#define NH_TID uint tid [[thread_index_in_threadgroup]]
#define NH_SG uint sg [[simdgroup_index_in_threadgroup]]
#define NH_LANE uint lane [[thread_index_in_simdgroup]]

static inline float nh_bf(float x) { return float(B(x)); }

static inline float nh_sigmoid(float x) {
  return x >= 0.0f ? 1.0f / (1.0f + exp(-x)) : exp(x) / (1.0f + exp(x));
}

// BF16 SiLU as MLX evaluates x * sigmoid(x) on BF16 arrays.
static inline float nh_silu_bf(float x) { return nh_bf(x * nh_bf(nh_sigmoid(x))); }

// Sum over a 256-thread threadgroup (8 simdgroups).
static inline float nh_sum256(float v, threadgroup float *sm, uint sg,
                              uint lane) {
  v = simd_sum(v);
  if (!lane)
    sm[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint s = 0; s < 8u; ++s)
    t += sm[s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// ---- Quantized embedding (MLX affine 4-bit, group 64) ----------------------
// mx.dequantize: scale * q + bias on BF16 operands.
// p: H. Grid (1, rows, 1), width 256.
kernel void nh_embed_q4(device const uint *ids, device const FileWord *codes,
                        device const FileBF16 *scales,
                        device const FileBF16 *biases, device B *out, NH_P,
                        NH_GROUP, NH_TID) {
  uint H = p[0], row = g.y;
  ulong wb = ulong(ids[row]) * H, sb = ulong(ids[row]) * (H / 64u);
  for (uint c = tid; c < H; c += 256u) {
    uint word = codes[(wb + c) >> 3];
    float q = float((word >> ((c & 7u) * 4u)) & 15u);
    float s = float(scales[sb + c / 64u]), b = float(biases[sb + c / 64u]);
    out[ulong(row) * H + c] = B(nh_bf(s * q) + b);
  }
}

// Quantized embedding fused with layer 0's RMSNorm (bit-exact with
// nh_embed_q4 + nh_rmsnorm). Writes both x (residual) and h (normed).
// p: H (<= 4096), eps_bits. Grid (1, rows, 1), width 256.
kernel void nh_embed_q4_norm(device const uint *ids,
                             device const FileWord *codes,
                             device const FileBF16 *scales,
                             device const FileBF16 *biases, device const B *w,
                             device B *out_x, device B *out_h, NH_P, NH_GROUP,
                             NH_TID, NH_SG, NH_LANE) {
  uint H = p[0], row = g.y;
  float eps = as_type<float>(p[1]);
  ulong wb = ulong(ids[row]) * H, sb = ulong(ids[row]) * (H / 64u);
  ulong base = ulong(row) * H;
  float v[16];
  uint n = 0;
  float sq = 0.0f;
  for (uint c = tid; c < H; c += 256u) {
    uint word = codes[(wb + c) >> 3];
    float q = float((word >> ((c & 7u) * 4u)) & 15u);
    float sc = float(scales[sb + c / 64u]), bi = float(biases[sb + c / 64u]);
    float x = nh_bf(nh_bf(sc * q) + bi);
    out_x[base + c] = B(x);
    v[n++] = x;
    sq = fma(x, x, sq);
  }
  threadgroup float sm[8];
  float inv = rsqrt(nh_sum256(sq, sm, sg, lane) / float(H) + eps);
  n = 0;
  for (uint c = tid; c < H; c += 256u)
    out_h[base + c] = B(float(w[c]) * nh_bf(v[n++] * inv));
}

// ---- RMSNorm (mx.fast.rms_norm: w * bf16(x * rsqrt(mean(x^2) + eps))) -------
// p: H, eps_bits, in_row_offset, out_row_offset. Grid (1, rows, 1), width 256.
kernel void nh_rmsnorm(device const B *x, device const B *w, device B *out,
                       NH_P, NH_GROUP, NH_TID, NH_SG, NH_LANE) {
  uint H = p[0];
  float eps = as_type<float>(p[1]);
  device const B *xr = x + ulong(g.y + p[2]) * H;
  device B *o = out + ulong(g.y + p[3]) * H;
  float sq = 0.0f;
  for (uint c = tid; c < H; c += 256u) {
    float v = float(xr[c]);
    sq = fma(v, v, sq);
  }
  threadgroup float sm[8];
  float inv = rsqrt(nh_sum256(sq, sm, sg, lane) / float(H) + eps);
  for (uint c = tid; c < H; c += 256u)
    o[c] = B(float(w[c]) * nh_bf(float(xr[c]) * inv));
}

// ---- Elementwise ------------------------------------------------------------
// p: count. Grid ((count + 255) / 256, 1, 1), width 256.
kernel void nh_add(device const B *a, device const B *b, device B *out, NH_P,
                   uint i [[thread_position_in_grid]]) {
  if (i < p[0])
    out[i] = B(float(a[i]) + float(b[i]));
}

// Residual add fused with the next block's RMSNorm. With has_c the mixer
// output is bf16(b + c) first (MoE: routed + shared), as the reference adds.
// sum = bf16(a + mix); norm = w * bf16(sum * rsqrt(mean(sum^2) + eps)).
// p: H (<= 4096), eps_bits, has_c, do_norm. Grid (1, rows, 1), width 256.
kernel void nh_add_norm(device const B *a, device const B *b,
                        device const B *c, device const B *w, device B *sum,
                        device B *norm, NH_P, NH_GROUP, NH_TID, NH_SG,
                        NH_LANE) {
  uint H = p[0], has_c = p[2], do_norm = p[3];
  float eps = as_type<float>(p[1]);
  ulong base = ulong(g.y) * H;
  float v[16];
  uint n = 0;
  float sq = 0.0f;
  for (uint col = tid; col < H; col += 256u) {
    float m = float(b[base + col]);
    if (has_c)
      m = nh_bf(m + float(c[base + col]));
    float s = nh_bf(float(a[base + col]) + m);
    sum[base + col] = B(s);
    v[n++] = s;
    sq = fma(s, s, sq);
  }
  if (!do_norm)
    return;
  threadgroup float sm[8];
  float inv = rsqrt(nh_sum256(sq, sm, sg, lane) / float(H) + eps);
  n = 0;
  for (uint col = tid; col < H; col += 256u)
    norm[base + col] = B(float(w[col]) * nh_bf(v[n++] * inv));
}

// relu2 = square(maximum(x, 0)). p: count.
kernel void nh_relu2(device const B *x, device B *out, NH_P,
                     uint i [[thread_position_in_grid]]) {
  if (i < p[0]) {
    float v = max(float(x[i]), 0.0f);
    out[i] = B(v * v);
  }
}

// ---- Mamba2 causal depthwise conv (kernel 4) + bias + SiLU ------------------
// proj: in_proj output [rows, stride]; the conv input is columns
// [in_off, in_off + C). weight [C, 4] (oldest tap first), bias [C].
// state: BF16 [3, C], the last three conv inputs (t-3, t-2, t-1).
// out: [rows, C] = silu(conv + bias).
// p: rows, stride, in_off, C. Grid ((C + 255) / 256, 1, 1), width 256.
kernel void nh_conv(device const B *proj, device const B *w,
                    device const B *bias, device B *state, device B *out, NH_P,
                    uint c [[thread_position_in_grid]]) {
  uint rows = p[0], stride = p[1], off = p[2], C = p[3];
  if (c >= C)
    return;
  float w0 = float(w[c * 4u]), w1 = float(w[c * 4u + 1u]);
  float w2 = float(w[c * 4u + 2u]), w3 = float(w[c * 4u + 3u]);
  float bb = float(bias[c]);
  float s0 = float(state[c]), s1 = float(state[C + c]),
        s2 = float(state[2u * C + c]);
  for (uint r = 0; r < rows; ++r) {
    float xin = float(proj[ulong(r) * stride + off + c]);
    float acc = s0 * w0;
    acc = fma(s1, w1, acc);
    acc = fma(s2, w2, acc);
    acc = fma(xin, w3, acc);
    out[ulong(r) * C + c] = B(nh_silu_bf(nh_bf(nh_bf(acc) + bb)));
    s0 = s1;
    s1 = s2;
    s2 = xin;
  }
  state[c] = B(s0);
  state[C + c] = B(s1);
  state[2u * C + c] = B(s2);
}

// ---- Mamba2 selective state update (state 128, head_dim 64) -----------------
// conv: [rows, C] = x (d_inner) | B (groups * 128) | C (groups * 128).
// proj: in_proj output; dt for head h at column dt_off + h.
// state: FP32 [heads, 64, 128]. out: BF16 [rows, d_inner] = C.s + D x.
// dt = clip(softplus(dt + dt_bias), lo, hi); s = exp(-exp(A_log) dt) s + x dt B.
// p: rows, proj_stride, dt_off, C, d_inner, heads_per_group, lo_bits, hi_bits.
// Grid (heads, 16, 1), width 128: simdgroup sg owns d = 4 g.y + sg and each
// lane four state columns.
kernel void nh_ssm(device const B *conv, device const B *proj,
                   device const B *a_log, device const B *dvec,
                   device const B *dt_bias, device float *state, device B *out,
                   NH_P, NH_GROUP, NH_SG, NH_LANE) {
  uint rows = p[0], ps = p[1], dt_off = p[2], C = p[3], di = p[4], hpg = p[5];
  float lo = as_type<float>(p[6]), hi = as_type<float>(p[7]);
  uint h = g.x, d = g.y * 4u + sg, grp = h / hpg;
  uint n_groups = (C - di) / 256u;
  uint b_off = di + grp * 128u + lane * 4u;
  uint c_off = di + n_groups * 128u + grp * 128u + lane * 4u;
  float A = -exp(float(a_log[h]));
  float Dh = float(dvec[h]), dtb = float(dt_bias[h]);
  device float4 *st = (device float4 *)(state + (ulong(h) * 64u + d) * 128u) + lane;
  float4 s = *st;
  for (uint r = 0; r < rows; ++r) {
    float raw = float(proj[ulong(r) * ps + dt_off + h]) + dtb;
    // nn.softplus = logaddexp(x, 0) = max(x, 0) + log(1 + exp(-|x|)).
    float dt = max(raw, 0.0f) + log(1.0f + exp(-fabs(raw)));
    dt = clamp(dt, lo, hi);
    float dA = exp(A * dt);
    device const B *cr = conv + ulong(r) * C;
    float x = float(cr[h * 64u + d]);
    float4 bv = float4(*(device const bfloat4 *)(cr + b_off));
    float4 cv = float4(*(device const bfloat4 *)(cr + c_off));
    float xdt = x * dt;
    s = s * dA + xdt * bv;
    float acc = simd_sum(s.x * cv.x + s.y * cv.y + s.z * cv.z + s.w * cv.w);
    if (!lane)
      out[ulong(r) * di + h * 64u + d] = B(acc + x * Dh);
  }
  *st = s;
}

// ---- Gated group RMSNorm (MambaRMSNormGated) --------------------------------
// v = silu(gate) * y; per group: w * bf16(v * rsqrt(mean(v^2) + eps)).
// gate: in_proj columns [0, d_inner). p: d_inner, group, proj_stride, eps_bits.
// Grid (groups, rows, 1), width 256; group <= 2048.
kernel void nh_gated_norm(device const B *y, device const B *proj,
                          device const B *w, device B *out, NH_P, NH_GROUP,
                          NH_TID, NH_SG, NH_LANE) {
  uint di = p[0], G = p[1], ps = p[2];
  float eps = as_type<float>(p[3]);
  uint row = g.y, base = g.x * G;
  float v[8];
  uint n = 0;
  float sq = 0.0f;
  for (uint c = tid; c < G; c += 256u) {
    float gate = float(proj[ulong(row) * ps + base + c]);
    float val = nh_bf(nh_silu_bf(gate) * float(y[ulong(row) * di + base + c]));
    v[n++] = val;
    sq = fma(val, val, sq);
  }
  threadgroup float sm[8];
  float inv = rsqrt(nh_sum256(sq, sm, sg, lane) / float(G) + eps);
  n = 0;
  for (uint c = tid; c < G; c += 256u)
    out[ulong(row) * di + base + c] =
        B(float(w[base + c]) * nh_bf(v[n++] * inv));
}

// ---- BF16 KV append (head_dim 128, linear cache [n_kv, cap, 128]) ----------
// p: start_pos, cap, n_kv. Grid (2 * n_kv, rows, 1), width 128.
kernel void nh_kv_append(device const B *k, device const B *v, device B *kc,
                         device B *vc, NH_P, NH_GROUP, NH_TID) {
  uint start = p[0], cap = p[1], nkv = p[2];
  bool is_v = g.x >= nkv;
  uint h = is_v ? g.x - nkv : g.x, row = g.y;
  device const B *src = (is_v ? v : k) + (ulong(row) * nkv + h) * 128u + tid;
  device B *dst = (is_v ? vc : kc) + (ulong(h) * cap + start + row) * 128u + tid;
  *dst = *src;
}

// ---- Split-K GQA decode attention (BF16 cache, head_dim 128, no RoPE) -------
// One threadgroup per (KV head, row, key part); simdgroup j is query head
// kv * gqa + j, so the gqa heads share each staged 32-key K/V tile. Each lane
// scores one key of the tile against its head's query (log2 domain, scale and
// log2(e) folded into q), then accumulates four output channels.
// partial: [rows, n_heads, parts, 130] = (max, sum, o[128]), the layout
// kv_decode_reduce_d128 reads.
// p: start, cap, parts, n_heads, n_kv, scale_bits. Grid (n_kv, rows, parts),
// width 32 * gqa (gqa <= 16).
kernel void nh_attn_decode(device const B *q, device const B *kc,
                           device const B *vc, device float *partial, NH_P,
                           NH_GROUP, NH_TID, NH_SG, NH_LANE,
                           uint3 tpg [[threads_per_threadgroup]]) {
  uint threads = tpg.x;
  uint start = p[0], cap = p[1], parts = p[2], n_heads = p[3], n_kv = p[4];
  float scale = as_type<float>(p[5]) * 1.4426950408889634f;
  uint kv = g.x, row = g.y, part = g.z, gqa = n_heads / n_kv;
  uint h = kv * gqa + sg;
  uint q_pos = start + row, span = q_pos + 1u;
  uint per = (span + parts - 1u) / parts;
  uint k_lo = min(span, part * per), k_hi = min(span, k_lo + per);

  threadgroup B tk[32][130]; // padded: lane-per-key reads hit distinct banks
  threadgroup B tv[32][128];
  threadgroup float tq[16][128];
  device const B *qr = q + (ulong(row) * n_heads + h) * 128u + lane * 4u;
  for (uint j = 0; j < 4u; ++j)
    tq[sg][lane * 4u + j] = float(qr[j]) * scale;

  device const B *kh = kc + ulong(kv) * cap * 128u;
  device const B *vh = vc + ulong(kv) * cap * 128u;
  float m = -1e30f, l = 0.0f;
  float4 o = float4(0.0f);
  for (uint first = k_lo; first < k_hi; first += 32u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t < 32u * 16u; t += threads) {
      uint key = t >> 4, ch = (t & 15u) * 8u;
      uint kp = min(first + key, k_hi - 1u);
      device const B *ks = kh + ulong(kp) * 128u + ch;
      device const B *vs = vh + ulong(kp) * 128u + ch;
      for (uint j = 0; j < 8u; ++j) {
        tk[key][ch + j] = ks[j];
        tv[key][ch + j] = vs[j];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool valid = first + lane < k_hi;
    float s = 0.0f;
    for (uint c = 0; c < 128u; ++c)
      s = fma(tq[sg][c], float(tk[lane][c]), s);
    s = valid ? s : -INFINITY;
    float m_new = max(m, simd_max(s));
    float alpha = exp2(m - m_new);
    float pr = valid ? exp2(s - m_new) : 0.0f;
    l = l * alpha + simd_sum(pr);
    o *= alpha;
    m = m_new;
    uint n = min(32u, k_hi - first);
    for (uint j = 0; j < n; ++j) {
      float w = simd_shuffle(pr, (ushort)j);
      o = fma(float4(w), float4(*(threadgroup const bfloat4 *)&tv[j][lane * 4u]), o);
    }
  }
  device float *dst = partial + ((ulong(row) * n_heads + h) * parts + part) * 130u;
  if (!lane) {
    dst[0] = m;
    dst[1] = l;
  }
  for (uint j = 0; j < 4u; ++j)
    dst[2u + lane * 4u + j] = o[j];
}

// ---- MoE router --------------------------------------------------------------
// logits = bf16(x . gate_w); s = sigmoid(f32); pick top_k by s + bias;
// weights = s[picked] (/ sum + 1e-20 when norm) * scale.
// p: H, E (<= 512), K (<= 32), scale_bits, norm. Grid (1, rows, 1), width 256; H % 128 == 0.
kernel void nh_moe_route(device const B *x, device const B *gw,
                         device const float *bias, device uint *ids,
                         device float *wts, NH_P, NH_GROUP, NH_TID, NH_SG,
                         NH_LANE) {
  uint H = p[0], E = p[1], K = p[2], norm = p[4];
  float scale = as_type<float>(p[3]);
  uint row = g.y;
  threadgroup float score[512], pick[512];
  device const B *xr = x + ulong(row) * H;
  for (uint e = sg; e < E; e += 8u) {
    device const B *wr = gw + ulong(e) * H;
    float acc = 0.0f;
    for (uint c = lane * 4u; c < H; c += 128u) {
      float4 a = float4(*(device const bfloat4 *)(xr + c));
      float4 b = float4(*(device const bfloat4 *)(wr + c));
      acc = fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, acc))));
    }
    acc = simd_sum(acc);
    if (!lane) {
      float s = nh_sigmoid(nh_bf(acc));
      score[e] = s;
      pick[e] = s + bias[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Parallel top-k (2 experts per thread at width 256): highest pick, lowest ID on ties.
  threadgroup float sv[8];
  threadgroup uint si[8], chosen[32];
  uint tid1 = tid + 256u;
  float mine0 = tid < E ? pick[tid] : -INFINITY;
  float mine1 = tid1 < E ? pick[tid1] : -INFINITY;
  for (uint k = 0; k < K; ++k) {
    float mine = mine1 > mine0 ? mine1 : mine0;
    uint eid = mine1 > mine0 ? tid1 : tid;
    float best = simd_max(mine);
    uint idx = simd_min(mine == best ? eid : 0xFFFFFFFFu);
    if (!lane) {
      sv[sg] = best;
      si[sg] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
      float bv = sv[0];
      uint be = si[0];
      for (uint s = 1; s < 8u; ++s)
        if (sv[s] > bv || (sv[s] == bv && si[s] < be)) {
          bv = sv[s];
          be = si[s];
        }
      chosen[k] = min(be, E - 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == chosen[k])
      mine0 = -INFINITY;
    else if (tid1 == chosen[k])
      mine1 = -INFINITY;
  }
  if (tid)
    return;
  float w[32], sum = 0.0f;
  for (uint k = 0; k < K; ++k) {
    w[k] = score[chosen[k]];
    sum += w[k];
  }
  for (uint k = 0; k < K; ++k) {
    float wk = (norm && K > 1u) ? w[k] / (sum + 1e-20f) : w[k];
    ids[row * K + k] = chosen[k];
    wts[row * K + k] = wk * scale;
  }
}

// One simdgroup's dot of BF16 x[0, k) with an MLX affine 4-bit row whose
// first element is element `at` of the packed tensor (groups of 64).
static inline float nh_q4_dot(device const B *x, device const FileWord *w,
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
    float tot = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w)) +
                ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
    float dot = fma(q0.x, x0.x, fma(q0.y, x0.y, fma(q0.z, x0.z, q0.w * x0.w)));
    dot = fma(q1.x, x1.x, fma(q1.y, x1.y, fma(q1.z, x1.z, fma(q1.w, x1.w, dot))));
    dot = fma(q2.x, x2.x, fma(q2.y, x2.y, fma(q2.z, x2.z, fma(q2.w, x2.w, dot))));
    dot = fma(q3.x, x3.x, fma(q3.y, x3.y, fma(q3.z, x3.z, fma(q3.w, x3.w, dot))));
    sum += fma(sc, dot, bi * tot);
  }
  return simd_sum(sum);
}

// ---- Routed experts: fc1 (ReLU^2) -------------------------------------------
// w/s/b: switch_mlp.fc1 [E, I, H/8] / [E, I, H/64].
// mid[slot, o] = bf16(relu(bf16(x . fc1[e, o]))^2), slot = row * K + k.
// p: H, I, K, slot_elems (0: I * H). Grid (I / 4, rows * K, 1), width 128.
kernel void nh_moe_fc1(device const B *x, device const uint *ids,
                       device const FileWord *w, device const FileBF16 *s,
                       device const FileBF16 *b, device B *mid, NH_P, NH_GROUP,
                       NH_SG, NH_LANE) {
  uint H = p[0], I = p[1], K = p[2];
  ulong slot_elems = p[3] ? ulong(p[3]) : ulong(I) * H;
  uint o = g.x * 4u + sg;
  if (o >= I)
    return;
  uint slot = g.y, row = slot / K;
  ulong at = ulong(ids[slot]) * slot_elems + ulong(o) * H;
  float y = nh_bf(nh_q4_dot(x + ulong(row) * H, w, s, b, at, H, lane));
  if (!lane) {
    float v = max(y, 0.0f);
    mid[ulong(slot) * I + o] = B(v * v);
  }
}

// ---- Routed experts: fc2 and the weighted combine ---------------------------
// out[row, o] = bf16(sum_k f32(bf16(mid[slot] . fc2[e, o])) * w[slot]).
// p: H, I, K, slot_elems (0: H * I). Grid (H / 4, rows, 1), width 128.
kernel void nh_moe_fc2(device const B *mid, device const uint *ids,
                       device const float *wts, device const FileWord *w,
                       device const FileBF16 *s, device const FileBF16 *b,
                       device B *out, NH_P, NH_GROUP, NH_SG, NH_LANE) {
  uint H = p[0], I = p[1], K = p[2];
  ulong slot_elems = p[3] ? ulong(p[3]) : ulong(H) * I;
  uint o = g.x * 4u + sg;
  if (o >= H)
    return;
  uint row = g.y;
  float acc = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint slot = row * K + k;
    ulong at = ulong(ids[slot]) * slot_elems + ulong(o) * I;
    float y = nh_bf(nh_q4_dot(mid + ulong(slot) * I, w, s, b, at, I, lane));
    acc += y * wts[slot];
  }
  if (!lane)
    out[ulong(row) * H + o] = B(acc);
}

// Generic ReLU^2 routed experts for 5/6/8-bit MLX affine and packed GGML banks
// (including NVFP4), sharing step_products.h's row dot kernels. Advancing the
// base pointers by the slot offset in 64-bit avoids 32-bit element overflow on
// 512-expert banks and supports heterogeneous Bolt SSD pool slots.
template <uint BITS>
static inline step_column nh_slot_col(device const uint *w, device const B *s,
                                      device const B *b, uint slot_id,
                                      ulong slot_elems, uint row, uint K) {
  ulong elem0 = ulong(slot_id) * slot_elems;
  if constexpr (BITS >= GGML) {
    device const uint *ws =
        (device const uint *)((device const uchar *)w + ggml_bytes<BITS - GGML>(elem0));
    return step_column_at<BITS>(ws, s, b, row, K);
  } else {
    device const uint *ws = w + (elem0 * BITS) / 32ul;
    device const B *ss = s + (elem0 >> 6);
    device const B *bs = b + (elem0 >> 6);
    return step_column_at<BITS>(ws, ss, bs, row, K);
  }
}

template <uint BITS>
kernel void nh_moe_fc1_t(device const B *x, device const uint *ids,
                         device const uint *w, device const B *s,
                         device const B *b, device B *mid, NH_P, NH_GROUP,
                         NH_SG, NH_LANE) {
  uint H = p[0], I = p[1], K = p[2];
  ulong slot_elems = p[3] ? ulong(p[3]) : ulong(I) * H;
  uint o = g.x * 4u + sg;
  if (o >= I)
    return;
  uint slot = g.y, row = slot / K;
  step_column c[1] = {nh_slot_col<BITS>(w, s, b, ids[slot], slot_elems, o, H)};
  float sum[1][1];
  step_dots<BITS, 1, 1>(x + ulong(row) * H, c, H, 64u, 1, lane, sum);
  float y = nh_bf(simd_sum(sum[0][0]));
  if (!lane) {
    float v = max(y, 0.0f);
    mid[ulong(slot) * I + o] = B(v * v);
  }
}

template <uint BITS>
kernel void nh_moe_fc2_t(device const B *mid, device const uint *ids,
                         device const float *wts, device const uint *w,
                         device const B *s, device const B *b,
                         device B *out, NH_P, NH_GROUP, NH_SG, NH_LANE) {
  uint H = p[0], I = p[1], K = p[2];
  ulong slot_elems = p[3] ? ulong(p[3]) : ulong(H) * I;
  uint o = g.x * 4u + sg;
  if (o >= H)
    return;
  uint row = g.y;
  float acc = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint slot = row * K + k;
    step_column c[1] = {nh_slot_col<BITS>(w, s, b, ids[slot], slot_elems, o, I)};
    float sum[1][1];
    step_dots<BITS, 1, 1>(mid + ulong(slot) * I, c, I, 64u, 1, lane, sum);
    float y = nh_bf(simd_sum(sum[0][0]));
    acc += y * wts[slot];
  }
  if (!lane)
    out[ulong(row) * H + o] = B(acc);
}

#define NH_MOE_WIDTH(NAME, BITS)                                               \
  template [[host_name("nh_moe_fc1_" #NAME)]] kernel void nh_moe_fc1_t<BITS>(  \
      device const B *, device const uint *, device const uint *,              \
      device const B *, device const B *, device B *, constant uint *, uint3,  \
      uint, uint);                                                             \
  template [[host_name("nh_moe_fc2_" #NAME)]] kernel void nh_moe_fc2_t<BITS>(  \
      device const B *, device const uint *, device const float *,             \
      device const uint *, device const B *, device const B *, device B *,     \
      constant uint *, uint3, uint, uint);
NH_MOE_WIDTH(q5, 5)
NH_MOE_WIDTH(q6, 6)
NH_MOE_WIDTH(q8, 8)
#define X(TYPE, NAME) NH_MOE_WIDTH(NAME, GGML + TYPE)
QD_GGML_TYPES(X)
#undef X

// ---- Routed experts grouped by expert (chunks above eight rows) ------------
// The projections run as affine_staged_* in its expert-grouped mode (p[4] =
// 1: runs of one or two 32-row tiles), so each weight tile is dequantized once
// for up to 64 of an expert's rows instead of once per (row, slot).
// Plan, per expert e in slot order (deterministic): pos[slot] = its packed
// row; owner[tile] = e; runs[0] = run count, runs[1 + r] = first tile |
// tiles << 24. Padded rows are computed but never read back.
// p: slots (rows * K), experts (<= 512). Grid (1, 1, 1), width 256.
kernel void nh_moe_plan(device const uint *ids, device uint *pos,
                        device uint *owner, device uint *runs, NH_P, NH_TID) {
  uint S = p[0], E = p[1];
  threadgroup uint tiles_sm[512];
  uint counts[2] = {0u, 0u};
  for (uint pass = 0; pass < 2u; ++pass) {
    uint e = tid + pass * 256u;
    uint c = 0u;
    if (e < E)
      for (uint s = 0; s < S; ++s)
        c += uint(ids[s] == e);
    counts[pass] = c;
    tiles_sm[e] = e < E ? (c + 31u) / 32u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint all_runs = 0u;
  for (uint pass = 0; pass < 2u; ++pass) {
    uint me = tid + pass * 256u;
    uint first = 0u, run0 = 0u, total = 0u;
    for (uint e = 0; e < E; ++e) {
      uint t = tiles_sm[e], r = (t + 1u) / 2u;
      if (e < me) {
        first += t;
        run0 += r;
      }
      total += r;
    }
    if (pass == 0u)
      all_runs = total;
    if (me < E && counts[pass]) {
      uint tiles = tiles_sm[me];
      for (uint j = 0; j < tiles; ++j)
        owner[first + j] = me;
      for (uint j = 0; j < tiles; j += 2u) {
        uint nt = min(2u, tiles - j);
        uint rr = min(nt * 32u, counts[pass] - j * 32u);
        uint trim8 = (nt * 32u - rr) >> 3;
        runs[1u + run0 + j / 2u] = (first + j) | (nt << 24) | (trim8 << 28);
      }
      uint at = first * 32u;
      for (uint s = 0; s < S; ++s)
        if (ids[s] == me)
          pos[s] = at++;
    }
  }
  if (tid == 0)
    runs[0] = all_runs;
}

// Each slot's input row into its packed row. p: H (multiple of 4), K.
// Grid (slots, 1, 1), width 256.
kernel void nh_moe_pack(device const B *x, device const uint *pos,
                        device B *packed, NH_P, NH_GROUP, NH_TID) {
  uint H = p[0], K = p[1], s = g.x;
  device const bfloat4 *src = (device const bfloat4 *)(x + ulong(s / K) * H);
  device bfloat4 *dst = (device bfloat4 *)(packed + ulong(pos[s]) * H);
  for (uint j = tid; j < H / 4u; j += 256u)
    dst[j] = src[j];
}

// out[row, o] = bf16(sum_k f32(y[pos[slot], o]) * w[slot]): nh_moe_fc2's
// combine over the grouped fc2's per-slot BF16 outputs, in slot order.
// p: H, K, rows. Grid ((rows * H + 255) / 256, 1, 1), width 256.
kernel void nh_moe_combine(device const B *y, device const uint *pos,
                           device const float *wts, device B *out, NH_P,
                           uint i [[thread_position_in_grid]]) {
  uint H = p[0], K = p[1];
  if (i >= p[2] * H)
    return;
  uint row = i / H, o = i % H;
  float acc = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint slot = row * K + k;
    acc += float(y[ulong(pos[slot]) * H + o]) * wts[slot];
  }
  out[i] = B(acc);
}
