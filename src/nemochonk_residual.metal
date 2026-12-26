// NemoChonk wide residual on Metal (docs/nemochonk.md#wide-residual-on-metal-srcnemochonk_residual).
// The three F32 residual streams [rows, S, dim]: the embedding into every
// stream, a branch's write and the readout before the final norm. A branch's
// read and RMSNorm is ncm_read_norm (src/nemochonk_moe.metal); the block
// assembly is in src/nemochonk_residual.c.
#include <metal_stdlib>
using namespace metal;

typedef bfloat B;

#define NCR_P constant uint *p [[buffer(15)]]
#define NCR_GROUP uint3 g [[threadgroup_position_in_grid]]
#define NCR_TID uint tid [[thread_index_in_threadgroup]]
#define NCR_SG uint sg [[simdgroup_index_in_threadgroup]]
#define NCR_LANE uint lane [[thread_index_in_simdgroup]]

static inline float ncr_sigmoid(float x) {
  return 1.0f / (1.0f + precise::exp(-x));
}

// out[r, s, c] = fma(code, scale, bias) of embedding row ids[r] for every
// stream s: an affine table (bits 4 or 8, codes packed LSB first, 32 / bits a
// word, BF16 scale and bias per group). p: n, S, bits, group. Grid
// (ceil(n / 256), rows), width 256.
kernel void ncr_embed(device const uint *ids, device const uint *w,
                      device const B *scales, device const B *biases,
                      device float *out, NCR_P, NCR_GROUP, NCR_TID) {
  uint n = p[0], S = p[1], bits = p[2], group = p[3];
  uint c = g.x * 256u + tid;
  if (c >= n)
    return;
  ulong at = ulong(ids[g.y]) * n + c;
  float v;
  if (bits == 0) {
    v = float(((device const B *)w)[at]);
  } else {
    uint per = 32u / bits;
    uint code = (w[at / per] >> (bits * uint(at % per))) & ((1u << bits) - 1u);
    v = fma(float(code), float(scales[at / group]), float(biases[at / group]));
  }
  device float *o = out + ulong(g.y) * S * n + c;
  for (uint s = 0; s < S; ++s)
    o[s * n] = v;
}

// dst[r, s] = (1 - max_forget * sigmoid(-keep[s])) * src[r, s]
//             + 2 * sigmoid(write[s]) * u[r], u BF16 or F32 [rows, n]; logits
// F32 [S]. dst may be src (each thread reads its elements before writing
// them). p: n, S, u is F32, max_forget bits. Grid (ceil(n / 256), rows),
// width 256.
kernel void ncr_write(device const float *src, device const uchar *u,
                      device const float *wl, device const float *rl,
                      device float *dst, NCR_P, NCR_GROUP, NCR_TID) {
  uint n = p[0], S = p[1], f32 = p[2];
  float mf = as_type<float>(p[3]);
  uint c = g.x * 256u + tid;
  if (c >= n)
    return;
  ulong row = ulong(g.y) * n + c;
  float uv = f32 ? ((device const float *)u)[row]
                 : float(((device const B *)u)[row]);
  ulong at = ulong(g.y) * S * n + c;
  for (uint s = 0; s < S; ++s) {
    float keep = 1.0f - mf * ncr_sigmoid(-rl[s]);
    float wr = 2.0f * ncr_sigmoid(wl[s]);
    dst[at + s * n] = fma(uv, wr, src[at + s * n] * keep);
  }
}

// pre[r] = sum_s sigmoid(logit[s]) * x[r, s] (F32, before the final norm);
// out[r] = bf16(pre * rsqrt(mean(pre^2) + eps) * w). The same arithmetic as
// ncm_read_norm. p: n, S (<= 4), eps bits. Grid (1, rows), width 256.
kernel void ncr_readout(device const float *x, device const float *logit,
                        device const B *w, device B *out, device float *pre,
                        NCR_P, NCR_GROUP, NCR_TID, NCR_SG, NCR_LANE) {
  uint n = p[0], S = p[1];
  float eps = as_type<float>(p[2]);
  float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < S; ++s)
    a[s] = ncr_sigmoid(logit[s]);
  device const float *xr = x + ulong(g.y) * S * n;
  device float *pr = pre + ulong(g.y) * n;
  float ss = 0.0f;
  for (uint c = tid; c < n; c += 256u) {
    float v = 0.0f;
    for (uint s = 0; s < S; ++s)
      v = fma(a[s], xr[s * n + c], v);
    pr[c] = v;
    ss = fma(v, v, ss);
  }
  threadgroup float sums[8];
  float part = simd_sum(ss);
  if (!lane)
    sums[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = precise::rsqrt(simd_sum(lane < 8u ? sums[lane] : 0.0f) / float(n) + eps);
  device B *o = out + ulong(g.y) * n;
  for (uint c = tid; c < n; c += 256u)
    o[c] = B(pr[c] * inv * float(w[c]));
}
