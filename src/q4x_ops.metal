// Parameterized Metal 4 kernels for Qwen4-Exp (Qwen3.8-Flash-Next, model_type
// qwen4_exp / qwen4_exp_text): 4-stream hyper-connections, 16-head PLE (128 or
// 160 dim/head), index cache append, and QSA sparse selected attention (BF16
// and NVFP4 KV) for arbitrary query/KV head counts (D = 256).
// Linear projections, GatedDeltaNet, dense attention, and 512-expert SwiGLU MoE
// reuse layer_ops.metal, step_ops.metal, staged.metal, expert_layer.metal, and
// sparse.metal's 4-head indexer kernels unchanged.
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

typedef bfloat B;
#include "bf16_gate.h"
#include "file_affine.h"
#include "nvfp4.h"

#define Q4X_P constant uint *p [[buffer(15)]]
#define Q4X_GROUP uint3 g [[threadgroup_position_in_grid]]
#define Q4X_TID uint tid [[thread_index_in_threadgroup]]
#define Q4X_SG uint sg [[simdgroup_index_in_threadgroup]]
#define Q4X_LANE uint lane [[thread_index_in_simdgroup]]

static inline float q4x_sum256(float v, threadgroup float *sm, uint sg, uint lane) {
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

// Replicate [rows, H] token embeddings into [rows, C * H] residual streams.
// p: H, C, rows. Grid ((rows * C * H + 255) / 256, 1, 1), width 256.
kernel void q4x_embed_repeat(device const B *in, device B *out, Q4X_P,
                             uint i [[thread_position_in_grid]]) {
  uint H = p[0], C = p[1], total = p[2] * C * H;
  if (i >= total)
    return;
  uint row = i / (C * H), col = i % H;
  out[i] = in[ulong(row) * H + col];
}

// Per-stream RMSNorm over [rows, C, H]. When offset != 0, weight is stored as
// (w - 1) and evaluated as (1 + w).
// p: H, C, offset, eps_bits. Grid (C, rows, 1), width 256.
kernel void q4x_hc_norm(device const B *x, device const FileBF16 *w, device B *out,
                        Q4X_P, Q4X_GROUP, Q4X_TID, Q4X_SG, Q4X_LANE) {
  uint H = p[0], C = p[1], offset = p[2];
  float eps = as_type<float>(p[3]);
  uint stream = g.x, row = g.y;
  ulong base = (ulong(row) * C + stream) * H;
  ulong wbase = ulong(stream) * H;
  float sq = 0.0f;
  for (uint j = tid; j < H; j += 256u) {
    float v = float(x[base + j]);
    sq = fma(v, v, sq);
  }
  threadgroup float sm[8];
  float inv = precise::rsqrt(q4x_sum256(sq, sm, sg, lane) / float(H) + eps);
  for (uint j = tid; j < H; j += 256u) {
    float wt = float(w[wbase + j]);
    if (offset)
      wt = 1.0f + wt;
    out[base + j] = B(float(x[base + j]) * inv * wt);
  }
}

// Hyper-connection bottleneck activation: z = x * 0.25; out = bf16(z * sigmoid(z)).
// p: count. Grid ((count + 255) / 256, 1, 1), width 256.
kernel void q4x_hc_low(device const B *x, device B *out, Q4X_P,
                       uint i [[thread_position_in_grid]]) {
  if (i >= p[0])
    return;
  float z = float(x[i]) * 0.25f;
  out[i] = B(z / (1.0f + exp(-z)));
}

// Weighted stream mix: out[row, col] = bf16((1/C) * sum_s sigmoid(mix[row, s, col]) * normed[row, s, col]).
// p: H, C, rows. Grid ((rows * H + 255) / 256, 1, 1), width 256.
kernel void q4x_hc_mix(device const B *mix, device const B *normed, device B *out,
                       Q4X_P, uint i [[thread_position_in_grid]]) {
  uint H = p[0], C = p[1], rows = p[2];
  if (i >= rows * H)
    return;
  uint row = i / H, col = i % H;
  ulong base = ulong(row) * C * H + col;
  float acc = 0.0f;
  for (uint s = 0; s < C; ++s) {
    ulong idx = base + ulong(s) * H;
    float g = 1.0f / (1.0f + exp(-float(mix[idx])));
    acc = fma(g, float(normed[idx]), acc);
  }
  out[i] = B(acc / float(C));
}

// Hyper-connection injection gate: out = bf16(2 * sigmoid(x * 0.25)).
// p: count. Grid ((count + 255) / 256, 1, 1), width 256.
kernel void q4x_hc_inject(device const B *x, device B *out, Q4X_P,
                          uint i [[thread_position_in_grid]]) {
  if (i >= p[0])
    return;
  out[i] = B(2.0f / (1.0f + exp(-float(x[i]) * 0.25f)));
}

// Split fused [rows, L + C] down+inject output and apply both activations:
// low[r, j] = bf16(z / (1 + exp(-z))), inject[r, k] = bf16(2 / (1 + exp(-z))).
// p: L, C, rows. Grid ((rows * (L + C) + 255) / 256, 1, 1), width 256.
kernel void q4x_hc_low_inject(device const B *x, device B *low, device B *inj,
                              Q4X_P, uint i [[thread_position_in_grid]]) {
  uint L = p[0], C = p[1], stride = L + C;
  if (i >= p[2] * stride)
    return;
  uint row = i / stride, col = i % stride;
  float z = float(x[i]) * 0.25f;
  float denom = 1.0f + exp(-z);
  if (col < L)
    low[ulong(row) * L + col] = B(z / denom);
  else
    inj[ulong(row) * C + (col - L)] = B(2.0f / denom);
}

// Residual update into C streams: y[r, s, c] = bf16(x[r, s, c] + bf16(branch[r, c] * gate[r, s])).
// p: H, C, rows. Grid ((rows * C * H + 255) / 256, 1, 1), width 256.
kernel void q4x_residual_write(device const B *x, device const B *branch,
                               device const B *gate, device B *y, Q4X_P,
                               uint i [[thread_position_in_grid]]) {
  uint H = p[0], C = p[1], streams = C * H;
  if (i >= p[2] * streams)
    return;
  uint row = i / streams, stream = (i % streams) / H, col = i % H;
  float add = float(B(float(branch[ulong(row) * H + col]) * float(gate[ulong(row) * C + stream])));
  y[i] = B(float(x[i]) + add);
}

// ---- PLE (Per-Layer Embeddings) --------------------------------------------

// Unpack 16-head 4-bit group-32 PLE rows into BF16 [rows, ple_dim].
// Each head row has (hd/2) code bytes + (hd/32) BF16 scales + (hd/32) BF16 biases.
// p: rows, ple_dim, hd, row_bytes. Grid ((rows * ple_dim + 255) / 256, 1, 1), width 256.
kernel void q4x_ple_dequant(device const uchar *packed, device const FileBF16 *weight_scale,
                            device B *out, Q4X_P, uint i [[thread_position_in_grid]]) {
  uint rows = p[0], dim = p[1], hd = p[2], rb = p[3];
  if (i >= rows * dim)
    return;
  uint col = i % hd, blk = i / hd;
  device const uchar *row = packed + ulong(blk) * rb;
  uint byte = row[col >> 1];
  uint q = (col & 1u) ? (byte >> 4) : (byte & 15u);
  uint ng = hd >> 5, grp = col >> 5;
  device const B *scales = (device const B *)(row + (hd >> 1));
  B val = B(fma(float(q), float(scales[grp]), float(scales[ng + grp])));
  out[i] = val * B(float(weight_scale[0]));
}

// Copy BF16 PLE rows from GGUF directly into [rows, ple_dim].
// p: count. Grid ((count + 255) / 256, 1, 1), width 256.
kernel void q4x_ple_rows_bf16(device const B *packed, device B *out, Q4X_P,
                              uint i [[thread_position_in_grid]]) {
  if (i < p[0])
    out[i] = packed[i];
}

// Unpack Q8_0 PLE rows from GGUF (32 weights per 34-byte block) into BF16.
// p: count. Grid ((count + 255) / 256, 1, 1), width 256.
kernel void q4x_ple_rows_q8_0(device const char *packed, device B *out, Q4X_P,
                              uint i [[thread_position_in_grid]]) {
  if (i >= p[0])
    return;
  device const char *block = packed + ulong(i / 32u) * 34u;
  out[i] = B(float(*(device const half *)block) * float(block[2u + (i & 31u)]));
}

// PLE signed-sqrt gate per (stream, row):
// dot = sum_c(keys[r, s, c] * queries[r, s, c]) / sqrt(H);
// gated[r, s, c] = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6))) * values[r, c].
// p: H, C, inv_sqrt_H_bits. Grid (C, rows, 1), width 256.
kernel void q4x_ple_gate(device const B *keys, device const B *queries,
                         device const B *values, device B *gated, Q4X_P,
                         Q4X_GROUP, Q4X_TID, Q4X_SG, Q4X_LANE) {
  uint H = p[0], C = p[1];
  float inv_sqrt = as_type<float>(p[2]);
  uint stream = g.x, row = g.y;
  ulong base = (ulong(row) * C + stream) * H;
  float sum = 0.0f;
  for (uint c = tid; c < H; c += 256u)
    sum += float(B(float(keys[base + c]) * float(queries[base + c])));
  threadgroup float sm[8];
  float dot = float(B(q4x_sum256(sum, sm, sg, lane))) * inv_sqrt;
  B sr = B(sign(dot) * precise::sqrt(max(abs(dot), float(B(1e-6f)))));
  B gate = gate_probability(sr);
  ulong vbase = ulong(row) * H;
  for (uint c = tid; c < H; c += 256u)
    gated[base + c] = gate * values[vbase + c];
}

// PLE 4-tap dilated-3 causal conv + SiLU + add to hidden + gated.
// p: rows, start, streams (C * H). Grid ((rows * streams + 255) / 256, 1, 1), width 256.
kernel void q4x_ple_conv(device const B *hidden, device const B *gated,
                         device const B *normed, device const B *prior,
                         device const FileBF16 *weights, device B *out, Q4X_P,
                         uint i [[thread_position_in_grid]]) {
  uint rows = p[0], streams = p[2];
  int start = int(p[1]);
  if (i >= rows * streams)
    return;
  int row = int(i / streams);
  uint col = i % streams;
  float acc = 0.0f;
  for (int tap = 0; tap < 4; ++tap) {
    int local = row + 3 * tap - 9;
    int absolute = start + local;
    B input = B(0);
    if (local >= 0)
      input = normed[ulong(local) * streams + col];
    else if (absolute >= 0)
      input = prior[ulong(absolute % 9) * streams + col];
    acc = fma(float(input), float(weights[ulong(col) * 4u + uint(tap)]), acc);
  }
  B conv = B(acc);
  B act = conv * gate_probability(conv);
  out[i] = hidden[i] + B(gated[i] + act);
}

// Save the last up to 9 rows of normed into the 9-slot PLE conv ring.
// p: rows, start, streams. Grid ((rows * streams + 255) / 256, 1, 1), width 256.
kernel void q4x_ple_save_conv(device const B *normed, device B *state, Q4X_P,
                              uint i [[thread_position_in_grid]]) {
  uint rows = p[0], start = p[1], streams = p[2];
  if (i >= rows * streams)
    return;
  uint r = i / streams, col = i % streams;
  if (r + 9u >= rows)
    state[ulong((start + r) % 9u) * streams + col] = normed[i];
}

// ---- Sparse indexer append & parameterized QSA selected attention ----------

// Append 128-wide index keys from raw[r, raw_off..raw_off+128) into index_cache[start+r]
// and record positions[start+r] = start+r.
// p: start, rows, raw_stride, raw_off. Grid ((rows * 128 + 255) / 256, 1, 1), width 256.
kernel void q4x_index_append(device const B *raw, device B *index_cache,
                             device int *positions, Q4X_P,
                             uint i [[thread_position_in_grid]]) {
  uint start = p[0], rows = p[1], stride = p[2], off = p[3];
  if (i >= rows * 128u)
    return;
  uint row = i / 128u, col = i % 128u;
  index_cache[ulong(start + row) * 128u + col] = raw[ulong(row) * stride + off + col];
  if (!col)
    positions[start + row] = int(start + row);
}

// Normalize and partial-RoPE the 4 index query heads of raw[row, 0..512) at
// positions start + row, writing iq[(row * 4 + h) * 128 + j].
// p: start, offset_norm, eps_bits, theta_bits. Grid (4, rows, 1), width 32.
kernel void q4x_index_q_rope(device const B *raw, device const FileBF16 *weight, device B *out,
                             Q4X_P, Q4X_GROUP, Q4X_LANE) {
  uint start = p[0], offset = p[1];
  float eps = as_type<float>(p[2]), theta = as_type<float>(p[3]);
  uint h = g.x, row = g.y;
  ulong base = ulong(row) * 640u + ulong(h) * 128u;
  float v[4], sq = 0.0f;
  for (uint k = 0; k < 4u; ++k) {
    v[k] = float(raw[base + lane * 4u + k]);
    sq = fma(v[k], v[k], sq);
  }
  float inv = precise::rsqrt(simd_sum(sq) / 128.0f + eps);
  for (uint k = 0; k < 4u; ++k) {
    uint j = lane * 4u + k;
    float wt = float(weight[j]);
    if (offset)
      wt = 1.0f + wt;
    v[k] = float(B(v[k] * inv * wt));
  }
  float pos = float(start + row);
  ulong obase = (ulong(row) * 4u + h) * 128u;
  for (uint k = 0; k < 4u; ++k) {
    uint j = lane * 4u + k;
    float u = simd_shuffle_xor(v[k], 8u);
    float r = v[k];
    if (j < 64u) {
      float angle = pos / precise::pow(theta, float(j & 31u) / 32.0f);
      r = fma(r, fast::cos(angle), (j < 32u ? -u : u) * fast::sin(angle));
    }
    out[obase + j] = B(r);
  }
}

// Pool 4 adjacent 128-wide index keys into 1 block key, RMSNorm (honoring
// offset_norm), and partial-RoPE at positions[4 * block], writing BF16 to bank.
// p: end_blk, first_blk, offset_norm, eps_bits, theta_bits.
// Grid (end_blk - first_blk, 1, 1), width 32.
kernel void q4x_pool_normalize_bank(device const B *keys, device const int *positions,
                                    device const FileBF16 *weight, device B *bank,
                                    Q4X_P, Q4X_GROUP, Q4X_LANE) {
  uint block = p[1] + g.x;
  if (block >= p[0])
    return;
  uint offset = p[2];
  float eps = as_type<float>(p[3]), theta = as_type<float>(p[4]);
  float x[4], sq = 0.0f;
  for (uint k = 0; k < 4u; ++k) {
    uint j = 4u * lane + k;
    float s = 0.0f;
    for (uint r = 0; r < 4u; ++r)
      s += float(keys[(ulong(block) * 4u + r) * 128u + j]);
    x[k] = float(B(s * 0.25f));
    sq = fma(x[k], x[k], sq);
  }
  float inv = precise::rsqrt(simd_sum(sq) / 128.0f + eps);
  float v[4];
  for (uint k = 0; k < 4u; ++k) {
    uint j = 4u * lane + k;
    float wt = float(weight[j]);
    if (offset)
      wt = 1.0f + wt;
    v[k] = float(B(x[k] * inv * wt));
  }
  float pos = float(positions[4u * block]);
  for (uint k = 0; k < 4u; ++k) {
    uint j = 4u * lane + k;
    float u = simd_shuffle_xor(v[k], 8u);
    float r = v[k];
    if (j < 64u) {
      float angle = pos / precise::pow(theta, float(j & 31u) / 32.0f);
      r = fma(r, fast::cos(angle), (j < 32u ? -u : u) * fast::sin(angle));
    }
    bank[ulong(block) * 128u + j] = B(r);
  }
}

// Causal attention over up to 512 selected 4-token blocks (QSA) for head_dim 256,
// any heads and kv_heads. BF16 KV cache layout: [kv_heads, cap, 256].
// p: start, rows, cap, heads, kv_heads, scale_bits. Grid (heads, rows, 1), width 32.
kernel void q4x_attn_selected_bf16(device const B *q, device const B *kc,
                                   device const B *vc, device const uint *picks,
                                   device B *out, Q4X_P, Q4X_GROUP, Q4X_LANE) {
  uint start = p[0], cap = p[2], heads = p[3], kv_heads = p[4];
  float scale = as_type<float>(p[5]);
  uint h = g.x, row = g.y, gqa = heads / kv_heads, kvh = h / gqa;
  uint end = start + row + 1u;
  uint full = end / 4u, winners = min(full, 512u), limit = 4u * winners + (end & 3u);
  float query[8], acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  ulong qbase = (ulong(row) * heads + h) * 256u;
  for (uint j = 0; j < 8u; ++j)
    query[j] = float(q[qbase + j * 32u + lane]) * scale;
  float peak = -INFINITY, z = 0.0f;
  for (uint t = 0; t < limit; ++t) {
    uint key = t;
    if (full > 512u)
      key = t < winners * 4u ? picks[ulong(row) * 512u + (t >> 2)] * 4u + (t & 3u)
                             : full * 4u + (t & 3u);
    ulong kbase = (ulong(kvh) * cap + key) * 256u;
    float dot = 0.0f;
    for (uint j = 0; j < 8u; ++j)
      dot = fma(query[j], float(kc[kbase + j * 32u + lane]), dot);
    dot = simd_sum(dot);
    float peak2 = max(peak, dot);
    float a = exp(peak - peak2), b = exp(dot - peak2);
    z = z * a + b;
    for (uint j = 0; j < 8u; ++j)
      acc[j] = fma(float(vc[kbase + j * 32u + lane]), b, acc[j] * a);
    peak = peak2;
  }
  float inv = 1.0f / z;
  for (uint j = 0; j < 8u; ++j)
    out[qbase + j * 32u + lane] = B(acc[j] * inv);
}

// Same QSA selected attention over NVFP4 KV cache ([kv_heads, cap, 160] bytes).
// Lane `lane` holds 8 contiguous channels [lane*8 .. lane*8+7].
// p: start, rows, cap, heads, kv_heads, scale_bits. Grid (heads, rows, 1), width 32.
kernel void q4x_attn_selected_q4(device const B *q, device const uchar *kc,
                                 device const uchar *vc, device const uint *picks,
                                 device B *out, Q4X_P, Q4X_GROUP, Q4X_LANE) {
  uint start = p[0], cap = p[2], heads = p[3], kv_heads = p[4];
  float scale = as_type<float>(p[5]);
  uint h = g.x, row = g.y, gqa = heads / kv_heads, kvh = h / gqa;
  uint end = start + row + 1u;
  uint full = end / 4u, winners = min(full, 512u), limit = 4u * winners + (end & 3u);
  ulong qbase = (ulong(row) * heads + h) * 256u + lane * 8u;
  float4 qlo = float4(*(device const bfloat4 *)(q + qbase)) * scale;
  float4 qhi = float4(*(device const bfloat4 *)(q + qbase + 4u)) * scale;
  float4 alo = float4(0.0f), ahi = float4(0.0f);
  float peak = -INFINITY, z = 0.0f;
  for (uint t = 0; t < limit; ++t) {
    uint key = t;
    if (full > 512u)
      key = t < winners * 4u ? picks[ulong(row) * 512u + (t >> 2)] * 4u + (t & 3u)
                             : full * 4u + (t & 3u);
    ulong row_off = (ulong(kvh) * cap + key) * NVFP4_ROW_BYTES;
    device const uchar *kr = kc + row_off;
    device const uchar *vr = vc + row_off;
    uint kw = ((device const uint *)kr)[lane];
    float ks = float(((device const half *)(kr + 128u))[lane >> 1]);
    float4 klo, khi;
    nvfp4_decode8_f32(kw, ks, klo, khi);
    float score = simd_sum(dot(qlo, klo) + dot(qhi, khi));
    float peak2 = max(peak, score);
    float a = exp(peak - peak2), b = exp(score - peak2);
    z = z * a + b;
    uint vw = ((device const uint *)vr)[lane];
    float vs = float(((device const half *)(vr + 128u))[lane >> 1]);
    float4 vlo, vhi;
    nvfp4_decode8_f32(vw, vs, vlo, vhi);
    alo = fma(vlo, float4(b), alo * a);
    ahi = fma(vhi, float4(b), ahi * a);
    peak = peak2;
  }
  float inv = 1.0f / z;
  *(device bfloat4 *)(out + qbase) = bfloat4(alo * inv);
  *(device bfloat4 *)(out + qbase + 4u) = bfloat4(ahi * inv);
}
