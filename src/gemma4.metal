// Gemma 4 Unified 12B text tower. BF16 activations and FP32 reductions.
#include <metal_stdlib>
using namespace metal;

#define PARAMS constant uint *p [[buffer(15)]]
#define INDEX uint i [[thread_position_in_grid]]

// The tied table is scaled only on entry. sqrt(3840) rounds to 62 in BF16.
kernel void gemma_embed_scale(device bfloat *x, device const uint *ids, PARAMS, INDEX) {
  if (i < p[0] && ids[i/3840]!=0xffffffffu) x[i] = bfloat(float(x[i]) * 62.f);
}

kernel void gemma_residual(device bfloat *x, device const bfloat *update,
                            device const bfloat *scale, PARAMS, INDEX) {
  if (i >= p[0]) return;
  bfloat sum = bfloat(float(x[i]) + float(update[i]));
  x[i] = p[1] ? bfloat(float(sum) * float(scale[0])) : sum;
}

kernel void gemma_geglu(device bfloat *gate, device const bfloat *up,
                         PARAMS, INDEX) {
  if (i >= p[0]) return;
  float a = float(gate[i]);
  // Saturate the tails before tanh. Metal fast::tanh can overflow on
  // large negative inputs even though the BF16 result is already zero.
  float z = 0.7978845608f * a * (1.f + 0.044715f * a * a);
  float g = 0.5f * a * (1.f + precise::tanh(clamp(z, -10.f, 10.f)));
  gate[i] = bfloat(float(bfloat(g)) * float(up[i]));
}

kernel void gemma_softcap(device bfloat *logits, PARAMS, INDEX) {
  if (i >= p[0]) return;
  float x = float(bfloat(float(logits[i]) / 30.f));
  logits[i] = bfloat(30.f * float(bfloat(precise::tanh(clamp(x, -10.f, 10.f)))));
}

// One group per vector. Full attention rotates 64 pairs separated by 256
// channels, with exponents based on the entire 512-channel head.
kernel void gemma_norm(device const bfloat *x, device const bfloat *w,
                        device bfloat *out, PARAMS,
                        uint2 g [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  uint d = p[0], base = (g.y * p[1] + g.x) * d;
  float ss = 0.f;
  for (uint c = tid; c < d; c += 256) {
    float a = float(x[base+c]);
    ss = fma(a, a, ss);
  }
  threadgroup float sums[8];
  float part = simd_sum(ss);
  if (!lane) sums[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt(simd_sum(lane < 8 ? sums[lane] : 0.f) / float(d) + 1e-6f);
  if (!p[2]) {
    for (uint c = tid; c < d; c += 256)
      out[base+c] = bfloat(float(x[base+c]) * inv * (p[3] ? 1.f : float(w[c])));
    return;
  }
  if (tid >= d/2) return;
  uint other = tid + d/2;
  float a = float(bfloat(float(x[base+tid]) * inv * float(w[tid])));
  float b = float(bfloat(float(x[base+other]) * inv * float(w[other])));
  float angle = (d == 512 && tid >= 64) ? 0.f :
    float(p[4] + g.y) / pow(d == 512 ? 1e6f : 1e4f, 2.f * float(tid) / float(d));
  float s = sin(angle), c = cos(angle);
  out[base+tid] = bfloat(a*c - b*s);
  out[base+other] = bfloat(a*s + b*c);
}

// Ring length includes the entire incoming chunk. Its last row cannot
// overwrite any of the first query's 1,024 visible keys.
kernel void gemma_append(device const bfloat *k, device const bfloat *v,
                          device bfloat *kc, device bfloat *vc, PARAMS, INDEX) {
  if (i >= p[0]*p[1]) return;
  uint slot = ((p[2] + i/p[0]) % p[3]) * p[0] + i%p[0];
  kc[slot] = k[i];
  vc[slot] = v[i];
}

// Eight disjoint key streams per query head. Combine their online softmax
// numerators using the same max correction as the denominators. Scale is 1.
kernel void gemma_attention(device const bfloat *query, device const bfloat *kc,
                            device const bfloat *vc, device bfloat *out, device const uint *ends,
                            PARAMS, uint2 g [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  uint d = p[0], heads = p[1], end = p[2] + g.y + 1;
  uint start = d == 256 && end > 1024 ? end-1024 : 0;
  // Only local layers can see the rest of their image/frame.
  if(d==256)end=max(end,ends[g.y]);
  uint kv = g.x / (16 / heads), base = (g.y*16 + g.x)*d;
  float q[16], acc[16] = {};
  for (uint j = 0; j < d/32; ++j)
    q[j] = float(query[base + 32*j + lane]);
  float peak = -INFINITY, total = 0;
  for (uint t = start + sg; t < end; t += 8) {
    uint off = ((t % p[3])*heads + kv)*d + lane;
    float dot = 0;
    for (uint j = 0; j < d/32; ++j)
      dot = fma(q[j], float(kc[off + 32*j]), dot);
    float score = simd_sum(dot);
    float next = max(peak,score);
    float a = fast::exp(peak-next), b = fast::exp(score-next);
    total = total*a + b;
    for (uint j = 0; j < d/32; ++j)
      acc[j] = fma(b, float(vc[off + 32*j]), acc[j]*a);
    peak = next;
  }
  threadgroup float stats[16], partial[8*512];
  if (!lane) {
    stats[sg] = peak;
    stats[sg+8] = total;
  }
  for (uint j = 0; j < d/32; ++j)
    partial[sg*512 + 32*j + lane] = acc[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return;
  float global_max = simd_max(lane < 8 ? stats[lane] : -INFINITY);
  float denom = 0;
  for (uint j = 0; j < d/32; ++j) acc[j] = 0;
  for (uint s = 0; s < 8; ++s) {
    float factor = fast::exp(stats[s] - global_max);
    denom += stats[s+8] * factor;
    for (uint j = 0; j < d/32; ++j)
      acc[j] += partial[s*512 + 32*j + lane] * factor;
  }
  for (uint j = 0; j < d/32; ++j)
    out[base + 32*j + lane] = bfloat(acc[j]/denom);
}

// One threadgroup per verification row. Resolve ties by smallest token ID.
kernel void gemma_pick(device const bfloat *x, device uint *tokens,
                       PARAMS, uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  float best=-INFINITY;
  uint idx=0xffffffffu;
  for(uint i=tid;i<p[0];i+=256){
    if(i==258882 || i==258883)continue;
    float v=float(x[row*p[0]+i]);
    if(v>best){best=v;idx=i;}
  }
  threadgroup float peaks[8];
  threadgroup uint ids[8];
  float peak=simd_max(best);
  uint id=simd_min(best==peak?idx:0xffffffffu);
  if(!lane){peaks[sg]=peak;ids[sg]=id;}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(!sg){
    best=lane<8?peaks[lane]:-INFINITY;
    peak=simd_max(best);
    id=simd_min(lane<8 && best==peak?ids[lane]:0xffffffffu);
    if(!lane)tokens[row]=id;
  }
}
