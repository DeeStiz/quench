// Qwen4 oQh v2. FITQ sections 6-7 (Morrowmake/fitq, CC BY 4.0),
// oMLX v0.8.6rc2 codes.py (Apache-2.0) for the packed word order.
// One SIMD group consumes 32 adjacent 16-column tiles, four rows at a time.
#include <metal_stdlib>
using namespace metal;
#include "bf16_gate.h"
#include "file_affine.h"
#define PARAM constant uint *p [[buffer(15)]]
#define GRID uint3 g [[threadgroup_position_in_grid]]
#define LANE uint lane [[thread_index_in_simdgroup]]

kernel void tq_rotate(device const bfloat *x, device const uint *signs,
                      device const uint *ids, device float *rot, PARAM, GRID,
                      uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[4096];
  uint k = p[0], row = g.x;
  uint off = p[1] ? ids[row] * (k / 32) : 0;
  for (uint j = t; j < k; j += 256) {
    float a = float(x[row*k+j]);
    tmp[j] = (signs[off+j/32] >> (j%32)) & 1 ? -a : a;
  }
  for (uint s = 1; s < k; s *= 2) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = t; j < k/2; j += 256) {
      uint a = j + (j & ~(s-1)), b = a+s;
      float u = tmp[a], v = tmp[b];
      tmp[a] = u+v;
      tmp[b] = u-v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The batched product consumes one float4 per lane at a time. Store
  // those vectors contiguously within each 512-column block, without
  // changing which 16 columns each lane accumulates.
  for (uint j = t; j < k; j += 256) {
    uint src = j;
    if (p[2])
      src = (j & ~511u) | ((j & 124u) << 2) | ((j & 384u) >> 5) | (j & 3u);
    rot[row*k+j] = tmp[src];
  }
}

constant uint sy[4] = {0x229c08b7u,0x1721c301u,0x1cbe79b1u,0xef93fdedu};
constant uint ca[4] = {0xa4b0a0d3u,0x56a38bfbu,0x67bc822du,0xed744423u};
constant uint cb[4] = {0xca260199u,0xe0a3bae7u,0x30541ca5u,0x6764aa37u};

template<uint W>
inline uint tq_quad(thread const uint *v, uint q) {
  constexpr uint fine = W <= 24 ? 0 : W == 40 ? 6 : W == 48 ? 8 : 4;
  constexpr uint step = W <= 24 ? W/2 : W == 28 ? 6 : 8;
  uint end = step*(q+1), i = end/32, r = end%32;
  uint win = v[fine+i];
  if (r) win = (win << r) | (v[fine+i+1] >> (32-r));
  uint col = q%4;
  if (W <= 24) {
    uint a = win*sy[col];
    return a + 17u*(a & 0x87878787u);
  }
  if (W == 28) win &= 0xffffffu;
  uint a = win*ca[col], mask = 0x0f0f0f0fu;
  uint c = a - 15u*((a>>4)&mask);
  if (W != 28) c += (win*cb[col])&mask;
  if (fine == 4) return c + (((v[q/4]>>(2*col))&0x03030303u)*4u);
  if (fine == 8) return 4u*c + 3u*((v[q/2]>>(4*(q%2)))&mask);
  uint b = (q/8)*3, l = q%8;
  uint f = l < 6 ? (v[b+l/2]>>(3*(l%2)))&0x07070707u :
           l == 6 ? ((v[b]>>6)&0x03030303u) | ((v[b+1]>>4)&0x04040404u) :
                    ((v[b+1]>>7)&0x01010101u) | ((v[b+2]>>5)&0x06060606u);
  return 4u*c + 7u*f;
}

// The first uint4 of each quartet is contiguous across lanes. Extra
// words follow in groups of four. The bit window wraps within a tile.
inline uint extra_word(device const FileWord *tile, uint i) {
  return tile[(4+i/4)*128 + i%4];
}
template<uint W>
inline void tq_load(device const FileWord *tile, uint group, thread uint *v) {
  constexpr uint extra = W/4-4;
  constexpr uint fine = W <= 24 ? 0 : W == 40 ? 6 : W == 48 ? 8 : 4;
  v[fine] = extra ? extra_word(tile, ((group+3)%4+1)*extra-1)
                  : uint(tile[((group+3)%4)*128+3]);
  #pragma unroll
  for (uint i = 0; i < W/4; ++i)
    v[i + (i >= fine)] = i < 4 ? uint(tile[group*128+i]) :
                             extra_word(tile, group*extra+i-4);
}

template<uint W>
inline float4 tq_values(thread const uint *v, uint q) {
  constexpr float centre = W <= 24 ? 32347.f/256.f : W == 28 ? 21.f :
                           W == 32 ? 28.5f : W == 40 ? 114.5f : 112.5f;
  return float4(as_type<uchar4>(tq_quad<W>(v,q))) - centre;
}

template<uint W>
inline float4 tq_dot(device const float *x, device const FileWord *w,
                     uint k, uint group, uint lane) {
  float4 sum = 0;
  for (uint col = 0; col < k; col += 512) {
    uint v[13];
    tq_load<W>(w + (col/16)*W + lane*4, group, v);
    device const float4 *in = (device const float4 *)(x + col + lane*16);
    #pragma unroll
    for (uint q = 0; q < 16; ++q) {
      float4 values = tq_values<W>(v,q);
      sum[q/4] += dot(in[q%4], values);
    }
  }
  return simd_sum(sum);
}

template<uint W>
kernel void tq_product(device const float *x, device const FileWord *words,
                       device const float *scale, device const uint *ids,
                       device float *output, PARAM, GRID, LANE,
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  uint k=p[0], n=p[1], mode=p[2], row=g.y;
  uint expert = mode ? ids[row] : 0;
  uint dst = g.x*16+sg*4, src = dst+p[3]+expert*n;
  uint base = (src/16)*(k/16)*W;
  float4 dot4 = tq_dot<W>(x+(mode==1 ? row/8 : row)*k,
                          words+base,k,sg,lane);
  if (lane==0) {
    float norm = rsqrt(float(k*128));
    for(uint j=0;j<4;++j)
      output[row*n+dst+j] = dot4[j]*(scale[src+j]*norm);
  }
}
#define TQ_INSTANCE(W) template [[host_name("tq_product_" #W)]] kernel void tq_product<W>(device const float *, device const FileWord *, device const float *, device const uint *, device float *, constant uint *, uint3, uint, uint);
TQ_INSTANCE(16)
TQ_INSTANCE(20)
TQ_INSTANCE(24)
TQ_INSTANCE(28)
TQ_INSTANCE(32)
TQ_INSTANCE(40)
TQ_INSTANCE(48)

// Group the original (token, top-k rank) slots for each expert. Only
// metadata moves. The last slot fills its tile tail with invalid indices.
kernel void tq_slots(device const uint *ids, device const uint *ordinal,
                     device const uint *base, device const uint *counts,
                     device uint *slots, PARAM, uint i [[thread_position_in_grid]]) {
  if (i >= p[0]) return;
  uint e = ids[i], pos = base[e] + ordinal[i];
  slots[pos] = i;
  if (ordinal[i] + 1 == counts[e])
    for (++pos; pos % 8; ++pos)
      slots[pos] = ~0u;
}

// Each SIMD group reuses a decoded quartet across eight input rows.
// Keep the same lane partition, dot order and reduction as tq_product.
// Gather the token for gate/up or the individual slot for down, then
// scatter directly into tq_finish's original layout.
template<uint W>
kernel void tq_batch(device const float *x, device const FileWord *words,
                     device const float *scale, device const uint *slots,
                     device const uint *owner, device const uint *total,
                     device float *output, PARAM, GRID, LANE,
                     uint sg [[simdgroup_index_in_threadgroup]]) {
  uint k = p[0], n = p[1], mode = p[2], first = g.y * 8;
  if (mode && first >= total[0]) return;
  uint expert = mode ? owner[g.y] : 0;
  uint dst = g.x * 16 + sg * 4, src = dst + p[3] + expert * n;
  uint base = (src / 16) * (k / 16) * W;
  uint row[8], offset[8];
  float4 sum[8];
  #pragma unroll
  for (uint r = 0; r < 8; ++r) {
    row[r] = mode ? slots[first + r] : first + r;
    uint valid = row[r] < p[4] ? row[r] : 0;
    offset[r] = (mode == 1 ? valid / 8 : valid) * k + lane * 4;
    sum[r] = 0;
  }
  for (uint col = 0; col < k; col += 512) {
    uint v[13];
    tq_load<W>(words + base + (col / 16) * W + lane * 4, sg, v);
    #pragma unroll
    for (uint q = 0; q < 4; ++q) {
      float4 a = tq_values<W>(v, q), b = tq_values<W>(v, q + 4);
      float4 c = tq_values<W>(v, q + 8), d = tq_values<W>(v, q + 12);
      #pragma unroll
      for (uint r = 0; r < 8; ++r) {
        float4 h = *(device const float4 *)(x + offset[r] + col + q * 128);
        sum[r] += float4(dot(h, a), dot(h, b), dot(h, c), dot(h, d));
      }
    }
  }
  float norm = rsqrt(float(k * 128));
  #pragma unroll
  for (uint r = 0; r < 8; ++r) {
    float4 z = simd_sum(sum[r]);
    if (lane == 0 && row[r] < p[4])
      for (uint j = 0; j < 4; ++j)
        output[row[r] * n + dst + j] = z[j] * (scale[src + j] * norm);
  }
}
#define TQ_BATCH(W) template [[host_name("tq_batch_" #W)]] kernel void tq_batch<W>(device const float *, device const FileWord *, device const float *, device const uint *, device const uint *, device const uint *, device float *, constant uint *, uint3, uint, uint);
TQ_BATCH(16)
TQ_BATCH(20)
TQ_BATCH(24)
TQ_BATCH(28)
TQ_BATCH(32)
TQ_BATCH(40)
TQ_BATCH(48)

kernel void tq_finish(device const float *v, device const uint *signs,
                      device const uint *ids, device bfloat *out, PARAM, GRID, LANE) {
  uint n=p[0], row=g.y, first=g.x*128+lane*4;
  uint i=row*n+first, at=first+p[2]+(p[1]?ids[row]*n:0);
  float4 z=*(device const float4 *)(v+i);
  float4 a = float4(z.x+z.y,z.x-z.y,z.z+z.w,z.z-z.w);
  z = float4(a.xy+a.zw,a.xy-a.zw);
  for (uint d=1; d<32; d*=2) {
    float4 other=simd_shuffle_xor(z,d);
    z=(lane&d)?other-z:z+other;
  }
  uint s=signs[at/32]>>(at%32);
  for (uint j=0;j<4;++j) out[i+j]=bfloat((s>>j)&1 ? -z[j] : z[j]);
}

kernel void tq_glu(device const bfloat *both, device bfloat *out, PARAM,
                   uint i [[thread_position_in_grid]]) {
  if (i>=p[0]) return;
  uint j=(i/512)*1024+i%512;
  bfloat gate=both[j];
  out[i]=bfloat(gate*gate_probability(gate))*both[j+512];
}
kernel void tq_combine(device const bfloat *experts, device const bfloat *prob,
                       device const bfloat *shared, device const bfloat *gate,
                       device bfloat *out, PARAM, uint i [[thread_position_in_grid]]) {
  if (i>=p[0]*2048) return;
  uint row=i/2048, col=i%2048;
  float sum=0;
  for (uint j=0;j<8;++j) {
    uint slot=row*8+j;
    float term=float(experts[slot*2048+col])*float(prob[slot]);
    sum=p[0]<=8 ? float(bfloat(bfloat(sum)+bfloat(term))) : sum+term;
  }
  bfloat residual=bfloat(float(shared[i])*float(gate_probability(gate[row])));
  out[i]=bfloat(float(bfloat(sum))+float(residual));
}
