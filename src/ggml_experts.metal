// Qwen4's routed experts from a GGUF file, for a few rows: moe_routed_glu and
// moe_routed_down_* of stages.metal for ggml's packed types, with the same
// arguments. The blocks hold their scales, so those arguments aren't read. The
// prompt kernels are instances of the ones in staged.metal.
#include <metal_stdlib>
using namespace metal;
typedef bfloat B;
typedef bfloat4 B4;
#include "bf16_gate.h"
#include "ggml_slices.h"

struct Sixteen {
  float4 x[4];
  float total;
  Sixteen(device const B *at) {
    total = 0;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      x[i] = float4(*(device const B4 *)(at + 4 * i));
      total += dot(x[i], float4(1));
    }
  }
  float times(Packed16 w) const thread {
    float sum = 0;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
      sum += dot(x[i], w.four(i));
    return fma(w.scale, sum, w.bias * total);
  }
};

#define PLACE                                                                  \
  uint3 g [[threadgroup_position_in_grid]],                                    \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]

// Grid: (512 / 4, 8, rows), width 128.
template <uint TYPE>
kernel void ggml_routed_glu(device const B *x, device const uchar *gate, device const uchar *,
                            device const uchar *, device const uchar *up, device const uchar *,
                            device const uchar *, device const uint *ids, device B *out, PLACE) {
  uint col = 4 * g.x + sg, slot = g.z * 8 + g.y;
  uint base = (ids[slot] * 512 + col) * 2048;
  x += g.z * 2048;
  float gate_sum = 0, up_sum = 0;
  for (uint start = lane * 16; start < 2048; start += 512) {
    Sixteen v(x + start);
    gate_sum += v.times(ggml_slice<TYPE>(gate, base + start));
    up_sum += v.times(ggml_slice<TYPE>(up, base + start));
  }
  B a = B(simd_sum(gate_sum)), b = B(simd_sum(up_sum));
  if (!lane)
    out[slot * 512 + col] = B(a * gate_probability(a)) * b;
}

template <uint TYPE>
inline B down(device const B *x, device const uchar *w, uint expert, uint col, uint lane) {
  uint index = (expert * 2048 + col) * 512 + lane * 16;
  return B(simd_sum(Sixteen(x + lane * 16).times(ggml_slice<TYPE>(w, index))));
}

// Grid: (2048 / 4, rows, 1), width 128.
template <uint TYPE>
kernel void ggml_routed_down_combine(device const B *x, device const uchar *w,
                                     device const uchar *, device const uchar *,
                                     device const uint *ids, device const B *weights,
                                     device const B *shared_out, device B *out, PLACE) {
  uint col = 4 * g.x + sg;
  B sum = 0;
  for (uint slot = g.y * 8; slot < g.y * 8 + 8; ++slot) {
    B value = down<TYPE>(x + slot * 512, w, ids[slot], col, lane);
    if (!lane)
      sum = B(sum + B(value * weights[slot]));
  }
  if (!lane)
    out[g.y * 2048 + col] = B(sum + shared_out[g.y * 2048 + col]);
}

// One SIMD group for each expert. Grid: (2048 / 2, rows, 1), width 256.
template <uint TYPE>
kernel void ggml_routed_down_parallel(device const B *x, device const uchar *w,
                                      device const uchar *, device const uchar *,
                                      device const uint *ids, device const B *weights,
                                      device const B *shared_out, device B *out, PLACE) {
  threadgroup B partial[16];
  uint slot = g.y * 8 + sg;
  for (uint c = 0; c < 2; ++c) {
    B value = down<TYPE>(x + slot * 512, w, ids[slot], g.x * 2 + c, lane);
    if (!lane)
      partial[2 * sg + c] = B(value * weights[slot]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg && lane < 2) {
    B sum = 0;
    for (uint rank = 0; rank < 8; ++rank)
      sum = B(sum + partial[2 * rank + lane]);
    uint index = g.y * 2048 + 2 * g.x + lane;
    out[index] = B(sum + shared_out[index]);
  }
}

#define BYTES device const uchar *
#define DOWN(KIND, TYPE, NAME)                                                 \
  template [[host_name("moe_routed_down_" #KIND "_" #NAME)]] kernel void       \
  ggml_routed_down_##KIND<TYPE>(device const B *, BYTES, BYTES, BYTES,         \
                                device const uint *, device const B *,         \
                                device const B *, device B *, uint3, uint, uint);
#define X(TYPE, NAME)                                                          \
  template [[host_name("moe_routed_glu_" #NAME)]] kernel void                  \
  ggml_routed_glu<TYPE>(device const B *, BYTES, BYTES, BYTES, BYTES, BYTES,   \
                        BYTES, device const uint *, device B *, uint3, uint,   \
                        uint);                                                 \
  DOWN(combine, TYPE, NAME) DOWN(parallel, TYPE, NAME)
QD_GGML_TYPES(X)
