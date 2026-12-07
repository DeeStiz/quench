#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

// Consume the checkpoint in its packed layout. Only the tile used by this
// threadgroup expands to BF16; the FP32 accumulator lives across K tiles.
kernel void affine_projection(device bfloat *x, device const uint *codes,
                              device const bfloat *scales,
                              device const bfloat *biases, device void *out,
                              device const uint *owner, device const uint *used,
                              constant uint *p [[buffer(15)]],
                              uint3 g [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  uint k = p[0], n = p[1], m = p[2], bits = p[4], per = 32 / bits, group = p[5];
  if (p[3] && g.y * 32 >= used[0])
    return;
  uint expert = p[3] ? owner[g.y] : 0;
  uint col = g.x * 32, row = g.y * 32;
  using shape = dextents<int, 2>;
  tensor<device bfloat, shape, tensor_inline> tokens(x, shape(k, m));
  threadgroup bfloat block[32 * 64];
  tensor<threadgroup bfloat, shape, tensor_inline> rhs(block, shape(64, 32));
  constexpr auto spec =
      matmul2d_descriptor(32, 32, 64, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto lhs = tokens.slice(0, row);
  auto acc = op.get_destination_cooperative_tensor<decltype(lhs), decltype(rhs),
                                                   float>();
#pragma clang loop unroll(full)
  for (uint a = 0; a < acc.get_capacity(); a++)
    if (acc.is_valid_element(a))
      acc[a] = 0.f;
  uint partition = k / p[6];
  for (uint first = g.z * partition; first < (g.z + 1) * partition;
       first += 64) {
    for (uint i = tid; i < 32 * 64 / per; i += 128) {
      uint channel = i / (64 / per), offset = i % (64 / per) * per;
      uint base = ((expert * n + col + channel) * k + first + offset);
      uint word = codes[base / per], mask = (1u << bits) - 1;
      float scale = scales[base / group], bias = biases[base / group];
      for (uint j = 0; j < per; j++) {
        block[channel * 64 + offset + j] =
            bfloat(fma(float(word & mask), scale, bias));
        word >>= bits;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto left = tokens.slice(first, row);
    op.run(left, rhs, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma clang loop unroll(full)
  for (uint a = 0; a < acc.get_capacity(); a++)
    if (acc.is_valid_element(a)) {
      auto xy = acc.get_multidimensional_index(a);
      uint index = (row + xy[1]) * n + col + xy[0];
      if (p[6] == 1)
        ((device bfloat *)out)[index] = bfloat(acc[a]);
      else
        ((device float *)out)[g.z * m * n + index] = acc[a];
    }
}

// A dense projection with whole 128-row groups unpacks each weight tile once
// for four row tiles. Every accumulator sees the same 64-channel sequence as
// affine_projection, so each output keeps its reduction order.
#define EACH_ROW_TILE(F) F(0) F(1) F(2) F(3)
#define ACC_ZERO(r)                                                            \
  auto acc##r = op.get_destination_cooperative_tensor<decltype(lhs),           \
                                                      decltype(rhs), float>(); \
  _Pragma("clang loop unroll(full)")                                           \
  for (uint a = 0; a < acc##r.get_capacity(); a++)                             \
    if (acc##r.is_valid_element(a))                                            \
      acc##r[a] = 0.f;
#define ACC_RUN(r)                                                             \
  {                                                                            \
    auto left = tokens.slice(first, row + 32 * r);                             \
    op.run(left, rhs, acc##r);                                                 \
  }
#define ACC_STORE(r)                                                           \
  _Pragma("clang loop unroll(full)")                                           \
  for (uint a = 0; a < acc##r.get_capacity(); a++)                             \
    if (acc##r.is_valid_element(a)) {                                          \
      auto xy = acc##r.get_multidimensional_index(a);                          \
      out[(row + 32 * r + xy[1]) * n + col + xy[0]] = bfloat(acc##r[a]);       \
    }
kernel void affine_projection_rows(device bfloat *x, device const uint *codes,
                                   device const bfloat *scales,
                                   device const bfloat *biases,
                                   device bfloat *out,
                                   constant uint *p [[buffer(15)]],
                                   uint3 g [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  uint k = p[0], n = p[1], m = p[2], bits = p[3], per = 32 / bits, group = p[4];
  uint col = g.x * 32, row = g.y * 128;
  using shape = dextents<int, 2>;
  tensor<device bfloat, shape, tensor_inline> tokens(x, shape(k, m));
  threadgroup bfloat block[32 * 64];
  tensor<threadgroup bfloat, shape, tensor_inline> rhs(block, shape(64, 32));
  constexpr auto spec =
      matmul2d_descriptor(32, 32, 64, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroups<4>> op;
  auto lhs = tokens.slice(0, row);
  EACH_ROW_TILE(ACC_ZERO)
  for (uint first = 0; first < k; first += 64) {
    for (uint i = tid; i < 32 * 64 / per; i += 128) {
      uint channel = i / (64 / per), offset = i % (64 / per) * per;
      uint base = (col + channel) * k + first + offset;
      uint word = codes[base / per], mask = (1u << bits) - 1;
      float scale = scales[base / group], bias = biases[base / group];
      for (uint j = 0; j < per; j++) {
        block[channel * 64 + offset + j] =
            bfloat(fma(float(word & mask), scale, bias));
        word >>= bits;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    EACH_ROW_TILE(ACC_RUN)
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  EACH_ROW_TILE(ACC_STORE)
}

kernel void sum_partitions(device const float *partial, device bfloat *out,
                           constant uint *p [[buffer(15)]],
                           uint i [[thread_position_in_grid]]) {
  if (i >= p[0])
    return;
  float sum = 0;
  for (uint j = 0; j < p[1]; j++)
    sum += partial[j * p[0] + i];
  out[i] = bfloat(sum);
}
