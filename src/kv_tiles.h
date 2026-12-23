#ifndef QUENCH_KV_TILES_H
#define QUENCH_KV_TILES_H
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>
#include <metal_tensor>

#include "mpp_accumulator.h"
using namespace metal;
using namespace mpp::tensor_ops;

typedef bfloat B;
typedef vec<B, 4> B4;
typedef vec<B, 8> B8;
typedef vec<float, 8> F8;

constant float KV_LOG2E = 1.4426950408889634f;

// ---- Shared NAX 16x32x16 cooperative tensor helpers ------------------------

inline uint2 kv_patch(uint lane) {
  uint quad = lane >> 2;
  return uint2(((quad & 2u) | (lane & 1u)) * 4u, (quad & 4u) | ((lane >> 1) & 3u));
}

inline B8 kv_load_dev(device const B *first, device const B *second) {
  B4 a = *(device const B4 *)first;
  B4 b = *(device const B4 *)second;
  return B8(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
}

inline B8 kv_load_tg(threadgroup const B *first, threadgroup const B *second) {
  B4 a = *(threadgroup const B4 *)first;
  B4 b = *(threadgroup const B4 *)second;
  return B8(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
}

// scores[16 rows, 32 keys] += q[16 rows, 16 ch] * k[32 keys, 16 ch]^T
inline void kv_score_step(thread F8 &c0, thread F8 &c1, B8 a, B8 b0, B8 b1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> op;
  auto left = op.get_left_input_cooperative_tensor<B, B, float>();
  auto right = op.get_right_input_cooperative_tensor<B, B, float>();
  auto acc = mpp_accumulator(op, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    left[i] = a[i];
    right[i] = b0[i];
    right[8u + i] = b1[i];
    acc[i] = c0[i];
    acc[8u + i] = c1[i];
  }
  op.run(left, right, acc);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    c0[i] = acc[i];
    c1[i] = acc[8u + i];
  }
}

// out[16 rows, 32 ch] += w[16 rows, 16 keys] * v[16 keys, 32 ch]
template <typename T>
inline void kv_value_step(thread F8 &c0, thread F8 &c1, vec<T, 8> w, B8 v0, B8 v1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, false, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<T, B, float>();
  auto right = op.template get_right_input_cooperative_tensor<T, B, float>();
  auto acc = mpp_accumulator(op, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    left[i] = w[i];
    right[i] = v0[i];
    right[8u + i] = v1[i];
    acc[i] = c0[i];
    acc[8u + i] = c1[i];
  }
  op.run(left, right, acc);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    c0[i] = acc[i];
    c1[i] = acc[8u + i];
  }
}

#endif
