// Each SIMD group writes a 16x32 product in ordinary row-major order. Use
// asymmetric integer operands so every product and sum is exactly representable.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mpp_accumulator.h"
using namespace metal;
using namespace mpp::tensor_ops;

#ifdef QD_LINEAR_TILES
// Layout-independent MPP probe: stages operands in threadgroup memory and
// reads results through get_multidimensional_index(), making zero assumptions
// about opaque cooperative-tensor lane coordinates (Apple10/Apple11+ safe).
template <typename A, typename B, uint K, bool T, bool Relaxed>
inline void probe_tile(device float *out, uint lane, uint seed,
                       threadgroup A *a_sh, threadgroup B *b_sh) {
  for (uint idx = lane; idx < 16 * K; idx += 32u) {
    uint row = idx / K, k = idx % K;
    a_sh[idx] = A(int(((row + 3) * (k + 5) + seed) % 11) - 5);
  }
  for (uint idx = lane; idx < 32 * K; idx += 32u) {
    uint col = T ? (idx / K) : (idx % 32u);
    uint k = T ? (idx % K) : (idx / 32u);
    b_sh[idx] = B(int(((col + 7) * (k + 1) + seed) % 13) - 6);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  using shape_a = extents<int, K, 16>;
  using shape_b = conditional_t<T, extents<int, K, 32>, extents<int, 32, K>>;
  tensor<threadgroup A, shape_a, tensor_inline> ta(a_sh, shape_a());
  tensor<threadgroup B, shape_b, tensor_inline> tb(b_sh, shape_b());
  constexpr auto spec = matmul2d_descriptor(16, 32, K, false, T, Relaxed,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i))
      acc[i] = float(seed);
  op.run(ta, tb, acc);
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) {
      auto xy = acc.get_multidimensional_index(i);
      out[xy[1] * 32 + xy[0]] = acc[i];
    }
}
#else
template <typename A, typename B, uint K, bool T, bool Relaxed>
inline void probe_tile(device float *out, uint lane, uint seed) {
  constexpr auto spec = matmul2d_descriptor(16, 32, K, false, T, Relaxed,
      matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, K, T) op;
  auto a = op.template get_left_input_cooperative_tensor<A, B, float>();
  auto b = op.template get_right_input_cooperative_tensor<A, B, float>();
  auto c = mpp_accumulator(op, a, b);
  uint y = ((lane >> 2) & 4) | ((lane >> 1) & 3);
  uint x = (((lane >> 2) & 2) | (lane & 1)) * 4;
#pragma clang loop unroll(full)
  for (uint i = 0; i < K / 2; ++i) {
    uint row = y + ((i / 4) % 2) * 8, k = (i / 8) * 16 + x + i % 4;
    a[i] = A(int(((row + 3) * (k + 5) + seed) % 11) - 5);
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < K; ++i) {
    uint u = y + ((i / 4) % 2) * 8, v = x + i % 4;
    uint col = ((i / 8) % 2) * 16 + (T ? u : v);
    uint k = (i / 16) * 16 + (T ? v : u);
    b[i] = B(int(((col + 7) * (k + 1) + seed) % 13) - 6);
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i) c[i] = float(seed);
  op.run(a, b, c);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i)
    out[(y + ((i / 4) % 2) * 8) * 32 + (i / 8) * 16 + x + i % 4] = c[i];
}
#endif

kernel void qd_tile_probe(device float *results, constant uint *p [[buffer(15)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  device float *dst = results + group.x * 512;
  uint seed = p[0] + group.x;
#ifdef QD_LINEAR_TILES
  threadgroup uint raw_a[256];
  threadgroup uint raw_b[512];
#define RUN_PROBE(A, B, K, T, R) \
  probe_tile<A, B, K, T, R>(dst, lane, seed, (threadgroup A *)raw_a, (threadgroup B *)raw_b)
#else
#define RUN_PROBE(A, B, K, T, R) probe_tile<A, B, K, T, R>(dst, lane, seed)
#endif
  switch (group.x) {
    case 0: RUN_PROBE(bfloat, bfloat, 16, true, true); break;
    case 1: RUN_PROBE(bfloat, bfloat, 16, true, false); break;
    case 2: RUN_PROBE(bfloat, bfloat, 16, false, true); break;
    case 3: RUN_PROBE(float, bfloat, 16, false, true); break;
    case 4: RUN_PROBE(bfloat, half, 16, true, true); break;
    case 5: RUN_PROBE(half, half, 16, true, true); break;
    case 6: RUN_PROBE(bfloat, bfloat, 32, true, true); break;
    case 7: RUN_PROBE(half, bfloat, 32, false, true); break;
    case 8: RUN_PROBE(half, bfloat, 16, false, true); break;
  }
#undef RUN_PROBE
}
