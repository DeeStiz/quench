// Each SIMD group writes a 16x32 product in ordinary row-major order. Use
// asymmetric integer operands so every product and sum is exactly representable.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mpp_accumulator.h"
using namespace metal;
using namespace mpp::tensor_ops;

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

kernel void qd_tile_probe(device float *results, constant uint *p [[buffer(15)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  device float *dst = results + group.x * 512;
  uint seed = p[0] + group.x;
  switch (group.x) {
    case 0: probe_tile<bfloat, bfloat, 16, true, true>(dst, lane, seed); break;
    case 1: probe_tile<bfloat, bfloat, 16, true, false>(dst, lane, seed); break;
    case 2: probe_tile<bfloat, bfloat, 16, false, true>(dst, lane, seed); break;
    case 3: probe_tile<float, bfloat, 16, false, true>(dst, lane, seed); break;
    case 4: probe_tile<bfloat, half, 16, true, true>(dst, lane, seed); break;
    case 5: probe_tile<half, half, 16, true, true>(dst, lane, seed); break;
    case 6: probe_tile<bfloat, bfloat, 32, true, true>(dst, lane, seed); break;
    case 7: probe_tile<half, bfloat, 32, false, true>(dst, lane, seed); break;
    case 8: probe_tile<half, bfloat, 16, false, true>(dst, lane, seed); break;
  }
}
