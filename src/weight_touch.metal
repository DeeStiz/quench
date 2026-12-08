#include <metal_stdlib>
using namespace metal;
#include "weight_touch.h"

kernel void weight_touch(device const uchar *bytes, device uint *partial,
                         constant uint *p [[buffer(15)]],
                         uint tid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint group [[threadgroup_position_in_grid]]) {
  uint sum = simd_sum(weight_sum(bytes, p[0], tid, p[1]));
  if (!lane)
    partial[group] = sum;
}
