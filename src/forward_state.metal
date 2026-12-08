#include <metal_stdlib>
using namespace metal;

// Preserve layer boundary values before the next layer reuses its scratch.
kernel void forward_copy_bf16(device const ushort *input, device ushort *output,
                              constant uint *p [[buffer(15)]],
                              uint i [[thread_position_in_grid]]) {
  if (i < p[0])
    output[i] = input[i];
}
