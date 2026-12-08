#include <metal_stdlib>
using namespace metal;

kernel void checkpoint_select_f32(device const float *snapshots, device float *output,
                                  constant uint *p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
  if (i < p[0]) output[i] = snapshots[p[0] * p[1] + i];
}

kernel void checkpoint_select_u16(device const ushort *snapshots, device ushort *output,
                                  constant uint *p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
  if (i < p[0]) output[i] = snapshots[p[0] * p[1] + i];
}

// Preserve layer boundary values before the next layer reuses its scratch.
// p: count, first source element.
kernel void copy_bf16_from(device const ushort *input, device ushort *output,
                           constant uint *p [[buffer(15)]],
                           uint i [[thread_position_in_grid]]) {
  if (i < p[0])
    output[i] = input[p[1] + i];
}

kernel void forward_copy_bf16(device const ushort *input, device ushort *output,
                              constant uint *p [[buffer(15)]],
                              uint i [[thread_position_in_grid]]) {
  if (i < p[0])
    output[i] = input[i];
}
