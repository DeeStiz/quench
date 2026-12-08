#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#include "bf16_gate.h"
#include "file_affine.h"

// MLX's affine_qmv_nax uses eight independent 128-wide K partitions and
// rounds decoded weights to BF16 before each 16x32x16 tensor operation.
// See the MLX attribution in THIRD_PARTY_NOTICES.md.
kernel void affine_short_nax(device const bfloat *x, device const FileWord *codes,
                             device const FileBF16 *scales, device const FileBF16 *biases,
                             device bfloat *out, constant uint *p [[buffer(15)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], n = p[1], bits = p[2], group_size = p[3], rows = p[4];
  uint first_row = group.y * 16;
  x += first_row * k;
  out += first_row * n;
  rows = min(rows - first_row, 16u);
  uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
  uint fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
  uint col = group.x * 32;
  constexpr auto spec = matmul2d_descriptor(16, 32, 16, false, true, true,
                         matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> mma;
  auto left = mma.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = mma.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = mma.get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i) acc[i] = 0;
  for (uint block = sg * 128; block < k; block += 1024) {
    for (uint step = 0; step < 8; ++step) {
      uint base = block + 8 * fn + 4 * step;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8; ++i) {
        uint row = fm + 8 * (i / 4), inner = base + i % 4;
        left[i] = row < rows ? x[row * k + inner] : bfloat(0);
#pragma clang loop unroll(full)
        for (uint t = 0; t < 2; ++t) {
          uint wrow = col + 16 * t + row;
          ulong address = (ulong(wrow) * k + inner) * bits;
          uint shift = address % 32, word = codes[address / 32] >> shift;
          if (shift + bits > 32) word |= codes[address / 32 + 1] << (32 - shift);
          uint gr = (wrow * k + inner) / group_size;
          float q = float(word & ((1u << bits) - 1));
          right[8 * t + i] = bfloat(fma(q, float(scales[gr]), float(biases[gr])));
        }
      }
      mma.run(left, right, acc);
    }
  }
  threadgroup float partial[7][32][16];
  if (sg) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) partial[sg - 1][lane][i] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) {
      uint row = fm + (i % 8) / 4 * 8;
      if (row >= rows) continue;
      float sum = acc[i];
      for (uint z = 0; z < 7; ++z) sum += partial[z][lane][i];
      out[row * n + col + 16 * (i / 8) + fn + i % 4] = bfloat(sum);
    }
  }
}

kernel void ple_dequantize(device const uint *packed, device const FileBF16 *weight_scale,
                           device bfloat *output, constant uint *p [[buffer(15)]],
                           uint i [[thread_position_in_grid]]) {
  if (i >= p[0] * 2048) return;
  uint col = i % 128;
  device const uint *row = packed + (i / 128) * 20;
  uint q = (row[col / 8] >> ((col % 8) * 4)) & 15;
  device const bfloat *scale = reinterpret_cast<device const bfloat *>(row + 16);
  bfloat value = bfloat(fma(float(q), float(scale[col / 32]), float(scale[4 + col / 32])));
  output[i] = value * bfloat(float(weight_scale[0]));
}

// Each 2048-channel residual stream is normalized independently. Keep the
// four adjacent FP32 squares per lane and both SIMD reductions in this order.
kernel void ple_norm(device const bfloat *x, device const FileBF16 *weight,
                     device bfloat *out, uint3 g [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[16];
  uint base = g.x * 2048 + 4 * tid;
  float a[4], sum = 0;
  for (uint i = 0; i < 4; ++i) {
    a[i] = x[base + i];
    sum = fma(a[i], a[i], sum);
  }
  float partial = simd_sum(sum);
  if (lane == 0) parts[sg] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = simd_sum(lane < 16 ? parts[lane] : 0.0f);
  float inv = precise::rsqrt(total / 2048.0f + 1e-6f);
  for (uint i = 0; i < 4; ++i)
    out[base + i] = bfloat(a[i] * inv * (1.0f + float(weight[(base + i) % 8192])));
}

kernel void ple_gate(device const bfloat *keys, device const bfloat *queries,
                     device const bfloat *values, device bfloat *gated,
                     uint3 g [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat parts[16];
  uint base = g.x * 2048;
  // The reference rounds each four-element partial sum and each subgroup
  // reduction to BF16. A widened dot product changes the sigmoid near zero.
  bfloat sum = 0;
  for (uint i = 0; i < 4; ++i) {
    uint col = base + tid * 4 + i;
    sum = sum + bfloat(keys[col] * queries[col]);
  }
  sum = bfloat(simd_sum(float(sum)));
  if (lane == 0) parts[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bfloat total = bfloat(simd_sum(lane < 16 ? float(parts[lane]) : 0.0f));
  bfloat dot = total / bfloat(45.2548339959f);
  bfloat signed_root = bfloat(sign(float(dot)) * precise::sqrt(max(abs(float(dot)), float(bfloat(1e-6f)))));
  bfloat gate = gate_probability(signed_root);
  for (uint col = tid; col < 2048; col += 512)
    gated[base + col] = gate * values[(g.x / 4) * 2048 + col];
}

kernel void ple_conv(device const bfloat *hidden, device const bfloat *gated,
                     device const bfloat *normed, device const bfloat *prior,
                     device const FileBF16 *weights, device bfloat *output,
                     constant uint *p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
  if (i >= p[0] * 8192) {
    output[i] = 0;
    return;
  }
  int start = int(p[1]), row = int(i / 8192);
  uint col = i % 8192;
  float acc = 0;
  for (int tap = 0; tap < 4; ++tap) {
    int local = row + 3 * tap - 9;
    int absolute = start + local;
    bfloat input = 0;
    if (local >= 0) input = normed[uint(local) * 8192 + col];
    else if (absolute >= 0) input = prior[uint(absolute % 9) * 8192 + col];
    acc = fma(float(input), float(weights[col * 4 + tap]), acc);
  }
  bfloat conv = bfloat(acc);
  bfloat activated = conv * gate_probability(conv);
  output[i] = hidden[i] + bfloat(gated[i] + activated);
}

kernel void ple_save_conv(device const bfloat *normed, device bfloat *state,
                          constant uint *p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
  // The ring keeps the last nine rows; earlier rows of a longer chunk would
  // race for the same slots.
  if (i < p[0] * 8192 && i / 8192 + 9 >= p[0])
    state[((p[1] + i / 8192) % 9) * 8192 + i % 8192] = normed[i];
}
