#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mpp_accumulator.h"
using namespace metal;
using namespace mpp::tensor_ops;
#include "bf16_gate.h"
#include "file_affine.h"
#ifdef QD_MMA_TILES
#include <metal_simdgroup_matrix>

static inline uint2 ple_block_coord(uint lane) {
  return uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
               ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
}

// Unpack 8 consecutive quantized codes starting at 8-aligned `elem`.
template <uint BITS>
static inline void ple_codes8(device const FileWord *codes, ulong elem,
                              thread uint (&q)[8]) {
  if constexpr (BITS == 8u) {
    uint w0 = uint(codes[elem >> 2]), w1 = uint(codes[(elem >> 2) + 1u]);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
      q[i] = (w0 >> (i * 8u)) & 255u;
      q[4u + i] = (w1 >> (i * 8u)) & 255u;
    }
  } else if constexpr (BITS == 4u) {
    uint w = uint(codes[elem >> 3]);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
      q[i] = (w >> (i * 4u)) & 15u;
  } else {
    device const uchar *p = (device const uchar *)codes + (elem >> 3) * BITS;
    ulong raw = 0;
#pragma clang loop unroll(full)
    for (uint i = 0; i < BITS; ++i)
      raw |= ulong(p[i]) << (i * 8u);
    constexpr uint MASK = (1u << BITS) - 1u;
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
      q[i] = uint((raw >> (i * BITS)) & MASK);
  }
}

static inline void ple_codes8_dyn(device const FileWord *codes, ulong elem,
                                  uint bits, thread uint (&q)[8]) {
  uint mask = (1u << bits) - 1u;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    ulong address = (elem + i) * bits;
    uint shift = uint(address & 31ul);
    ulong wi = address >> 5;
    uint word = uint(codes[wi]) >> shift;
    if (shift + bits > 32u)
      word |= uint(codes[wi + 1ul]) << (32u - shift);
    q[i] = word & mask;
  }
}

struct PleUnpackDyn {
  device const FileWord *codes;
  device const FileBF16 *scales;
  device const FileBF16 *biases;
  uint k, bits, group_size;
  void unpack(uint wrow, uint elem_k, thread float (&dst)[8]) const thread {
    ulong elem = ulong(wrow) * k + elem_k;
    uint q[8];
    ple_codes8_dyn(codes, elem, bits, q);
    ulong gr = elem / group_size;
    float s = float(scales[gr]), b = float(biases[gr]);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
      dst[i] = fma(float(q[i]), s, b);
  }
};

template <uint BITS, typename TABLE> struct PleUnpackFast {
  device const FileWord *codes;
  device const TABLE *scales;
  device const TABLE *biases;
  uint k, gshift;
  void unpack(uint wrow, uint elem_k, thread float (&dst)[8]) const thread {
    ulong elem = ulong(wrow) * k + elem_k;
    uint q[8];
    ple_codes8<BITS>(codes, elem, q);
    ulong gr = elem >> gshift;
    float s = float(scales[gr]), b = float(biases[gr]);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
      dst[i] = fma(float(q[i]), s, b);
  }
};

template <typename TABLE> struct PleUnpackLut4 {
  device const FileWord *codes;
  device const TABLE *scales;
  device const TABLE *biases;
  const thread float *book;
  uint k, gshift;
  void unpack(uint wrow, uint elem_k, thread float (&dst)[8]) const thread {
    ulong elem = ulong(wrow) * k + elem_k;
    uint w = uint(codes[elem >> 3]);
    ulong gr = elem >> gshift;
    float s = float(scales[gr]), b = float(biases[gr]);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
      dst[i] = fma(book[(w >> (i * 4u)) & 15u], s, b);
  }
};

// Direct 8x8 MMA short projection for M1-M4 (QD_MMA_TILES): 8 SIMD groups
// split 32 output channels into 2 halves of 16 (ch_half = sg & 1) and K into
// 4 parts (k_part = sg >> 1) in 32-element steps. When rows <= 8, only one
// 8-row block runs.
template <uint BLOCKS, typename Unpack8>
static inline void ple_short_mma_blocks(device const bfloat *x,
                                        device bfloat *out, uint k, uint n,
                                        uint rows, uint col, uint sg, uint lane,
                                        threadgroup float (&partial)[3][2][32][8],
                                        thread const Unpack8 &unpack8) {
  uint ch_half = sg & 1u;
  uint k_part = sg >> 1;
  uint2 at = ple_block_coord(lane);
  uint c0 = col + ch_half * 16u + at.y;
  uint c1 = col + ch_half * 16u + 8u + at.y;
  uint wrow0 = min(c0, n - 1u);
  uint wrow1 = min(c1, n - 1u);

  simdgroup_float8x8 sum0[BLOCKS], sum1[BLOCKS];
  uint x_off[BLOCKS][2];
#pragma clang loop unroll(full)
  for (uint r = 0; r < BLOCKS; ++r) {
    sum0[r] = sum1[r] = simdgroup_float8x8(0.f);
#pragma clang loop unroll(full)
    for (uint e = 0; e < 2u; ++e)
      x_off[r][e] = min(r * 8u + at.x + e, rows - 1u) * k + at.y * 4u;
  }

  for (uint base = k_part * 32u; base < k; base += 128u) {
    float wa[8], wb[8];
    unpack8.unpack(wrow0, base + at.x * 4u, wa);
    unpack8.unpack(wrow1, base + at.x * 4u, wb);
    simdgroup_float8x8 w0[4], w1[4];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      w0[j].thread_elements()[0] = wa[j];
      w0[j].thread_elements()[1] = wa[4u + j];
      w1[j].thread_elements()[0] = wb[j];
      w1[j].thread_elements()[1] = wb[4u + j];
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < BLOCKS; ++r) {
      bfloat4 xv0 = *(device const bfloat4 *)(x + x_off[r][0] + base);
      bfloat4 xv1 = *(device const bfloat4 *)(x + x_off[r][1] + base);
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j) {
        simdgroup_float8x8 right;
        right.thread_elements()[0] = float(xv0[j]);
        right.thread_elements()[1] = float(xv1[j]);
        simdgroup_barrier(mem_flags::mem_none);
        simdgroup_multiply_accumulate(sum0[r], w0[j], right, sum0[r]);
        simdgroup_multiply_accumulate(sum1[r], w1[j], right, sum1[r]);
      }
    }
  }

  if (k_part) {
#pragma clang loop unroll(full)
    for (uint r = 0; r < BLOCKS; ++r) {
      partial[k_part - 1u][ch_half][lane][r * 4u + 0u] = sum0[r].thread_elements()[0];
      partial[k_part - 1u][ch_half][lane][r * 4u + 1u] = sum0[r].thread_elements()[1];
      partial[k_part - 1u][ch_half][lane][r * 4u + 2u] = sum1[r].thread_elements()[0];
      partial[k_part - 1u][ch_half][lane][r * 4u + 3u] = sum1[r].thread_elements()[1];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_part == 0u) {
#pragma clang loop unroll(full)
    for (uint r = 0; r < BLOCKS; ++r) {
      float v0 = sum0[r].thread_elements()[0], v1 = sum0[r].thread_elements()[1];
      float v2 = sum1[r].thread_elements()[0], v3 = sum1[r].thread_elements()[1];
#pragma clang loop unroll(full)
      for (uint z = 0; z < 3u; ++z) {
        v0 += partial[z][ch_half][lane][r * 4u + 0u];
        v1 += partial[z][ch_half][lane][r * 4u + 1u];
        v2 += partial[z][ch_half][lane][r * 4u + 2u];
        v3 += partial[z][ch_half][lane][r * 4u + 3u];
      }
      uint row0 = r * 8u + at.x, row1 = row0 + 1u;
      if (row0 < rows) {
        if (c0 < n) out[row0 * n + c0] = bfloat(v0);
        if (c1 < n) out[row0 * n + c1] = bfloat(v2);
      }
      if (row1 < rows) {
        if (c0 < n) out[row1 * n + c0] = bfloat(v1);
        if (c1 < n) out[row1 * n + c1] = bfloat(v3);
      }
    }
  }
}

template <typename Unpack8>
static inline void ple_short_mma(device const bfloat *x, device bfloat *out,
                                 uint k, uint n, uint rows, uint col, uint sg,
                                 uint lane,
                                 threadgroup float (&partial)[3][2][32][8],
                                 thread const Unpack8 &unpack8) {
  if (rows <= 8u)
    ple_short_mma_blocks<1>(x, out, k, n, rows, col, sg, lane, partial, unpack8);
  else
    ple_short_mma_blocks<2>(x, out, k, n, rows, col, sg, lane, partial, unpack8);
}
#endif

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
  uint col = group.x * 32;
#ifdef QD_MMA_TILES
  threadgroup float partial[3][2][32][8];
  PleUnpackDyn u = {codes, scales, biases, k, bits, group_size};
  ple_short_mma(x, out, k, n, rows, col, sg, lane, partial, u);
#else
  uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
  uint fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
  constexpr auto spec = matmul2d_descriptor(16, 32, 16, false, true, true,
                         matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) mma;
  auto left = mma.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = mma.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = mpp_accumulator(mma, left, right);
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
#endif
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

// Rows as GGUF stores them, with the table's scale folded in: BF16 values, or
// four blocks of an FP16 scale and 32 signed bytes.
kernel void ple_rows_bf16(device const bfloat *packed, device bfloat *output,
                          constant uint *p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
  if (i < p[0] * 2048) output[i] = packed[i];
}

kernel void ple_rows_q8_0(device const char *packed, device bfloat *output,
                          constant uint *p [[buffer(15)]], uint i [[thread_position_in_grid]]) {
  if (i >= p[0] * 2048) return;
  device const char *block = packed + i / 32 * 34;
  output[i] = bfloat(float(*(device const half *)block) * float(block[2 + i % 32]));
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

// Fast exact-code NAX short projection (Step 8): every Q4 (0..15) and Q8
// (0..255) integer code is bit-exact in BF16 (8-bit significand), so feeding
// raw integer codes into NAX per affine group and applying s*grp + b*xsum once
// per group eliminates both inner-loop dequant FMAs and BF16 weight rounding.
// The same holds for 5 and 6-bit codes. TABLE is the scales' and biases' type.
template <uint BITS, typename TABLE = FileBF16>
kernel void affine_short_nax_fast(device const bfloat *x,
                                  device const FileWord *codes,
                                  device const TABLE *scales,
                                  device const TABLE *biases,
                                  device bfloat *out,
                                  constant uint *p [[buffer(15)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], n = p[1], group_size = p[3], rows = p[4];
  uint first_row = group.y * 16u;
  x += first_row * k;
  out += first_row * n;
  rows = min(rows - first_row, 16u);
  uint col = group.x * 32u;
#ifdef QD_MMA_TILES
  threadgroup float partial[3][2][32][8];
  PleUnpackFast<BITS, TABLE> u = {codes, scales, biases, k, ctz(group_size)};
  ple_short_mma(x, out, k, n, rows, col, sg, lane, partial, u);
#else
  uint ngroups = k / group_size;
  uint steps_per_group = group_size >> 4; // 4 for group=64, 2 for group=32
#ifdef QD_LINEAR_TILES
  // Layout-independent MPP short projection: each simdgroup stages its 16x16
  // input slice and 32x16 raw-code weight slice in threadgroup memory and reads
  // destination elements through get_multidimensional_index() (Apple10/11+ safe).
  threadgroup bfloat x_sh[8][16 * 16];
  threadgroup bfloat w_sh[8][32 * 16];
  threadgroup float xsum[8][16];
  threadgroup float part[8][16 * 32];
  using t_a = tensor<threadgroup bfloat, extents<int, 16, 16>, tensor_inline>;
  using t_b = tensor<threadgroup bfloat, extents<int, 16, 32>, tensor_inline>;
  t_a ta(x_sh[sg], extents<int, 16, 16>());
  t_b tb(w_sh[sg], extents<int, 16, 32>());
  constexpr auto spec = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> mma;
  auto acc = mma.template get_destination_cooperative_tensor<t_a, t_b, float>();
  auto grp = mma.template get_destination_cooperative_tensor<t_a, t_b, float>();
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i))
      acc[i] = 0.f;
  uint xr = lane >> 1;
  uint xhalf = (lane & 1u) * 8u;
  uint wrow = col + lane;
  for (uint g = sg; g < ngroups; g += 8u) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < grp.get_capacity(); ++i)
      if (grp.is_valid_element(i))
        grp[i] = 0.f;
    float rs = 0.f;
    uint gbase = g * group_size;
    for (uint step = 0; step < steps_per_group; ++step) {
      uint base = gbase + 16u * step;
      if (xr < rows) {
        bfloat4 v0 = *(device const bfloat4 *)(x + xr * k + base + xhalf);
        bfloat4 v1 = *(device const bfloat4 *)(x + xr * k + base + xhalf + 4u);
        *(threadgroup bfloat4 *)(x_sh[sg] + xr * 16u + xhalf) = v0;
        *(threadgroup bfloat4 *)(x_sh[sg] + xr * 16u + xhalf + 4u) = v1;
        rs += ((float(v0.x) + float(v0.y)) + (float(v0.z) + float(v0.w))) +
              ((float(v1.x) + float(v1.y)) + (float(v1.z) + float(v1.w)));
      } else {
        *(threadgroup bfloat4 *)(x_sh[sg] + xr * 16u + xhalf) = bfloat4(0);
        *(threadgroup bfloat4 *)(x_sh[sg] + xr * 16u + xhalf + 4u) = bfloat4(0);
      }
      threadgroup bfloat *wd = w_sh[sg] + lane * 16u;
#pragma clang loop unroll(full)
      for (uint blk = 0; blk < 4u; ++blk) {
        uint elem = wrow * k + base + blk * 4u;
        if (BITS == 8) {
          uint w = uint(codes[elem >> 2]);
          wd[blk * 4u + 0u] = bfloat(float(w & 255u));
          wd[blk * 4u + 1u] = bfloat(float((w >> 8) & 255u));
          wd[blk * 4u + 2u] = bfloat(float((w >> 16) & 255u));
          wd[blk * 4u + 3u] = bfloat(float(w >> 24));
        } else if (BITS == 3) {
          uint half_block = (elem >> 2) & 1u;
          packed_uchar3 b = *(device const packed_uchar3 *)(
              (device const uchar *)codes + (elem >> 3) * 3u);
          uint w = (uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16)) >> (half_block * 12u);
          wd[blk * 4u + 0u] = bfloat(float(w & 7u));
          wd[blk * 4u + 1u] = bfloat(float((w >> 3) & 7u));
          wd[blk * 4u + 2u] = bfloat(float((w >> 6) & 7u));
          wd[blk * 4u + 3u] = bfloat(float((w >> 9) & 7u));
        } else if (BITS != 4) {
          uint half_block = (elem >> 2) & 1u;
          packed_uchar3 b = *(device const packed_uchar3 *)(
              (device const uchar *)codes + (elem >> 3) * BITS + half_block * (BITS / 2));
          uint w = uint(b[0]) | uint(b[1]) << 8 | uint(b[2]) << 16;
          w >>= half_block * (BITS % 2) * 4u;
          constexpr uint MASK = (1u << BITS) - 1u;
#pragma clang loop unroll(full)
          for (uint c = 0; c < 4u; ++c)
            wd[blk * 4u + c] = bfloat(float((w >> (BITS * c)) & MASK));
        } else {
          uint w = uint(codes[elem >> 3]) >> ((elem & 4u) << 2);
          wd[blk * 4u + 0u] = bfloat(float(w & 15u));
          wd[blk * 4u + 1u] = bfloat(float((w >> 4) & 15u));
          wd[blk * 4u + 2u] = bfloat(float((w >> 8) & 15u));
          wd[blk * 4u + 3u] = bfloat(float((w >> 12) & 15u));
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      mma.run(ta, tb, grp);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    rs += simd_shuffle_xor(rs, 1);
    if (!(lane & 1u))
      xsum[sg][xr] = rs;
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint i = 0; i < grp.get_capacity(); ++i)
      if (grp.is_valid_element(i)) {
        auto xy = grp.get_multidimensional_index(i);
        uint idx = (col + uint(xy[0])) * ngroups + g;
        acc[i] += fma(grp[i], float(scales[idx]), xsum[sg][uint(xy[1])] * float(biases[idx]));
      }
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < acc.get_capacity(); ++i)
    if (acc.is_valid_element(i)) {
      auto xy = acc.get_multidimensional_index(i);
      part[sg][uint(xy[1]) * 32u + uint(xy[0])] = acc[i];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint tid = sg * 32u + lane;
#pragma clang loop unroll(full)
  for (uint e = 0; e < 2u; ++e) {
    uint idx = tid + e * 256u;
    uint r = idx >> 5, c = idx & 31u;
    if (r < rows) {
      float sum = 0.f;
      for (uint z = 0; z < 8u; ++z)
        sum += part[z][idx];
      out[r * n + col + c] = bfloat(sum);
    }
  }
#else
  uint fm = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
  uint fn = (((lane >> 2) & 2u) | (lane & 1u)) * 4u;
  constexpr auto spec = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) mma;
  auto left = mma.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = mma.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = mpp_accumulator(mma, left, right);
  auto grp = mpp_accumulator(mma, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i)
    acc[i] = 0.f;
  for (uint g = sg; g < ngroups; g += 8u) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      grp[i] = 0.f;
    float xs0 = 0.f, xs1 = 0.f;
    uint gbase = g * group_size;
    for (uint step = 0; step < steps_per_group; ++step) {
      uint base = gbase + 16u * step + fn;
      bfloat4 l0 = fm < rows ? *(device const bfloat4 *)(x + fm * k + base)
                             : bfloat4(0);
      bfloat4 l1 = (fm + 8u) < rows
                       ? *(device const bfloat4 *)(x + (fm + 8u) * k + base)
                       : bfloat4(0);
      left[0] = l0.x; left[1] = l0.y; left[2] = l0.z; left[3] = l0.w;
      left[4] = l1.x; left[5] = l1.y; left[6] = l1.z; left[7] = l1.w;
      xs0 += (float(l0.x) + float(l0.y)) + (float(l0.z) + float(l0.w));
      xs1 += (float(l1.x) + float(l1.y)) + (float(l1.z) + float(l1.w));
#pragma clang loop unroll(full)
      for (uint r = 0; r < 2u; ++r) {
        uint r_off = fm + 8u * r;
#pragma clang loop unroll(full)
        for (uint t = 0; t < 2u; ++t) {
          uint wrow = col + 16u * t + r_off;
          uint elem = wrow * k + base;
          if (BITS == 8) {
            uint w = uint(codes[elem >> 2]);
            right[8u * t + 4u * r + 0u] = bfloat(float(w & 255u));
            right[8u * t + 4u * r + 1u] = bfloat(float((w >> 8) & 255u));
            right[8u * t + 4u * r + 2u] = bfloat(float((w >> 16) & 255u));
            right[8u * t + 4u * r + 3u] = bfloat(float(w >> 24));
          } else if (BITS == 3) {
            // Eight 3-bit codes fill exactly 3 bytes; keep both halves in bounds.
            uint half_block = (elem >> 2) & 1u;
            packed_uchar3 b = *(device const packed_uchar3 *)(
                (device const uchar *)codes + (elem >> 3) * 3u);
            uint w = (uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16)) >> (half_block * 12u);
            right[8u * t + 4u * r + 0u] = bfloat(float(w & 7u));
            right[8u * t + 4u * r + 1u] = bfloat(float((w >> 3) & 7u));
            right[8u * t + 4u * r + 2u] = bfloat(float((w >> 6) & 7u));
            right[8u * t + 4u * r + 3u] = bfloat(float((w >> 9) & 7u));
          } else if (BITS != 4) {
            // Eight codes take BITS bytes. Either half lies within three of
            // them, the second starting mid-byte when BITS is odd.
            uint half_block = (elem >> 2) & 1u;
            packed_uchar3 b = *(device const packed_uchar3 *)(
                (device const uchar *)codes + (elem >> 3) * BITS + half_block * (BITS / 2));
            uint w = uint(b[0]) | uint(b[1]) << 8 | uint(b[2]) << 16;
            w >>= half_block * (BITS % 2) * 4u;
            constexpr uint MASK = (1u << BITS) - 1u;
#pragma clang loop unroll(full)
            for (uint c = 0; c < 4u; ++c)
              right[8u * t + 4u * r + c] = bfloat(float((w >> (BITS * c)) & MASK));
          } else {
            uint w = uint(codes[elem >> 3]) >> ((elem & 4u) << 2);
            right[8u * t + 4u * r + 0u] = bfloat(float(w & 15u));
            right[8u * t + 4u * r + 1u] = bfloat(float((w >> 4) & 15u));
            right[8u * t + 4u * r + 2u] = bfloat(float((w >> 8) & 15u));
            right[8u * t + 4u * r + 3u] = bfloat(float((w >> 12) & 15u));
          }
        }
      }
      mma.run(left, right, grp);
    }
    xs0 += simd_shuffle_xor(xs0, 1);
    xs0 += simd_shuffle_xor(xs0, 8);
    xs1 += simd_shuffle_xor(xs1, 1);
    xs1 += simd_shuffle_xor(xs1, 8);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      uint idx0 = (col + fn + j) * ngroups + g;
      uint idx1 = (col + 16u + fn + j) * ngroups + g;
      float s0 = float(scales[idx0]), b0 = float(biases[idx0]);
      float s1 = float(scales[idx1]), b1 = float(biases[idx1]);
      acc[j] += fma(grp[j], s0, xs0 * b0);
      acc[4u + j] += fma(grp[4u + j], s0, xs1 * b0);
      acc[8u + j] += fma(grp[8u + j], s1, xs0 * b1);
      acc[12u + j] += fma(grp[12u + j], s1, xs1 * b1);
    }
  }
  threadgroup float partial[7][32][16];
  if (sg) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      partial[sg - 1][lane][i] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) {
      uint row = fm + ((i % 8u) / 4u) * 8u;
      if (row >= rows)
        continue;
      float sum = acc[i];
      for (uint z = 0; z < 7; ++z)
        sum += partial[z][lane][i];
      out[row * n + col + 16u * (i / 8u) + fn + (i & 3u)] = bfloat(sum);
    }
  }
#endif
#endif
}
#define AFFINE_SHORT(NAME, BITS, TABLE)                                          \
  template [[host_name(NAME)]] kernel void affine_short_nax_fast<BITS, TABLE>(    \
      device const bfloat *, device const FileWord *, device const TABLE *,      \
      device const TABLE *, device bfloat *, constant uint *, uint3, uint, uint);
AFFINE_SHORT("affine_short_nax_fast_q3", 3, FileBF16)
AFFINE_SHORT("affine_short_nax_fast_q4", 4, FileBF16)
AFFINE_SHORT("affine_short_nax_fast_q5", 5, FileBF16)
AFFINE_SHORT("affine_short_nax_fast_q6", 6, FileBF16)
AFFINE_SHORT("affine_short_nax_fast_q8", 8, FileBF16)
AFFINE_SHORT("affine_short_nax_fast_q3_f16", 3, FileF16)
AFFINE_SHORT("affine_short_nax_fast_q4_f16", 4, FileF16)
AFFINE_SHORT("affine_short_nax_fast_q5_f16", 5, FileF16)
AFFINE_SHORT("affine_short_nax_fast_q6_f16", 6, FileF16)
AFFINE_SHORT("affine_short_nax_fast_q8_f16", 8, FileF16)
#undef AFFINE_SHORT

// 16x32 NAX short projection for non-uniform 4-bit LUT4 (w = scale * lut[q] + bias).
template <typename TABLE>
kernel void affine_short_nax_fast_lut4_impl(device const bfloat *x,
                                            device const FileWord *codes,
                                            device const TABLE *scales,
                                            device const TABLE *biases,
                                            device const TABLE *lut,
                                            device bfloat *out,
                                            constant uint *p [[buffer(15)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
  uint k = p[0], n = p[1], group_size = p[3], rows = p[4];
  uint first_row = group.y * 16u;
  x += first_row * k;
  out += first_row * n;
  rows = min(rows - first_row, 16u);
  uint col = group.x * 32u;
#ifdef QD_MMA_TILES
  threadgroup float partial[3][2][32][8];
  float book[16];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i)
    book[i] = float(lut[i]);
  PleUnpackLut4<TABLE> u = {codes, scales, biases, book, k, ctz(group_size)};
  ple_short_mma(x, out, k, n, rows, col, sg, lane, partial, u);
#else
  uint fm = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
  uint fn = (((lane >> 2) & 2u) | (lane & 1u)) * 4u;
  uint ngroups = k / group_size;
  uint steps_per_group = group_size >> 4;
  half book[16];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i)
    book[i] = half(float(lut[i]));
  constexpr auto spec = matmul2d_descriptor(
      16, 32, 16, false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) mma;
  auto left = mma.get_left_input_cooperative_tensor<bfloat, half, float>();
  auto right = mma.get_right_input_cooperative_tensor<bfloat, half, float>();
  auto acc = mpp_accumulator(mma, left, right);
  auto grp = mpp_accumulator(mma, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16; ++i)
    acc[i] = 0.f;
  for (uint g = sg; g < ngroups; g += 8u) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      grp[i] = 0.f;
    float xs0 = 0.f, xs1 = 0.f;
    uint gbase = g * group_size;
    for (uint step = 0; step < steps_per_group; ++step) {
      uint base = gbase + 16u * step + fn;
      bfloat4 l0 = fm < rows ? *(device const bfloat4 *)(x + fm * k + base)
                             : bfloat4(0);
      bfloat4 l1 = (fm + 8u) < rows
                       ? *(device const bfloat4 *)(x + (fm + 8u) * k + base)
                       : bfloat4(0);
      left[0] = l0.x; left[1] = l0.y; left[2] = l0.z; left[3] = l0.w;
      left[4] = l1.x; left[5] = l1.y; left[6] = l1.z; left[7] = l1.w;
      xs0 += (float(l0.x) + float(l0.y)) + (float(l0.z) + float(l0.w));
      xs1 += (float(l1.x) + float(l1.y)) + (float(l1.z) + float(l1.w));
#pragma clang loop unroll(full)
      for (uint r = 0; r < 2u; ++r) {
        uint r_off = fm + 8u * r;
#pragma clang loop unroll(full)
        for (uint t = 0; t < 2u; ++t) {
          uint wrow = col + 16u * t + r_off;
          uint elem = wrow * k + base;
          uint w = uint(codes[elem >> 3]) >> ((elem & 4u) << 2);
          right[8u * t + 4u * r + 0u] = book[w & 15u];
          right[8u * t + 4u * r + 1u] = book[(w >> 4) & 15u];
          right[8u * t + 4u * r + 2u] = book[(w >> 8) & 15u];
          right[8u * t + 4u * r + 3u] = book[(w >> 12) & 15u];
        }
      }
      mma.run(left, right, grp);
    }
    xs0 += simd_shuffle_xor(xs0, 1);
    xs0 += simd_shuffle_xor(xs0, 8);
    xs1 += simd_shuffle_xor(xs1, 1);
    xs1 += simd_shuffle_xor(xs1, 8);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      uint idx0 = (col + fn + j) * ngroups + g;
      uint idx1 = (col + 16u + fn + j) * ngroups + g;
      float s0 = float(scales[idx0]), b0 = float(biases[idx0]);
      float s1 = float(scales[idx1]), b1 = float(biases[idx1]);
      acc[j] += fma(grp[j], s0, xs0 * b0);
      acc[4u + j] += fma(grp[4u + j], s0, xs1 * b0);
      acc[8u + j] += fma(grp[8u + j], s1, xs0 * b1);
      acc[12u + j] += fma(grp[12u + j], s1, xs1 * b1);
    }
  }
  threadgroup float partial[7][32][16];
  if (sg) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i)
      partial[sg - 1][lane][i] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16; ++i) {
      uint row = fm + ((i % 8u) / 4u) * 8u;
      if (row >= rows)
        continue;
      float sum = acc[i];
      for (uint z = 0; z < 7; ++z)
        sum += partial[z][lane][i];
      out[row * n + col + 16u * (i / 8u) + fn + (i & 3u)] = bfloat(sum);
    }
  }
#endif
}
template [[host_name("affine_short_nax_fast_lut4")]] kernel void
affine_short_nax_fast_lut4_impl<FileBF16>(device const bfloat *, device const FileWord *,
                                          device const FileBF16 *, device const FileBF16 *,
                                          device const FileBF16 *, device bfloat *,
                                          constant uint *, uint3, uint, uint);
template [[host_name("affine_short_nax_fast_lut4_f16")]] kernel void
affine_short_nax_fast_lut4_impl<FileF16>(device const bfloat *, device const FileWord *,
                                         device const FileF16 *, device const FileF16 *,
                                         device const FileF16 *, device bfloat *,
                                         constant uint *, uint3, uint, uint);
