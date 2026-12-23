// Qwen4 verification of 7 and 8 rows on the matrix units. One SIMD group
// multiplies up to 16 rows by 32 outputs. Weights expand to half, which keeps
// three more bits than BF16, so scores stay close to the single-row kernels
// without matching every bit. Rows past the last repeat it and are not stored.
// The larger projections use affine_short_nax_fast (src/ple.metal).
#include "kv_tiles.h"
#include "bf16_gate.h"
#include "file_affine.h"

inline float4 qt_codes(device const FileWord *codes, uint elem) {
  return float4(as_type<uchar4>(uint(codes[elem >> 2])));
}

// Q8 weights. xi: the lane's two activation rows; wi: its four weight channels, as
// element offsets that include the lane's column. shift: log2 of the group.
inline void qt_tile(device const B *x, uint2 xi, device const FileWord *codes,
                    device const FileBF16 *scales,
                    device const FileBF16 *biases, uint4 wi, uint shift,
                    uint begin, uint end, thread float *out) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> op;
  auto left = op.get_left_input_cooperative_tensor<B, half, float>();
  auto right = op.get_right_input_cooperative_tensor<B, half, float>();
  auto acc = mpp_accumulator(op, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i)
    acc[i] = 0.0f;
#pragma clang loop unroll(disable)
  for (uint start = begin; start < end; start += 64u) {
    float s[4], b[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
      uint at = (wi[i] + start) >> shift;
      s[i] = float(scales[at]);
      b[i] = float(biases[at]);
    }
#pragma clang loop unroll(full)
    for (uint delta = 0; delta < 64u; delta += 16u) {
      uint k = start + delta;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {
        half4 w = half4(fma(qt_codes(codes, wi[i] + k), s[i], b[i]));
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j)
          right[i * 4u + j] = w[j];
      }
      B8 a = kv_load_dev(x + xi[0] + k, x + xi[1] + k);
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i)
        left[i] = a[i];
      op.run(left, right, acc);
    }
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i)
    out[i] = acc[i];
}

inline uint4 qt_channels(uint col, uint k, uint2 at) {
  return (uint4(col + at.y) + uint4(0, 8, 16, 24)) * k + at.x;
}

inline uint2 qt_rows(uint rows, uint k, uint2 at) {
  return min(uint2(at.y, at.y + 8u), rows - 1u) * k + at.x;
}

// Sums the SIMD groups' partial tiles; true in the one that stores.
inline bool qt_reduce(thread float *v, threadgroup float (*part)[32][16],
                      uint sg, uint sgs, uint lane) {
  if (sgs == 1u)
    return true;
  if (sg)
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i)
      part[sg - 1u][lane][i] = v[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg)
    return false;
  for (uint z = 0; z + 1u < sgs; ++z)
#pragma clang loop unroll(full)
    for (uint i = 0; i < 16u; ++i)
      v[i] += part[z][lane][i];
  return true;
}

#define QT_ARGS                                                                \
  constant uint *p [[buffer(15)]], uint3 g [[threadgroup_position_in_grid]],   \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint sgs [[simdgroups_per_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]]

// Hyper-connection down with its activation, 8192 to 256, and in group 8 the
// block injection, 8192 to 4. As hc_window_down8_inject.
// p: rows, group, injection group. Grid (8 or 9, 1, 1), width 256.
kernel void qt_hc_down(device const B *x, device const FileWord *codes,
                       device const FileBF16 *scales,
                       device const FileBF16 *biases,
                       device const FileWord *inject,
                       device const FileBF16 *inject_scales,
                       device const FileBF16 *inject_biases, device B *active,
                       device B *injection, QT_ARGS) {
  threadgroup float part[7][32][16];
  bool gates = g.x == 8u;
  uint rows = p[0], n = gates ? 4u : 256u, col = gates ? 0u : g.x * 32u;
  uint span = 8192u / sgs;
  uint2 at = kv_patch(lane);
  uint4 wi = min(uint4(col + at.y) + uint4(0, 8, 16, 24), n - 1u) * 8192u + at.x;
  float v[16];
  qt_tile(x, qt_rows(rows, 8192u, at), gates ? inject : codes,
          gates ? inject_scales : scales, gates ? inject_biases : biases, wi,
          ctz(p[gates ? 2 : 1]), sg * span, (sg + 1u) * span, v);
  if (!qt_reduce(v, part, sg, sgs, lane))
    return;
  device B *out = gates ? injection : active;
  for (uint i = 0; i < 16u; ++i) {
    uint row = at.y + ((i >> 2) & 1u) * 8u;
    uint to = col + (i >> 3) * 16u + at.x + (i & 3u);
    float z = v[i] * .25f;
    if (row < rows && to < n)
      out[row * n + to] = B((gates ? 2.f : z) / (1.f + fast::exp(-z)));
  }
}

// Hyper-connection up with the stream mix, 256 to 4 x 2048, one SIMD group a
// stream. As hc_window_up8_mix_fast. p: rows, group. Grid (64, 1, 1), width 128.
kernel void qt_hc_up(device const B *x, device const FileWord *codes,
                     device const FileBF16 *scales,
                     device const FileBF16 *biases, device const B *normed,
                     device B *out, QT_ARGS) {
  threadgroup float part[4][32][16];
  uint rows = p[0], col = g.x * 32u, first = sg * 2048u + col;
  uint2 at = kv_patch(lane);
  float v[16];
  qt_tile(x, qt_rows(rows, 256u, at), codes, scales, biases,
          qt_channels(first, 256u, at), ctz(p[1]), 0u, 256u, v);
  for (uint i = 0; i < 16u; ++i) {
    uint row = min(at.y + ((i >> 2) & 1u) * 8u, rows - 1u);
    float gate = 1.f / (1.f + fast::exp(-v[i]));
    part[sg][lane][i] =
        gate * float(normed[row * 8192u + first + (i >> 3) * 16u + at.x + (i & 3u)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg)
    return;
  for (uint i = 0; i < 16u; ++i) {
    uint row = at.y + ((i >> 2) & 1u) * 8u;
    if (row < rows)
      out[row * 2048u + col + (i >> 3) * 16u + at.x + (i & 3u)] =
          B(((part[0][lane][i] + part[1][lane][i]) +
             (part[2][lane][i] + part[3][lane][i])) * .25f);
  }
}

// Shared expert's down projection with its gate, 512 to 2048, in groups of
// 128. As moe_shared_down. p: rows. Grid (64, 1, 1), width 128.
kernel void qt_shared_down(device const B *x, device const FileWord *codes,
                           device const FileBF16 *scales,
                           device const FileBF16 *biases,
                           device const B *shared_gate, device B *out, QT_ARGS) {
  threadgroup float part[7][32][16];
  uint rows = p[0], span = 512u / sgs, col = g.x * 32u;
  uint2 at = kv_patch(lane);
  float v[16];
  qt_tile(x, qt_rows(rows, 512u, at), codes, scales, biases,
          qt_channels(col, 512u, at), 7u, sg * span, (sg + 1u) * span, v);
  if (!qt_reduce(v, part, sg, sgs, lane))
    return;
  for (uint i = 0; i < 16u; ++i) {
    uint row = at.y + ((i >> 2) & 1u) * 8u;
    if (row < rows)
      out[row * 2048u + col + (i >> 3) * 16u + at.x + (i & 3u)] =
          B(B(v[i]) * gate_probability(shared_gate[row]));
  }
}
