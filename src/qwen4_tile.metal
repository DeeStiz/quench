// Qwen4 verification of 7 and 8 rows on the matrix units. One SIMD group
// multiplies up to 16 rows by 32 outputs. Weights expand to half, which keeps
// three more bits than BF16, so scores stay close to the single-row kernels
// without matching every bit. Rows past the last repeat it and are not stored.
// The larger projections use affine_short_nax_fast (src/ple.metal).
#include "kv_tiles.h"
#include "bf16_gate.h"
#include "file_affine.h"
#ifdef QD_MMA_TILES
#include <metal_simdgroup_matrix>

static inline uint2 qt_block_coord(uint lane) {
  return uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
               ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
}

// Direct 8x8 MMA for M1-M4: 32 channels (4 x 8) x 8*R rows over [begin, end)
// in 64-element steps. Output layout: out[c*4 + r*2 + e] holds channel
// col + c*8 + at.y and row r*8 + at.x + e.
template <uint R>
static inline void qt_tile_mma_r(device const B *x, uint rows, uint k,
                                 device const FileWord *codes,
                                 device const FileBF16 *scales,
                                 device const FileBF16 *biases, uint4 wi,
                                 uint shift, uint begin, uint end, uint2 at,
                                 thread float *out) {
  simdgroup_float8x8 sum[4][R];
  uint xi[R][2];
#pragma clang loop unroll(full)
  for (uint r = 0; r < R; ++r) {
    xi[r][0] = min(r * 8u + at.x, rows - 1u) * k + at.y * 8u;
    xi[r][1] = min(r * 8u + at.x + 1u, rows - 1u) * k + at.y * 8u;
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c)
      sum[c][r] = simdgroup_float8x8(0.0f);
  }
  for (uint start = begin; start < end; start += 64u) {
    B4 xv[R][2][2];
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) {
      xv[r][0][0] = *(device const B4 *)(x + xi[r][0] + start);
      xv[r][0][1] = *(device const B4 *)(x + xi[r][0] + start + 4u);
      xv[r][1][0] = *(device const B4 *)(x + xi[r][1] + start);
      xv[r][1][1] = *(device const B4 *)(x + xi[r][1] + start + 4u);
    }
#pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c) {
      uint elem = wi[c] + start;
      uint gr = elem >> shift;
      float s = float(scales[gr]), b = float(biases[gr]);
      device const FileWord *wp = codes + (elem >> 2);
      float4 q0 = fma(float4(as_type<uchar4>(uint(wp[0]))), s, b);
      float4 q1 = fma(float4(as_type<uchar4>(uint(wp[1]))), s, b);
      float4 q2 = fma(float4(as_type<uchar4>(uint(wp[2]))), s, b);
      float4 q3 = fma(float4(as_type<uchar4>(uint(wp[3]))), s, b);
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8u; ++j) {
        simdgroup_float8x8 w;
        w.thread_elements()[0] = j < 4u ? q0[j] : q1[j - 4u];
        w.thread_elements()[1] = j < 4u ? q2[j] : q3[j - 4u];
#pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) {
          simdgroup_float8x8 right;
          right.thread_elements()[0] = float(j < 4u ? xv[r][0][0][j] : xv[r][0][1][j - 4u]);
          right.thread_elements()[1] = float(j < 4u ? xv[r][1][0][j] : xv[r][1][1][j - 4u]);
          simdgroup_barrier(mem_flags::mem_none);
          simdgroup_multiply_accumulate(sum[c][r], w, right, sum[c][r]);
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint c = 0; c < 4u; ++c) {
    out[c * 4u + 0u] = sum[c][0].thread_elements()[0];
    out[c * 4u + 1u] = sum[c][0].thread_elements()[1];
    out[c * 4u + 2u] = R > 1 ? sum[c][1].thread_elements()[0] : 0.0f;
    out[c * 4u + 3u] = R > 1 ? sum[c][1].thread_elements()[1] : 0.0f;
  }
}

static inline void qt_tile_mma(device const B *x, uint rows, uint k,
                               device const FileWord *codes,
                               device const FileBF16 *scales,
                               device const FileBF16 *biases, uint4 wi,
                               uint shift, uint begin, uint end, uint2 at,
                               thread float *out) {
  if (rows <= 8u)
    qt_tile_mma_r<1>(x, rows, k, codes, scales, biases, wi, shift, begin, end, at, out);
  else
    qt_tile_mma_r<2>(x, rows, k, codes, scales, biases, wi, shift, begin, end, at, out);
}
#endif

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
  QD_TILE(spec, 16, true) op;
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
  float v[16];
#ifdef QD_MMA_TILES
  uint2 at = qt_block_coord(lane);
  uint4 wi = min(uint4(col + at.y) + uint4(0, 8, 16, 24), n - 1u) * 8192u + at.x * 8u;
  qt_tile_mma(x, rows, 8192u, gates ? inject : codes,
              gates ? inject_scales : scales, gates ? inject_biases : biases,
              wi, ctz(p[gates ? 2 : 1]), sg * span, (sg + 1u) * span, at, v);
  if (!qt_reduce(v, part, sg, sgs, lane))
    return;
  device B *out = gates ? injection : active;
  for (uint i = 0; i < 16u; ++i) {
    uint row = ((i >> 1) & 1u) * 8u + at.x + (i & 1u);
    uint to = col + (i >> 2) * 8u + at.y;
    float z = v[i] * .25f;
    if (row < rows && to < n)
      out[row * n + to] = B((gates ? 2.f : z) / (1.f + fast::exp(-z)));
  }
#else
  uint2 at = kv_patch(lane);
  uint4 wi = min(uint4(col + at.y) + uint4(0, 8, 16, 24), n - 1u) * 8192u + at.x;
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
#endif
}

// Hyper-connection up with the stream mix, 256 to 4 x 2048, one SIMD group a
// stream. As hc_window_up8_mix_fast. p: rows, group. Grid (64, 1, 1), width 128.
kernel void qt_hc_up(device const B *x, device const FileWord *codes,
                     device const FileBF16 *scales,
                     device const FileBF16 *biases, device const B *normed,
                     device B *out, QT_ARGS) {
  threadgroup float part[4][32][16];
  uint rows = p[0], col = g.x * 32u, first = sg * 2048u + col;
  float v[16];
#ifdef QD_MMA_TILES
  uint2 at = qt_block_coord(lane);
  uint4 wi = (uint4(first + at.y) + uint4(0, 8, 16, 24)) * 256u + at.x * 8u;
  qt_tile_mma(x, rows, 256u, codes, scales, biases, wi, ctz(p[1]), 0u, 256u, at, v);
  for (uint i = 0; i < 16u; ++i) {
    uint row = min(((i >> 1) & 1u) * 8u + at.x + (i & 1u), rows - 1u);
    float gate = 1.f / (1.f + fast::exp(-v[i]));
    part[sg][lane][i] = gate * float(normed[row * 8192u + first + (i >> 2) * 8u + at.y]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg)
    return;
  for (uint i = 0; i < 16u; ++i) {
    uint row = ((i >> 1) & 1u) * 8u + at.x + (i & 1u);
    if (row < rows)
      out[row * 2048u + col + (i >> 2) * 8u + at.y] =
          B(((part[0][lane][i] + part[1][lane][i]) +
             (part[2][lane][i] + part[3][lane][i])) * .25f);
  }
#else
  uint2 at = kv_patch(lane);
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
#endif
}

// Shared expert's down projection with its gate, 512 to 2048, in groups of
// 128. As moe_shared_down. p: rows. Grid (64, 1, 1), width 128.
kernel void qt_shared_down(device const B *x, device const FileWord *codes,
                           device const FileBF16 *scales,
                           device const FileBF16 *biases,
                           device const B *shared_gate, device B *out, QT_ARGS) {
  threadgroup float part[7][32][16];
  uint rows = p[0], span = 512u / sgs, col = g.x * 32u;
  float v[16];
#ifdef QD_MMA_TILES
  uint2 at = qt_block_coord(lane);
  uint4 wi = (uint4(col + at.y) + uint4(0, 8, 16, 24)) * 512u + at.x * 8u;
  qt_tile_mma(x, rows, 512u, codes, scales, biases, wi, 7u, sg * span,
              (sg + 1u) * span, at, v);
  if (!qt_reduce(v, part, sg, sgs, lane))
    return;
  for (uint i = 0; i < 16u; ++i) {
    uint row = ((i >> 1) & 1u) * 8u + at.x + (i & 1u);
    if (row < rows)
      out[row * 2048u + col + (i >> 2) * 8u + at.y] =
          B(B(v[i]) * gate_probability(shared_gate[row]));
  }
#else
  uint2 at = kv_patch(lane);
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
#endif
}
