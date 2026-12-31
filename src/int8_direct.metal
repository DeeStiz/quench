// Prompt products of MLX affine g64 weights on 8-bit inputs, with the weight
// codes used as they lie in the checkpoint (src/int8_prefill.h).
//
// A block of 64 inputs x is stored as codes c with one step d and no base,
// x ~ d c, c in -127..127. With weights s q + z and 64 inputs to a weight group,
//
//   sum x w = d s sum(c q) + z T,   T = d sum(c).
//
// The matrix units take two signed or two unsigned bytes. 8-bit weights are
// stored unsigned, so their inputs are stored as c + 128 and the surplus,
// A = -128 s sum(q), comes from a table: sum x w = d (s C + A) + z T. The four
// bits of an expert's weight are a positive signed byte, which needs no A.
//
// Every group's integer sum is exact. Steps and scales are applied in FP32.
// A row's result depends on that row alone, whatever chunk it is read in.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

typedef bfloat B;
typedef vec<bfloat, 4> B4;

#include "bf16_gate.h"
#include "file_affine.h"
#include "int8_direct_tile.h"

#define ID_P constant uint *p [[buffer(15)]]
#define ID_GROUP uint3 g [[threadgroup_position_in_grid]]
#define ID_SG uint sg [[simdgroup_index_in_threadgroup]]
#define ID_LANE uint lane [[thread_index_in_simdgroup]]

// Where a lane's first run of four lies in a cooperative tensor: rows y, y + 8,
// ... and columns x, x + 16, ... follow, two rows to each pass over the columns.
inline uint2 lane_run(uint lane) {
  return uint2((lane >> 3 & 1) * 8 + (lane & 1) * 4, (lane >> 4) * 4 + (lane >> 1 & 3));
}

// Codes and (step, T) of x[M, K]. ROUTED: signed, in the order 0 2 4 6 1 3 5 7
// within eight, to match the experts' nibbles, with a row's steps together.
// Otherwise unsigned, in order, with a group's steps together. One SIMD group
// takes 256 inputs of a row.
// p: K, rows of codes. Grid (K / 256, M, 1), width 32.
template <bool ROUTED>
kernel void int8_direct_pack(device const B *x, device uint2 *codes, device float2 *steps,
                             ID_P, ID_GROUP, ID_LANE) {
  uint K = p[0], block = g.x * 4 + (lane >> 3), part = lane & 7;
  device const B4 *v = (device const B4 *)(x + ulong(g.y) * K + block * 64) + 2 * part;
  DirectCodes c = direct_codes(float4(v[0]), float4(v[1]));
  codes[ulong(g.y) * (K / 8) + block * 8 + part] =
      ROUTED ? uint2(as_type<uint>(char4(int4(c.a.xz, c.b.xz))), as_type<uint>(char4(int4(c.a.yw, c.b.yw))))
             : direct_unsigned(c);
  if (!part)
    steps[ROUTED ? g.y * (K / 64) + block : block * p[1] + g.y] = float2(c.step, c.step * float(c.sum));
}
template [[host_name("int8_direct_pack")]] kernel void
int8_direct_pack<false>(device const B *, device uint2 *, device float2 *, constant uint *, uint3, uint);
template [[host_name("int8_direct_pack_routed")]] kernel void
int8_direct_pack<true>(device const B *, device uint2 *, device float2 *, constant uint *, uint3, uint);

// s, A and z of each 64 weights of W[N, K], by weight group, then table, then
// output, so that four outputs load at once. p: K, N, group. Grid N K / 64 threads.
kernel void int8_direct_columns(device const FileWord *w, device const FileBF16 *scales,
                                device const FileBF16 *biases, device float *out, ID_P,
                                uint i [[thread_position_in_grid]]) {
  uint groups = p[0] / 64, n = i / groups, k = i % groups, sum = 0;
  UNROLL for (uint j = 0; j < 16; ++j) {
    uint v = w[i * 16 + j];
    v = (v & 0x00ff00ffu) + (v >> 8 & 0x00ff00ffu);
    sum += (v & 0xffffu) + (v >> 16);
  }
  uint at = n * (p[0] / p[2]) + k * 64 / p[2];
  float s = scales[at];
  device float *to = out + k * 3 * p[1] + n;
  to[0] = s;
  to[p[1]] = -128.0f * s * float(sum);
  to[2 * p[1]] = biases[at];
}

// y[M, N] = x W^T for 8-bit weights, 64 rows by 64 outputs to a threadgroup.
// p: K, N, M, rows of codes. Grid (N / 64, M / 64 rounded up, 1), width 128.
kernel void int8_direct_q8(device const uchar *codes, device const uchar *w,
                           device const float4 *columns, device B *y,
                           device const float2 *steps, ID_P, ID_GROUP) {
  const uint row = g.y * 64, col = g.x * 64;
  const DirectRuns at = direct_runs();
  float4 total[8];
  direct_tile(codes, w, columns, steps, p[0], p[1], p[3], row, col, at, total);
  UNROLL for (uint i = 0; i < 8; ++i)
    if (row + at.r(i) < p[2])
      *(device B4 *)(y + ulong(row + at.r(i)) * p[1] + col + at.c(i)) = B4(total[i]);
}

// Signed codes of 256 inputs with one step, shared by all 32 lanes of a group.
// The weights re-rounded to one scale per 256 (int8_direct_requant256) are
// signed too, so the product needs no offset table: sum x w = d s sum(c q).
inline DirectCodes direct_codes256(float4 a, float4 b) {
  float4 hi = max(abs(a), abs(b));
  float most = simd_max(max(max(hi.x, hi.y), max(hi.z, hi.w)));
  DirectCodes c;
  c.step = max(most * (1.0f / 127.0f), 0x1p-120f);
  float inverse = precise::divide(1.0f, c.step);
  c.a = int4(clamp(rint(a * inverse), -127.0f, 127.0f));
  c.b = int4(clamp(rint(b * inverse), -127.0f, 127.0f));
  c.sum = 0;
  return c;
}

// Codes and one step per 256 inputs of x[M, K], signed and in order. p: K,
// rows of codes. Grid (K / 256, M, 1), width 32.
kernel void int8_direct_pack256(device const B *x, device uint2 *codes, device float *steps,
                                ID_P, ID_GROUP, ID_LANE) {
  uint K = p[0], block = g.x;
  device const B4 *v = (device const B4 *)(x + ulong(g.y) * K + block * 256) + 2 * lane;
  DirectCodes c = direct_codes256(float4(v[0]), float4(v[1]));
  codes[ulong(g.y) * (K / 8) + block * 32 + lane] =
      uint2(as_type<uint>(char4(c.a)), as_type<uint>(char4(c.b)));
  if (!lane)
    steps[block * p[1] + g.y] = c.step;
}

// Re-rounds the 8-bit affine weights W[N, K] to signed bytes with one scale for
// each 256 weights of an output. p: K, N, group. Grid (K / 256, N, 1), width 256.
kernel void int8_direct_requant256(device const FileWord *w, device const FileBF16 *scales,
                                   device const FileBF16 *biases, device int8_t *out,
                                   device float *steps, ID_P, ID_GROUP,
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float mosts[8];
  const uint K = p[0], N = p[1], group = p[2], block = g.x, n = g.y;
  const uint at = n * (K / group) + block * (256 / group) + tid / group;
  const float s = scales[at], z = biases[at];
  const uint index = n * K + block * 256 + tid;
  const float v = float(((device const uchar *)w)[index]) * s + z;
  const float most = simd_max(fabs(v));
  if ((tid & 31) == 0)
    mosts[tid >> 5] = most;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) {
    float all = 0;
    UNROLL for (uint i = 0; i < 8; ++i)
      all = max(all, mosts[i]);
    mosts[0] = max(all * (1.0f / 127.0f), 0x1p-120f);
    steps[block * N + n] = mosts[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inverse = precise::divide(1.0f, mosts[0]);
  out[index] = (int8_t)clamp(rint(v * inverse), -127.0f, 127.0f);
}

// The product of 64 coded rows and 64 outputs with one scale per 256 inputs
// and weights. Four 64-input matrix products add into the integer accumulator,
// then one fold applies their shared step and scale.
inline void direct_tile256(device const uchar *codes, device const uchar *w,
                           device const float *scales, device const float *steps, int K, int N,
                           int ROWS, int row, int col, DirectRuns at, thread float4 (&total)[8]) {
  constexpr auto add = matmul2d_descriptor(64, 64, 64, false, true, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
  // Both operands are signed bytes: the matrix units multiply signed by signed.
  typedef tensor<device int8_t, dextents<int, 2>, tensor_inline> signed_bytes;
  matmul2d<add, execution_simdgroups<4>> op;
  auto c = op.get_destination_cooperative_tensor<signed_bytes, signed_bytes, int>();
  signed_bytes a((device int8_t *)codes, dextents<int, 2>(K, ROWS));
  signed_bytes b((device int8_t *)w, dextents<int, 2>(K, N));
  UNROLL for (uint i = 0; i < 8; ++i)
    total[i] = 0;
  for (int kb = 0; kb < K / 256; ++kb) {
    UNROLL for (uint i = 0; i < 32; ++i)
      c[i] = 0;
    UNROLL for (uint t = 0; t < 4; ++t) {
      auto left = a.slice<64, 64>(kb * 256 + t * 64, row);
      auto right = b.slice<64, 64>(kb * 256 + t * 64, col);
      op.run(left, right, c);
    }
    // A run holds four neighbouring outputs, each with its own scale.
    float4 s[2];
    float e[4];
    UNROLL for (uint h = 0; h < 2; ++h)
      s[h] = *(device const float4 *)(scales + kb * N + col + at.col[h]);
    UNROLL for (uint i = 0; i < 4; ++i)
      e[i] = steps[kb * ROWS + row + at.row[i]];
    UNROLL for (uint i = 0; i < 8; ++i) {
      const uint q = (i & 1) + (i >> 2) * 2, h = i >> 1 & 1;
      const float4 v = float4(int4(c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]));
      total[i] = fma(e[q] * s[h], v, total[i]);
    }
  }
}

// y[M, N] = x W^T for re-rounded weights with one scale per 256 inputs.
// p: K, N, M, rows of codes. Grid (N / 64, M / 64 rounded up, 1), width 128.
kernel void int8_direct_q8_256(device const uchar *codes, device const uchar *w,
                               device const float *scales, device B *y,
                               device const float *steps, ID_P, ID_GROUP) {
  const uint row = g.y * 64, col = g.x * 64;
  const DirectRuns at = direct_runs();
  float4 total[8];
  direct_tile256(codes, w, scales, steps, p[0], p[1], p[3], row, col, at, total);
  UNROLL for (uint i = 0; i < 8; ++i)
    if (row + at.r(i) < p[2])
      *(device B4 *)(y + ulong(row + at.r(i)) * p[1] + col + at.c(i)) = B4(total[i]);
}

// MSL 4.1 can keep the address space in decltype(left), which the operation then
// refuses. References give it the plain types, as in src/mpp_accumulator.h.
template <typename Op, typename L, typename R>
inline auto integer_sums(thread Op &op, thread L &, thread R &) {
  return op.template get_destination_cooperative_tensor<L, R, int>();
}

template <typename T> inline void put(thread T &operand, uint at, uint word) {
  const char4 bytes = as_type<char4>(word);
  UNROLL for (uint i = 0; i < 4; ++i)
    operand[at + i] = bytes[i];
}

// ROWS (16 or 32) rows by 32 outputs over K inputs, by one SIMD group. words are the weight
// codes of the first output, scale holds s and z of each group and output, and
// rows has the four coded rows y + 8 j. total[2 j + r] holds outputs x + 16 r on.
template <uint ROWS>
inline void routed_tile(device const uchar *codes, device const float2 *steps, uint4 rows,
                        device const FileWord *words, threadgroup const B (*scale)[2][32], uint K,
                        uint2 at, thread float4 (&total)[8]) {
  // A product of two operands held in registers takes 32 inputs.
  constexpr auto d = matmul2d_descriptor(int(ROWS), 32, 32, false, true, false,
                                         matmul2d_descriptor::mode::multiply);
  constexpr auto more = matmul2d_descriptor(int(ROWS), 32, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroup> op;
  matmul2d<more, execution_simdgroup> op_add;
  auto left = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto right = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
  auto c = integer_sums(op, left, right);
  constexpr uint J = ROWS / 8;
  UNROLL for (uint i = 0; i < 2 * J; ++i)
    total[i] = 0;
  words += at.y * (K / 8) + at.x / 2;
#define FETCH(G)                                                               \
  UNROLL for (uint j = 0; j < 4; ++j) {                                        \
    if (j < J)                                                                 \
      v[j] = *(device const uint4 *)(codes + ulong(rows[j]) * K + (G) * 64 + at.x * 4); \
    w[j] = uint2(words[j * K + (G) * 8], words[j * K + (G) * 8 + 1]);          \
  }
  uint4 v[4], u[4];
  uint2 w[4];
  FETCH(0)
  for (uint k = 0; k < K / 64; ++k) {
    UNROLL for (uint j = 0; j < 4; ++j)
      u[j] = uint4(w[j].x, w[j].x >> 4, w[j].y, w[j].y >> 4) & 0x0f0f0f0fu;
    UNROLL for (uint t = 0; t < 2; ++t) {
      UNROLL for (uint j = 0; j < 4; ++j)
        UNROLL for (uint q = 0; q < 2; ++q) {
          if (j < J)
            put(left, j / 2 * 16 + q * 8 + j % 2 * 4, v[j][2 * t + q]);
          put(right, q * 16 + j * 4, u[j][2 * t + q]);
        }
      if (t)
        op_add.run(left, right, c);
      else
        op.run(left, right, c);
    }
    if (k + 1 < K / 64)
      FETCH(k + 1)
    threadgroup const B4 *s = (threadgroup const B4 *)(scale[k][0] + at.x);
    threadgroup const B4 *z = (threadgroup const B4 *)(scale[k][1] + at.x);
    const float4 scales[2] = {float4(s[0]), float4(s[4])}, biases[2] = {float4(z[0]), float4(z[4])};
    UNROLL for (uint j = 0; j < J; ++j) {
      const float2 step = steps[rows[j] * (K / 64) + k];
      UNROLL for (uint q = 0; q < 2; ++q) {
        const uint e = j / 2 * 16 + q * 8 + j % 2 * 4;
        const float4 v = float4(int4(c[e], c[e + 1], c[e + 2], c[e + 3]));
        total[2 * j + q] = fma(biases[q], float4(step.y), fma(scales[q] * step.x, v, total[2 * j + q]));
      }
    }
  }
}

// The tile of a run of expert rows (expert_offsets16_parallel): its first row,
// how many it has, and whose they are. p[4] is runs of 16 rows (2) or 32 (1).
struct Run { uint row, limit, expert; };
inline bool routed_run(device const uint *owner, device const uint *runs, uint index, uint mode,
                       thread Run &run) {
  if (index >= runs[0])
    return false;
  uint tile = runs[1 + index] & 0xffffffu, rows = mode == 2 ? 16 : 32;
  run = {tile * rows, (runs[1 + index] >> 24) * rows, owner[tile]};
  return true;
}

// Half of a tile's scales and biases, for one of its two sets of 32 outputs.
inline void routed_scales(device const FileBF16 *scales, device const FileBF16 *biases, uint first,
                          uint K, uint half_, uint lane, threadgroup B (*to)[2][32]) {
  const uint groups = K / 64;
  first = (first + lane) * groups;
  for (uint k = half_ * (groups / 2); k < (half_ + 1) * (groups / 2); ++k) {
    to[k][0][lane] = B(float(scales[first + k]));
    to[k][1][lane] = B(float(biases[first + k]));
  }
}

// silu(x G^T) * (x U^T) of every expert's rows. SIMD groups 0 and 1 take the
// gate for the tile's two halves, 2 and 3 the other projection.
// p: K <= 2048, N, M, 64, run mode. Grid (N / 32, runs, 1), width 128.
kernel void int8_direct_q4_glu(device const uchar *codes, device const FileWord *gate,
                               device const FileBF16 *gate_scales, device const FileBF16 *gate_biases,
                               device B *out, device const uint *owner, device const uint *runs,
                               device const FileWord *up, device const FileBF16 *up_scales,
                               device const FileBF16 *up_biases, device const uint *source,
                               device const float2 *steps, ID_P, ID_GROUP, ID_SG, ID_LANE) {
  threadgroup B scale[2][32][2][32];
  threadgroup B parked[2][64][32];
  const uint K = p[0], N = p[1], which = sg >> 1, half_ = sg & 1;
  Run run;
  if (!routed_run(owner, runs, g.y, p[4], run))
    return;
  const uint first = run.expert * N + g.x * 32;
  routed_scales(which ? up_scales : gate_scales, which ? up_biases : gate_biases, first, K, half_, lane,
                scale[which]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (half_ * 32 < run.limit) {
    const uint2 at = lane_run(lane);
    const uint own = run.row + half_ * 32 + at.y;
    const uint4 rows(source[own], source[own + 8],
                     run.limit > half_ * 32 + 16 ? source[own + 16] : 0,
                     run.limit > half_ * 32 + 16 ? source[own + 24] : 0);
    float4 total[8];
    device const FileWord *words = (which ? up : gate) + ulong(first) * (K / 8);
    if (run.limit > half_ * 32 + 16)
      routed_tile<32>(codes, steps, rows, words, scale[which], K, at, total);
    else
      routed_tile<16>(codes, steps, rows, words, scale[which], K, at, total);
    UNROLL for (uint j = 0; j < 4; ++j)
      UNROLL for (uint q = 0; q < 2; ++q)
        *(threadgroup B4 *)(parked[which][half_ * 32 + at.y + 8 * j] + at.x + 16 * q) = B4(total[2 * j + q]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint row = sg; row < run.limit; row += 4) {
    B a = parked[0][row][lane];
    out[ulong(run.row + row) * N + g.x * 32 + lane] = B(a * gate_probability(a)) * parked[1][row][lane];
  }
}

// x W^T of every expert's rows, which are coded in tile order. A SIMD group
// takes half a tile's rows and half its 64 outputs.
// p: K <= 2048, N, M, 64, run mode. Grid (N / 64, runs, 1), width 128.
kernel void int8_direct_q4(device const uchar *codes, device const FileWord *w,
                           device const FileBF16 *scales, device const FileBF16 *biases,
                           device B *out, device const uint *owner, device const uint *runs,
                           device const float2 *steps, ID_P, ID_GROUP, ID_SG, ID_LANE) {
  threadgroup B scale[2][32][2][32];
  const uint K = p[0], N = p[1], which = sg >> 1, half_ = sg & 1;
  Run run;
  if (!routed_run(owner, runs, g.y, p[4], run))
    return;
  const uint col = g.x * 64 + which * 32, first = run.expert * N + col;
  routed_scales(scales, biases, first, K, half_, lane, scale[which]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (half_ * 32 >= run.limit)
    return;
  const uint2 at = lane_run(lane);
  const uint own = run.row + half_ * 32 + at.y, live = run.limit - half_ * 32;
  const uint4 rows = own + (live > 16 ? uint4(0, 8, 16, 24) : uint4(0, 8, 0, 8));
  float4 total[8];
  device const FileWord *words = w + ulong(first) * (K / 8);
  if (live > 16)
    routed_tile<32>(codes, steps, rows, words, scale[which], K, at, total);
  else
    routed_tile<16>(codes, steps, rows, words, scale[which], K, at, total);
  UNROLL for (uint j = 0; j < (live > 16 ? 4 : 2); ++j)
    UNROLL for (uint q = 0; q < 2; ++q)
      *(device B4 *)(out + ulong(own + 8 * j) * N + col + at.x + 16 * q) = B4(total[2 * j + q]);
}
