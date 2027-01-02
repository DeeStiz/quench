// EXL3 projections on packed checkpoints. See docs/exl3.md for the layout.
// Decode and short verify (1..8 rows) use coalesced tile loads with register
// multi-row reuse; prompt chunks (9+ rows) decode tiles into threadgroup half
// buffers and multiply on M5 NAX / portable / MMA 16x32x16 tiles.
#include "kv_tiles.h"
using namespace metal;
#include "bf16_gate.h"
#ifdef QD_MMA_TILES
#include <metal_simdgroup_matrix>

static inline uint2 exl3_block_coord(uint lane) {
  return uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
               ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
}
#endif

#define PARAM constant uint *p [[buffer(15)]]
#define GRID uint3 g [[threadgroup_position_in_grid]]
#define TID uint t [[thread_index_in_threadgroup]]

// One Sylvester transform per block of 128. Normalize both transforms
// together on output. The first five butterflies stay within a SIMD group.
inline float hadamard128(float x, uint t, threadgroup float *block) {
  for (uint d = 1; d < 32; d *= 2) {
    float other = simd_shuffle_xor(x, ushort(d));
    x = t & d ? other - x : other + x;
  }
  block[t] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint j = t & 31;
  float a = block[j], b = block[j + 32], c = block[j + 64], d = block[j + 96];
  float lo = t & 32 ? a - b : a + b;
  float hi = t & 32 ? c - d : c + d;
  return t & 64 ? lo - hi : lo + hi;
}

kernel void exl3_input(device const bfloat *x, device const half *su, device float *rot,
                       PARAM, GRID, TID) {
  threadgroup float block[128];
  uint col = g.x * 128 + t;
  ulong i = ulong(g.y) * p[0] + col;
  rot[i] = hadamard128(float(x[i]) * float(su[col]), t, block);
}

kernel void exl3_output(device const float *product, device const half *sv, device bfloat *y,
                        PARAM, GRID, TID) {
  threadgroup float block[128];
  uint col = g.x * 128 + t;
  ulong i = ulong(g.y) * ((p[0] + 127u) & ~127u) + col;
  float dot = hadamard128(product[i], t, block);
  if (col < p[0])
    y[ulong(g.y) * p[0] + col] = bfloat(dot * (1.0f / 128.0f) * float(sv[col]));
}

// The last 16 bits ending at 'end' in a circular, MSB-first stream of
// little-endian words staged in threadgroup memory.
inline uint window16_tg(threadgroup const uint *tile, uint words, uint end) {
  uint j = end >> 5, shift = end & 31u;
  uint v = tile[j ? j - 1u : words - 1u];
  if (shift)
    v = (v << shift) | (tile[j] >> (32u - shift));
  return v & 65535u;
}

template <uint BOOK>
inline half value16_book(uint i) {
  if constexpr (BOOK == 2u) { // mul1: binary16 exponent 0x6400 has unit spacing 1
    uchar4 u = as_type<uchar4>(i * 0x83dcd12du);
    half h = as_type<half>(ushort(0x6400u + uint(u.x) + u.y + u.z + u.w));
    return fma(h, as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931)));
  } else {
    uint v = BOOK ? i * 0xcbac1fedu : i * 89226354u + 64248484u; // MCG or 3inst
    half2 pair = as_type<half2>((v & 0x8fff8fffu) ^ 0x3b603b60u);
    return half(pair.x + pair.y);
  }
}

inline float value16(uint i, uint book) {
  if (book == 2u)
    return float(value16_book<2u>(i));
  return book ? float(value16_book<1u>(i)) : float(value16_book<0u>(i));
}

// Decode a lane's eight weights (four K positions x two output columns) from
// one 16x16 EXL3 tile. 2, 4 and 8 bpw stay in registers with coalesced loads
// and SIMD shuffles; all other rates stage the tile once into threadgroup RAM.
template <uint BOOK, uint BITS2>
inline void decode_tile_lane(device const uint *tile, uint bits2, uint lane,
                             threadgroup uint *tg, thread half2 (&w)[4]) {
  if constexpr (BITS2 == 8u) {
    uint cur = tile[lane];
    uint prev = simd_shuffle(cur, ushort((lane - 1u) & 31u));
    w[0] = half2(value16_book<BOOK>(((prev << 4) | (cur >> 28)) & 65535u),
                 value16_book<BOOK>(((prev << 20) | (cur >> 12)) & 65535u));
    w[1] = half2(value16_book<BOOK>(((prev << 8) | (cur >> 24)) & 65535u),
                 value16_book<BOOK>(((prev << 24) | (cur >> 8)) & 65535u));
    w[2] = half2(value16_book<BOOK>(((prev << 12) | (cur >> 20)) & 65535u),
                 value16_book<BOOK>(((prev << 28) | (cur >> 4)) & 65535u));
    w[3] = half2(value16_book<BOOK>(((prev << 16) | (cur >> 16)) & 65535u),
                 value16_book<BOOK>(cur & 65535u));
  } else if constexpr (BITS2 == 16u) {
    uint w0 = tile[2u * lane], w1 = tile[2u * lane + 1u];
    uint prev = simd_shuffle(w1, ushort((lane - 1u) & 31u));
    w[0] = half2(value16_book<BOOK>(((prev << 8) | (w0 >> 24)) & 65535u),
                 value16_book<BOOK>(((w0 << 8) | (w1 >> 24)) & 65535u));
    w[1] = half2(value16_book<BOOK>(((prev << 16) | (w0 >> 16)) & 65535u),
                 value16_book<BOOK>(((w0 << 16) | (w1 >> 16)) & 65535u));
    w[2] = half2(value16_book<BOOK>(((prev << 24) | (w0 >> 8)) & 65535u),
                 value16_book<BOOK>(((w0 << 24) | (w1 >> 8)) & 65535u));
    w[3] = half2(value16_book<BOOK>(w0 & 65535u), value16_book<BOOK>(w1 & 65535u));
  } else if constexpr (BITS2 == 4u) {
    uint loaded = lane < 16u ? tile[lane] : 0u;
    uint m = lane >> 1;
    uint cur = simd_shuffle(loaded, ushort(m));
    uint prev = simd_shuffle(loaded, ushort((m - 1u) & 15u));
    if (!(lane & 1u)) {
      w[0] = half2(value16_book<BOOK>(((prev << 2) | (cur >> 30)) & 65535u),
                   value16_book<BOOK>(((prev << 10) | (cur >> 22)) & 65535u));
      w[1] = half2(value16_book<BOOK>(((prev << 4) | (cur >> 28)) & 65535u),
                   value16_book<BOOK>(((prev << 12) | (cur >> 20)) & 65535u));
      w[2] = half2(value16_book<BOOK>(((prev << 6) | (cur >> 26)) & 65535u),
                   value16_book<BOOK>(((prev << 14) | (cur >> 18)) & 65535u));
      w[3] = half2(value16_book<BOOK>(((prev << 8) | (cur >> 24)) & 65535u),
                   value16_book<BOOK>(((prev << 16) | (cur >> 16)) & 65535u));
    } else {
      w[0] = half2(value16_book<BOOK>((cur >> 14) & 65535u),
                   value16_book<BOOK>((cur >> 6) & 65535u));
      w[1] = half2(value16_book<BOOK>((cur >> 12) & 65535u),
                   value16_book<BOOK>((cur >> 4) & 65535u));
      w[2] = half2(value16_book<BOOK>((cur >> 10) & 65535u),
                   value16_book<BOOK>((cur >> 2) & 65535u));
      w[3] = half2(value16_book<BOOK>((cur >> 8) & 65535u), value16_book<BOOK>(cur & 65535u));
    }
  } else {
    uint b2 = BITS2 ? BITS2 : bits2;
    uint words = 4u * b2;
    if (lane < words)
      tg[lane] = tile[lane];
    if (words > 32u && lane + 32u < words)
      tg[lane + 32u] = tile[lane + 32u];
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
      uint pos = lane * 8u + j + 1u;
      uint a = window16_tg(tg, words, (pos * b2) >> 1);
      uint b = window16_tg(tg, words, ((pos + 4u) * b2) >> 1);
      w[j] = half2(value16_book<BOOK>(a), value16_book<BOOK>(b));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// One group per 16 output channels and R input rows. Each SIMD group walks
// every fourth input tile. Bit-identical FP32 accumulation for every R.
template <uint BOOK, uint BITS2, uint R>
inline void product16_impl(device const float *rot, device const uint *packed, device float *out,
                           uint K, uint N, uint bits2, uint col_tile, uint row_base, uint t,
                           threadgroup float2 (*parts)[4][8], threadgroup uint (*tg)[64]) {
  uint lane = t & 31u, sg = t >> 5;
  uint b2 = BITS2 ? BITS2 : bits2;
  uint words = 4u * b2;
  uint tile_stride = (N >> 4) * words;
  float2 sum[R];
#pragma clang loop unroll(full)
  for (uint r = 0; r < R; ++r)
    sum[r] = 0.0f;
  for (uint k = sg; k < (K >> 4); k += 4u) {
    device const uint *tile = packed + (ulong(k) * (N >> 4) + col_tile) * words;
    half2 w[4];
    decode_tile_lane<BOOK, BITS2>(tile, b2, lane, tg[sg], w);
    uint k_base = 16u * k + 2u * (lane & 3u);
    float2 wf[4] = {float2(w[0]), float2(w[1]), float2(w[2]), float2(w[3])};
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) {
      device const float *row = rot + ulong(row_base + r) * K + k_base;
      float x0 = row[0], x1 = row[1], x2 = row[8], x3 = row[9];
      sum[r] = fma(x0, wf[0], sum[r]);
      sum[r] = fma(x1, wf[1], sum[r]);
      sum[r] = fma(x2, wf[2], sum[r]);
      sum[r] = fma(x3, wf[3], sum[r]);
    }
    (void)tile_stride;
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < R; ++r) {
    sum[r] += simd_shuffle_xor(sum[r], 1);
    sum[r] += simd_shuffle_xor(sum[r], 2);
    if ((lane & 3u) == 0u)
      parts[r][sg][lane >> 2] = sum[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 8u) {
#pragma clang loop unroll(full)
    for (uint r = 0; r < R; ++r) {
      float2 v = (parts[r][0][t] + parts[r][1][t]) + (parts[r][2][t] + parts[r][3][t]);
      ulong off = ulong(row_base + r) * N + col_tile * 16u + t;
      out[off] = v.x;
      out[off + 8u] = v.y;
    }
  }
}

template <uint BOOK, uint R>
inline void product16_bits(device const float *rot, device const uint *packed, device float *out,
                           uint K, uint N, uint bits2, uint col_tile, uint row_base, uint t,
                           threadgroup float2 (*parts)[4][8], threadgroup uint (*tg)[64]) {
  switch (bits2) {
  case 4u:
    product16_impl<BOOK, 4u, R>(rot, packed, out, K, N, 4u, col_tile, row_base, t, parts, tg);
    return;
  case 6u:
    product16_impl<BOOK, 6u, R>(rot, packed, out, K, N, 6u, col_tile, row_base, t, parts, tg);
    return;
  case 8u:
    product16_impl<BOOK, 8u, R>(rot, packed, out, K, N, 8u, col_tile, row_base, t, parts, tg);
    return;
  case 12u:
    product16_impl<BOOK, 12u, R>(rot, packed, out, K, N, 12u, col_tile, row_base, t, parts, tg);
    return;
  case 16u:
    product16_impl<BOOK, 16u, R>(rot, packed, out, K, N, 16u, col_tile, row_base, t, parts, tg);
    return;
  default:
    product16_impl<BOOK, 0u, R>(rot, packed, out, K, N, bits2, col_tile, row_base, t, parts, tg);
    return;
  }
}

template <uint R>
inline void product16_dispatch(device const float *rot, device const uint *packed, device float *out,
                               uint K, uint N, uint bits2, uint book, uint col_tile, uint row_base,
                               uint t, threadgroup float2 (*parts)[4][8],
                               threadgroup uint (*tg)[64]) {
  if (book == 2u)
    product16_bits<2u, R>(rot, packed, out, K, N, bits2, col_tile, row_base, t, parts, tg);
  else if (book == 1u)
    product16_bits<1u, R>(rot, packed, out, K, N, bits2, col_tile, row_base, t, parts, tg);
  else
    product16_bits<0u, R>(rot, packed, out, K, N, bits2, col_tile, row_base, t, parts, tg);
}

kernel void exl3_product(device const float *rot, device const uint *packed, device float *out,
                         PARAM, GRID, TID) {
  threadgroup float2 parts[1][4][8];
  threadgroup uint tg[4][64];
  product16_dispatch<1u>(rot, packed, out, p[0], p[1], p[2], p[3], g.x, g.y, t, parts, tg);
}

template <uint R>
kernel void exl3_product_rows(device const float *rot, device const uint *packed, device float *out,
                              PARAM, GRID, TID) {
  threadgroup float2 parts[R][4][8];
  threadgroup uint tg[4][64];
  product16_dispatch<R>(rot, packed, out, p[0], p[1], p[2], p[3], g.x, g.y * R, t, parts, tg);
}

#define EXL3_ROWS(R)                                                                               \
  template [[host_name("exl3_product_r" #R)]] kernel void exl3_product_rows<R>(                    \
      device const float *, device const uint *, device float *, constant uint *, uint3, uint);
EXL3_ROWS(2) EXL3_ROWS(3) EXL3_ROWS(4) EXL3_ROWS(5) EXL3_ROWS(6) EXL3_ROWS(7) EXL3_ROWS(8)
#undef EXL3_ROWS

// ---- NAX / portable / MMA 64x64 tiled prefill for EXL3 ----------------------
// Four SIMD groups decode four 16x16 EXL3 tiles in parallel into double-buffered
// half[2][64][20] threadgroup storage, then each SIMD group computes 16 rows x 64
// outputs with two 16x32x16 <bfloat, half, float> matrix ops.
constant uint EXL3_W_STRIDE = 20u;

template <uint BOOK, uint BITS2>
inline void stage_tile_half(device const uint *tile, uint bits2, uint lane,
                            threadgroup uint *tg, threadgroup half *dst) {
  half2 w[4];
  decode_tile_lane<BOOK, BITS2>(tile, bits2, lane, tg, w);
  uint n0 = lane >> 2, n1 = n0 + 8u, k0 = 2u * (lane & 3u);
  dst[n0 * EXL3_W_STRIDE + k0] = w[0].x;
  dst[n0 * EXL3_W_STRIDE + k0 + 1u] = w[1].x;
  dst[n0 * EXL3_W_STRIDE + k0 + 8u] = w[2].x;
  dst[n0 * EXL3_W_STRIDE + k0 + 9u] = w[3].x;
  dst[n1 * EXL3_W_STRIDE + k0] = w[0].y;
  dst[n1 * EXL3_W_STRIDE + k0 + 1u] = w[1].y;
  dst[n1 * EXL3_W_STRIDE + k0 + 8u] = w[2].y;
  dst[n1 * EXL3_W_STRIDE + k0 + 9u] = w[3].y;
}

template <uint BOOK>
inline void stage_tile_book(device const uint *tile, uint bits2, uint lane,
                            threadgroup uint *tg, threadgroup half *dst) {
  switch (bits2) {
  case 4u:
    stage_tile_half<BOOK, 4u>(tile, 4u, lane, tg, dst);
    return;
  case 6u:
    stage_tile_half<BOOK, 6u>(tile, 6u, lane, tg, dst);
    return;
  case 8u:
    stage_tile_half<BOOK, 8u>(tile, 8u, lane, tg, dst);
    return;
  case 12u:
    stage_tile_half<BOOK, 12u>(tile, 12u, lane, tg, dst);
    return;
  case 16u:
    stage_tile_half<BOOK, 16u>(tile, 16u, lane, tg, dst);
    return;
  default:
    stage_tile_half<BOOK, 0u>(tile, bits2, lane, tg, dst);
    return;
  }
}

inline void stage_tile_dispatch(device const uint *tile, uint bits2, uint book, uint lane,
                                threadgroup uint *tg, threadgroup half *dst) {
  if (book == 2u)
    stage_tile_book<2u>(tile, bits2, lane, tg, dst);
  else if (book == 1u)
    stage_tile_book<1u>(tile, bits2, lane, tg, dst);
  else
    stage_tile_book<0u>(tile, bits2, lane, tg, dst);
}

inline void exl3_nax_64x64(device const float *rot, device const uint *packed, device float *out,
                           uint K, uint N, uint bits2, uint book, uint col0, uint row_base,
                           uint limit, uint sg, uint lane,
                           threadgroup half (*W)[64u * EXL3_W_STRIDE],
                           threadgroup uint (*tg)[64]) {
  uint words = 4u * bits2;
  uint n_tiles = N >> 4;
  uint col_tile = (col0 >> 4) + sg;
  uint k_tiles = K >> 4;
#ifdef QD_MMA_TILES
  // Direct 8x8 FP32 MMA for M1-M4: each SIMD group takes 16 channels across
  // nblocks = ceil(limit / 8) 8-row blocks, staying 100% active on short runs
  // and keeping full FP32 Hadamard precision without F16 scaling.
  uint2 at = exl3_block_coord(lane);
  uint nblocks = (limit + 7u) >> 3;
  simdgroup_float8x8 acc[8][2];
  ulong xrow[8];
#pragma clang loop unroll(full)
  for (uint b = 0; b < 8u; ++b) {
    acc[b][0] = acc[b][1] = simdgroup_float8x8(0.0f);
    xrow[b] = ulong(row_base + min(b * 8u + at.y, limit - 1u)) * K + at.x;
  }

  stage_tile_dispatch(packed + ulong(col_tile) * words, bits2, book, lane, tg[sg],
                      W[0] + sg * 16u * EXL3_W_STRIDE);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint kt = 0; kt < k_tiles; ++kt) {
    uint cur = kt & 1u, nxt = cur ^ 1u;
    if (kt + 1u < k_tiles) {
      device const uint *next_tile = packed + (ulong(kt + 1u) * n_tiles + col_tile) * words;
      stage_tile_dispatch(next_tile, bits2, book, lane, tg[sg],
                          W[nxt] + sg * 16u * EXL3_W_STRIDE);
    }
    threadgroup const half *tile =
        W[cur] + (sg * 16u + at.x) * EXL3_W_STRIDE + at.y;
#pragma clang loop unroll(full)
    for (uint s = 0; s < 2u; ++s) {
      uint ks = s * 8u;
      threadgroup const half *p0 = tile + ks;
      threadgroup const half *p1 = p0 + 8u * EXL3_W_STRIDE;
      simdgroup_float8x8 w0, w1;
      w0.thread_elements()[0] = float(p0[0]);
      w0.thread_elements()[1] = float(p0[EXL3_W_STRIDE]);
      w1.thread_elements()[0] = float(p1[0]);
      w1.thread_elements()[1] = float(p1[EXL3_W_STRIDE]);
#define EXL3_STEP_B(B_IDX)                                                     \
  if ((B_IDX) < nblocks) {                                                     \
    simdgroup_float8x8 a;                                                      \
    device const float *xp = rot + xrow[B_IDX] + kt * 16u + ks;                \
    a.thread_elements()[0] = xp[0];                                            \
    a.thread_elements()[1] = xp[1];                                            \
    simdgroup_barrier(mem_flags::mem_none);                                    \
    simdgroup_multiply_accumulate(acc[B_IDX][0], a, w0, acc[B_IDX][0]);        \
    simdgroup_multiply_accumulate(acc[B_IDX][1], a, w1, acc[B_IDX][1]);        \
  }
      EXL3_STEP_B(0u) EXL3_STEP_B(1u) EXL3_STEP_B(2u) EXL3_STEP_B(3u)
      EXL3_STEP_B(4u) EXL3_STEP_B(5u) EXL3_STEP_B(6u) EXL3_STEP_B(7u)
#undef EXL3_STEP_B
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint c0 = col0 + sg * 16u + at.x;
#pragma clang loop unroll(full)
  for (uint b = 0; b < 8u; ++b) {
    if (b >= nblocks)
      break;
    uint r = b * 8u + at.y;
    if (r >= limit)
      continue;
    ulong base = ulong(row_base + r) * N + c0;
    out[base] = acc[b][0].thread_elements()[0];
    out[base + 1u] = acc[b][0].thread_elements()[1];
    out[base + 8u] = acc[b][1].thread_elements()[0];
    out[base + 9u] = acc[b][1].thread_elements()[1];
  }
#else
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) op;
  auto left = op.get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = mpp_accumulator(op, left, right);
  auto acc1 = mpp_accumulator(op, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }

  uint2 at = kv_patch(lane);
  uint row0 = sg * 16u;
  bool active = row0 < limit;
  uint r0 = active ? row_base + min(row0 + at.y, limit - 1u) : 0u;
  uint r1 = active ? row_base + min(row0 + at.y + 8u, limit - 1u) : 0u;

  // Prime buffer 0 with kt = 0.
  stage_tile_dispatch(packed + ulong(col_tile) * words, bits2, book, lane, tg[sg],
                      W[0] + sg * 16u * EXL3_W_STRIDE);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint kt = 0; kt < k_tiles; ++kt) {
    uint cur = kt & 1u, nxt = cur ^ 1u;
    if (kt + 1u < k_tiles) {
      device const uint *next_tile = packed + (ulong(kt + 1u) * n_tiles + col_tile) * words;
      stage_tile_dispatch(next_tile, bits2, book, lane, tg[sg],
                          W[nxt] + sg * 16u * EXL3_W_STRIDE);
    }
    if (active) {
      // Scale Hadamard-inflated rot by 2^-4 so |rot| up to 1,048,064 stays in
      // F16 normal range with 10-bit mantissa precision (case 5 NAX tile).
      half4 a0 = half4(*(device const float4 *)(rot + ulong(r0) * K + kt * 16u + at.x) * 0.0625f);
      half4 a1 = half4(*(device const float4 *)(rot + ulong(r1) * K + kt * 16u + at.x) * 0.0625f);
      left[0] = a0.x; left[1] = a0.y; left[2] = a0.z; left[3] = a0.w;
      left[4] = a1.x; left[5] = a1.y; left[6] = a1.z; left[7] = a1.w;

      threadgroup const half *base = W[cur] + at.x;
#pragma clang loop unroll(full)
      for (uint blk = 0; blk < 2u; ++blk) {
        uint c0 = blk * 32u;
        half4 w0 = *(threadgroup const half4 *)(base + (c0 + at.y) * EXL3_W_STRIDE);
        half4 w1 = *(threadgroup const half4 *)(base + (c0 + at.y + 8u) * EXL3_W_STRIDE);
        half4 w2 = *(threadgroup const half4 *)(base + (c0 + at.y + 16u) * EXL3_W_STRIDE);
        half4 w3 = *(threadgroup const half4 *)(base + (c0 + at.y + 24u) * EXL3_W_STRIDE);
        right[0] = w0.x;  right[1] = w0.y;  right[2] = w0.z;  right[3] = w0.w;
        right[4] = w1.x;  right[5] = w1.y;  right[6] = w1.z;  right[7] = w1.w;
        right[8] = w2.x;  right[9] = w2.y;  right[10] = w2.z; right[11] = w2.w;
        right[12] = w3.x; right[13] = w3.y; right[14] = w3.z; right[15] = w3.w;
        if (blk == 0u)
          op.run(left, right, acc0);
        else
          op.run(left, right, acc1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!active)
    return;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i) {
    uint r = row0 + at.y + ((i >> 2) & 1u) * 8u;
    if (r >= limit)
      continue;
    uint c = col0 + (i >> 3) * 16u + at.x + (i & 3u);
    ulong off = ulong(row_base + r) * N + c;
    out[off] = acc0[i] * 16.0f;
    out[off + 32u] = acc1[i] * 16.0f;
  }
#endif
}

// p: K, N (padded % 64 == 0), bits2, book, rows.
// Grid: (N / 64, (rows + 63) / 64, 1), width 128.
kernel void exl3_product_nax(device const float *rot, device const uint *packed, device float *out,
                             PARAM, GRID, uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half W[2][64u * EXL3_W_STRIDE];
  threadgroup uint tg[4][64];
  uint rows = p[4], row_base = g.y * 64u;
  if (row_base >= rows)
    return;
  exl3_nax_64x64(rot, packed, out, p[0], p[1], p[2], p[3], g.x * 64u, row_base,
                 min(64u, rows - row_base), sg, lane, W, tg);
}

// ---- Routed EXL3 experts ----------------------------------------------------
// The Qwen adapters route eight experts per token. The gate and up projections share
// the token input, while down projects one distinct activation per selection.
kernel void exl3_expert_input(device const bfloat *x, device const half *su, device const uint *ids,
                              device float *rot, PARAM, GRID, TID) {
  threadgroup float block[128];
  uint K = p[0], col = g.x * 128 + t, row = p[1] ? g.y / 8 : g.y;
  float a = float(x[ulong(row) * K + col]) * float(su[ids[g.y] * K + col]);
  rot[ulong(g.y) * K + col] = hadamard128(a, t, block);
}

kernel void exl3_expert_product(device const float *rot, device const uint *packed,
                                device const uint *ids, device const uint *offsets,
                                device float *out, PARAM, GRID, TID) {
  threadgroup float2 parts[1][4][8];
  threadgroup uint tg[4][64];
  device const uint *entry = offsets + ids[g.y] * 3u;
  product16_dispatch<1u>(rot, packed + entry[0], out, p[0], p[1], entry[1], entry[2], g.x, g.y, t,
                         parts, tg);
}

kernel void exl3_expert_output(device const float *product, device const half *sv,
                               device const uint *ids, device bfloat *y, PARAM, GRID, TID) {
  threadgroup float block[128];
  uint N = p[0], col = g.x * 128 + t;
  ulong i = ulong(g.y) * N + col;
  float dot = hadamard128(product[i], t, block);
  y[i] = bfloat(dot * (1.0f / 128.0f) * float(sv[ids[g.y] * N + col]));
}

// Grouped expert prefill using expert_plan runs (16..64 rows of one expert).
// p: K, expand. Grid: (K / 128, runs, 1), width 128.
kernel void exl3_expert_input_grouped(device const bfloat *x, device const half *su,
                                      device const uint *owner, device const uint *runs,
                                      device const uint *source, device float *rot,
                                      PARAM, GRID, TID) {
  if (g.y >= runs[0])
    return;
  threadgroup float block[128];
  uint K = p[0], expand = p[1], col = g.x * 128u + t;
  uint run = runs[1u + g.y];
  uint first = (run & 0xffffffu) * 16u;
  uint limit = ((run >> 24) & 0xfu) * 16u;
  uint trim8 = (run >> 28) & 0x3u;
  uint real_limit = limit > trim8 * 8u ? limit - trim8 * 8u : 8u;
  uint expert = owner[run & 0xffffffu];
  float scale = float(su[ulong(expert) * K + col]);
  for (uint r = 0; r < real_limit; ++r) {
    uint dst = first + r;
    uint src = expand ? source[dst] : dst;
    rot[ulong(dst) * K + col] = hadamard128(float(x[ulong(src) * K + col]) * scale, t, block);
    if (r + 1u < real_limit)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// p: K, N. Grid: (N / 64, runs, 1), width 128.
kernel void exl3_expert_product_grouped(device const float *rot, device const uint *packed,
                                        device const uint *owner, device const uint *runs,
                                        device const uint *offsets, device float *out,
                                        PARAM, GRID, uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
  if (g.y >= runs[0])
    return;
  threadgroup half W[2][64u * EXL3_W_STRIDE];
  threadgroup uint tg[4][64];
  uint run = runs[1u + g.y];
  uint first_tile = run & 0xffffffu, limit = ((run >> 24) & 0xfu) * 16u;
  uint trim8 = (run >> 28) & 0x3u;
  uint real_limit = limit > trim8 * 8u ? limit - trim8 * 8u : 8u;
  uint expert = owner[first_tile];
  device const uint *entry = offsets + expert * 3u;
  exl3_nax_64x64(rot, packed + entry[0], out, p[0], p[1], entry[1], entry[2], g.x * 64u,
                 first_tile * 16u, real_limit, sg, lane, W, tg);
}

// p: N. Grid: (N / 128, runs, 1), width 128.
kernel void exl3_expert_output_grouped(device const float *product, device const half *sv,
                                       device const uint *owner, device const uint *runs,
                                       device bfloat *y, PARAM, GRID, TID) {
  if (g.y >= runs[0])
    return;
  threadgroup float block[128];
  uint N = p[0], col = g.x * 128u + t;
  uint run = runs[1u + g.y];
  uint first = (run & 0xffffffu) * 16u, limit = ((run >> 24) & 0xfu) * 16u;
  uint trim8 = (run >> 28) & 0x3u;
  uint real_limit = limit > trim8 * 8u ? limit - trim8 * 8u : 8u;
  uint expert = owner[run & 0xffffffu];
  float scale = (1.0f / 128.0f) * float(sv[ulong(expert) * N + col]);
  for (uint r = 0; r < real_limit; ++r) {
    ulong i = ulong(first + r) * N + col;
    y[i] = bfloat(hadamard128(product[i], t, block) * scale);
    if (r + 1u < real_limit)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Combine expert-grouped down outputs into out[row, H] in FP32 (matching ink_moe_combine_slots).
// p: H (%4==0), top_k, rows. Grid: ((rows * (H / 4) + 255) / 256, 1, 1), width 256.
kernel void exl3_expert_combine_grouped(device const bfloat *slot_out, device const uint *pos,
                                        device const float *weights, device bfloat *out,
                                        PARAM, uint i [[thread_position_in_grid]]) {
  uint H4 = p[0] >> 2, top_k = p[1], rows = p[2];
  uint total = rows * H4;
  if (i >= total)
    return;
  uint row = i / H4;
  uint c4 = i - row * H4;
  device const bfloat4 *s4 = (device const bfloat4 *)slot_out;
  float4 sum = float4(0.0f);
  for (uint k = 0; k < top_k; ++k) {
    uint slot = row * top_k + k;
    sum = fma(float4(s4[ulong(pos[slot]) * H4 + c4]), float4(weights[slot]), sum);
  }
  ((device bfloat4 *)out)[i] = bfloat4(sum);
}

// Combine expert-grouped down outputs for Qwen4 (matches tq_combine for >8 rows).
// p: rows. Grid: ((rows * 2048 + 255) / 256, 1, 1), width 256.
kernel void exl3_q4_combine_grouped(device const bfloat *experts, device const uint *pos,
                                    device const bfloat *prob, device const bfloat *shared,
                                    device const bfloat *gate, device bfloat *out,
                                    PARAM, uint i [[thread_position_in_grid]]) {
  if (i >= p[0] * 2048u)
    return;
  uint row = i / 2048u, col = i % 2048u;
  float sum = 0.0f;
  for (uint j = 0; j < 8u; ++j) {
    uint slot = row * 8u + j;
    sum += float(experts[ulong(pos[slot]) * 2048u + col]) * float(prob[slot]);
  }
  bfloat residual = bfloat(float(shared[i]) * float(gate_probability(gate[row])));
  out[i] = bfloat(float(bfloat(sum)) + float(residual));
}

// ---- Embedding rings and FP16 matrices --------------------------------------
// Embedding rings use LSB-first symbols, unlike the matrix tiles. The
// current symbol occupies the low bits. Older symbols wrap around the row.
inline float ring_value(device const ushort *ring, uint bits, uint dim, uint t) {
  uint words = dim * bits / 16, state = 0;
  for (uint shift = 0, j = t; shift < 16; shift += bits, j = (j - 1) & (dim - 1)) {
    uint pos = j * bits, i = pos >> 4;
    uint window = uint(ring[1 + i]) | (uint(ring[i + 1 == words ? 1 : i + 2]) << 16);
    state |= ((window >> (pos & 15)) & ((1u << bits) - 1)) << shift;
  }
  return float(value16_book<2u>(state & 65535u)) * float(as_type<half>(ring[0]));
}

kernel void exl3_ple(device const ushort *packed, device const half *bias, device bfloat *y,
                     PARAM, GRID, TID) {
  uint bits = p[0];
  float a = ring_value(packed + g.x * (1 + 8 * bits), bits, 128, t);
  y[g.x * 128 + t] = bfloat(a + float(bias[(g.x % 16) * 128 + t]));
}

kernel void exl3_embed_tokens(device const uint *ids, device const ushort *packed,
                              device const half *signs, device bfloat *y, PARAM, GRID, TID) {
  if (ids[g.y] == 0xffffffffu)
    return;
  threadgroup float blocks[2][128];
  threadgroup float joined[256];
  uint H = p[0], bits = p[1], copies = p[2], col = g.x * 256 + t;
  ulong group = ulong(ids[g.y]) * (H / 256) + g.x;
  float a = ring_value(packed + group * (1 + 16 * bits), bits, 256, t);
  joined[t] = hadamard128(a, t & 127, blocks[t / 128]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float b = joined[t & 127], c = joined[128 + (t & 127)];
  bfloat v = bfloat((t < 128 ? b + c : b - c) * (1.0f / 16.0f) * float(signs[col]));
  for (uint i = 0; i < copies; ++i)
    y[(ulong(g.y) * copies + i) * H + col] = v;
}

// EXL3 exports can keep the embedding, tied head and some projections
// in FP16. Read them in place, keeping the shared decoder's BF16 activations.
kernel void decoder_f16_embed(device const uint *ids, device const half *w, device bfloat *y,
                              PARAM, GRID, TID) {
  uint col = g.x * 128 + t;
  if (col < p[0] && ids[g.y] != 0xffffffffu)
    y[ulong(g.y) * p[0] + col] = bfloat(float(w[ulong(ids[g.y]) * p[0] + col]));
}

kernel void decoder_f16_linear(device const bfloat *x, device const half *w, device bfloat *y,
                               PARAM, GRID, uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  uint K = p[0], N = p[1], col = g.x * 4u + sg;
  if (col >= N)
    return;
  device const bfloat *xr = x + ulong(g.y) * K;
  device const half *wr = w + ulong(col) * K;
  float sum = 0.0f;
  uint k4 = K & ~3u;
  for (uint k = lane * 4u; k < k4; k += 128u) {
    float4 a = float4(*(device const bfloat4 *)(xr + k));
    float4 b = float4(*(device const half4 *)(wr + k));
    sum = fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, sum))));
  }
  for (uint k = k4 + lane; k < K; k += 32u)
    sum = fma(float(xr[k]), float(wr[k]), sum);
  sum = simd_sum(sum);
  if (!lane)
    y[ulong(g.y) * N + col] = bfloat(sum);
}

// 64x64 NAX / portable / MMA tile for FP16 weights with BF16 inputs.
// p: K (% 16 == 0), N, rows. Grid: ((N + 63) / 64, (rows + 63) / 64, 1), width 128.
kernel void decoder_f16_linear_nax(device const bfloat *x, device const half *w, device bfloat *y,
                                   PARAM, GRID, uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], rows = p[2];
  uint row_base = g.y * 64u, col0 = g.x * 64u;
#ifdef QD_MMA_TILES
  if (row_base >= rows)
    return;
  uint2 at = exl3_block_coord(lane);
  uint c0 = col0 + sg * 16u + at.y;
  uint c1 = c0 + 8u;
  device const half *w0 = w + ulong(min(c0, N - 1u)) * K + at.x * 2u;
  device const half *w1 = w + ulong(min(c1, N - 1u)) * K + at.x * 2u;
  uint total_blocks = (min(64u, rows - row_base) + 7u) >> 3;
  for (uint done = 0u; done < total_blocks; done += 4u) {
    uint nb = min(4u, total_blocks - done);
    simdgroup_float8x8 sum0[4], sum1[4];
    ulong x0[4], x1[4];
#pragma clang loop unroll(full)
    for (uint r = 0; r < 4u; ++r) {
      sum0[r] = sum1[r] = simdgroup_float8x8(0.0f);
      uint rbase = row_base + (done + r) * 8u;
      x0[r] = ulong(min(rbase + at.x, rows - 1u)) * K + at.y * 2u;
      x1[r] = ulong(min(rbase + at.x + 1u, rows - 1u)) * K + at.y * 2u;
    }
    for (uint k = 0; k < K; k += 16u) {
      half4 hv0 = *(device const half4 *)(w0 + k);
      half4 hv1 = *(device const half4 *)(w1 + k);
      simdgroup_float8x8 wm0[2], wm1[2];
#pragma clang loop unroll(full)
      for (uint j = 0; j < 2u; ++j) {
        wm0[j].thread_elements()[0] = float(hv0[j]);
        wm0[j].thread_elements()[1] = float(hv0[2u + j]);
        wm1[j].thread_elements()[0] = float(hv1[j]);
        wm1[j].thread_elements()[1] = float(hv1[2u + j]);
      }
#define F16_STEP_R(R_IDX)                                                      \
  if ((R_IDX) < nb) {                                                          \
    device const bfloat *xp0 = x + x0[R_IDX] + k;                              \
    device const bfloat *xp1 = x + x1[R_IDX] + k;                              \
    _Pragma("clang loop unroll(full)")                                         \
    for (uint j = 0; j < 2u; ++j) {                                            \
      simdgroup_float8x8 right;                                                \
      right.thread_elements()[0] = float(xp0[j]);                              \
      right.thread_elements()[1] = float(xp1[j]);                              \
      simdgroup_barrier(mem_flags::mem_none);                                  \
      simdgroup_multiply_accumulate(sum0[R_IDX], wm0[j], right, sum0[R_IDX]);  \
      simdgroup_multiply_accumulate(sum1[R_IDX], wm1[j], right, sum1[R_IDX]);  \
    }                                                                          \
  }
      F16_STEP_R(0u) F16_STEP_R(1u) F16_STEP_R(2u) F16_STEP_R(3u)
#undef F16_STEP_R
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < 4u; ++r) {
      if (r >= nb)
        break;
      uint r0 = row_base + (done + r) * 8u + at.x;
      uint r1 = r0 + 1u;
      if (r0 < rows) {
        if (c0 < N) y[ulong(r0) * N + c0] = B(sum0[r].thread_elements()[0]);
        if (c1 < N) y[ulong(r0) * N + c1] = B(sum1[r].thread_elements()[0]);
      }
      if (r1 < rows) {
        if (c0 < N) y[ulong(r1) * N + c0] = B(sum0[r].thread_elements()[1]);
        if (c1 < N) y[ulong(r1) * N + c1] = B(sum1[r].thread_elements()[1]);
      }
    }
  }
#else
  uint row0 = row_base + sg * 16u;
  if (row0 >= rows)
    return;
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) op;
  auto left = op.get_left_input_cooperative_tensor<B, half, float>();
  auto right = op.get_right_input_cooperative_tensor<B, half, float>();
  auto acc0 = mpp_accumulator(op, left, right);
  auto acc1 = mpp_accumulator(op, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }
  uint2 at = kv_patch(lane);
  uint r0 = min(row0 + at.y, rows - 1u);
  uint r1 = min(row0 + at.y + 8u, rows - 1u);
  for (uint k = 0; k < K; k += 16u) {
    B8 a = kv_load_dev(x + ulong(r0) * K + k + at.x, x + ulong(r1) * K + k + at.x);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
      left[i] = a[i];
#pragma clang loop unroll(full)
    for (uint blk = 0; blk < 2u; ++blk) {
      uint c0 = col0 + blk * 32u;
      half4 w0 = *(device const half4 *)(w + ulong(min(c0 + at.y, N - 1u)) * K + k + at.x);
      half4 w1 = *(device const half4 *)(w + ulong(min(c0 + at.y + 8u, N - 1u)) * K + k + at.x);
      half4 w2 = *(device const half4 *)(w + ulong(min(c0 + at.y + 16u, N - 1u)) * K + k + at.x);
      half4 w3 = *(device const half4 *)(w + ulong(min(c0 + at.y + 24u, N - 1u)) * K + k + at.x);
      right[0] = w0.x;  right[1] = w0.y;  right[2] = w0.z;  right[3] = w0.w;
      right[4] = w1.x;  right[5] = w1.y;  right[6] = w1.z;  right[7] = w1.w;
      right[8] = w2.x;  right[9] = w2.y;  right[10] = w2.z; right[11] = w2.w;
      right[12] = w3.x; right[13] = w3.y; right[14] = w3.z; right[15] = w3.w;
      if (blk == 0u)
        op.run(left, right, acc0);
      else
        op.run(left, right, acc1);
    }
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i) {
    uint r = row0 + at.y + ((i >> 2) & 1u) * 8u;
    if (r >= rows)
      continue;
    uint c = col0 + (i >> 3) * 16u + at.x + (i & 3u);
    if (c < N)
      y[ulong(r) * N + c] = B(acc0[i]);
    if (c + 32u < N)
      y[ulong(r) * N + c + 32u] = B(acc1[i]);
  }
#endif
}
