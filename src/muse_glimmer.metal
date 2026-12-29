// Muse Glimmer 1.5 text-tower kernels (fractional_q4 packed INT4, group 256,
// FP16 scale & fractional offset; BF16 activations, FP32 reductions).
//
// Weight format (meta-models/Muse-Glimmer-1.5-30B-INT4/packed_quant_config.json):
//   codes:   uint8[N, K/2] (low_nibble_even_col; identical byte order to LE u32)
//   scales:  half[N, K/256]
//   offsets: half[N, K/256] (fractional zero-point)
//   dequant: (float(q) + float(offset)) * float(scale)
//
// Packed tensors are guaranteed 8-byte aligned (verified by mg15_check_tensors),
// so uint / uint2 loads are safe across all shards (including shard 3 where
// 119 packed tensors start at offset % 16 == 8).
//
// MLX affine checkpoints use the shared projections and embedding
// (affine_format.h). Everything after a projection is the same.
#include "kv_tiles.h"
#include "mpp_accumulator.h"
using namespace metal;
using namespace mpp::tensor_ops;
#ifdef QD_MMA_TILES
#include "head_blocks.h"
#endif

#define MG_P constant uint *p [[buffer(15)]]
#define MG_GROUP uint3 g [[threadgroup_position_in_grid]]
#define MG_TID uint tid [[thread_index_in_threadgroup]]
#define MG_SG uint sg [[simdgroup_index_in_threadgroup]]
#define MG_LANE uint lane [[thread_index_in_simdgroup]]

static inline float mg_sigmoid(float x) {
  return x >= 0.0f ? 1.0f / (1.0f + exp(-x)) : exp(x) / (1.0f + exp(x));
}

static inline float mg_tg_sum(float v, threadgroup float *sm, uint sg,
                              uint lane, uint groups) {
  v = simd_sum(v);
  if (!lane)
    sm[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (uint s = 0; s < groups; ++s)
    t += sm[s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// ---- Embedding gather + weightless RMSNorm ---------------------------------
// p: H, rows, eps_bits (0 skips norm). Grid (1, rows, 1), width 256.
kernel void mg15_q4_embed(device const uint *ids, device const uchar *codes,
                          device const half *scales,
                          device const half *offsets, device B *out, MG_P,
                          MG_GROUP, MG_TID, MG_SG, MG_LANE) {
  uint H = p[0];
  uint row = g.y;
  uint tok = ids[row];
  uint groups = H >> 8;
  ulong code_row = ulong(tok) * (H >> 1);
  ulong meta_row = ulong(tok) * groups;
  ulong out_row = ulong(row) * H;
  float eps = as_type<float>(p[2]);
  float sq = 0.0f;
  for (uint c = tid; c < H; c += 256u) {
    uint byte = codes[code_row + (c >> 1)];
    uint q = (c & 1u) ? (byte >> 4) : (byte & 0xfu);
    uint grp = c >> 8;
    float s = float(scales[meta_row + grp]);
    float o = float(offsets[meta_row + grp]);
    float v = float(B((float(q) + o) * s));
    out[out_row + c] = B(v);
    sq = fma(v, v, sq);
  }
  if (!p[2])
    return;
  threadgroup float sm[8];
  float inv = rsqrt(mg_tg_sum(sq, sm, sg, lane, 8u) / float(H) + eps);
  for (uint c = tid; c < H; c += 256u) {
    float v = float(out[out_row + c]);
    out[out_row + c] = B(v * inv);
  }
}

// ---- Fractional-Q4 GEMV (M = 1, 8 output channels per threadgroup) ---------
// p: K, N, M(=1). Grid (ceil(N/8), 1, 1), width 256 (8 simdgroups).
// Each lane loads 8 codes (uint, 4 B) per 256-value group, or 16 codes (uint2,
// 8 B) across two 256-value groups when K % 512 == 0.
kernel void mg15_q4_matvec_m1(device const B *x, device const uint *codes,
                              device const half *scales,
                              device const half *offsets, device B *y, MG_P,
                              MG_GROUP, MG_SG, MG_LANE) {
  uint K = p[0], N = p[1];
  uint n = g.x * 8u + sg;
  if (n >= N)
    return;
  uint groups = K >> 8;
  device const uint *wrow = codes + ulong(n) * (K >> 3);
  device const half *srow = scales + ulong(n) * groups;
  device const half *orow = offsets + ulong(n) * groups;
  float acc = 0.0f;
  if ((K & 511u) == 0u) {
    for (uint g0 = 0; g0 < K; g0 += 512u) {
      uint grp = (g0 >> 8) + (lane >> 4);
      uint elem = g0 + lane * 16u;
      uint2 w = *(device const uint2 *)(wrow + (elem >> 3));
      float s = float(srow[grp]);
      float o = float(orow[grp]);
      B4 x0 = *(device const B4 *)(x + elem);
      B4 x1 = *(device const B4 *)(x + elem + 4u);
      B4 x2 = *(device const B4 *)(x + elem + 8u);
      B4 x3 = *(device const B4 *)(x + elem + 12u);
      float xsum = 0.0f, qx = 0.0f;
      uint a = w.x, b = w.y;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {
        float vx = float(x0[i]);
        xsum += vx;
        qx = fma(float(a & 0xfu), vx, qx);
        a >>= 4;
      }
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {
        float vx = float(x1[i]);
        xsum += vx;
        qx = fma(float(a & 0xfu), vx, qx);
        a >>= 4;
      }
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {
        float vx = float(x2[i]);
        xsum += vx;
        qx = fma(float(b & 0xfu), vx, qx);
        b >>= 4;
      }
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {
        float vx = float(x3[i]);
        xsum += vx;
        qx = fma(float(b & 0xfu), vx, qx);
        b >>= 4;
      }
      acc = fma(fma(o, xsum, qx), s, acc);
    }
  } else {
    for (uint g0 = 0; g0 < K; g0 += 256u) {
      uint grp = g0 >> 8;
      uint elem = g0 + lane * 8u;
      uint w = wrow[elem >> 3];
      float s = float(srow[grp]);
      float o = float(orow[grp]);
      B4 x0 = *(device const B4 *)(x + elem);
      B4 x1 = *(device const B4 *)(x + elem + 4u);
      float xsum = 0.0f, qx = 0.0f;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {
        float vx = float(x0[i]);
        xsum += vx;
        qx = fma(float(w & 0xfu), vx, qx);
        w >>= 4;
      }
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {
        float vx = float(x1[i]);
        xsum += vx;
        qx = fma(float(w & 0xfu), vx, qx);
        w >>= 4;
      }
      acc = fma(fma(o, xsum, qx), s, acc);
    }
  }
  acc = simd_sum(acc);
  if (!lane)
    y[n] = B(acc);
}

// ---- Fractional-Q4 batched GEMV (2 <= M <= 15, reads weights once) --------
// p: K, N, M. Grid (ceil(N/4), 1, 1) (note graph sets gy=M; we skip gy>0 or
// use grid (ceil(N/4), M, 1) — here we read gy for row-chunking safety!).
// Actually use g.y directly as row so each threadgroup handles 1 row? No,
// reading weights once for M <= 15 is 2-15x faster; check g.y == 0!
kernel void mg15_q4_matvec(device const B *x, device const uint *codes,
                           device const half *scales,
                           device const half *offsets, device B *y, MG_P,
                           MG_GROUP, MG_SG, MG_LANE) {
  uint K = p[0], N = p[1], M = p[2];
  uint n = g.x * 4u + sg;
  if (n >= N)
    return;
  uint groups = K >> 8;
  device const uint *wrow = codes + ulong(n) * (K >> 3);
  device const half *srow = scales + ulong(n) * groups;
  device const half *orow = offsets + ulong(n) * groups;
  float acc[15] = {};
  for (uint g0 = 0; g0 < K; g0 += 256u) {
    uint grp = g0 >> 8;
    uint elem = g0 + lane * 8u;
    uint w = wrow[elem >> 3];
    float s = float(srow[grp]);
    float o = float(orow[grp]);
    float wv[8];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
      wv[i] = (float(w & 0xfu) + o) * s;
      w >>= 4;
    }
    for (uint r = 0; r < M; ++r) {
      device const B *xr = x + ulong(r) * K + elem;
      B4 x0 = *(device const B4 *)xr;
      B4 x1 = *(device const B4 *)(xr + 4u);
      float dot = 0.0f;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {
        dot = fma(wv[i], float(x0[i]), dot);
        dot = fma(wv[4u + i], float(x1[i]), dot);
      }
      acc[r] += dot;
    }
  }
  for (uint r = 0; r < M; ++r) {
    float v = simd_sum(acc[r]);
    if (!lane)
      y[ulong(r) * N + n] = B(v);
  }
}

#ifdef QD_MMA_TILES
// ---- Fractional-Q4 projections in 8x8 blocks, for GPUs without matrix units
struct FractionalQ4 {
  device const uint *codes;
  device const half *scales;
  device const half *offsets;
  // (code + offset) * scale. FP32 holds the product of two halves exactly.
  Slice<4> slice(uint index, uint) const {
    device const uint *word = codes + (index >> 3);
    float scale = float(scales[index >> 8]);
    return {{word[0], word[1]}, scale, float(offsets[index >> 8]) * scale};
  }
};

// Output channels col to col + 15. N may end among them. A shortlist names the
// first weight row of every four channels.
template <uint BLOCKS>
inline void mg_linear_blocks(device const B *x, FractionalQ4 w, device B *out,
                             device const uint *shortlist, constant uint *p,
                             uint row, uint col, uint lane) {
  uint k = p[0], n = p[1], m = p[2];
  uint2 at = block_coord(lane), to = col + at.y + uint2(0u, 8u);
  uint2 from = min(to, n - 1u);
  if (shortlist)
    from = uint2(shortlist[from.x >> 2], shortlist[from.y >> 2]) + (from & 3u);
  simdgroup_float8x8 sums[2][BLOCKS];
  accumulate_blocks(x, FirstRows{m}, row, w, from.x, w, from.y, k, 256u, 0u, k,
                    at, sums[0], sums[1]);
#pragma clang loop unroll(full)
  for (uint r = 0; r < BLOCKS; ++r)
#pragma clang loop unroll(full)
    for (uint e = 0; e < 2u; ++e) {
      uint y = row + r * 8u + at.x + e;
#pragma clang loop unroll(full)
      for (uint c = 0; c < 2u; ++c)
        if (y < m && to[c] < n)
          out[y * n + to[c]] = B(sums[c][r].thread_elements()[e]);
    }
}

// Channels col to col + 7 of silu(gate) * up, rounded as in mg15_swiglu.
template <uint BLOCKS>
inline void mg_swiglu_blocks(device const B *x, FractionalQ4 w, FractionalQ4 up,
                             device B *out, constant uint *p, uint row, uint col,
                             uint lane) {
  uint k = p[0], n = p[1], m = p[2];
  uint2 at = block_coord(lane);
  uint c = col + at.y;
  simdgroup_float8x8 gates[BLOCKS], ups[BLOCKS];
  accumulate_blocks(x, FirstRows{m}, row, w, c, up, c, k, 256u, 0u, k, at, gates, ups);
#pragma clang loop unroll(full)
  for (uint r = 0; r < BLOCKS; ++r)
#pragma clang loop unroll(full)
    for (uint e = 0; e < 2u; ++e) {
      uint y = row + r * 8u + at.x + e;
      if (y >= m)
        continue;
      float gate = float(B(gates[r].thread_elements()[e]));
      float silu = float(B(gate * mg_sigmoid(gate)));
      out[y * n + c] = B(silu * float(B(ups[r].thread_elements()[e])));
    }
}

// One SIMD group's share of a tile: up to `rows` rows by `cols` channels.
template <bool SWIGLU>
inline void mg_project(device const B *x, FractionalQ4 w, FractionalQ4 up,
                       device B *out, device const uint *shortlist,
                       constant uint *p, uint row, uint rows, uint col, uint cols,
                       uint lane) {
  for (uint c = col; c < col + cols; c += SWIGLU ? 8u : 16u) {
#define PASS(N)                                                                \
  if constexpr (SWIGLU)                                                        \
    mg_swiglu_blocks<N>(x, w, up, out, p, row + done * 8u, c, lane);           \
  else                                                                         \
    mg_linear_blocks<N>(x, w, out, shortlist, p, row + done * 8u, c, lane)
    BLOCK_PASSES((min(rows, p[2] - row) + 7u) / 8u, PASS)
#undef PASS
  }
}
#endif

// ---- Fractional-Q4 staged 64x64 MPP prefill GEMM (M >= 16) ----------------
// Same double-buffered 64x64x64 tiling as src/staged.metal. Uses 4-byte uint
// loads so shard-3 tensors at offset % 16 == 8 are always aligned.
constant uint MG_STRIDE = 72u;
constant uint MG_TILE = 64u * MG_STRIDE;

inline void mg_mma(thread F8 &c0, thread F8 &c1, B8 a, B8 b0, B8 b1) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) op;
  auto left = op.get_left_input_cooperative_tensor<B, B, float>();
  auto right = op.get_right_input_cooperative_tensor<B, B, float>();
  auto acc = mpp_accumulator(op, left, right);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    left[i] = a[i];
    right[i] = b0[i];
    right[8u + i] = b1[i];
    acc[i] = c0[i];
    acc[8u + i] = c1[i];
  }
  op.run(left, right, acc);
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    c0[i] = acc[i];
    c1[i] = acc[8u + i];
  }
}

// The two feedforward projections have identical inputs. A fused tile
// puts 32 channels of gate and 32 channels of up in the same accumulator,
// so only the final 32-channel activation has to leave the threadgroup.
template <bool SWIGLU>
inline void mg_staged(device const B *x, device const uint *codes,
                      device const half *scales, device const half *offsets,
                      device B *out, device const uint *up_codes,
                      device const half *up_scales, device const half *up_offsets,
                      constant uint *p, uint3 g, uint sg, uint lane,
                      threadgroup B *weights) {
#ifdef QD_MMA_TILES
  uint cols = SWIGLU ? 8u : 16u;
  mg_project<SWIGLU>(x, {codes, scales, offsets}, {up_codes, up_scales, up_offsets},
                     out, nullptr, p, g.y * 64u, 64u, (g.x * 4u + sg) * cols, cols, lane);
#else
  uint K = p[0], N = p[1], M = p[2];
  uint col = g.x * (SWIGLU ? 32u : 64u), row = g.y * 64u;
  uint limit = min(64u, M - row);
  uint index = sg * 32u + lane;
  uint channel = index >> 1;
  uint shift = (index & 1u) * 32u;
  if (SWIGLU && channel >= 32u) {
    codes = up_codes;
    scales = up_scales;
    offsets = up_offsets;
  }
  ulong value = ulong(col + (SWIGLU ? channel & 31u : channel)) * K + shift;
  uint raw[4];
  float scale = 0.0f, offset = 0.0f;

  // Each lane covers the same half-tile in four successive K steps.
  // All four use one 256-value scale and offset pair.
#define MG_FETCH(first)                                                        \
  {                                                                            \
    device const uint *word = codes + ((value + (first)) >> 3);                \
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4u; ++i)           \
        raw[i] = word[i];                                                      \
    if (((first) & 255u) == 0u) {                                              \
      ulong gidx = (value + (first)) >> 8;                                     \
      scale = float(scales[gidx]);                                             \
      offset = float(offsets[gidx]);                                           \
    }                                                                          \
  }
#define MG_STORE(tile)                                                         \
  {                                                                            \
    B v[32];                                                                   \
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 32u; ++i) {        \
      uint q = (raw[i >> 3] >> (4u * (i & 7u))) & 0xfu;                        \
      v[i] = B((float(q) + offset) * scale);                                   \
    }                                                                          \
    threadgroup B *dst = weights + (tile) * MG_TILE + channel * MG_STRIDE + shift; \
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 32u; i += 8u)      \
        *(threadgroup B8 *)(dst + i) = *(thread B8 *)(v + i);                  \
  }

  uint2 at = kv_patch(lane);
  bool active = sg * 16u < limit;
  // Clamp tail-tile rows to M - 1 so partial chunks never read out of bounds.
  uint r0 = min(row + sg * 16u + at.y, M - 1u);
  uint r1 = min(row + sg * 16u + at.y + 8u, M - 1u);
  device const B *x0 = x + ulong(r0) * K + at.x;
  device const B *x1 = x + ulong(r1) * K + at.x;
  B4 current[4][2], next[4][2];
  F8 acc[4];
#pragma clang loop unroll(full)
  for (uint j = 0; j < 4u; ++j)
    acc[j] = F8(0.0f);

  MG_FETCH(0u)
  MG_STORE(0u)
  if (active) {
#pragma clang loop unroll(full)
    for (uint s = 0; s < 4u; ++s) {
      current[s][0] = *(device const B4 *)(x0 + s * 16u);
      current[s][1] = *(device const B4 *)(x1 + s * 16u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll_count(4)
  for (uint first = 0u, step = 0u; first < K; first += 64u, ++step) {
    bool more = first + 64u < K;
    if (more)
      MG_FETCH(first + 64u)
    if (active) {
      uint ahead = more ? first + 64u : first;
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4u; ++s) {
        next[s][0] = *(device const B4 *)(x0 + ahead + s * 16u);
        next[s][1] = *(device const B4 *)(x1 + ahead + s * 16u);
      }
      threadgroup const B *tile =
          weights + (step & 1u) * MG_TILE + at.y * MG_STRIDE + at.x;
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4u; ++s) {
        B8 a;
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
          a[c] = current[s][0][c];
          a[4u + c] = current[s][1][c];
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; j += 2u) {
          threadgroup const B *w0 = tile + j * 16u * MG_STRIDE + s * 16u;
          threadgroup const B *w1 = w0 + 16u * MG_STRIDE;
          B8 b0, b1;
#pragma clang loop unroll(full)
          for (uint h = 0; h < 2u; ++h) {
            B4 u0 = *(threadgroup const B4 *)(w0 + h * 8u * MG_STRIDE);
            B4 u1 = *(threadgroup const B4 *)(w1 + h * 8u * MG_STRIDE);
#pragma clang loop unroll(full)
            for (uint c = 0; c < 4u; ++c) {
              b0[h * 4u + c] = u0[c];
              b1[h * 4u + c] = u1[c];
            }
          }
          mg_mma(acc[j], acc[j + 1u], a, b0, b1);
        }
      }
#pragma clang loop unroll(full)
      for (uint s = 0; s < 4u; ++s) {
        current[s][0] = next[s][0];
        current[s][1] = next[s][1];
      }
    }
    if (more)
      MG_STORE((step + 1u) & 1u)
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#undef MG_FETCH
#undef MG_STORE

  if (!active)
    return;
#pragma clang loop unroll(full)
  for (uint j = 0; j < (SWIGLU ? 2u : 4u); ++j)
#pragma clang loop unroll(full)
    for (uint h = 0; h < 2u; ++h) {
      uint out_r = row + sg * 16u + at.y + h * 8u;
      if (out_r >= M)
        continue;
      ulong base = ulong(out_r) * N + col + j * 16u + at.x;
#pragma clang loop unroll(full)
      for (uint c = 0; c < 4u; ++c) {
        uint i = h * 4u + c;
        B value = B(acc[j][i]);
        if constexpr (SWIGLU) {
          // Match both projection stores and the SiLU rounding in mg15_swiglu.
          float gate = float(value);
          float silu = float(B(gate * mg_sigmoid(gate)));
          value = B(silu * float(B(acc[j + 2u][i])));
        }
        out[base + c] = value;
      }
    }
#endif
}

// p: K, N, M. Grid (N/64, ceil(M/64), 1), width 128.
kernel void mg15_q4_staged(device const B *x, device const uint *codes,
                            device const half *scales, device const half *offsets,
                            device B *out, MG_P, MG_GROUP, MG_SG, MG_LANE) {
  threadgroup B weights[2u * MG_TILE];
  mg_staged<false>(x, codes, scales, offsets, out, codes, scales, offsets, p,
                   g, sg, lane, weights);
}

// p: K, N, M. Grid (N/32, ceil(M/64), 1), width 128.
kernel void mg15_q4_swiglu(device const B *x, device const uint *codes,
                            device const half *scales, device const half *offsets,
                            device B *out, device const uint *up_codes,
                            device const half *up_scales,
                            device const half *up_offsets, MG_P, MG_GROUP,
                            MG_SG, MG_LANE) {
  threadgroup B weights[2u * MG_TILE];
  mg_staged<true>(x, codes, scales, offsets, out, up_codes, up_scales, up_offsets,
                  p, g, sg, lane, weights);
}

// A SIMD group computes one or two 16 x 32 tiles without staging
// weights in threadgroup memory. The assistant always has exactly 16
// rows. On the target, clamp partial loads and skip their stores.
// Dispatch requires 32-bit element offsets and K divisible by 256.
template <bool DRAFT, bool FUSED>
inline void mg_direct(device const B *x, device const ushort *codes,
                      device const half *scales, device const half *offsets,
                      device B *out, device const ushort *up_codes,
                      device const half *up_scales, device const half *up_offsets,
                      constant uint *p, uint3 g, uint sg, uint lane, uint groups) {
#ifdef QD_MMA_TILES
  uint rows = DRAFT ? 16u : 32u, cols = FUSED ? 16u : 32u;
  mg_project<FUSED>(x, {(device const uint *)codes, scales, offsets},
                    {(device const uint *)up_codes, up_scales, up_offsets}, out, nullptr,
                    p, g.y * rows, rows, (g.x * groups + sg) * cols, cols, lane);
#else
  constexpr uint tiles = DRAFT ? 1u : 2u, step = DRAFT ? 128u : 32u;
  uint k = p[0], n = p[1], m = p[2];
  uint col = (g.x * groups + sg) * (FUSED ? 16u : 32u);
  uint row = g.y * tiles * 16u;
  uint2 at = kv_patch(lane);
  uint wi[4], xi[tiles * 2];
  F8 acc[tiles][2] = {};
#pragma clang loop unroll(full)
  for (uint i = 0; i < tiles * 2; ++i) {
    uint r = row + at.y + i * 8u;
    xi[i] = (DRAFT ? r : min(r, m - 1u)) * k + at.x;
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4u; ++i)
    wi[i] = (col + at.y + (FUSED ? i & 1u : i) * 8u) * k + at.x;
#pragma clang loop unroll(disable)
  for (uint start = 0; start < k; start += step) {
    float scale[4], offset[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
      uint index = (wi[i] + start) >> 8;
      bool up = FUSED && i >= 2u;
      scale[i] = float((up ? up_scales : scales)[index]);
      offset[i] = float((up ? up_offsets : offsets)[index]);
    }
    // Keep the bound constant so the eight assistant steps or two
    // prefill steps can unroll even when the starting index varies.
#pragma clang loop unroll(full)
    for (uint delta = 0; delta < step; delta += 16u) {
      uint s = start + delta;
      B8 weight[2];
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {
        bool up = FUSED && i >= 2u;
        uint packed = (up ? up_codes : codes)[(wi[i] + s) >> 2];
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
          uint q = (packed >> (4u * j)) & 15u;
          // The nibble fits exactly in half. Different tile sizes
          // favor different conversion paths on the M5 Max.
          float value = DRAFT ? float(q) : float(half(q));
          weight[i >> 1][(i & 1u) * 4u + j] =
              B((value + offset[i]) * scale[i]);
        }
      }
#pragma clang loop unroll(full)
      for (uint r = 0; r < tiles; ++r) {
        B8 a = kv_load_dev(x + xi[2 * r] + s, x + xi[2 * r + 1] + s);
        mg_mma(acc[r][0], acc[r][1], a, weight[0], weight[1]);
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < tiles; ++r)
#pragma clang loop unroll(full)
    for (uint v = 0; v < (FUSED ? 1u : 2u); ++v)
#pragma clang loop unroll(full)
      for (uint h = 0; h < 2u; ++h) {
        uint y = row + at.y + r * 16u + h * 8u;
        if (!DRAFT && y >= m)
          continue;
        B4 result;
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
          uint index = 4u * h + j;
          B value = B(acc[r][v][index]);
          if constexpr (FUSED) {
            // Both projections and the SiLU still round to BF16.
            float gate = float(value);
            float silu = float(B(gate * mg_sigmoid(gate)));
            value = B(silu * float(B(acc[r][1][index])));
          }
          result[j] = value;
        }
        *(device B4 *)(out + y * n + col + at.x + 16u * v) = result;
      }
#endif
}

kernel void mg15_draft_q4(device const B *x, device const ushort *codes,
                          device const half *scales, device const half *offsets,
                          device B *out, MG_P, MG_GROUP, MG_SG, MG_LANE,
                          uint3 width [[threads_per_threadgroup]]) {
  mg_direct<true, false>(x, codes, scales, offsets, out, codes, scales, offsets,
                         p, g, sg, lane, width.x >> 5);
}

kernel void mg15_direct_q4(device const B *x, device const ushort *codes,
                           device const half *scales, device const half *offsets,
                           device B *out, MG_P, MG_GROUP, MG_SG, MG_LANE) {
  mg_direct<false, false>(x, codes, scales, offsets, out, codes, scales, offsets,
                          p, g, sg, lane, 2u);
}

kernel void mg15_direct_swiglu(device const B *x, device const ushort *codes,
                               device const half *scales, device const half *offsets,
                               device B *out, device const ushort *up_codes,
                               device const half *up_scales,
                               device const half *up_offsets, MG_P, MG_GROUP,
                               MG_SG, MG_LANE) {
  mg_direct<false, true>(x, codes, scales, offsets, out, up_codes, up_scales,
                         up_offsets, p, g, sg, lane, 2u);
}

// ---- RMSNorm (scaled / centered / weightless) + optional qk_scale & RoPE ---
// p: D, heads, eps_bits, flags, qk_scale_bits, rope_theta_bits, pos0.
// flags: bit0=centered(1+w), bit1=weightless, bit2=half-split RoPE (D=128),
//        bit3=multiply BF16-rounded norm output by qk_scale, bit4=the input has
//        the halves of a rotary pair next to each other.
// Grid (heads, rows, 1), width 256 (for H) or 128 (for D=128).
kernel void mg15_norm_rope(device const B *x, device const B *w, device B *out,
                           MG_P, MG_GROUP, MG_TID, MG_SG, MG_LANE,
                           uint3 tg_size_v [[threads_per_threadgroup]]) {
  uint tg_size = tg_size_v.x;
  uint D = p[0], heads = p[1], flags = p[3];
  float eps = as_type<float>(p[2]);
  ulong base = (ulong(g.y) * heads + g.x) * D;
  float ss = 0.0f;
  for (uint c = tid; c < D; c += tg_size) {
    float a = float(x[base + c]);
    ss = fma(a, a, ss);
  }
  threadgroup float sm[8];
  float inv = rsqrt(mg_tg_sum(ss, sm, sg, lane, tg_size >> 5) / float(D) + eps);
  bool offset = (flags & 1u) != 0u;
  bool no_w = (flags & 2u) != 0u;
  bool rope = (flags & 4u) != 0u;
  bool scale_q = (flags & 8u) != 0u;
  float qks = scale_q ? as_type<float>(p[4]) : 1.0f;
  if (!rope) {
    for (uint c = tid; c < D; c += tg_size) {
      float v = float(x[base + c]) * inv;
      if (!no_w)
        v *= offset ? (1.0f + float(w[c])) : float(w[c]);
      B bv = B(v);
      out[base + c] = scale_q ? B(float(bv) * qks) : bv;
    }
    return;
  }
  // Half-split RoPE (D == 128, half == 64): tid 0..63 handles (tid, tid+64).
  if (tid >= D / 2u)
    return;
  uint half_d = D / 2u;
  bool pairs = (flags & 16u) != 0u; // the input has them next to each other
  float va = float(x[base + (pairs ? 2u * tid : tid)]) * inv;
  float vb = float(x[base + (pairs ? 2u * tid + 1u : tid + half_d)]) * inv;
  if (!no_w) {
    va *= offset ? (1.0f + float(w[tid])) : float(w[tid]);
    vb *= offset ? (1.0f + float(w[tid + half_d])) : float(w[tid + half_d]);
  }
  B ba = B(va), bb = B(vb);
  float a = scale_q ? float(B(float(ba) * qks)) : float(ba);
  float b = scale_q ? float(B(float(bb) * qks)) : float(bb);
  float theta = as_type<float>(p[5]);
  float inv_freq = 1.0f / pow(theta, float(2u * tid) / float(D));
  float angle = float(p[6] + g.y) * inv_freq;
  float s = sin(angle), c = cos(angle);
  out[base + tid] = B(a * c - b * s);
  out[base + tid + half_d] = B(a * s + b * c);
}

// ---- BF16 KV cache append (token-major ring [slots, kv_heads, 128]) --------
// p: kv_dim, rows, pos0, slots.
kernel void mg15_kv_append(device const B *k, device const B *v, device B *kc,
                           device B *vc, MG_P, uint i [[thread_position_in_grid]]) {
  uint kv_dim = p[0], rows = p[1];
  if (i >= kv_dim * rows)
    return;
  uint slot = ((p[2] + i / kv_dim) % p[3]) * kv_dim + (i % kv_dim);
  kc[slot] = k[i];
  vc[slot] = v[i];
}

// ---- GQA-grouped partitioned decode attention (D = 128) --------------------
constant float MG_ATTN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
constant float MG_ATTN_LOG2E = 0.08838834764831845f * 1.4426950408889634f;

// Overlap the independent dot products before applying online softmax.
// The slot advances once per key, even when the ring wraps inside a tile.
// Each head keeps the original key order, lane mapping and FP32 recurrence.
template <bool LOCAL, uint HEADS, uint KEYS, bool TWO>
inline void mg_gqa_tile(device const B *k, device const B *v,
                         thread const float4 *query, thread float4 *acc,
                         thread float *peak, thread float *total,
                         thread uint &slot, uint slots, uint kv_heads,
                         uint kv, uint col) {
  float4 values[KEYS];
  float scores[KEYS][HEADS];
#pragma clang loop unroll(full)
  for (uint r = 0; r < KEYS; ++r) {
    // Two KV heads fit in 32 bits at any capacity (QD_ENGINE_MAX_CAPACITY).
    // Other layouts retain the general address calculation.
    ulong off = TWO ? ulong((slot * 2u + kv) * 128u + col)
                    : (ulong(slot) * kv_heads + kv) * 128u + col;
    float4 key = float4(*(device const bfloat4 *)(k + off));
    values[r] = float4(*(device const bfloat4 *)(v + off));
#pragma clang loop unroll(full)
    for (uint i = 0; i < HEADS; ++i) {
      float4 d4 = query[i] * key;
      scores[r][i] = simd_sum((d4.x + d4.y) + (d4.z + d4.w));
    }
    ++slot;
    if (LOCAL && slot == slots)
      slot = 0u;
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < HEADS; ++i) {
    // When no score sets a new peak, the rescaling factor is one.
    // Exponentials are then independent. Add values in the same order.
    float largest = -INFINITY;
#pragma clang loop unroll(full)
    for (uint r = 0; r < KEYS; ++r)
      largest = max(largest, scores[r][i]);
    if (KEYS > 1 && largest <= peak[i]) {
#pragma clang loop unroll(full)
      for (uint r = 0; r < KEYS; ++r) {
        float b = fast::exp(scores[r][i] - peak[i]);
        total[i] += b;
        acc[i] = fma(b, values[r], acc[i]);
      }
      continue;
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < KEYS; ++r) {
      float score = scores[r][i];
      // One exponential is exp(0). The first score has zero prior weight.
      float other = fast::exp(-abs(peak[i] - score));
      float a = peak[i] < score ? other : 1.0f;
      float b = peak[i] < score ? 1.0f : other;
      total[i] = total[i] * a + b;
      acc[i] = fma(b, values[r], acc[i] * a);
      peak[i] = max(peak[i], score);
    }
  }
}

// One SIMD group advances several query heads over their common KV row.
// Local parameters: position, parts, slots, heads, KV heads, window.
// Global parameters: position, parts, heads, KV heads.
template <bool LOCAL, uint HEADS, bool TWO>
inline void mg_gqa(device const B *q, device const B *k, device const B *v,
                   device float *parts, constant uint *p, uint3 g,
                   uint sg, uint lane, uint simds) {
  uint end = p[0] + g.z + 1u, count = p[1];
  uint heads = p[LOCAL ? 3u : 2u], kv_heads = p[LOCAL ? 4u : 3u];
  uint head = (g.x * simds + sg) * HEADS;
  uint kv = head / (heads / kv_heads), col = lane * 4u;
  uint slots = LOCAL ? p[2] : 0u, window = LOCAL ? p[5] : 0u;
  uint start = LOCAL && end > window ? end - window : 0u;
  uint first = start + (end - start) * g.y / count;
  uint stop = start + (end - start) * (g.y + 1u) / count;
  float4 query[HEADS], acc[HEADS];
  float peak[HEADS], total[HEADS];
#pragma clang loop unroll(full)
  for (uint i = 0; i < HEADS; ++i) {
    ulong addr = (ulong(g.z) * heads + head + i) * 128u + col;
    query[i] = float4(*(device const bfloat4 *)(q + addr)) * MG_ATTN_SCALE;
    acc[i] = 0.0f;
    peak[i] = -INFINITY;
    total[i] = 0.0f;
  }
  uint slot = LOCAL ? first % slots : first;
  // Short local partitions with four heads benefit from a smaller tile.
  // The scalar tail also covers partitions shorter than either tile.
  constexpr uint keys = LOCAL && HEADS == 4u ? 4u : 8u;
  uint t = first;
  for (; stop - t >= keys; t += keys)
    mg_gqa_tile<LOCAL, HEADS, keys, TWO>(k, v, query, acc, peak, total,
                                         slot, slots, kv_heads, kv, col);
  for (; t < stop; ++t)
    mg_gqa_tile<LOCAL, HEADS, 1, TWO>(k, v, query, acc, peak, total,
                                      slot, slots, kv_heads, kv, col);
#pragma clang loop unroll(full)
  for (uint i = 0; i < HEADS; ++i) {
    ulong index = ulong(g.z) * heads + head + i;
    device float *dst = parts + (index * count + g.y) * 130u;
    dst[col] = acc[i].x;
    dst[col + 1u] = acc[i].y;
    dst[col + 2u] = acc[i].z;
    dst[col + 3u] = acc[i].w;
    if (!lane) {
      dst[128] = peak[i];
      dst[129] = total[i];
    }
  }
}

#define MG15_GQA(NAME, LOCAL, HEADS)                                           \
  kernel void NAME(device const B *q, device const B *k, device const B *v,    \
                   device float *parts, MG_P, MG_GROUP, MG_SG, MG_LANE,        \
                   uint3 width [[threads_per_threadgroup]]) {                 \
    uint simds = width.x >> 5;                                                \
    if (p[LOCAL ? 4u : 3u] == 2u)                                             \
      mg_gqa<LOCAL, HEADS, true>(q, k, v, parts, p, g, sg, lane, simds);      \
    else                                                                      \
      mg_gqa<LOCAL, HEADS, false>(q, k, v, parts, p, g, sg, lane, simds);     \
  }
MG15_GQA(mg15_local_gqa_parts, true, 1)
MG15_GQA(mg15_global_gqa_parts, false, 1)
MG15_GQA(mg15_local_gqa_quad, true, 4)
MG15_GQA(mg15_global_gqa_pair, false, 2)
MG15_GQA(mg15_global_gqa_quad, false, 4)
#undef MG15_GQA


// p: parts, heads. Grid (heads, m, 1), width 128.
kernel void mg15_attn_merge(device const float *parts, device B *out, MG_P,
                            MG_GROUP, MG_TID, MG_LANE) {
  uint count = p[0], n_heads = p[1];
  uint head = g.y * n_heads + g.x;
  device const float *src = parts + ulong(head) * count * 130u;
  float peak = -INFINITY;
  for (uint i = lane; i < count; i += 32u)
    peak = max(peak, src[i * 130u + 128u]);
  peak = simd_max(peak);
  float acc = 0.0f, total = 0.0f;
  for (uint i = 0; i < count; ++i) {
    device const float *r = src + i * 130u;
    if (r[128] == -INFINITY)
      continue;
    float a = fast::exp(r[128] - peak);
    total += a * r[129];
    acc = fma(a, r[tid], acc);
  }
  out[ulong(head) * 128u + tid] = B(acc / total);
}

#ifdef QD_MMA_TILES
// ---- Prefill attention in 8x8 blocks, for GPUs without matrix units --------
// Eight rows of one head, over a ring of keys when LOCAL.
template <bool LOCAL, bool BLOCK> struct HeadRows {
  uint first, count;       // the first of the 8 rows, and the rows of the step
  uint head, heads;
  uint past, window;       // cached keys, and how many keys a row sees
  uint kv, stride;         // offset of the KV head, and from key to key
  uint wrap, slots;        // the key in slot 0 after a wrap, and the ring size
  uint query(uint r) const { return (min(first + r, count - 1) * heads + head) * 128; }
  uint key(uint i) const {
    return (LOCAL ? (i < wrap ? i + slots - wrap : i - wrap) : i) * stride + kv;
  }
  // The assistant's whole block is visible to each of its rows.
  bool visible(uint r, uint i) const {
    uint end = past + first + r + 1;
    return i < (BLOCK ? past + count : end) && (!LOCAL || i + window >= end);
  }
};

template <bool LOCAL, bool BLOCK = false>
inline void mg_prefill(device const B *q, device const B *k, device const B *v,
                       device B *out, constant uint *p, uint3 g, uint lane,
                       device float *partial = nullptr) {
  uint past = p[0], count = p[1], slots = p[2], heads = p[3], kv_heads = p[4];
  uint window = LOCAL ? p[5] : 0u;
  uint2 at = block_coord(lane);
  for (uint first = g.y * 16u; first < min(g.y * 16u + 16u, count); first += 8u) {
    uint start = LOCAL ? max(past + first + 1u, window) - window : 0u;
    uint limit = past + (BLOCK ? count : min(first + 8u, count));
    // The ring has room for all the keys of a step, so they wrap once at most.
    HeadRows<LOCAL, BLOCK> rows = {
        first,  count,  g.x, heads, past, window, g.x / (heads / kv_heads) * 128u, 128u * kv_heads,
        LOCAL ? start - start % slots + slots : 0u, slots};
    if constexpr (BLOCK) {
      // Only the assistant divides the keys of a row among groups.
      uint share = ((limit - start + 15u) / 16u + p[6] - 1u) / p[6] * 16u;
      start += share * g.z;
      limit = min(limit, start + share);
    }
    HeadSums<128> sums;
    attend_head(q, k, v, rows, start, limit, MG_ATTN_LOG2E, at, sums);
    uint row = first + at.y;
    if (row >= count)
      continue;
    uint head = row * heads + g.x;
    if constexpr (BLOCK) {
      device float *dst = partial + (head * p[6] + g.z) * 130u;
      if (!at.x) {
        // The shared merge uses natural exponents.
        dst[128] = sums.peak * 0.6931471805599453f;
        dst[129] = sums.mass;
      }
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i)
        *(device packed_float4 *)(dst + i / 2u * 32u + (at.x + i % 2u) * 4u) =
            sums.channels(i / 2u, i % 2u);
    } else {
      float inv = 1.0f / sums.mass;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i)
        *(device B4 *)(out + head * 128u + i / 2u * 32u + (at.x + i % 2u) * 4u) =
            B4(sums.channels(i / 2u, i % 2u) * inv);
    }
  }
}
#else
// ---- MPP 16x32 causal prefill attention (D = 128, one head per SIMD group) ------
// All lanes agree on visibility. Emit separate update paths so the
// inner tiles skip both the bounds checks and the masked exponentials.
template <bool FULL>
inline void mg_prefill_softmax(thread F8 *scores, thread float2 &peak,
                               thread float2 &weight, thread float2 &sum,
                               uint t, uint channel, uint count, uint2 row,
                               uint2 begin, uint2 end) {
  float2 next = peak;
#pragma clang loop unroll(full)
  for (uint f = 0; f < 2u; ++f) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
      uint h = i >> 2, key = t + f * 16u + channel + (i & 3u);
      float z = (FULL || (row[h] < count && key >= begin[h] && key < end[h]))
                    ? scores[f][i] * MG_ATTN_LOG2E
                    : -INFINITY;
      scores[f][i] = z;
      next[h] = max(next[h], z);
    }
  }
  next = max(next, simd_shuffle_xor(next, 1));
  next = max(next, simd_shuffle_xor(next, 8));
  weight = select(fast::exp2(peak - next), float2(0.0f), isinf(peak));
  peak = next;
  sum = 0.0f;
#pragma clang loop unroll(full)
  for (uint f = 0; f < 2u; ++f) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
      uint h = i >> 2;
      float e = (!FULL && (scores[f][i] == -INFINITY || isinf(peak[h])))
                    ? 0.0f
                    : fast::exp2(scores[f][i] - peak[h]);
      scores[f][i] = e;
      sum[h] += e;
    }
  }
}

template <bool LOCAL, bool BLOCK = false>
inline void mg_prefill(device const B *q, device const B *k, device const B *v,
                       device B *out, constant uint *p, uint3 g, uint lane,
                       device float *partial = nullptr) {
  uint past = p[0], count = p[1], slots = p[2];
  uint n_heads = p[3], kv_heads = p[4];
  uint window = LOCAL ? p[5] : 0u;
  uint stride = 128u * kv_heads;
  uint2 at = kv_patch(lane);
  uint first = g.y * 16u;
  uint2 row = first + at.y + uint2(0u, 8u);
  uint2 safe = min(row, uint2(count - 1u));
  uint2 end = past + safe + 1u;
  uint2 begin = LOCAL ? (max(end, uint2(window)) - window) : uint2(0u);
  if (BLOCK)
    end = uint2(past + count);
  uint limit = simd_max(max(end.x, end.y));
  uint start = LOCAL ? (max(past + first + 1u, window) - window) : 0u;
  if constexpr (BLOCK) {
    // Only the assistant divides a 16-row noncausal block among groups.
    // Split on tile boundaries so the first and last masks stay intact.
    uint tiles = (limit - start + 31u) / 32u;
    limit = min(limit, start + (tiles * (g.z + 1u) / p[6]) * 32u);
    start += (tiles * g.z / p[6]) * 32u;
  }
  uint channel = at.x;
  uint2 base = (safe * n_heads + g.x) * 128u + channel;
  uint kv = (g.x / (n_heads / kv_heads)) * 128u + channel;

  B8 query[8];
  F8 acc[8];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 8u; ++i) {
    query[i] = kv_load_dev(q + base.x + i * 16u, q + base.y + i * 16u);
    acc[i] = F8(0.0f);
  }
  float2 peak = -INFINITY, total = 0.0f;
  for (uint t = start; t < limit; t += 32u) {
    uint4 keys = min(t + at.y + uint4(0u, 8u, 16u, 24u), uint4(limit - 1u));
    if (LOCAL)
      keys %= slots;
    uint4 off = keys * stride + kv;
    F8 scores[2] = {F8(0.0f), F8(0.0f)};
#pragma clang loop unroll(full)
    for (uint c = 0; c < 128u; c += 16u)
      kv_score_step(scores[0], scores[1], query[c >> 4],
                    kv_load_dev(k + off.x + c, k + off.y + c),
                    kv_load_dev(k + off.z + c, k + off.w + c));
    // A middle tile is visible to all 16 queries when its last key is
    // causal for the first query and its first key still fits the last
    // query's window. Keep the per-element mask at both edges and tails.
    bool full = first + 16u <= count && t + 32u <= past + first + 1u &&
                (!LOCAL || t + window >= past + first + 16u);
    float2 weight, sum;
    if (full)
      mg_prefill_softmax<true>(scores, peak, weight, sum, t, at.x, count,
                               row, begin, end);
    else
      mg_prefill_softmax<false>(scores, peak, weight, sum, t, at.x, count,
                                row, begin, end);
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    total = total * weight + sum;
    F8 scale = F8(weight.x, weight.x, weight.x, weight.x, weight.y, weight.y,
                  weight.y, weight.y);
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; i += 2u) {
      acc[i] *= scale;
      acc[i + 1u] *= scale;
      uint c = i * 16u;
#pragma clang loop unroll(full)
      for (uint f = 0; f < 2u; ++f) {
        device const B *a = v + off[f * 2u] + c;
        device const B *b = v + off[f * 2u + 1u] + c;
        kv_value_step(acc[i], acc[i + 1u], scores[f], kv_load_dev(a, b),
                      kv_load_dev(a + 16u, b + 16u));
      }
    }
  }
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2u; ++h) {
    if (row[h] >= count)
      continue;
    if constexpr (BLOCK) {
      uint head = row[h] * n_heads + g.x;
      device float *dst = partial + (head * p[6] + g.z) * 130u;
      if (!channel) {
        // The shared merge uses natural exponents.
        dst[128] = peak[h] * 0.6931471805599453f;
        dst[129] = total[h];
      }
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i)
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j)
          dst[channel + i * 16u + j] = acc[i][4u * h + j];
      continue;
    }
    float inv = 1.0f / total[h];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i)
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j)
        out[base[h] + i * 16u + j] = B(acc[i][4u * h + j] * inv);
  }
}
#endif

kernel void mg15_prefill_local(device const B *q, device const B *k,
                               device const B *v, device B *out, MG_P,
                               MG_GROUP, MG_LANE, MG_SG,
                               uint3 width [[threads_per_threadgroup]]) {
  g.x = g.x * (width.x >> 5) + sg;
  mg_prefill<true>(q, k, v, out, p, g, lane);
}

kernel void mg15_prefill_global(device const B *q, device const B *k,
                                device const B *v, device B *out, MG_P,
                                MG_GROUP, MG_LANE, MG_SG,
                                uint3 width [[threads_per_threadgroup]]) {
  g.x = g.x * (width.x >> 5) + sg;
  mg_prefill<false>(q, k, v, out, p, g, lane);
}

// ---- Elementwise & head kernels -------------------------------------------
kernel void mg15_attn_gate(device const B *attn, device const B *gate,
                           device B *out, MG_P,
                           uint i [[thread_position_in_grid]]) {
  if (i >= p[0])
    return;
  out[i] = B(float(attn[i]) * float(B(mg_sigmoid(float(gate[i])))));
}

kernel void mg15_swiglu(device const B *gate, device const B *up, device B *out,
                        MG_P, uint i [[thread_position_in_grid]]) {
  if (i >= p[0])
    return;
  float x = float(gate[i]);
  float silu = float(B(x * mg_sigmoid(x)));
  out[i] = B(silu * float(up[i]));
}

// Post-sublayer RMSNorm, residual add and the next centered RMSNorm
// use identical rows and the same 256-thread reduction order. Round both
// boundaries to BF16 before consuming them. Keep the residual for taps.
//
// At 6,656 channels each lane owns 26 values. Preload the residual
// and post-norm weights before the first reduction. Reuse both sets
// of rounded BF16 results without another device read.
inline void mg_residual_6656(device B *x, device B *update, device const B *post,
                             device const B *pre, constant uint *p, uint row,
                             uint tid, uint sg, uint lane, threadgroup float *sm) {
  uint dim = p[0], offset = row * dim;
  B values[26], residual[26], weights[26];
  float ss = 0.0f;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 26u; ++i) {
    uint c = tid + i * 256u;
    values[i] = update[offset + c];
    residual[i] = x[offset + c];
    weights[i] = post[c];
    ss = fma(float(values[i]), float(values[i]), ss);
  }
  float inv = rsqrt(mg_tg_sum(ss, sm, sg, lane, 8u) / float(dim) + as_type<float>(p[1]));
  ss = 0.0f;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 26u; ++i) {
    float a = float(values[i]) * inv;
    B delta = B(a * (1.0f + float(weights[i])));
    B value = B(float(residual[i]) + float(delta));
    x[offset + tid + i * 256u] = value;
    values[i] = value;
    ss = fma(float(value), float(value), ss);
  }
  if (!p[3])
    return;
  inv = rsqrt(mg_tg_sum(ss, sm, sg, lane, 8u) / float(dim) + as_type<float>(p[2]));
#pragma clang loop unroll(full)
  for (uint i = 0; i < 26u; ++i) {
    uint c = tid + i * 256u;
    float a = float(values[i]) * inv;
    update[offset + c] = B(a * (1.0f + float(pre[c])));
  }
}

kernel void mg15_residual_norm(device B *x, device B *update,
                                device const B *post, device const B *pre,
                                MG_P, MG_GROUP, MG_TID, MG_SG, MG_LANE) {
  threadgroup float sm[8];
  if (p[0] == 6656u) {
    mg_residual_6656(x, update, post, pre, p, g.y, tid, sg, lane, sm);
    return;
  }
  uint dim = p[0], offset = g.y * dim;
  float ss = 0.0f;
  for (uint c = tid; c < dim; c += 256u) {
    float a = float(update[offset + c]);
    ss = fma(a, a, ss);
  }
  float inv = rsqrt(mg_tg_sum(ss, sm, sg, lane, 8u) / float(dim) + as_type<float>(p[1]));
  ss = 0.0f;
  for (uint c = tid; c < dim; c += 256u) {
    float a = float(update[offset + c]) * inv;
    B delta = B(a * (1.0f + float(post[c])));
    B value = B(float(x[offset + c]) + float(delta));
    x[offset + c] = value;
    ss = fma(float(value), float(value), ss);
  }
  if (!p[3])
    return;
  inv = rsqrt(mg_tg_sum(ss, sm, sg, lane, 8u) / float(dim) + as_type<float>(p[2]));
  for (uint c = tid; c < dim; c += 256u) {
    float a = float(x[offset + c]) * inv;
    update[offset + c] = B(a * (1.0f + float(pre[c])));
  }
}

kernel void mg15_residual_add(device B *x, device const B *update, MG_P,
                              uint i [[thread_position_in_grid]]) {
  if (i >= p[0])
    return;
  x[i] = B(float(x[i]) + float(update[i]));
}

// p: count, src_offset, dst_offset.
kernel void mg15_copy_row(device const B *src, device B *dst, MG_P,
                          uint i [[thread_position_in_grid]]) {
  if (i >= p[0])
    return;
  dst[p[2] + i] = src[p[1] + i];
}

// p: V, output_multiplier_bits, final_logit_softcapping_bits.
kernel void mg15_softcap(device B *logits, MG_P,
                         uint i [[thread_position_in_grid]]) {
  if (i >= p[0])
    return;
  float mult = as_type<float>(p[1]);
  float cap = as_type<float>(p[2]);
  float x = float(B(float(B(float(logits[i]) * mult)) / cap));
  logits[i] = B(float(B(precise::tanh(clamp(x, -10.0f, 10.0f)))) * cap);
}

// Greedy argmax (tie-breaking to lowest token ID) in one threadgroup.
// p: V. Grid (1, 1, 1), width 256.
kernel void mg15_argmax(device const B *logits, device uint *token, MG_P,
                        MG_GROUP, MG_TID, MG_SG, MG_LANE) {
  uint V = p[0];
  logits += g.y * V;
  token += g.y;
  float best = -INFINITY;
  uint idx = 0xffffffffu;
  for (uint i = tid; i < V; i += 256u) {
    float v = float(logits[i]);
    if (v > best) {
      best = v;
      idx = i;
    }
  }
  threadgroup float sm_v[8];
  threadgroup uint sm_i[8];
  float m = simd_max(best);
  uint id = simd_min(best == m ? idx : 0xffffffffu);
  if (!lane) {
    sm_v[sg] = m;
    sm_i[sg] = id;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!sg) {
    best = lane < 8u ? sm_v[lane] : -INFINITY;
    idx = lane < 8u ? sm_i[lane] : 0xffffffffu;
    m = simd_max(best);
    id = simd_min(best == m ? idx : 0xffffffffu);
    if (!lane)
      token[0] = id;
  }
}

// Verification reuses each 512-column weight strip across several token rows.
// Keep the single-row product, offset correction and reduction order exactly.
// All supported 30B target projection widths are multiples of 512.
// Sum the same 16 activation values as a target GEMV lane, in order. Reuse
// this partial across the entire output width and sibling projections.
kernel void mg15_verify_sums(device const B *x, device float *sum,
                    uint i [[thread_position_in_grid]]) {
  float t = 0.0f;
#pragma clang loop unroll(full)
  for (uint j = 0; j < 16u; ++j)
    t += float(x[i * 16u + j]);
  sum[i] = t;
}

// emit_linear bounds K * N in scalar elements. Converting a 4-bit code
// through half is exact. Products and accumulation stay in float.
template <uint M>
inline void mgdf_verify(device const B *x, device const uint2 *codes,
                        device const half *scales, device const half *offsets,
                        device B *y, device const float *xs, constant uint *p,
                        uint n, uint src, uint lane) {
  constexpr uint DOTS = 2u;
  uint K = p[0], N = p[1];
  if (n >= N)
    return;
  uint groups = K >> 8;
  float acc[M][DOTS] = {};
  for (uint g0 = 0; g0 < K; g0 += 512u) {
    uint grp = (g0 >> 8) + (lane >> 4), elem = g0 + lane * 16u;
    uint2 w[DOTS];
    float scale[DOTS], offset[DOTS];
#pragma clang loop unroll(full)
    for (uint d = 0; d < DOTS; ++d) {
      uint ix = (src + d) * groups + grp;
      w[d] = codes[(src + d) * (K >> 4) + (elem >> 4)];
      scale[d] = float(scales[ix]);
      offset[d] = float(offsets[ix]);
    }
#pragma clang loop unroll(full)
    for (uint row = 0; row < M; ++row) {
      uint addr = row * K + elem;
      float xsum = xs[addr >> 4];
      float qx[DOTS] = {};
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j) {
        B4 v = *(device const B4 *)(x + addr + j * 4u);
#pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
          uint shift = (j & 1u) * 16u + i * 4u;
          float a = float(v[i]);
#pragma clang loop unroll(full)
          for (uint d = 0; d < DOTS; ++d)
            qx[d] = fma(float(half((w[d][j >> 1] >> shift) & 15u)), a, qx[d]);
        }
      }
#pragma clang loop unroll(full)
      for (uint d = 0; d < DOTS; ++d)
        acc[row][d] = fma(fma(offset[d], xsum, qx[d]), scale[d], acc[row][d]);
    }
  }
#pragma clang loop unroll(full)
  for (uint row = 0; row < M; ++row) {
#pragma clang loop unroll(full)
    for (uint d = 0; d < DOTS; ++d) {
      float v = simd_sum(acc[row][d]);
      if (!lane)
        y[row * N + n + d] = B(v);
    }
  }
}
#define MGDF_VERIFY(WIDTH)                                                     \
  kernel void mg15_verify_##WIDTH(                                             \
      device const B *x, device const uint2 *codes, device const half *s,      \
      device const half *o, device B *y, device const float *xs, MG_P,         \
      MG_GROUP, MG_SG, MG_LANE, uint3 width [[threads_per_threadgroup]]) {     \
    uint n = (g.x * (width.x >> 5) + sg) * 2u;                                 \
    mgdf_verify<WIDTH>(x, codes, s, o, y, xs, p, n, n, lane);                  \
  }
MGDF_VERIFY(2)
MGDF_VERIFY(3)
MGDF_VERIFY(4)
MGDF_VERIFY(5)
#undef MGDF_VERIFY

#define MGDF_SHORT(WIDTH)                                                      \
  kernel void mg15_short_##WIDTH(                                              \
      device const B *x, device const uint2 *codes, device const half *s,      \
      device const half *o, device B *y, device const float *xs,               \
      device const uint *channels, MG_P, MG_GROUP, MG_SG, MG_LANE,             \
      uint3 width [[threads_per_threadgroup]]) {                               \
    uint n = (g.x * (width.x >> 5) + sg) * 2u;                                 \
    uint source = channels[n >> 2] + (n & 3u);                                 \
    mgdf_verify<WIDTH>(x, codes, s, o, y, xs, p, n, source, lane);             \
  }
MGDF_SHORT(2)
MGDF_SHORT(3)
MGDF_SHORT(4)
MGDF_SHORT(5)
#undef MGDF_SHORT

// Pack a target layer's input residual into one column group of the FC input.
// p: H, taps, tap index. Grid: (ceil(H/256), rows, 1).
kernel void mg15_draft_tap(device const B *src, device B *dst, MG_P,
                          MG_GROUP, MG_TID) {
  uint i = g.x * 256u + tid;
  if (i < p[0])
    dst[(g.y * p[1] + p[2]) * p[0] + i] = src[g.y * p[0] + i];
}

// Per-channel two-tap conv, with a learned correction per group of 16.
// Both the input and output sides use deltas predicted from the normed input.
// p: hidden, side. Grid: (hidden/256, rows, 1).
kernel void mg15_draft_conv(device const B *x, device const B *delta,
                            device const B *base, device B *out, MG_P,
                            MG_GROUP, MG_TID) {
  uint h = p[0], side = p[1], i = g.x * 256u + tid;
  uint offset = g.y * h + i;
  uint b = side * 2u * h + i;
  uint d = (g.y * 4u + side * 2u) * (h / 16u) + i / 16u;
  float total = float(x[offset]) * (float(base[b]) + float(delta[d]));
  if (g.y)
    total = fma(float(x[offset - h]),
                float(base[b + h]) + float(delta[d + h / 16u]), total);
  out[offset] = B(total);
}

// The assistant attends to the whole noisy block in a single forward pass.
// The target's local and global kernels remain causal.
kernel void mg15_draft_parts(device const B *q, device const B *k,
                             device const B *v, device float *parts, MG_P,
                             MG_GROUP, MG_LANE) {
  mg_prefill<true, true>(q, k, v, nullptr, p, g, lane, parts);
}

// Wider batches use the matrix units. One SIMD group computes 16 rows by 32
// output channels, and 6 rows cost about as much as 16. Weights expand to
// half, or stay FP32 in the matrix library. Both keep at least three more bits
// than the BF16 used for prefill, so the scores stay close to the single-row
// kernel without matching every bit.
// Rows past M repeat the last one and are not stored. N may end mid-tile.
template <bool SHORT>
inline void mgdf_tile(device const B *x, device const ushort *codes,
                      device const half *scales, device const half *offsets,
                      device B *out, device const uint *channels,
                      constant uint *p, uint g, uint lane) {
#ifdef QD_MMA_TILES
  FractionalQ4 w = {(device const uint *)codes, scales, offsets};
  mg_project<false>(x, w, w, out, SHORT ? channels : nullptr, p, 0u, 16u, g * 32u, 32u, lane);
#else
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 16, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) op;
  auto left = op.get_left_input_cooperative_tensor<B, half, float>();
  auto right = op.get_right_input_cooperative_tensor<B, half, float>();
  auto acc = mpp_accumulator(op, left, right);
  uint k = p[0], n = p[1], m = p[2];
  uint col = g * 32u;
  uint2 at = kv_patch(lane);
  uint xi[2], wi[4];
#pragma clang loop unroll(full)
  for (uint i = 0; i < 2u; ++i)
    xi[i] = min(at.y + i * 8u, m - 1u) * k + at.x;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 4u; ++i) {
    uint c = min(col + at.y + i * 8u, n - 1u);
    wi[i] = (SHORT ? channels[c >> 2] + (c & 3u) : c) * k + at.x;
  }
#pragma clang loop unroll(full)
  for (uint i = 0; i < 16u; ++i)
    acc[i] = 0.0f;
#pragma clang loop unroll(disable)
  for (uint start = 0; start < k; start += 256u) {
    float scale[4], offset[4];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
      uint index = (wi[i] + start) >> 8;
      scale[i] = float(scales[index]);
      offset[i] = float(offsets[index]);
    }
#pragma clang loop unroll(full)
    for (uint delta = 0; delta < 256u; delta += 16u) {
      uint s = start + delta;
#pragma clang loop unroll(full)
      for (uint i = 0; i < 4u; ++i) {
        uint packed = codes[(wi[i] + s) >> 2];
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j)
          right[i * 4u + j] =
              half((float((packed >> (4u * j)) & 15u) + offset[i]) * scale[i]);
      }
      B8 a = kv_load_dev(x + xi[0] + s, x + xi[1] + s);
#pragma clang loop unroll(full)
      for (uint i = 0; i < 8u; ++i)
        left[i] = a[i];
      op.run(left, right, acc);
    }
  }
#pragma clang loop unroll(full)
  for (uint h = 0; h < 2u; ++h) {
    uint y = at.y + h * 8u;
    if (y >= m)
      continue;
#pragma clang loop unroll(full)
    for (uint v = 0; v < 2u; ++v) {
      uint c = col + at.x + 16u * v;
      if (c >= n)
        continue;
      B4 result;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 4u; ++j)
        result[j] = B(acc[8u * v + 4u * h + j]);
      *(device B4 *)(out + y * n + c) = result;
    }
  }
#endif
}

// p: K, N, M. Grid (ceil(N / 32), 1, 1), width 32.
kernel void mg15_tile_q4(device const B *x, device const ushort *codes,
                         device const half *scales, device const half *offsets,
                         device B *out, MG_P,
                         uint g [[threadgroup_position_in_grid]], MG_LANE) {
  mgdf_tile<false>(x, codes, scales, offsets, out, nullptr, p, g, lane);
}

kernel void mg15_tile_short(device const B *x, device const ushort *codes,
                            device const half *scales, device const half *offsets,
                            device B *out, device const uint *channels, MG_P,
                            uint g [[threadgroup_position_in_grid]], MG_LANE) {
  mgdf_tile<true>(x, codes, scales, offsets, out, channels, p, g, lane);
}
