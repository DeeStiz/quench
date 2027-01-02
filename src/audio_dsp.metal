// Generic audio DSP kernels (F32, channels-last tensors [batch, height, width,
// channels]; a 1-D signal is height = length, width = 1). Shared by the ACE
// decoder and future vocoders and codecs; nothing here is model-specific.
// Host recorders and their parameter packing live in audio_dsp.c.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>
#include <metal_tensor>
#include "mpp_accumulator.h"
using namespace metal;
#ifdef QD_MMA_TILES
#include <metal_simdgroup_matrix>
#endif

#define QA_P constant uint *p [[buffer(15)]]

// ---- Convolution as an implicit GEMM -----------------------------------------
// One kernel covers an ordinary stride-1 convolution (cross-correlation, as in
// MLX/PyTorch conv2d) and a transposed convolution (PyTorch ConvTranspose2d
// semantics) of any stride: output position o = s * i + r of phase r only meets
// kernel taps k = first + s * m, at input position q = i + shift - m
// (transposed), or k = m at q = o - pad + m (ordinary, s = 1). Each grid z is one
// (time, frequency) phase, so no work is spent on the zeros a transposed
// convolution would insert. Weights are [out, kernel_h, kernel_w, in].
// Epilogue: optional per-channel bias, optional residual at the stride-reduced
// resolution (nearest-upsampled by the stride; same shape for s = 1).
//   p0 batch, p1 H_in, p2 W_in, p3 Cin | Cout << 16,
//   p4 KH | KW << 8 | SH << 16 | SW << 24, p5 PH | PW << 8 | flags << 16
//   (1 transposed, 2 bias, 4 residual), p6 H_out, p7 W_out.
// Grid: x = ceil(Cout / 64), y = ceil(rows of the largest phase / 64),
// z = SH * SW; 128 threads.
enum { QA_TILE = 64, QA_K = 16, QA_BS = QA_TILE + 4 };

// Optional M5 tensor path. Each SIMD group computes 16 rows by 64
// channels. Cast only the two matrix operands to half, keeping accumulator,
// bias, residual and output in F32. Cin is divisible by 16 and Cout by 64.
kernel void qa_conv2d_fast(device const float *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device const float *bias [[buffer(2)]],
                          device const float *res [[buffer(3)]],
                          device float *y [[buffer(4)]], QA_P,
                          uint3 g [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint B = p[0], H = p[1], W = p[2];
  const uint Cin = p[3] & 0xffffu, Cout = p[3] >> 16;
  const uint KH = p[4] & 0xffu, KW = (p[4] >> 8) & 0xffu;
  const uint SH = (p[4] >> 16) & 0xffu, SW = p[4] >> 24;
  const uint PH = p[5] & 0xffu, PW = (p[5] >> 8) & 0xffu, flags = p[5] >> 16;
  const uint HO = p[6], WO = p[7];
  const bool transposed = flags & 1u;
  const uint rt = g.z / SW, rf = g.z % SW;
  if (rt >= HO || rf >= WO)
    return;
  const uint HT = (HO - rt + SH - 1) / SH, WT = (WO - rf + SW - 1) / SW;
  const uint M = B * HT * WT;
  const uint row0 = g.y * QA_TILE, col0 = g.x * QA_TILE;
  if (row0 >= M)
    return;

  // Taps of this phase along each axis.
  int shiftT, shiftF, dirT, dirF;
  uint firstT, firstF, stepT, stepF, countT, countF;
  if (transposed) {
    firstT = (rt + PH) % SH, shiftT = int((rt + PH) / SH), stepT = SH, dirT = -1;
    firstF = (rf + PW) % SW, shiftF = int((rf + PW) / SW), stepF = SW, dirF = -1;
    countT = firstT < KH ? (KH - firstT + SH - 1) / SH : 0;
    countF = firstF < KW ? (KW - firstF + SW - 1) / SW : 0;
  } else {
    firstT = firstF = 0, stepT = stepF = 1, dirT = dirF = 1;
    shiftT = -int(PH), shiftF = -int(PW);
    countT = KH, countF = KW;
  }

  uint base = row0 + sg * 16;
  if (base >= M)
    return;
  uint HR = (HO + SH - 1) / SH, WR = (WO + SW - 1) / SW;
#ifdef QD_MMA_TILES
  uint lane = tid & 31u;
  uint2 at = uint2((lane & 8u) / 2u + (lane & 1u) * 2u,
                   ((lane >> 2) & 4u) | ((lane >> 1) & 3u));
  for (uint pass = 0u; pass < 2u; ++pass) {
    uint pbase = base + pass * 8u;
    if (pbase >= M)
      break;
    uint batch[2], t[2], f[2];
    for (uint e = 0u; e < 2u; ++e) {
      uint r = pbase + at.x + e;
      batch[e] = r / (HT * WT);
      t[e] = (r / WT) % HT;
      f[e] = r % WT;
    }
    simdgroup_float8x8 acc[8];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 8u; ++j)
      acc[j] = simdgroup_float8x8(0.0f);
    for (uint mt = 0; mt < countT; ++mt) {
      uint kt = firstT + stepT * mt;
      for (uint mf = 0; mf < countF; ++mf) {
        uint kf = firstF + stepF * mf;
        long off[2];
        for (uint e = 0u; e < 2u; ++e) {
          int qt = int(t[e]) + shiftT + dirT * int(mt);
          int qf = int(f[e]) + shiftF + dirF * int(mf);
          off[e] = batch[e] < B && uint(qt) < H && uint(qf) < W
                       ? long(((ulong(batch[e]) * H + uint(qt)) * W + uint(qf)) * Cin)
                       : -1;
        }
        for (uint k = 0; k < Cin; k += 8u) {
          simdgroup_half8x8 rhs;
          rhs.thread_elements()[0] = off[0] < 0 ? half(0) : half(x[off[0] + k + at.y]);
          rhs.thread_elements()[1] = off[1] < 0 ? half(0) : half(x[off[1] + k + at.y]);
#pragma clang loop unroll(full)
          for (uint j = 0; j < 8u; ++j) {
            uint co = col0 + j * 8u + at.y;
            ulong wi = ((ulong(co) * KH + kt) * KW + kf) * Cin + k + at.x;
            simdgroup_half8x8 lhs;
            lhs.thread_elements()[0] = half(w[wi]);
            lhs.thread_elements()[1] = half(w[wi + 1u]);
            simdgroup_barrier(mem_flags::mem_none);
            simdgroup_multiply_accumulate(acc[j], lhs, rhs, acc[j]);
          }
        }
      }
    }
    for (uint e = 0u; e < 2u; ++e) {
      if (batch[e] >= B)
        continue;
      uint ot = rt + SH * t[e], of = rf + SW * f[e];
      ulong yi = ((ulong(batch[e]) * HO + ot) * WO + of) * Cout;
      ulong si = ((ulong(batch[e]) * HR + t[e]) * WR + f[e]) * Cout;
#pragma clang loop unroll(full)
      for (uint j = 0; j < 8u; ++j) {
        uint co = col0 + j * 8u + at.y;
        float v = acc[j].thread_elements()[e];
        if (flags & 2u)
          v += bias[co];
        if (flags & 4u)
          v += res[si + co];
        y[yi + co] = v;
      }
    }
  }
#else
  using namespace mpp::tensor_ops;
  uint lane = tid & 31, quad = lane >> 2;
  uint dx = ((quad & 2) | (lane & 1)) * 4, dy = (quad & 4) | ((lane >> 1) & 3);
  uint batch[2], t[2], f[2];
  for (uint h = 0; h < 2; h++) {
    uint r = base + dy + 8 * h;
    batch[h] = r / (HT * WT);
    t[h] = (r / WT) % HT;
    f[h] = r % WT;
  }
  constexpr auto spec = matmul2d_descriptor(
      16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  QD_TILE(spec, 16, true) op;
  auto left = op.get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = mpp_accumulator(op, left, right);
  auto acc1 = mpp_accumulator(op, left, right);
  for (uint i = 0; i < 16; ++i) {
    acc0[i] = 0;
    acc1[i] = 0;
  }
  for (uint mt = 0; mt < countT; ++mt) {
    uint kt = firstT + stepT * mt;
    for (uint mf = 0; mf < countF; ++mf) {
      uint kf = firstF + stepF * mf;
      long off[2];
      for (uint h = 0; h < 2; ++h) {
        int qt = int(t[h]) + shiftT + dirT * int(mt);
        int qf = int(f[h]) + shiftF + dirF * int(mf);
        off[h] = batch[h] < B && uint(qt) < H && uint(qf) < W
                     ? long(((ulong(batch[h]) * H + uint(qt)) * W + uint(qf)) * Cin)
                     : -1;
      }
      for (uint k = dx; k < Cin; k += 16) {
#pragma clang loop unroll(full)
        for (uint h = 0; h < 2; ++h) {
          half4 a = off[h] < 0 ? half4(0) :
              half4(*(device const float4 *)(x + off[h] + k));
          for (uint c = 0; c < 4; ++c)
            left[h * 4 + c] = a[c];
        }
#pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
#pragma clang loop unroll(full)
          for (uint h = 0; h < 4; ++h) {
            uint co = col0 + dy + j * 32 + h * 8;
            ulong wi = ((ulong(co) * KH + kt) * KW + kf) * Cin + k;
            half4 b = half4(*(device const float4 *)(w + wi));
            for (uint c = 0; c < 4; ++c)
              right[h * 4 + c] = b[c];
          }
          if (j == 0)
            op.run(left, right, acc0);
          else
            op.run(left, right, acc1);
        }
      }
    }
  }
  for (uint h = 0; h < 2; ++h) {
    if (batch[h] >= B)
      continue;
    uint ot = rt + SH * t[h], of = rf + SW * f[h];
    ulong yi = ((ulong(batch[h]) * HO + ot) * WO + of) * Cout;
    ulong si = ((ulong(batch[h]) * HR + t[h]) * WR + f[h]) * Cout;
#pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      uint co = col0 + dx + j * 16;
      float4 v;
      for (uint c = 0; c < 4; ++c) {
        uint index = (j % 2) * 8 + h * 4 + c;
        v[c] = j < 2 ? acc0[index] : acc1[index];
      }
      if (flags & 2u)
        v += *(device const float4 *)(bias + co);
      if (flags & 4u)
        v += *(device const float4 *)(res + si + co);
      *(device float4 *)(y + yi + co) = v;
    }
  }
#endif
}

kernel void qa_conv2d_f32(device const float *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device const float *bias [[buffer(2)]],
                          device const float *res [[buffer(3)]],
                          device float *y [[buffer(4)]], QA_P,
                          uint3 g [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint B = p[0], H = p[1], W = p[2];
  const uint Cin = p[3] & 0xffffu, Cout = p[3] >> 16;
  const uint KH = p[4] & 0xffu, KW = (p[4] >> 8) & 0xffu;
  const uint SH = (p[4] >> 16) & 0xffu, SW = p[4] >> 24;
  const uint PH = p[5] & 0xffu, PW = (p[5] >> 8) & 0xffu, flags = p[5] >> 16;
  const uint HO = p[6], WO = p[7];
  const bool transposed = flags & 1u;
  const uint rt = g.z / SW, rf = g.z % SW;
  if (rt >= HO || rf >= WO)
    return;
  const uint HT = (HO - rt + SH - 1) / SH, WT = (WO - rf + SW - 1) / SW;
  const uint M = B * HT * WT;
  const uint row0 = g.y * QA_TILE, col0 = g.x * QA_TILE;
  if (row0 >= M)
    return;

  // Taps of this phase along each axis.
  int shiftT, shiftF, dirT, dirF;
  uint firstT, firstF, stepT, stepF, countT, countF;
  if (transposed) {
    firstT = (rt + PH) % SH, shiftT = int((rt + PH) / SH), stepT = SH, dirT = -1;
    firstF = (rf + PW) % SW, shiftF = int((rf + PW) / SW), stepF = SW, dirF = -1;
    countT = firstT < KH ? (KH - firstT + SH - 1) / SH : 0;
    countF = firstF < KW ? (KW - firstF + SW - 1) / SW : 0;
  } else {
    firstT = firstF = 0, stepT = stepF = 1, dirT = dirF = 1;
    shiftT = -int(PH), shiftF = -int(PW);
    countT = KH, countF = KW;
  }

  threadgroup float As[QA_TILE * QA_K];
  threadgroup float Bs[QA_K * QA_BS];
  threadgroup float Cs[QA_TILE * QA_TILE];

  const uint kk = tid % QA_K, lane_row = tid / QA_K; // 8 rows / columns per pass
  int it[8], iff[8], ib[8];
  for (uint j = 0; j < 8; ++j) {
    uint R = row0 + lane_row + 8 * j;
    if (R < M) {
      uint b = R / (HT * WT), rem = R % (HT * WT);
      ib[j] = int(b), it[j] = int(rem / WT), iff[j] = int(rem % WT);
    } else {
      ib[j] = -1, it[j] = iff[j] = 0;
    }
  }

  simdgroup_float8x8 acc[4][4];
  for (uint a = 0; a < 4; ++a)
    for (uint c = 0; c < 4; ++c)
      acc[a][c] = simdgroup_float8x8(0.0f);
  const uint sm = (sg / 2) * 32, sc = (sg % 2) * 32;

  for (uint mt = 0; mt < countT; ++mt) {
    const uint kt = firstT + stepT * mt;
    for (uint mf = 0; mf < countF; ++mf) {
      const uint kf = firstF + stepF * mf;
      int off[8];
      for (uint j = 0; j < 8; ++j) {
        int qt = it[j] + shiftT + dirT * int(mt);
        int qf = iff[j] + shiftF + dirF * int(mf);
        off[j] = (ib[j] >= 0 && qt >= 0 && qt < int(H) && qf >= 0 && qf < int(W))
                     ? ((ib[j] * int(H) + qt) * int(W) + qf) * int(Cin)
                     : -1;
      }
      for (uint c0 = 0; c0 < Cin; c0 += QA_K) {
        const uint ci = c0 + kk;
        const bool inside = ci < Cin;
        for (uint j = 0; j < 8; ++j) {
          As[(lane_row + 8 * j) * QA_K + kk] =
              inside && off[j] >= 0 ? x[off[j] + int(ci)] : 0.0f;
          uint co = col0 + lane_row + 8 * j;
          Bs[kk * QA_BS + lane_row + 8 * j] =
              inside && co < Cout ? w[((ulong(co) * KH + kt) * KW + kf) * Cin + ci]
                                  : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k8 = 0; k8 < QA_K; k8 += 8) {
          simdgroup_float8x8 am[4], bm[4];
          for (uint a = 0; a < 4; ++a)
            simdgroup_load(am[a], As + (sm + 8 * a) * QA_K + k8, QA_K);
          for (uint c = 0; c < 4; ++c)
            simdgroup_load(bm[c], Bs + k8 * QA_BS + sc + 8 * c, QA_BS);
          for (uint a = 0; a < 4; ++a)
            for (uint c = 0; c < 4; ++c)
              simdgroup_multiply_accumulate(acc[a][c], am[a], bm[c], acc[a][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
  for (uint a = 0; a < 4; ++a)
    for (uint c = 0; c < 4; ++c)
      simdgroup_store(acc[a][c], Cs + (sm + 8 * a) * QA_TILE + sc + 8 * c, QA_TILE);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint HR = (HO + SH - 1) / SH, WR = (WO + SW - 1) / SW;
  for (uint e = tid; e < QA_TILE * QA_TILE; e += 128) {
    uint r = e / QA_TILE, c = e % QA_TILE;
    uint R = row0 + r, co = col0 + c;
    if (R >= M || co >= Cout)
      continue;
    uint b = R / (HT * WT), rem = R % (HT * WT);
    uint ot = rt + SH * (rem / WT), of = rf + SW * (rem % WT);
    float v = Cs[e];
    if (flags & 2u)
      v += bias[co];
    if (flags & 4u)
      v += res[((ulong(b) * HR + ot / SH) * WR + of / SW) * Cout + co];
    y[((ulong(b) * HO + ot) * WO + of) * Cout + co] = v;
  }
}

// Ordinary stride-1 convolution with few output channels (Cout <= 8), one
// thread per output position: spectral heads and other narrow projections
// where a 64-wide GEMM tile would idle. Same parameters as qa_conv2d_f32
// (flags bit 1 ignored); grid x = ceil(B * H_out * W_out / 256), 256 threads.
kernel void qa_conv2d_narrow_f32(device const float *x [[buffer(0)]],
                                 device const float *w [[buffer(1)]],
                                 device const float *bias [[buffer(2)]],
                                 device const float *res [[buffer(3)]],
                                 device float *y [[buffer(4)]], QA_P,
                                 uint gid [[thread_position_in_grid]]) {
  const uint B = p[0], H = p[1], W = p[2];
  const uint Cin = p[3] & 0xffffu, Cout = p[3] >> 16;
  const uint KH = p[4] & 0xffu, KW = (p[4] >> 8) & 0xffu;
  const uint PH = p[5] & 0xffu, PW = (p[5] >> 8) & 0xffu, flags = p[5] >> 16;
  const uint HO = p[6], WO = p[7];
  if (gid >= B * HO * WO || Cout > 8)
    return;
  const uint b = gid / (HO * WO), ot = (gid / WO) % HO, of = gid % WO;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint kt = 0; kt < KH; ++kt) {
    int qt = int(ot) - int(PH) + int(kt);
    if (qt < 0 || qt >= int(H))
      continue;
    for (uint kf = 0; kf < KW; ++kf) {
      int qf = int(of) - int(PW) + int(kf);
      if (qf < 0 || qf >= int(W))
        continue;
      device const float *xr = x + ((ulong(b) * H + uint(qt)) * W + uint(qf)) * Cin;
      for (uint co = 0; co < Cout; ++co) {
        device const float *wr = w + ((ulong(co) * KH + kt) * KW + kf) * Cin;
        float s = 0.0f;
        for (uint ci = 0; ci < Cin; ++ci)
          s = fma(xr[ci], wr[ci], s);
        acc[co] += s;
      }
    }
  }
  for (uint co = 0; co < Cout; ++co) {
    float v = acc[co];
    if (flags & 2u)
      v += bias[co];
    if (flags & 4u)
      v += res[ulong(gid) * Cout + co];
    y[ulong(gid) * Cout + co] = v;
  }
}

// ---- Pointwise activations ---------------------------------------------------
// y[i] = f(x[i]) for i < p0 (x may alias y). Parameters index
// (i / p2) % p3: per channel (p2 = 1, p3 = C) or per frequency bin of a
// [.., F, C] map (p2 = C, p3 = F).
//   mode p1: 0 snake (x + b * sin(a * x)^2; a = alpha, b = inverse beta),
//   1 SiLU, 2 GELU (tanh approximation), 3 tanh, 4 leaky ReLU (slope p4 as
//   float bits), 5 ELU (alpha p4).
enum { QA_SNAKE = 0, QA_SILU = 1, QA_GELU_TANH = 2, QA_TANH = 3, QA_LEAKY = 4, QA_ELU = 5 };

kernel void qa_activation_f32(device const float *x [[buffer(0)]],
                              device const float *alpha [[buffer(1)]],
                              device const float *beta [[buffer(2)]],
                              device float *y [[buffer(3)]], QA_P,
                              uint gid [[thread_position_in_grid]]) {
  if (gid >= p[0])
    return;
  float v = x[gid], out;
  switch (p[1]) {
  case QA_SNAKE: {
    uint k = (gid / p[2]) % p[3];
    float s = sin(v * alpha[k]);
    out = v + beta[k] * (s * s);
    break;
  }
  case QA_SILU:
    out = v / (1.0f + exp(-v));
    break;
  case QA_GELU_TANH:
    out = 0.5f * v * (1.0f + precise::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    break;
  case QA_TANH:
    out = precise::tanh(v);
    break;
  case QA_LEAKY:
    out = v >= 0.0f ? v : v * as_type<float>(p[4]);
    break;
  default:
    out = v > 0.0f ? v : as_type<float>(p[4]) * (exp(v) - 1.0f);
    break;
  }
  y[gid] = out;
}

// ---- Layout -----------------------------------------------------------------
// [A, B, C, D] -> [A, C, B, D] (D contiguous): channel groups to frequency bins,
// stacked channel halves to batch, interleaved to planar. p0..p3 = A, B, C, D.
// One thread per element; grid x = ceil(total / 256), 256 threads.
kernel void qa_swap_axes_f32(device const float *x [[buffer(0)]],
                             device float *y [[buffer(1)]], QA_P,
                             uint gid [[thread_position_in_grid]]) {
  const uint A = p[0], Bn = p[1], C = p[2], D = p[3];
  const ulong total = ulong(A) * Bn * C * D;
  if (gid >= total)
    return;
  uint d = gid % D, rest = gid / D;
  uint c = rest % C;
  rest /= C;
  uint b = rest % Bn, a = rest / Bn;
  y[((ulong(a) * C + c) * Bn + b) * D + d] = x[gid];
}
