// MSL 4.1 can retain the local address space in decltype(operand).
// Deduce the unqualified operand types from references for MPP.
#ifndef QUENCH_MPP_ACCUMULATOR_H
#define QUENCH_MPP_ACCUMULATOR_H
template <class Op, class L, class R>
inline auto mpp_accumulator(thread Op &op, thread L &, thread R &) {
  return op.template get_destination_cooperative_tensor<L, R, float>();
}

// The handwritten tile loaders use a logical 2x4 patch per lane and 16x16
// blocks. Never index an opaque cooperative tensor in the fallback. Invert
// that logical mapping and exchange FP32 values within the SIMD group.
#ifdef QD_PORTABLE_TILES
#ifdef QD_MMA_TILES
#include <metal_simdgroup_matrix>
#endif
template <unsigned K, bool Transposed, class Descriptor> struct qd_simd_tile {
  template <class A, class B, class C>
  metal::array<A, K / 2> get_left_input_cooperative_tensor() { return {}; }
  template <class A, class B, class C>
  metal::array<B, K> get_right_input_cooperative_tensor() { return {}; }
  template <class A, class B, class C>
  metal::array<C, 16> get_destination_cooperative_tensor() { return {}; }

  static unsigned short owner(unsigned y, unsigned x) {
    return (unsigned short)(((y & 4) << 2) | (x & 8) | ((y & 3) << 1) | ((x >> 2) & 1));
  }

#ifdef QD_MMA_TILES
  // Quench loaders supply four consecutive columns. An 8x8 SIMD matrix
  // owns two per lane in the ordering also used by delta_gate_partials.
  static void put(thread metal::simdgroup_float8x8 &m, metal::float2 v) {
    m.thread_elements()[0] = v.x;
    m.thread_elements()[1] = v.y;
  }
  static metal::float2 get(thread metal::simdgroup_float8x8 &m) {
    return metal::float2(m.thread_elements()[0], m.thread_elements()[1]);
  }

  template <class V>
  static metal::float2 pair(thread V &v, unsigned base, unsigned tile, unsigned lane) {
    unsigned src = (lane & ~9u) | ((lane >> 3) & 1) | (8 * (tile & 1));
    auto q = metal::simd_shuffle(metal::float4(float(v[base]), float(v[base+1]),
                                              float(v[base+2]), float(v[base+3])), (ushort)src);
    return (lane & 1) ? q.zw : q.xy;
  }

  template <class A, class B, class C>
  __attribute__((always_inline)) void run(thread A &a, thread B &b, thread C &c) {
    unsigned lane = metal::simd_prefix_exclusive_sum(1u);
    unsigned y = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    unsigned x = (lane & 8) / 2 + (lane & 1) * 2;
    metal::simdgroup_float8x8 acc[2][4];
#pragma clang loop unroll(full)
    for (unsigned r = 0; r < 2; ++r)
#pragma clang loop unroll(full)
      for (unsigned t = 0; t < 4; ++t)
        put(acc[r][t], pair(c, (t / 2) * 8 + r * 4, t, lane));
#pragma clang loop unroll(full)
    for (unsigned k = 0; k < K / 8; ++k) {
      metal::simdgroup_float8x8 lhs[2], rhs[4];
#pragma clang loop unroll(full)
      for (unsigned r = 0; r < 2; ++r)
        put(lhs[r], pair(a, (k / 2) * 8 + r * 4, k, lane));
#pragma clang loop unroll(full)
      for (unsigned t = 0; t < 4; ++t) {
        unsigned i = (k / 2) * 16 + (t / 2) * 8;
        if (Transposed) {
          i += (t & 1) * 4;
          auto block = metal::float4(float(b[i]), float(b[i+1]), float(b[i+2]), float(b[i+3]));
#pragma clang loop unroll(full)
          for (unsigned j = 0; j < 2; ++j) {
            auto q = metal::simd_shuffle(block, owner(x+j, y + 8 * k));
            rhs[t].thread_elements()[j] = q[y & 3];
          }
        } else {
          put(rhs[t], pair(b, i + (k & 1) * 4, t, lane));
        }
      }
      metal::simdgroup_barrier(metal::mem_flags::mem_none);
#pragma clang loop unroll(full)
      for (unsigned r = 0; r < 2; ++r)
#pragma clang loop unroll(full)
        for (unsigned t = 0; t < 4; ++t)
          metal::simdgroup_multiply_accumulate(acc[r][t], lhs[r], rhs[t], acc[r][t]);
    }
#pragma clang loop unroll(full)
    for (unsigned r = 0; r < 2; ++r)
#pragma clang loop unroll(full)
      for (unsigned t = 0; t < 2; ++t)
#pragma clang loop unroll(full)
        for (unsigned j = 0; j < 2; ++j) {
          unsigned src = (lane & ~9u) | ((lane & 1) << 3) | j;
          auto lo = metal::simd_shuffle(get(acc[r][2*t]), (ushort)src);
          auto hi = metal::simd_shuffle(get(acc[r][2*t+1]), (ushort)src);
          auto result = (lane & 8) ? hi : lo;
          unsigned i = t * 8 + r * 4 + j * 2;
          c[i] = result.x;
          c[i+1] = result.y;
        }
  }
#else
  template <class A, class B, class C>
  __attribute__((always_inline)) void run(thread A &a, thread B &b, thread C &c) {
    unsigned lane = metal::simd_prefix_exclusive_sum(1u);
    unsigned y = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    unsigned x = (((lane >> 2) & 2) | (lane & 1)) * 4;
#pragma clang loop unroll(full)
    for (unsigned k = 0; k < K; ++k) {
      unsigned ai = (k / 16) * 8 + k % 4;
      float a0 = metal::simd_shuffle(float(a[ai]), owner(y, k));
      float a1 = metal::simd_shuffle(float(a[ai + 4]), owner(y, k));
#pragma clang loop unroll(full)
      for (unsigned j = 0; j < 8; ++j) {
        unsigned col = x + 16 * (j / 4) + j % 4;
        float rhs;
        if (Transposed) {
          unsigned i = (k / 16) * 16 + (j / 4) * 8 + k % 4;
          float lo = metal::simd_shuffle(float(b[i]), owner(col, k));
          float hi = metal::simd_shuffle(float(b[i + 4]), owner(col, k));
          rhs = (col & 8) ? hi : lo;
        } else {
          unsigned i = (k / 16) * 16 + (j / 4) * 8 + ((k / 8) & 1) * 4 + j % 4;
          rhs = metal::simd_shuffle(float(b[i]), owner(k, col));
        }
        unsigned pos = (j / 4) * 8 + j % 4;
        c[pos] = metal::fma(a0, rhs, c[pos]);
        c[pos + 4] = metal::fma(a1, rhs, c[pos + 4]);
      }
    }
  }
#endif
};
#define QD_TILE(spec, k, transposed) qd_simd_tile<k, transposed, decltype(spec)>
#else
#define QD_TILE(spec, k, transposed) matmul2d<spec, execution_simdgroup>
#endif

#endif
