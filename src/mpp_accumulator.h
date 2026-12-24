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
};
#define QD_TILE(spec, k, transposed) qd_simd_tile<k, transposed, decltype(spec)>
#else
#define QD_TILE(spec, k, transposed) matmul2d<spec, execution_simdgroup>
#endif

#endif
