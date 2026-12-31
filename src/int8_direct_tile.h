#ifndef QUENCH_INT8_DIRECT_TILE_H
#define QUENCH_INT8_DIRECT_TILE_H
// The product of 64 coded rows and 64 outputs of an 8-bit weight matrix, whose
// codes the matrix units read from the checkpoint (src/int8_direct.metal).
// Include this after defining B and B4.

#define UNROLL _Pragma("clang loop unroll(full)")

typedef tensor<device uchar, dextents<int, 2>, tensor_inline> direct_bytes;
constant constexpr auto DIRECT_TILE = matmul2d_descriptor(64, 64, 64, false, true, false,
                                                          matmul2d_descriptor::mode::multiply);

// A thread's eight runs of four outputs. Runs 2j and 2j + 1 are eight rows
// apart, runs 0 and 2 are 32 columns apart, and 0 and 4 are 32 rows apart.
struct DirectRuns {
  uint row[4], col[2];
  uint r(uint i) const { return row[(i & 1) + (i >> 2) * 2]; }
  uint c(uint i) const { return col[i >> 1 & 1]; }
};
inline DirectRuns direct_runs() {
  matmul2d<DIRECT_TILE, execution_simdgroups<4>> op;
  auto c = op.get_destination_cooperative_tensor<direct_bytes, direct_bytes, int>();
  auto a = c.get_multidimensional_index(ushort(0)), b = c.get_multidimensional_index(ushort(4)),
       d = c.get_multidimensional_index(ushort(16)), e = c.get_multidimensional_index(ushort(20)),
       f = c.get_multidimensional_index(ushort(8));
  return {{uint(a[1]), uint(b[1]), uint(d[1]), uint(e[1])}, {uint(a[0]), uint(f[0])}};
}

// total[i] = the outputs of run i of the tile at (row, col). codes holds ROWS
// rows of K inputs, and columns the tables of int8_direct_columns for N outputs.
inline void direct_tile(device const uchar *codes, device const uchar *w,
                        device const float4 *columns, device const float2 *steps, int K, int N,
                        int ROWS, int row, int col, DirectRuns at, thread float4 (&total)[8]) {
  matmul2d<DIRECT_TILE, execution_simdgroups<4>> op;
  auto c = op.get_destination_cooperative_tensor<direct_bytes, direct_bytes, int>();
  direct_bytes a((device uchar *)codes, dextents<int, 2>(K, ROWS));
  direct_bytes b((device uchar *)w, dextents<int, 2>(K, N));
  UNROLL for (uint i = 0; i < 8; ++i)
    total[i] = 0;
  for (int k = 0; k < K / 64; ++k) {
    auto left = a.slice<64, 64>(k * 64, row);
    auto right = b.slice<64, 64>(k * 64, col);
    op.run(left, right, c);
    device const float4 *t = columns + k * 3 * (N / 4) + col / 4;
    float4 s[2], A[2], z[2];
    UNROLL for (uint h = 0; h < 2; ++h) {
      s[h] = t[at.col[h] / 4];
      A[h] = t[N / 4 + at.col[h] / 4];
      z[h] = t[N / 2 + at.col[h] / 4];
    }
    float2 e[4];
    UNROLL for (uint i = 0; i < 4; ++i)
      e[i] = steps[k * ROWS + row + at.row[i]];
    UNROLL for (uint i = 0; i < 8; ++i) {
      const uint q = (i & 1) + (i >> 2) * 2, h = i >> 1 & 1;
      const float4 v = float4(int4(c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]));
      total[i] = fma(float4(e[q].x), fma(s[h], v, A[h]), fma(z[h], float4(e[q].y), total[i]));
    }
  }
}

// The symmetric codes of eight neighbouring inputs, of a block of 64 that
// eight lanes share. sum is the lane's own.
struct DirectCodes {
  int4 a, b;
  float step;
  int sum;
};
inline DirectCodes direct_codes(float4 a, float4 b) {
  float4 hi = max(abs(a), abs(b));
  float most = max(max(hi.x, hi.y), max(hi.z, hi.w));
  UNROLL for (uint s = 1; s < 8; s *= 2)
    most = max(most, simd_shuffle_xor(most, s));
  DirectCodes c;
  c.step = max(most * (1.0f / 127.0f), 0x1p-120f);
  float inverse = precise::divide(1.0f, c.step);
  c.a = int4(clamp(rint(a * inverse), -127.0f, 127.0f));
  c.b = int4(clamp(rint(b * inverse), -127.0f, 127.0f));
  int4 sum = c.a + c.b;
  c.sum = sum.x + sum.y + sum.z + sum.w;
  UNROLL for (uint s = 1; s < 8; s *= 2)
    c.sum += simd_shuffle_xor(c.sum, s);
  return c;
}
inline uint2 direct_unsigned(DirectCodes c) {
  return uint2(as_type<uint>(uchar4(c.a + 128)), as_type<uint>(uchar4(c.b + 128)));
}

#endif
