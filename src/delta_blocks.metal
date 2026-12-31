// The Gated DeltaNet prompt scan in blocks of 16 tokens, on the matrix units.
//
// A value head has a 128 x 128 FP32 state S. A token decays it, corrects it
// towards its value and reads it:
//
//   S = g S,   e = b (v - S k),   S = S + e k^T,   y = S q.
//
// Over a block that starts from S0, with G_t the decays up to token t, a token
// needs S0 k_t and S0 q_t, and what the tokens before it wrote. With
// r_t = b_t (v_t - G_t S0 k_t) those writes are linear in r, and their
// coefficients come from keys, queries, decays and gates alone:
//
//   y_t = G_t S0 q_t + sum_j r_j D_tj,   S = G S0 + sum_i (sum_j r_j F_ij) k_i^T.
//
// delta_blocks_solve finds D and F of every block at once. delta_blocks_scan
// then walks the blocks with two products to read the state, two small ones and
// one to update it. The state stays FP32. What a product reads is rounded to
// BF16, as the keys, queries and values themselves already are.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

typedef bfloat B;
typedef vec<bfloat, 4> B4;

#define UNROLL _Pragma("clang loop unroll(full)")

constant int BLOCK = 16;   // tokens
constant int KEY = 128;    // inputs of a key, a query or a state row
constant int ROW = 8192;   // values between two tokens: 16 queries, 16 keys, 32 values
constant uint VALUES = 16; // state rows of a SIMD group

struct DeltaBlock {
  B read[16][16];   // D[t][j]
  B write[16][16];  // F[i][j]
  float decay[16];  // G_t
  float gate[16];   // b_t
};

typedef tensor<device B, extents<int, KEY, BLOCK>, tensor_inline> tokens;
inline tokens token_rows(device const B *first) {
  return tokens((device B *)first, extents<int, KEY, BLOCK>(), array<int, 2>{1, ROW});
}

// p: blocks. Grid (16 key heads, blocks, 1), width 32. Lane j + 16 v finds what
// r_j adds under value head v of the pair that shares the keys.
kernel void delta_blocks_solve(device const B *qkv, device const float2 *decay_gate,
                               device DeltaBlock *out,
                               uint3 g [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float key_key[16][16], query_key[16][16];
  const uint start = g.y * BLOCK, j = lane & 15, head = g.x * 2 + (lane >> 4);
  device const B *q = qkv + ulong(start) * ROW + g.x * KEY;
  constexpr auto d = matmul2d_descriptor(BLOCK, BLOCK, KEY, false, true);
  matmul2d<d, execution_simdgroup> op;
  typedef tensor<threadgroup float, extents<int, BLOCK, BLOCK>, tensor_inline> gram;
  auto keys = token_rows(q + 2048), queries = token_rows(q);
  gram kk(&key_key[0][0], extents<int, BLOCK, BLOCK>()), qk(&query_key[0][0], extents<int, BLOCK, BLOCK>());
  op.run(keys, keys, kk);
  op.run(queries, keys, qk);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device DeltaBlock &to = out[g.y * 32 + head];
  float wrote[16]; // r_j's part of e_i, decayed to the current token
  float total = 1.0f;
  UNROLL for (uint i = 0; i < 16; ++i)
    wrote[i] = 0;
  for (uint t = 0; t < 16; ++t) {
    const float2 dg = decay_gate[(start + t) * 32 + head];
    total *= dg.x;
    float seen = 0, y = 0;
    UNROLL for (uint i = 0; i < 16; ++i) {
      wrote[i] *= dg.x;
      seen = fma(wrote[i], i < t ? key_key[t][i] : 0.0f, seen);
    }
    const float own = (t == j ? 1.0f : 0.0f) - dg.y * seen;
    UNROLL for (uint i = 0; i < 16; ++i) {
      if (i == t)
        wrote[i] = own;
      y = fma(wrote[i], i <= t ? query_key[t][i] : 0.0f, y);
    }
    to.read[t][j] = B(y);
    if (t == j) {
      to.decay[t] = total;
      to.gate[t] = dg.y;
    }
  }
  UNROLL for (uint i = 0; i < 16; ++i)
    to.write[i][j] = B(wrote[i]);
}

// MSL 4.1 can keep the address space in decltype(from), which the operation then
// refuses. A reference gives it the plain type, as in src/mpp_accumulator.h.
template <typename L, typename Op, typename R> inline auto state_sums(thread Op &op, thread R &) {
  return op.template get_destination_cooperative_tensor<L, R, float>();
}

// p: blocks. Grid (128 / 16 state rows, 32 heads, 1), width 32. Matrices are
// tokens or keys by state rows, so a lane has four neighbouring values.
kernel void delta_blocks_scan(device const B *qkv, device const DeltaBlock *blocks,
                              device const float *prior, device float *next, device B *out,
                              constant uint *p [[buffer(15)]],
                              uint3 g [[threadgroup_position_in_grid]]) {
  const uint head = g.y, first = g.x * VALUES;
  typedef tensor<device B, extents<int, BLOCK, BLOCK>, tensor_inline> small;
  constexpr auto dr = matmul2d_descriptor(BLOCK, int(VALUES), KEY);
  constexpr auto dm = matmul2d_descriptor(BLOCK, int(VALUES), BLOCK);
  constexpr auto dw = matmul2d_descriptor(KEY, int(VALUES), BLOCK, true, false, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dr, execution_simdgroup> read;
  matmul2d<dm, execution_simdgroup> mix;
  matmul2d<dw, execution_simdgroup> write;
  auto from = read.get_right_input_cooperative_tensor<B, B, float>();
  auto sk = state_sums<tokens>(read, from);
  auto sq = state_sums<tokens>(read, from);
  auto rest = mix.get_right_input_cooperative_tensor<B, B, float>();
  auto ry = state_sums<small>(mix, rest);
  auto re = state_sums<small>(mix, rest);
  auto wrote = write.get_right_input_cooperative_tensor<B, B, float>();
  auto state = state_sums<tokens>(write, wrote);
  constexpr uint CELLS = KEY * VALUES / 32, PART = BLOCK * VALUES / 32;

  ushort2 cell[CELLS], at[PART];
  UNROLL for (uint i = 0; i < CELLS; ++i) {
    auto c = state.get_multidimensional_index(i);
    cell[i] = ushort2(c[0], c[1]);
    state[i] = prior[((head * 128 + first + cell[i].x) * 128) + cell[i].y];
  }
  UNROLL for (uint i = 0; i < PART; ++i) {
    auto c = sk.get_multidimensional_index(i);
    at[i] = ushort2(c[0], c[1]);
  }
  for (uint b = 0; b < p[0]; ++b) {
    device const B *q = qkv + ulong(b) * (BLOCK * ROW) + (head / 2) * KEY;
    device const B *v = qkv + ulong(b) * (BLOCK * ROW) + 4096 + head * 128 + first;
    device const DeltaBlock &s = blocks[b * 32 + head];
    auto keys = token_rows(q + 2048), queries = token_rows(q);
    UNROLL for (uint i = 0; i < CELLS; ++i)
      from[i] = B(state[i]);
    read.run(keys, from, sk);
    read.run(queries, from, sq);
    UNROLL for (uint i = 0; i < PART; ++i) {
      const uint t = at[i].y;
      rest[i] = B(s.gate[t] * (float(v[t * ROW + at[i].x]) - s.decay[t] * sk[i]));
    }
    small D((device B *)&s.read[0][0], extents<int, BLOCK, BLOCK>());
    small F((device B *)&s.write[0][0], extents<int, BLOCK, BLOCK>());
    mix.run(D, rest, ry);
    mix.run(F, rest, re);
    device B *y = out + ulong(b) * (BLOCK * 4096) + head * 128 + first;
    UNROLL for (uint i = 0; i < PART; ++i) {
      const uint t = at[i].y;
      y[t * 4096 + at[i].x] = B(fma(s.decay[t], sq[i], ry[i]));
      wrote[i] = B(re[i]);
    }
    const float decay = s.decay[BLOCK - 1];
    UNROLL for (uint i = 0; i < CELLS; ++i)
      state[i] *= decay;
    write.run(keys, wrote, state);
  }
  UNROLL for (uint i = 0; i < CELLS; ++i)
    next[((head * 128 + first + cell[i].x) * 128) + cell[i].y] = state[i];
}
