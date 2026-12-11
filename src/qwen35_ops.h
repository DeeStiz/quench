// Reusable Qwen3.5 hybrid-block ops (src/qwen35_ops.metal): the kernels'
// signature table and one emit helper per op. The helpers record qd_op
// dispatches with explicit buffer handles into a q35_graph; callers own
// buffer allocation, submission and barrier planning (qd_plan_ops), so any
// adapter or component (the Qwen3.5 LM, a drafter, a DiT tower or text
// encoder) can compose them.
//
// Shapes are parameters: head counts, head dimensions (attention D <= 256,
// % 32; GatedDeltaNet Dk <= 256, % 32; Dv % 4), rotary width, conv kernel
// (<= 8). Linear layers use quant_bf16_linear_small (src/quant_decode.metal):
// BF16 weights with 8-byte aligned rows and K % 8 == 0.
#ifndef QUENCH_QWEN35_OPS_H
#define QUENCH_QWEN35_OPS_H

#include "decode_graph.h"

#include <stddef.h>
#include <stdint.h>

// Register the q35_* signatures with qd_register_signatures (idempotent).
int q35_ops_register(void);
// The signature table and the kernels the helpers can emit (for pipeline
// precompilation); *count receives the length.
const qd_signature *q35_ops_signatures(uint32_t *count);
const char *const *q35_ops_kernels(uint32_t *count);

typedef struct {
  qd_op *ops;
  uint32_t count, max;
  int failed;
  char *error;
  size_t error_size;
} q35_graph;

void q35_emit(q35_graph *g, const char *kernel, const uint32_t *buffers,
              uint32_t nbuf, const uint32_t *params, uint32_t nparam,
              uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width);

uint32_t q35_f32_bits(float v);
uint16_t q35_bf16_bits(float v); // round to nearest even
float q35_bf16_round(float v);

// RMSNorm flags.
enum { Q35_NORM_OFFSET = 1u, Q35_NORM_NO_WEIGHT = 2u };

// out[r] = table[ids[r]] (BF16 rows of width H).
void q35_op_embed(q35_graph *g, uint32_t ids, uint32_t table, uint32_t out,
                  uint32_t H, uint32_t rows);
// y[M, N] = x[M, K] . W[N, K]^T.
void q35_op_linear(q35_graph *g, uint32_t x, uint32_t w, uint32_t y,
                   uint32_t K, uint32_t N, uint32_t M);
// y[r * y_row + y_col + n] = x[r] . W[w_row + n] for n < N (same bits as
// q35_op_linear for those rows).
void q35_op_linear_range(q35_graph *g, uint32_t x, uint32_t w, uint32_t y,
                         uint32_t K, uint32_t N, uint32_t M, uint32_t w_row,
                         uint32_t y_row, uint32_t y_col);
// RMSNorm of `vectors` vectors of n values; vector v is head v % heads of
// row v / heads at x + row * in_row + head * in_head (elements), written at
// out + row * out_row + head * out_head.
void q35_op_rmsnorm(q35_graph *g, uint32_t x, uint32_t w, uint32_t out,
                    uint32_t n, float eps, uint32_t flags, uint32_t vectors,
                    uint32_t heads, uint32_t in_row, uint32_t in_head,
                    uint32_t out_row, uint32_t out_head);
// sum = x + r (+ r2 when r2 is nonzero); normed = rmsnorm(sum, w) when
// normed is nonzero. dummy stands in for absent buffers.
void q35_op_add_rmsnorm(q35_graph *g, uint32_t x, uint32_t r, uint32_t r2,
                        uint32_t w, uint32_t sum, uint32_t normed,
                        uint32_t dummy, uint32_t H, float eps, uint32_t flags,
                        uint32_t rows);
// In-place rotary embedding of the first rot channels of each head at
// positions pos0 + row.
void q35_op_rope(q35_graph *g, uint32_t x, uint32_t heads,
                 uint32_t head_stride, uint32_t row_stride, uint32_t rot,
                 uint32_t pos0, float theta, uint32_t rows);
void q35_op_kv_append(q35_graph *g, uint32_t k, uint32_t v, uint32_t k_cache,
                      uint32_t v_cache, uint32_t start, uint32_t cap,
                      uint32_t kv_heads, uint32_t D, uint32_t rows);
// kv_len 0: causal at positions pos0 + row; else bidirectional over kv_len
// keys.
void q35_op_attention(q35_graph *g, uint32_t q, uint32_t k_cache,
                      uint32_t v_cache, uint32_t out, uint32_t pos0,
                      uint32_t rows, uint32_t cap, uint32_t heads,
                      uint32_t kv_heads, uint32_t D, float scale,
                      uint32_t kv_len);
void q35_op_gate_mul(q35_graph *g, uint32_t a, uint32_t gate, uint32_t y,
                     uint32_t width, uint32_t D, uint32_t g_row,
                     uint32_t g_head, uint32_t g_off, uint32_t rows);
void q35_op_swiglu(q35_graph *g, uint32_t gate, uint32_t up, uint32_t y,
                   uint32_t count);
void q35_op_conv_silu(q35_graph *g, uint32_t x, uint32_t w, uint32_t state,
                      uint32_t y, uint32_t rows, uint32_t C, uint32_t K,
                      uint32_t x_row);
void q35_op_gdn_recur(q35_graph *g, uint32_t conv, uint32_t a, uint32_t b,
                      uint32_t a_log, uint32_t dt_bias, uint32_t state,
                      uint32_t y, uint32_t rows, uint32_t Hk, uint32_t Hv,
                      uint32_t Dk, uint32_t Dv, uint32_t x_row, float eps);
void q35_op_gated_rmsnorm(q35_graph *g, uint32_t y, uint32_t z, uint32_t w,
                          uint32_t out, uint32_t Dv, float eps, uint32_t heads,
                          uint32_t z_row, uint32_t rows);
void q35_op_loop_boundary(q35_graph *g, uint32_t h, uint32_t proj,
                          uint32_t write, uint32_t initial, uint32_t scale,
                          uint32_t decay, uint32_t out, uint32_t H, int first,
                          int ortho, uint32_t pos0, float eps, uint32_t rows);
// Greedy ID over V logits into token[0]: allow (bitmap, nonzero handle) and
// an optional inclusive block range [lo, hi] (block 0 for none). pairs must
// hold (V + 4095) / 4096 uint2 entries.
void q35_op_argmax(q35_graph *g, uint32_t logits, uint32_t allow,
                   uint32_t pairs, uint32_t token, uint32_t dummy, uint32_t V,
                   int block, uint32_t lo, uint32_t hi);
void q35_op_copy(q35_graph *g, uint32_t src, uint32_t dst, uint32_t count,
                 uint32_t src_off, uint32_t dst_off);

enum { Q35_ARGMAX_SPAN = 4096 };

#endif
