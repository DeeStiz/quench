// Decode ops (src/step_ops.metal): the signature table and one
// emit helper per kernel, for one-row steps and copied-draft verify blocks.
// src/qwen35_forward.c composes them.
//
// A residual row travels as three buffers: x (BF16 [rows, H]), and for the
// norm that reads it next, scaled (x times that norm's weight) and squares
// (F32 [rows, H / 16] sums of squares of x). verify picks the kernels for up
// to QD_STEP_ROWS rows, whose rows have the bits of the one-row kernels.
#ifndef QUENCH_STEP_OPS_H
#define QUENCH_STEP_OPS_H

#include "layer_ops.h"

enum { QD_STEP_ROWS = 8, QD_STEP_SPAN = 16 };

// MLX Q4 with BF16 tables. step_dots repeats the last row up to the kernel's
// fixed width. Even a one-row verify needs the block's rollback writes.
#define QD_STEP_Q4_KERNEL(NAME, VERIFY, ROWS)                                                      \
  (!(VERIFY)       ? NAME "_q4"                                                                    \
   : (ROWS) <= 2u  ? NAME "_q4_rows2"                                                              \
   : (ROWS) <= 4u  ? NAME "_q4_rows4"                                                              \
                   : NAME "_q4_rows")
#define QD_STEP_Q4_SIGNATURES(NAME, COUNT, WRITES)                                                 \
  {NAME "_q4", COUNT, WRITES, 0}, {NAME "_q4_rows", COUNT, WRITES, 0},                             \
      {NAME "_q4_rows2", COUNT, WRITES, 0}, {NAME "_q4_rows4", COUNT, WRITES, 0}

int qd_step_register(void);
const qd_signature *qd_step_signatures(uint32_t *count);

typedef struct {
  uint32_t x, scaled, squares, H, rows;
  uint32_t offset; // norm weights are stored minus one
  float eps;
  int verify;
  int f16; // scales and biases are F16, not BF16; no convolution takes them
  uint32_t norm; // BF16 weight that produced scaled, while x is still its input
  int has_norm;
} qd_step;

// scaled and squares of x for the norm with weight w.
void qd_step_norm(qd_graph *g, qd_step *s, uint32_t w);
// y[rows, N] = norm(x) . W^T.
void qd_step_project(qd_graph *g, const qd_step *s, qd_matrix w, uint32_t y, uint32_t N);
// Terminal projection only. May consume the partial sums in place.
void qd_step_head(qd_graph *g, const qd_step *s, qd_matrix w, uint32_t y, uint32_t N, int tuned);
// y[rows, N] = silu(norm(x) . gate^T) * (norm(x) . up^T).
void qd_step_glu(qd_graph *g, const qd_step *s, qd_matrix gate, qd_matrix up, uint32_t y,
                 uint32_t N);
// x += in[rows, K] . W^T, then with normed, scaled and squares for the norm
// with weight next.
void qd_step_residual(qd_graph *g, qd_step *s, uint32_t in, qd_matrix w, uint32_t K,
                      int normed, uint32_t next);
// y[rows, C] = silu(causal conv(norm(x) . W^T)), moving the window in state.
// A verify block also stores the projected rows in save.
void qd_step_conv(qd_graph *g, const qd_step *s, qd_matrix w, uint32_t taps, uint32_t state,
                  uint32_t y, uint32_t save, uint32_t C, uint32_t T);
// The GatedDeltaNet recurrence and its gated norm (Dk = Dv = 128).
void qd_step_recur(qd_graph *g, uint32_t conv, uint32_t a, uint32_t b, uint32_t z,
                   uint32_t a_log, uint32_t dt_bias, uint32_t w, uint32_t state, uint32_t out,
                   uint32_t rows, uint32_t Hk, uint32_t Hv, float qk_eps, float eps);
// Query and key norms, rotary embedding and cache append (head size 256).
// positions: packed image positions, or 0 to rotate by pos0 + row.
void qd_step_heads(qd_graph *g, const qd_step *s, uint32_t qp, uint32_t k, uint32_t v,
                   uint32_t q_norm, uint32_t k_norm, uint32_t positions, uint32_t q,
                   uint32_t k_cache, uint32_t v_cache, uint32_t heads, uint32_t kv_heads,
                   uint32_t pos0, uint32_t cap, float theta);
// Attention of 2, 4, 6 or 8 query heads per key/value head, through rec
// (qd_step_record_bytes), with the output gate of qp.
uint64_t qd_step_record_bytes(uint32_t rows, uint32_t heads, uint32_t kv_heads);
uint64_t qd_step_record_bytes_for(uint32_t rows, uint32_t heads, uint32_t kv_heads,
                                  uint32_t gpu_cores);
void qd_step_attention(qd_graph *g, uint32_t q, uint32_t k_cache, uint32_t v_cache, uint32_t rec,
                       uint32_t qp, uint32_t out, uint32_t pos0, uint32_t rows, uint32_t cap,
                       uint32_t heads, uint32_t kv_heads, float scale);
void qd_step_attention_for(qd_graph *g, uint32_t q, uint32_t k_cache, uint32_t v_cache,
                           uint32_t rec, uint32_t qp, uint32_t out, uint32_t pos0, uint32_t rows,
                           uint32_t cap, uint32_t heads, uint32_t kv_heads, float scale,
                           uint32_t gpu_cores);

#endif
