// Layer op helpers; see layer_ops.h.
#include "layer_ops.h"
#include "affine_format.h"
#include "checkpoint.h"
#include "kv_cache.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define BIT(n) (1u << (n))

// Slot counts and writable slots, as declared in src/layer_ops.metal
// (tests/qwen35_signature_test.py checks this table against the source).
static const qd_signature q35_signatures[] = {
    {"q35_affine_embed", 5, BIT(4), 0},
    {"q35_affine_linear", 5, BIT(4), 0},
    {"q35_embed", 3, BIT(2), 0},
    {"q35_rmsnorm", 3, BIT(2), 0},
    {"q35_add_rmsnorm", 6, BIT(4) | BIT(5), 0},
    {"q35_rope", 1, BIT(0), 0},
    {"q35_mrope", 2, BIT(0), 0},
    {"q35_kv_append", 4, BIT(2) | BIT(3), 0},
    {"q35_attention", 4, BIT(3), 0},
    {"q35_kv_append_q4", 4, BIT(2) | BIT(3), 0},
    {"q35_attention_q4", 4, BIT(3), 0},
    {"q35_kv_append_q8", 4, BIT(2) | BIT(3), 0},
    {"q35_attention_q8", 4, BIT(3), 0},
    {"q35_kv_append_k8v4", 4, BIT(2) | BIT(3), 0},
    {"q35_attention_k8v4", 4, BIT(3), 0},
    {"q35_gate_mul", 3, BIT(2), 0},
    {"q35_swiglu", 3, BIT(2), 0},
    {"q35_conv_silu", 4, BIT(2) | BIT(3), 0},
    {"q35_conv_silu_prefill4", 4, BIT(2) | BIT(3), 0},
    {"q35_gdn_recur", 7, BIT(5) | BIT(6), 0},
    {"q35_gdn_prepare", 6, BIT(0) | BIT(5), 0},
    {"q35_gdn_prefill", 4, BIT(2) | BIT(3), 0},
    {"q35_gdn_prefill_4", 4, BIT(2) | BIT(3), 0},
    {"q35_gated_rmsnorm", 4, BIT(3), 0},
    {"q35_lr_save", 3, BIT(1) | BIT(2), 0},
    {"q35_lr_down", 5, BIT(4), 0},
    {"q35_lr_up", 4, BIT(3), 0},
    {"q35_lr_mix", 7, BIT(6), 0},
    {"q35_loop_boundary", 7, BIT(2) | BIT(6), 0},
    {"q35_linear_range", 3, BIT(2), 0},
    {"q35_argmax", 4, BIT(2) | BIT(3), 0},
    {"q35_copy", 2, BIT(1), 0},
    {"q35_bias_add", 3, BIT(0), 0},
    {"q35_silu", 2, BIT(1), 0},
    {"q35_conv_silu_dir", 3, BIT(2), 0},
    {"q35_gdn_scan", 6, BIT(5), 0},
    {"q35_refiner", 4, BIT(3), 0},
    {"q35_linear_bias_range", 4, BIT(3), 0},
    {"q35_rmsnorm_f32", 3, BIT(2), 0},
    {"q35_add_rmsnorm_f32", 5, BIT(3) | BIT(4), 0},
    {"q35_affine_rows_q4", 5, BIT(4), 0},
    {"q35_affine_rows_q8", 5, BIT(4), 0},
    {"q35_linear_rows", 5, BIT(4), 0},
    {"q35_split_qkvz", 3, BIT(1) | BIT(2), 0},
    {"q35_split_ba", 3, BIT(1) | BIT(2), 0},
};

// Matrix-unit prefill kernels (src/staged.metal, src/layer_prefill.metal).
// Slots 1-3 and 5-7 of the staged kernels are checkpoint tensors at any byte
// offset.
static const qd_signature q35_prefill_signatures[] = {
    {"affine_staged_rows_q4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_staged_rows_q8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_staged_rows_q4_glu", 8, BIT(4),
     BIT(1) | BIT(2) | BIT(3) | BIT(5) | BIT(6) | BIT(7)},
    {"affine_staged_rows_q8_glu", 8, BIT(4),
     BIT(1) | BIT(2) | BIT(3) | BIT(5) | BIT(6) | BIT(7)},
    {"q35_attention_prefill", 4, BIT(3), 0},
};
// 3, 5 and 6-bit matrices. Only files that have them compile these kernels.
static const qd_signature q35_wide_signatures[] = {
    {"q35_affine_embed_q3", 5, BIT(4), 0},
    {"q35_affine_embed_q5", 5, BIT(4), 0},
    {"q35_affine_embed_q6", 5, BIT(4), 0},
    {"q35_affine_linear_q3", 5, BIT(4), 0},
    {"q35_affine_linear_q5", 5, BIT(4), 0},
    {"q35_affine_linear_q6", 5, BIT(4), 0},
    {"q35_affine_rows_q3", 5, BIT(4), 0},
    {"q35_affine_rows_q5", 5, BIT(4), 0},
    {"q35_affine_rows_q6", 5, BIT(4), 0},
    {"affine_staged_rows_q3", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_staged_rows_q5", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_staged_rows_q6", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_staged_rows_q3_glu", 8, BIT(4),
     BIT(1) | BIT(2) | BIT(3) | BIT(5) | BIT(6) | BIT(7)},
    {"affine_staged_rows_q5_glu", 8, BIT(4),
     BIT(1) | BIT(2) | BIT(3) | BIT(5) | BIT(6) | BIT(7)},
    {"affine_staged_rows_q6_glu", 8, BIT(4),
     BIT(1) | BIT(2) | BIT(3) | BIT(5) | BIT(6) | BIT(7)},
};
static const char *const q35_prefill_kernel_names[] = {
    "affine_staged_rows_q4", "affine_staged_rows_q8",
    "affine_staged_rows_q4_glu", "affine_staged_rows_q8_glu",
    "q35_attention_prefill",
};

static const char *const q35_kernels[] = {
    "q35_affine_embed",  "q35_affine_linear",
    "q35_embed",         "q35_rmsnorm",       "q35_add_rmsnorm",
    "q35_mrope", "q35_rope",          "q35_kv_append",     "q35_attention",
    "q35_gate_mul",      "q35_swiglu",        "q35_conv_silu",
    "q35_lr_save", "q35_lr_down", "q35_lr_up", "q35_lr_mix",
    "q35_gdn_recur",     "q35_gated_rmsnorm", "q35_loop_boundary",
    "q35_linear_range",  "q35_argmax",        "q35_copy",
    "q35_bias_add",      "q35_silu",          "q35_conv_silu_dir",
    "q35_gdn_scan",      "q35_refiner",       "q35_rmsnorm_f32",
    "q35_add_rmsnorm_f32", "q35_linear_bias_range", "quant_bf16_linear_small",
    "q35_affine_rows_q4", "q35_affine_rows_q8", "q35_linear_rows",
    "q35_kv_append_q4",  "q35_attention_q4",
    "q35_kv_append_q8",  "q35_attention_q8",
    "q35_kv_append_k8v4","q35_attention_k8v4",
    "q35_split_qkvz",    "q35_split_ba",
};

int qd_ops_register(void) {
  if (qd_affine_register())
    return -1;
  if (qd_register_signatures(q35_signatures,
                             sizeof q35_signatures / sizeof *q35_signatures))
    return -1;
  if (qd_register_signatures(q35_prefill_signatures,
                             sizeof q35_prefill_signatures /
                                 sizeof *q35_prefill_signatures))
    return -1;
  return qd_register_signatures(
      q35_wide_signatures,
      sizeof q35_wide_signatures / sizeof *q35_wide_signatures);
}

const qd_signature *qd_wide_table(uint32_t *count) {
  *count = sizeof q35_wide_signatures / sizeof *q35_wide_signatures;
  return q35_wide_signatures;
}

const qd_signature *qd_prefill_table(uint32_t *count) {
  *count = sizeof q35_prefill_signatures / sizeof *q35_prefill_signatures;
  return q35_prefill_signatures;
}

const char *const *qd_prefill_kernels(uint32_t *count) {
  *count = sizeof q35_prefill_kernel_names / sizeof *q35_prefill_kernel_names;
  return q35_prefill_kernel_names;
}

const qd_signature *qd_ops_signatures(uint32_t *count) {
  *count = sizeof q35_signatures / sizeof *q35_signatures;
  return q35_signatures;
}

const char *const *qd_ops_kernels(uint32_t *count) {
  *count = sizeof q35_kernels / sizeof *q35_kernels;
  return q35_kernels;
}

uint32_t qd_f32_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

uint16_t qd_bf16_nearest(float v) {
  uint32_t u = qd_f32_bits(v);
  if ((u & 0x7fffffffu) > 0x7f800000u)
    return (uint16_t)((u >> 16) | 0x40u); // quiet NaN
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

float qd_bf16_round(float v) {
  uint32_t u = (uint32_t)qd_bf16_nearest(v) << 16;
  float r;
  memcpy(&r, &u, sizeof r);
  return r;
}

void qd_emit(qd_graph *g, const char *kernel, const uint32_t *buffers,
             uint32_t nbuf, const uint32_t *params, uint32_t nparam,
             uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width) {
  if (g->failed)
    return;
  if (g->count >= g->max || nbuf > 15 || nparam > 8 || !gx || !gy || !gz) {
    if (g->error_size && g->count >= g->max)
      snprintf(g->error, g->error_size, "graph exceeded %u ops", g->max);
    else if (g->error_size)
      snprintf(g->error, g->error_size, "invalid dispatch for %s", kernel);
    g->failed = 1;
    return;
  }
  qd_op *o = &g->ops[g->count++];
  memset(o, 0, sizeof *o);
  o->kernel = kernel;
  o->count = (uint8_t)nbuf;
  memcpy(o->buffers, buffers, nbuf * sizeof *buffers);
  memcpy(o->params, params, nparam * sizeof *params);
  o->groups[0] = gx;
  o->groups[1] = gy;
  o->groups[2] = gz;
  o->width = width;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, k, bufs, params, gx, gy, gz, w)                                \
  qd_emit((g), (k), bufs, (uint32_t)(sizeof(bufs) / sizeof(uint32_t)),        \
          params, (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy),  \
          (gz), (w))

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

void qd_op_embed(qd_graph *g, uint32_t ids, uint32_t table, uint32_t out,
                 uint32_t H, uint32_t rows) {
  EMIT(g, "q35_embed", B(ids, table, out), B(H), up(H, 256), rows, 1, 256);
}

void qd_op_linear(qd_graph *g, uint32_t x, uint32_t w, uint32_t y,
                  uint32_t K, uint32_t N, uint32_t M) {
  EMIT(g, "quant_bf16_linear_small", B(x, w, y), B(K, N, M), up(N, 8),
       up(M, 8), 1, 128);
}

void qd_op_linear_range(qd_graph *g, uint32_t x, uint32_t w, uint32_t y,
                        uint32_t K, uint32_t N, uint32_t M, uint32_t w_row,
                        uint32_t y_row, uint32_t y_col) {
  EMIT(g, "q35_linear_range", B(x, w, y), B(K, N, M, w_row, y_row, y_col),
       up(N, 8), up(M, 8), 1, 128);
}

// The kernel for the width of w's codes.
static const char *by_width(qd_matrix w, const char *q3, const char *q4, const char *q5,
                            const char *q6, const char *q8) {
  return w.bits == 3 ? q3 : w.bits == 5 ? q5 : w.bits == 6 ? q6 : w.bits == 8 ? q8 : q4;
}

// ggml's packed types run on the kernels of affine_format.h.
static int in_blocks(qd_matrix w) { return w.bits >= QD_TYPE_GGML; }

static void emit_op(qd_graph *g, const qd_op *op, const uint32_t *buffers) {
  qd_emit(g, op->kernel, buffers, op->count, op->params, 6, op->groups[0], op->groups[1],
          op->groups[2], op->width);
}

void qd_matrix_embed(qd_graph *g, uint32_t ids, qd_matrix w, uint32_t out,
                     uint32_t H, uint32_t rows) {
  qd_op op = {0};
  if (in_blocks(w)) {
    if (qd_affine_embed(qd_affine_packed(w.bits), H, rows, 0, &op))
      g->failed = 1;
    else
      emit_op(g, &op, B(ids, w.weight, w.scales, w.biases, out));
  } else if (!w.bits)
    qd_op_embed(g, ids, w.weight, out, H, rows);
  else
    EMIT(g,
         by_width(w, "q35_affine_embed_q3", "q35_affine_embed", "q35_affine_embed_q5",
                  "q35_affine_embed_q6", "q35_affine_embed"),
         B(ids, w.weight, w.scales, w.biases, out),
         B(H, w.bits, w.group), up(H / 8, 128), rows, 1, 128);
}

void qd_matrix_range(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                     uint32_t K, uint32_t N, uint32_t M, uint32_t w_row,
                     uint32_t y_row, uint32_t y_col) {
  if (in_blocks(w)) {
    // Packed GDP projections share a strided output. The weight is always whole.
    // The tile for 9 to 16 rows has no stride, so those take the 64-row one.
    qd_op op = {0};
    const qd_affine f = qd_affine_packed(w.bits);
    qd_affine_request request = M <= 8       ? QD_PROJECT_EXACT
                                : y_row != N ? QD_PROJECT_TILE64
                                             : QD_PROJECT_DEFAULT;
    if (w_row || y_row < N || y_col > y_row - N ||
        (uint64_t)(M - 1u) * y_row + y_col + N > UINT32_MAX ||
        qd_affine_select(f, K, N, M, request, &op))
      g->failed = 1;
    else {
      if (y_row != N) {
        op.params[4] = y_row;
        op.params[5] = y_col;
      }
      emit_op(g, &op, B(x, w.weight, w.scales, w.biases, y));
    }
  } else if (!w.bits)
    qd_op_linear_range(g, x, w.weight, y, K, N, M, w_row, y_row, y_col);
  else
    EMIT(g,
         by_width(w, "q35_affine_linear_q3", "q35_affine_linear", "q35_affine_linear_q5",
                  "q35_affine_linear_q6", "q35_affine_linear"),
         B(x, w.weight, w.scales, w.biases, y),
         B(K, N, M, w_row, y_row, y_col, w.bits, w.group), up(N, 8),
         up(M, 8), 1, 128);
}

void qd_matrix_linear(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                      uint32_t K, uint32_t N, uint32_t M) {
  if (!w.bits)
    qd_op_linear(g, x, w.weight, y, K, N, M);
  else
    qd_matrix_range(g, x, w, y, K, N, M, 0, N, 0);
}

static int packed(qd_matrix w) {
  return w.bits == 3 || w.bits == 4 || w.bits == 5 || w.bits == 6 || w.bits == 8;
}

// Every q35_affine_rows_* / q35_linear_rows tile: 8 rows by 4 columns per
// simdgroup, four simdgroups along the columns (src/layer_ops.metal).
enum { ROWS_RS = 8, ROWS_CS = 4, ROWS_SC = 4 };

int qd_matrix_rows(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                   uint32_t K, uint32_t N, uint32_t M, uint32_t w_row,
                   uint32_t y_row, uint32_t y_col) {
  if (K % 8 || (w.bits && !packed(w)))
    return -1;
  const char *kernel =
      w.bits ? by_width(w, "q35_affine_rows_q3", "q35_affine_rows_q4", "q35_affine_rows_q5",
                        "q35_affine_rows_q6", "q35_affine_rows_q8")
             : "q35_linear_rows";
  uint32_t s = w.bits ? w.scales : w.weight, b = w.bits ? w.biases : w.weight;
  EMIT(g, kernel, B(x, w.weight, s, b, y),
       B(K, N, M, w_row, y_row, y_col, w.bits, w.group), up(N, ROWS_CS * ROWS_SC),
       up(M, ROWS_RS), 1, 32u * ROWS_SC);
  return 0;
}

void qd_matrix_project(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                       uint32_t K, uint32_t N, uint32_t M, uint32_t w_row,
                       uint32_t y_row, uint32_t y_col) {
  if (M >= QD_ROWS_MIN &&
      !qd_matrix_rows(g, x, w, y, K, N, M, w_row, y_row, y_col))
    return;
  if (!w.bits && w_row == 0 && y_row == N && y_col == 0)
    qd_op_linear(g, x, w.weight, y, K, N, M);
  else
    qd_matrix_range(g, x, w, y, K, N, M, w_row, y_row, y_col);
}

// Rows, shape and codes the staged tiles take.
static int staged_fits(qd_matrix w, uint32_t K, uint32_t N) {
  return packed(w) && K % 64 == 0 && N % 64 == 0 && w.group >= 32 &&
         w.group <= 128;
}

int qd_matrix_tile(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                      uint32_t K, uint32_t N, uint32_t M, uint32_t y_row,
                      uint32_t y_col) {
  if (!staged_fits(w, K, N))
    return -1;
  EMIT(g,
       by_width(w, "affine_staged_rows_q3", "affine_staged_rows_q4", "affine_staged_rows_q5",
                "affine_staged_rows_q6", "affine_staged_rows_q8"),
       B(x, w.weight, w.scales, w.biases, y), B(K, N, M, w.group, y_row, y_col),
       N / 64, up(M, 64), 1, 128);
  return 0;
}

int qd_glu_tile(qd_graph *g, uint32_t x, qd_matrix gate, qd_matrix upw,
                   uint32_t y, uint32_t K, uint32_t N, uint32_t M) {
  qd_op op = {0};
  if (in_blocks(gate) && upw.bits == gate.bits &&
      !qd_affine_swiglu(qd_affine_packed(gate.bits), K, N, M, &op)) {
    emit_op(g, &op, B(x, gate.weight, gate.scales, gate.biases, y, upw.weight, upw.scales,
                      upw.biases));
    return 0;
  }
  if (!staged_fits(gate, K, N) || upw.bits != gate.bits ||
      upw.group != gate.group)
    return -1;
  EMIT(g,
       by_width(gate, "affine_staged_rows_q3_glu", "affine_staged_rows_q4_glu",
                "affine_staged_rows_q5_glu", "affine_staged_rows_q6_glu",
                "affine_staged_rows_q8_glu"),
       B(x, gate.weight, gate.scales, gate.biases, y, upw.weight, upw.scales,
         upw.biases),
       B(K, N, M, gate.group, N, 0), N / 64, up(M, 64), 1, 128);
  return 0;
}

int qd_matrix_staged(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                     uint32_t K, uint32_t N, uint32_t M, uint32_t y_row,
                     uint32_t y_col) {
  return M < QD_STAGED_ROWS ? -1 : qd_matrix_tile(g, x, w, y, K, N, M, y_row, y_col);
}

int qd_glu_staged(qd_graph *g, uint32_t x, qd_matrix gate, qd_matrix upw,
                  uint32_t y, uint32_t K, uint32_t N, uint32_t M) {
  // A full dense tile shares each activation across gate and up. It has
  // no expert map, so the owner, run and source slots all use x as a dummy.
  if (gate.bits == 4 && upw.bits == 4 && gate.group == 64 && upw.group == 64 &&
      K == 2560 && N == 9216 && M >= 512 && M % 128 == 0) {
    EMIT(g, "affine_staged_q4_glu_dense32",
         B(x, gate.weight, gate.scales, gate.biases, y, x, x,
           upw.weight, upw.scales, upw.biases, x),
         B(K, N, M, gate.group, 0, 1), N / 32, M / 64, 1, 128);
    return 0;
  }
  return M < QD_STAGED_ROWS ? -1 : qd_glu_tile(g, x, gate, upw, y, K, N, M);
}

int qd_op_attention_prefill(qd_graph *g, uint32_t q, uint32_t k_cache,
                            uint32_t v_cache, uint32_t out, uint32_t pos0,
                            uint32_t rows, uint32_t cap, uint32_t heads,
                            uint32_t kv_heads, uint32_t D, float scale) {
  if (rows < QD_STAGED_ROWS || D != 256)
    return -1;
  EMIT(g, "q35_attention_prefill", B(q, k_cache, v_cache, out),
       B(pos0, rows, cap, heads, kv_heads, D, qd_f32_bits(scale), 0), heads,
       up(rows, 64), 1, 256);
  return 0;
}

void qd_op_rmsnorm(qd_graph *g, uint32_t x, uint32_t w, uint32_t out,
                   uint32_t n, float eps, uint32_t flags, uint32_t vectors,
                   uint32_t heads, uint32_t in_row, uint32_t in_head,
                   uint32_t out_row, uint32_t out_head) {
  EMIT(g, "q35_rmsnorm", B(x, w, out),
       B(n, qd_f32_bits(eps), flags, heads, in_row, in_head, out_row,
         out_head),
       1, vectors, 1, 256);
}

void qd_op_add_rmsnorm(qd_graph *g, uint32_t x, uint32_t r, uint32_t r2,
                       uint32_t w, uint32_t sum, uint32_t normed,
                       uint32_t dummy, uint32_t H, float eps, uint32_t flags,
                       uint32_t rows) {
  flags &= QD_NORM_OFFSET;
  if (normed)
    flags |= 2u;
  if (r2)
    flags |= 4u;
  EMIT(g, "q35_add_rmsnorm",
       B(x, r, r2 ? r2 : dummy, w ? w : dummy, sum, normed ? normed : dummy),
       B(H, qd_f32_bits(eps), flags), 1, rows, 1, 256);
}

void qd_op_mrope(qd_graph *g, uint32_t x, uint32_t heads,
                 uint32_t head_stride, uint32_t row_stride,
                 uint32_t positions, float theta, uint32_t rows) {
  EMIT(g, "q35_mrope", B(x, positions),
       B(head_stride, row_stride, qd_f32_bits((float)log2((double)theta))),
       heads, rows, 1, 32u);
}

void qd_op_rope(qd_graph *g, uint32_t x, uint32_t heads,
                uint32_t head_stride, uint32_t row_stride, uint32_t rot,
                uint32_t pos0, float theta, uint32_t rows) {
  EMIT(g, "q35_rope", B(x),
       B(heads, head_stride, row_stride, rot, pos0,
         qd_f32_bits((float)log2((double)theta))),
       heads, rows, 1, rot / 2u);
}

void qd_op_rope_prefix(qd_graph *g, uint32_t x, uint32_t heads,
                       uint32_t head_stride, uint32_t row_stride, uint32_t rot,
                       uint32_t span, uint32_t pos0, float theta, uint32_t rows) {
  EMIT(g, "q35_rope", B(x),
       B(heads, head_stride, row_stride, rot, pos0,
         qd_f32_bits((float)log2((double)theta)), span),
       heads, rows, 1, rot / 2u);
}

void qd_op_rope_pairs(qd_graph *g, uint32_t x, uint32_t heads,
                      uint32_t head_stride, uint32_t row_stride, uint32_t rot,
                      uint32_t pos0, float theta, uint32_t rows) {
  EMIT(g, "q35_rope", B(x),
       B(heads, head_stride, row_stride, rot, pos0,
         qd_f32_bits((float)log2((double)theta)), 0, 1),
       heads, rows, 1, rot / 2u);
}

void qd_op_kv_append(qd_graph *g, uint32_t k, uint32_t v, uint32_t k_cache,
                     uint32_t v_cache, uint32_t start, uint32_t cap,
                     uint32_t kv_heads, uint32_t D, uint32_t rows) {
  EMIT(g, "q35_kv_append", B(k, v, k_cache, v_cache), B(start, cap, kv_heads, D),
       2u * kv_heads, rows, 1, 256);
}

void qd_op_attention(qd_graph *g, uint32_t q, uint32_t k_cache,
                     uint32_t v_cache, uint32_t out, uint32_t pos0,
                     uint32_t rows, uint32_t cap, uint32_t heads,
                     uint32_t kv_heads, uint32_t D, float scale,
                     uint32_t kv_len) {
  EMIT(g, "q35_attention", B(q, k_cache, v_cache, out),
       B(pos0, rows, cap, heads, kv_heads, D, qd_f32_bits(scale), kv_len),
       heads, rows, 1, 256);
}

void qd_op_kv_append_quant(qd_graph *g, int mode, uint32_t k, uint32_t v,
                           uint32_t k_cache, uint32_t v_cache, uint32_t start,
                           uint32_t cap, uint32_t kv_heads, uint32_t D,
                           uint32_t rows) {
  const char *name = mode == QD_KV_Q8     ? "q35_kv_append_q8"
                     : mode == QD_KV_K8V4 ? "q35_kv_append_k8v4"
                                          : "q35_kv_append_q4";
  EMIT(g, name, B(k, v, k_cache, v_cache), B(start, cap, kv_heads, D),
       2u * kv_heads, rows, 1, 256);
}

void qd_op_attention_quant(qd_graph *g, int mode, uint32_t q, uint32_t k_cache,
                           uint32_t v_cache, uint32_t out, uint32_t pos0,
                           uint32_t rows, uint32_t cap, uint32_t heads,
                           uint32_t kv_heads, float scale) {
  const char *name = mode == QD_KV_Q8     ? "q35_attention_q8"
                     : mode == QD_KV_K8V4 ? "q35_attention_k8v4"
                                          : "q35_attention_q4";
  EMIT(g, name, B(q, k_cache, v_cache, out),
       B(pos0, rows, cap, heads, kv_heads, 256u, qd_f32_bits(scale), 0u),
       heads, rows, 1, 256);
}

void qd_op_kv_append_q4(qd_graph *g, uint32_t k, uint32_t v, uint32_t k_cache,
                        uint32_t v_cache, uint32_t start, uint32_t cap,
                        uint32_t kv_heads, uint32_t D, uint32_t rows) {
  qd_op_kv_append_quant(g, QD_KV_NVFP4, k, v, k_cache, v_cache, start, cap,
                        kv_heads, D, rows);
}

void qd_op_attention_q4(qd_graph *g, uint32_t q, uint32_t k_cache,
                        uint32_t v_cache, uint32_t out, uint32_t pos0,
                        uint32_t rows, uint32_t cap, uint32_t heads,
                        uint32_t kv_heads, float scale) {
  qd_op_attention_quant(g, QD_KV_NVFP4, q, k_cache, v_cache, out, pos0, rows,
                        cap, heads, kv_heads, scale);
}

void qd_op_gate_mul(qd_graph *g, uint32_t a, uint32_t gate, uint32_t y,
                    uint32_t width, uint32_t D, uint32_t g_row,
                    uint32_t g_head, uint32_t g_off, uint32_t rows) {
  EMIT(g, "q35_gate_mul", B(a, gate, y), B(width, D, g_row, g_head, g_off),
       up(width, 256), rows, 1, 256);
}

void qd_op_head_gate(qd_graph *g, uint32_t a, uint32_t gate, uint32_t y,
                     uint32_t heads, uint32_t D, uint32_t rows) {
  EMIT(g, "q35_gate_mul", B(a, gate, y), B(heads * D, D, heads, 1, 0, 1),
       up(heads * D, 256), rows, 1, 256);
}

void qd_op_swiglu(qd_graph *g, uint32_t gate, uint32_t upb, uint32_t y,
                  uint32_t count) {
  EMIT(g, "q35_swiglu", B(gate, upb, y), B(count), up(count, 256), 1, 1, 256);
}

void qd_op_conv_silu(qd_graph *g, uint32_t x, uint32_t w, uint32_t state,
                     uint32_t y, uint32_t rows, uint32_t C, uint32_t K,
                     uint32_t x_row) {
  EMIT(g, "q35_conv_silu", B(x, w, state, y), B(rows, C, K, x_row), up(C, 256),
       1, 1, 256);
}

static uint32_t gdn_scales(uint32_t Dk) {
  // mlx_lm normalize_qk: q * (Dk^-0.5)^2 and k * Dk^-0.5, each scalar
  // rounded to BF16 as MLX does for a Python float times a BF16 array.
  double inv = pow((double)Dk, -0.5);
  return (uint32_t)qd_bf16_nearest((float)(inv * inv)) |
         (uint32_t)qd_bf16_nearest((float)inv) << 16;
}

int qd_op_gdn_prefill(qd_graph *g, uint32_t qkv, uint32_t weights, uint32_t window,
                      uint32_t conv, uint32_t a, uint32_t b, uint32_t a_log,
                      uint32_t dt_bias, uint32_t state, uint32_t y, uint32_t rows,
                      uint32_t Hk, uint32_t Hv, uint32_t Dk, uint32_t Dv,
                      uint32_t K, float eps) {
  uint32_t heads = Hk & ~QD_TILED_HEADS;
  if (rows < 8 || rows > UINT32_MAX - 31u || K != 4 || Dk != 128 || Dv != 128 ||
      !heads || !Hv || Hv % heads || 2ull * heads + Hv > UINT32_MAX / (3u * 128u))
    return -1;
  uint32_t C = (2u * heads + Hv) * 128u;
  EMIT(g, "q35_conv_silu_prefill4", B(qkv, weights, window, conv), B(rows, C),
       up(C, 256), up(rows, 32), 1, 256);
  // The convolution has consumed qkv. Its storage easily fits [rows, Hv]
  // pairs of floats. Neither this buffer nor conv is saved for rollback.
  EMIT(g, "q35_gdn_prepare", B(conv, a, b, a_log, dt_bias, qkv),
       B(heads, Hv, qd_f32_bits(eps), gdn_scales(Dk)), up(2u * heads, 4), rows, 1, 128);
  // Eight value channels per SIMD group (q35_gdn_prefill_4) cut cross-lane
  // shuffles and Q/K traffic once Hv is large enough to fill the GPU cores.
  if (Hv >= 16u)
    EMIT(g, "q35_gdn_prefill_4", B(conv, qkv, state, y), B(rows, Hk, Hv),
         Hv, Dv / 16u, 1, 64);
  else
    EMIT(g, "q35_gdn_prefill", B(conv, qkv, state, y), B(rows, Hk, Hv),
         Hv, Dv / 8u, 1, 128);
  return 0;
}

void qd_op_gdn_recur(qd_graph *g, uint32_t conv, uint32_t a, uint32_t b,
                     uint32_t a_log, uint32_t dt_bias, uint32_t state,
                     uint32_t y, uint32_t rows, uint32_t Hk, uint32_t Hv,
                     uint32_t Dk, uint32_t Dv, uint32_t x_row, float eps) {
  EMIT(g, "q35_gdn_recur", B(conv, a, b, a_log, dt_bias, state, y),
       B(rows, Hk, Hv, Dk, Dv, x_row, qd_f32_bits(eps), gdn_scales(Dk)), Hv, Dv / 4u,
       1, 128);
}

void qd_op_gated_rmsnorm(qd_graph *g, uint32_t y, uint32_t z, uint32_t w,
                         uint32_t out, uint32_t Dv, float eps, uint32_t heads,
                         uint32_t z_row, uint32_t rows) {
  EMIT(g, "q35_gated_rmsnorm", B(y, z, w, out),
       B(Dv, qd_f32_bits(eps), heads, z_row), 1, rows * heads, 1, 256);
}

void qd_op_loopres(qd_graph *g, const qd_router *r, qd_route_work w,
                   uint32_t x, uint32_t slot, uint32_t rows, float eps) {
  // Slot 0 is the prelude. Slots 1..8 and 9..16 are the completed
  // superblocks of passes one and two. Route at slots 8..16, including exit.
  EMIT(g, "q35_lr_save", B(x, w.bank, w.inv), B(slot, rows, qd_f32_bits(eps)),
       rows, 1, 1, 32);
  if (slot < 8)
    return;
  uint32_t s = slot - 8;
  EMIT(g, "q35_lr_down", B(x, w.inv, r->query_norm, r->a[s], w.low),
       B(slot, rows), 128 / 4, rows, 1, 128);
  EMIT(g, "q35_lr_up", B(w.low, r->b[s], r->pseudo, w.query),
       B(s), 5120 / 4, rows, 1, 128);
  EMIT(g, "q35_lr_mix", B(w.bank, w.inv, r->key_norm, r->keys, r->bias, w.query, x),
       B(s, rows), 8, rows, 1, 32);
}

void qd_op_loop_boundary(qd_graph *g, uint32_t h, uint32_t proj,
                         uint32_t write, uint32_t initial, uint32_t scale,
                         uint32_t decay, uint32_t out, uint32_t H, int first,
                         int ortho, uint32_t pos0, float eps, uint32_t rows) {
  uint32_t flags = (first ? 1u : 0u) | (ortho ? 2u : 0u);
  EMIT(g, "q35_loop_boundary", B(h, proj, write, initial, scale, decay, out),
       B(H, flags, pos0, qd_f32_bits(eps)), 1, rows, 1, 256);
}

void qd_op_argmax(qd_graph *g, uint32_t logits, uint32_t allow,
                  uint32_t pairs, uint32_t token, uint32_t dummy, uint32_t V,
                  int block, uint32_t lo, uint32_t hi) {
  uint32_t flags = (allow ? 1u : 0u) | (block ? 2u : 0u);
  uint32_t blocks = up(V, QD_ARGMAX_SPAN);
  EMIT(g, "q35_argmax", B(logits, allow ? allow : dummy, pairs, token),
       B(V, QD_ARGMAX_SPAN, flags, lo, hi), blocks, 1, 1, 256);
  EMIT(g, "q35_argmax", B(logits, allow ? allow : dummy, pairs, token),
       B(blocks, 0, 4u), 1, 1, 1, 256);
}

void qd_op_copy(qd_graph *g, uint32_t src, uint32_t dst, uint32_t count,
                uint32_t src_off, uint32_t dst_off) {
  EMIT(g, "q35_copy", B(src, dst), B(count, src_off, dst_off), up(count, 256),
       1, 1, 256);
}

void qd_op_split_qkvz(qd_graph *g, uint32_t in, uint32_t qkv, uint32_t z,
                      uint32_t Hk, uint32_t Hv, uint32_t Dk, uint32_t Dv,
                      uint32_t rows) {
  uint32_t r = Hv / Hk, total = Hk * (2u * Dk + 2u * r * Dv);
  EMIT(g, "q35_split_qkvz", B(in, qkv, z), B(Hk, Dk, r, Dv), up(total, 256), rows, 1, 256);
}

void qd_op_split_ba(qd_graph *g, uint32_t in, uint32_t b, uint32_t a,
                    uint32_t Hk, uint32_t Hv, uint32_t rows) {
  uint32_t r = Hv / Hk;
  EMIT(g, "q35_split_ba", B(in, b, a), B(Hk, r), up(2u * Hv, 256), rows, 1, 256);
}

void qd_op_bias_add(qd_graph *g, uint32_t y, uint32_t bias, uint32_t res,
                    uint32_t dummy, uint32_t N, uint32_t y_row,
                    uint32_t y_off, uint32_t res_row, uint32_t rows) {
  uint32_t flags = (bias ? 1u : 0u) | (res ? 2u : 0u);
  EMIT(g, "q35_bias_add", B(y, bias ? bias : dummy, res ? res : dummy),
       B(N, y_row, y_off, res_row, flags), up(N, 256), rows, 1, 256);
}

void qd_op_silu(qd_graph *g, uint32_t x, uint32_t y, uint32_t count) {
  EMIT(g, "q35_silu", B(x, y), B(count), up(count, 256), 1, 1, 256);
}

void qd_op_conv_silu_dir(qd_graph *g, uint32_t x, uint32_t w, uint32_t y,
                         uint32_t rows, uint32_t C, uint32_t K,
                         uint32_t x_row, int reverse) {
  EMIT(g, "q35_conv_silu_dir", B(x, w, y),
       B(rows, C, K, x_row, reverse ? 1u : 0u), up(C, 256), rows, 1, 256);
}

void qd_op_gdn_scan(qd_graph *g, uint32_t conv, uint32_t a, uint32_t b,
                    uint32_t a_log, uint32_t dt_bias, uint32_t y,
                    uint32_t rows, uint32_t Hk, uint32_t Hv, uint32_t Dk,
                    uint32_t Dv, uint32_t x_row, float eps, int reverse) {
  if (rows >> 31) {
    g->failed = 1;
    return;
  }
  // Upstream multiplies the F32 query by the Python float Dk ** -0.5.
  float q_scale = (float)pow((double)Dk, -0.5);
  EMIT(g, "q35_gdn_scan", B(conv, a, b, a_log, dt_bias, y),
       B(rows | (reverse ? 1u << 31 : 0u), Hk, Hv, Dk, Dv, x_row,
         qd_f32_bits(eps), qd_f32_bits(q_scale)),
       Hv, Dv / 4u, 1, 128);
}

void qd_op_refiner(qd_graph *g, uint32_t q, uint32_t key, uint32_t value,
                   uint32_t out, uint32_t rows, uint32_t heads,
                   uint32_t slots, uint32_t D, uint32_t q_row,
                   uint32_t q_off, uint32_t out_row, uint32_t out_off,
                   float scale) {
  float inv = (float)pow((double)D, -0.5);
  EMIT(g, "q35_refiner", B(q, key, value, out),
       B(qd_f32_bits(inv), slots, D, q_row, q_off, out_row, out_off,
         qd_f32_bits(scale)),
       heads, rows, 1, 32);
}

void qd_op_rmsnorm_f32(qd_graph *g, uint32_t x, uint32_t w, uint32_t out,
                       uint32_t n, float eps, uint32_t vectors,
                       uint32_t heads, uint32_t in_row, uint32_t in_head,
                       uint32_t out_row, uint32_t out_head) {
  EMIT(g, "q35_rmsnorm_f32", B(x, w, out),
       B(n, qd_f32_bits(eps), heads, in_row, in_head, out_row, out_head), 1,
       vectors, 1, 256);
}

void qd_op_add_rmsnorm_f32(qd_graph *g, uint32_t x, uint32_t r, uint32_t w,
                           uint32_t sum, uint32_t normed, uint32_t H,
                           float eps, uint32_t rows) {
  EMIT(g, "q35_add_rmsnorm_f32", B(x, r, w, sum, normed), B(H, qd_f32_bits(eps)),
       1, rows, 1, 256);
}

void qd_op_linear_bias_range(qd_graph *g, uint32_t x, uint32_t w, uint32_t bias,
                             uint32_t y, uint32_t K, uint32_t N, uint32_t M,
                             uint32_t y_row, uint32_t y_off) {
  EMIT(g, "q35_linear_bias_range", B(x, w, bias, y), B(K, N, M, 0, y_row, y_off),
       up(N, 8), up(M, 8), 1, 128);
}
