// Qwen3.5 forward graph (src/qwen35_forward.h).
#include "qwen35_forward.h"
#include "affine_format.h"
#include "checkpoint.h"
#include "exl3.h"
#include "int8_prefill.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

static uint32_t scratch_alloc(q35_forward *f, uint64_t bytes) {
  return qd_scratch_alloc(&f->scratch, bytes, f->error, sizeof f->error);
}

// ---- Graph -----------------------------------------------------------------

// The loop visit (0-based) whose first layer is logical layer v, or -1.
static int core_entry(const q35_forward *f, uint32_t v) {
  if (f->loop.loopres)
    return -1;
  for (uint32_t d = 0; f->loop.present && d < f->loop.depth; ++d)
    if (q35_core_entry(&f->loop, d) == v)
      return (int)d;
  return -1;
}

// Bytes of a GatedDeltaNet visit's conv window and recurrent state, in the
// BF16 elements q35_copy moves.
static uint32_t conv_elements(const q35_config *c) {
  return (c->conv_kernel - 1u) * q35_conv_dim(c);
}
static uint32_t rec_elements(const q35_config *c) {
  return c->v_heads * c->v_dim * c->k_dim * 2u;
}

// As the recurrences take them.
static uint32_t key_heads(const q35_config *c) {
  return c->k_heads | (c->tiled_heads ? QD_TILED_HEADS : 0);
}

typedef struct {
  uint32_t codes, steps, coded;
} q35_i8;

static void i8_emit(qd_graph *g, const qd_op *op, const uint32_t *bufs) {
  qd_emit(g, op->kernel, bufs, op->count, op->params, 3, op->groups[0],
          op->groups[1], op->groups[2], op->width);
}

static void i8_pack(qd_graph *g, q35_i8 *i8, uint32_t x, uint32_t K, uint32_t rows) {
  if (i8->coded == x)
    return;
  qd_op op = {0};
  qd_int8_pack_g64(K, rows, &op);
  i8_emit(g, &op, (const uint32_t[]){x, i8->codes, i8->steps});
  i8->coded = x;
}

static int i8_ok(const q35_i8 *i8, qd_matrix w, uint32_t K, uint32_t N, uint32_t rows) {
  return i8 && i8->codes && (w.bits == 4u || w.bits == 8u) && w.group == 64u &&
         qd_int8_fits_g64(K, N, rows);
}

// y[rows, N] = x[rows, K] . W^T, through the matrix units for a wide enough
// prefill chunk or a 6..16-row DFlash2 verify block.
static void project(const q35_forward *f, qd_graph *g, q35_i8 *i8, uint32_t x,
                    qd_matrix w, uint32_t y, uint32_t K, uint32_t N,
                    uint32_t rows) {
  if (f->c.exl3) {
    qd_exl3_project(g, w, x, y, K, N, rows, f->exl3_input, f->exl3_product);
    return;
  }
  if (i8_ok(i8, w, K, N, rows)) {
    i8_pack(g, i8, x, K, rows);
    qd_op op = {0};
    qd_int8_affine_g64(K, N, rows, w.bits, 0, &op);
    i8_emit(g, &op, (const uint32_t[]){i8->codes, w.weight, w.scales, w.biases, y, i8->steps});
    return;
  }
  if (f->matrix_prefill && rows > QD_AFFINE_ROWS && rows <= 16u && w.bits) {
    qd_affine af = w.bits >= QD_TYPE_GGML
                       ? qd_affine_packed(w.bits)
                       : (qd_affine){.bits = (uint8_t)w.bits, .table = QD_TYPE_BF16,
                                     .group = (uint16_t)w.group};
    qd_op op = {0};
    if (!qd_affine_select(af, K, N, rows, QD_PROJECT_TILE16, &op)) {
      qd_emit(g, op.kernel, (const uint32_t[]){x, w.weight, w.scales, w.biases, y}, op.count,
              op.params, 6, op.groups[0], op.groups[1], op.groups[2], op.width);
      return;
    }
  }
  if (!f->matrix_prefill || qd_matrix_staged(g, x, w, y, K, N, rows, N, 0))
    qd_matrix_project(g, x, w, y, K, N, rows, 0, N, 0);
}

static uint32_t mixer_linear(q35_forward *f, qd_graph *g, q35_i8 *i8, uint32_t hn,
                             const q35_layer *L, const q35_state *S,
                             uint32_t rows, int verify) {
  const q35_config *c = &f->c;
  uint32_t H = c->hidden, cd = q35_conv_dim(c), vd = q35_value_dim(c);
  uint32_t Hv = c->v_heads;
  uint32_t qkv, a, b, conv;
  if (verify) {
    // Keep the state before the block and the block's recurrence inputs.
    qd_op_copy(g, S->conv, S->conv_save, conv_elements(c), 0, 0);
    qd_op_copy(g, S->rec, S->rec_save, rec_elements(c), 0, 0);
    qkv = S->in_qkv;
    a = S->in_a;
    b = S->in_b;
    conv = S->in_conv;
  } else {
    qkv = scratch_alloc(f, (uint64_t)rows * cd * 2);
  }
  uint32_t z = scratch_alloc(f, (uint64_t)rows * vd * 2);
  if (!verify) {
    a = scratch_alloc(f, (uint64_t)rows * Hv * 2);
    b = scratch_alloc(f, (uint64_t)rows * Hv * 2);
    conv = scratch_alloc(f, (uint64_t)rows * cd * 2);
  }
  uint32_t y = scratch_alloc(f, (uint64_t)rows * vd * 2);
  uint32_t gn = scratch_alloc(f, (uint64_t)rows * vd * 2);
  uint32_t r = scratch_alloc(f, (uint64_t)rows * H * 2);
  if (i8)
    i8->coded = 0;
  if (f->fused_qkvz) {
    uint32_t qkvz = scratch_alloc(f, (uint64_t)rows * (cd + vd) * 2);
    project(f, g, i8, hn, L->qkvz, qkvz, H, cd + vd, rows);
    qd_op_split_qkvz(g, qkvz, qkv, z, c->k_heads, Hv, c->k_dim, c->v_dim, rows);
  } else {
    project(f, g, i8, hn, L->qkv, qkv, H, cd, rows);
    project(f, g, i8, hn, L->z, z, H, vd, rows);
  }
  if (f->fused_ba) {
    uint32_t ba = scratch_alloc(f, (uint64_t)rows * 2u * Hv * 2);
    project(f, g, i8, hn, L->ba, ba, H, 2u * Hv, rows);
    qd_op_split_ba(g, ba, b, a, c->k_heads, Hv, rows);
  } else {
    project(f, g, i8, hn, L->a, a, H, Hv, rows);
    project(f, g, i8, hn, L->b, b, H, Hv, rows);
  }
  // mlx_lm normalize_qk uses eps 1e-6 regardless of rms_norm_eps.
  if (verify && f->step && rows <= QD_STEP_ROWS) {
    // Match step_build and q35_forward_rollback recurrence bit for bit.
    qd_op_conv_silu(g, qkv, L->conv_w, S->conv, conv, rows, cd, c->conv_kernel, cd);
    qd_step_recur(g, conv, a, b, z, L->a_log, L->dt_bias, L->gnorm, S->rec, gn,
                  rows, key_heads(c), Hv, 1e-6f, c->eps);
  } else {
    if (verify || !f->matrix_prefill ||
        qd_op_gdn_prefill(g, qkv, L->conv_w, S->conv, conv, a, b, L->a_log,
                          L->dt_bias, S->rec, y, rows, key_heads(c), Hv,
                          c->k_dim, c->v_dim, c->conv_kernel, 1e-6f)) {
      qd_op_conv_silu(g, qkv, L->conv_w, S->conv, conv, rows, cd, c->conv_kernel, cd);
      qd_op_gdn_recur(g, conv, a, b, L->a_log, L->dt_bias, S->rec, y, rows,
                      key_heads(c), Hv, c->k_dim, c->v_dim, cd, 1e-6f);
    }
    qd_op_gated_rmsnorm(g, y, z, L->gnorm, gn, c->v_dim, c->eps, Hv, vd, rows);
  }
  if (i8)
    i8->coded = 0;
  project(f, g, i8, gn, L->out, r, vd, H, rows);
  return r;
}

// Attention from the projected rows to the gated output [rows, heads * D].
static uint32_t attend(q35_forward *f, qd_graph *g, const q35_layer *L,
                       const q35_state *S, uint32_t qp, uint32_t k, uint32_t v,
                       uint32_t start, uint32_t rows, int verify) {
  const q35_config *c = &f->c;
  uint32_t D = c->head_dim, nh = c->n_heads, nkv = c->n_kv;
  uint32_t Q = nh * D, KV = nkv * D, cap = f->capacity;
  if (verify && f->step && !f->kv_q4 && rows <= QD_STEP_ROWS) {
    qd_step s = {.H = c->hidden, .rows = rows, .offset = f->norm_flags & QD_NORM_OFFSET,
                 .eps = c->eps, .verify = 1};
    uint32_t q = scratch_alloc(f, (uint64_t)rows * Q * 2);
    uint32_t rec = scratch_alloc(f, qd_step_record_bytes_for(rows, nh, nkv, f->gpu_cores));
    uint32_t out = scratch_alloc(f, (uint64_t)rows * Q * 2);
    qd_step_heads(g, &s, qp, k, v, L->q_norm, L->k_norm,
                  f->vision ? f->image_positions : 0, q, S->k_cache, S->v_cache,
                  nh, nkv, start, cap, c->rope_theta);
    qd_step_attention_for(g, q, S->k_cache, S->v_cache, rec, qp, out, start, rows,
                          cap, nh, nkv, (float)pow((double)D, -0.5), f->gpu_cores);
    return out;
  }
  uint32_t qn = scratch_alloc(f, (uint64_t)rows * Q * 2);
  uint32_t kn = scratch_alloc(f, (uint64_t)rows * KV * 2);
  uint32_t att = scratch_alloc(f, (uint64_t)rows * Q * 2);
  uint32_t ga = scratch_alloc(f, (uint64_t)rows * Q * 2);
  qd_op_rmsnorm(g, qp, L->q_norm, qn, D, c->eps, f->norm_flags, rows * nh, nh,
                2 * Q, 2 * D, Q, D);
  qd_op_rmsnorm(g, k, L->k_norm, kn, D, c->eps, f->norm_flags, rows * nkv, nkv,
                KV, D, KV, D);
  if (f->vision) {
    qd_op_mrope(g, qn, nh, D, Q, f->image_positions, c->rope_theta, rows);
    qd_op_mrope(g, kn, nkv, D, KV, f->image_positions, c->rope_theta, rows);
  } else {
    qd_op_rope(g, qn, nh, D, Q, c->rot_dims, start, c->rope_theta, rows);
    qd_op_rope(g, kn, nkv, D, KV, c->rot_dims, start, c->rope_theta, rows);
  }
  float scale = (float)pow((double)D, -0.5);
  if (f->kv_q4) {
    qd_op_kv_append_quant(g, f->kv_q4, kn, v, S->k_cache, S->v_cache, start,
                          cap, nkv, D, rows);
    qd_op_attention_quant(g, f->kv_q4, qn, S->k_cache, S->v_cache, att, start,
                          rows, cap, nh, nkv, scale);
  } else {
    qd_op_kv_append(g, kn, v, S->k_cache, S->v_cache, start, cap, nkv, D, rows);
    if (!f->matrix_prefill ||
        qd_op_attention_prefill(g, qn, S->k_cache, S->v_cache, att, start,
                                rows, cap, nh, nkv, D, scale))
      qd_op_attention(g, qn, S->k_cache, S->v_cache, att, start, rows, cap, nh,
                      nkv, D, scale, 0);
  }
  qd_op_gate_mul(g, att, qp, ga, Q, D, 2 * Q, 2 * D, D, rows);
  return ga;
}

static uint32_t mixer_attention(q35_forward *f, qd_graph *g, q35_i8 *i8, uint32_t hn,
                                const q35_layer *L, const q35_state *S,
                                uint32_t start, uint32_t rows, int verify) {
  const q35_config *c = &f->c;
  uint32_t H = c->hidden, Q = c->n_heads * c->head_dim, KV = c->n_kv * c->head_dim;
  uint32_t qp = scratch_alloc(f, (uint64_t)rows * 2 * Q * 2);
  uint32_t k = scratch_alloc(f, (uint64_t)rows * KV * 2);
  uint32_t v = scratch_alloc(f, (uint64_t)rows * KV * 2);
  uint32_t r = scratch_alloc(f, (uint64_t)rows * H * 2);
  if (i8)
    i8->coded = 0;
  project(f, g, i8, hn, L->q, qp, H, 2 * Q, rows);
  project(f, g, i8, hn, L->k, k, H, KV, rows);
  project(f, g, i8, hn, L->v, v, H, KV, rows);
  uint32_t ga = attend(f, g, L, S, qp, k, v, start, rows, verify);
  if (i8)
    i8->coded = 0;
  project(f, g, i8, ga, L->o, r, Q, H, rows);
  return r;
}

static int tap_index(const q35_forward *f, uint32_t v) {
  for (uint32_t i = 0; i < f->tap_count; ++i)
    if (f->taps[i] == v)
      return (int)i;
  return -1;
}

// After logical layer v left the residual in x: keep it for a debug tap and
// for the draft.
static void tap(const q35_forward *f, qd_graph *g, uint32_t v, uint32_t x, uint32_t drafts,
                uint32_t rows) {
  int t = tap_index(f, v);
  if (t >= 0)
    qd_op_copy(g, x, f->tap_buf[t], rows * f->c.hidden, 0, 0);
  if (f->draft)
    block_draft_tap(f->draft, g, v, x, drafts, rows);
}

// Extend the draft's K and V by the rows of this forward.
static void extend_draft(q35_forward *f, qd_graph *g, uint32_t drafts, uint32_t start,
                         uint32_t rows) {
  if (!f->draft || g->failed || f->error[0])
    return;
  qd_scratch_restore(&f->scratch);
  block_draft_append(f->draft, g, &f->scratch, drafts, start, rows);
}

// The greedy ID of every row of f->logits.
static void verify_argmax(q35_forward *f, qd_graph *g, uint32_t rows) {
  qd_emit(g, "vocab_argmax_rows_p1", (const uint32_t[]){f->logits, f->row_vals, f->row_ids},
          3, (const uint32_t[]){f->c.vocab, 64}, 2, 64, rows, 1, 256);
  qd_emit(g, "vocab_argmax_rows_p2",
          (const uint32_t[]){f->row_vals, f->row_ids, f->row_tokens}, 3,
          (const uint32_t[]){64}, 1, 1, rows, 1, 64);
}

// The allowed ranges of one normalized row's logits.
static void head_ranges(const q35_forward *f, qd_graph *g, uint32_t normed) {
  // The packed kernels compute all of them. The bitmap still leaves out the others.
  if (f->head.bits >= QD_TYPE_GGML) {
    qd_matrix_linear(g, normed, f->head, f->logits, f->c.hidden, f->c.vocab, 1);
    return;
  }
  for (uint32_t i = 0; i < f->allow_count; ++i) {
    const qd_id_range *a = &f->allow_ranges[i];
    qd_matrix_range(g, normed, f->head, f->logits, f->c.hidden, a->last - a->first + 1,
                    1, a->first, f->c.vocab, a->first);
  }
}

// ---- Decode steps -------------------------------------------------------------

static void step_linear(q35_forward *f, qd_graph *g, qd_step *s,
                        const q35_layer *L, const q35_state *S) {
  const q35_config *c = &f->c;
  uint32_t rows = s->rows, cd = q35_conv_dim(c), vd = q35_value_dim(c);
  uint32_t Hv = c->v_heads, conv = S->in_conv, a = S->in_a, b = S->in_b;
  if (!s->verify) {
    conv = scratch_alloc(f, (uint64_t)rows * cd * 2);
    a = scratch_alloc(f, (uint64_t)rows * Hv * 2);
    b = scratch_alloc(f, (uint64_t)rows * Hv * 2);
  }
  uint32_t z = scratch_alloc(f, (uint64_t)rows * vd * 2);
  uint32_t out = scratch_alloc(f, (uint64_t)rows * vd * 2);
  if (f->fused_qkvz) {
    uint32_t qkvz = scratch_alloc(f, (uint64_t)rows * (cd + vd) * 2);
    uint32_t qkv = s->verify ? S->in_qkv : scratch_alloc(f, (uint64_t)rows * cd * 2);
    qd_step_project(g, s, L->qkvz, qkvz, cd + vd);
    qd_op_split_qkvz(g, qkvz, qkv, z, c->k_heads, Hv, c->k_dim, c->v_dim, rows);
    qd_op_conv_silu(g, qkv, L->conv_w, S->conv, conv, rows, cd, c->conv_kernel, cd);
  } else {
    qd_step_conv(g, s, L->qkv, L->conv_w, S->conv, conv, s->verify ? S->in_qkv : 0,
                 cd, c->conv_kernel);
    qd_step_project(g, s, L->z, z, vd);
  }
  if (f->fused_ba) {
    uint32_t ba = scratch_alloc(f, (uint64_t)rows * 2u * Hv * 2);
    qd_step_project(g, s, L->ba, ba, 2u * Hv);
    qd_op_split_ba(g, ba, b, a, c->k_heads, Hv, rows);
  } else {
    qd_step_project(g, s, L->a, a, Hv);
    qd_step_project(g, s, L->b, b, Hv);
  }
  qd_step_recur(g, conv, a, b, z, L->a_log, L->dt_bias, L->gnorm, S->rec, out,
                rows, key_heads(c), Hv, 1e-6f, c->eps);
  qd_step_residual(g, s, out, L->out, vd, 1, L->post_norm);
}

static void step_attention(q35_forward *f, qd_graph *g, qd_step *s,
                           const q35_layer *L, const q35_state *S,
                           uint32_t start) {
  const q35_config *c = &f->c;
  uint32_t rows = s->rows, D = c->head_dim, nh = c->n_heads, nkv = c->n_kv;
  uint32_t Q = nh * D, KV = nkv * D, cap = f->capacity, out;
  uint32_t qp = scratch_alloc(f, (uint64_t)rows * 2 * Q * 2);
  uint32_t k = scratch_alloc(f, (uint64_t)rows * KV * 2);
  uint32_t v = scratch_alloc(f, (uint64_t)rows * KV * 2);
  qd_step_project(g, s, L->q, qp, 2 * Q);
  qd_step_project(g, s, L->k, k, KV);
  qd_step_project(g, s, L->v, v, KV);
  if (f->kv_q4) {
    out = attend(f, g, L, S, qp, k, v, start, rows, 0);
  } else {
    uint32_t q = scratch_alloc(f, (uint64_t)rows * Q * 2);
    uint32_t rec = scratch_alloc(f, qd_step_record_bytes_for(rows, nh, nkv, f->gpu_cores));
    out = scratch_alloc(f, (uint64_t)rows * Q * 2);
    qd_step_heads(g, s, qp, k, v, L->q_norm, L->k_norm,
                  f->vision ? f->image_positions : 0, q, S->k_cache, S->v_cache,
                  nh, nkv, start, cap, c->rope_theta);
    qd_step_attention_for(g, q, S->k_cache, S->v_cache, rec, qp, out, start, rows,
                          cap, nh, nkv, (float)pow((double)D, -0.5), f->gpu_cores);
  }
  qd_step_residual(g, s, out, L->o, Q, 1, L->post_norm);
}

static qd_expert_shape expert_shape(const q35_config *c) {
  return (qd_expert_shape){.hidden = c->hidden, .inter = c->moe_inter, .experts = c->experts,
                           .top_k = c->top_k, .scale = 1.0f, .softmax = 1, .exl3 = c->exl3};
}

// The shared expert's sigmoid multiplies its entire down projection. Add
// routed outputs to that gated row, then add the attention residual once.
// qd_expert_step reads the normalized input from scaled and squares, so it
// can accumulate into a different buffer without changing the router input.
static void step_experts(q35_forward *f, qd_graph *g, uint32_t layer_id, const q35_layer *l,
                         const qd_expert_shape *shape, const qd_expert_work *work,
                         qd_step *s, uint32_t act, uint32_t *other, uint32_t next) {
  uint32_t rows = s->rows, H = s->H;
  uint32_t score = scratch_alloc(f, (uint64_t)rows * 2u);
  uint32_t down = scratch_alloc(f, (uint64_t)rows * H * 2u);
  qd_step sum = *s;
  sum.has_norm = 0; // sum.x will hold the gated output, not the router input
  sum.x = scratch_alloc(f, (uint64_t)rows * H * 2u);
  qd_step_project(g, s, l->shared_gate, score, 1);
  qd_matrix_linear(g, act, l->down, down, f->c.inter, H, rows);
  qd_op_head_gate(g, down, score, sum.x, 1, H, rows);
  if (f->split) {
    qd_expert_step_route(g, shape, &l->experts, work, &sum);
    if (f->cut_count < Q35_MAX_LAYERS) {
      f->cuts[f->cut_count] = g->count;
      f->cut_layer[f->cut_count++] = layer_id;
    }
    qd_expert_step_run(g, shape, &l->experts, work, &sum);
  } else {
    qd_expert_step(g, shape, &l->experts, work, &sum);
  }
  qd_op_add_rmsnorm(g, s->x, sum.x, 0, 0, *other, 0, f->dummy, H, s->eps, 0, rows);
  uint32_t prev = s->x;
  s->x = *other;
  *other = prev;
  qd_step_norm(g, s, next);
}

static int step_build(q35_forward *f, qd_graph *g, uint32_t start,
                      uint32_t rows, int verify) {
  const q35_config *c = &f->c;
  uint32_t H = c->hidden, I = c->inter, V = c->vocab;
  f->step_mode = 1;
  qd_scratch_reset(&f->scratch);
  qd_step s = {.H = H, .rows = rows, .offset = f->norm_flags & QD_NORM_OFFSET,
               .eps = c->eps, .verify = verify};
  s.x = scratch_alloc(f, (uint64_t)rows * H * 2);
  s.scaled = scratch_alloc(f, (uint64_t)rows * H * 2);
  s.squares = scratch_alloc(f, (uint64_t)rows * (H / QD_STEP_SPAN) * 4);
  qd_expert_shape experts = expert_shape(c);
  qd_expert_work ew = {0};
  uint32_t other = 0;
  if (c->experts) {
    other = scratch_alloc(f, (uint64_t)rows * H * 2u);
    if (qd_expert_take_step(&ew, &experts, &f->scratch, rows, f->error, sizeof f->error))
      return -1;
    f->expert_ids = ew.ids;
  }
  qd_route_work route = {0};
  if (f->loop.loopres) {
    route.bank = scratch_alloc(f, (uint64_t)rows * 17 * H * 2);
    route.inv = scratch_alloc(f, (uint64_t)rows * 17 * 4);
    route.low = scratch_alloc(f, (uint64_t)rows * 128 * 4);
    route.query = scratch_alloc(f, (uint64_t)rows * H * 4);
  }
  uint32_t drafts = f->draft ? block_draft_taps(f->draft, g, &f->scratch, rows) : 0;
  qd_scratch_save(&f->scratch);
  if (f->vision && f->overlay(f, s.x, start, rows))
    return -1;
  // The state before a verify block, for q35_forward_rollback.
  for (uint32_t v = 0; verify && v < f->visit_count; ++v)
    if (c->kind[f->visits[v]] == 'L') {
      qd_op_copy(g, f->state[v].conv, f->state[v].conv_save, conv_elements(c), 0, 0);
      qd_op_copy(g, f->state[v].rec, f->state[v].rec_save, rec_elements(c), 0, 0);
    }
  qd_matrix_embed(g, f->io_ids, f->embed, s.x, H, rows);
  int normed = 0;
  for (uint32_t v = 0; v < f->visit_count && !g->failed && !f->error[0]; ++v) {
    qd_scratch_restore(&f->scratch);
    const q35_layer *L = &f->layer[f->visits[v]];
    const q35_state *S = &f->state[v];
    if (f->loop.loopres && v >= 16 && v <= 80 && v % 4 == 0) {
      qd_op_loopres(g, &f->router, route, s.x, (v - 16) / 4, rows, c->eps);
      if (v >= 48)
        normed = 0; // routing replaced the residual before this layer
    }
    if (!normed)
      qd_step_norm(g, &s, L->in_norm);
    if (c->kind[f->visits[v]] == 'L')
      step_linear(f, g, &s, L, S);
    else
      step_attention(f, g, &s, L, S, start);
    uint32_t act = scratch_alloc(f, (uint64_t)rows * I * 2);
    if (L->gate.bits == L->up.bits && L->gate.group == L->up.group) {
      qd_step_glu(g, &s, L->gate, L->up, act, I);
    } else { // different widths, group sizes, or one of them stored in BF16
      uint32_t gate = scratch_alloc(f, (uint64_t)rows * I * 2);
      uint32_t up = scratch_alloc(f, (uint64_t)rows * I * 2);
      qd_step_project(g, &s, L->gate, gate, I);
      qd_step_project(g, &s, L->up, up, I);
      qd_op_swiglu(g, gate, up, act, rows * I);
    }
    // The next norm is the next visit's, or the head's after the last.
    normed = !(f->loop.loopres && v + 1 >= 48 && v + 1 <= 80 && (v + 1) % 4 == 0);
    uint32_t next = v + 1 < f->visit_count ? f->layer[f->visits[v + 1]].in_norm : f->norm_f;
    if (c->experts)
      step_experts(f, g, f->visits[v], L, &experts, &ew, &s, act, &other, next);
    else
      qd_step_residual(g, &s, act, L->down, I, normed, next);
    tap(f, g, v, s.x, drafts, rows);
  }
  extend_draft(f, g, drafts, start, rows);
  if (g->failed || f->error[0])
    return -1;
  qd_scratch_restore(&f->scratch);
  if (f->allow_count) {
    uint32_t last = scratch_alloc(f, (uint64_t)H * 2);
    qd_op_rmsnorm(g, s.x, f->norm_f, last, H, c->eps, f->norm_flags, 1, 1, H, 0, H, 0);
    head_ranges(f, g, last);
  } else {
    qd_step_head(g, &s, f->head, f->logits, V, 0);
  }
  if (verify)
    verify_argmax(f, g, rows);
  else
    qd_op_argmax(g, f->logits, f->restricted ? f->allow : 0, f->pairs, f->token,
                 f->dummy, V, 0, 0, 0);
  return g->failed || f->error[0] ? -1 : 0;
}

int q35_forward_steps(const q35_forward *f) {
  // The one-row prefill reference in tests/qwen35_decode_accuracy.py
  // needs the same scratch and draft checks in the engine and its planner.
  const char *route = getenv("QUENCH_QWEN35_DECODE");
  if (route && !strcmp(route, "rows"))
    return 0;
  const q35_config *c = &f->c;
  uint32_t G = c->n_kv ? c->n_heads / c->n_kv : 0;
  return !c->exl3 && !(f->loop.present && !f->loop.loopres) && c->head_dim == 256 &&
         c->rot_dims == 64 && c->k_dim == 128 && c->v_dim == 128 &&
         c->conv_kernel <= 8 && c->hidden % 64 == 0 && c->inter % 16 == 0 &&
         (G == 2 || G == 4 || G == 6 ||
          ((G == 8 || G == 12 || G == 16) && c->experts));
}

int q35_forward_build(q35_forward *f, uint32_t start, uint32_t rows, int logits,
                      qd_op *ops, uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  f->error[0] = 0;
  f->cut_count = 0;
  f->step_mode = 0;
  f->last_rows = rows;
  qd_graph g = {.ops = ops, .max = max_ops, .error = f->error,
                .error_size = sizeof f->error};
  const q35_config *c = &f->c;
  uint32_t H = c->hidden, I = c->inter, nf = f->norm_flags;
  float eps = c->eps;
  int verify = logits == Q35_VERIFY;
  if (verify && (rows > Q35_VERIFY_ROWS || f->restricted || f->allow_count))
    return fail(f->error, sizeof f->error,
                "a verify block takes at most %u rows and an unrestricted head",
                (unsigned)Q35_VERIFY_ROWS);
  int tile_verify = verify && f->draft && f->matrix_prefill && rows > QD_AFFINE_ROWS;
  if (f->step && ((verify && !tile_verify) || logits == Q35_STEP)) {
    if (step_build(f, &g, start, rows, verify)) {
      if (!f->error[0])
        fail(f->error, sizeof f->error, "cannot build the Qwen3.5 decode graph");
      return -1;
    }
    *out_count = g.count;
    return 0;
  }

  qd_scratch_reset(&f->scratch);
  uint32_t xa = scratch_alloc(f, (uint64_t)rows * H * 2);
  uint32_t xb = scratch_alloc(f, (uint64_t)rows * H * 2);
  uint32_t hn = scratch_alloc(f, (uint64_t)rows * H * 2);
  qd_expert_shape experts = expert_shape(c);
  qd_expert_work ew = {0};
  if (c->experts &&
      qd_expert_take_chunk(&ew, &experts, &f->scratch, rows, f->error, sizeof f->error))
    return -1;
  f->expert_owner = ew.owner;
  f->expert_runs = ew.runs;
  if (c->exl3) {
    // Include the combined GDN QKV and gated query widths. The head
    // projects only the last row except when verifying draft tokens.
    uint64_t width = H > I ? H : I;
    uint64_t q = 2ull * c->n_heads * c->head_dim, cd = q35_conv_dim(c);
    if (q > width)
      width = q;
    if (cd > width)
      width = cd;
    uint64_t work = rows * ((width + 127u) / 128u * 128u);
    uint64_t head = (verify ? rows : 1u) * (((uint64_t)c->vocab + 127u) / 128u * 128u);
    f->exl3_input = scratch_alloc(f, work * sizeof(float));
    f->exl3_product = scratch_alloc(f, (work > head ? work : head) * sizeof(float));
  }
  uint32_t write = 0;
  qd_route_work route = {0};
  if (f->loop.loopres) {
    route.bank = scratch_alloc(f, (uint64_t)rows * 17 * H * 2);
    route.inv = scratch_alloc(f, (uint64_t)rows * 17 * 4);
    route.low = scratch_alloc(f, (uint64_t)rows * 128 * 4);
    route.query = scratch_alloc(f, (uint64_t)rows * H * 4);
  } else if (f->loop.present) {
    write = scratch_alloc(f, (uint64_t)rows * H * 2);
  }
  uint32_t drafts = f->draft ? block_draft_taps(f->draft, &g, &f->scratch, rows) : 0;
  q35_i8 i8 = {0};
  if (f->int8_prefill && !c->exl3 && !verify && rows >= 64u) {
    uint32_t vd = q35_value_dim(c), Q = c->n_heads * c->head_dim;
    uint32_t max_k = H > vd ? H : vd;
    if (Q > max_k)
      max_k = Q;
    if (I > max_k)
      max_k = I;
    i8.codes = scratch_alloc(f, qd_int8_code_bytes(max_k, rows));
    i8.steps = scratch_alloc(f, qd_int8_step_bytes_g64(max_k, rows));
  }
  q35_i8 *i8p = i8.codes ? &i8 : NULL;
  qd_scratch_save(&f->scratch);
  if (f->vision && f->overlay(f, xa, start, rows))
    return -1;
  if (c->exl3)
    qd_exl3_embed(&g, f->embed, f->io_ids, xa, H, rows);
  else
    qd_matrix_embed(&g, f->io_ids, f->embed, xa, H, rows);
  uint32_t x = xa;
  int normed = 0;
  for (uint32_t v = 0; v < f->visit_count && !g.failed && !f->error[0]; ++v) {
    qd_scratch_restore(&f->scratch);
    uint32_t l = f->visits[v];
    const q35_layer *L = &f->layer[l];
    const q35_state *S = &f->state[v];
    if (f->loop.loopres && v >= 16 && v <= 80 && v % 4 == 0) {
      qd_op_loopres(&g, &f->router, route, x, (v - 16) / 4, rows, eps);
      if (v >= 48)
        normed = 0; // routing replaced the residual before this layer
    }
    int d = core_entry(f, v);
    if (d >= 0) {
      uint32_t proj = f->dummy, nx = x == xa ? xb : xa;
      if (d == 0) {
        proj = scratch_alloc(f, (uint64_t)rows * H * 2);
        if (i8p)
          i8p->coded = 0;
        project(f, &g, i8p, x, f->loop_proj, proj, H, H, rows);
      }
      qd_op_loop_boundary(&g, x, proj, write, f->loop_initial, f->loop_scale,
                          f->loop_decay, nx, H, d == 0, f->loop.ortho, start,
                          f->loop.eps, rows);
      x = nx;
      normed = 0;
    }
    if (!normed)
      qd_op_rmsnorm(&g, x, L->in_norm, hn, H, eps, nf, rows, 1, H, 0, H, 0);
    uint32_t r = c->kind[l] == 'L' ? mixer_linear(f, &g, i8p, hn, L, S, rows, verify)
                                   : mixer_attention(f, &g, i8p, hn, L, S, start,
                                                     rows, verify);
    uint32_t h = x == xa ? xb : xa;
    uint32_t hn2 = scratch_alloc(f, (uint64_t)rows * H * 2);
    qd_op_add_rmsnorm(&g, x, r, 0, L->post_norm, h, hn2, f->dummy, H, eps, nf,
                      rows);
    uint32_t gate = scratch_alloc(f, (uint64_t)rows * I * 2);
    uint32_t upb = scratch_alloc(f, (uint64_t)rows * I * 2);
    uint32_t act = scratch_alloc(f, (uint64_t)rows * I * 2);
    uint32_t down = scratch_alloc(f, (uint64_t)rows * H * 2);
    if (i8p)
      i8p->coded = 0;
    if (i8_ok(i8p, L->gate, H, I, rows) && i8_ok(i8p, L->up, H, I, rows) &&
        L->gate.bits == 4u && L->up.bits == 4u) {
      i8_pack(&g, i8p, hn2, H, rows);
      qd_op op = {0};
      qd_int8_affine_g64(H, I, rows, 4u, 0, &op);
      i8_emit(&g, &op,
              (const uint32_t[]){i8p->codes, L->gate.weight, L->gate.scales, L->gate.biases, act,
                                 i8p->steps});
      qd_int8_affine_g64_swiglu(H, I, rows, 0, &op);
      i8_emit(&g, &op,
              (const uint32_t[]){i8p->codes, L->up.weight, L->up.scales, L->up.biases, act,
                                 i8p->steps});
    } else if (c->exl3 || i8_ok(i8p, L->gate, H, I, rows) || i8_ok(i8p, L->up, H, I, rows) ||
               !f->matrix_prefill ||
               qd_glu_staged(&g, hn2, L->gate, L->up, act, H, I, rows)) {
      project(f, &g, i8p, hn2, L->gate, gate, H, I, rows);
      project(f, &g, i8p, hn2, L->up, upb, H, I, rows);
      qd_op_swiglu(&g, gate, upb, act, rows * I);
    }
    if (i8p)
      i8p->coded = 0;
    project(f, &g, i8p, act, L->down, down, I, H, rows);
    // Residual add fused with the next layer's input norm, unless the loop
    // boundary or the head comes next.
    int routed = f->loop.loopres && v + 1 >= 48 && v + 1 <= 80 && (v + 1) % 4 == 0;
    int fuse = v + 1 < f->visit_count && core_entry(f, v + 1) < 0 && !routed;
    uint32_t nx = h == xa ? xb : xa;
    uint32_t first = h, second = down, residual = 0;
    if (c->experts) {
      uint32_t score = scratch_alloc(f, (uint64_t)rows * 2u);
      if (c->exl3)
        project(f, &g, NULL, hn2, L->shared_gate, score, H, 1, rows);
      else
        qd_matrix_linear(&g, hn2, L->shared_gate, score, H, 1, rows);
      if (f->split) {
        qd_expert_chunk_route(&g, &experts, &L->experts, &ew, hn2, rows);
        if (f->cut_count < Q35_MAX_LAYERS) {
          f->cuts[f->cut_count] = g.count;
          f->cut_layer[f->cut_count++] = l;
        }
        qd_expert_chunk_run(&g, &experts, &L->experts, &ew, hn2, rows);
      } else {
        qd_expert_chunk(&g, &experts, &L->experts, &ew, hn2, rows);
      }
      // hn2 is dead after both routers read it. Combine shared + routed
      // before the residual, matching the order of the one-row step.
      qd_op_head_gate(&g, down, score, hn2, 1, H, rows);
      first = hn2;
      second = ew.out;
      residual = h;
    }
    qd_op_add_rmsnorm(&g, first, second, residual,
                      fuse ? f->layer[f->visits[v + 1]].in_norm : 0, nx,
                      fuse ? hn : 0, f->dummy, H, eps, nf, rows);
    x = nx;
    normed = fuse;
    tap(f, &g, v, x, drafts, rows);
  }
  extend_draft(f, &g, drafts, start, rows);
  if (verify && !g.failed && !f->error[0]) {
    // Every row through the same norm, head and argmax as a one-row step:
    // the kernels compute each row independently of the others.
    qd_scratch_restore(&f->scratch);
    uint32_t normed = scratch_alloc(f, (uint64_t)rows * H * 2);
    qd_op_rmsnorm(&g, x, f->norm_f, normed, H, eps, nf, rows, 1, H, 0, H, 0);
    uint32_t V = c->vocab;
    if (c->exl3 || tile_verify)
      project(f, &g, NULL, normed, f->head, f->logits, H, V, rows);
    else
      qd_matrix_linear(&g, normed, f->head, f->logits, H, V, rows);
    verify_argmax(f, &g, rows);
  } else if (logits && !g.failed && !f->error[0]) {
    qd_scratch_restore(&f->scratch);
    uint32_t last = scratch_alloc(f, (uint64_t)H * 2);
    uint32_t normed_last = scratch_alloc(f, (uint64_t)H * 2);
    qd_op_copy(&g, x, last, H, (rows - 1) * H, 0);
    qd_op_rmsnorm(&g, last, f->norm_f, normed_last, H, eps, nf, 1, 1, H, 0, H,
                  0);
    uint32_t V = c->vocab;
    // A trellis head computes whole tiles. The bitmap filters the full
    // result for both restricted greedy decoding and sampling.
    if (c->exl3)
      project(f, &g, NULL, normed_last, f->head, f->logits, H, V, 1);
    else if (f->allow_count)
      head_ranges(f, &g, normed_last);
    else
      qd_matrix_linear(&g, normed_last, f->head, f->logits, H, V, 1);
    qd_op_argmax(&g, f->logits, f->restricted ? f->allow : 0, f->pairs,
                 f->token, f->dummy, V, 0, 0, 0);
  }
  if (g.failed || f->error[0]) {
    if (!f->error[0])
      fail(f->error, sizeof f->error, "cannot build the Qwen3.5 graph");
    return -1;
  }
  *out_count = g.count;
  return 0;
}

int q35_forward_rollback(q35_forward *f, uint32_t keep, qd_op *ops, uint32_t max_ops,
                         uint32_t *out_count) {
  *out_count = 0;
  f->error[0] = 0;
  f->cut_count = 0;
  const q35_config *c = &f->c;
  if (!keep || keep > Q35_VERIFY_ROWS)
    return fail(f->error, sizeof f->error, "cannot roll back to %u rows", keep);
  qd_graph g = {.ops = ops, .max = max_ops, .error = f->error,
                .error_size = sizeof f->error};
  uint32_t cd = q35_conv_dim(c), vd = q35_value_dim(c);
  qd_scratch_reset(&f->scratch);
  uint32_t conv = scratch_alloc(f, (uint64_t)keep * cd * 2);
  uint32_t y = scratch_alloc(f, (uint64_t)keep * vd * 2);
  for (uint32_t v = 0; v < f->visit_count && !g.failed && !f->error[0]; ++v) {
    uint32_t l = f->visits[v];
    if (c->kind[l] != 'L')
      continue;
    const q35_layer *L = &f->layer[l];
    const q35_state *S = &f->state[v];
    qd_op_copy(&g, S->conv_save, S->conv, conv_elements(c), 0, 0);
    qd_op_copy(&g, S->rec_save, S->rec, rec_elements(c), 0, 0);
    // The same kernels and inputs as the verify block, over its first rows:
    // the conv output matches in_conv, which the recurrence reads.
    qd_op_conv_silu(&g, S->in_qkv, L->conv_w, S->conv, conv, keep, cd, c->conv_kernel, cd);
    if (f->step && keep <= QD_STEP_ROWS)
      // The norm's gate input does not reach the state.
      qd_step_recur(&g, S->in_conv, S->in_a, S->in_b, S->in_conv, L->a_log, L->dt_bias,
                    L->gnorm, S->rec, y, keep, key_heads(c), c->v_heads, 1e-6f, c->eps);
    else
      qd_op_gdn_recur(&g, S->in_conv, S->in_a, S->in_b, L->a_log, L->dt_bias, S->rec, y, keep,
                      key_heads(c), c->v_heads, c->k_dim, c->v_dim, cd, 1e-6f);
  }
  if (g.failed || f->error[0]) {
    if (!f->error[0])
      fail(f->error, sizeof f->error, "cannot build the Qwen3.5 rollback");
    return -1;
  }
  *out_count = g.count;
  return 0;
}

uint32_t q35_verify_rows(const q35_forward *f) {
  return f->capacity < Q35_VERIFY_ROWS ? f->capacity : Q35_VERIFY_ROWS;
}

int q35_forward_prime(q35_forward *f, uint32_t chunk, int verify, qd_op *ops, uint32_t max_ops) {
  uint32_t count, rows = chunk < f->capacity ? chunk : f->capacity;
  uint32_t vrows = q35_verify_rows(f);
  if (q35_forward_build(f, 0, rows, 1, ops, max_ops, &count) ||
      (verify && q35_forward_build(f, 0, vrows, Q35_VERIFY, ops, max_ops, &count)) ||
      (verify && f->draft && f->matrix_prefill && vrows > QD_AFFINE_ROWS &&
       q35_forward_build(f, 0, QD_AFFINE_ROWS, Q35_VERIFY, ops, max_ops, &count)) ||
      q35_forward_build(f, 0, 1, Q35_STEP, ops, max_ops, &count))
    return -1;
  return f->draft ? block_draft_graph(f->draft, &f->scratch, f->capacity - 1u, ops, max_ops, &count,
                                      f->error, sizeof f->error)
                  : 0;
}

int q35_moe_map(const q35_config *c, const qd_checkpoint *ck, const char *prefix,
                qd_moe_map *m, char *error, size_t size) {
  memset(m, 0, sizeof *m);
  if (!c->experts || c->exl3 || !ck)
    return 0;
  char layers_prefix[96] = {0};
  if (prefix && *prefix) {
    snprintf(layers_prefix, sizeof layers_prefix, "%slayers.", prefix);
  } else {
    static const char *const candidates[] = {"model.language_model.layers.",
                                             "language_model.model.layers.", "model.layers."};
    for (size_t p = 0; p < 3 && !layers_prefix[0]; ++p) {
      char probe[160];
      snprintf(probe, sizeof probe, "%s0.mlp.switch_mlp.gate_proj.weight", candidates[p]);
      for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i)
        if (!strcmp(qd_checkpoint_tensor(ck, i)->name, probe)) {
          snprintf(layers_prefix, sizeof layers_prefix, "%s", candidates[p]);
          break;
        }
    }
  }
  if (!layers_prefix[0])
    return fail(error, size, "cannot find Qwen3.5 MoE expert banks in checkpoint");
  qd_moe_kind kind = QD_MOE_MLX_3;
  char probe[160];
  snprintf(probe, sizeof probe, "%s0.mlp.switch_mlp.gate_proj.weight", layers_prefix);
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (!strcmp(t->name, probe) && t->dtype >= QD_TYPE_GGML) {
      kind = QD_MOE_GGML_3;
      break;
    }
  }
  qd_moe_spec spec = {.kind = kind, .layers = c->layers, .experts = c->experts,
                      .prefix = layers_prefix, .bank = "mlp.switch_mlp"};
  return qd_moe_map_open(ck, &spec, m, error, size);
}
