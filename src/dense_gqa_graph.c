// Metal-free forward graph builder for dense GQA models (Qwen3 and Llama).
#include "dense_gqa_graph.h"

#include <stdio.h>
#include <string.h>

static int fail(dg_graph *g, const char *msg) {
  snprintf(g->error, sizeof g->error, "%s", msg);
  return -1;
}

static int emit(dg_graph *g, dg_op *ops, uint32_t max_ops, uint32_t *n,
                dg_op op) {
  if (*n >= max_ops)
    return fail(g, "dense_gqa graph exceeded DG_MAX_OPS");
  ops[(*n)++] = op;
  return 0;
}

static uint32_t take(dg_graph *g, uint64_t bytes) {
  return qd_scratch_alloc(&g->scratch, bytes, g->error, sizeof g->error);
}

uint64_t dg_kv_row_bytes(const dg_config *c, int kv_q4) {
  return kv_q4 ? (uint64_t)c->head_dim / 2u + (uint64_t)c->head_dim / 8u
               : (uint64_t)c->head_dim * 2u;
}

int dg_graph_build(dg_graph *g, uint32_t start, uint32_t rows, int logits,
                   dg_op *ops, uint32_t max_ops, uint32_t *out_count) {
  if (!g || !ops || !out_count || !rows || start + rows > g->capacity)
    return fail(g, "invalid dense_gqa forward bounds");
  *out_count = 0;
  qd_scratch_reset(&g->scratch);
  const dg_config *c = &g->c;
  uint64_t h_bytes = (uint64_t)rows * c->hidden * 2u;
  uint64_t q_dim = (uint64_t)c->n_heads * c->head_dim;
  uint64_t kv_dim = (uint64_t)c->n_kv * c->head_dim;
  uint64_t q_bytes = (uint64_t)rows * q_dim * 2u;
  uint64_t kv_bytes = (uint64_t)rows * kv_dim * 2u;
  uint64_t ff_bytes = (uint64_t)rows * c->inter * 2u;

  uint32_t x = take(g, h_bytes);
  uint32_t norm_out = take(g, h_bytes);
  if (!x || !norm_out)
    return -1;
  uint32_t rope_flags = c->rope_type == DG_ROPE_LLAMA3 ? DG_FLAG_ROPE_LLAMA3 : 0;

  if (emit(g, ops, max_ops, out_count,
           (dg_op){.kind = DG_OP_EMBED, .start = start, .rows = rows,
                   .k = c->vocab, .n = c->hidden, .a = g->embed,
                   .b = g->io_ids, .out = x}))
    return -1;

  for (uint32_t l = 0; l < c->layers; ++l) {
    const dg_layer_handles *lh = &g->layer[l];
    qd_scratch_save(&g->scratch);
    uint32_t q = take(g, q_bytes);
    uint32_t k = take(g, kv_bytes);
    uint32_t v = take(g, kv_bytes);
    uint32_t attn = take(g, q_bytes);
    uint32_t proj = take(g, h_bytes);
    if (!q || !k || !v || !attn || !proj)
      return -1;

    if (emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_RMSNORM, .layer = l, .start = start,
                     .rows = rows, .n = c->hidden, .a = x, .b = lh->in_norm,
                     .out = norm_out}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_LINEAR, .layer = l, .start = start,
                     .rows = rows, .k = c->hidden, .n = (uint32_t)q_dim,
                     .a = norm_out, .b = lh->q, .out = q}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_LINEAR, .layer = l, .start = start,
                     .rows = rows, .k = c->hidden, .n = (uint32_t)kv_dim,
                     .a = norm_out, .b = lh->k, .out = k}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_LINEAR, .layer = l, .start = start,
                     .rows = rows, .k = c->hidden, .n = (uint32_t)kv_dim,
                     .a = norm_out, .b = lh->v, .out = v}))
      return -1;

    if (c->qk_norm) {
      if (emit(g, ops, max_ops, out_count,
               (dg_op){.kind = DG_OP_RMSNORM, .layer = l,
                       .flags = DG_FLAG_QK_NORM, .start = start,
                       .rows = rows * c->n_heads, .n = c->head_dim,
                       .a = q, .b = lh->q_norm, .out = q}) ||
          emit(g, ops, max_ops, out_count,
               (dg_op){.kind = DG_OP_RMSNORM, .layer = l,
                       .flags = DG_FLAG_QK_NORM, .start = start,
                       .rows = rows * c->n_kv, .n = c->head_dim,
                       .a = k, .b = lh->k_norm, .out = k}))
        return -1;
    }

    if (emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_ROPE, .layer = l, .flags = rope_flags,
                     .start = start, .rows = rows, .k = c->n_heads,
                     .n = c->head_dim, .a = q, .b = k, .out = q}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_KV_WRITE, .layer = l, .start = start,
                     .rows = rows, .k = c->n_kv, .n = c->head_dim,
                     .a = k, .b = v, .c = lh->k_cache, .out = lh->v_cache}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_ATTN, .layer = l, .start = start,
                     .rows = rows, .k = c->n_heads, .n = c->head_dim,
                     .a = q, .b = lh->k_cache, .c = lh->v_cache, .out = attn}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_LINEAR, .layer = l, .start = start,
                     .rows = rows, .k = (uint32_t)q_dim, .n = c->hidden,
                     .a = attn, .b = lh->o, .out = proj}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_RESIDUAL_ADD, .layer = l, .start = start,
                     .rows = rows, .n = c->hidden, .a = x, .b = proj, .out = x}))
      return -1;
    qd_scratch_restore(&g->scratch);

    qd_scratch_save(&g->scratch);
    uint32_t gate = take(g, ff_bytes);
    uint32_t up = take(g, ff_bytes);
    uint32_t mlp_out = take(g, h_bytes);
    if (!gate || !up || !mlp_out)
      return -1;
    if (emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_RMSNORM, .layer = l, .start = start,
                     .rows = rows, .n = c->hidden, .a = x, .b = lh->post_norm,
                     .out = norm_out}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_LINEAR, .layer = l, .start = start,
                     .rows = rows, .k = c->hidden, .n = c->inter,
                     .a = norm_out, .b = lh->gate, .out = gate}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_LINEAR, .layer = l, .start = start,
                     .rows = rows, .k = c->hidden, .n = c->inter,
                     .a = norm_out, .b = lh->up, .out = up}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_SWIGLU, .layer = l, .start = start,
                     .rows = rows, .n = c->inter, .a = gate, .b = up,
                     .out = gate}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_LINEAR, .layer = l, .start = start,
                     .rows = rows, .k = c->inter, .n = c->hidden,
                     .a = gate, .b = lh->down, .out = mlp_out}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_RESIDUAL_ADD, .layer = l, .start = start,
                     .rows = rows, .n = c->hidden, .a = x, .b = mlp_out,
                     .out = x}))
      return -1;
    qd_scratch_restore(&g->scratch);
  }

  if (logits) {
    uint32_t last = x;
    if (rows > 1) {
      last = take(g, (uint64_t)c->hidden * 2u);
      if (!last || emit(g, ops, max_ops, out_count,
                        (dg_op){.kind = DG_OP_SLICE_LAST, .layer = c->layers,
                                .start = rows - 1u, .rows = rows,
                                .n = c->hidden, .a = x, .out = last}))
        return -1;
    }
    uint32_t head_buf = g->logits ? g->logits : take(g, (uint64_t)c->vocab * 2u);
    if (!head_buf)
      return -1;
    if (emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_RMSNORM, .layer = c->layers,
                     .start = start + rows - 1u, .rows = 1, .n = c->hidden,
                     .a = last, .b = g->norm_f, .out = norm_out}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_LINEAR, .layer = c->layers,
                     .start = start + rows - 1u, .rows = 1, .k = c->hidden,
                     .n = c->vocab, .a = norm_out, .b = g->lm_head,
                     .out = head_buf}) ||
        emit(g, ops, max_ops, out_count,
             (dg_op){.kind = DG_OP_ARGMAX, .layer = c->layers,
                     .start = start + rows - 1u, .rows = 1, .n = c->vocab,
                     .a = head_buf, .out = g->token}))
      return -1;
  }
  return 0;
}

int dg_graph_prime(dg_graph *g, uint32_t chunk, dg_op *ops, uint32_t max_ops) {
  uint32_t rows = chunk < g->capacity ? chunk : g->capacity;
  uint32_t count = 0;
  return dg_graph_build(g, 0, rows, 1, ops, max_ops, &count);
}
