// Qwen4-Exp (Qwen3.8-Flash-Next) memory plan (src/qwen4_exp.c).
#include "model_plan_internal.h"
#include "ple_layout.h"
#include "qwen4_exp_graph.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int keep_resident(const char *name) { return !qd_moe_is_expert_tensor(name); }

static int has_expert_tensors(const qd_checkpoint *ck) {
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i)
    if (qd_moe_is_expert_tensor(qd_checkpoint_tensor(ck, i)->name))
      return 1;
  return 0;
}

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  qd_bind_bytes b;
  int split = o->expert_bytes && o->expert_bytes != QD_EXPERTS_ALL;
  int st = split ? qd_plan_bind_selected(s->checkpoint, QD_BACKBONE, keep_resident, &b)
                 : qd_plan_bind_checkpoint(s->checkpoint, QD_BACKBONE, 0, &b);
  if (st) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->weights = b.total;
  p->weight_copies = b.copies;
  p->weight_duplicates = b.duplicates;
  p->largest_buffer = b.largest;
  p->weight_buffers = b.buffers;
  p->host_bytes = qd_checkpoint_payload(s->checkpoint, QD_PLE);
  return 0;
}

typedef struct {
  q4x_graph g;
  qd_plan_counter counter;
  qd_op ops[Q4X_MAX_OPS];
} q4x_plan;

static void fill_placeholders(q4x_graph *g) {
  const qd_matrix m4 = {QD_PLAN_HANDLE, QD_PLAN_HANDLE, QD_PLAN_HANDLE, 4, 64};
  g->embed = g->head = m4;
  g->final_hc.norm = QD_PLAN_HANDLE;
  g->final_hc.down = g->final_hc.up = m4;
  if (g->c.has_ple) {
    uint32_t hd = q4x_ple_head_dim(&g->c);
    g->ple.packed = g->ple.scale = g->ple.conv_state = g->ple.conv1d = QD_PLAN_HANDLE;
    g->ple.norm_key = g->ple.norm_query = g->ple.norm_conv = QD_PLAN_HANDLE;
    g->ple.key = g->ple.value = m4;
    g->ple.row_bytes = hd / 2u + (hd / 32u) * 4u;
  }
  for (uint32_t l = 0; l < g->c.layers; ++l) {
    q4x_layer *L = &g->layer[l];
    L->attn_hc.norm = L->mlp_hc.norm = QD_PLAN_HANDLE;
    L->attn_hc.down = L->attn_hc.up = L->attn_hc.inject = m4;
    L->mlp_hc.down = L->mlp_hc.up = L->mlp_hc.inject = m4;
    L->attn_hc.has_inject = L->mlp_hc.has_inject = 1;
    L->qkv = L->z = L->a = L->b = L->lin_out = m4;
    L->conv_w = L->a_log = L->dt_bias = L->lin_norm = L->conv_state = L->rec_state = QD_PLAN_HANDLE;
    L->q = L->k = L->v = L->o = L->index_qk = m4;
    L->q_norm = L->k_norm = L->idx_q_norm = L->idx_k_norm = QD_PLAN_HANDLE;
    L->k_cache = L->v_cache = L->index_cache = L->positions = QD_PLAN_HANDLE;
    L->bank = g->capacity / 4u > 512u ? QD_PLAN_HANDLE : 0;
    L->moe.router = L->moe.gate = L->moe.up = L->moe.down = m4;
    L->sh_gate_w = L->sh_gate = L->sh_up = L->sh_down = m4;
  }
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  if (o->nvfp4 != QD_KV_BF16 && o->nvfp4 != QD_KV_NVFP4) {
    snprintf(error, size, "Qwen4-Exp does not support --kv-cache %s", qd_kv_name(o->nvfp4));
    return -1;
  }
  q4x_plan *w = calloc(1, sizeof *w);
  if (!w) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  q4x_graph *g = &w->g;
  int st = q4x_config_load(s->directory, &g->c, error, size);
  if (st) {
    free(w);
    return -1;
  }
  const q4x_config *c = &g->c;
  p->max_capacity = (uint32_t)qd_min64(c->max_positions, p->max_capacity);
  uint64_t cap = o->capacity, chunk = qd_min64(o->chunk, cap);
  uint64_t kv_row = o->nvfp4 ? 160ull : (uint64_t)c->head_dim * 2ull;
  uint64_t layer_kv = qd_pg((uint64_t)c->kv_heads * cap * kv_row);
  uint64_t idx_per = c->has_indexer ? (128ull * 2ull + 4ull + (cap / 4u > 512u ? 64ull : 0ull)) : 0ull;
  p->kv = c->attention_layers * (2 * layer_kv + (c->has_indexer ? qd_pg(cap * 256ull) + qd_pg(cap * 4ull) : 0ull));
  if (c->has_indexer && cap / 4u > 512u) {
    uint64_t bw = qd_round_up((cap + 3u) / 4u, 32u);
    p->kv += c->attention_layers * qd_pg(bw * 256ull);
  }
  p->per_position = c->attention_layers * (2ull * c->kv_heads * kv_row + idx_per);
  p->largest_buffer = qd_max64(p->largest_buffer, layer_kv);

  uint64_t conv_b = qd_pg((uint64_t)(c->lin_conv_kernel - 1u) * q4x_delta_qkv(c) * 2ull);
  uint64_t rec_b = qd_pg((uint64_t)c->lin_val_heads * c->lin_key_dim * c->lin_val_dim * 4ull);
  uint64_t ple_b = 0;
  if (c->has_ple) {
    uint64_t hd = q4x_ple_head_dim(c);
    uint64_t rb = hd / 2u + (hd / 32u) * 4u;
    ple_b = qd_pg(9ull * q4x_streams(c) * 2ull) + qd_pg(chunk * QD_PLE_HEADS * rb);
  }
  p->state = c->linear_layers * (conv_b + rec_b) + ple_b +
             qd_pg(chunk * 4ull) + qd_pg(256) + qd_pg((uint64_t)c->vocab * 2ull) +
             qd_pg(((uint64_t)c->vocab + QD_ARGMAX_SPAN - 1u) / QD_ARGMAX_SPAN * 8ull) +
             qd_pg(64) + (1u << 20);

  g->capacity = (uint32_t)cap;
  g->gpu_cores = o->gpu_cores;
  g->kv_cache_q4 = o->nvfp4;
  g->norm_offset = 1;
  g->split = o->expert_bytes && o->expert_bytes != QD_EXPERTS_ALL && c->experts != 0;
  g->io_ids = g->dummy = g->logits = g->pairs = g->token = QD_PLAN_HANDLE;
  fill_placeholders(g);
  g->scratch = qd_plan_pool(&w->counter, 0);
  if (q4x_ops_register() || q4x_graph_prime(g, (uint32_t)chunk, w->ops, Q4X_MAX_OPS)) {
    snprintf(error, size, "%s: %s", s->directory, g->error[0] ? g->error : "graph plan failed");
    st = -1;
  } else {
    qd_plan_take_scratch(p, &g->scratch, &w->counter);
  }
  qd_scratch_free(&g->scratch);
  free(w);
  return st;
}

static int validate(const char *directory, char *error, size_t size) {
  q4x_config *c = calloc(1, sizeof *c);
  int st = !c ? (snprintf(error, size, "out of memory"), -1)
              : q4x_config_load(directory, c, error, size);
  free(c);
  return st;
}

static int q4x_experts(const qd_plan_source *s, uint64_t *least, uint64_t *all, char *error,
                       size_t size) {
  *least = *all = 0;
  if (!has_expert_tensors(s->checkpoint))
    return 0;
  q4x_config *c = calloc(1, sizeof *c);
  if (!c) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  int st = q4x_config_load(s->directory, c, error, size);
  if (!st && c->experts) {
    qd_moe_map m;
    st = q4x_moe_map(c, s->checkpoint, NULL, &m, error, size);
    if (!st && m.files.layers) {
      *least = qd_expert_store_least(&m.files);
      *all = qd_expert_store_all(&m.files);
    }
    qd_moe_map_free(&m);
  }
  free(c);
  return st;
}

const qd_family_planner qd_plan_qwen4_exp = {
    .weights = weights, .runtime = runtime, .validate = validate, .experts = q4x_experts};
