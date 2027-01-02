// Memory plan for the families on the shared decoder: weights from the shared
// binder, the engine's state buffers (src/decoder.c) and its graph builder on
// a counting pool.
#include "decoder_graph.h"
#include "verify_width.h"
#include "model_plan_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int keep_resident(const char *name) { return !qd_moe_is_expert_tensor(name); }

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  qd_decoder_config c;
  if (qd_decoder_config_load(s->directory, &c, error, size) ||
      qd_decoder_check_tensors(&c, s->checkpoint, error, size))
    return -1;
  qd_bind_bytes b;
  int split = o->expert_bytes != 0 && c.experts && !c.exl3;
  if (o->dflash_dir ||
      (split ? qd_plan_bind_selected(s->checkpoint, QD_BACKBONE, keep_resident, &b)
             : qd_plan_bind_checkpoint(s->checkpoint, QD_BACKBONE, c.copied, &b))) {
    snprintf(error, size, o->dflash_dir ? "this model takes no draft model" : "out of memory");
    return -1;
  }
  // F16 norms get BF16 copies. EXL3 uses F16 factors directly, but expands
  // legacy I16 sign vectors into sixteen F16 values per word.
  for (uint32_t i = 0; i < qd_checkpoint_count(s->checkpoint); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(s->checkpoint, i);
    if (t->rank != 1)
      continue;
    uint64_t bytes = t->dtype == QD_TYPE_I16 ? qd_exl3_sign_bytes(t) : 0;
    const char *suffix = strrchr(t->name, '.');
    if (t->dtype == QD_TYPE_F16 && suffix && !strcmp(suffix, ".weight"))
      bytes = t->bytes;
    if (!bytes)
      continue;
    bytes = qd_pg(bytes);
    b.copies += bytes;
    b.total += bytes;
    b.largest = qd_max64(b.largest, bytes);
    ++b.buffers;
  }
  // Unpacked BF16 embed/unembed buffers created from kv_b_proj on load.
  if (c.kv_b_proj) {
    uint64_t eb = qd_pg((uint64_t)c.heads * c.latent_dim * c.latent_plain * 2u);
    uint64_t ub = qd_pg((uint64_t)c.heads * c.latent_value * c.latent_dim * 2u);
    b.copies += (eb + ub) * c.layers;
    b.total += (eb + ub) * c.layers;
    b.largest = qd_max64(b.largest, qd_max64(eb, ub));
    b.buffers += 2u * c.layers;
  }
  p->weights = b.total;
  p->weight_copies = b.copies;
  p->weight_duplicates = b.duplicates;
  p->largest_buffer = b.largest;
  p->weight_buffers = b.buffers;
  return 0;
}

// Latent attention and experts take packed matrices only. Which width they have
// makes no difference to the scratch.
static void pack_placeholders(qd_decoder_graph *g) {
  const qd_matrix w = {.bits = 4, .group = 64};
  for (uint32_t i = 0; i < g->c.layers; ++i) {
    qd_latent_layer *a = &g->layer[i].latent;
    qd_expert_layer *e = &g->layer[i].experts;
    a->q_down = a->q_up = a->kv_down = w;
    if (!g->c.kv_b_proj)
      a->embed = a->unembed = w;
    e->gate = e->up = e->down = w;
    if (g->c.mxfp4) {
      e->router = (qd_matrix){.bits = 8, .group = 64};
      e->gate.group = e->up.group = e->down.group = 32;
    }
  }
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  qd_decoder_config c;
  if (qd_decoder_config_load(s->directory, &c, error, size) ||
      qd_decoder_check_tensors(&c, s->checkpoint, error, size))
    return -1;
  if (!qd_decoder_kv_supported(&c, o->nvfp4)) {
    snprintf(error, size,
             o->nvfp4 == QD_KV_Q8 || o->nvfp4 == QD_KV_K8V4
                 ? "this checkpoint requires --kv-cache bf16 (quantized KV needs GQA head_dim 128)"
                 : "this model requires --kv-cache bf16");
    return -1;
  }
  p->max_capacity = (uint32_t)qd_min64(c.max_positions, p->max_capacity);
  uint32_t cap = o->capacity, chunk = o->chunk < cap ? o->chunk : cap;
  uint64_t k_row = qd_decoder_cache_k_row(&c, o->nvfp4);
  uint64_t v_row = qd_decoder_cache_v_row(&c, o->nvfp4);
  for (uint32_t i = 0; i < c.layers; ++i) {
    qd_plan_add(p, &p->kv, qd_pg((uint64_t)cap * k_row));
    if (!c.latent)
      qd_plan_add(p, &p->kv, qd_pg((uint64_t)cap * v_row));
  }
  p->per_position = (uint64_t)c.layers * (k_row + v_row);
  bool verify = o->copy_gram && o->batch_verify;
  uint32_t rows = verify ? QD_DECODER_VERIFY_ROWS : 1u;
  qd_plan_add(p, &p->state, qd_pg((uint64_t)rows * c.vocab * 2u));
  uint32_t work = qd_work_rows(chunk, rows, cap);
  p->state += qd_pg((uint64_t)work * 4u) + qd_pg(256) + qd_pg(64) + qd_pg(qd_decoder_rotary(&c) * 2u) +
              qd_pg((c.vocab + QD_ARGMAX_SPAN - 1u) / QD_ARGMAX_SPAN * 8u) +
              2u * qd_pg(rows * 64u * 4u) + qd_pg(rows * 4u);

  qd_decoder_graph *g = calloc(1, sizeof *g);
  qd_op *ops = calloc(QD_DECODER_MAX_OPS, sizeof *ops);
  int st = -1;
  if (g && ops) {
    g->c = c;
    g->kv_mode = o->nvfp4;
    g->int8_prefill = o->int8_prefill && !c.exl3;
    g->capacity = cap;
    g->gpu_cores = o->gpu_cores;
    g->split = o->expert_bytes != 0 && c.experts && !c.exl3;
    qd_plan_counter counter = {0};
    g->scratch = qd_plan_pool(&counter, 0);
    if (c.latent || (c.experts && !c.exl3))
      pack_placeholders(g);
    st = qd_decoder_graph_prime(g, chunk, verify ? rows : 0, ops, QD_DECODER_MAX_OPS);
    if (st)
      snprintf(error, size, "%s", g->error);
    else
      qd_plan_take_scratch(p, &g->scratch, &counter);
    qd_scratch_free(&g->scratch);
  } else {
    snprintf(error, size, "out of memory");
  }
  free(ops);
  free(g);
  return st;
}

static int decoder_experts(const qd_plan_source *s, uint64_t *least, uint64_t *all, char *error,
                           size_t size) {
  qd_decoder_config c;
  *least = *all = 0;
  if (qd_decoder_config_load(s->directory, &c, error, size))
    return -1;
  if (!c.experts || c.exl3)
    return 0;
  qd_moe_map map;
  if (qd_decoder_moe_map(&c, s->checkpoint, &map, error, size))
    return -1;
  if (map.files.layers) {
    *least = qd_expert_store_least(&map.files);
    *all = qd_expert_store_all(&map.files);
  }
  qd_moe_map_free(&map);
  return 0;
}

const qd_family_planner qd_plan_decoder = {.weights = weights, .runtime = runtime,
                                           .validate = qd_decoder_validate_checkpoint,
                                           .experts = decoder_experts};
