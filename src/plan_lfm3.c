// Memory plan for LFM3: weights from the shared binder, the adapter's state
// buffers (src/lfm3.c) and its graph builder on a counting pool.
#include "lfm3_draft.h"
#include "model_plan_internal.h"

#include <stdio.h>
#include <stdlib.h>

static int packed_bytes(void *context, q35_matrix *w, const char *name, uint32_t rows,
                        uint32_t columns) {
  uint64_t n = (uint64_t)rows * columns;
  (void)name;
  *(uint64_t *)context += qd_pg(n * w->bits / 8u) + 2u * qd_pg(n / w->group * 2u);
  return 0;
}

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  qd_bind_bytes b;
  if (qd_plan_bind_checkpoint(s->checkpoint, QD_BACKBONE, 0, &b)) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->weights = b.total;
  p->weight_copies = b.copies;
  p->weight_duplicates = b.duplicates;
  p->largest_buffer = b.largest;
  p->weight_buffers = b.buffers;
  if (!o->dflash_dir)
    return 0;
  lfm3_config c;
  lfm3_draft d;
  if (lfm3_config_load(s->directory, &c, error, size))
    return -1;
  qd_checkpoint *ck = lfm3_draft_open(o->dflash_dir, &c, &d, error, size);
  if (!ck)
    return -1;
  int st = qd_plan_bind_selected(ck, QD_BACKBONE, lfm3_draft_stored, &b);
  lfm3_draft_packed(&d, packed_bytes, &b.total);
  qd_checkpoint_close(ck);
  if (st) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->draft_weights = b.total;
  p->largest_buffer = qd_max64(p->largest_buffer, b.largest);
  return 0;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  lfm3_config c;
  if (lfm3_config_load(s->directory, &c, error, size))
    return -1;
  const char *prefix = lfm3_prefix(s->checkpoint);
  if (o->nvfp4 || !prefix) {
    snprintf(error, size, o->nvfp4 ? "LFM3 requires --kv-cache bf16" : "no LFM3 text decoder");
    return -1;
  }
  p->max_capacity = c.max_positions < QD_ENGINE_MAX_CAPACITY ? c.max_positions
                                                             : QD_ENGINE_MAX_CAPACITY;
  uint32_t cap = o->capacity, chunk = o->chunk < cap ? o->chunk : cap;
  for (uint32_t i = 0; i < c.layers; ++i) {
    uint64_t a, b;
    lfm3_state_bytes(&c, i, cap, chunk, &a, &b);
    int full = c.kind[i] == LFM3_FULL;
    qd_plan_add(p, full ? &p->kv : &p->state, qd_pg(a));
    if (b)
      qd_plan_add(p, full ? &p->kv : &p->state, qd_pg(b));
    if (full)
      p->per_position += 4ull * lfm3_kv_dim(&c);
  }
  lfm3_draft d;
  if (o->dflash_dir) {
    qd_checkpoint *ck = lfm3_draft_open(o->dflash_dir, &c, &d, error, size);
    if (!ck)
      return -1;
    qd_checkpoint_close(ck);
    for (uint32_t i = 0; i < 2u * LFM3_DRAFT_LAYERS; ++i)
      qd_plan_add(p, &p->kv, qd_pg(lfm3_draft_kv_bytes(&d, cap)));
    p->per_position += 4ull * LFM3_DRAFT_LAYERS * d.kv_heads * LFM3_HEAD_DIM;
    p->state += qd_pg(LFM3_DRAFT_BLOCK * 4u) + qd_pg(LFM3_DRAFT_SLOTS * LFM3_DRAFT_RANK * 2u) +
                2u * qd_pg(LFM3_DRAFT_SLOTS * LFM3_DRAFT_TOPK * 4u);
  }
  int block = o->dflash_dir || (o->copy_gram && o->batch_verify);
  uint32_t rows = block ? LFM3_VERIFY_ROWS : 1u;
  qd_plan_add(p, &p->state, qd_pg((uint64_t)rows * c.vocab * 2u));
  p->state += qd_pg((uint64_t)chunk * 4u) + qd_pg(256) + qd_pg(64) +
              qd_pg((c.vocab + Q35_ARGMAX_SPAN - 1u) / Q35_ARGMAX_SPAN * 8u) +
              2u * qd_pg(rows * 64u * 4u) + qd_pg(rows * 4u);

  lfm3_graph *g = calloc(1, sizeof *g);
  qd_op *ops = calloc(LFM3_MAX_OPS, sizeof *ops);
  if (!g || !ops) {
    free(g), free(ops);
    snprintf(error, size, "out of memory");
    return -1;
  }
  g->c = c;
  g->capacity = cap;
  g->draft = o->dflash_dir ? &d : NULL;
  // The builder asks only whether the MLP is packed.
  for (uint32_t i = 0; i < qd_checkpoint_count(s->checkpoint); ++i) {
    char name[128];
    snprintf(name, sizeof name, "%slayers.0.feed_forward.w1.weight", prefix);
    const qd_tensor *t = qd_checkpoint_tensor(s->checkpoint, i);
    if (!strcmp(t->name, name) && t->dtype == QD_TYPE_U32)
      g->layer[0].gate.bits = t->columns == c.hidden / 8u ? 4u : 8u;
  }
  qd_plan_counter counter = {0};
  g->scratch = qd_plan_pool(&counter, 0);
  int st = lfm3_graph_prime(g, chunk, block ? rows : 0, ops, LFM3_MAX_OPS);
  if (st)
    snprintf(error, size, "%s", g->error);
  else
    qd_plan_take_scratch(p, &g->scratch, &counter);
  qd_scratch_free(&g->scratch);
  free(ops);
  free(g);
  return st;
}

const qd_family_planner qd_plan_lfm3 = {weights, runtime, lfm3_validate_checkpoint};
