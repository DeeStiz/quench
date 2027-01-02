// Memory plan for LFM3: weights from the shared binder, the adapter's state
// buffers (src/lfm3.c) and its graph builder on a counting pool.
#include "lfm3_graph.h"
#include "plan_block_draft.h"
#include "verify_width.h"
#include "model_plan_internal.h"

#include <stdio.h>
#include <stdlib.h>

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
  if (lfm3_config_load(s->directory, &c, error, size))
    return -1;
  const block_draft_target target = lfm3_draft_target(&c);
  return qd_plan_draft_weights(o->dflash_dir, &target, p, error, size);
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
  p->max_capacity = (uint32_t)qd_min64(c.max_positions, p->max_capacity);
  int block = o->dflash_dir || (o->copy_gram && o->batch_verify);
  uint32_t rows = block ? LFM3_VERIFY_ROWS : 1u;
  uint32_t cap = o->capacity, chunk = qd_work_rows(o->chunk, rows, cap);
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
  block_draft d;
  const block_draft_target target = lfm3_draft_target(&c);
  if (o->dflash_dir && qd_plan_draft_state(o->dflash_dir, &target, cap, o->chunk, &d, p, error, size))
    return -1;
  qd_plan_add(p, &p->state, qd_pg((uint64_t)rows * c.vocab * 2u));
  p->state += qd_pg((uint64_t)chunk * 4u) + qd_pg(256) + qd_pg(64) +
              qd_pg((c.vocab + QD_ARGMAX_SPAN - 1u) / QD_ARGMAX_SPAN * 8u) +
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
  g->gpu_cores = o->gpu_cores;
  g->draft = o->dflash_dir ? &d : NULL;
  qd_plan_counter counter = {0};
  g->scratch = qd_plan_pool(&counter, 0);
  int st = lfm3_graph_prime(g, o->chunk, block ? rows : 0, ops, LFM3_MAX_OPS);
  if (st)
    snprintf(error, size, "%s", g->error);
  else
    qd_plan_take_scratch(p, &g->scratch, &counter);
  qd_scratch_free(&g->scratch);
  free(ops);
  free(g);
  return st;
}

const qd_family_planner qd_plan_lfm3 = {.weights = weights, .runtime = runtime, .validate = lfm3_validate_checkpoint};
