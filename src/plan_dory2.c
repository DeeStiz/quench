// Memory plan for Dory2.0: the loader (src/dory2_weights.c) on a host that only
// counts, the adapter's state buffers (src/dory2.c), and its graph builder on a
// counting pool.
#include "dory2_graph.h"
#include "engine.h"
#include "model_plan_internal.h"
#include "verify_width.h"

#include <stdio.h>
#include <stdlib.h>

static int count_weight(void *context, uint64_t bytes, uint32_t *handle, void **data) {
  qd_memory_plan *p = context;
  p->weight_copies += qd_pg(bytes);
  ++p->weight_buffers;
  qd_plan_add(p, &p->weights, qd_pg(bytes));
  *handle = QD_PLAN_HANDLE;
  *data = NULL;
  return 0;
}

static int weights(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  (void)o;
  dory2_config c;
  if (dory2_config_load(s->directory, &c, error, size))
    return -1;
  dory2_weights *w = calloc(1, sizeof *w);
  const dory2_host host = {.context = p, .buffer = count_weight};
  const int status = w ? dory2_weights_load(&c, s->checkpoint, &host, w, error, size) : -1;
  if (!w)
    snprintf(error, size, "out of memory");
  free(w);
  return status;
}

static int state(dory2_graph *g, const qd_plan_settings *o, qd_memory_plan *p) {
  const dory2_config *c = &g->c;
  const int verify = o->copy_gram && o->batch_verify;
  const uint32_t cap = o->capacity, rows = verify ? DORY2_VERIFY_ROWS : 1u;
  uint64_t kept, logits, spare = 0;
  dory2_verify_bytes(c, &kept, &logits);
  if (dory2_graph_visits(g))
    return -1;
  for (uint32_t i = 0; i < g->visits; ++i) {
    const uint32_t layer = g->visit[i].layer;
    const int full = c->kind[layer] == DORY2_ATTENTION;
    uint64_t a, b;
    dory2_visit_bytes(c, layer, cap, &a, &b);
    qd_plan_add(p, full ? &p->kv : &p->state, qd_pg(a));
    qd_plan_add(p, full ? &p->kv : &p->state, qd_pg(b));
    if (full)
      p->per_position += 4ull * dory2_kv_dim(c);
    else if (verify)
      p->state += qd_pg(kept) + qd_pg(logits), spare = qd_pg(a) + qd_pg(b);
  }
  qd_plan_add(p, &p->state, qd_pg((uint64_t)rows * c->vocab * 2u));
  p->state += spare + qd_pg(qd_work_rows(o->chunk, rows, cap) * 4ull) + qd_pg(256) + qd_pg(64) +
              qd_pg((c->vocab + QD_ARGMAX_SPAN - 1u) / QD_ARGMAX_SPAN * 8u) +
              2u * qd_pg(rows * 64u * 4u) + qd_pg(rows * 4u);
  return 0;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  dory2_graph *g = calloc(1, sizeof *g);
  qd_op *ops = calloc(DORY2_MAX_OPS, sizeof *ops);
  int status = -1;
  if (!g || !ops) {
    snprintf(error, size, "out of memory");
  } else if (o->nvfp4) {
    snprintf(error, size, "Dory2.0 requires --kv-cache bf16");
  } else if (!dory2_config_load(s->directory, &g->c, error, size)) {
    p->max_capacity = (uint32_t)qd_min64(g->c.max_positions, p->max_capacity);
    g->capacity = o->capacity;
    g->gpu_cores = o->gpu_cores;
    qd_plan_counter counter = {0};
    g->scratch = qd_plan_pool(&counter, 0);
    status = state(g, o, p) || dory2_graph_prime(g, o->chunk, o->copy_gram && o->batch_verify, ops,
                                                 DORY2_MAX_OPS) ? -1 : 0;
    if (status)
      snprintf(error, size, "%s", g->error);
    else
      qd_plan_take_scratch(p, &g->scratch, &counter);
    qd_scratch_free(&g->scratch);
  }
  free(ops);
  free(g);
  return status;
}

const qd_family_planner qd_plan_dory2 = {.weights = weights, .runtime = runtime,
                                         .validate = dory2_validate_checkpoint};
