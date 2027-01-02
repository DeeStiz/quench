// Memory plan for Muse Glimmer 1.5 (packed INT4 or MLX affine text engine).
// Weights come from the shared untyped binder (zero-copy mmap for the codes,
// scales and offsets or biases; aligned copies for unaligned 1D BF16 norms);
// KV and sliding rings match src/muse_glimmer.c; scratch runs mg15_graph_prime
// on a counting pool.
#include "model_plan_internal.h"
#include "verify_width.h"
#include "muse_glimmer_config.h"
#include "muse_glimmer_graph.h"
#include "muse_glimmer_draft.h"

#include <stdio.h>
#include <stdlib.h>

static int weights(const qd_plan_source *s, const qd_plan_settings *o,
                   qd_memory_plan *p, char *error, size_t size) {
  qd_bind_bytes b;
  // typed = 0 keeps the three tensors of a matrix zero-copy wherever they
  // start. In the INT4 file some are at offset % 16 == 8, and MLX files can
  // place them at any byte.
  if (qd_plan_bind_checkpoint(s->checkpoint, QD_BACKBONE, 0, &b)) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->weights = b.total;
  p->weight_copies = b.copies;
  p->weight_duplicates = b.duplicates;
  p->largest_buffer = b.largest;
  p->weight_buffers = b.buffers;
  if (o->dflash_dir) {
    mg15_config c;
    if (mg15_parse_config(s->directory, &c, error, size))
      return -1;
    qd_checkpoint *ck = mgdf_checkpoint(o->dflash_dir, &c, error, size);
    if (!ck)
      return -1;
    int rc = qd_plan_bind_checkpoint(ck, QD_BACKBONE, 0, &b);
    qd_checkpoint_close(ck);
    if (rc) {
      snprintf(error, size, "cannot plan Glimmer assistant weights");
      return -1;
    }
    p->draft_weights = b.total;
    p->largest_buffer = qd_max64(p->largest_buffer, b.largest);
  }
  return 0;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o,
                   qd_memory_plan *p, char *error, size_t size) {
  // Kernels depend on how an affine file stores its scales and biases.
  mg15_config c;
  if (mg15_parse_config(s->directory, &c, error, size) ||
      (c.affine && mg15_check_tensors(&c, s->checkpoint, error, size)))
    return -1;
  if (o->nvfp4) {
    snprintf(error, size, "Muse Glimmer 1.5 requires --kv-cache bf16");
    return -1;
  }
  uint32_t max_cap = (uint32_t)qd_min64(c.max_positions, p->max_capacity);
  p->max_capacity = max_cap;
  uint32_t cap = o->capacity;
  int copies = o->copy_gram && o->batch_verify;
  uint32_t verify = (o->dflash_dir || copies) ? MGDF_MAX_VERIFY : 1u;
  uint32_t chunk = qd_work_rows(o->chunk, copies ? MG15_BULK_MAX : verify, cap);
  uint32_t kv_dim = mg15_kv_dim(&c);
  uint32_t sliding = mg15_sliding_layers(&c);
  uint32_t global = c.layers - sliding;
  uint32_t slots = mg15_sliding_slots(&c, cap, chunk);
  uint64_t global_kv = qd_pg((uint64_t)cap * kv_dim * 2u);
  uint64_t sliding_kv = qd_pg((uint64_t)slots * kv_dim * 2u);
  p->kv = 2ull * global * global_kv;
  p->state = 2ull * sliding * sliding_kv;
  p->per_position = 2ull * global * kv_dim * 2u +
                    (cap < (uint64_t)c.sliding_window + chunk - 1u
                         ? 2ull * sliding * kv_dim * 2u
                         : 0u);
  p->largest_buffer = qd_max64(p->largest_buffer, qd_max64(global_kv, sliding_kv));
  // Fixed I/O buffers: io_ids, logits, token, dummy, plus optional bulk_x.
  uint64_t io = qd_pg((uint64_t)chunk * 4u) + qd_pg((uint64_t)c.vocab * 2u * verify) +
                qd_pg(4u * verify) + qd_pg(64u);
  int bulk = copies && chunk >= MG15_BULK_MIN;
  if (bulk)
    io += qd_pg((uint64_t)MG15_BULK_MAX * c.hidden * 2u);
  p->state += io;

  mg15_graph *g = calloc(1, sizeof *g);
  qd_op *ops = calloc(MG15_MAX_OPS, sizeof *ops);
  if (!g || !ops) {
    free(g), free(ops);
    snprintf(error, size, "out of memory");
    return -1;
  }
  mg15_draft d = {0};
  if (o->dflash_dir) {
    d.slots = slots + MGDF_BLOCK;
    g->draft = &d;
    uint64_t taps = qd_pg((uint64_t)chunk * MGDF_TAPS * MGDF_H * 2u);
    uint64_t layer = qd_pg((uint64_t)d.slots * MGDF_KV * 2u);
    p->state += qd_pg(MGDF_MAP_BYTES) + taps + 2ull * MGDF_LAYERS * layer +
                qd_pg(MGDF_BLOCK * 4u) + qd_pg((verify - 1u) * MGDF_RANK * 2u) +
                2u * qd_pg((verify - 1u) * MGDF_TOP * 4u);
    if (cap < (uint64_t)c.sliding_window + chunk - 1u)
      p->per_position += 2ull * MGDF_LAYERS * MGDF_KV * 2u;
    p->largest_buffer = qd_max64(p->largest_buffer, qd_max64(taps, layer));
  }
  g->cfg = c;
  mg15_graph_formats(g);
  g->capacity = cap;
  g->gpu_cores = o->gpu_cores;
  g->int8_prefill = o->int8_prefill;
  g->can_verify = o->dflash_dir || copies;
  g->dummy = g->io_ids = g->logits = g->token = QD_PLAN_HANDLE;
  if (bulk)
    g->bulk_x = QD_PLAN_HANDLE;
  qd_plan_counter counter = {0};
  g->scratch = qd_plan_pool(&counter, 0);
  int st = mg15_graph_prime(g, o->chunk, ops, MG15_MAX_OPS);
  if (st)
    snprintf(error, size, "%s", g->error);
  else
    qd_plan_take_scratch(p, &g->scratch, &counter);
  qd_scratch_free(&g->scratch);
  free(ops);
  free(g);
  return st;
}

static int validate(const char *directory, char *error, size_t size) {
  return mg15_validate_checkpoint(directory, error, size);
}

const qd_family_planner qd_plan_muse_glimmer = {.weights = weights, .runtime = runtime, .validate = validate};
