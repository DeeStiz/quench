// Dory2.0 adapter (QD_ARCH_DORY2): NVIDIA's looped GDP and attention decoder over
// the shared Metal 4 runtime. Every loop keeps its own keys, values and GDP state.
//
// Streamed requests reuse the live conversation, its prompt snapshots and
// host-parked conversations through the shared store (conversation_park.h).
// Attention is position indexed. The GDP state is not, so a block that checks
// copied IDs leaves it alone, and commit() then moves it over the accepted rows.
#include "adapter.h"
#include "dory2_graph.h"
#include "row_engine.h"
#include "stage_device.h"
#include "verify_width.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DORY2_VARIANTS = 128 };

typedef struct {
  qd_rows run;
  dory2_graph g;
  int opened;
} dory2_engine;

#define EFAIL(e, ...) qd_rows_fail((e)->g.error, sizeof (e)->g.error, __VA_ARGS__)

// ---- Weights and state ------------------------------------------------------

static uint32_t buffer(dory2_engine *e, uint64_t bytes) {
  int h = stage_buffer((size_t)bytes);
  if (h > 0)
    return (uint32_t)h;
  EFAIL(e, "cannot allocate %llu-byte buffer", (unsigned long long)bytes);
  return 0;
}

static int weight_buffer(void *context, uint64_t bytes, uint32_t *handle, void **data) {
  *handle = buffer(context, bytes);
  *data = *handle ? stage_data(*handle) : NULL;
  if (!*data)
    return -1;
  stage_pin_buffers();
  return 0;
}

static int alloc_state(dory2_engine *e) {
  dory2_graph *g = &e->g;
  const dory2_config *c = &g->c;
  const int verify = e->run.copier.gram != 0;
  const uint32_t cap = g->capacity, rows = verify ? DORY2_VERIFY_ROWS : 1u;
  const uint32_t chunk = qd_work_rows(e->run.options.chunk, rows, cap);
  const uint32_t blocks = (c->vocab + QD_ARGMAX_SPAN - 1u) / QD_ARGMAX_SPAN;
  if (!(g->io_ids = buffer(e, (uint64_t)chunk * 4u)) || !(g->dummy = buffer(e, 256)) ||
      !(g->logits = buffer(e, (uint64_t)rows * c->vocab * 2u)) ||
      !(g->pairs = buffer(e, (uint64_t)blocks * 8u)) || !(g->token = buffer(e, 64)) ||
      !(g->row_vals = buffer(e, rows * 64u * 4u)) || !(g->row_ids = buffer(e, rows * 64u * 4u)) ||
      !(g->row_tokens = buffer(e, rows * 4u)))
    return -1;
  qd_park_layout layout = {.visits = g->visits, .logits = g->logits, .token = g->token,
                           .vocab = c->vocab, .kv_heads = 1,
                           .kv_row_bytes = dory2_kv_dim(c) * 2u, .capacity = cap};
  uint64_t kept, logits;
  dory2_verify_bytes(c, &kept, &logits);
  for (uint32_t i = 0; i < g->visits; ++i) {
    dory2_visit *v = &g->visit[i];
    const int gdp = c->kind[v->layer] == DORY2_GDP;
    uint64_t a, b;
    dory2_visit_bytes(c, v->layer, cap, &a, &b);
    if (!(v->a = buffer(e, a)) || !(v->b = buffer(e, b)) ||
        (gdp && verify && (!(v->rows = buffer(e, kept)) || !(v->logits = buffer(e, logits)) ||
                           (!g->spare_a && !(g->spare_a = buffer(e, a))) ||
                           (!g->spare_b && !(g->spare_b = buffer(e, b))))))
      return -1;
    layout.state[i] = (qd_park_state){.kind = gdp ? 'L' : 'A', .a = v->a, .b = v->b,
                                      .a_bytes = a, .b_bytes = b};
    if (gdp)
      layout.conv_bytes = a, layout.rec_bytes = b;
  }
  qd_park_init(&e->run.park, &layout, e->run.options.park_count, e->run.options.park_bytes);
  e->run.history = malloc((size_t)cap * sizeof *e->run.history);
  e->run.ops = calloc(DORY2_MAX_OPS, sizeof *e->run.ops);
  e->run.chunk_s = malloc(((size_t)cap + 1u) * sizeof *e->run.chunk_s);
  e->run.arch = QD_ARCH_DORY2;
  e->run.vocab = c->vocab;
  e->run.io_ids = g->io_ids;
  e->run.logits = g->logits;
  e->run.token = g->token;
  e->run.row_tokens = g->row_tokens;
  return e->run.history && e->run.ops && e->run.chunk_s ? 0 : EFAIL(e, "out of memory");
}

static int scratch_buffer(void *context, uint64_t bytes) {
  (void)context;
  return stage_buffer((size_t)bytes);
}

// ---- Running ----------------------------------------------------------------

static_assert(DORY2_STATE == (int)QD_ROWS_STATE && DORY2_LAST == (int)QD_ROWS_LAST &&
              DORY2_VERIFY == (int)QD_ROWS_VERIFY);

// Only a prompt starts at position 0, with nothing in flight.
static int build(void *graph, uint32_t start, uint32_t rows, int output, qd_op *ops,
                 uint32_t *count) {
  dory2_graph *g = graph;
  for (uint32_t i = 0; !start && i < g->visits; ++i) {
    const dory2_visit *v = &g->visit[i];
    if (g->c.kind[v->layer] != DORY2_GDP)
      continue;
    uint64_t a, b;
    dory2_visit_bytes(&g->c, v->layer, g->capacity, &a, &b);
    memset(stage_data(v->a), 0, a);
    memset(stage_data(v->b), 0, b);
  }
  return dory2_graph_build(g, start, rows, output, ops, DORY2_MAX_OPS, count);
}

// Keep the first rows of the verify block that began at start.
static int commit(dory2_engine *e, uint32_t start, uint32_t rows) {
  uint32_t count;
  if (dory2_graph_commit(&e->g, rows, e->run.ops, DORY2_MAX_OPS, &count) ||
      qd_graph_cache_run(&e->run.cache, e->run.ops, count, &e->run.gpu_seconds, e->g.error,
                         sizeof e->g.error))
    return -1;
  e->run.pos = start + rows;
  return 0;
}

// Decode from the logits the prefill left, or resume `ts`. Each step forwards
// the last ID, plus copied IDs when the copier proposes some; a copy is accepted
// while it equals the ID drawn from the model's own logits.
static int decode(dory2_engine *e, const qd_rows_job *j, const qd_turn_state *ts) {
  const qd_engine_request *q = j->q;
  qd_engine_result *r = j->r;
  uint32_t *h = e->run.history, V = e->g.c.vocab;
  uint32_t block[DORY2_VERIFY_ROWS], drafts = 0, row = 0, block_start = 0, n = 0;
  int verified = 0, pending = ts != NULL, status = -1;
  double first_at = qd_rows_now(), gpu0 = e->run.gpu_seconds;
  uint32_t id = 0;
  qd_step_pipeline p = {0};
  if (ts)
    n = ts->generated, id = ts->pending_id;
  for (;;) {
    if (!pending) {
      int64_t choice = qd_rows_pick(&e->run, j, verified, verified ? row : 0);
      if (choice < 0) {
        EFAIL(e, "no finite logits, or no ID may come next");
        goto done;
      }
      id = (uint32_t)choice;
      if (!n)
        r->first_id_s = (first_at = qd_rows_now()) - j->start;
      if (j->out)
        j->out[n] = id;
      uint32_t emitted = id;
      ++n;
      int stop = 0;
      for (uint32_t s = 0; s < j->stop_count; ++s)
        stop |= j->stops[s] == id;
      if (q->emit && q->emit(q->context, &emitted, 1))
        stop = 1;
      id = emitted; // emit may replace the last ID
      const int accepted = verified && row < drafts && id == block[row + 1u];
      if (accepted)
        ++r->mtp[1], ++r->copy[2];
      stop |= n >= j->max_tokens;
      if (verified && (stop || !accepted)) {
        if (commit(e, block_start, row + 1u))
          goto done;
        if (stop) {
          // As after a one-row step: the last consumed row's logits and greedy ID in row 0.
          uint16_t *all = stage_data(e->g.logits);
          memmove(all, all + (size_t)row * V, (size_t)V * sizeof *all);
          *(uint32_t *)stage_data(e->g.token) = ((uint32_t *)stage_data(e->g.row_tokens))[row];
        }
      }
      if (stop)
        break;
      if (id >= V) {
        EFAIL(e, "replacement token outside vocabulary");
        goto done;
      }
      if (j->sampling)
        qs_record(e->run.sampler, id);
      if (e->run.reusing) // consumed by the accepted row or the next step
        qd_park_push_live(&e->run.park, id);
      h[j->prompt + n - 1u] = id;
      if (accepted) {
        ++row;
        continue;
      }
      if (verified)
        qd_copy_observe(&e->run.copier, drafts, row);
      if (q->preempt_check && q->turn_out && q->preempt_check(q->context, n)) {
        qd_step_discard(&p);
        int st = qd_rows_pause(&e->run, j, n, j->gpu_base + e->run.gpu_seconds - gpu0);
        if (st < 0)
          goto done;
        if (st)
          break;
      }
    }
    pending = 0;
    block[0] = id;
    drafts = j->copies ? qd_copy_propose(&e->run.copier, h, j->prompt + n, j->max_tokens - n,
                                         block + 1)
                       : 0;
    if (drafts > DORY2_VERIFY_ROWS - 1u)
      drafts = DORY2_VERIFY_ROWS - 1u;
    block_start = e->run.pos;
    row = 0;
    verified = drafts != 0;
    ++r->mtp[2];
    if (drafts) {
      qd_step_discard(&p);
      ++r->copy[0], r->copy[1] += drafts;
      r->mtp[0] += drafts, ++r->mtp[3];
      if (qd_rows_run(&e->run, block, drafts + 1u, QD_ROWS_VERIFY))
        goto done;
    } else if (qd_rows_step(&e->run, id, n + 1u < j->max_tokens, &p)) {
      goto done;
    }
  }
  status = 0;
done:
  qd_step_discard(&p);
  r->generated = n;
  r->decode_wall_s = qd_rows_now() - first_at;
  r->decode_gpu_s = j->gpu_base + e->run.gpu_seconds - gpu0;
  r->variants = qd_graph_cache_count(&e->run.cache);
  r->evictions = (uint32_t)e->run.cache.evictions;
  r->scratch_bytes = e->g.scratch.bytes;
  return status;
}

static int run_request(dory2_engine *e, const qd_engine_request *q, uint32_t *out,
                       qd_engine_result *r) {
  if (qd_rows_check(&e->run, q))
    return -1;
  if (q->vision)
    return EFAIL(e, "Dory2.0 takes no images");
  qd_rows_job j;
  if (qd_rows_start(&e->run, q, out, r, &j))
    return -1;
  int st = qd_rows_prefill(&e->run, q, r);
  if (st < 0 || (!st && decode(e, &j, NULL)))
    return -1;
  e->run.failed = 0;
  return 0;
}

static int dory2_generate(qd_adapter *a, const uint32_t *ids, uint32_t count, uint32_t tokens,
                          uint32_t *out, qd_engine_result *r) {
  dory2_engine *e = (dory2_engine *)a;
  qd_rows_begin(&e->run, r);
  qd_engine_request q = {.ids = ids, .count = count, .max_tokens = tokens};
  return run_request(e, &q, out, r);
}

static int dory2_stream(qd_adapter *a, const qd_engine_request *q, qd_engine_result *r) {
  dory2_engine *e = (dory2_engine *)a;
  qd_rows_begin(&e->run, r);
  if (q->turn_out)
    *q->turn_out = NULL;
  if (!q->resume_turn)
    return run_request(e, q, NULL, r);
  qd_rows_job j;
  if (qd_rows_resume(&e->run, q, r, &j) || decode(e, &j, q->resume_turn))
    return -1;
  e->run.failed = 0;
  return 0;
}

// ---- Lifecycle --------------------------------------------------------------

static void dory2_close(qd_adapter *a) {
  dory2_engine *e = (dory2_engine *)a;
  if (!e)
    return;
  qs_close(e->run.sampler);
  qd_copy_free(&e->run.copier);
  qd_park_free(&e->run.park);
  if (e->opened)
    stage_close();
  qd_scratch_free(&e->g.scratch);
  qd_graph_cache_free(&e->run.cache);
  free(e->run.history);
  free(e->run.ops);
  free(e->run.chunk_s);
  free(e);
}

// The kernels that a step of this many rows names.
static int prewarm_rows(dory2_engine *e, uint32_t rows, dory2_output output) {
  static const char *names[DORY2_MAX_OPS];
  uint32_t count;
  if (dory2_graph_build(&e->g, 0, rows, (int)output, e->run.ops, DORY2_MAX_OPS, &count))
    return -1;
  for (uint32_t i = 0; i < count; ++i)
    names[i] = e->run.ops[i].kernel;
  return stage_compile_pipelines(names, count);
}

static int prewarm(dory2_engine *e) {
  double t = qd_rows_now();
  if (prewarm_rows(e, 1, DORY2_LAST) || prewarm_rows(e, e->run.options.chunk, DORY2_LAST) ||
      (e->run.copier.gram && e->g.capacity >= DORY2_VERIFY_ROWS &&
       (prewarm_rows(e, 8, DORY2_VERIFY) || prewarm_rows(e, DORY2_VERIFY_ROWS, DORY2_VERIFY))))
    return EFAIL(e, "cannot compile Dory2.0 pipelines");
  if (stage_warm_residency() < 0)
    return EFAIL(e, "cannot make the Dory2.0 weights resident");
  e->run.prewarm_s = qd_rows_now() - t;
  return 0;
}

static int open_engine(dory2_engine *e, const char *directory, const char *metallib) {
  dory2_graph *g = &e->g;
  const qd_engine_options *o = &e->run.options;
  if (o->depth || o->vocab_limit || (o->dflash_dir && *o->dflash_dir) ||
      (o->copy_gram && !o->batch_verify) || o->copy_gram > 64 ||
      o->copy_limit > QD_ENGINE_COPY_LIMIT || (!o->copy_gram && o->copy_limit))
    return EFAIL(e, "Dory2.0 drafts with --copy-drafts only (use --mtp 0)");
  if (o->kv_cache_q4)
    return EFAIL(e, "Dory2.0 requires --kv-cache bf16");
  if ((o->prefix_dir && *o->prefix_dir) || o->prefix_bytes)
    return EFAIL(e, "Dory2.0 has no disk prefix reuse");
  if (dory2_config_load(directory, &g->c, g->error, sizeof g->error) || dory2_graph_visits(g))
    return -1;
  uint32_t limit = g->c.max_positions < QD_ENGINE_MAX_CAPACITY ? g->c.max_positions : QD_ENGINE_MAX_CAPACITY;
  if (!e->run.options.capacity)
    e->run.options.capacity = limit < 32768u ? limit : 32768u;
  if (e->run.options.capacity > limit)
    return EFAIL(e, "capacity %u exceeds %u positions", e->run.options.capacity, limit);
  if (!e->run.options.chunk || e->run.options.chunk > QD_MAX_CHUNK)
    e->run.options.chunk = 2048;
  if (e->run.options.chunk > e->run.options.capacity)
    e->run.options.chunk = e->run.options.capacity;
  g->capacity = e->run.options.capacity;
  g->scratch.create = scratch_buffer;
  g->scratch.lowest_handle = 1;
  g->scratch.limit = o->scratch_limit ? o->scratch_limit : QD_ENGINE_SCRATCH_LIMIT;
  e->run.copier.gram = o->copy_gram;
  e->run.copier.limit = o->copy_limit ? o->copy_limit : QD_ENGINE_COPY_LIMIT;
  if (qd_graph_cache_init(&e->run.cache, o->variant_limit ? o->variant_limit : DORY2_VARIANTS))
    return EFAIL(e, "out of memory");
  if (dory2_ops_register())
    return EFAIL(e, "cannot register Dory2.0 kernels");
  qd_checkpoint *ck = qd_checkpoint_open(directory, g->error, sizeof g->error);
  if (!ck)
    return -1;
  const dory2_host host = {.context = e, .buffer = weight_buffer};
  int status = 0;
  if (stage_open(metallib))
    status = EFAIL(e, "%s", stage_open_error());
  else
    e->opened = 1;
  const double t = qd_rows_now();
  // The first buffer gets handle 0, which means none everywhere else.
  if (!status && stage_buffer(1) < 0)
    status = EFAIL(e, "cannot allocate a buffer");
  if (!status)
    status = dory2_weights_load(&g->c, ck, &host, &g->w, g->error, sizeof g->error);
  qd_checkpoint_close(ck);
  if (status || alloc_state(e))
    return -1;
  e->run.bind_s = qd_rows_now() - t;
  return dory2_graph_prime(g, e->run.options.chunk, e->run.copier.gram != 0, e->run.ops,
                           DORY2_MAX_OPS) ||
         (o->prewarm && prewarm(e));
}

static qd_adapter *dory2_open(const char *directory, const char *metallib,
                              const qd_engine_options *options, char *error, size_t size) {
  dory2_engine *e = calloc(1, sizeof *e);
  if (!e) {
    qd_rows_fail(error, size, "out of memory");
    return NULL;
  }
  e->run.options = *options;
  e->run.graph = &e->g;
  e->run.build = build;
  e->run.error = e->g.error;
  e->run.error_size = sizeof e->g.error;
  if (open_engine(e, directory, metallib)) {
    qd_rows_fail(error, size, "%s", e->g.error);
    dory2_close((qd_adapter *)e);
    return NULL;
  }
  return (qd_adapter *)e;
}

static uint32_t dory2_capacity(const qd_adapter *a) {
  return ((const dory2_engine *)a)->run.options.capacity;
}
static double dory2_warm(qd_adapter *a) { return a ? stage_warm_residency() : -1.0; }
static const char *dory2_error(const qd_adapter *a) { return ((const dory2_engine *)a)->g.error; }
static const char *dory2_draft_mode(const qd_adapter *a) {
  return ((const dory2_engine *)a)->run.copier.gram ? "copy" : "plain";
}
static const uint16_t *dory2_logits(const qd_adapter *a, uint32_t *count) {
  const dory2_engine *e = (const dory2_engine *)a;
  if (count)
    *count = e->g.c.vocab;
  return stage_data(e->g.logits);
}
static uint32_t dory2_layers(const qd_adapter *a) { return ((const dory2_engine *)a)->g.c.layers; }
static uint32_t dory2_shed(qd_adapter *a, int level, uint64_t *freed) {
  return qd_park_shed(&((dory2_engine *)a)->run.park, level, freed);
}

const qd_adapter_ops qd_dory2_adapter_ops = {
    .arch = QD_ARCH_DORY2,
    .name = "dory2",
    .open = dory2_open,
    .close = dory2_close,
    .generate = dory2_generate,
    .stream = dory2_stream,
    .capacity = dory2_capacity,
    .warm = dory2_warm,
    .error = dory2_error,
    .draft_mode = dory2_draft_mode,
    .logits = dory2_logits,
    .logical_layers = dory2_layers,
    .shed_parked = dory2_shed,
};
