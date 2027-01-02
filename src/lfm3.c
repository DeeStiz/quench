// LFM3 adapter (QD_ARCH_LFM3): Liquid's LFM3-VL text decoder over the shared
// Metal 4 runtime. BF16 or MLX affine weights, BF16 K/V rings, short
// convolutions whose inputs are kept in a ring too. A rejected draft row
// therefore needs no undo: the next block starts at an earlier position.
//
// Streamed requests reuse the live conversation, its prompt snapshots and
// host-parked conversations through the shared store (conversation_park.h). Full
// attention is position indexed; the sliding and convolution rings are its
// rolling state. See docs/lfm3.md.
#include "adapter.h"
#include "block_draft_run.h"
#include "hardware.h"
#include "lfm3_graph.h"
#include "row_engine.h"
#include "stage_device.h"
#include "draft_costs.h"
#include "weights_bind.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { LFM3_VARIANTS = 128 };

typedef struct {
  qd_rows run;
  lfm3_graph g;
  qd_weights *weights, *draft_weights;
  qd_checkpoint *draft_ck;
  block_draft draft; // in use when g.draft is set
  int opened;
  uint32_t max_drafts; // most draft rows to verify at once
  qd_draft_costs costs;
  uint64_t state_bytes[LFM3_MAX_LAYERS][2];
} lfm3_engine;

#define EFAIL(e, ...) qd_rows_fail((e)->g.error, sizeof (e)->g.error, __VA_ARGS__)

// ---- Weights ----------------------------------------------------------------

static const qd_bound_tensor *bound(lfm3_engine *e, const char *name) {
  for (uint32_t i = 0; i < qd_weights_count(e->weights); ++i) {
    const qd_bound_tensor *t = qd_weights_tensor(e->weights, i);
    if (!strcmp(t->name, name))
      return t;
  }
  EFAIL(e, "missing LFM3 tensor %s", name);
  return NULL;
}

static int vector(lfm3_engine *e, uint32_t *out, const char *stem, const char *name) {
  char full[256];
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  const qd_bound_tensor *t = bound(e, full);
  if (t)
    *out = t->handle;
  return t ? 0 : -1;
}

static int matrix(lfm3_engine *e, qd_matrix *out, const char *stem, const char *name,
                  uint32_t K) {
  char full[256];
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  const qd_bound_tensor *t = bound(e, full), *s = NULL, *b = NULL;
  if (!t)
    return -1;
  if (t->dtype == QD_TYPE_U32) {
    snprintf(full, sizeof full, "%s%s.scales", stem, name);
    s = bound(e, full);
    snprintf(full, sizeof full, "%s%s.biases", stem, name);
    b = s ? bound(e, full) : NULL;
    if (!b)
      return -1;
  }
  *out = (qd_matrix){.weight = t->handle, .scales = s ? s->handle : 0, .biases = b ? b->handle : 0};
  if (lfm3_matrix_format(t->dtype, t->columns, s ? s->columns : 0, K, &out->bits, &out->group))
    return EFAIL(e, "unsupported matrix %s", t->name);
  return 0;
}

static int bind_roles(lfm3_engine *e, const char *prefix) {
  lfm3_graph *g = &e->g;
  const lfm3_config *c = &g->c;
  uint32_t H = c->hidden;
  if (matrix(e, &g->embed, prefix, "embed_tokens", H) ||
      vector(e, &g->norm, prefix, "embedding_norm"))
    return -1;
  for (uint32_t i = 0; i < c->layers; ++i) {
    lfm3_layer *l = &g->layer[i];
    char s[128];
    snprintf(s, sizeof s, "%slayers.%u.", prefix, i);
    if (vector(e, &l->op_norm, s, "operator_norm") ||
        vector(e, &l->post_op_norm, s, "post_operator_norm") ||
        vector(e, &l->ffn_norm, s, "ffn_norm") ||
        vector(e, &l->post_ffn_norm, s, "post_ffn_norm") ||
        matrix(e, &l->gate, s, "feed_forward.w1", H) ||
        matrix(e, &l->up, s, "feed_forward.w3", H) ||
        matrix(e, &l->down, s, "feed_forward.w2", c->inter))
      return -1;
    if (c->kind[i] == LFM3_CONV
            ? matrix(e, &l->in, s, "conv.in_proj", H) || matrix(e, &l->out, s, "conv.out_proj", H) ||
                  vector(e, &l->conv, s, "conv.conv")
            : matrix(e, &l->q, s, "self_attn.q_proj", H) ||
                  matrix(e, &l->k, s, "self_attn.k_proj", H) ||
                  matrix(e, &l->v, s, "self_attn.v_proj", H) ||
                  matrix(e, &l->o, s, "self_attn.o_proj", lfm3_q_dim(c)) ||
                  matrix(e, &l->head_gate, s, "self_attn.gate_proj", H) ||
                  vector(e, &l->q_norm, s, "self_attn.q_norm") ||
                  vector(e, &l->k_norm, s, "self_attn.k_norm"))
      return -1;
  }
  return 0;
}

// ---- State ------------------------------------------------------------------

static uint32_t buffer(lfm3_engine *e, uint64_t bytes) {
  int h = stage_buffer((size_t)bytes);
  if (h > 0)
    return (uint32_t)h;
  EFAIL(e, "cannot allocate %llu-byte buffer", (unsigned long long)bytes);
  return 0;
}

static int bind_draft(lfm3_engine *e) {
  block_draft_size(&e->draft, e->g.capacity, e->run.options.chunk);
  if (block_draft_load(&e->draft, e->draft_ck, &e->draft_weights, e->g.error, sizeof e->g.error))
    return -1;
  e->draft.embed = e->draft.head = e->g.embed;
  e->g.draft = &e->draft;
  return 0;
}

static int alloc_state(lfm3_engine *e) {
  lfm3_graph *g = &e->g;
  const lfm3_config *c = &g->c;
  uint32_t cap = g->capacity;
  uint32_t rows = e->run.copier.gram || g->draft ? LFM3_VERIFY_ROWS : 1u;
  uint32_t chunk = qd_work_rows(e->run.options.chunk, rows, cap);
  uint32_t blocks = (c->vocab + QD_ARGMAX_SPAN - 1u) / QD_ARGMAX_SPAN;
  if (!(g->io_ids = buffer(e, (uint64_t)chunk * 4u)) || !(g->dummy = buffer(e, 256)) ||
      !(g->logits = buffer(e, (uint64_t)rows * c->vocab * 2u)) ||
      !(g->pairs = buffer(e, (uint64_t)blocks * 8u)) || !(g->token = buffer(e, 64)) ||
      !(g->row_vals = buffer(e, rows * 64u * 4u)) || !(g->row_ids = buffer(e, rows * 64u * 4u)) ||
      !(g->row_tokens = buffer(e, rows * 4u)))
    return -1;
  e->draft.dummy = g->dummy;
  qd_park_layout layout = {.visits = c->layers, .logits = g->logits, .token = g->token,
                           .vocab = c->vocab, .kv_heads = 1,
                           .kv_row_bytes = lfm3_kv_dim(c) * 2u, .capacity = cap};
  for (uint32_t i = 0; i < c->layers; ++i) {
    lfm3_state *s = &g->state[i];
    uint64_t *bytes = e->state_bytes[i];
    lfm3_state_bytes(c, i, cap, chunk, &bytes[0], &bytes[1]);
    if (!(s->a = buffer(e, bytes[0])) || (bytes[1] && !(s->b = buffer(e, bytes[1]))))
      return -1;
    s->slots = c->kind[i] == LFM3_CONV      ? LFM3_CONV_SLOTS
               : c->kind[i] == LFM3_SLIDING ? lfm3_sliding_slots(c, cap, chunk)
                                            : cap;
    layout.state[i] = (qd_park_state){.kind = c->kind[i] == LFM3_FULL ? 'A' : 'R',
                                      .a = s->a, .b = s->b,
                                      .a_bytes = bytes[0], .b_bytes = bytes[1]};
  }
  // The draft's K and V are position indexed too, so they are reused, parked
  // and suspended with the conversation as further full-attention layers.
  for (uint32_t i = 0; g->draft && i < BLOCK_DRAFT_LAYERS; ++i)
    layout.state[layout.visits++] = (qd_park_state){.kind = 'A', .a = g->draft->layer[i].kc,
                                                    .b = g->draft->layer[i].vc};
  qd_park_init(&e->run.park, &layout, e->run.options.park_count, e->run.options.park_bytes);
  e->run.history = malloc((size_t)cap * sizeof *e->run.history);
  e->run.ops = calloc(LFM3_MAX_OPS, sizeof *e->run.ops);
  e->run.chunk_s = malloc(((size_t)cap + 1u) * sizeof *e->run.chunk_s);
  e->run.arch = QD_ARCH_LFM3;
  e->run.vocab = c->vocab;
  e->run.io_ids = g->io_ids;
  e->run.logits = g->logits;
  e->run.token = g->token;
  e->run.row_tokens = g->row_tokens;
  return e->run.history && e->run.ops && e->run.chunk_s ? 0 : EFAIL(e, "out of memory");
}

// Image rows of the embedded prompt (lfm3_graph.overlay).
static int overlay(lfm3_graph *g, uint32_t x, uint32_t start, uint32_t rows) {
  uint16_t *embeddings = stage_data(x);
  uint32_t *ids = stage_data(g->io_ids);
  if (!embeddings || !ids)
    return qd_rows_fail(g->error, sizeof g->error, "missing image buffers");
  qv_overlay(g->vision, start, rows, ids, embeddings, 1);
  return 0;
}

// ---- Running ----------------------------------------------------------------

static_assert(QD_ROWS_STATE == 0 && QD_ROWS_LAST == 1 && LFM3_VERIFY == (int)QD_ROWS_VERIFY);

static int build(void *graph, uint32_t start, uint32_t rows, int output, qd_op *ops,
                 uint32_t *count) {
  return lfm3_graph_build(graph, start, rows, output, ops, LFM3_MAX_OPS, count);
}

// ---- Decoding ---------------------------------------------------------------

// Relative cost of a cycle verifying r rows: 1 + slope (r - 3). A 4-bit cycle
// takes 6.8 ms at two rows, 8.4 at eight and 10.8 at sixteen (docs/lfm3.md).
static const double k_row_slope = 0.05;

// Draft after the unconsumed ID `anchor` at e->run.pos. Returns how many of
// the proposals are worth verifying, or -1.
#ifdef LFM3_CALIBRATE
static float calibration[BLOCK_DRAFT_ROWS];
static int calibrating; // check every proposal and print the outcome

static void observe(uint32_t drafts, uint32_t accepted) {
  if (!calibrating)
    return;
  for (uint32_t i = 0; i < drafts && i <= accepted; ++i)
    printf("%s%.4f", i ? " " : "block ", (double)calibration[i]);
  printf(" : %u of %u\n", accepted, drafts);
}
#endif
static int propose(void *context, uint32_t anchor, uint32_t most, uint32_t *out, int sample) {
  lfm3_engine *e = context;
  if (most > e->max_drafts)
    most = e->max_drafts;
  if (!most)
    return 0;
  uint32_t proposal[BLOCK_DRAFT_ROWS];
  float confidence[BLOCK_DRAFT_ROWS];
  uint32_t slots = most < e->draft.block - 1u ? most : e->draft.block - 1u;
  const block_draft_runner run = {&e->g.scratch, &e->run.cache, e->run.ops, LFM3_MAX_OPS,
                                  &e->run.gpu_seconds, e->g.error, sizeof e->g.error};
  if (block_draft_propose(e->g.draft, &run, e->run.pos, anchor, slots, proposal, confidence))
    return -1;
  uint32_t rows = !sample && e->costs.cap
                      ? qd_measured_rows(&e->costs, confidence, slots + 1u)
                      : qd_verify_width(confidence, 2, slots + 1u, 0, 0, 0.0, k_row_slope, 0.0);
#ifdef LFM3_CALIBRATE // tests/lfm3_step_bench.c
  memcpy(calibration, confidence, sizeof calibration);
  if (calibrating)
    rows = slots + 1u;
#endif
  memcpy(out, proposal, (rows - 1u) * sizeof *out);
  return (int)rows - 1;
}

static int run_request(lfm3_engine *e, const qd_engine_request *q, uint32_t *out,
                       qd_engine_result *r) {
  const qd_rows_policy policy = {
      .name = "LFM3", .verify_rows = LFM3_VERIFY_ROWS, .context = e,
      .propose = e->g.draft ? propose : NULL, .pick_error = "no finite logits",
      .vision = &e->g.vision, .image_token = e->g.c.image_token, .hidden = e->g.c.hidden,
#ifdef LFM3_CALIBRATE
      .observe = observe,
#endif
      .scratch_bytes = &e->g.scratch.bytes,
  };
  return qd_rows_request(&e->run, &policy, q, out, r);
}

static int lfm3_generate(qd_adapter *a, const uint32_t *ids, uint32_t count, uint32_t tokens,
                         uint32_t *out, qd_engine_result *r) {
  qd_engine_request q = {.ids = ids, .count = count, .max_tokens = tokens};
  return run_request((lfm3_engine *)a, &q, out, r);
}

static int lfm3_stream(qd_adapter *a, const qd_engine_request *q, qd_engine_result *r) {
  return run_request((lfm3_engine *)a, q, NULL, r);
}

// ---- Lifecycle --------------------------------------------------------------

static void lfm3_close(qd_adapter *a) {
  lfm3_engine *e = (lfm3_engine *)a;
  if (!e)
    return;
  qs_close(e->run.sampler);
  qd_copy_free(&e->run.copier);
  qd_park_free(&e->run.park);
  if (e->opened)
    stage_close();
  qd_weights_free(e->weights);
  qd_weights_free(e->draft_weights);
  qd_checkpoint_close(e->draft_ck);
  qd_scratch_free(&e->g.scratch);
  qd_graph_cache_free(&e->run.cache);
  free(e->run.history);
  free(e->run.ops);
  free(e->run.chunk_s);
  free(e);
}

static int prewarm(lfm3_engine *e) {
  uint32_t n[4];
  const char *const *sets[4] = {lfm3_ops_kernels(&n[0]), qd_ops_kernels(&n[1]),
                                qd_prefill_kernels(&n[2]), block_draft_kernels(&n[3])};
  double t = qd_rows_now();
  for (int i = 0; i < (e->g.draft ? 4 : 3); ++i)
    if (stage_compile_pipelines(sets[i], n[i]))
      return EFAIL(e, "cannot compile LFM3 pipelines");
  if (stage_warm_residency() < 0)
    return EFAIL(e, "cannot make the LFM3 weights resident");
  e->run.prewarm_s = qd_rows_now() - t;
  return 0;
}

static qd_cost_model lfm3_cost_model(const lfm3_engine *e, const char *model, const char *library) {
  return (qd_cost_model){"lfm3", model, e->run.options.dflash_dir, library, e->max_drafts + 1u, 0};
}

#ifndef LFM3_CALIBRATE
static int lfm3_calibrate_draft_costs(lfm3_engine *e, const char *directory, const char *metallib,
                                      uint32_t gpu_cores) {
  qd_cost_model model = lfm3_cost_model(e, directory, metallib);
  if (model.cap < 2u || model.cap > QD_COST_ROWS || e->run.options.capacity < model.cap + 2u)
    return 0;
  if (qd_read_cached_draft_costs(model, gpu_cores, &e->costs))
    return 0;
  static const uint32_t sample_widths[] = {2u, 3u, 4u, 5u, 8u, 16u};
  uint32_t widths[8], nw = 0;
  for (size_t i = 0; i < sizeof sample_widths / sizeof *sample_widths; ++i)
    if (sample_widths[i] <= model.cap)
      widths[nw++] = sample_widths[i];
  if (!nw || widths[nw - 1u] != model.cap)
    widths[nw++] = model.cap;

  qd_draft_costs costs = {.cap = model.cap};
  uint32_t ids[LFM3_VERIFY_ROWS], proposal[BLOCK_DRAFT_ROWS];
  float conf[BLOCK_DRAFT_ROWS];
  for (uint32_t i = 0; i < LFM3_VERIFY_ROWS; ++i)
    ids[i] = i < e->g.c.vocab ? i : 0u;
  const block_draft_runner run = {&e->g.scratch, &e->run.cache, e->run.ops, LFM3_MAX_OPS,
                                  &e->run.gpu_seconds, e->g.error, sizeof e->g.error};
  uint32_t slots = e->max_drafts < e->draft.block - 1u ? e->max_drafts : e->draft.block - 1u;
  // Draft step cost (ms[0]).
  double best = INFINITY;
  for (int r = -1; r < 3; ++r) {
    e->run.pos = 0;
    double t = qd_rows_now();
    if (block_draft_propose(e->g.draft, &run, 0, ids[0], slots, proposal, conf))
      return -1;
    if (r >= 0)
      best = fmin(best, (qd_rows_now() - t) * 1e3);
  }
  costs.ms[0] = best;
  // Plain 1-row step cost (ms[1]).
  best = INFINITY;
  for (int r = -1; r < 3; ++r) {
    e->run.pos = 0;
    double t = qd_rows_now();
    if (qd_rows_run(&e->run, ids, 1u, QD_ROWS_LAST))
      return -1;
    if (r >= 0)
      best = fmin(best, (qd_rows_now() - t) * 1e3);
  }
  costs.ms[1] = best;
  // Verify block costs at key widths, interpolating intermediate widths.
  uint32_t prev_w = 0;
  for (uint32_t wi = 0; wi < nw; ++wi) {
    uint32_t w = widths[wi];
    best = INFINITY;
    for (int r = -1; r < 3; ++r) {
      e->run.pos = 0;
      double t = qd_rows_now();
      if (qd_rows_run(&e->run, ids, w, QD_ROWS_VERIFY))
        return -1;
      if (r >= 0)
        best = fmin(best, (qd_rows_now() - t) * 1e3);
    }
    costs.ms[w] = best;
    if (prev_w && w > prev_w + 1u) {
      double lo = costs.ms[prev_w], hi = costs.ms[w], span = (double)(w - prev_w);
      for (uint32_t m = prev_w + 1u; m < w; ++m)
        costs.ms[m] = lo + (hi - lo) * ((double)(m - prev_w) / span);
    }
    prev_w = w;
  }
  e->run.pos = 0;
  e->run.gpu_seconds = 0.0;
  qd_park_clear_live(&e->run.park);
  if (qd_cost_valid(&costs)) {
    e->costs = costs;
    if (stage_thermal() < 2)
      (void)qd_write_cached_draft_costs(model, gpu_cores, 0, &costs);
  }
  return 0;
}
#endif

static int open_engine(lfm3_engine *e, const char *directory, const char *metallib) {
  lfm3_graph *g = &e->g;
  const qd_engine_options *o = &e->run.options;
  int drafting = o->dflash_dir && *o->dflash_dir;
  if (o->depth || o->vocab_limit || (o->copy_gram && !o->batch_verify) ||
      o->copy_gram > 64 || o->copy_limit > QD_ENGINE_COPY_LIMIT || (!o->copy_gram && o->copy_limit))
    return EFAIL(e, "LFM3 drafts with --dflash or --copy-drafts only (use --mtp 0)");
  if (o->kv_cache_q4)
    return EFAIL(e, "LFM3 requires --kv-cache bf16");
  if ((o->prefix_dir && *o->prefix_dir) || o->prefix_bytes)
    return EFAIL(e, "LFM3 has no disk prefix reuse");
  if (lfm3_config_load(directory, &g->c, g->error, sizeof g->error))
    return -1;
  char prefix[32];
  qd_checkpoint *ck = qd_checkpoint_open(directory, g->error, sizeof g->error);
  int st = !ck || lfm3_check_tensors(&g->c, ck, g->error, sizeof g->error);
  if (!st)
    snprintf(prefix, sizeof prefix, "%s", lfm3_prefix(ck));
  qd_checkpoint_close(ck);
  const block_draft_target target = lfm3_draft_target(&g->c);
  if (st || (drafting && !(e->draft_ck = block_draft_open(o->dflash_dir, &target, &e->draft,
                                                          g->error, sizeof g->error))))
    return -1;
  e->max_drafts = (o->dflash_max_rows ? o->dflash_max_rows : LFM3_VERIFY_ROWS) - 1u;
  uint32_t limit = g->c.max_positions < QD_ENGINE_MAX_CAPACITY ? g->c.max_positions : QD_ENGINE_MAX_CAPACITY;
  if (!e->run.options.capacity)
    e->run.options.capacity = limit < 32768u ? limit : 32768u;
  if (e->run.options.capacity > limit)
    return EFAIL(e, "capacity %u exceeds %u positions", e->run.options.capacity, limit);
  qd_hardware hw = {0};
  int probed = !qd_hardware_probe(&hw);
  if (!e->run.options.chunk || e->run.options.chunk > QD_MAX_CHUNK)
    e->run.options.chunk = qd_hardware_default_chunk(2048u, probed ? &hw : NULL);
  if (e->run.options.chunk > e->run.options.capacity)
    e->run.options.chunk = e->run.options.capacity;
  g->capacity = e->run.options.capacity;
  g->gpu_cores = hw.gpu_cores;
  g->overlay = overlay;
  g->scratch.create = stage_scratch_buffer;
  g->scratch.lowest_handle = 1;
  g->scratch.limit = o->scratch_limit ? o->scratch_limit : QD_ENGINE_SCRATCH_LIMIT;
  e->run.copier.gram = o->copy_gram;
  e->run.copier.limit = o->copy_limit ? o->copy_limit : QD_ENGINE_COPY_LIMIT;
  if (qd_graph_cache_init(&e->run.cache, o->variant_limit ? o->variant_limit : LFM3_VARIANTS))
    return EFAIL(e, "out of memory");
  if (lfm3_ops_register())
    return EFAIL(e, "cannot register LFM3 kernels");
  if (stage_open(metallib))
    return EFAIL(e, "%s", stage_open_error());
  e->opened = 1;
  if (drafting && qd_load_draft_costs(lfm3_cost_model(e, directory, metallib), &e->costs))
    return EFAIL(e, "invalid or mismatched QUENCH_DRAFT_COSTS for LFM3");
  double t = qd_rows_now();
  if (!(e->weights = qd_weights_bind(directory, QD_BACKBONE, g->error, sizeof g->error)) ||
      bind_roles(e, prefix) || (drafting && bind_draft(e)) || alloc_state(e))
    return -1;
  e->run.bind_s = qd_rows_now() - t;
  if (lfm3_graph_prime(g, e->run.options.chunk,
                       e->run.copier.gram || g->draft ? LFM3_VERIFY_ROWS : 0, e->run.ops,
                       LFM3_MAX_OPS) ||
      (o->prewarm && prewarm(e)))
    return -1;
#ifndef LFM3_CALIBRATE
  if (drafting && !e->costs.cap && (stage_routes() || !qd_hardware_is_reference_m5_max(&hw)) &&
      lfm3_calibrate_draft_costs(e, directory, metallib, hw.gpu_cores))
    return -1;
#endif
  return 0;
}

static qd_adapter *lfm3_open(const char *directory, const char *metallib,
                             const qd_engine_options *options, char *error, size_t size) {
  lfm3_engine *e = calloc(1, sizeof *e);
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
    lfm3_close((qd_adapter *)e);
    return NULL;
  }
  return (qd_adapter *)e;
}

static uint32_t lfm3_capacity(const qd_adapter *a) {
  return ((const lfm3_engine *)a)->run.options.capacity;
}
static double lfm3_warm(qd_adapter *a) { return a ? stage_warm_residency() : -1.0; }
static const char *lfm3_error(const qd_adapter *a) { return ((const lfm3_engine *)a)->g.error; }
static const char *lfm3_draft_mode(const qd_adapter *a) {
  const lfm3_engine *e = (const lfm3_engine *)a;
  return e->g.draft ? "dflash2" : e->run.copier.gram ? "copy" : "plain";
}
static const uint16_t *lfm3_logits(const qd_adapter *a, uint32_t *count) {
  const lfm3_engine *e = (const lfm3_engine *)a;
  if (count)
    *count = e->g.c.vocab;
  return stage_data(e->g.logits);
}
static uint32_t lfm3_layers(const qd_adapter *a) { return ((const lfm3_engine *)a)->g.c.layers; }
static uint32_t lfm3_shed(qd_adapter *a, int level, uint64_t *freed) {
  return qd_park_shed(&((lfm3_engine *)a)->run.park, level, freed);
}

const qd_adapter_ops qd_lfm3_adapter_ops = {
    .arch = QD_ARCH_LFM3,
    .name = "lfm3",
    .open = lfm3_open,
    .close = lfm3_close,
    .generate = lfm3_generate,
    .stream = lfm3_stream,
    .capacity = lfm3_capacity,
    .warm = lfm3_warm,
    .error = lfm3_error,
    .draft_mode = lfm3_draft_mode,
    .logits = lfm3_logits,
    .logical_layers = lfm3_layers,
    .shed_parked = lfm3_shed,
};
