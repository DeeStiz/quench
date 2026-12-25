// Muse Glimmer 1.5 text adapter (QD_ARCH_MUSE_GLIMMER) for Meta's official
// fractional_q4 packed INT4 checkpoints (meta-models/Muse-Glimmer-1.5-30B-INT4)
// and MLX affine conversions with 4, 5, 6 or 8 bits per module.
//
// Text only, BF16 KV cache (linear for global NoPE layers, ring-buffered for
// sliding-window RoPE layers). Supports fixed-token greedy generation, seeded
// server sampling (qs_sampler), exact retry and ring-safe live and parked reuse.
// With the optional DFlash-2 assistant the target still draws every output ID.
#include "adapter.h"
#include "verify_width.h"
#include "checkpoint.h"
#include "copy_draft.h"
#include "dflash.h"
#include "graph_ir.h"
#include "hardware.h"
#include "int8_prefill.h"
#include "logit_sampler.h"
#include "muse_glimmer_config.h"
#include "muse_glimmer_draft.h"
#include "muse_glimmer_graph.h"
#include "muse_glimmer_park.h"
#include "stage_device.h"
#include "turn_state.h"
#include "weights_bind.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

_Static_assert((unsigned)MGDF_RANK == QD_DFLASH_RANK &&
               (unsigned)MGDF_TOP == QD_DFLASH_TOPK,
               "Glimmer codebooks must match the DFlash selector");

enum {
  MG15_DEFAULT_CAPACITY = 65536,
  MG15_DEFAULT_CHUNK = 2048,
};

// One replaceable graph for prefill, two alternating single-row decode banks,
// the assistant, three bulk-copy backbone graphs plus a 16-row head scorer,
// and a graph per verification width (2 through MGDF_MAX_VERIFY).
enum {
  MG_GRAPH_PREFILL, MG_GRAPH_SINGLE, MG_GRAPH_SINGLE_ALT, MG_GRAPH_PREDICT,
  MG_GRAPH_BULK_32, MG_GRAPH_BULK_64, MG_GRAPH_BULK_128, MG_GRAPH_HEAD,
  MG_GRAPH_VERIFY, MG_GRAPH_COUNT = MG_GRAPH_VERIFY + MGDF_MAX_VERIFY - 1
};

typedef struct {
  uint32_t handle, count;
  qd_op *ops;
  uint8_t plan[MG15_MAX_OPS];
} mg15_saved;

typedef struct {
  qd_engine_options options;
  qd_weights *weights;
  qd_checkpoint *draft_ck;
  qd_weights *draft_weights;
  mg15_draft draft;
  mgdf_costs costs; // of draft blocks here
  qd_copier copier;
  qs_sampler *sampler;
  mg15_graph g;
  uint32_t chunk, work_rows;
  mg15_state state;
  mg15_park *park;
  mg15_prefix disk;
  uint32_t tap_buf;
  int opened, failed;
  double bind_s, prewarm_s, gpu_seconds;
  double *chunk_s;
  qd_op *ops;
  mg15_saved saved[MG_GRAPH_COUNT], *active;
  uint32_t global_kv; // first of the growing global caches, 0 if they are plain
  uint32_t ready;     // positions they have memory for
} mg15_engine;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static int fail_msg(char *error, size_t size, const char *fmt, ...) {
  if (size) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
  }
  return -1;
}

#define EFAIL(e, ...) fail_msg((e)->g.error, sizeof (e)->g.error, __VA_ARGS__)

static int scratch_alloc_cb(void *ctx, uint64_t bytes) {
  (void)ctx;
  return stage_buffer((size_t)bytes);
}

static int find_handle(mg15_engine *e, uint32_t *out, const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  uint32_t n = qd_weights_count(e->weights);
  for (uint32_t i = 0; i < n; ++i) {
    const qd_bound_tensor *t = qd_weights_tensor(e->weights, i);
    if (!strcmp(t->name, name)) {
      *out = t->handle;
      return 0;
    }
  }
  return EFAIL(e, "missing bound tensor %s", name);
}

static int bind_matrix(mg15_engine *e, mg15_matrix *out, const char *module) {
  int affine = out->format.bits != 0;
  return find_handle(e, &out->packed, affine ? "%s.weight" : "%s.weight_packed", module) ||
         find_handle(e, &out->scale, affine ? "%s.scales" : "%s.weight_scale", module) ||
         find_handle(e, &out->offset, affine ? "%s.biases" : "%s.weight_offset", module);
}

static int bind_roles(mg15_engine *e) {
  mg15_graph *g = &e->g;
  const char *text = g->cfg.text;
  char module[192];
  mg15_graph_formats(g);
  snprintf(module, sizeof module, "%sembed_tokens", text);
  if (bind_matrix(e, &g->embed, module) || bind_matrix(e, &g->head, g->cfg.head_name) ||
      find_handle(e, &g->final_norm, "%snorm.weight", text))
    return -1;
  for (uint32_t i = 0; i < g->cfg.layers; ++i) {
    mg15_layer_handles *l = &g->layers[i];
    if (find_handle(e, &l->input_norm, "%slayers.%u.input_layernorm.weight", text, i) ||
        find_handle(e, &l->post_attn_norm, "%slayers.%u.post_attention_layernorm.weight",
                    text, i) ||
        find_handle(e, &l->pre_ff_norm, "%slayers.%u.pre_feedforward_layernorm.weight",
                    text, i) ||
        find_handle(e, &l->post_ff_norm, "%slayers.%u.post_feedforward_layernorm.weight",
                    text, i))
      return -1;
    for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w) {
      snprintf(module, sizeof module, "%slayers.%u.%s", text, i,
               mg15_layer_projection(&g->cfg, w).name);
      if (bind_matrix(e, mg15_layer_matrix(l, w), module))
        return -1;
    }
  }
  return 0;
}

static uint32_t draft_handle(void *ctx, const char *name) {
  const qd_weights *weights = ctx;
  for (uint32_t i = 0; i < qd_weights_count(weights); ++i) {
    const qd_bound_tensor *t = qd_weights_tensor(weights, i);
    if (!strcmp(t->name, name))
      return t->handle;
  }
  return 0;
}

static const void *codebook(uint32_t handle) {
  const void *data = stage_mapped_data(handle);
  return data ? data : stage_data(handle);
}

static int prepare_draft(mg15_engine *e, const char *directory) {
  mg15_graph *g = &e->g;
  mg15_draft *d = &e->draft;
  e->draft_ck = mgdf_checkpoint(directory, &g->cfg, g->error, sizeof g->error);
  if (!e->draft_ck)
    return -1;
  e->draft_weights = qd_weights_bind_packed(e->draft_ck, QD_BACKBONE,
                                           g->error, sizeof g->error);
  if (!e->draft_weights ||
      mgdf_tensors(e->draft_ck, d, draft_handle, e->draft_weights, g->error, sizeof g->error))
    return -1;
  if (!codebook(d->predecessor) || !codebook(d->successor))
    return EFAIL(e, "cannot read DFlash codebooks");
  d->verify_rows = e->options.dflash_max_rows ? e->options.dflash_max_rows : MGDF_MAX_VERIFY;
  d->slots = mg15_sliding_slots(&g->cfg, g->capacity, e->work_rows) + MGDF_BLOCK;
  const uint32_t slots = MGDF_MAX_VERIFY - 1u;
  int taps = stage_buffer((size_t)e->work_rows * MGDF_TAPS * MGDF_H * 2u);
  int ids = stage_buffer(MGDF_BLOCK * 4u);
  int channels = stage_buffer(MGDF_MAP_BYTES);
  int proj = stage_buffer(slots * MGDF_RANK * 2u);
  int top_ids = stage_buffer(slots * MGDF_TOP * 4u);
  int top_logits = stage_buffer(slots * MGDF_TOP * 4u);
  if (channels <= 0 || taps <= 0 || ids <= 0 || proj <= 0 || top_ids <= 0 || top_logits <= 0)
    return EFAIL(e, "cannot allocate DFlash assistant workspace");
  d->taps = (uint32_t)taps;
  d->ids = (uint32_t)ids;
  d->channels = (uint32_t)channels;
  d->proj = (uint32_t)proj;
  d->top_ids = (uint32_t)top_ids;
  d->top_logits = (uint32_t)top_logits;
  for (uint32_t i = 0; i < MGDF_LAYERS; ++i) {
    size_t bytes = (size_t)d->slots * MGDF_KV * 2u;
    int k = stage_buffer(bytes), v = stage_buffer(bytes);
    if (k <= 0 || v <= 0)
      return EFAIL(e, "cannot allocate DFlash cache at layer %u", i);
    d->layer[i].kc = (uint32_t)k;
    d->layer[i].vc = (uint32_t)v;
  }
  g->draft = d;
  return 0;
}

// A long conversation is rare, so the global caches start with memory for
// MG_KV_START positions and double as it grows. The plan reserves them in full.
enum { MG_KV_START = 16384 };

static size_t global_bytes(const mg15_engine *e, uint32_t positions) {
  return (size_t)positions * mg15_kv_dim(&e->g.cfg) * 2u;
}

static int reserve_kv(void *ctx, uint32_t end) {
  mg15_engine *e = ctx;
  if (!e->global_kv || end <= e->ready)
    return 0;
  double start = now();
  uint32_t from = e->ready;
  int grown = 0;
  // One step for each doubling, so that trim_kv can stop at any of them.
  while (e->ready < end) {
    uint32_t want = e->ready ? e->ready * 2u : MG_KV_START;
    if (want > e->g.capacity)
      want = e->g.capacity;
    grown = stage_grow(e->global_kv, global_bytes(e, want));
    if (grown < 0)
      return -1;
    e->ready = want;
  }
  if (grown && from)
    fprintf(stderr, "Glimmer conversation memory: %u to %u positions in %.0f ms\n",
            from, e->ready, (now() - start) * 1e3);
  return 0;
}

// Give memory back when the prompt would fit in a quarter of it.
static int trim_kv(mg15_engine *e, uint32_t count) {
  uint32_t want = MG_KV_START;
  while (want < 2u * count)
    want *= 2u;
  if (!e->global_kv || e->ready / 2u < want)
    return 0;
  if (stage_trim(e->global_kv, global_bytes(e, want)))
    return EFAIL(e, "cannot release conversation memory");
  e->ready = want;
  return 0;
}

static int alloc_state(mg15_engine *e) {
  mg15_graph *g = &e->g;
  const mg15_config *c = &g->cfg;
  uint32_t kv_dim = mg15_kv_dim(c);
  uint32_t sliding_slots = mg15_sliding_slots(c, g->capacity, e->work_rows);

  int dummy = stage_buffer(64);
  int io = stage_buffer((size_t)e->work_rows * 4u);
  uint32_t width = e->g.can_verify ? MGDF_MAX_VERIFY : 1u;
  int logits = stage_buffer((size_t)c->vocab * 2u * width);
  int token = stage_buffer(4u * width);
  if (dummy <= 0 || io <= 0 || logits <= 0 || token <= 0)
    return EFAIL(e, "cannot allocate Muse Glimmer I/O buffers");
  g->dummy = (uint32_t)dummy;
  g->io_ids = (uint32_t)io;
  g->logits = (uint32_t)logits;
  g->token = (uint32_t)token;
  if (e->copier.gram && e->copier.limit >= MG15_BULK_MIN - 1u &&
      e->work_rows >= MG15_BULK_MIN) {
    int bx = stage_buffer((size_t)MG15_BULK_MAX * c->hidden * 2u);
    if (bx <= 0)
      return EFAIL(e, "cannot allocate Muse Glimmer bulk verification buffer");
    g->bulk_x = (uint32_t)bx;
  }

  uint32_t globals = 0;
  for (uint32_t i = 0; i < c->layers; ++i)
    globals += !c->is_sliding[i];
  if (globals && g->capacity > MG_KV_START) {
    int first = stage_growing_buffers(global_bytes(e, g->capacity), 2u * globals);
    if (first <= 0)
      return EFAIL(e, "Muse Glimmer KV allocation failed");
    e->global_kv = (uint32_t)first;
    if (reserve_kv(e, MG_KV_START))
      return EFAIL(e, "Muse Glimmer KV allocation failed");
  }
  uint32_t next = e->global_kv;
  for (uint32_t i = 0; i < c->layers; ++i) {
    mg15_layer_handles *l = &g->layers[i];
    l->slots = c->is_sliding[i] ? sliding_slots : g->capacity;
    size_t bytes = (size_t)l->slots * kv_dim * 2u;
    int grows = next && !c->is_sliding[i];
    int kc = grows ? (int)next++ : stage_buffer(bytes);
    int vc = grows ? (int)next++ : stage_buffer(bytes);
    if (kc <= 0 || vc <= 0)
      return EFAIL(e, "Muse Glimmer KV allocation failed at layer %u", i);
    l->kc = (uint32_t)kc;
    l->vc = (uint32_t)vc;
  }

  e->state.history = calloc(g->capacity, sizeof *e->state.history);
  e->state.saved_logits = calloc(c->vocab, sizeof *e->state.saved_logits);
  e->chunk_s = calloc(g->capacity, sizeof *e->chunk_s);
  e->ops = calloc(MG15_MAX_OPS, sizeof *e->ops);
  if (!e->state.history || !e->state.saved_logits || !e->chunk_s || !e->ops)
    return EFAIL(e, "out of memory allocating Muse Glimmer state");
  return 0;
}

// A graph's handles and grid determine its argument tables and barrier plan.
// Absolute positions, ring offsets and other scalar parameters may vary. Check
// every binding before reuse so switching shapes, taps or pools is safe.
static int same_shape(const mg15_saved *v, const qd_op *ops, uint32_t count) {
  if (!v->ops || v->count != count)
    return 0;
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *a = &v->ops[i], *b = &ops[i];
    if (a->kernel != b->kernel || a->width != b->width || a->count != b->count ||
        memcmp(a->groups, b->groups, sizeof a->groups) ||
        memcmp(a->buffers, b->buffers, a->count * sizeof *a->buffers))
      return 0;
  }
  return 1;
}

static int patch_existing(mg15_engine *e, mg15_saved *v, uint32_t count) {
  if (!same_shape(v, e->ops, count))
    return 1; // shape mismatch or uninitialized
  for (uint32_t i = 0; i < count; ++i) {
    if (memcmp(v->ops[i].params, e->ops[i].params, 8u * sizeof(uint32_t)) == 0)
      continue;
    for (uint32_t j = 0; j < 8u; ++j) {
      uint32_t value = e->ops[i].params[j];
      if (v->ops[i].params[j] != value) {
        if (stage_patch_saved_u32(v->handle, i, j, value))
          return EFAIL(e, "cannot patch saved dispatch");
        v->ops[i].params[j] = value;
      }
    }
  }
  return 0;
}

static int prepare(mg15_engine *e, mg15_saved *v, uint32_t count) {
  int prc = patch_existing(e, v, count);
  if (prc <= 0)
    return prc;

  if (!v->ops) {
    v->ops = calloc(MG15_MAX_OPS, sizeof *v->ops);
    if (!v->ops)
      return EFAIL(e, "out of memory saving dispatches");
  }
  if (qd_plan_ops(e->ops, count, v->plan))
    return EFAIL(e, "barrier planner failed on Muse Glimmer graph");
  uint32_t base = stage_op_count();
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *op = &e->ops[i];
    const qd_signature *sig = qd_lookup(op->kernel);
    // Mapped BF16 assistant weights use the binder's aligned typed views.
    // Only read-only arguments may point into a mapped weight.
    if (!sig || sig->count != op->count ||
        stage_op_with_read_mask(op->kernel, op->buffers, op->count, op->params,
                                op->groups[0], op->groups[1], op->groups[2],
                                op->width, ((1u << op->count) - 1u) & ~sig->writes)) {
      stage_truncate_ops(base);
      return EFAIL(e, "cannot encode kernel %s", op->kernel);
    }
  }
  if (!v->count) {
    int saved = stage_save_range(base, base + count);
    stage_truncate_ops(base);
    if (saved < 0)
      return EFAIL(e, "cannot save dispatches");
    v->handle = (uint32_t)saved;
  } else {
    int rc = stage_resave_range(v->handle, base, base + count);
    stage_truncate_ops(base);
    if (rc)
      return EFAIL(e, "cannot replace saved dispatches");
  }
  memcpy(v->ops, e->ops, (size_t)count * sizeof *e->ops);
  v->count = count;
  return 0;
}

static int submit(mg15_engine *e, uint32_t count, unsigned slot) {
  mg15_saved *v = &e->saved[slot];
  if (prepare(e, v, count)) {
    e->failed = 1;
    return -1;
  }
  e->active = v;
  if (stage_run_saved(v->handle, v->plan) < 0.0) {
    e->failed = 1;
    return EFAIL(e, "Muse Glimmer GPU execution failed");
  }
  e->gpu_seconds += stage_gpu_seconds();
  return 0;
}

static int run_step(mg15_engine *e, const uint32_t *ids, uint32_t pos0,
                    uint32_t rows, int want_logits) {
  if (e->failed)
    return -1;
  if (pos0 + rows > e->state.written)
    e->state.written = pos0 + rows;
  memcpy(stage_data(e->g.io_ids), ids, (size_t)rows * sizeof *ids);
  uint32_t count = 0;
  if (mg15_graph_build(&e->g, pos0, rows, want_logits, e->ops, MG15_MAX_OPS,
                       &count)) {
    e->failed = 1;
    return -1;
  }
  unsigned slot = rows == 1u ? MG_GRAPH_SINGLE : MG_GRAPH_PREFILL;
  if (rows > 1u && want_logits == MG15_VERIFY)
    slot = MG_GRAPH_VERIFY + rows - 2u;
  else if (want_logits == MG15_BULK)
    slot = rows == MG15_BULK_MAX ? MG_GRAPH_BULK_128
         : rows == MG15_BULK_MID ? MG_GRAPH_BULK_64
                                 : MG_GRAPH_BULK_32;
  return submit(e, count, slot);
}

static int run_head(mg15_engine *e, uint32_t offset, uint32_t count) {
  if (e->failed)
    return -1;
  uint32_t op_count = 0;
  if (mg15_head_graph_build(&e->g, offset, count, e->ops, MG15_MAX_OPS,
                            &op_count)) {
    e->failed = 1;
    return -1;
  }
  return submit(e, op_count, MG_GRAPH_HEAD);
}

// A verification batch uses the same key partitions as sequential decode.
// End at a partition boundary so the reduction order stays identical on
// short prompts as well as for sliding windows and long global contexts.
static uint32_t verify_span(const mg15_engine *e, uint32_t pos, uint32_t max) {
  if (max > e->work_rows)
    max = e->work_rows;
  uint32_t window = e->g.cfg.sliding_window;
  for (uint32_t i = 1; i < max; ++i)
    for (int local = 0; local <= 1; ++local)
      if (mg15_decode_parts(pos + 1, 1u, local, window) !=
          mg15_decode_parts(pos + 1 + i, 1u, local, window))
        return i;
  return max;
}

static uint32_t verify_width(const mg15_engine *e, uint32_t pos, uint32_t left) {
  if (!e->g.draft || e->g.tap)
    return 1u;
  uint32_t max = e->g.draft->verify_rows;
  if (max > left)
    max = left;
  return verify_span(e, pos, max);
}

static int propose(mg15_engine *e, uint32_t pos, uint32_t anchor,
                   uint32_t *width, uint32_t *out, uint32_t *pre_width_io,
                   int *slot1_ready) {
  float confidence[MGDF_MAX_VERIFY - 1u];
  uint32_t slots = *width - 1u;
  const mg15_draft *d = e->g.draft;
  uint32_t *block = stage_data(d->ids);
  block[0] = anchor;
  for (unsigned i = 1; i < MGDF_BLOCK; ++i)
    block[i] = MGDF_MASK;
  uint32_t count = 0;
  if (mgdf_graph(&e->g, pos, slots, e->ops, MG15_MAX_OPS, &count)) {
    e->failed = 1;
    return -1;
  }
  *slot1_ready = 0;
  uint32_t guess_w = *pre_width_io;
  if (guess_w < 2u || guess_w > *width)
    guess_w = *width;
  if (!stage_profiling() && guess_w >= 2u) {
    mg15_saved *vp = &e->saved[MG_GRAPH_PREDICT];
    if (prepare(e, vp, count) ||
        stage_encode_saved_slot(0, vp->handle, vp->plan) ||
        stage_commit_slot(0)) {
      e->failed = 1;
      return EFAIL(e, "Muse Glimmer assistant slot 0 failed");
    }
    e->active = vp;
    // Overlap: pre-encode the predicted target verify graph into slot 1 while
    // the GPU runs the DFlash-2 assistant in slot 0. Only patches an already
    // saved graph (zero new allocations while slot 0 is in flight).
    uint32_t vcount = 0;
    mg15_saved *vv = &e->saved[MG_GRAPH_VERIFY + guess_w - 2u];
    if (vv->count &&
        !mg15_graph_build(&e->g, pos, guess_w, MG15_VERIFY, e->ops,
                          MG15_MAX_OPS, &vcount)) {
      int prc = patch_existing(e, vv, vcount);
      if (prc < 0) {
        stage_wait_slot(0);
        e->failed = 1;
        return -1;
      }
      if (prc == 0 && !stage_encode_saved_slot(1, vv->handle, vv->plan))
        *slot1_ready = 1;
    }
    if (stage_wait_slot(0) < 0.0) {
      if (*slot1_ready) {
        stage_discard_slot(1);
        *slot1_ready = 0;
      }
      e->failed = 1;
      return EFAIL(e, "Muse Glimmer assistant GPU execution failed");
    }
    e->gpu_seconds += stage_gpu_seconds();
  } else if (submit(e, count, MG_GRAPH_PREDICT)) {
    e->failed = 1;
    return -1;
  }
  // The assistant selector looks up the original codebooks by token ID.
  // A one-row proposal still uses the complete single-row head.
  if (slots > 1u && d->shortlist) {
    const uint32_t *channels = stage_data(d->channels);
    uint32_t *ids = stage_data(d->top_ids);
    for (uint32_t i = 0; i < slots * MGDF_TOP; ++i) {
      if (ids[i] >= d->shortlist) {
        if (*slot1_ready) {
          stage_discard_slot(1);
          *slot1_ready = 0;
        }
        return EFAIL(e, "invalid assistant shortlist index");
      }
      ids[i] = channels[ids[i] >> 2] + (ids[i] & 3u);
    }
  }
  qd_dflash_walk(MGDF_VOCAB, codebook(d->predecessor), codebook(d->successor),
                 slots, anchor, stage_data(d->top_ids), stage_data(d->top_logits),
                 MGDF_TOP, stage_data(d->proj), 1, 1.0f, NULL, out, NULL, confidence);
  *width = mgdf_verify_rows(&e->costs, confidence, *width, pos);
  *pre_width_io = *width;
  if (*slot1_ready && *width != guess_w) {
    stage_discard_slot(1);
    *slot1_ready = 0;
  }
  for (uint32_t i = 0; i < slots; ++i)
    if (out[i] >= MGDF_VOCAB) {
      if (*slot1_ready) {
        stage_discard_slot(1);
        *slot1_ready = 0;
      }
      return EFAIL(e, "invalid assistant ID");
    }
  return 0;
}

// Sample on the inference thread. An asynchronous purge would race with
// a snapshot transfer. Unknown pressure leaves the current policy alone.
static void check_pressure(mg15_park *park) {
#ifdef __APPLE__
  int level = 0;
  size_t size = sizeof level;
  if (park && !sysctlbyname("kern.memorystatus_vm_pressure_level", &level,
                            &size, NULL, 0) && size == sizeof level)
    mg15_park_pressure(park, level > 1);
#else
  (void)park;
#endif
}

static uint32_t match_prefix(mg15_engine *e, const qd_engine_request *q,
                             qd_engine_result *r) {
  if (!q->reuse)
    return 0;
  double start = now();
  mg15_match m = mg15_park_select(e->park, &e->g, &e->state, q->ids, q->count);
  if (e->park)
    r->park_s += now() - start;
  r->shared = m.shared;
  if (m.exact) {
    memcpy(stage_data(e->g.logits), e->state.saved_logits, (size_t)e->g.cfg.vocab * 2u);
    *(uint32_t *)stage_data(e->g.token) = e->state.saved_token;
  }
  r->reuse_source = m.parked ? QD_REUSE_PARKED : m.exact ? QD_REUSE_EXACT
                    : m.reused ? QD_REUSE_LIVE : QD_REUSE_NONE;
  r->reused = m.reused;
  return m.reused;
}

static void reset_state(mg15_engine *e) {
  e->state.valid = 0;
  e->state.written = 0;
  e->state.saved_count = 0;
  e->state.saved_token = 0;
}

// mgdf_m5_max holds the costs of an M5 Max's own kernels. On fallback kernels the
// cost of wide blocks depends on the chip, so time them there. Call this while
// opening: the caches are still empty, and the state is reset after.
static int time_blocks(mg15_engine *e) {
  static const uint32_t widths[] = {0, 2, 3, 4, 5, 8, 16}; // 0: the proposal
  static const uint32_t block[MGDF_MAX_VERIFY];
  double proposal = 0.0;
  uint32_t filled = 2;
  for (size_t i = 0; i < sizeof widths / sizeof *widths && filled <= e->draft.verify_rows; ++i) {
    double best = INFINITY;
    for (int run = 0; run < 3; ++run) {
      double start = now();
      if (widths[i]) {
        if (run_step(e, block, 0, widths[i], MG15_VERIFY))
          return -1;
      } else {
        uint32_t out[MGDF_MAX_VERIFY], width = MGDF_MAX_VERIFY, guess = width;
        int ready = 0;
        if (propose(e, 0, 0, &width, out, &guess, &ready))
          return -1;
        if (ready)
          stage_discard_slot(1);
      }
      best = fmin(best, (now() - start) * 1e3);
    }
    if (!widths[i])
      proposal = best;
    while (widths[i] && filled <= widths[i])
      e->costs.ms[filled++] = proposal + best;
  }
  e->costs.context *= e->costs.ms[MGDF_MAX_VERIFY] / mgdf_m5_max.ms[MGDF_MAX_VERIFY];
  reset_state(e);
  return 0;
}

// Where the times of this Mac, build, model, assistant and row limit are kept.
static int costs_path(const mg15_engine *e, const char *directory, const char *metallib,
                      char *path, size_t size) {
  const char *home = getenv("HOME");
  char kernels[96], model[65];
  uint8_t key[32];
  if (!home || home[0] != '/' || stage_tile_identity(metallib, kernels, sizeof kernels) < 0 ||
      mg15_prefix_key(directory, e->options.dflash_dir, metallib, 0, 0, e->draft.verify_rows, key))
    return -1;
  for (int i = 0; i < 32; ++i)
    snprintf(model + 2 * i, 3, "%02x", key[i]);
  int n = snprintf(path, size, "%s/.quench/tuning/glimmer-v1-%s-%s", home, model, kernels);
  return n > 0 && (size_t)n < size ? 0 : -1;
}

// New times could change a width, and with it the rounding of a greedy reply.
// So keep the first ones, unless the Mac was too hot for them to be typical.
static int find_costs(mg15_engine *e, const char *directory, const char *metallib) {
  char path[1000];
  // Too small to time a full block. Save nothing: larger contexts share the file.
  if (e->work_rows < MGDF_MAX_VERIFY || e->g.capacity <= MGDF_BLOCK)
    return 0;
  int keep = !costs_path(e, directory, metallib, path, sizeof path);
  if (keep && !mgdf_read_costs(path, &e->costs))
    return 0;
  if (time_blocks(e))
    return -1;
  if (keep && stage_thermal() < 2 && mgdf_save_costs(path, &e->costs))
    fprintf(stderr, "quench: cannot save Glimmer's draft times in ~/.quench/tuning, so every "
                    "start measures them again\n");
  return 0;
}

static int pause_mg15_turn(mg15_engine *e, const qd_engine_request *q,
                           uint32_t prompt_count, uint32_t gen_count,
                           uint32_t pos, uint32_t tok, uint32_t max_tokens,
                           const uint32_t *stops, uint32_t stop_count,
                           int sampling, const qd_engine_sampling *samp,
                           uint64_t misses, double first_id_s,
                           double decode_gpu_s, const qd_engine_result *r) {
  if (!q->preempt_check || !q->turn_out || *q->turn_out ||
      stop_count > QD_TURN_MAX_STOPS)
    return 0;
  uint64_t dev_bytes = mg15_park_turn_bytes(&e->g, pos);
  uint64_t aux_bytes =
      (e->g.draft && e->draft.shortlist) ? (uint64_t)MGDF_MAP_BYTES : 0;
  uint64_t est = (uint64_t)sizeof(qd_turn_state) +
                 ((uint64_t)prompt_count + gen_count) * sizeof(uint32_t) +
                 aux_bytes + dev_bytes;
  if (dev_bytes > SIZE_MAX || (q->turn_max_bytes && est > q->turn_max_bytes))
    return 0;
  qd_turn_state *ts = qd_turn_state_new();
  if (!ts)
    return -1;
  uint8_t *dev = dev_bytes ? malloc((size_t)dev_bytes) : NULL;
  if (dev_bytes && !dev) {
    qd_turn_state_free(ts);
    return -1;
  }
  e->state.history[pos] = tok;
  int ids_rc = qd_turn_state_set_ids(ts, e->state.history, prompt_count,
                                     e->state.history + prompt_count, gen_count);
  int aux_rc = aux_bytes ? qd_turn_state_set_bytes(
                               &ts->aux, &ts->aux_bytes,
                               stage_data(e->draft.channels), (size_t)aux_bytes)
                         : 0;
  if (ids_rc || aux_rc) {
    free(dev);
    qd_turn_state_free(ts);
    return -1;
  }
  if (dev_bytes && mg15_park_turn_transfer(&e->g, stage_transfer, dev, pos, 1)) {
    free(dev);
    qd_turn_state_free(ts);
    return -1;
  }
  ts->arch = QD_ARCH_MUSE_GLIMMER;
  ts->capacity = e->g.capacity;
  ts->pos = pos;
  ts->pending_id = tok;
  ts->max_tokens = max_tokens;
  ts->stop_count = stop_count;
  if (stop_count)
    memcpy(ts->stops, stops, (size_t)stop_count * sizeof *stops);
  ts->has_sampling = sampling;
  if (sampling && samp)
    ts->sampling = *samp;
  ts->sampler_rng = sampling ? qs_rng(e->sampler) : 0;
  ts->draft_shortlist = e->g.draft ? e->draft.shortlist : 0;
  ts->draft_shortlist_misses = misses;
  ts->copy_misses = e->copier.misses;
  ts->copy_pause = e->copier.pause;
  ts->extra_written = e->state.written;
  ts->reuse = (uint32_t)q->reuse;
  memcpy(ts->stats_mtp, r->mtp, sizeof ts->stats_mtp);
  memcpy(ts->stats_copy, r->copy, sizeof ts->stats_copy);
  ts->first_id_s = first_id_s;
  ts->decode_gpu_s = decode_gpu_s;
  ts->device_state = dev;
  ts->device_bytes = (size_t)dev_bytes;
  reset_state(e);
  *q->turn_out = ts;
  return 1;
}

static int run_request(mg15_engine *e, const qd_engine_request *q,
                       uint32_t *out_ids, qd_engine_result *r) {
  memset(r, 0, sizeof *r);
  if (q->turn_out)
    *q->turn_out = NULL;
  if (e->failed)
    return -1;
  const qd_turn_state *ts = q->resume_turn;
  const uint32_t vocab = e->g.cfg.vocab;
  e->gpu_seconds = 0.0;
  double t0 = now(), decode_t0 = t0;
  int sampling = 0;
  const qd_engine_sampling *samp = NULL;
  uint32_t chunks = 0, prompt_count = 0, max_tokens = 0, stop_count = 0;
  const uint32_t *stops = NULL;
  mg15_draft *draft = &e->draft;
  uint32_t *map = NULL;
  uint64_t misses = 0;
  double prefill_gpu = 0.0, gpu_base = 0.0;
  uint32_t pos = 0, generated = 0, step = 0, tok = 0;
  double first_id_s = -1.0;
  uint32_t batch[MG15_BULK_MAX], cursor = 0, pending = 0;
  uint32_t bulk_total = 0, bulk_offset = 0, bulk_accepted = 0;
  int copy_stage = 0, last_copied = 0;
  float recent = 4.0f; // running mean of accepted proposals per block
  uint32_t last_verify_w = e->g.draft ? e->g.draft->verify_rows : 0u;
  int single_pre_ready = 0;
  uint32_t single_pre_slot = 0, single_pre_pos = 0, single_cur_slot = 0;
  uint16_t *logits = stage_data(e->g.logits);
  uint32_t *tokens = stage_data(e->g.token);
  if (ts) {
    if (qd_turn_state_validate(ts, QD_ARCH_MUSE_GLIMMER, e->g.capacity, vocab))
      return EFAIL(e, "invalid Glimmer turn state");
    uint64_t need_dev = mg15_park_turn_bytes(&e->g, ts->pos);
    if (ts->device_bytes != need_dev)
      return EFAIL(e, "Glimmer turn state size mismatch");
    if (ts->draft_shortlist &&
        (!e->g.draft || !draft->channels || !ts->aux ||
         ts->aux_bytes != MGDF_MAP_BYTES))
      return EFAIL(e, "Glimmer shortlist state mismatch");
    sampling = ts->has_sampling;
    samp = &ts->sampling;
    if (sampling && qs_restore(&e->sampler, vocab, samp, ts->sampler_rng,
                               ts->ids, ts->prompt_count, ts->generated))
      return EFAIL(e, "cannot restore Glimmer sampler");
    reset_state(e);
    if (need_dev &&
        mg15_park_turn_transfer(&e->g, stage_transfer, ts->device_state, ts->pos, 0))
      return EFAIL(e, "cannot restore the Glimmer conversation");
    e->state.valid = ts->pos;
    e->state.written = ts->extra_written;
    memcpy(e->state.history, ts->ids, (size_t)ts->pos * sizeof(uint32_t));
    draft->shortlist = ts->draft_shortlist;
    misses = ts->draft_shortlist_misses;
    e->copier.misses = ts->copy_misses;
    e->copier.pause = ts->copy_pause;
    if (draft->shortlist) {
      map = stage_data(draft->channels);
      memcpy(map, ts->aux, MGDF_MAP_BYTES);
    }
    prompt_count = ts->prompt_count;
    max_tokens = ts->max_tokens;
    stop_count = ts->stop_count;
    stops = ts->stops;
    pos = ts->pos;
    generated = ts->generated;
    step = ts->generated - 1u;
    tok = ts->pending_id;
    first_id_s = ts->first_id_s;
    gpu_base = ts->decode_gpu_s;
    memcpy(r->mtp, ts->stats_mtp, sizeof r->mtp);
    memcpy(r->copy, ts->stats_copy, sizeof r->copy);
    decode_t0 = now();
    goto next_block;
  }
  if (!q->count)
    return EFAIL(e, "prompt must not be empty");
  if (!qd_request_fits(e->g.capacity, q->count, q->max_tokens))
    return EFAIL(e, "request (%u + %u) exceeds capacity %u", q->count,
                 q->max_tokens, e->g.capacity);
  for (uint32_t i = 0; i < q->count; ++i)
    if (q->ids[i] >= vocab)
      return EFAIL(e, "token ID outside vocabulary");

  sampling = q->sampling && q->sampling->temperature > 0.0f;
  samp = q->sampling;
  if (sampling && qs_begin(&e->sampler, vocab, samp, q->ids, q->count))
    return EFAIL(e, "invalid sampling parameters");
  prompt_count = q->count;
  max_tokens = q->max_tokens;
  stop_count = q->stop_count;
  stops = q->stops;
  e->copier.misses = e->copier.pause = 0;

  check_pressure(e->park);
  uint32_t reused = match_prefix(e, q, r);
  if (!reused)
    reset_state(e);
  else if (reused < e->state.valid)
    e->state.valid = reused;
  if (reused < q->count)
    e->state.saved_count = 0;
  if (trim_kv(e, q->count))
    return -1;
  r->reset_s = now() - t0;

  if (reused < q->count) {
    uint32_t pos = reused;
    uint32_t split_i = 0;
    // Checkpoint only existing prefill boundaries, never split a Metal batch.
    // Keep the prefix before the changing tools and task-specific tail.
    uint32_t mark = 0, early = 0;
    // OpenCode may send a short title request before the chat. Preserve the
    // mark even if a small part of that wrapper already matched.
    if (e->park && q->reuse && q->early_mark && reused < 4096u &&
        !q->split_count && q->count > 4096u) {
      uint32_t limit = q->count - 1u < 12288u ? q->count - 1u : 12288u;
      mark = reused + (limit - reused) / e->chunk * e->chunk;
      // OpenCode sessions in different projects may share only the harness
      // and tool catalog. Keep one earlier chunk if the deeper checkpoint
      // cannot rewind that far. Never change the prefill schedule.
      if (mark >= 8192u && reused < 2048u)
        early = reused + (2048u - reused + e->chunk - 1u) / e->chunk * e->chunk;
    }
    // Only persist standard, aligned cold prefixes. A nonempty live
    // or parked match keeps its own chunk boundaries and arithmetic.
    const mg15_prefix *disk =
        !reused && mark && !e->g.tap && e->disk.store ? &e->disk : NULL;
    if (disk) {
      double tp = now();
      pos = mg15_park_resume(e->park, disk, &e->state, q->ids, mark, e->chunk);
      if (pos) {
        r->reused = r->shared = pos;
        r->reuse_source = QD_REUSE_PREFIX_DISK;
      }
      r->park_s += now() - tp;
    }
    while (pos < q->count) {
      uint32_t left = q->count - pos;
      uint32_t step = left < e->chunk ? left : e->chunk;
      if (q->splits) {
        while (split_i < q->split_count && q->splits[split_i] <= pos)
          ++split_i;
        if (split_i < q->split_count) {
          uint32_t to_split = q->splits[split_i] - pos;
          if (to_split < step)
            step = to_split;
        }
      }
      int last = (pos + step == q->count);
      double tc = now();
      if (run_step(e, q->ids + pos, pos, step, last))
        return -1;
      e->chunk_s[chunks++] = now() - tc;
      memcpy(e->state.history + pos, q->ids + pos, (size_t)step * sizeof *q->ids);
      pos += step;
      e->state.valid = pos;
      int cancelled = pos < q->count && q->prefill_progress &&
                      q->prefill_progress(q->context, pos, q->count);
      // An immediate retry can use a completed batch within the early
      // checkpoint range. Only use spare RAM, never evict a conversation
      // or start a disk write on cancellation.
      int save = pos == mark || pos == early || (cancelled && pos < mark);
      if (save || mg15_park_count(e->park))
        check_pressure(e->park);
      if (save) {
        double tp = now();
        mg15_park_mark(e->park, &e->state, cancelled || pos == early,
                       cancelled ? NULL : disk);
        r->park_s += now() - tp;
      }
      if (cancelled) {
        reset_state(e);
        r->chunks = chunks;
        r->chunk_seconds = e->chunk_s;
        return 0;
      }
    }
    e->state.saved_count = q->count;
    e->state.saved_token = *(const uint32_t *)stage_data(e->g.token);
    memcpy(e->state.saved_logits, stage_data(e->g.logits),
           (size_t)e->g.cfg.vocab * 2u);
  }
  r->chunks = chunks;
  r->chunk_seconds = e->chunk_s;

  // Build a fresh map from this prompt only, including after a rewind. Only
  // the packed INT4 head has kernels that score a subset of its rows.
  draft->shortlist = 0;
  if (e->g.draft && !e->g.head.format.bits && q->count >= 4096u &&
      q->max_tokens > 2u && draft->verify_rows > 2u) {
    map = stage_data(draft->channels);
    draft->shortlist = mgdf_channels(q->ids, q->count, map);
    if (draft->shortlist == MGDF_VOCAB)
      draft->shortlist = 0;
  }

  prefill_gpu = e->gpu_seconds;
  pos = q->count;
  for (; step < max_tokens; ++step) {
    // Sample the target, never the draft. Consume one draw per emitted ID,
    // in order. A match allows reuse of the next verified row. On mismatch
    // the already drawn ID is the correction; discard all remaining rows.
    if (sampling) {
      int64_t drawn = qs_draw(e->sampler, logits + (size_t)cursor * vocab, NULL);
      if (drawn < 0) {
        if (single_pre_ready)
          stage_discard_slot(single_pre_slot);
        return EFAIL(e, "sampling failed");
      }
      tok = (uint32_t)drawn;
    } else {
      tok = tokens[cursor];
    }
    tok = qs_hold(q->constraint, tok, logits + (size_t)cursor * vocab, vocab,
                  sampling ? e->sampler : NULL);
    if (q->constraint && tok >= vocab) {
      if (single_pre_ready)
        stage_discard_slot(single_pre_slot);
      return EFAIL(e, "no ID may come next");
    }
    if (first_id_s < 0.0)
      first_id_s = now() - t0;
    int stop = q->emit && q->emit(q->context, &tok, 1u);
    if (out_ids)
      out_ids[generated] = tok;
    ++generated;
    if (!(generated & 127u) && mg15_park_count(e->park))
      check_pressure(e->park);
    for (uint32_t s = 0; s < stop_count; ++s)
      if (stops[s] == tok)
        stop = 1;
    if (sampling)
      qs_record(e->sampler, tok);
    if (stop || generated == max_tokens) {
      if (single_pre_ready) {
        stage_discard_slot(single_pre_slot);
        single_pre_ready = 0;
      }
      if (cursor) {
        memcpy(logits, logits + (size_t)cursor * vocab, (size_t)vocab * 2u);
        tokens[0] = tokens[cursor];
      }
      break;
    }
    if (tok >= vocab) {
      if (single_pre_ready)
        stage_discard_slot(single_pre_slot);
      return EFAIL(e, "invalid replacement ID");
    }
    if (draft->shortlist && !mgdf_covered(map, draft->shortlist, tok, &misses))
      draft->shortlist = 0;
    if (cursor < pending && batch[bulk_offset + cursor + 1u] == tok) {
      ++cursor;
      ++r->mtp[1];
      if (last_copied)
        ++r->copy[2];
    } else if (bulk_total && cursor == pending &&
               bulk_offset + cursor + 1u < bulk_total &&
               batch[bulk_offset + cursor + 1u] == tok) {
      ++r->mtp[1];
      ++r->copy[2];
      bulk_accepted += pending + 1u;
      bulk_offset += pending + 1u;
      uint32_t rem = bulk_total - bulk_offset;
      uint32_t head_w = rem < MGDF_MAX_VERIFY ? rem : MGDF_MAX_VERIFY;
      if (run_head(e, bulk_offset, head_w))
        return -1;
      cursor = 0;
      pending = head_w - 1u;
    } else {
      if (last_copied) {
        uint32_t proposed = bulk_total ? bulk_total - 1u : pending;
        uint32_t accepted = bulk_total ? bulk_accepted + cursor : cursor;
        qd_copy_observe(&e->copier, proposed, accepted);
        if (bulk_total && accepted < bulk_total / 2u)
          e->copier.pause = 64u;
        // Ramp copied block width 4 -> 16 -> 64 -> 128 only after full hits
        // in copy-only mode; with DFlash-2 bulk copies ramp 64 -> 128 directly.
        if (accepted == proposed && proposed >= 3u) {
          if (bulk_total >= MG15_BULK_MID)
            copy_stage = 3;
          else if (!bulk_total && proposed >= MGDF_MAX_VERIFY - 1u)
            copy_stage = 2;
          else if (!bulk_total && copy_stage == 0)
            copy_stage = 1;
        } else {
          copy_stage = 0;
        }
      } else {
        copy_stage = 0;
        if (pending)
          recent += 0.25f * ((float)cursor - recent);
      }
      bulk_total = bulk_offset = bulk_accepted = 0;
      last_copied = 0;
      if (!e->g.tap && q->preempt_check && q->turn_out &&
          q->preempt_check(q->context, generated)) {
        if (single_pre_ready) {
          stage_discard_slot(single_pre_slot);
          single_pre_ready = 0;
        }
        int ps = pause_mg15_turn(e, q, prompt_count, generated, pos, tok,
                                 max_tokens, stops, stop_count, sampling, samp,
                                 misses, first_id_s,
                                 gpu_base + (e->gpu_seconds - prefill_gpu), r);
        if (ps < 0)
          return -1;
        if (ps > 0)
          break;
      }
    next_block:
      {
        uint32_t left = max_tokens - generated;
        batch[0] = tok;
        uint32_t width = 1u;
        uint32_t bulk_w = 0u;
        int slot1_ready = 0;
        if (e->copier.gram && !e->g.tap && left > 1u) {
          e->state.history[pos] = tok;
          uint32_t room = left < MG15_BULK_MAX ? left : MG15_BULK_MAX;
          if (room > e->work_rows)
            room = e->work_rows;
          // With 16-row DFlash-2 loaded, only preempt the assistant for bulk
          // copied runs (>= 32 rows after a 16-token verbatim prompt match);
          // self-copying short generated boilerplate is slower than DFlash-2.
          int dflash_bulk_only = e->g.draft && e->g.bulk_x;
          uint32_t src_limit = dflash_bulk_only ? prompt_count : pos + 1u;
          uint32_t copied =
              qd_copy_propose_prefix(&e->copier, e->state.history, pos + 1u,
                                     src_limit, room, batch + 1u);
          if (copied) {
            uint32_t total = copied + 1u;
            if (dflash_bulk_only) {
              if (total >= MG15_BULK_MIN) {
                if (copy_stage >= 3 && total >= MG15_BULK_MAX)
                  bulk_w = MG15_BULK_MAX;
                else if (total >= MG15_BULK_MID)
                  bulk_w = MG15_BULK_MID;
                else
                  bulk_w = MG15_BULK_MIN;
                width = bulk_w;
              } else {
                copied = 0;
              }
            } else {
              uint32_t stage_cap = copy_stage == 0 ? 4u
                                 : copy_stage == 1 ? MGDF_MAX_VERIFY
                                 : copy_stage == 2 ? MG15_BULK_MID
                                                   : MG15_BULK_MAX;
              if (total > stage_cap)
                total = stage_cap;
              if (e->g.bulk_x && copy_stage >= 2 && total >= MG15_BULK_MIN) {
                if (copy_stage >= 3 && total >= MG15_BULK_MAX)
                  bulk_w = MG15_BULK_MAX;
                else if (total >= MG15_BULK_MID)
                  bulk_w = MG15_BULK_MID;
                else
                  bulk_w = MG15_BULK_MIN;
                width = bulk_w;
              } else {
                uint32_t cap = total < MGDF_MAX_VERIFY ? total : MGDF_MAX_VERIFY;
                width = verify_span(e, pos, cap);
                if (width < 2u)
                  copied = 0;
              }
            }
            if (copied) {
              last_copied = 1;
              ++r->copy[0];
              r->copy[1] += width - 1u;
              r->mtp[0] += width - 1u;
              ++r->mtp[3];
            }
          }
        }
        if (!last_copied && e->g.draft && !e->g.tap && left > 1u) {
          width = verify_width(e, pos, left);
          // Scoring 15 proposals takes about 1.6 ms longer than scoring four.
          // Ask for a short draft while the target accepts less than one a block.
          if (recent < 1.0f && width >= MGDF_TILE)
            width = MGDF_TILE - 1u;
          if (width > 1u) {
            if (single_pre_ready) {
              stage_discard_slot(single_pre_slot);
              single_pre_ready = 0;
            }
            if (propose(e, pos, tok, &width, batch + 1u, &last_verify_w,
                        &slot1_ready))
              return -1;
            r->mtp[0] += width - 1u;
            ++r->mtp[3];
          }
        }
        if (bulk_w) {
          if (single_pre_ready) {
            stage_discard_slot(single_pre_slot);
            single_pre_ready = 0;
          }
          if (run_step(e, batch, pos, bulk_w, MG15_BULK) ||
              run_head(e, 0u, MGDF_MAX_VERIFY))
            return -1;
          bulk_total = bulk_w;
          bulk_offset = 0;
          bulk_accepted = 0;
          cursor = 0;
          pending = MGDF_MAX_VERIFY - 1u;
          ++r->mtp[2];
        } else if (slot1_ready && width > 1u) {
          if (pos + width > e->state.written)
            e->state.written = pos + width;
          memcpy(stage_data(e->g.io_ids), batch, (size_t)width * sizeof *batch);
          e->active = &e->saved[MG_GRAPH_VERIFY + width - 2u];
          if (stage_commit_slot(1) || stage_wait_slot(1) < 0.0) {
            e->failed = 1;
            return EFAIL(e, "Muse Glimmer verify slot 1 failed");
          }
          e->gpu_seconds += stage_gpu_seconds();
          if (e->g.can_verify)
            ++r->mtp[2];
          cursor = 0;
          pending = width - 1u;
        } else if (width == 1u && !stage_profiling()) {
          uint32_t slot = single_cur_slot;
          unsigned gslot = slot ? MG_GRAPH_SINGLE_ALT : MG_GRAPH_SINGLE;
          if (single_pre_ready && single_pre_pos == pos) {
            slot = single_pre_slot;
            gslot = slot ? MG_GRAPH_SINGLE_ALT : MG_GRAPH_SINGLE;
            single_pre_ready = 0;
            if (pos + 1u > e->state.written)
              e->state.written = pos + 1u;
            *(uint32_t *)stage_data(e->g.io_ids) = tok;
          } else {
            if (single_pre_ready) {
              stage_discard_slot(single_pre_slot);
              single_pre_ready = 0;
            }
            if (pos + 1u > e->state.written)
              e->state.written = pos + 1u;
            *(uint32_t *)stage_data(e->g.io_ids) = tok;
            uint32_t count = 0;
            if (mg15_graph_build(&e->g, pos, 1u, 1, e->ops, MG15_MAX_OPS,
                                 &count) ||
                prepare(e, &e->saved[gslot], count) ||
                stage_encode_saved_slot(slot, e->saved[gslot].handle,
                                        e->saved[gslot].plan)) {
              e->failed = 1;
              return -1;
            }
          }
          e->active = &e->saved[gslot];
          if (stage_commit_slot(slot)) {
            e->failed = 1;
            return EFAIL(e, "Muse Glimmer single-row slot %u commit failed", slot);
          }
          if (left > 1u) {
            uint32_t next_slot = slot ^ 1u;
            unsigned ngslot = next_slot ? MG_GRAPH_SINGLE_ALT : MG_GRAPH_SINGLE;
            mg15_saved *nv = &e->saved[ngslot];
            uint32_t ncount = 0;
            if (nv->count &&
                !mg15_graph_build(&e->g, pos + 1u, 1u, 1, e->ops, MG15_MAX_OPS,
                                  &ncount)) {
              int prc = patch_existing(e, nv, ncount);
              if (prc < 0) {
                stage_wait_slot(slot);
                e->failed = 1;
                return -1;
              }
              if (prc == 0 &&
                  !stage_encode_saved_slot(next_slot, nv->handle, nv->plan)) {
                single_pre_ready = 1;
                single_pre_slot = next_slot;
                single_pre_pos = pos + 1u;
              }
            }
          }
          if (stage_wait_slot(slot) < 0.0) {
            if (single_pre_ready)
              stage_discard_slot(single_pre_slot);
            e->failed = 1;
            return EFAIL(e, "Muse Glimmer single-row slot %u failed", slot);
          }
          e->gpu_seconds += stage_gpu_seconds();
          single_cur_slot = slot ^ 1u;
          if (e->g.can_verify)
            ++r->mtp[2];
          cursor = 0;
          pending = 0;
        } else {
          if (single_pre_ready) {
            stage_discard_slot(single_pre_slot);
            single_pre_ready = 0;
          }
          if (run_step(e, batch, pos, width, width > 1u ? MG15_VERIFY : 1))
            return -1;
          if (e->g.can_verify)
            ++r->mtp[2];
          cursor = 0;
          pending = width - 1u;
        }
      }
    }
    // Only the anchor and matched inputs become visible to subsequent turns.
    // The write position still covers every row that touched the rings.
    e->state.history[pos++] = tok;
    e->state.valid = pos;
  }
  if (single_pre_ready)
    stage_discard_slot(single_pre_slot);

  double t_end = now();
  r->first_id_s = first_id_s >= 0.0 ? first_id_s : (t_end - t0);
  r->decode_wall_s =
      ts ? (t_end - decode_t0)
         : (generated > 1u ? (t_end - t0 - r->first_id_s) : 0.0);
  r->decode_gpu_s = gpu_base + (e->gpu_seconds - prefill_gpu);
  r->generated = generated;
  r->parked = mg15_park_count(e->park);
  r->parked_bytes = mg15_park_bytes(e->park);
  r->scratch_bytes = e->g.scratch.bytes;
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  return 0;
}

static int mg15_generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                         uint32_t tokens, uint32_t *out, qd_engine_result *r) {
  mg15_engine *e = (mg15_engine *)a;
  qd_engine_request q = {
      .ids = ids, .count = count, .max_tokens = tokens, .reuse = 0};
  return run_request(e, &q, out, r);
}

static int mg15_stream(qd_adapter *a, const qd_engine_request *q,
                       qd_engine_result *r) {
  return run_request((mg15_engine *)a, q, NULL, r);
}

static int mg15_set_taps(qd_adapter *a, const uint32_t *layers, uint32_t count) {
  mg15_engine *e = (mg15_engine *)a;
  (void)layers;
  if (!count) {
    e->g.tap = 0;
    return 0;
  }
  if (!e->tap_buf) {
    int h = stage_buffer((size_t)e->g.cfg.layers * e->g.cfg.hidden * 2u);
    if (h <= 0)
      return EFAIL(e, "cannot allocate tap buffer");
    e->tap_buf = (uint32_t)h;
  }
  e->g.tap = e->tap_buf;
  return 0;
}

static const uint16_t *mg15_tap(const qd_adapter *a, uint32_t i, uint32_t *rows,
                                uint32_t *width) {
  const mg15_engine *e = (const mg15_engine *)a;
  if (!e->g.tap || i != 0)
    return NULL;
  *rows = e->g.cfg.layers;
  *width = e->g.cfg.hidden;
  return stage_data(e->g.tap);
}

static const uint16_t *mg15_logits(const qd_adapter *a, uint32_t *count) {
  const mg15_engine *e = (const mg15_engine *)a;
  if (count)
    *count = e->g.cfg.vocab;
  return stage_data(e->g.logits);
}

static uint32_t mg15_logical_layers(const qd_adapter *a) {
  return ((const mg15_engine *)a)->g.cfg.layers;
}

static void mg15_close(qd_adapter *a) {
  mg15_engine *e = (mg15_engine *)a;
  if (!e)
    return;
  mg15_prefix_close(&e->disk);
  mg15_park_close(e->park);
  qd_copy_free(&e->copier);
  qs_close(e->sampler);
  qd_weights_free(e->draft_weights);
  qd_checkpoint_close(e->draft_ck);
  qd_weights_free(e->weights);
  if (e->opened)
    stage_close();
  qd_scratch_free(&e->g.scratch);
  free(e->state.history);
  free(e->state.saved_logits);
  free(e->chunk_s);
  free(e->ops);
  for (unsigned i = 0; i < MG_GRAPH_COUNT; ++i)
    free(e->saved[i].ops);
  free(e);
}

static qd_adapter *mg15_open(const char *directory, const char *metallib,
                             const qd_engine_options *options, char *error,
                             size_t error_size) {
  int draft = options->dflash_dir && *options->dflash_dir;
  int copies = options->copy_gram != 0;
  if (options->depth || (!draft && !copies && options->batch_verify) ||
      (copies && !options->batch_verify) || options->copy_gram > 64u ||
      options->copy_limit > QD_ENGINE_COPY_LIMIT ||
      (!copies && options->copy_limit) || options->vocab_limit ||
      options->kv_cache_q4 ||
      (options->dflash_max_rows && (!draft || options->dflash_max_rows < 2u ||
                                    options->dflash_max_rows > MGDF_MAX_VERIFY))) {
    fail_msg(error, error_size,
             "Muse Glimmer 1.5 requires BF16 KV, plain decoding, copied drafts "
             "or its INT4 DFlash-2 assistant (verification width 2-16)");
    return NULL;
  }
  mg15_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail_msg(error, error_size, "out of memory");
    return NULL;
  }
  e->options = *options;
  e->costs = mgdf_m5_max;
  e->g.can_verify = draft || (copies && options->batch_verify);
  e->copier.gram = options->copy_gram;
  if (options->copy_limit)
    e->copier.limit = options->copy_limit;
  else if (draft && options->dflash_max_rows && options->dflash_max_rows < MGDF_TILE)
    e->copier.limit = options->dflash_max_rows - 1u;
  else
    e->copier.limit = MG15_BULK_MAX - 1u;
  // With wide DFlash-2 enabled, require a 16-token verbatim match so bulk
  // copies only preempt the 16-row assistant on genuine long repeats.
  if (draft && !options->copy_limit && e->copier.gram && e->copier.gram < 16u &&
      (!options->dflash_max_rows || options->dflash_max_rows >= MGDF_TILE))
    e->copier.gram = 16u;
  e->chunk = options->chunk && options->chunk <= QD_MAX_CHUNK
                 ? options->chunk
                 : MG15_DEFAULT_CHUNK;
  uint32_t verify = e->g.can_verify ? MGDF_MAX_VERIFY : 1u;
  if (e->copier.gram && e->copier.limit >= MG15_BULK_MIN - 1u)
    verify = MG15_BULK_MAX;
  uint32_t key_rows = qd_prefix_rows_key(e->chunk, verify);
  e->g.scratch.create = scratch_alloc_cb;
  e->g.scratch.context = e;
  e->g.scratch.lowest_handle = 1;
  e->g.scratch.limit =
      options->scratch_limit ? options->scratch_limit : QD_ENGINE_SCRATCH_LIMIT;

  int disk = options->glimmer_prefix_dir && *options->glimmer_prefix_dir;
  if (disk != !!options->glimmer_prefix_bytes ||
      (disk && (!options->park_count || !options->park_bytes))) {
    fail_msg(error, error_size, "Glimmer disk prefix reuse requires a directory, "
             "a disk budget and host parking");
    mg15_close((qd_adapter *)e);
    return NULL;
  }
  qd_hardware hw;
  e->g.int8_prefill = !qd_hardware_probe(&hw) &&
                      qd_int8_prefill((qd_prefill)options->prefill, &hw, NULL, 0);
  if (disk && mg15_prefix_key(directory, options->dflash_dir, metallib, e->g.int8_prefill,
                              options->capacity, key_rows, e->disk.key)) {
    fail_msg(error, error_size, "cannot identify files for Glimmer disk prefix reuse");
    mg15_close((qd_adapter *)e);
    return NULL;
  }

  if (mg15_read_checkpoint(directory, &e->g.cfg, e->g.error, sizeof e->g.error)) {
    fail_msg(error, error_size, "%s", e->g.error);
    mg15_close((qd_adapter *)e);
    return NULL;
  }
  uint32_t limit = e->g.cfg.max_positions < QD_POSITION_LIMIT
                       ? e->g.cfg.max_positions
                       : QD_POSITION_LIMIT;
  e->g.capacity = options->capacity ? options->capacity
                                    : (limit < MG15_DEFAULT_CAPACITY
                                           ? limit
                                           : MG15_DEFAULT_CAPACITY);
  if (e->g.capacity > limit) {
    fail_msg(error, error_size, "capacity %u exceeds %u positions",
             e->g.capacity, limit);
    mg15_close((qd_adapter *)e);
    return NULL;
  }
  if (e->chunk > e->g.capacity)
    e->chunk = e->g.capacity;
  e->work_rows = qd_work_rows(e->chunk, verify, e->g.capacity);

  if (mg15_ops_register()) {
    fail_msg(error, error_size, "cannot register Muse Glimmer kernels");
    mg15_close((qd_adapter *)e);
    return NULL;
  }
  if (stage_open(metallib)) {
    fail_msg(error, error_size, "%s", stage_open_error());
    mg15_close((qd_adapter *)e);
    return NULL;
  }
  e->opened = 1;

  double t0 = now();
  // Reserve buffer 0 first so no valid buffer handle is 0 (0 marks absent).
  if (stage_buffer(64) < 0) {
    fail_msg(error, error_size, "cannot allocate initial stage buffer");
    mg15_close((qd_adapter *)e);
    return NULL;
  }
  e->weights =
      qd_weights_bind(directory, QD_BACKBONE, e->g.error, sizeof e->g.error);
  if (!e->weights || bind_roles(e) ||
      (draft && prepare_draft(e, options->dflash_dir)) || alloc_state(e)) {
    fail_msg(error, error_size, "%s", e->g.error);
    mg15_close((qd_adapter *)e);
    return NULL;
  }
  e->park = mg15_park_open(&e->g, stage_transfer, options->park_count, options->park_bytes);
  if (disk) {
    uint8_t key[32];
    if (!e->park || mg15_prefix_key(directory, options->dflash_dir, metallib, e->g.int8_prefill,
                                     options->capacity, key_rows, key) ||
        memcmp(key, e->disk.key, sizeof key)) {
      fail_msg(error, error_size, "cannot establish a stable Glimmer prefix cache");
      mg15_close((qd_adapter *)e);
      return NULL;
    }
    if (mg15_prefix_open(&e->disk, options->glimmer_prefix_dir,
                         options->glimmer_prefix_bytes, error, error_size)) {
      mg15_close((qd_adapter *)e);
      return NULL;
    }
  }
  e->bind_s = now() - t0;

  if (mg15_graph_prime(&e->g, e->chunk, e->ops, MG15_MAX_OPS)) {
    fail_msg(error, error_size, "%s", e->g.error);
    mg15_close((qd_adapter *)e);
    return NULL;
  }
  // Only now: priming builds graphs at the end of the capacity without running them.
  e->g.reserve = reserve_kv;
  e->g.reserve_ctx = e;
  if (options->prewarm) {
    double tp = now();
    const char *kernels[MG15_MAX_KERNELS];
    if (stage_compile_pipelines(kernels, mg15_graph_kernels(&e->g, kernels)) ||
        stage_warm_residency() < 0) {
      fail_msg(error, error_size, "cannot compile Muse Glimmer pipelines");
      mg15_close((qd_adapter *)e);
      return NULL;
    }
    e->prewarm_s = now() - tp;
  }
  if (draft && stage_routes() && find_costs(e, directory, metallib)) {
    fail_msg(error, error_size, "%s", e->g.error);
    mg15_close((qd_adapter *)e);
    return NULL;
  }
  return (qd_adapter *)e;
}

static uint32_t mg15_capacity(const qd_adapter *a) {
  return ((const mg15_engine *)a)->g.capacity;
}

static double mg15_warm(qd_adapter *a) {
  return a ? stage_warm_residency() : -1.0;
}

static const char *mg15_error(const qd_adapter *a) {
  return ((const mg15_engine *)a)->g.error;
}

static const char *mg15_draft_mode(const qd_adapter *a) {
  const mg15_engine *e = (const mg15_engine *)a;
  return e->g.draft ? "dflash2" : e->copier.gram ? "copy" : "plain";
}

static const char *mg15_prefill_precision(const qd_adapter *a) {
  return mg15_graph_int8(&((const mg15_engine *)a)->g) ? "int8" : "bf16";
}

static uint32_t mg15_shed(qd_adapter *a, int level, uint64_t *freed) {
  return mg15_park_shed(((mg15_engine *)a)->park, level, freed);
}

const qd_adapter_ops qd_muse_glimmer_adapter_ops = {
    .arch = QD_ARCH_MUSE_GLIMMER,
    .name = "muse_glimmer",
    .open = mg15_open,
    .close = mg15_close,
    .generate = mg15_generate,
    .stream = mg15_stream,
    .capacity = mg15_capacity,
    .warm = mg15_warm,
    .error = mg15_error,
    .draft_mode = mg15_draft_mode,
    .prefill = mg15_prefill_precision,
    .set_taps = mg15_set_taps,
    .tap = mg15_tap,
    .logits = mg15_logits,
    .logical_layers = mg15_logical_layers,
    .shed_parked = mg15_shed,
};
