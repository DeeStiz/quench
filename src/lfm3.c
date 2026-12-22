// LFM3 adapter (QD_ARCH_LFM3): Liquid's LFM3-VL text decoder over the shared
// Metal 4 runtime. BF16 or MLX affine weights, BF16 K/V rings, short
// convolutions whose inputs are kept in a ring too. A rejected draft row
// therefore needs no undo: the next block starts at an earlier position.
//
// Streamed requests reuse the live conversation, its prompt snapshots and
// host-parked conversations through the Qwen3.5 store (qwen35_park.h). Full
// attention is position indexed; the sliding and convolution rings are its
// rolling state. See docs/lfm3.md.
#include "adapter.h"
#include "affine_quantize.h"
#include "copy_draft.h"
#include "dflash.h"
#include "graph_cache.h"
#include "lfm3_draft.h"
#include "logit_sampler.h"
#include "qwen35_park.h"
#include "stage_device.h"
#include "turn_state.h"
#include "verify_width.h"
#include "weights_bind.h"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum { LFM3_VARIANTS = 128 };

typedef struct {
  qd_engine_options options;
  lfm3_graph g;
  qd_weights *weights, *draft_weights;
  qd_checkpoint *draft_ck;
  lfm3_draft draft; // in use when g.draft is set
  qs_sampler *sampler;
  int opened, failed;
  uint32_t max_drafts; // most draft rows to verify at once
  int reusing; // the current request tracks the live conversation
  double bind_s, prewarm_s, gpu_seconds;
  uint32_t pos;
  uint64_t state_bytes[LFM3_MAX_LAYERS][2];
  q35_park_store park;
  qd_copier copier;
  uint32_t *history; // prompt and output IDs of the current request
  qd_op *ops;
  qd_graph_cache cache;
  double *chunk_s;
} lfm3_engine;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}
#define EFAIL(e, ...) fail((e)->g.error, sizeof (e)->g.error, __VA_ARGS__)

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

static int matrix(lfm3_engine *e, q35_matrix *out, const char *stem, const char *name,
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
  *out = (q35_matrix){.weight = t->handle, .scales = s ? s->handle : 0, .biases = b ? b->handle : 0};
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

static uint32_t draft_handle(void *context, const char *name) {
  const qd_weights *w = context;
  for (uint32_t i = 0; i < qd_weights_count(w); ++i)
    if (!strcmp(qd_weights_tensor(w, i)->name, name))
      return qd_weights_tensor(w, i)->handle;
  return 0;
}

// The selector's codebooks are read on the CPU.
static const uint16_t *codebook(uint32_t handle) {
  const void *mapped = stage_mapped_data(handle);
  return mapped ? mapped : stage_data(handle);
}

// Pack one BF16 projection of the draft from its file.
static int pack_draft(void *context, q35_matrix *w, const char *name, uint32_t rows,
                      uint32_t columns) {
  lfm3_engine *e = context;
  const qd_tensor *t = NULL;
  for (uint32_t i = 0; !t && i < qd_checkpoint_count(e->draft_ck); ++i)
    if (!strcmp(qd_checkpoint_tensor(e->draft_ck, i)->name, name))
      t = qd_checkpoint_tensor(e->draft_ck, i);
  uint64_t n = (uint64_t)rows * columns;
  if (!t || !(w->weight = buffer(e, n * w->bits / 8u)) ||
      !(w->scales = buffer(e, n / w->group * 2u)) || !(w->biases = buffer(e, n / w->group * 2u)))
    return -1;
  int fd = openat(qd_checkpoint_directory(e->draft_ck), qd_checkpoint_shard(e->draft_ck, t->shard),
                  O_RDONLY);
  uint64_t skip = t->offset % (uint64_t)getpagesize();
  char *file = fd < 0 ? MAP_FAILED
                      : mmap(NULL, t->bytes + skip, PROT_READ, MAP_PRIVATE, fd,
                             (off_t)(t->offset - skip));
  if (fd >= 0)
    close(fd);
  if (file == MAP_FAILED)
    return EFAIL(e, "cannot read %s of the LFM3 draft", name);
  qd_affine_quantize((const uint16_t *)(file + skip), rows, columns, w->group, w->bits,
                     stage_data(w->weight), stage_data(w->scales), stage_data(w->biases));
  munmap(file, t->bytes + skip);
  return 0;
}

static int bind_draft(lfm3_engine *e) {
  lfm3_draft *d = &e->draft;
  char *error = e->g.error;
  size_t size = sizeof e->g.error;
  if (!(e->draft_weights = qd_weights_bind_selected(e->draft_ck, QD_BACKBONE, lfm3_draft_stored,
                                                     error, size)) ||
      lfm3_draft_bind(d, draft_handle, e->draft_weights, error, size))
    return -1;
  if (!codebook(d->predecessor) || !codebook(d->successor))
    return EFAIL(e, "cannot read the LFM3 draft's codebooks");
  if (lfm3_draft_packed(d, pack_draft, e))
    return -1;
  uint32_t top = LFM3_DRAFT_SLOTS * LFM3_DRAFT_TOPK * 4u;
  if (!(d->ids = buffer(e, LFM3_DRAFT_BLOCK * 4u)) ||
      !(d->proj = buffer(e, LFM3_DRAFT_SLOTS * LFM3_DRAFT_RANK * 2u)) ||
      !(d->top_ids = buffer(e, top)) || !(d->top_logits = buffer(e, top)))
    return -1;
  uint64_t bytes = lfm3_draft_kv_bytes(d, e->g.capacity);
  for (uint32_t i = 0; i < LFM3_DRAFT_LAYERS; ++i)
    if (!(d->layer[i].kc = buffer(e, bytes)) || !(d->layer[i].vc = buffer(e, bytes)))
      return -1;
  e->g.draft = d;
  return 0;
}

static int alloc_state(lfm3_engine *e) {
  lfm3_graph *g = &e->g;
  const lfm3_config *c = &g->c;
  uint32_t cap = g->capacity, chunk = e->options.chunk;
  uint32_t rows = e->copier.gram || g->draft ? LFM3_VERIFY_ROWS : 1u;
  uint32_t blocks = (c->vocab + Q35_ARGMAX_SPAN - 1u) / Q35_ARGMAX_SPAN;
  if (!(g->io_ids = buffer(e, (uint64_t)chunk * 4u)) || !(g->dummy = buffer(e, 256)) ||
      !(g->logits = buffer(e, (uint64_t)rows * c->vocab * 2u)) ||
      !(g->pairs = buffer(e, (uint64_t)blocks * 8u)) || !(g->token = buffer(e, 64)) ||
      !(g->row_vals = buffer(e, rows * 64u * 4u)) || !(g->row_ids = buffer(e, rows * 64u * 4u)) ||
      !(g->row_tokens = buffer(e, rows * 4u)))
    return -1;
  q35_park_layout layout = {.visits = c->layers, .logits = g->logits, .token = g->token,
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
    layout.state[i] = (q35_park_state){.kind = c->kind[i] == LFM3_FULL ? 'A' : 'R',
                                       .a = s->a, .b = s->b,
                                       .a_bytes = bytes[0], .b_bytes = bytes[1]};
  }
  // The draft's K and V are position indexed too, so they are reused, parked
  // and suspended with the conversation as further full-attention layers.
  for (uint32_t i = 0; g->draft && i < LFM3_DRAFT_LAYERS; ++i)
    layout.state[layout.visits++] = (q35_park_state){.kind = 'A', .a = g->draft->layer[i].kc,
                                                     .b = g->draft->layer[i].vc};
  q35_park_init(&e->park, &layout, e->options.park_count, e->options.park_bytes);
  e->history = malloc((size_t)cap * sizeof *e->history);
  e->ops = calloc(LFM3_MAX_OPS, sizeof *e->ops);
  e->chunk_s = malloc(((size_t)cap + 1u) * sizeof *e->chunk_s);
  return e->history && e->ops && e->chunk_s ? 0 : EFAIL(e, "out of memory");
}

static int scratch_buffer(void *context, uint64_t bytes) {
  (void)context;
  return stage_buffer((size_t)bytes);
}

// Image rows of the embedded prompt (lfm3_graph.overlay).
static int overlay(lfm3_graph *g, uint32_t x, uint32_t start, uint32_t rows) {
  uint16_t *embeddings = stage_data(x);
  uint32_t *ids = stage_data(g->io_ids);
  if (!embeddings || !ids)
    return fail(g->error, sizeof g->error, "missing image buffers");
  qv_overlay(g->vision, start, rows, ids, embeddings, 1);
  return 0;
}

// ---- Running ----------------------------------------------------------------

static int build(lfm3_engine *e, uint32_t start, uint32_t rows, int logits, uint32_t *count) {
  return lfm3_graph_build(&e->g, start, rows, logits, e->ops, LFM3_MAX_OPS, count);
}

static int load_ids(lfm3_engine *e, const uint32_t *ids, uint32_t rows) {
  uint32_t *dev = stage_data(e->g.io_ids);
  if (!dev)
    return EFAIL(e, "unmapped token buffer");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  return 0;
}

static int run_rows(lfm3_engine *e, const uint32_t *ids, uint32_t rows, int logits) {
  uint32_t count;
  if (load_ids(e, ids, rows) || build(e, e->pos, rows, logits, &count) ||
      qd_graph_cache_run(&e->cache, e->ops, count, &e->gpu_seconds, e->g.error, sizeof e->g.error))
    return -1;
  e->pos += rows;
  return 0;
}

// The next single-row step, encoded while the current one runs.
typedef struct {
  int ready;
  uint32_t slot, pos, next_slot;
  qd_graph_variant *variant;
} pipeline;

static void pipe_discard(pipeline *p) {
  if (p->ready)
    stage_discard_slot(p->slot);
  p->ready = 0;
}

static int encode_row(lfm3_engine *e, uint32_t slot, uint32_t pos, qd_graph_variant **v) {
  uint32_t count;
  return build(e, pos, 1, 1, &count)
             ? -1
             : qd_graph_cache_encode_slot(&e->cache, slot, e->ops, count, v, e->g.error,
                                          sizeof e->g.error);
}

static int run_row(lfm3_engine *e, uint32_t id, int more, pipeline *p) {
  if (stage_profiling()) {
    pipe_discard(p);
    return run_rows(e, &id, 1, 1);
  }
  uint32_t slot = p->next_slot;
  qd_graph_variant *v = NULL;
  if (load_ids(e, &id, 1)) {
    pipe_discard(p);
    return -1;
  }
  if (p->ready && p->pos == e->pos) {
    slot = p->slot;
    v = p->variant;
    p->ready = 0;
  } else {
    pipe_discard(p);
    if (encode_row(e, slot, e->pos, &v))
      return -1;
  }
  if (stage_commit_slot(slot))
    return EFAIL(e, "cannot commit Metal slot %u", slot);
  qd_graph_cache_set_slot_in_flight(&e->cache, slot, v);
  if (more) {
    qd_graph_variant *next = NULL;
    int st = encode_row(e, slot ^ 1u, e->pos + 1u, &next);
    if (st < 0) {
      char ignored[8];
      qd_graph_cache_wait_slot(&e->cache, slot, &e->gpu_seconds, ignored, sizeof ignored);
      return -1;
    }
    if (!st)
      *p = (pipeline){.ready = 1, .slot = slot ^ 1u, .pos = e->pos + 1u, .variant = next};
  }
  if (qd_graph_cache_wait_slot(&e->cache, slot, &e->gpu_seconds, e->g.error, sizeof e->g.error)) {
    pipe_discard(p);
    return -1;
  }
  p->next_slot = slot ^ 1u;
  e->pos += 1u;
  return 0;
}

static int check_request(lfm3_engine *e, const uint32_t *ids, uint32_t count, uint32_t tokens) {
  if (e->failed)
    return EFAIL(e, "an earlier request failed");
  if (!qd_request_fits(e->options.capacity, count, tokens))
    return EFAIL(e, "request exceeds capacity %u", e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->g.c.vocab)
      return EFAIL(e, "token ID outside vocabulary");
  return 0;
}

// Prefill what the reused state does not cover. 1 when the request's progress
// callback cancels at a chunk boundary.
static int prefill(lfm3_engine *e, const qd_engine_request *q, qd_engine_result *r) {
  e->reusing = q->reuse;
  if (e->reusing) {
    if (q35_park_resume(&e->park, stage_data, q->ids, q->count, r))
      return EFAIL(e, "cannot allocate LFM3 prompt snapshot");
  } else {
    q35_park_clear_live(&e->park);
  }
  // Rings are written before they are read, so a cold start needs no reset.
  e->pos = r->reused;
  uint32_t turn = e->reusing && q->turn_mark > e->pos && q->turn_mark < q->count ? q->turn_mark : 0;
  r->chunk_seconds = e->chunk_s;
  while (e->pos < q->count) {
    uint32_t start = e->pos, end = q->count - start > e->options.chunk ? start + e->options.chunk
                                                                       : q->count;
    for (uint32_t s = 0; s < q->split_count; ++s)
      if (q->splits[s] > start && q->splits[s] < end)
        end = q->splits[s];
    if (turn > start && turn < end)
      end = turn;
    double t = now();
    if (run_rows(e, q->ids + start, end - start, end == q->count))
      return -1;
    e->chunk_s[r->chunks++] = now() - t;
    if (turn && end == turn)
      q35_park_save_turn(&e->park, stage_data, turn);
    if (end < q->count && q->prefill_progress && q->prefill_progress(q->context, end, q->count)) {
      q35_park_clear_live(&e->park);
      e->reusing = 0;
      return 1;
    }
  }
  if (e->reusing)
    q35_park_save_prompt(&e->park, stage_data, q->ids, q->count, r->reused);
  return 0;
}

// ---- Decoding ---------------------------------------------------------------

typedef struct {
  const qd_engine_request *q;
  qd_engine_result *r;
  uint32_t *out; // receives the emitted IDs when set
  uint32_t prompt, max_tokens;
  const uint32_t *stops;
  uint32_t stop_count;
  const qd_engine_sampling *sampling; // NULL: greedy
  int copies;
  double start, gpu_base;
} job;

// Suspend the turn after n emitted IDs, the last of them not yet consumed.
// 1 when suspended, 0 to go on, -1 on error.
static int pause_turn(lfm3_engine *e, const job *j, uint32_t n, double gpu_s) {
  const qd_engine_request *q = j->q;
  if (*q->turn_out || j->stop_count > QD_TURN_MAX_STOPS)
    return 0;
  size_t bytes = q35_park_turn_bytes(&e->park, e->pos);
  uint64_t total = sizeof(qd_turn_state) + ((uint64_t)j->prompt + n) * sizeof(uint32_t) + bytes;
  if (q->turn_max_bytes && total > q->turn_max_bytes)
    return 0;
  qd_turn_state *ts = qd_turn_state_new();
  uint8_t *device = malloc(bytes ? bytes : 1);
  if (!ts || !device ||
      qd_turn_state_set_ids(ts, e->history, j->prompt, e->history + j->prompt, n)) {
    free(device);
    qd_turn_state_free(ts);
    return EFAIL(e, "cannot save the turn");
  }
  q35_park_turn_transfer(&e->park, stage_data, device, e->pos, 0);
  ts->arch = QD_ARCH_LFM3;
  ts->capacity = e->options.capacity;
  ts->pos = e->pos;
  ts->pending_id = e->history[j->prompt + n - 1u];
  ts->max_tokens = j->max_tokens;
  ts->stop_count = j->stop_count;
  if (j->stop_count)
    memcpy(ts->stops, j->stops, j->stop_count * sizeof *j->stops);
  ts->has_sampling = j->sampling != NULL;
  if (j->sampling) {
    ts->sampling = *j->sampling;
    ts->sampler_rng = qs_rng(e->sampler);
  }
  ts->copy_misses = e->copier.misses;
  ts->copy_pause = e->copier.pause;
  ts->reuse = (uint32_t)q->reuse;
  memcpy(ts->stats_mtp, j->r->mtp, sizeof ts->stats_mtp);
  memcpy(ts->stats_copy, j->r->copy, sizeof ts->stats_copy);
  ts->first_id_s = j->r->first_id_s;
  ts->decode_gpu_s = gpu_s;
  ts->device_state = device;
  ts->device_bytes = bytes;
  q35_park_clear_live(&e->park);
  *q->turn_out = ts;
  return 1;
}

// The ID after the logits in `row`: a seeded draw, or the greedy ID, held to
// the request's constraint.
static int64_t pick(lfm3_engine *e, const job *j, int verified, uint32_t row) {
  uint32_t V = e->g.c.vocab;
  const uint16_t *logits = (const uint16_t *)stage_data(e->g.logits) + (size_t)row * V;
  int64_t id = j->sampling ? qs_draw(e->sampler, logits, NULL)
               : verified  ? ((const uint32_t *)stage_data(e->g.row_tokens))[row]
                           : *(const uint32_t *)stage_data(e->g.token);
  if (id < 0 || id >= V)
    return -1;
  uint32_t held = qs_hold(j->q->constraint, (uint32_t)id, logits, V,
                          j->sampling ? e->sampler : NULL);
  return held < V ? (int64_t)held : -1;
}

// Relative cost of a cycle verifying r rows: 1 + slope (r - 3). A 4-bit cycle
// takes 6.8 ms at two rows, 8.4 at eight and 10.8 at sixteen (docs/lfm3.md).
static const double k_row_slope = 0.05;

// Draft after the unconsumed ID `anchor` at e->pos. The proposals are the
// selector's greedy choices, so accepting one only when the target draws the
// same ID keeps the target's distribution, and the width may depend on their
// confidence. Returns how many are worth verifying, or -1.
#ifdef LFM3_CALIBRATE
static float calibration[LFM3_DRAFT_SLOTS];
static int calibrating; // check every proposal and print the outcome
#endif
static int propose(lfm3_engine *e, uint32_t anchor, uint32_t most, uint32_t *out) {
  const lfm3_draft *d = e->g.draft;
  uint32_t *ids = stage_data(d->ids), count, proposal[LFM3_DRAFT_SLOTS];
  float confidence[LFM3_DRAFT_SLOTS];
  uint32_t slots = most < LFM3_DRAFT_SLOTS ? most : LFM3_DRAFT_SLOTS;
  ids[0] = anchor;
  for (uint32_t i = 1; i < LFM3_DRAFT_BLOCK; ++i)
    ids[i] = d->mask;
  // Always the whole block, so its graph is saved once.
  if (lfm3_draft_graph(&e->g, e->pos, LFM3_DRAFT_SLOTS, e->ops, LFM3_MAX_OPS, &count) ||
      qd_graph_cache_run(&e->cache, e->ops, count, &e->gpu_seconds, e->g.error, sizeof e->g.error))
    return -1;
  qd_dflash_walk(d->vocab, codebook(d->predecessor), codebook(d->successor), slots, anchor,
                 stage_data(d->top_ids), stage_data(d->top_logits), LFM3_DRAFT_TOPK,
                 stage_data(d->proj), 1, 1.0f, NULL, proposal, NULL, confidence);
  uint32_t rows = qd_verify_width(confidence, 2, slots + 1u, 0, 0, 0.0, k_row_slope, 0.0);
#ifdef LFM3_CALIBRATE // tests/lfm3_step_bench.c
  memcpy(calibration, confidence, sizeof calibration);
  if (calibrating)
    rows = slots + 1u;
#endif
  memcpy(out, proposal, (rows - 1u) * sizeof *out);
  return (int)rows - 1;
}

// Decode from the logits the prefill left, or resume `ts`. Each step forwards
// the last ID, plus copied IDs when the copier proposes some or else the draft
// model's; a draft is accepted while it equals the ID drawn from the target's own logits.
static int decode(lfm3_engine *e, const job *j, const qd_turn_state *ts) {
  const qd_engine_request *q = j->q;
  qd_engine_result *r = j->r;
  uint32_t *h = e->history, V = e->g.c.vocab;
  uint32_t block[LFM3_VERIFY_ROWS], drafts = 0, row = 0, block_start = 0, n = 0;
  int verified = 0, copied = 0, pending = ts != NULL, status = -1;
  double first_at = now(), gpu0 = e->gpu_seconds;
  uint32_t id = 0;
  pipeline p = {0};
  if (ts)
    n = ts->generated, id = ts->pending_id;
  for (;;) {
    if (!pending) {
      int64_t choice = pick(e, j, verified, verified ? row : 0);
      if (choice < 0) {
        EFAIL(e, "no finite logits");
        goto done;
      }
      id = (uint32_t)choice;
      if (!n)
        r->first_id_s = (first_at = now()) - j->start;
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
      int accepted = verified && row < drafts && id == block[row + 1u];
      if (accepted)
        ++r->mtp[1], r->copy[2] += copied;
      if (stop || n >= j->max_tokens) {
        if (verified) {
          // As after a one-row step: the consumed rows, and the logits and
          // greedy ID of the last one in row 0.
          e->pos = block_start + row + 1u;
          uint16_t *all = stage_data(e->g.logits);
          memmove(all, all + (size_t)row * V, (size_t)V * sizeof *all);
          *(uint32_t *)stage_data(e->g.token) = ((uint32_t *)stage_data(e->g.row_tokens))[row];
        }
        break;
      }
      if (id >= V) {
        EFAIL(e, "replacement token outside vocabulary");
        goto done;
      }
      if (j->sampling)
        qs_record(e->sampler, id);
      if (e->reusing) // consumed by the accepted row or the next step
        q35_park_push_live(&e->park, id);
      h[j->prompt + n - 1u] = id;
      if (accepted) {
        ++row;
        continue;
      }
      if (verified) {
        e->pos = block_start + row + 1u;
#ifdef LFM3_CALIBRATE
        for (uint32_t i = 0; calibrating && i < drafts && i <= row; ++i)
          printf("%s%.4f", i ? " " : "block ", (double)calibration[i]);
        if (calibrating)
          printf(" : %u of %u\n", row, drafts);
#endif
        if (copied)
          qd_copy_observe(&e->copier, drafts, row);
      }
      if (q->preempt_check && q->turn_out && q->preempt_check(q->context, n)) {
        pipe_discard(&p);
        int st = pause_turn(e, j, n, j->gpu_base + e->gpu_seconds - gpu0);
        if (st < 0)
          goto done;
        if (st)
          break;
      }
    }
    pending = 0;
    block[0] = id;
    drafts = j->copies ? qd_copy_propose(&e->copier, h, j->prompt + n, j->max_tokens - n, block + 1)
                       : 0;
    uint32_t most = (e->options.chunk < LFM3_VERIFY_ROWS ? e->options.chunk : LFM3_VERIFY_ROWS) - 1u;
    if (drafts > most)
      drafts = most;
    copied = drafts != 0;
    if (most > e->max_drafts)
      most = e->max_drafts;
    // The last ID of a reply is never consumed, so it needs no row.
    if (most > j->max_tokens - n - 1u)
      most = j->max_tokens - n - 1u;
    if (!drafts && e->g.draft && most) {
      int proposed = propose(e, id, most, block + 1);
      if (proposed < 0)
        goto done;
      drafts = (uint32_t)proposed;
    }
    block_start = e->pos;
    row = 0;
    verified = drafts != 0;
    ++r->mtp[2];
    if (drafts) {
      pipe_discard(&p);
      r->copy[0] += copied, r->copy[1] += copied ? drafts : 0u;
      r->mtp[0] += drafts, ++r->mtp[3];
      if (run_rows(e, block, drafts + 1u, LFM3_VERIFY))
        goto done;
    } else if (run_row(e, id, !e->g.draft && n + 1u < j->max_tokens, &p)) {
      goto done;
    }
  }
  status = 0;
done:
  pipe_discard(&p);
  r->generated = n;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = j->gpu_base + e->gpu_seconds - gpu0;
  r->variants = qd_graph_cache_count(&e->cache);
  r->evictions = (uint32_t)e->cache.evictions;
  r->scratch_bytes = e->g.scratch.bytes;
  return status;
}

static void begin(lfm3_engine *e, qd_engine_result *r) {
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->reuse_source = QD_REUSE_NONE;
}

static int run_request(lfm3_engine *e, const qd_engine_request *q, uint32_t *out,
                       qd_engine_result *r) {
  if (check_request(e, q->ids, q->count, q->max_tokens))
    return -1;
  if (q->vision && (q->reuse || !e->g.c.image_token || q->vision->pad != e->g.c.image_token ||
                    !qv_valid(q->vision, q->ids, q->count, e->g.c.hidden)))
    return EFAIL(e, "invalid image input");
  job j = {.q = q, .r = r, .out = out, .prompt = q->count, .max_tokens = q->max_tokens,
           .stops = q->stops, .stop_count = q->stop_count, .copies = e->copier.gram != 0,
           .start = now()};
  if (q->sampling && q->sampling->temperature > 0.f)
    j.sampling = q->sampling;
  if (j.sampling && qs_begin(&e->sampler, e->g.c.vocab, j.sampling, q->ids, q->count))
    return EFAIL(e, "invalid sampling parameters or allocation failure");
  e->failed = 1;
  memcpy(e->history, q->ids, (size_t)q->count * sizeof *e->history);
  e->copier.misses = e->copier.pause = 0;
  e->g.vision = q->vision;
  int st = prefill(e, q, r);
  e->g.vision = NULL;
  if (st < 0 || (!st && decode(e, &j, NULL)))
    return -1;
  e->failed = 0;
  return 0;
}

static int lfm3_generate(qd_adapter *a, const uint32_t *ids, uint32_t count, uint32_t tokens,
                         uint32_t *out, qd_engine_result *r) {
  lfm3_engine *e = (lfm3_engine *)a;
  begin(e, r);
  qd_engine_request q = {.ids = ids, .count = count, .max_tokens = tokens};
  return run_request(e, &q, out, r);
}

static int lfm3_stream(qd_adapter *a, const qd_engine_request *q, qd_engine_result *r) {
  lfm3_engine *e = (lfm3_engine *)a;
  begin(e, r);
  if (q->turn_out)
    *q->turn_out = NULL;
  const qd_turn_state *ts = q->resume_turn;
  if (!ts)
    return run_request(e, q, NULL, r);
  if (e->failed || qd_turn_state_validate(ts, QD_ARCH_LFM3, e->options.capacity, e->g.c.vocab) ||
      ts->device_bytes != q35_park_turn_bytes(&e->park, ts->pos))
    return EFAIL(e, "invalid LFM3 turn state");
  job j = {.q = q, .r = r, .prompt = ts->prompt_count, .max_tokens = ts->max_tokens,
           .stops = ts->stops, .stop_count = ts->stop_count,
           .sampling = ts->has_sampling ? &ts->sampling : NULL, .copies = e->copier.gram != 0,
           .start = now(), .gpu_base = ts->decode_gpu_s};
  if (j.sampling && qs_restore(&e->sampler, e->g.c.vocab, j.sampling, ts->sampler_rng,
                               ts->ids, ts->prompt_count, ts->generated))
    return EFAIL(e, "cannot restore LFM3 sampler");
  e->failed = 1;
  e->reusing = 0;
  q35_park_clear_live(&e->park);
  q35_park_turn_transfer(&e->park, stage_data, ts->device_state, ts->pos, 1);
  e->pos = ts->pos;
  memcpy(e->history, ts->ids, ((size_t)ts->prompt_count + ts->generated) * sizeof *ts->ids);
  e->copier.misses = ts->copy_misses;
  e->copier.pause = ts->copy_pause;
  memcpy(r->mtp, ts->stats_mtp, sizeof r->mtp);
  memcpy(r->copy, ts->stats_copy, sizeof r->copy);
  r->first_id_s = ts->first_id_s;
  if (decode(e, &j, ts))
    return -1;
  e->failed = 0;
  return 0;
}

// ---- Lifecycle --------------------------------------------------------------

static void lfm3_close(qd_adapter *a) {
  lfm3_engine *e = (lfm3_engine *)a;
  if (!e)
    return;
  qs_close(e->sampler);
  qd_copy_free(&e->copier);
  q35_park_free(&e->park);
  if (e->opened)
    stage_close();
  qd_weights_free(e->weights);
  qd_weights_free(e->draft_weights);
  qd_checkpoint_close(e->draft_ck);
  qd_scratch_free(&e->g.scratch);
  qd_graph_cache_free(&e->cache);
  free(e->history);
  free(e->ops);
  free(e->chunk_s);
  free(e);
}

static int prewarm(lfm3_engine *e) {
  uint32_t n[4];
  const char *const *sets[4] = {lfm3_ops_kernels(&n[0]), q35_ops_kernels(&n[1]),
                                q35_prefill_kernels(&n[2]), lfm3_draft_kernels(&n[3])};
  double t = now();
  for (int i = 0; i < (e->g.draft ? 4 : 3); ++i)
    if (stage_compile_pipelines(sets[i], n[i]))
      return EFAIL(e, "cannot compile LFM3 pipelines");
  if (stage_warm_residency() < 0)
    return EFAIL(e, "cannot make the LFM3 weights resident");
  e->prewarm_s = now() - t;
  return 0;
}

static int open_engine(lfm3_engine *e, const char *directory, const char *metallib) {
  lfm3_graph *g = &e->g;
  const qd_engine_options *o = &e->options;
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
  if (st || (drafting && !(e->draft_ck = lfm3_draft_open(o->dflash_dir, &g->c, &e->draft, g->error,
                                                         sizeof g->error))))
    return -1;
  e->max_drafts = (o->dflash_max_rows ? o->dflash_max_rows : LFM3_VERIFY_ROWS) - 1u;
  uint32_t limit = g->c.max_positions < QD_POSITION_LIMIT ? g->c.max_positions : QD_POSITION_LIMIT;
  if (!e->options.capacity)
    e->options.capacity = limit < 32768u ? limit : 32768u;
  if (e->options.capacity > limit)
    return EFAIL(e, "capacity %u exceeds %u positions", e->options.capacity, limit);
  if (!e->options.chunk || e->options.chunk > QD_MAX_CHUNK)
    e->options.chunk = 2048;
  if (e->options.chunk > e->options.capacity)
    e->options.chunk = e->options.capacity;
  g->capacity = e->options.capacity;
  g->overlay = overlay;
  g->scratch.create = scratch_buffer;
  g->scratch.lowest_handle = 1;
  g->scratch.limit = o->scratch_limit ? o->scratch_limit : QD_ENGINE_SCRATCH_LIMIT;
  e->copier.gram = o->copy_gram;
  e->copier.limit = o->copy_limit ? o->copy_limit : QD_ENGINE_COPY_LIMIT;
  if (qd_graph_cache_init(&e->cache, o->variant_limit ? o->variant_limit : LFM3_VARIANTS))
    return EFAIL(e, "out of memory");
  if (lfm3_ops_register())
    return EFAIL(e, "cannot register LFM3 kernels");
  if (stage_open(metallib))
    return EFAIL(e, "%s", stage_open_error());
  e->opened = 1;
  double t = now();
  if (!(e->weights = qd_weights_bind(directory, QD_BACKBONE, g->error, sizeof g->error)) ||
      bind_roles(e, prefix) || (drafting && bind_draft(e)) || alloc_state(e))
    return -1;
  e->bind_s = now() - t;
  return lfm3_graph_prime(g, e->options.chunk, e->copier.gram || g->draft ? LFM3_VERIFY_ROWS : 0,
                          e->ops,
                          LFM3_MAX_OPS) ||
         (o->prewarm && prewarm(e));
}

static qd_adapter *lfm3_open(const char *directory, const char *metallib,
                             const qd_engine_options *options, char *error, size_t size) {
  lfm3_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, size, "out of memory");
    return NULL;
  }
  e->options = *options;
  if (open_engine(e, directory, metallib)) {
    fail(error, size, "%s", e->g.error);
    lfm3_close((qd_adapter *)e);
    return NULL;
  }
  return (qd_adapter *)e;
}

static uint32_t lfm3_capacity(const qd_adapter *a) {
  return ((const lfm3_engine *)a)->options.capacity;
}
static double lfm3_warm(qd_adapter *a) { return a ? stage_warm_residency() : -1.0; }
static const char *lfm3_error(const qd_adapter *a) { return ((const lfm3_engine *)a)->g.error; }
static const char *lfm3_draft_mode(const qd_adapter *a) {
  const lfm3_engine *e = (const lfm3_engine *)a;
  return e->g.draft ? "dflash2" : e->copier.gram ? "copy" : "plain";
}
static const uint16_t *lfm3_logits(const qd_adapter *a, uint32_t *count) {
  const lfm3_engine *e = (const lfm3_engine *)a;
  if (count)
    *count = e->g.c.vocab;
  return stage_data(e->g.logits);
}
static uint32_t lfm3_layers(const qd_adapter *a) { return ((const lfm3_engine *)a)->g.c.layers; }
static uint32_t lfm3_shed(qd_adapter *a, int level, uint64_t *freed) {
  return q35_park_shed(&((lfm3_engine *)a)->park, level, freed);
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
