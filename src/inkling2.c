// Inkling-2-Loop architecture adapter (Inkling2LoopForConditionalGeneration).
// Implements qd_inkling2_adapter_ops over the shared Metal 4 runtime
// (stage_device.m), hazard barrier planner (decode_graph.c), and safetensors
// loader (checkpoint.c / checkpoint_bind.c).
#include "inkling2.h"
#include "inkling2_config.h"
#include "inkling2_park.h"
#include "inkling2_vision_file.h"

#include "checkpoint.h"
#include "dspark.h"
#include "expert_layer.h"
#include "graph_cache.h"
#include "inkling2_graph.h"
#include "stage_device.h"
#include "target_sampling.h"
#include "logit_sampler.h"
#include "turn_state.h"
#include "verify_width.h"
#include "vision.h"
#include "weights_bind.h"

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  INK_VARIANTS = 256,
  INK_COPY_TABLE = 1 << 18,
  INK_COPY_MISSES = 2,
  INK_COPY_PAUSE = 8,
};

typedef ink_visit_state visit_state;

typedef struct {
  uint32_t gram, limit, count, cap, misses, pause;
  uint32_t *ids;
  int32_t *latest;
  uint32_t blocks, proposed, accepted;
} ink_copier;

typedef struct {
  qd_engine_options options;
  qd_weights *backbone;
  int opened, used, failed;
  double bind_s, prewarm_s;
  uint32_t prewarm_variants;

  // Architecture config from config.json (loaded by inkling2_config.c):
  ink_config cfg;
  // Widths, visit schedule, bound handles, I/O buffers, the request's
  // sampling, the scratch pool and the error: what the forward graph is built
  // from (src/inkling2_graph.h).
  ink_graph g;
  uint32_t pos;
  uint32_t tap_buf;  // every visit's last row (inkling2_set_taps)
  int fresh_logits;  // logits_buf holds the row behind the request's last ID

  // Graph ops & variant cache:
  qd_op *ops;
  qd_graph_cache cache;
  uint32_t variant_limit, overlapped;
  double gpu_seconds;

  // Optional reusable DSpark block-8 speculative drafter:
  qd_dspark *dspark;
  ink_drafter drafter; // its part of the forward graph (g.drafter)
  qd_dspark_lm dspark_lm;
  uint32_t ds_max_drafts;
  uint32_t ds_anchor_embed; // [H] BF16 anchor token embedding for DSpark
  uint32_t ds_anchor_raw;   // the same before the norm (GGUF)
  const qv_prompt *vision;  // the request's images, while its prompt is read
  uint64_t ds_local_bytes;

  // Copy drafts & sampling:
  ink_copier copy;
  uint8_t *seen;
  const uint8_t *prompt_seen;
  qd_candidate *cands;
  double *probs;

  // Prefix reuse & parking (inkling2_park.c):
  ink_park_store park;
  uint32_t *chunks;
  double *chunk_s;
} ink_engine;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + t.tv_nsec * 1e-9;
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

static uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

static inline double sample_u(uint64_t seed, uint32_t idx, uint32_t tag) {
  return (double)(mix64(seed ^ mix64(((uint64_t)idx << 3) | tag)) >> 11) *
         0x1.0p-53;
}

// ---- Weight lookup ---------------------------------------------------------

typedef struct {
  const char *name;
  uint32_t handle;
  uint64_t bytes;
} w_entry;

static int cmp_w(const void *a, const void *b) {
  return strcmp(((const w_entry *)a)->name, ((const w_entry *)b)->name);
}

static int find_w(const w_entry *tbl, uint32_t n, const char *name,
                  uint32_t *handle) {
  w_entry key = {.name = name};
  const w_entry *f = bsearch(&key, tbl, n, sizeof *tbl, cmp_w);
  if (!f)
    return -1;
  *handle = f->handle;
  return 0;
}

static int need_w(ink_engine *e, const w_entry *tbl, uint32_t n,
                  uint32_t *out, const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  if (find_w(tbl, n, name, out))
    return fail(e->g.error, sizeof e->g.error, "missing Inkling2 tensor %s", name);
  return 0;
}

// The projection's shape comes from ink_graph_configure.
static int need_q4(ink_engine *e, const w_entry *tbl, uint32_t n, ink_q4 *p,
                   const char *stem_fmt, ...) {
  char stem[224];
  va_list ap;
  va_start(ap, stem_fmt);
  vsnprintf(stem, sizeof stem, stem_fmt, ap);
  va_end(ap);
  if (p->type) { // ggml's blocks hold the scales
    int status = need_w(e, tbl, n, &p->w, "%s.weight", stem);
    p->s = p->b = p->w;
    return status;
  }
  return need_w(e, tbl, n, &p->w, "%s.weight", stem) ||
         need_w(e, tbl, n, &p->s, "%s.scales", stem) ||
         need_w(e, tbl, n, &p->b, "%s.biases", stem);
}

// ---- Scratch pool (src/scratch_pool.c) --------------------------------------

static int scratch_buffer(void *context, uint64_t bytes) {
  (void)context;
  return stage_buffer(bytes);
}


static uint32_t alloc_zero_buf(ink_engine *e, size_t bytes) {
  int h = stage_buffer(bytes);
  if (h < 0) {
    fail(e->g.error, sizeof e->g.error, "cannot allocate Metal state buffer (%zu B)", bytes);
    return 0;
  }
  return (uint32_t)h;
}

// ---- Graph op recording (src/inkling2_graph.c) ------------------------------

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define P(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(b, k, bufs, params, gx, gy, gz, w)                                \
  ink_emit((b), (k), bufs, (uint8_t)(sizeof(bufs) / sizeof(uint32_t)), params, \
           (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy), (gz), (w))

static inline uint32_t kv_row_bytes(const ink_engine *e) {
  return e->options.kv_cache_q4 ? ((e->g.head_dim >> 1) + (e->g.head_dim >> 3))
                                : (e->g.head_dim * 2u);
}

// The drafter's ops in a forward graph (ink_drafter).
static int drafter_capture(void *context, uint32_t x, uint32_t rows,
                           uint32_t tap, qd_op *ops, uint32_t *count,
                           uint32_t max) {
  return qd_dspark_emit_capture(context, x, rows, tap, ops, count, max);
}

static int drafter_commit(void *context, uint32_t start, uint32_t rows,
                          int skip_local, qd_op *ops, uint32_t *count,
                          uint32_t max) {
  return qd_dspark_emit_commit(context, start, rows, 0, skip_local, ops, count,
                               max);
}

static int build_restore(ink_engine *e, uint32_t keep, qd_op *ops,
                         uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  ink_builder b = {.g = &e->g, .ops = ops, .max = max_ops};
  uint32_t kv_c = e->g.n_kv * e->g.head_dim, H = e->g.hidden;
  for (uint32_t v = 0; v < e->g.num_visits && !b.failed; ++v) {
    const visit_state *st = &e->g.state[v];
    EMIT(&b, "ink_sconv_restore", B(st->snap_k, st->conv_k), P(kv_c, keep),
         (3u * kv_c + 255u) / 256u, 1, 1, 256);
    EMIT(&b, "ink_sconv_restore", B(st->snap_v, st->conv_v), P(kv_c, keep),
         (3u * kv_c + 255u) / 256u, 1, 1, 256);
    EMIT(&b, "ink_sconv_restore", B(st->snap_attn, st->conv_attn), P(H, keep),
         (3u * H + 255u) / 256u, 1, 1, 256);
    EMIT(&b, "ink_sconv_restore", B(st->snap_mlp, st->conv_mlp), P(H, keep),
         (3u * H + 255u) / 256u, 1, 1, 256);
  }
  if (b.failed)
    return -1;
  *out_count = b.count;
  return 0;
}

typedef struct {
  uint32_t restore_keep; // >0 if target conv state needs restore from snap[restore_keep - 1]
  uint32_t commit_pos;   // start position of accepted rows to commit into DSpark KV
  uint32_t commit_rows;  // number of accepted rows (keep + 1) to commit into DSpark KV
} ds_owed;

static int build_dspark_block(ink_engine *e, const ds_owed *owed,
                              uint32_t prefix_len, uint32_t draft_count,
                              const qd_dspark_sample *samp, qd_op *ops,
                              uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  ink_builder b = {.g = &e->g, .ops = ops, .max = max_ops};
  uint32_t kv_c = e->g.n_kv * e->g.head_dim, H = e->g.hidden;
  if (owed->restore_keep) {
    for (uint32_t v = 0; v < e->g.num_visits && !b.failed; ++v) {
      const visit_state *st = &e->g.state[v];
      EMIT(&b, "ink_sconv_restore", B(st->snap_k, st->conv_k),
           P(kv_c, owed->restore_keep), (3u * kv_c + 255u) / 256u, 1, 1, 256);
      EMIT(&b, "ink_sconv_restore", B(st->snap_v, st->conv_v),
           P(kv_c, owed->restore_keep), (3u * kv_c + 255u) / 256u, 1, 1, 256);
      EMIT(&b, "ink_sconv_restore", B(st->snap_attn, st->conv_attn),
           P(H, owed->restore_keep), (3u * H + 255u) / 256u, 1, 1, 256);
      EMIT(&b, "ink_sconv_restore", B(st->snap_mlp, st->conv_mlp),
           P(H, owed->restore_keep), (3u * H + 255u) / 256u, 1, 1, 256);
    }
  }
  if (!b.failed && owed->commit_rows) {
    if (qd_dspark_emit_commit(e->dspark, owed->commit_pos, owed->commit_rows, 0,
                              0, b.ops, &b.count, b.max)) {
      fail(e->g.error, sizeof e->g.error, "Inkling2 DSpark commit exceeded %u ops",
           b.max);
      b.failed = 1;
    }
  }
  if (!b.failed && draft_count) {
    // Embed anchor token draft_ids[0] with target embed_tokens + embed_norm.
    if (ink_emit_embed(&b, qd_dspark_draft_ids_buf(e->dspark), 1, e->ds_anchor_raw,
                       e->ds_anchor_embed))
      b.failed = 1;
    if (!b.failed &&
        qd_dspark_emit_draft(e->dspark, e->ds_anchor_embed, prefix_len,
                             draft_count, &e->dspark_lm, samp, b.ops, &b.count,
                             b.max)) {
      fail(e->g.error, sizeof e->g.error, "Inkling2 DSpark draft exceeded %u ops",
           b.max);
      b.failed = 1;
    }
  }
  if (b.failed)
    return -1;
  *out_count = b.count;
  return 0;
}

// ---- Variant cache & Metal submission (src/graph_cache.c) ------------------

static int submit_ops(ink_engine *e, const qd_op *ops, uint32_t count) {
  return qd_graph_cache_run(&e->cache, ops, count, &e->gpu_seconds, e->g.error,
                            sizeof e->g.error);
}

static int encode_slot_ops(ink_engine *e, uint32_t slot, const qd_op *ops,
                           uint32_t count, qd_graph_variant **out_var) {
  return qd_graph_cache_encode_slot(&e->cache, slot, ops, count, out_var,
                                    e->g.error, sizeof e->g.error);
}

static int wait_slot_ops(ink_engine *e, uint32_t slot) {
  return qd_graph_cache_wait_slot(&e->cache, slot, &e->gpu_seconds, e->g.error,
                                  sizeof e->g.error);
}

// ---- Copy drafts -----------------------------------------------------------

static uint32_t copy_slot(const ink_copier *c, uint32_t end) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = end + 1 - c->gram; i <= end; ++i)
    h = (h ^ c->ids[i]) * 1099511628211ull;
  return (uint32_t)(h ^ (h >> 32)) & (INK_COPY_TABLE - 1);
}

static void copy_add(ink_copier *c, uint32_t id) {
  if (!c->gram || c->count == c->cap)
    return;
  c->ids[c->count++] = id;
  if (c->count > c->gram) {
    uint32_t end = c->count - 2;
    c->latest[copy_slot(c, end)] = (int32_t)end;
  }
}

static uint32_t copy_propose(const ink_copier *c, uint32_t *out, uint32_t lim) {
  if (!c->gram || c->count <= c->gram || !lim)
    return 0;
  uint32_t end = c->count - 1;
  int32_t found = c->latest[copy_slot(c, end)];
  if (found < 0 || (uint32_t)found + 1 < c->gram)
    return 0;
  uint32_t j = (uint32_t)found;
  if (memcmp(c->ids + j + 1 - c->gram, c->ids + end + 1 - c->gram,
             c->gram * sizeof *c->ids))
    return 0;
  uint32_t n = 0;
  while (n < lim && j + 1 + n <= end)
    out[n] = c->ids[j + 1 + n], ++n;
  return n;
}

static int copy_init(ink_engine *e, uint32_t gram, uint32_t limit,
                     const uint32_t *ids, uint32_t count, uint32_t cap) {
  ink_copier *c = &e->copy;
  c->gram = 0;
  c->count = c->misses = c->pause = 0;
  c->blocks = c->proposed = c->accepted = 0;
  if (!gram)
    return 0;
  c->limit = limit ? limit : INK_COPY_LIMIT;
  if (c->limit > INK_COPY_LIMIT)
    c->limit = INK_COPY_LIMIT;
  if (cap > c->cap) {
    uint32_t *g = realloc(c->ids, (size_t)cap * sizeof *g);
    if (!g)
      return fail(e->g.error, sizeof e->g.error, "out of memory");
    c->ids = g;
    c->cap = cap;
  }
  if (!c->latest && !(c->latest = malloc(INK_COPY_TABLE * sizeof *c->latest)))
    return fail(e->g.error, sizeof e->g.error, "out of memory");
  memset(c->latest, 0xff, INK_COPY_TABLE * sizeof *c->latest);
  c->gram = gram;
  for (uint32_t i = 0; i < count; ++i)
    copy_add(c, ids[i]);
  return 0;
}

// ---- Exact Sampling --------------------------------------------------------

static void mark_seen(ink_engine *e, uint32_t id) {
  if (id >= e->g.unpadded_vocab)
    return;
  if (e->seen)
    e->seen[id >> 3] |= (uint8_t)(1u << (id & 7));
  uint32_t *g = stage_data(e->g.vocab_seen);
  if (g)
    g[id >> 5] |= 1u << (id & 31);
}

static void reset_seen(ink_engine *e, const uint32_t *ids, uint32_t count) {
  e->prompt_seen = qd_target_begin(e->seen, e->g.unpadded_vocab, &e->g.sample, ids, count);
  void *g = stage_data(e->g.vocab_seen);
  if (g)
    memset(g, 0, ((size_t)e->g.unpadded_vocab / 32 + 1) * 4);
}

static qd_target_row target_row(ink_engine *e, const uint16_t *logits) {
  return (qd_target_row){.sample = &e->g.sample, .vocab = e->g.unpadded_vocab,
                         .logits = logits, .seen = e->seen, .prompt = e->prompt_seen,
                         .c = e->cands, .probs = e->probs};
}

static uint32_t draw_from_logits(ink_engine *e, const uint16_t *logits,
                                 uint32_t index) {
  return qd_target_pick(target_row(e, logits), NULL, sample_u(e->g.sample.seed, index, 0), 0);
}

// What qs_hold does, for output index, in this engine's own way to draw.
static uint32_t hold(ink_engine *e, const qd_constraint *c, uint32_t id,
                     qd_target_row row, uint32_t index) {
  uint32_t v = e->g.unpadded_vocab;
  if (!c || !e->g.sampling)
    return qs_hold(c, id, row.logits, v, NULL);
  return qd_target_hold(row, c, id, sample_u(e->g.sample.seed, index, 4));
}

static uint32_t hold_id(ink_engine *e, const qd_constraint *c, uint32_t id,
                        const uint16_t *logits, uint32_t index) {
  return hold(e, c, id, target_row(e, logits), index);
}

// ---- State reset, snapshots & parking (delegated to inkling2_park.c) -------

static uint64_t ds_hook_global_bytes(void *ctx, uint32_t len) {
  return qd_dspark_global_bytes((qd_dspark *)ctx, len);
}
static void ds_hook_copy_local(void *ctx, uint8_t *buf, int save) {
  qd_dspark_copy_local((qd_dspark *)ctx, buf, save);
}
static void ds_hook_copy_global(void *ctx, uint8_t *buf, uint32_t len, int save) {
  qd_dspark_copy_global((qd_dspark *)ctx, buf, len, save);
}
static void ds_hook_reset(void *ctx) { qd_dspark_reset((qd_dspark *)ctx); }

static ink_dspark_hooks dspark_hooks(const ink_engine *e) {
  return (ink_dspark_hooks){
      .ctx = e->dspark,
      .local_bytes = e->ds_local_bytes,
      .global_bytes = ds_hook_global_bytes,
      .copy_local = ds_hook_copy_local,
      .copy_global = ds_hook_copy_global,
      .reset = ds_hook_reset,
  };
}

static void reset_conv_state(ink_engine *e) {
  ink_dspark_hooks ds = dspark_hooks(e);
  ink_park_reset_conv(&e->park, e->g.state, stage_data, e->dspark ? &ds : NULL);
  e->pos = 0;
}

// ---- Forward runners (prefill + decode/verify loop) ------------------------

// The rows of this chunk that images fill, and their features.
static int place_images(ink_engine *e, uint32_t rows) {
  const qv_prompt *v = e->vision;
  size_t width = (size_t)e->g.hidden * 2u;
  e->g.image_runs = 0;
  if (!v)
    return 0;
  if (!e->g.image_rows &&
      !(e->g.image_rows = alloc_zero_buf(e, (size_t)e->options.chunk * width)))
    return -1;
  uint8_t *dst = stage_data(e->g.image_rows);
  if (!dst)
    return fail(e->g.error, sizeof e->g.error, "unmapped image rows");
  for (uint32_t i = 0; i < v->count; ++i) {
    const qv_image *im = v->images + i;
    uint32_t end = im->start + im->height * im->width;
    uint32_t from = im->start > e->pos ? im->start : e->pos;
    uint32_t to = end < e->pos + rows ? end : e->pos + rows;
    if (from >= to)
      continue;
    memcpy(dst + (from - e->pos) * width,
           (const uint8_t *)im->features + (from - im->start) * width, (to - from) * width);
    e->g.image_run[e->g.image_runs].first = from - e->pos;
    e->g.image_run[e->g.image_runs++].rows = to - from;
  }
  return 0;
}

static int run_prefill_chunk(ink_engine *e, const uint32_t *ids, uint32_t rows,
                             int want_logits, uint32_t remaining_after,
                             uint32_t *first_out) {
  uint32_t *dev_ids = stage_data(e->g.io_ids);
  if (!dev_ids)
    return fail(e->g.error, sizeof e->g.error, "unmapped io.ids");
  memcpy(dev_ids, ids, (size_t)rows * sizeof(uint32_t));
  int ds_flags = 0;
  if (e->dspark) {
    int skip_local = remaining_after >= qd_dspark_window(e->dspark);
    ds_flags = 1 | 2 | (skip_local ? 4 : 0);
  }
  uint32_t op_count = 0;
  int status = place_images(e, rows) ||
               ink_graph_forward(&e->g, e->pos, rows, want_logits ? 1 : 0, 0, ds_flags, e->ops,
                                 INK_MAX_OPS, &op_count);
  e->g.image_runs = 0; // for this chunk only
  if (status || submit_ops(e, e->ops, op_count))
    return -1;
  e->pos += rows;
  e->fresh_logits = want_logits;
  if (want_logits && first_out) {
    uint32_t tok = *(const uint32_t *)stage_data(e->g.vocab_token);
    if (tok >= e->g.unpadded_vocab)
      return fail(e->g.error, sizeof e->g.error, "nonfinite vocabulary logits");
    *first_out = tok;
  }
  return 0;
}

static int run_verify_rows(ink_engine *e, const uint32_t *inputs, uint32_t rows,
                           uint32_t *next_out, int capture_snap, int ds_cap) {
  uint32_t *dev_ids = stage_data(e->g.io_ids);
  if (!dev_ids)
    return fail(e->g.error, sizeof e->g.error, "unmapped io.ids");
  memcpy(dev_ids, inputs, (size_t)rows * sizeof(uint32_t));
  uint32_t op_count = 0;
  if (ink_graph_forward(&e->g, e->pos, rows, 2, capture_snap, ds_cap ? 1 : 0, e->ops,
                    INK_MAX_OPS, &op_count) ||
      submit_ops(e, e->ops, op_count))
    return -1;
  e->pos += rows;
  e->fresh_logits = 1;
  const uint32_t *meta = stage_data(e->g.topk_meta);
  if (!meta)
    return fail(e->g.error, sizeof e->g.error, "unmapped topk_meta");
  for (uint32_t r = 0; r < rows; ++r) {
    next_out[r] = meta[r];
    if (next_out[r] >= e->g.unpadded_vocab)
      return fail(e->g.error, sizeof e->g.error, "nonfinite vocabulary logits");
  }
  return 0;
}

static int run_restore(ink_engine *e, uint32_t block_start, uint32_t keep) {
  uint32_t op_count = 0;
  if (build_restore(e, keep, e->ops, INK_MAX_OPS, &op_count) ||
      submit_ops(e, e->ops, op_count))
    return -1;
  e->pos = block_start + keep;
  return 0;
}

static int is_stop(const uint32_t *stops, uint32_t count, uint32_t id) {
  for (uint32_t i = 0; i < count; ++i)
    if (stops[i] == id)
      return 1;
  return 0;
}

// Verify sampled rows [0..count] using exact Leviathan/Chen rejection sampling
// against DSpark's q distribution (when use_q is true and r < count), and direct
// target distribution draws for bonus or copied rows.
static int sample_verify_rows(ink_engine *e, const qd_constraint *constraint,
                              uint32_t count, int use_q,
                              const uint32_t *guesses, uint32_t *verified,
                              uint32_t n_cursor, const uint32_t *stops,
                              uint32_t stop_count) {
  uint32_t intra[INK_COPY_LIMIT], intra_n = 0;
  const uint32_t *qids_all =
      use_q ? (const uint32_t *)stage_data(qd_dspark_q_ids_buf(e->dspark)) : NULL;
  const float *qprobs_all =
      use_q ? (const float *)stage_data(qd_dspark_q_probs_buf(e->dspark)) : NULL;

  const float *values = stage_data(e->g.topk_vals);
  const uint32_t *ids = stage_data(e->g.topk_ids);
  const uint16_t *logits = stage_data(e->g.logits_buf);
  if (!values || !ids || !logits || (use_q && (!qids_all || !qprobs_all)))
    return fail(e->g.error, sizeof e->g.error, "unmapped sampling results");
  uint32_t v = e->g.unpadded_vocab;
  for (uint32_t r = 0; r <= count; ++r) {
    qd_target_row row = target_row(e, logits + (size_t)r * v);
    row.intra = intra;
    row.intra_n = intra_n;
    row.values = values + r * 64;
    row.ids = ids + r * 64;
    int propose = r < count && use_q;
    qd_proposal q = {0};
    if (propose) {
      q.id = guesses[r];
      q.ids = qids_all + (size_t)r * QD_DSPARK_TOPK;
      q.probs = qprobs_all + (size_t)r * QD_DSPARK_TOPK;
      while (q.n < QD_DSPARK_TOPK && q.ids[q.n] < v)
        ++q.n;
    }
    uint32_t x = qd_target_pick(row, propose ? &q : NULL,
                                sample_u(e->g.sample.seed, n_cursor + r, propose ? 2 : 0),
                                sample_u(e->g.sample.seed, n_cursor + r, 1));
    x = hold(e, constraint, x, row, n_cursor + r);
    if (x >= v)
      return fail(e->g.error, sizeof e->g.error, "invalid sampling distribution");
    verified[r] = x;
    if (r == count || x != guesses[r] || is_stop(stops, stop_count, x))
      break;
    if (qd_target_new(row, x))
      intra[intra_n++] = x;
  }
  return 0;
}

// Holds the greedy IDs of a verified block, up to the one that ends it.
static int hold_verify_rows(ink_engine *e, const qd_constraint *c, uint32_t count,
                            const uint32_t *guesses, uint32_t *verified,
                            uint32_t n_cursor, const uint32_t *stops,
                            uint32_t stop_count) {
  const uint16_t *logits = stage_data(e->g.logits_buf);
  uint32_t v = e->g.unpadded_vocab;
  if (!logits)
    return fail(e->g.error, sizeof e->g.error, "unmapped vocabulary logits");
  for (uint32_t r = 0; r <= count; ++r) {
    verified[r] = hold_id(e, c, verified[r], logits + (size_t)r * v, n_cursor + r);
    if (verified[r] >= v)
      return fail(e->g.error, sizeof e->g.error, "no ID may come next");
    if (r == count || verified[r] != guesses[r] || is_stop(stops, stop_count, verified[r]))
      break;
  }
  return 0;
}

static int pause_ink_turn(ink_engine *e, const qd_engine_request *q,
                          const ink_dspark_hooks *dsp,
                          const uint32_t *prompt_ids, uint32_t prompt_count,
                          const uint32_t *gen_ids, uint32_t gen_count,
                          uint32_t max_tokens, const uint32_t *stops,
                          uint32_t stop_count, uint32_t last_ds_rows,
                          const qd_dspark_feedback *window,
                          const uint32_t mtp_stats[4], double first_id_s,
                          double decode_gpu_s) {
  if (!q || !q->preempt_check || !q->turn_out || *q->turn_out ||
      stop_count > QD_TURN_MAX_STOPS)
    return 0;
  uint64_t dev_bytes = ink_park_turn_bytes(&e->park, dsp, e->pos);
  uint64_t est = (uint64_t)sizeof(qd_turn_state) +
                 ((uint64_t)prompt_count + gen_count) * sizeof(uint32_t) +
                 dev_bytes;
  if (dev_bytes > SIZE_MAX || (q->turn_max_bytes && est > q->turn_max_bytes))
    return 0;
  qd_turn_state *ts = qd_turn_state_new();
  if (!ts)
    return -1;
  uint8_t *dev = dev_bytes ? malloc((size_t)dev_bytes) : NULL;
  if ((dev_bytes && !dev) ||
      qd_turn_state_set_ids(ts, prompt_ids, prompt_count, gen_ids, gen_count)) {
    free(dev);
    qd_turn_state_free(ts);
    return -1;
  }
  if (dev_bytes)
    ink_park_turn_transfer(&e->park, e->g.state, stage_data, dsp, dev, e->pos,
                           1);
  ts->arch = QD_ARCH_INKLING2;
  ts->capacity = e->options.capacity;
  ts->pos = e->pos;
  ts->pending_id = gen_ids[gen_count - 1u];
  ts->max_tokens = max_tokens;
  ts->stop_count = stop_count;
  if (stop_count)
    memcpy(ts->stops, stops, (size_t)stop_count * sizeof *stops);
  ts->has_sampling = e->g.sampling;
  if (e->g.sampling)
    ts->sampling = e->g.sample;
  ts->sample_cursor = gen_count;
  ts->copy_misses = e->copy.misses;
  ts->copy_pause = e->copy.pause;
  ts->draft_last_rows = last_ds_rows;
  ts->draft_feedback[0] = window->blocks;
  ts->draft_feedback[1] = window->offered;
  ts->draft_feedback[2] = window->hits;
  ts->draft_feedback[3] = window->resume;
  ts->reuse = (uint32_t)q->reuse;
  memcpy(ts->stats_mtp, mtp_stats, sizeof ts->stats_mtp);
  ts->stats_copy[0] = e->copy.blocks;
  ts->stats_copy[1] = e->copy.proposed;
  ts->stats_copy[2] = e->copy.accepted;
  ts->first_id_s = first_id_s;
  ts->decode_gpu_s = decode_gpu_s;
  ts->device_state = dev;
  ts->device_bytes = (size_t)dev_bytes;
  for (uint32_t i = 0; ts->reuse && i < INK_SNAPSHOTS; ++i) {
    ink_snapshot *s = &e->park.snaps[i];
    if (!s->valid || s->len != prompt_count ||
        memcmp(s->ids, ts->ids, (size_t)prompt_count * sizeof *s->ids))
      continue;
    uint64_t bytes = e->park.conv_bytes + e->park.sliding_bytes +
                     (uint64_t)prompt_count * sizeof *s->ids +
                     (uint64_t)e->g.unpadded_vocab * sizeof *s->logits +
                     (s->dspark_local && dsp ? dsp->local_bytes : 0);
    qd_turn_move_prompt(ts, q->turn_max_bytes, s, sizeof *s, bytes, ink_park_release_snapshot);
    break;
  }
  ink_park_forget(&e->park);
  *q->turn_out = ts;
  return 1;
}

static int decode_loop(ink_engine *e, const qd_engine_request *req,
                       const qd_turn_state *resume,
                       const ink_dspark_hooks *dsp,
                       const uint32_t *prompt_ids, uint32_t prompt_count,
                       uint32_t first, uint32_t max_tokens, uint32_t *out,
                       int (*emit)(void *, uint32_t *, uint32_t), void *ctx,
                       const uint32_t *stops, uint32_t stop_count,
                       double first_id_s, double gpu_base, double gpu0,
                       uint32_t *out_n, uint32_t mtp_stats[4], int *paused) {
  uint32_t n = 0, proposed = 0, accepted = 0, calls = 0, blocks = 0;
  int stopped = 0;
  if (paused)
    *paused = 0;
  ink_copier *c = &e->copy;
  int use_dspark = e->dspark != NULL && e->options.batch_verify;
  // Back off proposals only. Committing target rows keeps resumed drafting
  // and parked state exact. Explicit depths and sampling are unaffected.
  int adaptive = use_dspark && !e->options.depth && !e->g.sampling;
  qd_dspark_feedback window = {0};
  ds_owed owed = {0};
  uint32_t last_ds_rows = e->ds_max_drafts + 1u;

  if (resume) {
    n = resume->generated;
    memcpy(out, resume->ids + resume->prompt_count, (size_t)n * sizeof *out);
    proposed = resume->stats_mtp[0];
    accepted = resume->stats_mtp[1];
    calls = resume->stats_mtp[2];
    blocks = resume->stats_mtp[3];
    last_ds_rows = resume->draft_last_rows;
    window.blocks = resume->draft_feedback[0];
    window.offered = resume->draft_feedback[1];
    window.hits = resume->draft_feedback[2];
    window.resume = resume->draft_feedback[3];
  } else if (max_tokens) {
    out[n++] = first;
    if (emit && emit(ctx, &out[0], 1))
      stopped = 1;
    if (is_stop(stops, stop_count, out[0]))
      stopped = 1;
    if (e->g.sampling)
      mark_seen(e, out[0]);
    copy_add(c, out[0]);
  }

  while (!stopped && n < max_tokens) {
    uint32_t remaining = max_tokens - n;
    uint32_t pending = out[n - 1];
    uint32_t guesses[INK_COPY_LIMIT];
    uint32_t copied = 0;
    if (c->gram && e->options.batch_verify && remaining > 1) {
      if (c->pause) {
        --c->pause;
      } else {
        uint32_t room = remaining - 1 < c->limit ? remaining - 1 : c->limit;
        copied = copy_propose(c, guesses, room);
        if (copied < 2 && copied < room)
          copied = 0;
      }
    }

    uint32_t count = copied;
    int slot1_encoded = 0;

    if (use_dspark) {
      uint32_t max_drafts =
          (!copied && remaining > 1 && n >= window.resume)
              ? (remaining - 1 < e->ds_max_drafts ? remaining - 1
                                                  : e->ds_max_drafts)
              : 0u;
      qd_dspark_sample ds_samp;
      const qd_dspark_sample *samp_ptr = NULL;
      if (max_drafts) {
        uint32_t *d_ids = stage_data(qd_dspark_draft_ids_buf(e->dspark));
        if (!d_ids)
          return fail(e->g.error, sizeof e->g.error, "unmapped DSpark draft_ids");
        d_ids[0] = pending;
        if (e->g.sampling) {
          ds_samp.temperature = e->g.sample.temperature;
          ds_samp.top_p = e->g.sample.top_p;
          ds_samp.min_p = e->g.sample.min_p;
          ds_samp.top_k = e->g.sample.top_k;
          for (uint32_t s = 0; s < max_drafts; ++s) {
            // Width hysteresis carries information about unused proposals.
            // Give each block a disjoint range even after early rejection.
            float u = (float)sample_u(e->g.sample.seed, n * QD_DSPARK_MAX_BLOCK + s, 3);
            if (u >= 1.0f)
              u = 0x1.fffffep-1f;
            ds_samp.uniforms[s] = u;
          }
          samp_ptr = &ds_samp;
        }
      }

      uint32_t ds_ops = 0;
      if (owed.restore_keep || owed.commit_rows || max_drafts) {
        if (build_dspark_block(e, &owed, e->pos, max_drafts, samp_ptr, e->ops,
                               INK_MAX_OPS, &ds_ops))
          return -1;
        int can_overlap = e->options.overlap && !stage_profiling();
        uint32_t pre_rows =
            copied ? (copied + 1u)
                   : (max_drafts
                          ? (max_drafts + 1u < last_ds_rows ? max_drafts + 1u
                                                            : last_ds_rows)
                          : 1u);
        if (can_overlap) {
          qd_graph_variant *v0 = NULL;
          if (encode_slot_ops(e, 0, e->ops, ds_ops, &v0) ||
              stage_commit_slot(0))
            return fail(e->g.error, sizeof e->g.error, "cannot submit DSpark slot 0");
          qd_graph_cache_set_in_flight(&e->cache, v0);
          // Overlap: pre-encode target verify graph into slot 1 while GPU runs slot 0!
          uint32_t v_ops = 0;
          if (!ink_graph_forward(&e->g, e->pos, pre_rows, 2, pre_rows > 1, 1, e->ops,
                             INK_MAX_OPS, &v_ops)) {
            int enc = encode_slot_ops(e, 1, e->ops, v_ops, NULL);
            if (enc < 0) {
              wait_slot_ops(e, 0);
              return -1;
            }
            slot1_encoded = (enc == 0);
          }
          if (wait_slot_ops(e, 0)) {
            if (slot1_encoded)
              stage_discard_slot(1);
            return -1;
          }
        } else {
          if (submit_ops(e, e->ops, ds_ops))
            return -1;
        }
        memset(&owed, 0, sizeof owed);

        if (max_drafts) {
          const uint32_t *d_ids = stage_data(qd_dspark_draft_ids_buf(e->dspark));
          const float *sconf = stage_data(qd_dspark_slot_conf_buf(e->dspark));
          if (!d_ids || !sconf) {
            if (slot1_encoded)
              stage_discard_slot(1);
            return fail(e->g.error, sizeof e->g.error, "unmapped DSpark output");
          }
          for (uint32_t i = 0; i < max_drafts; ++i) {
            if (d_ids[1u + i] >= e->g.unpadded_vocab) {
              if (slot1_encoded)
                stage_discard_slot(1);
              return fail(e->g.error, sizeof e->g.error,
                          "nonfinite DSpark draft logits");
            }
            guesses[i] = d_ids[1u + i];
          }
          if (!e->options.depth && max_drafts >= 2u) {
            uint32_t opt_rows = qd_dspark_choose_rows(sconf, max_drafts + 1u,
                                                      pre_rows, e->g.sampling);
            last_ds_rows = opt_rows;
            count = opt_rows - 1u;
          } else {
            count = max_drafts;
          }
          if (slot1_encoded && count + 1u != pre_rows) {
            stage_discard_slot(1);
            slot1_encoded = 0;
          }
        }
      }
    }

    uint32_t rows = count + 1u;
    uint32_t inputs[INK_COPY_LIMIT + 1] = {pending};
    if (count)
      memcpy(inputs + 1, guesses, count * sizeof(uint32_t));
    uint32_t verified[INK_COPY_LIMIT + 1];
    uint32_t block_start = e->pos;

    if (slot1_encoded) {
      uint32_t *dev_ids = stage_data(e->g.io_ids);
      if (!dev_ids) {
        stage_discard_slot(1);
        return fail(e->g.error, sizeof e->g.error, "unmapped io.ids");
      }
      memcpy(dev_ids, inputs, (size_t)rows * sizeof(uint32_t));
      if (stage_commit_slot(1) || wait_slot_ops(e, 1))
        return -1;
      ++e->overlapped;
      e->pos += rows;
      const uint32_t *meta = stage_data(e->g.topk_meta);
      if (!meta)
        return fail(e->g.error, sizeof e->g.error, "unmapped topk_meta");
      for (uint32_t r = 0; r < rows; ++r) {
        verified[r] = meta[r];
        if (verified[r] >= e->g.unpadded_vocab)
          return fail(e->g.error, sizeof e->g.error, "nonfinite vocabulary logits");
      }
    } else {
      if (run_verify_rows(e, inputs, rows, verified, count > 0, use_dspark))
        return -1;
    }
    ++calls;
    ++blocks;

    const qd_constraint *constraint = req ? req->constraint : NULL;
    if (e->g.sampling) {
      int use_q = use_dspark && !copied && count > 0;
      if (sample_verify_rows(e, constraint, count, use_q, guesses, verified, n, stops,
                             stop_count))
        return -1;
    } else if (constraint && hold_verify_rows(e, constraint, count, guesses, verified, n,
                                              stops, stop_count)) {
      return -1;
    }

    uint32_t keep = 0;
    while (keep < count && verified[keep] == guesses[keep] &&
           !is_stop(stops, stop_count, guesses[keep]))
      ++keep;

    if (use_dspark) {
      e->pos = block_start + keep + 1u;
      if (keep < count)
        owed.restore_keep = keep + 1u;
      owed.commit_pos = block_start;
      owed.commit_rows = keep + 1u;
    } else if (keep < count && run_restore(e, block_start, keep + 1u)) {
      return -1;
    }

    if (adaptive && !copied && count && remaining > e->ds_max_drafts)
      qd_dspark_observe(&window, count, keep, n + keep + 1u);
    uint32_t emitted = keep + 1u;
    for (uint32_t i = 0; i < keep; ++i)
      out[n++] = guesses[i];
    out[n++] = verified[keep];

    proposed += count;
    accepted += keep;
    if (copied) {
      ++c->blocks;
      c->proposed += copied;
      c->accepted += keep;
      c->misses = keep ? 0 : c->misses + 1;
      if (c->misses >= INK_COPY_MISSES)
        c->misses = 0, c->pause = INK_COPY_PAUSE;
    }

    uint32_t *base = out + n - emitted;
    if (emit && emit(ctx, base, emitted))
      stopped = 1;
    for (uint32_t i = 0; i < emitted; ++i) {
      if (is_stop(stops, stop_count, base[i]))
        stopped = 1;
      if (e->g.sampling)
        mark_seen(e, base[i]);
      copy_add(c, base[i]);
    }
    if (!stopped && n < max_tokens && req && req->preempt_check && !req->vision &&
        req->turn_out && req->preempt_check(req->context, n)) {
      uint64_t dev_bytes = ink_park_turn_bytes(&e->park, dsp, e->pos);
      uint64_t est = (uint64_t)sizeof(qd_turn_state) +
                     ((uint64_t)prompt_count + n) * sizeof(uint32_t) +
                     dev_bytes;
      if (!req->turn_max_bytes || est <= req->turn_max_bytes) {
        if (use_dspark && (owed.restore_keep || owed.commit_rows)) {
          uint32_t ds_ops = 0;
          if (build_dspark_block(e, &owed, e->pos, 0, NULL, e->ops, INK_MAX_OPS,
                                 &ds_ops) ||
              submit_ops(e, e->ops, ds_ops))
            return -1;
          memset(&owed, 0, sizeof owed);
        }
        uint32_t stats[4] = {proposed, accepted, calls, blocks};
        int ps = pause_ink_turn(e, req, dsp, prompt_ids, prompt_count, out, n,
                                max_tokens, stops, stop_count, last_ds_rows,
                                &window, stats, first_id_s,
                                gpu_base + (e->gpu_seconds - gpu0));
        if (ps < 0)
          return -1;
        if (ps > 0) {
          if (paused)
            *paused = 1;
          break;
        }
      }
    }
  }

  // Flush any deferred rollback & DSpark context commit so resident state
  // (for prefix reuse, snapshots, and parking) stays 100% synced at e->pos!
  if ((!paused || !*paused) && use_dspark &&
      (owed.restore_keep || owed.commit_rows)) {
    uint32_t ds_ops = 0;
    if (build_dspark_block(e, &owed, e->pos, 0, NULL, e->ops, INK_MAX_OPS,
                           &ds_ops) ||
        submit_ops(e, e->ops, ds_ops))
      return -1;
  }

  *out_n = n;
  mtp_stats[0] = proposed;
  mtp_stats[1] = accepted;
  mtp_stats[2] = calls;
  mtp_stats[3] = blocks;
  return 0;
}

// ---- Adapter lifecycle: open / close / generate / stream -------------------

static int load_config(ink_engine *e, const char *directory) {
  if (ink_config_load(&e->cfg, directory, e->options.chunk, e->g.error,
                      sizeof e->g.error))
    return -1;
  ink_graph_configure(&e->g, &e->cfg);
  qd_checkpoint *ck = qd_checkpoint_open(directory, e->g.error, sizeof e->g.error);
  int status = ck ? ink_graph_formats(&e->g, ck) : -1;
  qd_checkpoint_close(ck);
  if (!status && e->g.embed.type && qd_expert_register())
    return fail(e->g.error, sizeof e->g.error, "cannot register the kernels of a GGUF model");
  return status;
}

static int bind_weights(ink_engine *e) {
  uint32_t n = qd_weights_count(e->backbone);
  w_entry *tbl = malloc((size_t)n * sizeof *tbl);
  if (!tbl)
    return fail(e->g.error, sizeof e->g.error, "out of memory");
  for (uint32_t i = 0; i < n; ++i) {
    const qd_bound_tensor *t = qd_weights_tensor(e->backbone, i);
    tbl[i] = (w_entry){t->name, t->handle, t->bytes};
  }
  qsort(tbl, n, sizeof *tbl, cmp_w);

  int err = 0;
  err |= need_q4(e, tbl, n, &e->g.embed, "language_model.model.embed_tokens");
  err |= need_q4(e, tbl, n, &e->g.lm_head, "language_model.lm_head");
  err |= need_w(e, tbl, n, &e->g.embed_norm, "language_model.model.embed_norm.weight");
  err |= need_w(e, tbl, n, &e->g.final_query, "language_model.model.final_input.query");
  err |= need_w(e, tbl, n, &e->g.final_norm, "language_model.model.norm.weight");
  e->g.layer_queries = e->g.embed.type != 0;
  if (e->g.num_passes > 1 && !e->g.layer_queries)
    err |= need_w(e, tbl, n, &e->g.message_queries,
                  "language_model.model.message_queries");

  for (uint32_t i = 0; i < e->g.layers && !err; ++i) {
    ink_layer *l = &e->g.layer[i];
    if (i > 0)
      err |= need_w(e, tbl, n, &l->attn_query,
                    "language_model.model.layers.%u.attention_input.query", i);
    err |= need_w(e, tbl, n, &l->mlp_query,
                  "language_model.model.layers.%u.mlp_input.query", i);
    if (l->is_sliding) {
      err |= need_w(e, tbl, n, &l->input_norm,
                    "language_model.model.layers.%u.input_layernorm.weight", i);
    } else {
      err |= need_w(e, tbl, n, &l->q_norm,
                    "language_model.model.layers.%u.q_input_layernorm.weight", i);
      err |= need_w(e, tbl, n, &l->k_norm,
                    "language_model.model.layers.%u.k_input_layernorm.weight", i);
      err |= need_w(e, tbl, n, &l->v_norm,
                    "language_model.model.layers.%u.v_input_layernorm.weight", i);
    }
    err |= need_w(e, tbl, n, &l->post_norm,
                  "language_model.model.layers.%u.post_attention_layernorm.weight", i);

    err |= need_q4(e, tbl, n, &l->q_proj,
                   "language_model.model.layers.%u.self_attn.q_proj", i);
    err |= need_q4(e, tbl, n, &l->k_proj,
                   "language_model.model.layers.%u.self_attn.k_proj", i);
    err |= need_q4(e, tbl, n, &l->v_proj,
                   "language_model.model.layers.%u.self_attn.v_proj", i);
    err |= need_q4(e, tbl, n, &l->r_proj,
                   "language_model.model.layers.%u.self_attn.r_proj", i);
    err |= need_q4(e, tbl, n, &l->gate_proj,
                   "language_model.model.layers.%u.self_attn.gate_proj", i);
    err |= need_q4(e, tbl, n, &l->o_proj,
                   "language_model.model.layers.%u.self_attn.o_proj", i);
    err |= need_q4(e, tbl, n, &l->sink_proj,
                   "language_model.model.layers.%u.self_attn.sink_proj", i);

    err |= need_w(e, tbl, n, &l->q_scale,
                  "language_model.model.layers.%u.self_attn.q_scale", i);
    err |= need_w(e, tbl, n, &l->rel_scale,
                  "language_model.model.layers.%u.self_attn.rel_scale", i);
    err |= need_w(e, tbl, n, &l->rel_proj,
                  "language_model.model.layers.%u.self_attn.rel_proj", i);

    if (l->is_sliding) {
      err |= need_w(e, tbl, n, &l->k_sconv_w,
                    "language_model.model.layers.%u.self_attn.k_sconv.conv.weight", i);
      err |= need_w(e, tbl, n, &l->v_sconv_w,
                    "language_model.model.layers.%u.self_attn.v_sconv.conv.weight", i);
    } else {
      err |= need_w(e, tbl, n, &l->k_sconv_w,
                    "language_model.model.layers.%u.self_attn.k_sconv.static_weight", i);
      err |= need_w(e, tbl, n, &l->v_sconv_w,
                    "language_model.model.layers.%u.self_attn.v_sconv.static_weight", i);
      err |= need_q4(e, tbl, n, &l->k_sconv_proj,
                     "language_model.model.layers.%u.self_attn.k_sconv.weight_proj", i);
      err |= need_q4(e, tbl, n, &l->v_sconv_proj,
                     "language_model.model.layers.%u.self_attn.v_sconv.weight_proj", i);
    }
    err |= need_w(e, tbl, n, &l->attn_sconv_w,
                  "language_model.model.layers.%u.attn_sconv.conv.weight", i);
    err |= need_w(e, tbl, n, &l->mlp_sconv_w,
                  "language_model.model.layers.%u.mlp_sconv.conv.weight", i);

    if (l->is_loop && e->g.num_passes > 1 && e->g.layer_queries)
      err |= need_w(e, tbl, n, &l->message_queries,
                    "language_model.model.layers.%u.message_queries", i);
    if (l->is_loop) {
      static const char *const cnames[4] = {"attn", "k", "v", "mlp"};
      for (uint32_t c = 0; c < 4 && !err; ++c) {
        err |= need_w(e, tbl, n, &l->ctrl[c].down,
                      "language_model.model.layers.%u.controllers.%s.down_weight",
                      i, cnames[c]);
        err |= need_w(e, tbl, n, &l->ctrl[c].forget,
                      "language_model.model.layers.%u.controllers.%s.forget_weight",
                      i, cnames[c]);
        err |= need_w(e, tbl, n, &l->ctrl[c].gain,
                      "language_model.model.layers.%u.controllers.%s.gain_weight",
                      i, cnames[c]);
      }
    }

    err |= need_w(e, tbl, n, &l->router_w,
                  "language_model.model.layers.%u.mlp.gate_weight", i);
    err |= need_w(e, tbl, n, &l->router_bias,
                  "language_model.model.layers.%u.mlp.e_score_correction_bias", i);
    err |= need_w(e, tbl, n, &l->gw,
                  "language_model.model.layers.%u.mlp.switch_mlp.gate_proj.weight", i);
    err |= need_w(e, tbl, n, &l->uw,
                  "language_model.model.layers.%u.mlp.switch_mlp.up_proj.weight", i);
    err |= need_w(e, tbl, n, &l->dw,
                  "language_model.model.layers.%u.mlp.switch_mlp.down_proj.weight", i);
    if (l->glu_type) {
      if (l->scaled) {
        err |= need_w(e, tbl, n, &l->gs2,
                      "language_model.model.layers.%u.mlp.switch_mlp.gate_proj.weight_scale_2", i);
        err |= need_w(e, tbl, n, &l->ds2,
                      "language_model.model.layers.%u.mlp.switch_mlp.down_proj.weight_scale_2", i);
      }
      continue;
    }
    err |= need_w(e, tbl, n, &l->gs,
                  "language_model.model.layers.%u.mlp.switch_mlp.gate_proj.scales", i);
    err |= need_w(e, tbl, n, &l->us,
                  "language_model.model.layers.%u.mlp.switch_mlp.up_proj.scales", i);
    err |= need_w(e, tbl, n, &l->ds,
                  "language_model.model.layers.%u.mlp.switch_mlp.down_proj.scales", i);
    char s2name[256];
    snprintf(s2name, sizeof s2name,
             "language_model.model.layers.%u.mlp.switch_mlp.gate_proj.weight_scale_2", i);
    if (!find_w(tbl, n, s2name, &l->gs2)) {
      l->is_mxfp8 = 0;
      err |= need_w(e, tbl, n, &l->us2,
                    "language_model.model.layers.%u.mlp.switch_mlp.up_proj.weight_scale_2", i);
      err |= need_w(e, tbl, n, &l->ds2,
                    "language_model.model.layers.%u.mlp.switch_mlp.down_proj.weight_scale_2", i);
    } else {
      l->is_mxfp8 = 1;
    }
  }
  free(tbl);
  return err ? -1 : 0;
}

static int alloc_state(ink_engine *e) {
  uint32_t max_rows = e->options.chunk > 8 ? e->options.chunk : 8;
  uint32_t kv_c = e->g.n_kv * e->g.head_dim;
  size_t kv_conv_sz = (size_t)3u * kv_c * 4u;
  size_t h_conv_sz = (size_t)3u * e->g.hidden * 4u;
  uint32_t rb = kv_row_bytes(e);
  size_t slide_sz = (size_t)e->g.n_kv * e->g.ring_cap * rb;
  size_t glob_sz = (size_t)e->g.n_kv * e->options.capacity * rb;

  for (uint32_t v = 0; v < e->g.num_visits; ++v) {
    visit_state *st = &e->g.state[v];
    int sliding = e->g.layer[e->g.visit_phys[v]].is_sliding;
    size_t kv_sz = sliding ? slide_sz : glob_sz;
    st->k_cache = alloc_zero_buf(e, kv_sz);
    st->v_cache = alloc_zero_buf(e, kv_sz);
    st->conv_k = alloc_zero_buf(e, kv_conv_sz);
    st->conv_v = alloc_zero_buf(e, kv_conv_sz);
    st->conv_attn = alloc_zero_buf(e, h_conv_sz);
    st->conv_mlp = alloc_zero_buf(e, h_conv_sz);
    if (!st->k_cache || !st->v_cache || !st->conv_k || !st->conv_v ||
        !st->conv_attn || !st->conv_mlp)
      return -1;
    if (e->options.batch_verify) {
      st->snap_k = alloc_zero_buf(e, 8u * kv_conv_sz);
      st->snap_v = alloc_zero_buf(e, 8u * kv_conv_sz);
      st->snap_attn = alloc_zero_buf(e, 8u * h_conv_sz);
      st->snap_mlp = alloc_zero_buf(e, 8u * h_conv_sz);
      if (!st->snap_k || !st->snap_v || !st->snap_attn || !st->snap_mlp)
        return -1;
    }
  }

  e->g.io_ids = alloc_zero_buf(e, (size_t)max_rows * 4u);
  e->g.dummy = alloc_zero_buf(e, 256);
  uint32_t max_lrows = e->options.batch_verify ? 8u : 1u;
  // A head in ggml's blocks computes four IDs at a time, so its last ones can pass the end.
  e->g.logits_buf = alloc_zero_buf(e, ((size_t)max_lrows * e->g.unpadded_vocab + 4u) * 2u);
  e->g.vocab_token = alloc_zero_buf(e, 64);
  e->g.vocab_winners = alloc_zero_buf(e, ((e->g.unpadded_vocab + 255u) / 256u) * 4u);
  e->g.vocab_seen = alloc_zero_buf(e, ((size_t)e->g.unpadded_vocab / 32u + 1u) * 4u);
  e->g.topk_p1_vals = alloc_zero_buf(e, (size_t)max_lrows * 64u * 64u * 4u);
  e->g.topk_p1_ids = alloc_zero_buf(e, (size_t)max_lrows * 64u * 64u * 4u);
  e->g.topk_p1_bad = alloc_zero_buf(e, (size_t)max_lrows * 64u * 4u);
  e->g.topk_vals = alloc_zero_buf(e, (size_t)max_lrows * 64u * 4u);
  e->g.topk_ids = alloc_zero_buf(e, (size_t)max_lrows * 64u * 4u);
  e->g.topk_meta = alloc_zero_buf(e, (size_t)max_lrows * 4u);
  if (!e->g.io_ids || !e->g.dummy || !e->g.logits_buf || !e->g.vocab_token ||
      !e->g.vocab_winners || !e->g.vocab_seen || !e->g.topk_p1_vals ||
      !e->g.topk_p1_ids || !e->g.topk_p1_bad || !e->g.topk_vals || !e->g.topk_ids ||
      !e->g.topk_meta)
    return -1;

  e->seen = calloc(qd_target_history_bytes(e->g.unpadded_vocab), 1);
  e->cands = malloc(2ull * e->g.unpadded_vocab * sizeof *e->cands);
  e->probs = malloc((size_t)e->g.unpadded_vocab * sizeof *e->probs);
  e->ops = calloc(INK_MAX_OPS, sizeof *e->ops);
  e->chunks = malloc((QD_ENGINE_MAX_CAPACITY + 1u) * sizeof(uint32_t));
  e->chunk_s = malloc((QD_ENGINE_MAX_CAPACITY + 1u) * sizeof(double));
  if (!e->seen || !e->cands || !e->probs || !e->ops || !e->chunks ||
      !e->chunk_s ||
      ink_park_init(&e->park, &e->cfg, e->options.capacity, rb,
                    e->options.park_count, e->options.park_bytes, 0))
    return fail(e->g.error, sizeof e->g.error, "out of memory");
  return 0;
}

static int prewarm_inkling(ink_engine *e) {
  static const char *const kernels[] = {
      "clear_counts",
      "ink_embed_q4_norm", "ink_rmsnorm", "ink_copy_bf16", "ink_attn_res",
      "ink_attn_res_norm",
      "ink_msg_down", "ink_msg_apply_norm",
      "quant_affine_q4_r1", "quant_affine_q4_r2", "quant_affine_q4_r3",
      "quant_affine_q4_r4", "quant_affine_q4_r5", "quant_affine_q4_r6",
      "quant_affine_q4_r7", "quant_affine_q4_r8", "quant_affine_q4_nax",
      "affine_staged_q4", "affine_short_batch",
      "ink_sconv_static", "ink_sconv_dynamic", "ink_sconv_restore",
      "ink_prepare_heads_append", "ink_prepare_heads_append_q4",
      "kv_flash_prefill_d128_rel_sink_gate_bf16",
      "kv_flash_prefill_d128_rel_sink_gate_q4",
      "kv_decode_gqa3_d128_rel_sink_bf16",
      "kv_decode_gqa3_d128_rel_sink_q4",
      "kv_decode_gqa3_d128_rel_sink_gate_bf16",
      "kv_decode_gqa3_d128_rel_sink_gate_q4",
      "kv_decode_multirow_d128_rel_sink_bf16",
      "kv_decode_multirow_d128_rel_sink_q4",
      "kv_decode_multirow_d128_rel_sink_gate_bf16",
      "kv_decode_multirow_d128_rel_sink_gate_q4",
      "kv_decode_reduce_gate_d128",
      "ink_moe_route_logits", "ink_moe_route_topk",
      "quant_moe_nvfp4_glu_r1", "quant_moe_nvfp4_down_r1",
      "quant_moe_mxfp8_glu_r1", "quant_moe_mxfp8_down_r1",
      "ink_moe_group_sort",
      "quant_moe_nvfp4_glu_grouped_small", "quant_moe_nvfp4_down_grouped_small",
      "quant_moe_mxfp8_glu_grouped_small", "quant_moe_mxfp8_down_grouped_small",
      "ink_moe_nvfp4_glu_grouped", "ink_moe_nvfp4_down_grouped",
      "ink_moe_mxfp8_glu_grouped", "ink_moe_mxfp8_down_grouped",
      "ink_moe_combine_slots",
      "vocab_argmax", "vocab_argmax_rows_p1", "vocab_argmax_rows_p2",
      "vocab_topk_pass1", "vocab_topk_pass2",
  };
  // The variants below compile those of a GGUF file's types.
  if (stage_compile_pipelines(kernels, (uint32_t)(sizeof kernels / sizeof *kernels)))
    return fail(e->g.error, sizeof e->g.error, "cannot compile Inkling2 pipelines");
  if (e->dspark) {
    uint32_t dkn = 0;
    const char *const *dk = qd_dspark_kernels(&dkn);
    if (stage_compile_pipelines(dk, dkn))
      return fail(e->g.error, sizeof e->g.error, "cannot compile DSpark pipelines");
  }
  if (stage_warm_residency() < 0)
    return fail(e->g.error, sizeof e->g.error, "cannot warm Inkling2 residency");

  // Warm greedy R=1..8 verify variants (and restore / DSpark variants).
  uint32_t max_r = e->options.batch_verify ? 8u : 1u;
  int cap_ds = e->dspark ? 1 : 0;
  uint32_t cnt = 0;
  for (uint32_t r = 1; r <= max_r; ++r) {
    if (ink_graph_forward(&e->g, 0, r, 2, r > 1, cap_ds, e->ops, INK_MAX_OPS, &cnt) ||
        qd_graph_cache_prepare(&e->cache, e->ops, cnt, e->g.error, sizeof e->g.error))
      return -1;
  }
  if (e->options.batch_verify && !e->dspark) {
    if (build_restore(e, 1, e->ops, INK_MAX_OPS, &cnt) ||
        qd_graph_cache_prepare(&e->cache, e->ops, cnt, e->g.error, sizeof e->g.error))
      return -1;
  }
  if (e->dspark && e->options.batch_verify) {
    // Prewarm initial draft (commit=0) + common commit+draft variants so
    // slot-0/slot-1 overlap engages from the very first speculative block!
    for (uint32_t rest = 0; rest <= 1u; ++rest) {
      for (uint32_t cr = 0; cr <= e->ds_max_drafts + 1u; ++cr) {
        if (rest && !cr)
          continue;
        ds_owed o = {.restore_keep = rest ? 1u : 0u, .commit_pos = 0, .commit_rows = cr};
        if (build_dspark_block(e, &o, 64, e->ds_max_drafts, NULL, e->ops,
                               INK_MAX_OPS, &cnt) ||
            qd_graph_cache_prepare(&e->cache, e->ops, cnt, e->g.error, sizeof e->g.error))
          return -1;
      }
    }
  }
  return 0;
}

static void inkling2_close(qd_adapter *a) {
  ink_engine *e = (ink_engine *)a;
  if (!e)
    return;
  qd_dspark_free(e->dspark);
  qd_weights_free(e->backbone);
  if (e->opened)
    stage_close();
  qd_scratch_free(&e->g.scratch);
  qd_graph_cache_free(&e->cache);
  free(e->copy.ids);
  free(e->copy.latest);
  free(e->seen);
  free(e->cands);
  free(e->probs);
  free(e->ops);
  free(e->chunks);
  free(e->chunk_s);
  ink_park_free(&e->park);
  free(e);
}

static qd_adapter *inkling2_open(const char *directory, const char *metallib,
                                 const qd_engine_options *options, char *error,
                                 size_t error_size) {
  if (options->dflash_dir) {
    fail(error, error_size, "DFlash2 is not supported with Inkling2");
    return NULL;
  }
  if (options->kv_cache_q4 && options->kv_cache_q4 != QD_KV_NVFP4) {
    fail(error, error_size, "Inkling-2 does not support --kv-cache %s",
         qd_kv_name(options->kv_cache_q4));
    return NULL;
  }
  if (options->depth > QD_DSPARK_MAX_SLOTS) {
    fail(error, error_size, "Inkling2 DSpark supports --mtp 1..%u",
         QD_DSPARK_MAX_SLOTS);
    return NULL;
  }
  int disk = options->prefix_dir && *options->prefix_dir;
  if (disk != !!options->prefix_bytes ||
      (disk && (!options->park_count || !options->park_bytes))) {
    fail(error, error_size,
         "Inkling-2 disk prefix reuse requires a directory, a disk budget and host parking");
    return NULL;
  }
  ink_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  e->options = *options;
  if (e->options.depth > 0)
    e->options.batch_verify = 1;
  if (!e->options.chunk || e->options.chunk > QD_MAX_CHUNK)
    e->options.chunk = 512;
  if (!e->options.capacity || e->options.capacity > QD_ENGINE_MAX_CAPACITY)
    e->options.capacity = 32768;
  e->g.capacity = e->options.capacity;
  e->g.kv_cache_q4 = e->options.kv_cache_q4;
  // Inkling-2 takes handle 0 as a buffer and creates the buffer before it
  // records the handle (src/scratch_pool.h).
  e->g.scratch.create = scratch_buffer;
  e->g.scratch.create_first = 1;
  e->g.scratch.limit =
      e->options.scratch_limit ? e->options.scratch_limit : QD_ENGINE_SCRATCH_LIMIT;
  e->variant_limit =
      (e->options.variant_limit >= 8 && e->options.variant_limit <= INK_VARIANTS)
          ? e->options.variant_limit
          : INK_VARIANTS;
  if (qd_graph_cache_init(&e->cache, e->variant_limit)) {
    fail(error, error_size, "out of memory");
    inkling2_close((qd_adapter *)e);
    return NULL;
  }

  if (load_config(e, directory)) {
    fail(error, error_size, "%s", e->g.error);
    inkling2_close((qd_adapter *)e);
    return NULL;
  }
  if (stage_open(metallib)) {
    fail(error, error_size, "%s", stage_open_error());
    inkling2_close((qd_adapter *)e);
    return NULL;
  }
  e->opened = 1;

  double t0 = now();
  if (!(e->backbone = qd_weights_bind(directory, QD_BACKBONE, e->g.error,
                                      sizeof e->g.error)) ||
      bind_weights(e) || alloc_state(e)) {
    fail(error, error_size, "%s", e->g.error);
    inkling2_close((qd_adapter *)e);
    return NULL;
  }

  // Load DSpark (mtp.safetensors, or a GGUF model's companion) when batch_verify or --mtp N.
  if (e->options.depth || (e->options.batch_verify && !e->options.no_dspark)) {
    e->dspark_lm = (qd_dspark_lm){
        .w = e->g.lm_head.w,
        .s = e->g.lm_head.s,
        .b = e->g.lm_head.b,
        .k = e->g.hidden,
        .vocab = e->g.unpadded_vocab,
        .logit_cap = e->g.logit_cap,
        .last_tap = e->g.num_visits,
        .logits = e->g.lm_head.type ? ink_graph_logits : NULL,
        .context = &e->g,
    };
    qd_dspark_init ds_init = {
        .max_rows = e->options.chunk > 8 ? e->options.chunk : 8,
        .capacity = e->options.capacity,
        .kv_cache_q4 = e->options.kv_cache_q4,
        .dummy = e->g.dummy,
        .vocab_seen = e->g.vocab_seen,
    };
    char ds_err[512] = {0};
    e->dspark = qd_dspark_open(directory, &e->dspark_lm, &ds_init, ds_err,
                               sizeof ds_err);
    if (!e->dspark && (ds_err[0] || e->options.depth > 0)) {
      fail(error, error_size, "%s",
           ds_err[0] ? ds_err
           : e->g.embed.type
               ? "Inkling2 --mtp requires companions/dspark-*.gguf beside the GGUF model"
               : "Inkling2 --mtp requires mtp.safetensors in model folder");
      inkling2_close((qd_adapter *)e);
      return NULL;
    }
    if (e->dspark) {
      e->drafter = (ink_drafter){
          .context = e->dspark,
          .taps = qd_dspark_num_taps(e->dspark),
          .tap_visits = qd_dspark_tap_ids(e->dspark),
          .capture = drafter_capture,
          .commit = drafter_commit,
      };
      e->g.drafter = &e->drafter;
      uint32_t trained = qd_dspark_block_size(e->dspark) - 1u;
      e->ds_max_drafts =
          (e->options.depth > 0 && e->options.depth < trained) ? e->options.depth
                                                               : trained;
      e->ds_anchor_embed = alloc_zero_buf(e, (size_t)e->g.hidden * 2u);
      if (e->g.embed.type)
        e->ds_anchor_raw = alloc_zero_buf(e, (size_t)e->g.hidden * 2u);
      if (!e->ds_anchor_embed || (e->g.embed.type && !e->ds_anchor_raw)) {
        fail(error, error_size, "%s", e->g.error);
        inkling2_close((qd_adapter *)e);
        return NULL;
      }
      e->ds_local_bytes = qd_dspark_local_bytes(e->dspark);
      if (e->options.depth > 0)
        e->options.batch_verify = 1;
    }
  }
  uint8_t disk_key[32] = {0};
  // The draft's own context is saved too, so another draft file has other entries.
  char folder[4096];
  snprintf(folder, sizeof folder, "%s/companions", directory);
  const char *companions = e->dspark && e->g.embed.type ? folder : NULL;
  if (disk && ink_park_disk_key(directory, metallib, e->options.kv_cache_q4,
                                e->dspark != NULL, companions, e->options.capacity,
                                e->options.chunk, disk_key)) {
    fail(error, error_size, "cannot identify files for Inkling-2 disk prefix reuse");
    inkling2_close((qd_adapter *)e);
    return NULL;
  }
  e->bind_s = now() - t0;
  if (disk) {
    uint8_t check[32];
    if (ink_park_disk_key(directory, metallib, e->options.kv_cache_q4,
                          e->dspark != NULL, companions, e->options.capacity,
                          e->options.chunk, check) ||
        memcmp(check, disk_key, sizeof check)) {
      fail(error, error_size, "cannot establish a stable Inkling-2 prefix cache");
      inkling2_close((qd_adapter *)e);
      return NULL;
    }
    if (ink_park_disk_open(&e->park, options->prefix_dir, options->prefix_bytes,
                           disk_key, error, error_size)) {
      inkling2_close((qd_adapter *)e);
      return NULL;
    }
  }
  // The whole chunk's graph, built and not run, takes the scratch every later
  // graph runs in (src/scratch_pool.h), the prewarmed verify graphs included.
  if (ink_graph_prime(&e->g, e->options.chunk, e->ops, INK_MAX_OPS)) {
    fail(error, error_size, "%s", e->g.error);
    inkling2_close((qd_adapter *)e);
    return NULL;
  }

  if (e->options.prewarm) {
    double tp = now();
    if (prewarm_inkling(e)) {
      fail(error, error_size, "%s", e->g.error);
      inkling2_close((qd_adapter *)e);
      return NULL;
    }
    e->prewarm_s = now() - tp;
    e->prewarm_variants = qd_graph_cache_count(&e->cache);
  }
  return (qd_adapter *)e;
}

static int inkling2_generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                             uint32_t tokens, uint32_t *out,
                             qd_engine_result *r) {
  ink_engine *e = (ink_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->prewarm_variants = e->prewarm_variants;
  if (e->failed)
    return fail(e->g.error, sizeof e->g.error, "an earlier request failed");
  if (!qd_request_fits(e->options.capacity, count, tokens))
    return fail(e->g.error, sizeof e->g.error, "request exceeds capacity %u",
                e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->g.vocab_size)
      return fail(e->g.error, sizeof e->g.error, "token ID outside vocabulary");

  e->failed = 1;
  ink_park_forget(&e->park);
  e->g.sampling = 0;
  if (e->used) {
    double tr = now();
    reset_conv_state(e);
    r->reset_s = now() - tr;
  }
  e->used = 1;

  uint32_t n_chunks = 0;
  uint32_t chunk_sz = e->options.chunk;
  for (uint32_t i = 0; i < count; i += chunk_sz)
    e->chunks[n_chunks++] = count - i < chunk_sz ? count - i : chunk_sz;
  r->chunks = n_chunks;

  double start = now();
  uint32_t done = 0;
  for (uint32_t c = 0; c < n_chunks; ++c) {
    double tc0 = now();
    int last = (c + 1 == n_chunks);
    uint32_t rem_after = count - (done + e->chunks[c]);
    if (run_prefill_chunk(e, ids + done, e->chunks[c], last, rem_after,
                          last ? &out[0] : NULL))
      return -1;
    e->chunk_s[c] = now() - tc0;
    done += e->chunks[c];
  }
  double first_at = now();
  r->first_id_s = first_at - start;

  double gpu0 = e->gpu_seconds;
  uint32_t ov0 = e->overlapped;
  if (copy_init(e, e->options.copy_gram, e->options.copy_limit, ids, count,
                count + tokens))
    return -1;
  uint32_t gen = 0;
  if (decode_loop(e, NULL, NULL, NULL, ids, count, out[0], tokens, out, NULL,
                  NULL, NULL, 0, r->first_id_s, 0.0, gpu0, &gen, r->mtp, NULL))
    return -1;
  r->generated = gen;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  r->overlapped = e->overlapped - ov0;
  r->copy[0] = e->copy.blocks;
  r->copy[1] = e->copy.proposed;
  r->copy[2] = e->copy.accepted;
  r->variants = qd_graph_cache_count(&e->cache);
  r->evictions = (uint32_t)e->cache.evictions;
  r->scratch_bytes = e->g.scratch.bytes;
  r->chunk_seconds = e->chunk_s;
  e->failed = 0;
  return 0;
}

static int stream(qd_adapter *a, const qd_engine_request *q, qd_engine_result *r) {
  ink_engine *e = (ink_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->prewarm_variants = e->prewarm_variants;
  if (e->failed)
    return fail(e->g.error, sizeof e->g.error, "an earlier request failed");
  if (q->turn_out)
    *q->turn_out = NULL;
  ink_dspark_hooks ds = dspark_hooks(e);
  const ink_dspark_hooks *dsp = e->dspark ? &ds : NULL;
  const qd_turn_state *ts = q->resume_turn;
  if (ts) {
    if (qd_turn_state_validate(ts, QD_ARCH_INKLING2, e->options.capacity,
                               e->g.unpadded_vocab))
      return fail(e->g.error, sizeof e->g.error, "invalid Inkling-2 turn state");
    uint64_t need_dev = ink_park_turn_bytes(&e->park, dsp, ts->pos);
    if (ts->device_bytes != need_dev)
      return fail(e->g.error, sizeof e->g.error, "Inkling-2 turn state size mismatch");
    e->g.sampling = ts->has_sampling;
    if (e->g.sampling) {
      e->g.sample = ts->sampling;
      reset_seen(e, ts->ids, ts->prompt_count);
      for (uint32_t i = 0; i < ts->generated; ++i)
        mark_seen(e, ts->ids[ts->prompt_count + i]);
    }
    e->failed = 1;
    e->used = 1;
    ink_park_forget(&e->park);
    ink_park_turn_transfer(&e->park, e->g.state, stage_data, dsp,
                           ts->device_state, ts->pos, 0);
    if (q->reuse && ts->reuse)
      qd_turn_install_prompt(q->resume_turn, &e->park.snaps[0], sizeof e->park.snaps[0],
                             ink_park_release_snapshot);
    e->pos = ts->pos;
    uint32_t *out = malloc((size_t)ts->max_tokens * sizeof(uint32_t));
    if (!out)
      return fail(e->g.error, sizeof e->g.error, "out of memory");
    if (copy_init(e, e->options.copy_gram, e->options.copy_limit, ts->ids,
                  ts->prompt_count + ts->generated,
                  ts->prompt_count + ts->max_tokens)) {
      free(out);
      return -1;
    }
    e->copy.misses = ts->copy_misses;
    e->copy.pause = ts->copy_pause;
    e->copy.blocks = ts->stats_copy[0];
    e->copy.proposed = ts->stats_copy[1];
    e->copy.accepted = ts->stats_copy[2];
    double first_at = now(), gpu0 = e->gpu_seconds;
    uint32_t ov0 = e->overlapped, gen = 0;
    int paused = 0;
    int st = decode_loop(e, q, ts, dsp, ts->ids, ts->prompt_count,
                         ts->pending_id, ts->max_tokens, out, q->emit,
                         q->context, ts->stops, ts->stop_count, ts->first_id_s,
                         ts->decode_gpu_s, gpu0, &gen, r->mtp, &paused);
    if (st) {
      free(out);
      ink_park_forget(&e->park);
      return -1;
    }
    r->first_id_s = ts->first_id_s;
    r->generated = gen;
    r->decode_wall_s = now() - first_at;
    r->decode_gpu_s = ts->decode_gpu_s + (e->gpu_seconds - gpu0);
    r->overlapped = e->overlapped - ov0;
    r->copy[0] = e->copy.blocks;
    r->copy[1] = e->copy.proposed;
    r->copy[2] = e->copy.accepted;
    r->variants = qd_graph_cache_count(&e->cache);
    r->evictions = (uint32_t)e->cache.evictions;
    r->scratch_bytes = e->g.scratch.bytes;
    if (!paused)
      ink_park_record_live(&e->park, ts->ids, ts->prompt_count, out, gen, e->pos);
    free(out);
    r->parked_bytes = ink_park_total(&e->park, &r->parked);
    e->failed = 0;
    return 0;
  }
  uint32_t count = q->count, tokens = q->max_tokens;
  if (!qd_request_fits(e->options.capacity, count, tokens))
    return fail(e->g.error, sizeof e->g.error, "request exceeds capacity %u",
                e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (q->ids[i] >= e->g.vocab_size)
      return fail(e->g.error, sizeof e->g.error, "token ID outside vocabulary");

  if (q->vision && (q->reuse || q->vision->pad != I2V_PAD || q->vision->count > INK_MAX_IMAGES ||
                    !qv_valid(q->vision, q->ids, count, e->g.hidden)))
    return fail(e->g.error, sizeof e->g.error, "invalid image input");
  e->vision = q->vision;

  e->g.sampling = q->sampling && q->sampling->temperature > 0.f;
  if (e->g.sampling) {
    e->g.sample = *q->sampling;
    reset_seen(e, q->ids, count);
  }

  double begin = now();
  uint32_t from = 0, first = 0;
  int have_first = 0;
  e->fresh_logits = 0;
  r->reuse_source = QD_REUSE_NONE;

  if (q->reuse && e->used) {
    ink_resume_info ri = {0};
    ink_park_resume(&e->park, e->g.state, stage_data, dsp, q->ids, count, &ri);
    from = ri.from;
    r->reused = ri.from;
    r->reuse_source = ri.reuse_source;
    r->park_s = ri.park_s;
    if (ri.from)
      e->pos = ri.from;
    if (ri.have_first) {
      first = e->g.sampling && ri.exact_logits
                  ? draw_from_logits(e, ri.exact_logits, 0)
                  : ri.first;
      first = hold_id(e, q->constraint, first, ri.exact_logits, 0);
      have_first = 1;
    }
  }

  // The IDs of an image prompt don't tell its images apart, so nothing of this request
  // is kept for reuse. The conversation it replaces is parked.
  if (q->vision && e->used) {
    double tp = now();
    ink_park_store_live(&e->park, e->g.state, stage_data, dsp);
    r->park_s = now() - tp;
  }

  e->failed = 1;
  if (from == 0) {
    ink_park_forget(&e->park);
    double tr = now();
    reset_conv_state(e);
    r->reset_s = now() - tr;
  } else {
    // Snapshots save local state but share global KV with the live sequence.
    // A branch can overwrite both target and DSpark rows beyond the
    // reused prefix, even if the caller cancels during decode.
    ink_park_prune_snapshots(&e->park, from);
  }
  e->used = 1;

  uint32_t disk_mark = 0;
  int use_disk = 0;
  if (!have_first && q->reuse && q->early_mark && !from && !q->split_count &&
      e->park.disk.store && count > e->options.chunk) {
    uint32_t limit = count - 1u < 12288u ? count - 1u : 12288u;
    disk_mark = (limit / e->options.chunk) * e->options.chunk;
    use_disk = disk_mark > 0;
    if (use_disk) {
      double tp = now();
      uint32_t got = ink_park_disk_resume(&e->park, e->g.state, stage_data, dsp,
                                          q->ids, disk_mark, e->options.chunk);
      if (got) {
        from = got;
        e->pos = got;
        r->reused = r->shared = got;
        r->reuse_source = QD_REUSE_PREFIX_DISK;
      }
      r->park_s += now() - tp;
    }
  }

  if (!have_first) {
    uint32_t rem = count - from;
    uint32_t n_chunks = 0, chunk_sz = e->options.chunk;
    for (uint32_t i = 0; i < rem; i += chunk_sz)
      e->chunks[n_chunks++] = rem - i < chunk_sz ? rem - i : chunk_sz;
    r->chunks = n_chunks;
    uint32_t done = from;
    for (uint32_t c = 0; c < n_chunks; ++c) {
      double tc0 = now();
      int last = (c + 1 == n_chunks);
      uint32_t end = done + e->chunks[c];
      uint32_t rem_after = count - end;
      // Ensure DSpark's local ring is populated up to disk_mark so a later
      // shorter prompt resuming from disk_mark has its full local window.
      uint32_t ds_rem = (use_disk && end <= disk_mark &&
                         disk_mark - end < rem_after)
                            ? (disk_mark - end)
                            : rem_after;
      if (run_prefill_chunk(e, q->ids + done, e->chunks[c], last, ds_rem,
                            last ? &first : NULL))
        return -1;
      e->chunk_s[c] = now() - tc0;
      done = end;
      int cancelled = !last && q->prefill_progress &&
                      q->prefill_progress(q->context, done, count);
      if (!cancelled && use_disk && done == disk_mark) {
        double tp = now();
        ink_park_disk_save(&e->park, e->g.state, stage_data, dsp, q->ids, done,
                           e->options.chunk);
        r->park_s += now() - tp;
      }
      if (cancelled) {
        // The live sequence now ends inside this prompt and is discarded.
        // Snapshots up to the reused prefix and parked copies stay valid.
        r->chunks = c + 1;
        r->chunk_seconds = e->chunk_s;
        if (!q->vision)
          ink_park_record_live(&e->park, q->ids, count, NULL, 0, e->pos);
        r->variants = qd_graph_cache_count(&e->cache);
        r->evictions = (uint32_t)e->cache.evictions;
        r->scratch_bytes = e->g.scratch.bytes;
        r->parked_bytes = ink_park_total(&e->park, &r->parked);
        e->failed = 0;
        return 0;
      }
    }
    r->chunk_seconds = e->chunk_s;
    const uint16_t *logits = stage_data(e->g.logits_buf);
    if (q->reuse)
      ink_park_take_snapshot(&e->park, e->g.state, stage_data, dsp, q->ids, count,
                             first, logits);
    if (e->g.sampling && logits)
      first = draw_from_logits(e, logits, 0);
    first = hold_id(e, q->constraint, first, logits, 0);
  }

  if (first >= e->g.unpadded_vocab)
    return fail(e->g.error, sizeof e->g.error, "invalid first token");
  double first_at = now();
  r->first_id_s = first_at - begin;
  double gpu0 = e->gpu_seconds;
  uint32_t ov0 = e->overlapped;

  uint32_t *out = malloc((size_t)tokens * sizeof(uint32_t));
  if (!out)
    return fail(e->g.error, sizeof e->g.error, "out of memory");
  if (copy_init(e, e->options.copy_gram, e->options.copy_limit, q->ids, count,
                count + tokens)) {
    free(out);
    return -1;
  }

  uint32_t gen = 0;
  int paused = 0;
  int st = decode_loop(e, q, NULL, dsp, q->ids, count, first, tokens, out,
                       q->emit, q->context, q->stops, q->stop_count,
                       r->first_id_s, 0.0, gpu0, &gen, r->mtp, &paused);
  if (st) {
    free(out);
    ink_park_forget(&e->park);
    return -1;
  }

  r->generated = gen;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  r->overlapped = e->overlapped - ov0;
  r->copy[0] = e->copy.blocks;
  r->copy[1] = e->copy.proposed;
  r->copy[2] = e->copy.accepted;
  r->variants = qd_graph_cache_count(&e->cache);
  r->evictions = (uint32_t)e->cache.evictions;
  r->scratch_bytes = e->g.scratch.bytes;
  if (!paused && !q->vision)
    ink_park_record_live(&e->park, q->ids, count, out, gen, e->pos);
  free(out);
  r->parked_bytes = ink_park_total(&e->park, &r->parked);
  e->failed = 0;
  return 0;
}

static int inkling2_stream(qd_adapter *a, const qd_engine_request *q, qd_engine_result *r) {
  int status = stream(a, q, r);
  ((ink_engine *)a)->vision = NULL; // the request owned it
  return status;
}

static uint32_t inkling2_capacity(const qd_adapter *a) {
  return ((const ink_engine *)a)->options.capacity;
}

static double inkling2_warm(qd_adapter *a) {
  return a ? stage_warm_residency() : -1.0;
}

static const char *inkling2_error(const qd_adapter *a) {
  return ((const ink_engine *)a)->g.error;
}

static const char *inkling2_draft_mode(const qd_adapter *a) {
  const ink_engine *e = (const ink_engine *)a;
  if (e->dspark && e->options.batch_verify)
    return e->options.copy_gram ? "dspark+copy" : "dspark";
  return (e->options.copy_gram && e->options.batch_verify) ? "copy" : "plain";
}

static uint32_t inkling2_shed(qd_adapter *a, int level, uint64_t *freed) {
  return ink_park_shed(&((ink_engine *)a)->park, level, freed);
}

// ---- Test hooks (tests/inkling2_oracle.py) ----------------------------------

// Any nonempty list taps every visit (ink_graph.tap); tap 0 holds them all.
static int inkling2_set_taps(qd_adapter *a, const uint32_t *layers, uint32_t count) {
  ink_engine *e = (ink_engine *)a;
  (void)layers;
  if (count && !e->tap_buf &&
      !(e->tap_buf = alloc_zero_buf(e, (size_t)e->g.num_visits * e->g.hidden * 2u)))
    return -1;
  e->g.tap = count ? e->tap_buf : 0;
  return 0;
}

static const uint16_t *inkling2_tap(const qd_adapter *a, uint32_t i, uint32_t *rows,
                                    uint32_t *width) {
  const ink_engine *e = (const ink_engine *)a;
  if (!e->g.tap || i)
    return NULL;
  if (rows)
    *rows = e->g.num_visits;
  if (width)
    *width = e->g.hidden;
  return stage_data(e->g.tap);
}

// NULL when the last ID has no row of its own: a drafting engine verifies
// several at once, and an exact prefix hit answers without a forward.
static const uint16_t *inkling2_logits(const qd_adapter *a, uint32_t *count) {
  const ink_engine *e = (const ink_engine *)a;
  if (e->options.batch_verify || !e->fresh_logits)
    return NULL;
  if (count)
    *count = e->g.unpadded_vocab;
  return stage_data(e->g.logits_buf);
}

static uint32_t inkling2_visits(const qd_adapter *a) {
  return ((const ink_engine *)a)->g.num_visits;
}

const qd_adapter_ops qd_inkling2_adapter_ops = {
    .arch = QD_ARCH_INKLING2,
    .name = "inkling2_loop",
    .open = inkling2_open,
    .close = inkling2_close,
    .generate = inkling2_generate,
    .stream = inkling2_stream,
    .capacity = inkling2_capacity,
    .warm = inkling2_warm,
    .error = inkling2_error,
    .draft_mode = inkling2_draft_mode,
    .set_taps = inkling2_set_taps,
    .tap = inkling2_tap,
    .logits = inkling2_logits,
    .logical_layers = inkling2_visits,
    .shed_parked = inkling2_shed,
};
