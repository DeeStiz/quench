// Inkling-2 memory plan (src/inkling2.c, src/inkling2_config.c, src/dspark.c,
// src/dspark_gguf.c).
#include "dspark_gguf.h"
#include "gguf_model.h"
#include "inkling2_config.h"
#include "inkling2_graph.h"
#include "inkling2_vision_file.h"
#include "model_plan_internal.h"
#include "provider_policy.h"
#include "vision.h"

#include <stdlib.h>

#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int dspark_rule(const char *name, uint64_t offset, int quantized, void *context) {
  (void)quantized, (void)context;
  size_t n = strlen(name);
  int ctx = (n >= 18 && !strcmp(name + n - 18, ".k_proj_ctx.weight")) ||
            (n >= 18 && !strcmp(name + n - 18, ".v_proj_ctx.weight"));
  return offset % (ctx ? 16 : 8) == 0;
}

// The settings of the model's DSpark draft, from mtp_config or a GGUF model's
// companion: 1 without a draft, -1 for one the engine wouldn't take. bytes and
// largest are the companion's weights, and stay 0 for mtp.safetensors.
static int draft_settings(const qd_plan_source *s, const qd_dspark_lm *lm, qd_dspark_config *c,
                          uint64_t *bytes, uint64_t *largest, char *error, size_t size) {
  *bytes = *largest = 0;
  *c = (qd_dspark_config){0};
  if (qd_dspark_wants_gguf(s->directory)) {
    qd_dspark_gguf f;
    int status = qd_dspark_gguf_open(&f, s->directory, lm, error, size);
    if (!status) {
      *c = f.config;
      *bytes = qd_dspark_gguf_bytes(&f, largest);
    }
    qd_dspark_gguf_close(&f);
    return status;
  }
  char path[4096];
  snprintf(path, sizeof path, "%s/mtp.safetensors", s->directory);
  return access(path, R_OK) ? 1 : qd_dspark_decode_config(s->config, c, lm, error, size);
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
  if (!o->dspark)
    return 0;
  // The loader's own checks first (src/dspark_check.c): an unusable sidecar
  // stops the engine from opening, so it is an error rather than a plan.
  ink_config *cfg = calloc(1, sizeof *cfg);
  const qd_provider_policy *pol = qd_provider_policy_for_arch(QD_ARCH_INKLING2);
  if (!cfg || ink_config_load(cfg, s->directory, pol ? pol->default_chunk : 2048, error, size)) {
    if (!cfg)
      snprintf(error, size, "out of memory");
    free(cfg);
    return -1;
  }
  qd_dspark_lm lm = {.k = cfg->hidden, .vocab = cfg->unpadded_vocab, .last_tap = cfg->num_visits};
  free(cfg);
  uint64_t bytes, largest;
  int absent = draft_settings(s, &lm, s->memo, &bytes, &largest, error, size);
  if (absent < 0)
    return -1;
  if (absent) {
    if (!o->depth)
      return 0; // batch verification without a sidecar decodes plainly
    if (qd_dspark_wants_gguf(s->directory))
      snprintf(error, size, "Inkling2 --mtp requires companions/dspark-*.gguf in %s", s->directory);
    else
      snprintf(error, size, "Inkling2 --mtp requires mtp.safetensors and mtp_config in %s",
               s->directory);
    return -1;
  }
  if (bytes) {
    p->draft_weights = bytes;
    p->largest_buffer = qd_max64(p->largest_buffer, largest);
    return 0;
  }
  if (qd_dspark_check(s->directory, &lm, error, size) < 0)
    return -1;
  char path[4096];
  snprintf(path, sizeof path, "%s/mtp.safetensors", s->directory);
  qd_plan_tensor *t;
  uint32_t n, kept = 0;
  if (qd_plan_read_safetensors(path, &t, &n, error, size))
    return -1;
  int status;
  for (uint32_t i = 0; i < n; ++i) // fuse_weight is read on the CPU
    if (strcmp(t[i].name, "fuse_weight")) {
      qd_plan_tensor keep = t[kept];
      t[kept++] = t[i];
      t[i] = keep;
    }
  status = qd_plan_bind_file(t, kept, dspark_rule, NULL, &b);
  qd_plan_free_tensors(t, n);
  if (status) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  p->draft_weights = b.total;
  p->largest_buffer = qd_max64(p->largest_buffer, b.largest);
  return 0;
}

// inkling2_config.c: local_layer_ids, else every layer but each sixth slides.
static int is_local(const json_t *ids, uint64_t layer) {
  if (!json_is_array(ids))
    return (layer + 1) % 6 != 0;
  size_t i;
  const json_t *v;
  json_array_foreach(ids, i, v) if (json_is_integer(v) && (uint64_t)json_integer_value(v) == layer) return 1;
  return 0;
}

// Graph scratch: the adapter's own graph builder (src/inkling2_graph.c) on a
// pool that only counts, over the steps an engine takes.
typedef struct {
  ink_graph g;
  ink_config cfg;
  ink_drafter drafter;
  qd_dspark_config sidecar;
  qd_plan_counter counter;
  qd_op ops[INK_MAX_OPS];
} ink_plan;

// The drafter's ops take no scratch.
static int no_capture(void *context, uint32_t x, uint32_t rows, uint32_t tap, qd_op *ops,
                      uint32_t *count, uint32_t max) {
  (void)context, (void)x, (void)rows, (void)tap, (void)ops, (void)count, (void)max;
  return 0;
}

static int no_commit(void *context, uint32_t start, uint32_t rows, int skip_local, qd_op *ops,
                     uint32_t *count, uint32_t max) {
  (void)context, (void)start, (void)rows, (void)skip_local, (void)ops, (void)count, (void)max;
  return 0;
}

static int step(ink_plan *w, uint64_t start, uint32_t rows, int logits_mode, int flags) {
  uint32_t count;
  return ink_graph_forward(&w->g, (uint32_t)start, rows, logits_mode, 0, flags, w->ops,
                           INK_MAX_OPS, &count);
}

// Steps of rows each, stride apart, from first while they end by end. The
// position changes a step's requests only through the attention's split
// (ink_graph_parts), so one graph is built per split.
static int walk(ink_plan *w, uint64_t first, uint32_t rows, uint64_t stride, uint64_t end,
                int logits_mode, int flags) {
  uint32_t built = UINT32_MAX;
  for (uint64_t start = first; rows && start + rows <= end; start += stride) {
    uint32_t parts = ink_graph_parts((uint32_t)start, rows);
    if (parts != built && step(w, start, rows, logits_mode, flags))
      return -1;
    built = parts;
  }
  return 0;
}

// The draft's context caches, folded head and buffers (src/dspark.c allocate).
static void draft_state(const qd_dspark_config *m, const qd_plan_settings *o, qd_memory_plan *p) {
  uint64_t c = o->capacity, rows = qd_max64(o->chunk, 8), sliding = 0;
  for (uint32_t l = 0; l < m->num_layers; ++l)
    sliding += m->is_local[l];
  uint64_t global = m->num_layers - sliding, row = o->nvfp4 ? 80 : 256;
  uint64_t vocab = m->unpadded_vocab;
  p->kv += 2 * global * qd_pg(m->n_kv * c * row);
  p->per_position += 2 * global * m->n_kv * row;
  p->state += 2 * sliding * qd_pg((uint64_t)m->n_kv * m->window * 256) + qd_pg(vocab * 272) +
              qd_pg(vocab * 2) + qd_pg(rows * m->num_taps * m->hidden * 2) +
              qd_pg((m->block_size - 1) * vocab * 2) +
              qd_pg((uint64_t)m->block_size * m->n_heads * 64 * 130 * 4) + qd_pg(vocab * 2);
}

static_assert(sizeof(qd_dspark_config) <= QD_PLAN_MEMO);

static int scratch(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  ink_plan *w = calloc(1, sizeof *w);
  if (!w) {
    snprintf(error, size, "out of memory");
    return -1;
  }
  ink_graph *g = &w->g;
  int st = ink_config_load(&w->cfg, s->directory, o->chunk, error, size);
  // The most rows a verify step has: the pending ID plus copied or DSpark
  // drafts (src/inkling2.c decode_loop).
  uint32_t widths = o->batch_verify && o->copy_gram ? INK_COPY_LIMIT + 1u : 1u;
  if (!st && o->dspark) {
    memcpy(&w->sidecar, s->memo, sizeof w->sidecar); // left by weights()
    if (w->sidecar.hidden) {
      draft_state(&w->sidecar, o, p);
      w->drafter = (ink_drafter){.taps = w->sidecar.num_taps,
                                 .tap_visits = w->sidecar.tap_ids,
                                 .capture = no_capture,
                                 .commit = no_commit};
      g->drafter = &w->drafter;
      uint32_t trained = w->sidecar.block_size - 1u;
      uint32_t drafts = o->depth && o->depth < trained ? o->depth : trained;
      if (o->batch_verify && drafts + 1u > widths)
        widths = drafts + 1u;
    }
  }
  if (!st) {
    ink_graph_configure(g, &w->cfg);
    if (ink_graph_formats(g, s->checkpoint)) {
      snprintf(error, size, "%s: %s", s->directory, g->error);
      free(w);
      return -1;
    }
    g->capacity = o->capacity;
    g->kv_cache_q4 = o->nvfp4;
    g->io_ids = g->dummy = g->logits_buf = g->vocab_token = g->vocab_winners = g->vocab_seen =
        g->topk_p1_vals = g->topk_p1_ids = g->topk_p1_bad = g->topk_vals = g->topk_ids =
            g->topk_meta = QD_PLAN_HANDLE;
    g->scratch = qd_plan_pool(&w->counter, 1);
    // Prefill steps capture and commit the drafter's taps; verify steps
    // capture them when drafts are verified in batches.
    int prefill = g->drafter ? 1 | 2 : 0, verify = g->drafter && o->batch_verify;
    // The whole chunk's graph the engine builds when it opens, then the
    // verify widths prewarming builds at position 0.
    st = ink_graph_prime(g, o->chunk, w->ops, INK_MAX_OPS);
    for (uint32_t rows = 1; !st && rows <= (o->batch_verify ? INK_COPY_LIMIT + 1u : 1u); ++rows)
      st = step(w, 0, rows, 2, g->drafter ? 1 : 0);
    uint64_t first = 0, end = o->capacity;
    if (!st && o->prompt) {
      // One request: the prompt in chunks, then verify steps to the last
      // output ID. Which widths those steps take depends on the drafts, so
      // every width counts.
      int last = 0;
      for (uint32_t at = 0, rows; !st && (rows = qd_plan_chunk_rows(o, at, &last)); at += rows)
        st = step(w, at, rows, last, prefill);
      first = o->prompt;
      end = (uint64_t)o->prompt + o->tokens - 1;
    } else if (!st) {
      // Whole chunks from the start, and verify steps at every position.
      uint32_t rows = (uint32_t)qd_min64(o->chunk, o->capacity);
      st = walk(w, 0, rows, rows, o->capacity, 1, prefill);
    }
    for (uint32_t rows = 1; !st && rows <= widths; ++rows)
      st = walk(w, first, rows, 1, end, 2, verify);
    if (st)
      snprintf(error, size, "%s: %s", s->directory, g->error);
    else
      qd_plan_take_scratch(p, &g->scratch, &w->counter);
    qd_scratch_free(&g->scratch);
  }
  free(w);
  return st ? -1 : 0;
}

// What reading the largest image takes, freed before the reply. 0 without an encoder
// that Quench can use, in the checkpoint or beside a GGUF model.
static uint64_t media(const qd_plan_source *s, uint32_t hidden) {
  i2v_file f;
  char ignored[1];
  int companion = qd_gguf_known(s->directory); // as src/vision_adapter.c chooses
  if (companion ? i2v_open(&f, s->directory, ignored, 0)
                : !i2v_config(s->config) || i2v_from_checkpoint(&f, s->checkpoint, hidden))
    return 0;
  i2v_close(&f);
  size_t bytes[I2V_MEM_COUNT];
  uint64_t total = 0;
  i2v_sizes(QV_GROUPS, hidden, bytes);
  for (int i = 0; i < I2V_MEM_COUNT; ++i)
    total += qd_pg(bytes[i]);
  return total;
}

static int runtime(const qd_plan_source *s, const qd_plan_settings *o, qd_memory_plan *p,
                   char *error, size_t size) {
  const json_t *t = s->text, *loop = json_object_get(t, "loop_config");
  const json_t *local = json_object_get(t, "local_layer_ids");
  uint64_t layers = qd_plan_uint(t, "num_hidden_layers", 0),
           hidden = qd_plan_uint(t, "hidden_size", 0),
           nkv = qd_plan_uint(t, "num_key_value_heads", 0),
           hd = qd_plan_uint(t, "head_dim", 0),
           window = qd_plan_uint(t, "sliding_window_size", 0),
           vocab = qd_plan_uint(t, "unpadded_vocab_size", qd_plan_uint(t, "vocab_size", 0)),
           start = qd_plan_uint(loop, "core_start", 0),
           end = qd_plan_uint(loop, "core_end", 0),
           passes = qd_plan_uint(loop, "num_passes", 1);
  if (!layers || !hidden || !nkv || !hd || !vocab || end < start || end > layers) {
    snprintf(error, size, "%s: incomplete Inkling-2 text_config", s->directory);
    return -1;
  }
  uint64_t sliding = 0, global = 0, visits = 0;
  for (uint64_t l = 0; l < layers; ++l) {
    uint64_t repeats = l >= start && l < end ? passes : 1;
    visits += repeats;
    *(is_local(local, l) ? &sliding : &global) += repeats;
  }
  uint64_t c = o->capacity, rows = qd_max64(o->chunk, 8);
  uint64_t row = o->nvfp4 ? hd / 2 + hd / 8 : 2 * hd;
  uint64_t layer_kv = qd_pg(nkv * c * row);
  p->kv = 2 * global * layer_kv;
  p->per_position = 2 * global * nkv * row;
  p->largest_buffer = qd_max64(p->largest_buffer, layer_kv);
  // Sliding rings use the same heads and row as global layers (kv_row_bytes).
  uint64_t state = 2 * sliding * qd_pg(nkv * (window + rows) * row);
  state += 2 * visits * (qd_pg(12 * nkv * hd) + qd_pg(12 * hidden)); // short convs
  if (o->batch_verify)
    state += 2 * visits * (qd_pg(8 * 12 * nkv * hd) + qd_pg(8 * 12 * hidden));
  state += qd_pg(4 * rows) + qd_pg(8 * vocab * 2);
  p->media = media(s, (uint32_t)hidden);
  if (p->media) // the rows of the images in a chunk (src/inkling2.c place_images)
    state += qd_pg((uint64_t)o->chunk * hidden * 2);
  p->state = state + (1u << 20); // small buffers (measured residual)
  return scratch(s, o, p, error, size);
}

static int validate(const char *directory, char *error, size_t size) {
  ink_config *c = calloc(1, sizeof *c);
  const qd_provider_policy *pol = qd_provider_policy_for_arch(QD_ARCH_INKLING2);
  int st = !c ? (snprintf(error, size, "out of memory"), -1)
              : ink_config_load(c, directory, pol ? pol->default_chunk : 2048, error, size);
  // The kernels have to know the types of a GGUF file.
  ink_graph *g = st ? NULL : calloc(1, sizeof *g);
  qd_checkpoint *ck = g ? qd_checkpoint_open(directory, error, size) : NULL;
  if (g)
    ink_graph_configure(g, c);
  if (!st && (!ck || ink_graph_formats(g, ck))) {
    if (!g || g->error[0])
      snprintf(error, size, "%s", g ? g->error : "out of memory");
    st = -1;
  }
  qd_checkpoint_close(ck);
  free(g);
  free(c);
  return st;
}

const qd_family_planner qd_plan_inkling2 = {.weights = weights, .runtime = runtime, .validate = validate};
