// Nemotron-H architecture adapter (NemotronHForCausalLM, model_type
// nemotron_h): Mamba2 + GQA attention (no position encoding) + sigmoid-routed
// ReLU^2 MoE, MLX affine 4-bit weights. Implements qd_nemotron_h_adapter_ops
// over the shared Metal 4 runtime (stage_device.m), barrier planner
// (decode_graph.c) and safetensors loader (checkpoint*.c).
//
// Fixed-ID requests reset. Streamed requests optionally reuse live state,
// retry a prompt snapshot, or restore a byte-budgeted parked conversation.
// Forward equations follow mlx_lm/models/nemotron_h.py: every block is
// x + mixer(rmsnorm(x)), and attention has no RoPE.
#include "nemotron_h.h"
#include "verify_width.h"
#include "nemotron_h_graph.h"
#include "nemotron_h_park.h"

#include "adapter.h"
#include "affine_format.h"
#include "checkpoint.h"
#include "copy_draft.h"
#include "graph_cache.h"
#include "logit_sampler.h"
#include "model_plan.h"
#include "stage_device.h"
#include "turn_state.h"
#include "weights_bind.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NH_VARIANTS = 192 };

typedef struct {
  qd_engine_options options;
  nh_park_store park;
  qs_sampler *sampler;
  nh_graph g; // config, bound handles, scratch pool and error
  qd_weights *weights;
  qd_moe_map experts;
  qd_expert_store *store;
  int opened, failed;
  double bind_s, prewarm_s;

  uint64_t conv_bytes, ssm_bytes;
  uint32_t pos;

  // Copied drafts (options.copy_gram with BF16 KV): the proposer and the
  // prompt and consumed IDs it searches.
  qd_copier copier;
  uint32_t *history;

  qd_op *ops;
  qd_graph_cache cache;
  double gpu_seconds;

  double *chunk_s;
} nh_engine;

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


// ---- Weight lookup ---------------------------------------------------------

typedef struct {
  const char *name;
  uint32_t handle;
  uint8_t dtype;
  uint64_t bytes;
} w_entry;

static int cmp_w(const void *a, const void *b) {
  return strcmp(((const w_entry *)a)->name, ((const w_entry *)b)->name);
}

static const w_entry *find_w(const w_entry *t, uint32_t n, const char *name) {
  w_entry key = {.name = name};
  return bsearch(&key, t, n, sizeof *t, cmp_w);
}

static int need_w(nh_engine *e, const w_entry *t, uint32_t n, uint32_t *out,
                  const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  const w_entry *f = find_w(t, n, name);
  if (!f)
    return fail(e->g.error, sizeof e->g.error, "missing Nemotron-H tensor %s", name);
  *out = f->handle;
  return 0;
}

static const qd_tensor *find_ck(const qd_checkpoint *ck, const char *name) {
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (!strcmp(t->name, name))
      return t;
  }
  return NULL;
}

static int infer_format(nh_engine *e, const qd_tensor *w, uint32_t experts,
                        uint64_t n, uint64_t k, uint32_t *bits, uint32_t *group) {
  if (w->dtype >= QD_TYPE_GGML) {
    *bits = w->dtype;
    *group = 0;
    return 0;
  }
  if (w->dtype == QD_TYPE_BF16) {
    *bits = 0;
    *group = 0;
    return 0;
  }
  uint64_t elems = (experts ? (uint64_t)experts : 1ull) * n * k;
  if (w->dtype == QD_TYPE_U32 && elems && (w->bytes * 8ull) % elems == 0) {
    uint64_t b = (w->bytes * 8ull) / elems;
    if (b == 4 || b == 5 || b == 6 || b == 8) {
      *bits = (uint32_t)b;
      *group = 64u;
      return 0;
    }
  }
  return fail(e->g.error, sizeof e->g.error, "%s: unsupported matrix format", w->name);
}

// Bind a resident linear (MLX affine 4/5/6/8-bit, BF16, or packed GGML).
static int need_q4(nh_engine *e, const w_entry *t, uint32_t n, const qd_checkpoint *ck,
                   nh_q4 *p, uint32_t experts, const char *stem) {
  char name[256];
  snprintf(name, sizeof name, "%s.weight", stem);
  const qd_tensor *wt = find_ck(ck, name);
  if (!wt)
    return fail(e->g.error, sizeof e->g.error, "missing Nemotron-H tensor %s", name);
  if (infer_format(e, wt, experts, p->n, p->k, &p->bits, &p->group))
    return -1;
  if (need_w(e, t, n, &p->w, "%s.weight", stem))
    return -1;
  if (p->bits == 0 || p->bits >= QD_TYPE_GGML) {
    p->s = p->b = p->w;
    return 0;
  }
  return need_w(e, t, n, &p->s, "%s.scales", stem) ||
         need_w(e, t, n, &p->b, "%s.biases", stem);
}

// Convert F32 A_log to BF16 once at open time if a checkpoint stores it as F32.
static int bind_a_log(nh_engine *e, const w_entry *t, uint32_t n, uint32_t *out,
                      const char *name) {
  const w_entry *f = find_w(t, n, name);
  if (!f)
    return fail(e->g.error, sizeof e->g.error, "missing Nemotron-H tensor %s", name);
  if (f->dtype == QD_TYPE_BF16) {
    *out = f->handle;
    return 0;
  }
  if (f->dtype != QD_TYPE_F32 || f->bytes != (uint64_t)e->g.c.m_heads * 4ull)
    return fail(e->g.error, sizeof e->g.error, "%s: expected BF16 or F32 A_log", name);
  const float *src = stage_data(f->handle);
  int h = stage_buffer((size_t)e->g.c.m_heads * 2u);
  if (!src || h <= 0)
    return fail(e->g.error, sizeof e->g.error, "cannot convert %s to BF16", name);
  uint16_t *dst = stage_data((uint32_t)h);
  for (uint32_t i = 0; i < e->g.c.m_heads; ++i)
    dst[i] = qd_bf16_nearest(src[i]);
  *out = (uint32_t)h;
  return 0;
}

static int bind_roles(nh_engine *e, const qd_checkpoint *ck) {
  uint32_t n = qd_weights_count(e->weights);
  w_entry *t = malloc((size_t)(n ? n : 1) * sizeof *t);
  if (!t)
    return fail(e->g.error, sizeof e->g.error, "out of memory");
  for (uint32_t i = 0; i < n; ++i) {
    const qd_bound_tensor *b = qd_weights_tensor(e->weights, i);
    t[i] = (w_entry){b->name, b->handle, b->dtype, b->bytes};
  }
  qsort(t, n, sizeof *t, cmp_w);
  const nh_config *c = &e->g.c;
  const char *P = find_w(t, n, "language_model.backbone.norm_f.weight") ? "language_model." : "";
  nh_graph_shape(&e->g);
  char stem[192];
  int err = need_q4(e, t, n, ck, &e->g.embed, 0,
                    (snprintf(stem, sizeof stem, "%sbackbone.embeddings", P), stem)) ||
            need_q4(e, t, n, ck, &e->g.head, 0,
                    (snprintf(stem, sizeof stem, "%slm_head", P), stem)) ||
            need_w(e, t, n, &e->g.norm_f, "%sbackbone.norm_f.weight", P);
  uint32_t moe_idx = 0;
  for (uint32_t l = 0; l < c->layers && !err; ++l) {
    nh_layer *L = &e->g.layer[l];
#define STEM(s) (snprintf(stem, sizeof stem, "%sbackbone.layers.%u.mixer." s, P, l), stem)
    err = need_w(e, t, n, &L->norm, "%sbackbone.layers.%u.norm.weight", P, l);
    if (err)
      break;
    if (c->kind[l] == 'M') {
      err = need_q4(e, t, n, ck, &L->in_proj, 0, STEM("in_proj")) ||
            need_q4(e, t, n, ck, &L->out_proj, 0, STEM("out_proj")) ||
            need_w(e, t, n, &L->conv_w, "%s", STEM("conv1d.weight")) ||
            need_w(e, t, n, &L->conv_b, "%s", STEM("conv1d.bias")) ||
            bind_a_log(e, t, n, &L->a_log, STEM("A_log")) ||
            need_w(e, t, n, &L->d, "%s", STEM("D")) ||
            need_w(e, t, n, &L->dt_bias, "%s", STEM("dt_bias")) ||
            need_w(e, t, n, &L->gnorm, "%s", STEM("norm.weight"));
    } else if (c->kind[l] == '*') {
      err = need_q4(e, t, n, ck, &L->q, 0, STEM("q_proj")) ||
            need_q4(e, t, n, ck, &L->k, 0, STEM("k_proj")) ||
            need_q4(e, t, n, ck, &L->v, 0, STEM("v_proj")) ||
            need_q4(e, t, n, ck, &L->o, 0, STEM("o_proj"));
    } else {
      uint32_t el = nh_layer_experts(c, l);
      err = need_w(e, t, n, &L->gate_w, "%s", STEM("gate.weight")) ||
            need_w(e, t, n, &L->gate_bias, "%s",
                   STEM("gate.e_score_correction_bias")) ||
            (c->moe_latent && (need_q4(e, t, n, ck, &L->latent_down, 0, STEM("fc1_latent_proj")) ||
                               need_q4(e, t, n, ck, &L->latent_up, 0, STEM("fc2_latent_proj")))) ||
            need_q4(e, t, n, ck, &L->sh_up, 0, STEM("shared_experts.up_proj")) ||
            need_q4(e, t, n, ck, &L->sh_down, 0, STEM("shared_experts.down_proj"));
      if (!err && e->store) {
        const qd_tensor *w1 = find_ck(ck, STEM("switch_mlp.fc1.weight"));
        const qd_tensor *w2 = find_ck(ck, STEM("switch_mlp.fc2.weight"));
        if (!w1 || !w2) {
          err = fail(e->g.error, sizeof e->g.error, "missing Nemotron-H expert bank at layer %u", l);
        } else {
          err = infer_format(e, w1, el, L->fc1.n, L->fc1.k, &L->fc1.bits, &L->fc1.group) ||
                infer_format(e, w2, el, L->fc2.n, L->fc2.k, &L->fc2.bits, &L->fc2.group);
          if (!err) {
            qd_matrix m1 = {0}, m2 = {0};
            qd_moe_bind_2(e->store, &e->experts, moe_idx, &m1, &m2);
            L->fc1.w = m1.weight;
            L->fc1.s = m1.scales;
            L->fc1.b = m1.biases;
            L->fc2.w = m2.weight;
            L->fc2.s = m2.scales;
            L->fc2.b = m2.biases;
          }
        }
      } else if (!err) {
        err = need_q4(e, t, n, ck, &L->fc1, el, STEM("switch_mlp.fc1")) ||
              need_q4(e, t, n, ck, &L->fc2, el, STEM("switch_mlp.fc2"));
      }
      ++moe_idx;
    }
#undef STEM
  }
  free(t);
  return err ? -1 : 0;
}

static int keep_non_expert(const char *name) { return !qd_moe_is_expert_tensor(name); }

static int expert_buffer(void *context, uint64_t bytes, uint32_t *handle, void **data) {
  (void)context;
  int h = stage_buffer(bytes);
  if (h < 0)
    return -1;
  void *p = stage_data((uint32_t)h);
  if (!p)
    return -1;
  *handle = (uint32_t)h;
  *data = p;
  return 0;
}

static int open_experts(nh_engine *e, const qd_checkpoint *ck) {
  if (nh_moe_map(&e->g.c, ck, NULL, &e->experts, e->g.error, sizeof e->g.error))
    return -1;
  if (!e->experts.files.layers)
    return fail(e->g.error, sizeof e->g.error, "Nemotron-H checkpoint has no paged experts");
  qd_expert_host host = {.context = e, .buffer = expert_buffer};
  e->store = qd_expert_store_open(&e->experts.files, e->options.expert_bytes, &host,
                                  e->g.error, sizeof e->g.error);
  return e->store ? 0 : -1;
}

// ---- Buffers ---------------------------------------------------------------

static uint32_t zero_buf(nh_engine *e, size_t bytes) {
  int h = stage_buffer(bytes);
  if (h <= 0) {
    fail(e->g.error, sizeof e->g.error, "cannot allocate %zu-byte state buffer",
         bytes);
    return 0;
  }
  return (uint32_t)h;
}

static uint32_t kv_k_row_bytes(const nh_engine *e) {
  return qd_kv_k_row_bytes(e->options.kv_cache_q4, e->g.c.head_dim);
}
static uint32_t kv_v_row_bytes(const nh_engine *e) {
  return qd_kv_v_row_bytes(e->options.kv_cache_q4, e->g.c.head_dim);
}

static int alloc_state(nh_engine *e) {
  const nh_config *c = &e->g.c;
  e->conv_bytes = (uint64_t)(c->conv_kernel - 1) * nh_conv_dim(c) * 2u;
  e->ssm_bytes = (uint64_t)c->m_heads * c->m_head_dim * c->m_state * 4u;
  uint32_t k_row = kv_k_row_bytes(e), v_row = kv_v_row_bytes(e);
  size_t kv_k = (size_t)c->n_kv * e->options.capacity * k_row;
  size_t kv_v = (size_t)c->n_kv * e->options.capacity * v_row;
  nh_park_handles ph = {0};
  for (uint32_t l = 0; l < c->layers; ++l) {
    nh_layer *L = &e->g.layer[l];
    if (c->kind[l] == 'M') {
      if (!(L->conv_state = zero_buf(e, e->conv_bytes)) ||
          !(L->ssm_state = zero_buf(e, e->ssm_bytes)))
        return -1;
      ph.layers[l].conv_state = L->conv_state;
      ph.layers[l].ssm_state = L->ssm_state;
    } else if (c->kind[l] == '*') {
      if (!(L->k_cache = zero_buf(e, kv_k)) || !(L->v_cache = zero_buf(e, kv_v)))
        return -1;
      ph.layers[l].k_cache = L->k_cache;
      ph.layers[l].v_cache = L->v_cache;
    }
  }
  uint32_t blocks = (c->vocab + 255u) / 256u;
  // Copies keep each Mamba2 layer's state and inputs across a verify block,
  // and one logits row per verified ID.
  uint32_t vrows = e->copier.gram ? NH_VERIFY_ROWS : 1u;
  if (e->copier.gram) {
    for (uint32_t l = 0; l < c->layers; ++l) {
      nh_layer *L = &e->g.layer[l];
      if (c->kind[l] == 'M' &&
          (!(L->conv_save = zero_buf(e, e->conv_bytes)) ||
           !(L->ssm_save = zero_buf(e, e->ssm_bytes)) ||
           !(L->proj_save = zero_buf(e, (size_t)vrows * nh_in_proj(c) * 2u)) ||
           !(L->conv_out_save = zero_buf(e, (size_t)vrows * nh_conv_dim(c) * 2u))))
        return -1;
    }
    if (!(e->g.row_vals = zero_buf(e, (size_t)vrows * 64u * 4u)) ||
        !(e->g.row_ids = zero_buf(e, (size_t)vrows * 64u * 4u)) ||
        !(e->g.row_tokens = zero_buf(e, (size_t)vrows * 4u)))
      return -1;
    if (!(e->history = malloc((size_t)e->options.capacity * sizeof *e->history)))
      return fail(e->g.error, sizeof e->g.error, "out of memory");
  }
  uint32_t work = qd_work_rows(e->options.chunk, vrows, e->options.capacity);
  if (!(e->g.io_ids = zero_buf(e, (size_t)work * 4u)) ||
      !(e->g.dummy = zero_buf(e, 256)) ||
      !(e->g.logits = zero_buf(e, (size_t)vrows * c->vocab * 2u)) ||
      !(e->g.winners = zero_buf(e, (size_t)blocks * 4u)) ||
      !(e->g.token = zero_buf(e, 64)))
    return -1;
  ph.logits = e->g.logits;
  ph.token = e->g.token;
  nh_park_init_kv(&e->park, c, &ph, e->options.capacity, k_row, v_row,
                  e->options.park_count, e->options.park_bytes);
  e->ops = calloc(NH_MAX_OPS, sizeof *e->ops);
  e->chunk_s = malloc((e->options.capacity + 1u) * sizeof *e->chunk_s);
  if (!e->ops || !e->chunk_s)
    return fail(e->g.error, sizeof e->g.error, "out of memory");
  return 0;
}

static void reset_state(nh_engine *e) {
  nh_park_reset_state(&e->park, stage_data);
  e->pos = 0;
}

// ---- Scratch pool (src/scratch_pool.c) --------------------------------------

static int scratch_buffer(void *context, uint64_t bytes) {
  (void)context;
  return stage_buffer(bytes);
}



// ---- Saved graph variants (src/graph_cache.c) -------------------------------

static int run_split_ops(nh_engine *e, const qd_op *ops, uint32_t count) {
  const nh_graph *g = &e->g;
  uint32_t at = 0;
  for (uint32_t c = 0; c < g->cut_count; ++c) {
    uint32_t end = g->cuts[c];
    if (qd_graph_cache_run(&e->cache, ops + at, end - at, &e->gpu_seconds,
                           e->g.error, sizeof e->g.error))
      return -1;
    uint32_t ml = g->cut_layer[c];
    if (g->cut_is_step[c]) {
      uint32_t *ids = stage_data(g->expert_ids);
      if (!ids || qd_moe_load_step(e->store, &e->experts, ml, ids, g->cut_slots[c],
                                   e->g.error, sizeof e->g.error))
        return -1;
    } else {
      uint32_t *owner = stage_data(g->expert_owner);
      const uint32_t *runs = stage_data(g->expert_runs);
      if (!owner || !runs ||
          qd_moe_load_chunk(e->store, &e->experts, ml, owner, runs, g->cut_slots[c],
                            e->g.error, sizeof e->g.error))
        return -1;
    }
    at = end;
  }
  return qd_graph_cache_run(&e->cache, ops + at, count - at, &e->gpu_seconds,
                            e->g.error, sizeof e->g.error);
}

static int submit_ops(nh_engine *e, const qd_op *ops, uint32_t count) {
  if (e->store && e->g.cut_count)
    return run_split_ops(e, ops, count);
  return qd_graph_cache_run(&e->cache, ops, count, &e->gpu_seconds, e->g.error,
                            sizeof e->g.error);
}

// ---- Running ---------------------------------------------------------------

// Rows starting at e->pos; with want, the next ID (greedy) into *next.
static int run_rows(nh_engine *e, const uint32_t *ids, uint32_t rows, int want,
                    uint32_t *next) {
  uint32_t *dev = stage_data(e->g.io_ids);
  if (!dev)
    return fail(e->g.error, sizeof e->g.error, "unmapped io.ids");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  uint32_t count = 0;
  if (nh_graph_forward(&e->g, e->pos, rows, want, e->ops, NH_MAX_OPS, &count) ||
      submit_ops(e, e->ops, count))
    return -1;
  e->pos += rows;
  if (want) {
    uint32_t tok = *(const uint32_t *)stage_data(e->g.token);
    if (tok >= e->g.c.vocab)
      return fail(e->g.error, sizeof e->g.error, "nonfinite vocabulary logits");
    *next = tok;
  }
  return 0;
}

static int build_step(void *engine, uint32_t pos, qd_op *ops, uint32_t *count) {
  nh_engine *e = engine;
  return nh_graph_forward(&e->g, pos, 1, 1, ops, NH_MAX_OPS, count);
}

static int run_row_pipelined(nh_engine *e, uint32_t id, int has_next,
                             qd_step_pipeline *p, uint32_t *next) {
  if (stage_profiling() || e->store) {
    qd_step_discard(p);
    return run_rows(e, &id, 1, 1, next);
  }
  uint32_t *dev = stage_data(e->g.io_ids);
  if (!dev) {
    qd_step_discard(p);
    return fail(e->g.error, sizeof e->g.error, "unmapped io.ids");
  }
  dev[0] = id;
  if (qd_step_run(&e->cache, p, e->pos, has_next, build_step, e, e->ops, &e->gpu_seconds,
                  e->g.error, sizeof e->g.error))
    return -1;
  e->pos += 1u;
  uint32_t tok = *(const uint32_t *)stage_data(e->g.token);
  if (tok >= e->g.c.vocab) {
    qd_step_discard(p);
    return fail(e->g.error, sizeof e->g.error, "nonfinite vocabulary logits");
  }
  *next = tok;
  return 0;
}

static int check_request(nh_engine *e, const uint32_t *ids, uint32_t count,
                         uint32_t tokens) {
  if (e->failed)
    return fail(e->g.error, sizeof e->g.error, "an earlier request failed");
  if (!qd_request_fits(e->options.capacity, count, tokens))
    return fail(e->g.error, sizeof e->g.error, "request exceeds capacity %u",
                e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->g.c.vocab)
      return fail(e->g.error, sizeof e->g.error, "token ID outside vocabulary");
  return 0;
}

// Only prefill the unmatched suffix. Forced boundaries let the test driver
// compare against a fresh request with exactly the same prefill arithmetic.
// Returns 1 when q->prefill_progress cancels at a chunk boundary: the live
// history no longer matches the advanced SSM state, so it is dropped.
// Parked conversations are independent copies and survive.
static int prefill(nh_engine *e, const uint32_t *ids, uint32_t count,
                   const qd_engine_request *q, uint32_t *first, qd_engine_result *r) {
  int reuse = q && q->reuse;
  uint32_t disk_mark = 0;
  int use_disk = 0;
  if (reuse) {
    if (nh_park_resume(&e->park, stage_data, q->ids, q->count, r))
      return fail(e->g.error, sizeof e->g.error, "cannot allocate Nemotron prompt snapshot");
    if (!r->reused && q->early_mark && !q->split_count && e->park.disk.store &&
        q->count > e->options.chunk) {
      uint32_t limit = q->count - 1u < 12288u ? q->count - 1u : 12288u;
      disk_mark = (limit / e->options.chunk) * e->options.chunk;
      use_disk = disk_mark > 0;
      if (use_disk) {
        double tp = now();
        uint32_t got = nh_park_disk_resume(&e->park, stage_data, ids, disk_mark,
                                           e->options.chunk);
        if (got) {
          r->reused = got;
          if (got > r->shared)
            r->shared = got;
          r->reuse_source = QD_REUSE_PREFIX_DISK;
        }
        r->park_s += now() - tp;
      }
    }
    e->pos = r->reused;
  } else {
    nh_park_clear_live(&e->park);
  }
  if (!r->reused) {
    double t = now();
    reset_state(e);
    r->reset_s = now() - t;
  }
  if (e->pos == count)
    *first = *(const uint32_t *)stage_data(e->g.token);
  while (e->pos < count) {
    uint32_t end = e->pos + e->options.chunk;
    if (end > count)
      end = count;
    for (uint32_t i = 0; q && i < q->split_count; ++i)
      if (q->splits[i] > e->pos && q->splits[i] < end)
        end = q->splits[i];
    double tc = now();
    if (run_rows(e, ids + e->pos, end - e->pos, end == count, first))
      return -1;
    e->chunk_s[r->chunks++] = now() - tc;
    int cancelled = e->pos < count && q && q->prefill_progress &&
                    q->prefill_progress(q->context, e->pos, count);
    if (!cancelled && use_disk && e->pos == disk_mark) {
      double tp = now();
      nh_park_disk_save(&e->park, stage_data, ids, e->pos, e->options.chunk);
      r->park_s += now() - tp;
    }
    if (cancelled) {
      r->chunk_seconds = e->chunk_s;
      nh_park_clear_live(&e->park);
      return 1;
    }
  }
  r->chunk_seconds = e->chunk_s;
  if (reuse)
    nh_park_save_prompt(&e->park, stage_data, ids, count, r->reused);
  return 0;
}

static void finish_result(const nh_engine *e, qd_engine_result *r) {
  r->variants = qd_graph_cache_count(&e->cache);
  r->evictions = (uint32_t)e->cache.evictions;
  r->scratch_bytes = e->g.scratch.bytes;
}

static int is_stop(const uint32_t *stops, uint32_t count, uint32_t id) {
  for (uint32_t i = 0; i < count; ++i)
    if (stops[i] == id)
      return 1;
  return 0;
}

// ---- Copied drafts -----------------------------------------------------------

// rows IDs from e->pos in one forward with every row's logits and ID.
static int run_verify(nh_engine *e, const uint32_t *ids, uint32_t rows) {
  uint32_t *dev = stage_data(e->g.io_ids);
  if (!dev)
    return fail(e->g.error, sizeof e->g.error, "unmapped io.ids");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  uint32_t count = 0;
  if (nh_graph_forward(&e->g, e->pos, rows, NH_VERIFY, e->ops, NH_MAX_OPS, &count) ||
      submit_ops(e, e->ops, count))
    return -1;
  e->pos += rows;
  return 0;
}

// Keep the first keep rows of the verify block that started at start.
static int run_rollback(nh_engine *e, uint32_t start, uint32_t keep) {
  uint32_t count = 0;
  if (nh_graph_rollback(&e->g, keep, e->ops, NH_MAX_OPS, &count) ||
      submit_ops(e, e->ops, count))
    return -1;
  e->pos = start + keep;
  return 0;
}

// Drafts the block at start can verify exactly: the split-K attention takes
// its partition count from the block's last position, so every row must fall
// in the partition range of a one-row step at its own position.
static uint32_t exact_drafts(const nh_engine *e, uint32_t start, uint32_t drafts) {
  uint32_t parts = nh_graph_parts(&e->g, start, 1);
  if (!parts)
    return 0;
  while (drafts && nh_graph_parts(&e->g, start, drafts + 1u) != parts)
    --drafts;
  return drafts;
}

// Decode after the prefill (first: its greedy ID) with copied drafts. Each
// step forwards the last ID plus the IDs that followed the latest earlier
// match of the last copy_gram IDs. Row r's logits are those a one-row step
// would see after the block's first r + 1 IDs, so greedy picks and seeded
// draws (one per emitted ID, in order) equal plain decoding's. A rejected
// row restores the Mamba2 state to the accepted rows (run_rollback). out,
// when set, receives the emitted IDs; q->emit may replace an ID, which then
// ends the block like a rejection. With q->reuse every consumed ID joins
// the live history, as in plain decoding.
static int pause_turn(nh_engine *e, const qd_engine_request *q,
                      const uint32_t *prompt_ids, uint32_t prompt_count,
                      const uint32_t *gen_ids, uint32_t gen_count,
                      uint32_t max_tokens, const uint32_t *stops,
                      uint32_t stop_count, int sample,
                      const qd_engine_sampling *samp, double first_id_s,
                      double decode_gpu_s, const qd_engine_result *r) {
  if (!q->preempt_check || !q->turn_out || *q->turn_out ||
      stop_count > QD_TURN_MAX_STOPS)
    return 0;
  size_t dev_bytes = nh_park_turn_bytes(&e->park, e->pos);
  uint64_t est = (uint64_t)sizeof(qd_turn_state) +
                 ((uint64_t)prompt_count + gen_count) * sizeof(uint32_t) +
                 dev_bytes;
  if (q->turn_max_bytes && est > q->turn_max_bytes)
    return 0;
  qd_turn_state *ts = qd_turn_state_new();
  if (!ts)
    return -1;
  uint8_t *dev = dev_bytes ? malloc(dev_bytes) : NULL;
  if ((dev_bytes && !dev) ||
      qd_turn_state_set_ids(ts, prompt_ids, prompt_count, gen_ids, gen_count)) {
    free(dev);
    qd_turn_state_free(ts);
    return -1;
  }
  if (dev_bytes)
    nh_park_turn_transfer(&e->park, stage_data, dev, e->pos, 0);
  ts->arch = QD_ARCH_NEMOTRON_H;
  ts->capacity = e->options.capacity;
  ts->pos = e->pos;
  ts->pending_id = gen_ids[gen_count - 1u];
  ts->max_tokens = max_tokens;
  ts->stop_count = stop_count;
  if (stop_count)
    memcpy(ts->stops, stops, (size_t)stop_count * sizeof *stops);
  ts->has_sampling = sample;
  if (sample && samp)
    ts->sampling = *samp;
  ts->sampler_rng = sample ? qs_rng(e->sampler) : 0;
  ts->copy_misses = e->copier.misses;
  ts->copy_pause = e->copier.pause;
  ts->reuse = (uint32_t)q->reuse;
  memcpy(ts->stats_mtp, r->mtp, sizeof ts->stats_mtp);
  memcpy(ts->stats_copy, r->copy, sizeof ts->stats_copy);
  ts->first_id_s = first_id_s;
  ts->decode_gpu_s = decode_gpu_s;
  ts->device_state = dev;
  ts->device_bytes = dev_bytes;
  nh_history *live = &e->park.live;
  if (live->prompt == prompt_count && live->length >= prompt_count &&
      !memcmp(live->ids, ts->ids, (size_t)prompt_count * sizeof *ts->ids))
    qd_turn_state_mark(ts, q->turn_max_bytes, prompt_count, e->park.rolling_bytes,
                       &live->mark);
  nh_park_clear_live(&e->park);
  *q->turn_out = ts;
  return 1;
}

static int copy_decode(nh_engine *e, const qd_engine_request *q, uint32_t first,
                       uint32_t *out, int sample, double start,
                       const qd_turn_state *resume, qd_engine_result *r) {
  uint32_t V = e->g.c.vocab, *h = e->history;
  uint32_t prompt_count = resume ? resume->prompt_count : q->count;
  uint32_t max_tokens = resume ? resume->max_tokens : q->max_tokens;
  uint32_t stop_count = resume ? resume->stop_count : q->stop_count;
  const uint32_t *stops = resume ? resume->stops : q->stops;
  const qd_engine_sampling *samp = resume ? &resume->sampling : q->sampling;
  uint32_t n = prompt_count;
  uint32_t block[NH_VERIFY_ROWS] = {0}, drafts = 0, row = 0, block_start = 0;
  int verified = 0;
  uint32_t i = 0, id = first;
  double first_at = now(), gpu0 = e->gpu_seconds;
  double gpu_base = 0;
  qd_step_pipeline pipe = {0};
  if (resume) {
    memcpy(h, resume->ids,
           ((size_t)prompt_count + resume->generated) * sizeof *h);
    n = prompt_count + resume->generated;
    e->pos = resume->pos;
    e->copier.misses = resume->copy_misses;
    e->copier.pause = resume->copy_pause;
    memcpy(r->mtp, resume->stats_mtp, sizeof r->mtp);
    memcpy(r->copy, resume->stats_copy, sizeof r->copy);
    r->first_id_s = resume->first_id_s;
    r->generated = resume->generated;
    gpu_base = resume->decode_gpu_s;
    i = resume->generated - 1u;
    id = resume->pending_id;
    goto next_block;
  }
  memcpy(h, q->ids, (size_t)prompt_count * sizeof *h);
  e->copier.misses = e->copier.pause = 0;
  for (; i < max_tokens; ++i) {
    const uint16_t *logits = (const uint16_t *)stage_data(e->g.logits) +
                             (size_t)(verified ? row : 0) * V;
    if (sample) {
      int64_t choice = qs_draw(e->sampler, logits, NULL);
      if (choice < 0) {
        qd_step_discard(&pipe);
        return fail(e->g.error, sizeof e->g.error, "no finite sampling candidates");
      }
      id = (uint32_t)choice;
    } else {
      id = !i ? first
              : verified ? ((const uint32_t *)stage_data(e->g.row_tokens))[row]
                         : *(const uint32_t *)stage_data(e->g.token);
    }
    id = qs_hold(q->constraint, id, logits, V, sample ? e->sampler : NULL);
    if (id >= V) {
      qd_step_discard(&pipe);
      return fail(e->g.error, sizeof e->g.error, "nonfinite vocabulary logits");
    }
    if (!i) {
      first_at = now();
      r->first_id_s = first_at - start;
    }
    if (out)
      out[i] = id;
    uint32_t emitted = id;
    int stop = is_stop(stops, stop_count, id);
    if (q->emit && q->emit(q->context, &emitted, 1))
      stop = 1;
    id = emitted; // emit may replace the last ID
    r->generated = i + 1;
    int accepted = verified && row < drafts && id == block[row + 1];
    if (accepted) {
      ++r->mtp[1];
      ++r->copy[2];
    }
    if (stop || i + 1 == max_tokens) {
      qd_step_discard(&pipe);
      // Leave the state after the consumed IDs and the last ID's logits and
      // greedy ID in row 0 (what parking keeps), as plain decoding does.
      if (verified && drafts > row && run_rollback(e, block_start, row + 1))
        return -1;
      if (verified) {
        uint16_t *all = stage_data(e->g.logits);
        memmove(all, all + (size_t)row * V, (size_t)V * sizeof *all);
        *(uint32_t *)stage_data(e->g.token) =
            ((const uint32_t *)stage_data(e->g.row_tokens))[row];
      }
      break;
    }
    if (id >= V) {
      qd_step_discard(&pipe);
      return fail(e->g.error, sizeof e->g.error, "replacement token outside vocabulary");
    }
    if (sample)
      qs_record(e->sampler, id);
    if (q->reuse)
      nh_park_push_live(&e->park, id);
    h[n++] = id;
    if (accepted) {
      ++row; // this ID was the block's row + 1 input: already consumed
      continue;
    }
    if (verified) {
      qd_step_discard(&pipe);
      qd_copy_observe(&e->copier, drafts, row);
      if (drafts > row && run_rollback(e, block_start, row + 1))
        return -1;
    }
    if (q->preempt_check && q->turn_out && q->preempt_check(q->context, i + 1)) {
      qd_step_discard(&pipe);
      int ps = pause_turn(e, q, h, prompt_count, h + prompt_count, i + 1,
                          max_tokens, stops, stop_count, sample, samp,
                          r->first_id_s, gpu_base + (e->gpu_seconds - gpu0), r);
      if (ps < 0)
        return -1;
      if (ps > 0)
        break;
    }
  next_block:
    block[0] = id;
    drafts = qd_copy_propose(&e->copier, h, n, max_tokens - i - 1, block + 1);
    if (drafts > NH_VERIFY_ROWS - 1u)
      drafts = NH_VERIFY_ROWS - 1u;
    drafts = exact_drafts(e, e->pos, drafts);
    block_start = e->pos;
    row = 0;
    ++r->mtp[2];
    if (drafts) {
      qd_step_discard(&pipe);
      ++r->copy[0];
      r->copy[1] += drafts;
      r->mtp[0] += drafts;
      ++r->mtp[3];
      if (run_verify(e, block, drafts + 1))
        return -1;
      verified = 1;
    } else {
      uint32_t next;
      if (run_row_pipelined(e, block[0], i + 2u < max_tokens, &pipe, &next))
        return -1;
      verified = 0;
    }
  }
  qd_step_discard(&pipe);
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = gpu_base + (e->gpu_seconds - gpu0);
  return 0;
}

static int nh_generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                       uint32_t tokens, uint32_t *out, qd_engine_result *r) {
  nh_engine *e = (nh_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  if (check_request(e, ids, count, tokens))
    return -1;
  e->failed = 1;
  double start = now();
  if (prefill(e, ids, count, NULL, &out[0], r))
    return -1;
  if (e->copier.gram) {
    qd_engine_request req = {.ids = ids, .count = count, .max_tokens = tokens};
    if (copy_decode(e, &req, out[0], out, 0, start, NULL, r))
      return -1;
    finish_result(e, r);
    e->failed = 0;
    return 0;
  }
  double first_at = now();
  r->first_id_s = first_at - start;
  double gpu0 = e->gpu_seconds;
  qd_step_pipeline pipe = {0};
  for (uint32_t n = 1; n < tokens; ++n)
    if (run_row_pipelined(e, out[n - 1], n + 1u < tokens, &pipe, &out[n]))
      return -1;
  qd_step_discard(&pipe);
  r->generated = tokens;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  finish_result(e, r);
  e->failed = 0;
  return 0;
}

// Streamed greedy or seeded draws.
static int nh_stream(qd_adapter *a, const qd_engine_request *q,
                     qd_engine_result *r) {
  nh_engine *e = (nh_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->reuse_source = QD_REUSE_NONE;
  if (q->turn_out)
    *q->turn_out = NULL;
  const qd_turn_state *ts = q->resume_turn;
  if (ts) {
    if (e->failed ||
        qd_turn_state_validate(ts, QD_ARCH_NEMOTRON_H, e->options.capacity,
                               e->g.c.vocab))
      return fail(e->g.error, sizeof e->g.error, "invalid Nemotron-H turn state");
    size_t need_dev = nh_park_turn_bytes(&e->park, ts->pos);
    if (ts->device_bytes != need_dev)
      return fail(e->g.error, sizeof e->g.error, "Nemotron-H turn state size mismatch");
    int sample = ts->has_sampling;
    if (sample && qs_restore(&e->sampler, e->g.c.vocab, &ts->sampling,
                             ts->sampler_rng, ts->ids, ts->prompt_count,
                             ts->generated))
      return fail(e->g.error, sizeof e->g.error, "cannot restore Nemotron-H sampler");
    e->failed = 1;
    nh_park_clear_live(&e->park);
    nh_park_turn_transfer(&e->park, stage_data, ts->device_state, ts->pos, 1);
    if (q->reuse && ts->reuse) {
      nh_park_adopt(&e->park, ts->ids, ts->prompt_count + ts->generated);
      if (e->park.live.length)
        e->park.live.prompt = qd_turn_mark_restore(&q->resume_turn->prompt,
                                                   &e->park.live.mark, e->park.rolling_bytes);
    }
    e->pos = ts->pos;
    if (e->copier.gram) {
      if (copy_decode(e, q, ts->pending_id, NULL, sample, now(), ts, r))
        return -1;
      finish_result(e, r);
      e->failed = 0;
      return 0;
    }
    uint32_t id = ts->pending_id, n = ts->generated;
    double first_at = now(), gpu0 = e->gpu_seconds, gpu_base = ts->decode_gpu_s;
    r->first_id_s = ts->first_id_s;
    uint32_t *hist = NULL;
    size_t hlen = (size_t)ts->prompt_count + ts->generated;
    if (q->preempt_check && q->turn_out) {
      hist = malloc((size_t)(ts->prompt_count + ts->max_tokens) * sizeof *hist);
      if (!hist)
        return fail(e->g.error, sizeof e->g.error, "out of memory");
      memcpy(hist, ts->ids, hlen * sizeof *hist);
    }
    for (;;) {
      if (run_rows(e, &id, 1, 1, &id)) {
        free(hist);
        return -1;
      }
      if (sample) {
        int64_t choice = qs_draw(e->sampler, stage_data(e->g.logits), NULL);
        if (choice < 0) {
          free(hist);
          return fail(e->g.error, sizeof e->g.error, "no finite sampling candidates");
        }
        id = (uint32_t)choice;
      }
      id = qs_hold(q->constraint, id, stage_data(e->g.logits), e->g.c.vocab,
                   sample ? e->sampler : NULL);
      if (id >= e->g.c.vocab) {
        free(hist);
        return fail(e->g.error, sizeof e->g.error, "no ID may come next");
      }
      ++n;
      uint32_t emitted = id;
      int stop = is_stop(ts->stops, ts->stop_count, id);
      if (q->emit && q->emit(q->context, &emitted, 1))
        stop = 1;
      id = emitted;
      if (stop || n >= ts->max_tokens)
        break;
      if (id >= e->g.c.vocab) {
        free(hist);
        return fail(e->g.error, sizeof e->g.error, "replacement token outside vocabulary");
      }
      if (sample)
        qs_record(e->sampler, id);
      if (q->reuse)
        nh_park_push_live(&e->park, id);
      if (hist)
        hist[hlen++] = id;
      if (hist && q->preempt_check(q->context, n)) {
        int ps = pause_turn(e, q, hist, ts->prompt_count,
                            hist + ts->prompt_count, n, ts->max_tokens,
                            ts->stops, ts->stop_count, sample, &ts->sampling,
                            r->first_id_s, gpu_base + (e->gpu_seconds - gpu0), r);
        if (ps < 0) {
          free(hist);
          return -1;
        }
        if (ps > 0)
          break;
      }
    }
    free(hist);
    r->generated = n;
    r->decode_wall_s = now() - first_at;
    r->decode_gpu_s = gpu_base + (e->gpu_seconds - gpu0);
    finish_result(e, r);
    e->failed = 0;
    return 0;
  }
  int sample = q->sampling && q->sampling->temperature > 0.f;
  if (sample && qs_begin(&e->sampler, e->g.c.vocab, q->sampling, q->ids, q->count))
    return fail(e->g.error, sizeof e->g.error, "invalid sampling parameters or allocation failure");
  if (check_request(e, q->ids, q->count, q->max_tokens))
    return -1;
  e->failed = 1;
  double start = now();
  uint32_t id = 0, n = 0;
  int status = prefill(e, q->ids, q->count, q, &id, r);
  if (status < 0)
    return -1;
  if (status) {
    finish_result(e, r);
    e->failed = 0;
    return 0;
  }
  if (e->copier.gram) {
    if (copy_decode(e, q, id, NULL, sample, start, NULL, r))
      return -1;
    finish_result(e, r);
    e->failed = 0;
    return 0;
  }
  uint32_t *hist = NULL;
  if (q->preempt_check && q->turn_out) {
    hist = malloc((size_t)(q->count + q->max_tokens) * sizeof *hist);
    if (!hist)
      return fail(e->g.error, sizeof e->g.error, "out of memory");
    memcpy(hist, q->ids, (size_t)q->count * sizeof *hist);
  }
  double first_at = 0;
  double gpu0 = e->gpu_seconds;
  qd_step_pipeline pipe = {0};
  for (;;) {
    if (sample) {
      int64_t choice = qs_draw(e->sampler, stage_data(e->g.logits), NULL);
      if (choice < 0) {
        qd_step_discard(&pipe);
        free(hist);
        return fail(e->g.error, sizeof e->g.error, "no finite sampling candidates");
      }
      id = (uint32_t)choice;
    }
    id = qs_hold(q->constraint, id, stage_data(e->g.logits), e->g.c.vocab,
                 sample ? e->sampler : NULL);
    if (id >= e->g.c.vocab) {
      qd_step_discard(&pipe);
      free(hist);
      return fail(e->g.error, sizeof e->g.error, "no ID may come next");
    }
    if (!n) {
      first_at = now();
      r->first_id_s = first_at - start;
    }
    ++n;
    uint32_t emitted = id;
    int stop = is_stop(q->stops, q->stop_count, id);
    if (q->emit && q->emit(q->context, &emitted, 1))
      stop = 1;
    if (emitted != id) // emit may replace the last ID
      id = emitted;
    if (stop || n >= q->max_tokens) {
      qd_step_discard(&pipe);
      break;
    }
    if (id >= e->g.c.vocab) {
      qd_step_discard(&pipe);
      free(hist);
      return fail(e->g.error, sizeof e->g.error, "replacement token outside vocabulary");
    }
    if (sample)
      qs_record(e->sampler, id);
    if (hist)
      hist[q->count + n - 1u] = id;
    if (hist && q->preempt_check(q->context, n)) {
      qd_step_discard(&pipe);
      int ps = pause_turn(e, q, hist, q->count, hist + q->count, n,
                          q->max_tokens, q->stops, q->stop_count, sample,
                          q->sampling, r->first_id_s, e->gpu_seconds - gpu0, r);
      if (ps < 0) {
        free(hist);
        return -1;
      }
      if (ps > 0)
        break;
    }
    if (q->reuse)
      nh_park_push_live(&e->park, id);
    if (run_row_pipelined(e, id, n + 1u < q->max_tokens, &pipe, &id)) {
      qd_step_discard(&pipe);
      free(hist);
      return -1;
    }
  }
  qd_step_discard(&pipe);
  free(hist);
  r->generated = n;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  finish_result(e, r);
  e->failed = 0;
  return 0;
}

// ---- Lifecycle -------------------------------------------------------------

static const char *const nh_kernels[] = {
    "nh_embed_q4", "nh_rmsnorm", "nh_add", "nh_add_norm", "nh_relu2", "nh_conv", "nh_ssm",
    "nh_gated_norm", "nh_kv_append", "nh_attn_decode", "kv_decode_reduce_d128", "nh_moe_route", "nh_moe_fc1", "nh_moe_fc2",
    "nh_moe_plan", "nh_moe_pack", "nh_moe_combine",
    "ink_affine_q4_r1", "ink_affine_q4_r2", "ink_affine_q4_r3",
    "ink_affine_q4_r4", "ink_affine_q4_r5", "ink_affine_q4_r6",
    "ink_affine_q4_r7", "ink_affine_q4_r8", "affine_staged_q4",
    "kv_append_q4_d128", "kv_append_q8_d128", "kv_append_k8v4_d128",
    "kv_flash_prefill_d128_bf16", "kv_flash_prefill_d128_q4",
    "kv_flash_prefill_d128_q8", "kv_flash_prefill_d128_k8v4",
    "kv_decode_stream_d128_q8", "kv_decode_stream_d128_k8v4",
    "vocab_argmax", "vocab_argmax_rows_p1",
    "vocab_argmax_rows_p2", "ink_copy_bf16",
};

static void nh_close(qd_adapter *a) {
  nh_engine *e = (nh_engine *)a;
  if (!e)
    return;
  qs_close(e->sampler);
  qd_copy_free(&e->copier);
  free(e->history);
  nh_park_free(&e->park);
  qd_expert_store_close(e->store);
  qd_moe_map_free(&e->experts);
  qd_weights_free(e->weights);
  if (e->opened)
    stage_close();
  qd_scratch_free(&e->g.scratch);
  qd_graph_cache_free(&e->cache);
  free(e->ops);
  free(e->chunk_s);
  free(e);
}

static qd_adapter *nh_open(const char *directory, const char *metallib,
                           const qd_engine_options *options, char *error,
                           size_t error_size) {
  if (options->depth) {
    fail(error, error_size,
         "Nemotron-H: this checkpoint ships no MTP tensors (use --mtp 0)");
    return NULL;
  }
  // Copied drafts are the only drafts: they need batched verification.
  if (options->dflash_dir || options->vocab_limit ||
      !!options->batch_verify != !!options->copy_gram || options->copy_gram > 64 ||
      options->copy_limit > QD_ENGINE_COPY_LIMIT || (!options->copy_gram && options->copy_limit)) {
    fail(error, error_size,
         "Nemotron-H: DFlash is not implemented; copied drafts need batched verification");
    return NULL;
  }
  int disk = options->prefix_dir && *options->prefix_dir;
  if (disk != !!options->prefix_bytes ||
      (disk && (!options->park_count || !options->park_bytes))) {
    fail(error, error_size,
         "Nemotron-H disk prefix reuse requires a directory, a disk budget and host parking");
    return NULL;
  }
  uint8_t disk_key[32] = {0};
  if (disk && nh_park_disk_key(directory, metallib, options->kv_cache_q4,
                               options->capacity ? options->capacity : 32768u,
                               (options->chunk && options->chunk <= QD_MAX_CHUNK) ? options->chunk : 512u,
                               disk_key)) {
    fail(error, error_size, "cannot identify files for Nemotron-H disk prefix reuse");
    return NULL;
  }
  nh_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  e->options = *options;
  if (!e->options.chunk || e->options.chunk > QD_MAX_CHUNK)
    e->options.chunk = 512;
  if (!e->options.capacity || e->options.capacity > QD_ENGINE_MAX_CAPACITY)
    e->options.capacity = 32768;
  // A verify block must match one-row steps exactly: the NVFP4 KV path
  // attends through the prefill kernel, which is not checked for that, so it
  // decodes plainly.
  e->copier.gram = options->kv_cache_q4 ? 0 : options->copy_gram;
  e->copier.limit = options->copy_limit ? options->copy_limit : QD_ENGINE_COPY_LIMIT;
  e->g.capacity = e->options.capacity;
  e->g.kv_cache_q4 = e->options.kv_cache_q4;
  e->g.scratch.create = scratch_buffer;
  e->g.scratch.lowest_handle = 1;
  e->g.scratch.limit = e->options.scratch_limit ? e->options.scratch_limit
                                              : QD_ENGINE_SCRATCH_LIMIT;
  if (qd_ops_register() || qd_affine_register() ||
      qd_graph_cache_init(&e->cache, options->variant_limit ? options->variant_limit : NH_VARIANTS)) {
    fail(error, error_size, "out of memory");
    nh_close((qd_adapter *)e);
    return NULL;
  }

  // Config and every tensor role, from the headers, before Metal opens.
  nh_manifest m;
  if (nh_config_load(directory, &e->g.c, e->g.error, sizeof e->g.error) ||
      nh_manifest_check(directory, &e->g.c, &m, e->g.error, sizeof e->g.error) ||
      (stage_open(metallib)
           ? fail(e->g.error, sizeof e->g.error, "%s", stage_open_error())
           : (e->opened = 1, 0))) {
    fail(error, error_size, "%s", e->g.error);
    nh_close((qd_adapter *)e);
    return NULL;
  }
  double t0 = now();
  qd_checkpoint *ck = qd_checkpoint_open(directory, e->g.error, sizeof e->g.error);
  int split = e->options.expert_bytes && e->options.expert_bytes != QD_EXPERTS_ALL &&
              e->g.c.n_moe != 0;
  e->g.split = split;
  int bind_err = !ck || (split && open_experts(e, ck));
  if (!bind_err) {
    e->weights = e->store
                     ? qd_weights_bind_selected(ck, QD_BACKBONE, keep_non_expert,
                                                e->g.error, sizeof e->g.error)
                     : e->g.c.gguf
                           ? qd_weights_bind_packed(ck, QD_BACKBONE, e->g.error,
                                                    sizeof e->g.error)
                           : qd_weights_bind(directory, QD_BACKBONE, e->g.error,
                                             sizeof e->g.error);
    bind_err = !e->weights || bind_roles(e, ck) || alloc_state(e);
  }
  qd_checkpoint_close(ck);
  if (bind_err) {
    fail(error, error_size, "%s", e->g.error);
    nh_close((qd_adapter *)e);
    return NULL;
  }
  e->bind_s = now() - t0;
  if (disk) {
    uint8_t check[32];
    if (nh_park_disk_key(directory, metallib, options->kv_cache_q4,
                         e->options.capacity, e->options.chunk, check) ||
        memcmp(check, disk_key, sizeof check)) {
      fail(error, error_size, "cannot establish a stable Nemotron-H prefix cache");
      nh_close((qd_adapter *)e);
      return NULL;
    }
    if (nh_park_disk_open(&e->park, options->prefix_dir, options->prefix_bytes,
                          disk_key, error, error_size)) {
      nh_close((qd_adapter *)e);
      return NULL;
    }
  }
  // The whole chunk's graph, built and not run, takes the scratch every later
  // graph runs in (src/scratch_pool.h).
  if (nh_graph_prime(&e->g, e->options.chunk, e->copier.gram != 0, e->ops, NH_MAX_OPS)) {
    fail(error, error_size, "%s", e->g.error);
    nh_close((qd_adapter *)e);
    return NULL;
  }
  if (e->options.prewarm) {
    double tp = now();
    const char *names[128];
    size_t n = 0;
    for (size_t i = 0; i < sizeof nh_kernels / sizeof *nh_kernels && n < 128; ++i)
      names[n++] = nh_kernels[i];
    uint32_t sc = 0;
    if (!nh_graph_forward(&e->g, 0, 1, 1, e->ops, NH_MAX_OPS, &sc))
      for (uint32_t i = 0; i < sc && n < 128; ++i) {
        int dup = 0;
        for (size_t j = 0; j < n && !dup; ++j)
          dup = !strcmp(names[j], e->ops[i].kernel);
        if (!dup)
          names[n++] = e->ops[i].kernel;
      }
    if (!nh_graph_forward(&e->g, 0, e->options.chunk < e->g.capacity ? e->options.chunk : e->g.capacity,
                          1, e->ops, NH_MAX_OPS, &sc))
      for (uint32_t i = 0; i < sc && n < 128; ++i) {
        int dup = 0;
        for (size_t j = 0; j < n && !dup; ++j)
          dup = !strcmp(names[j], e->ops[i].kernel);
        if (!dup)
          names[n++] = e->ops[i].kernel;
      }
    if (stage_compile_pipelines(names, n) ||
        stage_warm_residency() < 0) {
      fail(error, error_size, "cannot compile Nemotron-H pipelines");
      nh_close((qd_adapter *)e);
      return NULL;
    }
    e->prewarm_s = now() - tp;
  }
  return (qd_adapter *)e;
}

static uint32_t nh_capacity(const qd_adapter *a) {
  return ((const nh_engine *)a)->options.capacity;
}
static double nh_warm(qd_adapter *a) { return a ? stage_warm_residency() : -1.0; }
static const char *nh_error(const qd_adapter *a) {
  return ((const nh_engine *)a)->g.error;
}
// The last step's row. A verify block leaves one row per ID, so there is no single one.
static const uint16_t *nh_logits(const qd_adapter *a, uint32_t *count) {
  const nh_engine *e = (const nh_engine *)a;
  if (count)
    *count = e->g.c.vocab;
  return e->copier.gram ? NULL : stage_data(e->g.logits);
}
static const char *nh_draft_mode(const qd_adapter *a) {
  return ((const nh_engine *)a)->copier.gram ? "copy" : "plain";
}

static uint32_t nh_shed(qd_adapter *a, int level, uint64_t *freed) {
  return nh_park_shed(&((nh_engine *)a)->park, level, freed);
}

const qd_adapter_ops qd_nemotron_h_adapter_ops = {
    .arch = QD_ARCH_NEMOTRON_H,
    .name = "nemotron_h",
    .open = nh_open,
    .close = nh_close,
    .generate = nh_generate,
    .stream = nh_stream,
    .capacity = nh_capacity,
    .warm = nh_warm,
    .error = nh_error,
    .logits = nh_logits,
    .draft_mode = nh_draft_mode,
    .shed_parked = nh_shed,
};
