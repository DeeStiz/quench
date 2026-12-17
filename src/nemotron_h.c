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
#include "nemotron_h_graph.h"
#include "nemotron_h_park.h"

#include "adapter.h"
#include "logit_sampler.h"
#include "checkpoint.h"
#include "decode_graph.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Shared Metal 4 runtime bridge (src/stage_device.m).
int stage_open(const char *path);
const char *stage_open_error(void);
void stage_close(void);
int stage_buffer(size_t bytes);
void *stage_data(unsigned index);
int stage_op_with_read_mask(const char *kernel, const uint32_t *ids,
                            uint32_t count, const uint32_t *params, uint32_t gx,
                            uint32_t gy, uint32_t gz, uint32_t width,
                            uint32_t readMask);
double stage_run_mask(uint32_t begin, uint32_t end, const uint8_t *barrier);
double stage_gpu_seconds(void);
void stage_truncate_ops(uint32_t count);
uint32_t stage_op_count(void);
int stage_save_range(uint32_t begin, uint32_t end);
int stage_resave_range(uint32_t index, uint32_t begin, uint32_t end);
int stage_patch_saved_u32(uint32_t index, uint32_t op, uint32_t slot,
                          uint32_t value);
int stage_replay_saved(uint32_t index);
int stage_compile_pipelines(const char *const *kernels, uint32_t count);
double stage_warm_residency(void);

enum { NH_VARIANTS = 64 };


typedef struct {
  uint64_t key, used;
  int saved, reuse;
  uint32_t count;
  qd_op *ops;
  uint8_t *plan;
} nh_variant;

typedef struct {
  qd_engine_options options;
  nh_park_store park;
  qs_sampler *sampler;
  nh_graph g; // config, bound handles, scratch pool and error
  qd_weights *weights;
  int opened, failed;
  double bind_s, prewarm_s;

  uint64_t conv_bytes, ssm_bytes;
  uint32_t pos;

  qd_op *ops;
  nh_variant variants[NH_VARIANTS];
  uint32_t evictions;
  uint64_t tick;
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
} w_entry;

static int cmp_w(const void *a, const void *b) {
  return strcmp(((const w_entry *)a)->name, ((const w_entry *)b)->name);
}

static int need_w(nh_engine *e, const w_entry *t, uint32_t n, uint32_t *out,
                  const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  w_entry key = {.name = name};
  const w_entry *f = bsearch(&key, t, n, sizeof *t, cmp_w);
  if (!f)
    return fail(e->g.error, sizeof e->g.error, "missing Nemotron-H tensor %s", name);
  *out = f->handle;
  return 0;
}

// The projection's shape comes from nh_graph_shape.
static int need_q4(nh_engine *e, const w_entry *t, uint32_t n, nh_q4 *p,
                   const char *stem) {
  return need_w(e, t, n, &p->w, "%s.weight", stem) ||
         need_w(e, t, n, &p->s, "%s.scales", stem) ||
         need_w(e, t, n, &p->b, "%s.biases", stem);
}

static int bind_roles(nh_engine *e) {
  uint32_t n = qd_weights_count(e->weights);
  w_entry *t = malloc((size_t)(n ? n : 1) * sizeof *t);
  if (!t)
    return fail(e->g.error, sizeof e->g.error, "out of memory");
  for (uint32_t i = 0; i < n; ++i) {
    const qd_bound_tensor *b = qd_weights_tensor(e->weights, i);
    t[i] = (w_entry){b->name, b->handle};
  }
  qsort(t, n, sizeof *t, cmp_w);
  const nh_config *c = &e->g.c;
  nh_graph_shape(&e->g);
  int err = need_q4(e, t, n, &e->g.embed, "backbone.embeddings") ||
            need_q4(e, t, n, &e->g.head, "lm_head") ||
            need_w(e, t, n, &e->g.norm_f, "backbone.norm_f.weight");
  char stem[160];
  for (uint32_t l = 0; l < c->layers && !err; ++l) {
    nh_layer *L = &e->g.layer[l];
#define STEM(s) (snprintf(stem, sizeof stem, "backbone.layers.%u.mixer." s, l), stem)
    err = need_w(e, t, n, &L->norm, "backbone.layers.%u.norm.weight", l);
    if (err)
      break;
    if (c->kind[l] == 'M') {
      err = need_q4(e, t, n, &L->in_proj, STEM("in_proj")) ||
            need_q4(e, t, n, &L->out_proj, STEM("out_proj")) ||
            need_w(e, t, n, &L->conv_w, "%s", STEM("conv1d.weight")) ||
            need_w(e, t, n, &L->conv_b, "%s", STEM("conv1d.bias")) ||
            need_w(e, t, n, &L->a_log, "%s", STEM("A_log")) ||
            need_w(e, t, n, &L->d, "%s", STEM("D")) ||
            need_w(e, t, n, &L->dt_bias, "%s", STEM("dt_bias")) ||
            need_w(e, t, n, &L->gnorm, "%s", STEM("norm.weight"));
    } else if (c->kind[l] == '*') {
      err = need_q4(e, t, n, &L->q, STEM("q_proj")) ||
            need_q4(e, t, n, &L->k, STEM("k_proj")) ||
            need_q4(e, t, n, &L->v, STEM("v_proj")) ||
            need_q4(e, t, n, &L->o, STEM("o_proj"));
    } else {
      err = need_w(e, t, n, &L->gate_w, "%s", STEM("gate.weight")) ||
            need_w(e, t, n, &L->gate_bias, "%s",
                   STEM("gate.e_score_correction_bias")) ||
            need_q4(e, t, n, &L->fc1, STEM("switch_mlp.fc1")) ||
            need_q4(e, t, n, &L->fc2, STEM("switch_mlp.fc2")) ||
            need_q4(e, t, n, &L->sh_up, STEM("shared_experts.up_proj")) ||
            need_q4(e, t, n, &L->sh_down, STEM("shared_experts.down_proj"));
    }
#undef STEM
  }
  free(t);
  return err ? -1 : 0;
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

static uint32_t kv_row_bytes(const nh_engine *e) {
  return e->options.kv_cache_q4 ? 80u : e->g.c.head_dim * 2u;
}

static int alloc_state(nh_engine *e) {
  const nh_config *c = &e->g.c;
  e->conv_bytes = (uint64_t)(c->conv_kernel - 1) * nh_conv_dim(c) * 2u;
  e->ssm_bytes = (uint64_t)c->m_heads * c->m_head_dim * c->m_state * 4u;
  size_t kv = (size_t)c->n_kv * e->options.capacity * kv_row_bytes(e);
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
      if (!(L->k_cache = zero_buf(e, kv)) || !(L->v_cache = zero_buf(e, kv)))
        return -1;
      ph.layers[l].k_cache = L->k_cache;
      ph.layers[l].v_cache = L->v_cache;
    }
  }
  uint32_t blocks = (c->vocab + 255u) / 256u;
  if (!(e->g.io_ids = zero_buf(e, (size_t)e->options.chunk * 4u)) ||
      !(e->g.dummy = zero_buf(e, 256)) ||
      !(e->g.logits = zero_buf(e, (size_t)c->vocab * 2u)) ||
      !(e->g.winners = zero_buf(e, (size_t)blocks * 4u)) ||
      !(e->g.token = zero_buf(e, 64)))
    return -1;
  ph.logits = e->g.logits;
  ph.token = e->g.token;
  nh_park_init(&e->park, c, &ph, e->options.capacity, kv_row_bytes(e),
               e->options.park_count, e->options.park_bytes);
  e->ops = calloc(NH_MAX_OPS, sizeof *e->ops);
  e->chunk_s = malloc((QD_POSITION_LIMIT + 1u) * sizeof *e->chunk_s);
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



// ---- Saved graph variants (same scheme as the Inkling2 adapter) -------------

static uint64_t hash_ops(const qd_op *ops, uint32_t count) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *o = &ops[i];
    h = (h ^ (uintptr_t)o->kernel) * 1099511628211ull;
    h = (h ^ o->count ^ ((uint64_t)o->width << 8)) * 1099511628211ull;
    for (uint32_t j = 0; j < 3; ++j)
      h = (h ^ o->groups[j]) * 1099511628211ull;
    for (uint32_t j = 0; j < o->count; ++j)
      h = (h ^ o->buffers[j]) * 1099511628211ull;
  }
  return h;
}

static int same_shape(const nh_variant *v, const qd_op *ops, uint32_t count) {
  if (v->count != count)
    return 0;
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *a = &v->ops[i], *b = &ops[i];
    if (a->kernel != b->kernel || a->count != b->count || a->width != b->width ||
        memcmp(a->groups, b->groups, sizeof a->groups) ||
        memcmp(a->buffers, b->buffers, a->count * sizeof *a->buffers))
      return 0;
  }
  return 1;
}

static int prepare_variant(nh_engine *e, nh_variant *v, const qd_op *ops,
                           uint32_t count) {
  if (v->saved >= 0) {
    for (uint32_t i = 0; i < count; ++i)
      for (uint32_t s = 0; s < 8; ++s)
        if (v->ops[i].params[s] != ops[i].params[s]) {
          if (stage_patch_saved_u32((uint32_t)v->saved, i, s, ops[i].params[s]))
            return fail(e->g.error, sizeof e->g.error, "cannot patch saved op");
          v->ops[i].params[s] = ops[i].params[s];
        }
    return 0;
  }
  uint32_t begin = stage_op_count();
  for (uint32_t i = 0; i < count; ++i) {
    const qd_op *o = &ops[i];
    const qd_signature *sig = qd_lookup(o->kernel);
    if (!sig || sig->count != o->count) {
      stage_truncate_ops(begin);
      return fail(e->g.error, sizeof e->g.error, "unknown kernel %s", o->kernel);
    }
    uint32_t rmask = ((1u << o->count) - 1u) & ~(uint32_t)sig->writes;
    if (stage_op_with_read_mask(o->kernel, o->buffers, o->count, o->params,
                                o->groups[0], o->groups[1], o->groups[2],
                                o->width, rmask) < 0) {
      stage_truncate_ops(begin);
      return fail(e->g.error, sizeof e->g.error, "cannot encode %s", o->kernel);
    }
  }
  int saved = v->reuse >= 0
                  ? (stage_resave_range((uint32_t)v->reuse, begin, begin + count)
                         ? -1
                         : v->reuse)
                  : stage_save_range(begin, begin + count);
  stage_truncate_ops(begin);
  if (saved < 0)
    return fail(e->g.error, sizeof e->g.error, "cannot save graph variant");
  v->ops = malloc(count * sizeof *v->ops);
  v->plan = malloc(count);
  if (!v->ops || !v->plan || qd_plan_ops(ops, count, v->plan)) {
    free(v->ops);
    free(v->plan);
    v->ops = NULL;
    v->plan = NULL;
    return fail(e->g.error, sizeof e->g.error, "cannot plan barriers");
  }
  memcpy(v->ops, ops, count * sizeof *v->ops);
  v->count = count;
  v->saved = saved;
  v->reuse = -1;
  return 0;
}

static nh_variant *find_variant(nh_engine *e, const qd_op *ops, uint32_t count) {
  uint64_t key = hash_ops(ops, count);
  nh_variant *slot = NULL, *victim = NULL;
  for (uint32_t i = 0; i < NH_VARIANTS; ++i) {
    nh_variant *v = &e->variants[i];
    if (v->saved >= 0) {
      if (v->key == key && same_shape(v, ops, count)) {
        v->used = ++e->tick;
        return v;
      }
      if (!victim || v->used < victim->used)
        victim = v;
    } else if (!slot) {
      slot = v;
    }
  }
  if (!slot) {
    slot = victim;
    free(slot->ops);
    free(slot->plan);
    slot->ops = NULL;
    slot->plan = NULL;
    slot->reuse = slot->saved;
    slot->saved = -1;
    ++e->evictions;
  }
  slot->key = key;
  slot->used = ++e->tick;
  return slot;
}

static int submit_ops(nh_engine *e, const qd_op *ops, uint32_t count) {
  nh_variant *v = find_variant(e, ops, count);
  if (prepare_variant(e, v, ops, count))
    return -1;
  stage_truncate_ops(0);
  if (stage_replay_saved((uint32_t)v->saved))
    return fail(e->g.error, sizeof e->g.error, "cannot replay saved ops");
  double w = stage_run_mask(0, count, v->plan);
  stage_truncate_ops(0);
  if (w < 0)
    return fail(e->g.error, sizeof e->g.error, "Metal dispatch failed");
  e->gpu_seconds += stage_gpu_seconds();
  return 0;
}

static uint32_t variants_count(const nh_engine *e) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < NH_VARIANTS; ++i)
    n += e->variants[i].saved >= 0;
  return n;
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
static int prefill(nh_engine *e, const uint32_t *ids, uint32_t count,
                   const qd_engine_request *q, uint32_t *first, qd_engine_result *r) {
  int reuse = q && q->reuse;
  if (reuse) {
    if (nh_park_resume(&e->park, stage_data, q->ids, q->count, r))
      return fail(e->g.error, sizeof e->g.error, "cannot allocate Nemotron prompt snapshot");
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
  }
  r->chunk_seconds = e->chunk_s;
  if (reuse)
    nh_park_save_prompt(&e->park, stage_data, ids, count, r->reused);
  return 0;
}

static void finish_result(const nh_engine *e, qd_engine_result *r) {
  r->variants = variants_count(e);
  r->evictions = e->evictions;
  r->scratch_bytes = e->g.scratch.bytes;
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
  double first_at = now();
  r->first_id_s = first_at - start;
  double gpu0 = e->gpu_seconds;
  for (uint32_t n = 1; n < tokens; ++n)
    if (run_rows(e, &out[n - 1], 1, 1, &out[n]))
      return -1;
  r->generated = tokens;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  finish_result(e, r);
  e->failed = 0;
  return 0;
}

static int is_stop(const uint32_t *stops, uint32_t count, uint32_t id) {
  for (uint32_t i = 0; i < count; ++i)
    if (stops[i] == id)
      return 1;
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
  int sample = q->sampling && q->sampling->temperature > 0.f;
  if (sample && qs_begin(&e->sampler, e->g.c.vocab, q->sampling))
    return fail(e->g.error, sizeof e->g.error, "invalid sampling parameters or allocation failure");
  if (check_request(e, q->ids, q->count, q->max_tokens))
    return -1;
  e->failed = 1;
  double start = now();
  uint32_t id = 0, n = 0;
  if (prefill(e, q->ids, q->count, q, &id, r))
    return -1;
  double first_at = 0;
  double gpu0 = e->gpu_seconds;
  for (;;) {
    if (sample) {
      int64_t choice = qs_draw(e->sampler, stage_data(e->g.logits), NULL);
      if (choice < 0)
        return fail(e->g.error, sizeof e->g.error, "no finite sampling candidates");
      id = (uint32_t)choice;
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
    if (stop || n >= q->max_tokens)
      break;
    if (id >= e->g.c.vocab)
      return fail(e->g.error, sizeof e->g.error, "replacement token outside vocabulary");
    if (sample)
      qs_record(e->sampler, id);
    if (q->reuse)
      nh_park_push_live(&e->park, id);
    if (run_rows(e, &id, 1, 1, &id))
      return -1;
  }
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
    "kv_append_q4_d128", "kv_flash_prefill_d128_bf16",
    "kv_flash_prefill_d128_q4", "vocab_argmax",
};

static void nh_close(qd_adapter *a) {
  nh_engine *e = (nh_engine *)a;
  if (!e)
    return;
  qs_close(e->sampler);
  nh_park_free(&e->park);
  qd_weights_free(e->weights);
  if (e->opened)
    stage_close();
  qd_scratch_free(&e->g.scratch);
  for (uint32_t i = 0; i < NH_VARIANTS; ++i) {
    free(e->variants[i].ops);
    free(e->variants[i].plan);
  }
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
  if (options->dflash_dir || options->batch_verify || options->copy_gram ||
      options->vocab_limit) {
    fail(error, error_size,
         "Nemotron-H: drafts and batched verification are not implemented");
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
  if (!e->options.capacity || e->options.capacity > QD_POSITION_LIMIT)
    e->options.capacity = 32768;
  e->g.capacity = e->options.capacity;
  e->g.kv_cache_q4 = e->options.kv_cache_q4;
  e->g.scratch.create = scratch_buffer;
  e->g.scratch.lowest_handle = 1;
  e->g.scratch.limit = e->options.scratch_limit ? e->options.scratch_limit
                                              : QD_ENGINE_SCRATCH_LIMIT;
  for (uint32_t i = 0; i < NH_VARIANTS; ++i)
    e->variants[i].saved = e->variants[i].reuse = -1;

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
  if (!(e->weights = qd_weights_bind(directory, QD_BACKBONE, e->g.error,
                                     sizeof e->g.error)) ||
      bind_roles(e) || alloc_state(e)) {
    fail(error, error_size, "%s", e->g.error);
    nh_close((qd_adapter *)e);
    return NULL;
  }
  e->bind_s = now() - t0;
  // The whole chunk's graph, built and not run, takes the scratch every later
  // graph runs in (src/scratch_pool.h).
  if (nh_graph_prime(&e->g, e->options.chunk, e->ops, NH_MAX_OPS)) {
    fail(error, error_size, "%s", e->g.error);
    nh_close((qd_adapter *)e);
    return NULL;
  }
  if (e->options.prewarm) {
    double tp = now();
    if (stage_compile_pipelines(nh_kernels, sizeof nh_kernels / sizeof *nh_kernels) ||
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
static const char *nh_draft_mode(const qd_adapter *a) {
  (void)a;
  return "plain";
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
    .draft_mode = nh_draft_mode,
};
