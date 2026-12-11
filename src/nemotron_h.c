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

enum { NH_MAX_OPS = 1024, NH_VARIANTS = 64 };

typedef struct {
  uint32_t w, s, b, k, n;
} nh_q4;

typedef struct {
  uint32_t norm;
  // Mamba2
  nh_q4 in_proj, out_proj;
  uint32_t conv_w, conv_b, a_log, d, dt_bias, gnorm;
  uint32_t conv_state, ssm_state; // BF16 [3, conv_dim], FP32 [heads, 64, 128]
  // Attention
  nh_q4 q, k, v, o;
  uint32_t k_cache, v_cache;
  // MoE
  uint32_t gate_w, gate_bias;
  nh_q4 fc1, fc2, sh_up, sh_down;
} nh_layer;

typedef struct {
  uint64_t size;
  uint32_t *handles;
  uint32_t count, cap, cursor, saved;
} nh_pool;

typedef struct {
  uint64_t key, used;
  int saved, reuse;
  uint32_t count;
  qd_op *ops;
  uint8_t *plan;
} nh_variant;

// Snapshot state is position-independent in size. K/V stays on the device
// for a resident conversation. Parking packs just the occupied rows per head.
enum { NH_PARK_MAX = 16 };
typedef struct {
  uint32_t *ids, length, prompt;
  unsigned char *mark, *packed;
  size_t bytes;
} nh_history;

typedef struct {
  qd_engine_options options;
  nh_history live, parked[NH_PARK_MAX];
  size_t rolling_bytes, kv_bytes_per_row, parked_bytes;
  uint32_t parked_count;
  qs_sampler *sampler;
  nh_config c;
  qd_weights *weights;
  int opened, failed;
  double bind_s, prewarm_s;

  nh_q4 embed, head;
  uint32_t norm_f;
  nh_layer layer[NH_MAX_LAYERS];
  uint64_t conv_bytes, ssm_bytes;

  uint32_t io_ids, dummy, logits, winners, token;
  uint32_t pos;

  nh_pool *pools;
  uint32_t pool_count, pool_cap;
  uint64_t scratch_bytes, scratch_limit;

  qd_op *ops;
  nh_variant variants[NH_VARIANTS];
  uint32_t evictions;
  uint64_t tick;
  double gpu_seconds;

  double *chunk_s;
  char error[512];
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

static inline uint32_t f32_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return u;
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
    return fail(e->error, sizeof e->error, "missing Nemotron-H tensor %s", name);
  *out = f->handle;
  return 0;
}

static int need_q4(nh_engine *e, const w_entry *t, uint32_t n, nh_q4 *p,
                   uint32_t k, uint32_t out_n, const char *stem) {
  p->k = k;
  p->n = out_n;
  return need_w(e, t, n, &p->w, "%s.weight", stem) ||
         need_w(e, t, n, &p->s, "%s.scales", stem) ||
         need_w(e, t, n, &p->b, "%s.biases", stem);
}

static int bind_roles(nh_engine *e) {
  uint32_t n = qd_weights_count(e->weights);
  w_entry *t = malloc((size_t)(n ? n : 1) * sizeof *t);
  if (!t)
    return fail(e->error, sizeof e->error, "out of memory");
  for (uint32_t i = 0; i < n; ++i) {
    const qd_bound_tensor *b = qd_weights_tensor(e->weights, i);
    t[i] = (w_entry){b->name, b->handle};
  }
  qsort(t, n, sizeof *t, cmp_w);
  const nh_config *c = &e->c;
  uint32_t H = c->hidden, V = c->vocab, di = nh_d_inner(c), ip = nh_in_proj(c);
  uint32_t Q = c->n_heads * c->head_dim, KV = c->n_kv * c->head_dim;
  int err = need_q4(e, t, n, &e->embed, H, V, "backbone.embeddings") ||
            need_q4(e, t, n, &e->head, H, V, "lm_head") ||
            need_w(e, t, n, &e->norm_f, "backbone.norm_f.weight");
  char stem[160];
  for (uint32_t l = 0; l < c->layers && !err; ++l) {
    nh_layer *L = &e->layer[l];
#define STEM(s) (snprintf(stem, sizeof stem, "backbone.layers.%u.mixer." s, l), stem)
    err = need_w(e, t, n, &L->norm, "backbone.layers.%u.norm.weight", l);
    if (err)
      break;
    if (c->kind[l] == 'M') {
      err = need_q4(e, t, n, &L->in_proj, H, ip, STEM("in_proj")) ||
            need_q4(e, t, n, &L->out_proj, di, H, STEM("out_proj")) ||
            need_w(e, t, n, &L->conv_w, "%s", STEM("conv1d.weight")) ||
            need_w(e, t, n, &L->conv_b, "%s", STEM("conv1d.bias")) ||
            need_w(e, t, n, &L->a_log, "%s", STEM("A_log")) ||
            need_w(e, t, n, &L->d, "%s", STEM("D")) ||
            need_w(e, t, n, &L->dt_bias, "%s", STEM("dt_bias")) ||
            need_w(e, t, n, &L->gnorm, "%s", STEM("norm.weight"));
    } else if (c->kind[l] == '*') {
      err = need_q4(e, t, n, &L->q, H, Q, STEM("q_proj")) ||
            need_q4(e, t, n, &L->k, H, KV, STEM("k_proj")) ||
            need_q4(e, t, n, &L->v, H, KV, STEM("v_proj")) ||
            need_q4(e, t, n, &L->o, Q, H, STEM("o_proj"));
    } else {
      err = need_w(e, t, n, &L->gate_w, "%s", STEM("gate.weight")) ||
            need_w(e, t, n, &L->gate_bias, "%s",
                   STEM("gate.e_score_correction_bias")) ||
            need_q4(e, t, n, &L->fc1, H, c->moe_inter, STEM("switch_mlp.fc1")) ||
            need_q4(e, t, n, &L->fc2, c->moe_inter, H, STEM("switch_mlp.fc2")) ||
            need_q4(e, t, n, &L->sh_up, H, c->shared_inter,
                    STEM("shared_experts.up_proj")) ||
            need_q4(e, t, n, &L->sh_down, c->shared_inter, H,
                    STEM("shared_experts.down_proj"));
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
    fail(e->error, sizeof e->error, "cannot allocate %zu-byte state buffer",
         bytes);
    return 0;
  }
  void *p = stage_data((unsigned)h);
  if (p)
    memset(p, 0, bytes);
  return (uint32_t)h;
}

static uint32_t kv_row_bytes(const nh_engine *e) {
  return e->options.kv_cache_q4 ? 80u : e->c.head_dim * 2u;
}

static int alloc_state(nh_engine *e) {
  const nh_config *c = &e->c;
  e->conv_bytes = (uint64_t)(c->conv_kernel - 1) * nh_conv_dim(c) * 2u;
  e->ssm_bytes = (uint64_t)c->m_heads * c->m_head_dim * c->m_state * 4u;
  size_t kv = (size_t)c->n_kv * e->options.capacity * kv_row_bytes(e);
  for (uint32_t l = 0; l < c->layers; ++l) {
    nh_layer *L = &e->layer[l];
    if (c->kind[l] == 'M') {
      e->rolling_bytes += e->conv_bytes + e->ssm_bytes;
      if (!(L->conv_state = zero_buf(e, e->conv_bytes)) ||
          !(L->ssm_state = zero_buf(e, e->ssm_bytes)))
        return -1;
    } else if (c->kind[l] == '*') {
      e->kv_bytes_per_row += 2ull * c->n_kv * kv_row_bytes(e);
      if (!(L->k_cache = zero_buf(e, kv)) || !(L->v_cache = zero_buf(e, kv)))
        return -1;
    }
  }
  e->rolling_bytes += (size_t)c->vocab * 2 + sizeof(uint32_t);
  uint32_t blocks = (c->vocab + 255u) / 256u;
  if (!(e->io_ids = zero_buf(e, (size_t)e->options.chunk * 4u)) ||
      !(e->dummy = zero_buf(e, 256)) ||
      !(e->logits = zero_buf(e, (size_t)c->vocab * 2u)) ||
      !(e->winners = zero_buf(e, (size_t)blocks * 4u)) ||
      !(e->token = zero_buf(e, 64)))
    return -1;
  e->ops = calloc(NH_MAX_OPS, sizeof *e->ops);
  e->chunk_s = malloc((QD_POSITION_LIMIT + 1u) * sizeof *e->chunk_s);
  if (!e->ops || !e->chunk_s)
    return fail(e->error, sizeof e->error, "out of memory");
  return 0;
}

// Zero the rolling Mamba state; the attention caches are written before they
// are read, so they need no reset.
static void reset_state(nh_engine *e) {
  for (uint32_t l = 0; l < e->c.layers; ++l)
    if (e->c.kind[l] == 'M') {
      memset(stage_data(e->layer[l].conv_state), 0, e->conv_bytes);
      memset(stage_data(e->layer[l].ssm_state), 0, e->ssm_bytes);
    }
  e->pos = 0;
}

// All transfers run after stage_run_mask has completed. Preserve logits
// and the greedy ID so exact retries can use a different sampler or seed.
static unsigned char *transfer(unsigned char *p, void *buf, size_t n, int restore) {
  if (restore)
    memcpy(buf, p, n);
  else
    memcpy(p, buf, n);
  return p + n;
}

static void transfer_state(nh_engine *e, unsigned char *p, uint32_t rows, int restore) {
  p = transfer(p, stage_data(e->logits), (size_t)e->c.vocab * 2, restore);
  p = transfer(p, stage_data(e->token), sizeof(uint32_t), restore);
  for (uint32_t l = 0; l < e->c.layers; ++l) {
    nh_layer *a = &e->layer[l];
    if (e->c.kind[l] == 'M') {
      p = transfer(p, stage_data(a->conv_state), e->conv_bytes, restore);
      p = transfer(p, stage_data(a->ssm_state), e->ssm_bytes, restore);
    } else if (rows && e->c.kind[l] == '*') {
      size_t stride = kv_row_bytes(e);
      for (uint32_t h = 0; h < e->c.n_kv; ++h) {
        size_t offset = h * stride * e->options.capacity;
        p = transfer(p, (unsigned char *)stage_data(a->k_cache) + offset, rows * stride, restore);
        p = transfer(p, (unsigned char *)stage_data(a->v_cache) + offset, rows * stride, restore);
      }
    }
  }
}

static void discard(nh_history *h) {
  free(h->packed);
  free(h->mark);
  free(h->ids);
  *h = (nh_history){0};
}

static nh_history take_parked(nh_engine *e, uint32_t i) {
  nh_history h = e->parked[i];
  e->parked_bytes -= h.bytes;
  --e->parked_count;
  memmove(&e->parked[i], &e->parked[i + 1], (e->parked_count - i) * sizeof h);
  e->parked[e->parked_count] = (nh_history){0};
  return h;
}

static void park_live(nh_engine *e) {
  nh_history *h = &e->live;
  size_t packed = e->rolling_bytes + e->kv_bytes_per_row * h->length;
  size_t bytes = packed + e->rolling_bytes + e->options.capacity * sizeof(uint32_t);
  if (!h->length || !e->options.park_count || bytes > e->options.park_bytes) {
    h->length = h->prompt = 0;
    return;
  }
  while (e->parked_count >= NH_PARK_MAX || e->parked_count >= e->options.park_count ||
         e->parked_bytes > e->options.park_bytes - bytes) {
    nh_history old = take_parked(e, 0);
    discard(&old);
  }
  h->packed = malloc(packed);
  if (!h->packed) {
    h->length = h->prompt = 0; // optional cache, recompute on the next miss
    return;
  }
  transfer_state(e, h->packed, h->length, 0);
  h->bytes = bytes;
  e->parked_bytes += bytes;
  e->parked[e->parked_count++] = *h;
  *h = (nh_history){0};
}

static uint32_t matched(const nh_history *h, const qd_engine_request *q,
                        qd_engine_result *r) {
  uint32_t i = 0;
  while (i < h->length && i < q->count && h->ids[i] == q->ids[i])
    ++i;
  if (i > r->shared)
    r->shared = i;
  return i == h->length ? i : i >= h->prompt ? h->prompt : 0;
}

static int resume(nh_engine *e, const qd_engine_request *q, qd_engine_result *r) {
  nh_history *h = &e->live;
  uint32_t best = matched(h, q, r), pick = NH_PARK_MAX;
  for (uint32_t i = 0; i < e->parked_count; ++i) {
    uint32_t n = matched(&e->parked[i], q, r);
    if (n > best)
      best = n, pick = i;
  }
  if (pick < NH_PARK_MAX || !best) {
    double t = now();
    // Remove the selected entry before eviction, even with a one-slot budget.
    nh_history saved = {0};
    if (pick < NH_PARK_MAX)
      saved = take_parked(e, pick);
    park_live(e);
    if (saved.length) {
      discard(h);
      *h = saved;
      transfer_state(e, h->packed, h->length, 1);
      free(h->packed);
      h->packed = NULL;
      r->reuse_source = QD_REUSE_PARKED;
    }
    r->park_s = now() - t;
  } else {
    r->reuse_source = best == q->count ? QD_REUSE_EXACT :
                      best == h->length ? QD_REUSE_LIVE : QD_REUSE_SNAPSHOT;
  }
  if (best && best < h->length)
    transfer_state(e, h->mark, 0, 1);
  if (!h->ids)
    h->ids = malloc(e->options.capacity * sizeof(uint32_t));
  if (!h->mark)
    h->mark = malloc(e->rolling_bytes);
  if (!h->ids || !h->mark)
    return fail(e->error, sizeof e->error, "cannot allocate Nemotron prompt snapshot");
  r->reused = e->pos = best;
  r->parked = e->parked_count;
  r->parked_bytes = e->parked_bytes;
  return 0;
}

// ---- Scratch pool (same scheme as the Inkling2 adapter) ---------------------

static void scratch_reset(nh_engine *e) {
  for (uint32_t i = 0; i < e->pool_count; ++i)
    e->pools[i].cursor = e->pools[i].saved = 0;
}
static void scratch_save(nh_engine *e) {
  for (uint32_t i = 0; i < e->pool_count; ++i)
    e->pools[i].saved = e->pools[i].cursor;
}
static void scratch_restore(nh_engine *e) {
  for (uint32_t i = 0; i < e->pool_count; ++i)
    e->pools[i].cursor = e->pools[i].saved;
}

static uint32_t scratch_alloc(nh_engine *e, uint64_t bytes) {
  bytes = bytes < 64 ? 64 : (bytes + 63u) & ~63ull;
  nh_pool *p = NULL;
  for (uint32_t i = 0; i < e->pool_count && !p; ++i)
    if (e->pools[i].size == bytes)
      p = &e->pools[i];
  if (p && p->cursor < p->count)
    return p->handles[p->cursor++];
  if (e->scratch_limit && e->scratch_bytes + bytes > e->scratch_limit) {
    fail(e->error, sizeof e->error, "scratch limit exceeded");
    return 0;
  }
  if (!p) {
    if (e->pool_count == e->pool_cap) {
      uint32_t nc = e->pool_cap ? 2 * e->pool_cap : 32;
      nh_pool *np = realloc(e->pools, nc * sizeof *np);
      if (!np) {
        fail(e->error, sizeof e->error, "out of memory");
        return 0;
      }
      e->pools = np;
      e->pool_cap = nc;
    }
    p = &e->pools[e->pool_count++];
    *p = (nh_pool){.size = bytes};
  }
  if (p->count == p->cap) {
    uint32_t nc = p->cap ? 2 * p->cap : 4;
    uint32_t *nh = realloc(p->handles, nc * sizeof *nh);
    if (!nh) {
      fail(e->error, sizeof e->error, "out of memory");
      return 0;
    }
    p->handles = nh;
    p->cap = nc;
  }
  int h = stage_buffer(bytes);
  if (h <= 0) {
    fail(e->error, sizeof e->error, "cannot allocate scratch buffer");
    return 0;
  }
  p->handles[p->count++] = (uint32_t)h;
  p->cursor = p->count;
  e->scratch_bytes += bytes;
  return (uint32_t)h;
}

// ---- Graph recording -------------------------------------------------------

typedef struct {
  nh_engine *e;
  qd_op *ops;
  uint32_t count, max;
  int failed;
} builder;

static void emit_op(builder *b, const char *kernel, const uint32_t *bufs,
                    uint8_t nbuf, const uint32_t *params, uint32_t nparam,
                    uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width) {
  if (b->failed)
    return;
  if (b->e->error[0]) { // a scratch allocation failed and set the error
    b->failed = 1;
    return;
  }
  if (b->count >= b->max) {
    fail(b->e->error, sizeof b->e->error, "Nemotron-H graph exceeded %u ops",
         b->max);
    b->failed = 1;
    return;
  }
  qd_op *o = &b->ops[b->count++];
  memset(o, 0, sizeof *o);
  o->kernel = kernel;
  o->count = nbuf;
  memcpy(o->buffers, bufs, nbuf * sizeof(uint32_t));
  memcpy(o->params, params, nparam * sizeof(uint32_t));
  o->groups[0] = gx;
  o->groups[1] = gy;
  o->groups[2] = gz;
  o->width = width;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define P(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(b, k, bufs, params, gx, gy, gz, w)                                \
  emit_op((b), (k), bufs, (uint8_t)(sizeof(bufs) / sizeof(uint32_t)), params,  \
          (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy), (gz), (w))

static uint32_t tile_rows(uint32_t rows) {
  return rows <= 8 ? rows : ((rows + 31u) & ~31u);
}

// y[rows, n] = x[rows, k] . W^T for an MLX affine 4-bit group-64 linear. x
// must hold tile_rows(rows) rows; y is allocated with that many unless dst.
static uint32_t emit_q4(builder *b, uint32_t x, const nh_q4 *w, uint32_t rows,
                        uint32_t dst) {
  nh_engine *e = b->e;
  uint32_t padded = tile_rows(rows);
  uint32_t y = dst ? dst : scratch_alloc(e, (uint64_t)padded * w->n * 2);
  if (rows <= 8) {
    static const char *const small[9] = {
        [1] = "ink_affine_q4_r1", [2] = "ink_affine_q4_r2",
        [3] = "ink_affine_q4_r3", [4] = "ink_affine_q4_r4",
        [5] = "ink_affine_q4_r5", [6] = "ink_affine_q4_r6",
        [7] = "ink_affine_q4_r7", [8] = "ink_affine_q4_r8"};
    EMIT(b, small[rows], B(x, w->w, w->s, w->b, y), P(w->k, w->n, 0),
         (w->n + 3u) / 4u, 1, 1, 128);
  } else {
    EMIT(b, "affine_staged_q4", B(x, w->w, w->s, w->b, y, e->dummy, e->dummy),
         P(w->k, w->n, padded, 64, 0, 1), w->n / 64u, (padded + 63u) / 64u, 1,
         128);
  }
  return y;
}

static uint32_t elementwise_groups(uint32_t count) { return (count + 255u) / 256u; }

static int build_forward(nh_engine *e, uint32_t start, uint32_t rows, int logits,
                         qd_op *ops, uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  e->error[0] = 0;
  builder b = {.e = e, .ops = ops, .max = max_ops};
  const nh_config *c = &e->c;
  uint32_t H = c->hidden, padded = tile_rows(rows);
  uint32_t di = nh_d_inner(c), cd = nh_conv_dim(c), ip = nh_in_proj(c);
  uint32_t Q = c->n_heads * c->head_dim, K = c->top_k, I = c->moe_inter;
  uint32_t SI = c->shared_inter, eps = f32_bits(c->eps);
  uint32_t scale = f32_bits(1.0f / sqrtf((float)c->head_dim));
  int q4kv = e->options.kv_cache_q4;

  scratch_reset(e);
  uint32_t xa = scratch_alloc(e, (uint64_t)padded * H * 2);
  uint32_t xb = scratch_alloc(e, (uint64_t)padded * H * 2);
  uint32_t ha = scratch_alloc(e, (uint64_t)padded * H * 2);
  uint32_t hb = scratch_alloc(e, (uint64_t)padded * H * 2);
  scratch_save(e);
  EMIT(&b, "nh_embed_q4", B(e->io_ids, e->embed.w, e->embed.s, e->embed.b, xa),
       P(H), 1, rows, 1, 256);
  EMIT(&b, "nh_rmsnorm", B(xa, e->layer[0].norm, ha), P(H, eps, 0, 0), 1, rows,
       1, 256);
  uint32_t x = xa, h = ha;

  for (uint32_t l = 0; l < c->layers && !b.failed; ++l) {
    scratch_restore(e);
    const nh_layer *L = &e->layer[l];
    uint32_t mix = 0, extra = e->dummy, has_extra = 0;
    if (c->kind[l] == 'M') {
      uint32_t proj = emit_q4(&b, h, &L->in_proj, rows, 0);
      uint32_t conv = scratch_alloc(e, (uint64_t)rows * cd * 2);
      EMIT(&b, "nh_conv", B(proj, L->conv_w, L->conv_b, L->conv_state, conv),
           P(rows, ip, di, cd), (cd + 255u) / 256u, 1, 1, 256);
      uint32_t y = scratch_alloc(e, (uint64_t)rows * di * 2);
      EMIT(&b, "nh_ssm",
           B(conv, proj, L->a_log, L->d, L->dt_bias, L->ssm_state, y),
           P(rows, ip, di + cd, cd, di, c->m_heads / c->m_groups,
             f32_bits(c->dt_lo), f32_bits(c->dt_hi)),
           c->m_heads, c->m_head_dim / 4u, 1, 128);
      uint32_t gn = scratch_alloc(e, (uint64_t)padded * di * 2);
      EMIT(&b, "nh_gated_norm", B(y, proj, L->gnorm, gn),
           P(di, di / c->m_groups, ip, eps), c->m_groups, rows, 1, 256);
      mix = emit_q4(&b, gn, &L->out_proj, rows, 0);
    } else if (c->kind[l] == '*') {
      uint32_t q = emit_q4(&b, h, &L->q, rows, 0);
      uint32_t k = emit_q4(&b, h, &L->k, rows, 0);
      uint32_t v = emit_q4(&b, h, &L->v, rows, 0);
      uint32_t cap = e->options.capacity;
      if (q4kv)
        EMIT(&b, "kv_append_q4_d128", B(k, v, L->k_cache, L->v_cache),
             P(start, cap, 0, c->n_kv), 2u * c->n_kv, rows, 1, 32);
      else
        EMIT(&b, "nh_kv_append", B(k, v, L->k_cache, L->v_cache),
             P(start, cap, c->n_kv), 2u * c->n_kv, rows, 1, 128);
      uint32_t att = scratch_alloc(e, (uint64_t)padded * Q * 2);
      uint32_t gqa = c->n_heads / c->n_kv;
      if (rows <= 8 && !q4kv && gqa <= 16) {
        // Split-K decode: the gqa query heads of a KV head share each K/V tile.
        uint32_t span = start + rows;
        uint32_t parts = span < 1024u ? 4u : span < 4096u ? 8u
                         : span < 16384u ? 32u : 64u;
        uint32_t part = scratch_alloc(e, (uint64_t)rows * c->n_heads * parts * 130u * 4u);
        EMIT(&b, "nh_attn_decode", B(q, L->k_cache, L->v_cache, part),
             P(start, cap, parts, c->n_heads, c->n_kv, scale), c->n_kv, rows,
             parts, 32u * gqa);
        EMIT(&b, "kv_decode_reduce_d128", B(part, e->dummy, att),
             P(parts, c->n_heads), c->n_heads, rows, 1, 128);
      } else {
        EMIT(&b, q4kv ? "kv_flash_prefill_d128_q4" : "kv_flash_prefill_d128_bf16",
             B(q, L->k_cache, L->v_cache, e->dummy, e->dummy, e->dummy, e->dummy,
               att),
             P(start, rows, cap, c->n_heads, c->n_kv, 0, 0, scale), c->n_heads,
             (rows + 63u) / 64u, 1, 128);
      }
      mix = emit_q4(&b, att, &L->o, rows, 0);
    } else {
      uint32_t ids = scratch_alloc(e, (uint64_t)rows * K * 4);
      uint32_t wts = scratch_alloc(e, (uint64_t)rows * K * 4);
      EMIT(&b, "nh_moe_route", B(h, L->gate_w, L->gate_bias, ids, wts),
           P(H, c->n_experts, K, f32_bits(c->route_scale), (uint32_t)c->norm_topk),
           1, rows, 1, 256);
      uint32_t routed = scratch_alloc(e, (uint64_t)rows * H * 2);
      uint32_t S = rows * K, E = c->n_experts;
      if (rows > 8 && H % 64u == 0 && I % 64u == 0 && E <= 256u) {
        // Expert-grouped: each expert's slots fill 32-row tiles of packed
        // rows (cap bounds the padding), runs of up to two tiles each.
        uint32_t active = S < E ? S : E;
        uint32_t cap = (S + active * 31u + 31u) & ~31u;
        uint32_t bound = cap / 64u + active;
        uint32_t pos = scratch_alloc(e, (uint64_t)S * 4);
        uint32_t owner = scratch_alloc(e, (uint64_t)(cap / 32u) * 4);
        uint32_t runs = scratch_alloc(e, (uint64_t)(bound + 1u) * 4);
        EMIT(&b, "nh_moe_plan", B(ids, pos, owner, runs), P(S, E), 1, 1, 1,
             256);
        uint32_t packed = scratch_alloc(e, (uint64_t)cap * H * 2);
        EMIT(&b, "nh_moe_pack", B(h, pos, packed), P(H, K), S, 1, 1, 256);
        uint32_t f1 = scratch_alloc(e, (uint64_t)cap * I * 2);
        EMIT(&b, "affine_staged_q4",
             B(packed, L->fc1.w, L->fc1.s, L->fc1.b, f1, owner, runs),
             P(H, I, cap, 64, 1, 1), I / 64u, bound, 1, 128);
        uint32_t mid = scratch_alloc(e, (uint64_t)cap * I * 2);
        EMIT(&b, "nh_relu2", B(f1, mid), P(cap * I),
             elementwise_groups(cap * I), 1, 1, 256);
        uint32_t y = scratch_alloc(e, (uint64_t)cap * H * 2);
        EMIT(&b, "affine_staged_q4",
             B(mid, L->fc2.w, L->fc2.s, L->fc2.b, y, owner, runs),
             P(I, H, cap, 64, 1, 1), H / 64u, bound, 1, 128);
        EMIT(&b, "nh_moe_combine", B(y, pos, wts, routed), P(H, K, rows),
             elementwise_groups(rows * H), 1, 1, 256);
      } else {
        uint32_t mid = scratch_alloc(e, (uint64_t)S * I * 2);
        EMIT(&b, "nh_moe_fc1", B(h, ids, L->fc1.w, L->fc1.s, L->fc1.b, mid),
             P(H, I, K), I / 4u, S, 1, 128);
        EMIT(&b, "nh_moe_fc2",
             B(mid, ids, wts, L->fc2.w, L->fc2.s, L->fc2.b, routed),
             P(H, I, K), H / 4u, rows, 1, 128);
      }
      uint32_t up = emit_q4(&b, h, &L->sh_up, rows, 0);
      uint32_t act = scratch_alloc(e, (uint64_t)padded * SI * 2);
      EMIT(&b, "nh_relu2", B(up, act), P(rows * SI),
           elementwise_groups(rows * SI), 1, 1, 256);
      mix = routed;
      extra = emit_q4(&b, act, &L->sh_down, rows, 0);
      has_extra = 1;
    }
    // Residual add fused with the next block's norm (none after the last).
    uint32_t next = x == xa ? xb : xa, hn = h == ha ? hb : ha;
    int last = l + 1 == c->layers;
    EMIT(&b, "nh_add_norm",
         B(x, mix, extra, last ? e->norm_f : e->layer[l + 1].norm, next, hn),
         P(H, eps, has_extra, (uint32_t)!last), 1, rows, 1, 256);
    x = next;
    h = hn;
  }

  if (logits && !b.failed) {
    scratch_restore(e);
    uint32_t normed = scratch_alloc(e, (uint64_t)H * 2);
    EMIT(&b, "nh_rmsnorm", B(x, e->norm_f, normed), P(H, eps, rows - 1u, 0), 1,
         1, 1, 256);
    emit_q4(&b, normed, &e->head, 1, e->logits);
    uint32_t V = c->vocab, blocks = (V + 255u) / 256u;
    EMIT(&b, "vocab_argmax", B(e->logits, e->dummy, e->winners), P(V, blocks, 0),
         blocks, 1, 1, 256);
    EMIT(&b, "vocab_argmax", B(e->logits, e->winners, e->token), P(blocks, 1, 1),
         1, 1, 1, 256);
  }
  if (b.failed) {
    if (!e->error[0])
      fail(e->error, sizeof e->error, "cannot build the Nemotron-H graph");
    return -1;
  }
  *out_count = b.count;
  return 0;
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
            return fail(e->error, sizeof e->error, "cannot patch saved op");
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
      return fail(e->error, sizeof e->error, "unknown kernel %s", o->kernel);
    }
    uint32_t rmask = ((1u << o->count) - 1u) & ~(uint32_t)sig->writes;
    if (stage_op_with_read_mask(o->kernel, o->buffers, o->count, o->params,
                                o->groups[0], o->groups[1], o->groups[2],
                                o->width, rmask) < 0) {
      stage_truncate_ops(begin);
      return fail(e->error, sizeof e->error, "cannot encode %s", o->kernel);
    }
  }
  int saved = v->reuse >= 0
                  ? (stage_resave_range((uint32_t)v->reuse, begin, begin + count)
                         ? -1
                         : v->reuse)
                  : stage_save_range(begin, begin + count);
  stage_truncate_ops(begin);
  if (saved < 0)
    return fail(e->error, sizeof e->error, "cannot save graph variant");
  v->ops = malloc(count * sizeof *v->ops);
  v->plan = malloc(count);
  if (!v->ops || !v->plan || qd_plan_ops(ops, count, v->plan)) {
    free(v->ops);
    free(v->plan);
    v->ops = NULL;
    v->plan = NULL;
    return fail(e->error, sizeof e->error, "cannot plan barriers");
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
    return fail(e->error, sizeof e->error, "cannot replay saved ops");
  double w = stage_run_mask(0, count, v->plan);
  stage_truncate_ops(0);
  if (w < 0)
    return fail(e->error, sizeof e->error, "Metal dispatch failed");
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
  uint32_t *dev = stage_data(e->io_ids);
  if (!dev)
    return fail(e->error, sizeof e->error, "unmapped io.ids");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  uint32_t count = 0;
  if (build_forward(e, e->pos, rows, want, e->ops, NH_MAX_OPS, &count) ||
      submit_ops(e, e->ops, count))
    return -1;
  e->pos += rows;
  if (want) {
    uint32_t tok = *(const uint32_t *)stage_data(e->token);
    if (tok >= e->c.vocab)
      return fail(e->error, sizeof e->error, "nonfinite vocabulary logits");
    *next = tok;
  }
  return 0;
}

static int check_request(nh_engine *e, const uint32_t *ids, uint32_t count,
                         uint32_t tokens) {
  if (e->failed)
    return fail(e->error, sizeof e->error, "an earlier request failed");
  if (!count || !tokens || (uint64_t)count + tokens - 1 > e->options.capacity)
    return fail(e->error, sizeof e->error, "request exceeds capacity %u",
                e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->c.vocab)
      return fail(e->error, sizeof e->error, "token ID outside vocabulary");
  return 0;
}

// Only prefill the unmatched suffix. Forced boundaries let the test driver
// compare against a fresh request with exactly the same prefill arithmetic.
static int prefill(nh_engine *e, const uint32_t *ids, uint32_t count,
                   const qd_engine_request *q, uint32_t *first, qd_engine_result *r) {
  int reuse = q && q->reuse;
  if (reuse && resume(e, q, r))
    return -1;
  if (!reuse)
    e->live.prompt = e->live.length = 0;
  if (!r->reused) {
    double t = now();
    reset_state(e);
    r->reset_s = now() - t;
  }
  if (e->pos == count)
    *first = *(const uint32_t *)stage_data(e->token);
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
  if (reuse) {
    memcpy(e->live.ids, ids, count * sizeof *ids);
    if (e->live.prompt != count || r->reused != count)
      transfer_state(e, e->live.mark, 0, 0);
    e->live.prompt = e->live.length = count;
  }
  return 0;
}

static void finish_result(const nh_engine *e, qd_engine_result *r) {
  r->variants = variants_count(e);
  r->evictions = e->evictions;
  r->scratch_bytes = e->scratch_bytes;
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
  if (sample && qs_begin(&e->sampler, e->c.vocab, q->sampling))
    return fail(e->error, sizeof e->error, "invalid sampling parameters or allocation failure");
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
      int64_t choice = qs_draw(e->sampler, stage_data(e->logits), NULL);
      if (choice < 0)
        return fail(e->error, sizeof e->error, "no finite sampling candidates");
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
    if (id >= e->c.vocab)
      return fail(e->error, sizeof e->error, "replacement token outside vocabulary");
    if (sample)
      qs_record(e->sampler, id);
    if (q->reuse)
      e->live.ids[e->live.length++] = id;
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
  discard(&e->live);
  for (uint32_t i = 0; i < e->parked_count; ++i)
    discard(&e->parked[i]);
  qd_weights_free(e->weights);
  if (e->opened)
    stage_close();
  for (uint32_t i = 0; i < e->pool_count; ++i)
    free(e->pools[i].handles);
  free(e->pools);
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
  e->scratch_limit = e->options.scratch_limit ? e->options.scratch_limit
                                              : QD_ENGINE_SCRATCH_LIMIT;
  for (uint32_t i = 0; i < NH_VARIANTS; ++i)
    e->variants[i].saved = e->variants[i].reuse = -1;

  // Config and every tensor role, from the headers, before Metal opens.
  nh_manifest m;
  if (nh_config_load(directory, &e->c, e->error, sizeof e->error) ||
      nh_manifest_check(directory, &e->c, &m, e->error, sizeof e->error) ||
      (stage_open(metallib)
           ? fail(e->error, sizeof e->error, "cannot open Metal library %s",
                  metallib)
           : (e->opened = 1, 0))) {
    fail(error, error_size, "%s", e->error);
    nh_close((qd_adapter *)e);
    return NULL;
  }
  double t0 = now();
  if (!(e->weights = qd_weights_bind(directory, QD_BACKBONE, e->error,
                                     sizeof e->error)) ||
      bind_roles(e) || alloc_state(e)) {
    fail(error, error_size, "%s", e->error);
    nh_close((qd_adapter *)e);
    return NULL;
  }
  e->bind_s = now() - t0;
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
  return ((const nh_engine *)a)->error;
}
static const char *nh_draft_mode(const qd_adapter *a) {
  (void)a;
  return "plain";
}

const qd_adapter_ops qd_nemotron_h_adapter_ops = {
    .arch = QD_ARCH_NEMOTRON_H,
    .capabilities = QD_CAP_CHAT | QD_CAP_SAMPLING | QD_CAP_REUSE | QD_CAP_PARK | QD_CAP_NVFP4,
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
