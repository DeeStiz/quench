// Qwen3.5 architecture adapter (QD_ARCH_QWEN35): GatedDeltaNet + gated GQA
// attention hybrid with a dense SiLU-GLU MLP and BF16 or affine weights, plus the
// optional ACE-Music or Sabi LoopRes sidecar (src/qwen35.h). Implements
// qd_qwen35_adapter_ops over the shared Metal 4 runtime (stage_device.m),
// the barrier planner (decode_graph.c) and the op helpers in qwen35_ops.c.
//
// First milestone: fixed-ID greedy generation, plain decoding. Each request
// starts from zeroed state; no prefix reuse, parking or drafts yet.
// The adapter either owns the stage device (open: stage_open ... stage_close)
// or borrows a stage session another host opened (open_in_session,
// stage_session.h): then each submission runs only the ops it appended after
// the device's current op list and truncates back to it.
// The output head can be restricted (allowed ID ranges / blocked ranges) and
// hidden rows tapped after chosen logical layers (adapter.h).
//
// Forward equations follow mlx_lm/models/qwen3_5.py (with qwen3_next.py's
// attention, MLP and gated norm) and, with a loop, acemusic/lm/flash_loop.py:
// logical layer v runs physical layer visits[v] with its own state; the loop
// boundary runs in front of the core's first layer on every visit.
#include "qwen35.h"
#include "vision.h"

#include "adapter.h"
#include "logit_sampler.h"
#include "decode_graph.h"
#include "qwen35_forward.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// Shared Metal 4 runtime bridge (src/stage_device.m).
int stage_open(const char *path);
const char *stage_open_error(void);
void stage_close(void);
int stage_buffer(size_t bytes);
void *stage_data(unsigned index);
const void *stage_mapped_data(unsigned index);
int stage_map_file(int fd, uint64_t offset, size_t bytes);
int stage_mapped_slice(unsigned source, size_t skip, size_t size);
int stage_seal_buffer(unsigned index);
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

enum {
  Q35_VARIANTS = 64,
  Q35_SPAN_LIMIT = 1u << 30,
};

typedef struct {
  uint64_t key, used;
  int saved, reuse;
  uint32_t count;
  qd_op *ops;
  uint8_t *plan;
} q35_variant;

typedef struct {
  qd_engine_options options;
  qs_sampler *sampler;
  // Config, loop, bound handles, head restriction, taps, scratch pool and
  // error: what the forward graph is built from (src/qwen35_forward.h).
  q35_forward f;
  q35_manifest m;
  uint32_t *handles; // per manifest tensor
  int opened, failed;          // opened: owns the stage device
  qd_stage_session *session;   // borrowed stage device, or NULL
  double bind_s, prewarm_s;
  uint64_t conv_bytes, rec_bytes;
  uint32_t pos;
  uint32_t tap_rows; // rows the taps hold

  qd_op *ops;
  q35_variant variants[Q35_VARIANTS];
  uint32_t evictions;
  uint64_t tick;
  double gpu_seconds;

  uint32_t *chunks;
  double *chunk_s;
} q35_engine;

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

// ---- Weights ---------------------------------------------------------------

typedef struct {
  uint32_t index;
  uint64_t offset, bytes;
} span_entry;

static int by_offset(const void *a, const void *b) {
  const span_entry *p = a, *q = b;
  return (p->offset > q->offset) - (p->offset < q->offset);
}

// An aligned, sealed copy of a tensor whose file offset is not 8-byte aligned
// (the BF16 linear kernels load 8 bytes at a time).
static int copy_tensor(int fd, uint64_t offset, uint64_t bytes) {
  int h = stage_buffer(bytes);
  uint8_t *data = h < 0 ? NULL : stage_data((unsigned)h);
  if (!data)
    return -1;
  for (uint64_t done = 0; done < bytes;) {
    ssize_t n = pread(fd, data + done, bytes - done, (off_t)(offset + done));
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    done += (uint64_t)n;
  }
  return stage_seal_buffer((unsigned)h) ? -1 : h;
}

// Map every bound tensor: spans of adjacent payloads (at most 1 GiB from the
// span start unless one tensor is larger) as read-only file mappings, each
// tensor a slice; unaligned tensors are copied.
static int bind_weights(q35_engine *e, const char *directory) {
  const q35_manifest *m = &e->m;
  e->handles = calloc(m->count ? m->count : 1, sizeof *e->handles);
  span_entry *list = calloc(m->count ? m->count : 1, sizeof *list);
  if (!e->handles || !list) {
    free(list);
    return fail(e->f.error, sizeof e->f.error, "out of memory");
  }
  int st = 0;
  for (uint32_t f = 0; f < m->file_count && !st; ++f) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < m->count; ++i)
      if (m->tensors[i].file == f && m->tensors[i].role)
        list[n++] = (span_entry){i, m->tensors[i].offset, m->tensors[i].bytes};
    if (!n)
      continue;
    qsort(list, n, sizeof *list, by_offset);
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", directory, m->files[f]);
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
      st = fail(e->f.error, sizeof e->f.error, "%s: %s", path, strerror(errno));
      break;
    }
    for (uint32_t i = 0; i < n && !st;) {
      uint32_t first = i;
      uint64_t start = list[i].offset, end = start + list[i].bytes;
      for (++i; i < n && list[i].offset + list[i].bytes - start <= Q35_SPAN_LIMIT;
           ++i)
        end = list[i].offset + list[i].bytes;
      int backing = -1;
      for (uint32_t j = first; j < i && !st; ++j) {
        const span_entry *t = &list[j];
        int h;
        if (t->offset % 8) {
          h = copy_tensor(fd, t->offset, t->bytes);
        } else {
          if (backing < 0 &&
              (backing = stage_map_file(fd, start, end - start)) < 0) {
            st = fail(e->f.error, sizeof e->f.error, "cannot map %s: %s", path,
                      strerror(errno));
            break;
          }
          h = stage_mapped_slice((unsigned)backing, t->offset - start,
                                 t->bytes);
        }
        if (h < 0)
          st = fail(e->f.error, sizeof e->f.error, "cannot bind %s",
                    m->tensors[t->index].name);
        else
          e->handles[t->index] = (uint32_t)h;
      }
    }
    close(fd);
  }
  free(list);
  return st;
}

static int bind_tensor(q35_engine *e, uint32_t *out, q35_matrix *matrix,
                       const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  const q35_tensor *t = q35_manifest_find(&e->m, name);
  if (!t || !t->role)
    return fail(e->f.error, sizeof e->f.error, "missing Qwen3.5 tensor %s", name);
  uint32_t h = e->handles[t - e->m.tensors];
  if (matrix) {
    *matrix = (q35_matrix){.weight = h, .bits = t->bits, .group = e->f.c.quant_group};
    if (t->bits) {
      matrix->scales = e->handles[t->scale_index];
      matrix->biases = e->handles[t->bias_index];
    }
  } else if (t->bits) {
    return fail(e->f.error, sizeof e->f.error, "unexpected packed tensor %s", name);
  } else {
    *out = h;
  }
  return 0;
}

// Keep exported F32 rates intact. Widen only the tiny per-head vector on
// BF16 checkpoints, so the recurrence always reads F32 without a branch.
static int bind_decay(q35_engine *e, uint32_t *out, uint32_t layer) {
  char name[256];
  snprintf(name, sizeof name, "%slayers.%u.linear_attn.A_log", e->m.prefix, layer);
  const q35_tensor *t = q35_manifest_find(&e->m, name);
  if (!t || !t->role)
    return fail(e->f.error, sizeof e->f.error, "missing Qwen3.5 tensor %s", name);
  uint32_t h = e->handles[t - e->m.tensors];
  if (!strcmp(t->dtype, "F32")) {
    *out = h;
    return 0;
  }
  int wide = stage_buffer(e->f.c.v_heads * sizeof(float));
  uint32_t *dst = wide > 0 ? stage_data((unsigned)wide) : NULL;
  const uint16_t *src = stage_mapped_data(h);
  if (!src)
    src = stage_data(h);
  if (!src || !dst)
    return fail(e->f.error, sizeof e->f.error, "cannot widen %s", name);
  for (uint32_t i = 0; i < e->f.c.v_heads; ++i)
    dst[i] = (uint32_t)src[i] << 16;
  *out = (uint32_t)wide;
  return 0;
}

#define need(e, out, ...) bind_tensor(e, out, NULL, __VA_ARGS__)
#define need_matrix(e, out, ...) bind_tensor(e, NULL, out, __VA_ARGS__)

static int bind_roles(q35_engine *e) {
  const q35_config *c = &e->f.c;
  const char *P = e->m.prefix;
  int err = need_matrix(e, &e->f.embed, "%sembed_tokens.weight", P) ||
            need(e, &e->f.norm_f, "%snorm.weight", P);
  e->f.head = e->f.embed;
  if (!err && !c->tied)
    err = need_matrix(e, &e->f.head, "lm_head.weight") &&
          need_matrix(e, &e->f.head, "language_model.lm_head.weight");
  for (uint32_t l = 0; l < c->layers && !err; ++l) {
    q35_layer *L = &e->f.layer[l];
#define M(field, suffix) need_matrix(e, &L->field, "%slayers.%u." suffix, P, l)
#define W(field, suffix) need(e, &L->field, "%slayers.%u." suffix, P, l)
    err = W(in_norm, "input_layernorm.weight") ||
          W(post_norm, "post_attention_layernorm.weight") ||
          M(gate, "mlp.gate_proj.weight") || M(up, "mlp.up_proj.weight") ||
          M(down, "mlp.down_proj.weight");
    if (err)
      break;
    if (c->kind[l] == 'L')
      err = M(qkv, "linear_attn.in_proj_qkv.weight") ||
            M(z, "linear_attn.in_proj_z.weight") ||
            M(a, "linear_attn.in_proj_a.weight") ||
            M(b, "linear_attn.in_proj_b.weight") ||
            bind_decay(e, &L->a_log, l) || W(dt_bias, "linear_attn.dt_bias") ||
            W(conv_w, "linear_attn.conv1d.weight") ||
            W(gnorm, "linear_attn.norm.weight") ||
            M(out, "linear_attn.out_proj.weight");
    else
      err = M(q, "self_attn.q_proj.weight") || M(k, "self_attn.k_proj.weight") ||
            M(v, "self_attn.v_proj.weight") || M(o, "self_attn.o_proj.weight") ||
            W(q_norm, "self_attn.q_norm.weight") ||
            W(k_norm, "self_attn.k_norm.weight");
#undef W
#undef M
  }
  if (!err && e->f.loop.loopres) {
    q35_router *r = &e->f.router;
    err = need(e, &r->query_norm, "loopres.norm_query.weight") ||
          need(e, &r->key_norm, "loopres.norm_key.weight") ||
          need(e, &r->keys, "loopres.k_loop") ||
          need(e, &r->bias, "loopres.rel_bias") ||
          need(e, &r->pseudo, "loopres.w_pseudo");
    for (uint32_t i = 0; !err && i < 9; ++i)
      err = need(e, &r->a[i], "loopres.A_q.%u", i) ||
            need(e, &r->b[i], "loopres.B_q.%u", i);
  } else if (!err && e->f.loop.present)
    err = need_matrix(e, &e->f.loop_proj, "projection.weight") ||
          need(e, &e->f.loop_initial, "initial_state");
  return err ? -1 : 0;
}

#undef need_matrix

static uint32_t zero_buf(q35_engine *e, size_t bytes) {
  int h = stage_buffer(bytes ? bytes : 16);
  if (h <= 0) {
    fail(e->f.error, sizeof e->f.error, "cannot allocate %zu-byte buffer", bytes);
    return 0;
  }
  return (uint32_t)h;
}

static float bf16_value(const uint8_t *p) {
  uint32_t u = (uint32_t)(p[0] | p[1] << 8) << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

// flash_loop._Loop: step = softplus(f32(dt_bias)); scale = bf16(step);
// decay = bf16(exp(-step * exp(f32(log_a)))). MLX softplus is
// logaddexp(x, 0) in F32.
static int loop_constants(q35_engine *e) {
  uint32_t H = e->f.c.hidden, dt, la;
  if (need(e, &dt, "dt_bias") || need(e, &la, "log_a"))
    return -1;
  const uint8_t *pd = stage_mapped_data(dt), *pl = stage_mapped_data(la);
  if (!(e->f.loop_scale = zero_buf(e, H * 2u)) ||
      !(e->f.loop_decay = zero_buf(e, H * 2u)))
    return -1;
  uint16_t *scale = stage_data(e->f.loop_scale), *decay = stage_data(e->f.loop_decay);
  if (!pd || !pl || !scale || !decay)
    return fail(e->f.error, sizeof e->f.error, "cannot read the loop weights");
  for (uint32_t i = 0; i < H; ++i) {
    float x = bf16_value(pd + 2 * i);
    float step = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
    scale[i] = q35_bf16_bits(step);
    decay[i] = q35_bf16_bits(expf(-step * expf(bf16_value(pl + 2 * i))));
  }
  return 0;
}

#undef need

static int alloc_state(q35_engine *e) {
  const q35_config *c = &e->f.c;
  uint32_t cap = e->options.capacity, H = c->hidden;
  e->conv_bytes = (uint64_t)(c->conv_kernel - 1) * q35_conv_dim(c) * 2u;
  e->rec_bytes = (uint64_t)c->v_heads * c->v_dim * c->k_dim * 4u;
  size_t kv = (size_t)c->n_kv * cap * c->head_dim * 2u;
  for (uint32_t v = 0; v < e->f.visit_count; ++v) {
    q35_state *S = &e->f.state[v];
    if (c->kind[e->f.visits[v]] == 'L') {
      if (!(S->conv = zero_buf(e, e->conv_bytes)) ||
          !(S->rec = zero_buf(e, e->rec_bytes)))
        return -1;
    } else if (!(S->k_cache = zero_buf(e, kv)) ||
               !(S->v_cache = zero_buf(e, kv))) {
      return -1;
    }
  }
  uint32_t blocks = (c->vocab + Q35_ARGMAX_SPAN - 1) / Q35_ARGMAX_SPAN;
  if (!(e->f.image_positions = zero_buf(e, (size_t)e->options.chunk * 4u)) ||
      !(e->f.io_ids = zero_buf(e, (size_t)e->options.chunk * 4u)) ||
      !(e->f.dummy = zero_buf(e, 256)) ||
      !(e->f.logits = zero_buf(e, (size_t)c->vocab * 2u)) ||
      !(e->f.pairs = zero_buf(e, (size_t)blocks * 8u)) ||
      !(e->f.token = zero_buf(e, 64)) ||
      !(e->f.allow = zero_buf(e, (size_t)(c->vocab + 31) / 32 * 4u)))
    return -1;
  (void)H;
  e->ops = calloc(Q35_MAX_OPS, sizeof *e->ops);
  e->chunks = malloc((QD_POSITION_LIMIT + 1u) * sizeof *e->chunks);
  e->chunk_s = malloc((QD_POSITION_LIMIT + 1u) * sizeof *e->chunk_s);
  if (!e->ops || !e->chunks || !e->chunk_s)
    return fail(e->f.error, sizeof e->f.error, "out of memory");
  return 0;
}

// Zero the rolling state; attention caches are written before they are read.
static void reset_state(q35_engine *e) {
  for (uint32_t v = 0; v < e->f.visit_count; ++v)
    if (e->f.c.kind[e->f.visits[v]] == 'L') {
      memset(stage_data(e->f.state[v].conv), 0, e->conv_bytes);
      memset(stage_data(e->f.state[v].rec), 0, e->rec_bytes);
    }
  e->pos = 0;
}

// ---- Scratch pool (src/scratch_pool.c) --------------------------------------

static int scratch_buffer(void *context, uint64_t bytes) {
  (void)context;
  return stage_buffer(bytes);
}

// Image rows for the forward graph (q35_forward.overlay).
static int overlay(q35_forward *f, uint32_t xa, uint32_t start, uint32_t rows) {
  uint32_t *positions = stage_data(f->image_positions);
  uint16_t *embeddings = xa ? stage_data(xa) : NULL;
  if (!positions || !embeddings)
    return fail(f->error, sizeof f->error, "missing visual buffers");
  for (uint32_t i = 0; i < rows; ++i)
    positions[i] = qv_position(f->vision, start + i);
  qv_overlay(f->vision, start, rows, stage_data(f->io_ids), embeddings, 1);
  return 0;
}

// ---- Saved graph variants (same scheme as the Nemotron-H adapter) -----------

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

static int same_shape(const q35_variant *v, const qd_op *ops, uint32_t count) {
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

static int prepare_variant(q35_engine *e, q35_variant *v, const qd_op *ops,
                           uint32_t count) {
  if (v->saved >= 0) {
    for (uint32_t i = 0; i < count; ++i)
      for (uint32_t s = 0; s < 8; ++s)
        if (v->ops[i].params[s] != ops[i].params[s]) {
          if (stage_patch_saved_u32((uint32_t)v->saved, i, s, ops[i].params[s]))
            return fail(e->f.error, sizeof e->f.error, "cannot patch saved op");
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
      return fail(e->f.error, sizeof e->f.error, "unknown kernel %s", o->kernel);
    }
    uint32_t rmask = ((1u << o->count) - 1u) & ~(uint32_t)sig->writes;
    if (stage_op_with_read_mask(o->kernel, o->buffers, o->count, o->params,
                                o->groups[0], o->groups[1], o->groups[2],
                                o->width, rmask) < 0) {
      stage_truncate_ops(begin);
      return fail(e->f.error, sizeof e->f.error, "cannot encode %s", o->kernel);
    }
  }
  int saved = v->reuse >= 0
                  ? (stage_resave_range((uint32_t)v->reuse, begin, begin + count)
                         ? -1
                         : v->reuse)
                  : stage_save_range(begin, begin + count);
  stage_truncate_ops(begin);
  if (saved < 0)
    return fail(e->f.error, sizeof e->f.error, "cannot save graph variant");
  v->ops = malloc(count * sizeof *v->ops);
  v->plan = malloc(count);
  if (!v->ops || !v->plan || qd_plan_ops(ops, count, v->plan)) {
    free(v->ops);
    free(v->plan);
    v->ops = NULL;
    v->plan = NULL;
    return fail(e->f.error, sizeof e->f.error, "cannot plan barriers");
  }
  memcpy(v->ops, ops, count * sizeof *v->ops);
  v->count = count;
  v->saved = saved;
  v->reuse = -1;
  return 0;
}

static q35_variant *find_variant(q35_engine *e, const qd_op *ops,
                                 uint32_t count) {
  uint64_t key = hash_ops(ops, count);
  q35_variant *slot = NULL, *victim = NULL;
  for (uint32_t i = 0; i < Q35_VARIANTS; ++i) {
    q35_variant *v = &e->variants[i];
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

// The graph runs as ops [base, base + count) after whatever the device's op
// list holds (nothing when the adapter owns the device; on a shared session
// another component's recorded ops), and the list is truncated back to base.
static int submit_ops(q35_engine *e, const qd_op *ops, uint32_t count) {
  q35_variant *v = find_variant(e, ops, count);
  if (prepare_variant(e, v, ops, count))
    return -1;
  uint32_t base = stage_op_count();
  if (stage_replay_saved((uint32_t)v->saved)) {
    stage_truncate_ops(base);
    return fail(e->f.error, sizeof e->f.error, "cannot replay saved ops");
  }
  double w = stage_op_count() == base + count
                 ? stage_run_mask(base, base + count, v->plan)
                 : -1.0;
  stage_truncate_ops(base);
  if (w < 0)
    return fail(e->f.error, sizeof e->f.error, "Metal dispatch failed");
  e->gpu_seconds += stage_gpu_seconds();
  return 0;
}

static uint32_t variants_count(const q35_engine *e) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < Q35_VARIANTS; ++i)
    n += e->variants[i].saved >= 0;
  return n;
}

// ---- Running ---------------------------------------------------------------

static int run_rows(q35_engine *e, const uint32_t *ids, uint32_t rows, int want,
                    uint32_t *next) {
  uint32_t *dev = stage_data(e->f.io_ids);
  if (!dev)
    return fail(e->f.error, sizeof e->f.error, "unmapped io.ids");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  uint32_t count = 0;
  if (q35_forward_build(&e->f, e->pos, rows, want, e->ops, Q35_MAX_OPS, &count) ||
      submit_ops(e, e->ops, count))
    return -1;
  e->pos += rows;
  e->tap_rows = rows;
  if (want) {
    uint32_t tok = *(const uint32_t *)stage_data(e->f.token);
    if (tok >= e->f.c.vocab)
      return fail(e->f.error, sizeof e->f.error,
                  "no allowed finite logit (head restriction or nonfinite)");
    *next = tok;
  }
  return 0;
}

static int check_request(q35_engine *e, const uint32_t *ids, uint32_t count,
                         uint32_t tokens) {
  if (e->failed)
    return fail(e->f.error, sizeof e->f.error, "an earlier request failed");
  if (!qd_request_fits(e->options.capacity, count, tokens))
    return fail(e->f.error, sizeof e->f.error, "request exceeds capacity %u",
                e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->f.c.vocab)
      return fail(e->f.error, sizeof e->f.error, "token ID outside vocabulary");
  return 0;
}

static int prefill(q35_engine *e, const uint32_t *ids, uint32_t count,
                   const uint32_t *splits, uint32_t split_count, uint32_t *first,
                   qd_engine_result *r) {
  double t = now();
  reset_state(e);
  r->reset_s = now() - t;
  uint32_t n = 0, chunk = e->options.chunk;
  for (uint32_t i = 0; i < count;) {
    uint32_t end = i + chunk < count ? i + chunk : count;
    for (uint32_t s = 0; s < split_count; ++s)
      if (splits[s] > i && splits[s] < end)
        end = splits[s];
    e->chunks[n++] = end - i;
    i = end;
  }
  r->chunks = n;
  for (uint32_t i = 0, done = 0; i < n; ++i) {
    double tc = now();
    if (run_rows(e, ids + done, e->chunks[i], i + 1 == n, first))
      return -1;
    e->chunk_s[i] = now() - tc;
    done += e->chunks[i];
  }
  r->chunk_seconds = e->chunk_s;
  return 0;
}

static void finish_result(const q35_engine *e, qd_engine_result *r) {
  r->variants = variants_count(e);
  r->evictions = e->evictions;
  r->scratch_bytes = e->f.scratch.bytes;
}

static int q35_generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                        uint32_t tokens, uint32_t *out, qd_engine_result *r) {
  q35_engine *e = (q35_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  e->f.vision = NULL;
  if (check_request(e, ids, count, tokens))
    return -1;
  e->failed = 1;
  double start = now();
  if (prefill(e, ids, count, NULL, 0, &out[0], r))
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
  e->f.vision = NULL;
  e->failed = 0;
  return 0;
}

static int is_stop(const uint32_t *stops, uint32_t count, uint32_t id) {
  for (uint32_t i = 0; i < count; ++i)
    if (stops[i] == id)
      return 1;
  return 0;
}

// Streamed greedy or seeded draws. splits force prefill
// chunk boundaries (tests).
static int q35_stream(qd_adapter *a, const qd_engine_request *q,
                      qd_engine_result *r) {
  q35_engine *e = (q35_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->reuse_source = QD_REUSE_NONE;
  int sample = q->sampling && q->sampling->temperature > 0.f;
  if (sample && qs_begin(&e->sampler, e->f.c.vocab, q->sampling))
    return fail(e->f.error, sizeof e->f.error, "invalid sampling parameters or allocation failure");
  if (q->vision && (e->f.loop.present || e->f.c.rot_dims != 64 ||
                    !qv_valid(q->vision, q->ids, q->count, e->f.c.hidden)))
    return fail(e->f.error, sizeof e->f.error, "invalid image request");
  e->f.vision = q->vision;
  if (check_request(e, q->ids, q->count, q->max_tokens))
    return -1;
  e->failed = 1;
  double start = now();
  uint32_t id = 0, n = 0;
  if (prefill(e, q->ids, q->count, q->splits, q->split_count, &id, r))
    return -1;
  double first_at = 0;
  double gpu0 = e->gpu_seconds;
  for (;;) {
    if (sample) {
      int64_t choice = qs_draw(e->sampler, stage_data(e->f.logits), e->f.restricted ? stage_data(e->f.allow) : NULL);
      if (choice < 0)
        return fail(e->f.error, sizeof e->f.error, "no finite sampling candidates");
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
    if (id >= e->f.c.vocab)
      return fail(e->f.error, sizeof e->f.error, "replacement token outside vocabulary");
    if (sample)
      qs_record(e->sampler, id);
    if (run_rows(e, &id, 1, 1, &id))
      return -1;
  }
  r->generated = n;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  finish_result(e, r);
  e->f.vision = NULL;
  e->failed = 0;
  return 0;
}

// ---- Head restriction and taps ------------------------------------------------

static int q35_set_head(qd_adapter *a, const qd_head_restriction *h) {
  q35_engine *e = (q35_engine *)a;
  uint32_t V = e->f.c.vocab;
  uint32_t allow_count = h ? h->allow_count : 0;
  uint32_t block_count = h ? h->block_count : 0;
  if (allow_count > Q35_MAX_RANGES)
    return fail(e->f.error, sizeof e->f.error, "more than %d allowed ranges",
                Q35_MAX_RANGES);
  for (uint32_t i = 0; i < allow_count; ++i)
    if (h->allow[i].first > h->allow[i].last || h->allow[i].last >= V)
      return fail(e->f.error, sizeof e->f.error, "invalid allowed range %u-%u",
                  h->allow[i].first, h->allow[i].last);
  for (uint32_t i = 0; i < block_count; ++i)
    if (h->block[i].first > h->block[i].last)
      return fail(e->f.error, sizeof e->f.error, "invalid blocked range %u-%u",
                  h->block[i].first, h->block[i].last);
  uint32_t *bits = stage_data(e->f.allow);
  uint32_t words = (V + 31) / 32;
  if (!bits)
    return fail(e->f.error, sizeof e->f.error, "unmapped allow bitmap");
  // Allowed: inside some allow range (or anywhere without allow ranges) and
  // outside every block range.
  for (uint32_t w = 0; w < words; ++w)
    bits[w] = allow_count ? 0u : 0xffffffffu;
  for (uint32_t i = 0; i < allow_count; ++i)
    for (uint32_t id = h->allow[i].first; id <= h->allow[i].last; ++id)
      bits[id >> 5] |= 1u << (id & 31);
  for (uint32_t i = 0; i < block_count; ++i)
    for (uint32_t id = h->block[i].first; id <= h->block[i].last && id < V; ++id)
      bits[id >> 5] &= ~(1u << (id & 31));
  e->f.allow_count = allow_count;
  for (uint32_t i = 0; i < allow_count; ++i)
    e->f.allow_ranges[i] = h->allow[i];
  e->f.restricted = allow_count || block_count;
  return 0;
}

static int q35_set_taps(qd_adapter *a, const uint32_t *layers, uint32_t count) {
  q35_engine *e = (q35_engine *)a;
  if (count > Q35_MAX_TAPS)
    return fail(e->f.error, sizeof e->f.error, "more than %d taps", Q35_MAX_TAPS);
  for (uint32_t i = 0; i < count; ++i)
    if (layers[i] >= e->f.visit_count)
      return fail(e->f.error, sizeof e->f.error,
                  "tap layer %u outside %u logical layers", layers[i],
                  e->f.visit_count);
  for (uint32_t i = 0; i < count; ++i) {
    e->f.taps[i] = layers[i];
    if (!e->f.tap_buf[i] &&
        !(e->f.tap_buf[i] = zero_buf(e, (size_t)e->options.chunk * e->f.c.hidden *
                                          2u)))
      return -1;
  }
  e->f.tap_count = count;
  e->tap_rows = 0;
  return 0;
}

static const uint16_t *q35_tap(const qd_adapter *a, uint32_t i, uint32_t *rows,
                               uint32_t *width) {
  const q35_engine *e = (const q35_engine *)a;
  if (i >= e->f.tap_count)
    return NULL;
  if (rows)
    *rows = e->tap_rows;
  if (width)
    *width = e->f.c.hidden;
  return stage_data(e->f.tap_buf[i]);
}

static const uint16_t *q35_logits(const qd_adapter *a, uint32_t *count) {
  const q35_engine *e = (const q35_engine *)a;
  if (count)
    *count = e->f.c.vocab;
  return stage_data(e->f.logits);
}

static uint32_t q35_logical_layers(const qd_adapter *a) {
  return ((const q35_engine *)a)->f.visit_count;
}

// ---- Lifecycle -------------------------------------------------------------

static void q35_close(qd_adapter *a) {
  q35_engine *e = (q35_engine *)a;
  if (!e)
    return;
  qs_close(e->sampler);
  if (e->session)
    qd_stage_session_return(e->session);
  else if (e->opened)
    stage_close();
  q35_manifest_free(&e->m);
  free(e->handles);
  qd_scratch_free(&e->f.scratch);
  for (uint32_t i = 0; i < Q35_VARIANTS; ++i) {
    free(e->variants[i].ops);
    free(e->variants[i].plan);
  }
  free(e->ops);
  free(e->chunks);
  free(e->chunk_s);
  free(e);
}

// Owned (session NULL: opens metallib) or borrowed (session: metallib unused).
static qd_adapter *q35_open_with(qd_stage_session *session,
                                 const char *directory, const char *metallib,
                                 const qd_engine_options *options, char *error,
                                 size_t error_size) {
  if (options->depth || options->dflash_dir || options->batch_verify ||
      options->copy_gram || options->vocab_limit || options->kv_cache_q4) {
    fail(error, error_size,
         "Qwen3.5: drafts, batched verification and quantized KV caches are "
         "not implemented (use --mtp 0)");
    return NULL;
  }
  q35_engine *e = calloc(1, sizeof *e);
  if (!e) {
    fail(error, error_size, "out of memory");
    return NULL;
  }
  e->options = *options;
  if (!e->options.chunk || e->options.chunk > QD_MAX_CHUNK)
    e->options.chunk = 512;
  e->f.overlay = overlay;
  e->f.scratch.create = scratch_buffer;
  e->f.scratch.lowest_handle = 1;
  e->f.scratch.limit = e->options.scratch_limit ? e->options.scratch_limit
                                              : QD_ENGINE_SCRATCH_LIMIT;
  for (uint32_t i = 0; i < Q35_VARIANTS; ++i)
    e->variants[i].saved = e->variants[i].reuse = -1;

  // Config, loop and every tensor role, from the headers, before Metal opens.
  uint32_t depth = 0;
  const char *env = getenv("QUENCH_LOOP_DEPTH");
  if (env && *env) {
    char *end;
    unsigned long d = strtoul(env, &end, 10);
    if (*end || d < 1 || d > 3) {
      fail(error, error_size, "QUENCH_LOOP_DEPTH must be 1, 2 or 3");
      free(e);
      return NULL;
    }
    depth = (uint32_t)d;
  }
  int st = q35_config_load(directory, &e->f.c, e->f.error, sizeof e->f.error) ||
           q35_loop_load(directory, depth, &e->f.loop, e->f.error,
                         sizeof e->f.error) ||
           q35_manifest_check(directory, &e->f.c, &e->f.loop, &e->m, e->f.error,
                              sizeof e->f.error);
  int ace = e->f.loop.present && !e->f.loop.loopres;
  if (!st && ace && !e->f.loop.initial_rows)
    st = fail(e->f.error, sizeof e->f.error,
              "%s/loop/initial_state.safetensors is missing (write it with "
              "tools/ace_loop_initial_state.py)",
              directory);
  uint32_t limit = ace ? e->f.loop.initial_rows : QD_POSITION_LIMIT;
  if (limit > QD_POSITION_LIMIT)
    limit = QD_POSITION_LIMIT;
  if (!e->options.capacity)
    e->options.capacity = limit < 32768 ? limit : 32768;
  if (!st && e->options.capacity > limit)
    st = fail(e->f.error, sizeof e->f.error, "capacity %u exceeds %u positions",
              e->options.capacity, limit);
  e->f.capacity = e->options.capacity;
  if (!st) {
    e->f.norm_flags = e->m.offset_norms ? Q35_NORM_OFFSET : 0;
    e->f.visit_count = q35_visits(&e->f.c, &e->f.loop, e->f.visits);
    if (e->f.visit_count > Q35_MAX_VISITS)
      st = fail(e->f.error, sizeof e->f.error, "too many logical layers");
  }
  if (!st && q35_ops_register())
    st = fail(e->f.error, sizeof e->f.error, "cannot register Qwen3.5 kernels");
  if (!st && session) {
    if (qd_stage_session_borrow(session))
      st = fail(e->f.error, sizeof e->f.error, "the stage session is not open");
    else
      e->session = session;
  } else if (!st && stage_open(metallib)) {
    st = fail(e->f.error, sizeof e->f.error, "%s", stage_open_error());
  } else if (!st) {
    e->opened = 1;
  }
  double t0 = now();
  if (!st)
    st = bind_weights(e, directory) || bind_roles(e) ||
         (ace && loop_constants(e)) || alloc_state(e);
  if (st) {
    fail(error, error_size, "%s", e->f.error);
    q35_close((qd_adapter *)e);
    return NULL;
  }
  e->bind_s = now() - t0;
  // The whole chunk's graph, built and not run, takes the scratch every later
  // graph runs in (src/scratch_pool.h).
  if (q35_forward_prime(&e->f, e->options.chunk, e->ops, Q35_MAX_OPS)) {
    fail(error, error_size, "%s", e->f.error);
    q35_close((qd_adapter *)e);
    return NULL;
  }
  if (e->options.prewarm) {
    double tp = now();
    uint32_t n;
    const char *const *kernels = q35_ops_kernels(&n);
    if (stage_compile_pipelines(kernels, n) || stage_warm_residency() < 0) {
      fail(error, error_size, "cannot compile Qwen3.5 pipelines");
      q35_close((qd_adapter *)e);
      return NULL;
    }
    e->prewarm_s = now() - tp;
  }
  return (qd_adapter *)e;
}

static qd_adapter *q35_open(const char *directory, const char *metallib,
                            const qd_engine_options *options, char *error,
                            size_t error_size) {
  return q35_open_with(NULL, directory, metallib, options, error, error_size);
}

static qd_adapter *q35_open_in_session(qd_stage_session *s,
                                       const char *directory,
                                       const qd_engine_options *options,
                                       char *error, size_t error_size) {
  if (!s) {
    fail(error, error_size, "no stage session");
    return NULL;
  }
  return q35_open_with(s, directory, NULL, options, error, error_size);
}

static uint32_t q35_capacity(const qd_adapter *a) {
  return ((const q35_engine *)a)->options.capacity;
}
static double q35_warm(qd_adapter *a) { return a ? stage_warm_residency() : -1.0; }
static const char *q35_error(const qd_adapter *a) {
  return ((const q35_engine *)a)->f.error;
}
static const char *q35_draft_mode(const qd_adapter *a) {
  (void)a;
  return "plain";
}

const qd_adapter_ops qd_qwen35_adapter_ops = {
    .arch = QD_ARCH_QWEN35,
    .name = "qwen3_5",
    .open = q35_open,
    .close = q35_close,
    .generate = q35_generate,
    .stream = q35_stream,
    .capacity = q35_capacity,
    .warm = q35_warm,
    .error = q35_error,
    .draft_mode = q35_draft_mode,
    .set_head = q35_set_head,
    .set_taps = q35_set_taps,
    .tap = q35_tap,
    .logits = q35_logits,
    .logical_layers = q35_logical_layers,
    .open_in_session = q35_open_in_session,
};
