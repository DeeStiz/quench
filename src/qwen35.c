// Qwen3.5 architecture adapter (QD_ARCH_QWEN35): GatedDeltaNet + gated GQA
// attention hybrid with a dense SiLU-GLU MLP and BF16 or affine weights, plus the
// optional ACE-Music loop sidecar (src/qwen35.h). Implements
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
#include "qwen35_ops.h"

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
  Q35_MAX_OPS = 4096,
  Q35_VARIANTS = 64,
  Q35_MAX_TAPS = 8,
  Q35_MAX_RANGES = 16,
  Q35_SPAN_LIMIT = 1u << 30,
};

typedef struct {
  uint32_t in_norm, post_norm;
  q35_matrix gate, up, down;
  // GatedDeltaNet
  q35_matrix qkv, z, a, b, out;
  uint32_t a_log, dt_bias, conv_w, gnorm;
  // Attention
  q35_matrix q, k, v, o;
  uint32_t q_norm, k_norm;
} q35_layer;

typedef struct {
  uint32_t conv, rec;      // GatedDeltaNet: BF16 [K - 1, C], F32 [Hv, Dv, Dk]
  uint32_t k_cache, v_cache; // attention: BF16 [kv_heads, cap, D]
} q35_state;

typedef struct {
  uint64_t size;
  uint32_t *handles;
  uint32_t count, cap, cursor, saved;
} q35_pool;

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
  q35_config c;
  q35_loop loop;
  q35_manifest m;
  uint32_t *handles; // per manifest tensor
  int opened, failed;          // opened: owns the stage device
  qd_stage_session *session;   // borrowed stage device, or NULL
  double bind_s, prewarm_s;
  uint32_t norm_flags;

  q35_matrix embed, head, loop_proj;
  uint32_t norm_f, loop_scale, loop_decay, loop_initial;
  q35_layer layer[Q35_MAX_LAYERS];
  uint16_t visits[Q35_MAX_VISITS];
  uint32_t visit_count;
  q35_state state[Q35_MAX_VISITS];
  uint64_t conv_bytes, rec_bytes;

  uint32_t io_ids, dummy, logits, pairs, token, allow, image_positions;
  const qv_prompt *vision;
  uint32_t pos;

  // Output head restriction (adapter.h): allowed ranges (none: all) and the
  // bitmap the argmax reads when anything is restricted.
  qd_id_range allow_ranges[Q35_MAX_RANGES];
  uint32_t allow_count, restricted;

  // Hidden taps: rows of the last forward after these logical layers.
  uint32_t taps[Q35_MAX_TAPS], tap_buf[Q35_MAX_TAPS], tap_count, tap_rows;

  q35_pool *pools;
  uint32_t pool_count, pool_cap;
  uint64_t scratch_bytes, scratch_limit;

  qd_op *ops;
  q35_variant variants[Q35_VARIANTS];
  uint32_t evictions;
  uint64_t tick;
  double gpu_seconds;

  uint32_t *chunks;
  double *chunk_s;
  char error[512];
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
    return fail(e->error, sizeof e->error, "out of memory");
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
      st = fail(e->error, sizeof e->error, "%s: %s", path, strerror(errno));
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
            st = fail(e->error, sizeof e->error, "cannot map %s: %s", path,
                      strerror(errno));
            break;
          }
          h = stage_mapped_slice((unsigned)backing, t->offset - start,
                                 t->bytes);
        }
        if (h < 0)
          st = fail(e->error, sizeof e->error, "cannot bind %s",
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
    return fail(e->error, sizeof e->error, "missing Qwen3.5 tensor %s", name);
  uint32_t h = e->handles[t - e->m.tensors];
  if (matrix) {
    *matrix = (q35_matrix){.weight = h, .bits = t->bits, .group = e->c.quant_group};
    if (t->bits) {
      matrix->scales = e->handles[t->scale_index];
      matrix->biases = e->handles[t->bias_index];
    }
  } else if (t->bits) {
    return fail(e->error, sizeof e->error, "unexpected packed tensor %s", name);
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
    return fail(e->error, sizeof e->error, "missing Qwen3.5 tensor %s", name);
  uint32_t h = e->handles[t - e->m.tensors];
  if (!strcmp(t->dtype, "F32")) {
    *out = h;
    return 0;
  }
  int wide = stage_buffer(e->c.v_heads * sizeof(float));
  uint32_t *dst = wide > 0 ? stage_data((unsigned)wide) : NULL;
  const uint16_t *src = stage_mapped_data(h);
  if (!src)
    src = stage_data(h);
  if (!src || !dst)
    return fail(e->error, sizeof e->error, "cannot widen %s", name);
  for (uint32_t i = 0; i < e->c.v_heads; ++i)
    dst[i] = (uint32_t)src[i] << 16;
  *out = (uint32_t)wide;
  return 0;
}

#define need(e, out, ...) bind_tensor(e, out, NULL, __VA_ARGS__)
#define need_matrix(e, out, ...) bind_tensor(e, NULL, out, __VA_ARGS__)

static int bind_roles(q35_engine *e) {
  const q35_config *c = &e->c;
  const char *P = e->m.prefix;
  int err = need_matrix(e, &e->embed, "%sembed_tokens.weight", P) ||
            need(e, &e->norm_f, "%snorm.weight", P);
  e->head = e->embed;
  if (!err && !c->tied)
    err = need_matrix(e, &e->head, "lm_head.weight") &&
          need_matrix(e, &e->head, "language_model.lm_head.weight");
  for (uint32_t l = 0; l < c->layers && !err; ++l) {
    q35_layer *L = &e->layer[l];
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
  if (!err && e->loop.present)
    err = need_matrix(e, &e->loop_proj, "projection.weight") ||
          need(e, &e->loop_initial, "initial_state");
  return err ? -1 : 0;
}

#undef need_matrix

static uint32_t zero_buf(q35_engine *e, size_t bytes) {
  int h = stage_buffer(bytes ? bytes : 16);
  if (h <= 0) {
    fail(e->error, sizeof e->error, "cannot allocate %zu-byte buffer", bytes);
    return 0;
  }
  void *p = stage_data((unsigned)h);
  if (p)
    memset(p, 0, bytes ? bytes : 16);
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
  uint32_t H = e->c.hidden, dt, la;
  if (need(e, &dt, "dt_bias") || need(e, &la, "log_a"))
    return -1;
  const uint8_t *pd = stage_mapped_data(dt), *pl = stage_mapped_data(la);
  if (!(e->loop_scale = zero_buf(e, H * 2u)) ||
      !(e->loop_decay = zero_buf(e, H * 2u)))
    return -1;
  uint16_t *scale = stage_data(e->loop_scale), *decay = stage_data(e->loop_decay);
  if (!pd || !pl || !scale || !decay)
    return fail(e->error, sizeof e->error, "cannot read the loop weights");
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
  const q35_config *c = &e->c;
  uint32_t cap = e->options.capacity, H = c->hidden;
  e->conv_bytes = (uint64_t)(c->conv_kernel - 1) * q35_conv_dim(c) * 2u;
  e->rec_bytes = (uint64_t)c->v_heads * c->v_dim * c->k_dim * 4u;
  size_t kv = (size_t)c->n_kv * cap * c->head_dim * 2u;
  for (uint32_t v = 0; v < e->visit_count; ++v) {
    q35_state *S = &e->state[v];
    if (c->kind[e->visits[v]] == 'L') {
      if (!(S->conv = zero_buf(e, e->conv_bytes)) ||
          !(S->rec = zero_buf(e, e->rec_bytes)))
        return -1;
    } else if (!(S->k_cache = zero_buf(e, kv)) ||
               !(S->v_cache = zero_buf(e, kv))) {
      return -1;
    }
  }
  uint32_t blocks = (c->vocab + Q35_ARGMAX_SPAN - 1) / Q35_ARGMAX_SPAN;
  if (!(e->image_positions = zero_buf(e, (size_t)e->options.chunk * 4u)) ||
      !(e->io_ids = zero_buf(e, (size_t)e->options.chunk * 4u)) ||
      !(e->dummy = zero_buf(e, 256)) ||
      !(e->logits = zero_buf(e, (size_t)c->vocab * 2u)) ||
      !(e->pairs = zero_buf(e, (size_t)blocks * 8u)) ||
      !(e->token = zero_buf(e, 64)) ||
      !(e->allow = zero_buf(e, (size_t)(c->vocab + 31) / 32 * 4u)))
    return -1;
  (void)H;
  e->ops = calloc(Q35_MAX_OPS, sizeof *e->ops);
  e->chunks = malloc((QD_POSITION_LIMIT + 1u) * sizeof *e->chunks);
  e->chunk_s = malloc((QD_POSITION_LIMIT + 1u) * sizeof *e->chunk_s);
  if (!e->ops || !e->chunks || !e->chunk_s)
    return fail(e->error, sizeof e->error, "out of memory");
  return 0;
}

// Zero the rolling state; attention caches are written before they are read.
static void reset_state(q35_engine *e) {
  for (uint32_t v = 0; v < e->visit_count; ++v)
    if (e->c.kind[e->visits[v]] == 'L') {
      memset(stage_data(e->state[v].conv), 0, e->conv_bytes);
      memset(stage_data(e->state[v].rec), 0, e->rec_bytes);
    }
  e->pos = 0;
}

// ---- Scratch pool (same scheme as the Nemotron-H adapter) -------------------

static void scratch_reset(q35_engine *e) {
  for (uint32_t i = 0; i < e->pool_count; ++i)
    e->pools[i].cursor = e->pools[i].saved = 0;
}
static void scratch_save(q35_engine *e) {
  for (uint32_t i = 0; i < e->pool_count; ++i)
    e->pools[i].saved = e->pools[i].cursor;
}
static void scratch_restore(q35_engine *e) {
  for (uint32_t i = 0; i < e->pool_count; ++i)
    e->pools[i].cursor = e->pools[i].saved;
}

static uint32_t scratch_alloc(q35_engine *e, uint64_t bytes) {
  bytes = bytes < 64 ? 64 : (bytes + 63u) & ~63ull;
  q35_pool *p = NULL;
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
      q35_pool *np = realloc(e->pools, nc * sizeof *np);
      if (!np) {
        fail(e->error, sizeof e->error, "out of memory");
        return 0;
      }
      e->pools = np;
      e->pool_cap = nc;
    }
    p = &e->pools[e->pool_count++];
    *p = (q35_pool){.size = bytes};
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

// ---- Graph -----------------------------------------------------------------

// The loop visit (0-based) whose first layer is logical layer v, or -1.
static int core_entry(const q35_engine *e, uint32_t v) {
  for (uint32_t d = 0; e->loop.present && d < e->loop.depth; ++d)
    if (q35_core_entry(&e->loop, d) == v)
      return (int)d;
  return -1;
}

static uint32_t mixer_linear(q35_engine *e, q35_graph *g, uint32_t hn,
                             const q35_layer *L, const q35_state *S,
                             uint32_t rows) {
  const q35_config *c = &e->c;
  uint32_t H = c->hidden, cd = q35_conv_dim(c), vd = q35_value_dim(c);
  uint32_t Hv = c->v_heads;
  uint32_t qkv = scratch_alloc(e, (uint64_t)rows * cd * 2);
  uint32_t z = scratch_alloc(e, (uint64_t)rows * vd * 2);
  uint32_t a = scratch_alloc(e, (uint64_t)rows * Hv * 2);
  uint32_t b = scratch_alloc(e, (uint64_t)rows * Hv * 2);
  uint32_t conv = scratch_alloc(e, (uint64_t)rows * cd * 2);
  uint32_t y = scratch_alloc(e, (uint64_t)rows * vd * 2);
  uint32_t gn = scratch_alloc(e, (uint64_t)rows * vd * 2);
  uint32_t r = scratch_alloc(e, (uint64_t)rows * H * 2);
  q35_matrix_linear(g, hn, L->qkv, qkv, H, cd, rows);
  q35_matrix_linear(g, hn, L->z, z, H, vd, rows);
  q35_matrix_linear(g, hn, L->a, a, H, Hv, rows);
  q35_matrix_linear(g, hn, L->b, b, H, Hv, rows);
  q35_op_conv_silu(g, qkv, L->conv_w, S->conv, conv, rows, cd, c->conv_kernel,
                   cd);
  // mlx_lm normalize_qk uses eps 1e-6 regardless of rms_norm_eps.
  q35_op_gdn_recur(g, conv, a, b, L->a_log, L->dt_bias, S->rec, y, rows,
                   c->k_heads, Hv, c->k_dim, c->v_dim, cd, 1e-6f);
  q35_op_gated_rmsnorm(g, y, z, L->gnorm, gn, c->v_dim, c->eps, Hv, vd, rows);
  q35_matrix_linear(g, gn, L->out, r, vd, H, rows);
  return r;
}

static uint32_t mixer_attention(q35_engine *e, q35_graph *g, uint32_t hn,
                                const q35_layer *L, const q35_state *S,
                                uint32_t start, uint32_t rows) {
  const q35_config *c = &e->c;
  uint32_t H = c->hidden, D = c->head_dim, nh = c->n_heads, nkv = c->n_kv;
  uint32_t Q = nh * D, KV = nkv * D, cap = e->options.capacity;
  uint32_t qp = scratch_alloc(e, (uint64_t)rows * 2 * Q * 2);
  uint32_t k = scratch_alloc(e, (uint64_t)rows * KV * 2);
  uint32_t v = scratch_alloc(e, (uint64_t)rows * KV * 2);
  uint32_t qn = scratch_alloc(e, (uint64_t)rows * Q * 2);
  uint32_t kn = scratch_alloc(e, (uint64_t)rows * KV * 2);
  uint32_t att = scratch_alloc(e, (uint64_t)rows * Q * 2);
  uint32_t ga = scratch_alloc(e, (uint64_t)rows * Q * 2);
  uint32_t r = scratch_alloc(e, (uint64_t)rows * H * 2);
  q35_matrix_linear(g, hn, L->q, qp, H, 2 * Q, rows);
  q35_matrix_linear(g, hn, L->k, k, H, KV, rows);
  q35_matrix_linear(g, hn, L->v, v, H, KV, rows);
  q35_op_rmsnorm(g, qp, L->q_norm, qn, D, c->eps, e->norm_flags, rows * nh, nh,
                 2 * Q, 2 * D, Q, D);
  q35_op_rmsnorm(g, k, L->k_norm, kn, D, c->eps, e->norm_flags, rows * nkv, nkv,
                 KV, D, KV, D);
  if (e->vision) {
    q35_op_mrope(g, qn, nh, D, Q, e->image_positions, c->rope_theta, rows);
    q35_op_mrope(g, kn, nkv, D, KV, e->image_positions, c->rope_theta, rows);
  } else {
    q35_op_rope(g, qn, nh, D, Q, c->rot_dims, start, c->rope_theta, rows);
    q35_op_rope(g, kn, nkv, D, KV, c->rot_dims, start, c->rope_theta, rows);
  }
  q35_op_kv_append(g, kn, v, S->k_cache, S->v_cache, start, cap, nkv, D, rows);
  q35_op_attention(g, qn, S->k_cache, S->v_cache, att, start, rows, cap, nh,
                   nkv, D, (float)pow((double)D, -0.5), 0);
  q35_op_gate_mul(g, att, qp, ga, Q, D, 2 * Q, 2 * D, D, rows);
  q35_matrix_linear(g, ga, L->o, r, Q, H, rows);
  return r;
}

static int tap_index(const q35_engine *e, uint32_t v) {
  for (uint32_t i = 0; i < e->tap_count; ++i)
    if (e->taps[i] == v)
      return (int)i;
  return -1;
}

static int build_forward(q35_engine *e, uint32_t start, uint32_t rows,
                         int logits, uint32_t *out_count) {
  *out_count = 0;
  e->error[0] = 0;
  q35_graph g = {.ops = e->ops, .max = Q35_MAX_OPS, .error = e->error,
                 .error_size = sizeof e->error};
  const q35_config *c = &e->c;
  uint32_t H = c->hidden, I = c->inter, nf = e->norm_flags;
  float eps = c->eps;

  scratch_reset(e);
  uint32_t xa = scratch_alloc(e, (uint64_t)rows * H * 2);
  uint32_t xb = scratch_alloc(e, (uint64_t)rows * H * 2);
  uint32_t hn = scratch_alloc(e, (uint64_t)rows * H * 2);
  uint32_t write = e->loop.present ? scratch_alloc(e, (uint64_t)rows * H * 2)
                                   : 0;
  scratch_save(e);
  if (e->vision) {
    uint32_t *positions = stage_data(e->image_positions);
    uint16_t *embeddings = xa ? stage_data(xa) : NULL;
    if (!positions || !embeddings)
      return fail(e->error, sizeof e->error, "missing visual buffers");
    for (uint32_t i = 0; i < rows; ++i)
      positions[i] = qv_position(e->vision, start + i);
    qv_overlay(e->vision, start, rows, stage_data(e->io_ids), embeddings, 1);
  }
  q35_matrix_embed(&g, e->io_ids, e->embed, xa, H, rows);
  uint32_t x = xa;
  int normed = 0;
  for (uint32_t v = 0; v < e->visit_count && !g.failed && !e->error[0]; ++v) {
    scratch_restore(e);
    uint32_t l = e->visits[v];
    const q35_layer *L = &e->layer[l];
    const q35_state *S = &e->state[v];
    int d = core_entry(e, v);
    if (d >= 0) {
      uint32_t proj = e->dummy, nx = x == xa ? xb : xa;
      if (d == 0) {
        proj = scratch_alloc(e, (uint64_t)rows * H * 2);
        q35_matrix_linear(&g, x, e->loop_proj, proj, H, H, rows);
      }
      q35_op_loop_boundary(&g, x, proj, write, e->loop_initial, e->loop_scale,
                           e->loop_decay, nx, H, d == 0, e->loop.ortho, start,
                           e->loop.eps, rows);
      x = nx;
      normed = 0;
    }
    if (!normed)
      q35_op_rmsnorm(&g, x, L->in_norm, hn, H, eps, nf, rows, 1, H, 0, H, 0);
    uint32_t r = c->kind[l] == 'L' ? mixer_linear(e, &g, hn, L, S, rows)
                                   : mixer_attention(e, &g, hn, L, S, start,
                                                     rows);
    uint32_t h = x == xa ? xb : xa;
    uint32_t hn2 = scratch_alloc(e, (uint64_t)rows * H * 2);
    q35_op_add_rmsnorm(&g, x, r, 0, L->post_norm, h, hn2, e->dummy, H, eps, nf,
                       rows);
    uint32_t gate = scratch_alloc(e, (uint64_t)rows * I * 2);
    uint32_t upb = scratch_alloc(e, (uint64_t)rows * I * 2);
    uint32_t act = scratch_alloc(e, (uint64_t)rows * I * 2);
    uint32_t down = scratch_alloc(e, (uint64_t)rows * H * 2);
    q35_matrix_linear(&g, hn2, L->gate, gate, H, I, rows);
    q35_matrix_linear(&g, hn2, L->up, upb, H, I, rows);
    q35_op_swiglu(&g, gate, upb, act, rows * I);
    q35_matrix_linear(&g, act, L->down, down, I, H, rows);
    // Residual add fused with the next layer's input norm, unless the loop
    // boundary or the head comes next.
    int fuse = v + 1 < e->visit_count && core_entry(e, v + 1) < 0;
    uint32_t nx = h == xa ? xb : xa;
    q35_op_add_rmsnorm(&g, h, down, 0,
                       fuse ? e->layer[e->visits[v + 1]].in_norm : 0, nx,
                       fuse ? hn : 0, e->dummy, H, eps, nf, rows);
    x = nx;
    normed = fuse;
    int t = tap_index(e, v);
    if (t >= 0)
      q35_op_copy(&g, x, e->tap_buf[t], rows * H, 0, 0);
  }
  if (logits && !g.failed && !e->error[0]) {
    scratch_restore(e);
    uint32_t last = scratch_alloc(e, (uint64_t)H * 2);
    uint32_t normed_last = scratch_alloc(e, (uint64_t)H * 2);
    q35_op_copy(&g, x, last, H, (rows - 1) * H, 0);
    q35_op_rmsnorm(&g, last, e->norm_f, normed_last, H, eps, nf, 1, 1, H, 0, H,
                   0);
    uint32_t V = c->vocab;
    if (e->allow_count) {
      for (uint32_t i = 0; i < e->allow_count; ++i) {
        const qd_id_range *a = &e->allow_ranges[i];
        q35_matrix_range(&g, normed_last, e->head, e->logits, H,
                            a->last - a->first + 1, 1, a->first, V, a->first);
      }
    } else {
      q35_matrix_linear(&g, normed_last, e->head, e->logits, H, V, 1);
    }
    q35_op_argmax(&g, e->logits, e->restricted ? e->allow : 0, e->pairs,
                  e->token, e->dummy, V, 0, 0, 0);
  }
  if (g.failed || e->error[0]) {
    if (!e->error[0])
      fail(e->error, sizeof e->error, "cannot build the Qwen3.5 graph");
    return -1;
  }
  *out_count = g.count;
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
    return fail(e->error, sizeof e->error, "cannot replay saved ops");
  }
  double w = stage_op_count() == base + count
                 ? stage_run_mask(base, base + count, v->plan)
                 : -1.0;
  stage_truncate_ops(base);
  if (w < 0)
    return fail(e->error, sizeof e->error, "Metal dispatch failed");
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
  uint32_t *dev = stage_data(e->io_ids);
  if (!dev)
    return fail(e->error, sizeof e->error, "unmapped io.ids");
  memcpy(dev, ids, (size_t)rows * sizeof *ids);
  uint32_t count = 0;
  if (build_forward(e, e->pos, rows, want, &count) ||
      submit_ops(e, e->ops, count))
    return -1;
  e->pos += rows;
  e->tap_rows = rows;
  if (want) {
    uint32_t tok = *(const uint32_t *)stage_data(e->token);
    if (tok >= e->c.vocab)
      return fail(e->error, sizeof e->error,
                  "no allowed finite logit (head restriction or nonfinite)");
    *next = tok;
  }
  return 0;
}

static int check_request(q35_engine *e, const uint32_t *ids, uint32_t count,
                         uint32_t tokens) {
  if (e->failed)
    return fail(e->error, sizeof e->error, "an earlier request failed");
  if (!count || !tokens || count + tokens - 1 > e->options.capacity)
    return fail(e->error, sizeof e->error, "request exceeds capacity %u",
                e->options.capacity);
  for (uint32_t i = 0; i < count; ++i)
    if (ids[i] >= e->c.vocab)
      return fail(e->error, sizeof e->error, "token ID outside vocabulary");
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
  r->scratch_bytes = e->scratch_bytes;
}

static int q35_generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                        uint32_t tokens, uint32_t *out, qd_engine_result *r) {
  q35_engine *e = (q35_engine *)a;
  memset(r, 0, sizeof *r);
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  e->vision = NULL;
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
  e->vision = NULL;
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
  if (sample && qs_begin(&e->sampler, e->c.vocab, q->sampling))
    return fail(e->error, sizeof e->error, "invalid sampling parameters or allocation failure");
  if (q->vision && (e->loop.present || e->c.rot_dims != 64 ||
                    !qv_valid(q->vision, q->ids, q->count, e->c.hidden)))
    return fail(e->error, sizeof e->error, "invalid image request");
  e->vision = q->vision;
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
      int64_t choice = qs_draw(e->sampler, stage_data(e->logits), e->restricted ? stage_data(e->allow) : NULL);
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
    if (run_rows(e, &id, 1, 1, &id))
      return -1;
  }
  r->generated = n;
  r->decode_wall_s = now() - first_at;
  r->decode_gpu_s = e->gpu_seconds - gpu0;
  finish_result(e, r);
  e->vision = NULL;
  e->failed = 0;
  return 0;
}

// ---- Head restriction and taps ------------------------------------------------

static int q35_set_head(qd_adapter *a, const qd_head_restriction *h) {
  q35_engine *e = (q35_engine *)a;
  uint32_t V = e->c.vocab;
  uint32_t allow_count = h ? h->allow_count : 0;
  uint32_t block_count = h ? h->block_count : 0;
  if (allow_count > Q35_MAX_RANGES)
    return fail(e->error, sizeof e->error, "more than %d allowed ranges",
                Q35_MAX_RANGES);
  for (uint32_t i = 0; i < allow_count; ++i)
    if (h->allow[i].first > h->allow[i].last || h->allow[i].last >= V)
      return fail(e->error, sizeof e->error, "invalid allowed range %u-%u",
                  h->allow[i].first, h->allow[i].last);
  for (uint32_t i = 0; i < block_count; ++i)
    if (h->block[i].first > h->block[i].last)
      return fail(e->error, sizeof e->error, "invalid blocked range %u-%u",
                  h->block[i].first, h->block[i].last);
  uint32_t *bits = stage_data(e->allow);
  uint32_t words = (V + 31) / 32;
  if (!bits)
    return fail(e->error, sizeof e->error, "unmapped allow bitmap");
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
  e->allow_count = allow_count;
  for (uint32_t i = 0; i < allow_count; ++i)
    e->allow_ranges[i] = h->allow[i];
  e->restricted = allow_count || block_count;
  return 0;
}

static int q35_set_taps(qd_adapter *a, const uint32_t *layers, uint32_t count) {
  q35_engine *e = (q35_engine *)a;
  if (count > Q35_MAX_TAPS)
    return fail(e->error, sizeof e->error, "more than %d taps", Q35_MAX_TAPS);
  for (uint32_t i = 0; i < count; ++i)
    if (layers[i] >= e->visit_count)
      return fail(e->error, sizeof e->error,
                  "tap layer %u outside %u logical layers", layers[i],
                  e->visit_count);
  for (uint32_t i = 0; i < count; ++i) {
    e->taps[i] = layers[i];
    if (!e->tap_buf[i] &&
        !(e->tap_buf[i] = zero_buf(e, (size_t)e->options.chunk * e->c.hidden *
                                          2u)))
      return -1;
  }
  e->tap_count = count;
  e->tap_rows = 0;
  return 0;
}

static const uint16_t *q35_tap(const qd_adapter *a, uint32_t i, uint32_t *rows,
                               uint32_t *width) {
  const q35_engine *e = (const q35_engine *)a;
  if (i >= e->tap_count)
    return NULL;
  if (rows)
    *rows = e->tap_rows;
  if (width)
    *width = e->c.hidden;
  return stage_data(e->tap_buf[i]);
}

static const uint16_t *q35_logits(const qd_adapter *a, uint32_t *count) {
  const q35_engine *e = (const q35_engine *)a;
  if (count)
    *count = e->c.vocab;
  return stage_data(e->logits);
}

static uint32_t q35_logical_layers(const qd_adapter *a) {
  return ((const q35_engine *)a)->visit_count;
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
  for (uint32_t i = 0; i < e->pool_count; ++i)
    free(e->pools[i].handles);
  free(e->pools);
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
  e->scratch_limit = e->options.scratch_limit ? e->options.scratch_limit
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
  int st = q35_config_load(directory, &e->c, e->error, sizeof e->error) ||
           q35_loop_load(directory, depth, &e->loop, e->error,
                         sizeof e->error) ||
           q35_manifest_check(directory, &e->c, &e->loop, &e->m, e->error,
                              sizeof e->error);
  if (!st && e->loop.present && !e->loop.initial_rows)
    st = fail(e->error, sizeof e->error,
              "%s/loop/initial_state.safetensors is missing (write it with "
              "tools/ace_loop_initial_state.py)",
              directory);
  uint32_t limit = e->loop.present ? e->loop.initial_rows : QD_POSITION_LIMIT;
  if (limit > QD_POSITION_LIMIT)
    limit = QD_POSITION_LIMIT;
  if (!e->options.capacity)
    e->options.capacity = limit < 32768 ? limit : 32768;
  if (!st && e->options.capacity > limit)
    st = fail(e->error, sizeof e->error, "capacity %u exceeds %u positions",
              e->options.capacity, limit);
  if (!st) {
    e->norm_flags = e->m.offset_norms ? Q35_NORM_OFFSET : 0;
    e->visit_count = q35_visits(&e->c, &e->loop, e->visits);
    if (e->visit_count > Q35_MAX_VISITS)
      st = fail(e->error, sizeof e->error, "too many logical layers");
  }
  if (!st && q35_ops_register())
    st = fail(e->error, sizeof e->error, "cannot register Qwen3.5 kernels");
  if (!st && session) {
    if (qd_stage_session_borrow(session))
      st = fail(e->error, sizeof e->error, "the stage session is not open");
    else
      e->session = session;
  } else if (!st && stage_open(metallib)) {
    st = fail(e->error, sizeof e->error, "cannot open Metal library %s",
              metallib);
  } else if (!st) {
    e->opened = 1;
  }
  double t0 = now();
  if (!st)
    st = bind_weights(e, directory) || bind_roles(e) ||
         (e->loop.present && loop_constants(e)) || alloc_state(e);
  if (st) {
    fail(error, error_size, "%s", e->error);
    q35_close((qd_adapter *)e);
    return NULL;
  }
  e->bind_s = now() - t0;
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
  return ((const q35_engine *)a)->error;
}
static const char *q35_draft_mode(const qd_adapter *a) {
  (void)a;
  return "plain";
}

const qd_adapter_ops qd_qwen35_adapter_ops = {
    .arch = QD_ARCH_QWEN35,
    .capabilities = QD_CAP_CHAT | QD_CAP_SAMPLING | QD_CAP_IMAGE,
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
