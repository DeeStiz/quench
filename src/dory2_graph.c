// Dory2.0 forward graph builder. See dory2_graph.h.
#include "dory2_graph.h"
#include "muse_glimmer_graph.h"
#include "nemochonk_gdp.h"

#include <stdio.h>
#include <string.h>

#define BIT(n) ((uint16_t)(1u << (n)))
#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, name, bufs, params, gx, gy, gz, width)                                             \
  qd_emit(g, name, bufs, sizeof(bufs) / sizeof(uint32_t), params,                                 \
          sizeof(params) / sizeof(uint32_t), gx, gy, gz, width)

static const qd_signature k_signatures[] = {
    {"dory2_norm", 5, BIT(0) | BIT(4), 0},
    {"dory2_loop", 7, BIT(0) | BIT(2) | BIT(3) | BIT(6), 0},
    {"dory2_entry", 4, BIT(0), 0},
    {"dory2_scale", 2, BIT(0), 0},
    {"dory2_gdp", 7, BIT(5) | BIT(6), 0},
    {"dory2_gdp_norm", 4, BIT(3), 0},
};

static const char *const k_kernels[] = {
    "dory2_norm",           "dory2_loop",           "dory2_entry",
    "dory2_scale",          "dory2_gdp",            "dory2_gdp_norm",
    "ncg_conv",             "nh_relu2",             "nh_add",
    "mg15_kv_append",       "mg15_global_gqa_parts", "mg15_attn_merge",
    "mg15_prefill_global",  "vocab_argmax_rows_p1", "vocab_argmax_rows_p2",
};

int dory2_ops_register(void) {
  return ncg_ops_register() || mg15_ops_register() ||
         qd_register_signatures(k_signatures, sizeof k_signatures / sizeof *k_signatures);
}

const char *const *dory2_ops_kernels(uint32_t *count) {
  *count = sizeof k_kernels / sizeof *k_kernels;
  return k_kernels;
}

// ---- Sizes ------------------------------------------------------------------

int dory2_graph_visits(dory2_graph *f) {
  const dory2_config *c = &f->c;
  f->visits = 0;
  // In the order that they run: the recurrent block once for each loop.
  for (uint32_t part = 0; part < c->loops + 2u; ++part) {
    uint32_t from = !part ? 0 : part <= c->loops ? c->first : c->first + c->middle;
    uint32_t to = !part ? c->first : part <= c->loops ? c->first + c->middle : c->layers;
    for (uint32_t i = from; i < to; ++i) {
      if (c->kind[i] == DORY2_MLP)
        continue;
      if (f->visits == DORY2_MAX_VISITS) {
        snprintf(f->error, sizeof f->error, "too many Dory2.0 layers with state");
        return -1;
      }
      f->visit[f->visits++] = (dory2_visit){.layer = i};
    }
  }
  return 0;
}

void dory2_visit_bytes(const dory2_config *c, uint32_t layer, uint32_t capacity, uint64_t *a,
                       uint64_t *b) {
  if (c->kind[layer] == DORY2_ATTENTION) {
    *a = *b = (uint64_t)capacity * dory2_kv_dim(c) * 2u;
    return;
  }
  *a = (DORY2_CONV - 1u) * (uint64_t)dory2_channels(c) * 2u;
  *b = (uint64_t)c->hidden * DORY2_KEY_DIM * 4u;
}

void dory2_verify_bytes(const dory2_config *c, uint64_t *rows, uint64_t *logits) {
  *rows = (uint64_t)DORY2_VERIFY_ROWS * dory2_channels(c) * 2u;
  *logits = (uint64_t)DORY2_VERIFY_ROWS * dory2_gates(c) * 2u;
}

// ---- Layers -----------------------------------------------------------------

typedef struct {
  dory2_graph *f;
  qd_graph g;
  uint32_t start, rows;
  int verify;
  uint32_t visit;    // of f->visit, the next to run
  uint32_t x;        // F32 residual stream
  uint32_t n, r;     // a layer's input and its update
  uint32_t gate;     // where the update's gate is in the table, or NONE without an update
  uint32_t fresh;    // x holds nothing yet
  uint32_t state, input, sum; // F32 loop state and input block, BF16 loop input
  uint32_t down, up;          // adapter
  uint32_t wide, wide2;       // MLP, and GDP projections with their convolution
  uint32_t logits, z, y, normed;       // GDP
  uint32_t q, k, v, context, partial;  // attention
} step;

enum { NONE = UINT32_MAX };

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

static uint32_t take(dory2_graph *f, uint64_t bytes) {
  return qd_scratch_alloc(&f->scratch, bytes, f->error, sizeof f->error);
}

// y[rows, stride] from column on.
static void project(step *s, uint32_t x, qd_matrix w, uint32_t y, uint32_t K, uint32_t N,
                    uint32_t stride, uint32_t column) {
  if (!w.bits && s->rows > 16u && stride == N)
    EMIT(&s->g, "dflash_bf16_linear_large", B(x, w.weight, y), B(K, N, s->rows), N / 64u,
         up(s->rows, 64u), 1, 128);
  else
    qd_matrix_project(&s->g, x, w, y, K, N, s->rows, 0, stride, column);
}

// Add the update that is still open to x, then normalize x into n.
static void normalize(step *s, uint32_t weight, uint32_t block) {
  const dory2_graph *f = s->f;
  EMIT(&s->g, "dory2_norm", B(s->x, s->r, weight, f->w.table, s->n),
       B(f->c.hidden, qd_f32_bits(f->c.eps), s->gate, block, s->fresh), 1, s->rows, 1,
       256);
  s->gate = NONE;
  s->fresh = 0;
}

static void mlp(step *s, const dory2_layer *l) {
  const uint32_t H = s->f->c.hidden, F = s->f->c.inter;
  project(s, s->n, l->up, s->wide, H, F, F, 0);
  EMIT(&s->g, "nh_relu2", B(s->wide, s->wide2), B(s->rows * F), up(s->rows * F, 256u), 1, 1, 256);
  project(s, s->wide2, l->down, s->r, F, H, H, 0);
}

static void convolve(step *s, const dory2_layer *l, const dory2_visit *v, uint32_t rows,
                     uint32_t out, uint32_t next) {
  const uint32_t C = dory2_channels(&s->f->c);
  EMIT(&s->g, "ncg_conv", B(rows, v->a, l->conv, out, next, s->f->dummy),
       B(s->rows, C, C, 0, DORY2_CONV), up(C, 256u), 1, 1, 256);
}

static void recur(step *s, const dory2_layer *l, const dory2_visit *v, uint32_t convolved,
                  uint32_t logits, uint32_t next) {
  const dory2_config *c = &s->f->c;
  EMIT(&s->g, "dory2_gdp", B(convolved, logits, l->a_log, l->dt_bias, v->b, next, s->y),
       B(s->rows, c->value_heads, c->key_heads), c->value_heads, 1, 1, 128);
}

static void gdp(step *s, const dory2_layer *l, const dory2_visit *v) {
  const dory2_config *c = &s->f->c;
  const uint32_t H = c->hidden, C = dory2_channels(c), K = c->key_heads * DORY2_KEY_DIM;
  const uint32_t V = DORY2_STEPS * H, J = DORY2_STEPS * K;
  const uint32_t rows = s->verify ? v->rows : s->wide, logits = s->verify ? v->logits : s->logits;
  project(s, s->n, l->v, rows, H, V, C, 0);
  project(s, s->n, l->k, rows, H, J, C, V);
  project(s, s->n, l->q, rows, H, K, C, V + J);
  project(s, s->n, l->logits, logits, H, dory2_gates(c), dory2_gates(c), 0);
  project(s, s->n, l->gate, s->z, H, H, H, 0);
  convolve(s, l, v, rows, s->wide2, s->verify ? s->f->spare_a : v->a);
  recur(s, l, v, s->wide2, logits, s->verify ? s->f->spare_b : v->b);
  EMIT(&s->g, "dory2_gdp_norm", B(s->y, s->z, l->out_norm, s->normed),
       B(H / c->key_heads, c->key_heads, qd_f32_bits(1e-5f)), c->key_heads, s->rows, 1, 32);
  project(s, s->normed, l->out, s->r, H, H, H, 0);
}

// Threadgroups that split one row's keys, a power of two to keep the saved graphs few.
static uint32_t split_keys(uint32_t span, uint32_t rows, uint32_t gpu_cores) {
  uint32_t parts = mg15_decode_parts_for(span, rows, 0, 0, gpu_cores), n = 1;
  while (n < parts)
    n *= 2u;
  return n;
}

static void attention(step *s, const dory2_layer *l, const dory2_visit *v) {
  const dory2_config *c = &s->f->c;
  const uint32_t H = c->hidden, KV = dory2_kv_dim(c), rows = s->rows;
  project(s, s->n, l->q, s->q, H, H, H, 0);
  project(s, s->n, l->k, s->k, H, KV, KV, 0);
  project(s, s->n, l->v, s->v, H, KV, KV, 0);
  EMIT(&s->g, "mg15_kv_append", B(s->k, s->v, v->a, v->b), B(KV, rows, s->start, s->f->capacity),
       up(rows * KV, 256u), 1, 1, 256);
  if (rows >= 16u) {
    EMIT(&s->g, "mg15_prefill_global", B(s->q, v->a, v->b, s->context),
         B(s->start, rows, s->f->capacity, c->heads, c->kv_heads, 0), c->heads, up(rows, 16u), 1, 32);
  } else {
    const uint32_t parts = split_keys(s->start + rows, s->verify ? 1u : rows, s->f->gpu_cores);
    EMIT(&s->g, "mg15_global_gqa_parts", B(s->q, v->a, v->b, s->partial),
         B(s->start, parts, c->heads, c->kv_heads), c->heads, parts, rows, 32);
    EMIT(&s->g, "mg15_attn_merge", B(s->partial, s->context), B(parts, c->heads), c->heads, rows, 1,
         DORY2_HEAD_DIM);
  }
  project(s, s->context, l->out, s->r, H, H, H, 0);
}

static void layer(step *s, uint32_t i, uint32_t loop) {
  const dory2_graph *f = s->f;
  const dory2_config *c = &f->c;
  const dory2_layer *l = &f->w.layer[i];
  const uint32_t H = c->hidden, block = dory2_block_at(c, i, loop);
  normalize(s, l->norm, block);
  if (i >= c->first) {
    project(s, s->n, l->adapter_down, s->down, H, c->rank, c->rank, 0);
    EMIT(&s->g, "dory2_scale", B(s->down, f->w.table), B(c->rank, block + 3u * H), c->rank / 64u,
         s->rows, 1, 64);
    project(s, s->down, l->adapter_up, s->up, c->rank, H, H, 0);
    EMIT(&s->g, "nh_add", B(s->n, s->up, s->n), B(s->rows * H), up(s->rows * H, 256u), 1, 1, 256);
  }
  if (c->kind[i] == DORY2_MLP)
    mlp(s, l);
  else if (c->kind[i] == DORY2_GDP)
    gdp(s, l, &f->visit[s->visit++]);
  else
    attention(s, l, &f->visit[s->visit++]);
  s->gate = block + 2u * H;
}

// End the block that ran before loop `next`: take the step of the state, and add the
// input block to it for the loop to come.
static void boundary(step *s, uint32_t next) {
  const dory2_graph *f = s->f;
  const dory2_config *c = &f->c;
  const uint32_t H = c->hidden;
  if (next)
    project(s, s->sum, f->w.update, s->up, H, H, H, 0);
  EMIT(&s->g, "dory2_loop", B(s->x, s->r, s->state, s->input, s->up, f->w.table, s->sum),
       B(H, s->gate, next ? dory2_seam_at(c, next - 1u) + 3u * H : 0, dory2_bias_at(c), !next,
         next == c->loops),
       up(H, 256u), s->rows, 1, 256);
  s->gate = NONE;
  if (next && next < c->loops)
    EMIT(&s->g, "dory2_entry", B(s->x, f->w.entry_norm, s->input, f->w.table),
         B(H, qd_f32_bits(c->eps), dory2_seam_at(c, next)), 1, s->rows, 1, 256);
}

static void take_scratch(step *s) {
  dory2_graph *f = s->f;
  const dory2_config *c = &f->c;
  const uint64_t m = s->rows, H = c->hidden, C = dory2_channels(c);
  const uint64_t widest = c->inter > C ? c->inter : C;
  s->x = take(f, m * H * 4u), s->state = take(f, m * H * 4u), s->input = take(f, m * H * 4u);
  s->n = take(f, m * H * 2u), s->r = take(f, m * H * 2u), s->sum = take(f, m * H * 2u);
  s->down = take(f, m * c->rank * 2u), s->up = take(f, m * H * 2u);
  s->wide = take(f, m * widest * 2u), s->wide2 = take(f, m * widest * 2u);
  s->y = take(f, m * H * 4u);
  // GDP and attention never run at once, so they share these.
  s->z = s->q = take(f, m * H * 2u), s->normed = s->context = take(f, m * H * 2u);
  s->logits = s->k = take(f, m * (dory2_gates(c) > dory2_kv_dim(c) ? dory2_gates(c) : dory2_kv_dim(c)) * 2u);
  s->v = take(f, m * dory2_kv_dim(c) * 2u);
  if (s->rows < 16u)
    s->partial = take(f, m * c->heads *
                             split_keys(s->start + s->rows, s->verify ? 1u : s->rows, f->gpu_cores) *
                             (DORY2_HEAD_DIM + 2u) * 4u);
}

static int finish(step *s, uint32_t *count) {
  dory2_graph *f = s->f;
  if (s->g.failed || f->error[0]) {
    if (!f->error[0])
      snprintf(f->error, sizeof f->error, "cannot build the Dory2.0 graph");
    return -1;
  }
  *count = s->g.count;
  return 0;
}

int dory2_graph_build(dory2_graph *f, uint32_t start, uint32_t rows, int output, qd_op *ops,
                      uint32_t max_ops, uint32_t *count) {
  const dory2_config *c = &f->c;
  const uint32_t H = c->hidden, V = c->vocab;
  *count = 0;
  f->error[0] = 0;
  if (!rows || start > f->capacity || rows > f->capacity - start ||
      (output == DORY2_VERIFY && rows > DORY2_VERIFY_ROWS)) {
    snprintf(f->error, sizeof f->error, "cannot run %u Dory2.0 rows at position %u of %u", rows,
             start, f->capacity);
    return -1;
  }
  step s = {.f = f, .start = start, .rows = rows, .verify = output == DORY2_VERIFY, .gate = NONE,
            .g = {.ops = ops, .max = max_ops, .error = f->error, .error_size = sizeof f->error}};
  qd_scratch_reset(&f->scratch);
  take_scratch(&s);
  if (f->error[0])
    return -1;
  // The embedding is the first update: block 0 of the table has a gate of one.
  EMIT(&s.g, "q35_embed", B(f->io_ids, f->w.embed, s.r), B(H), up(H, 256u), rows, 1, 256);
  s.gate = 2u * H;
  s.fresh = 1;
  for (uint32_t i = 0; i < c->first; ++i)
    layer(&s, i, 0);
  for (uint32_t t = 0; t < c->loops; ++t) {
    boundary(&s, t);
    for (uint32_t i = c->first; i < c->first + c->middle; ++i)
      layer(&s, i, t);
  }
  boundary(&s, c->loops);
  // Without logits nothing reads what follows the last layer with state.
  for (uint32_t i = c->first + c->middle; i < c->layers && (output || s.visit < f->visits); ++i)
    layer(&s, i, 0);
  if (output) {
    normalize(&s, f->w.norm, 0);
    uint32_t last = s.n;
    if (s.verify) {
      project(&s, s.n, f->w.head, f->logits, H, V, V, 0);
      EMIT(&s.g, "vocab_argmax_rows_p1", B(f->logits, f->row_vals, f->row_ids), B(V, 64), 64, rows,
           1, 256);
      EMIT(&s.g, "vocab_argmax_rows_p2", B(f->row_vals, f->row_ids, f->row_tokens), B(64), 1, rows,
           1, 64);
    } else {
      if (rows > 1u)
        qd_op_copy(&s.g, s.n, last = s.up, H, (rows - 1u) * H, 0);
      qd_matrix_project(&s.g, last, f->w.head, f->logits, H, V, 1, 0, V, 0);
      qd_op_argmax(&s.g, f->logits, 0, f->pairs, f->token, f->dummy, V, 0, 0, 0);
    }
  }
  return finish(&s, count);
}

int dory2_graph_commit(dory2_graph *f, uint32_t rows, qd_op *ops, uint32_t max_ops,
                       uint32_t *count) {
  *count = 0;
  f->error[0] = 0;
  step s = {.f = f, .rows = rows,
            .g = {.ops = ops, .max = max_ops, .error = f->error, .error_size = sizeof f->error}};
  if (!rows || rows > DORY2_VERIFY_ROWS) {
    snprintf(f->error, sizeof f->error, "cannot keep %u Dory2.0 rows", rows);
    return -1;
  }
  qd_scratch_reset(&f->scratch);
  s.wide = take(f, (uint64_t)rows * dory2_channels(&f->c) * 2u);
  s.y = take(f, (uint64_t)rows * f->c.hidden * 4u);
  for (uint32_t i = 0; i < f->visits && !f->error[0]; ++i) {
    const dory2_visit *v = &f->visit[i];
    const dory2_layer *l = &f->w.layer[v->layer];
    if (f->c.kind[v->layer] != DORY2_GDP)
      continue;
    convolve(&s, l, v, v->rows, s.wide, v->a);
    recur(&s, l, v, s.wide, v->logits, v->b);
  }
  return finish(&s, count);
}

int dory2_graph_prime(dory2_graph *f, uint32_t chunk, int verify, qd_op *ops, uint32_t max_ops) {
  uint32_t rows = chunk < f->capacity ? chunk : f->capacity, count;
  int st = dory2_graph_build(f, 0, rows, DORY2_LAST, ops, max_ops, &count);
  // Short batches also hold attention partials, which grow with the context.
  for (uint32_t m = rows < 15u ? rows : 15u; m && !st; --m)
    st = dory2_graph_build(f, f->capacity - m, m, DORY2_LAST, ops, max_ops, &count);
  for (uint32_t m = f->capacity < DORY2_VERIFY_ROWS ? f->capacity : DORY2_VERIFY_ROWS;
       verify && m && !st; --m)
    st = dory2_graph_build(f, f->capacity - m, m, DORY2_VERIFY, ops, max_ops, &count) ||
         dory2_graph_commit(f, m, ops, max_ops, &count);
  return st;
}
