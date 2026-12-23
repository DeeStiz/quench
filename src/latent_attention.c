// Latent attention ops; see latent_attention.h.
#include "latent_attention.h"

#define BIT(n) ((uint16_t)(1u << (n)))
#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, name, bufs, params, gx, gy, gz, width)                                             \
  q35_emit(g, name, bufs, sizeof(bufs) / sizeof(uint32_t), params,                                 \
           sizeof(params) / sizeof(uint32_t), gx, gy, gz, width)

static const qd_signature k_signatures[] = {
    {"latent_append", 4, BIT(3), 0},   {"latent_query", 4, BIT(2) | BIT(3), 0},
    {"latent_heads_q4", 5, BIT(4), 0}, {"latent_heads_q5", 5, BIT(4), 0},
    {"latent_heads_q6", 5, BIT(4), 0}, {"latent_heads_q8", 5, BIT(4), 0},
    {"latent_spans", 4, BIT(3), 0},    {"latent_merge", 2, BIT(1), 0},
    {"latent_tiles", 2, BIT(0) | BIT(1), 0},
    {"latent_prefill", 4, BIT(3), 0},  {"latent_join", 2, BIT(1), 0},
};

int qd_latent_register(void) {
  return q35_ops_register() || q35_step_register() ||
         qd_register_signatures(k_signatures, sizeof k_signatures / sizeof *k_signatures);
}

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

static uint32_t take(qd_scratch_pool *pool, uint64_t bytes, int *failed, char *error,
                     size_t size) {
  uint32_t h = *failed ? 0 : qd_scratch_alloc(pool, bytes, error, size);
  *failed |= !h;
  return h;
}
#define TAKE(bytes) take(pool, bytes, &failed, error, size)

// Threadgroups that split one row's keys, a power of two: every other count
// would need saved graphs of its own.
static uint32_t split_keys(uint32_t keys) {
  uint32_t n = 1;
  while (n < 64u && keys > n * 128u)
    n *= 2u;
  return n;
}

int qd_latent_take_step(qd_latent_work *w, const qd_latent_shape *a, qd_scratch_pool *pool,
                        uint32_t rows, uint32_t keys, char *error, size_t size) {
  int failed = 0;
  uint64_t m = rows, heads = m * a->heads;
  *w = (qd_latent_work){.parts = split_keys(keys)};
  w->low = TAKE(m * a->q_rank * 2u);
  w->scaled = TAKE(m * a->q_rank * 2u);
  w->squares = TAKE(m * (a->q_rank / Q35_STEP_SPAN) * 4u);
  w->query = TAKE(heads * QD_LATENT_QUERY * 2u);
  w->plain = TAKE(heads * QD_LATENT_PLAIN * 2u);
  w->rotary = TAKE(heads * QD_LATENT_ROTARY * 2u);
  w->embedded = TAKE(heads * QD_LATENT * 2u);
  w->kv = TAKE(m * QD_LATENT_ROW * 2u);
  w->partial = TAKE(heads * w->parts * (QD_LATENT + 2u) * 4u);
  w->averaged = TAKE(heads * QD_LATENT * 2u);
  w->context = TAKE(heads * QD_LATENT_VALUE * 2u);
  return failed ? -1 : 0;
}

int qd_latent_take_chunk(qd_latent_work *w, const qd_latent_shape *a, qd_scratch_pool *pool,
                         uint32_t rows, char *error, size_t size) {
  int failed = 0;
  uint64_t m = rows, tiles = up(rows, 16), heads = tiles * 16u * a->heads;
  *w = (qd_latent_work){0};
  w->low = TAKE(m * a->q_rank * 2u);
  w->scaled = TAKE(m * a->q_rank * 2u);
  w->query = TAKE(m * a->heads * QD_LATENT_QUERY * 2u);
  w->plain = TAKE(heads * QD_LATENT_PLAIN * 2u);
  w->rotary = TAKE(heads * QD_LATENT_ROTARY * 2u);
  w->embedded = TAKE(heads * QD_LATENT * 2u);
  w->kv = TAKE(m * QD_LATENT_ROW * 2u);
  w->averaged = TAKE(heads * QD_LATENT * 2u);
  w->values = TAKE(heads * QD_LATENT_VALUE * 2u);
  w->owner = TAKE(tiles * a->heads * 4u);
  w->runs = TAKE((1u + (uint64_t)up(rows, 64) * a->heads) * 4u);
  w->context = TAKE(m * a->heads * QD_LATENT_VALUE * 2u);
  return failed ? -1 : 0;
}

static void append(q35_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                   const qd_latent_work *w, uint32_t start, uint32_t rows) {
  EMIT(g, "latent_append", B(w->kv, l->kv_norm, a->frequencies, l->cache),
       B(start, q35_f32_bits(a->eps)), 1, rows, 1, 256);
}

// Split each query head into its plain part and its rotated part. Head h of row
// r goes to vector h * head + r * row.
static void split(q35_graph *g, const qd_latent_shape *a, const qd_latent_work *w, uint32_t start,
                  uint32_t rows, uint32_t head, uint32_t row) {
  EMIT(g, "latent_query", B(w->query, a->frequencies, w->plain, w->rotary),
       B(a->heads, start, head, row), a->heads, rows, 1, 128);
}

// y[r, h, N] = x[r, h, K] . W[h]^T for a few rows.
static void by_head(q35_graph *g, const qd_latent_shape *a, q35_matrix w, uint32_t x, uint32_t y,
                    uint32_t K, uint32_t N, uint32_t rows) {
  EMIT(g,
       w.bits == 4   ? "latent_heads_q4"
       : w.bits == 5 ? "latent_heads_q5"
       : w.bits == 6 ? "latent_heads_q6"
                     : "latent_heads_q8",
       B(x, w.weight, w.scales, w.biases, y), B(K, N, w.group, a->heads), up(N, 256), a->heads,
       rows, 256);
}

void qd_latent_step(q35_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                    const qd_latent_work *w, const q35_step *s, uint32_t start) {
  uint32_t rows = s->rows, heads = a->heads;
  q35_step low = {.x = w->low, .scaled = w->scaled, .squares = w->squares, .H = a->q_rank,
                  .rows = rows, .eps = a->eps, .verify = s->verify};
  q35_step_project(g, s, l->q_down, w->low, a->q_rank);
  q35_step_project(g, s, l->kv_down, w->kv, QD_LATENT_ROW);
  q35_step_norm(g, &low, l->q_norm);
  append(g, a, l, w, start, rows);
  q35_step_project(g, &low, l->q_up, w->query, heads * QD_LATENT_QUERY);
  split(g, a, w, start, rows, 1, heads);
  by_head(g, a, l->embed, w->plain, w->embedded, QD_LATENT_PLAIN, QD_LATENT, rows);
  uint32_t groups = heads / QD_LATENT_HEADS;
  EMIT(g, "latent_spans", B(w->embedded, w->rotary, l->cache, w->partial),
       B(start, w->parts, heads), groups, w->parts, rows, 32);
  EMIT(g, "latent_merge", B(w->partial, w->averaged), B(w->parts, heads), heads, rows, 1, 256);
  by_head(g, a, l->unembed, w->averaged, w->context, QD_LATENT, QD_LATENT_VALUE, rows);
}

static void project(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y, uint32_t K, uint32_t N,
                    uint32_t rows) {
  if (q35_matrix_tile(g, x, w, y, K, N, rows, N, 0))
    g->failed = 1;
}

// y[h, r, N] = x[h, r, K] . W[h]^T: src/staged.metal's product of a bank of
// matrices, with whole tiles of 16 rows for each.
static void bank(q35_graph *g, const qd_latent_shape *a, const qd_latent_work *w, uint32_t x,
                 q35_matrix m, uint32_t y, uint32_t K, uint32_t N, uint32_t rows) {
  EMIT(g,
       m.bits == 4   ? "affine_staged_q4"
       : m.bits == 5 ? "affine_staged_q5"
       : m.bits == 6 ? "affine_staged_q6"
                     : "affine_staged_q8",
       B(x, m.weight, m.scales, m.biases, y, w->owner, w->runs),
       B(K, N, up(rows, 16) * 16u * a->heads, m.group, 2, 1), N / 64u, up(rows, 64) * a->heads, 1,
       128);
}

void qd_latent_begin(q35_graph *g, const qd_latent_shape *a, const qd_latent_work *w,
                     uint32_t rows) {
  EMIT(g, "latent_tiles", B(w->owner, w->runs), B(a->heads, up(rows, 16)),
       up(a->heads * up(rows, 16), 256), 1, 1, 256);
}

void qd_latent_append(q35_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                      const qd_latent_work *w, uint32_t x, uint32_t start, uint32_t rows) {
  project(g, x, l->kv_down, w->kv, a->hidden, QD_LATENT_ROW, rows);
  append(g, a, l, w, start, rows);
}

void qd_latent_attend(q35_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                      const qd_latent_work *w, uint32_t x, uint32_t start, uint32_t rows) {
  uint32_t R = a->q_rank, padded = up(rows, 16) * 16u;
  project(g, x, l->q_down, w->low, a->hidden, R, rows);
  q35_op_rmsnorm(g, w->low, l->q_norm, w->scaled, R, a->eps, 0, rows, 1, R, 0, R, 0);
  project(g, w->scaled, l->q_up, w->query, R, a->heads * QD_LATENT_QUERY, rows);
  split(g, a, w, start, rows, padded, 1);
  bank(g, a, w, w->plain, l->embed, w->embedded, QD_LATENT_PLAIN, QD_LATENT, rows);
  EMIT(g, "latent_prefill", B(w->embedded, w->rotary, l->cache, w->averaged),
       B(start, rows, padded), a->heads, up(rows, 16), 1, 128);
  bank(g, a, w, w->averaged, l->unembed, w->values, QD_LATENT, QD_LATENT_VALUE, rows);
  EMIT(g, "latent_join", B(w->values, w->context), B(a->heads, padded), a->heads, rows, 1, 64);
}
