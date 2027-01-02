// Latent attention ops; see latent_attention.h.
#include "latent_attention.h"
#include "hardware.h"

#define BIT(n) ((uint16_t)(1u << (n)))
#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, name, bufs, params, gx, gy, gz, width)                                             \
  qd_emit(g, name, bufs, sizeof(bufs) / sizeof(uint32_t), params,                                 \
          sizeof(params) / sizeof(uint32_t), gx, gy, gz, width)

static const qd_signature k_signatures[] = {
    {"latent_append", 4, BIT(3), 0},     {"latent_append_256", 4, BIT(3), 0},
    {"latent_query", 4, BIT(2) | BIT(3), 0}, {"latent_query_256", 4, BIT(2) | BIT(3), 0},
    {"latent_heads_bf16", 3, BIT(2), 0}, {"latent_bank_bf16", 3, BIT(2), 0},
    {"latent_heads_q4", 5, BIT(4), 0},   {"latent_heads_q5", 5, BIT(4), 0},
    {"latent_heads_q6", 5, BIT(4), 0},   {"latent_heads_q8", 5, BIT(4), 0},
    {"latent_spans", 4, BIT(3), 0},      {"latent_spans_256", 4, BIT(3), 0},
    {"latent_merge", 2, BIT(1), 0},      {"latent_merge_256", 2, BIT(1), 0},
    {"latent_tiles", 2, BIT(0) | BIT(1), 0},
    {"latent_prefill", 4, BIT(3), 0},    {"latent_prefill_256", 4, BIT(3), 0},
    {"latent_join", 2, BIT(1), 0},       {"latent_join_256", 2, BIT(1), 0},
    {"latent_turn_queries", 2, BIT(0), 0},
    {"latent_matrices_q4", 4, BIT(3), 0}, {"latent_matrices_q5", 4, BIT(3), 0},
    {"latent_matrices_q6", 4, BIT(3), 0}, {"latent_matrices_q8", 4, BIT(3), 0},
    {"latent_expand", 5, BIT(3) | BIT(4), 0},
};

int qd_latent_register(void) {
  return qd_ops_register() || qd_step_register() ||
         qd_register_signatures(k_signatures, sizeof k_signatures / sizeof *k_signatures);
}

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

static bool is_256(const qd_latent_shape *a) { return qd_latent_dim(a) == 256u; }

static float softmax_scale(const qd_latent_shape *a) {
  if (a->scale > 0.0f)
    return a->scale;
  return is_256(a) ? 0.088388347648f : 0.0625f; // 1 / sqrt(128) or 1 / sqrt(256)
}

static uint32_t take(qd_scratch_pool *pool, uint64_t bytes, int *failed, char *error,
                     size_t size) {
  uint32_t h = *failed ? 0 : qd_scratch_alloc(pool, bytes, error, size);
  *failed |= !h;
  return h;
}
#define TAKE(bytes) take(pool, bytes, &failed, error, size)

// Threadgroups that split one row's keys, a power of two: every other count
// would need saved graphs of its own.
static uint32_t split_keys(uint32_t keys, uint32_t gpu_cores) {
  uint32_t cap = qd_hardware_scale_parts_pow2(64u, 8u, 128u, gpu_cores);
  uint32_t n = 1;
  while (n < cap && keys > n * 128u)
    n *= 2u;
  return n;
}

int qd_latent_take_step(qd_latent_work *w, const qd_latent_shape *a, qd_scratch_pool *pool,
                        uint32_t rows, uint32_t keys, char *error, size_t size) {
  int failed = 0;
  uint32_t L = qd_latent_dim(a), P = qd_latent_plain(a), V = qd_latent_value(a);
  uint32_t Q = P + QD_LATENT_ROTARY, R = L + QD_LATENT_ROTARY;
  uint64_t m = rows, heads = m * a->heads;
  *w = (qd_latent_work){.parts = split_keys(keys, a->gpu_cores)};
  w->low = TAKE(m * a->q_rank * 2u);
  w->scaled = TAKE(m * a->q_rank * 2u);
  w->squares = TAKE(m * (a->q_rank / QD_STEP_SPAN) * 4u);
  w->query = TAKE(heads * Q * 2u);
  w->plain = TAKE(heads * P * 2u);
  w->rotary = TAKE(heads * QD_LATENT_ROTARY * 2u);
  w->embedded = TAKE(heads * L * 2u);
  w->kv = TAKE(m * R * 2u);
  w->partial = TAKE(heads * w->parts * (L + 2u) * 4u);
  w->averaged = TAKE(heads * L * 2u);
  w->context = TAKE(heads * V * 2u);
  return failed ? -1 : 0;
}

// Rows of 256 channels for the keys, and as many for the values: every head's if
// that takes up to 192 MiB, and else at least four heads', so that a dispatch
// still fills the GPU.
static uint64_t expanded_rows(const qd_latent_shape *a, uint32_t capacity) {
  uint64_t all = (uint64_t)a->heads * capacity, room = (192ull << 20) / (4u * QD_LATENT_QUERY);
  room = room > 4ull * capacity ? room : 4ull * capacity;
  return all < room ? all : room;
}

int qd_latent_take_chunk(qd_latent_work *w, const qd_latent_shape *a, qd_scratch_pool *pool,
                         uint32_t rows, uint32_t capacity, char *error, size_t size) {
  int failed = 0;
  uint32_t L = qd_latent_dim(a), P = qd_latent_plain(a), V = qd_latent_value(a);
  uint32_t Q = P + QD_LATENT_ROTARY, R = L + QD_LATENT_ROTARY;
  uint64_t m = rows, tiles = up(rows, 16), heads = tiles * 16u * a->heads;
  *w = (qd_latent_work){0};
  w->low = TAKE(m * a->q_rank * 2u);
  w->scaled = TAKE(m * a->q_rank * 2u);
  w->query = TAKE(m * a->heads * Q * 2u);
  w->kv = TAKE(m * R * 2u);
  w->context = TAKE(m * a->heads * V * 2u);
  if (!is_256(a) && rows >= QD_LATENT_EXPAND_ROWS) {
    w->room = expanded_rows(a, capacity);
    w->embed = TAKE((uint64_t)a->heads * QD_LATENT * QD_LATENT_PLAIN * 2u);
    w->unembed = TAKE((uint64_t)a->heads * QD_LATENT * QD_LATENT_VALUE * 2u);
    w->keys = TAKE(w->room * QD_LATENT_QUERY * 2u);
    w->heads_values = TAKE(w->room * QD_LATENT_VALUE * 2u);
    return failed ? -1 : 0;
  }
  w->plain = TAKE(heads * P * 2u);
  w->rotary = TAKE(heads * QD_LATENT_ROTARY * 2u);
  w->embedded = TAKE(heads * L * 2u);
  w->averaged = TAKE(heads * L * 2u);
  w->values = TAKE(heads * V * 2u);
  if (!is_256(a)) {
    w->owner = TAKE(tiles * a->heads * 4u);
    w->runs = TAKE((1u + (uint64_t)up(rows, 64) * a->heads) * 4u);
  }
  return failed ? -1 : 0;
}

static void append(qd_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                   const qd_latent_work *w, uint32_t start, uint32_t rows) {
  EMIT(g, is_256(a) ? "latent_append_256" : "latent_append",
       B(w->kv, l->kv_norm, a->frequencies, l->cache), B(start, qd_f32_bits(a->eps)), 1, rows, 1,
       256);
}

// Split each query head into its plain part and its rotated part. Head h of row
// r goes to vector h * head + r * row.
static void split(qd_graph *g, const qd_latent_shape *a, const qd_latent_work *w, uint32_t start,
                  uint32_t rows, uint32_t head, uint32_t row) {
  if (is_256(a)) {
    EMIT(g, "latent_query_256", B(w->query, a->frequencies, w->plain, w->rotary),
         B(a->heads, start, head, row, qd_f32_bits(a->llama4_beta), a->llama4_orig), a->heads,
         rows, 1, 64);
    return;
  }
  EMIT(g, "latent_query", B(w->query, a->frequencies, w->plain, w->rotary),
       B(a->heads, start, head, row), a->heads, rows, 1, 128);
}

// y[r, h, N] = x[r, h, K] . W[h]^T for a few rows.
static void by_head(qd_graph *g, const qd_latent_shape *a, qd_matrix w, uint32_t x, uint32_t y,
                    uint32_t K, uint32_t N, uint32_t rows) {
  if (!w.bits) {
    EMIT(g, "latent_heads_bf16", B(x, w.weight, y), B(K, N, a->heads), up(N, 256), a->heads, rows,
         256);
    return;
  }
  EMIT(g,
       w.bits == 4   ? "latent_heads_q4"
       : w.bits == 5 ? "latent_heads_q5"
       : w.bits == 6 ? "latent_heads_q6"
                     : "latent_heads_q8",
       B(x, w.weight, w.scales, w.biases, y), B(K, N, w.group, a->heads), up(N, 256), a->heads,
       rows, 256);
}

void qd_latent_step(qd_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                    const qd_latent_work *w, const qd_step *s, uint32_t start) {
  uint32_t rows = s->rows, heads = a->heads;
  uint32_t L = qd_latent_dim(a), P = qd_latent_plain(a), V = qd_latent_value(a);
  uint32_t Q = P + QD_LATENT_ROTARY, R = L + QD_LATENT_ROTARY;
  qd_step low = {.x = w->low, .scaled = w->scaled, .squares = w->squares, .H = a->q_rank,
                 .rows = rows, .eps = a->eps, .verify = s->verify};
  qd_step_project(g, s, l->q_down, w->low, a->q_rank);
  qd_step_project(g, s, l->kv_down, w->kv, R);
  qd_step_norm(g, &low, l->q_norm);
  append(g, a, l, w, start, rows);
  qd_step_project(g, &low, l->q_up, w->query, heads * Q);
  split(g, a, w, start, rows, 1, heads);
  by_head(g, a, l->embed, w->plain, w->embedded, P, L, rows);
  uint32_t groups = heads / QD_LATENT_HEADS;
  if (is_256(a)) {
    EMIT(g, "latent_spans_256", B(w->embedded, w->rotary, l->cache, w->partial),
         B(start, w->parts, heads, qd_f32_bits(softmax_scale(a))), groups, w->parts, rows, 32);
    EMIT(g, "latent_merge_256", B(w->partial, w->averaged), B(w->parts, heads), heads, rows, 1,
         256);
  } else {
    EMIT(g, "latent_spans", B(w->embedded, w->rotary, l->cache, w->partial),
         B(start, w->parts, heads), groups, w->parts, rows, 32);
    EMIT(g, "latent_merge", B(w->partial, w->averaged), B(w->parts, heads), heads, rows, 1, 256);
  }
  by_head(g, a, l->unembed, w->averaged, w->context, L, V, rows);
}

static void project(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y, uint32_t K, uint32_t N,
                    uint32_t rows) {
  if (qd_matrix_tile(g, x, w, y, K, N, rows, N, 0))
    g->failed = 1;
}

// y[h, r, N] = x[h, r, K] . W[h]^T: BF16 cooperative tensor bank, or
// src/staged.metal's quantized bank with whole tiles of 16 rows for each.
static void bank(qd_graph *g, const qd_latent_shape *a, const qd_latent_work *w, uint32_t x,
                 qd_matrix m, uint32_t y, uint32_t K, uint32_t N, uint32_t rows) {
  uint32_t padded = up(rows, 16) * 16u;
  if (!m.bits) {
    EMIT(g, "latent_bank_bf16", B(x, m.weight, y), B(K, N, padded), N / 64u, padded / 16u,
         a->heads, 64);
    return;
  }
  EMIT(g,
       m.bits == 4   ? "affine_staged_q4"
       : m.bits == 5 ? "affine_staged_q5"
       : m.bits == 6 ? "affine_staged_q6"
                     : "affine_staged_q8",
       B(x, m.weight, m.scales, m.biases, y, w->owner, w->runs),
       B(K, N, padded * a->heads, m.group, 2, 1), N / 64u, up(rows, 64) * a->heads, 1, 128);
}

void qd_latent_begin(qd_graph *g, const qd_latent_shape *a, const qd_latent_work *w,
                     uint32_t rows) {
  if (is_256(a) || rows >= QD_LATENT_EXPAND_ROWS)
    return;
  EMIT(g, "latent_tiles", B(w->owner, w->runs), B(a->heads, up(rows, 16)),
       up(a->heads * up(rows, 16), 256), 1, 1, 256);
}

void qd_latent_append(qd_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                      const qd_latent_work *w, uint32_t x, uint32_t start, uint32_t rows) {
  project(g, x, l->kv_down, w->kv, a->hidden, qd_latent_dim(a) + QD_LATENT_ROTARY, rows);
  append(g, a, l, w, start, rows);
}

// m unpacked, BF16 [heads, N, K], or transposed.
static void unpack(qd_graph *g, const qd_latent_shape *a, qd_matrix m, uint32_t out, uint32_t N,
                   uint32_t K, uint32_t transpose) {
  EMIT(g,
       m.bits == 4   ? "latent_matrices_q4"
       : m.bits == 5 ? "latent_matrices_q5"
       : m.bits == 6 ? "latent_matrices_q6"
                     : "latent_matrices_q8",
       B(m.weight, m.scales, m.biases, out), B(a->heads, N, K, m.group, transpose),
       a->heads * (N * K / 4096u), 1, 1, 256);
}

// Attention over the keys and values of every head, for as many heads at a time
// as there is room for.
static void attend_expanded(qd_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                            const qd_latent_work *w, uint32_t start, uint32_t rows) {
  uint32_t keys = start + rows;
  uint64_t fit = w->room / keys;
  uint32_t some = fit < a->heads ? (uint32_t)fit : a->heads;
  EMIT(g, "latent_turn_queries", B(w->query, a->frequencies), B(a->heads, start), a->heads, rows, 1,
       32);
  unpack(g, a, l->embed, w->embed, QD_LATENT, QD_LATENT_PLAIN, 0);
  unpack(g, a, l->unembed, w->unembed, QD_LATENT_VALUE, QD_LATENT, 1);
  for (uint32_t first = 0; first < a->heads; first += some) {
    uint32_t heads = a->heads - first < some ? a->heads - first : some;
    EMIT(g, "latent_expand", B(l->cache, w->embed, w->unembed, w->keys, w->heads_values),
         B(first, keys), heads, up(keys, 16), 2, 256);
    EMIT(g, "q35_attention_prefill", B(w->query, w->keys, w->heads_values, w->context),
         B(start, rows, keys, a->heads, a->heads, QD_LATENT_QUERY, qd_f32_bits(0.0625f), first),
         heads, up(rows, 64), 1, 256);
  }
}

void qd_latent_attend(qd_graph *g, const qd_latent_shape *a, const qd_latent_layer *l,
                      const qd_latent_work *w, uint32_t x, uint32_t start, uint32_t rows) {
  uint32_t L = qd_latent_dim(a), P = qd_latent_plain(a), V = qd_latent_value(a);
  uint32_t Q = P + QD_LATENT_ROTARY;
  uint32_t R = a->q_rank, padded = up(rows, 16) * 16u;
  project(g, x, l->q_down, w->low, a->hidden, R, rows);
  qd_op_rmsnorm(g, w->low, l->q_norm, w->scaled, R, a->eps, 0, rows, 1, R, 0, R, 0);
  project(g, w->scaled, l->q_up, w->query, R, a->heads * Q, rows);
  if (!is_256(a) && rows >= QD_LATENT_EXPAND_ROWS) {
    attend_expanded(g, a, l, w, start, rows);
    return;
  }
  split(g, a, w, start, rows, padded, 1);
  bank(g, a, w, w->plain, l->embed, w->embedded, P, L, rows);
  if (is_256(a)) {
    EMIT(g, "latent_prefill_256", B(w->embedded, w->rotary, l->cache, w->averaged),
         B(start, rows, padded, qd_f32_bits(softmax_scale(a))), a->heads, up(rows, 16), 1, 128);
    bank(g, a, w, w->averaged, l->unembed, w->values, L, V, rows);
    EMIT(g, "latent_join_256", B(w->values, w->context), B(a->heads, padded), a->heads, rows, 1,
         32);
    return;
  }
  EMIT(g, "latent_prefill", B(w->embedded, w->rotary, l->cache, w->averaged),
       B(start, rows, padded), a->heads, up(rows, 16), 1, 128);
  bank(g, a, w, w->averaged, l->unembed, w->values, L, V, rows);
  EMIT(g, "latent_join", B(w->values, w->context), B(a->heads, padded), a->heads, rows, 1, 64);
}
