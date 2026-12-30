// NemoChonk sparse attention emit helpers; see nemochonk_attn.h.
#include "nemochonk_attn.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define BIT(n) (1u << (n))

// Slot counts and writable slots, as declared in src/nemochonk_attn.metal
// (tests/nemochonk_attn_unit_test.c checks this table against the source).
static const qd_signature nca_signatures[] = {
    {"nca_layernorm", 4, BIT(3), 0},
    {"nca_index_key", 5, BIT(3) | BIT(4), 0},
    {"nca_index_score", 5, BIT(4), 0},
    {"nca_index_score_tiled", 5, BIT(4), 0},
    {"nca_select", 2, BIT(1), 0},
    {"nca_attend", 5, BIT(4), 0},
    {"nca_attend_tiled", 5, BIT(4), 0},
};

static const char *const nca_kernels[] = {
    "nca_layernorm", "nca_index_key", "nca_index_score", "nca_index_score_tiled", "nca_select",
    "nca_attend",    "nca_attend_tiled", "q35_affine_linear", "q35_affine_rows_q4",
    "q35_affine_rows_q8", "q35_attention", "quant_bf16_linear_small", "q35_linear_range",
    "q35_linear_rows",
};

int nca_ops_register(void) {
  if (qd_ops_register())
    return -1;
  return qd_register_signatures(
      nca_signatures, sizeof nca_signatures / sizeof *nca_signatures);
}

const qd_signature *nca_ops_signatures(uint32_t *count) {
  *count = sizeof nca_signatures / sizeof *nca_signatures;
  return nca_signatures;
}

const char *const *nca_ops_kernels(uint32_t *count) {
  *count = sizeof nca_kernels / sizeof *nca_kernels;
  return nca_kernels;
}

int nca_dims_check(const nca_dims *d, char *error, size_t size) {
  const char *why = NULL;
  if (!d->heads || !d->dim)
    why = "zero heads or model width";
  else if (d->kv_heads != 1)
    why = "one KV head only (MQA; the projections write the caches in place)";
  else if (!d->head_dim || d->head_dim % 32u || d->head_dim > NCA_MAX_HEAD_DIM)
    why = "head dimension must be a multiple of 32 up to 256";
  else if (d->index_dim != NCA_INDEX_DIM)
    why = "indexer head dimension must be 128";
  else if (!d->index_heads || d->index_heads > NCA_MAX_INDEX_HEADS)
    why = "between 1 and 8 indexer heads";
  else if (!d->topk)
    why = "top-k must be positive";
  else if (d->dim % 64u || (d->heads * d->head_dim) % 64u)
    why = "projection widths must be multiples of the 64-wide groups";
  else if (!(d->eps > 0.0f))
    why = "norm eps must be positive";
  if (why && size)
    snprintf(error, size, "attention: %s", why);
  return why ? -1 : 0;
}

uint64_t nca_cache_bytes_per_position(const nca_dims *d) {
  return 2u * (uint64_t)d->kv_heads * d->head_dim * 2u + d->index_dim + 4u;
}

int nca_sparse(const nca_dims *d, uint32_t pos0, uint32_t rows) {
  return (uint64_t)pos0 + rows > d->topk;
}

// Bound the score matrix, never the set of keys a query can see. Leave room
// for at least one complete row. Round the row count down only when emitting
// ops so priming at the longest context always covers shorter strides.
static uint64_t score_values(uint64_t keys, uint32_t rows) {
  uint64_t limit = keys > NCA_SCORE_VALUES ? keys : NCA_SCORE_VALUES;
  return keys * rows < limit ? keys * rows : limit;
}

uint32_t nca_block_ops(const nca_dims *d, uint32_t pos0, uint32_t rows) {
  if (!rows)
    return 0;
  if (!nca_sparse(d, pos0, rows))
    return NCA_OPS_DENSE;
  uint64_t keys = (uint64_t)pos0 + rows;
  uint32_t band = (uint32_t)(score_values(keys, rows) / keys);
  return NCA_OPS_SPARSE + 2u * ((rows - 1u) / band);
}

nca_scratch_bytes nca_scratch_size(const nca_dims *d, uint32_t pos0,
                                   uint32_t rows) {
  uint64_t r = rows, keys = (uint64_t)pos0 + rows;
  uint64_t qw = (uint64_t)d->heads * d->head_dim;
  nca_scratch_bytes b = {
      .q = r * qw * 2u,
      .ik = r * d->index_dim * 2u,
      .xn = r * d->dim * 2u,
      .iq = r * d->index_heads * d->index_dim * 2u,
      .iw = r * d->index_heads * 2u,
      .scores = score_values(keys, rows) * 4u,
      .sel = r * d->topk * 4u,
      .attn = r * qw * 2u,
  };
  return b;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, k, bufs, params, gx, gy, gz, w)                                \
  qd_emit((g), (k), bufs, (uint32_t)(sizeof(bufs) / sizeof(uint32_t)),        \
          params, (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy),  \
          (gz), (w))

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

static int fail(qd_graph *g, const char *why) {
  if (!g->failed && g->error_size)
    snprintf(g->error, g->error_size, "%s", why);
  g->failed = 1;
  return -1;
}

static int check_call(qd_graph *g, const nca_dims *d, const nca_cache *c,
                      uint32_t pos0, uint32_t rows) {
  char why[112];
  if (g->failed)
    return -1;
  if (nca_dims_check(d, why, sizeof why))
    return fail(g, why);
  if (!rows)
    return fail(g, "attention: no rows");
  if ((uint64_t)pos0 + rows > c->cap)
    return fail(g, "attention: positions past the cache capacity");
  // y_col of the cache writes is pos0 * head_dim in 32 bits.
  if ((uint64_t)c->cap * d->head_dim > 0xffffffffull)
    return fail(g, "attention: cache too long for 32-bit offsets");
  return 0;
}

static float attn_scale(const nca_dims *d) {
  return (float)(1.0 / sqrt((double)d->head_dim));
}

int nca_emit_attend(qd_graph *g, const nca_dims *d, const nca_weights *w,
                    const nca_scratch *s, const nca_cache *c, uint32_t out,
                    uint32_t pos0, uint32_t rows) {
  if (check_call(g, d, c, pos0, rows))
    return -1;
  uint32_t qw = d->heads * d->head_dim;
  if (d->heads <= 16u && d->head_dim == 256u)
    EMIT(g, "nca_attend_tiled", B(s->q, c->k, c->v, s->sel ? s->sel : s->q, s->attn),
         B(pos0, rows, d->heads, d->head_dim, qd_f32_bits(attn_scale(d)),
           d->topk),
         rows, 1, 1, 64);
  else
    EMIT(g, "nca_attend", B(s->q, c->k, c->v, s->sel, s->attn),
         B(pos0, rows, d->heads, d->head_dim, qd_f32_bits(attn_scale(d)),
           d->topk),
         d->heads, rows, 1, 256);
  qd_matrix_project(g, s->attn, w->wo, out, qw, d->dim, rows, 0, d->dim, 0);
  return g->failed ? -1 : 0;
}

int nca_emit_block(qd_graph *g, const nca_dims *d, const nca_weights *w,
                   const nca_scratch *s, const nca_cache *c, uint32_t x,
                   uint32_t out, uint32_t pos0, uint32_t rows) {
  if (check_call(g, d, c, pos0, rows))
    return -1;
  uint32_t K = d->dim, D = d->head_dim, qw = d->heads * D;
  uint32_t Hi = d->index_heads, Di = d->index_dim;
  qd_matrix_project(g, x, w->wq, s->q, K, qw, rows, 0, qw, 0);
  // One KV head: cache row pos0 + r is element (pos0 + r) * D.
  qd_matrix_project(g, x, w->wk, c->k, K, D, rows, w->wk_row, D, pos0 * D);
  qd_matrix_project(g, x, w->wv, c->v, K, D, rows, w->wv_row, D, pos0 * D);
  qd_matrix_project(g, x, w->ik, s->ik, K, Di, rows, 0, Di, 0);
  EMIT(g, "nca_index_key", B(s->ik, w->k_norm_w, w->k_norm_b, c->ik, c->iks),
       B(rows, pos0, qd_f32_bits(d->eps)), rows, 1, 1, 32);
  if (!nca_sparse(d, pos0, rows)) {
    if (d->heads <= 16u && D == 256u)
      EMIT(g, "nca_attend_tiled", B(s->q, c->k, c->v, s->sel ? s->sel : s->q, s->attn),
           B(pos0, rows, d->heads, D, qd_f32_bits(attn_scale(d)), d->topk),
           rows, 1, 1, 64);
    else
      qd_op_attention(g, s->q, c->k, c->v, s->attn, pos0, rows, c->cap,
                      d->heads, 1, D, attn_scale(d), 0);
    qd_matrix_project(g, s->attn, w->wo, out, qw, K, rows, 0, K, 0);
    return g->failed ? -1 : 0;
  }
  uint32_t keys = pos0 + rows;
  float iscale = (float)(1.0 / sqrt((double)Di) / sqrt((double)Hi));
  EMIT(g, "nca_layernorm", B(x, w->q_norm_w, w->q_norm_b, s->xn),
       B(K, qd_f32_bits(d->eps)), rows, 1, 1, 256);
  qd_matrix_project(g, s->xn, w->iq, s->iq, K, Hi * Di, rows, 0, Hi * Di, 0);
  qd_matrix_project(g, x, w->iw, s->iw, K, Hi, rows, 0, Hi, 0);
  uint32_t band = (uint32_t)(score_values(keys, rows) / keys);
  for (uint32_t first = 0; first < rows && !g->failed;) {
    uint32_t n = rows - first < band ? rows - first : band;
    if (Hi == 4u)
      EMIT(g, "nca_index_score_tiled", B(s->iq, s->iw, c->ik, c->iks, s->scores),
           B(pos0, n, keys, Hi, qd_f32_bits(iscale), Hi, first),
           up(keys, 32), up(n, 16), 1, 128);
    else
      EMIT(g, "nca_index_score", B(s->iq, s->iw, c->ik, c->iks, s->scores),
           B(pos0, n, keys, Hi, qd_f32_bits(iscale), Hi, first),
           up(keys, 32), n, 1, 256);
    EMIT(g, "nca_select", B(s->scores, s->sel), B(pos0, keys, d->topk, first),
         n, 1, 1, NCA_SELECT_WIDTH);
    first += n;
  }
  return nca_emit_attend(g, d, w, s, c, out, pos0, rows);
}
