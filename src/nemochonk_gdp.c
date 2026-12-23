// NemoChonk GDP mixer emit helpers; see nemochonk_gdp.h.
#include "nemochonk_gdp.h"

#include <stdio.h>
#include <string.h>

#define BIT(n) (1u << (n))

// Slot counts and writable slots, as declared in src/nemochonk_gdp.metal
// (tests/nemochonk_gdp_unit_test.c checks this table against the source).
static const qd_signature ncg_signatures[] = {
    {"ncg_conv", 6, BIT(3) | BIT(4) | BIT(5), 0},
    {"ncg_prefill", 7, BIT(5) | BIT(6), 0},
    {"ncg_decode", 8, BIT(5) | BIT(6) | BIT(7), 0},
    {"ncg_gate_norm", 4, BIT(3), 0},
    {"ncg_copy", 2, BIT(1), 0},
};

static const char *const ncg_kernels[] = {
    "ncg_conv", "ncg_prefill", "ncg_decode", "ncg_gate_norm", "ncg_copy",
    "q35_affine_linear", "q35_affine_rows_q4", "q35_affine_rows_q8",
    "quant_bf16_linear_small", "q35_linear_range", "q35_linear_rows",
};

int ncg_ops_register(void) {
  if (q35_ops_register())
    return -1;
  return qd_register_signatures(
      ncg_signatures, sizeof ncg_signatures / sizeof *ncg_signatures);
}

const qd_signature *ncg_ops_signatures(uint32_t *count) {
  *count = sizeof ncg_signatures / sizeof *ncg_signatures;
  return ncg_signatures;
}

const char *const *ncg_ops_kernels(uint32_t *count) {
  *count = sizeof ncg_kernels / sizeof *ncg_kernels;
  return ncg_kernels;
}

int ncg_dims_check(const ncg_dims *d, char *error, size_t size) {
  const char *why = NULL;
  if (!d->heads || !d->dim)
    why = "zero heads or model width";
  else if (d->key_dim != NCG_KEY_DIM)
    why = "key head dimension must be 128";
  else if (!d->value_dim || d->value_dim % 16u || d->value_dim > 128u)
    why = "value head dimension must be a multiple of 16 up to 128";
  else if (!d->householder || d->householder > NCG_MAX_HOUSEHOLDER)
    why = "between 1 and 4 Householder steps";
  else if (d->conv < 2 || d->conv > NCG_MAX_CONV)
    why = "conv width must be 2 to 8";
  else if (d->dim % 64u || (d->heads * d->value_dim) % 64u)
    why = "projection widths must be multiples of the 64-wide groups";
  else if (!(d->eps > 0.0f))
    why = "norm eps must be positive";
  if (why && size)
    snprintf(error, size, "GDP: %s", why);
  return why ? -1 : 0;
}

uint32_t ncg_channels(const ncg_dims *d) {
  return d->heads * d->key_dim * (1u + d->householder) +
         d->heads * d->householder * d->value_dim;
}

uint32_t ncg_gate_width(const ncg_dims *d) {
  return d->heads * (1u + d->householder);
}

uint64_t ncg_state_bytes(const ncg_dims *d) {
  return (uint64_t)d->heads * d->value_dim * d->key_dim * 4u;
}

uint64_t ncg_conv_bytes(const ncg_dims *d) {
  return (uint64_t)(d->conv - 1u) * ncg_channels(d) * 2u;
}

ncg_scratch_bytes ncg_scratch_size(const ncg_dims *d, uint32_t rows) {
  uint64_t o = (uint64_t)d->heads * d->value_dim;
  ncg_scratch_bytes b = {
      .qkv = (uint64_t)rows * ncg_channels(d) * 2u,
      .ab = (uint64_t)rows * ncg_gate_width(d) * 2u,
      .z = (uint64_t)rows * o * 2u,
      .conv_out = (uint64_t)rows * ncg_channels(d) * 2u,
      .y = (uint64_t)rows * o * 4u,
      .normed = (uint64_t)rows * o * 2u,
  };
  return b;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, k, bufs, params, gx, gy, gz, w)                                \
  q35_emit((g), (k), bufs, (uint32_t)(sizeof(bufs) / sizeof(uint32_t)),        \
           params, (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy),  \
           (gz), (w))

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

static int fail(q35_graph *g, const char *why) {
  if (!g->failed && g->error_size)
    snprintf(g->error, g->error_size, "%s", why);
  g->failed = 1;
  return -1;
}

static int check_mode(q35_graph *g, const ncg_dims *d, uint32_t rows,
                      uint32_t mode) {
  char why[96];
  if (g->failed)
    return -1;
  if (ncg_dims_check(d, why, sizeof why))
    return fail(g, why);
  if (!rows)
    return fail(g, "GDP: no rows");
  if (mode & ~(uint32_t)(NCG_DECODE | NCG_CAPTURE))
    return fail(g, "GDP: unknown mode");
  if ((mode & NCG_CAPTURE) && !(mode & NCG_DECODE))
    return fail(g, "GDP: checkpoints need the decode kernel");
  if ((mode & NCG_DECODE) && rows > NCG_DECODE_ROWS)
    return fail(g, "GDP: decode takes at most 8 rows");
  return 0;
}

int ncg_emit_recurrence(q35_graph *g, const ncg_dims *d, const ncg_weights *w,
                        const ncg_scratch *s, const ncg_cache *c,
                        uint32_t rows, uint32_t mode) {
  if (check_mode(g, d, rows, mode))
    return -1;
  uint32_t C = ncg_channels(d), gates = ncg_gate_width(d);
  if (mode & NCG_DECODE)
    EMIT(g, "ncg_decode",
         B(s->conv_out, s->ab, w->a_log, w->dt_bias, c->state, c->state, s->y,
           (mode & NCG_CAPTURE) ? c->state_ckpt : c->dummy),
         B(rows, d->heads, d->value_dim, d->householder, C, gates,
           (mode & NCG_CAPTURE) ? 1u : 0u),
         d->heads, d->value_dim / 4u, 1, 32);
  else
    EMIT(g, "ncg_prefill",
         B(s->conv_out, s->ab, w->a_log, w->dt_bias, c->state, c->state, s->y),
         B(rows, d->heads, d->value_dim, d->householder, C, gates),
         d->heads, d->value_dim / 16u, 1, 128);
  return g->failed ? -1 : 0;
}

int ncg_emit_block(q35_graph *g, const ncg_dims *d, const ncg_weights *w,
                   const ncg_scratch *s, const ncg_cache *c, uint32_t x,
                   uint32_t out, uint32_t rows, uint32_t mode) {
  if (check_mode(g, d, rows, mode))
    return -1;
  uint32_t H = d->heads, Dk = d->key_dim, Dv = d->value_dim,
           J = d->householder, K = d->dim;
  uint32_t C = ncg_channels(d), gates = ncg_gate_width(d), o = H * Dv;
  q35_matrix_project(g, x, w->wq, s->qkv, K, H * Dk, rows, 0, C, 0);
  q35_matrix_project(g, x, w->wk, s->qkv, K, H * J * Dk, rows, w->row.wk, C, H * Dk);
  q35_matrix_project(g, x, w->wv, s->qkv, K, H * J * Dv, rows, w->row.wv, C,
                   H * Dk * (1u + J));
  q35_matrix_project(g, x, w->w_decay, s->ab, K, H, rows, 0, gates, 0);
  q35_matrix_project(g, x, w->w_beta, s->ab, K, H * J, rows, w->row.w_beta, gates, H);
  q35_matrix_project(g, x, w->wo_gate, s->z, K, o, rows, w->row.wo_gate, o, 0);
  int capture = (mode & NCG_CAPTURE) != 0;
  EMIT(g, "ncg_conv",
       B(s->qkv, c->conv, w->conv_w, s->conv_out, c->conv,
         capture ? c->conv_ckpt : c->dummy),
       B(rows, C, C, capture ? 1u : 0u, d->conv), up(C, 256), 1, 1, 256);
  if (ncg_emit_recurrence(g, d, w, s, c, rows, mode))
    return -1;
  EMIT(g, "ncg_gate_norm", B(s->y, s->z, w->o_norm, s->normed),
       B(H, Dv, o, q35_f32_bits(d->eps)), H, rows, 1, 32);
  q35_matrix_project(g, s->normed, w->wo, out, o, K, rows, 0, K, 0);
  return g->failed ? -1 : 0;
}

int ncg_emit_restore(q35_graph *g, const ncg_dims *d, const ncg_cache *c,
                     uint32_t accepted) {
  char why[96];
  if (g->failed)
    return -1;
  if (ncg_dims_check(d, why, sizeof why))
    return fail(g, why);
  if (!accepted || accepted > NCG_DECODE_ROWS)
    return fail(g, "GDP: restore needs 1 to 8 accepted rows");
  uint32_t state = (uint32_t)(ncg_state_bytes(d) / 4u);
  uint32_t conv = (uint32_t)(ncg_conv_bytes(d) / 4u);
  EMIT(g, "ncg_copy", B(c->state_ckpt, c->state),
       B(state, (accepted - 1u) * state, 0), up(state, 256), 1, 1, 256);
  EMIT(g, "ncg_copy", B(c->conv_ckpt, c->conv),
       B(conv, (accepted - 1u) * conv, 0), up(conv, 256), 1, 1, 256);
  return g->failed ? -1 : 0;
}
