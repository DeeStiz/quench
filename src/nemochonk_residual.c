// NemoChonk wide residual emit helpers and the block assembly; see
// nemochonk_residual.h.
#include "nemochonk_residual.h"
#include "affine_format.h"
#include "checkpoint.h"

#include <stdio.h>
#include <string.h>

#define BIT(n) (1u << (n))

// Slot counts and writable slots, as declared in src/nemochonk_residual.metal
// (tests/nemochonk_residual_unit_test.c checks this table against the source).
static const qd_signature ncr_signatures[] = {
    {"ncr_embed", 5, BIT(4), 0},
    {"ncr_write", 5, BIT(4), 0},
    {"ncr_readout", 5, BIT(3) | BIT(4), 0},
};

static const char *const ncr_kernels[] = {
    "ncr_embed",        "ncr_write",        "ncr_readout",
    "ncm_read_norm",    "ncm_act",          "q35_affine_linear",
    "affine_staged_q4", "affine_staged_q8",
};

int ncr_ops_register(void) {
  if (ncg_ops_register() || nca_ops_register() || ncm_ops_register())
    return -1;
  return qd_register_signatures(
      ncr_signatures, sizeof ncr_signatures / sizeof *ncr_signatures);
}

const qd_signature *ncr_ops_signatures(uint32_t *count) {
  *count = sizeof ncr_signatures / sizeof *ncr_signatures;
  return ncr_signatures;
}

const char *const *ncr_ops_kernels(uint32_t *count) {
  *count = sizeof ncr_kernels / sizeof *ncr_kernels;
  return ncr_kernels;
}

int ncr_dims_check(const ncr_dims *d, char *error, size_t size) {
  const char *why = NULL;
  if (!d->dim)
    why = "zero model width";
  else if (d->dim % 64u)
    why = "model width must be a multiple of 64";
  else if (!d->streams || d->streams > NCR_MAX_STREAMS)
    why = "1 to 4 residual streams";
  else if (d->dense_hidden % 64u)
    why = "dense FFN width must be a multiple of 64";
  else if (!(d->max_forget >= 0.0f && d->max_forget <= 1.0f))
    why = "max_forget must be in [0, 1]";
  else if (!(d->eps > 0.0f) || !(d->clamp > 0.0f))
    why = "norm eps and clamp must be positive";
  if (why && size)
    snprintf(error, size, "residual: %s", why);
  return why ? -1 : 0;
}

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

uint32_t ncr_pad_rows(uint32_t rows) { return up(rows, 16u) * 16u; }

uint64_t ncr_stream_bytes(const ncr_dims *d, uint32_t rows) {
  return (uint64_t)rows * d->streams * d->dim * 4u;
}

ncr_scratch_bytes ncr_scratch_size(const ncr_dims *d, uint32_t rows) {
  uint64_t padded = ncr_pad_rows(rows);
  ncr_scratch_bytes b = {
      .x = padded * d->dim * 2u,
      .mix = padded * d->dim * 2u,
      .upd = (uint64_t)rows * d->dim * 4u,
      .dense_mid = padded * d->dense_hidden * 2u,
      .dense_out = padded * d->dim * 2u,
      .alt = ncr_stream_bytes(d, rows),
  };
  return b;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, k, bufs, params, gx, gy, gz, w)                                \
  qd_emit((g), (k), bufs, (uint32_t)(sizeof(bufs) / sizeof(uint32_t)),        \
          params, (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy),  \
          (gz), (w))

static int fail(qd_graph *g, const char *why) {
  if (!g->failed && g->error_size)
    snprintf(g->error, g->error_size, "%s", why);
  g->failed = 1;
  return -1;
}

static int check(qd_graph *g, const ncr_dims *d, uint32_t rows) {
  char why[96];
  if (g->failed)
    return -1;
  if (ncr_dims_check(d, why, sizeof why))
    return fail(g, why);
  if (!rows)
    return fail(g, "residual: no rows");
  return 0;
}

static int matrix_ok(qd_matrix m) {
  return (m.bits == 4u || m.bits == 8u) && m.group == 64u;
}

int ncr_emit_embed(qd_graph *g, const ncr_dims *d, uint32_t ids,
                   qd_matrix table, uint32_t streams, uint32_t rows) {
  if (check(g, d, rows))
    return -1;
  if (table.bits && !matrix_ok(table))
    return fail(g, "residual: the embedding must be BF16 or 4- or 8-bit with groups of 64");
  EMIT(g, "ncr_embed", B(ids, table.weight, table.scales, table.biases, streams),
       B(d->dim, d->streams, table.bits, table.group), up(d->dim, 256), rows, 1,
       256);
  return g->failed ? -1 : 0;
}

int ncr_emit_read_norm(qd_graph *g, const ncr_dims *d, uint32_t streams,
                       uint32_t read_logit, uint32_t norm, uint32_t out,
                       uint32_t rows) {
  if (check(g, d, rows))
    return -1;
  EMIT(g, "ncm_read_norm", B(streams, read_logit, norm, out),
       B(d->dim, d->streams, qd_f32_bits(d->eps)), 1, rows, 1, 256);
  return g->failed ? -1 : 0;
}

int ncr_emit_write(qd_graph *g, const ncr_dims *d, uint32_t src,
                   uint32_t update, uint32_t update_f32, uint32_t write_logit,
                   uint32_t keep_logit, uint32_t dst, uint32_t rows) {
  if (check(g, d, rows))
    return -1;
  EMIT(g, "ncr_write", B(src, update, write_logit, keep_logit, dst),
       B(d->dim, d->streams, update_f32 ? 1u : 0u, qd_f32_bits(d->max_forget)),
       up(d->dim, 256), rows, 1, 256);
  return g->failed ? -1 : 0;
}

int ncr_emit_readout(qd_graph *g, const ncr_dims *d, uint32_t streams,
                     uint32_t read_logit, uint32_t norm, uint32_t pre,
                     uint32_t out, uint32_t rows) {
  if (check(g, d, rows))
    return -1;
  EMIT(g, "ncr_readout", B(streams, read_logit, norm, out, pre),
       B(d->dim, d->streams, qd_f32_bits(d->eps)), 1, rows, 1, 256);
  return g->failed ? -1 : 0;
}

// y[rows, N] = x[rows, K] . W^T, BF16 in and out, as the MoE block's
// projections: q35_affine_linear for decode, affine_staged above (reading and
// writing rows up to the next multiple of 16).
static void linear(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                   uint32_t K, uint32_t N, uint32_t rows, uint32_t mode) {
  if ((mode & NCR_DECODE) || w.bits >= QD_TYPE_GGML) {
    qd_matrix_range(g, x, w, y, K, N, rows, 0, N, 0);
    return;
  }
  EMIT(g, w.bits == 8u ? "affine_staged_q8" : "affine_staged_q4",
       B(x, w.weight, w.scales, w.biases, y, x, x),
       B(K, N, ncr_pad_rows(rows), w.group, 0, 1), N / 64u, up(rows, 64), 1,
       128);
}

static int check_mode(qd_graph *g, uint32_t rows, uint32_t mode) {
  if (mode & ~(uint32_t)(NCR_DECODE | NCR_CAPTURE))
    return fail(g, "residual: unknown mode");
  if ((mode & NCR_CAPTURE) && !(mode & NCR_DECODE))
    return fail(g, "residual: checkpoints need the decode kernels");
  if ((mode & NCR_DECODE) && rows > NCR_DECODE_ROWS)
    return fail(g, "residual: decode takes at most 8 rows");
  return 0;
}

int ncr_emit_dense(qd_graph *g, const ncr_dims *d, const ncr_dense_weights *w,
                   uint32_t x, uint32_t mid, uint32_t out, uint32_t rows,
                   uint32_t mode) {
  if (check(g, d, rows) || check_mode(g, rows, mode))
    return -1;
  if (!d->dense_hidden)
    return fail(g, "residual: no dense FFN width");
  if ((!matrix_ok(w->w1) && !qd_affine_packed(w->w1.bits).bits) ||
      (!matrix_ok(w->w2) && !qd_affine_packed(w->w2.bits).bits))
    return fail(g, "residual: unsupported dense matrix format");
  uint32_t D = d->dim, Hd = d->dense_hidden;
  linear(g, x, w->w1, mid, D, Hd, rows, mode);
  uint32_t act = ((mode & NCR_DECODE) ? rows : ncr_pad_rows(rows)) * Hd;
  EMIT(g, "ncm_act", B(mid), B(act, qd_f32_bits(d->clamp)), up(act, 256), 1,
       1, 256);
  linear(g, mid, w->w2, out, Hd, D, rows, mode);
  return g->failed ? -1 : 0;
}

static int block_ok(qd_graph *g, const ncr_model_dims *d, const ncr_block *b,
                    uint32_t rows, uint32_t mode) {
  if (check(g, &d->res, rows) || check_mode(g, rows, mode))
    return -1;
  if (b->mixer == NCR_MIX_GDP) {
    if (!b->gdp || !b->gdp_cache)
      return fail(g, "residual: GDP block without weights or state");
    if (d->gdp.dim != d->res.dim)
      return fail(g, "residual: GDP width differs from the model's");
  } else if (b->mixer == NCR_MIX_ATTN) {
    if (!b->attn || !b->attn_cache)
      return fail(g, "residual: attention block without weights or cache");
    if (d->attn.dim != d->res.dim)
      return fail(g, "residual: attention width differs from the model's");
  } else {
    return fail(g, "residual: unknown mixer");
  }
  if (b->ffn == NCR_FFN_MOE) {
    if (!b->moe)
      return fail(g, "residual: MoE block without weights");
    if (d->moe.dim != d->res.dim || d->moe.streams != d->res.streams)
      return fail(g, "residual: MoE width or streams differ from the model's");
  } else if (b->ffn == NCR_FFN_DENSE) {
    if (!b->dense)
      return fail(g, "residual: dense block without weights");
  } else if (b->ffn != NCR_FFN_NONE) {
    return fail(g, "residual: unknown FFN");
  }
  return 0;
}

uint32_t ncr_block_ops(const ncr_model_dims *d, const ncr_block *b,
                       uint32_t pos0, uint32_t rows, uint32_t mode) {
  uint32_t n = 2; // reader and writer
  if (b->mixer == NCR_MIX_GDP)
    n += NCG_OPS_PER_BLOCK;
  else if (b->mixer == NCR_MIX_ATTN)
    n += nca_block_ops(&d->attn, pos0, rows);
  else
    return 0;
  if (b->ffn == NCR_FFN_MOE)
    n += ((mode & NCR_DECODE) ? NCM_OPS_DECODE : NCM_OPS_PREFILL) + 1u;
  else if (b->ffn == NCR_FFN_DENSE)
    n += 5u; // reader, w1, activation, w2, writer
  else if (b->ffn != NCR_FFN_NONE)
    return 0;
  return n;
}

static int emit_block(qd_graph *g, const ncr_model_dims *d, const ncr_block *b,
                      const ncr_scratch *s, uint32_t streams, uint32_t pos0,
                      uint32_t rows, uint32_t mode, uint32_t *cut) {
  if (block_ok(g, d, b, rows, mode))
    return -1;
  const ncr_dims *r = &d->res;
  // The mixer: read the block input, run, write. A MoE block keeps the block
  // input for its shortcut reader, so the mixer writes into s->alt.
  uint32_t mid = b->ffn == NCR_FFN_MOE ? s->alt : streams;
  uint32_t moe_mode = (mode & NCR_DECODE) ? NCM_DECODE : NCM_PREFILL;
  if (cut) {
    ncm_emit_halves(g, &d->moe, b->moe, s->moe, streams, mid, s->upd, rows, moe_mode, NCM_ROUTE);
    cut[0] = g->count;
  }
  ncr_emit_read_norm(g, r, streams, b->mix.read, b->mix.norm, s->x, rows);
  if (b->mixer == NCR_MIX_GDP)
    ncg_emit_block(g, &d->gdp, b->gdp, s->gdp, b->gdp_cache, s->x, s->mix,
                   rows, mode);
  else
    nca_emit_block(g, &d->attn, b->attn, s->attn, b->attn_cache, s->x, s->mix,
                   pos0, rows);
  ncr_emit_write(g, r, streams, s->mix, 0, b->mix.write, b->mix.keep, mid,
                 rows);
  if (cut)
    cut[1] = g->count;
  if (b->ffn == NCR_FFN_DENSE) {
    ncr_emit_read_norm(g, r, mid, b->ffn_conn.read, b->ffn_conn.norm, s->x,
                       rows);
    ncr_emit_dense(g, r, b->dense, s->x, s->dense_mid, s->dense_out, rows,
                   mode & NCR_DECODE);
    ncr_emit_write(g, r, mid, s->dense_out, 0, b->ffn_conn.write,
                   b->ffn_conn.keep, streams, rows);
  } else if (b->ffn == NCR_FFN_MOE) {
    ncm_weights w = *b->moe;
    w.ffn_read = b->ffn_conn.read;
    w.ffn_norm = b->ffn_conn.norm;
    ncm_emit_halves(g, &d->moe, &w, s->moe, streams, mid, s->upd, rows, moe_mode,
                    cut ? NCM_EXPERTS : NCM_WHOLE);
    ncr_emit_write(g, r, mid, s->upd, 1, b->ffn_conn.write, b->ffn_conn.keep,
                   streams, rows);
  }
  return g->failed ? -1 : 0;
}

int ncr_emit_block(qd_graph *g, const ncr_model_dims *d, const ncr_block *b,
                   const ncr_scratch *s, uint32_t streams, uint32_t pos0,
                   uint32_t rows, uint32_t mode) {
  return emit_block(g, d, b, s, streams, pos0, rows, mode, NULL);
}

int ncr_emit_split_block(qd_graph *g, const ncr_model_dims *d, const ncr_block *b,
                         const ncr_scratch *s, uint32_t streams, uint32_t pos0,
                         uint32_t rows, uint32_t mode, uint32_t cut[2]) {
  if (b->ffn != NCR_FFN_MOE) {
    g->failed = 1;
    return -1;
  }
  return emit_block(g, d, b, s, streams, pos0, rows, mode, cut);
}
