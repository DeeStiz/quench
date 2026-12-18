// NemoChonk forward graph (src/nemochonk_graph.h).
#include "nemochonk_graph.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

void nk_dims(const m5_config *c, ncr_model_dims *d) {
  memset(d, 0, sizeof *d);
  float eps = (float)c->norm_eps, clamp = (float)c->tanh_clamp;
  d->res = (ncr_dims){.dim = c->dim, .streams = c->residual_streams,
                      .dense_hidden = c->hidden_dim, .max_forget = (float)c->max_forget,
                      .eps = eps, .clamp = clamp};
  d->gdp = (ncg_dims){.heads = c->gdp_heads, .key_dim = c->gdp_qk_dim,
                      .value_dim = c->gdp_v_dim, .householder = c->gdp_householder,
                      .conv = c->gdp_conv, .dim = c->dim, .eps = eps};
  d->attn = (nca_dims){.heads = c->heads, .head_dim = c->head_dim, .kv_heads = c->kv_heads,
                       .index_heads = c->index_heads, .index_dim = c->index_head_dim,
                       .topk = c->index_topk, .dim = c->dim, .eps = (float)c->index_norm_eps};
  d->moe = (ncm_dims){.dim = c->dim, .latent = c->expert_latent, .hidden = c->expert_hidden,
                      .shared_hidden = c->expert_hidden * c->shared_experts,
                      .experts = c->experts, .topk = c->experts_per_token,
                      .streams = c->residual_streams, .routed_scale = (float)c->routed_scale,
                      .clamp = clamp, .eps = eps};
}

int nk_dims_check(const ncr_model_dims *d, char *error, size_t size) {
  return ncr_dims_check(&d->res, error, size) || ncg_dims_check(&d->gdp, error, size) ||
                 nca_dims_check(&d->attn, error, size) || ncm_dims_check(&d->moe, error, size)
             ? -1
             : 0;
}

static uint32_t take(nk_forward *f, uint64_t bytes) {
  return qd_scratch_alloc(&f->scratch, bytes, f->error, sizeof f->error);
}

int nk_take_scratch(nk_forward *f, uint32_t pos0, uint32_t rows, uint32_t mode, nk_work *w) {
  const ncr_model_dims *d = &f->d;
  memset(w, 0, sizeof *w);
  // Rows rounded up to 16 wherever a kernel may read or write the padding
  // (the matrix-unit projections), so every family's buffers can take it.
  uint32_t rows16 = ncr_pad_rows(rows);
  uint64_t dim = d->res.dim;
  w->streams = take(f, ncr_stream_bytes(&d->res, rows));
  w->pre = take(f, (uint64_t)rows * dim * 4);
  w->out = take(f, (uint64_t)rows16 * dim * 2);
  w->last = take(f, dim * 2);
  ncr_scratch_bytes rb = ncr_scratch_size(&d->res, rows);
  w->r.x = take(f, rb.x);
  w->r.mix = take(f, rb.mix);
  w->r.upd = take(f, rb.upd);
  w->r.dense_mid = take(f, rb.dense_mid);
  w->r.dense_out = take(f, rb.dense_out);
  w->r.alt = take(f, rb.alt);
  ncg_scratch_bytes gb = ncg_scratch_size(&d->gdp, rows16);
  w->g = (ncg_scratch){take(f, gb.qkv), take(f, gb.ab), take(f, gb.z), take(f, gb.conv_out),
                       take(f, gb.y), take(f, gb.normed)};
  nca_scratch_bytes ab = nca_scratch_size(&d->attn, pos0, rows);
  w->a = (nca_scratch){take(f, ab.q),      take(f, ab.ik),     take(f, ab.xn),
                       take(f, ab.iq),     take(f, ab.iw),     take(f, ab.scores),
                       take(f, ab.sel),    take(f, ab.attn)};
  ncm_scratch_bytes mb =
      ncm_scratch_size(&d->moe, rows, (mode & NCR_DECODE) ? NCM_DECODE : NCM_PREFILL);
  w->m = (ncm_scratch){take(f, mb.sc),     take(f, mb.xf),     take(f, mb.logits),
                       take(f, mb.ids),    take(f, mb.wts),    take(f, mb.lat),
                       take(f, mb.mid),    take(f, mb.y),      take(f, mb.normed),
                       take(f, mb.routed), take(f, mb.sh_mid), take(f, mb.shared),
                       take(f, mb.pos),    take(f, mb.runs),   take(f, mb.packed)};
  w->r.gdp = &w->g;
  w->r.attn = &w->a;
  w->r.moe = &w->m;
  return f->error[0] ? -1 : 0;
}

uint32_t nk_tap_width(const ncr_model_dims *d) {
  return d->res.streams * d->res.dim + d->moe.experts + 2u * d->moe.topk;
}

int nk_forward_build(nk_forward *f, uint32_t pos0, uint32_t rows, uint32_t mode, int logits,
                     qd_op *ops, uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  f->error[0] = 0;
  if (!rows || (uint64_t)pos0 + rows > f->capacity)
    return fail(f->error, sizeof f->error, "%u rows at position %u are past capacity %u", rows,
                pos0, f->capacity);
  q35_graph g = {.ops = ops, .max = max_ops, .error = f->error,
                 .error_size = sizeof f->error};
  qd_scratch_reset(&f->scratch);
  nk_work w;
  if (nk_take_scratch(f, pos0, rows, mode, &w))
    return -1;
  const ncr_model_dims *d = &f->d;
  ncr_emit_embed(&g, &d->res, f->io_ids, f->embed, w.streams, rows);
  for (uint32_t b = 0; b < f->blocks && !g.failed; ++b) {
    const nk_block *k = &f->block[b];
    ncr_block blk = {.mixer = k->mixer, .ffn = k->ffn, .mix = k->mix, .ffn_conn = k->ffn_conn};
    if (k->mixer == NCR_MIX_GDP) {
      blk.gdp = &k->gdp;
      blk.gdp_cache = &k->gdp_cache;
    } else {
      blk.attn = &k->attn;
      blk.attn_cache = &k->attn_cache;
    }
    if (k->ffn == NCR_FFN_MOE)
      blk.moe = &k->moe;
    else if (k->ffn == NCR_FFN_DENSE)
      blk.dense = &k->dense;
    ncr_emit_block(&g, d, &blk, &w.r, w.streams, pos0, rows, mode);
    if (f->tap && !g.failed) {
      // Counts and offsets in BF16 elements: two a F32 value.
      uint32_t S = d->res.streams * d->res.dim, E = d->moe.experts, K = d->moe.topk;
      uint32_t at = 2u * b * nk_tap_width(d);
      q35_op_copy(&g, w.streams, f->tap, 2u * S, 2u * (rows - 1) * S, at);
      if (k->ffn == NCR_FFN_MOE) {
        q35_op_copy(&g, w.m.logits, f->tap, 2u * E, 2u * (rows - 1) * E, at + 2u * S);
        q35_op_copy(&g, w.m.ids, f->tap, 2u * K, 2u * (rows - 1) * K, at + 2u * (S + E));
        q35_op_copy(&g, w.m.wts, f->tap, 2u * K, 2u * (rows - 1) * K, at + 2u * (S + E + K));
      }
    }
  }
  if (logits && !g.failed) {
    uint32_t dim = d->res.dim;
    ncr_emit_readout(&g, &d->res, w.streams, f->readout, f->norm_f, w.pre, w.out, rows);
    q35_op_copy(&g, w.out, w.last, dim, (rows - 1) * dim, 0);
    q35_matrix_linear(&g, w.last, f->head, f->logits, dim, f->vocab, 1);
    q35_op_argmax(&g, f->logits, 0, f->pairs, f->token, f->dummy, f->vocab, 0, 0, 0);
  }
  if (g.failed || f->error[0]) {
    if (!f->error[0])
      fail(f->error, sizeof f->error, "cannot build the NemoChonk graph");
    return -1;
  }
  *out_count = g.count;
  return 0;
}

uint32_t nk_prime_rows(uint32_t chunk, uint32_t capacity) {
  return chunk < capacity ? chunk : capacity;
}

int nk_forward_prime(nk_forward *f, uint32_t chunk, qd_op *ops, uint32_t max_ops) {
  uint32_t count, rows = nk_prime_rows(chunk, f->capacity);
  return nk_forward_build(f, f->capacity - rows, rows, NCR_PREFILL, 1, ops, max_ops, &count);
}
