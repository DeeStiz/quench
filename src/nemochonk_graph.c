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

static uint64_t larger(uint64_t a, uint64_t b) {
  return a > b ? a : b;
}

int nk_take_scratch(nk_forward *f, uint32_t pos0, uint32_t rows, uint32_t mode, nk_work *w) {
  const ncr_model_dims *d = &f->d;
  memset(w, 0, sizeof *w);
  // Rows rounded up to 16 wherever a kernel may read or write the padding
  // (the matrix-unit projections), so every family's buffers can take it.
  uint32_t rows16 = ncr_pad_rows(rows);
  uint64_t dim = d->res.dim;
  ncr_scratch_bytes rb = ncr_scratch_size(&d->res, rows);
  ncg_scratch_bytes gb = ncg_scratch_size(&d->gdp, rows16);
  nca_scratch_bytes ab = nca_scratch_size(&d->attn, pos0, rows);
  ncm_scratch_bytes mb =
      ncm_scratch_size(&d->moe, rows, (mode & NCR_DECODE) ? NCM_DECODE : NCM_PREFILL);

  // In ncr_emit_block a dense FFN updates streams in place. For MoE the
  // mixer writes r.alt. After the shortcut reads streams, the expert up
  // consumes packed, then down writes y. Only after y has been reduced
  // does ncr_write replace streams from r.alt and the FFN update.
  uint64_t streams = ncr_stream_bytes(&d->res, rows);
  w->streams = take(f, larger(streams, larger(mb.packed, mb.y)));
  w->m.packed = w->m.y = w->streams;

  // The two mixer connectors are dead at the FFN. In ncm_emit_block each
  // projection consumes its input before the next writes its result.
  w->r.x = take(f, larger(rb.x, larger(mb.sc, mb.routed)));
  w->r.mix = take(f, larger(rb.mix, larger(mb.xf, mb.shared)));
  w->m.sc = w->m.routed = w->r.x;
  w->m.xf = w->m.shared = w->r.mix;
  mb.mid = larger(mb.mid, mb.sh_mid);
  rb.upd = larger(rb.upd, larger(mb.lat, mb.normed));

  // GDP and attention finish before r.alt or any FFN temporaries are
  // written. MoE taps (logits, ids, wts) survive until the end of the
  // block. Keep the same handles so qd_plan_ops sees all dependencies.
  typedef struct {
    uint64_t bytes;
    uint32_t *handle;
  } request;
#define BUF(family, field) {family##b.field, &w->family.field}
  enum { slots = 8 };
  request phases[][slots] = {
      {BUF(g, qkv), BUF(g, ab), BUF(g, z), BUF(g, conv_out), BUF(g, y), BUF(g, normed)},
      {BUF(a, q), BUF(a, ik), BUF(a, xn), BUF(a, iq), BUF(a, iw), BUF(a, scores),
       BUF(a, sel), BUF(a, attn)},
      {BUF(r, dense_mid), BUF(r, dense_out)},
      {BUF(r, alt), BUF(m, logits), BUF(m, ids), BUF(m, wts), BUF(m, mid), BUF(m, pos),
       BUF(m, runs), BUF(r, upd)},
      {{(uint64_t)rows * dim * 4, &w->pre}, {(uint64_t)rows16 * dim * 2, &w->out},
       {dim * 2, &w->last}},
  };
#undef BUF
  // Pair largest with largest, second largest with second largest, etc.
  // Each column takes its maximum once. Decreasing a graph's rows or key
  // count cannot grow any column, even if the order changes.
  enum { count = sizeof phases / sizeof *phases };
  uint64_t needs[slots] = {0};
  for (uint32_t i = 0; i < count; ++i) {
    request *p = phases[i];
    for (uint32_t j = 0; j < slots && p[j].handle; ++j) {
      request item = p[j];
      uint32_t at = j;
      while (at && p[at - 1].bytes < item.bytes) {
        p[at] = p[at - 1];
        --at;
      }
      p[at] = item;
    }
    for (uint32_t j = 0; j < slots; ++j)
      if (p[j].bytes > needs[j])
        needs[j] = p[j].bytes;
  }
  for (uint32_t j = 0; j < slots; ++j) {
    uint32_t handle = take(f, needs[j]);
    for (uint32_t i = 0; i < count; ++i)
      if (phases[i][j].handle)
        *phases[i][j].handle = handle;
  }
  // Routed expert activations are consumed before the shared expert,
  // and the shortcut latent, normalized sum and final update are disjoint.
  w->m.sh_mid = w->m.mid;
  if (f->split) { // these outlive the mixer
    w->r.upd = take(f, rb.upd);
    w->m.ids = take(f, mb.ids);
    w->m.wts = take(f, mb.wts);
    if (mb.runs) {
      w->m.pos = take(f, mb.pos);
      w->m.runs = take(f, mb.runs);
    }
  }
  w->m.lat = w->m.normed = w->r.upd;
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
  *out_count = f->cut_count = 0;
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
    if (f->split && k->ffn == NCR_FFN_MOE) {
      ncr_emit_split_block(&g, d, &blk, &w.r, w.streams, pos0, rows, mode, f->cuts + f->cut_count);
      f->cut_count += 2;
      f->picked = (mode & NCR_DECODE) ? w.m.ids : w.m.runs;
    } else {
      ncr_emit_block(&g, d, &blk, &w.r, w.streams, pos0, rows, mode);
    }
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
  if (logits == NK_VERIFY && !g.failed) {
    // Every row through the head and argmax of a one-row step; each kernel
    // computes a row independently of the others.
    uint32_t dim = d->res.dim, V = f->vocab;
    ncr_emit_readout(&g, &d->res, w.streams, f->readout, f->norm_f, w.pre, w.out, rows);
    q35_matrix_linear(&g, w.out, f->head, f->logits, dim, V, rows);
    q35_emit(&g, "vocab_argmax_rows_p1", (const uint32_t[]){f->logits, f->row_vals, f->row_ids},
             3, (const uint32_t[]){V, 64}, 2, 64, rows, 1, 256);
    q35_emit(&g, "vocab_argmax_rows_p2",
             (const uint32_t[]){f->row_vals, f->row_ids, f->row_tokens}, 3,
             (const uint32_t[]){64}, 1, 1, rows, 1, 64);
  } else if (logits && !g.failed) {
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

int nk_forward_rollback(nk_forward *f, uint32_t keep, qd_op *ops, uint32_t max_ops,
                        uint32_t *out_count) {
  *out_count = f->cut_count = 0;
  f->error[0] = 0;
  q35_graph g = {.ops = ops, .max = max_ops, .error = f->error,
                 .error_size = sizeof f->error};
  for (uint32_t b = 0; b < f->blocks && !g.failed; ++b)
    if (f->block[b].mixer == NCR_MIX_GDP)
      ncg_emit_restore(&g, &f->d.gdp, &f->block[b].gdp_cache, keep);
  if (g.failed || f->error[0]) {
    if (!f->error[0])
      fail(f->error, sizeof f->error, "cannot build the NemoChonk rollback");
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
