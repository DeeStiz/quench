// NemoChonk latent MoE emit helpers; see nemochonk_moe.h.
#include "nemochonk_moe.h"
#include "affine_format.h"
#include "checkpoint.h"

#include <stdio.h>
#include <string.h>

#define BIT(n) (1u << (n))

// Slot counts and writable slots, as declared in src/nemochonk_moe.metal
// (tests/nemochonk_moe_unit_test.c checks this table against the source).
static const qd_signature ncm_signatures[] = {
    {"ncm_read_norm", 4, BIT(3), 0},
    {"ncm_router_logits", 5, BIT(4), 0},
    {"ncm_router_logits_bf16", 3, BIT(2), 0},
    {"ncm_route", 4, BIT(2) | BIT(3), 0},
    {"ncm_expert_up", 6, BIT(5), 0},
    {"ncm_expert_down", 6, BIT(5), 0},
    {"ncm_expert_up_mxfp4", 5, BIT(4), 0},
    {"ncm_expert_down_mxfp4", 5, BIT(4), 0},
    {"ncm_expert_up_ggml", 4, BIT(3), 0},
    {"ncm_expert_down_ggml", 4, BIT(3), 0},
    {"ncm_combine_norm", 5, BIT(4), 0},
    {"ncm_plan", 3, BIT(1) | BIT(2), 0},
    {"ncm_pack", 3, BIT(2), 0},
    {"ncm_expert_mm", 6, BIT(5), 0},
    {"ncm_expert_mm_mxfp4", 5, BIT(4), 0},
    {"ncm_expert_mm_ggml", 4, BIT(3), 0},
    {"ncm_act", 1, BIT(0), 0},
    {"ncm_add", 3, BIT(2), 0},
};

static const char *const ncm_kernels[] = {
    "ncm_read_norm",   "ncm_router_logits", "ncm_route",
    "ncm_expert_up",   "ncm_expert_down",   "ncm_combine_norm",
    "ncm_plan",        "ncm_pack",          "ncm_expert_mm",
    "ncm_act",         "ncm_add",           "q35_affine_linear",
    "affine_staged_q4", "affine_staged_q8",
    "ncm_router_logits_bf16", "ncm_expert_up_mxfp4",
    "ncm_expert_down_mxfp4",  "ncm_expert_mm_mxfp4",
    "ncm_expert_up_ggml", "ncm_expert_down_ggml", "ncm_expert_mm_ggml",
};

int ncm_ops_register(void) {
  if (qd_ops_register())
    return -1;
  return qd_register_signatures(
      ncm_signatures, sizeof ncm_signatures / sizeof *ncm_signatures);
}

const qd_signature *ncm_ops_signatures(uint32_t *count) {
  *count = sizeof ncm_signatures / sizeof *ncm_signatures;
  return ncm_signatures;
}

const char *const *ncm_ops_kernels(uint32_t *count) {
  *count = sizeof ncm_kernels / sizeof *ncm_kernels;
  return ncm_kernels;
}

int ncm_dims_check(const ncm_dims *d, char *error, size_t size) {
  const char *why = NULL;
  if (!d->dim || !d->latent || !d->hidden || !d->shared_hidden)
    why = "zero width";
  else if (d->dim % 256u)
    why = "model width must be a multiple of 256";
  else if (d->latent % 256u || d->latent > NCM_MAX_LATENT)
    why = "latent width must be a multiple of 256 up to 1024";
  else if (d->hidden % 128u)
    why = "expert hidden width must be a multiple of 128";
  else if (d->shared_hidden % 64u)
    why = "shared expert width must be a multiple of 64";
  else if (!d->experts || d->experts % 8u || d->experts > NCM_MAX_EXPERTS)
    why = "experts must be a multiple of 8 up to 512";
  else if (!d->topk || d->topk > NCM_MAX_TOPK || d->topk > d->experts)
    why = "top-k must be 1 to 16 and at most the experts";
  else if (!d->streams || d->streams > NCM_MAX_STREAMS)
    why = "1 to 4 residual streams";
  else if (!(d->routed_scale > 0.0f) || !(d->clamp > 0.0f) || !(d->eps > 0.0f))
    why = "routed scale, clamp and norm eps must be positive";
  if (why && size)
    snprintf(error, size, "MoE: %s", why);
  return why ? -1 : 0;
}

uint64_t ncm_expert_code_words(const ncm_dims *d, uint32_t bits) {
  return 2ull * d->hidden * d->latent * bits / 32u;
}

uint64_t ncm_expert_scale_values(const ncm_dims *d) {
  return 2ull * 2ull * d->hidden * d->latent / NCM_QGROUP;
}

int ncm_expert_table(const ncm_dims *d, const uint8_t *bits, uint32_t *table,
                     uint64_t *words, uint64_t *values) {
  uint64_t w = 0, v = 0, half = (uint64_t)d->hidden * d->latent / NCM_QGROUP;
  for (uint32_t e = 0; e < d->experts; ++e) {
    uint32_t b = bits[e];
    if (b < 2u || b > 4u)
      return -1;
    uint64_t m = (uint64_t)d->hidden * d->latent * b / 32u;
    if (w + 2u * m > UINT32_MAX || v + 4u * half > UINT32_MAX)
      return -1;
    uint32_t *r = table + (uint64_t)e * NCM_RECORD;
    r[NCM_REC_BITS] = b;
    r[NCM_REC_UP] = (uint32_t)w;
    r[NCM_REC_UP_SB] = (uint32_t)v;
    r[NCM_REC_DOWN] = (uint32_t)(w + m);
    r[NCM_REC_DOWN_SB] = (uint32_t)(v + 2u * half);
    w += 2u * m;
    v += 4u * half;
  }
  *words = w;
  *values = v;
  return 0;
}

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

uint32_t ncm_pad_rows(uint32_t rows) {
  return up(rows, NCM_TILE_ROWS) * NCM_TILE_ROWS;
}

// Each active expert pads its slots to whole tiles and runs, so at most one
// partial tile and run per expert beyond the slots themselves.
static uint32_t active_experts(const ncm_dims *d, uint32_t slots) {
  return slots < d->experts ? slots : d->experts;
}

uint32_t ncm_grouped_rows(const ncm_dims *d, uint32_t rows) {
  uint32_t slots = rows * d->topk;
  return (up(slots, NCM_TILE_ROWS) + active_experts(d, slots)) * NCM_TILE_ROWS;
}

uint32_t ncm_grouped_runs(const ncm_dims *d, uint32_t rows) {
  uint32_t slots = rows * d->topk;
  return up(slots, NCM_TILE_ROWS * NCM_RUN_TILES) + active_experts(d, slots);
}

ncm_scratch_bytes ncm_scratch_size(const ncm_dims *d, uint32_t rows,
                                   uint32_t mode) {
  uint64_t padded = ncm_pad_rows(rows), slots = (uint64_t)rows * d->topk;
  ncm_scratch_bytes b = {
      .sc = padded * d->dim * 2u,
      .xf = padded * d->dim * 2u,
      .logits = (uint64_t)rows * d->experts * 4u,
      .ids = slots * 4u,
      .wts = slots * 4u,
      .lat = padded * d->latent * 2u,
      .normed = padded * d->latent * 2u,
      .routed = padded * d->dim * 2u,
      .sh_mid = padded * d->shared_hidden * 2u,
      .shared = padded * d->dim * 2u,
  };
  if (mode == NCM_DECODE) {
    b.mid = slots * d->hidden * 4u;
    b.y = slots * d->latent * 4u;
  } else {
    uint64_t cap = ncm_grouped_rows(d, rows);
    b.mid = cap * d->hidden * 2u;
    b.y = cap * d->latent * 4u;
    b.packed = cap * d->latent * 2u;
    b.pos = slots * 4u;
    b.runs = (1u + 2ull * ncm_grouped_runs(d, rows)) * 4u;
  }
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

static int affine_ok(qd_matrix m) {
  return (m.bits == 4u || m.bits == 8u) && m.group == 64u;
}

static int matrix_ok(qd_matrix m) {
  return affine_ok(m) || qd_affine_packed(m.bits).bits;
}

// y[rows, N] = x[rows, K] . W^T, BF16 in and out. Above eight rows the staged
// kernel reads and writes rows up to the next multiple of 16.
static void linear(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                   uint32_t K, uint32_t N, uint32_t rows, uint32_t mode) {
  if (mode == NCM_DECODE || w.bits >= QD_TYPE_GGML) {
    qd_matrix_range(g, x, w, y, K, N, rows, 0, N, 0);
    return;
  }
  EMIT(g, w.bits == 8u ? "affine_staged_q8" : "affine_staged_q4",
       B(x, w.weight, w.scales, w.biases, y, x, x),
       B(K, N, ncm_pad_rows(rows), w.group, 0, 1), N / 64u, up(rows, 64), 1,
       128);
}

int ncm_emit_block(qd_graph *g, const ncm_dims *d, const ncm_weights *w,
                   const ncm_scratch *s, uint32_t streams_in,
                   uint32_t streams_mid, uint32_t out, uint32_t rows,
                   uint32_t mode) {
  return ncm_emit_halves(g, d, w, s, streams_in, streams_mid, out, rows, mode, NCM_WHOLE);
}

int ncm_emit_halves(qd_graph *g, const ncm_dims *d, const ncm_weights *w,
                    const ncm_scratch *s, uint32_t streams_in,
                    uint32_t streams_mid, uint32_t out, uint32_t rows,
                    uint32_t mode, uint32_t halves) {
  char why[96];
  if (g->failed)
    return -1;
  if (ncm_dims_check(d, why, sizeof why))
    return fail(g, why);
  if (!rows)
    return fail(g, "MoE: no rows");
  if (mode != NCM_PREFILL && mode != NCM_DECODE)
    return fail(g, "MoE: unknown mode");
  if (mode == NCM_DECODE && rows > NCM_DECODE_ROWS)
    return fail(g, "MoE: decode takes at most 8 rows");
  if ((w->gate.bits && !affine_ok(w->gate)) || !matrix_ok(w->down) || !matrix_ok(w->up) ||
      !matrix_ok(w->shared_w1) || !matrix_ok(w->shared_w2))
    return fail(g, "MoE: expected 4- or 8-bit groups of 64 or packed projections");
  uint32_t D = d->dim, L = d->latent, H = d->hidden, SH = d->shared_hidden;
  uint32_t E = d->experts, K = d->topk, slots = rows * K;
  int ggml = w->up_ggml || w->down_ggml;
  if (ggml && (w->table || !!w->up_stride != !!w->down_stride ||
               !qd_affine_packed(QD_TYPE_GGML + w->up_ggml).bits ||
               !qd_affine_packed(QD_TYPE_GGML + w->down_ggml).bits ||
               H % 256u || (uint64_t)E * H * L > UINT32_MAX))
    return fail(g, "MoE: invalid packed GGUF expert formats or dimensions");
  uint32_t eps = qd_f32_bits(d->eps), clamp = qd_f32_bits(d->clamp);
  if (halves & NCM_ROUTE)
    EMIT(g, "ncm_read_norm", B(streams_in, w->sc_read, w->sc_norm, s->sc),
         B(D, d->streams, eps), 1, rows, 1, 256);
  if (halves & NCM_EXPERTS)
    EMIT(g, "ncm_read_norm", B(streams_mid, w->ffn_read, w->ffn_norm, s->xf),
         B(D, d->streams, eps), 1, rows, 1, 256);
  if (halves & NCM_ROUTE) {
    if (w->gate.bits)
      EMIT(g, "ncm_router_logits",
           B(s->sc, w->gate.weight, w->gate.scales, w->gate.biases, s->logits),
           B(D, E, rows, w->gate.bits), E / 8u, up(rows, 8), 1, 128);
    else
      EMIT(g, "ncm_router_logits_bf16", B(s->sc, w->gate.weight, s->logits), B(D, E, rows),
           E / 8u, up(rows, 8), 1, 128);
    EMIT(g, "ncm_route", B(s->logits, w->router_bias, s->ids, s->wts),
         B(E, K, qd_f32_bits(d->routed_scale)), 1, rows, 1, 512);
    linear(g, s->sc, w->down, s->lat, D, L, rows, mode);
    if (mode == NCM_PREFILL)
      EMIT(g, "ncm_plan", B(s->ids, s->pos, s->runs), B(slots, E), 1, 1, 1, 512);
  }
  if (!(halves & NCM_EXPERTS))
    return g->failed ? -1 : 0;
  int mxfp4 = !w->table;
  if (mode == NCM_DECODE) {
    if (ggml) {
      EMIT(g, "ncm_expert_up_ggml", B(s->lat, s->ids, w->up_codes, s->mid),
           B(K, clamp, L, H, w->up_ggml, w->up_stride), H / 16u, slots, 1, 128);
      EMIT(g, "ncm_expert_down_ggml", B(s->mid, s->ids, w->down_codes, s->y),
           B(L, H, w->down_ggml, w->down_stride), L / 4u, slots, 1, 128);
    } else if (mxfp4) {
      EMIT(g, "ncm_expert_up_mxfp4", B(s->lat, s->ids, w->up_codes, w->up_scales, s->mid),
           B(K, clamp, L, H), H / 16u, slots, 1, 128);
      EMIT(g, "ncm_expert_down_mxfp4", B(s->mid, s->ids, w->down_codes, w->down_scales, s->y),
           B(L, H), L / 4u, slots, 1, 128);
    } else {
      EMIT(g, "ncm_expert_up", B(s->lat, s->ids, w->table, w->codes, w->scales, s->mid),
           B(K, clamp, L, H), H / 16u, slots, 1, 128);
      EMIT(g, "ncm_expert_down", B(s->mid, s->ids, w->table, w->codes, w->scales, s->y),
           B(L, H), L / 4u, slots, 1, 128);
    }
    EMIT(g, "ncm_combine_norm", B(s->y, s->wts, s->ids, w->latent_norm, s->normed),
         B(L, K, eps, 0), 1, rows, 1, 256);
  } else {
    uint32_t bound = ncm_grouped_runs(d, rows);
    EMIT(g, "ncm_pack", B(s->lat, s->pos, s->packed), B(L, K), slots, 1, 1, 256);
    if (ggml) {
      EMIT(g, "ncm_expert_mm_ggml", B(s->packed, s->runs, w->up_codes, s->mid),
           B(L, H, 0, clamp, w->up_ggml, w->up_stride), H / 64u, bound, 1, 128);
      EMIT(g, "ncm_expert_mm_ggml", B(s->mid, s->runs, w->down_codes, s->y),
           B(H, L, 1, clamp, w->down_ggml, w->down_stride), L / 64u, bound, 1, 128);
    } else if (mxfp4) {
      EMIT(g, "ncm_expert_mm_mxfp4", B(s->packed, s->runs, w->up_codes, w->up_scales, s->mid),
           B(L, H, 0, clamp), H / 64u, bound, 1, 128);
      EMIT(g, "ncm_expert_mm_mxfp4", B(s->mid, s->runs, w->down_codes, w->down_scales, s->y),
           B(H, L, 1, clamp), L / 64u, bound, 1, 128);
    } else {
      EMIT(g, "ncm_expert_mm", B(s->packed, s->runs, w->table, w->codes, w->scales, s->mid),
           B(L, H, 0, clamp), H / 64u, bound, 1, 128);
      EMIT(g, "ncm_expert_mm", B(s->mid, s->runs, w->table, w->codes, w->scales, s->y),
           B(H, L, 1, clamp), L / 64u, bound, 1, 128);
    }
    EMIT(g, "ncm_combine_norm", B(s->y, s->wts, s->pos, w->latent_norm, s->normed),
         B(L, K, eps, 1), 1, rows, 1, 256);
  }
  linear(g, s->normed, w->up, s->routed, L, D, rows, mode);
  linear(g, s->xf, w->shared_w1, s->sh_mid, D, SH, rows, mode);
  uint32_t act = (mode == NCM_DECODE ? rows : ncm_pad_rows(rows)) * SH;
  EMIT(g, "ncm_act", B(s->sh_mid), B(act, clamp), up(act, 256), 1, 1, 256);
  linear(g, s->sh_mid, w->shared_w2, s->shared, SH, D, rows, mode);
  EMIT(g, "ncm_add", B(s->routed, s->shared, out), B(rows * D),
       up(rows * D, 256), 1, 1, 256);
  return g->failed ? -1 : 0;
}
