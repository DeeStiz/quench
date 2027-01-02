// Muse Glimmer 1.5 forward graph builder. See muse_glimmer_graph.h.
#include "muse_glimmer_graph.h"
#include "hardware.h"
#include "int8_prefill.h"
#include "muse_glimmer_draft.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define BIT(n) ((uint16_t)(1u << (n)))

static const qd_signature k_mg15_sigs[] = {
    {"mg15_short_2", 7, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_short_3", 7, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_short_4", 7, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_short_5", 7, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_tile_q4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_tile_short", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_verify_sums", 2, BIT(1), 0},
    {"mg15_verify_2", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_verify_3", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_verify_4", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_verify_5", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_draft_tap", 2, BIT(1), 0},
    {"mg15_draft_q4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_draft_conv", 4, BIT(3), 0},
    {"mg15_draft_parts", 4, BIT(3), 0},
    {"mg15_q4_embed", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_q4_matvec", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_q4_matvec_m1", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_q4_swiglu", 8, BIT(4), BIT(1) | BIT(2) | BIT(3) | BIT(5) | BIT(6) | BIT(7)},
    {"mg15_direct_swiglu", 8, BIT(4), BIT(1) | BIT(2) | BIT(3) | BIT(5) | BIT(6) | BIT(7)},
    {"mg15_q4_staged", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_direct_q4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_residual_norm", 4, BIT(0) | BIT(1), BIT(2) | BIT(3)},
    {"mg15_norm_rope", 3, BIT(2), BIT(1)},
    {"mg15_kv_append", 4, BIT(2) | BIT(3), 0},
    {"mg15_local_gqa_parts", 4, BIT(3), 0},
    {"mg15_global_gqa_parts", 4, BIT(3), 0},
    {"mg15_local_gqa_quad", 4, BIT(3), 0},
    {"mg15_global_gqa_pair", 4, BIT(3), 0},
    {"mg15_global_gqa_quad", 4, BIT(3), 0},
    {"mg15_attn_merge", 2, BIT(1), 0},
    {"mg15_prefill_local", 4, BIT(3), 0},
    {"mg15_prefill_global", 4, BIT(3), 0},
    {"mg15_attn_gate", 3, BIT(2), 0},
    {"mg15_swiglu", 3, BIT(2), 0},
    {"mg15_residual_add", 2, BIT(0), 0},
    {"mg15_copy_row", 2, BIT(1), 0},
    {"mg15_softcap", 1, BIT(0), 0},
    {"mg15_argmax", 2, BIT(1), 0},
};

// Kernels of every checkpoint.
static const char *const k_mg15_kernels[] = {
    "mg15_norm_rope",       "mg15_kv_append",
    "mg15_local_gqa_parts", "mg15_global_gqa_parts", "mg15_attn_merge",
    "mg15_residual_norm",
    "mg15_local_gqa_quad",  "mg15_global_gqa_pair",  "mg15_global_gqa_quad",
    "mg15_prefill_local",   "mg15_prefill_global",   "mg15_attn_gate",
    "mg15_swiglu",          "mg15_residual_add",     "mg15_copy_row",
    "mg15_softcap",         "mg15_argmax",
};

// Projections of packed INT4 matrices: the target's, or the assistant's next
// to an affine target.
static const char *const k_mg15_packed[] = {
    "mg15_q4_embed",      "mg15_q4_matvec", "mg15_q4_matvec_m1", "mg15_direct_q4",
    "mg15_direct_swiglu", "mg15_q4_staged", "mg15_q4_swiglu",
};

int mg15_ops_register(void) {
  return qd_register_signatures(
             k_mg15_sigs, (uint32_t)(sizeof k_mg15_sigs / sizeof *k_mg15_sigs)) ||
         qd_int8_register() || qd_affine_register();
}

mg15_matrix *mg15_layer_matrix(mg15_layer_handles *l, uint32_t which) {
  mg15_matrix *const all[MG15_PROJECTIONS] = {
      [MG15_Q] = &l->q,       [MG15_K] = &l->k,
      [MG15_V] = &l->v,       [MG15_GATE] = &l->gate,
      [MG15_O] = &l->o,       [MG15_MLP_GATE] = &l->mlp_gate,
      [MG15_MLP_UP] = &l->mlp_up, [MG15_MLP_DOWN] = &l->mlp_down};
  return all[which];
}

void mg15_graph_formats(mg15_graph *g) {
  g->embed.format = g->cfg.embed;
  g->head.format = g->cfg.head;
  for (uint32_t i = 0; i < g->cfg.layers; ++i)
    for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w)
      mg15_layer_matrix(&g->layers[i], w)->format = g->cfg.projection[i][w];
}

#define MGDF_SHORT_KERNELS                                                     \
    "mg15_short_2", "mg15_short_3", "mg15_short_4",                            \
    "mg15_short_5"

static const char *const mgdf_short[] = {MGDF_SHORT_KERNELS};

static const char *const k_mg15_verify[] = {
    "mg15_verify_2", "mg15_verify_3", "mg15_verify_4", "mg15_verify_5",
    "mg15_verify_sums", "mg15_tile_q4",
};

static const char *const mgdf_kernels[] = {
    "mg15_draft_tap",
    MGDF_SHORT_KERNELS,
    "mg15_draft_q4", "mg15_draft_conv", "mg15_tile_short",
    "mg15_draft_parts", "vocab_topk_pass1_16",
    "vocab_topk_pass2_16", "dflash_bf16_linear_small"
};
#undef MGDF_SHORT_KERNELS

static uint32_t add_kernels(const char **names, uint32_t count,
                            const char *const *add, size_t extra) {
  for (size_t i = 0; add && i < extra; ++i) {
    uint32_t j = 0;
    while (j < count && strcmp(names[j], add[i]))
      ++j;
    if (j == count && count < MG15_MAX_KERNELS)
      names[count++] = add[i];
  }
  return count;
}

static int affine_int8_matrix(qd_affine f) {
  return !f.lut && f.group == 64u && (f.bits == 4u || f.bits == 8u) &&
         (f.table == QD_TYPE_BF16 || f.table == QD_TYPE_F16);
}

int mg15_graph_int8(const mg15_graph *g) {
  if (!g->int8_prefill)
    return 0;
  if (!g->cfg.affine)
    return 1;
  for (uint32_t i = 0; i < g->cfg.layers; ++i)
    for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w)
      if (affine_int8_matrix(g->cfg.projection[i][w]))
        return 1;
  return 0;
}

uint32_t mg15_graph_kernels(const mg15_graph *g, const char **names) {
#define ADD(LIST) n = add_kernels(names, n, LIST, sizeof LIST / sizeof *LIST)
  uint32_t n = 0;
  const mg15_config *c = &g->cfg;
  ADD(k_mg15_kernels);
  if (!c->affine || g->draft)
    ADD(k_mg15_packed);
  if (g->draft || (!c->affine && g->can_verify))
    ADD(k_mg15_verify);
  if (g->draft)
    ADD(mgdf_kernels);
  if (mg15_graph_int8(g)) {
    uint32_t extra;
    const char *const *int8 = qd_int8_kernels(&extra);
    n = add_kernels(names, n, int8, extra);
  }
  if (c->affine) {
    static const char *const embed[] = {"affine_embed"};
    ADD(embed);
    n = add_kernels(names, n, qd_affine_kernels(c->head), QD_AFFINE_KERNELS);
    for (uint32_t i = 0; i < c->layers; ++i)
      for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w)
        n = add_kernels(names, n, qd_affine_kernels(c->projection[i][w]), QD_AFFINE_KERNELS);
  }
#undef ADD
  return n;
}

static inline uint32_t f32_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

static uint32_t up_div(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

uint32_t mg15_decode_parts_for(uint32_t span, uint32_t rows, int is_sliding,
                               uint32_t window, uint32_t gpu_cores) {
  if (!rows)
    return 1u;
  uint32_t visible = is_sliding && span > window ? window : span;
  if (visible < 128u)
    return 1u;
  uint32_t cap = qd_hardware_scale_parts_pow2(is_sliding ? 16u : 64u, is_sliding ? 4u : 8u,
                                              is_sliding ? 32u : 128u, gpu_cores);
  uint32_t max_budget = qd_hardware_scale_parts_pow2(is_sliding ? 32u : 64u, 8u,
                                                     is_sliding ? 64u : 128u, gpu_cores);
  uint32_t budget = max_budget / rows;
  if (!budget)
    budget = 1u;
  if (budget > cap)
    budget = cap;
  uint32_t by_len = up_div(visible, 64u);
  if (by_len < budget)
    budget = by_len;
  return budget ? budget : 1u;
}

uint32_t mg15_decode_parts(uint32_t span, uint32_t rows, int is_sliding,
                           uint32_t window) {
  return mg15_decode_parts_for(span, rows, is_sliding, window, 0);
}

typedef struct {
  mg15_graph *g;
  qd_op *ops;
  uint32_t count, max;
  int failed, verify;
  uint32_t sums, sum_input;
  // 8-bit prompt projections: the input's codes and steps (codes is 0 for a
  // batch in BF16) and the input they were made from.
  uint32_t codes, steps, coded;
} builder;

static int fail(builder *b, const char *fmt, ...) {
  if (!b->failed) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(b->g->error, sizeof b->g->error, fmt, args);
    va_end(args);
    b->failed = 1;
  }
  return -1;
}

static void emit(builder *b, const char *kernel, const uint32_t *bufs,
                 uint8_t nbuf, const uint32_t *params, uint32_t nparam,
                 uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width) {
  if (b->failed)
    return;
  if (b->g->error[0]) {
    b->failed = 1;
    return;
  }
  // A projection can only reuse its immediate sibling's activation sums or
  // 8-bit codes.
  b->sum_input = b->coded = 0;
  if (b->count >= b->max) {
    fail(b, "Muse Glimmer graph exceeded %u ops", b->max);
    return;
  }
  qd_op *op = &b->ops[b->count++];
  memset(op, 0, sizeof *op);
  op->kernel = kernel;
  op->count = nbuf;
  memcpy(op->buffers, bufs, nbuf * sizeof *bufs);
  memcpy(op->params, params, nparam * sizeof *params);
  op->groups[0] = gx;
  op->groups[1] = gy;
  op->groups[2] = gz;
  op->width = width;
}

static uint32_t alloc_buf(mg15_graph *g, uint64_t bytes) {
  return qd_scratch_alloc(&g->scratch, bytes, g->error, sizeof g->error);
}

#define B(...) ((uint32_t[]){__VA_ARGS__})
#define P(...) ((uint32_t[]){__VA_ARGS__})

// Keep the staged kernel for shorter prompts and wide reductions.
// These long-prompt shapes have complete 256-weight groups, full
// column tiles and 32-bit element indices.
static int direct_q4(uint32_t k, uint32_t n, uint32_t m) {
  if (m < 1024u || m > 2048u)
    return 0;
  if (k == MGDF_Q && n == MGDF_H)
    return 1;
  return k == MGDF_H && (n == MGDF_Q || n == 2u * MG15_HEAD_DIM ||
                         n == MGDF_KV || n == MGDF_FF);
}

static void emit_op(builder *b, const qd_op *op, const uint32_t *bufs) {
  emit(b, op->kernel, bufs, op->count, op->params, 3, op->groups[0], op->groups[1],
       op->groups[2], op->width);
}

// The codes of x, made once for consecutive projections of the same input.
static void emit_codes(builder *b, uint32_t x, uint32_t k, uint32_t m, int g64) {
  if (x && b->coded == x)
    return;
  qd_op op = {0};
  if (g64)
    qd_int8_pack_g64(k, m, &op);
  else
    qd_int8_pack(k, m, &op);
  emit_op(b, &op, B(x, b->codes, b->steps));
}

static void emit_embed(builder *b, uint32_t ids, uint32_t out, uint32_t rows,
                       float eps) {
  const mg15_matrix *w = &b->g->embed;
  const uint32_t *bufs = B(ids, w->packed, w->scale, w->offset, out);
  uint32_t H = b->g->cfg.hidden;
  qd_op op = {0};
  if (!w->format.bits)
    emit(b, "mg15_q4_embed", bufs, 5, P(H, rows, f32_bits(eps)), 3, 1u, rows, 1u, 256u);
  else if (qd_affine_embed(w->format, H, rows, eps, &op))
    fail(b, "no affine kernel for a %u-bit embedding", w->format.bits);
  else
    emit(b, op.kernel, bufs, op.count, op.params, 6, op.groups[0], op.groups[1],
         op.groups[2], op.width);
}

static void emit_linear(builder *b, uint32_t x, mg15_matrix w, uint32_t y,
                        uint32_t k, uint32_t n, uint32_t m) {
  if (w.format.bits) {
    qd_op op = {0};
    if (b->codes && affine_int8_matrix(w.format) && qd_int8_fits_g64(k, n, m)) {
      qd_int8_affine_g64(k, n, m, w.format.bits, w.format.table == QD_TYPE_F16, &op);
      emit_codes(b, x, k, m, 1);
      emit_op(b, &op, B(b->codes, w.packed, w.scale, w.offset, y, b->steps));
      b->coded = x != y ? x : 0;
    } else if (qd_affine_project(w.format, k, n, m, &op))
      fail(b, "no affine kernel for a %u-bit %u x %u matrix", w.format.bits, n, k);
    else
      emit(b, op.kernel, B(x, w.packed, w.scale, w.offset, y), op.count, op.params, 6,
           op.groups[0], op.groups[1], op.groups[2], op.width);
  } else if (m == 1u) {
    emit(b, "mg15_q4_matvec_m1", B(x, w.packed, w.scale, w.offset, y), 5,
         P(k, n, 1u), 3, up_div(n, 8u), 1u, 1u, 256u);
  } else if (b->verify) {
    // Each SIMD group reads full 512-column strips for two output
    // channels. Bound the uncompressed weight index before narrowing.
    if (!k || k % 512u || !n || n % 4u || (uint64_t)k * n > UINT32_MAX) {
      fail(b, "invalid verification matrix %u x %u", k, n);
      return;
    }
    if (m >= MGDF_TILE) {
      emit(b, "mg15_tile_q4", B(x, w.packed, w.scale, w.offset, y), 5,
           P(k, n, m), 3, up_div(n, 32u), 1u, 1u, 32u);
      return;
    }
    if (b->sum_input != x || !x)
      emit(b, "mg15_verify_sums", B(x, b->sums), 2, P(0u), 1,
           k / 512u * m, 1u, 1u, 32u);
    uint32_t groups = m < 5u ? 2u : 1u;
    emit(b, k_mg15_verify[m - 2u],
         B(x, w.packed, w.scale, w.offset, y, b->sums), 6,
         P(k, n, m), 3, n / (2u * groups), 1u, 1u, 32u * groups);
    b->sum_input = x != y ? x : 0;
  } else if (m < 16u) {
    emit(b, "mg15_q4_matvec", B(x, w.packed, w.scale, w.offset, y), 5,
         P(k, n, m), 3, up_div(n, 4u), 1u, 1u, 128u);
  } else if (b->codes && qd_int8_fits(k, n, m)) {
    qd_op op = {0};
    qd_int8_packed(k, n, m, &op);
    emit_codes(b, x, k, m, 0);
    emit_op(b, &op, B(b->codes, w.packed, w.scale, w.offset, y, b->steps));
    b->coded = x != y ? x : 0;
  } else if (direct_q4(k, n, m)) {
    emit(b, "mg15_direct_q4", B(x, w.packed, w.scale, w.offset, y), 5,
         P(k, n, m), 3, n / 64u, up_div(m, 32u), 1u, 64u);
  } else {
    emit(b, "mg15_q4_staged", B(x, w.packed, w.scale, w.offset, y), 5,
         P(k, n, m), 3, n / 64u, up_div(m, 64u), 1u, 128u);
  }
}

// The kernels that compute silu(gate) * up in one pass take two matrices of
// one format. An affine file may mix them within a layer.
static int fused_swiglu(const mg15_layer_handles *l) {
  return qd_affine_equal(l->mlp_gate.format, l->mlp_up.format);
}

static void draft_norm(builder *b, uint32_t in, uint32_t weight, uint32_t out,
                       uint32_t rows, uint32_t heads, uint32_t pos) {
  uint32_t dim = heads == 1u ? MGDF_H : 128u;
  uint32_t flags = heads == 1u ? 0u : MG15_NORM_ROPE;
  emit(b, "mg15_norm_rope", B(in, weight, out), 3,
       P(dim, heads, f32_bits(1e-5f), flags, 0u, f32_bits(500000.0f), pos),
       7, heads, rows, 1u, heads == 1u ? 256u : 128u);
}

// Project the five tapped residual streams once and append projected keys
// and values for every assistant layer. A speculative suffix is unreachable
// after truncation. Keeping ring indices identical makes restores exact.
static void draft_append(builder *b, uint32_t pos, uint32_t rows) {
  mg15_graph *g = b->g;
  const mg15_draft *d = g->draft;
  uint32_t hidden = alloc_buf(g, (uint64_t)rows * MGDF_H * 2u);
  uint32_t k = alloc_buf(g, (uint64_t)rows * MGDF_KV * 2u);
  uint32_t kr = alloc_buf(g, (uint64_t)rows * MGDF_KV * 2u);
  uint32_t v = alloc_buf(g, (uint64_t)rows * MGDF_KV * 2u);
  if (g->error[0]) {
    b->failed = 1;
    return;
  }
  emit_linear(b, d->taps, d->fc, hidden, MGDF_H * MGDF_TAPS, MGDF_H, rows);
  draft_norm(b, hidden, d->hidden_norm, hidden, rows, 1, pos);
  for (uint32_t i = 0; i < MGDF_LAYERS; ++i) {
    const mgdf_layer *l = &d->layer[i];
    emit_linear(b, hidden, l->k, k, MGDF_H, MGDF_KV, rows);
    emit_linear(b, hidden, l->v, v, MGDF_H, MGDF_KV, rows);
    draft_norm(b, k, l->k_norm, kr, rows, 8, pos);
    emit(b, "mg15_kv_append", B(kr, v, l->kc, l->vc), 4,
         P(MGDF_KV, rows, pos, d->slots), 4, rows * MGDF_KV / 256u, 1u, 1u, 256u);
  }
}

static void draft_bf16(builder *b, uint32_t x, uint32_t w, uint32_t y,
                       uint32_t n, uint32_t m) {
  emit(b, "dflash_bf16_linear_small", B(x, w, y), 3, P(MGDF_H, n, m),
       3, n / 8u, up_div(m, 8u), 1u, 128u);
}

static void draft_conv(builder *b, mgdf_conv conv, uint32_t x, uint32_t delta,
                       uint32_t out, uint32_t side) {
  if (!side)
    draft_bf16(b, x, conv.projection, delta, MGDF_CONV, MGDF_BLOCK);
  emit(b, "mg15_draft_conv", B(x, delta, conv.base, out), 4, P(MGDF_H, side),
       2, MGDF_H / 256, MGDF_BLOCK, 1u, 256u);
}

// A single mask block always covers all 16 rows. Two SIMD groups
// cover adjacent tiles on the wider query and feedforward projections.
static void draft_linear(builder *b, uint32_t x, mg15_matrix w, uint32_t out,
                         uint32_t k, uint32_t n) {
  uint32_t groups = n == MGDF_Q || n == MGDF_FF ? 2u : 1u;
  emit(b, "mg15_draft_q4", B(x, w.packed, w.scale, w.offset, out), 5,
       P(k, n, MGDF_BLOCK), 3, n / (32u * groups), 1u, 1u, 32u * groups);
}

int mgdf_graph(mg15_graph *g, uint32_t prefix, uint32_t rows, qd_op *ops,
               uint32_t max_ops, uint32_t *count) {
  g->error[0] = 0;
  builder b = {.g = g, .ops = ops, .max = max_ops};
  const mg15_draft *d = g->draft;
  if (!d || !rows || rows >= MGDF_MAX_VERIFY || prefix >= g->capacity)
    return fail(&b, "invalid Glimmer DFlash block");
  // All sixteen hidden rows interact even when only a few predictions will
  // be verified. Only the requested mask rows need vocabulary projections.
  const uint32_t m = MGDF_BLOCK, h = MGDF_H, f = MGDF_FF, v = MGDF_VOCAB;
  const uint32_t q = MGDF_Q, kv = MGDF_KV;
  qd_scratch_reset(&g->scratch);
  uint32_t x = alloc_buf(g, m * h * 2u);
  uint32_t norm = alloc_buf(g, m * h * 2u);
  uint32_t conv = alloc_buf(g, m * h * 2u);
  uint32_t delta = alloc_buf(g, m * MGDF_CONV * 2u);
  uint32_t query = alloc_buf(g, m * q * 2u);
  uint32_t qr = alloc_buf(g, m * q * 2u);
  uint32_t key = alloc_buf(g, m * kv * 2u);
  uint32_t kr = alloc_buf(g, m * kv * 2u);
  uint32_t value = alloc_buf(g, m * kv * 2u);
  uint32_t gate = alloc_buf(g, m * f * 2u);
  uint32_t up = alloc_buf(g, m * f * 2u);
  uint32_t scores = alloc_buf(g, rows * v * 2u);
  const uint32_t blocks = 64;
  uint32_t vals = alloc_buf(g, rows * blocks * MGDF_TOP * 4u);
  uint32_t ids = alloc_buf(g, rows * blocks * MGDF_TOP * 4u);
  uint32_t bad = alloc_buf(g, rows * blocks * 4u);
  uint32_t meta = alloc_buf(g, rows * 16u);
  // Provision the largest block for every prefix, including the primer at 0.
  const uint32_t max_parts = 16u;
  // Each query sees a local prefix and all later mask positions.
  // The first query sees the longest span. Split it into 32-key tiles.
  uint32_t span = prefix + 1u < MGDF_WINDOW ? prefix + 1u : MGDF_WINDOW;
  uint32_t parts = up_div(span + m - 1u, 32u);
  if (parts > max_parts)
    parts = max_parts;
  uint32_t partial = alloc_buf(g, m * 32u * max_parts * 130u * 4u);
  if (rows > 1u)
    b.sums = alloc_buf(g, (uint64_t)rows * (h / 16u) * 4u);
  if (g->error[0])
    return -1;
  // The assistant shares the raw embedding table. Its input RMSNorm is
  // applied by the first transformer layer.
  emit_embed(&b, d->ids, x, m, 0.0f);
  for (uint32_t i = 0; i < MGDF_LAYERS && !b.failed; ++i) {
    const mgdf_layer *l = &d->layer[i];
    draft_norm(&b, x, l->in_norm, norm, m, 1, prefix);
    draft_conv(&b, l->attn_conv, norm, delta, conv, 0);
    draft_linear(&b, conv, l->q, query, h, q);
    draft_linear(&b, conv, l->k, key, h, kv);
    draft_linear(&b, conv, l->v, value, h, kv);
    draft_norm(&b, query, l->q_norm, qr, m, 32, prefix);
    draft_norm(&b, key, l->k_norm, kr, m, 8, prefix);
    // The assistant ring has sixteen extra slots for these disposable K/Vs.
    emit(&b, "mg15_kv_append", B(kr, value, l->kc, l->vc), 4,
         P(kv, m, prefix, d->slots), 4, m * kv / 256, 1, 1, 256);
    emit(&b, "mg15_draft_parts", B(qr, l->kc, l->vc, partial), 4,
         P(prefix, m, d->slots, 32u, 8u, MGDF_WINDOW, parts), 7, 32u, 1u, parts, 32u);
    emit(&b, "mg15_attn_merge", B(partial, query), 2, P(parts, 32u), 2, 32u,
         m, 1u, 128u);
    draft_linear(&b, query, l->o, norm, q, h);
    draft_conv(&b, l->attn_conv, norm, delta, conv, 1);
    emit(&b, "mg15_residual_add", B(x, conv), 2, P(m * h), 1,
         m * h / 256u, 1u, 1u, 256u);

    draft_norm(&b, x, l->mid_norm, norm, m, 1, prefix);
    draft_conv(&b, l->mlp_conv, norm, delta, conv, 0);
    draft_linear(&b, conv, l->gate, gate, h, f);
    draft_linear(&b, conv, l->up, up, h, f);
    emit(&b, "mg15_swiglu", B(gate, up, gate), 3, P(m * f), 1,
         m * f / 256u, 1u, 1u, 256u);
    draft_linear(&b, gate, l->down, norm, f, h);
    draft_conv(&b, l->mlp_conv, norm, delta, conv, 1);
    emit(&b, "mg15_residual_add", B(x, conv), 2, P(m * h), 1,
         m * h / 256u, 1u, 1u, 256u);
  }
  emit(&b, "mg15_copy_row", B(x, conv), 2, P(rows * h, h, 0u), 3,
       rows * h / 256u, 1u, 1u, 256u);
  draft_norm(&b, conv, d->norm, norm, rows, 1, prefix);
  // Only the selector's narrow vocabulary projection uses the verifier.
  // The five transformer layers still see the complete 16-row block.
  b.verify = rows > 1u;
  uint32_t choices = v;
  if (rows > 1u && d->shortlist) {
    choices = d->shortlist;
    if (choices > v || choices < MGDF_TOP || choices % 4u || !d->channels ||
        g->head.format.bits)
      return fail(&b, "invalid DFlash shortlist");
    if (rows >= MGDF_TILE) {
      emit(&b, "mg15_tile_short",
           B(norm, g->head.packed, g->head.scale, g->head.offset, scores, d->channels), 6,
           P(h, choices, rows), 3, up_div(choices, 32u), 1u, 1u, 32u);
    } else {
      emit(&b, "mg15_verify_sums", B(norm, b.sums), 2, P(0u), 1,
           h / 512u * rows, 1u, 1u, 32u);
      uint32_t groups = rows < 5u ? 2u : 1u;
      emit(&b, mgdf_short[rows - 2u],
           B(norm, g->head.packed, g->head.scale, g->head.offset, scores, b.sums, d->channels), 7,
           P(h, choices, rows), 3, choices / (2u * groups), 1u, 1u, 32u * groups);
    }
  } else {
    emit_linear(&b, norm, g->head, scores, h, v, rows);
  }
  draft_bf16(&b, norm, d->hidden_projection, d->proj, MGDF_RANK, rows);
  emit(&b, "vocab_topk_pass1_16", B(scores, g->dummy, vals, ids, bad),
       5, P(choices, blocks, 0u, 0u), 4, blocks, rows, 1u, 256u);
  emit(&b, "vocab_topk_pass2_16",
       B(vals, ids, bad, d->top_logits, d->top_ids, meta), 6, P(blocks, 0u),
       2, 1u, rows, 1u, 256u);
  *count = b.count;
  return b.failed ? -1 : 0;
}

int mg15_graph_build(mg15_graph *g, uint32_t pos0, uint32_t rows,
                     int want_logits, qd_op *ops, uint32_t max_ops,
                     uint32_t *out_count) {
  g->error[0] = 0;
  if (mg15_ops_register()) {
    snprintf(g->error, sizeof g->error, "cannot register Muse Glimmer signatures");
    return -1;
  }
  builder b = {.g = g, .ops = ops, .max = max_ops};
  if (!rows) {
    if (out_count)
      *out_count = 0;
    return 0;
  }
  const uint32_t input_rows = rows;
  // Verification keeps the decode path's attention at every width.
  // Bulk copy verification runs the BF16 prefill backbone into g->bulk_x.
  const int bulk = want_logits == MG15_BULK;
  const int small = rows < 16u || want_logits == MG15_VERIFY;
  b.verify = want_logits == MG15_VERIFY;
  if (b.verify && ((!g->draft && !g->can_verify) || rows > MGDF_MAX_VERIFY))
    return fail(&b, "invalid DFlash verification width");
  if (bulk && (!g->bulk_x || rows < MG15_BULK_MIN || rows > MG15_BULK_MAX))
    return fail(&b, "invalid bulk verification width");
  if (pos0 + rows > g->capacity)
    return fail(&b, "position %u+%u exceeds capacity %u", pos0, rows, g->capacity);
  if (mg15_reserve(g, pos0 + rows))
    return fail(&b, "no memory for position %u of the conversation", pos0 + rows);

  const mg15_config *c = &g->cfg;
  uint32_t H = c->hidden, FF = c->intermediate, V = c->vocab;
  uint32_t Q = mg15_q_dim(c), KV = mg15_kv_dim(c);
  uint32_t heads = c->heads, kvh = c->kv_heads, D = c->head_dim;
  uint32_t eps_pre = f32_bits(c->rms_norm_eps);
  uint32_t eps_post = f32_bits(c->post_norm_eps);
  uint32_t qk_scale = f32_bits(c->qk_scale_factor);
  uint32_t out_mult = f32_bits(c->output_multiplier);
  uint32_t softcap = f32_bits(c->final_logit_softcapping);

  qd_scratch_reset(&g->scratch);
  uint32_t x = alloc_buf(g, (uint64_t)rows * H * 2u);
  uint32_t norm_h = alloc_buf(g, (uint64_t)rows * H * 2u);
  uint32_t q = alloc_buf(g, (uint64_t)rows * Q * 2u);
  uint32_t qr = alloc_buf(g, (uint64_t)rows * Q * 2u);
  uint32_t gate_a = alloc_buf(g, (uint64_t)rows * Q * 2u);
  uint32_t k = alloc_buf(g, (uint64_t)rows * KV * 2u);
  uint32_t kr = alloc_buf(g, (uint64_t)rows * KV * 2u);
  uint32_t v = alloc_buf(g, (uint64_t)rows * KV * 2u);
  uint32_t ctx = alloc_buf(g, (uint64_t)rows * Q * 2u);
  uint32_t ff_g = alloc_buf(g, (uint64_t)rows * FF * 2u);
  int two_ff = small;
  for (uint32_t i = 0; i < c->layers && !two_ff; ++i)
    two_ff = !fused_swiglu(&g->layers[i]);
  uint32_t ff_u = two_ff ? alloc_buf(g, (uint64_t)rows * FF * 2u) : 0;
  // The widest input is the down projection's. Bulk verification stays in BF16.
  if (mg15_graph_int8(g) && !small && !bulk &&
      (c->affine ? qd_int8_fits_g64(FF, H, rows) : qd_int8_fits(FF, H, rows))) {
    b.codes = alloc_buf(g, qd_int8_code_bytes(FF, rows));
    b.steps = alloc_buf(g, c->affine ? qd_int8_step_bytes_g64(FF, rows)
                                     : qd_int8_step_bytes(FF, rows));
  }
  if (g->error[0])
    return -1;

  if (b.verify && rows > 1u) {
    uint32_t max_k = g->draft ? MGDF_H * MGDF_TAPS : (FF > H ? FF : H);
    b.sums = alloc_buf(g, (uint64_t)rows * (max_k / 16u) * 4u);
  }

  // Match the per-row decode partition count when verifying. The caller
  // stops before a length that would change either partition count.
  uint32_t parallel = b.verify ? 1u : rows;
  uint32_t partial = 0;
  if (small) {
    uint32_t max_parts =
        mg15_decode_parts_for(pos0 + rows, parallel, 0, c->sliding_window, g->gpu_cores);
    uint32_t loc_parts =
        mg15_decode_parts_for(pos0 + rows, parallel, 1, c->sliding_window, g->gpu_cores);
    if (loc_parts > max_parts)
      max_parts = loc_parts;
    partial = alloc_buf(g, (uint64_t)rows * heads * max_parts * (D + 2u) * 4u);
    if (g->error[0])
      return -1;
  }

  // Embedding lookup + weightless RMSNorm (MuseGlimmerTextNormedEmbedding).
  emit_embed(&b, g->io_ids, x, rows, c->rms_norm_eps);

  for (uint32_t i = 0; i < c->layers && !b.failed; ++i) {
    const mg15_layer_handles *l = &g->layers[i];
    int sliding = c->is_sliding[i] != 0;
    uint32_t theta_bits = sliding ? f32_bits(c->rope_theta[i]) : 0u;
    // Without rotary positions the order within a head makes no difference.
    uint32_t rope = !sliding           ? 0u
                    : c->adjacent_pairs ? MG15_NORM_ROPE | MG15_NORM_PAIRS
                                        : MG15_NORM_ROPE;
    uint32_t q_flags = MG15_NORM_NO_WEIGHT | MG15_NORM_QK_SCALE | rope;
    uint32_t k_flags = MG15_NORM_NO_WEIGHT | rope;

    // The released Glimmer assistant taps inputs to layers 1, 13, 25, 37, 49.
    if (g->draft && i % 12u == 1u && i / 12u < MGDF_TAPS)
      emit(&b, "mg15_draft_tap", B(x, g->draft->taps), 2, P(H, MGDF_TAPS, i / 12u),
           3, up_div(H, 256u), rows, 1u, 256u);
    // Subsequent input norms are part of the preceding residual.
    if (!i)
      emit(&b, "mg15_norm_rope", B(x, l->input_norm, norm_h), 3,
           P(H, 1u, eps_pre, MG15_NORM_OFFSET, 0u, 0u, pos0), 7, 1u, rows, 1u,
           256u);
    // An intermediate chunk has no consumer of the last layer's output.
    // Its keys and values and the assistant's input taps still cover every row.
    int last = i + 1u == c->layers && !g->tap;
    int kv_only = last && !want_logits;
    if (!kv_only)
      emit_linear(&b, norm_h, l->q, q, H, Q, rows);
    emit_linear(&b, norm_h, l->k, k, H, KV, rows);
    emit_linear(&b, norm_h, l->v, v, H, KV, rows);
    // QK norm (weightless, eps = rms_norm_eps), q * qk_scale, RoPE on sliding.
    if (!kv_only) {
      emit_linear(&b, norm_h, l->gate, gate_a, H, Q, rows);
      emit(&b, "mg15_norm_rope", B(q, g->dummy, qr), 3,
           P(D, heads, eps_pre, q_flags, qk_scale, theta_bits, pos0), 7, heads,
           rows, 1u, 128u);
    }
    emit(&b, "mg15_norm_rope", B(k, g->dummy, kr), 3,
         P(D, kvh, eps_pre, k_flags, 0u, theta_bits, pos0), 7, kvh, rows, 1u,
         128u);

    emit(&b, "mg15_kv_append", B(kr, v, l->kc, l->vc), 4,
         P(KV, rows, pos0, l->slots), 4, up_div(rows * KV, 256u), 1u, 1u, 256u);

    if (kv_only)
      break;

    // Retain the last 64 to 127 rows for the output tile. A multiple of
    // 64 preserves the attention and projection tile boundaries. Only
    // compact large prompt chunks. The dropped region is larger than
    // the tail, so each copy reads and writes disjoint ranges.
    if (last && rows >= 1024u && rows <= 2048u) {
      uint32_t drop = (rows / 64u - 1u) * 64u;
      rows -= drop;
      emit(&b, "mg15_copy_row", B(x, x), 2, P(rows * H, drop * H, 0u), 3,
           up_div(rows * H, 256u), 1u, 1u, 256u);
      emit(&b, "mg15_copy_row", B(qr, qr), 2, P(rows * Q, drop * Q, 0u), 3,
           up_div(rows * Q, 256u), 1u, 1u, 256u);
      emit(&b, "mg15_copy_row", B(gate_a, gate_a), 2, P(rows * Q, drop * Q, 0u), 3,
           up_div(rows * Q, 256u), 1u, 1u, 256u);
    }

    if (small) {
      uint32_t parts =
          mg15_decode_parts_for(pos0 + rows, parallel, sliding, c->sliding_window, g->gpu_cores);
      // A group of query heads can share reads only within one KV head.
      uint32_t group = heads / kvh;
      uint32_t pack = 1u;
      const char *op = sliding ? "mg15_local_gqa_parts" : "mg15_global_gqa_parts";
      // Small batches need more independent SIMD groups. With five
      // or more rows, amortize each KV read across four query heads.
      if (rows >= 5u && group % 4u == 0u) {
        pack = 4u;
        op = sliding ? "mg15_local_gqa_quad" : "mg15_global_gqa_quad";
      } else if (!sliding && group % 2u == 0u) {
        pack = 2u;
        op = "mg15_global_gqa_pair";
      }
      uint32_t simds = (group / pack) % 2u ? 1u : 2u;
      if (sliding) {
        emit(&b, op, B(qr, l->kc, l->vc, partial), 4,
             P(pos0, parts, l->slots, heads, kvh, c->sliding_window), 6,
             heads / (pack * simds), parts, rows, simds * 32u);
      } else {
        emit(&b, op, B(qr, l->kc, l->vc, partial), 4,
             P(pos0, parts, heads, kvh), 4,
             heads / (pack * simds), parts, rows, simds * 32u);
      }
      emit(&b, "mg15_attn_merge", B(partial, ctx), 2, P(parts, heads), 2, heads,
           rows, 1u, D);
    } else {
      // Adjacent query heads share the same KV reads. Keep groups inside
      // a single GQA family, falling back to one head for irregular shapes.
      uint32_t pack = sliding ? 2u : 4u;
      if ((heads / kvh) % pack)
        pack = 1u;
      emit(&b, sliding ? "mg15_prefill_local" : "mg15_prefill_global",
           B(qr, l->kc, l->vc, ctx), 4,
           P(pos0 + (input_rows - rows), rows, l->slots, heads, kvh, c->sliding_window),
           sliding ? 6u : 5u, heads / pack, up_div(rows, 16u), 1u, pack * 32u);
    }

    // Output gate: ctx = ctx * sigmoid(gate_a) (writes back to qr).
    emit(&b, "mg15_attn_gate", B(ctx, gate_a, qr), 3, P(rows * Q), 1,
         up_div(rows * Q, 256u), 1u, 1u, 256u);

    // Output projection + post-attention centered RMSNorm (post_norm_eps).
    emit_linear(&b, qr, l->o, norm_h, Q, H, rows);
    emit(&b, "mg15_residual_norm", B(x, norm_h, l->post_attn_norm, l->pre_ff_norm), 4,
         P(H, eps_post, eps_pre, 1u), 4, 1u, rows, 1u, 256u);

    if (small || !fused_swiglu(l)) {
      emit_linear(&b, norm_h, l->mlp_gate, ff_g, H, FF, rows);
      emit_linear(&b, norm_h, l->mlp_up, ff_u, H, FF, rows);
      emit(&b, "mg15_swiglu", B(ff_g, ff_u, ff_g), 3, P(rows * FF), 1,
           up_div(rows * FF, 256u), 1u, 1u, 256u);
    } else if (b.codes && !l->mlp_gate.format.bits && qd_int8_fits(H, FF, rows)) {
      // Two products from the same codes; the second folds the gate in place.
      emit_linear(&b, norm_h, l->mlp_gate, ff_g, H, FF, rows);
      qd_op op = {0};
      qd_int8_packed_swiglu(H, FF, rows, &op);
      emit_op(&b, &op, B(b.codes, l->mlp_up.packed, l->mlp_up.scale, l->mlp_up.offset, ff_g,
                         b.steps));
    } else if (b.codes && l->mlp_gate.format.bits == 4u &&
               affine_int8_matrix(l->mlp_gate.format) && qd_int8_fits_g64(H, FF, rows)) {
      emit_linear(&b, norm_h, l->mlp_gate, ff_g, H, FF, rows);
      qd_op op = {0};
      qd_int8_affine_g64_swiglu(H, FF, rows, l->mlp_up.format.table == QD_TYPE_F16, &op);
      emit_op(&b, &op, B(b.codes, l->mlp_up.packed, l->mlp_up.scale, l->mlp_up.offset, ff_g,
                         b.steps));
    } else if (l->mlp_gate.format.bits) {
      qd_op op = {0};
      if (qd_affine_swiglu(l->mlp_gate.format, H, FF, rows, &op))
        fail(&b, "no affine kernel for a %u-bit %u x %u matrix",
             l->mlp_gate.format.bits, FF, H);
      else
        emit(&b, op.kernel,
             B(norm_h, l->mlp_gate.packed, l->mlp_gate.scale, l->mlp_gate.offset,
               ff_g, l->mlp_up.packed, l->mlp_up.scale, l->mlp_up.offset),
             op.count, op.params, 6, op.groups[0], op.groups[1], op.groups[2], op.width);
    } else {
      int direct = direct_q4(H, FF, rows);
      emit(&b, direct ? "mg15_direct_swiglu" : "mg15_q4_swiglu",
           B(norm_h, l->mlp_gate.packed, l->mlp_gate.scale, l->mlp_gate.offset,
             ff_g, l->mlp_up.packed, l->mlp_up.scale, l->mlp_up.offset),
           8, P(H, FF, rows), 3, FF / 32u, up_div(rows, direct ? 32u : 64u),
           1u, direct ? 64u : 128u);
    }
    emit_linear(&b, ff_g, l->mlp_down, norm_h, FF, H, rows);

    uint32_t more = i + 1u < c->layers;
    uint32_t next = more ? g->layers[i + 1u].input_norm : g->dummy;
    emit(&b, "mg15_residual_norm", B(x, norm_h, l->post_ff_norm, next), 4,
         P(H, eps_post, eps_pre, more), 4, 1u, rows, 1u, 256u);

    if (g->tap) {
      emit(&b, "mg15_copy_row", B(x, g->tap), 2,
           P(H, (rows - 1u) * H, i * H), 3, up_div(H, 256u), 1u, 1u, 256u);
    }
  }

  // The assistant was not trained for 8-bit inputs, and its widest one has no
  // room in codes.
  b.codes = 0;
  if (bulk && !b.failed) {
    emit(&b, "mg15_copy_row", B(x, g->bulk_x), 2, P(H * rows, 0u, 0u), 3,
         up_div(H * rows, 256u), 1u, 1u, 256u);
  } else if (want_logits && !b.failed) {
    uint32_t output = b.verify ? rows : 1u;
    emit(&b, "mg15_copy_row", B(x, norm_h), 2, P(H * output, (rows - output) * H, 0u),
         3, up_div(H * output, 256u), 1u, 1u, 256u);
    // Final norm is scaled, without the intermediate norms' offset.
    emit(&b, "mg15_norm_rope", B(norm_h, g->final_norm, x), 3,
         P(H, 1u, eps_pre, 0u, 0u, 0u, 0u), 7, 1u, output, 1u, 256u);
    emit_linear(&b, x, g->head, g->logits, H, V, output);
    emit(&b, "mg15_softcap", B(g->logits), 1, P(V * output, out_mult, softcap), 3,
         up_div(V * output, 256u), 1u, 1u, 256u);
    emit(&b, "mg15_argmax", B(g->logits, g->token), 2, P(V), 1,
         1u, output, 1u, 256u);
  }
  if (g->draft && !b.failed)
    draft_append(&b, pos0, input_rows);

  if (b.failed)
    return -1;
  if (out_count)
    *out_count = b.count;
  return 0;
}

int mg15_head_graph_build(mg15_graph *g, uint32_t offset, uint32_t count,
                          qd_op *ops, uint32_t max_ops, uint32_t *out_count) {
  g->error[0] = 0;
  if (mg15_ops_register()) {
    snprintf(g->error, sizeof g->error, "cannot register Muse Glimmer signatures");
    return -1;
  }
  builder b = {.g = g, .ops = ops, .max = max_ops};
  if (!g->bulk_x || !count || count > MGDF_MAX_VERIFY ||
      offset + count > MG15_BULK_MAX)
    return fail(&b, "invalid bulk head range");
  const mg15_config *c = &g->cfg;
  uint32_t H = c->hidden, V = c->vocab;
  uint32_t eps_pre = f32_bits(c->rms_norm_eps);
  uint32_t out_mult = f32_bits(c->output_multiplier);
  uint32_t softcap = f32_bits(c->final_logit_softcapping);

  qd_scratch_reset(&g->scratch);
  uint32_t norm_h = alloc_buf(g, (uint64_t)count * H * 2u);
  uint32_t x = alloc_buf(g, (uint64_t)count * H * 2u);
  b.verify = count > 1u;
  if (b.verify && !g->head.format.bits && count < MGDF_TILE)
    b.sums = alloc_buf(g, (uint64_t)count * (H / 16u) * 4u);
  if (g->error[0])
    return -1;

  emit(&b, "mg15_copy_row", B(g->bulk_x, norm_h), 2,
       P(H * count, offset * H, 0u), 3, up_div(H * count, 256u), 1u, 1u, 256u);
  emit(&b, "mg15_norm_rope", B(norm_h, g->final_norm, x), 3,
       P(H, 1u, eps_pre, 0u, 0u, 0u, 0u), 7, 1u, count, 1u, 256u);
  emit_linear(&b, x, g->head, g->logits, H, V, count);
  emit(&b, "mg15_softcap", B(g->logits), 1, P(V * count, out_mult, softcap), 3,
       up_div(V * count, 256u), 1u, 1u, 256u);
  emit(&b, "mg15_argmax", B(g->logits, g->token), 2, P(V), 1,
       1u, count, 1u, 256u);
  if (b.failed)
    return -1;
  if (out_count)
    *out_count = b.count;
  return 0;
}

int mg15_graph_prime(mg15_graph *g, uint32_t chunk, qd_op *ops,
                     uint32_t max_ops) {
  uint32_t rows = chunk < g->capacity ? chunk : g->capacity;
  uint32_t count = 0;
  // Prime wider copy blocks in their real BF16 mode. Treating them as
  // prompt rows would charge INT8 tiles even for a four-row prompt.
  uint32_t bulk = g->capacity < MG15_BULK_MAX ? g->capacity : MG15_BULK_MAX;
  if (g->bulk_x && bulk > rows && bulk >= MG15_BULK_MIN &&
      mg15_graph_build(g, 0u, bulk, MG15_BULK, ops, max_ops, &count))
    return -1;
  if (mg15_graph_build(g, 0u, rows, 1, ops, max_ops, &count))
    return -1;
  if (g->draft || g->can_verify) {
    uint32_t width = g->capacity < MGDF_MAX_VERIFY ? g->capacity : MGDF_MAX_VERIFY;
    if (width >= 2u &&
        mg15_graph_build(g, g->capacity - width, width, MG15_VERIFY, ops, max_ops, &count))
      return -1;
    if (g->draft && mgdf_graph(g, 0, MGDF_MAX_VERIFY - 1u, ops, max_ops, &count))
      return -1;
  }
  if (g->bulk_x) {
    uint32_t head_w = g->capacity < MGDF_MAX_VERIFY ? g->capacity : MGDF_MAX_VERIFY;
    if (mg15_head_graph_build(g, 0u, head_w, ops, max_ops, &count))
      return -1;
  }
  // The attention partial and the per-row activations are simultaneously
  // live for short batches. They also need the unfused up projection. Build
  // each short shape at maximum context so the planner sees the same peak as
  // the engine, including dimensions where a partial can reuse an activation.
  for (uint32_t m = rows < 16u ? rows : 15u; m > 0; --m)
    if (mg15_graph_build(g, g->capacity - m, m, 1, ops, max_ops, &count))
      return -1;
  return 0;
}
