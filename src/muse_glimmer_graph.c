// Muse Glimmer 1.5 forward graph builder. See muse_glimmer_graph.h.
#include "muse_glimmer_graph.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define BIT(n) ((uint16_t)(1u << (n)))

static const qd_signature k_mg15_sigs[] = {
    {"mg15_q4_embed", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_q4_matvec", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_q4_matvec_m1", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_q4_swiglu", 8, BIT(4), BIT(1) | BIT(2) | BIT(3) | BIT(5) | BIT(6) | BIT(7)},
    {"mg15_q4_staged", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mg15_norm_rope", 3, BIT(2), BIT(1)},
    {"mg15_kv_append", 4, BIT(2) | BIT(3), 0},
    {"mg15_local_gqa_parts", 4, BIT(3), 0},
    {"mg15_global_gqa_parts", 4, BIT(3), 0},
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

static const char *const k_mg15_kernels[] = {
    "mg15_q4_embed",        "mg15_q4_matvec",        "mg15_q4_matvec_m1",
    "mg15_q4_staged",       "mg15_norm_rope",        "mg15_kv_append",
    "mg15_local_gqa_parts", "mg15_global_gqa_parts", "mg15_attn_merge",
    "mg15_prefill_local",   "mg15_prefill_global",   "mg15_attn_gate",
    "mg15_swiglu",          "mg15_residual_add",     "mg15_copy_row",
    "mg15_softcap",         "mg15_argmax",           "mg15_q4_swiglu",
};

int mg15_ops_register(void) {
  return qd_register_signatures(
      k_mg15_sigs, (uint32_t)(sizeof k_mg15_sigs / sizeof *k_mg15_sigs));
}

const char *const *mg15_ops_kernels(uint32_t *count) {
  if (count)
    *count = (uint32_t)(sizeof k_mg15_kernels / sizeof *k_mg15_kernels);
  return k_mg15_kernels;
}

static inline uint32_t f32_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

static uint32_t up_div(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

uint32_t mg15_decode_parts(uint32_t span, uint32_t rows, int is_sliding,
                           uint32_t window) {
  if (!rows)
    return 1u;
  uint32_t visible = is_sliding && span > window ? window : span;
  if (visible < 128u)
    return 1u;
  uint32_t cap = is_sliding ? 16u : 64u;
  uint32_t budget = (is_sliding ? 32u : 64u) / rows;
  if (!budget)
    budget = 1u;
  if (budget > cap)
    budget = cap;
  uint32_t by_len = up_div(visible, 64u);
  if (by_len < budget)
    budget = by_len;
  return budget ? budget : 1u;
}

typedef struct {
  mg15_graph *g;
  qd_op *ops;
  uint32_t count, max;
  int failed;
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

static void emit_linear(builder *b, uint32_t x, mg15_q4 w, uint32_t y,
                        uint32_t k, uint32_t n, uint32_t m) {
  if (m == 1u) {
    emit(b, "mg15_q4_matvec_m1", B(x, w.packed, w.scale, w.offset, y), 5,
         P(k, n, 1u), 3, up_div(n, 8u), 1u, 1u, 256u);
  } else if (m < 16u) {
    emit(b, "mg15_q4_matvec", B(x, w.packed, w.scale, w.offset, y), 5,
         P(k, n, m), 3, up_div(n, 4u), 1u, 1u, 128u);
  } else {
    emit(b, "mg15_q4_staged", B(x, w.packed, w.scale, w.offset, y), 5,
         P(k, n, m), 3, n / 64u, up_div(m, 64u), 1u, 128u);
  }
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
  if (pos0 + rows > g->capacity)
    return fail(&b, "position %u+%u exceeds capacity %u", pos0, rows, g->capacity);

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
  uint32_t ff_u = rows < 16u ? alloc_buf(g, (uint64_t)rows * FF * 2u) : 0;
  if (g->error[0])
    return -1;

  uint32_t partial = 0;
  if (rows < 16u) {
    uint32_t max_parts = mg15_decode_parts(pos0 + rows, rows, 0, c->sliding_window);
    uint32_t loc_parts = mg15_decode_parts(pos0 + rows, rows, 1, c->sliding_window);
    if (loc_parts > max_parts)
      max_parts = loc_parts;
    partial = alloc_buf(g, (uint64_t)rows * heads * max_parts * (D + 2u) * 4u);
    if (g->error[0])
      return -1;
  }

  // Embedding lookup + weightless RMSNorm (MuseGlimmerTextNormedEmbedding).
  emit(&b, "mg15_q4_embed",
       B(g->io_ids, g->embed.packed, g->embed.scale, g->embed.offset, x), 5,
       P(H, rows, eps_pre), 3, 1u, rows, 1u, 256u);

  for (uint32_t i = 0; i < c->layers && !b.failed; ++i) {
    const mg15_layer_handles *l = &g->layers[i];
    int sliding = c->is_sliding[i] != 0;
    uint32_t theta_bits = sliding ? f32_bits(c->rope_theta[i]) : 0u;
    uint32_t q_flags = MG15_NORM_NO_WEIGHT | MG15_NORM_QK_SCALE |
                       (sliding ? MG15_NORM_ROPE : 0u);
    uint32_t k_flags = MG15_NORM_NO_WEIGHT | (sliding ? MG15_NORM_ROPE : 0u);

    // Pre-attention centered RMSNorm (eps = rms_norm_eps)
    emit(&b, "mg15_norm_rope", B(x, l->input_norm, norm_h), 3,
         P(H, 1u, eps_pre, MG15_NORM_OFFSET, 0u, 0u, pos0), 7, 1u, rows, 1u,
         256u);

    emit_linear(&b, norm_h, l->q, q, H, Q, rows);
    emit_linear(&b, norm_h, l->k, k, H, KV, rows);
    emit_linear(&b, norm_h, l->v, v, H, KV, rows);
    emit_linear(&b, norm_h, l->gate, gate_a, H, Q, rows);

    // QK norm (weightless, eps = rms_norm_eps), q * qk_scale, RoPE on sliding.
    emit(&b, "mg15_norm_rope", B(q, g->dummy, qr), 3,
         P(D, heads, eps_pre, q_flags, qk_scale, theta_bits, pos0), 7, heads,
         rows, 1u, 128u);
    emit(&b, "mg15_norm_rope", B(k, g->dummy, kr), 3,
         P(D, kvh, eps_pre, k_flags, 0u, theta_bits, pos0), 7, kvh, rows, 1u,
         128u);

    emit(&b, "mg15_kv_append", B(kr, v, l->kc, l->vc), 4,
         P(KV, rows, pos0, l->slots), 4, up_div(rows * KV, 256u), 1u, 1u, 256u);

    if (rows < 16u) {
      uint32_t parts =
          mg15_decode_parts(pos0 + rows, rows, sliding, c->sliding_window);
      uint32_t group = heads / kvh;
      if (sliding) {
        emit(&b, "mg15_local_gqa_parts", B(qr, l->kc, l->vc, partial), 4,
             P(pos0, parts, l->slots, heads, kvh, c->sliding_window), 6, kvh,
             parts, rows, group * 32u);
      } else {
        emit(&b, "mg15_global_gqa_parts", B(qr, l->kc, l->vc, partial), 4,
             P(pos0, parts, heads, kvh), 4, kvh, parts, rows, group * 32u);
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
           P(pos0, rows, l->slots, heads, kvh, c->sliding_window),
           sliding ? 6u : 5u, heads / pack, up_div(rows, 16u), 1u, pack * 32u);
    }

    // Output gate: ctx = ctx * sigmoid(gate_a) (writes back to qr).
    emit(&b, "mg15_attn_gate", B(ctx, gate_a, qr), 3, P(rows * Q), 1,
         up_div(rows * Q, 256u), 1u, 1u, 256u);

    // Output projection + post-attention centered RMSNorm (post_norm_eps).
    emit_linear(&b, qr, l->o, norm_h, Q, H, rows);
    emit(&b, "mg15_norm_rope", B(norm_h, l->post_attn_norm, norm_h), 3,
         P(H, 1u, eps_post, MG15_NORM_OFFSET, 0u, 0u, pos0), 7, 1u, rows, 1u,
         256u);
    emit(&b, "mg15_residual_add", B(x, norm_h), 2, P(rows * H), 1,
         up_div(rows * H, 256u), 1u, 1u, 256u);

    // Pre-feedforward centered RMSNorm (eps = rms_norm_eps).
    emit(&b, "mg15_norm_rope", B(x, l->pre_ff_norm, norm_h), 3,
         P(H, 1u, eps_pre, MG15_NORM_OFFSET, 0u, 0u, pos0), 7, 1u, rows, 1u,
         256u);

    if (rows < 16u) {
      emit_linear(&b, norm_h, l->mlp_gate, ff_g, H, FF, rows);
      emit_linear(&b, norm_h, l->mlp_up, ff_u, H, FF, rows);
      emit(&b, "mg15_swiglu", B(ff_g, ff_u, ff_g), 3, P(rows * FF), 1,
           up_div(rows * FF, 256u), 1u, 1u, 256u);
    } else {
      emit(&b, "mg15_q4_swiglu",
           B(norm_h, l->mlp_gate.packed, l->mlp_gate.scale, l->mlp_gate.offset,
             ff_g, l->mlp_up.packed, l->mlp_up.scale, l->mlp_up.offset),
           8, P(H, FF, rows), 3, FF / 32u, up_div(rows, 64u), 1u, 128u);
    }
    emit_linear(&b, ff_g, l->mlp_down, norm_h, FF, H, rows);

    // Post-feedforward centered RMSNorm (post_norm_eps).
    emit(&b, "mg15_norm_rope", B(norm_h, l->post_ff_norm, norm_h), 3,
         P(H, 1u, eps_post, MG15_NORM_OFFSET, 0u, 0u, pos0), 7, 1u, rows, 1u,
         256u);
    emit(&b, "mg15_residual_add", B(x, norm_h), 2, P(rows * H), 1,
         up_div(rows * H, 256u), 1u, 1u, 256u);

    if (g->tap) {
      emit(&b, "mg15_copy_row", B(x, g->tap), 2,
           P(H, (rows - 1u) * H, i * H), 3, up_div(H, 256u), 1u, 1u, 256u);
    }
  }

  if (want_logits && !b.failed) {
    emit(&b, "mg15_copy_row", B(x, norm_h), 2, P(H, (rows - 1u) * H, 0u), 3,
         up_div(H, 256u), 1u, 1u, 256u);
    // Final norm is SCALED (NOT centered): flags = 0.
    emit(&b, "mg15_norm_rope", B(norm_h, g->final_norm, x), 3,
         P(H, 1u, eps_pre, 0u, 0u, 0u, 0u), 7, 1u, 1u, 1u, 256u);
    emit_linear(&b, x, g->head, g->logits, H, V, 1u);
    emit(&b, "mg15_softcap", B(g->logits), 1, P(V, out_mult, softcap), 3,
         up_div(V, 256u), 1u, 1u, 256u);
    emit(&b, "mg15_argmax", B(g->logits, g->token), 2, P(V), 1, 1u, 1u, 1u,
         256u);
  }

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
  if (mg15_graph_build(g, 0u, rows, 1, ops, max_ops, &count))
    return -1;
  // The attention partial and the per-row activations are simultaneously
  // live for short batches. They also need the unfused up projection. Build
  // each short shape at maximum context so the planner sees the same peak as
  // the engine, including dimensions where a partial can reuse an activation.
  for (uint32_t m = rows < 16u ? rows : 15u; m > 0; --m)
    if (mg15_graph_build(g, g->capacity - m, m, 1, ops, max_ops, &count))
      return -1;
  return 0;
}
