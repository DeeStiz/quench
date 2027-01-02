// Gemma 4 decode steps; see gemma4_step.h.
#include "gemma4_step.h"
#include "gemma4_ops.h"

#include <math.h>
#include <string.h>

#define BIT(n) (1u << (n))

// As declared in src/gemma4_step.metal (tests/gemma4_step_test.py).
#define FORMAT_ONE(NAME, W, COUNT, WRITES)                                                         \
  {"gemma_step_" NAME "_" W, COUNT, WRITES, 0}, {"gemma_step_" NAME "_" W "_rows", COUNT, WRITES, 0}
#define FORMATS(NAME, COUNT, WRITES)                                                               \
  FORMAT_ONE(NAME, "q3", COUNT, WRITES), QD_STEP_Q4_SIGNATURES("gemma_step_" NAME, COUNT, WRITES), \
      FORMAT_ONE(NAME, "q5", COUNT, WRITES), FORMAT_ONE(NAME, "q6", COUNT, WRITES),                \
      FORMAT_ONE(NAME, "q8", COUNT, WRITES)
static const qd_signature signatures[] = {
    FORMATS("out", 6, BIT(4) | BIT(5)),
    FORMATS("geglu", 9, BIT(8)),
    {"gemma_step_join", 8, BIT(5) | BIT(6) | BIT(7), 0},
    {"gemma_step_moe_prep", 6, BIT(4) | BIT(5), 0},
    {"gemma_step_join_moe", 11, BIT(8) | BIT(9) | BIT(10), 0},
    {"gemma_step_heads", 8, BIT(5) | BIT(6) | BIT(7), 0},
    {"gemma_step_query", 3, BIT(2), 0},
};
#undef FORMATS
#undef FORMAT_ONE

int gemma4_step_register(void) {
  return qd_step_register() || gemma4_ops_register() ||
         qd_register_signatures(signatures, sizeof signatures / sizeof *signatures);
}

const qd_signature *gemma4_step_signatures(uint32_t *count) {
  *count = sizeof signatures / sizeof *signatures;
  return signatures;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, k, bufs, params, gx, gy, gz, w)                                                    \
  qd_emit((g), (k), bufs, (uint32_t)(sizeof(bufs) / sizeof(uint32_t)), params,                    \
          (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy), (gz), (w))
#define PICK(NAME, w, verify, rows)                                                                \
  ((w).bits == 3   ? ((verify) ? "gemma_step_" NAME "_q3_rows" : "gemma_step_" NAME "_q3")         \
   : (w).bits == 4 ? QD_STEP_Q4_KERNEL("gemma_step_" NAME, verify, rows)                           \
   : (w).bits == 5 ? ((verify) ? "gemma_step_" NAME "_q5_rows" : "gemma_step_" NAME "_q5")         \
   : (w).bits == 6 ? ((verify) ? "gemma_step_" NAME "_q6_rows" : "gemma_step_" NAME "_q6")         \
                   : ((verify) ? "gemma_step_" NAME "_q8_rows" : "gemma_step_" NAME "_q8"))

static uint32_t up_div(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

const char *gemma4_local_kernel(const gemma4_config *c, const char *name) {
  static const char *const names[][2] = {
      {"gemma_attention", "gemma_attention_w512"},
      {"gemma_local_gqa_parts", "gemma_local_gqa_parts_w512"},
      {"gemma_local_prefill", "gemma_local_prefill_w512"},
  };
  for (size_t i = 0; c->window == 512u && i < sizeof names / sizeof *names; ++i)
    if (!strcmp(name, names[i][0]))
      return names[i][1];
  return name;
}

void gemma4_layer_inputs(qd_graph *g, const gemma4_config *c, const gemma4_roles *r,
                         const gemma4_input_buffers *in, uint32_t spare, uint32_t rows) {
  uint32_t P = c->layers * c->layer_inputs;
  qd_matrix_embed(g, in->rows, in->table, spare, P, rows);
  EMIT(g, "gemma_layer_inputs", B(in->inputs, spare, r->input_norm),
       B(c->layers, qd_f32_bits(1.0f / sqrtf((float)c->hidden)), qd_f32_bits(c->rms_eps)),
       c->layers, rows, 1, 256);
}

void gemma4_input_glu(qd_graph *g, const gemma4_config *c, uint32_t act, uint32_t inputs,
                      uint32_t layer, uint32_t rows) {
  EMIT(g, "gemma_input_glu", B(act, inputs), B(c->layers, layer), rows, 1, 1, 256);
}

// Weight columns per SIMD group (GEMMA_FORMAT in src/gemma4_step.metal).
static uint32_t columns(int verify) { return verify ? 4u : 2u; }

void gemma4_step_out(qd_graph *g, uint32_t in, qd_matrix w, uint32_t y, uint32_t squares,
                     uint32_t K, uint32_t H, uint32_t rows, int verify) {
  EMIT(g, PICK("out", w, verify, rows), B(in, w.weight, w.scales, w.biases, y, squares),
       B(K, H, rows, w.group), H / QD_STEP_SPAN, 1, 1, 32u * QD_STEP_SPAN / columns(verify));
}

void gemma4_step_join(qd_graph *g, qd_step *s, uint32_t update, uint32_t squares,
                      uint32_t post, uint32_t scale, uint32_t next) {
  s->norm = next;
  s->has_norm = 1;
  EMIT(g, "gemma_step_join",
       B(update, squares, post, scale ? scale : post, next, s->x, s->scaled, s->squares),
       B(s->H, qd_f32_bits(s->eps), scale != 0), s->H / 32u, s->rows, 1, 32);
}

void gemma4_step_geglu(qd_graph *g, const qd_step *s, qd_matrix gate, qd_matrix up, uint32_t y,
                       uint32_t N) {
  EMIT(g, PICK("geglu", gate, s->verify, s->rows),
       B(s->scaled, s->squares, gate.weight, gate.scales, gate.biases, up.weight, up.scales,
         up.biases, y),
       B(s->H, N, s->rows, gate.group, qd_f32_bits(s->eps)), up_div(N, 2u * columns(s->verify)), 1,
       1, 128);
}

void gemma4_step_heads(qd_graph *g, uint32_t q, uint32_t k, uint32_t v, uint32_t q_norm,
                       uint32_t k_norm, uint32_t query, uint32_t k_cache, uint32_t v_cache,
                       uint32_t heads, uint32_t kv_heads, int full, uint32_t pos, uint32_t slots,
                       uint32_t rows, float eps) {
  // Full heads turn a quarter of their channels, sliding heads all of them.
  uint32_t D = full ? 512u : 256u, pairs = full ? 64u : 128u;
  float theta = (float)log2(full ? 1e6 : 1e4);
  if (!k) {
    EMIT(g, "gemma_step_query", B(q, q_norm, query),
         B(heads, D, pos, pairs, qd_f32_bits(theta), qd_f32_bits(eps)), heads, rows, 1, D / 2u);
    return;
  }
  EMIT(g, "gemma_step_heads", B(q, k, v, q_norm, k_norm, query, k_cache, v_cache),
       B(heads, kv_heads, D, pos, slots, pairs, qd_f32_bits(theta), qd_f32_bits(eps)),
       heads + 2u * kv_heads, rows, 1, D / 2u);
}

void gemma4_step_attention_for(qd_graph *g, uint32_t query, uint32_t k_cache, uint32_t v_cache,
                               uint32_t parts, uint32_t out, uint32_t heads, uint32_t kv_heads,
                               int full, uint32_t window, uint32_t pos, uint32_t slots,
                               uint32_t rows, uint32_t gpu_cores) {
  // src/gemma4.c gives a block's rows fewer runs than a single row, and short
  // contexts another kernel. Here both are fixed, which makes the rows equal.
  uint32_t width = heads / kv_heads * 32u;
  if (full) {
    uint32_t n = gemma4_step_global_parts(gpu_cores);
    EMIT(g, "gemma_global_gqa_parts", B(query, k_cache, v_cache, parts),
         B(pos, n, heads, kv_heads), kv_heads, n, rows, width);
    EMIT(g, "gemma_global_merge", B(parts, out), B(n, heads), heads, rows, 1, 256);
  } else {
    uint32_t n = gemma4_step_local_parts(gpu_cores);
    EMIT(g, window == 512u ? "gemma_local_gqa_parts_w512" : "gemma_local_gqa_parts",
         B(query, k_cache, v_cache, parts), B(pos, n, slots, heads, kv_heads), kv_heads, n, rows,
         width);
    EMIT(g, "gemma_local_merge", B(parts, out), B(n, heads), heads, rows, 1, 128);
  }
}

void gemma4_step_attention(qd_graph *g, uint32_t query, uint32_t k_cache, uint32_t v_cache,
                           uint32_t parts, uint32_t out, uint32_t heads, uint32_t kv_heads,
                           int full, uint32_t window, uint32_t pos, uint32_t slots,
                           uint32_t rows) {
  gemma4_step_attention_for(g, query, k_cache, v_cache, parts, out, heads, kv_heads, full, window,
                            pos, slots, rows, 0);
}

uint64_t gemma4_step_part_bytes_for(const gemma4_config *c, uint32_t rows, uint32_t gpu_cores) {
  return (uint64_t)rows * c->heads * gemma4_step_global_parts(gpu_cores) * GEMMA4_STEP_RECORD * 4u;
}

uint64_t gemma4_step_part_bytes(const gemma4_config *c, uint32_t rows) {
  return gemma4_step_part_bytes_for(c, rows, 0);
}

int gemma4_step_shapes(const gemma4_config *c) {
  if (c->enable_moe && (c->layer_inputs || c->hidden > 4096u || c->moe_ff % 16u))
    return 0;
  return c->head_dim == 256 && c->global_head_dim == 512 && c->kv_heads &&
         c->global_kv_heads && c->hidden % 64 == 0 && c->ff % 16 == 0 && c->layer_inputs % 256 == 0;
}

static int packed(qd_matrix w) {
  return (w.bits == 3 || w.bits == 4 || w.bits == 5 || w.bits == 6 || w.bits == 8) &&
         (w.group == 32 || w.group == 64 || w.group == 128);
}

int gemma4_step_formats(const gemma4_config *c, const gemma4_roles *r) {
  if (!gemma4_step_shapes(c) || !packed(r->table) ||
      (c->layer_inputs && !packed(r->input_proj)))
    return 0;
  for (uint32_t i = 0; i < c->layers; ++i) {
    const gemma4_layer *l = &r->layers[i];
    if (gemma4_owns_kv(c, i) &&
        (!packed(l->k) || (gemma4_has_values(c, i) && !packed(l->v))))
      return 0;
    if (c->layer_inputs && (!packed(l->input_gate) || !packed(l->input_proj)))
      return 0;
    if (!packed(l->q) ||
        !packed(l->o) || !packed(l->gate) || !packed(l->down) || l->gate.bits != l->up.bits ||
        l->gate.group != l->up.group)
      return 0;
    if (c->enable_moe &&
        (!packed(l->moe.gate) || !packed(l->moe.up) || !packed(l->moe.down) ||
         (l->moe.router_proj.bits && !packed(l->moe.router_proj))))
      return 0;
  }
  return 1;
}

void gemma4_step_build(qd_graph *g, const gemma4_config *c, const gemma4_roles *r,
                       const gemma4_step_buffers *b, uint32_t pos, uint32_t rows, int verify) {
  uint32_t H = c->hidden, V = c->vocab, heads = c->heads;
  qd_step s = {.x = b->x, .scaled = b->scaled, .squares = b->squares, .H = H, .rows = rows,
               .eps = c->rms_eps, .verify = verify};
  qd_matrix_embed(g, b->ids, r->table, b->x, H, rows);
  EMIT(g, "gemma_embed_scale", B(b->x, b->ids), B(rows * H, H, qd_f32_bits(c->embed_scale)),
       up_div(rows * H, 256), 1, 1, 256);
  if (c->layer_inputs) {
    gemma4_step_out(g, b->x, r->input_proj, b->in.inputs, b->update_squares, H,
                    c->layers * c->layer_inputs, rows, verify);
    gemma4_layer_inputs(g, c, r, &b->in, b->act, rows);
  }
  qd_step_norm(g, &s, r->layers[0].input);
  for (uint32_t i = 0; i < c->layers; ++i) {
    const gemma4_layer *l = &r->layers[i];
    int full = c->layer_is_full[i], owner = gemma4_owns_kv(c, i);
    int values = gemma4_has_values(c, i);
    uint32_t P = c->layer_inputs, FF = gemma4_ff(c, i);
    uint32_t next = i + 1u < c->layers ? r->layers[i + 1u].input : r->norm;
    uint32_t D = full ? c->global_head_dim : c->head_dim;
    uint32_t kv = full ? c->global_kv_heads : c->kv_heads;
    qd_step_project(g, &s, l->q, b->q, heads * D);
    if (owner)
      qd_step_project(g, &s, l->k, b->k, kv * D);
    if (owner && values)
      qd_step_project(g, &s, l->v, b->v, kv * D);
    gemma4_step_heads(g, b->q, owner ? b->k : 0, values ? b->v : b->k, l->qn, l->kn, b->query, l->kc, l->vc,
                      heads, kv, full, pos, l->slots, rows, c->rms_eps);
    gemma4_step_attention_for(g, b->query, l->kc, l->vc, b->parts, b->context, heads, kv, full,
                              c->window, pos, l->slots, rows, b->gpu_cores);
    gemma4_step_out(g, b->context, l->o, b->update, b->update_squares, heads * D, H, rows, verify);
    gemma4_step_join(g, &s, b->update, b->update_squares, l->post, 0, l->pre_ff);
    gemma4_step_geglu(g, &s, l->gate, l->up, b->act, FF);
    gemma4_step_out(g, b->act, l->down, b->update, b->update_squares, FF, H, rows, verify);
    if (c->enable_moe && b->moe) {
      const gemma4_moe_layer *ml = &l->moe;
      const gemma4_moe_scratch *ms = b->moe;
      float inv_sqrt_h = qd_bf16_round(1.0f / sqrtf((float)H));
      EMIT(g, "gemma_step_moe_prep",
           B(s.x, s.squares, ml->router_scale, ml->pre_ff2, ms->r_in, ms->h2_in),
           B(H, qd_f32_bits(inv_sqrt_h), qd_f32_bits(s.eps)), H / 32u, rows, 1, 32);
      gemma4_route(g, ms->r_in, ml->router_proj, ms->r_logits, H, c->num_experts, rows);
      EMIT(g, "gemma4_moe_route", B(ms->r_logits, ml->per_expert_scale, ms->ids, ms->wts),
           B(c->num_experts, c->top_k), 1, rows, 1, 256);
      gemma4_expert_rows(g, ml, ms->h2_in, ms->ids, ms->wts, ms->mid_small, ms->h2_out, H,
                         c->moe_ff, c->top_k, rows);
      s.norm = next;
      EMIT(g, "gemma_step_join_moe",
           B(b->update, b->update_squares, ms->h2_out, ml->post_ff1, ml->post_ff2, l->post_ff,
             l->scalar, next, s.x, s.scaled, s.squares),
           B(H, qd_f32_bits(s.eps)), 1, rows, 1, 256);
      continue;
    }
    // With per-layer inputs, theirs is the last block of a layer. It reads the
    // residual itself, so the norm after the feed-forward goes unused.
    gemma4_step_join(g, &s, b->update, b->update_squares, l->post_ff, P ? 0 : l->scalar, next);
    if (!P)
      continue;
    gemma4_step_out(g, b->x, l->input_gate, b->act, b->update_squares, H, P, rows, verify);
    gemma4_input_glu(g, c, b->act, b->in.inputs, i, rows);
    gemma4_step_out(g, b->act, l->input_proj, b->update, b->update_squares, P, H, rows, verify);
    gemma4_step_join(g, &s, b->update, b->update_squares, l->post_input, l->scalar, next);
  }
  qd_step_head(g, &s, r->table, b->logits, V, 0);
  EMIT(g, "gemma_softcap", B(b->logits), B(rows * V), up_div(rows * V, 256), 1, 1, 256);
  if (verify)
    EMIT(g, "gemma_pick", B(b->logits, b->token), B(V), rows, 1, 1, 256);
  else
    qd_op_argmax(g, b->logits, 0, b->pairs, b->token, b->ids, V, 1, 258882, 258883);
}
