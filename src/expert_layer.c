// Mixture-of-experts ops; see expert_layer.h.
#include "expert_layer.h"
#include "checkpoint.h"
#include "ggml_types.h"

#include <stdio.h>

#define BIT(n) ((uint16_t)(1u << (n)))
#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, name, bufs, params, gx, gy, gz, width)                                             \
  qd_emit(g, name, bufs, sizeof(bufs) / sizeof(uint32_t), params,                                 \
          sizeof(params) / sizeof(uint32_t), gx, gy, gz, width)

static const qd_signature k_signatures[] = {
    {"expert_route_softmax", 3, BIT(1) | BIT(2), 0},
    {"expert_route", 4, BIT(2) | BIT(3), 0},
    {"expert_glu_q4", 10, BIT(9), 0},
    {"expert_glu_q5", 10, BIT(9), 0},
    {"expert_glu_q6", 10, BIT(9), 0},
    {"expert_glu_q8", 10, BIT(9), 0},
    {"expert_down_q4", 7, BIT(6), 0},
    {"expert_down_q5", 7, BIT(6), 0},
    {"expert_down_q6", 7, BIT(6), 0},
    {"expert_down_q8", 7, BIT(6), 0},
    {"expert_glu_mxfp4", 10, BIT(9), 0},
    {"expert_down_mxfp4", 7, BIT(6), 0},
    {"expert_glu_mxfp4_mm", 11, BIT(4), 0},
    {"expert_down_mxfp4_mm", 7, BIT(4), 0},
#define X(TYPE, NAME)                                                                              \
  {"expert_glu_" #NAME, 10, BIT(9), 0}, {"expert_down_" #NAME, 7, BIT(6), 0},                      \
      {"ggml_expert_glu_" #NAME, 7, BIT(6), BIT(2) | BIT(3)},                                      \
      {"ggml_expert_down_" #NAME, 5, BIT(4), BIT(1)},
    QD_GGML_TYPES(X)
#undef X
    {"expert_combine", 4, BIT(3), 0},
};

int qd_expert_register(void) {
  return qd_ops_register() || qd_step_register() ||
         qd_register_signatures(k_signatures, sizeof k_signatures / sizeof *k_signatures);
}

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

static uint32_t take(qd_scratch_pool *pool, uint64_t bytes, int *failed, char *error,
                     size_t size) {
  uint32_t h = *failed ? 0 : qd_scratch_alloc(pool, bytes, error, size);
  *failed |= !h;
  return h;
}
#define TAKE(bytes) take(pool, bytes, &failed, error, size)

int qd_expert_take_step(qd_expert_work *w, const qd_expert_shape *e, qd_scratch_pool *pool,
                        uint32_t rows, char *error, size_t size) {
  int failed = 0;
  uint64_t slots = (uint64_t)rows * e->top_k;
  *w = (qd_expert_work){0};
  w->scores = TAKE((uint64_t)rows * e->experts * 2u);
  w->ids = TAKE(slots * 4u);
  w->weights = TAKE(slots * 4u);
  w->mid = TAKE(slots * e->inter * 2u);
  return failed ? -1 : 0;
}

int qd_expert_take_chunk(qd_expert_work *w, const qd_expert_shape *e, qd_scratch_pool *pool,
                         uint32_t rows, char *error, size_t size) {
  int failed = 0;
  uint32_t slots = rows * e->top_k;
  uint64_t packed = qd_expert_rows(slots, e->experts);
  *w = (qd_expert_work){0};
  w->scores = TAKE((uint64_t)rows * e->experts * 2u);
  w->ids = TAKE(slots * 4ull);
  w->weights = TAKE(slots * 4ull);
  if (e->exl3) {
    // Gate and up share a token row, while each expert has its own factors.
    // Prompt chunks (16+ rows) group slots by expert onto 64x64 NAX tiles.
    uint64_t count = packed * (e->hidden > e->inter ? e->hidden : e->inter);
    w->rot = TAKE(count * 4u);
    w->dots = TAKE(count * 4u);
    w->mid = TAKE(packed * e->inter * 2u);
    w->pos = TAKE(slots * 4ull);
    w->owner = TAKE(packed / 16u * 4u);
    w->runs = TAKE((1u + qd_expert_runs(slots, e->experts)) * 4ull);
    w->source = TAKE(packed * 4u);
    w->packed = TAKE(count * 2u);
    w->out = TAKE((uint64_t)rows * e->hidden * 2u);
    return failed ? -1 : 0;
  }
  w->mid = TAKE(packed * e->inter * 2u);
  w->pos = TAKE(slots * 4ull);
  w->owner = TAKE(packed / 16u * 4u);
  w->runs = TAKE((1u + qd_expert_runs(slots, e->experts)) * 4ull);
  w->source = TAKE(packed * 4u);
  w->packed = TAKE(packed * e->hidden * 2u);
  w->out = TAKE((uint64_t)rows * e->hidden * 2u);
  return failed ? -1 : 0;
}

void qd_expert_plan(qd_graph *g, uint32_t ids, uint32_t pos, uint32_t owner, uint32_t runs,
                    uint32_t source, uint32_t slots, uint32_t experts, uint32_t top_k) {
  EMIT(g, "expert_plan", B(ids, pos, owner, runs, source), B(slots, experts, top_k), 1, 1, 1,
       256);
}

void qd_expert_combine(qd_graph *g, uint32_t packed, uint32_t pos, uint32_t weights, uint32_t out,
                       uint32_t hidden, uint32_t top_k, uint32_t rows) {
  EMIT(g, "expert_combine", B(packed, pos, weights, out), B(hidden, top_k, rows),
       up(rows * hidden, 256), 1, 1, 256);
}

void qd_expert_packed_rows(qd_graph *g, qd_matrix gate, qd_matrix up_, qd_matrix down,
                           const qd_expert_scales *scales, uint32_t x, uint32_t ids,
                           uint32_t weights, uint32_t mid, uint32_t y, uint32_t K, uint32_t N,
                           uint32_t top_k, uint32_t rows) {
#define X(TYPE, NAME) [TYPE] = {"ggml_expert_glu_" #NAME, "ggml_expert_down_" #NAME},
  static const struct {
    const char *glu, *down;
  } kernels[] = {QD_GGML_TYPES(X)};
#undef X
  uint32_t a = gate.bits - QD_TYPE_GGML, b = down.bits - QD_TYPE_GGML;
  size_t count = sizeof kernels / sizeof *kernels;
  if (gate.bits != up_.bits || a >= count || b >= count || !kernels[a].glu || !kernels[b].down) {
    if (!g->failed && g->error_size)
      snprintf(g->error, g->error_size, "no expert kernels for the types of this file");
    g->failed = 1;
    return;
  }
  int scaled = scales && scales->used;
  // Without scales the kernel reads neither buffer.
  EMIT(g, kernels[a].glu,
       B(x, ids, gate.weight, up_.weight, scaled ? scales->input : ids,
         scaled ? scales->result : ids, mid),
       B(K, N, top_k, scales != NULL, (uint32_t)scaled), up(N, 4), rows * top_k, 1, 128);
  EMIT(g, kernels[b].down, B(mid, down.weight, ids, weights, y), B(N, K, top_k), up(K, 4), rows, 1,
       128);
}

static void route(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                  const qd_expert_work *w, uint32_t rows) {
  if (e->softmax) {
    if (e->mxfp4)
      qd_op_bias_add(g, w->scores, l->bias, 0, l->bias, e->experts, e->experts, 0, 0, rows);
    EMIT(g, "expert_route_softmax", B(w->scores, w->ids, w->weights),
         B(e->experts, e->top_k, qd_f32_bits(e->scale)), 1, rows, 1, 32);
    return;
  }
  EMIT(g, "expert_route", B(w->scores, l->bias, w->ids, w->weights),
       B(e->experts, e->top_k, qd_f32_bits(e->scale)), 1, rows, 1, 256);
}

// Affine and ggml banks use step_products.h and the gathered projections
// in staged.metal. MXFP4 shares the dot and tile kernels of nemochonk_moe.metal.
typedef struct { const char *glu, *down; } expert_products;

static expert_products products(qd_graph *g, const qd_expert_shape *e,
                                const qd_expert_layer *l, int chunk) {
  if (e->mxfp4)
    return chunk ? (expert_products){"expert_glu_mxfp4_mm", "expert_down_mxfp4_mm"}
                 : (expert_products){"expert_glu_mxfp4", "expert_down_mxfp4"};
#define PAIR(NAME) {{ "expert_glu_" #NAME, "expert_down_" #NAME },                                \
                    { "affine_staged_" #NAME "_glu_dual32", "affine_staged_" #NAME }}
#define X(TYPE, NAME) [QD_TYPE_GGML + TYPE] = PAIR(NAME),
  static const expert_products kernels[][2] = {
      [4] = PAIR(q4), [5] = PAIR(q5), [6] = PAIR(q6), [8] = PAIR(q8), QD_GGML_TYPES(X)};
#undef X
#undef PAIR
  uint32_t gate = l->gate.bits, down = l->down.bits;
  size_t count = sizeof kernels / sizeof *kernels;
  if (gate != l->up.bits || (gate < QD_TYPE_GGML && l->gate.group != l->up.group) ||
      gate >= count || down >= count ||
      !kernels[gate][chunk].glu || !kernels[down][chunk].down) {
    g->failed = 1;
    return (expert_products){0};
  }
  return (expert_products){kernels[gate][chunk].glu, kernels[down][chunk].down};
}

void qd_expert_step_route(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                          const qd_expert_work *w, const qd_step *s) {
  qd_step_project(g, s, l->router, w->scores, e->experts);
  route(g, e, l, w, s->rows);
}

void qd_expert_step_run(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                        const qd_expert_work *w, const qd_step *s) {
  uint32_t H = e->hidden, F = e->inter, K = e->top_k;
  expert_products ops = products(g, e, l, 0);
  if (g->failed)
    return;
  EMIT(g, ops.glu,
       B(s->scaled, s->squares, w->ids, l->gate.weight, l->gate.scales, l->gate.biases,
         l->up.weight, l->up.scales, l->up.biases, w->mid),
       B(H, F, K, l->gate.group, qd_f32_bits(s->eps)), up(F, 4), s->rows * K, 1, 128);
  EMIT(g, ops.down,
       B(w->mid, w->ids, w->weights, l->down.weight, l->down.scales, l->down.biases, s->x),
       B(F, H, K, l->down.group), up(H, 8), s->rows, 1, 128);
}

void qd_expert_step(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                    const qd_expert_work *w, const qd_step *s) {
  qd_expert_step_route(g, e, l, w, s);
  qd_expert_step_run(g, e, l, w, s);
}

static void exl3_slots(qd_graph *g, const qd_expert_work *w, qd_matrix m, uint32_t offsets,
                       uint32_t x, uint32_t y, uint32_t K, uint32_t N, uint32_t slots,
                       uint32_t expand) {
  EMIT(g, "exl3_expert_input", B(x, m.scales, w->ids, w->rot), B(K, expand), K / 128, slots, 1, 128);
  EMIT(g, "exl3_expert_product", B(w->rot, m.weight, w->ids, offsets, w->dots), B(K, N),
       N / 16, slots, 1, 128);
  EMIT(g, "exl3_expert_output", B(w->dots, m.biases, w->ids, y), B(N), N / 128, slots, 1, 128);
}

static void exl3_slots_grouped(qd_graph *g, const qd_expert_work *w, qd_matrix m, uint32_t offsets,
                               uint32_t x, uint32_t y, uint32_t K, uint32_t N, uint32_t runs,
                               uint32_t expand) {
  EMIT(g, "exl3_expert_input_grouped", B(x, m.scales, w->owner, w->runs, w->source, w->rot),
       B(K, expand), K / 128, runs, 1, 128);
  EMIT(g, "exl3_expert_product_grouped", B(w->rot, m.weight, w->owner, w->runs, offsets, w->dots),
       B(K, N), N / 64, runs, 1, 128);
  EMIT(g, "exl3_expert_output_grouped", B(w->dots, m.biases, w->owner, w->runs, y), B(N),
       N / 128, runs, 1, 128);
}

void qd_expert_chunk_route(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                           const qd_expert_work *w, uint32_t x, uint32_t rows) {
  uint32_t slots = rows * e->top_k;
  qd_matrix_project(g, x, l->router, w->scores, e->hidden, e->experts, rows, 0, e->experts, 0);
  route(g, e, l, w, rows);
  qd_expert_plan(g, w->ids, w->pos, w->owner, w->runs, w->source, slots, e->experts, e->top_k);
}

void qd_expert_chunk_run(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                         const qd_expert_work *w, uint32_t x, uint32_t rows) {
  uint32_t H = e->hidden, F = e->inter, slots = rows * e->top_k;
  expert_products ops = products(g, e, l, 1);
  if (g->failed)
    return;
  uint32_t packed = qd_expert_rows(slots, e->experts), runs = qd_expert_runs(slots, e->experts);
  EMIT(g, ops.glu,
       B(x, l->gate.weight, l->gate.scales, l->gate.biases, w->mid, w->owner, w->runs,
         l->up.weight, l->up.scales, l->up.biases, w->source),
       B(H, F, packed, l->gate.group, 2, 1), F / (e->mxfp4 ? 64u : 32u), runs, 1, 128);
  EMIT(g, ops.down,
       B(w->mid, l->down.weight, l->down.scales, l->down.biases, w->packed, w->owner, w->runs),
       B(F, H, packed, l->down.group, 2, 1), H / 64u, runs, 1, 128);
  qd_expert_combine(g, w->packed, w->pos, w->weights, w->out, H, e->top_k, rows);
}

void qd_expert_chunk(qd_graph *g, const qd_expert_shape *e, const qd_expert_layer *l,
                     const qd_expert_work *w, uint32_t x, uint32_t rows) {
  uint32_t H = e->hidden, F = e->inter, slots = rows * e->top_k;
  if (e->exl3) {
    qd_exl3_project(g, l->router, x, w->scores, H, e->experts, rows, w->rot, w->dots);
    route(g, e, l, w, rows);
    if (rows >= 16u) {
      uint32_t packed = qd_expert_rows(slots, e->experts);
      uint32_t runs = qd_expert_runs(slots, e->experts);
      qd_expert_plan(g, w->ids, w->pos, w->owner, w->runs, w->source, slots, e->experts, e->top_k);
      exl3_slots_grouped(g, w, l->gate, l->offsets[0], x, w->mid, H, F, runs, 1);
      exl3_slots_grouped(g, w, l->up, l->offsets[1], x, w->packed, H, F, runs, 1);
      qd_op_swiglu(g, w->mid, w->packed, w->mid, packed * F);
      exl3_slots_grouped(g, w, l->down, l->offsets[2], w->mid, w->packed, F, H, runs, 0);
      EMIT(g, "exl3_expert_combine_grouped", B(w->packed, w->pos, w->weights, w->out),
           B(H, e->top_k, rows), up(rows * (H / 4u), 256u), 1, 1, 256);
      return;
    }
    exl3_slots(g, w, l->gate, l->offsets[0], x, w->mid, H, F, slots, 1);
    exl3_slots(g, w, l->up, l->offsets[1], x, w->packed, H, F, slots, 1);
    qd_op_swiglu(g, w->mid, w->packed, w->mid, slots * F);
    exl3_slots(g, w, l->down, l->offsets[2], w->mid, w->packed, F, H, slots, 0);
    // The same contiguous [row, slot, channel] order as Inkling's experts.
    EMIT(g, "ink_moe_combine_slots", B(w->packed, w->weights, w->out), B(H, rows, e->top_k),
         up(rows * (H / 4), 256), 1, 1, 256);
    return;
  }
  qd_expert_chunk_route(g, e, l, w, x, rows);
  qd_expert_chunk_run(g, e, l, w, x, rows);
}
