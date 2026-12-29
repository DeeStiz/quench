#include "gemma4_ops.h"

#include "affine_format.h"
#include "checkpoint.h"
#include "expert_layer.h"
#include "ggml_types.h"

#include <stdio.h>

#define BIT(n) (1u << (n))
#define B(...) ((const uint32_t[]){__VA_ARGS__})

// Kernels by code width, in the order 3, 4, 5, 6 and 8 bits.
enum { WIDTHS = 5 };
static int width(uint32_t bits) {
  return bits >= 3u && bits <= 6u ? (int)bits - 3 : bits == 8u ? 4 : -1;
}

#define GLU(GATE, UP) "affine_staged_q" #GATE "_q" #UP "_glu_dual32_geglu"
static const char *const glu[WIDTHS][WIDTHS] = {
    {GLU(3, 3), GLU(3, 4), GLU(3, 5), GLU(3, 6), GLU(3, 8)},
    {GLU(4, 3), "affine_staged_q4_glu_dual32_geglu", GLU(4, 5), GLU(4, 6), GLU(4, 8)},
    {GLU(5, 3), GLU(5, 4), GLU(5, 5), GLU(5, 6), GLU(5, 8)},
    {GLU(6, 3), GLU(6, 4), GLU(6, 5), GLU(6, 6), GLU(6, 8)},
    {GLU(8, 3), GLU(8, 4), GLU(8, 5), GLU(8, 6), GLU(8, 8)},
};
#define ROWS(GATE, UP) "gemma4_moe_geglu_q" #GATE "_q" #UP
static const char *const expert_glu[WIDTHS][WIDTHS] = {
    {ROWS(3, 3), ROWS(3, 4), ROWS(3, 5), ROWS(3, 6), ROWS(3, 8)},
    {ROWS(4, 3), ROWS(4, 4), ROWS(4, 5), ROWS(4, 6), ROWS(4, 8)},
    {ROWS(5, 3), ROWS(5, 4), ROWS(5, 5), ROWS(5, 6), ROWS(5, 8)},
    {ROWS(6, 3), ROWS(6, 4), ROWS(6, 5), ROWS(6, 6), ROWS(6, 8)},
    {ROWS(8, 3), ROWS(8, 4), ROWS(8, 5), ROWS(8, 6), ROWS(8, 8)},
};
static const char *const expert_down[WIDTHS] = {
    "gemma4_moe_down_q3", "gemma4_moe_down_q4", "gemma4_moe_down_q5", "gemma4_moe_down_q6",
    "gemma4_moe_down_q8"};
static const char *const staged[WIDTHS] = {"affine_staged_q3", "affine_staged_q4",
                                           "affine_staged_q5", "affine_staged_q6",
                                           "affine_staged_q8"};

// The same for ggml's types. The gate and up matrices share theirs.
static const struct {
  const char *geglu, *staged;
} packed[] = {
#define X(TYPE, NAME)                                                          \
  [TYPE] = {"affine_staged_" #NAME "_glu_dual32_geglu", "affine_staged_" #NAME},
    QD_GGML_TYPES(X)
#undef X
};

static const char *tile_kernel(uint32_t bits) {
  uint32_t type = bits - QD_TYPE_GGML;
  if (bits >= QD_TYPE_GGML)
    return type < sizeof packed / sizeof *packed ? packed[type].staged : NULL;
  return width(bits) < 0 ? NULL : staged[width(bits)];
}

static const char *geglu_kernel(uint32_t gate, uint32_t up) {
  uint32_t type = gate - QD_TYPE_GGML;
  if (gate >= QD_TYPE_GGML)
    return gate == up && type < sizeof packed / sizeof *packed ? packed[type].geglu : NULL;
  return width(gate) < 0 || width(up) < 0 ? NULL : glu[width(gate)][width(up)];
}

#define TABLES (BIT(1) | BIT(2) | BIT(3))
#define GLUS(NAME) {NAME, 11, BIT(4), TABLES | BIT(7) | BIT(8) | BIT(9)}
#define EXPERT_GLU(GATE, UP)                                                   \
  {ROWS(GATE, UP), 9, BIT(8), BIT(2) | BIT(3) | BIT(4) | BIT(5) | BIT(6) | BIT(7)}
#define EXPERT_DOWN(BITS)                                                      \
  {"gemma4_moe_down_q" #BITS, 7, BIT(6), BIT(3) | BIT(4) | BIT(5)}
static const qd_signature signatures[] = {
    GLUS(GLU(3, 3)), GLUS(GLU(3, 4)), GLUS(GLU(3, 5)), GLUS(GLU(3, 6)), GLUS(GLU(3, 8)),
    GLUS(GLU(4, 3)), GLUS("affine_staged_q4_glu_dual32_geglu"),
    GLUS(GLU(4, 5)), GLUS(GLU(4, 6)), GLUS(GLU(4, 8)),
    GLUS(GLU(5, 3)), GLUS(GLU(5, 4)), GLUS(GLU(5, 5)), GLUS(GLU(5, 6)), GLUS(GLU(5, 8)),
    GLUS(GLU(6, 3)), GLUS(GLU(6, 4)), GLUS(GLU(6, 5)), GLUS(GLU(6, 6)), GLUS(GLU(6, 8)),
    GLUS(GLU(8, 3)), GLUS(GLU(8, 4)), GLUS(GLU(8, 5)), GLUS(GLU(8, 6)), GLUS(GLU(8, 8)),
    EXPERT_GLU(3, 3), EXPERT_GLU(3, 4), EXPERT_GLU(3, 5), EXPERT_GLU(3, 6), EXPERT_GLU(3, 8),
    EXPERT_GLU(4, 3), EXPERT_GLU(4, 4), EXPERT_GLU(4, 5), EXPERT_GLU(4, 6), EXPERT_GLU(4, 8),
    EXPERT_GLU(5, 3), EXPERT_GLU(5, 4), EXPERT_GLU(5, 5), EXPERT_GLU(5, 6), EXPERT_GLU(5, 8),
    EXPERT_GLU(6, 3), EXPERT_GLU(6, 4), EXPERT_GLU(6, 5), EXPERT_GLU(6, 6), EXPERT_GLU(6, 8),
    EXPERT_GLU(8, 3), EXPERT_GLU(8, 4), EXPERT_GLU(8, 5), EXPERT_GLU(8, 6), EXPERT_GLU(8, 8),
    EXPERT_DOWN(3), EXPERT_DOWN(4), EXPERT_DOWN(5), EXPERT_DOWN(6), EXPERT_DOWN(8),
    {"gemma4_moe_route", 4, BIT(2) | BIT(3), 0},
#define X(TYPE, NAME) GLUS("affine_staged_" #NAME "_glu_dual32_geglu"),
    QD_GGML_TYPES(X)
#undef X
};

int gemma4_ops_register(void) {
  return qd_ops_register() || qd_affine_register() ||
         qd_register_signatures(signatures, sizeof signatures / sizeof *signatures);
}

static void no_kernel(qd_graph *g, uint32_t bits) {
  if (!g->failed && g->error_size)
    snprintf(g->error, g->error_size,
             bits < QD_TYPE_GGML ? "no Gemma kernel for %u-bit codes" : "no Gemma kernel for type %u",
             bits < QD_TYPE_GGML ? bits : bits - QD_TYPE_GGML);
  g->failed = 1;
}

static qd_affine format(qd_matrix w) {
  return (qd_affine){.bits = (uint8_t)w.bits, .table = QD_TYPE_BF16, .group = (uint16_t)w.group};
}

static void emit(qd_graph *g, const qd_op *op, uint32_t x, qd_matrix w, uint32_t y) {
  qd_emit(g, op->kernel, B(x, w.weight, w.scales, w.biases, y), op->count,
          op->params, 6, op->groups[0], op->groups[1], op->groups[2], op->width);
}

// Sixteen or more rows on the matrix units. mode 2 reads the matrix of the
// expert each run belongs to.
static void tiles(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                  uint32_t owner, uint32_t runs, uint32_t k, uint32_t n,
                  uint32_t rows, uint32_t mode, uint32_t bound) {
  const char *kernel = tile_kernel(w.bits);
  if (!kernel)
    no_kernel(g, w.bits);
  else
    qd_emit(g, kernel, B(x, w.weight, w.scales, w.biases, y, owner, runs),
            7, B(k, n, rows, w.group, mode, 1), 6, n / 64u, bound, 1, 128);
}

// The kernels of files with one width: q35_affine_linear, and tiles from 16
// rows on.
static void original(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                     uint32_t k, uint32_t n, uint32_t m) {
  uint32_t rows = (m + 15u) & ~15u;
  if (m < 16u)
    qd_matrix_linear(g, x, w, y, k, n, m);
  else
    tiles(g, x, w, y, x, x, k, n, rows, 0, (rows + 63u) / 64u);
}

void gemma4_project(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                    uint32_t k, uint32_t n, uint32_t m) {
  qd_op op = {0};
  if (w.bits == 4u)
    original(g, x, w, y, k, n, m);
  else if (qd_affine_select(format(w), k, n, m,
                            m <= 8u ? QD_PROJECT_EXACT : QD_PROJECT_DEFAULT, &op))
    no_kernel(g, w.bits);
  else
    emit(g, &op, x, w, y);
}

void gemma4_route(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y,
                  uint32_t k, uint32_t n, uint32_t m) {
  if (!w.bits)
    qd_matrix_project(g, x, w, y, k, n, m, 0, n, 0);
  else if (w.bits == 8u)
    original(g, x, w, y, k, n, m);
  else
    gemma4_project(g, x, w, y, k, n, m);
}

void gemma4_embed(qd_graph *g, uint32_t ids, qd_matrix table, uint32_t y,
                  uint32_t H, uint32_t m) {
  qd_op op = {0};
  if (table.bits == 4u)
    qd_matrix_embed(g, ids, table, y, H, m);
  else if (qd_affine_embed(format(table), H, m, 0.0f, &op))
    no_kernel(g, table.bits);
  else
    emit(g, &op, ids, table, y);
}

static void dual(qd_graph *g, uint32_t x, qd_matrix gate, qd_matrix up,
                 uint32_t y, uint32_t owner, uint32_t runs, uint32_t rows,
                 uint32_t k, uint32_t n, uint32_t m, uint32_t mode, uint32_t bound) {
  const char *kernel = geglu_kernel(gate.bits, up.bits);
  if (!kernel)
    no_kernel(g, tile_kernel(gate.bits) ? up.bits : gate.bits);
  else
    qd_emit(g, kernel,
            B(x, gate.weight, gate.scales, gate.biases, y, owner, runs,
              up.weight, up.scales, up.biases, rows),
            11, B(k, n, m, gate.group, mode, 1), 6, n / 32u, bound, 1, 128);
}

void gemma4_geglu(qd_graph *g, uint32_t x, qd_matrix gate, qd_matrix up,
                  uint32_t y, uint32_t rows, uint32_t k, uint32_t n, uint32_t m) {
  m = (m + 15u) & ~15u;
  // Without groups the kernel reads neither owner nor runs.
  dual(g, x, gate, up, y, x, x, rows, k, n, m, 0, (m + 63u) / 64u);
}

void gemma4_expert_rows(qd_graph *g, const gemma4_moe_layer *l, uint32_t x,
                        uint32_t ids, uint32_t weights, uint32_t mid, uint32_t y,
                        uint32_t H, uint32_t MF, uint32_t K, uint32_t m) {
  if (l->gate.bits >= QD_TYPE_GGML) {
    qd_expert_packed_rows(g, l->gate, l->up, l->down, NULL, x, ids, weights, mid, y, H, MF, K, m);
    return;
  }
  int gate = width(l->gate.bits), up = width(l->up.bits), down = width(l->down.bits);
  if (gate < 0 || up < 0 || down < 0) {
    no_kernel(g, gate < 0 ? l->gate.bits : up < 0 ? l->up.bits : l->down.bits);
    return;
  }
  qd_emit(g, expert_glu[gate][up],
          B(x, ids, l->gate.weight, l->gate.scales, l->gate.biases,
            l->up.weight, l->up.scales, l->up.biases, mid),
          9, B(H, MF, K, l->gate.group, l->up.group), 5, (MF + 3u) / 4u, m * K, 1, 128);
  qd_emit(g, expert_down[down],
          B(mid, ids, weights, l->down.weight, l->down.scales, l->down.biases, y),
          7, B(H, MF, K, l->down.group), 4, (H + 3u) / 4u, m, 1, 128);
}

void gemma4_expert_groups(qd_graph *g, const gemma4_moe_layer *l, uint32_t x,
                          uint32_t owner, uint32_t runs, uint32_t source,
                          uint32_t mid, uint32_t y, uint32_t H, uint32_t MF,
                          uint32_t cap, uint32_t bound) {
  dual(g, x, l->gate, l->up, mid, owner, runs, source, H, MF, cap, 2, bound);
  tiles(g, mid, l->down, y, owner, runs, MF, H, cap, 2, bound);
}
