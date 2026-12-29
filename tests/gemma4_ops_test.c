// The kernels a Gemma 4 graph takes for each matrix format and number of rows
// (CPU only). Files with 4-bit matrices and 8-bit routers must keep the
// dispatches they have always had, because their saved outputs depend on them.
#include "../src/affine_format.h"
#include "../src/checkpoint.h"
#include "../src/expert_layer.h"
#include "../src/gemma4_ops.h"
#include "../src/ggml_types.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { H = 2816, FF = 2112, MF = 704, E = 128, K = 8, V = 262144 };
enum { X = 1, Y = 2, IDS = 3, WEIGHTS = 4, ROWS = 5, OWNER = 6, RUNS = 7, MID = 8 };
static const uint32_t widths[] = {4, 3, 5, 6, 8};

static qd_op ops[4];
static char error[256];
static qd_graph graph;

static qd_graph *fresh(void) {
  memset(ops, 0, sizeof ops);
  error[0] = 0;
  graph = (qd_graph){.ops = ops, .max = 4, .error = error, .error_size = sizeof error};
  return &graph;
}

// Handles 10 to 12 for the first matrix, 20 to 22 for the second.
static qd_matrix matrix(uint32_t first, uint32_t bits) {
  return (qd_matrix){first, first + 1, first + 2, bits, bits ? 64 : 0};
}

#define LIST(...) ((const uint32_t[]){__VA_ARGS__}), sizeof((const uint32_t[]){__VA_ARGS__}) / 4

static void expect(uint32_t at, const char *kernel, const uint32_t *buffers, size_t count,
                   const uint32_t *params, size_t nparams, uint32_t gx, uint32_t gy,
                   uint32_t width) {
  const qd_op *op = ops + at;
  assert(!graph.failed && at < graph.count);
  if (strcmp(op->kernel, kernel)) {
    fprintf(stderr, "%s, expected %s\n", op->kernel, kernel);
    abort();
  }
  assert(op->count == count && !memcmp(op->buffers, buffers, count * sizeof *buffers));
  assert(!memcmp(op->params, params, nparams * sizeof *params));
  for (size_t i = nparams; i < 8; i++)
    assert(!op->params[i]);
  assert(op->groups[0] == gx && op->groups[1] == gy && op->groups[2] == 1 && op->width == width);
}

// Every op names a registered kernel whose only output is y.
static void outputs(uint32_t at, uint32_t y) {
  const qd_op *op = ops + at;
  const qd_signature *s = qd_lookup(op->kernel);
  if (!s) {
    fprintf(stderr, "%s has no signature\n", op->kernel);
    abort();
  }
  assert(s->count == op->count);
  for (uint32_t i = 0; i < op->count; i++)
    assert((s->writes >> i & 1) == (op->buffers[i] == y));
}

static void test_saved_outputs(void) {
  qd_matrix w = matrix(10, 4), up = matrix(20, 4), router = matrix(10, 8);
  static const uint32_t rows[] = {1, 2, 5, 8, 9, 15, 16, 17, 64, 65, 511, 512, 2048};
  for (size_t i = 0; i < sizeof rows / sizeof *rows; i++) {
    uint32_t m = rows[i], padded = (m + 15) / 16 * 16, tiles = (padded + 63) / 64;
    for (int r = 0; r < 2; r++) {
      const qd_matrix *a = r ? &router : &w;
      uint32_t n = r ? E : FF;
      if (r)
        gemma4_route(fresh(), X, router, Y, H, n, m);
      else
        gemma4_project(fresh(), X, w, Y, H, n, m);
      assert(graph.count == 1);
      if (m < 16)
        expect(0, "q35_affine_linear", LIST(X, 10, 11, 12, Y), LIST(H, n, m, 0, n, 0, a->bits, 64),
               (n + 7) / 8, (m + 7) / 8, 128);
      else
        expect(0, r ? "affine_staged_q8" : "affine_staged_q4", LIST(X, 10, 11, 12, Y, X, X),
               LIST(H, n, padded, 64, 0, 1), n / 64, tiles, 128);
      outputs(0, Y);
    }
    gemma4_embed(fresh(), IDS, w, Y, H, m);
    assert(graph.count == 1 && !strcmp(ops[0].kernel, "q35_affine_embed"));
    if (m < 16)
      continue;
    gemma4_geglu(fresh(), X, w, up, Y, ROWS, H, FF, m);
    assert(graph.count == 1);
    expect(0, "affine_staged_q4_glu_dual32_geglu", LIST(X, 10, 11, 12, Y, X, X, 20, 21, 22, ROWS),
           LIST(H, FF, padded, 64, 0, 1), FF / 32, tiles, 128);
    outputs(0, Y);
  }

  const gemma4_moe_layer l = {.gate = matrix(10, 4), .up = matrix(20, 4), .down = matrix(30, 4)};
  for (uint32_t m = 1; m <= 8; m++) {
    gemma4_expert_rows(fresh(), &l, X, IDS, WEIGHTS, MID, Y, H, MF, K, m);
    assert(graph.count == 2);
    expect(0, "gemma4_moe_geglu_q4_q4", LIST(X, IDS, 10, 11, 12, 20, 21, 22, MID),
           LIST(H, MF, K, 64, 64), MF / 4, m * K, 128);
    expect(1, "gemma4_moe_down_q4", LIST(MID, IDS, WEIGHTS, 30, 31, 32, Y), LIST(H, MF, K, 64), H / 4,
           m, 128);
    outputs(0, MID), outputs(1, Y);
  }
  gemma4_expert_groups(fresh(), &l, X, OWNER, RUNS, ROWS, MID, Y, H, MF, 1024, 130);
  assert(graph.count == 2);
  expect(0, "affine_staged_q4_glu_dual32_geglu",
         LIST(X, 10, 11, 12, MID, OWNER, RUNS, 20, 21, 22, ROWS), LIST(H, MF, 1024, 64, 2, 1),
         MF / 32, 130, 128);
  expect(1, "affine_staged_q4", LIST(MID, 30, 31, 32, Y, OWNER, RUNS), LIST(MF, H, 1024, 64, 2, 1),
         H / 64, 130, 128);
  outputs(0, MID), outputs(1, Y);
}

static void test_other_widths(void) {
  char name[64];
  for (size_t b = 1; b < sizeof widths / sizeof *widths; b++) {
    uint32_t bits = widths[b];
    qd_affine f = {.bits = (uint8_t)bits, .table = QD_TYPE_BF16, .group = 64};
    qd_matrix w = matrix(10, bits);
    for (uint32_t m = 1; m <= 200; m++) {
      qd_op want = {0};
      assert(!(m <= 8 ? qd_affine_rows(f, H, FF, m, &want)
                      : qd_affine_project(f, H, FF, m, &want)));
      gemma4_project(fresh(), X, w, Y, H, FF, m);
      assert(graph.count == 1);
      expect(0, want.kernel, LIST(X, 10, 11, 12, Y), want.params, 6, want.groups[0],
             want.groups[1], want.width);
      outputs(0, Y);
      gemma4_embed(fresh(), IDS, w, Y, H, m);
      assert(graph.count == 1);
      assert(!strcmp(ops[0].kernel, "affine_embed") && ops[0].buffers[0] == IDS);
      outputs(0, Y);
      if (bits == 8)
        continue; // test_saved_outputs has the 8-bit router
      gemma4_route(fresh(), X, w, Y, H, E, m);
      assert(graph.count == 1);
      outputs(0, Y);
      snprintf(name, sizeof name, "_q%u", bits);
      assert(strstr(ops[0].kernel, name));
    }
  }
  // The head: more code words than 32 bits count, but fewer weights.
  for (size_t b = 0; b < sizeof widths / sizeof *widths; b++) {
    gemma4_project(fresh(), X, matrix(10, widths[b]), Y, 5376, V, 1);
    assert(graph.count == 1 && !graph.failed);
  }
  // A BF16 router. Eight rows or more take the batched kernel, which has the
  // same bits.
  for (uint32_t m = 1; m <= 40; m++) {
    gemma4_route(fresh(), X, matrix(10, 0), Y, H, E, m);
    assert(graph.count == 1 && !graph.failed);
    assert(!strcmp(ops[0].kernel, "q35_linear_rows") == (m >= 8));
    outputs(0, Y);
  }
}

// Gate and up may differ in width, and so may down.
static void test_experts(void) {
  char name[64];
  const size_t nw = sizeof widths / sizeof *widths;
  for (size_t a = 0; a < nw; a++)
    for (size_t b = 0; b < nw; b++) {
      const gemma4_moe_layer l = {.gate = matrix(10, widths[a]),
                                  .up = matrix(20, widths[b]),
                                  .down = matrix(30, widths[(a + b) % nw])};
      gemma4_expert_rows(fresh(), &l, X, IDS, WEIGHTS, MID, Y, H, MF, K, 3);
      assert(graph.count == 2 && !graph.failed);
      snprintf(name, sizeof name, "gemma4_moe_geglu_q%u_q%u", widths[a], widths[b]);
      assert(!strcmp(ops[0].kernel, name));
      snprintf(name, sizeof name, "gemma4_moe_down_q%u", l.down.bits);
      assert(!strcmp(ops[1].kernel, name));
      outputs(0, MID), outputs(1, Y);

      gemma4_expert_groups(fresh(), &l, X, OWNER, RUNS, ROWS, MID, Y, H, MF, 1024, 130);
      assert(graph.count == 2 && !graph.failed);
      if (a || b)
        snprintf(name, sizeof name, "affine_staged_q%u_q%u_glu_dual32_geglu", widths[a],
                 widths[b]);
      else
        snprintf(name, sizeof name, "affine_staged_q4_glu_dual32_geglu");
      assert(!strcmp(ops[0].kernel, name));
      snprintf(name, sizeof name, "affine_staged_q%u", l.down.bits);
      assert(!strcmp(ops[1].kernel, name));
      outputs(0, MID), outputs(1, Y);

      gemma4_geglu(fresh(), X, l.gate, l.up, Y, ROWS, H, FF, 33);
      assert(graph.count == 1 && !graph.failed && ops[0].params[2] == 48);
      outputs(0, Y);
    }
}

// Matrices of a GGUF file, whose three handles are one buffer.
static void test_packed(void) {
#define X(TYPE, NAME) {QD_TYPE_GGML + TYPE, #NAME},
  static const struct {
    uint32_t bits;
    const char *name;
  } types[] = {QD_GGML_TYPES(X)};
#undef X
  char name[64];
  for (size_t t = 0; t < sizeof types / sizeof *types; t++) {
    const uint32_t bits = types[t].bits;
    const qd_matrix w = {10, 10, 10, bits, 64}, up = {20, 20, 20, bits, 64};
    const gemma4_moe_layer l = {.gate = w, .up = up, .down = {30, 30, 30, types[0].bits, 64}};
    for (uint32_t m = 1; m <= 200; m++) {
      gemma4_project(fresh(), X, w, Y, H, FF, m);
      assert(graph.count == 1 && strstr(ops[0].kernel, types[t].name));
      outputs(0, Y);
      gemma4_embed(fresh(), IDS, w, Y, H, m);
      snprintf(name, sizeof name, "affine_embed_%s", types[t].name);
      assert(graph.count == 1 && !strcmp(ops[0].kernel, name));
      outputs(0, Y);
      if (m < 16)
        continue;
      gemma4_geglu(fresh(), X, w, up, Y, ROWS, H, FF, m);
      snprintf(name, sizeof name, "affine_staged_%s_glu_dual32_geglu", types[t].name);
      assert(graph.count == 1 && !strcmp(ops[0].kernel, name));
      outputs(0, Y);
    }
    for (uint32_t m = 1; m <= 8; m++) {
      gemma4_expert_rows(fresh(), &l, X, IDS, WEIGHTS, MID, Y, H, MF, K, m);
      assert(graph.count == 2 && !graph.failed);
      snprintf(name, sizeof name, "ggml_expert_glu_%s", types[t].name);
      expect(0, name, LIST(X, IDS, 10, 20, IDS, IDS, MID), LIST(H, MF, K, 0, 0), MF / 4, m * K, 128);
      snprintf(name, sizeof name, "ggml_expert_down_%s", types[0].name);
      expect(1, name, LIST(MID, 30, IDS, WEIGHTS, Y), LIST(MF, H, K), H / 4, m, 128);
      outputs(0, MID), outputs(1, Y);
    }
    gemma4_expert_groups(fresh(), &l, X, OWNER, RUNS, ROWS, MID, Y, H, MF, 1024, 130);
    assert(graph.count == 2 && !graph.failed);
    outputs(0, MID), outputs(1, Y);
  }
  // The gate and up matrices of a file have one type.
  gemma4_geglu(fresh(), X, (qd_matrix){10, 10, 10, types[0].bits, 64},
               (qd_matrix){20, 20, 20, types[1].bits, 64}, Y, ROWS, H, FF, 16);
  assert(graph.failed && strstr(error, "no Gemma kernel for type"));
}

static void test_failures(void) {
  qd_matrix odd = matrix(10, 2), four = matrix(20, 4);
  gemma4_project(fresh(), X, odd, Y, H, FF, 1);
  assert(graph.failed && strstr(error, "2-bit"));
  gemma4_project(fresh(), X, odd, Y, H, FF, 100);
  assert(graph.failed);
  gemma4_embed(fresh(), IDS, odd, Y, H, 1);
  assert(graph.failed);
  gemma4_geglu(fresh(), X, four, odd, Y, ROWS, H, FF, 16);
  assert(graph.failed && strstr(error, "2-bit"));
  const gemma4_moe_layer l = {.gate = four, .up = four, .down = odd};
  gemma4_expert_rows(fresh(), &l, X, IDS, WEIGHTS, MID, Y, H, MF, K, 1);
  assert(graph.failed && strstr(error, "2-bit") && !graph.count);
}

int main(void) {
  assert(!gemma4_ops_register() && !gemma4_ops_register() && !qd_expert_register());
  test_saved_outputs();
  test_other_widths();
  test_experts();
  test_packed();
  test_failures();
  puts("gemma4_ops_test: ok");
  return 0;
}
