// Model-free checks of the NemoChonk GDP emit helpers (src/nemochonk_gdp.c):
// the supported dimensions, buffer sizes, the signature table against
// src/nemochonk_gdp.metal, and the op list, grids and parameters one block
// records for prefill, decode, capture and restore. No GPU.
//
// Usage: build/nemochonk_gdp_unit_test src/nemochonk_gdp.metal
#include "../src/nemochonk_gdp.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(c)                                                               \
  do {                                                                         \
    if (!(c)) {                                                                \
      fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c);   \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

static const ncg_dims nemochonk = {24, 128, 64, 3, 4, 3072, 1e-5f};

static void dims(void) {
  char why[128] = "";
  CHECK(ncg_dims_check(&nemochonk, why, sizeof why) == 0);
  CHECK(ncg_channels(&nemochonk) == 16896u);
  CHECK(ncg_gate_width(&nemochonk) == 96u);
  CHECK(ncg_state_bytes(&nemochonk) == 786432u);
  CHECK(ncg_conv_bytes(&nemochonk) == 3u * 16896u * 2u);
  ncg_scratch_bytes s = ncg_scratch_size(&nemochonk, 13);
  CHECK(s.qkv == 13u * 16896u * 2u && s.conv_out == s.qkv);
  CHECK(s.ab == 13u * 96u * 2u && s.z == 13u * 1536u * 2u);
  CHECK(s.y == 13u * 1536u * 4u && s.normed == s.z);
  struct {
    ncg_dims d;
    const char *why;
  } bad[] = {
      {{24, 64, 64, 3, 4, 3072, 1e-5f}, "key head"},
      {{24, 128, 40, 3, 4, 3072, 1e-5f}, "value head"},
      {{24, 128, 64, 5, 4, 3072, 1e-5f}, "Householder"},
      {{24, 128, 64, 0, 4, 3072, 1e-5f}, "Householder"},
      {{24, 128, 64, 3, 1, 3072, 1e-5f}, "conv"},
      {{24, 128, 64, 3, 9, 3072, 1e-5f}, "conv"},
      {{24, 128, 64, 3, 4, 3000, 1e-5f}, "64-wide"},
      {{24, 128, 64, 3, 4, 3072, 0.0f}, "eps"},
      {{0, 128, 64, 3, 4, 3072, 1e-5f}, "zero"},
  };
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
    why[0] = 0;
    CHECK(ncg_dims_check(&bad[i].d, why, sizeof why) == -1);
    CHECK(strstr(why, bad[i].why) != NULL);
  }
}

// Kernel name -> (device buffer count, writable mask) from the .metal source.
static int parse_kernel(const char *src, const char *name, unsigned *count,
                        unsigned *writes) {
  char pat[96];
  snprintf(pat, sizeof pat, "kernel void %s(", name);
  const char *at = strstr(src, pat);
  if (!at)
    return -1;
  at += strlen(pat);
  const char *end = strchr(at, ')');
  *count = *writes = 0;
  while (at && at < end) {
    const char *comma = strchr(at, ',');
    if (!comma || comma > end)
      comma = end;
    while (isspace((unsigned char)*at))
      ++at;
    if (!strncmp(at, "device ", 7)) {
      if (strncmp(at + 7, "const ", 6))
        *writes |= 1u << *count;
      ++*count;
    }
    at = comma + 1;
  }
  return 0;
}

static void signatures(const char *path) {
  FILE *f = fopen(path, "rb");
  CHECK(f != NULL);
  if (!f)
    return;
  static char src[1 << 16];
  size_t n = fread(src, 1, sizeof src - 1, f);
  fclose(f);
  src[n] = 0;
  CHECK(n < sizeof src - 1);
  uint32_t count = 0;
  const qd_signature *table = ncg_ops_signatures(&count);
  CHECK(count == 5);
  unsigned kernels = 0;
  for (const char *p = src; (p = strstr(p, "kernel void ")); p += 12)
    ++kernels;
  CHECK(kernels == count);
  for (uint32_t i = 0; i < count; ++i) {
    unsigned slots = 0, writes = 0;
    CHECK(parse_kernel(src, table[i].name, &slots, &writes) == 0);
    if (slots != table[i].count || writes != table[i].writes)
      fprintf(stderr, "%s: table %u/%#x, source %u/%#x\n", table[i].name,
              table[i].count, table[i].writes, slots, writes);
    CHECK(slots == table[i].count && writes == table[i].writes);
  }
  CHECK(!qd_lookup("ncg_prefill"));
  CHECK(ncg_ops_register() == 0 && ncg_ops_register() == 0);
  uint32_t listed = 0;
  const char *const *names = ncg_ops_kernels(&listed);
  for (uint32_t i = 0; i < listed; ++i)
    CHECK(qd_lookup(names[i]) != NULL);
}

enum { MAX_OPS = 32 };
static qd_op ops[MAX_OPS];
static char error[160];

static q35_graph graph(void) {
  memset(ops, 0, sizeof ops);
  error[0] = 0;
  q35_graph g = {ops, 0, MAX_OPS, 0, error, sizeof error};
  return g;
}

static q35_matrix mat(uint32_t base, uint32_t bits) {
  q35_matrix m = {base, base + 1, base + 2, bits, 64};
  return m;
}

static const ncg_weights weights = {
    .wq = {10, 11, 12, 4, 64}, .wk = {13, 14, 15, 4, 64},
    .wv = {16, 17, 18, 4, 64}, .wo_gate = {19, 20, 21, 4, 64},
    .w_decay = {22, 23, 24, 8, 64}, .w_beta = {25, 26, 27, 8, 64},
    .wo = {28, 29, 30, 4, 64}, .conv_w = 31, .a_log = 32, .dt_bias = 33,
    .o_norm = 34};
static const ncg_scratch scratch = {40, 41, 42, 43, 44, 45};
static const ncg_cache cache = {50, 51, 52, 53, 54};

// Projections of Q35_ROWS_MIN rows or more take the many-row kernels, which
// keep q35_affine_linear's parameters and bits.
static int is_kernel(const qd_op *o, const char *want) {
  if (!strcmp(want, "q35_affine_linear") && o->params[2] >= Q35_ROWS_MIN)
    want = o->params[6] == 8 ? "q35_affine_rows_q8" : "q35_affine_rows_q4";
  return !strcmp(o->kernel, want);
}

static const qd_op *find(const q35_graph *g, const char *kernel) {
  for (uint32_t i = 0; i < g->count; ++i)
    if (!strcmp(g->ops[i].kernel, kernel))
      return &g->ops[i];
  return NULL;
}

static void block(void) {
  q35_graph g = graph();
  CHECK(ncg_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 13,
                       NCG_PREFILL) == 0);
  CHECK(g.count == NCG_OPS_PER_BLOCK);
  const char *order[] = {"q35_affine_linear", "q35_affine_linear",
                         "q35_affine_linear", "q35_affine_linear",
                         "q35_affine_linear", "q35_affine_linear",
                         "ncg_conv",          "ncg_prefill",
                         "ncg_gate_norm",     "q35_affine_linear"};
  for (uint32_t i = 0; i < g.count && i < 10; ++i) {
    CHECK(is_kernel(&ops[i], order[i]));
    const qd_signature *s = qd_lookup(ops[i].kernel);
    CHECK(s && s->count == ops[i].count);
  }
  // q, k and v land in one [rows, C] buffer at 0, H * Dk and H * Dk * 4.
  CHECK(ops[0].buffers[4] == 40 && ops[1].buffers[4] == 40 &&
        ops[2].buffers[4] == 40);
  CHECK(ops[0].params[1] == 3072 && ops[0].params[4] == 16896 &&
        ops[0].params[5] == 0);
  CHECK(ops[1].params[1] == 9216 && ops[1].params[5] == 3072);
  CHECK(ops[2].params[1] == 4608 && ops[2].params[5] == 12288);
  // Decay then beta in one [rows, 96] buffer, eight-bit codes.
  CHECK(ops[3].params[1] == 24 && ops[3].params[4] == 96 &&
        ops[3].params[5] == 0 && ops[3].params[6] == 8);
  CHECK(ops[4].params[1] == 72 && ops[4].params[5] == 24 &&
        ops[4].params[6] == 8);
  CHECK(ops[5].params[1] == 1536 && ops[5].buffers[4] == 42);
  const qd_op *conv = &ops[6];
  CHECK(conv->groups[0] == 66 && conv->width == 256);
  CHECK(conv->params[0] == 13 && conv->params[1] == 16896 &&
        conv->params[3] == 0 && conv->params[4] == 4);
  CHECK(conv->buffers[1] == 51 && conv->buffers[4] == 51 &&
        conv->buffers[5] == 54);
  const qd_op *pre = &ops[7];
  CHECK(pre->groups[0] == 24 && pre->groups[1] == 4 && pre->width == 128);
  CHECK(pre->params[0] == 13 && pre->params[3] == 3 &&
        pre->params[4] == 16896 && pre->params[5] == 96);
  CHECK(pre->buffers[4] == 50 && pre->buffers[5] == 50);
  const qd_op *norm = &ops[8];
  CHECK(norm->groups[0] == 24 && norm->groups[1] == 13);
  float eps;
  memcpy(&eps, &norm->params[3], sizeof eps);
  CHECK(eps == 1e-5f);
  CHECK(ops[9].params[0] == 1536 && ops[9].params[1] == 3072 &&
        ops[9].buffers[0] == 45 && ops[9].buffers[4] == 2);
  uint8_t plan[MAX_OPS];
  CHECK(qd_plan_ops(ops, g.count, plan) == 0);
  // ncg_conv is fenced by the barrier before the beta projection (both
  // gate projections write ab); every later stage reads the one before it.
  CHECK(plan[1] && plan[2] && plan[4]);
  for (uint32_t i = 7; i < g.count; ++i) {
    if (!plan[i])
      fprintf(stderr, "no barrier before op %u (%s)\n", i, ops[i].kernel);
    CHECK(plan[i]); // each stage reads the one before it
  }

  g = graph();
  CHECK(ncg_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 4,
                       NCG_DECODE | NCG_CAPTURE) == 0);
  const qd_op *dec = find(&g, "ncg_decode");
  CHECK(dec && !find(&g, "ncg_prefill"));
  if (dec) {
    CHECK(dec->groups[0] == 24 && dec->groups[1] == 16 && dec->width == 32);
    CHECK(dec->params[6] == 1 && dec->buffers[7] == 52);
  }
  conv = find(&g, "ncg_conv");
  CHECK(conv && conv->params[3] == 1 && conv->buffers[5] == 53);

  g = graph();
  CHECK(ncg_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 1,
                       NCG_DECODE) == 0);
  dec = find(&g, "ncg_decode");
  CHECK(dec && dec->params[6] == 0 && dec->buffers[7] == 54);

  // Refusals leave the graph failed with a reason.
  g = graph();
  CHECK(ncg_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 9,
                       NCG_DECODE) == -1);
  CHECK(g.failed && strstr(error, "at most 8"));
  g = graph();
  CHECK(ncg_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 4,
                       NCG_CAPTURE) == -1);
  CHECK(g.failed && strstr(error, "decode kernel"));
  g = graph();
  CHECK(ncg_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 0,
                       NCG_PREFILL) == -1);
  g = graph();
  CHECK(ncg_emit_restore(&g, &nemochonk, &cache, 0) == -1);

  g = graph();
  CHECK(ncg_emit_restore(&g, &nemochonk, &cache, 3) == 0);
  CHECK(g.count == 2);
  CHECK(!strcmp(ops[0].kernel, "ncg_copy") && ops[0].buffers[0] == 52 &&
        ops[0].buffers[1] == 50);
  CHECK(ops[0].params[0] == 196608 && ops[0].params[1] == 2 * 196608 &&
        ops[0].params[2] == 0);
  CHECK(ops[1].buffers[0] == 53 && ops[1].buffers[1] == 51);
  CHECK(ops[1].params[0] == 25344 && ops[1].params[1] == 2 * 25344);
}

// An oQ export's block: q, k, v and the output gate are one matrix, decay and
// beta another. Each projection reads its own rows of it, at any row count.
static void shared_matrices(void) {
  ncg_weights w = weights;
  w.wq = w.wk = w.wv = w.wo_gate = mat(10, 4);
  w.w_decay = w.w_beta = (q35_matrix){22, 0, 0, 0, 0};
  w.row.wk = 3072;
  w.row.wv = 12288;
  w.row.wo_gate = 16896;
  w.row.w_beta = 24;
  const uint32_t first[] = {0, 3072, 12288, 0, 24, 16896};
  for (uint32_t rows = 1; rows <= 13; rows += 4) {
    q35_graph g = graph();
    CHECK(ncg_emit_block(&g, &nemochonk, &w, &scratch, &cache, 1, 2, rows,
                         NCG_PREFILL) == 0);
    for (uint32_t i = 0; i < 6; ++i) {
      CHECK(ops[i].params[3] == first[i]);
      int half = i == 3 || i == 4;
      CHECK(ops[i].buffers[1] == (half ? 22u : 10u));
      const char *k = half ? rows >= Q35_ROWS_MIN ? "q35_linear_rows" : "q35_linear_range"
                           : rows >= Q35_ROWS_MIN ? "q35_affine_rows_q4" : "q35_affine_linear";
      CHECK(!strcmp(ops[i].kernel, k));
      const qd_signature *s = qd_lookup(ops[i].kernel);
      CHECK(s && s->count == ops[i].count);
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s src/nemochonk_gdp.metal\n", argv[0]);
    return 2;
  }
  dims();
  signatures(argv[1]);
  block();
  shared_matrices();
  if (failures) {
    fprintf(stderr, "nemochonk GDP unit test: %d failures\n", failures);
    return 1;
  }
  printf("nemochonk GDP unit test: dims, signatures, op lists and restore pass\n");
  return 0;
}
