// Model-free checks of the NemoChonk sparse attention emit helpers
// (src/nemochonk_attn.c): the supported dimensions, buffer sizes, the
// signature table against src/nemochonk_attn.metal, and the op lists, grids
// and parameters one block records on the dense and the indexer paths. No
// GPU.
//
// Usage: build/nemochonk_attn_unit_test src/nemochonk_attn.metal
#include "../src/nemochonk_attn.h"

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

static const nca_dims nemochonk = {16, 256, 1, 4, 128, 2048, 3072, 1e-6f};

static void dims(void) {
  char why[128] = "";
  CHECK(nca_dims_check(&nemochonk, why, sizeof why) == 0);
  // BF16 K and V (512 each) plus 128 FP8 bytes and an F32 scale: the
  // 1,156 bytes a position src/plan_mistral5.c counts per attention layer.
  CHECK(nca_cache_bytes_per_position(&nemochonk) == 1156u);
  nca_scratch_bytes s = nca_scratch_size(&nemochonk, 2040, 13);
  CHECK(s.q == 13u * 4096u * 2u && s.attn == s.q);
  CHECK(s.ik == 13u * 128u * 2u && s.xn == 13u * 3072u * 2u);
  CHECK(s.iq == 13u * 512u * 2u && s.iw == 13u * 4u * 2u);
  CHECK(s.scores == 13ull * 2053u * 4u && s.sel == 13u * 2048u * 4u);
  CHECK(!nca_sparse(&nemochonk, 0, 2048) && nca_sparse(&nemochonk, 0, 2049));
  CHECK(!nca_sparse(&nemochonk, 2047, 1) && nca_sparse(&nemochonk, 2048, 1));
  struct {
    nca_dims d;
    const char *why;
  } bad[] = {
      {{16, 256, 2, 4, 128, 2048, 3072, 1e-6f}, "one KV head"},
      {{16, 288, 1, 4, 128, 2048, 3072, 1e-6f}, "head dimension"},
      {{16, 240, 1, 4, 128, 2048, 3072, 1e-6f}, "head dimension"},
      {{16, 256, 1, 4, 64, 2048, 3072, 1e-6f}, "indexer head dimension"},
      {{16, 256, 1, 9, 128, 2048, 3072, 1e-6f}, "indexer heads"},
      {{16, 256, 1, 0, 128, 2048, 3072, 1e-6f}, "indexer heads"},
      {{16, 256, 1, 4, 128, 0, 3072, 1e-6f}, "top-k"},
      {{16, 256, 1, 4, 128, 2048, 3000, 1e-6f}, "64-wide"},
      {{16, 256, 1, 4, 128, 2048, 3072, 0.0f}, "eps"},
      {{0, 256, 1, 4, 128, 2048, 3072, 1e-6f}, "zero"},
  };
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
    why[0] = 0;
    CHECK(nca_dims_check(&bad[i].d, why, sizeof why) == -1);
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
  const qd_signature *table = nca_ops_signatures(&count);
  CHECK(count == 7);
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
  // The select kernel's width is a constant in both places.
  CHECK(strstr(src, "NCA_SELECT = 1024;") != NULL);
  CHECK(!qd_lookup("nca_select"));
  CHECK(nca_ops_register() == 0 && nca_ops_register() == 0);
  uint32_t listed = 0;
  const char *const *names = nca_ops_kernels(&listed);
  for (uint32_t i = 0; i < listed; ++i)
    CHECK(qd_lookup(names[i]) != NULL);
}

enum { MAX_OPS = 160 };
static qd_op ops[MAX_OPS];
static char error[160];

static qd_graph graph(void) {
  memset(ops, 0, sizeof ops);
  error[0] = 0;
  qd_graph g = {ops, 0, MAX_OPS, 0, error, sizeof error};
  return g;
}

static const nca_weights weights = {
    .wq = {10, 11, 12, 4, 64}, .wk = {13, 14, 15, 4, 64},
    .wv = {16, 17, 18, 4, 64}, .wo = {19, 20, 21, 4, 64},
    .iq = {22, 23, 24, 4, 64}, .ik = {25, 26, 27, 4, 64},
    .iw = {28, 29, 30, 8, 64}, .q_norm_w = 31, .q_norm_b = 32,
    .k_norm_w = 33, .k_norm_b = 34};
static const nca_scratch scratch = {40, 41, 42, 43, 44, 45, 46, 47};
static const nca_cache cache = {50, 51, 52, 53, 4096};

// Projections of QD_ROWS_MIN rows or more take the many-row kernels, which
// keep q35_affine_linear's parameters and bits.
static int is_kernel(const qd_op *o, const char *want) {
  if (!strcmp(want, "q35_affine_linear") && o->params[2] >= QD_ROWS_MIN)
    want = o->params[6] == 8 ? "q35_affine_rows_q8" : "q35_affine_rows_q4";
  return !strcmp(o->kernel, want);
}

static void check_order(const qd_graph *g, const char *const *order,
                        uint32_t n) {
  CHECK(g->count == n);
  for (uint32_t i = 0; i < g->count && i < n; ++i) {
    CHECK(is_kernel(&g->ops[i], order[i]));
    const qd_signature *s = qd_lookup(g->ops[i].kernel);
    CHECK(s && s->count == g->ops[i].count);
  }
}

static void common(const qd_op *o, uint32_t pos0, uint32_t rows) {
  // q into [rows, 4096]; k and v into the caches at row pos0.
  CHECK(o[0].buffers[1] == 10 && o[0].buffers[4] == 40);
  CHECK(o[0].params[0] == 3072 && o[0].params[1] == 4096 &&
        o[0].params[2] == rows && o[0].params[4] == 4096 &&
        o[0].params[5] == 0 && o[0].params[6] == 4);
  CHECK(o[1].buffers[1] == 13 && o[1].buffers[4] == 50);
  CHECK(o[1].params[1] == 256 && o[1].params[4] == 256 &&
        o[1].params[5] == pos0 * 256u);
  CHECK(o[2].buffers[1] == 16 && o[2].buffers[4] == 51);
  CHECK(o[2].params[1] == 256 && o[2].params[5] == pos0 * 256u);
  CHECK(o[3].buffers[1] == 25 && o[3].buffers[4] == 41 &&
        o[3].params[1] == 128);
  const qd_op *key = &o[4];
  CHECK(key->buffers[0] == 41 && key->buffers[1] == 33 &&
        key->buffers[2] == 34 && key->buffers[3] == 52 &&
        key->buffers[4] == 53);
  CHECK(key->params[0] == rows && key->params[1] == pos0 &&
        key->params[2] == qd_f32_bits(1e-6f));
  CHECK(key->groups[0] == rows && key->width == 32);
}

static void dense(void) {
  qd_graph g = graph();
  CHECK(nca_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 100,
                       13) == 0);
  const char *order[] = {"q35_affine_linear", "q35_affine_linear",
                         "q35_affine_linear", "q35_affine_linear",
                         "nca_index_key",     "nca_attend_tiled",
                         "q35_affine_linear"};
  check_order(&g, order, NCA_OPS_DENSE);
  common(ops, 100, 13);
  const qd_op *at = &ops[5];
  CHECK(at->buffers[0] == 40 && at->buffers[1] == 50 && at->buffers[2] == 51 &&
        at->buffers[3] == 46 && at->buffers[4] == 47);
  CHECK(at->params[0] == 100 && at->params[1] == 13 && at->params[2] == 16 &&
        at->params[3] == 256 && at->params[4] == qd_f32_bits(0.0625f) &&
        at->params[5] == 2048 && at->groups[0] == 13 && at->groups[1] == 1 &&
        at->width == 64);
  CHECK(ops[6].buffers[0] == 47 && ops[6].buffers[1] == 19 &&
        ops[6].buffers[4] == 2 && ops[6].params[0] == 4096 &&
        ops[6].params[1] == 3072);
  // Shapes outside the tiled head/dim specialization keep q35_attention.
  nca_dims wide_heads = nemochonk;
  wide_heads.heads = 32;
  g = graph();
  CHECK(nca_emit_block(&g, &wide_heads, &weights, &scratch, &cache, 1, 2, 100,
                       13) == 0);
  CHECK(!strcmp(ops[5].kernel, "q35_attention"));
  // The last call before the indexer engages: 2,048 keys.
  g = graph();
  CHECK(nca_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 2044,
                       4) == 0);
  CHECK(g.count == NCA_OPS_DENSE);
}

static void sparse(void) {
  qd_graph g = graph();
  CHECK(nca_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 2046,
                       4) == 0);
  const char *order[] = {"q35_affine_linear", "q35_affine_linear",
                         "q35_affine_linear", "q35_affine_linear",
                         "nca_index_key",     "nca_layernorm",
                         "q35_affine_linear", "q35_affine_linear",
                         "nca_index_score_tiled", "nca_select",
                         "nca_attend_tiled",  "q35_affine_linear"};
  check_order(&g, order, NCA_OPS_SPARSE);
  common(ops, 2046, 4);
  const qd_op *ln = &ops[5];
  CHECK(ln->buffers[0] == 1 && ln->buffers[1] == 31 && ln->buffers[2] == 32 &&
        ln->buffers[3] == 42 && ln->params[0] == 3072 &&
        ln->params[1] == qd_f32_bits(1e-6f) && ln->groups[0] == 4 &&
        ln->width == 256);
  // wq_b reads the normed x; weights_proj reads x itself, eight-bit codes.
  CHECK(ops[6].buffers[0] == 42 && ops[6].buffers[1] == 22 &&
        ops[6].buffers[4] == 43 && ops[6].params[1] == 512);
  CHECK(ops[7].buffers[0] == 1 && ops[7].buffers[1] == 28 &&
        ops[7].buffers[4] == 44 && ops[7].params[1] == 4 &&
        ops[7].params[6] == 8);
  const qd_op *sc = &ops[8];
  CHECK(sc->buffers[0] == 43 && sc->buffers[1] == 44 && sc->buffers[2] == 52 &&
        sc->buffers[3] == 53 && sc->buffers[4] == 45);
  CHECK(sc->params[0] == 2046 && sc->params[1] == 4 && sc->params[2] == 2050 &&
        sc->params[3] == 4 && sc->params[5] == 4);
  // 128^-1/2 * 4^-1/2, as the oracle's Python double rounded once.
  CHECK(sc->params[4] == qd_f32_bits((float)0.044194173824159216));
  CHECK(sc->groups[0] == 65 && sc->groups[1] == 1 && sc->width == 128);
  const qd_op *sel = &ops[9];
  CHECK(sel->buffers[0] == 45 && sel->buffers[1] == 46);
  CHECK(sel->params[0] == 2046 && sel->params[1] == 2050 &&
        sel->params[2] == 2048 && sel->groups[0] == 4 &&
        sel->width == NCA_SELECT_WIDTH);
  const qd_op *at = &ops[10];
  CHECK(at->buffers[0] == 40 && at->buffers[1] == 50 && at->buffers[2] == 51 &&
        at->buffers[3] == 46 && at->buffers[4] == 47);
  CHECK(at->params[0] == 2046 && at->params[1] == 4 && at->params[2] == 16 &&
        at->params[3] == 256 && at->params[4] == qd_f32_bits(0.0625f) &&
        at->params[5] == 2048 && at->groups[0] == 4 && at->groups[1] == 1 &&
        at->width == 64);
  // A one-row decode deep in the cache: the score grid covers every key.
  g = graph();
  CHECK(nca_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 4000,
                       1) == 0);
  CHECK(g.count == NCA_OPS_SPARSE && ops[8].groups[0] == 126 &&
        ops[8].params[2] == 4001);
  // nca_emit_attend alone: attend, then wo.
  g = graph();
  CHECK(nca_emit_attend(&g, &nemochonk, &weights, &scratch, &cache, 2, 2046,
                        4) == 0);
  CHECK(g.count == 2 && !strcmp(ops[0].kernel, "nca_attend_tiled") &&
        !strcmp(ops[1].kernel, "q35_affine_linear"));
  // Non-4 indexer heads and >16 query heads keep the scalar kernels.
  nca_dims alt = nemochonk;
  alt.heads = 32;
  alt.index_heads = 2;
  g = graph();
  CHECK(nca_emit_block(&g, &alt, &weights, &scratch, &cache, 1, 2, 2046, 4) == 0);
  CHECK(!strcmp(ops[8].kernel, "nca_index_score") &&
        !strcmp(ops[10].kernel, "nca_attend"));
}

// A 2,048-row chunk at 131,200 positions has eight 255-row bands and an
// eight-row tail, and one at the engine limit has 64 of 32 rows. Keys and
// selected positions are global throughout.
static void score_bands(uint32_t keys, uint32_t band) {
  const uint32_t rows = 2048, pos = keys - rows, bands = (rows + band - 1) / band;
  nca_cache c = cache;
  c.cap = keys;
  nca_scratch_bytes bytes = nca_scratch_size(&nemochonk, pos, rows);
  CHECK(bytes.scores == 128u * 1024u * 1024u);
  CHECK(nca_scratch_size(&nemochonk, 65536 - rows, rows).scores == bytes.scores);
  CHECK(nca_scratch_size(&nemochonk, 65536 - 512, 512).scores == bytes.scores);
  qd_graph g = graph();
  CHECK(!nca_emit_block(&g, &nemochonk, &weights, &scratch, &c, 1, 2, pos, rows));
  CHECK(g.count == NCA_OPS_SPARSE + 2 * (bands - 1) &&
        g.count == nca_block_ops(&nemochonk, pos, rows));
  uint32_t first = 0;
  for (uint32_t i = 8; i < g.count - 2; i += 2) {
    const qd_op *score = &ops[i], *select = &ops[i + 1];
    uint32_t n = rows - first < band ? rows - first : band;
    CHECK(!strcmp(score->kernel, "nca_index_score_tiled") &&
          score->groups[1] == (n + 15u) / 16u &&
          score->params[0] == pos && score->params[1] == n && score->params[2] == keys &&
          score->params[6] == first && (uint64_t)n * keys * 4 <= bytes.scores);
    CHECK(!strcmp(select->kernel, "nca_select") && select->groups[0] == n &&
          select->params[0] == pos && select->params[1] == keys && select->params[3] == first);
    CHECK(score->buffers[4] == scratch.scores && select->buffers[0] == scratch.scores &&
          select->buffers[1] == scratch.sel);
    first += n;
  }
  CHECK(first == rows && ops[g.count - 2].groups[0] == rows);
}

static void refusals(void) {
  qd_graph g = graph();
  CHECK(nca_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 4090,
                       7) == -1);
  CHECK(g.failed && strstr(error, "capacity"));
  g = graph();
  CHECK(nca_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 0,
                       0) == -1);
  CHECK(g.failed && strstr(error, "no rows"));
  nca_dims two = nemochonk;
  two.kv_heads = 2;
  g = graph();
  CHECK(nca_emit_block(&g, &two, &weights, &scratch, &cache, 1, 2, 0, 1) ==
        -1);
  CHECK(g.failed && strstr(error, "KV head") && g.count == 0);
  // A failed graph stays failed.
  CHECK(nca_emit_attend(&g, &nemochonk, &weights, &scratch, &cache, 2, 0, 1) ==
        -1);
  CHECK(g.count == 0);
  // The last position that fits.
  g = graph();
  CHECK(nca_emit_block(&g, &nemochonk, &weights, &scratch, &cache, 1, 2, 4095,
                       1) == 0);
}

// An oQ export's block: q, k and v are one matrix, read from their own rows,
// and the indexer's projections are BF16.
static void shared_matrices(void) {
  nca_weights w = weights;
  w.wk = w.wv = w.wq;
  w.wk_row = 4096;
  w.wv_row = 4352;
  w.iq = (qd_matrix){22, 0, 0, 0, 0};
  w.ik = (qd_matrix){25, 0, 0, 0, 0};
  w.iw = (qd_matrix){28, 0, 0, 0, 0};
  for (uint32_t rows = 1; rows <= 13; rows += 4) {
    qd_graph g = graph();
    CHECK(nca_emit_block(&g, &nemochonk, &w, &scratch, &cache, 1, 2, 0, rows) == 0);
    CHECK(ops[0].params[3] == 0 && ops[1].params[3] == 4096 && ops[2].params[3] == 4352);
    for (uint32_t i = 0; i < 3; ++i)
      CHECK(ops[i].buffers[1] == 10);
    for (uint32_t i = 0; i < g.count; ++i) {
      const qd_signature *s = qd_lookup(ops[i].kernel);
      CHECK(s && s->count == ops[i].count);
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s src/nemochonk_attn.metal\n", argv[0]);
    return 2;
  }
  dims();
  signatures(argv[1]);
  dense();
  sparse();
  score_bands(131200, 255);
  score_bands(QD_ENGINE_MAX_CAPACITY, 32);
  refusals();
  shared_matrices();
  if (failures) {
    fprintf(stderr, "nemochonk_attn_unit_test: %d failures\n", failures);
    return 1;
  }
  printf("nemochonk_attn_unit_test: ok\n");
  return 0;
}
