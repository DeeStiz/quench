// Model-free checks of the NemoChonk latent MoE emit helpers
// (src/nemochonk_moe.c): the supported dimensions, the expert table, buffer
// sizes and grouped-prefill bounds, the signature table against
// src/nemochonk_moe.metal, and the op lists, grids and parameters one block
// records for decode and prefill. No GPU.
//
// Usage: build/nemochonk_moe_unit_test src/nemochonk_moe.metal
#include "../src/nemochonk_moe.h"
#include "../src/checkpoint.h"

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

static const ncm_dims nemochonk = {3072, 768, 4096, 4096, 512, 10, 3,
                                   3.16f, 16.0f, 1e-5f};

static void dims(void) {
  char why[128] = "";
  CHECK(ncm_dims_check(&nemochonk, why, sizeof why) == 0);
  struct {
    ncm_dims d;
    const char *why;
  } bad[] = {
      {{3072, 768, 4096, 4096, 1024, 10, 3, 3.16f, 16.0f, 1e-5f}, "experts"},
      {{3072, 768, 4096, 4096, 512, 17, 3, 3.16f, 16.0f, 1e-5f}, "top-k"},
      {{3072, 768, 4096, 4096, 8, 10, 3, 3.16f, 16.0f, 1e-5f}, "top-k"},
      {{3072, 640, 4096, 4096, 512, 10, 3, 3.16f, 16.0f, 1e-5f}, "latent"},
      {{3072, 2048, 4096, 4096, 512, 10, 3, 3.16f, 16.0f, 1e-5f}, "latent"},
      {{3072, 768, 4000, 4096, 512, 10, 3, 3.16f, 16.0f, 1e-5f}, "hidden"},
      {{3072, 768, 4096, 4000, 512, 10, 3, 3.16f, 16.0f, 1e-5f}, "shared"},
      {{3000, 768, 4096, 4096, 512, 10, 3, 3.16f, 16.0f, 1e-5f}, "model width"},
      {{3072, 768, 4096, 4096, 512, 10, 5, 3.16f, 16.0f, 1e-5f}, "streams"},
      {{3072, 768, 4096, 4096, 512, 10, 3, 3.16f, 0.0f, 1e-5f}, "positive"},
      {{3072, 768, 4096, 4096, 512, 10, 3, 3.16f, 16.0f, 0.0f}, "positive"},
      {{0, 768, 4096, 4096, 512, 10, 3, 3.16f, 16.0f, 1e-5f}, "zero"},
  };
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
    why[0] = 0;
    CHECK(ncm_dims_check(&bad[i].d, why, sizeof why) == -1);
    if (!strstr(why, bad[i].why))
      fprintf(stderr, "case %zu: %s\n", i, why);
    CHECK(strstr(why, bad[i].why) != NULL);
  }
}

static void table(void) {
  // Per expert: 2 * 4096 * 768 codes; 3 bits = 589,824 words; scales and
  // biases 4 * 4096 * 768 / 128 = 98,304 BF16 values.
  CHECK(ncm_expert_code_words(&nemochonk, 3) == 589824u);
  CHECK(ncm_expert_code_words(&nemochonk, 2) == 393216u);
  CHECK(ncm_expert_scale_values(&nemochonk) == 98304u);
  uint8_t bits[512];
  for (int e = 0; e < 512; ++e)
    bits[e] = (uint8_t)(2 + e % 3);
  static uint32_t t[512 * NCM_RECORD];
  uint64_t words = 0, values = 0;
  CHECK(ncm_expert_table(&nemochonk, bits, t, &words, &values) == 0);
  CHECK(t[0] == 2 && t[1] == 0 && t[2] == 0 && t[3] == 196608 &&
        t[4] == 49152);
  CHECK(t[5] == 3 && t[6] == 393216 && t[7] == 98304 &&
        t[8] == 393216 + 294912 && t[9] == 98304 + 49152);
  CHECK(t[10] == 4 && t[11] == 393216 + 589824);
  // 171 two-bit, 171 three-bit and 170 four-bit experts.
  CHECK(words == 171ull * 393216 + 171ull * 589824 + 170ull * 786432);
  CHECK(values == 512ull * 98304);
  // Every record's code offset is a multiple of four words (16 bytes).
  for (int e = 0; e < 512; ++e)
    CHECK(t[e * NCM_RECORD + 1] % 4 == 0 && t[e * NCM_RECORD + 3] % 4 == 0);
  bits[7] = 5;
  CHECK(ncm_expert_table(&nemochonk, bits, t, &words, &values) == -1);
}

static void sizes(void) {
  CHECK(ncm_pad_rows(1) == 16 && ncm_pad_rows(16) == 16 &&
        ncm_pad_rows(17) == 32);
  // 160 rows: 1,600 slots over at most 512 experts.
  CHECK(ncm_grouped_rows(&nemochonk, 160) == (100 + 512) * 16);
  CHECK(ncm_grouped_runs(&nemochonk, 160) == 25 + 512);
  CHECK(ncm_grouped_rows(&nemochonk, 1) == (1 + 10) * 16);
  CHECK(ncm_grouped_runs(&nemochonk, 1) == 1 + 10);
  ncm_scratch_bytes d = ncm_scratch_size(&nemochonk, 4, NCM_DECODE);
  CHECK(d.mid == 40u * 4096u * 4u && d.y == 40u * 768u * 4u);
  CHECK(d.logits == 4u * 512u * 4u && d.ids == 160u && d.wts == 160u);
  CHECK(d.sc == 16u * 3072u * 2u && d.packed == 0 && d.pos == 0 && d.runs == 0);
  ncm_scratch_bytes p = ncm_scratch_size(&nemochonk, 160, NCM_PREFILL);
  CHECK(p.mid == (uint64_t)612 * 16 * 4096 * 2);
  CHECK(p.y == (uint64_t)612 * 16 * 768 * 4);
  CHECK(p.packed == (uint64_t)612 * 16 * 768 * 2);
  CHECK(p.pos == 1600u * 4u && p.runs == (1u + 2u * 537u) * 4u);
  CHECK(p.sh_mid == 160u * 4096u * 2u);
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
  static char src[1 << 17];
  size_t n = fread(src, 1, sizeof src - 1, f);
  fclose(f);
  src[n] = 0;
  CHECK(n < sizeof src - 1);
  uint32_t count = 0;
  const qd_signature *sig = ncm_ops_signatures(&count);
  CHECK(count == 18);
  unsigned kernels = 0;
  // The MXFP4 helpers also serve kernels registered by expert_layer.c.
  for (const char *p = src; (p = strstr(p, "kernel void ncm_")); p += 12)
    ++kernels;
  CHECK(kernels == count);
  for (uint32_t i = 0; i < count; ++i) {
    unsigned slots = 0, writes = 0;
    CHECK(parse_kernel(src, sig[i].name, &slots, &writes) == 0);
    if (slots != sig[i].count || writes != sig[i].writes)
      fprintf(stderr, "%s: table %u/%#x, source %u/%#x\n", sig[i].name,
              sig[i].count, sig[i].writes, slots, writes);
    CHECK(slots == sig[i].count && writes == sig[i].writes);
  }
  CHECK(!qd_lookup("ncm_route"));
  CHECK(ncm_ops_register() == 0 && ncm_ops_register() == 0);
  uint32_t listed = 0;
  const char *const *names = ncm_ops_kernels(&listed);
  for (uint32_t i = 0; i < listed; ++i)
    CHECK(qd_lookup(names[i]) != NULL);
}

enum { MAX_OPS = 32 };
static qd_op ops[MAX_OPS];
static char error[160];

static qd_graph graph(void) {
  memset(ops, 0, sizeof ops);
  error[0] = 0;
  qd_graph g = {ops, 0, MAX_OPS, 0, error, sizeof error};
  return g;
}

static const ncm_weights weights = {
    .gate = {10, 11, 12, 8, 64}, .router_bias = 13,
    .down = {14, 15, 16, 4, 64}, .up = {17, 18, 19, 4, 64},
    .shared_w1 = {20, 21, 22, 4, 64}, .shared_w2 = {23, 24, 25, 4, 64},
    .latent_norm = 26, .sc_read = 27, .ffn_read = 28, .sc_norm = 29,
    .ffn_norm = 30, .table = 31, .codes = 32, .scales = 33};
static const ncm_scratch scratch = {40, 41, 42, 43, 44, 45, 46, 47,
                                    48, 49, 50, 51, 52, 53, 54};

static void check_kernels(const qd_graph *g, const char *const *order,
                          uint32_t n) {
  CHECK(g->count == n);
  for (uint32_t i = 0; i < g->count && i < n; ++i) {
    if (strcmp(ops[i].kernel, order[i]))
      fprintf(stderr, "op %u: %s, want %s\n", i, ops[i].kernel, order[i]);
    CHECK(!strcmp(ops[i].kernel, order[i]));
    const qd_signature *s = qd_lookup(ops[i].kernel);
    CHECK(s && s->count == ops[i].count);
  }
}

static void decode(void) {
  qd_graph g = graph();
  CHECK(ncm_emit_block(&g, &nemochonk, &weights, &scratch, 1, 2, 3, 4,
                       NCM_DECODE) == 0);
  const char *order[] = {
      "ncm_read_norm",     "ncm_read_norm",     "ncm_router_logits",
      "ncm_route",         "q35_affine_linear", "ncm_expert_up",
      "ncm_expert_down",   "ncm_combine_norm",  "q35_affine_linear",
      "q35_affine_linear", "ncm_act",           "q35_affine_linear",
      "ncm_add"};
  check_kernels(&g, order, NCM_OPS_DECODE);
  // Shortcut reader on the block input, the FFN reader after the mixer.
  CHECK(ops[0].buffers[0] == 1 && ops[0].buffers[1] == 27 &&
        ops[0].buffers[2] == 29 && ops[0].buffers[3] == 40);
  CHECK(ops[1].buffers[0] == 2 && ops[1].buffers[1] == 28 &&
        ops[1].buffers[3] == 41);
  CHECK(ops[0].params[0] == 3072 && ops[0].params[1] == 3 &&
        ops[0].groups[1] == 4 && ops[0].width == 256);
  CHECK(ops[2].groups[0] == 64 && ops[2].groups[1] == 1 &&
        ops[2].params[3] == 8 && ops[2].buffers[0] == 40);
  float f;
  memcpy(&f, &ops[3].params[2], sizeof f);
  CHECK(ops[3].params[0] == 512 && ops[3].params[1] == 10 && f == 3.16f &&
        ops[3].width == 512 && ops[3].groups[1] == 4);
  CHECK(ops[4].buffers[0] == 40 && ops[4].buffers[4] == 45 &&
        ops[4].params[0] == 3072 && ops[4].params[1] == 768);
  CHECK(ops[5].groups[0] == 256 && ops[5].groups[1] == 40 &&
        ops[5].buffers[5] == 46);
  memcpy(&f, &ops[5].params[1], sizeof f);
  CHECK(f == 16.0f && ops[5].params[2] == 768 && ops[5].params[3] == 4096);
  CHECK(ops[6].groups[0] == 192 && ops[6].groups[1] == 40 &&
        ops[6].buffers[0] == 46 && ops[6].buffers[5] == 47);
  CHECK(ops[7].params[3] == 0 && ops[7].buffers[0] == 47 &&
        ops[7].buffers[4] == 48);
  CHECK(ops[8].buffers[0] == 48 && ops[8].params[0] == 768 &&
        ops[8].params[1] == 3072 && ops[8].buffers[4] == 49);
  CHECK(ops[9].buffers[0] == 41 && ops[9].buffers[4] == 50);
  CHECK(ops[10].params[0] == 4 * 4096);
  CHECK(ops[11].buffers[0] == 50 && ops[11].buffers[4] == 51);
  CHECK(ops[12].buffers[0] == 49 && ops[12].buffers[1] == 51 &&
        ops[12].buffers[2] == 3 && ops[12].params[0] == 4 * 3072);
  uint8_t plan[MAX_OPS];
  CHECK(qd_plan_ops(ops, g.count, plan) == 0);
  // The routed chain is serial (the latent down projection needs only the
  // shortcut input, so it may share the route's interval).
  for (uint32_t i = 3; i <= 8; ++i)
    CHECK(plan[i] || i == 4);
  CHECK(plan[12]);
}

static void prefill(void) {
  qd_graph g = graph();
  CHECK(ncm_emit_block(&g, &nemochonk, &weights, &scratch, 1, 2, 3, 100,
                       NCM_PREFILL) == 0);
  const char *order[] = {
      "ncm_read_norm",    "ncm_read_norm",    "ncm_router_logits",
      "ncm_route",        "affine_staged_q4", "ncm_plan",
      "ncm_pack",         "ncm_expert_mm",    "ncm_expert_mm",
      "ncm_combine_norm", "affine_staged_q4", "affine_staged_q4",
      "ncm_act",          "affine_staged_q4", "ncm_add"};
  check_kernels(&g, order, NCM_OPS_PREFILL);
  CHECK(ops[2].groups[1] == 13);
  // Staged projections cover 112 padded rows in 64-row tiles.
  CHECK(ops[4].params[2] == 112 && ops[4].groups[0] == 12 &&
        ops[4].groups[1] == 2 && ops[4].params[4] == 0 && ops[4].params[5] == 1);
  CHECK(ops[5].params[0] == 1000 && ops[5].params[1] == 512 &&
        ops[5].width == 512 && ops[5].buffers[1] == 52 &&
        ops[5].buffers[2] == 53);
  CHECK(ops[6].groups[0] == 1000 && ops[6].buffers[2] == 54);
  uint32_t bound = ncm_grouped_runs(&nemochonk, 100);
  CHECK(bound == 16 + 512);
  CHECK(ops[7].params[0] == 768 && ops[7].params[1] == 4096 &&
        ops[7].params[2] == 0 && ops[7].groups[0] == 64 &&
        ops[7].groups[1] == bound && ops[7].buffers[0] == 54 &&
        ops[7].buffers[5] == 46);
  CHECK(ops[8].params[0] == 4096 && ops[8].params[1] == 768 &&
        ops[8].params[2] == 1 && ops[8].groups[0] == 12 &&
        ops[8].buffers[0] == 46 && ops[8].buffers[5] == 47);
  CHECK(ops[9].params[3] == 1 && ops[9].buffers[2] == 52);
  CHECK(ops[12].params[0] == 112 * 4096);
  uint8_t plan[MAX_OPS];
  CHECK(qd_plan_ops(ops, g.count, plan) == 0);
  for (uint32_t i = 3; i <= 10; ++i) {
    if (i == 4)
      continue;
    if (!plan[i])
      fprintf(stderr, "no barrier before op %u (%s)\n", i, ops[i].kernel);
    CHECK(plan[i]);
  }

  // Router weights at four bits; one-row prefill still groups.
  ncm_weights w4 = weights;
  w4.gate.bits = 4;
  g = graph();
  CHECK(ncm_emit_block(&g, &nemochonk, &w4, &scratch, 1, 2, 3, 1,
                       NCM_PREFILL) == 0);
  CHECK(g.count == NCM_OPS_PREFILL && ops[2].params[3] == 4);

  // Refusals leave the graph failed with a reason.
  g = graph();
  CHECK(ncm_emit_block(&g, &nemochonk, &weights, &scratch, 1, 2, 3, 9,
                       NCM_DECODE) == -1);
  CHECK(g.failed && strstr(error, "at most 8"));
  g = graph();
  CHECK(ncm_emit_block(&g, &nemochonk, &weights, &scratch, 1, 2, 3, 0,
                       NCM_PREFILL) == -1);
  g = graph();
  CHECK(ncm_emit_block(&g, &nemochonk, &weights, &scratch, 1, 2, 3, 4, 7) ==
        -1);
  w4 = weights;
  w4.shared_w2.bits = 6;
  g = graph();
  CHECK(ncm_emit_block(&g, &nemochonk, &w4, &scratch, 1, 2, 3, 4,
                       NCM_DECODE) == -1);
  CHECK(strstr(error, "groups of 64"));
}

// An oQ export's block: MXFP4 experts (no table) and a BF16 router. Only the
// router and the two expert steps differ from the packed block.
static void mxfp4(void) {
  static qd_op packed[MAX_OPS];
  ncm_weights w = weights;
  w.gate = (qd_matrix){10, 0, 0, 0, 0};
  w.table = w.codes = w.scales = 0;
  w.up_codes = 60;
  w.up_scales = 61;
  w.down_codes = 62;
  w.down_scales = 63;
  for (int mode = NCM_PREFILL; mode <= NCM_DECODE; ++mode) {
    uint32_t rows = mode == NCM_DECODE ? 4 : 100, up = mode == NCM_DECODE ? 5 : 7;
    qd_graph g = graph();
    CHECK(ncm_emit_block(&g, &nemochonk, &weights, &scratch, 1, 2, 3, rows,
                         (uint32_t)mode) == 0);
    uint32_t count = g.count;
    memcpy(packed, ops, sizeof packed);
    g = graph();
    CHECK(ncm_emit_block(&g, &nemochonk, &w, &scratch, 1, 2, 3, rows,
                         (uint32_t)mode) == 0);
    CHECK(g.count == count);
    for (uint32_t i = 0; i < count; ++i) {
      const qd_signature *s = qd_lookup(ops[i].kernel);
      CHECK(s && s->count == ops[i].count);
      CHECK(!memcmp(ops[i].groups, packed[i].groups, sizeof ops[i].groups) &&
            ops[i].width == packed[i].width);
      if (i != 2 && i != up && i != up + 1) {
        CHECK(!strcmp(ops[i].kernel, packed[i].kernel) &&
              !memcmp(ops[i].buffers, packed[i].buffers, sizeof ops[i].buffers) &&
              !memcmp(ops[i].params, packed[i].params, sizeof ops[i].params));
      }
    }
    CHECK(!strcmp(ops[2].kernel, "ncm_router_logits_bf16") &&
          ops[2].buffers[0] == 40 && ops[2].buffers[1] == 10 &&
          ops[2].buffers[2] == 42 && ops[2].params[2] == rows);
    const char *a = mode == NCM_DECODE ? "ncm_expert_up_mxfp4" : "ncm_expert_mm_mxfp4";
    const char *b = mode == NCM_DECODE ? "ncm_expert_down_mxfp4" : "ncm_expert_mm_mxfp4";
    CHECK(!strcmp(ops[up].kernel, a) && !strcmp(ops[up + 1].kernel, b));
    CHECK(ops[up].buffers[2] == 60 && ops[up].buffers[3] == 61 &&
          ops[up].buffers[4] == 46);
    CHECK(ops[up + 1].buffers[2] == 62 && ops[up + 1].buffers[3] == 63 &&
          ops[up + 1].buffers[4] == 47);
    for (uint32_t i = up; i < up + 2; ++i)
      CHECK(ops[i].buffers[0] == packed[i].buffers[0] &&
            ops[i].buffers[1] == packed[i].buffers[1] &&
            !memcmp(ops[i].params, packed[i].params, sizeof ops[i].params));
  }
}

// The IQ2_S build mixes formats even within one block. The expert kernels
// read one buffer per projection and must carry the correct GGUF type.
static void gguf(void) {
  ncm_weights w = weights;
  w.gate = (qd_matrix){10, 0, 0, 0, 0};
  w.down = (qd_matrix){14, 14, 14, QD_TYPE_GGML + 8, 64};
  w.up = (qd_matrix){17, 17, 17, QD_TYPE_GGML + 8, 64};
  w.shared_w1 = (qd_matrix){20, 20, 20, QD_TYPE_GGML + 21, 64};
  w.shared_w2 = (qd_matrix){23, 23, 23, QD_TYPE_GGML + 23, 64};
  w.table = w.codes = w.scales = 0;
  w.up_codes = 60;
  w.down_codes = 62;
  w.up_ggml = 29;
  w.down_ggml = 22;
  for (uint32_t mode = NCM_PREFILL; mode <= NCM_DECODE; ++mode) {
    int step = mode == NCM_DECODE;
    uint32_t rows = step ? 1 : 100, up = step ? 5 : 7;
    qd_graph g = graph();
    CHECK(ncm_emit_block(&g, &nemochonk, &w, &scratch, 1, 2, 3, rows, mode) == 0);
    CHECK(g.count == (step ? NCM_OPS_DECODE : NCM_OPS_PREFILL));
    if (g.failed || g.count != (step ? NCM_OPS_DECODE : NCM_OPS_PREFILL))
      continue;
    CHECK(!strcmp(ops[2].kernel, "ncm_router_logits_bf16"));
    CHECK(strstr(ops[4].kernel, "q8_0"));
    CHECK(strstr(ops[up + 4].kernel, "iq3_s"));
    CHECK(strstr(ops[up + 6].kernel, "iq4_xs"));
    CHECK(!strcmp(ops[up].kernel, step ? "ncm_expert_up_ggml" : "ncm_expert_mm_ggml"));
    CHECK(!strcmp(ops[up + 1].kernel, step ? "ncm_expert_down_ggml" : "ncm_expert_mm_ggml"));
    CHECK(ops[up].params[4] == 29 && ops[up + 1].params[step ? 2 : 4] == 22);
    CHECK(ops[up].buffers[0] == (step ? scratch.lat : scratch.packed));
    CHECK(ops[up].buffers[2] == 60 && ops[up].buffers[3] == scratch.mid);
    CHECK(ops[up + 1].buffers[2] == 62 && ops[up + 1].buffers[3] == scratch.y);
    CHECK(ops[up].groups[0] == (step ? 256u : 64u));
    CHECK(ops[up + 1].groups[0] == (step ? 192u : 12u));
    uint8_t plan[MAX_OPS];
    CHECK(qd_plan_ops(ops, g.count, plan) == 0 && plan[up + 1] && plan[up + 2]);
    CHECK(!ops[up].params[5] && !ops[up + 1].params[step ? 3 : 5]);
    ncm_weights split = w;
    split.up_stride = 1600000;
    split.down_stride = 1700000;
    g = graph();
    CHECK(ncm_emit_block(&g, &nemochonk, &split, &scratch, 1, 2, 3, rows, mode) == 0);
    CHECK(ops[up].params[5] == split.up_stride);
    CHECK(ops[up + 1].params[step ? 3 : 5] == split.down_stride);
  }
  w.down_ggml = 0;
  qd_graph g = graph();
  CHECK(ncm_emit_block(&g, &nemochonk, &w, &scratch, 1, 2, 3, 1, NCM_DECODE) == -1);
  CHECK(g.failed && strstr(error, "GGUF expert"));
  w.down_ggml = 22;
  ncm_dims large = nemochonk;
  large.hidden = 16384; // 512 * 16384 * 768 exceeds the packed kernel's 32-bit index.
  g = graph();
  CHECK(ncm_emit_block(&g, &large, &w, &scratch, 1, 2, 3, 100, NCM_PREFILL) == -1);
  CHECK(g.failed && strstr(error, "GGUF expert"));
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s src/nemochonk_moe.metal\n", argv[0]);
    return 2;
  }
  dims();
  table();
  sizes();
  signatures(argv[1]);
  decode();
  prefill();
  mxfp4();
  gguf();
  if (failures) {
    fprintf(stderr, "nemochonk MoE unit test: %d failures\n", failures);
    return 1;
  }
  printf("nemochonk MoE unit test: dims, table, sizes, signatures and op "
         "lists pass\n");
  return 0;
}
