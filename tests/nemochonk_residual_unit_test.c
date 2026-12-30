// Model-free checks of the NemoChonk wide residual emit helpers and block
// assembly (src/nemochonk_residual.c): the supported dimensions, sizes, the
// signature table against src/nemochonk_residual.metal, the residual ops and
// the op lists of every block shape (GDP or attention, then nothing, a dense
// FFN or a MoE) in prefill, decode and capture, with their stream wiring and
// barriers. No GPU.
//
// Usage: build/nemochonk_residual_unit_test src/nemochonk_residual.metal
#include "../src/nemochonk_residual.h"
#include "../src/checkpoint.h"
#include "../src/gguf.h"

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

static const ncr_dims res = {3072, 3, 12288, 0.1f, 1e-5f, 16.0f};
static const ncr_model_dims model = {
    {3072, 3, 12288, 0.1f, 1e-5f, 16.0f},
    {24, 128, 64, 3, 4, 3072, 1e-5f},
    {16, 256, 1, 4, 128, 2048, 3072, 1e-6f},
    {3072, 768, 4096, 4096, 512, 10, 3, 3.16f, 16.0f, 1e-5f},
};

static void dims(void) {
  char why[128] = "";
  CHECK(ncr_dims_check(&res, why, sizeof why) == 0);
  struct {
    ncr_dims d;
    const char *why;
  } bad[] = {
      {{0, 3, 12288, 0.1f, 1e-5f, 16.0f}, "zero"},
      {{3000, 3, 12288, 0.1f, 1e-5f, 16.0f}, "multiple of 64"},
      {{3072, 0, 12288, 0.1f, 1e-5f, 16.0f}, "streams"},
      {{3072, 5, 12288, 0.1f, 1e-5f, 16.0f}, "streams"},
      {{3072, 3, 12000, 0.1f, 1e-5f, 16.0f}, "dense"},
      {{3072, 3, 12288, 1.5f, 1e-5f, 16.0f}, "max_forget"},
      {{3072, 3, 12288, -0.1f, 1e-5f, 16.0f}, "max_forget"},
      {{3072, 3, 12288, 0.1f, 0.0f, 16.0f}, "positive"},
      {{3072, 3, 12288, 0.1f, 1e-5f, 0.0f}, "positive"},
  };
  for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
    why[0] = 0;
    CHECK(ncr_dims_check(&bad[i].d, why, sizeof why) == -1);
    if (!strstr(why, bad[i].why))
      fprintf(stderr, "case %zu: %s\n", i, why);
    CHECK(strstr(why, bad[i].why) != NULL);
  }
}

static void sizes(void) {
  CHECK(ncr_pad_rows(1) == 16 && ncr_pad_rows(16) == 16 &&
        ncr_pad_rows(17) == 32);
  CHECK(ncr_stream_bytes(&res, 1) == 3u * 3072u * 4u);
  ncr_scratch_bytes b = ncr_scratch_size(&res, 100);
  CHECK(b.x == 112u * 3072u * 2u && b.mix == 112u * 3072u * 2u);
  CHECK(b.upd == 100u * 3072u * 4u);
  CHECK(b.dense_mid == 112u * 12288u * 2u && b.dense_out == 112u * 3072u * 2u);
  CHECK(b.alt == 100u * 3u * 3072u * 4u);
  // At a 2,048-row chunk: two stream buffers of 72 MiB each.
  CHECK(ncr_stream_bytes(&res, 2048) == 72ull << 20);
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
  const qd_signature *sig = ncr_ops_signatures(&count);
  CHECK(count == 3);
  unsigned kernels = 0;
  for (const char *p = src; (p = strstr(p, "kernel void ")); p += 12)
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
  CHECK(!qd_lookup("ncr_write"));
  CHECK(ncr_ops_register() == 0 && ncr_ops_register() == 0);
  uint32_t listed = 0;
  const char *const *names = ncr_ops_kernels(&listed);
  for (uint32_t i = 0; i < listed; ++i)
    CHECK(qd_lookup(names[i]) != NULL);
  // The block assembly emits the mixers' and the MoE's kernels too.
  CHECK(qd_lookup("ncg_decode") && qd_lookup("nca_attend") &&
        qd_lookup("ncm_route"));
}

enum { MAX_OPS = 64 };
static qd_op ops[MAX_OPS];
static char error[160];

static qd_graph graph(void) {
  memset(ops, 0, sizeof ops);
  error[0] = 0;
  qd_graph g = {ops, 0, MAX_OPS, 0, error, sizeof error};
  return g;
}

static void residual_ops(void) {
  qd_graph g = graph();
  qd_matrix table = {10, 11, 12, 4, 64};
  CHECK(ncr_emit_embed(&g, &res, 1, table, 2, 7) == 0);
  CHECK(g.count == 1 && !strcmp(ops[0].kernel, "ncr_embed"));
  CHECK(ops[0].buffers[0] == 1 && ops[0].buffers[1] == 10 &&
        ops[0].buffers[2] == 11 && ops[0].buffers[3] == 12 &&
        ops[0].buffers[4] == 2);
  CHECK(ops[0].params[0] == 3072 && ops[0].params[1] == 3 &&
        ops[0].params[2] == 4 && ops[0].params[3] == 64);
  CHECK(ops[0].groups[0] == 12 && ops[0].groups[1] == 7 && ops[0].width == 256);

  g = graph();
  CHECK(ncr_emit_write(&g, &res, 3, 4, 1, 5, 6, 7, 9) == 0);
  CHECK(g.count == 1 && !strcmp(ops[0].kernel, "ncr_write"));
  CHECK(ops[0].buffers[0] == 3 && ops[0].buffers[1] == 4 &&
        ops[0].buffers[2] == 5 && ops[0].buffers[3] == 6 &&
        ops[0].buffers[4] == 7);
  float f;
  memcpy(&f, &ops[0].params[3], sizeof f);
  CHECK(ops[0].params[0] == 3072 && ops[0].params[1] == 3 &&
        ops[0].params[2] == 1 && f == 0.1f);
  CHECK(ops[0].groups[0] == 12 && ops[0].groups[1] == 9);
  g = graph();
  CHECK(ncr_emit_write(&g, &res, 3, 4, 0, 5, 6, 3, 9) == 0); // in place
  CHECK(ops[0].params[2] == 0 && ops[0].buffers[4] == 3);

  g = graph();
  CHECK(ncr_emit_readout(&g, &res, 3, 4, 5, 6, 7, 2) == 0);
  CHECK(g.count == 1 && !strcmp(ops[0].kernel, "ncr_readout"));
  CHECK(ops[0].buffers[3] == 7 && ops[0].buffers[4] == 6);
  memcpy(&f, &ops[0].params[2], sizeof f);
  CHECK(ops[0].params[0] == 3072 && ops[0].params[1] == 3 && f == 1e-5f &&
        ops[0].groups[0] == 1 && ops[0].groups[1] == 2);

  g = graph();
  CHECK(ncr_emit_read_norm(&g, &res, 3, 4, 5, 6, 2) == 0);
  CHECK(g.count == 1 && !strcmp(ops[0].kernel, "ncm_read_norm"));
  CHECK(ops[0].params[1] == 3 && ops[0].buffers[3] == 6);

  // The dense FFN: decode and prefill.
  ncr_dense_weights dw = {{20, 21, 22, 4, 64}, {23, 24, 25, 4, 64}};
  g = graph();
  CHECK(ncr_emit_dense(&g, &res, &dw, 30, 31, 32, 3, NCR_DECODE) == 0);
  CHECK(g.count == 3 && !strcmp(ops[0].kernel, "q35_affine_linear") &&
        !strcmp(ops[1].kernel, "ncm_act") &&
        !strcmp(ops[2].kernel, "q35_affine_linear"));
  CHECK(ops[1].params[0] == 3 * 12288);
  g = graph();
  CHECK(ncr_emit_dense(&g, &res, &dw, 30, 31, 32, 100, NCR_PREFILL) == 0);
  CHECK(g.count == 3 && !strcmp(ops[0].kernel, "affine_staged_q4") &&
        !strcmp(ops[2].kernel, "affine_staged_q4"));
  CHECK(ops[0].params[0] == 3072 && ops[0].params[1] == 12288 &&
        ops[0].params[2] == 112 && ops[0].groups[0] == 192 &&
        ops[0].groups[1] == 2 && ops[0].buffers[0] == 30 &&
        ops[0].buffers[4] == 31);
  CHECK(ops[1].params[0] == 112 * 12288);
  CHECK(ops[2].params[0] == 12288 && ops[2].params[1] == 3072 &&
        ops[2].buffers[0] == 31 && ops[2].buffers[4] == 32);

  // Nano GGUF stages BF16 embedding rows and reads both packed projections.
  g = graph();
  qd_matrix bf16 = {10, 10, 10, 0, 0};
  CHECK(ncr_emit_embed(&g, &res, 1, bf16, 2, 7) == 0);
  CHECK(g.count == 1 && !ops[0].params[2] && !ops[0].params[3]);
  g = graph();
  ncr_dense_weights packed = dw;
  packed.w1.bits = packed.w2.bits = QD_TYPE_GGML + QG_TYPE_Q8_0;
  CHECK(ncr_emit_dense(&g, &res, &packed, 30, 31, 32, 100, NCR_PREFILL) == 0);
  CHECK(g.count == 3 && !strcmp(ops[0].kernel, "affine_staged_rows_q8_0") &&
        !strcmp(ops[2].kernel, "affine_staged_rows_q8_0"));

  // Refusals.
  g = graph();
  qd_matrix t6 = {10, 11, 12, 6, 64};
  CHECK(ncr_emit_embed(&g, &res, 1, t6, 2, 7) == -1 && strstr(error, "embedding"));
  g = graph();
  CHECK(ncr_emit_write(&g, &res, 3, 4, 1, 5, 6, 7, 0) == -1 &&
        strstr(error, "no rows"));
  g = graph();
  CHECK(ncr_emit_dense(&g, &res, &dw, 30, 31, 32, 9, NCR_DECODE) == -1 &&
        strstr(error, "at most 8"));
  g = graph();
  CHECK(ncr_emit_dense(&g, &res, &dw, 30, 31, 32, 9, NCR_CAPTURE) == -1 &&
        strstr(error, "decode"));
}

// Buffer handles for one block of each family.
static const ncg_weights gw = {
    {100, 101, 102, 4, 64}, {103, 104, 105, 4, 64}, {106, 107, 108, 4, 64},
    {109, 110, 111, 4, 64}, {112, 113, 114, 8, 64}, {115, 116, 117, 8, 64},
    {118, 119, 120, 4, 64}, 121, 122, 123, 124, {0, 0, 0, 0}};
static const ncg_cache gc = {130, 131, 132, 133, 134};
static const ncg_scratch gs = {140, 141, 142, 143, 144, 145};
static const nca_weights aw = {
    {150, 151, 152, 4, 64}, {153, 154, 155, 4, 64}, {156, 157, 158, 4, 64},
    {159, 160, 161, 4, 64}, {162, 163, 164, 4, 64}, {165, 166, 167, 4, 64},
    {168, 169, 170, 8, 64}, 171, 172, 173, 174, 0, 0};
static const nca_cache ac = {180, 181, 182, 183, 4096};
static const nca_scratch as = {190, 191, 192, 193, 194, 195, 196, 197};
static const ncm_weights mw = {
    .gate = {200, 201, 202, 8, 64}, .router_bias = 203,
    .down = {204, 205, 206, 4, 64}, .up = {207, 208, 209, 4, 64},
    .shared_w1 = {210, 211, 212, 4, 64}, .shared_w2 = {213, 214, 215, 4, 64},
    .latent_norm = 216, .sc_read = 217, .ffn_read = 999, .sc_norm = 218,
    .ffn_norm = 998, .table = 219, .codes = 220, .scales = 221};
static const ncm_scratch ms = {230, 231, 232, 233, 234, 235, 236, 237,
                               238, 239, 240, 241, 242, 243, 244};
static const ncr_dense_weights dw = {{250, 251, 252, 4, 64},
                                     {253, 254, 255, 4, 64}};
static const ncg_scratch *gsp = &gs;
enum { STREAMS = 1, X = 2, MIX = 3, UPD = 4, DMID = 5, DOUT = 6, ALT = 7 };
static const ncr_scratch rs = {X, MIX, UPD, DMID, DOUT, ALT, &gs, &as, &ms};

static ncr_block block(uint32_t mixer, uint32_t ffn) {
  ncr_block b = {mixer, ffn, {20, 21, 22, 23}, {24, 25, 26, 27},
                 &gw,   &gc,  &aw,  &ac,       &mw, &dw};
  return b;
}

static int find(const qd_graph *g, const char *kernel, uint32_t from) {
  for (uint32_t i = from; i < g->count; ++i)
    if (!strcmp(ops[i].kernel, kernel))
      return (int)i;
  return -1;
}

static void barriers(const qd_graph *g) {
  uint8_t plan[MAX_OPS];
  CHECK(qd_plan_ops(ops, g->count, plan) == 0);
  // Every writer waits for the op before it (the update), and the first op
  // after it that touches the streams it wrote waits for it.
  for (uint32_t i = 1; i < g->count; ++i) {
    if (strcmp(ops[i].kernel, "ncr_write"))
      continue;
    CHECK(plan[i]);
    uint32_t dst = ops[i].buffers[4];
    int ordered = 1;
    for (uint32_t j = i + 1; j < g->count; ++j) {
      int touches = 0;
      for (uint32_t s = 0; s < ops[j].count; ++s)
        touches |= ops[j].buffers[s] == dst;
      ordered = 0;
      for (uint32_t k = i + 1; k <= j; ++k)
        ordered |= plan[k];
      if (touches)
        break;
      ordered = 1;
    }
    CHECK(ordered);
  }
}

static void blocks(void) {
  (void)gsp;
  // GDP alone: reader, ten GDP ops, writer in place.
  ncr_block b = block(NCR_MIX_GDP, NCR_FFN_NONE);
  qd_graph g = graph();
  CHECK(ncr_emit_block(&g, &model, &b, &rs, STREAMS, 0, 100, NCR_PREFILL) == 0);
  CHECK(g.count == ncr_block_ops(&model, &b, 0, 100, NCR_PREFILL));
  CHECK(g.count == 2 + NCG_OPS_PER_BLOCK);
  CHECK(!strcmp(ops[0].kernel, "ncm_read_norm") && ops[0].buffers[0] == STREAMS &&
        ops[0].buffers[1] == 20 && ops[0].buffers[2] == 21 &&
        ops[0].buffers[3] == X);
  // 100 rows: the GDP projections take the many-row kernel (same bits).
  CHECK(!strcmp(ops[1].kernel, "q35_affine_rows_q4") && ops[1].buffers[0] == X);
  CHECK(find(&g, "ncg_prefill", 0) > 0 && find(&g, "ncg_decode", 0) < 0);
  uint32_t w = g.count - 1;
  CHECK(!strcmp(ops[w].kernel, "ncr_write") && ops[w].buffers[0] == STREAMS &&
        ops[w].buffers[1] == MIX && ops[w].buffers[2] == 22 &&
        ops[w].buffers[3] == 23 && ops[w].buffers[4] == STREAMS &&
        ops[w].params[2] == 0);
  int wo_writes_mix = 0; // wo writes the mixer output
  for (uint32_t s = 0; s < ops[w - 1].count; ++s)
    wo_writes_mix |= ops[w - 1].buffers[s] == MIX;
  CHECK(wo_writes_mix);
  barriers(&g);

  // GDP then a dense FFN, decode with capture.
  b = block(NCR_MIX_GDP, NCR_FFN_DENSE);
  g = graph();
  CHECK(ncr_emit_block(&g, &model, &b, &rs, STREAMS, 40, 4,
                       NCR_DECODE | NCR_CAPTURE) == 0);
  CHECK(g.count == ncr_block_ops(&model, &b, 40, 4, NCR_DECODE) &&
        g.count == 2 + NCG_OPS_PER_BLOCK + 5);
  int dec = find(&g, "ncg_decode", 0);
  CHECK(dec > 0 && ops[dec].buffers[7] == 132 && ops[dec].params[6] == 1);
  int conv = find(&g, "ncg_conv", 0);
  CHECK(conv > 0 && ops[conv].buffers[5] == 133);
  int w1 = find(&g, "ncr_write", 0), w2 = find(&g, "ncr_write", (uint32_t)w1 + 1);
  CHECK(w1 > 0 && w2 == (int)g.count - 1);
  CHECK(ops[w1].buffers[4] == STREAMS && ops[w2].buffers[0] == STREAMS &&
        ops[w2].buffers[4] == STREAMS);
  CHECK(!strcmp(ops[w1 + 1].kernel, "ncm_read_norm") &&
        ops[w1 + 1].buffers[0] == STREAMS && ops[w1 + 1].buffers[1] == 24 &&
        ops[w1 + 1].buffers[2] == 25 && ops[w1 + 1].buffers[3] == X);
  CHECK(!strcmp(ops[w1 + 2].kernel, "q35_affine_linear") &&
        !strcmp(ops[w1 + 3].kernel, "ncm_act") &&
        ops[w1 + 3].params[0] == 4 * 12288);
  CHECK(ops[w2].buffers[1] == DOUT && ops[w2].params[2] == 0 &&
        ops[w2].buffers[2] == 26 && ops[w2].buffers[3] == 27);
  barriers(&g);

  // Attention then MoE, prefill: the mixer writes the second stream buffer,
  // the MoE reads both and writes back.
  b = block(NCR_MIX_ATTN, NCR_FFN_MOE);
  g = graph();
  CHECK(ncr_emit_block(&g, &model, &b, &rs, STREAMS, 0, 100, NCR_PREFILL) == 0);
  CHECK(g.count == ncr_block_ops(&model, &b, 0, 100, NCR_PREFILL) &&
        g.count == 2 + NCA_OPS_DENSE + NCM_OPS_PREFILL + 1);
  w1 = find(&g, "ncr_write", 0);
  w2 = find(&g, "ncr_write", (uint32_t)w1 + 1);
  CHECK(w1 == 1 + NCA_OPS_DENSE && w2 == (int)g.count - 1);
  CHECK(ops[w1].buffers[0] == STREAMS && ops[w1].buffers[4] == ALT);
  int sc = w1 + 1, ff = w1 + 2;
  CHECK(!strcmp(ops[sc].kernel, "ncm_read_norm") && ops[sc].buffers[0] == STREAMS &&
        ops[sc].buffers[1] == 217 && ops[sc].buffers[2] == 218);
  CHECK(!strcmp(ops[ff].kernel, "ncm_read_norm") && ops[ff].buffers[0] == ALT &&
        ops[ff].buffers[1] == 24 && ops[ff].buffers[2] == 25);
  CHECK(!strcmp(ops[w2 - 1].kernel, "ncm_add") && ops[w2 - 1].buffers[2] == UPD);
  CHECK(ops[w2].buffers[0] == ALT && ops[w2].buffers[1] == UPD &&
        ops[w2].params[2] == 1 && ops[w2].buffers[4] == STREAMS &&
        ops[w2].buffers[2] == 26 && ops[w2].buffers[3] == 27);
  CHECK(find(&g, "nca_select", 0) < 0 && find(&g, "nca_attend_tiled", 0) > 0); // dense below topk
  barriers(&g);

  // Past the indexer threshold the attention block takes the sparse path.
  g = graph();
  CHECK(ncr_emit_block(&g, &model, &b, &rs, STREAMS, 3000, 1, NCR_DECODE) == 0);
  CHECK(g.count == ncr_block_ops(&model, &b, 3000, 1, NCR_DECODE) &&
        g.count == 2 + NCA_OPS_SPARSE + NCM_OPS_DECODE + 1);
  CHECK(find(&g, "nca_select", 0) > 0 && find(&g, "nca_attend_tiled", 0) > 0 &&
        find(&g, "ncm_expert_up", 0) > 0);

  // GDP then MoE, decode.
  b = block(NCR_MIX_GDP, NCR_FFN_MOE);
  g = graph();
  CHECK(ncr_emit_block(&g, &model, &b, &rs, STREAMS, 7, 1, NCR_DECODE) == 0);
  CHECK(g.count == 2 + NCG_OPS_PER_BLOCK + NCM_OPS_DECODE + 1);
  w1 = find(&g, "ncr_write", 0);
  CHECK(ops[w1].buffers[4] == ALT && ops[g.count - 1].buffers[4] == STREAMS);
  barriers(&g);

  // Refusals.
  b = block(NCR_MIX_GDP, NCR_FFN_MOE);
  g = graph();
  CHECK(ncr_emit_block(&g, &model, &b, &rs, STREAMS, 0, 9, NCR_DECODE) == -1 &&
        strstr(error, "at most 8"));
  g = graph();
  CHECK(ncr_emit_block(&g, &model, &b, &rs, STREAMS, 0, 9, NCR_CAPTURE) == -1);
  b.moe = NULL;
  g = graph();
  CHECK(ncr_emit_block(&g, &model, &b, &rs, STREAMS, 0, 1, NCR_DECODE) == -1 &&
        strstr(error, "MoE block without"));
  b = block(7, NCR_FFN_NONE);
  g = graph();
  CHECK(ncr_emit_block(&g, &model, &b, &rs, STREAMS, 0, 1, NCR_DECODE) == -1 &&
        strstr(error, "mixer"));
  CHECK(ncr_block_ops(&model, &b, 0, 1, NCR_DECODE) == 0);
  b = block(NCR_MIX_ATTN, 9);
  g = graph();
  CHECK(ncr_emit_block(&g, &model, &b, &rs, STREAMS, 0, 1, NCR_DECODE) == -1 &&
        strstr(error, "FFN"));
  ncr_model_dims wrong = model;
  wrong.moe.streams = 2;
  b = block(NCR_MIX_GDP, NCR_FFN_MOE);
  g = graph();
  CHECK(ncr_emit_block(&g, &wrong, &b, &rs, STREAMS, 0, 1, NCR_DECODE) == -1 &&
        strstr(error, "streams"));
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s src/nemochonk_residual.metal\n", argv[0]);
    return 2;
  }
  dims();
  sizes();
  signatures(argv[1]);
  residual_ops();
  blocks();
  if (failures) {
    fprintf(stderr, "nemochonk residual unit test: %d failures\n", failures);
    return 1;
  }
  printf("nemochonk residual unit test: dims, sizes, signatures, residual ops "
         "and block op lists pass\n");
  return 0;
}
