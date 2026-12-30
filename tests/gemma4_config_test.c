// CPU-only tests of Gemma 4's config parser and checkpoint binder: the 12B
// Unified, 26B-A4B MoE, 31B Dense, E2B and E4B layouts in every matrix format, and what
// a file that Quench cannot read is told.
#include "../src/gemma4_table.h"
#include "../src/gguf.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
  const char *type, *text;
  uint32_t hidden, ff, layers, heads, kv, global_kv, tensors;
  int moe;
  // E2B and E4B: layers without a cache, how often a full layer comes, whether
  // the feed-forward of the former is twice as wide.
  uint32_t shared, period;
  int wide;
} release;

// tensors counts a file whose matrices are all quantized.
static const release dense12 = {"gemma4_unified", "gemma4_unified_text", 3840, 15360, 48,
                                16, 8, 1, 1324, 0, 0, 0, 0};
static const release moe26 = {"gemma4", "gemma4_text", 2816, 2112, 30, 16, 8, 2, 1339, 1, 0, 0, 0};
static const release dense31 = {"gemma4", "gemma4_text", 5376, 21504, 60, 32, 16, 4, 1654, 0, 0, 0, 0};

static const release e2b = {"gemma4", "gemma4_text", 1536, 6144, 35, 8, 1, 1,
                            1096, 0, 20, 5, 1};
static const release e4b = {"gemma4", "gemma4_text", 2560, 10240, 42, 8, 2, 2,
                            1355, 0, 18, 6, 0};

static int is_full(const release *r, uint32_t i) {
  uint32_t period = r->period ? r->period : 6;
  return i % period == period - 1;
}

static char dir[64], error[512];

static unsigned positions = 262144;

static void write_config(const release *r, const char *quantization, unsigned window) {
  char path[128];
  snprintf(path, sizeof path, "%s/config.json", dir);
  FILE *f = fopen(path, "wb");
  assert(f);
  fprintf(f, "{\"model_type\":\"%s\",", r->type);
  if (quantization)
    fprintf(f, "\"quantization\":%s,", quantization);
  fprintf(f,
          "\"text_config\":{\"model_type\":\"%s\","
          "\"hidden_size\":%u,\"intermediate_size\":%u,\"vocab_size\":262144,"
          "\"num_hidden_layers\":%u,\"num_attention_heads\":%u,"
          "\"num_key_value_heads\":%u,"
          "\"head_dim\":256,\"global_head_dim\":512,\"sliding_window\":%u,"
          "\"num_kv_shared_layers\":%u,\"hidden_size_per_layer_input\":%u,"
          "\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,"
          "\"max_position_embeddings\":%u,\"tie_word_embeddings\":true,"
          "\"attention_k_eq_v\":%s,\"enable_moe_block\":%s,",
          r->text, r->hidden, r->ff, r->layers, r->heads, r->kv, window, r->shared,
          r->shared ? 256 : 0, positions, r->shared ? "false" : "true", r->moe ? "true" : "false");
  if (r->shared) // as the releases write them
    fprintf(f, "\"num_global_key_value_heads\":null,\"vocab_size_per_layer_input\":262144,%s",
            r->moe ? "" : "\"num_experts\":null,\"top_k_experts\":null,");
  else
    fprintf(f, "\"num_global_key_value_heads\":%u,", r->global_kv);
  if (r->moe)
    fprintf(f, "\"num_experts\":128,\"top_k_experts\":8,\"moe_intermediate_size\":704,");
  fprintf(f, "\"attention_bias\":false,\"use_double_wide_mlp\":%s,"
             "\"hidden_activation\":\"gelu_pytorch_tanh\","
             "\"rope_parameters\":{\"sliding_attention\":{\"rope_type\":\"default\","
             "\"rope_theta\":10000},\"full_attention\":{\"rope_type\":\"proportional\","
             "\"rope_theta\":1000000,\"partial_rotary_factor\":0.25}},\"layer_types\":[",
          r->wide ? "true" : "false");
  for (uint32_t i = 0; i < r->layers; i++)
    fprintf(f, "%s\"%s\"", i ? "," : "", is_full(r, i) ? "full_attention" : "sliding_attention");
  fprintf(f, "]}}");
  assert(!fclose(f));
}

static gemma4_config parse(const release *r, const char *quantization) {
  gemma4_config c;
  write_config(r, quantization, r->shared ? 512 : 1024);
  if (gemma4_parse_config(dir, &c, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    abort();
  }
  return c;
}

static void refuses(const release *r, const char *quantization, const char *first,
                    const char *second) {
  gemma4_config c;
  write_config(r, quantization, 1024);
  error[0] = 0;
  assert(gemma4_parse_config(dir, &c, error, sizeof error) == -1);
  if (!strstr(error, first) || !strstr(error, second)) {
    fprintf(stderr, "'%s' has no '%s' or no '%s'\n", error, first, second);
    abort();
  }
}

// "quantization" with bits for every module and the given entry for each
// layer's modules, whose %u is the layer.
static char *with_entries(unsigned bits, unsigned layers, const char *entries) {
  static char text[1 << 16];
  size_t n = (size_t)snprintf(text, sizeof text,
                              "{\"group_size\":64,\"bits\":%u,\"mode\":\"affine\"", bits);
  for (unsigned i = 0; i < layers; i++) {
    text[n++] = ',';
    for (const char *p = entries; *p; p++)
      if (*p == '#')
        n += (size_t)snprintf(text + n, sizeof text - n, "language_model.model.layers.%u", i);
      else
        text[n++] = *p;
    assert(n < sizeof text - 2);
  }
  memcpy(text + n, "}", 2);
  return text;
}

// The same text with an entry for the embedding.
static char *with_embed(char *text) {
  strcpy(strrchr(text, '}'), ",\"language_model.model.embed_tokens\":{\"bits\":4}}");
  return text;
}

// The tensors of a file, laid out here without the binder's help.
typedef struct {
  gemma4_tensor_ref refs[2048];
  char names[2048][112];
  uint32_t count;
} file;

static void add(file *f, const char *name, uint8_t dtype, uint32_t rank, uint64_t rows,
                uint64_t cols, uint64_t depth) {
  uint32_t i = f->count++;
  assert(i < sizeof f->refs / sizeof *f->refs);
  snprintf(f->names[i], sizeof f->names[i], "%s", name);
  uint64_t width = dtype == QD_TYPE_U32 ? 4 : 2;
  f->refs[i] = (gemma4_tensor_ref){.name = f->names[i],
                                   .rows = rows,
                                   .cols = rank > 1 ? cols : 0,
                                   .bytes = rows * (rank > 1 ? cols : 1) *
                                            (rank > 2 ? depth : 1) * width,
                                   .rank = rank,
                                   .handle = i + 1,
                                   .dtype = dtype};
}

static void add_matrix(file *f, const char *module, uint32_t experts, uint32_t k, uint32_t n,
                       uint32_t bits) {
  static const char *const parts[] = {".biases", ".scales", ".weight"};
  if (bits >= QD_TYPE_GGML) { // one tensor of a GGUF file
    char name[112];
    snprintf(name, sizeof name, "%s.weight", module);
    add(f, name, (uint8_t)bits, experts ? 3 : 2, experts ? experts : n, experts ? n : k, k);
    assert(!qg_tensor_bytes(bits - (uint32_t)QD_TYPE_GGML, 1,
                            (const uint64_t[]){(uint64_t)(experts ? experts : 1) * n * k}, NULL,
                            &f->refs[f->count - 1].bytes));
    return;
  }
  for (int i = 0; i < 3; i++) {
    char name[112];
    uint64_t columns = i == 2 ? (uint64_t)k * bits / 32 : k / 64;
    uint8_t dtype = i == 2 ? QD_TYPE_U32 : QD_TYPE_BF16;
    snprintf(name, sizeof name, "%s%s", module, parts[i]);
    if (bits && experts)
      add(f, name, dtype, 3, experts, n, columns);
    else if (bits)
      add(f, name, dtype, 2, n, columns, 0);
    else if (i == 2)
      add(f, name, QD_TYPE_BF16, 2, n, k, 0);
  }
}

// A layout with every tensor the file holds, or without the table of per-layer
// inputs, which the engine does not bind.
static int table = 1;
static file *layout(const release *r, const gemma4_config *c, int plain_router) {
  static const char *const vectors[] = {
      "input_layernorm.weight", "post_attention_layernorm.weight",
      "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
      "pre_feedforward_layernorm_2.weight", "post_feedforward_layernorm_1.weight",
      "post_feedforward_layernorm_2.weight", "router.scale"};
  file *f = calloc(1, sizeof *f);
  assert(f);
  uint32_t H = r->hidden;
  add_matrix(f, "language_model.model.embed_tokens", 0, H, 262144, c->embed.bits);
  add(f, "language_model.model.norm.weight", QD_TYPE_BF16, 1, H, 0, 0);
  if (r->shared) {
    uint32_t width = r->layers * 256;
    add_matrix(f, "language_model.model.per_layer_model_projection", 0, H, width,
               c->input_proj.bits);
    add(f, "language_model.model.per_layer_projection_norm.weight", QD_TYPE_BF16, 1, 256, 0, 0);
    if (table)
      add_matrix(f, "language_model.model.embed_tokens_per_layer", 0, width, 262144,
                 c->input_table.bits);
  }
  for (uint32_t i = 0; i < r->layers; i++) {
    int global = is_full(r, i), owner = i + r->shared < r->layers;
    uint32_t FF = r->wide && !owner ? 2 * r->ff : r->ff;
    uint32_t d = global ? 512 : 256, kv = global ? r->global_kv : r->kv;
    const struct {
      int which;
      const char *name;
      uint32_t experts, k, n;
    } matrices[] = {
        {GEMMA4_Q, "self_attn.q_proj", 0, H, d * r->heads},
        {GEMMA4_K, "self_attn.k_proj", 0, H, d * kv},
        {GEMMA4_V, "self_attn.v_proj", 0, H, d * kv},
        {GEMMA4_O, "self_attn.o_proj", 0, d * r->heads, H},
        {GEMMA4_GATE, "mlp.gate_proj", 0, H, FF},
        {GEMMA4_UP, "mlp.up_proj", 0, H, FF},
        {GEMMA4_DOWN, "mlp.down_proj", 0, FF, H},
        {GEMMA4_ROUTER, "router.proj", 0, H, 128},
        {GEMMA4_EXPERT_GATE, "experts.switch_glu.gate_proj", 128, H, 704},
        {GEMMA4_EXPERT_UP, "experts.switch_glu.up_proj", 128, H, 704},
        {GEMMA4_EXPERT_DOWN, "experts.switch_glu.down_proj", 128, 704, H},
    };
    char name[112];
    for (int m = 0; m < (r->moe ? GEMMA4_MATRICES : GEMMA4_ROUTER); m++) {
      if (matrices[m].which == GEMMA4_V && global && !r->shared)
        continue;
      if ((matrices[m].which == GEMMA4_K || matrices[m].which == GEMMA4_V) && !owner)
        continue;
      snprintf(name, sizeof name, "language_model.model.layers.%u.%s", i, matrices[m].name);
      int plain = matrices[m].which == GEMMA4_ROUTER && plain_router;
      add_matrix(f, name, matrices[m].experts, matrices[m].k, matrices[m].n,
                 plain ? 0 : c->formats[i][matrices[m].which].bits);
    }
    for (int v = 0; v < (r->moe ? 8 : 4); v++) {
      snprintf(name, sizeof name, "language_model.model.layers.%u.%s", i, vectors[v]);
      add(f, name, QD_TYPE_BF16, 1, H, 0, 0);
    }
    if (r->moe) {
      snprintf(name, sizeof name, "language_model.model.layers.%u.router.per_expert_scale", i);
      add(f, name, QD_TYPE_BF16, 1, 128, 0, 0);
    }
    snprintf(name, sizeof name, "language_model.model.layers.%u.self_attn.q_norm.weight", i);
    add(f, name, QD_TYPE_BF16, 1, d, 0, 0);
    snprintf(name, sizeof name, "language_model.model.layers.%u.self_attn.k_norm.weight", i);
    if (owner)
      add(f, name, QD_TYPE_BF16, 1, d, 0, 0);
    if (r->shared) {
      snprintf(name, sizeof name, "language_model.model.layers.%u.per_layer_input_gate", i);
      add_matrix(f, name, 0, H, 256, c->formats[i][GEMMA4_INPUT_GATE].bits);
      snprintf(name, sizeof name, "language_model.model.layers.%u.per_layer_projection", i);
      add_matrix(f, name, 0, 256, H, c->formats[i][GEMMA4_INPUT_PROJ].bits);
      snprintf(name, sizeof name,
               "language_model.model.layers.%u.post_per_layer_input_norm.weight", i);
      add(f, name, QD_TYPE_BF16, 1, H, 0, 0);
    }
    snprintf(name, sizeof name, "language_model.model.layers.%u.layer_scalar", i);
    add(f, name, QD_TYPE_BF16, 1, 1, 0, 0);
  }
  return f;
}

static int bind(const gemma4_config *c, const file *f, int bound, gemma4_roles *roles) {
  error[0] = 0;
  return gemma4_bind_refs(c, f->refs, f->count, bound, roles, error, sizeof error);
}

static void binds(const release *r, const gemma4_config *c, int plain_router,
                  gemma4_roles *roles) {
  file *f = layout(r, c, plain_router);
  assert(f->count == r->tensors - (plain_router ? 2 * r->layers : 0));
  if (bind(c, f, 1, roles)) {
    fprintf(stderr, "%s\n", error);
    abort();
  }
  free(f);
}

static gemma4_tensor_ref *ref(file *f, const char *name) {
  for (uint32_t i = 0; i < f->count; i++)
    if (!strcmp(f->names[i], name))
      return f->refs + i;
  fprintf(stderr, "no %s\n", name);
  abort();
}

static void message(const char *expected) {
  if (strcmp(error, expected)) {
    fprintf(stderr, "got:      %s\nexpected: %s\n", error, expected);
    abort();
  }
}

static void test_releases(void) {
  gemma4_roles *roles = malloc(sizeof *roles);
  gemma4_config c = parse(&dense12, "{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"}");
  assert(c.is_unified == 1 && c.enable_moe == 0 && c.hidden == 3840 && c.layers == 48 &&
         c.embed_scale == 62.0f);
  binds(&dense12, &c, 0, roles);

  // Every 4-bit export of the 26B file keeps its routers at 8 bits.
  const char *q = with_entries(4, 30, "\"#.router.proj\":{\"bits\":8,\"group_size\":64}");
  c = parse(&moe26, q);
  assert(c.is_unified == 0 && c.enable_moe == 1 && c.hidden == 2816 && c.layers == 30 &&
         c.global_kv_heads == 2 && c.num_experts == 128 && c.top_k == 8 && c.moe_ff == 704 &&
         c.embed_scale == 53.0f);
  for (uint32_t i = 0; i < 30; i++)
    for (int m = 0; m < GEMMA4_MATRICES; m++)
      assert(c.formats[i][m].bits == (m == GEMMA4_ROUTER ? 8 : 4));
  binds(&moe26, &c, 0, roles);
  assert(roles->layers[29].moe.router_proj.bits == 8 && roles->layers[29].moe.gate.bits == 4);

  c = parse(&dense31, "{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"}");
  assert(c.is_unified == 0 && c.enable_moe == 0 && c.hidden == 5376 && c.layers == 60 &&
         c.heads == 32 && c.kv_heads == 16 && c.global_kv_heads == 4 && c.embed_scale == 73.5f);
  binds(&dense31, &c, 0, roles);
  free(roles);
}

static void test_small(void) {
  const char *const affine = "{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"}";
  gemma4_roles *roles = malloc(sizeof *roles);
  positions = 131072;
  gemma4_config c = parse(&e2b, affine);
  assert(c.window == 512 && c.shared == 20 && c.shared_ff == 12288 && c.layer_inputs == 256 &&
         c.full_values && c.global_kv_heads == 1 && c.max_position == 131072);
  assert(gemma4_max_ff(&c) == 12288 && gemma4_ff(&c, 14) == 6144 && gemma4_ff(&c, 15) == 12288);
  // Layers 15 to 34 read the caches of 13, the last sliding layer with one, and
  // of 14, the last full one.
  for (uint32_t i = 0; i < 35; i++) {
    assert(gemma4_owns_kv(&c, i) == (i < 15) && gemma4_has_values(&c, i));
    assert(gemma4_kv_layer(&c, i) == (i < 15 ? i : is_full(&e2b, i) ? 14 : 13));
  }
  size_t stride[GEMMA4_TABLE_PARTS];
  gemma4_table_strides(&c, stride);
  assert(stride[0] == 4480 && stride[1] == 280 && stride[2] == 280);

  file *f = layout(&e2b, &c, 0);
  assert(f->count == e2b.tensors);
  assert(!bind(&c, f, 0, NULL));
  gemma4_tensor_ref *r = ref(f, "language_model.model.embed_tokens_per_layer.weight"), kept = *r;
  r->cols = 1536 / 8;
  assert(bind(&c, f, 0, NULL) == -1);
  assert(strstr(error, "embed_tokens_per_layer.weight is U32 [262144, 192]") &&
         strstr(error, "[262144, 1120]"));
  *r = kept;
  // Some files keep projections that no layer reads.
  add_matrix(f, "language_model.model.layers.20.self_attn.k_proj", 0, 1536, 256, 4);
  add_matrix(f, "language_model.model.layers.20.self_attn.v_proj", 0, 1536, 256, 4);
  add(f, "language_model.model.layers.20.self_attn.k_norm.weight", QD_TYPE_BF16, 1, 256, 0, 0);
  assert(!bind(&c, f, 0, NULL));
  // The engine binds everything but the table.
  assert(bind(&c, f, 1, NULL) == -1);
  message("unexpected Gemma text tensor: language_model.model.embed_tokens_per_layer.biases");
  free(f);
  table = 0;
  f = layout(&e2b, &c, 0);
  assert(!bind(&c, f, 1, roles) && f->count == e2b.tensors - 3);
  const gemma4_layer *l = roles->layers;
  assert(l[14].v.weight && l[14].k.weight && !l[15].k.weight && !l[15].v.weight && !l[15].kn &&
         l[15].qn && l[34].input_gate.weight && l[34].input_proj.weight && l[34].post_input &&
         roles->input_proj.weight && roles->input_norm);
  free(f);
  table = 1;

  // E4B as LM Studio writes it: the feed-forward at 8 bits.
  c = parse(&e4b, with_entries(4, 42, "\"#.mlp.gate_proj\":{\"bits\":8,\"group_size\":64},"
                                      "\"#.mlp.up_proj\":{\"bits\":8,\"group_size\":64},"
                                      "\"#.mlp.down_proj\":{\"bits\":8,\"group_size\":64}"));
  assert(c.shared == 18 && !c.shared_ff && gemma4_ff(&c, 41) == 10240 && c.global_kv_heads == 2 &&
         gemma4_kv_layer(&c, 24) == 22 && gemma4_kv_layer(&c, 41) == 23);
  f = layout(&e4b, &c, 0);
  assert(f->count == e4b.tensors && !bind(&c, f, 0, roles));
  assert(roles->layers[41].up.bits == 8 && roles->layers[41].input_gate.bits == 4);
  free(f);

  // What no release has: a layer to read from is missing, experts, another
  // window.
  release odd = e2b;
  odd.shared = 31; // no full layer keeps a cache
  refuses(&odd, affine, "expected Gemma 4 text settings", "E2B, E4B");
  odd = e2b;
  odd.moe = 1;
  refuses(&odd, affine, "expected Gemma 4 text settings", "E2B, E4B");
  write_config(&e2b, affine, 256);
  assert(gemma4_parse_config(dir, &c, error, sizeof error) == -1);
  positions = 262144;

  assert(!gemma4_loads(GEMMA4_TABLE_NAME ".weight") && gemma4_is_table(GEMMA4_TABLE_NAME ".scales"));
  assert(gemma4_loads("language_model.model.embed_tokens.weight") &&
         !gemma4_is_table("language_model.model.embed_tokens.weight"));
  free(roles);
}

// The rows of a table that starts at an odd offset in its file.
static void test_table(void) {
  enum { VOCAB = 40, CODES = 2 * 256 / 2, GROUPS = 2 * 256 / 64 * 2 };
  gemma4_config c = {.vocab = VOCAB, .layers = 2, .layer_inputs = 256,
                     .input_table = {.bits = 4, .group = 64}};
  static uint8_t part[3][VOCAB * CODES];
  const size_t row[3] = {CODES, GROUPS, GROUPS};
  char path[128], header[512];
  int n = 0;
  size_t at = 1;
  static const char *const leaves[] = {"weight", "scales", "biases"};
  n = snprintf(header, sizeof header, "{\"vision_tower.pad\":{\"dtype\":\"U8\",\"shape\":[1],"
                                      "\"data_offsets\":[0,1]}");
  for (int p = 0; p < 3; p++) {
    for (size_t i = 0; i < VOCAB * row[p]; i++)
      part[p][i] = (uint8_t)(i * 31 + i / row[p] + (size_t)p * 7);
    n += snprintf(header + n, sizeof header - (size_t)n,
                  ",\"%s.%s\":{\"dtype\":\"%s\",\"shape\":[%d,%zu],\"data_offsets\":[%zu,%zu]}",
                  GEMMA4_TABLE_NAME, leaves[p], p ? "BF16" : "U32", VOCAB, row[p] / (p ? 2 : 4), at,
                  at + VOCAB * row[p]);
    at += VOCAB * row[p];
  }
  n += snprintf(header + n, sizeof header - (size_t)n, "}");
  uint64_t length = (uint64_t)n;
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  FILE *f = fopen(path, "wb");
  assert(f && fwrite(&length, 8, 1, f) == 1 && fwrite(header, 1, length, f) == length &&
         fputc(0, f) == 0);
  for (int p = 0; p < 3; p++)
    assert(fwrite(part[p], row[p], VOCAB, f) == VOCAB);
  assert(!fclose(f));
  qd_checkpoint *ck = qd_checkpoint_open_single(dir, error, sizeof error);
  if (!ck)
    fprintf(stderr, "%s\n", error);
  assert(ck);
  gemma4_table t;
  assert(!gemma4_table_open(&t, &c, ck, error, sizeof error));
  static uint8_t got[3][4 * CODES];
  uint8_t *const out[] = {got[0], got[1], got[2]};
  const uint32_t ids[] = {39, 0, 7, 39}, outside[] = {1, VOCAB};
  assert(!gemma4_table_copy(&t, ids, 4, out));
  for (int p = 0; p < 3; p++)
    for (int i = 0; i < 4; i++)
      assert(!memcmp(got[p] + (size_t)i * row[p], part[p] + ids[i] * row[p], row[p]));
  assert(gemma4_table_copy(&t, outside, 2, out) == -1);
  // A row of an image has the padding token's inputs.
  assert(!gemma4_table_copy(&t, (const uint32_t[]){7, UINT32_MAX}, 2, out));
  for (int p = 0; p < 3; p++)
    assert(!memcmp(got[p], part[p] + 7 * row[p], row[p]) && !memcmp(got[p] + row[p], part[p], row[p]));
  // Exercise the chunked/parallel copy path (>= 64 rows, non-multiple of chunk size).
  enum { MANY = 130 };
  uint32_t many_ids[MANY];
  for (int i = 0; i < MANY; i++)
    many_ids[i] = (i % 17 == 5) ? UINT32_MAX : (uint32_t)((i * 13) % VOCAB);
  static uint8_t many_got[3][MANY * CODES];
  uint8_t *const many_out[] = {many_got[0], many_got[1], many_got[2]};
  assert(!gemma4_table_copy(&t, many_ids, MANY, many_out));
  for (int p = 0; p < 3; p++)
    for (int i = 0; i < MANY; i++) {
      uint32_t id = many_ids[i] == UINT32_MAX ? 0 : many_ids[i];
      assert(!memcmp(many_got[p] + (size_t)i * row[p], part[p] + (size_t)id * row[p], row[p]));
    }
  gemma4_table_close(&t);
  gemma4_table_close(&t);
  c.layers = 3; // another width than the file's
  assert(gemma4_table_open(&t, &c, ck, error, sizeof error) == -1 && !t.map[0]);
  message(GEMMA4_TABLE_NAME ".weight is missing or has another size");
  qd_checkpoint_close(ck);
  unlink(path);
}

static void test_formats(void) {
  gemma4_roles *roles = malloc(sizeof *roles);
  // One width throughout.
  static const release *const all[] = {&dense12, &moe26, &dense31};
  static const unsigned widths[] = {4, 5, 6, 8};
  for (size_t r = 0; r < 3; r++)
    for (size_t b = 0; b < 4; b++) {
      gemma4_config c = parse(all[r], with_entries(widths[b], 0, ""));
      binds(all[r], &c, 0, roles);
      assert(roles->table.bits == widths[b] && roles->table.group == 64);
      const gemma4_layer *l = roles->layers + 1;
      const qd_matrix got[] = {l->q, l->k, l->v, l->o, l->gate, l->up, l->down};
      for (int m = 0; m < 7; m++)
        assert(got[m].bits == widths[b] && got[m].group == 64 && got[m].weight &&
               got[m].scales && got[m].biases);
    }
  // Global layers have no value projection.
  assert(roles->layers[1].v.weight && !roles->layers[5].v.weight);

  // As oQ writes them: attention, dense MLP and embedding wider than the
  // experts, and routers left in BF16 without an entry.
  const char *q = with_entries(
      4, 30,
      "\"#.self_attn.q_proj\":{\"group_size\":64,\"bits\":8,\"mode\":\"affine\"},"
      "\"#.self_attn.o_proj\":{\"group_size\":64,\"bits\":6},"
      "\"#.mlp.gate_proj\":{\"group_size\":64,\"bits\":5},"
      "\"#.experts.switch_glu.down_proj\":{\"group_size\":64,\"bits\":5}");
  gemma4_config c = parse(&moe26, q);
  binds(&moe26, &c, 1, roles);
  const gemma4_layer *l = roles->layers + 7;
  assert(l->q.bits == 8 && l->o.bits == 6 && l->gate.bits == 5 && l->up.bits == 4);
  assert(l->moe.gate.bits == 4 && l->moe.down.bits == 5);
  assert(!l->moe.router_proj.bits && l->moe.router_proj.weight && !l->moe.router_proj.scales);
  // The same with the routers named as unquantized.
  c = parse(&moe26, with_entries(6, 30, "\"#.router.proj\":false"));
  binds(&moe26, &c, 1, roles);
  assert(!roles->layers[0].moe.router_proj.bits && roles->layers[0].moe.up.bits == 6);
  // A 2-bit default is fine while nothing takes it, which a router without an
  // entry does not. The gate of the experts is the first to do so here.
  char every[1024] = "";
  static const char *const modules[] = {
      "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
      "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "experts.switch_glu.up_proj",
      "experts.switch_glu.down_proj", "experts.switch_glu.gate_proj"};
  for (int m = 0; m < 10; m++) {
    if (m == 9)
      refuses(&moe26, with_embed(with_entries(2, 30, every)),
              "language_model.model.layers.0.experts.switch_glu.gate_proj has 2-bit codes",
              QD_AFFINE_SUPPORTED);
    size_t n = strlen(every);
    snprintf(every + n, sizeof every - n, "%s\"#.%s\":{\"bits\":4}", m ? "," : "", modules[m]);
  }
  c = parse(&moe26, with_embed(with_entries(2, 30, every)));
  binds(&moe26, &c, 1, roles);
  assert(!roles->layers[0].moe.router_proj.bits && roles->layers[0].moe.gate.bits == 4);
  free(roles);
}

// GGUF: any matrix is packed or 8-bit affine, whatever config.json says.
static void test_packed(void) {
  static const release *const all[] = {&dense12, &moe26, &dense31, &e2b, &e4b};
  gemma4_roles *roles = calloc(1, sizeof *roles);
  assert(roles);
  table = 0; // gemma4_table_format has its type
  for (size_t r = 0; r < sizeof all / sizeof *all; r++) {
    const gemma4_config c = parse(all[r], "{\"bits\":8,\"group_size\":64}");
    gemma4_config file_c = c;
    const uint32_t q4 = QD_TYPE_GGML + QG_TYPE_Q4_K, q6 = QD_TYPE_GGML + QG_TYPE_Q6_K;
    file_c.embed.bits = file_c.input_proj.bits = file_c.input_table.bits = (uint8_t)q6;
    for (uint32_t i = 0; i < all[r]->layers; i++)
      for (int m = 0; m < GEMMA4_MATRICES; m++)
        if (m != GEMMA4_ROUTER && m != GEMMA4_INPUT_PROJ) // stays affine, as from BF16
          file_c.formats[i][m].bits = (uint8_t)(m == GEMMA4_V ? q6 : q4);
    // Rows of 2,112 and 704 have no whole blocks of 256.
    const uint32_t q4_0 = QD_TYPE_GGML + QG_TYPE_Q4_0;
    for (uint32_t i = 0; all[r]->moe && i < all[r]->layers; i++)
      file_c.formats[i][GEMMA4_DOWN].bits = file_c.formats[i][GEMMA4_EXPERT_DOWN].bits = (uint8_t)q4_0;
    file *f = layout(all[r], &file_c, all[r]->moe);
    if (bind(&c, f, 1, roles))
      fprintf(stderr, "%s\n", error);
    assert(!error[0]);
    assert(roles->table.bits == q6 && roles->table.weight == roles->table.scales);
    const gemma4_layer *l = &roles->layers[0];
    assert(l->q.bits == q4 && l->v.bits == q6 && l->q.weight && l->q.weight == l->q.biases);
    assert(!all[r]->moe || (l->moe.gate.bits == q4 && l->moe.down.bits == q4_0));
    assert(!all[r]->shared || l->input_proj.bits == 8);

    // A type without kernels, and the wrong size.
    gemma4_tensor_ref *q = ref(f, "language_model.model.layers.2.self_attn.q_proj.weight"), kept = *q;
    q->bytes--;
    assert(bind(&c, f, 1, NULL) == -1 && strstr(error, "expected"));
    *q = kept;
    q->cols /= 2;
    assert(bind(&c, f, 1, NULL) == -1 && strstr(error, "layers.2.self_attn.q_proj.weight is Q4_K"));
    *q = kept;
    assert(!bind(&c, f, 1, NULL));
    free(f);
  }
  table = 1;
  free(roles);
}

static void test_refusals(void) {
  const char *const affine = "{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"}";
  gemma4_config c;
  write_config(&dense12, affine, 4096);
  assert(gemma4_parse_config(dir, &c, error, sizeof error) == -1);
  assert(strstr(error, "expected Gemma 4 Unified"));
  write_config(&moe26, affine, 4096);
  assert(gemma4_parse_config(dir, &c, error, sizeof error) == -1);
  assert(strstr(error, "expected Gemma 4 text settings"));

  positions = 65536;
  write_config(&dense12, affine, 1024);
  assert(gemma4_parse_config(dir, &c, error, sizeof error) == -1);
  positions = 131072;
  assert(parse(&dense12, affine).max_position == positions);
  positions = 262144;

  refuses(&dense12, NULL, "missing quantization", QD_AFFINE_SUPPORTED);
  refuses(&dense12, "{\"bits\":2,\"group_size\":64}", "language_model.model.embed_tokens",
          "2-bit codes in groups of 64");
  refuses(&dense12, "{\"bits\":8,\"group_size\":32,\"mode\":\"mxfp8\"}", "'mxfp8'",
          QD_AFFINE_SUPPORTED);
  refuses(&moe26, with_entries(4, 30, "\"#.experts.switch_glu.up_proj\":{\"bits\":2}"),
          "language_model.model.layers.0.experts.switch_glu.up_proj has 2-bit codes",
          QD_AFFINE_SUPPORTED);
  refuses(&dense31, with_entries(4, 60, "\"#.mlp.down_proj\":false"),
          "language_model.model.layers.0.mlp.down_proj is not quantized", QD_AFFINE_SUPPORTED);
  refuses(&dense31, with_entries(4, 60, "\"#.self_attn.k_proj\":{\"group_size\":256,\"bits\":4}"),
          "language_model.model.layers.0.self_attn.k_proj", "groups of 256");
  // 3-bit and groups of 32/128 are supported.
  assert(parse(&dense12, "{\"bits\":3,\"group_size\":64}").embed.bits == 3);
  assert(parse(&dense31, with_entries(4, 60, "\"#.self_attn.k_proj\":{\"group_size\":32,\"bits\":4}"))
             .formats[0][GEMMA4_K]
             .group == 32);
  assert(parse(&dense31, with_entries(4, 60, "\"#.self_attn.k_proj\":{\"group_size\":128,\"bits\":4}"))
             .formats[0][GEMMA4_K]
             .group == 128);
  // Dense files have no experts, so an entry for one is not read.
  parse(&dense31, with_entries(4, 1, "\"#.experts.switch_glu.up_proj\":{\"bits\":2}"));

  // Widths that disagree with the tensors.
  c = parse(&dense12, affine);
  file *f = layout(&dense12, &c, 0);
  gemma4_config five = parse(&dense12, "{\"bits\":5,\"group_size\":64}");
  assert(bind(&five, f, 1, NULL) == -1);
  message("language_model.model.embed_tokens.weight is U32 [262144, 480]; expected U32 "
          "[262144, 600] (config.json: 5-bit codes in groups of 64)");
  c.formats[3][GEMMA4_UP].bits = 8;
  assert(bind(&c, f, 1, NULL) == -1);
  message("language_model.model.layers.3.mlp.up_proj.weight is U32 [15360, 480]; expected U32 "
          "[15360, 960] (config.json: 8-bit codes in groups of 64)");
  c.formats[3][GEMMA4_UP].bits = 4;
  assert(!bind(&c, f, 1, NULL));

  // One wrong tensor at a time.
  const char *const scales = "language_model.model.layers.9.self_attn.o_proj.scales";
  gemma4_tensor_ref *r = ref(f, scales), kept = *r;
  r->dtype = QD_TYPE_F16;
  assert(bind(&c, f, 1, NULL) == -1);
  assert(strstr(error, scales) && strstr(error, "expected BF16 [3840, 64]"));
  *r = kept;
  r->cols = 32;
  assert(bind(&c, f, 1, NULL) == -1 && strstr(error, scales));
  *r = kept;
  r->bytes--;
  assert(bind(&c, f, 1, NULL) == -1 && strstr(error, scales));
  *r = kept;
  r->remainder = 8;
  assert(!bind(&c, f, 0, NULL)); // an index has no addresses yet
  assert(bind(&c, f, 1, NULL) == -1);
  message("language_model.model.layers.9.self_attn.o_proj.scales is not aligned");
  *r = kept;
  char *name = f->names[r - f->refs];
  name[strlen(name) - 1] = 'x';
  assert(bind(&c, f, 1, NULL) == -1);
  message("missing Gemma tensor: language_model.model.layers.9.self_attn.o_proj.scales");
  name[strlen(name) - 1] = 's';
  add(f, "language_model.model.layers.48.layer_scalar", QD_TYPE_BF16, 1, 1, 0, 0);
  assert(bind(&c, f, 1, NULL) == -1);
  message("unexpected Gemma text tensor: language_model.model.layers.48.layer_scalar");
  free(f);

  // A router quantized in the file but not in the config, and the reverse.
  c = parse(&moe26, with_entries(4, 30, "\"#.router.proj\":{\"bits\":8,\"group_size\":64}"));
  f = layout(&moe26, &c, 0);
  gemma4_config plain = parse(&moe26, with_entries(4, 30, "\"#.router.proj\":false"));
  assert(bind(&plain, f, 1, NULL) == -1);
  message("language_model.model.layers.0.router.proj.weight is U32 [128, 704]; expected BF16 "
          "[128, 2816]");
  free(f);
  // An expert bank with one expert missing.
  f = layout(&moe26, &c, 0);
  r = ref(f, "language_model.model.layers.4.experts.switch_glu.gate_proj.weight");
  r->bytes = r->bytes / 128 * 127;
  r->rows = 127;
  assert(bind(&c, f, 1, NULL) == -1);
  assert(strstr(error, "language_model.model.layers.4.experts.switch_glu.gate_proj.weight") &&
         strstr(error, "[128, 704, 352]"));
  free(f);

  assert(gemma4_loads("language_model.model.norm.weight"));
  assert(!gemma4_loads("language_model.mtp.layers.0.mlp.gate_proj.weight"));
}

int main(int argc, char **argv) {
  snprintf(dir, sizeof dir, "/tmp/gemma4_cfg_test_XXXXXX");
  assert(mkdtemp(dir));
  test_releases();
  test_small();
  test_table();
  test_formats();
  test_packed();
  test_refusals();
  char path[128];
  snprintf(path, sizeof path, "%s/config.json", dir);
  unlink(path);
  rmdir(dir);

  for (int i = 1; i < argc; i++) {
    gemma4_config c;
    error[0] = 0;
    if (gemma4_parse_config(argv[i], &c, error, sizeof error)) {
      fprintf(stderr, "config fail %s: %s\n", argv[i], error);
      return 1;
    }
    qd_checkpoint *ck = qd_checkpoint_open(argv[i], error, sizeof error);
    if (!ck) {
      fprintf(stderr, "checkpoint open fail %s: %s\n", argv[i], error);
      return 1;
    }
    int rc = gemma4_validate_checkpoint(&c, ck, error, sizeof error);
    qd_checkpoint_close(ck);
    if (rc) {
      fprintf(stderr, "checkpoint validate fail %s: %s\n", argv[i], error);
      return 1;
    }
    printf("validated checkpoint %s (layers=%u hidden=%u moe=%d)\n", argv[i], c.layers, c.hidden,
           c.enable_moe);
  }
  printf("gemma4_config_test: all checks passed\n");
  return 0;
}
