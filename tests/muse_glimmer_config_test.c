// Unit tests for Muse Glimmer 1.5 config parser, tensor checker, and graph
// scratch/barrier builder (CPU only, no GPU or model weights needed).
#include "gguf_writer.h"

#include "../src/muse_glimmer_config.h"
#include "../src/muse_glimmer_draft.h"
#include "../src/muse_glimmer_graph.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void write_text(const char *dir, const char *name, const char *text) {
  char path[1024];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb");
  assert(f);
  assert(fwrite(text, 1, strlen(text), f) == strlen(text));
  assert(!fclose(f));
}

static int count_alloc(void *ctx, uint64_t bytes) {
  int *next = ctx;
  (void)bytes;
  return ++(*next);
}

// Records the size behind each handle.
static uint64_t sizes_by_handle[256];
static int sized_alloc(void *ctx, uint64_t bytes) {
  int handle = count_alloc(ctx, bytes);
  assert(handle < 256);
  sizes_by_handle[handle] = bytes;
  return handle;
}

typedef struct {
  char name[160];
  const char *dtype;
  uint64_t r, c;
  int rank;
  uint64_t bytes;
} entry;

typedef struct {
  entry list[128];
  size_t n;
} shard;

static void add(shard *s, const char *name, const char *dtype, uint64_t r, uint64_t c,
                uint64_t bytes) {
  assert(s->n < sizeof s->list / sizeof *s->list);
  entry *e = &s->list[s->n++];
  snprintf(e->name, sizeof e->name, "%s", name);
  e->dtype = dtype;
  e->r = r;
  e->c = c;
  e->rank = c ? 2 : 1;
  e->bytes = bytes;
}

// Zero-filled tensors. The first starts align bytes past a multiple of 8.
static void write_shard(const char *dir, const shard *s, size_t align) {
  static char hdr[65536];
  size_t pos = 0;
  uint64_t off = 0;
  pos += (size_t)snprintf(hdr + pos, sizeof hdr - pos, "{");
  for (size_t i = 0; i < s->n; ++i) {
    const entry *e = &s->list[i];
    char shape[64];
    if (e->rank == 1)
      snprintf(shape, sizeof shape, "%llu", (unsigned long long)e->r);
    else
      snprintf(shape, sizeof shape, "%llu,%llu", (unsigned long long)e->r,
               (unsigned long long)e->c);
    pos += (size_t)snprintf(
        hdr + pos, sizeof hdr - pos,
        "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
        i ? "," : "", e->name, e->dtype, shape, (unsigned long long)off,
        (unsigned long long)(off + e->bytes));
    off += e->bytes;
  }
  pos += (size_t)snprintf(hdr + pos, sizeof hdr - pos, "}");
  assert(pos + 8 < sizeof hdr);
  while ((8 + pos) % 8 != align % 8)
    hdr[pos++] = ' ';

  char path[1024];
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  FILE *f = fopen(path, "wb");
  assert(f);
  uint64_t hlen = (uint64_t)pos;
  assert(fwrite(&hlen, 8, 1, f) == 1);
  assert(fwrite(hdr, 1, pos, f) == pos);
  uint8_t *zeros = calloc(1, off);
  assert(zeros);
  assert(fwrite(zeros, 1, off, f) == off);
  free(zeros);
  assert(!fclose(f));
}

static void write_synthetic_shard(const char *dir, int align_pad_bytes) {
  // Tiny valid Muse Glimmer 1.5 checkpoint: H=256, FF=256, V=64, L=2
  // (layer 0 sliding, layer 1 full NoPE), heads=2, kv_heads=2, hd=128.
  static shard s;
  s.n = 0;
#define ADD(nm, dt, rr, cc, rk, by) add(&s, nm, dt, rr, cc, by)
#define ADD_Q4(prefix, rr, kk)                                                 \
  do {                                                                         \
    char tmp[160];                                                             \
    snprintf(tmp, sizeof tmp, "%s.weight_packed", (prefix));                   \
    ADD(tmp, "U8", (rr), (kk) / 2, 2, (uint64_t)(rr) * ((kk) / 2));            \
    snprintf(tmp, sizeof tmp, "%s.weight_scale", (prefix));                    \
    ADD(tmp, "F16", (rr), (kk) / 256, 2, (uint64_t)(rr) * ((kk) / 256) * 2);   \
    snprintf(tmp, sizeof tmp, "%s.weight_offset", (prefix));                   \
    ADD(tmp, "F16", (rr), (kk) / 256, 2, (uint64_t)(rr) * ((kk) / 256) * 2);   \
  } while (0)
  ADD_Q4("model.language_model.embed_tokens", 64, 256);
  ADD_Q4("lm_head", 64, 256);
  ADD("model.language_model.norm.weight", "BF16", 256, 0, 1, 512);
  for (int l = 0; l < 2; ++l) {
    char p[160];
    snprintf(p, sizeof p, "model.language_model.layers.%d.input_layernorm.weight", l);
    ADD(p, "BF16", 256, 0, 1, 512);
    snprintf(p, sizeof p, "model.language_model.layers.%d.post_attention_layernorm.weight", l);
    ADD(p, "BF16", 256, 0, 1, 512);
    snprintf(p, sizeof p, "model.language_model.layers.%d.pre_feedforward_layernorm.weight", l);
    ADD(p, "BF16", 256, 0, 1, 512);
    snprintf(p, sizeof p, "model.language_model.layers.%d.post_feedforward_layernorm.weight", l);
    ADD(p, "BF16", 256, 0, 1, 512);
    snprintf(p, sizeof p, "model.language_model.layers.%d.self_attn.q_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.self_attn.k_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.self_attn.v_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.self_attn.gate_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.self_attn.o_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.mlp.gate_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.mlp.up_proj", l);
    ADD_Q4(p, 256, 256);
    snprintf(p, sizeof p, "model.language_model.layers.%d.mlp.down_proj", l);
    ADD_Q4(p, 256, 256);
  }
  // Vision tensor should be classified as QD_VISION and ignored by backbone check.
  ADD("model.vision_tower.ln_pre.weight", "BF16", 64, 0, 1, 128);
  ADD("model.vision_adapter.fc1.weight", "BF16", 16, 16, 2, 512);
  ADD("model.vision_projection.weight", "BF16", 16, 16, 2, 512);

  write_shard(dir, &s, (size_t)align_pad_bytes);
#undef ADD
#undef ADD_Q4
}

// An MLX conversion: H=512, FF=1024, V=128, heads=4 (Q=512), kv_heads=2
// (KV=256), one sliding and one full layer. Zero fields mean a plain file.
typedef struct {
  const char *text, *head;    // module prefixes of the tensors
  const char *table;          // type of .scales and .biases
  const char *entries;        // more "quantization" entries
  const char *defaults;       // instead of 4 bits in groups of 64
  const char *wide;           // module whose tensors hold 5-bit codes
  const char *skip, *extra;   // tensor left out, tensor added
  const char *retype, *dtype; // tensor of another type
  size_t align;               // first tensor's offset past a multiple of 8
} conversion;

static void add_affine(shard *s, const conversion *v, const char *module, uint64_t n,
                       uint64_t k, uint64_t bits) {
  static const char *const leaves[] = {"weight", "scales", "biases"};
  if (v->wide && !strcmp(v->wide, module))
    bits = 5;
  for (size_t i = 0; i < 3; ++i) {
    char name[192];
    snprintf(name, sizeof name, "%s.%s", module, leaves[i]);
    if (v->skip && !strcmp(v->skip, name))
      continue;
    const char *dtype = !i ? "U32" : v->table ? v->table : "BF16";
    if (v->retype && !strcmp(v->retype, name))
      dtype = v->dtype;
    uint64_t columns = !i ? k * bits / 32 : k / 64;
    add(s, name, dtype, n, columns, n * columns * (strstr(dtype, "32") ? 4 : 2));
  }
}

// bits: the width of each projection by its MG15_* index.
static void write_conversion(const char *dir, const conversion *v, const uint8_t *bits,
                             uint8_t embed_bits, uint8_t head_bits) {
  static const char *const norms[] = {"input_layernorm", "post_attention_layernorm",
                                      "pre_feedforward_layernorm",
                                      "post_feedforward_layernorm"};
  static const struct {
    const char *name;
    uint64_t n, k;
  } projections[MG15_PROJECTIONS] = {
      {"self_attn.q_proj", 512, 512},    {"self_attn.k_proj", 256, 512},
      {"self_attn.v_proj", 256, 512},    {"self_attn.gate_proj", 512, 512},
      {"self_attn.o_proj", 512, 512},    {"mlp.gate_proj", 1024, 512},
      {"mlp.up_proj", 1024, 512},        {"mlp.down_proj", 512, 1024}};
  const char *text = v->text ? v->text : "language_model.model.";
  char name[160], config[4096];
  static shard s;
  s.n = 0;
  snprintf(name, sizeof name, "%sembed_tokens", text);
  add_affine(&s, v, name, 128, 512, embed_bits);
  add_affine(&s, v, v->head ? v->head : "language_model.lm_head", 128, 512, head_bits);
  snprintf(name, sizeof name, "%snorm.weight", text);
  add(&s, name, v->retype && !strcmp(v->retype, name) ? v->dtype : "BF16", 512, 0, 1024);
  for (int l = 0; l < 2; ++l) {
    for (size_t i = 0; i < sizeof norms / sizeof *norms; ++i) {
      snprintf(name, sizeof name, "%slayers.%d.%s.weight", text, l, norms[i]);
      add(&s, name, "BF16", 512, 0, 1024);
    }
    for (size_t i = 0; i < MG15_PROJECTIONS; ++i) {
      snprintf(name, sizeof name, "%slayers.%d.%s", text, l, projections[i].name);
      add_affine(&s, v, name, projections[i].n, projections[i].k, bits[i]);
    }
  }
  // The vision tower's names in MLX files. Its formats are not read.
  add(&s, "vision_tower.ln_pre.weight", "BF16", 64, 0, 128);
  add(&s, "vision_adapter.fc1.weight", "U32", 16, 8, 512);
  add(&s, "vision_projection.weight", "BF16", 16, 16, 512);
  if (v->extra)
    add(&s, v->extra, "BF16", 512, 0, 1024);
  write_shard(dir, &s, v->align);
  int n = snprintf(
      config, sizeof config,
      "{\"model_type\":\"muse_glimmer\",\"quantization\":{%s%s%s},"
      "\"text_config\":{\"model_type\":\"muse_glimmer_text\","
      "\"hidden_size\":512,\"intermediate_size\":1024,\"vocab_size\":128,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,"
      "\"head_dim\":128,\"sliding_window\":2048,\"max_position_embeddings\":4096,"
      "\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"qk_scale_factor\":3.87,"
      "\"output_multiplier\":0.19611613513818404,\"final_logit_softcapping\":20.0,"
      "\"hidden_activation\":\"silu\",\"attention_bias\":false,\"tie_word_embeddings\":false,"
      "\"layer_types\":[\"sliding_attention\",\"full_attention\"],"
      "\"layer_rope_theta\":[500000.0,0]}}",
      v->defaults ? v->defaults : "\"group_size\":64,\"bits\":4,\"mode\":\"affine\"",
      v->entries ? "," : "", v->entries ? v->entries : "");
  assert(n > 0 && (size_t)n < sizeof config);
  write_text(dir, "config.json", config);
}

static void test_affine_files(const char *dir) {
  static const uint8_t plain[MG15_PROJECTIONS] = {4, 4, 4, 4, 4, 4, 4, 4};
  char err[512];
  mg15_config c;
#define READS(BITS, EMBED, HEAD, ...)                                          \
  do {                                                                         \
    write_conversion(dir, &(conversion){__VA_ARGS__}, BITS, EMBED, HEAD);      \
    int bad = mg15_read_checkpoint(dir, &c, err, sizeof err);                  \
    if (bad)                                                                   \
      fprintf(stderr, "line %d: %s\n", __LINE__, err);                         \
    assert(!bad && c.affine);                                                  \
  } while (0)
#define REFUSES(REASON, NAME, ...)                                             \
  do {                                                                         \
    write_conversion(dir, &(conversion){__VA_ARGS__}, plain, 4, 4);            \
    assert(mg15_read_checkpoint(dir, &c, err, sizeof err) == -1);              \
    if (!strstr(err, REASON) || !strstr(err, NAME))                            \
      fprintf(stderr, "line %d: %s\n", __LINE__, err);                         \
    assert(strstr(err, REASON) && strstr(err, NAME));                          \
  } while (0)
  // Names of mlx-vlm conversions, of a head left at the top level, and of
  // the two other layouts mlx-vlm and mlx-lm load. Tables of both types, and
  // tensors at any byte.
  READS(plain, 4, 4, .align = 5);
  assert(!strcmp(c.text, "language_model.model.") && !strcmp(c.head_name, "language_model.lm_head"));
  assert(c.head.bits == 4 && c.head.table == QD_TYPE_BF16 && c.head.group == 64);
  READS(plain, 4, 4, .head = "lm_head", .table = "F16");
  assert(!strcmp(c.text, "language_model.model.") && !strcmp(c.head_name, "lm_head"));
  assert(c.head.table == QD_TYPE_F16 && c.projection[1][MG15_MLP_DOWN].table == QD_TYPE_F16);
  READS(plain, 4, 4, .text = "model.language_model.", .head = "lm_head");
  assert(!strcmp(c.text, "model.language_model."));
  READS(plain, 4, 4, .text = "model.", .head = "lm_head");
  assert(!strcmp(c.text, "model."));
  assert(!mg15_validate_checkpoint(dir, err, sizeof err));

  // Mixed widths, named with and without the leading "language_model.".
  static const uint8_t mixed[MG15_PROJECTIONS] = {5, 5, 6, 4, 5, 8, 8, 5};
#define LAYER(PREFIX, L)                                                       \
  "\"" PREFIX "layers." L ".self_attn.q_proj\":{\"group_size\":64,\"bits\":5},"  \
  "\"" PREFIX "layers." L ".self_attn.k_proj\":{\"bits\":5,\"mode\":\"affine\"},"  \
  "\"" PREFIX "layers." L ".self_attn.v_proj\":{\"bits\":6},"                    \
  "\"" PREFIX "layers." L ".self_attn.gate_proj\":true,"                         \
  "\"" PREFIX "layers." L ".self_attn.o_proj\":{\"bits\":5},"                    \
  "\"" PREFIX "layers." L ".mlp.gate_proj\":{\"bits\":8},"                       \
  "\"" PREFIX "layers." L ".mlp.up_proj\":{\"bits\":8},"                         \
  "\"" PREFIX "layers." L ".mlp.down_proj\":{\"bits\":5},"                       \
  "\"" PREFIX "layers." L ".input_layernorm\":false"
#define ENTRIES(PREFIX, HEAD)                                                  \
  LAYER(PREFIX, "0") "," LAYER(PREFIX, "1") ",\"" PREFIX "embed_tokens\":"       \
  "{\"bits\":5},\"" HEAD "\":{\"bits\":6},\"vision_tower.a\":{\"bits\":3},"          \
  "\"vision_projection\":false"
  static const char *const entries[] = {ENTRIES("language_model.model.", "language_model.lm_head"),
                                        ENTRIES("model.", "lm_head")};
  for (size_t e = 0; e < 2; ++e) {
    READS(mixed, 5, 6, .entries = entries[e]);
    assert(c.embed.bits == 5 && c.head.bits == 6);
    for (uint32_t l = 0; l < 2; ++l)
      for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w) {
        assert(c.projection[l][w].bits == mixed[w]);
        assert(c.projection[l][w].table == QD_TYPE_BF16 && c.projection[l][w].group == 64);
      }
  }
  static const uint8_t eight[MG15_PROJECTIONS] = {8, 8, 8, 8, 8, 8, 8, 8};
  READS(eight, 8, 8, .defaults = "\"group_size\":64,\"bits\":8");

  // Formats without kernels, and files that disagree with their config.
#define Q1 "language_model.model.layers.1.self_attn.q_proj"
  REFUSES("2-bit codes in groups of 64", Q1, .entries = "\"" Q1 "\":{\"bits\":2}");
  REFUSES("groups of 256; Quench reads " QD_AFFINE_SUPPORTED, "language_model.model.embed_tokens",
          .defaults = "\"group_size\":256,\"bits\":4");
  REFUSES("not quantized", "language_model.lm_head", .entries = "\"lm_head\":false");
  REFUSES("quantization mode 'mxfp8'", Q1,
          .entries = "\"model.layers.1.self_attn.q_proj\":{\"mode\":\"mxfp8\"}");
  REFUSES("is U32 [512, 80]; expected U32 [512, 64] (config.json: 4-bit codes in groups of 64)",
          Q1 ".weight", .wide = Q1);
  REFUSES("is U32 [512, 64]; expected U32 [512, 80] (config.json: 5-bit", Q1 ".weight",
          .entries = "\"" Q1 "\":{\"bits\":5}");
  REFUSES("is F16 [512, 8]; expected BF16 [512, 8]", Q1 ".biases", .retype = Q1 ".biases",
          .dtype = "F16");
  REFUSES("is F32 [512, 8]; expected BF16 or F16 [512, 8]", Q1 ".scales", .retype = Q1 ".scales",
          .dtype = "F32");
  REFUSES("is F16 [512]; expected BF16 [512]", "language_model.model.norm.weight",
          .retype = "language_model.model.norm.weight", .dtype = "F16");
  REFUSES("missing backbone tensor", "language_model.model.layers.0.mlp.up_proj.biases",
          .skip = "language_model.model.layers.0.mlp.up_proj.biases");
  REFUSES("missing backbone tensor", "language_model.model.embed_tokens.weight",
          .skip = "language_model.model.embed_tokens.weight");
  REFUSES("unexpected backbone tensor", "language_model.model.layers.2.input_layernorm.weight",
          .extra = "language_model.model.layers.2.input_layernorm.weight");
#undef Q1
#undef READS
#undef REFUSES
#undef LAYER
#undef ENTRIES
}

// The model of write_conversion as llama.cpp's converter writes it, with a
// type for each kind of matrix. scale is the query norm of the second layer.
static const uint8_t k_gguf_types[MG15_PROJECTIONS] = {
    QG_TYPE_IQ3_S, QG_TYPE_IQ2_XS, QG_TYPE_Q8_0,   QG_TYPE_Q4_K,
    QG_TYPE_IQ4_XS, QG_TYPE_IQ1_M, QG_TYPE_Q2_0, QG_TYPE_IQ3_XXS};
static void write_gguf(const char *path, float scale) {
  enum { H = 512, FF = 1024, V = 128, HEAD = 128 };
  const mg15_config sizes = {.hidden = H, .intermediate = FF, .heads = 4, .kv_heads = 2, .head_dim = HEAD};
  static const char *const matrices[MG15_PROJECTIONS] = {
      [MG15_Q] = "attn_q", [MG15_K] = "attn_k", [MG15_V] = "attn_v", [MG15_GATE] = "attn_gate",
      [MG15_O] = "attn_output", [MG15_MLP_GATE] = "ffn_gate", [MG15_MLP_UP] = "ffn_up",
      [MG15_MLP_DOWN] = "ffn_down"};
  static const char *const norms[] = {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"};
#define KEY(name) "muse-glimmer." name
  writer w = new_writer("muse-glimmer");
  set_int(&w, KEY("block_count"), 2), set_int(&w, KEY("embedding_length"), H);
  set_int(&w, KEY("feed_forward_length"), FF), set_int(&w, KEY("context_length"), 4096);
  set_int(&w, KEY("attention.head_count"), 4), set_int(&w, KEY("attention.head_count_kv"), 2);
  set_int(&w, KEY("attention.key_length"), HEAD);
  set_int(&w, KEY("attention.sliding_window"), 2048);
  set_float(&w, KEY("attention.layer_norm_rms_epsilon"), 1e-5f);
  set_float(&w, KEY("rope.freq_base"), 500000.0f);
  set_float(&w, KEY("logit_scale"), 0.196116135f);
  set_float(&w, KEY("final_logit_softcapping"), 20.0f);
  set_list(&w, KEY("attention.sliding_window_pattern"), QG_META_BOOL, 2);
  put(&w.settings, (const uint8_t[]){1, 0}, 2);
#undef KEY
  float ones[H], queries[HEAD];
  for (int i = 0; i < H; ++i)
    ones[i] = 1;
  char name[64];
  for (int l = 0; l < 2; ++l) {
#define NAME(stem) (snprintf(name, sizeof name, "blk.%d.%s.weight", l, stem), name)
    for (int i = 0; i < HEAD; ++i)
      queries[i] = l ? scale : 3.87f;
    tensor(&w, NAME("attn_q_norm"), QG_TYPE_F32, 0, HEAD, queries, sizeof queries);
    tensor(&w, NAME("attn_k_norm"), QG_TYPE_F32, 0, HEAD, ones, sizeof queries);
    for (int i = 0; i < 4; ++i)
      tensor(&w, NAME(norms[i]), QG_TYPE_F32, 0, H, ones, sizeof ones);
    for (int i = 0; i < MG15_PROJECTIONS; ++i) {
      uint64_t values = 0, bytes = 0;
      assert(!qg_type_geometry(k_gguf_types[i], &values, &bytes));
      const mg15_projection m = mg15_layer_projection(&sizes, (uint32_t)i);
      tensor(&w, NAME(matrices[i]), k_gguf_types[i], m.columns, m.rows, NULL,
             (uint64_t)m.columns * m.rows / values * bytes);
    }
#undef NAME
  }
  tensor(&w, "token_embd.weight", QG_TYPE_BF16, H, V, NULL, H * V * 2);
  tensor(&w, "output_norm.weight", QG_TYPE_F32, 0, H, ones, sizeof ones);
  tensor(&w, "output.weight", QG_TYPE_Q8_0, H, V, NULL, H * V / 32 * 34);
  finish(&w, path);
}

static void test_gguf(const char *parent) {
  char dir[1024], path[1100], err[512];
  snprintf(dir, sizeof dir, "%s/gguf", parent), snprintf(path, sizeof path, "%s/a.gguf", dir);
  assert(!mkdir(dir, 0755));
  write_gguf(path, 3.87f);
  static mg15_config c;
  if (mg15_read_checkpoint(dir, &c, err, sizeof err))
    fprintf(stderr, "%s\n", err), abort();
  assert(c.affine && c.adjacent_pairs && c.qk_scale_factor == 3.87f && c.post_norm_eps == 1e-8f);
  assert(c.is_sliding[0] && !c.is_sliding[1] && c.rope_theta[0] == 500000.0f && !c.rope_theta[1]);
  // The embedding becomes MLX affine, and the others keep the file's types.
  assert(c.embed.bits == 8 && c.embed.group == 64 && c.head.bits == QD_TYPE_GGML + QG_TYPE_Q8_0);
  for (int l = 0; l < 2; ++l)
    for (int i = 0; i < MG15_PROJECTIONS; ++i)
      assert(c.projection[l][i].bits == QD_TYPE_GGML + k_gguf_types[i]);
  // Queries scaled by another factor in one layer, or by none that is constant.
  write_gguf(path, 3.5f);
  assert(mg15_read_checkpoint(dir, &c, err, sizeof err) && strstr(err, "qk_scale_factor"));
  assert(!unlink(path) && !rmdir(dir));
}

static void check_kernels(const mg15_graph *g, const qd_op *ops, uint32_t n);

// A damaged file must be measured again, not used.
static void check_saved_costs(const mgdf_costs *costs) {
  char dir[] = "/tmp/quench-costs-XXXXXX", path[64];
  assert(mkdtemp(dir));
  snprintf(path, sizeof path, "%s/costs", dir);
  mgdf_costs back = mgdf_m5_max, bad = *costs;
  assert(mgdf_read_costs(path, &back));
  assert(!mgdf_save_costs(path, costs) && !mgdf_read_costs(path, &back));
  assert(!memcmp(&back, costs, sizeof back));
  bad.ms[7] = NAN;
  assert(!mgdf_save_costs(path, &bad) && mgdf_read_costs(path, &back));
  assert(!mgdf_save_costs(path, costs) && !truncate(path, sizeof back - 1));
  assert(mgdf_read_costs(path, &back));
  assert(!memcmp(&back, costs, sizeof back));
  assert(!unlink(path) && !rmdir(dir) && mgdf_save_costs(path, costs));
}

// Exercise the assistant and target graphs with production dimensions and
// counting handles. These tests require neither the weights nor Metal.
static void test_assistant(qd_op *ops, uint8_t *plan) {
  char err[256];
  json_t *root = json_loads(
      "{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"qwen3\","
      "\"hidden_size\":6656,\"intermediate_size\":19968,\"vocab_size\":202048,"
      "\"num_hidden_layers\":5,\"num_attention_heads\":32,\"num_key_value_heads\":8,"
      "\"head_dim\":128,\"rms_norm_eps\":1e-5,\"hidden_act\":\"silu\","
      "\"rope_parameters\":{\"rope_theta\":500000,\"rope_type\":\"default\"},"
      "\"attention_bias\":false,\"tie_word_embeddings\":false,\"is_causal\":false,"
      "\"dtype\":\"bfloat16\",\"num_target_layers\":52,\"max_position_embeddings\":1048576,"
      "\"sliding_window\":2048,\"use_sliding_window\":true,\"max_window_layers\":5,"
      "\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\","
      "\"sliding_attention\",\"sliding_attention\"],"
      "\"dflash_config\":{\"target_layer_ids\":[1,13,25,37,49],\"block_size\":16,"
      "\"mask_token_id\":201818,\"conv_kernel_size\":2,\"conv_group_size\":16,"
      "\"selector_rank\":256,\"selector_top_k\":16},"
      "\"quantization_config\":{\"quant_method\":\"fractional_q4\","
      "\"format\":\"packed\",\"bits\":4,\"group_size\":256}}", 0, NULL);
  assert(root && !mgdf_config(root, err, sizeof err));
  json_t *cfg = json_object_get(root, "dflash_config");
  assert(!json_object_set_new(cfg, "block_size", json_integer(8)));
  assert(mgdf_config(root, err, sizeof err) && strstr(err, "block_size"));
  assert(!json_object_set_new(cfg, "block_size", json_integer(16)));
  assert(!json_array_set_new(json_object_get(cfg, "target_layer_ids"), 3, json_integer(36)));
  assert(mgdf_config(root, err, sizeof err) && strstr(err, "target_layer_ids"));
  json_decref(root);
  assert(mgdf_config(NULL, err, sizeof err));

  // Groups stay unique and sorted, including the last bit of a word,
  // the first bit of the next word and the transition to protocol IDs.
  static uint32_t groups[MGDF_VOCAB / 4u];
  const uint32_t seen[] = {123456, 65536, 65539, 65535, 65660, 65665, 199935,
                           199936, MGDF_MASK, MGDF_VOCAB - 1};
  uint32_t selected = mgdf_channels(seen, sizeof seen / sizeof *seen, groups);
  assert(selected == 65536 + 5 * 4 + MGDF_VOCAB - 199936);
  for (uint32_t i = 0; i < selected / 4; ++i) {
    assert(groups[i] % 4 == 0 && groups[i] < MGDF_VOCAB);
    assert(!i || groups[i] > groups[i - 1]);
  }
  assert(groups[0] == 0 && groups[16383] == 65532);
  assert(groups[16384] == 65536 && groups[16385] == 65660);
  assert(groups[16386] == 65664 && groups[16387] == 123456);
  assert(groups[16388] == 199932 && groups[16389] == 199936);
  assert(groups[selected / 4 - 1] == MGDF_VOCAB - 4);
  uint64_t misses = 0;
  for (uint32_t i = 0; i < sizeof seen / sizeof *seen; ++i)
    assert(mgdf_covered(groups, selected, seen[i], &misses));
  assert(!misses);
  for (uint32_t i = 0; i < 7; ++i)
    assert(mgdf_covered(groups, selected, 87654, &misses));
  assert(misses == 127u);
  assert(!mgdf_covered(groups, selected, 123455, &misses));
  for (uint32_t i = 0; i < 64; ++i)
    assert(mgdf_covered(groups, selected, 123457, &misses));
  assert(!misses);
  static uint32_t all[MGDF_VOCAB / 4u];
  for (uint32_t i = 0; i < MGDF_VOCAB / 4u; ++i)
    all[i] = 4u * i;
  assert(mgdf_channels(all, MGDF_VOCAB / 4u, groups) == MGDF_VOCAB);
  assert(!memcmp(groups, all, sizeof groups));

  float confident[MGDF_MAX_VERIFY - 1], uncertain[MGDF_MAX_VERIFY - 1];
  float mixed[MGDF_MAX_VERIFY - 1], likely[MGDF_MAX_VERIFY - 1];
  for (uint32_t i = 0; i < MGDF_MAX_VERIFY - 1u; ++i) {
    confident[i] = 1;
    uncertain[i] = i ? 0.1f : 0.2f;
    mixed[i] = i != 3u;
    likely[i] = 0.995f;
  }
  for (uint32_t n = 1; n <= MGDF_MAX_VERIFY; ++n) {
    assert(mgdf_verify_rows(&mgdf_m5_max, confident, n, 0) == n);
    assert(mgdf_verify_rows(&mgdf_m5_max, uncertain, n, 0) == (n < 2u ? n : 2u));
    assert(mgdf_verify_rows(&mgdf_m5_max, mixed, n, 0) == (n < 4u ? n : 4u));
  }
  // Attention makes each extra row dearer in a long conversation.
  assert(mgdf_verify_rows(&mgdf_m5_max, likely, MGDF_MAX_VERIFY, 100000) <
         mgdf_verify_rows(&mgdf_m5_max, likely, MGDF_MAX_VERIFY, 1000));
  float third[] = {1.0f, 0.5f, 0.3f, 0.5f};
  float fallback[] = {0.25f, 0.9f, 0.95f, 0.9f};
  assert(mgdf_verify_rows(&mgdf_m5_max, third, 5, 0) == 3);
  assert(mgdf_verify_rows(&mgdf_m5_max, fallback, 5, 0) == 2);
  assert(mgdf_verify_rows(&mgdf_m5_max, confident, MGDF_MAX_VERIFY + 1u, 0) == MGDF_MAX_VERIFY);
  // On matrix kernels 9 rows cost as much as 16, about twice as much as five.
  const mgdf_costs matrix = {
      {0, 0, 46, 48, 52, 60, 83, 83, 83, 120, 120, 120, 120, 120, 120, 120, 120}, 0.1};
  for (uint32_t i = 0; i < MGDF_MAX_VERIFY - 1u; ++i)
    likely[i] = i < 7u ? 1.0f : 0.8f;
  assert(mgdf_verify_rows(&mgdf_m5_max, likely, MGDF_MAX_VERIFY, 0) > 8);
  assert(mgdf_verify_rows(&matrix, likely, MGDF_MAX_VERIFY, 0) == 8);
  assert(mgdf_verify_rows(&matrix, confident, MGDF_MAX_VERIFY, 0) == MGDF_MAX_VERIFY);
  check_saved_costs(&matrix);
  mg15_draft d = {.slots = 4095 + MGDF_BLOCK};
  mg15_graph g = {.capacity = 65536, .draft = &d};
  g.cfg = (mg15_config){.layers = 52, .hidden = MGDF_H, .vocab = MGDF_VOCAB,
                         .intermediate = MGDF_FF, .heads = 32, .kv_heads = 2,
                         .head_dim = 128, .sliding_window = MGDF_WINDOW};
  for (uint32_t i = 0; i < g.cfg.layers; ++i) {
    g.cfg.is_sliding[i] = i % 4 != 3;
    g.layers[i].slots = g.cfg.is_sliding[i] ? 4095 : g.capacity;
    g.layers[i].input_norm = 3000 + i;
    g.layers[i].post_attn_norm = 3100 + i;
    g.layers[i].pre_ff_norm = 3200 + i;
    g.layers[i].post_ff_norm = 3300 + i;
  }
  int next = 1;
  g.scratch = (qd_scratch_pool){.context = &next, .create = count_alloc, .lowest_handle = 1};
  assert(!mg15_graph_prime(&g, 2048u, ops, MG15_MAX_OPS));
  uint64_t primed = g.scratch.bytes;
  assert(primed > 0);
  uint32_t n = 0;
  // Test the prefill threshold, partial and exact 32-row tiles, and a
  // full chunk. The assistant also appends five pairs of K/V projections.
  static const uint32_t sizes[] = {16, 1023, 1024, 1025, 1055, 1056, 1087, 1088, 2048};
  g.tap = 4096u; // Full-layer inspection retains every projection.
  for (size_t t = 0; t < sizeof sizes / sizeof sizes[0]; ++t) {
    uint32_t rows = sizes[t];
    assert(!mg15_graph_build(&g, 32019u, rows, 1, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
    uint32_t fused = 0, direct = 0, staged = 0, gate_staged = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const qd_op *op = &ops[i];
      uint32_t k = op->params[0], channels = op->params[1];
      int gate = !strcmp(op->kernel, "mg15_direct_swiglu");
      if (gate || !strcmp(op->kernel, "mg15_direct_q4")) {
        assert(k == MGDF_H || (k == MGDF_Q && channels == MGDF_H));
        assert(op->params[2] == rows && op->count == (gate ? 8u : 5u));
        assert(op->groups[0] * (gate ? 32u : 64u) == channels);
        assert(op->groups[1] == (rows + 31u) / 32u);
        assert(op->groups[2] == 1u && op->width == 64u);
        if (gate) {
          assert(channels == MGDF_FF);
          ++fused;
        } else {
          ++direct;
        }
      } else if (!strcmp(op->kernel, "mg15_q4_staged")) {
        if (rows >= 1024u) {
          assert(k == MGDF_FF || k == MGDF_TAPS * MGDF_H);
          assert(channels == MGDF_H && op->width == 128u);
        }
        ++staged;
      } else if (!strcmp(op->kernel, "mg15_q4_swiglu")) {
        ++gate_staged;
      }
    }
    uint32_t expected = 5u * g.cfg.layers + 2u * MGDF_LAYERS;
    assert(fused == (rows < 1024u ? 0u : g.cfg.layers));
    assert(direct == (rows < 1024u ? 0u : expected));
    assert(fused + gate_staged == g.cfg.layers);
    assert(direct + staged == expected + g.cfg.layers + 1u);
  }
  // Only the final output tile may shrink. The target and assistant
  // append every prompt row, including intermediate chunks with no logits.
  g.tap = 0;
  for (size_t t = 0; t < sizeof sizes / sizeof sizes[0]; ++t) {
    uint32_t rows = sizes[t];
    for (int logits = 0; logits <= 1; ++logits) {
      assert(!mg15_graph_build(&g, 2305u, rows, logits, ops, MG15_MAX_OPS, &n));
      assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
      uint32_t keep = rows >= 1024u ? 64u + rows % 64u : rows;
      uint32_t appends = 0, copies = 0, attn = 0, taps = 0, outputs = 0;
      for (uint32_t j = 0; j < n; ++j) {
        const qd_op *op = &ops[j];
        if (!strcmp(op->kernel, "mg15_draft_tap")) {
          assert(op->groups[1] == rows);
          ++taps;
        } else if (!strcmp(op->kernel, "mg15_kv_append")) {
          assert(op->params[1] == rows && op->params[2] == 2305u);
          ++appends;
        } else if (!strcmp(op->kernel, "mg15_copy_row") && op->buffers[0] == op->buffers[1]) {
          uint32_t dim = copies ? MGDF_Q : MGDF_H;
          assert(op->params[0] == keep * dim && op->params[1] == (rows - keep) * dim);
          assert(op->params[2] == 0 && op->params[1] >= op->params[0]);
          ++copies;
        } else if (!strncmp(op->kernel, "mg15_prefill_", 13)) {
          uint32_t m = ++attn == g.cfg.layers ? keep : rows;
          assert(op->params[0] == 2305u + rows - m && op->params[1] == m);
          assert(op->groups[1] == (m + 15u) / 16u);
        } else if (!strcmp(op->kernel, "mg15_argmax")) {
          ++outputs;
        }
      }
      assert(appends == g.cfg.layers + MGDF_LAYERS && taps == MGDF_TAPS);
      assert(copies == (logits && keep < rows ? 3u : 0u));
      assert(attn == g.cfg.layers - !logits && outputs == (uint32_t)logits);
    }
  }
  for (uint32_t rows = 2; rows <= MGDF_MAX_VERIFY; ++rows) {
    assert(!mg15_graph_build(&g, 32019u, rows, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan));
    uint32_t taps = 0, head = 0, inputs = 0, projections = 0, residuals = 0;
    uint32_t attention = 0;
    uint32_t sum = 0, input = 0, elements = 0, tiles = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const qd_op *op = &ops[i];
      if (!strcmp(op->kernel, "mg15_verify_sums")) {
        input = op->buffers[0];
        sum = op->buffers[1];
        elements = op->groups[0] * op->width * 16u;
        assert(sum && op->count == 2);
        ++inputs;
      } else if (!strncmp(op->kernel, "mg15_verify_", 12)) {
        assert(op->count == 6 && op->buffers[0] == input && op->buffers[5] == sum);
        assert(elements == rows * op->params[0] && op->params[2] == rows);
        assert((uint64_t)op->params[0] * op->params[1] <= UINT32_MAX);
        assert(!(op->params[0] % 512u) && !(op->params[1] % 4u));
        assert(op->groups[0] * (op->width / 32u) * 2u == op->params[1]);
        ++projections;
      } else if (!strcmp(op->kernel, "mg15_tile_q4")) {
        assert(rows >= MGDF_TILE && op->count == 5 && op->params[2] == rows);
        assert((uint64_t)op->params[0] * op->params[1] <= UINT32_MAX);
        assert(!(op->params[0] % 256u) && op->width == 32u);
        assert(op->groups[0] * 32u == op->params[1]);
        ++tiles;
      } else {
        sum = 0;
      }
      if (strstr(op->kernel, "_gqa_")) {
        assert(attention < g.cfg.layers);
        int local = g.cfg.is_sliding[attention++];
        uint32_t pack = rows >= 5u ? 4u : local ? 1u : 2u;
        const char *name = local
            ? (pack == 4u ? "mg15_local_gqa_quad" : "mg15_local_gqa_parts")
            : (pack == 4u ? "mg15_global_gqa_quad" : "mg15_global_gqa_pair");
        assert(!strcmp(op->kernel, name));
        assert(op->groups[0] * (op->width / 32u) * pack == g.cfg.heads);
        assert(op->groups[1] == op->params[1] && op->groups[2] == rows);
      }
      if (!strcmp(op->kernel, "mg15_residual_norm")) {
        uint32_t j = residuals / 2u;
        int ff = residuals & 1u;
        assert(j < g.cfg.layers);
        uint32_t next = !ff ? g.layers[j].pre_ff_norm :
                        j + 1u < g.cfg.layers ? g.layers[j + 1u].input_norm : g.dummy;
        assert(op->buffers[2] == (ff ? g.layers[j].post_ff_norm : g.layers[j].post_attn_norm));
        assert(op->buffers[3] == next && op->params[3] == (next != g.dummy));
        assert(op->width == 256 && op->groups[1] == rows);
        ++residuals;
      }
      if (!strcmp(ops[i].kernel, "mg15_draft_tap")) {
        assert(ops[i].params[2] == taps && ops[i].groups[1] == rows);
        ++taps;
      }
      if (!strcmp(ops[i].kernel, "mg15_argmax")) {
        assert(ops[i].groups[1] == rows);
        ++head;
      }
    }
    assert(taps == MGDF_TAPS && head == 1);
    assert(attention == g.cfg.layers);
    assert(residuals == g.cfg.layers * 2u);
    if (rows < MGDF_TILE)
      assert(inputs && projections > inputs && !tiles);
    else
      assert(!inputs && !projections && tiles > 8u * g.cfg.layers);
    assert(!mgdf_graph(&g, 32019u, rows - 1u, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan));
    const qd_op *vocab = &ops[n - 4];
    if (rows == 2u) {
      assert(!strcmp(vocab->kernel, "mg15_q4_matvec_m1"));
    } else if (rows > MGDF_TILE) {
      assert(!strcmp(vocab->kernel, "mg15_tile_q4") && vocab->params[2] == rows - 1u);
    } else {
      assert(!strcmp(ops[n - 5].kernel, "mg15_verify_sums"));
      assert(!strncmp(vocab->kernel, "mg15_verify_", 12));
      assert(vocab->params[2] == rows - 1u);
    }
    assert(vocab->params[1] == MGDF_VOCAB);
    assert(!strcmp(ops[n - 1].kernel, "vocab_topk_pass2_16"));
    assert(ops[n - 1].groups[1] == rows - 1u && g.scratch.bytes == primed);
    d.shortlist = 69732u;
    d.channels = 4096u;
    assert(!mgdf_graph(&g, 32019u, rows - 1u, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan));
    vocab = &ops[n - 4];
    if (rows == 2u) {
      assert(!strcmp(vocab->kernel, "mg15_q4_matvec_m1"));
      assert(vocab->params[1] == MGDF_VOCAB);
    } else if (rows > MGDF_TILE) {
      assert(!strcmp(vocab->kernel, "mg15_tile_short"));
      assert(vocab->params[1] == d.shortlist && vocab->params[2] == rows - 1u);
      assert(vocab->count == 6 && vocab->buffers[5] == d.channels);
      assert(vocab->groups[0] == (d.shortlist + 31u) / 32u);
      assert(ops[n - 2].params[0] == d.shortlist);
    } else {
      char name[32];
      snprintf(name, sizeof name, "mg15_short_%u", rows - 1u);
      assert(!strcmp(vocab->kernel, name));
      assert(vocab->params[1] == d.shortlist && vocab->params[2] == rows - 1u);
      assert(vocab->count == 7 && vocab->buffers[6] == d.channels);
      assert(vocab->groups[0] * (vocab->width / 32u) * 2u == d.shortlist);
      assert(ops[n - 2].params[0] == d.shortlist);
    }
    assert(g.scratch.bytes == primed);
    d.shortlist = d.channels = 0u;
  }
  d.shortlist = 63;
  d.channels = 4096;
  assert(mgdf_graph(&g, 0, 3, ops, MG15_MAX_OPS, &n));
  d.shortlist = MGDF_VOCAB + 4u;
  assert(mgdf_graph(&g, 0, 3, ops, MG15_MAX_OPS, &n));
  d.shortlist = 65536;
  d.channels = 0;
  assert(mgdf_graph(&g, 0, 3, ops, MG15_MAX_OPS, &n));
  d.shortlist = 0;
  assert(mgdf_graph(&g, 0, 0, ops, MG15_MAX_OPS, &n));
  // Exercise both sides of the first tile and the partition cap,
  // then the window limit and the ring crossing with a partial tail.
  static const struct {
    uint32_t prefix, parts;
  } spans[] = {{0, 1}, {16, 1}, {17, 2}, {464, 15}, {465, 16},
               {2047, 16}, {2048, 16}, {4105, 16}, {32019, 16}};
  for (size_t i = 0; i < sizeof spans / sizeof spans[0]; ++i) {
    assert(!mgdf_graph(&g, spans[i].prefix, 4u, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
    uint32_t matrices = 0, merges = 0;
    for (uint32_t j = 0; j < n; ++j) {
      const qd_op *op = &ops[j];
      if (!strcmp(op->kernel, "mg15_draft_q4")) {
        assert(!(op->params[0] % 256u) && op->params[2] == MGDF_BLOCK);
        assert(op->groups[0] * op->width == op->params[1]);
        assert(op->groups[1] == 1u && op->groups[2] == 1u);
        assert(op->width == 32u || op->width == 64u);
        ++matrices;
      } else if (!strcmp(op->kernel, "mg15_draft_parts")) {
        assert(op->groups[2] == spans[i].parts && op->params[6] == spans[i].parts);
        assert(op->params[0] == spans[i].prefix && op->params[1] == MGDF_BLOCK);
        assert(j + 1u < n);
        const qd_op *merge = &ops[j + 1u];
        assert(!strcmp(merge->kernel, "mg15_attn_merge"));
        assert(merge->buffers[0] == op->buffers[3]);
        assert(merge->params[0] == spans[i].parts && merge->groups[1] == MGDF_BLOCK);
        ++merges;
      }
    }
    assert(matrices == 7u * MGDF_LAYERS && merges == MGDF_LAYERS);
  }
  assert(mgdf_graph(&g, 0, MGDF_MAX_VERIFY, ops, MG15_MAX_OPS, &n));
  assert(mg15_graph_build(&g, 0, MGDF_MAX_VERIFY + 1, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
  // Even with aligned dimensions a larger vocabulary could wrap the
  // 32-bit weight index. Reject that shape before GPU submission.
  g.cfg.vocab = (UINT32_MAX / MGDF_H + 64u) & ~63u;
  assert(mg15_graph_build(&g, 0, 2, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
  assert(strstr(g.error, "invalid verification matrix"));
  g.cfg.vocab = MGDF_VOCAB;
  g.draft = NULL;
  assert(mg15_graph_build(&g, 0, 2, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
  // Copy-only verification and bulk copy graphs (32/64/128 rows) + head chunks.
  g.can_verify = 1;
  g.bulk_x = 4097u;
  g.int8_prefill = 1;
  qd_scratch_free(&g.scratch);
  g.scratch = (qd_scratch_pool){.context = &next, .create = count_alloc, .lowest_handle = 1};
  assert(!mg15_graph_prime(&g, 4u, ops, MG15_MAX_OPS));
  primed = g.scratch.bytes;
  assert(!mg15_graph_build(&g, 32019u, 4, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
  assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
  check_kernels(&g, ops, n);
  static const uint32_t bulk_sizes[] = {MG15_BULK_MIN, MG15_BULK_MID, MG15_BULK_MAX};
  for (size_t i = 0; i < sizeof bulk_sizes / sizeof *bulk_sizes; ++i) {
    uint32_t rows = bulk_sizes[i];
    assert(!mg15_graph_build(&g, 32019u, rows, MG15_BULK, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
    check_kernels(&g, ops, n);
    // Bulk copy stays in BF16 (no int8_* ops) and ends by copying x into bulk_x.
    for (uint32_t j = 0; j < n; ++j)
      assert(strncmp(ops[j].kernel, "int8_", 5));
    assert(!strcmp(ops[n - 1].kernel, "mg15_copy_row") &&
           ops[n - 1].buffers[1] == g.bulk_x &&
           ops[n - 1].params[0] == rows * MGDF_H);
  }
  for (uint32_t off = 0; off < MG15_BULK_MAX; off += MGDF_MAX_VERIFY) {
    assert(!mg15_head_graph_build(&g, off, MGDF_MAX_VERIFY, ops, MG15_MAX_OPS, &n));
    assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
    check_kernels(&g, ops, n);
    assert(n == 5u && !strcmp(ops[0].kernel, "mg15_copy_row") &&
           ops[0].buffers[0] == g.bulk_x && ops[0].params[1] == off * MGDF_H);
    assert(!strcmp(ops[2].kernel, "mg15_tile_q4") && ops[2].params[2] == MGDF_MAX_VERIFY);
    assert(!strcmp(ops[4].kernel, "mg15_argmax") && ops[4].groups[1] == MGDF_MAX_VERIFY);
  }
  assert(mg15_graph_build(&g, 0, 16, MG15_BULK, ops, MG15_MAX_OPS, &n));
  assert(mg15_head_graph_build(&g, MG15_BULK_MAX, 1, ops, MG15_MAX_OPS, &n));
  g.can_verify = 0;
  g.bulk_x = 0;
  g.int8_prefill = 0;
  qd_scratch_free(&g.scratch);
}

// Every op has a signature with its buffer count, so the barrier planner
// does not fence it as unknown, and its pipeline is compiled at load.
static void check_kernels(const mg15_graph *g, const qd_op *ops, uint32_t n) {
  const char *compiled[MG15_MAX_KERNELS];
  uint32_t count = mg15_graph_kernels(g, compiled);
  assert(count && count < MG15_MAX_KERNELS);
  for (uint32_t i = 0; i < n; ++i) {
    const qd_signature *s = qd_lookup(ops[i].kernel);
    uint32_t j = 0;
    while (j < count && strcmp(compiled[j], ops[i].kernel))
      ++j;
    if (!s || s->count != ops[i].count || j == count)
      fprintf(stderr, "%s: %u buffers\n", ops[i].kernel, ops[i].count);
    assert(s && s->count == ops[i].count && j < count);
  }
}

// Affine projections of a graph, and kernels that only read packed INT4.
static uint32_t count_affine(const qd_op *ops, uint32_t n, uint32_t *packed, uint32_t *gated) {
  uint32_t affine = 0;
  *packed = *gated = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const char *name = ops[i].kernel;
    affine += !strncmp(name, "affine_", 7) && strcmp(name, "affine_embed");
    *gated += strstr(name, "affine_") && strstr(name, "_swiglu");
    *packed += strstr(name, "_q4") && !strncmp(name, "mg15_", 5);
    *packed += !strncmp(name, "mg15_direct", 11) || !strncmp(name, "mg15_verify", 11);
  }
  return affine;
}

static void test_affine_graphs(qd_op *ops, uint8_t *plan) {
  static const uint8_t bits[] = {4, 5, 6, 8};
  static const uint32_t sizes[] = {1, 2, 3, 4, 5, 6, 15, 16, 17, 64, 129, 1024, 1087, 2048};
  static mg15_draft d = {.slots = 4095 + MGDF_BLOCK};
  static mg15_graph g;
  g.capacity = 65536;
  g.cfg = (mg15_config){.layers = 52, .hidden = MGDF_H, .vocab = MGDF_VOCAB,
                        .intermediate = MGDF_FF, .heads = 32, .kv_heads = 2,
                        .head_dim = 128, .sliding_window = MGDF_WINDOW,
                        .rms_norm_eps = 1e-5f, .affine = 1};
  // Eight uniform formats, a mixed file whose layers fuse the SwiGLU, and one
  // with a layer whose gate and up projections differ.
  for (uint32_t file = 0; file < 10; ++file)
    for (int draft = 0; draft <= 1; ++draft) {
      qd_affine f = {.bits = bits[file % 4], .group = 64,
                     .table = file / 4 == 1 ? QD_TYPE_F16 : QD_TYPE_BF16};
      g.cfg.embed = g.cfg.head = f;
      for (uint32_t i = 0; i < g.cfg.layers; ++i) {
        g.cfg.is_sliding[i] = i % 4 != 3;
        g.layers[i].slots = g.cfg.is_sliding[i] ? 4095 : g.capacity;
        for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w) {
          g.cfg.projection[i][w] = f;
          if (file >= 8 && w != MG15_MLP_GATE && w != MG15_MLP_UP)
            g.cfg.projection[i][w].bits = bits[(i + w) % 4];
        }
      }
      if (file == 9)
        g.cfg.projection[7][MG15_MLP_UP].bits = 6;
      mg15_graph_formats(&g);
      // Affine g64 4/8-bit files opt into 8-bit prefill only when requested;
      // keep this pass on BF16 and exercise affine INT8 in test_int8 below.
      g.int8_prefill = 0;
      assert(!mg15_graph_int8(&g));
      assert(g.head.format.bits == f.bits && g.embed.format.table == f.table);
      for (uint32_t i = 0; i < g.cfg.layers; ++i)
        for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w)
          assert(qd_affine_equal(mg15_layer_matrix(&g.layers[i], w)->format,
                                 g.cfg.projection[i][w]));
      g.draft = draft ? &d : NULL;
      int next = 1;
      g.scratch = (qd_scratch_pool){.context = &next, .create = count_alloc, .lowest_handle = 1};
      if (mg15_graph_prime(&g, 2048u, ops, MG15_MAX_OPS))
        fprintf(stderr, "%s\n", g.error);
      assert(!g.error[0]);
      uint64_t primed = g.scratch.bytes;
      uint32_t n = 0, packed, gated;
      for (size_t t = 0; t < sizeof sizes / sizeof *sizes; ++t)
        for (int logits = 0; logits <= 1; ++logits) {
          uint32_t rows = sizes[t];
          assert(!mg15_graph_build(&g, 32019u, rows, logits, ops, MG15_MAX_OPS, &n));
          assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
          check_kernels(&g, ops, n);
          uint32_t split = rows < 16u ? 52u : file == 9;
          uint32_t affine = count_affine(ops, n, &packed, &gated);
          // Without logits the last layer only appends its keys and values.
          uint32_t skipped = logits ? 0u : 5u + (rows < 16u);
          assert(gated == (rows < 16u ? 0u : 52u - split - !logits));
          assert(affine == 52u * 7u + split + (logits ? 1u : 0u) - skipped);
          // The assistant's projections of the prompt stay packed.
          assert(!packed == !draft);
          assert(!strcmp(ops[0].kernel, "affine_embed") && ops[0].params[2]);
          assert(ops[0].params[3] == f.bits && ops[0].params[4] == 64u);
          assert(ops[0].params[5] == (f.table == QD_TYPE_F16));
        }
      for (uint32_t rows = 2; draft && rows <= MGDF_MAX_VERIFY; ++rows) {
        assert(!mg15_graph_build(&g, 32019u, rows, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
        assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
        check_kernels(&g, ops, n);
        assert(count_affine(ops, n, &packed, &gated) == 52u * 8u - gated + 1u);
        // Rows that must match single-row decode use the same family.
        const char *head = qd_affine_kernels(f)[rows <= 5 ? rows - 1 : QD_AFFINE_TILE];
        uint32_t heads = 0;
        for (uint32_t i = 0; i < n; ++i)
          if (ops[i].params[1] == MGDF_VOCAB && ops[i].params[0] == MGDF_H) {
            assert(!strcmp(ops[i].kernel, head));
            ++heads;
          }
        assert(heads == 1);
        // The assistant reads the raw affine embedding and scores with the
        // target's affine head, always over the full vocabulary.
        assert(!mgdf_graph(&g, 32019u, rows - 1u, ops, MG15_MAX_OPS, &n));
        assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
        check_kernels(&g, ops, n);
        assert(count_affine(ops, n, &packed, &gated) == 1u && packed && !gated);
        assert(!strcmp(ops[0].kernel, "affine_embed") && !ops[0].params[2]);
        assert(!strcmp(ops[n - 4].kernel,
                       qd_affine_kernels(f)[rows <= 6 ? rows - 2 : QD_AFFINE_TILE]));
        // One proposal never uses the shortlist.
        d.shortlist = 69732u;
        d.channels = 4096u;
        assert(!mgdf_graph(&g, 32019u, rows - 1u, ops, MG15_MAX_OPS, &n) == (rows == 2u));
        d.shortlist = d.channels = 0u;
        g.error[0] = 0;
      }
      qd_scratch_free(&g.scratch);
    }
  // A shape the affine kernels cannot read fails instead of running.
  g.cfg.projection[3][MG15_K].table = 0;
  mg15_graph_formats(&g);
  int next = 1;
  g.scratch = (qd_scratch_pool){.context = &next, .create = count_alloc, .lowest_handle = 1};
  uint32_t n = 0;
  assert(mg15_graph_build(&g, 0, 1, 1, ops, MG15_MAX_OPS, &n));
  assert(strstr(g.error, "no affine kernel for a"));
  qd_scratch_free(&g.scratch);
}

// Prompt batches on 8-bit inputs: every target projection from 64 rows up, one
// pack per distinct input, and nothing else.
static void test_int8(qd_op *ops, uint8_t *plan) {
  mg15_draft d = {.slots = 4095 + MGDF_BLOCK};
  mg15_graph g = {.capacity = 65536, .draft = &d, .int8_prefill = 1};
  g.cfg = (mg15_config){.layers = 52, .hidden = MGDF_H, .vocab = MGDF_VOCAB,
                         .intermediate = MGDF_FF, .heads = 32, .kv_heads = 2,
                         .head_dim = 128, .sliding_window = MGDF_WINDOW};
  for (uint32_t i = 0; i < g.cfg.layers; ++i) {
    mg15_layer_handles *l = &g.layers[i];
    g.cfg.is_sliding[i] = i % 4 != 3;
    l->slots = g.cfg.is_sliding[i] ? 4095 : g.capacity;
    l->mlp_gate = (mg15_matrix){.packed = 5001, .scale = 5002, .offset = 5003};
    l->mlp_up = (mg15_matrix){.packed = 5004, .scale = 5005, .offset = 5006};
  }
  int next = 0;
  g.scratch = (qd_scratch_pool){.context = &next, .create = sized_alloc, .lowest_handle = 1};
  assert(!mg15_graph_prime(&g, 2048u, ops, MG15_MAX_OPS));
  uint64_t primed = g.scratch.bytes;
  static const uint32_t sizes[] = {1,  8,   15,  16,   63,   64,   65,   127,
                                   128, 500, 1023, 1024, 1025, 1087, 2047, 2048};
  for (size_t t = 0; t < sizeof sizes / sizeof *sizes; ++t)
    for (int logits = 0; logits <= 1; ++logits) {
      uint32_t rows = sizes[t], n = 0, packs = 0, products = 0, glu = 0, bf16 = 0;
      uint32_t input = 0, codes = 0, steps = 0, m = 0, k = 0;
      assert(!mg15_graph_build(&g, 2305u, rows, logits, ops, MG15_MAX_OPS, &n));
      assert(!qd_plan_ops(ops, n, plan) && g.scratch.bytes == primed);
      check_kernels(&g, ops, n);
      for (uint32_t i = 0; i < n; ++i) {
        const qd_op *op = &ops[i];
        if (!strcmp(op->kernel, "int8_pack")) {
          input = op->buffers[0], codes = op->buffers[1], steps = op->buffers[2];
          k = op->params[0], m = op->params[2];
          assert(op->groups[0] == k / 256u && op->groups[1] == (m + 63u) / 64u * 64u);
          assert(sizes_by_handle[input] >= (uint64_t)k * m * 2u);
          assert(sizes_by_handle[codes] >= (uint64_t)k * op->groups[1]);
          assert(sizes_by_handle[steps] >= (uint64_t)k / 256u * op->groups[1] * 16u);
          ++packs;
        } else if (!strncmp(op->kernel, "int8_", 5)) {
          // It reads the codes last packed, for the same shape.
          assert(op->count == 6 && op->buffers[0] == codes && op->buffers[5] == steps);
          assert(op->params[0] == k && op->params[2] == m && op->width == 128u);
          assert(op->groups[0] * 64u == op->params[1] && op->groups[1] == (m + 63u) / 64u);
          assert(op->buffers[4] != codes && op->buffers[4] != steps);
          if (strcmp(op->kernel, "int8_packed_q4")) {
            // The gate's product is in place before the up projection folds it.
            assert(!strcmp(ops[i - 1].kernel, "int8_packed_q4") && plan[i]);
            assert(ops[i - 1].buffers[4] == op->buffers[4] && ops[i - 1].buffers[1] == 5001);
            assert(op->buffers[1] == 5004 && op->params[1] == MGDF_FF);
            ++glu;
          }
          ++products;
        } else if (!strcmp(op->kernel, "mg15_q4_staged") || !strcmp(op->kernel, "mg15_direct_q4") ||
                   !strcmp(op->kernel, "mg15_q4_swiglu") || !strcmp(op->kernel, "mg15_direct_swiglu")) {
          ++bf16;
        } else {
          assert(!codes || (op->buffers[0] != codes && op->buffers[0] != steps));
        }
      }
      // Without logits the last layer stops at its keys and values.
      uint32_t full = g.cfg.layers - !logits, assistant = 1u + 2u * MGDF_LAYERS;
      int on = rows >= 64u;
      assert(packs == (on ? 4u * full + !logits : 0u));
      assert(products == (on ? 8u * full + 2u * !logits : 0u) && glu == (on ? full : 0u));
      if (rows >= 16u)
        assert(bf16 == assistant + (on ? 0u : 7u * full + 2u * !logits));
    }
  // Drafts are verified on the decode path.
  uint32_t n = 0;
  assert(!mg15_graph_build(&g, 100u, MGDF_MAX_VERIFY, MG15_VERIFY, ops, MG15_MAX_OPS, &n));
  for (uint32_t i = 0; i < n; ++i)
    assert(strncmp(ops[i].kernel, "int8_", 5));
  qd_scratch_free(&g.scratch);

  // MLX affine g64 4-bit and 8-bit checkpoints opt into block-64 INT8 prefill.
  mg15_graph ga = {.capacity = 65536, .int8_prefill = 1};
  ga.cfg = (mg15_config){.layers = 52, .hidden = MGDF_H, .vocab = MGDF_VOCAB,
                         .intermediate = MGDF_FF, .heads = 32, .kv_heads = 2,
                         .head_dim = 128, .sliding_window = MGDF_WINDOW,
                         .rms_norm_eps = 1e-5f, .affine = 1};
  qd_affine q4f = {.bits = 4, .group = 64, .table = QD_TYPE_F16};
  qd_affine q8f = {.bits = 8, .group = 64, .table = QD_TYPE_BF16};
  ga.cfg.embed = ga.cfg.head = q4f;
  for (uint32_t i = 0; i < ga.cfg.layers; ++i) {
    ga.cfg.is_sliding[i] = i % 4 != 3;
    ga.layers[i].slots = ga.cfg.is_sliding[i] ? 4095 : ga.capacity;
    for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w)
      ga.cfg.projection[i][w] = (w == MG15_O) ? q8f : q4f;
  }
  mg15_graph_formats(&ga);
  assert(mg15_graph_int8(&ga));
  next = 0;
  ga.scratch = (qd_scratch_pool){.context = &next, .create = sized_alloc, .lowest_handle = 1};
  assert(!mg15_graph_prime(&ga, 2048u, ops, MG15_MAX_OPS));
  assert(!mg15_graph_build(&ga, 0u, 128u, 1, ops, MG15_MAX_OPS, &n));
  assert(!qd_plan_ops(ops, n, plan));
  check_kernels(&ga, ops, n);
  uint32_t p64 = 0, q4_g64 = 0, q8_g64 = 0, glu_g64 = 0;
  for (uint32_t i = 0; i < n; ++i) {
    p64 += !strcmp(ops[i].kernel, "int8_pack_g64");
    q4_g64 += !strcmp(ops[i].kernel, "int8_affine_q4_g64_f16");
    q8_g64 += !strcmp(ops[i].kernel, "int8_affine_q8_g64");
    glu_g64 += !strcmp(ops[i].kernel, "int8_affine_q4_g64_swiglu_f16");
  }
  assert(p64 == 52u * 4u && q8_g64 == 52u && glu_g64 == 52u && q4_g64 == 52u * 6u);
  qd_scratch_free(&ga.scratch);
}

int main(void) {
  const char *tmp = getenv("TMPDIR");
  char dir[1024];
  snprintf(dir, sizeof dir, "%s/quench-mg15-test-XXXXXX", tmp && *tmp ? tmp : "/tmp");
  assert(mkdtemp(dir));

  const char *good_cfg =
      "{"
      "\"model_type\":\"muse_glimmer\","
      "\"quantization_config\":{\"quant_method\":\"fractional_q4\",\"format\":\"packed\",\"bits\":4,\"group_size\":256},"
      "\"text_config\":{"
      "\"model_type\":\"muse_glimmer_text\","
      "\"hidden_size\":256,\"intermediate_size\":256,\"vocab_size\":64,"
      "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":2,"
      "\"head_dim\":128,\"sliding_window\":2048,\"max_position_embeddings\":4096,"
      "\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"qk_scale_factor\":3.87,"
      "\"output_multiplier\":0.19611613513818404,\"final_logit_softcapping\":20.0,"
      "\"hidden_activation\":\"silu\",\"attention_bias\":false,\"tie_word_embeddings\":false,"
      "\"layer_types\":[\"sliding_attention\",\"full_attention\"],"
      "\"layer_rope_theta\":[500000.0,0]"
      "}}";
  write_text(dir, "config.json", good_cfg);
  write_synthetic_shard(dir, 0);

  test_gguf(dir);

  char err[512];
  mg15_config c;
  assert(!mg15_parse_config(dir, &c, err, sizeof err));
  assert(c.layers == 2 && c.is_sliding[0] && !c.is_sliding[1]);
  assert(c.rope_theta[0] == 500000.0f && c.rope_theta[1] == 0.0f);
  assert(mg15_sliding_layers(&c) == 1);
  assert(mg15_sliding_slots(&c, 4096, 64) == 2048 + 63);
  assert(mg15_sliding_slots(&c, 1024, 64) == 1024);
  assert(!mg15_validate_checkpoint(dir, err, sizeof err));

  // Verify misaligned packed tensor is rejected.
  write_synthetic_shard(dir, 4);
  assert(mg15_validate_checkpoint(dir, err, sizeof err) != 0);
  assert(strstr(err, "8-byte aligned"));

  // Verify bad quant_method, group_size, and NoPE mismatch are rejected.
  write_text(dir, "config.json",
             "{\"model_type\":\"muse_glimmer_text\","
             "\"quantization_config\":{\"quant_method\":\"nvfp4\",\"format\":\"packed\",\"bits\":4,\"group_size\":256}}");
  assert(mg15_parse_config(dir, &c, err, sizeof err) != 0);
  assert(strstr(err, "fractional_q4"));

  write_text(dir, "config.json",
             "{\"model_type\":\"muse_glimmer_text\","
             "\"quantization_config\":{\"quant_method\":\"fractional_q4\",\"format\":\"packed\",\"bits\":4,\"group_size\":64}}");
  assert(mg15_parse_config(dir, &c, err, sizeof err) != 0);
  assert(strstr(err, "group_size"));

  // Verify graph builder, scratch pool reuse across lengths, and barrier planning.
  mg15_graph g = {0};
  g.cfg = c;
  write_text(dir, "config.json", good_cfg);
  assert(!mg15_parse_config(dir, &g.cfg, err, sizeof err));
  g.capacity = 4096;
  g.dummy = g.io_ids = g.logits = g.token = 1u;
  const mg15_matrix ones = {.packed = 1, .scale = 1, .offset = 1};
  int next = 1;
  g.scratch = (qd_scratch_pool){.create = count_alloc, .context = &next, .lowest_handle = 1};
  for (uint32_t i = 0; i < g.cfg.layers; ++i) {
    g.layers[i].kc = g.layers[i].vc = 1u;
    g.layers[i].slots = g.cfg.is_sliding[i] ? 2048 + 255 : 4096;
    g.layers[i].input_norm = g.layers[i].post_attn_norm = 1u;
    g.layers[i].pre_ff_norm = g.layers[i].post_ff_norm = 1u;
    g.layers[i].q = g.layers[i].k = g.layers[i].v = g.layers[i].gate = g.layers[i].o = ones;
    g.layers[i].mlp_gate = g.layers[i].mlp_up = g.layers[i].mlp_down = ones;
  }
  g.embed = g.head = ones;
  g.final_norm = 1u;

  qd_op *ops = calloc(MG15_MAX_OPS, sizeof *ops);
  uint8_t *plan = calloc(MG15_MAX_OPS, sizeof *plan);
  assert(ops && plan);
  assert(!mg15_graph_prime(&g, 256u, ops, MG15_MAX_OPS));
  uint64_t primed = g.scratch.bytes;
  assert(primed > 0);
  uint32_t nops = 0;
  uint32_t shapes[] = {1, 2, 7, 15, 16, 33, 64, 127, 128, 129, 255, 256};
  for (size_t i = 0; i < sizeof shapes / sizeof *shapes; ++i) {
    assert(!mg15_graph_build(&g, 0u, shapes[i], 1, ops, MG15_MAX_OPS, &nops));
    assert(nops > 0);
    unsigned staged = 0, prefill = 0, fused = 0;
    for (uint32_t j = 0; j < nops; ++j) {
      if (!strcmp(ops[j].kernel, "mg15_q4_staged")) {
        ++staged;
        assert(ops[j].groups[1] == (shapes[i] + 63) / 64);
        assert(ops[j].width == 128);
      } else if (!strcmp(ops[j].kernel, "mg15_q4_swiglu")) {
        ++fused;
        assert(ops[j].groups[0] == g.cfg.intermediate / 32);
        assert(ops[j].groups[1] == (shapes[i] + 63) / 64);
        assert(ops[j].width == 128 && ops[j].count == 8);
      } else if (!strncmp(ops[j].kernel, "mg15_prefill_", 13)) {
        ++prefill;
        assert(ops[j].groups[0] == g.cfg.heads && ops[j].width == 32);
        assert(ops[j].groups[1] == (shapes[i] + 15) / 16);
      }
    }
    assert(staged == (shapes[i] >= 16 ? 6 * g.cfg.layers : 0));
    assert(fused == (shapes[i] >= 16 ? g.cfg.layers : 0));
    assert(prefill == (shapes[i] >= 16 ? g.cfg.layers : 0));
    assert(!qd_plan_ops(ops, nops, plan));
    assert(g.scratch.bytes == primed);
    assert(!mg15_graph_build(&g, 2500u, shapes[i], 1, ops, MG15_MAX_OPS, &nops));
    assert(!qd_plan_ops(ops, nops, plan));
    assert(g.scratch.bytes == primed);
  }
  assert(mg15_decode_parts(100, 1, 1, 2048) == 1);
  assert(mg15_decode_parts(3000, 1, 1, 2048) == 16);
  assert(mg15_decode_parts(4096, 1, 0, 2048) == 64);
  // GPU core scaling: 0 and 40 match M5 Max; 10-core scales down; 80-core scales up.
  assert(mg15_decode_parts_for(3000, 1, 1, 2048, 40) == 16);
  assert(mg15_decode_parts_for(4096, 1, 0, 2048, 40) == 64);
  assert(mg15_decode_parts_for(3000, 1, 1, 2048, 10) == 4);
  assert(mg15_decode_parts_for(4096, 1, 0, 2048, 10) == 16);
  assert(mg15_decode_parts_for(3000, 1, 1, 2048, 20) == 8);
  assert(mg15_decode_parts_for(4096, 1, 0, 2048, 20) == 32);
  assert(mg15_decode_parts_for(3000, 1, 1, 2048, 80) == 32);
  assert(mg15_decode_parts_for(8192, 1, 0, 2048, 80) == 128);

  qd_scratch_free(&g.scratch);
  g.scratch = (qd_scratch_pool){.create = count_alloc, .context = &next, .lowest_handle = 1};
  // Production GQA ratio, including an incomplete final query tile.
  g.cfg.heads = 32;
  g.cfg.kv_heads = 2;
  assert(!mg15_graph_build(&g, 2500u, 129u, 1, ops, MG15_MAX_OPS, &nops));
  unsigned local = 0, global = 0;
  for (uint32_t j = 0; j < nops; ++j) {
    if (!strcmp(ops[j].kernel, "mg15_prefill_local")) {
      ++local;
      assert(ops[j].groups[0] == 16 && ops[j].width == 64);
    } else if (!strcmp(ops[j].kernel, "mg15_prefill_global")) {
      ++global;
      assert(ops[j].groups[0] == 8 && ops[j].width == 128);
    }
  }
  assert(local == 1 && global == 1);
  // Verify exactly one output for each contiguous query head, including
  // non-power-of-two head ratios where packing must fall back.
  for (uint32_t group = 1; group <= 16; ++group) {
    g.cfg.heads = 2 * group;
    for (uint32_t m = 1; m <= 4; ++m) {
      assert(!mg15_graph_build(&g, 2500u, m, 1, ops, MG15_MAX_OPS, &nops));
      unsigned seen = 0;
      for (uint32_t j = 0; j < nops; ++j) {
        const qd_op *op = &ops[j];
        if (!strstr(op->kernel, "_gqa_"))
          continue;
        ++seen;
        uint32_t pack = strstr(op->kernel, "quad") ? 4 : strstr(op->kernel, "pair") ? 2 : 1;
        uint32_t queries = pack * (op->width / 32u);
        assert(queries && group % queries == 0);
        assert(op->groups[0] * queries == g.cfg.heads && op->groups[2] == m);
      }
      assert(seen == g.cfg.layers);
    }
  }
  qd_scratch_free(&g.scratch);
  test_assistant(ops, plan);
  test_int8(ops, plan);
  test_affine_graphs(ops, plan);
  test_affine_files(dir);
  free(ops);
  free(plan);
  char rm[1100];
  snprintf(rm, sizeof rm, "%s/config.json", dir);
  unlink(rm);
  snprintf(rm, sizeof rm, "%s/model.safetensors", dir);
  unlink(rm);
  rmdir(dir);
  puts("muse_glimmer_config_test: ok");
  return 0;
}
