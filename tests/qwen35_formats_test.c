// Qwen3.5 in the MLX affine, EXL3 and GGUF formats: the config reader and manifest
// check on small synthetic files, and the kernel each matrix op takes.
// CPU only, no weights.
//
// qwen35_formats_test [MODEL_DIR ...] also checks real files.
#include "gguf_writer.h"

#include "../src/affine_format.h"
#include "../src/checkpoint.h"
#include "../src/qwen35.h"
#include "../src/layer_ops.h"

#include <assert.h>
#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { LAYERS = 4, H = 128, I = 256, V = 512, HEADS = 2, KV = 1, D = 64, KH = 4, DK = 32 };
enum { EXPERTS = 64, ROUTED = 64 };
static char dir[64], error[512];

// ---- A synthetic file -----------------------------------------------------------

typedef struct {
  char module[96];
  uint32_t n, k, bits, group; // bits 0: BF16
  uint32_t experts; // a stack of matrices, if nonzero
} matrix;

typedef struct {
  matrix m[64];
  uint32_t count;
  const char *table; // dtype of the scales and biases
  int mtp;           // add the tensors of a draft head
  uint32_t top_k;    // zero for dense layers
  const char *extra;
  int exl3, extra_weight;
} file;

static matrix *find(file *f, const char *module) {
  for (uint32_t i = 0; i < f->count; i++)
    if (!strcmp(f->m[i].module, module))
      return &f->m[i];
  fprintf(stderr, "no matrix %s\n", module);
  abort();
}

static void add(file *f, uint32_t bits, uint32_t group, uint32_t n, uint32_t k, const char *fmt,
                ...) {
  matrix *m = &f->m[f->count++];
  assert(f->count <= sizeof f->m / sizeof *f->m);
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(m->module, sizeof m->module, fmt, ap);
  va_end(ap);
  m->n = n, m->k = k, m->bits = bits, m->group = group;
}

// Every matrix of the model in one format.
static file matrices(uint32_t bits, uint32_t group, uint32_t top_k) {
  file f = {.table = "BF16", .top_k = top_k};
  const char *P = "language_model.model.";
  const char *shared = top_k ? "shared_expert." : "";
  add(&f, bits, group, V, H, "%sembed_tokens", P);
  add(&f, bits, group, V, H, "language_model.lm_head");
  for (uint32_t i = 0; i < LAYERS; i++) {
    add(&f, bits, group, I, H, "%slayers.%u.mlp.%sgate_proj", P, i, shared);
    add(&f, bits, group, I, H, "%slayers.%u.mlp.%sup_proj", P, i, shared);
    add(&f, bits, group, H, I, "%slayers.%u.mlp.%sdown_proj", P, i, shared);
    if (top_k) {
      add(&f, bits, group, EXPERTS, H, "%slayers.%u.mlp.gate", P, i);
      add(&f, bits, group, 1, H, "%slayers.%u.mlp.shared_expert_gate", P, i);
      add(&f, bits, group, ROUTED, H, "%slayers.%u.mlp.switch_mlp.gate_proj", P, i);
      add(&f, bits, group, ROUTED, H, "%slayers.%u.mlp.switch_mlp.up_proj", P, i);
      add(&f, bits, group, H, ROUTED, "%slayers.%u.mlp.switch_mlp.down_proj", P, i);
      for (uint32_t j = f.count - 3; j < f.count; ++j)
        f.m[j].experts = EXPERTS;
    }
    if (i == 3) {
      add(&f, bits, group, 2 * HEADS * D, H, "%slayers.%u.self_attn.q_proj", P, i);
      add(&f, bits, group, KV * D, H, "%slayers.%u.self_attn.k_proj", P, i);
      add(&f, bits, group, KV * D, H, "%slayers.%u.self_attn.v_proj", P, i);
      add(&f, bits, group, H, HEADS * D, "%slayers.%u.self_attn.o_proj", P, i);
      continue;
    }
    add(&f, bits, group, 3 * KH * DK, H, "%slayers.%u.linear_attn.in_proj_qkv", P, i);
    add(&f, bits, group, KH * DK, H, "%slayers.%u.linear_attn.in_proj_z", P, i);
    add(&f, bits, group, KH, H, "%slayers.%u.linear_attn.in_proj_a", P, i);
    add(&f, bits, group, KH, H, "%slayers.%u.linear_attn.in_proj_b", P, i);
    add(&f, bits, group, H, KH * DK, "%slayers.%u.linear_attn.out_proj", P, i);
  }
  return f;
}

static file uniform(uint32_t bits, uint32_t group) { return matrices(bits, group, 0); }

static char header[1 << 20];
static size_t used;
static uint64_t end;

static void add_header(const char *name, const char *dtype, uint32_t dims, uint32_t a, uint32_t b,
                   uint32_t c) {
  uint64_t size = strstr(dtype, "32") ? 4 : 2;
  size *= (uint64_t)a * (dims > 1 ? b : 1) * (dims > 2 ? c : 1);
  used += (size_t)snprintf(header + used, sizeof header - used,
                           "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%u", used > 1 ? "," : "", name,
                           dtype, a);
  if (dims > 1)
    used += (size_t)snprintf(header + used, sizeof header - used, ",%u", b);
  if (dims > 2)
    used += (size_t)snprintf(header + used, sizeof header - used, ",%u", c);
  used += (size_t)snprintf(header + used, sizeof header - used,
                           "],\"data_offsets\":[%llu,%llu]}", (unsigned long long)end,
                           (unsigned long long)(end + size));
  assert(used < sizeof header);
  end += size;
}

static void layer_vector(uint32_t i, const char *name, uint32_t n) {
  char full[160];
  snprintf(full, sizeof full, "language_model.model.layers.%u.%s", i, name);
  add_header(full, "BF16", 1, n, 0, 0);
}

static void matrix_header(const matrix *m, const char *name, const char *type, uint32_t columns) {
  if (m->experts)
    add_header(name, type, 3, m->experts, m->n, columns);
  else
    add_header(name, type, 2, m->n, columns, 0);
}

static void write_shard(void) {
  char path[128];
  header[used++] = '}';
  uint64_t size = used;
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  FILE *out = fopen(path, "wb");
  assert(out && fwrite(&size, 8, 1, out) == 1 && fwrite(header, 1, used, out) == used);
  assert(!fflush(out) && !ftruncate(fileno(out), (off_t)(8 + used + end)) && !fclose(out));
}

static void exl3_header(const char *base, uint32_t n, uint32_t k, uint32_t bits) {
  char name[160];
  snprintf(name, sizeof name, "%s.trellis", base);
  add_header(name, "I16", 3, k / 16, n / 16, bits * 16);
  snprintf(name, sizeof name, "%s.suh", base);
  add_header(name, "F16", 1, k, 0, 0);
  snprintf(name, sizeof name, "%s.svh", base);
  add_header(name, "F16", 1, n, 0, 0);
  snprintf(name, sizeof name, "%s.mcg", base);
  add_header(name, "I32", 1, 1, 0, 0);
}

static void write_file(const file *f, const char *quantization) {
  char path[128], name[160];
  snprintf(path, sizeof path, "%s/config.json", dir);
  FILE *out = fopen(path, "wb");
  assert(out);
  const char *type = f->top_k ? "_moe" : "";
  fprintf(out,
          "{\"model_type\":\"qwen3_5%s\",%s%s%s\"text_config\":{\"model_type\":\"qwen3_5%s_text\","
          "\"num_hidden_layers\":%d,\"full_attention_interval\":4,\"linear_conv_kernel_dim\":4,"
          "\"linear_num_key_heads\":%d,\"linear_key_head_dim\":%d,\"linear_num_value_heads\":%d,"
          "\"linear_value_head_dim\":%d,\"num_key_value_heads\":%d,\"num_attention_heads\":%d,"
          "\"head_dim\":%d,\"vocab_size\":%d,\"hidden_size\":%d,%s",
          type, f->exl3 ? "\"quantization_config\":{\"quant_method\":\"exl3\"},"
                        : quantization ? "\"quantization\":" : "",
          quantization ? quantization : "",
          quantization ? "," : "", type, LAYERS, KH, DK, KH, DK, KV, HEADS, D, V, H,
          f->extra ? f->extra : "");
  if (f->top_k)
    fprintf(out, "\"num_experts\":%d,\"num_experts_per_tok\":%u,\"moe_intermediate_size\":%d,"
                 "\"shared_expert_intermediate_size\":%d,", EXPERTS, f->top_k, ROUTED, I);
  else
    fprintf(out, "\"intermediate_size\":%d,", I);
  fprintf(out,
          "\"eos_token_id\":2,\"rms_norm_eps\":1e-6,\"tie_word_embeddings\":%s,"
          "\"rope_parameters\":{\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}}}",
          f->exl3 ? "true" : "false");
  assert(!fclose(out));

  used = 1, end = 0, header[0] = '{';
  for (uint32_t i = 0; i < f->count; i++) {
    const matrix *m = &f->m[i];
    snprintf(name, sizeof name, "%s.weight", m->module);
    if (f->exl3) {
      // The 0.8B export keeps the table and small A/B projections in F16.
      if (!i || m->n < 128) {
        add_header(name, "F16", 2, m->n, m->k, 0);
        continue;
      }
      exl3_header(m->module, m->n, m->k, m->bits);
      continue;
    }
    if (!m->bits) {
      matrix_header(m, name, "BF16", m->k);
      continue;
    }
    matrix_header(m, name, "U32", m->k * m->bits / 32);
    snprintf(name, sizeof name, "%s.scales", m->module);
    matrix_header(m, name, f->table, m->k / m->group);
    snprintf(name, sizeof name, "%s.biases", m->module);
    matrix_header(m, name, f->table, m->k / m->group);
  }
  add_header("language_model.model.norm.weight", "BF16", 1, H, 0, 0);
  for (uint32_t i = 0; i < LAYERS; i++) {
    layer_vector(i, "input_layernorm.weight", H);
    layer_vector(i, "post_attention_layernorm.weight", H);
    if (i == 3) {
      layer_vector(i, "self_attn.q_norm.weight", D);
      layer_vector(i, "self_attn.k_norm.weight", D);
      continue;
    }
    layer_vector(i, "linear_attn.A_log", KH);
    layer_vector(i, "linear_attn.dt_bias", KH);
    snprintf(name, sizeof name, "language_model.model.layers.%u.linear_attn.norm.weight", i);
    add_header(name, f->exl3 ? "F32" : "BF16", 1, DK, 0, 0);
    snprintf(name, sizeof name, "language_model.model.layers.%u.linear_attn.conv1d.weight", i);
    add_header(name, "BF16", 3, 3 * KH * DK, f->exl3 ? 1 : 4, f->exl3 ? 4 : 1);
  }
  if (f->extra_weight)
    add_header("language_model.lm_head.unknown", "F16", 1, V, 0, 0);
  if (f->mtp) {
    add_header("language_model.mtp.layers.0.mlp.gate_proj.weight", "U32", 2, I, H * 3 / 32, 0);
    add_header("language_model.mtp.layers.0.mlp.gate_proj.scales", "F16", 2, I, 2, 0);
  }
  write_shard();
}

static int load(q35_config *c, q35_manifest *m) {
  q35_loop none = {0};
  error[0] = 0;
  return q35_config_load(dir, c, error, sizeof error) ||
                 q35_manifest_check(dir, c, &none, m, error, sizeof error)
             ? -1
             : 0;
}

// The file loads, and each matrix has the width it was written with.
static void loads(const file *f, const char *quantization, uint32_t group) {
  q35_config c;
  q35_manifest m;
  write_file(f, quantization);
  if (load(&c, &m)) {
    fprintf(stderr, "%s\n", error);
    abort();
  }
  assert(c.quant_group == group);
  assert(c.top_k == f->top_k && c.inter == I);
  assert(c.experts == (f->top_k ? EXPERTS : 0) && c.moe_inter == (f->top_k ? ROUTED : 0));
  for (uint32_t i = 0; i < f->count; i++) {
    char name[160];
    snprintf(name, sizeof name, "%s.weight", f->m[i].module);
    const q35_tensor *t = q35_manifest_find(&m, name);
    assert(t && t->role && t->bits == f->m[i].bits && (!t->bits || t->group == f->m[i].group));
    if (t->bits) {
      snprintf(name, sizeof name, "%s.scales", f->m[i].module);
      assert(!strcmp(m.tensors[t->scale_index].name, name));
      snprintf(name, sizeof name, "%s.biases", f->m[i].module);
      assert(!strcmp(m.tensors[t->bias_index].name, name));
    }
  }
  assert(m.skipped == (f->mtp ? 2 : 0) && m.bound + m.skipped == m.count);
  q35_manifest_free(&m);
}

static void refuses(const file *f, const char *quantization, const char *first,
                    const char *second) {
  q35_config c;
  q35_manifest m;
  write_file(f, quantization);
  assert(load(&c, &m) == -1);
  if (!strstr(error, first) || !strstr(error, second)) {
    fprintf(stderr, "'%s' has no '%s' or no '%s'\n", error, first, second);
    abort();
  }
}

#define L0 "language_model.model.layers.0."
#define SETTING(BITS, GROUP) "{\"group_size\":" #GROUP ",\"bits\":" #BITS ",\"mode\":\"affine\"}"

// One indexed attention layer. The checkpoint reader folds separate MCG
// expert matrices into four tensors per bank before the manifest sees them.
static void test_exl3_moe(void) {
  enum { hidden = 2048, width = 512, experts = 256 };
  char path[128];
  snprintf(path, sizeof path, "%s/config.json", dir);
  FILE *out = fopen(path, "wb");
  assert(out);
  fputs("{\"model_type\":\"qwen3_5_moe\",\"quantization_config\":{\"quant_method\":\"exl3\"},"
        "\"text_config\":{\"model_type\":\"qwen3_5_moe_text\",\"num_hidden_layers\":1,"
        "\"full_attention_interval\":1,\"linear_conv_kernel_dim\":4,\"linear_num_key_heads\":16,"
        "\"linear_key_head_dim\":128,\"linear_num_value_heads\":32,\"linear_value_head_dim\":128,"
        "\"num_key_value_heads\":2,\"num_attention_heads\":16,\"head_dim\":256,"
        "\"vocab_size\":512,\"hidden_size\":2048,\"num_experts\":256,\"num_experts_per_tok\":8,"
        "\"moe_intermediate_size\":512,\"shared_expert_intermediate_size\":512}}", out);
  assert(!fclose(out));

#define P "model.language_model."
#define L P "layers.0."
  used = 1, end = 0, header[0] = '{';
  add_header(P "embed_tokens.weight", "F16", 2, V, hidden, 0);
  add_header(P "norm.weight", "F16", 1, hidden, 0, 0);
  exl3_header("lm_head", V, hidden, 6);
  add_header(L "input_layernorm.weight", "F16", 1, hidden, 0, 0);
  add_header(L "post_attention_layernorm.weight", "F16", 1, hidden, 0, 0);
  add_header(L "self_attn.q_norm.weight", "F16", 1, 256, 0, 0);
  add_header(L "self_attn.k_norm.weight", "F16", 1, 256, 0, 0);
  exl3_header(L "self_attn.q_proj", 8192, hidden, 4);
  exl3_header(L "self_attn.k_proj", 512, hidden, 4);
  exl3_header(L "self_attn.v_proj", 512, hidden, 4);
  exl3_header(L "self_attn.o_proj", hidden, 4096, 4);
  add_header(L "mlp.gate.weight", "F16", 2, experts, hidden, 0);
  add_header(L "mlp.shared_expert_gate.weight", "F16", 2, 1, hidden, 0);
  for (uint32_t i = 0; i <= experts; ++i) {
    char stem[96], base[128];
    if (i == experts)
      strcpy(stem, L "mlp.shared_expert");
    else
      snprintf(stem, sizeof stem, L "mlp.experts.%u", i);
    snprintf(base, sizeof base, "%s.gate_proj", stem);
    exl3_header(base, width, hidden, 4);
    snprintf(base, sizeof base, "%s.up_proj", stem);
    exl3_header(base, width, hidden, 5);
    snprintf(base, sizeof base, "%s.down_proj", stem);
    exl3_header(base, hidden, width, 4);
  }
  write_shard();
  json_t *fields = json_loadb(header, used, 0, NULL), *map = json_object();
  assert(fields && map);
  const char *key;
  json_t *value;
  json_object_foreach(fields, key, value)
    assert(value && !json_object_set_new(map, key, json_string("model.safetensors")));
  json_decref(fields);
  json_t *index = json_pack("{s:o}", "weight_map", map);
  snprintf(path, sizeof path, "%s/model.safetensors.index.json", dir);
  assert(index && !json_dump_file(index, path, JSON_COMPACT));
  json_decref(index);

  q35_config c;
  q35_manifest m;
  if (load(&c, &m)) {
    fprintf(stderr, "%s\n", error);
    abort();
  }
  assert(c.exl3 && c.top_k == 8 && c.experts == experts && c.moe_inter == width);
  assert(m.bound == m.count && !m.skipped && m.checkpoint);
  assert(q35_manifest_find(&m, L "mlp.switch_mlp.down_proj.offsets")->role);
  assert(q35_manifest_find(&m, L "mlp.shared_expert_gate.weight")->role);
  q35_manifest_free(&m);
  assert(!unlink(path));
  // Without an index the same header must still produce complete banks.
  assert(!load(&c, &m) && m.bound == m.count);
  q35_manifest_free(&m);
  snprintf(path, sizeof path, "%s/config.json", dir);
  json_t *config = json_load_file(path, 0, NULL);
  assert(config && !json_object_set_new(json_object_get(config, "text_config"),
                                        "linear_value_head_dim", json_integer(127)));
  assert(!json_dump_file(config, path, JSON_COMPACT));
  json_decref(config);
  assert(q35_config_load(dir, &c, error, sizeof error) && strstr(error, "GatedDeltaNet"));
#undef L
#undef P

  file f = matrices(4, 0, 8);
  f.exl3 = 1;
  refuses(&f, NULL, "Qwen3.5 MoE EXL3", "8 of 256");
}

static void test_exl3(void) {
  file f = uniform(4, 0);
  f.exl3 = f.mtp = 1;
  find(&f, "language_model.lm_head")->bits = 6;
  q35_config c;
  q35_manifest m;
  write_file(&f, NULL);
  assert(!load(&c, &m));
  assert(c.exl3 && !c.quant_group && c.tied && m.offset_norms && m.checkpoint);
  assert(!strcmp(m.head, "language_model.lm_head.weight"));
  assert(q35_manifest_find(&m, "language_model.lm_head.trellis")->shape[2] == 96);
  assert(q35_manifest_find(&m, L0 "linear_attn.in_proj_qkv.trellis")->role);
  assert(q35_manifest_find(&m, L0 "linear_attn.in_proj_a.weight")->role);
  assert(m.skipped == 2 && m.bound + m.skipped == m.count);
  q35_manifest_free(&m);
  f.extra_weight = 1;
  refuses(&f, NULL, "language_model.lm_head", "unexpected EXL3 tensor");
  f.extra_weight = 0;
  find(&f, L0 "mlp.gate_proj")->n *= 2;
  refuses(&f, NULL, L0 "mlp.gate_proj", "EXL3");
}

static void test_files(void) {
  file f = uniform(0, 0);
  loads(&f, NULL, 0);
  // One setting for the whole file.
  f = uniform(4, 64), loads(&f, SETTING(4, 64), 64);
  f = uniform(5, 64), loads(&f, SETTING(5, 64), 64);
  f = uniform(6, 64), loads(&f, SETTING(6, 64), 64);
  f = uniform(8, 64), loads(&f, SETTING(8, 64), 64);
  f = uniform(4, 32), loads(&f, SETTING(4, 32), 32);
  f = uniform(8, 32), loads(&f, SETTING(8, 32), 32);
  f = uniform(4, 128), loads(&f, SETTING(4, 128), 128);
  f = uniform(8, 128), loads(&f, SETTING(8, 128), 128);
  // A matrix left in BF16 has no scales, whether or not the config says so.
  f = uniform(4, 32), find(&f, L0 "mlp.up_proj")->bits = 0;
  loads(&f, SETTING(4, 32), 32);
  loads(&f, "{\"group_size\":32,\"bits\":4,\"" L0 "mlp.up_proj\":false}", 32);

  // As in oQ files: a width for each matrix, gate and up unlike each other, a
  // draft head to skip, and defaults that Quench could not read.
  f = uniform(4, 64), f.mtp = 1;
  find(&f, "language_model.lm_head")->bits = 6;
  find(&f, "language_model.model.embed_tokens")->bits = 5;
  find(&f, L0 "mlp.gate_proj")->bits = 8;
  find(&f, L0 "linear_attn.in_proj_a")->bits = 5;
  find(&f, L0 "linear_attn.in_proj_b")->bits = 0;
  find(&f, "language_model.model.layers.3.self_attn.o_proj")->bits = 6;
#define MIXED                                                                                      \
  "\"language_model.lm_head\":{\"bits\":6,\"group_size\":64},"                                     \
  "\"language_model.model.embed_tokens\":{\"bits\":5,\"group_size\":64,\"mode\":\"affine\"},"      \
  "\"" L0 "mlp.gate_proj\":{\"bits\":8},\"" L0 "linear_attn.in_proj_a\":{\"bits\":5},"             \
  "\"language_model.model.layers.3.self_attn.o_proj\":{\"bits\":6},"                               \
  "\"language_model.mtp.layers.0.mlp.gate_proj\":{\"bits\":3,\"group_size\":64}"
  loads(&f, "{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"," MIXED "}", 64);
  static char every[1 << 14];
  size_t n = (size_t)snprintf(every, sizeof every, "{\"group_size\":32,\"bits\":3");
  for (uint32_t i = 0; i < f.count; i++)
    if (f.m[i].bits)
      n += (size_t)snprintf(every + n, sizeof every - n,
                            ",\"%s\":{\"bits\":%u,\"group_size\":64}", f.m[i].module, f.m[i].bits);
  assert(n + 2 < sizeof every);
  strcpy(every + n, "}");
  loads(&f, every, 64);
}

static void test_experts(void) {
  file f = matrices(4, 64, 8);
  f.mtp = 1;
  loads(&f, SETTING(4, 64), 64);
  f.extra = "\"mlp_only_layers\":[1],";
  refuses(&f, SETTING(4, 64), "Qwen3.5 MoE", "every layer");
  f.extra = "\"norm_topk_prob\":false,";
  refuses(&f, SETTING(4, 64), "Qwen3.5 MoE", "normalized");
  f.extra = NULL;
  f.top_k = 33;
  refuses(&f, SETTING(4, 64), "MoE shape", "top 33");
  f.top_k = 8;
  refuses(&f, SETTING(8, 64), "Qwen3.5 MoE", "4-bit");
  find(&f, L0 "mlp.switch_mlp.up_proj")->experts--;
  refuses(&f, SETTING(4, 64), "switch_mlp.up_proj.weight", "64 experts");
  f = matrices(4, 64, 8);
  find(&f, L0 "mlp.switch_mlp.down_proj")->group = 32;
  refuses(&f, SETTING(4, 64), "switch_mlp.down_proj.scales", "expected BF16 [64, 128, 1]");
  f = matrices(4, 64, 8);
  find(&f, L0 "mlp.gate")->bits = 0;
  refuses(&f, SETTING(4, 64), "mlp.gate.weight", "packed U32");
  f = matrices(4, 64, 8);
  find(&f, L0 "mlp.shared_expert_gate")->n = 2;
  refuses(&f, SETTING(4, 64), "mlp.shared_expert_gate.weight", "for [1, 128] weights");
  // Mixed MoE checkpoints with per-module group_size overrides preserve each matrix's group.
  f = matrices(4, 64, 8);
  find(&f, L0 "mlp.gate")->bits = 8;
  find(&f, L0 "mlp.gate")->group = 32;
  find(&f, L0 "mlp.shared_expert.gate_proj")->group = 128;
  find(&f, L0 "mlp.switch_mlp.gate_proj")->group = 128;
  find(&f, L0 "mlp.switch_mlp.up_proj")->group = 128;
  find(&f, L0 "mlp.switch_mlp.down_proj")->bits = 8;
  find(&f, L0 "mlp.switch_mlp.down_proj")->group = 32;
  loads(&f,
        "{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
        "\"" L0 "mlp.gate\":{\"bits\":8,\"group_size\":32},"
        "\"" L0 "mlp.shared_expert.gate_proj\":{\"bits\":4,\"group_size\":128},"
        "\"" L0 "mlp.switch_mlp.gate_proj\":{\"bits\":4,\"group_size\":128},"
        "\"" L0 "mlp.switch_mlp.up_proj\":{\"bits\":4,\"group_size\":128},"
        "\"" L0 "mlp.switch_mlp.down_proj\":{\"bits\":8,\"group_size\":32}}",
        64);
  // Expert gate and up banks share a single group parameter in the fused GLU kernel.
  find(&f, L0 "mlp.switch_mlp.up_proj")->group = 64;
  refuses(&f,
          "{\"group_size\":64,\"bits\":4,\"mode\":\"affine\","
          "\"" L0 "mlp.gate\":{\"bits\":8,\"group_size\":32},"
          "\"" L0 "mlp.shared_expert.gate_proj\":{\"bits\":4,\"group_size\":128},"
          "\"" L0 "mlp.switch_mlp.gate_proj\":{\"bits\":4,\"group_size\":128},"
          "\"" L0 "mlp.switch_mlp.down_proj\":{\"bits\":8,\"group_size\":32}}",
          L0 "mlp.switch_mlp.up_proj.weight", "gate and up formats must match");
}

static void test_refusals(void) {
  file f = uniform(2, 64);
  refuses(&f, SETTING(2, 64), "2-bit codes in groups of 64", QD_AFFINE_SUPPORTED);
  f = uniform(5, 16);
  refuses(&f, SETTING(5, 16), "5-bit codes in groups of 16", QD_AFFINE_SUPPORTED);
  f = uniform(4, 64);
  refuses(&f, "{\"group_size\":64,\"bits\":4,\"mode\":\"mxfp4\"}", "'mxfp4'", QD_AFFINE_SUPPORTED);
  refuses(&f, "[4, 64]", "quantization must be an object", "config.json");
  refuses(&f, NULL, "embed_tokens.weight: U32", "expected BF16");
  // One matrix in a format Quench does not read.
  refuses(&f, "{\"group_size\":64,\"bits\":4,\"" L0 "mlp.down_proj\":{\"bits\":2}}",
          L0 "mlp.down_proj has 2-bit codes in groups of 64", QD_AFFINE_SUPPORTED);
  refuses(&f, "{\"group_size\":64,\"bits\":4,\"" L0 "mlp.down_proj\":{\"group_size\":16}}",
          L0 "mlp.down_proj has 4-bit codes in groups of 16", QD_AFFINE_SUPPORTED);
  refuses(&f, "{\"group_size\":64,\"bits\":4,\"" L0 "linear_attn.in_proj_z\":{\"mode\":\"mxfp8\"}}",
          L0 "linear_attn.in_proj_z has quantization mode 'mxfp8'", QD_AFFINE_SUPPORTED);
  // A width that disagrees with the tensor.
  refuses(&f, "{\"group_size\":64,\"bits\":4,\"" L0 "mlp.gate_proj\":{\"bits\":6}}",
          L0 "mlp.gate_proj.weight is U32 [256, 16]",
          "6-bit codes in groups of 64 for [256, 128] weights");
  // Tables that are not BF16, and a missing one.
  f.table = "F16";
  refuses(&f, SETTING(4, 64), "embed_tokens.scales: F16", "expected BF16");
  f = uniform(4, 64), f.m[0].group = 128;
  refuses(&f, SETTING(4, 64), "embed_tokens.scales: BF16 [512, 1", "expected BF16 [512, 2");
}

// ---- GGUF -------------------------------------------------------------------------

static uint32_t matrix_type(uint32_t i) { return i % 2 ? QG_TYPE_Q4_0 : QG_TYPE_Q8_0; }

static void put_matrix(writer *w, uint32_t layer, const char *name, uint32_t type, uint32_t k,
                       uint32_t n) {
  char full[64];
  snprintf(full, sizeof full, "blk.%u.%s.weight", layer, name);
  uint64_t bytes;
  assert(!qg_tensor_bytes(type, 2, (uint64_t[]){k, n}, NULL, &bytes));
  tensor(w, full, type, k, n, NULL, bytes);
}
static void put_vector(writer *w, uint32_t layer, const char *name, uint32_t n) {
  char full[64];
  snprintf(full, sizeof full, "blk.%u.%s", layer, name);
  tensor(w, full, QG_TYPE_F32, 0, n, NULL, 4 * n);
}

enum gguf_case { DENSE, MOE, BAD_UP, BAD_BANK, BAD_ROUTER, BAD_NORM, BAD_SCALE };
enum { MOE_HIDDEN = 256 };

static void put_experts(writer *w, uint32_t i, enum gguf_case variant) {
  put_matrix(w, i, "ffn_gate_inp", QG_TYPE_F32, MOE_HIDDEN, EXPERTS);
  put_vector(w, i, "ffn_gate_inp_shexp.weight", MOE_HIDDEN);
  put_matrix(w, i, "ffn_gate_shexp", QG_TYPE_Q5_K, MOE_HIDDEN, I);
  put_matrix(w, i, "ffn_up_shexp", QG_TYPE_Q5_K, MOE_HIDDEN, I);
  put_matrix(w, i, "ffn_down_shexp", QG_TYPE_Q6_K, I, MOE_HIDDEN);
  const char *const projection[] = {"gate", "up", "down"};
  for (int p = 0; p < 3; ++p) {
    char name[64];
    snprintf(name, sizeof name, "blk.%u.ffn_%s_exps.weight", i, projection[p]);
    uint32_t type = p == 2 ? QG_TYPE_Q8_0 : p == 1 && variant == BAD_UP ? QG_TYPE_IQ3_XXS
                                                                         : QG_TYPE_IQ2_XXS;
    uint64_t shape[] = {p == 2 ? ROUTED : MOE_HIDDEN, p == 2 ? MOE_HIDDEN : ROUTED, EXPERTS};
    if (p == 2 && variant == BAD_BANK)
      shape[0] *= 2;
    uint64_t bytes;
    assert(!qg_tensor_bytes(type, 3, shape, NULL, &bytes));
    bank_tensor(w, name, type, shape[0], shape[1], shape[2], NULL, bytes);
  }
}

// Dense includes the model's own draft layer. MoE pairs a linear and
// full-attention layer, with packed gate/up and a different down format.
static void write_gguf(const char *path, uint32_t alpha_type, enum gguf_case variant) {
  int moe = variant != DENSE;
  uint32_t h = moe ? MOE_HIDDEN : H, layers = moe ? 2 : LAYERS + 1;
  const char *arch = moe ? "qwen35moe" : "qwen35";
  writer w = new_writer(arch);
  if (moe) {
    set_int(&w, "qwen35moe.expert_count", EXPERTS);
    set_int(&w, "qwen35moe.expert_used_count", 8);
    set_int(&w, "qwen35moe.expert_feed_forward_length", ROUTED);
    set_int(&w, "qwen35moe.expert_shared_feed_forward_length", I);
    if (variant == BAD_ROUTER)
      set_int(&w, "qwen35moe.expert_gating_func", 2);
    if (variant == BAD_SCALE)
      set_float(&w, "qwen35moe.expert_weights_scale", 1.5f);
    if (variant == BAD_NORM) {
      set(&w, "qwen35moe.expert_weights_norm", QG_META_BOOL);
      fputc(0, w.settings.f);
    }
    set_float(&w, "qwen35moe.rope.freq_base", 1e7f);
    set_float(&w, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
  } else {
    set_int(&w, "qwen35.nextn_predict_layers", 1);
    set_int(&w, "qwen35.feed_forward_length", I);
    set_float(&w, "qwen35.rope.freq_base", 1e7f);
    set_float(&w, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
  }
  const struct { const char *key; uint32_t value; } sizes[] = {
      {"block_count", layers}, {"embedding_length", h}, {"context_length", 4096},
      {"attention.head_count", HEADS},
      {"attention.head_count_kv", KV}, {"attention.key_length", D}, {"rope.dimension_count", D / 4},
      {"full_attention_interval", moe ? 2u : 4u}, {"ssm.conv_kernel", 4}, {"ssm.state_size", DK},
      {"ssm.group_count", KH / 2}, {"ssm.time_step_rank", KH}};
  for (size_t i = 0; i < sizeof sizes / sizeof *sizes; i++) {
    char key[64];
    snprintf(key, sizeof key, "%s.%s", arch, sizes[i].key);
    set_int(&w, key, sizes[i].value);
  }
  set_int(&w, "tokenizer.ggml.eos_token_id", 2);
  tensor(&w, "token_embd.weight", QG_TYPE_Q4_0, h, V, NULL, h / 32 * 18 * V);
  tensor(&w, "output.weight", QG_TYPE_Q8_0, h, V, NULL, h / 32 * 34 * V);
  tensor(&w, "output_norm.weight", QG_TYPE_F32, 0, h, NULL, 4 * h);
  const uint32_t values = KH * DK, qkv = KH * DK + values; // half as many key heads
  for (uint32_t i = 0; i < layers; i++) {
    put_vector(&w, i, "attn_norm.weight", h);
    put_vector(&w, i, "post_attention_norm.weight", h);
    if (moe)
      put_experts(&w, i, variant);
    else {
      put_matrix(&w, i, "ffn_gate", matrix_type(i), h, I);
      put_matrix(&w, i, "ffn_up", matrix_type(i / 2), h, I);
      put_matrix(&w, i, "ffn_down", QG_TYPE_Q4_0, I, h);
    }
    if (i >= (moe ? 1u : 3u)) {
      put_matrix(&w, i, "attn_q", QG_TYPE_Q4_0, h, 2 * HEADS * D);
      put_matrix(&w, i, "attn_k", QG_TYPE_Q8_0, h, KV * D);
      put_matrix(&w, i, "attn_v", QG_TYPE_Q8_0, h, KV * D);
      put_matrix(&w, i, "attn_output", QG_TYPE_Q4_0, HEADS * D, h);
      put_vector(&w, i, "attn_q_norm.weight", D);
      put_vector(&w, i, "attn_k_norm.weight", D);
      continue;
    }
    put_matrix(&w, i, "attn_qkv", QG_TYPE_Q4_0, h, qkv);
    put_matrix(&w, i, "attn_gate", QG_TYPE_Q8_0, h, values);
    put_matrix(&w, i, "ssm_alpha", alpha_type, h, KH);
    put_matrix(&w, i, "ssm_beta", alpha_type, h, KH);
    put_matrix(&w, i, "ssm_out", QG_TYPE_Q4_0, values, h);
    put_vector(&w, i, "ssm_a", KH);
    put_vector(&w, i, "ssm_dt.bias", KH);
    put_vector(&w, i, "ssm_norm.weight", DK);
    char name[64];
    snprintf(name, sizeof name, "blk.%u.ssm_conv1d.weight", i);
    tensor(&w, name, QG_TYPE_F32, 4, qkv, NULL, 16 * qkv);
  }
  if (!moe) {
    put_matrix(&w, LAYERS, "nextn.eh_proj", QG_TYPE_Q8_0, 2 * H, H);
    put_vector(&w, LAYERS, "nextn.enorm.weight", H);
    put_vector(&w, LAYERS, "nextn.hnorm.weight", H);
    put_vector(&w, LAYERS, "nextn.shared_head_norm.weight", H);
  }
  finish(&w, path);
}

static const q35_tensor *bound(const q35_manifest *m, const char *name, uint32_t bits) {
  char full[160];
  snprintf(full, sizeof full, "language_model.%s", name);
  const q35_tensor *t = q35_manifest_find(m, full);
  if (!t || !t->role || t->bits != bits) {
    fprintf(stderr, "%s: %u bits\n", full, t ? t->bits : 0);
    abort();
  }
  return t;
}

static void test_gguf(void) {
  enum { Q4 = QD_TYPE_GGML + QG_TYPE_Q4_0, Q8 = QD_TYPE_GGML + QG_TYPE_Q8_0 };
  char path[128];
  snprintf(path, sizeof path, "%s/config.json", dir), unlink(path);
  snprintf(path, sizeof path, "%s/model.safetensors", dir), unlink(path);
  snprintf(path, sizeof path, "%s/small.gguf", dir);
  for (int packed = 0; packed < 2; packed++) {
    q35_config c;
    q35_manifest m;
    write_gguf(path, packed ? QG_TYPE_Q8_0 : QG_TYPE_BF16, DENSE);
    if (load(&c, &m)) {
      fprintf(stderr, "%s\n", error);
      abort();
    }
    assert(c.layers == LAYERS && c.vocab == V && c.hidden == H && c.inter == I && !c.tied);
    assert(c.k_heads == KH / 2 && c.v_heads == KH && c.k_dim == DK && c.v_dim == DK);
    assert(c.head_dim == D && c.rot_dims == D / 4 && c.rope_theta == 1e7f && c.eps == 1e-6f);
    assert(c.tiled_heads && c.eos_count == 1 && c.eos[0] == 2 && c.kind[3] == 'A');
    // The converter has already added 1 to the norms.
    assert(!m.offset_norms && m.checkpoint && !strcmp(m.files[0], "small.gguf"));
    const q35_tensor *t = bound(&m, "model.embed_tokens.weight", Q4);
    assert(&m.tensors[t->scale_index] == t && &m.tensors[t->bias_index] == t);
    bound(&m, "lm_head.weight", Q8);
    bound(&m, "model.layers.1.mlp.gate_proj.weight", Q4);
    bound(&m, "model.layers.1.mlp.up_proj.weight", Q8);
    bound(&m, "model.layers.3.self_attn.o_proj.weight", Q4);
    bound(&m, "model.layers.2.linear_attn.conv1d.weight", 0);
    // Too few rows for the packed kernels, so these become MLX affine.
    t = bound(&m, "model.layers.0.linear_attn.in_proj_a.weight", packed ? 8 : 0);
    assert(!strcmp(t->dtype, packed ? "U32" : "BF16"));
    assert(m.skipped == 15 && m.bound + m.skipped == m.count); // the draft layer
    q35_manifest_free(&m);
    q35_manifest_free(&m);
  }
  q35_config c;
  q35_manifest m;
  write_gguf(path, QG_TYPE_Q8_0, MOE);
  if (load(&c, &m)) {
    fprintf(stderr, "%s\n", error);
    abort();
  }
  assert(c.gguf && c.tiled_heads && c.quant_group == 64 && c.experts == EXPERTS);
  assert(c.inter == I && c.moe_inter == ROUTED && c.top_k == 8 && c.hidden == MOE_HIDDEN);
  assert(c.n_linear == 1 && c.n_attn == 1 && !m.offset_norms && m.bound == m.count);
  const q35_tensor *t = bound(&m, "model.layers.0.mlp.gate.weight", 0);
  assert(!strcmp(t->dtype, "BF16") && t->shape[0] == EXPERTS && t->shape[1] == MOE_HIDDEN);
  t = bound(&m, "model.layers.0.mlp.shared_expert_gate.weight", 0);
  assert(t->dims == 2 && t->shape[0] == 1 && t->shape[1] == MOE_HIDDEN);
  bound(&m, "model.layers.1.mlp.shared_expert.down_proj.weight", QD_TYPE_GGML + QG_TYPE_Q6_K);
  t = bound(&m, "model.layers.0.mlp.switch_mlp.gate_proj.weight", QD_TYPE_GGML + QG_TYPE_IQ2_XXS);
  assert(t->dims == 3 && t->shape[0] == EXPERTS && t->shape[1] == ROUTED && t->shape[2] == MOE_HIDDEN);
  assert(&m.tensors[t->scale_index] == t && &m.tensors[t->bias_index] == t);
  const qd_tensor *bank = qd_checkpoint_tensor(m.checkpoint, t->scale_index);
  assert(bank->in_place && !bank->stored && bank->bytes == t->bytes && bank->offset == t->offset);
  t = bound(&m, "model.layers.1.mlp.switch_mlp.down_proj.weight", Q8);
  assert(t->shape[1] == MOE_HIDDEN && t->shape[2] == ROUTED);
  q35_manifest_free(&m);
  const struct { enum gguf_case variant; const char *why; } rejected[] = {
      {BAD_UP, "gate and up types must match"}, {BAD_BANK, "expected packed GGUF"},
      {BAD_ROUTER, "softmax router"}, {BAD_NORM, "normalized top-k"}, {BAD_SCALE, "unit-scale"}};
  for (size_t i = 0; i < sizeof rejected / sizeof *rejected; ++i) {
    write_gguf(path, QG_TYPE_Q8_0, rejected[i].variant);
    assert(load(&c, &m) == -1 && strstr(error, rejected[i].why));
  }
  // Qwen3-Next GGUF: modern (split attn_qkv/attn_gate + fused ssm_ba) and legacy (fused ssm_in + ssm_ba).
  for (int legacy = 0; legacy < 2; ++legacy) {
    writer w = new_writer("qwen3next");
    set_int(&w, "qwen3next.block_count", 2);
    set_int(&w, "qwen3next.embedding_length", MOE_HIDDEN);
    set_int(&w, "qwen3next.context_length", 4096);
    set_int(&w, "qwen3next.attention.head_count", HEADS);
    set_int(&w, "qwen3next.attention.head_count_kv", KV);
    set_int(&w, "qwen3next.attention.key_length", D);
    set_int(&w, "qwen3next.rope.dimension_count", D / 4);
    set_int(&w, "qwen3next.full_attention_interval", 2);
    set_int(&w, "qwen3next.ssm.conv_kernel", 4);
    set_int(&w, "qwen3next.ssm.state_size", DK);
    set_int(&w, "qwen3next.ssm.group_count", KH / 2);
    set_int(&w, "qwen3next.ssm.time_step_rank", KH);
    set_int(&w, "qwen3next.expert_count", EXPERTS);
    set_int(&w, "qwen3next.expert_used_count", 10);
    set_int(&w, "qwen3next.expert_feed_forward_length", ROUTED);
    set_int(&w, "qwen3next.expert_shared_feed_forward_length", I);
    set_float(&w, "qwen3next.rope.freq_base", 1e7f);
    set_float(&w, "qwen3next.attention.layer_norm_rms_epsilon", 1e-6f);
    set_int(&w, "tokenizer.ggml.eos_token_id", 2);
    tensor(&w, "token_embd.weight", QG_TYPE_Q4_0, MOE_HIDDEN, V, NULL, MOE_HIDDEN / 32 * 18 * V);
    tensor(&w, "output.weight", QG_TYPE_Q8_0, MOE_HIDDEN, V, NULL, MOE_HIDDEN / 32 * 34 * V);
    tensor(&w, "output_norm.weight", QG_TYPE_F32, 0, MOE_HIDDEN, NULL, 4 * MOE_HIDDEN);
    const uint32_t values = KH * DK, qkv = KH * DK + values;
    for (uint32_t i = 0; i < 2; ++i) {
      put_vector(&w, i, "attn_norm.weight", MOE_HIDDEN);
      put_vector(&w, i, "post_attention_norm.weight", MOE_HIDDEN);
      put_experts(&w, i, MOE);
      if (i == 1) {
        put_matrix(&w, i, "attn_q", QG_TYPE_Q4_0, MOE_HIDDEN, 2 * HEADS * D);
        put_matrix(&w, i, "attn_k", QG_TYPE_Q8_0, MOE_HIDDEN, KV * D);
        put_matrix(&w, i, "attn_v", QG_TYPE_Q8_0, MOE_HIDDEN, KV * D);
        put_matrix(&w, i, "attn_output", QG_TYPE_Q4_0, HEADS * D, MOE_HIDDEN);
        put_vector(&w, i, "attn_q_norm.weight", D);
        put_vector(&w, i, "attn_k_norm.weight", D);
      } else {
        if (legacy)
          put_matrix(&w, i, "ssm_in", QG_TYPE_Q4_0, MOE_HIDDEN, qkv + values);
        else {
          put_matrix(&w, i, "attn_qkv", QG_TYPE_Q4_0, MOE_HIDDEN, qkv);
          put_matrix(&w, i, "attn_gate", QG_TYPE_Q8_0, MOE_HIDDEN, values);
        }
        put_matrix(&w, i, "ssm_ba", QG_TYPE_Q8_0, MOE_HIDDEN, 2 * KH);
        put_matrix(&w, i, "ssm_out", QG_TYPE_Q4_0, values, MOE_HIDDEN);
        put_vector(&w, i, "ssm_a", KH);
        put_vector(&w, i, "ssm_dt.bias", KH);
        put_vector(&w, i, "ssm_norm.weight", DK);
        char cname[64];
        snprintf(cname, sizeof cname, "blk.%u.ssm_conv1d.weight", i);
        tensor(&w, cname, QG_TYPE_F32, 4, qkv, NULL, 16 * qkv);
      }
    }
    finish(&w, path);
    if (load(&c, &m)) {
      fprintf(stderr, "qwen3next (legacy=%d): %s\n", legacy, error);
      abort();
    }
    assert(c.qwen3_next && c.gguf && !c.tiled_heads && c.top_k == 10 && m.fused_ba &&
           m.fused_qkvz == legacy && m.bound == m.count);
    q35_manifest_free(&m);
  }
  unlink(path);
}

// ---- Kernels --------------------------------------------------------------------

static qd_op ops[8];
static qd_graph graph(void) {
  return (qd_graph){.ops = ops, .max = 8, .error = error, .error_size = sizeof error};
}

static void is(const qd_op *op, const char *kernel, const uint32_t *params, uint32_t n) {
  if (strcmp(op->kernel, kernel)) {
    fprintf(stderr, "%s, not %s\n", op->kernel, kernel);
    abort();
  }
  assert(!memcmp(op->params, params, n * sizeof *params));
  const qd_signature *s = qd_lookup(kernel);
  assert(s && s->count == op->count);
}
#define IS(OP, KERNEL, ...)                                                                        \
  is(OP, KERNEL, (const uint32_t[]){__VA_ARGS__}, sizeof((uint32_t[]){__VA_ARGS__}) / 4)

static void test_gdn_prefill(void) {
  qd_graph g = graph();
  static const uint32_t unsupported[][6] = {
      // rows, key heads, value heads, key width, value width, convolution taps
      {7, 3, 9, 128, 128, 4}, {64, 3, 9, 64, 128, 4}, {64, 3, 9, 128, 64, 4},
      {64, 3, 9, 128, 128, 3}, {64, 0, 9, 128, 128, 4}, {64, 3, 0, 128, 128, 4},
      {64, QD_TILED_HEADS, 9, 128, 128, 4}, {64, QD_TILED_HEADS | 3u, 8, 128, 128, 4},
      {64, 1, UINT32_MAX, 128, 128, 4}, {UINT32_MAX, 3, 9, 128, 128, 4}};
  for (size_t i = 0; i < sizeof unsupported / sizeof *unsupported; ++i) {
    const uint32_t *p = unsupported[i];
    assert(qd_op_gdn_prefill(&g, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                             p[0], p[1], p[2], p[3], p[4], p[5], 1e-6f) == -1);
    assert(!g.failed && !g.count);
  }

  // Preparation overwrites the convolution and reuses the QKV input for gates.
  // Only the recurrence needs to know the mapping of value heads to key heads.
  uint32_t heads = QD_TILED_HEADS | 3u;
  assert(!qd_op_gdn_prefill(&g, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                            8, heads, 9, 128, 128, 4, 1e-6f));
  assert(!g.failed && g.count == 3);
  IS(&ops[0], "q35_conv_silu_prefill4", 8, 15 * 128);
  IS(&ops[1], "q35_gdn_prepare", 3, 9, qd_f32_bits(1e-6f));
  IS(&ops[2], "q35_gdn_prefill", 8, heads, 9);
  static const uint32_t buffers[][6] = {{1, 2, 3, 4}, {4, 5, 6, 7, 8, 1}, {4, 1, 9, 10}};
  for (uint32_t i = 0; i < g.count; ++i) {
    const qd_signature *s = qd_lookup(ops[i].kernel);
    assert(s && s->count == (i == 1 ? 6 : 4) && !s->byte_reads);
    assert(s->writes == (i == 1 ? (1u << 0) | (1u << 5) : (1u << 2) | (1u << 3)));
    assert(!memcmp(ops[i].buffers, buffers[i], s->count * sizeof(uint32_t)));
  }

  // Value-head counts >= 16 use the 8-row/4-lane kernel q35_gdn_prefill_4.
  g = graph();
  assert(!qd_op_gdn_prefill(&g, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                            65, 16, 48, 128, 128, 4, 1e-6f));
  assert(!g.failed && g.count == 3);
  IS(&ops[0], "q35_conv_silu_prefill4", 65, 80 * 128);
  IS(&ops[1], "q35_gdn_prepare", 16, 48, qd_f32_bits(1e-6f));
  IS(&ops[2], "q35_gdn_prefill_4", 65, 16, 48);
  assert(ops[2].groups[0] == 48 && ops[2].groups[1] == 8 && ops[2].width == 64);

  g = graph();
  assert(!qd_op_gdn_prefill(&g, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                            16, 8, 16, 128, 128, 4, 1e-6f));
  assert(!g.failed && g.count == 3);
  IS(&ops[2], "q35_gdn_prefill_4", 16, 8, 16);
  assert(ops[2].groups[0] == 16 && ops[2].groups[1] == 8 && ops[2].width == 64);
}

static void test_dense_prefill(void) {
  static const uint32_t rows[] = {384, 511, 512, 513, 640, 2048};
  const qd_matrix w = {2, 3, 4, 4, 64}, up = {6, 7, 8, 4, 64};
  for (size_t i = 0; i < sizeof rows / sizeof *rows; ++i) {
    qd_graph g = graph();
    uint32_t m = rows[i];
    assert(!qd_glu_staged(&g, 1, w, up, 5, 2560, 9216, m));
    assert(!g.failed && g.count == 1);
    if (m >= 512 && m % 128 == 0) {
      IS(&ops[0], "affine_staged_q4_glu_dense32", 2560, 9216, m, 64, 0, 1);
      assert(ops[0].groups[0] == 288 && ops[0].groups[1] == m / 64 && ops[0].width == 128);
      assert(ops[0].buffers[7] == 6 && ops[0].buffers[8] == 7 && ops[0].buffers[9] == 8);
    } else {
      IS(&ops[0], "affine_staged_rows_q4_glu", 2560, 9216, m, 64, 9216, 0);
    }
  }
  qd_graph g = graph();
  assert(!qd_glu_staged(&g, 1, w, up, 5, 1024, 3584, 512));
  IS(&ops[0], "affine_staged_rows_q4_glu", 1024, 3584, 512, 64, 3584, 0);
  qd_matrix a = w, b = up;
  a.group = b.group = 32;
  assert(!qd_glu_staged(&g, 1, a, b, 5, 2560, 9216, 512));
  IS(&ops[1], "affine_staged_rows_q4_glu", 2560, 9216, 512, 32, 9216, 0);
}

static void test_kernels(void) {
  assert(!qd_ops_register() && !qd_ops_register());
  test_gdn_prefill();
  test_dense_prefill();
  static const uint32_t widths[] = {4, 5, 6, 8};
  // 4 and 8 bits keep the kernels they have always had.
  static const char *const embed[] = {"q35_affine_embed", "q35_affine_embed_q5",
                                      "q35_affine_embed_q6", "q35_affine_embed"};
  static const char *const linear[] = {"q35_affine_linear", "q35_affine_linear_q5",
                                       "q35_affine_linear_q6", "q35_affine_linear"};
  static const char *const rows[] = {"q35_affine_rows_q4", "q35_affine_rows_q5",
                                     "q35_affine_rows_q6", "q35_affine_rows_q8"};
  static const char *const staged[] = {"affine_staged_rows_q4", "affine_staged_rows_q5",
                                       "affine_staged_rows_q6", "affine_staged_rows_q8"};
  static const char *const glu[] = {"affine_staged_rows_q4_glu", "affine_staged_rows_q5_glu",
                                    "affine_staged_rows_q6_glu", "affine_staged_rows_q8_glu"};
  for (int i = 0; i < 4; i++) {
    uint32_t bits = widths[i];
    qd_matrix w = {2, 3, 4, bits, 64}, up = {5, 6, 7, bits, 64};
    qd_graph g = graph();
    qd_matrix_embed(&g, 1, w, 8, H, 3);
    qd_matrix_linear(&g, 1, w, 8, H, I, 1);
    qd_matrix_project(&g, 1, w, 8, H, I, QD_ROWS_MIN, 0, I, 0);
    assert(!qd_matrix_staged(&g, 1, w, 8, H, I, 40, I, 0));
    assert(!qd_glu_staged(&g, 1, w, up, 8, H, I, 40));
    assert(!g.failed && g.count == 5);
    IS(&ops[0], embed[i], H, bits, 64);
    IS(&ops[1], linear[i], H, I, 1, 0, I, 0, bits, 64);
    IS(&ops[2], rows[i], H, I, QD_ROWS_MIN, 0, I, 0, bits, 64);
    IS(&ops[3], staged[i], H, I, 40, 64, I, 0);
    IS(&ops[4], glu[i], H, I, 40, 64, I, 0);
    // A gate and an up projection of different widths take two steps.
    up.bits = widths[(i + 1) % 4];
    assert(qd_glu_staged(&g, 1, w, up, 8, H, I, 40) == -1 && g.count == 5);
    // A narrow output is not a whole tile.
    assert(qd_matrix_staged(&g, 1, w, 8, H, KH, 40, KH, 0) == -1 && g.count == 5);
  }
  // Packed types take the kernels of every family, and the scales are the matrix.
  qd_matrix packed = {2, 2, 2, QD_TYPE_GGML + QG_TYPE_Q4_0, 64}, other = packed;
  qd_graph g = graph();
  qd_matrix_embed(&g, 1, packed, 8, H, 3);
  qd_matrix_linear(&g, 1, packed, 8, H, V, 1);
  qd_matrix_project(&g, 1, packed, 8, H, I, 8, 0, I, 0);
  qd_matrix_project(&g, 1, packed, 8, H, I, 40, 0, I, 0);
  assert(!qd_glu_staged(&g, 1, packed, packed, 8, H, I, 40));
  assert(!g.failed && g.count == 5);
  IS(&ops[0], "affine_embed_q4_0", H, 3, 0);
  IS(&ops[1], "affine_vector_rows_q4_0_r4", H, V);
  IS(&ops[2], "affine_vector_n_8_q4_0_r2", H, I); // a row has the bits of one alone
  IS(&ops[3], "affine_staged_rows_q4_0", H, I, 40, 64, I, 0);
  IS(&ops[4], "affine_staged_rows_q4_0_swiglu", H, I, 40, 64, I, 0);
  other.bits = QD_TYPE_GGML + QG_TYPE_Q8_0;
  assert(qd_glu_staged(&g, 1, packed, other, 8, H, I, 40) == -1 && g.count == 5);
  qd_matrix_range(&g, 1, packed, 8, H, 64, 1, 64, I, 64); // a part of the rows
  assert(g.failed && g.count == 5);

  g = graph();
  qd_matrix_project(&g, 1, packed, 8, H, I, 8, 0, 3 * I, I);
  qd_matrix_project(&g, 1, packed, 8, H, I, 40, 0, 3 * I, 2 * I);
  qd_matrix_project(&g, 1, packed, 8, H, I, 9, 0, 3 * I, I);
  qd_matrix_project(&g, 1, packed, 8, H, I, 16, 0, I, 0);
  assert(!g.failed && g.count == 4);
  IS(&ops[0], "affine_vector_n_8_q4_0_r2", H, I, packed.bits, 64, 3 * I, I);
  IS(&ops[1], "affine_staged_rows_q4_0", H, I, 40, 64, 3 * I, 2 * I);
  IS(&ops[2], "affine_staged_rows_q4_0", H, I, 9, 64, 3 * I, I); // the short tile has no stride
  IS(&ops[3], "affine_short_rows_q4_0", H, I, packed.bits, 64, 16);
  qd_matrix_range(&g, 1, packed, 8, H, I, 1, 0, I, 1); // spills into the next row
  assert(g.failed && g.count == 4);

  g = graph();
  qd_matrix three = {2, 3, 4, 3, 64};
  assert(!qd_matrix_rows(&g, 1, three, 8, H, I, 20, 0, I, 0));
  assert(!qd_matrix_staged(&g, 1, three, 8, H, I, 40, I, 0) && g.count == 2);
  IS(&ops[0], "q35_affine_rows_q3", H, I, 20, 0, I, 0, 3, 64);
  IS(&ops[1], "affine_staged_rows_q3", H, I, 40, 64, I, 0);

  g = graph();
  qd_matrix two = {2, 3, 4, 2, 64};
  assert(qd_matrix_rows(&g, 1, two, 8, H, I, 20, 0, I, 0) == -1);
  assert(qd_matrix_staged(&g, 1, two, 8, H, I, 40, I, 0) == -1 && !g.count);
  uint32_t n;
  const qd_signature *wide = qd_wide_table(&n);
  assert(n == 15);
  for (uint32_t i = 0; i < n; i++)
    assert(qd_lookup(wide[i].name));
}

int main(int argc, char **argv) {
  snprintf(dir, sizeof dir, "/tmp/qwen35_formats_XXXXXX");
  assert(mkdtemp(dir));
  test_files();
  test_experts();
  test_exl3();
  test_exl3_moe();
  test_refusals();
  test_gguf();
  test_kernels();
  char path[128];
  snprintf(path, sizeof path, "%s/config.json", dir);
  unlink(path);
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  unlink(path);
  rmdir(dir);
  int failed = 0;
  for (int i = 1; i < argc; i++) {
    q35_config c;
    q35_loop l;
    q35_manifest m;
    if (q35_config_load(argv[i], &c, error, sizeof error) ||
        q35_loop_load(argv[i], 0, &l, error, sizeof error) ||
        q35_manifest_check(argv[i], &c, &l, &m, error, sizeof error)) {
      printf("%s: %s\n", argv[i], error);
      failed = 1;
      continue;
    }
    uint32_t widths[256] = {0}, packed_count = 0;
    for (uint32_t t = 0; t < m.count; t++)
      if (m.tensors[t].role && m.tensors[t].bits)
        widths[m.tensors[t].bits]++, packed_count += m.tensors[t].bits >= QD_TYPE_GGML;
    printf("%s: %u layers, hidden %u; %u matrices at 4 bits, %u at 5, %u at 6, %u at 8, %u packed\n",
           argv[i], c.layers, c.hidden, widths[4], widths[5], widths[6], widths[8], packed_count);
    q35_manifest_free(&m);
  }
  printf("qwen35_formats_test: ok\n");
  return failed;
}
