// Qwen3.5 in the MLX affine formats: the config reader and manifest check on
// small synthetic files, and the kernel each matrix op takes at each width.
// CPU only, no weights.
//
// qwen35_formats_test [MODEL_DIR ...] also checks real files.
#include "../src/affine_format.h"
#include "../src/qwen35.h"
#include "../src/qwen35_ops.h"

#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { LAYERS = 4, H = 128, I = 256, V = 512, HEADS = 2, KV = 1, D = 64, KH = 4, DK = 32 };
static char dir[64], error[512];

// ---- A synthetic file -----------------------------------------------------------

typedef struct {
  char module[96];
  uint32_t n, k, bits, group; // bits 0: BF16
} matrix;

typedef struct {
  matrix m[64];
  uint32_t count;
  const char *table; // dtype of the scales and biases
  int mtp;           // add the tensors of a draft head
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
static file uniform(uint32_t bits, uint32_t group) {
  file f = {.table = "BF16"};
  const char *P = "language_model.model.";
  add(&f, bits, group, V, H, "%sembed_tokens", P);
  add(&f, bits, group, V, H, "language_model.lm_head");
  for (uint32_t i = 0; i < LAYERS; i++) {
    add(&f, bits, group, I, H, "%slayers.%u.mlp.gate_proj", P, i);
    add(&f, bits, group, I, H, "%slayers.%u.mlp.up_proj", P, i);
    add(&f, bits, group, H, I, "%slayers.%u.mlp.down_proj", P, i);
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

static char header[1 << 18];
static size_t used;
static uint64_t end;

static void tensor(const char *name, const char *dtype, uint32_t dims, uint32_t a, uint32_t b,
                   uint32_t c) {
  uint64_t size = !strcmp(dtype, "U32") || !strcmp(dtype, "F32") ? 4 : 2;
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
  tensor(full, "BF16", 1, n, 0, 0);
}

static void write_file(const file *f, const char *quantization) {
  char path[128], name[160];
  snprintf(path, sizeof path, "%s/config.json", dir);
  FILE *out = fopen(path, "wb");
  assert(out);
  fprintf(out,
          "{\"model_type\":\"qwen3_5\",%s%s%s\"text_config\":{\"model_type\":\"qwen3_5_text\","
          "\"num_hidden_layers\":%d,\"full_attention_interval\":4,\"linear_conv_kernel_dim\":4,"
          "\"linear_num_key_heads\":%d,\"linear_key_head_dim\":%d,\"linear_num_value_heads\":%d,"
          "\"linear_value_head_dim\":%d,\"num_key_value_heads\":%d,\"num_attention_heads\":%d,"
          "\"head_dim\":%d,\"vocab_size\":%d,\"hidden_size\":%d,\"intermediate_size\":%d,"
          "\"eos_token_id\":2,\"rms_norm_eps\":1e-6,\"tie_word_embeddings\":false,"
          "\"rope_parameters\":{\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}}}",
          quantization ? "\"quantization\":" : "", quantization ? quantization : "",
          quantization ? "," : "", LAYERS, KH, DK, KH, DK, KV, HEADS, D, V, H, I);
  assert(!fclose(out));

  used = 1, end = 0, header[0] = '{';
  for (uint32_t i = 0; i < f->count; i++) {
    const matrix *m = &f->m[i];
    snprintf(name, sizeof name, "%s.weight", m->module);
    if (!m->bits) {
      tensor(name, "BF16", 2, m->n, m->k, 0);
      continue;
    }
    tensor(name, "U32", 2, m->n, m->k * m->bits / 32, 0);
    snprintf(name, sizeof name, "%s.scales", m->module);
    tensor(name, f->table, 2, m->n, m->k / m->group, 0);
    snprintf(name, sizeof name, "%s.biases", m->module);
    tensor(name, f->table, 2, m->n, m->k / m->group, 0);
  }
  tensor("language_model.model.norm.weight", "BF16", 1, H, 0, 0);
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
    layer_vector(i, "linear_attn.norm.weight", DK);
    snprintf(name, sizeof name, "language_model.model.layers.%u.linear_attn.conv1d.weight", i);
    tensor(name, "BF16", 3, 3 * KH * DK, 4, 1);
  }
  if (f->mtp) {
    tensor("language_model.mtp.layers.0.mlp.gate_proj.weight", "U32", 2, I, H * 3 / 32, 0);
    tensor("language_model.mtp.layers.0.mlp.gate_proj.scales", "F16", 2, I, 2, 0);
  }
  header[used++] = '}';
  uint64_t size = used;
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  out = fopen(path, "wb");
  assert(out && fwrite(&size, 8, 1, out) == 1 && fwrite(header, 1, used, out) == used);
  assert(!fflush(out) && !ftruncate(fileno(out), (off_t)(8 + used + end)) && !fclose(out));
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
  for (uint32_t i = 0; i < f->count; i++) {
    char name[160];
    snprintf(name, sizeof name, "%s.weight", f->m[i].module);
    const q35_tensor *t = q35_manifest_find(&m, name);
    assert(t && t->role && t->bits == f->m[i].bits);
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

static void test_refusals(void) {
  file f = uniform(3, 64);
  refuses(&f, SETTING(3, 64), "3-bit codes in groups of 64", QD_AFFINE_SUPPORTED);
  f = uniform(5, 32);
  refuses(&f, SETTING(5, 32), "5-bit codes in groups of 32", QD_AFFINE_SUPPORTED);
  f = uniform(4, 64);
  refuses(&f, "{\"group_size\":64,\"bits\":4,\"mode\":\"mxfp4\"}", "'mxfp4'", QD_AFFINE_SUPPORTED);
  refuses(&f, "[4, 64]", "quantization must be an object", "config.json");
  refuses(&f, NULL, "embed_tokens.weight: U32", "expected BF16");
  // One matrix in a format Quench does not read.
  refuses(&f, "{\"group_size\":64,\"bits\":4,\"" L0 "mlp.down_proj\":{\"bits\":3}}",
          L0 "mlp.down_proj has 3-bit codes in groups of 64", QD_AFFINE_SUPPORTED);
  refuses(&f, "{\"group_size\":64,\"bits\":4,\"" L0 "mlp.down_proj\":{\"group_size\":32}}",
          L0 "mlp.down_proj has 4-bit codes in groups of 32", QD_AFFINE_SUPPORTED);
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

// ---- Kernels --------------------------------------------------------------------

static qd_op ops[8];
static q35_graph graph(void) {
  return (q35_graph){.ops = ops, .max = 8, .error = error, .error_size = sizeof error};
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

static void test_kernels(void) {
  assert(!q35_ops_register() && !q35_ops_register());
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
    q35_matrix w = {2, 3, 4, bits, 64}, up = {5, 6, 7, bits, 64};
    q35_graph g = graph();
    q35_matrix_embed(&g, 1, w, 8, H, 3);
    q35_matrix_linear(&g, 1, w, 8, H, I, 1);
    q35_matrix_project(&g, 1, w, 8, H, I, Q35_ROWS_MIN, 0, I, 0);
    assert(!q35_matrix_staged(&g, 1, w, 8, H, I, 40, I, 0));
    assert(!q35_glu_staged(&g, 1, w, up, 8, H, I, 40));
    assert(!g.failed && g.count == 5);
    IS(&ops[0], embed[i], H, bits, 64);
    IS(&ops[1], linear[i], H, I, 1, 0, I, 0, bits, 64);
    IS(&ops[2], rows[i], H, I, Q35_ROWS_MIN, 0, I, 0, bits, 64);
    IS(&ops[3], staged[i], H, I, 40, 64, I, 0);
    IS(&ops[4], glu[i], H, I, 40, 64, I, 0);
    // A gate and an up projection of different widths take two steps.
    up.bits = widths[(i + 1) % 4];
    assert(q35_glu_staged(&g, 1, w, up, 8, H, I, 40) == -1 && g.count == 5);
    // A narrow output is not a whole tile.
    assert(q35_matrix_staged(&g, 1, w, 8, H, KH, 40, KH, 0) == -1 && g.count == 5);
  }
  q35_graph g = graph();
  q35_matrix three = {2, 3, 4, 3, 64};
  assert(q35_matrix_rows(&g, 1, three, 8, H, I, 20, 0, I, 0) == -1);
  assert(q35_matrix_staged(&g, 1, three, 8, H, I, 40, I, 0) == -1 && !g.count);
  uint32_t n;
  const qd_signature *wide = q35_wide_table(&n);
  assert(n == 10);
  for (uint32_t i = 0; i < n; i++)
    assert(qd_lookup(wide[i].name));
}

int main(int argc, char **argv) {
  snprintf(dir, sizeof dir, "/tmp/qwen35_formats_XXXXXX");
  assert(mkdtemp(dir));
  test_files();
  test_refusals();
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
    uint32_t widths[9] = {0};
    for (uint32_t t = 0; t < m.count; t++)
      if (m.tensors[t].role && m.tensors[t].bits)
        widths[m.tensors[t].bits]++;
    printf("%s: %u layers, hidden %u; %u matrices at 4 bits, %u at 5, %u at 6, %u at 8\n", argv[i],
           c.layers, c.hidden, widths[4], widths[5], widths[6], widths[8]);
    q35_manifest_free(&m);
  }
  printf("qwen35_formats_test: ok\n");
  return failed;
}
