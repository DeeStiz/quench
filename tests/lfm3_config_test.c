// LFM3 config reader, tensor check, graph builder and memory plan on small
// synthetic checkpoints in both published layouts. No GPU, no model.
#include "../src/affine_quantize.h"
#include "../src/lfm3_config.h"
#include "../src/lfm3_graph.h"
#include "../src/model_plan.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { H = 256, F = 512, V = 128000, HEADS = 4, KV = 2, D = 128, LAYERS = 8 };

static const char k_config[] =
    "{\"model_type\":\"lfm3_vl\",\"image_token_id\":7,%s\"text_config\":{\"model_type\":\"lfm3\","
    "\"hidden_size\":256,\"intermediate_size\":512,\"vocab_size\":128000,\"num_hidden_layers\":8,"
    "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":128,\"conv_L_cache\":7,"
    "\"conv_bias\":false,\"use_sandwich_norm\":%s,\"tie_word_embeddings\":true,"
    "\"sliding_window\":%d,\"max_position_embeddings\":4096,\"norm_eps\":1e-05,"
    "\"layer_types\":[\"conv\",\"full_attention\",\"%s\",\"conv\",\"conv\",\"conv\",\"conv\",\"conv\"],"
    "\"rope_parameters\":{\"full_attention\":{\"partial_rotary_factor\":0.5,"
    "\"rope_theta\":1000000,\"rope_type\":\"default\"},"
    "\"sliding_attention\":{\"rope_theta\":10000,\"rope_type\":\"default\"}}}}";

static void write_file(const char *dir, const char *name, const void *data, size_t size) {
  char path[1024];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb");
  assert(f && fwrite(data, 1, size, f) == size && !fclose(f));
}

static void write_config(const char *dir, const char *extra, const char *sandwich, int window,
                         const char *third) {
  char text[4096];
  int n = snprintf(text, sizeof text, k_config, extra, sandwich, window, third);
  assert(n > 0 && n < (int)sizeof text);
  write_file(dir, "config.json", text, (size_t)n);
}

typedef struct {
  char header[65536];
  size_t length;
  uint64_t offset;
  int packed;
  const char *skip; // leave this tensor out
} shard;

static void add(shard *s, const char *name, const char *dtype, const char *shape, uint64_t bytes) {
  if (s->skip && !strcmp(s->skip, name))
    return;
  s->length += (size_t)snprintf(
      s->header + s->length, sizeof s->header - s->length,
      "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
      s->length > 1 ? "," : "", name, dtype, shape, (unsigned long long)s->offset,
      (unsigned long long)(s->offset + bytes));
  assert(s->length < sizeof s->header - 64);
  s->offset += bytes;
}

static void add_vector(shard *s, const char *stem, const char *name, uint32_t n) {
  char full[200], shape[64];
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  snprintf(shape, sizeof shape, "%u", n);
  add(s, full, "BF16", shape, n * 2u);
}

static void add_matrix(shard *s, const char *stem, const char *name, uint32_t n, uint32_t k,
                       uint32_t bits) {
  char full[200], shape[64];
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  snprintf(shape, sizeof shape, "%u,%u", n, s->packed ? k * bits / 32u : k);
  add(s, full, s->packed ? "U32" : "BF16", shape, s->packed ? n * k * bits / 8u : n * k * 2u);
  if (!s->packed)
    return;
  snprintf(shape, sizeof shape, "%u,%u", n, k / 32u);
  snprintf(full, sizeof full, "%s%s.scales", stem, name);
  add(s, full, "BF16", shape, n * k / 16u);
  snprintf(full, sizeof full, "%s%s.biases", stem, name);
  add(s, full, "BF16", shape, n * k / 16u);
}

static void finish(shard *s, const char *dir) {
  s->header[s->length++] = '}';
  while (s->length % 8)
    s->header[s->length++] = ' ';
  uint64_t length = s->length, total = 8 + length + s->offset;
  uint8_t *file = calloc(1, total);
  assert(file);
  memcpy(file, &length, 8);
  memcpy(file + 8, s->header, length);
  write_file(dir, "model.safetensors", file, total);
  free(file);
  free(s);
}

static void write_model(const char *dir, int packed, const char *skip, const char *extra) {
  shard *s = calloc(1, sizeof *s);
  assert(s);
  s->packed = packed;
  s->skip = skip;
  s->header[s->length++] = '{';
  const char *prefix = packed ? "language_model.model." : "model.language_model.";
  add_matrix(s, prefix, "embed_tokens", V, H, 8);
  add_vector(s, prefix, "embedding_norm", H);
  for (int i = 0; i < LAYERS; ++i) {
    char stem[100], name[200];
    snprintf(stem, sizeof stem, "%slayers.%d.", prefix, i);
    add_vector(s, stem, "operator_norm", H);
    add_vector(s, stem, "post_operator_norm", H);
    add_vector(s, stem, "ffn_norm", H);
    add_vector(s, stem, "post_ffn_norm", H);
    add_matrix(s, stem, "feed_forward.w1", F, H, 4);
    add_matrix(s, stem, "feed_forward.w3", F, H, 4);
    add_matrix(s, stem, "feed_forward.w2", H, F, 4);
    if (i == 0 || i > 2) {
      add_matrix(s, stem, "conv.in_proj", 3 * H, H, 4);
      add_matrix(s, stem, "conv.out_proj", H, H, 4);
      snprintf(name, sizeof name, "%sconv.conv.weight", stem);
      add(s, name, "BF16", packed ? "256,7,1" : "256,1,7", H * 7 * 2);
    } else {
      add_matrix(s, stem, "self_attn.q_proj", HEADS * D, H, 4);
      add_matrix(s, stem, "self_attn.k_proj", KV * D, H, 4);
      add_matrix(s, stem, "self_attn.v_proj", KV * D, H, 4);
      add_matrix(s, stem, "self_attn.o_proj", H, HEADS * D, 4);
      add_matrix(s, stem, "self_attn.gate_proj", HEADS, H, 4);
      add_vector(s, stem, "self_attn.q_norm", D);
      add_vector(s, stem, "self_attn.k_norm", D);
    }
  }
  if (extra)
    add(s, extra, "BF16", "8", 16);
  add(s, packed ? "multi_modal_projector.linear_1.weight" : "model.multi_modal_projector.linear_1.weight",
      "BF16", "8", 16);
  finish(s, dir);
}

static const char k_draft[] =
    "{\"model_type\":\"lfm3_dflash2_draft\",\"vocab_size\":128000,\"hidden_size\":256,"
    "\"intermediate_size\":768,\"num_hidden_layers\":5,\"num_attention_heads\":4,"
    "\"num_key_value_heads\":2,\"head_dim\":128,\"target_layer_ids\":[0,1,2,3,%d],"
    "\"block_size\":16,\"rope_theta\":1000000.0,\"norm_eps\":1e-05,\"conv_kernel_size\":2,"
    "\"conv_group_size\":16,\"selector_rank\":256,\"selector_top_k\":16,"
    "\"rope_is_neox_style\":false}";

static void tensor2(shard *s, const char *name, uint32_t n, uint32_t k) {
  char shape[64];
  snprintf(shape, sizeof shape, k ? "%u,%u" : "%u", n, k);
  add(s, name, "BF16", shape, (uint64_t)n * (k ? k : 1u) * 2u);
}

static void write_draft(const char *dir, int last_tap, const char *skip) {
  char text[1024], stem[32], name[128];
  int n = snprintf(text, sizeof text, k_draft, last_tap);
  write_file(dir, "config.json", text, (size_t)n);
  shard *s = calloc(1, sizeof *s);
  assert(s);
  s->skip = skip;
  s->header[s->length++] = '{';
  tensor2(s, "fc.weight", H, 5 * H);
  tensor2(s, "hidden_norm.weight", H, 0);
  tensor2(s, "norm.weight", H, 0);
  tensor2(s, "candidate_selector.hidden_projection.weight", 256, H);
  tensor2(s, "candidate_selector.predecessor_codebook", V, 256);
  tensor2(s, "candidate_selector.successor_codebook", V, 256);
  static const struct {
    const char *name;
    uint32_t n, k;
  } layer[] = {{"input_layernorm.weight", H, 0},
               {"post_attention_layernorm.weight", H, 0},
               {"self_attn.q_layernorm.weight", D, 0},
               {"self_attn.k_layernorm.weight", D, 0},
               {"self_attn.q_proj.weight", HEADS * D, H},
               {"self_attn.k_proj.weight", KV * D, H},
               {"self_attn.v_proj.weight", KV * D, H},
               {"self_attn.out_proj.weight", H, HEADS * D},
               {"mlp.w1.weight", 768, H},
               {"mlp.w2.weight", H, 768},
               {"mlp.w3.weight", 768, H},
               {"attention_conv.kernel_projection.weight", H / 4, H},
               {"mlp_conv.kernel_projection.weight", H / 4, H}};
  for (int i = 0; i < 5; ++i) {
    snprintf(stem, sizeof stem, "layers.%d.", i);
    for (size_t t = 0; t < sizeof layer / sizeof *layer; ++t) {
      snprintf(name, sizeof name, "%s%s", stem, layer[t].name);
      tensor2(s, name, layer[t].n, layer[t].k);
    }
    snprintf(name, sizeof name, "%sattention_conv.base_kernel", stem);
    add(s, name, "BF16", "2,2,256", 8 * H);
    snprintf(name, sizeof name, "%smlp_conv.base_kernel", stem);
    add(s, name, "BF16", "2,2,256", 8 * H);
  }
  finish(s, dir);
}

static int counter(void *context, uint64_t bytes) {
  (void)bytes;
  return ++*(int *)context;
}

static uint32_t number(void *context, const char *name) {
  (void)name;
  return (uint32_t)++*(int *)context;
}

static uint32_t count_ops(const qd_op *ops, uint32_t n, const char *kernel) {
  uint32_t found = 0;
  for (uint32_t i = 0; i < n; ++i)
    found += !strcmp(ops[i].kernel, kernel);
  return found;
}

static int number_packed(void *context, q35_matrix *w, const char *name, uint32_t rows,
                         uint32_t columns) {
  int *next = context;
  assert(w->bits == BLOCK_DRAFT_BITS && !block_draft_stored(name) && rows && columns);
  w->weight = (uint32_t)++*next, w->scales = (uint32_t)++*next, w->biases = (uint32_t)++*next;
  return 0;
}

static void check_graph(const char *dir, const char *draft_dir) {
  lfm3_graph *g = calloc(1, sizeof *g);
  qd_op *ops = calloc(LFM3_MAX_OPS, sizeof *ops);
  uint8_t *plan = calloc(LFM3_MAX_OPS, 1);
  assert(g && ops && plan && !lfm3_ops_register() && !lfm3_ops_register());
  assert(!lfm3_config_load(dir, &g->c, g->error, sizeof g->error));
  int next = 0;
  block_draft d;
  if (draft_dir) {
    const block_draft_target target = lfm3_draft_target(&g->c);
    assert(!block_draft_open(dir, &target, &d, g->error, sizeof g->error));
    qd_checkpoint *ck = block_draft_open(draft_dir, &target, &d, g->error, sizeof g->error);
    if (!ck)
      fprintf(stderr, "%s\n", g->error);
    assert(ck);
    qd_checkpoint_close(ck);
    assert(!block_draft_bind(&d, number, &next, g->error, sizeof g->error));
    assert(!block_draft_packed(&d, number_packed, &next));
    for (int i = 0; i < BLOCK_DRAFT_LAYERS; ++i)
      d.layer[i].kc = (uint32_t)++next, d.layer[i].vc = (uint32_t)++next;
    d.ids = (uint32_t)++next, d.proj = (uint32_t)++next;
    d.top_ids = (uint32_t)++next, d.top_logits = (uint32_t)++next;
    d.dummy = (uint32_t)++next;
    block_draft_size(&d, 1024, 128);
    assert(d.slots == 1024 + 16);
    g->draft = &d;
  }
  g->scratch.create = counter;
  g->scratch.context = &next;
  g->scratch.lowest_handle = 1;
  g->capacity = 1024;
  // Distinct handles, so the barrier plan sees the real dependencies.
  uint32_t *handles[] = {&g->io_ids, &g->dummy, &g->logits, &g->pairs,
                         &g->token,  &g->row_vals, &g->row_ids, &g->row_tokens};
  for (size_t i = 0; i < sizeof handles / sizeof *handles; ++i)
    *handles[i] = (uint32_t)++next;
  for (int i = 0; i < LAYERS; ++i) {
    g->state[i] = (lfm3_state){(uint32_t)next + 1u, (uint32_t)next + 2u,
                               i == 2 ? lfm3_sliding_slots(&g->c, 1024, 128) : 1024u};
    next += 2;
  }
  assert(!lfm3_graph_prime(g, 128, LFM3_VERIFY_ROWS, ops, LFM3_MAX_OPS));
  uint64_t bytes = g->scratch.bytes;
  uint32_t n;
  static const uint32_t rows[] = {1, 2, 5, 15, 16, 17, 63, 64, 65, 127, 128};
  for (size_t i = 0; i < sizeof rows / sizeof *rows; ++i)
    for (int mode = 0; mode <= (rows[i] <= LFM3_VERIFY_ROWS ? LFM3_VERIFY : 1); ++mode) {
      assert(!lfm3_graph_build(g, 1024 - rows[i], rows[i], mode, ops, LFM3_MAX_OPS, &n));
      assert(!qd_plan_ops(ops, n, plan));
      // Every layer keeps its state; without logits the last one stops there.
      assert(count_ops(ops, n, "lfm3_conv_keep") == 6);
      assert(count_ops(ops, n, "lfm3_conv") == (mode ? 6u : 5u));
      assert(count_ops(ops, n, "mg15_kv_append") == (draft_dir ? 2u + BLOCK_DRAFT_LAYERS : 2u));
      assert(count_ops(ops, n, "mg15_draft_tap") == (draft_dir ? BLOCK_DRAFT_TAPS : 0u));
      assert(!count_ops(ops, n, "q35_argmax") == (mode != 1));
    }
  for (uint32_t at = 0; draft_dir && at < 1024; at += 341) {
    assert(!block_draft_graph(&d, &g->scratch, at, ops, LFM3_MAX_OPS, &n, g->error,
                              sizeof g->error));
    assert(!qd_plan_ops(ops, n, plan));
    assert(count_ops(ops, n, "mg15_draft_conv") == 4u * BLOCK_DRAFT_LAYERS);
    assert(count_ops(ops, n, "q35_rope") == 2u * BLOCK_DRAFT_LAYERS);
  }
  assert(!draft_dir || block_draft_graph(&d, &g->scratch, 1024, ops, LFM3_MAX_OPS, &n, g->error,
                                         sizeof g->error));
  // Layers may differ in format: a packed MLP first, then BF16, then one whose
  // gate and up projection differ. Those two take the separate projections.
  g->layer[0].gate = g->layer[0].up = (q35_matrix){.bits = 4, .group = 32};
  g->layer[2].gate = (q35_matrix){.bits = 4, .group = 32};
  g->layer[2].up = (q35_matrix){.bits = 8, .group = 32};
  assert(!lfm3_graph_build(g, 0, 64, 1, ops, LFM3_MAX_OPS, &n));
  assert(count_ops(ops, n, "affine_staged_rows_q4_glu") == 1);
  assert(count_ops(ops, n, "q35_swiglu") == LAYERS - 1);
  for (uint32_t i = 0; i < n; ++i)
    assert(strcmp(ops[i].kernel, "q35_swiglu") || (ops[i].buffers[0] && ops[i].buffers[1]));
  assert(g->scratch.bytes == bytes); // the primed pool holds every shape
  assert(lfm3_graph_build(g, 1020, 5, 1, ops, LFM3_MAX_OPS, &n));
  assert(lfm3_graph_build(g, 0, LFM3_VERIFY_ROWS + 1, LFM3_VERIFY, ops, LFM3_MAX_OPS, &n));
  qd_scratch_free(&g->scratch);
  free(plan), free(ops), free(g);
}

static void refuse(const char *dir, const char *message) {
  char error[512] = "";
  assert(lfm3_validate_checkpoint(dir, error, sizeof error));
  if (!strstr(error, message)) {
    fprintf(stderr, "expected '%s' in '%s'\n", message, error);
    abort();
  }
}

static float bf16(uint16_t half) {
  uint32_t bits = (uint32_t)half << 16;
  float v;
  memcpy(&v, &bits, sizeof v);
  return v;
}

// Every weight comes back within its group's step, constants exactly.
static void check_quantize(uint32_t bits) {
  enum { ROWS = 3, COLUMNS = 128, GROUP = 64, N = ROWS * COLUMNS, GROUPS = N / GROUP };
  uint16_t w[N], scales[GROUPS], biases[GROUPS];
  uint8_t codes[N];
  for (uint32_t i = 0; i < N; ++i) {
    float v = i / GROUP == 1 ? 0.25f : (float)((i * 7919u) % 2003u) / 1000.0f - 1.0f;
    uint32_t raw;
    memcpy(&raw, &v, sizeof raw);
    w[i] = (uint16_t)(raw >> 16);
  }
  qd_affine_quantize(w, ROWS, COLUMNS, GROUP, bits, codes, scales, biases);
  for (uint32_t i = 0; i < N; ++i) {
    uint32_t g = i / GROUP, bit = i * bits;
    uint32_t code = (codes[bit / 8] | (bit % 8 + bits > 8 ? codes[bit / 8 + 1] << 8 : 0)) >> bit % 8 &
                    ((1u << bits) - 1u);
    float error = bf16(scales[g]) * (float)code + bf16(biases[g]) - bf16(w[i]);
    assert(error * error <= bf16(scales[g]) * bf16(scales[g]));
    assert(g != 1 || error == 0.0f);
  }
}

int main(void) {
  check_quantize(4), check_quantize(6), check_quantize(8);
  char dir[] = "/tmp/lfm3-config-XXXXXX", error[512] = "", path[1024];
  char draft[] = "/tmp/lfm3-draft-XXXXXX";
  assert(mkdtemp(dir) && mkdtemp(draft));
  static const char quant[] = "\"quantization\":{\"group_size\":32,\"bits\":4,\"mode\":\"affine\"},";
  for (int packed = 0; packed < 2; ++packed) {
    write_config(dir, packed ? quant : "", "true", 256, "sliding_attention");
    write_model(dir, packed, NULL, NULL);
    if (lfm3_validate_checkpoint(dir, error, sizeof error)) {
      fprintf(stderr, "%s\n", error);
      return 1;
    }
    lfm3_config c;
    assert(!lfm3_config_load(dir, &c, error, sizeof error));
    assert(c.hidden == H && c.heads == HEADS && c.kv_heads == KV && c.window == 256);
    assert(!memcmp(c.kind, "CASCCCCC", 8) && c.convs == 6 && c.fulls == 1 && c.slidings == 1);
    assert(c.full_rot == 64 && c.sliding_rot == 128 && c.full_theta == 1e6f);
    assert(lfm3_sliding_slots(&c, 1024, 100) == 384 && lfm3_sliding_slots(&c, 128, 100) == 128);
    check_graph(dir, NULL);
    write_draft(draft, 4, NULL);
    check_graph(dir, draft);

    qd_plan_context *p = qd_plan_open(dir, error, sizeof error);
    assert(p && qd_plan_arch(p) == QD_ARCH_LFM3);
    qd_memory_plan small, large;
    qd_plan_options o = {.capacity = 1024, .chunk = 128, .kv_nvfp4 = -1, .mtp_depth = -1};
    assert(!qd_plan_eval(p, &o, &small, error, sizeof error));
    o.capacity = 4096;
    assert(!qd_plan_eval(p, &o, &large, error, sizeof error));
    assert(large.max_capacity == 4096 && large.per_position == 4u * KV * D);
    assert(large.kv > small.kv && large.weights && large.scratch);
    qd_memory_plan drafted;
    o.dflash_dir = draft;
    if (qd_plan_eval(p, &o, &drafted, error, sizeof error))
      fprintf(stderr, "%s\n", error);
    assert(drafted.draft_weights && drafted.kv > large.kv && drafted.per_position ==
           large.per_position + 4u * 5u * KV * D);
    static const struct {
      int tap;
      const char *skip, *message;
    } bad[] = {{7, NULL, "target_layer_ids[4]"},
               {3, NULL, "target_layer_ids[4]"},
               {4, "layers.3.mlp.w2.weight", "missing tensor layers.3.mlp.w2.weight"}};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
      block_draft d;
      const block_draft_target target = lfm3_draft_target(&c);
      write_draft(draft, bad[i].tap, bad[i].skip);
      assert(!block_draft_open(draft, &target, &d, error, sizeof error));
      assert(strstr(error, bad[i].message));
    }
    qd_plan_close(p);

    char name[128];
    snprintf(name, sizeof name, "%slayers.2.self_attn.gate_proj.weight",
             packed ? "language_model.model." : "model.language_model.");
    write_model(dir, packed, name, NULL);
    refuse(dir, "missing tensor");
    write_model(dir, packed, NULL, packed ? "language_model.model.layers.0.extra.weight"
                                          : "model.language_model.layers.0.extra.weight");
    refuse(dir, "text tensors");
  }
  write_config(dir, quant, "false", 256, "sliding_attention");
  refuse(dir, "use_sandwich_norm");
  write_config(dir, quant, "true", 256, "linear_attention");
  refuse(dir, "layer_types[2]");
  write_config(dir, "\"quantization\":{\"mode\":\"mxfp4\"},", "true", 256, "conv");
  refuse(dir, "quantization mode");
  write_config(dir, quant, "true", 0, "conv");
  refuse(dir, "sliding_window");

  uint32_t bits, group;
  assert(!lfm3_matrix_format(QD_TYPE_U32, 256, 64, 2048, &bits, &group) && bits == 4 && group == 32);
  assert(!lfm3_matrix_format(QD_TYPE_U32, 512, 32, 2048, &bits, &group) && bits == 8 && group == 64);
  assert(!lfm3_matrix_format(QD_TYPE_BF16, 2048, 0, 2048, &bits, &group) && !bits);
  assert(lfm3_matrix_format(QD_TYPE_U32, 300, 64, 2048, &bits, &group));
  assert(lfm3_matrix_format(QD_TYPE_U32, 256, 0, 2048, &bits, &group));

  static const char *const files[] = {"config.json", "model.safetensors"};
  for (int i = 0; i < 2; ++i) {
    snprintf(path, sizeof path, "%s/%s", dir, files[i]);
    unlink(path);
    snprintf(path, sizeof path, "%s/%s", draft, files[i]);
    unlink(path);
  }
  rmdir(dir);
  rmdir(draft);
  puts("lfm3 config, graph and plan: ok");
  return 0;
}
