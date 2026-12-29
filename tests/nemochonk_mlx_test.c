// NemoChonk as an oQ export holds it: config.json, the formats, the names of
// the MLX modules, every tensor and the memory plan (src/mistral5_config.c,
// src/plan_mistral5.c) over a tiny synthetic file it writes into DIR (no GPU,
// no model):
//
//   build/nemochonk_mlx_test DIR [REAL_EXPORT]
//
// With a second argument it also checks a real export's config.json and every
// tensor, and prints its byte categories.
#include "../src/checkpoint.h"
#include "../src/mistral5_config.h"
#include "../src/model_plan.h"
#include "../src/model_plan_internal.h"
#include "../src/nemochonk_embedding.h"
#include "../src/nemochonk_mtp.h"

#include <assert.h>
#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

// The oQ4e export's config.json with every size shrunk (and the same keys).
// Blocks: GDP + dense, attention + MoE, GDP + MoE, GDP alone.
static const char k_config[] =
    "{\"architectures\":[\"MistralLarge5ForConditionalGeneration\"],"
    "\"model_type\":\"mistral_large5\",\"eos_token_id\":2,\"spatial_merge_size\":2,"
    "\"vision_config\":{\"hidden_size\":32},\"image_token_index\":10,"
    "\"text_config\":{\"model_type\":\"mistral_large5\",\"vocab_size\":128,\"hidden_size\":256,"
    "\"num_hidden_layers\":4,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
    "\"head_dim\":32,\"v_head_dim\":32,\"intermediate_size\":128,\"rms_norm_eps\":1e-05,"
    "\"max_position_embeddings\":1048576,\"tie_word_embeddings\":false,"
    "\"hybrid_layer_pattern\":\"M-*EMEM\","
    "\"layer_types\":[\"linear_attention\",\"full_attention\",\"linear_attention\","
    "\"linear_attention\"],"
    "\"ffn_layer_types\":[\"dense\",\"moe\",\"moe\",\"none\"],"
    "\"index_topk_pattern\":[\"D\",\"F\",\"D\",\"D\"],"
    "\"activation_tanh_clamp_scale\":16.0,\"num_residual_streams\":3,"
    "\"wide_residual_max_forget\":0.1,\"linear_num_key_heads\":2,\"linear_num_value_heads\":2,"
    "\"linear_key_head_dim\":128,\"linear_value_head_dim\":32,\"linear_conv_kernel_dim\":4,"
    "\"linear_num_householder\":2,\"linear_decay_lower_bound\":null,\"n_routed_experts\":8,"
    "\"num_experts_per_tok\":2,\"moe_intermediate_size\":128,\"moe_latent_size\":256,"
    "\"n_shared_experts\":1,\"routed_scaling_factor\":3.16,\"use_load_balancing_bias\":true,"
    "\"router_bias_space\":\"score\",\"scoring_func\":\"sigmoid\",\"norm_topk_prob\":true,"
    "\"index_topk\":8,\"index_n_heads\":2,\"index_head_dim\":128,\"indexer_norm_eps\":1e-06,"
    "\"unemb_logits_in_fp32\":true,\"mtp_config\":{\"n_layers\":1},"
    "\"num_nextn_predict_layers\":1,\"eos_token_id\":2,\"bos_token_id\":1}}";

typedef struct {
  json_t *config, *header, *quant;
  const char *skip;   // leave this tensor out
  const char *swap;   // exchange this tensor's last two dimensions
  uint64_t offset;
  int experts;        // 8 unless set
  int head;           // with an MTP head in the published layout
} file;

// The published mtp_config, with the tiny model's indexer.
static const char k_mtp_config[] =
    "{\"n_layers\":1,\"depth\":3,\"ragged_attention\":null,\"target_activation_layers\":\"-1\","
    "\"norm_strategy\":\"megatron\",\"dspark\":null,\"is_moe\":true,\"nope\":\"nope\","
    "\"shortcut_moe\":true,\"dsa\":{\"topk\":8,\"n_heads\":2,\"head_dim\":128,\"rope_head_dim\":0,"
    "\"match_nope\":true,\"ssmax_scaling\":false,\"norm_eps\":1e-06,\"sharing\":null,"
    "\"fp8_indexer\":true,\"fp8_kv_cache\":false}}";

static void add(file *f, const char *dtype, int size, const char *name, int rank, ...) {
  if (f->skip && !strcmp(f->skip, name))
    return;
  json_int_t d[4] = {0};
  uint64_t bytes = (uint64_t)size;
  va_list a;
  va_start(a, rank);
  for (int i = 0; i < rank; ++i)
    bytes *= (uint64_t)(d[i] = va_arg(a, int));
  va_end(a);
  if (f->swap && !strcmp(f->swap, name)) {
    json_int_t t = d[rank - 1];
    d[rank - 1] = d[rank - 2], d[rank - 2] = t;
  }
  json_t *shape = json_array();
  for (int i = 0; i < rank; ++i)
    json_array_append_new(shape, json_integer(d[i]));
  json_object_set_new(f->header, name,
                      json_pack("{s:s,s:o,s:[I,I]}", "dtype", dtype, "shape", shape,
                                "data_offsets", (json_int_t)f->offset,
                                (json_int_t)(f->offset + bytes)));
  f->offset += bytes;
}

static const char *join(const char *a, const char *b) {
  static char out[4][256];
  static int next;
  next = (next + 1) % 4;
  snprintf(out[next], sizeof out[next], "%s%s", a, b);
  return out[next];
}

// A matrix at bits (0: BF16), with its own quantization entry unless it takes
// the defaults (4 bits).
static void matrix(file *f, const char *name, int rows, int columns, int bits) {
  if (!bits) {
    add(f, "BF16", 2, join(name, ".weight"), 2, rows, columns);
    return;
  }
  if (bits != 4)
    json_object_set_new(f->quant, name, json_pack("{s:i,s:i,s:s}", "bits", bits, "group_size", 64,
                                                  "mode", "affine"));
  add(f, "U32", 4, join(name, ".weight"), 2, rows, columns * bits / 32);
  add(f, "BF16", 2, join(name, ".scales"), 2, rows, columns / 64);
  add(f, "BF16", 2, join(name, ".biases"), 2, rows, columns / 64);
}

static void residual(file *f, const char *name) {
  add(f, "F32", 4, join(name, ".read_logit"), 1, 3);
  add(f, "F32", 4, join(name, ".write_logit"), 1, 3);
  add(f, "F32", 4, join(name, ".retention_logit"), 1, 3);
}

static file begin(void) {
  json_error_t e;
  file f = {.config = json_loads(k_config, 0, &e), .header = json_object()};
  if (!f.config)
    fprintf(stderr, "config: %s at %d\n", e.text, e.position);
  assert(f.config);
  f.quant = json_pack("{s:i,s:i,s:s}", "group_size", 64, "bits", 4, "mode", "affine");
  json_object_set_new(f.config, "quantization", f.quant);
  return f;
}

static void tensors(file *f) {
  enum { D = 256, HID = 128, H = 2, QK = 256, V = 64, J = 2, L = 256, X = 128 };
  int E = f->experts ? f->experts : 8;
  matrix(f, "language_model.model.embed_tokens", 128, D, 8);
  matrix(f, "language_model.lm_head", 128, D, 8);
  add(f, "BF16", 2, "language_model.model.norm.weight", 1, D);
  add(f, "F32", 4, "language_model.model.wide_residual_readout.read_logit", 1, 3);
  for (int b = 0; b < 4 + f->head; ++b) {
    char p[64], n[128];
    int head = b == 4;
    snprintf(p, sizeof p, "language_model.%s.layers.%d.", head ? "mtp" : "model", head ? 0 : b);
#define N(suffix) (snprintf(n, sizeof n, "%s" suffix, p), n)
    add(f, "BF16", 2, N("input_layernorm.weight"), 1, D);
    if (!head)
      residual(f, N("attention_wide_residual"));
    if (b == 1 || head) {
      matrix(f, N("self_attn.qkv_proj"), 64 + 32 + 32, D, 8);
      matrix(f, N("self_attn.o_proj"), D, 64, 8);
      matrix(f, N("self_attn.indexer.wq_b"), 256, D, 8);
      matrix(f, N("self_attn.indexer.wk"), 128, D, 0);
      matrix(f, N("self_attn.indexer.weights_proj"), 2, D, 0);
      add(f, "BF16", 2, N("self_attn.indexer.q_input_norm.weight"), 1, D);
      add(f, "BF16", 2, N("self_attn.indexer.q_input_norm.bias"), 1, D);
      add(f, "BF16", 2, N("self_attn.indexer.k_norm.weight"), 1, 128);
      add(f, "BF16", 2, N("self_attn.indexer.k_norm.bias"), 1, 128);
    } else {
      // Block 2 keeps its projections in BF16; the others take the defaults.
      matrix(f, N("self_attn.wqkv_gate"), QK + J * QK + J * V + V, D, b == 2 ? 0 : 4);
      matrix(f, N("self_attn.w_decay_beta"), H + J * H, D, 0);
      matrix(f, N("self_attn.o_proj"), D, V, 8);
      add(f, "BF16", 2, N("self_attn.conv1d.weight"), 3, QK + J * QK + J * V, 4, 1);
      add(f, "BF16", 2, N("self_attn.o_norm.weight"), 1, V);
      add(f, "F32", 4, N("self_attn.A_log"), 1, H);
      add(f, "F32", 4, N("self_attn.dt_bias"), 1, H);
    }
    if (b == 3)
      continue;
    add(f, "BF16", 2, N("post_attention_layernorm.weight"), 1, D);
    if (!head)
      residual(f, N("ffn_wide_residual"));
    if (b == 0) {
      matrix(f, N("mlp.w1"), HID, D, 8);
      matrix(f, N("mlp.w2"), D, HID, 8);
      continue;
    }
    matrix(f, N("mlp.gate"), E, D, 0);
    add(f, "F32", 4, N("mlp.router_biases"), 1, E);
    matrix(f, N("mlp.routed_expert_down_proj"), L, D, 8);
    matrix(f, N("mlp.routed_expert_up_proj"), D, L, 8);
    add(f, "BF16", 2, N("mlp.routed_expert_norm.weight"), 1, L);
    add(f, "BF16", 2, N("mlp.shortcut_norm.weight"), 1, D);
    if (!head)
      add(f, "F32", 4, N("mlp.shortcut_wide_residual.read_logit"), 1, 3);
    matrix(f, N("mlp.shared_experts.w1"), X, D, 8);
    matrix(f, N("mlp.shared_experts.w2"), D, X, 8);
    json_t *mxfp4 = json_pack("{s:i,s:i,s:s}", "bits", 4, "group_size", 32, "mode", "mxfp4");
    json_object_set(f->quant, N("mlp.switch_mlp.w1"), mxfp4);
    json_object_set_new(f->quant, N("mlp.switch_mlp.w2"), mxfp4);
    add(f, "U32", 4, N("mlp.switch_mlp.w1.weight"), 3, E, X, L / 8);
    add(f, "U8", 1, N("mlp.switch_mlp.w1.scales"), 3, E, X, L / 32);
    add(f, "U32", 4, N("mlp.switch_mlp.w2.weight"), 3, E, L, X / 8);
    add(f, "U8", 1, N("mlp.switch_mlp.w2.scales"), 3, E, L, X / 32);
#undef N
  }
  if (f->head) {
    json_error_t e;
    json_object_set_new(json_object_get(f->config, "text_config"), "mtp_config",
                        json_loads(k_mtp_config, 0, &e));
    matrix(f, "language_model.mtp.eagle_linear", D, 2 * D, 0);
    add(f, "BF16", 2, "language_model.mtp.norm.weight", 1, D);
    add(f, "BF16", 2, "language_model.mtp.norm_e.weight", 1, D);
    add(f, "BF16", 2, "language_model.mtp.norm_h.weight", 1, D);
  } else { // one this reader does not know, large enough to show in a plan
    add(f, "BF16", 2, "language_model.mtp.layers.0.linear.weight", 2, 1024, 1024);
  }
  add(f, "BF16", 2, "vision_tower.patch_conv.weight", 2, 1024, 1024);
  add(f, "BF16", 2, "multi_modal_projector.w_in.weight", 2, 1024, 1024);
}

// One model.safetensors without an index; the payload is a hole of zeros.
static void finish(file *f, const char *dir) {
  mkdir(dir, 0755);
  char path[1024];
  snprintf(path, sizeof path, "%s/config.json", dir);
  assert(!json_dump_file(f->config, path, JSON_INDENT(2)));
  char *text = json_dumps(f->header, JSON_COMPACT);
  size_t len = strlen(text);
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  FILE *out = fopen(path, "wb");
  assert(out);
  for (int i = 0; i < 8; ++i)
    fputc((int)(len >> (8 * i) & 255), out);
  fwrite(text, 1, len, out);
  assert(!fseek(out, (long)(8 + len + f->offset - 1), SEEK_SET));
  fputc(0, out);
  assert(!fclose(out));
  free(text);
  json_decref(f->header);
  json_decref(f->config);
}

static int check(const char *dir, m5_config *c, m5_converted *v, m5_manifest *m, char *error,
                 size_t size) {
  if (m5_config_load(dir, c, error, size))
    return -1;
  qd_checkpoint *k = qd_checkpoint_open(dir, error, size);
  if (!k)
    return -1;
  int st = m5_converted_load(dir, c, k, v, error, size);
  if (!st && (st = m5_check_converted(c, v, k, m, error, size)))
    m5_converted_free(v);
  qd_checkpoint_close(k);
  return st;
}

// Writes f into DIR and expects a refusal holding both strings.
static void refused(file *f, const char *dir, const char *name, const char *why) {
  finish(f, dir);
  m5_config c;
  m5_converted v;
  m5_manifest m;
  char error[1024] = "";
  if (!check(dir, &c, &v, &m, error, sizeof error) || !strstr(error, name) ||
      !strstr(error, why)) {
    fprintf(stderr, "expected a refusal holding '%s' and '%s', got '%s'\n", name, why, error);
    exit(1);
  }
}

static void refused_text(const char *dir, const char *key, json_t *value, const char *why) {
  file f = begin();
  tensors(&f);
  json_object_set_new(json_object_get(f.config, "text_config"), key, value);
  refused(&f, dir, key, why);
}

static void refused_format(const char *dir, const char *module, json_t *entry, const char *why) {
  file f = begin();
  tensors(&f);
  json_object_set_new(f.quant, module, entry);
  refused(&f, dir, module, why);
}

static json_t *format(int bits, int group, const char *mode) {
  return json_pack("{s:i,s:i,s:s}", "bits", bits, "group_size", group, "mode", mode);
}

static void place(const m5_config *c, const char *name, const char *mlx, uint32_t row,
                  uint32_t rows) {
  m5_place at;
  assert(!m5_mlx_name(c, name, &at));
  if (strcmp(at.name, mlx) || at.row != row || at.rows != rows) {
    fprintf(stderr, "%s: %s at row %u of %u; expected %s at row %u of %u\n", name, at.name, at.row,
            at.rows, mlx, row, rows);
    exit(1);
  }
}

static uint32_t bits_of(const m5_converted *v, const char *name) {
  const m5_quant *q = m5_converted_matrix(v, name);
  assert(q);
  return q->bits;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fputs("usage: nemochonk_mlx_test DIR [REAL_EXPORT]\n", stderr);
    return 2;
  }
  const char *dir = argv[1];
  char error[1024] = "";
  file f = begin();
  tensors(&f);
  uint64_t total = f.offset;
  finish(&f, dir);

  // 1. Detected, parsed and checked.
  assert(qd_detect_arch(dir, error, sizeof error) == QD_ARCH_MISTRAL5);
  assert(!m5_is_converted(dir) && !m5_is_consolidated(dir) && m5_is_packed(dir));
  m5_config c;
  m5_converted v;
  m5_manifest m;
  if (check(dir, &c, &v, &m, error, sizeof error)) {
    fprintf(stderr, "fixture: %s\n", error);
    return 1;
  }
  assert(c.sublayers == 7 && c.blocks == 4 && c.gdp_blocks == 3 && c.attention_blocks == 1 &&
         c.moe_blocks == 2 && c.dense_blocks == 1 && c.indexer_blocks == 1);
  assert(c.dim == 256 && c.hidden_dim == 128 && c.experts == 8 && c.expert_hidden == 128 &&
         c.expert_latent == 256 && c.fp8_indexer && !c.mtp_layers && !c.vision);
  assert(v.mlx && !v.mtp && m.total == total);
  assert(m.bytes[M5_BYTES_MTP] == 2u << 20 && m.bytes[M5_BYTES_VISION] == 4u << 20);
  assert(m.bytes[M5_BYTES_EXPERTS] == 2 * 2 * 8 * 128 * 256 * (32 / 2 + 1) / 32);

  // 2. Formats: an own entry, the defaults where the file has scales, BF16.
  assert(bits_of(&v, "tok_embeddings") == 8 && bits_of(&v, "output") == 8);
  assert(bits_of(&v, "layers.0.attention.wk") == 4 && bits_of(&v, "layers.4.attention.wk") == 0);
  assert(bits_of(&v, "layers.0.attention.w_beta") == 0 && bits_of(&v, "layers.2.gate") == 0);
  assert(bits_of(&v, "layers.1.ffn.ffn.w1") == 8 && bits_of(&v, "layers.2.attention.wv") == 8);
  assert(!m5_converted_matrix(&v, "layers.0.attention.missing"));
  m5_converted_free(&v);

  // 3. Names, and rows of the fused matrices.
#define LAYER(b, rest) "language_model.model.layers." #b "." rest
  place(&c, "tok_embeddings.scales", "language_model.model.embed_tokens.scales", 0, 0);
  place(&c, "norm.weight", "language_model.model.norm.weight", 0, 0);
  place(&c, "layers.0.attention.wq", LAYER(0, "self_attn.wqkv_gate"), 0, 960);
  place(&c, "layers.0.attention.wk", LAYER(0, "self_attn.wqkv_gate"), 256, 960);
  place(&c, "layers.0.attention.wv", LAYER(0, "self_attn.wqkv_gate"), 768, 960);
  place(&c, "layers.0.attention.wo_gate.weight", LAYER(0, "self_attn.wqkv_gate.weight"), 896, 960);
  place(&c, "layers.4.attention.w_decay", LAYER(2, "self_attn.w_decay_beta"), 0, 6);
  place(&c, "layers.4.attention.w_beta", LAYER(2, "self_attn.w_decay_beta"), 2, 6);
  place(&c, "layers.2.attention.wk", LAYER(1, "self_attn.qkv_proj"), 64, 128);
  place(&c, "layers.2.attention.wv", LAYER(1, "self_attn.qkv_proj"), 96, 128);
  place(&c, "layers.2.attention.wo", LAYER(1, "self_attn.o_proj"), 0, 0);
  place(&c, "layers.4.attention.decay.A_log", LAYER(2, "self_attn.A_log"), 0, 0);
  place(&c, "layers.1.ffn_connection.writer.discount.retention_logit",
        LAYER(0, "ffn_wide_residual.retention_logit"), 0, 0);
  place(&c, "layers.1.ffn_connection.writer.write_logit",
        LAYER(0, "ffn_wide_residual.write_logit"), 0, 0);
  place(&c, "layers.4.experts.w2.scales", LAYER(2, "mlp.switch_mlp.w2.scales"), 0, 0);
  m5_place at;
  assert(m5_mlx_name(&c, "layers.0.attention.missing", &at) &&
         m5_mlx_name(&c, "layers.7.gate", &at) && m5_mlx_name(&c, "mtp_norm.weight", &at));

  // 4. The engine's plan: the trunk without the embedding table, the MTP head
  // or the image tower, each buffer in whole pages.
  assert(!nk_resident("language_model.model.embed_tokens.biases") &&
         !nk_resident("language_model.mtp.layers.0.linear.weight") &&
         nk_resident("language_model.lm_head.weight"));
  qd_plan_context *pc = qd_plan_open(dir, error, sizeof error);
  if (!pc) {
    fprintf(stderr, "plan: %s\n", error);
    return 1;
  }
  qd_plan_options o = {.kv_nvfp4 = -1, .mtp_depth = -1, .capacity = 4096, .chunk = 512};
  qd_memory_plan p;
  if (qd_plan_eval(pc, &o, &p, error, sizeof error)) {
    fprintf(stderr, "plan: %s\n", error);
    return 1;
  }
  uint64_t trunk = m.total - m.bytes[M5_BYTES_MTP] - m.bytes[M5_BYTES_VISION] -
                   m.bytes[M5_BYTES_EMBED];
  if (p.weights < trunk || p.weights > trunk + 2 * p.weight_buffers * 16384ull) {
    fprintf(stderr, "plan: weights %llu in %llu buffers for a %llu-byte trunk\n",
            (unsigned long long)p.weights, (unsigned long long)p.weight_buffers,
            (unsigned long long)trunk);
    return 1;
  }
  // quench check refuses sizes the engine's kernels do not take.
  assert(!qd_plan_mistral5.validate(dir, error, sizeof error));
  assert(!p.draft_weights && !strcmp(p.drafts, "copy") && p.scratch && p.kv && p.state);
  // On a Mac that is too small, some experts stay on the SSD. One that is large
  // enough, or a request for all of them, changes nothing.
  qd_hardware mac;
  qd_hardware_assume(&mac, 48ull << 30);
  o.hardware = &mac;
  o.chunk = 8; // the split graph's extra scratch must stay below a layer of these tiny experts
  qd_memory_plan q;
  assert(!qd_plan_eval(pc, &o, &p, error, sizeof error));
  assert(!qd_plan_eval(pc, &o, &q, error, sizeof error) && !q.experts && q.total == p.total);
  mac.working_set = p.total - 1;
  assert(!qd_plan_eval(pc, &o, &q, error, sizeof error));
  assert(q.experts && q.experts < q.expert_all && q.weights < p.weights);
  assert(q.total <= mac.working_set && qd_plan_fit(&q, &mac) != QD_FIT_NO);
  assert(qd_plan_max_capacity(pc, &o, &mac, QD_FIT_TIGHT) > 0);
  uint64_t all = q.expert_all;
  o.expert_bytes = QD_EXPERTS_ALL;
  assert(!qd_plan_eval(pc, &o, &q, error, sizeof error) && !q.experts && q.total == p.total);
  o.expert_bytes = all;
  assert(!qd_plan_eval(pc, &o, &q, error, sizeof error) && !q.experts);
  o.expert_bytes = all - 1;
  assert(!qd_plan_eval(pc, &o, &q, error, sizeof error) && q.experts == all - 1);
  o.expert_bytes = 1;
  assert(qd_plan_eval(pc, &o, &q, error, sizeof error) && strstr(error, "too little"));
  uint64_t bytes;
  assert(!qd_expert_memory_parse("auto", &bytes) && !bytes);
  assert(!qd_expert_memory_parse("all", &bytes) && bytes == QD_EXPERTS_ALL);
  assert(!qd_expert_memory_parse("1.5", &bytes) && bytes == 3ull << 29);
  static const char *const refusals[] = {"", "0", "-1", "nan", "inf", "8GiB"};
  for (size_t i = 0; i < sizeof refusals / sizeof *refusals; ++i)
    assert(qd_expert_memory_parse(refusals[i], &bytes));
  o.expert_bytes = 0;
  o.hardware = NULL;
  o.requant = (qd_plan_requant){2.5, 4, 0, 0};
  assert(qd_plan_eval(pc, &o, &p, error, sizeof error) && strstr(error, "as stored"));
  qd_plan_close(pc);

  // 5. Formats without kernels are refused by module and format.
  char broken[1100];
  snprintf(broken, sizeof broken, "%s-broken", dir);
#define ATTN LAYER(1, "self_attn.qkv_proj")
#define EXPERTS LAYER(1, "mlp.switch_mlp.w1")
  refused_format(broken, ATTN, format(5, 64, "affine"), "5-bit codes");
  refused_format(broken, ATTN, format(6, 64, "affine"), "6-bit codes");
  refused_format(broken, ATTN, format(3, 64, "affine"), "3-bit codes in groups of 64");
  refused_format(broken, ATTN, format(8, 32, "affine"), "8-bit codes in groups of 32");
  refused_format(broken, ATTN, format(8, 32, "mxfp8"), "mode 'mxfp8'");
  refused_format(broken, EXPERTS, format(3, 64, "affine"), "3-bit affine in groups of 64");
  refused_format(broken, EXPERTS, format(4, 64, "affine"), "4-bit affine in groups of 64");
  refused_format(broken, LAYER(2, "mlp.switch_mlp.w2"), format(8, 32, "mxfp8"), "8-bit mxfp8");
  refused_format(broken, "language_model.lm_head", json_false(), "is not quantized");
  // The entry says 4 bits, the tensor holds 8.
  refused_format(broken, ATTN, format(4, 64, "affine"), "expected 128 x 32");
  f = begin();
  json_object_del(f.config, "quantization");
  f.quant = json_object();
  tensors(&f);
  json_decref(f.quant);
  refused(&f, broken, "no quantization", "oQ4e");

  // Consistent, but with an expert count the kernels do not take.
  f = begin();
  json_object_set_new(json_object_get(f.config, "text_config"), "n_routed_experts",
                      json_integer(12));
  f.experts = 12;
  tensors(&f);
  finish(&f, broken);
  assert(!check(broken, &c, &v, &m, error, sizeof error));
  m5_converted_free(&v);
  assert(qd_plan_mistral5.validate(broken, error, sizeof error) && strstr(error, "MoE: "));
  f = begin();
  json_object_del(f.config, "text_config");
  tensors(&f);
  refused(&f, broken, "config.json", "no text_config");

  // 6. Settings and tensors that differ from what the engine implements.
  refused_text(broken, "model_type", json_string("mistral_large5_text"), "other conversions");
  refused_text(broken, "new_routing", json_true(), "not a field this reader knows");
  refused_text(broken, "linear_num_value_heads", json_integer(4), "equal head counts");
  refused_text(broken, "router_bias_space", json_string("logit"), "score");
  refused_text(broken, "num_hidden_layers", json_integer(5), "4 blocks");
  refused_text(broken, "hybrid_layer_pattern", json_string("M-*EMEE"), "'E' at 6");
  refused_text(broken, "ffn_layer_types", json_pack("[s,s,s,s]", "dense", "moe", "dense", "none"),
               "\"dense\" at block 2");
  static const char *const missing[] = {
      "language_model.model.norm.weight", ATTN ".scales", LAYER(0, "self_attn.wqkv_gate.biases"),
      EXPERTS ".scales", LAYER(2, "self_attn.A_log")};
  for (size_t i = 0; i < sizeof missing / sizeof *missing; ++i) {
    f = begin();
    f.skip = missing[i];
    tensors(&f);
    refused(&f, broken, missing[i], "missing tensor");
  }
  static const char *const swapped[] = {EXPERTS ".weight", LAYER(0, "self_attn.conv1d.weight")};
  for (size_t i = 0; i < sizeof swapped / sizeof *swapped; ++i) {
    f = begin();
    f.swap = swapped[i];
    tensors(&f);
    refused(&f, broken, swapped[i], "second dimension");
  }
  f = begin();
  tensors(&f);
  add(&f, "BF16", 2, LAYER(0, "mlp.gate.weight"), 2, 8, 256);
  refused(&f, broken, LAYER(0, "mlp.gate.weight"), "unexpected tensor");

  // 7. The MTP head: read under the converted checkpoint's names, and left out
  // with its reason when its format is not one the kernels read.
  f = begin();
  f.head = 1;
  tensors(&f);
  finish(&f, broken);
  if (check(broken, &c, &v, &m, error, sizeof error)) {
    fprintf(stderr, "MTP head: %s\n", error);
    return 1;
  }
  assert(v.mtp && c.mtp_layers == 1 && c.mtp_depth == 3 && c.mtp_index_topk == 8);
  assert(bits_of(&v, "mtp_linear") == 0 && bits_of(&v, "mtp_layers.0.attention.wv") == 8 &&
         bits_of(&v, "mtp_layers.0.gate") == 0 && bits_of(&v, "mtp_layers.0.shared_experts.w1") == 8);
#define HEAD "language_model.mtp."
  place(&c, "mtp_linear.weight", HEAD "eagle_linear.weight", 0, 0);
  place(&c, "mtp_norm_h.weight", HEAD "norm_h.weight", 0, 0);
  place(&c, "mtp_layers.0.attention.wv", HEAD "layers.0.self_attn.qkv_proj", 96, 128);
  place(&c, "mtp_layers.0.experts.w1.scales", HEAD "layers.0.mlp.switch_mlp.w1.scales", 0, 0);
  assert(m5_mlx_name(&c, "mtp_layers.1.gate", &at));
  assert(nk_own_head(HEAD "norm.weight") && !nk_own_head("language_model.model.norm.weight"));
  assert(nk_mtp_check(&c, &v, error, sizeof error) && strstr(error, "Nano's dimensions"));
  m5_converted_free(&v);
  f = begin();
  f.head = 1;
  f.skip = HEAD "norm_e.weight";
  tensors(&f);
  refused(&f, broken, HEAD "norm_e.weight", "missing tensor");
  f = begin();
  f.head = 1;
  f.swap = HEAD "layers.0.mlp.switch_mlp.w2.weight";
  tensors(&f);
  refused(&f, broken, HEAD "layers.0.mlp.switch_mlp.w2.weight", "second dimension");
  f = begin();
  f.head = 1;
  tensors(&f);
  json_object_set_new(f.quant, HEAD "layers.0.mlp.switch_mlp.w1", format(3, 64, "affine"));
  finish(&f, broken);
  assert(!check(broken, &c, &v, &m, error, sizeof error) && !v.mtp);
  assert(!m5_converted_matrix(&v, "mtp_linear") && m5_converted_matrix(&v, "layers.2.gate"));
  assert(nk_mtp_check(&c, &v, error, sizeof error) && strstr(error, "3-bit affine"));
  m5_converted_free(&v);

  if (argc > 2) {
    if (check(argv[2], &c, &v, &m, error, sizeof error)) {
      fprintf(stderr, "%s: %s\n", argv[2], error);
      return 1;
    }
    m5_converted_free(&v);
    printf("%s: config.json and %u tensors check; %.2f GiB stored\n", argv[2], m.tensors,
           (double)m.total / (1ull << 30));
    for (int i = 0; i < M5_BYTES_COUNT; ++i)
      printf("  %-18s %6.2f GiB\n", m5_bytes_name(i), (double)m.bytes[i] / (1ull << 30));
  }
  puts("nemochonk mlx: ok");
  return 0;
}
