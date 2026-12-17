// Mistral 5 NemoChonk reader, tensor check, requantised sizes, state and
// memory plan (src/mistral5_config.c, src/plan_mistral5.c) over a tiny
// synthetic consolidated checkpoint it writes into DIR (no GPU, no model):
//
//   build/mistral5_config_test DIR [REAL_CHECKPOINT]
//
// With a second argument it also checks a real checkpoint's params.json and
// every tensor, and prints its byte categories.
#include "../src/checkpoint.h"
#include "../src/mistral5_config.h"
#include "../src/model_plan.h"

#include <assert.h>
#include <errno.h>
#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// The preview's params.json with every size shrunk (and the same keys).
static const char k_params[] =
    "{\"dim\":64,\"n_layers\":8,\"head_dim\":32,\"hidden_dim\":128,\"n_heads\":2,"
    "\"n_kv_heads\":1,\"rope_theta\":10000.0,\"norm_eps\":1e-05,\"vocab_size\":128,"
    "\"tied_embeddings\":false,\"max_position_embeddings\":1048576,\"ragged_attention\":null,"
    "\"nope\":\"nope\",\"softmax_tanh_gating\":null,\"llama_4_scaling\":null,"
    "\"q_lora_rank\":null,\"qk_rope_head_dim\":null,\"qk_nope_head_dim\":null,"
    "\"kv_lora_rank\":null,\"v_head_dim\":null,\"ssmax_scaling\":false,\"lerope\":false,"
    "\"dsa\":{\"topk\":8,\"n_heads\":2,\"head_dim\":32,\"rope_head_dim\":0,\"match_nope\":true,"
    "\"ssmax_scaling\":false,\"norm_eps\":1e-06,"
    "\"sharing\":\"off,off,full,off,off,off,off,off\",\"fp8_indexer\":true,"
    "\"fp8_kv_cache\":true},"
    "\"yarn\":null,\"kv_sharing\":null,"
    "\"moe\":{\"expert_parallel\":1,\"expert_model_parallel\":1,\"route_every_n\":1,"
    "\"first_k_dense_replace\":0,\"num_experts\":4,\"num_experts_per_tok\":2,"
    "\"num_expert_groups\":1,\"num_expert_groups_per_tok\":1,\"routed_scale\":3.16,"
    "\"expert_hidden_dim\":64,\"num_shared_experts\":1,\"expert_latent_dim\":32,"
    "\"expert_latent_rms_norm\":true,\"shortcut_moe_pos1\":true,"
    "\"experts_fake_quant\":\"mxfp4\",\"renorm_strategy\":\"NORMALIZED_SIGMOID\","
    "\"use_load_balancing_bias\":true,\"router_bias_space\":\"score\"},"
    "\"vision_encoder\":{\"image_token_id\":10,\"image_break_token_id\":12,"
    "\"image_end_token_id\":13,\"intermediate_size\":64,\"num_hidden_layers\":1,"
    "\"num_attention_heads\":2,\"mm_projector_id\":\"patch_merge\",\"spatial_merge_size\":2,"
    "\"hidden_size\":32,\"num_channels\":3,\"image_size\":56,\"max_image_size\":56,"
    "\"patch_size\":14,\"rope_theta\":10000.0,\"add_pre_mm_projector_layer_norm\":true,"
    "\"adapter_bias\":false,\"projector_gelu_tanh_approximate\":true},"
    "\"mtp\":{\"n_layers\":1,\"depth\":3,\"ragged_attention\":null,"
    "\"target_activation_layers\":\"-1\",\"norm_strategy\":\"megatron\",\"dspark\":null,"
    "\"is_moe\":true,\"nope\":\"nope\",\"shortcut_moe\":true,"
    "\"dsa\":{\"topk\":8,\"n_heads\":2,\"head_dim\":32,\"rope_head_dim\":0,"
    "\"match_nope\":true,\"ssmax_scaling\":false,\"norm_eps\":1e-06,\"sharing\":null,"
    "\"fp8_indexer\":true,\"fp8_kv_cache\":false}},"
    "\"hybrid_layer_pattern\":\"M-*EMEM-\",\"layer_naming_convention\":\"megatron\","
    "\"ffn_type\":\"squared_relu\",\"squared_relu_tanh_clamp_scale\":16.0,"
    "\"unemb_logits_in_fp32\":true,"
    "\"gdp\":{\"n_qk_heads\":2,\"n_v_heads\":2,\"qk_head_dim\":32,\"v_head_dim\":32,"
    "\"conv_kernel_size\":4,\"output_gate\":\"mamba2\","
    "\"decay\":{\"activation\":\"softplus\",\"lower_bound\":null},\"num_householder\":2},"
    "\"residual\":{\"residual_discount\":null,\"wide_residual\":{\"num_residuals\":3,"
    "\"wide_embedding\":false,\"write_init_scale\":0.01,"
    "\"retention\":{\"init\":0.999,\"max_forget\":0.1}}},"
    "\"quantization\":{\"qscheme_act\":\"BLOCK\",\"qformat_weight\":\"fp8_e4m3\","
    "\"qdynamic_act\":true,\"qscheme_weight\":\"BLOCK\",\"use_ue8m0_for_qscales\":true,"
    "\"block_size_out\":1,\"block_size_in\":32,\"quantize_kv_a\":false,"
    "\"qformat_act\":\"fp8_e4m3\",\"quantize_attn_projections\":true,"
    "\"quantize_indexer_q_projection\":true},"
    "\"converted\":{\"PackMxfp4RoutedExperts\":true}}";

static json_t *params(void) {
  json_error_t e;
  json_t *p = json_loads(k_params, 0, &e);
  if (!p)
    fprintf(stderr, "params: %s at %d\n", e.text, e.position);
  assert(p);
  return p;
}

// Sets PATH ("a.b.c") in a copy of the params to value and expects the
// reader to refuse it with a message holding want.
static void refused(const char *path, json_t *value, const char *want) {
  json_t *p = params();
  json_t *o = p;
  char key[128];
  snprintf(key, sizeof key, "%s", path);
  char *at = key, *dot;
  while ((dot = strchr(at, '.'))) {
    *dot = 0;
    o = json_object_get(o, at);
    assert(o);
    at = dot + 1;
  }
  json_object_set_new(o, at, value);
  m5_config c;
  char error[512] = "";
  int st = m5_config_parse(p, &c, error, sizeof error);
  if (!st || !strstr(error, want)) {
    fprintf(stderr, "%s: expected a refusal holding '%s', got %d '%s'\n", path, want, st, error);
    exit(1);
  }
  json_decref(p);
}

typedef struct {
  char *name;
  const char *dtype;
  uint64_t shape[4];
  int rank;
  uint64_t bytes;
} tensor;

typedef struct {
  tensor *t;
  size_t n, cap;
  const char *skip, *reshape, *extra;
} list;

static void add(void *context, const char *name, uint8_t dtype, uint64_t rows, uint64_t columns) {
  list *l = context;
  if (l->skip && !strcmp(name, l->skip))
    return;
  if (l->n == l->cap) {
    l->cap = l->cap ? l->cap * 2 : 256;
    l->t = realloc(l->t, l->cap * sizeof *l->t);
    assert(l->t);
  }
  tensor *t = &l->t[l->n++];
  memset(t, 0, sizeof *t);
  t->name = strdup(name);
  uint64_t size = dtype == QD_TYPE_BF16 ? 2 : dtype == QD_TYPE_F32 ? 4 : 1;
  t->dtype = dtype == QD_TYPE_BF16 ? "BF16" : dtype == QD_TYPE_F32 ? "F32" : "U8";
  if (!strcmp(name, "vision_encoder.patch_conv.weight")) {
    t->rank = 4; // [hidden, channels, patch, patch]
    t->shape[0] = rows, t->shape[1] = 3, t->shape[2] = t->shape[3] = 14;
    assert(columns == 3 * 14 * 14);
  } else if (columns) {
    t->rank = 2, t->shape[0] = rows, t->shape[1] = columns;
  } else {
    t->rank = 1, t->shape[0] = rows;
  }
  if (l->reshape && !strcmp(name, l->reshape))
    t->shape[0] *= 2;
  t->bytes = size;
  for (int i = 0; i < t->rank; ++i)
    t->bytes *= t->shape[i];
}

// DIR/params.json, one shard and consolidated.safetensors.index.json.
static uint64_t write_fixture(const char *dir, const char *skip, const char *reshape,
                              const char *extra, list *out) {
  mkdir(dir, 0755);
  char path[1024];
  snprintf(path, sizeof path, "%s/config.json", dir);
  unlink(path); // a consolidated checkpoint has none
  snprintf(path, sizeof path, "%s/params.json", dir);
  json_t *p = params();
  assert(!json_dump_file(p, path, JSON_INDENT(2)));
  m5_config c;
  char error[512];
  if (m5_config_parse(p, &c, error, sizeof error)) {
    fprintf(stderr, "fixture params: %s\n", error);
    exit(1);
  }
  json_decref(p);
  list l = {.skip = skip, .reshape = reshape};
  assert(!m5_expected_tensors(&c, add, &l));
  if (extra)
    add(&l, extra, QD_TYPE_BF16, 64, 0);
  json_t *header = json_object(), *map = json_object();
  uint64_t offset = 0;
  const char *shard = "consolidated-00001-of-00001.safetensors";
  for (size_t i = 0; i < l.n; ++i) {
    json_t *shape = json_array();
    for (int k = 0; k < l.t[i].rank; ++k)
      json_array_append_new(shape, json_integer((json_int_t)l.t[i].shape[k]));
    json_object_set_new(header, l.t[i].name,
                        json_pack("{s:s,s:o,s:[I,I]}", "dtype", l.t[i].dtype, "shape", shape,
                                  "data_offsets", (json_int_t)offset,
                                  (json_int_t)(offset + l.t[i].bytes)));
    json_object_set_new(map, l.t[i].name, json_string(shard));
    offset += l.t[i].bytes;
  }
  char *text = json_dumps(header, JSON_COMPACT);
  size_t len = strlen(text), padded = (len + 7) / 8 * 8;
  snprintf(path, sizeof path, "%s/%s", dir, shard);
  FILE *f = fopen(path, "wb");
  assert(f);
  uint8_t n8[8];
  for (int i = 0; i < 8; ++i)
    n8[i] = (uint8_t)(padded >> (8 * i));
  fwrite(n8, 1, 8, f);
  fwrite(text, 1, len, f);
  for (size_t i = len; i < padded; ++i)
    fputc(' ', f);
  char zero[4096] = {0};
  for (uint64_t left = offset; left;) {
    size_t k = left < sizeof zero ? (size_t)left : sizeof zero;
    fwrite(zero, 1, k, f);
    left -= k;
  }
  assert(!fclose(f));
  free(text);
  json_t *index = json_pack("{s:{s:I},s:o}", "metadata", "total_size", (json_int_t)offset,
                            "weight_map", map);
  snprintf(path, sizeof path, "%s/consolidated.safetensors.index.json", dir);
  assert(!json_dump_file(index, path, JSON_INDENT(2)));
  json_decref(index);
  json_decref(header);
  if (out)
    *out = l;
  else {
    for (size_t i = 0; i < l.n; ++i)
      free(l.t[i].name);
    free(l.t);
  }
  return offset;
}

static int check_dir(const char *dir, char *error, size_t size, m5_manifest *m) {
  m5_config c;
  if (m5_config_load(dir, &c, error, size))
    return -1;
  qd_checkpoint *k = qd_checkpoint_open(dir, error, size);
  if (!k)
    return -1;
  int st = m5_check_tensors(&c, k, m, error, size);
  qd_checkpoint_close(k);
  return st;
}

static void expect_problem(const char *dir, const char *skip, const char *reshape,
                           const char *extra, const char *want) {
  write_fixture(dir, skip, reshape, extra, NULL);
  char error[1024] = "";
  m5_manifest m;
  if (!check_dir(dir, error, sizeof error, &m) || !strstr(error, want)) {
    fprintf(stderr, "expected a tensor problem holding '%s', got '%s'\n", want, error);
    exit(1);
  }
}

static void real_checkpoint(const char *dir) {
  char error[1024];
  m5_manifest m;
  if (check_dir(dir, error, sizeof error, &m)) {
    fprintf(stderr, "%s: %s\n", dir, error);
    exit(1);
  }
  printf("%s: params.json and %u tensors check; %.2f GiB stored\n", dir, m.tensors,
         (double)m.total / (1ull << 30));
  for (int i = 0; i < M5_BYTES_COUNT; ++i)
    printf("  %-18s %6.2f GiB\n", m5_bytes_name(i), (double)m.bytes[i] / (1ull << 30));
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fputs("usage: mistral5_config_test DIR [REAL_CHECKPOINT]\n", stderr);
    return 2;
  }
  const char *dir = argv[1];
  char error[1024];

  // 1. The tiny configuration parses into the expected blocks.
  json_t *p = params();
  m5_config c;
  if (m5_config_parse(p, &c, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  json_decref(p);
  assert(c.sublayers == 8 && c.blocks == 4);
  assert(c.gdp_blocks == 3 && c.attention_blocks == 1 && c.moe_blocks == 2 &&
         c.dense_blocks == 2 && c.indexer_blocks == 1);
  assert(c.block[1].mixer == M5_MIXER_ATTENTION && c.block[1].ffn == M5_FFN_MOE &&
         c.block[1].mixer_sublayer == 2 && c.block[1].ffn_sublayer == 3);
  assert(c.block[3].ffn == M5_FFN_DENSE && c.block[3].ffn_sublayer == 7);
  assert(c.mtp_layers == 1 && c.vision && c.residual_streams == 3 && c.qscale_block == 32);

  // 2. Unknown keys and unsupported values are refused by field and reason.
  refused("foo", json_integer(1), "foo");
  refused("moe.new_routing", json_true(), "moe.new_routing");
  refused("dsa.rope_head_dim", json_integer(64), "dsa.rope_head_dim");
  refused("q_lora_rank", json_integer(1536), "q_lora_rank");
  refused("moe.num_expert_groups", json_integer(2), "moe.num_expert_groups");
  refused("hybrid_layer_pattern", json_string("M-*EMEM"), "hybrid_layer_pattern");
  refused("dsa.sharing", json_string("off,off,shared,off,off,off,off,off"), "sharing");
  refused("dsa.sharing", json_string("off,full,off,off,off,off,off,off"), "sharing");
  refused("gdp.n_v_heads", json_integer(3), "n_v_heads");
  refused("quantization.block_size_in", json_integer(64), "block_size_in");
  refused("ffn_type", json_string("swiglu"), "ffn_type");
  refused("tied_embeddings", json_true(), "tied_embeddings");
  refused("dim", json_integer(65), "dim");

  // 3. The synthetic checkpoint is detected and every tensor checks.
  list l;
  uint64_t total = write_fixture(dir, NULL, NULL, NULL, &l);
  char probe[512];
  assert(qd_detect_arch(dir, probe, sizeof probe) == QD_ARCH_MISTRAL5);
  assert(m5_is_consolidated(dir));
  m5_manifest m;
  if (check_dir(dir, error, sizeof error, &m)) {
    fprintf(stderr, "fixture: %s\n", error);
    return 1;
  }
  assert(m.total == total && m.tensors == l.n);
  uint64_t sum = 0;
  for (int i = 0; i < M5_BYTES_COUNT; ++i)
    sum += m.bytes[i];
  assert(sum == total && m.bytes[M5_BYTES_EXPERTS] && m.bytes[M5_BYTES_VISION] &&
         m.bytes[M5_BYTES_MTP]);

  // 4. Requantised sizes: three MoE layers (two trunk, one MTP) of four
  // experts, each 2 x 64 x 32 weights, at 2.5 bits with scales included.
  qd_checkpoint *k = qd_checkpoint_open(dir, error, sizeof error);
  assert(k);
  m5_requant_bytes rb;
  assert(!m5_requant_plan(&c, k, &(m5_requant){2.5, 4, 1, 1}, &rb, error, sizeof error));
  assert(rb.experts == 3 * 4 * 2 * 64 * 32 * 5 / 16);
  assert(rb.mtp && rb.vision && rb.total == rb.experts + rb.rest + rb.kept);
  m5_requant_bytes small;
  assert(!m5_requant_plan(&c, k, &(m5_requant){2.5, 4, 0, 0}, &small, error, sizeof error));
  assert(small.experts == 2 * 4 * 2 * 64 * 32 * 5 / 16 && !small.mtp && !small.vision &&
         small.total < rb.total);
  m5_requant_bytes as_stored;
  assert(!m5_requant_plan(&c, k, &(m5_requant){0, 0, 1, 1}, &as_stored, error, sizeof error));
  assert(as_stored.total == total);
  qd_checkpoint_close(k);

  // 5. State: BF16 K and V of one KV head, fp8 indexer keys with a scale,
  // and the GDP recurrent state with its convolution tails.
  m5_state_sizes st;
  m5_state(&c, 1, &st);
  assert(st.kv_per_position == 2 * 32 * 2 * 1 * 1);
  assert(st.index_per_position == 32 + 4);
  uint64_t channels = 2 * 32 + 2 * 2 * 32 + 2 * 2 * 32;
  assert(st.gdp_state == 3 * (2 * 32 * 32 * 4 + 3 * channels * 2));
  assert(st.mtp_index_per_position == (c.mtp_index_head_dim + 4ull) * c.mtp_layers);
  // The MTP indexer keeps its own precision when it differs from the trunk's.
  m5_config bf16_mtp = c;
  bf16_mtp.mtp_fp8_indexer = 0;
  m5_state(&bf16_mtp, 1, &st);
  assert(st.index_per_position == 32 + 4);
  assert(st.mtp_index_per_position == 2ull * c.mtp_index_head_dim * c.mtp_layers);
  m5_state(&c, 0, &st);
  assert(st.kv_per_position == 2 * 32 + 4 + 4);

  // 6. The memory plan: stored, then requantised without vision and MTP.
  qd_plan_context *pc = qd_plan_open(dir, error, sizeof error);
  if (!pc) {
    fprintf(stderr, "plan: %s\n", error);
    return 1;
  }
  assert(qd_plan_arch(pc) == QD_ARCH_MISTRAL5);
  qd_plan_options o = {.kv_nvfp4 = -1, .mtp_depth = -1, .capacity = 4096};
  qd_memory_plan stored, req;
  assert(!qd_plan_eval(pc, &o, &stored, error, sizeof error));
  assert(stored.weights && stored.draft_weights && !strcmp(stored.drafts, "mtp head (unused)"));
  assert(stored.kv >= (uint64_t)4096 * (st.index_per_position + 2 * 32 * 2));
  o.requant = (qd_plan_requant){2.5, 4, 1, 1};
  assert(!qd_plan_eval(pc, &o, &req, error, sizeof error));
  assert(!req.draft_weights && req.weights < stored.weights && !strcmp(req.drafts, "none"));
  o.requant = (qd_plan_requant){0};
  o.mtp_depth = 1;
  assert(qd_plan_eval(pc, &o, &req, error, sizeof error) && strstr(error, "MTP"));
  o.mtp_depth = -1;
  o.kv_nvfp4 = 1;
  assert(qd_plan_eval(pc, &o, &req, error, sizeof error));
  qd_plan_close(pc);

  // 7. Broken checkpoints are refused by tensor.
  char broken[1100];
  snprintf(broken, sizeof broken, "%s-broken", dir);
  expect_problem(broken, "norm.weight", NULL, NULL, "missing tensor norm.weight");
  expect_problem(broken, NULL, "layers.2.attention.wq.weight", NULL,
                 "layers.2.attention.wq.weight has shape");
  expect_problem(broken, NULL, NULL, "layers.0.extra.weight", "unexpected tensor layers.0.extra");
  expect_problem(broken, NULL, NULL, "layers.5.attention_norm.weight",
                 "are the same tensor of one block");

  for (size_t i = 0; i < l.n; ++i)
    free(l.t[i].name);
  free(l.t);
  if (argc > 2)
    real_checkpoint(argv[2]);
  puts("mistral5 config: ok");
  return 0;
}
