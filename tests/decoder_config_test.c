// The shared decoder's config reader on the settings of real checkpoints, its
// check of the tensors on small files, and what both have to refuse (no GPU, no
// model).
#include "../src/decoder_config.h"
#include "gguf_writer.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char directory[] = "/tmp/decoder-config-XXXXXX", error[512];

static int load(const char *text, qd_decoder_config *c) {
  char path[256];
  snprintf(path, sizeof path, "%s/config.json", directory);
  FILE *f = fopen(path, "w");
  assert(f && fputs(text, f) >= 0 && !fclose(f));
  *error = 0;
  int status = qd_decoder_config_load(directory, c, error, sizeof error);
  unlink(path);
  return status;
}

#define QWEN3                                                                                      \
  "\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"],\"hidden_size\":1024,"        \
  "\"intermediate_size\":3072,\"vocab_size\":151936,\"num_hidden_layers\":28,"                     \
  "\"num_attention_heads\":16,\"num_key_value_heads\":8,\"head_dim\":128,"                         \
  "\"max_position_embeddings\":40960,\"rms_norm_eps\":1e-6,\"hidden_act\":\"silu\","               \
  "\"sliding_window\":null,\"use_sliding_window\":false,\"tie_word_embeddings\":true"
#define QWEN3_MOE                                                                                  \
  "\"model_type\":\"qwen3_moe\",\"architectures\":[\"Qwen3MoeForCausalLM\"],\"hidden_size\":2048," \
  "\"intermediate_size\":6144,\"vocab_size\":151936,\"num_hidden_layers\":48,"                     \
  "\"num_attention_heads\":32,\"num_key_value_heads\":4,\"head_dim\":128,"                         \
  "\"max_position_embeddings\":40960,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,"               \
  "\"decoder_sparse_step\":1,\"mlp_only_layers\":[],\"norm_topk_prob\":true,"                      \
  "\"num_experts\":128,\"num_experts_per_tok\":8,\"moe_intermediate_size\":768"
#define LLAMA                                                                                      \
  "\"model_type\":\"llama\",\"architectures\":[\"LlamaForCausalLM\"],\"intermediate_size\":8192,"  \
  "\"vocab_size\":128256,\"num_attention_heads\":32,\"num_key_value_heads\":8,"                    \
  "\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-5,\"rope_theta\":500000.0,"              \
  "\"attention_bias\":false,\"mlp_bias\":false,\"eos_token_id\":[128001,128008,128009]"
#define LLAMA3(factor)                                                                             \
  "\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":" factor ",\"low_freq_factor\":1.0,"      \
  "\"high_freq_factor\":4.0,\"original_max_position_embeddings\":8192}"
#define GLM                                                                                        \
  "\"model_type\":\"glm4_moe_lite\",\"architectures\":[\"Glm4MoeLiteForCausalLM\"],"                 \
  "\"attention_bias\":false,\"hidden_act\":\"silu\",\"max_position_embeddings\":202752,"            \
  "\"kv_lora_rank\":512,\"qk_nope_head_dim\":192,\"qk_rope_head_dim\":64,\"v_head_dim\":256,"       \
  "\"n_group\":1,\"topk_group\":1,\"topk_method\":\"noaux_tc\",\"norm_topk_prob\":true,"            \
  "\"n_shared_experts\":1,\"num_experts_per_tok\":4,\"routed_scaling_factor\":1.8,"                 \
  "\"first_k_dense_replace\":1,\"partial_rotary_factor\":1.0,\"rope_scaling\":null,"                \
  "\"rope_theta\":1000000,\"rms_norm_eps\":1e-05,\"tie_word_embeddings\":false"
#define GLM_FLASH                                                                                  \
  GLM ",\"hidden_size\":2048,\"intermediate_size\":10240,\"moe_intermediate_size\":1536,"           \
      "\"num_attention_heads\":20,\"num_key_value_heads\":20,\"n_routed_experts\":64,"              \
      "\"num_hidden_layers\":47,\"q_lora_rank\":768,\"vocab_size\":154880"
#define THETA "\"rope_theta\":1000000"
#define YARN                                                                                       \
  "\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":32768"

// Frequencies of pairs 0, 1/4, 1/2, 3/4 of the way and the last, from mlx-lm.
static void check_rope(const qd_decoder_config *c, const float want[5]) {
  float f[64];
  uint32_t n = qd_decoder_rotary(c) / 2;
  qd_decoder_rope_frequencies(c, f);
  const uint32_t at[] = {0, n / 4, n / 2, 3 * n / 4, n - 1};
  for (int i = 0; i < 5; ++i)
    if (fabsf(f[at[i]] - want[i]) > 1e-5f * want[i]) {
      fprintf(stderr, "pair %u: %.8g, expected %.8g\n", at[i], (double)f[at[i]], (double)want[i]);
      exit(1);
    }
}

static void refuse(const char *text, const char *reason) {
  qd_decoder_config c;
  if (!load(text, &c) || !strstr(error, reason)) {
    fprintf(stderr, "expected '%s', got '%s' for %s\n", reason, error, text);
    exit(1);
  }
}

// A checkpoint of one layer with zeros for weights.
typedef struct {
  uint32_t bits, head_bits;        // 0: BF16
  const char *scales, *norms;      // types; NULL: BF16
  const char *head_scales;         // NULL: as scales
  const char *without, *extra;     // a tensor to leave out or to add
  bool qk_norm, tied, misaligned;
  bool moe; // Qwen3-MoE
  uint32_t router_bits, router_rows;
  bool no_steps; // not for the decode kernels
  bool loose;    // GLM: q_b_proj in BF16, the rest packed
  uint32_t words; // EXL3 words per tile, 0 for other formats
  bool mcg, mul1, signs, packed_embed;
} tensors;

typedef struct {
  char json[16384];
  size_t length;
  unsigned long long bytes;
} header;

// count > 0: that many matrices in one tensor.
static void add_bank(header *h, const tensors *t, const char *name, const char *field,
                     const char *type, uint32_t count, uint32_t rows, uint32_t columns) {
  char full[128];
  snprintf(full, sizeof full, "%s.%s", name, field);
  if (t->without && !strcmp(full, t->without))
    return;
  unsigned long long size = (unsigned long long)rows * (columns ? columns : 1) *
                            (count ? count : 1) * (strstr(type, "32") ? 4 : !strcmp(type, "U8") ? 1 : 2);
  char shape[40];
  if (count)
    snprintf(shape, sizeof shape, "%u,%u,%u", count, rows, columns);
  else
    snprintf(shape, sizeof shape, columns ? "%u,%u" : "%u", rows, columns);
  h->length += (size_t)snprintf(
      h->json + h->length, sizeof h->json - h->length,
      "%c\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
      h->length ? ',' : '{', full, type, shape, h->bytes, h->bytes + size);
  assert(h->length < sizeof h->json - 16);
  h->bytes += size;
}

static void add(header *h, const tensors *t, const char *name, const char *field, const char *type,
                uint32_t rows, uint32_t columns) {
  add_bank(h, t, name, field, type, 0, rows, columns);
}

static void bank(header *h, const tensors *t, const char *name, uint32_t count, uint32_t rows,
                 uint32_t K, uint32_t bits) {
  add_bank(h, t, name, "weight", bits ? "U32" : "BF16", count, rows, bits ? K * bits / 32u : K);
  for (int i = 0; bits && i < 2; ++i)
    add_bank(h, t, name, i ? "biases" : "scales", t->scales ? t->scales : "BF16", count, rows,
             K / 64u);
}

static void matrix(header *h, const tensors *t, const char *name, uint32_t rows, uint32_t K,
                   uint32_t bits) {
  if (t->words) {
    if (!strcmp(name, "model.embed_tokens") && !t->packed_embed) {
      add(h, t, name, "weight", "F16", rows, K);
      return;
    }
    add_bank(h, t, name, "trellis", "I16", K / 16u, rows / 16u, bits ? bits * 16u : t->words);
    if (t->signs) {
      add(h, t, name, "su", "I16", K / 16u, 0);
      add(h, t, name, "sv", "I16", rows / 16u, 0);
    } else {
      add(h, t, name, "suh", "F16", K, 0);
      add(h, t, name, "svh", "F16", rows, 0);
    }
    if (t->mcg)
      add(h, t, name, "mcg", "I32", 1, 0);
    if (t->mul1)
      add(h, t, name, "mul1", "I32", 1, 0);
    return;
  }
  bank(h, t, name, 0, rows, K, bits);
}

// Writes the tensors of h, sparse, and checks them against config. The reason
// must contain why (NULL: accepted).
static void check_tensors(header *h, const tensors *t, const char *config, const char *why) {
  char path[256];
  h->json[h->length++] = '}';
  while (h->length % 8u) // padded, as real files are
    h->json[h->length++] = ' ';
  if (t->misaligned)
    h->json[h->length++] = ' ';
  snprintf(path, sizeof path, "%s/model.safetensors", directory);
  FILE *f = fopen(path, "wb");
  uint64_t length = h->length; // little-endian, like every host here
  assert(f && fwrite(&length, sizeof length, 1, f) == 1 &&
         fwrite(h->json, 1, h->length, f) == h->length && !fflush(f));
  assert(!ftruncate(fileno(f), (off_t)(sizeof length + h->length + h->bytes)) && !fclose(f));
  qd_decoder_config c;
  int status = load(config, &c);
  if (!status) {
    qd_checkpoint *ck = qd_checkpoint_open(directory, error, sizeof error);
    status = ck ? qd_decoder_check_tensors(&c, ck, error, sizeof error) : -1;
    assert(status || (c.exl3 == !!t->words && c.steps == !(t->no_steps || t->words) &&
                      c.copied == (c.steps && t->misaligned) &&
                      c.f16 == (c.steps && t->scales && !strcmp(t->scales, "F16"))));
    assert(status || !t->words || c.tied == (t->tied && !t->head_bits));
    qd_checkpoint_close(ck);
  }
  unlink(path);
  if (why ? !status || !strstr(error, why) : status) {
    fprintf(stderr, "expected '%s', got '%s'\n", why ? why : "", error);
    exit(1);
  }
}

// One layer of Qwen3 or Llama.
static void check_file(const tensors t, const char *why) {
  enum { H = 512, F = 1024, V = 128, D = 128, HEADS = 4, KV = 2 };
  char config[1024];
  const char *norm = t.norms ? t.norms : "BF16";
  header h = {0};
  matrix(&h, &t, "model.embed_tokens", V, H, t.bits);
  add(&h, &t, "model.norm", "weight", norm, H, 0);
  if (t.words && (!t.tied || t.head_bits))
    matrix(&h, &t, "lm_head", V, H, t.head_bits);
  else if (!t.tied)
    matrix(&h, &(tensors){.scales = t.head_scales ? t.head_scales : t.scales, .without = t.without},
           "lm_head", V, H, t.head_bits ? t.head_bits : t.bits);
#define L "model.layers.0."
  add(&h, &t, L "input_layernorm", "weight", norm, H, 0);
  add(&h, &t, L "post_attention_layernorm", "weight", norm, H, 0);
  matrix(&h, &t, L "self_attn.q_proj", HEADS * D, H, t.bits);
  matrix(&h, &t, L "self_attn.k_proj", KV * D, H, t.bits);
  matrix(&h, &t, L "self_attn.v_proj", KV * D, H, t.bits);
  matrix(&h, &t, L "self_attn.o_proj", H, HEADS * D, t.bits);
  if (t.qk_norm || t.moe) {
    add(&h, &t, L "self_attn.q_norm", "weight", norm, D, 0);
    add(&h, &t, L "self_attn.k_norm", "weight", norm, D, 0);
  }
  if (t.moe) {
    enum { E = 64, EF = 64 };
    matrix(&h, &t, L "mlp.gate", t.router_rows ? t.router_rows : E, H, t.router_bits);
    bank(&h, &t, L "mlp.switch_mlp.gate_proj", E, EF, H, t.bits);
    bank(&h, &t, L "mlp.switch_mlp.up_proj", E, EF, H, t.head_bits ? t.head_bits : t.bits);
    bank(&h, &t, L "mlp.switch_mlp.down_proj", E, H, EF, t.bits);
  } else {
    matrix(&h, &t, L "mlp.gate_proj", F, H, t.bits);
    matrix(&h, &t, L "mlp.up_proj", F, H, t.bits);
    matrix(&h, &t, L "mlp.down_proj", H, F, t.bits);
  }
#undef L
  if (t.extra)
    add(&h, &t, t.extra, "weight", "BF16", 8, 0);
  snprintf(config, sizeof config,
           "{\"model_type\":\"%s\",\"architectures\":[\"%s\"],\"hidden_size\":%d,"
           "\"intermediate_size\":%d,\"vocab_size\":%d,\"num_hidden_layers\":1,"
           "\"num_attention_heads\":%d,\"num_key_value_heads\":%d,\"head_dim\":%d,"
           "\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-6,\"rope_theta\":10000,"
           "\"tie_word_embeddings\":%s%s}",
           t.moe ? "qwen3_moe" : t.qk_norm ? "qwen3" : "llama",
           t.moe ? "Qwen3MoeForCausalLM" : t.qk_norm ? "Qwen3ForCausalLM" : "LlamaForCausalLM",
           H, F, V, HEADS, KV, D, t.tied ? "true" : "false",
           t.moe ? ",\"num_experts\":64,\"num_experts_per_tok\":8,\"moe_intermediate_size\":64,"
                   "\"norm_topk_prob\":true"
                 : t.words ? ",\"quantization_config\":{\"quant_method\":\"exl3\"}" : "");
  check_tensors(&h, &t, config, why);
}

// The packed banks are the only quantized tensors here, so there are no MLX
// scale tables. Each bad shape is still a valid GGUF tensor in its own right.
enum gguf_case {
  VALID, MISMATCH, UNSUPPORTED, WRONG_WIDTH, WRONG_AXES, SIGMOID, SHARED, UNNORMALIZED, SCALED
};

static void check_gguf(enum gguf_case which, const char *why) {
  enum { H = 64, F = 128, E = 16 };
  writer w = new_writer("qwen3moe");
  set_int(&w, "qwen3moe.block_count", 1);
  set_int(&w, "qwen3moe.embedding_length", H);
  set_int(&w, "qwen3moe.feed_forward_length", F);
  set_int(&w, "qwen3moe.attention.head_count", 1);
  set_int(&w, "qwen3moe.context_length", 1024);
  set_float(&w, "qwen3moe.rope.freq_base", 1e6f);
  set_float(&w, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
  set_int(&w, "qwen3moe.expert_count", E);
  set_int(&w, "qwen3moe.expert_used_count", 2);
  set_int(&w, "qwen3moe.expert_feed_forward_length", F);
  if (which == SIGMOID)
    set_int(&w, "qwen3moe.expert_gating_func", 2);
  if (which == SHARED)
    set_int(&w, "qwen3moe.expert_shared_count", 1);
  if (which == UNNORMALIZED) {
    set(&w, "qwen3moe.expert_weights_norm", QG_META_BOOL);
    put(&w.settings, &(uint8_t){0}, 1);
  }
  if (which == SCALED)
    set_float(&w, "qwen3moe.expert_weights_scale", 2.0f);
  const char *norms[] = {"output_norm.weight", "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight",
                         "blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"};
  const char *matrices[] = {"token_embd.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                            "blk.0.attn_v.weight", "blk.0.attn_output.weight"};
  for (size_t i = 0; i < sizeof norms / sizeof *norms; ++i)
    tensor(&w, norms[i], QG_TYPE_BF16, 0, H, NULL, H * 2);
  for (size_t i = 0; i < sizeof matrices / sizeof *matrices; ++i)
    tensor(&w, matrices[i], QG_TYPE_BF16, H, H, NULL, H * H * 2);
  tensor(&w, "blk.0.ffn_gate_inp.weight", QG_TYPE_F32, H, E, NULL, H * E * 4);
  bank_tensor(&w, "blk.0.ffn_gate_exps.weight", QG_TYPE_Q4_0, H, F, E, NULL, E * F * H / 32 * 18);
  bank_tensor(&w, "blk.0.ffn_down_exps.weight", QG_TYPE_Q8_0, F, H, E, NULL, E * H * F / 32 * 34);
  uint32_t up = which == MISMATCH ? QG_TYPE_Q8_0 : which == UNSUPPORTED ? QG_TYPE_Q8_1 : QG_TYPE_Q4_0;
  uint64_t shape[] = {which == WRONG_WIDTH ? H / 2 : H, which == WRONG_AXES ? E : F,
                      which == WRONG_AXES ? F : E};
  uint64_t bytes;
  assert(!qg_tensor_bytes(up, 3, shape, NULL, &bytes));
  bank_tensor(&w, "blk.0.ffn_up_exps.weight", up, shape[0], shape[1], shape[2], NULL, bytes);
  char path[256];
  snprintf(path, sizeof path, "%s/model.gguf", directory);
  finish(&w, path);
  *error = 0;
  int status = qd_decoder_validate_checkpoint(directory, error, sizeof error);
  unlink(path);
  if (why ? !status || !strstr(error, why) : status) {
    fprintf(stderr, "GGUF: expected '%s', got '%s'\n", why ? why : "", error);
    exit(1);
  }
}

// Two layers of GLM, the second with experts. bits 0 leaves the banks unpacked.
static void check_glm(const tensors t, const char *why) {
  enum { H = 512, F = 512, V = 128, HEADS = 4, RANK = 64, E = 16, EF = 64 };
  header h = {0};
  uint32_t bits = t.bits;
  matrix(&h, &t, "model.embed_tokens", V, H, 4);
  add(&h, &t, "model.norm", "weight", "BF16", H, 0);
  matrix(&h, &t, "lm_head", V, H, 4);
  for (int i = 0; i < 2; ++i) {
    char name[96];
#define L(rest) (snprintf(name, sizeof name, "model.layers.%d." rest, i), name)
    add(&h, &t, L("input_layernorm"), "weight", "BF16", H, 0);
    add(&h, &t, L("post_attention_layernorm"), "weight", "BF16", H, 0);
    matrix(&h, &t, L("self_attn.q_a_proj"), RANK, H, 4);
    add(&h, &t, L("self_attn.q_a_layernorm"), "weight", "BF16", RANK, 0);
    matrix(&h, &t, L("self_attn.q_b_proj"), HEADS * 256, RANK, t.loose ? 0 : bits);
    matrix(&h, &t, L("self_attn.kv_a_proj_with_mqa"), 576, H, 4);
    add(&h, &t, L("self_attn.kv_a_layernorm"), "weight", "BF16", 512, 0);
    bank(&h, &t, L("self_attn.embed_q"), HEADS, 512, 192, bits);
    bank(&h, &t, L("self_attn.unembed_out"), HEADS, 256, 512, bits);
    matrix(&h, &t, L("self_attn.o_proj"), H, HEADS * 256, 4);
    if (!i) {
      matrix(&h, &t, L("mlp.gate_proj"), F, H, 4);
      matrix(&h, &t, L("mlp.up_proj"), F, H, 4);
      matrix(&h, &t, L("mlp.down_proj"), H, F, 4);
      continue;
    }
    add(&h, &t, L("mlp.gate"), "weight", "BF16", E, H);
    add(&h, &t, L("mlp.gate"), "e_score_correction_bias", "F32", E, 0);
    matrix(&h, &t, L("mlp.shared_experts.gate_proj"), EF, H, 4);
    matrix(&h, &t, L("mlp.shared_experts.up_proj"), EF, H, 4);
    matrix(&h, &t, L("mlp.shared_experts.down_proj"), H, EF, 4);
    bank(&h, &t, L("mlp.switch_mlp.gate_proj"), E, EF, H, bits);
    bank(&h, &t, L("mlp.switch_mlp.up_proj"), E, EF, H, t.head_bits ? t.head_bits : bits);
    bank(&h, &t, L("mlp.switch_mlp.down_proj"), E, H, EF, bits);
#undef L
  }
  check_tensors(&h, &t,
                "{" GLM ",\"hidden_size\":512,\"intermediate_size\":512,\"moe_intermediate_size\":64,"
                "\"num_attention_heads\":4,\"num_key_value_heads\":4,\"n_routed_experts\":16,"
                "\"num_hidden_layers\":2,\"q_lora_rank\":64,\"vocab_size\":128}",
                why);
}

// One layer of Mistral Small 4 (wrapped under language_model. with a skipped vision tensor).
static void check_mistral4(const tensors t, const char *why) {
  enum { H = 512, V = 128, HEADS = 4, RANK = 128, L = 256, P = 64, VAL = 128, E = 64, EF = 64 };
  header h = {0};
  uint32_t bits = t.bits;
  add(&h, &t, "vision_tower.patch_conv", "weight", "BF16", 16, 16);
  matrix(&h, &t, "language_model.model.embed_tokens", V, H, bits);
  add(&h, &t, "language_model.model.norm", "weight", "BF16", H, 0);
  matrix(&h, &t, "language_model.lm_head", V, H, bits);
#define S "language_model.model.layers.0."
  add(&h, &t, S "input_layernorm", "weight", "BF16", H, 0);
  add(&h, &t, S "post_attention_layernorm", "weight", "BF16", H, 0);
  matrix(&h, &t, S "self_attn.q_a_proj", RANK, H, bits);
  add(&h, &t, S "self_attn.q_a_layernorm", "weight", "BF16", RANK, 0);
  matrix(&h, &t, S "self_attn.q_b_proj", HEADS * (P + 64), RANK, bits);
  matrix(&h, &t, S "self_attn.kv_a_proj_with_mqa", L + 64, H, bits);
  add(&h, &t, S "self_attn.kv_a_layernorm", "weight", "BF16", L, 0);
  matrix(&h, &t, S "self_attn.kv_b_proj", HEADS * (P + VAL), L, t.loose ? 0 : bits);
  matrix(&h, &t, S "self_attn.o_proj", H, HEADS * VAL, bits);
  matrix(&h, &t, S "mlp.gate", E, H, t.router_bits);
  matrix(&h, &t, S "mlp.shared_experts.gate_proj", EF, H, bits);
  matrix(&h, &t, S "mlp.shared_experts.up_proj", EF, H, bits);
  matrix(&h, &t, S "mlp.shared_experts.down_proj", H, EF, bits);
  bank(&h, &t, S "mlp.switch_mlp.gate_proj", E, EF, H, bits);
  bank(&h, &t, S "mlp.switch_mlp.up_proj", E, EF, H, bits);
  bank(&h, &t, S "mlp.switch_mlp.down_proj", E, H, EF, bits);
#undef S
  check_tensors(&h, &t,
                "{\"model_type\":\"mistral3\",\"architectures\":[\"Mistral3ForConditionalGeneration\"],"
                "\"text_config\":{\"model_type\":\"mistral4\",\"hidden_size\":512,"
                "\"intermediate_size\":512,\"vocab_size\":128,\"num_hidden_layers\":1,"
                "\"num_attention_heads\":4,\"num_key_value_heads\":4,\"head_dim\":128,"
                "\"max_position_embeddings\":1048576,\"rms_norm_eps\":1e-6,\"hidden_act\":\"silu\","
                "\"q_lora_rank\":128,\"kv_lora_rank\":256,\"qk_nope_head_dim\":64,"
                "\"qk_rope_head_dim\":64,\"v_head_dim\":128,\"rope_interleave\":true,"
                "\"n_routed_experts\":64,\"num_experts_per_tok\":4,\"moe_intermediate_size\":64,"
                "\"n_shared_experts\":1,\"first_k_dense_replace\":0,\"norm_topk_prob\":true,"
                "\"routed_scaling_factor\":1.0,\"eos_token_id\":2,\"rope_parameters\":{"
                "\"type\":\"yarn\",\"factor\":128.0,\"beta_fast\":32.0,\"beta_slow\":1.0,"
                "\"original_max_position_embeddings\":8192,\"rope_theta\":10000.0,"
                "\"mscale\":1.0,\"mscale_all_dim\":1.0,\"llama_4_scaling_beta\":0.1}}}",
                why);
}

// One GPT-OSS layer at its actual projection widths, with a small vocabulary.
static void check_gpt(const char *extra, const char *scale_type, const char *without,
                      const char *why) {
  const char base[] =
      "\"model_type\":\"gpt_oss\",\"architectures\":[\"GptOssForCausalLM\"],\"hidden_size\":2880,"
      "\"intermediate_size\":2880,\"vocab_size\":128,\"num_hidden_layers\":1,"
      "\"num_attention_heads\":64,\"num_key_value_heads\":8,\"head_dim\":64,"
      "\"max_position_embeddings\":131072,\"rms_norm_eps\":0.00001,\"rope_theta\":150000,"
      "\"rope_scaling\":{\"rope_type\":\"yarn\",\"truncate\":false,\"factor\":32,"
      "\"original_max_position_embeddings\":4096},\"num_local_experts\":32,"
      "\"num_experts_per_tok\":4,\"sliding_window\":128,\"attention_bias\":true,"
      "\"quantization\":{\"mode\":\"mxfp4\",\"bits\":4,\"group_size\":32}";
  char config[1024];
  snprintf(config, sizeof config, "{%s,%s}", base, extra);
  enum { H = 2880, E = 32 };
  header h = {0};
  tensors t = {.without = without};
  matrix(&h, &t, "model.embed_tokens", 128, H, 8);
  matrix(&h, &t, "lm_head", 128, H, 8);
  add(&h, &t, "model.norm", "weight", "BF16", H, 0);
  add(&h, &t, "model.layers.0.input_layernorm", "weight", "BF16", H, 0);
  add(&h, &t, "model.layers.0.post_attention_layernorm", "weight", "BF16", H, 0);
  add(&h, &t, "model.layers.0.self_attn", "sinks", "BF16", 64, 0);
  const char *const dense[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                               "self_attn.o_proj", "mlp.router"};
  const uint32_t rows[] = {4096, 512, 512, H, E};
  char name[96];
  for (int i = 0; i < 5; ++i) {
    snprintf(name, sizeof name, "model.layers.0.%s", dense[i]);
    matrix(&h, &t, name, rows[i], i == 3 ? 4096 : H, 8);
    add(&h, &t, name, "bias", "BF16", rows[i], 0);
  }
  const char *const parts[] = {"gate", "up", "down"};
  for (int i = 0; i < 3; ++i) {
    snprintf(name, sizeof name, "model.layers.0.mlp.experts.%s_proj", parts[i]);
    add_bank(&h, &t, name, "weight", "U32", E, H, H / 8);
    add_bank(&h, &t, name, "scales", scale_type, E, H, H / 32);
    add(&h, &t, name, "bias", "BF16", E, H);
  }
  check_tensors(&h, &t, config, why);
  if (!why) {
    qd_decoder_config c;
    assert(!load(config, &c) && c.rope.fractional && c.sliding_window == 128);
    float freq[32];
    qd_decoder_rope_frequencies(&c, freq);
    assert(fabsf(freq[10] - 0.0193350011f) < 1e-7f);
  }
}

int main(void) {
  assert(mkdtemp(directory));
  const char *sliding = "\"layer_types\":[\"sliding_attention\"]";
  check_gpt(sliding, "U8", NULL, NULL);
  check_gpt(sliding, "BF16", NULL, "expected MXFP4");
  check_gpt(sliding, "U8", "model.layers.0.self_attn.sinks", "missing tensor");
  check_gpt(sliding, "U8", "model.layers.0.mlp.experts.gate_proj.bias", "missing tensor");
  check_gpt("\"layer_types\":[\"full_attention\"]", "U8", NULL, "alternating");
  check_gpt("\"swiglu_limit\":9", "U8", NULL, "SwiGLU limit");
  qd_decoder_config c;
  assert(!load("{" QWEN3 "," THETA ",\"rope_scaling\":null,\"eos_token_id\":151645}", &c));
  assert(c.hidden == 1024 && c.inter == 3072 && c.vocab == 151936 && c.layers == 28);
  assert(c.heads == 16 && c.kv_heads == 8 && c.head_dim == 128 && c.max_positions == 40960);
  assert(c.qk_norm && c.tied && c.eps == 1e-6f && c.eos_count == 1 && c.eos[0] == 151645);
  check_rope(&c, (float[]){1.0f, 0.03162278f, 0.001f, 3.162278e-05f, 1.240938e-06f});

  // Qwen3-30B-A3B uses grouped attention and only routed experts.
  assert(!load("{" QWEN3_MOE "}", &c));
  assert(c.qk_norm && !c.latent && c.softmax && !c.shared_inter && !c.dense_layers);
  assert(c.experts == 128 && c.top_k == 8 && c.expert_inter == 768 && c.expert_scale == 1.0f);
  assert(qd_decoder_has_experts(&c, 0) && qd_decoder_has_experts(&c, 47));
  refuse("{" QWEN3_MOE ",\"architectures\":[\"Qwen3ForCausalLM\"]}", "not a qwen3_moe");
  refuse("{" QWEN3_MOE ",\"decoder_sparse_step\":2}", "decoder_sparse_step");
  refuse("{" QWEN3_MOE ",\"mlp_only_layers\":[0]}", "mlp_only_layers");
  refuse("{" QWEN3_MOE ",\"norm_topk_prob\":false}", "norm_topk_prob");
  refuse("{" QWEN3_MOE ",\"scoring_func\":\"sigmoid\"}", "scoring_func");
  refuse("{" QWEN3_MOE ",\"routed_scaling_factor\":1.8}", "routed_scaling_factor");
  refuse("{" QWEN3_MOE ",\"num_experts_per_tok\":33}", "33 of 128 experts");
  refuse("{" QWEN3_MOE ",\"num_experts\":528}", "8 of 528 experts");
  // GPT-OSS 120B (128 experts, 36 layers, MXFP4 + 8-bit g32/g64 overrides).
  assert(!load("{\"model_type\":\"gpt_oss\",\"architectures\":[\"GptOssForCausalLM\"],"
               "\"hidden_size\":2880,\"intermediate_size\":2880,\"vocab_size\":201088,"
               "\"num_hidden_layers\":36,\"num_attention_heads\":64,\"num_key_value_heads\":8,"
               "\"head_dim\":64,\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-5,"
               "\"rope_theta\":150000,\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":32.0,"
               "\"beta_fast\":32.0,\"beta_slow\":1.0,\"original_max_position_embeddings\":4096,"
               "\"truncate\":false},\"num_local_experts\":128,\"num_experts_per_tok\":4,"
               "\"experts_per_token\":4,\"sliding_window\":128,\"swiglu_limit\":7.0,"
               "\"attention_bias\":true,\"tie_word_embeddings\":false,"
               "\"quantization\":{\"mode\":\"mxfp4\",\"bits\":4,\"group_size\":32}}",
               &c));
  assert(c.mxfp4 && c.experts == 128 && c.layers == 36 && c.top_k == 4 && c.sliding_window == 128);
  refuse("{" QWEN3_MOE ",\"moe_intermediate_size\":65}", "128 experts x 65");

  // Newer files keep the same settings in rope_parameters.
  assert(!load("{" QWEN3 ",\"rope_parameters\":{\"rope_type\":\"default\"," THETA "}}", &c));
  assert(c.rope.type == QD_ROPE_DEFAULT && c.rope.theta == 1e6f && !c.eos_count);

  // DeepSeek-R1-0528-Qwen3-8B.
  assert(!load("{" QWEN3 "," THETA ",\"rope_scaling\":{" YARN
               ",\"attn_factor\":0.8782488562869419}}", &c));
  assert(c.rope.type == QD_ROPE_YARN && fabsf(c.rope.attention_factor - 1.1386294f) < 1e-6f);
  assert(fabsf(c.rope.attention_factor * c.rope.attn_factor - 1.0f) < 1e-6f);
  check_rope(&c, (float[]){1.0f, 0.03162278f, 0.0006029411f, 7.905694e-06f, 3.102344e-07f});
  assert(!load("{" QWEN3 "," THETA ",\"rope_scaling\":{" YARN ",\"attention_factor\":1.0}}", &c));
  assert(c.rope.attention_factor == 1.0f && c.rope.attn_factor == 0.0f);

  // Llama 3.2 1B, and 3.1 8B, which has no head_dim.
  assert(!load("{" LLAMA ",\"hidden_size\":2048,\"num_hidden_layers\":16,\"head_dim\":64,"
               "\"tie_word_embeddings\":true," LLAMA3("32.0") "}", &c));
  assert(!c.qk_norm && c.tied && c.head_dim == 64 && c.eos_count == 3 && c.eos[2] == 128009);
  check_rope(&c, (float[]){1.0f, 0.03760603f, 0.0004295567f, 1.661967e-06f, 9.418307e-08f});
  assert(!load("{" LLAMA ",\"hidden_size\":4096,\"num_hidden_layers\":32," LLAMA3("8.0") "}", &c));
  assert(!c.tied && c.head_dim == 128);
  check_rope(&c, (float[]){1.0f, 0.03760603f, 0.0005248461f, 6.64787e-06f, 3.068926e-07f});

  // GLM-4.7-Flash: 192 plain and 64 rotated channels of a query.
  assert(!load("{" GLM_FLASH ",\"eos_token_id\":[154820,154827,154829]}", &c));
  assert(c.latent && !c.softmax && c.kv_heads == 1 && c.head_dim == 256 && c.q_rank == 768 && !c.tied);
  assert(c.experts == 64 && c.top_k == 4 && c.expert_inter == 1536 && c.shared_inter == 1536);
  assert(c.dense_layers == 1 && c.expert_scale == 1.8f && c.eps == 1e-5f && c.eos_count == 3);
  assert(!qd_decoder_has_experts(&c, 0) && qd_decoder_has_experts(&c, 1));
  check_rope(&c, (float[]){1.0f, 0.03162278f, 0.001f, 3.162278e-05f, 1.539927e-06f});
  refuse("{" GLM_FLASH ",\"kv_lora_rank\":256}", "kv_lora_rank must be 512");
  refuse("{" GLM_FLASH ",\"n_group\":8}", "n_group must be 1");
  refuse("{" GLM_FLASH ",\"norm_topk_prob\":false}", "norm_topk_prob false is not supported");
  refuse("{" GLM_FLASH ",\"scoring_func\":\"softmax\"}", "scoring_func 'softmax'");
  refuse("{" GLM_FLASH ",\"first_k_dense_replace\":48}", "between 0 and 47");
  refuse("{" GLM_FLASH ",\"num_experts_per_tok\":33}", "33 of 64 experts");
  refuse("{" GLM_FLASH ",\"num_attention_heads\":6}", "unsupported dimensions");

  // A draft for another model.
  refuse("{\"model_type\":\"qwen3\",\"architectures\":[\"DFlash2DraftModel\"]}",
         "'DFlash2DraftModel' is not a qwen3 chat model, but a draft for one");
  refuse("{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3DSparkModel\"]}", "not a qwen3 chat");
  refuse("{\"model_type\":\"qwen3\"}", "architecture '' is not");
  refuse("{\"model_type\":\"qwen3_next\",\"architectures\":[\"Qwen3NextForCausalLM\"]}",
         "model_type 'qwen3_next' is not supported");
  refuse("[]", "not an object");
  // Settings that would change the output. A later duplicate key wins.
  refuse("{" QWEN3 "," THETA ",\"attention_bias\":true}", "attention_bias is not supported");
  refuse("{" QWEN3 "," THETA ",\"use_sliding_window\":true}", "use_sliding_window is not");
  refuse("{" QWEN3 "," THETA ",\"hidden_act\":\"gelu\"}", "hidden_act 'gelu'");
  refuse("{" QWEN3 "," THETA ",\"rope_scaling\":{\"type\":\"linear\",\"factor\":2}}",
         "rope_type 'linear' is not supported");
  refuse("{" QWEN3 "," THETA ",\"rope_scaling\":{" YARN ",\"truncate\":false}}", "truncate false");
  refuse("{" QWEN3 "}", "rope_theta must be a positive number");
  refuse("{" QWEN3 "," THETA ",\"num_key_value_heads\":3}", "unsupported dimensions");
  refuse("{" QWEN3 "," THETA ",\"head_dim\":96}", "8 x 96");
  refuse("{" QWEN3 "," THETA ",\"hidden_size\":-1}", "hidden_size must be a positive integer");
  refuse("{" QWEN3 "," THETA ",\"eos_token_id\":151936}", "outside the vocabulary");

  check_file((tensors){.qk_norm = true, .bits = 4}, NULL);
  check_file((tensors){.qk_norm = true, .bits = 4, .head_bits = 8}, NULL);
  check_file((tensors){.qk_norm = true, .bits = 4, .scales = "F16"}, NULL);
  check_file((tensors){.tied = true}, NULL);
  check_file((tensors){.bits = 4, .misaligned = true}, NULL);
  check_file((tensors){.bits = 4, .head_scales = "F16", .no_steps = true}, NULL);
  check_file((tensors){.bits = 4, .scales = "F16", .norms = "F16", .misaligned = true}, NULL); // Llama
  check_file((tensors){.tied = true, .bits = 3}, NULL);
  check_file((tensors){.tied = true, .bits = 5, .scales = "F16"}, NULL);
  check_file((tensors){.tied = true, .bits = 6}, NULL);
  check_file((tensors){.qk_norm = true, .bits = 2}, "model.embed_tokens.weight: expected [128, 512]");
  check_file((tensors){.bits = 4, .norms = "F32"}, "model.norm.weight: expected BF16 or F16 [512]");
  check_file((tensors){.bits = 4, .extra = "model.layers.1.input_layernorm"},
             "31 tensors, but this decoder uses 30");
  check_file((tensors){.qk_norm = true, .without = "model.layers.0.self_attn.k_norm.weight"},
             "missing tensor model.layers.0.self_attn.k_norm.weight");
  check_file((tensors){.bits = 4, .without = "lm_head.biases"}, "missing tensor lm_head.biases");
  check_file((tensors){.moe = true, .bits = 4, .router_bits = 4}, NULL);
  check_file((tensors){.moe = true, .bits = 4, .router_bits = 8, .misaligned = true}, NULL);
  check_file((tensors){.moe = true, .bits = 4}, NULL); // BF16 router
  check_file((tensors){.moe = true, .bits = 4, .router_bits = 4, .router_rows = 128},
             "mlp.gate.weight: expected [64, 512]");
  check_file((tensors){.moe = true, .bits = 4, .router_bits = 4,
                       .without = "model.layers.0.mlp.gate.scales"}, "mlp.gate.scales");
  check_file((tensors){.moe = true, .bits = 4, .without = "model.layers.0.mlp.switch_mlp.down_proj.weight"},
             "mlp.switch_mlp.down_proj.weight");
  check_file((tensors){.moe = true, .bits = 4, .head_bits = 8}, "matching gate and up formats");
  check_file((tensors){.moe = true, .bits = 4, .scales = "F16"}, "BF16 scales and biases");
  check_file((tensors){.moe = true, .bits = 4, .extra = "model.layers.0.mlp.shared_experts.up_proj"},
             "tensors, but this decoder uses");
  check_gguf(VALID, NULL);
  check_gguf(MISMATCH, "matching gate and up formats");
  check_gguf(UNSUPPORTED, "up_proj.weight: expected packed GGML");
  check_gguf(WRONG_WIDTH, "up_proj.weight: expected packed GGML");
  check_gguf(WRONG_AXES, "up_proj.weight: expected packed GGML");
  check_gguf(SIGMOID, "expert_gating_func");
  check_gguf(SHARED, "n_shared_experts");
  check_gguf(UNNORMALIZED, "norm_topk_prob");
  check_gguf(SCALED, "routed_scaling_factor");

  // Qwen3-0.6B has tied embeddings in config but a separate 6-bit head.
  check_file((tensors){.qk_norm = true, .words = 64, .tied = true, .head_bits = 6,
                       .norms = "F16"}, NULL);
  check_file((tensors){.words = 48, .mcg = true, .tied = true}, NULL);
  check_file((tensors){.words = 56, .mul1 = true, .signs = true, .misaligned = true}, NULL);
  check_file((tensors){.words = 56, .mcg = true}, "unsupported EXL3 tile width");
  check_file((tensors){.words = 144}, "unsupported EXL3 tile width");
  check_file((tensors){.words = 64, .mul1 = true, .mcg = true}, "conflicting EXL3 codebooks");
  check_file((tensors){.words = 64, .without = "lm_head.svh"}, "missing tensor lm_head.sv");
  check_file((tensors){.words = 64, .packed_embed = true}, "EXL3 embeddings must be F16 or BF16");
  refuse("{" GLM_FLASH ",\"quantization_config\":{\"quant_method\":\"exl3\"}}",
         "EXL3 does not support latent attention");
  assert(!load("{" QWEN3_MOE ",\"quantization_config\":{\"quant_method\":\"exl3\"}}", &c));
  assert(c.exl3 && c.softmax && c.experts == 128 && c.top_k == 8 && c.expert_inter == 768);
  refuse("{" QWEN3_MOE ",\"quantization_config\":{\"quant_method\":\"exl3\"},"
         "\"num_experts_per_tok\":4}", "Qwen3 MoE EXL3 requires");
  for (uint32_t bits = 4; bits <= 8; bits += bits == 6 ? 2 : 1)
    check_glm((tensors){.bits = bits}, NULL);
  check_glm((tensors){.bits = 4, .misaligned = true}, NULL);
  check_glm((tensors){.bits = 4, .head_bits = 8}, "gate and up projections of one format");
  check_glm((tensors){.bits = 4, .scales = "F16"}, "BF16 scales and biases");
  check_glm((tensors){.bits = 0}, "embed_q.weight: expected [4, 512, 192]");
  check_glm((tensors){.bits = 4, .loose = true}, "latent attention needs packed matrices");
  check_glm((tensors){.bits = 4, .without = "model.layers.1.mlp.gate.e_score_correction_bias"},
            "missing tensor model.layers.1.mlp.gate.e_score_correction_bias");
  // Mistral Small 4 119B (mistral3 wrapper + mistral4 text_config, YaRN + Llama 4 scaling).
  assert(!load(
      "{\"model_type\":\"mistral3\",\"architectures\":[\"Mistral3ForConditionalGeneration\"],"
      "\"text_config\":{\"model_type\":\"mistral4\",\"hidden_size\":4096,"
      "\"intermediate_size\":12288,\"vocab_size\":131072,\"num_hidden_layers\":36,"
      "\"num_attention_heads\":32,\"num_key_value_heads\":32,\"head_dim\":128,"
      "\"max_position_embeddings\":1048576,\"rms_norm_eps\":1e-6,\"hidden_act\":\"silu\","
      "\"q_lora_rank\":1024,\"kv_lora_rank\":256,\"qk_nope_head_dim\":64,"
      "\"qk_rope_head_dim\":64,\"v_head_dim\":128,\"rope_interleave\":true,"
      "\"n_routed_experts\":128,\"num_experts_per_tok\":4,\"moe_intermediate_size\":2048,"
      "\"n_shared_experts\":1,\"first_k_dense_replace\":0,\"norm_topk_prob\":true,"
      "\"routed_scaling_factor\":1.0,\"eos_token_id\":2,\"rope_parameters\":{"
      "\"type\":\"yarn\",\"factor\":128.0,\"beta_fast\":32.0,\"beta_slow\":1.0,"
      "\"original_max_position_embeddings\":8192,\"rope_theta\":10000.0,"
      "\"mscale\":1.0,\"mscale_all_dim\":1.0,\"llama_4_scaling_beta\":0.1}}}",
      &c));
  assert(c.latent && c.softmax && c.kv_b_proj && c.prefixed && c.latent_dim == 256 &&
         c.latent_plain == 64 && c.latent_value == 128 && c.head_dim == 128 && c.heads == 32 &&
         c.experts == 128 && c.top_k == 4 && c.expert_inter == 2048 && c.shared_inter == 2048 &&
         c.rope.type == QD_ROPE_YARN && fabsf(c.rope.mscale_all_dim - 1.0f) < 1e-6f &&
         fabsf(c.rope.llama4_beta - 0.1f) < 1e-6f);
  // Standalone mistral4 text export (unprefixed) also parses cleanly.
  assert(!load(
      "{\"model_type\":\"mistral4\",\"architectures\":[\"Mistral4ForCausalLM\"],"
      "\"hidden_size\":4096,\"intermediate_size\":12288,\"vocab_size\":131072,"
      "\"num_hidden_layers\":36,\"num_attention_heads\":32,\"num_key_value_heads\":32,"
      "\"head_dim\":128,\"max_position_embeddings\":1048576,\"rms_norm_eps\":1e-6,"
      "\"q_lora_rank\":1024,\"kv_lora_rank\":256,\"qk_nope_head_dim\":64,"
      "\"qk_rope_head_dim\":64,\"v_head_dim\":128,\"n_routed_experts\":128,"
      "\"num_experts_per_tok\":4,\"moe_intermediate_size\":2048,\"n_shared_experts\":1,"
      "\"first_k_dense_replace\":0,\"rope_theta\":10000.0,\"eos_token_id\":2}",
      &c));
  assert(c.latent && c.softmax && c.kv_b_proj && !c.prefixed);
  check_mistral4((tensors){.bits = 4, .router_bits = 8}, NULL);
  check_mistral4((tensors){.bits = 4, .router_bits = 0, .loose = true}, NULL);
  check_mistral4((tensors){.bits = 4, .without = "language_model.model.layers.0.self_attn.kv_b_proj.weight"},
                 "missing tensor language_model.model.layers.0.self_attn.kv_b_proj.weight");
  rmdir(directory);
  puts("decoder config: ok");
}
