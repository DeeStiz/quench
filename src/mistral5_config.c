// Mistral 5 consolidated checkpoints: params.json, tensor manifest, byte
// accounting and state sizes. See mistral5_config.h and docs/nemochonk.md.
#include "mistral5_config.h"

#include "affine_format.h"
#include "checkpoint.h"
#include "gguf_model.h"
#include "model_family.h"
#include "weight_read.h"

#include <jansson.h>

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

int m5_is_consolidated(const char *directory) {
  char path[4096];
  struct stat st;
  snprintf(path, sizeof path, "%s/config.json", directory);
  if (!stat(path, &st) || errno != ENOENT)
    return 0;
  snprintf(path, sizeof path, "%s/params.json", directory);
  return !stat(path, &st) && S_ISREG(st.st_mode);
}

// ---- params.json schema ------------------------------------------------------
//
// Every key Quench knows, with the values it implements. A key that is not
// listed is refused (a newer format may change its meaning); a listed key with
// another value is refused with the reason. Optional keys default to the value
// the reader implements.

typedef enum { S_UINT, S_NUM, S_BOOL, S_STR, S_NULL, S_OBJ, S_OBJ_NULL, S_STR_NULL, S_ANY_UINT, S_ANY } kind;

typedef struct spec spec;
struct spec {
  const char *key;
  kind kind;
  int required;
  uint64_t lo, hi;     // S_UINT inclusive bounds
  int want_bool;       // S_BOOL: -1 any
  const char *want;    // S_STR: exact value, or NULL for any
  const spec *sub;     // S_OBJ / S_OBJ_NULL
  const char *why;     // why another value is refused
};

#define U(k, l, h, w) {.key = k, .kind = S_UINT, .required = 1, .lo = l, .hi = h, .why = w}
#define UANY(k) {.key = k, .kind = S_ANY_UINT, .required = 1}
#define NUM(k) {.key = k, .kind = S_NUM, .required = 1}
#define B(k, v, w) {.key = k, .kind = S_BOOL, .required = 1, .want_bool = v, .why = w}
#define BOPT(k, v, w) {.key = k, .kind = S_BOOL, .want_bool = v, .why = w}
#define STR(k, v, w) {.key = k, .kind = S_STR, .required = 1, .want = v, .why = w}
#define NUL(k, w) {.key = k, .kind = S_NULL, .why = w}
#define OBJ(k, s) {.key = k, .kind = S_OBJ, .required = 1, .sub = s}
#define OBJN(k, s) {.key = k, .kind = S_OBJ_NULL, .sub = s}
#define ANY(k) {.key = k, .kind = S_ANY}
#define LIST(k) {.key = k, .kind = S_ANY, .required = 1}
#define END {.key = NULL}
#define BIG 0xFFFFFFFFull

static const char k_mla[] = "multi-head latent attention is a Mistral Large 4 layout, not implemented";
static const char k_qscale[] =
    "the converter reads fp8 e4m3 block qscales with UE8M0 exponents, one per 32 inputs";

static const spec k_dsa[] = {
    U("topk", 1, 1u << 20, NULL),
    U("n_heads", 1, 64, NULL),
    U("head_dim", 1, 1024, NULL),
    U("rope_head_dim", 0, 0, "indexer rotary dimensions are not implemented (attention is NoPE)"),
    B("match_nope", 1, "the indexer follows the trunk's NoPE attention"),
    B("ssmax_scaling", 0, "scalable-softmax indexer scaling is not implemented"),
    NUM("norm_eps"),
    {.key = "sharing", .kind = S_STR_NULL, .required = 1},
    B("fp8_indexer", -1, NULL),
    B("fp8_kv_cache", -1, NULL),
    END};

static const spec k_moe[] = {
    UANY("expert_parallel"),
    UANY("expert_model_parallel"),
    U("route_every_n", 1, 1, "the hybrid pattern places every MoE block"),
    U("first_k_dense_replace", 0, 0, "the hybrid pattern places every dense block"),
    U("num_experts", 1, 4096, NULL),
    U("num_experts_per_tok", 1, 64, NULL),
    U("num_expert_groups", 1, 1, "grouped routing is not implemented"),
    U("num_expert_groups_per_tok", 1, 1, "grouped routing is not implemented"),
    NUM("routed_scale"),
    U("expert_hidden_dim", 32, 1u << 20, NULL),
    U("num_shared_experts", 1, 1, "exactly one shared expert is implemented"),
    U("expert_latent_dim", 32, 1u << 20, "experts run in a latent space (expert_latent_dim)"),
    B("expert_latent_rms_norm", 1, "the latent RMSNorm is part of the implemented MoE (vLLM requires it)"),
    B("shortcut_moe_pos1", 1, "only the shortcut MoE at position 1 is implemented (vLLM requires it)"),
    STR("experts_fake_quant", "mxfp4", "routed experts are read as MXFP4"),
    STR("renorm_strategy", "NORMALIZED_SIGMOID", "only normalised sigmoid routing is implemented"),
    B("use_load_balancing_bias", 1, "routing reads the load-balancing bias (router_biases)"),
    STR("router_bias_space", "score",
        "the bias is added to sigmoid scores; a logit-space bias is not implemented"),
    END};

static const spec k_vision[] = {
    U("image_token_id", 0, BIG, NULL),
    U("image_break_token_id", 0, BIG, NULL),
    U("image_end_token_id", 0, BIG, NULL),
    U("intermediate_size", 1, 1u << 20, NULL),
    U("num_hidden_layers", 1, 256, NULL),
    U("num_attention_heads", 1, 256, NULL),
    STR("mm_projector_id", "patch_merge", "only the patch-merge projector is implemented"),
    U("spatial_merge_size", 1, 8, NULL),
    U("hidden_size", 1, 1u << 16, NULL),
    U("num_channels", 3, 3, "images are RGB"),
    U("image_size", 1, 1u << 16, NULL),
    U("max_image_size", 1, 1u << 16, NULL),
    U("patch_size", 1, 256, NULL),
    NUM("rope_theta"),
    B("add_pre_mm_projector_layer_norm", 1, "the merger reads pre_mm_projector_norm"),
    B("adapter_bias", 0, "the vision-language adapter has no bias tensors"),
    B("projector_gelu_tanh_approximate", -1, NULL),
    END};

static const spec k_mtp_dsa[] = {
    U("topk", 1, 1u << 20, NULL),
    U("n_heads", 1, 64, NULL),
    U("head_dim", 1, 1024, NULL),
    U("rope_head_dim", 0, 0, "indexer rotary dimensions are not implemented (attention is NoPE)"),
    B("match_nope", 1, "the indexer follows the trunk's NoPE attention"),
    B("ssmax_scaling", 0, "scalable-softmax indexer scaling is not implemented"),
    NUM("norm_eps"),
    NUL("sharing", "index sharing does not apply to the MTP layer (vLLM refuses it)"),
    B("fp8_indexer", -1, NULL),
    BOPT("fp8_kv_cache", -1, NULL),
    END};

static const spec k_mtp[] = {
    U("n_layers", 1, 1, "one sequential MTP layer is implemented"),
    U("depth", 1, 8, NULL),
    NUL("ragged_attention", "sliding-window MTP attention is not implemented"),
    STR("target_activation_layers", "-1", "the MTP head reads the final hidden state"),
    STR("norm_strategy", "megatron", "only megatron MTP norms (mtp_norm_e, mtp_norm_h) are implemented"),
    NUL("dspark", "DSpark drafting is a Mistral Large 4 head, not implemented here"),
    B("is_moe", 1, "the MTP layer's MoE tensors are what the reader checks"),
    STR("nope", "nope", "only position-free (NoPE) attention is implemented"),
    B("shortcut_moe", 1, "the MTP layer's shortcut MoE is what the reader checks"),
    OBJ("dsa", k_mtp_dsa),
    BOPT("index_share_for_mtp_iteration", 0, "vLLM does not support MTP index sharing"),
    END};

static const spec k_decay[] = {
    STR("activation", "softplus", "only softplus decay is implemented"),
    NUL("lower_bound", "a decay lower bound needs another recurrence, not implemented"),
    END};

static const spec k_gdp[] = {
    U("n_qk_heads", 1, 256, NULL),
    U("n_v_heads", 1, 256, NULL),
    U("qk_head_dim", 1, 1024, NULL),
    U("v_head_dim", 1, 1024, NULL),
    U("conv_kernel_size", 2, 8, NULL),
    STR("output_gate", "mamba2", "only the Mamba2 output gate is implemented"),
    OBJ("decay", k_decay),
    U("num_householder", 1, 8, NULL),
    END};

static const spec k_retention[] = {NUM("init"), NUM("max_forget"), END};
static const spec k_wide[] = {
    U("num_residuals", 1, 16, NULL),
    B("wide_embedding", 0, "a wide embedding is not implemented"),
    NUM("write_init_scale"),
    OBJ("retention", k_retention),
    END};
static const spec k_residual[] = {
    NUL("residual_discount", "residual discount is not implemented"),
    OBJ("wide_residual", k_wide),
    END};

static const spec k_quant[] = {
    STR("qscheme_act", "BLOCK", k_qscale),
    STR("qformat_weight", "fp8_e4m3", k_qscale),
    B("qdynamic_act", 1, k_qscale),
    STR("qscheme_weight", "BLOCK", k_qscale),
    B("use_ue8m0_for_qscales", 1, k_qscale),
    U("block_size_out", 1, 1, k_qscale),
    U("block_size_in", 32, 32, k_qscale),
    B("quantize_kv_a", 0, k_qscale),
    STR("qformat_act", "fp8_e4m3", k_qscale),
    B("quantize_attn_projections", 1, k_qscale),
    B("quantize_indexer_q_projection", 1, k_qscale),
    END};

static const spec k_converted[] = {
    B("PackMxfp4RoutedExperts", 1, "routed experts must be packed MXFP4 (U8 words, UE8M0 scales)"),
    END};

static const spec k_params[] = {
    U("dim", 64, 1u << 16, NULL),
    U("n_layers", 1, M5_MAX_SUBLAYERS, NULL),
    U("head_dim", 1, 1024, NULL),
    U("hidden_dim", 1, 1u << 20, NULL),
    U("n_heads", 1, 256, NULL),
    U("n_kv_heads", 1, 256, NULL),
    NUM("rope_theta"),
    NUM("norm_eps"),
    U("vocab_size", 1, 1u << 22, NULL),
    B("tied_embeddings", 0, "the checkpoint ships output.weight; tied embeddings are not implemented"),
    U("max_position_embeddings", 1, 1ull << 32, NULL),
    NUL("ragged_attention", "sliding-window (ragged) attention is not implemented"),
    STR("nope", "nope", "only position-free (NoPE) attention is implemented"),
    NUL("softmax_tanh_gating", "tanh softmax gating is not implemented"),
    NUL("llama_4_scaling", "Llama 4 attention temperature scaling is not implemented"),
    NUL("q_lora_rank", k_mla),
    NUL("qk_rope_head_dim", k_mla),
    NUL("qk_nope_head_dim", k_mla),
    NUL("kv_lora_rank", k_mla),
    NUL("v_head_dim", k_mla),
    BOPT("ssmax_scaling", 0, "scalable-softmax attention scaling is not implemented"),
    BOPT("lerope", 0, "LeRoPE is not implemented"),
    OBJ("dsa", k_dsa),
    NUL("yarn", "YaRN scaling is not implemented (attention is NoPE)"),
    NUL("kv_sharing", "cross-layer KV sharing is not implemented"),
    OBJ("moe", k_moe),
    OBJN("vision_encoder", k_vision),
    OBJN("mtp", k_mtp),
    STR("hybrid_layer_pattern", NULL, NULL),
    STR("layer_naming_convention", "megatron", "only megatron sublayer names are implemented (vLLM requires them)"),
    STR("ffn_type", "squared_relu", "only the squared-ReLU FFN is implemented"),
    NUM("squared_relu_tanh_clamp_scale"),
    BOPT("unemb_logits_in_fp32", -1, NULL),
    OBJ("gdp", k_gdp),
    OBJ("residual", k_residual),
    OBJ("quantization", k_quant),
    OBJN("converted", k_converted),
    END};

// config.json's text_config in the oQ exports of the same model. Fields the
// text engine does not read (the MTP head, token IDs) take any value.
static const spec k_text[] = {
    STR("model_type", "mistral_large5", "other conversions name and store their tensors differently"),
    U("vocab_size", 1, 1u << 22, NULL),
    U("hidden_size", 64, 1u << 16, NULL),
    U("num_hidden_layers", 1, M5_MAX_BLOCKS, NULL),
    U("num_attention_heads", 1, 256, NULL),
    U("num_key_value_heads", 1, 256, NULL),
    U("head_dim", 1, 1024, NULL),
    U("v_head_dim", 1, 1024, NULL),
    U("intermediate_size", 1, 1u << 20, NULL),
    NUM("rms_norm_eps"),
    U("max_position_embeddings", 1, 1ull << 32, NULL),
    B("tie_word_embeddings", 0, "tied embeddings are not implemented"),
    STR("hybrid_layer_pattern", NULL, NULL),
    LIST("layer_types"),
    LIST("ffn_layer_types"),
    LIST("index_topk_pattern"),
    NUM("activation_tanh_clamp_scale"),
    U("num_residual_streams", 1, 16, NULL),
    NUM("wide_residual_max_forget"),
    U("linear_num_key_heads", 1, 256, NULL),
    U("linear_num_value_heads", 1, 256, NULL),
    U("linear_key_head_dim", 1, 1024, NULL),
    U("linear_value_head_dim", 1, 1024, NULL),
    U("linear_conv_kernel_dim", 2, 8, NULL),
    U("linear_num_householder", 1, 8, NULL),
    NUL("linear_decay_lower_bound", "a decay lower bound needs another recurrence, not implemented"),
    U("n_routed_experts", 1, 4096, NULL),
    U("num_experts_per_tok", 1, 64, NULL),
    U("moe_intermediate_size", 32, 1u << 20, NULL),
    U("moe_latent_size", 32, 1u << 20, NULL),
    U("n_shared_experts", 1, 1, "exactly one shared expert is implemented"),
    NUM("routed_scaling_factor"),
    B("use_load_balancing_bias", 1, "routing reads the load-balancing bias (router_biases)"),
    STR("router_bias_space", "score",
        "the bias is added to sigmoid scores; a logit-space bias is not implemented"),
    STR("scoring_func", "sigmoid", "only normalised sigmoid routing is implemented"),
    B("norm_topk_prob", 1, "only normalised sigmoid routing is implemented"),
    U("index_topk", 1, 1u << 20, NULL),
    U("index_n_heads", 1, 64, NULL),
    U("index_head_dim", 1, 1024, NULL),
    NUM("indexer_norm_eps"),
    BOPT("unemb_logits_in_fp32", -1, NULL),
    ANY("mtp_config"),
    ANY("num_nextn_predict_layers"),
    ANY("eos_token_id"),
    ANY("bos_token_id"),
    ANY("pad_token_id"),
    ANY("dtype"),
    ANY("torch_dtype"),
    END};

static void show(const json_t *v, char *out, size_t size) {
  char *text = json_dumps(v, JSON_ENCODE_ANY | JSON_COMPACT);
  snprintf(out, size, "%s", text ? text : "?");
  if (text && strlen(text) >= size && size > 4)
    memcpy(out + size - 4, "...", 4);
  free(text);
}

static int refuse(char *error, size_t size, const char *file, const char *path, const json_t *v,
                  const char *how, const char *why) {
  char value[96];
  show(v, value, sizeof value);
  return fail(error, size, "%s: %s is %s; %s", file, path, value, why ? why : how);
}

static int check_object(const json_t *obj, const spec *s, const char *file,
                        const char *prefix, char *error, size_t size) {
  char path[160];
  const char *key;
  json_t *value;
  json_object_foreach((json_t *)obj, key, value) {
    const spec *f = s;
    while (f->key && strcmp(f->key, key))
      ++f;
    if (!f->key) {
      snprintf(path, sizeof path, "%s%s", prefix, key);
      return refuse(error, size, file, path, value,
                    "not a field this reader knows; a newer checkpoint format needs a reader update",
                    NULL);
    }
  }
  for (const spec *f = s; f->key; ++f) {
    snprintf(path, sizeof path, "%s%s", prefix, f->key);
    const json_t *v = json_object_get(obj, f->key);
    if (!v) {
      if (f->required)
        return fail(error, size, "%s: missing %s", file, path);
      continue;
    }
    switch (f->kind) {
    case S_ANY:
      break;
    case S_UINT: {
      if (!json_is_integer(v) || json_integer_value(v) < 0)
        return refuse(error, size, file, path, v, "expected a nonnegative integer", NULL);
      uint64_t x = (uint64_t)json_integer_value(v);
      if (x < f->lo || x > f->hi) {
        char how[96];
        if (f->lo == f->hi)
          snprintf(how, sizeof how, "this reader implements %llu", (unsigned long long)f->lo);
        else
          snprintf(how, sizeof how, "this reader accepts %llu to %llu", (unsigned long long)f->lo,
                   (unsigned long long)f->hi);
        return refuse(error, size, file, path, v, how, f->why);
      }
      break;
    }
    case S_ANY_UINT:
      if (!json_is_integer(v) || json_integer_value(v) < 0)
        return refuse(error, size, file, path, v, "expected a nonnegative integer", NULL);
      break;
    case S_NUM:
      if (!json_is_number(v))
        return refuse(error, size, file, path, v, "expected a number", NULL);
      break;
    case S_BOOL:
      if (!json_is_boolean(v))
        return refuse(error, size, file, path, v, "expected true or false", NULL);
      if (f->want_bool >= 0 && json_is_true(v) != f->want_bool)
        return refuse(error, size, file, path, v,
                      f->want_bool ? "this reader implements true" : "this reader implements false",
                      f->why);
      break;
    case S_STR:
      if (!json_is_string(v))
        return refuse(error, size, file, path, v, "expected a string", NULL);
      if (f->want && strcmp(json_string_value(v), f->want)) {
        char how[96];
        snprintf(how, sizeof how, "this reader implements \"%s\"", f->want);
        if (f->why) {
          char both[512];
          snprintf(both, sizeof both, "%s (this reader implements \"%s\")", f->why, f->want);
          return refuse(error, size, file, path, v, NULL, both);
        }
        return refuse(error, size, file, path, v, how, NULL);
      }
      break;
    case S_STR_NULL:
      if (!json_is_string(v) && !json_is_null(v))
        return refuse(error, size, file, path, v, "expected a string or null", NULL);
      break;
    case S_NULL:
      if (!json_is_null(v))
        return refuse(error, size, file, path, v, "this reader implements null", f->why);
      break;
    case S_OBJ:
    case S_OBJ_NULL:
      if (f->kind == S_OBJ_NULL && json_is_null(v))
        break;
      if (!json_is_object(v))
        return refuse(error, size, file, path, v, "expected an object", NULL);
      {
        char sub[160];
        snprintf(sub, sizeof sub, "%s.", path);
        if (check_object(v, f->sub, file, sub, error, size))
          return -1;
      }
      break;
    }
  }
  return 0;
}

static uint32_t u32(const json_t *o, const char *key) {
  return (uint32_t)json_integer_value(json_object_get(o, key));
}
static double num(const json_t *o, const char *key) {
  return json_number_value(json_object_get(o, key));
}

// vLLM's _expand_ml5_layer_pattern: one entry per sublayer, one for all, or a
// period that divides the pattern.
static int sharing_at(const char *list, uint32_t sublayers, uint32_t at, char *out, size_t size,
                      uint32_t *count) {
  uint32_t n = 1;
  for (const char *p = list; *p; ++p)
    n += *p == ',';
  *count = n;
  if (!(n == sublayers || n == 1 || sublayers % n == 0))
    return -1;
  uint32_t want = at % n;
  const char *p = list;
  for (uint32_t i = 0; i < want; ++i)
    p = strchr(p, ',') + 1;
  size_t len = strcspn(p, ",");
  snprintf(out, size, "%.*s", (int)(len < size ? len : size - 1), p);
  return 0;
}

// The blocks of a hybrid pattern (vLLM parse_hybrid_layer_pattern), which has
// one character for each of c->sublayers.
static int parse_pattern(m5_config *c, const char *file, const char *pattern, char *error,
                         size_t size) {
  size_t len = c->sublayers;
  memcpy(c->pattern, pattern, len + 1);
  int32_t block = -1;
  for (uint32_t i = 0; i < len; ++i) {
    char ch = pattern[i];
    if (ch == 'M' || ch == '*') {
      if (++block >= M5_MAX_BLOCKS)
        return fail(error, size, "%s: more than %d blocks", file, M5_MAX_BLOCKS);
      c->block[block] = (m5_block){.mixer = ch == 'M' ? M5_MIXER_GDP : M5_MIXER_ATTENTION,
                                   .mixer_sublayer = (uint16_t)i,
                                   .ffn_sublayer = (uint16_t)i};
      if (ch == 'M')
        ++c->gdp_blocks;
      else
        ++c->attention_blocks;
    } else if ((ch == '-' || ch == 'E') && block >= 0 && c->block[block].ffn == M5_FFN_NONE) {
      c->block[block].ffn = ch == '-' ? M5_FFN_DENSE : M5_FFN_MOE;
      c->block[block].ffn_sublayer = (uint16_t)i;
      if (ch == '-')
        ++c->dense_blocks;
      else
        ++c->moe_blocks;
    } else {
      return fail(error, size,
                  "%s: hybrid_layer_pattern has '%c' at %u; blocks are a mixer (M or *) "
                  "and at most one feed-forward (- or E)",
                  file, ch, i);
    }
    c->block_of[i] = (int16_t)block;
  }
  c->blocks = (uint32_t)(block + 1);
  return 0;
}

// An array of one string per block, each the one want gives.
static int check_blocks(const m5_config *c, const json_t *text, const char *key,
                        const char *(*want)(const m5_block *), char *error, size_t size) {
  const json_t *list = json_object_get(text, key);
  if (!json_is_array(list) || json_array_size(list) != c->blocks)
    return fail(error, size, "config.json: text_config.%s does not list the %u blocks of "
                             "hybrid_layer_pattern", key, c->blocks);
  for (uint32_t b = 0; b < c->blocks; ++b) {
    const char *have = json_string_value(json_array_get(list, b));
    const char *expect = want(&c->block[b]);
    if (!have || strcmp(have, expect))
      return fail(error, size,
                  "config.json: text_config.%s is \"%s\" at block %u; hybrid_layer_pattern "
                  "makes it \"%s\"",
                  key, have ? have : "?", b, expect);
  }
  return 0;
}

static const char *mixer_type(const m5_block *k) {
  return k->mixer == M5_MIXER_GDP ? "linear_attention" : "full_attention";
}
static const char *ffn_type(const m5_block *k) {
  return k->ffn == M5_FFN_DENSE ? "dense" : k->ffn == M5_FFN_MOE ? "moe" : "none";
}
static const char *indexer_type(const m5_block *k) {
  return k->mixer == M5_MIXER_ATTENTION ? "F" : "D";
}

static void read_mtp(const json_t *mtp, m5_config *c) {
  const json_t *dsa = json_object_get(mtp, "dsa");
  c->mtp_layers = u32(mtp, "n_layers");
  c->mtp_depth = u32(mtp, "depth");
  c->mtp_index_topk = u32(dsa, "topk");
  c->mtp_index_heads = u32(dsa, "n_heads");
  c->mtp_index_head_dim = u32(dsa, "head_dim");
  c->mtp_fp8_indexer = json_is_true(json_object_get(dsa, "fp8_indexer"));
}

// An oQ export's config.json. Its vision tower is not read. An MTP head this
// reader does not know stays out of the configuration, since the model runs
// without it.
static int parse_mlx(const json_t *config, m5_config *c, char *error, size_t size) {
  const json_t *t = json_object_get(config, "text_config");
  if (!json_is_object(json_object_get(config, "quantization")))
    return fail(error, size,
                "config.json: no quantization; Quench reads this model as an oQ4e MLX file, or as "
                "Mistral's consolidated release converted with tools/nemochonk_convert.py");
  if (check_object(t, k_text, "config.json", "text_config.", error, size))
    return -1;
  c->dim = u32(t, "hidden_size");
  c->hidden_dim = u32(t, "intermediate_size");
  c->heads = u32(t, "num_attention_heads");
  c->kv_heads = u32(t, "num_key_value_heads");
  c->head_dim = u32(t, "head_dim");
  c->vocab = u32(t, "vocab_size");
  c->max_positions = (uint64_t)json_integer_value(json_object_get(t, "max_position_embeddings"));
  c->norm_eps = num(t, "rms_norm_eps");
  c->unembed_fp32 = json_is_true(json_object_get(t, "unemb_logits_in_fp32"));
  c->tanh_clamp = num(t, "activation_tanh_clamp_scale");
  c->gdp_heads = u32(t, "linear_num_key_heads");
  c->gdp_qk_dim = u32(t, "linear_key_head_dim");
  c->gdp_v_dim = u32(t, "linear_value_head_dim");
  c->gdp_conv = u32(t, "linear_conv_kernel_dim");
  c->gdp_householder = u32(t, "linear_num_householder");
  c->index_topk = u32(t, "index_topk");
  c->index_heads = u32(t, "index_n_heads");
  c->index_head_dim = u32(t, "index_head_dim");
  c->index_norm_eps = num(t, "indexer_norm_eps");
  c->fp8_indexer = 1; // the indexer keys the engine keeps
  c->experts = u32(t, "n_routed_experts");
  c->experts_per_token = u32(t, "num_experts_per_tok");
  c->expert_hidden = u32(t, "moe_intermediate_size");
  c->expert_latent = u32(t, "moe_latent_size");
  c->shared_experts = u32(t, "n_shared_experts");
  c->routed_scale = num(t, "routed_scaling_factor");
  c->residual_streams = u32(t, "num_residual_streams");
  c->max_forget = num(t, "wide_residual_max_forget");
  c->qscale_block = 32;
  const json_t *mtp = json_object_get(t, "mtp_config");
  char unknown[256];
  if (json_is_object(mtp) &&
      !check_object(mtp, k_mtp, "config.json", "mtp_config.", unknown, sizeof unknown))
    read_mtp(mtp, c);

  if (u32(t, "linear_num_value_heads") != c->gdp_heads)
    return fail(error, size,
                "config.json: text_config.linear_num_value_heads is %u and linear_num_key_heads "
                "%u; GDP needs equal head counts",
                u32(t, "linear_num_value_heads"), c->gdp_heads);
  if (u32(t, "v_head_dim") != c->head_dim)
    return fail(error, size,
                "config.json: text_config.v_head_dim is %u and head_dim %u; attention needs equal "
                "head dimensions",
                u32(t, "v_head_dim"), c->head_dim);
  if (c->heads % c->kv_heads)
    return fail(error, size,
                "config.json: text_config.num_attention_heads %u is not a multiple of "
                "num_key_value_heads %u",
                c->heads, c->kv_heads);
  if (c->experts_per_token > c->experts)
    return fail(error, size,
                "config.json: text_config.num_experts_per_tok %u exceeds n_routed_experts %u",
                c->experts_per_token, c->experts);
  if (c->expert_latent % 32 || c->expert_hidden % 32)
    return fail(error, size, "config.json: MXFP4 experts need widths that are multiples of 32");
  const char *pattern = json_string_value(json_object_get(t, "hybrid_layer_pattern"));
  size_t len = strlen(pattern);
  if (!len || len > M5_MAX_SUBLAYERS)
    return fail(error, size,
                "config.json: text_config.hybrid_layer_pattern has %zu sublayers; this reader "
                "accepts 1 to %d",
                len, M5_MAX_SUBLAYERS);
  c->sublayers = (uint32_t)len;
  if (parse_pattern(c, "config.json", pattern, error, size))
    return -1;
  if (c->blocks != u32(t, "num_hidden_layers"))
    return fail(error, size,
                "config.json: text_config.hybrid_layer_pattern has %u blocks but "
                "num_hidden_layers is %u",
                c->blocks, u32(t, "num_hidden_layers"));
  if (check_blocks(c, t, "layer_types", mixer_type, error, size) ||
      check_blocks(c, t, "ffn_layer_types", ffn_type, error, size) ||
      check_blocks(c, t, "index_topk_pattern", indexer_type, error, size))
    return -1;
  for (uint32_t b = 0; b < c->blocks; ++b)
    if (c->block[b].mixer == M5_MIXER_ATTENTION) {
      c->block[b].indexer = 1;
      ++c->indexer_blocks;
    }
  return 0;
}

// GGUF indexes whole blocks. Its three per-block arrays distinguish a GDP
// layer from attention and a skipped FFN from a dense or routed one. The Nano
// converter fixes the update count and activation clamp outside the header.
static int parse_gguf(const json_t *t, m5_config *c, char *error, size_t size) {
#define FIX(key, n) U(key, n, n, "NemoChonk Nano")
  static const spec nano[] = {
      FIX("block_count", 40), U("context_length", 1, 1048576, NULL),
      FIX("embedding_length", 3072), FIX("vocab_size", 262144),
      FIX("attention.head_count", 16), FIX("attention.key_length", 256),
      FIX("attention.value_length", 256), NUM("attention.layer_norm_rms_epsilon"),
      NUM("attention.layer_norm_epsilon"), FIX("attention.indexer.head_count", 4),
      FIX("attention.indexer.key_length", 128), FIX("attention.indexer.top_k", 2048),
      FIX("ssm.conv_kernel", 4), FIX("ssm.group_count", 24), FIX("ssm.state_size", 128),
      FIX("ssm.time_step_rank", 24), FIX("ssm.inner_size", 1536),
      NUL("ssm.decay_min", "bounded decay is unsupported"),
      FIX("hyper_connection.count", 3), FIX("expert_count", 512),
      FIX("expert_used_count", 10), FIX("expert_shared_count", 1),
      NUM("expert_weights_scale"), B("expert_weights_norm", 1, NULL),
      FIX("expert_gating_func", 2), FIX("moe_latent_size", 768),
      STR("router_bias_space", "score", NULL), LIST("attention.head_count_kv"),
      LIST("feed_forward_length"), LIST("expert_feed_forward_length"), END};
#undef FIX
  if (!json_is_object(t) || check_object(t, nano, "GGUF", "nemochonk.", error, size))
    return -1;
  c->gguf = 1;
  c->dim = u32(t, "embedding_length");
  c->vocab = u32(t, "vocab_size");
  c->max_positions = u32(t, "context_length");
  c->heads = u32(t, "attention.head_count");
  c->kv_heads = 1;
  c->head_dim = u32(t, "attention.key_length");
  c->norm_eps = num(t, "attention.layer_norm_rms_epsilon");
  c->index_norm_eps = num(t, "attention.layer_norm_epsilon");
  c->index_heads = u32(t, "attention.indexer.head_count");
  c->index_head_dim = u32(t, "attention.indexer.key_length");
  c->index_topk = u32(t, "attention.indexer.top_k");
  c->fp8_indexer = 1;
  c->gdp_heads = u32(t, "ssm.group_count");
  c->gdp_qk_dim = u32(t, "ssm.state_size");
  c->gdp_v_dim = u32(t, "ssm.inner_size") / c->gdp_heads;
  c->gdp_householder = 3;
  c->gdp_conv = u32(t, "ssm.conv_kernel");
  c->residual_streams = u32(t, "hyper_connection.count");
  c->max_forget = 0.1;
  c->tanh_clamp = 16;
  c->experts = u32(t, "expert_count");
  c->experts_per_token = u32(t, "expert_used_count");
  c->shared_experts = u32(t, "expert_shared_count");
  c->expert_latent = u32(t, "moe_latent_size");
  c->routed_scale = num(t, "expert_weights_scale");
  c->expert_hidden = 4096;
  c->hidden_dim = 12288;
  if (c->routed_scale != 3.16 || c->norm_eps != 1e-5 || c->index_norm_eps != 1e-6)
    return fail(error, size, "GGUF: unsupported NemoChonk routing scale or norm epsilon");

  const json_t *kv = json_object_get(t, "attention.head_count_kv");
  const json_t *dense = json_object_get(t, "feed_forward_length");
  const json_t *moe = json_object_get(t, "expert_feed_forward_length");
  uint32_t blocks = u32(t, "block_count");
  if (json_array_size(kv) != blocks || json_array_size(dense) != blocks ||
      json_array_size(moe) != blocks)
    return fail(error, size, "GGUF: need one KV, dense and expert width per block");
  char pattern[M5_MAX_SUBLAYERS + 1] = {0};
  for (uint32_t i = 0; i < blocks; ++i) {
    const json_t *k = json_array_get(kv, i), *d = json_array_get(dense, i);
    const json_t *m = json_array_get(moe, i);
    json_int_t heads = json_integer_value(k), width = json_integer_value(d);
    json_int_t expert = json_integer_value(m);
    if (!json_is_integer(k) || !json_is_integer(d) || !json_is_integer(m) ||
        (heads && heads != 1) || (width && width != c->hidden_dim) ||
        (expert && expert != c->expert_hidden) || (expert && width))
      return fail(error, size, "GGUF: unsupported KV or FFN layout in block %u", i);
    pattern[c->sublayers++] = heads ? '*' : 'M';
    if (width || expert)
      pattern[c->sublayers++] = width ? '-' : 'E';
  }
  if (parse_pattern(c, "GGUF", pattern, error, size))
    return -1;
  for (uint32_t i = 0; i < blocks; ++i)
    if (c->block[i].mixer == M5_MIXER_ATTENTION)
      c->block[i].indexer = 1;
  c->indexer_blocks = c->attention_blocks;
  return 0;
}

int m5_config_parse(const json_t *params, m5_config *c, char *error, size_t size) {
  memset(c, 0, sizeof *c);
  if (json_object_get(params, "nemochonk_gguf"))
    return parse_gguf(json_object_get(params, "nemochonk_gguf"), c, error, size);
  if (json_is_object(json_object_get(params, "text_config")))
    return parse_mlx(params, c, error, size);
  if (!json_is_object(params))
    return fail(error, size, "params.json: not an object");
  if (json_object_get(params, "model_type"))
    return fail(error, size,
                "config.json: no text_config; Quench reads this model as an oQ4e MLX file, or as "
                "a converted checkpoint without a config.json");
  if (!qd_consolidated_model_type(params))
    return fail(error, size,
                "params.json: not a Mistral 5 hybrid checkpoint (no hybrid_layer_pattern and gdp)");
  if (check_object(params, k_params, "params.json", "", error, size))
    return -1;
  const json_t *dsa = json_object_get(params, "dsa"), *moe = json_object_get(params, "moe");
  const json_t *gdp = json_object_get(params, "gdp");
  const json_t *wide = json_object_get(json_object_get(params, "residual"), "wide_residual");
  const json_t *vision = json_object_get(params, "vision_encoder");
  const json_t *mtp = json_object_get(params, "mtp");
  c->dim = u32(params, "dim");
  c->sublayers = u32(params, "n_layers");
  c->hidden_dim = u32(params, "hidden_dim");
  c->heads = u32(params, "n_heads");
  c->kv_heads = u32(params, "n_kv_heads");
  c->head_dim = u32(params, "head_dim");
  c->vocab = u32(params, "vocab_size");
  c->max_positions = (uint64_t)json_integer_value(json_object_get(params, "max_position_embeddings"));
  c->norm_eps = num(params, "norm_eps");
  c->rope_theta = num(params, "rope_theta");
  c->unembed_fp32 = json_is_true(json_object_get(params, "unemb_logits_in_fp32"));
  c->tanh_clamp = num(params, "squared_relu_tanh_clamp_scale");
  c->gdp_heads = u32(gdp, "n_qk_heads");
  c->gdp_qk_dim = u32(gdp, "qk_head_dim");
  c->gdp_v_dim = u32(gdp, "v_head_dim");
  c->gdp_conv = u32(gdp, "conv_kernel_size");
  c->gdp_householder = u32(gdp, "num_householder");
  c->index_topk = u32(dsa, "topk");
  c->index_heads = u32(dsa, "n_heads");
  c->index_head_dim = u32(dsa, "head_dim");
  c->index_norm_eps = num(dsa, "norm_eps");
  c->fp8_indexer = json_is_true(json_object_get(dsa, "fp8_indexer"));
  c->fp8_kv_cache = json_is_true(json_object_get(dsa, "fp8_kv_cache"));
  c->experts = u32(moe, "num_experts");
  c->experts_per_token = u32(moe, "num_experts_per_tok");
  c->expert_hidden = u32(moe, "expert_hidden_dim");
  c->expert_latent = u32(moe, "expert_latent_dim");
  c->shared_experts = u32(moe, "num_shared_experts");
  c->routed_scale = num(moe, "routed_scale");
  c->residual_streams = u32(wide, "num_residuals");
  c->write_init_scale = num(wide, "write_init_scale");
  c->retention_init = num(json_object_get(wide, "retention"), "init");
  c->max_forget = num(json_object_get(wide, "retention"), "max_forget");
  c->qscale_block = u32(json_object_get(params, "quantization"), "block_size_in");

  // Relations between fields.
  if (u32(gdp, "n_v_heads") != c->gdp_heads)
    return fail(error, size,
                "params.json: gdp.n_v_heads is %u and gdp.n_qk_heads %u; GDP needs equal head "
                "counts (vLLM requires it)",
                u32(gdp, "n_v_heads"), c->gdp_heads);
  if (c->heads % c->kv_heads)
    return fail(error, size, "params.json: n_heads %u is not a multiple of n_kv_heads %u",
                c->heads, c->kv_heads);
  if (c->experts_per_token > c->experts)
    return fail(error, size, "params.json: moe.num_experts_per_tok %u exceeds num_experts %u",
                c->experts_per_token, c->experts);
  uint32_t q = c->qscale_block;
  if (c->dim % q || c->hidden_dim % q || c->expert_hidden % q || c->expert_latent % q ||
      (c->heads * c->head_dim) % q)
    return fail(error, size,
                "params.json: dim, hidden_dim, expert widths and n_heads*head_dim must be multiples "
                "of the %u-input qscale and MXFP4 blocks",
                q);
  if (c->expert_latent % 32 || c->expert_hidden % 32)
    return fail(error, size, "params.json: MXFP4 experts need widths that are multiples of 32");

  // The hybrid pattern (vLLM parse_hybrid_layer_pattern).
  const char *pattern = json_string_value(json_object_get(params, "hybrid_layer_pattern"));
  size_t len = strlen(pattern);
  if (len != c->sublayers)
    return fail(error, size,
                "params.json: hybrid_layer_pattern has %zu sublayers but n_layers is %u", len,
                c->sublayers);
  if (parse_pattern(c, "params.json", pattern, error, size))
    return -1;

  // Index sharing per sublayer: full at each attention mixer, off elsewhere.
  const json_t *sharing = json_object_get(dsa, "sharing");
  for (uint32_t i = 0; i < len; ++i) {
    char mode[16] = "full";
    uint32_t entries = 0;
    if (json_is_string(sharing) &&
        sharing_at(json_string_value(sharing), c->sublayers, i, mode, sizeof mode, &entries))
      return fail(error, size,
                  "params.json: dsa.sharing has %u entries, which do not expand to %u sublayers",
                  entries, c->sublayers);
    int attention = pattern[i] == '*';
    if (!json_is_string(sharing))
      snprintf(mode, sizeof mode, attention ? "full" : "off");
    if (attention && strcmp(mode, "full"))
      return fail(error, size,
                  "params.json: dsa.sharing is \"%s\" at attention sublayer %u; only full "
                  "attention with its own indexer is implemented (\"shared\" reuses another "
                  "layer's selection, \"off\" is dense attention)",
                  mode, i);
    if (!attention && strcmp(mode, "off"))
      return fail(error, size,
                  "params.json: dsa.sharing is \"%s\" at sublayer %u ('%c'); only attention "
                  "sublayers have an indexer",
                  mode, i, pattern[i]);
    if (attention) {
      c->block[c->block_of[i]].indexer = 1;
      ++c->indexer_blocks;
    }
  }

  if (json_is_object(vision)) {
    c->vision = 1;
    c->v_hidden = u32(vision, "hidden_size");
    c->v_layers = u32(vision, "num_hidden_layers");
    c->v_heads = u32(vision, "num_attention_heads");
    c->v_intermediate = u32(vision, "intermediate_size");
    c->v_patch = u32(vision, "patch_size");
    c->v_image = u32(vision, "image_size");
    c->v_merge = u32(vision, "spatial_merge_size");
    c->v_channels = u32(vision, "num_channels");
    c->image_token = u32(vision, "image_token_id");
    c->image_break_token = u32(vision, "image_break_token_id");
    c->image_end_token = u32(vision, "image_end_token_id");
    if (c->v_hidden % c->v_heads)
      return fail(error, size,
                  "params.json: vision_encoder.hidden_size %u is not a multiple of its %u heads",
                  c->v_hidden, c->v_heads);
  }
  if (json_is_object(mtp))
    read_mtp(mtp, c);
  return 0;
}

int m5_config_load(const char *directory, m5_config *c, char *error, size_t size) {
  char path[4096];
  struct stat st_config;
  snprintf(path, sizeof path, "%s/config.json", directory);
  if (stat(path, &st_config) && errno == ENOENT && m5_is_consolidated(directory))
    snprintf(path, sizeof path, "%s/params.json", directory);
  json_error_t je;
  json_t *params = qd_load_model_json(path, JSON_REJECT_DUPLICATES, &je);
  if (!params)
    return fail(error, size, "cannot read %s: %s", path, je.text);
  int st = m5_config_parse(params, c, error, size);
  json_decref(params);
  return st;
}

// ---- Tensor manifest -----------------------------------------------------------

const char *m5_bytes_name(int category) {
  static const char *const names[M5_BYTES_COUNT] = {
      "routed experts", "attention and GDP", "vision", "MTP",
      "embedding",      "lm_head",           "shared experts", "other"};
  return category >= 0 && category < M5_BYTES_COUNT ? names[category] : "?";
}

static int starts(const char *s, const char *prefix) {
  return !strncmp(s, prefix, strlen(prefix));
}
static int ends(const char *s, const char *suffix) {
  size_t n = strlen(s), m = strlen(suffix);
  return n >= m && !strcmp(s + n - m, suffix);
}

static int is_vision(const char *name) {
  return starts(name, "vision_encoder.") || starts(name, "patch_merger.") ||
         starts(name, "pre_mm_projector_norm.") || starts(name, "vision_language_adapter.");
}

static int category(const char *name) {
  // Names of an oQ export; the rest are Mistral's.
  if (starts(name, "language_model.mtp."))
    return M5_BYTES_MTP;
  if (starts(name, "vision_tower.") || starts(name, "multi_modal_projector."))
    return M5_BYTES_VISION;
  if (starts(name, "language_model.model.embed_tokens."))
    return M5_BYTES_EMBED;
  if (starts(name, "language_model.lm_head."))
    return M5_BYTES_HEAD;
  if (strstr(name, ".switch_mlp."))
    return M5_BYTES_EXPERTS;
  if (strstr(name, ".self_attn."))
    return M5_BYTES_MIXERS;
  if (starts(name, "mtp_"))
    return M5_BYTES_MTP;
  if (is_vision(name))
    return M5_BYTES_VISION;
  // The converted checkpoint's packed embedding and head add .scales and
  // .biases.
  if (starts(name, "tok_embeddings."))
    return M5_BYTES_EMBED;
  if (starts(name, "output."))
    return M5_BYTES_HEAD;
  if (strstr(name, ".experts."))
    return M5_BYTES_EXPERTS;
  if (strstr(name, ".shared_experts."))
    return M5_BYTES_SHARED;
  if (starts(name, "layers.") && strstr(name, ".attention."))
    return M5_BYTES_MIXERS;
  return M5_BYTES_OTHER;
}

typedef struct {
  char *key;     // canonical name ("B<block>.<rest>" for trunk sublayers)
  uint8_t dtype, rank;
  uint64_t rows, columns, bytes;
  int32_t index; // checkpoint tensor index (actual), or -1 (expected)
} entry;

typedef struct {
  entry *items;
  size_t count, capacity;
  int oom;
} entries;

static uint64_t dtype_bytes(uint8_t t) {
  return t == QD_TYPE_BF16 ? 2
         : t == QD_TYPE_F32 || t == QD_TYPE_U32 ? 4
         : t == QD_TYPE_U8 || t == QD_TYPE_E4M3 ? 1
                                                 : 0;
}
static const char *dtype_name(uint8_t t) {
  return t == QD_TYPE_BF16  ? "BF16"
         : t == QD_TYPE_F32 ? "F32"
         : t == QD_TYPE_U8  ? "U8"
         : t == QD_TYPE_I64 ? "I64"
         : t == QD_TYPE_U32 ? "U32"
         : t == QD_TYPE_E4M3 ? "F8_E4M3"
                             : "other";
}

static void push(entries *e, char *key, uint8_t dtype, uint8_t rank, uint64_t rows,
                 uint64_t columns, uint64_t bytes, int32_t index) {
  if (!key) {
    e->oom = 1;
    return;
  }
  if (e->count == e->capacity) {
    size_t cap = e->capacity ? e->capacity * 2 : 4096;
    entry *grown = realloc(e->items, cap * sizeof *grown);
    if (!grown) {
      free(key);
      e->oom = 1;
      return;
    }
    e->items = grown;
    e->capacity = cap;
  }
  e->items[e->count++] = (entry){key, dtype, rank, rows, columns, bytes, index};
}

static char *format(const char *f, ...) {
  va_list a, b;
  va_start(a, f);
  va_copy(b, a);
  int n = vsnprintf(NULL, 0, f, a);
  va_end(a);
  char *s = n >= 0 ? malloc((size_t)n + 1) : NULL;
  if (s)
    vsnprintf(s, (size_t)n + 1, f, b);
  va_end(b);
  return s;
}

// One expected tensor: rows x columns (columns 0 for a vector), or a 4-D
// convolution given by its leading dimension and remaining elements.
static void want(entries *e, uint8_t dtype, uint64_t rows, uint64_t columns, const char *f, ...) {
  va_list a, b;
  va_start(a, f);
  va_copy(b, a);
  int n = vsnprintf(NULL, 0, f, a);
  va_end(a);
  char *s = n >= 0 ? malloc((size_t)n + 1) : NULL;
  if (s)
    vsnprintf(s, (size_t)n + 1, f, b);
  va_end(b);
  uint64_t elements = rows * (columns ? columns : 1);
  push(e, s, dtype, columns ? 2 : 1, rows, columns, elements * dtype_bytes(dtype), -1);
}

// A BF16 matrix with its fp8 fake-quantisation scales ([out, in/block] F32).
static void fp8_linear(entries *e, const m5_config *c, uint64_t out, uint64_t in, const char *stem) {
  want(e, QD_TYPE_BF16, out, in, "%s.weight", stem);
  if (!c->gguf)
    want(e, QD_TYPE_F32, out, in / c->qscale_block, "%s.qscale_weight", stem);
}

static void connection(entries *e, const m5_config *c, const char *p, const char *branch) {
  uint64_t s = c->residual_streams;
  want(e, QD_TYPE_BF16, s, 0, "%s.%s_connection.reader.read_logit", p, branch);
  want(e, QD_TYPE_BF16, s, 0, "%s.%s_connection.writer.discount.retention_logit", p, branch);
  want(e, QD_TYPE_BF16, s, 0, "%s.%s_connection.writer.write_logit", p, branch);
}

static void attention(entries *e, const m5_config *c, const char *p, uint32_t topk_heads,
                      uint32_t topk_dim) {
  uint64_t d = c->dim, q = (uint64_t)c->heads * c->head_dim, kv = (uint64_t)c->kv_heads * c->head_dim;
  char stem[96];
  snprintf(stem, sizeof stem, "%s.attention.wq", p);
  fp8_linear(e, c, q, d, stem);
  snprintf(stem, sizeof stem, "%s.attention.wk", p);
  fp8_linear(e, c, kv, d, stem);
  snprintf(stem, sizeof stem, "%s.attention.wv", p);
  fp8_linear(e, c, kv, d, stem);
  snprintf(stem, sizeof stem, "%s.attention.wo", p);
  fp8_linear(e, c, d, q, stem);
  snprintf(stem, sizeof stem, "%s.attention.indexer.wq_b", p);
  fp8_linear(e, c, (uint64_t)topk_heads * topk_dim, d, stem);
  want(e, QD_TYPE_BF16, topk_dim, d, "%s.attention.indexer.wk.weight", p);
  want(e, QD_TYPE_BF16, topk_heads, d, "%s.attention.indexer.weights_proj.weight", p);
  want(e, QD_TYPE_BF16, topk_dim, 0, "%s.attention.indexer.k_norm.weight", p);
  want(e, QD_TYPE_BF16, topk_dim, 0, "%s.attention.indexer.k_norm.bias", p);
  want(e, QD_TYPE_BF16, d, 0, "%s.attention.indexer.q_input_norm.weight", p);
  want(e, QD_TYPE_BF16, d, 0, "%s.attention.indexer.q_input_norm.bias", p);
}

static void gdp(entries *e, const m5_config *c, const char *p) {
  uint64_t d = c->dim, h = c->gdp_heads, hh = c->gdp_householder;
  uint64_t qk = h * c->gdp_qk_dim, v = h * c->gdp_v_dim;
  want(e, QD_TYPE_BF16, qk, d, "%s.attention.wq.weight", p);
  want(e, QD_TYPE_BF16, hh * qk, d, "%s.attention.wk.weight", p);
  want(e, QD_TYPE_BF16, hh * v, d, "%s.attention.wv.weight", p);
  if (c->gguf) {
    want(e, QD_TYPE_BF16, qk + hh * (qk + v), c->gdp_conv, "%s.attention.conv_w", p);
  } else {
    want(e, QD_TYPE_BF16, qk, c->gdp_conv, "%s.attention.q_conv1d.weight", p);
    want(e, QD_TYPE_BF16, hh * qk, c->gdp_conv, "%s.attention.k_conv1d.weight", p);
    want(e, QD_TYPE_BF16, hh * v, c->gdp_conv, "%s.attention.v_conv1d.weight", p);
  }
  want(e, QD_TYPE_BF16, hh * h, d, "%s.attention.w_beta.weight", p);
  want(e, QD_TYPE_BF16, h, d, "%s.attention.w_decay.weight", p);
  want(e, QD_TYPE_BF16, h, 0, "%s.attention.decay.A_log", p);
  want(e, QD_TYPE_BF16, h, 0, "%s.attention.decay.dt_bias", p);
  want(e, QD_TYPE_BF16, v, d, "%s.attention.wo_gate.weight", p);
  want(e, QD_TYPE_BF16, v, 0, "%s.attention.o_norm.weight", p);
  want(e, QD_TYPE_BF16, d, v, "%s.attention.wo.weight", p);
}

static void moe(entries *e, const m5_config *c, const char *p, int reader) {
  uint64_t d = c->dim, lat = c->expert_latent, hid = c->expert_hidden;
  want(e, QD_TYPE_BF16, d, 0, "%s.ffn_norm.weight", p);
  want(e, QD_TYPE_BF16, c->experts, d, "%s.gate.weight", p);
  want(e, QD_TYPE_F32, c->experts, 0, "%s.router_biases", p);
  want(e, QD_TYPE_BF16, lat, d, "%s.routed_expert_down_proj.weight", p);
  want(e, QD_TYPE_BF16, lat, 0, "%s.routed_expert_norm.weight", p);
  want(e, QD_TYPE_BF16, d, lat, "%s.routed_expert_up_proj.weight", p);
  want(e, QD_TYPE_BF16, d, 0, "%s.shortcut_moe_pre_norm.weight", p);
  if (reader)
    want(e, QD_TYPE_BF16, c->residual_streams, 0, "%s.shortcut_moe_reader.read_logit", p);
  char stem[96];
  snprintf(stem, sizeof stem, "%s.shared_experts.w1", p);
  fp8_linear(e, c, hid * c->shared_experts, d, stem);
  snprintf(stem, sizeof stem, "%s.shared_experts.w2", p);
  fp8_linear(e, c, d, hid * c->shared_experts, stem);
  if (c->gguf) {
    // GGUF [expert, output, input]. Count elements until the type is known.
    uint64_t elements = c->experts * hid * lat;
    push(e, format("%s.experts.w1.weight", p), QD_TYPE_GGML, 3, c->experts, hid, elements, -1);
    push(e, format("%s.experts.w2.weight", p), QD_TYPE_GGML, 3, c->experts, lat, elements, -1);
    return;
  }
  // MXFP4: two values per byte, one UE8M0 scale byte per 32 inputs.
  for (uint32_t x = 0; x < c->experts; ++x) {
    want(e, QD_TYPE_U8, hid, lat / 2, "%s.experts.%u.w1.weight", p, x);
    want(e, QD_TYPE_U8, hid, lat / 32, "%s.experts.%u.w1.weight_scale", p, x);
    want(e, QD_TYPE_U8, lat, hid / 2, "%s.experts.%u.w2.weight", p, x);
    want(e, QD_TYPE_U8, lat, hid / 32, "%s.experts.%u.w2.weight_scale", p, x);
  }
}

static void expected(const m5_config *c, entries *e) {
  uint64_t d = c->dim;
  want(e, QD_TYPE_BF16, c->vocab, d, "tok_embeddings.weight");
  want(e, QD_TYPE_BF16, d, 0, "norm.weight");
  want(e, QD_TYPE_BF16, c->vocab, d, "output.weight");
  want(e, QD_TYPE_BF16, c->residual_streams, 0, "wide_residual_readout.read_logit");
  for (uint32_t b = 0; b < c->blocks; ++b) {
    const m5_block *k = &c->block[b];
    char p[32];
    snprintf(p, sizeof p, "B%u", b);
    want(e, QD_TYPE_BF16, d, 0, "%s.attention_norm.weight", p);
    connection(e, c, p, "attention");
    if (k->mixer == M5_MIXER_GDP)
      gdp(e, c, p);
    else
      attention(e, c, p, c->index_heads, c->index_head_dim);
    if (k->ffn != M5_FFN_NONE)
      connection(e, c, p, "ffn");
    if (k->ffn == M5_FFN_DENSE) {
      char stem[64];
      want(e, QD_TYPE_BF16, d, 0, "%s.ffn_norm.weight", p);
      snprintf(stem, sizeof stem, "%s.ffn.ffn.w1", p);
      fp8_linear(e, c, c->hidden_dim, d, stem);
      snprintf(stem, sizeof stem, "%s.ffn.ffn.w2", p);
      fp8_linear(e, c, d, c->hidden_dim, stem);
    } else if (k->ffn == M5_FFN_MOE) {
      moe(e, c, p, 1);
    }
  }
  for (uint32_t m = 0; m < c->mtp_layers; ++m) {
    char p[32];
    snprintf(p, sizeof p, "mtp_layers.%u", m);
    want(e, QD_TYPE_BF16, d, 0, "%s.attention_norm.weight", p);
    attention(e, c, p, c->mtp_index_heads, c->mtp_index_head_dim);
    moe(e, c, p, 0);
  }
  if (c->mtp_layers) {
    fp8_linear(e, c, d, 2 * d, "mtp_linear");
    want(e, QD_TYPE_BF16, d, 0, "mtp_norm.weight");
    want(e, QD_TYPE_BF16, d, 0, "mtp_norm_e.weight");
    want(e, QD_TYPE_BF16, d, 0, "mtp_norm_h.weight");
  }
  if (c->vision) {
    uint64_t h = c->v_hidden, i = c->v_intermediate, m = (uint64_t)c->v_merge * c->v_merge;
    // patch_conv [hidden, channels, patch, patch]: rows and the elements per row.
    want(e, QD_TYPE_BF16, h, (uint64_t)c->v_channels * c->v_patch * c->v_patch,
         "vision_encoder.patch_conv.weight");
    want(e, QD_TYPE_BF16, h, 0, "vision_encoder.ln_pre.weight");
    for (uint32_t l = 0; l < c->v_layers; ++l) {
      const char *p = "vision_encoder.transformer.layers";
      want(e, QD_TYPE_BF16, h, h, "%s.%u.attention.wq.weight", p, l);
      want(e, QD_TYPE_BF16, h, h, "%s.%u.attention.wk.weight", p, l);
      want(e, QD_TYPE_BF16, h, h, "%s.%u.attention.wv.weight", p, l);
      want(e, QD_TYPE_BF16, h, h, "%s.%u.attention.wo.weight", p, l);
      want(e, QD_TYPE_BF16, h, 0, "%s.%u.attention_norm.weight", p, l);
      want(e, QD_TYPE_BF16, i, h, "%s.%u.feed_forward.w1.weight", p, l);
      want(e, QD_TYPE_BF16, h, i, "%s.%u.feed_forward.w2.weight", p, l);
      want(e, QD_TYPE_BF16, i, h, "%s.%u.feed_forward.w3.weight", p, l);
      want(e, QD_TYPE_BF16, h, 0, "%s.%u.ffn_norm.weight", p, l);
    }
    want(e, QD_TYPE_BF16, h, h * m, "patch_merger.merging_layer.weight");
    want(e, QD_TYPE_BF16, h, 0, "pre_mm_projector_norm.weight");
    want(e, QD_TYPE_BF16, d, h, "vision_language_adapter.w_in.weight");
    want(e, QD_TYPE_BF16, d, d, "vision_language_adapter.w_out.weight");
  }
}

// A packed matrix has no separate scale tensor. The leading two dimensions
// and the byte count together check the third dimension of an expert stack.
static int gguf_matches(const entry *w, const entry *h, const qd_tensor *tensor) {
  if (h->rank != w->rank || h->rows != w->rows || h->columns != w->columns)
    return 0;
  if (w->rank == 1) {
    int wide = ends(w->key, "_logit") || strstr(w->key, ".attention.decay.") ||
               w->dtype == QD_TYPE_F32;
    return h->dtype == (wide ? QD_TYPE_F32 : QD_TYPE_BF16) &&
           h->bytes == w->rows * (wide ? 4 : 2);
  }
  if (w->rank == 2 && (!strcmp(w->key, "tok_embeddings.weight") ||
      ends(w->key, ".gate.weight") || ends(w->key, ".attention.conv_w") ||
      ends(w->key, ".attention.w_beta.weight") || ends(w->key, ".attention.w_decay.weight") ||
      strstr(w->key, ".attention.indexer.") || w->rows == 256))
    return h->dtype == QD_TYPE_BF16 && h->bytes == w->bytes &&
           (strcmp(w->key, "tok_embeddings.weight") || !tensor->stored);
  uint64_t block, bytes;
  uint64_t values = w->rank == 3 ? w->bytes : w->rows * w->columns;
  return tensor->in_place && qd_affine_packed(h->dtype).bits &&
         !qg_type_geometry(h->dtype - QD_TYPE_GGML, &block, &bytes) &&
         values % block == 0 && h->bytes == values / block * bytes;
}

// The canonical key of a checkpoint name: layers.<sublayer>.<rest> becomes
// B<block>.<rest>, since a block's FFN may sit under either of its sublayers.
static char *canonical(const m5_config *c, const char *name, char *error, size_t size) {
  if (!starts(name, "layers."))
    return strdup(name);
  char *end;
  unsigned long sub = strtoul(name + 7, &end, 10);
  if (end == name + 7 || *end != '.' || sub >= c->sublayers) {
    fail(error, size, "%s: sublayer index outside the %u-sublayer pattern", name, c->sublayers);
    return NULL;
  }
  return format("B%u%s", c->gguf ? (unsigned)sub : (unsigned)c->block_of[sub], end);
}

static int by_key(const void *a, const void *b) {
  const entry *x = a, *y = b;
  int k = strcmp(x->key, y->key);
  return k ? k : (x->index > y->index) - (x->index < y->index);
}

static void free_entries(entries *e) {
  for (size_t i = 0; i < e->count; ++i)
    free(e->items[i].key);
  free(e->items);
}

// Compares the expected list with the checkpoint's tensors by canonical key
// (consumes want_list). An expected vector with rows 0 takes any length.
// Tensors skip names are counted but not compared (NULL: none).
static int compare(const m5_config *c, entries *want_list_in, const qd_checkpoint *checkpoint,
                   int (*skip)(const char *), m5_manifest *out, char *error, size_t size) {
  memset(out, 0, sizeof *out);
  entries want_list = *want_list_in, have = {0};
  uint32_t n = qd_checkpoint_count(checkpoint);
  int st = 0;
  for (uint32_t i = 0; i < n && !st; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(checkpoint, i);
    out->bytes[category(t->name)] += t->bytes;
    out->total += t->bytes;
    if (skip && skip(t->name))
      continue;
    char *key = canonical(c, t->name, error, size);
    if (!key) {
      st = -1;
      break;
    }
    push(&have, key, t->dtype, (uint8_t)t->rank, t->rows, t->columns, t->bytes, (int32_t)i);
  }
  out->tensors = n;
  if (!st && (want_list.oom || have.oom))
    st = fail(error, size, "out of memory listing tensors");
  if (!st) {
    qsort(want_list.items, want_list.count, sizeof *want_list.items, by_key);
    qsort(have.items, have.count, sizeof *have.items, by_key);
    size_t i = 0, j = 0, problems = 0;
    char first[512] = "";
#define PROBLEM(...)                                                                               \
  do {                                                                                             \
    if (!problems++)                                                                               \
      snprintf(first, sizeof first, __VA_ARGS__);                                                  \
  } while (0)
    while (i < want_list.count || j < have.count) {
      int k = i == want_list.count ? 1
              : j == have.count    ? -1
                                   : strcmp(want_list.items[i].key, have.items[j].key);
      if (k < 0) {
        PROBLEM("missing tensor %s", want_list.items[i].key);
        ++i;
        continue;
      }
      const char *name = qd_checkpoint_tensor(checkpoint, (uint32_t)have.items[j].index)->name;
      if (k > 0) {
        PROBLEM("unexpected tensor %s", name);
        ++j;
        continue;
      }
      const entry *w = &want_list.items[i], *h = &have.items[j];
      if (j + 1 < have.count && !strcmp(have.items[j + 1].key, h->key))
        PROBLEM("%s and %s are the same tensor of one block", name,
                qd_checkpoint_tensor(checkpoint, (uint32_t)have.items[j + 1].index)->name);
      else if (c->gguf) {
        if (!gguf_matches(w, h, qd_checkpoint_tensor(checkpoint, (uint32_t)h->index)))
          PROBLEM("%s: unexpected GGUF type or shape (rank %u, %llu x %llu)", name,
                  h->rank, (unsigned long long)h->rows, (unsigned long long)h->columns);
      } else if (w->dtype != h->dtype)
        PROBLEM("%s is %s; expected %s", name, dtype_name(h->dtype), dtype_name(w->dtype));
      else if (w->rank == 1 && !w->rows && h->rank == 1)
        ; // any length (checked elsewhere)
      else if (w->rows != h->rows || w->bytes != h->bytes ||
               (w->rank == 2 && h->rank == 2 && w->columns != h->columns) ||
               (w->rank == 1 && h->rank != 1))
        PROBLEM("%s has shape %llu x %llu (%llu bytes); expected %llu x %llu (%llu bytes)", name,
                (unsigned long long)h->rows, (unsigned long long)h->columns,
                (unsigned long long)h->bytes, (unsigned long long)w->rows,
                (unsigned long long)w->columns, (unsigned long long)w->bytes);
      while (j + 1 < have.count && !strcmp(have.items[j + 1].key, h->key))
        ++j;
      ++i, ++j;
    }
#undef PROBLEM
    if (problems)
      st = problems == 1 ? fail(error, size, "%s", first)
                         : fail(error, size, "%s (and %zu more tensor problems)", first,
                                problems - 1);
  }
  free_entries(&want_list);
  free_entries(&have);
  return st;
}

int m5_check_tensors(const m5_config *c, const qd_checkpoint *checkpoint, m5_manifest *out,
                     char *error, size_t size) {
  entries want_list = {0};
  expected(c, &want_list);
  return compare(c, &want_list, checkpoint, NULL, out, error, size);
}

// ---- Requantised variants ------------------------------------------------------

static uint64_t bits_bytes(uint64_t params, double bits) {
  double b = (double)params * bits / 8.0;
  return (uint64_t)(b + 0.999999);
}

int m5_requant_plan(const m5_config *c, const qd_checkpoint *checkpoint, const m5_requant *r,
                    m5_requant_bytes *out, char *error, size_t size) {
  (void)c;
  memset(out, 0, sizeof *out);
  if (r->expert_bits < 0 || r->expert_bits > 16 || r->rest_bits < 0 || r->rest_bits > 16)
    return fail(error, size, "bits per weight must be 0 (as stored) to 16");
  uint32_t n = qd_checkpoint_count(checkpoint);
  for (uint32_t i = 0; i < n; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(checkpoint, i);
    int vision = is_vision(t->name), mtp = starts(t->name, "mtp_");
    if ((vision && !r->vision) || (mtp && !r->mtp))
      continue;
    uint64_t bytes;
    if (strstr(t->name, ".experts.")) {
      if (!r->expert_bits)
        bytes = t->bytes;
      else if (ends(t->name, ".weight_scale"))
        bytes = 0; // the new format's scales are in its effective bits
      else
        bytes = bits_bytes(t->rows * t->columns * 2, r->expert_bits);
      out->experts += bytes;
    } else if (ends(t->name, ".qscale_weight")) {
      bytes = r->rest_bits ? 0 : t->bytes;
      out->rest += bytes;
    } else if (r->rest_bits && t->dtype == QD_TYPE_BF16 && t->rank == 2 && t->rows >= 256 &&
               t->columns >= 256 && !ends(t->name, ".gate.weight")) {
      // The converter writes the head at q8g64 (8.5 bits with its scales and
      // biases): the linear kernels take 4 or 8 bits, not the study's 6.
      bytes = bits_bytes(t->rows * t->columns, !strcmp(t->name, "output.weight") ? 8.5 : r->rest_bits);
      out->rest += bytes;
    } else {
      bytes = t->bytes;
      if (r->rest_bits)
        out->kept += bytes;
      else
        out->rest += bytes;
    }
    if (vision)
      out->vision += bytes;
    if (mtp)
      out->mtp += bytes;
    out->total += bytes;
  }
  return 0;
}

// ---- State ----------------------------------------------------------------------

void m5_state(const m5_config *c, int bf16_kv, m5_state_sizes *s) {
  memset(s, 0, sizeof *s);
  // K and V per KV head: BF16, or vLLM's FP8 row (sparse_mqa_fp8_cache.py:
  // K and V e4m3, each with one fp32 scale per 128 values; 528 bytes at 256).
  uint64_t hd = c->head_dim;
  uint64_t row = bf16_kv ? 2 * hd * 2 : 2 * hd + 2 * ((hd + 127) / 128) * 4;
  uint64_t per_layer = row * c->kv_heads;
  s->kv_per_position = per_layer * c->attention_blocks;
  // Indexer keys: fp8 with one fp32 scale (indexer.py), or BF16.
  uint64_t index = c->fp8_indexer ? c->index_head_dim + 4 : 2ull * c->index_head_dim;
  s->index_per_position = index * c->indexer_blocks;
  // GDP: the fp32 state [value heads, value dim, key dim] (gdp.py ssm_state)
  // and conv tails of q, k and v (kernel - 1 positions, BF16).
  uint64_t h = c->gdp_heads, hh = c->gdp_householder;
  uint64_t channels = h * c->gdp_qk_dim + hh * h * c->gdp_qk_dim + hh * h * c->gdp_v_dim;
  uint64_t layer = h * c->gdp_v_dim * c->gdp_qk_dim * 4 + (uint64_t)(c->gdp_conv - 1) * channels * 2;
  s->gdp_state = layer * c->gdp_blocks;
  if (c->mtp_layers) {
    s->mtp_kv_per_position = per_layer * c->mtp_layers;
    s->mtp_index_per_position =
        (c->mtp_fp8_indexer ? c->mtp_index_head_dim + 4 : 2ull * c->mtp_index_head_dim) *
        c->mtp_layers;
  }
}

int m5_expected_tensors(const m5_config *c, m5_tensor_fn fn, void *context) {
  entries e = {0};
  expected(c, &e);
  int st = e.oom ? -1 : 0;
  for (size_t i = 0; i < e.count && !st; ++i) {
    const entry *w = &e.items[i];
    if (w->key[0] != 'B') {
      fn(context, w->key, w->dtype, w->rows, w->columns);
      continue;
    }
    char *rest;
    unsigned long b = strtoul(w->key + 1, &rest, 10);
    const m5_block *k = &c->block[b];
    int dense = k->ffn == M5_FFN_DENSE &&
                (starts(rest, ".ffn_norm.") || starts(rest, ".ffn.") ||
                 starts(rest, ".ffn_connection."));
    char *name = format("layers.%u%s", dense ? k->ffn_sublayer : k->mixer_sublayer, rest);
    if (!name) {
      st = -1;
      break;
    }
    fn(context, name, w->dtype, w->rows, w->columns);
    free(name);
  }
  free_entries(&e);
  return st;
}

// ---- Converted checkpoints -----------------------------------------------------

int m5_is_converted(const char *directory) {
  char path[4096];
  struct stat st;
  snprintf(path, sizeof path, "%s/quench_nemochonk.json", directory);
  return !stat(path, &st) && S_ISREG(st.st_mode);
}

int m5_is_packed(const char *directory) {
  char path[4096];
  struct stat st;
  snprintf(path, sizeof path, "%s/config.json", directory);
  return m5_is_converted(directory) || (!stat(path, &st) && S_ISREG(st.st_mode)) ||
         (!m5_is_consolidated(directory) && qd_gguf_known(directory));
}

static int by_quant(const void *a, const void *b) {
  return strcmp(((const m5_quant *)a)->name, ((const m5_quant *)b)->name);
}

void m5_converted_free(m5_converted *v) {
  for (uint32_t i = 0; i < v->quant_count; ++i)
    free(v->quant[i].name);
  free(v->quant);
  memset(v, 0, sizeof *v);
}

const m5_quant *m5_converted_matrix(const m5_converted *v, const char *name) {
  m5_quant key = {.name = (char *)name};
  return v->quant_count ? bsearch(&key, v->quant, v->quant_count, sizeof key, by_quant) : NULL;
}

uint64_t m5_expert_words(const m5_config *c, uint32_t bits) {
  return 2ull * c->expert_hidden * c->expert_latent * bits / 32;
}

uint64_t m5_expert_values(const m5_config *c) {
  return 2ull * 2 * c->expert_hidden * c->expert_latent / M5_EXPERT_GROUP;
}

// An unsigned field of a JSON object path ("a.b"), or -1 when absent.
static int64_t juint(const json_t *o, const char *path) {
  char key[64];
  snprintf(key, sizeof key, "%s", path);
  char *at = key, *dot;
  while (o && (dot = strchr(at, '.'))) {
    *dot = 0;
    o = json_object_get(o, at);
    at = dot + 1;
  }
  const json_t *v = o ? json_object_get(o, at) : NULL;
  return json_is_integer(v) && json_integer_value(v) >= 0 ? (int64_t)json_integer_value(v) : -1;
}

static int mlx_load(const char *directory, const m5_config *c, const qd_checkpoint *checkpoint,
                    m5_converted *out, char *error, size_t size);
static int check_mlx(const m5_config *c, const m5_converted *v, const qd_checkpoint *checkpoint,
                     m5_manifest *out, char *error, size_t size);

int m5_converted_load(const char *directory, const m5_config *c, const qd_checkpoint *checkpoint,
                      m5_converted *out, char *error, size_t size) {
  memset(out, 0, sizeof *out);
  if (c->gguf)
    return 0; // each GGUF tensor carries its own format
  if (!m5_is_converted(directory))
    return mlx_load(directory, c, checkpoint, out, error, size);
  char path[4096];
  snprintf(path, sizeof path, "%s/quench_nemochonk.json", directory);
  json_error_t je;
  json_t *m = json_load_file(path, 0, &je);
  if (!json_is_object(m)) {
    json_decref(m);
    return fail(error, size, "quench_nemochonk.json: %s", je.text);
  }
  int st = 0;
  const char *format = json_string_value(json_object_get(m, "format"));
  const char *layout = json_string_value(json_object_get(m, "expert_layout"));
  const json_t *vision = json_object_get(json_object_get(m, "vision"), "included");
  const json_t *mtp = json_object_get(json_object_get(m, "mtp"), "included");
  const json_t *dims = json_object_get(m, "dims");
  if (!format || strcmp(format, M5_CONVERTED_FORMAT))
    st = fail(error, size, "quench_nemochonk.json: format is %s; this build reads %s",
              format ? format : "missing", M5_CONVERTED_FORMAT);
  else if (!layout || strcmp(layout, M5_EXPERT_LAYOUT))
    st = fail(error, size, "quench_nemochonk.json: expert_layout is %s; the MoE kernels read %s",
              layout ? layout : "missing", M5_EXPERT_LAYOUT);
  else if (!json_is_false(vision))
    st = fail(error, size, "quench_nemochonk.json: a converted vision encoder is not supported");
  else if (!json_is_boolean(mtp))
    st = fail(error, size, "quench_nemochonk.json: mtp.included is missing");
  else if (!json_is_object(dims))
    st = fail(error, size, "quench_nemochonk.json: dims is missing");
  out->mtp = json_is_true(mtp);
  if (!st && out->mtp && !c->mtp_layers)
    st = fail(error, size, "quench_nemochonk.json: an MTP head that params.json does not have");
  // The dimensions the converter recorded must be params.json's.
  struct {
    const char *path;
    uint64_t want;
  } checks[] = {
      {"dim", c->dim},
      {"vocab", c->vocab},
      {"residual.streams", c->residual_streams},
      {"residual.dense_hidden", c->hidden_dim},
      {"gdp.heads", c->gdp_heads},
      {"gdp.key_dim", c->gdp_qk_dim},
      {"gdp.value_dim", c->gdp_v_dim},
      {"gdp.householder", c->gdp_householder},
      {"gdp.conv", c->gdp_conv},
      {"attn.heads", c->heads},
      {"attn.head_dim", c->head_dim},
      {"attn.kv_heads", c->kv_heads},
      {"attn.index_heads", c->index_heads},
      {"attn.index_dim", c->index_head_dim},
      {"attn.topk", c->index_topk},
      {"moe.experts", c->experts},
      {"moe.topk", c->experts_per_token},
      {"moe.latent", c->expert_latent},
      {"moe.hidden", c->expert_hidden},
      {"moe.group", M5_EXPERT_GROUP},
  };
  for (size_t i = 0; !st && i < sizeof checks / sizeof *checks; ++i) {
    int64_t v = juint(dims, checks[i].path);
    if (v != (int64_t)checks[i].want)
      st = fail(error, size, "quench_nemochonk.json: dims.%s is %lld; params.json gives %llu",
                checks[i].path, (long long)v, (unsigned long long)checks[i].want);
  }
  const json_t *blocks = json_object_get(m, "blocks");
  if (!st && (!json_is_array(blocks) || json_array_size(blocks) != c->blocks))
    st = fail(error, size, "quench_nemochonk.json: blocks do not list the %u blocks", c->blocks);
  for (uint32_t b = 0; !st && b < c->blocks; ++b) {
    const json_t *o = json_array_get(blocks, b);
    const m5_block *k = &c->block[b];
    const char *mixer = json_string_value(json_object_get(o, "mixer"));
    const char *ffn = json_string_value(json_object_get(o, "ffn"));
    const char *want_ffn = k->ffn == M5_FFN_DENSE ? "dense" : k->ffn == M5_FFN_MOE ? "moe" : NULL;
    int ok = mixer && !strcmp(mixer, k->mixer == M5_MIXER_GDP ? "gdp" : "attn") &&
             juint(o, "mix_layer") == k->mixer_sublayer &&
             // ffn_layer is where the FFN's weights sit: a dense FFN's own
             // sublayer, an MoE block's mixer sublayer.
             (want_ffn ? ffn && !strcmp(ffn, want_ffn) &&
                             juint(o, "ffn_layer") == (k->ffn == M5_FFN_MOE ? k->mixer_sublayer
                                                                            : k->ffn_sublayer)
                       : json_is_null(json_object_get(o, "ffn")));
    if (!ok)
      st = fail(error, size, "quench_nemochonk.json: block %u differs from params.json's pattern", b);
  }
  const json_t *quant = json_object_get(m, "quant");
  if (!st && !json_is_object(quant))
    st = fail(error, size, "quench_nemochonk.json: quant is missing");
  if (!st) {
    out->quant = calloc(json_object_size(quant) + 1, sizeof *out->quant);
    if (!out->quant)
      st = fail(error, size, "out of memory");
  }
  const char *name;
  const json_t *q;
  if (!st)
    json_object_foreach((json_t *)quant, name, q) {
      int64_t bits = juint(q, "bits"), group = juint(q, "group");
      const json_t *shape = json_object_get(q, "shape");
      if (!json_is_array(shape) || json_array_size(shape) != 2) {
        st = fail(error, size, "quench_nemochonk.json: quant %s has no 2-D shape", name);
        break;
      }
      if ((bits != 4 && bits != 8) || group != 64) {
        st = fail(error, size,
                  "quench_nemochonk.json: %s is %lld-bit with groups of %lld; the linear "
                  "kernels take 4 or 8 bits with groups of 64",
                  name, (long long)bits, (long long)group);
        break;
      }
      m5_quant *e = &out->quant[out->quant_count];
      e->name = strdup(name);
      e->bits = (uint32_t)bits;
      e->group = (uint32_t)group;
      e->rows = (uint64_t)json_integer_value(json_array_get(shape, 0));
      e->columns = (uint64_t)json_integer_value(json_array_get(shape, 1));
      if (!e->name) {
        st = fail(error, size, "out of memory");
        break;
      }
      ++out->quant_count;
    }
  if (!st)
    qsort(out->quant, out->quant_count, sizeof *out->quant, by_quant);
  json_decref(m);
  if (st)
    m5_converted_free(out);
  return st;
}

// The checkpoint name of an expected key (see m5_expected_tensors).
static char *checkpoint_name(const m5_config *c, const char *key) {
  if (key[0] != 'B')
    return strdup(key);
  char *rest;
  unsigned long b = strtoul(key + 1, &rest, 10);
  const m5_block *k = &c->block[b];
  int dense = k->ffn == M5_FFN_DENSE &&
              (starts(rest, ".ffn_norm.") || starts(rest, ".ffn.") ||
               starts(rest, ".ffn_connection."));
  return format("layers.%u%s", dense ? k->ffn_sublayer : k->mixer_sublayer, rest);
}

// The converted checkpoint's tensors, from the consolidated list. Sets
// *problem (with a message) for a matrix the quant map does not hold.
static void expected_converted(const m5_config *c, const m5_converted *v, entries *out,
                               char *problem, size_t size) {
  entries src = {0};
  expected(c, &src);
  out->oom = src.oom;
  uint32_t matched = 0;
  for (size_t i = 0; i < src.count && !out->oom; ++i) {
    const entry *w = &src.items[i];
    const char *key = w->key;
    if (is_vision(key) || ends(key, ".qscale_weight") || (starts(key, "mtp_") && !v->mtp))
      continue;
    const char *ex = strstr(key, ".experts.");
    if (ex) {
      // One set per layer, written when its first expert tensor comes by.
      if (!ends(key, ".experts.0.w1.weight"))
        continue;
      size_t n = (size_t)(ex - key) + 1;
      char prefix[96];
      snprintf(prefix, sizeof prefix, "%.*s", (int)n, key);
      want(out, QD_TYPE_U32, c->experts, M5_EXPERT_RECORD, "%sexperts.table", prefix);
      push(out, format("%sexperts.codes", prefix), QD_TYPE_U32, 1, 0, 0, 0, -1);
      want(out, QD_TYPE_BF16, (uint64_t)c->experts * m5_expert_values(c), 0, "%sexperts.scales",
           prefix);
      continue;
    }
    if (ends(key, ".attention.k_conv1d.weight") || ends(key, ".attention.v_conv1d.weight"))
      continue;
    if (ends(key, ".attention.q_conv1d.weight")) {
      uint64_t h = c->gdp_heads, hh = c->gdp_householder;
      uint64_t rows = h * c->gdp_qk_dim * (1 + hh) + hh * h * c->gdp_v_dim;
      size_t n = strlen(key) - strlen("q_conv1d.weight");
      want(out, QD_TYPE_BF16, rows, c->gdp_conv, "%.*sconv_w", (int)n, key);
      continue;
    }
    if (w->dtype == QD_TYPE_BF16 && w->rank == 2) {
      if (!ends(key, ".weight")) {
        if (!problem[0])
          snprintf(problem, size, "no converted form for %s", key);
        continue;
      }
      char *name = checkpoint_name(c, key);
      if (!name) {
        out->oom = 1;
        break;
      }
      size_t n = strlen(name);
      if (n > 7 && !strcmp(name + n - 7, ".weight"))
        name[n - 7] = 0;
      const m5_quant *q = m5_converted_matrix(v, name);
      if (!q && !problem[0])
        snprintf(problem, size, "quench_nemochonk.json: no quant entry for %s", name);
      free(name);
      if (!q)
        continue;
      ++matched;
      if ((q->rows != w->rows || q->columns != w->columns) && !problem[0])
        snprintf(problem, size, "quench_nemochonk.json: quant %s has shape %llu x %llu; expected "
                                "%llu x %llu",
                 q->name, (unsigned long long)q->rows, (unsigned long long)q->columns,
                 (unsigned long long)w->rows, (unsigned long long)w->columns);
      size_t stem = strlen(key) - 7;
      want(out, QD_TYPE_U32, w->rows, w->columns * q->bits / 32, "%.*s.weight", (int)stem, key);
      want(out, QD_TYPE_BF16, w->rows, w->columns / q->group, "%.*s.scales", (int)stem, key);
      want(out, QD_TYPE_BF16, w->rows, w->columns / q->group, "%.*s.biases", (int)stem, key);
      continue;
    }
    uint8_t dtype = w->dtype;
    if (ends(key, "_logit") || ends(key, ".attention.decay.A_log") ||
        ends(key, ".attention.decay.dt_bias"))
      dtype = QD_TYPE_F32;
    want(out, dtype, w->rows, w->columns, "%s", key);
  }
  if (!problem[0] && matched != v->quant_count)
    snprintf(problem, size, "quench_nemochonk.json: %u quant entries name no matrix of this "
                            "configuration",
             v->quant_count - matched);
  free_entries(&src);
}

// Reads one tensor's bytes.
static int read_tensor(const qd_checkpoint *checkpoint, const qd_tensor *t, void *data) {
  int fd = openat(qd_checkpoint_directory(checkpoint), qd_checkpoint_shard(checkpoint, t->shard),
                  O_RDONLY);
  if (fd < 0)
    return -1;
  int st = qd_weight_read_one(fd, data, t->offset, t->bytes);
  close(fd);
  return st;
}

static const qd_tensor *find_tensor(const qd_checkpoint *checkpoint, const char *name) {
  uint32_t n = qd_checkpoint_count(checkpoint);
  for (uint32_t i = 0; i < n; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(checkpoint, i);
    if (!strcmp(t->name, name))
      return t;
  }
  return NULL;
}

// Each layer's table against the records its widths give, and the lengths of
// its code and scale buffers.
static int check_tables(const m5_config *c, const qd_checkpoint *checkpoint, char *error,
                        size_t size) {
  uint32_t n = qd_checkpoint_count(checkpoint);
  uint32_t *table = malloc((size_t)c->experts * M5_EXPERT_RECORD * sizeof *table);
  if (!table)
    return fail(error, size, "out of memory");
  int st = 0;
  for (uint32_t i = 0; i < n && !st; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(checkpoint, i);
    if (!ends(t->name, ".experts.table"))
      continue;
    if (read_tensor(checkpoint, t, table)) {
      st = fail(error, size, "%s: cannot read", t->name);
      break;
    }
    uint64_t words = 0, values = 0;
    for (uint32_t e = 0; e < c->experts && !st; ++e) {
      const uint32_t *r = table + (size_t)e * M5_EXPERT_RECORD;
      uint32_t bits = r[0];
      uint64_t half = m5_expert_words(c, bits) / 2, sv = m5_expert_values(c) / 2;
      if (bits < 2 || bits > 4)
        st = fail(error, size, "%s: expert %u is %u-bit; the kernels take 2, 3 or 4", t->name, e,
                  bits);
      else if (r[1] != words || r[2] != values || r[3] != words + half || r[4] != values + sv)
        st = fail(error, size, "%s: expert %u's record is not the packed layout's", t->name, e);
      words += 2 * half;
      values += 2 * sv;
      if (words > UINT32_MAX)
        st = fail(error, size, "%s: code offsets pass 32 bits", t->name);
    }
    if (st)
      break;
    char name[256];
    size_t stem = strlen(t->name) - strlen("table");
    snprintf(name, sizeof name, "%.*scodes", (int)stem, t->name);
    const qd_tensor *codes = find_tensor(checkpoint, name);
    snprintf(name, sizeof name, "%.*sscales", (int)stem, t->name);
    const qd_tensor *scales = find_tensor(checkpoint, name);
    if (!codes || codes->bytes != words * 4)
      st = fail(error, size, "%.*scodes: expected %llu words from the table", (int)stem, t->name,
                (unsigned long long)words);
    else if (!scales || scales->bytes != values * 2)
      st = fail(error, size, "%.*sscales: expected %llu values from the table", (int)stem,
                t->name, (unsigned long long)values);
  }
  free(table);
  return st;
}

int m5_check_converted(const m5_config *c, const m5_converted *v,
                       const qd_checkpoint *checkpoint, m5_manifest *out, char *error,
                       size_t size) {
  if (c->gguf) {
    entries tensors = {0};
    expected(c, &tensors);
    return compare(c, &tensors, checkpoint, NULL, out, error, size);
  }
  if (v->mlx)
    return check_mlx(c, v, checkpoint, out, error, size);
  entries want_list = {0};
  char problem[512] = "";
  expected_converted(c, v, &want_list, problem, sizeof problem);
  if (problem[0]) {
    memset(out, 0, sizeof *out);
    free_entries(&want_list);
    return fail(error, size, "%s", problem);
  }
  if (compare(c, &want_list, checkpoint, NULL, out, error, size))
    return -1;
  return check_tables(c, checkpoint, error, size);
}

// ---- oQ exports ------------------------------------------------------------------
//
// The same model as MLX files hold it (docs/nemochonk.md, "MLX files"). The
// engine asks for the converted checkpoint's names; this table says where an
// export keeps each one.

enum { FUSE_NONE, FUSE_WQ, FUSE_WK, FUSE_WV, FUSE_GATE, FUSE_DECAY, FUSE_BETA };

static const struct {
  const char *name, *mlx; // under layers.<sublayer> and language_model.model.layers.<block>
  int8_t mixer;           // M5_MIXER_*, or -1 for both
  uint8_t fuse;           // its rows of a matrix several share
} k_mlx_names[] = {
    {"attention_norm", "input_layernorm", -1, 0},
    {"attention_connection.reader", "attention_wide_residual", -1, 0},
    {"attention_connection.writer.discount", "attention_wide_residual", -1, 0},
    {"attention_connection.writer", "attention_wide_residual", -1, 0},
    {"ffn_norm", "post_attention_layernorm", -1, 0},
    {"ffn_connection.reader", "ffn_wide_residual", -1, 0},
    {"ffn_connection.writer.discount", "ffn_wide_residual", -1, 0},
    {"ffn_connection.writer", "ffn_wide_residual", -1, 0},
    {"attention.wq", "self_attn.wqkv_gate", M5_MIXER_GDP, FUSE_WQ},
    {"attention.wk", "self_attn.wqkv_gate", M5_MIXER_GDP, FUSE_WK},
    {"attention.wv", "self_attn.wqkv_gate", M5_MIXER_GDP, FUSE_WV},
    {"attention.wo_gate", "self_attn.wqkv_gate", M5_MIXER_GDP, FUSE_GATE},
    {"attention.w_decay", "self_attn.w_decay_beta", M5_MIXER_GDP, FUSE_DECAY},
    {"attention.w_beta", "self_attn.w_decay_beta", M5_MIXER_GDP, FUSE_BETA},
    {"attention.conv_w", "self_attn.conv1d.weight", M5_MIXER_GDP, 0},
    {"attention.decay", "self_attn", M5_MIXER_GDP, 0},
    {"attention.o_norm", "self_attn.o_norm", M5_MIXER_GDP, 0},
    {"attention.wq", "self_attn.qkv_proj", M5_MIXER_ATTENTION, FUSE_WQ},
    {"attention.wk", "self_attn.qkv_proj", M5_MIXER_ATTENTION, FUSE_WK},
    {"attention.wv", "self_attn.qkv_proj", M5_MIXER_ATTENTION, FUSE_WV},
    {"attention.indexer", "self_attn.indexer", M5_MIXER_ATTENTION, 0},
    {"attention.wo", "self_attn.o_proj", -1, 0},
    {"ffn.ffn", "mlp", -1, 0},
    {"gate", "mlp.gate", -1, 0},
    {"router_biases", "mlp.router_biases", -1, 0},
    {"routed_expert_down_proj", "mlp.routed_expert_down_proj", -1, 0},
    {"routed_expert_up_proj", "mlp.routed_expert_up_proj", -1, 0},
    {"routed_expert_norm", "mlp.routed_expert_norm", -1, 0},
    {"shortcut_moe_pre_norm", "mlp.shortcut_norm", -1, 0},
    {"shortcut_moe_reader", "mlp.shortcut_wide_residual", -1, 0},
    {"shared_experts", "mlp.shared_experts", -1, 0},
    {"experts", "mlp.switch_mlp", -1, 0},
};

static const struct {
  const char *name, *mlx;
} k_mlx_top[] = {
    {"tok_embeddings", "language_model.model.embed_tokens"},
    {"norm", "language_model.model.norm"},
    {"output", "language_model.lm_head"},
    {"wide_residual_readout", "language_model.model.wide_residual_readout"},
    {"mtp_linear", "language_model.mtp.eagle_linear"},
    {"mtp_norm", "language_model.mtp.norm"},
    {"mtp_norm_e", "language_model.mtp.norm_e"},
    {"mtp_norm_h", "language_model.mtp.norm_h"},
};

// What follows module in name ("" or ".rest"), or NULL.
static const char *after(const char *name, const char *module) {
  size_t n = strlen(module);
  return !strncmp(name, module, n) && (!name[n] || name[n] == '.') ? name + n : NULL;
}

int m5_mlx_name(const m5_config *c, const char *name, m5_place *out) {
  *out = (m5_place){0};
  const char *rest;
  int mtp = starts(name, "mtp_");
  if (mtp && !c->mtp_layers)
    return -1;
  if (starts(name, "mtp_layers."))
    name += strlen("mtp_");
  else if (!starts(name, "layers.")) {
    for (size_t i = 0; i < sizeof k_mlx_top / sizeof *k_mlx_top; ++i)
      if ((rest = after(name, k_mlx_top[i].name))) {
        int n = snprintf(out->name, sizeof out->name, "%s%s", k_mlx_top[i].mlx, rest);
        return n > 0 && (size_t)n < sizeof out->name ? 0 : -1;
      }
    return -1;
  }
  char *end;
  unsigned long sub = strtoul(name + 7, &end, 10);
  if (end == name + 7 || *end != '.' || sub >= (mtp ? c->mtp_layers : c->sublayers))
    return -1;
  int block = mtp ? (int)sub : c->block_of[sub];
  int mixer = mtp ? M5_MIXER_ATTENTION : c->block[block].mixer;
  for (size_t i = 0; i < sizeof k_mlx_names / sizeof *k_mlx_names; ++i) {
    if ((k_mlx_names[i].mixer >= 0 && k_mlx_names[i].mixer != mixer) ||
        !(rest = after(end + 1, k_mlx_names[i].name)))
      continue;
    // Row counts of the fused matrices' parts, in their order.
    int gdp = mixer == M5_MIXER_GDP;
    uint32_t h = c->gdp_heads, hh = c->gdp_householder;
    uint32_t q = gdp ? h * c->gdp_qk_dim : c->heads * c->head_dim;
    uint32_t k = gdp ? hh * q : c->kv_heads * c->head_dim;
    uint32_t v = gdp ? hh * h * c->gdp_v_dim : k;
    uint32_t gate = gdp ? h * c->gdp_v_dim : 0;
    switch (k_mlx_names[i].fuse) {
    case FUSE_WQ: out->rows = q + k + v + gate; break;
    case FUSE_WK: out->rows = q + k + v + gate, out->row = q; break;
    case FUSE_WV: out->rows = q + k + v + gate, out->row = q + k; break;
    case FUSE_GATE: out->rows = q + k + v + gate, out->row = q + k + v; break;
    case FUSE_DECAY: out->rows = h + hh * h; break;
    case FUSE_BETA: out->rows = h + hh * h, out->row = h; break;
    default: break;
    }
    int n = snprintf(out->name, sizeof out->name, "language_model.%s.layers.%d.%s%s",
                     mtp ? "mtp" : "model", block, k_mlx_names[i].mlx, rest);
    return n > 0 && (size_t)n < sizeof out->name ? 0 : -1;
  }
  return -1;
}

// The parts of an export the text engine does not load.
static int mlx_vision(const char *name) {
  return starts(name, "vision_tower.") || starts(name, "multi_modal_projector.");
}
static int mlx_unread(const char *name) {
  return starts(name, "language_model.mtp.") || mlx_vision(name);
}

// One matrix that holds input projections, not convolutions.
static int is_matrix(const entry *w) {
  return w->dtype == QD_TYPE_BF16 && w->rank == 2 && !is_vision(w->key) &&
         !strstr(w->key, "_conv1d.");
}

// Matrices whose kernels read codes only; the rest also take BF16.
static int needs_codes(const char *stem) {
  return !strcmp(stem, "tok_embeddings") || !strcmp(stem, "output") || strstr(stem, ".ffn.ffn.") ||
         strstr(stem, ".shared_experts.") || strstr(stem, ".routed_expert_");
}

static int by_name(const void *a, const void *b) {
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}

// The routed experts' format: one MXFP4 tensor per matrix and layer.
static int check_mxfp4(const json_t *quantization, const char *module, char *error, size_t size) {
  const json_t *e = json_object_get(quantization, module);
  if (!e || json_is_true(e))
    e = quantization;
  const char *mode = json_string_value(json_object_get(e, "mode"));
  if (!mode)
    mode = json_is_object(e) ? "affine" : "none";
  int64_t bits = juint(e, "bits"), group = juint(e, "group_size");
  // MLX's own defaults for the mode.
  bits = bits < 0 ? 4 : bits;
  group = group < 0 ? (!strcmp(mode, "affine") ? 64 : 32) : group;
  if (strcmp(mode, "mxfp4") || bits != 4 || group != 32)
    return fail(error, size,
                "config.json: %s is %lld-bit %s in groups of %lld; NemoChonk's routed experts are "
                "read as 4-bit mxfp4 in groups of 32",
                module, (long long)bits, mode, (long long)group);
  return 0;
}

// Adds the format of w, a matrix or a layer's first expert, to out->quant.
// names: the file's n tensors, sorted.
static int mlx_format(const m5_config *c, const json_t *quantization, const char **names,
                      uint32_t n, const entry *w, m5_converted *out, char *error, size_t size) {
  char *stem = checkpoint_name(c, w->key);
  if (!stem)
    return fail(error, size, "out of memory");
  m5_place at;
  int st;
  if (!is_matrix(w)) {
    strcpy(strstr(stem, ".experts.") + strlen(".experts."), "w1");
    st = m5_mlx_name(c, stem, &at) || check_mxfp4(quantization, at.name, error, size);
    stem[strlen(stem) - 1] = '2';
    st = st || m5_mlx_name(c, stem, &at) || check_mxfp4(quantization, at.name, error, size);
    free(stem);
    return st ? -1 : 0;
  }
  stem[strlen(stem) - strlen(".weight")] = 0;
  if (m5_mlx_name(c, stem, &at)) {
    st = fail(error, size, "no MLX name for %s", stem);
    free(stem);
    return st;
  }
  // A module with its own entry has that format. One without takes the
  // defaults if the file holds its scales, else it is BF16.
  const json_t *own = json_object_get(quantization, at.name);
  char scales[sizeof at.name + 8];
  snprintf(scales, sizeof scales, "%s.scales", at.name);
  const char *key = scales;
  int coded = own ? !json_is_false(own)
                  : bsearch(&key, names, n, sizeof *names, by_name) != NULL;
  qd_affine f = {0};
  st = 0;
  if (coded)
    st = qd_affine_parse(quantization, at.name, NULL, &f, error, size);
  if (!st && coded && (f.lut || f.group != 64u || (f.bits != 4 && f.bits != 8)))
    st = fail(error, size,
              "%s has %u-bit codes in groups of %u; NemoChonk's kernels read MLX affine 4 or "
              "8-bit codes in groups of 64",
              at.name, f.bits, f.group);
  if (!st && !coded && needs_codes(stem))
    st = fail(error, size,
              "%s is not quantized; NemoChonk reads it as MLX affine 4 or 8-bit codes in groups "
              "of 64",
              at.name);
  if (!st && coded && w->columns % f.group)
    st = fail(error, size, "%s has %llu inputs, which do not fill groups of %u", at.name,
              (unsigned long long)w->columns, f.group);
  if (st) {
    free(stem);
    return -1;
  }
  out->quant[out->quant_count++] = (m5_quant){
      .name = stem, .bits = f.bits, .group = f.group, .rows = w->rows, .columns = w->columns};
  return 0;
}

static int mlx_load(const char *directory, const m5_config *c, const qd_checkpoint *checkpoint,
                    m5_converted *out, char *error, size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *config = json_load_file(path, 0, &je);
  const json_t *quantization = json_object_get(config, "quantization");
  if (!json_is_object(quantization)) {
    json_decref(config);
    return fail(error, size, "%s: no quantization object", path);
  }
  out->mlx = 1;
  uint32_t n = qd_checkpoint_count(checkpoint);
  const char **names = malloc((n + 1) * sizeof *names);
  entries src = {0};
  expected(c, &src);
  out->quant = calloc(src.count + 1, sizeof *out->quant);
  int st = names && out->quant && !src.oom ? 0 : fail(error, size, "out of memory");
  if (!st) {
    for (uint32_t i = 0; i < n; ++i)
      names[i] = qd_checkpoint_tensor(checkpoint, i)->name;
    qsort(names, n, sizeof *names, by_name);
  }
  for (uint32_t i = 0; i < n && !st && c->mtp_layers; ++i)
    out->mtp |= starts(names[i], "language_model.mtp.");
  for (size_t i = 0; i < src.count && !st; ++i) {
    const entry *w = &src.items[i];
    int mtp = starts(w->key, "mtp_");
    if ((!is_matrix(w) && !ends(w->key, ".experts.0.w1.weight")) || (mtp && !out->mtp))
      continue;
    st = mlx_format(c, quantization, names, n, w, out, error, size);
    if (st && mtp) { // the model runs without its head; only --mtp needs the reason
      snprintf(out->mtp_problem, sizeof out->mtp_problem, "%s", error);
      out->mtp = st = 0;
    }
  }
  while (!st && !out->mtp && out->quant_count &&
         starts(out->quant[out->quant_count - 1].name, "mtp_"))
    free(out->quant[--out->quant_count].name);
  if (!st)
    qsort(out->quant, out->quant_count, sizeof *out->quant, by_quant);
  free_entries(&src);
  free(names);
  json_decref(config);
  if (st)
    m5_converted_free(out);
  return st ? -1 : 0;
}

// A tensor of three dimensions: compare() sees its first and its bytes.
static int check_second(const qd_checkpoint *checkpoint, const char *name, uint64_t second,
                        char *error, size_t size) {
  const qd_tensor *t = find_tensor(checkpoint, name);
  if (t && t->rank == 3 && t->columns == second)
    return 0;
  return fail(error, size, "%s has rank %u and second dimension %llu; expected 3 and %llu", name,
              t ? t->rank : 0, t ? (unsigned long long)t->columns : 0, (unsigned long long)second);
}

static int check_mlx(const m5_config *c, const m5_converted *v, const qd_checkpoint *checkpoint,
                     m5_manifest *out, char *error, size_t size) {
  entries src = {0}, list = {0};
  expected(c, &src);
  int st = 0;
  for (size_t i = 0; i < src.count && !src.oom && !list.oom && !st; ++i) {
    const entry *w = &src.items[i];
    int conv = ends(w->key, ".attention.q_conv1d.weight");
    int experts = ends(w->key, ".experts.0.w1.weight");
    if (is_vision(w->key) || (starts(w->key, "mtp_") && !v->mtp) ||
        ends(w->key, ".qscale_weight") || (strstr(w->key, ".experts.") && !experts) ||
        (strstr(w->key, "_conv1d.") && !conv))
      continue;
    char *name = checkpoint_name(c, w->key);
    if (!name) {
      list.oom = 1;
      break;
    }
    if (conv)
      strcpy(name + strlen(name) - strlen("q_conv1d.weight"), "conv_w");
    if (experts)
      strstr(name, ".experts.")[strlen(".experts")] = 0;
    int matrix = is_matrix(w);
    if (matrix)
      name[strlen(name) - strlen(".weight")] = 0;
    m5_place at;
    if (m5_mlx_name(c, name, &at)) {
      st = fail(error, size, "no MLX name for %s", name);
    } else if (conv) {
      uint64_t h = c->gdp_heads, hh = c->gdp_householder;
      want(&list, QD_TYPE_BF16, h * c->gdp_qk_dim * (1 + hh) + hh * h * c->gdp_v_dim, c->gdp_conv,
           "%s", at.name);
    } else if (experts) {
      uint64_t E = c->experts, H = c->expert_hidden, L = c->expert_latent;
      want(&list, QD_TYPE_U32, E, H * (L / 8), "%s.w1.weight", at.name);
      want(&list, QD_TYPE_U8, E, H * (L / 32), "%s.w1.scales", at.name);
      want(&list, QD_TYPE_U32, E, L * (H / 8), "%s.w2.weight", at.name);
      want(&list, QD_TYPE_U8, E, L * (H / 32), "%s.w2.scales", at.name);
    } else if (matrix) {
      // A fused matrix is listed once, by its first part.
      const m5_quant *q = m5_converted_matrix(v, name);
      uint64_t rows = at.rows ? at.rows : w->rows;
      if (!q) {
        st = fail(error, size, "no format for %s", at.name);
      } else if (!at.row && q->bits) {
        want(&list, QD_TYPE_U32, rows, w->columns * q->bits / 32, "%s.weight", at.name);
        want(&list, QD_TYPE_BF16, rows, w->columns / q->group, "%s.scales", at.name);
        want(&list, QD_TYPE_BF16, rows, w->columns / q->group, "%s.biases", at.name);
      } else if (!at.row) {
        want(&list, QD_TYPE_BF16, rows, w->columns, "%s.weight", at.name);
      }
    } else {
      int wide = ends(name, "_logit") || strstr(name, ".attention.decay.");
      want(&list, wide ? QD_TYPE_F32 : w->dtype, w->rows, w->columns, "%s", at.name);
    }
    free(name);
  }
  list.oom |= src.oom;
  free_entries(&src);
  if (st) {
    memset(out, 0, sizeof *out);
    free_entries(&list);
    return st;
  }
  if (compare(c, &list, checkpoint, v->mtp ? mlx_vision : mlx_unread, out, error, size))
    return -1;
  for (uint32_t b = 0; b < c->blocks + (v->mtp ? c->mtp_layers : 0) && !st; ++b) {
    char name[128];
    int mtp = b >= c->blocks;
#define SECOND(suffix, n)                                                                          \
  (snprintf(name, sizeof name, "language_model.%s.layers.%u." suffix, mtp ? "mtp" : "model",       \
            mtp ? b - c->blocks : b),                                                              \
   check_second(checkpoint, name, n, error, size))
    if (!mtp && c->block[b].mixer == M5_MIXER_GDP)
      st = SECOND("self_attn.conv1d.weight", c->gdp_conv);
    if (!st && (mtp || c->block[b].ffn == M5_FFN_MOE))
      st = SECOND("mlp.switch_mlp.w1.weight", c->expert_hidden) ||
           SECOND("mlp.switch_mlp.w1.scales", c->expert_hidden) ||
           SECOND("mlp.switch_mlp.w2.weight", c->expert_latent) ||
           SECOND("mlp.switch_mlp.w2.scales", c->expert_latent);
#undef SECOND
  }
  return st ? -1 : 0;
}
