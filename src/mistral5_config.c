// Mistral 5 consolidated checkpoints: params.json, tensor manifest, byte
// accounting and state sizes. See mistral5_config.h and docs/nemochonk.md.
#include "mistral5_config.h"

#include "checkpoint.h"
#include "model_family.h"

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

typedef enum { S_UINT, S_NUM, S_BOOL, S_STR, S_NULL, S_OBJ, S_OBJ_NULL, S_STR_NULL, S_ANY_UINT } kind;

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

static void show(const json_t *v, char *out, size_t size) {
  char *text = json_dumps(v, JSON_ENCODE_ANY | JSON_COMPACT);
  snprintf(out, size, "%s", text ? text : "?");
  if (text && strlen(text) >= size && size > 4)
    memcpy(out + size - 4, "...", 4);
  free(text);
}

static int refuse(char *error, size_t size, const char *path, const json_t *v, const char *how,
                  const char *why) {
  char value[96];
  show(v, value, sizeof value);
  return fail(error, size, "params.json: %s is %s; %s", path, value,
              why ? why : how);
}

static int check_object(const json_t *obj, const spec *s, const char *prefix, char *error,
                        size_t size) {
  char path[160];
  const char *key;
  json_t *value;
  json_object_foreach((json_t *)obj, key, value) {
    const spec *f = s;
    while (f->key && strcmp(f->key, key))
      ++f;
    if (!f->key) {
      snprintf(path, sizeof path, "%s%s", prefix, key);
      return refuse(error, size, path, value,
                    "not a field this reader knows; a newer checkpoint format needs a reader update",
                    NULL);
    }
  }
  for (const spec *f = s; f->key; ++f) {
    snprintf(path, sizeof path, "%s%s", prefix, f->key);
    const json_t *v = json_object_get(obj, f->key);
    if (!v) {
      if (f->required)
        return fail(error, size, "params.json: missing %s", path);
      continue;
    }
    switch (f->kind) {
    case S_UINT: {
      if (!json_is_integer(v) || json_integer_value(v) < 0)
        return refuse(error, size, path, v, "expected a nonnegative integer", NULL);
      uint64_t x = (uint64_t)json_integer_value(v);
      if (x < f->lo || x > f->hi) {
        char how[96];
        if (f->lo == f->hi)
          snprintf(how, sizeof how, "this reader implements %llu", (unsigned long long)f->lo);
        else
          snprintf(how, sizeof how, "this reader accepts %llu to %llu", (unsigned long long)f->lo,
                   (unsigned long long)f->hi);
        return refuse(error, size, path, v, how, f->why);
      }
      break;
    }
    case S_ANY_UINT:
      if (!json_is_integer(v) || json_integer_value(v) < 0)
        return refuse(error, size, path, v, "expected a nonnegative integer", NULL);
      break;
    case S_NUM:
      if (!json_is_number(v))
        return refuse(error, size, path, v, "expected a number", NULL);
      break;
    case S_BOOL:
      if (!json_is_boolean(v))
        return refuse(error, size, path, v, "expected true or false", NULL);
      if (f->want_bool >= 0 && json_is_true(v) != f->want_bool)
        return refuse(error, size, path, v,
                      f->want_bool ? "this reader implements true" : "this reader implements false",
                      f->why);
      break;
    case S_STR:
      if (!json_is_string(v))
        return refuse(error, size, path, v, "expected a string", NULL);
      if (f->want && strcmp(json_string_value(v), f->want)) {
        char how[96];
        snprintf(how, sizeof how, "this reader implements \"%s\"", f->want);
        if (f->why) {
          char both[512];
          snprintf(both, sizeof both, "%s (this reader implements \"%s\")", f->why, f->want);
          return refuse(error, size, path, v, NULL, both);
        }
        return refuse(error, size, path, v, how, NULL);
      }
      break;
    case S_STR_NULL:
      if (!json_is_string(v) && !json_is_null(v))
        return refuse(error, size, path, v, "expected a string or null", NULL);
      break;
    case S_NULL:
      if (!json_is_null(v))
        return refuse(error, size, path, v, "this reader implements null", f->why);
      break;
    case S_OBJ:
    case S_OBJ_NULL:
      if (f->kind == S_OBJ_NULL && json_is_null(v))
        break;
      if (!json_is_object(v))
        return refuse(error, size, path, v, "expected an object", NULL);
      {
        char sub[160];
        snprintf(sub, sizeof sub, "%s.", path);
        if (check_object(v, f->sub, sub, error, size))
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

int m5_config_parse(const json_t *params, m5_config *c, char *error, size_t size) {
  memset(c, 0, sizeof *c);
  if (!json_is_object(params))
    return fail(error, size, "params.json: not an object");
  if (!qd_consolidated_model_type(params))
    return fail(error, size,
                "params.json: not a Mistral 5 hybrid checkpoint (no hybrid_layer_pattern and gdp)");
  if (check_object(params, k_params, "", error, size))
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
  memcpy(c->pattern, pattern, len + 1);
  int32_t block = -1;
  for (uint32_t i = 0; i < len; ++i) {
    char ch = pattern[i];
    if (ch == 'M' || ch == '*') {
      if (++block >= M5_MAX_BLOCKS)
        return fail(error, size, "params.json: more than %d blocks", M5_MAX_BLOCKS);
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
                  "params.json: hybrid_layer_pattern has '%c' at %u; blocks are a mixer (M or *) "
                  "and at most one feed-forward (- or E)",
                  ch, i);
    }
    c->block_of[i] = (int16_t)block;
  }
  c->blocks = (uint32_t)(block + 1);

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
  if (json_is_object(mtp)) {
    const json_t *mdsa = json_object_get(mtp, "dsa");
    c->mtp_layers = u32(mtp, "n_layers");
    c->mtp_depth = u32(mtp, "depth");
    c->mtp_index_topk = u32(mdsa, "topk");
    c->mtp_index_heads = u32(mdsa, "n_heads");
    c->mtp_index_head_dim = u32(mdsa, "head_dim");
    c->mtp_fp8_indexer = json_is_true(json_object_get(mdsa, "fp8_indexer"));
  }
  return 0;
}

int m5_config_load(const char *directory, m5_config *c, char *error, size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/params.json", directory);
  json_error_t je;
  json_t *params = json_load_file(path, JSON_REJECT_DUPLICATES, &je);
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
  want(e, QD_TYPE_BF16, qk, c->gdp_conv, "%s.attention.q_conv1d.weight", p);
  want(e, QD_TYPE_BF16, hh * qk, c->gdp_conv, "%s.attention.k_conv1d.weight", p);
  want(e, QD_TYPE_BF16, hh * v, c->gdp_conv, "%s.attention.v_conv1d.weight", p);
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
  return format("B%d%s", c->block_of[sub], end);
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
static int compare(const m5_config *c, entries *want_list_in, const qd_checkpoint *checkpoint,
                   m5_manifest *out, char *error, size_t size) {
  memset(out, 0, sizeof *out);
  entries want_list = *want_list_in, have = {0};
  uint32_t n = qd_checkpoint_count(checkpoint);
  int st = 0;
  for (uint32_t i = 0; i < n && !st; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(checkpoint, i);
    char *key = canonical(c, t->name, error, size);
    if (!key) {
      st = -1;
      break;
    }
    push(&have, key, t->dtype, (uint8_t)t->rank, t->rows, t->columns, t->bytes, (int32_t)i);
    out->bytes[category(t->name)] += t->bytes;
    out->total += t->bytes;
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
      else if (w->dtype != h->dtype)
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
  return compare(c, &want_list, checkpoint, out, error, size);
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

int m5_converted_load(const char *directory, const m5_config *c, m5_converted *out,
                      char *error, size_t size) {
  memset(out, 0, sizeof *out);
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
  uint64_t done = 0;
  while (done < t->bytes) {
    ssize_t n = pread(fd, (uint8_t *)data + done, t->bytes - done, (off_t)(t->offset + done));
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      break;
    done += (uint64_t)n;
  }
  close(fd);
  return done == t->bytes ? 0 : -1;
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
  entries want_list = {0};
  char problem[512] = "";
  expected_converted(c, v, &want_list, problem, sizeof problem);
  if (problem[0]) {
    memset(out, 0, sizeof *out);
    free_entries(&want_list);
    return fail(error, size, "%s", problem);
  }
  if (compare(c, &want_list, checkpoint, out, error, size))
    return -1;
  return check_tables(c, checkpoint, error, size);
}
