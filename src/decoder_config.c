// Configuration of the shared decoder. See decoder_config.h.
#include "decoder_config.h"
#include "expert_layer.h"
#include "exl3.h"
#include "gguf_model.h"

#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

typedef struct {
  char *error;
  size_t size;
  bool bad; // the first problem is in error
} reader;

// A missing or null setting takes the fallback; without one (0) it is needed.
static uint32_t get_uint(reader *r, const json_t *o, const char *key, uint32_t fallback) {
  const json_t *v = json_object_get(o, key);
  if ((!v || json_is_null(v)) && fallback)
    return fallback;
  if (json_is_integer(v) && json_integer_value(v) > 0 && json_integer_value(v) <= INT32_MAX)
    return (uint32_t)json_integer_value(v);
  if (!r->bad)
    fail(r->error, r->size, "config.json: %s must be a positive integer", key);
  r->bad = true;
  return 1;
}

static float get_float(reader *r, const json_t *o, const char *key, double fallback) {
  const json_t *v = json_object_get(o, key);
  double d = v && !json_is_null(v) ? json_is_number(v) ? json_number_value(v) : 0.0 : fallback;
  if (d > 0.0 && (float)d > 0.0f && isfinite((float)d))
    return (float)d;
  if (!r->bad)
    fail(r->error, r->size, "config.json: %s must be a positive number", key);
  r->bad = true;
  return 1.0f;
}

static double yarn_scale(double factor, double by) {
  return factor <= 1.0 ? 1.0 : 0.1 * by * log(factor) + 1.0;
}

// Older files have rope_theta and rope_scaling, newer ones rope_parameters.
static int get_rope(reader *r, const json_t *root, qd_rope *rope) {
  const json_t *p = json_object_get(root, "rope_parameters");
  if (!json_is_object(p))
    p = json_object_get(root, "rope_scaling");
  const json_t *theta = json_object_get(p, "rope_theta") ? p : root;
  rope->theta = get_float(r, theta, "rope_theta", 0.0);
  rope->factor = rope->attention_factor = 1.0f;
  if (!p || json_is_null(p))
    return r->bad ? -1 : 0;
  const char *type = json_string_value(json_object_get(p, "rope_type"));
  type = type ? type : json_string_value(json_object_get(p, "type"));
  if (json_object_get(p, "partial_rotary_factor") &&
      get_float(r, p, "partial_rotary_factor", 1.0) != 1.0f)
    return fail(r->error, r->size, "config.json: partial_rotary_factor is not supported");
  if (type && !strcmp(type, "default"))
    return r->bad ? -1 : 0;
  if (type && !strcmp(type, "llama3")) {
    rope->type = QD_ROPE_LLAMA3;
    rope->low_freq = get_float(r, p, "low_freq_factor", 0.0);
    rope->high_freq = get_float(r, p, "high_freq_factor", 0.0);
    if (!r->bad && rope->high_freq <= rope->low_freq)
      return fail(r->error, r->size,
                  "config.json: high_freq_factor must be larger than low_freq_factor");
  } else if (type && !strcmp(type, "yarn")) {
    rope->type = QD_ROPE_YARN;
    rope->beta_fast = get_float(r, p, "beta_fast", 32.0);
    rope->beta_slow = get_float(r, p, "beta_slow", 1.0);
    rope->fractional = json_is_false(json_object_get(p, "truncate"));
    if (rope->fractional && strcmp(json_string_value(json_object_get(root, "model_type")), "gpt_oss"))
      return fail(r->error, r->size, "config.json: truncate false is not supported");
  } else {
    return fail(r->error, r->size, "config.json: rope_type '%s' is not supported",
                type ? type : "");
  }
  rope->factor = get_float(r, p, "factor", 0.0);
  rope->original_positions = get_uint(r, p, "original_max_position_embeddings", 0);
  if (rope->type == QD_ROPE_YARN) {
    double by = json_number_value(json_object_get(p, "mscale"));
    double all = json_number_value(json_object_get(p, "mscale_all_dim"));
    double scale = yarn_scale(rope->factor, 1.0);
    if (by != 0.0 && all != 0.0)
      scale = yarn_scale(rope->factor, by) / yarn_scale(rope->factor, all);
    rope->attention_factor = get_float(r, p, "attention_factor", scale);
    if (all > 0.0)
      rope->mscale_all_dim = (float)all;
    if (json_object_get(p, "attn_factor"))
      rope->attn_factor = get_float(r, p, "attn_factor", 0.0);
    const json_t *l4 = json_object_get(p, "llama_4_scaling_beta");
    if (l4 && !json_is_null(l4))
      rope->llama4_beta = get_float(r, p, "llama_4_scaling_beta", 0.0);
  }
  return r->bad ? -1 : 0;
}

// What each model_type implies. Drafts for DFlash and DSpark declare their
// target's type, so the architecture has to match as well.
static const struct {
  const char *model_type, *architecture;
  bool qk_norm, latent, softmax;
} k_models[] = {
    {"qwen3", "Qwen3ForCausalLM", true, false, false},
    {"qwen3_moe", "Qwen3MoeForCausalLM", true, false, true},
    {"custom_recurrent_marin_akv254_reusekv", "CustomRecurrentMarinAKV254ReuseKVForCausalLM",
     true, false, false},
    {"llama", "LlamaForCausalLM", false, false, false},
    {"gpt_oss", "GptOssForCausalLM", false, false, false},
    {"glm4_moe_lite", "Glm4MoeLiteForCausalLM", false, true, false},
    {"mistral4", "Mistral4ForCausalLM", false, true, true},
};

static bool is_number(const json_t *root, const char *key, double want) {
  const json_t *v = json_object_get(root, key);
  return !v || json_is_null(v) || json_number_value(v) == want;
}

static int get_experts(reader *r, const json_t *root, qd_decoder_config *c, const char *count) {
  c->experts = get_uint(r, root, count, 0);
  c->top_k = get_uint(r, root, "num_experts_per_tok", 0);
  c->expert_inter = get_uint(r, root, "moe_intermediate_size", 0);
  if (r->bad)
    return -1;
  if (c->experts > QD_EXPERTS_MAX || c->experts % 16 || c->top_k > QD_EXPERTS_TOP_MAX ||
      c->top_k > c->experts || c->expert_inter > 16384 || c->expert_inter % 64 ||
      (uint64_t)c->experts * c->expert_inter * c->hidden > UINT32_MAX)
    return fail(r->error, r->size, "config.json: unsupported dimensions (%u of %u experts x %u)",
                c->top_k, c->experts, c->expert_inter);
  return 0;
}

// Qwen3-MoE has no shared expert. Every layer uses normalized top-k routing.
static int get_softmax(reader *r, const json_t *root, qd_decoder_config *c) {
  const json_t *dense = json_object_get(root, "mlp_only_layers");
  if (dense && !json_is_null(dense) && (!json_is_array(dense) || json_array_size(dense)))
    return fail(r->error, r->size, "config.json: mlp_only_layers must be empty");
  if (!is_number(root, "decoder_sparse_step", 1))
    return fail(r->error, r->size, "config.json: decoder_sparse_step must be 1");
  if (!json_is_true(json_object_get(root, "norm_topk_prob")))
    return fail(r->error, r->size, "config.json: norm_topk_prob must be true");
  const json_t *score = json_object_get(root, "scoring_func");
  if (score && (!json_is_string(score) || strcmp(json_string_value(score), "softmax")))
    return fail(r->error, r->size, "config.json: scoring_func must be softmax");
  if (!is_number(root, "expert_gating_func", 1))
    return fail(r->error, r->size, "config.json: expert_gating_func must be 1 (softmax)");
  const json_t *shared = json_object_get(root, "n_shared_experts");
  if (shared && !json_is_null(shared) && (!json_is_integer(shared) || json_integer_value(shared)))
    return fail(r->error, r->size, "config.json: n_shared_experts must be 0");
  if (!is_number(root, "routed_scaling_factor", 1))
    return fail(r->error, r->size, "config.json: routed_scaling_factor must be 1");
  c->softmax = true;
  c->expert_scale = 1.0f;
  return get_experts(r, root, c, "num_experts");
}

// Latent attention and MoE: GLM-4.7-Flash (512/192/256, sigmoid + bias, embed_q/unembed_out)
// and Mistral Small 4 (256/64/128, softmax, YaRN + Llama 4 scaling, kv_b_proj).
static int get_latent(reader *r, const json_t *root, qd_decoder_config *c, bool softmax) {
  uint32_t want_latent = softmax ? 256u : QD_LATENT;
  uint32_t want_plain = softmax ? 64u : QD_LATENT_PLAIN;
  uint32_t want_value = softmax ? 128u : QD_LATENT_VALUE;
  const struct {
    const char *key;
    double only;
  } fixed[] = {
      {"kv_lora_rank", want_latent},   {"qk_rope_head_dim", QD_LATENT_ROTARY},
      {"qk_nope_head_dim", want_plain}, {"v_head_dim", want_value},
      {"n_group", 1}, {"topk_group", 1}, {"moe_layer_freq", 1}, {"partial_rotary_factor", 1},
  };
  for (size_t i = 0; i < sizeof fixed / sizeof *fixed; ++i)
    if (!is_number(root, fixed[i].key, fixed[i].only))
      return fail(r->error, r->size, "config.json: %s must be %g", fixed[i].key, fixed[i].only);
  if (!softmax) {
    static const char *const names[][2] = {{"topk_method", "noaux_tc"},
                                           {"scoring_func", "sigmoid"}};
    for (size_t i = 0; i < sizeof names / sizeof *names; ++i) {
      const char *given = json_string_value(json_object_get(root, names[i][0]));
      if (given && strcmp(given, names[i][1]))
        return fail(r->error, r->size, "config.json: %s '%s' is not supported", names[i][0], given);
    }
  } else {
    const char *score = json_string_value(json_object_get(root, "scoring_func"));
    if (score && strcmp(score, "softmax"))
      return fail(r->error, r->size, "config.json: scoring_func '%s' is not supported", score);
  }
  static const char *const on[] = {"norm_topk_prob", "rope_interleave"};
  for (size_t i = 0; i < sizeof on / sizeof *on; ++i)
    if (json_is_false(json_object_get(root, on[i])))
      return fail(r->error, r->size, "config.json: %s false is not supported", on[i]);
  c->latent = true;
  c->softmax = softmax;
  c->latent_dim = want_latent;
  c->latent_plain = want_plain;
  c->latent_value = want_value;
  c->kv_b_proj = softmax;
  c->kv_heads = 1;
  c->head_dim = want_plain + QD_LATENT_ROTARY;
  c->q_rank = get_uint(r, root, "q_lora_rank", 0);
  if (get_experts(r, root, c, "n_routed_experts"))
    return -1;
  uint32_t shared = get_uint(r, root, "n_shared_experts", 0);
  // Any count of leading dense layers, 0 included.
  const json_t *dense = json_object_get(root, "first_k_dense_replace");
  json_int_t first = json_is_integer(dense) ? json_integer_value(dense) : -1;
  if (!r->bad && (first < 0 || first > c->layers))
    return fail(r->error, r->size,
                "config.json: first_k_dense_replace must be between 0 and %u", c->layers);
  c->expert_scale = get_float(r, root, "routed_scaling_factor", 1.0);
  if (r->bad)
    return -1;
  c->dense_layers = (uint32_t)first;
  if (c->q_rank > 8192 || c->q_rank % 64 || shared > 8 || c->heads % QD_LATENT_HEADS)
    return fail(r->error, r->size,
                "config.json: unsupported dimensions (%u heads, query rank %u, %u of %u experts x "
                "%u, %u shared)",
                c->heads, c->q_rank, c->top_k, c->experts, c->expert_inter, shared);
  c->shared_inter = shared * c->expert_inter;
  if (!softmax && c->rope.type != QD_ROPE_DEFAULT)
    return fail(r->error, r->size, "config.json: latent attention takes no rope scaling");
  if (softmax && c->rope.type != QD_ROPE_DEFAULT && c->rope.type != QD_ROPE_YARN)
    return fail(r->error, r->size, "config.json: Mistral 4 supports default or YaRN RoPE only");
  return 0;
}

// The MLX export uses MXFP4 for experts and affine overrides for the
// remaining matrices. A four-bit affine tensor has a different scale format.
static int get_gpt_oss(reader *r, const json_t *root, qd_decoder_config *c) {
  const json_t *q = json_object_get(root, "quantization");
  if (!q)
    q = json_object_get(root, "quantization_config");
  const char *mode = json_string_value(json_object_get(q, "mode"));
  if (!mode || strcmp(mode, "mxfp4") || json_integer_value(json_object_get(q, "bits")) != 4 ||
      json_integer_value(json_object_get(q, "group_size")) != 32 || c->exl3)
    return fail(r->error, r->size, "GPT-OSS requires MLX MXFP4 experts in groups of 32");
  c->experts = get_uint(r, root, "num_local_experts", 0);
  c->top_k = get_uint(r, root, "num_experts_per_tok", 0);
  c->sliding_window = get_uint(r, root, "sliding_window", 0);
  if (r->bad)
    return -1;
  c->mxfp4 = true;
  c->expert_inter = c->inter;
  c->expert_scale = 1.0f;
  c->softmax = true;
  if (c->hidden != 2880 || c->inter != 2880 || c->heads != 64 || c->kv_heads != 8 ||
      c->head_dim != 64 || (c->experts != 32 && c->experts != 128) || c->top_k != 4 ||
      c->sliding_window != 128 || !is_number(root, "experts_per_token", 4) ||
      !is_number(root, "swiglu_limit", 7) ||
      !json_is_true(json_object_get(root, "attention_bias")) || c->tied ||
      c->rope.type != QD_ROPE_YARN || !c->rope.fractional)
    return fail(r->error, r->size, "expected GPT-OSS 20B or 120B dimensions, attention biases, "
                "128-token sliding attention, fractional YaRN and SwiGLU limit 7");
  const json_t *types = json_object_get(root, "layer_types");
  if (types) {
    if (!json_is_array(types) || json_array_size(types) != c->layers)
      return fail(r->error, r->size, "GPT-OSS needs one layer type per layer");
    for (uint32_t i = 0; i < c->layers; ++i) {
      const char *t = json_string_value(json_array_get(types, i));
      if (!t || strcmp(t, i % 2 ? "full_attention" : "sliding_attention"))
        return fail(r->error, r->size, "GPT-OSS expects alternating sliding and full attention");
    }
  }
  return 0;
}

static int parse(const json_t *root, qd_decoder_config *c, char *error, size_t size) {
  const char *type = json_string_value(json_object_get(root, "model_type"));
  const char *architecture =
      json_string_value(json_array_get(json_object_get(root, "architectures"), 0));
  const json_t *cfg = root;
  // Mistral Small 4 multimodal wrapper (mistral3 + text_config.model_type == mistral4).
  if (type && !strcmp(type, "mistral3") && architecture &&
      !strcmp(architecture, "Mistral3ForConditionalGeneration")) {
    const json_t *tc = json_object_get(root, "text_config");
    const char *tmt = json_is_object(tc) ? json_string_value(json_object_get(tc, "model_type"))
                                         : NULL;
    if (tmt && !strcmp(tmt, "mistral4")) {
      cfg = tc;
      type = "mistral4";
      architecture = "Mistral4ForCausalLM";
      c->prefixed = true;
    }
  }
  size_t n = sizeof k_models / sizeof *k_models, i = 0;
  while (i < n && (!type || strcmp(type, k_models[i].model_type)))
    ++i;
  if (i == n)
    return fail(error, size, "config.json: model_type '%s' is not supported", type ? type : "");
  if (!architecture || strcmp(architecture, k_models[i].architecture))
    return fail(error, size, "config.json: architecture '%s' is not a %s chat model%s",
                architecture ? architecture : "", type,
                architecture && strstr(architecture, "Draft") ? ", but a draft for one" : "");
  bool gpt_oss = !strcmp(type, "gpt_oss");
  static const char *const off[] = {"attention_bias", "mlp_bias", "use_sliding_window"};
  for (size_t k = gpt_oss ? 1 : 0; k < sizeof off / sizeof *off; ++k)
    if (json_is_true(json_object_get(cfg, off[k])))
      return fail(error, size, "config.json: %s is not supported", off[k]);
  const char *act = json_string_value(json_object_get(cfg, "hidden_act"));
  if (act && strcmp(act, "silu"))
    return fail(error, size, "config.json: hidden_act '%s' is not supported", act);

  reader r = {error, size, false};
  const json_t *quant = json_object_get(root, "quantization_config");
  const char *method = json_string_value(json_object_get(quant, "quant_method"));
  c->exl3 = method && !strcmp(method, "exl3");
  if (c->exl3 && k_models[i].latent)
    return fail(error, size, "EXL3 does not support latent attention");
  c->qk_norm = k_models[i].qk_norm;
  c->tied = json_is_true(json_object_get(cfg, "tie_word_embeddings"));
  c->hidden = get_uint(&r, cfg, "hidden_size", 0);
  c->inter = get_uint(&r, cfg, "intermediate_size", 0);
  c->vocab = get_uint(&r, cfg, "vocab_size", 0);
  c->layers = get_uint(&r, cfg, "num_hidden_layers", 0);
  c->heads = get_uint(&r, cfg, "num_attention_heads", 0);
  c->kv_heads = get_uint(&r, cfg, "num_key_value_heads", c->heads);
  c->head_dim = get_uint(&r, cfg, "head_dim", c->hidden / c->heads);
  c->max_positions = get_uint(&r, cfg, "max_position_embeddings", 0);
  c->eps = get_float(&r, cfg, "rms_norm_eps", 0.0);
  if (r.bad || get_rope(&r, cfg, &c->rope) ||
      (gpt_oss && get_gpt_oss(&r, root, c)) ||
      (k_models[i].latent && get_latent(&r, cfg, c, k_models[i].softmax)) ||
      (!k_models[i].latent && k_models[i].softmax && get_softmax(&r, cfg, c)))
    return -1;
  c->lastkv = !strcmp(type, "custom_recurrent_marin_akv254_reusekv");
  if (c->lastkv &&
      (c->hidden != 4096 || c->inter != 14336 || c->heads != 32 || c->kv_heads != 8 ||
       c->head_dim != 128 || c->layers != 32 || c->vocab != 128256 || c->exl3 || c->tied ||
       c->max_positions != 262144 || c->rope.type != QD_ROPE_LLAMA3 ||
       json_integer_value(json_object_get(root, "chunk_size")) != 1024 ||
       !json_is_true(json_object_get(root, "deep_kv_rescale")) ||
       !json_is_false(json_object_get(root, "use_nope")) ||
       !json_is_true(json_object_get(root, "use_qk_norm")) ||
       !json_is_string(json_object_get(root, "deep_rescale_mode")) ||
       strcmp(json_string_value(json_object_get(root, "deep_rescale_mode")), "v")))
    return fail(error, size, "expected LastKV 8B with 1024-row chunks and V rescaling");
  if (c->exl3 && c->softmax &&
      (c->hidden != 2048 || c->experts != 128 || c->top_k != 8 || c->expert_inter != 768))
    return fail(error, size, "Qwen3 MoE EXL3 requires 8 of 128 experts, width 768, hidden 2048");
  // Bounds first: later products stay inside 32 bits.
  if (c->hidden > 16384 || c->inter > 65536 || c->vocab > 1u << 20 || c->heads > 256 ||
      c->layers > QD_DECODER_MAX_LAYERS || c->kv_heads > c->heads || c->heads % c->kv_heads ||
      (!c->latent && c->head_dim != 64 && c->head_dim != 128) || c->hidden % 64 || c->inter % 64)
    return fail(error, size,
                "config.json: unsupported dimensions (hidden %u, intermediate %u, vocab %u, "
                "layers %u, heads %u/%u x %u)",
                c->hidden, c->inter, c->vocab, c->layers, c->heads, c->kv_heads, c->head_dim);

  const json_t *eos = json_object_get(cfg, "eos_token_id");
  if (!eos || json_is_null(eos))
    eos = json_object_get(root, "eos_token_id");
  size_t count = json_is_array(eos) ? json_array_size(eos) : eos && !json_is_null(eos);
  if (count > QD_DECODER_MAX_EOS)
    return fail(error, size, "config.json: more than %d end tokens", QD_DECODER_MAX_EOS);
  for (size_t k = 0; k < count; ++k) {
    const json_t *id = json_is_array(eos) ? json_array_get(eos, k) : eos;
    if (!json_is_integer(id) || json_integer_value(id) < 0 || json_integer_value(id) >= c->vocab)
      return fail(error, size, "config.json: eos_token_id is outside the vocabulary");
    c->eos[c->eos_count++] = (uint32_t)json_integer_value(id);
  }
  return 0;
}

int qd_decoder_config_load(const char *directory, qd_decoder_config *c, char *error, size_t size) {
  memset(c, 0, sizeof *c);
  char path[4096];
  int n = snprintf(path, sizeof path, "%s/config.json", directory);
  if (n < 0 || (size_t)n >= sizeof path)
    return fail(error, size, "the model's path is too long");
  json_error_t why;
  json_t *root = qd_load_model_json(path, 0, &why);
  int status = json_is_object(root)
                   ? parse(root, c, error, size)
                    : fail(error, size, "cannot read %s: %s", path,
                           root ? "not an object" : why.text);
  json_decref(root);
  return status;
}

void qd_decoder_rope_frequencies(const qd_decoder_config *c, float *frequencies) {
  const qd_rope *r = &c->rope;
  const double pi = 3.14159265358979323846, D = qd_decoder_rotary(c), theta = r->theta;
  double low = 0.0, high = 0.0;
  if (r->type == QD_ROPE_YARN) {
    low = D * log(r->original_positions / (r->beta_fast * 2.0 * pi)) / (2.0 * log(theta));
    high = D * log(r->original_positions / (r->beta_slow * 2.0 * pi)) / (2.0 * log(theta));
    low = fmax(r->fractional ? low : floor(low), 0.0);
    high = fmin(r->fractional ? high : ceil(high), D - 1.0);
    high += high == low ? 0.001 : 0.0;
  }
  for (uint32_t i = 0; i < qd_decoder_rotary(c) / 2u; ++i) {
    double f = pow(theta, -2.0 * i / D), slow = f / r->factor;
    if (r->type == QD_ROPE_LLAMA3) {
      double turns = r->original_positions * f / (2.0 * pi); // over the original context
      double mix = (turns - r->low_freq) / (r->high_freq - r->low_freq);
      mix = fmin(fmax(mix, 0.0), 1.0);
      f = (1.0 - mix) * slow + mix * f;
    } else if (r->type == QD_ROPE_YARN) {
      double mix = fmin(fmax((i - low) / (high - low), 0.0), 1.0);
      f = mix * slow + (1.0 - mix) * f;
    }
    frequencies[i] = (float)f;
  }
}

int qd_decoder_matrix_format(uint32_t dtype, uint64_t columns, uint32_t scale_dtype,
                             uint64_t scale_columns, uint32_t K, qd_affine *out) {
  *out = (qd_affine){0};
  if (dtype == QD_TYPE_BF16)
    return columns == K && !scale_columns ? 0 : -1;
  if (dtype != QD_TYPE_U32 || !scale_columns || K % scale_columns || K % 64u ||
      columns * 32u % K || columns > K)
    return -1;
  *out = (qd_affine){.bits = (uint8_t)(columns * 32u / K), .table = (uint8_t)scale_dtype,
                     .group = (uint16_t)(K / scale_columns)};
  return qd_affine_kernels(*out) ? 0 : -1;
}

typedef struct {
  const qd_checkpoint *ck;
  uint32_t found;
  bool latent, steps, copied, mxfp4;
  bool exl3, trellis;
  uint8_t table; // type of the first scales
  qd_affine last; // of the matrix checked last
  char *error;
  size_t size;
} checker;

static const qd_tensor *lookup(checker *k, const char *stem, const char *name, const char *field,
                               bool required) {
  char full[160];
  snprintf(full, sizeof full, "%s%s.%s", stem, name, field);
  for (uint32_t i = 0; i < qd_checkpoint_count(k->ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(k->ck, i);
    if (strcmp(t->name, full))
      continue;
    ++k->found;
    return t;
  }
  if (required)
    fail(k->error, k->size, "missing tensor %s", full);
  return NULL;
}

static const qd_tensor *get(checker *k, const char *stem, const char *name, const char *field) {
  return lookup(k, stem, name, field, true);
}

static int check_blend(checker *k, const char *stem, const char *field) {
  const qd_tensor *t = get(k, stem, "self_attn", field);
  if (!t)
    return -1;
  if (t->dtype != QD_TYPE_BF16 || t->rank != 1 || t->rows != 8)
    return fail(k->error, k->size, "%s: expected BF16 [8]", t->name);
  return 0;
}

static int check_vector(checker *k, const char *stem, const char *name, uint32_t n) {
  const qd_tensor *t = get(k, stem, name, "weight");
  if (!t)
    return -1;
  if ((t->dtype != QD_TYPE_BF16 && t->dtype != QD_TYPE_F16) || t->rank != 1 || t->rows != n)
    return fail(k->error, k->size, "%s: expected BF16 or F16 [%u]", t->name, n);
  return 0;
}

// n rows of K values.
static int check_matrix(checker *k, const char *stem, const char *name, uint32_t n, uint32_t K) {
  if (k->exl3) {
    char base[160];
    snprintf(base, sizeof base, "%s%s", stem, name);
    uint32_t before = k->found;
    if (qd_exl3_check_matrix(k->ck, base, K, n, !strcmp(name, "embed_tokens"),
                             &k->found, k->error, k->size))
      return -1;
    k->trellis |= k->found - before > 1;
    k->last = (qd_affine){0};
    return 0;
  }
  const qd_tensor *t = get(k, stem, name, "weight"), *s = NULL, *b = NULL;
  if (!t || (t->dtype == QD_TYPE_U32 &&
             (!(s = get(k, stem, name, "scales")) || !(b = get(k, stem, name, "biases")))))
    return -1;
  qd_affine format;
  // GPT-OSS uses the tile and step paths for 2880 inputs and its 32-row router.
  bool rows_ok = n % 64u == 0 || (k->mxfp4 && !strcmp(name, "mlp.router") && n == 32);
  if (t->rank != 2 || t->rows != n || (s && (!rows_ok || (!k->latent && !k->mxfp4 && K % 512u))) ||
      qd_decoder_matrix_format(t->dtype, t->columns, s ? s->dtype : 0, s ? s->columns : 0, K,
                               &format))
    return fail(k->error, k->size,
                "%s: expected [%u, %u] as BF16 or as " QD_AFFINE_SUPPORTED,
                t->name, n, K);
  if (k->mxfp4 && (format.bits != 8 || (format.group != 32 && format.group != 64) ||
                   format.table != QD_TYPE_BF16))
    return fail(k->error, k->size,
                "%s: expected 8-bit affine with BF16 tables in groups of 32 or 64", t->name);
  if (s && (b->dtype != s->dtype || s->rank != 2 || b->rank != 2 || s->rows != n || b->rows != n ||
            b->columns != s->columns))
    return fail(k->error, k->size, "%s: scales and biases must be two [%u, %u] of one type",
                t->name, n, K / format.group);
  if (s && !k->table)
    k->table = format.table;
  bool allow_bf16 = !k->latent || !strcmp(name, "self_attn.kv_b_proj") || !strcmp(name, "mlp.gate");
  k->steps &= s ? (k->latent || format.bits == 3 || format.bits == 4 || format.bits == 5 ||
                   format.bits == 6 || format.bits == 8) &&
                      format.table == k->table
                : allow_bf16;
  k->copied |= t->offset % 8u || (s && (s->offset % 2u || b->offset % 2u));
  k->last = format;
  return 0;
}

// count packed matrices of n rows of K values in one tensor: a head's or an
// expert's each.
static int check_bank(checker *k, const char *stem, const char *name, uint32_t count, uint32_t n,
                      uint32_t K) {
  if (k->exl3) {
    char base[160];
    snprintf(base, sizeof base, "%s%s", stem, name);
    if (qd_exl3_check_bank(k->ck, base, count, K, n, &k->found, k->error, k->size))
      return -1;
    k->trellis = true;
    k->last = (qd_affine){0};
    return 0;
  }
  const qd_tensor *t = get(k, stem, name, "weight"), *s, *b;
  if (!t)
    return -1;
  qd_affine format = {0};
  if (!k->latent && t->dtype >= QD_TYPE_GGML) {
    // The block readers use 32-bit byte offsets, even for Q8_0 with its scales.
    const uint64_t shape[] = {K, n, count};
    uint64_t bytes;
    format = qd_affine_packed(t->dtype);
    if (!t->in_place || t->stored || !format.bits || t->rank != 3 || t->rows != count ||
        t->columns != n || qg_tensor_bytes(t->dtype - QD_TYPE_GGML, 3, shape, NULL, &bytes) ||
        bytes > UINT32_MAX || t->bytes != bytes)
      return fail(k->error, k->size, "%s: expected packed GGML [%u, %u, %u]", t->name, count, n, K);
    k->last = format;
    return 0;
  }
  if (t->dtype != QD_TYPE_U32 || t->rank != 3 || t->rows != count || t->columns != n)
    return fail(k->error, k->size, "%s: expected [%u, %u, %u] as " QD_AFFINE_SUPPORTED, t->name,
                count, n, K);
  if (!(s = get(k, stem, name, "scales")) || !(b = get(k, stem, name, "biases")))
    return -1;
  if (s->rank != 3 || b->rank != 3 || s->rows != count || b->rows != count || s->columns != n ||
      b->columns != n || s->dtype != b->dtype || s->bytes != b->bytes ||
      qd_decoder_matrix_format(t->dtype, qd_decoder_width(t->rank, t->rows, t->columns, t->bytes, 4),
                               s->dtype,
                               qd_decoder_width(s->rank, s->rows, s->columns, s->bytes, 2), K,
                               &format))
    return fail(k->error, k->size, "%s: expected [%u, %u, %u] as " QD_AFFINE_SUPPORTED, t->name,
                count, n, K);
  if (format.bits == 3u)
    return fail(k->error, k->size, "%s: 3-bit 3D expert/latent banks are not supported yet",
                t->name);
  if (!k->table)
    k->table = format.table;
  k->steps &= format.table == k->table;
  k->copied |= t->offset % 8u || s->offset % 2u || b->offset % 2u;
  k->last = format;
  return 0;
}

// A gated MLP of F channels, or a bank of count experts of that size.
static int check_mlp(checker *k, const char *stem, const char *name, uint32_t count, uint32_t H,
                     uint32_t F) {
  qd_affine format[2];
  for (int i = 0; i < 3; ++i) {
    static const char *const parts[] = {"gate_proj", "up_proj", "down_proj"};
    char full[64];
    snprintf(full, sizeof full, "%s.%s", name, parts[i]);
    uint32_t n = i < 2 ? F : H, K = i < 2 ? H : F;
    if (count ? check_bank(k, stem, full, count, n, K) : check_matrix(k, stem, full, n, K))
      return -1;
    if (i < 2)
      format[i] = k->last;
  }
  k->steps &= qd_affine_equal(format[0], format[1]) != 0;
  return 0;
}

static int check_latent(checker *k, const qd_decoder_config *c, const char *s) {
  uint32_t H = c->hidden;
  uint32_t L = c->latent_dim ? c->latent_dim : QD_LATENT;
  uint32_t P = c->latent_plain ? c->latent_plain : QD_LATENT_PLAIN;
  uint32_t V = c->latent_value ? c->latent_value : QD_LATENT_VALUE;
  if (check_matrix(k, s, "self_attn.q_a_proj", c->q_rank, H) ||
      check_vector(k, s, "self_attn.q_a_layernorm", c->q_rank) ||
      check_matrix(k, s, "self_attn.q_b_proj", c->heads * c->head_dim, c->q_rank) ||
      check_matrix(k, s, "self_attn.kv_a_proj_with_mqa", L + QD_LATENT_ROTARY, H) ||
      check_vector(k, s, "self_attn.kv_a_layernorm", L) ||
      check_matrix(k, s, "self_attn.o_proj", H, c->heads * V))
    return -1;
  if (c->kv_b_proj)
    return check_matrix(k, s, "self_attn.kv_b_proj", c->heads * (P + V), L);
  return check_bank(k, s, "self_attn.embed_q", c->heads, L, P) ||
         check_bank(k, s, "self_attn.unembed_out", c->heads, V, L);
}

static int check_router(checker *k, const qd_decoder_config *c, const char *s) {
  uint32_t H = c->hidden;
  if (c->softmax)
    return check_matrix(k, s, "mlp.gate", c->experts, H);
  const qd_tensor *t = get(k, s, "mlp.gate", "weight");
  if (!t)
    return -1;
  if (t->dtype != QD_TYPE_BF16 || t->rank != 2 || t->rows != c->experts || t->columns != H)
    return fail(k->error, k->size, "%s: expected BF16 [%u, %u]", t->name, c->experts, H);
  k->copied |= t->offset % 8u != 0;
  if (!(t = get(k, s, "mlp.gate", "e_score_correction_bias")))
    return -1;
  if (t->dtype != QD_TYPE_F32 || t->rank != 1 || t->rows != c->experts)
    return fail(k->error, k->size, "%s: expected F32 [%u]", t->name, c->experts);
  k->copied |= t->offset % 4u != 0;
  return 0;
}

static int check_bias(checker *k, const char *s, const char *name, const char *field, uint32_t n) {
  const qd_tensor *t = get(k, s, name, field);
  if (!t)
    return -1;
  if (t->dtype != QD_TYPE_BF16 || t->rank != 1 || t->rows != n)
    return fail(k->error, k->size, "%s: expected BF16 [%u]", t->name, n);
  k->copied |= t->offset % 2u != 0;
  return 0;
}

static int check_mxfp4(checker *k, const char *s, const char *name, uint32_t E, uint32_t n,
                       uint32_t K) {
  const qd_tensor *w = get(k, s, name, "weight"), *scales = get(k, s, name, "scales");
  const qd_tensor *bias = get(k, s, name, "bias");
  if (!w || !scales || !bias)
    return -1;
  uint64_t rows = (uint64_t)E * n;
  if (w->dtype != QD_TYPE_U32 || w->rank != 3 || w->rows != E || w->columns != n ||
      w->bytes != rows * (K / 2u) || scales->dtype != QD_TYPE_U8 || scales->rank != 3 ||
      scales->rows != E || scales->columns != n || scales->bytes != rows * (K / 32u) ||
      bias->dtype != QD_TYPE_BF16 || bias->rank != 2 || bias->rows != E || bias->columns != n)
    return fail(k->error, k->size, "%s: expected MXFP4 [%u, %u, %u], U8 scales and BF16 bias",
                w->name, E, n, K);
  k->copied |= w->offset % 8u || bias->offset % 2u;
  return 0;
}

static int check_gpt_oss(checker *k, const qd_decoder_config *c, const char *s) {
  uint32_t H = c->hidden, F = c->expert_inter, E = c->experts, kv = c->kv_heads * c->head_dim;
  return check_bias(k, s, "self_attn", "sinks", c->heads) ||
         check_bias(k, s, "self_attn.q_proj", "bias", c->heads * c->head_dim) ||
         check_bias(k, s, "self_attn.k_proj", "bias", kv) ||
         check_bias(k, s, "self_attn.v_proj", "bias", kv) ||
         check_bias(k, s, "self_attn.o_proj", "bias", H) ||
         check_matrix(k, s, "mlp.router", E, H) || check_bias(k, s, "mlp.router", "bias", E) ||
         check_mxfp4(k, s, "mlp.experts.gate_proj", E, F, H) ||
         check_mxfp4(k, s, "mlp.experts.up_proj", E, F, H) ||
         check_mxfp4(k, s, "mlp.experts.down_proj", E, H, F);
}

static int check_experts(checker *k, const qd_decoder_config *c, const char *s) {
  uint32_t H = c->hidden;
  if (k->mxfp4)
    return check_gpt_oss(k, c, s);
  return check_router(k, c, s) ||
         check_mlp(k, s, "mlp.switch_mlp", c->experts, H, c->expert_inter) ||
         (c->shared_inter && check_mlp(k, s, "mlp.shared_experts", 0, H, c->shared_inter));
}

int qd_decoder_check_tensors(qd_decoder_config *c, const qd_checkpoint *ck, char *error,
                             size_t size) {
  checker *k = &(checker){.ck = ck, .latent = c->latent, .exl3 = c->exl3, .steps = !c->exl3,
                          .error = error, .size = size};
  k->mxfp4 = c->mxfp4;
  // The converter may keep tie_word_embeddings while exporting a separate
  // quantized output head. It takes precedence over the full-precision table.
  if (c->exl3 && c->tied) {
    for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
      const char *name = qd_checkpoint_tensor(ck, i)->name;
      if (!strcmp(name, "lm_head.trellis") || !strcmp(name, "lm_head.weight")) {
        c->tied = false;
        break;
      }
    }
  }
  const char *pref = c->prefixed ? "language_model." : "";
  char model_stem[32];
  snprintf(model_stem, sizeof model_stem, "%smodel.", pref);
  uint32_t H = c->hidden, F = c->inter, D = c->head_dim, Q = c->heads * D, KV = c->kv_heads * D;
  if (check_matrix(k, model_stem, "embed_tokens", c->vocab, H) ||
      check_vector(k, model_stem, "norm", H) ||
      (!c->tied && check_matrix(k, pref, "lm_head", c->vocab, H)))
    return -1;
  for (uint32_t i = 0; i < c->layers; ++i) {
    char s[64];
    snprintf(s, sizeof s, "%smodel.layers.%u.", pref, i);
    if (check_vector(k, s, "input_layernorm", H) ||
        check_vector(k, s, "post_attention_layernorm", H) ||
        (c->latent ? check_latent(k, c, s)
                   : check_matrix(k, s, "self_attn.q_proj", Q, H) ||
                         check_matrix(k, s, "self_attn.k_proj", KV, H) ||
                         check_matrix(k, s, "self_attn.v_proj", KV, H) ||
                         check_matrix(k, s, "self_attn.o_proj", H, Q)) ||
        (qd_decoder_has_experts(c, i) ? check_experts(k, c, s)
                                      : check_mlp(k, s, "mlp", 0, H, F)) ||
        (c->lastkv && (check_blend(k, s, "prev_chunk_alphas") ||
                       check_blend(k, s, "deep_v_scale"))) ||
        (c->qk_norm && (check_vector(k, s, "self_attn.q_norm", D) ||
                        check_vector(k, s, "self_attn.k_norm", D))))
      return -1;
  }
  if (c->exl3 && !k->trellis)
    return fail(k->error, k->size, "EXL3 checkpoint contains no trellis matrices");
  // Names are unique, so any surplus backbone tensor is one this decoder doesn't know.
  uint32_t count = 0;
  for (uint32_t i = 0; i < qd_checkpoint_count(k->ck); ++i)
    count += !c->prefixed || qd_checkpoint_tensor(k->ck, i)->component == QD_BACKBONE;
  if (count != k->found)
    return fail(k->error, k->size, "%u tensors, but this decoder uses %u", count, k->found);
  c->steps = !c->lastkv && k->steps && H % 64u == 0 && F % 16u == 0 && Q % 16u == 0;
  c->copied = c->steps && k->copied;
  c->f16 = c->steps && k->table == QD_TYPE_F16;
  if (c->latent && (!c->steps || k->table != QD_TYPE_BF16))
    return fail(k->error, k->size,
                "latent attention needs packed matrices with BF16 scales and biases, and gate and "
                "up projections of one format");
  if (c->softmax && !c->exl3 && (!c->steps || (k->table && k->table != QD_TYPE_BF16)))
    return fail(k->error, k->size,
                "softmax experts need packed GGML or BF16 scales and biases, matching gate and up "
                "formats, and a BF16 or 4/8-bit router and backbone");
  return 0;
}

int qd_decoder_validate_checkpoint(const char *directory, char *error, size_t size) {
  qd_decoder_config c;
  if (qd_decoder_config_load(directory, &c, error, size))
    return -1;
  qd_checkpoint *ck = qd_checkpoint_open(directory, error, size);
  if (!ck)
    return -1;
  int status = qd_decoder_check_tensors(&c, ck, error, size);
  qd_checkpoint_close(ck);
  return status;
}

int qd_decoder_moe_map(const qd_decoder_config *c, const qd_checkpoint *ck, qd_moe_map *m,
                       char *error, size_t size) {
  memset(m, 0, sizeof *m);
  if (!c->experts || c->exl3 || c->dense_layers >= c->layers)
    return 0;
  uint32_t moe_layers = c->layers - c->dense_layers;
  uint32_t layer_ids[QD_DECODER_MAX_LAYERS];
  for (uint32_t i = 0; i < moe_layers; ++i)
    layer_ids[i] = c->dense_layers + i;
  const char *prefix = c->prefixed ? "language_model.model.layers." : "model.layers.";
  qd_moe_kind kind = c->mxfp4 ? QD_MOE_MXFP4_3 : QD_MOE_MLX_3;
  if (!c->mxfp4) {
    char probe[160];
    snprintf(probe, sizeof probe, "%s%u.mlp.switch_mlp.gate_proj.weight", prefix, layer_ids[0]);
    for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
      const qd_tensor *t = qd_checkpoint_tensor(ck, i);
      if (!strcmp(t->name, probe) && t->dtype >= QD_TYPE_GGML) {
        kind = QD_MOE_GGML_3;
        break;
      }
    }
  }
  qd_moe_spec spec = {.kind = kind, .layers = moe_layers, .experts = c->experts,
                      .prefix = prefix,
                      .bank = c->mxfp4 ? "mlp.experts" : "mlp.switch_mlp",
                      .layer_id = layer_ids};
  return qd_moe_map_open(ck, &spec, m, error, size);
}
