// Gemma 4 from GGUF (E2B, E4B, 12B, 26B-A4B and 31B). llama.cpp's converter
// joins the gate and up matrices of an expert, gate first, writes the feed-forward
// width of every layer and stores the rotary share of full layers as a tensor of
// frequency factors.
#include "gguf_model.h"

#include <stdio.h>
#include <string.h>

// What isn't packed becomes MLX affine in 8-bit codes, as config() says.
#define WEIGHTS .change = QD_GGUF_IN_PLACE, .group = 64
#define EXPERTS(half) .change = QD_GGUF_IN_PLACE | (half)

static const qd_gguf_name k_names[] = {
    {.from = "token_embd.weight", .to = "language_model.model.embed_tokens.weight", WEIGHTS},
    {.from = "output_norm.weight", .to = "language_model.model.norm.weight"},
    // Mapped from the file, a row for each token (src/gemma4_table.h).
    {.from = "per_layer_token_embd.weight",
     .to = "language_model.model.embed_tokens_per_layer.weight", .change = QD_GGUF_IN_PLACE},
    {.from = "per_layer_model_proj.weight",
     .to = "language_model.model.per_layer_model_projection.weight", WEIGHTS},
    {.from = "per_layer_proj_norm.weight",
     .to = "language_model.model.per_layer_projection_norm.weight"},
    {.from = "rope_freqs.weight", .to = "", .change = QD_GGUF_IN_CONFIG},
    {0},
};

static const qd_gguf_name k_layer_names[] = {
    {.from = "attn_norm.weight", .to = "input_layernorm.weight"},
    {.from = "attn_q.weight", .to = "self_attn.q_proj.weight", WEIGHTS},
    {.from = "attn_k.weight", .to = "self_attn.k_proj.weight", WEIGHTS},
    {.from = "attn_v.weight", .to = "self_attn.v_proj.weight", WEIGHTS},
    {.from = "attn_output.weight", .to = "self_attn.o_proj.weight", WEIGHTS},
    {.from = "attn_q_norm.weight", .to = "self_attn.q_norm.weight"},
    {.from = "attn_k_norm.weight", .to = "self_attn.k_norm.weight"},
    {.from = "post_attention_norm.weight", .to = "post_attention_layernorm.weight"},
    {.from = "ffn_norm.weight", .to = "pre_feedforward_layernorm.weight"},
    {.from = "ffn_gate.weight", .to = "mlp.gate_proj.weight", WEIGHTS},
    {.from = "ffn_up.weight", .to = "mlp.up_proj.weight", WEIGHTS},
    {.from = "ffn_down.weight", .to = "mlp.down_proj.weight", WEIGHTS},
    {.from = "post_ffw_norm.weight", .to = "post_feedforward_layernorm.weight"},
    {.from = "layer_output_scale.weight", .to = "layer_scalar"},
    // E2B and E4B
    {.from = "inp_gate.weight", .to = "per_layer_input_gate.weight", WEIGHTS},
    {.from = "proj.weight", .to = "per_layer_projection.weight", WEIGHTS},
    {.from = "post_norm.weight", .to = "post_per_layer_input_norm.weight"},
    // 26B-A4B
    {.from = "ffn_gate_inp.weight", .to = "router.proj.weight"},
    {.from = "ffn_gate_inp.scale", .to = "router.scale"},
    {.from = "ffn_down_exps.scale", .to = "router.per_expert_scale"},
    {.from = "ffn_gate_up_exps.weight", .to = "experts.switch_glu.gate_proj.weight",
     EXPERTS(QD_GGUF_LEFT)},
    {.from = "ffn_gate_up_exps.weight", .to = "experts.switch_glu.up_proj.weight",
     EXPERTS(QD_GGUF_RIGHT)},
    {.from = "ffn_down_exps.weight", .to = "experts.switch_glu.down_proj.weight", EXPERTS(0)},
    {.from = "pre_ffw_norm_2.weight", .to = "pre_feedforward_layernorm_2.weight"},
    {.from = "post_ffw_norm_1.weight", .to = "post_feedforward_layernorm_1.weight"},
    {.from = "post_ffw_norm_2.weight", .to = "post_feedforward_layernorm_2.weight"},
    {0},
};

typedef struct {
  json_t *types;
  json_int_t sliding, full; // the value of a sliding and of a full layer
  int bad;
} by_kind;

static int add_type(void *types, uint64_t i, const qg_kv *sliding) {
  (void)i;
  return json_array_append_new(
      types, json_string(sliding->val.u64 ? "sliding_attention" : "full_attention"));
}

static int take_kind(void *context, uint64_t i, const qg_kv *value) {
  by_kind *k = context;
  const char *type = json_string_value(json_array_get(k->types, i));
  json_int_t *to = type && !strcmp(type, "full_attention") ? &k->full : &k->sliding;
  json_int_t n = (json_int_t)value->val.u64;
  k->bad |= !type || (*to && *to != n);
  *to = n;
  return 0;
}

typedef struct {
  uint64_t count, wide; // layers, and from which one on they are twice as wide
  json_int_t first;
  int bad;
} widths;

static int take_width(void *context, uint64_t i, const qg_kv *value) {
  widths *w = context;
  json_int_t n = (json_int_t)value->val.u64;
  if (!i)
    w->first = n;
  if (n == 2 * w->first && w->wide == w->count)
    w->wide = i;
  w->bad |= n != (i < w->wide ? 1 : 2) * w->first;
  return 0;
}

static json_int_t whole(const qg_file *g, const char *key) {
  json_t *v = qd_gguf_json(g, qd_gguf_value(g, key));
  json_int_t n = json_integer_value(v);
  json_decref(v);
  return n;
}

// A value for all layers or one for each. Settings that Quench doesn't expect are
// left out, and the engine names them.
static int set_heads(json_t *text, const qg_file *g, json_t *types, int *shared) {
  const qg_kv *kv = qd_gguf_value(g, "attention.head_count_kv");
  by_kind k = {.types = types};
  if (!kv)
    return 0;
  if (kv->type != QG_META_ARRAY)
    k.sliding = k.full = (json_int_t)kv->val.u64;
  else if (qg_each(g, kv, take_kind, &k))
    return -1;
  // Only full layers of the larger models have no value projection.
  for (size_t i = 0; i < json_array_size(types); ++i) {
    char name[48];
    snprintf(name, sizeof name, "blk.%zu.attn_v.weight", i);
    *shared |= !strcmp(json_string_value(json_array_get(types, i)), "full_attention") &&
               !qd_gguf_tensor(g, name, NULL);
  }
  return !k.bad && (json_object_set_new(text, "num_key_value_heads", json_integer(k.sliding)) ||
                    json_object_set_new(text, "num_global_key_value_heads", json_integer(k.full)));
}

static int set_widths(json_t *text, const qg_file *g, json_int_t layers, json_int_t shared) {
  const qg_kv *kv = qd_gguf_value(g, "feed_forward_length");
  widths w = {.count = (uint64_t)layers, .wide = (uint64_t)layers};
  if (!kv)
    return 0;
  if (kv->type != QG_META_ARRAY)
    w.first = (json_int_t)kv->val.u64;
  else if (qg_each(g, kv, take_width, &w))
    return -1;
  int wide = w.wide != w.count;
  // The wide layers are the ones that share keys and values.
  if (w.bad || (wide && (json_int_t)(w.count - w.wide) != shared))
    return 0;
  return json_object_set_new(text, "intermediate_size", json_integer(w.first)) ||
         json_object_set_new(text, "use_double_wide_mlp", json_boolean(wide));
}

// The share of a full layer's head that rotates: factors of 1 for it, then ones
// that stop the rotation. NULL when they are anything else.
static json_t *rotary_share(const qg_file *g, json_int_t head) {
  float factors[256];
  uint64_t n = qd_gguf_floats(g, "rope_freqs.weight", factors, 256), on = 0;
  while (on < n && factors[on] == 1.0f)
    ++on;
  for (uint64_t i = on; i < n; ++i)
    if (!(factors[i] >= 1e20f))
      return NULL;
  return n && (json_int_t)(2 * n) == head ? json_real((double)on / (double)n) : NULL;
}

static json_t *config(const qg_file *g) {
  static const qd_gguf_setting settings[] = {
      {"embedding_length", "hidden_size"},
      {"block_count", "num_hidden_layers"},
      {"context_length", "max_position_embeddings"},
      {"attention.head_count", "num_attention_heads"},
      {"attention.key_length", "global_head_dim"},
      {"attention.key_length_swa", "head_dim"},
      {"attention.layer_norm_rms_epsilon", "rms_norm_eps"},
      {"attention.sliding_window", "sliding_window"},
      {"attention.shared_kv_layers", "num_kv_shared_layers"},
      {"embedding_length_per_layer_input", "hidden_size_per_layer_input"},
      {"final_logit_softcapping", "final_logit_softcapping"},
      {"expert_count", "num_experts"},
      {"expert_used_count", "top_k_experts"},
      {"expert_feed_forward_length", "moe_intermediate_size"},
      {0},
  };
  // llama.cpp has the activation and these switches in its code.
  json_t *types = json_array();
  json_t *text = json_pack("{s:s,s:s,s:b,s:b,s:b,s:i,s:o}", "model_type", "gemma4_text",
                           "hidden_activation", "gelu_pytorch_tanh", "tie_word_embeddings",
                           !qd_gguf_tensor(g, "output.weight", NULL), "attention_bias", 0,
                           "enable_moe_block", whole(g, "expert_count") > 0,
                           "num_kv_shared_layers", 0, "layer_types", types);
  json_t *root = json_pack("{s:s,s:[s],s:{s:i,s:i},s:o}", "model_type", "gemma4", "architectures",
                           "Gemma4ForConditionalGeneration", "quantization", "bits", 8,
                           "group_size", 64, "text_config", text);
  uint64_t rows = 0;
  int shared = 0;
  int bad = !root || qd_gguf_settings(text, g, settings) ||
            qg_each(g, qd_gguf_value(g, "attention.sliding_window_pattern"), add_type, types) ||
            set_heads(text, g, types, &shared) ||
            set_widths(text, g, whole(g, "block_count"), whole(g, "attention.shared_kv_layers")) ||
            json_object_set_new(text, "attention_k_eq_v", json_boolean(shared)) ||
            (qd_gguf_tensor(g, "per_layer_token_embd.weight", &rows) &&
             json_object_set_new(text, "vocab_size_per_layer_input", json_integer((json_int_t)rows)));
  if (!bad && !json_object_get(text, "hidden_size_per_layer_input"))
    bad = json_object_set_new(text, "hidden_size_per_layer_input", json_integer(0));
  if (!bad) {
    json_t *full = qd_gguf_json(g, qd_gguf_value(g, "rope.freq_base"));
    json_t *sliding = qd_gguf_json(g, qd_gguf_value(g, "rope.freq_base_swa"));
    json_t *share = rotary_share(g, whole(g, "attention.key_length"));
    bad = json_object_set_new(
        text, "rope_parameters",
        json_pack("{s:{s:s,s:o*,s:o*},s:{s:s,s:o*}}", "full_attention", "rope_type",
                  "proportional", "rope_theta", full, "partial_rotary_factor", share,
                  "sliding_attention", "rope_type", "default", "rope_theta", sliding));
  }
  if (!bad)
    return root;
  json_decref(root);
  return NULL;
}

const qd_gguf_family qd_gguf_gemma4 = {
    .architecture = "gemma4",
    .names = k_names,
    .layers = "language_model.model.layers.",
    .layer_names = k_layer_names,
    .config = config,
};

// ---- The draft model (Gemma4AssistantForCausalLM) ----------------------------

// llama.cpp gives it an architecture of its own. The blocks have no keys and
// values: they read the model's.
#define DRAFT_WEIGHTS .change = QD_GGUF_AFFINE, .group = 64

static const qd_gguf_name k_draft_names[] = {
    {.from = "token_embd.weight", .to = "model.embed_tokens.weight", DRAFT_WEIGHTS},
    {.from = "output_norm.weight", .to = "model.norm.weight"},
    {.from = "nextn.pre_projection.weight", .to = "pre_projection.weight", DRAFT_WEIGHTS},
    {.from = "nextn.post_projection.weight", .to = "post_projection.weight", DRAFT_WEIGHTS},
    {.from = "rope_freqs.weight", .to = "", .change = QD_GGUF_IN_CONFIG},
    {0},
};

static const qd_gguf_name k_draft_layer_names[] = {
    {.from = "attn_norm.weight", .to = "input_layernorm.weight"},
    {.from = "attn_q.weight", .to = "self_attn.q_proj.weight", DRAFT_WEIGHTS},
    {.from = "attn_output.weight", .to = "self_attn.o_proj.weight", DRAFT_WEIGHTS},
    {.from = "attn_q_norm.weight", .to = "self_attn.q_norm.weight"},
    {.from = "post_attention_norm.weight", .to = "post_attention_layernorm.weight"},
    {.from = "ffn_norm.weight", .to = "pre_feedforward_layernorm.weight"},
    {.from = "ffn_gate.weight", .to = "mlp.gate_proj.weight", DRAFT_WEIGHTS},
    {.from = "ffn_up.weight", .to = "mlp.up_proj.weight", DRAFT_WEIGHTS},
    {.from = "ffn_down.weight", .to = "mlp.down_proj.weight", DRAFT_WEIGHTS},
    {.from = "post_ffw_norm.weight", .to = "post_feedforward_layernorm.weight"},
    {.from = "layer_output_scale.weight", .to = "layer_scalar"},
    {0},
};

static json_t *draft_config(const qg_file *g) {
  json_t *root = config(g);
  if (root && !json_object_set_new(root, "model_type", json_string("gemma4_assistant")) &&
      !json_object_set_new(root, "architectures",
                           json_pack("[s]", "Gemma4AssistantForCausalLM")) &&
      !json_object_set_new(root, "backbone_hidden_size",
                           json_integer(whole(g, "embedding_length_out"))))
    return root;
  json_decref(root);
  return NULL;
}

const qd_gguf_family qd_gguf_gemma4_draft = {
    .architecture = "gemma4-assistant",
    .names = k_draft_names,
    .layers = "model.layers.",
    .layer_names = k_draft_layer_names,
    .draft_model = 1,
    .config = draft_config,
};
