// Muse Glimmer 1.5 from GGUF. llama.cpp's converter adds 1 to the layers' norms,
// puts the two halves of a rotary pair next to each other in the query and key
// rows, and stores qk_scale_factor as the weights of a query norm.
#include "gguf_model.h"

#include <stdio.h>

enum { NORM = QD_GGUF_PLUS_ONE, KERNELS = QD_GGUF_IN_PLACE, IN_CONFIG = QD_GGUF_IN_CONFIG };

static const qd_gguf_name k_names[] = {
    {.from = "token_embd.weight", .to = "language_model.model.embed_tokens.weight",
     .change = QD_GGUF_AFFINE, .group = 64},
    {.from = "output_norm.weight", .to = "language_model.model.norm.weight"},
    {.from = "output.weight", .to = "language_model.lm_head.weight", .change = KERNELS},
    {0},
};

static const qd_gguf_name k_layer_names[] = {
    {.from = "attn_norm.weight", .to = "input_layernorm.weight", .change = NORM},
    {.from = "attn_q.weight", .to = "self_attn.q_proj.weight", .change = KERNELS},
    {.from = "attn_k.weight", .to = "self_attn.k_proj.weight", .change = KERNELS},
    {.from = "attn_v.weight", .to = "self_attn.v_proj.weight", .change = KERNELS},
    {.from = "attn_gate.weight", .to = "self_attn.gate_proj.weight", .change = KERNELS},
    {.from = "attn_output.weight", .to = "self_attn.o_proj.weight", .change = KERNELS},
    {.from = "attn_q_norm.weight", .to = "", .change = IN_CONFIG},
    {.from = "attn_k_norm.weight", .to = "", .change = IN_CONFIG},
    {.from = "post_attention_norm.weight", .to = "post_attention_layernorm.weight", .change = NORM},
    {.from = "ffn_norm.weight", .to = "pre_feedforward_layernorm.weight", .change = NORM},
    {.from = "ffn_gate.weight", .to = "mlp.gate_proj.weight", .change = KERNELS},
    {.from = "ffn_up.weight", .to = "mlp.up_proj.weight", .change = KERNELS},
    {.from = "ffn_down.weight", .to = "mlp.down_proj.weight", .change = KERNELS},
    {.from = "post_ffw_norm.weight", .to = "post_feedforward_layernorm.weight", .change = NORM},
    {0},
};

typedef struct {
  json_t *types, *thetas;
  double theta;
} layers;

// Only the layers with a sliding window have rotary positions.
static int add_layer(void *context, uint64_t i, const qg_kv *sliding) {
  (void)i;
  layers *l = context;
  int on = sliding->val.u64 != 0;
  return json_array_append_new(l->types, json_string(on ? "sliding_attention" : "full_attention")) ||
         json_array_append_new(l->thetas, json_real(on ? l->theta : 0));
}

// The factor of the queries, if every layer has it and leaves the keys alone.
static int query_scale(const qg_file *g, uint32_t count, double *scale) {
  for (uint32_t i = 0; i < count; ++i) {
    char name[48];
    float q = 0, k = 0;
    snprintf(name, sizeof name, "blk.%u.attn_q_norm.weight", i);
    if (qd_gguf_constant(g, name, &q) || (i && q != (float)*scale))
      return -1;
    snprintf(name, sizeof name, "blk.%u.attn_k_norm.weight", i);
    if (qd_gguf_constant(g, name, &k) || k != 1)
      return -1;
    *scale = q;
  }
  return 0;
}

static json_t *config(const qg_file *g) {
  static const qd_gguf_setting settings[] = {
      {"embedding_length", "hidden_size"},
      {"feed_forward_length", "intermediate_size"},
      {"block_count", "num_hidden_layers"},
      {"attention.head_count", "num_attention_heads"},
      {"attention.head_count_kv", "num_key_value_heads"},
      {"attention.key_length", "head_dim"},
      {"attention.layer_norm_rms_epsilon", "rms_norm_eps"},
      {"attention.sliding_window", "sliding_window"},
      {"context_length", "max_position_embeddings"},
      {"logit_scale", "output_multiplier"},
      {"final_logit_softcapping", "final_logit_softcapping"},
      {0},
  };
  // llama.cpp has the second epsilon in its code. Matrices that aren't packed in
  // a type of their own are MLX affine in 8-bit codes.
  json_t *text = json_pack("{s:s,s:s,s:f,s:b}", "model_type", "muse_glimmer_text",
                           "hidden_activation", "silu", "post_norm_eps", 1e-8,
                           "tie_word_embeddings", 0);
  json_t *root = json_pack("{s:s,s:[s],s:{s:i,s:i},s:o}", "model_type", "muse_glimmer",
                           "architectures", "MuseGlimmerForConditionalGeneration", "quantization",
                           "bits", 8, "group_size", 64, "text_config", text);
  const qg_kv *theta = qd_gguf_value(g, "rope.freq_base");
  layers l = {json_array(), json_array(), theta ? theta->val.f64 : 0};
  double scale = 0;
  int bad = !root || json_object_set_new(text, "layer_types", l.types) ||
            json_object_set_new(text, "layer_rope_theta", l.thetas) ||
            qd_gguf_settings(text, g, settings) ||
            qg_each(g, qd_gguf_value(g, "attention.sliding_window_pattern"), add_layer, &l) ||
            // Without it the engine names the setting that is missing.
            (!query_scale(g, (uint32_t)json_array_size(l.types), &scale) &&
             json_object_set_new(text, "qk_scale_factor", qd_gguf_real((float)scale))) ||
            json_object_set_new(text, "rotary_pairs", json_string("adjacent"));
  if (!bad)
    return root;
  json_decref(root);
  return NULL;
}

const qd_gguf_family qd_gguf_muse_glimmer = {
    .architecture = "muse-glimmer",
    .names = k_names,
    .layers = "language_model.model.layers.",
    .layer_names = k_layer_names,
    .config = config,
};
