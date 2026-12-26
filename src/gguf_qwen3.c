// Qwen3 from GGUF, for the shared decoder.
#include "gguf_model.h"

#include <string.h>

static const qd_gguf_name k_names[] = {
    {.from = "token_embd.weight", .to = "model.embed_tokens.weight", .group = 64},
    {.from = "output_norm.weight", .to = "model.norm.weight"},
    {.from = "output.weight", .to = "lm_head.weight", .group = 64},
    {0},
};

static const qd_gguf_name k_layer_names[] = {
    {.from = "attn_norm.weight", .to = "input_layernorm.weight"},
    {.from = "attn_q.weight", .to = "self_attn.q_proj.weight", .group = 64},
    {.from = "attn_k.weight", .to = "self_attn.k_proj.weight", .group = 64},
    {.from = "attn_v.weight", .to = "self_attn.v_proj.weight", .group = 64},
    {.from = "attn_output.weight", .to = "self_attn.o_proj.weight", .group = 64},
    {.from = "attn_q_norm.weight", .to = "self_attn.q_norm.weight"},
    {.from = "attn_k_norm.weight", .to = "self_attn.k_norm.weight"},
    {.from = "ffn_norm.weight", .to = "post_attention_layernorm.weight"},
    {.from = "ffn_gate.weight", .to = "mlp.gate_proj.weight", .group = 64},
    {.from = "ffn_up.weight", .to = "mlp.up_proj.weight", .group = 64},
    {.from = "ffn_down.weight", .to = "mlp.down_proj.weight", .group = 64},
    // Qwen3-MoE replaces the three dense projections with a router and packed banks.
    {.from = "ffn_gate_inp.weight", .to = "mlp.gate.weight", .group = 64},
    {.from = "ffn_gate_exps.weight", .to = "mlp.switch_mlp.gate_proj.weight",
     .change = QD_GGUF_IN_PLACE},
    {.from = "ffn_up_exps.weight", .to = "mlp.switch_mlp.up_proj.weight",
     .change = QD_GGUF_IN_PLACE},
    {.from = "ffn_down_exps.weight", .to = "mlp.switch_mlp.down_proj.weight",
     .change = QD_GGUF_IN_PLACE},
    {0},
};

static json_t *config(const qg_file *g) {
  static const qd_gguf_setting settings[] = {
      {"embedding_length", "hidden_size"},
      {"feed_forward_length", "intermediate_size"},
      {"block_count", "num_hidden_layers"},
      {"attention.head_count", "num_attention_heads"},
      {"attention.head_count_kv", "num_key_value_heads"},
      {"attention.key_length", "head_dim"},
      {"attention.layer_norm_rms_epsilon", "rms_norm_eps"},
      {"context_length", "max_position_embeddings"},
      {"rope.freq_base", "rope_theta"},
      {0},
  };
  static const qd_gguf_setting experts[] = {
      {"expert_count", "num_experts"},
      {"expert_used_count", "num_experts_per_tok"},
      {"expert_feed_forward_length", "moe_intermediate_size"},
      {"expert_shared_count", "n_shared_experts"},
      {"expert_gating_func", "expert_gating_func"},
      {"expert_weights_norm", "norm_topk_prob"},
      {"expert_weights_scale", "routed_scaling_factor"},
      {0},
  };
  static const qd_gguf_setting scaling[] = {
      {"rope.scaling.type", "rope_type"},
      {"rope.scaling.factor", "factor"},
      {"rope.scaling.original_context_length", "original_max_position_embeddings"},
      {"rope.scaling.attn_factor", "attn_factor"},
      {"rope.scaling.yarn_attn_factor", "attn_factor"},
      {"rope.scaling.yarn_beta_fast", "beta_fast"},
      {"rope.scaling.yarn_beta_slow", "beta_slow"},
      {"rope.scaling.truncate", "truncate"},
      {0},
  };
  int moe = !strcmp(qg_architecture(g), "qwen3moe");
  json_t *c = json_pack("{s:s,s:[s],s:b}", "model_type", moe ? "qwen3_moe" : "qwen3",
                        "architectures", moe ? "Qwen3MoeForCausalLM" : "Qwen3ForCausalLM",
                        "tie_word_embeddings",
                        !qd_gguf_tensor(g, "output.weight", NULL));
  if (!c || qd_gguf_settings(c, g, settings))
    goto fail;
  // Normalized top-k is implicit in qwen3moe unless the file says otherwise.
  if (moe && (json_object_set_new(c, "norm_topk_prob", json_true()) ||
              qd_gguf_settings(c, g, experts)))
    goto fail;
  const qg_kv *type = qd_gguf_value(g, "rope.scaling.type");
  if (type && type->type == QG_META_STRING && strcmp(type->val.str, "none")) {
    json_t *rope = json_object();
    if (json_object_set_new(c, "rope_scaling", rope) || qd_gguf_settings(rope, g, scaling))
      goto fail;
  }
  return c;
fail:
  json_decref(c);
  return NULL;
}

const qd_gguf_family qd_gguf_qwen3 = {
    .architecture = "qwen3",
    .names = k_names,
    .layers = "model.layers.",
    .layer_names = k_layer_names,
    .config = config,
};

const qd_gguf_family qd_gguf_qwen3moe = {
    .architecture = "qwen3moe",
    .names = k_names,
    .layers = "model.layers.",
    .layer_names = k_layer_names,
    .config = config,
};
