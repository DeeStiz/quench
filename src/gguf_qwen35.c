// Qwen3.5 and Qwen3.8 from GGUF (qwen35 and qwen35moe). llama.cpp's
// converter stores the norms' real values and puts the value heads in another
// order. Packed rows can't be put back in every matrix, so the engine takes the
// file's order (linear_value_head_order).
#include "gguf_model.h"

#include <string.h>

enum { KERNELS = QD_GGUF_IN_PLACE };

static const qd_gguf_name k_names[] = {
    {.from = "token_embd.weight", .to = "language_model.model.embed_tokens.weight",
     .change = KERNELS},
    {.from = "output_norm.weight", .to = "language_model.model.norm.weight"},
    {.from = "output.weight", .to = "language_model.lm_head.weight", .change = KERNELS},
    {0},
};

static const qd_gguf_name k_layer_names[] = {
    {.from = "attn_norm.weight", .to = "input_layernorm.weight"},
    {.from = "post_attention_norm.weight", .to = "post_attention_layernorm.weight"},
    {.from = "ffn_gate.weight", .to = "mlp.gate_proj.weight", .change = KERNELS},
    {.from = "ffn_up.weight", .to = "mlp.up_proj.weight", .change = KERNELS},
    {.from = "ffn_down.weight", .to = "mlp.down_proj.weight", .change = KERNELS},
    // Expert banks keep the converter's [expert, output, input] order.
    {.from = "ffn_gate_inp.weight", .to = "mlp.gate.weight", .change = KERNELS},
    {.from = "ffn_gate_exps.weight", .to = "mlp.switch_mlp.gate_proj.weight", .change = KERNELS},
    {.from = "ffn_up_exps.weight", .to = "mlp.switch_mlp.up_proj.weight", .change = KERNELS},
    {.from = "ffn_down_exps.weight", .to = "mlp.switch_mlp.down_proj.weight", .change = KERNELS},
    {.from = "ffn_gate_inp_shexp.weight", .to = "mlp.shared_expert_gate.weight",
     .change = QD_GGUF_ONE_ROW, .group = 64},
    {.from = "ffn_gate_shexp.weight", .to = "mlp.shared_expert.gate_proj.weight", .change = KERNELS},
    {.from = "ffn_up_shexp.weight", .to = "mlp.shared_expert.up_proj.weight", .change = KERNELS},
    {.from = "ffn_down_shexp.weight", .to = "mlp.shared_expert.down_proj.weight", .change = KERNELS},
    // Linear attention.
    {.from = "attn_qkv.weight", .to = "linear_attn.in_proj_qkv.weight", .change = KERNELS},
    {.from = "attn_gate.weight", .to = "linear_attn.in_proj_z.weight", .change = KERNELS},
    {.from = "ssm_in.weight", .to = "linear_attn.in_proj_qkvz.weight", .change = KERNELS},
    // A row for each value head, fewer than the packed kernels take.
    {.from = "ssm_alpha.weight", .to = "linear_attn.in_proj_a.weight", .group = 64},
    {.from = "ssm_beta.weight", .to = "linear_attn.in_proj_b.weight", .group = 64},
    {.from = "ssm_ba.weight", .to = "linear_attn.in_proj_ba.weight", .group = 64},
    {.from = "ssm_a", .to = "linear_attn.A_log", .change = QD_GGUF_MINUS_EXP},
    {.from = "ssm_dt.bias", .to = "linear_attn.dt_bias"},
    {.from = "ssm_conv1d.weight", .to = "linear_attn.conv1d.weight", .change = QD_GGUF_LAST_AXIS},
    {.from = "ssm_norm.weight", .to = "linear_attn.norm.weight"},
    {.from = "ssm_out.weight", .to = "linear_attn.out_proj.weight", .change = KERNELS},
    // Full attention.
    {.from = "attn_q.weight", .to = "self_attn.q_proj.weight", .change = KERNELS},
    {.from = "attn_k.weight", .to = "self_attn.k_proj.weight", .change = KERNELS},
    {.from = "attn_v.weight", .to = "self_attn.v_proj.weight", .change = KERNELS},
    {.from = "attn_output.weight", .to = "self_attn.o_proj.weight", .change = KERNELS},
    {.from = "attn_q_norm.weight", .to = "self_attn.q_norm.weight"},
    {.from = "attn_k_norm.weight", .to = "self_attn.k_norm.weight"},
    {0},
};

// The engine skips the model's own draft layer, as it does in an MLX file.
static const qd_gguf_name k_draft_names[] = {
    {.from = "nextn.eh_proj.weight", .to = "mtp.fc.weight", .change = KERNELS},
    {.from = "nextn.enorm.weight", .to = "mtp.pre_fc_norm_embedding.weight"},
    {.from = "nextn.hnorm.weight", .to = "mtp.pre_fc_norm_hidden.weight"},
    {.from = "nextn.shared_head_norm.weight", .to = "mtp.norm.weight"},
    {.from = "nextn.embed_tokens.weight", .to = "mtp.embed_tokens.weight", .change = KERNELS},
    {.from = "nextn.shared_head_head.weight", .to = "mtp.shared_head.weight", .change = KERNELS},
    {0},
};

static json_int_t whole(const qg_file *g, const char *key) {
  json_t *v = qd_gguf_json(g, qd_gguf_value(g, key));
  json_int_t n = json_integer_value(v);
  json_decref(v);
  return n;
}

static json_t *config(const qg_file *g) {
  static const qd_gguf_setting settings[] = {
      {"embedding_length", "hidden_size"},
      {"feed_forward_length", "intermediate_size"},
      {"expert_count", "num_experts"},
      {"expert_used_count", "num_experts_per_tok"},
      {"expert_feed_forward_length", "moe_intermediate_size"},
      {"expert_shared_feed_forward_length", "shared_expert_intermediate_size"},
      {"expert_shared_count", "n_shared_experts"},
      {"expert_gating_func", "expert_gating_func"},
      {"expert_weights_norm", "norm_topk_prob"},
      {"expert_weights_scale", "routed_scaling_factor"},
      {"context_length", "max_position_embeddings"},
      {"attention.head_count", "num_attention_heads"},
      {"attention.head_count_kv", "num_key_value_heads"},
      {"attention.key_length", "head_dim"},
      {"attention.layer_norm_rms_epsilon", "rms_norm_eps"},
      {"full_attention_interval", "full_attention_interval"},
      {"ssm.conv_kernel", "linear_conv_kernel_dim"},
      {"ssm.state_size", "linear_key_head_dim"},
      {"ssm.state_size", "linear_value_head_dim"},
      {"ssm.group_count", "linear_num_key_heads"},
      {"ssm.time_step_rank", "linear_num_value_heads"},
      {"nextn_predict_layers", "mtp_num_hidden_layers"},
      {0},
  };
  int qnext = !strcmp(qg_architecture(g), "qwen3next");
  int moe = qnext || !strcmp(qg_architecture(g), "qwen35moe");
  json_t *text = qnext ? json_pack("{s:s,s:[s],s:b,s:{s:i,s:i}}", "model_type", "qwen3_next",
                                   "architectures", "Qwen3NextForCausalLM",
                                   "tie_word_embeddings", !qd_gguf_tensor(g, "output.weight", NULL),
                                   "quantization", "bits", 8, "group_size", 64)
                       : json_pack("{s:s,s:b,s:s}", "model_type",
                                   moe ? "qwen3_5_moe_text" : "qwen3_5_text", "tie_word_embeddings",
                                   !qd_gguf_tensor(g, "output.weight", NULL),
                                   "linear_value_head_order", "tiled");
  // The matrices that become MLX affine have 8-bit codes.
  json_t *root =
      qnext ? text
            : json_pack("{s:s,s:[s],s:{s:i,s:i},s:o}", "model_type",
                        moe ? "qwen3_5_moe" : "qwen3_5", "architectures",
                        moe ? "Qwen3_5MoeForConditionalGeneration"
                            : "Qwen3_5ForConditionalGeneration",
                        "quantization", "bits", 8, "group_size", 64, "text_config", text);
  json_t *theta = qd_gguf_json(g, qd_gguf_value(g, "rope.freq_base"));
  json_int_t head = whole(g, "attention.key_length"), rotary = whole(g, "rope.dimension_count");
  int bad = !root || qd_gguf_settings(text, g, settings) ||
            json_object_set_new(text, "num_hidden_layers",
                                json_integer(whole(g, "block_count") -
                                             whole(g, "nextn_predict_layers")));
  if (!bad && theta && head > 0 && rotary > 0)
    bad = json_object_set_new(text, "rope_parameters",
                              json_pack("{s:s,s:O,s:f}", "rope_type", "default", "rope_theta",
                                        theta, "partial_rotary_factor",
                                        (double)rotary / (double)head));
  json_decref(theta);
  if (!bad)
    return root;
  json_decref(root);
  return NULL;
}

#define FAMILY(arch)                                                                                \
  { .architecture = (arch), .names = k_names, .layers = "language_model.model.layers.",              \
    .layer_names = k_layer_names, .draft_layers = "mtp.layers.", .draft_names = k_draft_names,       \
    .config = config }

const qd_gguf_family qd_gguf_qwen35 = FAMILY("qwen35");
const qd_gguf_family qd_gguf_qwen35moe = FAMILY("qwen35moe");
const qd_gguf_family qd_gguf_qwen3next = FAMILY("qwen3next");
#undef FAMILY
