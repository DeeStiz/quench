// Inkling-2-Mini from GGUF (inkling2_loop). llama.cpp's converter joins the gate and
// up matrices of an expert, gate first, transposes the relative positions and, in
// full attention layers, the fixed part of the convolutions, and gives each looped
// layer its own message queries.
#include "gguf_model.h"

#define TEXT "language_model.model."

// The engine reads these packed, or in BF16 when they aren't.
#define WEIGHTS .change = QD_GGUF_IN_PLACE
#define EXPERTS(half) .change = QD_GGUF_IN_PLACE | (half)
#define F32 .change = QD_GGUF_F32

static const qd_gguf_name k_names[] = {
    {.from = "token_embd.weight", .to = TEXT "embed_tokens.weight", WEIGHTS},
    {.from = "token_embd_norm.weight", .to = TEXT "embed_norm.weight"},
    {.from = "output_res_query.weight", .to = TEXT "final_input.query", F32},
    {.from = "output_norm.weight", .to = TEXT "norm.weight"},
    {.from = "output.weight", .to = "language_model.lm_head.weight", WEIGHTS},
    {0},
};

// Only full attention layers compute a part of their convolutions from the input.
#define SCONV(k)                                                                                   \
  {.from = "attn_" k "_conv.weight", .to = "self_attn." k "_sconv.conv.weight",                    \
   .without = "attn_" k "_conv_proj.weight"},                                                      \
  {.from = "attn_" k "_conv.weight", .to = "self_attn." k "_sconv.static_weight",                  \
   .change = QD_GGUF_TRANSPOSED | QD_GGUF_REVERSED, .with = "attn_" k "_conv_proj.weight"},        \
  {.from = "attn_" k "_conv_proj.weight", .to = "self_attn." k "_sconv.weight_proj.weight"}
#define CONTROLLER(from_, to_)                                                                     \
  {.from = "loop_" from_ "_ctrl_down.weight", .to = "controllers." to_ ".down_weight"},            \
  {.from = "loop_" from_ "_ctrl_forget.weight", .to = "controllers." to_ ".forget_weight"},        \
  {.from = "loop_" from_ "_ctrl_gain.weight", .to = "controllers." to_ ".gain_weight"}

static const qd_gguf_name k_layer_names[] = {
    {.from = "attn_norm.weight", .to = "input_layernorm.weight"},
    {.from = "attn_q_inp_norm.weight", .to = "q_input_layernorm.weight"},
    {.from = "attn_k_inp_norm.weight", .to = "k_input_layernorm.weight"},
    {.from = "attn_v_inp_norm.weight", .to = "v_input_layernorm.weight"},
    {.from = "ffn_norm.weight", .to = "post_attention_layernorm.weight"},
    {.from = "attn_res_query.weight", .to = "attention_input.query", F32},
    {.from = "ffn_res_query.weight", .to = "mlp_input.query", F32},
    {.from = "attn_q.weight", .to = "self_attn.q_proj.weight", WEIGHTS},
    {.from = "attn_k.weight", .to = "self_attn.k_proj.weight", WEIGHTS},
    {.from = "attn_v.weight", .to = "self_attn.v_proj.weight", WEIGHTS},
    {.from = "attn_gate.weight", .to = "self_attn.gate_proj.weight", WEIGHTS},
    {.from = "attn_output.weight", .to = "self_attn.o_proj.weight", WEIGHTS},
    {.from = "attn_rel.weight", .to = "self_attn.r_proj.weight", WEIGHTS},
    {.from = "attn_sink_proj.weight", .to = "self_attn.sink_proj.weight"},
    {.from = "attn_q_clip.weight", .to = "self_attn.q_scale"},
    {.from = "attn_rel_clip.weight", .to = "self_attn.rel_scale"},
    {.from = "attn_rel_bias.weight", .to = "self_attn.rel_proj", .change = QD_GGUF_TRANSPOSED},
    SCONV("k"),
    SCONV("v"),
    {.from = "attn_post_conv.weight", .to = "attn_sconv.conv.weight"},
    {.from = "ffn_post_conv.weight", .to = "mlp_sconv.conv.weight"},
    CONTROLLER("q", "attn"),
    CONTROLLER("k", "k"),
    CONTROLLER("v", "v"),
    CONTROLLER("ffn", "mlp"),
    {.from = "loop_msg_query.weight", .to = "message_queries", F32},
    {.from = "ffn_gate_inp.weight", .to = "mlp.gate_weight"},
    {.from = "exp_probs_b.bias", .to = "mlp.e_score_correction_bias", F32},
    {.from = "ffn_gate_up_exps.weight", .to = "mlp.switch_mlp.gate_proj.weight",
     EXPERTS(QD_GGUF_LEFT)},
    {.from = "ffn_gate_up_exps.weight", .to = "mlp.switch_mlp.up_proj.weight",
     EXPERTS(QD_GGUF_RIGHT)},
    {.from = "ffn_down_exps.weight", .to = "mlp.switch_mlp.down_proj.weight", EXPERTS(0)},
    // One factor per expert for both gate and up.
    {.from = "ffn_gate_up_exps.scale", .to = "mlp.switch_mlp.gate_proj.weight_scale_2", F32},
    {.from = "ffn_down_exps.scale", .to = "mlp.switch_mlp.down_proj.weight_scale_2", F32},
    {0},
};

// The heads of every layer, which are all the same. -1 when they aren't.
static int same(void *first, uint64_t i, const qg_kv *value) {
  json_int_t *n = first;
  if (!i)
    *n = (json_int_t)value->val.u64;
  return (json_int_t)value->val.u64 == *n ? 0 : -1;
}

static int set_heads(json_t *text, const qg_file *g, const char *key, const char *name) {
  const qg_kv *kv = qd_gguf_value(g, key);
  json_int_t n = kv && kv->type != QG_META_ARRAY ? (json_int_t)kv->val.u64 : 0;
  // What differs is left out, and the engine refuses it.
  if (kv && kv->type == QG_META_ARRAY && qg_each(g, kv, same, &n))
    return 0;
  return json_object_set_new(text, name, json_integer(n));
}

static int add_local(void *ids, uint64_t i, const qg_kv *sliding) {
  return sliding->val.u64 ? json_array_append_new(ids, json_integer((json_int_t)i)) : 0;
}

static json_t *config(const qg_file *g) {
  static const qd_gguf_setting settings[] = {
      {"embedding_length", "hidden_size"},
      {"block_count", "num_hidden_layers"},
      {"context_length", "model_max_length"},
      {"vocab_size_unpadded", "unpadded_vocab_size"},
      {"attention.key_length", "head_dim"},
      {"attention.layer_norm_rms_epsilon", "rms_norm_eps"},
      {"attention.sliding_window", "sliding_window_size"},
      {"attention.relative_length", "d_rel"},
      {"attention.relative_extent", "rel_extent"},
      {"attention.qk_clip", "qk_l2_clip_threshold"},
      {"attention.relative_clip", "rel_l2_clip_threshold"},
      {"attention.log_scale_floor", "log_scaling_n_floor"},
      {"attention.log_scale_alpha", "log_scaling_alpha"},
      {"shortconv.l_cache", "sconv_kernel_size"},
      {"expert_count", "n_routed_experts"},
      {"expert_used_count", "num_experts_per_tok"},
      {"expert_feed_forward_length", "intermediate_size"},
      {"expert_weights_scale", "route_scale"},
      {"activation.situ_beta", "mlp_gate_softcap"},
      {"activation.situ_linear_beta", "mlp_up_softcap"},
      {"attn_res.block_size", "n_layers_per_attn_res_block"},
      {"final_logit_softcapping", "final_logit_softcapping"},
      {0},
  };
  static const qd_gguf_setting loops[] = {
      {"loop.start", "core_start"},
      {"loop.end", "core_end"},
      {"loop.count", "num_passes"},
      {"loop.gate_rank", "gate_rank"},
      {"loop.varying", "is_varloop"},
      {0},
  };
  json_t *local = json_array(), *loop = json_object();
  json_t *text = json_pack("{s:s,s:o,s:o}", "model_type", "inkling2_loop_text", "local_layer_ids",
                           local, "loop_config", loop);
  json_t *root = json_pack("{s:s,s:[s],s:o}", "model_type", "inkling2_loop", "architectures",
                           "Inkling2LoopForConditionalGeneration", "text_config", text);
  if (root && !qd_gguf_settings(text, g, settings) && !qd_gguf_settings(loop, g, loops) &&
      !set_heads(text, g, "attention.head_count", "num_attention_heads") &&
      !set_heads(text, g, "attention.head_count_kv", "num_key_value_heads") &&
      !qg_each(g, qd_gguf_value(g, "attention.sliding_window_pattern"), add_local, local))
    return root;
  json_decref(root);
  return NULL;
}

const qd_gguf_family qd_gguf_inkling2 = {
    .architecture = "inkling2_loop",
    .names = k_names,
    .layers = TEXT "layers.",
    .layer_names = k_layer_names,
    .config = config,
};
