// NemoChonk Nano from GGUF. The text engine reads the converted checkpoint's
// names, here under block numbers. The file holds one tensor for each direction
// of all the experts of a layer, with a separate packed type for each.
#include "gguf_model.h"

#define MAP(src, dst, flags) {.from = src, .to = dst, .change = flags}
#define PACK(src, dst) MAP(src ".weight", dst ".weight", QD_GGUF_IN_PLACE)
#define CONNECTION(src, dst)                                                         \
  MAP("hc_" src "_read.weight", dst "_connection.reader.read_logit",                  \
      QD_GGUF_F32 | QD_GGUF_READ),                                                   \
  MAP("hc_" src "_write.weight", dst "_connection.writer.write_logit",                \
      QD_GGUF_F32 | QD_GGUF_WRITE),                                                  \
  MAP("hc_" src "_mix.weight", dst "_connection.writer.discount.retention_logit",     \
      QD_GGUF_F32 | QD_GGUF_MIX)

static const qd_gguf_name names[] = {
    MAP("token_embd.weight", "tok_embeddings.weight", 0),
    MAP("output_norm.weight", "norm.weight", 0),
    PACK("output", "output"),
    MAP("hc_head_read.weight", "wide_residual_readout.read_logit", QD_GGUF_F32 | QD_GGUF_READ),
    {0},
};

static const qd_gguf_name layer_names[] = {
    CONNECTION("attn", "attention"),
    CONNECTION("ffn", "ffn"),
    MAP("attn_norm.weight", "attention_norm.weight", 0),
    PACK("attn_q", "attention.wq"),
    MAP("attn_k.weight", "attention.wk.weight", QD_GGUF_IN_PLACE | QD_GGUF_GDP_ROWS),
    MAP("attn_v.weight", "attention.wv.weight", QD_GGUF_IN_PLACE | QD_GGUF_GDP_ROWS),
    PACK("attn_output", "attention.wo"),
    PACK("attn_gate", "attention.wo_gate"),
    MAP("ssm_conv1d.weight", "attention.conv_w", QD_GGUF_GDP_CONV),
    MAP("ssm_alpha.weight", "attention.w_decay.weight", 0),
    MAP("ssm_beta.weight", "attention.w_beta.weight", QD_GGUF_GDP_ROWS),
    MAP("ssm_a.weight", "attention.decay.A_log", QD_GGUF_F32 | QD_GGUF_MINUS_EXP),
    MAP("ssm_dt.bias", "attention.decay.dt_bias", QD_GGUF_F32),
    MAP("ssm_norm.weight", "attention.o_norm.weight", 0),
    MAP("indexer.attn_q_b.weight", "attention.indexer.wq_b.weight", 0),
    MAP("indexer.attn_k.weight", "attention.indexer.wk.weight", 0),
    MAP("indexer.proj.weight", "attention.indexer.weights_proj.weight", 0),
    MAP("indexer.q_norm.weight", "attention.indexer.q_input_norm.weight", 0),
    MAP("indexer.q_norm.bias", "attention.indexer.q_input_norm.bias", 0),
    MAP("indexer.k_norm.weight", "attention.indexer.k_norm.weight", 0),
    MAP("indexer.k_norm.bias", "attention.indexer.k_norm.bias", 0),
    MAP("ffn_norm.weight", "ffn_norm.weight", 0),
    PACK("ffn_up", "ffn.ffn.w1"),
    PACK("ffn_down", "ffn.ffn.w2"),
    MAP("ffn_gate_inp.weight", "gate.weight", 0),
    MAP("exp_probs_b.bias", "router_biases", QD_GGUF_F32),
    PACK("ffn_latent_down", "routed_expert_down_proj"),
    PACK("ffn_latent_up", "routed_expert_up_proj"),
    MAP("ffn_routed_norm.weight", "routed_expert_norm.weight", 0),
    MAP("ffn_pre_exp_norm.weight", "shortcut_moe_pre_norm.weight", 0),
    MAP("hc_moe_read.weight", "shortcut_moe_reader.read_logit", QD_GGUF_F32 | QD_GGUF_READ),
    PACK("ffn_up_shexp", "shared_experts.w1"),
    PACK("ffn_down_shexp", "shared_experts.w2"),
    PACK("ffn_up_exps", "experts.w1"),
    PACK("ffn_down_exps", "experts.w2"),
    {0},
};

static json_t *config(const qg_file *g) {
  static const char *const keys[] = {
      "block_count", "context_length", "embedding_length", "vocab_size", "feed_forward_length",
      "attention.head_count", "attention.head_count_kv", "attention.key_length",
      "attention.value_length", "attention.layer_norm_rms_epsilon", "attention.layer_norm_epsilon",
      "attention.indexer.head_count", "attention.indexer.key_length", "attention.indexer.top_k",
      "ssm.conv_kernel", "ssm.group_count", "ssm.state_size", "ssm.time_step_rank",
      "ssm.inner_size", "ssm.decay_min", "hyper_connection.count", "expert_count",
      "expert_used_count", "expert_shared_count", "expert_feed_forward_length",
      "expert_weights_scale", "expert_weights_norm", "expert_gating_func", "moe_latent_size",
      "router_bias_space", NULL};
  json_t *settings = json_object();
  for (int i = 0; settings && keys[i]; ++i) {
    const qg_kv *kv = qd_gguf_value(g, keys[i]);
    if (kv && (kv->array_len > 128 ||
               json_object_set_new(settings, keys[i], qd_gguf_json(g, kv)))) {
      json_decref(settings);
      return NULL;
    }
  }
  json_t *root = json_pack("{s:s,s:o}", "model_type", "mistral_large5", "nemochonk_gguf", settings);
  if (!root)
    return NULL;
  json_t *context = json_object_get(settings, "context_length");
  if (context && json_object_set(root, "max_position_embeddings", context)) {
    json_decref(root);
    return NULL;
  }
  return root;
}

const qd_gguf_family qd_gguf_nemochonk = {
    .architecture = "nemochonk", .names = names, .layer_names = layer_names,
    .layers = "layers.", .config = config,
};
