// Qwen4 from GGUF (general.architecture qwen4exp). llama.cpp's converter joins
// projections that read the same input, puts the value heads in another order
// and adds 1 to the norms that are stored around zero.
#include "gguf_model.h"

#include <string.h>

enum { HEADS = QD_GGUF_HEAD_ROWS, LAST_HEADS = QD_GGUF_HEAD_LAST_ROWS, NORM = QD_GGUF_PLUS_ONE,
       AFFINE = QD_GGUF_AFFINE, KERNELS = QD_GGUF_IN_PLACE };

// The engine reads these matrices as an MLX model has them, in 8-bit codes with a
// scale for 64 inputs. The shared expert has one for 128 and the output 6-bit codes.
// Only the experts stay as they are in the file.

static const qd_gguf_name k_names[] = {
    {.from = "token_embd.weight", .to = "language_model.model.embed_tokens.weight",
     .change = AFFINE, .group = 64},
    {.from = "output.weight", .to = "language_model.lm_head.weight",
     .change = AFFINE, .group = 64, .bits = 6},
    {.from = "output_hc_norm.weight", .change = NORM,
     .to = "language_model.model.hyper_connection_mixer.hc_norm.weight"},
    {.from = "output_hc_down.weight",
     .to = "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight",
     .change = AFFINE, .group = 64},
    {.from = "output_hc_up.weight",
     .to = "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight",
     .change = AFFINE, .group = 64},
    {.from = "per_layer_token_embd.weight",
     .to = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight"},
    {0},
};

static const qd_gguf_name k_layer_names[] = {
    // Hyper-connections.
    {.from = "hc_attn_norm.weight", .to = "attn_hyper_connection.hc_norm.weight", .change = NORM},
    {.from = "hc_attn_down_inject.weight", .rows = 256,
     .to = "attn_hyper_connection.input_mix_weight_down.weight", .change = AFFINE, .group = 64},
    {.from = "hc_attn_down_inject.weight", .first = 256, .rows = 4,
     .to = "attn_hyper_connection.block_inject_weight.weight", .change = AFFINE, .group = 64},
    {.from = "hc_attn_up.weight", .to = "attn_hyper_connection.input_mix_weight_up.weight",
     .change = AFFINE, .group = 64},
    {.from = "hc_ffn_norm.weight", .to = "mlp_hyper_connection.hc_norm.weight", .change = NORM},
    {.from = "hc_ffn_down_inject.weight", .rows = 256,
     .to = "mlp_hyper_connection.input_mix_weight_down.weight", .change = AFFINE, .group = 64},
    {.from = "hc_ffn_down_inject.weight", .first = 256, .rows = 4,
     .to = "mlp_hyper_connection.block_inject_weight.weight", .change = AFFINE, .group = 64},
    {.from = "hc_ffn_up.weight", .to = "mlp_hyper_connection.input_mix_weight_up.weight",
     .change = AFFINE, .group = 64},
    // Linear attention.
    {.from = "attn_qkv_gate.weight", .to = "linear_attn.in_proj_qkv.weight", .rows = 8192,
     .change = LAST_HEADS | AFFINE, .group = 64},
    {.from = "attn_qkv_gate.weight", .to = "linear_attn.in_proj_z.weight", .first = 8192,
     .rows = 4096, .change = HEADS | AFFINE, .group = 64},
    {.from = "ssm_beta_alpha.weight", .to = "linear_attn.in_proj_b.weight", .rows = 32,
     .change = HEADS | AFFINE, .group = 64},
    {.from = "ssm_beta_alpha.weight", .to = "linear_attn.in_proj_a.weight", .first = 32, .rows = 32,
     .change = HEADS | AFFINE, .group = 64},
    {.from = "ssm_a", .to = "linear_attn.A_log", .change = HEADS | QD_GGUF_MINUS_EXP},
    {.from = "ssm_dt.bias", .to = "linear_attn.dt_bias", .change = HEADS},
    {.from = "ssm_conv1d.weight", .to = "linear_attn.conv1d.weight",
     .change = LAST_HEADS | QD_GGUF_LAST_AXIS},
    {.from = "ssm_norm.weight", .to = "linear_attn.norm.weight"},
    {.from = "ssm_out.weight", .to = "linear_attn.out_proj.weight",
     .change = QD_GGUF_HEAD_COLUMNS | AFFINE, .group = 64},
    // Full attention.
    {.from = "attn_q.weight", .to = "self_attn.q_proj.weight", .change = AFFINE, .group = 64},
    {.from = "attn_k.weight", .to = "self_attn.k_proj.weight", .change = AFFINE, .group = 64},
    {.from = "attn_v.weight", .to = "self_attn.v_proj.weight", .change = AFFINE, .group = 64},
    {.from = "attn_output.weight", .to = "self_attn.o_proj.weight", .change = AFFINE, .group = 64},
    {.from = "attn_q_norm.weight", .to = "self_attn.q_norm.weight", .change = NORM},
    {.from = "attn_k_norm.weight", .to = "self_attn.k_norm.weight", .change = NORM},
    {.from = "indexer.q_proj.weight", .to = "self_attn.indexer.index_qk_proj.weight",
     .change = AFFINE, .group = 64},
    {.from = "indexer.k_proj.weight", .to = "self_attn.indexer.index_qk_proj.weight",
     .change = AFFINE, .group = 64},
    {.from = "indexer.q_norm.weight", .to = "self_attn.indexer.q_layernorm.weight", .change = NORM},
    {.from = "indexer.k_norm.weight", .to = "self_attn.indexer.k_layernorm.weight", .change = NORM},
    // Experts.
    {.from = "ffn_gate_inp.weight", .to = "mlp.gate.weight"},
    {.from = "ffn_gate_exps.weight", .to = "mlp.switch_mlp.gate_proj.weight", .change = KERNELS},
    {.from = "ffn_up_exps.weight", .to = "mlp.switch_mlp.up_proj.weight", .change = KERNELS},
    {.from = "ffn_down_exps.weight", .to = "mlp.switch_mlp.down_proj.weight", .change = KERNELS},
    {.from = "ffn_gate_inp_shexp.weight", .to = "mlp.shared_expert_gate.weight",
     .change = QD_GGUF_ONE_ROW | AFFINE, .group = 64},
    {.from = "ffn_gate_shexp.weight", .to = "mlp.shared_expert.gate_proj.weight",
     .change = AFFINE, .group = 128},
    {.from = "ffn_up_shexp.weight", .to = "mlp.shared_expert.up_proj.weight",
     .change = AFFINE, .group = 128},
    {.from = "ffn_down_shexp.weight", .to = "mlp.shared_expert.down_proj.weight",
     .change = AFFINE, .group = 128},
    // The n-gram block.
    {.from = "ple_key.weight", .to = "ple.key_proj.weight", .change = AFFINE, .group = 64},
    {.from = "ple_value.weight", .to = "ple.value_proj.weight", .change = AFFINE, .group = 64},
    {.from = "ple_norm_key.weight", .to = "ple.norm_key.weight", .change = NORM},
    {.from = "ple_norm_query.weight", .to = "ple.norm_query.weight", .change = NORM},
    {.from = "ple_norm_conv.weight", .to = "ple.norm_conv.weight", .change = NORM},
    {.from = "ple_conv1d.weight", .to = "ple.conv1d.weight", .change = QD_GGUF_LAST_AXIS},
    {0},
};

// Qwen3.8-Flash-Next (qwen4_exp): hc_lowrank=320, 16 key / 48 value DeltaNet heads.
static const qd_gguf_name k_exp_layer_names[] = {
    {.from = "hc_attn_norm.weight", .to = "attn_hyper_connection.hc_norm.weight", .change = NORM},
    {.from = "hc_attn_down_inject.weight", .rows = 320,
     .to = "attn_hyper_connection.input_mix_weight_down.weight", .change = AFFINE, .group = 64},
    {.from = "hc_attn_down_inject.weight", .first = 320, .rows = 4,
     .to = "attn_hyper_connection.block_inject_weight.weight", .change = AFFINE, .group = 64},
    {.from = "hc_attn_up.weight", .to = "attn_hyper_connection.input_mix_weight_up.weight",
     .change = AFFINE, .group = 64},
    {.from = "hc_ffn_norm.weight", .to = "mlp_hyper_connection.hc_norm.weight", .change = NORM},
    {.from = "hc_ffn_down_inject.weight", .rows = 320,
     .to = "mlp_hyper_connection.input_mix_weight_down.weight", .change = AFFINE, .group = 64},
    {.from = "hc_ffn_down_inject.weight", .first = 320, .rows = 4,
     .to = "mlp_hyper_connection.block_inject_weight.weight", .change = AFFINE, .group = 64},
    {.from = "hc_ffn_up.weight", .to = "mlp_hyper_connection.input_mix_weight_up.weight",
     .change = AFFINE, .group = 64},
    {.from = "attn_qkv_gate.weight", .to = "linear_attn.in_proj_qkv.weight", .rows = 10240,
     .change = LAST_HEADS | AFFINE, .group = 64},
    {.from = "attn_qkv_gate.weight", .to = "linear_attn.in_proj_z.weight", .first = 10240,
     .rows = 6144, .change = HEADS | AFFINE, .group = 64},
    {.from = "ssm_beta_alpha.weight", .to = "linear_attn.in_proj_b.weight", .rows = 48,
     .change = HEADS | AFFINE, .group = 64},
    {.from = "ssm_beta_alpha.weight", .to = "linear_attn.in_proj_a.weight", .first = 48, .rows = 48,
     .change = HEADS | AFFINE, .group = 64},
    {.from = "ssm_a", .to = "linear_attn.A_log", .change = HEADS | QD_GGUF_MINUS_EXP},
    {.from = "ssm_dt.bias", .to = "linear_attn.dt_bias", .change = HEADS},
    {.from = "ssm_conv1d.weight", .to = "linear_attn.conv1d.weight",
     .change = LAST_HEADS | QD_GGUF_LAST_AXIS},
    {.from = "ssm_norm.weight", .to = "linear_attn.norm.weight"},
    {.from = "ssm_out.weight", .to = "linear_attn.out_proj.weight",
     .change = QD_GGUF_HEAD_COLUMNS | AFFINE, .group = 64},
    {.from = "attn_q.weight", .to = "self_attn.q_proj.weight", .change = AFFINE, .group = 64},
    {.from = "attn_k.weight", .to = "self_attn.k_proj.weight", .change = AFFINE, .group = 64},
    {.from = "attn_v.weight", .to = "self_attn.v_proj.weight", .change = AFFINE, .group = 64},
    {.from = "attn_output.weight", .to = "self_attn.o_proj.weight", .change = AFFINE, .group = 64},
    {.from = "attn_q_norm.weight", .to = "self_attn.q_norm.weight", .change = NORM},
    {.from = "attn_k_norm.weight", .to = "self_attn.k_norm.weight", .change = NORM},
    {.from = "indexer.q_proj.weight", .to = "self_attn.indexer.index_qk_proj.weight",
     .change = AFFINE, .group = 64},
    {.from = "indexer.k_proj.weight", .to = "self_attn.indexer.index_qk_proj.weight",
     .change = AFFINE, .group = 64},
    {.from = "indexer.q_norm.weight", .to = "self_attn.indexer.q_layernorm.weight", .change = NORM},
    {.from = "indexer.k_norm.weight", .to = "self_attn.indexer.k_layernorm.weight", .change = NORM},
    {.from = "ffn_gate_inp.weight", .to = "mlp.gate.weight"},
    {.from = "ffn_gate_exps.weight", .to = "mlp.switch_mlp.gate_proj.weight", .change = KERNELS},
    {.from = "ffn_up_exps.weight", .to = "mlp.switch_mlp.up_proj.weight", .change = KERNELS},
    {.from = "ffn_down_exps.weight", .to = "mlp.switch_mlp.down_proj.weight", .change = KERNELS},
    {.from = "ffn_gate_inp_shexp.weight", .to = "mlp.shared_expert_gate.weight",
     .change = QD_GGUF_ONE_ROW | AFFINE, .group = 64},
    {.from = "ffn_gate_shexp.weight", .to = "mlp.shared_expert.gate_proj.weight",
     .change = AFFINE, .group = 64},
    {.from = "ffn_up_shexp.weight", .to = "mlp.shared_expert.up_proj.weight",
     .change = AFFINE, .group = 64},
    {.from = "ffn_down_shexp.weight", .to = "mlp.shared_expert.down_proj.weight",
     .change = AFFINE, .group = 64},
    {.from = "ple_key.weight", .to = "ple.key_proj.weight", .change = AFFINE, .group = 64},
    {.from = "ple_value.weight", .to = "ple.value_proj.weight", .change = AFFINE, .group = 64},
    {.from = "ple_norm_key.weight", .to = "ple.norm_key.weight", .change = NORM},
    {.from = "ple_norm_query.weight", .to = "ple.norm_query.weight", .change = NORM},
    {.from = "ple_norm_conv.weight", .to = "ple.norm_conv.weight", .change = NORM},
    {.from = "ple_conv1d.weight", .to = "ple.conv1d.weight", .change = QD_GGUF_LAST_AXIS},
    {0},
};

static int is_qwen4_exp(const qg_file *g) {
  const qg_kv *h = qd_gguf_value(g, "embedding_length");
  const qg_kv *lr = qd_gguf_value(g, "hyper_connection.low_rank");
  return (h && h->type == QG_META_UINT32 && h->val.u64 == 2560) ||
         (lr && lr->type == QG_META_UINT32 && lr->val.u64 == 320);
}

static const qd_gguf_name *layer_names_for(const qg_file *g) {
  return is_qwen4_exp(g) ? k_exp_layer_names : k_layer_names;
}

static const qd_gguf_name k_draft_names[] = {
    {.from = "nextn.eh_proj.weight", .to = "mtp.fc_embedding.weight",
     .change = QD_GGUF_LEFT | AFFINE, .group = 64},
    {.from = "nextn.eh_proj.weight", .to = "mtp.fc_hidden.weight",
     .change = QD_GGUF_RIGHT | AFFINE, .group = 64},
    {.from = "nextn.enorm.weight", .to = "mtp.pre_fc_norm_embedding.weight", .change = NORM},
    {.from = "nextn.hnorm.weight", .to = "mtp.pre_fc_norm_hidden.weight", .change = NORM},
    {.from = "nextn.hc_head_norm.weight", .to = "mtp.hyper_connection_mixer.hc_norm.weight",
     .change = NORM},
    {.from = "nextn.hc_head_down.weight",
     .to = "mtp.hyper_connection_mixer.input_mix_weight_down.weight", .change = AFFINE, .group = 64},
    {.from = "nextn.hc_head_up.weight",
     .to = "mtp.hyper_connection_mixer.input_mix_weight_up.weight", .change = AFFINE, .group = 64},
    {0},
};

typedef struct {
  json_t *types;
  json_int_t layers;
} layer_types;

static int add_layer_type(void *context, uint64_t i, const qg_kv *recurrent) {
  layer_types *t = context;
  return (json_int_t)i < t->layers &&
         json_array_append_new(t->types, json_string(recurrent->val.u64 ? "linear_attention"
                                                                        : "full_attention"));
}

static json_int_t largest(const json_t *list) {
  json_int_t most = 0;
  size_t i;
  const json_t *v;
  json_array_foreach(list, i, v) if (json_integer_value(v) > most) most = json_integer_value(v);
  return most;
}

// config.json counts the n-gram layers from 1. GGUF joins the parts of their table.
static int add_ple_layers(json_t *text, const qg_file *g) {
  json_t *layers = qd_gguf_json(g, qd_gguf_value(g, "ple.layers")), *v;
  size_t i;
  json_array_foreach(layers, i, v) json_integer_set(v, json_integer_value(v) + 1);
  return layers && (json_object_set_new(text, "ple_layer_ids", layers) ||
                    json_object_set_new(text, "split_ngram_parts", json_integer(1)));
}

static json_t *config(const qg_file *g) {
  static const qd_gguf_setting settings[] = {
      {"embedding_length", "hidden_size"},
      {"context_length", "max_position_embeddings"},
      {"attention.head_count", "num_attention_heads"},
      {"attention.head_count_kv", "num_key_value_heads"},
      {"attention.key_length", "head_dim"},
      {"attention.layer_norm_rms_epsilon", "rms_norm_eps"},
      {"expert_count", "num_experts"},
      {"expert_used_count", "num_experts_per_tok"},
      {"expert_feed_forward_length", "moe_intermediate_size"},
      {"expert_shared_feed_forward_length", "shared_expert_intermediate_size"},
      {"ssm.conv_kernel", "linear_conv_kernel_dim"},
      {"ssm.state_size", "linear_key_head_dim"},
      {"ssm.state_size", "linear_value_head_dim"},
      {"ssm.group_count", "linear_num_key_heads"},
      {"ssm.time_step_rank", "linear_num_value_heads"},
      {"hyper_connection.count", "hc_count"},
      {"hyper_connection.low_rank", "hc_lowrank"},
      {"attention.indexer.head_count", "indexer_n_heads"},
      {"attention.indexer.key_length", "indexer_head_dim"},
      {"attention.indexer.top_k", "indexer_budget"},
      {"ple.ngram_size", "ngram_size"},
      {"ple.heads_per_ngram", "heads_per_ngram"},
      {"ple.conv_kernel", "ple_conv_kernel_size"},
      {"ple.layer_multipliers", "layer_multipliers"},
      {"ple.head_vocab_sizes", "ngram_heads_vocab_sizes"},
      {"ple.head_offsets", "ngram_heads_offsets"},
      {"ple.eos_token_id", "eos_token_id"}, // ends an n-gram; replies end at the tokenizer's
      {"nextn_predict_layers", "mtp_num_hidden_layers"},
      {0},
  };
  int exp = is_qwen4_exp(g);
  json_t *text = json_pack("{s:s,s:b}", "model_type", exp ? "qwen4_exp_text" : "qwen4_moe_text",
                           "tie_word_embeddings", !qd_gguf_tensor(g, "output.weight", NULL));
  json_t *root = json_pack("{s:s,s:[s],s:o}", "model_type", exp ? "qwen4_exp" : "qwen4_moe",
                           "architectures",
                           exp ? "Qwen4ExpForConditionalGeneration"
                               : "Qwen4MoeForConditionalGeneration",
                           "text_config", text);
  if (!root || qd_gguf_settings(text, g, settings) || add_ple_layers(text, g))
    goto fail;

  json_t *blocks = qd_gguf_json(g, qd_gguf_value(g, "block_count"));
  layer_types t = {json_array(), json_integer_value(blocks) -
                                     json_integer_value(json_object_get(text, "mtp_num_hidden_layers"))};
  json_decref(blocks);
  int bad = json_object_set_new(text, "num_hidden_layers", json_integer(t.layers)) ||
            json_object_set_new(text, "layer_types", t.types) ||
            qg_each(g, qd_gguf_value(g, "attention.recurrent_layers"), add_layer_type, &t) < 0;

  // Layers without an index have ratio 0.
  json_t *ratios = qd_gguf_json(g, qd_gguf_value(g, "attention.compress_ratios"));
  bad |= json_object_set_new(text, "indexer_compress_ratio", json_integer(largest(ratios)));
  json_decref(ratios);

  // The n-gram heads are as wide as a row of their table.
  json_t *row = qd_gguf_json(g, qd_gguf_value(g, "embedding_length_per_layer_input"));
  json_t *sizes = qd_gguf_json(g, qd_gguf_value(g, "ple.head_vocab_sizes"));
  if (row && sizes)
    bad |= json_object_set_new(
        text, "ple_embed_dim",
        json_integer(json_integer_value(row) * (json_int_t)json_array_size(sizes)));
  json_decref(row);
  json_decref(sizes);

  json_t *rotary = qd_gguf_json(g, qd_gguf_value(g, "rope.dimension_count"));
  json_t *theta = qd_gguf_json(g, qd_gguf_value(g, "rope.freq_base"));
  double head = json_number_value(json_object_get(text, "head_dim"));
  if (rotary && theta && head > 0)
    bad |= json_object_set_new(
        text, "rope_parameters",
        json_pack("{s:s,s:O,s:f}", "rope_type", "default", "rope_theta", theta,
                  "partial_rotary_factor", json_number_value(rotary) / head));
  json_decref(rotary);
  json_decref(theta);
  if (!bad)
    return root;
fail:
  json_decref(root);
  return NULL;
}

const qd_gguf_family qd_gguf_qwen4 = {
    .architecture = "qwen4exp",
    .names = k_names,
    .layers = "language_model.model.layers.",
    .layer_names = k_layer_names,
    .layer_names_for = layer_names_for,
    .draft_layers = "mtp.layers.",
    .draft_names = k_draft_names,
    .config = config,
};
