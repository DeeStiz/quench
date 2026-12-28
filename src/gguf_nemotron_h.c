// Nemotron-H MoE from GGUF (nemotron_h_moe: Nano 30B, Bolt 74B, Super 120B).
// Maps packed GGML tensors (including NVFP4) in place and reconstructs the
// hybrid block pattern and per-layer MoE widths from GGUF metadata arrays.
#include "gguf_model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { KERNELS = QD_GGUF_IN_PLACE };

static const qd_gguf_name k_names[] = {
    {.from = "token_embd.weight", .to = "backbone.embeddings.weight", .change = KERNELS},
    {.from = "output_norm.weight", .to = "backbone.norm_f.weight"},
    {.from = "output.weight", .to = "lm_head.weight", .change = KERNELS},
    {0},
};

static const qd_gguf_name k_layer_names[] = {
    {.from = "attn_norm.weight", .to = "norm.weight"},
    // Mamba-2
    {.from = "ssm_in.weight", .to = "mixer.in_proj.weight", .change = KERNELS},
    {.from = "ssm_out.weight", .to = "mixer.out_proj.weight", .change = KERNELS},
    {.from = "ssm_conv1d.weight", .to = "mixer.conv1d.weight", .change = QD_GGUF_LAST_AXIS},
    {.from = "ssm_conv1d.bias", .to = "mixer.conv1d.bias"},
    {.from = "ssm_a", .to = "mixer.A_log", .change = QD_GGUF_MINUS_EXP},
    {.from = "ssm_d", .to = "mixer.D"},
    {.from = "ssm_dt.bias", .to = "mixer.dt_bias"},
    {.from = "ssm_norm.weight", .to = "mixer.norm.weight"},
    // NoPE GQA attention
    {.from = "attn_q.weight", .to = "mixer.q_proj.weight", .change = KERNELS},
    {.from = "attn_k.weight", .to = "mixer.k_proj.weight", .change = KERNELS},
    {.from = "attn_v.weight", .to = "mixer.v_proj.weight", .change = KERNELS},
    {.from = "attn_output.weight", .to = "mixer.o_proj.weight", .change = KERNELS},
    // ReLU^2 MoE (standard or LatentMoE)
    {.from = "ffn_gate_inp.weight", .to = "mixer.gate.weight"},
    {.from = "ffn_exp_probs_b.bias", .to = "mixer.gate.e_score_correction_bias",
     .change = QD_GGUF_F32},
    {.from = "ffn_latent_down.weight", .to = "mixer.fc1_latent_proj.weight", .change = KERNELS},
    {.from = "ffn_latent_up.weight", .to = "mixer.fc2_latent_proj.weight", .change = KERNELS},
    {.from = "ffn_up_exps.weight", .to = "mixer.switch_mlp.fc1.weight", .change = KERNELS},
    {.from = "ffn_down_exps.weight", .to = "mixer.switch_mlp.fc2.weight", .change = KERNELS},
    {.from = "ffn_up_shexp.weight", .to = "mixer.shared_experts.up_proj.weight", .change = KERNELS},
    {.from = "ffn_down_shexp.weight", .to = "mixer.shared_experts.down_proj.weight",
     .change = KERNELS},
    {0},
};

// Appended NextN/MTP layers (if present) are skipped by the backbone loader.
static const qd_gguf_name k_draft_names[] = {
    {.from = "nextn.eh_proj.weight", .to = "mtp.eh_proj.weight", .change = KERNELS},
    {.from = "nextn.enorm.weight", .to = "mtp.enorm.weight"},
    {.from = "nextn.hnorm.weight", .to = "mtp.hnorm.weight"},
    {.from = "nextn.shared_head_norm.weight", .to = "mtp.shared_head_norm.weight"},
    {.from = "nextn.final_norm.weight", .to = "mtp.final_norm.weight"},
    {0},
};

typedef struct {
  int64_t *values;
  uint32_t limit, count;
} u32_list;

static int read_int_item(void *context, uint64_t index, const qg_kv *v) {
  u32_list *l = context;
  if (index >= l->limit)
    return 0;
  int64_t x = 0;
  if (v->type == QG_META_UINT8 || v->type == QG_META_UINT16 || v->type == QG_META_UINT32 ||
      v->type == QG_META_UINT64)
    x = (int64_t)v->val.u64;
  else if (v->type == QG_META_INT8 || v->type == QG_META_INT16 || v->type == QG_META_INT32 ||
           v->type == QG_META_INT64)
    x = v->val.i64;
  else
    return -1;
  l->values[index] = x;
  if (index + 1u > l->count)
    l->count = (uint32_t)(index + 1u);
  return 0;
}

// Read either a scalar integer or a per-layer array into out[0..layers-1].
// Returns 1 if found, 0 if absent, -1 on error.
static int read_layer_ints(const qg_file *g, const char *key, uint32_t layers, int64_t *out,
                           int *is_array) {
  const qg_kv *kv = qd_gguf_value(g, key);
  if (!kv)
    return 0;
  if (kv->type == QG_META_ARRAY) {
    u32_list list = {.values = out, .limit = layers};
    if (qg_each(g, kv, read_int_item, &list) < 0 || list.count < layers)
      return -1;
    if (is_array)
      *is_array = 1;
    return 1;
  }
  json_t *v = qd_gguf_json(g, kv);
  int ok = json_is_integer(v);
  int64_t val = ok ? json_integer_value(v) : 0;
  json_decref(v);
  if (!ok)
    return -1;
  for (uint32_t i = 0; i < layers; ++i)
    out[i] = val;
  if (is_array)
    *is_array = 0;
  return 1;
}

static int64_t first_positive(const int64_t *arr, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i)
    if (arr[i] > 0)
      return arr[i];
  return 0;
}

static int64_t max_value(const int64_t *arr, uint32_t n) {
  int64_t m = 0;
  for (uint32_t i = 0; i < n; ++i)
    if (arr[i] > m)
      m = arr[i];
  return m;
}

static int set_int_array(json_t *obj, const char *key, const int64_t *arr, uint32_t n) {
  json_t *a = json_array();
  if (!a)
    return -1;
  for (uint32_t i = 0; i < n; ++i)
    if (json_array_append_new(a, json_integer((json_int_t)arr[i]))) {
      json_decref(a);
      return -1;
    }
  return json_object_set_new(obj, key, a);
}

static int64_t whole(const qg_file *g, const char *key) {
  json_t *v = qd_gguf_json(g, qd_gguf_value(g, key));
  int64_t n = json_is_integer(v) ? json_integer_value(v) : 0;
  json_decref(v);
  return n;
}

static json_t *config(const qg_file *g) {
  int64_t total_blocks = whole(g, "block_count");
  int64_t drafts = whole(g, "nextn_predict_layers");
  if (total_blocks <= drafts || total_blocks - drafts > 256)
    return NULL;
  uint32_t layers = (uint32_t)(total_blocks - drafts);
  int64_t heads[256] = {0}, kv_heads[256] = {0}, ffn[256] = {0};
  int64_t exp_ff[256] = {0}, topk[256] = {0}, layer_e[256] = {0};
  int exp_ff_arr = 0, topk_arr = 0;
  if (read_layer_ints(g, "attention.head_count", layers, heads, NULL) <= 0 ||
      read_layer_ints(g, "attention.head_count_kv", layers, kv_heads, NULL) <= 0 ||
      read_layer_ints(g, "feed_forward_length", layers, ffn, NULL) <= 0 ||
      read_layer_ints(g, "expert_used_count", layers, topk, &topk_arr) <= 0)
    return NULL;
  int has_exp_ff = read_layer_ints(g, "expert_feed_forward_length", layers, exp_ff, &exp_ff_arr);
  if (has_exp_ff < 0)
    return NULL;

  int64_t n_experts = whole(g, "expert_count");
  int64_t inner = whole(g, "ssm.inner_size");
  int64_t m_heads = whole(g, "ssm.time_step_rank");
  int64_t m_head_dim = m_heads > 0 ? inner / m_heads : 0;
  char pattern[257];
  int e_varies = 0;
  for (uint32_t i = 0; i < layers; ++i) {
    if (kv_heads[i] == 0 && ffn[i] == 0) {
      pattern[i] = 'M';
    } else if (ffn[i] == 0) {
      pattern[i] = '*';
    } else {
      pattern[i] = 'E';
      if (!has_exp_ff && topk[i] > 0)
        exp_ff[i] = ffn[i] / topk[i];
      char name[64];
      uint64_t rows = 0;
      snprintf(name, sizeof name, "blk.%u.ffn_gate_inp.weight", i);
      layer_e[i] = qd_gguf_tensor(g, name, &rows) && rows ? (int64_t)rows : n_experts;
      if (layer_e[i] != n_experts)
        e_varies = 1;
    }
  }
  pattern[layers] = 0;

  static const qd_gguf_setting settings[] = {
      {"embedding_length", "hidden_size"},
      {"context_length", "max_position_embeddings"},
      {"attention.key_length", "head_dim"},
      {"ssm.conv_kernel", "conv_kernel"},
      {"ssm.state_size", "ssm_state_size"},
      {"ssm.time_step_rank", "mamba_num_heads"},
      {"ssm.group_count", "n_groups"},
      {"expert_count", "n_routed_experts"},
      {"expert_shared_feed_forward_length", "moe_shared_expert_intermediate_size"},
      {"expert_shared_count", "n_shared_experts"},
      {"expert_weights_norm", "norm_topk_prob"},
      {"expert_weights_scale", "routed_scaling_factor"},
      {"moe_latent_size", "moe_latent_size"},
      {"nextn_predict_layers", "num_nextn_predict_layers"},
      {0},
  };
  json_t *c = json_pack(
      "{s:s,s:s,s:i,s:i,s:i,s:i,s:i,s:b,s:b,s:b,s:b,s:b,s:b,s:f}", "model_type", "nemotron_h",
      "hybrid_override_pattern", pattern, "num_hidden_layers", (int)layers, "num_attention_heads",
      (int)first_positive(heads, layers), "num_key_value_heads",
      (int)first_positive(kv_heads, layers), "mamba_head_dim", (int)m_head_dim, "n_shared_experts",
      1, "norm_topk_prob", 1, "use_conv_bias", 1, "attention_bias", 0, "mlp_bias", 0, "use_bias", 0,
      "mamba_proj_bias", 0, "routed_scaling_factor", 1.0);
  if (!c || qd_gguf_settings(c, g, settings))
    goto fail;
  const qg_kv *eps = qd_gguf_value(g, "attention.layer_norm_rms_epsilon");
  if (!eps)
    eps = qd_gguf_value(g, "attention.layer_norm_epsilon");
  if (!eps || json_object_set_new(c, "layer_norm_epsilon", qd_gguf_json(g, eps)))
    goto fail;
  if (json_object_set_new(c, "num_experts_per_tok", json_integer(max_value(topk, layers))) ||
      json_object_set_new(c, "moe_intermediate_size", json_integer(max_value(exp_ff, layers))))
    goto fail;
  if ((topk_arr && set_int_array(c, "layer_top_k", topk, layers)) ||
      (exp_ff_arr && set_int_array(c, "layer_moe_intermediate_size", exp_ff, layers)) ||
      (e_varies && set_int_array(c, "layer_experts", layer_e, layers)))
    goto fail;
  return c;
fail:
  json_decref(c);
  return NULL;
}

const qd_gguf_family qd_gguf_nemotron_h_moe = {
    .architecture = "nemotron_h_moe",
    .names = k_names,
    .layers = "backbone.layers.",
    .layer_names = k_layer_names,
    .draft_layers = "mtp.layers.",
    .draft_names = k_draft_names,
    .config = config,
};
