// Portable unit tests for Qwen4-Exp (Qwen3.8-Flash-Next): config validation,
// 2560-wide PLE table reading (head_dim=160), 2560-wide qwen4exp GGUF tensor
// mapping, and full 48-layer graph building (dense + QSA sparse, BF16 + NVFP4
// KV, 512 experts top-10 with SSD split cuts). No model, no GPU.
#include "gguf_writer.h"

#include "../src/checkpoint.h"
#include "../src/engine.h"
#include "../src/gguf_model.h"
#include "../src/ple_layout.h"
#include "../src/qwen4_exp_graph.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
  uint32_t calls;
  uint64_t bytes;
} counter;

static int count_buf(void *ctx, uint64_t bytes) {
  counter *c = ctx;
  c->bytes += bytes;
  return 100 + (int)c->calls++;
}

static void write_file(const char *path, const char *text) {
  FILE *f = fopen(path, "wb");
  assert(f && fwrite(text, 1, strlen(text), f) == strlen(text) && !fclose(f));
}

static void make_48_layer_config(char *buf, size_t cap) {
  char types[2048] = "[";
  for (int i = 0; i < 48; ++i) {
    if (i)
      strcat(types, ",");
    strcat(types, (i % 4 == 3) ? "\"full_attention\"" : "\"linear_attention\"");
  }
  strcat(types, "]");
  snprintf(buf, cap,
           "{\"model_type\":\"qwen4_exp\",\"architectures\":[\"Qwen4ExpForConditionalGeneration\"],"
           "\"text_config\":{\"model_type\":\"qwen4_exp_text\",\"hidden_size\":2560,"
           "\"hc_count\":4,\"hc_lowrank\":320,\"num_hidden_layers\":48,"
           "\"num_attention_heads\":24,\"num_key_value_heads\":2,\"head_dim\":256,"
           "\"linear_conv_kernel_dim\":4,\"linear_num_key_heads\":16,\"linear_key_head_dim\":128,"
           "\"linear_num_value_heads\":48,\"linear_value_head_dim\":128,"
           "\"indexer_budget\":2048,\"indexer_compress_ratio\":4,\"indexer_n_heads\":4,"
           "\"indexer_kv_heads\":1,\"indexer_head_dim\":128,"
           "\"num_experts\":512,\"num_experts_per_tok\":10,\"moe_intermediate_size\":640,"
           "\"shared_expert_intermediate_size\":640,\"norm_topk_prob\":true,"
           "\"ple_layer_ids\":[2],\"ple_embed_dim\":2560,\"ple_conv_kernel_size\":4,"
           "\"ngram_size\":3,\"heads_per_ngram\":8,\"split_ngram_parts\":128,"
           "\"vocab_size\":248320,\"max_position_embeddings\":262144,\"rms_norm_eps\":1e-6,"
           "\"eos_token_id\":248044,\"rope_parameters\":{\"rope_theta\":10000000,"
           "\"partial_rotary_factor\":0.25},\"layer_types\":%s}}",
           types);
}

static void test_config_and_graph(const char *root) {
  char dir[512], path[600], cfg_json[4096], err[512];
  snprintf(dir, sizeof dir, "%s/cfg", root);
  assert(!mkdir(dir, 0700));
  snprintf(path, sizeof path, "%s/config.json", dir);
  make_48_layer_config(cfg_json, sizeof cfg_json);
  write_file(path, cfg_json);

  q4x_graph *g = calloc(1, sizeof *g);
  assert(g && !q4x_config_load(dir, &g->c, err, sizeof err));
  assert(g->c.hidden == 2560 && g->c.hc_lowrank == 320 && g->c.layers == 48);
  assert(g->c.linear_layers == 36 && g->c.attention_layers == 12);
  assert(g->c.heads == 24 && g->c.kv_heads == 2 && g->c.lin_val_heads == 48);
  assert(g->c.experts == 512 && g->c.top_k == 10 && g->c.moe_inter == 640);
  assert(g->c.has_ple && g->c.ple_layer == 1 && g->c.ple_embed_dim == 2560);
  assert(g->c.has_indexer && g->c.indexer_budget == 2048);

  // Refuse unsupported hc_count != 4 and unnormalized routing.
  write_file(path, "{\"model_type\":\"qwen4_exp_text\",\"hidden_size\":2560,\"hc_count\":8,"
                   "\"hc_lowrank\":320,\"vocab_size\":248320,\"layer_types\":[\"linear_attention\",\"full_attention\"]}");
  q4x_config bad;
  assert(q4x_config_load(dir, &bad, err, sizeof err) == -1 && strstr(err, "hyper-connection"));
  write_file(path, "{\"model_type\":\"qwen4_exp_text\",\"hidden_size\":2560,\"hc_count\":4,"
                   "\"hc_lowrank\":320,\"norm_topk_prob\":false,\"vocab_size\":248320,"
                   "\"layer_types\":[\"linear_attention\",\"full_attention\"]}");
  assert(q4x_config_load(dir, &bad, err, sizeof err) == -1 && strstr(err, "norm_topk_prob"));
  assert(!unlink(path) && !rmdir(dir));

  assert(!q4x_ops_register());
  g->capacity = 8192;
  g->norm_offset = 1;
  g->split = 1;
  g->io_ids = g->dummy = g->logits = g->pairs = g->token = 1;
  const qd_matrix m4 = {1, 1, 1, 4, 32};
  const qd_matrix m8 = {1, 1, 1, 8, 64};
  g->embed = g->head = m8;
  g->final_hc.norm = 1;
  g->final_hc.down = g->final_hc.up = m8;
  g->ple = (q4x_ple){.packed = 1, .scale = 1, .conv_state = 1, .conv1d = 1,
                     .key = m8, .value = m8, .norm_key = 1, .norm_query = 1, .norm_conv = 1,
                     .row_bytes = 100, .format = 0};
  for (uint32_t l = 0; l < g->c.layers; ++l) {
    q4x_layer *L = &g->layer[l];
    L->attn_hc.norm = L->mlp_hc.norm = 1;
    L->attn_hc.down = L->attn_hc.up = L->attn_hc.inject = m8;
    L->mlp_hc.down = L->mlp_hc.up = L->mlp_hc.inject = m8;
    L->attn_hc.has_inject = L->mlp_hc.has_inject = 1;
    L->qkv = L->z = L->a = L->b = L->lin_out = m4;
    L->conv_w = L->a_log = L->dt_bias = L->lin_norm = L->conv_state = L->rec_state = 1;
    L->q = L->k = L->v = L->o = L->index_qk = m4;
    L->q_norm = L->k_norm = L->idx_q_norm = L->idx_k_norm = 1;
    L->k_cache = L->v_cache = L->index_cache = L->positions = L->bank = 1;
    L->moe.router = m8;
    L->moe.gate = L->moe.up = L->moe.down = m4;
    L->sh_gate_w = m8;
    L->sh_gate = L->sh_up = L->sh_down = m4;
  }

  qd_op *ops = calloc(Q4X_MAX_OPS, sizeof *ops);
  assert(ops);
  counter cnt = {0};
  g->scratch = (qd_scratch_pool){.create = count_buf, .context = &cnt, .lowest_handle = 1};
  uint32_t count = 0;

  // 1. Dense 1-row step at pos 0: q35_step_spans_12 + 48 SSD cuts + PLE dequant.
  assert(!q4x_graph_build(g, 0, 1, 1, ops, Q4X_MAX_OPS, &count));
  assert(count > 0 && g->cut_count == 48 && g->expert_owner && g->expert_runs);
  int saw_spans12 = 0, saw_ple = 0, saw_hc = 0, saw_res = 0;
  for (uint32_t i = 0; i < count; ++i) {
    saw_spans12 |= !strcmp(ops[i].kernel, "q35_step_spans_12");
    saw_ple |= !strcmp(ops[i].kernel, "q4x_ple_dequant");
    saw_hc |= !strcmp(ops[i].kernel, "q4x_hc_mix");
    saw_res |= !strcmp(ops[i].kernel, "q4x_residual_write");
  }
  assert(saw_spans12 && saw_ple && saw_hc && saw_res);

  // 2. Sparse 1-row step at pos 4099 (completes block 1024, BF16 KV): QSA indexer + selected attention.
  for (int norm_off = 1; norm_off >= 0; --norm_off) {
    g->norm_offset = norm_off;
    assert(!q4x_graph_build(g, 4099, 1, 1, ops, Q4X_MAX_OPS, &count));
    assert(g->cut_count == 48);
    int saw_bank = 0, saw_qrope = 0, saw_sel = 0, saw_attn_bf16 = 0;
    for (uint32_t i = 0; i < count; ++i) {
      if (!strcmp(ops[i].kernel, "q4x_pool_normalize_bank")) {
        assert(ops[i].params[2] == (uint32_t)norm_off);
        saw_bank = 1;
      }
      if (!strcmp(ops[i].kernel, "q4x_index_q_rope")) {
        assert(ops[i].params[1] == (uint32_t)norm_off);
        saw_qrope = 1;
      }
      saw_sel |= !strcmp(ops[i].kernel, "select_blocks_512");
      if (!strcmp(ops[i].kernel, "q4x_attn_selected_bf16")) {
        assert(ops[i].groups[0] == g->c.kv_heads && ops[i].width == 64);
        saw_attn_bf16 = 1;
      }
    }
    assert(saw_bank && saw_qrope && saw_sel && saw_attn_bf16);
  }
  g->norm_offset = 1;

  // 3. Sparse 1-row step with NVFP4 KV cache.
  g->kv_cache_q4 = 1;
  assert(!q4x_graph_build(g, 4096, 1, 1, ops, Q4X_MAX_OPS, &count));
  int saw_attn_q4 = 0, saw_kv_q4 = 0;
  for (uint32_t i = 0; i < count; ++i) {
    saw_attn_q4 |= !strcmp(ops[i].kernel, "q4x_attn_selected_q4");
    saw_kv_q4 |= !strcmp(ops[i].kernel, "q35_kv_append_q4");
  }
  assert(saw_attn_q4 && saw_kv_q4);
  g->kv_cache_q4 = 0;

  // 4. 32-row prompt chunk: chunk-mode MoE + 48 SSD cuts.
  assert(!q4x_graph_build(g, 0, 32, 1, ops, Q4X_MAX_OPS, &count));
  assert(g->cut_count == 48 && g->expert_owner && g->expert_runs);

  // 5. Fused down+inject HC weight (inject_w_row == L): fuses on decode (rows < 16)
  // and preserves staged 64-col matmul on prefill (rows >= 16).
  for (uint32_t l = 0; l < g->c.layers; ++l) {
    g->layer[l].attn_hc.inject_w_row = g->c.hc_lowrank;
    g->layer[l].mlp_hc.inject_w_row = g->c.hc_lowrank;
  }
  assert(!q4x_graph_build(g, 0, 1, 1, ops, Q4X_MAX_OPS, &count));
  int fused_ops = 0, unfused_inj = 0;
  for (uint32_t i = 0; i < count; ++i) {
    fused_ops += !strcmp(ops[i].kernel, "q4x_hc_low_inject");
    unfused_inj += !strcmp(ops[i].kernel, "q4x_hc_inject");
  }
  assert(fused_ops == (int)(2u * g->c.layers) && unfused_inj == 0);
  assert(!q4x_graph_build(g, 0, 32, 1, ops, Q4X_MAX_OPS, &count));
  fused_ops = unfused_inj = 0;
  for (uint32_t i = 0; i < count; ++i) {
    fused_ops += !strcmp(ops[i].kernel, "q4x_hc_low_inject");
    unfused_inj += !strcmp(ops[i].kernel, "q4x_hc_inject");
  }
  assert(fused_ops == 0 && unfused_inj == (int)(2u * g->c.layers));

  qd_scratch_free(&g->scratch);
  free(ops);
  free(g);
}

static void set_u32_list(writer *w, const char *key, uint32_t n, uint32_t base, uint32_t step) {
  set_list(w, key, QG_META_UINT32, n);
  for (uint32_t i = 0; i < n; ++i)
    put32(&w->settings, base + i * step);
}

static void test_gguf_and_ple2560(const char *root) {
  char dir[512], path[600], err[512];
  snprintf(dir, sizeof dir, "%s/gguf", root);
  assert(!mkdir(dir, 0700));
  snprintf(path, sizeof path, "%s/model.gguf", dir);

  writer w = new_writer("qwen4exp");
  set_text(&w, "general.type", "model");
  set_int(&w, "qwen4exp.block_count", 2);
  set_int(&w, "qwen4exp.embedding_length", 2560);
  set_int(&w, "qwen4exp.hyper_connection.count", 4);
  set_int(&w, "qwen4exp.hyper_connection.low_rank", 320);
  set_int(&w, "qwen4exp.attention.head_count", 24);
  set_int(&w, "qwen4exp.attention.head_count_kv", 2);
  set_int(&w, "qwen4exp.attention.key_length", 256);
  set_int(&w, "qwen4exp.ssm.conv_kernel", 4);
  set_int(&w, "qwen4exp.ssm.state_size", 128);
  set_int(&w, "qwen4exp.ssm.group_count", 16);
  set_int(&w, "qwen4exp.ssm.time_step_rank", 48);
  set_int(&w, "qwen4exp.ple.eos_token_id", 7);
  set_int(&w, "qwen4exp.ple.ngram_size", 3);
  set_int(&w, "qwen4exp.ple.heads_per_ngram", 8);
  set_int(&w, "qwen4exp.embedding_length_per_layer_input", 160);
  set_u32_list(&w, "qwen4exp.ple.layers", 1, 1, 0);
  set_u32_list(&w, "qwen4exp.attention.recurrent_layers", 2, 1, 0);
  set_u32_list(&w, "qwen4exp.ple.head_vocab_sizes", 16, 2, 0);
  set_u32_list(&w, "qwen4exp.ple.head_offsets", 16, 0, 2);
  set_u32_list(&w, "qwen4exp.ple.layer_multipliers", 3, 11, 2);
  // Minimal tensors exercising 320/4 HC split, 48/48 ssm_beta_alpha split, and 160-wide Q8_0 PLE.
  tensor(&w, "token_embd.weight", QG_TYPE_BF16, 1, 248320, NULL, 248320 * 2);
  tensor(&w, "per_layer_token_embd.weight", QG_TYPE_Q8_0, 160, 32, NULL, (160 / 32) * 34 * 32);
  tensor(&w, "blk.0.hc_attn_down_inject.weight", QG_TYPE_Q8_0, 10240, 324, NULL, (10240 / 32) * 34 * 324);
  tensor(&w, "blk.0.ssm_beta_alpha.weight", QG_TYPE_Q8_0, 2560, 96, NULL, (2560 / 32) * 34 * 96);
  finish(&w, path);

  // Verify GGUF synthesizes qwen4_exp config.json and splits tensors at 320/4 and 48/48.
  char cpath[600];
  snprintf(cpath, sizeof cpath, "%s/config.json", dir);
  json_error_t je;
  json_t *cfg = qd_load_model_json(cpath, 0, &je);
  assert(cfg && !strcmp(json_string_value(json_object_get(cfg, "model_type")), "qwen4_exp"));
  json_t *tc = json_object_get(cfg, "text_config");
  assert(tc && !strcmp(json_string_value(json_object_get(tc, "model_type")), "qwen4_exp_text"));
  assert(json_integer_value(json_object_get(tc, "ple_embed_dim")) == 2560);
  json_decref(cfg);

  qd_checkpoint *ck = qd_checkpoint_open(dir, err, sizeof err);
  assert(ck != NULL);
  int saw_down = 0, saw_inj = 0, saw_a = 0, saw_b = 0;
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (!strcmp(t->name, "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down.weight")) {
      assert(t->rows == 320);
      saw_down = 1;
    }
    if (!strcmp(t->name, "language_model.model.layers.0.attn_hyper_connection.block_inject_weight.weight")) {
      assert(t->rows == 4);
      saw_inj = 1;
    }
    if (!strcmp(t->name, "language_model.model.layers.0.linear_attn.in_proj_b.weight")) {
      assert(t->rows == 48);
      saw_b = 1;
    }
    if (!strcmp(t->name, "language_model.model.layers.0.linear_attn.in_proj_a.weight")) {
      assert(t->rows == 48);
      saw_a = 1;
    }
  }
  assert(saw_down && saw_inj && saw_a && saw_b);
  qd_checkpoint_close(ck);

  // Verify 160-wide Q8_0 PLE table reads cleanly (row = 5 * 34 = 170 bytes).
  qd_ple_tables pt;
  assert(!qd_ple_tables_read(dir, &pt, err, sizeof err));
  assert(pt.row == 170 && pt.shards == 1 && pt.rows[0] == 32);
  qd_ple_tables_free(&pt);

  assert(!unlink(path) && !rmdir(dir));
}

int main(void) {
  char root[] = "/tmp/quench_qwen4_exp_XXXXXX";
  assert(mkdtemp(root));
  test_config_and_graph(root);
  test_gguf_and_ple2560(root);
  assert(!rmdir(root));
  puts("qwen4_exp_test: ok");
  return 0;
}
