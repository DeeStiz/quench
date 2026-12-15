// CPU-only unit test for modular Gemma 4 configuration parsing:
// 12B Unified, 26B-A4B MoE, 31B Dense, and rejection of invalid configs.
#include "../src/gemma4_config.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void write_cfg(const char *dir, const char *body) {
  char path[512];
  snprintf(path, sizeof path, "%s/config.json", dir);
  FILE *f = fopen(path, "wb");
  assert(f);
  assert(fwrite(body, 1, strlen(body), f) == strlen(body));
  fclose(f);
}

static void make_layer_types(char *buf, size_t size, int layers) {
  size_t n = (size_t)snprintf(buf, size, "[");
  for (int i = 0; i < layers; i++) {
    n += (size_t)snprintf(buf + n, size - n, "%s\"%s\"", i ? "," : "",
                          (i % 6 == 5) ? "full_attention"
                                       : "sliding_attention");
  }
  snprintf(buf + n, size - n, "]");
}

int main(int argc, char **argv) {
  char tmpl[] = "/tmp/gemma4_cfg_test_XXXXXX";
  char *dir = mkdtemp(tmpl);
  assert(dir);
  char lt[2048], cfg[8192], err[256];
  gemma4_config c;

  // 1. Gemma 4 Unified 12B
  make_layer_types(lt, sizeof lt, 48);
  snprintf(cfg, sizeof cfg,
           "{\"model_type\":\"gemma4_unified\","
           "\"quantization\":{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"},"
           "\"text_config\":{\"model_type\":\"gemma4_unified_text\","
           "\"hidden_size\":3840,\"intermediate_size\":15360,\"vocab_size\":262144,"
           "\"num_hidden_layers\":48,\"num_attention_heads\":16,"
           "\"num_key_value_heads\":8,\"num_global_key_value_heads\":1,"
           "\"head_dim\":256,\"global_head_dim\":512,\"sliding_window\":1024,"
           "\"num_kv_shared_layers\":0,\"hidden_size_per_layer_input\":0,"
           "\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,"
           "\"max_position_embeddings\":262144,\"tie_word_embeddings\":true,"
           "\"attention_k_eq_v\":true,\"enable_moe_block\":false,"
           "\"attention_bias\":false,\"use_double_wide_mlp\":false,"
           "\"hidden_activation\":\"gelu_pytorch_tanh\","
           "\"rope_parameters\":{\"sliding_attention\":{\"rope_type\":\"default\",\"rope_theta\":10000},"
           "\"full_attention\":{\"rope_type\":\"proportional\",\"rope_theta\":1000000,\"partial_rotary_factor\":0.25}},"
           "\"layer_types\":%s}}",
           lt);
  write_cfg(dir, cfg);
  assert(gemma4_parse_config(dir, &c, err, sizeof err) == 0);
  assert(c.is_unified == 1 && c.enable_moe == 0 && c.hidden == 3840 &&
         c.layers == 48 && c.embed_scale == 62.0f &&
         gemma4_expected_tensor_count(&c) == 1324u);

  // 2. Gemma 4 26B-A4B MoE (with 8-bit router.proj overrides)
  make_layer_types(lt, sizeof lt, 30);
  char qov[4096];
  size_t qn = (size_t)snprintf(
      qov, sizeof qov, "\"bits\":4,\"group_size\":64,\"mode\":\"affine\"");
  for (int i = 0; i < 30; i++)
    qn += (size_t)snprintf(
        qov + qn, sizeof qov - qn,
        ",\"language_model.model.layers.%d.router.proj\":{\"bits\":8,\"group_size\":64}",
        i);
  snprintf(cfg, sizeof cfg,
           "{\"model_type\":\"gemma4\","
           "\"quantization\":{%s},"
           "\"text_config\":{\"model_type\":\"gemma4_text\","
           "\"hidden_size\":2816,\"intermediate_size\":2112,\"vocab_size\":262144,"
           "\"num_hidden_layers\":30,\"num_attention_heads\":16,"
           "\"num_key_value_heads\":8,\"num_global_key_value_heads\":2,"
           "\"head_dim\":256,\"global_head_dim\":512,\"sliding_window\":1024,"
           "\"num_kv_shared_layers\":0,\"hidden_size_per_layer_input\":0,"
           "\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,"
           "\"max_position_embeddings\":262144,\"tie_word_embeddings\":true,"
           "\"attention_k_eq_v\":true,\"enable_moe_block\":true,"
           "\"num_experts\":128,\"top_k_experts\":8,\"moe_intermediate_size\":704,"
           "\"attention_bias\":false,\"use_double_wide_mlp\":false,"
           "\"hidden_activation\":\"gelu_pytorch_tanh\","
           "\"rope_parameters\":{\"sliding_attention\":{\"rope_type\":\"default\",\"rope_theta\":10000},"
           "\"full_attention\":{\"rope_type\":\"proportional\",\"rope_theta\":1000000,\"partial_rotary_factor\":0.25}},"
           "\"layer_types\":%s}}",
           qov, lt);
  write_cfg(dir, cfg);
  assert(gemma4_parse_config(dir, &c, err, sizeof err) == 0);
  assert(c.is_unified == 0 && c.enable_moe == 1 && c.hidden == 2816 &&
         c.layers == 30 && c.global_kv_heads == 2 && c.num_experts == 128 &&
         c.top_k == 8 && c.moe_ff == 704 && c.router_bits == 8 &&
         c.embed_scale == 53.0f && gemma4_expected_tensor_count(&c) == 1339u);

  // 3. Gemma 4 31B Dense
  make_layer_types(lt, sizeof lt, 60);
  snprintf(cfg, sizeof cfg,
           "{\"model_type\":\"gemma4\","
           "\"quantization\":{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"},"
           "\"text_config\":{\"model_type\":\"gemma4_text\","
           "\"hidden_size\":5376,\"intermediate_size\":21504,\"vocab_size\":262144,"
           "\"num_hidden_layers\":60,\"num_attention_heads\":32,"
           "\"num_key_value_heads\":16,\"num_global_key_value_heads\":4,"
           "\"head_dim\":256,\"global_head_dim\":512,\"sliding_window\":1024,"
           "\"num_kv_shared_layers\":0,\"hidden_size_per_layer_input\":0,"
           "\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,"
           "\"max_position_embeddings\":262144,\"tie_word_embeddings\":true,"
           "\"attention_k_eq_v\":true,\"enable_moe_block\":false,"
           "\"attention_bias\":false,\"use_double_wide_mlp\":false,"
           "\"hidden_activation\":\"gelu_pytorch_tanh\","
           "\"rope_parameters\":{\"sliding_attention\":{\"rope_type\":\"default\",\"rope_theta\":10000},"
           "\"full_attention\":{\"rope_type\":\"proportional\",\"rope_theta\":1000000,\"partial_rotary_factor\":0.25}},"
           "\"layer_types\":%s}}",
           lt);
  write_cfg(dir, cfg);
  assert(gemma4_parse_config(dir, &c, err, sizeof err) == 0);
  assert(c.is_unified == 0 && c.enable_moe == 0 && c.hidden == 5376 &&
         c.layers == 60 && c.heads == 32 && c.kv_heads == 16 &&
         c.global_kv_heads == 4 && c.embed_scale == 73.5f &&
         gemma4_expected_tensor_count(&c) == 1654u);

  // 4. Reject invalid sliding_window on Unified (must report "expected Gemma 4 Unified")
  make_layer_types(lt, sizeof lt, 48);
  snprintf(cfg, sizeof cfg,
           "{\"model_type\":\"gemma4_unified\","
           "\"quantization\":{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"},"
           "\"text_config\":{\"model_type\":\"gemma4_unified_text\","
           "\"hidden_size\":3840,\"intermediate_size\":15360,\"vocab_size\":262144,"
           "\"num_hidden_layers\":48,\"num_attention_heads\":16,"
           "\"num_key_value_heads\":8,\"num_global_key_value_heads\":1,"
           "\"head_dim\":256,\"global_head_dim\":512,\"sliding_window\":4096,"
           "\"num_kv_shared_layers\":0,\"hidden_size_per_layer_input\":0,"
           "\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,"
           "\"max_position_embeddings\":262144,\"tie_word_embeddings\":true,"
           "\"attention_k_eq_v\":true,\"enable_moe_block\":false,"
           "\"attention_bias\":false,\"use_double_wide_mlp\":false,"
           "\"hidden_activation\":\"gelu_pytorch_tanh\","
           "\"rope_parameters\":{\"sliding_attention\":{\"rope_type\":\"default\",\"rope_theta\":10000},"
           "\"full_attention\":{\"rope_type\":\"proportional\",\"rope_theta\":1000000,\"partial_rotary_factor\":0.25}},"
           "\"layer_types\":%s}}",
           lt);
  write_cfg(dir, cfg);
  err[0] = 0;
  assert(gemma4_parse_config(dir, &c, err, sizeof err) != 0);
  assert(strstr(err, "expected Gemma 4 Unified") != NULL);

  char path[512];
  snprintf(path, sizeof path, "%s/config.json", dir);
  unlink(path);
  rmdir(dir);

  for (int i = 1; i < argc; i++) {
    err[0] = 0;
    if (gemma4_parse_config(argv[i], &c, err, sizeof err) != 0) {
      fprintf(stderr, "config fail %s: %s\n", argv[i], err);
      return 1;
    }
    qd_checkpoint *ck = qd_checkpoint_open(argv[i], err, sizeof err);
    if (!ck) {
      fprintf(stderr, "checkpoint open fail %s: %s\n", argv[i], err);
      return 1;
    }
    int rc = gemma4_validate_checkpoint(&c, ck, err, sizeof err);
    qd_checkpoint_close(ck);
    if (rc != 0) {
      fprintf(stderr, "checkpoint validate fail %s: %s\n", argv[i], err);
      return 1;
    }
    printf("validated checkpoint %s (layers=%u hidden=%u moe=%d expected=%u)\n",
           argv[i], c.layers, c.hidden, c.enable_moe,
           gemma4_expected_tensor_count(&c));
  }

  printf("gemma4_config_test: all checks passed\n");
  return 0;
}
