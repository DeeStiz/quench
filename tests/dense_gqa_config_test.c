// Synthetic unit tests for src/dense_gqa_config.c (no GPU, no model).
#include "../src/dense_gqa.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void write_file(const char *path, const void *data, size_t len) {
  FILE *f = fopen(path, "wb");
  assert(f);
  if (len)
    assert(fwrite(data, 1, len, f) == len);
  assert(fclose(f) == 0);
}

static void write_str(const char *dir, const char *name, const char *s) {
  char path[512];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  write_file(path, s, strlen(s));
}

typedef struct {
  char *buf;
  size_t len, cap;
  uint64_t off;
} sb_builder;

static void sb_append(sb_builder *b, const char *s) {
  size_t n = strlen(s);
  if (b->len + n + 1 > b->cap) {
    b->cap = b->cap ? b->cap * 2 : 4096;
    while (b->cap < b->len + n + 1)
      b->cap *= 2;
    b->buf = realloc(b->buf, b->cap);
    assert(b->buf);
  }
  memcpy(b->buf + b->len, s, n);
  b->len += n;
  b->buf[b->len] = 0;
}

static void sb_tensor(sb_builder *b, const char *name, const char *dt,
                      uint64_t d0, uint64_t d1, int dims, uint64_t elem_bytes) {
  uint64_t bytes = (dims == 1 ? d0 : d0 * d1) * elem_bytes;
  char item[512];
  if (b->len > 1)
    sb_append(b, ",");
  if (dims == 1)
    snprintf(item, sizeof item,
             "\"%s\":{\"dtype\":\"%s\",\"shape\":[%llu],\"data_offsets\":[%llu,%llu]}",
             name, dt, (unsigned long long)d0, (unsigned long long)b->off,
             (unsigned long long)(b->off + bytes));
  else
    snprintf(item, sizeof item,
             "\"%s\":{\"dtype\":\"%s\",\"shape\":[%llu,%llu],\"data_offsets\":[%llu,%llu]}",
             name, dt, (unsigned long long)d0, (unsigned long long)d1,
             (unsigned long long)b->off, (unsigned long long)(b->off + bytes));
  sb_append(b, item);
  b->off += bytes;
}

static void sb_linear(sb_builder *b, const char *base, uint64_t out_d,
                      uint64_t in_d, uint32_t bits, uint32_t grp) {
  char n[160];
  if (!bits) {
    snprintf(n, sizeof n, "%s.weight", base);
    sb_tensor(b, n, "BF16", out_d, in_d, 2, 2);
    return;
  }
  uint32_t pack = 32u / bits;
  snprintf(n, sizeof n, "%s.weight", base);
  sb_tensor(b, n, "U32", out_d, in_d / pack, 2, 4);
  snprintf(n, sizeof n, "%s.scales", base);
  sb_tensor(b, n, "BF16", out_d, in_d / grp, 2, 2);
  snprintf(n, sizeof n, "%s.biases", base);
  sb_tensor(b, n, "BF16", out_d, in_d / grp, 2, 2);
}

static void write_safetensors(const char *dir, int qk_norm, int tied,
                              uint32_t bits, uint32_t grp,
                              const char *extra_name) {
  const uint64_t H = 128, FF = 256, V = 64, HD = 32, NH = 4, NKV = 2;
  sb_builder b = {0};
  sb_append(&b, "{");
  sb_linear(&b, "model.embed_tokens", V, H, bits, grp);
  sb_tensor(&b, "model.norm.weight", "BF16", H, 0, 1, 2);
  if (!tied)
    sb_linear(&b, "lm_head", V, H, bits, grp);
  sb_tensor(&b, "model.layers.0.input_layernorm.weight", "BF16", H, 0, 1, 2);
  sb_tensor(&b, "model.layers.0.post_attention_layernorm.weight", "BF16", H, 0, 1, 2);
  sb_linear(&b, "model.layers.0.self_attn.q_proj", NH * HD, H, bits, grp);
  sb_linear(&b, "model.layers.0.self_attn.k_proj", NKV * HD, H, bits, grp);
  sb_linear(&b, "model.layers.0.self_attn.v_proj", NKV * HD, H, bits, grp);
  sb_linear(&b, "model.layers.0.self_attn.o_proj", H, NH * HD, bits, grp);
  if (qk_norm) {
    sb_tensor(&b, "model.layers.0.self_attn.q_norm.weight", "BF16", HD, 0, 1, 2);
    sb_tensor(&b, "model.layers.0.self_attn.k_norm.weight", "BF16", HD, 0, 1, 2);
  }
  sb_linear(&b, "model.layers.0.mlp.gate_proj", FF, H, bits, grp);
  sb_linear(&b, "model.layers.0.mlp.up_proj", FF, H, bits, grp);
  sb_linear(&b, "model.layers.0.mlp.down_proj", H, FF, bits, grp);
  if (extra_name)
    sb_tensor(&b, extra_name, "BF16", 8, 0, 1, 2);
  sb_append(&b, "}");

  char path[512];
  snprintf(path, sizeof path, "%s/model.safetensors", dir);
  FILE *f = fopen(path, "wb");
  assert(f);
  uint64_t hlen = b.len;
  uint8_t lb[8];
  for (int i = 0; i < 8; ++i)
    lb[i] = (uint8_t)(hlen >> (i * 8));
  assert(fwrite(lb, 1, 8, f) == 8);
  assert(fwrite(b.buf, 1, b.len, f) == b.len);
  unsigned char *zeros = calloc(1, (size_t)b.off);
  assert(zeros);
  assert(fwrite(zeros, 1, (size_t)b.off, f) == b.off);
  assert(fclose(f) == 0);
  free(zeros);
  free(b.buf);
}

static void mk_dir(char out[256], const char *tag) {
  snprintf(out, 256, "/tmp/quench_dg_%s_%ld", tag, (long)getpid());
  mkdir(out, 0700);
}

static void clean_dir(const char *dir) {
  char p[512];
  snprintf(p, sizeof p, "%s/config.json", dir);
  unlink(p);
  snprintf(p, sizeof p, "%s/model.safetensors", dir);
  unlink(p);
  rmdir(dir);
}

int main(void) {
  char dir[256], err[256];
  dg_config c;
  dg_manifest m;

  // 1. Qwen3 4-bit g64 affine untied with Q/K norms.
  mk_dir(dir, "q3");
  write_str(dir, "config.json",
            "{\"model_type\":\"qwen3\",\"hidden_size\":128,\"num_hidden_layers\":1,"
            "\"vocab_size\":64,\"intermediate_size\":256,\"num_attention_heads\":4,"
            "\"num_key_value_heads\":2,\"head_dim\":32,\"tie_word_embeddings\":false,"
            "\"quantization\":{\"bits\":4,\"group_size\":64},"
            "\"eos_token_id\":151645,\"rope_theta\":1000000,\"rms_norm_eps\":1e-6}");
  write_safetensors(dir, 1, 0, 4, 64, NULL);
  assert(dg_config_load(dir, &c, err, sizeof err) == 0);
  assert(c.variant == DG_VARIANT_QWEN3 && c.qk_norm && !c.tied && c.quant_bits == 4);
  assert(dg_manifest_check(dir, &c, &m, err, sizeof err) == 0);
  assert(m.bound == m.count && m.count == 32);
  dg_manifest_free(&m);

  // Missing Q/K norms fails for Qwen3.
  write_safetensors(dir, 0, 0, 4, 64, NULL);
  assert(dg_manifest_check(dir, &c, &m, err, sizeof err) != 0);
  // Extra tensor fails.
  write_safetensors(dir, 1, 0, 4, 64, "model.extra");
  assert(dg_manifest_check(dir, &c, &m, err, sizeof err) != 0);
  clean_dir(dir);

  // 2. Llama 3.1 BF16 tied with llama3 rope_scaling and implicit head_dim.
  mk_dir(dir, "ll");
  write_str(dir, "config.json",
            "{\"model_type\":\"llama\",\"hidden_size\":128,\"num_hidden_layers\":1,"
            "\"vocab_size\":64,\"intermediate_size\":256,\"num_attention_heads\":4,"
            "\"num_key_value_heads\":2,\"tie_word_embeddings\":true,"
            "\"eos_token_id\":[128001,128008,128009],\"rms_norm_eps\":1e-5,"
            "\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,"
            "\"low_freq_factor\":1.0,\"high_freq_factor\":4.0,"
            "\"original_max_position_embeddings\":8192}}");
  write_safetensors(dir, 0, 1, 0, 0, NULL);
  assert(dg_config_load(dir, &c, err, sizeof err) == 0);
  assert(c.variant == DG_VARIANT_LLAMA && !c.qk_norm && c.tied &&
         c.head_dim == 32 && c.rope_type == DG_ROPE_LLAMA3 && c.eos_count == 3);
  assert(dg_manifest_check(dir, &c, &m, err, sizeof err) == 0);
  assert(m.bound == m.count && m.count == 11);
  dg_manifest_free(&m);
  clean_dir(dir);

  // 3. Reject per-module overrides, bias, unknown rope_type, unsupported model_type.
  mk_dir(dir, "bad");
  write_str(dir, "config.json",
            "{\"model_type\":\"qwen3\",\"hidden_size\":128,\"num_hidden_layers\":1,"
            "\"vocab_size\":64,\"intermediate_size\":256,\"num_attention_heads\":4,"
            "\"num_key_value_heads\":2,\"quantization\":{\"bits\":4,\"group_size\":64,"
            "\"lm_head\":{\"bits\":8,\"group_size\":64}}}");
  assert(dg_config_load(dir, &c, err, sizeof err) != 0);
  assert(strstr(err, "per-module"));
  write_str(dir, "config.json",
            "{\"model_type\":\"llama\",\"hidden_size\":128,\"num_hidden_layers\":1,"
            "\"vocab_size\":64,\"intermediate_size\":256,\"num_attention_heads\":4,"
            "\"num_key_value_heads\":2,\"attention_bias\":true}");
  assert(dg_config_load(dir, &c, err, sizeof err) != 0);
  assert(strstr(err, "attention_bias"));
  write_str(dir, "config.json",
            "{\"model_type\":\"llama\",\"hidden_size\":128,\"num_hidden_layers\":1,"
            "\"vocab_size\":64,\"intermediate_size\":256,\"num_attention_heads\":4,"
            "\"num_key_value_heads\":2,\"rope_scaling\":{\"rope_type\":\"yarn\"}}");
  assert(dg_config_load(dir, &c, err, sizeof err) != 0);
  assert(strstr(err, "rope_type"));
  write_str(dir, "config.json", "{\"model_type\":\"deepseek_v41\"}");
  assert(dg_config_load(dir, &c, err, sizeof err) != 0);
  clean_dir(dir);

  puts("dense_gqa_config_test: all checks passed");
  return 0;
}
