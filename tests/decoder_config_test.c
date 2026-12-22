// The shared decoder's config reader on the settings of real checkpoints, and
// on what it has to refuse (no GPU, no model).
#include "../src/decoder_config.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char directory[] = "/tmp/decoder-config-XXXXXX", error[512];

static int load(const char *text, qd_decoder_config *c) {
  char path[256];
  snprintf(path, sizeof path, "%s/config.json", directory);
  FILE *f = fopen(path, "w");
  assert(f && fputs(text, f) >= 0 && !fclose(f));
  *error = 0;
  int status = qd_decoder_config_load(directory, c, error, sizeof error);
  unlink(path);
  return status;
}

#define QWEN3                                                                                      \
  "\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"],\"hidden_size\":1024,"        \
  "\"intermediate_size\":3072,\"vocab_size\":151936,\"num_hidden_layers\":28,"                     \
  "\"num_attention_heads\":16,\"num_key_value_heads\":8,\"head_dim\":128,"                         \
  "\"max_position_embeddings\":40960,\"rms_norm_eps\":1e-6,\"hidden_act\":\"silu\","               \
  "\"sliding_window\":null,\"use_sliding_window\":false,\"tie_word_embeddings\":true"
#define LLAMA                                                                                      \
  "\"model_type\":\"llama\",\"architectures\":[\"LlamaForCausalLM\"],\"intermediate_size\":8192,"  \
  "\"vocab_size\":128256,\"num_attention_heads\":32,\"num_key_value_heads\":8,"                    \
  "\"max_position_embeddings\":131072,\"rms_norm_eps\":1e-5,\"rope_theta\":500000.0,"              \
  "\"attention_bias\":false,\"mlp_bias\":false,\"eos_token_id\":[128001,128008,128009]"
#define LLAMA3(factor)                                                                             \
  "\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":" factor ",\"low_freq_factor\":1.0,"      \
  "\"high_freq_factor\":4.0,\"original_max_position_embeddings\":8192}"
#define THETA "\"rope_theta\":1000000"
#define YARN                                                                                       \
  "\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":32768"

// Frequencies of pairs 0, 1/4, 1/2, 3/4 of the way and the last, from mlx-lm.
static void check_rope(const qd_decoder_config *c, const float want[5]) {
  float f[QD_DECODER_MAX_HEAD / 2];
  uint32_t n = c->head_dim / 2;
  qd_decoder_rope_frequencies(c, f);
  const uint32_t at[] = {0, n / 4, n / 2, 3 * n / 4, n - 1};
  for (int i = 0; i < 5; ++i)
    if (fabsf(f[at[i]] - want[i]) > 1e-5f * want[i]) {
      fprintf(stderr, "pair %u: %.8g, expected %.8g\n", at[i], (double)f[at[i]], (double)want[i]);
      exit(1);
    }
}

static void refuse(const char *text, const char *reason) {
  qd_decoder_config c;
  if (!load(text, &c) || !strstr(error, reason)) {
    fprintf(stderr, "expected '%s', got '%s' for %s\n", reason, error, text);
    exit(1);
  }
}

int main(void) {
  assert(mkdtemp(directory));
  qd_decoder_config c;
  assert(!load("{" QWEN3 "," THETA ",\"rope_scaling\":null,\"eos_token_id\":151645}", &c));
  assert(c.hidden == 1024 && c.inter == 3072 && c.vocab == 151936 && c.layers == 28);
  assert(c.heads == 16 && c.kv_heads == 8 && c.head_dim == 128 && c.max_positions == 40960);
  assert(c.qk_norm && c.tied && c.eps == 1e-6f && c.eos_count == 1 && c.eos[0] == 151645);
  check_rope(&c, (float[]){1.0f, 0.03162278f, 0.001f, 3.162278e-05f, 1.240938e-06f});

  // Newer files keep the same settings in rope_parameters.
  assert(!load("{" QWEN3 ",\"rope_parameters\":{\"rope_type\":\"default\"," THETA "}}", &c));
  assert(c.rope.type == QD_ROPE_DEFAULT && c.rope.theta == 1e6f && !c.eos_count);

  // DeepSeek-R1-0528-Qwen3-8B.
  assert(!load("{" QWEN3 "," THETA ",\"rope_scaling\":{" YARN
               ",\"attn_factor\":0.8782488562869419}}", &c));
  assert(c.rope.type == QD_ROPE_YARN && fabsf(c.rope.attention_factor - 1.1386294f) < 1e-6f);
  assert(fabsf(c.rope.attention_factor * c.rope.attn_factor - 1.0f) < 1e-6f);
  check_rope(&c, (float[]){1.0f, 0.03162278f, 0.0006029411f, 7.905694e-06f, 3.102344e-07f});
  assert(!load("{" QWEN3 "," THETA ",\"rope_scaling\":{" YARN ",\"attention_factor\":1.0}}", &c));
  assert(c.rope.attention_factor == 1.0f && c.rope.attn_factor == 0.0f);

  // Llama 3.2 1B, and 3.1 8B, which has no head_dim.
  assert(!load("{" LLAMA ",\"hidden_size\":2048,\"num_hidden_layers\":16,\"head_dim\":64,"
               "\"tie_word_embeddings\":true," LLAMA3("32.0") "}", &c));
  assert(!c.qk_norm && c.tied && c.head_dim == 64 && c.eos_count == 3 && c.eos[2] == 128009);
  check_rope(&c, (float[]){1.0f, 0.03760603f, 0.0004295567f, 1.661967e-06f, 9.418307e-08f});
  assert(!load("{" LLAMA ",\"hidden_size\":4096,\"num_hidden_layers\":32," LLAMA3("8.0") "}", &c));
  assert(!c.tied && c.head_dim == 128);
  check_rope(&c, (float[]){1.0f, 0.03760603f, 0.0005248461f, 6.64787e-06f, 3.068926e-07f});

  // A draft for another model.
  refuse("{\"model_type\":\"qwen3\",\"architectures\":[\"DFlash2DraftModel\"]}",
         "'DFlash2DraftModel' is not a qwen3 chat model, but a draft for one");
  refuse("{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3DSparkModel\"]}", "not a qwen3 chat");
  refuse("{\"model_type\":\"qwen3\"}", "architecture '' is not");
  refuse("{\"model_type\":\"qwen3_next\",\"architectures\":[\"Qwen3NextForCausalLM\"]}",
         "model_type 'qwen3_next' is not supported");
  refuse("[]", "not an object");
  // Settings that would change the output. A later duplicate key wins.
  refuse("{" QWEN3 "," THETA ",\"attention_bias\":true}", "attention_bias is not supported");
  refuse("{" QWEN3 "," THETA ",\"use_sliding_window\":true}", "use_sliding_window is not");
  refuse("{" QWEN3 "," THETA ",\"hidden_act\":\"gelu\"}", "hidden_act 'gelu'");
  refuse("{" QWEN3 "," THETA ",\"rope_scaling\":{\"type\":\"linear\",\"factor\":2}}",
         "rope_type 'linear' is not supported");
  refuse("{" QWEN3 "," THETA ",\"rope_scaling\":{" YARN ",\"truncate\":false}}", "truncate false");
  refuse("{" QWEN3 "}", "rope_theta must be a positive number");
  refuse("{" QWEN3 "," THETA ",\"num_key_value_heads\":3}", "unsupported dimensions");
  refuse("{" QWEN3 "," THETA ",\"hidden_size\":-1}", "hidden_size must be a positive integer");
  refuse("{" QWEN3 "," THETA ",\"eos_token_id\":151936}", "outside the vocabulary");
  rmdir(directory);
  puts("decoder config: ok");
}
