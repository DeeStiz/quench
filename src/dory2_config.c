// See dory2_config.h.
#include "dory2_config.h"
#include "gguf_model.h"

#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

typedef struct {
  const char *key;
  uint32_t *out; // or NULL when only `is` will do
  uint32_t is;
} field;

static int read_fields(const json_t *root, const field *f, size_t count, char *error, size_t size) {
  for (size_t i = 0; i < count; ++i) {
    const json_int_t v = json_integer_value(json_object_get(root, f[i].key));
    if (v <= 0 || v > 1 << 24)
      return fail(error, size, "config.json: %s must be a positive integer", f[i].key);
    if (f[i].out)
      *f[i].out = (uint32_t)v;
    else if (v != f[i].is)
      return fail(error, size, "config.json: %s is %d, and Quench runs %u only", f[i].key, (int)v,
                  f[i].is);
  }
  return 0;
}

static int parse(const json_t *root, dory2_config *c, char *error, size_t size) {
  const char *type = json_string_value(json_object_get(root, "model_type"));
  if (!type || strcmp(type, "dory2"))
    return fail(error, size, "config.json: expected model_type dory2");
  const field fields[] = {
      {"hidden_size", &c->hidden, 0},
      {"intermediate_size", &c->inter, 0},
      {"vocab_size", &c->vocab, 0},
      {"num_hidden_layers", &c->layers, 0},
      {"max_position_embeddings", &c->max_positions, 0},
      {"num_attention_heads", &c->heads, 0},
      {"num_key_value_heads", &c->kv_heads, 0},
      {"linear_num_value_heads", &c->value_heads, 0},
      {"linear_num_key_heads", &c->key_heads, 0},
      {"n_input_layers", &c->first, 0},
      {"n_recurrent_layers", &c->middle, 0},
      {"n_output_layers", &c->last, 0},
      {"n_recurrent_loops", &c->loops, 0},
      {"loop_conditioning_max_loops", &c->max_loops, 0},
      {"loop_conditioning_hidden_size", &c->condition, 0},
      {"loop_adapter_rank", &c->rank, 0},
      {"head_dim", NULL, DORY2_HEAD_DIM},
      {"linear_key_head_dim", NULL, DORY2_KEY_DIM},
      {"linear_value_head_dim", NULL, DORY2_VALUE_DIM},
      {"linear_num_householder", NULL, DORY2_STEPS},
      {"linear_conv_kernel_dim", NULL, DORY2_CONV},
  };
  if (read_fields(root, fields, sizeof fields / sizeof *fields, error, size))
    return -1;
  c->eps = (float)json_number_value(json_object_get(root, "rms_norm_eps"));
  if (!(c->eps > 0) || !isfinite(c->eps))
    return fail(error, size, "config.json: rms_norm_eps must be a positive number");
  const char *act = json_string_value(json_object_get(root, "hidden_act"));
  if (!act || strcmp(act, "relu2"))
    return fail(error, size, "config.json: hidden_act must be relu2");
  if (!json_is_false(json_object_get(root, "tie_word_embeddings")))
    return fail(error, size, "config.json: tie_word_embeddings must be false");
  if (!json_is_true(json_object_get(root, "loop_input_mixing")))
    return fail(error, size, "config.json: loop_input_mixing must be true");
  const char *cache = json_string_value(json_object_get(root, "recurrent_kv_cache_mode"));
  if (cache && strcmp(cache, "per_loop"))
    return fail(error, size, "config.json: recurrent_kv_cache_mode '%s' is not supported", cache);
  // Bounds first: products stay inside 32 bits, and widths fit the kernels.
  if (c->hidden > 8192 || c->hidden % 256 || c->inter > 65536 || c->inter % 64 ||
      c->vocab > 1u << 20 || c->vocab % 64 || c->rank > 4096 || c->rank % 64 ||
      c->condition > 4096 || c->condition % 64 || c->heads * DORY2_HEAD_DIM != c->hidden ||
      c->heads % c->kv_heads || c->value_heads * DORY2_VALUE_DIM != c->hidden ||
      c->value_heads % c->key_heads || c->value_heads % 16 ||
      c->hidden / c->key_heads % 128 || c->hidden / c->key_heads > 1024)
    return fail(error, size,
                "config.json: unsupported Dory2 dimensions (hidden %u, intermediate %u, vocab %u, "
                "attention heads %u/%u, GDP heads %u/%u)",
                c->hidden, c->inter, c->vocab, c->heads, c->kv_heads, c->value_heads, c->key_heads);
  if (c->layers > DORY2_MAX_LAYERS || c->first >= c->layers || c->middle >= c->layers ||
      c->first + c->middle + c->last != c->layers)
    return fail(error, size, "config.json: blocks of %u, %u and %u layers do not make %u", c->first,
                c->middle, c->last, c->layers);
  if (c->max_loops > DORY2_MAX_LOOPS || c->loops > c->max_loops)
    return fail(error, size, "config.json: n_recurrent_loops is %u of at most %u", c->loops,
                c->max_loops < DORY2_MAX_LOOPS ? c->max_loops : DORY2_MAX_LOOPS);
  const json_t *kinds = json_object_get(root, "layer_types");
  if (json_array_size(kinds) != c->layers)
    return fail(error, size, "config.json: layer_types must list %u layers", c->layers);
  for (uint32_t i = 0; i < c->layers; ++i) {
    const char *k = json_string_value(json_array_get(kinds, i));
    c->kind[i] = !k                                 ? 0
                 : !strcmp(k, "linear_attention") ? DORY2_GDP
                 : !strcmp(k, "full_attention")   ? DORY2_ATTENTION
                 : !strcmp(k, "mlp")              ? DORY2_MLP
                                                  : 0;
    if (!c->kind[i])
      return fail(error, size, "config.json: layer_types[%u] is '%s'", i, k ? k : "");
  }
  return 0;
}

int dory2_config_load(const char *directory, dory2_config *c, char *error, size_t size) {
  memset(c, 0, sizeof *c);
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t why;
  json_t *root = qd_load_model_json(path, 0, &why);
  if (!json_is_object(root)) {
    json_decref(root);
    return fail(error, size, "cannot read %s: %s", path, root ? "not an object" : why.text);
  }
  const int status = parse(root, c, error, size);
  json_decref(root);
  return status;
}
