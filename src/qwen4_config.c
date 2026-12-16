// Qwen4 config.json checks that need no GPU, shared by the engine
// (src/engine.c) and quench check.
#include "qwen4_config.h"
#include "decode_graph.h"
#include "qwen4_park.h"

#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

enum { LAYERS = Q4_LAYERS };

static int fail(char *error, size_t size, const char *format, ...) {
  va_list args;
  va_start(args, format);
  if (size)
    vsnprintf(error, size, format, args);
  va_end(args);
  return -1;
}

static json_t *text_config(const char *directory, json_t **root, char *error,
                           size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t e;
  *root = json_load_file(path, 0, &e);
  if (!*root) {
    fail(error, size, "%s: %s", path, e.text);
    return NULL;
  }
  json_t *text = json_object_get(*root, "text_config");
  return json_is_object(text) ? text : *root;
}

// The graph and shaders specialize these values. Check any declarations
// against the actual implementation, while retaining the implicit defaults
// of checkpoints that omit redundant dimensions.
static int different_string(const json_t *object, const char *key,
                            const char *expected) {
  const json_t *value = json_object_get(object, key);
  return value && (!json_is_string(value) ||
                   strcmp(json_string_value(value), expected));
}

static int different_number(const json_t *object, const char *key, double expected) {
  const json_t *value = json_object_get(object, key);
  return value && (!json_is_number(value) || json_number_value(value) != expected);
}

static const char *unsupported_layout(const json_t *config) {
  static const struct {
    const char *key;
    int value;
  } dims[] = {
      {"num_hidden_layers", LAYERS}, {"hidden_size", 2048},
      {"hc_count", 4}, {"hc_lowrank", 256},
      {"num_attention_heads", 16}, {"num_key_value_heads", 2},
      {"head_dim", 256}, {"linear_conv_kernel_dim", 4},
      {"linear_key_head_dim", 128}, {"linear_value_head_dim", 128},
      {"linear_num_key_heads", 16}, {"linear_num_value_heads", 32},
      {"indexer_budget", 2048}, {"indexer_compress_ratio", 4},
      {"indexer_head_dim", 128}, {"indexer_n_heads", 4},
      {"indexer_kv_heads", 1}, {"num_experts", 256},
      {"num_experts_per_tok", 8}, {"moe_intermediate_size", 512},
      {"shared_expert_intermediate_size", 512}, {"ple_conv_kernel_size", 4},
  };
  for (size_t i = 0; i < sizeof dims / sizeof *dims; ++i) {
    const json_t *v = json_object_get(config, dims[i].key);
    if (v && (!json_is_integer(v) || json_integer_value(v) != dims[i].value))
      return dims[i].key;
  }
  const json_t *bias = json_object_get(config, "attention_bias");
  if (bias && !json_is_false(bias))
    return "attention_bias";
  if (different_string(config, "hidden_act", "silu"))
    return "hidden_act";
  if (different_string(config, "output_gate_type", "sigmoid"))
    return "output_gate_type";
  if (different_number(config, "rms_norm_eps", 1e-6))
    return "rms_norm_eps";
  if (different_number(config, "partial_rotary_factor", 0.25))
    return "partial_rotary_factor";
  if (different_number(config, "rope_theta", 10000000))
    return "rope_theta";
  const char *keys[] = {"rope_parameters", "rope_scaling"};
  for (size_t i = 0; i < sizeof keys / sizeof *keys; ++i) {
    const json_t *rope = json_object_get(config, keys[i]);
    if (rope && !json_is_null(rope) &&
        (!json_is_object(rope) || different_number(rope, "rope_theta", 10000000) ||
         different_number(rope, "partial_rotary_factor", 0.25) ||
         different_string(rope, "type", "default") ||
         different_string(rope, "rope_type", "default") ||
         different_number(rope, "factor", 1)))
      return keys[i];
  }
  return NULL;
}

int qwen4_layer_kinds(const char *directory, uint8_t *kinds, uint32_t *ple_layer,
                      char *error, size_t size) {
  json_t *root;
  json_t *config = text_config(directory, &root, error, size);
  if (!config)
    return -1;
  json_t *oqh = json_object_get(root, "omlx_oqh");
  if (oqh && json_integer_value(json_object_get(oqh, "version")) != 2) {
    json_decref(root);
    return fail(error, size, "Qwen4 requires oQh trellis version 2");
  }
  const char *bad = unsupported_layout(config);
  if (bad) {
    json_decref(root);
    return fail(error, size, "unsupported Qwen4 configuration: %s", bad);
  }
  json_t *types = json_object_get(config, "layer_types");
  json_t *ple = json_object_get(config, "ple_layer_ids");
  int status = json_array_size(types) == LAYERS && json_array_size(ple) == 1 &&
                       json_integer_value(json_array_get(ple, 0)) == 2
                   ? 0
                   : -1;
  for (uint32_t i = 0; !status && i < LAYERS; ++i) {
    const char *kind = json_string_value(json_array_get(types, i));
    if (kind && !strcmp(kind, "linear_attention"))
      kinds[i] = QD_LINEAR;
    else if (kind && !strcmp(kind, "full_attention"))
      kinds[i] = QD_ATTENTION;
    else {
      json_decref(root);
      return fail(error, size, "unsupported Qwen4 configuration: layer_types[%u]", i);
    }
  }
  json_decref(root);
  *ple_layer = 1;
  return status ? fail(error, size, "unsupported Qwen4 layer configuration") : 0;
}
