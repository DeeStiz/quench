// Qwen4 config.json checks that need no GPU, shared by the engine
// (src/engine.c) and quench check (src/plan_qwen4.c).
#include "qwen4_config.h"
#include "decode_graph.h"
#include "gguf_model.h"

#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static int fail(char *error, size_t size, const char *format, ...) {
  va_list args;
  va_start(args, format);
  if (size)
    vsnprintf(error, size, format, args);
  va_end(args);
  return -1;
}

#define STEM "unsupported Qwen4 configuration: "

// The value as config.json wrote it, for a message.
static const char *shown(const json_t *value, char *text, size_t size) {
  if (json_is_string(value))
    snprintf(text, size, "\"%.40s\"", json_string_value(value));
  else if (json_is_integer(value))
    snprintf(text, size, "%lld", (long long)json_integer_value(value));
  else if (json_is_real(value))
    snprintf(text, size, "%g", json_real_value(value));
  else
    snprintf(text, size, "%s", json_is_true(value)    ? "true"
                               : json_is_false(value) ? "false"
                               : json_is_null(value)  ? "null"
                               : json_is_array(value) ? "a list"
                                                      : "an object");
  return text;
}

// Sizes the graph builder and the Metal kernels are written for
// (docs/qwen4-dimensions.md has the kernels and constants behind each
// reason). A checkpoint may omit a redundant dimension; one it declares must
// be the integer here.
static const struct {
  const char *key;
  int value;
  const char *reason;
} k_sizes[] = {
    {"hidden_size", Q4_HIDDEN,
     "the hyper-connection, DeltaNet, MoE, PLE and vocabulary kernels are written for "
     "2048-wide rows"},
    {"hc_count", Q4_HC_COUNT,
     "the hyper-connection kernels mix 4 residual streams (8192 values a row)"},
    {"hc_lowrank", Q4_HC_LOWRANK,
     "the hyper-connection kernels are written for a 256-wide mixing bottleneck"},
    {"num_attention_heads", Q4_HEADS, "the attention kernels are written for 16 query heads"},
    {"num_key_value_heads", Q4_KV_HEADS,
     "the attention kernels and the KV cache are written for 2 key/value heads"},
    {"head_dim", Q4_HEAD_DIM,
     "the attention kernels and the KV cache are written for 256-wide heads"},
    {"linear_conv_kernel_dim", Q4_LINEAR_CONV_KERNEL,
     "the causal_conv kernels keep 3 prior rows (a 4-tap convolution)"},
    {"linear_key_head_dim", Q4_LINEAR_KEY_HEAD_DIM,
     "the DeltaNet kernels hold a 128x128 recurrent state per value head"},
    {"linear_value_head_dim", Q4_LINEAR_VALUE_HEAD_DIM,
     "the DeltaNet kernels hold a 128x128 recurrent state per value head"},
    {"linear_num_key_heads", Q4_LINEAR_KEY_HEADS,
     "the DeltaNet kernels are written for 16 key heads shared by 32 value heads"},
    {"linear_num_value_heads", Q4_LINEAR_VALUE_HEADS,
     "the DeltaNet kernels are written for 32 value heads"},
    {"indexer_budget", Q4_INDEXER_BUDGET,
     "the select_blocks kernels pick 512 index blocks of 4 positions (2048 keys)"},
    {"indexer_compress_ratio", Q4_INDEXER_RATIO,
     "pool_index pools 4 positions into each index block"},
    {"indexer_head_dim", Q4_INDEXER_HEAD_DIM,
     "the index kernels are written for 128-wide index heads"},
    {"indexer_n_heads", Q4_INDEXER_HEADS,
     "the index kernels score 4 query heads (512 of index_qk_proj's 640 columns)"},
    {"indexer_kv_heads", Q4_INDEXER_KV_HEADS,
     "the index kernels pool 1 key head (128 of index_qk_proj's 640 columns)"},
    {"num_experts", Q4_EXPERTS,
     "the router and expert-offset kernels are written for 256 experts"},
    {"num_experts_per_tok", Q4_TOP_EXPERTS,
     "routing and the routed-expert kernels are written for the top 8 experts"},
    {"moe_intermediate_size", Q4_EXPERT_WIDTH,
     "the routed-expert kernels are written for 512-wide experts"},
    {"shared_expert_intermediate_size", Q4_SHARED_EXPERT_WIDTH,
     "the shared-expert kernels are written for a 512-wide expert"},
    {"ple_conv_kernel_size", Q4_PLE_CONV_KERNEL,
     "ple_conv keeps 3 prior rows (a 4-tap convolution)"},
    {"ple_embed_dim", Q4_PLE_EMBED,
     "the PLE kernels are written for 2048-wide n-gram embeddings (16 heads of 128)"},
    {"ngram_size", Q4_PLE_NGRAM, "the PLE lookup hashes token pairs and triples"},
    {"heads_per_ngram", Q4_PLE_HEADS_PER_NGRAM,
     "the PLE lookup reads 8 pair heads and 8 triple heads"},
    {"vocab_size", Q4_VOCAB_IDS,
     "the embedding, output head and argmax kernels are bound for 248320 IDs"},
};

static int sizes(const json_t *config, char *error, size_t size) {
  char text[64];
  for (size_t i = 0; i < sizeof k_sizes / sizeof *k_sizes; ++i) {
    const json_t *v = json_object_get(config, k_sizes[i].key);
    if (!v)
      continue;
    if (!json_is_integer(v))
      return fail(error, size, STEM "%s %s: it must be the integer %d", k_sizes[i].key,
                  shown(v, text, sizeof text), k_sizes[i].value);
    if (json_integer_value(v) != k_sizes[i].value)
      return fail(error, size, STEM "%s %s: %s", k_sizes[i].key, shown(v, text, sizeof text),
                  k_sizes[i].reason);
  }
  return 0;
}

// A declared number or string that is not the one the kernels compute with.
// prefix names an enclosing object ("rope_parameters.") or is empty.
static int number(const json_t *object, const char *prefix, const char *key,
                  double expected, const char *reason, char *error, size_t size) {
  char text[64];
  const json_t *v = json_object_get(object, key);
  if (!v || (json_is_number(v) && json_number_value(v) == expected))
    return 0;
  return fail(error, size, STEM "%s%s %s: %s", prefix, key, shown(v, text, sizeof text), reason);
}

static int string(const json_t *object, const char *prefix, const char *key,
                  const char *expected, const char *reason, char *error, size_t size) {
  char text[64];
  const json_t *v = json_object_get(object, key);
  if (!v || (json_is_string(v) && !strcmp(json_string_value(v), expected)))
    return 0;
  return fail(error, size, STEM "%s%s %s: %s", prefix, key, shown(v, text, sizeof text), reason);
}

static const char k_theta[] = "normalize_rope rotates with base 1e7";
static const char k_rotary[] =
    "normalize_rope rotates the first quarter (64) of each 256-wide head";
static const char k_plain_rope[] = "only the default, unscaled rotary embedding is implemented";

// Arithmetic the kernels fix: not sizes, so no table could make them free.
static int numerics(const json_t *config, char *error, size_t size) {
  char text[64];
  const json_t *bias = json_object_get(config, "attention_bias");
  if (bias && !json_is_false(bias))
    return fail(error, size,
                STEM "attention_bias %s: the attention projections are read without "
                     "bias tensors",
                shown(bias, text, sizeof text));
  if (string(config, "", "hidden_act", "silu",
             "the expert kernels compute SiLU-gated products (swiglu)", error, size) ||
      string(config, "", "output_gate_type", "sigmoid",
             "the attention and DeltaNet output gates are sigmoid", error, size) ||
      number(config, "", "rms_norm_eps", 1e-6, "the norm kernels add 1e-6", error, size) ||
      number(config, "", "partial_rotary_factor", 0.25, k_rotary, error, size) ||
      number(config, "", "rope_theta", 10000000, k_theta, error, size))
    return -1;
  static const char *const keys[] = {"rope_parameters", "rope_scaling"};
  for (size_t i = 0; i < sizeof keys / sizeof *keys; ++i) {
    const json_t *rope = json_object_get(config, keys[i]);
    if (!rope || json_is_null(rope))
      continue;
    if (!json_is_object(rope))
      return fail(error, size, STEM "%s %s: it must be an object", keys[i],
                  shown(rope, text, sizeof text));
    char prefix[32];
    snprintf(prefix, sizeof prefix, "%s.", keys[i]);
    if (number(rope, prefix, "rope_theta", 10000000, k_theta, error, size) ||
        number(rope, prefix, "partial_rotary_factor", 0.25, k_rotary, error, size) ||
        string(rope, prefix, "type", "default", k_plain_rope, error, size) ||
        string(rope, prefix, "rope_type", "default", k_plain_rope, error, size) ||
        number(rope, prefix, "factor", 1, k_plain_rope, error, size))
      return -1;
  }
  return 0;
}

// The layer count and the order of layer kinds are read here; the graph
// builder, parking and the planner size their per-layer tables from them.
static int layers(const json_t *config, qwen4_config *c, char *error, size_t size) {
  char text[64];
  const json_t *types = json_object_get(config, "layer_types");
  const json_t *declared = json_object_get(config, "num_hidden_layers");
  if (!json_is_array(types) || !json_array_size(types))
    return fail(error, size,
                STEM "layer_types is missing: the graph needs linear_attention or "
                     "full_attention for every layer");
  size_t count = json_array_size(types);
  if (declared && (!json_is_integer(declared) ||
                   json_integer_value(declared) != (json_int_t)count))
    return fail(error, size, STEM "num_hidden_layers %s: layer_types lists %zu layers",
                shown(declared, text, sizeof text), count);
  if (count > Q4_MAX_LAYERS)
    return fail(error, size,
                STEM "%s %zu: the graph builder's binding table and the parking "
                     "tables hold at most %d layers",
                declared ? "num_hidden_layers" : "layer_types", count, Q4_MAX_LAYERS);
  c->layers = (uint32_t)count;
  for (uint32_t i = 0; i < c->layers; ++i) {
    const json_t *entry = json_array_get(types, i);
    const char *kind = json_string_value(entry);
    if (kind && !strcmp(kind, "linear_attention")) {
      c->kinds[i] = QD_LINEAR;
      ++c->linear_layers;
    } else if (kind && !strcmp(kind, "full_attention")) {
      c->kinds[i] = QD_ATTENTION;
      ++c->attention_layers;
    } else {
      return fail(error, size,
                  STEM "layer_types[%u] %s: the graph has linear_attention and "
                       "full_attention layers",
                  i, shown(entry, text, sizeof text));
    }
  }
  // One of each: parking and the memory plan are written for a model with
  // both recurrent state and attention caches. That also gives the PLE block
  // its layer 1.
  if (!c->linear_layers || !c->attention_layers)
    return fail(error, size,
                STEM "layer_types has no %s layer: the engine's state, parking and "
                     "memory plan need at least one layer of each kind",
                c->linear_layers ? "full_attention" : "linear_attention");
  // config.json numbers the PLE layer from 1; its tables and block are bound
  // by name to language_model.model.layers.1 (src/qwen4_ple.c).
  const json_t *ple = json_object_get(config, "ple_layer_ids");
  const json_t *id = json_array_get(ple, 0);
  if (json_array_size(ple) != 1 || !json_is_integer(id) ||
      json_integer_value(id) != Q4_PLE_LAYER + 1)
    return fail(error, size,
                STEM "ple_layer_ids %s: one PLE block is implemented, before layer 1 "
                     "(\"ple_layer_ids\": [2])",
                !ple ? "is missing" : json_array_size(ple) == 1 ? shown(id, text, sizeof text)
                                                                 : shown(ple, text, sizeof text));
  c->ple_layer = Q4_PLE_LAYER;
  return 0;
}

int qwen4_config_parse(const json_t *root, qwen4_config *c, char *error, size_t size) {
  memset(c, 0, sizeof *c);
  if (!json_is_object(root))
    return fail(error, size, STEM "config.json is not an object");
  const json_t *config = json_object_get(root, "text_config");
  if (!json_is_object(config))
    config = root;
  const json_t *oqh = json_object_get(root, "omlx_oqh");
  if (oqh && json_integer_value(json_object_get(oqh, "version")) != 2)
    return fail(error, size, "Qwen4 requires oQh trellis version 2");
  if (sizes(config, error, size) || numerics(config, error, size) ||
      layers(config, c, error, size))
    return -1;
  return 0;
}

int qwen4_config_read(const char *directory, qwen4_config *c, char *error, size_t size) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t e;
  json_t *root = qd_load_model_json(path, 0, &e);
  if (!root) {
    memset(c, 0, sizeof *c);
    return fail(error, size, "%s: %s", path, e.text);
  }
  int status = qwen4_config_parse(root, c, error, size);
  json_decref(root);
  return status;
}

int qwen4_config_taps(uint32_t layers, const uint32_t *taps, uint32_t count, char *error,
                      size_t size) {
  for (uint32_t i = 0; i < count; ++i)
    if (taps[i] >= layers)
      return fail(error, size,
                  "the DFlash2 draft reads the residual entering layer %u, but the model "
                  "has %u layers (target_layer_ids[%u] is %u)",
                  taps[i], layers, i, taps[i] - 1);
  return 0;
}
