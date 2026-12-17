// CPU only. The Qwen4 config check (src/qwen4_config.c) over a matrix of
// configurations: the released shape and every layer count and layer order
// the engine takes are accepted; every setting the kernels fix is refused
// when it changes, with the field named.
#include "../src/qwen4_config.h"
#include "../src/decode_graph.h"

#include <jansson.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

#define EXPECT(condition, ...)                                                   \
  do {                                                                           \
    if (!(condition)) {                                                          \
      fprintf(stderr, "qwen4_dims_test:%d: ", __LINE__);                         \
      fprintf(stderr, __VA_ARGS__);                                              \
      fprintf(stderr, " (%s)\n", #condition);                                    \
      ++failures;                                                                \
    }                                                                            \
  } while (0)

// The text settings every released Qwen4-35B-A3B export declares.
static const char k_released[] =
    "{\"model_type\":\"qwen4_moe_text\",\"num_hidden_layers\":40,\"hidden_size\":2048,"
    "\"hc_count\":4,\"hc_lowrank\":256,\"num_attention_heads\":16,"
    "\"num_key_value_heads\":2,\"head_dim\":256,\"linear_conv_kernel_dim\":4,"
    "\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,"
    "\"linear_num_key_heads\":16,\"linear_num_value_heads\":32,\"indexer_budget\":2048,"
    "\"indexer_compress_ratio\":4,\"indexer_head_dim\":128,\"indexer_n_heads\":4,"
    "\"indexer_kv_heads\":1,\"num_experts\":256,\"num_experts_per_tok\":8,"
    "\"moe_intermediate_size\":512,\"shared_expert_intermediate_size\":512,"
    "\"ple_conv_kernel_size\":4,\"ple_embed_dim\":2048,\"ngram_size\":3,"
    "\"heads_per_ngram\":8,\"vocab_size\":248320,\"attention_bias\":false,"
    "\"hidden_act\":\"silu\",\"output_gate_type\":\"sigmoid\",\"rms_norm_eps\":1e-06,"
    "\"partial_rotary_factor\":0.25,\"ple_layer_ids\":[2],"
    "\"rope_parameters\":{\"mrope_interleaved\":true,\"mrope_section\":[11,11,10],"
    "\"partial_rotary_factor\":0.25,\"rope_theta\":10000000,\"type\":\"default\"}}";

// The released settings with layer_types of the pattern ('L' or 'A' per
// layer, repeated to layers) and num_hidden_layers to match.
static json_t *config(uint32_t layers, const char *pattern) {
  json_error_t e;
  json_t *c = json_loads(k_released, 0, &e);
  if (!c) {
    fprintf(stderr, "qwen4_dims_test: %s\n", e.text);
    exit(1);
  }
  json_t *types = json_array();
  size_t n = strlen(pattern);
  for (uint32_t i = 0; i < layers; ++i)
    json_array_append_new(types, json_string(pattern[i % n] == 'A' ? "full_attention"
                                                                   : "linear_attention"));
  json_object_set_new(c, "layer_types", types);
  json_object_set_new(c, "num_hidden_layers", json_integer(layers));
  return c;
}

static void accepted(json_t *root, uint32_t layers, const char *pattern, const char *what) {
  qwen4_config c;
  char error[512] = "";
  int status = qwen4_config_parse(root, &c, error, sizeof error);
  EXPECT(!status, "%s was refused: %s", what, error);
  if (!status) {
    size_t n = strlen(pattern);
    uint32_t linear = 0, attention = 0;
    EXPECT(c.layers == layers && c.ple_layer == 1, "%s: %u layers, PLE layer %u", what,
           c.layers, c.ple_layer);
    for (uint32_t i = 0; i < layers && i < c.layers; ++i) {
      uint8_t kind = pattern[i % n] == 'A' ? QD_ATTENTION : QD_LINEAR;
      EXPECT(c.kinds[i] == kind, "%s: layer %u has kind %u", what, i, c.kinds[i]);
      linear += kind == QD_LINEAR, attention += kind == QD_ATTENTION;
    }
    EXPECT(c.linear_layers == linear && c.attention_layers == attention,
           "%s: %u linear and %u attention layers", what, c.linear_layers,
           c.attention_layers);
  }
  json_decref(root);
}

// The check must fail with "unsupported Qwen4 configuration: <field>" and
// mention every fragment (the offending value, the reason).
static void refused(json_t *root, const char *field, const char *fragment, const char *why) {
  qwen4_config c;
  char error[512] = "", stem[160];
  snprintf(stem, sizeof stem, "unsupported Qwen4 configuration: %s", field);
  int status = qwen4_config_parse(root, &c, error, sizeof error);
  EXPECT(status == -1, "%s (%s) was accepted", field, why);
  EXPECT(!strncmp(error, stem, strlen(stem)), "%s: the message does not name the field: %s",
         field, error);
  EXPECT(!fragment || strstr(error, fragment), "%s: \"%s\" is missing from: %s", field,
         fragment, error);
  json_decref(root);
}

static json_t *with(const char *key, json_t *value) {
  json_t *c = config(40, "LLLA");
  json_object_set_new(c, key, value);
  return c;
}

static json_t *nested(json_t *text) {
  json_t *root = json_object();
  json_object_set_new(root, "model_type", json_string("qwen4_moe"));
  json_object_set_new(root, "text_config", text);
  return root;
}

static json_t *parsed(const char *text) {
  json_error_t e;
  json_t *v = json_loads(text, JSON_DECODE_ANY, &e);
  if (!v) {
    fprintf(stderr, "qwen4_dims_test: %s: %s\n", text, e.text);
    exit(1);
  }
  return v;
}

int main(void) {
  // The released shape, at the top level and under text_config, and a
  // checkpoint that declares only what the check cannot infer.
  accepted(config(40, "LLLA"), 40, "LLLA", "the released shape");
  accepted(nested(config(40, "LLLA")), 40, "LLLA", "the released shape under text_config");
  {
    json_t *bare = json_object(), *types = json_array();
    for (int i = 0; i < 40; ++i)
      json_array_append_new(types, json_string(i % 4 == 3 ? "full_attention"
                                                          : "linear_attention"));
    json_object_set_new(bare, "layer_types", types);
    json_object_set_new(bare, "ple_layer_ids", parsed("[2]"));
    accepted(bare, 40, "LLLA", "a config with only layer_types and ple_layer_ids");
  }

  // Free: the layer count from Q4_MIN_LAYERS to Q4_MAX_LAYERS and the order
  // of layer kinds, with num_hidden_layers present or not.
  static const struct {
    uint32_t layers;
    const char *pattern;
  } free_layers[] = {{Q4_MIN_LAYERS, "LA"}, {Q4_MIN_LAYERS, "AL"}, {3, "LLA"}, {8, "LLLA"},
                     {24, "LLLLLA"},        {36, "LLLA"},          {40, "AL"}, {40, "ALLL"},
                     {40, "LLLLLLLA"},      {41, "LLLAL"},         {44, "LLLA"},
                     {Q4_MAX_LAYERS, "LLLA"}, {Q4_MAX_LAYERS, "ALLLLLLLLLLLLLLLLLLLLLLL"}};
  for (size_t i = 0; i < sizeof free_layers / sizeof *free_layers; ++i) {
    char what[96];
    snprintf(what, sizeof what, "%u layers of %s", free_layers[i].layers,
             free_layers[i].pattern);
    accepted(config(free_layers[i].layers, free_layers[i].pattern), free_layers[i].layers,
             free_layers[i].pattern, what);
    json_t *undeclared = config(free_layers[i].layers, free_layers[i].pattern);
    json_object_del(undeclared, "num_hidden_layers");
    accepted(nested(undeclared), free_layers[i].layers, free_layers[i].pattern, what);
  }
  _Static_assert(Q4_MIN_LAYERS == 2 && Q4_MAX_LAYERS >= 48 && Q4_MAX_LAYERS <= 64,
                 "update the layer cases and docs/qwen4-dimensions.md with the limits");

  // Pinned sizes: each refused when it changes or is not an integer, naming
  // the field, the value and the size the kernels are written for.
  static const struct {
    const char *key;
    int value;
    const char *reason; // a fragment of the reason that names the fixed size
  } sizes[] = {{"hidden_size", 2048, "2048-wide rows"},
               {"hc_count", 4, "4 residual streams"},
               {"hc_lowrank", 256, "256-wide mixing bottleneck"},
               {"num_attention_heads", 16, "16 query heads"},
               {"num_key_value_heads", 2, "2 key/value heads"},
               {"head_dim", 256, "256-wide heads"},
               {"linear_conv_kernel_dim", 4, "4-tap"},
               {"linear_key_head_dim", 128, "128x128 recurrent state"},
               {"linear_value_head_dim", 128, "128x128 recurrent state"},
               {"linear_num_key_heads", 16, "16 key heads"},
               {"linear_num_value_heads", 32, "32 value heads"},
               {"indexer_budget", 2048, "2048 keys"},
               {"indexer_compress_ratio", 4, "4 positions"},
               {"indexer_head_dim", 128, "128-wide index heads"},
               {"indexer_n_heads", 4, "4 query heads"},
               {"indexer_kv_heads", 1, "1 key head"},
               {"num_experts", 256, "256 experts"},
               {"num_experts_per_tok", 8, "top 8 experts"},
               {"moe_intermediate_size", 512, "512-wide experts"},
               {"shared_expert_intermediate_size", 512, "512-wide expert"},
               {"ple_conv_kernel_size", 4, "4-tap"},
               {"ple_embed_dim", 2048, "2048-wide n-gram embeddings"},
               {"ngram_size", 3, "pairs and triples"},
               {"heads_per_ngram", 8, "8 pair heads"},
               {"vocab_size", 248320, "248320 IDs"}};
  for (size_t i = 0; i < sizeof sizes / sizeof *sizes; ++i) {
    char value[32], field[96];
    for (int j = 0; j < 3; ++j) { // doubled, zero, one less
      int changed = j == 0 ? sizes[i].value * 2 : j == 1 ? 0 : sizes[i].value - 1;
      snprintf(value, sizeof value, "%d", changed);
      snprintf(field, sizeof field, "%s %s:", sizes[i].key, value);
      refused(with(sizes[i].key, json_integer(changed)), field, sizes[i].reason, "changed");
      refused(nested(with(sizes[i].key, json_integer(changed))), field, sizes[i].reason,
              "changed under text_config");
    }
    refused(with(sizes[i].key, json_real(sizes[i].value)), sizes[i].key, "must be the integer",
            "a real number");
    snprintf(value, sizeof value, "%d", sizes[i].value);
    refused(with(sizes[i].key, json_string(value)), sizes[i].key, "must be the integer",
            "a string");
    // Omitted, the kernels' own size applies.
    json_t *omitted = config(40, "LLLA");
    json_object_del(omitted, sizes[i].key);
    accepted(omitted, 40, "LLLA", sizes[i].key);
  }

  // Pinned arithmetic.
  static const struct {
    const char *key, *value, *field, *reason;
  } numerics[] = {
      {"attention_bias", "true", "attention_bias true:", "without bias tensors"},
      {"attention_bias", "1", "attention_bias 1:", "without bias tensors"},
      {"hidden_act", "\"relu\"", "hidden_act \"relu\":", "SiLU"},
      {"hidden_act", "\"gelu_pytorch_tanh\"", "hidden_act", "SiLU"},
      {"output_gate_type", "\"softmax\"", "output_gate_type \"softmax\":", "sigmoid"},
      {"rms_norm_eps", "1e-5", "rms_norm_eps 1e-05:", "1e-6"},
      {"rms_norm_eps", "\"1e-6\"", "rms_norm_eps", "1e-6"},
      {"partial_rotary_factor", "0.5", "partial_rotary_factor 0.5:", "first quarter"},
      {"partial_rotary_factor", "1.0", "partial_rotary_factor 1:", "first quarter"},
      {"rope_theta", "10000", "rope_theta 10000:", "base 1e7"},
      {"rope_parameters", "{\"rope_theta\":10000}", "rope_parameters.rope_theta 10000:",
       "base 1e7"},
      {"rope_parameters", "{\"partial_rotary_factor\":0.5}",
       "rope_parameters.partial_rotary_factor 0.5:", "first quarter"},
      {"rope_parameters", "{\"type\":\"linear\"}", "rope_parameters.type \"linear\":",
       "default, unscaled"},
      {"rope_parameters", "{\"rope_type\":\"yarn\"}", "rope_parameters.rope_type \"yarn\":",
       "default, unscaled"},
      {"rope_parameters", "{\"factor\":2}", "rope_parameters.factor 2:", "default, unscaled"},
      {"rope_parameters", "[]", "rope_parameters a list:", "must be an object"},
      {"rope_scaling", "{\"type\":\"linear\",\"factor\":4}", "rope_scaling.type \"linear\":",
       "default, unscaled"},
      {"rope_scaling", "{\"factor\":0.5}", "rope_scaling.factor 0.5:", "default, unscaled"},
      {"rope_scaling", "\"yarn\"", "rope_scaling \"yarn\":", "must be an object"},
  };
  for (size_t i = 0; i < sizeof numerics / sizeof *numerics; ++i) {
    refused(with(numerics[i].key, parsed(numerics[i].value)), numerics[i].field,
            numerics[i].reason, numerics[i].value);
    refused(nested(with(numerics[i].key, parsed(numerics[i].value))), numerics[i].field,
            numerics[i].reason, numerics[i].value);
  }
  // The same settings spelled as the kernels compute them are fine.
  accepted(with("rope_theta", json_real(1e7)), 40, "LLLA", "rope_theta 1e7");
  accepted(with("rope_scaling", json_null()), 40, "LLLA", "rope_scaling null");
  accepted(with("rope_scaling", parsed("{\"rope_type\":\"default\",\"factor\":1}")), 40, "LLLA",
           "an unscaled rope_scaling");
  accepted(with("attention_bias", json_false()), 40, "LLLA", "attention_bias false");

  // Layers: the count must match layer_types, fit the tables and hold both
  // kinds; the PLE block stays before layer 1.
  char many[64], limit[64];
  snprintf(many, sizeof many, "num_hidden_layers %d:", Q4_MAX_LAYERS + 1);
  snprintf(limit, sizeof limit, "at most %d layers", Q4_MAX_LAYERS);
  refused(config(Q4_MAX_LAYERS + 1, "LLLA"), many, limit, "too many layers");
  {
    json_t *c = config(Q4_MAX_LAYERS + 4, "LLLA");
    json_object_del(c, "num_hidden_layers");
    snprintf(many, sizeof many, "layer_types %d:", Q4_MAX_LAYERS + 4);
    refused(c, many, limit, "too many layer_types");
    refused(config(200, "LLLA"), "num_hidden_layers 200:", "at most", "far too many layers");
  }
  refused(with("num_hidden_layers", json_integer(48)), "num_hidden_layers 48:",
          "layer_types lists 40 layers", "a count that disagrees with layer_types");
  refused(with("num_hidden_layers", json_real(40)), "num_hidden_layers 40:",
          "layer_types lists 40 layers", "a real layer count");
  refused(with("layer_types", json_null()), "layer_types is missing", NULL, "null layer_types");
  refused(with("layer_types", json_array()), "layer_types is missing", NULL, "no layers");
  {
    json_t *c = config(40, "LLLA");
    json_object_del(c, "layer_types");
    refused(c, "layer_types is missing", NULL, "no layer_types");
    c = config(40, "LLLA");
    json_array_set_new(json_object_get(c, "layer_types"), 3, json_string("other"));
    refused(c, "layer_types[3] \"other\":", "linear_attention and full_attention",
            "an unknown layer kind");
    c = config(40, "LLLA");
    json_array_set_new(json_object_get(c, "layer_types"), 0, json_null());
    refused(c, "layer_types[0] null:", NULL, "a null layer kind");
  }
  refused(config(40, "L"), "layer_types has no full_attention layer", "each kind",
          "only linear layers");
  refused(config(40, "A"), "layer_types has no linear_attention layer", "each kind",
          "only attention layers");
  refused(config(1, "L"), "layer_types has no full_attention layer", NULL, "one layer");
  refused(with("ple_layer_ids", parsed("[3]")), "ple_layer_ids 3:", "before layer 1",
          "another PLE layer");
  refused(with("ple_layer_ids", parsed("[2, 6]")), "ple_layer_ids a list:", "one PLE block",
          "two PLE layers");
  refused(with("ple_layer_ids", parsed("[]")), "ple_layer_ids a list:", "one PLE block",
          "no PLE layer");
  refused(with("ple_layer_ids", parsed("[2.0]")), "ple_layer_ids 2:", "before layer 1",
          "a real PLE layer");
  {
    json_t *c = config(40, "LLLA");
    json_object_del(c, "ple_layer_ids");
    refused(c, "ple_layer_ids is missing", "one PLE block", "no ple_layer_ids");
  }

  // oQh trellis exports: version 2 only (the message predates the stem).
  {
    qwen4_config c;
    char error[256];
    json_t *root = config(40, "LLLA");
    json_object_set_new(root, "omlx_oqh", parsed("{\"version\":2}"));
    EXPECT(!qwen4_config_parse(root, &c, error, sizeof error), "oQh version 2: %s", error);
    json_object_set_new(root, "omlx_oqh", parsed("{\"version\":3}"));
    EXPECT(qwen4_config_parse(root, &c, error, sizeof error) == -1 &&
               strstr(error, "trellis version 2"),
           "oQh version 3: %s", error);
    json_decref(root);
    root = parsed("[1]");
    EXPECT(qwen4_config_parse(root, &c, error, sizeof error) == -1, "a list was accepted");
    json_decref(root);
    EXPECT(qwen4_config_read("/nonexistent/qwen4", &c, error, sizeof error) == -1 &&
               strstr(error, "config.json"),
           "a missing directory: %s", error);
  }

  // DFlash2 taps: the released draft captures the residual entering layers
  // 20, 24, 28, 32 and 36 (target_layer_ids 19 to 35), so the trunk needs 37
  // layers or more.
  {
    static const uint32_t taps[5] = {20, 24, 28, 32, 36};
    char error[256] = "";
    EXPECT(!qwen4_config_taps(40, taps, 5, error, sizeof error), "40 layers: %s", error);
    EXPECT(!qwen4_config_taps(37, taps, 5, error, sizeof error), "37 layers: %s", error);
    EXPECT(!qwen4_config_taps(Q4_MAX_LAYERS, taps, 5, error, sizeof error), "the most layers");
    EXPECT(qwen4_config_taps(36, taps, 5, error, sizeof error) == -1 &&
               strstr(error, "layer 36") && strstr(error, "36 layers") &&
               strstr(error, "target_layer_ids[4] is 35"),
           "36 layers: %s", error);
    EXPECT(qwen4_config_taps(8, taps, 5, error, sizeof error) == -1 &&
               strstr(error, "layer 20"),
           "8 layers: %s", error);
  }

  if (failures) {
    fprintf(stderr, "qwen4_dims_test: %d failed\n", failures);
    return 1;
  }
  printf("qwen4 dims: the released shape and %zu layer layouts accepted; %zu sizes, %zu "
         "numeric settings and the layer limits refused by name\n",
         sizeof free_layers / sizeof *free_layers, sizeof sizes / sizeof *sizes,
         sizeof numerics / sizeof *numerics);
  return 0;
}
