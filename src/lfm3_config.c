// LFM3 configuration and tensor check. See lfm3_config.h.
#include "lfm3_config.h"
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

static int get_uint(const json_t *o, const char *key, uint32_t *out, char *error, size_t size) {
  const json_t *v = json_object_get(o, key);
  if (!json_is_integer(v) || json_integer_value(v) <= 0 || json_integer_value(v) > INT32_MAX)
    return fail(error, size, "config.json: %s must be a positive integer", key);
  *out = (uint32_t)json_integer_value(v);
  return 0;
}

static int get_float(const json_t *o, const char *key, double fallback, float *out, char *error,
                     size_t size) {
  const json_t *v = json_object_get(o, key);
  double d = v ? json_is_number(v) ? json_number_value(v) : -1.0 : fallback;
  if (!(d > 0.0) || !isfinite((float)d))
    return fail(error, size, "config.json: %s must be a positive number", key);
  *out = (float)d;
  return 0;
}

static int get_rope(const json_t *text, const char *kind, uint32_t D, float *theta, uint32_t *rot,
                    char *error, size_t size) {
  const json_t *r = json_object_get(json_object_get(text, "rope_parameters"), kind);
  const char *type = json_string_value(json_object_get(r, "rope_type"));
  float partial;
  if (!json_is_object(r) || (type && strcmp(type, "default")))
    return fail(error, size, "config.json: rope_parameters.%s must be a default rotary embedding",
                kind);
  if (get_float(r, "rope_theta", -1.0, theta, error, size) ||
      get_float(r, "partial_rotary_factor", 1.0, &partial, error, size))
    return -1;
  *rot = (uint32_t)((float)D * partial) / 2u * 2u;
  if (*rot < 2u || *rot > D)
    return fail(error, size, "config.json: rope_parameters.%s.partial_rotary_factor is %g", kind,
                (double)partial);
  return 0;
}

static int parse(const json_t *root, lfm3_config *c, char *error, size_t size) {
  const char *type = json_string_value(json_object_get(root, "model_type"));
  const json_t *t = json_object_get(root, "text_config");
  const char *inner = json_string_value(json_object_get(t, "model_type"));
  if (!type || strcmp(type, "lfm3_vl") || !inner || strcmp(inner, "lfm3"))
    return fail(error, size, "config.json: expected model_type lfm3_vl with an lfm3 text_config");
  if (get_uint(t, "hidden_size", &c->hidden, error, size) ||
      get_uint(t, "intermediate_size", &c->inter, error, size) ||
      get_uint(t, "vocab_size", &c->vocab, error, size) ||
      get_uint(t, "num_hidden_layers", &c->layers, error, size) ||
      get_uint(t, "num_attention_heads", &c->heads, error, size) ||
      get_uint(t, "num_key_value_heads", &c->kv_heads, error, size) ||
      get_uint(t, "head_dim", &c->head_dim, error, size) ||
      get_uint(t, "conv_L_cache", &c->conv_kernel, error, size) ||
      get_uint(t, "sliding_window", &c->window, error, size) ||
      get_uint(t, "max_position_embeddings", &c->max_positions, error, size) ||
      get_uint(root, "image_token_id", &c->image_token, error, size) ||
      get_float(t, "norm_eps", -1.0, &c->eps, error, size))
    return -1;
  if (json_is_true(json_object_get(t, "conv_bias")))
    return fail(error, size, "config.json: conv_bias is not supported");
  if (!json_is_true(json_object_get(t, "use_sandwich_norm")))
    return fail(error, size, "config.json: use_sandwich_norm must be true");
  if (!json_is_true(json_object_get(t, "tie_word_embeddings")))
    return fail(error, size, "config.json: tie_word_embeddings must be true");
  const json_t *quant = json_object_get(root, "quantization");
  const char *mode = json_string_value(json_object_get(quant, "mode"));
  if (mode && strcmp(mode, "affine"))
    return fail(error, size, "config.json: quantization mode '%s' is not supported", mode);
  // Bounds first: the products below stay inside 32 bits.
  if (c->hidden > 16384 || c->inter > 65536 || c->vocab > 1u << 20 || c->heads > 128 ||
      c->head_dim != LFM3_HEAD_DIM || c->kv_heads > c->heads || c->heads % c->kv_heads ||
      c->hidden % 256 || c->inter % 256 || c->vocab % 8 || c->conv_kernel < 2 ||
      c->conv_kernel > 8 || c->layers > LFM3_MAX_LAYERS)
    return fail(error, size,
                "config.json: unsupported LFM3 dimensions (hidden %u, intermediate %u, vocab %u, "
                "layers %u, heads %u/%u x %u, conv %u)",
                c->hidden, c->inter, c->vocab, c->layers, c->heads, c->kv_heads, c->head_dim,
                c->conv_kernel);
  if (c->image_token >= c->vocab)
    return fail(error, size, "config.json: image_token_id is outside the vocabulary");
  const json_t *kinds = json_object_get(t, "layer_types");
  if (json_array_size(kinds) != c->layers)
    return fail(error, size, "config.json: layer_types must list %u layers", c->layers);
  for (uint32_t i = 0; i < c->layers; ++i) {
    const char *k = json_string_value(json_array_get(kinds, i));
    if (k && !strcmp(k, "conv"))
      c->kind[i] = LFM3_CONV, ++c->convs;
    else if (k && !strcmp(k, "full_attention"))
      c->kind[i] = LFM3_FULL, ++c->fulls;
    else if (k && !strcmp(k, "sliding_attention"))
      c->kind[i] = LFM3_SLIDING, ++c->slidings;
    else
      return fail(error, size, "config.json: layer_types[%u] is '%s'", i, k ? k : "");
  }
  if ((c->fulls &&
       get_rope(t, "full_attention", c->head_dim, &c->full_theta, &c->full_rot, error, size)) ||
      (c->slidings && get_rope(t, "sliding_attention", c->head_dim, &c->sliding_theta,
                               &c->sliding_rot, error, size)))
    return -1;
  return 0;
}

int lfm3_config_load(const char *directory, lfm3_config *c, char *error, size_t size) {
  memset(c, 0, sizeof *c);
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *root = qd_load_model_json(path, 0, &je);
  if (!json_is_object(root)) {
    json_decref(root);
    return fail(error, size, "cannot read %s: %s", path, root ? "not an object" : je.text);
  }
  int status = parse(root, c, error, size);
  json_decref(root);
  return status;
}

int lfm3_matrix_format(uint32_t dtype, uint64_t columns, uint64_t scale_columns, uint32_t K,
                       uint32_t *bits, uint32_t *group) {
  *bits = *group = 0;
  if (dtype == QD_TYPE_BF16)
    return columns == K && !scale_columns ? 0 : -1;
  if (dtype != QD_TYPE_U32 || !scale_columns || K % scale_columns)
    return -1;
  *group = (uint32_t)(K / scale_columns);
  *bits = columns == K / 8u ? 4u : columns == K / 4u ? 8u : 0u;
  return *bits && (*group == 32 || *group == 64 || *group == 128) ? 0 : -1;
}

static const char *const k_prefixes[] = {"model.language_model.", "language_model.model."};

static const qd_tensor *find(const qd_checkpoint *ck, const char *name) {
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (!strcmp(t->name, name))
      return t;
  }
  return NULL;
}

const char *lfm3_prefix(const qd_checkpoint *ck) {
  for (size_t i = 0; i < sizeof k_prefixes / sizeof *k_prefixes; ++i) {
    char name[96];
    snprintf(name, sizeof name, "%sembed_tokens.weight", k_prefixes[i]);
    if (find(ck, name))
      return k_prefixes[i];
  }
  return NULL;
}

typedef struct {
  const qd_checkpoint *ck;
  const char *prefix;
  uint32_t found;
  char *error;
  size_t size;
} checker;

// layer < 0: a name directly under the prefix.
static const qd_tensor *get(checker *k, int layer, const char *name, const char *field) {
  char full[256];
  if (layer < 0)
    snprintf(full, sizeof full, "%s%s.%s", k->prefix, name, field);
  else
    snprintf(full, sizeof full, "%slayers.%d.%s.%s", k->prefix, layer, name, field);
  const qd_tensor *t = find(k->ck, full);
  if (t && t->offset % 8u) {
    fail(k->error, k->size, "%s: file offset %llu is not 8-byte aligned", full,
         (unsigned long long)t->offset);
    return NULL;
  }
  if (t)
    ++k->found;
  else
    fail(k->error, k->size, "missing tensor %s", full);
  return t;
}

static int vector(checker *k, int layer, const char *name, uint32_t n) {
  const qd_tensor *t = get(k, layer, name, "weight");
  if (!t)
    return -1;
  if (t->dtype != QD_TYPE_BF16 || t->rank != 1 || t->rows != n)
    return fail(k->error, k->size, "%s: expected BF16 [%u]", t->name, n);
  return 0;
}

static int matrix(checker *k, int layer, const char *name, uint32_t n, uint32_t K) {
  const qd_tensor *t = get(k, layer, name, "weight"), *s = NULL, *b = NULL;
  if (!t || (t->dtype == QD_TYPE_U32 &&
             (!(s = get(k, layer, name, "scales")) || !(b = get(k, layer, name, "biases")))))
    return -1;
  uint32_t bits, group;
  if (t->rank != 2 || t->rows != n ||
      lfm3_matrix_format(t->dtype, t->columns, s ? s->columns : 0, K, &bits, &group))
    return fail(k->error, k->size,
                "%s: expected [%u, %u] as BF16 or as MLX affine 4 or 8-bit codes in groups of 32, "
                "64 or 128",
                t->name, n, K);
  if (s && (s->dtype != QD_TYPE_BF16 || b->dtype != QD_TYPE_BF16 || s->rank != 2 ||
            b->rank != 2 || s->rows != n || b->rows != n || b->columns != s->columns))
    return fail(k->error, k->size, "%s: scales and biases must be BF16 [%u, %u]", t->name, n,
                K / group);
  return 0;
}

int lfm3_check_tensors(const lfm3_config *c, const qd_checkpoint *ck, char *error, size_t size) {
  checker k = {.ck = ck, .prefix = lfm3_prefix(ck), .error = error, .size = size};
  if (!k.prefix)
    return fail(error, size, "no LFM3 text decoder (model.language_model.* or "
                             "language_model.model.*)");
  uint32_t H = c->hidden, Q = lfm3_q_dim(c), KV = lfm3_kv_dim(c), D = c->head_dim;
  if (matrix(&k, -1, "embed_tokens", c->vocab, H) || vector(&k, -1, "embedding_norm", H))
    return -1;
  for (int i = 0; i < (int)c->layers; ++i) {
    if (vector(&k, i, "operator_norm", H) || vector(&k, i, "post_operator_norm", H) ||
        vector(&k, i, "ffn_norm", H) || vector(&k, i, "post_ffn_norm", H) ||
        matrix(&k, i, "feed_forward.w1", c->inter, H) ||
        matrix(&k, i, "feed_forward.w3", c->inter, H) ||
        matrix(&k, i, "feed_forward.w2", H, c->inter))
      return -1;
    if (c->kind[i] == LFM3_CONV) {
      if (matrix(&k, i, "conv.in_proj", 3u * H, H) || matrix(&k, i, "conv.out_proj", H, H))
        return -1;
      // [H, 1, K] in the original and [H, K, 1] in MLX exports: the same bytes.
      const qd_tensor *t = get(&k, i, "conv.conv", "weight");
      if (!t)
        return -1;
      if (t->dtype != QD_TYPE_BF16 || t->rank != 3 || t->rows != H ||
          (t->columns != 1 && t->columns != c->conv_kernel) ||
          t->bytes != (uint64_t)H * c->conv_kernel * 2u)
        return fail(error, size, "%s: expected a BF16 depthwise kernel of %u taps", t->name,
                    c->conv_kernel);
    } else if (matrix(&k, i, "self_attn.q_proj", Q, H) ||
               matrix(&k, i, "self_attn.k_proj", KV, H) ||
               matrix(&k, i, "self_attn.v_proj", KV, H) ||
               matrix(&k, i, "self_attn.o_proj", H, Q) ||
               matrix(&k, i, "self_attn.gate_proj", c->heads, H) ||
               vector(&k, i, "self_attn.q_norm", D) || vector(&k, i, "self_attn.k_norm", D)) {
      return -1;
    }
  }
  uint32_t text = 0;
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i)
    text += qd_checkpoint_tensor(ck, i)->component == QD_BACKBONE;
  // Names are unique, so any surplus is a tensor this decoder does not know.
  if (text != k.found)
    return fail(error, size, "%u text tensors, but this LFM3 decoder uses %u", text, k.found);
  return 0;
}

int lfm3_validate_checkpoint(const char *directory, char *error, size_t size) {
  lfm3_config c;
  if (lfm3_config_load(directory, &c, error, size))
    return -1;
  qd_checkpoint *ck = qd_checkpoint_open(directory, error, size);
  if (!ck)
    return -1;
  int status = lfm3_check_tensors(&c, ck, error, size);
  qd_checkpoint_close(ck);
  return status;
}
