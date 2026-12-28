// Muse Glimmer 1.5 configuration and tensor validator. See muse_glimmer_config.h.
#include "muse_glimmer_config.h"
#include "gguf_model.h"

#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(char *error, size_t size, const char *fmt, ...) {
  if (size) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
  }
  return -1;
}

static int req_uint(const json_t *obj, const char *key, uint32_t *out,
                    char *error, size_t size) {
  const json_t *v = json_object_get(obj, key);
  if (!json_is_integer(v) || json_integer_value(v) <= 0 ||
      json_integer_value(v) > (json_int_t)UINT32_MAX)
    return fail(error, size, "config.json: %s must be a positive integer", key);
  *out = (uint32_t)json_integer_value(v);
  return 0;
}

static int opt_uint(const json_t *obj, const char *key, uint32_t fallback,
                    uint32_t *out, char *error, size_t size) {
  const json_t *v = json_object_get(obj, key);
  if (!v || json_is_null(v)) {
    *out = fallback;
    return 0;
  }
  if (!json_is_integer(v) || json_integer_value(v) < 0 ||
      json_integer_value(v) > (json_int_t)UINT32_MAX)
    return fail(error, size, "config.json: %s must be a nonnegative integer", key);
  *out = (uint32_t)json_integer_value(v);
  return 0;
}

static int req_pos_float(const json_t *obj, const char *key, float *out,
                         char *error, size_t size) {
  const json_t *v = json_object_get(obj, key);
  if (!json_is_number(v))
    return fail(error, size, "config.json: %s must be a number", key);
  double d = json_number_value(v);
  if (!(d > 0.0) || !isfinite(d))
    return fail(error, size, "config.json: %s is %g; expected finite > 0", key, d);
  *out = (float)d;
  return 0;
}

mg15_projection mg15_layer_projection(const mg15_config *c, uint32_t which) {
  uint32_t H = c->hidden, FF = c->intermediate;
  uint32_t Q = mg15_q_dim(c), KV = mg15_kv_dim(c);
  switch (which) {
  case MG15_Q: return (mg15_projection){"self_attn.q_proj", Q, H};
  case MG15_K: return (mg15_projection){"self_attn.k_proj", KV, H};
  case MG15_V: return (mg15_projection){"self_attn.v_proj", KV, H};
  case MG15_GATE: return (mg15_projection){"self_attn.gate_proj", Q, H};
  case MG15_O: return (mg15_projection){"self_attn.o_proj", H, Q};
  case MG15_MLP_GATE: return (mg15_projection){"mlp.gate_proj", FF, H};
  case MG15_MLP_UP: return (mg15_projection){"mlp.up_proj", FF, H};
  default: return (mg15_projection){"mlp.down_proj", H, FF};
  }
}

// Entries of "quantization" are named after mlx-vlm's modules, with or
// without the leading "language_model.".
static int module_format(const json_t *quant, const char *module, qd_affine *out,
                         char *error, size_t size) {
  const char *bare = module + sizeof "language_model." - 1;
  const char *key = !json_object_get(quant, module) && json_object_get(quant, bare)
                        ? bare : module;
  if (qd_affine_parse(quant, module, key, out, error, size))
    return -1;
  if (out->lut)
    return fail(error, size, "%s uses lut4; Muse Glimmer reads MLX affine codes", module);
  return 0;
}

static int parse_formats(const json_t *quant, mg15_config *c, char *error,
                         size_t size) {
  if (module_format(quant, "language_model.model.embed_tokens", &c->embed, error, size) ||
      module_format(quant, "language_model.lm_head", &c->head, error, size))
    return -1;
  for (uint32_t i = 0; i < c->layers; ++i)
    for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w) {
      char module[96];
      snprintf(module, sizeof module, "language_model.model.layers.%u.%s", i,
               mg15_layer_projection(c, w).name);
      if (module_format(quant, module, &c->projection[i][w], error, size))
        return -1;
    }
  return 0;
}

static int check_quant(const json_t *root, mg15_config *c, char *error,
                       size_t size) {
  // MLX writes its settings as "quantization", usually copied to
  // quantization_config. The formats need the layer count: parse_formats.
  const json_t *mlx = json_object_get(root, "quantization");
  if (mlx && !json_is_null(mlx)) {
    c->affine = 1;
    return 0;
  }
  const json_t *qc = json_object_get(root, "quantization_config");
  if (!json_is_object(qc))
    return fail(error, size,
                "config.json: missing quantization_config; Quench supports "
                "Muse Glimmer 1.5 as fractional_q4 packed INT4 "
                "(meta-models/Muse-Glimmer-1.5-30B-INT4) or as " QD_AFFINE_SUPPORTED);
  const char *method = json_string_value(json_object_get(qc, "quant_method"));
  if (!method || strcmp(method, "fractional_q4"))
    return fail(error, size,
                "config.json: quantization_config.quant_method is '%s'; "
                "expected 'fractional_q4'",
                method ? method : "");
  const char *fmt = json_string_value(json_object_get(qc, "format"));
  if (!fmt || strcmp(fmt, "packed"))
    return fail(error, size,
                "config.json: quantization_config.format is '%s'; "
                "expected 'packed'",
                fmt ? fmt : "");
  uint32_t bits = 0, gs = 0;
  if (req_uint(qc, "bits", &bits, error, size) ||
      req_uint(qc, "group_size", &gs, error, size))
    return -1;
  if (bits != 4u)
    return fail(error, size,
                "config.json: quantization_config.bits is %u; expected 4", bits);
  if (gs != MG15_GROUP_SIZE)
    return fail(error, size,
                "config.json: quantization_config.group_size is %u; expected %u",
                gs, (unsigned)MG15_GROUP_SIZE);
  c->group_size = gs;
  return 0;
}

int mg15_parse_config(const char *directory, mg15_config *c, char *error,
                      size_t error_size) {
  memset(c, 0, sizeof *c);
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *root = qd_load_model_json(path, 0, &je);
  if (!json_is_object(root)) {
    json_decref(root);
    return fail(error, error_size, "cannot read %s: %s", path,
                root ? "not an object" : je.text);
  }
  int status = -1;
  const char *mt = json_string_value(json_object_get(root, "model_type"));
  const json_t *text = json_object_get(root, "text_config");
  const char *tmt = json_is_object(text)
                        ? json_string_value(json_object_get(text, "model_type"))
                        : NULL;
  if (mt && !strcmp(mt, "muse_glimmer")) {
    if (!json_is_object(text) || !tmt || strcmp(tmt, "muse_glimmer_text")) {
      fail(error, error_size,
           "config.json: expected text_config.model_type 'muse_glimmer_text'");
      goto done;
    }
  } else if (mt && !strcmp(mt, "muse_glimmer_text")) {
    if (text && !json_is_null(text)) {
      fail(error, error_size,
           "config.json: unexpected text_config on muse_glimmer_text checkpoint");
      goto done;
    }
    text = root;
  } else {
    fail(error, error_size,
         "config.json: unsupported model_type '%s' for Muse Glimmer 1.5",
         mt ? mt : "");
    goto done;
  }

  if (check_quant(root, c, error, error_size))
    goto done;

  if (req_uint(text, "hidden_size", &c->hidden, error, error_size) ||
      req_uint(text, "intermediate_size", &c->intermediate, error, error_size) ||
      req_uint(text, "vocab_size", &c->vocab, error, error_size) ||
      req_uint(text, "num_hidden_layers", &c->layers, error, error_size) ||
      req_uint(text, "num_attention_heads", &c->heads, error, error_size) ||
      req_uint(text, "num_key_value_heads", &c->kv_heads, error, error_size) ||
      req_uint(text, "head_dim", &c->head_dim, error, error_size) ||
      req_uint(text, "sliding_window", &c->sliding_window, error, error_size) ||
      req_uint(text, "max_position_embeddings", &c->max_positions, error, error_size) ||
      opt_uint(text, "bos_token_id", 200000u, &c->bos_token_id, error, error_size) ||
      opt_uint(text, "eos_token_id", 200001u, &c->eos_token_id, error, error_size) ||
      opt_uint(text, "pad_token_id", 200018u, &c->pad_token_id, error, error_size) ||
      req_pos_float(text, "rms_norm_eps", &c->rms_norm_eps, error, error_size) ||
      req_pos_float(text, "post_norm_eps", &c->post_norm_eps, error, error_size) ||
      req_pos_float(text, "qk_scale_factor", &c->qk_scale_factor, error, error_size) ||
      req_pos_float(text, "output_multiplier", &c->output_multiplier, error, error_size) ||
      req_pos_float(text, "final_logit_softcapping", &c->final_logit_softcapping, error, error_size))
    goto done;

  const char *act = json_string_value(json_object_get(text, "hidden_activation"));
  if (!act || strcmp(act, "silu")) {
    fail(error, error_size, "config.json: hidden_activation is '%s'; expected 'silu'",
         act ? act : "");
    goto done;
  }
  const json_t *abias = json_object_get(text, "attention_bias");
  if (abias && !json_is_false(abias)) {
    fail(error, error_size, "config.json: attention_bias must be false");
    goto done;
  }
  const json_t *tied = json_object_get(text, "tie_word_embeddings");
  if (tied && !json_is_false(tied)) {
    fail(error, error_size, "config.json: tie_word_embeddings must be false");
    goto done;
  }
  if (c->layers > MG15_MAX_LAYERS) {
    fail(error, error_size, "config.json: num_hidden_layers %u exceeds %u",
         c->layers, (unsigned)MG15_MAX_LAYERS);
    goto done;
  }
  if (c->head_dim != MG15_HEAD_DIM) {
    fail(error, error_size, "config.json: head_dim is %u; kernels require %u",
         c->head_dim, (unsigned)MG15_HEAD_DIM);
    goto done;
  }
  // The affine kernels read their inputs in steps of 512.
  const uint32_t step = c->affine ? 512u : MG15_GROUP_SIZE;
  if (c->hidden % step != 0 ||
      c->intermediate % step != 0 ||
      c->vocab % 64u != 0 ||
      c->heads % c->kv_heads != 0 ||
      c->heads / c->kv_heads > 32u ||
      ((uint64_t)c->heads * c->head_dim) % step != 0 ||
      ((uint64_t)c->kv_heads * c->head_dim) % MG15_GROUP_SIZE != 0) {
    fail(error, error_size,
         "config.json: unsupported Muse Glimmer dimensions "
         "(H=%u FF=%u V=%u heads=%u kv=%u hd=%u)",
         c->hidden, c->intermediate, c->vocab, c->heads, c->kv_heads, c->head_dim);
    goto done;
  }

  if (c->affine &&
      parse_formats(json_object_get(root, "quantization"), c, error, error_size))
    goto done;

  const char *pairs = json_string_value(json_object_get(text, "rotary_pairs"));
  c->adjacent_pairs = pairs && !strcmp(pairs, "adjacent");

  const json_t *types = json_object_get(text, "layer_types");
  const json_t *thetas = json_object_get(text, "layer_rope_theta");
  if (!json_is_array(types) || json_array_size(types) != c->layers) {
    fail(error, error_size,
         "config.json: layer_types must be an array of length %u", c->layers);
    goto done;
  }
  if (!json_is_array(thetas) || json_array_size(thetas) != c->layers) {
    fail(error, error_size,
         "config.json: layer_rope_theta must be an array of length %u", c->layers);
    goto done;
  }
  for (uint32_t i = 0; i < c->layers; ++i) {
    const char *kind = json_string_value(json_array_get(types, i));
    if (kind && !strcmp(kind, "sliding_attention"))
      c->is_sliding[i] = 1;
    else if (kind && !strcmp(kind, "full_attention"))
      c->is_sliding[i] = 0;
    else {
      fail(error, error_size, "config.json: layer_types[%u] is '%s'", i,
           kind ? kind : "");
      goto done;
    }
    const json_t *tv = json_array_get(thetas, i);
    if (!json_is_number(tv)) {
      fail(error, error_size, "config.json: layer_rope_theta[%u] must be a number", i);
      goto done;
    }
    double th = json_number_value(tv);
    if (!(th >= 0.0) || !isfinite(th)) {
      fail(error, error_size, "config.json: layer_rope_theta[%u] is %g", i, th);
      goto done;
    }
    if (!c->is_sliding[i] && th != 0.0) {
      fail(error, error_size,
           "config.json: layer_rope_theta[%u] is %g on full_attention (expected 0 NoPE)",
           i, th);
      goto done;
    }
    if (c->is_sliding[i] && th == 0.0) {
      fail(error, error_size,
           "config.json: layer_rope_theta[%u] is 0 on sliding_attention (expected > 0)",
           i);
      goto done;
    }
    c->rope_theta[i] = (float)th;
  }

  status = 0;
done:
  json_decref(root);
  return status;
}

typedef struct {
  const char *name;
  uint64_t rows, cols;
  uint8_t rank, dtype;
  uint8_t align8;
  qd_affine *format; // of an MLX affine matrix, else NULL
} expect_item;

typedef struct {
  expect_item *items;
  uint32_t count, cap;
} expect_list;

// Takes ownership of item.name, which is NULL when formatting it failed.
static int push_expect(expect_list *list, expect_item item) {
  if (!item.name)
    return -1;
  if (list->count == list->cap) {
    uint32_t cap = list->cap ? list->cap * 2 : 512;
    expect_item *g = realloc(list->items, cap * sizeof *g);
    if (!g) {
      free((void *)item.name);
      return -1;
    }
    list->items = g;
    list->cap = cap;
  }
  list->items[list->count++] = item;
  return 0;
}

static char *fmt_name(const char *fmt, ...) {
  char buf[256];
  va_list args;
  va_start(args, fmt);
  int n = vsnprintf(buf, sizeof buf, fmt, args);
  va_end(args);
  if (n < 0 || (size_t)n >= sizeof buf)
    return NULL;
  return strdup(buf);
}

// The three tensors of a [n, k] matrix, packed INT4 or in *format, or the one of a
// matrix in a packed type.
static int push_matrix(expect_list *list, const mg15_config *c, const char *module,
                       uint32_t n, uint32_t k, qd_affine *format) {
#define TENSOR(LEAF, COLUMNS, DTYPE, ALIGN8, FORMAT)                            \
  push_expect(list, (expect_item){fmt_name("%s." LEAF, module), n, COLUMNS, 2,   \
                                  DTYPE, ALIGN8, FORMAT})
  if (!c->affine)
    return TENSOR("weight_packed", k / 2u, QD_TYPE_U8, 1, NULL) ||
           TENSOR("weight_scale", k / MG15_GROUP_SIZE, QD_TYPE_F16, 0, NULL) ||
           TENSOR("weight_offset", k / MG15_GROUP_SIZE, QD_TYPE_F16, 0, NULL);
  if (format->bits >= QD_TYPE_GGML)
    return TENSOR("weight", k, format->bits, 0, format);
  format->table = 0;
  return TENSOR("weight", qd_affine_words(*format, k), QD_TYPE_U32, 0, format) ||
         TENSOR("scales", qd_affine_groups(*format, k), QD_TYPE_OTHER, 0, format) ||
         TENSOR("biases", qd_affine_groups(*format, k), QD_TYPE_OTHER, 0, format);
#undef TENSOR
}

static int push_norm(expect_list *list, char *name, uint32_t dim) {
  return push_expect(list, (expect_item){name, dim, 0, 1, QD_TYPE_BF16, 0, NULL});
}

static int push_text(expect_list *list, mg15_config *c) {
  static const char *const norms[] = {
      "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
      "post_feedforward_layernorm"};
  uint32_t H = c->hidden;
  char module[160];
  snprintf(module, sizeof module, "%sembed_tokens", c->text);
  if (push_matrix(list, c, module, c->vocab, H, &c->embed) ||
      push_matrix(list, c, c->head_name, c->vocab, H, &c->head) ||
      push_norm(list, fmt_name("%snorm.weight", c->text), H))
    return -1;
  for (uint32_t i = 0; i < c->layers; ++i) {
    for (size_t j = 0; j < sizeof norms / sizeof *norms; ++j)
      if (push_norm(list, fmt_name("%slayers.%u.%s.weight", c->text, i, norms[j]), H))
        return -1;
    for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w) {
      mg15_projection p = mg15_layer_projection(c, w);
      snprintf(module, sizeof module, "%slayers.%u.%s", c->text, i, p.name);
      if (push_matrix(list, c, module, p.rows, p.columns, &c->projection[i][w]))
        return -1;
    }
  }
  return 0;
}

static int cmp_expect(const void *a, const void *b) {
  return strcmp(((const expect_item *)a)->name, ((const expect_item *)b)->name);
}

static void free_expects(expect_list *list) {
  for (uint32_t i = 0; i < list->count; ++i)
    free((void *)list->items[i].name);
  free(list->items);
}

// Packed INT4 keeps Hugging Face's names. MLX converters rename the text
// tower to their own module tree and some leave the head at the top level.
static void find_names(mg15_config *c, const qd_checkpoint *ckpt) {
  static const char *const text[] = {"language_model.model.", "model.",
                                     "model.language_model."};
  static const char *const head[] = {"language_model.lm_head", "lm_head"};
  c->text = c->affine ? text[0] : "model.language_model.";
  c->head_name = c->affine ? head[0] : "lm_head";
  if (!c->affine)
    return;
  for (uint32_t i = 0; i < qd_checkpoint_count(ckpt); ++i) {
    const char *name = qd_checkpoint_tensor(ckpt, i)->name;
    char want[64];
    for (size_t j = 0; j < sizeof text / sizeof *text; ++j) {
      snprintf(want, sizeof want, "%sembed_tokens.weight", text[j]);
      if (!strcmp(name, want))
        c->text = text[j];
    }
    for (size_t j = 0; j < sizeof head / sizeof *head; ++j) {
      snprintf(want, sizeof want, "%s.weight", head[j]);
      if (!strcmp(name, want))
        c->head_name = head[j];
    }
  }
}

// A matrix that a GGUF file packs in a type of ggml has that format, whatever
// config.json says about the others.
static void find_packed(const qd_checkpoint *ckpt, const char *module, qd_affine *format) {
  char name[192];
  snprintf(name, sizeof name, "%s.weight", module);
  for (uint32_t i = 0; i < qd_checkpoint_count(ckpt); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ckpt, i);
    if (t->dtype < QD_TYPE_GGML || strcmp(t->name, name))
      continue;
    qd_affine packed = qd_affine_packed(t->dtype);
    if (packed.bits)
      *format = packed;
    return;
  }
}

static void find_formats(mg15_config *c, const qd_checkpoint *ckpt) {
  char module[160];
  find_packed(ckpt, c->head_name, &c->head);
  for (uint32_t i = 0; i < c->layers; ++i)
    for (uint32_t w = 0; w < MG15_PROJECTIONS; ++w) {
      snprintf(module, sizeof module, "%slayers.%u.%s", c->text, i, mg15_layer_projection(c, w).name);
      find_packed(ckpt, module, &c->projection[i][w]);
    }
}

static const char *type_name(uint8_t dtype) {
  switch (dtype) {
  case QD_TYPE_BF16: return "BF16";
  case QD_TYPE_I64: return "I64";
  case QD_TYPE_U32: return "U32";
  case QD_TYPE_F32: return "F32";
  case QD_TYPE_U8: return "U8";
  case QD_TYPE_E4M3: return "F8_E4M3";
  case QD_TYPE_F16: return "F16";
  default: return "another type";
  }
}

static const char *shape_name(char text[64], uint32_t rank, uint64_t rows,
                              uint64_t cols) {
  if (rank == 1)
    snprintf(text, 64, "[%llu]", (unsigned long long)rows);
  else
    snprintf(text, 64, "[%llu, %llu%s]", (unsigned long long)rows,
             (unsigned long long)cols, rank > 2 ? ", ..." : "");
  return text;
}

// The scales and biases of a matrix are BF16 or F16, both alike. Record which.
static int matches(const qd_tensor *t, const expect_item *e) {
  if (t->rank != e->rank || t->rows != e->rows || (e->rank == 2 && t->columns != e->cols))
    return 0;
  if (e->dtype != QD_TYPE_OTHER)
    return t->dtype == e->dtype;
  if (!e->format->table && (t->dtype == QD_TYPE_BF16 || t->dtype == QD_TYPE_F16))
    e->format->table = t->dtype;
  return e->format->table && t->dtype == e->format->table;
}

static int mismatch(const qd_tensor *t, const expect_item *e, char *error, size_t size) {
  char got[64], want[64], format[96] = "";
  const char *type = e->dtype != QD_TYPE_OTHER ? type_name(e->dtype)
                     : e->format->table        ? type_name(e->format->table)
                                               : "BF16 or F16";
  if (e->format)
    snprintf(format, sizeof format, " (config.json: %u-bit codes in groups of %u)",
             e->format->bits, e->format->group);
  return fail(error, size, "%s is %s %s; expected %s %s%s", t->name, type_name(t->dtype),
              shape_name(got, t->rank, t->rows, t->columns), type,
              shape_name(want, e->rank, e->rows, e->cols), format);
}

int mg15_check_tensors(mg15_config *c, const qd_checkpoint *ckpt, char *error,
                       size_t error_size) {
  expect_list ex = {0};
  uint8_t *seen = NULL;
  int status = -1;
  find_names(c, ckpt);
  if (c->affine)
    find_formats(c, ckpt);
  if (push_text(&ex, c) || !(seen = calloc(ex.count, 1))) {
    fail(error, error_size, "out of memory");
    goto done;
  }
  qsort(ex.items, ex.count, sizeof *ex.items, cmp_expect);

  uint32_t total = qd_checkpoint_count(ckpt);
  for (uint32_t i = 0; i < total; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ckpt, i);
    if (t->component != QD_BACKBONE)
      continue;
    expect_item key = {.name = t->name};
    expect_item *e = bsearch(&key, ex.items, ex.count, sizeof *ex.items, cmp_expect);
    if (!e) {
      fail(error, error_size, "unexpected backbone tensor %s", t->name);
      goto done;
    }
    seen[e - ex.items] = 1;
    if (!matches(t, e)) {
      mismatch(t, e, error, error_size);
      goto done;
    }
    if (e->align8 && (t->offset % 8u) != 0) {
      fail(error, error_size,
           "%s: file offset %llu is not 8-byte aligned",
           t->name, (unsigned long long)t->offset);
      goto done;
    }
  }
  for (uint32_t i = 0; i < ex.count; ++i) {
    if (!seen[i]) {
      fail(error, error_size, "missing backbone tensor %s", ex.items[i].name);
      goto done;
    }
  }
  status = 0;
done:
  free(seen);
  free_expects(&ex);
  return status;
}

int mg15_read_checkpoint(const char *directory, mg15_config *c, char *error,
                         size_t error_size) {
  if (mg15_parse_config(directory, c, error, error_size))
    return -1;
  qd_checkpoint *ckpt = qd_checkpoint_open(directory, error, error_size);
  if (!ckpt)
    return -1;
  int st = mg15_check_tensors(c, ckpt, error, error_size);
  qd_checkpoint_close(ckpt);
  return st;
}

int mg15_validate_checkpoint(const char *directory, char *error,
                             size_t error_size) {
  mg15_config c;
  return mg15_read_checkpoint(directory, &c, error, error_size);
}
