// Muse Glimmer 1.5 configuration and tensor validator. See muse_glimmer_config.h.
#include "muse_glimmer_config.h"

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

static int check_quant(const json_t *root, mg15_config *c, char *error,
                       size_t size) {
  const json_t *qc = json_object_get(root, "quantization_config");
  if (!json_is_object(qc))
    return fail(error, size,
                "config.json: missing quantization_config; Quench supports "
                "Muse Glimmer 1.5 fractional_q4 packed INT4 checkpoints "
                "(e.g. meta-models/Muse-Glimmer-1.5-30B-INT4)");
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
  json_t *root = json_load_file(path, 0, &je);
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
  if (c->hidden % MG15_GROUP_SIZE != 0 ||
      c->intermediate % MG15_GROUP_SIZE != 0 ||
      c->vocab % 64u != 0 ||
      c->heads % c->kv_heads != 0 ||
      c->heads / c->kv_heads > 32u ||
      ((uint64_t)c->heads * c->head_dim) % MG15_GROUP_SIZE != 0 ||
      ((uint64_t)c->kv_heads * c->head_dim) % MG15_GROUP_SIZE != 0) {
    fail(error, error_size,
         "config.json: unsupported Muse Glimmer dimensions "
         "(H=%u FF=%u V=%u heads=%u kv=%u hd=%u)",
         c->hidden, c->intermediate, c->vocab, c->heads, c->kv_heads, c->head_dim);
    goto done;
  }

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
} expect_item;

typedef struct {
  expect_item *items;
  uint32_t count, cap;
} expect_list;

static int push_expect(expect_list *list, char *name, uint64_t rows,
                       uint64_t cols, uint8_t rank, uint8_t dtype,
                       uint8_t align8) {
  if (list->count == list->cap) {
    uint32_t cap = list->cap ? list->cap * 2 : 512;
    expect_item *g = realloc(list->items, cap * sizeof *g);
    if (!g) {
      free(name);
      return -1;
    }
    list->items = g;
    list->cap = cap;
  }
  list->items[list->count++] = (expect_item){name, rows, cols, rank, dtype, align8};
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

static int push_q4(expect_list *list, const char *prefix, uint32_t n,
                   uint32_t k) {
  char *p = fmt_name("%s.weight_packed", prefix);
  char *s = fmt_name("%s.weight_scale", prefix);
  char *o = fmt_name("%s.weight_offset", prefix);
  if (!p || !s || !o) {
    free(p), free(s), free(o);
    return -1;
  }
  if (push_expect(list, p, n, k / 2u, 2, QD_TYPE_U8, 1) ||
      push_expect(list, s, n, k / MG15_GROUP_SIZE, 2, QD_TYPE_F16, 0) ||
      push_expect(list, o, n, k / MG15_GROUP_SIZE, 2, QD_TYPE_F16, 0))
    return -1;
  return 0;
}

static int push_norm(expect_list *list, const char *name, uint32_t dim) {
  char *s = strdup(name);
  return s ? push_expect(list, s, dim, 0, 1, QD_TYPE_BF16, 0) : -1;
}

static int cmp_expect(const void *a, const void *b) {
  return strcmp(((const expect_item *)a)->name, ((const expect_item *)b)->name);
}

static void free_expects(expect_list *list) {
  for (uint32_t i = 0; i < list->count; ++i)
    free((void *)list->items[i].name);
  free(list->items);
}

int mg15_check_tensors(const mg15_config *c, const qd_checkpoint *ckpt,
                       char *error, size_t error_size) {
  uint32_t H = c->hidden, FF = c->intermediate, V = c->vocab;
  uint32_t Q = mg15_q_dim(c), KV = mg15_kv_dim(c);
  expect_list ex = {0};
  int status = -1;
  if (push_q4(&ex, "model.language_model.embed_tokens", V, H) ||
      push_q4(&ex, "lm_head", V, H) ||
      push_norm(&ex, "model.language_model.norm.weight", H)) {
    fail(error, error_size, "out of memory");
    goto done;
  }
  for (uint32_t i = 0; i < c->layers; ++i) {
    char p[160];
    snprintf(p, sizeof p, "model.language_model.layers.%u.input_layernorm.weight", i);
    if (push_norm(&ex, p, H)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.post_attention_layernorm.weight", i);
    if (push_norm(&ex, p, H)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.pre_feedforward_layernorm.weight", i);
    if (push_norm(&ex, p, H)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.post_feedforward_layernorm.weight", i);
    if (push_norm(&ex, p, H)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.self_attn.q_proj", i);
    if (push_q4(&ex, p, Q, H)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.self_attn.k_proj", i);
    if (push_q4(&ex, p, KV, H)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.self_attn.v_proj", i);
    if (push_q4(&ex, p, KV, H)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.self_attn.gate_proj", i);
    if (push_q4(&ex, p, Q, H)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.self_attn.o_proj", i);
    if (push_q4(&ex, p, H, Q)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.mlp.gate_proj", i);
    if (push_q4(&ex, p, FF, H)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.mlp.up_proj", i);
    if (push_q4(&ex, p, FF, H)) goto oom;
    snprintf(p, sizeof p, "model.language_model.layers.%u.mlp.down_proj", i);
    if (push_q4(&ex, p, H, FF)) goto oom;
  }
  qsort(ex.items, ex.count, sizeof *ex.items, cmp_expect);

  uint8_t *seen = calloc(ex.count, 1);
  if (!seen)
    goto oom;
  uint32_t total = qd_checkpoint_count(ckpt);
  for (uint32_t i = 0; i < total; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ckpt, i);
    if (t->component != QD_BACKBONE)
      continue;
    expect_item key = {.name = t->name};
    expect_item *e = bsearch(&key, ex.items, ex.count, sizeof *ex.items, cmp_expect);
    if (!e) {
      fail(error, error_size, "unexpected backbone tensor %s", t->name);
      free(seen);
      goto done;
    }
    seen[e - ex.items] = 1;
    if (t->dtype != e->dtype || t->rank != e->rank || t->rows != e->rows ||
        (e->rank == 2 && t->columns != e->cols)) {
      fail(error, error_size,
           "%s: unexpected dtype/shape (got rank=%u [%llu,%llu] dtype=%u, "
           "expected rank=%u [%llu,%llu] dtype=%u)",
           t->name, t->rank, (unsigned long long)t->rows,
           (unsigned long long)t->columns, t->dtype, e->rank,
           (unsigned long long)e->rows, (unsigned long long)e->cols, e->dtype);
      free(seen);
      goto done;
    }
    if (e->align8 && (t->offset % 8u) != 0) {
      fail(error, error_size,
           "%s: file offset %llu is not 8-byte aligned",
           t->name, (unsigned long long)t->offset);
      free(seen);
      goto done;
    }
  }
  for (uint32_t i = 0; i < ex.count; ++i) {
    if (!seen[i]) {
      fail(error, error_size, "missing backbone tensor %s", ex.items[i].name);
      free(seen);
      goto done;
    }
  }
  free(seen);
  status = 0;
  goto done;
oom:
  fail(error, error_size, "out of memory");
done:
  free_expects(&ex);
  return status;
}

int mg15_validate_checkpoint(const char *directory, char *error,
                             size_t error_size) {
  mg15_config c;
  if (mg15_parse_config(directory, &c, error, error_size))
    return -1;
  qd_checkpoint *ckpt = qd_checkpoint_open(directory, error, error_size);
  if (!ckpt)
    return -1;
  int st = mg15_check_tensors(&c, ckpt, error, error_size);
  qd_checkpoint_close(ckpt);
  return st;
}
