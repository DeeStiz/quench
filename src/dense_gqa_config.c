// Clean-room pure-C23 config and safetensors manifest validator for dense GQA
// models (Qwen3 and Llama). Reads headers only; never maps payloads or Metal.
#include "dense_gqa.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdckdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fail(char *error, size_t size, const char *fmt, ...) {
  if (size) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
  }
  return -1;
}

static int get_u32(json_t *o, const char *key, uint32_t *out, int required,
                   char *error, size_t size) {
  json_t *v = json_object_get(o, key);
  if (!v || json_is_null(v))
    return required ? fail(error, size, "config.json: missing %s", key) : 1;
  if (!json_is_integer(v) || json_integer_value(v) < 0 ||
      json_integer_value(v) > (json_int_t)UINT32_MAX)
    return fail(error, size, "config.json: %s is not a nonnegative integer", key);
  *out = (uint32_t)json_integer_value(v);
  return 0;
}

static int get_pos_f32(json_t *o, const char *key, float *out, int required,
                       char *error, size_t size) {
  json_t *v = json_object_get(o, key);
  if (!v || json_is_null(v))
    return required ? fail(error, size, "config.json: missing %s", key) : 1;
  if (!json_is_number(v))
    return fail(error, size, "config.json: %s is not a number", key);
  double d = json_number_value(v);
  if (!isfinite(d) || !(d > 0.0))
    return fail(error, size, "config.json: %s must be finite and positive", key);
  *out = (float)d;
  return 0;
}

int dg_config_load(const char *directory, dg_config *c, char *error,
                   size_t error_size) {
  memset(c, 0, sizeof *c);
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *root = json_load_file(path, 0, &je);
  if (!json_is_object(root)) {
    json_decref(root);
    return fail(error, error_size, "cannot read %s: %s", path, je.text);
  }
  int st = 0;
  const char *mt = json_string_value(json_object_get(root, "model_type"));
  if (mt && !strcmp(mt, "qwen3")) {
    c->variant = DG_VARIANT_QWEN3;
    c->qk_norm = 1;
  } else if (mt && !strcmp(mt, "llama")) {
    c->variant = DG_VARIANT_LLAMA;
    c->qk_norm = 0;
  } else {
    st = fail(error, error_size, "%s: unsupported model_type '%s' (expected qwen3 or llama)",
              path, mt ? mt : "");
  }

  json_t *quant = json_object_get(root, "quantization");
  if (!quant)
    quant = json_object_get(root, "quantization_config");
  if (!st && quant && !json_is_null(quant)) {
    if (!json_is_object(quant))
      st = fail(error, error_size, "config.json: quantization must be an object");
    json_t *mode = !st ? json_object_get(quant, "mode") : NULL;
    if (!st && ((mode && (!json_is_string(mode) || strcmp(json_string_value(mode), "affine"))) ||
                get_u32(quant, "bits", &c->quant_bits, 1, error, error_size) ||
                get_u32(quant, "group_size", &c->quant_group, 1, error, error_size) ||
                (c->quant_bits != 4 && c->quant_bits != 8) ||
                (c->quant_group != 32 && c->quant_group != 64 && c->quant_group != 128)))
      st = fail(error, error_size,
                "config.json: expected uniform MLX affine 4/8-bit groups of 32, 64 or 128");
    const char *key;
    json_t *ov;
    if (!st) {
      json_object_foreach(quant, key, ov) {
        if (json_is_object(ov)) {
          st = fail(error, error_size,
                    "config.json: per-module quantization override unsupported: %s", key);
          break;
        }
      }
    }
  }

#define U32(key, field)                                                        \
  if (!st && get_u32(root, key, &c->field, 1, error, error_size))              \
  st = -1
  U32("hidden_size", hidden);
  U32("num_hidden_layers", layers);
  U32("vocab_size", vocab);
  U32("intermediate_size", inter);
  U32("num_attention_heads", n_heads);
  U32("num_key_value_heads", n_kv);
#undef U32
  if (!st) {
    int r = get_u32(root, "head_dim", &c->head_dim, 0, error, error_size);
    if (r < 0)
      st = -1;
    else if (r == 1)
      c->head_dim = c->n_heads ? c->hidden / c->n_heads : 0;
  }
  if (!st) {
    int r = get_u32(root, "max_position_embeddings", &c->max_position_embeddings,
                    0, error, error_size);
    if (r < 0)
      st = -1;
  }
  if (!st) {
    int r = get_pos_f32(root, "rms_norm_eps", &c->eps, 0, error, error_size);
    if (r < 0)
      st = -1;
    else if (r == 1)
      c->eps = 1e-6f;
  }
  if (!st) {
    int r = get_pos_f32(root, "rope_theta", &c->rope_theta, 0, error, error_size);
    if (r < 0)
      st = -1;
    else if (r == 1)
      c->rope_theta = c->variant == DG_VARIANT_QWEN3 ? 1000000.0f : 500000.0f;
  }
  json_t *rs = json_object_get(root, "rope_scaling");
  if (!st && rs && !json_is_null(rs)) {
    if (!json_is_object(rs))
      st = fail(error, error_size, "config.json: rope_scaling must be an object");
    const char *rt = !st ? json_string_value(json_object_get(rs, "rope_type")) : NULL;
    if (!rt && !st)
      rt = json_string_value(json_object_get(rs, "type"));
    if (!st && (!rt || strcmp(rt, "llama3"))) {
      st = fail(error, error_size, "config.json: unsupported rope_type '%s'",
                rt ? rt : "");
    } else if (!st) {
      c->rope_type = DG_ROPE_LLAMA3;
      if (get_pos_f32(rs, "factor", &c->rope_factor, 1, error, error_size) ||
          get_pos_f32(rs, "low_freq_factor", &c->rope_low_freq, 1, error, error_size) ||
          get_pos_f32(rs, "high_freq_factor", &c->rope_high_freq, 1, error, error_size) ||
          get_u32(rs, "original_max_position_embeddings", &c->rope_orig_max_pos,
                  1, error, error_size) ||
          !c->rope_orig_max_pos || !(c->rope_high_freq > c->rope_low_freq))
        st = fail(error, error_size, "config.json: invalid llama3 rope_scaling");
    }
  }
  if (!st && json_is_true(json_object_get(root, "attention_bias")))
    st = fail(error, error_size, "config.json: attention_bias is not supported");
  if (!st && json_is_true(json_object_get(root, "mlp_bias")))
    st = fail(error, error_size, "config.json: mlp_bias is not supported");
  if (!st && json_is_true(json_object_get(root, "use_sliding_window")))
    st = fail(error, error_size, "config.json: sliding window is not supported");
  c->tied = json_is_true(json_object_get(root, "tie_word_embeddings"));
  const char *act = json_string_value(json_object_get(root, "hidden_act"));
  if (!st && act && strcmp(act, "silu"))
    st = fail(error, error_size, "config.json: unsupported hidden_act '%s'", act);

  json_t *eos = json_object_get(root, "eos_token_id");
  if (json_is_integer(eos) && json_integer_value(eos) >= 0) {
    c->eos[c->eos_count++] = (uint32_t)json_integer_value(eos);
  } else if (json_is_array(eos)) {
    for (size_t i = 0; i < json_array_size(eos) && c->eos_count < DG_MAX_EOS; ++i) {
      json_t *e = json_array_get(eos, i);
      if (json_is_integer(e) && json_integer_value(e) >= 0)
        c->eos[c->eos_count++] = (uint32_t)json_integer_value(e);
    }
  }
  json_decref(root);
  if (st)
    return -1;
  if (!c->layers || c->layers > DG_MAX_LAYERS)
    return fail(error, error_size, "config.json: unsupported layer count %u", c->layers);
  if (!c->vocab || !c->hidden || !c->inter || !c->n_heads || !c->n_kv ||
      c->n_heads % c->n_kv || !c->head_dim || c->head_dim % 32 ||
      c->head_dim > 256)
    return fail(error, error_size, "config.json: unsupported GQA geometry");
  if (c->variant == DG_VARIANT_LLAMA && c->n_heads * c->head_dim != c->hidden)
    return fail(error, error_size, "config.json: llama hidden_size mismatch");
  if (c->hidden % 8 || c->inter % 8)
    return fail(error, error_size, "config.json: hidden/intermediate must be divisible by 8");
  return 0;
}

static int cmp_str(const void *a, const void *b) {
  return strcmp((const char *)a, (const char *)b);
}

static int dtype_bytes(const char *dt, uint64_t *out) {
  if (!strcmp(dt, "BF16") || !strcmp(dt, "F16")) {
    *out = 2;
    return 0;
  }
  if (!strcmp(dt, "F32") || !strcmp(dt, "U32") || !strcmp(dt, "I32")) {
    *out = 4;
    return 0;
  }
  return -1;
}

static int parse_shard(const char *dir, const char *rel, uint32_t file_idx,
                       dg_manifest *m, uint32_t *cap, char *err, size_t err_sz) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", dir, rel);
  struct stat st;
  if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8)
    return fail(err, err_sz, "invalid safetensors file: %s", path);
  int fd = open(path, O_RDONLY);
  if (fd < 0)
    return fail(err, err_sz, "cannot open %s: %s", path, strerror(errno));
  uint8_t lenb[8];
  if (read(fd, lenb, 8) != 8) {
    close(fd);
    return fail(err, err_sz, "truncated header length in %s", path);
  }
  uint64_t hlen = 0;
  for (int i = 0; i < 8; ++i)
    hlen |= (uint64_t)lenb[i] << (i * 8);
  if (!hlen || hlen > (64u << 20) || 8 + hlen > (uint64_t)st.st_size) {
    close(fd);
    return fail(err, err_sz, "bad safetensors header length in %s", path);
  }
  char *buf = malloc((size_t)hlen + 1);
  if (!buf) {
    close(fd);
    return fail(err, err_sz, "out of memory");
  }
  uint64_t got = 0;
  while (got < hlen) {
    ssize_t n = read(fd, buf + got, (size_t)(hlen - got));
    if (n <= 0) {
      free(buf);
      close(fd);
      return fail(err, err_sz, "truncated header JSON in %s", path);
    }
    got += (uint64_t)n;
  }
  buf[hlen] = 0;
  close(fd);
  json_error_t je;
  json_t *root = json_loads(buf, JSON_REJECT_DUPLICATES, &je);
  free(buf);
  if (!json_is_object(root)) {
    json_decref(root);
    return fail(err, err_sz, "invalid header JSON in %s: %s", path, je.text);
  }
  uint64_t base = 8 + hlen, payload = (uint64_t)st.st_size - base;
  const char *name;
  json_t *entry;
  json_object_foreach(root, name, entry) {
    if (!strcmp(name, "__metadata__"))
      continue;
    if (strlen(name) >= sizeof m->tensors[0].name || !json_is_object(entry)) {
      json_decref(root);
      return fail(err, err_sz, "invalid tensor entry '%s' in %s", name, path);
    }
    const char *dt = json_string_value(json_object_get(entry, "dtype"));
    json_t *shape = json_object_get(entry, "shape");
    json_t *offs = json_object_get(entry, "data_offsets");
    uint64_t db = 0;
    if (!dt || dtype_bytes(dt, &db) || !json_is_array(shape) ||
        json_array_size(shape) > DG_MAX_DIMS || !json_is_array(offs) ||
        json_array_size(offs) != 2) {
      json_decref(root);
      return fail(err, err_sz, "unsupported tensor metadata for %s", name);
    }
    uint64_t start = (uint64_t)json_integer_value(json_array_get(offs, 0));
    uint64_t end = (uint64_t)json_integer_value(json_array_get(offs, 1));
    if (!json_is_integer(json_array_get(offs, 0)) ||
        !json_is_integer(json_array_get(offs, 1)) || start > end || end > payload) {
      json_decref(root);
      return fail(err, err_sz, "invalid data_offsets for %s", name);
    }
    if (m->count == *cap) {
      uint32_t nc = *cap ? *cap * 2 : 256;
      dg_tensor *nt = realloc(m->tensors, (size_t)nc * sizeof *nt);
      if (!nt) {
        json_decref(root);
        return fail(err, err_sz, "out of memory");
      }
      m->tensors = nt;
      *cap = nc;
    }
    dg_tensor *t = &m->tensors[m->count++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->file = file_idx;
    t->offset = base + start;
    t->bytes = end - start;
    snprintf(t->dtype, sizeof t->dtype, "%s", dt);
    t->dims = (uint32_t)json_array_size(shape);
    uint64_t expect = db;
    for (uint32_t d = 0; d < t->dims; ++d) {
      json_t *sv = json_array_get(shape, d);
      if (!json_is_integer(sv) || json_integer_value(sv) < 0 ||
          ckd_mul(&expect, expect, (uint64_t)json_integer_value(sv))) {
        json_decref(root);
        return fail(err, err_sz, "bad shape for %s", name);
      }
      t->shape[d] = (uint64_t)json_integer_value(sv);
    }
    if (expect != t->bytes) {
      json_decref(root);
      return fail(err, err_sz, "byte size mismatch for %s", name);
    }
  }
  json_decref(root);
  return 0;
}

static int find_tensor(const dg_manifest *m, const char *name) {
  for (uint32_t i = 0; i < m->count; ++i)
    if (!strcmp(m->tensors[i].name, name))
      return (int)i;
  return -1;
}

static int bind_norm(dg_manifest *m, const char *name, uint32_t dim, char *err,
                     size_t err_sz) {
  int i = find_tensor(m, name);
  if (i < 0)
    return fail(err, err_sz, "missing norm tensor %s", name);
  dg_tensor *t = &m->tensors[i];
  if (t->dims != 1 || t->shape[0] != dim ||
      (strcmp(t->dtype, "BF16") && strcmp(t->dtype, "F16") && strcmp(t->dtype, "F32")))
    return fail(err, err_sz, "bad shape or dtype for norm %s", name);
  t->role = 1;
  ++m->bound;
  m->bound_bytes += t->bytes;
  return 0;
}

static int bind_linear(dg_manifest *m, const dg_config *c, const char *base,
                       uint32_t out_d, uint32_t in_d, char *err, size_t err_sz) {
  char wname[160], sname[160], bname[160];
  snprintf(wname, sizeof wname, "%s.weight", base);
  int wi = find_tensor(m, wname);
  if (wi < 0)
    return fail(err, err_sz, "missing weight tensor %s", wname);
  dg_tensor *w = &m->tensors[wi];
  if (!c->quant_bits) {
    if (w->dims != 2 || w->shape[0] != out_d || w->shape[1] != in_d ||
        (strcmp(w->dtype, "BF16") && strcmp(w->dtype, "F16")))
      return fail(err, err_sz, "bad BF16/F16 weight %s", wname);
    w->role = 1;
    ++m->bound;
    m->bound_bytes += w->bytes;
    return 0;
  }
  uint32_t pack = 32u / c->quant_bits;
  if (in_d % pack || in_d % c->quant_group)
    return fail(err, err_sz, "in_dim %u not divisible by quant group/pack for %s",
                in_d, wname);
  snprintf(sname, sizeof sname, "%s.scales", base);
  snprintf(bname, sizeof bname, "%s.biases", base);
  int si = find_tensor(m, sname), bi = find_tensor(m, bname);
  if (si < 0 || bi < 0)
    return fail(err, err_sz, "missing .scales or .biases for %s", base);
  dg_tensor *s = &m->tensors[si], *b = &m->tensors[bi];
  if (strcmp(w->dtype, "U32") || w->dims != 2 || w->shape[0] != out_d ||
      w->shape[1] != in_d / pack || s->dims != 2 || s->shape[0] != out_d ||
      s->shape[1] != in_d / c->quant_group || b->dims != 2 ||
      b->shape[0] != out_d || b->shape[1] != in_d / c->quant_group)
    return fail(err, err_sz, "bad packed affine shape/dtype for %s", base);
  w->bits = c->quant_bits;
  w->scale_index = (uint32_t)si;
  w->bias_index = (uint32_t)bi;
  w->role = s->role = b->role = 1;
  m->bound += 3;
  m->bound_bytes += w->bytes + s->bytes + b->bytes;
  return 0;
}

int dg_manifest_check(const char *directory, const dg_config *c, dg_manifest *m,
                      char *error, size_t error_size) {
  memset(m, 0, sizeof *m);
  DIR *d = opendir(directory);
  if (!d)
    return fail(error, error_size, "cannot open %s: %s", directory, strerror(errno));
  struct dirent *de;
  while ((de = readdir(d)) != NULL) {
    size_t n = strlen(de->d_name);
    if (n > 12 && !strcmp(de->d_name + n - 12, ".safetensors")) {
      if (m->file_count == DG_MAX_FILES || n >= sizeof m->files[0]) {
        closedir(d);
        return fail(error, error_size, "too many safetensors shards in %s", directory);
      }
      snprintf(m->files[m->file_count++], sizeof m->files[0], "%s", de->d_name);
    }
  }
  closedir(d);
  if (!m->file_count)
    return fail(error, error_size, "no safetensors files in %s", directory);
  qsort(m->files, m->file_count, sizeof m->files[0], cmp_str);
  uint32_t cap = 0;
  for (uint32_t i = 0; i < m->file_count; ++i) {
    if (parse_shard(directory, m->files[i], i, m, &cap, error, error_size)) {
      dg_manifest_free(m);
      return -1;
    }
  }
  uint32_t qdim = c->n_heads * c->head_dim, kvdim = c->n_kv * c->head_dim;
  int st = bind_linear(m, c, "model.embed_tokens", c->vocab, c->hidden, error, error_size) ||
           bind_norm(m, "model.norm.weight", c->hidden, error, error_size);
  if (!st && !c->tied)
    st = bind_linear(m, c, "lm_head", c->vocab, c->hidden, error, error_size);
  char name[160];
  for (uint32_t l = 0; !st && l < c->layers; ++l) {
    snprintf(name, sizeof name, "model.layers.%u.input_layernorm.weight", l);
    st = bind_norm(m, name, c->hidden, error, error_size);
    snprintf(name, sizeof name, "model.layers.%u.post_attention_layernorm.weight", l);
    st = st || bind_norm(m, name, c->hidden, error, error_size);
    snprintf(name, sizeof name, "model.layers.%u.self_attn.q_proj", l);
    st = st || bind_linear(m, c, name, qdim, c->hidden, error, error_size);
    snprintf(name, sizeof name, "model.layers.%u.self_attn.k_proj", l);
    st = st || bind_linear(m, c, name, kvdim, c->hidden, error, error_size);
    snprintf(name, sizeof name, "model.layers.%u.self_attn.v_proj", l);
    st = st || bind_linear(m, c, name, kvdim, c->hidden, error, error_size);
    snprintf(name, sizeof name, "model.layers.%u.self_attn.o_proj", l);
    st = st || bind_linear(m, c, name, c->hidden, qdim, error, error_size);
    if (c->qk_norm) {
      snprintf(name, sizeof name, "model.layers.%u.self_attn.q_norm.weight", l);
      st = st || bind_norm(m, name, c->head_dim, error, error_size);
      snprintf(name, sizeof name, "model.layers.%u.self_attn.k_norm.weight", l);
      st = st || bind_norm(m, name, c->head_dim, error, error_size);
    }
    snprintf(name, sizeof name, "model.layers.%u.mlp.gate_proj", l);
    st = st || bind_linear(m, c, name, c->inter, c->hidden, error, error_size);
    snprintf(name, sizeof name, "model.layers.%u.mlp.up_proj", l);
    st = st || bind_linear(m, c, name, c->inter, c->hidden, error, error_size);
    snprintf(name, sizeof name, "model.layers.%u.mlp.down_proj", l);
    st = st || bind_linear(m, c, name, c->hidden, c->inter, error, error_size);
  }
  for (uint32_t i = 0; !st && i < m->count; ++i) {
    if (!m->tensors[i].role) {
      st = fail(error, error_size, "unexpected tensor %s", m->tensors[i].name);
      break;
    }
  }
  if (st) {
    dg_manifest_free(m);
    return -1;
  }
  return 0;
}

void dg_manifest_free(dg_manifest *m) {
  free(m->tensors);
  memset(m, 0, sizeof *m);
}
