// Nemotron-H config.json reader and checkpoint manifest check. CPU only: no
// Metal, no tensor payloads (see nemotron_h.h). Supports standard nemotron_h,
// multimodal nemotron_h_omni (llm_config), heterogeneous nemotron_h_puzzle
// (Bolt 74B), LatentMoE (Super 120B / Bolt 74B), MLX affine (4/5/6/8-bit g64),
// and packed GGUF (nemotron_h_moe, including NVFP4).
#include "nemotron_h.h"

#include "affine_format.h"
#include "checkpoint.h"
#include "gguf_model.h"

#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

// 0 found, 1 absent (optional), -1 invalid or absent (required).
static int get_u32(json_t *o, const char *key, uint32_t *out, int required,
                   char *error, size_t size) {
  json_t *v = json_object_get(o, key);
  if (!v || json_is_null(v))
    return required ? fail(error, size, "config.json: missing %s", key) : 1;
  if (!json_is_integer(v) || json_integer_value(v) < 0 ||
      json_integer_value(v) > (json_int_t)UINT32_MAX)
    return fail(error, size, "config.json: %s is not a nonnegative integer",
                key);
  *out = (uint32_t)json_integer_value(v);
  return 0;
}

static int get_f32(json_t *o, const char *key, float *out, char *error,
                   size_t size) {
  json_t *v = json_object_get(o, key);
  if (!json_is_number(v))
    return fail(error, size, "config.json: missing number %s", key);
  *out = (float)json_number_value(v);
  return 0;
}

static int is_true(json_t *o, const char *key) {
  return json_is_true(json_object_get(o, key));
}

static int gguf_source(const char *directory) {
  char path[4096], file[NAME_MAX + 1], why[1];
  struct stat info;
  snprintf(path, sizeof path, "%s/model.safetensors.index.json", directory);
  if (!stat(path, &info))
    return 0;
  snprintf(path, sizeof path, "%s/model.safetensors", directory);
  return stat(path, &info) && qd_gguf_find(directory, file, why, sizeof why);
}

static char block_kind(const char *s) {
  if (!strcmp(s, "M") || !strcmp(s, "mamba") || !strcmp(s, "linear_attention") ||
      !strcmp(s, "conv"))
    return 'M';
  if (!strcmp(s, "*") || !strcmp(s, "attention") || !strcmp(s, "full_attention"))
    return '*';
  if (!strcmp(s, "E") || !strcmp(s, "moe"))
    return 'E';
  return 0; // '-' / "mlp" (dense MLP layers) is not implemented
}

static int read_pattern(json_t *tc, nh_config *c, char *error, size_t size) {
  json_t *pat = json_object_get(tc, "hybrid_override_pattern");
  if (!pat || json_is_null(pat))
    pat = json_object_get(tc, "layers_block_type");
  if (!pat || json_is_null(pat))
    pat = json_object_get(tc, "layer_types");
  uint32_t n = 0;
  if (json_is_string(pat)) {
    const char *s = json_string_value(pat);
    for (; s[n]; ++n) {
      char one[2] = {s[n], 0};
      if (n >= NH_MAX_LAYERS)
        return fail(error, size, "config.json: more than %d layers",
                    NH_MAX_LAYERS);
      if (!(c->kind[n] = block_kind(one)))
        return fail(error, size, "config.json: unsupported block '%c'", s[n]);
    }
  } else if (json_is_array(pat)) {
    for (; n < json_array_size(pat); ++n) {
      const char *s = json_string_value(json_array_get(pat, n));
      if (n >= NH_MAX_LAYERS)
        return fail(error, size, "config.json: more than %d layers",
                    NH_MAX_LAYERS);
      if (!s || !(c->kind[n] = block_kind(s)))
        return fail(error, size, "config.json: unsupported block type %s",
                    s ? s : "(not a string)");
    }
  } else {
    return fail(error, size,
                "config.json: no hybrid_override_pattern or layers_block_type");
  }
  if (c->layers && c->layers != n)
    return fail(error, size,
                "config.json: num_hidden_layers %u but the block list has %u",
                c->layers, n);
  c->layers = n;
  c->n_mamba = c->n_attn = c->n_moe = 0;
  for (uint32_t i = 0; i < n; ++i) {
    c->n_mamba += c->kind[i] == 'M';
    c->n_attn += c->kind[i] == '*';
    c->n_moe += c->kind[i] == 'E';
  }
  return 0;
}

static void read_layer_array(json_t *tc, const char *key, uint32_t layers, uint32_t *out) {
  json_t *arr = json_object_get(tc, key);
  if (!json_is_array(arr) || json_array_size(arr) != layers)
    return;
  for (uint32_t i = 0; i < layers; ++i) {
    json_t *v = json_array_get(arr, i);
    if (json_is_integer(v) && json_integer_value(v) > 0 &&
        json_integer_value(v) <= (json_int_t)UINT32_MAX)
      out[i] = (uint32_t)json_integer_value(v);
  }
}

static void read_block_configs(json_t *tc, nh_config *c) {
  json_t *bc = json_object_get(tc, "block_configs");
  if (!json_is_array(bc) || json_array_size(bc) != c->layers)
    return;
  for (uint32_t i = 0; i < c->layers; ++i) {
    if (c->kind[i] != 'E')
      continue;
    json_t *ffn = json_object_get(json_array_get(bc, i), "ffn");
    if (!json_is_object(ffn))
      continue;
    json_t *v;
    if (json_is_integer((v = json_object_get(ffn, "n_routed_experts"))) &&
        json_integer_value(v) > 0)
      c->layer_experts[i] = (uint32_t)json_integer_value(v);
    if (json_is_integer((v = json_object_get(ffn, "num_experts_per_tok"))) &&
        json_integer_value(v) > 0)
      c->layer_top_k[i] = (uint32_t)json_integer_value(v);
    if (json_is_integer((v = json_object_get(ffn, "moe_intermediate_size"))) &&
        json_integer_value(v) > 0)
      c->layer_moe_inter[i] = (uint32_t)json_integer_value(v);
  }
}

int nh_config_load(const char *directory, nh_config *c, char *error,
                   size_t error_size) {
  memset(c, 0, sizeof *c);
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_error_t je;
  json_t *root = qd_load_model_json(path, 0, &je);
  if (!json_is_object(root)) {
    json_decref(root);
    return fail(error, error_size, "cannot read %s: %s", path, je.text);
  }
  json_t *tc = root;
  const char *mt = json_string_value(json_object_get(root, "model_type"));
  if (mt && !strcmp(mt, "nemotron_h_omni")) {
    json_t *inner = json_object_get(root, "llm_config");
    if (!json_is_object(inner))
      inner = json_object_get(root, "text_config");
    if (json_is_object(inner)) {
      tc = inner;
      c->prefixed = 1;
      mt = json_string_value(json_object_get(tc, "model_type"));
    }
  }
  int st = 0;
  if (!mt || (strcmp(mt, "nemotron_h") && strcmp(mt, "nemotron_h_puzzle")))
    st = fail(error, error_size, "%s: model_type is not nemotron_h", path);

  c->gguf = gguf_source(directory);

#define U32(key, field)                                                        \
  if (!st && get_u32(tc, key, &c->field, 1, error, error_size))                \
  st = -1
  U32("hidden_size", hidden);
  U32("vocab_size", vocab);
  U32("num_attention_heads", n_heads);
  U32("num_key_value_heads", n_kv);
  U32("head_dim", head_dim);
  U32("mamba_num_heads", m_heads);
  U32("mamba_head_dim", m_head_dim);
  U32("n_groups", m_groups);
  U32("ssm_state_size", m_state);
  U32("conv_kernel", conv_kernel);
  U32("n_routed_experts", n_experts);
  U32("num_experts_per_tok", top_k);
  U32("moe_intermediate_size", moe_inter);
  U32("moe_shared_expert_intermediate_size", shared_inter);
#undef U32
  if (!st && get_u32(tc, "num_hidden_layers", &c->layers, 0, error,
                     error_size) < 0)
    st = -1;
  if (!st && get_f32(tc, "layer_norm_epsilon", &c->eps, error, error_size))
    st = -1;
  if (!st && get_f32(tc, "routed_scaling_factor", &c->route_scale, error,
                     error_size))
    st = -1;
  c->norm_topk = is_true(tc, "norm_topk_prob");

  uint32_t v = 1;
  if (!st && get_u32(tc, "n_group", &v, 0, error, error_size) < 0)
    st = -1;
  if (!st && v != 1)
    st = fail(error, error_size, "config.json: grouped routing (n_group %u)", v);
  v = 1;
  if (!st && get_u32(tc, "topk_group", &v, 0, error, error_size) < 0)
    st = -1;
  if (!st && v != 1)
    st = fail(error, error_size, "config.json: topk_group %u", v);
  if (!st && get_u32(tc, "moe_latent_size", &c->moe_latent, 0, error,
                     error_size) < 0)
    st = -1;
  v = 0;
  if (!st && get_u32(tc, "n_shared_experts", &v, 1, error, error_size))
    st = -1;
  if (!st && v != 1)
    st = fail(error, error_size, "config.json: n_shared_experts %u", v);
  static const char *const no_bias[] = {"attention_bias", "mlp_bias",
                                        "use_bias", "mamba_proj_bias"};
  for (size_t i = 0; !st && i < sizeof no_bias / sizeof *no_bias; ++i)
    if (is_true(tc, no_bias[i]))
      st = fail(error, error_size, "config.json: %s is not supported",
                no_bias[i]);
  if (!st && !is_true(tc, "use_conv_bias"))
    st = fail(error, error_size, "config.json: use_conv_bias must be true");
  c->mtp_layers = 0;
  if (!st && get_u32(tc, "num_nextn_predict_layers", &c->mtp_layers, 0, error,
                     error_size) < 0)
    st = -1;

  json_t *eos = json_object_get(tc, "eos_token_id");
  if (!eos || json_is_null(eos))
    eos = json_object_get(root, "eos_token_id");
  if (!st && json_is_integer(eos)) {
    c->eos[c->eos_count++] = (uint32_t)json_integer_value(eos);
  } else if (!st && json_is_array(eos)) {
    for (size_t i = 0; i < json_array_size(eos) && c->eos_count < NH_MAX_EOS; ++i)
      if (json_is_integer(json_array_get(eos, i)))
        c->eos[c->eos_count++] =
            (uint32_t)json_integer_value(json_array_get(eos, i));
  }

  c->dt_lo = 0.0f;
  c->dt_hi = INFINITY;
  json_t *limit = json_object_get(tc, "time_step_limit");
  if (!st && json_is_array(limit) && json_array_size(limit) == 2 &&
      json_is_number(json_array_get(limit, 0)) &&
      json_is_number(json_array_get(limit, 1))) {
    c->dt_lo = (float)json_number_value(json_array_get(limit, 0));
    c->dt_hi = (float)json_number_value(json_array_get(limit, 1));
  }

  if (!st && !c->gguf) {
    json_t *q = json_object_get(root, "quantization");
    if (!json_is_object(q))
      q = json_object_get(root, "quantization_config");
    if (!json_is_object(q))
      q = json_object_get(tc, "quantization");
    if (!json_is_object(q))
      q = json_object_get(tc, "quantization_config");
    if (!json_is_object(q))
      st = fail(error, error_size, "config.json: not an MLX quantized checkpoint");
    if (!st && (get_u32(q, "group_size", &c->group_size, 1, error, error_size) ||
                get_u32(q, "bits", &c->bits, 1, error, error_size)))
      st = -1;
    if (!st) {
      const char *mode = json_string_value(json_object_get(q, "mode"));
      if (c->group_size != 64 ||
          (c->bits != 4 && c->bits != 5 && c->bits != 6 && c->bits != 8) ||
          (mode && strcmp(mode, "affine")))
        st = fail(error, error_size,
                  "config.json: expected MLX affine 4, 5, 6 or 8-bit group-64 weights "
                  "(got %u-bit g%u)",
                  c->bits, c->group_size);
    }
  }

  if (!st)
    st = read_pattern(tc, c, error, error_size);
  if (!st) {
    read_block_configs(tc, c);
    read_layer_array(tc, "layer_experts", c->layers, c->layer_experts);
    read_layer_array(tc, "layer_top_k", c->layers, c->layer_top_k);
    read_layer_array(tc, "layer_moe_intermediate_size", c->layers, c->layer_moe_inter);
    uint32_t max_e = 0, max_k = 0, max_i = 0;
    for (uint32_t l = 0; l < c->layers; ++l) {
      if (c->kind[l] != 'E')
        continue;
      if (!c->layer_experts[l])
        c->layer_experts[l] = c->n_experts;
      if (!c->layer_top_k[l])
        c->layer_top_k[l] = c->top_k;
      if (!c->layer_moe_inter[l])
        c->layer_moe_inter[l] = c->moe_inter;
      if (c->layer_experts[l] > max_e)
        max_e = c->layer_experts[l];
      if (c->layer_top_k[l] > max_k)
        max_k = c->layer_top_k[l];
      if (c->layer_moe_inter[l] > max_i)
        max_i = c->layer_moe_inter[l];
    }
    if (c->n_moe) {
      c->n_experts = max_e;
      c->top_k = max_k;
      c->moe_inter = max_i;
    }
  }
  json_decref(root);
  if (st)
    return -1;

  // What the kernels assume (src/nemotron_h.metal).
  uint32_t di = nh_d_inner(c);
  if (c->head_dim != 128 || !c->n_kv || c->n_heads % c->n_kv)
    return fail(error, error_size, "unsupported attention shape (%u heads, %u "
                "KV heads, head_dim %u)", c->n_heads, c->n_kv, c->head_dim);
  if (c->m_state != 128 || c->m_head_dim != 64 || c->conv_kernel != 4 ||
      !c->m_groups || c->m_heads % c->m_groups)
    return fail(error, error_size, "unsupported Mamba2 shape (state %u, head_dim "
                "%u, conv %u, %u heads in %u groups)", c->m_state, c->m_head_dim,
                c->conv_kernel, c->m_heads, c->m_groups);
  uint32_t gsz = di / c->m_groups;
  if (di % c->m_groups || gsz % 256 || gsz > 2048)
    return fail(error, error_size, "unsupported gated norm group %u", gsz);
  if (c->hidden % 128 || c->hidden > 4096 || c->shared_inter % 64 ||
      (c->moe_latent && (c->moe_latent % 64 || c->moe_latent > c->hidden)) ||
      nh_in_proj(c) % 64)
    return fail(error, error_size, "unsupported widths (hidden %u, latent %u, "
                "expert %u, shared %u)", c->hidden, c->moe_latent, c->moe_inter,
                c->shared_inter);
  for (uint32_t l = 0; l < c->layers; ++l) {
    if (c->kind[l] != 'E')
      continue;
    uint32_t el = c->layer_experts[l], kl = c->layer_top_k[l], fl = c->layer_moe_inter[l];
    if (!el || el > NH_MAX_EXPERTS || !kl || kl > NH_MAX_TOPK || kl > el || !fl || fl % 64)
      return fail(error, error_size, "unsupported MoE at layer %u (%u experts, top %u, width %u)",
                  l, el, kl, fl);
  }
  if (!c->vocab || !c->eos_count)
    return fail(error, error_size, "config.json: no vocabulary or eos_token_id");
  return 0;
}

// ---- Manifest --------------------------------------------------------------

typedef struct {
  const char *name;
  uint32_t index;
} name_entry;

static int by_name(const void *a, const void *b) {
  return strcmp(((const name_entry *)a)->name, ((const name_entry *)b)->name);
}

typedef struct {
  const qd_checkpoint *ck;
  name_entry *names;
  uint8_t *seen;
  uint32_t count, matched;
  uint64_t bytes;
  char *error;
  size_t size;
} manifest;

static const qd_tensor *find_t(manifest *m, uint32_t *out_idx, const char *name) {
  name_entry key = {.name = name};
  name_entry *f = bsearch(&key, m->names, m->count, sizeof *m->names, by_name);
  if (!f)
    return NULL;
  if (out_idx)
    *out_idx = f->index;
  return qd_checkpoint_tensor(m->ck, f->index);
}

static int claim(manifest *m, uint32_t idx, const qd_tensor *t) {
  if (t->component != QD_BACKBONE)
    return fail(m->error, m->size, "%s is not a backbone tensor", t->name);
  if (m->seen[idx]++)
    return fail(m->error, m->size, "%s bound twice", t->name);
  ++m->matched;
  m->bytes += t->bytes;
  return 0;
}

static int expect(manifest *m, uint64_t rows, uint64_t bytes, const char *fmt,
                  ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  uint32_t idx = 0;
  const qd_tensor *t = find_t(m, &idx, name);
  if (!t)
    return fail(m->error, m->size, "missing tensor %s", name);
  if (t->rows != rows || t->bytes != bytes)
    return fail(m->error, m->size,
                "%s: %llu rows / %llu bytes, expected %llu / %llu", name,
                (unsigned long long)t->rows, (unsigned long long)t->bytes,
                (unsigned long long)rows, (unsigned long long)bytes);
  return claim(m, idx, t);
}

static int expect_bytes(manifest *m, uint64_t bytes, const char *fmt, ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  uint32_t idx = 0;
  const qd_tensor *t = find_t(m, &idx, name);
  if (!t)
    return fail(m->error, m->size, "missing tensor %s", name);
  if (t->bytes != bytes)
    return fail(m->error, m->size, "%s: %llu bytes, expected %llu", name,
                (unsigned long long)t->bytes, (unsigned long long)bytes);
  return claim(m, idx, t);
}

// Matrix or expert bank: MLX affine (4/5/6/8-bit g64), BF16 (2D only), or
// in-place packed GGML (2D or 3D).
static int expect_matrix(manifest *m, uint32_t experts, uint64_t n, uint64_t k,
                         const char *stem) {
  char name[256];
  snprintf(name, sizeof name, "%s.weight", stem);
  uint32_t widx = 0;
  const qd_tensor *w = find_t(m, &widx, name);
  if (!w)
    return fail(m->error, m->size, "missing tensor %s", name);
  uint64_t e = experts ? experts : 1, rows = experts ? experts : n;
  if (w->dtype >= QD_TYPE_GGML) {
    qd_affine f = qd_affine_packed(w->dtype);
    uint64_t shape[3] = {k, n, e}, bytes = 0;
    if (!f.bits || !w->in_place || w->stored || w->rows != rows ||
        (experts ? w->rank != 3 || w->columns != n : w->rank != 2) ||
        qg_tensor_bytes(w->dtype - QD_TYPE_GGML, experts ? 3u : 2u, shape, NULL, &bytes) ||
        w->bytes != bytes)
      return fail(m->error, m->size, "%s: expected packed GGML [%llu, %llu%s]", name,
                  (unsigned long long)rows, (unsigned long long)(experts ? n : k),
                  experts ? ", ..." : "");
    return claim(m, widx, w);
  }
  if (!experts && w->dtype == QD_TYPE_BF16) {
    if (w->rows != n || w->bytes != n * k * 2u)
      return fail(m->error, m->size, "%s: expected BF16 [%llu, %llu]", name,
                  (unsigned long long)n, (unsigned long long)k);
    return claim(m, widx, w);
  }
  if (w->dtype != QD_TYPE_U32 || w->rows != rows || !w->bytes || (w->bytes * 8u) % (e * n * k))
    return fail(m->error, m->size, "%s: unsupported matrix format", name);
  uint64_t bits = (w->bytes * 8u) / (e * n * k);
  if (bits != 4 && bits != 5 && bits != 6 && bits != 8)
    return fail(m->error, m->size, "%s: unsupported %llu-bit MLX affine width", name,
                (unsigned long long)bits);
  if (claim(m, widx, w))
    return -1;
  return expect(m, rows, e * n * (k / 64u) * 2u, "%s.scales", stem) ||
         expect(m, rows, e * n * (k / 64u) * 2u, "%s.biases", stem);
}

int nh_manifest_check(const char *directory, const nh_config *c,
                      nh_manifest *out, char *error, size_t error_size) {
  memset(out, 0, sizeof *out);
  qd_checkpoint *ck = qd_checkpoint_open(directory, error, error_size);
  if (!ck)
    return -1;
  manifest m = {.ck = ck, .count = qd_checkpoint_count(ck), .error = error,
                .size = error_size};
  m.names = malloc((m.count ? m.count : 1) * sizeof *m.names);
  m.seen = calloc(m.count ? m.count : 1, 1);
  int st = (!m.names || !m.seen) ? fail(error, error_size, "out of memory") : 0;
  for (uint32_t i = 0; !st && i < m.count; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    m.names[i] = (name_entry){t->name, i};
    out->mtp += t->component == QD_MTP;
  }
  if (!st)
    qsort(m.names, m.count, sizeof *m.names, by_name);

  const char *P = "";
  if (!st && find_t(&m, NULL, "language_model.backbone.norm_f.weight"))
    P = "language_model.";
  uint64_t H = c->hidden, V = c->vocab, di = nh_d_inner(c);
  uint64_t cd = nh_conv_dim(c), ip = nh_in_proj(c), mi = nh_moe_in(c);
  uint64_t q = (uint64_t)c->n_heads * c->head_dim;
  uint64_t kv = (uint64_t)c->n_kv * c->head_dim;
  char stem[192];
  if (!st) {
    snprintf(stem, sizeof stem, "%sbackbone.embeddings", P);
    st = expect_matrix(&m, 0, V, H, stem) ||
         expect(&m, H, H * 2u, "%sbackbone.norm_f.weight", P);
    if (!st) {
      snprintf(stem, sizeof stem, "%slm_head", P);
      st = expect_matrix(&m, 0, V, H, stem);
    }
  }
  for (uint32_t l = 0; !st && l < c->layers; ++l) {
    st = expect(&m, H, H * 2u, "%sbackbone.layers.%u.norm.weight", P, l);
#define STEM(s) (snprintf(stem, sizeof stem, "%sbackbone.layers.%u.mixer." s, P, l), stem)
    if (st)
      break;
    if (c->kind[l] == 'M') {
      uint32_t aidx = 0;
      const qd_tensor *al = find_t(&m, &aidx, STEM("A_log"));
      st = expect_matrix(&m, 0, ip, H, STEM("in_proj")) ||
           expect_matrix(&m, 0, H, di, STEM("out_proj")) ||
           expect(&m, cd, cd * c->conv_kernel * 2u,
                  "%sbackbone.layers.%u.mixer.conv1d.weight", P, l) ||
           expect(&m, cd, cd * 2u, "%sbackbone.layers.%u.mixer.conv1d.bias", P, l) ||
           (!al || al->rows != c->m_heads ||
                    (al->bytes != c->m_heads * 2ull && al->bytes != c->m_heads * 4ull)
                ? fail(error, error_size, "missing or invalid %sbackbone.layers.%u.mixer.A_log", P,
                       l)
                : claim(&m, aidx, al)) ||
           expect(&m, c->m_heads, c->m_heads * 2ull,
                  "%sbackbone.layers.%u.mixer.D", P, l) ||
           expect(&m, c->m_heads, c->m_heads * 2ull,
                  "%sbackbone.layers.%u.mixer.dt_bias", P, l) ||
           expect_bytes(&m, di * 2u, "%sbackbone.layers.%u.mixer.norm.weight", P, l);
    } else if (c->kind[l] == '*') {
      st = expect_matrix(&m, 0, q, H, STEM("q_proj")) ||
           expect_matrix(&m, 0, kv, H, STEM("k_proj")) ||
           expect_matrix(&m, 0, kv, H, STEM("v_proj")) ||
           expect_matrix(&m, 0, H, q, STEM("o_proj"));
    } else {
      uint32_t el = nh_layer_experts(c, l), fl = nh_layer_moe_inter(c, l);
      st = expect(&m, el, (uint64_t)el * H * 2u, "%sbackbone.layers.%u.mixer.gate.weight", P, l) ||
           expect(&m, el, (uint64_t)el * 4ull,
                  "%sbackbone.layers.%u.mixer.gate.e_score_correction_bias", P, l) ||
           (c->moe_latent && (expect_matrix(&m, 0, c->moe_latent, H, STEM("fc1_latent_proj")) ||
                              expect_matrix(&m, 0, H, c->moe_latent, STEM("fc2_latent_proj")))) ||
           expect_matrix(&m, el, fl, mi, STEM("switch_mlp.fc1")) ||
           expect_matrix(&m, el, mi, fl, STEM("switch_mlp.fc2")) ||
           expect_matrix(&m, 0, c->shared_inter, H, STEM("shared_experts.up_proj")) ||
           expect_matrix(&m, 0, H, c->shared_inter, STEM("shared_experts.down_proj"));
    }
#undef STEM
  }
  for (uint32_t i = 0; !st && i < m.count; ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (t->component == QD_BACKBONE && !m.seen[i])
      st = fail(error, error_size, "unexpected tensor %s", t->name);
  }
  out->tensors = m.count;
  out->matched = m.matched;
  out->backbone_bytes = m.bytes;
  free(m.names);
  free(m.seen);
  qd_checkpoint_close(ck);
  return st ? -1 : 0;
}
