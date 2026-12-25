// Nemotron-H config.json reader and checkpoint manifest check. CPU only: no
// Metal, no tensor payloads (see nemotron_h.h).
#include "nemotron_h.h"

#include "checkpoint.h"
#include "gguf_model.h"

#include <jansson.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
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

static int read_pattern(json_t *root, nh_config *c, char *error, size_t size) {
  json_t *pat = json_object_get(root, "hybrid_override_pattern");
  if (!pat || json_is_null(pat))
    pat = json_object_get(root, "layers_block_type");
  if (!pat || json_is_null(pat))
    pat = json_object_get(root, "layer_types");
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
  int st = 0;
  const char *mt = json_string_value(json_object_get(root, "model_type"));
  if (!mt || strcmp(mt, "nemotron_h"))
    st = fail(error, error_size, "%s: model_type is not nemotron_h", path);

#define U32(key, field)                                                        \
  if (!st && get_u32(root, key, &c->field, 1, error, error_size))              \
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
  if (!st && get_u32(root, "num_hidden_layers", &c->layers, 0, error,
                     error_size) < 0)
    st = -1;
  if (!st && get_f32(root, "layer_norm_epsilon", &c->eps, error, error_size))
    st = -1;
  if (!st && get_f32(root, "routed_scaling_factor", &c->route_scale, error,
                     error_size))
    st = -1;
  c->norm_topk = is_true(root, "norm_topk_prob");

  uint32_t v = 1;
  if (!st && get_u32(root, "n_group", &v, 0, error, error_size) < 0)
    st = -1;
  if (!st && v != 1)
    st = fail(error, error_size, "config.json: grouped routing (n_group %u)", v);
  v = 1;
  if (!st && get_u32(root, "topk_group", &v, 0, error, error_size) < 0)
    st = -1;
  if (!st && v != 1)
    st = fail(error, error_size, "config.json: topk_group %u", v);
  json_t *latent = json_object_get(root, "moe_latent_size");
  if (!st && latent && !json_is_null(latent))
    st = fail(error, error_size, "config.json: moe_latent_size is set");
  v = 0;
  if (!st && get_u32(root, "n_shared_experts", &v, 1, error, error_size))
    st = -1;
  if (!st && v != 1)
    st = fail(error, error_size, "config.json: n_shared_experts %u", v);
  static const char *const no_bias[] = {"attention_bias", "mlp_bias",
                                        "use_bias", "mamba_proj_bias"};
  for (size_t i = 0; !st && i < sizeof no_bias / sizeof *no_bias; ++i)
    if (is_true(root, no_bias[i]))
      st = fail(error, error_size, "config.json: %s is not supported",
                no_bias[i]);
  if (!st && !is_true(root, "use_conv_bias"))
    st = fail(error, error_size, "config.json: use_conv_bias must be true");
  c->mtp_layers = 0;
  if (!st && get_u32(root, "num_nextn_predict_layers", &c->mtp_layers, 0, error,
                     error_size) < 0)
    st = -1;

  json_t *eos = json_object_get(root, "eos_token_id");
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
  json_t *limit = json_object_get(root, "time_step_limit");
  if (!st && json_is_array(limit) && json_array_size(limit) == 2 &&
      json_is_number(json_array_get(limit, 0)) &&
      json_is_number(json_array_get(limit, 1))) {
    c->dt_lo = (float)json_number_value(json_array_get(limit, 0));
    c->dt_hi = (float)json_number_value(json_array_get(limit, 1));
  }

  json_t *q = json_object_get(root, "quantization");
  if (!json_is_object(q))
    q = json_object_get(root, "quantization_config");
  if (!st && !json_is_object(q))
    st = fail(error, error_size, "config.json: not an MLX quantized checkpoint");
  if (!st && (get_u32(q, "group_size", &c->group_size, 1, error, error_size) ||
              get_u32(q, "bits", &c->bits, 1, error, error_size)))
    st = -1;
  if (!st) {
    const char *mode = json_string_value(json_object_get(q, "mode"));
    const char *key;
    json_t *val;
    int overrides = 0;
    json_object_foreach(q, key, val) overrides += json_is_object(val);
    if (c->group_size != 64 || c->bits != 4 || (mode && strcmp(mode, "affine")) ||
        overrides)
      st = fail(error, error_size,
                "config.json: only uniform 4-bit affine group-64 weights are "
                "supported (got %u-bit g%u%s)",
                c->bits, c->group_size, overrides ? " with overrides" : "");
  }

  if (!st)
    st = read_pattern(root, c, error, error_size);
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
  if (di % c->m_groups || gsz % 256 || gsz > 1024)
    return fail(error, error_size, "unsupported gated norm group %u", gsz);
  if (c->hidden % 128 || c->hidden > 3072 || c->moe_inter % 64 || c->shared_inter % 64 ||
      nh_in_proj(c) % 64)
    return fail(error, error_size, "unsupported widths (hidden %u, expert %u, "
                "shared %u)", c->hidden, c->moe_inter, c->shared_inter);
  if (!c->n_experts || c->n_experts > NH_MAX_EXPERTS || !c->top_k ||
      c->top_k > NH_MAX_TOPK || c->top_k > c->n_experts)
    return fail(error, error_size, "unsupported MoE (%u experts, top %u)",
                c->n_experts, c->top_k);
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

static int expect(manifest *m, uint64_t rows, uint64_t bytes, const char *fmt,
                  ...) {
  char name[256];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  name_entry key = {.name = name};
  name_entry *f = bsearch(&key, m->names, m->count, sizeof *m->names, by_name);
  if (!f)
    return fail(m->error, m->size, "missing tensor %s", name);
  const qd_tensor *t = qd_checkpoint_tensor(m->ck, f->index);
  if (t->component != QD_BACKBONE)
    return fail(m->error, m->size, "%s is not a backbone tensor", name);
  if (t->rows != rows || t->bytes != bytes)
    return fail(m->error, m->size,
                "%s: %llu rows / %llu bytes, expected %llu / %llu", name,
                (unsigned long long)t->rows, (unsigned long long)t->bytes,
                (unsigned long long)rows, (unsigned long long)bytes);
  if (m->seen[f->index]++)
    return fail(m->error, m->size, "%s bound twice", name);
  ++m->matched;
  m->bytes += bytes;
  return 0;
}

// MLX affine 4-bit, group 64: weight U32 [.., n, k/8], scales and biases BF16
// [.., n, k/64]. experts 0 for a plain linear.
static int expect_q4(manifest *m, uint32_t experts, uint64_t n, uint64_t k,
                     const char *stem) {
  uint64_t e = experts ? experts : 1, rows = experts ? experts : n;
  return expect(m, rows, e * n * k / 2, "%s.weight", stem) ||
         expect(m, rows, e * n * (k / 64) * 2, "%s.scales", stem) ||
         expect(m, rows, e * n * (k / 64) * 2, "%s.biases", stem);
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

  uint64_t H = c->hidden, V = c->vocab, di = nh_d_inner(c);
  uint64_t cd = nh_conv_dim(c), ip = nh_in_proj(c);
  uint64_t q = (uint64_t)c->n_heads * c->head_dim;
  uint64_t kv = (uint64_t)c->n_kv * c->head_dim;
  if (!st)
    st = expect_q4(&m, 0, V, H, "backbone.embeddings") ||
         expect(&m, H, H * 2, "backbone.norm_f.weight") ||
         expect_q4(&m, 0, V, H, "lm_head");
  char stem[160];
  for (uint32_t l = 0; !st && l < c->layers; ++l) {
    st = expect(&m, H, H * 2, "backbone.layers.%u.norm.weight", l);
#define STEM(s) (snprintf(stem, sizeof stem, "backbone.layers.%u.mixer." s, l), stem)
    if (st)
      break;
    if (c->kind[l] == 'M') {
      st = expect_q4(&m, 0, ip, H, STEM("in_proj")) ||
           expect_q4(&m, 0, H, di, STEM("out_proj")) ||
           expect(&m, cd, cd * c->conv_kernel * 2,
                  "backbone.layers.%u.mixer.conv1d.weight", l) ||
           expect(&m, cd, cd * 2, "backbone.layers.%u.mixer.conv1d.bias", l) ||
           expect(&m, c->m_heads, c->m_heads * 2ull,
                  "backbone.layers.%u.mixer.A_log", l) ||
           expect(&m, c->m_heads, c->m_heads * 2ull,
                  "backbone.layers.%u.mixer.D", l) ||
           expect(&m, c->m_heads, c->m_heads * 2ull,
                  "backbone.layers.%u.mixer.dt_bias", l) ||
           expect(&m, di, di * 2, "backbone.layers.%u.mixer.norm.weight", l);
    } else if (c->kind[l] == '*') {
      st = expect_q4(&m, 0, q, H, STEM("q_proj")) ||
           expect_q4(&m, 0, kv, H, STEM("k_proj")) ||
           expect_q4(&m, 0, kv, H, STEM("v_proj")) ||
           expect_q4(&m, 0, H, q, STEM("o_proj"));
    } else {
      st = expect(&m, c->n_experts, c->n_experts * H * 2,
                  "backbone.layers.%u.mixer.gate.weight", l) ||
           expect(&m, c->n_experts, c->n_experts * 4ull,
                  "backbone.layers.%u.mixer.gate.e_score_correction_bias", l) ||
           expect_q4(&m, c->n_experts, c->moe_inter, H, STEM("switch_mlp.fc1")) ||
           expect_q4(&m, c->n_experts, H, c->moe_inter, STEM("switch_mlp.fc2")) ||
           expect_q4(&m, 0, c->shared_inter, H, STEM("shared_experts.up_proj")) ||
           expect_q4(&m, 0, H, c->shared_inter, STEM("shared_experts.down_proj"));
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
