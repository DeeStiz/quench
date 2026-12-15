// Gemma 4 config parser and checkpoint role binder. See gemma4_config.h.
#include "gemma4_config.h"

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

static int text_is(json_t *v, const char *s) {
  return json_is_string(v) && !strcmp(json_string_value(v), s);
}

static int num_eq(json_t *obj, const char *key, double val) {
  json_t *v = json_object_get(obj, key);
  return json_is_number(v) && json_number_value(v) == val;
}

static int uint_field(json_t *obj, const char *key, uint32_t *out) {
  json_t *v = json_object_get(obj, key);
  if (!json_is_integer(v))
    return 0;
  json_int_t n = json_integer_value(v);
  if (n < 0 || n > (json_int_t)UINT32_MAX)
    return 0;
  *out = (uint32_t)n;
  return 1;
}

float gemma4_embed_scale(uint32_t hidden) {
  float s = sqrtf((float)hidden);
  uint32_t u;
  memcpy(&u, &s, sizeof u);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  float r;
  memcpy(&r, &u, sizeof r);
  return r;
}

uint32_t gemma4_expected_tensor_count(const gemma4_config *c) {
  uint32_t total = 4; // embed_tokens.{weight,scales,biases} + norm.weight
  for (uint32_t i = 0; i < c->layers; i++) {
    total += c->layer_is_full[i] ? 25u : 28u;
    if (c->enable_moe)
      total += 17u; // 9 switch_glu + 3 router.proj + 2 router vecs + 3 norms
  }
  return total;
}

static int parse_quantization(json_t *q, uint32_t layers, int enable_moe,
                              gemma4_config *out) {
  if (!json_is_object(q) || !num_eq(q, "bits", 4) ||
      !num_eq(q, "group_size", 64) ||
      !text_is(json_object_get(q, "mode"), "affine"))
    return 0;
  out->bits = 4;
  out->group = 64;
  out->router_bits = 4;
  out->router_group = 64;

  uint32_t router_overrides = 0;
  uint32_t seen_bits = 0;
  const char *key;
  json_t *val;
  json_object_foreach(q, key, val) {
    if (!strcmp(key, "bits") || !strcmp(key, "group_size") ||
        !strcmp(key, "mode"))
      continue;
    if (!enable_moe)
      return 0;
    unsigned idx = 0;
    int consumed = 0;
    if (sscanf(key, "language_model.model.layers.%u.router.proj%n", &idx,
               &consumed) != 1 ||
        key[consumed] != '\0' || idx >= layers || !json_is_object(val))
      return 0;
    uint32_t rb = 0, rg = 0;
    if (!uint_field(val, "bits", &rb) || !uint_field(val, "group_size", &rg) ||
        (rb != 4 && rb != 8) || rg != 64)
      return 0;
    if (router_overrides && rb != seen_bits)
      return 0;
    seen_bits = rb;
    router_overrides++;
  }
  if (router_overrides) {
    if (router_overrides != layers)
      return 0;
    out->router_bits = seen_bits;
  }
  return 1;
}

int gemma4_parse_config(const char *directory, gemma4_config *out, char *error,
                        size_t error_size) {
  memset(out, 0, sizeof *out);
  char path[4096];
  if (snprintf(path, sizeof path, "%s/config.json", directory) >=
      (int)sizeof path)
    return fail(error, error_size, "Gemma 4 directory path too long");
  json_t *root = json_load_file(path, JSON_REJECT_DUPLICATES, NULL);
  if (!root || !json_is_object(root)) {
    json_decref(root);
    return fail(error, error_size, "cannot read %s", path);
  }
  json_t *mt = json_object_get(root, "model_type");
  json_t *tc = json_object_get(root, "text_config");
  json_t *q = json_object_get(root, "quantization");
  int is_unified = text_is(mt, "gemma4_unified") && json_is_object(tc) &&
                   text_is(json_object_get(tc, "model_type"),
                           "gemma4_unified_text");
  int is_gemma4 =
      (text_is(mt, "gemma4") && json_is_object(tc) &&
       text_is(json_object_get(tc, "model_type"), "gemma4_text")) ||
      (text_is(mt, "gemma4_text") && !tc);
  if (!is_unified && !is_gemma4) {
    json_decref(root);
    return fail(error, error_size,
                "expected Gemma 4 Unified or Gemma 4 text model_type");
  }
  json_t *c = json_is_object(tc) ? tc : root;
  out->is_unified = is_unified;
  json_t *moe_v = json_object_get(c, "enable_moe_block");
  if (!json_is_boolean(moe_v))
    goto bad;
  out->enable_moe = json_is_true(moe_v) ? 1 : 0;

  if (!uint_field(c, "hidden_size", &out->hidden) ||
      !uint_field(c, "intermediate_size", &out->ff) ||
      !uint_field(c, "vocab_size", &out->vocab) ||
      !uint_field(c, "num_hidden_layers", &out->layers) ||
      !uint_field(c, "num_attention_heads", &out->heads) ||
      !uint_field(c, "num_key_value_heads", &out->kv_heads) ||
      !uint_field(c, "num_global_key_value_heads", &out->global_kv_heads) ||
      !uint_field(c, "head_dim", &out->head_dim) ||
      !uint_field(c, "global_head_dim", &out->global_head_dim) ||
      !uint_field(c, "sliding_window", &out->window) ||
      !uint_field(c, "max_position_embeddings", &out->max_position))
    goto bad;

  if (!parse_quantization(q, out->layers, out->enable_moe, out))
    goto bad;

  json_t *rope = json_object_get(c, "rope_parameters");
  json_t *local = json_object_get(rope, "sliding_attention");
  json_t *global = json_object_get(rope, "full_attention");
  json_t *types = json_object_get(c, "layer_types");

  int valid =
      out->hidden >= 256 && out->hidden <= 16384 && (out->hidden % 64u) == 0 &&
      out->ff >= 64 && out->ff <= 65536 && (out->ff % 64u) == 0 &&
      out->vocab == 262144u && out->layers >= 1 &&
      out->layers <= GEMMA4_MAX_LAYERS && out->heads >= 1 && out->heads <= 64 &&
      out->kv_heads >= 1 && (out->heads % out->kv_heads) == 0 &&
      out->global_kv_heads >= 1 && (out->heads % out->global_kv_heads) == 0 &&
      out->head_dim == 256u && out->global_head_dim == 512u &&
      out->window == 1024u && out->max_position == 262144u &&
      num_eq(c, "num_kv_shared_layers", 0) &&
      num_eq(c, "hidden_size_per_layer_input", 0) &&
      num_eq(c, "rms_norm_eps", 1e-6) &&
      num_eq(c, "final_logit_softcapping", 30) &&
      json_is_true(json_object_get(c, "tie_word_embeddings")) &&
      json_is_true(json_object_get(c, "attention_k_eq_v")) &&
      json_is_false(json_object_get(c, "attention_bias")) &&
      json_is_false(json_object_get(c, "use_double_wide_mlp")) &&
      text_is(json_object_get(c, "hidden_activation"), "gelu_pytorch_tanh") &&
      text_is(json_object_get(local, "rope_type"), "default") &&
      num_eq(local, "rope_theta", 10000) &&
      text_is(json_object_get(global, "rope_type"), "proportional") &&
      num_eq(global, "rope_theta", 1000000) &&
      num_eq(global, "partial_rotary_factor", 0.25) &&
      json_array_size(types) == out->layers;

  if (valid && out->enable_moe) {
    valid = uint_field(c, "num_experts", &out->num_experts) &&
            uint_field(c, "top_k_experts", &out->top_k) &&
            uint_field(c, "moe_intermediate_size", &out->moe_ff) &&
            out->num_experts >= 1 && out->num_experts <= 256 &&
            out->top_k >= 1 && out->top_k <= 16 &&
            out->top_k <= out->num_experts && out->moe_ff >= 64 &&
            out->moe_ff <= 16384 && (out->moe_ff % 64u) == 0 &&
            (out->num_experts % 64u) == 0;
  }

  for (uint32_t i = 0; valid && i < out->layers; i++) {
    json_t *lt = json_array_get(types, i);
    if (text_is(lt, "full_attention"))
      out->layer_is_full[i] = 1;
    else if (text_is(lt, "sliding_attention"))
      out->layer_is_full[i] = 0;
    else
      valid = 0;
  }
  if (!valid)
    goto bad;

  out->embed_scale = gemma4_embed_scale(out->hidden);
  out->rms_eps = 1e-6f;
  out->softcap = 30.0f;
  out->local_theta = 10000.0f;
  out->global_theta = 1000000.0f;
  out->global_partial_rotary = 0.25f;
  json_decref(root);
  return 0;

bad:
  json_decref(root);
  return fail(error, error_size,
              is_unified
                  ? "expected Gemma 4 Unified with MLX affine 4-bit, group 64"
                  : "expected Gemma 4 with MLX affine 4-bit, group 64");
}

static int cmp_ref(const void *a, const void *b) {
  return strcmp(((const gemma4_tensor_ref *)a)->name,
                ((const gemma4_tensor_ref *)b)->name);
}

static int find_tensor(const gemma4_tensor_ref *refs, uint32_t count,
                       const char *prefix, const char *role, const char *suffix,
                       uint32_t rank, uint64_t rows, uint64_t cols,
                       uint64_t expected_bytes, uint8_t type, int check_align,
                       uint32_t *out, char *error, size_t err_size) {
  char name[224];
  snprintf(name, sizeof name, "%s%s%s", prefix, role, suffix);
  gemma4_tensor_ref key = {.name = name};
  const gemma4_tensor_ref *r =
      bsearch(&key, refs, count, sizeof *refs, cmp_ref);
  if (!r)
    return fail(error, err_size, "missing Gemma tensor: %s", name);
  if (r->rank != rank || r->rows != rows || r->cols != cols ||
      r->bytes != expected_bytes || r->dtype != type ||
      (check_align && r->remainder))
    return fail(error, err_size, "incorrect Gemma tensor layout: %s", name);
  if (out)
    *out = r->handle;
  return 0;
}

static int bind_mat2d(const gemma4_tensor_ref *refs, uint32_t count,
                      const char *prefix, const char *role, uint32_t k,
                      uint32_t n, uint32_t bits, uint32_t group,
                      int check_align, q35_matrix *m, char *error,
                      size_t err_size) {
  uint32_t packed_k = (k * bits) / 32u;
  uint32_t groups_k = k / group;
  m->bits = bits;
  m->group = group;
  return find_tensor(refs, count, prefix, role, ".weight", 2, n, packed_k,
                     (uint64_t)n * packed_k * 4u, QD_TYPE_U32, check_align,
                     &m->weight, error, err_size) ||
         find_tensor(refs, count, prefix, role, ".scales", 2, n, groups_k,
                     (uint64_t)n * groups_k * 2u, QD_TYPE_BF16, check_align,
                     &m->scales, error, err_size) ||
         find_tensor(refs, count, prefix, role, ".biases", 2, n, groups_k,
                     (uint64_t)n * groups_k * 2u, QD_TYPE_BF16, check_align,
                     &m->biases, error, err_size);
}

static int bind_mat3d(const gemma4_tensor_ref *refs, uint32_t count,
                      const char *prefix, const char *role, uint32_t e,
                      uint32_t k, uint32_t n, uint32_t bits, uint32_t group,
                      int check_align, q35_matrix *m, char *error,
                      size_t err_size) {
  uint32_t packed_k = (k * bits) / 32u;
  uint32_t groups_k = k / group;
  m->bits = bits;
  m->group = group;
  return find_tensor(refs, count, prefix, role, ".weight", 3, e, n,
                     (uint64_t)e * n * packed_k * 4u, QD_TYPE_U32, check_align,
                     &m->weight, error, err_size) ||
         find_tensor(refs, count, prefix, role, ".scales", 3, e, n,
                     (uint64_t)e * n * groups_k * 2u, QD_TYPE_BF16, check_align,
                     &m->scales, error, err_size) ||
         find_tensor(refs, count, prefix, role, ".biases", 3, e, n,
                     (uint64_t)e * n * groups_k * 2u, QD_TYPE_BF16, check_align,
                     &m->biases, error, err_size);
}

int gemma4_bind_refs(const gemma4_config *c, const gemma4_tensor_ref *in_refs,
                     uint32_t n, int check_bound, gemma4_roles *out,
                     char *error, size_t error_size) {
  if (check_bound && n != gemma4_expected_tensor_count(c))
    return fail(error, error_size,
                "unexpected Gemma text tensor count (%u, expected %u)", n,
                gemma4_expected_tensor_count(c));

  gemma4_tensor_ref *refs = malloc((size_t)(n ? n : 1u) * sizeof *refs);
  if (!refs)
    return fail(error, error_size, "out of memory");
  if (n)
    memcpy(refs, in_refs, (size_t)n * sizeof *refs);
  qsort(refs, n, sizeof *refs, cmp_ref);

  gemma4_roles tmp = {0};
  gemma4_roles *dst = out ? out : &tmp;
  int ca = check_bound;
  const char *base = "language_model.model.";
  uint32_t H = c->hidden, FF = c->ff, V = c->vocab, HEADS = c->heads;

  int rc = bind_mat2d(refs, n, base, "embed_tokens", H, V, c->bits, c->group,
                      ca, &dst->table, error, error_size) ||
           find_tensor(refs, n, base, "norm.weight", "", 1, H, 0,
                       (uint64_t)H * 2u, QD_TYPE_BF16, ca, &dst->norm, error,
                       error_size);

  for (uint32_t i = 0; !rc && i < c->layers; i++) {
    gemma4_layer *l = dst->layers + i;
    int is_full = c->layer_is_full[i];
    uint32_t d = is_full ? c->global_head_dim : c->head_dim;
    uint32_t kvh = is_full ? c->global_kv_heads : c->kv_heads;
    uint32_t kv = d * kvh;
    char p[96];
    snprintf(p, sizeof p, "%slayers.%u.", base, i);

#define M2(field, name, k, rows, bits, grp)                                    \
  bind_mat2d(refs, n, p, name, k, rows, bits, grp, ca, &l->field, error,       \
             error_size)
#define V1(field, name, len)                                                   \
  find_tensor(refs, n, p, name, "", 1, len, 0, (uint64_t)(len) * 2u,           \
              QD_TYPE_BF16, ca, &l->field, error, error_size)
    rc = M2(q, "self_attn.q_proj", H, HEADS * d, c->bits, c->group) ||
         M2(k, "self_attn.k_proj", H, kv, c->bits, c->group) ||
         (!is_full && M2(v, "self_attn.v_proj", H, kv, c->bits, c->group)) ||
         M2(o, "self_attn.o_proj", HEADS * d, H, c->bits, c->group) ||
         M2(gate, "mlp.gate_proj", H, FF, c->bits, c->group) ||
         M2(up, "mlp.up_proj", H, FF, c->bits, c->group) ||
         M2(down, "mlp.down_proj", FF, H, c->bits, c->group) ||
         V1(input, "input_layernorm.weight", H) ||
         V1(post, "post_attention_layernorm.weight", H) ||
         V1(pre_ff, "pre_feedforward_layernorm.weight", H) ||
         V1(post_ff, "post_feedforward_layernorm.weight", H) ||
         V1(qn, "self_attn.q_norm.weight", d) ||
         V1(kn, "self_attn.k_norm.weight", d) ||
         V1(scalar, "layer_scalar", 1);

    if (!rc && c->enable_moe) {
      gemma4_moe_layer *ml = &l->moe;
      uint32_t E = c->num_experts, MF = c->moe_ff;
      rc = bind_mat2d(refs, n, p, "router.proj", H, E, c->router_bits,
                      c->router_group, ca, &ml->router_proj, error,
                      error_size) ||
           find_tensor(refs, n, p, "router.scale", "", 1, H, 0,
                       (uint64_t)H * 2u, QD_TYPE_BF16, ca, &ml->router_scale,
                       error, error_size) ||
           find_tensor(refs, n, p, "router.per_expert_scale", "", 1, E, 0,
                       (uint64_t)E * 2u, QD_TYPE_BF16, ca,
                       &ml->per_expert_scale, error, error_size) ||
           find_tensor(refs, n, p, "pre_feedforward_layernorm_2.weight", "", 1,
                       H, 0, (uint64_t)H * 2u, QD_TYPE_BF16, ca, &ml->pre_ff2,
                       error, error_size) ||
           find_tensor(refs, n, p, "post_feedforward_layernorm_1.weight", "", 1,
                       H, 0, (uint64_t)H * 2u, QD_TYPE_BF16, ca, &ml->post_ff1,
                       error, error_size) ||
           find_tensor(refs, n, p, "post_feedforward_layernorm_2.weight", "", 1,
                       H, 0, (uint64_t)H * 2u, QD_TYPE_BF16, ca, &ml->post_ff2,
                       error, error_size) ||
           bind_mat3d(refs, n, p, "experts.switch_glu.gate_proj", E, H, MF,
                      c->bits, c->group, ca, &ml->gate, error, error_size) ||
           bind_mat3d(refs, n, p, "experts.switch_glu.up_proj", E, H, MF,
                      c->bits, c->group, ca, &ml->up, error, error_size) ||
           bind_mat3d(refs, n, p, "experts.switch_glu.down_proj", E, MF, H,
                      c->bits, c->group, ca, &ml->down, error, error_size);
    }
#undef V1
#undef M2
  }
  free(refs);
  return rc;
}

int gemma4_validate_checkpoint(const gemma4_config *c, const qd_checkpoint *ck,
                               char *error, size_t error_size) {
  uint32_t n = qd_checkpoint_count(ck);
  gemma4_tensor_ref *refs = malloc((size_t)(n ? n : 1u) * sizeof *refs);
  if (!refs)
    return fail(error, error_size, "out of memory");
  for (uint32_t i = 0; i < n; i++) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    refs[i] = (gemma4_tensor_ref){t->name, t->rows, t->columns, t->bytes,
                                  t->rank, 0,       0,          t->dtype};
  }
  int rc = gemma4_bind_refs(c, refs, n, 0, NULL, error, error_size);
  free(refs);
  return rc;
}
