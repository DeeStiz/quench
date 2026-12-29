// Gemma 4 config parser and checkpoint role binder. See gemma4_config.h.
#include "gemma4_config.h"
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

static const char *const matrix_names[GEMMA4_FORMATS] = {
    [GEMMA4_Q] = "self_attn.q_proj",
    [GEMMA4_K] = "self_attn.k_proj",
    [GEMMA4_V] = "self_attn.v_proj",
    [GEMMA4_O] = "self_attn.o_proj",
    [GEMMA4_GATE] = "mlp.gate_proj",
    [GEMMA4_UP] = "mlp.up_proj",
    [GEMMA4_DOWN] = "mlp.down_proj",
    [GEMMA4_ROUTER] = "router.proj",
    [GEMMA4_EXPERT_GATE] = "experts.switch_glu.gate_proj",
    [GEMMA4_EXPERT_UP] = "experts.switch_glu.up_proj",
    [GEMMA4_EXPERT_DOWN] = "experts.switch_glu.down_proj",
    [GEMMA4_INPUT_GATE] = "per_layer_input_gate",
    [GEMMA4_INPUT_PROJ] = "per_layer_projection",
};

static int parse_module(const json_t *quantization, const char *module, qd_affine *out,
                        char *error, size_t error_size) {
  if (qd_affine_parse(quantization, module, NULL, out, error, error_size))
    return -1;
  if (out->lut)
    return fail(error, error_size, "%s uses lut4; Gemma 4 reads MLX affine codes", module);
  return 0;
}

static int parse_formats(const json_t *quantization, gemma4_config *c,
                         char *error, size_t error_size) {
  if (!json_is_object(quantization))
    return fail(error, error_size,
                "config.json: missing quantization; Quench reads Gemma 4 as "
                QD_AFFINE_SUPPORTED);
  if (parse_module(quantization, "language_model.model.embed_tokens",
                   &c->embed, error, error_size))
    return -1;
  if (c->layer_inputs &&
      (parse_module(quantization, GEMMA4_TABLE_NAME, &c->input_table,
                    error, error_size) ||
       parse_module(quantization,
                    "language_model.model.per_layer_model_projection",
                    &c->input_proj, error, error_size)))
    return -1;
  for (uint32_t i = 0; i < c->layers; i++)
    for (int m = 0; m < GEMMA4_FORMATS; m++) {
      if (m >= GEMMA4_INPUT_GATE ? !c->layer_inputs
          : m >= GEMMA4_ROUTER   ? !c->enable_moe
                                 : (m == GEMMA4_K || m == GEMMA4_V) &&
                                       !gemma4_owns_kv(c, i))
        continue;
      char module[96];
      snprintf(module, sizeof module, "language_model.model.layers.%u.%s", i,
               matrix_names[m]);
      if (parse_module(quantization, module, &c->formats[i][m], error,
                       error_size)) {
        // A router may stay in BF16: named as false, or with no entry in a
        // file whose defaults Quench can't read. Its tensors tell.
        const json_t *own = json_object_get(quantization, module);
        if (m != GEMMA4_ROUTER || (own && !json_is_false(own)))
          return -1;
      }
    }
  return 0;
}

// How the layers share keys and values, and what the small models add.
static int parse_layers(json_t *c, gemma4_config *out) {
  json_t *types = json_object_get(c, "layer_types"),
         *wide = json_object_get(c, "use_double_wide_mlp"),
         *same = json_object_get(c, "attention_k_eq_v");
  if (json_array_size(types) != out->layers || !json_is_boolean(wide) ||
      !json_is_boolean(same) ||
      !uint_field(c, "num_kv_shared_layers", &out->shared) ||
      !uint_field(c, "hidden_size_per_layer_input", &out->layer_inputs) ||
      out->shared >= out->layers)
    return 0;
  for (uint32_t i = 0; i < out->layers; i++) {
    json_t *type = json_array_get(types, i);
    out->layer_is_full[i] = (uint8_t)text_is(type, "full_attention");
    if (!out->layer_is_full[i] && !text_is(type, "sliding_attention"))
      return 0;
  }
  // Each layer without a cache needs an earlier one of its kind that has it.
  for (uint32_t i = 0; i < out->layers; i++) {
    uint32_t from = gemma4_kv_layer(out, i);
    if (!gemma4_owns_kv(out, from) ||
        out->layer_is_full[from] != out->layer_is_full[i])
      return 0;
  }
  if (json_is_true(wide)) {
    if (!out->shared || out->ff > 32768)
      return 0;
    out->shared_ff = 2 * out->ff;
  }
  // Without a projection shared by keys and values, full layers have the key
  // heads of sliding ones.
  out->full_values = json_is_false(same);
  json_t *full_heads = json_object_get(c, "num_global_key_value_heads");
  if (out->full_values && (!full_heads || json_is_null(full_heads)))
    out->global_kv_heads = out->kv_heads;
  else if (!uint_field(c, "num_global_key_value_heads", &out->global_kv_heads) ||
           (out->full_values && out->global_kv_heads != out->kv_heads))
    return 0;
  // The kernels take 256 values per layer and token.
  if (out->layer_inputs &&
      (out->layer_inputs != 256 || !num_eq(c, "vocab_size_per_layer_input", out->vocab)))
    return 0;
  // No release combines these with experts.
  return !out->enable_moe ||
         (!out->shared && !out->layer_inputs && !out->full_values);
}

int gemma4_parse_config(const char *directory, gemma4_config *out, char *error,
                        size_t error_size) {
  memset(out, 0, sizeof *out);
  char path[4096];
  if (snprintf(path, sizeof path, "%s/config.json", directory) >=
      (int)sizeof path)
    return fail(error, error_size, "Gemma 4 directory path too long");
  json_t *root = qd_load_model_json(path, JSON_REJECT_DUPLICATES, NULL);
  if (!root || !json_is_object(root)) {
    json_decref(root);
    return fail(error, error_size, "cannot read %s", path);
  }
  json_t *mt = json_object_get(root, "model_type");
  json_t *tc = json_object_get(root, "text_config");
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
      !uint_field(c, "head_dim", &out->head_dim) ||
      !uint_field(c, "global_head_dim", &out->global_head_dim) ||
      !uint_field(c, "sliding_window", &out->window) ||
      !uint_field(c, "max_position_embeddings", &out->max_position))
    goto bad;

  json_t *rope = json_object_get(c, "rope_parameters");
  json_t *local = json_object_get(rope, "sliding_attention");
  json_t *global = json_object_get(rope, "full_attention");

  int valid =
      out->hidden >= 256 && out->hidden <= 16384 && (out->hidden % 64u) == 0 &&
      out->ff >= 64 && out->ff <= 65536 && (out->ff % 64u) == 0 &&
      out->vocab == 262144u && out->layers >= 1 &&
      out->layers <= GEMMA4_MAX_LAYERS && out->heads >= 1 && out->heads <= 64 &&
      parse_layers(c, out) &&
      out->kv_heads >= 1 && (out->heads % out->kv_heads) == 0 &&
      out->global_kv_heads >= 1 && (out->heads % out->global_kv_heads) == 0 &&
      out->head_dim == 256u && out->global_head_dim == 512u &&
      (out->window == 1024u || out->window == 512u) &&
      // Half as many in the small models and some conversions of the 12B.
      (out->max_position == 262144u || out->max_position == 131072u) &&
      num_eq(c, "rms_norm_eps", 1e-6) &&
      num_eq(c, "final_logit_softcapping", 30) &&
      json_is_true(json_object_get(c, "tie_word_embeddings")) &&
      json_is_false(json_object_get(c, "attention_bias")) &&
      text_is(json_object_get(c, "hidden_activation"), "gelu_pytorch_tanh") &&
      text_is(json_object_get(local, "rope_type"), "default") &&
      num_eq(local, "rope_theta", 10000) &&
      text_is(json_object_get(global, "rope_type"), "proportional") &&
      num_eq(global, "rope_theta", 1000000) &&
      num_eq(global, "partial_rotary_factor", 0.25);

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

  if (!valid)
    goto bad;
  if (parse_formats(json_object_get(root, "quantization"), out, error,
                    error_size)) {
    json_decref(root);
    return -1;
  }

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
              "expected Gemma 4%s text settings as in the E2B, E4B, 12B, "
              "26B-A4B and 31B releases",
              is_unified ? " Unified" : "");
}

static int cmp_ref(const void *a, const void *b) {
  return strcmp(((const gemma4_tensor_ref *)a)->name,
                ((const gemma4_tensor_ref *)b)->name);
}

// One pass over the text tensors. used marks the refs a layer has claimed.
typedef struct {
  const gemma4_tensor_ref *refs; // sorted by name
  uint8_t *used;
  uint32_t count;
  int bound;
  char *error;
  size_t error_size;
} binder;

typedef struct {
  uint8_t rank, dtype;
  uint64_t dims[3];
} layout;

static const char *type_name(uint8_t dtype) {
  if (dtype >= QD_TYPE_GGML)
    return qg_type_name(dtype - (uint32_t)QD_TYPE_GGML);
  switch (dtype) {
  case QD_TYPE_BF16: return "BF16";
  case QD_TYPE_U32: return "U32";
  case QD_TYPE_F16: return "F16";
  case QD_TYPE_F32: return "F32";
  case QD_TYPE_U8: return "U8";
  default: return "another type";
  }
}

static uint64_t type_bytes(uint8_t dtype) {
  return dtype == QD_TYPE_BF16 || dtype == QD_TYPE_F16   ? 2u
         : dtype == QD_TYPE_U32 || dtype == QD_TYPE_F32 ? 4u
                                                        : 1u;
}

static const char *layout_text(char text[96], const layout *l) {
  int n = snprintf(text, 96, "%s [", type_name(l->dtype));
  for (uint32_t i = 0; i < l->rank && i < 3 && n < 96; i++)
    n += snprintf(text + n, 96 - (size_t)n, "%s%llu", i ? ", " : "",
                  (unsigned long long)l->dims[i]);
  if (n < 96)
    snprintf(text + n, 96 - (size_t)n, "]");
  return text;
}

// The third dimension of a ref follows from its size.
static layout ref_layout(const gemma4_tensor_ref *r) {
  layout l = {.rank = (uint8_t)r->rank, .dtype = r->dtype,
              .dims = {r->rows, r->cols, 0}};
  uint64_t slice = r->rows * r->cols * type_bytes(r->dtype);
  if (r->rank > 2 && slice)
    l.dims[2] = r->bytes / slice;
  return l;
}

static const gemma4_tensor_ref *find(const binder *b, const char *name) {
  gemma4_tensor_ref key = {.name = name};
  return bsearch(&key, b->refs, b->count, sizeof *b->refs, cmp_ref);
}

// format, when given, is what config.json says of the matrix the tensor
// belongs to.
static int bind(binder *b, const char *module, const char *leaf, layout want,
                const qd_affine *format, uint32_t *out) {
  char name[224], got_text[96], want_text[96], note[96] = "";
  snprintf(name, sizeof name, "%s%s", module, leaf);
  const gemma4_tensor_ref *r = find(b, name);
  if (!r)
    return fail(b->error, b->error_size, "missing Gemma tensor: %s", name);
  layout got = ref_layout(r);
  uint64_t bytes = type_bytes(want.dtype);
  for (uint32_t i = 0; i < want.rank; i++)
    bytes *= want.dims[i];
  if (r->rank != want.rank || r->dtype != want.dtype || r->bytes != bytes ||
      got.dims[0] != want.dims[0] ||
      (want.rank > 1 && got.dims[1] != want.dims[1])) {
    if (format)
      snprintf(note, sizeof note,
               " (config.json: %u-bit codes in groups of %u)", format->bits,
               format->group);
    return fail(b->error, b->error_size, "%s is %s; expected %s%s", name,
                layout_text(got_text, &got), layout_text(want_text, &want),
                note);
  }
  if (b->bound && r->remainder)
    return fail(b->error, b->error_size, "%s is not aligned", name);
  b->used[r - b->refs] = 1;
  if (out)
    *out = r->handle;
  return 0;
}

static int bind_vector(binder *b, const char *prefix, const char *name,
                       uint32_t count, uint32_t *out) {
  char module[160];
  snprintf(module, sizeof module, "%s%s", prefix, name);
  return bind(b, module, "", (layout){1, QD_TYPE_BF16, {count}}, NULL, out);
}

// The same matrix in one of ggml's packed types, whose blocks hold the scales.
static int bind_packed(binder *b, const gemma4_tensor_ref *r, uint32_t experts, uint32_t k,
                       uint32_t n, qd_matrix *m) {
  const uint64_t shape[] = {k, n, experts};
  uint32_t rank = experts ? 3u : 2u;
  uint64_t bytes = 0;
  layout got = ref_layout(r);
  char text[96];
  if (r->rank != rank || r->rows != (experts ? experts : n) || r->cols != (experts ? n : k) ||
      qg_tensor_bytes(r->dtype - (uint32_t)QD_TYPE_GGML, rank, shape, NULL, &bytes) ||
      r->bytes != bytes)
    return fail(b->error, b->error_size, "%s is %s; expected %u outputs of %u inputs", r->name,
                layout_text(text, &got), n, k);
  qd_affine f = qd_affine_packed(r->dtype);
  if (!f.bits)
    return fail(b->error, b->error_size, "%s: Quench has no kernels for %s", r->name,
                type_name(r->dtype));
  if (b->bound && r->remainder)
    return fail(b->error, b->error_size, "%s is not aligned", r->name);
  b->used[r - b->refs] = 1;
  *m = (qd_matrix){r->handle, r->handle, r->handle, f.bits, f.group};
  return 0;
}

// The three tensors of an n x k matrix, or of one per expert.
static int bind_matrix(binder *b, const char *module, uint32_t experts,
                       uint32_t k, uint32_t n, qd_affine f, qd_matrix *m) {
  uint64_t words = qd_affine_words(f, k), groups = qd_affine_groups(f, k);
  char name[224];
  snprintf(name, sizeof name, "%s.weight", module);
  const gemma4_tensor_ref *r = find(b, name);
  if (r && r->dtype >= QD_TYPE_GGML)
    return bind_packed(b, r, experts, k, n, m);
#define LAYOUT(TYPE, COLUMNS)                                                  \
  (experts ? (layout){3, TYPE, {experts, n, COLUMNS}}                          \
           : (layout){2, TYPE, {n, COLUMNS}})
  m->bits = f.bits;
  m->group = f.group;
  return bind(b, module, ".weight", LAYOUT(QD_TYPE_U32, words), &f,
              &m->weight) ||
         bind(b, module, ".scales", LAYOUT(QD_TYPE_BF16, groups), &f,
              &m->scales) ||
         bind(b, module, ".biases", LAYOUT(QD_TYPE_BF16, groups), &f,
              &m->biases);
#undef LAYOUT
}

// Accept tensors that no layer reads: the key and value projections that some
// files keep for layers without a cache.
static void ignore(binder *b, const char *prefix, const char *module) {
  static const char *const leaves[] = {".weight", ".scales", ".biases"};
  for (size_t i = 0; i < sizeof leaves / sizeof *leaves; i++) {
    char name[224];
    snprintf(name, sizeof name, "%s%s%s", prefix, module, leaves[i]);
    const gemma4_tensor_ref *r = find(b, name);
    if (r)
      b->used[r - b->refs] = 1;
  }
}

static int bind_moe(binder *b, const gemma4_config *c, const char *prefix,
                    const qd_affine *formats, gemma4_moe_layer *l) {
  uint32_t H = c->hidden, E = c->num_experts, MF = c->moe_ff;
  char module[160], scales[192];
  const struct {
    int which;
    qd_matrix *m;
    uint32_t k, n;
  } experts[] = {{GEMMA4_EXPERT_GATE, &l->gate, H, MF},
                 {GEMMA4_EXPERT_UP, &l->up, H, MF},
                 {GEMMA4_EXPERT_DOWN, &l->down, MF, H}};
  for (size_t i = 0; i < sizeof experts / sizeof *experts; i++) {
    snprintf(module, sizeof module, "%s%s", prefix,
             matrix_names[experts[i].which]);
    if (bind_matrix(b, module, E, experts[i].k, experts[i].n,
                    formats[experts[i].which], experts[i].m))
      return -1;
  }
  snprintf(module, sizeof module, "%s%s", prefix, matrix_names[GEMMA4_ROUTER]);
  snprintf(scales, sizeof scales, "%s.scales", module);
  if (find(b, scales) && formats[GEMMA4_ROUTER].bits) {
    if (bind_matrix(b, module, 0, H, E, formats[GEMMA4_ROUTER],
                    &l->router_proj))
      return -1;
  } else {
    // As MLX does, take a router without scales as unquantized.
    l->router_proj = (qd_matrix){0};
    if (bind(b, module, ".weight", (layout){2, QD_TYPE_BF16, {E, H}}, NULL,
             &l->router_proj.weight))
      return -1;
  }
  return bind_vector(b, prefix, "router.scale", H, &l->router_scale) ||
         bind_vector(b, prefix, "router.per_expert_scale", E,
                     &l->per_expert_scale) ||
         bind_vector(b, prefix, "pre_feedforward_layernorm_2.weight", H,
                     &l->pre_ff2) ||
         bind_vector(b, prefix, "post_feedforward_layernorm_1.weight", H,
                     &l->post_ff1) ||
         bind_vector(b, prefix, "post_feedforward_layernorm_2.weight", H,
                     &l->post_ff2);
}

static int bind_layer(binder *b, const gemma4_config *c, uint32_t i,
                      gemma4_layer *l) {
  int is_full = c->layer_is_full[i], owner = gemma4_owns_kv(c, i);
  uint32_t H = c->hidden, FF = gemma4_ff(c, i), P = c->layer_inputs,
           d = is_full ? c->global_head_dim : c->head_dim,
           q = c->heads * d,
           kv = d * (is_full ? c->global_kv_heads : c->kv_heads);
  char prefix[96], module[160];
  snprintf(prefix, sizeof prefix, "language_model.model.layers.%u.", i);
  const struct {
    qd_matrix *m;
    uint32_t k, n;
  } dense[] = {
      [GEMMA4_Q] = {&l->q, H, q},       [GEMMA4_K] = {&l->k, H, kv},
      [GEMMA4_V] = {&l->v, H, kv},      [GEMMA4_O] = {&l->o, q, H},
      [GEMMA4_GATE] = {&l->gate, H, FF}, [GEMMA4_UP] = {&l->up, H, FF},
      [GEMMA4_DOWN] = {&l->down, FF, H},
  };
  for (int m = 0; m < GEMMA4_ROUTER; m++) {
    if (m == GEMMA4_V && !gemma4_has_values(c, i))
      continue;
    if ((m == GEMMA4_K || m == GEMMA4_V) && !owner) {
      ignore(b, prefix, matrix_names[m]);
      continue;
    }
    snprintf(module, sizeof module, "%s%s", prefix, matrix_names[m]);
    if (bind_matrix(b, module, 0, dense[m].k, dense[m].n, c->formats[i][m],
                    dense[m].m))
      return -1;
  }
  if (bind_vector(b, prefix, "input_layernorm.weight", H, &l->input) ||
      bind_vector(b, prefix, "post_attention_layernorm.weight", H, &l->post) ||
      bind_vector(b, prefix, "pre_feedforward_layernorm.weight", H,
                  &l->pre_ff) ||
      bind_vector(b, prefix, "post_feedforward_layernorm.weight", H,
                  &l->post_ff) ||
      bind_vector(b, prefix, "self_attn.q_norm.weight", d, &l->qn) ||
      bind_vector(b, prefix, "layer_scalar", 1, &l->scalar))
    return -1;
  if (!owner)
    ignore(b, prefix, "self_attn.k_norm");
  else if (bind_vector(b, prefix, "self_attn.k_norm.weight", d, &l->kn))
    return -1;
  if (P) {
    const struct {
      int which;
      qd_matrix *m;
      uint32_t k, n;
    } inputs[] = {{GEMMA4_INPUT_GATE, &l->input_gate, H, P},
                  {GEMMA4_INPUT_PROJ, &l->input_proj, P, H}};
    for (size_t j = 0; j < sizeof inputs / sizeof *inputs; j++) {
      snprintf(module, sizeof module, "%s%s", prefix, matrix_names[inputs[j].which]);
      if (bind_matrix(b, module, 0, inputs[j].k, inputs[j].n,
                      c->formats[i][inputs[j].which], inputs[j].m))
        return -1;
    }
    if (bind_vector(b, prefix, "post_per_layer_input_norm.weight", H,
                    &l->post_input))
      return -1;
  }
  return c->enable_moe ? bind_moe(b, c, prefix, c->formats[i], &l->moe) : 0;
}

int gemma4_bind_refs(const gemma4_config *c, const gemma4_tensor_ref *in_refs,
                     uint32_t n, int bound, gemma4_roles *out, char *error,
                     size_t error_size) {
  gemma4_tensor_ref *refs = malloc((size_t)(n ? n : 1u) * sizeof *refs);
  uint8_t *used = calloc(n ? n : 1u, 1);
  gemma4_roles *roles = calloc(1, sizeof *roles);
  int rc = -1;
  if (!refs || !used || !roles) {
    fail(error, error_size, "out of memory");
    goto done;
  }
  if (n)
    memcpy(refs, in_refs, (size_t)n * sizeof *refs);
  qsort(refs, n, sizeof *refs, cmp_ref);
  binder b = {refs, used, n, bound, error, error_size};
  rc = bind_matrix(&b, "language_model.model.embed_tokens", 0, c->hidden,
                   c->vocab, c->embed, &roles->table) ||
       bind_vector(&b, "language_model.model.", "norm.weight", c->hidden,
                   &roles->norm);
  if (!rc && c->layer_inputs)
    rc = bind_matrix(&b, "language_model.model.per_layer_model_projection", 0,
                     c->hidden, c->layers * c->layer_inputs, c->input_proj,
                     &roles->input_proj) ||
         bind_vector(&b, "language_model.model.",
                     "per_layer_projection_norm.weight", c->layer_inputs,
                     &roles->input_norm);
  // The table is checked in the index and never bound. In a GGUF file it can have
  // another type than the other matrices (gemma4_table_format).
  qd_matrix unbound;
  if (!rc && c->layer_inputs && !bound)
    rc = bind_matrix(&b, GEMMA4_TABLE_NAME, 0, c->layers * c->layer_inputs,
                     c->vocab, c->input_table, &unbound);
  for (uint32_t i = 0; !rc && i < c->layers; i++)
    rc = bind_layer(&b, c, i, roles->layers + i);
  for (uint32_t i = 0; !rc && i < n; i++)
    if (!used[i])
      rc = fail(error, error_size, "unexpected Gemma text tensor: %s",
                refs[i].name);
  if (!rc && out)
    *out = *roles;
done:
  free(refs);
  free(used);
  free(roles);
  return rc ? -1 : 0;
}

int gemma4_is_table(const char *name) {
  return !strncmp(name, GEMMA4_TABLE_NAME ".", sizeof GEMMA4_TABLE_NAME);
}

int gemma4_loads(const char *name) {
  static const char draft[] = "language_model.mtp.";
  return strncmp(name, draft, sizeof draft - 1) != 0 && !gemma4_is_table(name);
}

int gemma4_table_format(gemma4_config *c, const qd_checkpoint *ck, char *error, size_t error_size) {
  for (uint32_t i = 0; c->layer_inputs && i < qd_checkpoint_count(ck); i++) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (strcmp(t->name, GEMMA4_TABLE_NAME ".weight"))
      continue;
    if (t->dtype == QD_TYPE_BF16)
      return fail(error, error_size,
                  "%s isn't quantized; Quench reads the per-layer inputs from quantized files only",
                  t->name);
    if (t->dtype >= QD_TYPE_GGML)
      c->input_table = qd_affine_packed(t->dtype);
  }
  return 0;
}

int gemma4_validate_checkpoint(const gemma4_config *c, const qd_checkpoint *ck,
                               char *error, size_t error_size) {
  uint32_t total = qd_checkpoint_count(ck), n = 0;
  gemma4_tensor_ref *refs = malloc((size_t)(total ? total : 1u) * sizeof *refs);
  if (!refs)
    return fail(error, error_size, "out of memory");
  for (uint32_t i = 0; i < total; i++) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (t->component == QD_BACKBONE &&
        (gemma4_loads(t->name) || gemma4_is_table(t->name)))
      refs[n++] = (gemma4_tensor_ref){t->name, t->rows, t->columns, t->bytes,
                                      t->rank, 0,       0,          t->dtype};
  }
  int rc = gemma4_bind_refs(c, refs, n, 0, NULL, error, error_size);
  free(refs);
  return rc;
}
