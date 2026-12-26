// Block DFlash2 drafts: checks and graph. See block_draft.h.
#include "block_draft.h"
#include "exl3.h"

#include <jansson.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, name, bufs, params, gx, gy, gz, width)                                             \
  qd_emit(g, name, bufs, sizeof(bufs) / sizeof(uint32_t), params,                                 \
          sizeof(params) / sizeof(uint32_t), gx, gy, gz, width)

enum { D = BLOCK_DRAFT_HEAD_DIM, LAYERS = BLOCK_DRAFT_LAYERS, TAPS = BLOCK_DRAFT_TAPS,
       RANK = BLOCK_DRAFT_RANK, CONV_GROUP = 16, TOPK_BLOCKS = 64 };

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

// ---- Formats ----------------------------------------------------------------

enum { NORMS = 2, PACKED = 7 };

static const struct {
  const char *name, *kind; // of the target, and what the draft calls itself
  uint32_t block;
  const char *eps;
  const char *norm[NORMS];    // q, k
  const char *packed[PACKED]; // as k_packed
} k_formats[] = {
    [BLOCK_DRAFT_LFM3] = {"LFM3", "lfm3_dflash2_draft", 16, "norm_eps",
                          {"self_attn.q_layernorm.weight", "self_attn.k_layernorm.weight"},
                          {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                           "self_attn.v_proj.weight", "self_attn.out_proj.weight", "mlp.w1.weight",
                           "mlp.w3.weight", "mlp.w2.weight"}},
    [BLOCK_DRAFT_QWEN3] = {"Qwen3.5", "DFlash2DraftModel, not causal", 8, "rms_norm_eps",
                           {"self_attn.q_norm.weight", "self_attn.k_norm.weight"},
                           {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                            "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                            "mlp.gate_proj.weight", "mlp.up_proj.weight",
                            "mlp.down_proj.weight"}},
};

static const size_t k_packed[PACKED] = {
    offsetof(block_draft_layer, q),    offsetof(block_draft_layer, k),
    offsetof(block_draft_layer, v),    offsetof(block_draft_layer, o),
    offsetof(block_draft_layer, gate), offsetof(block_draft_layer, up),
    offsetof(block_draft_layer, down),
};

// ---- Config and tensors -----------------------------------------------------

static json_t *load(const char *directory) {
  char path[4096];
  int n = snprintf(path, sizeof path, "%s/config.json", directory);
  return n < 0 || (size_t)n >= sizeof path ? NULL : json_load_file(path, JSON_REJECT_DUPLICATES,
                                                                   NULL);
}

static int is_text(const json_t *value, const char *text) {
  const char *s = json_string_value(value);
  return s && !strcmp(s, text);
}

static int is_format(const json_t *root, block_draft_format format) {
  const json_t *type = json_object_get(root, "model_type");
  if (format == BLOCK_DRAFT_LFM3)
    return is_text(type, "lfm3_dflash2_draft");
  return is_text(type, "qwen3") && json_is_false(json_object_get(root, "is_causal")) &&
         is_text(json_array_get(json_object_get(root, "architectures"), 0), "DFlash2DraftModel");
}

// The settings only one format has: RoPE, the window and the mask token.
static int parse_format(const json_t *root, const json_t *own, block_draft *d) {
  if (d->format == BLOCK_DRAFT_LFM3) {
    d->theta = (float)json_number_value(json_object_get(root, "rope_theta"));
    // The config does not name the mask token: it is the tokenizer's <|pad|>.
    d->mask = 124893;
    return json_is_false(json_object_get(root, "rope_is_neox_style"));
  }
  const json_t *rope = json_object_get(root, "rope_parameters");
  const json_t *mask = json_object_get(own, "mask_token_id");
  json_int_t window = json_integer_value(json_object_get(root, "sliding_window"));
  d->theta = (float)json_number_value(json_object_get(rope, "rope_theta"));
  const json_t *kinds = json_object_get(root, "layer_types");
  for (size_t i = 0; i < LAYERS; ++i)
    if (!is_text(json_array_get(kinds, i), "sliding_attention"))
      return 0;
  if (!is_text(json_object_get(rope, "rope_type"), "default") ||
      !json_is_true(json_object_get(root, "use_sliding_window")) || window < 32 ||
      window > 65536 || !json_is_integer(mask) || json_integer_value(mask) < 0 ||
      json_integer_value(mask) >= (json_int_t)d->vocab ||
      !json_is_false(json_object_get(root, "attention_bias")) ||
      !is_text(json_object_get(root, "hidden_act"), "silu"))
    return 0;
  d->window = (uint32_t)window;
  d->mask = (uint32_t)json_integer_value(mask);
  return 1;
}

static int parse(const json_t *root, const block_draft_target *t, block_draft *d, char *error,
                 size_t size) {
  const char *name = k_formats[t->format].name;
  if (!is_format(root, t->format))
    return fail(error, size, "the draft is not a DFlash2 model for %s (%s)", name,
                k_formats[t->format].kind);
  // The Qwen3 format keeps the settings of the method in an object of its own.
  const json_t *own =
      t->format == BLOCK_DRAFT_LFM3 ? root : json_object_get(root, "dflash_config");
  const struct {
    const json_t *in;
    const char *name;
    json_int_t value;
  } fixed[] = {
      {root, "num_hidden_layers", LAYERS},
      {root, "head_dim", D},
      {own, "block_size", k_formats[t->format].block},
      {own, "conv_kernel_size", 2},
      {own, "conv_group_size", CONV_GROUP},
      {own, "selector_rank", RANK},
      {own, "selector_top_k", BLOCK_DRAFT_TOPK},
      {root, "hidden_size", t->hidden},
      {root, "vocab_size", t->vocab},
  };
  for (size_t i = 0; i < sizeof fixed / sizeof *fixed; ++i)
    if (json_integer_value(json_object_get(fixed[i].in, fixed[i].name)) != fixed[i].value)
      return fail(error, size, "%s draft config.json: %s must be %lld for this model", name,
                  fixed[i].name, (long long)fixed[i].value);
  json_int_t inter = json_integer_value(json_object_get(root, "intermediate_size"));
  json_int_t heads = json_integer_value(json_object_get(root, "num_attention_heads"));
  json_int_t kv = json_integer_value(json_object_get(root, "num_key_value_heads"));
  double eps = json_number_value(json_object_get(root, k_formats[t->format].eps));
  d->format = t->format, d->block = k_formats[t->format].block;
  d->hidden = t->hidden, d->vocab = t->vocab;
  if (inter <= 0 || inter > 65536 || inter % 256 || heads <= 0 || heads > 64 || kv <= 0 ||
      heads % kv || kv * D % 256 || !(eps > 0) || !parse_format(root, own, d) || !(d->theta > 1))
    return fail(error, size, "%s draft config.json: unsupported dimensions, norm or RoPE", name);
  const json_t *taps = json_object_get(own, "target_layer_ids");
  if (json_array_size(taps) != TAPS)
    return fail(error, size, "%s draft config.json: target_layer_ids must list %d layers", name,
                TAPS);
  for (uint32_t i = 0; i < TAPS; ++i) {
    json_int_t layer = json_integer_value(json_array_get(taps, i));
    // The last layer's output is not computed for every prefilled row.
    if (layer < (i ? (json_int_t)d->tap[i - 1u] + 1 : 0) || layer + 1 >= (json_int_t)t->layers)
      return fail(error, size, "%s draft config.json: target_layer_ids[%u] is %lld", name, i,
                  (long long)layer);
    d->tap[i] = (uint32_t)layer;
  }
  d->inter = (uint32_t)inter, d->heads = (uint32_t)heads, d->kv_heads = (uint32_t)kv;
  d->eps = (float)eps;
  return d->mask < d->vocab ? 0
                            : fail(error, size, "the %s draft's mask token is missing", name);
}

// One list of tensors serves the check and the binder.
typedef int (*visitor)(void *context, uint32_t *handle, const char *name, uint32_t rank, uint64_t n,
                       uint64_t k, uint64_t bytes);

static int visit(block_draft *d, visitor f, void *c) {
  uint64_t H = d->hidden;
  uint64_t groups = 4u * (H / CONV_GROUP);
#define V1(field, name, n) f(c, &d->field, name, 1, n, 0, (uint64_t)(n) * 2u)
#define M2(field, name, n, k) f(c, &d->field, name, 2, n, k, (uint64_t)(n) * (k) * 2u)
  if (M2(fc, "fc.weight", H, H * TAPS) || V1(hidden_norm, "hidden_norm.weight", H) ||
      V1(norm, "norm.weight", H) ||
      M2(hidden_projection, "candidate_selector.hidden_projection.weight", RANK, H) ||
      M2(predecessor, "candidate_selector.predecessor_codebook", d->vocab, RANK) ||
      M2(successor, "candidate_selector.successor_codebook", d->vocab, RANK))
    return -1;
  for (uint32_t i = 0; i < LAYERS; ++i) {
    char name[128];
#define NAME(s) (snprintf(name, sizeof name, "layers.%u.%s", i, s), name)
    if (V1(layer[i].in_norm, NAME("input_layernorm.weight"), H) ||
        V1(layer[i].mid_norm, NAME("post_attention_layernorm.weight"), H) ||
        V1(layer[i].q_norm, NAME(k_formats[d->format].norm[0]), D) ||
        V1(layer[i].k_norm, NAME(k_formats[d->format].norm[1]), D) ||
        M2(layer[i].attn.projection, NAME("attention_conv.kernel_projection.weight"), groups, H) ||
        M2(layer[i].mlp.projection, NAME("mlp_conv.kernel_projection.weight"), groups, H) ||
        f(c, &d->layer[i].attn.base, NAME("attention_conv.base_kernel"), 3, 2, 2, 8u * H) ||
        f(c, &d->layer[i].mlp.base, NAME("mlp_conv.base_kernel"), 3, 2, 2, 8u * H))
      return -1;
#undef NAME
  }
#undef V1
#undef M2
  return 0;
}

int block_draft_packed(block_draft *d, block_draft_visitor f, void *context) {
  uint32_t H = d->hidden, F = d->inter, Q = d->heads * D, KV = d->kv_heads * D;
  const uint32_t shape[PACKED][2] = {{Q, H}, {KV, H}, {KV, H}, {H, Q}, {F, H}, {F, H}, {H, F}};
  for (uint32_t i = 0; i < LAYERS; ++i)
    for (size_t j = 0; j < PACKED; ++j) {
      char name[128];
      snprintf(name, sizeof name, "layers.%u.%s", i, k_formats[d->format].packed[j]);
      qd_matrix *w = (qd_matrix *)((char *)&d->layer[i] + k_packed[j]);
      if (f(context, w, name, shape[j][0], shape[j][1]))
        return -1;
    }
  return 0;
}

int block_draft_stored(const char *name) {
  size_t n = strlen(name);
  for (size_t f = 0; f < sizeof k_formats / sizeof *k_formats; ++f)
    for (size_t j = 0; j < PACKED; ++j) {
      size_t m = strlen(k_formats[f].packed[j]);
      if (n >= m && !strcmp(name + n - m, k_formats[f].packed[j]))
        return 0;
    }
  return 1;
}

typedef struct {
  const qd_checkpoint *ck;
  const char *name;
  uint32_t seen;
  uint32_t (*handle)(void *, const char *);
  void *context;
  char *error;
  size_t size;
} pass;

static int check(void *context, uint32_t *handle, const char *name, uint32_t rank, uint64_t n,
                 uint64_t k, uint64_t bytes) {
  pass *p = context;
  (void)handle;
  for (uint32_t i = 0; i < qd_checkpoint_count(p->ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(p->ck, i);
    if (strcmp(t->name, name))
      continue;
    // The index keeps two dimensions; the byte count covers the third.
    if (t->dtype != QD_TYPE_BF16 || t->rank != rank || t->rows != n || (k && t->columns != k) ||
        t->bytes != bytes || t->offset % 8u)
      return fail(p->error, p->size, "%s draft: unexpected type, shape or alignment of %s", p->name,
                  name);
    ++p->seen;
    return 0;
  }
  return fail(p->error, p->size, "%s draft: missing tensor %s", p->name, name);
}

static int check_packed(void *context, qd_matrix *w, const char *name, uint32_t rows,
                        uint32_t columns) {
  *w = (qd_matrix){.bits = BLOCK_DRAFT_BITS, .group = BLOCK_DRAFT_GROUP};
  return check(context, NULL, name, 2, rows, columns, (uint64_t)rows * columns * 2u);
}

static int bind(void *context, uint32_t *handle, const char *name, uint32_t rank, uint64_t n,
                uint64_t k, uint64_t bytes) {
  pass *p = context;
  (void)rank, (void)n, (void)k, (void)bytes;
  *handle = p->handle(p->context, name);
  return *handle ? 0 : fail(p->error, p->size, "%s draft: cannot bind %s", p->name, name);
}

qd_checkpoint *block_draft_open(const char *directory, const block_draft_target *target,
                                block_draft *d, char *error, size_t size) {
  *d = (block_draft){0};
  json_t *root = load(directory);
  int st = root ? parse(root, target, d, error, size)
                : fail(error, size, "cannot read %s/config.json", directory);
  json_decref(root);
  qd_checkpoint *ck = st ? NULL : qd_checkpoint_open_draft(directory, error, size);
  if (!ck)
    return NULL;
  pass p = {.ck = ck, .name = k_formats[d->format].name, .error = error, .size = size};
  st = visit(d, check, &p) || block_draft_packed(d, check_packed, &p);
  if (!st && p.seen != qd_checkpoint_count(ck))
    st = fail(error, size, "%s draft: %u tensors, expected %u", p.name, qd_checkpoint_count(ck),
              p.seen);
  if (st) {
    qd_checkpoint_close(ck);
    return NULL;
  }
  return ck;
}

int block_draft_bind(block_draft *d, uint32_t (*handle)(void *, const char *), void *context,
                     char *error, size_t size) {
  pass p = {.name = k_formats[d->format].name, .handle = handle, .context = context,
            .error = error, .size = size};
  return visit(d, bind, &p);
}

void block_draft_size(block_draft *d, uint32_t capacity, uint32_t chunk) {
  uint32_t context = d->window > chunk ? d->window : chunk;
  d->capacity = capacity;
  // The block needs its rows past the context it reads. The K and V of one
  // append must not overlap in the ring.
  d->slots = (d->window && context < capacity ? context : capacity) + d->block;
}

uint64_t block_draft_kv_bytes(const block_draft *d) {
  return (uint64_t)d->slots * d->kv_heads * D * 2u;
}

void block_draft_io_bytes(const block_draft *d, uint32_t bytes[4]) {
  uint32_t slots = d->block - 1u;
  bytes[0] = d->block * 4u;
  bytes[1] = slots * RANK * 2u;
  bytes[2] = bytes[3] = slots * BLOCK_DRAFT_TOPK * 4u;
}

// ---- Graph ------------------------------------------------------------------

static const char *const k_kernels[] = {
    "mg15_draft_tap",  "mg15_draft_conv", "mg15_draft_parts",         "mg15_norm_rope",
    "mg15_kv_append",  "mg15_attn_merge", "dflash_bf16_linear_large", "vocab_topk_pass1_16",
    "vocab_topk_pass2_16",
};

const char *const *block_draft_kernels(uint32_t *count) {
  *count = sizeof k_kernels / sizeof *k_kernels;
  return k_kernels;
}

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

static uint32_t take(qd_graph *g, qd_scratch_pool *s, uint64_t bytes) {
  uint32_t h = qd_scratch_alloc(s, bytes, g->error, g->error_size);
  g->failed |= !h;
  return h;
}

static void linear(qd_graph *g, uint32_t x, uint32_t w, uint32_t y, uint32_t K, uint32_t N,
                   uint32_t M) {
  if (M >= 8u && N % 64u == 0)
    EMIT(g, "dflash_bf16_linear_large", B(x, w, y), B(K, N, M), N / 64u, up(M, 64u), 1, 128);
  else
    qd_op_linear(g, x, w, y, K, N, M);
}

static void project(qd_graph *g, uint32_t x, qd_matrix w, uint32_t y, uint32_t K, uint32_t N,
                    uint32_t M) {
  qd_matrix_project(g, x, w, y, K, N, M, 0, N, 0);
}

static void norm(qd_graph *g, const block_draft *d, uint32_t x, uint32_t w, uint32_t y,
                 uint32_t rows) {
  qd_op_rmsnorm(g, x, w, y, d->hidden, d->eps, 0, rows, 1, d->hidden, 0, d->hidden, 0);
}

static void head_norm(qd_graph *g, const block_draft *d, uint32_t x, uint32_t w, uint32_t y,
                      uint32_t heads, uint32_t pos, uint32_t rows) {
  int pairs = d->format == BLOCK_DRAFT_LFM3; // else the two halves of a head
  EMIT(g, "mg15_norm_rope", B(x, w, y),
       B(D, heads, qd_f32_bits(d->eps), pairs ? 0 : 4u, 0, pairs ? 0 : qd_f32_bits(d->theta),
         pos),
       heads, rows, 1, 128);
  if (pairs)
    qd_op_rope_pairs(g, y, heads, D, heads * D, D, pos, d->theta, rows);
}

static void store(qd_graph *g, const block_draft *d, const block_draft_layer *l, uint32_t k,
                  uint32_t v, uint32_t start, uint32_t rows) {
  uint32_t KV = d->kv_heads * D;
  EMIT(g, "mg15_kv_append", B(k, v, l->kc, l->vc), B(KV, rows, start, d->slots),
       up(rows * KV, 256u), 1, 1, 256);
}

uint32_t block_draft_taps(const block_draft *d, qd_graph *g, qd_scratch_pool *s, uint32_t rows) {
  return take(g, s, (uint64_t)rows * TAPS * d->hidden * 2u);
}

void block_draft_tap(const block_draft *d, qd_graph *g, uint32_t layer, uint32_t x, uint32_t taps,
                     uint32_t rows) {
  for (uint32_t i = 0; i < TAPS; ++i)
    if (d->tap[i] == layer)
      EMIT(g, "mg15_draft_tap", B(x, taps), B(d->hidden, TAPS, i), up(d->hidden, 256u), rows, 1,
           256);
}

void block_draft_append(const block_draft *d, qd_graph *g, qd_scratch_pool *s, uint32_t taps,
                        uint32_t start, uint32_t rows) {
  uint32_t H = d->hidden, KV = d->kv_heads * D;
  uint64_t m = rows;
  uint32_t mixed = take(g, s, m * H * 2u), hidden = take(g, s, m * H * 2u);
  uint32_t k = take(g, s, m * KV * 2u), kr = take(g, s, m * KV * 2u), v = take(g, s, m * KV * 2u);
  if (g->failed)
    return;
  linear(g, taps, d->fc, mixed, H * TAPS, H, rows);
  norm(g, d, mixed, d->hidden_norm, hidden, rows);
  for (uint32_t i = 0; i < LAYERS; ++i) {
    const block_draft_layer *l = &d->layer[i];
    project(g, hidden, l->k, k, H, KV, rows);
    project(g, hidden, l->v, v, H, KV, rows);
    head_norm(g, d, k, l->k_norm, kr, d->kv_heads, start, rows);
    store(g, d, l, kr, v, start, rows);
  }
}

// The dynamic two-tap convolution on the input (side 0, which also predicts
// both sides' corrections from the normed input) or the output of a sublayer.
static void conv(qd_graph *g, const block_draft *d, block_draft_conv c, uint32_t x, uint32_t delta,
                 uint32_t y, uint32_t side) {
  uint32_t H = d->hidden, M = d->block;
  if (!side)
    linear(g, x, c.projection, delta, H, 4u * (H / CONV_GROUP), M);
  EMIT(g, "mg15_draft_conv", B(x, delta, c.base, y), B(H, side), H / 256u, M, 1, 256);
}

int block_draft_graph(const block_draft *d, qd_scratch_pool *s, uint32_t start, qd_op *ops,
                      uint32_t max_ops, uint32_t *count, char *error, size_t size) {
  *count = 0;
  if (size)
    error[0] = 0;
  if (start >= d->capacity)
    return fail(error, size, "cannot draft at position %u", start);
  qd_graph graph = {.ops = ops, .max = max_ops, .error = error, .error_size = size}, *g = &graph;
  uint32_t H = d->hidden, F = d->inter, V = d->vocab, M = d->block, slots = M - 1u;
  uint32_t Q = d->heads * D, KV = d->kv_heads * D;
  qd_scratch_reset(s);
  uint32_t x = take(g, s, M * H * 2u), n = take(g, s, M * H * 2u), c = take(g, s, M * H * 2u);
  uint32_t r = take(g, s, M * H * 2u), delta = take(g, s, M * 4u * (H / CONV_GROUP) * 2u);
  uint32_t q = take(g, s, M * Q * 2u), qr = take(g, s, M * Q * 2u);
  uint32_t k = take(g, s, M * KV * 2u), kr = take(g, s, M * KV * 2u), v = take(g, s, M * KV * 2u);
  uint32_t gate = take(g, s, M * F * 2u);
  uint32_t scores = take(g, s, (uint64_t)slots * V * 2u);
  uint32_t vals = take(g, s, slots * TOPK_BLOCKS * BLOCK_DRAFT_TOPK * 4u);
  uint32_t ids = take(g, s, slots * TOPK_BLOCKS * BLOCK_DRAFT_TOPK * 4u);
  uint32_t bad = take(g, s, slots * TOPK_BLOCKS * 4u), meta = take(g, s, slots * 16u);
  // The first row sees the context in its window and the block, in 32-key
  // tiles. A window past every position makes the sliding kernel attend to all.
  uint32_t window = d->window ? d->window : 1u << 30;
  uint32_t keys = (start < window ? start : window) + M;
  uint32_t parts = 1; // powers of two, as in lfm3_graph.c
  while (parts < 16u && parts * 32u < keys)
    parts *= 2u;
  uint32_t partial = take(g, s, (uint64_t)M * d->heads * parts * (D + 2u) * 4u);
  if (g->failed)
    return -1;
  if (d->exl3)
    qd_exl3_embed(g, d->embed, d->ids, x, H, M);
  else
    qd_matrix_embed(g, d->ids, d->embed, x, H, M);
  norm(g, d, x, d->layer[0].in_norm, n, M);
  for (uint32_t i = 0; i < LAYERS; ++i) {
    const block_draft_layer *l = &d->layer[i];
    conv(g, d, l->attn, n, delta, c, 0);
    project(g, c, l->q, q, H, Q, M);
    project(g, c, l->k, k, H, KV, M);
    project(g, c, l->v, v, H, KV, M);
    head_norm(g, d, q, l->q_norm, qr, d->heads, start, M);
    head_norm(g, d, k, l->k_norm, kr, d->kv_heads, start, M);
    store(g, d, l, kr, v, start, M);
    EMIT(g, "mg15_draft_parts", B(qr, l->kc, l->vc, partial),
         B(start, M, d->slots, d->heads, d->kv_heads, window, parts), d->heads, 1, parts, 32);
    EMIT(g, "mg15_attn_merge", B(partial, q), B(parts, d->heads), d->heads, M, 1, D);
    project(g, q, l->o, r, Q, H, M);
    conv(g, d, l->attn, r, delta, c, 1);
    qd_op_add_rmsnorm(g, x, c, 0, l->mid_norm, r, n, d->dummy, H, d->eps, 0, M);
    uint32_t t = x;
    x = r, r = t;
    conv(g, d, l->mlp, n, delta, c, 0);
    g->failed |= qd_glu_tile(g, c, l->gate, l->up, gate, H, F, M) != 0;
    project(g, gate, l->down, r, F, H, M);
    conv(g, d, l->mlp, r, delta, c, 1);
    qd_op_add_rmsnorm(g, x, c, 0, i + 1u < LAYERS ? d->layer[i + 1u].in_norm : d->norm, r, n,
                      d->dummy, H, d->eps, 0, M);
    t = x;
    x = r, r = t;
  }
  // Row 0 is the anchor; the masks after it are the proposals.
  qd_op_copy(g, n, c, slots * H, H, 0);
  if (d->exl3) {
    uint32_t input = take(g, s, (uint64_t)slots * H * sizeof(float));
    uint32_t product = take(g, s, (uint64_t)slots * ((V + 127u) / 128u * 128u) * sizeof(float));
    if (g->failed)
      return -1;
    qd_exl3_project(g, d->head, c, scores, H, V, slots, input, product);
  } else {
    qd_matrix_project(g, c, d->head, scores, H, V, slots, 0, V, 0);
  }
  linear(g, c, d->hidden_projection, d->proj, H, RANK, slots);
  EMIT(g, "vocab_topk_pass1_16", B(scores, d->dummy, vals, ids, bad), B(V, TOPK_BLOCKS, 0, 0),
       TOPK_BLOCKS, slots, 1, 256);
  EMIT(g, "vocab_topk_pass2_16", B(vals, ids, bad, d->top_logits, d->top_ids, meta),
       B(TOPK_BLOCKS, 0), 1, slots, 1, 256);
  if (g->failed)
    return size && error[0] ? -1 : fail(error, size, "cannot build the draft graph");
  *count = g->count;
  return 0;
}
