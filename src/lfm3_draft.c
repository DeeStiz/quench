// LFM3's DFlash2 draft: checks and graph. See lfm3_draft.h.
#include "lfm3_draft.h"
#include "muse_glimmer_graph.h"

#include <jansson.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, name, bufs, params, gx, gy, gz, width)                                             \
  q35_emit(g, name, bufs, sizeof(bufs) / sizeof(uint32_t), params,                                 \
           sizeof(params) / sizeof(uint32_t), gx, gy, gz, width)

enum { D = LFM3_HEAD_DIM, CONV_GROUP = 16, TOPK_BLOCKS = 64 };

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

// ---- Config and tensors -----------------------------------------------------

static json_t *load(const char *directory) {
  char path[4096];
  int n = snprintf(path, sizeof path, "%s/config.json", directory);
  return n < 0 || (size_t)n >= sizeof path ? NULL : json_load_file(path, JSON_REJECT_DUPLICATES,
                                                                   NULL);
}

static int is_type(const json_t *root) {
  const char *type = json_string_value(json_object_get(root, "model_type"));
  return type && !strcmp(type, "lfm3_dflash2_draft");
}

int lfm3_draft_detect(const char *directory) {
  json_t *root = load(directory);
  int yes = is_type(root);
  json_decref(root);
  return yes;
}

static int parse(const json_t *root, const lfm3_config *t, lfm3_draft *d, char *error,
                 size_t size) {
  if (!is_type(root))
    return fail(error, size, "the draft is not an LFM3 DFlash2 model (lfm3_dflash2_draft)");
  const struct {
    const char *name;
    json_int_t value;
  } fixed[] = {
      {"num_hidden_layers", LFM3_DRAFT_LAYERS}, {"head_dim", D},
      {"block_size", LFM3_DRAFT_BLOCK},         {"conv_kernel_size", 2},
      {"conv_group_size", CONV_GROUP},          {"selector_rank", LFM3_DRAFT_RANK},
      {"selector_top_k", LFM3_DRAFT_TOPK},      {"hidden_size", t->hidden},
      {"vocab_size", t->vocab},
  };
  for (size_t i = 0; i < sizeof fixed / sizeof *fixed; ++i)
    if (json_integer_value(json_object_get(root, fixed[i].name)) != fixed[i].value)
      return fail(error, size, "LFM3 draft config.json: %s must be %lld for this model",
                  fixed[i].name, (long long)fixed[i].value);
  json_int_t inter = json_integer_value(json_object_get(root, "intermediate_size"));
  json_int_t heads = json_integer_value(json_object_get(root, "num_attention_heads"));
  json_int_t kv = json_integer_value(json_object_get(root, "num_key_value_heads"));
  double eps = json_number_value(json_object_get(root, "norm_eps"));
  double theta = json_number_value(json_object_get(root, "rope_theta"));
  if (inter <= 0 || inter > 65536 || inter % 256 || heads <= 0 || heads > 64 || kv <= 0 ||
      heads % kv || kv * D % 256 || !(eps > 0) || !(theta > 1) ||
      !json_is_false(json_object_get(root, "rope_is_neox_style")))
    return fail(error, size, "LFM3 draft config.json: unsupported dimensions, norm or RoPE");
  const json_t *taps = json_object_get(root, "target_layer_ids");
  if (json_array_size(taps) != LFM3_DRAFT_TAPS)
    return fail(error, size, "LFM3 draft config.json: target_layer_ids must list %d layers",
                LFM3_DRAFT_TAPS);
  for (uint32_t i = 0; i < LFM3_DRAFT_TAPS; ++i) {
    json_int_t layer = json_integer_value(json_array_get(taps, i));
    // The last layer's output is not computed for every prefilled row.
    if (layer < (i ? (json_int_t)d->tap[i - 1u] + 1 : 0) || layer + 1 >= (json_int_t)t->layers)
      return fail(error, size, "LFM3 draft config.json: target_layer_ids[%u] is %lld", i,
                  (long long)layer);
    d->tap[i] = (uint32_t)layer;
  }
  d->hidden = t->hidden, d->vocab = t->vocab;
  d->inter = (uint32_t)inter, d->heads = (uint32_t)heads, d->kv_heads = (uint32_t)kv;
  d->eps = (float)eps, d->theta = (float)theta;
  // The config does not name the mask token: it is the tokenizer's <|pad|>.
  d->mask = 124893;
  return d->mask < d->vocab ? 0 : fail(error, size, "the LFM3 draft's mask token is missing");
}

// One list of tensors serves the check and the binder.
typedef int (*visitor)(void *context, uint32_t *handle, const char *name, uint32_t rank, uint64_t n,
                       uint64_t k, uint64_t bytes);

static int visit(lfm3_draft *d, visitor f, void *c) {
  uint64_t H = d->hidden;
  uint64_t groups = 4u * (H / CONV_GROUP);
#define V1(field, name, n) f(c, &d->field, name, 1, n, 0, (uint64_t)(n) * 2u)
#define M2(field, name, n, k) f(c, &d->field, name, 2, n, k, (uint64_t)(n) * (k) * 2u)
  if (M2(fc, "fc.weight", H, H * LFM3_DRAFT_TAPS) || V1(hidden_norm, "hidden_norm.weight", H) ||
      V1(norm, "norm.weight", H) ||
      M2(hidden_projection, "candidate_selector.hidden_projection.weight", LFM3_DRAFT_RANK, H) ||
      M2(predecessor, "candidate_selector.predecessor_codebook", d->vocab, LFM3_DRAFT_RANK) ||
      M2(successor, "candidate_selector.successor_codebook", d->vocab, LFM3_DRAFT_RANK))
    return -1;
  for (uint32_t i = 0; i < LFM3_DRAFT_LAYERS; ++i) {
    char name[128];
#define NAME(s) (snprintf(name, sizeof name, "layers.%u." s, i), name)
    if (V1(layer[i].in_norm, NAME("input_layernorm.weight"), H) ||
        V1(layer[i].mid_norm, NAME("post_attention_layernorm.weight"), H) ||
        V1(layer[i].q_norm, NAME("self_attn.q_layernorm.weight"), D) ||
        V1(layer[i].k_norm, NAME("self_attn.k_layernorm.weight"), D) ||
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

static const struct {
  const char *name;
  size_t field;
} k_packed[] = {
    {"self_attn.q_proj.weight", offsetof(lfm3_draft_layer, q)},
    {"self_attn.k_proj.weight", offsetof(lfm3_draft_layer, k)},
    {"self_attn.v_proj.weight", offsetof(lfm3_draft_layer, v)},
    {"self_attn.out_proj.weight", offsetof(lfm3_draft_layer, o)},
    {"mlp.w1.weight", offsetof(lfm3_draft_layer, gate)},
    {"mlp.w3.weight", offsetof(lfm3_draft_layer, up)},
    {"mlp.w2.weight", offsetof(lfm3_draft_layer, down)},
};

int lfm3_draft_packed(lfm3_draft *d, lfm3_draft_visitor f, void *context) {
  uint32_t H = d->hidden, F = d->inter, Q = d->heads * D, KV = d->kv_heads * D;
  const uint32_t shape[][2] = {{Q, H}, {KV, H}, {KV, H}, {H, Q}, {F, H}, {F, H}, {H, F}};
  for (uint32_t i = 0; i < LFM3_DRAFT_LAYERS; ++i)
    for (size_t j = 0; j < sizeof k_packed / sizeof *k_packed; ++j) {
      char name[128];
      snprintf(name, sizeof name, "layers.%u.%s", i, k_packed[j].name);
      q35_matrix *w = (q35_matrix *)((char *)&d->layer[i] + k_packed[j].field);
      if (f(context, w, name, shape[j][0], shape[j][1]))
        return -1;
    }
  return 0;
}

int lfm3_draft_stored(const char *name) {
  size_t n = strlen(name);
  for (size_t j = 0; j < sizeof k_packed / sizeof *k_packed; ++j) {
    size_t m = strlen(k_packed[j].name);
    if (n >= m && !strcmp(name + n - m, k_packed[j].name))
      return 0;
  }
  return 1;
}

typedef struct {
  const qd_checkpoint *ck;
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
      return fail(p->error, p->size, "LFM3 draft: unexpected type, shape or alignment of %s", name);
    ++p->seen;
    return 0;
  }
  return fail(p->error, p->size, "LFM3 draft: missing tensor %s", name);
}

static int check_packed(void *context, q35_matrix *w, const char *name, uint32_t rows,
                        uint32_t columns) {
  *w = (q35_matrix){.bits = LFM3_DRAFT_BITS, .group = LFM3_DRAFT_GROUP};
  return check(context, NULL, name, 2, rows, columns, (uint64_t)rows * columns * 2u);
}

static int bind(void *context, uint32_t *handle, const char *name, uint32_t rank, uint64_t n,
                uint64_t k, uint64_t bytes) {
  pass *p = context;
  (void)rank, (void)n, (void)k, (void)bytes;
  *handle = p->handle(p->context, name);
  return *handle ? 0 : fail(p->error, p->size, "LFM3 draft: cannot bind %s", name);
}

qd_checkpoint *lfm3_draft_open(const char *directory, const lfm3_config *target, lfm3_draft *d,
                               char *error, size_t size) {
  *d = (lfm3_draft){0};
  json_t *root = load(directory);
  int st = root ? parse(root, target, d, error, size)
                : fail(error, size, "cannot read %s/config.json", directory);
  json_decref(root);
  qd_checkpoint *ck = st ? NULL : qd_checkpoint_open_draft(directory, error, size);
  if (!ck)
    return NULL;
  pass p = {.ck = ck, .error = error, .size = size};
  st = visit(d, check, &p) || lfm3_draft_packed(d, check_packed, &p);
  if (!st && p.seen != qd_checkpoint_count(ck))
    st = fail(error, size, "LFM3 draft: %u tensors, expected %u", qd_checkpoint_count(ck), p.seen);
  if (st) {
    qd_checkpoint_close(ck);
    return NULL;
  }
  return ck;
}

int lfm3_draft_bind(lfm3_draft *d, uint32_t (*handle)(void *, const char *), void *context,
                    char *error, size_t size) {
  pass p = {.handle = handle, .context = context, .error = error, .size = size};
  return visit(d, bind, &p);
}

uint64_t lfm3_draft_kv_bytes(const lfm3_draft *d, uint32_t capacity) {
  return ((uint64_t)capacity + LFM3_DRAFT_BLOCK) * d->kv_heads * D * 2u;
}

// ---- Graph ------------------------------------------------------------------

static const char *const k_kernels[] = {
    "mg15_draft_tap",           "mg15_draft_conv",     "mg15_draft_parts",
    "dflash_bf16_linear_large", "vocab_topk_pass1_16", "vocab_topk_pass2_16",
};

const char *const *lfm3_draft_kernels(uint32_t *count) {
  *count = sizeof k_kernels / sizeof *k_kernels;
  return k_kernels;
}

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

static uint32_t take(lfm3_graph *f, uint64_t bytes) {
  return qd_scratch_alloc(&f->scratch, bytes, f->error, sizeof f->error);
}

static void linear(q35_graph *g, uint32_t x, uint32_t w, uint32_t y, uint32_t K, uint32_t N,
                   uint32_t M) {
  if (M >= 8u && N % 64u == 0)
    EMIT(g, "dflash_bf16_linear_large", B(x, w, y), B(K, N, M), N / 64u, up(M, 64u), 1, 128);
  else
    q35_op_linear(g, x, w, y, K, N, M);
}

static void project(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y, uint32_t K, uint32_t N,
                    uint32_t M) {
  q35_matrix_project(g, x, w, y, K, N, M, 0, N, 0);
}

static void norm(q35_graph *g, const lfm3_draft *d, uint32_t x, uint32_t w, uint32_t y,
                 uint32_t rows) {
  q35_op_rmsnorm(g, x, w, y, d->hidden, d->eps, 0, rows, 1, d->hidden, 0, d->hidden, 0);
}

static void head_norm(q35_graph *g, const lfm3_draft *d, uint32_t x, uint32_t w, uint32_t y,
                      uint32_t heads, uint32_t pos, uint32_t rows) {
  EMIT(g, "mg15_norm_rope", B(x, w, y), B(D, heads, q35_f32_bits(d->eps), 0, 0, 0, pos), heads,
       rows, 1, 128);
  q35_op_rope_pairs(g, y, heads, D, heads * D, D, pos, d->theta, rows);
}

static void store(q35_graph *g, const lfm3_graph *f, const lfm3_draft_layer *l, uint32_t k,
                  uint32_t v, uint32_t start, uint32_t rows) {
  uint32_t KV = f->draft->kv_heads * D;
  EMIT(g, "mg15_kv_append", B(k, v, l->kc, l->vc),
       B(KV, rows, start, f->capacity + LFM3_DRAFT_BLOCK), up(rows * KV, 256u), 1, 1, 256);
}

void lfm3_draft_append(lfm3_graph *f, q35_graph *g, uint32_t taps, uint32_t start, uint32_t rows) {
  const lfm3_draft *d = f->draft;
  uint32_t H = d->hidden, KV = d->kv_heads * D;
  uint64_t m = rows;
  uint32_t mixed = take(f, m * H * 2u), hidden = take(f, m * H * 2u);
  uint32_t k = take(f, m * KV * 2u), kr = take(f, m * KV * 2u), v = take(f, m * KV * 2u);
  if (f->error[0])
    return;
  linear(g, taps, d->fc, mixed, H * LFM3_DRAFT_TAPS, H, rows);
  norm(g, d, mixed, d->hidden_norm, hidden, rows);
  for (uint32_t i = 0; i < LFM3_DRAFT_LAYERS; ++i) {
    const lfm3_draft_layer *l = &d->layer[i];
    project(g, hidden, l->k, k, H, KV, rows);
    project(g, hidden, l->v, v, H, KV, rows);
    head_norm(g, d, k, l->k_norm, kr, d->kv_heads, start, rows);
    store(g, f, l, kr, v, start, rows);
  }
}

// The dynamic two-tap convolution on the input (side 0, which also predicts
// both sides' corrections from the normed input) or the output of a sublayer.
static void conv(q35_graph *g, const lfm3_draft *d, lfm3_draft_conv c, uint32_t x, uint32_t delta,
                 uint32_t y, uint32_t side) {
  uint32_t H = d->hidden, M = LFM3_DRAFT_BLOCK;
  if (!side)
    linear(g, x, c.projection, delta, H, 4u * (H / CONV_GROUP), M);
  EMIT(g, "mg15_draft_conv", B(x, delta, c.base, y), B(H, side), H / 256u, M, 1, 256);
}

int lfm3_draft_graph(lfm3_graph *f, uint32_t start, uint32_t slots, qd_op *ops, uint32_t max_ops,
                     uint32_t *count) {
  const lfm3_draft *d = f->draft;
  *count = 0;
  f->error[0] = 0;
  if (!d || !slots || slots > LFM3_DRAFT_SLOTS || start >= f->capacity)
    return fail(f->error, sizeof f->error, "cannot draft %u LFM3 tokens at position %u", slots,
                start);
  q35_graph g = {.ops = ops, .max = max_ops, .error = f->error, .error_size = sizeof f->error};
  uint32_t H = d->hidden, F = d->inter, V = d->vocab, M = LFM3_DRAFT_BLOCK;
  uint32_t Q = d->heads * D, KV = d->kv_heads * D;
  qd_scratch_reset(&f->scratch);
  uint32_t x = take(f, M * H * 2u), n = take(f, M * H * 2u), c = take(f, M * H * 2u);
  uint32_t r = take(f, M * H * 2u), delta = take(f, M * 4u * (H / CONV_GROUP) * 2u);
  uint32_t q = take(f, M * Q * 2u), qr = take(f, M * Q * 2u);
  uint32_t k = take(f, M * KV * 2u), kr = take(f, M * KV * 2u), v = take(f, M * KV * 2u);
  uint32_t gate = take(f, M * F * 2u);
  uint32_t scores = take(f, (uint64_t)slots * V * 2u);
  uint32_t vals = take(f, slots * TOPK_BLOCKS * LFM3_DRAFT_TOPK * 4u);
  uint32_t ids = take(f, slots * TOPK_BLOCKS * LFM3_DRAFT_TOPK * 4u);
  uint32_t bad = take(f, slots * TOPK_BLOCKS * 4u), meta = take(f, slots * 16u);
  // The first row sees the whole context and the block, in 32-key tiles.
  uint32_t parts = 1; // powers of two, as in lfm3_graph.c
  while (parts < 16u && parts * 32u < start + M)
    parts *= 2u;
  uint32_t partial = take(f, (uint64_t)M * d->heads * parts * (D + 2u) * 4u);
  if (f->error[0])
    return -1;
  q35_matrix_embed(&g, d->ids, f->embed, x, H, M);
  norm(&g, d, x, d->layer[0].in_norm, n, M);
  for (uint32_t i = 0; i < LFM3_DRAFT_LAYERS; ++i) {
    const lfm3_draft_layer *l = &d->layer[i];
    conv(&g, d, l->attn, n, delta, c, 0);
    project(&g, c, l->q, q, H, Q, M);
    project(&g, c, l->k, k, H, KV, M);
    project(&g, c, l->v, v, H, KV, M);
    head_norm(&g, d, q, l->q_norm, qr, d->heads, start, M);
    head_norm(&g, d, k, l->k_norm, kr, d->kv_heads, start, M);
    store(&g, f, l, kr, v, start, M);
    // A window past every position makes the sliding kernel attend to all.
    EMIT(&g, "mg15_draft_parts", B(qr, l->kc, l->vc, partial),
         B(start, M, f->capacity + LFM3_DRAFT_BLOCK, d->heads, d->kv_heads, 1u << 30, parts),
         d->heads, 1, parts, 32);
    EMIT(&g, "mg15_attn_merge", B(partial, q), B(parts, d->heads), d->heads, M, 1, D);
    project(&g, q, l->o, r, Q, H, M);
    conv(&g, d, l->attn, r, delta, c, 1);
    q35_op_add_rmsnorm(&g, x, c, 0, l->mid_norm, r, n, f->dummy, H, d->eps, 0, M);
    uint32_t t = x;
    x = r, r = t;
    conv(&g, d, l->mlp, n, delta, c, 0);
    g.failed |= q35_glu_staged(&g, c, l->gate, l->up, gate, H, F, M) != 0;
    project(&g, gate, l->down, r, F, H, M);
    conv(&g, d, l->mlp, r, delta, c, 1);
    q35_op_add_rmsnorm(&g, x, c, 0, i + 1u < LFM3_DRAFT_LAYERS ? d->layer[i + 1u].in_norm : d->norm,
                       r, n, f->dummy, H, d->eps, 0, M);
    t = x;
    x = r, r = t;
  }
  // Row 0 is the anchor; the masks after it are the proposals.
  q35_op_copy(&g, n, c, slots * H, H, 0);
  q35_matrix_project(&g, c, f->embed, scores, H, V, slots, 0, V, 0);
  linear(&g, c, d->hidden_projection, d->proj, H, LFM3_DRAFT_RANK, slots);
  EMIT(&g, "vocab_topk_pass1_16", B(scores, f->dummy, vals, ids, bad), B(V, TOPK_BLOCKS, 0, 0),
       TOPK_BLOCKS, slots, 1, 256);
  EMIT(&g, "vocab_topk_pass2_16", B(vals, ids, bad, d->top_logits, d->top_ids, meta),
       B(TOPK_BLOCKS, 0), 1, slots, 1, 256);
  if (g.failed || f->error[0])
    return f->error[0] ? -1 : fail(f->error, sizeof f->error, "cannot build the LFM3 draft graph");
  *count = g.count;
  return 0;
}
