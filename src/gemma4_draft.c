// Gemma 4's draft model: checks and graph. See gemma4_draft.h.
#include "gemma4_draft.h"
#include "gemma4_ops.h"
#include "gemma4_step.h"
#include "gguf_model.h"

#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

enum { LAYERS = GEMMA4_DRAFT_LAYERS, BITS = GEMMA4_DRAFT_BITS, GROUP = GEMMA4_DRAFT_GROUP };

static int fail(char *error, size_t size, const char *format, ...) {
  if (size) {
    va_list args;
    va_start(args, format);
    vsnprintf(error, size, format, args);
    va_end(args);
  }
  return -1;
}

// ---- Config -------------------------------------------------------------------

static uint32_t whole(const json_t *object, const char *key) {
  json_int_t n = json_integer_value(json_object_get(object, key));
  return n > 0 && n <= UINT32_MAX ? (uint32_t)n : 0;
}

static int is(const json_t *object, const char *key, const char *text) {
  const char *s = json_string_value(json_object_get(object, key));
  return s && !strcmp(s, text);
}

static int number(const json_t *object, const char *key, double want) {
  const json_t *v = json_object_get(object, key);
  return json_is_number(v) && json_number_value(v) == want;
}

int gemma4_is_draft(const json_t *config, uint32_t *target) {
  // The 12B's has the names of the Unified model.
  if (!is(config, "model_type", "gemma4_assistant") &&
      !is(config, "model_type", "gemma4_unified_assistant"))
    return 0;
  if (target)
    *target = whole(config, "backbone_hidden_size");
  return 1;
}

static int parse(const json_t *root, const gemma4_config *c, gemma4_draft *d, char *error,
                 size_t size) {
  if (!gemma4_is_draft(root, &d->target))
    return fail(error, size, "the draft is not one of Google's Gemma 4 assistant models");
  if (d->target != c->hidden)
    return fail(error, size,
                "the draft belongs to another Gemma 4: its model is %u wide and this one %u",
                d->target, c->hidden);
  const json_t *t = json_object_get(root, "text_config");
  const json_t *rope = json_object_get(t, "rope_parameters");
  const json_t *full = json_object_get(rope, "full_attention");
  const json_t *types = json_object_get(t, "layer_types");
  // Google's configs leave it out where all layers have the same.
  uint32_t kv = whole(t, "num_key_value_heads"), full_kv = whole(t, "num_global_key_value_heads");
  d->hidden = whole(t, "hidden_size");
  d->ff = whole(t, "intermediate_size");
  d->heads = whole(t, "num_attention_heads");
  d->vocab = whole(t, "vocab_size");
  d->eps = 1e-6f;
  int ok = json_array_size(types) == LAYERS && whole(t, "num_hidden_layers") == LAYERS;
  for (size_t i = 0; ok && i < LAYERS; ++i) {
    const char *type = json_string_value(json_array_get(types, i));
    d->layer[i].full = type && !strcmp(type, "full_attention");
    ok = type && (d->layer[i].full || !strcmp(type, "sliding_attention"));
  }
  // The blocks read the target's caches, so their attention is the target's.
  ok = ok && d->vocab == c->vocab && whole(t, "head_dim") == c->head_dim &&
       whole(t, "global_head_dim") == c->global_head_dim &&
       whole(t, "sliding_window") == c->window && kv == c->kv_heads &&
       (full_kv ? full_kv : kv) == c->global_kv_heads && d->heads && d->heads <= c->heads &&
       d->heads % c->kv_heads == 0 && d->heads % c->global_kv_heads == 0 &&
       number(full, "rope_theta", 1000000) && number(full, "partial_rotary_factor", 0.25) &&
       number(json_object_get(rope, "sliding_attention"), "rope_theta", 10000) &&
       number(t, "rms_norm_eps", 1e-6) && is(t, "hidden_activation", "gelu_pytorch_tanh") &&
       !json_is_true(json_object_get(t, "attention_bias")) &&
       !json_is_true(json_object_get(t, "enable_moe_block")) &&
       !whole(t, "hidden_size_per_layer_input") &&
       !json_is_number(json_object_get(t, "final_logit_softcapping")) &&
       json_is_true(json_object_get(t, "tie_word_embeddings")) && d->hidden >= 64 &&
       d->hidden <= 4096 && d->hidden % 64 == 0 && d->ff && d->ff <= 65536 && d->ff % 64 == 0;
  return ok ? 0
            : fail(error, size, "unexpected settings in the Gemma 4 draft; Quench runs Google's "
                                "drafts for E2B, E4B, 12B, 26B-A4B and 31B");
}

// ---- Tensors --------------------------------------------------------------------

static const char *const k_matrices[] = {".self_attn.q_proj.weight", ".self_attn.o_proj.weight",
                                         ".mlp.gate_proj.weight", ".mlp.up_proj.weight",
                                         ".mlp.down_proj.weight"};
static const char *const k_outer[] = {"model.embed_tokens.weight", "pre_projection.weight",
                                      "post_projection.weight"};

int gemma4_draft_matrices(gemma4_draft *d,
                          int (*f)(void *, qd_matrix *, const char *, uint32_t, uint32_t),
                          void *context) {
  uint32_t H = d->hidden, T = d->target;
  if (f(context, &d->table, k_outer[0], d->vocab, H) || f(context, &d->pre, k_outer[1], H, 2 * T) ||
      f(context, &d->post, k_outer[2], T, H))
    return -1;
  for (uint32_t i = 0; i < LAYERS; ++i) {
    gemma4_draft_layer *l = &d->layer[i];
    uint32_t Q = d->heads * (l->full ? 512u : 256u);
    qd_matrix *const w[] = {&l->q, &l->o, &l->gate, &l->up, &l->down};
    const uint32_t shape[][2] = {{Q, H}, {H, Q}, {d->ff, H}, {d->ff, H}, {H, d->ff}};
    for (size_t j = 0; j < sizeof w / sizeof *w; ++j) {
      char name[96];
      snprintf(name, sizeof name, "model.layers.%u%s", i, k_matrices[j]);
      if (f(context, w[j], name, shape[j][0], shape[j][1]))
        return -1;
    }
  }
  return 0;
}

static int vectors(gemma4_draft *d, int (*f)(void *, uint32_t *, const char *, uint32_t),
                   void *context) {
  if (f(context, &d->norm, "model.norm.weight", d->hidden))
    return -1;
  for (uint32_t i = 0; i < LAYERS; ++i) {
    gemma4_draft_layer *l = &d->layer[i];
    const struct {
      uint32_t *handle;
      const char *name;
      uint32_t n;
    } v[] = {{&l->input, "input_layernorm.weight", d->hidden},
             {&l->q_norm, "self_attn.q_norm.weight", l->full ? 512 : 256},
             {&l->post, "post_attention_layernorm.weight", d->hidden},
             {&l->pre_ff, "pre_feedforward_layernorm.weight", d->hidden},
             {&l->post_ff, "post_feedforward_layernorm.weight", d->hidden},
             {&l->scalar, "layer_scalar", 1}};
    for (size_t j = 0; j < sizeof v / sizeof *v; ++j) {
      char name[96];
      snprintf(name, sizeof name, "model.layers.%u.%s", i, v[j].name);
      if (f(context, v[j].handle, name, v[j].n))
        return -1;
    }
  }
  return 0;
}

// E2B's and E4B's safetensors have a list of likely tokens for each of 2,048
// clusters. The GGUF files lack it, and scoring every token accepted more.
static int clusters(const char *name) { return !strncmp(name, "masked_embedding.", 17); }

static int keep_all(const char *name) { return !clusters(name); }

static int keep_vectors(const char *name) {
  size_t n = strlen(name);
  for (size_t i = 0; i < sizeof k_outer / sizeof *k_outer; ++i)
    if (!strcmp(name, k_outer[i]))
      return 0;
  for (size_t i = 0; i < sizeof k_matrices / sizeof *k_matrices; ++i)
    if (n > strlen(k_matrices[i]) && !strcmp(name + n - strlen(k_matrices[i]), k_matrices[i]))
      return 0;
  return !clusters(name);
}

int (*gemma4_draft_keep(const gemma4_draft *d))(const char *) {
  return d->packed ? keep_all : keep_vectors;
}

typedef struct {
  const qd_checkpoint *ck;
  int packed;
  uint32_t seen;
  uint32_t (*handle)(void *, const char *);
  void *context;
  char *error;
  size_t size;
} pass;

static const qd_tensor *find(const qd_checkpoint *ck, const char *name) {
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i)
    if (!strcmp(qd_checkpoint_tensor(ck, i)->name, name))
      return qd_checkpoint_tensor(ck, i);
  return NULL;
}

static int check(pass *p, const char *name, uint8_t dtype, uint32_t rank, uint64_t rows,
                 uint64_t columns) {
  const qd_tensor *t = find(p->ck, name);
  if (!t)
    return fail(p->error, p->size, "Gemma 4 draft: missing tensor %s", name);
  if (t->dtype != dtype || t->rank != rank || t->rows != rows || t->columns != columns)
    return fail(p->error, p->size, "Gemma 4 draft: unexpected type or shape of %s", name);
  ++p->seen;
  return 0;
}

static void part_name(char out[96], const char *weight, const char *part) {
  snprintf(out, 96, "%.*s%s", (int)(strlen(weight) - strlen("weight")), weight, part);
}

static int check_matrix(void *context, qd_matrix *w, const char *name, uint32_t rows,
                        uint32_t columns) {
  pass *p = context;
  *w = (qd_matrix){.bits = BITS, .group = GROUP};
  if (!p->packed)
    return check(p, name, QD_TYPE_BF16, 2, rows, columns);
  char scales[96], biases[96];
  part_name(scales, name, "scales"), part_name(biases, name, "biases");
  return check(p, name, QD_TYPE_U32, 2, rows, columns * BITS / 32) ||
         check(p, scales, QD_TYPE_BF16, 2, rows, columns / GROUP) ||
         check(p, biases, QD_TYPE_BF16, 2, rows, columns / GROUP);
}

static int check_vector(void *context, uint32_t *handle, const char *name, uint32_t n) {
  (void)handle;
  return check(context, name, QD_TYPE_BF16, 1, n, 0);
}

qd_checkpoint *gemma4_draft_open(const char *directory, const gemma4_config *target,
                                 gemma4_draft *d, char *error, size_t size) {
  *d = (gemma4_draft){0};
  char path[4096];
  json_error_t why;
  int n = snprintf(path, sizeof path, "%s/config.json", directory);
  json_t *root = n < 0 || (size_t)n >= sizeof path
                     ? NULL : qd_load_model_json(path, JSON_REJECT_DUPLICATES, &why);
  int status = root ? parse(root, target, d, error, size)
                    : fail(error, size, "no Gemma 4 draft model in %s", directory);
  json_decref(root);
  if (status)
    return NULL;
  qd_checkpoint *ck = qd_checkpoint_open_draft(directory, error, size);
  if (!ck)
    return NULL;
  d->packed = find(ck, "model.embed_tokens.scales") != NULL;
  pass p = {.ck = ck, .packed = d->packed, .error = error, .size = size};
  status = gemma4_draft_matrices(d, check_matrix, &p) || vectors(d, check_vector, &p);
  uint32_t used = 0;
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i)
    used += !clusters(qd_checkpoint_tensor(ck, i)->name);
  if (!status && p.seen != used)
    status = fail(error, size, "Gemma 4 draft: %u tensors, expected %u", used, p.seen);
  if (!status)
    return ck;
  qd_checkpoint_close(ck);
  return NULL;
}

static int bind(pass *p, uint32_t *handle, const char *name) {
  *handle = p->handle(p->context, name);
  return *handle ? 0 : fail(p->error, p->size, "Gemma 4 draft: cannot bind %s", name);
}

static int bind_vector(void *context, uint32_t *handle, const char *name, uint32_t n) {
  (void)n;
  return bind(context, handle, name);
}

static int bind_matrix(void *context, qd_matrix *w, const char *name, uint32_t rows,
                       uint32_t columns) {
  (void)rows, (void)columns;
  char scales[96], biases[96];
  part_name(scales, name, "scales"), part_name(biases, name, "biases");
  return bind(context, &w->weight, name) || bind(context, &w->scales, scales) ||
         bind(context, &w->biases, biases);
}

int gemma4_draft_bind(gemma4_draft *d, uint32_t (*handle)(void *, const char *), void *context,
                      char *error, size_t size) {
  pass p = {.handle = handle, .context = context, .error = error, .size = size};
  return vectors(d, bind_vector, &p) || (d->packed && gemma4_draft_matrices(d, bind_matrix, &p))
             ? -1 : 0;
}

// ---- Graph ------------------------------------------------------------------------

static uint32_t up(uint32_t n, uint32_t d) { return (n + d - 1u) / d; }

void gemma4_draft_sizes(const gemma4_draft *d, uint32_t steps, size_t bytes[G4D_BUFFERS]) {
  size_t H = d->hidden, T = d->target, Q = (size_t)d->heads * 512u;
  const size_t sizes[G4D_BUFFERS] = {
      [G4D_TOKEN] = 4,
      [G4D_PICKS] = (size_t)steps * 8u,
      [G4D_TAP] = T * 2u,
      [G4D_WIDE] = T * 2u,
      [G4D_PAIR] = T * 4u,
      [G4D_X] = H * 2u,
      [G4D_SCALED] = H * 2u,
      [G4D_SQUARES] = H / QD_STEP_SPAN * 4u,
      [G4D_UPDATE] = H * 2u,
      [G4D_UPDATE_SQUARES] = H / QD_STEP_SPAN * 4u,
      [G4D_Q] = Q * 2u,
      [G4D_QUERY] = Q * 2u,
      [G4D_CONTEXT] = Q * 2u,
      [G4D_ACT] = (size_t)d->ff * 2u,
      [G4D_LOGITS] = (size_t)d->vocab * 2u,
      [G4D_SPANS] = (size_t)up(d->vocab, GEMMA4_DRAFT_SPAN) * 16u,
  };
  memcpy(bytes, sizes, sizeof sizes);
}

#define BIT(n) (1u << (n))
// As declared in src/gemma4_draft.metal.
static const qd_signature signatures[] = {
    {"gemma_draft_spans", 2, BIT(1), 0},
    {"gemma_draft_pick", 3, BIT(1) | BIT(2), 0},
};

int gemma4_draft_register(void) {
  return gemma4_step_register() ||
         qd_register_signatures(signatures, sizeof signatures / sizeof *signatures);
}

const qd_signature *gemma4_draft_signatures(uint32_t *count) {
  *count = sizeof signatures / sizeof *signatures;
  return signatures;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define EMIT(g, k, bufs, params, gx, gy, gz, w)                                                    \
  qd_emit((g), (k), bufs, (uint32_t)(sizeof(bufs) / sizeof(uint32_t)), params,                     \
          (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy), (gz), (w))

// The last layer of a kind that has a cache of its own.
static const gemma4_layer *cache(const gemma4_config *c, const gemma4_roles *r, int full) {
  uint32_t i = c->layers - c->shared;
  while (i > 1 && c->layer_is_full[i - 1u] != full)
    --i;
  return &r->layers[i - 1u];
}

void gemma4_draft_build(qd_graph *g, const gemma4_draft *d, const gemma4_config *c,
                        const gemma4_roles *r, uint32_t tap, uint32_t row, uint32_t parts,
                        uint32_t pos, uint32_t steps) {
  const uint32_t *b = d->buffer, H = d->hidden, T = d->target, heads = d->heads;
  const uint32_t squares = b[G4D_UPDATE_SQUARES], spans = up(d->vocab, GEMMA4_DRAFT_SPAN);
  qd_step s = {.x = b[G4D_X], .scaled = b[G4D_SCALED], .squares = b[G4D_SQUARES], .H = H,
               .rows = 1, .eps = d->eps};
  qd_op_copy(g, tap, b[G4D_TAP], T, row * T, 0);
  EMIT(g, "gemma_norm", B(b[G4D_TAP], r->norm, b[G4D_WIDE]), B(T, 1, 0, 0, 0), 1, 1, 1, 256);
  for (uint32_t i = 0; i < steps; ++i) {
    qd_op_copy(g, b[G4D_WIDE], b[G4D_PAIR], T, 0, T);
    gemma4_embed(g, b[G4D_TOKEN], r->table, b[G4D_PAIR], T, 1);
    EMIT(g, "gemma_embed_scale", B(b[G4D_PAIR], b[G4D_TOKEN]),
         B(T, T, qd_f32_bits(c->embed_scale)), up(T, 256), 1, 1, 256);
    gemma4_step_out(g, b[G4D_PAIR], d->pre, b[G4D_X], squares, 2 * T, H, 1, 0);
    qd_step_norm(g, &s, d->layer[0].input);
    for (uint32_t j = 0; j < LAYERS; ++j) {
      const gemma4_draft_layer *l = &d->layer[j];
      const gemma4_layer *from = cache(c, r, l->full);
      uint32_t kv = l->full ? c->global_kv_heads : c->kv_heads, Q = heads * (l->full ? 512u : 256u);
      qd_step_project(g, &s, l->q, b[G4D_Q], Q);
      gemma4_step_heads(g, b[G4D_Q], 0, 0, l->q_norm, 0, b[G4D_QUERY], 0, 0, heads, kv, l->full,
                        pos, 0, 1, d->eps);
      // A row at pos - 1 sees the keys up to its own, the last ones there are.
      gemma4_step_attention_for(g, b[G4D_QUERY], from->kc, from->vc, parts, b[G4D_CONTEXT], heads,
                                kv, l->full, c->window, pos - 1u, from->slots, 1, d->gpu_cores);
      gemma4_step_out(g, b[G4D_CONTEXT], l->o, b[G4D_UPDATE], squares, Q, H, 1, 0);
      gemma4_step_join(g, &s, b[G4D_UPDATE], squares, l->post, 0, l->pre_ff);
      gemma4_step_geglu(g, &s, l->gate, l->up, b[G4D_ACT], d->ff);
      gemma4_step_out(g, b[G4D_ACT], l->down, b[G4D_UPDATE], squares, d->ff, H, 1, 0);
      gemma4_step_join(g, &s, b[G4D_UPDATE], squares, l->post_ff, l->scalar,
                       j + 1u < LAYERS ? d->layer[j + 1u].input : d->norm);
    }
    qd_step_head(g, &s, d->table, b[G4D_LOGITS], d->vocab, 0);
    if (i + 1u < steps)
      qd_step_project(g, &s, d->post, b[G4D_WIDE], T);
    // The tokens that end an image or a sound, which the target never picks.
    EMIT(g, "gemma_draft_spans", B(b[G4D_LOGITS], b[G4D_SPANS]),
         B(d->vocab, GEMMA4_DRAFT_SPAN, 258882, 258883), spans, 1, 1, 256);
    EMIT(g, "gemma_draft_pick", B(b[G4D_SPANS], b[G4D_TOKEN], b[G4D_PICKS]),
         B(spans, i, d->vocab), 1, 1, 1, 32);
  }
}

// ---- How many tokens to draft -------------------------------------------------------

// A request starts from an acceptance of 0.7, worth three tokens. Older tokens
// count less by a tenth with every step. After a try that doesn't pay, the
// target runs plain steps for a while.
enum { REST = 24, RETRY = 2 };
static const float k_prior = 0.7f, k_weight = 3.0f, k_keep = 0.9f;

// Timed on an M5 Max (docs/experiments.md). A block costs MLX targets, which have
// decode kernels of their own (src/gemma4_step.c), most of a step before its
// first row. For GGUF targets only the rows count. The E2B's numbers for GGUF and
// the E4B's for MLX were estimates, and are the ones their speeds were timed with.
static const struct {
  uint32_t target;
  struct {
    gemma4_draft_costs costs;
    uint8_t faster; // than no drafts: overall by far, and level or better on every prompt
  } step, row;
} k_costs[] = {
    {1536, {{0.090f, 0.065f, 0.95f}, 0}, {{0.090f, 0.18f, 0}, 1}},
    {2560, {{0.090f, 0.065f, 0.95f}, 0}, {{0.036f, 0.18f, 0}, 1}},
    {2816, {{0.140f, 0.180f, 0.37f}, 0}, {{0.100f, 0.18f, 0}, 1}},
    {3840, {{0.067f, 0.063f, 0.91f}, 0}, {{0.056f, 0.27f, 0}, 1}},
    {5376, {{0.067f, 0.063f, 0.91f}, 0}, {{0.029f, 0.38f, 0}, 1}}, // MLX not timed
};
enum { SIZES = sizeof k_costs / sizeof *k_costs };

gemma4_draft_costs gemma4_draft_cost(uint32_t target, int step_kernels) {
  uint32_t i = 0;
  while (i + 1u < SIZES && k_costs[i].target < target)
    ++i;
  return step_kernels ? k_costs[i].step.costs : k_costs[i].row.costs;
}

int gemma4_draft_by_default(uint32_t target, int gguf) {
  for (uint32_t i = 0; i < SIZES; ++i)
    if (k_costs[i].target == target)
      return gguf ? k_costs[i].row.faster : k_costs[i].step.faster;
  return 0;
}

void gemma4_draft_begin(gemma4_draft_pace *p) {
  *p = (gemma4_draft_pace){.hits = k_prior * k_weight, .tries = k_weight};
}

uint32_t gemma4_draft_count(gemma4_draft_pace *p, gemma4_draft_costs c, uint32_t max) {
  if (p->rest) {
    // Come back for a short try.
    if (--p->rest || !max)
      return 0;
    return max < RETRY ? max : RETRY;
  }
  float rate = p->hits / p->tries, reach = 1, expected = 1, best = 1;
  uint32_t count = 0;
  for (uint32_t n = 1; n <= max; ++n) {
    reach *= rate;
    expected += reach;
    float speed = expected / (1 + c.fixed + (float)n * (c.draft + c.row));
    if (speed > best)
      best = speed, count = n;
  }
  if (!count && max)
    p->rest = REST;
  return count;
}

uint32_t gemma4_draft_check(gemma4_draft_costs c, const float *confidence, uint32_t drafted) {
  // The drafting is paid for. Without checks this is a plain step.
  float spent = (float)drafted * c.draft, reach = 1, expected = 1, best = 1 / (1 + spent);
  uint32_t count = 0;
  for (uint32_t n = 1; n <= drafted; ++n) {
    reach *= confidence[n - 1u];
    expected += reach;
    float speed = expected / (1 + c.fixed + spent + (float)n * c.row);
    if (speed > best)
      best = speed, count = n;
  }
  return count;
}

void gemma4_draft_observe(gemma4_draft_pace *p, uint32_t checked, uint32_t accepted) {
  p->hits = p->hits * k_keep + (float)accepted;
  p->tries = p->tries * k_keep + (float)(accepted + (accepted < checked || !checked));
}
