// Gemma 4 Unified 12B adapter for MLX affine Q4. The fixed layout
// is checked before opening Metal. This model has no PLE, MoE or draft head.
#include "adapter.h"
#include "checkpoint.h"
#include "logit_sampler.h"
#include "qwen35_ops.h"
#include "vision.h"
#include <jansson.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int stage_open(const char *);
void stage_close(void);
int stage_buffer(size_t);
void *stage_data(unsigned);
int stage_op_with_read_mask(const char *, const uint32_t *, uint32_t,
                            const uint32_t *, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t);
double stage_run_mask(uint32_t, uint32_t, const uint8_t *);
double stage_gpu_seconds(void);
void stage_truncate_ops(uint32_t);
uint32_t stage_op_count(void);
int stage_compile_pipelines(const char *const *, uint32_t);
double stage_warm_residency(void);

enum {
  H = 3840,
  FF = 15360,
  V = 262144,
  L = 48,
  HEADS = 16,
  WINDOW = 1024,
  MAX_OPS = 1280,
  PARTS = 256,
  GLOBAL_RECORD = 512 + 2
};
static const qd_signature signatures[] = {
    {"gemma_embed_scale", 2, 1, 0}, {"gemma_residual", 3, 1, 0},
    {"gemma_geglu", 2, 1, 0},       {"gemma_softcap", 1, 1, 0},
    {"gemma_norm", 3, 4, 0},        {"gemma_append", 4, 12, 0},
    {"gemma_global_prefill", 5, 8, 0}, {"gemma_local_prefill", 5, 8, 0},
    {"gemma_global_parts", 4, 8, 0}, {"gemma_global_merge", 2, 2, 0},
    {"gemma_attention", 5, 8, 0},   {"gemma_pick", 2, 2, 0}};

typedef struct {
  q35_matrix q, k, v, o, gate, up, down;
  uint32_t input, post, pre_ff, post_ff, qn, kn, scalar, kc, vc, slots;
} layer;

typedef struct {
  qd_weights *weights;
  qs_sampler *sampler;
  q35_matrix table;
  layer layers[L];
  uint32_t norm, cap, chunk, ends;
  uint32_t gram, limit, row, valid, written, saved_count, saved_token;
  uint32_t *history;
  uint16_t *saved;
  uint32_t ids, x, hidden, q, k, v, qr, kr, vr, context, update, gate, up, last,
      logits, pairs, token, partial;
  uint64_t scratch;
  int opened, failed;
  double bind_s, prewarm_s, gpu_s, *times;
  qd_op ops[MAX_OPS];
  uint8_t plan[MAX_OPS];
  char error[512];
} gemma;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
static int fail(gemma *e, const char *fmt, ...) {
  va_list args;
  va_start(args, fmt);
  vsnprintf(e->error, sizeof e->error, fmt, args);
  va_end(args);
  return -1;
}

static int full(uint32_t i) { return i % 6 == 5; }
static int text_is(json_t *v, const char *s) {
  return json_is_string(v) && !strcmp(json_string_value(v), s);
}
static int config(gemma *e, const char *directory) {
  char path[4096];
  snprintf(path, sizeof path, "%s/config.json", directory);
  json_t *root = json_load_file(path, JSON_REJECT_DUPLICATES, NULL);
  json_t *q = json_object_get(root, "quantization"),
         *c = json_object_get(root, "text_config");
  json_t *rope = json_object_get(c, "rope_parameters");
  json_t *local = json_object_get(rope, "sliding_attention"),
         *global = json_object_get(rope, "full_attention");
  json_t *types = json_object_get(c, "layer_types");
#define EQ(obj, key, v)                                                        \
  (json_is_number(json_object_get(obj, key)) &&                                \
   json_number_value(json_object_get(obj, key)) == (v))
  int valid =
      text_is(json_object_get(root, "model_type"), "gemma4_unified") &&
      text_is(json_object_get(c, "model_type"), "gemma4_unified_text") &&
      json_object_size(q) == 3 && EQ(q, "bits", 4) && EQ(q, "group_size", 64) &&
      text_is(json_object_get(q, "mode"), "affine") &&
      EQ(c, "hidden_size", H) && EQ(c, "intermediate_size", FF) &&
      EQ(c, "vocab_size", V) && EQ(c, "num_attention_heads", HEADS) &&
      EQ(c, "num_hidden_layers", L) && EQ(c, "num_key_value_heads", 8) &&
      EQ(c, "num_global_key_value_heads", 1) && EQ(c, "head_dim", 256) &&
      EQ(c, "global_head_dim", 512) && EQ(c, "sliding_window", WINDOW) &&
      EQ(c, "num_kv_shared_layers", 0) &&
      EQ(c, "hidden_size_per_layer_input", 0) && EQ(c, "rms_norm_eps", 1e-6) &&
      EQ(c, "final_logit_softcapping", 30) &&
      EQ(c, "max_position_embeddings", 262144) &&
      json_is_true(json_object_get(c, "tie_word_embeddings")) &&
      json_is_true(json_object_get(c, "attention_k_eq_v")) &&
      json_is_false(json_object_get(c, "enable_moe_block")) &&
      json_is_false(json_object_get(c, "attention_bias")) &&
      json_is_false(json_object_get(c, "use_double_wide_mlp")) &&
      text_is(json_object_get(c, "hidden_activation"), "gelu_pytorch_tanh") &&
      text_is(json_object_get(local, "rope_type"), "default") &&
      EQ(local, "rope_theta", 10000) &&
      text_is(json_object_get(global, "rope_type"), "proportional") &&
      EQ(global, "rope_theta", 1000000) &&
      EQ(global, "partial_rotary_factor", 0.25) && json_array_size(types) == L;
#undef EQ
  for (uint32_t i = 0; valid && i < L; i++)
    valid = text_is(json_array_get(types, i),
                    full(i) ? "full_attention" : "sliding_attention");
  json_decref(root);
  return valid ? 0
               : fail(e, "expected Gemma 4 Unified 12B with MLX affine 4-bit, "
                         "group 64");
}

// Walk the same contract over unbound headers and the final device bindings.
// Never use a byte-aligned mapped slice with a typed affine reader.
static int tensor(gemma *e, const qd_checkpoint *ck, const char *prefix,
                  const char *role, const char *suffix, uint32_t rows,
                  uint32_t cols, uint8_t type, uint32_t *out) {
  char name[192];
  snprintf(name, sizeof name, "%s%s%s", prefix, role, suffix);
  uint32_t n = ck ? qd_checkpoint_count(ck) : qd_weights_count(e->weights);
  for (uint32_t i = 0; i < n; ++i) {
    const qd_tensor *raw = ck ? qd_checkpoint_tensor(ck, i) : NULL;
    const qd_bound_tensor *b = ck ? NULL : qd_weights_tensor(e->weights, i);
    if (strcmp(raw ? raw->name : b->name, name))
      continue;
    if ((raw ? raw->rank : b->rank) != (cols ? 2u : 1u) ||
        (raw ? raw->rows : b->rows) != rows ||
        (raw ? raw->columns : b->columns) != cols ||
        (raw ? raw->dtype : b->dtype) != type || (b && b->remainder))
      return fail(e, "incorrect Gemma tensor layout: %s", name);
    if (b)
      *out = b->handle;
    return 0;
  }
  return fail(e, "missing Gemma tensor: %s", name);
}
static int matrix(gemma *e, const qd_checkpoint *ck, const char *prefix,
                  const char *role, uint32_t k, uint32_t n, q35_matrix *m) {
  m->bits = 4;
  m->group = 64;
  return tensor(e, ck, prefix, role, ".weight", n, k / 8, QD_TYPE_U32,
                &m->weight) ||
         tensor(e, ck, prefix, role, ".scales", n, k / 64, QD_TYPE_BF16,
                &m->scales) ||
         tensor(e, ck, prefix, role, ".biases", n, k / 64, QD_TYPE_BF16,
                &m->biases);
}
static int roles(gemma *e, const qd_checkpoint *ck) {
  // 40 sliding layers with 28 tensors each, eight global layers without
  // v_proj, plus three embedding tensors and the output norm.
  if (!ck && qd_weights_count(e->weights) != 40 * 28 + 8 * 25 + 4)
    return fail(e, "unexpected Gemma text tensor count");
  const char *base = "language_model.model.";
  if (matrix(e, ck, base, "embed_tokens", H, V, &e->table) ||
      tensor(e, ck, base, "norm.weight", "", H, 0, QD_TYPE_BF16, &e->norm))
    return -1;
  for (uint32_t i = 0; i < L; ++i) {
    layer *l = e->layers + i;
    char p[96];
    snprintf(p, sizeof p, "%slayers.%u.", base, i);
    uint32_t d = full(i) ? 512 : 256, kv = full(i) ? 512 : 2048;
#define MAT(field, name, k, n) matrix(e, ck, p, name, k, n, &l->field)
#define VEC(field, name, n)                                                    \
  tensor(e, ck, p, name, "", n, 0, QD_TYPE_BF16, &l->field)
    if (MAT(q, "self_attn.q_proj", H, HEADS * d) ||
        MAT(k, "self_attn.k_proj", H, kv) ||
        (!full(i) && MAT(v, "self_attn.v_proj", H, kv)) ||
        MAT(o, "self_attn.o_proj", HEADS * d, H) ||
        MAT(gate, "mlp.gate_proj", H, FF) || MAT(up, "mlp.up_proj", H, FF) ||
        MAT(down, "mlp.down_proj", FF, H) ||
        VEC(input, "input_layernorm.weight", H) ||
        VEC(post, "post_attention_layernorm.weight", H) ||
        VEC(pre_ff, "pre_feedforward_layernorm.weight", H) ||
        VEC(post_ff, "post_feedforward_layernorm.weight", H) ||
        VEC(qn, "self_attn.q_norm.weight", d) ||
        VEC(kn, "self_attn.k_norm.weight", d) || VEC(scalar, "layer_scalar", 1))
      return -1;
#undef VEC
#undef MAT
  }
  return 0;
}

static int state(gemma *e, uint64_t limit) {
  e->times = calloc(e->cap, sizeof(double));
  e->history = calloc(e->cap, sizeof(uint32_t));
  e->saved = calloc(V, sizeof(uint16_t));
  if (!e->times || !e->history || !e->saved)
    return fail(e, "cannot allocate chunk timings");
  for (uint32_t i = 0; i < L; i++) {
    layer *l = e->layers + i;
    uint32_t ring = WINDOW + e->chunk - 1;
    l->slots = full(i) || e->cap < ring ? e->cap : ring;
    size_t bytes = (size_t)l->slots * (full(i) ? 512 : 2048) * 2;
    int k = stage_buffer(bytes), v = stage_buffer(bytes);
    if (k < 0 || v < 0)
      return fail(e, "Gemma KV allocation failed at layer %u", i);
    l->kc = k;
    l->vc = v;
  }
  // The packed projection writes complete 16-row fragments, including
  // the tail. Only real rows reach normalization, attention and the cache.
  uint32_t m = (e->chunk + 15u) & ~15u;
  struct {
    uint32_t *handle;
    size_t bytes;
  } scratch[] = {{&e->ids, m * 4},
                 {&e->ends, m * 4},
                 {&e->x, m * H * 2},
                 {&e->hidden, m * H * 2},
                 {&e->update, m * H * 2},
                 {&e->q, m * 8192 * 2},
                 {&e->qr, m * 8192 * 2},
                 {&e->context, m * 8192 * 2},
                 {&e->k, m * 2048 * 2},
                 {&e->v, m * 2048 * 2},
                 {&e->kr, m * 2048 * 2},
                 {&e->vr, m * 2048 * 2},
                 {&e->gate, m * FF * 2},
                 {&e->up, m * FF * 2},
                 {&e->last, H * 2},
                 {&e->partial, e->cap > 2048 ? PARTS * HEADS * GLOBAL_RECORD * 4 : 4},
                 {&e->logits, V * 2 * (e->limit + 1)},
                 {&e->pairs, V / Q35_ARGMAX_SPAN * 8},
                 {&e->token, 4 * (e->limit + 1)}};
  for (size_t i = 0; i < sizeof scratch / sizeof *scratch; i++) {
    e->scratch += scratch[i].bytes;
    if (e->scratch > limit)
      return fail(e, "Gemma scratch limit exceeded");
    int h = stage_buffer(scratch[i].bytes);
    if (h < 0)
      return fail(e, "Gemma scratch allocation failed");
    *scratch[i].handle = h;
  }
  return 0;
}

// Fixed scratch handles across all layers. The planner fences each write
// after outstanding reads as well as reads after a producer.
#define B(...) ((uint32_t[]){__VA_ARGS__})
#define EMIT(kernel, b, p, x, y)                                               \
  q35_emit(&g, kernel, b, sizeof(b) / 4, p, sizeof(p) / 4, x, y, 1, 256)
#define NORM(in, w, out, d, h, rot, bare)                                      \
  EMIT("gemma_norm", B(in, w, out), B(d, h, rot, bare, pos), h, m)

// Every Gemma block projection is group-64 Q4 with K and N divisible by
// 64. Keep the original reduction for decoding and short verification.
static void project(q35_graph *g, uint32_t x, q35_matrix w, uint32_t y,
                    uint32_t k, uint32_t n, uint32_t m) {
  if (m < 16) {
    q35_matrix_linear(g, x, w, y, k, n, m);
    return;
  }
  uint32_t rows = (m + 15u) & ~15u;
  q35_emit(g, "affine_staged_q4",
           B(x, w.weight, w.scales, w.biases, y, x, x), 7,
           B(k, n, rows, 64, 0, 1), 6, n / 64, (rows + 63) / 64, 1, 128);
}

static int forward(gemma *e, const uint32_t *ids, uint32_t pos, uint32_t m,
                   uint32_t head, const qv_prompt *vision) {
  if (pos + m > e->written)
    e->written = pos + m;
  uint32_t *local = stage_data(e->ids), *ends = stage_data(e->ends);
  memcpy(local, ids, m * sizeof *ids);
  memset(ends, 0, 4 * m);
  if (vision) {
    qv_overlay(vision, pos, m, local, stage_data(e->x), 1);
    for (uint32_t i = 0; i < vision->count; i++) {
      const qv_image *im = vision->images + i;
      if (im->start < pos || im->start >= pos + m ||
          ids[im->start - pos] == GEM_AUDIO)
        continue;
      uint32_t end = im->start + im->width * im->height;
      for (uint32_t j = im->start; j < end; j++)
        ends[j - pos] = end;
    }
  }
  q35_graph g = {.ops = e->ops,
                 .max = MAX_OPS,
                 .error = e->error,
                 .error_size = sizeof e->error};
  q35_matrix_embed(&g, e->ids, e->table, e->x, H, m);
  EMIT("gemma_embed_scale", B(e->x, e->ids), B(m * H), m * H / 256, 1);
  for (uint32_t i = 0; i < L; ++i) {
    layer *l = e->layers + i;
    uint32_t d = full(i) ? 512 : 256, heads = full(i) ? 1 : 8, kv = d * heads;
    NORM(e->x, l->input, e->hidden, H, 1, 0, 0);
    project(&g, e->hidden, l->q, e->q, H, HEADS * d, m);
    project(&g, e->hidden, l->k, e->k, H, kv, m);
    if (!full(i))
      project(&g, e->hidden, l->v, e->v, H, kv, m);
    NORM(e->q, l->qn, e->qr, d, HEADS, 1, 0);
    NORM(e->k, l->kn, e->kr, d, heads, 1, 0);
    // Global K and V share the projection, before K normalization and RoPE.
    NORM(full(i) ? e->k : e->v, l->kn, e->vr, d, heads, 0, 1);
    EMIT("gemma_append", B(e->kr, e->vr, l->kc, l->vc), B(kv, m, pos, l->slots),
         m * kv / 256, 1);
    if (full(i) && m < 16 && pos >= 2048) {
      // Divide the fixed scratch budget among the incoming verification
      // rows. Each partition sees at least one key, even for the first row.
      uint32_t parts = PARTS / m;
      if (parts > (pos + 127) / 128)
        parts = (pos + 127) / 128;
      q35_emit(&g, "gemma_global_parts", B(e->qr, l->kc, l->vc, e->partial),
               4, B(pos, parts), 2, HEADS, parts, m, 32);
      EMIT("gemma_global_merge", B(e->partial, e->context), B(parts), HEADS, m);
    } else if (m < 16) {
      EMIT("gemma_attention", B(e->qr, l->kc, l->vc, e->context, e->ends),
           B(d, heads, pos, l->slots), HEADS, m);
    } else {
      q35_emit(&g, full(i) ? "gemma_global_prefill" : "gemma_local_prefill",
               B(e->qr, l->kc, l->vc, e->context, e->ends), 5,
               B(pos, m, l->slots), 3, HEADS, (m + 15) / 16, 1, d / 4);
    }
    project(&g, e->context, l->o, e->update, HEADS * d, H, m);
    NORM(e->update, l->post, e->hidden, H, 1, 0, 0);
    EMIT("gemma_residual", B(e->x, e->hidden, l->scalar), B(m * H, 0),
         m * H / 256, 1);
    NORM(e->x, l->pre_ff, e->hidden, H, 1, 0, 0);
    project(&g, e->hidden, l->gate, e->gate, H, FF, m);
    project(&g, e->hidden, l->up, e->up, H, FF, m);
    EMIT("gemma_geglu", B(e->gate, e->up), B(m * FF), m * FF / 256, 1);
    project(&g, e->gate, l->down, e->update, FF, H, m);
    NORM(e->update, l->post_ff, e->hidden, H, 1, 0, 0);
    EMIT("gemma_residual", B(e->x, e->hidden, l->scalar), B(m * H, 1),
         m * H / 256, 1);
  }
  if (head > 1) {
    NORM(e->x, e->norm, e->hidden, H, 1, 0, 0);
    q35_matrix_linear(&g, e->hidden, e->table, e->logits, H, V, m);
    EMIT("gemma_softcap", B(e->logits), B(m * V), m * V / 256, 1);
    EMIT("gemma_pick", B(e->logits, e->token), B(V), m, 1);
  } else if (head) {
    q35_op_copy(&g, e->x, e->last, H, (m - 1) * H, 0);
    EMIT("gemma_norm", B(e->last, e->norm, e->hidden), B(H, 1, 0, 0, pos), 1,
         1);
    q35_matrix_linear(&g, e->hidden, e->table, e->logits, H, V, 1);
    EMIT("gemma_softcap", B(e->logits), B(V), V / 256, 1);
    q35_op_argmax(&g, e->logits, 0, e->pairs, e->token, e->ids, V, 1, 258882,
                  258883);
  }
  if (g.failed || qd_plan_ops(e->ops, g.count, e->plan))
    return fail(e, "cannot plan Gemma graph");
  uint32_t base = stage_op_count();
  for (uint32_t i = 0; i < g.count; i++) {
    qd_op *op = g.ops + i;
    const qd_signature *s = qd_lookup(op->kernel);
    if (!s || s->count != op->count ||
        stage_op_with_read_mask(op->kernel, op->buffers, op->count, op->params,
                                op->groups[0], op->groups[1], op->groups[2],
                                op->width,
                                ((1u << op->count) - 1u) & ~s->writes) < 0) {
      stage_truncate_ops(base);
      return fail(e, "cannot encode %s", op->kernel);
    }
  }
  double elapsed = stage_run_mask(base, base + g.count, e->plan);
  stage_truncate_ops(base);
  if (elapsed < 0)
    return fail(e, "Gemma Metal submission failed");
  e->gpu_s += stage_gpu_seconds();
  return 0;
}
#undef NORM
#undef EMIT
#undef B

// Only a committed prefix can be reused. A speculative write past a
// rejection still advances the oldest resident key in each sliding ring.
static uint32_t prefix(gemma *e, const qd_engine_request *q,
                       qd_engine_result *r) {
  if (!q->reuse || q->vision || !e->valid)
    return 0;
  uint32_t shared = 0;
  while (shared < q->count && shared < e->valid &&
         e->history[shared] == q->ids[shared])
    ++shared;
  r->shared = shared;
  int exact = shared == q->count && e->saved_count == q->count;
  uint32_t n = shared - (shared == q->count && !exact);
  uint32_t earliest = n >= WINDOW ? n - WINDOW + 1 : 0;
  if (!n || earliest + e->layers[0].slots < e->written)
    return 0;
  if (exact) {
    memcpy(stage_data(e->logits), e->saved, V * 2);
    *(uint32_t *)stage_data(e->token) = e->saved_token;
  }
  r->reuse_source = exact ? QD_REUSE_EXACT : QD_REUSE_LIVE;
  r->reused = n;
  return n;
}

// Copy the continuation of the latest matching n-gram. The model scores
// the actual token and all proposals in a single causal forward pass.
static uint32_t propose(gemma *e, uint32_t n, uint32_t *block, uint32_t room) {
  uint32_t gram = e->gram;
  if (!gram || n <= gram || room < 2)
    return 0;
  uint32_t limit = e->limit;
  if (limit >= room)
    limit = room - 1;
  if (limit >= e->chunk)
    limit = e->chunk - 1;
  const uint32_t *h = e->history;
  for (uint32_t j = n - 1; j >= gram; --j) {
    if (h[j - 1] != h[n - 1] || memcmp(h + j - gram, h + n - gram, gram * 4))
      continue;
    if (limit > n - j)
      limit = n - j;
    memcpy(block + 1, h + j, limit * 4);
    return limit;
  }
  return 0;
}

static int media_valid(const qd_engine_request *q, uint32_t chunk) {
  const qv_prompt *v = q->vision;
  if (!v)
    return 1;
  if (!v->count || v->count > QV_MEDIA || v->dim != H)
    return 0;
  uint32_t end = 0;
  for (uint32_t i = 0; i < v->count; i++) {
    const qv_image *im = v->images + i;
    if (!im->features || !im->height || !im->width || im->height > 750 ||
        im->width > 750 || im->start < end || im->start >= q->count)
      return 0;
    uint32_t count = im->height * im->width, id = q->ids[im->start];
    if (count > q->count - im->start || count > 750 ||
        (id != GEM_AUDIO && (count > chunk || count > 280 ||
                             (id != GEM_IMAGE && id != GEM_VIDEO))))
      return 0;
    end = im->start + count;
    for (uint32_t j = im->start; j < end; j++)
      if (q->ids[j] != id)
        return 0;
  }
  return 1;
}

static int run(gemma *e, const qd_engine_request *q, uint32_t *out,
               qd_engine_result *r) {
  memset(r, 0, sizeof *r);
  if (e->failed)
    return fail(e, "reopen Gemma after a failed dispatch");
  if (!q->ids || !qd_request_fits(e->cap, q->count, q->max_tokens) ||
      (q->split_count && !q->splits) || (q->stop_count && !q->stops))
    return fail(e, "invalid Gemma request or context exceeded");
  if (!media_valid(q, e->chunk))
    return fail(e, "invalid Gemma media layout");
  for (uint32_t i = 0; i < q->count; i++)
    if (q->ids[i] >= V)
      return fail(e, "Gemma ID outside vocabulary");
  int sample = q->sampling && q->sampling->temperature > 0;
  if (sample && qs_begin(&e->sampler, V, q->sampling))
    return fail(e, "invalid sampling options");
  r->bind_s = e->bind_s;
  r->prewarm_s = e->prewarm_s;
  r->chunk_seconds = e->times;
  r->scratch_bytes = e->scratch;
  double start = now(), first = 0;
  uint32_t pos = prefix(e, q, r);
  if (!pos)
    e->written = 0;
  e->failed = 1;
  e->valid = e->saved_count = 0;
  e->row = 0;
  memcpy(e->history, q->ids, q->count * 4);
  while (pos < q->count) {
    uint32_t end = pos + e->chunk;
    if (end > q->count)
      end = q->count;
    for (uint32_t i = 0; i < q->split_count; i++)
      if (q->splits[i] > pos && q->splits[i] < end)
        end = q->splits[i];
    // Keep an entire visual block together for local bidirectional attention.
    if (q->vision)
      for (uint32_t i = 0; i < q->vision->count; i++) {
        const qv_image *im = q->vision->images + i;
        uint32_t last = im->start + im->width * im->height;
        if (q->ids[im->start] != GEM_AUDIO && im->start < end && last > end)
          end = im->start == pos ? last : im->start;
      }
    double t = now();
    if (forward(e, q->ids + pos, pos, end - pos, end == q->count, q->vision))
      return -1;
    e->times[r->chunks++] = now() - t;
    pos = end;
    if (pos < q->count && q->prefill_progress &&
        q->prefill_progress(q->context, pos, q->count)) {
      e->failed = 0;
      return 0; // A cancelled request leaves no valid prefix or logits.
    }
  }
  if (q->reuse && !q->vision) {
    memcpy(e->saved, stage_data(e->logits), V * 2);
    e->saved_token = *(uint32_t *)stage_data(e->token);
    e->saved_count = q->count;
  }
  double gpu = e->gpu_s;
  uint32_t block[QD_ENGINE_COPY_LIMIT + 1] = {0}, drafts = 0;
  for (uint32_t i = 0; i < q->max_tokens; i++) {
    uint32_t id = ((uint32_t *)stage_data(e->token))[e->row];
    if (sample) {
      uint16_t *logits = (uint16_t *)stage_data(e->logits) + e->row * V;
      logits[258882] = logits[258883] = 0xff80;
      int64_t pick = qs_draw(e->sampler, logits, NULL);
      if (pick < 0)
        return fail(e, "no finite sampling candidates");
      id = (uint32_t)pick;
    }
    if (id >= V)
      return fail(e, "invalid Gemma prediction");
    if (!i) {
      first = now();
      r->first_id_s = first - start;
    }
    if (out)
      out[i] = id;
    int stop = 0;
    for (uint32_t j = 0; j < q->stop_count; j++)
      if (id == q->stops[j])
        stop = 1;
    r->generated++;
    if (q->emit && q->emit(q->context, &id, 1))
      stop = 1;
    if (id >= V)
      return fail(e, "replacement ID outside vocabulary");
    int accepted = e->row < drafts && id == block[e->row + 1];
    if (accepted) {
      r->mtp[1]++;
      r->copy[2]++;
    }
    if (stop || i + 1 == q->max_tokens)
      break;
    if (sample)
      qs_record(e->sampler, id);
    e->history[pos++] = id;
    if (accepted) {
      ++e->row;
      continue;
    }
    block[0] = id;
    drafts = propose(e, pos, block, q->max_tokens - i - 1);
    if (drafts) {
      r->copy[0]++;
      r->copy[1] += drafts;
      r->mtp[0] += drafts;
      r->mtp[3]++;
    }
    e->row = 0;
    ++r->mtp[2];
    if (forward(e, block, pos - 1, drafts + 1, drafts + 1, NULL))
      return -1;
  }
  if (q->reuse && !q->vision)
    e->valid = pos;
  r->decode_wall_s = now() - first;
  r->decode_gpu_s = e->gpu_s - gpu;
  e->failed = 0;
  return 0;
}

static int generate(qd_adapter *a, const uint32_t *ids, uint32_t count,
                    uint32_t tokens, uint32_t *out, qd_engine_result *r) {
  qd_engine_request req = {.ids = ids, .count = count, .max_tokens = tokens};
  return run((gemma *)a, &req, out, r);
}
static int stream(qd_adapter *a, const qd_engine_request *q,
                  qd_engine_result *r) {
  return run((gemma *)a, q, NULL, r);
}
static void close_model(qd_adapter *a) {
  gemma *e = (gemma *)a;
  if (!e)
    return;
  qs_close(e->sampler);
  free(e->times);
  free(e->history);
  free(e->saved);
  qd_weights_free(e->weights);
  if (e->opened)
    stage_close();
  free(e);
}
static qd_adapter *open_model(const char *dir, const char *lib,
                              const qd_engine_options *o, char *error,
                              size_t size) {
  gemma *e = calloc(1, sizeof *e);
  if (!e) {
    if (size)
      snprintf(error, size, "out of memory");
    return NULL;
  }
  e->cap = o->capacity ? o->capacity : 65536;
  e->chunk = o->chunk ? o->chunk : 512;
  if (e->cap > QD_ENGINE_MAX_CAPACITY || e->chunk > QD_MAX_CHUNK || o->depth ||
      (!!o->batch_verify != !!o->copy_gram) || o->copy_gram > 64 ||
      o->copy_limit > QD_ENGINE_COPY_LIMIT ||
      (!o->copy_gram && o->copy_limit) || o->vocab_limit || o->dflash_dir ||
      o->kv_cache_q4 || o->masked_attention || o->reserve_last ||
      o->no_dspark) {
    fail(e, "Gemma 4 requires plain or copy decoding, BF16 KV and a supported "
            "capacity "
            "and chunk");
    goto bad;
  }
  if (e->chunk > e->cap)
    e->chunk = e->cap;
  e->gram = o->copy_gram;
  e->limit =
      e->gram ? (o->copy_limit ? o->copy_limit : QD_ENGINE_COPY_LIMIT) : 0;
  if (config(e, dir))
    goto bad;
  qd_checkpoint *ck = qd_checkpoint_open(dir, e->error, sizeof e->error);
  if (!ck)
    goto bad;
  int invalid = roles(e, ck);
  qd_checkpoint_close(ck);
  if (invalid)
    goto bad;
  if (q35_ops_register() ||
      qd_register_signatures(signatures,
                             sizeof signatures / sizeof *signatures) ||
      stage_open(lib)) {
    fail(e, "cannot initialize Gemma Metal kernels");
    goto bad;
  }
  e->opened = 1;
  double t = now();
  e->weights =
      qd_weights_bind_typed(dir, QD_BACKBONE, e->error, sizeof e->error);
  if (!e->weights || roles(e, NULL) ||
      state(e, o->scratch_limit ? o->scratch_limit : QD_ENGINE_SCRATCH_LIMIT))
    goto bad;
  e->bind_s = now() - t;
  if (o->prewarm) {
    t = now();
    const char *kernels[] = {
        "gemma_global_parts", "gemma_global_merge",
        "gemma_global_prefill", "gemma_local_prefill", "affine_staged_q4",
        "q35_affine_embed", "q35_affine_linear", "q35_copy",
        "q35_argmax",       "gemma_norm",        "gemma_append",
        "gemma_attention",  "gemma_residual",    "gemma_embed_scale",
        "gemma_softcap",    "gemma_geglu",       "gemma_pick"};
    if (stage_compile_pipelines(kernels, sizeof kernels / sizeof *kernels) ||
        stage_warm_residency() < 0) {
      fail(e, "cannot prewarm Gemma pipelines");
      goto bad;
    }
    e->prewarm_s = now() - t;
  }
  return (qd_adapter *)e;
bad:
  if (size)
    snprintf(error, size, "%s", e->error[0] ? e->error : "Gemma load failed");
  close_model((qd_adapter *)e);
  return NULL;
}
static double warm(qd_adapter *a) { return a ? stage_warm_residency() : -1; }
static uint32_t capacity(const qd_adapter *a) {
  return ((const gemma *)a)->cap;
}
static const char *message(const qd_adapter *a) {
  return ((const gemma *)a)->error;
}
static const uint16_t *logits(const qd_adapter *a, uint32_t *count) {
  *count = V;
  const gemma *e = (const gemma *)a;
  return (const uint16_t *)stage_data(e->logits) + e->row * V;
}
static const char *draft_mode(const qd_adapter *a) {
  return ((const gemma *)a)->gram ? "copy" : "none";
}
const qd_adapter_ops qd_gemma4_adapter_ops = {
    .draft_mode = draft_mode,
    .arch = QD_ARCH_GEMMA4,
    .name = "gemma4_unified",
    .capabilities = QD_CAP_CHAT | QD_CAP_SAMPLING | QD_CAP_COPIES |
                    QD_CAP_REUSE | QD_CAP_IMAGE | QD_CAP_AUDIO | QD_CAP_VIDEO |
                    QD_CAP_TOOLS,
    .open = open_model,
    .close = close_model,
    .generate = generate,
    .stream = stream,
    .capacity = capacity,
    .warm = warm,
    .error = message,
    .logits = logits};
