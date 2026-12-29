// Engine of the shared decoder (decoder_config.h): the loop that the families
// marked QD_ENGINE_DECODER run on. MLX affine, EXL3 or BF16 weights and BF16 keys and
// values. A rejected draft row needs no undo: the next block starts at an
// earlier position.
//
// Streamed requests reuse the live conversation, its prompt snapshots and
// host-parked conversations through the shared store (conversation_park.h).
#include "adapter.h"
#include "exl3.h"
#include "model_plan.h"
#include "moe_experts.h"
#include "verify_width.h"
#include "decoder_graph.h"
#include "hardware.h"
#include "row_engine.h"
#include "stage_device.h"
#include "weights_bind.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VARIANTS = 128 };

typedef struct {
  qd_rows run;
  const qd_model_family *family;
  qd_decoder_graph g;
  qd_checkpoint *checkpoint;
  qd_weights *weights;
  qd_moe_map experts;
  qd_expert_store *store;
  int opened;
} decoder;

#define EFAIL(e, ...) qd_rows_fail((e)->g.error, sizeof (e)->g.error, __VA_ARGS__)

static uint32_t buffer(decoder *e, uint64_t bytes) {
  int h = stage_buffer((size_t)bytes);
  if (h > 0)
    return (uint32_t)h;
  EFAIL(e, "cannot allocate %llu-byte buffer", (unsigned long long)bytes);
  return 0;
}

// ---- Weights ----------------------------------------------------------------

static const qd_bound_tensor *optional(decoder *e, const char *name) {
  for (uint32_t i = 0; i < qd_weights_count(e->weights); ++i) {
    const qd_bound_tensor *t = qd_weights_tensor(e->weights, i);
    if (!strcmp(t->name, name))
      return t;
  }
  return NULL;
}

static const qd_bound_tensor *bound(decoder *e, const char *name) {
  const qd_bound_tensor *t = optional(e, name);
  if (!t)
    EFAIL(e, "missing tensor %s", name);
  return t;
}

static int vector(decoder *e, uint32_t *out, const char *stem, const char *name) {
  char full[256];
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  const qd_bound_tensor *t = bound(e, full);
  if (!t)
    return -1;
  return qd_exl3_bf16(t, out, e->g.error, sizeof e->g.error);
}

static int matrix(decoder *e, qd_decoder_matrix *out, const char *stem, const char *name,
                  uint32_t K) {
  char full[256];
  if (e->g.c.exl3) {
    snprintf(full, sizeof full, "%s%s", stem, name);
    qd_matrix w;
    if (qd_exl3_bind_matrix(e->weights, full, &w, e->g.error, sizeof e->g.error))
      return -1;
    *out = (qd_decoder_matrix){.weight = w.weight, .scales = w.scales, .biases = w.biases,
                               .half_weight = w.bits == QD_EXL3_F16, .exl3_book = w.group,
                               .exl3_bits2 = w.bits >= QD_EXL3_PACKED ? w.bits - QD_EXL3_PACKED : 0};
    return 0;
  }
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  const qd_bound_tensor *t = bound(e, full), *s = NULL, *b = NULL;
  if (!t)
    return -1;
  if (t->rank == 3 && t->dtype >= QD_TYPE_GGML) {
    *out = (qd_decoder_matrix){.weight = t->handle, .scales = t->handle, .biases = t->handle,
                               .format = qd_affine_packed(t->dtype)};
    return 0;
  }
  if (t->dtype == QD_TYPE_F16) {
    *out = (qd_decoder_matrix){.weight = t->handle, .half_weight = true};
    return 0;
  }
  if (t->dtype == QD_TYPE_U32) {
    snprintf(full, sizeof full, "%s%s.scales", stem, name);
    s = bound(e, full);
    snprintf(full, sizeof full, "%s%s.biases", stem, name);
    b = s ? bound(e, full) : NULL;
    if (!b)
      return -1;
  }
  *out = (qd_decoder_matrix){.weight = t->handle, .scales = s ? s->handle : 0,
                             .biases = b ? b->handle : 0};
  if (qd_decoder_matrix_format(
          t->dtype, qd_decoder_width(t->rank, t->rows, t->columns, t->bytes, 4), s ? s->dtype : 0,
          s ? qd_decoder_width(s->rank, s->rows, s->columns, s->bytes, 2) : 0, K, &out->format))
    return EFAIL(e, "unsupported matrix %s", t->name);
  return 0;
}

// The same for a module that src/latent_attention.h or src/expert_layer.h reads.
static int shared(decoder *e, qd_matrix *out, const char *stem, const char *name, uint32_t K) {
  qd_decoder_matrix m;
  if (matrix(e, &m, stem, name, K))
    return -1;
  *out = qd_decoder_shared_matrix(m);
  return 0;
}

static int handle(decoder *e, const char *stem, const char *field, uint32_t *out) {
  char full[160];
  snprintf(full, sizeof full, "%s%s", stem, field);
  const qd_bound_tensor *t = bound(e, full);
  if (!t)
    return -1;
  *out = t->handle;
  return 0;
}

static int keep_resident(const char *name) { return !qd_moe_is_expert_tensor(name); }

static int expert_buffer(void *context, uint64_t bytes, uint32_t *handle, void **data) {
  decoder *e = context;
  uint32_t h = buffer(e, bytes);
  if (!h)
    return -1;
  *handle = h;
  *data = stage_data(h);
  return *data ? 0 : -1;
}

static int open_store(decoder *e) {
  if (qd_decoder_moe_map(&e->g.c, e->checkpoint, &e->experts, e->g.error, sizeof e->g.error))
    return -1;
  if (!e->experts.files.layers)
    return EFAIL(e, "%s has no paged experts", e->family->display_name);
  qd_expert_host host = {.context = e, .buffer = expert_buffer};
  e->store = qd_expert_store_open(&e->experts.files, e->run.options.expert_bytes, &host,
                                  e->g.error, sizeof e->g.error);
  return e->store ? 0 : -1;
}

static int run_split_ops(void *context, const qd_op *ops, uint32_t count, uint32_t rows) {
  decoder *e = context;
  const qd_decoder_graph *g = &e->g;
  for (uint32_t c = 0; c <= g->cut_count; ++c) {
    uint32_t start = c ? g->cuts[c - 1u] : 0u;
    uint32_t end = c < g->cut_count ? g->cuts[c] : count;
    if (qd_graph_cache_run(&e->run.cache, ops + start, end - start, &e->run.gpu_seconds,
                           e->g.error, sizeof e->g.error))
      return -1;
    if (c == g->cut_count)
      break;
    uint32_t layer = g->cut_layer[c];
    if (g->step_mode) {
      uint32_t *ids = stage_data(g->expert_ids);
      if (!ids || qd_moe_load_step(e->store, &e->experts, layer, ids, rows * g->c.top_k,
                                   e->g.error, sizeof e->g.error))
        return -1;
    } else {
      uint32_t *owner = stage_data(g->expert_owner);
      const uint32_t *runs = stage_data(g->expert_runs);
      uint32_t max_runs = qd_expert_runs(rows * g->c.top_k, g->c.experts);
      if (!owner || !runs ||
          qd_moe_load_chunk(e->store, &e->experts, layer, owner, runs, max_runs, e->g.error,
                            sizeof e->g.error))
        return -1;
      if (c + 1u < g->cut_count && rows * g->c.top_k >= g->c.experts)
        (void)qd_expert_store_ahead(e->store, g->cut_layer[c + 1u]);
    }
  }
  return 0;
}

static const qd_tensor *find_ck_tensor(const qd_checkpoint *ck, const char *name) {
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (!strcmp(t->name, name))
      return t;
  }
  return NULL;
}

static int paged_bank_format(decoder *e, qd_matrix *out, const char *stem, const char *name,
                             uint32_t K) {
  char full[256];
  snprintf(full, sizeof full, "%s%s.weight", stem, name);
  const qd_tensor *t = find_ck_tensor(e->checkpoint, full);
  if (!t)
    return EFAIL(e, "missing tensor %s", full);
  if (t->rank == 3 && t->dtype >= QD_TYPE_GGML) {
    qd_affine f = qd_affine_packed(t->dtype);
    out->bits = f.bits;
    out->group = f.group;
    return f.bits ? 0 : EFAIL(e, "unsupported packed matrix %s", t->name);
  }
  snprintf(full, sizeof full, "%s%s.scales", stem, name);
  const qd_tensor *s = find_ck_tensor(e->checkpoint, full);
  qd_affine f = {0};
  if (qd_decoder_matrix_format(
          t->dtype, qd_decoder_width(t->rank, t->rows, t->columns, t->bytes, 4), s ? s->dtype : 0,
          s ? qd_decoder_width(s->rank, s->rows, s->columns, s->bytes, 2) : 0, K, &f))
    return EFAIL(e, "unsupported matrix %s", t->name);
  out->bits = f.bits;
  out->group = f.group;
  return 0;
}

static int bind_mxfp4(decoder *e, uint32_t moe_layer, const char *s, qd_expert_layer *x) {
  if (shared(e, &x->router, s, "mlp.router", e->g.c.hidden) ||
      handle(e, s, "mlp.router.bias", &x->bias))
    return -1;
  qd_matrix *banks[] = {&x->gate, &x->up, &x->down};
  const char *const names[] = {"gate_proj", "up_proj", "down_proj"};
  for (int i = 0; i < 3; ++i) {
    banks[i]->bits = 4;
    banks[i]->group = 32;
  }
  if (e->store) {
    qd_moe_bind_layer(e->store, &e->experts, moe_layer, x);
    return 0;
  }
  for (int i = 0; i < 3; ++i) {
    char stem[128];
    snprintf(stem, sizeof stem, "%smlp.experts.%s.", s, names[i]);
    qd_matrix *m = banks[i];
    if (handle(e, stem, "weight", &m->weight) || handle(e, stem, "scales", &m->scales) ||
        handle(e, stem, "bias", &m->biases))
      return -1;
  }
  return 0;
}

static uint16_t f32_to_bf16(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Unpack 2D self_attn.kv_b_proj [heads * (plain + value), latent] into BF16
// embed [heads, latent, plain] (transposed) and unembed [heads, value, latent].
static int unpack_kv_b_proj(decoder *e, const char *s, qd_latent_layer *a) {
  const qd_decoder_config *c = &e->g.c;
  uint32_t H = c->heads, P = c->latent_plain, V = c->latent_value, L = c->latent_dim;
  qd_decoder_matrix m;
  if (matrix(e, &m, s, "self_attn.kv_b_proj", L))
    return -1;
  uint64_t eb = (uint64_t)H * L * P * 2u, ub = (uint64_t)H * V * L * 2u;
  uint32_t eh = buffer(e, eb), uh = eh ? buffer(e, ub) : 0;
  uint16_t *ed = eh ? stage_data(eh) : NULL, *ud = uh ? stage_data(uh) : NULL;
  if (!ed || !ud)
    return -1;
  float *row = m.format.bits ? malloc((size_t)L * sizeof *row) : NULL;
  if (m.format.bits && !row)
    return EFAIL(e, "out of memory");
  const uint32_t *w32 = m.format.bits ? stage_data(m.weight) : NULL;
  const uint16_t *sc = m.format.bits ? stage_data(m.scales) : NULL;
  const uint16_t *bi = m.format.bits ? stage_data(m.biases) : NULL;
  const uint16_t *w16 = !m.format.bits ? stage_data(m.weight) : NULL;
  uint64_t wstride = m.format.bits ? (uint64_t)L * m.format.bits / 32u : L;
  uint64_t sstride = m.format.bits ? (uint64_t)L / m.format.group : 0;
  for (uint32_t h = 0; h < H; ++h) {
    uint64_t base = (uint64_t)h * (P + V);
    for (uint32_t p = 0; p < P; ++p) {
      uint64_t r = base + p;
      if (m.format.bits) {
        qd_affine_weights(m.format, w32 + r * wstride, sc + r * sstride, bi + r * sstride, L, row);
        for (uint32_t l = 0; l < L; ++l)
          ed[((uint64_t)h * L + l) * P + p] = f32_to_bf16(row[l]);
      } else {
        const uint16_t *src = w16 + r * L;
        for (uint32_t l = 0; l < L; ++l)
          ed[((uint64_t)h * L + l) * P + p] = src[l];
      }
    }
    for (uint32_t v = 0; v < V; ++v) {
      uint64_t r = base + P + v;
      uint16_t *dst = ud + ((uint64_t)h * V + v) * L;
      if (m.format.bits) {
        qd_affine_weights(m.format, w32 + r * wstride, sc + r * sstride, bi + r * sstride, L, row);
        for (uint32_t l = 0; l < L; ++l)
          dst[l] = f32_to_bf16(row[l]);
      } else {
        memcpy(dst, w16 + r * L, (size_t)L * 2u);
      }
    }
  }
  free(row);
  if (stage_seal_buffer(eh) || stage_seal_buffer(uh))
    return EFAIL(e, "cannot seal unpacked kv_b_proj buffers");
  a->embed = (qd_matrix){.weight = eh};
  a->unembed = (qd_matrix){.weight = uh};
  return 0;
}

static int bind_attention(decoder *e, qd_decoder_layer *l, const char *s) {
  const qd_decoder_config *c = &e->g.c;
  uint32_t H = c->hidden;
  uint32_t O = c->latent ? c->heads * (c->latent_value ? c->latent_value : QD_LATENT_VALUE)
                         : c->heads * c->head_dim;
  if (matrix(e, &l->o, s, "self_attn.o_proj", O))
    return -1;
  if (c->sliding_window &&
      (handle(e, s, "self_attn.sinks", &l->sinks) ||
       handle(e, s, "self_attn.q_proj.bias", &l->q_bias) ||
       handle(e, s, "self_attn.k_proj.bias", &l->k_bias) ||
       handle(e, s, "self_attn.v_proj.bias", &l->v_bias) ||
       handle(e, s, "self_attn.o_proj.bias", &l->o_bias)))
    return -1;
  if (!c->latent)
    return matrix(e, &l->q, s, "self_attn.q_proj", H) ||
           matrix(e, &l->k, s, "self_attn.k_proj", H) ||
           matrix(e, &l->v, s, "self_attn.v_proj", H) ||
           (c->qk_norm && (vector(e, &l->q_norm, s, "self_attn.q_norm") ||
                           vector(e, &l->k_norm, s, "self_attn.k_norm")));
  qd_latent_layer *a = &l->latent;
  uint32_t L = c->latent_dim ? c->latent_dim : QD_LATENT;
  uint32_t P = c->latent_plain ? c->latent_plain : QD_LATENT_PLAIN;
  if (shared(e, &a->q_down, s, "self_attn.q_a_proj", H) ||
      vector(e, &a->q_norm, s, "self_attn.q_a_layernorm") ||
      shared(e, &a->q_up, s, "self_attn.q_b_proj", c->q_rank) ||
      shared(e, &a->kv_down, s, "self_attn.kv_a_proj_with_mqa", H) ||
      vector(e, &a->kv_norm, s, "self_attn.kv_a_layernorm"))
    return -1;
  if (c->kv_b_proj)
    return unpack_kv_b_proj(e, s, a);
  return shared(e, &a->embed, s, "self_attn.embed_q", P) ||
         shared(e, &a->unembed, s, "self_attn.unembed_out", L);
}

static int bind_mlp(decoder *e, uint32_t layer, qd_decoder_layer *l, const char *s) {
  const qd_decoder_config *c = &e->g.c;
  uint32_t H = c->hidden, F = c->inter;
  const char *name = "mlp";
  char full[96];
  if (qd_decoder_has_experts(c, layer)) {
    uint32_t moe_layer = layer - c->dense_layers;
    qd_expert_layer *x = &l->experts;
    if (c->exl3)
      return qd_expert_bind_exl3(e->weights, s, x, e->g.error, sizeof e->g.error);
    if (c->mxfp4)
      return bind_mxfp4(e, moe_layer, s, x);
    if (!c->softmax) {
      snprintf(full, sizeof full, "%smlp.gate.e_score_correction_bias", s);
      const qd_bound_tensor *bias = bound(e, full);
      if (!bias)
        return -1;
      x->bias = bias->handle;
    }
    if (shared(e, &x->router, s, "mlp.gate", H))
      return -1;
    if (e->store) {
      if (paged_bank_format(e, &x->gate, s, "mlp.switch_mlp.gate_proj", H) ||
          paged_bank_format(e, &x->up, s, "mlp.switch_mlp.up_proj", H) ||
          paged_bank_format(e, &x->down, s, "mlp.switch_mlp.down_proj", c->expert_inter))
        return -1;
      qd_moe_bind_layer(e->store, &e->experts, moe_layer, x);
    } else if (shared(e, &x->gate, s, "mlp.switch_mlp.gate_proj", H) ||
               shared(e, &x->up, s, "mlp.switch_mlp.up_proj", H) ||
               shared(e, &x->down, s, "mlp.switch_mlp.down_proj", c->expert_inter)) {
      return -1;
    }
    if (!(F = c->shared_inter))
      return 0;
    name = "mlp.shared_experts";
  }
  qd_decoder_matrix *const parts[] = {&l->gate, &l->up, &l->down};
  static const char *const names[] = {"gate_proj", "up_proj", "down_proj"};
  for (int i = 0; i < 3; ++i) {
    snprintf(full, sizeof full, "%s.%s", name, names[i]);
    if (matrix(e, parts[i], s, full, i < 2 ? H : F))
      return -1;
  }
  return 0;
}

static int bind_roles(decoder *e) {
  qd_decoder_graph *g = &e->g;
  const qd_decoder_config *c = &g->c;
  const char *pref = c->prefixed ? "language_model." : "";
  char model_stem[32];
  snprintf(model_stem, sizeof model_stem, "%smodel.", pref);
  uint32_t H = c->hidden;
  if (matrix(e, &g->embed, model_stem, "embed_tokens", H) ||
      vector(e, &g->norm, model_stem, "norm") ||
      (!c->tied && matrix(e, &g->head, pref, "lm_head", H)))
    return -1;
  if (c->tied)
    g->head = g->embed;
  for (uint32_t i = 0; i < c->layers; ++i) {
    qd_decoder_layer *l = &g->layer[i];
    char s[64];
    snprintf(s, sizeof s, "%smodel.layers.%u.", pref, i);
    if (c->lastkv && (handle(e, s, "self_attn.prev_chunk_alphas", &l->alpha) ||
                      handle(e, s, "self_attn.deep_v_scale", &l->scale)))
      return -1;
    if (vector(e, &l->attention_norm, s, "input_layernorm") ||
        vector(e, &l->mlp_norm, s, "post_attention_layernorm") ||
        bind_attention(e, l, s) || bind_mlp(e, i, l, s))
      return -1;
  }
  return 0;
}

// ---- State ------------------------------------------------------------------

static int alloc_state(decoder *e) {
  qd_decoder_graph *g = &e->g;
  const qd_decoder_config *c = &g->c;
  uint32_t cap = g->capacity, rows = e->run.copier.gram ? QD_DECODER_VERIFY_ROWS : 1u;
  uint32_t blocks = (c->vocab + QD_ARGMAX_SPAN - 1u) / QD_ARGMAX_SPAN;
  uint32_t work = qd_work_rows(e->run.options.chunk, rows, cap);
  if (!(g->io_ids = buffer(e, (uint64_t)work * 4u)) ||
      !(g->dummy = buffer(e, 256)) ||
      !(g->frequencies = buffer(e, qd_decoder_rotary(c) / 2u * 4u)) ||
      !(g->logits = buffer(e, (uint64_t)rows * c->vocab * 2u)) ||
      !(g->pairs = buffer(e, (uint64_t)blocks * 8u)) || !(g->token = buffer(e, 64)) ||
      !(g->row_values = buffer(e, rows * 64u * 4u)) || !(g->row_ids = buffer(e, rows * 64u * 4u)) ||
      !(g->row_tokens = buffer(e, rows * 4u)))
    return -1;
  float *frequencies = stage_data(g->frequencies);
  if (!frequencies)
    return EFAIL(e, "unmapped frequency buffer");
  qd_decoder_rope_frequencies(c, frequencies);
  uint64_t k_bytes = (uint64_t)cap * qd_decoder_cache_k_row(c, g->kv_mode);
  uint64_t v_bytes = (uint64_t)cap * qd_decoder_cache_v_row(c, g->kv_mode);
  qd_park_layout layout = {
      .visits = c->layers, .logits = g->logits, .token = g->token, .vocab = c->vocab,
      .kv_heads = g->kv_mode ? c->kv_heads : 1u,
      .kv_row_bytes = g->kv_mode ? qd_kv_k_row_bytes(g->kv_mode, c->head_dim)
                                 : qd_decoder_cache_row(c),
      .kv_v_row_bytes = g->kv_mode ? qd_kv_v_row_bytes(g->kv_mode, c->head_dim) : 0u,
      .capacity = cap};
  // Only the fixed-token runner can own this state. There is no park layout.
  uint32_t view_k = 0, view_v = 0;
  if (c->lastkv && (!(g->deep_k = buffer(e, k_bytes)) || !(g->deep_v = buffer(e, v_bytes)) ||
                    !(view_k = buffer(e, k_bytes)) || !(view_v = buffer(e, v_bytes))))
    return -1;
  for (uint32_t i = 0; i < c->layers; ++i) {
    qd_decoder_layer *l = &g->layer[i];
    if (c->lastkv) {
      l->k_cache = view_k;
      l->v_cache = view_v;
      uint64_t ring = qd_decoder_cache_bytes(c, 2048);
      if (!(l->ring_k = buffer(e, ring)) || !(l->ring_v = buffer(e, ring)))
        return -1;
      continue;
    }
    if (c->latent) {
      if (!(l->latent.cache = buffer(e, k_bytes)))
        return -1;
      layout.state[i] = (qd_park_state){.kind = 'C', .a = l->latent.cache, .a_bytes = k_bytes};
      continue;
    }
    if (!(l->k_cache = buffer(e, k_bytes)) || !(l->v_cache = buffer(e, v_bytes)))
      return -1;
    layout.state[i] = (qd_park_state){.kind = 'A', .a = l->k_cache, .b = l->v_cache,
                                      .a_bytes = k_bytes, .b_bytes = v_bytes};
  }
  if (!c->lastkv)
    qd_park_init(&e->run.park, &layout, e->run.options.park_count, e->run.options.park_bytes);
  e->run.history = malloc((size_t)cap * sizeof *e->run.history);
  e->run.ops = calloc(QD_DECODER_MAX_OPS, sizeof *e->run.ops);
  e->run.chunk_s = malloc(((size_t)cap + 1u) * sizeof *e->run.chunk_s);
  e->run.arch = e->family->arch;
  e->run.vocab = c->vocab;
  e->run.io_ids = g->io_ids;
  e->run.logits = g->logits;
  e->run.token = g->token;
  e->run.row_tokens = g->row_tokens;
  return e->run.history && e->run.ops && e->run.chunk_s ? 0 : EFAIL(e, "out of memory");
}

static int scratch_buffer(void *context, uint64_t bytes) {
  (void)context;
  return stage_buffer((size_t)bytes);
}

// ---- Running ----------------------------------------------------------------

static_assert(QD_DECODER_STATE == (int)QD_ROWS_STATE && QD_DECODER_LAST == (int)QD_ROWS_LAST &&
              QD_DECODER_VERIFY == (int)QD_ROWS_VERIFY);

static int build(void *graph, uint32_t start, uint32_t rows, int output, qd_op *ops,
                 uint32_t *count) {
  return qd_decoder_graph_build(graph, start, rows, (qd_decoder_output)output, ops,
                                QD_DECODER_MAX_OPS, count);
}

// ---- Decoding ---------------------------------------------------------------

// Decode from the logits the prefill left, or resume `ts`. Each step forwards
// the last ID, plus copied IDs when the copier proposes some; a copy is accepted
// while it equals the ID drawn from the model's own logits.
static int decode(decoder *e, const qd_rows_job *j, const qd_turn_state *ts) {
  const qd_engine_request *q = j->q;
  qd_engine_result *r = j->r;
  uint32_t *h = e->run.history, V = e->g.c.vocab;
  uint32_t block[QD_DECODER_VERIFY_ROWS], drafts = 0, row = 0, block_start = 0, n = 0;
  int verified = 0, pending = ts != NULL, status = -1;
  double first_at = qd_rows_now(), gpu0 = e->run.gpu_seconds;
  uint32_t id = 0;
  qd_step_pipeline p = {0};
  if (ts)
    n = ts->generated, id = ts->pending_id;
  for (;;) {
    if (!pending) {
      int64_t choice = qd_rows_pick(&e->run, j, verified, verified ? row : 0);
      if (choice < 0) {
        EFAIL(e, "no finite logits, or no ID may come next");
        goto done;
      }
      id = (uint32_t)choice;
      if (!n)
        r->first_id_s = (first_at = qd_rows_now()) - j->start;
      if (j->out)
        j->out[n] = id;
      uint32_t emitted = id;
      ++n;
      int stop = 0;
      for (uint32_t s = 0; s < j->stop_count; ++s)
        stop |= j->stops[s] == id;
      if (q->emit && q->emit(q->context, &emitted, 1))
        stop = 1;
      id = emitted; // emit may replace the last ID
      int accepted = verified && row < drafts && id == block[row + 1u];
      if (accepted)
        ++r->mtp[1], ++r->copy[2];
      if (stop || n >= j->max_tokens) {
        if (verified) {
          // As after a one-row step: the consumed rows, and the logits and
          // greedy ID of the last one in row 0.
          e->run.pos = block_start + row + 1u;
          uint16_t *all = stage_data(e->g.logits);
          memmove(all, all + (size_t)row * V, (size_t)V * sizeof *all);
          *(uint32_t *)stage_data(e->g.token) = ((uint32_t *)stage_data(e->g.row_tokens))[row];
        }
        break;
      }
      if (id >= V) {
        EFAIL(e, "replacement token outside vocabulary");
        goto done;
      }
      if (j->sampling)
        qs_record(e->run.sampler, id);
      if (e->run.reusing) // consumed by the accepted row or the next step
        qd_park_push_live(&e->run.park, id);
      h[j->prompt + n - 1u] = id;
      if (accepted) {
        ++row;
        continue;
      }
      if (verified) {
        e->run.pos = block_start + row + 1u;
        qd_copy_observe(&e->run.copier, drafts, row);
      }
      if (q->preempt_check && q->turn_out && q->preempt_check(q->context, n)) {
        qd_step_discard(&p);
        int st = qd_rows_pause(&e->run, j, n, j->gpu_base + e->run.gpu_seconds - gpu0);
        if (st < 0)
          goto done;
        if (st)
          break;
      }
    }
    pending = 0;
    block[0] = id;
    drafts = j->copies ? qd_copy_propose(&e->run.copier, h, j->prompt + n, j->max_tokens - n,
                                         block + 1)
                       : 0;
    uint32_t most = QD_DECODER_VERIFY_ROWS - 1u;
    if (drafts > most)
      drafts = most;
    block_start = e->run.pos;
    if (drafts && (e->g.c.exl3 || e->g.c.sliding_window))
      drafts = qd_decoder_exl3_drafts(block_start, drafts);
    row = 0;
    verified = drafts != 0;
    ++r->mtp[2];
    if (drafts) {
      qd_step_discard(&p);
      ++r->copy[0], r->copy[1] += drafts;
      r->mtp[0] += drafts, ++r->mtp[3];
      if (qd_rows_run(&e->run, block, drafts + 1u, QD_ROWS_VERIFY))
        goto done;
    } else if (qd_rows_step(&e->run, id, n + 1u < j->max_tokens, &p)) {
      goto done;
    }
  }
  status = 0;
done:
  qd_step_discard(&p);
  r->generated = n;
  r->decode_wall_s = qd_rows_now() - first_at;
  r->decode_gpu_s = j->gpu_base + e->run.gpu_seconds - gpu0;
  r->variants = qd_graph_cache_count(&e->run.cache);
  r->evictions = (uint32_t)e->run.cache.evictions;
  r->scratch_bytes = e->g.scratch.bytes;
  return status;
}

static int run_request(decoder *e, const qd_engine_request *q, uint32_t *out,
                       qd_engine_result *r) {
  if (qd_rows_check(&e->run, q))
    return -1;
  if (q->vision)
    return EFAIL(e, "%s takes no images", e->family->display_name);
  qd_rows_job j;
  if (qd_rows_start(&e->run, q, out, r, &j))
    return -1;
  int st = qd_rows_prefill(&e->run, q, r);
  if (st < 0 || (!st && decode(e, &j, NULL)))
    return -1;
  e->run.failed = 0;
  return 0;
}

static int decoder_generate(qd_adapter *a, const uint32_t *ids, uint32_t count, uint32_t tokens,
                         uint32_t *out, qd_engine_result *r) {
  decoder *e = (decoder *)a;
  qd_rows_begin(&e->run, r);
  qd_engine_request q = {.ids = ids, .count = count, .max_tokens = tokens};
  return run_request(e, &q, out, r);
}

static int decoder_stream(qd_adapter *a, const qd_engine_request *q, qd_engine_result *r) {
  decoder *e = (decoder *)a;
  qd_rows_begin(&e->run, r);
  if (q->turn_out)
    *q->turn_out = NULL;
  if (!q->resume_turn)
    return run_request(e, q, NULL, r);
  qd_rows_job j;
  if (qd_rows_resume(&e->run, q, r, &j) || decode(e, &j, q->resume_turn))
    return -1;
  e->run.failed = 0;
  return 0;
}

// ---- Lifecycle --------------------------------------------------------------

static void decoder_close(qd_adapter *a) {
  decoder *e = (decoder *)a;
  if (!e)
    return;
  qd_expert_store_close(e->store); // its threads write into Metal buffers
  qd_moe_map_free(&e->experts);
  qs_close(e->run.sampler);
  qd_copy_free(&e->run.copier);
  qd_park_free(&e->run.park);
  if (e->opened)
    stage_close();
  qd_weights_free(e->weights);
  qd_checkpoint_close(e->checkpoint);
  qd_scratch_free(&e->g.scratch);
  qd_graph_cache_free(&e->run.cache);
  free(e->run.history);
  free(e->run.ops);
  free(e->run.chunk_s);
  free(e);
}

static int prewarm_matrix(const qd_decoder_matrix *m) {
  const char *const *kernels = m->format.bits ? qd_affine_kernels(m->format) : NULL;
  return kernels ? stage_compile_pipelines(kernels, QD_AFFINE_KERNELS) : 0;
}

// The kernels that a one-row step or a verify block names.
static int prewarm_step(decoder *e, uint32_t rows, qd_decoder_output output) {
  static const char *names[QD_DECODER_MAX_OPS];
  uint32_t count;
  if (qd_decoder_graph_build(&e->g, 0, rows, output, e->run.ops, QD_DECODER_MAX_OPS, &count))
    return -1;
  for (uint32_t i = 0; i < count; ++i)
    names[i] = e->run.ops[i].kernel;
  return stage_compile_pipelines(names, count);
}

static int prewarm(decoder *e) {
  uint32_t n[3];
  const char *const *sets[] = {qd_decoder_kernels(&n[0]), qd_ops_kernels(&n[1]),
                               qd_prefill_kernels(&n[2])};
  double t = qd_rows_now();
  int status = prewarm_matrix(&e->g.head) || prewarm_step(e, 1, QD_DECODER_LAST);
  if (!status && e->run.copier.gram && e->g.capacity >= QD_DECODER_VERIFY_ROWS) {
    if (e->g.c.steps && !e->g.c.f16)
      status = prewarm_step(e, 2, QD_DECODER_VERIFY) || prewarm_step(e, 4, QD_DECODER_VERIFY);
    status = status || prewarm_step(e, QD_DECODER_VERIFY_ROWS, QD_DECODER_VERIFY);
  }
  for (int i = 0; !status && i < 3; ++i)
    status = stage_compile_pipelines(sets[i], n[i]);
  // The one-row graph already compiled the sink and expert step kernels.
  // Keep extra prompt pipelines out of other families' startup paths.
  if (!status && e->g.c.mxfp4) {
    static const char *const prompt[] = {
        "decoder_prefill_64_sinks", "expert_glu_mxfp4_mm", "expert_down_mxfp4_mm"};
    status = stage_compile_pipelines(prompt, sizeof prompt / sizeof *prompt);
  }
  for (uint32_t i = 0; !status && i < e->g.c.layers; ++i) {
    const qd_decoder_layer *l = &e->g.layer[i];
    const qd_decoder_matrix *all[] = {&l->q, &l->k, &l->v, &l->o, &l->gate, &l->up, &l->down};
    for (size_t k = 0; !status && k < sizeof all / sizeof *all; ++k)
      status = prewarm_matrix(all[k]);
  }
  if (status)
    return EFAIL(e, "cannot compile the pipelines");
  if (stage_warm_residency() < 0)
    return EFAIL(e, "cannot make the weights resident");
  e->run.prewarm_s = qd_rows_now() - t;
  return 0;
}

static int check_options(decoder *e) {
  const qd_engine_options *o = &e->run.options;
  const char *name = e->family->display_name;
  if (o->depth || o->vocab_limit || (o->dflash_dir && *o->dflash_dir) ||
      (o->copy_gram && !o->batch_verify) || o->copy_gram > 64 ||
      o->copy_limit > QD_ENGINE_COPY_LIMIT || (!o->copy_gram && o->copy_limit))
    return EFAIL(e, "%s drafts with --copy-drafts only (use --mtp 0)", name);
  if (o->kv_cache_q4 && !qd_kv_supported(e->family->capabilities, o->kv_cache_q4)) {
    if (e->family->capabilities & QD_CAP_KV_Q8)
      return EFAIL(e, "%s does not support --kv-cache %s", name, qd_kv_name(o->kv_cache_q4));
    return EFAIL(e, "%s requires --kv-cache bf16", name);
  }
  if ((o->prefix_dir && *o->prefix_dir) || o->prefix_bytes)
    return EFAIL(e, "%s has no disk prefix reuse", name);
  return 0;
}

static int open_engine(decoder *e, const char *directory, const char *metallib, bool lastkv) {
  qd_decoder_graph *g = &e->g;
  const qd_engine_options *o = &e->run.options;
  e->family = qd_family(lastkv ? QD_ARCH_LLAMA : qd_detect_arch(directory, g->error, sizeof g->error));
  if (!e->family || check_options(e) ||
      qd_decoder_config_load(directory, &g->c, g->error, sizeof g->error))
    return -1;
  if (lastkv != g->c.lastkv)
    return EFAIL(e, "LastKV requires the dedicated fixed-token runner");
  if (!qd_decoder_kv_supported(&g->c, o->kv_cache_q4))
    return EFAIL(e, "%s checkpoint requires --kv-cache bf16 (quantized KV needs GQA head_dim 128)",
                 e->family->display_name);
  g->kv_mode = o->kv_cache_q4;
  // Bind the same index we check, including all optional EXL3 fields.
  e->checkpoint = qd_checkpoint_open(directory, g->error, sizeof g->error);
  if (!e->checkpoint || qd_decoder_check_tensors(&g->c, e->checkpoint, g->error, sizeof g->error))
    return -1;
  uint32_t limit = g->c.max_positions < QD_ENGINE_MAX_CAPACITY ? g->c.max_positions : QD_ENGINE_MAX_CAPACITY;
  if (lastkv)
    limit = g->c.max_positions;
  if (!e->run.options.capacity)
    e->run.options.capacity = limit < 32768u ? limit : 32768u;
  if (e->run.options.capacity > limit)
    return EFAIL(e, "capacity %u exceeds %u positions", e->run.options.capacity, limit);
  if (!e->run.options.chunk || e->run.options.chunk > QD_MAX_CHUNK)
    e->run.options.chunk = 2048;
  if (e->run.options.chunk > e->run.options.capacity)
    e->run.options.chunk = e->run.options.capacity;
  g->capacity = e->run.options.capacity;
  g->scratch.create = scratch_buffer;
  g->scratch.lowest_handle = 1;
  g->scratch.limit = o->scratch_limit ? o->scratch_limit : QD_ENGINE_SCRATCH_LIMIT;
  e->run.copier.gram = o->copy_gram;
  e->run.copier.limit = o->copy_limit ? o->copy_limit : QD_ENGINE_COPY_LIMIT;
  bool split = o->expert_bytes && o->expert_bytes != QD_EXPERTS_ALL && g->c.experts && !g->c.exl3;
  g->split = split;
  uint32_t variants = o->variant_limit ? o->variant_limit
                      : split          ? g->c.layers * 4u + VARIANTS
                                       : VARIANTS;
  if (qd_graph_cache_init(&e->run.cache, variants))
    return EFAIL(e, "out of memory");
  if (qd_decoder_register())
    return EFAIL(e, "cannot register the kernels");
  if (stage_open(metallib))
    return EFAIL(e, "%s", stage_open_error());
  e->opened = 1;
  double t = qd_rows_now();
  if (split) {
    if (open_store(e))
      return -1;
    e->run.run_ops = run_split_ops;
    e->run.run_context = e;
    e->weights = qd_weights_bind_selected(e->checkpoint, QD_BACKBONE, keep_resident,
                                          g->error, sizeof g->error);
  } else {
    e->weights = g->c.copied ? qd_weights_bind_selected(e->checkpoint, QD_BACKBONE, NULL,
                                                        g->error, sizeof g->error)
                             : qd_weights_bind_packed(e->checkpoint, QD_BACKBONE,
                                                      g->error, sizeof g->error);
  }
  if (!e->weights || bind_roles(e) || alloc_state(e))
    return -1;
  // Limit the automatic pair to the two measured dense shapes. No timing
  // or calibration runs on a request. Other configurations stay opt-in.
  const qd_decoder_config *c = &g->c;
  bool measured = (c->hidden == 1024 && c->vocab == 151936 && c->layers == 28 &&
                   c->heads == 16 && c->head_dim == 128 && c->qk_norm && !c->f16) ||
                  (c->hidden == 2048 && c->vocab == 128256 && c->layers == 16 &&
                   c->heads == 32 && c->head_dim == 64 && !c->qk_norm && c->f16);
  qd_hardware hw;
  g->paired_step = measured && c->steps && c->kv_heads == 8 && c->tied && !c->latent &&
                   !c->experts && g->head.format.bits == 4 && g->head.format.group == 64 &&
                   !qd_hardware_probe(&hw) && !hw.simulated && !strcmp(hw.gpu, "Apple M5 Max") &&
                   hw.os_major == 27 && hw.os_minor == 3;
  e->run.bind_s = qd_rows_now() - t;
  return qd_decoder_graph_prime(g, e->run.options.chunk,
                                e->run.copier.gram ? QD_DECODER_VERIFY_ROWS : 0, e->run.ops,
                                QD_DECODER_MAX_OPS) ||
         (o->prewarm && prewarm(e));
}

static qd_adapter *decoder_open(const char *directory, const char *metallib,
                             const qd_engine_options *options, char *error, size_t size) {
  decoder *e = calloc(1, sizeof *e);
  if (!e) {
    qd_rows_fail(error, size, "out of memory");
    return NULL;
  }
  e->run.options = *options;
  e->run.graph = &e->g;
  e->run.build = build;
  e->run.error = e->g.error;
  e->run.error_size = sizeof e->g.error;
  if (open_engine(e, directory, metallib, false)) {
    qd_rows_fail(error, size, "%s", e->g.error);
    decoder_close((qd_adapter *)e);
    return NULL;
  }
  return (qd_adapter *)e;
}

static uint32_t decoder_capacity(const qd_adapter *a) {
  return ((const decoder *)a)->run.options.capacity;
}
static double decoder_warm(qd_adapter *a) { return a ? stage_warm_residency() : -1.0; }
static const char *decoder_error(const qd_adapter *a) { return ((const decoder *)a)->g.error; }
static const char *decoder_draft_mode(const qd_adapter *a) {
  const decoder *e = (const decoder *)a;
  return e->run.copier.gram ? "copy" : "plain";
}
static const uint16_t *decoder_logits(const qd_adapter *a, uint32_t *count) {
  const decoder *e = (const decoder *)a;
  if (count)
    *count = e->g.c.vocab;
  return stage_data(e->g.logits);
}
static uint32_t decoder_layers(const qd_adapter *a) { return ((const decoder *)a)->g.c.layers; }
static uint32_t decoder_shed(qd_adapter *a, int level, uint64_t *freed) {
  return qd_park_shed(&((decoder *)a)->run.park, level, freed);
}

const qd_adapter_ops qd_decoder_adapter_ops = {
    .name = "decoder", // the family is known once a checkpoint is open
    .open = decoder_open,
    .close = decoder_close,
    .generate = decoder_generate,
    .stream = decoder_stream,
    .capacity = decoder_capacity,
    .warm = decoder_warm,
    .error = decoder_error,
    .draft_mode = decoder_draft_mode,
    .logits = decoder_logits,
    .logical_layers = decoder_layers,
    .shed_parked = decoder_shed,
};

// Research entry point. Own the decoder for exactly one forward-only stream.
// No chat, prefix reuse, draft verification or snapshots of the circular state.
int qd_lastkv_run(const char *directory, const char *metallib, const uint32_t *ids,
                  uint32_t n, uint32_t steps, uint32_t chunk, uint32_t capacity) {
  if (!ids || !n || !steps || !chunk || chunk > 1024 || capacity % 1024 ||
      capacity > 262144 || n >= capacity || steps > capacity - n)
    return -1;
  for (uint32_t i = 0; i < n; ++i)
    if (ids[i] >= 128256)
      return -1;
  decoder *e = calloc(1, sizeof *e);
  if (!e)
    return -1;
  qd_rows *r = &e->run;
  r->graph = &e->g;
  r->build = build;
  r->error = e->g.error;
  r->error_size = sizeof e->g.error;
  r->options.capacity = capacity;
  r->options.chunk = 1024;
  double start = qd_rows_now();
  int status = open_engine(e, directory, metallib, true);
  double loaded = qd_rows_now();
  while (!status && r->pos < n) {
    uint32_t take = 1024 - r->pos % 1024;
    if (take > chunk)
      take = chunk;
    if (take > n - r->pos)
      take = n - r->pos;
    status = qd_rows_run(r, ids + r->pos, take, r->pos + take == n ? QD_ROWS_LAST : QD_ROWS_STATE);
  }
  double first = qd_rows_now();
  if (!status)
    fprintf(stderr, "metal_bytes %llu\n", (unsigned long long)stage_bytes());
  if (!status && fwrite(stage_data(r->logits), 2, r->vocab, stdout) != r->vocab)
    status = -1;
  double decode = qd_rows_now();
  for (uint32_t i = 0; !status && i < steps; ++i) {
    uint32_t id = *(uint32_t *)stage_data(r->token);
    if (id >= r->vocab || fwrite(&id, sizeof id, 1, stdout) != 1)
      status = -1;
    else if (i + 1 < steps)
      status = qd_rows_run(r, &id, 1, QD_ROWS_LAST);
  }
  if (status)
    fprintf(stderr, "%s\n", r->error);
  else
    fprintf(stderr, "seconds %.6f %.6f %.6f\n", loaded - start, first - loaded, qd_rows_now() - decode);
  decoder_close((qd_adapter *)e);
  return status;
}
