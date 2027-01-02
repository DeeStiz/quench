// Inkling-2 forward graph (src/inkling2_graph.h).
#include "inkling2_graph.h"

#include "affine_format.h"
#include "expert_layer.h"
#include "ggml_types.h"
#include "gguf.h"
#include "target_sampling.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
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

static inline uint32_t f32_bits(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

static uint32_t scratch_alloc(ink_graph *g, uint64_t bytes) {
  return qd_scratch_alloc(&g->scratch, bytes, g->error, sizeof g->error);
}

static void shape(ink_q4 *p, uint32_t k, uint32_t n) {
  p->k = k;
  p->n = n;
}

void ink_graph_configure(ink_graph *g, const ink_config *c) {
  g->hidden = c->hidden;
  g->layers = c->layers;
  g->vocab_size = c->vocab_size;
  g->unpadded_vocab = c->unpadded_vocab;
  g->n_heads = c->n_heads;
  g->n_kv = c->n_kv;
  g->head_dim = c->head_dim;
  g->d_rel = c->d_rel;
  g->rel_extent = c->rel_extent;
  g->window = c->window;
  g->ring_cap = c->ring_cap;
  g->n_experts = c->n_experts;
  g->top_k = c->top_k;
  g->inter_size = c->inter_size;
  g->attn_res_block = c->attn_res_block;
  g->core_start = c->core_start;
  g->core_end = c->core_end;
  g->num_passes = c->num_passes;
  g->gate_rank = c->gate_rank;
  g->log_floor = c->log_floor;
  g->eps = c->eps;
  g->qk_clip = c->qk_clip;
  g->rel_clip = c->rel_clip;
  g->route_scale = c->route_scale;
  g->logit_cap = c->logit_cap;
  g->num_visits = c->num_visits;
  memcpy(g->visit_phys, c->visit_phys, sizeof g->visit_phys);
  memcpy(g->visit_pass, c->visit_pass, sizeof g->visit_pass);
  for (uint32_t i = 0; i < g->layers; ++i) {
    g->layer[i].is_sliding = c->layer_is_sliding[i];
    g->layer[i].is_loop = c->layer_is_loop[i];
    g->layer[i].is_boundary = c->layer_is_boundary[i];
  }
  uint32_t H = g->hidden, Q = g->n_heads * g->head_dim, KV = g->n_kv * g->head_dim;
  shape(&g->embed, H, g->vocab_size);
  shape(&g->lm_head, H, g->unpadded_vocab);
  for (uint32_t i = 0; i < g->layers; ++i) {
    ink_layer *l = &g->layer[i];
    shape(&l->q_proj, H, Q);
    shape(&l->k_proj, H, KV);
    shape(&l->v_proj, H, KV);
    shape(&l->r_proj, H, g->n_heads * g->d_rel);
    shape(&l->gate_proj, H, Q);
    shape(&l->o_proj, Q, H);
    shape(&l->sink_proj, H, g->n_heads);
    if (!l->is_sliding) { // dynamic weight_proj
      shape(&l->k_sconv_proj, H, g->n_kv * 4u);
      shape(&l->v_sconv_proj, H, g->n_kv * 4u);
    }
  }
}

static const qd_tensor *tensor(const qd_checkpoint *ck, const char *stem, const char *leaf) {
  size_t n = strlen(stem);
  for (uint32_t i = 0; i < qd_checkpoint_count(ck); ++i) {
    const qd_tensor *t = qd_checkpoint_tensor(ck, i);
    if (!strncmp(t->name, stem, n) && !strcmp(t->name + n, leaf))
      return t;
  }
  return NULL;
}

// The type of an n x k matrix, or of one per expert: 0 when it isn't packed.
static int packed_type(ink_graph *g, const qd_tensor *t, uint32_t experts, uint32_t k, uint32_t n,
                       uint32_t *type) {
  *type = 0;
  if (!t || t->dtype < QD_TYPE_GGML)
    return 0;
  const uint64_t shape[] = {k, n, experts};
  uint64_t bytes = 0;
  if (qg_tensor_bytes(t->dtype - (uint32_t)QD_TYPE_GGML, experts ? 3u : 2u, shape, NULL, &bytes) ||
      t->rank != (experts ? 3u : 2u) || t->bytes != bytes || !qd_affine_packed(t->dtype).bits)
    return fail(g->error, sizeof g->error, "%s: Quench can't read %s in this shape", t->name,
                qg_type_name(t->dtype - (uint32_t)QD_TYPE_GGML));
  *type = t->dtype;
  return 0;
}

int ink_graph_formats(ink_graph *g, const qd_checkpoint *ck) {
#define MATRIX(NAME, FIELD) {NAME, offsetof(ink_layer, FIELD)}
  static const struct {
    const char *name;
    size_t at;
  } matrices[] = {
      MATRIX("self_attn.q_proj", q_proj),       MATRIX("self_attn.k_proj", k_proj),
      MATRIX("self_attn.v_proj", v_proj),       MATRIX("self_attn.r_proj", r_proj),
      MATRIX("self_attn.gate_proj", gate_proj), MATRIX("self_attn.o_proj", o_proj),
      MATRIX("self_attn.sink_proj", sink_proj),
      MATRIX("self_attn.k_sconv.weight_proj", k_sconv_proj),
      MATRIX("self_attn.v_sconv.weight_proj", v_sconv_proj)};
#undef MATRIX
  static const char experts[] = "language_model.model.layers.%u.mlp.switch_mlp.%s_proj";
  char stem[160];
  g->error[0] = 0;
  const qd_tensor *embed = tensor(ck, "language_model.model.embed_tokens", ".weight");
  if (!embed || embed->dtype == QD_TYPE_U32)
    return 0;
  const qd_tensor *head = tensor(ck, "language_model.lm_head", ".weight");
  if (packed_type(g, embed, 0, g->hidden, g->vocab_size, &g->embed.type) ||
      packed_type(g, head, 0, g->hidden, g->vocab_size, &g->lm_head.type))
    return -1;
  if (!g->embed.type || !g->lm_head.type)
    return fail(g->error, sizeof g->error,
                "Quench reads the vocabulary of Inkling-2 in 4 bits or in a packed GGUF type");
  for (uint32_t i = 0; i < g->layers; ++i) {
    ink_layer *l = &g->layer[i];
    for (size_t j = 0; j < sizeof matrices / sizeof *matrices; ++j) {
      ink_q4 *p = (ink_q4 *)((char *)l + matrices[j].at);
      if (!p->n) // a sliding layer has no weight_proj
        continue;
      snprintf(stem, sizeof stem, "language_model.model.layers.%u.%s", i, matrices[j].name);
      const qd_tensor *t = tensor(ck, stem, ".weight");
      if (packed_type(g, t, 0, p->k, p->n, &p->type))
        return -1;
      if (t && t->dtype == QD_TYPE_BF16) {
        if (t->rank != 2 || t->rows != p->n || t->columns != p->k)
          return fail(g->error, sizeof g->error, "%s: unexpected shape", t->name);
        p->type = QD_TYPE_BF16;
      }
    }
    uint32_t up = 0;
    snprintf(stem, sizeof stem, experts, i, "gate");
    if (packed_type(g, tensor(ck, stem, ".weight"), g->n_experts, g->hidden, g->inter_size,
                    &l->glu_type))
      return -1;
    l->scaled = tensor(ck, stem, ".weight_scale_2") != NULL;
    snprintf(stem, sizeof stem, experts, i, "up");
    if (packed_type(g, tensor(ck, stem, ".weight"), g->n_experts, g->hidden, g->inter_size, &up))
      return -1;
    snprintf(stem, sizeof stem, experts, i, "down");
    if (packed_type(g, tensor(ck, stem, ".weight"), g->n_experts, g->inter_size, g->hidden,
                    &l->down_type))
      return -1;
    if (!l->glu_type || up != l->glu_type || !l->down_type ||
        l->scaled != (tensor(ck, stem, ".weight_scale_2") != NULL))
      return fail(g->error, sizeof g->error, "layer %u: Quench can't read these experts", i);
  }
  return 0;
}

uint32_t ink_graph_parts(uint32_t start, uint32_t rows) {
  uint32_t tot = start + rows;
  if (rows > 8 || tot <= 256u)
    return 0;
  return tot < 512u ? 8u : tot < 4096u ? 16u : tot < 16384u ? 32u : 64u;
}

// ---- Graph op recording helpers --------------------------------------------

void ink_emit(ink_builder *b, const char *kernel, const uint32_t *bufs,
              uint8_t nbuf, const uint32_t *params, uint32_t nparam,
              uint32_t gx, uint32_t gy, uint32_t gz, uint32_t width) {
  if (b->failed)
    return;
  if (b->count >= b->max) {
    fail(b->g->error, sizeof b->g->error, "Inkling2 graph exceeded %u ops", b->max);
    b->failed = 1;
    return;
  }
  qd_op *o = &b->ops[b->count++];
  memset(o, 0, sizeof *o);
  o->kernel = kernel;
  o->count = nbuf;
  memcpy(o->buffers, bufs, nbuf * sizeof(uint32_t));
  if (params && nparam)
    memcpy(o->params, params, nparam * sizeof(uint32_t));
  o->groups[0] = gx;
  o->groups[1] = gy;
  o->groups[2] = gz;
  o->width = width;
}

#define B(...) ((const uint32_t[]){__VA_ARGS__})
#define P(...) ((const uint32_t[]){__VA_ARGS__})
#define NB(...) ((uint8_t)(sizeof((const uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t)))
#define NP(...) ((uint32_t)(sizeof((const uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t)))
#define EMIT(b, k, bufs, params, gx, gy, gz, w)                                \
  ink_emit((b), (k), bufs, (uint8_t)(sizeof(bufs) / sizeof(uint32_t)), params,  \
          (uint32_t)(sizeof(params) / sizeof(uint32_t)), (gx), (gy), (gz), (w))

static uint32_t tile_rows(uint32_t rows) {
  return rows <= 8 ? rows : ((rows + 31u) & ~31u);
}

static void emit_op(ink_builder *b, const qd_op *op, uint32_t x, const ink_q4 *pr, uint32_t y) {
  ink_emit(b, op->kernel, B(x, pr->w, pr->s, pr->b, y), 5, op->params, 6, op->groups[0],
           op->groups[1], op->groups[2], op->width);
}

// A matrix of a GGUF file. Up to eight rows, a row's result doesn't depend on the others.
static void emit_stored(ink_builder *b, uint32_t x, const ink_q4 *pr, uint32_t rows,
                        float softcap, uint32_t y) {
  if (pr->type == QD_TYPE_BF16) {
    EMIT(b, "quant_bf16_linear_small", B(x, pr->w, y), P(pr->k, pr->n, rows),
         (pr->n + 7u) / 8u, (rows + 7u) / 8u, 1, 128);
    return;
  }
  // The head leaves out the IDs that pad the vocabulary.
  uint32_t n = (pr->n + 63u) & ~63u;
  qd_op op = {0};
  if (qd_affine_select(qd_affine_packed(pr->type), pr->k, n, rows,
                       rows <= 8 ? QD_PROJECT_EXACT : QD_PROJECT_DEFAULT, &op) ||
      (n != pr->n && rows > 8)) {
    fail(b->g->error, sizeof b->g->error, "no Inkling2 kernel for a %u x %u matrix of type %u",
         pr->n, pr->k, pr->type - QD_TYPE_GGML);
    b->failed = 1;
    return;
  }
  if (n != pr->n) {
    uint32_t columns = n / op.groups[0];
    op.params[1] = pr->n;
    op.groups[0] = (pr->n + columns - 1u) / columns;
  }
  emit_op(b, &op, x, pr, y);
  if (softcap != 0.0f)
    EMIT(b, "ink_softcap", B(y), P(rows * pr->n, f32_bits(softcap)), (rows * pr->n + 255u) / 256u,
         1, 1, 256);
}

static uint32_t emit_q4(ink_builder *b, uint32_t x, const ink_q4 *pr,
                        uint32_t rows, float softcap, uint32_t dst) {
  ink_graph *g = b->g;
  uint32_t padded = tile_rows(rows);
  uint32_t y = dst ? dst : scratch_alloc(g, (uint64_t)padded * pr->n * 2);
  if (!y) {
    b->failed = 1;
    return 0;
  }
  if (pr->type) {
    emit_stored(b, x, pr, rows, softcap, y);
  } else if (rows <= 8) {
    if (pr->n > 8192u && pr->k % 64u == 0) {
      // Coalesced 4-SG exact-code NAX Q4 GEMM for wide vocab projections
      // (lm_head: 6251 TGs, identical reduction across R=1..8 -> bit-exact + 10x faster!).
      EMIT(b, "quant_affine_q4_nax", B(x, pr->w, pr->s, pr->b, y),
           P(pr->k, pr->n, rows, f32_bits(softcap)), (pr->n + 31u) / 32u, 1, 1,
           128);
    } else {
      static const char *const ksmall[9] = {
          [1] = "quant_affine_q4_r1", [2] = "quant_affine_q4_r2",
          [3] = "quant_affine_q4_r3", [4] = "quant_affine_q4_r4",
          [5] = "quant_affine_q4_r5", [6] = "quant_affine_q4_r6",
          [7] = "quant_affine_q4_r7", [8] = "quant_affine_q4_r8"};
      EMIT(b, ksmall[rows], B(x, pr->w, pr->s, pr->b, y),
           P(pr->k, pr->n, f32_bits(softcap)), (pr->n + 3u) / 4u, 1, 1, 64);
    }
  } else if (softcap == 0.0f && pr->n % 64 == 0 && pr->k % 64 == 0) {
    // M5 Max NAX 64x64 tensor-core Q4 GEMM reused from src/staged.metal!
    EMIT(b, "affine_staged_q4",
         B(x, pr->w, pr->s, pr->b, y, g->dummy, g->dummy),
         P(pr->k, pr->n, padded, 64, 0, 1), pr->n / 64u, (padded + 63u) / 64u, 1,
         128);
  } else {
    // Small-N projections (sink_proj N=24, weight_proj N=32) reused from stages.metal!
    EMIT(b, "affine_short_batch", B(x, pr->w, pr->s, pr->b, y),
         P(pr->k, pr->n, 4, 64, rows), (pr->n + 3u) / 4u, (rows + 3u) / 4u, 1,
         32);
  }
  return y;
}

int ink_emit_embed(ink_builder *b, uint32_t ids, uint32_t rows, uint32_t raw, uint32_t y) {
  ink_graph *g = b->g;
  uint32_t H = g->hidden, eps_u = f32_bits(g->eps);
  if (!g->embed.type) {
    EMIT(b, "ink_embed_q4_norm", B(ids, g->embed.w, g->embed.s, g->embed.b, g->embed_norm, y),
         P(H, 64, eps_u), 1, rows, 1, 256);
    return 0;
  }
  qd_op op = {0};
  if (qd_affine_embed(qd_affine_packed(g->embed.type), H, rows, 0.0f, &op))
    return fail(g->error, sizeof g->error, "no Inkling2 kernel for embeddings of type %u",
                g->embed.type - QD_TYPE_GGML);
  emit_op(b, &op, ids, &g->embed, raw);
  EMIT(b, "ink_rmsnorm", B(raw, g->embed_norm, y), P(H, eps_u, 0, 0), 1, rows, 1, 256);
  return 0;
}

int ink_graph_logits(void *context, uint32_t x, uint32_t rows, uint32_t y, qd_op *ops,
                     uint32_t *count, uint32_t max) {
  ink_graph *g = context;
  ink_builder b = {g, ops, *count, max, 0};
  if (rows > 8)
    return -1;
  emit_stored(&b, x, &g->lm_head, rows, 0.0f, y);
  *count = b.count;
  return b.failed ? -1 : 0;
}

// out = the packed experts ids [rows, top_k] of x by their weights.
static void emit_packed_experts(ink_builder *b, const ink_layer *l, uint32_t x, uint32_t ids,
                                uint32_t weights, uint32_t rows, uint32_t out) {
  ink_graph *g = b->g;
  uint32_t H = g->hidden, F = g->inter_size, slots = rows * g->top_k;
  qd_graph q = {b->ops, b->count, b->max, b->failed, g->error, sizeof g->error};
  if (rows <= 8) {
    uint32_t mid = scratch_alloc(g, (uint64_t)slots * F * 2);
    const qd_expert_scales scales = {l->scaled, l->gs2, l->ds2};
    qd_expert_packed_rows(&q, (qd_matrix){l->gw, l->gw, l->gw, l->glu_type, 64},
                          (qd_matrix){l->uw, l->uw, l->uw, l->glu_type, 64},
                          (qd_matrix){l->dw, l->dw, l->dw, l->down_type, 64}, &scales, x, ids,
                          weights, mid, out, H, F, g->top_k, rows);
  } else {
#define X(TYPE, NAME) [TYPE] = {"affine_staged_" #NAME "_glu_dual32_softcap", "affine_staged_" #NAME},
    static const struct {
      const char *glu, *down;
    } kernels[] = {QD_GGML_TYPES(X)};
#undef X
    uint32_t cap = qd_expert_rows(slots, g->n_experts), runs = qd_expert_runs(slots, g->n_experts);
    uint32_t pos = scratch_alloc(g, (uint64_t)slots * 4), owner = scratch_alloc(g, cap / 16u * 4u);
    uint32_t starts = scratch_alloc(g, (runs + 1u) * 4u), source = scratch_alloc(g, (uint64_t)cap * 4);
    uint32_t mid = scratch_alloc(g, (uint64_t)cap * F * 2), y = scratch_alloc(g, (uint64_t)cap * H * 2);
    qd_expert_plan(&q, ids, pos, owner, starts, source, slots, g->n_experts, g->top_k);
    // ink_graph_formats knows both types. Without scales the kernel reads no factors.
    qd_emit(&q, kernels[l->glu_type - QD_TYPE_GGML].glu,
            B(x, l->gw, l->scaled ? l->gs2 : l->gw, l->gw, mid, owner, starts, l->uw,
              l->scaled ? l->ds2 : l->uw, l->uw, source),
            11, P(H, F, cap, 64, 2, (uint32_t)l->scaled), 6, F / 32u, runs, 1, 128);
    qd_emit(&q, kernels[l->down_type - QD_TYPE_GGML].down,
            B(mid, l->dw, l->dw, l->dw, y, owner, starts), 7, P(F, H, cap, 64, 2, 1), 6, H / 64u,
            runs, 1, 128);
    qd_expert_combine(&q, y, pos, weights, out, H, g->top_k, rows);
  }
  b->count = q.count;
  b->failed = q.failed;
}

// dspark_flags: bit0=capture taps, bit1=commit immediately (prefill), bit2=skip local layers.
int ink_graph_forward(ink_graph *g, uint32_t start_pos, uint32_t rows,
                      int logits_mode, int capture_snap, int dspark_flags,
                      qd_op *ops, uint32_t max_ops, uint32_t *out_count) {
  *out_count = 0;
  g->error[0] = 0;
  ink_builder b = {.g = g, .ops = ops, .max = max_ops};
  uint32_t H = g->hidden, padded = tile_rows(rows);
  uint32_t eps_u = f32_bits(g->eps);
  uint32_t qk_u = f32_bits(g->qk_clip);
  uint32_t rel_u = f32_bits(g->rel_clip);
  uint32_t rscale_u = f32_bits(g->route_scale);
  const ink_drafter *drafter = g->drafter;
  int cap_ds = drafter && (dspark_flags & 1);
  uint32_t ds_ntaps = cap_ds ? drafter->taps : 0;
  const uint32_t *ds_taps = cap_ds ? drafter->tap_visits : NULL;

  // Persistent across the 48 visits (allocated first, before per-visit scratch reset).
  qd_scratch_reset(&g->scratch);
  uint32_t x_a = scratch_alloc(g, (uint64_t)padded * H * 2);
  uint32_t x_b = scratch_alloc(g, (uint64_t)padded * H * 2);
  uint32_t blocks = scratch_alloc(g, (uint64_t)4u * padded * H * 2);
  uint32_t prelude = scratch_alloc(g, (uint64_t)padded * H * 2);
  uint32_t prev_blk = scratch_alloc(g, (uint64_t)padded * H * 2); // h_12^(prev)
  uint32_t prev_hid = scratch_alloc(g, (uint64_t)padded * H * 2); // h_18^(prev)
  // Remember pool cursors after persistent buffers so per-visit scratch is reused!
  qd_scratch_save(&g->scratch);

  if (!x_a || !x_b || !blocks || !prelude || !prev_blk || !prev_hid)
    return -1;

  // 1. Embedding + embed_norm -> x_a
  uint32_t cur_x = x_a;
  if (ink_emit_embed(&b, g->io_ids, rows,
                     g->embed.type ? scratch_alloc(g, (uint64_t)padded * H * 2) : 0, cur_x))
    return -1;
  for (uint32_t i = 0; i < g->image_runs; ++i) {
    uint32_t first = g->image_run[i].first, n = g->image_run[i].rows;
    EMIT(&b, "ink_copy_bf16", B(g->image_rows, cur_x), P(H, n, first, first),
         (n * H + 255u) / 256u, 1, 1, 256);
  }

  uint32_t n_blocks = 0;
  int has_prev = 0;

  for (uint32_t v = 0; v < g->num_visits && !b.failed; ++v) {
    // Reclaim per-visit scratch.
    qd_scratch_restore(&g->scratch);

    uint32_t lidx = g->visit_phys[v];
    uint32_t pass = g->visit_pass[v];
    const ink_layer *l = &g->layer[lidx];
    const ink_visit_state *st = &g->state[v];

    // Loop boundary bookkeeping at core_start (layer 6):
    if (lidx == g->core_start) {
      if (pass == 0) {
        // Save prelude hidden_states (h_6) for pass 1 & 2 resets.
        EMIT(&b, "ink_copy_bf16", B(cur_x, prelude), P(H, rows, 0, 0),
             (rows * H + 255u) / 256u, 1, 1, 256);
      } else {
        // Save [h_12^(prev), h_18^(prev)] for message attention, reset to prelude!
        EMIT(&b, "ink_copy_bf16", B(blocks, prev_blk),
             P(H, rows, 0, 2u * padded), (rows * H + 255u) / 256u, 1, 1, 256);
        EMIT(&b, "ink_copy_bf16", B(cur_x, prev_hid), P(H, rows, 0, 0),
             (rows * H + 255u) / 256u, 1, 1, 256);
        EMIT(&b, "ink_copy_bf16", B(prelude, cur_x), P(H, rows, 0, 0),
             (rows * H + 255u) / 256u, 1, 1, 256);
        n_blocks = 1; // blocks[0] = h_0 is untouched
        has_prev = 1;
      }
    }

    // DSpark taps the partial block entering visit `v` (after loop reset).
    if (cap_ds) {
      for (uint32_t t = 0; t < ds_ntaps && !b.failed; ++t) {
        if (ds_taps[t] == v &&
            drafter->capture(drafter->context, cur_x, rows, t, b.ops, &b.count,
                             b.max)) {
          fail(g->error, sizeof g->error, "Inkling2 graph exceeded %u ops", b.max);
          b.failed = 1;
        }
      }
    }

    int use_msg = has_prev && l->is_loop;
    uint32_t messages = 0;
    if (use_msg) {
      messages = scratch_alloc(g, (uint64_t)4u * rows * H * 4);
      uint32_t queries = g->layer_queries ? l->message_queries : g->message_queries;
      uint32_t q_off = g->layer_queries ? 0u : (lidx - g->core_start) * 4u * H;
      // prev_blk (1 block, stride=padded) + prev_hid (BF16 partial) -> 4 FP32 messages
      EMIT(&b, "ink_attn_res",
           B(prev_blk, prev_hid, queries, messages),
           P(H, 1, 4, rows, padded, q_off, 0, 0), 1, rows, 1, 256);
    }

    // --- Attention input (BlockAttentionResidual + optional MessageGate + RMSNorm) ---
    uint32_t q_in, k_in, v_in;
    if (lidx == 0) {
      q_in = scratch_alloc(g, (uint64_t)padded * H * 2);
      EMIT(&b, "ink_rmsnorm", B(cur_x, l->input_norm, q_in), P(H, eps_u, 0, 0),
           1, rows, 1, 256);
      k_in = v_in = q_in;
    } else if (l->is_sliding && !use_msg) {
      q_in = scratch_alloc(g, (uint64_t)padded * H * 2);
      EMIT(&b, "ink_attn_res_norm",
           B(blocks, cur_x, l->attn_query, l->input_norm, q_in),
           P(H, n_blocks, rows, padded, 0, eps_u, 0), 1, rows, 1, 256);
      k_in = v_in = q_in;
    } else if (!l->is_sliding && !use_msg) {
      q_in = scratch_alloc(g, (uint64_t)padded * H * 2);
      k_in = scratch_alloc(g, (uint64_t)padded * H * 2);
      v_in = scratch_alloc(g, (uint64_t)padded * H * 2);
      EMIT(&b, "ink_attn_res_norm3",
           B(blocks, cur_x, l->attn_query, l->q_norm, l->k_norm, l->v_norm,
             q_in, k_in, v_in),
           P(H, n_blocks, rows, padded, eps_u), 1, rows, 1, 256);
    } else {
      uint32_t n_q = l->is_sliding ? 1u : 3u;
      uint32_t mixed = scratch_alloc(g, (uint64_t)n_q * rows * H * 4);
      EMIT(&b, "ink_attn_res", B(blocks, cur_x, l->attn_query, mixed),
           P(H, n_blocks, n_q, rows, padded, 0, 0, 0), 1, rows, 1, 256);
      q_in = scratch_alloc(g, (uint64_t)padded * H * 2);
      k_in = scratch_alloc(g, (uint64_t)padded * H * 2);
      v_in = scratch_alloc(g, (uint64_t)padded * H * 2);
      uint32_t norms[3] = {
          l->is_sliding ? l->input_norm : l->q_norm,
          l->is_sliding ? l->input_norm : l->k_norm,
          l->is_sliding ? l->input_norm : l->v_norm,
      };
      uint32_t outs[3] = {q_in, k_in, v_in};
      uint32_t msg_h[3], msg_y[3];
      for (uint32_t s = 0; s < 3; ++s) {
        msg_h[s] = scratch_alloc(g, (uint64_t)rows * g->gate_rank * 4);
        msg_y[s] = scratch_alloc(g, (uint64_t)rows * H * 4);
      }
      // Emit all 3 down projections together (parallel across 48 TGs!),
      // then all 3 apply projections together (54 TGs!), then all 3 norms!
      for (uint32_t s = 0; s < 3; ++s) {
        uint32_t x_off = l->is_sliding ? 0u : s * rows;
        EMIT(&b, "ink_msg_down",
             B(mixed, messages, l->ctrl[s].down, msg_h[s]),
             P(H, g->gate_rank, x_off, s * rows, eps_u), g->gate_rank / 4u,
             rows, 1, 128);
      }
      for (uint32_t s = 0; s < 3; ++s) {
        uint32_t x_off = l->is_sliding ? 0u : s * rows;
        EMIT(&b, "ink_msg_apply_norm",
             B(mixed, messages, msg_h[s], l->ctrl[s].forget, l->ctrl[s].gain,
               msg_y[s]),
             P(H, g->gate_rank, x_off, s * rows), (H + 127u) / 128u, rows, 1,
             128);
      }
      for (uint32_t s = 0; s < 3; ++s)
        EMIT(&b, "ink_rmsnorm", B(msg_y[s], norms[s], outs[s]),
             P(H, eps_u, 1, 0), 1, rows, 1, 256);
    }

    // --- Self-Attention projections + k/v sconv + head prep + attention + o_proj ---
    uint32_t q_buf = emit_q4(&b, q_in, &l->q_proj, rows, 0.0f, 0);
    uint32_t k_raw = emit_q4(&b, k_in, &l->k_proj, rows, 0.0f, 0);
    uint32_t v_raw = emit_q4(&b, v_in, &l->v_proj, rows, 0.0f, 0);
    uint32_t r_buf = emit_q4(&b, q_in, &l->r_proj, rows, 0.0f, 0);
    uint32_t gate_buf = emit_q4(&b, q_in, &l->gate_proj, rows, 0.0f, 0);
    uint32_t sink_buf = emit_q4(&b, q_in, &l->sink_proj, rows, 0.0f, 0);

    uint32_t kv_c = g->n_kv * g->head_dim; // 1024
    uint32_t k_conv = scratch_alloc(g, (uint64_t)padded * kv_c * 2);
    uint32_t v_conv = scratch_alloc(g, (uint64_t)padded * kv_c * 2);
    uint32_t snap_k = capture_snap ? st->snap_k : g->dummy;
    uint32_t snap_v = capture_snap ? st->snap_v : g->dummy;

    if (l->is_sliding) {
      uint32_t fl = capture_snap ? 8u : 0u;
      EMIT(&b, "ink_sconv_static",
           B(k_raw, l->k_sconv_w, st->conv_k, k_conv, g->dummy, snap_k),
           P(kv_c, rows, fl), (kv_c + 255u) / 256u, 1, 1, 256);
      EMIT(&b, "ink_sconv_static",
           B(v_raw, l->v_sconv_w, st->conv_v, v_conv, g->dummy, snap_v),
           P(kv_c, rows, fl), (kv_c + 255u) / 256u, 1, 1, 256);
    } else {
      uint32_t kd_w = emit_q4(&b, k_in, &l->k_sconv_proj, rows, 0.0f, 0);
      uint32_t vd_w = emit_q4(&b, v_in, &l->v_sconv_proj, rows, 0.0f, 0);
      EMIT(&b, "ink_sconv_dynamic",
           B(k_raw, l->k_sconv_w, kd_w, st->conv_k, k_conv, snap_k),
           P(kv_c, g->n_kv, rows, (uint32_t)capture_snap), (kv_c + 255u) / 256u,
           1, 1, 256);
      EMIT(&b, "ink_sconv_dynamic",
           B(v_raw, l->v_sconv_w, vd_w, st->conv_v, v_conv, snap_v),
           P(kv_c, g->n_kv, rows, (uint32_t)capture_snap), (kv_c + 255u) / 256u,
           1, 1, 256);
    }

    uint32_t kv_cap = l->is_sliding ? g->ring_cap : g->capacity;
    uint32_t log_sc = (!l->is_sliding && g->log_floor > 0) ? 1u : 0u;
    EMIT(&b,
         g->kv_cache_q4 ? "ink_prepare_heads_append_q4"
                                : "ink_prepare_heads_append",
         B(q_buf, k_conv, v_conv, r_buf, l->q_scale, l->rel_scale, st->k_cache,
           st->v_cache),
         P(start_pos, kv_cap, (uint32_t)l->is_sliding, log_sc, qk_u, rel_u,
           eps_u, g->log_floor),
         64, rows, 1, 32);

    uint32_t attn_out = scratch_alloc(g, (uint64_t)padded * (g->n_heads * g->head_dim) * 2);
    uint32_t scale_u = f32_bits(1.0f / sqrtf((float)g->head_dim));
    uint32_t window = l->is_sliding ? g->window : 0u;
    if (rows > 8) {
      // Shared M5 Max NAX FlashAttention-2 prefill (global & sliding, BF16 & NVFP4).
      EMIT(&b,
           g->kv_cache_q4 ? "kv_flash_prefill_d128_rel_sink_gate_q4"
                                  : "kv_flash_prefill_d128_rel_sink_gate_bf16",
           B(q_buf, st->k_cache, st->v_cache, r_buf, l->rel_proj, sink_buf,
             gate_buf, attn_out),
           P(start_pos, rows, kv_cap, g->n_heads, g->n_kv, window,
             g->rel_extent, scale_u),
           g->n_heads, (rows + 63u) / 64u, 1, 128);
    } else {
      // Short context (<= 256 keys) uses fused single-part multirow gate-output
      // kernel (24 TGs even for R=1, eliminating 48 reduce dispatches & barriers).
      uint32_t split = ink_graph_parts(start_pos, rows);
      uint32_t row_tiles = (rows + 3u) / 4u;
      if (!split) {
        EMIT(&b,
             g->kv_cache_q4
                 ? "kv_decode_multirow_d128_rel_sink_gate_q4"
                 : "kv_decode_multirow_d128_rel_sink_gate_bf16",
             B(q_buf, st->k_cache, st->v_cache, r_buf, l->rel_proj, sink_buf,
               gate_buf, attn_out),
             P(start_pos, kv_cap, 1u, g->n_heads | (rows << 16), g->n_kv,
               window, g->rel_extent, scale_u),
             g->n_heads, row_tiles, 1, 128);
      } else {
        // GQA-fused split-K decode (0 stack spills, 3x GQA register reuse, L2
        // sharing across rows via grid=(n_kv, rows, parts), AND bit-exact
        // per-row reduction order across R=1..8!).
        uint32_t parts = l->is_sliding ? 8u : split;
        uint32_t part_buf =
            scratch_alloc(g, (uint64_t)rows * g->n_heads * parts * 130u * 4u);
        EMIT(&b,
             g->kv_cache_q4 ? "kv_decode_gqa3_d128_rel_sink_q4"
                                    : "kv_decode_gqa3_d128_rel_sink_bf16",
             B(q_buf, st->k_cache, st->v_cache, r_buf, l->rel_proj, sink_buf,
               part_buf),
             P(start_pos, kv_cap, parts, g->n_heads, g->n_kv, window,
               g->rel_extent, scale_u),
             g->n_kv, rows, parts, 128);
        EMIT(&b, "kv_decode_reduce_gate_d128",
             B(part_buf, gate_buf, attn_out), P(parts, g->n_heads), g->n_heads,
             rows, 1, 128);
      }
    }

    uint32_t o_out = emit_q4(&b, attn_out, &l->o_proj, rows, 0.0f, 0);

    // Post-attention sconv -> FP32 residual!
    // If is_block_boundary: residual = attn_sconv(o_out) (no add of cur_x), and cur_x -> blocks[n_blocks++].
    // Else: residual = attn_sconv(o_out) + cur_x.
    uint32_t residual = scratch_alloc(g, (uint64_t)rows * H * 4);
    uint32_t attn_fl = 2u | (capture_snap ? 8u : 0u) | (l->is_boundary ? 0u : 1u);
    uint32_t snap_a = capture_snap ? st->snap_attn : g->dummy;
    EMIT(&b, "ink_sconv_static",
         B(o_out, l->attn_sconv_w, st->conv_attn, residual, cur_x, snap_a),
         P(H, rows, attn_fl), (H + 255u) / 256u, 1, 1, 256);

    if (l->is_boundary) {
      EMIT(&b, "ink_copy_bf16", B(cur_x, blocks),
           P(H, rows, n_blocks * padded, 0), (rows * H + 255u) / 256u, 1, 1,
           256);
      ++n_blocks;
    }

    // --- MLP input (BlockAttentionResidual + optional MessageGate + RMSNorm) ---
    uint32_t mlp_in = scratch_alloc(g, (uint64_t)padded * H * 2);
    if (use_msg) {
      uint32_t mlp_mix = scratch_alloc(g, (uint64_t)rows * H * 4);
      EMIT(&b, "ink_attn_res", B(blocks, residual, l->mlp_query, mlp_mix),
           P(H, n_blocks, 1, rows, padded, 0, 0, 1u), 1, rows, 1, 256);
      uint32_t msg_h = scratch_alloc(g, (uint64_t)rows * g->gate_rank * 4);
      uint32_t msg_y = scratch_alloc(g, (uint64_t)rows * H * 4);
      EMIT(&b, "ink_msg_down",
           B(mlp_mix, messages, l->ctrl[3].down, msg_h),
           P(H, g->gate_rank, 0, 3u * rows, eps_u), g->gate_rank / 4u, rows, 1,
           128);
      EMIT(&b, "ink_msg_apply_norm",
           B(mlp_mix, messages, msg_h, l->ctrl[3].forget, l->ctrl[3].gain,
             msg_y),
           P(H, g->gate_rank, 0, 3u * rows), (H + 127u) / 128u, rows, 1, 128);
      EMIT(&b, "ink_rmsnorm", B(msg_y, l->post_norm, mlp_in),
           P(H, eps_u, 1, 0), 1, rows, 1, 256);
    } else {
      EMIT(&b, "ink_attn_res_norm",
           B(blocks, residual, l->mlp_query, l->post_norm, mlp_in),
           P(H, n_blocks, rows, padded, 1u, eps_u, 0), 1, rows, 1, 256);
    }

    // --- Sparse MoE (FP32 sigmoid+bias top-8 router + NVFP4 / MXFP8 experts) ---
    uint32_t r_logits = scratch_alloc(g, (uint64_t)rows * g->n_experts * 4);
    uint32_t tk_ids = scratch_alloc(g, (uint64_t)rows * g->top_k * 4);
    uint32_t tk_wts = scratch_alloc(g, (uint64_t)rows * g->top_k * 4);
    EMIT(&b, "ink_moe_route_logits", B(mlp_in, l->router_w, r_logits),
         P(H, g->n_experts), g->n_experts / 4u, rows, 1, 128);
    EMIT(&b, "ink_moe_route_topk", B(r_logits, l->router_bias, tk_ids, tk_wts),
         P(g->n_experts, g->top_k, rscale_u), 1, rows, 1, 128);

    uint32_t mid =
        l->glu_type ? 0 : scratch_alloc(g, (uint64_t)rows * g->top_k * g->inter_size * 2);
    uint32_t moe_out = l->glu_type ? scratch_alloc(g, (uint64_t)padded * H * 2) : 0;
    uint32_t slot_out = 0;
    if (l->glu_type) {
      emit_packed_experts(&b, l, mlp_in, tk_ids, tk_wts, rows, moe_out);
    } else if (rows == 1u) {
      // Shared parallel 8-expert 0%-idle-lane single-token MoE (16-lane NVFP4
      // GLU, 8-lane NVFP4 down & MXFP8; 36 KiB slot_out stays L2-resident!).
      slot_out = scratch_alloc(g, (uint64_t)g->top_k * H * 2u);
      if (!l->is_mxfp8) {
        EMIT(&b, "quant_moe_nvfp4_glu_r1",
             B(mlp_in, tk_ids, l->gw, l->gs, l->gs2, l->uw, l->us, l->us2, mid),
             P(H, g->inter_size, g->top_k, 1u), (g->inter_size + 7u) / 8u,
             g->top_k, 1, 128);
        EMIT(&b, "quant_moe_nvfp4_down_r1",
             B(mid, tk_ids, l->dw, l->ds, l->ds2, slot_out),
             P(H, g->inter_size, g->top_k), (H + 15u) / 16u, g->top_k, 1, 128);
      } else {
        EMIT(&b, "quant_moe_mxfp8_glu_r1",
             B(mlp_in, tk_ids, l->gw, l->gs, l->uw, l->us, mid),
             P(H, g->inter_size, g->top_k, 1u), (g->inter_size + 15u) / 16u,
             g->top_k, 1, 128);
        EMIT(&b, "quant_moe_mxfp8_down_r1",
             B(mid, tk_ids, l->dw, l->ds, slot_out),
             P(H, g->inter_size, g->top_k), (H + 15u) / 16u, g->top_k, 1, 128);
      }
    } else if (rows <= 8u) {
      // Compact active-expert 0%-idle-lane small-batch (R=2..8 verify) MoE:
      // grid.y = min(E, rows*top_k) eliminates 50-85% empty expert TGs!
      uint32_t total_slots = rows * g->top_k;
      uint32_t cap_act = total_slots < g->n_experts ? total_slots : g->n_experts;
      uint32_t offsets = scratch_alloc(g, (g->n_experts + 1u) * 4u);
      uint32_t sorted = scratch_alloc(g, (uint64_t)total_slots * 4u);
      uint32_t active = scratch_alloc(g, (uint64_t)cap_act * 4u);
      slot_out = scratch_alloc(g, (uint64_t)total_slots * H * 2u);
      EMIT(&b, "ink_moe_group_sort", B(tk_ids, offsets, sorted, active),
           P(total_slots, g->n_experts, cap_act), 1, 1, 1, 128);
      if (!l->is_mxfp8) {
        EMIT(&b, "quant_moe_nvfp4_glu_grouped_small",
             B(mlp_in, offsets, sorted, active, l->gw, l->gs, l->gs2, l->uw,
               l->us, l->us2, mid),
             P(H, g->inter_size, g->top_k, 1u, g->n_experts),
             (g->inter_size + 7u) / 8u, cap_act, 1, 128);
        EMIT(&b, "quant_moe_nvfp4_down_grouped_small",
             B(mid, offsets, sorted, active, l->dw, l->ds, l->ds2, slot_out),
             P(H, g->inter_size, g->n_experts), (H + 15u) / 16u, cap_act, 1,
             128);
      } else {
        EMIT(&b, "quant_moe_mxfp8_glu_grouped_small",
             B(mlp_in, offsets, sorted, active, l->gw, l->gs, l->uw, l->us, mid),
             P(H, g->inter_size, g->top_k, 1u, g->n_experts),
             (g->inter_size + 15u) / 16u, cap_act, 1, 128);
        EMIT(&b, "quant_moe_mxfp8_down_grouped_small",
             B(mid, offsets, sorted, active, l->dw, l->ds, slot_out),
             P(H, g->inter_size, g->n_experts), (H + 15u) / 16u, cap_act, 1,
             128);
      }
    } else {
      // Grouped expert prefill (bucket-sort by expert, NAX 16x32x16!).
      uint32_t offsets = scratch_alloc(g, (g->n_experts + 1u) * 4u);
      uint32_t sorted = scratch_alloc(g, (uint64_t)rows * g->top_k * 4u);
      slot_out = scratch_alloc(g, (uint64_t)rows * g->top_k * H * 2u);
      EMIT(&b, "ink_moe_group_sort", B(tk_ids, offsets, sorted, g->dummy),
           P(rows * g->top_k, g->n_experts, 0), 1, 1, 1, 128);
      if (!l->is_mxfp8) {
        EMIT(&b, "ink_moe_nvfp4_glu_grouped",
             B(mlp_in, offsets, sorted, l->gw, l->gs, l->gs2, l->uw, l->us,
               l->us2, mid),
             P(H, g->inter_size, g->top_k), g->inter_size / 32u, g->n_experts, 1,
             128);
        EMIT(&b, "ink_moe_nvfp4_down_grouped",
             B(mid, offsets, sorted, l->dw, l->ds, l->ds2, slot_out),
             P(H, g->inter_size), H / 32u, g->n_experts, 1, 128);
      } else {
        EMIT(&b, "ink_moe_mxfp8_glu_grouped",
             B(mlp_in, offsets, sorted, l->gw, l->gs, l->uw, l->us, mid),
             P(H, g->inter_size, g->top_k), g->inter_size / 32u, g->n_experts, 1,
             128);
        EMIT(&b, "ink_moe_mxfp8_down_grouped",
             B(mid, offsets, sorted, l->dw, l->ds, slot_out),
             P(H, g->inter_size), H / 32u, g->n_experts, 1, 128);
      }
    }

    // Post-MLP sconv + add FP32 residual -> BF16 next_x!
    uint32_t next_x = (cur_x == x_a) ? x_b : x_a;
    uint32_t mlp_fl = 1u | 4u | (capture_snap ? 8u : 0u); // add FP32 residual, BF16 out
    uint32_t snap_m = capture_snap ? st->snap_mlp : g->dummy;
    if (l->glu_type) {
      EMIT(&b, "ink_sconv_static",
           B(moe_out, l->mlp_sconv_w, st->conv_mlp, next_x, residual, snap_m),
           P(H, rows, mlp_fl), (H + 255u) / 256u, 1, 1, 256);
    } else {
      EMIT(&b, "ink_moe_combine_sconv",
           B(slot_out, tk_wts, l->mlp_sconv_w, st->conv_mlp, next_x, residual,
             snap_m),
           P(H, rows, g->top_k, mlp_fl), (H + 255u) / 256u, 1, 1, 256);
    }
    cur_x = next_x;
    if (g->tap)
      EMIT(&b, "ink_copy_bf16", B(cur_x, g->tap), P(H, 1, v, rows - 1u),
           (H + 255u) / 256u, 1, 1, 256);
  }

  // Final BlockAttentionResidual + final RMSNorm (fused!) + optional DSpark tap 48 & commit + LM head
  if ((logits_mode || cap_ds) && !b.failed) {
    qd_scratch_restore(&g->scratch);

    uint32_t lm_in = 0;
    uint32_t lrows = logits_mode == 1 ? 1u : rows;
    if (cap_ds) {
      uint32_t normed_all = scratch_alloc(g, (uint64_t)rows * H * 2);
      EMIT(&b, "ink_attn_res_norm",
           B(blocks, cur_x, g->final_query, g->final_norm, normed_all),
           P(H, n_blocks, rows, padded, 0, eps_u, 0), 1, rows, 1, 256);
      for (uint32_t t = 0; t < ds_ntaps && !b.failed; ++t) {
        if (ds_taps[t] == g->num_visits &&
            drafter->capture(drafter->context, normed_all, rows, t, b.ops,
                             &b.count, b.max)) {
          fail(g->error, sizeof g->error, "Inkling2 graph exceeded %u ops", b.max);
          b.failed = 1;
        }
      }
      if (!b.failed && (dspark_flags & 2)) {
        if (drafter->commit(drafter->context, start_pos, rows,
                            (dspark_flags & 4) != 0, b.ops, &b.count, b.max)) {
          fail(g->error, sizeof g->error, "Inkling2 graph exceeded %u ops", b.max);
          b.failed = 1;
        }
      }
      if (logits_mode == 1) {
        if (rows == 1u) {
          lm_in = normed_all;
        } else {
          lm_in = scratch_alloc(g, (uint64_t)H * 2);
          EMIT(&b, "ink_copy_bf16", B(normed_all, lm_in),
               P(H, 1, 0, rows - 1u), (H + 255u) / 256u, 1, 1, 256);
        }
      } else if (logits_mode == 2) {
        lm_in = normed_all;
      }
    } else if (logits_mode) {
      uint32_t row_off = logits_mode == 1 ? rows - 1u : 0u;
      lm_in = scratch_alloc(g, (uint64_t)lrows * H * 2);
      EMIT(&b, "ink_attn_res_norm",
           B(blocks, cur_x, g->final_query, g->final_norm, lm_in),
           P(H, n_blocks, rows, padded, 0, eps_u, row_off), 1, lrows, 1, 256);
    }

    if (logits_mode && !b.failed) {
      emit_q4(&b, lm_in, &g->lm_head, lrows, g->logit_cap, g->logits_buf);

      uint32_t V = g->unpadded_vocab;
      if (logits_mode == 1) {
        uint32_t blk = (V + 255u) / 256u;
        EMIT(&b, "vocab_argmax", B(g->logits_buf, g->dummy, g->vocab_winners),
             P(V, blk, 0), blk, 1, 1, 256);
        EMIT(&b, "vocab_argmax",
             B(g->logits_buf, g->vocab_winners, g->vocab_token), P(blk, 1, 1),
             1, 1, 1, 256);
      } else if (g->sampling && qd_use_shortlist(&g->sample)) {
        uint32_t apply_seen = g->sample.presence != 0.f ? 1u : 0u;
        uint32_t pres_bits = apply_seen ? f32_bits(g->sample.presence) : 0u;
        EMIT(&b, "vocab_topk_pass1",
             B(g->logits_buf, g->vocab_seen, g->topk_p1_vals, g->topk_p1_ids,
               g->topk_p1_bad),
             P(V, 64, pres_bits, apply_seen), 64, lrows, 1, 256);
        EMIT(&b, "vocab_topk_pass2",
             B(g->topk_p1_vals, g->topk_p1_ids, g->topk_p1_bad, g->topk_vals,
               g->topk_ids, g->topk_meta),
             P(64, apply_seen), 1, lrows, 1, 256);
      } else {
        EMIT(&b, "vocab_argmax_rows_p1",
             B(g->logits_buf, g->topk_p1_vals, g->topk_p1_ids), P(V, 64), 64,
             lrows, 1, 256);
        EMIT(&b, "vocab_argmax_rows_p2",
             B(g->topk_p1_vals, g->topk_p1_ids, g->topk_meta), P(64), 1, lrows,
             1, 64);
      }
    }
  }

  if (b.failed)
    return -1;
  *out_count = b.count;
  return 0;
}

int ink_graph_prime(ink_graph *g, uint32_t chunk, qd_op *ops, uint32_t max_ops) {
  uint32_t count, rows = chunk < g->capacity ? chunk : g->capacity;
  return ink_graph_forward(g, 0, rows, 1, 0, g->drafter ? 1 | 2 : 0, ops, max_ops, &count);
}
